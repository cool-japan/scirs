//! QR decomposition operations — QROp and QRExtractOp.

use crate::ndarray_ext::NdArrayView;
use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::decomposition_backward::qr_backward;
use crate::Float;
use scirs2_core::ndarray::{s, Array2, ArrayView1, Ix2};

/// Thin QR decomposition: `Q` of the shape `(m, k)` and `R` of `(k, n)` with `k = min(m, n)`, by Gram
/// and Schmidt with a second pass for the orthogonality. The diagonal of `R` is not negative; a
/// column that depends on the ones before has a zero there and in `Q`.
fn factorize<F: Float>(input: &NdArrayView<F>) -> Result<(Array2<F>, Array2<F>), OpError> {
    let a = input
        .view()
        .into_dimensionality::<Ix2>()
        .map_err(|_| OpError::IncompatibleShape("QR requires 2D matrix".into()))?;
    let (m, n) = a.dim();
    let k = m.min(n);
    let mut q = a.slice(s![.., ..k]).to_owned();
    for j in 0..k {
        let before = length(&q.column(j));
        for _ in 0..2 {
            for i in 0..j {
                let share = q.column(i).dot(&q.column(j));
                for row in 0..m {
                    let part = share * q[[row, i]];
                    q[[row, j]] -= part;
                }
            }
        }
        let after = length(&q.column(j));
        let limit = F::epsilon() * F::from(m).unwrap_or_else(F::one) * before;
        let scale = if after > limit { after } else { F::infinity() };
        q.column_mut(j).mapv_inplace(|x| x / scale);
    }
    let mut r = q.t().dot(&a);
    for ((i, j), x) in r.indexed_iter_mut() {
        if i > j {
            *x = F::zero();
        }
    }
    Ok((q, r))
}

/// Length of a vector, without overflow of the squares
fn length<F: Float>(v: &ArrayView1<F>) -> F {
    let largest = v.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    if largest == F::zero() {
        return largest;
    }
    let sum = v
        .iter()
        .fold(F::zero(), |s, &x| s + (x / largest) * (x / largest));
    largest * sum.sqrt()
}

/// QR Decomposition
pub struct QROp;

impl<F: Float> Op<F> for QROp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let (q, r) = factorize(&ctx.input(0))?;

        // Append the outputs with their shapes preserved
        ctx.append_output(q.into_dyn());
        ctx.append_output(r.into_dyn());

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        crate::tensor_ops::matrix_calculus::append_unsupported_grad(
            ctx,
            "QROp has several results and no gradient; use qr()".into(),
        );
    }
}

/// QR component extraction
pub struct QRExtractOp {
    pub component: usize,
}

impl<F: Float> Op<F> for QRExtractOp {
    fn name(&self) -> &'static str {
        match self.component {
            0 => "QRExtractQ",
            1 => "QRExtractR",
            _ => "QRExtractUnknown",
        }
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let (q, r) = factorize(&ctx.input(0))?;
        match self.component {
            0 => ctx.append_output(q.into_dyn()),
            1 => ctx.append_output(r.into_dyn()),
            _ => return Err(OpError::IncompatibleShape("Invalid component index".into())),
        }

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // Townsend / Murray (2016) QR backward, exploiting linearity:
        //   QRExtractOp{0} (Q component): grad_a = qr_backward(full_q, full_r, embed(gQ), 0)
        //   QRExtractOp{1} (R component): grad_a = qr_backward(full_q, full_r, 0, embed(gR))
        //
        // NOTE: this must NOT eagerly `.eval()` `input`/`gy` here (a previous version
        // did). `Op::grad` only ever has a bare `&Graph` (`ctx.graph()`), never the
        // `Context`/`VariableEnvironment` that resolves `Variable` nodes, so evaluating a
        // tensor that traces back to a `Variable` from here fails honestly instead of
        // fabricating a value -- which silently turned into a *shape* bug: the failed
        // eval fell through to `ctx.append_input_grad(0, None)`, and `tensor_ops::grad`'s
        // "no gradient accumulated" fallback then invented a zero gradient from
        // `Tensor::shape()`'s (empty, since it is never set for this node) hint, i.e. a
        // 0-d "gradient" in place of an m×n matrix. Building a lazy `QRExtractGradOp`
        // instead defers the full-QR re-derivation + `qr_backward` call to normal
        // (non-eager) graph evaluation, exactly like every other backward op in this
        // crate.
        let input = *ctx.input(0);
        let gy = *ctx.output_grad();
        let g = ctx.graph();
        let gx = Tensor::builder(g)
            .append_input(input, false)
            .append_input(gy, false)
            .build(QRExtractGradOp {
                component: self.component,
            });
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Lazy backward for [`QRExtractOp`]: re-derives the full `(Q, R)` from `A` and applies
/// Townsend/Murray's QR backward rule. See `QRExtractOp::grad` for why this must be
/// computed lazily rather than eagerly inside `Op::grad`.
///
/// Inputs are `(A, dComponent)` where `dComponent` is the upstream cotangent of whichever
/// of Q/R this instance's `component` names (in the *thin*-QR shape). Output is `dA`.
struct QRExtractGradOp {
    component: usize,
}

impl<F: Float> Op<F> for QRExtractGradOp {
    fn name(&self) -> &'static str {
        "QRExtractGrad"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let (q, r) = factorize(&ctx.input(0))?;
        let grad_2d = ctx
            .input(1)
            .into_dimensionality::<Ix2>()
            .map_err(|_| {
                OpError::IncompatibleShape("QRExtractGrad: upstream gradient must be 2D".into())
            })?
            .to_owned();

        let (k, n) = r.dim();
        if n >= k && (0..k).any(|i| r[[i, i]] == F::zero()) {
            return Err(OpError::Other(
                "QR: the factors have no gradient, because the first columns of the matrix depend on \
                 each other"
                    .into(),
            ));
        }
        let grad_a = if self.component == 0 {
            qr_backward(&q, &r, &grad_2d, &Array2::zeros((k, n)))
        } else {
            qr_backward(&q, &r, &Array2::zeros(q.dim()), &grad_2d)
        };
        ctx.append_output(grad_a.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        crate::tensor_ops::matrix_calculus::append_unsupported_grad(
            ctx,
            "QR: second-order differentiation is not implemented.".into(),
        );
    }
}

/// QR decomposition of a matrix.
///
/// Decomposes a matrix A into Q and R matrices such that A = Q * R, where:
/// - Q is an orthogonal matrix (Q^T * Q = I)
/// - R is an upper triangular matrix
///
/// # Arguments
/// * `matrix` - The input tensor to decompose
///
/// # Returns
/// A tuple of tensors (Q, R) representing the decomposition
#[allow(dead_code)]
pub fn qr<'g, F: Float>(matrix: &Tensor<'g, F>) -> (Tensor<'g, F>, Tensor<'g, F>) {
    let g = matrix.graph();

    // Create component ops directly using extraction operators
    let q = Tensor::builder(g)
        .append_input(matrix, false)
        .build(QRExtractOp { component: 0 });

    let r = Tensor::builder(g)
        .append_input(matrix, false)
        .build(QRExtractOp { component: 1 });

    (q, r)
}
