//! Eigenvalues and eigenvectors of a square matrix, and their gradients.
//!
//! A tensor holds real numbers. A matrix with complex eigenvalues is therefore an error, and so is
//! the gradient at a point where the eigenvalues or eigenvectors have none.

use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::matrix_calculus;
use crate::Float;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Ix2, ScalarOperand};
use scirs2_core::numeric::FromPrimitive;

/// Which matrices an operation takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Every square matrix with real eigenvalues.
    General,
    /// Symmetric matrices only; others are an error.
    Symmetric,
}

/// The two results of an eigendecomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Component {
    Values,
    Vectors,
}

/// One result of the eigendecomposition: the eigenvalues in descending order, or the eigenvectors of
/// unit length, as columns in the same order and with a positive largest element.
pub(crate) struct EigenExtractOp {
    pub(crate) kind: Kind,
    pub(crate) component: Component,
}

fn square<'a, F: Float>(
    matrix: &'a crate::ndarray_ext::NdArrayView<'_, F>,
) -> Result<ArrayView2<'a, F>, OpError> {
    let matrix = matrix
        .view()
        .into_dimensionality::<Ix2>()
        .map_err(|_| OpError::IncompatibleShape("Eigendecomposition requires a matrix".into()))?;
    if matrix.nrows() != matrix.ncols() {
        return Err(OpError::IncompatibleShape(
            "Eigendecomposition requires a square matrix".into(),
        ));
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(OpError::Other(
            "Eigendecomposition: the matrix has elements that are not finite".into(),
        ));
    }
    Ok(matrix)
}

fn decompose<F: Float>(
    matrix: &ArrayView2<F>,
    kind: Kind,
) -> Result<(Array1<F>, Array2<F>), OpError> {
    if matrix_calculus::is_symmetric(matrix) {
        matrix_calculus::symmetric_eigen(matrix)
    } else if kind == Kind::Symmetric {
        Err(OpError::Other("Matrix must be symmetric".into()))
    } else {
        general_eigen(matrix)
    }
}

/// Eigendecomposition of a matrix that is not symmetric: the real Schur form `A = Z T Zᵀ`, and the
/// eigenvectors of the triangular `T` by back substitution.
fn general_eigen<F: Float>(matrix: &ArrayView2<F>) -> Result<(Array1<F>, Array2<F>), OpError> {
    let n = matrix.nrows();
    let largest = matrix_calculus::max_abs(matrix);
    let unit = largest.to_f64().unwrap_or(f64::NAN);
    let a = matrix.mapv(|x| x.to_f64().unwrap_or(f64::NAN) / unit);
    let (z, t) = scirs2_core::numeric::matrix_functions::real_schur(&a.view())
        .map_err(|e| OpError::Other(format!("Eigendecomposition: {e}")))?;
    if (1..n).any(|i| t[[i, i - 1]] != 0.0) {
        return Err(OpError::Other(
            "Eigendecomposition: the matrix has complex eigenvalues, which a tensor of real \
             numbers cannot hold"
                .into(),
        ));
    }

    // As LAPACK's `trevc`: equal eigenvalues are taken as different by a rounding error.
    let smallest = f64::EPSILON * t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let mut vectors = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let mut x = Array1::<f64>::zeros(n);
        x[k] = 1.0;
        for i in (0..k).rev() {
            let sum: f64 = (i + 1..=k).map(|j| t[[i, j]] * x[j]).sum();
            let mut difference = t[[i, i]] - t[[k, k]];
            if difference.abs() < smallest {
                difference = smallest;
            }
            x[i] = -sum / difference;
            // Keep the elements in the range of the number type.
            let size = x[i].abs();
            if size > 1e100 {
                x.mapv_inplace(|value| value / size);
            }
        }
        let v = z.dot(&x);
        let peak = v
            .iter()
            .fold(0.0_f64, |m, &x| if x.abs() > m.abs() { x } else { m });
        let v = v.mapv(|x| x / peak);
        let norm = v.dot(&v).sqrt();
        vectors.column_mut(k).assign(&v.mapv(|x| x / norm));
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| t[[j, j]].total_cmp(&t[[i, i]]));
    let convert = |x: f64| {
        F::from(x).ok_or_else(|| {
            OpError::Other("Eigendecomposition: a result is not representable".into())
        })
    };
    let mut values = Array1::<F>::zeros(n);
    let mut sorted = Array2::<F>::zeros((n, n));
    for (new, &old) in order.iter().enumerate() {
        values[new] = convert(t[[old, old]] * unit)?;
        for row in 0..n {
            sorted[[row, new]] = convert(vectors[[row, old]])?;
        }
    }
    Ok((values, sorted))
}

impl<F: Float> Op<F> for EigenExtractOp {
    fn name(&self) -> &'static str {
        "EigenExtract"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let (values, vectors) = decompose(&square(&input)?, self.kind)?;
        match self.component {
            Component::Values => ctx.append_output(values.into_dyn()),
            Component::Vectors => ctx.append_output(vectors.into_dyn()),
        }
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // A node of its own: the values of the inputs are known only when the graph is evaluated.
        let input = *ctx.input(0);
        let gy = *ctx.output_grad();
        let g = ctx.graph();
        let gx = Tensor::builder(g)
            .append_input(input, false)
            .append_input(gy, false)
            .build(EigenExtractGradOp {
                kind: self.kind,
                component: self.component,
            });
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Backward node of [`EigenExtractOp`].
///
/// With `A V = V Λ`, columns of unit length and `W = V⁻ᵀ`, the gradient is `W diag(ḡ) Vᵀ` for the
/// eigenvalues, and for the eigenvectors `W (E ∘ M) Vᵀ` with `M = Vᵀ Ḡ − Vᵀ V diag(Vᵀ Ḡ)` and
/// `E_ij = 1 / (λ_j − λ_i)`, zero on the diagonal.
struct EigenExtractGradOp {
    kind: Kind,
    component: Component,
}

impl<F: Float> Op<F> for EigenExtractGradOp {
    fn name(&self) -> &'static str {
        "EigenExtractGrad"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let a = square(&input)?;
        let n = a.nrows();
        let symmetric = matrix_calculus::is_symmetric(&a);
        let (values, v) = decompose(&a, self.kind)?;
        let w = if symmetric {
            v.clone()
        } else {
            matrix_calculus::inverse(&v.view())
                .map_err(|_| {
                    OpError::Other(
                        "Gradient of the eigendecomposition: the eigenvectors are linearly \
                         dependent, there is no gradient"
                            .into(),
                    )
                })?
                .reversed_axes()
        };

        let shape = |_| OpError::IncompatibleShape("Eigendecomposition: shape of gradient".into());
        let mut middle = Array2::<F>::zeros((n, n));
        match self.component {
            Component::Values => {
                let gy = ctx.input(1);
                let gy = gy
                    .into_dimensionality::<scirs2_core::ndarray::Ix1>()
                    .map_err(shape)?;
                middle.diag_mut().assign(&gy);
            }
            Component::Vectors => {
                let gy = ctx.input(1);
                let gy = gy.into_dimensionality::<Ix2>().map_err(shape)?;
                let vtg = v.t().dot(&gy);
                let vtv = v.t().dot(&v);
                let largest = values.iter().fold(F::zero(), |m, x| m.max(x.abs()));
                let hundred = F::from(100.0).unwrap_or_else(F::one);
                let equal = hundred * F::epsilon() * largest;
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let difference = values[j] - values[i];
                        if difference.abs() <= equal {
                            return Err(OpError::Other(
                                "Gradient of the eigenvectors: two eigenvalues are equal, the \
                                 eigenvectors are not differentiable"
                                    .into(),
                            ));
                        }
                        middle[[i, j]] = (vtg[[i, j]] - vtv[[i, j]] * vtg[[j, j]]) / difference;
                    }
                }
            }
        }
        let mut gradient = w.dot(&middle).dot(&v.t());
        if self.kind == Kind::Symmetric {
            let half = F::from(0.5).unwrap_or_else(F::one);
            gradient = (&gradient + &gradient.t()).mapv(|x| x * half);
        }
        ctx.append_output(gradient.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        matrix_calculus::append_unsupported_grad(
            ctx,
            "eigendecomposition: second-order differentiation is not implemented.".into(),
        );
    }
}

/// One result of the eigendecomposition of `matrix` as a tensor.
pub(crate) fn extract<'g, F: Float>(
    matrix: &Tensor<'g, F>,
    kind: Kind,
    component: Component,
) -> Tensor<'g, F> {
    Tensor::builder(matrix.graph())
        .append_input(matrix, false)
        .build(EigenExtractOp { kind, component })
}

// Public API functions

/// Compute eigenvalues and eigenvectors of a square matrix
///
/// The eigenvalues are in descending order. The eigenvectors are the columns of the second result, in
/// the same order, with length one and a positive largest element. The evaluation is an error for a
/// matrix with complex eigenvalues. Both results have gradients where the eigenvalues are different.
pub fn eigen<'g, F: Float + ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> (Tensor<'g, F>, Tensor<'g, F>) {
    (
        extract(matrix, Kind::General, Component::Values),
        extract(matrix, Kind::General, Component::Vectors),
    )
}

/// Compute only the eigenvalues of a square matrix, in descending order
///
/// The evaluation is an error for a matrix with complex eigenvalues.
pub fn eigenvalues<'g, F: Float + ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    extract(matrix, Kind::General, Component::Values)
}
