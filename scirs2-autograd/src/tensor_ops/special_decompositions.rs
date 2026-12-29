use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::Float;
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView2, Ix2};

use super::advanced_decompositions::{compute_svd_jacobi, gram_schmidt_complement, SVDResult};
use super::matrix_calculus::append_unsupported_grad;

/// Polar decomposition: A = UP where U is unitary and P is positive semidefinite
pub struct PolarDecompositionOp;

/// Extract operation for polar decomposition components
pub struct PolarExtractOp {
    pub component: usize, // 0 for U (unitary), 1 for P (positive)
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for PolarDecompositionOp {
    fn name(&self) -> &'static str {
        "PolarDecomposition"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(
                "Polar decomposition requires 2D matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let (u, p) = compute_polar_decomposition(&input_2d)?;

        ctx.append_output(u.into_dyn());
        ctx.append_output(p.into_dyn());

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "PolarDecomposition: use polar(), whose two results have gradients".into(),
        );
    }
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for PolarExtractOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(
                "Polar decomposition requires 2D matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let (u, p) = compute_polar_decomposition(&input_2d)?;

        match self.component {
            0 => ctx.append_output(u.into_dyn()),
            1 => ctx.append_output(p.into_dyn()),
            _ => {
                return Err(OpError::Other(
                    "Invalid component index for polar decomposition".into(),
                ))
            }
        }

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        let gy = *ctx.output_grad();
        let input = *ctx.input(0);
        let gx = Tensor::builder(ctx.graph())
            .append_input(input, false)
            .append_input(gy, false)
            .build(PolarBackwardOp {
                component: self.component,
            });
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Gradient of one factor of `A = U P`: inputs are `A` and the gradient of the factor.
struct PolarBackwardOp {
    component: usize,
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for PolarBackwardOp {
    fn name(&self) -> &'static str {
        "PolarBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = |i: usize| -> Result<Array2<f64>, OpError> {
            ctx.input(i)
                .into_dimensionality::<Ix2>()
                .map(|x| x.mapv(|v| v.to_f64().unwrap_or(f64::NAN)))
                .map_err(|_| OpError::IncompatibleShape("polar: gradient of a matrix".into()))
        };
        let (a, gy) = (input(0)?, input(1)?);
        let (u, sigma, vt) = polar_factors(&a)?;
        // `P = U^T A`, so that its gradient is a direct part and one through `U`
        let (direct, gu) = if self.component == 0 {
            (Array2::zeros(a.raw_dim()), gy)
        } else {
            (u.dot(&gy), a.dot(&gy.t()))
        };
        let through_u = if a.nrows() >= a.ncols() {
            polar_unitary_gradient(&u, &sigma, &vt, &gu)?
        } else {
            // `A^T = U^T (A A^T)^(1/2)`: the rows of `W^T` for the smaller side
            let w = u.dot(&vt.t());
            let transposed = u.t().to_owned();
            let gradient =
                polar_unitary_gradient(&transposed, &sigma, &w.t().to_owned(), &gu.t().to_owned())?;
            gradient.t().to_owned()
        };
        ctx.append_output(from_f64(direct + through_u)?.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(ctx, "polar: no second derivatives".into());
    }
}

/// Schur decomposition: A = QTQ^T where Q is orthogonal and T is quasi-upper triangular
pub struct SchurDecompositionOp;

/// Extract operation for Schur decomposition components
pub struct SchurExtractOp {
    pub component: usize, // 0 for Q (orthogonal), 1 for T (quasi-triangular)
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for SchurDecompositionOp {
    fn name(&self) -> &'static str {
        "SchurDecomposition"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Schur decomposition requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let (q, t) = compute_schur_decomposition(&input_2d)?;

        ctx.append_output(q.into_dyn());
        ctx.append_output(t.into_dyn());

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(ctx, "SchurDecomposition: no gradient is implemented".into());
    }
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for SchurExtractOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Schur decomposition requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let (q, t) = compute_schur_decomposition(&input_2d)?;

        match self.component {
            0 => ctx.append_output(q.into_dyn()),
            1 => ctx.append_output(t.into_dyn()),
            _ => {
                return Err(OpError::Other(
                    "Invalid component index for Schur decomposition".into(),
                ))
            }
        }

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "schur: the gradients of the factors are not implemented. For a function of the \
             eigenvalues use eigenvalues(), for a function of the matrix the functions sqrtm, \
             logm, powm and matrix_exp."
                .into(),
        );
    }
}

// Helper functions

/// Converts back from `f64`.
fn from_f64<F: Float>(x: Array2<f64>) -> Result<Array2<F>, OpError> {
    let values: Option<Vec<F>> = x.iter().map(|&v| F::from(v)).collect();
    values
        .and_then(|v| Array2::from_shape_vec(x.dim(), v).ok())
        .ok_or_else(|| OpError::Other("conversion from f64 failed".into()))
}

/// `U = W V^T`, the singular values and `V^T` of `A = W diag(sigma) V^T`
///
/// For a square singular matrix `U` is not unique; one of the orthogonal choices is returned. The
/// columns of `U` (its rows, if there are more columns than rows) are orthonormal.
fn polar_factors(a: &Array2<f64>) -> SVDResult<f64> {
    let (m, n) = a.dim();
    let k = m.min(n);
    if a.iter().any(|x| !x.is_finite()) {
        return Err(OpError::Other(
            "polar decomposition: the matrix has elements that are not finite".into(),
        ));
    }
    // The decomposition of the values compares with absolute bounds: a matrix near 1 fits them.
    let size = a.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    let size = if size > 0.0 { size } else { 1.0 };
    let (w, sigma, vt) = compute_svd_jacobi::<f64>(&a.mapv(|x| x / size).view(), false)?;

    // Directions without a singular value are completed to an orthonormal set.
    let bound = f64::EPSILON * m.max(n) as f64 * sigma.iter().fold(0.0_f64, |s, &x| s.max(x));
    let rank = sigma.iter().filter(|&&x| x > bound).count();
    let w = if rank < k {
        let mut full = Array2::<f64>::zeros((m, m));
        full.slice_mut(s![.., ..rank])
            .assign(&w.slice(s![.., ..rank]));
        gram_schmidt_complement(&mut full, rank, m);
        full.slice(s![.., ..k]).to_owned()
    } else {
        w
    };
    Ok((w.dot(&vt), sigma * size, vt))
}

/// Compute the right polar decomposition `A = U P`, `P = (AᵀA)^(1/2)`.
///
/// With the singular value decomposition `A = W Σ Vᵀ` it is `U = W Vᵀ`, `P = V Σ Vᵀ`.
fn compute_polar_decomposition<F: Float>(
    matrix: &ArrayView2<F>,
) -> Result<(Array2<F>, Array2<F>), OpError> {
    let a = matrix.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
    let (u, sigma, vt) = polar_factors(&a)?;
    let mut scaled = vt.clone();
    for (mut row, &x) in scaled.rows_mut().into_iter().zip(sigma.iter()) {
        row.mapv_inplace(|v| v * x);
    }
    Ok((from_f64(u)?, from_f64(vt.t().dot(&scaled))?))
}

/// Gradient of `U` of a matrix with at least as many rows as columns
///
/// With `dU = U S + (1 - U U^T) dA P^-1` and `S P + P S = U^T dA - dA^T U` for the skew matrix
/// `S`, which is a division by sums of singular values in the basis `V`.
fn polar_unitary_gradient(
    u: &Array2<f64>,
    sigma: &Array1<f64>,
    vt: &Array2<f64>,
    gu: &Array2<f64>,
) -> Result<Array2<f64>, OpError> {
    let n = sigma.len();
    let largest = sigma.iter().fold(0.0_f64, |m, &x| m.max(x));
    if sigma
        .iter()
        .any(|&x| x <= f64::EPSILON * u.nrows() as f64 * largest)
    {
        return Err(OpError::Other(
            "polar: the factor U of a matrix without full rank has no derivative".into(),
        ));
    }
    let m = u.t().dot(gu);
    let mut skew = vt.dot(&(&m - &m.t())).dot(&vt.t());
    for ((i, j), x) in skew.indexed_iter_mut() {
        *x /= sigma[i] + sigma[j];
    }
    let mut result = u.dot(&vt.t().dot(&skew).dot(vt));
    if u.nrows() > n {
        let outside = gu - &u.dot(&m);
        let mut scaled = vt.clone();
        for (mut row, x) in scaled.rows_mut().into_iter().zip(sigma) {
            row.mapv_inplace(|v| v / x);
        }
        result += &outside.dot(&vt.t().dot(&scaled));
    }
    Ok(result)
}

/// Real Schur decomposition `A = Q T Q^T`
fn compute_schur_decomposition<F: Float>(
    matrix: &ArrayView2<F>,
) -> Result<(Array2<F>, Array2<F>), OpError> {
    let a = matrix.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
    let (q, t) = scirs2_core::numeric::matrix_functions::real_schur(&a.view())
        .map_err(|e| OpError::Other(format!("schur: {e}")))?;
    Ok((from_f64(q)?, from_f64(t)?))
}

// Public API functions

/// Compute polar decomposition A = UP
/// where U is unitary and P is positive semidefinite
///
/// Both factors have gradients if the matrix has full rank; for other matrices the evaluation of
/// the gradient is an error.
#[allow(dead_code)]
pub fn polar<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> (Tensor<'g, F>, Tensor<'g, F>) {
    let g = matrix.graph();

    let u = Tensor::builder(g)
        .append_input(matrix, false)
        .build(PolarExtractOp { component: 0 });

    let p = Tensor::builder(g)
        .append_input(matrix, false)
        .build(PolarExtractOp { component: 1 });

    (u, p)
}

/// Compute Schur decomposition A = QTQ^T
/// where Q is orthogonal and T is quasi-upper triangular: pairs of complex eigenvalues are blocks
/// of two rows
///
/// The evaluation of a gradient is an error: it is not implemented.
#[allow(dead_code)]
pub fn schur<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> (Tensor<'g, F>, Tensor<'g, F>) {
    let g = matrix.graph();

    let q = Tensor::builder(g)
        .append_input(matrix, false)
        .build(SchurExtractOp { component: 0 });

    let t = Tensor::builder(g)
        .append_input(matrix, false)
        .build(SchurExtractOp { component: 1 });

    (q, t)
}
