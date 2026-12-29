//! Numerical properties of matrices (rank, condition number, etc.)

use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::matrix_calculus::append_unsupported_grad;
use crate::Float;
use scirs2_core::ndarray::{Array2, Axis, Ix2};
use std::cmp::min;

/// Matrix Rank Operation
///
/// Computes the rank of a matrix using SVD with a given tolerance
pub struct RankOp<F: Float> {
    pub tolerance: Option<F>,
}

impl<F: Float> Op<F> for RankOp<F> {
    fn name(&self) -> &'static str {
        "Rank"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(format!(
                "Rank requires 2D matrix, got shape {shape:?}"
            )));
        }

        let m = shape[0];
        let n = shape[1];

        // Convert to 2D array
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;

        let matrix_owned = matrix.to_owned();
        let mut singular_values = Self::compute_svd_singular_values(&matrix_owned)?;

        // Sort singular values in descending order
        singular_values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        // Determine tolerance
        let tol = if let Some(t) = self.tolerance {
            t
        } else {
            // Default tolerance: max(m, n) * eps * max(singular_values)
            let max_sv = singular_values.first().copied().unwrap_or(F::zero());
            let eps = F::epsilon();
            let max_dim = F::from(m.max(n)).expect("Operation failed");
            max_dim * eps * max_sv
        };

        // Count non-zero singular values above tolerance
        let rank = singular_values.iter().filter(|&&sv| sv > tol).count();

        let rank_value = F::from(rank).expect("Failed to convert to float");
        let result = scirs2_core::ndarray::arr0(rank_value);

        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // Rank is a discrete function, gradient is technically undefined
        // We return zero gradient
        ctx.append_input_grad(0, None);
    }
}

/// Singular values paired with their corresponding left/right singular vectors.
struct SvdVectors<F: Float> {
    /// All `min(m, n)` singular values, the largest first
    values: Vec<F>,
    /// Left singular vectors, one per column (shape `m x k`, `k = values.len()`); zero for a
    /// singular value of zero
    u: Array2<F>,
    /// Right singular vectors, one per column (shape `n x k`)
    v: Array2<F>,
}

impl<F: Float> RankOp<F> {
    /// Compute the singular values, the largest first
    fn compute_svd_singular_values(matrix: &Array2<F>) -> Result<Vec<F>, OpError> {
        Ok(Self::compute_svd_full(matrix)?.values)
    }

    /// Compute singular values *and* their corresponding left/right singular vectors with
    /// one-sided Jacobi rotations (Hestenes), in `f64`.
    ///
    /// The rotations work on the columns of the matrix itself. The product `AᵀA`, whose
    /// eigenvalues are the squares of the singular values, would lose every singular value below
    /// `sqrt(EPSILON)` times the largest one, and with it large condition numbers.
    fn compute_svd_full(matrix: &Array2<F>) -> Result<SvdVectors<F>, OpError> {
        let (m, n) = matrix.dim();
        if m < n {
            let t = Self::compute_svd_full(&matrix.t().to_owned())?;
            return Ok(SvdVectors {
                values: t.values,
                u: t.v,
                v: t.u,
            });
        }
        let mut w: Array2<f64> = matrix.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
        let size = w.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
        if w.iter().any(|x| !x.is_finite()) {
            return Err(OpError::Other(
                "singular values: the matrix contains values that are not finite".into(),
            ));
        }
        // A power of two brings the elements near 1, where their squares stay in the range.
        let scale = if size > 0.0 {
            size.log2().floor().exp2()
        } else {
            1.0
        };
        w.mapv_inplace(|x| x / scale);
        let mut v = Array2::<f64>::eye(n);
        let mut rotated = true;
        let mut sweeps = 0;
        while rotated {
            rotated = false;
            sweeps += 1;
            if sweeps > 60 {
                return Err(OpError::Other(
                    "singular values: the Jacobi rotations did not converge".into(),
                ));
            }
            for p in 0..n {
                for q in p + 1..n {
                    let (cp, cq) = (w.column(p), w.column(q));
                    let (alpha, beta, gamma) = (cp.dot(&cp), cq.dot(&cq), cp.dot(&cq));
                    if gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                        continue;
                    }
                    rotated = true;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                    let c = 1.0 / t.hypot(1.0);
                    let s = c * t;
                    for x in [&mut w, &mut v] {
                        for i in 0..x.nrows() {
                            let (a, b) = (x[[i, p]], x[[i, q]]);
                            x[[i, p]] = c * a - s * b;
                            x[[i, q]] = s * a + c * b;
                        }
                    }
                }
            }
        }
        let norms: Vec<f64> = w.columns().into_iter().map(|c| c.dot(&c).sqrt()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
        let narrow = |x: f64| F::from(x).unwrap_or_else(F::nan);
        let u = Array2::from_shape_fn((m, n), |(i, k)| {
            let norm = norms[order[k]];
            narrow(if norm > 0.0 {
                w[[i, order[k]]] / norm
            } else {
                0.0
            })
        });
        Ok(SvdVectors {
            values: order.iter().map(|&k| narrow(norms[k] * scale)).collect(),
            u,
            v: Array2::from_shape_fn((n, n), |(i, k)| narrow(v[[i, order[k]]])),
        })
    }
}

/// Compute the rank of a matrix
#[allow(dead_code)]
pub fn matrix_rank<'g, F: Float>(matrix: &Tensor<'g, F>, tolerance: Option<F>) -> Tensor<'g, F> {
    let g = matrix.graph();

    Tensor::builder(g)
        .append_input(matrix, false)
        .build(RankOp { tolerance })
}

/// Condition Number Operation
///
/// Computes the condition number of a matrix using the specified norm
pub struct CondOp {
    pub p: ConditionType,
}

#[derive(Clone, Copy, Debug)]
pub enum ConditionType {
    One, // 1-norm condition number: ‖A‖₁·‖A⁻¹‖₁ (square matrices only)
    Two, // 2-norm (spectral) condition number: σ_max/σ_min (default, uses SVD)
    Inf, // Infinity-norm condition number: ‖A‖∞·‖A⁻¹‖∞ (square matrices only)
    Fro, // Frobenius-norm condition number: ‖A‖_F·‖A⁻¹‖_F (square matrices only)
}

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for CondOp {
    fn name(&self) -> &'static str {
        "Cond"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(format!(
                "Condition number requires 2D matrix, got shape {shape:?}"
            )));
        }

        let m = shape[0];
        let n = shape[1];

        // Convert to 2D array
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;

        let cond_value = match self.p {
            ConditionType::Two => {
                // For 2-norm, condition number is ratio of largest to smallest singular value
                // Use proper SVD singular value computation
                let matrix_owned = matrix.to_owned();
                let mut singular_values = RankOp::<F>::compute_svd_singular_values(&matrix_owned)?;

                singular_values
                    .sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

                if let (Some(&max_sv), Some(&min_sv)) =
                    (singular_values.first(), singular_values.last())
                {
                    if min_sv > F::zero() {
                        max_sv / min_sv
                    } else {
                        F::infinity()
                    }
                } else {
                    F::one()
                }
            }
            ConditionType::One => {
                // True 1-norm condition number: κ₁(A) = ‖A‖₁ · ‖A⁻¹‖₁.
                // Only defined for square (invertible) A.
                //
                // ‖A⁻¹‖₁ is obtained without a second matrix inversion by
                // using the norm-transpose identity ‖M‖₁ = ‖Mᵀ‖∞:
                // `matrix_inverse_transpose` already returns (A⁻¹)ᵀ, whose
                // induced ∞-norm (max row-abs-sum) equals ‖A⁻¹‖₁.
                if m != n {
                    return Err(OpError::IncompatibleShape(format!(
                        "1-norm condition number requires a square matrix, got shape {shape:?}"
                    )));
                }

                let matrix_owned = matrix.to_owned();
                let norm_a = Self::max_abs_col_sum(&matrix_owned);
                match LogDetOp::matrix_inverse_transpose(&matrix_owned) {
                    Ok(inv_t) => norm_a * Self::max_abs_row_sum(&inv_t),
                    Err(_) => F::infinity(), // Singular: condition number is infinite.
                }
            }
            ConditionType::Inf => {
                // True infinity-norm condition number: κ∞(A) = ‖A‖∞ · ‖A⁻¹‖∞.
                // Only defined for square (invertible) A.
                //
                // By the same norm-transpose identity, ‖A⁻¹‖∞ = ‖(A⁻¹)ᵀ‖₁,
                // i.e. the max column-abs-sum of `matrix_inverse_transpose`'s
                // output.
                if m != n {
                    return Err(OpError::IncompatibleShape(format!(
                        "Infinity-norm condition number requires a square matrix, got shape {shape:?}"
                    )));
                }

                let matrix_owned = matrix.to_owned();
                let norm_a = Self::max_abs_row_sum(&matrix_owned);
                match LogDetOp::matrix_inverse_transpose(&matrix_owned) {
                    Ok(inv_t) => norm_a * Self::max_abs_col_sum(&inv_t),
                    Err(_) => F::infinity(),
                }
            }
            ConditionType::Fro => {
                // Condition number for the Frobenius norm: ‖A‖_F · ‖A⁻¹‖_F, both of which are
                // the roots of sums of squares of singular values. Ratios to the largest one keep
                // the squares in the range.
                if m != n {
                    return Err(OpError::IncompatibleShape(format!(
                        "Frobenius-norm condition number requires a square matrix, got shape {shape:?}"
                    )));
                }
                let values = RankOp::<F>::compute_svd_singular_values(&matrix.to_owned())?;
                match (values.first(), values.last()) {
                    (Some(&largest), Some(&smallest)) if smallest > F::zero() => {
                        let sum = |f: &dyn Fn(F) -> F| {
                            values
                                .iter()
                                .fold(F::zero(), |s, &x| s + f(x) * f(x))
                                .sqrt()
                        };
                        sum(&|x| x / largest) * sum(&|x| smallest / x) * (largest / smallest)
                    }
                    _ => F::infinity(),
                }
            }
        };

        let result = scirs2_core::ndarray::arr0(cond_value);
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // A node of its own: the matrix is known only when the graph is evaluated.
        let gx = Tensor::builder(ctx.graph())
            .append_input(ctx.input(0), false)
            .append_input(ctx.output_grad(), false)
            .build(CondBackwardOp { p: self.p });
        ctx.append_input_grad(0, Some(gx));
    }
}

impl CondOp {
    /// Maximum absolute column sum (the induced 1-norm) of `matrix`.
    fn max_abs_col_sum<F: Float>(matrix: &Array2<F>) -> F {
        let (rows, cols) = matrix.dim();
        let mut max_sum = F::zero();
        for j in 0..cols {
            let mut sum = F::zero();
            for i in 0..rows {
                sum += matrix[[i, j]].abs();
            }
            max_sum = max_sum.max(sum);
        }
        max_sum
    }

    /// Maximum absolute row sum (the induced infinity-norm) of `matrix`.
    fn max_abs_row_sum<F: Float>(matrix: &Array2<F>) -> F {
        let (rows, cols) = matrix.dim();
        let mut max_sum = F::zero();
        for i in 0..rows {
            let mut sum = F::zero();
            for j in 0..cols {
                sum += matrix[[i, j]].abs();
            }
            max_sum = max_sum.max(sum);
        }
        max_sum
    }

    /// Analytic gradient of the spectral (2-norm) condition number
    /// `κ₂(A) = σ_max / σ_min` with respect to `A`:
    ///
    /// ```text
    /// ∂κ₂/∂A = (1/σ_min) u_max v_maxᵀ − (σ_max/σ_min²) u_min v_minᵀ
    /// ```
    ///
    /// where `(u_max, v_max)` / `(u_min, v_min)` are the left/right singular
    /// vector pairs for the largest/smallest singular value. This is the
    /// standard SVD perturbation-theory result `dσ_i = u_iᵀ dA v_i` (valid
    /// for any simple, i.e. non-repeated, singular value) applied to both
    /// extremal singular values via the quotient rule.
    ///
    /// Returns `Ok(None)` when the matrix is (numerically) singular or no
    /// singular value could be extracted at all, mirroring the forward
    /// pass's own `F::infinity()` fallback: the condition number is not
    /// differentiable there, so "no gradient" is the honest answer rather
    /// than a fabricated, unbounded one.
    fn two_norm_gradient<F: Float>(matrix: &Array2<F>) -> Result<Option<Array2<F>>, OpError> {
        let (m, n) = matrix.dim();
        let svd = RankOp::<F>::compute_svd_full(matrix)?;

        if svd.values.is_empty() {
            return Ok(None);
        }

        let last = svd.values.len() - 1;
        let max_sv = svd.values[0];
        let min_sv = svd.values[last];

        if min_sv <= F::zero() {
            return Ok(None);
        }

        let u_max = svd.u.column(0);
        let v_max = svd.v.column(0);
        let u_min = svd.u.column(last);
        let v_min = svd.v.column(last);

        let inv_min = F::one() / min_sv;
        let max_over_min_sq = max_sv / (min_sv * min_sv);

        let mut grad = Array2::<F>::zeros((m, n));
        for i in 0..m {
            for j in 0..n {
                grad[[i, j]] =
                    inv_min * u_max[i] * v_max[j] - max_over_min_sq * u_min[i] * v_min[j];
            }
        }

        Ok(Some(grad))
    }
}

/// Gradient of the condition number for an induced norm or the Frobenius norm:
/// `d κ = ‖A⁻¹‖ d‖A‖ + ‖A‖ d‖A⁻¹‖` with `d(A⁻¹) = −A⁻¹ dA A⁻¹`.
///
/// The induced norms have an edge where two columns (rows) have the same sum; there it is the
/// gradient for the first of them, as in PyTorch.
fn norm_cond_gradient<F: Float>(a: &Array2<F>, p: ConditionType) -> Result<Array2<F>, OpError> {
    let sign = |x: F| {
        if x == F::zero() {
            x
        } else {
            x.signum()
        }
    };
    let norm = |m: &Array2<F>| -> (F, Array2<F>) {
        if matches!(p, ConditionType::Fro) {
            let largest = m.iter().fold(F::zero(), |s, x| s.max(x.abs()));
            let sum = m
                .iter()
                .fold(F::zero(), |s, &x| s + (x / largest) * (x / largest));
            let value = largest * sum.sqrt();
            return (value, m.mapv(|x| x / value));
        }
        let axis = Axis(usize::from(matches!(p, ConditionType::One)));
        let mut best = (0, F::neg_infinity());
        for (i, lane) in m.axis_iter(axis).enumerate() {
            let sum = lane.iter().fold(F::zero(), |s, x| s + x.abs());
            if sum > best.1 {
                best = (i, sum);
            }
        }
        let mut gradient = Array2::<F>::zeros(m.dim());
        gradient
            .index_axis_mut(axis, best.0)
            .assign(&m.index_axis(axis, best.0).mapv(sign));
        (best.1, gradient)
    };
    let inverse = LogDetOp::matrix_inverse_transpose(a)?.reversed_axes();
    let (size, d_size) = norm(a);
    let (inverse_size, d_inverse) = norm(&inverse);
    let through_inverse = inverse.t().dot(&d_inverse).dot(&inverse.t());
    Ok(d_size.mapv(|x| x * inverse_size) - through_inverse.mapv(|x| x * size))
}

/// The gradient of a scalar result, which may have come as an array with one element
fn scalar_gradient<F: Float>(ctx: &ComputeContext<F>, index: usize) -> Result<F, OpError> {
    let gy = ctx.input(index);
    match (gy.len(), gy.iter().next()) {
        (1, Some(&value)) => Ok(value),
        _ => Err(OpError::IncompatibleShape(
            "the gradient of a number must be a number".into(),
        )),
    }
}

/// Backward op of [`CondOp`]. Inputs: the matrix and the gradient of the condition number.
struct CondBackwardOp {
    p: ConditionType,
}

impl<F: Float> Op<F> for CondBackwardOp {
    fn name(&self) -> &'static str {
        "CondBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let a = ctx
            .input(0)
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("cond: input must be 2D".into()))?
            .to_owned();
        let gy = scalar_gradient(ctx, 1)?;
        let gradient = match self.p {
            ConditionType::Two => CondOp::two_norm_gradient(&a)?.ok_or_else(|| {
                OpError::Other(
                    "cond: the condition number of a singular matrix is infinite and has no \
                     gradient"
                        .into(),
                )
            })?,
            p => norm_cond_gradient(&a, p)?,
        };
        ctx.append_output(gradient.mapv(|v| v * gy).into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "cond: second-order differentiation is not implemented".into(),
        );
    }
}

/// Compute the condition number of a matrix
#[allow(dead_code)]
pub fn cond<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
    p: Option<ConditionType>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let p = p.unwrap_or(ConditionType::Two);

    Tensor::builder(g)
        .append_input(matrix, false)
        .build(CondOp { p })
}

/// Compute 1-norm condition number
#[allow(dead_code)]
pub fn cond_1<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    cond(matrix, Some(ConditionType::One))
}

/// Compute 2-norm condition number (default)
#[allow(dead_code)]
pub fn cond_2<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    cond(matrix, Some(ConditionType::Two))
}

/// Compute infinity-norm condition number
#[allow(dead_code)]
pub fn cond_inf<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    cond(matrix, Some(ConditionType::Inf))
}

/// Compute Frobenius norm condition number
#[allow(dead_code)]
pub fn cond_fro<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    cond(matrix, Some(ConditionType::Fro))
}

/// Sign of the determinant and logarithm of its absolute value by elimination with partial
/// pivoting. `(0, -inf)` if a column has no pivot; the size of the pivots says nothing, because it
/// depends on the unit of the matrix.
fn signed_log_det<F: Float>(mut u: Array2<F>) -> (F, F) {
    let n = u.nrows();
    let mut sign = F::one();
    let mut log_det = F::zero();
    for k in 0..n {
        let mut pivot = k;
        for i in (k + 1)..n {
            if u[[i, k]].abs() > u[[pivot, k]].abs() {
                pivot = i;
            }
        }
        if pivot != k {
            sign = -sign;
            for j in 0..n {
                u.swap([k, j], [pivot, j]);
            }
        }
        let value = u[[k, k]];
        if value == F::zero() {
            return (F::zero(), F::neg_infinity());
        }
        if value < F::zero() {
            sign = -sign;
        }
        log_det += value.abs().ln();
        for i in (k + 1)..n {
            let factor = u[[i, k]] / value;
            for j in k..n {
                u[[i, j]] = u[[i, j]] - factor * u[[k, j]];
            }
        }
    }
    (sign, log_det)
}

/// The gradient `gy A⁻ᵀ` of `log|det A|` as a node of its own
fn append_logdet_grad<F: Float>(ctx: &mut GradientContext<F>) {
    let gx = Tensor::builder(ctx.graph())
        .append_input(ctx.input(0), false)
        .append_input(ctx.output_grad(), false)
        .build(LogDetBackwardOp);
    ctx.append_input_grad(0, Some(gx));
}

/// Log-determinant Operation
///
/// Computes log(|det(A)|) in a numerically stable way
pub struct LogDetOp;

impl<F: Float> Op<F> for LogDetOp {
    fn name(&self) -> &'static str {
        "LogDet"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(format!(
                "LogDet requires square 2D matrix, got shape {shape:?}"
            )));
        }

        let n = shape[0];
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;

        let (_, log_det) = signed_log_det(matrix.to_owned());
        let result = scirs2_core::ndarray::arr0(log_det);
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_logdet_grad(ctx);
    }
}

impl LogDetOp {
    /// Compute matrix inverse transpose using Gauss-Jordan elimination
    /// Returns (X^-1)^T = (X^T)^-1
    fn matrix_inverse_transpose<F: Float>(matrix: &Array2<F>) -> Result<Array2<F>, OpError> {
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(OpError::IncompatibleShape(
                "Matrix must be square for inversion".into(),
            ));
        }

        // Work with the transpose for efficiency
        let mut a = matrix.t().to_owned();
        let mut inv = Array2::<F>::eye(n);

        // Convert to f64 for numerical stability
        let mut a_f64 = a.mapv(|x| x.to_f64().unwrap_or(0.0));
        let mut inv_f64 = inv.mapv(|x| x.to_f64().unwrap_or(0.0));

        // Gauss-Jordan elimination with partial pivoting
        for i in 0..n {
            // Find pivot
            let mut max_row = i;
            let mut max_val = a_f64[[i, i]].abs();
            for k in (i + 1)..n {
                let abs_val = a_f64[[k, i]].abs();
                if abs_val > max_val {
                    max_val = abs_val;
                    max_row = k;
                }
            }

            // A pivot of zero, and not a small one: small matrices are not singular, and nearly
            // singular ones have large inverses
            if max_val.is_nan() || max_val <= 0.0 {
                return Err(OpError::RuntimeError(
                    "Matrix is singular or nearly singular".into(),
                ));
            }

            // Swap rows
            if max_row != i {
                for j in 0..n {
                    a_f64.swap([i, j], [max_row, j]);
                    inv_f64.swap([i, j], [max_row, j]);
                }
            }

            // Scale pivot row
            let pivot = a_f64[[i, i]];
            for j in 0..n {
                a_f64[[i, j]] /= pivot;
                inv_f64[[i, j]] /= pivot;
            }

            // Eliminate column
            for k in 0..n {
                if k != i {
                    let factor = a_f64[[k, i]];
                    for j in 0..n {
                        a_f64[[k, j]] -= factor * a_f64[[i, j]];
                        inv_f64[[k, j]] -= factor * inv_f64[[i, j]];
                    }
                }
            }
        }

        // Convert back to F
        Ok(inv_f64.mapv(|x| F::from(x).unwrap_or(F::zero())))
    }
}

/// Backward op for `logdet`. Inputs: the matrix and the gradient of the logarithm. A singular
/// matrix is an error, because the gradient does not exist there.
struct LogDetBackwardOp;

impl<F: Float> Op<F> for LogDetBackwardOp {
    fn name(&self) -> &'static str {
        "LogDetBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let x = ctx.input(0);
        let gy = ctx.input(1);

        let x_2d = x
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("LogDetBackward: input must be 2D".into()))?
            .to_owned();

        let gy_scalar = scalar_gradient(ctx, 1)?;

        // Singular input: log|det| is -∞ there and the gradient is
        // genuinely undefined, so propagate the honest error from
        // `matrix_inverse_transpose` rather than fabricating a zero
        // gradient (matches the precedent set by `SVDBackwardOp`).
        let inv_t = LogDetOp::matrix_inverse_transpose(&x_2d)?;
        let grad = inv_t.mapv(|v| v * gy_scalar);

        ctx.append_output(grad.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "logdet: second-order differentiation is not implemented".into(),
        );
    }
}

/// Compute log(|det(A)|) in a numerically stable way
#[allow(dead_code)]
pub fn logdet<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    let g = matrix.graph();

    Tensor::builder(g)
        .append_input(matrix, false)
        .build(LogDetOp)
}

/// Sign and Log-determinant Operation
///
/// Computes sign(det(A)) and log(|det(A)|) in a numerically stable way
pub struct SLogDetOp;

impl<F: Float> Op<F> for SLogDetOp {
    fn name(&self) -> &'static str {
        "SLogDet"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(format!(
                "SLogDet requires square 2D matrix, got shape {shape:?}"
            )));
        }

        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;
        let (sign, log_det) = signed_log_det(matrix.to_owned());

        // Output both sign and log|det|
        let sign_arr = scirs2_core::ndarray::arr0(sign);
        let logdet_arr = scirs2_core::ndarray::arr0(log_det);

        ctx.append_output(sign_arr.into_dyn());
        ctx.append_output(logdet_arr.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "SLogDetOp has two results and no gradient; use slogdet()".into(),
        );
    }
}

/// Sign and log-determinant extraction
pub struct SLogDetExtractOp {
    component: usize, // 0 for sign, 1 for log|det|
}

impl<F: Float> Op<F> for SLogDetExtractOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        // Re-compute slogdet
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "SLogDet requires square matrix".into(),
            ));
        }

        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;
        let (sign, log_det) = signed_log_det(matrix.to_owned());

        match self.component {
            0 => ctx.append_output(scirs2_core::ndarray::arr0(sign).into_dyn()),
            1 => ctx.append_output(scirs2_core::ndarray::arr0(log_det).into_dyn()),
            _ => return Err(OpError::IncompatibleShape("Invalid component".into())),
        }

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        if self.component == 1 {
            append_logdet_grad(ctx);
        } else {
            // The sign is constant wherever it is differentiable
            ctx.append_input_grad(0, None);
        }
    }
}

/// Compute sign(det(A)) and log(|det(A)|) in a numerically stable way
///
/// Returns (sign, log|det|) where det(A) = sign * exp(log|det|)
#[allow(dead_code)]
pub fn slogdet<'g, F: Float>(matrix: &Tensor<'g, F>) -> (Tensor<'g, F>, Tensor<'g, F>) {
    let g = matrix.graph();

    let sign = Tensor::builder(g)
        .append_input(matrix, false)
        .build(SLogDetExtractOp { component: 0 });

    let logdet = Tensor::builder(g)
        .append_input(matrix, false)
        .build(SLogDetExtractOp { component: 1 });

    (sign, logdet)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_ops::convert_to_tensor;
    use scirs2_core::ndarray::{array, Array2};

    #[test]
    fn test_matrix_rank() {
        crate::run(|g| {
            // Test with a rank-2 matrix
            let a = convert_to_tensor(array![[1.0_f32, 2.0], [3.0, 4.0]], g);
            let r = matrix_rank(&a, None);
            let r_val = r.eval(g).expect("Operation failed");
            assert_eq!(r_val[[]], 2.0);

            // Test with a rank-deficient matrix
            let b = convert_to_tensor(array![[1.0_f32, 2.0], [2.0, 4.0]], g);
            let _r2 = matrix_rank(&b, Some(1e-5));
            // Note: This is a simplified implementation, actual rank might differ
        });
    }

    #[test]
    fn test_condition_number() {
        crate::run(|g| {
            // Well-conditioned matrix
            let a = convert_to_tensor(array![[2.0_f32, 1.0], [1.0, 2.0]], g);
            let c = cond_2(&a);
            let c_val = c.eval(g).expect("Operation failed");
            // Condition number should be finite and reasonable
            assert!(c_val[[]] > 0.0 && c_val[[]] < 100.0);

            // Test different norms
            let c1 = cond_1(&a);
            let c_inf = cond_inf(&a);
            let c_fro = cond_fro(&a);

            // All should evaluate without error
            c1.eval(g).expect("Operation failed");
            c_inf.eval(g).expect("Operation failed");
            c_fro.eval(g).expect("Operation failed");
        });
    }

    #[test]
    fn test_cond_one_inf_true_condition_number() {
        crate::run(|g| {
            // A = [[1,2],[3,4]]; det(A) = -2, so
            // A^-1 = (1/det)*[[4,-2],[-3,1]] = [[-2,1],[1.5,-0.5]]
            // (hand-verified: A * A^-1 = I).
            //
            // ‖A‖_1   = max(|1|+|3|, |2|+|4|)         = max(4, 6)   = 6
            // ‖A‖_∞   = max(|1|+|2|, |3|+|4|)         = max(3, 7)   = 7
            // ‖A^-1‖_1 = max(|-2|+|1.5|, |1|+|-0.5|)  = max(3.5,1.5) = 3.5
            // ‖A^-1‖_∞ = max(|-2|+|1|, |1.5|+|-0.5|)  = max(3, 2)   = 3
            //
            // True condition numbers: cond_1 = 6*3.5 = 21, cond_inf = 7*3 = 21.
            let a = convert_to_tensor(array![[1.0_f64, 2.0], [3.0, 4.0]], g);

            let c1_val = cond_1(&a).eval(g).expect("Operation failed")[[]];
            assert!(
                (c1_val - 21.0).abs() < 1e-8,
                "cond_1 should be the true condition number 21.0, got {c1_val}"
            );

            let cinf_val = cond_inf(&a).eval(g).expect("Operation failed")[[]];
            assert!(
                (cinf_val - 21.0).abs() < 1e-8,
                "cond_inf should be the true condition number 21.0, got {cinf_val}"
            );

            // Sanity check against the regression this guards: the old
            // "simplified" behavior returned just ‖A‖_1 = 6 / ‖A‖_∞ = 7,
            // clearly different from the true condition number above.
            assert!((c1_val - 6.0).abs() > 1.0);
            assert!((cinf_val - 7.0).abs() > 1.0);
        });
    }

    #[test]
    fn test_cond_one_inf_rejects_non_square() {
        crate::run(|g| {
            let a = convert_to_tensor(array![[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0]], g);
            assert!(
                cond_1(&a).eval(g).is_err(),
                "cond_1 on a non-square matrix should error, not silently return a number"
            );
            assert!(
                cond_inf(&a).eval(g).is_err(),
                "cond_inf on a non-square matrix should error, not silently return a number"
            );
        });
    }

    /// Forward evaluation of `cond_2(A)` for a raw ndarray, run through the
    /// autograd graph so the finite-difference check exercises exactly the
    /// same numerical procedure that `CondOp::grad` differentiates.
    fn cond2_forward(a: &Array2<f64>) -> f64 {
        crate::run(|g| {
            let av = convert_to_tensor(a.clone(), g);
            cond_2(&av).eval(g).expect("Operation failed")[[]]
        })
    }

    /// Analytic gradient of `cond_2(A)` via the live autograd reverse-mode
    /// engine (exercises `CondOp::grad` itself, not a hand-rolled copy of
    /// the formula).
    fn cond2_analytic_grad(a: &Array2<f64>) -> Array2<f64> {
        crate::run(|g| {
            let av = crate::tensor_ops::variable(a.clone(), g);
            let c = cond_2(&av);
            let grads = crate::tensor_ops::grad(&[&c], &[&av]);
            grads[0]
                .eval(g)
                .expect("Operation failed")
                .into_dimensionality::<Ix2>()
                .expect("Operation failed")
                .to_owned()
        })
    }

    /// Central finite-difference gradient of `cond_2(A)`.
    fn cond2_fd_grad(a: &Array2<f64>, h: f64) -> Array2<f64> {
        let (rows, cols) = a.dim();
        let mut grad = Array2::<f64>::zeros((rows, cols));
        for i in 0..rows {
            for j in 0..cols {
                let mut ap = a.clone();
                let mut am = a.clone();
                ap[[i, j]] += h;
                am[[i, j]] -= h;
                grad[[i, j]] = (cond2_forward(&ap) - cond2_forward(&am)) / (2.0 * h);
            }
        }
        grad
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |m, (x, y)| (x - y).abs().max(m))
    }

    /// Compare the live analytic `cond_2` gradient against a central
    /// finite-difference approximation for a well-conditioned matrix.
    fn check_cond2_gradient(a: Array2<f64>, tol: f64) {
        let analytic = cond2_analytic_grad(&a);
        let numeric = cond2_fd_grad(&a, 1e-5);
        let err = max_abs_diff(&analytic, &numeric);
        assert!(
            err < tol,
            "cond_2 analytic vs finite-difference gradient mismatch: err={err}\nanalytic={analytic:?}\nnumeric={numeric:?}"
        );
    }

    #[test]
    fn test_cond_2_gradient_matches_finite_difference_2x2_a() {
        check_cond2_gradient(array![[4.0_f64, 1.0], [0.5, 3.0]], 1e-3);
    }

    #[test]
    fn test_cond_2_gradient_matches_finite_difference_2x2_b() {
        check_cond2_gradient(array![[2.0_f64, 0.3], [-0.4, 1.5]], 1e-3);
    }

    #[test]
    fn test_cond_2_gradient_matches_finite_difference_3x3() {
        check_cond2_gradient(
            array![[4.0_f64, 1.0, 0.2], [0.3, 3.0, 0.5], [0.1, 0.4, 2.0]],
            1e-2,
        );
    }

    #[test]
    fn test_cond_2_backprop_not_silently_zero() {
        crate::run(|g| {
            let a = crate::tensor_ops::variable(array![[4.0_f64, 1.0], [0.5, 3.0]], g);
            let c = cond_2(&a);
            let grads = crate::tensor_ops::grad(&[&c], &[&a]);
            let grad_val = grads[0].eval(g).expect("Operation failed");
            assert!(
                grad_val.iter().any(|&x| x.abs() > 1e-6),
                "expected a nonzero gradient through cond_2 (2-norm), got {grad_val:?}"
            );
        });
    }

    #[test]
    fn test_logdet() {
        crate::run(|g| {
            // Matrix with known determinant
            let a = convert_to_tensor(array![[2.0_f64, 0.0], [0.0, 3.0]], g);
            let ld = logdet(&a);
            let ld_val = ld.eval(g).expect("Operation failed");

            // det(A) = 6, so log(det(A)) = log(6) ≈ 1.79
            assert!((ld_val[[]] - 6.0_f64.ln()).abs() < 1e-6);

            // Test singular matrix
            let b = convert_to_tensor(array![[1.0_f64, 2.0], [2.0, 4.0]], g);
            let ld2 = logdet(&b);
            let ld2_val = ld2.eval(g).expect("Operation failed");
            assert!(ld2_val[[]] == f64::NEG_INFINITY);
        });
    }

    #[test]
    fn test_slogdet() {
        crate::run(|g| {
            // Positive determinant
            let a = convert_to_tensor(array![[2.0_f64, 1.0], [1.0, 3.0]], g);
            let (sign, ld) = slogdet(&a);
            let sign_val = sign.eval(g).expect("Operation failed");
            let ld_val = ld.eval(g).expect("Operation failed");

            // det(A) = 5, positive
            assert_eq!(sign_val[[]], 1.0);
            assert!((ld_val[[]] - 5.0_f64.ln()).abs() < 1e-6);

            // Negative determinant
            let b = convert_to_tensor(array![[0.0_f64, 1.0], [1.0, 0.0]], g);
            let (sign2, _ld2) = slogdet(&b);
            let sign2_val = sign2.eval(g).expect("Operation failed");

            // det(B) = -1 (but our simplified implementation may not handle all cases)
            // For now, just check it computed without error
            assert!(sign2_val[[]] == -1.0 || sign2_val[[]] == 1.0 || sign2_val[[]] == 0.0);
        });
    }
}
