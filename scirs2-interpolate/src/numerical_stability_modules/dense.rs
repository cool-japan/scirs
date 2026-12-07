//! Dense direct factorizations used by the stability-monitored solvers
//!
//! This module contains the small dense linear-algebra kernels that the rest of the
//! stability machinery (condition estimation, solvers, regularization checks) and the
//! radial-basis-function interpolators build upon:
//!
//! * [`LuFactorization`] – LU with partial (row) pivoting, triangular solves with `A` and
//!   `Aᵀ`, iterative refinement and the Hager/Higham estimator of `‖A⁻¹‖₁`;
//! * [`cholesky_factor`] / [`cholesky_solve`] – Cholesky factorization of symmetric positive
//!   definite matrices (the decision "is this matrix positive definite" is "symmetric and the
//!   factorization succeeds");
//! * [`HouseholderQr`] – QR factorization with Householder reflections (least squares and
//!   square solves);
//! * [`singular_values`] – singular values by one-sided Jacobi (Hestenes) iteration, which is
//!   accurate to high *relative* accuracy for the smallest singular values as well.
//!
//! # Singularity test
//!
//! A pivot `u_kk` (LU) or diagonal entry `r_kk` (QR) is "at rounding level" when
//! `|u_kk| <= n * eps * max|A_ij|`.  The test is relative to the matrix, so it does not depend
//! on the overall scale of the data: multiplying the matrix by `2^k` multiplies the pivots by
//! `2^k` and does not change the verdict.  A matrix that fails the test is reported as an
//! error; nothing is regularized silently.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

use super::types::machine_epsilon;
use crate::error::{InterpolateError, InterpolateResult};

/// Largest absolute value of the entries of `matrix` (0 for an empty matrix).
pub fn max_abs_entry<F: Float>(matrix: &ArrayView2<F>) -> F {
    matrix.iter().fold(F::zero(), |m, v| m.max(v.abs()))
}

/// `value` as `f64` (NaN if not representable), for messages.
pub fn f64_of<F: Float>(value: F) -> f64 {
    value.to_f64().unwrap_or(f64::NAN)
}

fn to_float<F: Float + FromPrimitive>(value: usize) -> F {
    F::from_usize(value).unwrap_or_else(F::one)
}

/// Rounding-level threshold `n * eps * max|A|` used for the pivot tests.
pub fn pivot_threshold<F: Float + FromPrimitive>(n: usize, max_abs: F) -> F {
    to_float::<F>(n) * machine_epsilon::<F>() * max_abs
}

fn check_finite<F: Float>(matrix: &ArrayView2<F>, what: &str) -> InterpolateResult<()> {
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::NumericalInstability {
            message: format!("{what}: the matrix contains NaN or infinite entries"),
        });
    }
    Ok(())
}

/// LU factorization `P A = L U` with partial (row) pivoting of a square matrix.
#[derive(Debug, Clone)]
pub struct LuFactorization<F> {
    /// Compact factors: `L` (unit diagonal, strictly lower part) and `U` (upper part).
    lu: Array2<F>,
    /// Row `i` of `P A` is row `permutation[i]` of `A`.
    permutation: Vec<usize>,
    /// Largest absolute entry of the factorized matrix.
    max_abs: F,
    /// Smallest `|u_kk|`.
    min_abs_pivot: F,
}

impl<F> LuFactorization<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// Factorize `matrix`; an error is returned when it is not square, contains non-finite
    /// entries, or is numerically singular (a pivot with `|u_kk| <= n * eps * max|A|`).
    pub fn factor(matrix: &ArrayView2<F>) -> InterpolateResult<Self> {
        let n = matrix.nrows();
        if matrix.ncols() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: "square matrix".to_string(),
                actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                object: "LU factorization".to_string(),
            });
        }
        if n == 0 {
            return Err(InterpolateError::InvalidInput {
                message: "cannot factorize an empty matrix".to_string(),
            });
        }
        check_finite(matrix, "LU factorization")?;

        let max_abs = max_abs_entry(matrix);
        let threshold = pivot_threshold(n, max_abs);
        let mut lu = matrix.to_owned();
        let mut permutation: Vec<usize> = (0..n).collect();
        let mut min_abs_pivot = F::infinity();

        for k in 0..n {
            let mut pivot_row = k;
            let mut pivot_abs = lu[(k, k)].abs();
            for i in (k + 1)..n {
                let value = lu[(i, k)].abs();
                if value > pivot_abs {
                    pivot_abs = value;
                    pivot_row = i;
                }
            }
            if pivot_abs <= threshold {
                return Err(InterpolateError::NumericalInstability {
                    message: format!(
                        "the matrix is numerically singular: pivot {k} of {n} is {:.3e}, \
                         not larger than n*eps*max|A| = {:.3e}. Remove duplicate or \
                         nearly coincident data points, use a larger shape parameter, or add an \
                         explicit regularization (smoothing) term",
                        f64_of(pivot_abs),
                        f64_of(threshold)
                    ),
                });
            }
            if pivot_row != k {
                for j in 0..n {
                    let tmp = lu[(k, j)];
                    lu[(k, j)] = lu[(pivot_row, j)];
                    lu[(pivot_row, j)] = tmp;
                }
                permutation.swap(k, pivot_row);
            }
            min_abs_pivot = min_abs_pivot.min(pivot_abs);
            let pivot = lu[(k, k)];
            for i in (k + 1)..n {
                let factor = lu[(i, k)] / pivot;
                lu[(i, k)] = factor;
                if factor != F::zero() {
                    for j in (k + 1)..n {
                        let ukj = lu[(k, j)];
                        lu[(i, j)] -= factor * ukj;
                    }
                }
            }
        }

        Ok(Self {
            lu,
            permutation,
            max_abs,
            min_abs_pivot,
        })
    }

    /// Order of the factorized matrix.
    pub fn dim(&self) -> usize {
        self.lu.nrows()
    }

    /// Compact `L`/`U` factors.
    pub fn factors(&self) -> &Array2<F> {
        &self.lu
    }

    /// Row permutation: row `i` of `P A` is row `permutation()[i]` of `A`.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    /// Smallest `|u_kk|` relative to the largest entry of the matrix.
    pub fn min_relative_pivot(&self) -> F {
        self.min_abs_pivot / self.max_abs
    }

    /// Solve `A x = rhs` (plain forward / backward substitution, no refinement).
    pub fn solve(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let n = self.dim();
        if rhs.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "right-hand side vector".to_string(),
            });
        }
        let mut x = Array1::<F>::zeros(n);
        for i in 0..n {
            let mut sum = rhs[self.permutation[i]];
            for j in 0..i {
                sum -= self.lu[(i, j)] * x[j];
            }
            x[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = x[i];
            for j in (i + 1)..n {
                sum -= self.lu[(i, j)] * x[j];
            }
            x[i] = sum / self.lu[(i, i)];
        }
        Ok(x)
    }

    /// Solve `Aᵀ x = rhs`.
    pub fn solve_transposed(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let n = self.dim();
        if rhs.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "right-hand side vector".to_string(),
            });
        }
        // A = P^T L U  =>  A^T = U^T L^T P : solve U^T w = b, L^T v = w, x = P^T v.
        let mut w = Array1::<F>::zeros(n);
        for i in 0..n {
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= self.lu[(j, i)] * w[j];
            }
            w[i] = sum / self.lu[(i, i)];
        }
        for i in (0..n).rev() {
            let mut sum = w[i];
            for j in (i + 1)..n {
                sum -= self.lu[(j, i)] * w[j];
            }
            w[i] = sum;
        }
        let mut x = Array1::<F>::zeros(n);
        for i in 0..n {
            x[self.permutation[i]] = w[i];
        }
        Ok(x)
    }

    /// Solve `A x = rhs` and improve the result by iterative refinement in working precision
    /// (at most `max_steps` steps; a step is kept only when it reduces the residual).
    ///
    /// `matrix` must be the matrix that was factorized.
    pub fn solve_refined(
        &self,
        matrix: &ArrayView2<F>,
        rhs: &ArrayView1<F>,
        max_steps: usize,
    ) -> InterpolateResult<Array1<F>> {
        let n = self.dim();
        let mut x = self.solve(rhs)?;
        let mut residual = residual_vector(matrix, &x.view(), rhs);
        let mut residual_norm = inf_norm(&residual.view());
        for _ in 0..max_steps {
            if residual_norm == F::zero() {
                break;
            }
            let correction = self.solve(&residual.view())?;
            let mut candidate = x.clone();
            for i in 0..n {
                candidate[i] += correction[i];
            }
            let candidate_residual = residual_vector(matrix, &candidate.view(), rhs);
            let candidate_norm = inf_norm(&candidate_residual.view());
            if candidate_norm < residual_norm {
                x = candidate;
                residual = candidate_residual;
                residual_norm = candidate_norm;
            } else {
                break;
            }
        }
        Ok(x)
    }

    /// The explicit inverse (`n` triangular solves); `O(n³)`.
    pub fn inverse(&self) -> InterpolateResult<Array2<F>> {
        let n = self.dim();
        let mut inverse = Array2::<F>::zeros((n, n));
        let mut unit = Array1::<F>::zeros(n);
        for j in 0..n {
            unit[j] = F::one();
            let column = self.solve(&unit.view())?;
            unit[j] = F::zero();
            for i in 0..n {
                inverse[(i, j)] = column[i];
            }
        }
        Ok(inverse)
    }

    /// Estimate of `‖A⁻¹‖₁` by the Hager / Higham algorithm (LAPACK `xLACON`): a lower bound
    /// that is almost always within a factor of 3 of the true value.
    pub fn inverse_norm1_estimate(&self) -> InterpolateResult<F> {
        let n = self.dim();
        let nf = to_float::<F>(n);
        let mut x = Array1::<F>::from_elem(n, F::one() / nf);
        let mut estimate = F::zero();
        let mut last_index: Option<usize> = None;
        for iteration in 0..5 {
            let y = self.solve(&x.view())?;
            let y_norm = y.iter().fold(F::zero(), |s, v| s + v.abs());
            if iteration > 0 && y_norm <= estimate {
                break;
            }
            estimate = y_norm;
            let xi: Array1<F> = y.mapv(|v| if v < F::zero() { -F::one() } else { F::one() });
            let z = self.solve_transposed(&xi.view())?;
            let (j_max, z_max) = z
                .iter()
                .enumerate()
                .fold((0, F::zero()), |(bj, bv), (j, v)| {
                    if v.abs() > bv {
                        (j, v.abs())
                    } else {
                        (bj, bv)
                    }
                });
            let z_dot_x = z
                .iter()
                .zip(x.iter())
                .fold(F::zero(), |s, (a, b)| s + *a * *b);
            if iteration > 0 && z_max <= z_dot_x {
                break;
            }
            if last_index == Some(j_max) {
                break;
            }
            last_index = Some(j_max);
            x = Array1::zeros(n);
            x[j_max] = F::one();
        }
        // Higham's alternative starting vector protects against pathological cases.
        if n > 1 {
            let mut alt = Array1::<F>::zeros(n);
            for i in 0..n {
                let sign = if i % 2 == 0 { F::one() } else { -F::one() };
                alt[i] = sign * (F::one() + to_float::<F>(i) / to_float::<F>(n - 1));
            }
            let y = self.solve(&alt.view())?;
            let y_norm = y.iter().fold(F::zero(), |s, v| s + v.abs());
            let candidate =
                (F::one() + F::one()) * y_norm / (F::from_f64(3.0).unwrap_or_else(F::one) * nf);
            if candidate > estimate {
                estimate = candidate;
            }
        }
        Ok(estimate)
    }
}

fn inf_norm<F: Float>(v: &ArrayView1<F>) -> F {
    v.iter().fold(F::zero(), |m, x| m.max(x.abs()))
}

/// `b - A x`.
pub fn residual_vector<F>(
    matrix: &ArrayView2<F>,
    x: &ArrayView1<F>,
    rhs: &ArrayView1<F>,
) -> Array1<F>
where
    F: Float + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    let mut r = Array1::<F>::zeros(n);
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..matrix.ncols() {
            sum -= matrix[(i, j)] * x[j];
        }
        r[i] = sum;
    }
    r
}

/// Largest absolute column sum, `‖A‖₁`.
pub fn matrix_norm1<F: Float + AddAssign>(matrix: &ArrayView2<F>) -> F {
    let mut best = F::zero();
    for j in 0..matrix.ncols() {
        let mut sum = F::zero();
        for i in 0..matrix.nrows() {
            sum += matrix[(i, j)].abs();
        }
        best = best.max(sum);
    }
    best
}

/// Whether `matrix` is symmetric to rounding level: `|a_ij - a_ji| <= 100 eps max|A|`.
pub fn is_symmetric<F: Float + FromPrimitive>(matrix: &ArrayView2<F>) -> bool {
    let n = matrix.nrows();
    if matrix.ncols() != n {
        return false;
    }
    let tolerance =
        machine_epsilon::<F>() * F::from_f64(100.0).unwrap_or_else(F::one) * max_abs_entry(matrix);
    for i in 0..n {
        for j in (i + 1)..n {
            if (matrix[(i, j)] - matrix[(j, i)]).abs() > tolerance {
                return false;
            }
        }
    }
    true
}

/// Lower Cholesky factor `L` (`A = L Lᵀ`) of a symmetric positive definite matrix, or `None`
/// when the matrix is not symmetric or not (numerically) positive definite.  Only the lower
/// triangle is read after the symmetry check.
pub fn cholesky_factor<F>(matrix: &ArrayView2<F>) -> Option<Array2<F>>
where
    F: Float + FromPrimitive + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    if n == 0 || !is_symmetric(matrix) || matrix.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let eps = machine_epsilon::<F>() * to_float::<F>(n);
    let mut l = Array2::<F>::zeros((n, n));
    for j in 0..n {
        let mut d = matrix[(j, j)];
        for k in 0..j {
            d -= l[(j, k)] * l[(j, k)];
        }
        if d <= eps * matrix[(j, j)].abs() || !(d > F::zero()) {
            return None;
        }
        let ljj = d.sqrt();
        l[(j, j)] = ljj;
        for i in (j + 1)..n {
            let mut s = matrix[(i, j)];
            for k in 0..j {
                s -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = s / ljj;
        }
    }
    Some(l)
}

/// Solve `L Lᵀ x = rhs` with the factor returned by [`cholesky_factor`].
pub fn cholesky_solve<F>(l: &ArrayView2<F>, rhs: &ArrayView1<F>) -> Array1<F>
where
    F: Float + AddAssign + SubAssign,
{
    let n = l.nrows();
    let mut y = Array1::<F>::zeros(n);
    for i in 0..n {
        let mut s = rhs[i];
        for k in 0..i {
            s -= l[(i, k)] * y[k];
        }
        y[i] = s / l[(i, i)];
    }
    let mut x = Array1::<F>::zeros(n);
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[(k, i)] * x[k];
        }
        x[i] = s / l[(i, i)];
    }
    x
}

/// QR factorization `A = Q R` of an `m x n` matrix (`m >= n`) by Householder reflections.
#[derive(Debug, Clone)]
pub struct HouseholderQr<F> {
    /// `R` in the upper triangle, the Householder vectors (below the diagonal, first entry
    /// implicit) in the strict lower triangle.
    qr: Array2<F>,
    /// `beta_k = 2 / (v_kᵀ v_k)` of every reflector `H_k = I - beta_k v_k v_kᵀ`.
    betas: Vec<F>,
    /// Diagonal of `R`.
    r_diag: Vec<F>,
    max_abs: F,
}

impl<F> HouseholderQr<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// Factorize `matrix` (`nrows >= ncols`, finite entries).
    pub fn factor(matrix: &ArrayView2<F>) -> InterpolateResult<Self> {
        let (m, n) = matrix.dim();
        if m < n || n == 0 {
            return Err(InterpolateError::ShapeMismatch {
                expected: "a matrix with at least as many rows as columns".to_string(),
                actual: format!("{m}x{n}"),
                object: "QR factorization".to_string(),
            });
        }
        check_finite(matrix, "QR factorization")?;
        let max_abs = max_abs_entry(matrix);
        let mut qr = matrix.to_owned();
        let mut betas = vec![F::zero(); n];
        let mut r_diag = vec![F::zero(); n];
        for k in 0..n {
            // Norm of the k-th column below (and including) the diagonal, scaled for safety.
            let scale = (k..m).fold(F::zero(), |s, i| s.max(qr[(i, k)].abs()));
            if scale == F::zero() {
                r_diag[k] = F::zero();
                continue;
            }
            let mut norm_sq = F::zero();
            for i in k..m {
                let v = qr[(i, k)] / scale;
                norm_sq += v * v;
            }
            let mut norm = norm_sq.sqrt() * scale;
            if qr[(k, k)] > F::zero() {
                norm = -norm;
            }
            // v = x - norm * e1, stored with v_k = x_k - norm.
            let v0 = qr[(k, k)] - norm;
            qr[(k, k)] = v0;
            let mut v_sq = v0 * v0;
            for i in (k + 1)..m {
                v_sq += qr[(i, k)] * qr[(i, k)];
            }
            let beta = if v_sq > F::zero() {
                (F::one() + F::one()) / v_sq
            } else {
                F::zero()
            };
            betas[k] = beta;
            r_diag[k] = norm;
            // Apply H_k to the remaining columns.
            for j in (k + 1)..n {
                let mut dot = F::zero();
                for i in k..m {
                    dot += qr[(i, k)] * qr[(i, j)];
                }
                let s = beta * dot;
                for i in k..m {
                    let vik = qr[(i, k)];
                    qr[(i, j)] -= s * vik;
                }
            }
        }
        Ok(Self {
            qr,
            betas,
            r_diag,
            max_abs,
        })
    }

    /// Apply `Qᵀ` to a vector of length `m`.
    pub fn apply_qt(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let (m, n) = self.qr.dim();
        if rhs.len() != m {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{m} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "Q^T vector multiplication".to_string(),
            });
        }
        let mut b = rhs.to_owned();
        for k in 0..n {
            let mut dot = F::zero();
            for i in k..m {
                dot += self.qr[(i, k)] * b[i];
            }
            let s = self.betas[k] * dot;
            for i in k..m {
                b[i] -= s * self.qr[(i, k)];
            }
        }
        Ok(b)
    }

    /// Least-squares solution of `A x = rhs` (the exact solution for square nonsingular `A`).
    /// An error is returned when `R` has a diagonal entry at rounding level
    /// (`|r_kk| <= n eps max|A|`), i.e. when `A` is numerically rank deficient.
    pub fn solve(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let (m, n) = self.qr.dim();
        let threshold = pivot_threshold(m.max(n), self.max_abs);
        for (k, d) in self.r_diag.iter().enumerate() {
            if d.abs() <= threshold {
                return Err(InterpolateError::NumericalInstability {
                    message: format!(
                        "the matrix is numerically rank deficient: |r[{k},{k}]| = {:.3e} is not \
                         larger than n*eps*max|A| = {:.3e}",
                        f64_of(d.abs()),
                        f64_of(threshold)
                    ),
                });
            }
        }
        let qt_b = self.apply_qt(rhs)?;
        let mut x = Array1::<F>::zeros(n);
        for i in (0..n).rev() {
            let mut sum = qt_b[i];
            for j in (i + 1)..n {
                sum -= self.qr[(i, j)] * x[j];
            }
            x[i] = sum / self.r_diag[i];
        }
        Ok(x)
    }

    /// The upper triangular factor `R` (`n x n`).
    pub fn r_factor(&self) -> Array2<F> {
        let n = self.qr.ncols();
        let mut r = Array2::<F>::zeros((n, n));
        for i in 0..n {
            r[(i, i)] = self.r_diag[i];
            for j in (i + 1)..n {
                r[(i, j)] = self.qr[(i, j)];
            }
        }
        r
    }
}

/// Power of two nearest (in the exponent) to `value > 0`, as a float of type `F`; used for
/// scalings that must not introduce any rounding error.
fn nearest_power_of_two<F: Float + FromPrimitive>(value: F) -> F {
    if !(value > F::zero()) || !value.is_finite() {
        return F::one();
    }
    let exponent = value.log2().round();
    let two = F::one() + F::one();
    two.powf(exponent)
}

/// The symmetric saddle-point system of an RBF interpolant with a polynomial term,
///
/// ```text
/// [ K    w P ] [ c   ]   [ y ]
/// [ w Pᵀ  0  ] [ d/w ] = [ 0 ]          K = kernel matrix (ridge included), P = n x m
/// ```
///
/// assembled with every polynomial column `j` multiplied by a power of two `w_j` such that its
/// largest entry is of the order of `max|K|`.  The scaling is exact (powers of two) and changes
/// only the unknowns, never the solution; it makes the pivot test `|u_kk| <= n eps max|A|`
/// independent of the units of the coordinates (without it, a kernel block of size `1e-12`
/// next to polynomial columns of size `1` would be judged singular).
#[derive(Debug, Clone)]
pub struct AugmentedSystem<F> {
    matrix: Array2<F>,
    column_scales: Vec<F>,
    n: usize,
}

impl<F> AugmentedSystem<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// Assemble the system from the `n x n` kernel matrix and the `n x m` polynomial matrix
    /// (`m = 0` gives the plain system `K c = y`).
    pub fn assemble(kernel: &ArrayView2<F>, poly: &ArrayView2<F>) -> InterpolateResult<Self> {
        let n = kernel.nrows();
        let m = poly.ncols();
        if kernel.ncols() != n || (m > 0 && poly.nrows() != n) {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n}x{n} kernel matrix and {n}xm polynomial matrix"),
                actual: format!(
                    "{}x{} kernel matrix and {}x{} polynomial matrix",
                    kernel.nrows(),
                    kernel.ncols(),
                    poly.nrows(),
                    poly.ncols()
                ),
                object: "augmented RBF system".to_string(),
            });
        }
        let kernel_max = max_abs_entry(kernel);
        let mut matrix = Array2::<F>::zeros((n + m, n + m));
        for i in 0..n {
            for j in 0..n {
                matrix[(i, j)] = kernel[(i, j)];
            }
        }
        let mut column_scales = Vec::with_capacity(m);
        for j in 0..m {
            let column_max = (0..n).fold(F::zero(), |mx, i| mx.max(poly[(i, j)].abs()));
            let w = if column_max > F::zero() && kernel_max > F::zero() {
                nearest_power_of_two(kernel_max / column_max)
            } else {
                F::one()
            };
            column_scales.push(w);
            for i in 0..n {
                let v = poly[(i, j)] * w;
                matrix[(i, n + j)] = v;
                matrix[(n + j, i)] = v;
            }
        }
        Ok(Self {
            matrix,
            column_scales,
            n,
        })
    }

    /// The assembled (scaled) matrix.
    pub fn matrix(&self) -> &Array2<F> {
        &self.matrix
    }

    /// Number of data points `n`.
    pub fn n_data(&self) -> usize {
        self.n
    }

    /// Solve for the kernel weights `c` and the polynomial coefficients `d` (in the original,
    /// unscaled polynomial basis); `rhs` has length `n`.  The matrix is numerically singular
    /// (an error) when a pivot is at rounding level.
    pub fn solve(&self, rhs: &ArrayView1<F>) -> InterpolateResult<(Array1<F>, Array1<F>)> {
        let n = self.n;
        if rhs.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "right-hand side vector".to_string(),
            });
        }
        let mut full_rhs = Array1::<F>::zeros(self.matrix.nrows());
        for i in 0..n {
            full_rhs[i] = rhs[i];
        }
        let lu = LuFactorization::factor(&self.matrix.view())?;
        let z = lu.solve_refined(&self.matrix.view(), &full_rhs.view(), 3)?;
        let c = z.slice(scirs2_core::ndarray::s![0..n]).to_owned();
        let d = Array1::from_iter(
            self.column_scales
                .iter()
                .enumerate()
                .map(|(j, w)| z[n + j] * *w),
        );
        Ok((c, d))
    }
}

impl<F> AugmentedSystem<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// Leave-one-out residuals `e_i = y_i - f_{(-i)}(x_i)`, where `f_{(-i)}` is the interpolant
    /// (same kernel, same ridge, same polynomial term) fitted to the data without point `i`.
    ///
    /// Closed form from the solved system (Rippa 1999; it holds for the augmented system as
    /// well): `e_i = z_i / (A^-1)_ii` with `z = A^-1 [y; 0]`.  Cost: one inverse, `O(N^3)`.
    pub fn leave_one_out_residuals(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let n = self.n;
        if rhs.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "right-hand side vector".to_string(),
            });
        }
        let mut full_rhs = Array1::<F>::zeros(self.matrix.nrows());
        for i in 0..n {
            full_rhs[i] = rhs[i];
        }
        let lu = LuFactorization::factor(&self.matrix.view())?;
        let z = lu.solve_refined(&self.matrix.view(), &full_rhs.view(), 3)?;
        let inverse = lu.inverse()?;
        let mut residuals = Array1::<F>::zeros(n);
        for i in 0..n {
            residuals[i] = z[i] / inverse[(i, i)];
        }
        Ok(residuals)
    }

    /// Generalized cross-validation score `n ||(I - H) y||² / tr(I - H)²` of the smoother
    /// `y -> f(x_1..x_n)` defined by this system with diagonal ridge `ridge > 0`
    /// (`H = I - ridge * (A^-1)_{nn}`, so that `(I - H) y = ridge * c`).
    ///
    /// For `ridge = 0` the interpolant has `H = I` and the score is `0 / 0`; an error is
    /// returned in that case.
    pub fn gcv_score(&self, rhs: &ArrayView1<F>, ridge: F) -> InterpolateResult<F> {
        let n = self.n;
        if !(ridge > F::zero()) {
            return Err(InterpolateError::invalid_input(
                "generalized cross-validation needs a positive regularization lambda: an \
                 interpolant (lambda = 0) has hat matrix I and the score is 0/0"
                    .to_string(),
            ));
        }
        if rhs.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", rhs.len()),
                object: "right-hand side vector".to_string(),
            });
        }
        let mut full_rhs = Array1::<F>::zeros(self.matrix.nrows());
        for i in 0..n {
            full_rhs[i] = rhs[i];
        }
        let lu = LuFactorization::factor(&self.matrix.view())?;
        let z = lu.solve_refined(&self.matrix.view(), &full_rhs.view(), 3)?;
        let inverse = lu.inverse()?;
        let mut sum_c2 = F::zero();
        let mut trace = F::zero();
        for i in 0..n {
            sum_c2 += z[i] * z[i];
            trace += inverse[(i, i)];
        }
        let n_f = F::from_usize(n).unwrap_or_else(F::one);
        Ok(n_f * sum_c2 / (trace * trace))
    }
}

/// Singular values of `matrix` (`m >= n`), in decreasing order, by the one-sided Jacobi
/// (Hestenes) method: the columns are rotated until they are mutually orthogonal and the
/// singular values are their norms.  Small singular values are obtained with high relative
/// accuracy.  Returns an error for non-finite input.
pub fn singular_values<F>(matrix: &ArrayView2<F>) -> InterpolateResult<Vec<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    // Work on the "tall" orientation.
    let owned;
    let a = if matrix.nrows() >= matrix.ncols() {
        matrix.view()
    } else {
        owned = matrix.t().to_owned();
        owned.view()
    };
    let (m, n) = a.dim();
    if n == 0 {
        return Ok(Vec::new());
    }
    check_finite(&a, "singular value computation")?;
    let max_abs = max_abs_entry(&a);
    if max_abs == F::zero() {
        return Ok(vec![F::zero(); n]);
    }
    // Scale to unit magnitude to keep the squared column norms away from over/underflow.
    let mut u = a.mapv(|v| v / max_abs);
    let eps = machine_epsilon::<F>();
    let big = F::one() / eps;
    let two = F::one() + F::one();
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let mut alpha = F::zero();
                let mut beta = F::zero();
                let mut gamma = F::zero();
                for i in 0..m {
                    let up = u[(i, p)];
                    let uq = u[(i, q)];
                    alpha += up * up;
                    beta += uq * uq;
                    gamma += up * uq;
                }
                if gamma == F::zero() || alpha == F::zero() || beta == F::zero() {
                    continue;
                }
                if gamma.abs() <= eps * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (two * gamma);
                let t = if zeta.abs() > big {
                    F::one() / (two * zeta)
                } else {
                    let sign = if zeta < F::zero() {
                        -F::one()
                    } else {
                        F::one()
                    };
                    sign / (zeta.abs() + (F::one() + zeta * zeta).sqrt())
                };
                let c = F::one() / (F::one() + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let up = u[(i, p)];
                    let uq = u[(i, q)];
                    u[(i, p)] = c * up - s * uq;
                    u[(i, q)] = s * up + c * uq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sigma: Vec<F> = (0..n)
        .map(|j| {
            let mut s = F::zero();
            for i in 0..m {
                s += u[(i, j)] * u[(i, j)];
            }
            s.sqrt() * max_abs
        })
        .collect();
    sigma.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    Ok(sigma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{array, Array2};

    fn hilbert(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| 1.0 / ((i + j + 1) as f64))
    }

    #[test]
    fn lu_solves_with_zero_diagonal() {
        // zero diagonal (needs pivoting), indefinite
        let a = array![[0.0, 2.0, 1.0], [2.0, 0.0, 3.0], [1.0, 3.0, 0.0]];
        let x_true = array![1.0, -2.0, 3.0];
        let b = a.dot(&x_true);
        let lu = LuFactorization::factor(&a.view()).expect("nonsingular");
        let x = lu.solve(&b.view()).expect("solve");
        for i in 0..3 {
            assert!((x[i] - x_true[i]).abs() < 1e-14);
        }
        let xt = lu.solve_transposed(&b.view()).expect("solve transposed");
        let back = a.t().dot(&xt);
        for i in 0..3 {
            assert!((back[i] - b[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn lu_rejects_singular_scale_free() {
        for scale in [1.0, 2.0f64.powi(-40), 2.0f64.powi(40)] {
            let a = array![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]] * scale;
            let err = LuFactorization::factor(&a.view()).expect_err("rank deficient");
            assert!(format!("{err}").contains("numerically singular"));
            let ok = array![[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [1.0, 0.0, 1.0]] * scale;
            assert!(LuFactorization::factor(&ok.view()).is_ok());
        }
    }

    #[test]
    fn inverse_norm_estimate_is_close_to_exact_for_hilbert() {
        // ||H_5^{-1}||_1 = 413280 (exact integer inverse of the 5x5 Hilbert matrix).
        let lu = LuFactorization::factor(&hilbert(5).view()).expect("factor");
        let est = lu.inverse_norm1_estimate().expect("estimate");
        assert!(est <= 413_280.0 * (1.0 + 1e-8));
        assert!(est >= 413_280.0 / 3.0);
        // The explicit inverse agrees with the integer inverse entries (e.g. (0,0) = 25).
        let inv = lu.inverse().expect("inverse");
        // (the stored matrix is the rounded Hilbert matrix: relative agreement ~ cond * eps)
        assert!((inv[(0, 0)] / 25.0 - 1.0).abs() < 1e-8);
        assert!((inv[(1, 1)] / 4800.0 - 1.0).abs() < 1e-8);
    }

    #[test]
    fn cholesky_detects_definiteness() {
        let spd = array![[4.0, 1.0], [1.0, 3.0]];
        let l = cholesky_factor(&spd.view()).expect("spd");
        let x = cholesky_solve(&l.view(), &array![1.0, 2.0].view());
        let back = spd.dot(&x);
        assert!((back[0] - 1.0).abs() < 1e-14 && (back[1] - 2.0).abs() < 1e-14);
        // symmetric but indefinite, and symmetric semidefinite
        assert!(cholesky_factor(&array![[1.0, 2.0], [2.0, 1.0]].view()).is_none());
        assert!(cholesky_factor(&array![[1.0, 1.0], [1.0, 1.0]].view()).is_none());
        // nonsymmetric
        assert!(cholesky_factor(&array![[2.0, 1.0], [0.0, 2.0]].view()).is_none());
    }

    #[test]
    fn householder_qr_solves_and_detects_rank_deficiency() {
        let a = array![[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]];
        let x_true = array![1.0, 2.0, 3.0];
        let b = a.dot(&x_true);
        let qr = HouseholderQr::factor(&a.view()).expect("qr");
        let x = qr.solve(&b.view()).expect("solve");
        for i in 0..3 {
            assert!((x[i] - x_true[i]).abs() < 1e-14);
        }
        // overdetermined least squares: exact line fit
        let tall = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
        let y = array![1.0, 3.0, 5.0, 7.0];
        let qr = HouseholderQr::factor(&tall.view()).expect("qr");
        let c = qr.solve(&y.view()).expect("ls");
        assert!((c[0] - 1.0).abs() < 1e-13 && (c[1] - 2.0).abs() < 1e-13);
        // rank deficient
        let rd = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
        let qr = HouseholderQr::factor(&rd.view()).expect("qr");
        assert!(qr.solve(&array![1.0, 2.0, 3.0].view()).is_err());
    }

    #[test]
    fn singular_values_of_diagonal_and_rank_deficient() {
        let d = Array2::from_diag(&array![5.0, 0.25, 100.0]);
        let s = singular_values(&d.view()).expect("svd");
        assert_eq!(s, vec![100.0, 5.0, 0.25]);
        let rd = array![[1.0, 2.0], [2.0, 4.0]];
        let s = singular_values(&rd.view()).expect("svd");
        assert!((s[0] - 5.0).abs() < 1e-14);
        assert!(s[1] < 1e-15);
        // wide matrices are handled through the transpose
        let wide = array![[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let s = singular_values(&wide.view()).expect("svd");
        assert!((s[0] - 4.0).abs() < 1e-15 && (s[1] - 3.0).abs() < 1e-15);
    }
}
