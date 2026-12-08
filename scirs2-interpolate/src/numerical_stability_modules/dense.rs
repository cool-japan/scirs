//! Dense direct factorizations used by the stability-monitored solvers
//!
//! This module contains the small dense linear-algebra kernels that the rest of the
//! stability machinery (condition estimation, solvers, regularization checks) and the
//! radial-basis-function interpolators build upon:
//!
//! * [`LuFactorization`] – LU with partial (row) pivoting, triangular solves with `A` and
//!   `Aᵀ`, iterative refinement and `‖A⁻¹‖₁` (exact for small systems, a lower bound for
//!   large ones);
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
//!
//! # Condition test (the rule of every dense solve of the RBF family)
//!
//! LU pivots do not reveal the rank (systems with a condition number of `1e16 .. 1e18` have
//! pivots far above the pivot test), so the pivot test is only the cheap first line.  The
//! decision is made by [`LuFactorization::factor_checked`]: the **1-norm condition number**
//! `κ = ‖A‖₁ · ‖A⁻¹‖₁` (the second factor from the computed LU factors) must not
//! exceed `1/ε`, `ε` the machine epsilon of the scalar type (`rcond = 1/κ < ε` is refused, the
//! LAPACK convention).  Otherwise the system is refused with
//! [`InterpolateError::NumericalInstability`]: in that precision no digit of the solution is
//! determined.  `‖A⁻¹‖₁` is computed exactly (all `n` columns) for systems of at most 128
//! unknowns; above that it is a lower bound found by Hager's iteration from four starting
//! vectors ([`norm_estimate`](super::norm_estimate)) — the classical single start misses
//! exactly the direction that nearly coincident data points create.  The lower bound is not a
//! guaranteed fraction of the norm, and no safety factor is applied, so a system of more than
//! 128 unknowns beyond `1/ε` can be accepted: on matrices constructed against the search the
//! bound fell to 0.01 – 0.2 of the norm and a nonsymmetric system at `19/ε` was accepted
//! (`norm_estimate` states what was measured; no symmetric system beyond `1/ε` was found
//! accepted).  The condition number is formed without regard to the unit of the data.  For
//! an accepted system the relative error of the solution is of the order `κ ε`
//! and the error of an interpolant at `x` is bounded by about `Λ(x) κ ε max|y|`, with the
//! Lebesgue function `Λ(x) = ‖A⁻¹ k(x)‖₁`.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

use super::norm_estimate::{
    inverse_one_norm_estimate, inverse_one_norm_lower_bound, one_norm_condition_scaled,
    power_of_two_at_most, smallest_pivot_index, ScaledNorm,
};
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
    /// Compact factors of `A / scale`: `L` (unit diagonal, strictly lower part) and `U` (upper
    /// part).
    lu: Array2<F>,
    /// Row `i` of `P A` is row `permutation[i]` of `A`.
    permutation: Vec<usize>,
    /// The power of two the matrix was divided by before the elimination: 1 unless its
    /// largest entry is within a factor `1/ε` of an end of the floating-point range.
    scale: F,
    /// Largest absolute entry of `A / scale`.
    max_abs: F,
    /// Smallest `|u_kk|` (of the factors of `A / scale`).
    min_abs_pivot: F,
    /// `‖A / scale‖₁`, in units of a power of two.
    norm1: ScaledNorm<F>,
}

/// The power of two a matrix whose largest absolute entry is `max_abs` is divided by before it
/// is factorized: 1 while `low <= max_abs <= high`, otherwise the largest power of two that does
/// not exceed `max_abs`.  Dividing by a power of two is exact, so the factors of the scaled
/// matrix are those of the matrix up to that power — but its elimination cannot leave the
/// range (products of entries near the largest number) or lose digits to subnormal numbers.
fn factor_scale<F: Float>(max_abs: F, low: F, high: F) -> F {
    if max_abs.is_finite() && max_abs > F::zero() && (max_abs < low || max_abs > high) {
        power_of_two_at_most(max_abs)
    } else {
        F::one()
    }
}

/// The solution `y` of `(A / scale) y = rhs / unit` in the units of `A x = rhs`:
/// `x = y · unit / scale`, in one exact step when that power of two is a number of the type and
/// in two otherwise (the result then leaves the range, or does not, as the solution does).
fn in_units_of_the_data<F: Float>(mut y: Array1<F>, unit: F, scale: F) -> Array1<F> {
    if unit == scale {
        return y;
    }
    let ratio = unit / scale;
    if ratio.is_finite() && ratio > F::zero() {
        y.mapv_inplace(|v| v * ratio);
    } else {
        y.mapv_inplace(|v| v * unit / scale);
    }
    y
}

/// `x = S(rhs) / scale` for the linear map `S` that `substitute` computes with the factors of
/// `A / scale` (a triangular substitution, a product with `Qᵀ`), for a right-hand side of any
/// size.
///
/// The substitution runs on the right-hand side as it is, so every component keeps its own
/// digits (the two components of `[1.7e308, 1e-10]` are 1,000 binades apart, and a common
/// power of two that suits one destroys the other) — except that a right-hand side all of
/// whose entries are within `1/ε` of the smallest positive number is brought to order one
/// first, which is exact.  When a sum of the substitution leaves the range although the
/// solution may not, the result is not finite; the solve is then repeated for the large
/// entries of the right-hand side, divided by a power of two, and for the remaining small
/// ones as they are, and the two solutions are added (`S` is linear).
///
/// # Errors
///
/// `InvalidInput` for a right-hand side that is not finite, `Overflow` when the solution is
/// not representable, `NumericalInstability` when not even a right-hand side of order one has
/// a finite solution (a system that is singular to working precision), and the errors of
/// `substitute`.
pub(crate) fn solve_any_scale<F, S>(
    rhs: &ArrayView1<F>,
    scale: F,
    what: &str,
    substitute: S,
) -> InterpolateResult<Array1<F>>
where
    F: Float,
    S: Fn(&ArrayView1<F>) -> InterpolateResult<Array1<F>>,
{
    let mut largest = F::zero();
    for &v in rhs.iter() {
        if !v.is_finite() {
            return Err(InterpolateError::invalid_input(format!(
                "{what}: the right-hand side contains a value that is not finite"
            )));
        }
        largest = largest.max(v.abs());
    }
    let all_finite = |x: &Array1<F>| x.iter().all(|v| v.is_finite());
    let unit = if largest > F::zero() && largest < F::min_positive_value() / F::epsilon() {
        power_of_two_at_most(largest)
    } else {
        F::one()
    };
    let first = if unit == F::one() {
        substitute(rhs)?
    } else {
        substitute(&rhs.mapv(|v| v / unit).view())?
    };
    let x = in_units_of_the_data(first, unit, scale);
    if all_finite(&x) {
        return Ok(x);
    }
    if largest > F::zero() {
        // the entries within 2^511 (single precision: 2^63) of the largest, in units of it
        let big = power_of_two_at_most(largest);
        let cut = big * F::min_positive_value().sqrt();
        let large = rhs.mapv(|v| if v.abs() >= cut { v / big } else { F::zero() });
        let normalised = substitute(&large.view())?;
        if !all_finite(&normalised) {
            return Err(InterpolateError::NumericalInstability {
                message: format!(
                    "{what}: a right-hand side of order one has no finite solution (the system \
                     is singular to working precision)"
                ),
            });
        }
        let mut x = in_units_of_the_data(normalised, big, scale);
        if rhs.iter().any(|v| v.abs() < cut && *v != F::zero()) {
            let small = rhs.mapv(|v| if v.abs() >= cut { F::zero() } else { v });
            let rest = in_units_of_the_data(substitute(&small.view())?, F::one(), scale);
            x.zip_mut_with(&rest, |a, b| *a = *a + *b);
        }
        if all_finite(&x) {
            return Ok(x);
        }
    }
    Err(InterpolateError::overflow(format!(
        "{what}: the solution is not representable in the floating-point type"
    )))
}

thread_local! {
    /// `(cubic passes, quadratic passes)` performed on this thread, see [`pass_counts`].
    static PASS_COUNTS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

fn count_pass(cubic: bool) {
    PASS_COUNTS.with(|c| {
        let (a, b) = c.get();
        c.set(if cubic { (a + 1, b) } else { (a, b + 1) });
    });
}

/// Operation counters of the calling thread, for tests that pin the cost class of a
/// construction deterministically instead of by wall-clock time: the number of `O(n³)` passes
/// (LU factorizations, explicit inverses) and of `O(n²)` passes (triangular solves with the
/// LU factors) performed on this thread since it started.  Take the difference of two readings.
#[doc(hidden)]
pub fn pass_counts() -> (usize, usize) {
    PASS_COUNTS.with(std::cell::Cell::get)
}

/// The largest 1-norm condition number a system may have: `1/ε`, `ε` the machine epsilon of `F`.
pub fn condition_limit<F: Float + FromPrimitive>() -> F {
    F::one() / machine_epsilon::<F>()
}

/// The condition rule: `Ok` when the 1-norm condition number estimate `condition` is finite and
/// at most [`condition_limit`] (`1/ε`), otherwise the
/// [`InterpolateError::NumericalInstability`] that names the estimate and what to change.
pub fn check_condition<F: Float + FromPrimitive>(condition: F) -> InterpolateResult<()> {
    let limit = condition_limit::<F>();
    // written so that NaN is refused as well
    if condition <= limit {
        return Ok(());
    }
    Err(InterpolateError::NumericalInstability {
        message: format!(
            "the system is numerically singular: no digit of the solution is determined in this \
             precision (the estimated 1-norm condition number {:.3e} exceeds 1/eps = {:.3e}). \
             Use a smaller shape parameter, add an explicit smoothing / nugget / regularization \
             term, or remove nearly coincident points",
            f64_of(condition),
            f64_of(limit)
        ),
    })
}

impl<F> LuFactorization<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// [`factor`](Self::factor) followed by the condition rule (see the module documentation):
    /// returns the factorization and the estimate `‖A‖₁ · est(‖A⁻¹‖₁)` of the 1-norm condition
    /// number, or an error when the pivot test fails (the cheap first line) or the estimate
    /// exceeds `1/ε`.  This is the single decision of every dense RBF solve.
    pub fn factor_checked(matrix: &ArrayView2<F>) -> InterpolateResult<(Self, F)> {
        let lu = Self::factor(matrix)?;
        let condition = lu.condition_estimate()?;
        check_condition(condition)?;
        Ok((lu, condition))
    }

    /// The 1-norm condition number `‖A‖₁ · ‖A⁻¹‖₁` of the factorized matrix, with
    /// [`inverse_norm1_estimate`](Self::inverse_norm1_estimate) for the second factor: the
    /// exact value up to 128 unknowns, a lower bound (`O(n²)`) above.  No refusal is made
    /// here; see [`factor_checked`](Self::factor_checked).
    ///
    /// The product is formed by
    /// [`one_norm_condition_scaled`](super::norm_estimate::one_norm_condition_scaled) for the
    /// matrix scaled by a power of two, so the unit of the data has no influence: a matrix of
    /// entries around `1e-200` (or, in single precision, `1e-30`), of subnormal entries, or of
    /// entries next to the largest number of the type — where `‖A‖₁` itself overflows — has
    /// the condition number of the same matrix in ordinary units.
    pub fn condition_estimate(&self) -> InterpolateResult<F> {
        let n = self.dim();
        let seed = smallest_pivot_index((0..n).map(|k| self.lu[(k, k)]));
        // of A / scale, which has the condition number of A
        one_norm_condition_scaled(
            n,
            self.norm1,
            |x: &[F]| self.solve_scaled(&ArrayView1::from(x)).map(|y| y.to_vec()),
            |x: &[F]| {
                self.solve_transposed_scaled(&ArrayView1::from(x))
                    .map(|y| y.to_vec())
            },
            seed.as_slice(),
        )
    }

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
        count_pass(true);

        // entries within 1/eps of an end of the range are brought to order one first: the
        // elimination forms products and differences of entries (growth), which would leave
        // the range at the top and lose digits to subnormal numbers at the bottom
        let largest = max_abs_entry(matrix);
        let preferred = factor_scale(
            largest,
            F::min_positive_value() / F::epsilon(),
            F::max_value() * F::epsilon(),
        );
        if let Some(lu) = Self::eliminate(matrix, largest, preferred)? {
            return Ok(lu);
        }
        // element growth beyond the margin of 1/eps (it can reach 2^(n-1)): once more at
        // order one, where only a growth of the whole range could leave it
        if preferred == F::one() && largest > F::zero() {
            let unit = power_of_two_at_most(largest);
            if unit != F::one() {
                if let Some(lu) = Self::eliminate(matrix, largest, unit)? {
                    return Ok(lu);
                }
            }
        }
        Err(InterpolateError::NumericalInstability {
            message: format!(
                "LU factorization: the elimination of the {n} x {n} matrix left the \
                 floating-point range (element growth); its factors are not representable"
            ),
        })
    }

    /// The elimination of `matrix / scale` (`largest` is the largest absolute entry of
    /// `matrix`): the factorization, `None` when an entry of the factors is not finite, or
    /// the error of a pivot at rounding level.
    fn eliminate(matrix: &ArrayView2<F>, largest: F, scale: F) -> InterpolateResult<Option<Self>> {
        let n = matrix.nrows();
        let max_abs = largest / scale;
        let norm1 = ScaledNorm::of_matrix(n, n, |i, j| matrix[[i, j]] / scale);
        let threshold = pivot_threshold(n, max_abs);
        // Row-major copy (whatever the layout of `matrix`), eliminated on contiguous rows: the
        // arithmetic (and its order) is that of the textbook `lu[(i, j)] -= l_ik * u_kj`.
        let mut lu = Array2::from_shape_vec((n, n), matrix.iter().map(|&v| v / scale).collect())
            .map_err(|e| InterpolateError::ComputationError(format!("LU factorization: {e}")))?;
        let mut permutation: Vec<usize> = (0..n).collect();
        let mut min_abs_pivot = F::infinity();
        let data = lu.as_slice_mut().ok_or_else(|| {
            InterpolateError::ComputationError("LU factorization: non-contiguous storage".into())
        })?;

        for k in 0..n {
            let mut pivot_row = k;
            let mut pivot_abs = data[k * n + k].abs();
            for i in (k + 1)..n {
                let value = data[i * n + k].abs();
                if value > pivot_abs {
                    pivot_abs = value;
                    pivot_row = i;
                }
            }
            if pivot_abs.is_nan() || pivot_abs.is_infinite() {
                // the elimination left the range: a solve with these factors would be wrong
                return Ok(None);
            }
            if pivot_abs <= threshold {
                return Err(InterpolateError::NumericalInstability {
                    message: format!(
                        "the matrix is numerically singular: pivot {k} of {n} is {:.3e}, \
                         not larger than n*eps*max|A| = {:.3e} (in units of {:.3e}). Use a \
                         smaller shape parameter, add an explicit smoothing / nugget / \
                         regularization term, or remove duplicate or nearly coincident points",
                        f64_of(pivot_abs),
                        f64_of(threshold),
                        f64_of(scale)
                    ),
                });
            }
            if pivot_row != k {
                let (upper, lower) = data.split_at_mut(pivot_row * n);
                upper[k * n..(k + 1) * n].swap_with_slice(&mut lower[..n]);
                permutation.swap(k, pivot_row);
            }
            min_abs_pivot = min_abs_pivot.min(pivot_abs);
            let (head, tail) = data.split_at_mut((k + 1) * n);
            let pivot = head[k * n + k];
            let u_row = &head[k * n + k + 1..(k + 1) * n];
            for row in tail.chunks_exact_mut(n) {
                let factor = row[k] / pivot;
                row[k] = factor;
                if factor != F::zero() {
                    for (a, u) in row[k + 1..].iter_mut().zip(u_row.iter()) {
                        *a -= factor * *u;
                    }
                }
            }
        }

        // an entry above the diagonal can leave the range without ever being a pivot
        if data.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }

        Ok(Some(Self {
            lu,
            permutation,
            scale,
            max_abs,
            min_abs_pivot,
            norm1,
        }))
    }

    /// Order of the factorized matrix.
    pub fn dim(&self) -> usize {
        self.lu.nrows()
    }

    /// Compact `L`/`U` factors of `A / scale()`: `P A = scale() · L U`.  [`scale`](Self::scale)
    /// is 1 — and these are the factors of `A` itself — unless the largest entry of `A` is
    /// within a factor `1/ε` of an end of the floating-point range.
    pub fn factors(&self) -> &Array2<F> {
        &self.lu
    }

    /// The power of two the matrix was divided by before the elimination (see
    /// [`factors`](Self::factors)): 1 for a matrix whose largest absolute entry lies between
    /// `MIN_POSITIVE / ε` and `MAX · ε`.
    pub fn scale(&self) -> F {
        self.scale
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
    ///
    /// # Errors
    ///
    /// A right-hand side of the wrong length or with a value that is not finite; `Overflow`
    /// when the solution is not representable (never a non-finite `Ok`).
    pub fn solve(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        solve_any_scale(rhs, self.scale, "LU solve", |b| self.solve_scaled(b))
    }

    /// Solve `(A / scale) x = rhs`: the substitution with the stored factors.
    fn solve_scaled(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        count_pass(false);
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
            for (l, xj) in self.lu.row(i).iter().take(i).zip(x.iter()) {
                sum -= *l * *xj;
            }
            x[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = x[i];
            for (u, xj) in self.lu.row(i).iter().skip(i + 1).zip(x.iter().skip(i + 1)) {
                sum -= *u * *xj;
            }
            x[i] = sum / self.lu[(i, i)];
        }
        Ok(x)
    }

    /// Solve `Aᵀ x = rhs`.
    ///
    /// # Errors
    ///
    /// As [`solve`](Self::solve).
    pub fn solve_transposed(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        solve_any_scale(rhs, self.scale, "transposed LU solve", |b| {
            self.solve_transposed_scaled(b)
        })
    }

    /// Solve `(A / scale)ᵀ x = rhs`: the substitution with the stored factors.
    fn solve_transposed_scaled(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        count_pass(false);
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
            for (u, wj) in self.lu.column(i).iter().take(i).zip(w.iter()) {
                sum -= *u * *wj;
            }
            w[i] = sum / self.lu[(i, i)];
        }
        for i in (0..n).rev() {
            let mut sum = w[i];
            for (l, wj) in self
                .lu
                .column(i)
                .iter()
                .skip(i + 1)
                .zip(w.iter().skip(i + 1))
            {
                sum -= *l * *wj;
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
    /// `matrix` must be the matrix that was factorized.  The residual is formed for the
    /// scaled system, `rhs / scale − (A / scale) x`, so that its products neither overflow
    /// (entries next to the largest number) nor are rounded to multiples of the smallest
    /// subnormal number (a matrix of subnormal entries); for an ordinary matrix `scale` is 1
    /// and this is `rhs − A x`.  Where that residual cannot be formed — it is not finite, or
    /// all terms of a row are so small that their rounding is absolute (a subnormal
    /// right-hand side) — there is nothing to refine with, and the solution of
    /// [`solve`](Self::solve) is returned.
    pub fn solve_refined(
        &self,
        matrix: &ArrayView2<F>,
        rhs: &ArrayView1<F>,
        max_steps: usize,
    ) -> InterpolateResult<Array1<F>> {
        let n = self.dim();
        let finite = |v: &Array1<F>| v.iter().all(|e| e.is_finite());
        let scale = self.scale;
        // The residual of a row is of the size eps times its largest term.  Terms are rounded
        // to multiples of the smallest subnormal number at worst, which is harmless while the
        // largest term of the row is 1/eps^2 above the smallest normal number and decides
        // nothing below that.
        let resolved = F::min_positive_value() / F::epsilon() / F::epsilon();
        // rhs / scale − (A / scale) x, row by row; `None` when the residual cannot be formed:
        // it is not finite, or every term of a row is so small that its rounding is absolute
        let residual_of = |x: &Array1<F>| -> Option<Array1<F>> {
            let mut residual = Array1::<F>::zeros(n);
            for i in 0..n {
                let mut sum = rhs[i] / scale;
                let mut largest = sum.abs();
                for (a, xj) in matrix.row(i).iter().zip(x.iter()) {
                    let term = *a / scale * *xj;
                    largest = largest.max(term.abs());
                    sum -= term;
                }
                if !sum.is_finite() || (largest > F::zero() && largest < resolved) {
                    return None;
                }
                residual[i] = sum;
            }
            Some(residual)
        };
        let mut x = self.solve(rhs)?;
        if matrix.nrows() != n || matrix.ncols() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n}x{n}"),
                actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                object: "matrix of the refinement".to_string(),
            });
        }
        let Some(mut residual) = residual_of(&x) else {
            return Ok(x);
        };
        let mut residual_norm = inf_norm(&residual.view());
        for _ in 0..max_steps {
            if residual_norm == F::zero() {
                break;
            }
            // (A / scale) d = residual: the substitution with the stored factors
            let Ok(correction) = self.solve_scaled(&residual.view()) else {
                break;
            };
            let mut candidate = x.clone();
            for i in 0..n {
                candidate[i] += correction[i];
            }
            if !finite(&candidate) {
                break;
            }
            let Some(candidate_residual) = residual_of(&candidate) else {
                break;
            };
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
        count_pass(true);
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

    /// `‖A⁻¹‖₁` of the inverse these factors represent: the exact value (every column, `n`
    /// solves) up to [`EXACT_DIMENSION_LIMIT`](super::norm_estimate::EXACT_DIMENSION_LIMIT)
    /// unknowns, the lower bound of [`inverse_norm1_lower_bound`](Self::inverse_norm1_lower_bound)
    /// above — see [`norm_estimate`](super::norm_estimate).  The value is at the scale of the
    /// data and can leave the floating-point range for a matrix of tiny entries; use
    /// [`condition_estimate`](Self::condition_estimate) for a condition number.
    pub fn inverse_norm1_estimate(&self) -> InterpolateResult<F> {
        let n = self.dim();
        let seed = smallest_pivot_index((0..n).map(|k| self.lu[(k, k)]));
        // ‖(A / scale)⁻¹‖₁ = scale ‖A⁻¹‖₁, formed where neither factor is extreme
        inverse_one_norm_estimate(
            n,
            |x: &[F]| self.solve_scaled(&ArrayView1::from(x)).map(|y| y.to_vec()),
            |x: &[F]| {
                self.solve_transposed_scaled(&ArrayView1::from(x))
                    .map(|y| y.to_vec())
            },
            seed.as_slice(),
        )
        .map(|norm| norm / self.scale)
    }

    /// Lower bound of `‖A⁻¹‖₁` for any size, `O(n²)`: Hager's iteration (the algorithm of
    /// LAPACK's `xLACON`) started from the uniform vector, from Higham's graded alternating
    /// vector, from the column that the smallest pivot points at and from an approximate
    /// dominant singular vector — at most 47 solves (typically 21 to 25); see
    /// [`norm_estimate`](super::norm_estimate) for why one start is not enough for kernel
    /// matrices and for what was measured.
    pub fn inverse_norm1_lower_bound(&self) -> InterpolateResult<F> {
        let n = self.dim();
        let seed = smallest_pivot_index((0..n).map(|k| self.lu[(k, k)]));
        inverse_one_norm_lower_bound(
            n,
            |x: &[F]| self.solve_scaled(&ArrayView1::from(x)).map(|y| y.to_vec()),
            |x: &[F]| {
                self.solve_transposed_scaled(&ArrayView1::from(x))
                    .map(|y| y.to_vec())
            },
            seed.as_slice(),
        )
        .map(|norm| norm / self.scale)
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
        for (a, xj) in matrix.row(i).iter().zip(x.iter()) {
            sum -= *a * *xj;
        }
        r[i] = sum;
    }
    r
}

/// Largest absolute column sum, `‖A‖₁`.
pub fn matrix_norm1<F: Float + AddAssign>(matrix: &ArrayView2<F>) -> F {
    let mut best = F::zero();
    for column in matrix.columns() {
        let mut sum = F::zero();
        for v in column.iter() {
            sum += v.abs();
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
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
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
    /// The power of two the matrix was divided by before the reflections: the largest one
    /// that does not exceed its largest absolute entry.
    scale: F,
    /// Largest absolute entry of `A / scale`.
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
        // The matrix is always brought to order one (an exact division by a power of two).
        // The reflectors need sums of squares of its entries, which do not exist beyond the
        // square root of the range; and they are multiplied with right-hand sides, so that a
        // matrix of entries around 1e-138 — whose squares exist — and a right-hand side around
        // 1e-200 gave products below the smallest number and a wrong finite solution.
        let largest = max_abs_entry(matrix);
        let scale = if largest.is_finite() && largest > F::zero() {
            power_of_two_at_most(largest)
        } else {
            F::one()
        };
        let max_abs = largest / scale;
        let mut qr = matrix.mapv(|v| v / scale);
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
            scale,
            max_abs,
        })
    }

    /// Apply `Qᵀ` to a vector of length `m`.
    ///
    /// # Errors
    ///
    /// A vector of the wrong length or with a value that is not finite; `Overflow` when the
    /// product is not representable.
    pub fn apply_qt(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        solve_any_scale(rhs, F::one(), "Q^T vector multiplication", |b| {
            self.reflect(b)
        })
    }

    /// The reflections applied to `rhs` as it is (see [`apply_qt`](Self::apply_qt)).
    fn reflect(&self, rhs: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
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
        // the factors are those of A / scale
        solve_any_scale(rhs, self.scale, "least-squares solve", |b| {
            let qt_b = self.reflect(b)?;
            let mut x = Array1::<F>::zeros(n);
            for i in (0..n).rev() {
                let mut sum = qt_b[i];
                for j in (i + 1)..n {
                    sum -= self.qr[(i, j)] * x[j];
                }
                x[i] = sum / self.r_diag[i];
            }
            Ok(x)
        })
    }

    /// The upper triangular factor `R` (`n x n`) of `A = Q R`.
    pub fn r_factor(&self) -> Array2<F> {
        let n = self.qr.ncols();
        let mut r = Array2::<F>::zeros((n, n));
        for i in 0..n {
            r[(i, i)] = self.r_diag[i] * self.scale;
            for j in (i + 1)..n {
                r[(i, j)] = self.qr[(i, j)] * self.scale;
            }
        }
        r
    }
}

/// Power of two nearest (in the exponent) to `value > 0`, as a float of type `F`; used for
/// scalings that must not introduce any rounding error.
fn nearest_power_of_two<F: Float + FromPrimitive>(value: F) -> F {
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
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
    /// unscaled polynomial basis); `rhs` has length `n`.  The system is refused with
    /// [`InterpolateError::NumericalInstability`] when a pivot is at rounding level or the
    /// estimated 1-norm condition number exceeds `1/ε` ([`LuFactorization::factor_checked`]).
    pub fn solve(&self, rhs: &ArrayView1<F>) -> InterpolateResult<(Array1<F>, Array1<F>)> {
        let (c, d, _) = self.solve_impl(rhs, false)?;
        Ok((c, d))
    }

    /// [`solve`](Self::solve) together with the estimate of the 1-norm condition number of
    /// the assembled (scaled) matrix that is factored for the solve: `‖A‖₁ · est(‖A⁻¹‖₁)`, the
    /// second factor from the LU factors already computed (exact up to 128 unknowns, a lower
    /// bound above, see [`norm_estimate`](super::norm_estimate)).  One
    /// factorization serves both results.  [`solve`](Self::solve) applies the same rule
    /// (an estimate above `1/ε` is an error, see the module documentation).
    pub fn solve_with_condition(
        &self,
        rhs: &ArrayView1<F>,
    ) -> InterpolateResult<(Array1<F>, Array1<F>, F)> {
        let (c, d, condition) = self.solve_impl(rhs, true)?;
        let condition = condition.ok_or_else(|| {
            InterpolateError::ComputationError("condition number estimate missing".to_string())
        })?;
        Ok((c, d, condition))
    }

    fn solve_impl(
        &self,
        rhs: &ArrayView1<F>,
        with_condition: bool,
    ) -> InterpolateResult<(Array1<F>, Array1<F>, Option<F>)> {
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
        // pivot test, then the condition rule (see the module documentation): every solve of an
        // RBF system, with or without the estimate being asked for, is subject to it
        let (lu, kappa) = LuFactorization::factor_checked(&self.matrix.view())?;
        let z = lu.solve_refined(&self.matrix.view(), &full_rhs.view(), 3)?;
        let c = z.slice(scirs2_core::ndarray::s![0..n]).to_owned();
        let d = Array1::from_iter(
            self.column_scales
                .iter()
                .enumerate()
                .map(|(j, w)| z[n + j] * *w),
        );
        let condition = if with_condition { Some(kappa) } else { None };
        Ok((c, d, condition))
    }

    /// Estimate of the 1-norm condition number of the assembled (scaled) matrix, see
    /// [`solve_with_condition`](Self::solve_with_condition).  An error when the matrix is
    /// numerically singular.
    pub fn condition_number_estimate(&self) -> InterpolateResult<F> {
        let lu = LuFactorization::factor(&self.matrix.view())?;
        lu.condition_estimate()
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
        let (lu, _) = LuFactorization::factor_checked(&self.matrix.view())?;
        let z = lu.solve_refined(&self.matrix.view(), &full_rhs.view(), 3)?;
        let inverse = lu.inverse()?;
        let mut residuals = Array1::<F>::zeros(n);
        for i in 0..n {
            residuals[i] = z[i] / inverse[(i, i)];
        }
        Ok(residuals)
    }

    /// Generalized cross-validation score `n ||(I - H) y||² / tr(I - H)²` of the smoother
    /// `y -> f(x_1..x_n)` defined by this system with diagonal term `s * ridge`, `ridge > 0`
    /// and `s = ±1` the sign the system was assembled with (`H = I - s ridge (A^-1)_{nn}`, so
    /// that `(I - H) y = s ridge c`; the sign and the factor `ridge` cancel in the score, which
    /// is therefore the same function of `c` and `A^-1` for either sign).
    ///
    /// For `ridge = 0` the interpolant has `H = I` and the score is `0 / 0`; an error is
    /// returned in that case.
    pub fn gcv_score(&self, rhs: &ArrayView1<F>, ridge: F) -> InterpolateResult<F> {
        let n = self.n;
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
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
        let (lu, _) = LuFactorization::factor_checked(&self.matrix.view())?;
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

    /// Upper triangular `T` with unit diagonal and `-1` above it: every LU pivot is 1 (the pivot
    /// test sees nothing) but `kappa_1(T) = n 2^(n-1)` exactly (`‖T‖₁ = n`, `‖T⁻¹‖₁ = 2^(n-1)`).
    fn kahan<F: Float>(n: usize) -> Array2<F> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                F::one()
            } else if j > i {
                -F::one()
            } else {
                F::zero()
            }
        })
    }

    #[test]
    fn condition_rule_refuses_what_the_pivot_test_cannot_see() {
        // n = 60: kappa_1 = 60 * 2^59 = 3.5e19 >> 1/eps = 4.5e15, all pivots equal to 1
        let t = kahan::<f64>(60);
        let lu = LuFactorization::factor(&t.view()).expect("the pivot test passes");
        assert!((lu.min_relative_pivot() - 1.0).abs() < 1e-15);
        let err = LuFactorization::factor_checked(&t.view()).expect_err("refused by the rule");
        let message = format!("{err}");
        assert!(message.contains("numerically singular"), "{message}");
        assert!(
            message.contains("no digit of the solution is determined"),
            "{message}"
        );
        assert!(
            message.contains("e19") || message.contains("e18"),
            "{message}"
        );
        // n = 40: kappa_1 = 40 * 2^39 = 2.2e13, accepted; the estimate is a lower bound within 3
        let t = kahan::<f64>(40);
        let (_, kappa) = LuFactorization::factor_checked(&t.view()).expect("accepted");
        let exact = 40.0 * 2.0f64.powi(39);
        assert!(
            kappa <= exact * (1.0 + 1e-12) && kappa >= exact / 3.0,
            "{kappa:e}"
        );
        // the same decision in single precision (1/eps = 8.4e6): n = 18 (2.4e6) passes,
        // n = 22 (4.6e7) is refused
        assert!(LuFactorization::factor_checked(&kahan::<f32>(18).view()).is_ok());
        assert!(LuFactorization::factor_checked(&kahan::<f32>(22).view()).is_err());
    }

    #[test]
    fn condition_rule_boundary_and_nan() {
        let limit = condition_limit::<f64>();
        assert_eq!(limit, 1.0 / f64::EPSILON);
        assert!(
            check_condition(limit).is_ok(),
            "exactly 1/eps is not beyond 1/eps"
        );
        assert!(check_condition(limit * (1.0 + 1e-15)).is_err());
        assert!(check_condition(f64::INFINITY).is_err());
        assert!(check_condition(f64::NAN).is_err());
        assert!(check_condition(1.0).is_ok());
    }

    #[test]
    fn augmented_system_solve_applies_the_rule_without_asking_for_the_estimate() {
        // plain system K c = y with K = kahan(60) (`solve`, not `solve_with_condition`)
        let k = kahan::<f64>(60);
        let none = Array2::<f64>::zeros((60, 0));
        let system = AugmentedSystem::assemble(&k.view(), &none.view()).expect("assemble");
        let y = Array1::from_elem(60, 1.0);
        assert!(system.solve(&y.view()).is_err());
        assert!(system.solve_with_condition(&y.view()).is_err());
        assert!(system.leave_one_out_residuals(&y.view()).is_err());
        // the diagnostic returns the number
        assert!(system.condition_number_estimate().expect("diagnostic") > 1.0e18);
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
