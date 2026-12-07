//! Utilities for regression analysis

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::Float;

/// Helper functions for working with Float trait to avoid method ambiguity
/// Returns the absolute value of a Float
#[inline]
pub(crate) fn float_abs<F>(x: F) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::abs(x)
}

/// Returns the maximum of two Float values
#[inline]
pub(crate) fn _float_max<F>(a: F, b: F) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::max(a, b)
}

/// Returns the minimum of two Float values
#[inline]
pub(crate) fn _float_min<F>(a: F, b: F) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::min(a, b)
}

/// Returns the natural logarithm of a Float
#[inline]
pub(crate) fn float_ln<F>(x: F) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::ln(x)
}

/// Raises a Float to an integer power
#[inline]
pub(crate) fn float_powi<F>(x: F, n: i32) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::powi(x, n)
}

/// Returns the square root of a Float
#[inline]
pub(crate) fn float_sqrt<F>(x: F) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    scirs2_core::numeric::Float::sqrt(x)
}

/// Bound shared by the ordinary-least-squares helpers below.
pub(crate) trait OlsFloat:
    Float
    + std::iter::Sum<Self>
    + std::fmt::Debug
    + std::fmt::Display
    + 'static
    + scirs2_core::numeric::NumAssign
    + scirs2_core::ndarray::ScalarOperand
    + Send
    + Sync
{
}

impl<F> OlsFloat for F where
    F: Float
        + std::iter::Sum<F>
        + std::fmt::Debug
        + std::fmt::Display
        + 'static
        + scirs2_core::numeric::NumAssign
        + scirs2_core::ndarray::ScalarOperand
        + Send
        + Sync
{
}

/// The error returned for a design matrix whose coefficients are not
/// identifiable.
pub(crate) fn rank_deficient_error(rank: usize, p: usize) -> StatsError {
    StatsError::ComputationError(format!(
        "Design matrix is rank-deficient (rank {rank} with {p} predictors): the \
         coefficients are not identifiable, so their standard errors, t statistics \
         and confidence intervals do not exist. Remove the collinear predictors, or \
         use `multilinear_regression` for the minimum-norm least-squares solution"
    ))
}

/// Thin SVD of the column-equilibrated design matrix `X D^-1`, where `D` is
/// the diagonal of the column 2-norms of `X`.
///
/// Equilibration makes the rank decision and the conditioning independent of
/// the units of the columns: scaling a column by any factor leaves `X D^-1`
/// unchanged. With `X D^-1 = U S V^T`:
///
/// * `beta = D^-1 V S^-1 U^T y`,
/// * `(X^T X)^-1 = D^-1 V S^-2 V^T D^-1`, so
///   `diag((X^T X)^-1)_j = sum_k (V_jk / s_k)^2 / d_j^2`.
pub(crate) struct EquilibratedSvd<F> {
    col_norms: Array1<F>,
    u: Array2<F>,
    s: Array1<F>,
    vt: Array2<F>,
    rank: usize,
    p: usize,
}

impl<F: OlsFloat> EquilibratedSvd<F> {
    /// Factor `x` (n x p). The numerical rank counts the singular values of
    /// `X D^-1` above `max(n, p) * eps * s_max`; a zero column makes the
    /// design rank-deficient by definition.
    ///
    /// Errors: empty or non-finite `x`, or an SVD failure (including a
    /// non-finite singular value).
    pub(crate) fn new(x: &ArrayView2<F>) -> StatsResult<Self> {
        let (n, p) = x.dim();
        if n == 0 || p == 0 {
            return Err(StatsError::InvalidArgument(
                "Design matrix must not be empty".to_string(),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::InvalidArgument(
                "Design matrix contains NaN or infinite values".to_string(),
            ));
        }

        // Column 2-norms, scaled by the column's largest magnitude so that
        // squaring can neither overflow nor underflow.
        let mut col_norms = Array1::<F>::zeros(p);
        for (j, col) in x.columns().into_iter().enumerate() {
            let big = col.iter().fold(F::zero(), |m, &v| m.max(v.abs()));
            if big > F::zero() {
                let ss = col.iter().map(|&v| (v / big) * (v / big)).sum::<F>();
                col_norms[j] = big * ss.sqrt();
            }
        }
        let zero_columns = col_norms.iter().filter(|&&d| d == F::zero()).count();

        let mut xs = x.to_owned();
        for (j, mut col) in xs.columns_mut().into_iter().enumerate() {
            let d = col_norms[j];
            if d > F::zero() {
                col.mapv_inplace(|v| v / d);
            }
        }

        let (u, s, vt) = scirs2_linalg::svd(&xs.view(), false, None).map_err(|e| {
            StatsError::ComputationError(format!("SVD of the design matrix failed: {e}"))
        })?;
        if s.iter().any(|v| !v.is_finite()) || u.ncols() != s.len() || vt.nrows() != s.len() {
            return Err(StatsError::ComputationError(
                "SVD of the design matrix returned non-finite or inconsistent factors".to_string(),
            ));
        }

        let s_max = s.iter().fold(F::zero(), |m, &v| m.max(v));
        let size = F::from(n.max(p)).ok_or_else(|| {
            StatsError::ComputationError("matrix size not representable".to_string())
        })?;
        let tol = size * F::epsilon() * s_max;
        let rank = if zero_columns > 0 {
            // A zero column contributes an exact zero singular value.
            s.iter().filter(|&&v| v > tol).count().min(p - zero_columns)
        } else {
            s.iter().filter(|&&v| v > tol).count()
        };

        Ok(Self {
            col_norms,
            u,
            s,
            vt,
            rank,
            p,
        })
    }

    /// Numerical rank of the design.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// `Err(rank_deficient_error)` unless the design has full column rank.
    pub(crate) fn require_full_rank(&self) -> StatsResult<()> {
        if self.rank < self.p {
            Err(rank_deficient_error(self.rank, self.p))
        } else {
            Ok(())
        }
    }

    /// Least-squares coefficients `D^-1 V S^-1 U^T y` (full rank only).
    pub(crate) fn solve(&self, y: &ArrayView1<F>) -> StatsResult<Array1<F>> {
        self.require_full_rank()?;
        if y.len() != self.u.nrows() {
            return Err(StatsError::DimensionMismatch(format!(
                "Design matrix has {} rows but y has length {}",
                self.u.nrows(),
                y.len()
            )));
        }
        let uty = self.u.t().dot(y);
        let mut beta = Array1::<F>::zeros(self.p);
        for (k, (&c, &s)) in uty.iter().zip(self.s.iter()).enumerate() {
            let w = c / s;
            for j in 0..self.p {
                beta[j] += self.vt[[k, j]] * w;
            }
        }
        for j in 0..self.p {
            beta[j] /= self.col_norms[j];
        }
        Ok(beta)
    }

    /// `diag((X^T X)^-1)` from the same factorisation (full rank only).
    pub(crate) fn inverse_gram_diagonal(&self) -> StatsResult<Array1<F>> {
        self.require_full_rank()?;
        let mut diag = Array1::<F>::zeros(self.p);
        for j in 0..self.p {
            let mut acc = F::zero();
            for (k, &s) in self.s.iter().enumerate() {
                let v = self.vt[[k, j]] / s;
                acc += v * v;
            }
            let d = self.col_norms[j];
            diag[j] = acc / d / d;
        }
        if diag.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::ComputationError(
                "Coefficient variances are not representable (overflow)".to_string(),
            ));
        }
        Ok(diag)
    }
}

/// Calculate the standard errors of ordinary-least-squares coefficients:
/// `sqrt(mse * diag((X^T X)^-1))`, with `mse = sum(residuals^2) / df` and
/// `(X^T X)^-1` taken from the SVD of the column-equilibrated design
/// ([`EquilibratedSvd`]); `X^T X` is never formed or inverted.
///
/// Errors (instead of fabricated values): a rank-deficient design
/// ([`rank_deficient_error`]), `df == 0`, or a factorisation failure.
pub(crate) fn calculate_std_errors<F: OlsFloat>(
    x: &ArrayView2<F>,
    residuals: &ArrayView1<F>,
    df: usize,
) -> StatsResult<Array1<F>> {
    if df == 0 {
        return Err(StatsError::InvalidArgument(
            "Standard errors need at least one residual degree of freedom".to_string(),
        ));
    }
    let df_f = F::from(df).ok_or_else(|| {
        StatsError::ComputationError("degrees of freedom not representable".to_string())
    })?;
    let mse = residuals.iter().map(|&r| r * r).sum::<F>() / df_f;
    let diag = EquilibratedSvd::new(x)?.inverse_gram_diagonal()?;
    Ok(diag.mapv(|v| (v * mse).sqrt()))
}

/// Calculate t-values `coef / se` for regression coefficients.
///
/// Plain IEEE division: a zero standard error (an exact fit) gives `±inf`
/// (or NaN for a zero coefficient), and a NaN standard error gives NaN. No
/// placeholder value is substituted.
pub(crate) fn calculate_t_values<F>(coefficients: &Array1<F>, stderrors: &Array1<F>) -> Array1<F>
where
    F: Float + 'static + std::fmt::Display,
{
    coefficients
        .iter()
        .zip(stderrors.iter())
        .map(|(&coef, &se)| coef / se)
        .collect::<Array1<F>>()
}

/// Find repeated elements in an array and return their indices
pub(crate) fn find_repeats<F>(x: &ArrayView1<F>) -> Vec<Vec<usize>>
where
    F: Float + 'static + std::fmt::Display,
{
    let n = x.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();

    // Sort indices based on values in x
    sorted_indices.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap_or(std::cmp::Ordering::Equal));

    // Find repeats
    let mut result = Vec::new();
    let mut i = 0;

    while i < n {
        let mut j = i + 1;
        // Find end of repeated sequence
        while j < n && (x[sorted_indices[j]] - x[sorted_indices[i]]).abs() < F::epsilon() {
            j += 1;
        }

        // If we found repeats
        if j - i > 1 {
            let mut indices = Vec::new();
            for &idx in sorted_indices.iter().skip(i).take(j - i) {
                indices.push(idx);
            }
            result.push(indices);
        }

        i = j;
    }

    result
}

/// Compute the median of slopes between all pairs of points
pub(crate) fn compute_median_slope<F>(x: &ArrayView1<F>, y: &ArrayView1<F>) -> F
where
    F: Float + std::iter::Sum<F> + 'static + std::fmt::Display,
{
    let n = x.len();
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);

    // Calculate slopes between all pairs of points
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[j] - x[i];
            if dx.abs() > F::epsilon() {
                let dy = y[j] - y[i];
                slopes.push(dy / dx);
            }
        }
    }

    // Sort slopes to find median
    slopes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Get median slope
    let mid = slopes.len() / 2;
    if slopes.len() % 2 == 0 && !slopes.is_empty() {
        (slopes[mid - 1] + slopes[mid]) / F::from(2.0).expect("Failed to convert constant to float")
    } else if !slopes.is_empty() {
        slopes[mid]
    } else {
        F::zero() // No valid slopes, return zero
    }
}

/// Two-sided standard normal critical value for a confidence level `c`:
/// `z = Phi^{-1}((1 + c) / 2)`, computed as `norm_isf((1 - c) / 2)` so that
/// `1 + c` is never rounded (`scirs2_core::numeric::erf::norm_isf_generic`).
///
/// `name` is the caller's parameter name, used in the error message.
///
/// Errors: `c` outside the open interval `(0, 1)` or NaN
/// ([`crate::level_validation::check_open_unit`]); `c = 1` would give an
/// infinitely wide interval.
pub(crate) fn two_sided_z<F: Float + std::fmt::Display>(
    name: &str,
    conf_level: F,
) -> StatsResult<F> {
    let c = crate::level_validation::check_open_unit(name, conf_level)?;
    let half = F::from(0.5)
        .ok_or_else(|| StatsError::ComputationError("0.5 not representable".to_string()))?;
    Ok(scirs2_core::numeric::erf::norm_isf_generic(
        (F::one() - c) * half,
    ))
}

/// Compute the median absolute deviation from zero for a set of data
pub(crate) fn median_abs_deviation_from_zero<F>(x: &ArrayView1<F>) -> F
where
    F: Float + 'static + std::fmt::Display,
{
    let abs_x: Vec<F> = x.iter().map(|&val| float_abs(val)).collect();

    // Sort the absolute values
    let mut sorted_abs_x = abs_x.clone();
    sorted_abs_x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Compute median
    let n = sorted_abs_x.len();
    if n == 0 {
        return F::zero();
    }

    let mid = n / 2;
    if n.is_multiple_of(2) {
        (sorted_abs_x[mid - 1] + sorted_abs_x[mid])
            / F::from(2.0).expect("Failed to convert constant to float")
    } else {
        sorted_abs_x[mid]
    }
}

/// Add a column of ones to a matrix for an intercept term
pub(crate) fn add_intercept<F>(x: &ArrayView2<F>) -> Array2<F>
where
    F: Float + 'static + std::fmt::Display,
{
    let n = x.nrows();
    let p = x.ncols();

    let mut x_with_intercept = Array2::zeros((n, p + 1));

    // Fill the first column with 1.0 for the intercept
    for i in 0..n {
        x_with_intercept[[i, 0]] = F::one();
    }

    // Copy the original data to the remaining columns
    for i in 0..n {
        for j in 0..p {
            x_with_intercept[[i, j + 1]] = x[[i, j]];
        }
    }

    x_with_intercept
}

/// Calculate residuals from actual y and predicted y
pub(crate) fn _calculate_residuals<F>(y: &ArrayView1<F>, ypred: &Array1<F>) -> Array1<F>
where
    F: Float + 'static + std::fmt::Display,
{
    y.to_owned() - ypred
}

/// Calculate mean and sum of squares
pub(crate) fn calculate_sum_of_squares<F>(
    y: &ArrayView1<F>,
    residuals: &ArrayView1<F>,
) -> (F, F, F, F)
where
    F: Float + std::iter::Sum<F> + 'static + std::fmt::Display,
{
    let n = y.len();
    let y_mean = y.iter().cloned().sum::<F>() / F::from(n).expect("Failed to convert to float");

    // Total sum of squares
    let ss_total = y
        .iter()
        .map(|&yi| scirs2_core::numeric::Float::powi(yi - y_mean, 2))
        .sum::<F>();

    // Residual sum of squares
    let ss_residual = residuals
        .iter()
        .map(|&ri| scirs2_core::numeric::Float::powi(ri, 2))
        .sum::<F>();

    // Explained sum of squares
    let ss_explained = ss_total - ss_residual;

    (y_mean, ss_total, ss_residual, ss_explained)
}
