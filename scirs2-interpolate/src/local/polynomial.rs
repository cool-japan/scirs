//! Local Polynomial Regression Models
//!
//! This module provides implementations of local polynomial regression methods,
//! which fit polynomial models locally around each prediction point using
//! weighted least squares. These methods are particularly useful for nonparametric
//! regression and smoothing noisy data.
//!
//! The main difference from Moving Least Squares is the additional focus on
//! regression diagnostics, bandwidth selection, and statistical properties.
//!
//! The local fit itself is the one of `crate::local::core` (shared with moving least squares and
//! the parallel models): the intercept of the weighted least-squares polynomial in the scaled
//! coordinates `(x_i - x) / h`, by Householder QR; a rank deficient local system is an error.
//!
//! # Diagnostics (`RegressionResult`)
//!
//! With `m` neighbours of positive weight `w_i`, `p` coefficients, design rows `d_i`, residuals
//! `e_i`, `N = X'WX`, leverages `h_i = w_i d_i' N^-1 d_i` and the weights of the smoother
//! `l_i = w_i (N^-1 e_0 . d_i)` (the fitted value is `sum_i l_i f_i`):
//!
//! * `effective_df` is the trace of the local hat matrix, `sum_i h_i` (`p` for a full rank fit);
//! * `std_error = sqrt(s2 * sum_i l_i^2)`, `s2 = sum_i w_i e_i^2 / sum_i w_i (1 - h_i)`: the
//!   standard error of the fitted value for data with independent errors of one variance,
//!   which `s2` estimates without bias when the local polynomial describes the data in the
//!   neighbourhood.  The kernel weights localise the fit; they are not treated as inverse
//!   variances of the data.  (A formula that does so, `sqrt(ssr / (m - p) * (N^-1)_00)`,
//!   reports less: 0.15, 0.35 and 0.71 of this value for 400 equispaced points on `[0, 10]`
//!   and Gaussian weights of bandwidth 0.1, 0.5 and 2; with equal weights the two coincide.)
//!   A standard error measures the spread of the fitted value, not its bias: where the local
//!   polynomial does not follow the curvature (a bandwidth too wide) the fit is off by more
//!   than its standard error says;
//! * with `robust_se`, the HC3 sandwich estimator `sqrt(sum_i (l_i e_i / (1 - h_i))^2)`, which
//!   does not assume one variance.  The fit itself is the same: `robust_se` does not make the
//!   fitted value less sensitive to outliers.  HC3 is unreliable when a leverage is close to
//!   one: with an inverse-distance weight and the query on a data point its 95% interval
//!   covered 85% in a simulation, and for a quadratic fit to 8 neighbours in 2-D (largest
//!   leverage 0.99) it was four to five times the sampling spread;
//! * `r_squared` is the weighted `R^2` around the weighted mean; NaN when the values do not
//!   vary by more than four rounding errors of their own size.
//!
//! The confidence interval is `value -/+ z * std_error` with the *normal* critical value `z` of
//! the level, not a Student-t quantile, and `std_error` is itself an estimate: with few
//! neighbours the interval is too narrow.  In a simulation with independent normal errors and
//! a linear truth the 95% interval covered 70% with 3 neighbours (`max_points`), 86% with 5,
//! 90% with 8 and 92% with 12.  With `m = p` there are no residual degrees of freedom:
//! `std_error` is NaN and there is no interval.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;
use std::marker::PhantomData;

use super::core::{
    leave_one_out_score, leave_one_out_score_scaled, local_fit, neighbours, validate_problem,
    zero_max_points_error,
};
use super::mls::{PolynomialBasis, WeightFunction};
use crate::error::{InterpolateError, InterpolateResult};

/// Local polynomial regression model result
#[derive(Debug, Clone)]
pub struct RegressionResult<F: Float> {
    /// Fitted value at the query point
    pub value: F,

    /// Standard error of the fitted value, for independent errors of one variance (or the HC3
    /// estimator with `robust_se`); see the module documentation.  NaN when there are no
    /// residual degrees of freedom
    pub std_error: F,

    /// Confidence interval (lower, upper) if confidence level was specified
    pub confidence_interval: Option<(F, F)>,

    /// Local polynomial coefficients in the units of the data, as monomials of `t = x - query`:
    /// the value, then (linear basis) the gradient, then (quadratic basis) the coefficients of
    /// `t_j t_k` for `j <= k`.  A gradient or quadratic coefficient beyond the range of the
    /// type is `±∞` (the value, standard error and interval do not depend on it and are
    /// returned)
    pub coefficients: Array1<F>,

    /// Effective degrees of freedom of this fit (trace of the local hat matrix)
    pub effective_df: F,

    /// Local weighted R² (coefficient of determination); NaN when the weighted values do not
    /// vary by more than four rounding errors of their own size
    pub r_squared: F,
}

/// Configuration for local polynomial regression
#[derive(Debug, Clone)]
pub struct LocalPolynomialConfig<F: Float> {
    /// Bandwidth parameter (controls locality/smoothness)
    pub bandwidth: F,

    /// Weight function to use
    pub weight_fn: WeightFunction,

    /// Polynomial basis to use
    pub basis: PolynomialBasis,

    /// Confidence level for intervals, in the open interval (0, 1) (e.g., 0.95)
    pub confidence_level: Option<F>,

    /// Whether `std_error` is the HC3 (heteroscedasticity-consistent) estimator; the fitted
    /// value does not depend on it
    pub robust_se: bool,

    /// Maximum number of points to use (for efficiency)
    pub max_points: Option<usize>,

    /// Dimensionless `epsilon` of the `InverseDistance` weight `1 / (epsilon + (d/h)²)`; no effect on
    /// the other weights
    pub epsilon: F,
}

impl<F: Float + FromPrimitive> Default for LocalPolynomialConfig<F> {
    fn default() -> Self {
        Self {
            bandwidth: F::from_f64(0.2).unwrap_or_else(F::nan),
            weight_fn: WeightFunction::Gaussian,
            basis: PolynomialBasis::Linear,
            confidence_level: None,
            robust_se: false,
            max_points: None,
            epsilon: F::from_f64(1e-10).unwrap_or_else(F::nan),
        }
    }
}

/// Local Polynomial Regression model
///
/// This model fits a polynomial of specified degree locally around
/// each prediction point using weighted least squares. The weights
/// depend on the distance between the prediction point and the data points.
///
/// The implementation includes:
/// - Multiple weight function options
/// - Polynomial basis options (constant, linear, quadratic)
/// - Standard error estimates
/// - Optional confidence intervals
/// - Local R² and effective degrees of freedom
/// - Support for robust standard errors
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "linalg")]
/// # {
/// use scirs2_core::ndarray::{Array1, Array2, Axis};
/// use scirs2_interpolate::local::polynomial::{
///     LocalPolynomialRegression, LocalPolynomialConfig
/// };
/// use scirs2_interpolate::local::mls::{WeightFunction, PolynomialBasis};
///
/// // Create some 1D data with noise
/// let x = Array1::<f64>::linspace(0.0, 10.0, 50);
/// let mut y = Array1::<f64>::zeros(50);
/// for (i, x_val) in x.iter().enumerate() {
///     // y = sin(x) + some noise
///     y[i] = x_val.sin() + 0.1 * 0.3;
/// }
///
/// // Create a 2D array of points
/// let points = x.clone().insert_axis(Axis(1));
///
/// // Configure and create the local polynomial regression model
/// let config = LocalPolynomialConfig::<f64> {
///     bandwidth: 1.0,
///     weight_fn: WeightFunction::Gaussian,
///     basis: PolynomialBasis::Quadratic,
///     confidence_level: Some(0.95),
///     ..LocalPolynomialConfig::default()
/// };
///
/// let loess = LocalPolynomialRegression::with_config(
///     points,
///     y,
///     config
/// ).expect("Operation failed");
///
/// // Predict at a new point
/// let query = Array1::from_vec(vec![5.0]);
/// let result = loess.fit_at_point(&query.view()).expect("Operation failed");
///
/// // Access the fitted value
/// println!("Fitted value: {}", result.value);
///
/// // Access confidence interval
/// if let Some((lower, upper)) = result.confidence_interval {
///     println!("95% CI: ({}, {})", lower, upper);
/// }
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct LocalPolynomialRegression<F>
where
    F: Float + FromPrimitive + Debug,
{
    /// Points coordinates (input locations)
    points: Array2<F>,

    /// Values at points
    values: Array1<F>,

    /// Configuration for the regression
    config: LocalPolynomialConfig<F>,

    /// Precomputed standard deviation of the response
    response_sd: F,

    /// Marker for generic type parameter
    _phantom: PhantomData<F>,
}

impl<F> LocalPolynomialRegression<F>
where
    F: Float + FromPrimitive + Debug,
{
    /// Get the precomputed standard deviation of the response
    pub fn response_sd(&self) -> F {
        self.response_sd
    }
}

impl<F> LocalPolynomialRegression<F>
where
    F: Float + FromPrimitive + Debug + 'static,
{
    /// Create a new LocalPolynomialRegression with default configuration
    ///
    /// # Arguments
    ///
    /// * `points` - Point coordinates with shape (n_points, n_dims)
    /// * `values` - Values at each point with shape (n_points,)
    /// * `bandwidth` - Bandwidth parameter controlling locality (larger = smoother)
    ///
    /// # Returns
    ///
    /// A new LocalPolynomialRegression model
    pub fn new(points: Array2<F>, values: Array1<F>, bandwidth: F) -> InterpolateResult<Self> {
        let config = LocalPolynomialConfig {
            bandwidth,
            ..LocalPolynomialConfig::default()
        };

        Self::with_config(points, values, config)
    }

    /// Create a new LocalPolynomialRegression with custom configuration
    ///
    /// # Arguments
    ///
    /// * `points` - Point coordinates with shape (n_points, n_dims)
    /// * `values` - Values at each point with shape (n_points,)
    /// * `config` - Configuration for the regression
    ///
    /// # Returns
    ///
    /// A new LocalPolynomialRegression model
    pub fn with_config(
        points: Array2<F>,
        values: Array1<F>,
        config: LocalPolynomialConfig<F>,
    ) -> InterpolateResult<Self> {
        validate_problem(
            &points.view(),
            &values.view(),
            config.bandwidth,
            "local polynomial regression",
        )?;
        if config.max_points == Some(0) {
            return Err(zero_max_points_error());
        }
        if let Some(level) = config.confidence_level {
            if !(level > F::zero() && level < F::one()) {
                return Err(InterpolateError::InvalidValue(
                    "Confidence level must lie strictly between 0 and 1".to_string(),
                ));
            }
        }

        // Precompute standard deviation of the response for standardization
        let mean = values.sum() / F::from_usize(values.len()).unwrap_or_else(F::nan);
        let sum_squared_dev = values.fold(F::zero(), |acc, &v| acc + (v - mean).powi(2));
        let variance = sum_squared_dev / F::from_usize(values.len() - 1).unwrap_or_else(F::nan);
        let response_sd = variance.sqrt();

        Ok(Self {
            points,
            values,
            config,
            response_sd,
            _phantom: PhantomData,
        })
    }

    /// Fit the local polynomial regression at a given point
    ///
    /// # Arguments
    ///
    /// * `x` - Query point with shape (n_dims,)
    ///
    /// # Returns
    ///
    /// Regression result at the query point
    pub fn fit_at_point(&self, x: &ArrayView1<F>) -> InterpolateResult<RegressionResult<F>> {
        // Check dimensions
        if x.len() != self.points.shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query point dimension must match training points".to_string(),
            ));
        }

        let query = x.to_vec();
        let found = neighbours(
            &self.points.view(),
            &query,
            self.config.max_points,
            self.config.weight_fn,
            self.config.bandwidth,
            None,
        )?;
        let fit = local_fit(
            &found,
            &self.points.view(),
            &self.values.view(),
            &query,
            self.config.bandwidth,
            self.config.weight_fn,
            self.config.epsilon,
            self.config.basis,
        )?;
        let diagnostics = fit.diagnostics(self.config.robust_se)?;
        let value = fit.value()?;
        // normal critical value z = Phi^-1(1 - alpha / 2) taken from the upper tail
        let confidence_interval = match self.config.confidence_level {
            Some(level) if diagnostics.std_error.is_finite() => {
                let two = F::one() + F::one();
                let z = scirs2_core::numeric::erf::norm_isf_generic((F::one() - level) / two);
                let margin = z * diagnostics.std_error;
                let (lower, upper) = (value - margin, value + margin);
                if !(lower.is_finite() && upper.is_finite()) {
                    return Err(InterpolateError::overflow(
                        "a confidence bound of the local fit is not representable in the \
                         floating-point type",
                    ));
                }
                Some((lower, upper))
            }
            _ => None,
        };
        Ok(RegressionResult {
            value,
            std_error: diagnostics.std_error,
            confidence_interval,
            coefficients: Array1::from(fit.coefficients()),
            effective_df: diagnostics.effective_df,
            r_squared: diagnostics.r_squared,
        })
    }

    /// Fit the local polynomial regression at multiple points
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (n_points, n_dims)
    ///
    /// # Returns
    ///
    /// Array of fitted values at the query points
    pub fn fit_multiple(&self, points: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if points.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query points dimension must match training points".to_string(),
            ));
        }

        let n_points = points.shape()[0];
        let mut results = Array1::zeros(n_points);

        // The values only: the standard error, the interval and the coefficients of
        // `fit_at_point` are not formed (and cannot fail the call).
        for i in 0..n_points {
            let query = points.row(i).to_vec();
            let found = neighbours(
                &self.points.view(),
                &query,
                self.config.max_points,
                self.config.weight_fn,
                self.config.bandwidth,
                None,
            )?;
            results[i] = local_fit(
                &found,
                &self.points.view(),
                &self.values.view(),
                &query,
                self.config.bandwidth,
                self.config.weight_fn,
                self.config.epsilon,
                self.config.basis,
            )?
            .value()?;
        }

        Ok(results)
    }

    /// Get the configuration used by this local polynomial regression
    pub fn config(&self) -> &LocalPolynomialConfig<F> {
        &self.config
    }

    /// Get the points used by this local polynomial regression
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Get the values used by this local polynomial regression
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// The leave-one-out cross-validation score of every bandwidth: for each bandwidth `h`
    /// the mean of `(fhat_{-i}(x_i) - f_i)^2` over all data points, `fhat_{-i}` being the fit of
    /// this model's configuration (with bandwidth `h`) to all points but `i`, evaluated at `x_i`.
    ///
    /// # Errors
    ///
    /// An empty list, a bandwidth that is not positive and finite, a leave-one-out fit that
    /// fails (for example a rank deficient local system without the left-out point), and
    /// `Overflow` when a score — a mean square of the values — exceeds the range of the type
    /// (values above about `1e154`; [`select_bandwidth`](Self::select_bandwidth) compares the
    /// scores in scaled form and has no such limit).
    pub fn cross_validation_scores(&self, bandwidths: &[F]) -> InterpolateResult<Vec<F>> {
        Self::check_bandwidths(bandwidths)?;
        bandwidths
            .iter()
            .map(|&bandwidth| {
                leave_one_out_score(
                    &self.points.view(),
                    &self.values.view(),
                    bandwidth,
                    self.config.weight_fn,
                    self.config.epsilon,
                    self.config.basis,
                    self.config.max_points,
                )
            })
            .collect()
    }

    /// A non-empty list of positive finite bandwidths.
    fn check_bandwidths(bandwidths: &[F]) -> InterpolateResult<()> {
        if bandwidths.is_empty() {
            return Err(InterpolateError::InvalidValue(
                "Bandwidths array cannot be empty".to_string(),
            ));
        }
        if bandwidths
            .iter()
            .any(|&bandwidth| !(bandwidth.is_finite() && bandwidth > F::zero()))
        {
            return Err(InterpolateError::InvalidValue(
                "Bandwidths must be positive and finite".to_string(),
            ));
        }
        Ok(())
    }

    /// Select the bandwidth with the smallest leave-one-out cross-validation score (see
    /// [`cross_validation_scores`](Self::cross_validation_scores); the first of equal scores).
    ///
    /// # Arguments
    ///
    /// * `bandwidths` - Array of bandwidths to evaluate
    ///
    /// # Returns
    ///
    /// The bandwidth that minimizes the leave-one-out prediction error
    ///
    /// # Errors
    ///
    /// As [`cross_validation_scores`](Self::cross_validation_scores), except that the size of
    /// the values is no reason to fail: the scores are compared for the values divided by a
    /// power of two, so the choice does not depend on the unit of the data.  An invalid entry
    /// is an error (earlier versions silently skipped non-positive bandwidths and did not
    /// leave the point out).
    pub fn select_bandwidth(&self, bandwidths: &[F]) -> InterpolateResult<F> {
        Self::check_bandwidths(bandwidths)?;
        let mut best: Option<(usize, F)> = None;
        for (k, &bandwidth) in bandwidths.iter().enumerate() {
            let (score, _unit) = leave_one_out_score_scaled(
                &self.points.view(),
                &self.values.view(),
                bandwidth,
                self.config.weight_fn,
                self.config.epsilon,
                self.config.basis,
                self.config.max_points,
            )?;
            if best.is_none_or(|(_, smallest)| score < smallest) {
                best = Some((k, score));
            }
        }
        // `check_bandwidths` has refused an empty list
        Ok(bandwidths[best.map_or(0, |(k, _)| k)])
    }
}

/// Create a local polynomial regression model (LOESS)
///
/// This is a convenience function to create a local polynomial regression
/// model with commonly used default settings (Gaussian weights, linear fit).
///
/// # Arguments
///
/// * `points` - Point coordinates with shape (n_points, n_dims)
/// * `values` - Values at each point with shape (n_points,)
/// * `bandwidth` - Bandwidth parameter controlling locality (larger = smoother)
///
/// # Returns
///
/// A LocalPolynomialRegression model with common default settings
#[allow(dead_code)]
pub fn make_loess<F>(
    points: Array2<F>,
    values: Array1<F>,
    bandwidth: F,
) -> InterpolateResult<LocalPolynomialRegression<F>>
where
    F: Float + FromPrimitive + Debug + 'static,
{
    LocalPolynomialRegression::new(points, values, bandwidth)
}

/// Create a local linear regression model (Gaussian weights) that reports
/// heteroscedasticity-consistent (HC3) standard errors and confidence intervals
///
/// Only the standard error differs from [`make_loess`]: the fitted values are the same, so the
/// fit is not less sensitive to outliers.
///
/// # Arguments
///
/// * `points` - Point coordinates with shape (n_points, n_dims)
/// * `values` - Values at each point with shape (n_points,)
/// * `bandwidth` - Bandwidth parameter controlling locality (larger = smoother)
/// * `confidence_level` - Confidence level for intervals (e.g., 0.95)
///
/// # Returns
///
/// A LocalPolynomialRegression model with HC3 standard errors
#[allow(dead_code)]
pub fn make_robust_loess<F>(
    points: Array2<F>,
    values: Array1<F>,
    bandwidth: F,
    confidence_level: F,
) -> InterpolateResult<LocalPolynomialRegression<F>>
where
    F: Float + FromPrimitive + Debug + 'static,
{
    let config = LocalPolynomialConfig {
        bandwidth,
        weight_fn: WeightFunction::Gaussian,
        basis: PolynomialBasis::Linear,
        confidence_level: Some(confidence_level),
        robust_se: true,
        max_points: None,
        epsilon: F::from_f64(1e-10).unwrap_or_else(F::nan),
    };

    LocalPolynomialRegression::with_config(points, values, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{array, Axis};

    /// `y = x^2` at `x = 0..5`, Gaussian weights, linear basis, bandwidth 1.5, query 2.5.
    /// Reference values: 60-digit mpmath weighted least squares and closed-form diagnostics
    /// (scripts/reference_values/gen_interpolate_local_regression.py, `fit`).
    fn squares_model(robust: bool) -> LocalPolynomialRegression<f64> {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0].insert_axis(Axis(1));
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let config = LocalPolynomialConfig {
            bandwidth: 1.5,
            confidence_level: Some(0.95),
            robust_se: robust,
            ..LocalPolynomialConfig::default()
        };
        LocalPolynomialRegression::with_config(x, y, config).expect("model")
    }

    #[test]
    fn local_linear_fit_matches_the_mpmath_reference() {
        let result = squares_model(false)
            .fit_at_point(&array![2.5].view())
            .expect("fit");
        let close = |got: f64, want: f64| {
            assert!(
                ((got - want) / want).abs() < 1e-13,
                "got {got:e}, want {want:e}"
            );
        };
        close(result.value, 7.3369099366065575);
        // gradient 7.5 / h in the scaled coordinates
        close(result.coefficients[1], 5.0);
        close(result.std_error, 9.7310595676498704e-1);
        close(result.effective_df, 2.0);
        close(result.r_squared, 9.2827021494106601e-1);
        let (lower, upper) = result.confidence_interval.expect("interval");
        close(lower, 5.4296573082057921);
        close(upper, 9.2441625650073229);
    }

    #[test]
    fn robust_standard_error_matches_the_hc3_reference() {
        let result = squares_model(true)
            .fit_at_point(&array![2.5].view())
            .expect("fit");
        assert!(
            ((result.std_error - 8.168621866557306e-1) / 8.168621866557306e-1).abs() < 1e-13,
            "{}",
            result.std_error
        );
    }

    #[test]
    fn exact_leave_one_out_differs_from_the_in_sample_error() {
        // y = x^2: the leave-one-out error of a local line is not zero, and selection returns
        // one of the candidates
        let model = squares_model(false);
        let scores = model
            .cross_validation_scores(&[1.5, 2.5, 4.0])
            .expect("scores");
        assert!(scores.iter().all(|s| s.is_finite() && *s > 0.0));
        let best = model.select_bandwidth(&[1.5, 2.5, 4.0]).expect("best");
        let min = scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let best_index = [1.5, 2.5, 4.0]
            .iter()
            .position(|&h| h == best)
            .expect("member");
        assert_eq!(scores[best_index], min);
    }
}
