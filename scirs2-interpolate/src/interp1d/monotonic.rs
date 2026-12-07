//! Monotonic interpolation methods beyond PCHIP
//!
//! This module provides additional monotonic interpolation methods that preserve
//! the monotonicity of the input data, avoiding unwanted oscillations that can occur
//! with standard cubic spline interpolation.
//!
//! The methods include:
//! - Hyman filtered cubic spline interpolation
//! - Steffen's method for guaranteed monotonicity
//! - Modified Akima interpolation with monotonicity preservation
//!
//! These methods have different characteristics and may be suitable for different
//! types of data, but all preserve monotonicity where the data is monotonic.

use crate::error::{InterpolateError, InterpolateResult};
use crate::interp1d::pchip::{find_segment, hermite_eval, pchip_derivatives};
use crate::spline::CubicSpline;
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + FromPrimitive>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// `true` when `a` and `b` are both strictly positive or both strictly negative.
/// Comparing signs (rather than testing `a * b > 0`) cannot underflow for tiny data.
#[inline]
fn strictly_same_sign<F: Float>(a: F, b: F) -> bool {
    (a > F::zero() && b > F::zero()) || (a < F::zero() && b < F::zero())
}

/// `true` when `a` and `b` are non-zero with opposite signs.
#[inline]
fn opposite_sign<F: Float>(a: F, b: F) -> bool {
    (a > F::zero() && b < F::zero()) || (a < F::zero() && b > F::zero())
}

/// Enum for the different monotonic interpolation methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MonotonicMethod {
    /// PCHIP (Piecewise Cubic Hermite Interpolating Polynomial); the derivatives are
    /// computed by the same routine as [`crate::interp1d::pchip::PchipInterpolator`]
    /// (`scipy.interpolate.PchipInterpolator`).  Unlike that type, points outside the
    /// data range are always continued with the end cubic (SciPy's behaviour) when
    /// `extrapolate` is true.
    Pchip,

    /// Hyman filtering applied to a cubic spline
    /// Reduces the derivatives at each point if necessary to ensure monotonicity
    Hyman,

    /// Steffen's method for monotonic interpolation
    /// Guarantees monotonicity and no overshooting by construction
    Steffen,

    /// Akima-like weighted slope average followed by a monotonicity clamp.
    ///
    /// This is **not** `scipy.interpolate.Akima1DInterpolator(method='makima')` (use
    /// [`crate::advanced::akima::AkimaMethod::Makima`] for that) and not Akima's original
    /// method either.  With the secant slopes `s1, s2, s3, s4` around knot `i`
    /// (`s2` left, `s3` right of it, `s1`/`s4` the next ones outwards, linearly extended
    /// at the ends), the derivative is
    /// `(w1 * s3 + w2 * s2) / (w1 + w2)` with `w1 = |s3 - s2|` and `w2 = |s1 - s4|`
    /// (the arithmetic mean `(s2 + s3) / 2` when both weights are exactly zero).  It is then
    /// set to `0` where `s2` and `s3` do not share a strict sign, and limited to
    /// `3 * min(|s2|, |s3|)` in magnitude otherwise.  The end derivatives are the harmonic
    /// mean of the first (last) two slopes (zero if their signs differ), limited to
    /// `3 * |s|` of the end slope.  For two points it is linear; for three points the
    /// end derivatives are the end slopes and the middle one is the mean of both slopes
    /// (zero if their signs differ).
    ModifiedAkima,
}

/// Monotonic interpolator that preserves monotonicity in the data
///
/// All these methods guarantee that the resulting interpolation function will
/// preserve monotonicity in the data, meaning that if the data is increasing/decreasing
/// over an interval, the interpolant will be as well.
#[derive(Debug, Clone)]
pub struct MonotonicInterpolator<F: Float> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Derivatives at points
    derivatives: Array1<F>,
    /// Interpolation method used
    method: MonotonicMethod,
    /// Extrapolation mode
    extrapolate: bool,
}

impl<F: Float> MonotonicInterpolator<F> {
    /// Get the interpolation method
    pub fn method(&self) -> MonotonicMethod {
        self.method
    }
}

impl<F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat>
    MonotonicInterpolator<F>
{
    /// Create a new monotonic interpolator
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be sorted in ascending order)
    /// * `y` - The y coordinates (must have the same length as x)
    /// * `method` - The monotonic interpolation method to use
    /// * `extrapolate` - Whether to extrapolate beyond the data range
    ///
    /// # Returns
    ///
    /// A new `MonotonicInterpolator` object
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `x` and `y` have different lengths
    /// - `x` is not sorted in ascending order
    /// - There are fewer than 2 points
    /// - For some methods, if there are fewer than the required number of points
    pub fn new(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        method: MonotonicMethod,
        extrapolate: bool,
    ) -> InterpolateResult<Self> {
        // Check inputs
        if x.len() != y.len() {
            return Err(InterpolateError::invalid_input(
                "x and y arrays must have the same length".to_string(),
            ));
        }

        if x.len() < 2 {
            return Err(InterpolateError::insufficient_points(
                2,
                x.len(),
                "monotonic interpolation",
            ));
        }

        // Check that x is strictly increasing (also rejects NaN)
        for i in 1..x.len() {
            if x[i].partial_cmp(&x[i - 1]) != Some(std::cmp::Ordering::Greater) {
                return Err(InterpolateError::invalid_input(
                    "x values must be sorted in ascending order".to_string(),
                ));
            }
        }

        // Clone input arrays
        let x_arr = x.to_owned();
        let y_arr = y.to_owned();

        // Compute derivatives based on the selected method
        let derivatives = match method {
            MonotonicMethod::Pchip => Self::find_pchip_derivatives(&x_arr, &y_arr)?,
            MonotonicMethod::Hyman => Self::find_hyman_derivatives(&x_arr, &y_arr)?,
            MonotonicMethod::Steffen => Self::find_steffen_derivatives(&x_arr, &y_arr)?,
            MonotonicMethod::ModifiedAkima => {
                Self::find_modified_akima_derivatives(&x_arr, &y_arr)?
            }
        };

        Ok(MonotonicInterpolator {
            x: x_arr,
            y: y_arr,
            derivatives,
            method,
            extrapolate,
        })
    }

    /// Evaluate the interpolation at the given point
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinate at which to evaluate the interpolation
    ///
    /// # Returns
    ///
    /// The interpolated y value at `xnew`
    ///
    /// # Errors
    ///
    /// Returns an error if `xnew` is outside the interpolation range and
    /// extrapolation is disabled.
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        // Check if we're extrapolating
        let is_extrapolating = xnew < self.x[0] || xnew > self.x[self.x.len() - 1];
        if is_extrapolating && !self.extrapolate {
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }

        // Segment containing xnew (binary search); the end segments serve extrapolation
        let idx = find_segment(&self.x, xnew);

        // Knots reproduce the data exactly
        if xnew == self.x[idx] {
            return Ok(self.y[idx]);
        }
        if xnew == self.x[idx + 1] {
            return Ok(self.y[idx + 1]);
        }

        Ok(hermite_eval(
            self.x[idx],
            self.x[idx + 1],
            self.y[idx],
            self.y[idx + 1],
            self.derivatives[idx],
            self.derivatives[idx + 1],
            xnew,
        ))
    }

    /// Evaluate the interpolation at multiple points
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinates at which to evaluate the interpolation
    ///
    /// # Returns
    ///
    /// The interpolated y values at `xnew`
    ///
    /// # Errors
    ///
    /// Returns an error if any point in `xnew` is outside the interpolation range
    /// and extrapolation is disabled.
    pub fn evaluate_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.evaluate(x)?;
        }
        Ok(result)
    }

    /// Compute PCHIP derivatives.
    ///
    /// This is the same routine that backs [`crate::interp1d::pchip::PchipInterpolator`]
    /// (`scipy.interpolate.PchipInterpolator._find_derivatives`); there is a single
    /// implementation of the PCHIP derivative rule in the crate.
    fn find_pchip_derivatives(x: &Array1<F>, y: &Array1<F>) -> InterpolateResult<Array1<F>> {
        Ok(pchip_derivatives(x, y))
    }

    /// Compute Hyman-filtered cubic spline derivatives
    ///
    /// This method starts with a standard cubic spline and then applies Hyman filtering
    /// to ensure monotonicity is preserved.
    ///
    /// Reference: Hyman, J. M. (1983). "Accurate monotonicity preserving cubic interpolation".
    fn find_hyman_derivatives(x: &Array1<F>, y: &Array1<F>) -> InterpolateResult<Array1<F>> {
        let n = x.len();
        let mut derivatives = Array1::zeros(n);

        // Start with a natural cubic spline (zero second derivatives at endpoints)
        if let Ok(spline) = CubicSpline::new(&x.view(), &y.view()) {
            // Get the derivatives from the cubic spline
            for i in 0..n {
                derivatives[i] = spline.derivative(x[i]).unwrap_or(F::zero());
            }
        } else {
            // If the cubic spline fails, fall back to PCHIP
            return Self::find_pchip_derivatives(x, y);
        }

        // Calculate segment slopes
        let mut slopes = Array1::zeros(n - 1);
        for i in 0..n - 1 {
            slopes[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }

        // Apply Hyman filtering to ensure monotonicity
        let three = F::from_f64(3.0).ok_or_else(|| {
            InterpolateError::ComputationError(
                "Failed to convert constant 3.0 to float type".to_string(),
            )
        })?;

        for i in 0..n {
            // For interior points, check adjacent slopes
            if i > 0 && i < n - 1 {
                let left_slope = slopes[i - 1];
                let right_slope = slopes[i];

                // Determine monotonicity
                if !strictly_same_sign(left_slope, right_slope) {
                    // Not monotonic, set derivative to zero
                    derivatives[i] = F::zero();
                } else {
                    // Monotonic, check for overshoot
                    let max_slope = three * F::min(left_slope.abs(), right_slope.abs());
                    if derivatives[i].abs() > max_slope {
                        // Reduce derivative to ensure monotonicity
                        derivatives[i] = max_slope * derivatives[i].signum();
                    }
                }
            } else if i == 0 {
                // First point: ensure derivative matches sign of first slope
                let slope = slopes[0];
                if opposite_sign(slope, derivatives[0]) {
                    // Different signs, set to zero
                    derivatives[0] = F::zero();
                } else if derivatives[0].abs() > three * slope.abs() {
                    // Reduce derivative to at most 3 times the slope
                    derivatives[0] = three * slope;
                }
            } else {
                // Last point: ensure derivative matches sign of last slope
                let slope = slopes[n - 2];
                if opposite_sign(slope, derivatives[n - 1]) {
                    // Different signs, set to zero
                    derivatives[n - 1] = F::zero();
                } else if derivatives[n - 1].abs() > three * slope.abs() {
                    // Reduce derivative to at most 3 times the slope
                    derivatives[n - 1] = three * slope;
                }
            }
        }

        Ok(derivatives)
    }

    /// Compute Steffen's monotonic derivatives
    ///
    /// Steffen's method guarantees monotonicity and no overshooting by construction.
    /// It's more restrictive than other methods but ensures a well-behaved interpolant.
    ///
    /// Reference: Steffen, M. (1990). "A simple method for monotonic interpolation in one dimension".
    fn find_steffen_derivatives(x: &Array1<F>, y: &Array1<F>) -> InterpolateResult<Array1<F>> {
        let n = x.len();
        let mut derivatives = Array1::zeros(n);

        // Handle special case: only two points, use linear interpolation
        if n == 2 {
            let slope = (y[1] - y[0]) / (x[1] - x[0]);
            derivatives[0] = slope;
            derivatives[1] = slope;
            return Ok(derivatives);
        }

        // Calculate segment slopes
        let mut slopes = Array1::zeros(n - 1);
        for i in 0..n - 1 {
            slopes[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }

        // Calculate derivatives for interior points using Steffen's method
        for i in 1..n - 1 {
            let p1 = slopes[i - 1]; // Left slope
            let p2 = slopes[i]; // Right slope

            // Calculate auxiliary values for monotonicity conditions
            let h1 = x[i] - x[i - 1];
            let h2 = x[i + 1] - x[i];

            // Weighted average of secant slopes
            let a = (h2 * p1 + h1 * p2) / (h1 + h2);

            // Bound derivatives to prevent overshooting
            let min_slope = F::min(p1.abs(), p2.abs());
            let min_slope_signed = if strictly_same_sign(p1, p2) {
                min_slope * p1.signum()
            } else {
                F::zero()
            };

            // Set derivative to maintain monotonicity
            derivatives[i] = min_slope_signed;

            // Only if the slopes have the same sign, use a weighted average approach
            if strictly_same_sign(p1, p2) {
                // Bound the derivative to ensure monotonicity
                let two = F::from_f64(2.0).ok_or_else(|| {
                    InterpolateError::ComputationError(
                        "Failed to convert constant 2.0 to float type".to_string(),
                    )
                })?;
                derivatives[i] = F::min(a.abs(), min_slope * two) * a.signum();
            }
        }

        // Steffen's method for endpoints - use one-sided formulas
        // For the first point
        let p1 = slopes[0];
        derivatives[0] = p1;

        // For the last point
        let p2 = slopes[n - 2];
        derivatives[n - 1] = p2;

        Ok(derivatives)
    }

    /// Compute modified Akima derivatives with monotonicity preservation
    ///
    /// This method combines Akima's approach for robustness to outliers with
    /// modifications to ensure monotonicity is preserved.
    ///
    /// Reference: Akima, H. (1970). "A new method of interpolation and smooth curve fitting based on local procedures".
    fn find_modified_akima_derivatives(
        x: &Array1<F>,
        y: &Array1<F>,
    ) -> InterpolateResult<Array1<F>> {
        let n = x.len();
        let mut derivatives = Array1::zeros(n);

        // Handle special cases with few points
        if n == 2 {
            // Linear case
            let slope = (y[1] - y[0]) / (x[1] - x[0]);
            derivatives[0] = slope;
            derivatives[1] = slope;
            return Ok(derivatives);
        } else if n == 3 {
            // Simple case with three points
            let slope1 = (y[1] - y[0]) / (x[1] - x[0]);
            let slope2 = (y[2] - y[1]) / (x[2] - x[1]);

            // Set derivatives using weighted arithmetic mean at the middle point
            derivatives[0] = slope1;
            derivatives[1] = (slope1 + slope2) / F::from_f64(2.0).expect("Test/example failed");
            derivatives[2] = slope2;

            // Apply monotonicity filter
            if !strictly_same_sign(slope1, slope2) {
                derivatives[1] = F::zero();
            }

            return Ok(derivatives);
        }

        // Calculate segment slopes
        let mut slopes = Array1::zeros(n - 1);
        for i in 0..n - 1 {
            slopes[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }

        // For interior points
        for i in 1..n - 1 {
            let s1 = if i > 1 {
                slopes[i - 2]
            } else {
                F::from_f64(2.0).expect("Failed to convert 2.0 to target float type") * slopes[0]
                    - slopes[1]
            };
            let s2 = slopes[i - 1];
            let s3 = slopes[i];
            let s4 = if i < n - 2 {
                slopes[i + 1]
            } else {
                F::from_f64(2.0).expect("Failed to convert 2.0 to target float type")
                    * slopes[n - 2]
                    - slopes[n - 3]
            };

            // Calculate weights using Akima's formula
            let w1 = (s3 - s2).abs();
            let w2 = (s1 - s4).abs();

            // Apply modified Akima formula with monotonicity preservation
            if w1 + w2 == F::zero() {
                // Both weights are exactly zero (equal slopes): use the arithmetic mean.
                // No absolute threshold: the weights are slope differences and any
                // non-zero pair gives a well-defined convex combination at every scale.
                derivatives[i] = (s2 + s3) / F::from_f64(2.0).expect("Test/example failed");
            } else {
                // Regular case: use weighted mean
                // (w1 s3 + w2 s2) / (w1 + w2), written so that no product of two slopes
                // (which would over- or underflow for very large / small data) is formed
                derivatives[i] = s2 + (w1 / (w1 + w2)) * (s3 - s2);
            }

            // Check for monotonicity and apply filter if needed
            if !strictly_same_sign(s2, s3) {
                // Non-monotonic segment - set derivative to zero
                derivatives[i] = F::zero();
            } else {
                // Monotonic segment - bound derivative to prevent overshooting
                let three = F::from_f64(3.0).expect("Test/example failed");
                let max_slope = three * F::min(s2.abs(), s3.abs());
                if derivatives[i].abs() > max_slope {
                    derivatives[i] = max_slope * derivatives[i].signum();
                }
            }
        }

        // Endpoints - use modified Akima formulation
        // For the first point
        let s1 = slopes[0];
        let s2 = if n > 2 { slopes[1] } else { s1 };
        if !strictly_same_sign(s1, s2) {
            derivatives[0] = F::zero(); // Non-monotonic
        } else {
            // harmonic mean 2 s1 s2 / (s1 + s2), arranged so that it cannot underflow
            derivatives[0] = F::from_f64(2.0).expect("Failed to convert 2.0 to target float type")
                * (s1 / (s1 + s2))
                * s2;
            // Apply bounds
            let three = F::from_f64(3.0).expect("Test/example failed");
            let max_slope = three * s1.abs();
            if derivatives[0].abs() > max_slope {
                derivatives[0] = max_slope * derivatives[0].signum();
            }
        }

        // For the last point
        let s1 = slopes[n - 2];
        let s2 = if n > 2 { slopes[n - 3] } else { s1 };
        if !strictly_same_sign(s1, s2) {
            derivatives[n - 1] = F::zero(); // Non-monotonic
        } else {
            // harmonic mean 2 s1 s2 / (s1 + s2), arranged so that it cannot underflow
            derivatives[n - 1] = F::from_f64(2.0)
                .expect("Failed to convert 2.0 to target float type")
                * (s1 / (s1 + s2))
                * s2;
            // Apply bounds
            let three = F::from_f64(3.0).expect("Test/example failed");
            let max_slope = three * s1.abs();
            if derivatives[n - 1].abs() > max_slope {
                derivatives[n - 1] = max_slope * derivatives[n - 1].signum();
            }
        }

        Ok(derivatives)
    }
}

/// Convenience function for monotonic interpolation
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `xnew` - The points at which to interpolate
/// * `method` - The monotonic interpolation method to use
/// * `extrapolate` - Whether to extrapolate beyond the data range
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::interp1d::monotonic::{monotonic_interpolate, MonotonicMethod};
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let xnew = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = monotonic_interpolate(
///     &x.view(),
///     &y.view(),
///     &xnew.view(),
///     MonotonicMethod::Steffen,
///     true
/// ).expect("Test/example failed");
/// ```
#[allow(dead_code)]
pub fn monotonic_interpolate<
    F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat,
>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
    method: MonotonicMethod,
    extrapolate: bool,
) -> InterpolateResult<Array1<F>> {
    let interp = MonotonicInterpolator::new(x, y, method, extrapolate)?;
    interp.evaluate_array(xnew)
}

/// Convenience function for Hyman filtered cubic spline interpolation
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `xnew` - The points at which to interpolate
/// * `extrapolate` - Whether to extrapolate beyond the data range
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::interp1d::monotonic::hyman_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let xnew = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = hyman_interpolate(&x.view(), &y.view(), &xnew.view(), true).expect("Test/example failed");
/// ```
#[allow(dead_code)]
pub fn hyman_interpolate<F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
    extrapolate: bool,
) -> InterpolateResult<Array1<F>> {
    monotonic_interpolate(x, y, xnew, MonotonicMethod::Hyman, extrapolate)
}

/// Convenience function for Steffen's monotonic interpolation
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `xnew` - The points at which to interpolate
/// * `extrapolate` - Whether to extrapolate beyond the data range
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::interp1d::monotonic::steffen_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let xnew = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = steffen_interpolate(&x.view(), &y.view(), &xnew.view(), true).expect("Test/example failed");
/// ```
#[allow(dead_code)]
pub fn steffen_interpolate<F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
    extrapolate: bool,
) -> InterpolateResult<Array1<F>> {
    monotonic_interpolate(x, y, xnew, MonotonicMethod::Steffen, extrapolate)
}

/// Convenience function for modified Akima monotonic interpolation
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `xnew` - The points at which to interpolate
/// * `extrapolate` - Whether to extrapolate beyond the data range
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::interp1d::monotonic::modified_akima_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let xnew = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = modified_akima_interpolate(&x.view(), &y.view(), &xnew.view(), true).expect("Test/example failed");
/// ```
#[allow(dead_code)]
pub fn modified_akima_interpolate<
    F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat,
>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
    extrapolate: bool,
) -> InterpolateResult<Array1<F>> {
    monotonic_interpolate(x, y, xnew, MonotonicMethod::ModifiedAkima, extrapolate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_monotonic_methods_at_data_points() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        // Test each method at the data points
        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");

            // All methods should exactly reproduce the data points
            assert_relative_eq!(
                interp
                    .evaluate(0.0)
                    .expect("Interpolation evaluation failed"),
                0.0
            );
            assert_relative_eq!(
                interp
                    .evaluate(1.0)
                    .expect("Interpolation evaluation failed"),
                1.0
            );
            assert_relative_eq!(
                interp
                    .evaluate(2.0)
                    .expect("Interpolation evaluation failed"),
                4.0
            );
            assert_relative_eq!(
                interp
                    .evaluate(3.0)
                    .expect("Interpolation evaluation failed"),
                9.0
            );
        }
    }

    #[test]
    fn test_monotonicity_preservation() {
        // Test with data that has monotonic segments
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 0.5, 0.0, 0.5, 2.0];

        // Test each method
        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");

            // Check monotonicity preservation in the first segment (increasing)
            let y_0_25 = interp.evaluate(0.25).expect("Test/example failed");
            let y_0_50 = interp.evaluate(0.50).expect("Test/example failed");
            let y_0_75 = interp.evaluate(0.75).expect("Test/example failed");
            assert!(y_0_25 <= y_0_50 && y_0_50 <= y_0_75);

            // Check monotonicity preservation in the second segment (decreasing)
            let y_1_25 = interp.evaluate(1.25).expect("Test/example failed");
            let y_1_50 = interp.evaluate(1.50).expect("Test/example failed");
            let y_1_75 = interp.evaluate(1.75).expect("Test/example failed");
            assert!(y_1_25 >= y_1_50 && y_1_50 >= y_1_75);

            // Check third segment (decreasing)
            let y_2_25 = interp.evaluate(2.25).expect("Test/example failed");
            let y_2_50 = interp.evaluate(2.50).expect("Test/example failed");
            let y_2_75 = interp.evaluate(2.75).expect("Test/example failed");
            assert!(y_2_25 >= y_2_50 && y_2_50 >= y_2_75);

            // Check fourth segment (increasing)
            let y_3_25 = interp.evaluate(3.25).expect("Test/example failed");
            let y_3_50 = interp.evaluate(3.50).expect("Test/example failed");
            let y_3_75 = interp.evaluate(3.75).expect("Test/example failed");
            assert!(y_3_25 <= y_3_50 && y_3_50 <= y_3_75);

            // Check fifth segment (increasing)
            let y_4_25 = interp.evaluate(4.25).expect("Test/example failed");
            let y_4_50 = interp.evaluate(4.50).expect("Test/example failed");
            let y_4_75 = interp.evaluate(4.75).expect("Test/example failed");
            assert!(y_4_25 <= y_4_50 && y_4_50 <= y_4_75);
        }
    }

    #[test]
    fn test_avoid_overshooting() {
        // Test with data that has a sharp turn
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 0.0, 0.0, 1.0, 1.0];

        // Test each method
        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");

            // Check values in each segment
            // First segment (flat)
            let y_0_5 = interp.evaluate(0.5).expect("Test/example failed");
            assert_relative_eq!(y_0_5, 0.0, max_relative = 1e-8);

            // Second segment (flat)
            let y_1_5 = interp.evaluate(1.5).expect("Test/example failed");
            assert_relative_eq!(y_1_5, 0.0, max_relative = 1e-8);

            // Third segment (increasing)
            let y_2_25 = interp.evaluate(2.25).expect("Test/example failed");
            let y_2_50 = interp.evaluate(2.50).expect("Test/example failed");
            let y_2_75 = interp.evaluate(2.75).expect("Test/example failed");

            // Values should be monotonic
            assert!(y_2_25 <= y_2_50 && y_2_50 <= y_2_75);

            // Values should not become negative (undershoot)
            assert!(y_2_25 >= 0.0);
            assert!(y_2_50 >= 0.0);
            assert!(y_2_75 >= 0.0);

            // Values should not exceed 1.0 (overshoot)
            assert!(y_2_25 <= 1.0);
            assert!(y_2_50 <= 1.0);
            assert!(y_2_75 <= 1.0);

            // Fourth segment (flat)
            let y_3_5 = interp.evaluate(3.5).expect("Test/example failed");
            assert_relative_eq!(y_3_5, 1.0, max_relative = 1e-8);
        }
    }

    #[test]
    fn test_special_cases() {
        // Test with just two points
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];

        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");

            // Should exactly match linear interpolation
            assert_relative_eq!(
                interp
                    .evaluate(0.0)
                    .expect("Interpolation evaluation failed"),
                0.0
            );
            assert_relative_eq!(
                interp
                    .evaluate(0.5)
                    .expect("Interpolation evaluation failed"),
                0.5
            );
            assert_relative_eq!(
                interp
                    .evaluate(1.0)
                    .expect("Interpolation evaluation failed"),
                1.0
            );
        }

        // Test with three points
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0, 0.0];

        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");

            // Should preserve monotonicity in each segment
            let y_0_25 = interp.evaluate(0.25).expect("Test/example failed");
            let y_0_50 = interp.evaluate(0.50).expect("Test/example failed");
            let y_0_75 = interp.evaluate(0.75).expect("Test/example failed");
            assert!(y_0_25 <= y_0_50 && y_0_50 <= y_0_75);

            let y_1_25 = interp.evaluate(1.25).expect("Test/example failed");
            let y_1_50 = interp.evaluate(1.50).expect("Test/example failed");
            let y_1_75 = interp.evaluate(1.75).expect("Test/example failed");
            assert!(y_1_25 >= y_1_50 && y_1_50 >= y_1_75);
        }
    }

    #[test]
    fn test_extrapolation() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        // Test with extrapolation enabled
        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp_extrap = MonotonicInterpolator::new(&x.view(), &y.view(), *method, true)
                .expect("Test/example failed");
            let _y_minus_1 = interp_extrap.evaluate(-1.0).expect("Test/example failed");
            let _y_plus_4 = interp_extrap.evaluate(4.0).expect("Test/example failed");

            // Test with extrapolation disabled
            let interp_no_extrap = MonotonicInterpolator::new(&x.view(), &y.view(), *method, false)
                .expect("Test/example failed");
            assert!(interp_no_extrap.evaluate(-1.0).is_err());
            assert!(interp_no_extrap.evaluate(4.0).is_err());
        }
    }

    #[test]
    fn test_convenience_functions() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let xnew = array![0.5, 1.5, 2.5];

        // Test each convenience function
        let y_hyman = hyman_interpolate(&x.view(), &y.view(), &xnew.view(), false)
            .expect("Test/example failed");
        let y_steffen = steffen_interpolate(&x.view(), &y.view(), &xnew.view(), false)
            .expect("Test/example failed");
        let y_akima = modified_akima_interpolate(&x.view(), &y.view(), &xnew.view(), false)
            .expect("Test/example failed");
        let y_generic = monotonic_interpolate(
            &x.view(),
            &y.view(),
            &xnew.view(),
            MonotonicMethod::Pchip,
            false,
        )
        .expect("Test/example failed");

        // Each method should return a result with the correct length
        assert_eq!(y_hyman.len(), 3);
        assert_eq!(y_steffen.len(), 3);
        assert_eq!(y_akima.len(), 3);
        assert_eq!(y_generic.len(), 3);

        // For monotonic data, all interpolated values should be monotonic
        for result in [&y_hyman, &y_steffen, &y_akima, &y_generic] {
            assert!(result[0] > 0.0 && result[0] < 1.0);
            assert!(result[1] > 1.0 && result[1] < 4.0);
            assert!(result[2] > 4.0 && result[2] < 9.0);
        }
    }

    #[test]
    fn test_error_conditions() {
        // Test with different length arrays
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0];

        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            assert!(MonotonicInterpolator::new(&x.view(), &y.view(), *method, false).is_err());
        }

        // Test with unsorted x
        let x_unsorted = array![0.0, 2.0, 1.0, 3.0];
        let y_valid = array![0.0, 1.0, 4.0, 9.0];

        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            assert!(MonotonicInterpolator::new(
                &x_unsorted.view(),
                &y_valid.view(),
                *method,
                false
            )
            .is_err());
        }

        // Test with too few points
        let x_short = array![0.0];
        let y_short = array![0.0];

        for method in &[
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            assert!(
                MonotonicInterpolator::new(&x_short.view(), &y_short.view(), *method, false)
                    .is_err()
            );
        }
    }

    /// No method may depend on the absolute size of the data: scaling y by a power of two
    /// (here 2^-600, where products of two slopes underflow to zero, and 2^600) and x by
    /// 2^-40 / 2^40 scales the result exactly.  The previous absolute thresholds
    /// (`F::epsilon()` in Steffen's end derivatives, `1e-10` in the ModifiedAkima weights)
    /// and the `slope * slope` sign tests broke this.
    #[test]
    fn test_power_of_two_scale_invariance() {
        let x = array![0.0, 0.5, 1.5, 2.0, 3.25, 4.0, 5.5];
        let y = array![0.0, 1.0, 1.0001, 3.0, 3.5, 3.5, 9.0];
        let grid = [0.1, 0.5, 0.9, 1.7, 2.6, 3.6, 4.4, 5.1, 5.5];
        for method in [
            MonotonicMethod::Pchip,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let base = MonotonicInterpolator::new(&x.view(), &y.view(), method, false)
                .expect("base interpolator");
            for (sx, sy) in [
                (1.0, 2.0_f64.powi(-600)),
                (1.0, 2.0_f64.powi(600)),
                (2.0_f64.powi(-40), 1.0),
                (2.0_f64.powi(40), 2.0_f64.powi(-600)),
            ] {
                let xs: Array1<f64> = x.iter().map(|v| v * sx).collect();
                let ys: Array1<f64> = y.iter().map(|v| v * sy).collect();
                let scaled = MonotonicInterpolator::new(&xs.view(), &ys.view(), method, false)
                    .expect("scaled interpolator");
                for g in grid {
                    let want = base.evaluate(g).expect("base value") * sy;
                    let got = scaled.evaluate(g * sx).expect("scaled value");
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{method:?} x={g} sx={sx:e} sy={sy:e}: {got:e} vs {want:e}"
                    );
                }
            }
        }
    }

    /// Steffen's end derivatives are the end slopes, however small the data are
    #[test]
    fn test_steffen_end_derivative_is_not_thresholded() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1e-18, 3e-18, 4e-18];
        let interp =
            MonotonicInterpolator::new(&x.view(), &y.view(), MonotonicMethod::Steffen, false)
                .expect("steffen");
        // slope of the first segment is 1e-18 (not forced to zero by an absolute epsilon),
        // so the interpolant is not flat at the left end
        let v = interp.evaluate(0.01).expect("value");
        assert!(v > 0.0 && v < 1e-18, "value {v:e}");
        assert!(v > 5e-21, "end derivative was thresholded away: {v:e}");
    }
}
