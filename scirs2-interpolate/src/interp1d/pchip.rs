//! PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolation
//!
//! This module provides an implementation of the PCHIP algorithm, which produces
//! shape-preserving interpolants that maintain monotonicity in the data.

use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Strategy for PCHIP extrapolation outside the data range.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PchipExtrapolateMode {
    /// Linear extension using the endpoint derivative (bounded growth, stable
    /// for far extrapolation). This is the default.
    #[default]
    Linear,
    /// Hermite polynomial continuation of the boundary segment. Matches
    /// `scipy.interpolate.PchipInterpolator(extrapolate=True)` but can grow
    /// cubically for points far from the data range.
    Polynomial,
}

/// PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolator
///
/// This interpolator preserves monotonicity in the interpolation data and does
/// not overshoot if the data is not smooth. The first derivatives are guaranteed
/// to be continuous, but the second derivatives may jump at the knot points.
///
/// The algorithm determines the derivatives at points x_k by using the PCHIP algorithm
/// from Fritsch and Butland (1984), exactly as `scipy.interpolate.PchipInterpolator` does:
/// an interior derivative is zero where the two adjacent secant slopes have opposite signs
/// or one of them is exactly zero, and the weighted harmonic mean of the two slopes
/// otherwise; the end derivatives use the shape-preserving three-point formula of Moler.
/// No absolute thresholds are involved, so data of any magnitude is treated alike.
///
/// Outside the data range (with `extrapolate = true`) the default is a *linear*
/// continuation, unlike SciPy; see [`PchipExtrapolateMode`].
///
/// # References
///
/// 1. F. N. Fritsch and J. Butland, "A method for constructing local monotone
///    piecewise cubic interpolants", SIAM J. Sci. Comput., 5(2), 300-304 (1984).
/// 2. C. Moler, "Numerical Computing with Matlab", 2004.
#[derive(Debug, Clone)]
pub struct PchipInterpolator<F: Float> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Derivatives at points
    derivatives: Array1<F>,
    /// Extrapolation mode
    extrapolate: bool,
    /// Extrapolation strategy (linear vs polynomial continuation)
    extrapolate_mode: PchipExtrapolateMode,
}

impl<F: Float + FromPrimitive + Debug> PchipInterpolator<F> {
    /// Create a new PCHIP interpolator
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be sorted in ascending order)
    /// * `y` - The y coordinates (must have the same length as x)
    /// * `extrapolate` - If `false`, evaluating outside `[x[0], x[n-1]]` returns an
    ///   [`InterpolateError::OutOfBounds`] error.  If `true`, points outside the range are
    ///   extrapolated **linearly** with the end-point derivative
    ///   ([`PchipExtrapolateMode::Linear`], the default of this constructor), which stays
    ///   bounded far from the data.  This differs from
    ///   `scipy.interpolate.PchipInterpolator(extrapolate=True)`, which continues the end
    ///   cubic; call [`with_extrapolate_mode`](Self::with_extrapolate_mode) with
    ///   [`PchipExtrapolateMode::Polynomial`] for SciPy's behaviour.  (The two agree at the
    ///   end point itself and in value and slope there, but not further out.)
    ///
    /// # Returns
    ///
    /// A new `PchipInterpolator` object
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `x` and `y` have different lengths
    /// - `x` is not sorted in ascending order
    /// - There are fewer than 2 points
    /// - `y` contains complex values (not supported)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::interp1d::pchip::PchipInterpolator;
    ///
    /// let x = array![0.0f64, 1.0, 2.0, 3.0];
    /// let y = array![0.0f64, 1.0, 4.0, 9.0];
    ///
    /// // Create a PCHIP interpolator
    /// let interp = PchipInterpolator::new(&x.view(), &y.view(), true).expect("Operation failed");
    ///
    /// // Interpolate at x = 1.5
    /// let y_interp = interp.evaluate(1.5);
    /// ```
    pub fn new(x: &ArrayView1<F>, y: &ArrayView1<F>, extrapolate: bool) -> InterpolateResult<Self> {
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
                "PCHIP interpolation",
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

        // Compute derivatives at points
        let derivatives = pchip_derivatives(&x_arr, &y_arr);

        Ok(PchipInterpolator {
            x: x_arr,
            y: y_arr,
            derivatives,
            extrapolate,
            extrapolate_mode: PchipExtrapolateMode::Linear,
        })
    }

    /// Set the extrapolation mode (builder pattern).
    ///
    /// # Arguments
    ///
    /// * `mode` - The extrapolation strategy to use
    pub fn with_extrapolate_mode(mut self, mode: PchipExtrapolateMode) -> Self {
        self.extrapolate_mode = mode;
        self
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
        let n = self.x.len();

        // Check if we're extrapolating
        let is_extrapolating = xnew < self.x[0] || xnew > self.x[n - 1];
        if is_extrapolating && !self.extrapolate {
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }

        // Handle linear extrapolation mode
        if is_extrapolating && self.extrapolate_mode == PchipExtrapolateMode::Linear {
            if xnew < self.x[0] {
                let dx = xnew - self.x[0];
                return Ok(self.y[0] + self.derivatives[0] * dx);
            } else {
                let dx = xnew - self.x[n - 1];
                return Ok(self.y[n - 1] + self.derivatives[n - 1] * dx);
            }
        }

        // Special case: xnew is exactly the last point (non-extrapolating)
        if !is_extrapolating && xnew == self.x[n - 1] {
            return Ok(self.y[n - 1]);
        }

        // Find the segment index (binary search; the end segments serve extrapolation)
        let idx = find_segment(&self.x, xnew);

        // For polynomial extrapolation the Hermite parameter lies outside [0, 1]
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

    /// Convert the Hermite representation to power-basis piecewise-cubic coefficients.
    ///
    /// Returns `(breakpoints, coeffs)` where `coeffs` has shape `(n_seg, 4)` and
    /// row `i` holds `[a, b, c, d]` such that
    ///
    /// ```text
    /// p_i(x) = a + b*(x - x_i) + c*(x - x_i)^2 + d*(x - x_i)^3
    /// ```
    ///
    /// Used by `symbolic_derivative::Differentiable`.
    pub(crate) fn to_power_basis_coeffs(
        &self,
    ) -> crate::error::InterpolateResult<(Array1<F>, scirs2_core::ndarray::Array2<F>)> {
        let n = self.x.len();
        if n < 2 {
            return Err(crate::error::InterpolateError::invalid_input(
                "PCHIP requires at least 2 knots for power-basis conversion".to_string(),
            ));
        }
        let n_seg = n - 1;
        let mut coeffs = scirs2_core::ndarray::Array2::<F>::zeros((n_seg, 4));
        let two = F::one() + F::one();
        for i in 0..n_seg {
            let h = self.x[i + 1] - self.x[i];
            let slope = (self.y[i + 1] - self.y[i]) / h;
            let m0 = self.derivatives[i];
            let m1 = self.derivatives[i + 1];
            // Same arrangement as SciPy's CubicHermiteSpline: exact (c = d = 0) for
            // data on a straight line, and no cancellation between 3*slope and 2*m0 + m1.
            let t = (m0 + m1 - two * slope) / h;
            // Power-basis: a + b*s + c*s^2 + d*s^3, s = x - x_i
            coeffs[[i, 0]] = self.y[i];
            coeffs[[i, 1]] = m0;
            coeffs[[i, 2]] = (slope - m0) / h - t;
            coeffs[[i, 3]] = t / h;
        }
        Ok((self.x.clone(), coeffs))
    }
}

/// Index `i` of the segment `[x[i], x[i + 1])` that contains `xnew`, found by binary
/// search.  A point equal to a knot belongs to the segment on its right; points left of
/// the first knot map to segment 0 and points at or right of the last knot to the last
/// segment `n - 2`, which is what polynomial extrapolation needs.  `x` must be strictly
/// increasing with at least two entries.
pub(crate) fn find_segment<F: Float>(x: &Array1<F>, xnew: F) -> usize {
    let n = x.len();
    let (mut lo, mut hi) = (0usize, n);
    // invariant: x[..lo] <= xnew < x[hi..]
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if x[mid] <= xnew {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1).min(n.saturating_sub(2))
}

/// Evaluate the cubic Hermite polynomial through `(x1, y1, d1)` and `(x2, y2, d2)` at `xnew`.
///
/// Every term is homogeneous in the scales of x and y (`t` depends on x ratios only and
/// `h * d` scales like y), so scaling x and y by powers of two scales the result exactly.
pub(crate) fn hermite_eval<F: Float>(x1: F, x2: F, y1: F, y2: F, d1: F, d2: F, xnew: F) -> F {
    let two = F::one() + F::one();
    let three = two + F::one();
    let h = x2 - x1;
    let t = (xnew - x1) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = two * t3 - three * t2 + F::one();
    let h10 = t3 - two * t2 + t;
    let h01 = three * t2 - two * t3;
    let h11 = t3 - t2;
    h00 * y1 + h10 * h * d1 + h01 * y2 + h11 * h * d2
}

/// `true` when `a` and `b` have the same sign in the sense of `numpy.sign` equality:
/// both positive, both negative or both exactly zero.  NaN is never equal to anything.
fn same_sign<F: Float>(a: F, b: F) -> bool {
    (a > F::zero() && b > F::zero())
        || (a < F::zero() && b < F::zero())
        || (a == F::zero() && b == F::zero())
}

/// One-sided three-point end-point derivative with shape preservation
/// (`scipy.interpolate.PchipInterpolator._edge_case`, after Moler's `pchiptx.m`).
fn pchip_edge_derivative<F: Float>(h0: F, h1: F, m0: F, m1: F) -> F {
    let two = F::one() + F::one();
    let three = two + F::one();
    let d = ((two * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if !same_sign(d, m0) {
        F::zero()
    } else if !same_sign(m0, m1) && d.abs() > three * m0.abs() {
        three * m0
    } else {
        d
    }
}

/// PCHIP knot derivatives (Fritsch-Butland / Moler), identical to
/// `scipy.interpolate.PchipInterpolator._find_derivatives`.
///
/// With `m_k` the secant slopes and `h_k` the knot spacings, an interior derivative is
/// zero where `m_{k-1}` and `m_k` have different signs or one of them is exactly zero,
/// and otherwise the weighted harmonic mean
/// `1 / d_k = (w1 / m_{k-1} + w2 / m_k) / (w1 + w2)`, `w1 = 2 h_k + h_{k-1}`,
/// `w2 = h_k + 2 h_{k-1}`.  There is no absolute threshold anywhere: the result scales
/// exactly with the data (x and y scaled by powers of two scale the derivatives
/// accordingly).  With two points both derivatives equal the secant slope.
///
/// `x` must be strictly increasing and have the same length (>= 2) as `y`.
pub(crate) fn pchip_derivatives<F: Float>(x: &Array1<F>, y: &Array1<F>) -> Array1<F> {
    let n = x.len();
    let mut d = Array1::zeros(n);
    if n < 2 {
        return d;
    }
    let h: Vec<F> = (0..n - 1).map(|k| x[k + 1] - x[k]).collect();
    let m: Vec<F> = (0..n - 1).map(|k| (y[k + 1] - y[k]) / h[k]).collect();
    if n == 2 {
        d[0] = m[0];
        d[1] = m[0];
        return d;
    }
    let two = F::one() + F::one();
    for k in 1..n - 1 {
        let (m_prev, m_next) = (m[k - 1], m[k]);
        let zero_derivative =
            !same_sign(m_prev, m_next) || m_prev == F::zero() || m_next == F::zero();
        if !zero_derivative {
            let w1 = two * h[k] + h[k - 1];
            let w2 = h[k] + two * h[k - 1];
            let whmean = (w1 / m_prev + w2 / m_next) / (w1 + w2);
            d[k] = F::one() / whmean;
        }
    }
    d[0] = pchip_edge_derivative(h[0], h[1], m[0], m[1]);
    d[n - 1] = pchip_edge_derivative(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
    d
}

/// PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolation convenience function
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
/// use scirs2_interpolate::pchip_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let xnew = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = pchip_interpolate(&x.view(), &y.view(), &xnew.view(), true).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn pchip_interpolate<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
    extrapolate: bool,
) -> InterpolateResult<Array1<F>> {
    let interp = PchipInterpolator::new(x, y, extrapolate)?;
    interp.evaluate_array(xnew)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_pchip_interpolation_basic() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = PchipInterpolator::new(&x.view(), &y.view(), false).expect("Operation failed");

        // Test points exactly at data points
        assert_relative_eq!(interp.evaluate(0.0).expect("Operation failed"), 0.0);
        assert_relative_eq!(interp.evaluate(1.0).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(2.0).expect("Operation failed"), 4.0);
        assert_relative_eq!(interp.evaluate(3.0).expect("Operation failed"), 9.0);

        // Test points between data points - PCHIP should preserve shape
        let y_interp_0_5 = interp.evaluate(0.5).expect("Operation failed");
        let y_interp_1_5 = interp.evaluate(1.5).expect("Operation failed");
        let y_interp_2_5 = interp.evaluate(2.5).expect("Operation failed");

        // For this monotonically increasing data, PCHIP should preserve monotonicity
        assert!(y_interp_0_5 > 0.0 && y_interp_0_5 < 1.0);
        assert!(y_interp_1_5 > 1.0 && y_interp_1_5 < 4.0);
        assert!(y_interp_2_5 > 4.0 && y_interp_2_5 < 9.0);
    }

    #[test]
    fn test_pchip_monotonicity_preservation() {
        // Test with data that has monotonic segments
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 0.5, 0.0, 0.5, 2.0];

        let interp = PchipInterpolator::new(&x.view(), &y.view(), false).expect("Operation failed");

        // Check monotonicity preservation in the first segment (increasing)
        let y_0_25 = interp.evaluate(0.25).expect("Operation failed");
        let y_0_50 = interp.evaluate(0.50).expect("Operation failed");
        let y_0_75 = interp.evaluate(0.75).expect("Operation failed");
        assert!(y_0_25 <= y_0_50 && y_0_50 <= y_0_75);

        // Check monotonicity preservation in the second segment (decreasing)
        let y_1_25 = interp.evaluate(1.25).expect("Operation failed");
        let y_1_50 = interp.evaluate(1.50).expect("Operation failed");
        let y_1_75 = interp.evaluate(1.75).expect("Operation failed");
        assert!(y_1_25 >= y_1_50 && y_1_50 >= y_1_75);

        // Check monotonicity preservation in the last segment (increasing)
        let y_4_25 = interp.evaluate(4.25).expect("Operation failed");
        let y_4_50 = interp.evaluate(4.50).expect("Operation failed");
        let y_4_75 = interp.evaluate(4.75).expect("Operation failed");
        assert!(y_4_25 <= y_4_50 && y_4_50 <= y_4_75);
    }

    #[test]
    fn test_pchip_extrapolation() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        // Test with extrapolation enabled
        let interp_extrap =
            PchipInterpolator::new(&x.view(), &y.view(), true).expect("Operation failed");
        let y_minus_1 = interp_extrap.evaluate(-1.0).expect("Operation failed");
        let y_plus_4 = interp_extrap.evaluate(4.0).expect("Operation failed");

        // For this data, PCHIP computes derivatives that preserve shape
        // The extrapolation uses linear extension based on endpoint derivatives
        // Verify that extrapolation above the range increases beyond the last point
        assert!(
            y_plus_4 > 9.0,
            "Extrapolation above should be greater than last point"
        );

        // Verify that extrapolation is finite (not NaN or infinite)
        assert!(
            y_minus_1.is_finite(),
            "Extrapolation should produce finite values"
        );
        assert!(
            y_plus_4.is_finite(),
            "Extrapolation should produce finite values"
        );

        // Test with extrapolation disabled
        let interp_no_extrap =
            PchipInterpolator::new(&x.view(), &y.view(), false).expect("Operation failed");
        assert!(interp_no_extrap.evaluate(-1.0).is_err());
        assert!(interp_no_extrap.evaluate(4.0).is_err());
    }

    #[test]
    fn test_pchip_extrapolation_far_beyond_range() {
        // Regression test for issue #96
        // PCHIP extrapolation should use linear extension, not cubic polynomial
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = PchipInterpolator::new(&x.view(), &y.view(), true).expect("Operation failed");

        // Test far extrapolation (the bug case)
        let y_50 = interp.evaluate(50.0).expect("Operation failed");

        // THE KEY FIX: Before the fix, this returned -24008 (wrong!)
        // After the fix with linear extrapolation, it should:
        // 1. Be positive (not -24008 as in the bug)
        // 2. Be greater than the last data point (9.0)
        // 3. Be reasonable (linear extension, not explosive)
        assert!(
            y_50 > 9.0,
            "Extrapolation at x=50 should be > 9.0, got {}",
            y_50
        );
        assert!(
            y_50 < 1000.0,
            "Extrapolation should be reasonable (linear), got {}",
            y_50
        );
        assert!(
            y_50.is_finite(),
            "Extrapolation should produce finite values"
        );

        // Test far extrapolation in the negative direction
        // Should be finite and reasonable (not explosive)
        let y_minus_50 = interp.evaluate(-50.0).expect("Operation failed");
        assert!(
            y_minus_50.is_finite(),
            "Extrapolation should produce finite values"
        );
        assert!(
            y_minus_50.abs() < 1000.0,
            "Extrapolation should be reasonable (linear), got {}",
            y_minus_50
        );
    }

    #[test]
    fn test_pchip_extrapolation_linear_behavior() {
        // Verify that extrapolation uses linear extension (not cubic)
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = PchipInterpolator::new(&x.view(), &y.view(), true).expect("Operation failed");

        // Get extrapolated values at two points beyond the range
        let y_4 = interp.evaluate(4.0).expect("Operation failed");
        let y_5 = interp.evaluate(5.0).expect("Operation failed");

        // If using linear extrapolation, the slope should be constant
        // slope = (y_5 - y_4) / (5.0 - 4.0) = y_5 - y_4
        let extrap_slope = y_5 - y_4;

        // The slope should be equal to the derivative at the last point
        let last_derivative = interp.derivatives[interp.derivatives.len() - 1];

        // Allow small numerical differences
        assert_relative_eq!(extrap_slope, last_derivative, epsilon = 1e-10);
    }

    #[test]
    fn test_pchip_interpolate_function() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let xnew = array![0.5, 1.5, 2.5];

        let y_interp =
            pchip_interpolate(&x.view(), &y.view(), &xnew.view(), false).expect("Operation failed");

        // Test that the function returns the expected number of points
        assert_eq!(y_interp.len(), 3);

        // For this monotonically increasing data, all interpolated values should be monotonically increasing
        assert!(y_interp[0] > 0.0 && y_interp[0] < 1.0);
        assert!(y_interp[1] > 1.0 && y_interp[1] < 4.0);
        assert!(y_interp[2] > 4.0 && y_interp[2] < 9.0);
    }

    #[test]
    fn test_pchip_error_conditions() {
        // Test with different length arrays
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0];
        assert!(PchipInterpolator::new(&x.view(), &y.view(), false).is_err());

        // Test with unsorted x
        let x_unsorted = array![0.0, 2.0, 1.0, 3.0];
        let y_valid = array![0.0, 1.0, 4.0, 9.0];
        assert!(PchipInterpolator::new(&x_unsorted.view(), &y_valid.view(), false).is_err());

        // Test with too few points
        let x_short = array![0.0];
        let y_short = array![0.0];
        assert!(PchipInterpolator::new(&x_short.view(), &y_short.view(), false).is_err());
    }
}
