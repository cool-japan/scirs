//! PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolation
//!
//! This module provides an implementation of the PCHIP algorithm, which produces
//! shape-preserving interpolants that maintain monotonicity in the data.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{
    in_range, knot_slopes, reject_nan, same_sign, tangent_value, with_slices, Form, HermitePieces,
    KnotSlopes, Point, Scalar, Segment, SlopeRule, Xf,
};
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
/// The knot derivatives are never stored as plain numbers: a slope `dy / dx` can lie
/// outside the floating-point range although every value of the interpolant is an ordinary
/// number (`x = [0, 1e200]`, `y = [0, 1e-200]`).  They are computed and kept in the scaled
/// form described in `numerical_stability_modules::extended_exponent`; consequently
///
/// * construction succeeds for all finite data with strictly increasing `x`,
/// * [`evaluate`](Self::evaluate) returns the value of the interpolant whenever it is
///   representable and [`InterpolateError::Overflow`] when it is not (possible only outside
///   the data range: inside it the interpolant stays between the neighbouring ordinates),
/// * multiplying all abscissae and all ordinates by powers of two multiplies the results by
///   the same power of two exactly, as long as inputs and results are normal numbers.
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
    /// Scaled end slopes `h_i d_i`, `h_i d_{i+1}` of every interval
    pieces: HermitePieces<F>,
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
    /// - `x` or `y` contains a non-finite value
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

        // Knot derivatives in extended-exponent form and the scaled pieces built from them
        let pieces = with_slices(x, y, |xs, ys| {
            pchip_slopes(xs, ys).map(|slopes| HermitePieces::new(xs, ys, &slopes))
        })?;

        Ok(PchipInterpolator {
            x: x.to_owned(),
            y: y.to_owned(),
            pieces,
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
    /// extrapolation is disabled, [`InterpolateError::InvalidInput`] if `xnew` is NaN, and
    /// [`InterpolateError::Overflow`] if the (extrapolated) value exceeds the floating-point
    /// range.
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        let n = self.x.len();

        // Check if we're extrapolating (a NaN fails both comparisons and is rejected)
        let inside = xnew >= self.x[0] && xnew <= self.x[n - 1];
        let is_extrapolating = !inside;
        if is_extrapolating {
            reject_nan(xnew, "query point")?;
        }
        if is_extrapolating && !self.extrapolate {
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }

        // Handle linear extrapolation mode: the tangent at the end knot
        if is_extrapolating && self.extrapolate_mode == PchipExtrapolateMode::Linear {
            let right = xnew > self.x[n - 1];
            let end = if right { n - 1 } else { 0 };
            return in_range(
                tangent_value(self.y[end], self.pieces.end_slope(right), self.x[end], xnew),
                "PCHIP extrapolated value",
            );
        }

        // Special case: xnew is exactly the last point (non-extrapolating)
        if !is_extrapolating && xnew == self.x[n - 1] {
            return Ok(self.y[n - 1]);
        }

        // Find the segment index (binary search; the end segments serve extrapolation)
        let idx = find_segment(&self.x, xnew);

        // For polynomial extrapolation the Hermite parameter lies outside [0, 1]
        in_range(
            self.pieces
                .value(Form::Basis, &self.segment(idx), Point::At(xnew)),
            "PCHIP value",
        )
    }

    /// Knots and ordinates of interval `idx`.
    #[inline]
    fn segment(&self, idx: usize) -> Segment<F> {
        Segment {
            index: idx,
            xl: self.x[idx],
            xr: self.x[idx + 1],
            yl: self.y[idx],
            yr: self.y[idx + 1],
        }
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

    /// The pieces in the scaled power form: the breakpoints and, per interval, the exact
    /// coefficients `[y_i, a, q2, q3]` of `p_i = y_i + u (a + u (q2 + u q3))`,
    /// `u = (x - x_i) / h_i` (all in the units of `y`; no power of `h_i` is formed).
    ///
    /// Used by `symbolic_derivative::Differentiable`.
    pub(crate) fn scaled_power_coefficients(&self) -> (Array1<F>, Vec<[Xf<F>; 4]>) {
        let rows = (0..self.pieces.len())
            .map(|i| self.pieces.power_coefficients(&self.segment(i)))
            .collect();
        (self.x.clone(), rows)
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

/// One-sided three-point end-point derivative with shape preservation
/// (`scipy.interpolate.PchipInterpolator._edge_case`, after Moler's `pchiptx.m`).
fn pchip_edge_derivative<S: Scalar>(h0: S, h1: S, m0: S, m1: S) -> S {
    let two = S::int(2);
    let three = S::int(3);
    let d = ((two * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if !same_sign(d, m0) {
        S::int(0)
    } else if !same_sign(m0, m1) && d.magnitude() > three * m0.magnitude() {
        three * m0
    } else {
        d
    }
}

/// The PCHIP derivative rule (Fritsch-Butland / Moler), identical to
/// `scipy.interpolate.PchipInterpolator._find_derivatives`.
///
/// With `m_k` the secant slopes and `h_k` the knot spacings, an interior derivative is
/// zero where `m_{k-1}` and `m_k` have different signs or one of them is exactly zero,
/// and otherwise the weighted harmonic mean
/// `1 / d_k = (w1 / m_{k-1} + w2 / m_k) / (w1 + w2)`, `w1 = 2 h_k + h_{k-1}`,
/// `w2 = h_k + 2 h_{k-1}`.  There is no absolute threshold anywhere, and the rule is run in
/// arithmetic that cannot over- or underflow (see [`knot_slopes`]): a secant outside the
/// floating-point range is an ordinary number to it, not an infinity or a zero.  With two
/// points both derivatives equal the secant slope.
pub(crate) struct PchipRule;

impl<F: Float> SlopeRule<F> for PchipRule {
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        _extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let m: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let mut d = vec![S::int(0); n];
        if n == 2 {
            d[0] = m[0];
            d[1] = m[0];
            return Ok(d);
        }
        let two = S::int(2);
        for k in 1..n - 1 {
            let (m_prev, m_next) = (m[k - 1], m[k]);
            let zero_derivative =
                !same_sign(m_prev, m_next) || m_prev.vanishes() || m_next.vanishes();
            if !zero_derivative {
                let w1 = two * h[k] + h[k - 1];
                let w2 = h[k] + two * h[k - 1];
                let whmean = (w1 / m_prev + w2 / m_next) / (w1 + w2);
                d[k] = S::int(1) / whmean;
            }
        }
        d[0] = pchip_edge_derivative(h[0], h[1], m[0], m[1]);
        d[n - 1] = pchip_edge_derivative(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
        Ok(d)
    }
}

/// PCHIP knot derivatives of `(x, y)` (`x` strictly increasing, at least two points, all
/// finite) in a form that holds them whatever their size.
pub(crate) fn pchip_slopes<F: Float>(x: &[F], y: &[F]) -> InterpolateResult<KnotSlopes<F>> {
    knot_slopes(x, y, &PchipRule)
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
        let last_derivative = interp.pieces.end_slope(true).to_f();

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

    /// The derivative rule gives the same knot derivatives, bit for bit, on plain numbers
    /// and in extended-exponent arithmetic.
    #[test]
    fn pchip_rule_is_the_same_in_plain_and_extended_arithmetic() {
        crate::numerical_stability_modules::extended_exponent::assert_paths_agree(
            &PchipRule, 2, false,
        );
    }

    /// `f32`: gaps of 1e-30 and data of 1e30 (slopes 1e60, far above `f32::MAX`) give the
    /// same curve as the data scaled to an ordinary range.
    #[test]
    fn pchip_f32_with_slopes_beyond_the_range() {
        let x = array![0.0f32, 1.0, 2.5, 3.0, 4.5];
        let y = array![0.0f32, 1.0, 1.5, 4.0, 3.0];
        let base = PchipInterpolator::new(&x.view(), &y.view(), false).expect("base");
        // exact scalings: 2^-100 in x, 2^100 in y
        let (sx, sy) = (2f32.powi(-100), 2f32.powi(100));
        let xs = x.mapv(|v| v * sx);
        let ys = y.mapv(|v| v * sy);
        let scaled = PchipInterpolator::new(&xs.view(), &ys.view(), false).expect("scaled");
        for q in [0.0f32, 0.25, 1.0, 1.75, 2.75, 3.5, 4.5] {
            let want = base.evaluate(q).expect("base value") * sy;
            let got = scaled.evaluate(q * sx).expect("scaled value");
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "q = {q}: {got:e} vs {want:e}"
            );
        }
    }

    /// Two points whose slope (1e-400) is below the range: the chord, not a flat-ended cubic.
    #[test]
    fn pchip_two_points_with_a_slope_below_the_range() {
        let x = array![0.0f64, 1e200];
        let y = array![0.0f64, 1e-200];
        let p = PchipInterpolator::new(&x.view(), &y.view(), true).expect("construction");
        let v = p.evaluate(2.5e199).expect("value");
        assert!((v - 2.5e-201).abs() <= 1e-15 * 2.5e-201, "{v:e}");
        // linear continuation: the tangent of the chord
        let w = p.evaluate(2e200).expect("extrapolated value");
        assert!((w - 2e-200).abs() <= 1e-15 * 2e-200, "{w:e}");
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
