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
use crate::interp1d::pchip::{find_segment, pchip_slopes};
use crate::numerical_stability_modules::extended_exponent::{
    difference, in_range, knot_slopes, opposite_sign, reject_nan, signum, strictly_same_sign,
    with_slices, Form, HermitePieces, KnotSlopes, Point, Scalar, Segment, SlopeRule, Xf,
};
use crate::spline::algorithms::natural_spline_slopes;
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Enum for the different monotonic interpolation methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MonotonicMethod {
    /// PCHIP (Piecewise Cubic Hermite Interpolating Polynomial); the derivatives are
    /// computed by the same routine as [`crate::interp1d::pchip::PchipInterpolator`]
    /// (`scipy.interpolate.PchipInterpolator`).  Unlike that type, points outside the
    /// data range are always continued with the end cubic (SciPy's behaviour) when
    /// `extrapolate` is true.
    Pchip,

    /// Hyman filtering applied to a cubic spline: the knot derivatives of the natural cubic
    /// spline, limited where necessary.  With the secant slopes `m_{i-1}`, `m_i` left and
    /// right of an interior knot the derivative becomes `0` where they do not share a
    /// strict sign and is limited to `3 * min(|m_{i-1}|, |m_i|)` in magnitude otherwise; an
    /// end derivative becomes `0` if it opposes the end secant `m` and `3 m` if it exceeds
    /// `3 |m|` (Hyman 1983).
    Hyman,

    /// Steffen's method for monotonic interpolation (Steffen 1990): at an interior knot
    /// `(sign(m_{i-1}) + sign(m_i)) * min(|m_{i-1}|, |m_i|, |p_i| / 2)` with
    /// `p_i = (h_i m_{i-1} + h_{i-1} m_i) / (h_{i-1} + h_i)`; at the two ends the end
    /// secant slope.  Guarantees monotonicity and no overshooting by construction.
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
///
/// The knot derivatives are computed and kept in the scaled form of
/// `numerical_stability_modules::extended_exponent`: construction succeeds for all finite
/// data with strictly increasing `x` (also when a slope `dy / dx` is not representable),
/// values are returned whenever they are representable and are
/// [`InterpolateError::Overflow`] otherwise (possible only outside the data range), and
/// scaling the abscissae and ordinates by powers of two scales the values exactly.
#[derive(Debug, Clone)]
pub struct MonotonicInterpolator<F: Float> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Scaled end slopes `h_i d_i`, `h_i d_{i+1}` of every interval
    pieces: HermitePieces<F>,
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

        // Knot derivatives of the selected method in extended-exponent form (a single
        // implementation of every rule, see the rule types below), then the scaled pieces
        let pieces = with_slices(x, y, |xs, ys| {
            let slopes: KnotSlopes<F> = match method {
                // the routine that backs `PchipInterpolator`
                MonotonicMethod::Pchip => pchip_slopes(xs, ys)?,
                MonotonicMethod::Hyman => hyman_slopes(xs, ys)?,
                MonotonicMethod::Steffen => knot_slopes(xs, ys, &SteffenRule)?,
                MonotonicMethod::ModifiedAkima => knot_slopes(xs, ys, &ModifiedAkimaRule)?,
            };
            Ok::<_, InterpolateError>(HermitePieces::new(xs, ys, &slopes))
        })?;

        Ok(MonotonicInterpolator {
            x: x.to_owned(),
            y: y.to_owned(),
            pieces,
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
    /// extrapolation is disabled, and [`InterpolateError::InvalidInput`] if `xnew` is NaN.
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        // Check if we're extrapolating (a NaN fails both comparisons and is rejected)
        let inside = xnew >= self.x[0] && xnew <= self.x[self.x.len() - 1];
        let is_extrapolating = !inside;
        if is_extrapolating {
            reject_nan(xnew, "query point")?;
        }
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

        let segment = Segment {
            index: idx,
            xl: self.x[idx],
            xr: self.x[idx + 1],
            yl: self.y[idx],
            yr: self.y[idx + 1],
        };
        in_range(
            self.pieces.value(Form::Basis, &segment, Point::At(xnew)),
            "monotonic interpolation value",
        )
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
}

/// Knot derivatives of the Hyman-filtered natural cubic spline, see
/// [`MonotonicMethod::Hyman`] (Hyman, J. M. (1983), "Accurate monotonicity preserving cubic
/// interpolation").  A failure of the spline construction is reported, not replaced by
/// another method's derivatives.
fn hyman_slopes<F: Float + FromPrimitive + Debug + crate::traits::InterpolationFloat>(
    x: &[F],
    y: &[F],
) -> InterpolateResult<KnotSlopes<F>> {
    let n = x.len();
    // the knot derivatives of the natural spline and the secant slopes, whatever their size
    let mut derivatives = natural_spline_slopes(x, y)?.to_vec();
    let secants: Vec<Xf<F>> = (0..n - 1)
        .map(|i| difference(y[i], y[i + 1]) / difference(x[i], x[i + 1]))
        .collect();
    let three = Xf::<F>::int(3);
    for i in 0..n {
        if i > 0 && i < n - 1 {
            let (left, right) = (secants[i - 1], secants[i]);
            if !strictly_same_sign(left, right) {
                // not monotonic across the knot
                derivatives[i] = Xf::zero();
            } else {
                let cap = three * left.magnitude().min_of(right.magnitude());
                if derivatives[i].magnitude() > cap {
                    derivatives[i] = cap * signum(derivatives[i]);
                }
            }
        } else {
            let slope = if i == 0 { secants[0] } else { secants[n - 2] };
            if opposite_sign(slope, derivatives[i]) {
                derivatives[i] = Xf::zero();
            } else if derivatives[i].magnitude() > three * slope.magnitude() {
                derivatives[i] = three * slope;
            }
        }
    }
    Ok(KnotSlopes::from_vec(derivatives))
}

/// Steffen's derivative rule, see [`MonotonicMethod::Steffen`] (Steffen, M. (1990), "A simple
/// method for monotonic interpolation in one dimension").
struct SteffenRule;

impl<F: Float> SlopeRule<F> for SteffenRule {
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        _extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let two = S::int(2);
        let slopes: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let mut derivatives = vec![zero; n];
        // the end secants at the two ends (also the two-point case: the chord)
        derivatives[0] = slopes[0];
        derivatives[n - 1] = slopes[n - 2];
        for i in 1..n - 1 {
            let (p1, p2) = (slopes[i - 1], slopes[i]);
            let (h1, h2) = (h[i - 1], h[i]);
            if strictly_same_sign(p1, p2) {
                // weighted average of the secant slopes, bounded to prevent overshooting
                let a = (h2 * p1 + h1 * p2) / (h1 + h2);
                let min_slope = p1.magnitude().min_of(p2.magnitude());
                derivatives[i] = a.magnitude().min_of(min_slope * two) * signum(a);
            }
        }
        Ok(derivatives)
    }
}

/// The derivative rule of [`MonotonicMethod::ModifiedAkima`].
struct ModifiedAkimaRule;

impl ModifiedAkimaRule {
    /// End derivative: the harmonic mean `2 s1 s2 / (s1 + s2)` of the end slope `s1` and its
    /// neighbour `s2` (arranged so that no product of two slopes is formed), limited to
    /// `3 |s1|`; zero when the two slopes do not share a strict sign.
    fn end<S: Scalar>(s1: S, s2: S) -> S {
        if !strictly_same_sign(s1, s2) {
            return S::int(0);
        }
        let d = S::int(2) * (s1 / (s1 + s2)) * s2;
        let max_slope = S::int(3) * s1.magnitude();
        if d.magnitude() > max_slope {
            max_slope * signum(d)
        } else {
            d
        }
    }
}

impl<F: Float> SlopeRule<F> for ModifiedAkimaRule {
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        _extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let two = S::int(2);
        let three = S::int(3);
        let slopes: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let mut derivatives = vec![zero; n];

        // Handle special cases with few points
        if n == 2 {
            derivatives[0] = slopes[0];
            derivatives[1] = slopes[0];
            return Ok(derivatives);
        }
        if n == 3 {
            derivatives[0] = slopes[0];
            derivatives[2] = slopes[1];
            if strictly_same_sign(slopes[0], slopes[1]) {
                derivatives[1] = (slopes[0] + slopes[1]) / two;
            }
            return Ok(derivatives);
        }

        for i in 1..n - 1 {
            let s1 = if i > 1 {
                slopes[i - 2]
            } else {
                two * slopes[0] - slopes[1]
            };
            let s2 = slopes[i - 1];
            let s3 = slopes[i];
            let s4 = if i < n - 2 {
                slopes[i + 1]
            } else {
                two * slopes[n - 2] - slopes[n - 3]
            };

            // Akima-like weights
            let w1 = (s3 - s2).magnitude();
            let w2 = (s1 - s4).magnitude();
            let weighted = if (w1 + w2).vanishes() {
                // Both weights are exactly zero (equal slopes): the arithmetic mean.  No
                // absolute threshold: any non-zero pair gives a well-defined convex
                // combination at every scale.
                (s2 + s3) / two
            } else {
                // (w1 s3 + w2 s2) / (w1 + w2), written so that no product of two slopes is
                // formed
                s2 + (w1 / (w1 + w2)) * (s3 - s2)
            };

            // Monotonicity filter
            if strictly_same_sign(s2, s3) {
                let max_slope = three * s2.magnitude().min_of(s3.magnitude());
                derivatives[i] = if weighted.magnitude() > max_slope {
                    max_slope * signum(weighted)
                } else {
                    weighted
                };
            }
        }

        derivatives[0] = Self::end(slopes[0], slopes[1]);
        derivatives[n - 1] = Self::end(slopes[n - 2], slopes[n - 3]);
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

    /// The derivative rules give the same knot derivatives, bit for bit, on plain numbers
    /// and in extended-exponent arithmetic.
    #[test]
    fn rules_are_the_same_in_plain_and_extended_arithmetic() {
        use crate::numerical_stability_modules::extended_exponent::assert_paths_agree;
        assert_paths_agree(&SteffenRule, 2, false);
        assert_paths_agree(&ModifiedAkimaRule, 2, false);
    }

    /// Two points whose slope (1e-400) is below the range: every method gives the chord.
    #[test]
    fn two_points_with_a_slope_below_the_range_give_the_chord() {
        let x = array![0.0, 1e200];
        let y = array![0.0, 1e-200];
        for method in [
            MonotonicMethod::Pchip,
            MonotonicMethod::Hyman,
            MonotonicMethod::Steffen,
            MonotonicMethod::ModifiedAkima,
        ] {
            let interp = MonotonicInterpolator::new(&x.view(), &y.view(), method, true)
                .expect("construction");
            let v = interp.evaluate(2.5e199).expect("value");
            assert!(
                (v - 2.5e-201).abs() <= 1e-15 * 2.5e-201,
                "{method:?}: {v:e}"
            );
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
