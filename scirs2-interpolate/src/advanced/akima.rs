//! Akima spline interpolation
//!
//! This module provides Akima and modified Akima ("makima") spline interpolation,
//! matching `scipy.interpolate.Akima1DInterpolator` (`method='akima'` and
//! `method='makima'`), including its handling of two, three and four points and of the
//! degenerate case in which the weights of the slope formula (nearly) vanish.

use crate::error::{InterpolateError, InterpolateResult};
use crate::interp1d::pchip::find_segment;
use crate::numerical_stability_modules::extended_exponent::{
    in_range, knot_slopes, reject_nan, with_slices, Form, HermitePieces, Point, Scalar, Segment,
    SlopeRule, Xf,
};
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Weighting used to choose the derivative at each knot of an [`AkimaSpline`].
///
/// With `delta_i` the secant slope of the interval `[x_i, x_{i+1}]` (extended by
/// `delta_{-1} = 2 delta_0 - delta_1`, `delta_{-2} = 2 delta_{-1} - delta_0` on the left and
/// symmetrically on the right), the derivative at `x_i` is
/// `(w1 * delta_{i-1} + w2 * delta_i) / (w1 + w2)` with
///
/// * `Akima` (Akima 1970): `w1 = |delta_{i+1} - delta_i|`, `w2 = |delta_{i-1} - delta_{i-2}|`;
/// * `Makima` (Moler / Ionita 2019): `w1 = |delta_{i+1} - delta_i| + |delta_{i+1} + delta_i| / 2`,
///   `w2 = |delta_{i-1} - delta_{i-2}| + |delta_{i-1} + delta_{i-2}| / 2`, which avoids the
///   overshoot of plain Akima where the data is flat on one side.
///
/// Both follow `scipy.interpolate.Akima1DInterpolator` exactly, including its fallback
/// where `w1 + w2` is at most `1e-9` times the largest `w1 + w2` over all knots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AkimaMethod {
    /// Akima's original weights (`method="akima"` in SciPy).  The default.
    #[default]
    Akima,
    /// Modified Akima weights (`method="makima"` in SciPy).
    Makima,
}

/// Akima spline interpolation object
///
/// Represents a piecewise cubic polynomial that passes through all given points
/// with continuous first derivatives, but adapts better to local changes.
/// Like `scipy.interpolate.Akima1DInterpolator` it accepts two points (a straight
/// line) and three or more points.  Evaluation is restricted to the data range.
///
/// The knot derivatives are computed and kept in the scaled form of
/// `numerical_stability_modules::extended_exponent` (a slope `dy / dx` can lie outside the
/// floating-point range although the spline does not): construction succeeds for all finite
/// data with strictly increasing `x`; a value, derivative or integral is returned whenever it
/// is representable and is [`InterpolateError::Overflow`] when it is not (an Akima spline may
/// overshoot its data); multiplying all abscissae and all ordinates by powers of two scales
/// the results by the corresponding power of two exactly, as long as inputs and results are
/// normal numbers.
#[derive(Debug, Clone)]
pub struct AkimaSpline<F: Float + FromPrimitive> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Scaled end slopes `h_i d_i`, `h_i d_{i+1}` of every interval; the pieces are
    /// evaluated from these in the scaled Hermite form
    pieces: HermitePieces<F>,
    /// Weighting that produced the derivatives
    method: AkimaMethod,
}

/// The derivative rule of `scipy.interpolate.Akima1DInterpolator.__init__` (see
/// [`AkimaMethod`]), run in arithmetic that cannot over- or underflow (see [`knot_slopes`]).
struct AkimaRule<F> {
    method: AkimaMethod,
    /// SciPy's `1e-9`: below this fraction of the largest weight sum the weights are noise
    break_mult: F,
}

impl<F: Float> SlopeRule<F> for AkimaRule<F> {
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        _extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let two = S::int(2);
        let half = S::int(1) / two;

        if n == 2 {
            // Two points: the straight line through them
            let slope = dy[0] / h[0];
            return Ok(vec![slope, slope]);
        }

        // Secant slopes m[2..n+1], padded by two linearly extrapolated slopes on each side
        let mut m = vec![zero; n + 3];
        for i in 0..n - 1 {
            m[i + 2] = dy[i] / h[i];
        }
        m[1] = two * m[2] - m[3];
        m[0] = two * m[1] - m[2];
        m[n + 1] = two * m[n] - m[n - 1];
        m[n + 2] = two * m[n + 1] - m[n];

        // dm[j] = |m[j + 1] - m[j]|, pm[j] = |m[j + 1] + m[j]|
        let dm = |j: usize| (m[j + 1] - m[j]).magnitude();
        let pm = |j: usize| (m[j + 1] + m[j]).magnitude();

        // f1 weights the left slope, f2 the right one (SciPy's naming)
        let mut f1 = vec![zero; n];
        let mut f2 = vec![zero; n];
        for i in 0..n {
            match self.method {
                AkimaMethod::Akima => {
                    f1[i] = dm(i + 2);
                    f2[i] = dm(i);
                }
                AkimaMethod::Makima => {
                    f1[i] = dm(i + 2) + half * pm(i + 2);
                    f2[i] = dm(i) + half * pm(i);
                }
            }
        }

        // Slope at a knot is undefined where f1 + f2 is (relatively) negligible; SciPy
        // then takes the mean of the two outer slopes m[i] and m[i + 3]
        // (for m[i] = m[i+1], m[i+2] = m[i+3] this is the mean of the adjacent slopes).
        let break_mult = S::real(self.break_mult);
        let mut mmax = f1[0] + f2[0];
        for i in 1..n {
            mmax = mmax.max_of(f1[i] + f2[i]);
        }
        let mut derivatives = vec![zero; n];
        for i in 0..n {
            let f12 = f1[i] + f2[i];
            derivatives[i] = if f12 > break_mult * mmax {
                m[i + 1] + (f2[i] / f12) * (m[i + 2] - m[i + 1])
            } else {
                half * (m[i + 3] + m[i])
            };
        }
        Ok(derivatives)
    }
}

impl<F: Float + FromPrimitive + Debug> AkimaSpline<F> {
    /// Create a new Akima spline (`method='akima'`)
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (must be strictly increasing)
    /// * `y` - The y coordinates (must have the same length as x)
    ///
    /// # Returns
    ///
    /// A new `AkimaSpline` object.  At least two points are required: two points give
    /// the straight line through them, three or more the Akima spline, as in SciPy.
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::akima::AkimaSpline;
    ///
    /// let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
    /// let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];
    ///
    /// let spline = AkimaSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// // Interpolate at x = 2.5
    /// let y_interp = spline.evaluate(2.5).expect("Operation failed");
    /// println!("Interpolated value at x=2.5: {}", y_interp);
    /// ```
    pub fn new(x: &ArrayView1<F>, y: &ArrayView1<F>) -> InterpolateResult<Self> {
        Self::with_method(x, y, AkimaMethod::Akima)
    }

    /// Create a new modified Akima spline (`method='makima'` in SciPy)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::akima::AkimaSpline;
    ///
    /// let x = array![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    /// let y = array![-1.0f64, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0];
    /// let spline = AkimaSpline::new_makima(&x.view(), &y.view()).expect("Operation failed");
    /// let v = spline.evaluate(3.5).expect("Operation failed");
    /// assert!(v >= -1.0 && v <= 0.0);
    /// ```
    pub fn new_makima(x: &ArrayView1<F>, y: &ArrayView1<F>) -> InterpolateResult<Self> {
        Self::with_method(x, y, AkimaMethod::Makima)
    }

    /// Create a spline with the given [`AkimaMethod`]
    pub fn with_method(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        method: AkimaMethod,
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
                "Akima spline",
            ));
        }

        // Check that x is strictly increasing (also rejects NaN)
        for i in 1..x.len() {
            if x[i].partial_cmp(&x[i - 1]) != Some(std::cmp::Ordering::Greater) {
                return Err(InterpolateError::invalid_input(
                    "x array must be strictly increasing".to_string(),
                ));
            }
        }

        // Knot derivatives (`scipy.interpolate.Akima1DInterpolator.__init__`) in
        // extended-exponent form, and the scaled pieces built from them
        let break_mult = F::from_f64(1.0e-9).ok_or_else(|| {
            InterpolateError::ComputationError(
                "cannot represent 1e-9 in the float type".to_string(),
            )
        })?;
        let pieces = with_slices(x, y, |xs, ys| {
            knot_slopes(xs, ys, &AkimaRule { method, break_mult })
                .map(|slopes| HermitePieces::new(xs, ys, &slopes))
        })?;

        Ok(Self {
            x: x.to_owned(),
            y: y.to_owned(),
            pieces,
            method,
        })
    }

    /// The weighting this spline was built with
    pub fn method(&self) -> AkimaMethod {
        self.method
    }

    /// The pieces in the scaled power form: the breakpoints and, per interval, the exact
    /// coefficients `[y_i, a, q2, q3]` of `p_i = y_i + u (a + u (q2 + u q3))`,
    /// `u = (x - x_i) / h_i`.
    ///
    /// Used by the `symbolic_derivative` module to build `PiecewisePolynomial`.
    pub(crate) fn scaled_power_coefficients(&self) -> (Array1<F>, Vec<[Xf<F>; 4]>) {
        let rows = (0..self.pieces.len())
            .map(|i| self.pieces.power_coefficients(&self.segment(i)))
            .collect();
        (self.x.clone(), rows)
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

    /// Segment index for `xnew` (right-continuous at knots; the last knot belongs to the
    /// last segment) after checking that `xnew` lies in the data range; a NaN (`what` names
    /// the argument) is an invalid input.
    fn locate(&self, xnew: F, what: &str) -> InterpolateResult<usize> {
        let n = self.x.len();
        let inside = xnew >= self.x[0] && xnew <= self.x[n - 1];
        if !inside {
            reject_nan(xnew, what)?;
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }
        Ok(find_segment(&self.x, xnew))
    }

    /// Evaluate the spline at a given point
    ///
    /// # Arguments
    ///
    /// * `xnew` - The point at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// The interpolated value at `xnew`
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        let idx = self.locate(xnew, "query point")?;

        // The last knot reproduces the data exactly
        if xnew == self.x[self.x.len() - 1] {
            return Ok(self.y[self.y.len() - 1]);
        }

        in_range(
            self.pieces
                .value(Form::Basis, &self.segment(idx), Point::At(xnew)),
            "Akima spline value",
        )
    }

    /// `order`-th derivative (1 or 2) of segment `idx` at `xnew`
    fn piece_derivative(&self, idx: usize, xnew: F, order: usize) -> InterpolateResult<F> {
        in_range(
            self.pieces
                .derivative(&self.segment(idx), Point::At(xnew), order),
            "Akima spline derivative",
        )
    }

    /// Evaluate the spline at multiple points
    ///
    /// # Arguments
    ///
    /// * `xnew` - The points at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// The interpolated values at `xnew`
    pub fn evaluate_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.evaluate(x)?;
        }
        Ok(result)
    }

    /// Compute the derivative of the spline at a given point
    ///
    /// At an interior knot the value of the piece to the right is returned (as SciPy
    /// does; the first derivative is continuous there anyway), at the last knot that of
    /// the last piece.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The point at which to evaluate the derivative
    ///
    /// # Returns
    ///
    /// The derivative of the spline at `xnew`
    pub fn derivative(&self, xnew: F) -> InterpolateResult<F> {
        let idx = self.locate(xnew, "query point")?;
        self.piece_derivative(idx, xnew, 1)
    }

    /// Compute the second derivative of the spline at a given point
    ///
    /// The second derivative jumps at the knots; at a knot the value of the piece to the
    /// right is returned (at the last knot that of the last piece), like
    /// `Akima1DInterpolator.derivative(2)` in SciPy.
    ///
    /// # Errors
    ///
    /// Returns [`InterpolateError::OutOfBounds`] outside the data range and
    /// [`InterpolateError::InvalidInput`] for a NaN argument.
    pub fn second_derivative(&self, xnew: F) -> InterpolateResult<F> {
        let idx = self.locate(xnew, "query point")?;
        self.piece_derivative(idx, xnew, 2)
    }

    /// Definite integral of the spline from `a` to `b`
    /// (`Akima1DInterpolator.integrate(a, b)` in SciPy).
    ///
    /// `a > b` gives the negative of the integral from `b` to `a`.  The integrals of the
    /// pieces are summed in extended-exponent arithmetic, so the result is returned whenever
    /// the integral itself is representable, even if a partial sum is not.
    ///
    /// # Errors
    ///
    /// Returns [`InterpolateError::OutOfBounds`] if `a` or `b` lies outside the data
    /// range (SciPy returns NaN there unless extrapolation is requested),
    /// [`InterpolateError::InvalidInput`] if a bound is NaN, and
    /// [`InterpolateError::Overflow`] if the integral exceeds the floating-point range.
    pub fn integrate(&self, a: F, b: F) -> InterpolateResult<F> {
        reject_nan(a, "integration bound")?;
        reject_nan(b, "integration bound")?;
        if a > b {
            return Ok(-self.integrate(b, a)?);
        }
        let ia = self.locate(a, "integration bound")?;
        let ib = self.locate(b, "integration bound")?;
        // the pieces are added in extended-exponent arithmetic: a partial sum cannot
        // overflow, only the integral itself can
        let total = self.pieces.integral(|i| self.segment(i), ia, ib, a, b);
        in_range(total.to_f(), "Akima spline integral")
    }
}

/// Create an Akima spline interpolator
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A new `AkimaSpline` object
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::advanced::akima::make_akima_spline;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];
///
/// let spline = make_akima_spline(&x.view(), &y.view()).expect("Operation failed");
///
/// // Interpolate at x = 2.5
/// let y_interp = spline.evaluate(2.5).expect("Operation failed");
/// println!("Interpolated value at x=2.5: {}", y_interp);
/// ```
#[allow(dead_code)]
pub fn make_akima_spline<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<AkimaSpline<F>> {
    AkimaSpline::new(x, y)
}

/// Create a modified Akima ("makima") spline interpolator
///
/// Equivalent to `AkimaSpline::new_makima`; see [`AkimaMethod::Makima`].
#[allow(dead_code)]
pub fn make_makima_spline<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<AkimaSpline<F>> {
    AkimaSpline::new_makima(x, y)
}

/// Convenience function for Akima interpolation
#[allow(dead_code)]
pub fn akima_interpolate<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    xnew: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>> {
    let spline = AkimaSpline::new(x, y)?;
    spline.evaluate_array(xnew)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_akima_spline() {
        // Data with an outlier
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 4.0, 20.0, 16.0, 25.0]; // Point at x=3 is an outlier

        let spline = AkimaSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // Test at the knot points
        assert_abs_diff_eq!(
            spline.evaluate(0.0).expect("Operation failed"),
            0.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(1.0).expect("Operation failed"),
            1.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(2.0).expect("Operation failed"),
            4.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(3.0).expect("Operation failed"),
            20.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(4.0).expect("Operation failed"),
            16.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            spline.evaluate(5.0).expect("Operation failed"),
            25.0,
            epsilon = 1e-10
        );

        // Test at some intermediate points
        // Akima should handle the outlier more gracefully than a cubic spline
        let y_2_5 = spline.evaluate(2.5).expect("Operation failed");
        let y_3_5 = spline.evaluate(3.5).expect("Operation failed");

        // Ensure we're interpolating and not just jumping
        assert!(y_2_5 > 4.0);
        assert!(y_2_5 < 20.0);
        assert!(y_3_5 < 20.0);
        assert!(y_3_5 > 16.0);

        // Test error for point outside range
        assert!(spline.evaluate(-1.0).is_err());
        assert!(spline.evaluate(6.0).is_err());
    }

    #[test]
    fn test_akima_spline_derivative() {
        // Simple quadratic data: y = x^2
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];

        let spline = AkimaSpline::new(&x.view(), &y.view()).expect("Operation failed");

        // Test derivatives at some points
        // For x^2, the derivative is 2x
        let d_1 = spline.derivative(1.0).expect("Operation failed");
        let d_2 = spline.derivative(2.0).expect("Operation failed");
        let d_3 = spline.derivative(3.0).expect("Operation failed");

        // Allow some error but should be close to the exact values
        assert!((d_1 - 2.0).abs() < 0.3);
        assert!((d_2 - 4.0).abs() < 0.3);
        assert!((d_3 - 6.0).abs() < 0.3);
    }

    /// The derivative rule gives the same knot derivatives, bit for bit, on plain numbers
    /// and in extended-exponent arithmetic, for both weightings.
    #[test]
    fn akima_rule_is_the_same_in_plain_and_extended_arithmetic() {
        for method in [AkimaMethod::Akima, AkimaMethod::Makima] {
            crate::numerical_stability_modules::extended_exponent::assert_paths_agree(
                &AkimaRule {
                    method,
                    break_mult: 1.0e-9,
                },
                2,
                false,
            );
        }
    }

    /// `integrate(a, a)` is zero also where the pieces themselves are near the largest
    /// number, and an integral whose partial sums exceed the range is returned.
    #[test]
    fn akima_integral_with_partial_sums_beyond_the_range() {
        let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![1.5e308f64, 1.6e308, 1.6e308, -1.6e308, -1.6e308, -1.5e308];
        let spline = AkimaSpline::new(&x.view(), &y.view()).expect("construction");
        assert_eq!(spline.integrate(1.0, 1.0).expect("empty integral"), 0.0);
        // the first two pieces integrate to about 3.1e308, more than the largest number ...
        assert!(matches!(
            spline.integrate(0.0, 2.0),
            Err(InterpolateError::Overflow { .. })
        ));
        // ... but the data are antisymmetric about x = 2.5, so the whole integral is about zero
        let total = spline.integrate(0.0, 5.0).expect("representable integral");
        assert!(total.is_finite() && total.abs() < 1e300, "{total:e}");
        let back = spline.integrate(5.0, 0.0).expect("reversed limits");
        assert_eq!(back, -total);
    }

    #[test]
    fn test_make_akima_spline() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];

        let spline = make_akima_spline(&x.view(), &y.view()).expect("Operation failed");
        assert_abs_diff_eq!(
            spline.evaluate(2.5).expect("Operation failed"),
            6.25,
            epsilon = 0.5
        );
    }
}
