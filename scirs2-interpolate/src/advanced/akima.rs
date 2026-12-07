//! Akima spline interpolation
//!
//! This module provides Akima and modified Akima ("makima") spline interpolation,
//! matching `scipy.interpolate.Akima1DInterpolator` (`method='akima'` and
//! `method='makima'`), including its handling of two, three and four points and of the
//! degenerate case in which the weights of the slope formula (nearly) vanish.

use crate::error::{InterpolateError, InterpolateResult};
use crate::interp1d::pchip::find_segment;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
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
#[derive(Debug, Clone)]
pub struct AkimaSpline<F: Float + FromPrimitive> {
    /// X coordinates (must be sorted)
    x: Array1<F>,
    /// Y coordinates
    y: Array1<F>,
    /// Coefficients for cubic polynomials (n-1 segments, 4 coefficients each)
    /// Each row represents [a, b, c, d] for a segment
    /// y(x) = a + b*(x-x_i) + c*(x-x_i)^2 + d*(x-x_i)^3
    coeffs: Array2<F>,
    /// Weighting that produced the derivatives
    method: AkimaMethod,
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

        let n = x.len();
        let derivatives = Self::knot_derivatives(x, y, method)?;

        // Cubic Hermite pieces in the power basis, arranged as SciPy's CubicHermiteSpline:
        // exact for straight-line data and free of cancellation between 3*slope and 2*b + b'
        let two = F::one() + F::one();
        let mut coeffs = Array2::zeros((n - 1, 4));
        for i in 0..n - 1 {
            let h = x[i + 1] - x[i];
            let slope = (y[i + 1] - y[i]) / h;
            let t = (derivatives[i] + derivatives[i + 1] - two * slope) / h;
            coeffs[[i, 0]] = y[i];
            coeffs[[i, 1]] = derivatives[i];
            coeffs[[i, 2]] = (slope - derivatives[i]) / h - t;
            coeffs[[i, 3]] = t / h;
        }

        Ok(Self {
            x: x.to_owned(),
            y: y.to_owned(),
            coeffs,
            method,
        })
    }

    /// Derivatives at the knots (`scipy.interpolate.Akima1DInterpolator.__init__`).
    fn knot_derivatives(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        method: AkimaMethod,
    ) -> InterpolateResult<Array1<F>> {
        let n = x.len();
        let two = F::one() + F::one();
        let half = F::one() / two;

        if n == 2 {
            // Two points: the straight line through them
            let slope = (y[1] - y[0]) / (x[1] - x[0]);
            return Ok(Array1::from_elem(2, slope));
        }

        // Secant slopes m[2..n+1], padded by two linearly extrapolated slopes on each side
        let mut m = Array1::<F>::zeros(n + 3);
        for i in 0..n - 1 {
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        m[1] = two * m[2] - m[3];
        m[0] = two * m[1] - m[2];
        m[n + 1] = two * m[n] - m[n - 1];
        m[n + 2] = two * m[n + 1] - m[n];

        // dm[j] = |m[j + 1] - m[j]|, pm[j] = |m[j + 1] + m[j]|
        let dm = |j: usize| (m[j + 1] - m[j]).abs();
        let pm = |j: usize| (m[j + 1] + m[j]).abs();

        // f1 weights the left slope, f2 the right one (SciPy's naming)
        let mut f1 = Array1::<F>::zeros(n);
        let mut f2 = Array1::<F>::zeros(n);
        for i in 0..n {
            match method {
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
        let break_mult = F::from_f64(1.0e-9).ok_or_else(|| {
            InterpolateError::ComputationError(
                "cannot represent 1e-9 in the float type".to_string(),
            )
        })?;
        let mut mmax = F::neg_infinity();
        for i in 0..n {
            mmax = mmax.max(f1[i] + f2[i]);
        }
        let mut derivatives = Array1::<F>::zeros(n);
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

    /// The weighting this spline was built with
    pub fn method(&self) -> AkimaMethod {
        self.method
    }

    /// Return the breakpoints (x-coordinates) as an owned array.
    ///
    /// Used by the `symbolic_derivative` module to build `PiecewisePolynomial`.
    pub(crate) fn breakpoints_owned(&self) -> scirs2_core::ndarray::Array1<F> {
        self.x.clone()
    }

    /// Return the per-segment power-basis coefficients `(n_seg, 4)` as an owned array.
    ///
    /// Row `i`, column `j` holds the coefficient of `(x - x_i)^j`.
    pub(crate) fn segment_coeffs_owned(&self) -> scirs2_core::ndarray::Array2<F> {
        self.coeffs.clone()
    }

    /// Segment index for `xnew` (right-continuous at knots; the last knot belongs to the
    /// last segment) after checking that `xnew` lies in the data range.
    fn locate(&self, xnew: F) -> InterpolateResult<usize> {
        let n = self.x.len();
        if xnew.is_nan() || xnew < self.x[0] || xnew > self.x[n - 1] {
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
        let idx = self.locate(xnew)?;

        // The last knot reproduces the data exactly
        if xnew == self.x[self.x.len() - 1] {
            return Ok(self.y[self.y.len() - 1]);
        }

        let dx = xnew - self.x[idx];
        let [a, b, c, d] = self.segment(idx);
        Ok(a + dx * (b + dx * (c + dx * d)))
    }

    /// Power-basis coefficients `[a, b, c, d]` of segment `idx`
    fn segment(&self, idx: usize) -> [F; 4] {
        [
            self.coeffs[[idx, 0]],
            self.coeffs[[idx, 1]],
            self.coeffs[[idx, 2]],
            self.coeffs[[idx, 3]],
        ]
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
        let idx = self.locate(xnew)?;
        let dx = xnew - self.x[idx];
        let [_, b, c, d] = self.segment(idx);
        let two = F::one() + F::one();
        let three = two + F::one();
        Ok(b + dx * (two * c + three * d * dx))
    }

    /// Compute the second derivative of the spline at a given point
    ///
    /// The second derivative jumps at the knots; at a knot the value of the piece to the
    /// right is returned (at the last knot that of the last piece), like
    /// `Akima1DInterpolator.derivative(2)` in SciPy.
    ///
    /// # Errors
    ///
    /// Returns [`InterpolateError::OutOfBounds`] outside the data range.
    pub fn second_derivative(&self, xnew: F) -> InterpolateResult<F> {
        let idx = self.locate(xnew)?;
        let dx = xnew - self.x[idx];
        let [_, _, c, d] = self.segment(idx);
        let two = F::one() + F::one();
        let six = two * (two + F::one());
        Ok(two * c + six * d * dx)
    }

    /// Definite integral of the spline from `a` to `b`
    /// (`Akima1DInterpolator.integrate(a, b)` in SciPy).
    ///
    /// `a > b` gives the negative of the integral from `b` to `a`.
    ///
    /// # Errors
    ///
    /// Returns [`InterpolateError::OutOfBounds`] if `a` or `b` lies outside the data
    /// range (SciPy returns NaN there unless extrapolation is requested).
    pub fn integrate(&self, a: F, b: F) -> InterpolateResult<F> {
        if a > b {
            return Ok(-self.integrate(b, a)?);
        }
        let ia = self.locate(a)?;
        let ib = self.locate(b)?;
        let two = F::one() + F::one();
        let three = two + F::one();
        let four = two + two;
        // integral of the piece `idx` from knot offset s0 to s1 (offsets from x[idx])
        let piece = |idx: usize, s0: F, s1: F| -> F {
            let [pa, pb, pc, pd] = self.segment(idx);
            let anti = |s: F| s * (pa + s * (pb / two + s * (pc / three + s * pd / four)));
            anti(s1) - anti(s0)
        };
        if ia == ib {
            return Ok(piece(ia, a - self.x[ia], b - self.x[ia]));
        }
        let mut total = piece(ia, a - self.x[ia], self.x[ia + 1] - self.x[ia]);
        for idx in ia + 1..ib {
            total = total + piece(idx, F::zero(), self.x[idx + 1] - self.x[idx]);
        }
        total = total + piece(ib, F::zero(), b - self.x[ib]);
        Ok(total)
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
