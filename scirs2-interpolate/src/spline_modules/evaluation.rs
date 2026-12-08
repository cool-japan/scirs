//! Evaluation and derivative computation methods for cubic splines
//!
//! This module contains all methods related to evaluating splines and computing
//! their derivatives at given points. It includes both single-point and batch
//! evaluation functions, as well as specialized methods for different use cases.

use super::core::CubicSpline;
use super::moments;
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{reject_nan, Form, Point};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// A result that is not finite means the true value is outside the floating-point range
/// (the construction itself already rejected non-finite data): report it instead of
/// returning an infinity or NaN as if it were a number.
pub(crate) fn check_representable<F: InterpolationFloat>(
    value: F,
    what: &str,
) -> InterpolateResult<F> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(InterpolateError::overflow(format!(
            "{what} is not representable in the floating-point type"
        )))
    }
}

impl<F: InterpolationFloat + ToString> CubicSpline<F> {
    /// Evaluate the spline at a single point
    ///
    /// Computes the interpolated value at the given x coordinate using the
    /// cubic polynomial representation of the spline.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinate at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// The interpolated y value at `xnew`
    ///
    /// # Errors
    ///
    /// Returns `InterpolateError::OutOfBounds` if `xnew` is outside the
    /// interpolation range [x₀, xₙ], `InterpolateError::InvalidInput` if `xnew` is NaN, and
    /// `InterpolateError::Overflow` if the value of the spline at `xnew` exceeds the
    /// floating-point range (a spline can overshoot data that lie next to the largest
    /// number).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let result = spline.evaluate(1.5).expect("Operation failed");
    /// println!("f(1.5) = {}", result);
    /// ```
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        // Check if xnew is within the range (a NaN is not: it fails both comparisons)
        let inside = xnew >= self.x()[0] && xnew <= self.x()[self.x().len() - 1];
        if !inside {
            reject_nan(xnew, "query point")?;
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }

        // Special case: xnew is exactly the last point
        if xnew == self.x()[self.x().len() - 1] {
            return Ok(self.y()[self.x().len() - 1]);
        }

        // Segment containing xnew; at an interior knot this is the piece to the right
        // of the knot (the same convention as SciPy's PPoly).
        let idx = self.find_segment(xnew);

        // Evaluate the piece in scaled Hermite form (valid for any knot spacing and any
        // magnitude of the data)
        let result = self
            .pieces()
            .value(Form::Power, &self.segment(idx), Point::At(xnew));
        check_representable(result, "spline value")
    }

    /// Evaluate the spline at multiple points
    ///
    /// Efficiently computes interpolated values at multiple x coordinates.
    /// This is more efficient than calling `evaluate` multiple times.
    ///
    /// # Arguments
    ///
    /// * `xnew` - Array of x coordinates at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// Array of interpolated y values at each point in `xnew`
    ///
    /// # Errors
    ///
    /// Returns an error if any point in `xnew` is outside the interpolation range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let xnew = array![0.5, 1.5, 2.5];
    /// let results = spline.evaluate_array(&xnew.view()).expect("Operation failed");
    /// ```
    pub fn evaluate_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.evaluate(x)?;
        }
        Ok(result)
    }

    /// Get the first derivative of the spline at the given point
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinate at which to evaluate the derivative
    ///
    /// # Returns
    ///
    /// The first derivative at `xnew`
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let slope = spline.derivative(1.5).expect("Operation failed");
    /// println!("f'(1.5) = {}", slope);
    /// ```
    pub fn derivative(&self, xnew: F) -> InterpolateResult<F> {
        self.derivative_n(xnew, 1)
    }

    /// Get the nth derivative of the spline at the given point
    ///
    /// Computes derivatives of any order from 0 to 3. For cubic splines,
    /// derivatives of order greater than 3 are always zero.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinate at which to evaluate the derivative
    /// * `order` - Order of derivative (0 = function value, 1 = first derivative, etc.)
    ///
    /// # Returns
    ///
    /// The nth derivative at `xnew`
    ///
    /// # Errors
    ///
    /// Returns `InterpolateError::OutOfBounds` if `xnew` is outside the
    /// interpolation range, `InterpolateError::InvalidInput` if `xnew` is NaN, and
    /// `InterpolateError::Overflow` if the derivative exceeds the floating-point range (it
    /// is returned whenever it is representable, also when the knot spacing is tiny or the
    /// data are huge).
    ///
    /// # Accuracy
    ///
    /// The first derivative is that of the cubic Hermite form of the piece.  The second
    /// and the third derivative are taken from the second derivatives of the spline at the
    /// knots, `S''(x) = M_i + u (M_{i+1} - M_i)`, which are computed from their own linear
    /// system on the first call: they keep their accuracy on an interval that is short
    /// compared with its neighbours, where the second derivative of the Hermite form
    /// cancels.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let first_deriv = spline.derivative_n(1.5, 1).expect("Operation failed");
    /// let second_deriv = spline.derivative_n(1.5, 2).expect("Operation failed");
    /// let third_deriv = spline.derivative_n(1.5, 3).expect("Operation failed");
    /// ```
    pub fn derivative_n(&self, xnew: F, order: usize) -> InterpolateResult<F> {
        // Check order validity
        if order == 0 {
            return self.evaluate(xnew);
        }

        if order > 3 {
            // Cubic spline has zero derivatives of order > 3
            reject_nan(xnew, "query point")?;
            return Ok(F::zero());
        }

        // Check if xnew is within the range (a NaN is not: it fails both comparisons)
        let inside = xnew >= self.x()[0] && xnew <= self.x()[self.x().len() - 1];
        if !inside {
            reject_nan(xnew, "query point")?;
            return Err(InterpolateError::OutOfBounds(
                "xnew is outside the interpolation range".to_string(),
            ));
        }

        // Segment containing xnew; at an interior knot this is the piece to the right
        // of the knot (the same convention as SciPy's PPoly), and the last knot belongs
        // to the last piece.  For a periodic spline x_n is the same point as x_0, so
        // the piece to its right is the first one (SciPy's periodic evaluation).
        let n_knots = self.x().len();
        let (idx, at) = if self.is_periodic() && xnew == self.x()[n_knots - 1] {
            (0, Point::Offset(F::zero()))
        } else {
            (self.find_segment(xnew), Point::At(xnew))
        };

        let segment = self.segment(idx);
        let result = match (order, self.moments()) {
            (2, Some(knot_values)) => moments::second_derivative(knot_values, &segment, at),
            (3, Some(knot_values)) => moments::third_derivative(
                knot_values,
                &self.segment(self.third_derivative_piece(idx)),
            ),
            _ => self.pieces().derivative(&segment, at, order),
        };
        check_representable(result, "spline derivative")
    }

    /// Compute derivatives at multiple points
    ///
    /// Efficiently computes derivatives of a specified order at multiple x coordinates.
    ///
    /// # Arguments
    ///
    /// * `xnew` - Array of points to evaluate derivatives at
    /// * `order` - Order of derivative (1, 2, or 3)
    ///
    /// # Returns
    ///
    /// Array of derivative values at each point
    ///
    /// # Errors
    ///
    /// Returns an error if any point in `xnew` is outside the interpolation range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let xnew = array![0.5, 1.5, 2.5];
    /// let derivatives = spline.derivative_array(&xnew.view(), 1).expect("Operation failed");
    /// ```
    pub fn derivative_array(
        &self,
        xnew: &ArrayView1<F>,
        order: usize,
    ) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());

        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.derivative_n(x, order)?;
        }

        Ok(result)
    }

    /// Compute all derivatives up to the specified order at a point
    ///
    /// Returns an array containing the function value and all derivatives
    /// from order 1 up to `maxorder` at the given point.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The x coordinate at which to evaluate derivatives
    /// * `maxorder` - Maximum order of derivative to compute (≤ 3)
    ///
    /// # Returns
    ///
    /// Array of shape (maxorder + 1) containing [f(x), f'(x), f''(x), f'''(x)]
    /// up to the specified maximum order.
    ///
    /// # Errors
    ///
    /// Returns an error if `xnew` is outside the interpolation range or if
    /// `maxorder > 3`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// let all_derivs = spline.derivatives_all(1.5, 3).expect("Operation failed");
    /// // all_derivs[0] = f(1.5)
    /// // all_derivs[1] = f'(1.5)
    /// // all_derivs[2] = f''(1.5)
    /// // all_derivs[3] = f'''(1.5)
    /// ```
    pub fn derivatives_all(&self, xnew: F, maxorder: usize) -> InterpolateResult<Array1<F>> {
        if maxorder > 3 {
            return Err(InterpolateError::invalid_input(
                "Maximum derivative order for cubic splines is 3".to_string(),
            ));
        }

        let mut result = Array1::zeros(maxorder + 1);

        // Function value
        result[0] = self.evaluate(xnew)?;

        // Derivatives
        for order in 1..=maxorder {
            result[order] = self.derivative_n(xnew, order)?;
        }

        Ok(result)
    }

    /// Evaluate the spline array with bounds checking
    ///
    /// Similar to `evaluate_array` but provides more detailed error reporting
    /// when points are out of bounds.
    ///
    /// # Arguments
    ///
    /// * `xnew` - Array of x coordinates to evaluate
    ///
    /// # Returns
    ///
    /// Array of interpolated values
    ///
    /// # Errors
    ///
    /// Returns detailed error information if any evaluation point is out of bounds.
    pub fn evaluate_array_checked(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());

        for (i, &x) in xnew.iter().enumerate() {
            match self.evaluate(x) {
                Ok(val) => result[i] = val,
                Err(e) => {
                    return Err(InterpolateError::invalid_input(format!(
                        "Evaluation failed at index {}: {}",
                        i, e
                    )));
                }
            }
        }

        Ok(result)
    }

    /// Compute derivative array with bounds checking
    ///
    /// Similar to `derivative_array` but provides more detailed error reporting
    /// when points are out of bounds.
    ///
    /// # Arguments
    ///
    /// * `xnew` - Array of x coordinates to evaluate derivatives at
    /// * `order` - Order of derivative
    ///
    /// # Returns
    ///
    /// Array of derivative values
    ///
    /// # Errors
    ///
    /// Returns detailed error information if any evaluation point is out of bounds.
    pub fn derivative_array_checked(
        &self,
        xnew: &ArrayView1<F>,
        order: usize,
    ) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());

        for (i, &x) in xnew.iter().enumerate() {
            match self.derivative_n(x, order) {
                Ok(val) => result[i] = val,
                Err(e) => {
                    return Err(InterpolateError::invalid_input(format!(
                        "Derivative evaluation failed at index {}: {}",
                        i, e
                    )));
                }
            }
        }

        Ok(result)
    }
}

/// Helper functions for efficient evaluation
impl<F: InterpolationFloat + ToString> CubicSpline<F> {
    /// Find the segment index for a given x value using binary search
    ///
    /// This is an internal helper function that efficiently finds which
    /// polynomial segment contains the given x value.
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinate to search for
    ///
    /// # Returns
    ///
    /// The index of the segment containing x, or the last segment if x
    /// is exactly at the right boundary.
    #[inline]
    pub(crate) fn find_segment(&self, x: F) -> usize {
        // Use binary search for better performance with large datasets
        let mut left = 0;
        let mut right = self.x().len() - 1;

        // Handle exact match at endpoints
        if x <= self.x()[0] {
            return 0;
        }
        if x >= self.x()[right] {
            return right - 1;
        }

        while left < right - 1 {
            let mid = (left + right) / 2;
            if x < self.x()[mid] {
                right = mid;
            } else {
                left = mid;
            }
        }

        left
    }
}
