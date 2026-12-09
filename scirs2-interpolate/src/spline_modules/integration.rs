//! Integration methods for cubic splines
//!
//! This module provides integration functionality for cubic splines, including
//! basic integration within the spline domain and extrapolation-aware integration
//! for compatibility with SciPy's CubicSpline.

use super::core::CubicSpline;
use super::types::IntegrationRegion;
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{difference, reject_nan, Scalar, Xf};
use crate::traits::InterpolationFloat;

impl<F: InterpolationFloat + ToString> CubicSpline<F> {
    /// Integrate the spline from a to b
    ///
    /// Computes the definite integral of the cubic spline over the interval [a, b].
    /// The integration is performed analytically using the polynomial coefficients.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower bound of integration
    /// * `b` - Upper bound of integration
    ///
    /// # Returns
    ///
    /// The definite integral of the spline from a to b
    ///
    /// # Errors
    ///
    /// Returns `InterpolateError::OutOfBounds` if either `a` or `b` is outside
    /// the interpolation domain, and `InterpolateError::Overflow` if the integral exceeds
    /// the floating-point range (a partial sum that does so while the integral itself is
    /// representable is not an error).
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
    /// let integral = spline.integrate(0.5, 2.5).expect("Operation failed");
    /// println!("Integral from 0.5 to 2.5: {}", integral);
    /// ```
    pub fn integrate(&self, a: F, b: F) -> InterpolateResult<F> {
        reject_nan(a, "integration bound")?;
        reject_nan(b, "integration bound")?;
        // Handle reversed bounds
        if a > b {
            return Ok(-self.integrate(b, a)?);
        }

        if a == b {
            return Ok(F::zero());
        }

        // Check bounds
        let x_min = self.x()[0];
        let x_max = self.x()[self.x().len() - 1];

        if a < x_min || b > x_max {
            return Err(InterpolateError::OutOfBounds(
                "Integration bounds outside interpolation range".to_string(),
            ));
        }

        super::evaluation::check_representable(self.integral_inside(a, b).to_f(), "spline integral")
    }

    /// `int_a^b S` for `x[0] <= a <= b <= x[n-1]` as an extended number.  The integrals of
    /// the pieces (primitive of the scaled Hermite form, valid for any knot spacing) are
    /// added from left to right in extended-exponent arithmetic, so a partial sum cannot
    /// overflow: the result is out of range only if the integral itself is.
    fn integral_inside(&self, a: F, b: F) -> Xf<F> {
        // a knot belongs to the segment on its right, the last knot to the last segment
        let idx_a = self.find_segment(a);
        let idx_b = self.find_segment(b);
        self.pieces()
            .integral(|i| self.segment(i), idx_a, idx_b, a, b)
    }

    /// SciPy-compatible integration method
    ///
    /// This is an alias for the `integrate` method to maintain compatibility
    /// with SciPy's CubicSpline interface.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower bound of integration
    /// * `b` - Upper bound of integration
    ///
    /// # Returns
    ///
    /// The definite integral from a to b
    pub fn integrate_scipy(&self, a: F, b: F) -> InterpolateResult<F> {
        self.integrate(a, b)
    }

    /// Integrate the spline from a to b with extrapolation support
    ///
    /// This enhanced integration method supports extrapolation when integration bounds
    /// extend beyond the spline domain.  Note that the extrapolation models differ from
    /// SciPy: SciPy's `CubicSpline.integrate` continues the end cubic pieces (or wraps
    /// around for periodic splines), whereas `Extrapolate` here continues the spline
    /// linearly with the end slope and `Nearest` holds the end value constant.
    ///
    /// The parts (left continuation, interior, right continuation) are added in
    /// extended-exponent arithmetic: the result is returned whenever the integral itself is
    /// representable and is `InterpolateError::Overflow` otherwise.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower bound of integration
    /// * `b` - Upper bound of integration
    /// * `extrapolate` - Extrapolation mode for out-of-bounds integration
    ///   - `None`: Use default behavior (error for out-of-bounds)
    ///   - `Some(ExtrapolateMode::Error)`: Raise error for out-of-bounds
    ///   - `Some(ExtrapolateMode::Extrapolate)`: Linear extrapolation using endpoint derivatives
    ///   - `Some(ExtrapolateMode::Nearest)`: Constant extrapolation using boundary values
    ///
    /// # Returns
    ///
    /// The definite integral of the spline from a to b
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::spline::CubicSpline;
    /// use scirs2_interpolate::interp1d::ExtrapolateMode;
    ///
    /// let x = array![0.0, 1.0, 2.0, 3.0];
    /// let y = array![0.0, 1.0, 4.0, 9.0];
    /// let spline = CubicSpline::new(&x.view(), &y.view()).expect("Operation failed");
    ///
    /// // Integrate within domain
    /// let integral1 = spline.integrate_with_extrapolation(0.5, 2.5, None).expect("Operation failed");
    ///
    /// // Integrate with extrapolation beyond domain
    /// let integral2 = spline.integrate_with_extrapolation(-1.0, 4.0,
    ///     Some(ExtrapolateMode::Extrapolate)).expect("Operation failed");
    /// ```
    pub fn integrate_with_extrapolation(
        &self,
        a: F,
        b: F,
        extrapolate: Option<crate::interp1d::ExtrapolateMode>,
    ) -> InterpolateResult<F> {
        reject_nan(a, "integration bound")?;
        reject_nan(b, "integration bound")?;
        if a == b {
            return Ok(F::zero());
        }

        // Handle reversed bounds
        if a > b {
            return Ok(-self.integrate_with_extrapolation(b, a, extrapolate)?);
        }

        let x_min = self.x()[0];
        let x_max = self.x()[self.x().len() - 1];

        // If both bounds are within domain, use standard integration
        if a >= x_min && b <= x_max {
            return self.integrate(a, b);
        }

        // Handle extrapolation cases
        let extrapolate_mode = extrapolate.unwrap_or(crate::interp1d::ExtrapolateMode::Error);

        let linear = match extrapolate_mode {
            crate::interp1d::ExtrapolateMode::Error => {
                return Err(InterpolateError::OutOfBounds(
                    "Integration bounds outside interpolation range and extrapolate=false"
                        .to_string(),
                ));
            }
            crate::interp1d::ExtrapolateMode::Extrapolate => true,
            crate::interp1d::ExtrapolateMode::Nearest => false,
        };
        if !a.is_finite() || !b.is_finite() {
            return Err(InterpolateError::invalid_input(
                "integration bounds must be finite".to_string(),
            ));
        }

        let mut integral = Xf::zero();

        // Left continuation
        if a < x_min {
            integral = integral + self.continuation_integral(false, a, b.min(x_min), linear);
        }

        // Interior region
        let a_clamped = a.max(x_min);
        let b_clamped = b.min(x_max);
        if a_clamped < b_clamped {
            integral = integral + self.integral_inside(a_clamped, b_clamped);
        }

        // Right continuation
        if b > x_max {
            integral = integral + self.continuation_integral(true, a.max(x_max), b, linear);
        }

        super::evaluation::check_representable(integral.to_f(), "spline integral")
    }

    /// `int_a^b` of the continuation of the spline beyond its first (`right = false`) or last
    /// knot `(x_e, y_e)`: the tangent `y_e + s_e (x - x_e)` (`linear`) or the constant `y_e`.
    ///
    /// `int_a^b (y_e + s_e (x - x_e)) dx = (b - a) (y_e + s_e ((a - x_e) + (b - x_e)) / 2)`,
    /// evaluated in extended-exponent arithmetic (no squares of the bounds are formed, and
    /// the end slope may lie outside the floating-point range).
    fn continuation_integral(&self, right: bool, a: F, b: F, linear: bool) -> Xf<F> {
        let end = if right { self.x().len() - 1 } else { 0 };
        let (xe, ye) = (self.x()[end], Xf::new(self.y()[end]));
        let width = difference(a, b);
        if !linear {
            return width * ye;
        }
        let slope = self.pieces().end_slope(right);
        let mean_offset = (difference(xe, a) + difference(xe, b)) / Xf::int(2);
        width * (ye + slope * mean_offset)
    }

    /// Classify the integration region relative to the spline domain
    ///
    /// This helper function determines whether the integration bounds fall
    /// within the spline domain or require extrapolation.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower bound of integration
    /// * `b` - Upper bound of integration
    ///
    /// # Returns
    ///
    /// Classification of the integration region
    pub(crate) fn classify_integration_region(&self, a: F, b: F) -> IntegrationRegion {
        let x_min = self.x()[0];
        let x_max = self.x()[self.x().len() - 1];

        if b <= x_min {
            IntegrationRegion::LeftExtrapolation
        } else if a >= x_max {
            IntegrationRegion::RightExtrapolation
        } else {
            IntegrationRegion::Interior
        }
    }
}
