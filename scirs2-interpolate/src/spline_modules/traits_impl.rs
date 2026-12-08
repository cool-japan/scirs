//! Trait implementations for cubic splines
//!
//! This module contains the implementations of various interpolation traits
//! for the CubicSpline struct, providing compatibility with the broader
//! interpolation framework.

use super::core::CubicSpline;
use crate::error::InterpolateResult;
use crate::numerical_stability_modules::extended_exponent::{reject_nan, require_tolerance};
use crate::spline_calculus::{spline_antiderivative, PiecewisePolynomial};
use crate::traits::{InterpolationFloat, Interpolator, SplineInterpolator};
use scirs2_core::ndarray::ArrayView2;

impl<F> SplineInterpolator<F> for CubicSpline<F>
where
    F: InterpolationFloat,
{
    /// Compute derivatives at multiple query points
    ///
    /// This method provides a batch interface for computing derivatives
    /// of a specified order at multiple points.
    ///
    /// # Arguments
    ///
    /// * `querypoints` - 2D array of query points (must have 1 column for 1D splines)
    /// * `order` - Order of derivative to compute
    ///
    /// # Returns
    ///
    /// Vector of derivative values at each query point
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Query points have more than 1 column (cubic splines are 1D only)
    /// - Any query point is outside the interpolation domain
    /// - Derivative computation fails
    fn derivative(&self, querypoints: &ArrayView2<F>, order: usize) -> InterpolateResult<Vec<F>> {
        if querypoints.ncols() != 1 {
            return Err(crate::InterpolateError::invalid_input(
                "CubicSpline only supports 1D interpolation",
            ));
        }

        let mut results = Vec::with_capacity(querypoints.nrows());
        for row in querypoints.outer_iter() {
            let x = row[0];
            let deriv = self.derivative_n(x, order)?;
            results.push(deriv);
        }
        Ok(results)
    }

    /// Integrate over multiple intervals
    ///
    /// This method provides a batch interface for computing definite integrals
    /// over multiple intervals.
    ///
    /// # Arguments
    ///
    /// * `bounds` - Vector of (lower, upper) bounds for integration
    ///
    /// # Returns
    ///
    /// Vector of integral values for each interval
    ///
    /// # Errors
    ///
    /// Returns an error if any integration fails due to out-of-bounds intervals
    /// or numerical issues.
    fn integrate(&self, bounds: &[(F, F)]) -> InterpolateResult<Vec<F>> {
        let mut results = Vec::with_capacity(bounds.len());
        for &(a, b) in bounds {
            let integral = self.integrate(a, b)?;
            results.push(integral);
        }
        Ok(results)
    }

    /// Compute the antiderivative (indefinite integral) of the spline
    ///
    /// This method returns a new spline that represents the antiderivative
    /// of the current spline. The antiderivative is computed analytically
    /// using the polynomial coefficients.
    ///
    /// # Returns
    ///
    /// A boxed spline interpolator representing the antiderivative
    ///
    /// # Errors
    ///
    /// Returns an error if the antiderivative computation fails.
    fn antiderivative(&self) -> InterpolateResult<Box<dyn SplineInterpolator<F>>> {
        let antideriv = self.antiderivative()?;
        Ok(Box::new(antideriv))
    }

    /// Find roots of the spline within specified intervals
    ///
    /// This method finds all roots (zeros) of the spline within the given
    /// intervals using numerical root-finding algorithms.
    ///
    /// # Arguments
    ///
    /// * `bounds` - Vector of (lower, upper) bounds to search for roots
    /// * `tolerance` - Convergence tolerance for root finding
    ///
    /// # Returns
    ///
    /// Vector of x values where the spline equals zero
    ///
    /// # Errors
    ///
    /// Returns an error if root finding fails or if any interval is invalid.
    fn find_roots(&self, bounds: &[(F, F)], tolerance: F) -> InterpolateResult<Vec<F>> {
        use crate::utils::find_roots_bisection;

        let mut all_roots = Vec::new();

        require_tolerance(tolerance)?;
        for &(a, b) in bounds {
            reject_nan(a, "bound of a search interval")?;
            reject_nan(b, "bound of a search interval")?;
            if a >= b {
                continue;
            }

            // Check if a and b are within the spline domain
            let x_min = self.x()[0];
            let x_max = self.x()[self.x().len() - 1];

            let search_a = a.max(x_min);
            let search_b = b.min(x_max);

            if search_a >= search_b {
                continue;
            }

            // Find roots in this interval using bisection method
            let interval_roots = find_roots_bisection(search_a, search_b, tolerance, |x| {
                CubicSpline::evaluate(self, x)
            })?;

            all_roots.extend(interval_roots);
        }

        // Remove duplicates and sort
        all_roots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        all_roots.dedup_by(|a, b| (*a - *b).abs() < tolerance);

        Ok(all_roots)
    }

    /// Find extrema (local minima and maxima) within given bounds
    fn find_extrema(
        &self,
        bounds: &[(F, F)],
        tolerance: F,
    ) -> InterpolateResult<Vec<(F, F, crate::traits::ExtremaType)>> {
        use crate::traits::ExtremaType;

        let mut all_extrema = Vec::new();

        require_tolerance(tolerance)?;
        for &(a, b) in bounds {
            reject_nan(a, "bound of a search interval")?;
            reject_nan(b, "bound of a search interval")?;
            if a >= b {
                continue;
            }

            // Check if a and b are within the spline domain
            let x_min = self.x()[0];
            let x_max = self.x()[self.x().len() - 1];

            let search_a = a.max(x_min);
            let search_b = b.min(x_max);

            if search_a >= search_b {
                continue;
            }

            // Find extrema by locating roots of the first derivative
            let hundred = F::from_f64(100.0).ok_or_else(|| {
                crate::InterpolateError::ComputationError(
                    "Failed to convert constant 100.0 to float type".to_string(),
                )
            })?;
            let step = (search_b - search_a) / hundred;
            let mut x = search_a;

            while x < search_b {
                let dx = step.min(search_b - x);

                // Get first and second derivatives to classify extrema
                if let (Ok(d1_left), Ok(d1_right)) = (
                    CubicSpline::derivative(self, x),
                    CubicSpline::derivative(self, x + dx),
                ) {
                    // Check for sign change in first derivative (by the signs: a product of
                    // two derivatives can under- or overflow)
                    let opposite = |p: F, q: F| {
                        (p > F::zero() && q < F::zero()) || (p < F::zero() && q > F::zero())
                    };
                    if opposite(d1_left, d1_right) {
                        // Found potential extremum, refine location
                        let mut left = x;
                        let mut right = x + dx;

                        // Bisection to find exact location
                        for _ in 0..20 {
                            let mid = (left + right) / (F::one() + F::one());
                            if let Ok(d1_mid) = CubicSpline::derivative(self, mid) {
                                if opposite(d1_left, d1_mid) {
                                    right = mid;
                                } else {
                                    left = mid;
                                }
                            } else {
                                break;
                            }

                            if (right - left).abs() < tolerance {
                                break;
                            }
                        }

                        let extremum_x = (left + right) / (F::one() + F::one());
                        if let Ok(extremum_y) = CubicSpline::evaluate(self, extremum_x) {
                            // Classify extremum type using second derivative
                            let extremum_type =
                                if let Ok(d2) = CubicSpline::derivative_n(self, extremum_x, 2) {
                                    if d2 > F::zero() {
                                        ExtremaType::Minimum
                                    } else if d2 < F::zero() {
                                        ExtremaType::Maximum
                                    } else {
                                        ExtremaType::InflectionPoint
                                    }
                                } else {
                                    ExtremaType::InflectionPoint
                                };

                            all_extrema.push((extremum_x, extremum_y, extremum_type));
                        }
                    }
                }

                x += dx;
            }
        }

        // Remove duplicates
        all_extrema.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        all_extrema.dedup_by(|a, b| (a.0 - b.0).abs() < tolerance);

        Ok(all_extrema)
    }
}

impl<F> Interpolator<F> for CubicSpline<F>
where
    F: InterpolationFloat,
{
    /// Evaluate the interpolator at given query points
    ///
    /// This method provides the basic interpolation interface, evaluating
    /// the spline at multiple query points.
    ///
    /// # Arguments
    ///
    /// * `querypoints` - 2D array of query points (must have 1 column for 1D splines)
    ///
    /// # Returns
    ///
    /// Vector of interpolated values at each query point
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Query points have more than 1 column (cubic splines are 1D only)
    /// - Any query point is outside the interpolation domain
    /// - Evaluation fails
    fn evaluate(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Vec<F>> {
        if querypoints.ncols() != 1 {
            return Err(crate::InterpolateError::invalid_input(
                "CubicSpline only supports 1D interpolation",
            ));
        }

        let mut results = Vec::with_capacity(querypoints.nrows());
        for row in querypoints.outer_iter() {
            let x = row[0];
            // Call the spline's evaluate method directly to avoid naming conflict
            let value = CubicSpline::evaluate(self, x)?;
            results.push(value);
        }
        Ok(results)
    }

    /// Get the spatial dimension of the interpolator
    ///
    /// # Returns
    ///
    /// The spatial dimension (always 1 for cubic splines)
    fn dimension(&self) -> usize {
        1
    }

    /// Get the number of data points used to construct the interpolator
    ///
    /// # Returns
    ///
    /// The number of data points
    fn len(&self) -> usize {
        self.x().len()
    }
}

// Additional trait implementations for enhanced functionality
impl<F: InterpolationFloat + ToString> CubicSpline<F> {
    /// Compute the antiderivative of the spline
    ///
    /// The antiderivative of a piecewise cubic is a piecewise *quartic*, so it is
    /// returned as a [`PiecewisePolynomial`] of degree 4 (SciPy likewise returns a
    /// `PPoly` from `CubicSpline.antiderivative()`).  The integration constant is
    /// chosen so that the antiderivative is zero at `x[0]`, and it is continuous
    /// across all knots; its derivative reproduces the spline exactly.
    ///
    /// # Returns
    ///
    /// A [`PiecewisePolynomial`] `F(x)` with `F(x[0]) = 0` and `F'(x) = S(x)`
    ///
    /// # Errors
    ///
    /// Returns an error if the antiderivative computation fails.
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
    /// let antideriv = spline.antiderivative().expect("Operation failed");
    /// let total: f64 = antideriv.evaluate(3.0).expect("Operation failed");
    /// let integral = spline.integrate(0.0, 3.0).expect("Operation failed");
    /// assert!((total - integral).abs() < 1e-12);
    /// ```
    pub fn antiderivative(&self) -> InterpolateResult<PiecewisePolynomial<F>> {
        spline_antiderivative(self)
    }
}
