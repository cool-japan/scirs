//! Thin-plate spline implementation
//!
//! Thin-plate splines (TPS) are a generalization of cubic splines to
//! higher dimensions. They represent a special case of radial basis
//! function interpolation, designed to minimize a specific bending energy
//! measure.
//!
//! TPS are particularly useful for 2D and 3D interpolation and warping problems.
//!
//! # The system that is solved
//!
//! With the kernel `phi(r) = r² ln r` (the thin-plate spline kernel of SciPy's
//! `RBFInterpolator`, `kernel="thin_plate_spline"`) and an affine polynomial term the weights
//! `c` and polynomial coefficients `d` solve
//!
//! ```text
//! [ K + s I   P ] [ c ]   [ y ]        K_ij = phi(|x_i - x_j|),  P = [1, x_1, ..., x_d]
//! [   Pᵀ      0 ] [ d ] = [ 0 ]
//! ```
//!
//! where `s` is the `smoothing` argument; it has the same meaning as SciPy's `smoothing`
//! parameter.  For `s = 0` the spline interpolates the data.  In two dimensions `r² ln r / (8π)`
//! is the Green function of the biharmonic operator, hence the spline minimizes
//! `Σ (f(x_i) - y_i)² + λ ∫∫ (f_xx² + 2 f_xy² + f_yy²) dx dy` with `λ = s / (8π)`.  In other
//! dimensions the same linear system is solved (an RBF interpolant with the `r² ln r` kernel
//! and an affine term), but it does not minimize that functional.
//!
//! The sign of the smoothing term is already the right one: `+r² ln r` is conditionally positive
//! definite of order 2 as written (SciPy's `thin_plate_spline` has the same sign), so `K + s I`
//! with `s > 0` is a genuine smoothing on the complement of the affine functions.  (Of the
//! other RBF types of this crate, the multiquadric, linear, quintic and polyharmonic orders 1,
//! 4, 5, ... are written with the opposite orientation and take the diagonal term as `-s`.)
//!
//! The system is solved directly (LU with partial pivoting, the saddle-point matrix is
//! indefinite).  A numerically singular system (duplicate points, fewer points than
//! polynomial terms, all points on a line in 2-D, ...) is an error; nothing is regularized
//! silently.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::AugmentedSystem;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

/// Thin-plate spline interpolator for scattered data
///
/// The thin-plate spline with smoothing `s` solves the system described in the module
/// documentation (kernel `r² ln r`, affine polynomial term, `s` added to the diagonal of the
/// kernel matrix).  In two dimensions it minimizes the energy
/// `E(f) = ∑(f(x_i) - y_i)² + λ * ∫∫ [(∂²f/∂x²)² + 2(∂²f/∂x∂y)² + (∂²f/∂y²)²] dx dy`
/// with `λ = s / (8π)`: the first term ensures the interpolation accuracy and the second term
/// controls the smoothness of the interpolation.
#[derive(Debug, Clone)]
pub struct ThinPlateSpline<T>
where
    T: Float + FromPrimitive + Debug,
{
    /// Centers (data points) for the basis functions
    centers: Array2<T>,
    /// The data values the spline was fitted to (kept to refit with another smoothing)
    values: Array1<T>,
    /// Coefficients for the RBF terms
    coeffs: Array1<T>,
    /// Coefficients for the polynomial terms (a + b*x + c*y + ...)
    poly_coeffs: Array1<T>,
    /// Smoothing parameter (lambda), 0 = exact interpolation
    smoothing: T,
    /// Pre-computed values of the basis function
    basis_values: Option<Array2<T>>,
    /// Estimate of the 1-norm condition number of the factored (scaled) system
    condition: T,
}

impl<T> ThinPlateSpline<T>
where
    T: Float + FromPrimitive + Debug,
{
    /// Get the pre-computed basis values
    pub fn basis_values(&self) -> Option<&Array2<T>> {
        self.basis_values.as_ref()
    }

    /// Estimate of the 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` of the system `A` that was
    /// factored at construction (the saddle-point system with its power-of-two scaled
    /// polynomial columns, smoothing included): the exact value up to 128 unknowns, a lower
    /// bound above ([`norm_estimate`](crate::numerical_stability_modules::norm_estimate)).
    pub fn condition_number(&self) -> T {
        self.condition
    }
}

impl<T> ThinPlateSpline<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    /// Create a new thin-plate spline
    ///
    /// # Arguments
    ///
    /// * `x` - Input coordinates of shape (n_points, n_dims)
    /// * `y` - Target values of shape (n_points,)
    /// * `smoothing` - Smoothing parameter `s >= 0` added to the diagonal of the kernel matrix
    ///   (same meaning as SciPy's `smoothing`; 0 interpolates)
    ///
    /// # Returns
    ///
    /// A new `ThinPlateSpline` interpolator
    ///
    /// # Errors
    ///
    /// Invalid input (mismatched lengths, negative smoothing, fewer than `n_dims + 1` points,
    /// non-finite data) and numerically singular systems (duplicate points, all points on
    /// one line in 2-D, ...) are reported as errors.
    ///
    /// # Examples
    ///
    /// ```
    /// # {
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::thinplate::ThinPlateSpline;
    ///
    /// // Create 2D scattered data
    /// let points = Array2::from_shape_vec((4, 2), vec![
    ///     0.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 0.0,
    ///     1.0, 1.0,
    /// ]).expect("Operation failed");
    ///
    /// // Function values: f(x,y) = x^2 + y^2
    /// let values = array![0.0, 1.0, 1.0, 2.0];
    ///
    /// // Create the interpolator
    /// let tps = ThinPlateSpline::<f64>::new(&points.view(), &values.view(), 0.0).expect("Operation failed");
    ///
    /// // Interpolate at a new point
    /// let new_point = Array2::from_shape_vec((1, 2), vec![0.5, 0.5]).expect("Operation failed");
    /// let result = tps.evaluate(&new_point.view()).expect("Operation failed");
    /// // The spline interpolates the data exactly (smoothing = 0) and the affine part
    /// // reproduces linear data; here f = x^2 + y^2 at the centre is 0.5, and the spline
    /// // value is reasonable (between 0 and 2)
    /// assert!(result[0] > 0.0 && result[0] < 2.0, "Result should be reasonable");
    /// let at_data = tps.evaluate(&points.view()).expect("Operation failed");
    /// for i in 0..4 {
    ///     assert!((at_data[i] - values[i]).abs() < 1e-12);
    /// }
    /// # }
    /// ```
    ///
    /// # Conditioning
    ///
    /// A system whose estimated 1-norm condition number exceeds `1/ε` (`ε` the machine epsilon of
    /// the scalar type, `rcond < ε`) is refused with
    /// [`InterpolateError::NumericalInstability`](crate::error::InterpolateError): no digit of the
    /// solution is determined in that precision.  Use a smaller shape parameter, an explicit
    /// smoothing / nugget / regularization term, or remove nearly coincident points.  The
    /// condition number ([`LuFactorization::factor_checked`](crate::numerical_stability_modules::dense::LuFactorization::factor_checked),
    /// from the LU factors) is the 1-norm condition number itself for systems of at most 128
    /// unknowns and a lower bound of it above (see
    /// [`norm_estimate`](crate::numerical_stability_modules::norm_estimate), which states how
    /// far below the lower bound has been seen to fall); no safety factor is applied, so a
    /// system of more than 128 unknowns beyond `1/ε` can still be accepted; for an accepted fit the error of the surface at `x` is of the order
    /// `Λ(x) κ ε max|y|` (`Λ(x) = ‖A⁻¹ k(x)‖₁`).
    pub fn new(x: &ArrayView2<T>, y: &ArrayView1<T>, smoothing: T) -> InterpolateResult<Self> {
        // Validate inputs
        if x.nrows() != y.len() {
            return Err(InterpolateError::invalid_input(
                "number of points must match number of values".to_string(),
            ));
        }

        if smoothing < T::zero() {
            return Err(InterpolateError::invalid_input(
                "smoothing parameter must be non-negative".to_string(),
            ));
        }

        // Get dimensions
        let n_points = x.nrows();
        let n_dims = x.ncols();

        // Need at least n_dims + 1 points for a unique solution (polynomial terms)
        if n_points < n_dims + 1 {
            return Err(InterpolateError::invalid_input(format!(
                "need at least {} points for {} dimensions",
                n_dims + 1,
                n_dims
            )));
        }

        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "thin-plate spline: points and values must be finite".to_string(),
            ));
        }
        if !smoothing.is_finite() {
            return Err(InterpolateError::invalid_input(
                "smoothing parameter must be finite".to_string(),
            ));
        }

        let poly_terms = 1 + n_dims;

        // Kernel matrix K + s I (n_points x n_points)
        let mut k = Array2::<T>::zeros((n_points, n_points));
        for i in 0..n_points {
            for j in 0..n_points {
                if i == j {
                    k[(i, j)] = smoothing; // phi(0) = 0, plus the smoothing
                } else {
                    let mut dist_sq = T::zero();
                    for d in 0..n_dims {
                        let diff = x[(i, d)] - x[(j, d)];
                        dist_sq += diff * diff;
                    }
                    k[(i, j)] = tps_kernel(dist_sq.sqrt());
                }
            }
        }

        // Polynomial matrix P = [1, x_1, ..., x_d]
        let mut p = Array2::<T>::zeros((n_points, poly_terms));
        for i in 0..n_points {
            p[(i, 0)] = T::one();
            for d in 0..n_dims {
                p[(i, d + 1)] = x[(i, d)];
            }
        }

        // Direct solve of [[K + sI, P], [P^T, 0]] [c; d] = [y; 0].  A failed solve is an error.
        let system = AugmentedSystem::assemble(&k.view(), &p.view())?;
        let (coeffs, poly_coeffs, condition) =
            system.solve_with_condition(y).map_err(|e| match e {
                InterpolateError::NumericalInstability { message } => {
                    InterpolateError::NumericalInstability {
                        message: format!("thin-plate spline system cannot be solved: {message}"),
                    }
                }
                other => other,
            })?;

        Ok(ThinPlateSpline {
            centers: x.to_owned(),
            values: y.to_owned(),
            coeffs,
            poly_coeffs,
            smoothing,
            basis_values: None,
            condition,
        })
    }

    /// Evaluate the thin-plate spline at given points
    ///
    /// # Arguments
    ///
    /// * `x` - Points at which to evaluate, shape (n_eval, n_dims)
    ///
    /// # Returns
    ///
    /// Array of interpolated values, shape (n_eval,)
    pub fn evaluate(&self, x: &ArrayView2<T>) -> InterpolateResult<Array1<T>> {
        // Validate input
        if x.ncols() != self.centers.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected {} dimensions, got {}",
                self.centers.ncols(),
                x.ncols()
            )));
        }

        let n_eval = x.nrows();
        let n_centers = self.centers.nrows();
        let n_dims = self.centers.ncols();

        // Allocate result array
        let mut result = Array1::zeros(n_eval);

        // For each evaluation point
        for i in 0..n_eval {
            // Compute the RBF contribution first
            for j in 0..n_centers {
                // Compute the distance
                let mut dist_sq = T::zero();
                for d in 0..n_dims {
                    let diff = x[(i, d)] - self.centers[(j, d)];
                    dist_sq += diff * diff;
                }

                // Apply the kernel and add the contribution
                let kernel_value = tps_kernel(dist_sq.sqrt());
                result[i] += self.coeffs[j] * kernel_value;
            }

            // Add the polynomial terms (affine transformation)
            result[i] += self.poly_coeffs[0]; // Constant term

            // Linear terms
            for d in 0..n_dims {
                result[i] += self.poly_coeffs[d + 1] * x[(i, d)];
            }
        }

        Ok(result)
    }

    /// Get a version of the interpolator with another smoothing parameter
    ///
    /// The spline is refitted to the **original data** (kept in the struct), not to the values
    /// of the current, possibly smoothed, spline: `with_smoothing(0.0)` of a spline created
    /// with `smoothing > 0` is the exact interpolant of the original data.
    ///
    /// # Arguments
    ///
    /// * `smoothing` - Smoothing parameter (0 = exact interpolation)
    ///
    /// # Returns
    ///
    /// A new `ThinPlateSpline` with the specified smoothing
    pub fn with_smoothing(&self, smoothing: T) -> InterpolateResult<Self> {
        if smoothing == self.smoothing {
            return Ok(self.clone());
        }
        ThinPlateSpline::new(&self.centers.view(), &self.values.view(), smoothing)
    }
}

/// Thin-plate spline kernel function `phi(r) = r^2 * ln(r)` (`phi(0) = 0`), in every dimension.
///
/// This is SciPy's `thin_plate_spline` kernel.  (Note `r^2 ln(r^2) = 2 r^2 ln(r)`: using that
/// form instead would double the kernel and halve the effect of `smoothing`.)
fn tps_kernel<T: Float + FromPrimitive>(r: T) -> T {
    if r == T::zero() {
        return T::zero();
    }
    let r_sq = r * r;
    if r_sq.is_zero() {
        // r^2 underflows: r^2 ln r is zero to working precision
        T::zero()
    } else {
        r_sq * r.ln()
    }
}

/// Create a thin-plate spline interpolator for scattered data
///
/// # Arguments
///
/// * `points` - Input coordinates of shape (n_points, n_dims)
/// * `values` - Target values of shape (n_points,)
/// * `smoothing` - Smoothing parameter (0 = exact interpolation)
///
/// # Returns
///
/// A new `ThinPlateSpline` interpolator
#[allow(dead_code)]
pub fn make_thinplate_interpolator<T>(
    points: &ArrayView2<T>,
    values: &ArrayView1<T>,
    smoothing: T,
) -> InterpolateResult<ThinPlateSpline<T>>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    ThinPlateSpline::new(points, values, smoothing)
}

#[cfg(test)]
mod tests {
    use super::*;

    use scirs2_core::ndarray::{array, Array2};

    #[test]
    fn test_thinplate_exact_fit() {
        // Create 2D scattered data
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
            .expect("Operation failed");

        // Function values: f(x,y) = x^2 + y^2
        let values = array![0.0, 1.0, 1.0, 2.0];

        let tps = ThinPlateSpline::new(&points.view(), &values.view(), 0.0);
        assert!(tps.is_ok());
        let tps = tps.expect("Operation failed");

        // Test that we can evaluate at the original points
        let result = tps.evaluate(&points.view());
        assert!(result.is_ok());
        let interpolated = result.expect("Operation failed");

        // Check exact fit at the data points
        for i in 0..values.len() {
            assert!(
                (interpolated[i] - values[i]).abs() < 1e-10,
                "ThinPlateSpline should fit exactly at point {}: {} vs {}",
                i,
                interpolated[i],
                values[i]
            );
        }
    }

    #[test]
    fn test_thinplate_smoothing() {
        // Create 2D scattered data with noise
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("Operation failed");

        // Function values with noise: f(x,y) = x^2 + y^2 + noise
        let values = array![0.0, 1.0, 1.0, 2.0, 0.6]; // 0.5 + 0.1 noise

        let tps_exact = ThinPlateSpline::new(&points.view(), &values.view(), 0.0);
        let tps_smooth = ThinPlateSpline::new(&points.view(), &values.view(), 0.1);

        assert!(tps_exact.is_ok());
        assert!(tps_smooth.is_ok());

        let tps_exact = tps_exact.expect("Operation failed");
        let tps_smooth = tps_smooth.expect("Operation failed");

        // Test evaluation at original points
        let _result_exact = tps_exact
            .evaluate(&points.view())
            .expect("Operation failed");
        let result_smooth = tps_smooth
            .evaluate(&points.view())
            .expect("Operation failed");

        // With smoothing, the fit shouldn't be exact, but should still be reasonable
        for i in 0..values.len() {
            assert!(
                (result_smooth[i] - values[i]).abs() < 0.5,
                "Smoothed TPS value at point {} should be close to original: {} vs {}",
                i,
                result_smooth[i],
                values[i]
            );
        }
    }

    #[test]
    fn test_kernel_is_r_squared_ln_r() {
        // documented kernel r^2 ln r (SciPy thin_plate_spline), not r^2 ln r^2 = 2 r^2 ln r
        let r = 3.0_f64;
        assert!((tps_kernel(r) - 9.0 * 3.0_f64.ln()).abs() < 1e-15);
        assert_eq!(tps_kernel(0.0_f64), 0.0);
    }

    #[test]
    fn test_with_smoothing_refits_the_original_data() {
        let points = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.2, 0.7],
        )
        .expect("shape");
        let values = array![0.0, 1.0, 1.0, 2.0, 0.6, 0.9];
        let smooth = ThinPlateSpline::new(&points.view(), &values.view(), 0.5).expect("smooth");
        let exact = smooth.with_smoothing(0.0).expect("refit");
        let direct = ThinPlateSpline::new(&points.view(), &values.view(), 0.0).expect("exact");
        let a = exact.evaluate(&points.view()).expect("eval");
        let b = direct.evaluate(&points.view()).expect("eval");
        for i in 0..values.len() {
            assert!((a[i] - b[i]).abs() < 1e-13);
            assert!((a[i] - values[i]).abs() < 1e-11);
        }
    }

    #[test]
    fn test_degenerate_configurations_are_errors() {
        // duplicate points
        let dup = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            .expect("shape");
        assert!(
            ThinPlateSpline::new(&dup.view(), &array![0.0, 1.0, 1.0, 0.0].view(), 0.0).is_err()
        );
        // all points on a line in 2-D
        let line = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
            .expect("shape");
        assert!(
            ThinPlateSpline::new(&line.view(), &array![0.0, 1.0, 2.0, 3.0].view(), 0.0).is_err()
        );
        // fewer points than polynomial terms
        let few = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.0, 1.0]).expect("shape");
        assert!(ThinPlateSpline::new(&few.view(), &array![0.0, 1.0].view(), 0.0).is_err());
    }

    #[test]
    fn test_small_coordinates_are_not_judged_singular() {
        // the same data at 1e-9 scale: only the units change
        let base = vec![0.0, 0.0, 1.0, 0.1, 0.2, 1.0, 1.1, 0.9, 0.5, 0.45];
        let scale = 1e-9;
        let unit = Array2::from_shape_vec((5, 2), base.clone()).expect("shape");
        let tiny = Array2::from_shape_vec((5, 2), base.iter().map(|v| v * scale).collect())
            .expect("shape");
        let values = array![0.0, 1.0, 1.5, 2.0, 0.9];
        let a = ThinPlateSpline::new(&unit.view(), &values.view(), 0.0).expect("unit");
        let b = ThinPlateSpline::new(&tiny.view(), &values.view(), 0.0).expect("tiny");
        let q_unit = Array2::from_shape_vec((1, 2), vec![0.3, 0.6]).expect("shape");
        let q_tiny = q_unit.mapv(|v| v * scale);
        let ya = a.evaluate(&q_unit.view()).expect("eval")[0];
        let yb = b.evaluate(&q_tiny.view()).expect("eval")[0];
        assert!((ya - yb).abs() < 1e-9 * ya.abs().max(1.0), "{ya} vs {yb}");
    }
}
