//! Radial basis function (RBF) interpolation
//!
//! This module provides RBF interpolation methods for scattered data.
//!
//! # The linear system
//!
//! For data `(x_i, y_i)`, `i = 1..n`, the interpolant is `f(x) = sum_j c_j phi(||x - x_j||)`
//! and the weights solve the dense `n x n` system `(K + mu I) c = y` with
//! `K_ij = phi(||x_i - x_j||)`.  `mu` is zero unless the caller asks for a regularized
//! (smoothing) interpolant with [`RBFInterpolator::new_with_regularization`]; no
//! regularization is ever added silently.  The system is solved directly by LU
//! factorization with partial pivoting (the kernels with `phi(0) = 0` give a zero diagonal
//! and an indefinite matrix, so Cholesky is not applicable) followed by iterative
//! refinement.  A numerically singular matrix (a pivot at rounding level relative to the
//! matrix, `|u_kk| <= n * eps * max|K|`) is an error that says what to do about it.
//!
//! No polynomial term is used: kernels that are only conditionally positive definite
//! (thin plate spline, linear, cubic, quintic) give a nonsingular matrix for distinct
//! points in general, but the interpolant then does not reproduce polynomials; use
//! [`ThinPlateSpline`](crate::advanced::thinplate::ThinPlateSpline) or
//! [`PolyharmonicSpline`](crate::polyharmonic::PolyharmonicSpline) for that.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability::{assess_matrix_condition, ConditionReport};
use crate::numerical_stability_modules::dense::LuFactorization;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::AddAssign;

/// RBF kernel functions
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RBFKernel {
    /// Gaussian kernel: exp(-r²/ε²)
    Gaussian,
    /// Multiquadric kernel: sqrt(r² + ε²)
    Multiquadric,
    /// Inverse multiquadric kernel: 1/sqrt(r² + ε²)
    InverseMultiquadric,
    /// Thin plate spline kernel: r²log(r)
    ThinPlateSpline,
    /// Linear kernel: r
    Linear,
    /// Cubic kernel: r³
    Cubic,
    /// Quintic kernel: r⁵
    Quintic,
}

/// RBF interpolator for scattered data
///
/// This interpolator uses radial basis functions to interpolate values at
/// arbitrary points based on a set of known sample points.
///
/// The interpolation matrix is assessed during construction (see
/// [`condition_report`](Self::condition_report)); the system `(K + mu I) c = y` is solved by
/// pivoted LU (see the module documentation) and a numerically singular matrix is an error.
#[derive(Debug, Clone)]
pub struct RBFInterpolator<
    F: Float + Display + FromPrimitive + Debug + AddAssign + std::ops::SubAssign,
> {
    /// Coordinates of sample points
    points: Array2<F>,
    /// Values at the sample points
    values: Array1<F>,
    /// Coefficients for the RBF interpolation
    coefficients: Array1<F>,
    /// RBF kernel function to use
    kernel: RBFKernel,
    /// Shape parameter for the kernel
    epsilon: F,
    /// Explicit diagonal regularization `mu` (0 for plain interpolation)
    regularization: F,
    /// Condition assessment of the RBF matrix
    condition_report: Option<ConditionReport<F>>,
}

impl<
        F: Float
            + FromPrimitive
            + Debug
            + Display
            + AddAssign
            + std::ops::SubAssign
            + std::ops::MulAssign
            + std::ops::DivAssign
            + std::fmt::LowerExp
            + Send
            + Sync
            + 'static,
    > RBFInterpolator<F>
{
    /// Create a new RBF interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of sample points
    /// * `values` - Values at the sample points
    /// * `kernel` - RBF kernel function to use
    /// * `epsilon` - Shape parameter for the kernel
    ///
    /// # Returns
    ///
    /// A new `RBFInterpolator` object
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// // Create 2D points
    /// let points = Array2::from_shape_vec((5, 2), vec![
    ///     0.0f64, 0.0,
    ///     1.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 1.0,
    ///     0.5, 0.5
    /// ]).expect("Operation failed");
    ///
    /// // Create values at those points (z = x² + y²)
    /// let values = array![0.0f64, 1.0, 1.0, 2.0, 0.5];
    ///
    /// // Create an RBF interpolator with a Gaussian kernel
    /// let interp = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0).expect("Operation failed");
    ///
    /// // Interpolate at a new point
    /// let test_point = Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Operation failed");
    /// let result = interp.interpolate(&test_point.view()).expect("Operation failed");
    /// println!("Interpolated value at (0.25, 0.25): {}", result[0]);
    /// ```
    pub fn new(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        kernel: RBFKernel,
        epsilon: F,
    ) -> InterpolateResult<Self> {
        Self::new_impl(points, values, kernel, epsilon, false, F::zero())
    }

    /// Create a regularized (smoothing) RBF interpolator
    ///
    /// Solves `(K + mu I) c = y` with the explicit diagonal regularization
    /// `regularization = mu >= 0`; `mu = 0` is plain interpolation (same as
    /// [`new`](Self::new)).  With `mu > 0` the interpolant does not pass through the data
    /// exactly.  This is the only way to obtain a regularized system: the plain constructors
    /// never add a ridge, and a numerically singular matrix is reported as an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    /// let values = array![0.0, 1.0, 1.0, 2.0];
    /// let smooth = RBFInterpolator::new_with_regularization(
    ///     &points.view(), &values.view(), RBFKernel::Gaussian, 1.0, 0.1,
    /// ).expect("construction");
    /// let fitted = smooth.interpolate(&points.view()).expect("evaluation");
    /// // smoothed: close to, but not exactly at, the data
    /// assert!((fitted[3] - 2.0_f64).abs() > 1e-6);
    /// ```
    pub fn new_with_regularization(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        kernel: RBFKernel,
        epsilon: F,
        regularization: F,
    ) -> InterpolateResult<Self> {
        Self::new_impl(points, values, kernel, epsilon, false, regularization)
    }

    /// Create a new RBF interpolator with parallel matrix construction
    ///
    /// This method uses parallel computation to build the RBF matrix, which can provide
    /// significant speedup for large datasets. The matrix construction is the most
    /// computationally expensive part of RBF interpolation setup.
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of sample points
    /// * `values` - Values at the sample points
    /// * `kernel` - RBF kernel function to use
    /// * `epsilon` - Shape parameter for the kernel
    /// * `workers` - Accepted for API compatibility only and **ignored**: the matrix is built
    ///   on the global worker pool managed by `scirs2-core` (whose size is configured
    ///   globally, not per call), whatever value is passed here
    ///
    /// # Returns
    ///
    /// A new `RBFInterpolator` object
    ///
    /// # Performance
    ///
    /// Parallel construction is most beneficial for datasets with more than ~100 points.
    /// For smaller datasets, the overhead of parallel processing may outweigh the benefits.
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// // Create 2D points
    /// let points = Array2::from_shape_vec((5, 2), vec![
    ///     0.0f64, 0.0,
    ///     1.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 1.0,
    ///     0.5, 0.5
    /// ]).expect("Operation failed");
    ///
    /// // Create values at those points (z = x² + y²)
    /// let values = array![0.0f64, 1.0, 1.0, 2.0, 0.5];
    ///
    /// // Create an RBF interpolator with parallel matrix construction
    /// // Use 0 workers for automatic detection
    /// let interp = RBFInterpolator::new_parallel(&points.view(), &values.view(),
    ///                                          RBFKernel::Gaussian, 1.0, 0).expect("Operation failed");
    ///
    /// // Interpolate at a new point
    /// let test_point = Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Operation failed");
    /// let result = interp.interpolate(&test_point.view()).expect("Operation failed");
    /// println!("Interpolated value at (0.25, 0.25): {}", result[0]);
    /// ```
    pub fn new_parallel(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        kernel: RBFKernel,
        epsilon: F,
        workers: usize,
    ) -> InterpolateResult<Self> {
        let _ = workers; // documented as ignored: the pool size is global
        Self::new_impl(points, values, kernel, epsilon, true, F::zero())
    }

    /// Internal implementation for both serial and parallel constructors
    fn new_impl(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        kernel: RBFKernel,
        epsilon: F,
        use_parallel: bool,
        regularization: F,
    ) -> InterpolateResult<Self> {
        // Check inputs
        if points.shape()[0] != values.len() {
            return Err(InterpolateError::shape_mismatch(
                format!(
                    "points.shape()[0] = {} to match values.len()",
                    points.shape()[0]
                ),
                format!("values.len() = {}", values.len()),
                "RBF interpolator input data",
            ));
        }

        if points.shape()[0] == 0 {
            return Err(InterpolateError::InsufficientData(
                "RBF interpolation needs at least one data point".to_string(),
            ));
        }

        if points.iter().chain(values.iter()).any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "RBF interpolation: points and values must be finite".to_string(),
            ));
        }

        if !(epsilon > F::zero() && epsilon.is_finite()) {
            return Err(InterpolateError::invalid_parameter_with_suggestion(
                "epsilon",
                epsilon,
                "RBF interpolation",
                "must be positive (typical range: 0.1 to 10.0 based on data scale, try computing mean distance between data points or start with 1.0)"
            ));
        }

        if !(regularization >= F::zero() && regularization.is_finite()) {
            return Err(InterpolateError::invalid_parameter_with_suggestion(
                "regularization",
                regularization,
                "RBF interpolation",
                "must be finite and non-negative (0 for plain interpolation)",
            ));
        }

        let n_points = points.shape()[0];

        // Check for duplicate points (relative to the extent of the data, so that the test
        // does not depend on the units of the coordinates)
        let coordinate_scale = points
            .iter()
            .fold(F::zero(), |m, v| m.max(v.abs()))
            .max(F::min_positive_value());
        let duplicate_tolerance =
            F::from_f64(1e-14).unwrap_or_else(|| F::epsilon()) * coordinate_scale;
        for i in 0..n_points {
            for j in (i + 1)..n_points {
                let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                let dist = Self::distance(&point_i, &point_j);
                if dist <= duplicate_tolerance {
                    return Err(InterpolateError::invalid_input(format!(
                        "Duplicate points detected at indices {} and {} (distance: {:?}). \
                             RBF interpolation requires all points to be distinct.",
                        i, j, dist
                    )));
                }
            }
        }

        let a_matrix = if use_parallel {
            Self::build_rbf_matrix_parallel(points, n_points, kernel, epsilon)?
        } else {
            Self::build_rbf_matrix_sequential(points, n_points, kernel, epsilon)
        };

        Self::finalize_construction(points, values, a_matrix, kernel, epsilon, regularization)
    }

    /// Build RBF matrix using sequential computation
    fn build_rbf_matrix_sequential(
        points: &ArrayView2<F>,
        n_points: usize,
        kernel: RBFKernel,
        epsilon: F,
    ) -> Array2<F> {
        // Build the interpolation matrix A where A[i,j] = kernel(||x_i - x_j||)
        let mut a_matrix = Array2::<F>::zeros((n_points, n_points));

        for i in 0..n_points {
            for j in 0..n_points {
                let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);

                let r = Self::distance(&point_i, &point_j);
                a_matrix[[i, j]] = Self::rbf_kernel(r, epsilon, kernel);
            }
        }

        a_matrix
    }

    /// Build RBF matrix using parallel computation
    fn build_rbf_matrix_parallel(
        points: &ArrayView2<F>,
        n_points: usize,
        kernel: RBFKernel,
        epsilon: F,
    ) -> InterpolateResult<Array2<F>> {
        // Build the interpolation matrix A where A[i,j] = kernel(||x_i - x_j||)
        // Use parallel processing for matrix construction
        use scirs2_core::parallel_ops::*;
        let matrix_data: Vec<F> = (0..n_points * n_points)
            .into_par_iter()
            .map(|idx| {
                let i = idx / n_points;
                let j = idx % n_points;

                let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);

                let r = Self::distance(&point_i, &point_j);
                Self::rbf_kernel(r, epsilon, kernel)
            })
            .collect();

        Array2::from_shape_vec((n_points, n_points), matrix_data).map_err(|e| {
            InterpolateError::ComputationError(format!("Failed to construct RBF matrix: {e}"))
        })
    }

    /// Complete the RBF interpolator construction after the matrix is built:
    /// add the explicit regularization, factorize, solve.
    fn finalize_construction(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        mut a_matrix: Array2<F>,
        kernel: RBFKernel,
        epsilon: F,
        regularization: F,
    ) -> InterpolateResult<Self> {
        let n_points = points.shape()[0];

        if regularization > F::zero() {
            for i in 0..n_points {
                a_matrix[[i, i]] += regularization;
            }
        }

        // Direct solve of the (indefinite, in general) symmetric system: pivoted LU followed by
        // iterative refinement.  A numerically singular matrix is an error.
        let lu = LuFactorization::factor(&a_matrix.view())?;
        let coefficients = lu.solve_refined(&a_matrix.view(), values, 3)?;

        // A true statement about the matrix that was solved
        let condition_report = assess_matrix_condition(&a_matrix.view()).ok();

        Ok(RBFInterpolator {
            points: points.to_owned(),
            values: values.to_owned(),
            coefficients,
            kernel,
            epsilon,
            regularization,
            condition_report,
        })
    }

    /// Calculate the Euclidean distance between two points
    fn distance(p1: &ArrayView1<F>, p2: &ArrayView1<F>) -> F {
        let mut sum_sq = F::zero();
        for (&x1, &x2) in p1.iter().zip(p2.iter()) {
            let diff = x1 - x2;
            sum_sq += diff * diff;
        }
        sum_sq.sqrt()
    }

    /// Evaluate the RBF kernel function
    fn rbf_kernel(r: F, epsilon: F, kernel: RBFKernel) -> F {
        let eps2 = epsilon * epsilon;
        let r2 = r * r;

        match kernel {
            RBFKernel::Gaussian => (-r2 / eps2).exp(),
            RBFKernel::Multiquadric => (r2 + eps2).sqrt(),
            RBFKernel::InverseMultiquadric => F::one() / (r2 + eps2).sqrt(),
            RBFKernel::ThinPlateSpline => {
                if r == F::zero() {
                    return F::zero();
                }

                r2 * r.ln()
            }
            RBFKernel::Linear => r,
            RBFKernel::Cubic => r * r * r,
            RBFKernel::Quintic => r * r * r * r * r,
        }
    }

    /// Interpolate at new points using the trained RBF model.
    ///
    /// Evaluates the radial basis function at each query point by computing:
    /// f(x) = Σᵢ wᵢ φ(||x - xᵢ||)
    /// where wᵢ are the computed weights and φ is the chosen kernel function.
    ///
    /// # Arguments
    ///
    /// * `query_points` - Points at which to interpolate as (n_queries, n_dims) array
    ///
    /// # Returns
    ///
    /// Array of interpolated values with length n_queries
    ///
    /// # Errors
    ///
    /// * `ValueError` - If query points have different dimension than training points
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// // Training data: function z = x² + y²
    /// let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    /// let values = array![0.0, 1.0, 1.0, 2.0];
    ///
    /// // Create interpolator
    /// let interp = RBFInterpolator::new(&points.view(), &values.view(),
    ///                                   RBFKernel::Gaussian, 1.0)?;
    ///
    /// // Interpolate at new points
    /// let query_points = array![[0.5, 0.5], [0.25, 0.75]];
    /// let result = interp.interpolate(&query_points.view())?;
    ///
    /// println!("Interpolated values: {:?}", result);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Performance
    ///
    /// - Time complexity: O(n_queries × n_training_points)
    /// - Memory complexity: O(n_queries)
    /// - For repeated evaluations, consider caching distance computations
    pub fn interpolate(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if querypoints.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::invalid_input(
                "query _points must have the same dimension as sample _points".to_string(),
            ));
        }

        let n_query = querypoints.shape()[0];
        let n_points = self.points.shape()[0];
        let mut result = Array1::zeros(n_query);

        for i in 0..n_query {
            let mut sum = F::zero();
            let query_point = querypoints.slice(scirs2_core::ndarray::s![i, ..]);

            for j in 0..n_points {
                let sample_point = self.points.slice(scirs2_core::ndarray::s![j, ..]);
                let r = Self::distance(&query_point, &sample_point);
                let rbf_value = Self::rbf_kernel(r, self.epsilon, self.kernel);
                sum += self.coefficients[j] * rbf_value;
            }

            result[i] = sum;
        }

        Ok(result)
    }

    /// Get the RBF kernel type
    pub fn kernel(&self) -> RBFKernel {
        self.kernel
    }

    /// Get the epsilon parameter
    pub fn epsilon(&self) -> F {
        self.epsilon
    }

    /// Get the RBF coefficients
    pub fn coefficients(&self) -> &Array1<F> {
        &self.coefficients
    }

    /// The sample points the interpolator was fitted to (`n x d`; empty before `fit`)
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// The sample values the interpolator was fitted to (empty before `fit`)
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// The explicit diagonal regularization `mu` of the fitted system (0 for plain
    /// interpolation)
    pub fn regularization(&self) -> F {
        self.regularization
    }

    /// Get the numerical condition report for the RBF matrix
    ///
    /// This provides information about the numerical stability of the
    /// interpolation matrix, including condition number and stability level.
    ///
    /// # Returns
    ///
    /// * `Some(ConditionReport)` - If condition assessment was successful
    /// * `None` - If condition assessment failed or was not performed
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::Array2;
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    /// use scirs2_interpolate::numerical_stability::StabilityLevel;
    ///
    /// // Create interpolator (example data)
    /// let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).expect("Operation failed");
    /// let values = scirs2_core::ndarray::array![0.0, 1.0, 1.0];
    /// let interp = RBFInterpolator::new(&points.view(), &values.view(),
    ///                                   RBFKernel::Gaussian, 1.0).expect("Operation failed");
    ///
    /// // Check numerical stability
    /// if let Some(report) = interp.condition_report() {
    ///     match report.stability_level {
    ///         StabilityLevel::Excellent | StabilityLevel::Good => {
    ///             println!("Interpolation is numerically stable");
    ///         }
    ///         StabilityLevel::Marginal | StabilityLevel::Poor => {
    ///             println!("Warning: Numerical instability detected");
    ///             println!("Condition number: {:.2e}", report.condition_number);
    ///         }
    ///     }
    /// }
    /// ```
    pub fn condition_report(&self) -> Option<&ConditionReport<F>> {
        self.condition_report.as_ref()
    }

    /// Check if the RBF interpolation matrix is well-conditioned
    ///
    /// # Returns
    ///
    /// * `Some(true)` - Matrix is well-conditioned (reliable results expected)
    /// * `Some(false)` - Matrix is poorly conditioned (results may be unreliable)  
    /// * `None` - Condition assessment was not performed or failed
    pub fn is_well_conditioned(&self) -> Option<bool> {
        self.condition_report
            .as_ref()
            .map(|report| report.is_well_conditioned)
    }

    /// Create a new RBF interpolator without training data (two-phase initialization)
    ///
    /// This constructor creates an uninitialized interpolator that must be fitted
    /// using the `fit()` method before it can be used for prediction.
    ///
    /// # Arguments
    ///
    /// * `kernel` - RBF kernel function to use
    /// * `epsilon` - Shape parameter for the kernel
    ///
    /// # Returns
    ///
    /// A new uninitialized `RBFInterpolator` object
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    /// let mut rbf = RBFInterpolator::new_unfitted(RBFKernel::Gaussian, 1.0f64);
    /// // Use rbf.fit() to train the interpolator before prediction
    /// ```
    pub fn new_unfitted(kernel: RBFKernel, epsilon: F) -> Self {
        Self {
            points: Array2::zeros((0, 0)),
            values: Array1::zeros(0),
            coefficients: Array1::zeros(0),
            kernel,
            epsilon,
            regularization: F::zero(),
            condition_report: None,
        }
    }

    /// Fit the RBF interpolator to training data
    ///
    /// This method trains the interpolator on the provided points and values.
    /// After fitting, the interpolator can be used for prediction.
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of sample points
    /// * `values` - Values at the sample points
    ///
    /// # Returns
    ///
    /// Result indicating success or failure
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// let mut rbf = RBFInterpolator::new_unfitted(RBFKernel::Gaussian, 1.0f64);
    ///
    /// let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).expect("Operation failed");
    /// let values = array![0.0, 1.0, 1.0];
    ///
    /// rbf.fit(&points.view(), &values.view()).expect("Operation failed");
    /// ```
    pub fn fit(&mut self, points: &ArrayView2<F>, values: &ArrayView1<F>) -> InterpolateResult<()> {
        // Create a new interpolator with the provided data
        let fitted = Self::new_impl(
            points,
            values,
            self.kernel,
            self.epsilon,
            false,
            self.regularization,
        )?;

        // Update our internal state
        self.points = fitted.points;
        self.values = fitted.values;
        self.coefficients = fitted.coefficients;
        self.condition_report = fitted.condition_report;

        Ok(())
    }

    /// Predict values at new points
    ///
    /// This method interpolates values at the provided query points using the
    /// fitted RBF interpolator.
    ///
    /// # Arguments
    ///
    /// * `query_points` - Points at which to interpolate values
    ///
    /// # Returns
    ///
    /// Interpolated values at the query points
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
    ///
    /// let mut rbf = RBFInterpolator::new_unfitted(RBFKernel::Gaussian, 1.0f64);
    ///
    /// let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).expect("Operation failed");
    /// let values = array![0.0, 1.0, 1.0];
    ///
    /// rbf.fit(&points.view(), &values.view()).expect("Operation failed");
    ///
    /// let query_points = Array2::from_shape_vec((1, 2), vec![0.5, 0.5]).expect("Operation failed");
    /// let result = rbf.predict(&query_points.view()).expect("Operation failed");
    /// ```
    pub fn predict(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check if the interpolator has been fitted
        if self.points.is_empty() {
            return Err(InterpolateError::shape_mismatch(
                "Interpolator must be fitted before prediction".to_string(),
                "Call fit() method first".to_string(),
                "RBF interpolator prediction",
            ));
        }

        // Use the existing interpolate method
        self.interpolate(querypoints)
    }

    /// Evaluate the RBF interpolator at given points
    ///
    /// This is an alias for the `interpolate` method to maintain API compatibility
    /// with existing code that expects an `evaluate` method.
    ///
    /// # Arguments
    ///
    /// * `query_points` - Points at which to evaluate the interpolator (n_points × n_dimensions)
    ///
    /// # Returns
    ///
    /// Interpolated values at the query points
    pub fn evaluate(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        self.interpolate(querypoints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_rbf_interpolator_2d() {
        // Create 2D points
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("Operation failed");

        // Create values at those points (z = x² + y²)
        let values = array![0.0, 1.0, 1.0, 2.0, 0.5];

        // Create RBF interpolators with different kernels
        let interp_gaussian =
            RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0)
                .expect("Operation failed");

        let interp_multiquadric =
            RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Multiquadric, 1.0)
                .expect("Operation failed");

        // Test interpolation at the sample points
        // The interpolator should exactly reproduce the sample values
        let result_gaussian = interp_gaussian
            .interpolate(&points.view())
            .expect("Operation failed");
        let result_multiquadric = interp_multiquadric
            .interpolate(&points.view())
            .expect("Operation failed");

        for i in 0..values.len() {
            // the system is solved directly: the data are reproduced to rounding level
            assert!((result_gaussian[i] - values[i]).abs() < 1e-11);
            assert!((result_multiquadric[i] - values[i]).abs() < 1e-11);
        }

        // Test interpolation at a new point
        let test_point =
            Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Operation failed");
        let result_gaussian = interp_gaussian
            .interpolate(&test_point.view())
            .expect("Operation failed");
        let result_multiquadric = interp_multiquadric
            .interpolate(&test_point.view())
            .expect("Operation failed");

        // The result should be close to x² + y² = 0.25² + 0.25² = 0.125
        // But we allow some tolerance as RBF isn't designed to exactly reproduce polynomials
        assert!((result_gaussian[0] - 0.125).abs() < 0.2);
        assert!((result_multiquadric[0] - 0.125).abs() < 0.2);
    }

    #[test]
    fn test_rbf_kernels() {
        // Test different kernel functions
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::Gaussian),
            1.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::Multiquadric),
            1.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::InverseMultiquadric),
            1.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::ThinPlateSpline),
            0.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::Linear),
            0.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::Cubic),
            0.0
        );
        assert_eq!(
            RBFInterpolator::<f64>::rbf_kernel(0.0, 1.0, RBFKernel::Quintic),
            0.0
        );

        // Test at r = 1.0
        assert!(
            (RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::Gaussian) - 0.36787944).abs()
                < 1e-7
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::Multiquadric),
            2.0f64.sqrt(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::InverseMultiquadric),
            1.0 / 2.0f64.sqrt(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::ThinPlateSpline),
            0.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::Linear),
            1.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::Cubic),
            1.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            RBFInterpolator::<f64>::rbf_kernel(1.0, 1.0, RBFKernel::Quintic),
            1.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_rbf_interpolator_3d() {
        // Create 3D points
        let points = Array2::from_shape_vec(
            (4, 3),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .expect("Operation failed");

        // Create values at those points (w = x + y + z)
        let values = array![0.0, 1.0, 1.0, 1.0];

        // Create RBF interpolator
        let interp =
            RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Multiquadric, 1.0)
                .expect("Operation failed");

        // Test interpolation at a new point
        let test_point =
            Array2::from_shape_vec((1, 3), vec![0.5, 0.5, 0.5]).expect("Operation failed");
        let result = interp
            .interpolate(&test_point.view())
            .expect("Operation failed");

        // The result should be close to x + y + z = 0.5 + 0.5 + 0.5 = 1.5
        // Not a polynomial-reproducing interpolant (no polynomial term), so only the order of
        // magnitude is meaningful away from the data; the data themselves are reproduced:
        assert!(result[0].is_finite() && result[0] > 0.0 && result[0] < 3.0);
        let at_data = interp
            .interpolate(&points.view())
            .expect("Operation failed");
        for i in 0..values.len() {
            assert!((at_data[i] - values[i]).abs() < 1e-11);
        }
    }

    #[test]
    fn test_rbf_interpolator_parallel() {
        // Create 2D points
        let points = Array2::from_shape_vec(
            (8, 2),
            vec![
                0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.75, 0.75, 0.25,
                0.75,
            ],
        )
        .expect("Operation failed");

        // Create values at those points (z = x² + y²)
        let values = array![0.0, 1.0, 1.0, 2.0, 0.5, 0.125, 1.125, 0.625];

        // Create RBF interpolators with serial and parallel construction
        let interp_serial =
            RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0)
                .expect("Operation failed");

        let interp_parallel = RBFInterpolator::new_parallel(
            &points.view(),
            &values.view(),
            RBFKernel::Gaussian,
            1.0,
            2,
        )
        .expect("Operation failed");

        // Test interpolation at the same point with both methods
        let test_point = Array2::from_shape_vec((1, 2), vec![0.3, 0.7]).expect("Operation failed");
        let result_serial = interp_serial
            .interpolate(&test_point.view())
            .expect("Operation failed");
        let result_parallel = interp_parallel
            .interpolate(&test_point.view())
            .expect("Operation failed");

        // Results should be very close (allowing for small numerical differences)
        assert!((result_serial[0] - result_parallel[0]).abs() < 1e-10);

        // Test with automatic worker detection
        let interp_auto = RBFInterpolator::new_parallel(
            &points.view(),
            &values.view(),
            RBFKernel::Gaussian,
            1.0,
            0,
        )
        .expect("Operation failed");
        let result_auto = interp_auto
            .interpolate(&test_point.view())
            .expect("Operation failed");

        // Results should be very close
        assert!((result_serial[0] - result_auto[0]).abs() < 1e-10);
    }

    #[test]
    fn test_rbf_interpolator_parallel_different_kernels() {
        // Create 2D points
        let points = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.75],
        )
        .expect("Operation failed");

        // Create values at those points
        let values = array![0.0, 1.0, 1.0, 2.0, 0.5, 0.625];

        // Test different kernels with parallel construction
        let kernels = [
            RBFKernel::Gaussian,
            RBFKernel::Multiquadric,
            RBFKernel::InverseMultiquadric,
            RBFKernel::Linear,
        ];

        for kernel in kernels.iter() {
            let interp_serial = RBFInterpolator::new(&points.view(), &values.view(), *kernel, 1.0)
                .expect("Operation failed");

            let interp_parallel =
                RBFInterpolator::new_parallel(&points.view(), &values.view(), *kernel, 1.0, 4)
                    .expect("Operation failed");

            // Test interpolation at a new point
            let test_point =
                Array2::from_shape_vec((1, 2), vec![0.6, 0.4]).expect("Operation failed");
            let result_serial = interp_serial
                .interpolate(&test_point.view())
                .expect("Operation failed");
            let result_parallel = interp_parallel
                .interpolate(&test_point.view())
                .expect("Operation failed");

            // Results should be very close (allowing for small numerical differences)
            assert!(
                (result_serial[0] - result_parallel[0]).abs() < 1e-10,
                "Kernel {:?} failed: serial={}, parallel={}",
                kernel,
                result_serial[0],
                result_parallel[0]
            );
        }
    }

    #[test]
    fn test_interpolant_reproduces_its_data_to_rounding_level() {
        let points = array![[0.1, 0.2], [0.9, 0.1], [0.4, 0.8], [0.7, 0.6], [0.5, 0.3]];
        let values = array![1.0, 2.0, -1.0, 0.5, 3.0];
        for kernel in [
            RBFKernel::Gaussian,
            RBFKernel::Multiquadric,
            RBFKernel::InverseMultiquadric,
            RBFKernel::ThinPlateSpline,
            RBFKernel::Linear,
            RBFKernel::Cubic,
            RBFKernel::Quintic,
        ] {
            let interp = RBFInterpolator::new(&points.view(), &values.view(), kernel, 1.0)
                .expect("construction");
            let at_data = interp.interpolate(&points.view()).expect("evaluation");
            for i in 0..values.len() {
                assert!(
                    (at_data[i] - values[i]).abs() < 1e-11,
                    "{kernel:?}: {} vs {}",
                    at_data[i],
                    values[i]
                );
            }
        }
    }

    #[test]
    fn test_condition_report_is_a_true_statement_about_the_matrix() {
        // Gaussian, eps = 1, two points at distance 1: K = [[1, e^-1], [e^-1, 1]], whose
        // singular values are 1 +- e^-1, condition number (1 + e^-1) / (1 - e^-1)
        let points = array![[0.0], [1.0]];
        let values = array![0.0, 1.0];
        let interp = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0)
            .expect("construction");
        let report = interp.condition_report().expect("report");
        let e = (-1.0f64).exp();
        let want = (1.0 + e) / (1.0 - e);
        assert!((report.condition_number / want - 1.0).abs() < 1e-14);
        assert_eq!(report.diagnostics.is_positive_definite, Some(true));
        // thin plate: K has a zero diagonal -> symmetric but indefinite
        let tps = RBFInterpolator::new(
            &array![[0.0], [2.0], [5.0]].view(),
            &array![0.0, 1.0, 2.0].view(),
            RBFKernel::ThinPlateSpline,
            1.0,
        )
        .expect("construction");
        let report = tps.condition_report().expect("report");
        assert_eq!(report.diagnostics.is_positive_definite, Some(false));
    }

    #[test]
    fn test_numerically_singular_matrix_is_an_error_not_a_ridge() {
        // 24 equispaced points with a Gaussian of width 4: condition number far beyond 1/eps
        let n = 24;
        let points = Array2::from_shape_fn((n, 1), |(i, _)| i as f64 / (n - 1) as f64);
        let values = Array1::from_shape_fn(n, |i| (i as f64).sin());
        let err = RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 4.0)
            .expect_err("must not be silently regularized");
        let message = format!("{err}");
        assert!(message.contains("numerically singular"), "{message}");
        assert!(
            message.contains("regulariz"),
            "message must say what to do: {message}"
        );
        // the explicit regularization the message points to works
        let smooth = RBFInterpolator::new_with_regularization(
            &points.view(),
            &values.view(),
            RBFKernel::Gaussian,
            4.0,
            1e-6,
        )
        .expect("explicit regularization");
        assert_eq!(smooth.regularization(), 1e-6);
    }

    #[test]
    fn test_duplicate_points_and_bad_parameters_are_errors() {
        let points = array![[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]];
        let values = array![0.0, 1.0, 2.0];
        assert!(
            RBFInterpolator::new(&points.view(), &values.view(), RBFKernel::Gaussian, 1.0).is_err()
        );
        let ok_points = array![[0.0, 0.0], [1.0, 1.0]];
        let ok_values = array![0.0, 1.0];
        assert!(RBFInterpolator::new(
            &ok_points.view(),
            &ok_values.view(),
            RBFKernel::Gaussian,
            -1.0
        )
        .is_err());
        assert!(RBFInterpolator::new_with_regularization(
            &ok_points.view(),
            &ok_values.view(),
            RBFKernel::Gaussian,
            1.0,
            -1e-3
        )
        .is_err());
    }

    #[test]
    fn test_workers_argument_is_ignored() {
        let points = array![[0.1, 0.2], [0.9, 0.1], [0.4, 0.8], [0.7, 0.6]];
        let values = array![1.0, 2.0, -1.0, 0.5];
        let a =
            RBFInterpolator::new_parallel(&points.view(), &values.view(), RBFKernel::Cubic, 1.0, 1)
                .expect("construction");
        let b = RBFInterpolator::new_parallel(
            &points.view(),
            &values.view(),
            RBFKernel::Cubic,
            1.0,
            64,
        )
        .expect("construction");
        assert_eq!(a.coefficients(), b.coefficients());
    }
}
