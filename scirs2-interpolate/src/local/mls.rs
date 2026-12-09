//! Moving Least Squares Interpolation
//!
//! This module provides an implementation of Moving Least Squares (MLS) interpolation,
//! which is particularly useful for scattered data with potentially noisy values.
//! MLS creates a smooth approximation function by fitting local polynomials at each
//! evaluation point using weighted least squares where closer points have higher weights.
//!
//! The technique is popular in computer graphics, mesh processing, and scientific computing
//! for its ability to handle irregularly spaced data and provide smooth results.
//!
//! The local fit is shared with local polynomial regression and the parallel models
//! (see `crate::local::core` for the exact definition): the value at `x` is the intercept of the
//! weighted least-squares polynomial in the scaled coordinates `(x_i - x) / h`, solved by Householder
//! QR; a rank deficient local system is an error.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;
use std::marker::PhantomData;

use super::core::{local_polynomial_value, neighbours, validate_problem};
use crate::error::{InterpolateError, InterpolateResult};

/// Weight function types for MLS
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightFunction {
    /// Gaussian weight: w(r) = exp(-r²/h²)
    Gaussian,

    /// Wendland C2 compactly supported function
    /// w(r) = (1-r/h)⁴(4r/h+1) for r < h, 0 otherwise
    WendlandC2,

    /// Inverse distance: w = 1/(ε + (r/h)²) with the dimensionless ε (default 1e-10, part of the
    /// weight definition: it bounds the weight of a point at the query)
    InverseDistance,

    /// Cubic B-spline kernel with compact support `h` (with `s = r/h`):
    /// w = 2/3 - 4s² + 4s³ for s <= 1/2,
    /// w = 4(1 - s)³/3 for 1/2 < s < 1,
    /// w = 0 for s >= 1
    /// (continuous, positive inside the support; the earlier documented formula
    /// `2/3 - 9s² + 19s³` / `(2 - 3s)³/3` was discontinuous and negative, and is not used)
    CubicSpline,
}

/// Polynomial basis types for the local approximation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PolynomialBasis {
    /// Constant basis: `[1]`
    Constant,

    /// Linear basis: [1, x, y, ...]
    Linear,

    /// Quadratic basis: [1, x, y, ..., x², xy, y², ...]
    Quadratic,
}

/// Moving Least Squares interpolator for scattered data
///
/// This interpolator uses a weighted least squares fit at each evaluation point,
/// where the weights depend on the distance from the evaluation point to the data points.
/// The result is a smooth function that approximates the data points.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "linalg")]
/// # {
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::local::mls::{MovingLeastSquares, WeightFunction, PolynomialBasis};
///
/// // Create some 2D scattered data
/// let points = Array2::from_shape_vec((5, 2), vec![
///     0.0, 0.0,
///     1.0, 0.0,
///     0.0, 1.0,
///     1.0, 1.0,
///     0.5, 0.5,
/// ]).expect("Operation failed");
/// let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 1.5]);
///
/// // Create MLS interpolator (simplified configuration for test)
/// let mls = MovingLeastSquares::<f64>::new(
///     points,
///     values,
///     WeightFunction::Gaussian,
///     PolynomialBasis::Constant, // Using constant basis to avoid linalg feature requirement
///     0.5, // bandwidth parameter
/// ).expect("Operation failed");
///
/// // Evaluate at a new point
/// let query = Array1::from_vec(vec![0.25, 0.25]);
/// let result = mls.evaluate(&query.view()).expect("Operation failed");
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MovingLeastSquares<F>
where
    F: Float + FromPrimitive + Debug + 'static + std::cmp::PartialOrd,
{
    /// Points coordinates (input locations)
    points: Array2<F>,

    /// Values at points
    values: Array1<F>,

    /// Weight function to use
    weight_fn: WeightFunction,

    /// Polynomial basis to use
    basis: PolynomialBasis,

    /// Bandwidth parameter (h)
    bandwidth: F,

    /// Small value to add to denominators to avoid division by zero
    epsilon: F,

    /// Maximum number of points to use (for efficiency)
    max_points: Option<usize>,

    /// Marker for generic type parameter
    _phantom: PhantomData<F>,
}

impl<F> MovingLeastSquares<F>
where
    F: Float + FromPrimitive + Debug + 'static + std::cmp::PartialOrd,
{
    /// Create a new MovingLeastSquares interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - Point coordinates with shape (n_points, n_dims)
    /// * `values` - Values at each point with shape (n_points,)
    /// * `weight_fn` - Weight function to use
    /// * `basis` - Polynomial basis for the local fit
    /// * `bandwidth` - Bandwidth parameter controlling locality (larger = smoother)
    ///
    /// # Returns
    ///
    /// A new MovingLeastSquares interpolator
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        weight_fn: WeightFunction,
        basis: PolynomialBasis,
        bandwidth: F,
    ) -> InterpolateResult<Self> {
        validate_problem(
            &points.view(),
            &values.view(),
            bandwidth,
            "MLS interpolation",
        )?;

        Ok(Self {
            points,
            values,
            weight_fn,
            basis,
            bandwidth,
            epsilon: F::from_f64(1e-10).unwrap_or_else(<F as Float>::epsilon),
            max_points: None,
            _phantom: PhantomData,
        })
    }

    /// Set maximum number of points to use for local fit
    ///
    /// This is useful for large datasets where using all points
    /// would be computationally expensive.
    ///
    /// # Arguments
    ///
    /// * `max_points` - Maximum number of points to use
    ///
    /// # Returns
    ///
    /// Self for method chaining
    pub fn with_max_points(mut self, maxpoints: usize) -> Self {
        self.max_points = Some(maxpoints);
        self
    }

    /// Set the dimensionless `epsilon` of the `InverseDistance` weight `1 / (epsilon + (d/h)²)`
    /// (no effect on the other weight functions; it is part of that weight's definition, not a
    /// regularisation of the local system)
    ///
    /// # Arguments
    ///
    /// * `epsilon` - Dimensionless offset of the squared scaled distance
    ///
    /// # Returns
    ///
    /// Self for method chaining
    pub fn with_epsilon(mut self, epsilon: F) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Evaluate the MLS approximation at a given point
    ///
    /// # Arguments
    ///
    /// * `x` - Query point with shape (n_dims,)
    ///
    /// # Returns
    ///
    /// Interpolated value at the query point
    pub fn evaluate(&self, x: &ArrayView1<F>) -> InterpolateResult<F> {
        // Check dimensions
        if x.len() != self.points.shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query point dimension must match training points".to_string(),
            ));
        }

        let query = x.to_vec();
        let found = neighbours(
            &self.points.view(),
            &query,
            self.max_points,
            self.weight_fn,
            self.bandwidth,
            None,
        )?;
        local_polynomial_value(
            &found,
            &self.points.view(),
            &self.values.view(),
            &query,
            self.bandwidth,
            self.weight_fn,
            self.epsilon,
            self.basis,
        )
    }

    /// Evaluate the MLS approximation at multiple points
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (n_points, n_dims)
    ///
    /// # Returns
    ///
    /// Interpolated values at the query points
    pub fn evaluate_multi(&self, points: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if points.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query points dimension must match training points".to_string(),
            ));
        }

        let n_points = points.shape()[0];
        let mut results = Array1::zeros(n_points);

        // Evaluate at each point
        for i in 0..n_points {
            let point = points.slice(scirs2_core::ndarray::s![i, ..]);
            results[i] = self.evaluate(&point)?;
        }

        Ok(results)
    }

    /// Get the weight function used by this MLS interpolator
    pub fn weight_fn(&self) -> WeightFunction {
        self.weight_fn
    }

    /// Get the bandwidth parameter used by this MLS interpolator
    pub fn bandwidth(&self) -> F {
        self.bandwidth
    }

    /// Get the points used by this MLS interpolator
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Get the values used by this MLS interpolator
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// Get the basis type used by this MLS interpolator
    pub fn basis(&self) -> PolynomialBasis {
        self.basis
    }

    /// Get the maximum points setting used by this MLS interpolator
    pub fn max_points(&self) -> Option<usize> {
        self.max_points
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    fn square_with_centre() -> (Array2<f64>, Array1<f64>) {
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("shape");
        (points, array![0.0, 1.0, 1.0, 2.0, 1.5])
    }

    #[test]
    fn constant_basis_with_equal_distances_is_the_mean() {
        // all four points are at the same distance from the centre: equal weights, mean 1
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("shape");
        let values = array![0.0, 1.0, 1.0, 2.0];
        let mls = MovingLeastSquares::new(
            points,
            values,
            WeightFunction::Gaussian,
            PolynomialBasis::Constant,
            0.5,
        )
        .expect("mls");
        let val = mls.evaluate(&array![0.5, 0.5].view()).expect("value");
        assert!((val - 1.0).abs() < 1e-14, "{val}");
    }

    #[test]
    fn linear_basis_reproduces_a_plane() {
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("shape");
        let values = array![0.0, 1.0, 1.0, 2.0];
        let test_points = Array2::from_shape_vec(
            (5, 2),
            vec![0.5, 0.5, 0.25, 0.25, 0.75, 0.25, 0.25, 0.75, 0.75, 0.75],
        )
        .expect("shape");
        let expected = [1.0, 0.5, 1.0, 1.0, 1.5];
        for weight in [
            WeightFunction::Gaussian,
            WeightFunction::InverseDistance,
            WeightFunction::WendlandC2,
            WeightFunction::CubicSpline,
        ] {
            let mls = MovingLeastSquares::new(
                points.clone(),
                values.clone(),
                weight,
                PolynomialBasis::Linear,
                2.0,
            )
            .expect("mls");
            let results = mls.evaluate_multi(&test_points.view()).expect("values");
            for (got, want) in results.iter().zip(expected.iter()) {
                assert!((got - want).abs() < 1e-13, "{weight:?}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn linear_fit_matches_the_mpmath_reference_for_every_weight() {
        // data of the square with a centre value off the plane; query (0.25, 0.25), h = 2.
        // Reference: weighted least-squares line in 60-digit mpmath
        // (scripts/reference_values/gen_interpolate_local_regression.py, `local_system`).
        let (points, values) = square_with_centre();
        let reference = [
            (WeightFunction::Gaussian, 6.0382680868749745e-1),
            (WeightFunction::WendlandC2, 6.3090662937936088e-1),
            (WeightFunction::InverseDistance, 6.6666666654814815e-1),
            (WeightFunction::CubicSpline, 6.2392150215004969e-1),
        ];
        for (weight, want) in reference {
            let mls = MovingLeastSquares::new(
                points.clone(),
                values.clone(),
                weight,
                PolynomialBasis::Linear,
                2.0,
            )
            .expect("mls");
            let got = mls.evaluate(&array![0.25, 0.25].view()).expect("value");
            assert!((got - want).abs() < 1e-13, "{weight:?}: {got} vs {want}");
        }
    }

    #[test]
    fn invalid_input_is_an_error() {
        let (points, values) = square_with_centre();
        let build = |p: Array2<f64>, v: Array1<f64>, h: f64| {
            MovingLeastSquares::new(p, v, WeightFunction::Gaussian, PolynomialBasis::Linear, h)
        };
        assert!(build(points.clone(), values.clone(), f64::NAN).is_err());
        assert!(build(points.clone(), values.clone(), 0.0).is_err());
        let mut nan_values = values.clone();
        nan_values[1] = f64::NAN;
        assert!(build(points.clone(), nan_values, 1.0).is_err());
        let mls = build(points, values, 1.0).expect("mls");
        assert!(mls.evaluate(&array![f64::NAN, 0.0].view()).is_err());
        assert!(mls.evaluate(&array![0.0].view()).is_err());
    }
}
