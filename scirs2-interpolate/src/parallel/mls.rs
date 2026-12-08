//! Parallel implementation of Moving Least Squares interpolation
//!
//! This module provides a parallel version of the Moving Least Squares (MLS)
//! interpolation method. It leverages multiple CPU cores to accelerate the
//! interpolation process, particularly for large datasets or when evaluating
//! at many query points.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;
use std::fmt::Debug;
use std::marker::PhantomData;

use super::loess::local_neighbours;
use super::{estimate_chunk_size, ParallelConfig, ParallelEvaluate};
use crate::error::{InterpolateError, InterpolateResult};
use crate::local::core::local_polynomial_value;
use crate::local::mls::{MovingLeastSquares, PolynomialBasis, WeightFunction};
use crate::spatial::kdtree::KdTree;

/// Default of the dimensionless `InverseDistance` regulariser (as in `MovingLeastSquares`).
const DEFAULT_EPSILON: f64 = 1e-10;

/// Parallel Moving Least Squares interpolator
///
/// This struct extends the standard MovingLeastSquares interpolator with
/// parallel evaluation capabilities. It uses a spatial index for efficient
/// neighbor searching and distributes work across multiple CPU cores.
///
/// # Definition
///
/// The value at `x` is `p(x)^T c(x)` with `c(x) = argmin_c sum_i w(|x - x_i| / h)
/// (p(x_i)^T c - f_i)^2` over the neighbourhood of `x`: the `max_points` nearest points, or
/// without `max_points` every point of the support of the weight function (all points within
/// `h` for `WendlandC2` / `CubicSpline`, all points otherwise).  The weight `w` is the
/// documented function of `r = d / h` of [`WeightFunction`]: `Gaussian` `exp(-r^2)`,
/// `WendlandC2` `(1-r)^4 (4r+1)`, `CubicSpline` the cubic B-spline kernel with support `h` (`crate::local::core::local_weight`
/// is the one definition shared with the sequential models), `InverseDistance`
/// `1 / (epsilon + r^2)` with the dimensionless `epsilon` of
/// [`with_epsilon`](Self::with_epsilon) (default `1e-10`).  Every weight depends on `r` only,
/// so scaling the coordinates and the bandwidth by one factor gives the same values.  The
/// batch evaluation honours the polynomial `basis` (earlier versions computed the weighted
/// mean, i.e. the constant basis, for every basis).  A rank deficient local system is an
/// error, not a substituted value.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::parallel::{ParallelMovingLeastSquares, ParallelConfig, ParallelEvaluate};
/// use scirs2_interpolate::local::mls::{WeightFunction, PolynomialBasis};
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
/// // Create parallel MLS interpolator
/// let parallel_mls = ParallelMovingLeastSquares::new(
///     points,
///     values,
///     WeightFunction::Gaussian,
///     PolynomialBasis::Linear,
///     0.5, // bandwidth parameter
/// ).expect("Operation failed");
///
/// // Create test points
/// let test_points = Array2::from_shape_vec((3, 2), vec![
///     0.25, 0.25,
///     0.75, 0.75,
///     0.5, 0.0,
/// ]).expect("Operation failed");
///
/// // Parallel evaluation
/// let config = ParallelConfig::new();
/// let results = parallel_mls.evaluate_parallel(&test_points.view(), &config).expect("Operation failed");
/// ```
#[derive(Debug, Clone)]
pub struct ParallelMovingLeastSquares<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Send
        + Sync
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
{
    /// The standard MLS interpolator
    mls: MovingLeastSquares<F>,

    /// KD-tree for efficient neighbor searching
    kdtree: KdTree<F>,

    /// Dimensionless regulariser of the `InverseDistance` weight `1 / (epsilon + (d/h)^2)`
    epsilon: F,

    /// Marker for generic type parameter
    _phantom: PhantomData<F>,
}

impl<F> ParallelMovingLeastSquares<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Send
        + Sync
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
{
    /// Create a new parallel MLS interpolator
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
    /// A new ParallelMovingLeastSquares interpolator
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        weight_fn: WeightFunction,
        basis: PolynomialBasis,
        bandwidth: F,
    ) -> InterpolateResult<Self> {
        // Create standard MLS interpolator
        let mls = MovingLeastSquares::new(points.clone(), values, weight_fn, basis, bandwidth)?;

        // Create KD-tree for efficient neighbor searching
        let kdtree = KdTree::new(points)?;

        Ok(Self {
            mls,
            kdtree,
            epsilon: F::from_f64(DEFAULT_EPSILON).unwrap_or_else(<F as Float>::epsilon),
            _phantom: PhantomData,
        })
    }

    /// Set maximum number of points to use for local fit
    ///
    /// # Arguments
    ///
    /// * `max_points` - Maximum number of points to use
    ///
    /// # Returns
    ///
    /// Self for method chaining
    pub fn with_max_points(mut self, maxpoints: usize) -> Self {
        self.mls = self.mls.with_max_points(maxpoints);
        self
    }

    /// Set epsilon value for numerical stability
    ///
    /// # Arguments
    ///
    /// * `epsilon` - Dimensionless regulariser of the `InverseDistance` weight
    ///   `1 / (epsilon + (d/h)^2)`; no effect on the other weight functions
    ///
    /// # Returns
    ///
    /// Self for method chaining
    pub fn with_epsilon(mut self, epsilon: F) -> Self {
        self.mls = self.mls.with_epsilon(epsilon);
        self.epsilon = epsilon;
        self
    }

    /// Evaluate the MLS interpolator at a single point
    ///
    /// # Arguments
    ///
    /// * `x` - Query point coordinates
    ///
    /// # Returns
    ///
    /// Interpolated value at the query point
    pub fn evaluate(&self, x: &ArrayView1<F>) -> InterpolateResult<F> {
        if x.len() != self.mls.points().ncols() {
            return Err(InterpolateError::DimensionMismatch(
                "Query point dimension must match training points".to_string(),
            ));
        }
        self.value_at(&x.to_vec())
    }

    /// The MLS value at one query point (same definition as the batch evaluation).
    fn value_at(&self, query: &[F]) -> InterpolateResult<F> {
        let bandwidth = self.mls.bandwidth();
        let weight_fn = self.mls.weight_fn();
        let neighbours = local_neighbours(
            &self.kdtree,
            query,
            self.mls.max_points(),
            weight_fn,
            bandwidth,
        )?;
        local_polynomial_value(
            &neighbours,
            &self.mls.points().view(),
            &self.mls.values().view(),
            query,
            bandwidth,
            weight_fn,
            self.epsilon,
            self.mls.basis(),
        )
    }

    /// Evaluate the MLS interpolator at multiple points in parallel
    ///
    /// This method distributes the evaluation of multiple points across
    /// available CPU cores, potentially providing significant speedup
    /// for large datasets or many query points.
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (n_points, n_dims)
    /// * `config` - Parallel execution configuration
    ///
    /// # Returns
    ///
    /// Array of interpolated values at the query points
    pub fn evaluate_multi_parallel(
        &self,
        points: &ArrayView2<F>,
        config: &ParallelConfig,
    ) -> InterpolateResult<Array1<F>> {
        self.evaluate_parallel(points, config)
    }

    /// Predict values at multiple points using KD-tree for neighbor search
    ///
    /// This method uses the KD-tree to efficiently find nearest neighbors
    /// for each query point, which significantly accelerates the interpolation
    /// process, especially for large datasets.
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (n_points, n_dims)
    /// * `config` - Parallel execution configuration
    ///
    /// # Returns
    ///
    /// Array of interpolated values at the query points
    pub fn predict_with_kdtree(
        &self,
        points: &ArrayView2<F>,
        config: &ParallelConfig,
    ) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if points.shape()[1] != self.mls.points().shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query points dimension must match training points".to_string(),
            ));
        }

        let n_points = points.shape()[0];

        // Estimate the cost of each evaluation
        let cost_factor = match self.mls.basis() {
            PolynomialBasis::Constant => 1.0,
            PolynomialBasis::Linear => 2.0,
            PolynomialBasis::Quadratic => 4.0,
        };

        // Determine chunk size (at least one row: a zero chunk size would panic in ndarray)
        let chunk_size = estimate_chunk_size(n_points, cost_factor, config).max(1);

        // Process points in parallel
        let chunks: Vec<Vec<F>> = points
            .axis_chunks_iter(Axis(0), chunk_size)
            .into_par_iter()
            .map(|chunk| -> InterpolateResult<Vec<F>> {
                chunk
                    .axis_iter(Axis(0))
                    .map(|query| self.value_at(&query.to_vec()))
                    .collect()
            })
            .collect::<InterpolateResult<Vec<Vec<F>>>>()?;
        let results: Vec<F> = chunks.into_iter().flatten().collect();

        // Convert results to Array1
        Ok(Array1::from_vec(results))
    }
}

impl<F> ParallelEvaluate<F, Array1<F>> for ParallelMovingLeastSquares<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Send
        + Sync
        + 'static
        + std::cmp::PartialOrd
        + ordered_float::FloatCore,
{
    fn evaluate_parallel(
        &self,
        points: &ArrayView2<F>,
        config: &ParallelConfig,
    ) -> InterpolateResult<Array1<F>> {
        // Use KD-tree based prediction for better performance
        self.predict_with_kdtree(points, config)
    }
}

/// Create a parallel MLS interpolator with default settings
///
/// # Arguments
///
/// * `points` - Point coordinates with shape (n_points, n_dims)
/// * `values` - Values at each point with shape (n_points,)
/// * `bandwidth` - Bandwidth parameter controlling locality
///
/// # Returns
///
/// A ParallelMovingLeastSquares interpolator with linear basis and Gaussian weights
#[allow(dead_code)]
pub fn make_parallel_mls<F>(
    points: Array2<F>,
    values: Array1<F>,
    bandwidth: F,
) -> InterpolateResult<ParallelMovingLeastSquares<F>>
where
    F: Float + FromPrimitive + Debug + Send + Sync + 'static + ordered_float::FloatCore,
{
    ParallelMovingLeastSquares::new(
        points,
        values,
        WeightFunction::Gaussian,
        PolynomialBasis::Linear,
        bandwidth,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_parallel_mls_matches_sequential_bit_for_bit() {
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("points");
        // the plane z = x + y: the linear fit reproduces it
        let values = array![0.0_f64, 1.0, 1.0, 2.0, 1.0];
        let sequential_mls = MovingLeastSquares::new(
            points.clone(),
            values.clone(),
            WeightFunction::Gaussian,
            PolynomialBasis::Linear,
            0.5,
        )
        .expect("sequential");
        let parallel_mls = ParallelMovingLeastSquares::new(
            points,
            values,
            WeightFunction::Gaussian,
            PolynomialBasis::Linear,
            0.5,
        )
        .expect("parallel");
        let test_points = Array2::from_shape_vec((3, 2), vec![0.25, 0.25, 0.75, 0.75, 0.5, 0.0])
            .expect("queries");
        let sequential = sequential_mls
            .evaluate_multi(&test_points.view())
            .expect("sequential evaluation");
        let parallel = parallel_mls
            .evaluate_parallel(&test_points.view(), &ParallelConfig::new())
            .expect("parallel evaluation");
        let plane = [0.5, 1.5, 0.5];
        for i in 0..3 {
            assert_eq!(sequential[i].to_bits(), parallel[i].to_bits(), "query {i}");
            assert!(
                (parallel[i] - plane[i]).abs() < 1e-13,
                "query {i}: {}",
                parallel[i]
            );
        }
    }

    #[test]
    fn test_parallel_mls_with_different_thread_counts() {
        let n_points = 100;
        let mut points_vec = Vec::with_capacity(n_points * 2);
        let mut values_vec = Vec::with_capacity(n_points);
        for i in 0..n_points {
            let x = i as f64 / n_points as f64;
            let y = (i % 10) as f64 / 10.0;
            points_vec.push(x);
            points_vec.push(y);
            values_vec.push(
                (2.0 * std::f64::consts::PI * x).sin() * (2.0 * std::f64::consts::PI * y).cos(),
            );
        }
        let points = Array2::from_shape_vec((n_points, 2), points_vec).expect("points");
        let values = Array1::from_vec(values_vec);
        let parallel_mls = ParallelMovingLeastSquares::new(
            points,
            values,
            WeightFunction::Gaussian,
            PolynomialBasis::Linear,
            0.3,
        )
        .expect("model");
        let test_points = Array2::from_shape_vec(
            (10, 2),
            vec![
                0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4, 0.5, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.8,
                0.9, 0.9, 0.5, 0.1,
            ],
        )
        .expect("queries");
        let results: Vec<Array1<f64>> = [1, 2, 4]
            .iter()
            .map(|&w| {
                parallel_mls
                    .evaluate_parallel(&test_points.view(), &ParallelConfig::new().with_workers(w))
                    .expect("evaluation")
            })
            .collect();
        for result in &results[1..] {
            for j in 0..10 {
                assert_eq!(results[0][j].to_bits(), result[j].to_bits(), "query {j}");
            }
        }
    }
}
