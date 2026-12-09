//! Parallel implementation of Local Polynomial Regression (LOESS)
//!
//! This module provides a parallel version of the Local Polynomial Regression
//! method. It accelerates the fitting process by distributing work across
//! multiple CPU cores, which is particularly useful for large datasets or
//! when making predictions at many query points.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;
use std::fmt::Debug;
use std::marker::PhantomData;

use super::{estimate_chunk_size, ParallelConfig, ParallelEvaluate};
use crate::error::{InterpolateError, InterpolateResult};
use crate::local::core::{local_polynomial_value, zero_max_points_error};
use crate::local::mls::{PolynomialBasis, WeightFunction};
use crate::local::polynomial::{
    LocalPolynomialConfig, LocalPolynomialRegression, RegressionResult,
};
use crate::spatial::kdtree::KdTree;

/// Parallel Local Polynomial Regression model
///
/// This struct extends the standard LocalPolynomialRegression with parallel
/// computation capabilities. It uses a spatial index (KD-tree) for efficient
/// neighbor searching and distributes work across multiple CPU cores.
///
/// # Definition of the batch fit
///
/// At a query point `q` the value is the intercept of the weighted least-squares polynomial
/// (the configured `basis`) fitted to the neighbourhood of `q` with the weights
/// `w_i = w(d_i / h)` of the configured weight function (see [`WeightFunction`]; `d_i` the
/// Euclidean distance, `h` the bandwidth, `InverseDistance` uses the configured dimensionless
/// `epsilon`).  The neighbourhood is the `max_points` nearest points, or, without `max_points`,
/// every point of the support of the weight function.  The batch fit is a function of the
/// scaled distances `d_i / h` and `(x_i - q) / h` only: scaling the coordinates and the
/// bandwidth by one factor gives the same values.  A rank deficient local system (for example
/// no neighbour inside the support of a compactly supported weight) is an error, not a
/// substituted mean.  The single-point [`fit_at_point`](Self::fit_at_point) is the sequential
/// model of `crate::local::polynomial` (which also reports the diagnostics); it shares the
/// whole local computation (`crate::local::core`) with the batch fit, so its `value` is
/// bit-identical to the batch value.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "linalg")]
/// # {
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::parallel::{ParallelLocalPolynomialRegression, ParallelConfig};
/// use scirs2_interpolate::local::polynomial::LocalPolynomialConfig;
/// use scirs2_interpolate::local::mls::{WeightFunction, PolynomialBasis};
///
/// // Create sample 1D data
/// let x = Array1::<f64>::linspace(0.0, 10.0, 100);
/// let mut y = Array1::<f64>::zeros(100);
/// for (i, x_val) in x.iter().enumerate() {
///     // y = sin(x) + noise
///     y[i] = x_val.sin() + 0.1 * 0.3;
/// }
///
/// // Create 2D points array from 1D data
/// let points = x.clone().insert_axis(scirs2_core::ndarray::Axis(1));
///
/// // Configure LOESS model
/// let config = LocalPolynomialConfig {
///     bandwidth: 0.3,
///     weight_fn: WeightFunction::Gaussian,
///     basis: PolynomialBasis::Quadratic,
///     ..LocalPolynomialConfig::default()
/// };
///
/// // Create parallel LOESS model
/// let parallel_loess = ParallelLocalPolynomialRegression::with_config(
///     points.clone(),
///     y.clone(),
///     config,
/// ).expect("Operation failed");
///
/// // Create test points
/// let test_x = Array1::<f64>::linspace(0.0, 10.0, 50);
/// let testpoints = test_x.clone().insert_axis(scirs2_core::ndarray::Axis(1));
///
/// // Parallel evaluation
/// let parallel_config = ParallelConfig::new();
/// let results = parallel_loess.fit_multiple_parallel(
///     &testpoints.view(),
///     &parallel_config
/// ).expect("Operation failed");
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ParallelLocalPolynomialRegression<F>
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
    /// The standard local polynomial regression model
    loess: LocalPolynomialRegression<F>,

    /// KD-tree for efficient neighbor searching
    kdtree: KdTree<F>,

    /// Marker for generic type parameter
    _phantom: PhantomData<F>,
}

impl<F> ParallelLocalPolynomialRegression<F>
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
    /// Create a new parallel local polynomial regression model
    ///
    /// # Arguments
    ///
    /// * `points` - Point coordinates with shape (npoints, n_dims)
    /// * `values` - Values at each point with shape (npoints,)
    /// * `bandwidth` - Bandwidth parameter controlling locality
    ///
    /// # Returns
    ///
    /// A new ParallelLocalPolynomialRegression model
    pub fn new(points: Array2<F>, values: Array1<F>, bandwidth: F) -> InterpolateResult<Self> {
        // Create standard LOESS model
        let loess = LocalPolynomialRegression::new(points.clone(), values, bandwidth)?;

        // Create KD-tree for efficient neighbor searching
        let kdtree = KdTree::new(points)?;

        Ok(Self {
            loess,
            kdtree,
            _phantom: PhantomData,
        })
    }

    /// Create a new parallel local polynomial regression with custom configuration
    ///
    /// # Arguments
    ///
    /// * `points` - Point coordinates with shape (npoints, n_dims)
    /// * `values` - Values at each point with shape (npoints,)
    /// * `config` - Configuration for the regression
    ///
    /// # Returns
    ///
    /// A new ParallelLocalPolynomialRegression model
    pub fn with_config(
        points: Array2<F>,
        values: Array1<F>,
        config: LocalPolynomialConfig<F>,
    ) -> InterpolateResult<Self> {
        // Create standard LOESS model with config
        let loess = LocalPolynomialRegression::with_config(points.clone(), values, config)?;

        // Create KD-tree for efficient neighbor searching
        let kdtree = KdTree::new(points)?;

        Ok(Self {
            loess,
            kdtree,
            _phantom: PhantomData,
        })
    }

    /// Fit the model at a single point
    ///
    /// # Arguments
    ///
    /// * `x` - Query point coordinates
    ///
    /// # Returns
    ///
    /// Regression result at the query point
    pub fn fit_at_point(&self, x: &ArrayView1<F>) -> InterpolateResult<RegressionResult<F>> {
        self.loess.fit_at_point(x)
    }

    /// Fit the model at multiple points in parallel
    ///
    /// This method distributes the fitting of multiple points across
    /// available CPU cores, potentially providing significant speedup
    /// for large datasets or many query points.
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (npoints, n_dims)
    /// * `config` - Parallel execution configuration
    ///
    /// # Returns
    ///
    /// Array of fitted values at the query points
    pub fn fit_multiple_parallel(
        &self,
        points: &ArrayView2<F>,
        config: &ParallelConfig,
    ) -> InterpolateResult<Array1<F>> {
        self.evaluate_parallel(points, config)
    }

    /// Fit the model at multiple points using KD-tree for neighbor search
    ///
    /// This method uses the KD-tree to efficiently find nearest neighbors
    /// for each query point, which significantly accelerates the fitting
    /// process, especially for large datasets.
    ///
    /// # Arguments
    ///
    /// * `points` - Query points with shape (npoints, n_dims)
    /// * `config` - Parallel execution configuration
    ///
    /// # Returns
    ///
    /// Array of fitted values at the query points
    pub fn fit_with_kdtree(
        &self,
        points: &ArrayView2<F>,
        config: &ParallelConfig,
    ) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if points.shape()[1] != self.loess.points().shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "Query points dimension must match training points".to_string(),
            ));
        }

        let npoints = points.shape()[0];

        // Estimate the cost of each evaluation
        let cost_factor = match self.loess.config().basis {
            PolynomialBasis::Constant => 1.0,
            PolynomialBasis::Linear => 2.0,
            PolynomialBasis::Quadratic => 4.0,
        };

        // Determine chunk size (at least one row: a zero chunk size would panic in ndarray)
        let chunk_size = estimate_chunk_size(npoints, cost_factor, config).max(1);

        let chunks: Vec<Vec<F>> = points
            .axis_chunks_iter(Axis(0), chunk_size)
            .into_par_iter()
            .map(|chunk| -> InterpolateResult<Vec<F>> {
                chunk
                    .axis_iter(Axis(0))
                    .map(|query| self.fit_value(&query.to_vec()))
                    .collect()
            })
            .collect::<InterpolateResult<Vec<Vec<F>>>>()?;
        let results: Vec<F> = chunks.into_iter().flatten().collect();

        // Convert results to Array1
        Ok(Array1::from_vec(results))
    }

    /// The fitted value at one query point: weighted polynomial least squares over the
    /// neighbourhood of [`local_neighbours`] with the configured weight function, bandwidth,
    /// basis, `max_points` and `epsilon`; see [`local_polynomial_value`].
    fn fit_value(&self, query: &[F]) -> InterpolateResult<F> {
        let cfg = self.loess.config();
        // a failed search (e.g. a NaN coordinate in the query) is an error
        let neighbours = local_neighbours(
            &self.kdtree,
            query,
            cfg.max_points,
            cfg.weight_fn,
            cfg.bandwidth,
        )?;
        local_polynomial_value(
            &neighbours,
            &self.loess.points().view(),
            &self.loess.values().view(),
            query,
            cfg.bandwidth,
            cfg.weight_fn,
            cfg.epsilon,
            cfg.basis,
        )
    }
}

impl<F> ParallelEvaluate<F, Array1<F>> for ParallelLocalPolynomialRegression<F>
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
        // Use KD-tree based fitting for better performance
        self.fit_with_kdtree(points, config)
    }
}

/// The neighbourhood of a query point used by the parallel local fits (shared by the LOESS and
/// the MLS model): `(index, distance)` ordered by `(distance, index)`.
///
/// * `max_points = Some(m)`: the `m` nearest points (`m = 0` is an error);
/// * `max_points = None`: every point of the support of the weight function, i.e. all points
///   within the bandwidth `h` for the compactly supported weights (`WendlandC2`,
///   `CubicSpline`) and all points for `Gaussian` / `InverseDistance`.
pub(super) fn local_neighbours<F>(
    kdtree: &KdTree<F>,
    query: &[F],
    max_points: Option<usize>,
    weight_fn: WeightFunction,
    bandwidth: F,
) -> InterpolateResult<Vec<(usize, F)>>
where
    F: Float + FromPrimitive + Debug + Send + Sync + 'static + ordered_float::FloatCore,
{
    match max_points {
        Some(0) => Err(zero_max_points_error()),
        Some(m) => kdtree.k_nearest_neighbors(query, m),
        None => match weight_fn {
            WeightFunction::WendlandC2 | WeightFunction::CubicSpline => {
                kdtree.points_within_radius(query, bandwidth)
            }
            WeightFunction::Gaussian | WeightFunction::InverseDistance => {
                kdtree.k_nearest_neighbors(query, kdtree.len())
            }
        },
    }
}

/// Create a parallel LOESS model
///
/// This is a convenience function to create a parallel local polynomial regression
/// model with Gaussian weights and linear basis.
///
/// # Arguments
///
/// * `points` - Point coordinates with shape (npoints, n_dims)
/// * `values` - Values at each point with shape (npoints,)
/// * `bandwidth` - Bandwidth parameter controlling locality
///
/// # Returns
///
/// A ParallelLocalPolynomialRegression model
#[allow(dead_code)]
pub fn make_parallel_loess<F>(
    points: Array2<F>,
    values: Array1<F>,
    bandwidth: F,
) -> InterpolateResult<ParallelLocalPolynomialRegression<F>>
where
    F: Float + FromPrimitive + Debug + Send + Sync + 'static + ordered_float::FloatCore,
{
    ParallelLocalPolynomialRegression::new(points, values, bandwidth)
}

/// Create a parallel local linear regression model (Gaussian weights) that reports
/// heteroscedasticity-consistent (HC3) standard errors and confidence intervals
///
/// Only the standard error differs from [`make_parallel_loess`]: the fitted values are the
/// same, so the fit is not less sensitive to outliers.
///
/// # Arguments
///
/// * `points` - Point coordinates with shape (npoints, n_dims)
/// * `values` - Values at each point with shape (npoints,)
/// * `bandwidth` - Bandwidth parameter controlling locality
/// * `confidence_level` - Confidence level for intervals (e.g., 0.95)
///
/// # Returns
///
/// A ParallelLocalPolynomialRegression model with HC3 standard errors
#[allow(dead_code)]
pub fn make_parallel_robust_loess<F>(
    points: Array2<F>,
    values: Array1<F>,
    bandwidth: F,
    confidence_level: F,
) -> InterpolateResult<ParallelLocalPolynomialRegression<F>>
where
    F: Float + FromPrimitive + Debug + Send + Sync + 'static + ordered_float::FloatCore,
{
    let config = LocalPolynomialConfig {
        bandwidth,
        weight_fn: WeightFunction::Gaussian,
        basis: PolynomialBasis::Linear,
        confidence_level: Some(confidence_level),
        robust_se: true,
        max_points: None,
        epsilon: F::from_f64(1e-10).unwrap_or_else(<F as Float>::epsilon),
    };

    ParallelLocalPolynomialRegression::with_config(points, values, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noisy-looking 1-D data (a closed form, no random numbers).
    fn data(n: usize, upper: f64) -> (Array2<f64>, Array1<f64>) {
        let x = Array1::linspace(0.0, upper, n);
        let y = x.mapv(|v| v.sin() + 0.05 * (13.0 * v).sin());
        (x.insert_axis(Axis(1)), y)
    }

    #[test]
    fn test_parallel_loess_matches_sequential_bit_for_bit() {
        let (points, y) = data(50, 10.0);
        let sequential_loess =
            LocalPolynomialRegression::new(points.clone(), y.clone(), 0.3).expect("sequential");
        let parallel_loess =
            ParallelLocalPolynomialRegression::new(points, y, 0.3).expect("parallel");
        let testpoints = Array1::linspace(1.0, 9.0, 10).insert_axis(Axis(1));
        let parallel_values = parallel_loess
            .fit_multiple_parallel(&testpoints.view(), &ParallelConfig::new())
            .expect("parallel fit");
        for i in 0..10 {
            let sequential = sequential_loess
                .fit_at_point(&testpoints.row(i))
                .expect("sequential fit")
                .value;
            assert_eq!(
                sequential.to_bits(),
                parallel_values[i].to_bits(),
                "point {i}"
            );
        }
    }

    #[test]
    fn test_parallel_loess_with_different_thread_counts() {
        let npoints = 100;
        let x = Array1::linspace(0.0, 10.0, npoints);
        let y = x.mapv(|v| v * v + 2.0 * (7.0 * v).sin());
        let points = x.insert_axis(Axis(1));
        let config = LocalPolynomialConfig {
            bandwidth: 0.6,
            basis: PolynomialBasis::Quadratic,
            ..LocalPolynomialConfig::default()
        };
        let parallel_loess =
            ParallelLocalPolynomialRegression::with_config(points, y, config).expect("model");
        let testpoints = Array1::linspace(1.0, 9.0, 20).insert_axis(Axis(1));
        let results: Vec<Array1<f64>> = [1, 2, 4]
            .iter()
            .map(|&w| {
                parallel_loess
                    .fit_multiple_parallel(
                        &testpoints.view(),
                        &ParallelConfig::new().with_workers(w),
                    )
                    .expect("fit")
            })
            .collect();
        // every query is an independent deterministic computation: identical bits
        for result in &results[1..] {
            for j in 0..20 {
                assert_eq!(results[0][j].to_bits(), result[j].to_bits(), "query {j}");
            }
        }
    }
}
