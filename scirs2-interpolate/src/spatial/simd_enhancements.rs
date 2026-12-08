//! Additional SIMD enhancements for spatial search operations
//!
//! This module provides enhanced SIMD operations that complement the existing
//! optimized_search.rs functionality with more specialized optimizations.
//!
//! # Exactness
//!
//! All selection functions (`simd_single_knn`, `streaming_knn`, `simd_range_search`,
//! `parallel_batch_knn`, `adaptive_simd_strategy`) return the *squared* Euclidean distance
//! `sum_i (p_i - q_i)^2`, summed sequentially in coordinate order, bit for bit, and rank by
//! `(squared distance, index)`: among equal distances the smallest index wins.  The SIMD kernels
//! accumulate in vector lanes and are therefore only accurate up to rounding (relative error at
//! most `2 (dim + 2) eps`); the selection functions use them as a *filter* with a safety margin
//! of twice that bound and decide every candidate that survives the filter with the sequential
//! formula, so the answer never depends on the lane order.  A non-finite (NaN or infinite)
//! coordinate in the data or in the query, a dimension mismatch and a NaN radius are reported as
//! an [`InterpolateError`](crate::error::InterpolateError); the functions never panic on data.
//! The radius is a *squared* radius and the boundary is included
//! (`distance_sq <= radius_squared`).

use scirs2_core::ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::numeric::{Float, Zero};

#[cfg(feature = "simd")]
use crate::spatial::search_common::{check_query, sort_neighbours, KnnCollector};

#[cfg(all(feature = "simd", test))]
use scirs2_core::ndarray::Array1;

#[cfg(feature = "simd")]
use scirs2_core::numeric::FromPrimitive;

#[cfg(feature = "simd")]
use std::fmt::Debug;

use crate::error::{InterpolateError, InterpolateResult};

#[cfg(feature = "simd")]
use scirs2_core::simd_ops::SimdUnifiedOps;

#[cfg(feature = "parallel")]
use scirs2_core::parallel_ops::*;

/// Advanced SIMD-optimized spatial operations
pub struct AdvancedSimdOps;

impl AdvancedSimdOps {
    /// Vectorized (squared) distance computation with multiple query points to multiple data
    /// points.
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when `queries` and `points` have different column counts.  The
    /// distances are not validated: non-finite coordinates give NaN / infinite entries.
    #[cfg(feature = "simd")]
    pub fn vectorized_distance_matrix<F>(
        queries: &ArrayView2<F>,
        points: &ArrayView2<F>,
    ) -> InterpolateResult<Array2<F>>
    where
        F: Float + FromPrimitive + SimdUnifiedOps + Zero + Send + Sync + Debug,
    {
        let n_queries = queries.nrows();
        let n_points = points.nrows();
        let dim = queries.ncols();

        if points.ncols() != dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query dimension {} doesn't match point dimension {}",
                dim,
                points.ncols()
            )));
        }

        let mut distance_matrix = Array2::zeros((n_queries, n_points));

        if dim >= 4 {
            // Use SIMD for vector operations
            for (q_idx, query) in queries.axis_iter(Axis(0)).enumerate() {
                for (p_idx, point) in points.axis_iter(Axis(0)).enumerate() {
                    // Vectorized distance computation
                    let diff = F::simd_sub(&query, &point);
                    let squared = F::simd_mul(&diff.view(), &diff.view());
                    let distance = F::simd_sum(&squared.view());
                    distance_matrix[[q_idx, p_idx]] = distance;
                }
            }
        } else {
            // Scalar fallback for low dimensions
            for (q_idx, query) in queries.axis_iter(Axis(0)).enumerate() {
                for (p_idx, point) in points.axis_iter(Axis(0)).enumerate() {
                    let distance = query
                        .iter()
                        .zip(point.iter())
                        .map(|(&q, &p)| {
                            let diff = q - p;
                            diff * diff
                        })
                        .fold(F::zero(), |acc, x| acc + x);
                    distance_matrix[[q_idx, p_idx]] = distance;
                }
            }
        }

        Ok(distance_matrix)
    }

    /// Non-SIMD fallback for vectorized distance computation
    #[cfg(not(feature = "simd"))]
    pub fn vectorized_distance_matrix<F>(
        queries: &ArrayView2<F>,
        points: &ArrayView2<F>,
    ) -> InterpolateResult<Array2<F>>
    where
        F: Float + Zero + Send + Sync + std::fmt::Debug,
    {
        let n_queries = queries.nrows();
        let n_points = points.nrows();
        let dim = queries.ncols();

        if points.ncols() != dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query dimension {} doesn't match point dimension {}",
                dim,
                points.ncols()
            )));
        }

        let mut distance_matrix = Array2::zeros((n_queries, n_points));

        // Scalar fallback for all dimensions
        for (q_idx, query) in queries.axis_iter(Axis(0)).enumerate() {
            for (p_idx, point) in points.axis_iter(Axis(0)).enumerate() {
                let distance = query
                    .iter()
                    .zip(point.iter())
                    .map(|(&q, &p)| {
                        let diff = q - p;
                        diff * diff
                    })
                    .fold(F::zero(), |acc, x| acc + x);
                distance_matrix[[q_idx, p_idx]] = distance;
            }
        }

        Ok(distance_matrix)
    }

    /// Parallel SIMD-optimized k-nearest neighbor search for batch queries.
    ///
    /// Row `i` of the result is [`simd_single_knn`](Self::simd_single_knn) of `queries.row(i)`.
    /// With at least four queries they run on the global thread pool (the answer does not
    /// depend on that).
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when `queries` and `points` have different column counts;
    /// `InvalidValue` for a non-finite (NaN or infinite) coordinate in `points` or `queries`.
    #[cfg(all(feature = "simd", feature = "parallel"))]
    pub fn parallel_batch_knn<F>(
        points: &ArrayView2<F>,
        queries: &ArrayView2<F>,
        k: usize,
    ) -> InterpolateResult<Vec<Vec<(usize, F)>>>
    where
        F: Float
            + FromPrimitive
            + SimdUnifiedOps
            + Zero
            + Send
            + Sync
            + Debug
            + PartialOrd
            + ordered_float::FloatCore,
    {
        let n_queries = queries.nrows();
        Self::check_batch(points, queries)?;

        // Use parallel processing for large query sets
        if n_queries >= 4 {
            Ok((0..n_queries)
                .into_par_iter()
                .map(|query_idx| {
                    let query = queries.row(query_idx);
                    Self::scan_knn_validated(points, &query, k, 64)
                })
                .collect())
        } else {
            // Sequential processing for small query sets
            Ok(queries
                .axis_iter(Axis(0))
                .map(|query| Self::scan_knn_validated(points, &query, k, 64))
                .collect())
        }
    }

    /// Validates a batch: matching dimensions, finite data, finite queries.
    #[cfg(feature = "simd")]
    fn check_batch<F: Float>(
        points: &ArrayView2<F>,
        queries: &ArrayView2<F>,
    ) -> InterpolateResult<()> {
        if queries.nrows() > 0 && queries.ncols() != points.ncols() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query dimension {} doesn't match point dimension {}",
                queries.ncols(),
                points.ncols()
            )));
        }
        Self::check_points(points)?;
        for (i, row) in queries.axis_iter(Axis(0)).enumerate() {
            if let Some(pos) = row.iter().position(|v| !v.is_finite()) {
                return Err(InterpolateError::InvalidValue(format!(
                    "Query {i}: coordinate {pos} is not finite (NaN or infinity)"
                )));
            }
        }
        Ok(())
    }

    /// Every coordinate of `points` must be finite.
    #[cfg(feature = "simd")]
    fn check_points<F: Float>(points: &ArrayView2<F>) -> InterpolateResult<()> {
        for (i, row) in points.axis_iter(Axis(0)).enumerate() {
            if let Some(pos) = row.iter().position(|v| !v.is_finite()) {
                return Err(InterpolateError::InvalidValue(format!(
                    "Data point {i}: coordinate {pos} is not finite (NaN or infinity)"
                )));
            }
        }
        Ok(())
    }

    /// Validating front end of [`scan_knn_validated`](Self::scan_knn_validated).
    #[cfg(feature = "simd")]
    fn scan_knn<F>(
        points: &ArrayView2<F>,
        query: &ArrayView1<F>,
        k: usize,
        chunk_size: usize,
    ) -> InterpolateResult<Vec<(usize, F)>>
    where
        F: Float + FromPrimitive + SimdUnifiedOps + Zero + Debug,
    {
        check_query(&query.to_vec(), points.ncols(), "points")?;
        Self::check_points(points)?;
        Ok(Self::scan_knn_validated(points, query, k, chunk_size))
    }

    /// Squared distances of the `k` nearest points of a scan over `points`.
    ///
    /// The SIMD kernel filters (with a safety margin), the sequential sum decides.  The caller
    /// has validated the dimensions and the finiteness of `points` and `query`; finite inputs
    /// cannot produce a NaN distance (overflow gives `+inf`, which is ranked like any other
    /// value).
    #[cfg(feature = "simd")]
    fn scan_knn_validated<F>(
        points: &ArrayView2<F>,
        query: &ArrayView1<F>,
        k: usize,
        chunk_size: usize,
    ) -> Vec<(usize, F)>
    where
        F: Float + FromPrimitive + SimdUnifiedOps + Zero + Debug,
    {
        let n_points = points.nrows();
        let dim = points.ncols();
        let k = k.min(n_points);
        if k == 0 {
            return Vec::new();
        }
        let margin = Self::filter_margin::<F>(dim);
        let mut collector = KnnCollector::new(k);
        let chunk = chunk_size.max(1);
        for chunk_start in (0..n_points).step_by(chunk) {
            let chunk_end = (chunk_start + chunk).min(n_points);
            for point_idx in chunk_start..chunk_end {
                let point = points.row(point_idx);
                if dim >= 4 {
                    if let Some(worst) = collector.worst() {
                        let approx = F::simd_distance_squared_euclidean(query, &point);
                        if approx > worst * margin {
                            continue;
                        }
                    }
                }
                let distance = Self::scalar_distance(query, &point);
                collector.offer(distance, point_idx);
            }
        }
        collector.into_sorted()
    }

    /// `1 + 4 (dim + 2) eps`: a candidate whose SIMD distance exceeds `worst * margin` cannot have
    /// a sequential distance `<= worst`.
    #[cfg(feature = "simd")]
    fn filter_margin<F: Float + FromPrimitive>(dim: usize) -> F {
        let factor = F::from_f64(4.0 * (dim as f64 + 2.0)).unwrap_or_else(F::one);
        F::one() + factor * F::epsilon()
    }

    /// SIMD-optimized single query k-nearest neighbor search.
    ///
    /// Returns `(index, squared distance)` of the `min(k, n)` nearest points, ordered by
    /// `(squared distance, index)`; `k = 0` or no points give an empty vector.
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when `query` and the points differ in dimension; `InvalidValue` for a
    /// non-finite (NaN or infinite) coordinate in `points` or `query`.
    #[cfg(feature = "simd")]
    pub fn simd_single_knn<F>(
        points: &ArrayView2<F>,
        query: &ArrayView1<F>,
        k: usize,
    ) -> InterpolateResult<Vec<(usize, F)>>
    where
        F: Float
            + FromPrimitive
            + SimdUnifiedOps
            + Zero
            + Debug
            + PartialOrd
            + ordered_float::FloatCore,
    {
        Self::scan_knn(points, query, k, 64)
    }

    /// Scalar distance computation (sequential sum in coordinate order)
    #[cfg(feature = "simd")]
    fn scalar_distance<F>(a: &ArrayView1<F>, b: &ArrayView1<F>) -> F
    where
        F: Float + Zero,
    {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let diff = x - y;
                diff * diff
            })
            .fold(F::zero(), |acc, x| acc + x)
    }

    /// SIMD-optimized range search (all points within a radius).
    ///
    /// Returns `(index, squared distance)` of every point with
    /// `squared distance <= radius_squared` (boundary included), ordered by
    /// `(squared distance, index)`.  A negative `radius_squared` selects nothing.
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` on a dimension mismatch; `InvalidValue` for a non-finite coordinate
    /// in `points` or `query` and for a NaN `radius_squared`.
    #[cfg(feature = "simd")]
    pub fn simd_range_search<F>(
        points: &ArrayView2<F>,
        query: &ArrayView1<F>,
        radius_squared: F,
    ) -> InterpolateResult<Vec<(usize, F)>>
    where
        F: Float
            + FromPrimitive
            + SimdUnifiedOps
            + Zero
            + Debug
            + PartialOrd
            + ordered_float::FloatCore,
    {
        let n_points = points.nrows();
        let dim = points.ncols();

        check_query(&query.to_vec(), dim, "points")?;
        if Float::is_nan(radius_squared) {
            return Err(InterpolateError::InvalidValue(
                "radius_squared must not be NaN".to_string(),
            ));
        }
        Self::check_points(points)?;

        let margin = Self::filter_margin::<F>(dim);
        let mut results = Vec::new();
        for point_idx in 0..n_points {
            let point = points.row(point_idx);
            if dim >= 4 {
                let approx = F::simd_distance_squared_euclidean(query, &point);
                if approx > radius_squared * margin {
                    continue;
                }
            }
            let distance_sq = Self::scalar_distance(query, &point);
            if distance_sq <= radius_squared {
                results.push((point_idx, distance_sq));
            }
        }

        sort_neighbours(&mut results);
        Ok(results)
    }

    /// Adaptive SIMD strategy selection based on problem characteristics.
    ///
    /// The strategy only changes how the work is scheduled; every row is the exact answer of
    /// [`simd_single_knn`](Self::simd_single_knn).
    ///
    /// # Errors
    ///
    /// As [`parallel_batch_knn`](Self::parallel_batch_knn).
    #[cfg(feature = "simd")]
    pub fn adaptive_simd_strategy<F>(
        points: &ArrayView2<F>,
        queries: &ArrayView2<F>,
        k: usize,
    ) -> InterpolateResult<Vec<Vec<(usize, F)>>>
    where
        F: Float
            + FromPrimitive
            + SimdUnifiedOps
            + Zero
            + Send
            + Sync
            + Debug
            + PartialOrd
            + ordered_float::FloatCore,
    {
        let n_points = points.nrows();
        let n_queries = queries.nrows();
        let dim = points.ncols();

        Self::check_batch(points, queries)?;

        // Choose strategy based on problem characteristics
        if n_queries >= 8 && n_points >= 100 && dim >= 4 {
            // Large problem: use parallel SIMD
            #[cfg(feature = "parallel")]
            {
                Self::parallel_batch_knn(points, queries, k)
            }
            #[cfg(not(feature = "parallel"))]
            {
                // Fallback to sequential SIMD
                Ok(queries
                    .axis_iter(Axis(0))
                    .map(|query| Self::scan_knn_validated(points, &query, k, 64))
                    .collect())
            }
        } else if dim >= 4 {
            // Medium problem: use sequential SIMD
            Ok(queries
                .axis_iter(Axis(0))
                .map(|query| Self::scan_knn_validated(points, &query, k, 64))
                .collect())
        } else {
            // Small problem or low dimension: use scalar computation
            Ok(queries
                .axis_iter(Axis(0))
                .map(|query| Self::scalar_knn(points, &query, k))
                .collect())
        }
    }

    /// Scalar k-nearest neighbor search (squared distances, ordered by `(distance, index)`);
    /// the caller has validated the inputs.
    #[cfg(feature = "simd")]
    fn scalar_knn<F>(points: &ArrayView2<F>, query: &ArrayView1<F>, k: usize) -> Vec<(usize, F)>
    where
        F: Float + Zero + PartialOrd,
    {
        let n_points = points.nrows();
        let k = k.min(n_points);
        if k == 0 {
            return Vec::new();
        }
        let mut collector = KnnCollector::new(k);
        for idx in 0..n_points {
            let point = points.row(idx);
            collector.offer(Self::scalar_distance(query, &point), idx);
        }
        collector.into_sorted()
    }

    /// Memory-efficient streaming k-NN search for very large datasets.
    ///
    /// Processes `points` in chunks of `chunk_size` rows (`0` is treated as `1`); the chunking
    /// only changes the access pattern, the result is that of
    /// [`simd_single_knn`](Self::simd_single_knn): `(index, squared distance)` ordered by
    /// `(squared distance, index)`.
    ///
    /// # Errors
    ///
    /// As [`simd_single_knn`](Self::simd_single_knn).
    #[cfg(feature = "simd")]
    pub fn streaming_knn<F>(
        points: &ArrayView2<F>,
        query: &ArrayView1<F>,
        k: usize,
        chunk_size: usize,
    ) -> InterpolateResult<Vec<(usize, F)>>
    where
        F: Float
            + FromPrimitive
            + SimdUnifiedOps
            + Zero
            + Debug
            + PartialOrd
            + ordered_float::FloatCore,
    {
        Self::scan_knn(points, query, k, chunk_size)
    }
}

/// Former home of a wall-clock SIMD-versus-scalar benchmark helper.
///
/// The helper read a clock (`std::time::Instant::now()`, which aborts the program on
/// `wasm32-unknown-unknown`) and was compiled in test builds only; it was removed so that no
/// clock is left in the spatial search code.  Time the calls of [`AdvancedSimdOps`] in the
/// caller (for example with `criterion`, see `benches/`).
pub struct SimdBenchmark;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_simd_distance_computation() {
        let points = Array2::from_shape_vec(
            (4, 3),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        )
        .expect("Operation failed");

        let queries = Array2::from_shape_vec((2, 3), vec![0.5, 0.5, 0.0, 1.0, 1.0, 0.0])
            .expect("Operation failed");

        let distance_matrix =
            AdvancedSimdOps::vectorized_distance_matrix(&queries.view(), &points.view())
                .expect("matching dimensions");

        assert_eq!(distance_matrix.shape(), &[2, 4]);

        // Check a few known distances
        // Query [0.5, 0.5, 0.0] to point [0.0, 0.0, 0.0] should be 0.5
        assert_abs_diff_eq!(distance_matrix[[0, 0]], 0.5, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "simd")]
    fn test_simd_knn_search() {
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("Operation failed");

        let query = Array1::from(vec![0.6, 0.6]);
        let knn = AdvancedSimdOps::simd_single_knn(&points.view(), &query.view(), 3)
            .expect("finite input");

        assert_eq!(knn.len(), 3);
        // The nearest point should be [0.5, 0.5] at index 4
        assert_eq!(knn[0].0, 4);
    }

    #[test]
    #[cfg(feature = "simd")]
    fn test_simd_range_search() {
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("Operation failed");

        let query = Array1::from(vec![0.5, 0.5]);
        let radius_sq = 0.5; // Radius of sqrt(0.5) ≈ 0.707

        let range_results =
            AdvancedSimdOps::simd_range_search(&points.view(), &query.view(), radius_sq)
                .expect("finite input");

        // Should find point [0.5, 0.5] itself and potentially others within range
        assert!(!range_results.is_empty());
        assert_eq!(range_results[0].0, 4); // Point [0.5, 0.5] at index 4
        assert_abs_diff_eq!(range_results[0].1, 0.0, epsilon = 1e-10);
    }
}
