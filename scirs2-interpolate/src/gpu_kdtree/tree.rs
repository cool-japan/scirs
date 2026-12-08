//! CPU k-d tree for arbitrary dimension, with Rayon parallel batch queries.
//!
//! [`GpuKdTree`] is an adapter of the crate's one exact k-d tree
//! ([`spatial::kdtree::KdTree`](crate::spatial::kdtree::KdTree)) with the squared Euclidean
//! distance: results are exact, ordered by `(squared distance, index)` (among equal distances the
//! smallest index first), and the reported squared distances are the sequential sums
//! `sum_i (p_i - q_i)^2` bit for bit.  NaN or infinite coordinates in the points or in a query
//! are errors; `k = 0` gives an empty result and `k > n` returns every point.

use crate::error::{InterpolateError, InterpolateResult};
use crate::spatial::kdtree::KdTree;
use crate::spatial::metric::Metric;
use scirs2_core::ndarray::Array2;
use scirs2_core::parallel_ops::*;

// ---------------------------------------------------------------------------
// Public API types (re-exported via mod.rs)
// ---------------------------------------------------------------------------

/// Result of a single k-NN query.
#[derive(Debug, Clone)]
pub struct KdQueryResult {
    /// Indices into the original point array (sorted nearest-first, ties by smallest index).
    pub indices: Vec<usize>,
    /// Squared Euclidean distances (same order as `indices`).
    pub distances_sq: Vec<f64>,
}

// ---------------------------------------------------------------------------
// GpuKdTree
// ---------------------------------------------------------------------------

/// K-d tree for N-dimensional nearest-neighbor queries.
///
/// Optimised for pure-f64 coordinates.  Batch queries are executed in
/// parallel using Rayon when the `parallel` feature of *scirs2-core* is
/// enabled.
///
/// # Notes
///
/// The type keeps its historical name; it is a thin adapter of
/// [`KdTree`](crate::spatial::kdtree::KdTree) (squared Euclidean metric), which is the only k-d
/// tree implementation of the crate.  The wgpu back end that
/// [`knn_auto_dispatch`](super::knn_auto_dispatch) can try is a stub that always fails, so every
/// query runs on the CPU.
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::gpu_kdtree::GpuKdTree;
///
/// let pts = vec![
///     vec![0.0f64, 0.0],
///     vec![1.0, 0.0],
///     vec![0.0, 1.0],
///     vec![1.0, 1.0],
///     vec![0.5, 0.5],
/// ];
/// let tree = GpuKdTree::new(pts).expect("build");
/// let res = tree.knn(&[0.6, 0.6], 1).expect("query");
/// assert_eq!(res.indices[0], 4); // (0.5, 0.5)
/// ```
pub struct GpuKdTree {
    /// `None` for a tree built from zero points.
    tree: Option<KdTree<f64>>,
    /// Dimensionality (number of coordinates per point); 0 for an empty tree.
    dim: usize,
}

impl GpuKdTree {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /// Build a k-d tree from `points`.
    ///
    /// Each point must have the same number of coordinates.  Returns an error
    /// if any point has a different dimension from the first, if a coordinate
    /// is not finite, or if the points have no coordinates.  No points give
    /// an empty tree.
    pub fn new(points: Vec<Vec<f64>>) -> InterpolateResult<Self> {
        Self::with_leaf_size(points, 16)
    }

    /// Build a k-d tree with a custom leaf-bucket size.
    ///
    /// Larger `leaf_size` reduces tree depth at the cost of more linear scans
    /// inside leaves.  The default of 16 is a good general-purpose value; `0`
    /// is treated as `1`.
    pub fn with_leaf_size(points: Vec<Vec<f64>>, leaf_size: usize) -> InterpolateResult<Self> {
        let leaf_size = leaf_size.max(1);

        if points.is_empty() {
            return Ok(Self { tree: None, dim: 0 });
        }

        let dim = points[0].len();
        for (i, p) in points.iter().enumerate() {
            if p.len() != dim {
                return Err(InterpolateError::InvalidInput {
                    message: format!("Point {i} has dimension {} but expected {dim}", p.len()),
                });
            }
        }
        if dim == 0 {
            return Err(InterpolateError::InvalidInput {
                message: "Points must have at least one coordinate".to_string(),
            });
        }

        let flat: Vec<f64> = points.into_iter().flatten().collect();
        let n = flat.len() / dim;
        let array =
            Array2::from_shape_vec((n, dim), flat).map_err(|e| InterpolateError::InvalidInput {
                message: format!("Invalid point array: {e}"),
            })?;
        let tree = KdTree::with_metric(array, leaf_size, Metric::SquaredEuclidean)?;
        Ok(Self {
            tree: Some(tree),
            dim,
        })
    }

    // -----------------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------------

    /// Find the `k` nearest neighbors to `query`.
    ///
    /// Returns a [`KdQueryResult`] with indices and squared distances sorted
    /// nearest-first (ties by smallest index).  If `k > n_points()`, all
    /// points are returned; `k = 0` and an empty tree give an empty result.
    ///
    /// # Errors
    ///
    /// A query of the wrong dimension or with a non-finite coordinate.
    pub fn knn(&self, query: &[f64], k: usize) -> InterpolateResult<KdQueryResult> {
        if query.len() != self.dim {
            return Err(InterpolateError::InvalidInput {
                message: format!(
                    "Query has dimension {} but tree has dimension {}",
                    query.len(),
                    self.dim
                ),
            });
        }

        let Some(tree) = &self.tree else {
            return Ok(KdQueryResult {
                indices: Vec::new(),
                distances_sq: Vec::new(),
            });
        };

        let found = tree.k_nearest_neighbors(query, k)?;
        Ok(KdQueryResult {
            indices: found.iter().map(|&(i, _)| i).collect(),
            distances_sq: found.iter().map(|&(_, d)| d).collect(),
        })
    }

    /// Parallel batch k-NN for many query points.
    ///
    /// Each query is processed independently; results are in the same order as
    /// `queries`.  Uses Rayon parallel iteration when the `parallel` feature
    /// of *scirs2-core* is active; otherwise falls back to sequential.
    pub fn knn_batch(
        &self,
        queries: &[Vec<f64>],
        k: usize,
    ) -> InterpolateResult<Vec<KdQueryResult>> {
        queries.into_par_iter().map(|q| self.knn(q, k)).collect()
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Number of points in the tree.
    pub fn n_points(&self) -> usize {
        self.tree.as_ref().map_or(0, |t| t.len())
    }

    /// Dimensionality of the points in the tree.
    pub fn dim(&self) -> usize {
        self.dim
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Brute-force k-NN reference implementation for comparison.
    fn brute_force_knn(points: &[Vec<f64>], query: &[f64], k: usize) -> Vec<usize> {
        let mut dists: Vec<(f64, usize)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let d = p.iter().zip(query).map(|(a, b)| (a - b).powi(2)).sum();
                (d, i)
            })
            .collect();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        dists[..k.min(dists.len())]
            .iter()
            .map(|(_, i)| *i)
            .collect()
    }

    #[test]
    fn test_kdtree_empty_returns_empty() {
        let tree = GpuKdTree::new(vec![]).expect("build empty");
        let res = tree.knn(&[], 1).expect("query empty");
        assert!(res.indices.is_empty());
        assert!(res.distances_sq.is_empty());
    }

    #[test]
    fn test_kdtree_single_point() {
        let pts = vec![vec![3.0_f64, 4.0]];
        let tree = GpuKdTree::new(pts).expect("build single");
        let res = tree.knn(&[0.0, 0.0], 1).expect("query");
        assert_eq!(res.indices.len(), 1);
        assert_eq!(res.indices[0], 0);
        // dist² = 9 + 16 = 25
        let expected_d = 25.0_f64;
        assert!((res.distances_sq[0] - expected_d).abs() < 1e-12);
    }

    #[test]
    fn test_kdtree_1d_finds_nearest() {
        let pts: Vec<Vec<f64>> = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
        let tree = GpuKdTree::new(pts.clone()).expect("build 1d");
        let res = tree.knn(&[2.5], 1).expect("query 1d");
        // 2.5 is equally far (0.25) from the points with indices 2 and 3: the smallest index wins
        assert_eq!(res.indices[0], 2);
        assert_eq!(res.distances_sq[0], 0.25);
    }

    #[test]
    fn test_kdtree_2d_knn_k3() {
        // 3×3 grid: indices 0..8
        // (0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(0,2),(1,2),(2,2)
        let pts: Vec<Vec<f64>> = (0..3)
            .flat_map(|r: i32| (0..3).map(move |c: i32| vec![c as f64, r as f64]))
            .collect();
        let tree = GpuKdTree::new(pts.clone()).expect("build 2d grid");

        // Query at center (1,1) — index 4
        let res = tree.knn(&[1.0, 1.0], 3).expect("knn 3 at center");
        assert_eq!(res.indices.len(), 3);
        // Nearest should be itself (dist 0) — index 4
        assert_eq!(res.indices[0], 4);
        // Next two must all have dist² = 1.0 (orthogonal neighbors)
        assert!(
            (res.distances_sq[1] - 1.0).abs() < 1e-12 || (res.distances_sq[2] - 1.0).abs() < 1e-12,
            "distances: {:?}",
            res.distances_sq
        );
    }

    #[test]
    fn test_kdtree_knn_batch_matches_brute_force() {
        use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
        let mut rng = StdRng::seed_from_u64(42);

        let n = 50_usize;
        let dim = 3_usize;
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..dim).map(|_| rng.random::<f64>()).collect())
            .collect();

        let tree = GpuKdTree::new(pts.clone()).expect("build 3d");

        let queries: Vec<Vec<f64>> = (0..20)
            .map(|_| (0..dim).map(|_| rng.random::<f64>()).collect())
            .collect();

        let k = 5;
        let batch = tree.knn_batch(&queries, k).expect("batch knn");
        assert_eq!(batch.len(), queries.len());

        for (q_idx, (res, q)) in batch.iter().zip(queries.iter()).enumerate() {
            let expected = brute_force_knn(&pts, q, k);
            // Compare sorted index sets (both should agree on the same k points)
            let mut got = res.indices.clone();
            let mut exp = expected.clone();
            got.sort_unstable();
            exp.sort_unstable();
            assert_eq!(got, exp, "query {q_idx}: tree={got:?} brute={exp:?}");
        }
    }

    #[test]
    fn test_kdtree_dimension_mismatch_errors() {
        let pts = vec![vec![1.0_f64, 2.0], vec![3.0, 4.0]];
        let tree = GpuKdTree::new(pts).expect("build");
        let err = tree.knn(&[0.0], 1);
        assert!(err.is_err(), "should error on dimension mismatch");
    }

    #[test]
    fn test_kdtree_dimension_mismatch_on_build() {
        let pts = vec![vec![1.0_f64, 2.0], vec![3.0, 4.0, 5.0]];
        let err = GpuKdTree::new(pts);
        assert!(err.is_err(), "should error when points have different dims");
    }

    #[test]
    fn test_kdtree_high_dim_correct() {
        use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
        let mut rng = StdRng::seed_from_u64(99);

        let n = 100_usize;
        let dim = 10_usize;
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..dim).map(|_| rng.random::<f64>()).collect())
            .collect();

        let tree = GpuKdTree::new(pts.clone()).expect("build 10d");
        let q: Vec<f64> = (0..dim).map(|_| rng.random::<f64>()).collect();
        let k = 7;

        let tree_res = tree.knn(&q, k).expect("knn 10d");
        let brute_res = brute_force_knn(&pts, &q, k);

        let mut got = tree_res.indices.clone();
        let mut exp = brute_res;
        got.sort_unstable();
        exp.sort_unstable();
        assert_eq!(got, exp, "10-D: tree={got:?} brute={exp:?}");
    }

    #[test]
    fn test_kdtree_k_larger_than_n() {
        let pts = vec![vec![0.0_f64], vec![1.0], vec![2.0]];
        let tree = GpuKdTree::new(pts).expect("build");
        let res = tree.knn(&[1.5], 100).expect("k > n");
        // Should return all 3 points
        assert_eq!(res.indices.len(), 3);
    }

    #[test]
    fn test_kdtree_distances_are_sorted_ascending() {
        use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
        let mut rng = StdRng::seed_from_u64(7);

        let pts: Vec<Vec<f64>> = (0..30)
            .map(|_| vec![rng.random::<f64>(), rng.random::<f64>()])
            .collect();
        let tree = GpuKdTree::new(pts).expect("build");
        let q = vec![0.5, 0.5];
        let res = tree.knn(&q, 10).expect("knn 10");
        for w in res.distances_sq.windows(2) {
            assert!(w[0] <= w[1], "distances not sorted: {:?}", res.distances_sq);
        }
    }
}
