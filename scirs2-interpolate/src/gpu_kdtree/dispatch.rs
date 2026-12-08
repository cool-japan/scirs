//! Auto-dispatch layer for GPU vs CPU k-d tree queries.
//!
//! [`knn_auto_dispatch`] inspects the size of the tree and the query batch
//! and, when both exceed the configured thresholds **and** the `gpu_kdtree`
//! cargo feature is active, tries the wgpu linear-scan back end.  That back end is a
//! stub that always fails; the CPU path then answers, and the returned
//! [`KnnDispatchOutcome`] says so (`backend`, `gpu_fallback_reason`) instead of hiding it.
//! No GPU back end is implemented.

use super::tree::{GpuKdTree, KdQueryResult};
use crate::error::InterpolateResult;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Configuration for [`knn_auto_dispatch`].
///
/// Both thresholds must be exceeded for the GPU path to be attempted.
#[derive(Debug, Clone)]
pub struct KdTreeConfig {
    /// Minimum number of points in the tree before GPU dispatch is tried.
    /// Default: 100 000.
    pub gpu_threshold_points: usize,
    /// Minimum number of query points before GPU dispatch is tried.
    /// Default: 1 000.
    pub gpu_threshold_queries: usize,
}

impl Default for KdTreeConfig {
    fn default() -> Self {
        Self {
            gpu_threshold_points: 100_000,
            gpu_threshold_queries: 1_000,
        }
    }
}

/// The back end that answered a [`knn_auto_dispatch`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnnBackend {
    /// The parallel CPU k-d tree path.
    Cpu,
    /// The wgpu linear-scan back end (feature `gpu_kdtree`; currently never returned because
    /// the back end is not implemented).
    Wgpu,
}

/// Result of [`knn_auto_dispatch`]: the answers and how they were obtained.
#[derive(Debug, Clone)]
pub struct KnnDispatchOutcome {
    /// One result per query, in query order.
    pub results: Vec<KdQueryResult>,
    /// The back end that computed `results`.
    pub backend: KnnBackend,
    /// `Some(reason)` when the GPU back end was attempted (thresholds met, feature active),
    /// failed, and the CPU path answered instead; `None` when the GPU was not attempted or
    /// answered.
    pub gpu_fallback_reason: Option<String>,
}

// ---------------------------------------------------------------------------
// Auto-dispatch
// ---------------------------------------------------------------------------

/// Compute batch k-NN, choosing the GPU or the CPU path, and report which one answered.
///
/// GPU dispatch is attempted when
/// 1. the `gpu_kdtree` cargo feature is active,
/// 2. `tree.n_points() >= config.gpu_threshold_points`, and
/// 3. `queries.len() >= config.gpu_threshold_queries`.
///
/// The wgpu back end is not implemented (it always returns an error), so with the feature
/// active and both thresholds met the CPU path answers and the outcome carries the reason
/// in [`KnnDispatchOutcome::gpu_fallback_reason`]; the results are identical either way.
///
/// # Arguments
///
/// * `tree`    - A pre-built [`GpuKdTree`].
/// * `queries` - Batch of query points; each must match `tree.dim()`.
/// * `k`       - Number of nearest neighbors to find per query.
/// * `config`  - Dispatch thresholds.
///
/// # Errors
///
/// Returns an error only when the CPU path fails (e.g. dimension mismatch, non-finite query).
pub fn knn_auto_dispatch(
    tree: &GpuKdTree,
    queries: &[Vec<f64>],
    k: usize,
    config: &KdTreeConfig,
) -> InterpolateResult<KnnDispatchOutcome> {
    let mut gpu_fallback_reason: Option<String> = None;

    // Attempt GPU path when conditions are met.
    #[cfg(feature = "gpu_kdtree")]
    if tree.n_points() >= config.gpu_threshold_points
        && queries.len() >= config.gpu_threshold_queries
    {
        match super::wgpu_linear_scan::knn_wgpu(tree, queries, k) {
            Ok(results) => {
                return Ok(KnnDispatchOutcome {
                    results,
                    backend: KnnBackend::Wgpu,
                    gpu_fallback_reason: None,
                })
            }
            Err(e) => gpu_fallback_reason = Some(e.to_string()),
        }
    }

    // `config` is only read by the GPU path.
    #[cfg(not(feature = "gpu_kdtree"))]
    let _ = config;

    // CPU path: always available.
    Ok(KnnDispatchOutcome {
        results: tree.knn_batch(queries, k)?,
        backend: KnnBackend::Cpu,
        gpu_fallback_reason,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_kdtree::GpuKdTree;

    #[test]
    fn test_knn_auto_dispatch_cpu_below_threshold() {
        // Small dataset — should always use the CPU path.
        let pts: Vec<Vec<f64>> = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.5, 0.5]];
        let tree = GpuKdTree::new(pts).expect("build");
        let queries = vec![vec![0.4_f64, 0.4]];
        let cfg = KdTreeConfig::default(); // thresholds far above 3 points

        let outcome = knn_auto_dispatch(&tree, &queries, 1, &cfg).expect("dispatch");
        assert_eq!(outcome.backend, KnnBackend::Cpu);
        assert!(outcome.gpu_fallback_reason.is_none());
        let results = outcome.results;
        assert_eq!(results.len(), 1);
        // Closest to (0.4, 0.4) is (0.5, 0.5) at dist² = 0.02
        assert_eq!(results[0].indices[0], 2);
    }

    #[test]
    fn test_knn_auto_dispatch_returns_correct_count() {
        let pts: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64, 0.0]).collect();
        let tree = GpuKdTree::new(pts).expect("build");
        let queries: Vec<Vec<f64>> = (0..5).map(|i| vec![i as f64 + 0.1, 0.0]).collect();
        let cfg = KdTreeConfig {
            gpu_threshold_points: usize::MAX,
            gpu_threshold_queries: usize::MAX,
        };

        let results = knn_auto_dispatch(&tree, &queries, 3, &cfg)
            .expect("dispatch")
            .results;
        assert_eq!(results.len(), 5);
        for r in &results {
            assert_eq!(r.indices.len(), 3);
            assert_eq!(r.distances_sq.len(), 3);
        }
    }

    #[test]
    fn test_knn_auto_dispatch_empty_queries() {
        let pts = vec![vec![1.0_f64, 2.0]];
        let tree = GpuKdTree::new(pts).expect("build");
        let outcome = knn_auto_dispatch(&tree, &[], 1, &KdTreeConfig::default())
            .expect("dispatch empty queries");
        assert!(outcome.results.is_empty());
    }

    /// The GPU back end is a stub: with the feature active and the thresholds met the CPU path
    /// answers and the outcome says why; below the thresholds nothing is attempted.
    #[cfg(feature = "gpu_kdtree")]
    #[test]
    fn test_knn_auto_dispatch_reports_gpu_fallback() {
        let pts: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64, 0.0]).collect();
        let tree = GpuKdTree::new(pts).expect("build");
        let queries = vec![vec![0.2_f64, 0.0], vec![4.9, 0.0]];
        let attempt = KdTreeConfig {
            gpu_threshold_points: 1,
            gpu_threshold_queries: 1,
        };
        let outcome = knn_auto_dispatch(&tree, &queries, 1, &attempt).expect("dispatch");
        assert_eq!(outcome.backend, KnnBackend::Cpu);
        let reason = outcome
            .gpu_fallback_reason
            .expect("fallback must be reported");
        assert!(reason.contains("not yet implemented"), "{reason}");
        assert_eq!(outcome.results[0].indices[0], 0);
        assert_eq!(outcome.results[1].indices[0], 5);

        let skip = KdTreeConfig {
            gpu_threshold_points: usize::MAX,
            gpu_threshold_queries: usize::MAX,
        };
        let outcome = knn_auto_dispatch(&tree, &queries, 1, &skip).expect("dispatch");
        assert!(outcome.gpu_fallback_reason.is_none());
    }

    #[test]
    fn test_kdtree_config_default_thresholds() {
        let cfg = KdTreeConfig::default();
        assert_eq!(cfg.gpu_threshold_points, 100_000);
        assert_eq!(cfg.gpu_threshold_queries, 1_000);
    }
}
