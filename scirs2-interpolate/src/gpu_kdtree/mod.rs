//! GPU-accelerated k-d tree queries for large scattered datasets.
//!
//! This module provides a k-d tree with Rayon-parallel CPU batch queries and
//! an optional GPU dispatch path (feature `gpu_kdtree`) that routes large
//! query batches to a wgpu linear-scan kernel for small-k nearest-neighbor on
//! GPU hardware.
//!
//! # Architecture
//!
//! - **`GpuKdTree`** – an adapter of the crate's exact k-d tree
//!   ([`crate::spatial::kdtree::KdTree`]) with the squared Euclidean distance:
//!   exact answers ordered by `(squared distance, index)`, NaN is an error.
//!   Batch queries run in parallel via Rayon (gated on the `parallel` feature
//!   of scirs2-core).
//!
//! - **`knn_auto_dispatch`** – Examines the number of tree points vs. number of
//!   queries; if both exceed the configured thresholds **and** the `gpu_kdtree`
//!   feature is active, it attempts to call the wgpu linear-scan backend.  The
//!   returned [`KnnDispatchOutcome`] names the back end that answered
//!   ([`KnnBackend`]) and, when the GPU was attempted and failed, the reason
//!   (`gpu_fallback_reason`) - the fallback is reported, not silent.
//!
//! - **`wgpu_linear_scan`** (feature `gpu_kdtree` only) – a stub that always
//!   returns an error (no GPU back end is implemented); the CPU path answers.
//!
//! # Example
//!
//! ```rust
//! use scirs2_interpolate::gpu_kdtree::{GpuKdTree, KdTreeConfig, KnnBackend, knn_auto_dispatch};
//!
//! let pts: Vec<Vec<f64>> = vec![
//!     vec![0.0, 0.0],
//!     vec![1.0, 0.0],
//!     vec![0.5, 0.5],
//! ];
//! let tree = GpuKdTree::new(pts).expect("build");
//! let q = vec![vec![0.4, 0.4]];
//! let cfg = KdTreeConfig::default();
//! let outcome = knn_auto_dispatch(&tree, &q, 1, &cfg).expect("query");
//! assert_eq!(outcome.backend, KnnBackend::Cpu);
//! assert_eq!(outcome.results[0].indices[0], 2); // closest to (0.5, 0.5)
//! ```

pub mod dispatch;
pub mod tree;

#[cfg(feature = "gpu_kdtree")]
pub mod wgpu_linear_scan;

pub use dispatch::{knn_auto_dispatch, KdTreeConfig, KnnBackend, KnnDispatchOutcome};
pub use tree::{GpuKdTree, KdQueryResult};
