//! Explicit-worker-count parallel operations.
//!
//! Everything here runs on dedicated Rayon pools (through
//! `scirs2_core::parallel_ops`, see `crate::parallel::worker_pool`); Rayon
//! provides the work stealing. [`WorkStealingScheduler`] is a batch executor
//! over such a pool.

pub mod cache_aware;
pub mod core;
pub mod matrix_ops;
pub mod queue;
pub mod scheduler;

// Re-export all public types and functions for backward compatibility

// Core types
pub use core::*;

// Queue of the former hand-rolled scheduler (deprecated, unused)
#[allow(deprecated)]
pub use queue::WorkQueue;

// Scheduler implementation
pub use scheduler::WorkStealingScheduler;

// Matrix operations (all functions from the matrix_ops module)
pub use matrix_ops::*;

// Cache-aware implementations
pub use cache_aware::*;
