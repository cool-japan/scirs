//! Enhanced System Identification with advanced algorithms
//!
//! This module provides advanced system identification methods including:
//! - Recursive identification with forgetting factors
//! - Multi-model adaptive estimation
//! - Nonlinear system identification
//! - Closed-loop identification
//! - MIMO system identification

// Core enhanced system identification modules
pub mod adaptive;
pub mod core;
pub mod recursive;
pub mod statistics;
pub mod types;

pub use adaptive::*;
pub use core::enhanced_system_identification;
pub use recursive::RecursiveSysId;
pub use statistics::jarque_bera_test;
pub use types::*;
