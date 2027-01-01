//! Statistical methods named after quantum algorithms
//!
//! Everything runs on the CPU: see [`AdvancedQuantumAnalyzer`] for what the methods compute.

mod algorithms;
pub mod functions;
pub mod quantumconfig_traits;
pub mod types;

// Re-export all types
pub use functions::*;
pub use quantumconfig_traits::*;
pub use types::*;
