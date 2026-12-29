// Discrete Wavelet Transform (DWT)
//
// This module provides implementations of the Discrete Wavelet Transform (DWT),
// inverse DWT, and associated wavelet filters. The DWT is useful for
// multi-resolution analysis, denoising, and compression of signals.
//
// The module is organized into submodules:
// - `filters`: Wavelet filter definitions and generation functions
// - `transform`: Core DWT decomposition and reconstruction functions
// - `boundary`: Signal extension methods for handling boundary conditions
// - `multiscale`: Multi-level transform functions for decomposition and reconstruction

use scirs2_core::ndarray::Array1;

#[allow(unused_imports)]
// Declare submodules
mod boundary;
mod filters;
mod multiscale;
mod transform;
pub mod utils;

// Re-export public items from submodules
pub(crate) use filters::{orthogonal, HALF_SAMPLE_PAIR};
pub use filters::{Wavelet, WaveletFilters};
pub use multiscale::{wavedec, wavedec_compat, waverec, waverec_compat};
pub(crate) use transform::{analyse, coefficient_count, sample_count, synthesise};
pub use transform::{dwt_decompose, dwt_reconstruct};

// Export types - DecompositionResult is defined below

// Re-export boundary extension for advanced users
pub use boundary::extend_signal;

/// Result of multi-level wavelet decomposition
#[derive(Debug, Clone)]
pub struct DecompositionResult {
    /// Approximation coefficients at the coarsest level
    pub approx: Array1<f64>,
    /// Detail coefficients at each level (from coarsest to finest)
    pub details: Vec<Array1<f64>>,
}

impl DecompositionResult {
    /// Create from the result of `wavedec`: the approximation, then the details from coarsest to finest
    ///
    /// # Panics
    ///
    /// Panics if `coeffs` is empty
    pub fn from_wavedec(coeffs: Vec<Vec<f64>>) -> Self {
        let mut arrays = coeffs.into_iter().map(Array1::from_vec);
        let Some(approx) = arrays.next() else {
            panic!("wavedec result must have at least 1 array");
        };
        let details = arrays.collect();
        Self { approx, details }
    }

    /// Convert back to the order of `wavedec` for the reconstruction
    pub fn to_wavedec(&self) -> Vec<Vec<f64>> {
        let arrays = std::iter::once(&self.approx).chain(&self.details);
        arrays.map(|array| array.to_vec()).collect()
    }
}
