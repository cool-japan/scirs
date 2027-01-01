//! Morphological operations on n-dimensional arrays
//!
//! This module provides functions for performing morphological operations on n-dimensional
//! arrays, such as erosion, dilation, opening, closing, gradient, tophat and more.
//!
//! Morphological operations are nonlinear operations that process images based on shapes.
//! They can be used for many purposes: removing noise, extracting features, detecting edges, etc.
//!
//! # Usage Recommendations
//!
//! For best results, use the following guidelines:
//!
//! 1. For 1D and 2D arrays, use the specific implementations:
//!    - For 1D arrays, the generic `binary_*` functions will automatically use optimized 1D implementations
//!    - For 2D arrays, prefer the functions in the `simple_morph` module, like `binary_erosion_2d` and `grey_dilation_2d`
//!
//! 2. For n-dimensional arrays of arbitrary dimension, use the generic functions
//!    (`binary_erosion`, `grey_dilation`, etc.)
//!
//! # Example
//!
//! ```
//! use scirs2_core::ndarray::{Array2, array};
//! use scirs2_ndimage::morphology::simple_morph::binary_erosion_2d;
//!
//! // Create a binary image
//! let input = array![[false, true, true],
//!                    [false, true, true],
//!                    [false, false, false]];
//!
//! // Apply binary erosion
//! let result = binary_erosion_2d(&input, None, None, None, None).unwrap();
//! assert_eq!(result[[1, 1]], false); // Corner pixels are eroded
//! ```

use std::fmt::Debug;

mod advanced_morph;
mod connected;
mod distance_transform;
mod distance_transform_optimized;
mod element;
pub mod morphology_optimized;
pub mod simple_morph;
mod structuring;
mod utils;

// These modules have issues, not exporting directly
mod binary;
mod grayscale;

// Public re-exports
pub use advanced_morph::*;
pub use binary::*;
pub use connected::*;
pub use distance_transform::*;
pub use distance_transform_optimized::*;
pub use grayscale::*;
pub use morphology_optimized::*;
pub use structuring::*;
pub use utils::*;

/// Border handling modes for morphological operations
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphBorderMode {
    /// Pad with constant value (default is 0 for binary morphology)
    Constant,

    /// Reflect at the outer edge of the last element: `d c b a | a b c d | d c b a`
    Reflect,

    /// Mirror at the center of the last element: `d c b | a b c d | c b a`
    Mirror,

    /// Wrap around to opposite edge (periodic)
    Wrap,

    /// Use nearest edge values
    Nearest,
}

impl From<MorphBorderMode> for crate::filters::BorderMode {
    fn from(mode: MorphBorderMode) -> Self {
        match mode {
            MorphBorderMode::Constant => Self::Constant,
            MorphBorderMode::Reflect => Self::Reflect,
            MorphBorderMode::Mirror => Self::Mirror,
            MorphBorderMode::Wrap => Self::Wrap,
            MorphBorderMode::Nearest => Self::Nearest,
        }
    }
}

/// Structuring element connectivity for binary morphology
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connectivity {
    /// Only face neighbors (4-connectivity in 2D)
    Face,

    /// Face and edge neighbors (8-connectivity in 2D)
    FaceEdge,

    /// Face, edge, and vertex neighbors (full connectivity)
    Full,
}
