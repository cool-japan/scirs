//! Convolution Utilities for Filtering
//!
//! This module provides memory-efficient convolution implementations
//! with support for various border handling modes.

use scirs2_core::ndarray::{Array, ArrayView2, Ix2};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::Debug;

use super::super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Memory-efficient convolution implementation
///
/// Performs 2D convolution with specified border handling mode.
/// This implementation prioritizes memory efficiency over speed.
///
/// # Arguments
///
/// * `input` - Input 2D array to convolve
/// * `kernel` - Convolution kernel
/// * `mode` - Border handling mode for edge cases
///
/// # Returns
///
/// * `NdimageResult<Array<T, Ix2>>` - Convolved output array
#[allow(dead_code)]
pub fn memory_efficient_convolution<T>(
    input: ArrayView2<T>,
    kernel: ArrayView2<T>,
    mode: BorderMode,
) -> NdimageResult<Array<T, Ix2>>
where
    T: Float + FromPrimitive + Debug + Clone + Zero,
{
    border::convolve_all_axes(&input, &kernel, mode, T::zero())?
        .into_dimensionality::<Ix2>()
        .map_err(|_| NdimageError::DimensionError("Failed to convert back to 2D array".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_memory_efficient_convolution_identity() {
        let input = Array::from_shape_fn((4, 4), |(i, j)| (i + j) as f64);

        // Identity kernel
        let kernel =
            Array::from_shape_fn((3, 3), |(i, j)| if i == 1 && j == 1 { 1.0 } else { 0.0 });

        let result =
            memory_efficient_convolution(input.view(), kernel.view(), BorderMode::Constant)
                .expect("Operation failed");

        // Identity convolution should preserve center values
        assert_abs_diff_eq!(result[[1, 1]], input[[1, 1]], epsilon = 1e-10);
        assert_abs_diff_eq!(result[[2, 2]], input[[2, 2]], epsilon = 1e-10);
    }

    #[test]
    fn test_memory_efficient_convolution_smooth() {
        let input = Array::from_shape_fn((5, 5), |(i, j)| if i == 2 && j == 2 { 1.0 } else { 0.0 });

        // Simple smoothing kernel
        let kernel = Array::from_elem((3, 3), 1.0 / 9.0);

        let result =
            memory_efficient_convolution(input.view(), kernel.view(), BorderMode::Constant)
                .expect("Operation failed");

        // Center and immediate neighbors should have the same value due to smoothing
        // but should be greater than edge pixels that don't see the point source
        assert!((result[[2, 2]] - result[[1, 1]]).abs() < 1e-10); // Should be equal
        assert!(result[[2, 2]] > result[[0, 0]]); // Center should be > edge
        assert!(result[[2, 2]] < 1.0); // Should be less than original value due to smoothing
        assert!((result[[2, 2]] - 1.0 / 9.0).abs() < 1e-10); // Should be exactly 1/9
    }

    #[test]
    fn test_memory_efficient_convolution_different_modes() {
        let input = Array::from_shape_fn((3, 3), |(i, j)| (i * 3 + j) as f64);
        let kernel = Array::from_elem((3, 3), 1.0 / 9.0);

        // Test different border modes don't crash
        for mode in [
            BorderMode::Constant,
            BorderMode::Reflect,
            BorderMode::Nearest,
            BorderMode::Wrap,
            BorderMode::Mirror,
        ] {
            let result = memory_efficient_convolution(input.view(), kernel.view(), mode);
            assert!(result.is_ok());
            assert_eq!(result.expect("Operation failed").shape(), input.shape());
        }
    }

    #[test]
    fn test_memory_efficient_convolution_empty_kernel() {
        let input = Array::from_shape_fn((3, 3), |(i, j)| (i + j) as f64);
        let kernel = Array::zeros((0, 0));

        let result =
            memory_efficient_convolution(input.view(), kernel.view(), BorderMode::Constant);

        assert!(result.is_err());
    }
}
