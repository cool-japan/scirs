//! Optimized edge detection filters with SIMD and parallel processing
//!
//! This module provides high-performance implementations of edge detection filters
//! using SIMD instructions and parallel processing for improved performance.

use scirs2_core::ndarray::{Array2, ArrayView1, ArrayView2, Zip};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::simd_ops::SimdUnifiedOps;
use std::fmt::Debug;

use super::BorderMode;
use crate::error::{NdimageError, NdimageResult};

/// Sobel filter for views of 2D arrays, with the results of [`sobel`](super::sobel)
///
/// # Arguments
///
/// * `input` - Input 2D array
/// * `axis` - Axis along which to calculate gradient (0 for y, 1 for x)
/// * `mode` - Border handling mode (defaults to Reflect)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Gradient array
#[allow(dead_code)]
pub fn sobel_2d_optimized<T>(
    input: &ArrayView2<T>,
    axis: usize,
    mode: Option<BorderMode>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Send + Sync + 'static,
    T: SimdUnifiedOps,
{
    super::edge::sobel(&input.to_owned(), axis, mode)
}

/// Optimized Laplacian filter for edge detection
///
/// Detects edges by computing the second derivative of the image.
///
/// # Arguments
///
/// * `input` - Input 2D array
/// * `use_diagonal` - If true, uses 8-connected Laplacian, else 4-connected
/// * `mode` - Border handling mode
///
/// # Returns
///
/// * `Result<Array2<T>>` - Laplacian filtered array
#[allow(dead_code)]
pub fn laplace_2d_optimized<T>(
    input: &ArrayView2<T>,
    use_diagonal: bool,
    mode: Option<BorderMode>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Send + Sync + 'static,
    T: SimdUnifiedOps,
{
    super::edge::laplace(&input.to_owned(), mode, Some(use_diagonal))
}

/// Compute gradient magnitude from x and y gradients
///
/// # Arguments
///
/// * `grad_x` - Gradient in x direction
/// * `grad_y` - Gradient in y direction
///
/// # Returns
///
/// * `Result<Array2<T>>` - Gradient magnitude
#[allow(dead_code)]
pub fn gradient_magnitude_optimized<T>(
    grad_x: &ArrayView2<T>,
    grad_y: &ArrayView2<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Send + Sync + 'static,
    T: SimdUnifiedOps,
{
    if grad_x.dim() != grad_y.dim() {
        return Err(NdimageError::InvalidInput(
            "Gradient arrays must have the same shape".into(),
        ));
    }

    let (height, width) = grad_x.dim();
    let mut magnitude = Array2::zeros((height, width));

    // Use SIMD operations for magnitude calculation
    if height * width > 1000 && T::simd_available() {
        // Process using SIMD
        let gx_flat = grad_x.as_slice().ok_or_else(|| {
            NdimageError::ComputationError("Failed to get contiguous slice from grad_x".into())
        })?;
        let gy_flat = grad_y.as_slice().ok_or_else(|| {
            NdimageError::ComputationError("Failed to get contiguous slice from grad_y".into())
        })?;
        let mag_flat = magnitude.as_slice_mut().ok_or_else(|| {
            NdimageError::ComputationError(
                "Failed to get mutable contiguous slice from magnitude".into(),
            )
        })?;

        // Compute magnitude using available SIMD operations: sqrt(gx^2 + gy^2)
        let gx_view = ArrayView1::from(gx_flat);
        let gy_view = ArrayView1::from(gy_flat);
        let gx_squared = T::simd_mul(&gx_view, &gx_view);
        let gy_squared = T::simd_mul(&gy_view, &gy_view);
        let magnitude_squared = T::simd_add(&gx_squared.view(), &gy_squared.view());
        let magnitude_result = T::simd_sqrt(&magnitude_squared.view());
        mag_flat.copy_from_slice(magnitude_result.as_slice().expect("Operation failed"));
    } else {
        // Standard calculation for small arrays
        Zip::from(&mut magnitude)
            .and(grad_x)
            .and(grad_y)
            .for_each(|m, &gx, &gy| {
                *m = (gx * gx + gy * gy).sqrt();
            });
    }

    Ok(magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_sobel_optimized() {
        let input = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0]
        ];

        // Test x-gradient with Constant border mode (default 0) to detect edges properly
        let grad_x = sobel_2d_optimized(&input.view(), 1, Some(BorderMode::Constant))
            .expect("sobel_2d_optimized should succeed for test");

        // Edges should be detected at the boundaries of the square
        // At [1, 1], there's a transition from 0 to 1, so gradient should be positive
        assert!(grad_x[[1, 1]] > 0.0);
        // At [1, 2], there's a transition from 1 to 0, so gradient should be negative
        assert!(grad_x[[1, 2]] < 0.0);
    }

    #[test]
    fn test_laplace_optimized() {
        let input = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];

        // Test 4-connected Laplacian
        let result = laplace_2d_optimized(&input.view(), false, None)
            .expect("laplace_2d_optimized should succeed for test");

        // Center should have high response
        assert!(result[[1, 1]].abs() > 0.0);
    }

    #[test]
    fn test_gradient_magnitude() {
        let grad_x = array![[1.0, 0.0], [0.0, 1.0]];
        let grad_y = array![[0.0, 1.0], [1.0, 0.0]];

        let magnitude = gradient_magnitude_optimized(&grad_x.view(), &grad_y.view())
            .expect("gradient_magnitude_optimized should succeed for test");

        // Magnitude = sqrt(grad_x^2 + grad_y^2)
        // [0,0]: sqrt(1^2 + 0^2) = 1.0
        // [0,1]: sqrt(0^2 + 1^2) = 1.0
        // [1,0]: sqrt(0^2 + 1^2) = 1.0
        // [1,1]: sqrt(1^2 + 0^2) = 1.0
        assert!((magnitude[[0, 0]] - 1.0).abs() < 1e-6);
        assert!((magnitude[[0, 1]] - 1.0).abs() < 1e-6);
        assert!((magnitude[[1, 0]] - 1.0).abs() < 1e-6);
        assert!((magnitude[[1, 1]] - 1.0).abs() < 1e-6);
    }
}
