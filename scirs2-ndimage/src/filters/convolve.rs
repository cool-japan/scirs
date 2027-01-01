//! Convolution functions for n-dimensional arrays

use scirs2_core::ndarray::{Array, Array1, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::{border, convolve_optimized as convolve_opt, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply a uniform filter (box filter or moving average) to an n-dimensional array
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `size` - Size of the filter kernel in each dimension
/// * `mode` - Border handling mode (defaults to Reflect)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn uniform_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
    D: Dimension + 'static,
{
    let _border_mode = mode.unwrap_or(BorderMode::Reflect);

    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if size.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Size must have same length as input dimensions (got {} expected {})",
            size.len(),
            input.ndim()
        )));
    }

    for &s in size {
        if s == 0 {
            return Err(NdimageError::InvalidInput(
                "Kernel size cannot be zero".into(),
            ));
        }
    }

    // Delegate to the full uniform filter implementation
    use super::uniform::uniform_filter as uniform_filter_impl;

    uniform_filter_impl(input, size, Some(_border_mode), None)
}

/// Convolve an n-dimensional array with a filter kernel
///
/// # Arguments
///
/// * `input` - Input array to convolve
/// * `weights` - Convolution kernel
/// * `mode` - Border handling mode (defaults to Reflect)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Convolved array
#[allow(dead_code)]
pub fn convolve<T, D, E>(
    input: &Array<T, D>,
    weights: &Array<T, E>,
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + Clone + 'static,
    D: Dimension + 'static,
    E: Dimension + 'static,
{
    let border_mode = mode.unwrap_or(BorderMode::Reflect);

    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    border::convolve_all_axes(input, weights, border_mode, T::zero())?
        .into_dimensionality::<D>()
        .map_err(|_| {
            NdimageError::DimensionError(
                "Failed to convert result back to original dimensions".into(),
            )
        })
}

/// Convolve an n-dimensional array with a filter kernel using optimized boundary handling
///
/// This version uses virtual boundary handling to avoid creating padded arrays,
/// which is more memory-efficient for large arrays.
///
/// # Arguments
///
/// * `input` - Input array to convolve
/// * `weights` - Convolution kernel
/// * `mode` - Border handling mode (defaults to Reflect)
/// * `use_optimization` - Whether to use the optimized implementation
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Convolved array
#[allow(dead_code)]
pub fn convolve_fast<T, D, E>(
    input: &Array<T, D>,
    weights: &Array<T, E>,
    mode: Option<BorderMode>,
    use_optimization: bool,
) -> NdimageResult<Array<T, D>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Clone
        + Send
        + Sync
        + 'static,
    D: Dimension + 'static,
    E: Dimension + 'static,
{
    if use_optimization {
        // Use the optimized implementation
        convolve_opt(input, weights, mode.unwrap_or(BorderMode::Reflect), None)
    } else {
        // Use the standard implementation
        convolve(input, weights, mode)
    }
}

/// Apply a 1D correlation along the specified axis
#[allow(dead_code)]
pub fn correlate1d<T, D>(
    input: &Array<T, D>,
    weights: &Array1<T>,
    axis: usize,
    mode: Option<BorderMode>,
    cval: Option<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + Clone + 'static,
    D: Dimension + 'static,
{
    let mode = mode.unwrap_or(BorderMode::Reflect);

    if axis >= input.ndim() {
        return Err(NdimageError::InvalidInput(format!(
            "Axis {} is out of bounds for array of dimension {}",
            axis,
            input.ndim()
        )));
    }

    let fill = cval.unwrap_or_else(T::zero);
    border::correlate_axis(
        input,
        &weights.to_vec(),
        weights.len() / 2,
        axis,
        mode,
        fill,
    )
    .into_dimensionality()
    .map_err(|_| {
        NdimageError::DimensionError("Failed to convert output back to original dimension".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_uniform_filter() {
        // Create a simple test image
        let image: Array2<f64> = Array2::eye(5);

        // Apply filter
        let result = uniform_filter(&image, &[3, 3], None).expect("Operation failed");

        // Check that result has the same shape
        assert_eq!(result.shape(), image.shape());
    }

    #[test]
    fn test_convolve() {
        // Create a simple test image and kernel
        let image: Array2<f64> = Array2::eye(5);
        let kernel: Array2<f64> = Array2::from_elem((3, 3), 1.0 / 9.0);

        // Apply convolution
        let result = convolve(&image, &kernel, None).expect("Operation failed");

        // Check that result has the same shape
        assert_eq!(result.shape(), image.shape());
    }
}
