//! Uniform filtering functions for n-dimensional arrays
//!
//! This module provides functions for applying uniform filters (also known as box filters)
//! to n-dimensional arrays.

use scirs2_core::ndarray::{Array, Array2, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply a uniform filter to an n-dimensional array
///
/// A uniform filter convolves the input with a kernel of ones, effectively computing
/// the unweighted average of the local neighborhood at each point.
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `size` - Size of the filter kernel in each dimension. If a single integer is provided,
///   it will be used for all dimensions.
/// * `mode` - Border handling mode (defaults to Reflect)
/// * `origin` - Origin of the filter kernel. Default is None, which centers the kernel.
///   Provide an array of integers with one element for each axis. As in SciPy, 0 corresponds to
///   the center `size / 2` of the kernel, and a positive value shifts the window backwards.
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array2, array};
/// use scirs2_ndimage::filters::{uniform_filter, BorderMode};
///
/// let input = array![[1.0, 2.0, 3.0],
///                     [4.0, 5.0, 6.0],
///                     [7.0, 8.0, 9.0]];
///
/// // Apply 3x3 uniform filter
/// let filtered = uniform_filter(&input, &[3, 3], None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn uniform_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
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
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }
    let size = border::window_size(size, input.ndim())?;
    let reach = border::window_reach(&size, origin)?;
    let mode = mode.unwrap_or(BorderMode::Reflect);

    // The box is separable, also with the fill value zero of the constant mode
    let mut result = input.to_owned().into_dyn();
    for (axis, (&length, &(before, _))) in size.iter().zip(&reach).enumerate() {
        if length > 1 {
            let weight = T::one()
                / T::from_usize(length).ok_or_else(|| {
                    NdimageError::ComputationError("Kernel size exceeds the float type".into())
                })?;
            result = border::correlate_axis(
                &result,
                &vec![weight; length],
                before,
                axis,
                mode,
                T::zero(),
            );
        }
    }
    result.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// Separable uniform filter (1D filtering along each axis)
///
/// The same as [`uniform_filter`], which works along one axis after the other, too.
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `size` - Size of the filter kernel in each dimension
/// * `mode` - Border handling mode (defaults to Reflect)
/// * `origin` - Origin of the filter kernel. Default is None, which centers the kernel.
///   Provide an array of integers with one element for each axis. As in SciPy, 0 corresponds to
///   the center `size / 2` of the kernel, and a positive value shifts the window backwards.
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn uniform_filter_separable<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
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
    uniform_filter(input, size, mode, origin)
}

/// Uniform filter for 2D arrays, kept for callers that give a chunk size
///
/// The result is that of [`uniform_filter`] and does not depend on `_chunk_size`.
#[allow(dead_code)]
pub fn uniform_filter_chunked<T>(
    input: &Array2<T>,
    size: &[usize],
    _chunk_size: usize,
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + Clone
        + 'static,
{
    uniform_filter(input, size, mode, origin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{array, Array3};

    // scipy.ndimage.uniform_filter([2, 8, 0, 4, 1, 9, 9, 0], size, mode, origin=origin)
    #[test]
    fn test_uniform_filter_1d() {
        let input = array![2.0, 8.0, 0.0, 4.0, 1.0, 9.0, 9.0, 0.0];
        for (size, mode, origin, expected) in [
            (
                3,
                BorderMode::Reflect,
                0,
                [12.0, 10.0, 12.0, 5.0, 14.0, 19.0, 18.0, 9.0],
            ),
            (
                3,
                BorderMode::Mirror,
                0,
                [18.0, 10.0, 12.0, 5.0, 14.0, 19.0, 18.0, 18.0],
            ),
            (
                3,
                BorderMode::Reflect,
                1,
                [12.0, 12.0, 10.0, 12.0, 5.0, 14.0, 19.0, 18.0],
            ),
            (
                4,
                BorderMode::Reflect,
                0,
                [20.0, 12.0, 14.0, 13.0, 14.0, 23.0, 19.0, 18.0],
            ),
        ] {
            let found = uniform_filter(&input, &[size], Some(mode), Some(&[origin]))
                .expect("uniform_filter");
            for (f, e) in found.iter().zip(expected) {
                assert!(
                    (f - e / size as f64).abs() < 1e-12,
                    "{size} {mode:?} {origin}: {found}"
                );
            }
        }
    }

    #[test]
    fn test_uniform_filter_2d() {
        // Create a simple 2D array
        let input = array![[1.0, 2.0], [4.0, 5.0]];

        // Apply uniform filter
        let result = uniform_filter(&input, &[2, 2], None, None).expect("Operation failed");

        // Check shape
        assert_eq!(result.shape(), input.shape());

        // scipy.ndimage.uniform_filter(input, 2)
        assert_eq!(result, array![[1.0, 1.5], [2.5, 3.0]]);
    }

    #[test]
    fn test_invalid_inputs() {
        // Create a simple array
        let input = array![[1.0, 2.0], [3.0, 4.0]];

        // Test with invalid size
        let result = uniform_filter(&input, &[0, 0], None, None);
        assert!(result.is_err());

        // Test with mismatched origin size
        let result = uniform_filter(&input, &[2, 2], None, Some(&[0, 0, 0]));
        assert!(result.is_err());
    }

    #[test]
    fn test_uniform_filter_3d() {
        // Create a small 3D array with varying values
        let mut input = Array3::<f64>::zeros((3, 3, 3));
        input[[1, 1, 1]] = 8.0;
        input[[0, 0, 0]] = 2.0;
        input[[2, 2, 2]] = 6.0;

        // Apply 3D uniform filter
        let result = uniform_filter(&input, &[2, 2, 2], None, None).expect("Operation failed");

        // Check shape is preserved
        assert_eq!(result.shape(), input.shape());

        // Check some basic properties
        // Uniform filter should produce values that are averages, so between min and max of input
        for elem in result.iter() {
            assert!(*elem >= 0.0);
            assert!(*elem <= 8.0);
        }

        // Test separable filter still works
        let result_sep =
            uniform_filter_separable(&input, &[2, 2, 2], None, None).expect("Operation failed");
        assert_eq!(result_sep.shape(), input.shape());
    }

    #[test]
    fn test_uniform_filter_4d() {
        // Test 4D arrays to ensure general n-dimensional support
        let input = scirs2_core::ndarray::Array4::<f64>::from_elem((2, 2, 2, 2), 5.0);

        let result = uniform_filter(&input, &[2, 2, 2, 2], None, None).expect("Operation failed");

        // All values should be 5.0 since input is uniform
        for elem in result.iter() {
            assert!((elem - 5.0).abs() < 1e-10);
        }
    }
}
