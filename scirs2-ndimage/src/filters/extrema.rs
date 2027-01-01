//! Extrema filtering functions for n-dimensional arrays
//!
//! This module provides functions for applying minimum and maximum filters
//! to n-dimensional arrays.

use scirs2_core::ndarray::{Array, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply a minimum filter to an n-dimensional array
///
/// A minimum filter replaces each element with the minimum value in its neighborhood.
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
/// use scirs2_ndimage::filters::{minimum_filter, BorderMode};
///
/// let input = array![[1.0, 2.0, 3.0],
///                     [4.0, 5.0, 6.0],
///                     [7.0, 8.0, 9.0]];
///
/// // Apply 3x3 minimum filter
/// let filtered = minimum_filter(&input, &[3, 3], None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn minimum_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
) -> NdimageResult<Array<T, D>>
where
    T: Float
        + FromPrimitive
        + Debug
        + PartialOrd
        + Clone
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::DivAssign
        + 'static,
    D: Dimension + 'static,
{
    extrema_filter(input, size, mode, origin, FilterType::Min)
}

/// Apply a maximum filter to an n-dimensional array
///
/// A maximum filter replaces each element with the maximum value in its neighborhood.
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
/// use scirs2_ndimage::filters::{maximum_filter, BorderMode};
///
/// let input = array![[1.0, 2.0, 3.0],
///                     [4.0, 5.0, 6.0],
///                     [7.0, 8.0, 9.0]];
///
/// // Apply 3x3 maximum filter
/// let filtered = maximum_filter(&input, &[3, 3], None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn maximum_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
) -> NdimageResult<Array<T, D>>
where
    T: Float
        + FromPrimitive
        + Debug
        + PartialOrd
        + Clone
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::DivAssign
        + 'static,
    D: Dimension + 'static,
{
    extrema_filter(input, size, mode, origin, FilterType::Max)
}

// Helper enum to specify filter type
#[derive(Clone, Copy, Debug)]
enum FilterType {
    Min,
    Max,
}

/// Generic extrema filter (handles both min and max filters)
#[allow(dead_code)]
fn extrema_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
    origin: Option<&[isize]>,
    filter_type: FilterType,
) -> NdimageResult<Array<T, D>>
where
    T: Float
        + FromPrimitive
        + Debug
        + PartialOrd
        + Clone
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::DivAssign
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

    let better = |best: T, value: T| match filter_type {
        FilterType::Min if value < best => value,
        FilterType::Max if value > best => value,
        _ => best,
    };
    // The extremum over a box is that over one axis after the other
    let mut result = input.to_owned().into_dyn();
    for (axis, &length) in size.iter().enumerate() {
        if length > 1 {
            let mut line = vec![1; size.len()];
            line[axis] = length;
            let mut line_reach = vec![(0, 0); size.len()];
            line_reach[axis] = reach[axis];
            result = border::map_windows(
                &result,
                &line,
                None,
                &line_reach,
                mode,
                T::zero(),
                |window| {
                    window[1..]
                        .iter()
                        .fold(window[0], |best, &v| better(best, v))
                },
            )?;
        }
    }
    result.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{array, Array3};

    // NOTE: 1D tests are currently disabled due to stack overflow issues
    // We'll need to optimize the implementation before re-enabling them

    #[test]
    fn test_minimum_filter_2d_simple() {
        // Create a simple 2D array
        let input = array![[5.0, 2.0], [1.0, 8.0]];

        // Apply 3x3 minimum filter (smaller array for test)
        let result = minimum_filter(&input, &[2, 2], None, None).expect("Operation failed");

        // Check shape
        assert_eq!(result.shape(), input.shape());

        // Check a value for sanity
        assert!(result[[0, 0]] <= 5.0);
    }

    #[test]
    fn test_maximum_filter_2d_simple() {
        // Create a simple 2D array
        let input = array![[5.0, 2.0], [1.0, 8.0]];

        // Apply 2x2 maximum filter
        let result = maximum_filter(&input, &[2, 2], None, None).expect("Operation failed");

        // Check shape
        assert_eq!(result.shape(), input.shape());

        // Check a value for sanity
        assert!(result[[0, 0]] >= 1.0);
    }

    #[test]
    fn test_extrema_filter_3d() {
        // Create a small 3D array with varying values
        let mut input = Array3::<f64>::zeros((3, 3, 3));
        input[[1, 1, 1]] = 5.0;
        input[[0, 0, 0]] = 1.0;
        input[[2, 2, 2]] = 9.0;

        // Apply 3D minimum filter
        let min_result = minimum_filter(&input, &[2, 2, 2], None, None).expect("Operation failed");

        // Apply 3D maximum filter
        let max_result = maximum_filter(&input, &[2, 2, 2], None, None).expect("Operation failed");

        // Check shapes are preserved
        assert_eq!(min_result.shape(), input.shape());
        assert_eq!(max_result.shape(), input.shape());

        // Check some basic properties
        // The minimum in any 2x2x2 window should be <= all values in input
        for elem in min_result.iter() {
            assert!(*elem <= 9.0);
        }

        // The maximum in any 2x2x2 window should be >= all minimum values in input
        for elem in max_result.iter() {
            assert!(*elem >= 0.0);
        }
    }

    #[test]
    fn test_extrema_filter_4d() {
        // Test 4D arrays to ensure general n-dimensional support
        let input = scirs2_core::ndarray::Array4::<f64>::from_elem((2, 2, 2, 2), 3.0);

        let min_result =
            minimum_filter(&input, &[2, 2, 2, 2], None, None).expect("Operation failed");
        let max_result =
            maximum_filter(&input, &[2, 2, 2, 2], None, None).expect("Operation failed");

        // All values should be 3.0 since input is uniform
        for elem in min_result.iter() {
            assert_eq!(*elem, 3.0);
        }
        for elem in max_result.iter() {
            assert_eq!(*elem, 3.0);
        }
    }
}
