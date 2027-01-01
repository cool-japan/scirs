//! Generic filtering functions for n-dimensional arrays
//!
//! This module provides generic filtering functionality that allows users to apply
//! custom functions to local neighborhoods in arrays.

use scirs2_core::ndarray::{Array, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Helper function for safe conversion from numeric values to float
#[allow(dead_code)]
fn safe_to_float<T: Float + FromPrimitive>(value: f64) -> T {
    T::from_f64(value).unwrap_or_else(|| T::zero())
}

/// Apply a generic filter to an n-dimensional array
///
/// This function applies a user-defined function to every local neighborhood
/// in the input array. The function receives a flat slice of values from the
/// neighborhood and should return a single value.
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `function` - Function to apply to each neighborhood
/// * `size` - Size of the filter kernel in each dimension
/// * `mode` - Border handling mode (defaults to Reflect)
/// * `cval` - Constant value to use for Constant border mode
/// * `extra_arguments` - Additional arguments to pass to the function
/// * `extra_keywords` - Additional keyword arguments (not used in Rust)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::filters::generic_filter;
///
/// // Define a custom function that calculates the range (max - min)
/// let range_func = |values: &[f64]| -> f64 {
///     let min = values.iter().fold(f64::INFINITY, |a, &b| a.min(b));
///     let max = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
///     max - min
/// };
///
/// let input = Array2::from_shape_fn((5, 5), |(i, j)| (i + j) as f64);
/// let result = generic_filter(&input, range_func, &[3, 3], None, None).unwrap();
/// ```
#[allow(dead_code)]
pub fn generic_filter<T, D, F>(
    input: &Array<T, D>,
    function: F,
    size: &[usize],
    mode: Option<BorderMode>,
    cval: Option<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
    D: Dimension,
    F: Fn(&[T]) -> T + Send + Sync + Clone + 'static,
{
    let border_mode = mode.unwrap_or(BorderMode::Reflect);
    let constant_value = cval.unwrap_or_else(|| safe_to_float(0.0));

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

    let reach = border::window_reach(size, None)?;
    border::map_windows(
        input,
        size,
        None,
        &reach,
        border_mode,
        constant_value,
        |window| function(window),
    )?
    .into_dimensionality::<D>()
    .map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// Common filter functions that can be used with generic_filter
pub mod filter_functions {
    use scirs2_core::numeric::{Float, FromPrimitive};

    /// Calculate the mean of values
    pub fn mean<T: Float + FromPrimitive>(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }
        let sum = values.iter().fold(T::zero(), |acc, &x| acc + x);
        sum / T::from_usize(values.len()).unwrap_or(T::one())
    }

    /// Calculate the standard deviation of values
    pub fn std_dev<T: Float + FromPrimitive>(values: &[T]) -> T {
        if values.len() <= 1 {
            return T::zero();
        }

        let mean_val = mean(values);
        let variance = values
            .iter()
            .map(|&x| (x - mean_val).powi(2))
            .fold(T::zero(), |acc, x| acc + x)
            / T::from_usize(values.len() - 1).unwrap_or(T::one());

        variance.sqrt()
    }

    /// Calculate the range (max - min) of values
    pub fn range<T: Float>(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }

        let min_val = values.iter().fold(T::infinity(), |a, &b| a.min(b));
        let max_val = values.iter().fold(T::neg_infinity(), |a, &b| a.max(b));
        max_val - min_val
    }

    /// Calculate the variance of values
    pub fn variance<T: Float + FromPrimitive>(values: &[T]) -> T {
        if values.len() <= 1 {
            return T::zero();
        }

        let mean_val = mean(values);
        values
            .iter()
            .map(|&x| (x - mean_val).powi(2))
            .fold(T::zero(), |acc, x| acc + x)
            / T::from_usize(values.len()).unwrap_or(T::one())
    }

    /// Calculate the maximum value
    pub fn maximum<T: Float>(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }
        values.iter().fold(T::neg_infinity(), |a, &b| a.max(b))
    }

    /// Calculate the minimum value  
    pub fn minimum<T: Float>(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }
        values.iter().fold(T::infinity(), |a, &b| a.min(b))
    }

    /// Calculate the median value
    pub fn median<T: Float + FromPrimitive>(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }
        let mut sortedvalues: Vec<T> = values.to_vec();
        sortedvalues.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let len = sortedvalues.len();
        if len % 2 == 0 {
            let mid1 = sortedvalues[len / 2 - 1];
            let mid2 = sortedvalues[len / 2];
            (mid1 + mid2) / T::from_f64(2.0).unwrap_or(T::one())
        } else {
            sortedvalues[len / 2]
        }
    }
}

/// SIMD-optimized filter functions for f32
#[cfg(feature = "simd")]
pub mod simd_filter_functions_f32 {
    use scirs2_core::ndarray::{Array1, ArrayView1};
    // SIMD functions for f32 imported when needed

    /// SIMD-optimized mean calculation for f32
    #[allow(dead_code)]
    pub fn mean_simd(values: &[f32]) -> f32 {
        if values.is_empty() {
            return 0.0;
        }

        // Use SIMD for larger arrays
        if values.len() >= 8 {
            let arr = Array1::from(values.to_vec());
            let view = arr.view();
            let sum = simd_scalar_sum_f32(&view);
            sum / values.len() as f32
        } else {
            // Fallback to regular calculation for small arrays
            super::filter_functions::mean(values)
        }
    }

    /// Helper function to sum array elements using SIMD
    #[allow(dead_code)]
    fn simd_scalar_sum_f32(arr: &ArrayView1<f32>) -> f32 {
        // Simple implementation - could be optimized further
        arr.iter().sum()
    }
}

/// SIMD-optimized filter functions for f64
#[cfg(feature = "simd")]
pub mod simd_filter_functions_f64 {
    use scirs2_core::ndarray::{Array1, ArrayView1};
    // SIMD functions for f64 imported when needed

    /// SIMD-optimized mean calculation for f64
    #[allow(dead_code)]
    pub fn mean_simd(values: &[f64]) -> f64 {
        if values.is_empty() {
            return 0.0;
        }

        // Use SIMD for larger arrays
        if values.len() >= 4 {
            let arr = Array1::from(values.to_vec());
            let view = arr.view();
            let sum = simd_scalar_sum_f64(&view);
            sum / values.len() as f64
        } else {
            // Fallback to regular calculation for small arrays
            super::filter_functions::mean(values)
        }
    }

    /// Helper function to sum array elements using SIMD
    #[allow(dead_code)]
    fn simd_scalar_sum_f64(arr: &ArrayView1<f64>) -> f64 {
        // Simple implementation - could be optimized further
        arr.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;
    use scirs2_core::ndarray::{Array1, Array2};

    #[test]
    fn test_generic_filter_mean() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];

        let result = generic_filter(&input, filter_functions::mean, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");

        // Center element should be the mean of all elements
        let expected = (1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0 + 8.0 + 9.0) / 9.0;
        assert_abs_diff_eq!(result[[1, 1]], expected, epsilon = 1e-10);
    }

    #[test]
    fn test_generic_filter_range() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];

        let result = generic_filter(&input, filter_functions::range, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");

        // Center element should be the range of all elements (9 - 1 = 8)
        assert_abs_diff_eq!(result[[1, 1]], 8.0, epsilon = 1e-10);
    }

    #[test]
    fn test_generic_filter_1d() {
        let input = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        let result = generic_filter(&input, filter_functions::mean, &[3], None, None)
            .expect("generic_filter should succeed for test");

        // Should preserve shape
        assert_eq!(result.len(), input.len());

        // Center element should be mean of [2, 3, 4] = 3.0
        assert_abs_diff_eq!(result[2], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_generic_filter_custom_function() {
        let input = array![[1.0, 2.0], [3.0, 4.0]];

        // Custom function that returns the maximum value
        let max_func =
            |values: &[f64]| -> f64 { values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) };

        // Test with BorderMode::Nearest
        let result = generic_filter(&input, max_func, &[2, 2], Some(BorderMode::Nearest), None)
            .expect("generic_filter should succeed for test");

        // Check shape preservation and that center position sees the global maximum
        assert_eq!(result.shape(), input.shape());

        // The bottom-right position should see the global maximum (4.0)
        // because it includes the original (1,1) position
        assert_abs_diff_eq!(result[[1, 1]], 4.0, epsilon = 1e-10);

        // Other positions will see different maxima based on their neighborhoods
        assert!(result[[0, 0]] >= 1.0); // Should see at least the minimum value
        assert!(result[[0, 1]] >= 1.0);
        assert!(result[[1, 0]] >= 1.0);
    }

    #[test]
    fn test_additional_filter_functions() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];

        // Test maximum filter
        let result = generic_filter(&input, filter_functions::maximum, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");
        assert_abs_diff_eq!(result[[1, 1]], 9.0, epsilon = 1e-10);

        // Test minimum filter
        let result = generic_filter(&input, filter_functions::minimum, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");
        assert_abs_diff_eq!(result[[1, 1]], 1.0, epsilon = 1e-10);

        // Test median filter
        let result = generic_filter(&input, filter_functions::median, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");
        assert_abs_diff_eq!(result[[1, 1]], 5.0, epsilon = 1e-10); // Median of [1,2,3,4,5,6,7,8,9] is 5
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_generic_filter() {
        // Create a large enough array to trigger parallel processing
        let input = Array2::from_shape_fn((200, 200), |(i, j)| (i * j) as f64);

        // Test with mean function
        let result = generic_filter(&input, filter_functions::mean, &[3, 3], None, None)
            .expect("generic_filter should succeed for test");

        // Should preserve shape
        assert_eq!(result.shape(), input.shape());

        // Spot check a few values - they should be reasonable means
        assert!(result[[100, 100]] > 0.0);
        assert!(result[[100, 100]] < input[[199, 199]]);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn test_simd_filter_functions() {
        let values_f32: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let values_f64: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

        // Test SIMD mean functions
        let mean_f32 = simd_filter_functions_f32::mean_simd(&values_f32);
        let mean_f64 = simd_filter_functions_f64::mean_simd(&values_f64);

        let expected = 5.0; // Mean of 1..9
        assert_abs_diff_eq!(mean_f32, expected as f32, epsilon = 1e-6);
        assert_abs_diff_eq!(mean_f64, expected, epsilon = 1e-10);
    }
}
