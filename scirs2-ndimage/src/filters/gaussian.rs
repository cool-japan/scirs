//! Gaussian filtering functions for n-dimensional arrays

use scirs2_core::ndarray::{Array, Array1, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply a Gaussian filter to an n-dimensional array of f64 values
///
/// Gaussian filtering is a fundamental image processing operation that applies a
/// Gaussian kernel to smooth the input array, reducing noise while preserving
/// edges better than simple averaging filters.
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `sigma` - Standard deviation for Gaussian kernel (controls smoothing strength)
/// * `mode` - Border handling mode (defaults to Reflect). Options include:
///   - `BorderMode::Reflect`: Reflect at the outer edge, `d c b a | a b c d | d c b a`
///   - `BorderMode::Constant`: Use a constant value outside boundaries  
///   - `BorderMode::Nearest`: Extend the edge values
///   - `BorderMode::Wrap`: Wrap around periodically
/// * `truncate` - Truncate the filter at this many standard deviations (defaults to 4.0)
///
/// # Returns
///
/// * `Result<Array<f64, D>>` - Smoothed array with same shape as input
///
/// # Examples
///
/// ## Basic 1D smoothing
/// ```no_run
/// use scirs2_core::ndarray::array;
/// use scirs2_ndimage::filters::gaussian_filter;
///
/// let data = array![1.0, 5.0, 2.0, 8.0, 3.0];
/// let smoothed = gaussian_filter(&data, 0.8, None, None).unwrap();
/// // Result will be smoother with reduced sharp transitions
/// ```
///
/// ## 2D image smoothing with different border modes
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::filters::{gaussian_filter, BorderMode};
///
/// let image = Array2::from_shape_fn((10, 10), |(i, j)| {
///     ((i * j) as f64).sin()
/// });
///
/// // Light smoothing with reflective boundaries
/// let smooth1 = gaussian_filter(&image, 1.0, Some(BorderMode::Reflect), None).unwrap();
///
/// // Heavy smoothing with constant boundaries  
/// let smooth2 = gaussian_filter(&image, 3.0, Some(BorderMode::Constant), None).unwrap();
/// ```
///
/// ## 3D volume smoothing
/// ```no_run
/// use scirs2_core::ndarray::Array3;
/// use scirs2_ndimage::filters::gaussian_filter;
///
/// let volume = Array3::from_shape_fn((20, 20, 20), |(i, j, k)| {
///     (i + j + k) as f64
/// });
///
/// let smoothed_volume = gaussian_filter(&volume, 2.0, None, None).unwrap();
/// assert_eq!(smoothed_volume.shape(), volume.shape());
/// ```
///
/// # Performance Notes
///
/// - Uses separable filtering for O(n) complexity instead of O(n²) for 2D
/// - Kernel size is automatically determined from sigma and truncate parameters
/// - For σ < 0.5, consider using other smoothing methods for better efficiency
#[allow(dead_code)]
pub fn gaussian_filter<D>(
    input: &Array<f64, D>,
    sigma: f64,
    mode: Option<BorderMode>,
    truncate: Option<f64>,
) -> NdimageResult<Array<f64, D>>
where
    D: Dimension + 'static,
{
    smooth(input, sigma, 0..input.ndim(), mode, truncate)
}

/// Apply a 1D Gaussian filter along the last axis (f64 version)
#[allow(dead_code)]
pub fn gaussian_filter1d_f64<D>(
    input: &Array<f64, D>,
    sigma: f64,
    mode: Option<BorderMode>,
    truncate: Option<f64>,
) -> NdimageResult<Array<f64, D>>
where
    D: Dimension + 'static,
{
    smooth(
        input,
        sigma,
        input.ndim().saturating_sub(1)..input.ndim(),
        mode,
        truncate,
    )
}

/// The weights of a one-dimensional Gaussian filter, with the sum 1
pub fn gaussian_kernel1d_f64(sigma: f64, truncate: f64) -> NdimageResult<Array1<f64>> {
    gaussian_kernel(sigma, truncate).map(Array1::from_vec)
}

/// Gaussian weights out to `int(truncate * sigma + 0.5)` samples on each side, as in SciPy
pub(crate) fn gaussian_kernel<T: Float + FromPrimitive>(
    sigma: T,
    truncate: T,
) -> NdimageResult<Vec<T>> {
    if !sigma.is_finite() || sigma <= T::zero() {
        return Err(NdimageError::InvalidInput("Sigma must be positive".into()));
    }
    if !truncate.is_finite() || truncate < T::zero() {
        return Err(NdimageError::InvalidInput(
            "Truncate must not be negative".into(),
        ));
    }
    let invalid = || NdimageError::ComputationError("Gaussian kernel is out of range".into());
    let half = T::from_f64(0.5).ok_or_else(invalid)?;
    let radius = (truncate * sigma + half).to_usize().ok_or_else(invalid)?;
    let mut weights = Vec::with_capacity(2 * radius + 1);
    for k in 0..=2 * radius {
        let distance = T::from_usize(k.abs_diff(radius)).ok_or_else(invalid)? / sigma;
        weights.push((-half * distance * distance).exp());
    }
    let sum = weights.iter().fold(T::zero(), |sum, &w| sum + w);
    for weight in &mut weights {
        *weight = *weight / sum;
    }
    Ok(weights)
}

/// Gaussian filter along some of the axes
fn smooth<T, D>(
    input: &Array<T, D>,
    sigma: T,
    axes: std::ops::Range<usize>,
    mode: Option<BorderMode>,
    truncate: Option<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive,
    D: Dimension,
{
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }
    let mode = mode.unwrap_or(BorderMode::Reflect);
    let truncate = match truncate {
        Some(value) => value,
        None => T::from_f64(4.0).ok_or_else(|| {
            NdimageError::ComputationError("Failed to convert 4.0 to the float type".into())
        })?,
    };
    let kernel = gaussian_kernel(sigma, truncate)?;
    let mut result = input.to_owned().into_dyn();
    for axis in axes {
        result = border::correlate_axis(&result, &kernel, kernel.len() / 2, axis, mode, T::zero());
    }
    result.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// Apply a gaussian filter to an n-dimensional array of f32 values
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `sigma` - Standard deviation for Gaussian kernel
/// * `mode` - Border handling mode (defaults to Reflect)
/// * `truncate` - Truncate the filter at this many standard deviations (defaults to 4.0)
///
/// # Returns
///
/// * `Result<Array<f32, D>>` - Filtered array
#[allow(dead_code)]
pub fn gaussian_filter_f32<D>(
    input: &Array<f32, D>,
    sigma: f32,
    mode: Option<BorderMode>,
    truncate: Option<f32>,
) -> NdimageResult<Array<f32, D>>
where
    D: Dimension + 'static,
{
    smooth(input, sigma, 0..input.ndim(), mode, truncate)
}

/// The weights of a one-dimensional Gaussian filter, with the sum 1
pub fn gaussian_kernel1d_f32(sigma: f32, truncate: f32) -> NdimageResult<Array1<f32>> {
    gaussian_kernel(sigma, truncate).map(Array1::from_vec)
}

/// Specialized Gaussian filter implementation for f64 arrays
///
/// This is a convenience function for the common case where T is f64.
/// It's useful for functions like canny_edges that need to avoid Send/Sync constraints.
#[allow(dead_code)]
pub fn gaussian_filter_f64<D>(
    input: &Array<f64, D>,
    sigma: f64,
    mode: Option<BorderMode>,
    truncate: Option<f64>,
) -> NdimageResult<Array<f64, D>>
where
    D: Dimension + 'static,
{
    // This is simply an alias for gaussian_filter now that it's specialized for f64
    gaussian_filter(input, sigma, mode, truncate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::Array1;

    #[test]
    fn test_gaussian_kernel1d() {
        let sigma = 1.0;
        let truncate = 4.0;
        let kernel = gaussian_kernel1d_f64(sigma, truncate)
            .expect("gaussian_kernel1d_f64 should succeed for test");

        // Check kernel properties
        assert_eq!(kernel.len(), 9); // 2*4 + 1 = 9

        // Check that kernel is normalized
        let sum: f64 = kernel.sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_gaussian_filter1d() {
        // Create a simple impulse signal
        let mut input = Array1::zeros(11);
        input[5] = 1.0;

        // Apply Gaussian filter
        let sigma = 1.0;
        let result = gaussian_filter1d_f64(&input, sigma, None, None)
            .expect("gaussian_filter1d_f64 should succeed for test");

        // Check that result is smoothed
        assert!(result[5] < 1.0); // Peak should be reduced
        assert!(result[4] > 0.0); // Adjacent values should be nonzero
        assert!(result[6] > 0.0);

        // Check that the total sum is preserved (within tolerance)
        let sum: f64 = result.sum();
        assert_abs_diff_eq!(sum, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_gaussian_filter_2d() {
        use scirs2_core::ndarray::Array2;

        // Create a simple 2D impulse array
        let mut input = Array2::zeros((7, 7));
        input[[3, 3]] = 1.0;

        // Apply Gaussian filter with constant border mode to avoid edge effects
        let sigma = 1.0;
        let result = gaussian_filter(&input, sigma, Some(BorderMode::Constant), None)
            .expect("gaussian_filter should succeed for test");

        // Check that result is smoothed
        assert!(result[[3, 3]] < 1.0); // Peak should be reduced
        assert!(result[[2, 3]] > 0.0); // Adjacent values should be nonzero
        assert!(result[[3, 2]] > 0.0);
        assert!(result[[4, 3]] > 0.0);
        assert!(result[[3, 4]] > 0.0);

        // Sum will be slightly less than 1.0 with constant border mode (some energy lost at borders)
        let sum: f64 = result.sum();
        assert!(sum > 0.95); // Instead of strict equality, check it's close to 1.0
        assert!(sum < 1.02); // Also check it's not too high
    }

    #[test]
    fn test_gaussian_filter_3d() {
        use scirs2_core::ndarray::Array3;

        // Create a simple 3D impulse array
        let mut input = Array3::zeros((5, 5, 5));
        input[[2, 2, 2]] = 1.0;

        // Apply Gaussian filter
        let sigma = 1.0;
        let result = gaussian_filter(&input, sigma, Some(BorderMode::Reflect), None)
            .expect("gaussian_filter should succeed for test");

        // Check that result is smoothed
        assert!(result[[2, 2, 2]] > 0.0); // Peak should have a value
        assert!(result[[1, 2, 2]] > 0.0); // Adjacent values should be nonzero
        assert!(result[[2, 1, 2]] > 0.0);
        assert!(result[[2, 2, 1]] > 0.0);
        assert!(result[[3, 2, 2]] > 0.0);
        assert!(result[[2, 3, 2]] > 0.0);
        assert!(result[[2, 2, 3]] > 0.0);

        // Print the value at the center for debugging
        println!("Gaussian 3D filter center value: {}", result[[2, 2, 2]]);

        // Sum should be approximately preserved (reflection preserves energy)
        let sum: f64 = result.sum();
        println!("Gaussian 3D filter sum: {}", sum);
        assert!(sum > 0.9);
        assert!(sum < 1.1);

        // Check that applying filter with very small sigma doesn't change the input much
        let small_sigma = 0.1;
        let small_result = gaussian_filter(&input, small_sigma, Some(BorderMode::Reflect), None)
            .expect("gaussian_filter should succeed for test");
        println!(
            "Gaussian 3D filter (small sigma) center value: {}",
            small_result[[2, 2, 2]]
        );
        assert!(small_result[[2, 2, 2]] > 0.5); // Center should retain significant value
    }
}
