//! Rank-based filtering functions for n-dimensional arrays

use scirs2_core::ndarray::{Array, ArrayView, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply a maximum filter to an n-dimensional array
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
pub fn maximum_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    // We can implement this using the rank filter with the rank set to the maximum value
    let border_mode = mode.unwrap_or(BorderMode::Reflect);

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

    // Calculate total size of the filter window
    let mut total_size = 1;
    for &s in size {
        if s == 0 {
            return Err(NdimageError::InvalidInput(
                "Kernel size cannot be zero".into(),
            ));
        }
        total_size *= s;
    }

    // For maximum filter, we use the highest rank (total_size - 1)
    rank_filter(input, total_size - 1, size, Some(border_mode))
}

/// Apply a minimum filter to an n-dimensional array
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
pub fn minimum_filter<T, D>(
    input: &Array<T, D>,
    size: &[usize],
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    // We can implement this using the rank filter with the rank set to 0
    let border_mode = mode.unwrap_or(BorderMode::Reflect);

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

    // For minimum filter, we use the lowest rank (0)
    rank_filter(input, 0, size, Some(border_mode))
}

/// Apply a percentile filter to an n-dimensional array
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `percentile` - Percentile value (0-100)
/// * `size` - Size of the filter kernel in each dimension
/// * `mode` - Border handling mode (defaults to Reflect)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn percentile_filter<T, D>(
    input: &Array<T, D>,
    percentile: f64,
    size: &[usize],
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    let border_mode = mode.unwrap_or(BorderMode::Reflect);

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

    if !(0.0..=100.0).contains(&percentile) {
        return Err(NdimageError::InvalidInput(format!(
            "Percentile must be between 0 and 100, got {}",
            percentile
        )));
    }

    // Calculate total size of the filter window
    let mut total_size = 1;
    for &s in size {
        total_size *= s;
    }

    // Calculate the rank from the percentile
    // We need to map 0% -> rank 0, 100% -> rank (total_size - 1)
    let rank = percentile_rank(percentile, total_size);

    // Sanity check on the rank (should be within bounds)
    if rank >= total_size {
        return Err(NdimageError::InvalidInput(format!(
            "Calculated rank {} is out of bounds for window of size {}",
            rank, total_size
        )));
    }

    // Use the rank filter implementation with the calculated rank
    rank_filter(input, rank, size, Some(border_mode))
}

/// Apply a percentile filter with a custom footprint to an n-dimensional array
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `percentile` - Percentile value (0-100)
/// * `footprint` - Boolean array defining the filter footprint
/// * `mode` - Border handling mode
/// * `origin` - Origin of the filter kernel
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn percentile_filter_footprint<T, D>(
    input: ArrayView<T, D>,
    percentile: f64,
    footprint: ArrayView<bool, D>,
    mode: BorderMode,
    origin: Vec<isize>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if footprint.ndim() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Footprint must have same dimensionality as input (got {} expected {})",
            footprint.ndim(),
            input.ndim()
        )));
    }

    if !(0.0..=100.0).contains(&percentile) {
        return Err(NdimageError::InvalidInput(format!(
            "Percentile must be between 0 and 100, got {}",
            percentile
        )));
    }

    if origin.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Origin must have same length as input dimensions (got {} expected {})",
            origin.len(),
            input.ndim()
        )));
    }

    // Count the number of true values in the footprint
    let total_size = footprint.iter().filter(|&&x| x).count();

    if total_size == 0 {
        return Err(NdimageError::InvalidInput(
            "Footprint cannot be empty (must have at least one true value)".into(),
        ));
    }

    // Calculate the rank from the percentile
    let rank = percentile_rank(percentile, total_size);

    // Sanity check on the rank
    if rank >= total_size {
        return Err(NdimageError::InvalidInput(format!(
            "Calculated rank {} is out of bounds for footprint of size {}",
            rank, total_size
        )));
    }

    // Use the rank filter implementation with the calculated rank
    rank_filter_footprint(input, rank, footprint, mode, origin)
}

/// Apply a rank filter with a custom footprint to an n-dimensional array
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `rank` - Rank of the element to select (0 = min, size-1 = max)
/// * `footprint` - Boolean array defining the filter footprint
/// * `mode` - Border handling mode
/// * `origin` - Origin of the filter kernel
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn rank_filter_footprint<T, D>(
    input: ArrayView<T, D>,
    rank: usize,
    footprint: ArrayView<bool, D>,
    mode: BorderMode,
    origin: Vec<isize>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if footprint.ndim() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Footprint must have same dimensionality as input (got {} expected {})",
            footprint.ndim(),
            input.ndim()
        )));
    }

    // Count the number of true values in the footprint
    let total_size = footprint.iter().filter(|&&x| x).count();

    if total_size == 0 {
        return Err(NdimageError::InvalidInput(
            "Footprint cannot be empty (must have at least one true value)".into(),
        ));
    }

    if rank >= total_size {
        return Err(NdimageError::InvalidInput(format!(
            "Rank {} is out of bounds for footprint of size {}",
            rank, total_size
        )));
    }

    let reach = border::window_reach(footprint.shape(), Some(&origin))?;
    border::map_windows(
        &input,
        footprint.shape(),
        Some(footprint.view().into_dyn()),
        &reach,
        mode,
        T::zero(),
        |window| select_rank(window, rank),
    )?
    .into_dimensionality::<D>()
    .map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// Apply a rank filter to an n-dimensional array
///
/// # Arguments
///
/// * `input` - Input array to filter
/// * `rank` - Rank of the element to select (0 = min, size-1 = max)
/// * `size` - Size of the filter kernel in each dimension
/// * `mode` - Border handling mode (defaults to Reflect)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Filtered array
#[allow(dead_code)]
pub fn rank_filter<T, D>(
    input: &Array<T, D>,
    rank: usize,
    size: &[usize],
    mode: Option<BorderMode>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + PartialOrd + Clone + Send + Sync + 'static,
    D: Dimension,
{
    let border_mode = mode.unwrap_or(BorderMode::Reflect);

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

    // Calculate total size of the filter window
    let mut total_size = 1;
    for &s in size {
        if s == 0 {
            return Err(NdimageError::InvalidInput(
                "Kernel size cannot be zero".into(),
            ));
        }
        total_size *= s;
    }

    if rank >= total_size {
        return Err(NdimageError::InvalidInput(format!(
            "Rank {} is out of bounds for window of size {}",
            rank, total_size
        )));
    }

    let reach = border::window_reach(size, None)?;
    border::map_windows(
        input,
        size,
        None,
        &reach,
        border_mode,
        T::zero(),
        |window| select_rank(window, rank),
    )?
    .into_dimensionality::<D>()
    .map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// The element of the given rank, with NaN as the largest
pub(crate) fn select_rank<T: Float>(window: &mut [T], rank: usize) -> T {
    let (_, selected, _) = window.select_nth_unstable_by(rank, |a, b| {
        a.partial_cmp(b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    });
    *selected
}

/// Rank of a percentile among `count` samples as in SciPy, which cuts off the fraction
pub(crate) fn percentile_rank(percentile: f64, count: usize) -> usize {
    ((count as f64 * percentile / 100.0) as usize).min(count - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{Array1, Array2};

    #[test]
    fn test_maximum_filter_1d() {
        // Create a 1D array
        let array = Array1::from_vec(vec![1.0, 5.0, 3.0, 4.0, 2.0]);

        // Apply maximum filter with size 3
        let result = maximum_filter(&array, &[3], None).expect("test function should succeed");

        // Expected: [5, 5, 5, 4, 4]
        assert_eq!(result.len(), array.len());
        assert_eq!(result[0], 5.0); // Max of [1, 5, 3]
        assert_eq!(result[1], 5.0); // Max of [5, 3, 4]
        assert_eq!(result[2], 5.0); // Max of [3, 4, 2]
        assert_eq!(result[3], 4.0); // Max of [4, 2, 2] (with reflect boundary)
        assert_eq!(result[4], 4.0); // Max of [2, 2, 4] (with reflect boundary)
    }

    #[test]
    fn test_minimum_filter_1d() {
        // Create a 1D array
        let array = Array1::from_vec(vec![5.0, 2.0, 3.0, 4.0, 1.0]);

        // Apply minimum filter with size 3
        let result = minimum_filter(&array, &[3], None).expect("test function should succeed");

        // Note: These are expected values with reflect boundary mode:
        // Padded input: [5.0, 5.0, 2.0, 3.0, 4.0, 1.0, 1.0]
        // Position 0: [5.0, 5.0, 2.0] -> min = 2.0
        // Position 1: [5.0, 2.0, 3.0] -> min = 2.0
        // Position 2: [2.0, 3.0, 4.0] -> min = 2.0
        // Position 3: [3.0, 4.0, 1.0] -> min = 1.0
        // Position 4: [4.0, 1.0, 1.0] -> min = 1.0

        assert_eq!(result.len(), array.len());
        assert_eq!(result[0], 2.0);
        assert_eq!(result[1], 2.0);
        assert_eq!(result[2], 2.0);
        assert_eq!(result[3], 1.0);
        assert_eq!(result[4], 1.0);
    }

    #[test]
    fn test_maximum_filter() {
        // Create a simple test image
        let mut image = Array2::zeros((5, 5));
        image[[1, 1]] = 1.0;
        image[[1, 3]] = 0.8;
        image[[3, 1]] = 0.9;
        image[[3, 3]] = 0.7;

        // Apply filter with 3x3 window
        let result = maximum_filter(&image, &[3, 3], None).expect("test function should succeed");

        // Check that result has the same shape
        assert_eq!(result.shape(), image.shape());

        // Check maximum values are propagated correctly
        assert_eq!(result[[0, 0]], 1.0); // Should contain the maximum value from the window
        assert_eq!(result[[2, 2]], 1.0); // Central point should see all values
    }

    #[test]
    fn test_minimum_filter() {
        // Create a simple test image
        let mut image = Array2::ones((5, 5));
        image[[2, 2]] = 0.0; // Center pixel has minimum value

        // Apply filter with 3x3 window
        let result = minimum_filter(&image, &[3, 3], None).expect("test function should succeed");

        // Check that result has the same shape
        assert_eq!(result.shape(), image.shape());

        // Check minimum value propagation
        // The value 0.0 should be propagated to all pixels within the 3x3 window centered at [2,2]
        for i in 1..4 {
            for j in 1..4 {
                assert_eq!(result[[i, j]], 0.0);
            }
        }

        // Corners are outside the influence zone of the minimum at (2,2).
        // With correct reflect padding, the padded corner values are reflected from
        // the interior (all 1.0), so the minimum filter gives 1.0 at the corners.
        assert_eq!(result[[0, 0]], 1.0);
        assert_eq!(result[[0, 4]], 1.0);
        assert_eq!(result[[4, 0]], 1.0);
        assert_eq!(result[[4, 4]], 1.0);
    }

    #[test]
    fn test_percentile_filter() {
        // Create a simple test array
        let array = Array1::from_vec(vec![1.0, 2.0, 3.0, 10.0, 5.0]);

        // Apply median filter (50th percentile) with size 3
        let result =
            percentile_filter(&array, 50.0, &[3], None).expect("test function should succeed");

        // Note: These are expected values with reflect boundary mode:
        // Padded input: [1.0, 1.0, 2.0, 3.0, 10.0, 5.0, 5.0]
        // Position 0: [1.0, 1.0, 2.0] -> sorted [1.0, 1.0, 2.0] -> median = 1.0
        // Position 1: [1.0, 2.0, 3.0] -> sorted [1.0, 2.0, 3.0] -> median = 2.0
        // Position 2: [2.0, 3.0, 10.0] -> sorted [2.0, 3.0, 10.0] -> median = 3.0
        // Position 3: [3.0, 10.0, 5.0] -> sorted [3.0, 5.0, 10.0] -> median = 5.0
        // Position 4: [10.0, 5.0, 5.0] -> sorted [5.0, 5.0, 10.0] -> median = 5.0

        // Check that result has the same length
        assert_eq!(result.len(), array.len());

        assert_eq!(result.to_vec(), [1.0, 2.0, 3.0, 5.0, 5.0]);
    }

    #[test]
    fn test_rank_filter() {
        // Create a simple test array
        let array = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        // Apply rank filter with rank 1 (second lowest value) and size 3
        let result = rank_filter(&array, 1, &[3], None).expect("test function should succeed");

        // Note: These are expected values with reflect boundary mode:
        // Padded input: [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0]
        // Position 0: [1.0, 1.0, 2.0] -> sorted [1.0, 1.0, 2.0] -> rank 1 = 1.0
        // Position 1: [1.0, 2.0, 3.0] -> sorted [1.0, 2.0, 3.0] -> rank 1 = 2.0
        // Position 2: [2.0, 3.0, 4.0] -> sorted [2.0, 3.0, 4.0] -> rank 1 = 3.0
        // Position 3: [3.0, 4.0, 5.0] -> sorted [3.0, 4.0, 5.0] -> rank 1 = 4.0
        // Position 4: [4.0, 5.0, 5.0] -> sorted [4.0, 5.0, 5.0] -> rank 1 = 5.0

        // Check that result has the same length
        assert_eq!(result.len(), array.len());

        assert_eq!(result.to_vec(), [1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_rank_filter_invalid_rank() {
        // Create a simple test array
        let array = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        // Try to apply rank filter with an invalid rank (3 for window size 3)
        let result = rank_filter(&array, 3, &[3], None);

        // Should get an error
        assert!(result.is_err());
    }

    #[test]
    fn test_rank_filter_3d() {
        use scirs2_core::ndarray::Array3;

        // Create a 3D test array
        let mut array = Array3::zeros((4, 4, 4));

        // Set some values to create a pattern
        array[[1, 1, 1]] = 10.0;
        array[[1, 2, 1]] = 8.0;
        array[[2, 1, 1]] = 6.0;
        array[[2, 2, 1]] = 4.0;
        array[[1, 1, 2]] = 2.0;

        // Apply maximum filter (rank = window_size - 1) with 3x3x3 window
        let window_size = 3 * 3 * 3;
        let result = rank_filter(&array, window_size - 1, &[3, 3, 3], None)
            .expect("test function should succeed");

        // Check that result has the same shape
        assert_eq!(result.shape(), array.shape());

        // The maximum value (10.0) should propagate to nearby locations
        // At position [1,1,1], the 3x3x3 window should see the maximum value 10.0
        assert_eq!(result[[1, 1, 1]], 10.0);

        // Check that the shape is preserved and no errors occur
        assert_eq!(result.ndim(), 3);
        assert_eq!(result.len(), array.len());
    }

    #[test]
    fn test_minimum_filter_3d() {
        use scirs2_core::ndarray::Array3;

        // Create a 3D test array with all ones except one zero
        let mut array = Array3::ones((4, 4, 4));
        array[[2, 2, 2]] = 0.0; // Set center to minimum value

        // Apply minimum filter with 3x3x3 window
        let result =
            minimum_filter(&array, &[3, 3, 3], None).expect("test function should succeed");

        // Check that result has the same shape
        assert_eq!(result.shape(), array.shape());

        // The minimum value (0.0) should propagate to all positions within the window
        // At position [2,2,2], the minimum should be 0.0
        assert_eq!(result[[2, 2, 2]], 0.0);

        // Positions adjacent to [2,2,2] should also see the minimum
        assert_eq!(result[[1, 2, 2]], 0.0);
        assert_eq!(result[[3, 2, 2]], 0.0);
        assert_eq!(result[[2, 1, 2]], 0.0);
        assert_eq!(result[[2, 3, 2]], 0.0);
        assert_eq!(result[[2, 2, 1]], 0.0);
        assert_eq!(result[[2, 2, 3]], 0.0);
    }

    #[test]
    fn test_percentile_filter_3d() {
        use scirs2_core::ndarray::Array3;

        // Create a 3D test array
        let array = Array3::from_shape_fn((3, 3, 3), |(i, j, k)| {
            (i * 9 + j * 3 + k) as f64 // Values from 0 to 26
        });

        // Apply 50th percentile (median) filter with 3x3x3 window
        let result = percentile_filter(&array, 50.0, &[3, 3, 3], None)
            .expect("test function should succeed");

        // Check that result has the same shape
        assert_eq!(result.shape(), array.shape());

        // Check that no errors occur and output is reasonable
        assert_eq!(result.ndim(), 3);
        assert_eq!(result.len(), array.len());

        // The result should contain finite values
        for &value in result.iter() {
            assert!(value.is_finite());
        }
    }
}
