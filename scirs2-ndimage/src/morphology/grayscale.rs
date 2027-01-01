//! Grayscale morphological operations for arrays
//!
//! The functions take arrays of any number of dimensions. Without a border mode, the array is
//! reflected at its edges, as in SciPy.
//!
//! # Grayscale Morphological Operations
//!
//! This module implements the following grayscale morphological operations:
//!
//! - **Erosion**: Replaces each pixel with the minimum value in its neighborhood
//! - **Dilation**: Replaces each pixel with the maximum value in its neighborhood
//! - **Opening**: Erosion followed by dilation, removes small bright details
//! - **Closing**: Dilation followed by erosion, removes small dark details
//! - **Morphological Gradient**: Difference between dilation and erosion, detects edges
//! - **Morphological Laplace**: Sum of differences between input and opening/closing
//! - **White Tophat**: Difference between input and opening, extracts small bright details
//! - **Black Tophat**: Difference between closing and input, extracts small dark details

use scirs2_core::ndarray::{Array, Dimension, Zip};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::element::{full_box, Element};
use super::MorphBorderMode;
use crate::error::{NdimageError, NdimageResult};
use crate::filters::BorderMode;

/// The structure, or a box of the given size
fn grey_element<D: Dimension>(
    rank: usize,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    origin: Option<&[isize]>,
) -> NdimageResult<Element> {
    let default = || match size {
        None => Ok(full_box(&vec![3; rank])),
        Some([n]) => Ok(full_box(&vec![*n; rank])),
        Some(size) => Ok(full_box(size)),
    };
    Element::from_structure(structure, default, rank, origin)
}

/// `function` of the elements at the same place in two arrays of the same shape
fn combine<T, D>(
    first: &Array<T, D>,
    second: &Array<T, D>,
    function: impl Fn(T, T) -> T,
) -> Array<T, D>
where
    T: Float,
    D: Dimension,
{
    Zip::from(first)
        .and(second)
        .map_collect(|&a, &b| function(a, b))
}

/// Erode a grayscale array using a structuring element
///
/// Grayscale erosion replaces each pixel with the minimum value within the neighborhood
/// defined by the structuring element. This operation darkens an image and shrinks
/// bright regions.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Eroded array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::{Array2, s};
/// use scirs2_ndimage::morphology::grey_erosion;
///
/// // Create a simple 5x5 grayscale array with varying values
/// let mut input = Array2::from_elem((5, 5), 0.0);
/// input.slice_mut(s![1..4, 1..4]).fill(1.0);
/// input[[2, 2]] = 2.0;
///
/// // Apply grayscale erosion
/// let result = grey_erosion(&input, None, None, None, None, None).unwrap();
///
/// // The center value should be eroded to match its lowest neighbor (1.0)
/// assert_eq!(result[[2, 2]], 1.0);
/// ```
#[allow(dead_code)]
pub fn grey_erosion<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let mode = BorderMode::from(mode.unwrap_or(MorphBorderMode::Reflect));
    let fill = cval.unwrap_or_else(T::zero);
    grey_element(input.ndim(), size, structure, origin)?.minimum(input, mode, fill)
}

/// Dilate a grayscale array using a structuring element
///
/// Grayscale dilation replaces each pixel with the maximum value within the neighborhood
/// defined by the structuring element. This operation brightens an image and expands
/// bright regions.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Dilated array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::{Array2, s};
/// use scirs2_ndimage::morphology::grey_dilation;
///
/// // Create a simple 5x5 grayscale array with varying values
/// let mut input = Array2::from_elem((5, 5), 0.0);
/// input.slice_mut(s![1..4, 1..4]).fill(1.0);
/// input[[2, 2]] = 2.0;
///
/// // Apply grayscale dilation
/// let result = grey_dilation(&input, None, None, None, None, None).unwrap();
///
/// // The bright center value should expand to its neighbors
/// assert_eq!(result[[1, 2]], 2.0);
/// assert_eq!(result[[2, 1]], 2.0);
/// assert_eq!(result[[2, 3]], 2.0);
/// assert_eq!(result[[3, 2]], 2.0);
/// ```
#[allow(dead_code)]
pub fn grey_dilation<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let mode = BorderMode::from(mode.unwrap_or(MorphBorderMode::Reflect));
    let fill = cval.unwrap_or_else(T::zero);
    grey_element(input.ndim(), size, structure, origin)?
        .reflected()
        .maximum(input, mode, fill)
}

/// Open a grayscale array using a structuring element
///
/// Applies erosion followed by dilation with the same structuring element.
/// Grey opening removes bright spots/details smaller than the structuring element
/// while preserving the overall shape and brightness of larger objects.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Opened array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::{Array2, s};
/// use scirs2_ndimage::morphology::grey_opening;
///
/// // Create a 7x7 array with a small bright spot
/// let mut input = Array2::from_elem((7, 7), 0.0);
/// input.slice_mut(s![2..5, 2..5]).fill(1.0);
/// input[[3, 3]] = 2.0;
///
/// // Apply opening to remove the bright spot
/// let result = grey_opening(&input, None, None, None, None, None).unwrap();
///
/// // The peak value should be reduced
/// assert!(result[[3, 3]] < 2.0);
/// ```
#[allow(dead_code)]
pub fn grey_opening<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    // Apply erosion first
    let eroded = grey_erosion(input, size, structure, mode, cval, origin)?;

    // Then apply dilation to the result
    grey_dilation(&eroded, size, structure, mode, cval, origin)
}

/// Close a grayscale array using a structuring element
///
/// Applies dilation followed by erosion with the same structuring element.
/// Grey closing fills dark spots/holes smaller than the structuring element
/// while preserving the overall shape and darkness of larger features.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Closed array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::morphology::grey_closing;
///
/// // Create a 7x7 array with a dark spot
/// let mut input = Array2::from_elem((7, 7), 1.0);
/// input[[3, 3]] = 0.0;
///
/// // Apply closing to fill the dark spot
/// let result = grey_closing(&input, None, None, None, None, None).unwrap();
///
/// // The dark spot should be filled
/// assert!(result[[3, 3]] > 0.0);
/// ```
#[allow(dead_code)]
pub fn grey_closing<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    // Apply dilation first
    let dilated = grey_dilation(input, size, structure, mode, cval, origin)?;

    // Then apply erosion to the result
    grey_erosion(&dilated, size, structure, mode, cval, origin)
}

/// Apply morphological gradient to a grayscale array
///
/// The morphological gradient is the difference between dilation and erosion.
/// It highlights edges in images and is a powerful edge detection technique that
/// works well with irregular shapes.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Gradient array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::{Array2, s};
/// use scirs2_ndimage::morphology::morphological_gradient;
///
/// // Create a test image with a step edge
/// let mut input = Array2::from_elem((7, 7), 0.0);
/// input.slice_mut(s![0..7, 4..7]).fill(1.0);
///
/// // Apply morphological gradient to detect the edge
/// let result = morphological_gradient(&input, None, None, None, None, None).unwrap();
///
/// // The edge should be highlighted
/// assert!(result[[3, 3]] > 0.5);
/// ```
#[allow(dead_code)]
pub fn morphological_gradient<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let dilated = grey_dilation(input, size, structure, mode, cval, origin)?;
    let eroded = grey_erosion(input, size, structure, mode, cval, origin)?;
    Ok(combine(&dilated, &eroded, |d, e| d - e))
}

/// Apply morphological Laplace to a grayscale array
///
/// The morphological Laplace is the sum of the differences between the original
/// and the opening/closing operations. It's useful for detecting both bright
/// and dark structures simultaneously.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Laplacian array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::morphology::morphological_laplace;
///
/// // Create a test image with a peak and a valley
/// let mut input = Array2::from_elem((7, 7), 1.0);
/// input[[2, 2]] = 2.0;
/// input[[4, 4]] = 0.0;
///
/// // Apply morphological Laplace to detect both features
/// let result = morphological_laplace(&input, None, None, None, None, None).unwrap();
///
/// // Both the peak and valley should be highlighted
/// assert!(result[[2, 2]] > 0.0);
/// assert!(result[[4, 4]] > 0.0);
/// ```
#[allow(dead_code)]
pub fn morphological_laplace<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let dilated = grey_dilation(input, size, structure, mode, cval, origin)?;
    let eroded = grey_erosion(input, size, structure, mode, cval, origin)?;
    let sum = combine(&dilated, &eroded, |d, e| d + e);
    Ok(combine(&sum, input, |s, x| s - x - x))
}

/// Apply white tophat transformation to a grayscale array
///
/// The white tophat is the difference between the input and the opening.
/// It extracts small bright details and features from an image, effectively
/// removing larger structures and background.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - White tophat array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::morphology::white_tophat;
///
/// // Create an image with a background and small bright spots
/// let mut input = Array2::from_elem((7, 7), 1.0);
/// input[[2, 2]] = 2.0;
/// input[[4, 4]] = 2.0;
///
/// // Apply white tophat to extract the bright spots
/// let result = white_tophat(&input, None, None, None, None, None).unwrap();
///
/// // The bright spots should be highlighted
/// assert!(result[[2, 2]] > 0.5);
/// assert!(result[[4, 4]] > 0.5);
/// // Background should be close to zero
/// assert!(result[[3, 3]] < 0.1);
/// ```
#[allow(dead_code)]
pub fn white_tophat<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let opened = grey_opening(input, size, structure, mode, cval, origin)?;
    Ok(combine(input, &opened, |x, o| x - o))
}

/// Apply black tophat transformation to a grayscale array
///
/// The black tophat is the difference between the closing and the input.
/// It extracts small dark details and features from an image, effectively
/// highlighting holes, gaps, and dark areas surrounded by brighter regions.
///
/// # Arguments
///
/// * `input` - Input array
/// * `size` - Size of the structuring element (if None, uses a 3x3x... box)
/// * `structure` - Structuring element shape (if None, uses a box)
/// * `mode` - Border handling mode (default: Reflect)
/// * `cval` - Constant value for border (default: 0.0)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Black tophat array
///
/// # Examples
///
/// ```no_run
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::morphology::black_tophat;
///
/// // Create an image with a background and small dark spots
/// let mut input = Array2::from_elem((7, 7), 1.0);
/// input[[2, 2]] = 0.0;
/// input[[4, 4]] = 0.0;
///
/// // Apply black tophat to extract the dark spots
/// let result = black_tophat(&input, None, None, None, None, None).unwrap();
///
/// // The dark spots should be highlighted
/// assert!(result[[2, 2]] > 0.5);
/// assert!(result[[4, 4]] > 0.5);
/// // Background should be close to zero
/// assert!(result[[3, 3]] < 0.1);
/// ```
#[allow(dead_code)]
pub fn black_tophat<T, D>(
    input: &Array<T, D>,
    size: Option<&[usize]>,
    structure: Option<&Array<bool, D>>,
    mode: Option<MorphBorderMode>,
    cval: Option<T>,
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
    let closed = grey_closing(input, size, structure, mode, cval, origin)?;
    Ok(combine(&closed, input, |c, x| c - x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{s, Array2};

    #[test]
    fn test_grey_erosion() {
        // Create a test array with a bright spot in the center
        let mut input: Array2<f64> = Array2::from_elem((5, 5), 1.0);
        input[[2, 2]] = 2.0;

        // Apply erosion, which should remove the bright spot
        let result = grey_erosion(&input, None, None, None, None, None)
            .expect("grey_erosion should succeed for test");

        // The bright center value should be eroded to match its neighbors
        assert_abs_diff_eq!(result[[2, 2]], 1.0, epsilon = 1e-10);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_grey_erosion_with_constant_border() {
        // Create a test array
        let input: Array2<f64> = Array2::from_elem((5, 5), 1.0);

        // Apply erosion with zero border value
        let result = grey_erosion(
            &input,
            None,
            None,
            Some(MorphBorderMode::Constant),
            Some(0.0),
            None,
        )
        .expect("grey_erosion with constant border should succeed");

        // Border pixels should be eroded due to the constant border value
        assert_abs_diff_eq!(result[[0, 0]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[0, 4]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[4, 0]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[4, 4]], 0.0, epsilon = 1e-10);

        // Center should remain unchanged
        assert_abs_diff_eq!(result[[2, 2]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_grey_dilation() {
        // Create a test array with a bright spot in the center
        let mut input: Array2<f64> = Array2::from_elem((5, 5), 1.0);
        input[[2, 2]] = 2.0;

        // Apply dilation, which should expand the bright spot
        let result = grey_dilation(&input, None, None, None, None, None)
            .expect("grey_dilation should succeed for test");

        // The center value should still be 2.0
        assert_abs_diff_eq!(result[[2, 2]], 2.0, epsilon = 1e-10);

        // The neighbors should now also be 2.0
        assert_abs_diff_eq!(result[[1, 2]], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[2, 1]], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[3, 2]], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[[2, 3]], 2.0, epsilon = 1e-10);

        // Corners should still be 1.0
        assert_abs_diff_eq!(result[[0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_grey_opening() {
        // Create an image with small bright spots
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 2.0;
        input[[4, 4]] = 2.0;

        // Create a slightly larger structure to remove the spots
        let size = [3, 3];

        // Apply opening to remove the small bright spots
        let result = grey_opening(&input, Some(&size), None, None, None, None)
            .expect("grey_opening should succeed for test");

        // The small spots should be removed or reduced
        assert!(result[[2, 2]] < 1.5);
        assert!(result[[4, 4]] < 1.5);

        // Background should remain unchanged
        assert_abs_diff_eq!(result[[0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_grey_closing() {
        // Create an image with small dark spots
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 0.0;
        input[[4, 4]] = 0.0;

        // Apply closing to fill the dark spots
        let result = grey_closing(&input, None, None, None, None, None)
            .expect("grey_closing should succeed for test");

        // The dark spots should be filled or partially filled
        assert!(result[[2, 2]] > 0.5);
        assert!(result[[4, 4]] > 0.5);

        // Background should remain unchanged
        assert_abs_diff_eq!(result[[0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_morphological_gradient() {
        // Create a test image with a step edge
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 0.0);
        input.slice_mut(s![0..7, 3..7]).fill(1.0);

        // Apply morphological gradient to detect the edge
        let result = morphological_gradient(&input, None, None, None, None, None)
            .expect("morphological_gradient should succeed for test");

        // Edges should be highlighted
        for i in 0..7 {
            assert!(result[[i, 2]] > 0.5);
        }

        // Uniform regions should have low gradient
        for i in 0..7 {
            for j in 0..2 {
                assert_abs_diff_eq!(result[[i, j]], 0.0, epsilon = 1e-10);
            }
            for j in 4..7 {
                assert_abs_diff_eq!(result[[i, j]], 0.0, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_morphological_laplace() {
        // Create a test image with a peak and a valley
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 2.0; // Peak
        input[[4, 4]] = 0.0; // Valley

        // Apply morphological Laplace
        let result = morphological_laplace(&input, None, None, None, None, None)
            .expect("morphological_laplace should succeed for test");

        // Negative on the peak (2 + 1 - 4), positive in the valley (1 + 0 - 0)
        assert_eq!(result[[2, 2]], -1.0);
        assert_eq!(result[[4, 4]], 1.0);

        // Uniform regions should have low response
        assert!(result[[0, 0]].abs() < 0.1);
    }

    #[test]
    fn test_white_tophat() {
        // Create an image with a background and small bright spots
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 2.0;
        input[[4, 4]] = 2.0;

        // Apply white tophat to extract the bright spots
        let result = white_tophat(&input, None, None, None, None, None)
            .expect("white_tophat should succeed for test");

        // The bright spots should be highlighted
        assert!(result[[2, 2]] > 0.5);
        assert!(result[[4, 4]] > 0.5);

        // Background should be close to zero
        assert!(result[[0, 0]].abs() < 0.1);
    }

    #[test]
    fn test_black_tophat() {
        // Create an image with a background and small dark spots
        let mut input: Array2<f64> = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 0.0;
        input[[4, 4]] = 0.0;

        // Apply black tophat to extract the dark spots
        let result = black_tophat(&input, None, None, None, None, None)
            .expect("black_tophat should succeed for test");

        // The dark spots should be highlighted
        assert!(result[[2, 2]] > 0.5);
        assert!(result[[4, 4]] > 0.5);

        // Background should be close to zero
        assert!(result[[0, 0]].abs() < 0.1);
    }

    #[test]
    fn test_grey_erosion_3d() {
        // Create a 3D test array with a bright spot in the center
        let mut input: scirs2_core::ndarray::Array<f64, scirs2_core::ndarray::Ix3> =
            scirs2_core::ndarray::Array::from_elem((3, 3, 3), 1.0);
        input[[1, 1, 1]] = 2.0;

        // Apply erosion
        let result = grey_erosion(&input, None, None, None, None, None)
            .expect("grey_erosion 3D should succeed for test");

        // The bright center value should be eroded to match its neighbors
        assert_abs_diff_eq!(result[[1, 1, 1]], 1.0, epsilon = 1e-10);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_grey_dilation_3d() {
        // Create a 3D test array with a dark spot in the center
        let mut input: scirs2_core::ndarray::Array<f64, scirs2_core::ndarray::Ix3> =
            scirs2_core::ndarray::Array::from_elem((3, 3, 3), 1.0);
        input[[1, 1, 1]] = 0.0;

        // Apply dilation
        let result = grey_dilation(&input, None, None, None, None, None)
            .expect("grey_dilation 3D should succeed for test");

        // The dark center value should be dilated to match its neighbors
        assert_abs_diff_eq!(result[[1, 1, 1]], 1.0, epsilon = 1e-10);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }
}
