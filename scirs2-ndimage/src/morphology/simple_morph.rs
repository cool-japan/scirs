//! Simplified morphological operations on arrays
//!
//! This module provides simplified implementations of morphological operations that
//! focus on reliability and correctness rather than maximum flexibility.
//!
//! # Advantages
//!
//! - More reliable: Concrete implementations for specific dimensions avoid type issues
//! - More predictable: Fixed implementations with clear behavior
//! - Simpler interfaces: Fewer parameters and less complexity
//!
//! # When to Use
//!
//! Use these functions when:
//! - Working with 2D arrays (the most common case for images)
//! - You need predictable behavior and simple interfaces
//! - You want to avoid dimensionality-related issues
//!
//! # Example
//!
//! ```
//! use scirs2_core::ndarray::{Array2, array};
//! use scirs2_ndimage::morphology::simple_morph::{binary_dilation_2d, binary_erosion_2d};
//!
//! // Create a simple binary image
//! let input = array![[false, false, false, false, false],
//!                    [false, true, true, true, false],
//!                    [false, true, true, true, false],
//!                    [false, false, false, false, false]];
//!
//! // Apply dilation to expand the shape
//! let dilated = binary_dilation_2d(&input, None, None, None, None).unwrap();
//!
//! // Apply erosion to shrink the shape
//! let eroded = binary_erosion_2d(&input, None, None, None, None).unwrap();
//!
//! // Erosion followed by dilation (opening) removes small features
//! let opened = binary_erosion_2d(&input, None, None, None, None)
//!     .and_then(|eroded| binary_dilation_2d(&eroded, None, None, None, None))
//!     .unwrap();
//! ```

use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::element::{full_box, Element};
use crate::error::NdimageResult;
use crate::filters::BorderMode;

/// A given value outside of the array, else the array reflected at its edges
fn grey_border<T: Float>(border_value: Option<T>) -> (BorderMode, T) {
    match border_value {
        Some(value) => (BorderMode::Constant, value),
        None => (BorderMode::Reflect, T::zero()),
    }
}

/// The structure, or a box of three by three elements
fn element_2d(
    structure: Option<&Array2<bool>>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Element> {
    Element::from_structure(
        structure,
        || Ok(full_box(&[3, 3])),
        2,
        origin.map(|origin| origin.as_slice()),
    )
}

/// Erode a 2D grayscale array using a structuring element
///
/// Grayscale erosion replaces each pixel with the minimum value within the neighborhood
/// defined by the structuring element.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Eroded array
#[allow(dead_code)]
pub fn grey_erosion_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    let (mode, fill) = grey_border(border_value);
    let element = element_2d(structure, origin)?;
    let mut current = input.to_owned();
    for _ in 0..iterations.unwrap_or(1) {
        current = element.minimum(&current, mode, fill)?;
    }
    Ok(current)
}

/// Dilate a 2D grayscale array using a structuring element
///
/// Grayscale dilation replaces each pixel with the maximum value within the neighborhood
/// defined by the structuring element.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Dilated array
#[allow(dead_code)]
pub fn grey_dilation_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    let (mode, fill) = grey_border(border_value);
    let element = element_2d(structure, origin)?.reflected();
    let mut current = input.to_owned();
    for _ in 0..iterations.unwrap_or(1) {
        current = element.maximum(&current, mode, fill)?;
    }
    Ok(current)
}

/// Open a 2D grayscale array using a structuring element
///
/// Applies erosion followed by dilation with the same structuring element.
/// Grey opening removes bright spots/details smaller than the structuring element
/// while preserving the overall shape and brightness of larger objects.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Opened array
#[allow(dead_code)]
pub fn grey_opening_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Apply erosion first
    let eroded = grey_erosion_2d(input, structure, iterations, border_value, origin)?;

    // Then apply dilation to the result
    grey_dilation_2d(&eroded, structure, iterations, border_value, origin)
}

/// Close a 2D grayscale array using a structuring element
///
/// Applies dilation followed by erosion with the same structuring element.
/// Grey closing fills dark spots/holes smaller than the structuring element
/// while preserving the overall shape and darkness of larger features.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Closed array
#[allow(dead_code)]
pub fn grey_closing_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Apply dilation first
    let dilated = grey_dilation_2d(input, structure, iterations, border_value, origin)?;

    // Then apply erosion to the result
    grey_erosion_2d(&dilated, structure, iterations, border_value, origin)
}

/// Apply morphological gradient to a 2D grayscale array
///
/// The morphological gradient is the difference between dilation and erosion.
/// It highlights edges in images and is a powerful edge detection technique that
/// works well with irregular shapes.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Gradient array
#[allow(dead_code)]
pub fn morphological_gradient_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Apply dilation and erosion
    let dilated = grey_dilation_2d(input, structure, iterations, border_value, origin)?;
    let eroded = grey_erosion_2d(input, structure, iterations, border_value, origin)?;

    // Calculate gradient as the difference between dilation and erosion
    let mut result = Array2::zeros(input.dim());

    for i in 0..input.shape()[0] {
        for j in 0..input.shape()[1] {
            result[[i, j]] = dilated[[i, j]] - eroded[[i, j]];
        }
    }

    Ok(result)
}

/// Apply white tophat transformation to a 2D grayscale array
///
/// The white tophat is the difference between the input and the opening.
/// It extracts small bright details and features from an image, effectively
/// removing larger structures and background.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - White tophat array
#[allow(dead_code)]
pub fn white_tophat_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Apply opening
    let opened = grey_opening_2d(input, structure, iterations, border_value, origin)?;

    // Calculate white tophat as input - opened
    let mut result = Array2::zeros(input.dim());

    for i in 0..input.shape()[0] {
        for j in 0..input.shape()[1] {
            result[[i, j]] = input[[i, j]] - opened[[i, j]];
        }
    }

    Ok(result)
}

/// Apply black tophat transformation to a 2D grayscale array
///
/// The black tophat is the difference between the closing and the input.
/// It extracts small dark details and features from an image, effectively
/// highlighting holes, gaps, and dark areas surrounded by brighter regions.
///
/// # Arguments
///
/// * `input` - Input array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations to apply (if None, uses 1)
/// * `border_value` - Value of the pixels outside the image (if None, the image is reflected at its edges)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<T>>` - Black tophat array
#[allow(dead_code)]
pub fn black_tophat_2d<T>(
    input: &Array2<T>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<T>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Apply closing
    let closed = grey_closing_2d(input, structure, iterations, border_value, origin)?;

    // Calculate black tophat as closed - input
    let mut result = Array2::zeros(input.dim());

    for i in 0..input.shape()[0] {
        for j in 0..input.shape()[1] {
            result[[i, j]] = closed[[i, j]] - input[[i, j]];
        }
    }

    Ok(result)
}

/// Erode a binary array using a structuring element
///
/// Binary erosion removes pixels at the boundaries of regions of positive pixels.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations (if None, uses 1)
/// * `border_value` - Value to use for pixels outside the image (if None, uses false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<bool>>` - Eroded array
#[allow(dead_code)]
pub fn binary_erosion_2d(
    input: &Array2<bool>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<bool>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<bool>> {
    super::binary_erosion(
        input,
        Some(structure.unwrap_or(&Array2::from_elem((3, 3), true))),
        iterations,
        None,
        border_value,
        origin.map(|origin| origin.as_slice()),
        None,
    )
}

/// Dilate a binary array using a structuring element
///
/// Binary dilation adds pixels to the boundaries of regions of positive pixels.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations (if None, uses 1)
/// * `border_value` - Value to use for pixels outside the image (if None, uses false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<bool>>` - Dilated array
#[allow(dead_code)]
pub fn binary_dilation_2d(
    input: &Array2<bool>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<bool>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<bool>> {
    super::binary_dilation(
        input,
        Some(structure.unwrap_or(&Array2::from_elem((3, 3), true))),
        iterations,
        None,
        border_value,
        origin.map(|origin| origin.as_slice()),
        None,
    )
}

/// Open a binary array using a structuring element
///
/// Applies erosion followed by dilation with the same structuring element.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations (if None, uses 1)
/// * `border_value` - Value to use for pixels outside the image (if None, uses false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<bool>>` - Opened array
#[allow(dead_code)]
pub fn binary_opening_2d(
    input: &Array2<bool>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<bool>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<bool>> {
    // Apply erosion first
    let eroded = binary_erosion_2d(input, structure, iterations, border_value, origin)?;

    // Then apply dilation to the result
    binary_dilation_2d(&eroded, structure, iterations, border_value, origin)
}

/// Close a binary array using a structuring element
///
/// Applies dilation followed by erosion with the same structuring element.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element shape (if None, uses a 3x3 box)
/// * `iterations` - Number of iterations (if None, uses 1)
/// * `border_value` - Value to use for pixels outside the image (if None, uses false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array2<bool>>` - Closed array
#[allow(dead_code)]
pub fn binary_closing_2d(
    input: &Array2<bool>,
    structure: Option<&Array2<bool>>,
    iterations: Option<usize>,
    border_value: Option<bool>,
    origin: Option<&[isize; 2]>,
) -> NdimageResult<Array2<bool>> {
    // Apply dilation first
    let dilated = binary_dilation_2d(input, structure, iterations, border_value, origin)?;

    // Then apply erosion to the result
    binary_erosion_2d(&dilated, structure, iterations, border_value, origin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{s, Array2};

    #[test]
    fn test_grey_erosion_2d() {
        // Create a test array with a bright spot in the center
        let mut input = Array2::from_elem((5, 5), 1.0);
        input[[2, 2]] = 2.0;

        // Apply erosion, which should remove the bright spot
        let result = grey_erosion_2d(&input, None, None, None, None)
            .expect("grey_erosion_2d should succeed");

        // The bright center value should be eroded to match its neighbors
        assert_abs_diff_eq!(result[[2, 2]], 1.0, epsilon = 1e-10);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_grey_dilation_2d() {
        // Create a test array with a bright spot in the center
        let mut input = Array2::from_elem((5, 5), 1.0);
        input[[2, 2]] = 2.0;

        // Apply dilation, which should expand the bright spot
        let result = grey_dilation_2d(&input, None, None, None, None)
            .expect("grey_dilation_2d should succeed");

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
    fn test_grey_opening_2d() {
        // Create an image with small bright spots
        let mut input = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 2.0;
        input[[4, 4]] = 2.0;

        // Apply opening to remove the small bright spots
        let result = grey_opening_2d(&input, None, None, None, None)
            .expect("grey_opening_2d should succeed");

        // The small spots should be removed or reduced
        assert!(result[[2, 2]] < 1.5);
        assert!(result[[4, 4]] < 1.5);

        // Background should remain unchanged
        assert_abs_diff_eq!(result[[0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_grey_closing_2d() {
        // Create an image with small dark spots
        let mut input = Array2::from_elem((7, 7), 1.0);
        input[[2, 2]] = 0.0;
        input[[4, 4]] = 0.0;

        // Apply closing to fill the dark spots
        let result = grey_closing_2d(&input, None, None, None, None)
            .expect("grey_closing_2d should succeed");

        // The dark spots should be filled or partially filled
        assert!(result[[2, 2]] > 0.5);
        assert!(result[[4, 4]] > 0.5);

        // Background should remain unchanged
        assert_abs_diff_eq!(result[[0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_morphological_gradient_2d() {
        // Create a test image with a step edge
        let mut input = Array2::from_elem((7, 7), 0.0);
        input.slice_mut(s![0..7, 3..7]).fill(1.0);

        // Apply morphological gradient to detect the edge
        let result = morphological_gradient_2d(&input, None, None, None, None)
            .expect("morphological_gradient_2d should succeed");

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
    fn test_binary_erosion_2d() {
        // Test with all true values
        let input = Array2::from_elem((5, 5), true);
        let result = binary_erosion_2d(&input, None, None, None, None)
            .expect("binary_erosion_2d should succeed");

        // Border elements should be eroded, but center should remain true
        assert_eq!(result.shape(), input.shape());
        assert!(result[[2, 2]]); // Center should still be true
        assert!(result[[1, 1]]); // Inner elements should still be true
        assert!(result[[1, 3]]);
        assert!(result[[3, 1]]);
        assert!(result[[3, 3]]);

        // Edges should be eroded (false)
        assert!(!result[[0, 2]]); // Top edge
        assert!(!result[[2, 0]]); // Left edge
        assert!(!result[[4, 2]]); // Bottom edge
        assert!(!result[[2, 4]]); // Right edge
    }

    #[test]
    fn test_binary_dilation_2d() {
        // Create a 5x5 array with a single true value in the center
        let mut input = Array2::from_elem((5, 5), false);
        input[[2, 2]] = true;

        // Apply dilation
        let result = binary_dilation_2d(&input, None, None, None, None)
            .expect("binary_dilation_2d should succeed");

        // Center and direct neighbors should be true
        assert!(result[[2, 2]]); // Center
        assert!(result[[1, 2]]); // Top neighbor
        assert!(result[[2, 1]]); // Left neighbor
        assert!(result[[3, 2]]); // Bottom neighbor
        assert!(result[[2, 3]]); // Right neighbor

        // Corners should still be false
        assert!(!result[[0, 0]]);
        assert!(!result[[0, 4]]);
        assert!(!result[[4, 0]]);
        assert!(!result[[4, 4]]);
    }
}
