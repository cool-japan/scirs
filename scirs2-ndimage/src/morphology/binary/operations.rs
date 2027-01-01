//! Binary morphological compound operations
//!
//! This module implements higher-level binary morphological operations:
//! opening, closing, fill holes, and hit-or-miss transform.
//! These are built on top of the fundamental erosion and dilation operations.

use scirs2_core::ndarray::{Array, Dimension};

use super::dilation::binary_dilation;
use super::erosion::binary_erosion;
use scirs2_core::ndarray::IxDyn;

use crate::error::{NdimageError, NdimageResult};
use crate::morphology::element::{flood, Element};
use crate::morphology::structuring::generate_binary_structure_dyn;

/// Open an array using a structuring element
///
/// Applies erosion followed by dilation with the same structuring element.
/// Opening can be used to remove small objects from an image while preserving
/// the shape and size of larger objects.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element (if None, uses a box with connectivity 1)
/// * `iterations` - Number of times to apply the opening (default: 1)
/// * `mask` - Mask array that limits the operation (if None, no mask is applied)
/// * `border_value` - Border value (default: false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
/// * `brute_force` - Whether to use brute force algorithm (default: false)
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Opened array
#[allow(dead_code)]
pub fn binary_opening<D>(
    input: &Array<bool, D>,
    structure: Option<&Array<bool, D>>,
    iterations: Option<usize>,
    mask: Option<&Array<bool, D>>,
    border_value: Option<bool>,
    origin: Option<&[isize]>,
    brute_force: Option<bool>,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension + 'static,
{
    // Opening is erosion followed by dilation
    let eroded = binary_erosion(
        input,
        structure,
        iterations,
        mask,
        border_value,
        origin,
        brute_force,
    )?;

    binary_dilation(
        &eroded,
        structure,
        iterations,
        mask,
        border_value,
        origin,
        brute_force,
    )
}

/// Close an array using a structuring element
///
/// Applies dilation followed by erosion with the same structuring element.
/// Closing can be used to fill small holes and connect nearby objects.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element (if None, uses a box with connectivity 1)
/// * `iterations` - Number of times to apply the closing (default: 1)
/// * `mask` - Mask array that limits the operation (if None, no mask is applied)
/// * `border_value` - Border value (default: false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
/// * `brute_force` - Whether to use brute force algorithm (default: false)
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Closed array
#[allow(dead_code)]
pub fn binary_closing<D>(
    input: &Array<bool, D>,
    structure: Option<&Array<bool, D>>,
    iterations: Option<usize>,
    mask: Option<&Array<bool, D>>,
    border_value: Option<bool>,
    origin: Option<&[isize]>,
    brute_force: Option<bool>,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension + 'static,
{
    // Closing is dilation followed by erosion
    let dilated = binary_dilation(
        input,
        structure,
        iterations,
        mask,
        border_value,
        origin,
        brute_force,
    )?;

    binary_erosion(
        &dilated,
        structure,
        iterations,
        mask,
        border_value,
        origin,
        brute_force,
    )
}

/// Fill holes in a binary array
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element (if None, uses a box with connectivity 1)
/// * `origin` - Origin of the structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Array with filled holes
#[allow(dead_code)]
pub fn binary_fill_holes<D>(
    input: &Array<bool, D>,
    structure: Option<&Array<bool, D>>,
    origin: Option<&[isize]>,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension + 'static,
{
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }
    let cross = || generate_binary_structure_dyn(input.ndim());
    let element = Element::from_structure(structure, cross, input.ndim(), origin)?;
    // What is not a hole is reached by dilations that start outside of the array and do not
    // enter the objects
    let steps = element.steps();
    let shape = input.shape();
    let solid: Vec<bool> = input.iter().copied().collect();
    let seeds = scirs2_core::ndarray::indices(IxDyn(shape))
        .into_iter()
        .enumerate()
        .filter(|(at, position)| {
            !solid[*at]
                && steps.iter().any(|step| {
                    (0..shape.len()).any(|d| {
                        let source = position[d] as isize - step[d];
                        source < 0 || source >= shape[d] as isize
                    })
                })
        })
        .map(|(at, _)| at)
        .collect();
    let mut outside = vec![0; solid.len()];
    flood(shape, &steps, seeds, |at| !solid[at], &mut outside, 1);
    let filled = outside.into_iter().map(|o| o == 0).collect();
    Array::from_shape_vec(input.raw_dim(), filled)
        .map_err(|e| NdimageError::DimensionError(e.to_string()))
}

/// Apply a binary hit-or-miss transform to an array
///
/// The hit-or-miss transform is a morphological operation used for shape detection.
/// It combines erosion and dilation operations to find patterns in binary images.
/// The transform finds locations where the foreground structuring element "hits"
/// the foreground pixels and the background structuring element "misses" the foreground pixels.
///
/// # Arguments
///
/// * `input` - Input binary array (2D arrays only for now)
/// * `structure1` - Foreground structuring element (hits), if None uses a cross
/// * `structure2` - Background structuring element (misses), if None uses the complement of structure1
/// * `mask` - Mask array that limits the operation (if None, no mask is applied)
/// * `border_value` - Border value (default: false)
/// * `origin1` - Origin of the foreground structuring element (if None, uses the center)
/// * `origin2` - Origin of the background structuring element (if None, uses the center)
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Hit-or-miss transformed array
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_ndimage::morphology::binary_hit_or_miss;
///
/// // Create a binary image with a specific pattern
/// let mut input = Array2::from_elem((5, 5), false);
/// input[[1, 1]] = true;
/// input[[1, 2]] = true;
/// input[[1, 3]] = true; // Horizontal line
///
/// // Define a structuring element to detect horizontal lines
/// let structure1 = Array2::from_elem((1, 3), true);
///
/// // Apply hit-or-miss transform
/// let result = binary_hit_or_miss(&input, Some(&structure1), None, None, None, None, None).unwrap();
/// ```
#[allow(dead_code)]
pub fn binary_hit_or_miss<D>(
    input: &Array<bool, D>,
    structure1: Option<&Array<bool, D>>,
    structure2: Option<&Array<bool, D>>,
    mask: Option<&Array<bool, D>>,
    border_value: Option<bool>,
    origin1: Option<&[isize]>,
    origin2: Option<&[isize]>,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension + 'static,
{
    let rank = input.ndim();
    let first = match structure1 {
        Some(structure) => structure.clone().into_dyn(),
        None => generate_binary_structure_dyn(rank)?,
    };
    let second = match structure2 {
        Some(structure) => structure.clone().into_dyn(),
        None => first.mapv(|active| !active),
    };
    if first.ndim() != rank || second.ndim() != rank {
        return Err(NdimageError::DimensionError(format!(
            "Structures must have same rank as input (got {} and {} expected {rank})",
            first.ndim(),
            second.ndim()
        )));
    }
    let border_value = border_value.unwrap_or(false);
    let hit = Element::new(first, origin1)?.all_equal(input, true, border_value)?;
    let missed = Element::new(second, origin2)?.all_equal(input, false, border_value)?;
    let mut result = hit;
    result.zip_mut_with(&missed, |r, &m| *r &= m);
    if let Some(mask) = mask {
        if mask.shape() != input.shape() {
            return Err(NdimageError::DimensionError(format!(
                "Mask must have the shape of the input (got {:?} expected {:?})",
                mask.shape(),
                input.shape()
            )));
        }
        result.zip_mut_with(mask, |r, &m| *r &= m);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_binary_erosion() {
        // Test with all true values
        let input = Array2::from_elem((5, 5), true);
        let result = binary_erosion(&input, None, None, None, None, None, None)
            .expect("binary_erosion should succeed for test");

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
    fn test_binary_erosion_with_multiple_iterations() {
        // Create a 5x5 array filled with true values
        let input = Array2::from_elem((5, 5), true);

        // Apply erosion with 2 iterations
        let result = binary_erosion(&input, None, Some(2), None, None, None, None)
            .expect("binary_erosion with iterations should succeed for test");

        // Only the very center should remain true after 2 iterations
        assert!(result[[2, 2]]);

        // Elements that were true after 1 iteration should now be false
        assert!(!result[[1, 1]]);
        assert!(!result[[1, 3]]);
        assert!(!result[[3, 1]]);
        assert!(!result[[3, 3]]);
    }

    #[test]
    fn test_binary_dilation() {
        // Create a 5x5 array with a single true value in the center
        let mut input = Array2::from_elem((5, 5), false);
        input[[2, 2]] = true;

        // Apply dilation
        let result = binary_dilation(&input, None, None, None, None, None, None)
            .expect("binary_dilation should succeed for test");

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

    #[test]
    fn test_binary_opening() {
        // Create a test pattern with a small feature and a larger feature
        let mut input = Array2::from_elem((7, 7), false);

        // Small feature (2x2)
        input[[1, 1]] = true;
        input[[1, 2]] = true;
        input[[2, 1]] = true;
        input[[2, 2]] = true;

        // Larger feature (3x3)
        input[[4, 4]] = true;
        input[[4, 5]] = true;
        input[[4, 6]] = true;
        input[[5, 4]] = true;
        input[[5, 5]] = true;
        input[[5, 6]] = true;
        input[[6, 4]] = true;
        input[[6, 5]] = true;
        input[[6, 6]] = true;

        // Apply opening
        let result = binary_opening(&input, None, None, None, None, None, None)
            .expect("binary_opening should succeed for test");

        // The larger feature should survive
        assert!(result[[5, 5]]);

        // The small feature should be removed
        assert!(!result[[1, 1]]);
        assert!(!result[[1, 2]]);
        assert!(!result[[2, 1]]);
        assert!(!result[[2, 2]]);
    }

    #[test]
    fn test_binary_closing() {
        // Create a test pattern with a hole
        let mut input = Array2::from_elem((5, 5), false);

        // Create a square with a hole in the middle
        input[[1, 1]] = true;
        input[[1, 2]] = true;
        input[[1, 3]] = true;
        input[[2, 1]] = true;
        input[[2, 3]] = true;
        input[[3, 1]] = true;
        input[[3, 2]] = true;
        input[[3, 3]] = true;

        // Apply closing
        let result = binary_closing(&input, None, None, None, None, None, None)
            .expect("binary_closing should succeed for test");

        // The hole should be filled
        assert!(result[[2, 2]]);

        // Original values should be maintained
        assert!(result[[1, 1]]);
        assert!(result[[1, 2]]);
        assert!(result[[1, 3]]);
        assert!(result[[2, 1]]);
        assert!(result[[2, 3]]);
        assert!(result[[3, 1]]);
        assert!(result[[3, 2]]);
        assert!(result[[3, 3]]);
    }

    #[test]
    fn test_binary_erosion_3d() {
        // Create a 3D test array with a solid cube
        let mut input: scirs2_core::ndarray::Array<bool, scirs2_core::ndarray::Ix3> =
            scirs2_core::ndarray::Array::from_elem((3, 3, 3), false);
        // Fill the cube
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    input[[i, j, k]] = true;
                }
            }
        }

        // Apply erosion with default structure
        let result = binary_erosion(&input, None, None, None, None, None, None)
            .expect("binary_erosion 3D should succeed for test");

        // Only the center should remain true after erosion
        assert!(result[[1, 1, 1]]);

        // Edges should be eroded away
        assert!(!result[[0, 0, 0]]);
        assert!(!result[[0, 1, 1]]);
        assert!(!result[[1, 0, 1]]);
        assert!(!result[[1, 1, 0]]);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }

    #[test]
    fn test_binary_dilation_3d() {
        // Create a 3D test array with a single point
        let mut input: scirs2_core::ndarray::Array<bool, scirs2_core::ndarray::Ix3> =
            scirs2_core::ndarray::Array::from_elem((3, 3, 3), false);
        input[[1, 1, 1]] = true;

        // Apply dilation with default structure
        let result = binary_dilation(&input, None, None, None, None, None, None)
            .expect("binary_dilation 3D should succeed for test");

        // Center should remain true
        assert!(result[[1, 1, 1]]);

        // Face neighbors should be dilated
        assert!(result[[0, 1, 1]]); // top
        assert!(result[[2, 1, 1]]); // bottom
        assert!(result[[1, 0, 1]]); // left
        assert!(result[[1, 2, 1]]); // right
        assert!(result[[1, 1, 0]]); // front
        assert!(result[[1, 1, 2]]); // back

        // Corners should not be dilated with default structure (face connectivity)
        assert!(!result[[0, 0, 0]]);
        assert!(!result[[2, 2, 2]]);

        // Check that the shape is preserved
        assert_eq!(result.shape(), input.shape());
    }

    // ─── N-D hit-or-miss tests ────────────────────────────────────────────────

    #[test]
    fn test_binary_hit_or_miss_3d_basic() {
        // 3×3×3 volume with a single foreground voxel at the centre.
        // Use a minimal foreground structure (centre-only) and all-false background
        // to verify that the N-D implementation routes correctly and returns
        // the right shape.
        use scirs2_core::ndarray::Array3;

        let mut input = Array3::from_elem((5, 5, 5), false);
        input[[2, 2, 2]] = true;

        // Foreground: centre-only (a single true voxel matches any foreground point)
        let mut fg = Array3::from_elem((3, 3, 3), false);
        fg[[1, 1, 1]] = true;

        // Background: all-false (no background constraint)
        let bg = Array3::from_elem((3, 3, 3), false);

        let result = binary_hit_or_miss(
            &input,
            Some(&fg),
            Some(&bg),
            None::<&Array3<bool>>,
            None,
            None,
            None,
        )
        .expect("binary_hit_or_miss 3D should succeed");

        assert_eq!(result.shape(), input.shape(), "Shape must be preserved");

        // Only (2,2,2) has a true foreground voxel, so only it should be detected
        assert!(
            result[[2, 2, 2]],
            "Centre of isolated foreground should be detected"
        );

        // All other positions should be false
        let n_true = result.iter().filter(|&&v| v).count();
        assert_eq!(n_true, 1, "Exactly one voxel should be detected");
    }

    #[test]
    fn test_binary_hit_or_miss_3d_all_foreground() {
        // When the entire volume is foreground, the background (complement)
        // structure cannot match — result should be all false.
        use scirs2_core::ndarray::Array3;

        let input = Array3::from_elem((5, 5, 5), true);

        let result = binary_hit_or_miss(
            &input,
            None::<&Array3<bool>>,
            None::<&Array3<bool>>,
            None::<&Array3<bool>>,
            None,
            None,
            None,
        )
        .expect("binary_hit_or_miss 3D all-foreground should succeed");

        assert_eq!(result.shape(), input.shape());
        let n_true = result.iter().filter(|&&v| v).count();
        assert_eq!(
            n_true, 0,
            "No voxel should be detected when entire volume is foreground"
        );
    }

    #[test]
    fn test_binary_hit_or_miss_3d_custom_structures() {
        // Test with custom foreground and background structures in 3D.
        use scirs2_core::ndarray::Array3;

        let mut input = Array3::from_elem((5, 5, 5), false);
        // Create an isolated foreground point at (2,2,2) surrounded by background
        input[[2, 2, 2]] = true;

        // Foreground: only the centre voxel
        let mut fg = Array3::from_elem((3, 3, 3), false);
        fg[[1, 1, 1]] = true;

        // Background: only the face-adjacent voxels (should all be background=false in input)
        let mut bg = Array3::from_elem((3, 3, 3), false);
        bg[[0, 1, 1]] = true; // top face
        bg[[2, 1, 1]] = true; // bottom face
        bg[[1, 0, 1]] = true; // left face
        bg[[1, 2, 1]] = true; // right face
        bg[[1, 1, 0]] = true; // front face
        bg[[1, 1, 2]] = true; // back face

        let result = binary_hit_or_miss(
            &input,
            Some(&fg),
            Some(&bg),
            None::<&Array3<bool>>,
            None,
            None,
            None,
        )
        .expect("binary_hit_or_miss 3D custom should succeed");

        assert_eq!(result.shape(), input.shape());

        // The isolated point at (2,2,2) should be detected: foreground hits centre,
        // background verifies face neighbours are all false (which they are)
        assert!(
            result[[2, 2, 2]],
            "Isolated foreground point should be detected"
        );

        let n_true = result.iter().filter(|&&v| v).count();
        assert_eq!(n_true, 1, "Exactly one voxel should be detected");
    }
}
