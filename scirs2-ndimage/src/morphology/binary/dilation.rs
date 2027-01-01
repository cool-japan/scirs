//! Binary dilation operations
//!
//! This module implements binary dilation for 1D, 2D, and n-dimensional arrays.
//! Dilation adds pixels to the boundaries of regions of positive pixels,
//! effectively expanding these regions.

use scirs2_core::ndarray::{Array, Dimension};

use crate::error::NdimageResult;
use crate::morphology::element::Element;
use crate::morphology::structuring::generate_binary_structure_dyn;

/// Dilate a binary array using a structuring element
///
/// Binary dilation adds pixels to the boundaries of regions of positive pixels,
/// effectively expanding these regions.
///
/// # Arguments
///
/// * `input` - Input binary array
/// * `structure` - Structuring element (if None, uses a box with connectivity 1)
/// * `iterations` - Number of times to apply the dilation (default: 1)
/// * `mask` - Mask array that limits the operation (if None, no mask is applied)
/// * `border_value` - Border value (default: false)
/// * `origin` - Origin of the structuring element (if None, uses the center)
/// * `_brute_force` - Without effect on the result; there is one algorithm
///
/// # Returns
///
/// * `Result<Array<bool, D>>` - Dilated array
#[allow(dead_code)]
pub fn binary_dilation<D>(
    input: &Array<bool, D>,
    structure: Option<&Array<bool, D>>,
    iterations: Option<usize>,
    mask: Option<&Array<bool, D>>,
    border_value: Option<bool>,
    origin: Option<&[isize]>,
    _brute_force: Option<bool>,
) -> NdimageResult<Array<bool, D>>
where
    D: Dimension,
{
    let cross = || generate_binary_structure_dyn(input.ndim());
    let element = Element::from_structure(structure, cross, input.ndim(), origin)?.reflected();
    let border_value = border_value.unwrap_or(false);
    element.iterate(input, iterations.unwrap_or(1), mask, |element, current| {
        let untouched = element.all_equal(current, false, border_value)?;
        Ok(untouched.mapv_into(|u| !u))
    })
}
