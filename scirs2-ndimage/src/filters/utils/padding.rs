//! Array Padding Utilities for Filtering
//!
//! This module provides comprehensive array padding functionality with support for
//! various border handling modes including constant, reflect, mirror, wrap, and nearest.
//! Supports 1D, 2D, and n-dimensional arrays with efficient padding algorithms.

use scirs2_core::ndarray::{Array, Axis, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Apply padding to an array based on the specified border mode
///
/// # Arguments
///
/// * `input` - Input array to pad
/// * `pad_width` - Width of padding in each dimension (before, after)
/// * `mode` - Border handling mode
/// * `constant_value` - Value to use for constant mode
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Padded array
#[allow(dead_code)]
pub fn pad_array<T, D>(
    input: &Array<T, D>,
    pad_width: &[(usize, usize)],
    mode: &BorderMode,
    constant_value: Option<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + Clone,
    D: Dimension,
{
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if pad_width.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Pad width must have same length as input dimensions (got {} expected {})",
            pad_width.len(),
            input.ndim()
        )));
    }

    // Only the constant mode has a value for an axis without elements
    if *mode != BorderMode::Constant
        && pad_width
            .iter()
            .zip(input.shape())
            .any(|(&(before, after), &len)| len == 0 && before + after > 0)
    {
        return Err(NdimageError::InvalidInput(
            "An empty axis can only be padded in constant mode".into(),
        ));
    }

    let fill = constant_value.unwrap_or_else(T::zero);
    border::extend(input, pad_width, *mode, fill)
        .into_dimensionality::<D>()
        .map_err(|_| NdimageError::DimensionError("Could not create dimension from shape".into()))
}

/// Get a window of an array centered at a specific index
///
/// # Arguments
///
/// * `input` - Input array
/// * `center` - Center index of the window
/// * `window_size` - Size of the window in each dimension
/// * `mode` - Border handling mode
/// * `constant_value` - Value to use for constant mode
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Window array
#[allow(dead_code)]
pub fn get_window<T, D>(
    input: &Array<T, D>,
    center: &[usize],
    window_size: &[usize],
    mode: &BorderMode,
    value: Option<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + Clone,
    D: Dimension,
{
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if center.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Center index must have same length as input dimensions (got {} expected {})",
            center.len(),
            input.ndim()
        )));
    }

    if window_size.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Window size must have same length as input dimensions (got {} expected {})",
            window_size.len(),
            input.ndim()
        )));
    }

    let fill = value.unwrap_or_else(T::zero);
    let mut window = input.to_owned().into_dyn();
    for (axis, (&middle, &size)) in center.iter().zip(window_size).enumerate() {
        let len = window.len_of(Axis(axis));
        let first = middle as isize - (size / 2) as isize;
        let mut shape = window.shape().to_vec();
        shape[axis] = size;
        let mut cut = Array::from_elem(shape, fill);
        for (k, mut target) in cut.axis_iter_mut(Axis(axis)).enumerate() {
            if let Some(source) = mode.source_index(first + k as isize, len) {
                target.assign(&window.index_axis(Axis(axis), source));
            }
        }
        window = cut;
    }

    window.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert window to original dimensions".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{Array1, Array2, Array3, IxDyn};

    #[test]
    fn test_pad_array_no_padding() {
        // Create a simple test array
        let array: Array2<f64> = Array2::eye(3);

        // Apply padding with zero width
        let pad_width = vec![(0, 0), (0, 0)];
        let result = pad_array(&array, &pad_width, &BorderMode::Constant, None)
            .expect("pad_array should succeed for no padding test");

        // Check that result has the same shape (no padding)
        assert_eq!(result.shape(), array.shape());
    }

    #[test]
    fn test_pad_array_constant_mode_1d() {
        // Create a simple 1D array
        let array = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        // Apply constant padding
        let pad_width = vec![(2, 1)];
        let result = pad_array(&array, &pad_width, &BorderMode::Constant, Some(0.0))
            .expect("pad_array should succeed for 1D constant mode test");

        // Expected: [0, 0, 1, 2, 3, 0]
        assert_eq!(result.len(), 6);
        assert_eq!(result[0], 0.0);
        assert_eq!(result[1], 0.0);
        assert_eq!(result[2], 1.0);
        assert_eq!(result[3], 2.0);
        assert_eq!(result[4], 3.0);
        assert_eq!(result[5], 0.0);
    }

    #[test]
    fn test_pad_array_reflect_mode_1d() {
        // Create a simple 1D array
        let array = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        // Apply reflect padding
        let pad_width = vec![(2, 2)];
        let result = pad_array(&array, &pad_width, &BorderMode::Reflect, None)
            .expect("pad_array should succeed for 1D reflect mode test");

        // Expected: [2, 1, 1, 2, 3, 3, 2], numpy.pad with "symmetric"
        assert_eq!(result.len(), 7);
        assert_eq!(result[0], 2.0);
        assert_eq!(result[1], 1.0);
        // Original array (1, 2, 3)
        assert_eq!(result[2], 1.0);
        assert_eq!(result[3], 2.0);
        assert_eq!(result[4], 3.0);
        assert_eq!(result[5], 3.0);
        assert_eq!(result[6], 2.0);
    }

    #[test]
    fn test_constant_padding_keeps_a_3d_array_in_the_middle() {
        let source =
            Array3::<f64>::from_shape_fn((2, 2, 2), |(i, j, k)| (i * 4 + j * 2 + k) as f64);
        let dest = pad_array(&source, &[(1, 1); 3], &BorderMode::Constant, None)
            .expect("pad_array should succeed for 3D constant mode test");
        assert_eq!(dest.shape(), &[4, 4, 4]);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    assert_eq!(dest[[i + 1, j + 1, k + 1]], source[[i, j, k]]);
                }
            }
        }
        assert_eq!(dest[[0, 0, 0]], 0.0);
        assert_eq!(dest[[3, 3, 3]], 0.0);
        assert_eq!(dest.sum(), source.sum());
    }

    // numpy.pad(x, 4, mode) of a 2 x 3 x 1 array, compared at its border; every width is
    // larger than the array
    #[test]
    fn test_padding_wider_than_the_array() {
        let x = Array3::from_shape_fn((2, 3, 1), |(i, j, _)| (10 * i + j) as f64);
        for (mode, rows, columns) in [
            // "symmetric"
            (
                BorderMode::Reflect,
                [0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
                [2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0],
            ),
            // "reflect"
            (
                BorderMode::Mirror,
                [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                [0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2],
            ),
            // "wrap"
            (
                BorderMode::Wrap,
                [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                [2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
            ),
        ] {
            let padded = pad_array(&x, &[(4, 4); 3], &mode, None).expect("pad_array");
            assert_eq!(padded.shape(), &[10, 11, 9]);
            for (position, &value) in padded.indexed_iter() {
                let expected = (10 * rows[position.0] + columns[position.1]) as f64;
                assert_eq!(value, expected, "{mode:?} at {position:?}");
            }
        }
    }

    #[test]
    fn test_get_window_no_padding_extracts_real_subwindow() {
        // Distinct, non-constant values so a stub returning the whole input
        // array (the pre-fix behavior) is clearly distinguishable from a
        // real 3x3 sub-window.
        let input = Array2::from_shape_fn((4, 4), |(i, j)| (i * 4 + j) as f64);

        let window = get_window(&input, &[2, 2], &[3, 3], &BorderMode::Constant, Some(-1.0))
            .expect("Operation failed");

        assert_eq!(window.shape(), &[3, 3]);
        // Expected: input[1..4, 1..4]
        let expected = Array2::from_shape_vec(
            (3, 3),
            vec![5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0],
        )
        .expect("Operation failed");
        assert_eq!(window, expected);
    }

    #[test]
    fn test_get_window_constant_mode_pads_with_value() {
        let input = Array2::from_shape_fn((4, 4), |(i, j)| (i * 4 + j) as f64);

        // Centered at the top-left corner: the window extends 1 cell past
        // the array boundary on both the row and column axes, which must
        // be filled with the requested constant value (-1.0) rather than
        // silently returning the whole (differently-shaped/valued) input.
        let window = get_window(&input, &[0, 0], &[3, 3], &BorderMode::Constant, Some(-1.0))
            .expect("Operation failed");

        assert_eq!(window.shape(), &[3, 3]);
        assert_eq!(window[[0, 0]], -1.0);
        assert_eq!(window[[0, 1]], -1.0);
        assert_eq!(window[[1, 0]], -1.0);
        // In-bounds region matches the original input exactly.
        assert_eq!(window[[1, 1]], input[[0, 0]]);
        assert_eq!(window[[1, 2]], input[[0, 1]]);
        assert_eq!(window[[2, 1]], input[[1, 0]]);
        assert_eq!(window[[2, 2]], input[[1, 1]]);
    }

    #[test]
    fn test_get_window_nearest_mode_replicates_edge() {
        let input = Array2::from_shape_fn((4, 4), |(i, j)| (i * 4 + j) as f64);

        let window = get_window(&input, &[0, 0], &[3, 3], &BorderMode::Nearest, None)
            .expect("Operation failed");

        assert_eq!(window.shape(), &[3, 3]);
        // Reference values independently computed from BorderMode::Nearest's
        // edge-replication semantics (see the padding.rs module docs).
        let expected =
            Array2::from_shape_vec((3, 3), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 4.0, 4.0, 5.0])
                .expect("Operation failed");
        assert_eq!(window, expected);
    }

    #[test]
    fn test_get_window_rejects_mismatched_dimensions() {
        let input = Array2::from_shape_fn((4, 4), |(i, j)| (i * 4 + j) as f64);
        assert!(get_window(&input, &[0], &[3, 3], &BorderMode::Constant, None).is_err());
        assert!(get_window(&input, &[0, 0], &[3], &BorderMode::Constant, None).is_err());
    }
}
