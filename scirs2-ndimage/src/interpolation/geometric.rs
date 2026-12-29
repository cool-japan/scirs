//! Geometric transformation functions

use scirs2_core::ndarray::{Array, Dimension, IxDyn};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::interpolator::{resample, Interpolator, Settings};
use super::{BoundaryMode, InterpolationOrder};
use crate::error::{NdimageError, NdimageResult};

/// Zoom an array using interpolation
///
/// # Arguments
///
/// * `input` - Input array
/// * `zoom_factor` - Zoom factor for all dimensions or per dimension
/// * `order` - Interpolation order (default: Linear)
/// * `mode` - Boundary handling mode (default: Constant)
/// * `cval` - Value to use for constant mode (default: 0.0)
/// * `prefilter` - Whether to prefilter the input with a spline filter (default: true)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Zoomed array
#[allow(dead_code)]
pub fn zoom<T, D>(
    input: &Array<T, D>,
    zoom_factor: T,
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
    prefilter: Option<bool>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if zoom_factor <= T::zero() {
        return Err(NdimageError::InvalidInput(format!(
            "Zoom _factor must be positive, got {:?}",
            zoom_factor
        )));
    }

    // Calculate output shape - each dimension scaled by zoom _factor
    let inputshape = input.shape();
    let outputshape: Vec<usize> = inputshape
        .iter()
        .map(|&dim| {
            let new_dim = T::from_usize(dim).unwrap_or_else(|| T::one()) * zoom_factor;
            new_dim.to_usize().unwrap_or(dim)
        })
        .collect();

    let Settings {
        degree,
        mode,
        cval,
        prefilter,
    } = Settings::from_options(order, mode, cval, prefilter);
    let interpolator = Interpolator::new(input.clone().into_dyn(), degree, mode, cval, prefilter)?;
    let result = Array::from_shape_fn(IxDyn(&outputshape), |index| {
        let place: Vec<T> = (index.slice().iter())
            .map(|&i| T::from_usize(i).unwrap_or_else(|| T::zero()) / zoom_factor)
            .collect();
        interpolator.at_with_margin(&place)
    });

    // Convert back to original dimensionality
    result.into_dimensionality::<D>().map_err(|_| {
        NdimageError::DimensionError("Failed to convert back to original dimensions".into())
    })
}

/// Shift an array using interpolation
///
/// # Arguments
///
/// * `input` - Input array
/// * `shift` - Shift along each dimension
/// * `order` - Interpolation order (default: Linear)
/// * `mode` - Boundary handling mode (default: Constant)
/// * `cval` - Value to use for constant mode (default: 0.0)
/// * `prefilter` - Whether to prefilter the input with a spline filter (default: true)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Shifted array
#[allow(dead_code)]
pub fn shift<T, D>(
    input: &Array<T, D>,
    shift: &[T],
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
    prefilter: Option<bool>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if shift.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Shift length must match input dimensions (got {} expected {})",
            shift.len(),
            input.ndim()
        )));
    }

    let settings = Settings::from_options(order, mode, cval, prefilter);
    resample(input, input.shape(), settings, |index| {
        (index.iter().zip(shift))
            .map(|(&i, &s)| T::from_usize(i).unwrap_or_else(|| T::zero()) - s)
            .collect()
    })
}

/// Rotate an array using interpolation
///
/// # Arguments
///
/// * `input` - Input array
/// * `angle` - Rotation angle in degrees
/// * `axes` - Axes of rotation (default: (0, 1))
/// * `reshape` - Whether to reshape the output to contain the full rotated input (default: false, the
///   output has the shape of the input)
/// * `order` - Interpolation order (default: Linear)
/// * `mode` - Boundary handling mode (default: Constant)
/// * `cval` - Value to use for constant mode (default: 0.0)
/// * `prefilter` - Whether to prefilter the input with a spline filter (default: true)
///
/// # Returns
///
/// * `Result<Array<T, D>>` - Rotated array
#[allow(clippy::too_many_arguments)] // Necessary to match SciPy's API signature
#[allow(dead_code)]
pub fn rotate<T, D>(
    input: &Array<T, D>,
    angle: T,
    axes: Option<(usize, usize)>,
    reshape: Option<bool>,
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
    prefilter: Option<bool>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    let settings = Settings::from_options(order, mode, cval, prefilter);
    rotate_with(input, angle, axes, reshape.unwrap_or(false), settings)
}

/// [`rotate`] with interpolation of any degree
pub(crate) fn rotate_with<T, D>(
    input: &Array<T, D>,
    angle: T,
    axes: Option<(usize, usize)>,
    reshape: bool,
    settings: Settings<T>,
) -> NdimageResult<Array<T, D>>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: Dimension + 'static,
{
    // Validate inputs
    if input.ndim() < 2 {
        return Err(NdimageError::InvalidInput(
            "Input array must have at least 2 dimensions for rotation".into(),
        ));
    }

    let (axis1, axis2) = axes.unwrap_or((0, 1));

    if axis1 >= input.ndim() || axis2 >= input.ndim() || axis1 == axis2 {
        return Err(NdimageError::InvalidInput(format!(
            "Invalid axes: ({}, {})",
            axis1, axis2
        )));
    }

    // The sine and cosine are exact for quarter turns
    let number = |x: f64| T::from_f64(x).unwrap_or_else(|| T::zero());
    let quarters = angle / number(90.0);
    let (sine, cosine) = if quarters.fract() == T::zero() {
        match (quarters % number(4.0)).to_i32().map(|q| q.rem_euclid(4)) {
            Some(0) => (T::zero(), T::one()),
            Some(1) => (T::one(), T::zero()),
            Some(2) => (T::zero(), -T::one()),
            _ => (-T::one(), T::zero()),
        }
    } else {
        angle.to_radians().sin_cos()
    };

    let half = number(0.5);
    let size = |axis: usize| T::from_usize(input.shape()[axis]).unwrap_or_else(|| T::zero());
    let (size1, size2) = (size(axis1), size(axis2));
    let mut outputshape = input.shape().to_vec();
    if reshape {
        // The size of the box around the turned corners
        let extent = |a: T, b: T| (a.abs() + b.abs() + half).to_usize().unwrap_or(0);
        outputshape[axis1] = extent(cosine * size1, sine * size2);
        outputshape[axis2] = extent(sine * size1, cosine * size2);
    }

    // The center of the output goes to the center of the input
    let center = |size: T| (size - T::one()) * half;
    let (in1, in2) = (center(size1), center(size2));
    let out = |axis: usize| center(T::from_usize(outputshape[axis]).unwrap_or_else(|| T::zero()));
    let (out1, out2) = (out(axis1), out(axis2));

    resample(input, &outputshape, settings, |index| {
        let mut place: Vec<T> = (index.iter())
            .map(|&i| T::from_usize(i).unwrap_or_else(|| T::zero()))
            .collect();
        let (a, b) = (place[axis1] - out1, place[axis2] - out2);
        place[axis1] = a * cosine + b * sine + in1;
        place[axis2] = b * cosine - a * sine + in2;
        place
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_zoom() {
        let input: Array2<f64> = Array2::eye(3);
        let result = zoom(&input, 2.0, None, None, None, None).expect("Operation failed");
        // With zoom factor 2.0, output shape should be doubled
        assert_eq!(result.shape(), &[6, 6]);

        // Test zooming down
        let result_small = zoom(&input, 0.5, None, None, None, None).expect("Operation failed");
        // With zoom factor 0.5, output shape should be halved (3 * 0.5 = 1)
        assert_eq!(result_small.shape(), &[1, 1]);
    }

    #[test]
    fn test_shift_function() {
        let input: Array2<f64> = Array2::eye(3);
        let shift_values = vec![1.0, -1.0];
        let result =
            shift(&input, &shift_values, None, None, None, None).expect("Operation failed");
        assert_eq!(result.shape(), input.shape());

        // Test simple shift with a known pattern
        let mut simple_input = Array2::zeros((3, 3));
        simple_input[[1, 1]] = 1.0; // Center pixel set to 1

        // Shift by [0, 1] should move the center pixel to the right
        let shift_right = vec![0.0, 1.0];
        let result_right =
            shift(&simple_input, &shift_right, None, None, None, None).expect("Operation failed");

        // The pixel should now be at [1, 2] (shifted right)
        // Since we only have a 3x3 array, check if the pixel moved correctly
        assert_eq!(result_right[[1, 2]], 1.0);
    }

    #[test]
    fn test_rotate() {
        let input: Array2<f64> = Array2::eye(3);
        let result =
            rotate(&input, 45.0, None, None, None, None, None, None).expect("Operation failed");
        assert_eq!(result.shape(), input.shape());
    }
}
