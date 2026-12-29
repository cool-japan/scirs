//! Coordinate-based interpolation functions

use scirs2_core::ndarray::{Array, Dimension, IxDyn};
use scirs2_core::numeric::{Float, FromPrimitive, One, Zero};
use std::fmt::Debug;

use super::{BoundaryMode, InterpolationOrder};
use crate::error::{NdimageError, NdimageResult};
use crate::interpolation::interpolator::Interpolator;

/// Map coordinates from one array to another
///
/// The array of coordinates is used to find, for each point in the output,
/// the corresponding coordinates in the input. The shape of the output is
/// derived from that of the coordinate array by dropping the first axis.
///
/// # Arguments
///
/// * `input` - Input array
/// * `coordinates` - Coordinates at which to sample the input (shape: [ndim, ...outputshape])
/// * `order` - Interpolation order, 0 to 5 (default: 3 for cubic)
/// * `mode` - Boundary handling mode (default: Constant)
/// * `cval` - Value to use for constant mode (default: 0.0)
/// * `prefilter` - Whether to prefilter the input with a spline filter (default: true)
///
/// # Returns
///
/// * `Result<Array<T, IxDyn>>` - Interpolated values at the coordinates
#[allow(dead_code)]
pub fn map_coordinates<T, D>(
    input: &Array<T, D>,
    coordinates: &Array<T, IxDyn>,
    order: Option<usize>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
    prefilter: Option<bool>,
) -> NdimageResult<Array<T, IxDyn>>
where
    T: Float + FromPrimitive + Debug + Clone + std::ops::AddAssign + std::ops::DivAssign + 'static,
    D: scirs2_core::ndarray::Dimension,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if coordinates.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Coordinates array cannot be 0-dimensional".into(),
        ));
    }

    // Check that first dimension of coordinates matches input dimensions
    if coordinates.shape()[0] != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "First dimension of coordinates must match input dimensions (got {} expected {})",
            coordinates.shape()[0],
            input.ndim()
        )));
    }

    let input = input.to_owned().into_dyn();
    let axes = input.ndim();
    let interpolator = Interpolator::new(
        input,
        order.unwrap_or(3),
        mode.unwrap_or(BoundaryMode::Constant),
        cval.unwrap_or_else(|| T::zero()),
        prefilter.unwrap_or(true),
    )?;

    // Output shape is coordinates shape with first dimension dropped
    let shape = IxDyn(&coordinates.shape()[1..]);
    Ok(Array::from_shape_fn(shape, |index| {
        let mut full = vec![0];
        full.extend_from_slice(index.slice());
        let point: Vec<T> = (0..axes)
            .map(|axis| {
                full[0] = axis;
                coordinates[full.as_slice()]
            })
            .collect();
        interpolator.at(&point)
    }))
}

/// Find values at given indices in an array
///
/// # Arguments
///
/// * `input` - Input array
/// * `indices` - Indices at which to sample the input
///
/// # Returns
///
/// * `Result<T>` - Value at the given indices
#[allow(dead_code)]
pub fn value_at_coordinates<T, D>(input: &Array<T, D>, indices: &[usize]) -> NdimageResult<T>
where
    T: Float + FromPrimitive + Debug,
    D: scirs2_core::ndarray::Dimension,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if input.is_empty() {
        return Err(NdimageError::InvalidInput("Input array is empty".into()));
    }

    if indices.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Indices must have same length as input dimensions (got {} expected {})",
            indices.len(),
            input.ndim()
        )));
    }

    // Check that indices are within bounds
    for (i, &idx) in indices.iter().enumerate() {
        if idx >= input.shape()[i] {
            return Err(NdimageError::InvalidInput(format!(
                "Index {} is out of bounds for dimension {} of size {}",
                idx,
                i,
                input.shape()[i]
            )));
        }
    }

    // Use proper n-dimensional array indexing
    // Convert indices to IxDyn for dynamic indexing
    use scirs2_core::ndarray::IxDyn;
    let dynamic_indices = IxDyn(indices);

    // Access the element at the specified indices using dynamic view
    let input_dyn = input.view().into_dyn();
    match input_dyn.get(dynamic_indices) {
        Some(value) => Ok(*value),
        None => Err(NdimageError::InvalidInput(
            "Unable to access array at the specified indices".into(),
        )),
    }
}

/// Find values at arbitrarily-spaced points in an n-dimensional grid
///
/// # Arguments
///
/// * `input` - Input array
/// * `points` - Points at which to sample the input
/// * `order` - Interpolation order (default: Linear)
/// * `mode` - Boundary handling mode (default: Constant)
/// * `cval` - Value to use for constant mode (default: 0.0)
///
/// # Returns
///
/// * `Result<Array<T, scirs2_core::ndarray::Ix1>>` - Interpolated values at the points
#[allow(dead_code)]
pub fn interpn<T, D>(
    input: &Array<T, D>,
    points: &[Array<T, scirs2_core::ndarray::Ix1>],
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
) -> NdimageResult<Array<T, scirs2_core::ndarray::Ix1>>
where
    T: Float + FromPrimitive + Debug + std::ops::DivAssign + std::ops::AddAssign + 'static,
    D: scirs2_core::ndarray::Dimension,
{
    // Validate inputs
    if input.ndim() == 0 {
        return Err(NdimageError::InvalidInput(
            "Input array cannot be 0-dimensional".into(),
        ));
    }

    if points.len() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Number of point arrays must match input dimensions (got {} expected {})",
            points.len(),
            input.ndim()
        )));
    }

    // Get the number of points to sample
    let n_points = points[0].len();

    // Check that all point arrays have the same length
    for (i, p) in points.iter().enumerate() {
        if p.len() != n_points {
            return Err(NdimageError::DimensionError(format!(
                "Point arrays must have the same length (array {} has length {}, expected {})",
                i,
                p.len(),
                n_points
            )));
        }
    }

    // Create coordinates array for map_coordinates format
    let mut coords_array = Array::<T, IxDyn>::zeros(IxDyn(&[input.ndim(), n_points]));

    for (dim, point_array) in points.iter().enumerate() {
        for (i, &coord) in point_array.iter().enumerate() {
            coords_array[[dim, i]] = coord;
        }
    }

    // Use map_coordinates to do the interpolation
    let coords_dyn = coords_array.into_dyn();
    let input_dyn = input.to_owned().into_dyn();

    // Convert InterpolationOrder to usize
    let order_usize = order.unwrap_or(InterpolationOrder::Linear).degree();

    let result = map_coordinates(
        &input_dyn,
        &coords_dyn,
        Some(order_usize),
        mode,
        cval,
        Some(true),
    )?;

    // Convert result to 1D array
    Ok(result
        .into_shape_with_order((n_points,))
        .expect("Operation failed"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array1;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_map_coordinates_identity() {
        let input: Array2<f64> = Array2::eye(3);

        // Create identity coordinate mapping: coordinates[d, i, j] = coordinate for dimension d at position (i, j)
        let mut coordinates = Array::<f64, IxDyn>::zeros(IxDyn(&[2, 3, 3]));
        for i in 0..3 {
            for j in 0..3 {
                coordinates[[0, i, j]] = i as f64; // row coordinates
                coordinates[[1, i, j]] = j as f64; // column coordinates
            }
        }

        let result = map_coordinates(&input, &coordinates, Some(1), None, None, None)
            .expect("Operation failed");
        assert_eq!(result.shape(), &[3, 3]);

        // Check some values
        assert!((result[[1, 1]] - 1.0).abs() < 1e-10);
        assert!((result[[0, 0]] - 1.0).abs() < 1e-10);
        assert!((result[[2, 2]] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_value_at_coordinates() {
        let input: Array2<f64> = Array2::eye(3);
        let indices = vec![1, 1];
        let value = value_at_coordinates(&input, &indices).expect("Operation failed");
        assert_eq!(value, 1.0);
    }

    #[test]
    fn test_interpn() {
        let input: Array2<f64> = Array2::eye(3);
        let points = vec![Array1::linspace(0.0, 2.0, 5), Array1::linspace(0.0, 2.0, 5)];
        let result = interpn(&input, &points, None, None, None).expect("Operation failed");
        assert_eq!(result.len(), 5);
    }
}
