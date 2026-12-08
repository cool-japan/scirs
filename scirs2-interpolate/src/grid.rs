//! Grid transformation and resampling utilities
//!
//! This module provides functions for transforming irregular data onto regular grids
//! and vice versa, as well as various grid manipulation utilities.
//!
//! Correspondence with SciPy / NumPy:
//!
//! | item | counterpart |
//! |---|---|
//! | [`create_regular_grid`] | `numpy.linspace` per axis (end points exact) |
//! | [`create_meshgrid`] | `numpy.meshgrid(*coords, indexing="ij")` with the axes stacked as columns, row-major point order |
//! | [`calculate_grid_spacing`] | `(c[-1] - c[0]) / (len(c) - 1)` per axis (the mean of `numpy.diff`) |
//! | [`resample_to_grid`] | `scipy.interpolate.griddata(points, values, mesh, method, fill_value)` (it delegates to [`crate::griddata::griddata`]) |
//! | [`resample_grid_to_grid`], [`map_grid_to_points`] | `scipy.interpolate.RegularGridInterpolator(coords, values, method, bounds_error=False, fill_value=fill_value)` (they delegate to [`crate::interpnd::RegularGridInterpolator`]) |
//!
//! For the grid-to-grid functions `GridTransformMethod::{Nearest, Linear, Cubic}` are the SciPy
//! methods `"nearest"`, `"linear"` and `"cubic"` (tensor-product not-a-knot cubic spline, at
//! least 4 points per axis).  Before 0.6.6 `Cubic` silently computed the linear interpolant, and
//! `resample_to_grid` computed the nearest-neighbour value for `Linear` and a Gaussian RBF for
//! `Cubic`.

use crate::error::{InterpolateError, InterpolateResult};
use crate::griddata::{griddata, GriddataMethod};
use crate::interpnd::{ExtrapolateMode, InterpolationMethod, RegularGridInterpolator};
use scirs2_core::ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, Dimension, IxDyn};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::Debug;

/// Grid transformation methods
///
/// For data on a grid these are the methods `"nearest"`, `"linear"`, `"cubic"` of
/// `scipy.interpolate.RegularGridInterpolator`; for scattered data the methods of
/// `scipy.interpolate.griddata` with the same names (`Cubic`: Clough-Tocher in 2-D, see
/// [`crate::griddata::GriddataMethod::Cubic`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GridTransformMethod {
    /// Nearest neighbor assignment
    Nearest,
    /// Linear interpolation
    Linear,
    /// Cubic spline interpolation
    Cubic,
}

impl GridTransformMethod {
    fn to_grid_method(self) -> InterpolationMethod {
        match self {
            GridTransformMethod::Nearest => InterpolationMethod::Nearest,
            GridTransformMethod::Linear => InterpolationMethod::Linear,
            GridTransformMethod::Cubic => InterpolationMethod::Cubic,
        }
    }

    fn to_scattered_method(self) -> GriddataMethod {
        match self {
            GridTransformMethod::Nearest => GriddataMethod::Nearest,
            GridTransformMethod::Linear => GriddataMethod::Linear,
            GridTransformMethod::Cubic => GriddataMethod::Cubic,
        }
    }
}

/// Create a grid of evenly spaced coordinates
///
/// Per axis this is `numpy.linspace(min, max, n)`: `min + j * step` with
/// `step = (max - min) / (n - 1)`, the last point exactly `max`.  (Unlike NumPy, `min < max`
/// and at least two points per axis are required.)
///
/// # Arguments
///
/// * `bounds` - Min and max bounds for each dimension
/// * `shape` - Number of points in each dimension
///
/// # Returns
///
/// Vector of coordinate arrays, one for each dimension
///
/// # Examples
///
/// ```
/// use scirs2_interpolate::grid::create_regular_grid;
///
/// // Create a 10×20 grid from (0,0) to (1,2)
/// let grid_coords = create_regular_grid(
///     &[(0.0, 1.0), (0.0, 2.0)],
///     &[10, 20]
/// ).expect("Operation failed");
///
/// assert_eq!(grid_coords.len(), 2);
/// assert_eq!(grid_coords[0].len(), 10);
/// assert_eq!(grid_coords[1].len(), 20);
/// ```
#[allow(dead_code)]
pub fn create_regular_grid<F>(
    bounds: &[(F, F)],
    shape: &[usize],
) -> InterpolateResult<Vec<Array1<F>>>
where
    F: Float + FromPrimitive + Debug,
{
    if bounds.len() != shape.len() {
        return Err(InterpolateError::invalid_input(
            "bounds and shape must have the same length".to_string(),
        ));
    }

    let n_dims = bounds.len();
    let mut grid_coords = Vec::with_capacity(n_dims);

    for i in 0..n_dims {
        let (min, max) = bounds[i];
        let n_points = shape[i];

        if min >= max {
            return Err(InterpolateError::invalid_input(
                "min bound must be less than max bound".to_string(),
            ));
        }

        if n_points < 2 {
            return Err(InterpolateError::invalid_input(
                "grid shape must have at least 2 points in each dimension".to_string(),
            ));
        }

        let mut coords = Array1::zeros(n_points);

        if n_points == 1 {
            coords[0] = min;
        } else {
            let step = (max - min) / F::from_usize(n_points - 1).expect("Operation failed");
            for j in 0..n_points {
                coords[j] = min + F::from_usize(j).expect("Operation failed") * step;
            }
            // like numpy.linspace: the end point is exact, not min + (n - 1) * step
            coords[n_points - 1] = max;
        }

        grid_coords.push(coords);
    }

    Ok(grid_coords)
}

/// Resample irregular (scattered) data onto a regular grid
///
/// Equivalent to `scipy.interpolate.griddata(points, values, mesh, method, fill_value)` where
/// `mesh` holds the points of the grid built by [`create_regular_grid`]; the interpolation is
/// [`crate::griddata::griddata`] with the method of the same name (`Nearest`, `Linear`: Delaunay
/// based, `Cubic`: Clough-Tocher for 2-D data) and `Some(fill_value)`.  Grid points outside the
/// convex hull of the data get `fill_value` for `Linear` / `Cubic`; `Nearest` is defined
/// everywhere and ignores it.
///
/// # Arguments
///
/// * `points` - Coordinates of scattered data points (n_points × n_dimensions)
/// * `values` - Values at the scattered data points (n_points)
/// * `gridshape` - Shape of the output grid (number of points in each dimension)
/// * `grid_bounds` - Min and max bounds for each dimension of the grid
/// * `method` - Interpolation method to use
/// * `fill_value` - Value to use for grid points outside the convex hull of input points
///
/// # Returns
///
/// A tuple containing:
/// * The grid coordinates for each dimension (vector of arrays)
/// * The resampled values on the regular grid (row-major, axis `i` has `gridshape[i]` entries)
#[allow(dead_code)]
pub fn resample_to_grid<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    gridshape: &[usize],
    grid_bounds: &[(F, F)],
    method: GridTransformMethod,
    fill_value: F,
) -> InterpolateResult<(Vec<Array1<F>>, ArrayD<F>)>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + PartialOrd
        + Zero
        + 'static
        + std::fmt::Display
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::fmt::LowerExp
        + Send
        + Sync,
{
    if points.nrows() != values.len() {
        return Err(InterpolateError::invalid_input(
            "Number of points and values must match".to_string(),
        ));
    }

    if points.ncols() != grid_bounds.len() {
        return Err(InterpolateError::invalid_input(
            "Point dimensions must match grid _bounds dimensions".to_string(),
        ));
    }

    if grid_bounds.len() != gridshape.len() {
        return Err(InterpolateError::invalid_input(
            "Grid _bounds and shape dimensions must match".to_string(),
        ));
    }

    // Create the regular grid and the list of its points (row-major)
    let grid_coords = create_regular_grid(grid_bounds, gridshape)?;
    let mesh = create_meshgrid(&grid_coords)?;

    let flat = griddata(
        points,
        values,
        &mesh.view(),
        method.to_scattered_method(),
        Some(fill_value),
        None,
    )?;
    let grid_values = ArrayD::from_shape_vec(IxDyn(gridshape), flat.to_vec())
        .map_err(|e| InterpolateError::ComputationError(format!("grid reshape failed: {e}")))?;

    Ok((grid_coords, grid_values))
}

/// Helper function to increment multi-dimensional indices
#[allow(dead_code)]
fn increment_indices(indices: &mut [usize], shape: &[usize]) -> bool {
    for i in (0..indices.len()).rev() {
        indices[i] += 1;
        if indices[i] < shape[i] {
            return true;
        }
        indices[i] = 0;
    }
    false
}

/// Build the [`RegularGridInterpolator`] behind the grid-to-grid functions: SciPy's
/// `RegularGridInterpolator(coords, values, method, bounds_error=False, fill_value=fill_value)`.
fn grid_interpolator<F, D>(
    coords: &[Array1<F>],
    values: &scirs2_core::ndarray::ArrayView<F, D>,
    method: GridTransformMethod,
    fill_value: F,
) -> InterpolateResult<RegularGridInterpolator<F>>
where
    F: crate::traits::InterpolationFloat,
    D: Dimension,
{
    if coords.len() != values.ndim() {
        return Err(InterpolateError::invalid_input(format!(
            "{} coordinate arrays for {}-dimensional values",
            coords.len(),
            values.ndim()
        )));
    }
    for (i, coord) in coords.iter().enumerate() {
        if coord.len() != values.shape()[i] {
            return Err(InterpolateError::invalid_input(format!(
                "Source coordinate dimension {} length doesn't match _values shape",
                i
            )));
        }
    }
    RegularGridInterpolator::new(
        coords.to_vec(),
        values.to_owned().into_dyn(),
        method.to_grid_method(),
        ExtrapolateMode::Nan,
    )?
    .with_fill_value(fill_value)
}

/// Resample a regular grid to another regular grid with different resolution or bounds
///
/// Evaluates `scipy.interpolate.RegularGridInterpolator(src_coords, src_values, method,
/// bounds_error=False, fill_value=fill_value)` on the tensor-product grid `dst_coords`
/// (see [`crate::interpnd::RegularGridInterpolator`]).  The source axes may be ascending or
/// descending; `Cubic` needs at least 4 points per source axis (an error otherwise).
///
/// # Arguments
///
/// * `src_coords` - Source grid coordinates (vector of arrays, one per dimension)
/// * `src_values` - Source grid values
/// * `dst_coords` - Destination grid coordinates (vector of arrays, one per dimension)
/// * `method` - Interpolation method to use
/// * `fill_value` - Value to use for grid points outside the source grid
///
/// # Returns
///
/// Resampled values on the destination grid
#[allow(dead_code)]
pub fn resample_grid_to_grid<F, D>(
    src_coords: &[Array1<F>],
    src_values: &scirs2_core::ndarray::ArrayView<F, D>,
    dst_coords: &[Array1<F>],
    method: GridTransformMethod,
    fill_value: F,
) -> InterpolateResult<ArrayD<F>>
where
    F: crate::traits::InterpolationFloat,
    D: Dimension,
{
    if src_coords.len() != dst_coords.len() {
        return Err(InterpolateError::invalid_input(
            "Source and destination must have same number of dimensions".to_string(),
        ));
    }

    let interp = grid_interpolator(src_coords, src_values, method, fill_value)?;

    let dstshape: Vec<usize> = dst_coords.iter().map(|coord| coord.len()).collect();
    let mesh = create_meshgrid(dst_coords)?;
    let flat = interp.__call__(&mesh.view())?;
    ArrayD::from_shape_vec(IxDyn(&dstshape), flat.to_vec())
        .map_err(|e| InterpolateError::ComputationError(format!("grid reshape failed: {e}")))
}

/// Maps values from a regular grid to arbitrary points using interpolation
///
/// Evaluates `scipy.interpolate.RegularGridInterpolator(grid_coords, grid_values, method,
/// bounds_error=False, fill_value=fill_value)` at `query_points` (see
/// [`crate::interpnd::RegularGridInterpolator`]); a NaN coordinate gives NaN.
///
/// # Arguments
///
/// * `grid_coords` - Grid coordinates (vector of arrays, one per dimension)
/// * `grid_values` - Values on the regular grid
/// * `query_points` - Points at which to evaluate (n_points × n_dimensions)
/// * `method` - Interpolation method to use
/// * `fill_value` - Value to use for query points outside the grid
///
/// # Returns
///
/// Values at the query points
#[allow(dead_code)]
pub fn map_grid_to_points<F, D>(
    grid_coords: &[Array1<F>],
    grid_values: &scirs2_core::ndarray::ArrayView<F, D>,
    query_points: &ArrayView2<F>,
    method: GridTransformMethod,
    fill_value: F,
) -> InterpolateResult<Array1<F>>
where
    F: crate::traits::InterpolationFloat,
    D: Dimension,
{
    if grid_coords.len() != query_points.ncols() {
        return Err(InterpolateError::invalid_input(
            "Grid coordinates and query point dimensions must match".to_string(),
        ));
    }
    let interp = grid_interpolator(grid_coords, grid_values, method, fill_value)?;
    interp.__call__(query_points)
}

/// Create a tensor product grid from coordinate arrays
///
/// This function creates all combinations of coordinates from the input arrays,
/// useful for creating meshgrids for evaluation.  Row `r` of the result is the point
/// `(coords[0][i_0], ..., coords[d-1][i_{d-1}])` with `(i_0, ..., i_{d-1})` the row-major
/// multi-index of `r` (the last axis varies fastest): the columns of
/// `numpy.meshgrid(*coords, indexing="ij")`, each flattened in C order.
#[allow(dead_code)]
pub fn create_meshgrid<F>(coords: &[Array1<F>]) -> InterpolateResult<Array2<F>>
where
    F: Float + FromPrimitive + Debug + Clone + Zero,
{
    let n_dims = coords.len();
    if n_dims == 0 {
        return Err(InterpolateError::invalid_input(
            "At least one coordinate array required".to_string(),
        ));
    }

    // Calculate total number of grid points
    let mut total_points = 1;
    for coord in coords {
        total_points *= coord.len();
    }

    let mut result = Array2::zeros((total_points, n_dims));
    let shapes: Vec<usize> = coords.iter().map(|c| c.len()).collect();
    let mut indices = vec![0; n_dims];

    for row in 0..total_points {
        // Set coordinates for this grid point
        for (dim, &idx) in indices.iter().enumerate() {
            result[[row, dim]] = coords[dim][idx];
        }

        // Increment multi-dimensional indices
        increment_indices(&mut indices, &shapes);
    }

    Ok(result)
}

/// Calculate grid spacing for each dimension
///
/// The average spacing `(c[last] - c[0]) / (len(c) - 1)` of every axis (the mean of
/// `numpy.diff(c)`; it is the spacing only for a uniform axis).
#[allow(dead_code)]
pub fn calculate_grid_spacing<F>(coords: &[Array1<F>]) -> InterpolateResult<Vec<F>>
where
    F: Float + FromPrimitive + Debug + Clone,
{
    let mut spacings = Vec::with_capacity(coords.len());

    for coord in coords {
        if coord.len() < 2 {
            return Err(InterpolateError::invalid_input(
                "Grid coordinates must have at least 2 points".to_string(),
            ));
        }

        // Calculate average spacing (assumes roughly uniform grid)
        let total_range = coord[coord.len() - 1] - coord[0];
        let n_intervals = F::from_usize(coord.len() - 1).expect("Operation failed");
        let avg_spacing = total_range / n_intervals;

        spacings.push(avg_spacing);
    }

    Ok(spacings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    // テスト関数で使用するモジュール

    #[test]
    fn test_create_regular_grid() {
        // 1D grid
        let grid_1d = create_regular_grid(&[(0.0, 1.0)], &[5]).expect("Operation failed");

        assert_eq!(grid_1d.len(), 1);
        assert_eq!(grid_1d[0].len(), 5);
        assert_abs_diff_eq!(grid_1d[0][0], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid_1d[0][4], 1.0, epsilon = 1e-10);

        // 2D grid
        let grid_2d =
            create_regular_grid(&[(0.0, 1.0), (-1.0, 1.0)], &[3, 5]).expect("Operation failed");

        assert_eq!(grid_2d.len(), 2);
        assert_eq!(grid_2d[0].len(), 3);
        assert_eq!(grid_2d[1].len(), 5);
        assert_abs_diff_eq!(grid_2d[0][0], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid_2d[0][2], 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid_2d[1][0], -1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid_2d[1][4], 1.0, epsilon = 1e-10);
    }
}
