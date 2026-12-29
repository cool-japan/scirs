//! Utility functions for interpolation

use scirs2_core::ndarray::Array;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::BoundaryMode;
use crate::error::{NdimageError, NdimageResult};

/// Helper function for safe conversion from usize to float
#[allow(dead_code)]
fn safe_usize_to_float<T: Float + FromPrimitive>(value: usize) -> NdimageResult<T> {
    T::from_usize(value).ok_or_else(|| {
        NdimageError::ComputationError(format!("Failed to convert usize {} to float type", value))
    })
}

/// Helper function for safe conversion from float to usize
#[allow(dead_code)]
fn safe_float_to_usize<T: Float>(value: T) -> NdimageResult<usize> {
    value.to_usize().ok_or_else(|| {
        NdimageError::ComputationError("Failed to convert float to usize".to_string())
    })
}

/// Handle out-of-bounds coordinates according to the boundary mode
///
/// # Arguments
///
/// * `coord` - Coordinate to process
/// * `size` - Size of the array dimension
/// * `mode` - Boundary handling mode
///
/// # Returns
///
/// * `Result<T>` - Processed coordinate
#[allow(dead_code)]
pub fn handle_boundary<T>(coord: T, size: usize, mode: BoundaryMode) -> NdimageResult<T>
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    // Convert size to T for calculations
    let size_t = safe_usize_to_float(size)?;

    if size == 0 {
        return Err(NdimageError::InvalidInput(
            "The array dimension is empty".into(),
        ));
    }

    // Handle within-bounds case
    if coord >= T::zero() && coord < size_t {
        return Ok(coord);
    }

    // Handle out-of-bounds according to mode
    match mode {
        BoundaryMode::Constant => {
            // For constant mode, return an out-of-bounds indicator
            // The actual handling would be done by the caller
            Err(NdimageError::InterpolationError(format!(
                "Coordinate {:?} out of bounds for size {} with constant mode",
                coord, size
            )))
        }
        BoundaryMode::Nearest => {
            if coord < T::zero() {
                Ok(T::zero())
            } else {
                Ok(size_t - T::one())
            }
        }
        BoundaryMode::Reflect => {
            // Reflected at -1/2 and size - 1/2
            let two = T::one() + T::one();
            let half = T::one() / two;
            let place = remainder(coord + half, two * size_t);
            Ok(place.min(two * size_t - place) - half)
        }
        BoundaryMode::Mirror => {
            // Reflected at 0 and size - 1
            let period = (T::one() + T::one()) * (size_t - T::one());
            if period <= T::zero() {
                return Ok(T::zero());
            }
            let place = remainder(coord, period);
            Ok(place.min(period - place))
        }
        BoundaryMode::Wrap => Ok(remainder(coord, size_t)),
    }
}

/// The remainder of `x / period`, from zero to `period`
fn remainder<T: Float>(x: T, period: T) -> T {
    x - (x / period).floor() * period
}

/// Get the weights for linear interpolation
///
/// # Arguments
///
/// * `x` - Position for interpolation
///
/// # Returns
///
/// * `(usize, usize, T)` - (left index, right index, right weight)
#[allow(dead_code)]
pub fn linear_weights<T>(x: T) -> (usize, usize, T)
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    let x_floor = x.floor();
    let x_int = safe_float_to_usize(x_floor).unwrap_or(0); // Use 0 as fallback for interpolation
    let t = x - x_floor;

    (x_int, x_int + 1, t)
}

/// Get the weights for cubic interpolation
///
/// # Arguments
///
/// * `x` - Position for interpolation
///
/// # Returns
///
/// * `(usize, [T; 4])` - (starting index, weights for 4 points)
#[allow(dead_code)]
pub fn cubic_weights<T>(x: T) -> (usize, [T; 4])
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    let x_floor = x.floor();
    let x_int = safe_float_to_usize(x_floor).unwrap_or(0); // Use 0 as fallback for interpolation
    let t = x - x_floor;

    // Catmull-Rom cubic interpolation weights
    let t2 = t * t;
    let t3 = t2 * t;

    // Pre-calculate constants with safe conversions
    let half = T::from_f64(0.5).unwrap_or_else(|| T::one() / (T::one() + T::one()));
    let two = T::from_f64(2.0).unwrap_or_else(|| T::one() + T::one());
    let three = T::from_f64(3.0).unwrap_or_else(|| two + T::one());
    let four = T::from_f64(4.0).unwrap_or_else(|| two + two);
    let five = T::from_f64(5.0).unwrap_or_else(|| four + T::one());

    let w0 = half * (-t3 + two * t2 - t);
    let w1 = half * (three * t3 - five * t2 + two);
    let w2 = half * (-three * t3 + four * t2 + t);
    let w3 = half * (t3 - t2);

    let weights = [w0, w1, w2, w3];

    // Starting index is one less than floor because cubic uses 4 points
    let start_idx = if x_int > 0 { x_int - 1 } else { 0 };

    (start_idx, weights)
}

/// Helper function for nearest neighbor interpolation
#[allow(dead_code)]
pub fn interpolate_nearest<T>(
    input: &Array<T, scirs2_core::ndarray::IxDyn>,
    coords: &[T],
    boundary: &BoundaryMode,
    const_val: T,
) -> T
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    // Round coordinates to nearest integers
    let int_coords: Vec<isize> = coords
        .iter()
        .map(|&coord| coord.round().to_isize().unwrap_or(0))
        .collect();

    // Apply boundary conditions and check bounds
    let inputshape = input.shape();
    let bounded_coords: Vec<usize> = int_coords
        .iter()
        .enumerate()
        .map(|(i, &coord)| {
            let dim_size = inputshape[i] as isize;
            apply_boundary_condition(coord, dim_size, boundary)
        })
        .collect();

    // Check if coordinates are valid (within bounds after boundary handling)
    for (i, &coord) in bounded_coords.iter().enumerate() {
        if coord >= inputshape[i] {
            return const_val; // Out of bounds, return constant value
        }
    }

    // Get value at the bounded coordinates
    input
        .get(bounded_coords.as_slice())
        .copied()
        .unwrap_or(const_val)
}

/// Helper function for linear interpolation  
#[allow(dead_code)]
pub fn interpolate_linear<T>(
    input: &Array<T, scirs2_core::ndarray::IxDyn>,
    coords: &[T],
    boundary: &BoundaryMode,
    const_val: T,
) -> T
where
    T: Float + FromPrimitive + Debug + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    if coords.is_empty() {
        return const_val;
    }
    let shape = input.shape();
    let floors: Vec<isize> = coords
        .iter()
        .map(|x| x.floor().to_isize().unwrap_or(-1))
        .collect();

    // For Constant mode the point is outside if the element below it is. The elements above it
    // that are outside count as the constant.
    if matches!(boundary, BoundaryMode::Constant)
        && (floors.iter().zip(shape)).any(|(&i, &n)| i < 0 || i >= n as isize)
    {
        return const_val;
    }

    // The mean over the corners of the cell, weighted by the opposite parts of the cell
    let mut result = T::zero();
    let mut index = vec![0; coords.len()];
    for corner in 0..1_usize << coords.len() {
        let mut weight = T::one();
        for (axis, (&x, &floor)) in coords.iter().zip(&floors).enumerate() {
            let part = x - x.floor();
            let upper = (corner >> axis) & 1;
            weight = weight * if upper == 1 { part } else { T::one() - part };
            let size = shape[axis] as isize;
            index[axis] = apply_boundary_condition(floor + upper as isize, size, boundary);
        }
        if weight != T::zero() {
            result += weight * input.get(index.as_slice()).copied().unwrap_or(const_val);
        }
    }
    result
}

/// Apply boundary condition to a coordinate
///
/// Gives the index of the element that stands for `_coord`, or `dimsize` for "outside". For the
/// elements `a b c d`: `Nearest` continues with `d d d`, `Wrap` with `a b c`, `Reflect` with `d c b`
/// and `Mirror` with `c b a`.
#[allow(dead_code)]
pub fn apply_boundary_condition(_coord: isize, dimsize: isize, mode: &BoundaryMode) -> usize {
    if dimsize <= 0 {
        return 0;
    }
    let index = match mode {
        BoundaryMode::Constant => {
            if (0..dimsize).contains(&_coord) {
                _coord
            } else {
                dimsize
            }
        }
        BoundaryMode::Nearest => _coord.clamp(0, dimsize - 1),
        BoundaryMode::Wrap => _coord.rem_euclid(dimsize),
        BoundaryMode::Reflect => {
            let place = _coord.rem_euclid(2 * dimsize);
            place.min(2 * dimsize - 1 - place)
        }
        BoundaryMode::Mirror if dimsize == 1 => 0,
        BoundaryMode::Mirror => {
            let period = 2 * (dimsize - 1);
            let place = _coord.rem_euclid(period);
            place.min(period - place)
        }
    };
    index as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_handle_boundary_within_bounds() {
        let result = handle_boundary(1.5, 10, BoundaryMode::Nearest)
            .expect("handle_boundary should succeed for test");
        assert_eq!(result, 1.5);
    }

    #[test]
    fn test_handle_boundary_nearest() {
        let result = handle_boundary(-2.0, 10, BoundaryMode::Nearest)
            .expect("handle_boundary should succeed for test");
        assert_eq!(result, 0.0);

        let result = handle_boundary(15.0, 10, BoundaryMode::Nearest)
            .expect("handle_boundary should succeed for test");
        assert_eq!(result, 9.0);
    }

    #[test]
    fn test_linear_weights() {
        let (i0, i1, t) = linear_weights(1.3);
        assert_eq!(i0, 1);
        assert_eq!(i1, 2);
        assert!((t - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_cubic_weights() {
        let (start_idx, weights) = cubic_weights(1.3);
        assert!(start_idx <= 1);
        assert_eq!(weights.len(), 4);

        // Weights should sum to 1
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }
}
