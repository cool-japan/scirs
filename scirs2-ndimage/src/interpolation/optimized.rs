//! Performance-optimized interpolation implementations
//!
//! This module provides high-performance interpolation with:
//! - Pre-computed coefficient caching
//! - SIMD-optimized interpolation kernels
//! - Parallel implementation for large images
//! - Memory-efficient processing

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, RwLock};

use super::interpolator::{inside, margin, spline_weights, Interpolator};
use super::utils::apply_boundary_condition;
use super::{BoundaryMode, InterpolationOrder};
use crate::error::{NdimageError, NdimageResult};

/// Helper function for safe i32 conversion
#[allow(dead_code)]
fn safe_i32_to_float<T: Float + FromPrimitive>(value: i32) -> NdimageResult<T> {
    T::from_i32(value).ok_or_else(|| {
        NdimageError::ComputationError(format!("Failed to convert i32 {} to float type", value))
    })
}

/// Helper function for safe usize conversion
#[allow(dead_code)]
fn safe_to_usize<T: Float>(value: T) -> NdimageResult<usize> {
    value.to_usize().ok_or_else(|| {
        NdimageError::ComputationError("Failed to convert value to usize".to_string())
    })
}

/// Helper function for safe isize conversion
#[allow(dead_code)]
fn safe_to_isize<T: Float>(value: T) -> NdimageResult<isize> {
    value.to_isize().ok_or_else(|| {
        NdimageError::ComputationError("Failed to convert value to isize".to_string())
    })
}

/// Helper function for safe i32 conversion
#[allow(dead_code)]
fn safe_to_i32<T: Float>(value: T) -> NdimageResult<i32> {
    value
        .to_i32()
        .ok_or_else(|| NdimageError::ComputationError("Failed to convert value to i32".to_string()))
}

/// Helper function for safe usize to float conversion
#[allow(dead_code)]
fn safe_usize_to_float<T: Float + FromPrimitive>(value: usize) -> NdimageResult<T> {
    T::from_usize(value).ok_or_else(|| {
        NdimageError::ComputationError(format!("Failed to convert usize {} to float type", value))
    })
}

/// Cache for pre-computed interpolation coefficients
pub struct CoefficientCache<T> {
    cache: Arc<RwLock<HashMap<CacheKey, Vec<T>>>>,
    max_entries: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    order: u8,
    offset: u64, // The bits of the offset
}

impl<
        T: Float + FromPrimitive + Debug + Clone + std::ops::AddAssign + std::ops::DivAssign + 'static,
    > CoefficientCache<T>
{
    pub fn new(max_entries: usize) -> Self {
        Self {
            cache: Arc::new(RwLock::new(HashMap::new())),
            max_entries,
        }
    }

    /// Get or compute interpolation coefficients
    pub fn get_coefficients(&self, order: InterpolationOrder, offset: T) -> NdimageResult<Vec<T>> {
        let bits = offset.to_f64().ok_or_else(|| {
            NdimageError::ComputationError("The offset is not representable".to_string())
        })?;
        let key = CacheKey {
            order: order as u8,
            offset: bits.to_bits(),
        };

        // Try to get from cache
        {
            let cache = self.cache.read().map_err(|_| {
                NdimageError::ComputationError(
                    "Failed to acquire read lock on coefficient cache".to_string(),
                )
            })?;
            if let Some(coeffs) = cache.get(&key) {
                return Ok(coeffs.clone());
            }
        }

        // Compute coefficients
        let coeffs = compute_interpolation_coefficients(order, offset)?;

        // Store in cache if not full
        {
            let mut cache = self.cache.write().map_err(|_| {
                NdimageError::ComputationError(
                    "Failed to acquire write lock on coefficient cache".to_string(),
                )
            })?;
            if cache.len() < self.max_entries {
                cache.insert(key, coeffs.clone());
            }
        }

        Ok(coeffs)
    }

    /// Clear the cache
    pub fn clear(&self) -> NdimageResult<()> {
        self.cache
            .write()
            .map_err(|_| {
                NdimageError::ComputationError(
                    "Failed to acquire write lock to clear cache".to_string(),
                )
            })?
            .clear();
        Ok(())
    }
}

/// Compute interpolation coefficients for a given order and offset
#[allow(dead_code)]
fn compute_interpolation_coefficients<T>(
    order: InterpolationOrder,
    offset: T,
) -> NdimageResult<Vec<T>>
where
    T: Float + FromPrimitive + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    match order {
        InterpolationOrder::Nearest => Ok(vec![T::one()]),
        InterpolationOrder::Linear => Ok(vec![T::one() - offset, offset]),
        InterpolationOrder::Cubic => {
            // Cubic interpolation coefficients (Catmull-Rom)
            let t = offset;
            let t2 = t * t;
            let t3 = t2 * t;

            let neg_half: T = crate::utils::safe_f64_to_float::<T>(-0.5)?;
            let half: T = crate::utils::safe_f64_to_float::<T>(0.5)?;
            let one_half: T = crate::utils::safe_f64_to_float::<T>(1.5)?;
            let two_half: T = crate::utils::safe_f64_to_float::<T>(2.5)?;
            let two: T = crate::utils::safe_f64_to_float::<T>(2.0)?;

            Ok(vec![
                neg_half * t3 + t2 - half * t,
                one_half * t3 - two_half * t2 + T::one(),
                -one_half * t3 + two * t2 + half * t,
                half * t3 - half * t2,
            ])
        }
        InterpolationOrder::Spline => {
            // B-splines of order 5, for the coefficients that `spline_filter` gives
            let mut weights = vec![T::zero(); 6];
            spline_weights(offset, &mut weights);
            Ok(weights)
        }
    }
}

/// The boundary mode for the neighbors of a point inside of the array: as in SciPy the constant
/// counts only for the points outside.
fn extension(mode: BoundaryMode) -> BoundaryMode {
    match mode {
        BoundaryMode::Constant => BoundaryMode::Mirror,
        other => other,
    }
}

/// The place of the first of `count` elements for the interpolation at `position`, and the distance
/// of the position from the element below
fn first_element<T: Float>(position: T, count: usize) -> NdimageResult<(isize, T)> {
    if count == 1 {
        return Ok((safe_to_isize(position.round())?, T::zero()));
    }
    let below = position.floor();
    let first = safe_to_isize(below)? - ((count / 2) as isize - 1);
    Ok((first, position - below))
}

/// Optimized 1D interpolation with coefficient caching
pub struct Interpolator1D<T> {
    cache: CoefficientCache<T>,
    order: InterpolationOrder,
}

impl<
        T: Float + FromPrimitive + Debug + Clone + std::ops::AddAssign + std::ops::DivAssign + 'static,
    > Interpolator1D<T>
{
    pub fn new(order: InterpolationOrder) -> Self {
        Self {
            cache: CoefficientCache::new(1000),
            order,
        }
    }

    /// Interpolate a single value
    #[inline]
    pub fn interpolate(
        &self,
        data: &ArrayView1<T>,
        position: T,
        mode: BoundaryMode,
        cval: T,
    ) -> NdimageResult<T> {
        if self.order == InterpolationOrder::Spline {
            let values = data.to_owned().into_dyn();
            let spline = Interpolator::new(values, self.order.degree(), mode, cval, true)?;
            return Ok(spline.at(&[position]));
        }
        let position = if mode == BoundaryMode::Constant {
            match inside(position, data.len()) {
                Some(position) => position,
                None => return Ok(cval),
            }
        } else {
            position
        };

        // Get coefficients
        let (base_idx, offset) = first_element(position, self.order.degree() + 1)?;
        let coeffs = self.cache.get_coefficients(self.order, offset)?;

        // Compute interpolated value
        let mut result = T::zero();
        for (i, &coeff) in coeffs.iter().enumerate() {
            let sample_idx = base_idx + i as isize;
            let sample_val = get_boundary_value_1d(data, sample_idx, extension(mode), cval);
            result = result + coeff * sample_val;
        }

        Ok(result)
    }
}

/// Get value with boundary handling for 1D arrays
#[inline]
#[allow(dead_code)]
fn get_boundary_value_1d<T>(data: &ArrayView1<T>, idx: isize, mode: BoundaryMode, cval: T) -> T
where
    T: Float + FromPrimitive + Clone + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    let index = apply_boundary_condition(idx, data.len() as isize, &mode);
    data.get(index).copied().unwrap_or(cval)
}

/// Optimized 2D interpolation with SIMD support
pub struct Interpolator2D<T> {
    cache: CoefficientCache<T>,
    order: InterpolationOrder,
}

impl<
        T: Float
            + FromPrimitive
            + Debug
            + Clone
            + Send
            + Sync
            + 'static
            + std::ops::AddAssign
            + std::ops::DivAssign,
    > Interpolator2D<T>
{
    pub fn new(order: InterpolationOrder) -> Self {
        Self {
            cache: CoefficientCache::new(2000),
            order,
        }
    }

    /// Interpolate at multiple positions in parallel
    pub fn interpolate_batch(
        &self,
        data: &Array2<T>,
        positions: &[(T, T)],
        mode: BoundaryMode,
        cval: T,
    ) -> NdimageResult<Vec<T>> {
        // The coefficients of a spline are the same for all positions
        if self.order == InterpolationOrder::Spline {
            let values = data.clone().into_dyn();
            let spline = Interpolator::new(values, self.order.degree(), mode, cval, true)?;
            return Ok(positions.iter().map(|&(y, x)| spline.at(&[y, x])).collect());
        }

        if positions.len() > 1000 && num_threads() > 1 {
            // Parallel processing for large batches
            let chunks: Vec<&[(T, T)]> = positions.chunks(256).collect();

            let process_chunk = |chunk: &&[(T, T)]| -> Result<Vec<T>, scirs2_core::CoreError> {
                let mut results = Vec::with_capacity(chunk.len());

                for &(y, x) in chunk.iter() {
                    let val = self
                        .interpolate_single(data.view(), y, x, mode, cval)
                        .map_err(|e| {
                            scirs2_core::CoreError::ComputationError(
                                scirs2_core::ErrorContext::new(format!(
                                    "interpolation error: {:?}",
                                    e
                                )),
                            )
                        })?;
                    results.push(val);
                }

                Ok(results)
            };

            let chunk_results = parallel_map_result(&chunks, process_chunk)?;

            // Flatten results
            Ok(chunk_results.into_iter().flatten().collect())
        } else {
            // Sequential processing
            let mut results = Vec::with_capacity(positions.len());

            for &(y, x) in positions {
                let val = self.interpolate_single(data.view(), y, x, mode, cval)?;
                results.push(val);
            }

            Ok(results)
        }
    }

    /// Interpolate a single position
    pub fn interpolate_single(
        &self,
        data: ArrayView2<T>,
        y: T,
        x: T,
        mode: BoundaryMode,
        cval: T,
    ) -> NdimageResult<T> {
        if self.order == InterpolationOrder::Spline {
            let values = data.to_owned().into_dyn();
            let spline = Interpolator::new(values, self.order.degree(), mode, cval, true)?;
            return Ok(spline.at(&[y, x]));
        }
        let (h, w) = data.dim();
        let (y, x) = if mode == BoundaryMode::Constant {
            match (inside(y, h), inside(x, w)) {
                (Some(y), Some(x)) => (y, x),
                _ => return Ok(cval),
            }
        } else {
            (y, x)
        };

        // Get coefficients
        let count = self.order.degree() + 1;
        let (base_y, yf) = first_element(y, count)?;
        let (base_x, xf) = first_element(x, count)?;
        let y_coeffs = self.cache.get_coefficients(self.order, yf)?;
        let x_coeffs = self.cache.get_coefficients(self.order, xf)?;

        // Perform 2D interpolation
        let mut result = T::zero();

        for (iy, &cy) in y_coeffs.iter().enumerate() {
            let mut row_sum = T::zero();
            let sample_y = base_y + iy as isize;

            for (ix, &cx) in x_coeffs.iter().enumerate() {
                let sample_x = base_x + ix as isize;
                let val = get_boundary_value_2d(&data, sample_y, sample_x, extension(mode), cval);
                row_sum = row_sum + cx * val;
            }

            result = result + cy * row_sum;
        }

        Ok(result)
    }
}

/// Get value with boundary handling for 2D arrays
#[inline]
#[allow(dead_code)]
fn get_boundary_value_2d<T>(
    data: &ArrayView2<T>,
    y: isize,
    x: isize,
    mode: BoundaryMode,
    cval: T,
) -> T
where
    T: Float + FromPrimitive + Clone + std::ops::AddAssign + std::ops::DivAssign + 'static,
{
    let (h, w) = data.dim();
    let y = apply_boundary_condition(y, h as isize, &mode);
    let x = apply_boundary_condition(x, w as isize, &mode);
    data.get([y, x]).copied().unwrap_or(cval)
}

/// Optimized map_coordinates implementation
#[allow(dead_code)]
pub fn map_coordinates_optimized<T>(
    input: &Array2<T>,
    coordinates: &[Array1<T>],
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
) -> NdimageResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Clone
        + Send
        + Sync
        + 'static
        + std::ops::AddAssign
        + std::ops::DivAssign,
{
    if coordinates.len() != 2 {
        return Err(NdimageError::InvalidInput(
            "Coordinates must have length 2 for 2D input".into(),
        ));
    }

    let order = order.unwrap_or(InterpolationOrder::Cubic);
    let mode = mode.unwrap_or(BoundaryMode::Constant);
    let cval = cval.unwrap_or_else(T::zero);

    let n_points = coordinates[0].len();
    if coordinates[1].len() != n_points {
        return Err(NdimageError::InvalidInput(
            "All coordinate arrays must have the same length".into(),
        ));
    }

    // Create interpolator
    let interpolator = Interpolator2D::new(order);

    // Prepare positions
    let positions: Vec<(T, T)> = (0..n_points)
        .map(|i| (coordinates[0][i], coordinates[1][i]))
        .collect();

    // Interpolate
    let results = interpolator.interpolate_batch(input, &positions, mode, cval)?;

    Ok(Array1::from_vec(results))
}

/// Optimized zoom operation with caching
#[allow(dead_code)]
pub fn zoom_optimized<T>(
    input: &Array2<T>,
    zoom_factors: &[T],
    order: Option<InterpolationOrder>,
    mode: Option<BoundaryMode>,
    cval: Option<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Clone
        + Send
        + Sync
        + 'static
        + std::ops::AddAssign
        + std::ops::DivAssign,
{
    if zoom_factors.len() != 2 {
        return Err(NdimageError::InvalidInput(
            "Zoom _factors must have length 2 for 2D input".into(),
        ));
    }

    let order = order.unwrap_or(InterpolationOrder::Cubic);
    let mode = mode.unwrap_or(BoundaryMode::Constant);
    let cval = cval.unwrap_or_else(T::zero);

    let (h, w) = input.dim();
    let new_h: T = safe_usize_to_float::<T>(h)? * zoom_factors[0];
    let new_h = safe_to_usize(new_h.round())?;
    let new_w: T = safe_usize_to_float::<T>(w)? * zoom_factors[1];
    let new_w = safe_to_usize(new_w.round())?;

    // The places in the input. Between the last element and the place of the next one, which the
    // input does not have, `Constant` goes over to the constant linearly.
    let mut positions = Vec::with_capacity(new_h * new_w);
    let mut weights = Vec::with_capacity(new_h * new_w);
    for row in 0..new_h {
        let y = safe_usize_to_float::<T>(row)? / zoom_factors[0];
        for col in 0..new_w {
            let x = safe_usize_to_float::<T>(col)? / zoom_factors[1];
            let (y, x, weight) = if mode != BoundaryMode::Constant {
                (y, x, T::one())
            } else if let Some((place, weight)) = margin(&[y, x], &[h, w]) {
                (place[0], place[1], weight)
            } else {
                (T::zero(), T::zero(), T::zero())
            };
            positions.push((y, x));
            weights.push(weight);
        }
    }
    let mut values = Interpolator2D::new(order).interpolate_batch(input, &positions, mode, cval)?;
    for (value, weight) in values.iter_mut().zip(weights) {
        *value = *value * weight + cval * (T::one() - weight);
    }
    Array2::from_shape_vec((new_h, new_w), values)
        .map_err(|e| NdimageError::ComputationError(format!("zoom: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{arr1, arr2};

    #[test]
    fn test_coefficient_cache() {
        let cache: CoefficientCache<f64> = CoefficientCache::new(10);

        // Test linear interpolation coefficients
        let coeffs1 = cache
            .get_coefficients(InterpolationOrder::Linear, 0.3)
            .expect("Operation failed");
        assert_eq!(coeffs1.len(), 2);
        assert!((coeffs1[0] - 0.7).abs() < 1e-10);
        assert!((coeffs1[1] - 0.3).abs() < 1e-10);

        // Test that same coefficients are cached
        let coeffs2 = cache
            .get_coefficients(InterpolationOrder::Linear, 0.3)
            .expect("Operation failed");
        assert_eq!(coeffs1, coeffs2);
    }

    #[test]
    fn test_interpolator_1d() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0]);
        let interpolator = Interpolator1D::new(InterpolationOrder::Linear);

        // Test exact positions
        assert_eq!(
            interpolator
                .interpolate(&data.view(), 0.0, BoundaryMode::Constant, 0.0)
                .expect("interpolation at exact position should succeed"),
            1.0
        );
        assert_eq!(
            interpolator
                .interpolate(&data.view(), 1.0, BoundaryMode::Constant, 0.0)
                .expect("interpolation at exact position should succeed"),
            2.0
        );

        // Test interpolated position
        let result = interpolator
            .interpolate(&data.view(), 1.5, BoundaryMode::Constant, 0.0)
            .expect("interpolation should succeed");
        assert!((result - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_zoom_optimized() {
        let input = arr2(&[[1.0f64, 2.0], [3.0, 4.0]]);
        // Use linear interpolation so the expected values are predictable
        let result = zoom_optimized(
            &input,
            &[2.0, 2.0],
            Some(InterpolationOrder::Linear),
            None,
            None,
        )
        .expect("zoom_optimized should succeed for test");

        assert_eq!(result.shape(), &[4, 4]);

        // With idx/zoom semantics (output pixel p maps to input coord p/zoom):
        // result[[0, 0]]: input at (0.0, 0.0) = 1.0
        assert!(
            (result[[0, 0]] - 1.0).abs() < 1e-6,
            "result[0,0]={}",
            result[[0, 0]]
        );

        // result[[1, 0]]: input at (0.5, 0.0) -> linear between input[0,0]=1 and input[1,0]=3 -> 2.0
        assert!(
            (result[[1, 0]] - 2.0).abs() < 1e-6,
            "result[1,0]={}",
            result[[1, 0]]
        );

        // result[[0, 1]]: input at (0.0, 0.5) -> linear between input[0,0]=1 and input[0,1]=2 -> 1.5
        assert!(
            (result[[0, 1]] - 1.5).abs() < 1e-6,
            "result[0,1]={}",
            result[[0, 1]]
        );

        // result[[1, 1]]: input at (0.5, 0.5) -> bilinear: 0.25*(1+2+3+4) = 2.5
        assert!(
            (result[[1, 1]] - 2.5).abs() < 1e-6,
            "result[1,1]={}",
            result[[1, 1]]
        );
    }
}
