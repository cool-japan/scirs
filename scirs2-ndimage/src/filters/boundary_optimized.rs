//! Highly optimized boundary handling for filters with specialized implementations
//!
//! This module provides performance-optimized boundary handling with:
//! - Specialized implementations for 1D, 2D, and 3D arrays
//! - SIMD-optimized paths for common boundary modes
//! - Minimal branching in inner loops
//! - Cache-friendly memory access patterns

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::parallel_ops::*;
use scirs2_core::simd_ops::SimdUnifiedOps;
use std::fmt::Debug;

use super::{border, BorderMode};
use crate::error::{NdimageError, NdimageResult};

/// Trait for optimized boundary value computation
pub trait OptimizedBoundaryOps<T> {
    /// Get value with constant boundary mode (no bounds checking in inner loop)
    fn get_constant(&self, indices: &[isize], cval: T) -> T;

    /// Get value with nearest boundary mode (clamping)
    fn get_nearest(&self, indices: &[isize]) -> T;

    /// Get value with reflect boundary mode
    fn get_reflect(&self, indices: &[isize]) -> T;

    /// Get value with mirror boundary mode
    fn get_mirror(&self, indices: &[isize]) -> T;

    /// Get value with wrap boundary mode
    fn get_wrap(&self, indices: &[isize]) -> T;
}

/// Specialized 1D boundary handler for maximum performance
pub struct Boundary1D<'a, T> {
    data: &'a ArrayView1<'a, T>,
}

impl<'a, T: Float + FromPrimitive + Debug + Clone> Boundary1D<'a, T> {
    pub fn new(data: &'a ArrayView1<'a, T>) -> Self {
        Self { data }
    }

    #[inline(always)]
    fn at(&self, indices: &[isize], mode: BorderMode) -> Option<T> {
        mode.source_index(indices[0], self.data.len())
            .map(|i| self.data[i])
    }
}

impl<'a, T: Float + FromPrimitive + Debug + Clone> OptimizedBoundaryOps<T> for Boundary1D<'a, T> {
    #[inline(always)]
    fn get_constant(&self, indices: &[isize], cval: T) -> T {
        self.at(indices, BorderMode::Constant).unwrap_or(cval)
    }

    #[inline(always)]
    fn get_nearest(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Nearest).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_reflect(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Reflect).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_mirror(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Mirror).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_wrap(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Wrap).unwrap_or_else(T::nan)
    }
}

/// Specialized 2D boundary handler for maximum performance
pub struct Boundary2D<'a, T> {
    data: &'a ArrayView2<'a, T>,
}

impl<'a, T: Float + FromPrimitive + Debug + Clone> Boundary2D<'a, T> {
    pub fn new(data: &'a ArrayView2<'a, T>) -> Self {
        Self { data }
    }

    #[inline(always)]
    fn at(&self, indices: &[isize], mode: BorderMode) -> Option<T> {
        let (rows, columns) = self.data.dim();
        let i = mode.source_index(indices[0], rows)?;
        let j = mode.source_index(indices[1], columns)?;
        Some(self.data[[i, j]])
    }
}

impl<'a, T: Float + FromPrimitive + Debug + Clone> OptimizedBoundaryOps<T> for Boundary2D<'a, T> {
    #[inline(always)]
    fn get_constant(&self, indices: &[isize], cval: T) -> T {
        self.at(indices, BorderMode::Constant).unwrap_or(cval)
    }

    #[inline(always)]
    fn get_nearest(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Nearest).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_reflect(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Reflect).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_mirror(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Mirror).unwrap_or_else(T::nan)
    }

    #[inline(always)]
    fn get_wrap(&self, indices: &[isize]) -> T {
        self.at(indices, BorderMode::Wrap).unwrap_or_else(T::nan)
    }
}

/// Optimized convolution for 2D arrays with specialized boundary handling
#[allow(dead_code)]
pub fn convolve2d_optimized<T>(
    input: &Array2<T>,
    kernel: &Array2<T>,
    mode: BorderMode,
    cval: Option<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    border::convolve_all_axes(input, kernel, mode, cval.unwrap_or_else(T::zero))?
        .into_dimensionality()
        .map_err(|_| {
            NdimageError::DimensionError("Failed to convert back to original dimensions".into())
        })
}

/// Optimized 1D convolution with boundary handling
#[allow(dead_code)]
pub fn convolve1d_optimized<T>(
    input: &Array1<T>,
    kernel: &Array1<T>,
    mode: BorderMode,
    cval: Option<T>,
) -> NdimageResult<Array1<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + SimdUnifiedOps + 'static,
{
    border::convolve_all_axes(input, kernel, mode, cval.unwrap_or_else(T::zero))?
        .into_dimensionality()
        .map_err(|_| {
            NdimageError::DimensionError("Failed to convert back to original dimensions".into())
        })
}

/// Apply a generic filter with optimized boundary handling for 2D arrays
#[allow(dead_code)]
pub fn apply_filter2d_optimized<T, F>(
    input: &Array2<T>,
    kernelshape: (usize, usize),
    mode: BorderMode,
    cval: Option<T>,
    mut filter_fn: F,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
    F: FnMut(&Boundary2D<T>, usize, usize, (usize, usize), (isize, isize)) -> T
        + Clone
        + Send
        + Sync,
{
    let (h, w) = input.dim();
    let (kh, kw) = kernelshape;
    let kh_half = (kh / 2) as isize;
    let kw_half = (kw / 2) as isize;

    let mut output = Array2::zeros((h, w));
    let view = input.view();
    let boundary = Boundary2D::new(&view);

    // Parallel processing for large arrays
    if h * w > 10000 {
        let rows: Vec<usize> = (0..h).collect();

        let process_row = |&i: &usize| -> Result<Vec<T>, scirs2_core::CoreError> {
            let view = input.view();
            let boundary = Boundary2D::new(&view);
            let mut filter_fn_clone = filter_fn.clone();
            let mut row_result = Vec::with_capacity(w);

            for j in 0..w {
                let val = filter_fn_clone(&boundary, i, j, kernelshape, (kh_half, kw_half));
                row_result.push(val);
            }

            Ok(row_result)
        };

        let results = parallel_map_result(&rows, process_row)?;

        for (i, row_data) in results.into_iter().enumerate() {
            for (j, val) in row_data.into_iter().enumerate() {
                output[[i, j]] = val;
            }
        }
    } else {
        // Sequential processing
        for i in 0..h {
            for j in 0..w {
                output[[i, j]] = filter_fn(&boundary, i, j, kernelshape, (kh_half, kw_half));
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{arr1, arr2};

    #[test]
    fn test_boundary1d_modes() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0]);
        let view = data.view();
        let boundary = Boundary1D::new(&view);

        // Test constant mode
        assert_eq!(boundary.get_constant(&[-1], 0.0), 0.0);
        assert_eq!(boundary.get_constant(&[0], 0.0), 1.0);
        assert_eq!(boundary.get_constant(&[4], 0.0), 0.0);

        // Test nearest mode
        assert_eq!(boundary.get_nearest(&[-1]), 1.0);
        assert_eq!(boundary.get_nearest(&[0]), 1.0);
        assert_eq!(boundary.get_nearest(&[4]), 4.0);

        // Test wrap mode
        assert_eq!(boundary.get_wrap(&[-1]), 4.0);
        assert_eq!(boundary.get_wrap(&[4]), 1.0);
    }

    #[test]
    fn test_convolve2d_optimized() {
        let input = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let kernel = arr2(&[[1.0, 0.0], [0.0, 1.0]]);

        let result = convolve2d_optimized(&input, &kernel, BorderMode::Constant, Some(0.0))
            .expect("Operation failed");

        assert_eq!(result.shape(), input.shape());
        // scipy.ndimage.convolve(input, kernel, mode="constant")
        assert_eq!(
            result,
            arr2(&[[6.0, 8.0, 3.0], [12.0, 14.0, 6.0], [7.0, 8.0, 9.0]])
        );
    }
}
