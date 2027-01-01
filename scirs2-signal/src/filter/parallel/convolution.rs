//! Parallel convolution operations
//!
//! This module provides parallel implementations of convolution operations
//! including 1D and 2D convolution with various modes and boundary conditions.

use crate::blocks::{convolution_row, convolve_range, mode_range};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::parallel_ops::*;
use std::fmt::Debug;

/// Parallel convolution
///
/// The samples of the result are computed in blocks, in parallel; the result is that of
/// [`convolve`](crate::convolve::convolve).
///
/// # Arguments
///
/// * `a` - First signal
/// * `v` - Second signal (kernel)
/// * `mode` - Convolution mode ("full", "same", "valid")
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Convolution result
pub fn parallel_convolve<T, U>(
    a: &[T],
    v: &[U],
    mode: &str,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug + Send + Sync,
    U: Float + NumCast + Debug + Send + Sync,
{
    let to_f64 = |x: Option<f64>| {
        x.ok_or_else(|| SignalError::ValueError("Could not convert the input to f64".to_string()))
    };
    let a: Vec<f64> = a
        .iter()
        .map(|&x| to_f64(NumCast::from(x)))
        .collect::<SignalResult<_>>()?;
    let v: Vec<f64> = v
        .iter()
        .map(|&x| to_f64(NumCast::from(x)))
        .collect::<SignalResult<_>>()?;
    convolve_range(&a, &v, mode_range(a.len(), v.len(), mode)?, chunk_size)
}

/// Parallel 2D convolution for image filtering
///
/// # Arguments
///
/// * `image` - 2D input array (image)
/// * `kernel` - 2D convolution kernel
/// * `mode` - Convolution mode
/// * `boundary` - Boundary handling: "zero", "reflect" or "wrap" ("fill", "symm" and "wrap" of
///   `scipy.signal.convolve2d`)
///
/// # Returns
///
/// * Filtered 2D array
pub fn parallel_convolve2d(
    image: &Array2<f64>,
    kernel: &Array2<f64>,
    mode: &str,
    boundary: &str,
) -> SignalResult<Array2<f64>> {
    let (img_rows, img_cols) = image.dim();
    let (ker_rows, ker_cols) = kernel.dim();

    let rows: Vec<usize> = mode_range(img_rows, ker_rows, mode)?.collect();
    let columns = mode_range(img_cols, ker_cols, mode)?;

    // Sample (i, j) of the convolution of the image is sample (i + pad, j + pad) of that of the
    // image with its continuation
    let (pad_rows, pad_cols) = (ker_rows - 1, ker_cols - 1);
    let padded = pad_image(image, pad_rows, pad_cols, boundary)?;
    let shape = (rows.len(), columns.len());
    let columns = columns.start + pad_cols..columns.end + pad_cols;
    let values = parallel_map(&rows, |&row| {
        convolution_row(
            padded.view(),
            kernel.view(),
            row + pad_rows,
            columns.clone(),
        )
    });
    Array2::from_shape_vec(shape, values.concat())
        .map_err(|e| SignalError::DimensionMismatch(e.to_string()))
}

/// Pad image for boundary handling
pub(crate) fn pad_image(
    image: &Array2<f64>,
    pad_rows: usize,
    pad_cols: usize,
    boundary: &str,
) -> SignalResult<Array2<f64>> {
    // Sample of `n` samples at a position that can be outside; continuations repeat as often as needed
    let source: fn(isize, isize) -> Option<usize> = match boundary {
        "zero" => |at, n| (0..n).contains(&at).then_some(at as usize),
        "wrap" => |at, n| Some(at.rem_euclid(n) as usize),
        "reflect" => |at, n| {
            let at = at.rem_euclid(2 * n);
            Some(at.min(2 * n - 1 - at) as usize)
        },
        _ => {
            return Err(SignalError::ValueError(format!(
                "Unknown boundary condition: {boundary}"
            )))
        }
    };
    let (rows, cols) = image.dim();
    Ok(Array2::from_shape_fn(
        (rows + 2 * pad_rows, cols + 2 * pad_cols),
        |(i, j)| {
            let row = source(i as isize - pad_rows as isize, rows as isize);
            let column = source(j as isize - pad_cols as isize, cols as isize);
            row.zip(column).map_or(0.0, |index| image[index])
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_convolve() {
        let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0];
        let kernel = vec![0.25, 0.5, 0.25];

        let result = parallel_convolve(&signal, &kernel, "same", None);
        assert!(result.is_ok());
        let convolved = result.expect("Operation failed");
        assert_eq!(convolved.len(), signal.len());
    }

    #[test]
    fn test_parallel_convolve_modes() {
        let signal = vec![1.0, 2.0, 3.0];
        let kernel = vec![1.0, 0.5];

        // Test "full" mode
        let full_result =
            parallel_convolve(&signal, &kernel, "full", None).expect("Operation failed");
        assert_eq!(full_result.len(), signal.len() + kernel.len() - 1);

        // Test "same" mode
        let same_result =
            parallel_convolve(&signal, &kernel, "same", None).expect("Operation failed");
        assert_eq!(same_result.len(), signal.len());

        // Test "valid" mode
        let valid_result =
            parallel_convolve(&signal, &kernel, "valid", None).expect("Operation failed");
        assert_eq!(valid_result.len(), signal.len() - kernel.len() + 1);
    }

    #[test]
    fn test_parallel_convolve2d() {
        let image =
            Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
                .expect("Operation failed");

        let kernel =
            Array2::from_shape_vec((2, 2), vec![0.25, 0.25, 0.25, 0.25]).expect("Operation failed");

        let result = parallel_convolve2d(&image, &kernel, "valid", "zero");
        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.dim(), (2, 2));
    }

    #[test]
    fn test_pad_image_zero() {
        let image =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");
        let padded = pad_image(&image, 1, 1, "zero").expect("Operation failed");

        assert_eq!(padded.dim(), (4, 4));
        assert_eq!(padded[[1, 1]], 1.0); // Original top-left
        assert_eq!(padded[[0, 0]], 0.0); // Padded region
    }

    #[test]
    fn test_pad_image_reflect() {
        let image =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");
        let padded = pad_image(&image, 1, 1, "reflect").expect("Operation failed");

        assert_eq!(padded.dim(), (4, 4));
        assert_eq!(padded[[1, 1]], 1.0); // Original top-left
    }
}
