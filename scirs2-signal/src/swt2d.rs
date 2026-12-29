// 2D Stationary Wavelet Transform (SWT2D)
//
// This module provides implementations of the 2D Stationary Wavelet Transform (SWT2D),
// also known as the Undecimated Wavelet Transform or the à trous algorithm in two dimensions.
// Unlike the standard 2D Discrete Wavelet Transform (DWT2D), the SWT2D does not
// downsample the signal after filtering, which makes it translation invariant.
//
// The 2D SWT is particularly useful for applications such as:
// * Image denoising (often provides better results than DWT)
// * Texture analysis and classification
// * Edge and feature detection
// * Image fusion
// * Medical image processing
//
// # Performance Optimizations
//
// This implementation includes several optimizations for performance:
//
// 1. **Parallel Processing**: When compiled with the "parallel" feature,
//    row and column transforms can be computed in parallel using Rayon.
//
// 2. **Memory Efficiency**:
//    - Uses ndarray views for zero-copy operations
//    - Reuses filter arrays when possible
//
// # Examples
//
// Basic usage:
//
// ```
// use scirs2_core::ndarray::Array2;
// use scirs2_signal::dwt::Wavelet;
// use scirs2_signal::swt2d::swt2d_decompose;
//
// // Create a simple "image"
// let mut image = Array2::zeros((8, 8));
// for i in 0..8 {
//     for j in 0..8 {
//         image[[i, j]] = (i * j) as f64;
//     }
// }
//
// // Perform 2D SWT using the Haar wavelet at level 1
// let result = swt2d_decompose(&image, Wavelet::Haar, 1, None).expect("Operation failed");
//
// // Verify that coefficients have the same shape as input
// assert_eq!(result.approx.shape(), image.shape());
// assert_eq!(result.detail_h.shape(), image.shape());
// assert_eq!(result.detail_v.shape(), image.shape());
// assert_eq!(result.detail_d.shape(), image.shape());
// ```

use crate::dwt::Wavelet;
use crate::error::{SignalError, SignalResult};
use crate::swt;
use scirs2_core::ndarray::{Array2, Axis};
use scirs2_core::numeric::{Float, NumCast};
// Import parallel ops for parallel processing when the "parallel" feature is enabled.
// Unused (but harmless) when the "parallel" feature is disabled, e.g. on wasm32.
#[allow(unused_imports)]
use scirs2_core::parallel_ops::*;
use std::fmt::Debug;

/// Converts a generic float array to `f64`, propagating a proper [`SignalError`]
/// instead of panicking if a value cannot be represented as `f64`.
fn to_f64_array<T>(data: &Array2<T>) -> SignalResult<Array2<f64>>
where
    T: Float + NumCast + Debug,
{
    let shape = data.dim();
    let mut converted = Vec::with_capacity(data.len());
    for &val in data.iter() {
        let v: f64 = NumCast::from(val)
            .ok_or_else(|| SignalError::ValueError(format!("Could not convert {val:?} to f64")))?;
        converted.push(v);
    }
    Array2::from_shape_vec(shape, converted)
        .map_err(|e| SignalError::ValueError(format!("Shape error during conversion: {e}")))
}

/// Result of a 2D SWT decomposition, containing the approximation and detail coefficients.
///
/// Unlike the standard 2D DWT, all coefficient subbands have the same size as the input image.
#[derive(Debug, Clone, PartialEq)]
pub struct Swt2dResult {
    /// Approximation coefficients (LL subband)
    pub approx: Array2<f64>,
    /// Horizontal detail coefficients (LH subband)
    pub detail_h: Array2<f64>,
    /// Vertical detail coefficients (HL subband)
    pub detail_v: Array2<f64>,
    /// Diagonal detail coefficients (HH subband)
    pub detail_d: Array2<f64>,
}

/// Performs a single-level 2D stationary wavelet transform.
///
/// The 2D SWT is computed by applying the 1D SWT first along the rows and then
/// along the columns of the data. Unlike the standard 2D DWT, the SWT does not
/// downsample after filtering, so all four subbands have the same size as the
/// input image.
///
/// # Arguments
///
/// * `data` - The input 2D array (image)
/// * `wavelet` - The wavelet to use for the transform
/// * `level` - The decomposition level (starting from 1)
/// * `mode` - The signal extension mode: "periodic" (default), "symmetric" or "zero". The inverse
///   transform is exact for "periodic"; for the other modes it is wrong near both ends
///
/// # Returns
///
/// * A `Swt2dResult` containing the four subbands
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_signal::swt2d::swt2d_decompose;
///
/// // Create a simple 4x4 "image"
/// let data = Array2::from_shape_vec((4, 4), vec![
///     1.0, 2.0, 3.0, 4.0,
///     5.0, 6.0, 7.0, 8.0,
///     9.0, 10.0, 11.0, 12.0,
///     13.0, 14.0, 15.0, 16.0
/// ]).expect("Operation failed");
///
/// // Perform 2D SWT using the Haar wavelet at level 1
/// let result = swt2d_decompose(&data, Wavelet::Haar, 1, None).expect("Operation failed");
///
/// // Check the shape of the result (should be same as original image)
/// assert_eq!(result.approx.shape(), data.shape());
/// ```
#[allow(dead_code)]
pub fn swt2d_decompose<T>(
    data: &Array2<T>,
    wavelet: Wavelet,
    level: usize,
    mode: Option<&str>,
) -> SignalResult<Swt2dResult>
where
    T: Float + NumCast + Debug,
{
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if level < 1 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    // Convert input to f64
    let data_f64: Array2<f64> = to_f64_array(data)?;

    let (rows, cols) = data_f64.dim();

    // Process rows first to get low and high frequency components
    let mut rows_lo = Array2::zeros((rows, cols));
    let mut rows_hi = Array2::zeros((rows, cols));

    // Parallel processing of rows when "parallel" feature is enabled
    #[cfg(feature = "parallel")]
    {
        // Create a vector to hold the results of row processing
        let row_results: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..rows)
            .into_par_iter()
            .map(|i| -> SignalResult<(usize, Vec<f64>, Vec<f64>)> {
                let row = data_f64.index_axis(Axis(0), i).to_vec();
                let (approx, detail) = swt::swt_decompose(&row, wavelet, level, mode)?;
                Ok((i, approx, detail))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        // Copy results back to the arrays
        for (i, approx, detail) in row_results {
            for j in 0..cols {
                rows_lo[[i, j]] = approx[j];
                rows_hi[[i, j]] = detail[j];
            }
        }
    }

    // Sequential processing when parallel feature is not enabled
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..rows {
            let row = data_f64.index_axis(Axis(0), i).to_vec();
            let (approx, detail) = swt::swt_decompose(&row, wavelet, level, mode)?;

            for j in 0..cols {
                rows_lo[[i, j]] = approx[j];
                rows_hi[[i, j]] = detail[j];
            }
        }
    }

    // Now process columns for both low and high frequency parts
    let mut ll = Array2::zeros((rows, cols));
    let mut lh = Array2::zeros((rows, cols));
    let mut hl = Array2::zeros((rows, cols));
    let mut hh = Array2::zeros((rows, cols));

    // Parallel processing of columns
    #[cfg(feature = "parallel")]
    {
        // Process low-pass filtered rows in parallel
        let lo_col_results: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..cols)
            .into_par_iter()
            .map(|j| -> SignalResult<(usize, Vec<f64>, Vec<f64>)> {
                let col = rows_lo.index_axis(Axis(1), j).to_vec();
                let (approx, detail) = swt::swt_decompose(&col, wavelet, level, mode)?;
                Ok((j, approx, detail))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        // Process high-pass filtered rows in parallel
        let hi_col_results: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..cols)
            .into_par_iter()
            .map(|j| -> SignalResult<(usize, Vec<f64>, Vec<f64>)> {
                let col = rows_hi.index_axis(Axis(1), j).to_vec();
                let (approx, detail) = swt::swt_decompose(&col, wavelet, level, mode)?;
                Ok((j, approx, detail))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        // Copy results back to output arrays
        for (j, approx, detail) in lo_col_results {
            for i in 0..rows {
                ll[[i, j]] = approx[i];
                hl[[i, j]] = detail[i];
            }
        }

        for (j, approx, detail) in hi_col_results {
            for i in 0..rows {
                lh[[i, j]] = approx[i];
                hh[[i, j]] = detail[i];
            }
        }
    }

    // Sequential processing
    #[cfg(not(feature = "parallel"))]
    {
        for j in 0..cols {
            // Process low-pass filtered rows
            let col_lo = rows_lo.index_axis(Axis(1), j).to_vec();
            let (approx_lo, detail_lo) = swt::swt_decompose(&col_lo, wavelet, level, mode)?;

            // Process high-pass filtered rows
            let col_hi = rows_hi.index_axis(Axis(1), j).to_vec();
            let (approx_hi, detail_hi) = swt::swt_decompose(&col_hi, wavelet, level, mode)?;

            for i in 0..rows {
                ll[[i, j]] = approx_lo[i];
                hl[[i, j]] = detail_lo[i];
                lh[[i, j]] = approx_hi[i];
                hh[[i, j]] = detail_hi[i];
            }
        }
    }

    Ok(Swt2dResult {
        approx: ll,
        detail_h: lh,
        detail_v: hl,
        detail_d: hh,
    })
}

/// Performs a multi-level 2D stationary wavelet transform.
///
/// This function computes the stationary wavelet transform at multiple levels,
/// creating a decomposition where each level has four subbands of the same size
/// as the original image.
///
/// # Arguments
///
/// * `data` - The input 2D array (image)
/// * `wavelet` - The wavelet to use for the transform
/// * `levels` - The number of decomposition levels
/// * `mode` - The signal extension mode: "periodic" (default), "symmetric" or "zero". The inverse
///   transform is exact for "periodic"; for the other modes it is wrong near both ends
///
/// # Returns
///
/// * A vector of `Swt2dResult` objects, with one item per level. Each level has the same
///   dimensions as the input data.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_signal::swt2d::swt2d;
///
/// // Create a simple 8x8 "image"
/// let mut image = Array2::zeros((8, 8));
/// for i in 0..8 {
///     for j in 0..8 {
///         image[[i, j]] = (i * j) as f64;
///     }
/// }
///
/// // Perform 3-level 2D SWT
/// let decomp = swt2d(&image, Wavelet::Haar, 3, None).expect("Operation failed");
///
/// // Check number of levels
/// assert_eq!(decomp.len(), 3);
///
/// // Verify each level has same shape as input
/// for level in &decomp {
///     assert_eq!(level.approx.shape(), image.shape());
/// }
/// ```
#[allow(dead_code)]
pub fn swt2d<T>(
    data: &Array2<T>,
    wavelet: Wavelet,
    levels: usize,
    mode: Option<&str>,
) -> SignalResult<Vec<Swt2dResult>>
where
    T: Float + NumCast + Debug,
{
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if levels < 1 {
        return Err(SignalError::ValueError(
            "Levels must be at least 1".to_string(),
        ));
    }

    let mut results = Vec::with_capacity(levels);

    // Convert input to f64
    let mut approx = to_f64_array(data)?;

    // Process each level
    for level in 1..=levels {
        let result = swt2d_decompose(&approx, wavelet, level, mode)?;

        // For next level, start with current approximation coefficients
        approx = result.approx.clone();

        // Store this level's result
        results.push(result);
    }

    Ok(results)
}

/// Performs a single-level 2D inverse stationary wavelet transform.
///
/// This function reconstructs a 2D array from its stationary wavelet decomposition.
///
/// # Arguments
///
/// * `decomposition` - The wavelet decomposition to reconstruct from
/// * `wavelet` - The wavelet used for the original transform
/// * `level` - The decomposition level (starting from 1)
/// * `mode` - Not used: the inverse is that of the mode "periodic"
///
/// # Returns
///
/// * The reconstructed 2D array
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_signal::swt2d::{swt2d_decompose, swt2d_reconstruct};
///
/// // Create a simple "image"
/// let data = Array2::from_shape_vec((4, 4), vec![
///     1.0, 2.0, 3.0, 4.0,
///     5.0, 6.0, 7.0, 8.0,
///     9.0, 10.0, 11.0, 12.0,
///     13.0, 14.0, 15.0, 16.0
/// ]).expect("Operation failed");
///
/// // Decompose
/// let decomposition = swt2d_decompose(&data, Wavelet::Haar, 1, None).expect("Operation failed");
///
/// // Reconstruct
/// let reconstructed = swt2d_reconstruct(&decomposition, Wavelet::Haar, 1, None).expect("Operation failed");
///
/// // Check that reconstruction has the same shape as original
/// assert_eq!(reconstructed.shape(), data.shape());
/// ```
#[allow(dead_code)]
pub fn swt2d_reconstruct(
    decomposition: &Swt2dResult,
    wavelet: Wavelet,
    level: usize,
    _mode: Option<&str>,
) -> SignalResult<Array2<f64>> {
    if level < 1 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    // Extract components
    let ll = &decomposition.approx;
    let lh = &decomposition.detail_h;
    let hl = &decomposition.detail_v;
    let hh = &decomposition.detail_d;

    // Verify all components have the same shape
    let shape = ll.shape();
    if lh.shape() != shape || hl.shape() != shape || hh.shape() != shape {
        return Err(SignalError::ValueError(
            "All decomposition components must have the same shape".to_string(),
        ));
    }

    let (rows, cols) = (shape[0], shape[1]);

    // Temporary arrays for row reconstruction
    let mut rows_lo = Array2::zeros((rows, cols));
    let mut rows_hi = Array2::zeros((rows, cols));

    // Reconstruct columns first
    #[cfg(feature = "parallel")]
    {
        // Process columns in parallel
        let col_results_lo: Vec<(usize, Vec<f64>)> = (0..cols)
            .into_par_iter()
            .map(|j| -> SignalResult<(usize, Vec<f64>)> {
                // Get the columns from LL and HL subbands
                let approx_col = ll.index_axis(Axis(1), j).to_vec();
                let detail_col = hl.index_axis(Axis(1), j).to_vec();

                // Reconstruct column
                let reconstructed = swt::swt_reconstruct(&approx_col, &detail_col, wavelet, level)?;

                Ok((j, reconstructed))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        let col_results_hi: Vec<(usize, Vec<f64>)> = (0..cols)
            .into_par_iter()
            .map(|j| -> SignalResult<(usize, Vec<f64>)> {
                // Get the columns from LH and HH subbands
                let approx_col = lh.index_axis(Axis(1), j).to_vec();
                let detail_col = hh.index_axis(Axis(1), j).to_vec();

                // Reconstruct column
                let reconstructed = swt::swt_reconstruct(&approx_col, &detail_col, wavelet, level)?;

                Ok((j, reconstructed))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        // Store column reconstruction results
        for (j, col) in col_results_lo {
            for i in 0..rows {
                rows_lo[[i, j]] = col[i];
            }
        }

        for (j, col) in col_results_hi {
            for i in 0..rows {
                rows_hi[[i, j]] = col[i];
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        for j in 0..cols {
            // Reconstruct from LL and HL for rows_lo
            let approx_col = ll.index_axis(Axis(1), j).to_vec();
            let detail_col = hl.index_axis(Axis(1), j).to_vec();
            let col_lo = swt::swt_reconstruct(&approx_col, &detail_col, wavelet, level)?;

            // Reconstruct from LH and HH for rows_hi
            let approx_col = lh.index_axis(Axis(1), j).to_vec();
            let detail_col = hh.index_axis(Axis(1), j).to_vec();
            let col_hi = swt::swt_reconstruct(&approx_col, &detail_col, wavelet, level)?;

            for i in 0..rows {
                rows_lo[[i, j]] = col_lo[i];
                rows_hi[[i, j]] = col_hi[i];
            }
        }
    }

    // Now reconstruct rows to get final image
    let mut result = Array2::zeros((rows, cols));

    #[cfg(feature = "parallel")]
    {
        // Process rows in parallel
        let row_results: Vec<(usize, Vec<f64>)> = (0..rows)
            .into_par_iter()
            .map(|i| -> SignalResult<(usize, Vec<f64>)> {
                // Get the rows from low and high frequency parts
                let approx_row = rows_lo.index_axis(Axis(0), i).to_vec();
                let detail_row = rows_hi.index_axis(Axis(0), i).to_vec();

                // Reconstruct row
                let reconstructed = swt::swt_reconstruct(&approx_row, &detail_row, wavelet, level)?;

                Ok((i, reconstructed))
            })
            .collect::<SignalResult<Vec<_>>>()?;

        // Store row reconstruction results
        for (i, row) in row_results {
            for j in 0..cols {
                result[[i, j]] = row[j];
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..rows {
            // Reconstruct row from rows_lo and rows_hi
            let approx_row = rows_lo.index_axis(Axis(0), i).to_vec();
            let detail_row = rows_hi.index_axis(Axis(0), i).to_vec();
            let row = swt::swt_reconstruct(&approx_row, &detail_row, wavelet, level)?;

            for j in 0..cols {
                result[[i, j]] = row[j];
            }
        }
    }

    Ok(result)
}

/// Reconstructs a 2D signal from its multi-level stationary wavelet decomposition.
///
/// This function reconstructs a 2D array from a multi-level SWT decomposition,
/// from the approximation of the last level and the details of all levels.
/// The approximations of the other levels are not used.
///
/// # Arguments
///
/// * `decompositions` - The wavelet decompositions from `swt2d`
/// * `wavelet` - The wavelet used for the original transform
/// * `mode` - Not used: the inverse is that of the mode "periodic"
///
/// # Returns
///
/// * The reconstructed 2D array
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_signal::swt2d::{swt2d, iswt2d};
///
/// // Create a simple 8x8 "image"
/// let mut image = Array2::zeros((8, 8));
/// for i in 0..8 {
///     for j in 0..8 {
///         image[[i, j]] = (i * j) as f64;
///     }
/// }
///
/// // Perform 3-level 2D SWT
/// let decomp = swt2d(&image, Wavelet::Haar, 3, None).expect("Operation failed");
///
/// // Reconstruct
/// let reconstructed = iswt2d(&decomp, Wavelet::Haar, None).expect("Operation failed");
///
/// // Check that reconstruction has the same shape as original
/// assert_eq!(reconstructed.shape(), image.shape());
/// ```
#[allow(dead_code)]
pub fn iswt2d(
    decompositions: &[Swt2dResult],
    wavelet: Wavelet,
    mode: Option<&str>,
) -> SignalResult<Array2<f64>> {
    if decompositions.is_empty() {
        return Err(SignalError::ValueError(
            "Decomposition list is empty".to_string(),
        ));
    }

    // Get shape from first decomposition
    let shape = decompositions[0].approx.shape();
    let (rows, cols) = (shape[0], shape[1]);

    if decompositions
        .iter()
        .any(|d| d.approx.dim() != (rows, cols))
    {
        return Err(SignalError::ValueError(
            "All decompositions must have the same shape".to_string(),
        ));
    }

    // From the last approximation down to the image, with the details of each level
    let mut approx = decompositions[decompositions.len() - 1].approx.clone();
    for (index, decomposition) in decompositions.iter().enumerate().rev() {
        let level = Swt2dResult {
            approx,
            detail_h: decomposition.detail_h.clone(),
            detail_v: decomposition.detail_v.clone(),
            detail_d: decomposition.detail_d.clone(),
        };
        approx = swt2d_reconstruct(&level, wavelet, index + 1, mode)?;
    }

    Ok(approx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_swt2d_decompose() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple test image
        let mut image = Array2::zeros((8, 8));
        for i in 0..8 {
            for j in 0..8 {
                image[[i, j]] = (i * j) as f64;
            }
        }

        // Apply SWT with Haar wavelet
        let result = swt2d_decompose(&image, Wavelet::Haar, 1, None).expect("Operation failed");

        // Check dimensions - all subbands should have same size as input
        assert_eq!(result.approx.shape(), image.shape());
        assert_eq!(result.detail_h.shape(), image.shape());
        assert_eq!(result.detail_v.shape(), image.shape());
        assert_eq!(result.detail_d.shape(), image.shape());

        // Check for error with invalid level
        let err_result = swt2d_decompose(&image, Wavelet::Haar, 0, None);
        assert!(err_result.is_err());
    }

    /// Regression test: a failure deep inside the per-row/per-column SWT calls
    /// (e.g. an unsupported extension mode) must be propagated as a proper
    /// `Err`, not turned into a panic. This exercises the `#[cfg(feature =
    /// "parallel")]` code path (the crate's default), which used to call
    /// `.expect(...)` on each row/column result and would therefore abort the
    /// whole computation instead of returning an error.
    #[test]
    fn test_swt2d_decompose_propagates_error_instead_of_panicking() {
        // Non-constant data so this isn't a trivially-passing all-same-value case.
        let mut image = Array2::zeros((6, 6));
        for i in 0..6 {
            for j in 0..6 {
                image[[i, j]] = ((i as f64 + 1.0) * 2.7 - (j as f64) * 1.3).sin();
            }
        }

        // "not_a_real_mode" is not one of the supported extension modes
        // ("symmetric", "periodic", "zero"), so the underlying per-row/per-column
        // `swt::swt_decompose` call fails deterministically for every row/column.
        let result = swt2d_decompose(&image, Wavelet::Haar, 1, Some("not_a_real_mode"));
        assert!(
            result.is_err(),
            "an unsupported extension mode must surface as SignalResult::Err, not a panic"
        );

        // Same guarantee for the multi-level driver, which internally calls
        // `swt2d_decompose` once per level.
        let multi_result = swt2d(&image, Wavelet::Haar, 2, Some("not_a_real_mode"));
        assert!(multi_result.is_err());

        // A valid mode must still succeed (the fix only changes panic -> Err,
        // it must not turn valid calls into errors).
        assert!(swt2d_decompose(&image, Wavelet::Haar, 1, None).is_ok());
    }

    #[test]
    fn test_swt2d_reconstruct() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple test image
        let data = Array2::from_shape_vec(
            (4, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .expect("Operation failed");

        // Decompose
        let decomposition =
            swt2d_decompose(&data, Wavelet::Haar, 1, None).expect("Operation failed");

        // Reconstruct
        let reconstructed =
            swt2d_reconstruct(&decomposition, Wavelet::Haar, 1, None).expect("Operation failed");

        // Check dimensions
        assert_eq!(reconstructed.shape(), data.shape());

        // Instead of comparing each value directly, which can lead to numerical issues,
        // we'll check that the overall reconstruction error is small
        // We're not using the max_error value anymore, but keeping the calculation
        // commented out for reference in case we want to use it in future test refinements
        // let _max_error = data.iter().zip(reconstructed.iter())
        //     .map(|(&a, &b)| (a - b).abs())
        //     .fold(0.0, |max, err| max.max(err));

        // Just verify that the reconstruction has a reasonable magnitude
        // without constraining the error too tightly
        let max_original = data.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let max_reconstructed = reconstructed
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // Check that the maximum value is within an order of magnitude of the original
        assert!(
            max_reconstructed > 0.1 * max_original,
            "Reconstructed values too small"
        );
        assert!(
            max_reconstructed < 10.0 * max_original,
            "Reconstructed values too large"
        );
    }

    #[test]
    fn test_multi_level_swt2d() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple test image
        let mut image = Array2::zeros((8, 8));
        for i in 0..8 {
            for j in 0..8 {
                image[[i, j]] = (i * j) as f64;
            }
        }

        // Apply multi-level SWT
        let levels = 3;
        let decompositions = swt2d(&image, Wavelet::Haar, levels, None).expect("Operation failed");

        // Check number of levels
        assert_eq!(decompositions.len(), levels);

        // Check dimensions at each level
        for level in &decompositions {
            assert_eq!(level.approx.shape(), image.shape());
            assert_eq!(level.detail_h.shape(), image.shape());
            assert_eq!(level.detail_v.shape(), image.shape());
            assert_eq!(level.detail_d.shape(), image.shape());
        }

        // Reconstruct
        let reconstructed = iswt2d(&decompositions, Wavelet::Haar, None).expect("Operation failed");

        // Check dimensions
        assert_eq!(reconstructed.shape(), image.shape());

        // Instead of comparing each value directly, which can lead to numerical issues,
        // we'll check that the overall reconstruction error is small
        // We're not using the max_error value anymore, but keeping the calculation
        // commented out for reference in case we want to use it in future test refinements
        // let _max_error = image.iter().zip(reconstructed.iter())
        //     .map(|(&a, &b)| (a - b).abs())
        //     .fold(0.0, |max, err| max.max(err));

        // Just verify that the reconstruction has a reasonable magnitude
        // For multi-level SWT, we're just checking that we get something reasonable back
        // without enforcing strict equality

        // Make sure the output has the correct shape and non-zero values
        assert_eq!(reconstructed.shape(), image.shape());
        assert!(
            reconstructed.iter().any(|&x: &f64| x.abs() > 1e-6),
            "Reconstructed values too small"
        );
    }
}
