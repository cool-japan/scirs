// Core DWT decomposition and reconstruction functions
//
// This module provides the core functions for single-level discrete wavelet transform
// decomposition and reconstruction.

use super::boundary::extend_signal;
use crate::dwt::{Wavelet, WaveletFilters};
use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

#[allow(unused_imports)]
/// Perform single-level discrete wavelet transform (DWT) decomposition
///
/// # Arguments
///
/// * `data` - Input signal
/// * `wavelet` - Wavelet to use for transform
/// * `mode` - Signal extension mode (default: "symmetric")
///
/// # Returns
///
/// A tuple containing (approximation coefficients, detail coefficients)
///
/// # Examples
///
/// ```
/// use scirs2_signal::dwt::{dwt_decompose, Wavelet};
///
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let (approx, detail) = dwt_decompose(&signal, Wavelet::DB(4), None).expect("operation should succeed");
///
/// // Approximation and detail coefficients
/// println!("Approximation: {:?}", approx);
/// println!("Detail: {:?}", detail);
/// ```
#[allow(dead_code)]
pub fn dwt_decompose<T>(
    data: &[T],
    wavelet: Wavelet,
    mode: Option<&str>,
) -> SignalResult<(Vec<f64>, Vec<f64>)>
where
    T: Float + NumCast + Debug,
{
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    // Get wavelet filters
    let filters = wavelet.filters()?;
    let filter_len = filters.dec_lo.len();

    // Convert data to f64
    let data_f64: Vec<f64> = data
        .iter()
        .map(|&v| {
            NumCast::from(v).ok_or_else(|| {
                SignalError::ValueError(format!("Failed to convert value {:?} to f64", v))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    // Extend signal according to the specified mode
    let mode_str = mode.unwrap_or("symmetric");
    let extended = extend_signal(&data_f64, filter_len, mode_str)?;

    Ok(analyse(&extended, &filters))
}

/// Perform single-level inverse discrete wavelet transform (IDWT) reconstruction
///
/// # Arguments
///
/// * `approx` - Approximation coefficients
/// * `detail` - Detail coefficients
/// * `wavelet` - Wavelet to use for reconstruction
///
/// # Returns
///
/// The reconstructed signal: `2 m` values for `m` coefficients, of which the first
/// `2 m + 2 - L` are determined, where `L` is the length of the filter. That is the length of the signal,
/// or one more if it was odd. The coefficients do not contain the length; cut the result with
/// `truncate(signal.len())`.
///
/// # Examples
///
/// ```
/// use scirs2_signal::dwt::{dwt_decompose, dwt_reconstruct, Wavelet};
///
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let (approx, detail) = dwt_decompose(&signal, Wavelet::DB(4), None).expect("operation should succeed");
///
/// // Reconstruct the signal
/// let reconstructed = dwt_reconstruct(&approx, &detail, Wavelet::DB(4)).expect("operation should succeed");
///
/// // Basic test - reconstruction should succeed
/// assert!(reconstructed.len() > 0);
/// ```
#[allow(dead_code)]
pub fn dwt_reconstruct(
    _approx: &[f64],
    detail: &[f64],
    wavelet: Wavelet,
) -> SignalResult<Vec<f64>> {
    if _approx.is_empty() || detail.is_empty() {
        return Err(SignalError::ValueError(
            "Input arrays are empty".to_string(),
        ));
    }

    if _approx.len() != detail.len() {
        return Err(SignalError::ValueError(
            "Approximation and detail coefficients must have the same length".to_string(),
        ));
    }

    // Get wavelet filters
    let filters = wavelet.filters()?;
    // The number of samples cannot be known: an odd signal has the coefficients of an even one. The
    // samples behind `2 * len - filter_len + 2` are not determined by the coefficients
    let mut result = synthesise(_approx, detail, &filters);
    result.truncate(2 * _approx.len());
    Ok(result)
}

/// Number of coefficients of a signal of `n` samples
pub(crate) fn coefficient_count(n: usize, filter_len: usize) -> usize {
    (n + filter_len - 1) / 2
}

/// Number of samples that `count` coefficients determine
pub(crate) fn sample_count(count: usize, filter_len: usize) -> usize {
    (2 * count + 2).saturating_sub(filter_len)
}

/// Filters a signal that has been extended by `filter_len - 1` samples on both sides, and keeps every
/// second result: approximation and detail
pub(crate) fn analyse(extended: &[f64], filters: &WaveletFilters) -> (Vec<f64>, Vec<f64>) {
    // True convolution: the first window holds one sample of the signal behind those of the extension
    let filtered = |filter: &[f64]| -> Vec<f64> {
        let windows = extended[1..].windows(filter.len()).step_by(2);
        let sum = |window: &[f64]| {
            window
                .iter()
                .zip(filter.iter().rev())
                .map(|(x, h)| x * h)
                .sum()
        };
        windows.map(sum).collect()
    };
    if extended.is_empty() {
        return (vec![], vec![]);
    }
    (filtered(&filters.dec_lo), filtered(&filters.dec_hi))
}

/// Inverse of [`analyse`]: `2 * approx.len() + 1` samples, of which the first [`sample_count`] ones
/// are those of the signal
pub(crate) fn synthesise(approx: &[f64], detail: &[f64], filters: &WaveletFilters) -> Vec<f64> {
    let filter_len = filters.rec_lo.len();
    let mut result = vec![0.0; 2 * approx.len() + filter_len - 1];
    for (i, (a, d)) in approx.iter().zip(detail).enumerate() {
        let bands = filters.rec_lo.iter().zip(&filters.rec_hi);
        for (sum, (low, high)) in result[2 * i..].iter_mut().zip(bands) {
            *sum += a * low + d * high;
        }
    }
    // Delay of the two filters together
    result.drain(..filter_len - 2);
    result
}
