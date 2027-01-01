//! Core parallel filtering operations
//!
//! This module provides the fundamental parallel filtering operations including
//! filtfilt (zero-phase filtering), lfilter (direct filtering), and overlap-save methods.

use crate::error::{SignalError, SignalResult};
use crate::filter::application::{block_size, lfilter_blocks, zero_phase, Continuation};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::parallel_ops::parallel_map_result;
use std::fmt::Debug;

/// Parallel implementation of filtfilt (zero-phase filtering)
///
/// The result is that of [`filtfilt`](crate::filter::application::filtfilt). The samples are computed
/// in parallel blocks if the filter has no feedback; a recursive filter runs over the whole signal,
/// because each of its outputs depends on all outputs before it.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
/// * `x` - Input signal
/// * `chunk_size` - Size of chunks for parallel processing (None for auto)
///
/// # Returns
///
/// * Zero-phase filtered signal
pub fn parallel_filtfilt<T>(
    b: &[f64],
    a: &[f64],
    x: &[T],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug + Send + Sync,
{
    if a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "First denominator coefficient cannot be zero".to_string(),
        ));
    }

    let x = to_f64(x)?;
    let block = block_size(x.len(), chunk_size);
    zero_phase(b, a, &x, Continuation::Odd, Some(block))
}

fn to_f64<T: Float + NumCast + Debug>(x: &[T]) -> SignalResult<Vec<f64>> {
    x.iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect()
}

/// Parallel implementation of lfilter (direct filtering)
///
/// The result is that of [`lfilter`](crate::filter::application::lfilter). The samples are computed
/// in parallel blocks if the filter has no feedback; a recursive filter runs over the whole signal,
/// because each of its outputs depends on all outputs before it.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
/// * `x` - Input signal
/// * `chunk_size` - Size of chunks for parallel processing (None for auto)
///
/// # Returns
///
/// * Filtered signal
pub fn parallel_lfilter<T>(
    b: &[f64],
    a: &[f64],
    x: &[T],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug + Send + Sync,
{
    if a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "First denominator coefficient cannot be zero".to_string(),
        ));
    }

    let x = to_f64(x)?;
    if let Some(i) = x.iter().position(|value| !value.is_finite()) {
        return Err(SignalError::ValueError(format!(
            "Sample {i} is not finite: {}",
            x[i]
        )));
    }
    lfilter_blocks(b, a, &x, block_size(x.len(), chunk_size))
}

/// Apply a filter from the state zero, in parallel blocks if it has no feedback
///
/// The result is that of [`lfilter`](crate::filter::application::lfilter) for every `chunk_size`.
pub fn parallel_filter_overlap_save(
    b: &[f64],
    a: &[f64],
    x: &Array1<f64>,
    chunk_size: Option<usize>,
) -> SignalResult<Array1<f64>> {
    let block = block_size(x.len(), chunk_size);
    lfilter_blocks(b, a, &x.to_vec(), block).map(Array1::from)
}

/// Direct filtering implementation (for chunks)
pub fn filter_direct(b: &[f64], a: &[f64], x: &[f64]) -> SignalResult<Vec<f64>> {
    lfilter_blocks(b, a, x, x.len().max(1))
}

/// Parallel batch filtering for multiple signals
///
/// Applies the same digital filter to multiple signals in parallel.
/// Useful for processing multiple channels simultaneously.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
/// * `signals` - Array of input signals (each row is a signal)
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Array of filtered signals
pub fn parallel_batch_filter(
    b: &[f64],
    a: &[f64],
    signals: &Array2<f64>,
    chunk_size: Option<usize>,
) -> SignalResult<Array2<f64>> {
    let rows: Vec<Vec<f64>> = signals.outer_iter().map(|row| row.to_vec()).collect();
    let filtered = parallel_map_result(&rows, |row| {
        lfilter_blocks(b, a, row, block_size(row.len(), chunk_size))
    })?;
    Array2::from_shape_vec(signals.dim(), filtered.concat())
        .map_err(|e| SignalError::DimensionMismatch(e.to_string()))
}

/// Parallel multi-rate filtering with decimation
///
/// Every `decimation_factor`-th sample of [`parallel_filtfilt`], from the first one on.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `b` - Filter numerator coefficients
/// * `a` - Filter denominator coefficients
/// * `decimation_factor` - Downsampling factor
/// * `chunk_size` - Chunk size for processing
///
/// # Returns
///
/// * Filtered and decimated signal
pub fn parallel_decimate_filter(
    signal: &[f64],
    b: &[f64],
    a: &[f64],
    decimation_factor: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if decimation_factor == 0 {
        return Err(SignalError::ValueError(
            "Decimation factor must be greater than 0".to_string(),
        ));
    }

    // First apply the filter
    let filtered = parallel_filtfilt(b, a, signal, chunk_size)?;

    // Then decimate
    Ok(filtered.into_iter().step_by(decimation_factor).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_filtfilt() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
        let b = vec![0.25, 0.5, 0.25]; // Simple lowpass filter
        let a = vec![1.0];

        let result = parallel_filtfilt(&b, &a, &signal, None);
        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.len(), signal.len());
    }

    #[test]
    fn test_parallel_lfilter() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
        let b = vec![0.5, 0.5];
        let a = vec![1.0];

        let result = parallel_lfilter(&b, &a, &signal, None);
        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.len(), signal.len());
    }

    #[test]
    fn test_filter_direct() {
        let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0];
        let b = vec![0.5, 0.5];
        let a = vec![1.0];

        let result = filter_direct(&b, &a, &signal);
        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.len(), signal.len());
    }

    #[test]
    fn test_parallel_decimate_filter() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = vec![0.25, 0.5, 0.25];
        let a = vec![1.0];

        let result = parallel_decimate_filter(&signal, &b, &a, 2, None);
        assert!(result.is_ok());
        let decimated = result.expect("Operation failed");
        assert_eq!(decimated.len(), 4); // Should be half the original length
    }
}
