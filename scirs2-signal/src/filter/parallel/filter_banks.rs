//! Parallel filter bank implementations
//!
//! This module provides parallel implementations of filter banks including
//! FIR, IIR, wavelet, and polyphase filter banks for efficient multi-band processing.

use crate::blocks::{convolution_at, map_blocks};
use crate::error::{SignalError, SignalResult};
use crate::filter::application::{block_size, lfilter_blocks};
use scirs2_core::ndarray::Array1;
use scirs2_core::parallel_ops::parallel_map_result;

/// Parallel FIR filter bank processing
///
/// Applies multiple FIR filters to the same input signal in parallel.
/// Useful for multi-band processing and feature extraction.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `filter_bank` - Collection of FIR filter coefficients
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Vector of filtered outputs, one for each filter
pub fn parallel_fir_filter_bank(
    signal: &[f64],
    filter_bank: &[Vec<f64>],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<Vec<f64>>> {
    if filter_bank.is_empty() {
        return Err(SignalError::ValueError(
            "Filter bank cannot be empty".to_string(),
        ));
    }

    parallel_map_result(filter_bank, |coefficients| {
        lfilter_blocks(
            coefficients,
            &[1.0],
            signal,
            block_size(signal.len(), chunk_size),
        )
    })
}

/// Parallel IIR filter bank processing
///
/// Applies multiple IIR filters to the same input signal in parallel.
/// Useful for multiband equalization and analysis.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `numerators` - Collection of numerator coefficient arrays
/// * `denominators` - Collection of denominator coefficient arrays
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Vector of filtered outputs, one for each filter
pub fn parallel_iir_filter_bank(
    signal: &[f64],
    numerators: &[Vec<f64>],
    denominators: &[Vec<f64>],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<Vec<f64>>> {
    if numerators.len() != denominators.len() {
        return Err(SignalError::ValueError(
            "Number of numerators must match number of denominators".to_string(),
        ));
    }

    if numerators.is_empty() {
        return Err(SignalError::ValueError(
            "Filter bank cannot be empty".to_string(),
        ));
    }

    let filters: Vec<(&Vec<f64>, &Vec<f64>)> = numerators.iter().zip(denominators).collect();
    parallel_map_result(&filters, |(b, a)| {
        lfilter_blocks(b, a, signal, block_size(signal.len(), chunk_size))
    })
}

/// Parallel wavelet filter bank
///
/// Applies a wavelet decomposition using parallel processing.
/// Implements a filter bank approach to wavelet transforms.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `wavelet_filters` - Lowpass and highpass filter coefficients
/// * `levels` - Number of decomposition levels
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Wavelet coefficients organized by level and type (approximation/detail)
pub fn parallel_wavelet_filter_bank(
    signal: &[f64],
    wavelet_filters: &(Vec<f64>, Vec<f64>), // (lowpass, highpass)
    levels: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<(Vec<f64>, Vec<f64>)>> {
    if levels == 0 {
        return Err(SignalError::ValueError(
            "Number of levels must be greater than 0".to_string(),
        ));
    }

    let (lowpass, highpass) = wavelet_filters;
    let mut results = Vec::with_capacity(levels);
    let mut current_signal = signal.to_vec();

    for _level in 0..levels {
        let block = block_size(current_signal.len(), chunk_size);
        let mut bands = parallel_map_result(&[lowpass, highpass], |filter| {
            lfilter_blocks(filter, &[1.0], &current_signal, block)
                .map(|band| band.into_iter().step_by(2).collect::<Vec<f64>>())
        })?;
        let detail_downsampled = bands.pop().unwrap_or_default();
        let approx_downsampled = bands.pop().unwrap_or_default();

        results.push((approx_downsampled.clone(), detail_downsampled));

        // Continue with approximation coefficients for next level
        current_signal = approx_downsampled;

        // Stop if signal becomes too short
        if current_signal.len() < lowpass.len() * 2 {
            break;
        }
    }

    Ok(results)
}

/// Parallel polyphase filter implementation
///
/// Efficient implementation of polyphase filtering for multirate processing.
/// Useful for efficient decimation and interpolation.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `polyphase_filters` - The coefficients of the filter, phase by phase: phase `p` of `P` holds the
///   coefficients `p`, `p + P`, `p + 2 P`, ...
/// * `decimation_factor` - Decimation factor
/// * `chunk_size` - Chunk size for parallel processing
///
/// # Returns
///
/// * Every `decimation_factor`-th output of the filter, from the first one on
pub fn parallel_polyphase_filter(
    signal: &[f64],
    polyphase_filters: &[Vec<f64>],
    decimation_factor: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if polyphase_filters.is_empty() || decimation_factor == 0 {
        return Err(SignalError::ValueError(
            "Invalid polyphase filter parameters".to_string(),
        ));
    }

    let n_phases = polyphase_filters.len();
    let filter_length = polyphase_filters[0].len();

    // Verify all polyphase filters have same length
    for filter in polyphase_filters {
        if filter.len() != filter_length {
            return Err(SignalError::ValueError(
                "All polyphase filters must have same length".to_string(),
            ));
        }
    }

    // Phase p holds the coefficients p, p + P, p + 2 P, ... of the filter
    let coefficients: Vec<f64> = (0..filter_length)
        .flat_map(|tap| polyphase_filters.iter().map(move |phase| phase[tap]))
        .collect();
    map_blocks(
        signal.len().div_ceil(decimation_factor),
        chunk_size,
        |part| {
            Ok(part
                .map(|i| convolution_at(signal, &coefficients, i * decimation_factor))
                .collect())
        },
    )
}

/// Parallel Savitzky-Golay filtering for smoothing large datasets
///
/// # Arguments
///
/// * `data` - Input data array
/// * `window_length` - Length of the filter window (must be odd)
/// * `polyorder` - Order of the polynomial used to fit the samples
/// * `deriv` - Order of the derivative to compute (0 = smoothing)
/// * `delta` - Spacing of samples (used for derivatives)
///
/// # Returns
///
/// * Filtered data
pub fn parallel_savgol_filter(
    data: &Array1<f64>,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
) -> SignalResult<Array1<f64>> {
    // Convert Array1<f64> to a slice for savgol_filter.
    // Use to_vec() to handle non-contiguous arrays safely.
    let data_vec = data.to_vec();
    let result = crate::savgol::savgol_filter(
        &data_vec,
        window_length,
        polyorder,
        Some(deriv),
        Some(delta),
        None,
        None,
    )?;
    Ok(Array1::from_vec(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_parallel_fir_filter_bank() {
        let signal: Vec<f64> = (0..1000)
            .map(|i| (2.0 * PI * i as f64 / 100.0).sin())
            .collect();

        // Create simple filter bank
        let filter_bank = vec![
            vec![0.5, 0.5],  // Simple averaging filter
            vec![1.0, -1.0], // Simple differencing filter
        ];

        let results =
            parallel_fir_filter_bank(&signal, &filter_bank, None).expect("Operation failed");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].len(), signal.len());
        assert_eq!(results[1].len(), signal.len());
    }

    #[test]
    fn test_parallel_iir_filter_bank() {
        let signal: Vec<f64> = (0..100)
            .map(|i| (2.0 * PI * i as f64 / 10.0).sin())
            .collect();

        let numerators = vec![vec![0.5, 0.5], vec![1.0, -1.0]];
        let denominators = vec![vec![1.0], vec![1.0]];

        let results = parallel_iir_filter_bank(&signal, &numerators, &denominators, None)
            .expect("Operation failed");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].len(), signal.len());
        assert_eq!(results[1].len(), signal.len());
    }

    #[test]
    fn test_parallel_wavelet_filter_bank() {
        let signal: Vec<f64> = (0..512)
            .map(|i| (2.0 * PI * i as f64 / 32.0).sin())
            .collect();

        // Simple Haar wavelet filters
        let lowpass = vec![
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ];
        let highpass = vec![
            std::f64::consts::FRAC_1_SQRT_2,
            -std::f64::consts::FRAC_1_SQRT_2,
        ];
        let wavelet_filters = (lowpass, highpass);

        let results = parallel_wavelet_filter_bank(&signal, &wavelet_filters, 3, None)
            .expect("Operation failed");
        assert_eq!(results.len(), 3); // 3 levels of decomposition

        // Check that each level has approximation and detail coefficients
        for (approx, detail) in &results {
            assert!(!approx.is_empty());
            assert!(!detail.is_empty());
        }
    }

    #[test]
    fn test_parallel_polyphase_filter() {
        let signal: Vec<f64> = (0..200)
            .map(|i| (2.0 * PI * i as f64 / 20.0).sin())
            .collect();

        // Create simple polyphase filters
        let polyphase_filters = vec![vec![0.5, 0.3], vec![0.3, 0.5]];

        let result = parallel_polyphase_filter(&signal, &polyphase_filters, 2, None)
            .expect("Operation failed");
        assert_eq!(result.len(), signal.len() / 2);
    }

    #[test]
    fn test_parallel_savgol_filter_smoothing() {
        // Use window=5, polyorder=2 which has a hardcoded fast path in savgol_coeffs
        let signal: Array1<f64> = Array1::from_vec(
            (0..50)
                .map(|i| (2.0 * PI * i as f64 / 20.0).sin())
                .collect(),
        );
        let result = parallel_savgol_filter(&signal, 5, 2, 0, 1.0).expect("savgol smoothing");
        // Output length must equal input length
        assert_eq!(result.len(), signal.len());
        // Smoothed values should stay bounded within the original signal range
        for &v in result.iter() {
            assert!(v.abs() <= 1.5, "smoothed value {} out of expected range", v);
        }
    }

    #[test]
    fn test_parallel_savgol_filter_derivative() {
        // First derivative of a linearly increasing signal should be approximately constant
        let signal: Array1<f64> = Array1::from_vec((0..50).map(|i| i as f64).collect());
        let result = parallel_savgol_filter(&signal, 5, 2, 1, 1.0).expect("savgol derivative");
        assert_eq!(result.len(), signal.len());
        // First derivative of a linear ramp is 1.0
        // Check the interior points (edges may differ due to boundary handling)
        for i in 2..(result.len() - 2) {
            let diff = (result[i] - 1.0).abs();
            assert!(
                diff < 1e-6,
                "derivative[{}] = {} expected ~1.0",
                i,
                result[i]
            );
        }
    }
}
