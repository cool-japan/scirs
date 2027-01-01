//! Parallel FFT-based filtering operations
//!
//! This module provides parallel implementations of FFT-based filtering
//! for efficient frequency-domain processing of signals.

use crate::blocks::map_blocks;
use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::Complex64;
use scirs2_core::parallel_ops::parallel_map_result;

/// Transform of a kernel filled up with zeros to the size of a block
fn kernel_spectrum(kernel: &[f64], fft_size: usize) -> SignalResult<Vec<Complex64>> {
    if kernel.is_empty() || fft_size < kernel.len() {
        return Err(SignalError::ValueError(format!(
            "FFT size {fft_size} does not fit a kernel of length {}",
            kernel.len()
        )));
    }
    let mut padded = kernel.to_vec();
    padded.resize(fft_size, 0.0);
    scirs2_fft::fft(&padded, Some(fft_size))
        .map_err(|e| SignalError::ComputationError(format!("FFT failed: {}", e)))
}

/// Circular convolution of a block with the kernel of the given spectrum
fn filter_block(block: &[f64], spectrum: &[Complex64]) -> SignalResult<Vec<f64>> {
    let size = Some(spectrum.len());
    let mut product = scirs2_fft::fft(block, size)
        .map_err(|e| SignalError::ComputationError(format!("FFT failed: {}", e)))?;
    for (value, factor) in product.iter_mut().zip(spectrum) {
        *value *= factor;
    }
    let filtered = scirs2_fft::ifft(&product, size)
        .map_err(|e| SignalError::ComputationError(format!("IFFT failed: {}", e)))?;
    Ok(filtered.iter().map(|c| c.re).collect())
}

/// Parallel frequency-domain filtering using FFT convolution
///
/// Efficient for long filters using overlap-add method with parallel FFTs.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `impulse_response` - Filter impulse response
/// * `chunk_size` - FFT chunk size (should be power of 2)
///
/// # Returns
///
/// * Filtered signal
pub fn parallel_fft_filter(
    signal: &[f64],
    impulse_response: &[f64],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    let fft_size =
        chunk_size.unwrap_or_else(|| (2 * impulse_response.len()).next_power_of_two().max(4096));
    let mut output = parallel_overlap_add_convolution(signal, impulse_response, fft_size)?;
    // The causal filter gives one output for each input
    output.truncate(signal.len());
    Ok(output)
}

/// Parallel FFT-based filter design
///
/// Design a filter by the window method: the filter has the given frequency response, delayed by
/// `(filter_length - 1) / 2` samples and smoothed by the window.
///
/// # Arguments
///
/// * `frequency_response` - Desired frequency response at the frequencies of a DFT, `H[N - k]` being
///   the complex conjugate of `H[k]`; real values give a filter with linear phase
/// * `filter_length` - Length of resulting FIR filter
/// * `window_type` - Window function to apply ("rectangular", "hamming", "hanning", "blackman")
///
/// # Returns
///
/// * FIR filter coefficients
pub fn parallel_fft_filter_design(
    frequency_response: &[Complex64],
    filter_length: usize,
    window_type: &str,
) -> SignalResult<Vec<f64>> {
    if frequency_response.is_empty() || filter_length == 0 {
        return Err(SignalError::ValueError(
            "Frequency response and filter length must be non-zero".to_string(),
        ));
    }

    let fft_size = frequency_response.len();
    if filter_length > fft_size {
        return Err(SignalError::ValueError(
            "The filter cannot be longer than the frequency response".to_string(),
        ));
    }

    // The samples around the time 0 are the largest ones; the delay moves them into the middle
    let delay = (filter_length - 1) as f64 / 2.0;
    let delayed: Vec<Complex64> = frequency_response
        .iter()
        .enumerate()
        .map(|(k, value)| {
            let k = if 2 * k > fft_size {
                k as f64 - fft_size as f64
            } else {
                k as f64
            };
            let angle = -2.0 * std::f64::consts::PI * k * delay / fft_size as f64;
            value * Complex64::from_polar(1.0, angle)
        })
        .collect();
    let freq_data = scirs2_fft::ifft(&delayed, Some(fft_size))
        .map_err(|e| SignalError::ComputationError(format!("IFFT failed: {}", e)))?;
    let mut impulse_response: Vec<f64> =
        freq_data.iter().take(filter_length).map(|c| c.re).collect();

    // Apply window function
    apply_window(&mut impulse_response, window_type)?;

    Ok(impulse_response)
}

/// Parallel overlap-add FFT convolution
///
/// Performs convolution using overlap-add method with parallel FFT processing.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `kernel` - Convolution kernel
/// * `fft_size` - Size of FFT blocks
///
/// # Returns
///
/// * Convolution result
pub fn parallel_overlap_add_convolution(
    signal: &[f64],
    kernel: &[f64],
    fft_size: usize,
) -> SignalResult<Vec<f64>> {
    let spectrum = kernel_spectrum(kernel, fft_size)?;
    if signal.is_empty() {
        return Ok(Vec::new());
    }
    let useful_size = fft_size - kernel.len() + 1;

    let blocks: Vec<&[f64]> = signal.chunks(useful_size).collect();
    let filtered = parallel_map_result(&blocks, |block| {
        let mut data = block.to_vec();
        data.resize(fft_size, 0.0);
        filter_block(&data, &spectrum)
    })?;

    let mut output = vec![0.0; signal.len() + kernel.len() - 1];
    for (i, block) in filtered.iter().enumerate() {
        for (sum, value) in output[i * useful_size..].iter_mut().zip(block) {
            *sum += value;
        }
    }
    Ok(output)
}

/// Parallel overlap-save FFT convolution
///
/// Performs convolution using overlap-save method with parallel FFT processing.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `kernel` - Convolution kernel
/// * `fft_size` - Size of FFT blocks
///
/// # Returns
///
/// * The first `signal.len()` samples of the full convolution, that is, the output of the FIR filter
///   with the coefficients `kernel`
pub fn parallel_overlap_save_convolution(
    signal: &[f64],
    kernel: &[f64],
    fft_size: usize,
) -> SignalResult<Vec<f64>> {
    let spectrum = kernel_spectrum(kernel, fft_size)?;
    let overlap = kernel.len() - 1;
    // The first `overlap` samples of a circular convolution are wrapped around, therefore a block
    // begins `overlap` samples before the first sample that it is computed for
    map_blocks(signal.len(), Some(fft_size - overlap), |part| {
        let data: Vec<f64> = (0..fft_size)
            .map(|i| (part.start + i).checked_sub(overlap))
            .map(|i| i.and_then(|i| signal.get(i)).copied().unwrap_or(0.0))
            .collect();
        let filtered = filter_block(&data, &spectrum)?;
        Ok(filtered[overlap..overlap + part.len()].to_vec())
    })
}

/// Apply window function to filter coefficients
fn apply_window(coefficients: &mut [f64], window_type: &str) -> SignalResult<()> {
    let n = coefficients.len();
    if n < 2 {
        return Ok(());
    }
    let last = (n - 1) as f64;

    match window_type {
        "rectangular" => {
            // No modification needed
        }
        "hamming" => {
            for (i, coeff) in coefficients.iter_mut().enumerate() {
                let window_val = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / last).cos();
                *coeff *= window_val;
            }
        }
        "hanning" => {
            for (i, coeff) in coefficients.iter_mut().enumerate() {
                let window_val = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / last).cos());
                *coeff *= window_val;
            }
        }
        "blackman" => {
            for (i, coeff) in coefficients.iter_mut().enumerate() {
                let t = 2.0 * std::f64::consts::PI * i as f64 / last;
                let window_val = 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos();
                *coeff *= window_val;
            }
        }
        _ => {
            return Err(SignalError::ValueError(format!(
                "Unknown window type: {}",
                window_type
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_parallel_fft_filter() {
        let signal: Vec<f64> = (0..512)
            .map(|i| (2.0 * PI * i as f64 / 32.0).sin())
            .collect();

        let impulse_response = vec![0.25, 0.5, 0.25]; // Simple lowpass filter

        let result = parallel_fft_filter(&signal, &impulse_response, Some(256));
        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.len(), signal.len());
    }

    #[test]
    fn test_parallel_fft_filter_design() {
        let fft_size = 64;

        // Create a simple lowpass frequency response
        let mut frequency_response = vec![Complex64::new(0.0, 0.0); fft_size];
        // Set lowpass response (keep low frequencies, zero high frequencies)
        for i in 0..fft_size / 8 {
            frequency_response[i] = Complex64::new(1.0, 0.0);
            frequency_response[fft_size - i - 1] = Complex64::new(1.0, 0.0);
        }

        let result = parallel_fft_filter_design(&frequency_response, 16, "hamming");
        assert!(result.is_ok());
        let coefficients = result.expect("Operation failed");
        assert_eq!(coefficients.len(), 16);
    }

    #[test]
    fn test_parallel_overlap_add_convolution() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
        let kernel = vec![0.25, 0.5, 0.25];

        let result = parallel_overlap_add_convolution(&signal, &kernel, 8);
        assert!(result.is_ok());
        let convolved = result.expect("Operation failed");
        assert_eq!(convolved.len(), signal.len() + kernel.len() - 1);
    }

    #[test]
    fn test_parallel_overlap_save_convolution() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let kernel = vec![0.5, 0.5];

        let result = parallel_overlap_save_convolution(&signal, &kernel, 4);
        assert!(result.is_ok());
        let convolved = result.expect("Operation failed");
        assert_eq!(convolved.len(), signal.len());
    }

    #[test]
    fn test_apply_window() {
        let mut coefficients = vec![1.0; 8];

        // Test Hamming window
        let result = apply_window(&mut coefficients, "hamming");
        assert!(result.is_ok());

        // Check that window was applied (values should not all be 1.0)
        let all_ones = coefficients.iter().all(|&x| (x - 1.0).abs() < 1e-10);
        assert!(!all_ones);

        // Test invalid window
        let mut coefficients = vec![1.0; 4];
        let result = apply_window(&mut coefficients, "invalid");
        assert!(result.is_err());
    }

    #[test]
    fn test_fft_filter_error_conditions() {
        let signal = vec![1.0, 2.0, 3.0];
        let impulse_response = vec![0.5, 0.5, 0.5, 0.5]; // Longer than FFT size

        // FFT size too small
        let result = parallel_fft_filter(&signal, &impulse_response, Some(2));
        assert!(result.is_err());
    }
}
