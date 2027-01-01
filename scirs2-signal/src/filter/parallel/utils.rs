//! Utility functions for parallel filtering operations
//!
//! This module provides helper functions and utilities used across
//! the parallel filtering modules.

use crate::convolve::correlate;
use crate::error::{SignalError, SignalResult};
use scirs2_core::random::{Rng, RngExt};

/// Generate a test signal for filter testing
///
/// Creates a composite test signal with multiple frequency components
/// and optional noise for testing filter implementations.
///
/// # Arguments
///
/// * `length` - Length of the signal to generate
/// * `frequencies` - Frequencies to include in the signal
/// * `amplitudes` - Corresponding amplitudes for each frequency
/// * `noise_level` - Standard deviation of additive white noise
/// * `sample_rate` - Sample rate for the signal
///
/// # Returns
///
/// * Generated test signal
pub fn generate_test_signal(
    length: usize,
    frequencies: &[f64],
    amplitudes: &[f64],
    noise_level: f64,
    sample_rate: f64,
) -> SignalResult<Vec<f64>> {
    if frequencies.len() != amplitudes.len() {
        return Err(SignalError::ValueError(
            "Frequencies and amplitudes must have the same length".to_string(),
        ));
    }

    if length == 0 {
        return Ok(Vec::new());
    }

    let mut signal = vec![0.0; length];
    let dt = 1.0 / sample_rate;

    // Add frequency components
    for (i, &freq) in frequencies.iter().enumerate() {
        let amplitude = amplitudes[i];
        for (n, sample) in signal.iter_mut().enumerate() {
            let t = n as f64 * dt;
            *sample += amplitude * (2.0 * std::f64::consts::PI * freq * t).sin();
        }
    }

    // Add noise if requested
    if noise_level > 0.0 {
        let mut rng = scirs2_core::random::rng();
        for sample in signal.iter_mut() {
            // Box-Muller; 1 - u lies in (0, 1]
            let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * rng.random::<f64>();
            *sample += noise_level * radius * angle.cos();
        }
    }

    Ok(signal)
}

/// Compute signal-to-noise ratio (SNR)
///
/// Calculates the SNR between a clean signal and a noisy signal.
///
/// # Arguments
///
/// * `clean_signal` - Original clean signal
/// * `noisy_signal` - Signal with noise added
///
/// # Returns
///
/// * SNR in decibels
pub fn compute_snr_db(clean_signal: &[f64], noisy_signal: &[f64]) -> SignalResult<f64> {
    if clean_signal.len() != noisy_signal.len() {
        return Err(SignalError::ValueError(
            "Signals must have the same length".to_string(),
        ));
    }

    if clean_signal.is_empty() {
        return Err(SignalError::ValueError(
            "Signals cannot be empty".to_string(),
        ));
    }

    // Calculate signal power
    let signal_power: f64 = clean_signal.iter().map(|&x| x * x).sum();

    // Calculate noise power
    let noise_power: f64 = clean_signal
        .iter()
        .zip(noisy_signal.iter())
        .map(|(&clean, &noisy)| (clean - noisy).powi(2))
        .sum();

    if noise_power <= 0.0 {
        return Ok(f64::INFINITY); // Perfect signal (no noise)
    }

    let snr_linear = signal_power / noise_power;
    let snr_db = 10.0 * snr_linear.log10();

    Ok(snr_db)
}

/// Compute mean squared error (MSE) between two signals
///
/// # Arguments
///
/// * `reference` - Reference signal
/// * `test` - Test signal to compare
///
/// # Returns
///
/// * Mean squared error
pub fn compute_mse(reference: &[f64], test: &[f64]) -> SignalResult<f64> {
    if reference.len() != test.len() {
        return Err(SignalError::ValueError(
            "Signals must have the same length".to_string(),
        ));
    }

    if reference.is_empty() {
        return Ok(0.0);
    }

    let mse: f64 = reference
        .iter()
        .zip(test.iter())
        .map(|(&r, &t)| (r - t).powi(2))
        .sum::<f64>()
        / reference.len() as f64;

    Ok(mse)
}

/// Normalize signal to unit energy
///
/// # Arguments
///
/// * `signal` - Input signal to normalize
///
/// # Returns
///
/// * Normalized signal
pub fn normalize_signal_energy(signal: &[f64]) -> SignalResult<Vec<f64>> {
    if signal.is_empty() {
        return Ok(Vec::new());
    }

    let energy: f64 = signal.iter().map(|&x| x * x).sum();

    if energy <= 0.0 {
        return Err(SignalError::ValueError(
            "Signal has zero or negative energy".to_string(),
        ));
    }

    let norm_factor = energy.sqrt();
    let normalized: Vec<f64> = signal.iter().map(|&x| x / norm_factor).collect();

    Ok(normalized)
}

/// Normalize signal to unit amplitude (peak normalization)
///
/// # Arguments
///
/// * `signal` - Input signal to normalize
///
/// # Returns
///
/// * Normalized signal
pub fn normalize_signal_amplitude(signal: &[f64]) -> SignalResult<Vec<f64>> {
    if signal.is_empty() {
        return Ok(Vec::new());
    }

    let max_abs = signal.iter().map(|&x| x.abs()).fold(0.0f64, f64::max);

    if max_abs <= 0.0 {
        return Err(SignalError::ValueError(
            "Signal has zero amplitude".to_string(),
        ));
    }

    let normalized: Vec<f64> = signal.iter().map(|&x| x / max_abs).collect();

    Ok(normalized)
}

/// Zero-pad signal to specified length
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `target_length` - Target length after padding
/// * `mode` - Padding mode ("center", "end")
///
/// # Returns
///
/// * Zero-padded signal
pub fn zero_pad_signal(signal: &[f64], target_length: usize, mode: &str) -> SignalResult<Vec<f64>> {
    if target_length < signal.len() {
        return Err(SignalError::ValueError(
            "Target length must be at least as long as input signal".to_string(),
        ));
    }

    if target_length == signal.len() {
        return Ok(signal.to_vec());
    }

    let pad_total = target_length - signal.len();

    match mode {
        "center" => {
            let pad_left = pad_total / 2;
            let pad_right = pad_total - pad_left;

            let mut padded = Vec::with_capacity(target_length);
            padded.extend(vec![0.0; pad_left]);
            padded.extend_from_slice(signal);
            padded.extend(vec![0.0; pad_right]);

            Ok(padded)
        }
        "end" => {
            let mut padded = Vec::with_capacity(target_length);
            padded.extend_from_slice(signal);
            padded.extend(vec![0.0; pad_total]);

            Ok(padded)
        }
        _ => Err(SignalError::ValueError(format!(
            "Unknown padding mode: {}. Use 'center' or 'end'",
            mode
        ))),
    }
}

/// Compute cross-correlation between two signals
///
/// # Arguments
///
/// * `x` - First signal
/// * `y` - Second signal
/// * `mode` - Correlation mode ("full", "valid", "same")
///
/// # Returns
///
/// * Cross-correlation result, that of [`correlate`]: `sum_j x[k - (y.len() - 1) + j] y[j]` for the
///   sample `k` of the mode "full"
pub fn cross_correlation(x: &[f64], y: &[f64], mode: &str) -> SignalResult<Vec<f64>> {
    if x.is_empty() || y.is_empty() {
        return Err(SignalError::ValueError(
            "Input signals cannot be empty".to_string(),
        ));
    }

    correlate(x, y, mode)
}

/// Find local maxima in a signal
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `min_distance` - Minimum distance between peaks; of two that are closer, the higher one is kept
/// * `threshold` - Minimum height threshold
///
/// # Returns
///
/// * Indices of detected peaks
pub fn find_peaks(signal: &[f64], min_distance: usize, threshold: f64) -> Vec<usize> {
    let mut candidates: Vec<usize> = (1..signal.len().saturating_sub(1))
        .filter(|&i| {
            signal[i] > signal[i - 1] && signal[i] > signal[i + 1] && signal[i] > threshold
        })
        .collect();

    // From the highest peak down; a peak that is too close to a higher one is dropped
    candidates.sort_by(|&i, &j| signal[j].total_cmp(&signal[i]));
    let mut peaks: Vec<usize> = Vec::new();
    for i in candidates {
        if peaks.iter().all(|peak| peak.abs_diff(i) >= min_distance) {
            peaks.push(i);
        }
    }
    peaks.sort_unstable();
    peaks
}

/// Compute power spectral density using Welch's method
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of analysis windows
/// * `overlap_factor` - Overlap factor (0.0 to 1.0)
///
/// # Returns
///
/// * Power spectral density estimate (one-sided, sampling rate 1, Hann window, no detrending)
pub fn welch_psd_estimate(
    signal: &[f64],
    window_size: usize,
    overlap_factor: f64,
) -> SignalResult<Vec<f64>> {
    if signal.is_empty() || window_size == 0 {
        return Err(SignalError::ValueError(
            "Signal and window size must be non-zero".to_string(),
        ));
    }

    if !(0.0..1.0).contains(&overlap_factor) {
        return Err(SignalError::ValueError(
            "Overlap factor must be between 0.0 and 1.0".to_string(),
        ));
    }

    if signal.len() < window_size {
        return Err(SignalError::ValueError(
            "Signal too short for analysis".to_string(),
        ));
    }

    let overlap = (overlap_factor * window_size as f64) as usize;
    crate::spectral::welch(
        signal,
        Some(1.0),
        Some("hann"),
        Some(window_size),
        Some(overlap),
        None,
        Some("none"),
        Some("density"),
    )
    .map(|(_, density)| density)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_generate_test_signal() {
        let frequencies = vec![10.0, 20.0];
        let amplitudes = vec![1.0, 0.5];

        let signal = generate_test_signal(100, &frequencies, &amplitudes, 0.0, 1000.0)
            .expect("Operation failed");
        assert_eq!(signal.len(), 100);
    }

    #[test]
    fn test_compute_snr_db() {
        let clean = vec![1.0, 2.0, 3.0, 2.0, 1.0];
        let noisy = vec![1.1, 2.1, 3.1, 2.1, 1.1]; // Small amount of noise

        let snr = compute_snr_db(&clean, &noisy).expect("Operation failed");
        assert!(snr > 0.0); // Should have positive SNR
    }

    #[test]
    fn test_compute_mse() {
        let signal1 = vec![1.0, 2.0, 3.0];
        let signal2 = vec![1.0, 2.0, 3.0];

        let mse = compute_mse(&signal1, &signal2).expect("Operation failed");
        assert!((mse - 0.0).abs() < 1e-10); // Should be zero for identical signals

        let signal3 = vec![1.0, 2.0, 4.0];
        let mse = compute_mse(&signal1, &signal3).expect("Operation failed");
        assert!(mse > 0.0); // Should be positive for different signals
    }

    #[test]
    fn test_normalize_signal_energy() {
        let signal = vec![3.0, 4.0]; // Energy = 9 + 16 = 25, norm = 5
        let normalized = normalize_signal_energy(&signal).expect("Operation failed");

        let energy: f64 = normalized.iter().map(|&x| x * x).sum();
        assert!((energy - 1.0).abs() < 1e-10); // Should have unit energy
    }

    #[test]
    fn test_normalize_signal_amplitude() {
        let signal = vec![-2.0, 1.0, 4.0, -3.0]; // Max abs = 4
        let normalized = normalize_signal_amplitude(&signal).expect("Operation failed");

        let max_abs = normalized.iter().map(|&x| x.abs()).fold(0.0f64, f64::max);
        assert!((max_abs - 1.0).abs() < 1e-10); // Should have unit amplitude
    }

    #[test]
    fn test_zero_pad_signal() {
        let signal = vec![1.0, 2.0, 3.0];

        // Test center padding
        let padded = zero_pad_signal(&signal, 7, "center").expect("Operation failed");
        assert_eq!(padded.len(), 7);
        assert_eq!(padded[2], 1.0); // Original signal should be centered

        // Test end padding
        let padded = zero_pad_signal(&signal, 6, "end").expect("Operation failed");
        assert_eq!(padded.len(), 6);
        assert_eq!(padded[0], 1.0); // Original signal should be at start
    }

    #[test]
    fn test_cross_correlation() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![0.5, 1.0];

        let corr = cross_correlation(&x, &y, "full").expect("Operation failed");
        assert_eq!(corr.len(), x.len() + y.len() - 1);

        let corr = cross_correlation(&x, &y, "valid").expect("Operation failed");
        assert_eq!(corr.len(), x.len() - y.len() + 1);

        let corr = cross_correlation(&x, &y, "same").expect("Operation failed");
        assert_eq!(corr.len(), x.len());
    }

    #[test]
    fn test_find_peaks() {
        let signal = vec![0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 0.0];
        let peaks = find_peaks(&signal, 2, 0.5);

        assert!(peaks.contains(&3)); // Peak at index 3 (value 3.0)
        assert!(peaks.contains(&5)); // Peak at index 5 (value 2.0)
    }

    #[test]
    fn test_welch_psd_estimate() {
        // Generate a simple sinusoid
        let signal: Vec<f64> = (0..256)
            .map(|i| (2.0 * PI * 10.0 * i as f64 / 256.0).sin())
            .collect();

        let psd = welch_psd_estimate(&signal, 64, 0.5).expect("Operation failed");
        assert!(!psd.is_empty());
        assert_eq!(psd.len(), 33); // 64/2 + 1
    }

    #[test]
    fn test_error_conditions() {
        // Test mismatched signal lengths
        let signal1 = vec![1.0, 2.0, 3.0];
        let signal2 = vec![1.0, 2.0];
        let result = compute_snr_db(&signal1, &signal2);
        assert!(result.is_err());

        // Test invalid padding mode
        let result = zero_pad_signal(&signal1, 5, "invalid");
        assert!(result.is_err());

        // Test invalid correlation mode
        let result = cross_correlation(&signal1, &signal2, "invalid");
        assert!(result.is_err());
    }
}
