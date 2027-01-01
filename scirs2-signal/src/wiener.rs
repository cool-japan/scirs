use scirs2_core::ndarray::s;
// Wiener filtering module
//
// This module implements Wiener filtering techniques for signal denoising and restoration.
// Wiener filters are optimal linear filters for signal restoration in the presence of
// additive noise, based on a statistical approach.
//
// The implementation includes:
// - Time-domain Wiener filtering for 1D signals
// - Frequency-domain Wiener filtering for noise reduction
// - Adaptive Wiener filtering with local variance estimation
// - Iterative Wiener filtering for improved restoration
//
// # Example
// ```
// use scirs2_core::ndarray::Array1;
// use scirs2_signal::wiener::wiener_filter;
// use scirs2_signal::waveforms;
// use scirs2_core::random::{Rng, RngExt};
//
// // Create a test signal
// let fs = 1000.0;
// let t: Vec<f64> = (0..1000).map(|i| i as f64 / fs).collect();
// let clean_signal_vec = waveforms::chirp(
//     &t, 10.0, 1.0, 100.0, "linear", 0.0
// ).expect("operation should succeed");
//
// // Convert to ndarray
// let clean_signal = Array1::from_vec(clean_signal_vec);
//
// // Add noise
// let mut rng = scirs2_core::random::rng();
// let mut noisy_signal = clean_signal.clone();
// for i in 0..noisy_signal.len() {
//     noisy_signal[i] += 0.5 * rng.random_range(-1.0..1.0);
// }
//
// // Apply Wiener filter
// let denoised_signal = wiener_filter(&noisy_signal, None, None).expect("operation should succeed");
// ```

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::ArrayStatCompat;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_core::random::{Rng, RngExt};
use scirs2_fft;
use statrs::statistics::Statistics;
use std::cmp;

#[allow(unused_imports)]
/// Configuration for Wiener filtering
#[derive(Debug, Clone)]
pub struct WienerConfig {
    /// Filter window size for local variance estimation
    pub window_size: usize,

    /// Noise power estimate (None = auto-estimate from signal)
    pub noise_power: Option<f64>,

    /// Whether to use frequency-domain filtering
    pub frequency_domain: bool,

    /// Maximum number of iterations for iterative filtering
    pub max_iterations: usize,

    /// Prior ratio of signal power to noise power (SNR): the larger, the weaker the filter; 1 if None
    pub prior_snr: Option<f64>,

    /// Regularization parameter to prevent division by zero, relative to the largest power
    pub regularization: f64,

    /// Whether to apply boundary reflection
    pub boundary: bool,
}

impl Default for WienerConfig {
    fn default() -> Self {
        Self {
            window_size: 15,
            noise_power: None,
            frequency_domain: true,
            max_iterations: 1,
            prior_snr: None,
            regularization: 1e-10,
            boundary: true,
        }
    }
}

/// Applies a Wiener filter to a noisy signal for noise reduction.
///
/// The Wiener filter is an optimal linear filter for reducing additive noise,
/// assuming stationary signal and noise processes. It works by estimating
/// the signal and noise power spectral densities.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `noise_power` - Estimated noise power (variance); if None, it's estimated from the signal
/// * `window_size` - Has no effect on this filter, which works on the spectrum of the whole signal;
///   [`wiener_filter_time`] uses it (`WienerConfig::window_size`), like SciPy's `wiener`
///
/// # Returns
/// * The denoised signal
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::wiener::wiener_filter;
///
/// let noisy_signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0]);
/// let result = wiener_filter(&noisy_signal, Some(0.1), None);
/// assert!(result.is_ok());
/// ```
#[allow(dead_code)]
pub fn wiener_filter(
    signal: &Array1<f64>,
    noise_power: Option<f64>,
    window_size: Option<usize>,
) -> SignalResult<Array1<f64>> {
    let mut config = WienerConfig::default();

    if let Some(np) = noise_power {
        config.noise_power = Some(np);
    }

    if let Some(ws) = window_size {
        config.window_size = ws;
    }

    // Use frequency-domain Wiener filter for efficiency
    wiener_filter_freq(signal, &config)
}

/// Applies a frequency-domain Wiener filter to a noisy signal.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `config` - Wiener filter configuration
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn wiener_filter_freq(
    signal: &Array1<f64>,
    config: &WienerConfig,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();

    // Estimate noise power if not provided
    let noise_power = match config.noise_power {
        Some(np) => np,
        None => estimate_noise_power(signal)?,
    };

    // Apply FFT to signal
    let signal_vec = signal.to_vec();
    let fft_result = match scirs2_fft::fft(&signal_vec, Some(signal_vec.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute FFT for Wiener filter: {}",
                e
            )))
        }
    };

    // H(f) = |S(f)|^2 / (|S(f)|^2 + |N(f)|^2), where the power of the signal is what the observed
    // power exceeds that of the noise. White noise has n times its variance in each bin.
    let noise = n as f64 * noise_power;
    let signal_to_noise = config.prior_snr.unwrap_or(1.0);
    let highest = fft_result.iter().fold(0.0_f64, |m, c| m.max(c.norm_sqr()));
    let filtered_fft: Vec<_> = fft_result
        .iter()
        .map(|bin| {
            let power = (bin.norm_sqr() - noise).max(0.0);
            let total = power + noise / signal_to_noise + config.regularization * highest;
            bin * if total > 0.0 { power / total } else { 0.0 }
        })
        .collect();

    // Inverse FFT to get filtered signal
    let ifft_result = match scirs2_fft::ifft(&filtered_fft, Some(filtered_fft.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute inverse FFT for Wiener filter: {}",
                e
            )))
        }
    };

    // Extract real part of result
    let denoised = Array1::from_iter(ifft_result.iter().take(n).map(|c| c.re));

    Ok(denoised)
}

/// Applies a time-domain Wiener filter to a noisy signal.
///
/// This implementation uses a sliding window approach to estimate local signal
/// and noise statistics, adapting the filter to non-stationary signals.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `config` - Wiener filter configuration
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn wiener_filter_time(
    signal: &Array1<f64>,
    config: &WienerConfig,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();

    // Ensure window size is valid
    if config.window_size < 3 {
        return Err(SignalError::ValueError(
            "Window size must be at least 3".to_string(),
        ));
    }

    // Pad signal if boundary reflection is enabled
    let half_window = config.window_size / 2;
    let padded_signal = if config.boundary {
        pad_signal(signal, half_window)
    } else {
        signal.clone()
    };

    // Estimate noise power if not provided
    let global_noise_power = match config.noise_power {
        Some(np) => np,
        None => estimate_noise_power(signal)?,
    };

    // Initialize denoised signal
    let mut denoised = Array1::zeros(n);

    // Apply adaptive Wiener filter with sliding window
    for i in 0..n {
        // Extract window centered at current sample
        let start = if config.boundary {
            i
        } else {
            cmp::max(i, half_window) - half_window
        };

        let end = cmp::min(
            if config.boundary {
                i + config.window_size
            } else {
                padded_signal.len()
            },
            start + config.window_size,
        );

        if end <= start {
            return Err(SignalError::DimensionMismatch(
                "Invalid window bounds in Wiener filter".to_string(),
            ));
        }

        let window = padded_signal.slice(s![start..end]);

        // Compute local mean and variance
        let local_mean = window.mean();
        let local_var = window
            .iter()
            .map(|&x| (x - local_mean).powi(2))
            .sum::<f64>()
            / window.len() as f64;

        // Apply Wiener filter formula
        // Wiener filter: w = max(0, (local_var - noise_var) / local_var)
        // Denoised sample = local_mean + w * (sample - local_mean)
        let sample_idx = if config.boundary { i + half_window } else { i };
        let sample = padded_signal[sample_idx];

        // Ensure variance is non-negative
        let max_var = 0.0_f64.max(local_var - global_noise_power);
        let wiener_weight = if local_var > config.regularization {
            max_var / (local_var + config.regularization)
        } else {
            0.0
        };

        // Apply filter
        denoised[i] = local_mean + wiener_weight * (sample - local_mean);
    }

    Ok(denoised)
}

/// Applies an iterative Wiener filter for enhanced signal restoration.
///
/// The first iteration is [`wiener_filter_freq`]; the next ones filter the signal again with the power spectrum of the
/// last estimate (Lim and Oppenheim, Proc. IEEE 67, 1586, 1979). In the time domain
/// ([`wiener_filter_time`]) there is nothing to iterate.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `config` - Wiener filter configuration
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn iterative_wiener_filter(
    signal: &Array1<f64>,
    config: &WienerConfig,
) -> SignalResult<Array1<f64>> {
    // Use provided noise power or estimate it
    let noise_power = match config.noise_power {
        Some(np) => np,
        None => estimate_noise_power(signal)?,
    };

    let fixed = WienerConfig {
        noise_power: Some(noise_power),
        ..config.clone()
    };
    if config.max_iterations == 0 {
        return Ok(signal.clone());
    }
    if !config.frequency_domain {
        // The local means and variances do not depend on the estimate
        return wiener_filter_time(signal, &fixed);
    }
    let mut estimate = wiener_filter_freq(signal, &fixed)?;
    let spectrum = scirs2_fft::fft(&signal.to_vec(), Some(signal.len()))?;
    let noise = signal.len() as f64 * noise_power / config.prior_snr.unwrap_or(1.0);
    for _ in 1..config.max_iterations {
        let powers = scirs2_fft::fft(&estimate.to_vec(), Some(signal.len()))?;
        let filtered: Vec<_> = spectrum
            .iter()
            .zip(&powers)
            .map(|(bin, power)| {
                let power = power.norm_sqr();
                bin * if power > 0.0 {
                    power / (power + noise)
                } else {
                    0.0
                }
            })
            .collect();
        let filtered = scirs2_fft::ifft(&filtered, Some(signal.len()))?;
        estimate = filtered.iter().map(|c| c.re).collect();
    }
    Ok(estimate)
}

/// Applies a 2D Wiener filter to a noisy image.
///
/// This is useful for image denoising and restoration.
///
/// # Arguments
/// * `image` - 2D array representing a noisy image
/// * `noise_power` - Estimated noise variance (None = auto-estimate)
/// * `window_size` - Window size for local variance estimation (None = default `[5,5]`)
///
/// # Returns
/// * The denoised image
#[allow(dead_code)]
pub fn wiener_filter_2d(
    image: &Array2<f64>,
    noise_power: Option<f64>,
    window_size: Option<[usize; 2]>,
) -> SignalResult<Array2<f64>> {
    let (height, width) = image.dim();

    // Set default window _size or use provided
    let win_size = window_size.unwrap_or([5, 5]);

    // Validate window _size
    if win_size[0] < 3 || win_size[1] < 3 {
        return Err(SignalError::ValueError(
            "Window _size must be at least 3x3".to_string(),
        ));
    }

    // Estimate noise _power if not provided
    let noise_var = match noise_power {
        Some(np) => np,
        None => estimate_noise_power_2d(image)?,
    };

    // Initialize denoised image
    let mut denoised = Array2::zeros((height, width));

    // Half window sizes
    let half_h = win_size[0] / 2;
    let half_w = win_size[1] / 2;

    // Apply Wiener filter with sliding window
    for i in 0..height {
        for j in 0..width {
            // Determine window boundaries (with boundary handling)
            let row_start = i.saturating_sub(half_h);
            let row_end = (i + half_h + 1).min(height);
            let col_start = j.saturating_sub(half_w);
            let col_end = (j + half_w + 1).min(width);

            // Extract window
            let window = image.slice(s![row_start..row_end, col_start..col_end]);

            // Compute local mean and variance
            let local_mean = window.mean();
            let local_var = window
                .iter()
                .map(|&x| (x - local_mean).powi(2))
                .sum::<f64>()
                / (window.len() as f64);

            // Apply Wiener filter formula
            let max_var = 0.0_f64.max(local_var - noise_var);
            let wiener_weight = if local_var > 1e-10 {
                max_var / (local_var + 1e-10)
            } else {
                0.0
            };

            // Filter pixel
            denoised[[i, j]] = local_mean + wiener_weight * (image[[i, j]] - local_mean);
        }
    }

    Ok(denoised)
}

/// Applies spectral subtraction for noise reduction.
///
/// Spectral subtraction is a frequency-domain technique that estimates and
/// subtracts the noise spectrum from the signal spectrum.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `noise_power` - Power spectrum of the noise at the frequencies 0 to n/2: squared absolute
///   values of a transform of `signal.len()` samples, n times the variance for white noise
///   (None = estimated from the first 5 % of the signal, at most 100 samples)
/// * `alpha` - Oversubtraction factor (typically 1.0 to 2.0)
/// * `beta` - Spectral floor parameter (0.0 to 1.0)
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn spectral_subtraction(
    signal: &Array1<f64>,
    noise_power: Option<&Array1<f64>>,
    alpha: Option<f64>,
    beta: Option<f64>,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();

    // Set default parameters
    let alpha_factor = alpha.unwrap_or(1.0);
    let beta_factor = beta.unwrap_or(0.01);

    // Apply FFT to signal
    let signal_vec = signal.to_vec();
    let fft_result = match scirs2_fft::fft(&signal_vec, Some(signal_vec.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute FFT for spectral subtraction: {}",
                e
            )))
        }
    };

    // Get noise _power spectrum
    let noise_spectrum = match noise_power {
        Some(np) => np.clone(),
        None => {
            // Estimate noise _power from the signal
            // (Use first 100ms or 5% of signal, whichever is smaller)
            let noise_samples = (n as f64 * 0.05).min(100.0) as usize;
            if noise_samples < 4 {
                return Err(SignalError::ValueError(
                    "Signal too short to estimate noise spectrum".to_string(),
                ));
            }

            // Use first few samples as noise estimate
            let noise_segment = signal.slice(s![0..noise_samples]);

            // Compute noise spectrum
            match scirs2_fft::fft(&noise_segment.to_vec(), Some(n)) {
                Ok(noise_fft) => {
                    // Convert to _power spectrum
                    Array1::from_iter(
                        noise_fft
                            .iter()
                            .take(n / 2 + 1)
                            // Power grows with the number of samples
                            .map(|c| c.norm_sqr() * n as f64 / noise_samples as f64),
                    )
                }
                Err(e) => {
                    return Err(SignalError::ComputationError(format!(
                        "Failed to compute noise spectrum: {}",
                        e
                    )))
                }
            }
        }
    };

    // Apply spectral subtraction
    let mut filtered_fft = fft_result.clone();

    // Process only positive frequencies (up to Nyquist)
    for i in 0..=n / 2 {
        // Get magnitude and phase
        let mag = filtered_fft[i].norm();
        let phase = filtered_fft[i].arg();

        // Compute noise _power for this bin
        let noise_power = if i < noise_spectrum.len() {
            noise_spectrum[i]
        } else {
            noise_spectrum[noise_spectrum.len() - 1]
        };

        // Apply spectral subtraction
        // S(f) = max(|X(f)| - α|N(f)|, β|X(f)|)
        let new_mag = (mag.powi(2) - alpha_factor * noise_power)
            .max(beta_factor * mag.powi(2))
            .sqrt();

        // Reconstruct complex value with new magnitude and original phase
        filtered_fft[i] = Complex64::from_polar(new_mag, phase);

        // Apply to symmetric frequency (except DC and Nyquist)
        if i > 0 && 2 * i != n {
            filtered_fft[n - i] = Complex64::from_polar(new_mag, -phase);
        }
    }

    // Inverse FFT to get filtered signal
    let ifft_result = match scirs2_fft::ifft(&filtered_fft, Some(filtered_fft.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute inverse FFT for spectral subtraction: {}",
                e
            )))
        }
    };

    // Extract real part of result
    let denoised = Array1::from_iter(ifft_result.iter().take(n).map(|c| c.re));

    Ok(denoised)
}

/// Applies a power spectral density (PSD) based Wiener filter.
///
/// This method is particularly useful when the power spectral densities
/// of the signal and noise are known or can be estimated.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `signal_psd` - Power spectral density of the clean signal at the frequencies 0 to n/2, scaled so that white noise
///   has its variance at each frequency (None = smoothed periodogram less the noise)
/// * `noise_psd` - Power spectral density of the noise (None = white noise, estimated)
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn psd_wiener_filter(
    signal: &Array1<f64>,
    signal_psd: Option<&Array1<f64>>,
    noise_psd: Option<&Array1<f64>>,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();

    // Apply FFT to signal
    let signal_vec = signal.to_vec();
    let fft_result = match scirs2_fft::fft(&signal_vec, Some(signal_vec.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute FFT for PSD Wiener filter: {}",
                e
            )))
        }
    };

    // Estimate noise PSD if not provided
    let n_psd = match noise_psd {
        Some(psd) => psd.clone(),
        None => {
            // Use noise estimation method
            let noise_var = estimate_noise_power(signal)?;

            // Create flat noise PSD
            Array1::from_elem(n / 2 + 1, noise_var)
        }
    };

    // Estimate signal PSD if not provided
    let s_psd = match signal_psd {
        Some(psd) => psd.clone(),
        None => {
            // Simple periodogram estimate
            let half_n = n / 2 + 1;
            let mut psd_est = Array1::zeros(half_n);
            for i in 0..half_n {
                psd_est[i] = fft_result[i].norm_sqr() / n as f64;
            }

            // Smoothed power, less that of the noise
            let mut psd_est = smooth_psd(&psd_est);
            for (i, power) in psd_est.iter_mut().enumerate() {
                let noise = n_psd.get(i).copied().unwrap_or(0.0);
                *power = (*power - noise).max(0.0);
            }
            psd_est
        }
    };

    // Apply Wiener filter in frequency domain
    let mut filtered_fft = fft_result.clone();

    // Process only positive frequencies (up to Nyquist)
    for i in 0..=n / 2 {
        // Get magnitude and phase
        let mag = filtered_fft[i].norm();
        let phase = filtered_fft[i].arg();

        // Get signal and noise PSDs for this bin
        let s_power = if i < s_psd.len() { s_psd[i] } else { 0.0 };
        let n_power = if i < n_psd.len() { n_psd[i] } else { 0.0 };

        // Compute Wiener filter gain
        // H(f) = S(f) / (S(f) + N(f))
        let wiener_gain = if s_power + n_power > 0.0 {
            s_power / (s_power + n_power)
        } else {
            0.0
        };

        // Apply gain
        let new_mag = mag * wiener_gain;

        // Reconstruct complex value
        filtered_fft[i] = Complex64::from_polar(new_mag, phase);

        // Apply to symmetric frequency (except DC and Nyquist)
        if i > 0 && 2 * i != n {
            filtered_fft[n - i] = Complex64::from_polar(new_mag, -phase);
        }
    }

    // Inverse FFT to get filtered signal
    let ifft_result = match scirs2_fft::ifft(&filtered_fft, Some(filtered_fft.len())) {
        Ok(result) => result,
        Err(e) => {
            return Err(SignalError::ComputationError(format!(
                "Failed to compute inverse FFT for PSD Wiener filter: {}",
                e
            )))
        }
    };

    // Extract real part
    let denoised = Array1::from_iter(ifft_result.iter().take(n).map(|c| c.re));

    Ok(denoised)
}

/// Applies a Kalman-Wiener filter for time-varying noise conditions.
///
/// The signal is a random walk whose steps have the variance `process_var`. A Kalman filter and the backward recursion
/// of Rauch, Tung and Striebel give the estimate with the least mean square error from all samples,
/// i.e. the Wiener filter (smoother) of this model; the first value is not known before.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `process_var` - Process noise variance (state model)
/// * `measurement_var` - Measurement noise variance
///
/// # Returns
/// * The denoised signal
#[allow(dead_code)]
pub fn kalman_wiener_filter(
    signal: &Array1<f64>,
    process_var: f64,
    measurement_var: f64,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();

    // Validate input parameters
    if process_var <= 0.0 || measurement_var <= 0.0 {
        return Err(SignalError::ValueError(
            "Variance parameters must be positive".to_string(),
        ));
    }

    if n == 0 {
        return Ok(signal.clone());
    }
    let mut filtered = signal.clone();
    let mut variances = vec![measurement_var; n];
    for i in 1..n {
        let predicted = variances[i - 1] + process_var;
        let gain = predicted / (predicted + measurement_var);
        filtered[i] = filtered[i - 1] + gain * (signal[i] - filtered[i - 1]);
        variances[i] = gain * measurement_var;
    }
    for i in (0..n - 1).rev() {
        let gain = variances[i] / (variances[i] + process_var);
        filtered[i] += gain * (filtered[i + 1] - filtered[i]);
    }
    Ok(filtered)
}

/// Variance of white noise in a signal, from the median size of differences that vanish for smooth signals
fn estimate_noise_power(signal: &Array1<f64>) -> SignalResult<f64> {
    let differences = signal.windows(3).into_iter();
    let sizes = differences.map(|w| (w[0] - 2.0 * w[1] + w[2]).abs() / 6.0_f64.sqrt());
    Ok(variance_from_sizes(sizes.collect()))
}

/// The same for an image, with second differences in both directions (Immerkaer, 1996)
fn estimate_noise_power_2d(image: &Array2<f64>) -> SignalResult<f64> {
    if image.nrows() < 3 || image.ncols() < 3 {
        return estimate_noise_power(&Array1::from_iter(image.iter().copied()));
    }
    let weights = [1.0, -2.0, 1.0];
    let sizes = image.windows((3, 3)).into_iter().map(|window| {
        let sum: f64 = window
            .indexed_iter()
            .map(|((i, j), x)| weights[i] * weights[j] * x)
            .sum();
        sum.abs() / 6.0
    });
    Ok(variance_from_sizes(sizes.collect()))
}

/// Variance of normal variables whose absolute values are given, from the median
fn variance_from_sizes(mut sizes: Vec<f64>) -> f64 {
    if sizes.is_empty() {
        return 0.0;
    }
    sizes.sort_by(f64::total_cmp);
    let n = sizes.len();
    let median = 0.5 * (sizes[(n - 1) / 2] + sizes[n / 2]);
    (1.482602218505602 * median).powi(2)
}

/// Helper function to pad a signal for boundary handling
#[allow(dead_code)]
fn pad_signal(signal: &Array1<f64>, padsize: usize) -> Array1<f64> {
    let n = signal.len();
    let mut padded = Array1::zeros(n + 2 * padsize);

    // Copy original _signal
    for i in 0..n {
        padded[i + padsize] = signal[i];
    }

    // Reflect boundaries
    for i in 0..padsize {
        // Left boundary
        padded[padsize - 1 - i] = signal[i.min(n - 1)];

        // Right boundary
        padded[n + padsize + i] = signal[n - 1 - i.min(n - 1)];
    }

    padded
}

/// Helper function to smooth a power spectral density estimate
#[allow(dead_code)]
fn smooth_psd(psd: &Array1<f64>) -> Array1<f64> {
    let n = psd.len();
    let mut smoothed = Array1::zeros(n);

    // Apply simple moving average smoothing
    let window_size = (n as f64 * 0.02).clamp(3.0, 15.0) as usize;
    let half_window = window_size / 2;

    for i in 0..n {
        let start = i.saturating_sub(half_window);
        let end = (i + half_window + 1).min(n);

        let sum = psd.slice(s![start..end]).sum();
        let count = end - start;

        smoothed[i] = sum / count as f64;
    }

    smoothed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction_error::tests::noise;

    fn squares<'a>(x: impl IntoIterator<Item = &'a f64>) -> f64 {
        x.into_iter().map(|x| x * x).sum()
    }

    /// The smoother solves `(x - y) / r + D^T D x / q = 0` with the first differences D
    #[test]
    fn random_walk() {
        let n = 200;
        let mut level = 3.0;
        let clean: Array1<f64> = noise(n, 5)
            .into_iter()
            .map(|step| {
                level += 0.3 * step;
                level
            })
            .collect();
        let noisy = &clean + &Array1::from(noise(n, 9));
        let (q, r) = (0.09 / 12.0, 1.0 / 12.0);
        let x = kalman_wiener_filter(&noisy, q, r).expect("smoother");
        for i in 0..n {
            let mut rest = (x[i] - noisy[i]) / r;
            if i > 0 {
                rest += (x[i] - x[i - 1]) / q;
            }
            if i + 1 < n {
                rest += (x[i] - x[i + 1]) / q;
            }
            assert!(rest.abs() < 1e-11, "{i} {rest}");
        }
        let ratio = squares(&(&x - &clean)) / squares(&(&noisy - &clean));
        assert!(ratio < 0.25, "{ratio}");
    }

    #[test]
    fn estimated_noise_and_spectra() {
        let n = 512;
        let clean = Array1::from_shape_fn(n, |i| {
            let t = i as f64 * std::f64::consts::TAU / n as f64;
            2.0 * (6.0 * t).sin() + (17.0 * t).cos()
        });
        // Nearly normal: the estimate supposes so
        let parts = [21, 22, 23, 24].map(|seed| Array1::from(noise(n, seed)));
        let disturbance = (&parts[0] + &parts[1] + &parts[2] + &parts[3]) / 2.0;
        let noisy = &clean + &disturbance;
        let variance = estimate_noise_power(&noisy).expect("noise");
        assert!((variance * 12.0 - 1.0).abs() < 0.3, "{}", variance * 12.0);
        let config = |max_iterations| WienerConfig {
            max_iterations,
            ..WienerConfig::default()
        };
        let ratio = |x: Array1<f64>| squares(&(x - &clean)) / squares(&disturbance);
        let one = ratio(iterative_wiener_filter(&noisy, &config(1)).expect("Wiener"));
        let many = ratio(iterative_wiener_filter(&noisy, &config(10)).expect("Wiener"));
        assert!(one < 0.3 && many < 0.1, "{one} {many}");
        let found = ratio(psd_wiener_filter(&noisy, None, None).expect("Wiener"));
        assert!(found < 0.3, "{found}");

        let clean =
            Array2::from_shape_fn((40, 30), |(i, j)| (i as f64 / 9.0).sin() + 0.02 * j as f64);
        let disturbance = Array2::from_shape_vec((40, 30), noise(1200, 2)).expect("shape");
        let found = wiener_filter_2d(&(&clean + &disturbance), None, None).expect("Wiener");
        let ratio = squares(&(&found - &clean)) / squares(&disturbance);
        assert!(ratio < 0.5, "{ratio}");
    }
}
