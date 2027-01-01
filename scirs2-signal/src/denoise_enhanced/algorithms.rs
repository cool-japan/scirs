//! Alternative denoising algorithms
//!
//! This module provides implementations of various denoising algorithms beyond
//! basic wavelet denoising, including non-local means, total variation, bilateral
//! filtering, Wiener filtering, and adaptive LMS filtering.

use super::types::*;
use super::utils::compute_patch_similarity_1d;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2};
use scirs2_core::parallel_ops::*;
use scirs2_core::validation::check_positive;
use scirs2_fft::{fft, ifft};

/// Advanced non-local means denoising for 1D signals
pub fn denoise_non_local_means_1d(
    signal: &Array1<f64>,
    config: &NonLocalMeansConfig,
) -> SignalResult<Array1<f64>> {
    check_positive(config.patch_size, "patch_size")?;
    check_positive(config.search_window, "search_window")?;

    let n = signal.len();
    let mut denoised = Array1::zeros(n);
    let patch_size = config.patch_size;
    let search_window = config.search_window;
    let h = config.filtering_parameter;
    let h_sq = h * h;

    // Process each point
    if config.parallel {
        let denoised_vec: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut weighted_sum = 0.0;
                let mut weight_sum = 0.0;

                // Define search region
                let search_start = (i as i32 - search_window as i32 / 2).max(0) as usize;
                let search_end = (i + search_window / 2 + 1).min(n);

                // Compare with all patches in search window
                for j in search_start..search_end {
                    let weight = compute_patch_similarity_1d(signal, i, j, patch_size, h_sq);
                    weighted_sum += weight * signal[j];
                    weight_sum += weight;
                }

                if weight_sum > 0.0 {
                    weighted_sum / weight_sum
                } else {
                    signal[i]
                }
            })
            .collect();

        denoised = Array1::from_vec(denoised_vec);
    } else {
        for i in 0..n {
            let mut weighted_sum = 0.0;
            let mut weight_sum = 0.0;

            let search_start = (i as i32 - search_window as i32 / 2).max(0) as usize;
            let search_end = (i + search_window / 2 + 1).min(n);

            for j in search_start..search_end {
                let weight = compute_patch_similarity_1d(signal, i, j, patch_size, h_sq);
                weighted_sum += weight * signal[j];
                weight_sum += weight;
            }

            denoised[i] = if weight_sum > 0.0 {
                weighted_sum / weight_sum
            } else {
                signal[i]
            };
        }
    }

    Ok(denoised)
}

/// Total variation denoising for 1D signals
pub fn denoise_total_variation_1d(
    signal: &Array1<f64>,
    config: &TotalVariationConfig,
) -> SignalResult<Array1<f64>> {
    check_positive(config.lambda, "lambda")?;
    crate::tv::tv_denoise_1d(signal, config.lambda, &crate::tv::TvConfig::default())
}

/// Bilateral filtering for 1D signals
pub fn denoise_bilateral_1d(
    signal: &Array1<f64>,
    config: &BilateralConfig,
) -> SignalResult<Array1<f64>> {
    check_positive(config.spatial_sigma, "spatial_sigma")?;
    check_positive(config.intensity_sigma, "intensity_sigma")?;

    let n = signal.len();
    let mut denoised = Array1::zeros(n);
    let spatial_sigma = config.spatial_sigma;
    let intensity_sigma = config.intensity_sigma;
    let window_size = config.window_size;

    let spatial_factor = -0.5 / (spatial_sigma * spatial_sigma);
    let intensity_factor = -0.5 / (intensity_sigma * intensity_sigma);

    // Process each point
    if config.parallel {
        let denoised_vec: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let start = (i as i32 - window_size as i32 / 2).max(0) as usize;
                let end = (i + window_size / 2 + 1).min(n);

                let mut weighted_sum = 0.0;
                let mut weight_sum = 0.0;

                for j in start..end {
                    let spatial_dist = (i as f64 - j as f64).abs();
                    let intensity_dist = (signal[i] - signal[j]).abs();

                    let spatial_weight = (spatial_dist * spatial_dist * spatial_factor).exp();
                    let intensity_weight =
                        (intensity_dist * intensity_dist * intensity_factor).exp();
                    let total_weight = spatial_weight * intensity_weight;

                    weighted_sum += total_weight * signal[j];
                    weight_sum += total_weight;
                }

                if weight_sum > 0.0 {
                    weighted_sum / weight_sum
                } else {
                    signal[i]
                }
            })
            .collect();

        denoised = Array1::from_vec(denoised_vec);
    } else {
        for i in 0..n {
            let start = (i as i32 - window_size as i32 / 2).max(0) as usize;
            let end = (i + window_size / 2 + 1).min(n);

            let mut weighted_sum = 0.0;
            let mut weight_sum = 0.0;

            for j in start..end {
                let spatial_dist = (i as f64 - j as f64).abs();
                let intensity_dist = (signal[i] - signal[j]).abs();

                let spatial_weight = (spatial_dist * spatial_dist * spatial_factor).exp();
                let intensity_weight = (intensity_dist * intensity_dist * intensity_factor).exp();
                let total_weight = spatial_weight * intensity_weight;

                weighted_sum += total_weight * signal[j];
                weight_sum += total_weight;
            }

            denoised[i] = if weight_sum > 0.0 {
                weighted_sum / weight_sum
            } else {
                signal[i]
            };
        }
    }

    Ok(denoised)
}

/// Wiener filtering for signal denoising
pub fn denoise_wiener_1d(signal: &Array1<f64>, config: &WienerConfig) -> SignalResult<Array1<f64>> {
    let n = signal.len();
    if n == 0 {
        return Ok(signal.clone());
    }
    let signal_fft = fft(&signal.to_vec(), Some(n))?;

    // Estimate noise power spectral density
    let powers: Vec<f64> = signal_fft.iter().map(|c| c.norm_sqr()).collect();
    let mean = |bins: &[f64]| bins.iter().sum::<f64>() / bins.len() as f64;
    let noise_psd = match config.noise_estimation {
        // White noise has n times its variance in each bin
        WienerNoiseEstimation::Constant(noise_power) => n as f64 * noise_power,
        WienerNoiseEstimation::HighFrequency => {
            // The upper quarter of the frequencies on both sides of the Nyquist frequency n / 2
            let first = (3 * n).div_ceil(8);
            mean(&powers[first..(n - first + 1).max(first + 1).min(n)])
        }
        WienerNoiseEstimation::MinimumStatistics => powers[..n / 2 + 1]
            .windows((n / 16).max(1))
            .map(mean)
            .fold(f64::INFINITY, f64::min),
    };

    // The power of the signal is what exceeds that of the noise
    let filtered_fft: Vec<_> = signal_fft
        .iter()
        .zip(&powers)
        .map(|(bin, &power)| {
            let gain = if power > noise_psd {
                1.0 - noise_psd / power
            } else {
                0.0
            };
            bin * gain
        })
        .collect();

    // Inverse FFT
    let filtered_complex = ifft(&filtered_fft, Some(filtered_fft.len()))?;

    // Extract real part and trim to original size
    let filtered: Vec<f64> = filtered_complex[..n].iter().map(|c| c.re).collect();

    Ok(Array1::from_vec(filtered))
}

/// Adaptive LMS filtering for signal denoising
pub fn denoise_adaptive_lms(
    signal: &Array1<f64>,
    config: &AdaptiveLMSConfig,
) -> SignalResult<Array1<f64>> {
    check_positive(config.filter_length, "filter_length")?;
    check_positive(config.step_size, "step_size")?;

    let n = signal.len();
    let filter_length = config.filter_length;
    let mu = config.step_size;

    if n < filter_length {
        return Err(SignalError::ValueError(
            "Signal length must be greater than filter length".to_string(),
        ));
    }

    let mut weights = vec![0.0; filter_length];
    let mut denoised = vec![0.0; n];

    // Initialize filter weights
    if let Some(ref initial_weights) = config.initial_weights {
        weights = initial_weights.clone();
    }

    // LMS adaptation
    if weights.len() != filter_length {
        return Err(SignalError::ValueError(
            "The initial weights must have the length of the filter".to_string(),
        ));
    }
    let delay = if config.prediction_mode {
        1
    } else {
        config.delay
    };
    if delay == 0 {
        return Err(SignalError::ValueError(
            "The delay of the reference must be positive".to_string(),
        ));
    }
    let first = filter_length + delay - 1;
    let samples = signal.to_vec();
    for i in first..n {
        // Samples up to the delay before the present one
        let input = &samples[i - first..i + 1 - delay];

        // Compute filter output
        let output: f64 = weights.iter().zip(input.iter()).map(|(w, x)| w * x).sum();

        let desired = signal[i];

        // Error signal
        let error = desired - output;

        // Update weights
        for j in 0..filter_length {
            weights[j] += mu * error * input[j];
        }

        // Store output (noise-reduced signal)
        denoised[i] = if config.prediction_mode {
            output // Predicted signal
        } else {
            // What is not predictable over the delay: periodic interference is removed
            desired - output
        };
    }

    // Handle initial samples
    for i in 0..first.min(n) {
        denoised[i] = signal[i];
    }

    Ok(Array1::from_vec(denoised))
}

/// Guided filtering for 1D signals
pub fn denoise_guided_filter_1d(
    signal: &Array1<f64>,
    guide: &Array1<f64>,
    config: &GuidedFilterConfig,
) -> SignalResult<Array1<f64>> {
    if signal.len() != guide.len() {
        return Err(SignalError::ValueError(
            "Signal and guide must have the same length".to_string(),
        ));
    }

    let n = signal.len();
    let radius = config.radius;
    let epsilon = config.epsilon;

    // Compute means using box filter
    let mean_guide = box_filter(guide, radius);
    let mean_signal = box_filter(signal, radius);

    // Compute correlation and variance
    let mut corr_guide_signal = Array1::zeros(n);
    let mut var_guide = Array1::zeros(n);

    for i in 0..n {
        corr_guide_signal[i] = guide[i] * signal[i];
        var_guide[i] = guide[i] * guide[i];
    }

    let mean_corr = box_filter(&corr_guide_signal, radius);
    let mean_var_guide = box_filter(&var_guide, radius);

    // Compute coefficients a and b
    let mut a = Array1::zeros(n);
    let mut b = Array1::zeros(n);

    for i in 0..n {
        let cov_guide_signal = mean_corr[i] - mean_guide[i] * mean_signal[i];
        let variance_guide = mean_var_guide[i] - mean_guide[i] * mean_guide[i];

        a[i] = cov_guide_signal / (variance_guide + epsilon);
        b[i] = mean_signal[i] - a[i] * mean_guide[i];
    }

    // Average coefficients over neighborhood
    let mean_a = box_filter(&a, radius);
    let mean_b = box_filter(&b, radius);

    // Compute output
    let mut output = Array1::zeros(n);
    for i in 0..n {
        output[i] = mean_a[i] * guide[i] + mean_b[i];
    }

    Ok(output)
}

/// Median filtering for 1D signals
pub fn denoise_median_1d(signal: &Array1<f64>, window_size: usize) -> SignalResult<Array1<f64>> {
    if window_size.is_multiple_of(2) {
        return Err(SignalError::ValueError(
            "Window size must be odd".to_string(),
        ));
    }

    let n = signal.len();
    let mut denoised = Array1::zeros(n);
    let half_window = window_size / 2;

    for i in 0..n {
        let start = i.saturating_sub(half_window);
        let end = (i + half_window + 1).min(n);

        let mut window: Vec<f64> = signal.slice(s![start..end]).to_vec();
        window.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

        denoised[i] = window[window.len() / 2];
    }

    Ok(denoised)
}

/// Box filter (moving average) implementation
fn box_filter(signal: &Array1<f64>, radius: usize) -> Array1<f64> {
    let n = signal.len();
    let mut filtered = Array1::zeros(n);
    let window_size = 2 * radius + 1;

    for i in 0..n {
        let start = i.saturating_sub(radius);
        let end = (i + radius + 1).min(n);

        let sum: f64 = signal.slice(s![start..end]).iter().sum();
        let count = end - start;
        filtered[i] = sum / count as f64;
    }

    filtered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_non_local_means() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 1.0, 2.0, 1.0]);
        let config = NonLocalMeansConfig::default();
        let result = denoise_non_local_means_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_total_variation() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
        let config = TotalVariationConfig::default();
        let result = denoise_total_variation_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_bilateral_filter() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
        let config = BilateralConfig::default();
        let result = denoise_bilateral_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_wiener_filter() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0]);
        let config = WienerConfig::default();
        let result = denoise_wiener_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_adaptive_lms() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]);
        let config = AdaptiveLMSConfig {
            filter_length: 4, // Use a smaller filter length that works with our signal size
            ..Default::default()
        };
        let result = denoise_adaptive_lms(&signal, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_guided_filter() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
        let guide = Array1::from_vec(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
        let config = GuidedFilterConfig::default();
        let result = denoise_guided_filter_1d(&signal, &guide, &config);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
    }

    #[test]
    fn test_median_filter() {
        let signal = Array1::from_vec(vec![1.0, 10.0, 3.0, 2.0, 1.0]);
        let result = denoise_median_1d(&signal, 3);
        assert!(result.is_ok());
        let denoised = result.expect("Operation failed");
        assert_eq!(denoised.len(), signal.len());
        // Median filter should reduce the spike
        assert!(denoised[1] < signal[1]);
    }

    #[test]
    fn noise_is_removed() {
        use crate::denoise_enhanced::wavelet::denoise_wavelet_1d;
        let n = 1000;
        let clean = Array1::from_shape_fn(n, |i| {
            let t = i as f64 * std::f64::consts::TAU / 1000.0;
            2.0 * (5.0 * t).sin() + (13.0 * t).cos()
        });
        let noise = Array1::from(crate::prediction_error::tests::noise(n, 3));
        let noisy = &clean + &noise;
        let energy = |x: &Array1<f64>| x.iter().map(|x| x * x).sum::<f64>();
        let ratio = |x: Array1<f64>| energy(&(x - &clean)) / energy(&noise);

        for translation_invariant in [false, true] {
            let config = DenoiseConfig {
                threshold_rule: ThresholdRule::CrossValidation,
                translation_invariant,
                ..Default::default()
            };
            let found = ratio(denoise_wavelet_1d(&noisy, &config).expect("wavelet").signal);
            assert!(found < 0.15, "{found}");
        }
        for noise_estimation in [
            WienerNoiseEstimation::HighFrequency,
            WienerNoiseEstimation::MinimumStatistics,
            WienerNoiseEstimation::Constant(1.0 / 12.0),
        ] {
            let name = format!("{noise_estimation:?}");
            let config = WienerConfig { noise_estimation };
            let found = ratio(denoise_wiener_1d(&noisy, &config).expect("Wiener"));
            assert!(found < 0.45, "{name} {found}");
        }
        let config = NonLocalMeansConfig {
            filtering_parameter: 0.4,
            ..Default::default()
        };
        let found = ratio(denoise_non_local_means_1d(&noisy, &config).expect("NLM"));
        assert!(found < 0.3, "{found}");

        let steps = clean.mapv(f64::signum);
        let config = TotalVariationConfig {
            lambda: 1.0,
            ..Default::default()
        };
        let found = denoise_total_variation_1d(&(&steps + &noise), &config).expect("TV");
        assert!(energy(&(found - &steps)) < 0.1 * energy(&noise));
    }

    /// A sine is predictable over any delay, white noise is not
    #[test]
    fn periodic_interference_is_removed() {
        let n = 20000;
        let noise = Array1::from(crate::prediction_error::tests::noise(n, 3));
        let sine = Array1::from_shape_fn(n, |i| 2.0 * (0.3 * i as f64).sin());
        let config = AdaptiveLMSConfig {
            step_size: 1e-3,
            prediction_mode: false,
            delay: 3,
            ..Default::default()
        };
        let found = denoise_adaptive_lms(&(&noise + &sine), &config).expect("LMS");
        let last = n - 2000;
        let rest: f64 = (last..n).map(|i| (found[i] - noise[i]).powi(2)).sum();
        let before: f64 = (last..n).map(|i| sine[i].powi(2)).sum();
        assert!(rest < 0.01 * before, "{}", rest / before);
    }
}
