//! Core wavelet denoising implementations
//!
//! This module contains the main wavelet denoising algorithms including
//! standard denoising, translation-invariant denoising, and 2D wavelet denoising.

use super::types::*;
use crate::dwt::{wavedec, waverec, DecompositionResult};
use crate::dwt2d_advanced::{wavedec2, waverec2, EdgeMode2D};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2};
use scirs2_core::parallel_ops::*;
use scirs2_core::validation::check_finite;

/// Enhanced 1D wavelet denoising - main entry point
pub fn denoise_wavelet_1d(
    signal: &Array1<f64>,
    config: &DenoiseConfig,
) -> SignalResult<DenoiseResult> {
    if config.translation_invariant {
        translation_invariant_denoise_1d(signal, config)
    } else {
        standard_denoise_1d(signal, config)
    }
}

/// Enhanced 2D wavelet denoising
pub fn denoise_wavelet_2d(
    image: &Array2<f64>,
    config: &DenoiseConfig,
) -> SignalResult<Denoise2dResult> {
    for val in image.iter() {
        check_finite(*val, "image")?;
    }

    if config.threshold_rule == ThresholdRule::CrossValidation {
        return Err(SignalError::NotImplemented(
            "Cross-validation for images".to_string(),
        ));
    }

    let (rows, cols) = image.dim();
    // Guard against underflow: need at least rows/cols >= 4 to compute max_levels
    let min_dim = rows.min(cols);
    if min_dim < 4 {
        return Err(SignalError::ValueError(
            "Image dimensions must be at least 4x4 for 2D wavelet denoising".to_string(),
        ));
    }
    let max_levels = (min_dim as f64).log2().floor() as usize - 1;
    let levels = config.levels.unwrap_or(max_levels.min(4)).max(1);

    // Perform multi-level 2D DWT decomposition
    let mut decomp = wavedec2(image, config.wavelet, levels, EdgeMode2D::Symmetric)?;

    // Estimate noise from the finest-level HH (diagonal) detail coefficients
    let noise_sigma = if !decomp.details.is_empty() {
        let (_, _, ref hh) = decomp.details[decomp.details.len() - 1];
        estimate_noise_2d(hh)
    } else {
        1.0
    };

    // Collect per-level thresholds and retention rates
    let mut h_thresholds = Vec::with_capacity(levels);
    let mut v_thresholds = Vec::with_capacity(levels);
    let mut d_thresholds = Vec::with_capacity(levels);
    let mut h_retention = Vec::with_capacity(levels);
    let mut v_retention = Vec::with_capacity(levels);
    let mut d_retention = Vec::with_capacity(levels);

    // Threshold each detail subband in-place
    for level_idx in 0..decomp.details.len() {
        let (lh, hl, hh) = &decomp.details[level_idx].clone();

        let (h_thresh, lh_thresholded, h_ret) =
            threshold_subband(lh, noise_sigma, level_idx, config)?;
        let (v_thresh, hl_thresholded, v_ret) =
            threshold_subband(hl, noise_sigma, level_idx, config)?;
        let (d_thresh, hh_thresholded, d_ret) =
            threshold_subband(hh, noise_sigma, level_idx, config)?;

        decomp.details[level_idx] = (lh_thresholded, hl_thresholded, hh_thresholded);

        h_thresholds.push(h_thresh);
        v_thresholds.push(v_thresh);
        d_thresholds.push(d_thresh);
        h_retention.push(h_ret);
        v_retention.push(v_ret);
        d_retention.push(d_ret);
    }

    // Reconstruct denoised image
    let reconstructed = waverec2(&decomp)?;

    // Crop to original dimensions if reconstruction produced a larger array
    let denoised = if reconstructed.dim() != (rows, cols) {
        reconstructed.slice(s![..rows, ..cols]).to_owned()
    } else {
        reconstructed
    };

    // Compute quality metrics
    let quality =
        compute_quality_metrics(image, &denoised, &h_retention, &v_retention, &d_retention);

    Ok(Denoise2dResult {
        image: denoised,
        noise_sigma,
        thresholds: SubbandThresholds {
            horizontal: h_thresholds,
            vertical: v_thresholds,
            diagonal: d_thresholds,
        },
        retention_rates: SubbandRetention {
            horizontal: h_retention,
            vertical: v_retention,
            diagonal: d_retention,
        },
        quality,
    })
}

/// Standard wavelet denoising implementation
fn standard_denoise_1d(
    signal: &Array1<f64>,
    config: &DenoiseConfig,
) -> SignalResult<DenoiseResult> {
    let n = signal.len();

    // Determine decomposition levels
    let max_levels = (n as f64).log2().floor() as usize - 1;
    let levels = config.levels.unwrap_or(max_levels.min(6));

    // Perform wavelet decomposition
    let wavedec_result = wavedec(
        signal.as_slice().expect("Operation failed"),
        config.wavelet,
        Some(levels),
        None,
    )?;
    let coeffs = DecompositionResult::from_wavedec(wavedec_result);

    // Estimate noise level from finest scale coefficients
    let finest = coeffs.details.last().ok_or_else(|| {
        SignalError::ValueError("The signal is too short for this wavelet".to_string())
    })?;
    let noise_sigma = estimate_noise_mad(finest);

    // Apply thresholding
    let validated = match config.threshold_rule {
        ThresholdRule::CrossValidation => cross_validated_thresholds(signal, &coeffs, config)?,
        _ => None,
    };
    let (thresholded_coeffs, thresholds, retention_rates) =
        threshold_levels(&coeffs, noise_sigma, config, validated.as_deref())?;

    // Reconstruct signal
    let waverec_input = thresholded_coeffs.to_wavedec();
    let mut denoised_vec = waverec(&waverec_input, config.wavelet)?;

    // Trim reconstructed signal to match original length
    // (DWT reconstruction may produce a slightly longer signal due to padding)
    if denoised_vec.len() > n {
        denoised_vec.truncate(n);
    }
    let denoised = Array1::from_vec(denoised_vec);

    // Calculate diagnostics
    let total_coeffs: usize = coeffs.details.iter().map(|d| d.len()).sum();
    let retained_coeffs: f64 = retention_rates
        .iter()
        .zip(coeffs.details.iter())
        .map(|(rate, detail)| rate * detail.len() as f64)
        .sum();
    let retention_rate = retained_coeffs / total_coeffs as f64;

    let effective_df = compute_effective_df(&thresholded_coeffs);

    let risk_estimate = match config.threshold_rule {
        ThresholdRule::SURE => Some(compute_sure_risk(&coeffs, &thresholds, noise_sigma)?),
        _ => None,
    };

    Ok(DenoiseResult {
        signal: denoised,
        noise_sigma,
        thresholds,
        retention_rate,
        effective_df,
        risk_estimate,
        processing_time_ms: 0.0,
        memory_usage_bytes: 0,
        stability_score: 1.0,
        snr_improvement_db: 0.0,
    })
}

/// Translation-invariant denoising implementation
fn translation_invariant_denoise_1d(
    signal: &Array1<f64>,
    config: &DenoiseConfig,
) -> SignalResult<DenoiseResult> {
    let n = signal.len();
    let n_shifts = config.n_shifts.min(n);

    // Store shifted and denoised versions
    let mut all_noise_estimates = Vec::with_capacity(n_shifts);

    // Process each shift
    let shift_results: Vec<_> = if config.parallel {
        (0..n_shifts)
            .into_par_iter()
            .map(|shift| {
                // Circular shift
                let mut shifted = Array1::zeros(n);
                for i in 0..n {
                    shifted[i] = signal[(i + shift) % n];
                }

                // Denoise shifted signal
                let mut shift_config = config.clone();
                shift_config.translation_invariant = false;

                standard_denoise_1d(&shifted, &shift_config)
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        (0..n_shifts)
            .map(|shift| {
                let mut shifted = Array1::zeros(n);
                for i in 0..n {
                    shifted[i] = signal[(i + shift) % n];
                }

                let mut shift_config = config.clone();
                shift_config.translation_invariant = false;

                standard_denoise_1d(&shifted, &shift_config)
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    // Average the unshifted results
    let mut averaged = Array1::zeros(n);

    for (shift, result) in shift_results.iter().enumerate() {
        // Unshift the denoised signal
        for i in 0..n {
            averaged[(i + shift) % n] += result.signal[i] / n_shifts as f64;
        }

        all_noise_estimates.push(result.noise_sigma);
    }

    // Aggregate diagnostics
    let noise_sigma = all_noise_estimates.iter().sum::<f64>() / n_shifts as f64;
    let thresholds = shift_results[0].thresholds.clone(); // Use first shift's thresholds
    let retention_rate =
        shift_results.iter().map(|r| r.retention_rate).sum::<f64>() / n_shifts as f64;
    let effective_df = compute_effective_df_ti(&averaged, signal);

    Ok(DenoiseResult {
        signal: averaged,
        noise_sigma,
        thresholds,
        retention_rate,
        effective_df,
        risk_estimate: None,
        processing_time_ms: 0.0,
        memory_usage_bytes: 0,
        stability_score: 1.0,
        snr_improvement_db: 0.0,
    })
}

/// Estimate noise using median absolute deviation
pub fn estimate_noise_mad(coeffs: &Array1<f64>) -> f64 {
    let mut abs_coeffs: Vec<f64> = coeffs.iter().map(|&x: &f64| x.abs()).collect();
    abs_coeffs.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let median = if abs_coeffs.len().is_multiple_of(2) {
        (abs_coeffs[abs_coeffs.len() / 2 - 1] + abs_coeffs[abs_coeffs.len() / 2]) / 2.0
    } else {
        abs_coeffs[abs_coeffs.len() / 2]
    };

    median / 0.6745 // Scale factor for Gaussian noise
}

/// Estimate noise in 2D using diagonal detail coefficients
pub fn estimate_noise_2d(detail: &Array2<f64>) -> f64 {
    let flat_detail: Vec<f64> = detail.iter().cloned().collect();
    let flat_array = Array1::from_vec(flat_detail);
    estimate_noise_mad(&flat_array)
}

/// Thresholds of all levels by twofold cross-validation (Nason, J. R. Stat. Soc. B 58, 463, 1996), or nothing for
/// signals that are too short
///
/// The even and the odd samples have independent noise. At each level the thresholded coefficients of
/// one half are compared with those of the other half, interpolated to the same places.
fn cross_validated_thresholds(
    signal: &Array1<f64>,
    coeffs: &DecompositionResult,
    config: &DenoiseConfig,
) -> SignalResult<Option<Vec<f64>>> {
    let n = signal.len() / 2;
    let count = coeffs.details.len();
    if n < 32 || count < 2 {
        return Ok(None);
    }
    // The levels of a half are the coarser ones of the whole
    let decompose = |half: &dyn Fn(usize) -> f64| -> SignalResult<DecompositionResult> {
        let half: Vec<f64> = (0..n).map(half).collect();
        let result = wavedec(&half, config.wavelet, Some(count - 1), None)?;
        Ok(DecompositionResult::from_wavedec(result))
    };
    let even = |i: usize| signal[2 * i];
    let odd = |i: usize| signal[2 * i + 1];
    let pairs = [
        (
            decompose(&even)?,
            decompose(&|i| 0.5 * (odd(i.saturating_sub(1)) + odd(i)))?,
        ),
        (
            decompose(&odd)?,
            decompose(&|i| 0.5 * (even(i) + even((i + 1).min(n - 1))))?,
        ),
    ];
    // Correction for the smaller number of samples
    let factor = (1.0 - 2.0_f64.ln() / (2.0 * n as f64).ln()).powf(-0.5);
    let mut thresholds = Vec::with_capacity(count);
    for level in 0..count - 1 {
        let values: Vec<(f64, f64)> = pairs
            .iter()
            .filter_map(|(a, b)| Some((a.details.get(level)?, b.details.get(level)?)))
            .flat_map(|(a, b)| a.iter().copied().zip(b.iter().copied()))
            .collect();
        let error = |threshold: f64| -> f64 {
            values
                .iter()
                .map(|(x, y)| {
                    let shrunk = x.signum() * (x.abs() - threshold).max(0.0);
                    (shrunk - y) * (shrunk - y)
                })
                .sum()
        };
        let candidates = values.iter().map(|(x, _)| x.abs());
        let best = candidates.fold((error(0.0), 0.0), |best, threshold| {
            let error = error(threshold);
            if error < best.0 {
                (error, threshold)
            } else {
                best
            }
        });
        thresholds.push(factor * best.1);
    }
    // No half has the finest level, whose noise is the same as that of the next one
    thresholds.extend(thresholds.last().copied());
    Ok((thresholds.len() == count).then_some(thresholds))
}

/// Apply thresholding to wavelet coefficients
pub fn apply_thresholding(
    coeffs: &DecompositionResult,
    noise_sigma: f64,
    config: &DenoiseConfig,
) -> SignalResult<(DecompositionResult, Vec<f64>, Vec<f64>)> {
    threshold_levels(coeffs, noise_sigma, config, None)
}

fn threshold_levels(
    coeffs: &DecompositionResult,
    noise_sigma: f64,
    config: &DenoiseConfig,
    given: Option<&[f64]>,
) -> SignalResult<(DecompositionResult, Vec<f64>, Vec<f64>)> {
    let mut thresholded = coeffs.clone();
    let mut thresholds = Vec::new();
    let mut retention_rates = Vec::new();

    // Process each detail level
    for (level, detail) in coeffs.details.iter().enumerate() {
        let (level_threshold, thresholded_detail, retention_rate) = match given {
            Some(given) => {
                let config = DenoiseConfig {
                    threshold_rule: ThresholdRule::Custom(given[level]),
                    level_dependent: false,
                    ..config.clone()
                };
                threshold_detail(detail, noise_sigma, level, &config)?
            }
            None => threshold_detail(detail, noise_sigma, level, config)?,
        };

        thresholded.details[level] = thresholded_detail;
        thresholds.push(level_threshold);
        retention_rates.push(retention_rate);
    }

    Ok((thresholded, thresholds, retention_rates))
}

/// Threshold the detail coefficients of one level: threshold, coefficients and share of those kept
fn threshold_detail(
    detail: &Array1<f64>,
    noise_sigma: f64,
    level: usize,
    config: &DenoiseConfig,
) -> SignalResult<(f64, Array1<f64>, f64)> {
    let n = detail.len() as f64;

    // Compute threshold based on selection rule
    let threshold = match config.threshold_rule {
        ThresholdRule::Universal => noise_sigma * (2.0 * n.ln()).sqrt(),
        ThresholdRule::SURE => {
            crate::denoise_enhanced::thresholding::compute_sure_threshold(detail, noise_sigma)?
        }
        ThresholdRule::Bayes => {
            crate::denoise_enhanced::thresholding::compute_bayes_threshold(detail, noise_sigma)
        }
        ThresholdRule::Minimax => {
            crate::denoise_enhanced::thresholding::compute_minimax_threshold(n, noise_sigma)
        }
        ThresholdRule::CrossValidation => {
            crate::denoise_enhanced::thresholding::compute_cv_threshold(detail, noise_sigma)?
        }
        ThresholdRule::FDR { q } => {
            crate::denoise_enhanced::thresholding::compute_fdr_threshold(detail, noise_sigma, q)?
        }
        ThresholdRule::Custom(t) => t,
    };

    // Apply level-dependent scaling if enabled
    let level_threshold = if config.level_dependent {
        threshold * (2.0_f64).powf(level as f64 / 2.0)
    } else {
        threshold
    };

    // Apply thresholding method
    let (thresholded_detail, retention_rate) = match config.method {
        ThresholdMethod::Soft => {
            crate::denoise_enhanced::thresholding::soft_threshold(detail, level_threshold)
        }
        ThresholdMethod::Hard => {
            crate::denoise_enhanced::thresholding::hard_threshold(detail, level_threshold)
        }
        ThresholdMethod::Garotte => {
            crate::denoise_enhanced::thresholding::garotte_threshold(detail, level_threshold)
        }
        ThresholdMethod::SCAD { a } => {
            crate::denoise_enhanced::thresholding::scad_threshold(detail, level_threshold, a)
        }
        ThresholdMethod::Firm { alpha } => {
            crate::denoise_enhanced::thresholding::firm_threshold(detail, level_threshold, alpha)
        }
        ThresholdMethod::Hyperbolic => {
            crate::denoise_enhanced::thresholding::hyperbolic_threshold(detail, level_threshold)
        }
        ThresholdMethod::Block { block_size } => {
            crate::denoise_enhanced::thresholding::block_threshold(
                detail,
                level_threshold,
                block_size,
            )?
        }
    };

    Ok((level_threshold, thresholded_detail, retention_rate))
}

/// Threshold a 2D subband
pub fn threshold_subband(
    subband: &Array2<f64>,
    noise_sigma: f64,
    level: usize,
    config: &DenoiseConfig,
) -> SignalResult<(f64, Array2<f64>, f64)> {
    let flat = Array1::from_iter(subband.iter().copied());
    let (threshold, flat, retention_rate) = threshold_detail(&flat, noise_sigma, level, config)?;
    let thresholded = Array2::from_shape_vec(subband.dim(), flat.to_vec())
        .map_err(|e| SignalError::ComputationError(e.to_string()))?;
    Ok((threshold, thresholded, retention_rate))
}

/// Compute effective degrees of freedom
pub fn compute_effective_df(coeffs: &DecompositionResult) -> f64 {
    let mut total_df = 0.0;
    let mut total_coeffs = 0;

    for detail in &coeffs.details {
        let non_zero_count = detail.iter().filter(|&&x| x.abs() > 1e-12).count();
        total_df += non_zero_count as f64;
        total_coeffs += detail.len();
    }

    total_df
}

/// Compute effective degrees of freedom for translation-invariant denoising
pub fn compute_effective_df_ti(denoised: &Array1<f64>, original: &Array1<f64>) -> f64 {
    // Simplified calculation based on signal correlation
    let mut correlation = 0.0;
    let mut original_energy = 0.0;
    let mut denoised_energy = 0.0;

    for i in 0..original.len() {
        correlation += original[i] * denoised[i];
        original_energy += original[i] * original[i];
        denoised_energy += denoised[i] * denoised[i];
    }

    if original_energy > 0.0 && denoised_energy > 0.0 {
        correlation / (original_energy.sqrt() * denoised_energy.sqrt()) * original.len() as f64
    } else {
        0.0
    }
}

/// Compute SURE risk for coefficients and thresholds
pub fn compute_sure_risk(
    coeffs: &DecompositionResult,
    thresholds: &[f64],
    noise_sigma: f64,
) -> SignalResult<f64> {
    let mut total_risk = 0.0;
    let mut total_coeffs = 0;

    for (detail, &threshold) in coeffs.details.iter().zip(thresholds.iter()) {
        let n = detail.len() as f64;
        let sigma_sq = noise_sigma * noise_sigma;

        // Count coefficients exceeding threshold
        let exceeded_count = detail.iter().filter(|&&x| x.abs() > threshold).count() as f64;

        // SURE formula: n*sigma^2 - 2*sigma^2*#{|w_i| <= t} + sum(min(w_i^2, t^2))
        let mut sum_min = 0.0;
        for &coeff in detail.iter() {
            sum_min += (coeff * coeff).min(threshold * threshold);
        }

        let risk = n * sigma_sq - 2.0 * sigma_sq * (n - exceeded_count) + sum_min;
        total_risk += risk;
        total_coeffs += detail.len();
    }

    Ok(total_risk / total_coeffs as f64)
}

/// Compute quality metrics for 2D denoising
pub fn compute_quality_metrics(
    original: &Array2<f64>,
    denoised: &Array2<f64>,
    h_retention: &[f64],
    v_retention: &[f64],
    d_retention: &[f64],
) -> QualityMetrics {
    // The clean image is unknown: ratio of the image to what was removed
    let noise_power: f64 = original
        .iter()
        .zip(denoised.iter())
        .map(|(&orig, &den)| (orig - den) * (orig - den))
        .sum();
    let signal_power: f64 = original.iter().map(|&x| x * x).sum();

    let snr_improvement = if noise_power > 0.0 {
        10.0 * (signal_power / noise_power).log10()
    } else {
        f64::INFINITY
    };

    // Edge preservation (simplified metric based on retention rates)
    let edge_preservation = (h_retention.iter().sum::<f64>() + v_retention.iter().sum::<f64>())
        / (h_retention.len() + v_retention.len()) as f64;

    // Texture preservation (based on diagonal detail retention)
    let texture_preservation = d_retention.iter().sum::<f64>() / d_retention.len() as f64;

    QualityMetrics {
        snr_improvement,
        edge_preservation,
        texture_preservation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwt::Wavelet;

    #[test]
    fn test_wavelet_denoising_1d() {
        let signal = Array1::from_vec(vec![
            1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.5, 2.5, 3.5, 2.5, 1.5, 0.5, 1.5, 2.5, 1.2,
            2.2, 3.2, 2.2, 1.2, 0.2, 1.2, 2.2, 1.8, 2.8, 3.8, 2.8, 1.8, 0.8, 1.8, 2.8,
        ]);
        let config = DenoiseConfig::default();
        let result = denoise_wavelet_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised_result = result.expect("Operation failed");
        // Allow some flexibility in output length due to wavelet padding
        assert!(
            denoised_result.signal.len() >= signal.len()
                && denoised_result.signal.len() <= signal.len() + 4
        );
        assert!(denoised_result.noise_sigma > 0.0);
    }

    #[test]
    fn test_translation_invariant_denoising() {
        let signal = Array1::from_vec(vec![
            1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.5, 2.5, 3.5, 2.5, 1.5, 0.5, 1.5, 2.5, 1.2,
            2.2, 3.2, 2.2, 1.2, 0.2, 1.2, 2.2, 1.8, 2.8, 3.8, 2.8, 1.8, 0.8, 1.8, 2.8,
        ]);
        let mut config = DenoiseConfig::default();
        config.translation_invariant = true;
        config.n_shifts = 4;
        let result = denoise_wavelet_1d(&signal, &config);
        assert!(result.is_ok());
        let denoised_result = result.expect("Operation failed");
        // Allow some flexibility in output length due to wavelet padding
        assert!(
            denoised_result.signal.len() >= signal.len()
                && denoised_result.signal.len() <= signal.len() + 4
        );
    }

    #[test]
    fn test_noise_estimation() {
        let coeffs = Array1::from_vec(vec![0.1, -0.2, 0.15, -0.1, 0.05]);
        let noise_sigma = estimate_noise_mad(&coeffs);
        assert!(noise_sigma > 0.0);
        assert!(noise_sigma < 1.0); // Reasonable range for test data
    }

    #[test]
    fn test_wavelet_denoising_2d() {
        let image = Array2::from_shape_vec((8, 8), (0..64).map(|x| x as f64).collect())
            .expect("Operation failed");
        let config = DenoiseConfig::default();
        let result = denoise_wavelet_2d(&image, &config);
        assert!(
            result.is_ok(),
            "2D denoising should succeed: {:?}",
            result.err()
        );
        let denoised = result.expect("Operation failed");
        assert_eq!(
            denoised.image.dim(),
            (8, 8),
            "Denoised image should have same shape"
        );
        assert!(denoised.noise_sigma > 0.0, "Noise sigma should be positive");
    }

    #[test]
    fn test_dwt2d_round_trip_reconstruction() {
        use crate::dwt::Wavelet;
        use crate::dwt2d_advanced::{wavedec2, waverec2, EdgeMode2D};

        // 8x8 test image with known smooth content
        let image = Array2::from_shape_fn((8, 8), |(i, j)| (i + j) as f64);

        let decomp = wavedec2(&image, Wavelet::Haar, 2, EdgeMode2D::Symmetric)
            .expect("decomposition should succeed");
        let reconstructed = waverec2(&decomp).expect("reconstruction should succeed");

        // Crop to original size if needed
        let (rows, cols) = image.dim();
        let recon_slice = reconstructed
            .slice(scirs2_core::ndarray::s![..rows, ..cols])
            .to_owned();

        // Verify round-trip reconstruction accuracy within 1e-10
        for (orig, recon) in image.iter().zip(recon_slice.iter()) {
            assert!(
                (orig - recon).abs() < 1e-10,
                "Round-trip error too large: |{} - {}| = {}",
                orig,
                recon,
                (orig - recon).abs()
            );
        }
    }

    #[test]
    fn test_denoise_2d_reduces_noise() {
        use crate::dwt::Wavelet;

        // Create a smooth 8x8 signal
        let clean = Array2::from_shape_fn((16, 16), |(i, j)| {
            (i as f64 / 4.0).sin() + (j as f64 / 4.0).cos()
        });

        // Add structured noise (deterministic for reproducibility)
        let noisy = Array2::from_shape_fn((16, 16), |(i, j)| {
            let signal = (i as f64 / 4.0).sin() + (j as f64 / 4.0).cos();
            let noise = 0.5 * ((i * 7 + j * 13) as f64 % 3.0 - 1.5);
            signal + noise
        });

        let mut config = DenoiseConfig::default();
        config.wavelet = Wavelet::Haar;
        config.levels = Some(2);

        let result = denoise_wavelet_2d(&noisy, &config).expect("2D denoising should succeed");

        // RMSE against clean signal should be less for denoised vs noisy
        let noisy_rmse: f64 = {
            let sum: f64 = noisy
                .iter()
                .zip(clean.iter())
                .map(|(n, c)| (n - c) * (n - c))
                .sum();
            (sum / noisy.len() as f64).sqrt()
        };
        let denoised_rmse: f64 = {
            let sum: f64 = result
                .image
                .iter()
                .zip(clean.iter())
                .map(|(d, c)| (d - c) * (d - c))
                .sum();
            (sum / result.image.len() as f64).sqrt()
        };

        assert!(
            denoised_rmse < noisy_rmse,
            "Denoised RMSE ({}) should be less than noisy RMSE ({})",
            denoised_rmse,
            noisy_rmse
        );
    }

    #[test]
    fn test_dwt2d_parseval_energy_preservation() {
        use crate::dwt::Wavelet;
        use crate::dwt2d_advanced::{wavedec2, EdgeMode2D};

        let image = Array2::from_shape_fn((8, 8), |(i, j)| ((i + 1) * (j + 1)) as f64);

        let input_energy: f64 = image.iter().map(|&x| x * x).sum();

        let decomp = wavedec2(&image, Wavelet::Haar, 1, EdgeMode2D::Symmetric)
            .expect("decomposition should succeed");

        // Single-level: energy = approx + lh + hl + hh
        let approx_energy: f64 = decomp.approx.iter().map(|&x| x * x).sum();
        let detail_energy: f64 = decomp
            .details
            .iter()
            .map(|(lh, hl, hh)| {
                let e_lh: f64 = lh.iter().map(|&x| x * x).sum();
                let e_hl: f64 = hl.iter().map(|&x| x * x).sum();
                let e_hh: f64 = hh.iter().map(|&x| x * x).sum();
                e_lh + e_hl + e_hh
            })
            .sum();

        let subband_energy = approx_energy + detail_energy;

        // Energy should be approximately preserved within 5% (Haar DWT is orthonormal)
        let ratio = subband_energy / input_energy;
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "Energy ratio {} should be close to 1.0 (within 5%)",
            ratio
        );
    }

    #[test]
    fn test_effective_df_computation() {
        // Create a mock decomposition result
        let detail1 = Array1::from_vec(vec![0.1, 0.0, 0.2, 0.0]);
        let detail2 = Array1::from_vec(vec![0.0, 0.3, 0.0, 0.1]);
        let approx = Array1::from_vec(vec![1.0, 2.0]);

        let coeffs = DecompositionResult {
            approx,
            details: vec![detail1, detail2],
        };

        let df = compute_effective_df(&coeffs);
        assert_eq!(df, 4.0); // 2 non-zero coefficients in each detail level
    }
}
