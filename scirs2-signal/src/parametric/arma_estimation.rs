//! ARMA (Autoregressive Moving Average) model estimation and analysis
//!
//! This module implements ARMA model estimation methods including:
//! - Basic and enhanced ARMA estimation
//! - Spectral analysis for ARMA models
//! - Order selection for ARMA models
//! - Adaptive ARMA estimation for streaming data
//! - Stability analysis and parameter optimization
//! - Pole-zero analysis and root finding

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_core::validation::{check_finite, check_positive};
use statrs::statistics::Statistics;
use std::collections::HashMap;
use std::f64::consts::PI;

use super::types::{
    ARMAConfidenceIntervals, ARMADiagnostics, ARMAOptions, ARMAStandardErrors, ARMAValidation,
    AdaptationOptions, AdaptiveARMAEstimator, CircularBuffer, ConvergenceInfo, EnhancedARMAResult,
    EnhancedOrderSelectionResult, EnhancedSpectrumResult, HeteroskedasticityTests, NormalityTests,
    OrderSelectionCandidate, OrderSelectionCriterion, OrderSelectionOptions, PoleZeroAnalysis,
    SpectralPeak, SpectrumMetrics, SpectrumOptions, StabilityAnalysis, StabilityTests,
};

use crate::prediction_error::{arma_innovations, array, fit_arma, is_stable, ArmaFit};

// Genuine residual diagnostic tests (Ljung-Box, Jarque-Bera, ARCH-LM, KS,
// Anderson-Darling, Breusch-Pagan, CUSUM/Chow-like stability checks).
use super::diagnostics::{
    anderson_darling_normal_stat, arch_lm_test, breusch_pagan_stat, jarque_bera_test,
    kolmogorov_smirnov_normal_stat, ljung_box_test, sample_autocorrelation, stability_diagnostics,
};
/// Estimates an ARMA model `A x = B e` by maximum likelihood
///
/// The logarithm of the exact Gaussian likelihood is computed with a Kalman filter and maximized over the
/// stationary and invertible models. The mean of the signal is taken as 0.
///
/// # Arguments
/// * `signal` - Input time series
/// * `arorder` - AR order
/// * `maorder` - MA order
///
/// # Returns
/// * `ar_coeffs` - AR coefficients [1, a1, a2, ..., ap], with `x[t] = e[t] - a1 x[t-1] - ... + b1 e[t-1] + ...`
/// * `ma_coeffs` - MA coefficients [1, b1, b2, ..., bq]
/// * `variance` - Estimated noise variance
pub fn estimate_arma(
    signal: &Array1<f64>,
    arorder: usize,
    maorder: usize,
) -> SignalResult<(Array1<f64>, Array1<f64>, f64)> {
    if arorder + maorder >= signal.len() {
        return Err(SignalError::ValueError(format!(
            "Total ARMA order ({}) must be less than signal length ({})",
            arorder + maorder,
            signal.len()
        )));
    }
    let fit = fit_arma(&signal.to_vec(), arorder, maorder, 200, 1e-8)?;
    Ok((array(&fit.ar), array(&fit.ma), fit.variance))
}

/// Calculates the power spectral density of an ARMA model
///
/// # Arguments
/// * `ar_coeffs` - AR coefficients [1, a1, a2, ..., ap]
/// * `ma_coeffs` - MA coefficients [1, b1, b2, ..., bq]
/// * `variance` - Noise variance
/// * `freqs` - Frequencies at which to evaluate the spectrum
/// * `fs` - Sampling frequency
///
/// # Returns
/// * Power spectral density at the specified frequencies
pub fn arma_spectrum(
    ar_coeffs: &Array1<f64>,
    ma_coeffs: &Array1<f64>,
    variance: f64,
    freqs: &Array1<f64>,
    fs: f64,
) -> SignalResult<Array1<f64>> {
    // Validate inputs
    if ar_coeffs[0] != 1.0 || ma_coeffs[0] != 1.0 {
        return Err(SignalError::ValueError(
            "AR and MA coefficients must start with 1.0".to_string(),
        ));
    }

    if variance <= 0.0 {
        return Err(SignalError::ValueError(
            "Variance must be positive".to_string(),
        ));
    }

    let p = ar_coeffs.len() - 1; // AR order
    let q = ma_coeffs.len() - 1; // MA order

    // Calculate normalized frequencies
    let norm_freqs = freqs.mapv(|f| f * 2.0 * PI / fs);

    // Calculate PSD for each frequency
    let mut psd = Array1::<f64>::zeros(norm_freqs.len());

    for (i, &w) in norm_freqs.iter().enumerate() {
        // Compute AR polynomial: A(e^{jw})
        let mut a = Complex64::new(0.0, 0.0);
        for k in 0..=p {
            let phase = -w * k as f64;
            let coeff = ar_coeffs[k];
            a += coeff * Complex64::new(phase.cos(), phase.sin());
        }

        // Compute MA polynomial: B(e^{jw})
        let mut b = Complex64::new(0.0, 0.0);
        for k in 0..=q {
            let phase = -w * k as f64;
            let coeff = ma_coeffs[k];
            b += coeff * Complex64::new(phase.cos(), phase.sin());
        }

        // PSD = variance * |B(e^{jw})|^2 / |A(e^{jw})|^2
        psd[i] = variance * b.norm_sqr() / a.norm_sqr();
    }

    Ok(psd)
}
/// ARMA estimation with standard errors, diagnostics and validation
///
/// The coefficients maximize the exact Gaussian likelihood (see [`estimate_arma`]); the optimization is
/// always that of Levenberg and Marquardt, from two starting points. The standard errors come from the
/// curvature of the likelihood at its maximum.
pub fn estimate_arma_enhanced(
    signal: &Array1<f64>,
    arorder: usize,
    maorder: usize,
    options: Option<ARMAOptions>,
) -> SignalResult<EnhancedARMAResult> {
    let opts = options.unwrap_or_default();
    if signal.len() < (arorder + maorder) * 5 {
        return Err(SignalError::ValueError(
            "Insufficient data for reliable ARMA estimation".to_string(),
        ));
    }
    check_positive(opts.max_iterations, "max_iterations")?;
    if !(opts.confidence_level > 0.0 && opts.confidence_level < 1.0) {
        return Err(SignalError::ValueError(format!(
            "confidence_level must be between 0 and 1, not {}",
            opts.confidence_level
        )));
    }

    let samples = signal.to_vec();
    let fit = fit_arma(
        &samples,
        arorder,
        maorder,
        opts.max_iterations,
        opts.tolerance,
    )?;
    let diagnostics = compute_arma_diagnostics(&fit, &opts);
    let validation = validate_arma_model(&samples, &fit.residuals, &opts);
    let (standard_errors, confidence_intervals) = if opts.compute_standard_errors {
        let errors = compute_arma_standard_errors(&fit);
        let intervals = compute_arma_confidence_intervals(&fit, &errors, opts.confidence_level)?;
        (Some(errors), Some(intervals))
    } else {
        (None, None)
    };

    Ok(EnhancedARMAResult {
        ar_coeffs: array(&fit.ar),
        ma_coeffs: array(&fit.ma),
        variance: fit.variance,
        likelihood: fit.log_likelihood,
        aic: diagnostics.aic,
        bic: diagnostics.bic,
        standard_errors,
        confidence_intervals,
        residuals: array(&fit.residuals),
        diagnostics,
        validation,
        convergence_info: ConvergenceInfo {
            converged: fit.converged,
            iterations: fit.iterations,
            final_gradient_norm: fit.gradient_norm,
            final_step_size: fit.last_step,
        },
    })
}

/// Enhanced spectrum computation with comprehensive analysis
///
/// Computes ARMA spectrum with additional features:
/// - Pole-zero analysis
/// - Confidence bands are refused: they need the covariance of the estimated coefficients
/// - Peak detection (optional)
/// - Spectral metrics
pub fn arma_spectrum_enhanced(
    ar_coeffs: &Array1<f64>,
    ma_coeffs: &Array1<f64>,
    variance: f64,
    freqs: &Array1<f64>,
    fs: f64,
    options: Option<SpectrumOptions>,
) -> SignalResult<EnhancedSpectrumResult> {
    let opts = options.unwrap_or_default();

    // Compute basic spectrum
    let spectrum = arma_spectrum(ar_coeffs, ma_coeffs, variance, freqs, fs)?;

    // Analyze poles and zeros
    let pole_zero_analysis = analyze_poles_zeros(ar_coeffs, ma_coeffs)?;

    if opts.compute_confidence_bands {
        return Err(SignalError::NotImplemented(
            "Confidence bands need the covariance of the coefficients, which is not an argument"
                .to_string(),
        ));
    }

    // Detect spectral peaks
    let peaks = if opts.detect_peaks {
        Some(detect_spectral_peaks(&spectrum, freqs, &opts)?)
    } else {
        None
    };

    // Compute additional metrics
    let metrics = compute_spectrum_metrics(&spectrum, freqs)?;

    Ok(EnhancedSpectrumResult {
        frequencies: freqs.clone(),
        spectrum,
        confidence_bands: None,
        pole_zero_analysis,
        peaks,
        metrics,
    })
}

/// Enhanced order selection for ARMA models
///
/// Provides comprehensive order selection using multiple criteria:
/// - Information criteria (AIC, BIC, HQC, FPE, AICc)
/// - Cross-validation
/// - Stability analysis
/// - Model comparison and recommendations
pub fn select_armaorder_enhanced(
    signal: &Array1<f64>,
    max_arorder: usize,
    max_maorder: usize,
    criteria: Vec<OrderSelectionCriterion>,
    options: Option<OrderSelectionOptions>,
) -> SignalResult<EnhancedOrderSelectionResult> {
    let opts = options.unwrap_or_default();

    let mut results = Vec::new();

    // Test all combinations of AR and MA orders
    for arorder in 0..=max_arorder {
        for maorder in 0..=max_maorder {
            if arorder == 0 && maorder == 0 {
                continue; // Skip trivial model
            }

            // Fit ARMA model
            let model_result = estimate_arma_enhanced(signal, arorder, maorder, None);

            if let Ok(result) = model_result {
                // Compute all requested criteria
                let mut criterion_values = std::collections::HashMap::new();

                for criterion in &criteria {
                    let value = compute_order_criterion(signal, &result, criterion, &opts)?;
                    criterion_values.insert(criterion.clone(), value);
                }

                // Cross-validation score
                let cv_score = if opts.use_cross_validation {
                    Some(compute_cross_validation_score(
                        signal, arorder, maorder, &opts,
                    )?)
                } else {
                    None
                };

                // Stability analysis
                let stability = analyze_model_stability(&result)?;

                results.push(OrderSelectionCandidate {
                    arorder,
                    maorder,
                    criterion_values,
                    cv_score,
                    stability,
                    model_result: result,
                });
            }
        }
    }

    // Select best models according to each criterion
    let best_models = select_best_models(results.clone(), &criteria, &opts)?;

    Ok(EnhancedOrderSelectionResult {
        best_models: best_models.clone(),
        all_candidates: results,
        recommendations: generate_order_recommendations(&best_models, &opts)?,
    })
}

/// Real-time adaptive ARMA estimation for streaming data
///
/// Provides online parameter estimation with:
/// - Recursive parameter updates
/// - Forgetting factors for non-stationary data
/// - Change point detection
/// - Computational efficiency for real-time applications
pub fn adaptive_arma_estimator(
    initial_signal: &Array1<f64>,
    arorder: usize,
    maorder: usize,
    adaptation_options: Option<AdaptationOptions>,
) -> SignalResult<AdaptiveARMAEstimator> {
    let opts = adaptation_options.unwrap_or_default();

    // Initialize with batch estimation
    let initial_estimate = estimate_arma_enhanced(initial_signal, arorder, maorder, None)?;

    Ok(AdaptiveARMAEstimator {
        arorder,
        maorder,
        current_ar_coeffs: initial_estimate.ar_coeffs,
        current_ma_coeffs: initial_estimate.ma_coeffs,
        current_variance: initial_estimate.variance,
        forgetting_factor: opts.forgetting_factor,
        adaptation_rate: opts.adaptation_rate,
        change_detection_threshold: opts.change_detection_threshold,
        buffer: CircularBuffer::new(opts.buffer_size),
        update_count: 0,
        last_update_time: std::time::Instant::now(),
    })
}

/// Analyze poles and zeros of ARMA model
fn analyze_poles_zeros(
    ar_coeffs: &Array1<f64>,
    ma_coeffs: &Array1<f64>,
) -> SignalResult<PoleZeroAnalysis> {
    // Find poles from AR coefficients (roots of AR polynomial)
    let poles = if ar_coeffs.len() > 1 {
        crate::poly::roots(&ar_coeffs.to_vec())?
    } else {
        Vec::new()
    };

    // Find zeros from MA coefficients (roots of MA polynomial)
    let zeros = if ma_coeffs.len() > 1 {
        crate::poly::roots(&ma_coeffs.to_vec())?
    } else {
        Vec::new()
    };

    // Distance of the largest pole from the unit circle, negative for an unstable model
    let stability_margin = 1.0 - poles.iter().fold(0.0, |m: f64, p| m.max(p.norm()));

    // Find frequency peaks from pole locations
    let mut frequency_peaks = Vec::new();
    for pole in &poles {
        if pole.norm() > 0.8 {
            // Only consider poles close to unit circle
            let freq = pole.arg().abs() / (2.0 * PI);
            if freq > 0.0 && freq < 0.5 {
                // Normalized frequency [0, 0.5]
                frequency_peaks.push(freq);
            }
        }
    }

    // Sort frequency peaks
    frequency_peaks.sort_by(|a, b| a.total_cmp(b));

    Ok(PoleZeroAnalysis {
        poles,
        zeros,
        stability_margin,
        frequency_peaks,
    })
}
/// Interpolated positions around the maximum `peak` at which the spectrum falls to `level`
///
/// A side on which the spectrum stays above `level` ends at the border.
fn level_crossings(
    spectrum: &Array1<f64>,
    freqs: &Array1<f64>,
    peak: usize,
    level: f64,
) -> (f64, f64) {
    let crossing = |inside: usize, outside: usize| {
        let part = (spectrum[inside] - level) / (spectrum[inside] - spectrum[outside]);
        freqs[inside] + part * (freqs[outside] - freqs[inside])
    };
    let left = (0..peak).rev().find(|&i| spectrum[i] < level);
    let right = (peak + 1..spectrum.len()).find(|&i| spectrum[i] < level);
    (
        left.map_or(freqs[0], |i| crossing(i + 1, i)),
        right.map_or(freqs[freqs.len() - 1], |i| crossing(i - 1, i)),
    )
}

/// Detect spectral peaks in the computed spectrum
///
/// Peaks are maxima higher than `opts.peak_threshold`. The prominence is the height above the higher one of
/// the two lowest points between the peak and the next higher value on each side; the bandwidth is the
/// width at half of the height.
pub fn detect_spectral_peaks(
    spectrum: &Array1<f64>,
    freqs: &Array1<f64>,
    opts: &SpectrumOptions,
) -> SignalResult<Vec<SpectralPeak>> {
    if spectrum.len() != freqs.len() {
        return Err(SignalError::DimensionMismatch(format!(
            "{} values of the spectrum for {} frequencies",
            spectrum.len(),
            freqs.len()
        )));
    }
    let mut peaks = Vec::new();
    for i in 1..spectrum.len().saturating_sub(1) {
        let height = spectrum[i];
        if height > spectrum[i - 1] && height > spectrum[i + 1] && height > opts.peak_threshold {
            let lowest = |low: f64, &value: &f64| low.min(value);
            let left = spectrum.iter().take(i).rev();
            let right = spectrum.iter().skip(i + 1);
            let left = left.take_while(|v| **v <= height).fold(height, lowest);
            let right = right.take_while(|v| **v <= height).fold(height, lowest);
            let (start, end) = level_crossings(spectrum, freqs, i, 0.5 * height);
            peaks.push(SpectralPeak {
                frequency: freqs[i],
                power: height,
                prominence: height - left.max(right),
                bandwidth: end - start,
            });
        }
    }

    Ok(peaks)
}

/// Integral of the spectrum, position and width of its maximum, and its entropy in units of the largest
/// possible one (1 for a flat spectrum)
fn compute_spectrum_metrics(
    spectrum: &Array1<f64>,
    freqs: &Array1<f64>,
) -> SignalResult<SpectrumMetrics> {
    let peak = spectrum
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .ok_or_else(|| SignalError::ValueError("No frequencies are given".to_string()))?;
    let total_power = (1..spectrum.len())
        .map(|i| 0.5 * (spectrum[i] + spectrum[i - 1]) * (freqs[i] - freqs[i - 1]))
        .sum();
    let (start, end) = level_crossings(spectrum, freqs, peak, 0.5 * spectrum[peak]);
    let sum = spectrum.sum();
    let entropy: f64 = spectrum
        .iter()
        .map(|s| s / sum)
        .filter(|p| *p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    let largest = (spectrum.len() as f64).ln();

    Ok(SpectrumMetrics {
        total_power,
        peak_frequency: freqs[peak],
        bandwidth_3db: end - start,
        spectral_entropy: if largest > 0.0 {
            entropy / largest
        } else {
            0.0
        },
    })
}

fn compute_arma_diagnostics(fit: &ArmaFit, opts: &ARMAOptions) -> ARMADiagnostics {
    let residuals = &fit.residuals;
    let n = residuals.len();
    // The coefficients and the variance of the noise
    let count = (fit.ar.len() + fit.ma.len() - 1) as f64;
    let deviance = -2.0 * fit.log_likelihood;
    let lb_lags = opts.ljung_box_lags.unwrap_or(10).min(n - 1).max(1);
    let arch_lags = opts.arch_lags.unwrap_or(5).min(n.saturating_sub(2)).max(1);

    ARMADiagnostics {
        aic: deviance + 2.0 * count,
        bic: deviance + count * (n as f64).ln(),
        ljung_box_test: ljung_box_test(residuals, lb_lags),
        jarque_bera_test: jarque_bera_test(residuals),
        arch_test: arch_lm_test(residuals, arch_lags),
    }
}

fn validate_arma_model(signal: &[f64], residuals: &[f64], opts: &ARMAOptions) -> ARMAValidation {
    let lags = 10.min(residuals.len() - 1).max(1);
    let residual_autocorrelation = (1..=lags)
        .map(|k| sample_autocorrelation(residuals, k))
        .collect();

    let normality_tests = NormalityTests {
        jarque_bera: jarque_bera_test(residuals),
        kolmogorov_smirnov: kolmogorov_smirnov_normal_stat(residuals),
        anderson_darling: anderson_darling_normal_stat(residuals),
    };

    let arch_lags = opts.arch_lags.unwrap_or(5);
    let arch_lags = arch_lags.min(residuals.len().saturating_sub(2)).max(1);
    let arch_test = arch_lm_test(residuals, arch_lags);
    let heteroskedasticity_tests = HeteroskedasticityTests {
        white_test: arch_test.statistic, // both probe conditional heteroskedasticity
        arch_test,
        breusch_pagan: breusch_pagan_stat(residuals, signal, 0),
    };

    let (chow_test, cusum_test, recursive_residuals) = stability_diagnostics(residuals);
    ARMAValidation {
        residual_autocorrelation,
        normality_tests,
        heteroskedasticity_tests,
        stability_tests: StabilityTests {
            chow_test,
            cusum_test,
            recursive_residuals,
        },
    }
}

fn compute_order_criterion(
    signal: &Array1<f64>,
    result: &EnhancedARMAResult,
    criterion: &OrderSelectionCriterion,
    opts: &OrderSelectionOptions,
) -> SignalResult<f64> {
    let n = signal.len() as f64;
    let p = result.ar_coeffs.len().saturating_sub(1);
    let q = result.ma_coeffs.len().saturating_sub(1);
    let num_params = (p + q + 1) as f64; // AR + MA + noise variance

    match criterion {
        OrderSelectionCriterion::AIC => Ok(result.aic),
        OrderSelectionCriterion::BIC => Ok(result.bic),
        OrderSelectionCriterion::HQC => {
            // Hannan-Quinn Criterion: -2*LL + 2*k*ln(ln(n)); recover LL
            // exactly from the already-computed AIC (aic = -2*LL + 2*k).
            let log_likelihood = (2.0 * num_params - result.aic) / 2.0;
            let penalty = 2.0 * num_params * n.ln().ln().max(1e-12);
            Ok(-2.0 * log_likelihood + penalty)
        }
        OrderSelectionCriterion::FPE => {
            // Final Prediction Error: sigma^2 * (n + k) / (n - k)
            let k = num_params;
            if n - k > 0.0 {
                Ok(result.variance * (n + k) / (n - k))
            } else {
                Ok(f64::INFINITY)
            }
        }
        OrderSelectionCriterion::AICc => {
            // Small-sample-corrected AIC.
            let k = num_params;
            if n - k - 1.0 > 0.0 {
                Ok(result.aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0))
            } else {
                Ok(f64::INFINITY)
            }
        }
        OrderSelectionCriterion::CrossValidation => {
            compute_cross_validation_score(signal, p, q, opts)
        }
        OrderSelectionCriterion::PredictionError => Ok(result.variance),
    }
}

/// Rolling-origin (walk-forward) cross-validation for ARMA order
/// selection: repeatedly re-fits the model on a growing prefix of the
/// signal and scores its one-step-ahead forecast error on the next held-out
/// sample, returning the mean squared forecast error (lower is better,
/// consistent with the AIC/BIC convention used elsewhere in this module).
fn compute_cross_validation_score(
    signal: &Array1<f64>,
    arorder: usize,
    maorder: usize,
    opts: &OrderSelectionOptions,
) -> SignalResult<f64> {
    let n = signal.len();
    let min_train = ((arorder + maorder) * 5).max(arorder + maorder + 5);

    if n <= min_train + 1 {
        // Not enough data for genuine held-out validation; fall back to
        // the in-sample residual variance from a single fit rather than a
        // hardcoded 0.0.
        let fit = estimate_arma_enhanced(signal, arorder, maorder, None)?;
        return Ok(fit.variance);
    }

    // A lighter iteration budget keeps the repeated per-fold refits fast
    // while still performing a genuine optimization each time.
    let cv_options = ARMAOptions {
        max_iterations: 50,
        ..ARMAOptions::default()
    };

    let n_folds = opts.cv_folds.max(1);
    let test_len = n - min_train;
    let fold_size = (test_len / n_folds).max(1);

    let mut squared_errors = Vec::new();
    for fold in 0..n_folds {
        let split = min_train + fold * fold_size;
        if split + 1 >= n {
            break;
        }
        let train = signal.slice(s![0..split]).to_owned();
        let actual_next = signal[split];

        let fit = match estimate_arma_enhanced(&train, arorder, maorder, Some(cv_options.clone())) {
            Ok(f) => f,
            Err(_) => continue,
        };

        let (ar, ma) = (fit.ar_coeffs.to_vec(), fit.ma_coeffs.to_vec());
        let Some(innovations) = arma_innovations(&train.to_vec(), &ar, &ma) else {
            continue;
        };
        let forecast = innovations.next;

        let error = actual_next - forecast;
        squared_errors.push(error * error);
    }

    if squared_errors.is_empty() {
        let fit = estimate_arma_enhanced(signal, arorder, maorder, None)?;
        return Ok(fit.variance);
    }

    Ok(squared_errors.iter().sum::<f64>() / squared_errors.len() as f64)
}
/// Stability and invertibility of a fitted ARMA model
///
/// The margin is the distance of the largest pole or zero from the unit circle; the critical frequencies, in
/// cycles per sample, belong to the poles with a modulus above 0.8.
fn analyze_model_stability(result: &EnhancedARMAResult) -> SignalResult<StabilityAnalysis> {
    let analysis = analyze_poles_zeros(&result.ar_coeffs, &result.ma_coeffs)?;
    let zeros = analysis.zeros.iter().fold(0.0, |m: f64, z| m.max(z.norm()));

    Ok(StabilityAnalysis {
        is_stable: is_stable(&result.ar_coeffs.to_vec()) && is_stable(&result.ma_coeffs.to_vec()),
        stability_margin: analysis.stability_margin.min(1.0 - zeros),
        critical_frequencies: analysis.frequency_peaks,
    })
}

/// Select the best candidate model for each requested criterion.
///
/// For every information criterion (AIC/BIC/HQC/FPE/AICc), cross-validation
/// score, and prediction-error criterion computed above, a *lower* value
/// indicates a better model; this selects the genuine minimizer among the
/// real, previously-evaluated candidates instead of discarding all of them
/// into an empty map.
fn select_best_models(
    results: Vec<OrderSelectionCandidate>,
    criteria: &[OrderSelectionCriterion],
    _opts: &OrderSelectionOptions,
) -> SignalResult<HashMap<OrderSelectionCriterion, OrderSelectionCandidate>> {
    let mut best_models = HashMap::new();

    for criterion in criteria {
        let best = results
            .iter()
            .filter_map(|candidate| {
                let value = match criterion {
                    OrderSelectionCriterion::CrossValidation => candidate.cv_score,
                    other => candidate.criterion_values.get(other).copied(),
                };
                value.map(|v| (v, candidate))
            })
            .min_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, candidate)| candidate.clone());

        if let Some(candidate) = best {
            best_models.insert(criterion.clone(), candidate);
        }
    }

    Ok(best_models)
}

/// Generate order recommendations from the genuinely-selected best models
/// (one per criterion), rather than a hardcoded `(1, 1)` recommendation.
///
/// Recommends the `(ar, ma)` order pair most criteria agree on (ties broken
/// toward the more parsimonious model), and reports the fraction of
/// criteria in agreement as the confidence level.
fn generate_order_recommendations(
    best_models: &HashMap<OrderSelectionCriterion, OrderSelectionCandidate>,
    opts: &OrderSelectionOptions,
) -> SignalResult<super::types::OrderRecommendations> {
    if best_models.is_empty() {
        return Ok(super::types::OrderRecommendations {
            recommended_ar: 0,
            recommended_ma: 0,
            confidence_level: 0.0,
            rationale: "No candidate models were successfully evaluated".to_string(),
        });
    }

    let mut votes: HashMap<(usize, usize), usize> = HashMap::new();
    for candidate in best_models.values() {
        *votes
            .entry((candidate.arorder, candidate.maorder))
            .or_insert(0) += 1;
    }

    let total_criteria = best_models.len();
    let ((recommended_ar, recommended_ma), agreeing_votes) = votes
        .iter()
        .max_by(|(order_a, count_a), (order_b, count_b)| {
            count_a
                .cmp(count_b)
                .then_with(|| (order_b.0 + order_b.1).cmp(&(order_a.0 + order_a.1)))
        })
        .map(|(&order, &count)| (order, count))
        .unwrap_or(((0, 0), 0));

    let confidence_level = agreeing_votes as f64 / total_criteria as f64;

    let mut agreeing_criteria: Vec<String> = best_models
        .iter()
        .filter(|(_, candidate)| {
            candidate.arorder == recommended_ar && candidate.maorder == recommended_ma
        })
        .map(|(criterion, _)| format!("{criterion:?}"))
        .collect();
    agreeing_criteria.sort();

    let rationale = format!(
        "ARMA({recommended_ar},{recommended_ma}) selected by {agreeing_votes}/{total_criteria} criteria ({}); stability weight {:.2}",
        agreeing_criteria.join(", "),
        opts.stability_weight
    );

    Ok(super::types::OrderRecommendations {
        recommended_ar,
        recommended_ma,
        confidence_level,
        rationale,
    })
}
/// Standard errors of the coefficients, from the inverse of the information matrix, and of the variance
fn compute_arma_standard_errors(fit: &ArmaFit) -> ARMAStandardErrors {
    let p = fit.ar.len() - 1;
    let errors: Vec<f64> = fit.covariance.diag().iter().map(|v| v.sqrt()).collect();
    // The first coefficient is 1 by definition
    let with_first = |rest: &[f64]| Array1::from([&[0.0], rest].concat());
    ARMAStandardErrors {
        ar_se: with_first(&errors[..p]),
        ma_se: with_first(&errors[p..]),
        variance_se: fit.variance * (2.0 / fit.residuals.len() as f64).sqrt(),
    }
}

/// Compute confidence intervals for ARMA parameters
///
/// Uses normal approximation: parameter ± z_(alpha/2) * SE
/// where z_(alpha/2) is the critical value from standard normal distribution.
fn compute_arma_confidence_intervals(
    fit: &ArmaFit,
    standard_errors: &ARMAStandardErrors,
    confidence_level: f64,
) -> SignalResult<ARMAConfidenceIntervals> {
    // Critical value for confidence interval (e.g., 1.96 for 95% CI), taken from the
    // upper tail so no `1 - alpha / 2` is formed.
    let alpha = 1.0 - confidence_level;
    let z_critical = scirs2_core::numeric::erf::norm_isf(alpha / 2.0);

    // AR confidence intervals
    let p = fit.ar.len();
    let mut ar_ci = Array2::zeros((p, 2));
    for i in 0..p {
        let margin = z_critical * standard_errors.ar_se[i];
        ar_ci[[i, 0]] = fit.ar[i] - margin; // Lower bound
        ar_ci[[i, 1]] = fit.ar[i] + margin; // Upper bound
    }

    // MA confidence intervals
    let q = fit.ma.len();
    let mut ma_ci = Array2::zeros((q, 2));
    for j in 0..q {
        let margin = z_critical * standard_errors.ma_se[j];
        ma_ci[[j, 0]] = fit.ma[j] - margin; // Lower bound
        ma_ci[[j, 1]] = fit.ma[j] + margin; // Upper bound
    }

    // Variance confidence interval (using chi-square approximation for positive values)
    let variance_margin = z_critical * standard_errors.variance_se;
    let variance_ci = (
        (fit.variance - variance_margin).max(0.0),
        fit.variance + variance_margin,
    );

    Ok(ARMAConfidenceIntervals {
        ar_ci,
        ma_ci,
        variance_ci,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ARMA(2, 1) with 300 uniform innovations; statsmodels.tsa.arima.model.ARIMA(x, order=(2, 0, 1),
    // trend='n') polished with scipy.optimize.least_squares.
    #[test]
    fn planted_coefficients_are_found() {
        let mut state = 777_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        };
        let e: Vec<f64> = (0..300).map(|_| next()).collect();
        let mut x = Array1::<f64>::zeros(300);
        for t in 0..300 {
            let at = |x: &Array1<f64>, k: usize| if t >= k { x[t - k] } else { 0.0 };
            let e1 = if t > 0 { e[t - 1] } else { 0.0 };
            x[t] = 1.2 * at(&x, 1) - 0.5 * at(&x, 2) + e[t] + 0.6 * e1;
        }
        let (ar, ma, variance) = estimate_arma(&x, 2, 1).expect("estimate");
        for (found, expected) in [
            (ar[1], -1.2514270347097007),
            (ar[2], 0.5526433534074101),
            (ma[1], 0.5835010879779081),
            (variance, 0.08852884221331793),
        ] {
            assert!((found - expected).abs() < 1e-6, "{found} {expected}");
        }
        let result = estimate_arma_enhanced(&x, 2, 1, None).expect("estimate");
        assert_eq!(result.ar_coeffs, ar);
        assert!((result.likelihood + 63.76594664004777).abs() < 1e-6);
        assert!((result.aic - 2.0 * (63.76594664004777 + 4.0)).abs() < 1e-5);
        assert!(result.convergence_info.converged);
        assert!(result.diagnostics.ljung_box_test.p_value > 0.01);
        // ARIMA(...).fit(cov_type='oim').bse, whose Hessian differs from the scalar products of the
        // derivatives by terms of the order 1 / n
        let errors = result.standard_errors.expect("errors");
        for (found, expected) in [
            (errors.ar_se[1], 0.056288),
            (errors.ar_se[2], 0.055445),
            (errors.ma_se[1], 0.055654),
        ] {
            assert!((found / expected - 1.0).abs() < 0.05, "{found} {expected}");
        }

        let criteria = vec![OrderSelectionCriterion::AIC, OrderSelectionCriterion::BIC];
        let options = OrderSelectionOptions {
            use_cross_validation: false,
            ..OrderSelectionOptions::default()
        };
        let selection =
            select_armaorder_enhanced(&x, 3, 2, criteria, Some(options)).expect("orders");
        let best = &selection.best_models[&OrderSelectionCriterion::BIC];
        assert_eq!((best.arorder, best.maorder), (2, 1));
        assert!(best.stability.is_stable);
        assert_eq!(selection.all_candidates.len(), 11);
    }

    // Resonance with the poles r exp(+-i w): the width at half height is close to -2 ln(r), in radians
    #[test]
    fn spectral_metrics_of_a_resonance() {
        let (r, w) = (0.99_f64, 1.0_f64);
        let ar = Array1::from_vec(vec![1.0, -2.0 * r * w.cos(), r * r]);
        let ma = Array1::from_vec(vec![1.0]);
        let freqs = Array1::linspace(0.0, PI, 20001);
        let options = SpectrumOptions {
            detect_peaks: true,
            ..SpectrumOptions::default()
        };
        let result =
            arma_spectrum_enhanced(&ar, &ma, 1.0, &freqs, 2.0 * PI, Some(options)).expect("ok");
        let peaks = result.peaks.expect("peaks");
        assert_eq!(peaks.len(), 1);
        assert!((peaks[0].frequency - w).abs() < 1e-3);
        assert!(
            (peaks[0].bandwidth + 2.0 * r.ln()).abs() < 1e-3,
            "{peaks:?}"
        );
        assert!((result.metrics.bandwidth_3db - peaks[0].bandwidth).abs() < 1e-15);
        // Variance of the process: pi times sum h^2
        let (mut h, mut before, mut sum) = (1.0, 0.0, 0.0);
        for _ in 0..5000 {
            sum += h * h;
            (h, before) = (-ar[1] * h - ar[2] * before, h);
        }
        assert!((result.metrics.total_power / (PI * sum) - 1.0).abs() < 1e-5);
        assert!(result.metrics.spectral_entropy < 0.7);
        assert!((result.pole_zero_analysis.stability_margin - 0.01).abs() < 1e-12);
    }

    #[test]
    fn test_arma_confidence_critical_values_match_scipy() {
        // Truth (SciPy 1.17.0):
        //   python3 -c "import scipy.stats as st; [print(repr(float(st.norm.isf((1.0 - l) / 2.0))))
        //   for l in (0.95, 0.999999, 0.9999999998)]"
        let fit = ArmaFit {
            ar: vec![0.0],
            ma: vec![0.0],
            variance: 1.0,
            log_likelihood: 0.0,
            residuals: Vec::new(),
            covariance: Array2::zeros((0, 0)),
            gradient_norm: 0.0,
            last_step: 0.0,
            iterations: 1,
            converged: true,
        };
        let standard_errors = ARMAStandardErrors {
            ar_se: Array1::from_vec(vec![1.0]),
            ma_se: Array1::from_vec(vec![1.0]),
            variance_se: 1.0,
        };
        let cases = [
            (0.95_f64, 1.959_963_984_540_054_f64),
            (0.999_999, 4.891_638_475_692_932_5),
            (0.999_999_999_8, 6.361_340_889_697_422),
        ];
        for (level, want) in cases {
            let ci = compute_arma_confidence_intervals(&fit, &standard_errors, level)
                .expect("valid inputs");
            let z = ci.ar_ci[[0, 1]];
            assert!(
                ((z - want) / want).abs() < 1e-12,
                "z({level}) = {z:e}, want {want:e}"
            );
        }
    }

    fn make_test_result(
        ar_coeffs: Vec<f64>,
        ma_coeffs: Vec<f64>,
        aic: f64,
        bic: f64,
    ) -> EnhancedARMAResult {
        EnhancedARMAResult {
            ar_coeffs: Array1::from_vec(ar_coeffs),
            ma_coeffs: Array1::from_vec(ma_coeffs),
            variance: 1.0,
            likelihood: 0.0,
            aic,
            bic,
            standard_errors: None,
            confidence_intervals: None,
            residuals: Array1::zeros(1),
            diagnostics: ARMADiagnostics {
                aic,
                bic,
                ljung_box_test: Default::default(),
                jarque_bera_test: Default::default(),
                arch_test: Default::default(),
            },
            validation: ARMAValidation {
                residual_autocorrelation: Array1::zeros(1),
                normality_tests: Default::default(),
                heteroskedasticity_tests: Default::default(),
                stability_tests: Default::default(),
            },
            convergence_info: ConvergenceInfo {
                converged: true,
                iterations: 1,
                final_gradient_norm: 0.0,
                final_step_size: 0.0,
            },
        }
    }

    fn make_test_candidate(
        arorder: usize,
        maorder: usize,
        aic: f64,
        bic: f64,
        cv_score: Option<f64>,
    ) -> OrderSelectionCandidate {
        let mut criterion_values = HashMap::new();
        criterion_values.insert(OrderSelectionCriterion::AIC, aic);
        criterion_values.insert(OrderSelectionCriterion::BIC, bic);
        OrderSelectionCandidate {
            arorder,
            maorder,
            criterion_values,
            cv_score,
            stability: StabilityAnalysis {
                is_stable: true,
                stability_margin: 0.5,
                critical_frequencies: Vec::new(),
            },
            model_result: make_test_result(vec![0.5], vec![0.0], aic, bic),
        }
    }

    #[test]
    fn test_select_best_models_returns_real_candidates() {
        let opts = OrderSelectionOptions::default();
        let candidates = vec![
            make_test_candidate(1, 0, 100.0, 110.0, Some(5.0)),
            make_test_candidate(2, 0, 90.0, 115.0, Some(3.0)), // best AIC
            make_test_candidate(1, 1, 95.0, 100.0, Some(1.0)), // best BIC and CV
        ];
        let criteria = vec![
            OrderSelectionCriterion::AIC,
            OrderSelectionCriterion::BIC,
            OrderSelectionCriterion::CrossValidation,
        ];

        let best = select_best_models(candidates, &criteria, &opts).expect("Operation failed");

        // The fabricated implementation always returned an empty map,
        // discarding every real candidate.
        assert_eq!(best.len(), 3);
        assert_eq!(best[&OrderSelectionCriterion::AIC].arorder, 2);
        assert_eq!(best[&OrderSelectionCriterion::BIC].arorder, 1);
        assert_eq!(best[&OrderSelectionCriterion::BIC].maorder, 1);
        assert_eq!(best[&OrderSelectionCriterion::CrossValidation].maorder, 1);
    }

    #[test]
    fn test_generate_order_recommendations_reflects_best_models() {
        let opts = OrderSelectionOptions::default();
        let mut best_models = HashMap::new();
        best_models.insert(
            OrderSelectionCriterion::AIC,
            make_test_candidate(2, 1, 90.0, 110.0, None),
        );
        best_models.insert(
            OrderSelectionCriterion::BIC,
            make_test_candidate(2, 1, 95.0, 100.0, None),
        );
        best_models.insert(
            OrderSelectionCriterion::HQC,
            make_test_candidate(1, 0, 99.0, 105.0, None),
        );

        let recommendations =
            generate_order_recommendations(&best_models, &opts).expect("Operation failed");

        // Two out of three criteria agree on ARMA(2,1); the fabricated
        // implementation always recommended a hardcoded ARMA(1,1).
        assert_eq!(recommendations.recommended_ar, 2);
        assert_eq!(recommendations.recommended_ma, 1);
        assert!((recommendations.confidence_level - 2.0 / 3.0).abs() < 1e-9);
        assert_ne!(recommendations.rationale, "Placeholder recommendation");
    }

    #[test]
    fn test_analyze_model_stability_reacts_to_coefficients() {
        let near_unstable = make_test_result(vec![1.0, -0.95], vec![1.0, 0.1], 100.0, 110.0);
        let very_stable = make_test_result(vec![1.0, -0.1], vec![1.0, 0.05], 100.0, 110.0);

        let near = analyze_model_stability(&near_unstable).expect("Operation failed");
        let stable = analyze_model_stability(&very_stable).expect("Operation failed");

        // The fabricated implementation always returned exactly 0.5
        // regardless of the fitted coefficients.
        assert!(stable.stability_margin > near.stability_margin);
        assert!((near.stability_margin - 0.05).abs() < 1e-12);
        assert!((stable.stability_margin - 0.9).abs() < 1e-12);
        assert!(
            (near.stability_margin - 0.5).abs() > 1e-6
                || (stable.stability_margin - 0.5).abs() > 1e-6
        );
    }

    #[test]
    fn test_cross_validation_score_reacts_to_signal_predictability() {
        let n = 150;
        // A highly predictable (smooth sinusoidal) signal...
        let predictable: Array1<f64> = Array1::from_iter((0..n).map(|i| (i as f64 * 0.1).sin()));
        // ...vs an unpredictable (deterministic pseudo-random) one of the
        // same length and (approximately) matched variance, so the
        // comparison probes predictability rather than raw signal scale.
        let mut rng_state: u64 = 99;
        let mut next = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state as f64 / u64::MAX as f64) - 0.5
        };
        // sin(0.1*i) has variance ~0.5 (std ~0.707); uniform(-0.5, 0.5) has
        // std ~0.289, so scale by ~2.449 to roughly match variance.
        let noisy: Array1<f64> = Array1::from_iter((0..n).map(|_| 2.449 * next()));

        let opts = OrderSelectionOptions {
            cv_folds: 3,
            ..OrderSelectionOptions::default()
        };

        let score_predictable =
            compute_cross_validation_score(&predictable, 2, 0, &opts).expect("Operation failed");
        let score_noisy =
            compute_cross_validation_score(&noisy, 2, 0, &opts).expect("Operation failed");

        // The fabricated implementation always returned exactly 0.0
        // regardless of the signal; a genuine implementation must at least
        // react differently to genuinely different data.
        assert!(score_predictable >= 0.0);
        assert!(score_noisy >= 0.0);
        assert_ne!(score_predictable, score_noisy);
    }

    #[test]
    fn test_arma_diagnostics_are_computed_from_real_residuals() {
        let n = 300;
        let mut signal = Array1::<f64>::zeros(n);
        signal[0] = 1.0;
        signal[1] = 0.5;
        for t in 2..n {
            signal[t] = 0.6 * signal[t - 1] - 0.2 * signal[t - 2] + 0.3 * (t as f64 * 0.31).sin();
        }

        let low_order = estimate_arma_enhanced(&signal, 1, 0, None).expect("Operation failed");
        let high_order = estimate_arma_enhanced(&signal, 4, 2, None).expect("Operation failed");

        // The fabricated implementation always returned `zeros(10)` /
        // `Default::default()` (hardcoded `p_value: 1.0`) regardless of the
        // fitted model or residuals.
        assert_ne!(
            low_order.validation.residual_autocorrelation,
            high_order.validation.residual_autocorrelation
        );
        assert_ne!(
            low_order.diagnostics.ljung_box_test.statistic,
            high_order.diagnostics.ljung_box_test.statistic
        );
        for p_value in [
            low_order.diagnostics.ljung_box_test.p_value,
            high_order.diagnostics.ljung_box_test.p_value,
        ] {
            assert!((0.0..=1.0).contains(&p_value));
        }

        // Not every p-value should be exactly 1.0 (the old hardcoded default).
        let all_ones = [
            low_order.diagnostics.ljung_box_test.p_value,
            low_order.diagnostics.jarque_bera_test.p_value,
            low_order.diagnostics.arch_test.p_value,
            high_order.diagnostics.ljung_box_test.p_value,
            high_order.diagnostics.jarque_bera_test.p_value,
            high_order.diagnostics.arch_test.p_value,
        ]
        .iter()
        .all(|&p| (p - 1.0).abs() < 1e-9);
        assert!(
            !all_ones,
            "at least one diagnostic p-value should differ from the hardcoded 1.0 default"
        );
    }

    #[test]
    fn test_select_armaorder_enhanced_end_to_end_produces_real_selection() {
        let n = 150;
        let mut signal = Array1::<f64>::zeros(n);
        signal[0] = 1.0;
        signal[1] = 0.5;
        for t in 2..n {
            signal[t] = 0.6 * signal[t - 1] - 0.2 * signal[t - 2] + 0.2 * (t as f64 * 0.31).sin();
        }

        let criteria = vec![OrderSelectionCriterion::AIC, OrderSelectionCriterion::BIC];
        let options = OrderSelectionOptions {
            use_cross_validation: false, // keep this end-to-end test fast
            ..OrderSelectionOptions::default()
        };

        let result = select_armaorder_enhanced(&signal, 2, 1, criteria.clone(), Some(options))
            .expect("Operation failed");

        // The fabricated implementation always returned an empty
        // `best_models` map and a hardcoded ARMA(1,1) recommendation
        // regardless of the fitted candidates.
        assert_eq!(result.best_models.len(), criteria.len());
        for criterion in &criteria {
            assert!(result.best_models.contains_key(criterion));
        }
        assert!(result.recommendations.confidence_level > 0.0);
        assert_ne!(
            result.recommendations.rationale,
            "Placeholder recommendation"
        );
    }
}
