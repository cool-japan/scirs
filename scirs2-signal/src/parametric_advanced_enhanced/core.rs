//! Core ARMA estimation algorithms with SIMD acceleration
//!
//! This module contains the main advanced-enhanced ARMA estimation function
//! and its supporting SIMD-accelerated helper functions.

use super::types::*;
use crate::error::{SignalError, SignalResult};
use crate::prediction_error::fit_arma;
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::validation::check_positive;

use super::utils::{
    compute_ar_residuals, compute_comprehensive_diagnostics, estimate_memory_usage,
};

/// Advanced-enhanced ARMA estimation with SIMD acceleration and advanced numerics
///
/// This function provides state-of-the-art ARMA parameter estimation using:
/// - SIMD-accelerated linear algebra operations
/// - Advanced numerical stability techniques
/// - Parallel processing for large problems
/// - Comprehensive model validation
///
/// # Arguments
///
/// * `signal` - Input time series
/// * `ar_order` - Autoregressive order
/// * `ma_order` - Moving average order
/// * `config` - Configuration parameters
///
/// # Returns
///
/// * Enhanced ARMA result with diagnostics
///
/// # Examples
///
/// ```
/// use scirs2_signal::parametric_advanced_enhanced::{advanced_enhanced_arma, AdvancedEnhancedConfig};
/// use scirs2_core::ndarray::Array1;
/// use std::f64::consts::PI;
///
/// // Generate test signal with two sinusoids plus noise
/// let n = 1024;
/// let fs = 100.0;
/// let t: Array1<f64> = Array1::linspace(0.0, (n-1) as f64 / fs, n);
/// use scirs2_core::random::prelude::*;
/// let mut rng = scirs2_core::random::rng();
///
/// let signal: Array1<f64> = t.mapv(|ti| {
///     (2.0 * PI * 5.0 * ti).sin() +
///     0.5 * (2.0 * PI * 15.0 * ti).sin() +
///     0.1 * rng.random_range(-1.0..1.0)
/// });
///
/// let config = AdvancedEnhancedConfig::default();
/// let result = advanced_enhanced_arma(&signal, 4, 2, &config).expect("Operation failed");
///
/// assert!(result.convergence_info.converged);
/// assert!(result.diagnostics.is_stable);
/// assert!(result.noise_variance > 0.0);
/// ```
pub fn advanced_enhanced_arma<T>(
    signal: &Array1<T>,
    ar_order: usize,
    ma_order: usize,
    config: &AdvancedEnhancedConfig,
) -> SignalResult<AdvancedEnhancedARMAResult>
where
    T: Float + NumCast + Send + Sync,
{
    let start_time = std::time::Instant::now();

    // Validate inputs
    if signal.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }

    check_positive(ar_order.max(ma_order), "model_order")?;

    // Convert to f64 for numerical computations
    let signal_f64: Array1<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError("Could not convert signal value to f64".to_string())
            })
        })
        .collect::<SignalResult<Array1<f64>>>()?;

    // Signal validation - check for finite values
    if signal_f64.iter().any(|&x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "Signal contains non-finite values".to_string(),
        ));
    }

    let n = signal_f64.len();

    // Validate model order vs data length
    let min_samples = (ar_order + ma_order) * 5 + 50;
    if n < min_samples {
        return Err(SignalError::ValueError(format!(
            "Signal length {} too short for AR({}) MA({}) model. Minimum length: {}",
            n, ar_order, ma_order, min_samples
        )));
    }

    let (final_ar_coeffs, ma_coeffs, noise_variance, residuals, convergence_info) = if ma_order > 0
    {
        let fit = fit_arma(
            &signal_f64.to_vec(),
            ar_order,
            ma_order,
            config.max_iterations,
            config.tolerance,
        )?;
        let convergence_info = ConvergenceInfo {
            converged: fit.converged,
            iterations: fit.iterations,
            final_residual: fit.variance.sqrt(),
            convergence_history: vec![fit.variance.sqrt()],
            method_used: "Exact maximum likelihood".to_string(),
        };
        (
            Array1::from(fit.ar),
            Array1::from(fit.ma),
            fit.variance,
            Array1::from(fit.residuals),
            convergence_info,
        )
    } else {
        let (ar_coeffs, _, variance) = crate::parametric::burg_method(&signal_f64, ar_order)?;
        let residuals = compute_ar_residuals(&signal_f64, &ar_coeffs)?;
        let convergence_info = ConvergenceInfo {
            converged: true,
            iterations: 1,
            final_residual: variance.sqrt(),
            convergence_history: vec![variance.sqrt()],
            method_used: "Burg".to_string(),
        };
        (
            ar_coeffs,
            Array1::from_vec(vec![1.0]),
            variance,
            residuals,
            convergence_info,
        )
    };

    // Step 3: Comprehensive model diagnostics
    let mut diagnostics = compute_comprehensive_diagnostics(
        &signal_f64,
        &final_ar_coeffs,
        &ma_coeffs,
        &residuals,
        noise_variance,
    )?;
    if !config.detailed_diagnostics {
        diagnostics.ljung_box_p_value = None;
    }

    // Step 4: Performance statistics
    let total_time = start_time.elapsed().as_secs_f64() * 1000.0;
    let memory_usage = estimate_memory_usage(n, ar_order, ma_order);

    let performance_stats = PerformanceStats {
        total_time_ms: total_time,
        simd_time_ms: 0.0,
        parallel_time_ms: 0.0,
        memory_usage_mb: memory_usage,
        simd_utilization: 0.0,
    };

    Ok(AdvancedEnhancedARMAResult {
        ar_coeffs: final_ar_coeffs,
        ma_coeffs,
        noise_variance,
        residuals,
        convergence_info,
        diagnostics,
        performance_stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_advanced_enhanced_arma() {
        // Use longer signal for ARMA estimation (need at least 65 for AR(2) MA(1))
        let mut signal_vec = vec![];
        for i in 0..128 {
            signal_vec.push(1.0 + 0.5 * (i as f64 * 0.1).sin() + 0.3 * (i as f64 * 0.2).cos());
        }
        let signal = Array1::from_vec(signal_vec);
        let config = AdvancedEnhancedConfig::default();

        let result = advanced_enhanced_arma(&signal, 2, 1, &config);
        if result.is_err() {
            println!("Enhanced ARMA error: {:?}", result.as_ref().err());
        }
        assert!(result.is_ok());

        let arma_result = result.expect("Operation failed");
        assert_eq!(arma_result.ar_coeffs.len(), 3);
        assert_eq!(arma_result.ma_coeffs.len(), 2);
        assert!(arma_result.noise_variance > 0.0);
    }

    #[test]
    fn test_enhanced_burg_method() {
        let signal = Array1::from_vec(vec![1.0, 2.0, 1.5, 2.5, 1.8, 2.2, 1.7, 2.3]);
        let weights = Array1::from_elem(8, 0.3);
        let (ar, variance) =
            super::super::utils::weighted_burg(&signal, &weights, 2).expect("Burg");
        let (expected, _, expected_variance) =
            crate::parametric::burg_method(&signal, 2).expect("Burg");
        for (a, e) in ar.iter().zip(&expected) {
            assert!((a - e).abs() < 1e-14, "{ar} {expected}");
        }
        assert!((variance - expected_variance).abs() < 1e-14);
    }

    #[test]
    fn planted_model_is_found() {
        let e = crate::prediction_error::tests::noise(2000, 321);
        let x = crate::prediction_error::rational(&[1.0, 0.5], &[1.0, -1.2, 0.5], &e);
        let signal = Array1::from(x);
        let config = AdvancedEnhancedConfig::default();
        let result = advanced_enhanced_arma(&signal, 2, 1, &config).expect("ARMA");
        let found = [
            result.ar_coeffs[1],
            result.ar_coeffs[2],
            result.ma_coeffs[1],
        ];
        for (found, planted) in found.iter().zip([-1.2, 0.5, 0.5]) {
            assert!((found - planted).abs() < 0.06, "{found} {planted}");
        }
        assert!((result.noise_variance * 12.0 - 1.0).abs() < 0.05);
        assert!(result.convergence_info.converged && result.diagnostics.is_stable);
        assert!(result.diagnostics.ljung_box_p_value.expect("Ljung-Box") > 0.01);
        // Without the MA part the residuals are not white
        let result = advanced_enhanced_arma(&signal, 1, 0, &config).expect("AR");
        assert!(result.diagnostics.ljung_box_p_value.expect("Ljung-Box") < 1e-6);
        // The errors of an AR model have the variance that Burg's method tells
        let power = result.residuals.mapv(|r| r * r).sum() / 1999.0;
        assert!((power / result.noise_variance - 1.0).abs() < 0.01);
    }
}
