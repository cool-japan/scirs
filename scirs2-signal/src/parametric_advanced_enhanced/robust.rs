//! Robust parametric spectral estimation with outlier rejection
//!
//! This module implements robust AR/ARMA estimation that is resistant to outliers
//! and non-Gaussian noise using M-estimators and iterative reweighting.

use super::core::advanced_enhanced_arma;
use super::types::*;
use crate::error::{SignalError, SignalResult};
use crate::robust_prediction::{fit_robust_arma, mad, scale_bisquare, scale_huber, scale_qn};
use scirs2_core::ndarray::Array1;
use scirs2_core::validation::check_positive;

/// Robust parametric spectral estimation with outlier rejection
///
/// This function provides robust AR/ARMA estimation that is resistant to outliers
/// and non-Gaussian noise using M-estimators and iterative reweighting
///
/// The weights bound the influence of large errors of the predictions. A sample with an error above four times the
/// scale is treated as missing, so that it has no influence on the prediction of the next ones. The mean of the
/// signal is taken as 0. The constant
/// `config.tuning_constant` belongs to the weight function: 1.345 for Huber, 4.685 for Bisquare, 4.2 for Andrews
/// and 2 for Hampel are usual. `outliers` are the samples with an error above
/// `config.outlier_threshold` times the scale.
pub fn robust_parametric_spectral_estimation(
    signal: &[f64],
    ar_order: usize,
    ma_order: usize,
    config: &RobustParametricConfig,
) -> SignalResult<RobustParametricResult> {
    // Signal validation - check for finite values
    if signal.iter().any(|&x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "Signal contains non-finite values".to_string(),
        ));
    }
    check_positive(ar_order, "ar_order")?;

    let n = signal.len();
    if n < (ar_order + ma_order) * 5 {
        return Err(SignalError::ValueError(
            "Signal too short for robust parametric estimation".to_string(),
        ));
    }

    let signal_array = Array1::from_vec(signal.to_vec());

    // Step 1: Initial estimation using standard methods
    let initial_config = AdvancedEnhancedConfig::default();
    let initial_result =
        advanced_enhanced_arma(&signal_array, ar_order, ma_order, &initial_config)?;

    // Step 2: Likelihood of the signal after the influence of outliers is bounded
    let fit = fit_robust_arma(
        signal,
        (ar_order, ma_order),
        &|r| robust_weight(r, config),
        &|r| match config.scale_estimator {
            ScaleEstimator::MAD => mad(r),
            ScaleEstimator::Rousseeuw => scale_qn(r),
            ScaleEstimator::Huber => scale_huber(r),
            ScaleEstimator::Bisquare => scale_bisquare(r),
        },
        config.max_iterations,
        config.tolerance,
    )?;
    let outliers = fit
        .residuals
        .iter()
        .map(|r| r.abs() > config.outlier_threshold * fit.scale)
        .collect();

    Ok(RobustParametricResult {
        ar_coeffs: Array1::from(fit.ar),
        ma_coeffs: Array1::from(fit.ma),
        robust_scale: fit.scale,
        outlier_weights: Array1::from(fit.weights),
        outliers,
        standard_result: initial_result,
        convergence_info: ConvergenceInfo {
            converged: fit.converged,
            iterations: fit.changes.len(),
            final_residual: fit.scale,
            convergence_history: fit.changes,
            method_used: format!("{:?} M-estimator", config.weight_function),
        },
    })
}

/// Weight of a residual in units of the scale
fn robust_weight(residual: f64, config: &RobustParametricConfig) -> f64 {
    let (size, c) = (residual.abs(), config.tuning_constant);
    match config.weight_function {
        RobustWeightFunction::Huber => (c / size).min(1.0),
        RobustWeightFunction::Bisquare => (1.0 - (size / c).powi(2)).max(0.0).powi(2),
        RobustWeightFunction::Andrews => {
            let angle = std::f64::consts::PI * size / c;
            if angle >= std::f64::consts::PI {
                0.0
            } else if angle == 0.0 {
                1.0
            } else {
                angle.sin() / angle
            }
        }
        RobustWeightFunction::Hampel => match size / c {
            s if s <= 1.0 => 1.0,
            s if s <= 2.0 => 1.0 / s,
            s if s <= 3.0 => (3.0 - s) / s,
            _ => 0.0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::prediction_error::{rational, tests::noise};

    fn signal_with_outliers() -> Vec<f64> {
        let mut x = rational(&[1.0], &[1.0, -1.5, 0.9, -0.2], &noise(600, 99));
        for t in (30..600).step_by(50) {
            x[t] += 20.0;
        }
        x
    }

    #[test]
    fn test_robust_parametric_spectral_estimation() {
        // This order and no MA part was a panic
        let signal = signal_with_outliers();
        for (weight_function, tuning_constant) in [
            (RobustWeightFunction::Huber, 1.345),
            (RobustWeightFunction::Bisquare, 4.685),
            (RobustWeightFunction::Andrews, 4.2),
            (RobustWeightFunction::Hampel, 2.0),
        ] {
            for scale_estimator in [
                ScaleEstimator::MAD,
                ScaleEstimator::Rousseeuw,
                ScaleEstimator::Huber,
                ScaleEstimator::Bisquare,
            ] {
                let config = RobustParametricConfig {
                    weight_function: weight_function.clone(),
                    scale_estimator: scale_estimator.clone(),
                    tuning_constant,
                    outlier_threshold: 5.0,
                    ..RobustParametricConfig::default()
                };
                let result =
                    robust_parametric_spectral_estimation(&signal, 3, 0, &config).expect("robust");
                assert!(result.convergence_info.converged);
                for (a, planted) in result.ar_coeffs.iter().zip([1.0, -1.5, 0.9, -0.2]) {
                    assert!(
                        (a - planted).abs() < 0.13,
                        "{config:?} {}",
                        result.ar_coeffs
                    );
                }
                let found: Vec<usize> = (0..600).filter(|&t| result.outliers[t]).collect();
                assert_eq!(found, (30..600).step_by(50).collect::<Vec<_>>());
                assert!((result.standard_result.ar_coeffs[1] + 1.5).abs() > 0.5);
            }
        }
    }

    #[test]
    fn constant_signal_is_an_error() {
        let mut signal = vec![1.0; 100];
        signal[16] = 5.0;
        let config = RobustParametricConfig::default();
        assert!(robust_parametric_spectral_estimation(&signal, 1, 0, &config).is_err());
    }

    #[test]
    fn test_weighted_burg_method() {
        // A signal with two halves: the weights choose the model of one of them
        let e = noise(4000, 99);
        let mut x = rational(&[1.0], &[1.0, -0.8], &e[..2000]);
        x.extend(rational(&[1.0], &[1.0, 0.6], &e[2000..]));
        let x = Array1::from(x);
        for (first, second, planted) in [(1.0, 1e-9, -0.8), (1e-9, 1.0, 0.6)] {
            let weights = Array1::from_shape_fn(4000, |t| if t < 2000 { first } else { second });
            let (ar, variance) =
                super::super::utils::weighted_burg(&x, &weights, 1).expect("weighted Burg");
            assert_eq!(ar[0], 1.0);
            assert!((ar[1] - planted).abs() < 0.05, "{ar}");
            assert!((variance * 12.0 - 1.0).abs() < 0.1, "{variance}");
        }
    }

    #[test]
    fn test_update_robust_weights() {
        let config = RobustParametricConfig::default();
        assert_eq!(robust_weight(0.0, &config), 1.0);
        assert_eq!(robust_weight(1.3, &config), 1.0);
        assert!((robust_weight(-8.0, &config) - 1.345 / 8.0).abs() < 1e-15);
        assert!((robust_weight(10.0, &config) - 0.1345).abs() < 1e-15);
    }
}
