//! Robust estimation methods for parametric models
//!
//! This module implements robust parameter estimation methods that are less
//! sensitive to outliers and heavy-tailed noise distributions. The methods
//! use M-estimators with iterative reweighting schemes to provide robust
//! parameter estimates for AR, MA, and ARMA models.
//!
//! # Available Methods
//!
//! - Robust AR estimation using Huber's M-estimator
//! - Robust scale estimation using Median Absolute Deviation (MAD)
//! - Various robust weight functions (Huber, Bisquare)
//! - Iterative reweighting procedures with outlier detection
//!
//! # Example
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use scirs2_core::ndarray::Array1;
//! use scirs2_signal::parametric::{robust_ar_estimation, RobustEstimationOptions};
//!
//! // Create a simple AR(2) process with known stable parameters
//! let mut signal_vec = vec![0.0; 256];
//! signal_vec[0] = 1.0;
//! signal_vec[1] = 0.5;
//! for i in 2..256 {
//!     signal_vec[i] = 0.6 * signal_vec[i-1] - 0.2 * signal_vec[i-2] + 0.1 * (i as f64 * 0.1).sin();
//! }
//! let signal = Array1::from_vec(signal_vec);
//! let order = 2; // Stable AR(2) order
//! let options = RobustEstimationOptions::default();
//! let result = robust_ar_estimation(&signal, order, Some(options))?;
//! # Ok(())
//! # }
//! ```

use crate::error::{SignalError, SignalResult};
use crate::robust_prediction::{fit_robust_arma, mad, scale_qn, scale_sn};
use scirs2_core::ndarray::{Array1, ArrayStatCompat};

use super::types::{
    RobustARResult, RobustEstimationOptions, RobustScaleMethod, RobustWeightFunction,
};

/// Robust AR parameter estimation using M-estimators
///
/// Implements robust estimation of autoregressive model parameters using
/// Huber's M-estimator with iterative reweighting. This method is less
/// sensitive to outliers and provides more stable estimates in the presence
/// of non-Gaussian noise.
///
/// The weights bound the influence of large errors of the predictions. A sample with an error above four times the
/// scale is treated as missing, so that it has no influence on the prediction of the next ones. The mean of the
/// signal is taken as 0. `error_variance` is the square of the robust scale of the errors. `outlier_indices` are
/// the samples with a weight below `outlier_threshold`.
///
/// # Arguments
/// * `signal` - Input signal for parameter estimation
/// * `order` - Order of the AR model
/// * `robust_options` - Configuration options for robust estimation
///
/// # Returns
/// * Robust AR model parameters with outlier detection results
#[allow(dead_code)]
pub fn robust_ar_estimation(
    signal: &Array1<f64>,
    order: usize,
    robust_options: Option<RobustEstimationOptions>,
) -> SignalResult<RobustARResult> {
    let opts = robust_options.unwrap_or_default();

    if order == 0 {
        return Err(SignalError::ValueError(
            "The order of the model must be positive".to_string(),
        ));
    }
    if signal.iter().any(|x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "The signal must be finite".to_string(),
        ));
    }
    let fit = fit_robust_arma(
        &signal.to_vec(),
        (order, 0),
        &|r| robust_weight(r, opts.weight_function),
        &|r| robust_scale_estimation(r, opts.scale_method),
        opts.max_iterations,
        opts.tolerance,
    )?;
    let weights = Array1::from(fit.weights);
    Ok(RobustARResult {
        ar_coefficients: Array1::from(fit.ar),
        error_variance: fit.scale * fit.scale,
        robust_scale: fit.scale,
        outlier_indices: weights
            .indexed_iter()
            .filter(|(_, w)| **w < opts.outlier_threshold)
            .map(|(i, _)| i)
            .collect(),
        efficiency: compute_efficiency(&weights),
        outlier_weights: weights,
        breakdown_point: opts.breakdown_point,
        iterations_needed: fit.changes.len(),
    })
}

/// Robust scale of the residuals, in units of the standard deviation of normal numbers
fn robust_scale_estimation(residuals: &[f64], method: RobustScaleMethod) -> f64 {
    match method {
        RobustScaleMethod::MAD => mad(residuals),
        RobustScaleMethod::Qn => scale_qn(residuals),
        RobustScaleMethod::Sn => scale_sn(residuals),
    }
}

/// Weight of a residual in units of the scale
fn robust_weight(residual: f64, weight_function: RobustWeightFunction) -> f64 {
    let size = residual.abs();
    match weight_function {
        // Constants for 95 % efficiency with normal errors
        RobustWeightFunction::Huber => (1.345 / size).min(1.0),
        RobustWeightFunction::Bisquare => (1.0 - (size / 4.685).powi(2)).max(0.0).powi(2),
        RobustWeightFunction::Andrews => {
            let angle = size / 1.339;
            if angle >= std::f64::consts::PI {
                0.0
            } else if angle == 0.0 {
                1.0
            } else {
                angle.sin() / angle
            }
        }
        // Hampel's constants 2, 4, 8
        RobustWeightFunction::Hampel => match size {
            s if s <= 2.0 => 1.0,
            s if s <= 4.0 => 2.0 / s,
            s if s <= 8.0 => 2.0 * (8.0 - s) / (4.0 * s),
            _ => 0.0,
        },
    }
}

/// Update robust weights using specified weight function
///
/// Computes robust weights for each observation based on the standardized
/// residuals and the chosen robust weight function. These weights are used
/// in the iterative reweighting scheme to downweight outlying observations.
///
/// # Arguments
/// * `weights` - Mutable array of weights to update
/// * `residuals` - Array of residuals
/// * `scale` - Robust scale estimate
/// * `weight_function` - Robust weight function to use
#[allow(dead_code)]
pub fn update_robust_weights(
    weights: &mut Array1<f64>,
    residuals: &Array1<f64>,
    scale: f64,
    weight_function: RobustWeightFunction,
) {
    for (weight, &residual) in weights.iter_mut().zip(residuals) {
        // Errors that are not 0 are infinitely large for the scale 0
        *weight = if residual == 0.0 {
            1.0
        } else {
            robust_weight(residual / scale, weight_function)
        };
    }
}

/// Compute parameter change between iterations
///
/// Computes the magnitude of change in parameters between successive
/// iterations of the robust estimation algorithm. This is used as a
/// convergence criterion.
///
/// # Arguments
/// * `_old_params` - Previous parameter estimates
/// * `newparams` - Current parameter estimates
///
/// # Returns
/// * Sum of absolute parameter changes
#[allow(dead_code)]
pub fn compute_parameter_change(_old_params: &Array1<f64>, newparams: &Array1<f64>) -> f64 {
    (_old_params - newparams).mapv(|x| x.abs()).sum()
}

/// Compute statistical efficiency of robust estimator
///
/// Computes the efficiency of the robust estimator based on the
/// distribution of weights. Higher efficiency indicates better
/// statistical performance when assumptions are met.
///
/// # Arguments
/// * `weights` - Array of robust weights
///
/// # Returns
/// * Efficiency measure between 0 and 1
#[allow(dead_code)]
fn compute_efficiency(weights: &Array1<f64>) -> f64 {
    // Compute statistical efficiency of the robust estimator
    let mean_weight = weights.mean_or(1.0);
    mean_weight.min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction_error::{rational, tests::noise};

    #[test]
    fn outliers_are_found_with_all_functions() {
        let mut x = rational(&[1.0], &[1.0, -1.2, 0.5], &noise(1000, 99));
        for t in (30..1000).step_by(50) {
            x[t] += 20.0;
        }
        let x = Array1::from(x);
        for weight_function in [
            RobustWeightFunction::Huber,
            RobustWeightFunction::Bisquare,
            RobustWeightFunction::Andrews,
            RobustWeightFunction::Hampel,
        ] {
            for scale_method in [
                RobustScaleMethod::MAD,
                RobustScaleMethod::Qn,
                RobustScaleMethod::Sn,
            ] {
                let options = RobustEstimationOptions {
                    weight_function,
                    scale_method,
                    ..RobustEstimationOptions::default()
                };
                let result = robust_ar_estimation(&x, 2, Some(options)).expect("robust AR");
                let a = &result.ar_coefficients;
                assert!(
                    (a[1] + 1.2).abs() < 0.07 && (a[2] - 0.5).abs() < 0.07,
                    "{a}"
                );
                let planted: Vec<usize> = (30..1000).step_by(50).collect();
                assert_eq!(result.outlier_indices, planted);
                assert!(result.iterations_needed < 100);
            }
        }
    }
}
