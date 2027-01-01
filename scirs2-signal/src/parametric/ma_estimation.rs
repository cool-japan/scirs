//! Moving Average (MA) model estimation methods
//!
//! This module implements various methods for estimating MA model parameters, including:
//! - Innovations algorithm
//! - Maximum Likelihood estimation
//! - Durbin's method for high-order models
//!
//! MA models represent a time series as a linear combination of past white noise terms:
//! X(t) = ε(t) + θ₁ε(t-1) + θ₂ε(t-2) + ... + θₑε(t-q)
//!
//! where ε(t) are independent white noise terms with variance σ².

use super::types::{MAMethod, MAResult};
use crate::error::{SignalError, SignalResult};
use crate::prediction_error::{arma_innovations, array, fit_arma};
use scirs2_core::ndarray::{Array1, ArrayStatCompat};
use std::f64::consts::PI;

/// Moving Average (MA) only model estimation
///
/// Estimates MA parameters using different methods:
/// - **Innovations**: Innovations algorithm with the sample autocovariances (Brockwell and Davis, Time
///   Series: Theory and Methods, 2nd edition, section 8.3); fast, and a good start for other methods
/// - **MaximumLikelihood**: Maximum of the exact Gaussian likelihood; the most accurate method
/// - **Durbin**: The coefficients of a long autoregressive model are themselves treated as an
///   autoregressive series (J. Durbin, Biometrika 46, 1959); always invertible
///
/// The mean of the signal is removed. The likelihood is the logarithm of the exact Gaussian likelihood of
/// the returned model, the residuals are its innovations.
///
/// # Arguments
/// * `signal` - Input time series data
/// * `order` - Order of the MA model (number of MA terms)
/// * `method` - Estimation method to use
///
/// # Returns
/// * `MAResult` containing the estimated MA coefficients, variance, and diagnostics
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::parametric::{estimate_ma, MAMethod};
///
/// let signal = Array1::from_vec(vec![1.0, 2.0, 1.5, 0.8, 1.2, 2.1, 1.8, 0.9]);
/// let result = estimate_ma(&signal, 2, MAMethod::Innovations).expect("operation should succeed");
/// assert_eq!(result.ma_coeffs.len(), 3); // order + 1 coefficients
/// ```
pub fn estimate_ma(signal: &Array1<f64>, order: usize, method: MAMethod) -> SignalResult<MAResult> {
    validate_ma_parameters(signal, order)?;

    match method {
        MAMethod::Innovations => estimate_ma_innovations(signal, order),
        MAMethod::MaximumLikelihood => estimate_ma_ml(signal, order),
        MAMethod::Durbin => estimate_ma_durbin(signal, order),
    }
}

/// Validates MA model parameters before estimation
///
/// Checks that the model order is reasonable relative to the signal length.
/// For MA models, the order should be significantly less than the signal length
/// to ensure reliable parameter estimation.
///
/// # Arguments
/// * `signal` - Input time series data
/// * `order` - Proposed MA model order
///
/// # Returns
/// * `Ok(())` if parameters are valid
/// * `Err(SignalError)` if parameters are invalid
fn validate_ma_parameters(signal: &Array1<f64>, order: usize) -> SignalResult<()> {
    if order >= signal.len() / 2 {
        return Err(SignalError::ValueError(format!(
            "MA order ({}) too large for signal length ({})",
            order,
            signal.len()
        )));
    }
    Ok(())
}

/// Autocovariances of a signal without mean for the lags `0..=largest`
fn autocovariances(x: &[f64], largest: usize) -> Vec<f64> {
    (0..=largest)
        .map(|k| x.iter().zip(&x[k..]).map(|(a, b)| a * b).sum::<f64>() / x.len() as f64)
        .collect()
}

/// Number of autocovariances used by the preliminary estimates
fn long_order(samples: usize, order: usize) -> usize {
    ((10.0 * (samples as f64).log10()) as usize)
        .max(order)
        .min(samples - 1)
}

fn centered(signal: &Array1<f64>) -> SignalResult<Vec<f64>> {
    let mean = signal.mean_or(0.0);
    let x: Vec<f64> = signal.iter().map(|x| x - mean).collect();
    let variance = x.iter().map(|x| x * x).sum::<f64>();
    if variance > 0.0 && variance.is_finite() {
        Ok(x)
    } else {
        Err(SignalError::ValueError(
            "The signal must be finite and not constant".to_string(),
        ))
    }
}

/// Residuals and likelihood of a model with the given coefficients
fn result(x: &[f64], ma: Vec<f64>, variance: f64) -> SignalResult<MAResult> {
    let innovations = arma_innovations(x, &[1.0], &ma)
        .ok_or_else(|| SignalError::ComputationError("The MA model is degenerate".to_string()))?;
    let pairs = innovations.values.iter().zip(&innovations.variances);
    let likelihood = pairs
        .map(|(v, f)| -0.5 * ((2.0 * PI * variance * f).ln() + v * v / (variance * f)))
        .sum();
    Ok(MAResult {
        ma_coeffs: Array1::from(ma),
        variance,
        residuals: Array1::from(innovations.values),
        likelihood,
    })
}

/// Innovations algorithm: coefficients of the best predictions from the last innovations
fn estimate_ma_innovations(signal: &Array1<f64>, order: usize) -> SignalResult<MAResult> {
    let x = centered(signal)?;
    let steps = long_order(x.len(), order);
    let gamma = autocovariances(&x, steps);
    // theta[m][j] belongs to the innovation j + 1 samples before the predicted one
    let mut theta: Vec<Vec<f64>> = vec![Vec::new()];
    let mut variances = vec![gamma[0]];
    for m in 1..=steps {
        let mut row = vec![0.0; m];
        for k in 0..m {
            let known: f64 = (0..k)
                .map(|j| theta[k][k - j - 1] * row[m - j - 1] * variances[j])
                .sum();
            row[m - k - 1] = (gamma[m - k] - known) / variances[k];
        }
        let explained: f64 = (0..m).map(|j| row[m - j - 1].powi(2) * variances[j]).sum();
        let variance = gamma[0] - explained;
        if !(variance > 0.0) {
            break;
        }
        theta.push(row);
        variances.push(variance);
    }
    let last = theta.len() - 1;
    if last < order {
        return Err(SignalError::ComputationError(
            "The signal can be predicted without error".to_string(),
        ));
    }
    let ma = [&[1.0], &theta[last][..order]].concat();
    result(&x, ma, variances[last])
}

/// Maximum of the exact Gaussian likelihood
fn estimate_ma_ml(signal: &Array1<f64>, order: usize) -> SignalResult<MAResult> {
    let fit = fit_arma(&centered(signal)?, 0, order, 200, 1e-8)?;
    Ok(MAResult {
        ma_coeffs: array(&fit.ma),
        variance: fit.variance,
        residuals: array(&fit.residuals),
        likelihood: fit.log_likelihood,
    })
}

/// Solution of the Yule-Walker equations (Levinson-Durbin): `[1, a1, ...]` and the variance of the errors
fn yule_walker(gamma: &[f64], order: usize) -> (Vec<f64>, f64) {
    let (mut a, mut variance) = (vec![1.0], gamma[0]);
    for m in 1..=order {
        let sum: f64 = a.iter().enumerate().map(|(i, a)| a * gamma[m - i]).sum();
        let k = if variance > 0.0 { -sum / variance } else { 0.0 };
        a.push(0.0);
        a = (0..=m).map(|i| a[i] + k * a[m - i]).collect();
        variance *= 1.0 - k * k;
    }
    (a, variance)
}

/// Durbin's method
fn estimate_ma_durbin(signal: &Array1<f64>, order: usize) -> SignalResult<MAResult> {
    let x = centered(signal)?;
    let steps = long_order(x.len(), order);
    let (long, variance) = yule_walker(&autocovariances(&x, steps), steps);
    let (ma, _) = yule_walker(&autocovariances(&long, order), order);
    result(&x, ma, variance)
}

#[cfg(test)]
mod tests {
    use super::*;

    // x = lfilter([1, 0.8, 0.4], [1], e) + 5 for 300 uniform numbers e (variance 1/12).
    // Innovations: statsmodels.tsa.arima.estimators.innovations.innovations(x, ma_order=24); maximum
    // likelihood: ARIMA(x - mean, order=(0, 0, 2), trend='n'); Durbin: two scipy.linalg.solve_toeplitz;
    // likelihoods: statsmodels.tsa.innovations.arma_innovations.arma_loglike.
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
        let at = |t: usize, k: usize| if t >= k { e[t - k] } else { 0.0 };
        let x = Array1::from_shape_fn(300, |t| 5.0 + e[t] + 0.8 * at(t, 1) + 0.4 * at(t, 2));
        for (method, b1, b2, variance, likelihood, tolerance) in [
            (
                MAMethod::Innovations,
                0.83206902,
                0.45874401,
                0.0845711623372739,
                -63.53395690926871,
                1e-8,
            ),
            (
                MAMethod::MaximumLikelihood,
                0.83814362,
                0.44799665,
                0.08901322,
                -63.26846693647824,
                2e-5,
            ),
            (
                MAMethod::Durbin,
                0.80959577,
                0.41967897,
                0.0845711623372741,
                -63.68273114669981,
                1e-8,
            ),
        ] {
            let fit = estimate_ma(&x, 2, method).expect("estimate");
            assert!(
                (fit.ma_coeffs[1] - b1).abs() < tolerance,
                "{method:?} {fit:?}"
            );
            assert!((fit.ma_coeffs[2] - b2).abs() < tolerance, "{method:?}");
            assert!((fit.variance - variance).abs() < tolerance, "{method:?}");
            assert!((fit.likelihood - likelihood).abs() < 1e-7, "{method:?}");
            assert_eq!(fit.residuals.len(), 300);
        }
    }
}
