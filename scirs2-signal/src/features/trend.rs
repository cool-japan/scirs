use crate::error::SignalResult;
use crate::features::statistical::calculate_std;
use std::collections::HashMap;

#[allow(unused_imports)]
/// Extract trend features from a time series
#[allow(dead_code)]
pub fn extract_trend_features(
    signal: &[f64],
    features: &mut HashMap<String, f64>,
) -> SignalResult<()> {
    let n = signal.len();
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();

    // Calculate linear regression parameters
    let (slope, intercept, r_squared) = linear_regression(&x, signal);

    features.insert("trend_slope".to_string(), slope);
    features.insert("trend_intercept".to_string(), intercept);
    features.insert("trend_r_squared".to_string(), r_squared);

    // Calculate how much the signal deviates from its trend
    let detrended_signal: Vec<f64> = signal
        .iter()
        .zip(x.iter())
        .map(|(&y, &x)| y - (slope * x + intercept))
        .collect();

    let detrended_std = calculate_std(&detrended_signal);
    features.insert("trend_residual_std".to_string(), detrended_std);

    // Estimate non-linearity by calculating the ratio of variance
    // explained by quadratic fit vs. linear fit
    let (_, _, r_squared_quad) = quadratic_regression(&x, signal);

    if r_squared < 1.0 {
        // Non-linearity score is how much better the quadratic fit is
        let non_linearity = (r_squared_quad - r_squared) / (1.0 - r_squared);
        features.insert("non_linearity".to_string(), non_linearity);
    } else {
        features.insert("non_linearity".to_string(), 0.0);
    }

    Ok(())
}

/// Perform linear regression on two vectors
#[allow(dead_code)]
pub fn linear_regression(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    if x.is_empty() || y.is_empty() || x.len() != y.len() {
        return (0.0, 0.0, 0.0);
    }

    let n = x.len() as f64;

    let sum_x: f64 = x.iter().sum();
    let sum_y: f64 = y.iter().sum();

    let sum_xx: f64 = x.iter().map(|&xi| xi * xi).sum();
    let sum_xy: f64 = x.iter().zip(y.iter()).map(|(&xi, &yi)| xi * yi).sum();

    let slope = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x * sum_x);
    let intercept = (sum_y - slope * sum_x) / n;

    // Calculate R-squared
    let mean_y = sum_y / n;

    let ss_total: f64 = y.iter().map(|&yi| (yi - mean_y).powi(2)).sum();
    let ss_residual: f64 = y
        .iter()
        .zip(x.iter())
        .map(|(&yi, &xi)| (yi - (slope * xi + intercept)).powi(2))
        .sum();

    let r_squared = 1.0 - ss_residual / ss_total;

    (slope, intercept, r_squared)
}

/// Perform quadratic regression on two vectors
#[allow(dead_code)]
pub fn quadratic_regression(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    if x.is_empty() || y.is_empty() || x.len() != y.len() {
        return (0.0, 0.0, 0.0);
    }

    let n = x.len();

    // Normal equations for powers of the centred abscissa: with the plain one they are close to
    // singular if the abscissa is far from zero
    let center = x.iter().sum::<f64>() / n as f64;
    let mut normal = [0.0; 9];
    let mut right = [0.0; 3];
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let d = xi - center;
        let powers = [1.0, d, d * d];
        for (i, p) in powers.into_iter().enumerate() {
            for (j, q) in powers.into_iter().enumerate() {
                normal[3 * i + j] += p * q;
            }
            right[i] += p * yi;
        }
    }
    let Some(solution) = scirs2_core::numeric::small_matrix::solve(3, &normal, &right) else {
        return (0.0, 0.0, 0.0);
    };
    let c = solution[2];
    let b = solution[1] - 2.0 * c * center;
    let a = solution[0] - solution[1] * center + c * center * center;

    // Calculate R-squared
    let mean_y = y.iter().sum::<f64>() / n as f64;

    let ss_total: f64 = y.iter().map(|&yi| (yi - mean_y).powi(2)).sum();
    let ss_residual: f64 = y
        .iter()
        .zip(x.iter())
        .map(|(&yi, &xi)| (yi - (a + b * xi + c * xi * xi)).powi(2))
        .sum();

    let r_squared = 1.0 - ss_residual / ss_total;

    (b, a, r_squared) // Return in the same format as linear_regression
}
