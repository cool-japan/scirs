// Shared utility functions for system identification
//
// These helpers are used across multiple sysid submodules:
// - Fit/error metrics
// - Linear algebra helpers
// - FFT wrapper
// - Signal processing utilities

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_fft::fft as fft_compute_sysid;

/// Helper function to calculate model fit percentage
#[allow(dead_code)]
pub(super) fn calculate_fit_percentage(actual: &Array1<f64>, predicted: &Array1<f64>) -> f64 {
    let mean_actual = if !actual.is_empty() {
        actual.iter().copied().sum::<f64>() / actual.len() as f64
    } else {
        0.0
    };
    let ss_tot = actual.mapv(|y| (y - mean_actual).powi(2)).sum();

    if ss_tot < 1e-12 {
        return 0.0;
    }

    let ss_res = (actual - predicted).mapv(|x| x * x).sum();
    let fit = 1.0 - ss_res / ss_tot;

    (100.0 * fit).clamp(0.0, 100.0)
}

/// Ljung-Box test for residual whiteness: the p-value of the chi-squared distribution with `maxlag` degrees
/// of freedom
pub(super) fn ljung_box_test(residuals: &Array1<f64>, maxlag: usize) -> f64 {
    let n = residuals.len();
    let mean = residuals.iter().sum::<f64>() / n as f64;
    let r: Vec<f64> = residuals.iter().map(|x| x - mean).collect();
    let power: f64 = r.iter().map(|x| x * x).sum();
    if n <= maxlag || !(power > 0.0) {
        return 1.0; // Cannot perform test
    }
    let sum: f64 = (1..=maxlag)
        .map(|lag| {
            let product: f64 = r.iter().zip(&r[lag..]).map(|(a, b)| a * b).sum();
            (product / power).powi(2) / (n - lag) as f64
        })
        .sum();
    let statistic = n as f64 * (n + 2) as f64 * sum;
    scirs2_core::numeric::gammainc::chi2_sf(statistic, maxlag as f64)
}

/// Compute FFT using scirs2_fft for O(n log n) performance
#[allow(dead_code)]
pub(super) fn compute_fft(signal: &Array1<f64>) -> Array1<Complex64> {
    let n = signal.len();
    let signal_slice: Vec<f64> = signal.to_vec();
    match fft_compute_sysid(&signal_slice, Some(n)) {
        Ok(fft_vec) => Array1::from(fft_vec),
        Err(_) => {
            // Fallback: return zero-filled array on error (preserves signature)
            Array1::<Complex64>::zeros(n)
        }
    }
}

/// Find next power of 2
#[allow(dead_code)]
pub(super) fn next_power_of_2(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let mut power = 1;
    while power < n {
        power <<= 1;
    }
    power
}

// ============================================================================
// ROBUST ESTIMATION HELPERS (also used in robust.rs)
// ============================================================================

pub(super) fn solve_least_squares(
    regressor: &Array2<f64>,
    target: &Array1<f64>,
) -> SignalResult<Array1<f64>> {
    let columns: Vec<Vec<f64>> = regressor
        .columns()
        .into_iter()
        .map(|c| c.to_vec())
        .collect();
    let (solution, _) = crate::prediction_error::least_squares(&columns, &target.to_vec());
    if solution.iter().all(|x| x.is_finite()) {
        Ok(Array1::from(solution))
    } else {
        Err(SignalError::ComputationError(
            "The least squares problem has no finite solution".to_string(),
        ))
    }
}

#[allow(dead_code)]
pub(super) fn solve_weighted_least_squares(
    regressor: &Array2<f64>,
    target: &Array1<f64>,
    weights: &Array1<f64>,
) -> SignalResult<Array1<f64>> {
    // Weighted least squares: (A^T W A)^-1 A^T W b
    let n = regressor.nrows();
    let p = regressor.ncols();

    let mut weighted_regressor = Array2::zeros((n, p));
    let mut weighted_target = Array1::zeros(n);

    for i in 0..n {
        let w = weights[i].sqrt();
        weighted_target[i] = target[i] * w;
        for j in 0..p {
            weighted_regressor[[i, j]] = regressor[[i, j]] * w;
        }
    }

    solve_least_squares(&weighted_regressor, &weighted_target)
}

#[allow(dead_code)]
pub(super) fn update_huber_weights(
    residuals: &Array1<f64>,
    scale: f64,
    threshold: f64,
    weights: &mut Array1<f64>,
) {
    // Written without a division by the scale, which is 0 if most samples are fitted exactly
    for (weight, residual) in weights.iter_mut().zip(residuals) {
        let limit = threshold * scale;
        *weight = if residual.abs() <= limit {
            1.0
        } else {
            limit / residual.abs()
        };
    }
}

#[allow(dead_code)]
pub fn estimate_robust_scale(
    target: &Array1<f64>,
    regressor: &Array2<f64>,
    parameters: &Array1<f64>,
) -> SignalResult<f64> {
    let residuals = target - &regressor.dot(parameters);
    let mut abs_residuals: Vec<f64> = residuals.iter().map(|&r: &f64| r.abs()).collect();
    abs_residuals.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    // Median absolute deviation (MAD)
    let median_idx = abs_residuals.len() / 2;
    let mad = if abs_residuals.len().is_multiple_of(2) {
        (abs_residuals[median_idx - 1] + abs_residuals[median_idx]) / 2.0
    } else {
        abs_residuals[median_idx]
    };

    // 1 / norm.ppf(0.75): consistent for the normal distribution
    Ok(mad * 1.482_602_218_505_602)
}

#[allow(dead_code)]
pub fn detect_outliers(residuals: &Array1<f64>, scale: f64, threshold: f64) -> Vec<usize> {
    residuals
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| {
            if r.abs() > threshold * scale {
                Some(i)
            } else {
                None
            }
        })
        .collect()
}

#[allow(dead_code)]
pub(super) fn calculate_robust_fit(
    target: &Array1<f64>,
    regressor: &Array2<f64>,
    parameters: &Array1<f64>,
) -> f64 {
    let predicted = regressor.dot(parameters);
    let residuals = target - &predicted;

    // Use robust R-squared based on median
    let target_median = calculate_median(target);
    let total_deviation: f64 = target.iter().map(|&y| (y - target_median).abs()).sum();
    let residual_deviation: f64 = residuals.iter().map(|&r: &f64| r.abs()).sum();

    if total_deviation > 1e-12 {
        100.0 * (1.0 - residual_deviation / total_deviation).max(0.0)
    } else {
        100.0
    }
}

#[allow(dead_code)]
pub(super) fn calculate_median(data: &Array1<f64>) -> f64 {
    let mut sorted: Vec<f64> = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let n = sorted.len();
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}
