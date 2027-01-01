// Robust system identification algorithms

use super::utils::{
    calculate_robust_fit, detect_outliers, estimate_robust_scale, solve_least_squares,
    solve_weighted_least_squares, update_huber_weights,
};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array1, Array2};

/// Configuration for robust estimation methods
#[derive(Debug, Clone)]
pub struct RobustEstimationConfig {
    /// Outlier detection threshold (in standard deviations)
    pub outlier_threshold: f64,
    /// Huber loss threshold parameter
    pub huber_threshold: f64,
    /// Fraction of data to trim in LTS (0.0 to 0.5)
    pub lts_fraction: f64,
    /// Enable fault detection and isolation
    pub enable_fault_detection: bool,
    /// Maximum fraction of outliers to handle (0.0 to 0.5)
    pub max_outlier_fraction: f64,
    /// Breakdown point for robust estimators (0.0 to 0.5)
    pub breakdown_point: f64,
    /// Use iterative reweighting for M-estimators
    pub use_iterative_reweighting: bool,
}

impl Default for RobustEstimationConfig {
    fn default() -> Self {
        Self {
            outlier_threshold: 3.0,
            huber_threshold: 1.345,
            lts_fraction: 0.75,
            enable_fault_detection: true,
            max_outlier_fraction: 0.3,
            breakdown_point: 0.25,
            use_iterative_reweighting: true,
        }
    }
}

/// Robust system identification result
#[derive(Debug, Clone)]
pub struct RobustSysIdResult {
    /// Estimated model parameters
    pub parameters: Array1<f64>,
    /// Model fit percentage
    pub fit_percentage: f64,
    /// Residuals of the samples from `order - 1` on
    pub robust_residuals: Array1<f64>,
    /// Positions of the outliers in the signals
    pub outlier_indices: Vec<usize>,
    /// Robust scale estimate
    pub robust_scale: f64,
    /// Breakdown point achieved
    pub breakdown_point: f64,
    /// Number of iterations used
    pub iterations: usize,
    /// Convergence status
    pub converged: bool,
}

/// Columns `input[t - j]` for `j < order`, and `output[t]`, for the samples `t` with a complete past
fn moving_average_regression(
    input: &Array1<f64>,
    output: &Array1<f64>,
    order: usize,
) -> (Array2<f64>, Array1<f64>) {
    let n = input.len() - order + 1;
    let regressor = Array2::from_shape_fn((n, order), |(i, j)| input[i + order - 1 - j]);
    (regressor, output.slice(s![order - 1..]).to_owned())
}

/// Robust least squares estimation using M-estimators
///
/// This function performs robust parameter estimation using M-estimators with
/// Huber loss function to handle outliers in the data. The model is
/// `output[t] = b[0] input[t] + b[1] input[t-1] + ... + b[order-1] input[t-order+1]`.
///
/// # Arguments
///
/// * `input` - Input signal data
/// * `output` - Output signal data
/// * `order` - Model order (number of parameters to estimate)
/// * `config` - Robust estimation configuration
///
/// # Returns
///
/// * Robust system identification result
#[allow(dead_code)]
pub fn robust_least_squares(
    input: &Array1<f64>,
    output: &Array1<f64>,
    order: usize,
    config: &RobustEstimationConfig,
) -> SignalResult<RobustSysIdResult> {
    if input.len() != output.len() {
        return Err(SignalError::DimensionMismatch(format!(
            "Input and output length mismatch: expected {}, got {}",
            input.len(),
            output.len()
        )));
    }

    if order == 0 || input.len() < 2 * order {
        return Err(SignalError::InvalidArgument(format!(
            "{} samples are not enough for the order {}",
            input.len(),
            order
        )));
    }

    let (regressor, target) = moving_average_regression(input, output, order);
    let n = target.len();

    // Initialize with standard least squares
    let mut parameters = solve_least_squares(&regressor, &target)?;
    let mut weights = Array1::ones(n);
    let mut robust_scale = estimate_robust_scale(&target, &regressor, &parameters)?;

    let mut converged = false;
    let mut iteration = 0;

    // Iteratively reweighted least squares
    while iteration < 200 && !converged {
        let residuals = &target - &regressor.dot(&parameters);

        // Update weights using Huber function
        update_huber_weights(
            &residuals,
            robust_scale,
            config.huber_threshold,
            &mut weights,
        );

        // Weighted least squares
        let new_parameters = solve_weighted_least_squares(&regressor, &target, &weights)?;

        // Check convergence
        let diff = &new_parameters - &parameters;
        let diff_norm = (diff.mapv(|x| x * x).sum()).sqrt();
        let params_norm = (parameters.mapv(|x| x * x).sum()).sqrt();
        converged = diff_norm <= 1e-10 * params_norm;

        parameters = new_parameters;
        robust_scale = estimate_robust_scale(&target, &regressor, &parameters)?;
        iteration += 1;
    }

    // Calculate final residuals and detect outliers
    let residuals = &target - &regressor.dot(&parameters);
    let largest = target.iter().fold(0.0, |m: f64, y| m.max(y.abs()));
    // Rounding errors are not outliers, even if the other samples are fitted exactly
    let scale = robust_scale.max(1e-13 * largest);
    let outlier_indices = detect_outliers(&residuals, scale, config.outlier_threshold)
        .into_iter()
        .map(|i| i + order - 1)
        .collect();
    let fit_percentage = calculate_robust_fit(&target, &regressor, &parameters);

    Ok(RobustSysIdResult {
        parameters,
        fit_percentage,
        robust_residuals: residuals,
        outlier_indices,
        robust_scale,
        breakdown_point: config.breakdown_point,
        iterations: iteration,
        converged,
    })
}

/// Fault-tolerant system identification with automatic outlier rejection
///
/// This function performs system identification while automatically detecting
/// and rejecting outliers, faults, and measurement errors.
#[allow(dead_code)]
pub fn fault_tolerant_identification(
    input: &Array1<f64>,
    output: &Array1<f64>,
    order: usize,
    config: &RobustEstimationConfig,
) -> SignalResult<RobustSysIdResult> {
    if !config.enable_fault_detection {
        return robust_least_squares(input, output, order, config);
    }

    // Phase 1: Initial robust estimation
    let initial_result = robust_least_squares(input, output, order, config)?;

    let (regressor, target) = moving_average_regression(input, output, order);
    let n = target.len();

    // Phase 2: Fault detection using residual analysis
    let mut outlier_mask = vec![false; n];
    for &idx in &initial_result.outlier_indices {
        outlier_mask[idx + 1 - order] = true;
    }

    // Phase 3: Re-estimation without outliers
    let clean_indices: Vec<usize> = (0..n).filter(|&i| !outlier_mask[i]).collect();

    if clean_indices.len() < order {
        return Ok(initial_result); // Not enough clean data, return initial result
    }

    // Build clean regression matrix
    let mut clean_regressor = Array2::zeros((clean_indices.len(), order));
    let mut clean_target = Array1::zeros(clean_indices.len());

    for (i, &clean_idx) in clean_indices.iter().enumerate() {
        clean_target[i] = target[clean_idx];
        for j in 0..order {
            clean_regressor[[i, j]] = regressor[[clean_idx, j]];
        }
    }

    // Final robust estimation on clean data
    let final_parameters = solve_least_squares(&clean_regressor, &clean_target)?;
    let final_residuals = &target - &regressor.dot(&final_parameters);
    let final_scale = estimate_robust_scale(&target, &regressor, &final_parameters)?;
    let final_fit = calculate_robust_fit(&target, &regressor, &final_parameters);

    Ok(RobustSysIdResult {
        parameters: final_parameters,
        fit_percentage: final_fit,
        robust_residuals: final_residuals,
        outlier_indices: initial_result.outlier_indices,
        robust_scale: final_scale,
        breakdown_point: config.breakdown_point,
        iterations: initial_result.iterations + 1,
        converged: true,
    })
}

/// Adaptive robust system identification that automatically selects the best method
#[allow(dead_code)]
pub fn adaptive_robust_identification(
    input: &Array1<f64>,
    output: &Array1<f64>,
    order: usize,
) -> SignalResult<RobustSysIdResult> {
    // Try different robust methods and select the best one
    let mut best_result: Option<RobustSysIdResult> = None;

    let methods = vec![
        RobustEstimationConfig {
            huber_threshold: 1.345,
            ..Default::default()
        },
        RobustEstimationConfig {
            huber_threshold: 2.0,
            lts_fraction: 0.75,
            ..Default::default()
        },
        RobustEstimationConfig {
            huber_threshold: 1.0,
            lts_fraction: 0.8,
            enable_fault_detection: true,
            ..Default::default()
        },
    ];

    for config in methods {
        if let Ok(result) = fault_tolerant_identification(input, output, order, &config) {
            if best_result
                .as_ref()
                .map_or(true, |best| result.fit_percentage > best.fit_percentage)
            {
                best_result = Some(result);
            }
        }
    }

    best_result
        .ok_or_else(|| SignalError::ComputationError("All robust methods failed".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLANTED: [f64; 3] = [0.8, -0.5, 0.3];

    fn data(noise: f64) -> (Array1<f64>, Array1<f64>) {
        let mut state = 4711_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        };
        let input = Array1::from_shape_fn(120, |_| next());
        let output = Array1::from_shape_fn(120, |t| {
            let clean: f64 = (0..3.min(t + 1)).map(|j| PLANTED[j] * input[t - j]).sum();
            let fault = if t % 17 == 5 { 4.0 } else { 0.0 };
            clean + noise * next() + fault
        });
        (input, output)
    }

    #[test]
    fn faults_do_not_disturb_the_estimate() {
        let (input, output) = data(0.0);
        let config = RobustEstimationConfig::default();
        let results = [
            robust_least_squares(&input, &output, 3, &config),
            fault_tolerant_identification(&input, &output, 3, &config),
            adaptive_robust_identification(&input, &output, 3),
        ];
        for result in results {
            let result = result.expect("estimate");
            for (found, planted) in result.parameters.iter().zip(PLANTED) {
                assert!((found - planted).abs() < 1e-9, "{:?}", result.parameters);
            }
            let faults: Vec<usize> = (0..120).filter(|t| t % 17 == 5).collect();
            assert_eq!(result.outlier_indices, faults);
            assert_eq!(result.robust_residuals.len(), 118);
        }
    }

    // statsmodels.api.0.7569196289665526, -0.4680409838901881, 0.32349599081834474(y, X, M=HuberT(1.345)).fit(tol=1e-14, maxiter=500)
    #[test]
    fn huber_estimate() {
        let (input, output) = data(0.2);
        let config = RobustEstimationConfig::default();
        let result = robust_least_squares(&input, &output, 3, &config).expect("estimate");
        assert!(result.converged);
        for (found, expected) in result.parameters.iter().zip([
            0.7569196289665526,
            -0.4680409838901881,
            0.32349599081834474,
        ]) {
            assert!((found - expected).abs() < 1e-8, "{:?}", result.parameters);
        }
        assert!((result.robust_scale - 0.07098822226991863).abs() < 1e-8);
    }

    #[test]
    fn unusable_arguments() {
        let x = Array1::zeros(10);
        let config = RobustEstimationConfig::default();
        assert!(robust_least_squares(&x, &x, 0, &config).is_err());
        assert!(fault_tolerant_identification(&x, &x, 11, &config).is_err());
        assert!(fault_tolerant_identification(&x, &Array1::zeros(9), 2, &config).is_err());
    }
}
