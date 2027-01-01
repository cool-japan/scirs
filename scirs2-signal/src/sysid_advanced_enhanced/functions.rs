//! Identification by several methods, and their combination

use crate::error::{SignalError, SignalResult};
use crate::prediction_error::{delayed, least_squares};
use crate::sysid_enhanced::core::{
    compute_condition_number, count_model_params, output_level, parameter_estimate, predictions,
    select_arx_orders, simulate_model, validate_model,
};
use crate::sysid_enhanced::{
    ComputationalDiagnostics, EnhancedSysIdConfig, EnhancedSysIdResult, IdentificationMethod,
    ParameterEstimate, SystemModel,
};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::validation::checkarray_finite;
use std::collections::HashMap;

use super::types::{
    AdvancedAdvancedMethod, AdvancedEnhancedSysIdConfig, AdvancedEnhancedSysIdResult,
    DistributionType, DiversityMetrics, EnsembleConfig, FusionMethod, ModelEnsemble,
    ModelSelectionCriteria, ParameterDistribution, ParameterUpdate, PerformanceMonitor,
    RealTimeConfig, RealTimeTracker, SelectionStrategy, SensitivityAnalysis, SpecializationDomain,
    StatisticalMoments, TradeOffAnalysis, UncertaintyAnalysis, UncertaintyConfig, WeightedModel,
};

/// Largest order of the models with past outputs
const MAX_ORDER: usize = 10;
/// Largest length of the impulse response of the Gaussian process model
const MAX_LENGTH: usize = 60;

/// System identification by several methods, and a combination of their models
///
/// The methods, all for linear systems with one input and one output, are
///
/// - `BayesianIdentification`: ARX model with the orders of the best information criterion and a normal prior
///   for the coefficients, whose variance maximizes the evidence (MacKay, Neural Computation 4, 415, 1992),
/// - `GaussianProcess` and `KernelMethods`: impulse response with the covariance `c λ^max(i, j)`; `c` and `λ`
///   maximize the marginal likelihood (Chen, Ohlsson and Ljung, Automatica 48, 1525, 2012),
/// - `SINDY`: sparse ARX model by sequentially thresholded least squares (Brunton, Proctor and Kutz, PNAS 113,
///   3932, 2016), with a library of the past outputs and inputs; the threshold minimizes the Bayesian
///   information criterion.
///
/// The other methods, among them all with neural networks, are not available and lead to an error, as does
/// `neural_config.enable_neural_models`.
///
/// Each method is first applied to the first three quarters of the data; the error of its predictions in the
/// rest gives `cv_fit` and the weight in the ensemble. The result has the models from all data.
/// `base_result` is the one with the lowest error. The models belong to the deviations of the output from
/// the level that it has for the input 0. Measures that are not computed are NaN.
///
/// # Arguments
///
/// * `input_signal` - System input signal
/// * `output_signal` - System output signal
/// * `config` - Advanced-enhanced configuration
///
/// # Returns
///
/// * Comprehensive system identification results
///
/// # Examples
///
/// ```
/// use scirs2_signal::sysid_advanced_enhanced::{advanced_enhanced_system_identification, AdvancedEnhancedSysIdConfig};
/// use scirs2_core::ndarray::Array1;
/// use std::f64::consts::PI;
///
///
/// // Generate system input/output data
/// let n = 1000;
/// let input: Array1<f64> = Array1::linspace(0.0, 10.0, n)
///     .mapv(|t| (2.0 * PI * 0.1 * t).sin());
///
/// // Simulate simple system: y[n] = 0.8*y[n-1] + 0.5*u[n-1]
/// let mut output = Array1::zeros(n);
/// for i in 1..n {
///     output[i] = 0.8 * output[i-1] + 0.5 * input[i-1];
/// }
///
/// let config = AdvancedEnhancedSysIdConfig::default();
/// let result = advanced_enhanced_system_identification(&input, &output, &config).expect("Operation failed");
///
/// assert!(result.base_result.validation.fit_percentage > 80.0);
/// assert!(result.model_ensemble.models.len() > 0);
/// ```
pub fn advanced_enhanced_system_identification(
    input_signal: &Array1<f64>,
    output_signal: &Array1<f64>,
    config: &AdvancedEnhancedSysIdConfig,
) -> SignalResult<AdvancedEnhancedSysIdResult> {
    let start_time = std::time::Instant::now();
    validate_identification_signals(input_signal, output_signal)?;
    if config.neural_config.enable_neural_models {
        return Err(not_available("Neural networks"));
    }
    if config.methods.is_empty() {
        return Err(SignalError::ValueError(
            "No identification method is given".to_string(),
        ));
    }
    let u = input_signal.to_vec();
    let level = output_level(&u, &output_signal.to_vec(), MAX_ORDER);
    let output = output_signal.mapv(|y| y - level);
    let y = output.to_vec();
    let n = y.len();
    let held = n - n / 4;

    let mut performance_monitor = PerformanceMonitor::new();
    let mut candidates = Vec::new();
    for &method in &config.methods {
        let method_start = std::time::Instant::now();
        let (test, _) = estimate(method, &u[..held], &y[..held])?;
        let predicted = predictions(&test, input_signal, &output)?;
        let error = mean_square((held..n).map(|t| y[t] - predicted[t]));
        let (model, parameters) = estimate(method, &u, &y)?;
        let predicted = predictions(&model, input_signal, &output)?;
        candidates.push(Candidate {
            complexity: count_model_params(&model),
            model,
            parameters,
            predicted,
            error,
        });
        let method_time = method_start.elapsed().as_secs_f64() * 1000.0;
        performance_monitor.record_method_time(method, method_time);
    }
    let best = candidates
        .iter()
        .min_by(|a, b| a.error.total_cmp(&b.error))
        .ok_or_else(|| SignalError::ComputationError("No model was estimated".to_string()))?;

    let ensemble_config = EnsembleConfig {
        max_models: 1,
        selection_strategy: SelectionStrategy::TopK,
        ..config.ensemble_config.clone()
    };
    let (model_ensemble, deviation) = build_model_ensemble(
        &candidates,
        &y,
        held,
        level,
        if config.ensemble_config.enable_ensemble {
            &config.ensemble_config
        } else {
            &ensemble_config
        },
    )?;
    let validation_start = std::time::Instant::now();
    let base_result = base_result(best, input_signal, &output, held)?;
    let validation_time = validation_start.elapsed().as_secs_f64() * 1000.0;

    let real_time_tracker = if config.real_time_config.enable_real_time {
        let (na, nb, nk) = select_arx_orders(&u, &y, MAX_ORDER);
        let order = na.max(nb + nk - 1);
        let mut tracker = RealTimeTracker::with_parameters(2 * order + 1);
        for (u, y) in u.iter().zip(&y) {
            tracker.update_with_new_data(*u, *y, &config.real_time_config)?;
        }
        tracker
    } else {
        RealTimeTracker::default()
    };
    let uncertainty_analysis = if config.uncertainty_config.enable_uncertainty {
        let noise = base_result.diagnostics.final_cost;
        quantify_uncertainty(
            best,
            &u,
            &y,
            &model_ensemble,
            (deviation * deviation + noise).sqrt(),
            deviation,
            &config.uncertainty_config,
        )?
    } else {
        UncertaintyAnalysis::default()
    };
    let total_time = start_time.elapsed().as_secs_f64() * 1000.0;
    let condition_number = base_result.diagnostics.condition_number;
    Ok(AdvancedEnhancedSysIdResult {
        base_result,
        model_ensemble,
        real_time_tracker,
        uncertainty_analysis,
        performance_metrics: performance_monitor.finalize(
            total_time,
            validation_time,
            condition_number,
        ),
        neural_models: None,
    })
}

/// Adapts the model of `tracker` to a new pair of samples
///
/// This is [`RealTimeTracker`]'s recursive least squares with `config.forgetting_factor`. A change of the system
/// is reported when an error as large as the one of the prediction has a probability below
/// `config.change_detection_threshold` for an unchanged system; the covariance then grows, so that the
/// parameters can follow.
pub fn advanced_enhanced_real_time_identification(
    new_input: f64,
    new_output: f64,
    tracker: &mut RealTimeTracker,
    config: &RealTimeConfig,
) -> SignalResult<ParameterUpdate> {
    tracker.update_with_new_data(new_input, new_output, config)
}

/// Model of one method
struct Candidate {
    model: SystemModel,
    parameters: ParameterEstimate,
    /// Number of coefficients
    complexity: usize,
    /// Predictions of the whole output one step ahead
    predicted: Array1<f64>,
    /// Mean square error of the predictions in the last quarter, from a model of the other data
    error: f64,
}

fn not_available(what: &str) -> SignalError {
    SignalError::NotImplemented(format!(
        "{what} are not available for system identification; use BayesianIdentification, GaussianProcess, \
         KernelMethods or SINDY"
    ))
}

fn mean_square(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0usize), |(s, c), v| (s + v * v, c + 1));
    sum / count.max(1) as f64
}

fn validate_identification_signals(input: &Array1<f64>, output: &Array1<f64>) -> SignalResult<()> {
    if input.len() != output.len() {
        return Err(SignalError::ValueError(
            "Input and output signals must have the same length".to_string(),
        ));
    }
    if input.len() < 20 {
        return Err(SignalError::ValueError(
            "Signals must have at least 20 samples for identification".to_string(),
        ));
    }
    checkarray_finite(input, "input").map_err(|e| SignalError::ComputationError(e.to_string()))?;
    checkarray_finite(output, "output")
        .map_err(|e| SignalError::ComputationError(e.to_string()))?;
    Ok(())
}

fn estimate(
    method: AdvancedAdvancedMethod,
    u: &[f64],
    y: &[f64],
) -> SignalResult<(SystemModel, ParameterEstimate)> {
    match method {
        AdvancedAdvancedMethod::BayesianIdentification => bayesian_arx(u, y),
        AdvancedAdvancedMethod::GaussianProcess | AdvancedAdvancedMethod::KernelMethods => {
            kernel_impulse_response(u, y)
        }
        AdvancedAdvancedMethod::SINDY => sparse_arx(u, y),
        AdvancedAdvancedMethod::DeepNeuralNetwork | AdvancedAdvancedMethod::PhysicsInformedNN => {
            Err(not_available("Neural networks"))
        }
        AdvancedAdvancedMethod::ReinforcementLearning => {
            Err(not_available("Methods of reinforcement learning"))
        }
        AdvancedAdvancedMethod::MultiFidelity => Err(not_available("Multi-fidelity methods")),
        AdvancedAdvancedMethod::EvolutionaryOptimization => {
            Err(not_available("Evolutionary methods"))
        }
    }
}

fn arx(theta: &[f64], na: usize, delay: usize) -> SystemModel {
    SystemModel::ARX {
        a: Array1::from([&[1.0], &theta[..na]].concat()),
        b: Array1::from(theta[na..].to_vec()),
        delay,
    }
}

/// Columns of the regression for an ARX model, from the sample `first` on
fn regressors(
    u: &[f64],
    y: &[f64],
    (na, nb, nk): (usize, usize, usize),
    first: usize,
) -> Vec<Vec<f64>> {
    let outputs = (1..=na).map(|k| delayed(y, k, -1.0)[first..].to_vec());
    let inputs = (0..nb).map(|k| delayed(u, nk + k, 1.0)[first..].to_vec());
    outputs.chain(inputs).collect()
}

fn residuals(columns: &[Vec<f64>], theta: &[f64], y: &[f64]) -> Vec<f64> {
    (0..y.len())
        .map(|t| {
            y[t] - columns
                .iter()
                .zip(theta)
                .map(|(c, p)| p * c[t])
                .sum::<f64>()
        })
        .collect()
}

fn squares(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum()
}

fn bayesian_arx(u: &[f64], y: &[f64]) -> SignalResult<(SystemModel, ParameterEstimate)> {
    let orders = select_arx_orders(u, y, MAX_ORDER);
    let (na, nb, nk) = orders;
    let first = na.max(nb + nk - 1);
    let count = na + nb;
    let samples = y.len() - first;
    let mut columns = regressors(u, y, orders, first);
    // One variance for all coefficients needs regressors of the same size
    let sizes: Vec<f64> = columns
        .iter()
        .map(|c| (squares(c) / samples as f64).sqrt().max(f64::MIN_POSITIVE))
        .collect();
    for (k, (column, size)) in columns.iter_mut().zip(&sizes).enumerate() {
        column.iter_mut().for_each(|x| *x /= size);
        column.resize(samples + count, 0.0);
        column[samples + k] = 0.0;
    }
    let mut target = y[first..].to_vec();
    target.resize(samples + count, 0.0);
    let floor = 1e-24 * squares(y) / y.len() as f64 + f64::MIN_POSITIVE;
    // Ratio of the variances of the noise and of the prior
    let mut ratio = 1e-6;
    let mut solve = |ratio: f64| {
        for (k, column) in columns.iter_mut().enumerate() {
            column[samples + k] = f64::sqrt(ratio);
        }
        let (theta, inverse) = least_squares(&columns, &target);
        let rest = squares(&residuals(&columns, &theta, &target)[..samples]);
        (theta, inverse, rest)
    };
    for _ in 0..200 {
        let (theta, inverse, rest) = solve(ratio);
        // Number of coefficients that the data determine
        let effective = count as f64 - ratio * inverse.diag().sum();
        let noise = (rest / (samples as f64 - effective)).max(floor);
        let prior = squares(&theta) / effective.max(1e-3);
        let next = (noise / prior.max(floor)).clamp(1e-20, 1e12);
        let done = (next / ratio).ln().abs() < 1e-8;
        ratio = next;
        if done {
            break;
        }
    }
    let (theta, inverse, rest) = solve(ratio);
    let effective = count as f64 - ratio * inverse.diag().sum();
    let noise = rest / (samples as f64 - effective);
    let theta: Vec<f64> = theta.iter().zip(&sizes).map(|(t, s)| t / s).collect();
    let covariance = Array2::from_shape_fn((count, count), |(i, j)| {
        noise * inverse[[i, j]] / (sizes[i] * sizes[j])
    });
    Ok((arx(&theta, na, nk), parameter_estimate(theta, covariance)))
}

fn sparse_arx(u: &[f64], y: &[f64]) -> SignalResult<(SystemModel, ParameterEstimate)> {
    let order = (y.len() / 10).clamp(1, 5);
    let columns = regressors(u, y, (order, order, 1), order);
    let target = &y[order..];
    let samples = target.len() as f64;
    let size = |x: &[f64]| (squares(x) / x.len() as f64).sqrt();
    let scale = size(target).max(f64::MIN_POSITIVE);
    let sizes: Vec<f64> = columns.iter().map(|c| size(c)).collect();
    let mut best: Option<(f64, Vec<usize>, Vec<f64>, Array2<f64>)> = None;
    for threshold in [
        0.0, 1e-4, 1e-3, 3e-3, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5,
    ] {
        let mut active: Vec<usize> = (0..columns.len()).collect();
        loop {
            let used: Vec<Vec<f64>> = active.iter().map(|&k| columns[k].clone()).collect();
            let (theta, inverse) = least_squares(&used, target);
            // The size of a term is the one of its contribution to the output
            let kept: Vec<usize> = active
                .iter()
                .zip(&theta)
                .filter(|(&k, t)| **t != 0.0 && (*t * sizes[k]).abs() >= threshold * scale)
                .map(|(&k, _)| k)
                .collect();
            if kept.is_empty() {
                break;
            }
            if kept.len() < active.len() {
                active = kept;
                continue;
            }
            let loss = squares(&residuals(&used, &theta, target)) / samples;
            let loss = loss.max(1e-24 * scale * scale);
            let value = samples * loss.ln() + active.len() as f64 * samples.ln();
            if best.as_ref().map_or(true, |b| value < b.0) {
                let degrees = (samples - active.len() as f64).max(1.0);
                best = Some((value, active, theta, inverse * (loss * samples / degrees)));
            }
            break;
        }
    }
    let Some((_, active, values, inverse)) = best else {
        return Err(SignalError::ComputationError(
            "The output does not depend on past samples".to_string(),
        ));
    };
    let mut theta = vec![0.0; 2 * order];
    let mut covariance = Array2::zeros((2 * order, 2 * order));
    for (i, &row) in active.iter().enumerate() {
        theta[row] = values[i];
        for (j, &column) in active.iter().enumerate() {
            covariance[[row, column]] = inverse[[i, j]];
        }
    }
    Ok((arx(&theta, order, 1), parameter_estimate(theta, covariance)))
}

/// Lower triangular `L` with `L L^T = matrix`, or `None` for a matrix that is not positive definite
fn cholesky(matrix: &Array2<f64>) -> Option<Array2<f64>> {
    let n = matrix.nrows();
    let mut lower = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[[i, k]] * lower[[j, k]]).sum();
            let rest = matrix[[i, j]] - sum;
            lower[[i, j]] = match i == j {
                true if rest > 0.0 => rest.sqrt(),
                true => return None,
                false => rest / lower[[j, j]],
            };
        }
    }
    Some(lower)
}

fn kernel_impulse_response(u: &[f64], y: &[f64]) -> SignalResult<(SystemModel, ParameterEstimate)> {
    let length = MAX_LENGTH.min(y.len() / 3);
    let columns = regressors(u, y, (0, length, 1), length);
    let target = &y[length..];
    let samples = target.len() as f64;
    let size = squares(u) / u.len() as f64;
    let power = squares(target);
    if !(size > 0.0 && power > 0.0) {
        return Err(SignalError::ValueError(
            "An impulse response needs an input and an output that are not 0".to_string(),
        ));
    }
    let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let gram = Array2::from_shape_fn((length, length), |(i, j)| product(&columns[i], &columns[j]));
    let right: Array1<f64> = columns.iter().map(|c| product(c, target)).collect();
    // For the decay `l` and the ratio `r` of the variances of the prior and of the noise:
    // value to be minimized, variance of the noise, mean and covariance of the coefficients
    let posterior = |decay: f64, ratio: f64| {
        let kernel = Array2::from_shape_fn((length, length), |(i, j)| decay.powi(i.max(j) as i32));
        let root = cholesky(&kernel)? * ratio.sqrt();
        let mut inner = root.t().dot(&gram).dot(&root);
        inner.diag_mut().mapv_inplace(|x| x + 1.0);
        let factor = cholesky(&inner)?;
        // Solution of `L w = R^T Phi^T y` and inverse of `L`
        let mut inverse = Array2::<f64>::zeros((length, length));
        for column in 0..length {
            for i in column..length {
                let sum: f64 = (column..i)
                    .map(|k| factor[[i, k]] * inverse[[k, column]])
                    .sum();
                let unit = if i == column { 1.0 } else { 0.0 };
                inverse[[i, column]] = (unit - sum) / factor[[i, i]];
            }
        }
        let whitened = inverse.dot(&root.t().dot(&right));
        let weights = inverse.t().dot(&whitened);
        let mean = root.dot(&weights).to_vec();
        // As a sum, without cancellation: the penalized squares
        let rest = squares(&residuals(&columns, &mean, target)) + weights.dot(&weights);
        let determinant: f64 = factor.diag().iter().map(|d| 2.0 * d.ln()).sum();
        let value = samples * rest.ln() + determinant;
        let map = inverse.dot(&root.t());
        Some((value, rest / samples, mean, map.t().dot(&map)))
    };
    let mut best = (f64::INFINITY, 0.8_f64, 0.0_f64);
    let mut search = |decays: Vec<f64>, exponents: Vec<f64>, best: &mut (f64, f64, f64)| {
        for &decay in &decays {
            for &exponent in &exponents {
                if let Some((value, ..)) = posterior(decay, 10f64.powf(exponent) / size) {
                    if value < best.0 {
                        *best = (value, decay, exponent);
                    }
                }
            }
        }
    };
    let decays = vec![
        0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995,
    ];
    search(decays, (-4..=10).map(f64::from).collect(), &mut best);
    let mut step = 0.5;
    for _ in 0..8 {
        let (_, decay, exponent) = best;
        // Steps of the decay relative to its distance from 1
        let decays =
            [step, 0.0, -step].map(|s: f64| (1.0 - (1.0 - decay) * (1.0 + s * 0.8)).max(0.01));
        let exponents = [-step, 0.0, step].map(|s| exponent + s);
        search(decays.to_vec(), exponents.to_vec(), &mut best);
        step *= 0.6;
    }
    let Some((_, noise, mean, covariance)) = posterior(best.1, 10f64.powf(best.2) / size) else {
        return Err(SignalError::ComputationError(
            "No covariance function fits the impulse response".to_string(),
        ));
    };
    Ok((
        arx(&mean, 0, 1),
        parameter_estimate(mean, covariance * noise),
    ))
}

/// Selects and combines the models; the second value is the root mean square deviation of their predictions
fn build_model_ensemble(
    candidates: &[Candidate],
    y: &[f64],
    held: usize,
    level: f64,
    config: &EnsembleConfig,
) -> SignalResult<(ModelEnsemble, f64)> {
    let mut order: Vec<&Candidate> = candidates.iter().collect();
    order.sort_by(|a, b| a.error.total_cmp(&b.error));
    // No other model has a lower error with as few coefficients
    let frontier = |order: &[&Candidate]| -> Vec<usize> {
        (0..order.len())
            .filter(|&i| {
                order[..i]
                    .iter()
                    .all(|c| c.complexity > order[i].complexity)
            })
            .collect()
    };
    match config.selection_strategy {
        SelectionStrategy::TopK => {}
        SelectionStrategy::Pareto => {
            order = frontier(&order).into_iter().map(|i| order[i]).collect();
        }
        other => {
            return Err(SignalError::NotImplemented(format!(
                "Selection of models by {other:?}; use TopK or Pareto"
            )))
        }
    }
    order.truncate(config.max_models.max(1));
    let floor = 1e-24 * squares(y) / y.len() as f64 + f64::MIN_POSITIVE;
    let mut weights: Vec<f64> = match config.fusion_method {
        FusionMethod::Averaging => vec![1.0; order.len()],
        // Optimal for independent errors (Bates and Granger, 1969)
        FusionMethod::WeightedAveraging => order.iter().map(|c| 1.0 / (c.error + floor)).collect(),
        other => {
            return Err(SignalError::NotImplemented(format!(
                "Combination of models by {other:?}; use Averaging or WeightedAveraging"
            )))
        }
    };
    let total: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);

    let mut mean = Array1::<f64>::zeros(y.len());
    for (candidate, weight) in order.iter().zip(&weights) {
        mean.scaled_add(*weight, &candidate.predicted);
    }
    let spread: f64 = order
        .iter()
        .zip(&weights)
        .map(|(c, w)| w * mean_square((&c.predicted - &mean).into_iter()))
        .sum();
    let deviation = spread.sqrt();
    let average = y.iter().sum::<f64>() / y.len() as f64;
    let variance = mean_square(y.iter().map(|y| y - average)).max(f64::MIN_POSITIVE);
    let complexities: std::collections::HashSet<usize> =
        order.iter().map(|c| c.complexity).collect();
    let error = mean_square((0..y.len()).map(|t| y[t] - mean[t]));
    let single: f64 = order
        .iter()
        .zip(&weights)
        .map(|(c, w)| w * mean_square((0..y.len()).map(|t| y[t] - c.predicted[t])))
        .sum();

    // Relative distance of the impulse responses from their mean
    let mut pulse = Array1::zeros(MAX_LENGTH);
    pulse[0] = 1.0;
    let responses: Vec<Array1<f64>> = order
        .iter()
        .map(|c| simulate_model(&c.model, &pulse))
        .collect::<SignalResult<_>>()?;
    let mut center = Array1::<f64>::zeros(MAX_LENGTH);
    for response in &responses {
        center.scaled_add(1.0 / responses.len() as f64, response);
    }
    let distance: f64 = responses
        .iter()
        .map(|r| squares(&(r - &center).to_vec()))
        .sum();
    let norm = squares(&center.to_vec()) * responses.len() as f64;

    let mut scores = HashMap::new();
    for (i, candidate) in order.iter().enumerate() {
        scores.insert(format!("model_{i}_validation_mse"), candidate.error);
        scores.insert(format!("model_{i}_parameters"), candidate.complexity as f64);
    }
    let output_variance = {
        let held = &y[held..];
        let average = held.iter().sum::<f64>() / held.len() as f64;
        mean_square(held.iter().map(|y| y - average)).max(f64::MIN_POSITIVE)
    };
    let ensemble = ModelEnsemble {
        models: order
            .iter()
            .zip(&weights)
            .map(|(c, weight)| WeightedModel {
                model: c.model.clone(),
                weight: *weight,
                // Share of the variance of the held-out output that is predicted
                local_confidence: (1.0 - c.error / output_variance).max(0.0),
                complexity_score: c.complexity as f64 / y.len() as f64,
                specialization_domain: SpecializationDomain::default(),
            })
            .collect(),
        ensemble_prediction: mean.mapv(|p| p + level),
        selection_criteria: ModelSelectionCriteria {
            multi_objective_scores: scores,
            pareto_frontier: frontier(&order),
            trade_off_analysis: TradeOffAnalysis {
                accuracy_vs_complexity: f64::NAN,
                interpretability_vs_performance: f64::NAN,
                robustness_vs_sensitivity: f64::NAN,
                computational_efficiency: f64::NAN,
            },
        },
        diversity_metrics: DiversityMetrics {
            prediction_diversity: spread / variance,
            structural_diversity: complexities.len() as f64 / order.len() as f64,
            parameter_diversity: (distance / norm.max(f64::MIN_POSITIVE)).sqrt(),
            ensemble_strength: 1.0 - error / single.max(f64::MIN_POSITIVE),
        },
    };
    Ok((ensemble, deviation))
}

fn base_result(
    best: &Candidate,
    input: &Array1<f64>,
    output: &Array1<f64>,
    held: usize,
) -> SignalResult<EnhancedSysIdResult> {
    let config = EnhancedSysIdConfig {
        cv_folds: None,
        ..EnhancedSysIdConfig::default()
    };
    let mut validation = validate_model(&best.model, input, output, &config)?;
    let rest: Vec<f64> = output.iter().skip(held).copied().collect();
    let average = rest.iter().sum::<f64>() / rest.len() as f64;
    let variance = mean_square(rest.iter().map(|y| y - average));
    validation.cv_fit = (variance > 0.0).then(|| 100.0 * (1.0 - (best.error / variance).sqrt()));
    // The predictions of the first samples lack the samples before them
    let first = match &best.model {
        SystemModel::ARX { a, b, delay } => (a.len() - 1).max(b.len() + delay - 1),
        _ => 0,
    };
    let cost = mean_square((first..output.len()).map(|t| output[t] - best.predicted[t]));
    Ok(EnhancedSysIdResult {
        model: best.model.clone(),
        parameters: best.parameters.clone(),
        validation,
        method: IdentificationMethod::PEM,
        diagnostics: ComputationalDiagnostics {
            iterations: 1,
            converged: true,
            final_cost: cost,
            condition_number: compute_condition_number(&best.parameters),
            computation_time: 1,
        },
    })
}

/// Distributions of the coefficients of the best model and 95 % intervals of the predictions
fn quantify_uncertainty(
    best: &Candidate,
    u: &[f64],
    y: &[f64],
    ensemble: &ModelEnsemble,
    deviation: f64,
    model_deviation: f64,
    config: &UncertaintyConfig,
) -> SignalResult<UncertaintyAnalysis> {
    let normal = statrs::distribution::Normal::new(0.0, 1.0)
        .map_err(|e| SignalError::ComputationError(e.to_string()))?;
    let quantile = |level: f64| -> SignalResult<f64> {
        if level > 0.0 && level < 1.0 {
            use statrs::distribution::ContinuousCDF;
            Ok(normal.inverse_cdf(0.5 + 0.5 * level))
        } else {
            Err(SignalError::ValueError(format!(
                "The confidence level {level} is not between 0 and 1"
            )))
        }
    };
    let (values, errors) = (&best.parameters.values, &best.parameters.std_errors);
    let posterior_distributions = values
        .iter()
        .zip(errors)
        .enumerate()
        .map(|(parameter_index, (&mean, &error))| {
            let intervals = config.confidence_levels.iter().map(|&level| {
                let half = quantile(level)? * error;
                Ok((level, mean - half, mean + half))
            });
            Ok(ParameterDistribution {
                parameter_index,
                distribution_type: DistributionType::Gaussian {
                    mean,
                    variance: error * error,
                },
                moments: StatisticalMoments {
                    mean,
                    variance: error * error,
                    skewness: 0.0,
                    kurtosis: 3.0,
                },
                confidence_intervals: intervals.collect::<SignalResult<_>>()?,
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;
    let half = quantile(0.95)? * deviation;
    let prediction = &ensemble.ensemble_prediction;
    let prediction_intervals = Array2::from_shape_fn((prediction.len(), 2), |(t, side)| {
        prediction[t] + if side == 0 { -half } else { half }
    });
    let sensitivity_analysis = match &best.model {
        SystemModel::ARX { a, b, delay } if config.sensitivity_analysis => {
            // Root mean square of the derivatives of the predictions
            let columns = regressors(u, y, (a.len() - 1, b.len(), *delay), 0);
            let sizes: Vec<f64> = columns
                .iter()
                .map(|c| (squares(c) / c.len() as f64).sqrt())
                .collect();
            let mut order: Vec<usize> = (0..values.len()).collect();
            let effect = |k: usize| (values[k] * sizes[k]).abs();
            order.sort_by(|&i, &j| effect(j).total_cmp(&effect(i)));
            SensitivityAnalysis {
                sensitivity_matrix: Array2::from_shape_fn((1, sizes.len()), |(_, k)| sizes[k]),
                influential_parameters: order,
                robustness_measures: values
                    .iter()
                    .zip(errors)
                    .map(|(v, e)| if *v == 0.0 { 0.0 } else { (v / e).abs() })
                    .collect(),
            }
        }
        _ => SensitivityAnalysis::default(),
    };
    Ok(UncertaintyAnalysis {
        posterior_distributions,
        model_uncertainty: model_deviation,
        prediction_intervals,
        sensitivity_analysis,
    })
}
