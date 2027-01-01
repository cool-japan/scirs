//! Core system identification algorithms
//!
//! This module contains the main enhanced system identification function and
//! core algorithms for different model structures.

use super::types::*;
use crate::error::{SignalError, SignalResult};
use crate::lti::StateSpace;
use crate::prediction_error::{
    delayed, fit_polynomial_model, least_squares, rational, Fit, Orders, Polynomials,
};
use scirs2_core::ndarray::{Array1, Array2, Axis};
use scirs2_core::validation::checkshape;
use statrs::statistics::Statistics;

/// Result of the functions `identify_*`: model, coefficients, iterations, convergence and mean square error
pub type Identified = (SystemModel, ParameterEstimate, usize, bool, f64);

/// Two-sided 95 % point of the normal distribution
const Z95: f64 = 1.959_963_984_540_054;

/// Enhanced system identification with advanced features
///
/// This is the main entry point for enhanced system identification that provides
/// comprehensive model identification with validation, diagnostics, and advanced
/// preprocessing capabilities.
///
/// The model belongs to the deviations of the output from the level that it has for the input 0; this level is
/// estimated first. The orders are chosen with the Bayesian information criterion if `config.order_selection`
/// is set. With `config.outlier_detection`, outputs far from their prediction are treated as missing. The fit
/// is `100 (1 - |y - p| / |y - mean(y)|)` for the predictions `p` one step ahead. The estimation always
/// minimizes the errors of these predictions; the methods of `config.method` other than `PEM` and
/// `MaximumLikelihood` are not available here, and the field `method` of the result says what was used.
///
/// # Arguments
///
/// * `input` - Input signal data
/// * `output` - Output signal data
/// * `config` - Identification configuration parameters
///
/// # Returns
///
/// * Enhanced identification result with model, validation metrics, and diagnostics
///
/// # Errors
///
/// Returns errors for:
/// - Input/output dimension mismatches
/// - Insufficient data length
/// - Invalid configuration parameters
/// - Non-finite input values
/// - Numerical computation failures
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::sysid_enhanced::{enhanced_system_identification, EnhancedSysIdConfig};
///
/// // Generate example data
/// let input = Array1::from_vec((0..100).map(|i| (i as f64 * 0.1).sin()).collect());
/// let output = Array1::from_vec((0..100).map(|i| (i as f64 * 0.1 + 0.1).sin()).collect());
///
/// // Use default configuration
/// let config = EnhancedSysIdConfig::default();
///
/// // Perform identification
/// let result = enhanced_system_identification(&input, &output, &config)?;
///
/// println!("Identified model with fit: {:.2}%", result.validation.fit_percentage);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn enhanced_system_identification(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<EnhancedSysIdResult> {
    let start_time = std::time::Instant::now();
    validate_input_data(input, output, config)?;

    let mut level = output_level(&input.to_vec(), &output.to_vec(), config.max_order);
    let mut processed = output.mapv(|y| y - level);
    let orders = select_orders(input, &processed, config)?;
    let (mut model, mut parameters, mut iterations, mut converged, mut cost) =
        identify(input, &processed, config, &orders)?;
    if config.outlier_detection {
        // Outputs far from their prediction are replaced by it, as if they were missing. The level and the
        // orders are estimated again without them.
        for _ in 0..100 {
            let predicted = predictions(&model, input, &processed)?;
            let measured = output.mapv(|y| y - level);
            let limit = 4.0 * scale(&(&measured - &predicted).to_vec());
            let floor = 1e-10 * measured.iter().fold(0.0, |m: f64, y| m.max(y.abs()));
            let clean: Array1<f64> = measured
                .iter()
                .zip(&predicted)
                .map(|(y, p)| {
                    if (y - p).abs() > limit.max(floor) {
                        *p
                    } else {
                        *y
                    }
                })
                .collect();
            let raw = clean.mapv(|y| y + level);
            level = output_level(&input.to_vec(), &raw.to_vec(), config.max_order);
            let clean = raw.mapv(|y| y - level);
            let change = (&clean - &processed)
                .iter()
                .fold(0.0, |m: f64, d| m.max(d.abs()));
            processed = clean;
            if change <= floor {
                break;
            }
            let orders = select_orders(input, &processed, config)?;
            (model, parameters, iterations, converged, cost) =
                identify(input, &processed, config, &orders)?;
        }
    }

    let validation = validate_model(&model, input, &processed, config)?;
    let diagnostics = ComputationalDiagnostics {
        iterations,
        converged,
        final_cost: cost,
        condition_number: compute_condition_number(&parameters),
        // Milliseconds, rounded up
        computation_time: start_time.elapsed().as_micros() / 1000 + 1,
    };

    Ok(EnhancedSysIdResult {
        model,
        parameters,
        validation,
        method: select_optimal_method(input, output, config)?,
        diagnostics,
    })
}

/// Output that belongs to the input 0, from an ARX model with a constant term
///
/// Subtracting the means instead would leave an error of the order `1 / n` in the model.
pub(crate) fn output_level(u: &[f64], y: &[f64], max_order: usize) -> f64 {
    let order = max_order.min(y.len() / 10).max(1);
    // With too high orders, columns depend on each other, and the last ones are dropped. Without the constant,
    // a pole at 1 would take its place.
    let mut columns = vec![vec![1.0; y.len() - order]];
    columns.extend((1..=order).map(|k| delayed(y, k, -1.0)[order..].to_vec()));
    columns.extend((0..=order).map(|k| delayed(u, k, 1.0)[order..].to_vec()));
    let (theta, _) = least_squares(&columns, &y[order..]);
    let gain = 1.0 + theta[1..=order].iter().sum::<f64>();
    let size = 1.0 + theta[1..=order].iter().map(|a| a.abs()).sum::<f64>();
    let largest = y.iter().fold(0.0, |m: f64, y| m.max(y.abs()));
    let level = theta[0] / gain;
    // An integrating system has no such level, and rounding errors are none
    if gain.abs() > 1e-6 * size && level.abs() > 1e-9 * largest && level.abs() < 1e3 * largest {
        level
    } else {
        0.0
    }
}

/// Median of the absolute values, in units of the standard deviation of normal numbers
fn scale(x: &[f64]) -> f64 {
    let mut sizes: Vec<f64> = x.iter().map(|x| x.abs()).collect();
    sizes.sort_by(f64::total_cmp);
    sizes
        .get(sizes.len() / 2)
        .map_or(0.0, |m| 1.482_602_218_505_602 * m)
}

/// Validate input data quality and configuration parameters
fn validate_input_data(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<()> {
    // Check dimensions match
    checkshape(input, &[output.len()], "input and output")?;

    // Check for finite values
    if !input.iter().all(|&x| x.is_finite()) {
        return Err(SignalError::ValueError(
            "Input contains non-finite values".to_string(),
        ));
    }
    if !output.iter().all(|&x| x.is_finite()) {
        return Err(SignalError::ValueError(
            "Output contains non-finite values".to_string(),
        ));
    }

    // Check minimum data length
    let n = input.len();
    let min_length = (config.max_order * 4).max(20);
    if n < min_length {
        return Err(SignalError::ValueError(format!(
            "Insufficient data: need at least {} samples, got {}",
            min_length, n
        )));
    }

    // Check signal variance
    let input_std = input.std(0.0);
    let output_std = output.std(0.0);

    if input_std < 1e-12 {
        return Err(SignalError::ValueError(
            "Input signal has negligible variance. System identification requires exciting input."
                .to_string(),
        ));
    }

    if output_std < 1e-12 {
        return Err(SignalError::ValueError(
            "Output signal has negligible variance. Cannot identify system parameters.".to_string(),
        ));
    }

    // Check configuration parameters
    if config.max_order == 0 {
        return Err(SignalError::ValueError(
            "max_order must be positive".to_string(),
        ));
    }

    if config.max_order > n / 4 {
        eprintln!(
            "Warning: max_order ({}) is large relative to data length ({}). Consider reducing.",
            config.max_order, n
        );
    }

    if config.tolerance <= 0.0 || config.tolerance > 1.0 {
        return Err(SignalError::ValueError(format!(
            "tolerance must be in (0, 1], got {}",
            config.tolerance
        )));
    }

    if config.forgetting_factor <= 0.0 || config.forgetting_factor > 1.0 {
        return Err(SignalError::ValueError(format!(
            "forgetting_factor must be in (0, 1], got {}",
            config.forgetting_factor
        )));
    }

    Ok(())
}

/// Remove the mean from a signal.
fn remove_signal_mean(signal: &Array1<f64>) -> Array1<f64> {
    let n = signal.len();
    if n == 0 {
        return signal.clone();
    }
    let mean = signal.iter().sum::<f64>() / n as f64;
    signal.mapv(|x| x - mean)
}

/// Remove the best-fit linear trend from a signal using ordinary least squares.
///
/// Computes a linear fit `y = a*t + b` over sample indices and subtracts it.
fn detrend_signal(signal: &Array1<f64>) -> Array1<f64> {
    let n = signal.len();
    if n < 2 {
        return signal.clone();
    }
    let n_f = n as f64;

    // Sum formulas for indices 0..n-1
    let sum_t = n_f * (n_f - 1.0) / 2.0;
    let sum_t2 = n_f * (n_f - 1.0) * (2.0 * n_f - 1.0) / 6.0;
    let sum_x: f64 = signal.iter().sum();
    let sum_tx: f64 = signal.iter().enumerate().map(|(i, &x)| i as f64 * x).sum();

    let denom = n_f * sum_t2 - sum_t * sum_t;
    if denom.abs() < 1e-15 {
        // Degenerate case — just return a copy
        return signal.clone();
    }

    let a = (n_f * sum_tx - sum_t * sum_x) / denom;
    let b = (sum_x - a * sum_t) / n_f;

    signal
        .iter()
        .enumerate()
        .map(|(i, &x)| x - (a * i as f64 + b))
        .collect::<Array1<f64>>()
}

/// Basic data preprocessing: mean removal followed by linear detrending.
///
/// Both the input (u) and output (y) signals are processed to remove constant
/// offsets and linear trends, which improves numerical conditioning in the
/// subsequent identification algorithms.
pub fn preprocess_data(
    input: &Array1<f64>,
    output: &Array1<f64>,
    _config: &EnhancedSysIdConfig,
) -> SignalResult<(Array1<f64>, Array1<f64>)> {
    // 1. Mean removal
    let input_zero_mean = remove_signal_mean(input);
    let output_zero_mean = remove_signal_mean(output);

    // 2. Linear detrending
    let processed_input = detrend_signal(&input_zero_mean);
    let processed_output = detrend_signal(&output_zero_mean);

    Ok((processed_input, processed_output))
}

/// Replaces outliers by values between their neighbours
///
/// Outliers are more than 1.5 interquartile ranges away from the quartiles of their signal. The length of the
/// signals does not change, because a model depends on the order of the samples in time.
pub fn robust_outlier_removal(
    input: &Array1<f64>,
    output: &Array1<f64>,
) -> SignalResult<(Array1<f64>, Array1<f64>)> {
    if input.is_empty() || output.is_empty() {
        return Err(SignalError::ValueError("The signals are empty".to_string()));
    }
    let clean = |x: &Array1<f64>| -> Array1<f64> {
        let (q1, q3) = (compute_quantile(x, 0.25), compute_quantile(x, 0.75));
        let range = 1.5 * (q3 - q1);
        let good: Vec<usize> = (0..x.len())
            .filter(|&i| x[i] >= q1 - range && x[i] <= q3 + range)
            .collect();
        Array1::from_shape_fn(x.len(), |i| {
            let right = good.partition_point(|&g| g < i);
            match (
                right.checked_sub(1).map(|l| good[l]),
                good.get(right).copied(),
            ) {
                (_, Some(r)) if r == i => x[i],
                (Some(l), Some(r)) => x[l] + (x[r] - x[l]) * (i - l) as f64 / (r - l) as f64,
                (Some(l), None) => x[l],
                (None, Some(r)) => x[r],
                (None, None) => x[i],
            }
        })
    };
    Ok((clean(input), clean(output)))
}

/// Estimate signal-to-noise ratio
pub fn estimate_signal_noise_ratio(input: &Array1<f64>, output: &Array1<f64>) -> SignalResult<f64> {
    // Simple SNR estimation using signal variance vs residual variance
    let output_var = output.var(0.0);

    // Estimate noise as high-frequency component (simple differencing)
    let mut noise_estimate = 0.0;
    for i in 1..output.len() {
        let diff = output[i] - output[i - 1];
        noise_estimate += diff * diff;
    }
    noise_estimate /= (output.len() - 1) as f64;

    if noise_estimate > 0.0 {
        Ok(10.0 * (output_var / noise_estimate).log10())
    } else {
        Ok(f64::INFINITY)
    }
}

/// Compute quantile for outlier detection
fn compute_quantile(data: &Array1<f64>, q: f64) -> f64 {
    let mut sorted_data: Vec<f64> = data.to_vec();
    sorted_data.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let index = (q * (sorted_data.len() - 1) as f64).round() as usize;
    sorted_data[index.min(sorted_data.len() - 1)]
}

/// Identification method used for the configuration
///
/// Every model structure is estimated by minimizing the errors of its predictions one step ahead. For normal
/// disturbances this is the maximum of the (conditional) likelihood.
pub fn select_optimal_method(
    _input: &Array1<f64>,
    _output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<IdentificationMethod> {
    Ok(match config.method {
        IdentificationMethod::MaximumLikelihood => IdentificationMethod::MaximumLikelihood,
        _ => IdentificationMethod::PEM,
    })
}

/// Orders up to `config.max_order` with the lowest Bayesian information criterion
///
/// ARX models are compared for all orders and delays from 1 to 3. For the other structures the delay of the
/// best ARX model is used; the orders start at 1 and increase as long as the criterion decreases.
pub fn enhanced_order_selection(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<ModelOrders> {
    if input.len() != output.len() || config.max_order == 0 {
        return Err(SignalError::ValueError(
            "Order selection needs signals of the same length and a positive max_order".to_string(),
        ));
    }
    let (u, y) = (input.to_vec(), output.to_vec());
    let (na, nb, nk) = select_arx_orders(&u, &y, config.max_order);
    let arx = Orders {
        na,
        nb,
        nk,
        ..Orders::default()
    };
    if config.model_structure == ModelStructure::ARX {
        return Ok(public(&arx));
    }
    let limit = config.max_order.min(y.len() / 20).max(1);
    let start = Orders {
        nk,
        ..all_orders(config.model_structure, 1)
    };
    let criterion = |orders: &Orders| -> Option<f64> {
        let fit = fit_polynomial_model(&y, &u, orders, config.max_iterations, 1e-6).ok()?;
        let power = y.iter().map(|y| y * y).sum::<f64>() / y.len() as f64;
        // Differences between errors at the level of rounding have no meaning
        let loss = fit.loss.max(1e-20 * power);
        let samples = fit.errors.len() as f64;
        let n = y.len() as f64;
        Some(n * loss.ln() + orders.parameters() as f64 * samples.ln())
    };
    let mut best = start;
    let mut lowest = criterion(&best).unwrap_or(f64::INFINITY);
    loop {
        let mut next: Option<(f64, Orders)> = None;
        // One more coefficient of a polynomial, or of both polynomials of the input
        for raise in [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [1, 1, 0, 0, 0],
            [0, 1, 0, 0, 1],
            [0, 0, 1, 1, 0],
        ] {
            let counts = [best.na, best.nb, best.nc, best.nd, best.nf];
            let free = counts
                .iter()
                .zip(raise)
                .all(|(c, r)| r == 0 || (*c > 0 && *c < limit));
            if !free {
                continue;
            }
            let orders = Orders {
                na: best.na + raise[0],
                nb: best.nb + raise[1],
                nc: best.nc + raise[2],
                nd: best.nd + raise[3],
                nf: best.nf + raise[4],
                nk,
            };
            if let Some(value) = criterion(&orders) {
                if value < next.as_ref().map_or(lowest, |n| n.0) {
                    next = Some((value, orders));
                }
            }
        }
        match next {
            Some((value, orders)) => (lowest, best) = (value, orders),
            None => break,
        }
    }
    Ok(public(&best))
}

/// Orders `(na, nb, nk)` of an ARX model
///
/// The sums of squares come from one matrix of scalar products by elimination, column after column.
pub(crate) fn select_arx_orders(u: &[f64], y: &[f64], max_order: usize) -> (usize, usize, usize) {
    const DELAYS: usize = 3;
    let n = y.len();
    let order = max_order.min(n.saturating_sub(DELAYS + 2) / 3).max(1);
    let first = order + DELAYS - 1;
    if n <= first + 2 {
        return (1, 1, 1);
    }
    // Columns: past outputs, past inputs, and the output itself
    let mut columns: Vec<Vec<f64>> = (1..=order)
        .map(|k| delayed(y, k, -1.0)[first..].to_vec())
        .collect();
    columns.extend((1..order + DELAYS).map(|k| delayed(u, k, 1.0)[first..].to_vec()));
    columns.push(y[first..].to_vec());
    let norm = |c: &[f64]| c.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norms: Vec<f64> = columns
        .iter()
        .map(|c| norm(c).max(f64::MIN_POSITIVE))
        .collect();
    let product = |i: usize, j: usize| {
        let pairs = columns[i].iter().zip(&columns[j]);
        pairs.map(|(a, b)| a * b).sum::<f64>() / (norms[i] * norms[j])
    };
    let gram = Array2::from_shape_fn((columns.len(), columns.len()), |(i, j)| product(i, j));
    let samples = (n - first) as f64;
    let last = columns.len() - 1;
    let mut best = (f64::INFINITY, (1, 1, 1));
    for delay in 1..=DELAYS {
        for na in 1..=order {
            let inputs = (0..order).map(|k| order + delay - 1 + k);
            let used: Vec<usize> = (0..na).chain(inputs).chain([last]).collect();
            let size = used.len();
            let mut rest = Array2::from_shape_fn((size, size), |(i, j)| gram[[used[i], used[j]]]);
            for k in 0..size - 1 {
                let pivot = rest[[k, k]];
                // A column that depends on the ones before it changes nothing
                if pivot > 1e-12 {
                    for i in k + 1..size {
                        let factor = rest[[i, k]] / pivot;
                        for j in k + 1..size {
                            rest[[i, j]] -= factor * rest[[k, j]];
                        }
                    }
                }
                if k >= na {
                    let nb = k + 1 - na;
                    let loss = rest[[size - 1, size - 1]].max(1e-12);
                    let value = samples * loss.ln() + (na + nb) as f64 * samples.ln();
                    if value < best.0 {
                        best = (value, (na, nb, delay));
                    }
                }
            }
        }
    }
    best.1
}

/// The polynomials of a model structure, all with the same order, and the delay 1
fn all_orders(structure: ModelStructure, order: usize) -> Orders {
    let of = |used: bool| if used { order } else { 0 };
    use ModelStructure::*;
    Orders {
        na: of(matches!(structure, ARX | ARMAX | NARX)),
        nb: order,
        nc: of(matches!(structure, ARMAX | BJ)),
        nd: of(matches!(structure, BJ)),
        nf: of(matches!(structure, OE | BJ | StateSpace)),
        nk: 1,
    }
}

fn public(orders: &Orders) -> ModelOrders {
    let Orders {
        na,
        nb,
        nc,
        nd,
        nf,
        nk,
    } = *orders;
    ModelOrders {
        na,
        nb,
        nc,
        nd,
        nf,
        nk,
    }
}

fn select_orders(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Orders> {
    if !config.order_selection {
        return Ok(all_orders(config.model_structure, config.max_order));
    }
    let ModelOrders {
        na,
        nb,
        nc,
        nd,
        nf,
        nk,
    } = enhanced_order_selection(input, output, config)?;
    Ok(Orders {
        na,
        nb,
        nc,
        nd,
        nf,
        nk,
    })
}

/// Condition number of the covariance matrix of the coefficients that are not fixed
pub fn compute_condition_number(parameters: &ParameterEstimate) -> f64 {
    covariance_condition_number(&parameters.covariance)
}

/// Ratio of the largest and the smallest eigenvalue, without rows that are 0
pub(super) fn covariance_condition_number(covariance: &Array2<f64>) -> f64 {
    let used: Vec<usize> = (0..covariance.nrows())
        .filter(|&i| covariance[[i, i]] > 0.0)
        .collect();
    if used.is_empty() {
        return f64::INFINITY;
    }
    let shape = (used.len(), used.len());
    let matrix = Array2::from_shape_fn(shape, |(i, j)| covariance[[used[i], used[j]]]);
    match scirs2_linalg::eigh(&matrix.view(), None) {
        Ok((values, _)) => {
            let (low, high) = values
                .iter()
                .fold((f64::INFINITY, 0.0_f64), |(l, h), v| (l.min(*v), h.max(*v)));
            if low > 0.0 {
                high / low
            } else {
                f64::INFINITY
            }
        }
        Err(_) => f64::INFINITY,
    }
}

/// Estimates a model with the given orders
fn identify(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
    orders: &Orders,
) -> SignalResult<Identified> {
    let (u, y) = (input.to_vec(), output.to_vec());
    let structure = config.model_structure;
    if structure == ModelStructure::NARX {
        return Err(SignalError::NotImplemented(
            "Nonlinear ARX models can not be identified, no variant of SystemModel can hold one; use ARX \
             for a linear model"
                .to_string(),
        ));
    }
    let fit = if structure == ModelStructure::ARX && config.regularization > 0.0 {
        ridge_arx(&u, &y, orders, config.regularization)?
    } else {
        fit_polynomial_model(
            &y,
            &u,
            orders,
            config.max_iterations,
            config.tolerance.min(1e-6),
        )?
    };
    let Polynomials { a, b, c, d, f, nk } = fit.model.clone();
    let delay = nk;
    let array = |x: Vec<f64>| Array1::from(x);
    let outcome = |model, parameters| (model, parameters, fit.iterations, fit.converged, fit.loss);
    let free = fit.model.parameters();
    let model = match structure {
        ModelStructure::ARX | ModelStructure::NARX => SystemModel::ARX {
            a: array(a),
            b: array(b),
            delay,
        },
        ModelStructure::ARMAX => SystemModel::ARMAX {
            a: array(a),
            b: array(b),
            c: array(c),
            delay,
        },
        ModelStructure::OE => SystemModel::OE {
            b: array(b),
            f: array(f),
            delay,
        },
        ModelStructure::BJ => SystemModel::BJ {
            b: array(b),
            c: array(c),
            d: array(d),
            f: array(f),
            delay,
        },
        ModelStructure::StateSpace => {
            let (ss, sources) = observer_form(&b, &f, delay);
            // Every entry of the matrices is a constant or, but for the sign, a coefficient
            let values: Vec<f64> = [&ss.a[..], &ss.b, &ss.c, &ss.d].concat();
            let covariance = Array2::from_shape_fn((values.len(), values.len()), |(i, j)| {
                match (sources[i], sources[j]) {
                    (Some((i, s)), Some((j, t))) => s * t * fit.covariance[[i, j]],
                    _ => 0.0,
                }
            });
            let parameters = parameter_estimate(values, covariance);
            return Ok(outcome(SystemModel::StateSpace(ss), parameters));
        }
    };
    Ok(outcome(
        model,
        parameter_estimate(free, fit.covariance.clone()),
    ))
}

pub(crate) fn parameter_estimate(values: Vec<f64>, covariance: Array2<f64>) -> ParameterEstimate {
    let std_errors = covariance.diag().mapv(|v| v.max(0.0).sqrt());
    let intervals = values.iter().zip(&std_errors);
    ParameterEstimate {
        confidence_intervals: intervals.map(|(v, s)| (v - Z95 * s, v + Z95 * s)).collect(),
        values: Array1::from(values),
        covariance,
        std_errors,
    }
}

/// ARX model with the penalty `regularization * sum of squared coefficients`
fn ridge_arx(u: &[f64], y: &[f64], orders: &Orders, regularization: f64) -> SignalResult<Fit> {
    let count = orders.parameters();
    let first = orders.na.max(orders.nb + orders.nk - 1);
    if y.len() <= first + count {
        return Err(SignalError::ValueError(format!(
            "{} samples are not enough to estimate {count} parameters",
            y.len()
        )));
    }
    let mut columns: Vec<Vec<f64>> = (1..=orders.na)
        .map(|k| delayed(y, k, -1.0)[first..].to_vec())
        .chain((0..orders.nb).map(|k| delayed(u, orders.nk + k, 1.0)[first..].to_vec()))
        .collect();
    let samples = y.len() - first;
    for (k, column) in columns.iter_mut().enumerate() {
        column.resize(samples + count, 0.0);
        column[samples + k] = regularization.sqrt();
    }
    let mut target = y[first..].to_vec();
    target.resize(samples + count, 0.0);
    let (theta, covariance) = least_squares(&columns, &target);
    let errors: Vec<f64> = (0..samples)
        .map(|t| {
            target[t]
                - theta
                    .iter()
                    .zip(&columns)
                    .map(|(p, c)| p * c[t])
                    .sum::<f64>()
        })
        .collect();
    let squares: f64 = errors.iter().map(|e| e * e).sum();
    Ok(Fit {
        model: Polynomials {
            a: [&[1.0], &theta[..orders.na]].concat(),
            b: theta[orders.na..].to_vec(),
            c: vec![1.0],
            d: vec![1.0],
            f: vec![1.0],
            nk: orders.nk,
        },
        errors,
        first,
        loss: squares / samples as f64,
        covariance: covariance * (squares / (samples - count) as f64),
        iterations: 1,
        converged: true,
    })
}

/// State space model in observer form for `B / F` with a delay of at least one sample
///
/// The second value tells, for every entry of `a, b, c, d`, which one of the coefficients `b, f` it is, and
/// with which sign.
fn observer_form(b: &[f64], f: &[f64], delay: usize) -> (StateSpace, Vec<Option<(usize, f64)>>) {
    let states = (f.len() - 1).max(b.len() + delay - 1);
    let mut a = vec![0.0; states * states];
    let mut source_a = vec![None; states * states];
    for i in 0..states {
        if let Some(f) = f.get(i + 1) {
            a[i * states] = -f;
            source_a[i * states] = Some((b.len() + i, -1.0));
        }
        if i + 1 < states {
            a[i * states + i + 1] += 1.0;
        }
    }
    let mut input = vec![0.0; states];
    let mut source_b = vec![None; states];
    for (i, b) in b.iter().enumerate() {
        input[i + delay - 1] = *b;
        source_b[i + delay - 1] = Some((i, 1.0));
    }
    let mut c = vec![0.0; states];
    c[0] = 1.0;
    let model = StateSpace {
        a,
        b: input,
        c,
        d: vec![0.0],
        n_states: states,
        n_inputs: 1,
        n_outputs: 1,
        dt: true,
    };
    let constant = vec![None; states + 1];
    (model, [source_a, source_b, constant].concat())
}

fn identify_structure(
    structure: ModelStructure,
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    checkshape(input, &[output.len()], "input and output")?;
    let config = EnhancedSysIdConfig {
        model_structure: structure,
        ..config.clone()
    };
    let orders = select_orders(input, output, &config)?;
    identify(input, output, &config, &orders)
}

/// ARX model `A y = B u + e` by least squares, with a penalty for `config.regularization > 0`
///
/// Like the other functions `identify_*`, it chooses the orders up to `config.max_order` if
/// `config.order_selection` is set, and takes all orders equal to `config.max_order` with the delay 1
/// otherwise. The coefficients are in the order `a, b, c, d, f`, without the leading 1 of a polynomial.
pub fn identify_arx(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::ARX, input, output, config)
}

/// ARMAX model `A y = B u + C e` by the prediction error method
pub fn identify_armax(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::ARMAX, input, output, config)
}

/// Output error model `y = B / F u + e` by the prediction error method
pub fn identify_oe(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::OE, input, output, config)
}

/// Box-Jenkins model `y = B / F u + C / D e` by the prediction error method
pub fn identify_bj(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::BJ, input, output, config)
}

/// State space model in observer form with white noise at the output, from an output error model
pub fn identify_state_space(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::StateSpace, input, output, config)
}

/// Nonlinear ARX models are not available: always an error
pub fn identify_narx(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Identified> {
    identify_structure(ModelStructure::NARX, input, output, config)
}

/// Sample autocorrelation `r_k = c_k / c_0` of the residuals for lags
/// `0 .. max_lag`, with `c_k = sum_t (e_t - m)(e_{t-k} - m)` centred on the
/// residual mean `m` in the numerator and in `c_0` alike, so that `r_0 = 1`
/// whatever the mean. All zeros for constant residuals.
fn residual_autocorrelation(residuals: &Array1<f64>, max_lag: usize) -> Array1<f64> {
    let n = residuals.len();
    let mut autocorrelation = Array1::zeros(max_lag);
    if n == 0 {
        return autocorrelation;
    }
    let mean = residuals.iter().sum::<f64>() / n as f64;
    let c0 = residuals.mapv(|r| (r - mean) * (r - mean)).sum();
    if c0 > 1e-15 {
        for lag in 0..max_lag.min(n) {
            let mut sum = 0.0;
            for t in lag..n {
                sum += (residuals[t] - mean) * (residuals[t - lag] - mean);
            }
            autocorrelation[lag] = sum / c0;
        }
    }
    autocorrelation
}

/// Comprehensive model validation
pub fn validate_model(
    model: &SystemModel,
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<ModelValidationMetrics> {
    checkshape(input, &[output.len()], "input and output")?;
    // The first predictions would need samples from before the data
    let start = match polynomials(model) {
        Some(m) if m.f.len() == 1 => (m.a.len() - 1).max(m.b.len() + m.nk - 1),
        _ => 0,
    };
    let n = input.len();
    if n < start + 8 {
        return Err(SignalError::ValueError(format!(
            "{n} samples are not enough to validate the model"
        )));
    }
    let n_pred = n - start;
    let y_pred = predictions(model, input, output)?;
    let residuals: Array1<f64> = (start..n).map(|t| output[t] - y_pred[t]).collect();
    let y_mean = output.iter().skip(start).sum::<f64>() / n_pred as f64;
    let ss_res = residuals.mapv(|r| r * r).sum();
    let ss_tot = output
        .iter()
        .skip(start)
        .map(|y| (y - y_mean).powi(2))
        .sum::<f64>();

    // Fit percentage (NRMSE)
    let fit_percentage = if ss_tot > 1e-15 {
        (1.0 - (ss_res / ss_tot).sqrt()) * 100.0
    } else {
        100.0
    };

    // Count parameters
    let n_params = count_model_params(model);

    // Information criteria
    let sigma2 = ss_res / (n_pred as f64 - n_params as f64).max(1.0);
    let log_likelihood = -(n_pred as f64) / 2.0 * (2.0 * std::f64::consts::PI * sigma2).ln()
        - ss_res / (2.0 * sigma2);

    let aic = -2.0 * log_likelihood + 2.0 * n_params as f64;
    let bic = -2.0 * log_likelihood + (n_pred as f64).ln() * n_params as f64;
    let fpe =
        sigma2 * (n_pred as f64 + n_params as f64) / (n_pred as f64 - n_params as f64).max(1.0);

    // Residual autocorrelation
    let max_lag = 20.min(n_pred / 4);
    let res_var = residuals.mapv(|r| r * r).sum();
    let res_mean = residuals.iter().sum::<f64>() / n_pred as f64;
    let autocorrelation = residual_autocorrelation(&residuals, max_lag);

    // Cross-correlation between residuals and input
    let mut cross_correlation = Array1::zeros(max_lag);
    let inp_start = start;
    let inp_var: f64 = input
        .iter()
        .skip(inp_start)
        .take(n_pred)
        .map(|&x| x * x)
        .sum();
    if inp_var > 1e-15 && res_var > 1e-15 {
        for lag in 0..max_lag {
            let mut sum = 0.0;
            for t in lag..n_pred {
                if inp_start + t - lag < n {
                    sum += residuals[t] * input[inp_start + t - lag];
                }
            }
            cross_correlation[lag] = sum / (res_var * inp_var).sqrt();
        }
    }

    // Ljung-Box test for whiteness
    let mut q_stat = 0.0;
    for lag in 1..max_lag {
        q_stat += autocorrelation[lag] * autocorrelation[lag] / (n_pred - lag) as f64;
    }
    q_stat *= n_pred as f64 * (n_pred as f64 + 2.0);
    // Approximate p-value using chi-squared distribution
    let dof = (max_lag.saturating_sub(1).saturating_sub(n_params)).max(1);
    let whiteness_pvalue = chi2_sf(q_stat, dof as f64);

    // Independence test (cross-correlation)
    let mut q_cross = 0.0;
    for lag in 0..max_lag {
        q_cross += cross_correlation[lag] * cross_correlation[lag] / (n_pred - lag) as f64;
    }
    q_cross *= n_pred as f64 * (n_pred as f64 + 2.0);
    let independence_pvalue = chi2_sf(q_cross, max_lag as f64);

    // Normality test (Jarque-Bera)
    let skew = {
        let m3: f64 = residuals
            .iter()
            .map(|&r| (r - res_mean).powi(3))
            .sum::<f64>()
            / n_pred as f64;
        let m2: f64 = residuals
            .iter()
            .map(|&r| (r - res_mean).powi(2))
            .sum::<f64>()
            / n_pred as f64;
        if m2 > 1e-15 {
            m3 / m2.powf(1.5)
        } else {
            0.0
        }
    };
    let kurtosis = {
        let m4: f64 = residuals
            .iter()
            .map(|&r| (r - res_mean).powi(4))
            .sum::<f64>()
            / n_pred as f64;
        let m2: f64 = residuals
            .iter()
            .map(|&r| (r - res_mean).powi(2))
            .sum::<f64>()
            / n_pred as f64;
        if m2 > 1e-15 {
            m4 / (m2 * m2) - 3.0
        } else {
            0.0
        }
    };
    let jb = n_pred as f64 / 6.0 * (skew * skew + kurtosis * kurtosis / 4.0);
    let normality_pvalue = chi2_sf(jb, 2.0);

    // Stability margin
    let stability_margin = super::statistics::compute_stability_margin(model)?;

    let residual_analysis = ResidualAnalysis {
        autocorrelation,
        cross_correlation,
        whiteness_pvalue,
        independence_pvalue,
        normality_pvalue,
    };

    Ok(ModelValidationMetrics {
        fit_percentage,
        cv_fit: cross_validation_fit(model, input, output, config),
        aic,
        bic,
        fpe,
        residual_analysis,
        stability_margin,
    })
}

/// The model as polynomials, or `None` for a model that is not given by polynomials
fn polynomials(model: &SystemModel) -> Option<Polynomials> {
    let one = || vec![1.0];
    let parts = match model {
        SystemModel::ARX { a, b, delay } => (a.to_vec(), b, one(), one(), one(), delay),
        SystemModel::ARMAX { a, b, c, delay } => (a.to_vec(), b, c.to_vec(), one(), one(), delay),
        SystemModel::OE { b, f, delay } => (one(), b, one(), one(), f.to_vec(), delay),
        SystemModel::BJ { b, c, d, f, delay } => {
            (one(), b, c.to_vec(), d.to_vec(), f.to_vec(), delay)
        }
        _ => return None,
    };
    let (a, b, c, d, f, nk) = parts;
    Some(Polynomials {
        a,
        b: b.to_vec(),
        c,
        d,
        f,
        nk: *nk,
    })
}

/// Predictions of the output one step ahead, from rest
pub(crate) fn predictions(
    model: &SystemModel,
    input: &Array1<f64>,
    output: &Array1<f64>,
) -> SignalResult<Array1<f64>> {
    match polynomials(model) {
        Some(model) => Ok(Array1::from(
            model.predict(&output.to_vec(), &input.to_vec()),
        )),
        // Without a model of the disturbance, the past outputs say nothing
        None => simulate_model(model, input),
    }
}

/// Output of a model that is at rest before the first sample, without disturbance
pub(crate) fn simulate_model(
    model: &SystemModel,
    input: &Array1<f64>,
) -> SignalResult<Array1<f64>> {
    if let Some(model) = polynomials(model) {
        return Ok(Array1::from(model.simulate(&input.to_vec())));
    }
    match model {
        SystemModel::HammersteinWiener {
            linear,
            input_nonlinearity,
            output_nonlinearity,
        } => {
            let apply = |x: &Array1<f64>, f: &NonlinearFunction| -> SignalResult<Array1<f64>> {
                x.iter().map(|x| apply_nonlinear_function(*x, f)).collect()
            };
            let inner = simulate_model(linear, &apply(input, input_nonlinearity)?)?;
            apply(&inner, output_nonlinearity)
        }
        SystemModel::TransferFunction(tf) => {
            // In powers of the delay operator, both polynomials relative to the order of the denominator
            let Some(lead) = tf.den.iter().position(|d| *d != 0.0) else {
                return Err(SignalError::ValueError("The denominator is 0".to_string()));
            };
            let den: Vec<f64> = tf.den[lead..].iter().map(|d| d / tf.den[lead]).collect();
            let zeros = tf.num.iter().take_while(|b| **b == 0.0).count();
            let num: Vec<f64> = tf.num[zeros..].iter().map(|b| b / tf.den[lead]).collect();
            if num.len() > den.len() {
                return Err(SignalError::ValueError(
                    "The transfer function is not causal".to_string(),
                ));
            }
            let shifted = delayed(&input.to_vec(), den.len() - num.len(), 1.0);
            Ok(Array1::from(rational(&num, &den, &shifted)))
        }
        SystemModel::StateSpace(ss) => {
            if (ss.n_inputs, ss.n_outputs) != (1, 1) {
                return Err(SignalError::ValueError(
                    "Only models with one input and one output are simulated".to_string(),
                ));
            }
            simulate_state_space(ss, &input.clone().insert_axis(Axis(1)))
        }
        _ => Err(SignalError::NotImplemented(
            "This model can not be simulated".to_string(),
        )),
    }
}

/// First output of a discrete state space model for the inputs in the columns of `inputs`
pub(super) fn simulate_state_space(
    ss: &StateSpace,
    inputs: &Array2<f64>,
) -> SignalResult<Array1<f64>> {
    let (n, m) = (ss.n_states, ss.n_inputs);
    if inputs.ncols() != m
        || ss.a.len() != n * n
        || ss.b.len() != n * m
        || ss.c.len() < n
        || ss.d.len() < m
    {
        return Err(SignalError::DimensionMismatch(
            "The matrices of the model do not fit together or to the inputs".to_string(),
        ));
    }
    let sum = |row: &[f64], x: &[f64]| row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>();
    let mut x = vec![0.0; n];
    Ok(inputs
        .rows()
        .into_iter()
        .map(|u| {
            let u = u.to_vec();
            let y = sum(&ss.c[..n], &x) + sum(&ss.d[..m], &u);
            x = (0..n)
                .map(|i| sum(&ss.a[i * n..(i + 1) * n], &x) + sum(&ss.b[i * m..(i + 1) * m], &u))
                .collect();
            y
        })
        .collect())
}

/// Apply nonlinear function
fn apply_nonlinear_function(input: f64, func: &NonlinearFunction) -> SignalResult<f64> {
    match func {
        NonlinearFunction::Polynomial(coeffs) => {
            let mut result = 0.0;
            for (i, &coeff) in coeffs.iter().enumerate() {
                result += coeff * input.powi(i as i32);
            }
            Ok(result)
        }
        NonlinearFunction::PiecewiseLinear {
            breakpoints,
            slopes,
        } => {
            if breakpoints.len() != slopes.len() + 1 {
                return Err(SignalError::ValueError(
                    "Breakpoints and slopes length mismatch".to_string(),
                ));
            }
            for i in 0..breakpoints.len() - 1 {
                if input >= breakpoints[i] && input < breakpoints[i + 1] {
                    let x0 = breakpoints[i];
                    let y0 = if i == 0 {
                        0.0
                    } else {
                        let mut y = 0.0;
                        for j in 0..i {
                            y += slopes[j] * (breakpoints[j + 1] - breakpoints[j]);
                        }
                        y
                    };
                    return Ok(y0 + slopes[i] * (input - x0));
                }
            }
            if input < breakpoints[0] {
                Ok(slopes[0] * (input - breakpoints[0]))
            } else {
                let last_idx = slopes.len() - 1;
                let last_break = breakpoints[last_idx];
                Ok(slopes[last_idx] * (input - last_break))
            }
        }
        NonlinearFunction::Sigmoid { scale, offset } => {
            Ok(1.0 / (1.0 + (-scale * (input - offset)).exp()))
        }
        NonlinearFunction::DeadZone { threshold } => {
            if input.abs() <= *threshold {
                Ok(0.0)
            } else if input > *threshold {
                Ok(input - threshold)
            } else {
                Ok(input + threshold)
            }
        }
        NonlinearFunction::Saturation { lower, upper } => Ok(input.max(*lower).min(*upper)),
        NonlinearFunction::Custom(name) => match name.as_str() {
            "tanh" => Ok(input.tanh()),
            "relu" => Ok(input.max(0.0)),
            "leaky_relu" => Ok(if input > 0.0 { input } else { 0.01 * input }),
            "identity" => Ok(input),
            _ => Err(SignalError::NotImplemented(format!(
                "Custom function '{}' not implemented",
                name
            ))),
        },
    }
}

/// Count the number of free parameters in a model
pub(crate) fn count_model_params(model: &SystemModel) -> usize {
    match model {
        SystemModel::ARX { a, b, .. } => a.len() - 1 + b.len(),
        SystemModel::ARMAX { a, b, c, .. } => a.len() - 1 + b.len() + c.len() - 1,
        SystemModel::OE { b, f, .. } => b.len() + f.len() - 1,
        SystemModel::BJ { b, c, d, f, .. } => b.len() + c.len() - 1 + d.len() - 1 + f.len() - 1,
        // In a canonical form, the matrices with one output have a row per state and input
        SystemModel::StateSpace(ss) => {
            let direct = ss.d.iter().filter(|d| **d != 0.0).count();
            ss.n_states * (1 + ss.n_inputs) + direct
        }
        SystemModel::TransferFunction(tf) => tf.num.len() + tf.den.len() - 1,
        SystemModel::HammersteinWiener { linear, .. } => count_model_params(linear),
    }
}

/// Mean fit of the predictions for the parts of the data after the ones used for the estimation
///
/// The data are divided into `config.cv_folds + 1` parts in the order of time; each of them but the first is
/// predicted by a model with the same orders from all parts before it. `None` without folds, for a model that
/// is not given by polynomials, or for too few data.
fn cross_validation_fit(
    model: &SystemModel,
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> Option<f64> {
    let folds = config.cv_folds.filter(|folds| *folds > 0)?;
    let (u, y) = (input.to_vec(), output.to_vec());
    let orders = match (model, polynomials(model)) {
        (_, Some(m)) => Orders {
            na: m.a.len() - 1,
            nb: m.b.len(),
            nc: m.c.len() - 1,
            nd: m.d.len() - 1,
            nf: m.f.len() - 1,
            nk: m.nk,
        },
        (SystemModel::StateSpace(ss), None) if ss.n_inputs == 1 => Orders {
            nb: ss.n_states,
            nf: ss.n_states,
            nk: 1,
            ..Orders::default()
        },
        _ => return None,
    };
    let border = |fold: usize| y.len() * fold / (folds + 1);
    let scores: Vec<f64> = (1..=folds)
        .filter_map(|fold| {
            let (start, end) = (border(fold), border(fold + 1));
            let fit = fit_polynomial_model(
                &y[..start],
                &u[..start],
                &orders,
                config.max_iterations,
                1e-6,
            );
            let predicted = fit.ok()?.model.predict(&y[..end], &u[..end]);
            let part = &y[start..end];
            let mean = part.iter().sum::<f64>() / part.len() as f64;
            let total: f64 = part.iter().map(|y| (y - mean).powi(2)).sum();
            let rest: f64 = part
                .iter()
                .zip(&predicted[start..])
                .map(|(y, p)| (y - p).powi(2))
                .sum();
            (total > 0.0).then(|| 100.0 * (1.0 - (rest / total).sqrt()))
        })
        .collect();
    (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64)
}

/// Chi-squared survival function `P(X > x)` for `dof` degrees of freedom: the regularized upper
/// incomplete gamma function `Q(dof / 2, x / 2)` from the workspace's one kernel
/// (`scirs2_core::numeric::gammainc`), accurate in the far tail and for any number of degrees of
/// freedom.
///
/// Returns `1.0` for `dof <= 0` or `x <= 0` (no evidence against the null).
fn chi2_sf(x: f64, dof: f64) -> f64 {
    if dof <= 0.0 || x <= 0.0 {
        return 1.0;
    }
    scirs2_core::numeric::gammainc::chi2_sf(x, dof)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values (mpmath 1.3.0), `(x, dof, exact chi-square tail)`:
    //   python3 -c "
    //   from mpmath import mp, mpf, gammainc; mp.dps = 40
    //   exact = lambda x, k: gammainc(mpf(k)/2, mpf(x)/2, mp.inf, regularized=True)
    //   for x, k in ((100, 1), (300, 40), (556, 278), (900, 600), (1200, 1000)):
    //       print(mp.nstr(exact(x, k), 17))"
    //   -> 1.5239706048321052e-23 1.4955969722726266e-41 9.9838956509488823e-21
    //      2.1783391685862434e-14 1.2255942330622904e-5
    // The next three are `x = scipy.stats.chi2.isf(p, dof)` for p = 0.05 (dof 1 and 2) and
    // p = 0.5 (dof 10), whose exact tail is p (mpmath `exact(x, dof)` agrees to 1e-15).
    // (The Wilson-Hilferty normal approximation this function used to be gives 1.24e-16 and
    // 1.74e-38 for the first two rows.)
    /// The residual autocorrelation is the textbook one whatever the mean of
    /// the residuals. Reference (mpmath, 40 digits): the autocorrelation of
    /// `x_i = ((i * 7919 + i * i * 104729) % 10007) / 10007 - 0.5`, `i < 100`,
    /// `r_k = sum_{t>=k} (x_t - m)(x_{t-k} - m) / sum_t (x_t - m)^2`.
    #[test]
    fn residual_autocorrelation_is_centred_consistently() {
        let want = [
            1.0,
            -0.029739466499584857,
            -0.12840134092382426,
            -0.041191039756579488,
        ];
        for offset in [0.0, 3.0, -250.0] {
            let residuals =
                Array1::from_iter((0..100_u64).map(|i| {
                    ((i * 7919 + i * i * 104_729) % 10_007) as f64 / 10_007.0 - 0.5 + offset
                }));
            let acf = residual_autocorrelation(&residuals, 4);
            for (k, &w) in want.iter().enumerate() {
                assert!(
                    ((acf[k] - w) / w).abs() < 1e-10,
                    "offset {offset}: acf[{k}] = {}, want {w}",
                    acf[k]
                );
            }
        }
    }

    const EXACT_ROWS: [(f64, f64, f64); 8] = [
        (100.0, 1.0, 1.5239706048321052e-23),
        (300.0, 40.0, 1.4955969722726266e-41),
        (556.0, 278.0, 9.983_895_650_948_882e-21),
        (900.0, 600.0, 2.178_339_168_586_243_4e-14),
        (1200.0, 1000.0, 1.225_594_233_062_290_4e-5),
        (3.841458820694124, 1.0, 0.05),
        (9.341817765591967, 10.0, 0.5),
        (5.991464547107979, 2.0, 0.05),
    ];

    fn rel(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    /// `chi2_sf` is the exact chi-squared tail (the shared incomplete-gamma kernel), pinned at
    /// 1e-12 relative, including the far tails and the degrees of freedom above 280 where the
    /// previous implementations were off by orders of magnitude or not finite.
    #[test]
    fn chi2_sf_matches_scipy_chi2_sf_to_1e_12() {
        for (x, dof, want) in EXACT_ROWS {
            let got = chi2_sf(x, dof);
            assert!(
                rel(got, want) < 1e-12,
                "x={x} dof={dof}: got {got:e}, want {want:e}"
            );
        }
        // dof = 2: Q = exp(-x / 2) exactly.
        for x in [0.5_f64, 5.0, 40.0] {
            let got = chi2_sf(x, 2.0);
            assert!(rel(got, (-x / 2.0).exp()) < 1e-12, "x={x}: {got:e}");
        }
        assert_eq!(chi2_sf(1.0, 0.0), 1.0);
        assert_eq!(chi2_sf(-1.0, 3.0), 1.0);
        // Far below the mean the tail is 1 to rounding, for any number of degrees of freedom.
        assert_eq!(chi2_sf(50.0, 300.0), 1.0);
    }

    #[test]
    fn test_basic_identification() {
        let input = Array1::from_vec((0..100).map(|i| (i as f64 * 0.1).sin()).collect());
        let output = Array1::from_vec((0..100).map(|i| (i as f64 * 0.1 + 0.1).sin()).collect());

        let config = EnhancedSysIdConfig::default();
        let result = enhanced_system_identification(&input, &output, &config);

        assert!(result.is_ok());
        let result = result.expect("Operation failed");
        assert!(result.validation.fit_percentage > 0.0);
    }

    #[test]
    fn test_input_validation() {
        let input = Array1::from_vec(vec![1.0, 2.0]);
        let output = Array1::from_vec(vec![1.0, 2.0, 3.0]); // Mismatched length

        let config = EnhancedSysIdConfig::default();
        let result = enhanced_system_identification(&input, &output, &config);

        assert!(result.is_err());
    }

    #[test]
    fn test_remove_signal_mean() {
        // Signal with known mean = 5.0
        let signal = Array1::from_vec(vec![3.0, 5.0, 7.0, 5.0, 5.0]);
        let result = remove_signal_mean(&signal);

        // Check mean of result is close to zero
        let result_mean = result.iter().sum::<f64>() / result.len() as f64;
        assert!(
            result_mean.abs() < 1e-12,
            "Mean not removed: {}",
            result_mean
        );

        // Check individual values are shifted by -5
        assert!((result[0] - (-2.0)).abs() < 1e-12);
        assert!((result[2] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_detrend_signal_linear() {
        // Pure linear signal: y = 2*t + 1
        let n = 50usize;
        let signal = Array1::from_vec((0..n).map(|i| 2.0 * i as f64 + 1.0).collect());
        let result = detrend_signal(&signal);

        // After detrending a perfect linear signal, the result should be nearly zero
        for &val in result.iter() {
            assert!(val.abs() < 1e-9, "Non-zero after detrend: {}", val);
        }
    }

    #[test]
    fn test_preprocess_data_removes_mean_and_trend() {
        // Signal = 10 (constant offset) + 0.5*t (linear trend) + sin(t)
        let n = 100usize;
        let signal: Vec<f64> = (0..n)
            .map(|i| 10.0 + 0.5 * i as f64 + (i as f64 * 0.1).sin())
            .collect();
        let input = Array1::from_vec(signal.clone());
        let output = Array1::from_vec(signal);
        let config = EnhancedSysIdConfig::default();

        let (p_input, p_output) =
            preprocess_data(&input, &output, &config).expect("preprocess_data failed");

        // After preprocessing, mean should be near zero
        let mean_i = p_input.iter().sum::<f64>() / n as f64;
        let mean_o = p_output.iter().sum::<f64>() / n as f64;
        assert!(mean_i.abs() < 1e-9, "Input mean not removed: {}", mean_i);
        assert!(mean_o.abs() < 1e-9, "Output mean not removed: {}", mean_o);

        // Linear trend should also be gone: check first and last values have similar magnitude
        let range = p_input[n - 1] - p_input[0];
        assert!(
            range.abs() < 5.0,
            "Linear trend not removed (range = {})",
            range
        );
    }

    fn noise(n: usize, mut state: u64) -> Array1<f64> {
        Array1::from_shape_fn(n, |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        })
    }

    /// `A y = B / F u + C / D e` with the disturbance `0.3 e`
    fn planted(n: usize, p: [&[f64]; 5], nk: usize, level: f64) -> (Array1<f64>, Array1<f64>) {
        let u = noise(n, 12345);
        let e = noise(n, 999).mapv(|e| 0.3 * e);
        let w = rational(p[1], p[4], &delayed(&u.to_vec(), nk, 1.0));
        let v = rational(p[2], p[3], &e.to_vec());
        let sum: Vec<f64> = w.iter().zip(&v).map(|(w, v)| w + v).collect();
        let y = rational(&[1.0], p[0], &sum);
        (u, Array1::from(y).mapv(|y| y + level))
    }

    fn near(found: &Array1<f64>, expected: &[f64], tolerance: f64) {
        assert_eq!(found.len(), expected.len(), "{found}");
        for (f, e) in found.iter().zip(expected) {
            assert!((f - e).abs() < tolerance, "{found}, expected {expected:?}");
        }
    }

    const PLANT: [f64; 3] = [1.0, -1.2, 0.5];

    #[test]
    fn planted_systems_are_found() {
        let one: &[f64] = &[1.0];
        for level in [0.0, 40.0] {
            let run = |structure, (u, y): (Array1<f64>, Array1<f64>)| {
                let config = EnhancedSysIdConfig {
                    model_structure: structure,
                    max_order: 4,
                    ..EnhancedSysIdConfig::default()
                };
                let result =
                    enhanced_system_identification(&u, &y, &config).expect("identification");
                assert!(result.diagnostics.converged, "{structure:?}");
                assert!(
                    result.validation.residual_analysis.whiteness_pvalue > 0.01,
                    "{result:?}"
                );
                // The pole 0.8 of the disturbance is the largest one of the Box-Jenkins model
                let margin = match structure {
                    ModelStructure::BJ => 0.2,
                    _ => 1.0 - 0.5_f64.sqrt(),
                };
                let found = result.validation.stability_margin;
                assert!((found - margin).abs() < 0.04, "{structure:?} {found}");
                assert!((result.diagnostics.final_cost / 0.0075 - 1.0).abs() < 0.1);
                let cv = result.validation.cv_fit.expect("cross-validation");
                assert!((cv - result.validation.fit_percentage).abs() < 5.0, "{cv}");
                result.model
            };
            let data = planted(1000, [&PLANT, &[0.7, 0.3], one, one, one], 2, level);
            match run(ModelStructure::ARX, data) {
                SystemModel::ARX { a, b, delay } => {
                    near(&a, &PLANT, 0.04);
                    near(&b, &[0.7, 0.3], 0.04);
                    assert_eq!(delay, 2);
                }
                other => panic!("{other:?}"),
            }
            let data = planted(1000, [&PLANT, &[0.7, 0.3], &[1.0, 0.6], one, one], 1, level);
            match run(ModelStructure::ARMAX, data) {
                SystemModel::ARMAX { a, b, c, delay } => {
                    near(&a, &PLANT, 0.05);
                    near(&b, &[0.7, 0.3], 0.05);
                    near(&c, &[1.0, 0.6], 0.1);
                    assert_eq!(delay, 1);
                }
                other => panic!("{other:?}"),
            }
            let data = planted(1000, [one, &[0.7, 0.3], one, one, &PLANT], 1, level);
            match run(ModelStructure::OE, data.clone()) {
                SystemModel::OE { b, f, delay } => {
                    near(&f, &PLANT, 0.04);
                    near(&b, &[0.7, 0.3], 0.05);
                    assert_eq!(delay, 1);
                }
                other => panic!("{other:?}"),
            }
            match run(ModelStructure::StateSpace, data) {
                SystemModel::StateSpace(ss) => {
                    near(&Array1::from(ss.a), &[1.2, 1.0, -0.5, 0.0], 0.04);
                    near(&Array1::from(ss.b), &[0.7, 0.3], 0.05);
                }
                other => panic!("{other:?}"),
            }
            let data = planted(
                1000,
                [one, &[0.7, 0.3], &[1.0, 0.5], &[1.0, -0.8], &PLANT],
                1,
                level,
            );
            match run(ModelStructure::BJ, data) {
                SystemModel::BJ { b, c, d, f, .. } => {
                    near(&f, &PLANT, 0.05);
                    near(&b, &[0.7, 0.3], 0.05);
                    near(&c, &[1.0, 0.5], 0.1);
                    near(&d, &[1.0, -0.8], 0.1);
                }
                other => panic!("{other:?}"),
            }
        }
    }

    // scipy.optimize.least_squares from the planted coefficients, see the tests of `prediction_error`
    #[test]
    fn standard_errors_of_an_output_error_model() {
        let one: &[f64] = &[1.0];
        let (u, y) = planted(400, [one, &[0.7, 0.3], one, one, &PLANT], 1, 0.0);
        let config = EnhancedSysIdConfig {
            order_selection: false,
            max_order: 2,
            ..EnhancedSysIdConfig::output_error()
        };
        let (_, parameters, _, converged, cost) = identify_oe(&u, &y, &config).expect("OE");
        assert!(converged);
        near(
            &parameters.values,
            &[0.70832016, 0.29811350, -1.20194675, 0.50187357],
            1e-6,
        );
        near(
            &parameters.std_errors,
            &[0.01478875, 0.02560763, 0.01321162, 0.00964595],
            1e-6,
        );
        assert!((cost - 0.007582380206649575).abs() < 1e-12);
        let (_, state_space, ..) = identify_state_space(&u, &y, &config).expect("state space");
        assert!((state_space.std_errors[0] - 0.01321162).abs() < 1e-6);
        assert_eq!(state_space.std_errors[1], 0.0);
    }

    #[test]
    fn ridge_penalty() {
        let one: &[f64] = &[1.0];
        let (u, y) = planted(200, [&[1.0, -0.5], &[1.0], one, one, one], 1, 0.0);
        let config = EnhancedSysIdConfig {
            order_selection: false,
            max_order: 1,
            regularization: 3.0,
            ..EnhancedSysIdConfig::default()
        };
        let (_, parameters, ..) = identify_arx(&u, &y, &config).expect("ARX");
        let sum = |f: &dyn Fn(usize) -> f64| (1..200).map(f).sum::<f64>();
        let (yy, uu) = (sum(&|t| y[t - 1] * y[t - 1]), sum(&|t| u[t - 1] * u[t - 1]));
        let (yu, y0, u0) = (
            sum(&|t| -y[t - 1] * u[t - 1]),
            sum(&|t| -y[t - 1] * y[t]),
            sum(&|t| u[t - 1] * y[t]),
        );
        let det = (yy + 3.0) * (uu + 3.0) - yu * yu;
        let expected = [
            ((uu + 3.0) * y0 - yu * u0) / det,
            ((yy + 3.0) * u0 - yu * y0) / det,
        ];
        near(&parameters.values, &expected, 1e-12);
    }

    #[test]
    fn outliers_keep_their_place_in_time() {
        let mut x = Array1::linspace(0.0, 1.0, 21);
        x[10] = 50.0;
        x[11] = -50.0;
        let (clean, _) = robust_outlier_removal(&x, &x).expect("outliers");
        near(&clean, &Array1::linspace(0.0, 1.0, 21).to_vec(), 1e-15);
    }

    #[test]
    fn nonlinear_arx_is_refused() {
        let x = noise(100, 5);
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::NARX,
            ..EnhancedSysIdConfig::default()
        };
        assert!(enhanced_system_identification(&x, &x, &config).is_err());
    }
}
