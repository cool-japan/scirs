//! Identification of successive windows, robust and multivariable identification, and the choice of a model
//! structure

use super::core::{count_model_params, enhanced_system_identification, simulate_state_space};
use super::statistics::{analyze_residuals, compute_stability_margin};
use super::types::*;
use crate::error::{SignalError, SignalResult};
use crate::lti::StateSpace;
use crate::prediction_error::{delayed, least_squares};
use scirs2_core::ndarray::{Array1, Array2, Axis};

/// Identification of a sequence of windows, which keeps its model until the parameters change
/// Adaptive identification with time-varying parameters
pub struct AdaptiveIdentifier {
    current_model: Option<SystemModel>,
    parameter_history: Vec<Array1<f64>>,
    adaptation_threshold: f64,
    config: EnhancedSysIdConfig,
}
impl AdaptiveIdentifier {
    pub fn new(config: EnhancedSysIdConfig) -> Self {
        Self {
            current_model: None,
            parameter_history: Vec::new(),
            adaptation_threshold: 0.1,
            config,
        }
    }
    pub fn update_model(
        &mut self,
        input: &Array1<f64>,
        output: &Array1<f64>,
    ) -> SignalResult<bool> {
        let result = enhanced_system_identification(input, output, &self.config)?;
        let should_adapt = if let Some(ref current_params) = self.parameter_history.last() {
            if result.parameters.values.len() != current_params.len() {
                // Order/structure selection picked a different parameter
                // count than the previous fit (e.g. the model order changed
                // between windows) — element-wise diffing two different-
                // length vectors would panic (ndarray shape mismatch), and a
                // structural change is itself significant enough to adapt.
                true
            } else {
                let diff = &result.parameters.values - *current_params;
                let diff_norm = diff.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let curr_norm = current_params.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let param_change = diff_norm / curr_norm.max(1e-15);
                param_change > self.adaptation_threshold
            }
        } else {
            true
        };
        if should_adapt {
            self.current_model = Some(result.model);
            self.parameter_history.push(result.parameters.values);
            if self.parameter_history.len() > 100 {
                self.parameter_history.remove(0);
            }
        }
        Ok(should_adapt)
    }
    pub fn get_current_model(&self) -> Option<&SystemModel> {
        self.current_model.as_ref()
    }
    pub fn detect_parameter_drift(&self) -> Option<f64> {
        if self.parameter_history.len() < 10 {
            return None;
        }
        let recent_len = 10.min(self.parameter_history.len());
        let recent = &self.parameter_history[self.parameter_history.len() - recent_len..];
        let mut drift_sum = 0.0;
        for i in 1..recent.len() {
            let diff = &recent[i] - &recent[i - 1];
            let diff_norm = diff.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let prev_norm = recent[i - 1].iter().map(|&x| x * x).sum::<f64>().sqrt();
            let change = diff_norm / prev_norm.max(1e-15);
            drift_sum += change;
        }
        Some(drift_sum / (recent.len() - 1) as f64)
    }
}

/// System identification for large datasets: the same as [`enhanced_system_identification`]
///
/// The time for the estimation is proportional to the number of samples. A division into blocks, with a mean
/// of their parameters, would only be less accurate.
pub fn simd_optimized_identification(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<EnhancedSysIdResult> {
    enhanced_system_identification(input, output, config)
}

/// Robust system identification: [`enhanced_system_identification`] with the detection of outliers
pub fn robust_system_identification(
    input: &Array1<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<EnhancedSysIdResult> {
    let config = EnhancedSysIdConfig {
        outlier_detection: true,
        ..config.clone()
    };
    enhanced_system_identification(input, output, &config)
}

/// Multi-Input Multi-Output (MIMO) system identification
///
/// The signals are in the columns. The result has one model per output. With one input this is the model of
/// [`enhanced_system_identification`]. With more inputs, only `ModelStructure::ARX` is available:
/// `A y = B1 u1 + B2 u2 + ... + e` with the same order of all polynomials, the delay 1, and the constant
/// level of the output removed. This model is given as a state space model in observer form with one column
/// of `b` per input. Its parameters are `a1, ..., an`, then `b1, ..., bn` of each input.
pub fn mimo_system_identification(
    inputs: &Array2<f64>,
    outputs: &Array2<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Vec<EnhancedSysIdResult>> {
    if inputs.nrows() != outputs.nrows() || inputs.ncols() == 0 {
        return Err(SignalError::DimensionMismatch(format!(
            "Inputs of the shape {:?} for outputs of the shape {:?}",
            inputs.dim(),
            outputs.dim()
        )));
    }
    outputs
        .columns()
        .into_iter()
        .map(|output| {
            let output = output.to_owned();
            if inputs.ncols() == 1 {
                enhanced_system_identification(&inputs.column(0).to_owned(), &output, config)
            } else {
                identify_miso(inputs, &output, config)
            }
        })
        .collect()
}

/// The same as [`mimo_system_identification`]
pub fn mimo_system_identification_advanced(
    inputs: &Array2<f64>,
    outputs: &Array2<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<Vec<EnhancedSysIdResult>> {
    mimo_system_identification(inputs, outputs, config)
}

/// ARX model with several inputs
fn identify_miso(
    inputs: &Array2<f64>,
    output: &Array1<f64>,
    config: &EnhancedSysIdConfig,
) -> SignalResult<EnhancedSysIdResult> {
    let start_time = std::time::Instant::now();
    if config.model_structure != ModelStructure::ARX {
        return Err(SignalError::NotImplemented(format!(
            "{:?} models with several inputs",
            config.model_structure
        )));
    }
    if inputs.iter().chain(output).any(|x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "The signals must be finite".to_string(),
        ));
    }
    let (n, m) = inputs.dim();
    let signals: Vec<Vec<f64>> = inputs.columns().into_iter().map(|c| c.to_vec()).collect();
    let y = output.to_vec();
    let largest = config.max_order.min(n.saturating_sub(2) / (2 * (m + 2)));
    if largest == 0 {
        return Err(SignalError::ValueError(format!(
            "{n} samples are not enough for a model with {m} inputs"
        )));
    }
    // All orders are compared on the same samples
    let fit = |order: usize, first: usize| {
        let part = |x: &[f64], k: usize, gain: f64| delayed(x, k, gain)[first..].to_vec();
        let mut columns: Vec<Vec<f64>> = (1..=order).map(|k| part(&y, k, -1.0)).collect();
        for u in &signals {
            columns.extend((1..=order).map(|k| part(u, k, 1.0)));
        }
        columns.push(vec![1.0; n - first]);
        let (theta, covariance) = least_squares(&columns, &y[first..]);
        let errors: Array1<f64> = (0..n - first)
            .map(|t| {
                y[first + t]
                    - theta
                        .iter()
                        .zip(&columns)
                        .map(|(p, c)| p * c[t])
                        .sum::<f64>()
            })
            .collect();
        (theta, covariance, errors)
    };
    let order = if config.order_selection {
        let samples = (n - largest) as f64;
        let power = y.iter().map(|y| y * y).sum::<f64>();
        let criterion = |order: usize| {
            let squares = fit(order, largest).2.mapv(|e| e * e).sum();
            let k = (order * (m + 1) + 1) as f64;
            samples * squares.max(1e-20 * power).ln() + k * samples.ln()
        };
        let values = (1..=largest).map(|order| (criterion(order), order));
        values.min_by(|a, b| a.0.total_cmp(&b.0)).map_or(1, |v| v.1)
    } else {
        largest
    };
    let (theta, covariance, errors) = fit(order, order);
    let count = theta.len() - 1;
    let squares = errors.mapv(|e| e * e).sum();
    let degrees = (n - order).saturating_sub(theta.len()).max(1) as f64;
    let covariance = covariance
        .slice(scirs2_core::ndarray::s![..count, ..count])
        .to_owned()
        * (squares / degrees);
    let std_errors = covariance.diag().mapv(|v| v.sqrt());
    let values = Array1::from(theta[..count].to_vec());
    let parameters = ParameterEstimate {
        confidence_intervals: values
            .iter()
            .zip(&std_errors)
            .map(|(v, s)| (v - 1.959_963_984_540_054 * s, v + 1.959_963_984_540_054 * s))
            .collect(),
        values,
        covariance,
        std_errors,
    };

    let mut a = vec![0.0; order * order];
    let mut b = vec![0.0; order * m];
    for i in 0..order {
        a[i * order] = -theta[i];
        if i + 1 < order {
            a[i * order + i + 1] = 1.0;
        }
        for j in 0..m {
            b[i * m + j] = theta[order * (j + 1) + i];
        }
    }
    let mut c = vec![0.0; order];
    c[0] = 1.0;
    let model = SystemModel::StateSpace(StateSpace {
        a,
        b,
        c,
        d: vec![0.0; m],
        n_states: order,
        n_inputs: m,
        n_outputs: 1,
        dt: true,
    });

    let samples = errors.len() as f64;
    let mean = output.iter().skip(order).sum::<f64>() / samples;
    let total = output
        .iter()
        .skip(order)
        .map(|y| (y - mean).powi(2))
        .sum::<f64>();
    let k = theta.len() as f64;
    let loss = squares / samples;
    let deviance = samples * ((2.0 * std::f64::consts::PI * loss).ln() + 1.0);
    let first_input = Array1::from(signals[0][order..].to_vec());
    let validation = ModelValidationMetrics {
        fit_percentage: if total > 0.0 {
            100.0 * (1.0 - (squares / total).sqrt())
        } else {
            100.0
        },
        cv_fit: None,
        aic: deviance + 2.0 * k,
        bic: deviance + k * samples.ln(),
        fpe: loss * (samples + k) / (samples - k).max(1.0),
        residual_analysis: analyze_residuals(&errors, &first_input, 20.min(errors.len() / 4))?,
        stability_margin: compute_stability_margin(&model)?,
    };
    let diagnostics = ComputationalDiagnostics {
        iterations: 1,
        converged: true,
        final_cost: loss,
        condition_number: super::core::compute_condition_number(&parameters),
        computation_time: start_time.elapsed().as_micros() / 1000 + 1,
    };
    Ok(EnhancedSysIdResult {
        model,
        parameters,
        validation,
        method: IdentificationMethod::PEM,
        diagnostics,
    })
}

/// Identifies a model of each structure and returns the one with the lowest value of `score`
fn best_structure(
    input: &Array1<f64>,
    output: &Array1<f64>,
    candidates: &[ModelStructure],
    score: impl Fn(&EnhancedSysIdResult) -> f64,
) -> SignalResult<(ModelStructure, EnhancedSysIdResult)> {
    let mut best: Option<(f64, ModelStructure, EnhancedSysIdResult)> = None;
    for &structure in candidates {
        let config = EnhancedSysIdConfig {
            model_structure: structure,
            ..Default::default()
        };
        if let Ok(result) = enhanced_system_identification(input, output, &config) {
            let score = score(&result);
            if best.as_ref().map_or(true, |best| score < best.0) {
                best = Some((score, structure, result));
            }
        }
    }
    best.map(|(_, structure, result)| (structure, result))
        .ok_or_else(|| {
            SignalError::ComputationError("No valid model could be identified".to_string())
        })
}

/// Model selection with Akaike's information criterion, corrected for small samples
pub fn advanced_model_selection(
    input: &Array1<f64>,
    output: &Array1<f64>,
    candidate_structures: &[ModelStructure],
) -> SignalResult<(ModelStructure, EnhancedSysIdResult)> {
    let n = output.len() as f64;
    best_structure(input, output, candidate_structures, |result| {
        let k = count_model_params(&result.model) as f64;
        result.validation.aic + 2.0 * k * (k + 1.0) / (n - k - 1.0).max(1.0)
    })
}

/// Model selection with Akaike's information criterion
pub fn advanced_model_selection_enhanced(
    input: &Array1<f64>,
    output: &Array1<f64>,
    candidates: &[ModelStructure],
) -> SignalResult<(ModelStructure, EnhancedSysIdResult)> {
    best_structure(input, output, candidates, |result| result.validation.aic)
}

#[cfg(test)]
mod tests {
    use super::super::recursive::RecursiveSysId;
    use super::*;

    #[test]
    fn test_recursive_sysid() {
        let config = EnhancedSysIdConfig::default();
        let mut sysid = RecursiveSysId::new(Array1::zeros(2), &config);
        for i in 0..10 {
            let input = (i as f64).sin();
            let output = 0.5 * input;
            let error = sysid.update(input, output).expect("Operation failed");
            assert!(error.is_finite());
        }
        let params = sysid.get_parameters();
        assert_eq!(params.len(), 2);
    }
    #[test]
    fn test_arx_identification() {
        // Use sinusoidal input so the system has zero DC steady-state and zero ICs are valid
        let n = 200;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.1).sin());
        let mut output = Array1::zeros(n);
        for i in 1..n {
            output[i] = 0.9 * output[i - 1] + 0.1 * input[i - 1];
        }
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::ARX,
            max_order: 2,
            order_selection: false,
            ..Default::default()
        };
        let result =
            enhanced_system_identification(&input, &output, &config).expect("Operation failed");
        assert!(matches!(result.model, SystemModel::ARX { .. }));
        assert!(result.validation.fit_percentage > 90.0);
    }
    #[test]
    fn test_cross_validation() {
        let n = 200;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.1).sin());
        let mut output = Array1::zeros(n);
        for i in 2..n {
            output[i] = 0.7 * output[i - 1] - 0.2 * output[i - 2] + 0.5 * input[i - 1];
        }
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::ARX,
            cv_folds: Some(5),
            max_order: 4,
            ..Default::default()
        };
        let result =
            enhanced_system_identification(&input, &output, &config).expect("Operation failed");
        assert!(result.validation.cv_fit.is_some());
        assert!(result.validation.cv_fit.expect("Operation failed") > 80.0);
    }
    #[test]
    fn test_robust_identification() {
        let n = 100;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.1).sin());
        let mut output = Array1::zeros(n);
        for i in 1..n {
            output[i] = 0.8 * output[i - 1] + 0.3 * input[i - 1];
        }
        output[20] += 5.0;
        output[50] -= 4.0;
        output[80] += 3.0;
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::ARX,
            outlier_detection: true,
            max_order: 2,
            ..Default::default()
        };
        let result =
            robust_system_identification(&input, &output, &config).expect("Operation failed");
        // A sinusoid excites two coefficients: compare the frequency response at 0.1
        let respond = |a: &[f64], b: &[f64], delay: usize| {
            let z = |k: usize| scirs2_core::numeric::Complex64::from_polar(1.0, -0.1 * k as f64);
            let value = |p: &[f64]| {
                let terms = p.iter().enumerate().map(|(k, p)| z(k) * *p);
                terms.sum::<scirs2_core::numeric::Complex64>()
            };
            value(b) * z(delay) / value(a)
        };
        let expected = respond(&[1.0, -0.8], &[0.3], 1);
        let error = |result: &EnhancedSysIdResult| match &result.model {
            SystemModel::ARX { a, b, delay } => {
                (respond(&a.to_vec(), &b.to_vec(), *delay) - expected).norm()
            }
            other => panic!("{other:?}"),
        };
        // The replaced outputs converge slowly for an input with a single frequency
        assert!(error(&result) < 1e-3, "{}", error(&result));
        let config = EnhancedSysIdConfig {
            outlier_detection: false,
            ..config
        };
        let plain = enhanced_system_identification(&input, &output, &config).expect("plain");
        assert!(error(&plain) > 1e-2, "{}", error(&plain));
        assert!(result.validation.fit_percentage > 85.0);
    }
    #[test]
    fn test_simd_optimization() {
        let n = 1000;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.01).sin());
        let mut output = Array1::zeros(n);
        for i in 1..n {
            output[i] = 0.9 * output[i - 1] + 0.2 * input[i - 1];
        }
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::ARX,
            parallel: true,
            max_order: 2,
            ..Default::default()
        };
        let result =
            simd_optimized_identification(&input, &output, &config).expect("Operation failed");
        assert!(matches!(result.model, SystemModel::ARX { .. }));
        assert!(result.validation.fit_percentage > 85.0);
        assert!(result.diagnostics.computation_time > 0);
    }
    #[test]
    fn test_mimo_identification() {
        let n = 100;
        let inputs = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                (i as f64 * 0.1).sin()
            } else {
                (i as f64 * 0.1).cos()
            }
        });
        let outputs = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                if i > 0 {
                    0.8 * i as f64 + 0.2 * inputs[[i - 1, 0]]
                } else {
                    0.0
                }
            } else {
                if i > 0 {
                    0.7 * i as f64 + 0.3 * inputs[[i - 1, 1]]
                } else {
                    0.0
                }
            }
        });
        let config = EnhancedSysIdConfig {
            model_structure: ModelStructure::ARX,
            max_order: 2,
            ..Default::default()
        };
        let results =
            mimo_system_identification(&inputs, &outputs, &config).expect("Operation failed");
        assert_eq!(results.len(), 2);
        // ARX models with two inputs, as state space models
        for result in results {
            assert!(matches!(result.model, SystemModel::StateSpace(ref ss) if ss.n_inputs == 2));
        }
    }

    #[test]
    fn two_inputs_are_separated() {
        let mut state = 4711_u64;
        let n = 300;
        let inputs = Array2::from_shape_fn((n, 2), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as f64 / u64::MAX as f64 - 0.5
        });
        let mut outputs = Array2::from_elem((n, 1), 7.0);
        let mut y = vec![0.0; n];
        for t in 2..n {
            y[t] = 1.2 * y[t - 1] - 0.5 * y[t - 2] + 0.7 * inputs[[t - 1, 0]]
                - 0.4 * inputs[[t - 2, 1]];
            outputs[[t, 0]] += y[t];
        }
        let results =
            mimo_system_identification(&inputs, &outputs, &EnhancedSysIdConfig::default())
                .expect("identification");
        let found = &results[0].parameters.values;
        for (found, planted) in found.iter().zip([-1.2, 0.5, 0.7, 0.0, 0.0, -0.4]) {
            assert!((found - planted).abs() < 1e-9, "{found} {planted}");
        }
        let SystemModel::StateSpace(ref ss) = results[0].model else {
            panic!("{:?}", results[0].model);
        };
        let simulated = simulate_state_space(ss, &inputs).expect("simulation");
        for t in 60..n {
            assert!((simulated[t] - y[t]).abs() < 1e-6);
        }
    }
    #[test]
    fn test_adaptive_identifier() {
        let mut identifier = AdaptiveIdentifier::new(EnhancedSysIdConfig::default());
        let n = 100;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.1).sin());
        let mut output = Array1::zeros(n);
        for i in 1..n {
            let coeff = if i < 50 { 0.8 } else { 0.6 };
            output[i] = coeff * output[i - 1] + 0.2 * input[i - 1];
        }
        let input1 = input.slice(scirs2_core::ndarray::s![..50]).to_owned();
        let output1 = output.slice(scirs2_core::ndarray::s![..50]).to_owned();
        let adapted1 = identifier
            .update_model(&input1, &output1)
            .expect("Operation failed");
        assert!(adapted1);
        let input2 = input.slice(scirs2_core::ndarray::s![50..]).to_owned();
        let output2 = output.slice(scirs2_core::ndarray::s![50..]).to_owned();
        let _adapted2 = identifier
            .update_model(&input2, &output2)
            .expect("Operation failed");
        assert!(identifier.get_current_model().is_some());
    }
    #[test]
    fn test_model_selection() {
        let n = 200;
        let input = Array1::from_shape_fn(n, |i| (i as f64 * 0.05).sin());
        let mut output = Array1::zeros(n);
        for i in 2..n {
            output[i] = 0.7 * output[i - 1] - 0.1 * output[i - 2] + 0.5 * input[i - 1];
        }
        let candidates = vec![
            ModelStructure::ARX,
            ModelStructure::ARMAX,
            ModelStructure::OE,
        ];
        let (best_structure, best_result) =
            advanced_model_selection(&input, &output, &candidates).expect("Operation failed");
        assert!(matches!(
            best_structure,
            ModelStructure::ARX | ModelStructure::ARMAX | ModelStructure::OE
        ));
        assert!(best_result.validation.fit_percentage > 70.0);
    }
}
