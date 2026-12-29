//! Sensitivity analysis tools
//!
//! This module provides tools for analyzing how solutions depend on parameters,
//! including local sensitivity analysis and global sensitivity indices.

use crate::common::IntegrateFloat;
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::{solve_ivp, ODEOptions};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::random::digital_net::{digits_to_unit, DigitalNet};
use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::HashMap;

// Type alias for complex return type
type SensitivityResult<F> = IntegrateResult<(HashMap<usize, Array1<F>>, HashMap<usize, Array1<F>>)>;

/// Solution of an initial value problem at the given times, one row per time
///
/// The times must rise and lie between the start time and the end time.
fn solve_at<F, Sys>(
    system: Sys,
    y0: Array1<F>,
    t_span: (F, F),
    times: ArrayView1<F>,
    options: &Option<ODEOptions<F>>,
) -> IntegrateResult<Array2<F>>
where
    F: IntegrateFloat + std::default::Default,
    Sys: Fn(F, ArrayView1<F>) -> Array1<F> + Clone,
{
    let mut solution = Array2::zeros((times.len(), y0.len()));
    let mut time = t_span.0;
    let mut state = y0;
    for (i, &next) in times.iter().enumerate() {
        if !(next >= time && next <= t_span.1) {
            return Err(IntegrateError::ValueError(format!(
                "evaluation times must rise from {} to {} at most, got {next} after {time}",
                t_span.0, t_span.1
            )));
        }
        if next > time {
            let part = solve_ivp(system.clone(), [time, next], state, options.clone())?;
            if !part.success {
                return Err(IntegrateError::ConvergenceError(
                    part.message.unwrap_or_else(|| {
                        format!("the integration stopped before the time {next}")
                    }),
                ));
            }
            state = part.y.last().cloned().ok_or_else(|| {
                IntegrateError::ComputationError("the solver returned no state".to_string())
            })?;
            time = next;
        }
        solution.row_mut(i).assign(&state);
    }
    Ok(solution)
}

/// Two independent samples of the parameters: the first and the second half of
/// the coordinates of a randomly scrambled Sobol' sequence
fn sample_pair<F: IntegrateFloat>(
    bounds: &[(F, F)],
    n_samples: usize,
    seed: Option<u64>,
) -> IntegrateResult<(Array2<F>, Array2<F>)> {
    if n_samples < 2 {
        return Err(IntegrateError::ValueError(
            "at least two samples are necessary".to_string(),
        ));
    }
    let mut net = DigitalNet::sobol(2 * bounds.len())
        .map_err(|e| IntegrateError::ValueError(e.to_string()))?;
    let seed = seed.unwrap_or_else(scirs2_core::random::random::<u64>);
    net.scramble(&mut StdRng::seed_from_u64(seed));
    let half = |first: usize| {
        Array2::from_shape_fn((n_samples, bounds.len()), |(i, j)| {
            let (low, high) = bounds[j];
            let u = digits_to_unit(net.digits(i as u64, first + j));
            low + (high - low) * F::from(u).unwrap_or_else(F::zero)
        })
    };
    Ok((half(0), half(bounds.len())))
}

/// Variance-based indices of one parameter: `(first order, total)`
///
/// `y_c` belongs to the sample B with the parameter taken from A. First order:
/// the estimator of Saltelli et al. (2010); total: the one of Jansen (1999). A
/// constant output has the indices zero.
fn variance_indices<F: IntegrateFloat>(y_a: &[F], y_b: &[F], y_c: &[F]) -> (F, F) {
    let n = F::from(y_a.len()).unwrap_or_else(F::one);
    let two = F::one() + F::one();
    let all = || y_a.iter().chain(y_b);
    let mean = all().fold(F::zero(), |sum, &y| sum + y) / (two * n);
    let variance = all().fold(F::zero(), |sum, &y| sum + (y - mean) * (y - mean)) / (two * n);
    if variance <= (F::epsilon() * mean).powi(2) {
        return (F::zero(), F::zero());
    }
    let (mut first, mut total) = (F::zero(), F::zero());
    for ((&a, &b), &c) in y_a.iter().zip(y_b).zip(y_c) {
        first += (a - mean) * (c - b);
        total += (b - c) * (b - c);
    }
    (first / (n * variance), total / (two * n * variance))
}

/// Parameter sensitivity information
#[derive(Clone)]
pub struct ParameterSensitivity<F: IntegrateFloat> {
    /// Parameter name
    pub name: String,
    /// Parameter index
    pub index: usize,
    /// Nominal value
    pub nominal_value: F,
    /// Sensitivity matrix (∂y/∂p)
    pub sensitivity: Array2<F>,
    /// Time points
    pub t_eval: Array1<F>,
}

/// Sensitivity analysis results
pub struct SensitivityAnalysis<F: IntegrateFloat> {
    /// Solution at nominal parameters
    pub nominal_solution: Array2<F>,
    /// Time points
    pub t_eval: Array1<F>,
    /// Parameter sensitivities
    pub sensitivities: Vec<ParameterSensitivity<F>>,
    /// First-order sensitivity indices (if computed)
    pub first_order_indices: Option<HashMap<String, Array1<F>>>,
    /// Total sensitivity indices (if computed)
    pub total_indices: Option<HashMap<String, Array1<F>>>,
}

impl<F: IntegrateFloat> SensitivityAnalysis<F> {
    /// Get sensitivity for a specific parameter
    pub fn get_sensitivity(&self, paramname: &str) -> Option<&ParameterSensitivity<F>> {
        self.sensitivities.iter().find(|s| s.name == paramname)
    }

    /// Compute relative sensitivities
    pub fn relative_sensitivities(&self) -> IntegrateResult<HashMap<String, Array2<F>>> {
        let mut result = HashMap::new();

        for sens in &self.sensitivities {
            let mut rel_sens = sens.sensitivity.clone();

            // Compute S_ij = (p_j / y_i) * (∂y_i/∂p_j)
            for i in 0..rel_sens.nrows() {
                for j in 0..rel_sens.ncols() {
                    let y_nominal = self.nominal_solution[[i, j]];
                    if y_nominal.abs() > F::epsilon() {
                        rel_sens[[i, j]] *= sens.nominal_value / y_nominal;
                    }
                }
            }

            result.insert(sens.name.clone(), rel_sens);
        }

        Ok(result)
    }

    /// Compute time-averaged sensitivities
    pub fn time_averaged_sensitivities(&self) -> HashMap<String, Array1<F>> {
        let mut result = HashMap::new();
        let n_time = self.t_eval.len();

        for sens in &self.sensitivities {
            let n_states = sens.sensitivity.ncols();
            let mut avg_sens = Array1::zeros(n_states);

            // Compute time average for each state variable
            for j in 0..n_states {
                let mut sum = F::zero();
                for i in 0..n_time {
                    sum += sens.sensitivity[[i, j]].abs();
                }
                avg_sens[j] = sum / F::from(n_time).expect("Failed to convert to float");
            }

            result.insert(sens.name.clone(), avg_sens);
        }

        result
    }
}

/// Compute sensitivities using forward sensitivity analysis
///
/// The solution and all sensitivities are given at the times `t_eval`, or, if
/// there are none, at the steps of the solver for the nominal parameters.
#[allow(dead_code)]
pub fn compute_sensitivities<F, SysFunc, ParamFunc>(
    system: SysFunc,
    _parameters: ParamFunc,
    param_names: Vec<String>,
    nominal_params: ArrayView1<F>,
    y0: ArrayView1<F>,
    t_span: (F, F),
    t_eval: Option<ArrayView1<F>>,
    options: Option<ODEOptions<F>>,
) -> IntegrateResult<SensitivityAnalysis<F>>
where
    F: IntegrateFloat + std::default::Default,
    SysFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F> + Clone,
    ParamFunc: Fn(usize) -> Array1<F>,
{
    let n_states = y0.len();
    let n_params = nominal_params.len();

    if param_names.len() != n_params {
        return Err(IntegrateError::ValueError(
            "Number of parameter _names must match number of _parameters".to_string(),
        ));
    }

    // Solve nominal system
    let nominal_system = |t: F, y: ArrayView1<F>| system(t, y, nominal_params);
    let t_points = match t_eval {
        Some(times) => times.to_owned(),
        None => Array1::from_vec(
            solve_ivp(
                nominal_system,
                [t_span.0, t_span.1],
                y0.to_owned(),
                options.clone(),
            )?
            .t,
        ),
    };
    let nominal_solution = solve_at(
        nominal_system,
        y0.to_owned(),
        t_span,
        t_points.view(),
        &options,
    )?;

    // Compute sensitivities for each parameter
    let mut sensitivities = Vec::new();

    for (param_idx, param_name) in param_names.iter().enumerate() {
        // Create augmented system for sensitivity equations
        let augmented_dim = n_states * (1 + 1); // States + sensitivity matrix
        let mut y0_aug = Array1::zeros(augmented_dim);

        // Initial conditions: y(0) and S(0) = 0
        y0_aug
            .slice_mut(scirs2_core::ndarray::s![0..n_states])
            .assign(&y0);

        let system_clone = system.clone();
        let params = nominal_params.to_owned();

        // Augmented system: [dy/dt; dS/dt]
        let augmented_system = move |t: F, y_aug: ArrayView1<F>| -> Array1<F> {
            let y = y_aug.slice(scirs2_core::ndarray::s![0..n_states]);
            let s = y_aug
                .slice(scirs2_core::ndarray::s![n_states..])
                .to_owned()
                .into_shape_with_order((n_states,))
                .expect("Failed to integrate");

            // Compute f(t, y, p)
            let f = system_clone(t, y, params.view());

            // Compute ∂f/∂y using finite differences
            let step = |x: F| F::epsilon().sqrt() * x.abs().max(F::one());
            let mut df_dy = Array2::zeros((n_states, n_states));

            for j in 0..n_states {
                let mut y_pert = y.to_owned();
                let eps = step(y[j]);
                y_pert[j] += eps;
                let f_pert = system_clone(t, y_pert.view(), params.view());

                for i in 0..n_states {
                    df_dy[[i, j]] = (f_pert[i] - f[i]) / eps;
                }
            }

            // Compute ∂f/∂p for the current parameter
            let mut params_pert = params.to_owned();
            let eps = step(params[param_idx]);
            params_pert[param_idx] += eps;
            let f_pert = system_clone(t, y, params_pert.view());
            let df_dp = (f_pert - &f) / eps;

            // dS/dt = ∂f/∂y * S + ∂f/∂p
            let ds_dt = df_dy.dot(&s) + df_dp;

            // Combine derivatives
            let mut result = Array1::zeros(augmented_dim);
            result
                .slice_mut(scirs2_core::ndarray::s![0..n_states])
                .assign(&f);
            result
                .slice_mut(scirs2_core::ndarray::s![n_states..])
                .assign(&ds_dt);

            result
        };

        // Solve augmented system
        let augmented = solve_at(augmented_system, y0_aug, t_span, t_points.view(), &options)?;
        let sensitivity = augmented
            .slice(scirs2_core::ndarray::s![.., n_states..])
            .to_owned();

        sensitivities.push(ParameterSensitivity {
            name: param_name.clone(),
            index: param_idx,
            nominal_value: nominal_params[param_idx],
            sensitivity,
            t_eval: t_points.clone(),
        });
    }

    Ok(SensitivityAnalysis {
        nominal_solution,
        t_eval: t_points,
        sensitivities,
        first_order_indices: None,
        total_indices: None,
    })
}

/// Compute local sensitivity indices at a specific time
#[allow(dead_code)]
pub fn local_sensitivity_indices<F: IntegrateFloat>(
    analysis: &SensitivityAnalysis<F>,
    time_index: usize,
) -> IntegrateResult<HashMap<String, Array1<F>>> {
    let n_states = analysis.nominal_solution.ncols();
    let mut indices = HashMap::new();

    for sens in &analysis.sensitivities {
        let mut param_indices = Array1::zeros(n_states);

        for j in 0..n_states {
            let y_nominal = analysis.nominal_solution[[time_index, j]];
            let s_ij = sens.sensitivity[[time_index, j]];

            if y_nominal.abs() > F::epsilon() {
                // Normalized sensitivity _index
                param_indices[j] = (s_ij * sens.nominal_value / y_nominal).abs();
            }
        }

        indices.insert(sens.name.clone(), param_indices);
    }

    Ok(indices)
}

/// Sobol indices for global sensitivity analysis
pub struct SobolIndices<F: IntegrateFloat> {
    /// First-order indices S_i
    pub first_order: HashMap<String, F>,
    /// Total indices S_Ti
    pub total: HashMap<String, F>,
    /// Second-order indices S_ij (optional)
    pub second_order: Option<HashMap<(String, String), F>>,
}

/// Variance-based sensitivity analysis using Sobol method
pub struct SobolAnalysis<F: IntegrateFloat> {
    /// Number of samples
    n_samples: usize,
    /// Parameter bounds
    param_bounds: Vec<(F, F)>,
    /// Random seed for reproducibility
    seed: Option<u64>,
}

impl<F: IntegrateFloat> SobolAnalysis<F> {
    /// Create a new Sobol analysis
    pub fn new(n_samples: usize, param_bounds: Vec<(F, F)>) -> Self {
        SobolAnalysis {
            n_samples,
            param_bounds,
            seed: None,
        }
    }

    /// Set random seed for reproducibility
    pub fn with_seed(&mut self, seed: u64) -> &mut Self {
        self.seed = Some(seed);
        self
    }

    /// Compute Sobol indices
    ///
    /// `n_samples (n + 2)` evaluations of the model for `n` parameters that are
    /// uniformly distributed within their bounds. Take a power of two for
    /// `n_samples`.
    pub fn compute_indices<Func>(
        &self,
        model: Func,
        param_names: Vec<String>,
    ) -> IntegrateResult<SobolIndices<F>>
    where
        Func: Fn(ArrayView1<F>) -> IntegrateResult<F> + Sync + Send,
    {
        let n_params = self.param_bounds.len();
        if param_names.len() != n_params {
            return Err(IntegrateError::ValueError(
                "Number of parameter _names must match bounds".to_string(),
            ));
        }

        let (a, b) = sample_pair(&self.param_bounds, self.n_samples, self.seed)?;
        let evaluate = |points: &Array2<F>| {
            points
                .rows()
                .into_iter()
                .map(&model)
                .collect::<IntegrateResult<Vec<F>>>()
        };
        let y_a = evaluate(&a)?;
        let y_b = evaluate(&b)?;

        let mut first_order = HashMap::new();
        let mut total = HashMap::new();
        for (i, name) in param_names.iter().enumerate() {
            let mut mixed = b.clone();
            mixed.column_mut(i).assign(&a.column(i));
            let (first, all) = variance_indices(&y_a, &y_b, &evaluate(&mixed)?);
            // The estimates may leave the range of the indices a little.
            first_order.insert(name.clone(), first.max(F::zero()).min(F::one()));
            total.insert(name.clone(), all.max(F::zero()).min(F::one()));
        }

        Ok(SobolIndices {
            first_order,
            total,
            second_order: None,
        })
    }
}

/// Extended Fourier Amplitude Sensitivity Test (eFAST)
///
/// Saltelli, Tarantola and Chan (1999): the parameters move along a curve
/// `x_j = 1/2 + asin(sin(w_j s)) / pi`, one of them with a high frequency. Its first
/// order index is the share of the variance of the model at this frequency and
/// its harmonics.
pub struct EFAST<F: IntegrateFloat> {
    /// Number of samples
    n_samples: usize,
    /// Parameter bounds
    param_bounds: Vec<(F, F)>,
    /// Interference factor
    interference_factor: usize,
}

impl<F: IntegrateFloat> EFAST<F> {
    /// Create a new eFAST analysis with `n_samples` points per parameter
    pub fn new(n_samples: usize, param_bounds: Vec<(F, F)>) -> Self {
        EFAST {
            n_samples,
            param_bounds,
            interference_factor: 4,
        }
    }

    /// Set interference factor: the number of harmonics that are added up
    pub fn with_interference_factor(&mut self, factor: usize) -> &mut Self {
        self.interference_factor = factor;
        self
    }

    /// Compute the first order indices of all parameters
    ///
    /// # Errors
    ///
    /// If there are not more than `4 m^2` samples for the interference factor `m`:
    /// the frequencies of the parameters could not be told apart.
    pub fn compute_indices<Func>(
        &self,
        model: Func,
        param_names: Vec<String>,
    ) -> IntegrateResult<HashMap<String, F>>
    where
        Func: Fn(ArrayView1<F>) -> IntegrateResult<F>,
    {
        let n_params = self.param_bounds.len();
        if param_names.len() != n_params {
            return Err(IntegrateError::ValueError(
                "Number of parameter _names must match bounds".to_string(),
            ));
        }
        let harmonics = self.interference_factor;
        if harmonics == 0 || self.n_samples <= 4 * harmonics * harmonics {
            return Err(IntegrateError::ValueError(format!(
                "eFAST needs more than {} samples and a positive interference factor",
                4 * harmonics * harmonics
            )));
        }

        let omega = (self.n_samples - 1) / (2 * harmonics);
        let mut indices = HashMap::new();
        for (i, name) in param_names.iter().enumerate() {
            let mut y_values = Vec::with_capacity(self.n_samples);
            for sample in self.generate_samples(i, omega) {
                y_values.push(model(sample.view())?);
            }
            indices.insert(name.clone(), self.first_order(&y_values, omega));
        }
        Ok(indices)
    }

    /// Generate parameter samples using search curve
    fn generate_samples(&self, param_index: usize, omega: usize) -> Vec<Array1<F>> {
        // The other parameters share the frequencies up to this one.
        let highest = (omega / (2 * self.interference_factor)).max(1);
        let others = self.param_bounds.len().saturating_sub(1);
        let frequency = |j: usize| {
            if j == param_index {
                return omega;
            }
            let rank = if j < param_index { j } else { j - 1 };
            if highest >= others && others > 1 {
                1 + rank * (highest - 1) / (others - 1)
            } else {
                1 + rank % highest
            }
        };
        (0..self.n_samples)
            .map(|k| {
                Array1::from_shape_fn(self.param_bounds.len(), |j| {
                    let (low, high) = self.param_bounds[j];
                    // The phase is a different one for each parameter, so that
                    // equal frequencies do not give equal parameters.
                    let turns = (frequency(j) * k) as f64 / self.n_samples as f64
                        + (j as f64 * 0.618_033_988_749_894_9).fract();
                    let angle = 2.0 * std::f64::consts::PI * turns;
                    let x = 0.5 + angle.sin().asin() / std::f64::consts::PI;
                    low + (high - low) * F::from(x).unwrap_or_else(F::zero)
                })
            })
            .collect()
    }

    /// Share of the variance at the frequency and its harmonics
    fn first_order(&self, y_values: &[F], omega: usize) -> F {
        let n = y_values.len();
        let y: Vec<f64> = y_values
            .iter()
            .map(|y| y.to_f64().unwrap_or(f64::NAN))
            .collect();
        let mean = y.iter().sum::<f64>() / n as f64;
        let variance = y.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n as f64;
        if variance <= (f64::EPSILON * mean).powi(2) {
            return F::zero();
        }
        let mut part = 0.0;
        for harmonic in 1..=self.interference_factor {
            let (mut cosine, mut sine) = (0.0, 0.0);
            for (k, y) in y.iter().enumerate() {
                let turns = (harmonic * omega * k % n) as f64 / n as f64;
                let (s, c) = (2.0 * std::f64::consts::PI * turns).sin_cos();
                cosine += (y - mean) * c;
                sine += (y - mean) * s;
            }
            part += 2.0 * (cosine * cosine + sine * sine) / (n * n) as f64;
        }
        F::from(part / variance).unwrap_or_else(F::nan)
    }
}

/// Parameter sensitivity ranking
#[allow(dead_code)]
pub fn rank_parameters<F: IntegrateFloat>(analysis: &SensitivityAnalysis<F>) -> Vec<(String, F)> {
    let averaged = analysis.time_averaged_sensitivities();
    let mut rankings: Vec<(String, F)> = Vec::new();

    for (name, sens) in averaged {
        // Use norm of sensitivity vector as ranking metric
        let mut norm = F::zero();
        for &s in sens.iter() {
            norm += s * s;
        }
        norm = norm.sqrt();
        rankings.push((name, norm));
    }

    // Sort by sensitivity (descending)
    rankings.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    rankings
}

/// Compute sensitivity-based parameter subset selection
#[allow(dead_code)]
pub fn select_important_parameters<F: IntegrateFloat>(
    analysis: &SensitivityAnalysis<F>,
    threshold: F,
) -> Vec<String> {
    let rankings = rank_parameters(analysis);
    let mut important = Vec::new();

    // Compute total sensitivity
    let total: F = rankings
        .iter()
        .map(|(_, s)| *s)
        .fold(F::zero(), |acc, x| acc + x);

    if total > F::epsilon() {
        let mut cumulative = F::zero();

        for (name, sens) in rankings {
            cumulative += sens;
            important.push(name);

            // Stop when we've captured threshold fraction of total sensitivity
            if cumulative / total >= threshold {
                break;
            }
        }
    }

    important
}

/// Global sensitivity analysis using Sobol indices
pub struct SobolSensitivity<F: IntegrateFloat> {
    /// Number of parameters
    n_params: usize,
    /// Number of samples
    n_samples: usize,
    /// Parameter bounds
    param_bounds: Vec<(F, F)>,
}

impl<F: IntegrateFloat + std::default::Default> SobolSensitivity<F> {
    /// Create a new Sobol sensitivity analyzer
    pub fn new(param_bounds: Vec<(F, F)>, n_samples: usize) -> Self {
        SobolSensitivity {
            n_params: param_bounds.len(),
            n_samples,
            param_bounds,
        }
    }

    /// Generate Sobol sample matrices
    ///
    /// Two independent samples from one randomly scrambled Sobol' sequence with
    /// twice as many coordinates as parameters.
    ///
    /// # Panics
    ///
    /// If there are fewer than two samples, or not 1 to 10,600 parameters.
    pub fn generate_samples(&self) -> (Array2<F>, Array2<F>) {
        match sample_pair(&self.param_bounds, self.n_samples, None) {
            Ok(samples) => samples,
            Err(error) => panic!("{error}"),
        }
    }

    /// Compute first-order and total Sobol indices
    ///
    /// Each array holds the indices of all states at the first time of `t_eval`,
    /// then those at the second time, and so on. A state that does not depend on
    /// any parameter has the indices zero.
    pub fn compute_indices<Func, SysFunc>(
        &self,
        system: SysFunc,
        y0_func: Func,
        t_span: (F, F),
        t_eval: ArrayView1<F>,
        options: Option<ODEOptions<F>>,
    ) -> SensitivityResult<F>
    where
        Func: Fn(ArrayView1<F>) -> Array1<F>,
        SysFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F> + Clone,
    {
        let (a_matrix, b_matrix) = sample_pair(&self.param_bounds, self.n_samples, None)?;

        // One vector of samples per output
        let outputs = |samples: &Array2<F>| -> IntegrateResult<Vec<Vec<F>>> {
            let mut columns: Vec<Vec<F>> = Vec::new();
            for params in samples.rows() {
                let solution = solve_at(
                    |t, y: ArrayView1<F>| system(t, y, params),
                    y0_func(params),
                    t_span,
                    t_eval,
                    &options,
                )?;
                columns.resize(solution.len(), Vec::with_capacity(self.n_samples));
                for (column, &value) in columns.iter_mut().zip(solution.iter()) {
                    column.push(value);
                }
            }
            Ok(columns)
        };
        let y_a = outputs(&a_matrix)?;
        let y_b = outputs(&b_matrix)?;

        let mut first_order_indices = HashMap::new();
        let mut total_indices = HashMap::new();
        for param_idx in 0..self.n_params {
            let mut mixed = b_matrix.clone();
            mixed
                .column_mut(param_idx)
                .assign(&a_matrix.column(param_idx));
            let y_c = outputs(&mixed)?;
            let (first, total): (Vec<F>, Vec<F>) = y_a
                .iter()
                .zip(&y_b)
                .zip(&y_c)
                .map(|((a, b), c)| variance_indices(a, b, c))
                .unzip();
            first_order_indices.insert(param_idx, Array1::from_vec(first));
            total_indices.insert(param_idx, Array1::from_vec(total));
        }

        Ok((first_order_indices, total_indices))
    }
}

/// Morris screening method for parameter sensitivity
pub struct MorrisScreening<F: IntegrateFloat> {
    /// Number of parameters
    n_params: usize,
    /// Number of trajectories
    n_trajectories: usize,
    /// Step size
    delta: F,
    /// Parameter bounds
    param_bounds: Vec<(F, F)>,
    /// Grid levels
    grid_levels: usize,
}

impl<F: IntegrateFloat> MorrisScreening<F> {
    /// Create a new Morris screening analyzer
    pub fn new(param_bounds: Vec<(F, F)>, n_trajectories: usize, delta: F) -> Self {
        MorrisScreening {
            n_params: param_bounds.len(),
            n_trajectories,
            delta,
            param_bounds,
            grid_levels: 4,
        }
    }

    /// Create a new Morris screening analysis (legacy compatibility)
    pub fn new_simple(n_trajectories: usize, param_bounds: Vec<(F, F)>) -> Self {
        MorrisScreening {
            n_params: param_bounds.len(),
            n_trajectories,
            delta: F::from(0.1).expect("Failed to convert constant to float"),
            param_bounds,
            grid_levels: 4,
        }
    }

    /// Set number of grid levels: the trajectories start at points of a grid with
    /// this number of equally spaced values per parameter, or, with fewer than two
    /// levels, anywhere
    pub fn with_grid_levels(mut self, levels: usize) -> Self {
        self.grid_levels = levels;
        self
    }

    /// Generate Morris trajectories
    pub fn generate_trajectories(&self) -> Vec<Array2<F>> {
        use scirs2_core::random::seq::SliceRandom;
        let mut rng = scirs2_core::random::rng();

        let mut trajectories = Vec::new();

        for _ in 0..self.n_trajectories {
            let mut trajectory = Array2::zeros((self.n_params + 1, self.n_params));

            // Generate base point
            for j in 0..self.n_params {
                let (lower, upper) = self.param_bounds[j];
                let u = if self.grid_levels > 1 {
                    rng.random_range(0..self.grid_levels) as f64 / (self.grid_levels - 1) as f64
                } else {
                    rng.random::<f64>()
                };
                trajectory[[0, j]] =
                    lower + (upper - lower) * F::from(u).expect("Failed to convert to float");
            }

            // Generate trajectory by changing one parameter at a time
            let mut param_order: Vec<usize> = (0..self.n_params).collect();
            param_order.shuffle(&mut rng);

            for (i, &param_idx) in param_order.iter().enumerate() {
                // Copy previous point
                for j in 0..self.n_params {
                    trajectory[[i + 1, j]] = trajectory[[i, j]];
                }

                // Change one parameter
                let (lower, upper) = self.param_bounds[param_idx];
                let range = upper - lower;
                let direction = if rng.random::<bool>() {
                    F::one()
                } else {
                    -F::one()
                };
                let mut next = trajectory[[i, param_idx]] + direction * self.delta * range;
                if next < lower || next > upper {
                    next = trajectory[[i, param_idx]] - direction * self.delta * range;
                }
                trajectory[[i + 1, param_idx]] = next;

                // Ensure within bounds, also for steps longer than half the range
                trajectory[[i + 1, param_idx]] =
                    trajectory[[i + 1, param_idx]].max(lower).min(upper);
            }

            trajectories.push(trajectory);
        }

        trajectories
    }

    /// Compute elementary effects from pre-generated trajectories
    pub fn compute_effects<Func>(
        &self,
        model: Func,
        trajectories: &[Array2<F>],
    ) -> IntegrateResult<(Array1<F>, Array1<F>)>
    where
        Func: Fn(ArrayView1<F>) -> IntegrateResult<F>,
    {
        let mut elementary_effects = vec![Vec::new(); self.n_params];

        for trajectory in trajectories {
            for i in 0..self.n_params {
                let y_before = model(trajectory.row(i))?;
                let y_after = model(trajectory.row(i + 1))?;

                // Find which parameter changed
                for j in 0..self.n_params {
                    if (trajectory[[i + 1, j]] - trajectory[[i, j]]).abs() > F::epsilon() {
                        let effect =
                            (y_after - y_before) / (trajectory[[i + 1, j]] - trajectory[[i, j]]);
                        elementary_effects[j].push(effect);
                        break;
                    }
                }
            }
        }

        // Compute mean and standard deviation of elementary effects
        let mut mu = Array1::zeros(self.n_params);
        let mut sigma = Array1::zeros(self.n_params);

        for j in 0..self.n_params {
            let effects = &elementary_effects[j];
            let n = F::from(effects.len()).expect("Operation failed");

            // Mean of absolute effects (mu*)
            let sum_abs: F = effects
                .iter()
                .map(|&e| e.abs())
                .fold(F::zero(), |acc, x| acc + x);
            mu[j] = sum_abs / n;

            // Standard deviation
            let mean: F = effects.iter().fold(F::zero(), |acc, &x| acc + x) / n;
            let variance: F = effects
                .iter()
                .map(|&e| (e - mean) * (e - mean))
                .fold(F::zero(), |acc, x| acc + x)
                / n;
            sigma[j] = variance.sqrt();
        }

        Ok((mu, sigma))
    }

    /// Compute elementary effects with parameter names (legacy compatibility)
    pub fn compute_effects_named<Func>(
        &self,
        model: Func,
        param_names: Vec<String>,
    ) -> IntegrateResult<HashMap<String, (F, F)>>
    where
        Func: Fn(ArrayView1<F>) -> IntegrateResult<F>,
    {
        let n_params = self.param_bounds.len();
        if param_names.len() != n_params {
            return Err(IntegrateError::ValueError(
                "Number of parameter _names must match bounds".to_string(),
            ));
        }

        let trajectories = self.generate_trajectories();
        let (_, sigma) = self.compute_effects(&model, &trajectories)?;
        let signed = self.mean_effects(&model, &trajectories)?;
        Ok(param_names
            .into_iter()
            .enumerate()
            .map(|(j, name)| (name, (signed[j].abs(), sigma[j])))
            .collect())
    }

    /// Mean of the elementary effects with their signs
    fn mean_effects<Func>(
        &self,
        model: &Func,
        trajectories: &[Array2<F>],
    ) -> IntegrateResult<Array1<F>>
    where
        Func: Fn(ArrayView1<F>) -> IntegrateResult<F>,
    {
        let mut sum = Array1::zeros(self.n_params);
        let mut count = vec![0_usize; self.n_params];
        for trajectory in trajectories {
            for i in 0..self.n_params {
                let (p, q) = (trajectory.row(i), trajectory.row(i + 1));
                if let Some(j) = (0..self.n_params).find(|&j| p[j] != q[j]) {
                    sum[j] += (model(q)? - model(p)?) / (q[j] - p[j]);
                    count[j] += 1;
                }
            }
        }
        for (value, n) in sum.iter_mut().zip(count) {
            *value /= F::from(n).unwrap_or_else(F::nan);
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parameter_sensitivity() {
        // Simple linear ODE: dy/dt = -a*y
        let system =
            |_t: f64, y: ArrayView1<f64>, p: ArrayView1<f64>| Array1::from_vec(vec![-p[0] * y[0]]);

        let param_names = vec!["a".to_string()];
        let nominal_params = Array1::from_vec(vec![1.0]);
        let y0 = Array1::from_vec(vec![1.0]);
        let t_span = (0.0, 1.0);

        let analysis = compute_sensitivities(
            system,
            |_| Array1::from_vec(vec![1.0]),
            param_names,
            nominal_params.view(),
            y0.view(),
            t_span,
            None,
            None,
        );

        // Should complete without errors
        assert!(analysis.is_ok());
    }
}
