use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::s;
use scirs2_core::ndarray::{Array1, Array2, Array3, Axis};
use scirs2_core::random::{Rng, RngExt};
use scirs2_linalg::{cholesky, eigh, inv};
use statrs::statistics::Statistics;

// Kalman filtering module
//
// This module implements various Kalman filtering techniques for signal processing,
// including standard Kalman filter, extended Kalman filter, unscented Kalman filter,
// and ensemble Kalman filter.

#[allow(unused_imports)]
/// Configuration for Kalman filter
#[derive(Debug, Clone)]
pub struct KalmanConfig {
    /// Initial state covariance matrix
    pub initial_p: Option<Array2<f64>>,
    /// Process noise covariance matrix
    pub q: Option<Array2<f64>>,
    /// Measurement noise covariance matrix
    pub r: Option<Array2<f64>>,
    /// Control input matrix (optional)
    pub b: Option<Array2<f64>>,
    /// Process noise scaling
    pub process_noise_scale: f64,
    /// Measurement noise scaling
    pub measurement_noise_scale: f64,
    /// Whether to adapt the sizes of Q and R during filtering
    pub adaptive: bool,
    /// Window size for adaptive estimation
    pub adaptive_window: usize,
    /// Forgetting factor for adaptive estimation (0 < factor ≤ 1)
    pub forgetting_factor: f64,
}

/// Configuration for Unscented Kalman Filter
#[derive(Debug, Clone)]
pub struct UkfConfig {
    /// Spread parameter
    pub alpha: f64,
    /// Prior knowledge parameter (2 is optimal for Gaussian distributions)
    pub beta: f64,
    /// Secondary scaling parameter
    pub kappa: f64,
}

impl Default for UkfConfig {
    fn default() -> Self {
        Self {
            alpha: 1e-3, // Small alpha for stability
            beta: 2.0,   // Optimal for Gaussian distributions
            kappa: 0.0,  // Secondary scaling parameter
        }
    }
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            initial_p: None,
            q: None,
            r: None,
            b: None,
            process_noise_scale: 1e-4,
            measurement_noise_scale: 1e-2,
            adaptive: false,
            adaptive_window: 10,
            forgetting_factor: 0.95,
        }
    }
}

/// Kalman filter for state estimation
///
/// # Arguments
///
/// * `z` - Measurement signal
/// * `f` - State transition matrix
/// * `h` - Measurement matrix
/// * `initial_x` - Initial state estimate (optional)
/// * `config` - Kalman filter configuration
///
/// # Returns
///
/// * Estimated state at each time step
#[allow(dead_code)]
pub fn kalman_filter(
    z: &Array1<f64>,
    f: &Array2<f64>,
    h: &Array2<f64>,
    initial_x: Option<Array1<f64>>,
    config: &KalmanConfig,
) -> SignalResult<Array2<f64>> {
    Ok(filter_with_covariances(z, f, h, initial_x, config)?.states)
}

/// States of the Kalman filter with what the smoother needs
struct Filtered {
    states: Array2<f64>,
    covariances: Vec<Array2<f64>>,
    /// States and covariances before the measurement of each step
    predictions: Vec<(Array1<f64>, Array2<f64>)>,
}

fn filter_with_covariances(
    z: &Array1<f64>,
    f: &Array2<f64>,
    h: &Array2<f64>,
    initial_x: Option<Array1<f64>>,
    config: &KalmanConfig,
) -> SignalResult<Filtered> {
    let n_samples = z.len();
    let n_states = f.shape()[0];

    if h.shape()[0] != 1 {
        return Err(SignalError::DimensionMismatch(
            "Measurement matrix H must have one row for a signal of numbers".to_string(),
        ));
    }

    // Validate input dimensions
    if f.shape()[0] != f.shape()[1] {
        return Err(SignalError::DimensionMismatch(
            "State transition matrix F must be square".to_string(),
        ));
    }

    if h.shape()[1] != n_states {
        return Err(SignalError::DimensionMismatch(
            "Measurement matrix H must have same number of columns as states".to_string(),
        ));
    }

    // Initialize state estimate
    let mut x_state = match initial_x {
        Some(x0) => {
            if x0.len() != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Initial state dimension mismatch".to_string(),
                ));
            }
            x0
        }
        None => Array1::<f64>::zeros(n_states),
    };

    // Initialize state covariance
    let mut p = match &config.initial_p {
        Some(p0) => {
            if p0.shape()[0] != n_states || p0.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Initial covariance dimension mismatch".to_string(),
                ));
            }
            p0.clone()
        }
        None => Array2::<f64>::eye(n_states) * 1.0,
    };

    // Process noise covariance
    let q = match &config.q {
        Some(q) => {
            if q.shape()[0] != n_states || q.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Process noise covariance dimension mismatch".to_string(),
                ));
            }
            q.clone()
        }
        None => Array2::<f64>::eye(n_states) * config.process_noise_scale,
    };

    // Measurement noise covariance
    let r = match &config.r {
        Some(r) => {
            if r.shape()[0] != h.shape()[0] || r.shape()[1] != h.shape()[0] {
                return Err(SignalError::DimensionMismatch(
                    "Measurement noise covariance dimension mismatch".to_string(),
                ));
            }
            r.clone()
        }
        None => Array2::<f64>::eye(h.shape()[0]) * config.measurement_noise_scale,
    };

    // Prepare results
    let mut x_history = Array2::<f64>::zeros((n_samples, n_states));

    let mut covariances = Vec::with_capacity(n_samples);
    let mut predictions = Vec::with_capacity(n_samples);

    // Adaptive filtering variables
    let mut adaptive_q = q.clone();
    let mut adaptive_r = r.clone();
    let mut innovation_history: Vec<f64> = Vec::new();

    // Run Kalman filter
    for i in 0..n_samples {
        // Predict step
        let x_pred = f.dot(&x_state);
        let p_pred = f.dot(&p).dot(&f.t()) + &adaptive_q;

        // Update step
        let z_pred = h.dot(&x_pred);
        let z_value = z.slice(s![i]).to_owned();
        let innovation = &z_value - &z_pred;
        let innovation_cov = h.dot(&p_pred).dot(&h.t()) + &adaptive_r;

        // Kalman gain
        let k = match inv(&innovation_cov.view(), None) {
            Ok(inn_cov_inv) => p_pred.dot(&h.t()).dot(&inn_cov_inv),
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Failed to invert innovation covariance matrix".to_string(),
                ));
            }
        };

        // State and covariance update
        x_state = &x_pred + &k.dot(&innovation);
        p = &p_pred - &k.dot(&innovation_cov).dot(&k.t());

        // Store state
        for j in 0..n_states {
            x_history[[i, j]] = x_state[j];
        }

        covariances.push(p.clone());
        predictions.push((x_pred.clone(), p_pred));

        // Adaptive filtering (if enabled)
        if config.adaptive {
            // The innovations v of a filter with the right noise have the variance S and no correlation. With
            // the covariances C0 and C1 of v, the true covariance P H^T is K C0 plus what follows
            // from C1 = H F (P H^T - K C0) (Mehra, IEEE Trans. Autom. Control 15, 175, 1970). Only the sizes
            // of Q and R are adapted: P is supposed to be g times the present one.
            innovation_history.push(innovation[0]);
            if innovation_history.len() > config.adaptive_window.max(3) {
                innovation_history.remove(0);
            }
            let count = innovation_history.len() as f64;
            if innovation_history.len() >= 3 {
                let c0 = innovation_history.iter().map(|v| v * v).sum::<f64>() / count;
                let pairs = innovation_history.windows(2).map(|v| v[0] * v[1]);
                let c1 = pairs.sum::<f64>() / (count - 1.0);
                let s = innovation_cov[[0, 0]];
                let own = s - adaptive_r[[0, 0]];
                let next = h.dot(f).dot(&predictions[i].1).dot(&h.t())[[0, 0]];
                let mut g = c0 / s;
                if next.abs() > 1e-6 * own {
                    g += c1 / next;
                }
                let g = g.clamp(0.1, 10.0);
                let r_estimate = (c0 - g * own).max(0.01 * c0);
                let weight = config.forgetting_factor;
                adaptive_r.mapv_inplace(|r| r * (1.0 - weight) + r_estimate * weight);
                adaptive_q *= 1.0 + weight * (g - 1.0);
            }
        }
    }

    Ok(Filtered {
        states: x_history,
        covariances,
        predictions,
    })
}

/// Extended Kalman filter for nonlinear systems
///
/// # Arguments
///
/// * `z` - Measurement signal
/// * `f_func` - State transition function
/// * `h_func` - Measurement function
/// * `f_jacobian` - Jacobian of state transition function
/// * `h_jacobian` - Jacobian of measurement function
/// * `initial_x` - Initial state estimate
/// * `config` - Kalman filter configuration
///
/// # Returns
///
/// * Estimated state at each time step
#[allow(dead_code)]
pub fn extended_kalman_filter<F, H, FJ, HJ>(
    z: &Array2<f64>,
    f_func: F,
    h_func: H,
    f_jacobian: FJ,
    h_jacobian: HJ,
    initial_x: Array1<f64>,
    config: &KalmanConfig,
) -> SignalResult<Array2<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    H: Fn(&Array1<f64>) -> Array1<f64>,
    FJ: Fn(&Array1<f64>) -> Array2<f64>,
    HJ: Fn(&Array1<f64>) -> Array2<f64>,
{
    let n_samples = z.shape()[0];
    let n_states = initial_x.len();
    let n_measurements = z.shape()[1];

    // Initialize state estimate
    let mut x_state = initial_x;

    // Initialize state covariance
    let mut p = match &config.initial_p {
        Some(p0) => {
            if p0.shape()[0] != n_states || p0.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Initial covariance dimension mismatch".to_string(),
                ));
            }
            p0.clone()
        }
        None => Array2::<f64>::eye(n_states) * 1.0,
    };

    // Process noise covariance
    let q = match &config.q {
        Some(q) => {
            if q.shape()[0] != n_states || q.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Process noise covariance dimension mismatch".to_string(),
                ));
            }
            q.clone()
        }
        None => Array2::<f64>::eye(n_states) * config.process_noise_scale,
    };

    // Measurement noise covariance
    let r = match &config.r {
        Some(r) => {
            if r.shape()[0] != n_measurements || r.shape()[1] != n_measurements {
                return Err(SignalError::DimensionMismatch(
                    "Measurement noise covariance dimension mismatch".to_string(),
                ));
            }
            r.clone()
        }
        None => Array2::<f64>::eye(n_measurements) * config.measurement_noise_scale,
    };

    // Prepare results
    let mut x_history = Array2::<f64>::zeros((n_samples, n_states));

    // Run Extended Kalman filter
    for i in 0..n_samples {
        // Predict step
        let x_pred = f_func(&x_state);
        let f_jac = f_jacobian(&x_state);
        let p_pred = f_jac.dot(&p).dot(&f_jac.t()) + &q;

        // Update step
        let z_pred = h_func(&x_pred);
        let h_jac = h_jacobian(&x_pred);
        let innovation = z.slice(s![i, ..]).to_owned() - z_pred;
        let innovation_cov = h_jac.dot(&p_pred).dot(&h_jac.t()) + &r;

        // Kalman gain
        let k = match inv(&innovation_cov.view(), None) {
            Ok(inn_cov_inv) => p_pred.dot(&h_jac.t()).dot(&inn_cov_inv),
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Failed to invert innovation covariance matrix".to_string(),
                ));
            }
        };

        // State and covariance update
        x_state = &x_pred + &k.dot(&innovation);
        p = &p_pred - &k.dot(&innovation_cov).dot(&k.t());

        // Store state
        for j in 0..n_states {
            x_history[[i, j]] = x_state[j];
        }
    }

    Ok(x_history)
}

/// Unscented Kalman filter for nonlinear systems
///
/// # Arguments
///
/// * `z` - Measurement signal
/// * `f_func` - State transition function
/// * `h_func` - Measurement function
/// * `initial_x` - Initial state estimate
/// * `config` - Kalman filter configuration
/// * `alpha` - Spread parameter
/// * `beta` - Prior knowledge parameter (2 is optimal for Gaussian distributions)
/// * `kappa` - Secondary scaling parameter
///
/// # Returns
///
/// * Estimated state at each time step
#[allow(dead_code)]
pub fn unscented_kalman_filter<F, H>(
    z: &Array2<f64>,
    f_func: F,
    h_func: H,
    initial_x: Array1<f64>,
    config: &KalmanConfig,
    ukf_config: Option<UkfConfig>,
) -> SignalResult<Array2<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    H: Fn(&Array1<f64>) -> Array1<f64>,
{
    let n_samples = z.shape()[0];
    let n_states = initial_x.len();
    let n_measurements = z.shape()[1];

    // Get UKF parameters
    let ukf_params = ukf_config.unwrap_or_default();
    let alpha = ukf_params.alpha;
    let beta = ukf_params.beta;
    let kappa = ukf_params.kappa;

    // Initialize state estimate
    let mut x_state = initial_x;

    // Initialize state covariance
    let mut p = match &config.initial_p {
        Some(p0) => {
            if p0.shape()[0] != n_states || p0.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Initial covariance dimension mismatch".to_string(),
                ));
            }
            p0.clone()
        }
        None => Array2::<f64>::eye(n_states) * 1.0,
    };

    // Process noise covariance
    let q = match &config.q {
        Some(q) => {
            if q.shape()[0] != n_states || q.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Process noise covariance dimension mismatch".to_string(),
                ));
            }
            q.clone()
        }
        None => Array2::<f64>::eye(n_states) * config.process_noise_scale,
    };

    // Measurement noise covariance
    let r = match &config.r {
        Some(r) => {
            if r.shape()[0] != n_measurements || r.shape()[1] != n_measurements {
                return Err(SignalError::DimensionMismatch(
                    "Measurement noise covariance dimension mismatch".to_string(),
                ));
            }
            r.clone()
        }
        None => Array2::<f64>::eye(n_measurements) * config.measurement_noise_scale,
    };

    // UKF parameters
    let lambda = alpha * alpha * (n_states as f64 + kappa) - n_states as f64;
    let gamma = (n_states as f64 + lambda).sqrt();

    // Sigma point weights
    let w_m = vec![lambda / (n_states as f64 + lambda)];
    let mut w_m_i = vec![1.0 / (2.0 * (n_states as f64 + lambda)); 2 * n_states];
    let mut weights_mean = w_m.clone();
    weights_mean.append(&mut w_m_i);

    let w_c = vec![lambda / (n_states as f64 + lambda) + (1.0 - alpha * alpha + beta)];
    let mut w_c_i = vec![1.0 / (2.0 * (n_states as f64 + lambda)); 2 * n_states];
    let mut weights_cov = w_c.clone();
    weights_cov.append(&mut w_c_i);

    // Prepare results
    let mut x_history = Array2::<f64>::zeros((n_samples, n_states));

    // Run Unscented Kalman filter
    for i in 0..n_samples {
        // Generate sigma points
        let sigma_points = generate_sigma_points(&x_state, &p, gamma)?;

        // Predict sigma points through state transition function
        let mut predicted_sigmas = Vec::with_capacity(2 * n_states + 1);
        for sp in &sigma_points {
            predicted_sigmas.push(f_func(sp));
        }

        // Calculate predicted state and covariance
        let mut x_pred = Array1::<f64>::zeros(n_states);
        for j in 0..predicted_sigmas.len() {
            x_pred = &x_pred + &(&predicted_sigmas[j] * weights_mean[j]);
        }

        let mut p_pred = Array2::<f64>::zeros((n_states, n_states));
        for j in 0..predicted_sigmas.len() {
            let diff = &predicted_sigmas[j] - &x_pred;
            let diff_col = diff
                .clone()
                .into_shape_with_order((diff.len(), 1))
                .expect("Operation failed");
            let diff_row = diff
                .clone()
                .into_shape_with_order((1, diff.len()))
                .expect("Operation failed");
            p_pred = &p_pred + &(weights_cov[j] * diff_col.dot(&diff_row));
        }
        p_pred = &p_pred + &q;

        // Predict measurement sigma points
        let mut measurement_sigmas = Vec::with_capacity(2 * n_states + 1);
        for sp in &predicted_sigmas {
            measurement_sigmas.push(h_func(sp));
        }

        // Calculate predicted measurement
        let mut z_pred = Array1::<f64>::zeros(n_measurements);
        for j in 0..measurement_sigmas.len() {
            z_pred = &z_pred + &(&measurement_sigmas[j] * weights_mean[j]);
        }

        // Calculate innovation covariance
        let mut s = Array2::<f64>::zeros((n_measurements, n_measurements));
        for j in 0..measurement_sigmas.len() {
            let diff = &measurement_sigmas[j] - &z_pred;
            let diff_col = diff
                .clone()
                .into_shape_with_order((diff.len(), 1))
                .expect("Operation failed");
            let diff_row = diff
                .clone()
                .into_shape_with_order((1, diff.len()))
                .expect("Operation failed");
            s = &s + &(weights_cov[j] * diff_col.dot(&diff_row));
        }
        s = &s + &r;

        // Calculate cross-correlation
        let mut c = Array2::<f64>::zeros((n_states, n_measurements));
        for j in 0..predicted_sigmas.len() {
            let diff_x = &predicted_sigmas[j] - &x_pred;
            let diff_z = &measurement_sigmas[j] - &z_pred;
            let diff_x_col = diff_x
                .clone()
                .into_shape_with_order((diff_x.len(), 1))
                .expect("Operation failed");
            let diff_z_row = diff_z
                .clone()
                .into_shape_with_order((1, diff_z.len()))
                .expect("Operation failed");
            c = &c + &(weights_cov[j] * diff_x_col.dot(&diff_z_row));
        }

        // Kalman gain
        let k = match inv(&s.view(), None) {
            Ok(s_inv) => c.dot(&s_inv),
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Failed to invert innovation covariance matrix".to_string(),
                ));
            }
        };

        // Update state and covariance
        let innovation = z.slice(s![i, ..]).to_owned() - z_pred;
        x_state = &x_pred + &k.dot(&innovation);
        p = &p_pred - &k.dot(&s).dot(&k.t());

        // Store state
        for j in 0..n_states {
            x_history[[i, j]] = x_state[j];
        }
    }

    Ok(x_history)
}

/// Generate sigma points for the unscented transform
///
/// # Arguments
///
/// * `x` - Current state estimate
/// * `p` - Current state covariance
/// * `gamma` - Scaling parameter
///
/// # Returns
///
/// * Vector of sigma points
#[allow(dead_code)]
fn generate_sigma_points(
    x: &Array1<f64>,
    p: &Array2<f64>,
    gamma: f64,
) -> SignalResult<Vec<Array1<f64>>> {
    let n = x.len();
    let mut sigma_points = Vec::with_capacity(2 * n + 1);

    // Add the mean as the first sigma point
    sigma_points.push(x.clone());

    // Calculate square root of covariance matrix using Cholesky decomposition
    let sqrt_p = match cholesky(&p.view(), None) {
        Ok(l) => l,
        Err(_) => {
            return Err(SignalError::ComputationError(
                "Failed to compute Cholesky decomposition of covariance matrix".to_string(),
            ));
        }
    };

    // Generate remaining sigma points
    for j in 0..n {
        let col = sqrt_p.column(j).to_owned() * gamma;

        // x + sqrt(P) * gamma
        let sigma_plus = x + &col;
        sigma_points.push(sigma_plus);

        // x - sqrt(P) * gamma
        let sigma_minus = x - &col;
        sigma_points.push(sigma_minus);
    }

    Ok(sigma_points)
}

/// Ensemble Kalman filter (EnKF) for nonlinear systems
///
/// # Arguments
///
/// * `z` - Measurement signal
/// * `f_func` - State transition function; the process noise `config.q` is added to its values (for a
///   stochastic function set it to zero)
/// * `h_func` - Measurement function
/// * `initial_x` - Initial state estimate
/// * `n_ensemble` - Number of ensemble members
/// * `config` - Kalman filter configuration
///
/// # Returns
///
/// * Estimated state at each time step
#[allow(dead_code)]
pub fn ensemble_kalman_filter<F, H>(
    z: &Array2<f64>,
    f_func: F,
    h_func: H,
    initial_x: Array1<f64>,
    n_ensemble: usize,
    config: &KalmanConfig,
) -> SignalResult<Array2<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    H: Fn(&Array1<f64>) -> Array1<f64>,
{
    let n_samples = z.shape()[0];
    let n_states = initial_x.len();
    let n_measurements = z.shape()[1];

    // Initialize state covariance
    let initial_p = match &config.initial_p {
        Some(p0) => {
            if p0.shape()[0] != n_states || p0.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Initial covariance dimension mismatch".to_string(),
                ));
            }
            p0.clone()
        }
        None => Array2::<f64>::eye(n_states) * 1.0,
    };

    // Measurement noise covariance
    let r = match &config.r {
        Some(r) => {
            if r.shape()[0] != n_measurements || r.shape()[1] != n_measurements {
                return Err(SignalError::DimensionMismatch(
                    "Measurement noise covariance dimension mismatch".to_string(),
                ));
            }
            r.clone()
        }
        None => Array2::<f64>::eye(n_measurements) * config.measurement_noise_scale,
    };

    // Process noise covariance
    let q = match &config.q {
        Some(q) => {
            if q.shape()[0] != n_states || q.shape()[1] != n_states {
                return Err(SignalError::DimensionMismatch(
                    "Process noise covariance dimension mismatch".to_string(),
                ));
            }
            q.clone()
        }
        None => Array2::<f64>::eye(n_states) * config.process_noise_scale,
    };

    if n_ensemble < 2 {
        return Err(SignalError::ValueError(
            "The covariance needs at least two members".to_string(),
        ));
    }

    let mut rng = scirs2_core::random::rng();
    let mut normal = |factor: &Array2<f64>| -> Array1<f64> {
        let values: Array1<f64> = (0..factor.ncols())
            .map(|_| rng.sample::<f64, _>(scirs2_core::random::StandardNormal))
            .collect();
        factor.dot(&values)
    };
    let p_factor = covariance_factor(&initial_p)?;
    let q_factor = covariance_factor(&q)?;
    let r_factor = covariance_factor(&r)?;
    let mut ensemble: Vec<_> = (0..n_ensemble)
        .map(|_| &initial_x + &normal(&p_factor))
        .collect();

    // Prepare results
    let mut x_history = Array2::<f64>::zeros((n_samples, n_states));

    // Run Ensemble Kalman filter
    for i in 0..n_samples {
        // Forecast step
        for ensemble_item in ensemble.iter_mut().take(n_ensemble) {
            *ensemble_item = f_func(ensemble_item) + normal(&q_factor);
        }

        // Calculate ensemble mean
        let mut x_mean = Array1::<f64>::zeros(n_states);
        for e in &ensemble {
            x_mean = &x_mean + e;
        }
        x_mean /= n_ensemble as f64;

        // Calculate measured ensemble
        let mut measured_ensemble = Vec::with_capacity(n_ensemble);
        for e in &ensemble {
            measured_ensemble.push(h_func(e));
        }

        // Calculate measured ensemble mean
        let mut z_mean = Array1::<f64>::zeros(n_measurements);
        for me in &measured_ensemble {
            z_mean = &z_mean + me;
        }
        z_mean /= n_ensemble as f64;

        // Calculate covariance matrices
        let mut pxz = Array2::<f64>::zeros((n_states, n_measurements));
        let mut pzz = Array2::<f64>::zeros((n_measurements, n_measurements));

        for j in 0..n_ensemble {
            let x_diff = &ensemble[j] - &x_mean;
            let z_diff = &measured_ensemble[j] - &z_mean;

            let x_diff_col = x_diff
                .clone()
                .into_shape_with_order((x_diff.len(), 1))
                .expect("Operation failed");
            let z_diff_row = z_diff
                .clone()
                .into_shape_with_order((1, z_diff.len()))
                .expect("Operation failed");
            pxz = &pxz + &x_diff_col.dot(&z_diff_row);
            let z_diff_col = z_diff
                .clone()
                .into_shape_with_order((z_diff.len(), 1))
                .expect("Operation failed");
            let z_diff_row = z_diff
                .clone()
                .into_shape_with_order((1, z_diff.len()))
                .expect("Operation failed");
            pzz = &pzz + &z_diff_col.dot(&z_diff_row);
        }

        pxz /= (n_ensemble - 1) as f64;
        pzz /= (n_ensemble - 1) as f64;
        pzz = &pzz + &r;

        // Kalman gain
        let k = match inv(&pzz.view(), None) {
            Ok(pzz_inv) => pxz.dot(&pzz_inv),
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Failed to invert innovation covariance matrix".to_string(),
                ));
            }
        };

        // Update ensemble members
        for j in 0..n_ensemble {
            // Generate perturbed observation
            let perturbed_z = z.slice(s![i, ..]).to_owned() + normal(&r_factor);

            // Update ensemble member
            let innovation = &perturbed_z - &measured_ensemble[j];
            ensemble[j] = &ensemble[j] + &k.dot(&innovation);
        }

        // Recalculate ensemble mean as state estimate
        let mut x_updated = Array1::<f64>::zeros(n_states);
        for e in &ensemble {
            x_updated = &x_updated + e;
        }
        x_updated /= n_ensemble as f64;

        // Store state
        for j in 0..n_states {
            x_history[[i, j]] = x_updated[j];
        }
    }

    Ok(x_history)
}

/// Lower triangular factor of a covariance, which may be singular
fn covariance_factor(covariance: &Array2<f64>) -> SignalResult<Array2<f64>> {
    let rows: Vec<Vec<f64>> = covariance.outer_iter().map(|row| row.to_vec()).collect();
    let factor = super::matrix_utils::cholesky_semidefinite(&rows)?;
    Ok(Array2::from_shape_fn(covariance.dim(), |(i, j)| {
        factor[i][j]
    }))
}

/// Denoise a 1D signal with a Kalman filter and the following smoother
///
/// The state is the value and its slope, which both change by independent steps with the process variance. All
/// samples contribute to each value, so that the result has no delay.
///
/// # Arguments
///
/// * `signal` - Input signal to denoise
/// * `process_variance` - Process noise variance (default: 1e-5)
/// * `measurement_variance` - Measurement noise variance (default: 1e-1)
///
/// # Returns
///
/// * Denoised signal
pub fn kalman_denoise_1d(
    signal: &Array1<f64>,
    process_variance: Option<f64>,
    measurement_variance: Option<f64>,
) -> SignalResult<Array1<f64>> {
    let process = process_variance.unwrap_or(1e-5);
    let measurement = measurement_variance.unwrap_or(1e-1);
    if !(process > 0.0 && measurement > 0.0) {
        return Err(SignalError::ValueError(
            "Variance parameters must be positive".to_string(),
        ));
    }
    if signal.is_empty() {
        return Ok(signal.clone());
    }
    let f = Array2::from_shape_fn((2, 2), |(i, j)| if i > j { 0.0 } else { 1.0 });
    let h = Array2::from_shape_fn((1, 2), |(_, j)| if j == 0 { 1.0 } else { 0.0 });
    let config = KalmanConfig {
        // Nothing is known before the first sample
        initial_p: Some(Array2::eye(2) * 1e6 * (process + measurement)),
        q: Some(Array2::eye(2) * process),
        r: Some(Array2::eye(1) * measurement),
        ..KalmanConfig::default()
    };
    let initial = Array1::from(vec![signal[0], 0.0]);
    smooth_from(signal, &f, &h, Some(initial), &config)
}

/// Denoise a 2D signal (image) with the smoother of [`kalman_denoise_1d`] along the rows and then along the columns
///
/// # Arguments
///
/// * `image` - Input image to denoise
/// * `process_variance` - Process noise variance (default: 1e-5)
/// * `measurement_variance` - Measurement noise variance (default: 1e-1)
///
/// # Returns
///
/// * Denoised image
pub fn kalman_denoise_2d(
    image: &Array2<f64>,
    process_variance: Option<f64>,
    measurement_variance: Option<f64>,
) -> SignalResult<Array2<f64>> {
    let mut denoised = image.clone();
    for axis in [1, 0] {
        for mut lane in denoised.lanes_mut(Axis(axis)) {
            let smooth =
                kalman_denoise_1d(&lane.to_owned(), process_variance, measurement_variance)?;
            lane.assign(&smooth);
        }
    }
    Ok(denoised)
}

/// Denoise a 3D signal (color image) with [`kalman_denoise_2d`]
///
/// # Arguments
///
/// * `image` - Input color image (shape: [height, width, channels])
/// * `process_variance` - Process noise variance (default: 1e-5)
/// * `measurement_variance` - Measurement noise variance (default: 1e-1)
/// * `joint_channels` - Whether to process color channels jointly (default: false). The covariance of the process
///   is then proportional to that of the channels in the image, with the mean variance
///   `process_variance`: what the channels have in common is followed faster than the differences.
///
/// # Returns
///
/// * Denoised color image
pub fn kalman_denoise_color(
    image: &Array3<f64>,
    process_variance: Option<f64>,
    measurement_variance: Option<f64>,
    joint_channels: bool,
) -> SignalResult<Array3<f64>> {
    let (height, width, channels) = image.dim();
    let process = process_variance.unwrap_or(1e-5);
    // The measurement noise is the same in each orthogonal basis of the channels: in the principal one they are
    // independent
    let pixels = (height * width) as f64;
    let mut basis = Array2::<f64>::eye(channels);
    let mut variances = vec![process; channels];
    if joint_channels && pixels > 0.0 {
        let mut centred = image.clone();
        for mut channel in centred.axis_iter_mut(Axis(2)) {
            let mean = channel.sum() / pixels;
            channel.mapv_inplace(|x| x - mean);
        }
        let covariance = Array2::from_shape_fn((channels, channels), |(a, b)| {
            (&centred.index_axis(Axis(2), a) * &centred.index_axis(Axis(2), b)).sum() / pixels
        });
        let total = covariance.diag().sum() / channels as f64;
        if total > 0.0 {
            let (values, vectors) = eigh(&covariance.view(), None)
                .map_err(|e| SignalError::ComputationError(e.to_string()))?;
            basis = vectors;
            for (variance, value) in variances.iter_mut().zip(&values) {
                *variance = process * (value / total).max(1e-6);
            }
        }
    }
    let mut output = Array3::<f64>::zeros(image.dim());
    for (column, variance) in basis.columns().into_iter().zip(variances) {
        let mut component = Array2::<f64>::zeros((height, width));
        for (channel, &weight) in image.axis_iter(Axis(2)).zip(&column) {
            component.scaled_add(weight, &channel);
        }
        let denoised = kalman_denoise_2d(&component, Some(variance), measurement_variance)?;
        for (mut channel, &weight) in output.axis_iter_mut(Axis(2)).zip(&column) {
            channel.scaled_add(weight, &denoised);
        }
    }
    Ok(output)
}

/// Estimate noise parameters from signal
///
/// The model is a random walk observed with white noise; the variances are medians over the windows.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of the window for local variance estimation
///
/// # Returns
///
/// * (process_variance, measurement_variance)
#[allow(dead_code)]
pub fn estimate_noise_parameters(
    signal: &Array1<f64>,
    window_size: usize,
) -> SignalResult<(f64, f64)> {
    let n = signal.len();

    if window_size >= n {
        return Err(SignalError::InvalidArgument(
            "Window _size must be smaller than signal length".to_string(),
        ));
    }

    if window_size < 3 {
        return Err(SignalError::InvalidArgument(
            "Window size must be at least 3".to_string(),
        ));
    }

    // The differences of a random walk with noise have the variance q + 2 r and the covariance -r with the
    // next one
    let differences: Vec<f64> = (1..n).map(|i| signal[i] - signal[i - 1]).collect();
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        0.5 * (values[(values.len() - 1) / 2] + values[values.len() / 2])
    };
    let (process, measurement) = differences
        .windows(window_size - 1)
        .map(|w| {
            let variance = w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64;
            let products = w.windows(2).map(|x| x[0] * x[1]);
            let covariance = products.sum::<f64>() / (w.len() - 1) as f64;
            (variance + 2.0 * covariance, -covariance)
        })
        .unzip();

    Ok((median(process).max(0.0), median(measurement).max(0.0)))
}

/// Apply an optimal-smoothing Kalman filter (RTS smoother)
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `f` - State transition matrix
/// * `h` - Measurement matrix
/// * `config` - Kalman filter configuration
///
/// # Returns
///
/// * Smoothed signal `h x`
#[allow(dead_code)]
pub fn kalman_smooth(
    signal: &Array1<f64>,
    f: &Array2<f64>,
    h: &Array2<f64>,
    config: &KalmanConfig,
) -> SignalResult<Array1<f64>> {
    smooth_from(signal, f, h, None, config)
}

fn smooth_from(
    signal: &Array1<f64>,
    f: &Array2<f64>,
    h: &Array2<f64>,
    initial_x: Option<Array1<f64>>,
    config: &KalmanConfig,
) -> SignalResult<Array1<f64>> {
    let filtered = filter_with_covariances(signal, f, h, initial_x, config)?;
    let mut states = filtered.states;
    for i in (0..signal.len().saturating_sub(1)).rev() {
        let (predicted, covariance) = &filtered.predictions[i + 1];
        let inverse = inv(&covariance.view(), None).map_err(|_| {
            SignalError::ComputationError(
                "Failed to invert predicted covariance matrix".to_string(),
            )
        })?;
        let gain = filtered.covariances[i].dot(&f.t()).dot(&inverse);
        let correction = gain.dot(&(&states.row(i + 1) - predicted));
        states.row_mut(i).scaled_add(1.0, &correction);
    }
    Ok(states.dot(&h.row(0)))
}

/// Adaptive Kalman filtering for signals with time-varying noise characteristics
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `adaptive_window` - Window size for adaptive estimation
/// * `forgetting_factor` - Forgetting factor for exponential weighting (0 < factor ≤ 1)
///
/// # Returns
///
/// * Filtered signal
#[allow(dead_code)]
pub fn adaptive_kalman_filter(
    signal: &Array1<f64>,
    adaptive_window: usize,
    forgetting_factor: f64,
) -> SignalResult<Array1<f64>> {
    let _n = signal.len();

    // Simple constant position model
    let f = Array2::<f64>::eye(1) * 1.0;
    let h = Array2::<f64>::eye(1) * 1.0;

    // Configuration with adaptive settings
    let config = KalmanConfig {
        adaptive: true,
        adaptive_window,
        forgetting_factor,
        ..KalmanConfig::default()
    };

    // Apply adaptive Kalman filter
    let state_history = kalman_filter(signal, &f, &h, None, &config)?;

    // Extract filtered signal
    Ok(state_history.slice(s![.., 0]).to_owned())
}

/// Apply robust Kalman filter that can handle outliers
///
/// The model is a random walk with steps of the variance 1e-4, observed with noise of the variance 1e-2.
/// Innovations of more than the threshold count as if they were at the threshold (Masreliez and Martin, IEEE Trans.
/// Autom. Control 22, 361, 1977), so that the filter still follows lasting changes.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `outlier_threshold` - Threshold for outlier detection (in sigma units)
///
/// # Returns
///
/// * Filtered signal
#[allow(dead_code)]
pub fn robust_kalman_filter(
    signal: &Array1<f64>,
    outlier_threshold: f64,
) -> SignalResult<Array1<f64>> {
    let n = signal.len();
    let n_states = 1;

    // Simple model
    let f = Array2::<f64>::eye(n_states) * 1.0;
    let h = Array2::<f64>::eye(n_states) * 1.0;

    // Initialize state and covariance
    let mut x = Array1::from_vec(vec![signal[0]]);
    let mut p = Array2::<f64>::eye(n_states) * 1.0;

    // Process and measurement noise
    let q = Array2::<f64>::eye(n_states) * 1e-4;
    let r = Array2::<f64>::eye(n_states) * 1e-2;

    // Prepare results
    let mut x_history = Array2::<f64>::zeros((n, n_states));

    // Run robust Kalman filter
    for i in 0..n {
        // Predict step
        let x_pred = f.dot(&x);
        let p_pred = f.dot(&p).dot(&f.t()) + &q;

        // Calculate innovation and innovation covariance
        let z_pred = h.dot(&x_pred);
        let signal_value = signal.slice(s![i]).to_owned();
        let innovation = &signal_value - &z_pred;
        let innovation_cov = h.dot(&p_pred).dot(&h.t()) + &r;

        // Calculate normalized innovation squared
        let s_inv = match inv(&innovation_cov.view(), None) {
            Ok(inv) => inv,
            Err(_) => {
                return Err(SignalError::ComputationError(
                    "Failed to invert innovation covariance matrix".to_string(),
                ));
            }
        };

        let nis = innovation.dot(&s_inv).dot(&innovation);

        // Limited influence of outliers
        let size = nis.max(0.0).sqrt();
        let factor = if size > outlier_threshold {
            outlier_threshold / size
        } else {
            1.0
        };
        let k = p_pred.dot(&h.t()).dot(&s_inv);
        x = &x_pred + &(k.dot(&innovation) * factor);
        p = &p_pred - &k.dot(&innovation_cov).dot(&k.t());

        // Store state
        x_history.slice_mut(s![i, ..]).assign(&x);
    }

    // Extract filtered signal
    Ok(x_history.slice(s![.., 0]).to_owned())
}

#[cfg(test)]
#[path = "legacy_tests.rs"]
mod tests;
