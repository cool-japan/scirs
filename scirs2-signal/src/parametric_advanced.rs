use scirs2_core::ndarray::s;
use std::f64::consts::PI;
// Advanced parametric spectral estimation methods
//
// This module provides state-of-the-art parametric spectral estimation including:
// - Vector autoregressive (VAR) models for multivariate signals
// - Kalman filter-based adaptive parameter estimation
// - Spectral factorization methods
// - High-resolution spectral estimation (MUSIC, ESPRIT)
// - Regularized parameter estimation for ill-conditioned problems
// - Cross-spectral density estimation for multi-channel signals

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2, Axis};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::Float;
use scirs2_core::parallel_ops::*;
use scirs2_core::validation::{check_finite, checkshape};
use scirs2_linalg::{
    det as linalg_det, eig as linalg_eig, eigh as linalg_eigh, inv as linalg_inv,
    solve_multiple as linalg_solve_multiple,
};

#[allow(unused_imports)]
/// Vector Autoregressive (VAR) model
#[derive(Debug, Clone)]
pub struct VarModel {
    /// AR coefficient matrices [A1, A2, ..., Ap]
    pub ar_matrices: Vec<Array2<f64>>,
    /// Innovation covariance matrix
    pub innovation_cov: Array2<f64>,
    /// Model order
    pub order: usize,
    /// Number of variables
    pub n_vars: usize,
    /// Log-likelihood (if computed)
    pub log_likelihood: Option<f64>,
}

/// High-resolution spectral estimation result
#[derive(Debug, Clone)]
pub struct HighResolutionResult {
    /// Estimated frequencies
    pub frequencies: Vec<f64>,
    /// Spectral powers at frequencies
    pub powers: Vec<f64>,
    /// Method used
    pub method: HighResolutionMethod,
    /// Model order used
    pub model_order: usize,
    /// Number of signals detected
    pub n_signals: usize,
}

/// High-resolution methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HighResolutionMethod {
    /// Multiple Signal Classification
    MUSIC,
    /// Estimation of Signal Parameters via Rotational Invariance Techniques
    ESPRIT,
    /// Minimum Norm
    MinNorm,
    /// Root-MUSIC
    RootMUSIC,
}

/// Regularization method for parameter estimation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegularizationMethod {
    /// Ridge regression (L2 regularization)
    Ridge,
    /// LASSO (L1 regularization)
    Lasso,
    /// Elastic net (L1 + L2)
    ElasticNet,
    /// Tikhonov regularization
    Tikhonov,
}

/// Configuration for advanced parametric estimation
#[derive(Debug, Clone)]
pub struct AdvancedParametricConfig {
    /// Maximum model order to consider
    pub max_order: usize,
    /// Regularization strength
    pub regularization_strength: f64,
    /// Regularization method
    pub regularization_method: RegularizationMethod,
    /// Use cross-validation for order selection
    pub use_cross_validation: bool,
    /// Number of CV folds
    pub cv_folds: usize,
    /// Convergence tolerance
    pub tolerance: f64,
    /// Maximum iterations
    pub max_iterations: usize,
}

impl Default for AdvancedParametricConfig {
    fn default() -> Self {
        Self {
            max_order: 20,
            regularization_strength: 0.01,
            regularization_method: RegularizationMethod::Ridge,
            use_cross_validation: true,
            cv_folds: 5,
            tolerance: 1e-6,
            max_iterations: 100,
        }
    }
}

/// Estimate Vector Autoregressive (VAR) model for multivariate signals
///
/// # Arguments
///
/// * `data` - Multivariate time series (variables × time)
/// * `order` - VAR model order
/// * `config` - Advanced configuration
///
/// # Returns
///
/// * VAR model with estimated parameters
#[allow(dead_code)]
pub fn estimate_var_model(
    data: &Array2<f64>,
    order: usize,
    config: &AdvancedParametricConfig,
) -> SignalResult<VarModel> {
    let (n_vars, n_obs) = data.dim();

    if n_obs <= order * n_vars {
        return Err(SignalError::ValueError(
            "Insufficient observations for VAR model".to_string(),
        ));
    }

    checkshape(data, &[n_vars, n_obs], "data")?;

    if n_vars == 0 || order == 0 {
        return Err(SignalError::ValueError(
            "A VAR model needs variables and a positive order".to_string(),
        ));
    }
    if n_obs <= order * (n_vars + 1) {
        return Err(SignalError::ValueError(
            "Insufficient observations for VAR model".to_string(),
        ));
    }

    // Check for finite values
    for i in 0..n_vars {
        for j in 0..n_obs {
            check_finite(data[[i, j]], format!("data[{}, {}]", i, j))?;
        }
    }

    // Build design matrix for VAR estimation
    let n_equations = n_obs - order;
    let n_regressors = order * n_vars;

    let mut y_matrix = Array2::zeros((n_vars, n_equations));
    let mut x_matrix = Array2::zeros((n_regressors, n_equations));

    for t in 0..n_equations {
        // Dependent variables at time t+order
        for i in 0..n_vars {
            y_matrix[[i, t]] = data[[i, t + order]];
        }

        // Lagged variables as regressors
        for lag in 1..=order {
            for i in 0..n_vars {
                let regressor_idx = (lag - 1) * n_vars + i;
                x_matrix[[regressor_idx, t]] = data[[i, t + order - lag]];
            }
        }
    }

    // Estimate VAR parameters using regularized least squares
    let ar_coeffs = estimate_var_coefficients(
        &y_matrix,
        &x_matrix,
        config.regularization_method,
        config.regularization_strength,
    )?;

    // Reshape coefficients into matrices
    let mut ar_matrices = Vec::with_capacity(order);
    for lag in 0..order {
        let mut matrix = Array2::zeros((n_vars, n_vars));
        for i in 0..n_vars {
            for j in 0..n_vars {
                let coeff_idx = lag * n_vars + j;
                matrix[[i, j]] = ar_coeffs[[i, coeff_idx]];
            }
        }
        ar_matrices.push(matrix);
    }

    // Compute residuals and innovation covariance
    let residuals = compute_var_residuals(data, &ar_matrices, order)?;
    let innovation_cov = compute_covariance_matrix(&residuals)?;

    // Compute log-likelihood
    let log_likelihood = compute_var_log_likelihood(&residuals, &innovation_cov)?;

    Ok(VarModel {
        ar_matrices,
        innovation_cov,
        order,
        n_vars,
        log_likelihood: Some(log_likelihood),
    })
}

/// Coefficients with a row per variable and a column per regressor
///
/// The penalties are `lambda` times the sum of squares (ridge), twice the sum of absolute values (lasso), the mean
/// of both (elastic net), or the sum of squares of the second differences along the regressors (Tikhonov).
fn estimate_var_coefficients(
    y: &Array2<f64>,
    x: &Array2<f64>,
    reg_method: RegularizationMethod,
    lambda: f64,
) -> SignalResult<Array2<f64>> {
    let (_n_vars, _n_obs) = y.dim();
    let (n_regressors, _n_equations) = x.dim();

    match reg_method {
        RegularizationMethod::Ridge => {
            // Ridge regression: (X'X + λI)^{-1} X'Y
            let mut xtx = x.dot(&x.t());

            // Add regularization
            for i in 0..n_regressors {
                xtx[[i, i]] += lambda;
            }

            let xty = x.dot(&y.t());
            Ok(solve_linear_system(&xtx, &xty)?.reversed_axes())
        }
        RegularizationMethod::Lasso => {
            // LASSO regression using coordinate descent
            estimate_elastic_net_coefficients(y, x, lambda, 1.0)
        }
        RegularizationMethod::ElasticNet => {
            // Elastic net: combine L1 and L2 penalties
            let alpha = 0.5; // Mix parameter
            estimate_elastic_net_coefficients(y, x, lambda, alpha)
        }
        RegularizationMethod::Tikhonov => {
            // Tikhonov regularization with smoothness penalty
            estimate_tikhonov_coefficients(y, x, lambda)
        }
    }
}

/// Soft thresholding operator for LASSO
#[allow(dead_code)]
fn soft_threshold(x: f64, lambda: f64) -> f64 {
    if x > lambda {
        x - lambda
    } else if x < -lambda {
        x + lambda
    } else {
        0.0
    }
}

/// Elastic net estimation
#[allow(dead_code)]
fn estimate_elastic_net_coefficients(
    y: &Array2<f64>,
    x: &Array2<f64>,
    lambda: f64,
    alpha: f64,
) -> SignalResult<Array2<f64>> {
    let l1_lambda = alpha * lambda;
    let l2_lambda = (1.0 - alpha) * lambda;

    let gram = x.dot(&x.t());
    let right = x.dot(&y.t());
    let (n_regressors, n_vars) = right.dim();
    let mut coeffs = Array2::zeros((n_vars, n_regressors));
    for eq in 0..n_vars {
        // Products of the regressors with the residual, updated with each coordinate
        let mut rest = right.column(eq).to_owned();
        let mut beta = Array1::<f64>::zeros(n_regressors);
        for _ in 0..100_000 {
            let mut largest = 0.0_f64;
            for j in 0..n_regressors {
                if gram[[j, j]] <= 0.0 {
                    continue;
                }
                let target = rest[j] + gram[[j, j]] * beta[j];
                let new = soft_threshold(target, l1_lambda) / (gram[[j, j]] + l2_lambda);
                let change = new - beta[j];
                if change != 0.0 {
                    rest.scaled_add(-change, &gram.column(j));
                    beta[j] = new;
                }
                largest = largest.max(change.abs() * gram[[j, j]].sqrt());
            }
            if largest * largest <= 1e-24 * y.row(eq).dot(&y.row(eq)) {
                break;
            }
        }
        coeffs.row_mut(eq).assign(&beta);
    }

    Ok(coeffs)
}

/// Tikhonov regularization
#[allow(dead_code)]
fn estimate_tikhonov_coefficients(
    y: &Array2<f64>,
    x: &Array2<f64>,
    lambda: f64,
) -> SignalResult<Array2<f64>> {
    let (n_regressors, _) = x.dim();

    // Create smoothness penalty matrix (second-order differences)
    let mut penalty_matrix = Array2::zeros((n_regressors, n_regressors));
    for i in 1..n_regressors.saturating_sub(1) {
        penalty_matrix[[i, i - 1]] = 1.0;
        penalty_matrix[[i, i]] = -2.0;
        penalty_matrix[[i, i + 1]] = 1.0;
    }

    // Regularized normal equations: (X'X + λL'L)^{-1} X'Y
    let mut xtx = x.dot(&x.t());
    let penalty_term = penalty_matrix.t().dot(&penalty_matrix);

    for i in 0..n_regressors {
        for j in 0..n_regressors {
            xtx[[i, j]] += lambda * penalty_term[[i, j]];
        }
    }

    let xty = x.dot(&y.t());
    Ok(solve_linear_system(&xtx, &xty)?.reversed_axes())
}

/// Compute VAR residuals
#[allow(dead_code)]
fn compute_var_residuals(
    data: &Array2<f64>,
    ar_matrices: &[Array2<f64>],
    order: usize,
) -> SignalResult<Array2<f64>> {
    let (n_vars, n_obs) = data.dim();
    let n_residuals = n_obs - order;

    let mut residuals = Array2::zeros((n_vars, n_residuals));

    for t in 0..n_residuals {
        let obs_time = t + order;

        // Predicted value
        let mut prediction = Array1::<f64>::zeros(n_vars);

        for lag in 1..=order {
            let lag_data = data.column(obs_time - lag);
            let ar_matrix = &ar_matrices[lag - 1];

            for i in 0..n_vars {
                for j in 0..n_vars {
                    prediction[i] += ar_matrix[[i, j]] * lag_data[j];
                }
            }
        }

        // Residual
        for i in 0..n_vars {
            residuals[[i, t]] = data[[i, obs_time]] - prediction[i];
        }
    }

    Ok(residuals)
}

/// Compute covariance matrix
#[allow(dead_code)]
fn compute_covariance_matrix(residuals: &Array2<f64>) -> SignalResult<Array2<f64>> {
    let (n_vars, n_obs) = residuals.dim();
    let mut cov_matrix = Array2::zeros((n_vars, n_vars));

    // Maximum of the likelihood
    for i in 0..n_vars {
        for j in 0..n_vars {
            let mut cov = 0.0;
            for t in 0..n_obs {
                cov += residuals[[i, t]] * residuals[[j, t]];
            }
            cov_matrix[[i, j]] = cov / n_obs as f64;
        }
    }

    Ok(cov_matrix)
}

/// Compute VAR log-likelihood
#[allow(dead_code)]
fn compute_var_log_likelihood(
    residuals: &Array2<f64>,
    innovation_cov: &Array2<f64>,
) -> SignalResult<f64> {
    let (n_vars, n_obs) = residuals.dim();

    // Compute determinant of covariance matrix
    let det_cov = compute_matrix_determinant(innovation_cov)?;

    if det_cov <= 0.0 {
        return Err(SignalError::ComputationError(
            "Singular covariance matrix".to_string(),
        ));
    }

    // Compute inverse of covariance matrix
    let inv_cov = compute_matrix_inverse(innovation_cov)?;

    let mut log_likelihood = 0.0;
    log_likelihood -= 0.5 * n_obs as f64 * n_vars as f64 * (2.0 * PI).ln();
    log_likelihood -= 0.5 * n_obs as f64 * det_cov.ln();

    // Compute quadratic form
    for t in 0..n_obs {
        let residual_t = residuals.column(t);
        let mut quad_form = 0.0;

        for i in 0..n_vars {
            for j in 0..n_vars {
                quad_form += residual_t[i] * inv_cov[[i, j]] * residual_t[j];
            }
        }

        log_likelihood -= 0.5 * quad_form;
    }

    Ok(log_likelihood)
}

/// High-resolution spectral estimation using subspace methods
///
/// # Arguments
///
/// * `signal` - Input signal (or covariance matrix for MUSIC)
/// * `n_signals` - Number of signal components
/// * `method` - High-resolution method to use
/// * `n_frequencies` - Number of frequency points to evaluate
///
/// # Returns
///
/// * High-resolution spectral estimate
#[allow(dead_code)]
pub fn high_resolution_spectral_estimation(
    signal: &Array1<f64>,
    n_signals: usize,
    method: HighResolutionMethod,
    n_frequencies: usize,
) -> SignalResult<HighResolutionResult> {
    let model_order = (signal.len() / 3).min(50);
    if n_signals == 0 || n_signals >= model_order {
        return Err(SignalError::ValueError(format!(
            "The number of signals must be between 1 and {}",
            model_order.saturating_sub(1)
        )));
    }
    match method {
        HighResolutionMethod::MUSIC => music_spectrum(signal, n_signals, n_frequencies),
        HighResolutionMethod::ESPRIT => esprit_estimation(signal, n_signals),
        HighResolutionMethod::MinNorm => min_norm_spectrum(signal, n_signals, n_frequencies),
        HighResolutionMethod::RootMUSIC => root_music_estimation(signal, n_signals),
    }
}

/// MUSIC (Multiple Signal Classification) algorithm
#[allow(dead_code)]
fn music_spectrum(
    signal: &Array1<f64>,
    n_signals: usize,
    n_frequencies: usize,
) -> SignalResult<HighResolutionResult> {
    let n = signal.len();
    let model_order = (n / 3).min(50); // Model order for covariance estimation

    // Estimate covariance matrix using forward-backward averaging
    let cov_matrix = estimate_covariance_matrix_fb(signal, model_order)?;

    // Eigenvalue decomposition
    let (eigenvalues, eigenvectors) = compute_eigendecomposition(&cov_matrix)?;

    // Sort eigenvalues in descending order
    let mut eigen_pairs: Vec<(f64, Array1<f64>)> = eigenvalues
        .iter()
        .zip(eigenvectors.axis_iter(Axis(1)))
        .map(|(&val, vec)| (val, vec.to_owned()))
        .collect();

    eigen_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("Operation failed"));

    // Split into signal and noise subspaces
    let noise_eigenvectors: Vec<Array1<f64>> = eigen_pairs
        .iter()
        .skip(n_signals)
        .map(|(_, vec)| vec.clone())
        .collect();

    // Compute MUSIC spectrum
    let frequencies: Vec<f64> = (0..n_frequencies)
        .map(|i| i as f64 / n_frequencies as f64)
        .collect();

    let mut powers = Vec::with_capacity(n_frequencies);

    for &freq in &frequencies {
        let omega = 2.0 * PI * freq;

        // Create steering vector
        let steering_vector: Array1<Complex64> = (0..model_order)
            .map(|k| Complex64::exp(Complex64::i() * omega * k as f64))
            .collect();

        // Compute denominator: a^H * En * En^H * a
        let mut denominator = 0.0;

        for noise_vec in &noise_eigenvectors {
            let noise_vec_complex: Array1<Complex64> =
                noise_vec.iter().map(|&x| Complex64::new(x, 0.0)).collect();

            let projection = steering_vector
                .iter()
                .zip(noise_vec_complex.iter())
                .map(|(a, n)| a.conj() * n)
                .sum::<Complex64>();

            denominator += projection.norm_sqr();
        }

        powers.push(1.0 / denominator.max(1e-15));
    }

    // Convert to dB scale
    let max_power = powers.iter().cloned().fold(0.0, f64::max);
    for power in &mut powers {
        *power = 10.0 * (*power / max_power.max(1e-15)).log10();
    }

    Ok(HighResolutionResult {
        frequencies: frequencies.clone(),
        powers,
        method: HighResolutionMethod::MUSIC,
        model_order,
        n_signals,
    })
}

/// Estimate covariance matrix using forward-backward averaging
#[allow(dead_code)]
fn estimate_covariance_matrix_fb(
    signal: &Array1<f64>,
    model_order: usize,
) -> SignalResult<Array2<f64>> {
    let n = signal.len();
    let n_snapshots = n - model_order + 1;

    let mut cov_matrix = Array2::zeros((model_order, model_order));

    // Forward covariance
    for t in 0..n_snapshots {
        let snapshot = signal.slice(s![t..t + model_order]);

        for i in 0..model_order {
            for j in 0..model_order {
                cov_matrix[[i, j]] += snapshot[i] * snapshot[j];
            }
        }
    }

    // Backward covariance (conjugate for complex signals, but real here)
    for t in 0..n_snapshots {
        let snapshot = signal.slice(s![t..t + model_order]);

        for i in 0..model_order {
            for j in 0..model_order {
                let idx_i = model_order - 1 - i;
                let idx_j = model_order - 1 - j;
                cov_matrix[[i, j]] += snapshot[idx_i] * snapshot[idx_j];
            }
        }
    }

    // Average
    cov_matrix.mapv_inplace(|x| x / (2.0 * n_snapshots as f64));

    Ok(cov_matrix)
}

/// ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
#[allow(dead_code)]
fn esprit_estimation(signal: &Array1<f64>, n_signals: usize) -> SignalResult<HighResolutionResult> {
    let n = signal.len();
    let model_order = (n / 3).min(50);

    // Estimate covariance matrix
    let cov_matrix = estimate_covariance_matrix_fb(signal, model_order)?;

    // Eigenvalue decomposition
    let (eigenvalues, eigenvectors) = compute_eigendecomposition(&cov_matrix)?;

    // Sort and select _signal subspace
    let mut eigen_pairs: Vec<(f64, Array1<f64>)> = eigenvalues
        .iter()
        .zip(eigenvectors.axis_iter(Axis(1)))
        .map(|(&val, vec)| (val, vec.to_owned()))
        .collect();

    eigen_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("Operation failed"));

    // Signal subspace matrix
    let mut signal_subspace = Array2::zeros((model_order, n_signals));
    for (i, (_, eigenvec)) in eigen_pairs.iter().take(n_signals).enumerate() {
        for j in 0..model_order {
            signal_subspace[[j, i]] = eigenvec[j];
        }
    }

    // Split into overlapping subarrays
    let es1 = signal_subspace.slice(s![0..model_order - 1, ..]).to_owned();
    let es2 = signal_subspace.slice(s![1..model_order, ..]).to_owned();

    // Solve: ES2 = ES1 * Phi (where Phi contains the rotational-invariance
    // eigenvalues) via a genuine least-squares solve.
    let phi_matrix = solve_least_squares(&es1, &es2)?;

    // Phi is generally NOT symmetric, so its eigenvalues are genuinely
    // complex in general; reusing the symmetric-only `compute_eigendecomposition`
    // here would either reject the matrix or silently discard the
    // rotational (phase) information that IS the ESPRIT frequency estimate.
    // In the (near-)noiseless case the eigenvalues of Phi lie on the unit
    // circle at exp(j*2*pi*f_k); recover f_k from the eigenvalue phase.
    let (phi_eigenvalues, _phi_vecs) = linalg_eig(&phi_matrix.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("ESPRIT eigendecomposition failed: {e}"))
    })?;

    let mut freq_power_pairs: Vec<(f64, f64)> = Vec::new();
    for eigenval in phi_eigenvalues.iter() {
        // Real coefficients guarantee eigenvalues occur in complex-conjugate
        // pairs; keep only one (non-negative angle) representative of each.
        if eigenval.im < 0.0 {
            continue;
        }
        let angle = eigenval.im.atan2(eigenval.re);
        let freq = angle.abs() / (2.0 * PI);
        // Magnitude close to 1.0 indicates a genuine (well-conditioned)
        // signal root rather than a numerical artifact.
        freq_power_pairs.push((freq, eigenval.norm()));
    }
    freq_power_pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (frequencies, powers): (Vec<f64>, Vec<f64>) = freq_power_pairs.into_iter().unzip();

    let n_signals = frequencies.len();
    Ok(HighResolutionResult {
        frequencies,
        powers,
        method: HighResolutionMethod::ESPRIT,
        model_order,
        n_signals,
    })
}

/// Eigenvectors of the noise subspace
fn noise_subspace(signal: &Array1<f64>, n_signals: usize) -> SignalResult<Vec<Array1<f64>>> {
    let model_order = (signal.len() / 3).min(50);
    let covariance = estimate_covariance_matrix_fb(signal, model_order)?;
    let (eigenvalues, eigenvectors) = compute_eigendecomposition(&covariance)?;
    let mut order: Vec<usize> = (0..model_order).collect();
    order.sort_by(|&i, &j| eigenvalues[j].total_cmp(&eigenvalues[i]));
    let columns = order[n_signals..].iter();
    Ok(columns
        .map(|&k| eigenvectors.column(k).to_owned())
        .collect())
}

/// Minimum norm algorithm (Kumaresan and Tufts, IEEE Trans. AES 19, 134, 1983)
///
/// Pseudospectrum, in dB below its maximum, of the shortest vector in the noise subspace with the first element 1
fn min_norm_spectrum(
    signal: &Array1<f64>,
    n_signals: usize,
    n_frequencies: usize,
) -> SignalResult<HighResolutionResult> {
    let noise = noise_subspace(signal, n_signals)?;
    let model_order = noise[0].len();
    let mut shortest = Array1::<f64>::zeros(model_order);
    for vector in &noise {
        shortest.scaled_add(vector[0], vector);
    }
    // The first element of the projected unit vector is the square of its length
    if !(shortest[0] > 1e-14) {
        return Err(SignalError::ComputationError(
            "The noise subspace has no vector with the first element 1".to_string(),
        ));
    }
    let frequencies: Vec<f64> = (0..n_frequencies)
        .map(|i| i as f64 / n_frequencies as f64)
        .collect();
    let scale = 1.0 / shortest[0];
    let levels: Vec<f64> = frequencies
        .iter()
        .map(|f| {
            let terms = shortest.iter().enumerate();
            let product: Complex64 = terms
                .map(|(k, d)| Complex64::from_polar(scale * d, 2.0 * PI * f * k as f64))
                .sum();
            product.norm_sqr().max(1e-30)
        })
        .collect();
    let lowest = levels.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(HighResolutionResult {
        frequencies,
        powers: levels.iter().map(|x| 10.0 * (lowest / x).log10()).collect(),
        method: HighResolutionMethod::MinNorm,
        model_order,
        n_signals,
    })
}

/// Root-MUSIC algorithm (Barabell, ICASSP 1983)
///
/// The frequencies are the angles of the `n_signals` roots next to the unit circle, in it, of the polynomial whose values
/// on the circle are the inverse of the MUSIC pseudospectrum. Of two conjugate roots only the one with the positive
/// angle is returned. The powers are the moduli of the roots.
fn root_music_estimation(
    signal: &Array1<f64>,
    n_signals: usize,
) -> SignalResult<HighResolutionResult> {
    let noise = noise_subspace(signal, n_signals)?;
    let model_order = noise[0].len();
    // Autocorrelations of the eigenvectors, a symmetric polynomial
    let lag = |k: usize| -> f64 {
        let products = |v: &Array1<f64>| (0..model_order - k).map(|i| v[i] * v[i + k]).sum::<f64>();
        noise.iter().map(products).sum()
    };
    let lags: Vec<f64> = (0..model_order).map(lag).collect();
    let mut degree = model_order - 1;
    while degree > 0 && lags[degree].abs() < 1e-14 * lags[0] {
        degree -= 1;
    }
    let size = 2 * degree;
    if size == 0 {
        return Err(SignalError::ComputationError(
            "The polynomial of the noise subspace is constant".to_string(),
        ));
    }
    let mut companion = Array2::<f64>::zeros((size, size));
    for i in 0..size {
        companion[[i, size - 1]] = -lags[i.abs_diff(degree)] / lags[degree];
        if i > 0 {
            companion[[i, i - 1]] = 1.0;
        }
    }
    let (roots, _) = linalg_eig(&companion.view(), None)
        .map_err(|e| SignalError::ComputationError(format!("Root-MUSIC failed: {e}")))?;
    // Roots come in pairs z, 1 / z*. Without noise both are on the circle, and rounding moves them by about 1e-8 in any
    // direction
    let mut candidates: Vec<Complex64> = roots
        .iter()
        .copied()
        .filter(|z| z.norm() < 1.0 + 1e-5 && z.im > -1e-5)
        .collect();
    candidates.sort_by(|a, b| b.norm().total_cmp(&a.norm()));
    let mut chosen: Vec<Complex64> = Vec::new();
    let mut count = 0;
    for z in candidates {
        if count >= n_signals {
            break;
        }
        if chosen.iter().any(|other| (z - other).norm() < 1e-5) {
            continue;
        }
        count += if z.im.abs() < 1e-5 { 1 } else { 2 };
        chosen.push(z);
    }
    let mut lines: Vec<(f64, f64)> = chosen
        .iter()
        .map(|z| (z.arg().abs() / (2.0 * PI), z.norm()))
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (frequencies, powers): (Vec<f64>, Vec<f64>) = lines.into_iter().unzip();
    Ok(HighResolutionResult {
        n_signals: frequencies.len(),
        frequencies,
        powers,
        method: HighResolutionMethod::RootMUSIC,
        model_order,
    })
}

/// Helper function to solve the linear system `a * x = b` (or `a * X = B`
/// for a matrix of right-hand sides) for a square coefficient matrix `a`.
///
/// Delegates to [`scirs2_linalg::solve_multiple`], a genuine LU-based
/// solver, rather than fabricating a placeholder (partial-identity) result.
#[allow(dead_code)]
fn solve_linear_system(a: &Array2<f64>, b: &Array2<f64>) -> SignalResult<Array2<f64>> {
    linalg_solve_multiple(&a.view(), &b.view(), None)
        .map_err(|e| SignalError::ComputationError(format!("Linear system solve failed: {e}")))
}

/// Helper function to solve least squares problem
#[allow(dead_code)]
fn solve_least_squares(a: &Array2<f64>, b: &Array2<f64>) -> SignalResult<Array2<f64>> {
    // Solve min ||Ax - b||^2 using normal equations: A^T A x = A^T b
    let ata = a.t().dot(a);
    let atb = a.t().dot(b);
    solve_linear_system(&ata, &atb)
}

/// Compute the eigendecomposition of a real symmetric (or numerically
/// near-symmetric, e.g. sample-covariance) matrix.
///
/// Delegates to [`scirs2_linalg::eigh`], a genuine symmetric eigensolver
/// (closed-form for small matrices, iterative for larger ones), rather than
/// fabricating a placeholder `(ones, identity)` result. Callers such as
/// MUSIC/ESPRIT/Pisarenko rely on the returned eigenvectors actually
/// spanning the signal/noise subspaces of the input matrix.
#[allow(dead_code)]
pub fn compute_eigendecomposition(
    matrix: &Array2<f64>,
) -> SignalResult<(Array1<f64>, Array2<f64>)> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SignalError::ShapeMismatch(format!(
            "compute_eigendecomposition requires a square matrix, got {:?}",
            matrix.dim()
        )));
    }

    // Symmetrize defensively: callers pass sample-covariance-type matrices
    // that are symmetric in exact arithmetic but may carry a few ULPs of
    // floating-point asymmetry, which the underlying solver's strict
    // symmetry check would otherwise reject outright.
    let mut symmetric = matrix.to_owned();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (symmetric[[i, j]] + symmetric[[j, i]]);
            symmetric[[i, j]] = avg;
            symmetric[[j, i]] = avg;
        }
    }

    linalg_eigh(&symmetric.view(), None)
        .map_err(|e| SignalError::ComputationError(format!("Eigendecomposition failed: {e}")))
}

/// Compute matrix determinant.
///
/// Delegates to [`scirs2_linalg::det`] (closed-form for small matrices,
/// LU-based for larger ones) rather than fabricating a placeholder `1.0`
/// for matrices larger than 2x2.
#[allow(dead_code)]
fn compute_matrix_determinant(matrix: &Array2<f64>) -> SignalResult<f64> {
    linalg_det(&matrix.view(), None)
        .map_err(|e| SignalError::ComputationError(format!("Determinant computation failed: {e}")))
}

/// Compute matrix inverse.
///
/// Delegates to [`scirs2_linalg::inv`] (closed-form for small matrices,
/// LU-based for larger ones) rather than fabricating a placeholder identity
/// matrix for matrices larger than 2x2.
#[allow(dead_code)]
fn compute_matrix_inverse(matrix: &Array2<f64>) -> SignalResult<Array2<f64>> {
    linalg_inv(&matrix.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("Matrix inverse computation failed: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_var_model_estimation() {
        // Test with simple 2-variable VAR(1) model
        let n_vars = 2;
        let n_obs = 100;
        let order = 1;

        // Generate test data
        let mut data = Array2::zeros((n_vars, n_obs));
        for t in 1..n_obs {
            data[[0, t]] = 0.5 * data[[0, t - 1]] + 0.1;
            data[[1, t]] = 0.3 * data[[0, t - 1]] + 0.7 * data[[1, t - 1]] + 0.1;
        }

        let config = AdvancedParametricConfig::default();
        let result = estimate_var_model(&data, order, &config).expect("Operation failed");

        assert_eq!(result.order, order);
        assert_eq!(result.n_vars, n_vars);
        assert!(result.log_likelihood.is_some());
        assert_eq!(result.ar_matrices.len(), order);
    }

    #[test]
    fn test_high_resolution_spectrum() {
        // Test MUSIC algorithm
        let n = 200;
        let signal: Array1<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.01;
                (2.0 * PI * 10.0 * t).sin() + 0.5 * (2.0 * PI * 20.0 * t).sin()
            })
            .collect();

        let result = high_resolution_spectral_estimation(
            &signal,
            2, // Two sinusoids
            HighResolutionMethod::MUSIC,
            512,
        )
        .expect("Operation failed");

        assert_eq!(result.method, HighResolutionMethod::MUSIC);
        assert_eq!(result.n_signals, 2);
        assert!(result.frequencies.len() > 0);
        assert_eq!(result.frequencies.len(), result.powers.len());
    }

    #[test]
    fn test_regularization_methods() {
        let n_obs = 50;
        let n_regressors = 10;

        let y = Array2::ones((2, n_obs));
        let x = Array2::ones((n_regressors, n_obs));

        // Test Ridge regression
        let ridge_result = estimate_var_coefficients(&y, &x, RegularizationMethod::Ridge, 0.1)
            .expect("Operation failed");

        assert_eq!(ridge_result.dim(), (2, n_regressors));

        // Test LASSO regression
        let lasso_result = estimate_var_coefficients(&y, &x, RegularizationMethod::Lasso, 0.1)
            .expect("Operation failed");

        assert_eq!(lasso_result.dim(), (2, n_regressors));
    }

    #[test]
    fn test_compute_eigendecomposition_is_real() {
        // Non-trivial symmetric matrix (not the identity, not all-ones) so a
        // fabricated `(ones, identity)` result is numerically
        // distinguishable from a genuine eigendecomposition.
        let matrix =
            Array2::from_shape_vec((3, 3), vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0])
                .expect("Operation failed");

        let (eigenvalues, eigenvectors) =
            compute_eigendecomposition(&matrix).expect("eigendecomposition should succeed");

        assert_eq!(eigenvalues.len(), 3);
        assert_eq!(eigenvectors.dim(), (3, 3));

        // Verify the defining property A*v = lambda*v for every eigenpair;
        // a fabricated (ones, identity) result would fail this since
        // A*e_0 = [4, 1, 0] != 1.0 * e_0 = [1, 0, 0].
        for k in 0..3 {
            let v = eigenvectors.column(k).to_owned();
            let av = matrix.dot(&v);
            for i in 0..3 {
                assert!(
                    (av[i] - eigenvalues[k] * v[i]).abs() < 1e-6,
                    "A*v != lambda*v at eigenpair {k}, component {i}: {} vs {}",
                    av[i],
                    eigenvalues[k] * v[i]
                );
            }
        }

        // Eigenvalues must not all be 1.0 (the fabricated placeholder value).
        assert!(eigenvalues.iter().any(|&ev| (ev - 1.0).abs() > 1e-6));
    }

    #[test]
    fn test_esprit_estimation_finds_nonempty_frequencies() {
        let n = 300;
        let f0 = 0.15_f64;
        // A single real sinusoid spans a 2-D (cosine/sine) signal subspace.
        let signal: Array1<f64> = (0..n).map(|i| (2.0 * PI * f0 * i as f64).sin()).collect();

        let result =
            high_resolution_spectral_estimation(&signal, 2, HighResolutionMethod::ESPRIT, 256)
                .expect("ESPRIT should succeed");

        assert_eq!(result.method, HighResolutionMethod::ESPRIT);
        // Under the previous fabricated eigendecomposition, Phi's
        // eigenvalues were always exactly 1.0, so the `0.0 < val < 1.0`
        // acceptance filter discarded every candidate and `frequencies`
        // was always empty regardless of the input signal.
        assert!(
            !result.frequencies.is_empty(),
            "ESPRIT should recover at least one frequency from a single-tone signal"
        );
        assert_eq!(result.frequencies.len(), result.powers.len());

        let min_err = result
            .frequencies
            .iter()
            .map(|&f| (f - f0).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_err < 0.03,
            "expected a frequency near {f0}, got {:?}",
            result.frequencies
        );
    }

    #[test]
    fn test_solve_linear_system_solves_real_system() {
        // A non-trivial system with two distinct (non-constant) right-hand
        // sides; a fabricated partial-identity result would fail A*X == B.
        let a = Array2::from_shape_vec((3, 3), vec![2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0])
            .expect("Operation failed");
        let b = Array2::from_shape_vec((3, 2), vec![3.0, 1.0, 5.0, 2.0, 8.0, 3.0])
            .expect("Operation failed");

        let x = solve_linear_system(&a, &b).expect("solve should succeed");
        assert_eq!(x.dim(), (3, 2));

        let ax = a.dot(&x);
        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (ax[[i, j]] - b[[i, j]]).abs() < 1e-8,
                    "A*X != B at ({i},{j}): {} vs {}",
                    ax[[i, j]],
                    b[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_matrix_determinant_and_inverse_for_3x3() {
        let matrix =
            Array2::from_shape_vec((3, 3), vec![2.0, 0.0, 1.0, 1.0, 3.0, 2.0, 0.0, 1.0, 1.0])
                .expect("Operation failed");

        // Independently-computed determinant: 2*(3*1-2*1) - 0 + 1*(1*1-3*0) = 3.0
        let det = compute_matrix_determinant(&matrix).expect("det should succeed");
        assert!((det - 3.0).abs() < 1e-8, "expected det=3.0, got {det}");
        // A fabricated placeholder would have returned 1.0 for n>2.
        assert!((det - 1.0).abs() > 1e-6);

        let inv = compute_matrix_inverse(&matrix).expect("inverse should succeed");
        let identity = matrix.dot(&inv);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (identity[[i, j]] - expected).abs() < 1e-6,
                    "A*A^-1 != I at ({i},{j}): {}",
                    identity[[i, j]]
                );
            }
        }
    }

    /// References: `statsmodels.tsa.api.VAR(x).fit(2, trend="n")`, and the normal equations in NumPy for the penalty
    /// 50
    #[test]
    fn var_coefficients_and_likelihood() {
        let n = 400;
        let e = [5, 6].map(|seed| crate::prediction_error::tests::noise(n, seed));
        let lags = [[[0.5, -0.3], [0.2, 0.4]], [[0.1, 0.25], [-0.2, 0.3]]];
        let mut x = Array2::<f64>::zeros((2, n));
        for t in 0..n {
            for i in 0..2 {
                let mut value = e[i][t];
                for (lag, a) in lags.iter().enumerate().take_while(|(lag, _)| *lag < t) {
                    value += a[i][0] * x[[0, t - lag - 1]] + a[i][1] * x[[1, t - lag - 1]];
                }
                x[[i, t]] = value;
            }
        }
        let fit = |method, strength| {
            let config = AdvancedParametricConfig {
                regularization_method: method,
                regularization_strength: strength,
                ..AdvancedParametricConfig::default()
            };
            let model = estimate_var_model(&x, 2, &config).expect("VAR");
            // For each variable, the coefficients of all regressors
            let rows: Vec<f64> = (0..2)
                .flat_map(|i| (0..4).map(move |k| (k / 2, i, k % 2)))
                .map(|(lag, i, j)| model.ar_matrices[lag][[i, j]])
                .collect();
            (rows, model)
        };
        let close = |found: &[f64], expected: &[f64]| {
            assert_eq!(found.len(), expected.len());
            for (f, e) in found.iter().zip(expected) {
                assert!((f - e).abs() < 1e-10, "{found:?} {expected:?}");
            }
        };
        let free = [
            0.4678655592962619,
            -0.3364378401255933,
            0.2350005806193904,
            0.3927104754116316,
            0.1689442231502944,
            0.31271584275310454,
            -0.16548419471539066,
            0.2832009134410712,
        ];
        // By lag, equation, variable
        let by_row = [0, 1, 4, 5, 2, 3, 6, 7].map(|k: usize| free[k]);
        for method in [
            RegularizationMethod::Ridge,
            RegularizationMethod::Lasso,
            RegularizationMethod::ElasticNet,
            RegularizationMethod::Tikhonov,
        ] {
            let (rows, model) = fit(method, 0.0);
            close(&rows, &by_row);
            let covariance: Vec<f64> = model.innovation_cov.iter().copied().collect();
            close(
                &covariance,
                &[
                    0.0825818272730976,
                    0.00829855339109455,
                    0.00829855339109455,
                    0.07984326365191786,
                ],
            );
            let likelihood = model.log_likelihood.expect("likelihood");
            assert!(
                (likelihood - -128.0762888373215).abs() < 1e-8,
                "{likelihood}"
            );
        }
        close(
            &fit(RegularizationMethod::Ridge, 50.0).0,
            &[
                0.2197121120519138,
                -0.08798977216076637,
                0.13838822021499,
                0.08220381348477425,
                0.09037518416236756,
                0.22486313126736152,
                -0.025557148138098708,
                0.17633856573124013,
            ],
        );
        close(
            &fit(RegularizationMethod::Tikhonov, 50.0).0,
            &[
                0.2952188238653086,
                0.11545165490614713,
                0.08008002029312815,
                0.05397504326189747,
                0.14095533881561245,
                0.1748129275948946,
                0.1648419486896003,
                0.2561992769577365,
            ],
        );

        // Conditions of the minimum of the lasso and of the elastic net
        for (method, l1, l2) in [
            (RegularizationMethod::Lasso, 4.0, 0.0),
            (RegularizationMethod::ElasticNet, 2.0, 2.0),
        ] {
            let (rows, _) = fit(method, 4.0);
            assert!(rows.iter().any(|b| *b != 0.0));
            for i in 0..2 {
                for k in 0..4 {
                    let at = |k: usize, t: usize| x[[k % 2, t - 1 - k / 2]];
                    let gradient: f64 = (2..n)
                        .map(|t| {
                            let past: f64 = (0..4).map(|m| rows[4 * i + m] * at(m, t)).sum();
                            at(k, t) * (x[[i, t]] - past)
                        })
                        .sum();
                    let b = rows[4 * i + k];
                    if b == 0.0 {
                        assert!(gradient.abs() <= l1 + 1e-8);
                    } else {
                        assert!((gradient - l1 * b.signum() - l2 * b).abs() < 1e-8);
                    }
                }
            }
        }
    }

    /// Reference: the same quantities from `numpy.linalg.eigh` and `numpy.roots`
    #[test]
    fn min_norm_and_root_music() {
        let noise = crate::prediction_error::tests::noise(120, 8);
        let signal = |level: f64| -> Array1<f64> {
            (0..120)
                .map(|t| {
                    let phase = 2.0 * PI * t as f64;
                    (0.1 * phase).sin() + 0.8 * (0.23 * phase + 1.0).cos() + level * noise[t]
                })
                .collect()
        };
        let exact = high_resolution_spectral_estimation(
            &signal(0.0),
            4,
            HighResolutionMethod::RootMUSIC,
            64,
        )
        .expect("lines");
        assert_eq!(exact.frequencies.len(), 2);
        assert!((exact.frequencies[0] - 0.1).abs() < 1e-7);
        assert!((exact.frequencies[1] - 0.23).abs() < 1e-7);

        let root = high_resolution_spectral_estimation(
            &signal(1.0),
            4,
            HighResolutionMethod::RootMUSIC,
            64,
        )
        .expect("lines");
        for (found, expected) in root.frequencies.iter().chain(&root.powers).zip(ROOTS) {
            assert!((found - expected).abs() < 1e-8, "{found} {expected}");
        }
        let norm =
            high_resolution_spectral_estimation(&signal(1.0), 4, HighResolutionMethod::MinNorm, 10)
                .expect("spectrum");
        for (found, expected) in norm.powers.iter().zip(MIN_NORM) {
            assert!((found - expected).abs() < 1e-7, "{found} {expected}");
        }
    }

    const ROOTS: [f64; 4] = [
        0.10006500168742281,
        0.2302801375464723,
        0.9992004756344403,
        0.9983460363267134,
    ];
    const MIN_NORM: [f64; 10] = [
        -37.12608296846789,
        -2.024123352295821e-12,
        -36.20021170606099,
        -37.8505445762299,
        -37.573194276089936,
        -37.53898024921564,
        -37.57319427608995,
        -37.85054457622985,
        -36.20021170606099,
        0.0,
    ];
}
