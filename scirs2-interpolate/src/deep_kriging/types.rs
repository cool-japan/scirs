//! Types for Deep Kriging and GP Surrogate modules.
//!
//! This module defines configuration types, kernel specifications,
//! acquisition functions, and result containers for neural-basis kriging
//! and Gaussian process surrogate modelling.

use crate::error::{InterpolateError, InterpolateResult};

// ---------------------------------------------------------------------------
// Activation function
// ---------------------------------------------------------------------------

/// Activation function used in MLP layers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Activation {
    /// Rectified Linear Unit: max(0, x)
    ReLU,
    /// Hyperbolic tangent
    Tanh,
    /// Logistic sigmoid: 1 / (1 + exp(-x))
    Sigmoid,
    /// Exponential Linear Unit: x if x > 0 else alpha*(exp(x)-1)
    ELU { alpha: f64 },
}

impl Activation {
    /// Apply the activation function element-wise.
    pub fn apply(&self, x: f64) -> f64 {
        match self {
            Activation::ReLU => x.max(0.0),
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::ELU { alpha } => {
                if x > 0.0 {
                    x
                } else {
                    alpha * (x.exp() - 1.0)
                }
            }
        }
    }

    /// Derivative of the activation function.
    pub fn derivative(&self, x: f64) -> f64 {
        match self {
            Activation::ReLU => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
            Activation::Sigmoid => {
                let s = 1.0 / (1.0 + (-x).exp());
                s * (1.0 - s)
            }
            Activation::ELU { alpha } => {
                if x > 0.0 {
                    1.0
                } else {
                    alpha * x.exp()
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deep Kriging config
// ---------------------------------------------------------------------------

/// Configuration for Neural Basis Kriging (Deep Kriging).
///
/// An MLP learns nonlinear basis functions that are fed into ordinary kriging.
#[derive(Debug, Clone)]
pub struct DeepKrigingConfig {
    /// Sizes of hidden layers in the MLP (e.g. `[32, 16]`).
    pub hidden_layers: Vec<usize>,
    /// Learning rate for gradient descent on MLP weights.
    pub learning_rate: f64,
    /// Number of training epochs (alternating optimisation steps).
    pub epochs: usize,
    /// Activation function used between layers.
    pub activation: Activation,
    /// Dimension of the basis output (last MLP layer).
    pub basis_dim: usize,
    /// Seed for reproducible weight initialisation.
    pub seed: u64,
}

impl Default for DeepKrigingConfig {
    fn default() -> Self {
        Self {
            hidden_layers: vec![32, 16],
            learning_rate: 0.01,
            epochs: 100,
            activation: Activation::Tanh,
            basis_dim: 8,
            seed: 42,
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel types for GP surrogate
// ---------------------------------------------------------------------------

/// Kernel (covariance function) type for Gaussian process surrogate.
///
/// With `r = ||x - x'||` and `t = r / lengthscale` the kernels are
/// `SquaredExponential`: `variance exp(-t^2 / 2)`;
/// `Matern` with `nu = 1/2`: `variance exp(-t)`;
/// `nu = 3/2`: `variance (1 + sqrt(3) t) exp(-sqrt(3) t)`;
/// `nu = 5/2`: `variance (1 + sqrt(5) t + 5 t^2 / 3) exp(-sqrt(5) t)`;
/// `RationalQuadratic`: `variance (1 + t^2 / (2 alpha))^(-alpha)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum KernelType {
    /// Squared exponential (RBF) kernel:
    /// k(x, x') = variance * exp(-||x-x'||^2 / (2 * lengthscale^2))
    SquaredExponential {
        /// Characteristic lengthscale.
        lengthscale: f64,
        /// Signal variance.
        variance: f64,
    },
    /// Matern kernel with smoothness parameter nu.
    /// Supported nu values: 0.5 (exponential), 1.5, 2.5.
    Matern {
        /// Smoothness parameter (0.5, 1.5, or 2.5).
        nu: f64,
        /// Characteristic lengthscale.
        lengthscale: f64,
        /// Signal variance.
        variance: f64,
    },
    /// Rational quadratic kernel:
    /// k(x, x') = variance * (1 + ||x-x'||^2 / (2 * alpha * lengthscale^2))^(-alpha)
    RationalQuadratic {
        /// Scale mixture parameter.
        alpha: f64,
        /// Characteristic lengthscale.
        lengthscale: f64,
        /// Signal variance.
        variance: f64,
    },
}

impl Default for KernelType {
    fn default() -> Self {
        KernelType::SquaredExponential {
            lengthscale: 1.0,
            variance: 1.0,
        }
    }
}

impl KernelType {
    /// Check the hyperparameters: lengthscale, variance and `alpha` must be
    /// finite and positive, and the Matern smoothness `nu` must be exactly
    /// 0.5, 1.5 or 2.5 (no other value is implemented, and none is silently
    /// replaced by another kernel).
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] naming the offending parameter.
    pub fn validate(&self) -> InterpolateResult<()> {
        fn positive(name: &str, v: f64) -> InterpolateResult<()> {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(InterpolateError::invalid_input(format!(
                    "kernel {name} must be finite and positive, got {v}"
                )))
            }
        }
        positive("lengthscale", self.lengthscale())?;
        positive("variance", self.signal_variance())?;
        match *self {
            KernelType::Matern { nu, .. } => {
                if nu == 0.5 || nu == 1.5 || nu == 2.5 {
                    Ok(())
                } else {
                    Err(InterpolateError::invalid_input(format!(
                        "Matern nu must be 0.5, 1.5 or 2.5, got {nu}"
                    )))
                }
            }
            KernelType::RationalQuadratic { alpha, .. } => positive("alpha", alpha),
            _ => Ok(()),
        }
    }

    /// Evaluate the kernel between two points.
    ///
    /// Returns `NaN` for a Matern kernel whose `nu` is not 0.5, 1.5 or 2.5
    /// (see [`KernelType::validate`], which the fitting code applies first).
    pub fn evaluate(&self, x: &[f64], xp: &[f64]) -> f64 {
        let sq_dist: f64 = x
            .iter()
            .zip(xp.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();

        match self {
            KernelType::SquaredExponential {
                lengthscale,
                variance,
            } => {
                let l2 = lengthscale * lengthscale;
                variance * (-sq_dist / (2.0 * l2)).exp()
            }
            KernelType::Matern {
                nu,
                lengthscale,
                variance,
            } => {
                let r = sq_dist.sqrt() / lengthscale;
                if *nu == 0.5 {
                    // Matern 1/2 = exponential
                    variance * (-r).exp()
                } else if *nu == 1.5 {
                    // Matern 3/2
                    let s3 = 3.0_f64.sqrt() * r;
                    variance * (1.0 + s3) * (-s3).exp()
                } else if *nu == 2.5 {
                    // Matern 5/2
                    let s5 = 5.0_f64.sqrt() * r;
                    variance * (1.0 + s5 + s5 * s5 / 3.0) * (-s5).exp()
                } else {
                    f64::NAN
                }
            }
            KernelType::RationalQuadratic {
                alpha,
                lengthscale,
                variance,
            } => {
                let l2 = lengthscale * lengthscale;
                variance * (1.0 + sq_dist / (2.0 * alpha * l2)).powf(-alpha)
            }
        }
    }

    /// Return the signal variance of the kernel.
    pub fn signal_variance(&self) -> f64 {
        match self {
            KernelType::SquaredExponential { variance, .. } => *variance,
            KernelType::Matern { variance, .. } => *variance,
            KernelType::RationalQuadratic { variance, .. } => *variance,
        }
    }

    /// Return the lengthscale of the kernel.
    pub fn lengthscale(&self) -> f64 {
        match self {
            KernelType::SquaredExponential { lengthscale, .. } => *lengthscale,
            KernelType::Matern { lengthscale, .. } => *lengthscale,
            KernelType::RationalQuadratic { lengthscale, .. } => *lengthscale,
        }
    }
}

// ---------------------------------------------------------------------------
// Acquisition functions
// ---------------------------------------------------------------------------

/// Acquisition function for Bayesian optimisation.
///
/// The conventions are mixed, as in most libraries: EI, PI and LCB are for
/// **minimisation** of the objective (`f_best` is the lowest value seen so
/// far), UCB is for maximisation.  See [`AcquisitionFunction::value`] for the
/// formulas.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum AcquisitionFunction {
    /// Expected Improvement: EI(x) = sigma * [z*Phi(z) + phi(z)], `z = (f_best - mu) / sigma`
    #[default]
    EI,
    /// Probability of Improvement: `Phi(z)`.
    PI,
    /// Upper Confidence Bound `mu + kappa sigma` with exploration weight kappa.
    UCB(f64),
    /// Lower Confidence Bound `mu - kappa sigma` with exploration weight kappa.
    LCB(f64),
}

// ---------------------------------------------------------------------------
// GP Surrogate config
// ---------------------------------------------------------------------------

/// Configuration for the Gaussian process surrogate model.
#[derive(Debug, Clone)]
pub struct GPSurrogateConfig {
    /// Covariance kernel.
    pub kernel: KernelType,
    /// Observation noise variance (added to diagonal of K).  Must be finite
    /// and non-negative; with `0.0` the matrix must be positive definite
    /// without help, otherwise `fit` fails (there is no hidden jitter).
    pub noise: f64,
    /// Whether to optimise lengthscale, signal variance and noise via the
    /// log marginal likelihood (the configured values are the first start).
    pub optimize_hyperparams: bool,
    /// Number of additional starting points (deterministic pseudo-random,
    /// log-uniform in the search box) for the hyperparameter optimisation,
    /// besides the start at the configured values.
    pub n_restarts: usize,
    /// Maximum number of Nelder-Mead iterations per start of the
    /// hyperparameter optimisation.
    pub max_opt_iterations: usize,
}

impl Default for GPSurrogateConfig {
    fn default() -> Self {
        Self {
            kernel: KernelType::default(),
            noise: 1e-6,
            optimize_hyperparams: false,
            n_restarts: 3,
            max_opt_iterations: 100,
        }
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of a GP surrogate prediction.
#[derive(Debug, Clone)]
pub struct SurrogateResult {
    /// Predictive means at query points.
    pub predictions: Vec<f64>,
    /// Predictive variances at query points.
    pub variances: Vec<f64>,
    /// Optimised hyperparameters (kernel parameters + noise).
    pub hyperparameters: Vec<f64>,
}
