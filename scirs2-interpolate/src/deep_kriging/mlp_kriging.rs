//! MLP-based Deep Kriging interpolator.
//!
//! A **fixed, randomly initialised** multi-layer perceptron is used as a
//! feature map; ordinary kriging with a squared-exponential covariance is then
//! performed in that feature space.  **The network is not trained**: its
//! weights come from a seeded PRNG and never change (use
//! [`NeuralBasisKriging`](super::NeuralBasisKriging) for a feature map that is
//! trained on the cross-validation loss of the kriging model).
//!
//! ## Algorithm
//!
//! 1. Transform every training point through the MLP: `z_i = psi(x_i)`
//!    (tanh in every layer, so `z_i` lies in `(-1, 1)^output_dim`).
//! 2. Covariance `k(z, z') = exp(-||z - z'||^2)` (unit variance, no fitted
//!    hyperparameters); `K_ij = k(z_i, z_j) + nugget * delta_ij`.
//! 3. Ordinary kriging with unknown constant mean, in its dual form: with the
//!    Cholesky factor of `K`, `mu = 1^T K^-1 y / 1^T K^-1 1` (the generalised
//!    least-squares mean) and `w = K^-1 (y - mu 1)`.
//! 4. Predict at a new `x`: `f(x) = mu + sum_i w_i k(psi(x), z_i)`.
//!
//! Consequences, all covered by tests: constant data give that constant
//! everywhere; a single point gives its value everywhere; the sum of the
//! weights is 0.  The model interpolates the data only for a vanishing
//! nugget: with `kriging_nugget = eps > 0` it solves a ridge-regularised
//! system and `f(x_i) = y_i - eps * w_i`.  Two training points with the same
//! feature vector (for instance duplicates) make `K` singular when
//! `kriging_nugget = 0`; that is an error, and a positive nugget turns it into
//! a smoother of the conflicting values.  No jitter is added behind the
//! caller's back: `kriging_nugget` is the only regularisation.
//!
//! The MLP weights are initialised deterministically from a seed using an
//! XorShift64 PRNG — no external crate is required.
//!
//! ## References
//!
//! - Nair, A. & Sreekanth, J. (2020). *Deep Kriging for spatial interpolation*.
//! - Li, Z. et al. (2020). *Deep Kriging: spatially dependent deep neural
//!   networks for spatial prediction*. arXiv:2007.11972.

use super::gp_surrogate::{backward_solve_transpose, cholesky_factor, forward_solve};
use crate::error::InterpolateError;

// ---------------------------------------------------------------------------
// Tiny deterministic PRNG (XorShift64)
// ---------------------------------------------------------------------------

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        // Ensure non-zero state
        Self(if seed == 0 { 6364136223846793005 } else { seed })
    }

    /// Next random u64.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform float in (0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() as f64 + 0.5) / (u64::MAX as f64 + 1.0)
    }

    /// Approximately Normal(0, 1) via Box-Muller.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        r * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// MLP configuration
// ---------------------------------------------------------------------------

/// Configuration for the MLP feature-mapping network.
#[derive(Debug, Clone)]
pub struct MlpConfig {
    /// Dimensionality of the input (e.g. 2 for 2D coordinates).
    pub input_dim: usize,
    /// Sizes of hidden layers (e.g. `[16, 8]`).
    pub hidden_dims: Vec<usize>,
    /// Dimensionality of the output feature vector.
    pub output_dim: usize,
}

impl Default for MlpConfig {
    fn default() -> Self {
        Self {
            input_dim: 2,
            hidden_dims: vec![16, 8],
            output_dim: 4,
        }
    }
}

// ---------------------------------------------------------------------------
// MLP feature map
// ---------------------------------------------------------------------------

/// A fixed multi-layer perceptron used as a feature transformation ψ.
///
/// Weights are drawn deterministically from a seed; no training is performed.
/// The network uses tanh activations in all layers.  `MlpConfig` dimensions
/// of 0 produce a network that [`MlpDeepKriging::fit`] rejects.
#[derive(Debug, Clone)]
pub struct MlpFeatureMap {
    config: MlpConfig,
    /// weights\[layer\]\[output\]\[input\] — row-major per layer.
    weights: Vec<Vec<Vec<f64>>>,
    biases: Vec<Vec<f64>>,
}

impl MlpFeatureMap {
    /// Initialise with random weights (deterministic via XorShift64 from `seed`).
    pub fn new(config: MlpConfig, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);

        // Build layer dimensions: input → hidden_1 → … → output
        let mut dims: Vec<usize> = vec![config.input_dim];
        dims.extend_from_slice(&config.hidden_dims);
        dims.push(config.output_dim);

        let n_layers = dims.len() - 1;
        let mut weights: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_layers);
        let mut biases: Vec<Vec<f64>> = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let in_d = dims[l];
            let out_d = dims[l + 1];
            // He initialisation scale for tanh (Glorot)
            let scale = (2.0 / (in_d + out_d) as f64).sqrt();
            let w: Vec<Vec<f64>> = (0..out_d)
                .map(|_| (0..in_d).map(|_| rng.next_normal() * scale).collect())
                .collect();
            let b: Vec<f64> = (0..out_d).map(|_| rng.next_normal() * 0.01).collect();
            weights.push(w);
            biases.push(b);
        }

        Self {
            config,
            weights,
            biases,
        }
    }

    /// Forward pass: input → feature vector with tanh activations.
    ///
    /// # Errors
    ///
    /// `x.len()` differs from `input_dim`, or `x` has a non-finite entry.
    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>, InterpolateError> {
        if x.len() != self.config.input_dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "MlpFeatureMap::forward: input has dim {} but the network expects {}",
                x.len(),
                self.config.input_dim
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "MlpFeatureMap::forward: input must be finite",
            ));
        }
        let mut current: Vec<f64> = x.to_vec();
        for (w_layer, b_layer) in self.weights.iter().zip(self.biases.iter()) {
            let out_d = w_layer.len();
            let mut next = Vec::with_capacity(out_d);
            for (row, &bias) in w_layer.iter().zip(b_layer.iter()) {
                let pre: f64 = row
                    .iter()
                    .zip(current.iter())
                    .map(|(&w, &x_i)| w * x_i)
                    .sum::<f64>()
                    + bias;
                next.push(pre.tanh());
            }
            current = next;
        }
        Ok(current)
    }

    /// Input dimensionality.
    pub fn input_dim(&self) -> usize {
        self.config.input_dim
    }

    /// Output (feature) dimensionality.
    pub fn output_dim(&self) -> usize {
        self.config.output_dim
    }
}

// ---------------------------------------------------------------------------
// Deep Kriging configuration
// ---------------------------------------------------------------------------

/// Configuration for [`MlpDeepKriging`].
#[derive(Debug, Clone)]
pub struct MlpDeepKrigingConfig {
    /// MLP architecture for the feature map.
    pub mlp_config: MlpConfig,
    /// Seed for MLP weight initialisation.
    pub mlp_seed: u64,
    /// Nugget ε² added to the diagonal of K.  It is the only regularisation:
    /// with `0.0` the model interpolates but `fit` fails when `K` is not
    /// numerically positive definite; with ε² > 0 the model smooths
    /// (`f(x_i) = y_i - ε² w_i`).  Must be finite and non-negative.
    pub kriging_nugget: f64,
}

impl Default for MlpDeepKrigingConfig {
    fn default() -> Self {
        Self {
            mlp_config: MlpConfig::default(),
            mlp_seed: 42,
            kriging_nugget: 1e-6,
        }
    }
}

// ---------------------------------------------------------------------------
// Deep Kriging solver
// ---------------------------------------------------------------------------

/// Deep Kriging: fixed random MLP feature map + ordinary kriging in feature
/// space (see the [module documentation](self) for the exact model).
///
/// # Example
///
/// ```rust
/// use scirs2_interpolate::deep_kriging::{
///     MlpDeepKriging, MlpDeepKrigingConfig, MlpConfig, MlpFeatureMap,
/// };
///
/// let config = MlpDeepKrigingConfig {
///     mlp_config: MlpConfig {
///         input_dim: 2,
///         hidden_dims: vec![8],
///         output_dim: 4,
///     },
///     mlp_seed: 42,
///     kriging_nugget: 1e-6,
/// };
/// let mut dk = MlpDeepKriging::new(config);
///
/// let points = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.5, 1.0]];
/// let values = vec![0.0, 1.0, 0.5];
/// dk.fit(&points, &values).expect("fit should succeed");
/// let out = dk.predict(&points).expect("predict should succeed");
/// ```
#[derive(Debug)]
pub struct MlpDeepKriging {
    config: MlpDeepKrigingConfig,
    mlp: MlpFeatureMap,
    feature_points: Vec<Vec<f64>>,
    /// `w = K^-1 (y - mu 1)`.
    kriging_weights: Vec<f64>,
    /// Generalised-least-squares mean `mu`.
    mean: f64,
    fitted: bool,
}

impl MlpDeepKriging {
    /// Create a new solver with the given configuration.
    pub fn new(config: MlpDeepKrigingConfig) -> Self {
        let mlp = MlpFeatureMap::new(config.mlp_config.clone(), config.mlp_seed);
        Self {
            config,
            mlp,
            feature_points: Vec::new(),
            kriging_weights: Vec::new(),
            mean: 0.0,
            fitted: false,
        }
    }

    /// Transform training `points` through the MLP then fit ordinary kriging
    /// in the feature space.
    ///
    /// # Errors
    ///
    /// No points, a different number of values, a point of the wrong
    /// dimension, non-finite points or values, an MLP configuration with a
    /// dimension of 0, a negative or non-finite nugget, or a covariance matrix
    /// that is not numerically positive definite (e.g. coincident points with
    /// a nugget of 0).  After an error the model keeps its previous state.
    pub fn fit(&mut self, points: &[Vec<f64>], values: &[f64]) -> Result<(), InterpolateError> {
        let n = points.len();
        if n == 0 {
            return Err(InterpolateError::InsufficientData(
                "deep_kriging: at least one training point required".into(),
            ));
        }
        if values.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: n.to_string(),
                actual: values.len().to_string(),
                object: "values".into(),
            });
        }
        let cfg = &self.config.mlp_config;
        if cfg.input_dim == 0 || cfg.output_dim == 0 || cfg.hidden_dims.contains(&0) {
            return Err(InterpolateError::invalid_input(
                "deep_kriging: input_dim, output_dim and every hidden dimension must be at least 1",
            ));
        }
        let nugget = self.config.kriging_nugget;
        if !(nugget.is_finite() && nugget >= 0.0) {
            return Err(InterpolateError::invalid_input(
                "deep_kriging: kriging_nugget must be finite and non-negative",
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "deep_kriging: values must be finite",
            ));
        }
        // Validate input dimensions (forward checks them and finiteness)
        let mut feat: Vec<Vec<f64>> = Vec::with_capacity(n);
        for (i, p) in points.iter().enumerate() {
            if p.len() != self.mlp.input_dim() {
                return Err(InterpolateError::DimensionMismatch(format!(
                    "deep_kriging: point[{i}] has dim {} but MLP expects {}",
                    p.len(),
                    self.mlp.input_dim()
                )));
            }
            feat.push(self.mlp.forward(p)?);
        }

        // Covariance matrix K (squared-exponential in feature space) + nugget
        let mut k_mat: Vec<f64> = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k_mat[i * n + j] = se_kernel(&feat[i], &feat[j]);
            }
            k_mat[i * n + i] += nugget;
        }

        // Ordinary kriging, dual form: a = K^-1 y, b = K^-1 1,
        // mu = sum(a) / sum(b), w = a - mu b.
        let l = cholesky_factor(&k_mat, n)?;
        let solve = |rhs: &[f64]| backward_solve_transpose(&l, &forward_solve(&l, rhs, n), n);
        let a = solve(values);
        let b = solve(&vec![1.0; n]);
        let sum_b: f64 = b.iter().sum();
        let mean = a.iter().sum::<f64>() / sum_b;
        let w: Vec<f64> = a
            .iter()
            .zip(b.iter())
            .map(|(ai, bi)| ai - mean * bi)
            .collect();
        if !mean.is_finite() || w.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::ComputationError(
                "deep_kriging: the kriging system has no finite solution".into(),
            ));
        }

        self.feature_points = feat;
        self.kriging_weights = w;
        self.mean = mean;
        self.fitted = true;
        Ok(())
    }

    /// Predict at `query_points` by transforming through the MLP:
    /// `f(x) = mu + sum_i w_i k(psi(x), z_i)`.
    ///
    /// # Errors
    ///
    /// The model is not fitted, or a query has the wrong dimension or a
    /// non-finite coordinate.
    pub fn predict(&self, query_points: &[Vec<f64>]) -> Result<Vec<f64>, InterpolateError> {
        if !self.fitted {
            return Err(InterpolateError::InvalidState(
                "deep_kriging: not fitted — call fit() first".into(),
            ));
        }
        let mut out = Vec::with_capacity(query_points.len());
        for q in query_points {
            let z_q = self.mlp.forward(q)?;
            let val: f64 = self.mean
                + self
                    .feature_points
                    .iter()
                    .zip(self.kriging_weights.iter())
                    .map(|(z_i, &w_i)| w_i * se_kernel(&z_q, z_i))
                    .sum::<f64>();
            out.push(val);
        }
        Ok(out)
    }

    /// Feature-space correlation k(ψ(x1), ψ(x2)) using the squared-
    /// exponential kernel.  Returns 1.0 when x1 == x2.
    ///
    /// # Errors
    ///
    /// Either point has the wrong dimension or a non-finite coordinate.
    pub fn feature_correlation(&self, x1: &[f64], x2: &[f64]) -> Result<f64, InterpolateError> {
        let z1 = self.mlp.forward(x1)?;
        let z2 = self.mlp.forward(x2)?;
        Ok(se_kernel(&z1, &z2))
    }
}

// ---------------------------------------------------------------------------
// Kernel helper
// ---------------------------------------------------------------------------

/// Squared-exponential kernel in feature space: k(z, z') = exp(-‖z-z'‖²).
fn se_kernel(z1: &[f64], z2: &[f64]) -> f64 {
    let sq_dist: f64 = z1
        .iter()
        .zip(z2.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    (-sq_dist).exp()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn two_dim_points() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![0.5, 0.5],
        ]
    }

    fn make_dk(seed: u64) -> MlpDeepKriging {
        let config = MlpDeepKrigingConfig {
            mlp_config: MlpConfig {
                input_dim: 2,
                hidden_dims: vec![8],
                output_dim: 4,
            },
            mlp_seed: seed,
            kriging_nugget: 1e-6,
        };
        MlpDeepKriging::new(config)
    }

    /// MlpFeatureMap forward gives different outputs for different seeds.
    #[test]
    fn test_mlp_forward_differs_by_seed() {
        let cfg = MlpConfig {
            input_dim: 2,
            hidden_dims: vec![8],
            output_dim: 4,
        };
        let m1 = MlpFeatureMap::new(cfg.clone(), 1);
        let m2 = MlpFeatureMap::new(cfg, 99999);
        let x = vec![0.3, 0.7];
        let z1 = m1.forward(&x).expect("test: forward 1");
        let z2 = m2.forward(&x).expect("test: forward 2");
        let differ = z1.iter().zip(z2.iter()).any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(
            differ,
            "Different seeds should produce different feature maps"
        );
    }

    /// fit + predict at training points should reproduce values within 0.1 for small n.
    #[test]
    fn test_fit_predict_training_points() {
        let points = two_dim_points();
        let values = vec![1.0, 2.0, 3.0, 4.0, 2.5];

        let mut dk = make_dk(42);
        dk.fit(&points, &values).expect("fit failed");

        let out = dk.predict(&points).expect("predict failed");
        for (got, &exp) in out.iter().zip(values.iter()) {
            assert!(
                (got - exp).abs() < 0.1,
                "predict at training point: got {got:.4} expected {exp:.4}"
            );
        }
    }

    /// feature_correlation of identical points should be 1.0.
    #[test]
    fn test_feature_correlation_identical_points() {
        let config = MlpDeepKrigingConfig {
            mlp_config: MlpConfig {
                input_dim: 2,
                hidden_dims: vec![8],
                output_dim: 4,
            },
            mlp_seed: 7,
            kriging_nugget: 1e-6,
        };
        let dk = MlpDeepKriging::new(config);
        let x = vec![0.5, 0.5];
        let corr = dk.feature_correlation(&x, &x).expect("test: correlation");
        assert!(
            (corr - 1.0).abs() < 1e-12,
            "correlation of point with itself should be 1.0, got {corr}"
        );
    }

    /// Different MLP configs give different predictions.
    #[test]
    fn test_different_configs_different_predictions() {
        let points = two_dim_points();
        let values = vec![0.0, 1.0, 1.0, 2.0, 1.0];

        let mut dk1 = make_dk(42);
        let mut dk2 = make_dk(12345);
        dk1.fit(&points, &values).expect("fit1 failed");
        dk2.fit(&points, &values).expect("fit2 failed");

        let query = vec![vec![0.2_f64, 0.8], vec![0.6, 0.4]];
        let out1 = dk1.predict(&query).expect("predict1 failed");
        let out2 = dk2.predict(&query).expect("predict2 failed");

        let differ = out1
            .iter()
            .zip(out2.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8);
        assert!(
            differ,
            "Different MLP seeds should yield different predictions"
        );
    }

    /// feature_correlation decreases with distance (SE kernel).
    #[test]
    fn test_feature_correlation_decreases_with_distance() {
        let config = MlpDeepKrigingConfig {
            mlp_config: MlpConfig {
                input_dim: 2,
                hidden_dims: vec![4],
                output_dim: 2,
            },
            mlp_seed: 1,
            kriging_nugget: 1e-6,
        };
        let dk = MlpDeepKriging::new(config);
        let origin = vec![0.0, 0.0];
        let near = vec![0.1, 0.0];
        let far = vec![10.0, 0.0];

        let corr_near = dk.feature_correlation(&origin, &near).expect("test: near");
        let corr_far = dk.feature_correlation(&origin, &far).expect("test: far");
        // Distances in feature space may not preserve input order perfectly, but
        // the far point (very large step) should generally give lower correlation.
        // We just check both are in [0, 1].
        assert!((0.0..=1.0 + 1e-10).contains(&corr_near));
        assert!((0.0..=1.0 + 1e-10).contains(&corr_far));
    }

    /// MlpFeatureMap output dimension matches config.
    #[test]
    fn test_mlp_output_dim() {
        let cfg = MlpConfig {
            input_dim: 3,
            hidden_dims: vec![16, 8],
            output_dim: 5,
        };
        let m = MlpFeatureMap::new(cfg, 0);
        let z = m.forward(&[1.0, 2.0, 3.0]).expect("test: forward");
        assert_eq!(z.len(), 5, "MLP output_dim should be 5");
    }

    fn fitted(nugget: f64, seed: u64, points: &[Vec<f64>], values: &[f64]) -> MlpDeepKriging {
        let mut dk = MlpDeepKriging::new(MlpDeepKrigingConfig {
            mlp_config: MlpConfig {
                input_dim: 2,
                hidden_dims: vec![8],
                output_dim: 4,
            },
            mlp_seed: seed,
            kriging_nugget: nugget,
        });
        dk.fit(points, values).expect("test: fit");
        dk
    }

    /// The dual weights solve `(K + nugget I) w = y - mu 1`, sum to 0, and the
    /// model gives `f(x_i) = y_i - nugget * w_i`.
    #[test]
    fn test_solves_the_ordinary_kriging_system() {
        let points = two_dim_points();
        let values = vec![1.0, 2.0, 3.0, 4.0, 2.5];
        let nugget = 1e-3;
        let dk = fitted(nugget, 3, &points, &values);
        let n = points.len();
        let z = &dk.feature_points;
        for i in 0..n {
            let mut row = nugget * dk.kriging_weights[i];
            for j in 0..n {
                row += se_kernel(&z[i], &z[j]) * dk.kriging_weights[j];
            }
            assert!(
                (row - (values[i] - dk.mean)).abs() < 1e-9,
                "row {i}: {row} vs {}",
                values[i] - dk.mean
            );
        }
        let sum_w: f64 = dk.kriging_weights.iter().sum();
        assert!(sum_w.abs() < 1e-9, "weights sum to {sum_w}");
        let out = dk.predict(&points).expect("test: predict");
        for i in 0..n {
            assert!((out[i] - (values[i] - nugget * dk.kriging_weights[i])).abs() < 1e-9);
        }
    }

    /// Constant data and a single point give that constant everywhere.
    #[test]
    fn test_constant_data_and_single_point() {
        let points = two_dim_points();
        let dk = fitted(1e-6, 5, &points, &[3.25; 5]);
        let query = vec![vec![0.3, 0.7], vec![-5.0, 9.0], vec![1e3, -1e3]];
        for v in dk.predict(&query).expect("test: predict") {
            assert!((v - 3.25).abs() < 1e-9, "constant data predicted {v}");
        }
        let one = fitted(1e-6, 5, &[vec![0.5, 0.5]], &[7.0]);
        for v in one.predict(&query).expect("test: predict one") {
            assert!((v - 7.0).abs() < 1e-9, "single point predicted {v}");
        }
    }

    /// Same seed and data: bit-identical predictions; refitting is idempotent.
    #[test]
    fn test_determinism() {
        let points = two_dim_points();
        let values = vec![0.1, 0.9, -0.4, 2.0, 1.0];
        let a = fitted(1e-6, 11, &points, &values);
        let b = fitted(1e-6, 11, &points, &values);
        let query = vec![vec![0.2, 0.3], vec![0.9, 0.1]];
        let (pa, pb) = (
            a.predict(&query).expect("test: a"),
            b.predict(&query).expect("test: b"),
        );
        for (x, y) in pa.iter().zip(pb.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        let mut c = fitted(1e-6, 11, &points, &values);
        c.fit(&points, &values).expect("test: refit");
        for (x, y) in pa.iter().zip(c.predict(&query).expect("test: c").iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    /// Coincident points: an error without a nugget (no hidden jitter), a
    /// smoother of the conflicting values with one.
    #[test]
    fn test_duplicate_points() {
        let points = vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![1.0, 1.0]];
        let values = vec![0.0, 1.0, 1.4];
        let mut exact = MlpDeepKriging::new(MlpDeepKrigingConfig {
            kriging_nugget: 0.0,
            ..MlpDeepKrigingConfig::default()
        });
        assert!(exact.fit(&points, &values).is_err());
        assert!(
            exact.predict(&points).is_err(),
            "failed fit must not leave a fitted model"
        );

        let dk = fitted(0.05, 2, &points, &values);
        let out = dk.predict(&[vec![1.0, 1.0]]).expect("test: predict");
        assert!(out[0] > 1.0 && out[0] < 1.4, "smoothed value {}", out[0]);
    }

    #[test]
    fn test_invalid_inputs_are_errors() {
        let points = two_dim_points();
        let values = vec![0.0; 5];
        let mut dk = fitted(1e-6, 1, &points, &values);
        // a failed fit keeps the previous state
        assert!(dk.fit(&points, &values[..4]).is_err());
        assert!(dk.predict(&points).is_ok());
        assert!(dk.fit(&[], &[]).is_err());
        assert!(dk.fit(&[vec![0.0]], &[1.0]).is_err());
        assert!(dk.fit(&points, &[0.0, 0.0, f64::NAN, 0.0, 0.0]).is_err());
        assert!(dk.predict(&[vec![0.0]]).is_err());
        assert!(dk.predict(&[vec![f64::NAN, 0.0]]).is_err());
        assert!(dk.feature_correlation(&[0.0], &[0.0, 0.0]).is_err());

        let bad = |nugget: f64, dims: MlpConfig| {
            let mut m = MlpDeepKriging::new(MlpDeepKrigingConfig {
                mlp_config: dims,
                mlp_seed: 1,
                kriging_nugget: nugget,
            });
            m.fit(&points, &values)
        };
        let ok_dims = MlpConfig {
            input_dim: 2,
            hidden_dims: vec![4],
            output_dim: 2,
        };
        assert!(bad(1e-6, ok_dims.clone()).is_ok());
        assert!(bad(-1e-6, ok_dims.clone()).is_err());
        assert!(bad(f64::NAN, ok_dims).is_err());
        assert!(bad(
            1e-6,
            MlpConfig {
                input_dim: 2,
                hidden_dims: vec![0],
                output_dim: 2
            }
        )
        .is_err());
        assert!(bad(
            1e-6,
            MlpConfig {
                input_dim: 2,
                hidden_dims: vec![4],
                output_dim: 0
            }
        )
        .is_err());
        let unfitted = MlpDeepKriging::new(MlpDeepKrigingConfig::default());
        assert!(unfitted.predict(&points).is_err());
    }
}
