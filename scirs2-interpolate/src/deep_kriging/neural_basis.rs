//! Neural Basis Kriging (Deep Kriging)
//!
//! An MLP learns nonlinear basis functions phi(x) that map input space
//! into a latent feature space.  Ordinary kriging is then performed
//! in that transformed space, allowing the model to capture non-stationary
//! and nonlinear spatial patterns that conventional kriging cannot represent.
//!
//! ## Algorithm
//!
//! 1. **Forward**: `t_i = phi(x_i)` via an MLP (input_dim -> hidden -> basis_dim).
//! 2. **Kriging**: fit ordinary kriging on `(t, y)` with a spherical variogram
//!    whose sill is the variance of the data and whose range is the largest
//!    pairwise distance in feature space.
//! 3. **Training loss**: ordinary kriging is an exact interpolator (the
//!    variogram has `gamma(0) = 0`), so the resubstitution error at the training
//!    points is identically zero and cannot be a loss.  The loss is the mean
//!    squared **leave-one-out** (LOO) cross-validation residual
//!    `L = mean_i (y_i - yhat_{-i})^2` of the kriging model in feature space,
//!    obtained from one factorisation (Dubrule, 1983).
//! 4. **Alternating optimisation**, once per epoch:
//!    1. one gradient-descent step on the MLP parameters with the variogram
//!       held fixed.  The gradient of `L` is analytic: `OrdinaryKriging` gives
//!       `dL/dC` for the covariance block `C`, the chain rule through
//!       `C_jk = c0 - gamma(|t_j - t_k|)` gives `dL/dt_j`, and back-propagation
//!       through the MLP gives `dL/dtheta`.  The gradient is accumulated over
//!       all training points and applied once per epoch.
//!    2. re-estimate the variogram (sill and range) for the new feature map
//!       and refit the kriging.
//!
//! ### Step acceptance (backtracking)
//!
//! Step 4.2 changes the range, hence `L`, after the step has been taken, so a
//! step that lowers `L` for the fixed variogram can still raise the loss that
//! is reported.  A step of length `lr * 2^-m` is therefore accepted only if
//! the loss **after** re-estimating the variogram and refitting is strictly
//! smaller than the loss before the step; `m = 0, 1, ..., 30` are tried in this
//! order.  If none is accepted (or the kriging matrix of a trial is singular)
//! the parameters stay as they are and training stops: the next epoch would
//! repeat the same computation.  The loss therefore never increases from one
//! epoch to the next.
//!
//! ## References
//!
//! - Li, Z., et al. (2020). *Deep Kriging*. arXiv:2007.11972.
//! - Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood.
//!   *Mathematical Geology* 15(6).

use crate::error::{InterpolateError, InterpolateResult};
use crate::kriging::{OrdinaryKriging, SphericalVariogram, Variogram};

use super::types::{Activation, DeepKrigingConfig};

/// Largest number of step halvings tried by the backtracking line search.
const MAX_HALVINGS: usize = 30;

/// Per-layer forward cache: (input, pre-activation, post-activation).
type LayerCache = (Vec<f64>, Vec<f64>, Vec<f64>);

// ---------------------------------------------------------------------------
// Simple MLP (multi-layer perceptron) for basis function learning
// ---------------------------------------------------------------------------

/// A single dense layer: y = activation(W * x + b).
#[derive(Debug, Clone)]
struct DenseLayer {
    /// Weight matrix stored row-major: weights[i * input_dim + j]
    weights: Vec<f64>,
    /// Bias vector.
    biases: Vec<f64>,
    /// Number of input features.
    input_dim: usize,
    /// Number of output features.
    output_dim: usize,
    /// Activation function.
    activation: Activation,
}

impl DenseLayer {
    /// Create a layer with He initialisation (scaled random normal).
    fn new(
        input_dim: usize,
        output_dim: usize,
        activation: Activation,
        rng: &mut SimpleRng,
    ) -> Self {
        let scale = (2.0 / input_dim as f64).sqrt();
        let weights: Vec<f64> = (0..input_dim * output_dim)
            .map(|_| rng.normal() * scale)
            .collect();
        let biases = vec![0.0; output_dim];
        Self {
            weights,
            biases,
            input_dim,
            output_dim,
            activation,
        }
    }

    /// Forward pass: returns (pre_activation, post_activation).
    fn forward(&self, input: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut pre = vec![0.0; self.output_dim];
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for i in 0..self.output_dim {
            let mut s = self.biases[i];
            for j in 0..self.input_dim {
                s += self.weights[i * self.input_dim + j] * input[j];
            }
            pre[i] = s;
        }
        let post: Vec<f64> = pre.iter().map(|&v| self.activation.apply(v)).collect();
        (pre, post)
    }

    /// Backward pass: given `d_output` (gradient w.r.t. the post-activation
    /// output), **add** the weight / bias gradients to `d_weights` /
    /// `d_biases` and return the gradient w.r.t. the layer input.
    fn backward_accumulate(
        &self,
        input: &[f64],
        pre_activation: &[f64],
        d_output: &[f64],
        d_weights: &mut [f64],
        d_biases: &mut [f64],
    ) -> Vec<f64> {
        // d_pre = d_output * activation'(pre)
        let d_pre: Vec<f64> = d_output
            .iter()
            .zip(pre_activation.iter())
            .map(|(&dout, &pre)| dout * self.activation.derivative(pre))
            .collect();

        let mut d_input = vec![0.0; self.input_dim];
        for i in 0..self.output_dim {
            d_biases[i] += d_pre[i];
            for j in 0..self.input_dim {
                d_weights[i * self.input_dim + j] += d_pre[i] * input[j];
                d_input[j] += self.weights[i * self.input_dim + j] * d_pre[i];
            }
        }
        d_input
    }

    /// Number of parameters (weights then biases).
    fn num_parameters(&self) -> usize {
        self.weights.len() + self.biases.len()
    }
}

// ---------------------------------------------------------------------------
// MLP (stack of dense layers)
// ---------------------------------------------------------------------------

/// Multi-layer perceptron for learning basis functions.
#[derive(Debug, Clone)]
struct Mlp {
    layers: Vec<DenseLayer>,
}

impl Mlp {
    fn new(
        input_dim: usize,
        hidden_layers: &[usize],
        basis_dim: usize,
        activation: Activation,
        rng: &mut SimpleRng,
    ) -> Self {
        let mut layers = Vec::new();
        let mut prev_dim = input_dim;

        for &h in hidden_layers {
            layers.push(DenseLayer::new(prev_dim, h, activation, rng));
            prev_dim = h;
        }

        // Output layer uses Tanh for bounded basis functions
        layers.push(DenseLayer::new(prev_dim, basis_dim, Activation::Tanh, rng));

        Self { layers }
    }

    /// Forward pass through all layers.
    /// Returns (list of (input, pre_activation, post_activation) per layer, final output).
    fn forward(&self, input: &[f64]) -> (Vec<LayerCache>, Vec<f64>) {
        let mut current = input.to_vec();
        let mut cache = Vec::new();

        for layer in &self.layers {
            let (pre, post) = layer.forward(&current);
            cache.push((current.clone(), pre.clone(), post.clone()));
            current = post;
        }

        (cache, current)
    }

    /// Back-propagate `d_output` (gradient of the loss w.r.t. the network
    /// output of one sample) and **add** the parameter gradient of that
    /// sample to `grad`, a flat vector in the order of [`Mlp::flat_params`].
    fn backward_accumulate(
        &self,
        cache: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
        d_output: &[f64],
        grad: &mut [f64],
    ) {
        let mut d_current = d_output.to_vec();
        let mut end = grad.len();
        for (layer_idx, layer) in self.layers.iter().enumerate().rev() {
            let (ref input, ref pre, _) = cache[layer_idx];
            let start = end - layer.num_parameters();
            let (d_weights, d_biases) = grad[start..end].split_at_mut(layer.weights.len());
            d_current = layer.backward_accumulate(input, pre, &d_current, d_weights, d_biases);
            end = start;
        }
    }

    /// All parameters as one vector: for each layer, the weights (row-major)
    /// followed by the biases.
    fn flat_params(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for layer in &self.layers {
            out.extend_from_slice(&layer.weights);
            out.extend_from_slice(&layer.biases);
        }
        out
    }

    /// Plain gradient-descent update `theta <- theta - step * grad`, `grad`
    /// in the order of [`Mlp::flat_params`].
    fn descend(&mut self, grad: &[f64], step: f64) {
        let mut offset = 0;
        for layer in &mut self.layers {
            for w in layer.weights.iter_mut() {
                *w -= step * grad[offset];
                offset += 1;
            }
            for b in layer.biases.iter_mut() {
                *b -= step * grad[offset];
                offset += 1;
            }
        }
    }

    /// Overwrite the parameters (order of [`Mlp::flat_params`]).
    #[cfg(test)]
    fn set_flat_params(&mut self, params: &[f64]) {
        let mut offset = 0;
        for layer in &mut self.layers {
            for w in layer.weights.iter_mut() {
                *w = params[offset];
                offset += 1;
            }
            for b in layer.biases.iter_mut() {
                *b = params[offset];
                offset += 1;
            }
        }
    }

    /// Transform a batch of points through the MLP.
    fn transform(&self, points: &[Vec<f64>]) -> Vec<Vec<f64>> {
        points
            .iter()
            .map(|p| {
                let (_, output) = self.forward(p);
                output
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Simple PRNG (xorshift64)
// ---------------------------------------------------------------------------

/// Minimal xorshift64 PRNG for reproducible initialisation.
#[derive(Debug, Clone)]
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform [0, 1)
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Approximate standard normal via Box-Muller.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Neural Basis Kriging
// ---------------------------------------------------------------------------

/// Neural Basis Kriging interpolant.
///
/// Combines an MLP that learns nonlinear basis functions with ordinary
/// kriging in the transformed feature space.  See the [module
/// documentation](self) for the training objective (the mean squared
/// leave-one-out residual) and the alternating optimisation.
#[derive(Debug, Clone)]
pub struct NeuralBasisKriging {
    /// The MLP that maps raw coordinates to basis features.
    mlp: Mlp,
    /// Ordinary kriging fitted in the transformed space.
    kriging: OrdinaryKriging,
    /// Original training points (raw coordinates).
    train_points: Vec<Vec<f64>>,
    /// Training target values.
    train_values: Vec<f64>,
    /// Configuration used.
    config: DeepKrigingConfig,
    /// Per-point noise variances given to [`NeuralBasisKriging::fit_heteroscedastic`].
    noise_estimates: Option<Vec<f64>>,
}

impl NeuralBasisKriging {
    /// Fit a neural basis kriging model to scattered data.
    ///
    /// The MLP is trained for `config.epochs` epochs on the mean squared
    /// leave-one-out residual of the kriging model in feature space (see the
    /// module documentation); `epochs = 0` keeps the random initialisation.
    ///
    /// # Arguments
    ///
    /// * `points`  - Training data locations (n x d).
    /// * `values`  - Observed values at each location.
    /// * `config`  - Configuration controlling the MLP architecture and training.
    ///
    /// # Errors
    ///
    /// Returns an error if the data is empty, has inconsistent dimensions or
    /// non-finite entries, if the configuration is invalid (`basis_dim` or a
    /// hidden layer of size 0, a non-positive or non-finite learning rate with
    /// `epochs > 0`), if `epochs > 0` with fewer than two points (a
    /// leave-one-out loss needs two), or if the kriging matrix in feature
    /// space is singular (for instance two points mapped to the same feature
    /// vector).
    pub fn fit(
        points: Vec<Vec<f64>>,
        values: Vec<f64>,
        config: DeepKrigingConfig,
    ) -> InterpolateResult<Self> {
        Self::fit_with_nugget(points, values, 0.0, None, config)
    }

    /// Fit with heteroscedastic noise estimates.
    ///
    /// `noise_variances` holds one noise variance per training point.  Only
    /// their **mean** is used: it becomes the (uniform) nugget of the
    /// spherical variogram, i.e. it is added to the diagonal of the kriging
    /// matrix.  The individual values are not used per point, and because the
    /// variogram has `gamma(0) = 0` the nugget does not make the model smooth
    /// the data: the fitted model still reproduces every training value; the
    /// nugget only lowers the correlation between distinct points relative to
    /// the prior variance.  The per-point values are kept and available from
    /// [`NeuralBasisKriging::noise_variances`].
    ///
    /// # Errors
    ///
    /// As [`NeuralBasisKriging::fit`], and if `noise_variances` has a
    /// different length than `points` or contains a negative or non-finite
    /// value.
    pub fn fit_heteroscedastic(
        points: Vec<Vec<f64>>,
        values: Vec<f64>,
        noise_variances: Vec<f64>,
        config: DeepKrigingConfig,
    ) -> InterpolateResult<Self> {
        if noise_variances.len() != points.len() {
            return Err(InterpolateError::shape_mismatch(
                format!("{}", points.len()),
                format!("{}", noise_variances.len()),
                "noise_variances",
            ));
        }
        if noise_variances.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(InterpolateError::invalid_input(
                "noise variances must be finite and non-negative",
            ));
        }
        let mean_noise = if noise_variances.is_empty() {
            0.0
        } else {
            noise_variances.iter().sum::<f64>() / noise_variances.len() as f64
        };
        Self::fit_with_nugget(points, values, mean_noise, Some(noise_variances), config)
    }

    /// Shared body of the two `fit` entry points.
    fn fit_with_nugget(
        points: Vec<Vec<f64>>,
        values: Vec<f64>,
        nugget: f64,
        noise_estimates: Option<Vec<f64>>,
        config: DeepKrigingConfig,
    ) -> InterpolateResult<Self> {
        if points.is_empty() {
            return Err(InterpolateError::invalid_input("no data points"));
        }
        if values.len() != points.len() {
            return Err(InterpolateError::shape_mismatch(
                format!("{}", points.len()),
                format!("{}", values.len()),
                "values",
            ));
        }
        let input_dim = points[0].len();
        if input_dim == 0 || points.iter().any(|p| p.len() != input_dim) {
            return Err(InterpolateError::invalid_input(
                "every data point needs the same, non-zero number of coordinates",
            ));
        }
        if points.iter().flatten().any(|v| !v.is_finite()) || values.iter().any(|v| !v.is_finite())
        {
            return Err(InterpolateError::invalid_input(
                "points and values must be finite",
            ));
        }
        if config.basis_dim == 0 || config.hidden_layers.contains(&0) {
            return Err(InterpolateError::invalid_input(
                "basis_dim and every hidden layer size must be at least 1",
            ));
        }
        if config.epochs > 0 {
            if !(config.learning_rate.is_finite() && config.learning_rate > 0.0) {
                return Err(InterpolateError::invalid_input(
                    "learning_rate must be finite and positive",
                ));
            }
            if points.len() < 2 {
                return Err(InterpolateError::invalid_input(
                    "training on the leave-one-out loss needs at least two data points \
                     (use epochs = 0 to keep the random feature map)",
                ));
            }
        }

        let mut rng = SimpleRng::new(config.seed);
        let mut mlp = Mlp::new(
            input_dim,
            &config.hidden_layers,
            config.basis_dim,
            config.activation,
            &mut rng,
        );

        let transformed = mlp.transform(&points);
        let mut vgm = estimate_variogram(&transformed, &values, nugget);
        let mut kriging = build_kriging(transformed, &values, &vgm)?;

        if config.epochs > 0 {
            let mut loss = loo_loss(&kriging, &values)?;
            for _epoch in 0..config.epochs {
                // (1) one gradient step on the MLP with the variogram fixed
                let (cache_all, transformed) = forward_all(&mlp, &points);
                let grad = parameter_gradient(&mlp, &cache_all, &transformed, &kriging, &vgm)?;
                if grad.iter().any(|g| !g.is_finite()) || grad.iter().all(|g| *g == 0.0) {
                    break;
                }
                // (2) re-estimate the variogram and refit, accepting the step
                //     only when the reported loss decreases (backtracking)
                let mut accepted = None;
                let mut step = config.learning_rate;
                for _ in 0..=MAX_HALVINGS {
                    let mut trial = mlp.clone();
                    trial.descend(&grad, step);
                    let trial_t = trial.transform(&points);
                    let trial_vgm = estimate_variogram(&trial_t, &values, nugget);
                    if let Ok(trial_kriging) = build_kriging(trial_t, &values, &trial_vgm) {
                        if let Ok(trial_loss) = loo_loss(&trial_kriging, &values) {
                            if trial_loss < loss {
                                accepted = Some((trial, trial_vgm, trial_kriging, trial_loss));
                                break;
                            }
                        }
                    }
                    step *= 0.5;
                }
                match accepted {
                    Some((new_mlp, new_vgm, new_kriging, new_loss)) => {
                        mlp = new_mlp;
                        vgm = new_vgm;
                        kriging = new_kriging;
                        loss = new_loss;
                    }
                    // no step lowers the loss: the next epoch would repeat this one
                    None => break,
                }
            }
        }

        Ok(Self {
            mlp,
            kriging,
            train_points: points,
            train_values: values,
            config,
            noise_estimates,
        })
    }

    /// Predict at a new location.
    ///
    /// Returns `(estimate, variance)`.
    ///
    /// # Errors
    ///
    /// The dimension of `x` differs from the one of the training points.
    pub fn predict(&self, x: &[f64]) -> InterpolateResult<(f64, f64)> {
        let dim = self.train_points[0].len();
        if x.len() != dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected dim {}, got {}",
                dim,
                x.len()
            )));
        }
        let (_, transformed) = self.mlp.forward(x);
        self.kriging.predict(&transformed)
    }

    /// Predict at multiple locations.
    pub fn predict_batch(&self, points: &[Vec<f64>]) -> InterpolateResult<Vec<(f64, f64)>> {
        points.iter().map(|p| self.predict(p)).collect()
    }

    /// Return the transformed (basis) representation of input points.
    ///
    /// Every point must have the dimension of the training points.
    pub fn transform(&self, points: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.mlp.transform(points)
    }

    /// The training loss: the mean squared leave-one-out (cross-validation)
    /// residual of the kriging model in feature space,
    /// `mean_i (y_i - yhat_{-i})^2`, where `yhat_{-i}` is the prediction at
    /// training point `i` of the model fitted to the other points with the
    /// same feature map and variogram.
    ///
    /// The error of the model *at* the training points (resubstitution error)
    /// is not a loss: ordinary kriging is an exact interpolator, so it is
    /// zero (up to rounding) for every feature map and carries no information
    /// about how well the model predicts.  The leave-one-out residual does.
    ///
    /// # Errors
    ///
    /// Fewer than two training points.
    pub fn training_mse(&self) -> InterpolateResult<f64> {
        loo_loss(&self.kriging, &self.train_values)
    }

    /// Number of MLP parameters.
    pub fn num_parameters(&self) -> usize {
        self.mlp.layers.iter().map(DenseLayer::num_parameters).sum()
    }

    /// Access to the underlying config.
    pub fn config(&self) -> &DeepKrigingConfig {
        &self.config
    }

    /// The per-point noise variances passed to
    /// [`NeuralBasisKriging::fit_heteroscedastic`] (`None` after
    /// [`NeuralBasisKriging::fit`]).
    pub fn noise_variances(&self) -> Option<&[f64]> {
        self.noise_estimates.as_deref()
    }
}

// ---------------------------------------------------------------------------
// Variogram, kriging and loss in feature space
// ---------------------------------------------------------------------------

/// Spherical variogram for the transformed points: sill = variance of the
/// data (at least `1e-6`), range = largest pairwise distance (at least `1e-6`).
fn estimate_variogram(transformed: &[Vec<f64>], values: &[f64], nugget: f64) -> SphericalVariogram {
    let mut max_dist = 0.0_f64;
    for i in 0..transformed.len() {
        for j in (i + 1)..transformed.len() {
            let d: f64 = transformed[i]
                .iter()
                .zip(transformed[j].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if d > max_dist {
                max_dist = d;
            }
        }
    }
    let mean_val = values.iter().sum::<f64>() / values.len() as f64;
    let sill = values
        .iter()
        .map(|&v| (v - mean_val) * (v - mean_val))
        .sum::<f64>()
        / (values.len() as f64).max(1.0);
    SphericalVariogram {
        nugget,
        sill: sill.max(1e-6),
        range: max_dist.max(1e-6),
    }
}

/// Ordinary kriging in feature space with the given (fixed) variogram.
fn build_kriging(
    transformed: Vec<Vec<f64>>,
    values: &[f64],
    vgm: &SphericalVariogram,
) -> InterpolateResult<OrdinaryKriging> {
    OrdinaryKriging::fit(transformed, values.to_vec(), Box::new(*vgm))
}

/// Mean squared leave-one-out residual of a fitted kriging model.
fn loo_loss(kriging: &OrdinaryKriging, values: &[f64]) -> InterpolateResult<f64> {
    let loo = kriging.leave_one_out()?;
    let sum: f64 = loo
        .iter()
        .zip(values.iter())
        .map(|((pred, _), y)| (y - pred) * (y - pred))
        .sum();
    Ok(sum / values.len() as f64)
}

/// Derivative of the spherical variogram (without the nugget, which is
/// constant for `h > 0`) with respect to the distance `h`.
fn spherical_gamma_derivative(vgm: &SphericalVariogram, h: f64) -> f64 {
    if h > 0.0 && h < vgm.range {
        let r = vgm.range;
        vgm.sill * (1.5 / r - 1.5 * h * h / (r * r * r))
    } else {
        0.0
    }
}

/// Forward pass of every training point: the caches and the feature vectors.
#[allow(clippy::type_complexity)]
fn forward_all(
    mlp: &Mlp,
    points: &[Vec<f64>],
) -> (Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>>, Vec<Vec<f64>>) {
    let mut caches = Vec::with_capacity(points.len());
    let mut transformed = Vec::with_capacity(points.len());
    for p in points {
        let (cache, out) = mlp.forward(p);
        caches.push(cache);
        transformed.push(out);
    }
    (caches, transformed)
}

/// Gradient of the leave-one-out loss `L` with respect to all MLP parameters
/// (order of [`Mlp::flat_params`]) for the **fixed** variogram `vgm`, which
/// is the one `kriging` was built with.
///
/// `dL/dt_j = sum_{k != j} (G_jk + G_kj) (-gamma'(h_jk)) (t_j - t_k) / h_jk`
/// with `G` the derivative of `L` with respect to the entries of the
/// covariance block; the result is back-propagated through the MLP and
/// accumulated over all points (no update is applied here).
#[allow(clippy::type_complexity)]
fn parameter_gradient(
    mlp: &Mlp,
    caches: &[Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>],
    transformed: &[Vec<f64>],
    kriging: &OrdinaryKriging,
    vgm: &SphericalVariogram,
) -> InterpolateResult<Vec<f64>> {
    let n = transformed.len();
    let (_loss, g) = kriging.leave_one_out_loss_gradient()?;
    let mut grad = vec![0.0; mlp.flat_params().len()];
    for j in 0..n {
        let basis_dim = transformed[j].len();
        let mut d_t = vec![0.0; basis_dim];
        for k in 0..n {
            if k == j {
                continue;
            }
            let h = transformed[j]
                .iter()
                .zip(transformed[k].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if h <= 0.0 {
                continue;
            }
            let coeff = (g[j * n + k] + g[k * n + j]) * (-spherical_gamma_derivative(vgm, h)) / h;
            for c in 0..basis_dim {
                d_t[c] += coeff * (transformed[j][c] - transformed[k][c]);
            }
        }
        mlp.backward_accumulate(&caches[j], &d_t, &mut grad);
    }
    Ok(grad)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neural_basis_kriging_basic() {
        let points: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64 * 0.5]).collect();
        let values: Vec<f64> = points.iter().map(|p| (p[0]).sin()).collect();

        let config = DeepKrigingConfig {
            hidden_layers: vec![16],
            learning_rate: 0.005,
            epochs: 20,
            activation: Activation::Tanh,
            basis_dim: 4,
            seed: 42,
        };

        let nk = NeuralBasisKriging::fit(points.clone(), values.clone(), config);
        assert!(nk.is_ok(), "fit should succeed");

        let nk = nk.expect("test: fit succeeded");
        // Should at least produce predictions
        let (pred, var) = nk.predict(&[1.0]).expect("test: predict succeeded");
        assert!(pred.is_finite(), "prediction should be finite");
        assert!(var >= 0.0, "variance should be non-negative");
    }

    /// Smooth 2-D data on a small scattered design.
    fn smooth_2d(n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
        let points: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let t = i as f64;
                vec![
                    ((t * 0.618_033_988_749_895) % 1.0) * 2.0,
                    ((t * 0.754_877_666_246_693 + 0.3) % 1.0) * 2.0,
                ]
            })
            .collect();
        let values: Vec<f64> = points
            .iter()
            .map(|p| (1.5 * p[0]).sin() + 0.5 * p[1] * p[1] - 0.3 * p[0] * p[1])
            .collect();
        (points, values)
    }

    fn small_config(epochs: usize) -> DeepKrigingConfig {
        DeepKrigingConfig {
            hidden_layers: vec![6],
            learning_rate: 0.05,
            epochs,
            activation: Activation::Tanh,
            basis_dim: 3,
            seed: 7,
        }
    }

    /// Test 1: the analytic gradient of the leave-one-out loss with respect to
    /// every MLP parameter agrees with central finite differences of the loss
    /// (kriging rebuilt in feature space with the SAME fixed variogram).
    #[test]
    fn test_loo_gradient_matches_finite_differences() {
        let (points, values) = smooth_2d(10);
        let mut rng = SimpleRng::new(11);
        let mut mlp = Mlp::new(2, &[5], 3, Activation::Tanh, &mut rng);

        // A fixed variogram (non-zero nugget); its range is 1.8x the largest
        // feature distance, so no pair sits on the kink of the spherical
        // variogram at h = r and the loss is smooth in the parameters.
        let transformed = mlp.transform(&points);
        let base = estimate_variogram(&transformed, &values, 0.05);
        let vgm = SphericalVariogram {
            range: 1.8 * base.range,
            ..base
        };

        let loss_of = |m: &Mlp| -> f64 {
            let t = m.transform(&points);
            let k = build_kriging(t, &values, &vgm).expect("test: kriging");
            loo_loss(&k, &values).expect("test: loo")
        };

        let kriging = build_kriging(transformed.clone(), &values, &vgm).expect("test: kriging");
        let (cache_all, t_all) = forward_all(&mlp, &points);
        let grad =
            parameter_gradient(&mlp, &cache_all, &t_all, &kriging, &vgm).expect("test: gradient");
        let params = mlp.flat_params();
        assert_eq!(grad.len(), params.len());

        // the loss reported by the gradient code is the one rebuilt here
        let (loss_g, _) = kriging
            .leave_one_out_loss_gradient()
            .expect("test: loss gradient");
        assert!((loss_g - loss_of(&mlp)).abs() <= 1e-12 * loss_g.abs().max(1.0));

        let norm_inf = grad.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        assert!(norm_inf > 1e-8, "gradient is identically zero");
        let mut worst = 0.0_f64;
        for idx in 0..params.len() {
            let eps = 1e-6;
            let mut plus = params.clone();
            plus[idx] += eps;
            mlp.set_flat_params(&plus);
            let l_plus = loss_of(&mlp);
            let mut minus = params.clone();
            minus[idx] -= eps;
            mlp.set_flat_params(&minus);
            let l_minus = loss_of(&mlp);
            let fd = (l_plus - l_minus) / (2.0 * eps);
            // relative error, floored at 1e-3 of the largest component
            let rel = (fd - grad[idx]).abs() / grad[idx].abs().max(1e-3 * norm_inf);
            worst = worst.max(rel);
        }
        mlp.set_flat_params(&params);
        println!(
            "worst relative gradient error {worst:.3e} over {} parameters (||g||_inf = {norm_inf:.3e})",
            params.len()
        );
        assert!(worst < 1e-5, "worst relative gradient error {worst:e}");
    }

    /// Test 2: training lowers the leave-one-out loss strictly, and it never
    /// increases from one epoch to the next.
    #[test]
    fn test_neural_basis_improves_over_epochs() {
        let (points, values) = smooth_2d(12);
        let mut losses = Vec::new();
        for epochs in 0..=25 {
            let nk = NeuralBasisKriging::fit(points.clone(), values.clone(), small_config(epochs))
                .expect("test: fit");
            losses.push(nk.training_mse().expect("test: loss"));
        }
        println!(
            "LOO loss: epochs=0 {:.6e}, epochs=25 {:.6e}",
            losses[0], losses[25]
        );
        assert!(losses[0] > 0.0);
        assert!(
            losses[25] < losses[0],
            "loss after training {} must be below the initial loss {}",
            losses[25],
            losses[0]
        );
        for w in losses.windows(2) {
            assert!(w[1] <= w[0], "loss increased: {} -> {}", w[0], w[1]);
        }
    }

    /// Test 3: same seed, bit-identical model; `epochs = 0` leaves the MLP at
    /// its random initialisation.
    #[test]
    fn test_deterministic_and_zero_epochs_is_initialisation() {
        let (points, values) = smooth_2d(9);
        let a = NeuralBasisKriging::fit(points.clone(), values.clone(), small_config(10))
            .expect("test: fit a");
        let b = NeuralBasisKriging::fit(points.clone(), values.clone(), small_config(10))
            .expect("test: fit b");
        let bits = |m: &Mlp| -> Vec<u64> { m.flat_params().iter().map(|v| v.to_bits()).collect() };
        assert_eq!(bits(&a.mlp), bits(&b.mlp));
        let pa = a.predict(&[0.4, 0.9]).expect("test: predict a");
        let pb = b.predict(&[0.4, 0.9]).expect("test: predict b");
        assert_eq!(pa.0.to_bits(), pb.0.to_bits());
        assert_eq!(pa.1.to_bits(), pb.1.to_bits());
        assert_ne!(
            bits(&a.mlp),
            bits(&{
                let cfg = small_config(0);
                let mut rng = SimpleRng::new(cfg.seed);
                Mlp::new(
                    2,
                    &cfg.hidden_layers,
                    cfg.basis_dim,
                    cfg.activation,
                    &mut rng,
                )
            }),
            "training must move the parameters"
        );

        let zero = NeuralBasisKriging::fit(points, values, small_config(0)).expect("test: fit 0");
        let cfg = small_config(0);
        let mut rng = SimpleRng::new(cfg.seed);
        let init = Mlp::new(
            2,
            &cfg.hidden_layers,
            cfg.basis_dim,
            cfg.activation,
            &mut rng,
        );
        assert_eq!(bits(&zero.mlp), bits(&init));
    }

    /// Test 4: `training_mse()` is the mean squared residual of
    /// `OrdinaryKriging::leave_one_out()` of the final model.
    #[test]
    fn test_training_mse_is_the_leave_one_out_loss() {
        let (points, values) = smooth_2d(10);
        let nk = NeuralBasisKriging::fit(points.clone(), values.clone(), small_config(8))
            .expect("test: fit");
        let loo = nk.kriging.leave_one_out().expect("test: loo");
        let manual = loo
            .iter()
            .zip(values.iter())
            .map(|((pred, _), y)| (y - pred) * (y - pred))
            .sum::<f64>()
            / values.len() as f64;
        let reported = nk.training_mse().expect("test: mse");
        assert!(reported > 0.0);
        assert!((reported - manual).abs() <= 1e-14 * manual.max(1e-300));

        // the resubstitution error of the exact interpolator is not the loss
        let resub: f64 = points
            .iter()
            .zip(values.iter())
            .map(|(p, y)| {
                let (pred, _) = nk.predict(p).expect("test: predict");
                (pred - y) * (pred - y)
            })
            .sum::<f64>()
            / values.len() as f64;
        assert!(
            resub < 1e-12 * reported.max(1e-12) + 1e-18,
            "resubstitution {resub:e}"
        );
    }

    #[test]
    fn test_invalid_inputs_are_errors() {
        let pts = vec![vec![0.0], vec![1.0]];
        // one point cannot be trained on the LOO loss
        let one = NeuralBasisKriging::fit(vec![vec![0.0]], vec![1.0], DeepKrigingConfig::default());
        assert!(one.is_err());
        // ... but epochs = 0 is a plain random feature map
        let ok = NeuralBasisKriging::fit(
            vec![vec![0.0]],
            vec![1.0],
            DeepKrigingConfig {
                epochs: 0,
                ..DeepKrigingConfig::default()
            },
        );
        assert!(ok.is_ok());
        // ragged points, non-finite values, bad noise, wrong predict dimension
        assert!(NeuralBasisKriging::fit(
            vec![vec![0.0], vec![1.0, 2.0]],
            vec![0.0, 1.0],
            DeepKrigingConfig::default()
        )
        .is_err());
        assert!(NeuralBasisKriging::fit(
            pts.clone(),
            vec![0.0, f64::NAN],
            DeepKrigingConfig::default()
        )
        .is_err());
        assert!(NeuralBasisKriging::fit_heteroscedastic(
            pts.clone(),
            vec![0.0, 1.0],
            vec![0.1, -0.1],
            DeepKrigingConfig::default()
        )
        .is_err());
        let nk = NeuralBasisKriging::fit(
            pts,
            vec![0.0, 1.0],
            DeepKrigingConfig {
                epochs: 2,
                ..DeepKrigingConfig::default()
            },
        )
        .expect("test: fit");
        assert!(nk.predict(&[0.0, 0.0]).is_err());
    }

    #[test]
    fn test_heteroscedastic_fit() {
        let points: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
        let values = vec![0.0, 1.0, 0.5, 0.8, 0.2, 0.6];
        let noise = vec![0.1, 0.1, 0.5, 0.5, 0.1, 0.1];

        let config = DeepKrigingConfig {
            epochs: 10,
            ..DeepKrigingConfig::default()
        };

        let nk = NeuralBasisKriging::fit_heteroscedastic(points, values, noise, config);
        assert!(nk.is_ok(), "heteroscedastic fit should succeed");
    }

    #[test]
    fn test_transform_shape() {
        let points: Vec<Vec<f64>> = (0..5).map(|i| vec![i as f64, i as f64 * 0.5]).collect();
        let values = vec![0.0; 5];
        let config = DeepKrigingConfig {
            basis_dim: 4,
            epochs: 5,
            ..DeepKrigingConfig::default()
        };

        let nk =
            NeuralBasisKriging::fit(points.clone(), values, config).expect("test: fit transform");
        let transformed = nk.transform(&points);
        assert_eq!(transformed.len(), 5);
        assert_eq!(transformed[0].len(), 4);
    }

    #[test]
    fn test_empty_data_error() {
        let config = DeepKrigingConfig::default();
        let result = NeuralBasisKriging::fit(vec![], vec![], config);
        assert!(result.is_err());
    }

    #[test]
    fn test_num_parameters() {
        let points: Vec<Vec<f64>> = (0..4).map(|i| vec![i as f64]).collect();
        let values = vec![0.0; 4];
        let config = DeepKrigingConfig {
            hidden_layers: vec![8],
            basis_dim: 4,
            epochs: 1,
            ..DeepKrigingConfig::default()
        };

        let nk = NeuralBasisKriging::fit(points, values, config).expect("test: fit params");
        // Layer 1: 1*8 weights + 8 biases = 16
        // Layer 2: 8*4 weights + 4 biases = 36
        // Total = 52
        assert_eq!(nk.num_parameters(), 52);
    }

    #[test]
    fn test_predict_batch() {
        let points: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
        let values: Vec<f64> = points.iter().map(|p| p[0] * p[0]).collect();
        let config = DeepKrigingConfig {
            epochs: 5,
            ..DeepKrigingConfig::default()
        };

        let nk = NeuralBasisKriging::fit(points, values, config).expect("test: fit batch");
        let query = vec![vec![0.5], vec![1.5], vec![2.5]];
        let results = nk.predict_batch(&query).expect("test: batch predict");
        assert_eq!(results.len(), 3);
        for (pred, var) in &results {
            assert!(pred.is_finite());
            assert!(*var >= 0.0);
        }
    }
}
