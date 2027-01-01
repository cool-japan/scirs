//! Policy-based reinforcement learning algorithms

use crate::continual::stack::{self, Tensors};
use crate::error::{NeuralError, Result};
use crate::layers::{Dense, Layer};
use scirs2_core::ndarray::prelude::*;
use scirs2_core::random::{rng, Distribution, Normal, Uniform};

/// Base trait for policies
pub trait Policy: Send + Sync {
    /// Sample an action from the policy given an observation
    fn sample_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>>;

    /// Log probability of `action` under the policy at `state`
    fn log_prob(&self, state: &ArrayView1<f32>, action: &ArrayView1<f32>) -> Result<f32>;

    /// All parameters as matrices; a vector is a row
    fn parameters(&self) -> Vec<Array2<f32>>;

    /// Replace policy weights
    fn set_parameters(&mut self, params: &[Array2<f32>]) -> Result<()>;
}

/// A policy with its learning rate, and the loss of REINFORCE (Williams, 1992)
pub struct PolicyGradient {
    pub policy: PolicyNetwork,
    learning_rate: f32,
}

impl PolicyGradient {
    /// Create a new policy gradient wrapper
    pub fn new(policy: PolicyNetwork, learning_rate: f32) -> Self {
        Self {
            policy,
            learning_rate,
        }
    }

    /// Compute the policy-gradient loss (REINFORCE)
    pub fn compute_loss(&self, log_probs: &[f32], returns: &[f32]) -> f32 {
        log_probs
            .iter()
            .zip(returns.iter())
            .map(|(lp, g)| -lp * g)
            .sum::<f32>()
            / log_probs.len().max(1) as f32
    }

    /// Learning rate accessor
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }
}

/// Neural-network policy (actor network)
///
/// The hidden layers are ReLU layers. For discrete actions the output is a softmax
/// distribution, and an action is a vector whose largest entry is at the chosen index. For
/// continuous actions the output is the mean of independent normal distributions, whose standard
/// deviations do not depend on the state.
pub struct PolicyNetwork {
    layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
    action_dim: usize,
    continuous: bool,
    /// Learnable log-standard deviation for continuous actions
    pub log_std: Option<Array1<f32>>,
}

impl PolicyNetwork {
    /// Create a new policy network
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
    ) -> Result<Self> {
        let mut layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();
        let mut input_size = state_dim;
        for hidden_size in &hidden_sizes {
            layers.push(Box::new(Dense::new(
                input_size,
                *hidden_size,
                Some("relu"),
                &mut rng(),
            )?));
            input_size = *hidden_size;
        }
        let output_activation = if continuous {
            None // Tanh applied externally for bounded actions
        } else {
            Some("softmax")
        };
        layers.push(Box::new(Dense::new(
            input_size,
            action_dim,
            output_activation,
            &mut rng(),
        )?));
        let log_std = if continuous {
            Some(Array1::zeros(action_dim))
        } else {
            None
        };
        Ok(Self {
            layers,
            action_dim,
            continuous,
            log_std,
        })
    }

    /// Forward pass: returns action probabilities (discrete) or mean (continuous)
    pub fn forward(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let mut x: ArrayD<f32> = state.to_owned().insert_axis(Axis(0)).into_dyn();
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        // Convert back to 1-D
        let out = x.into_dimensionality::<Ix2>().map_err(|e| {
            NeuralError::InvalidArgument(format!("policy forward reshape error: {e}"))
        })?;
        Ok(out.row(0).to_owned())
    }

    /// Sample an action from the policy.
    ///
    /// For continuous action spaces, samples from N(mean, exp(log_std)) per dimension. For
    /// discrete action spaces, returns a one-hot vector at an index drawn with the
    /// probabilities of the policy.
    pub fn sample_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let output = self.forward(state)?;
        if self.continuous {
            // Sample from N(mean, std) where std = exp(log_std)
            let mut r = rng();
            let mut action = Array1::zeros(self.action_dim);
            for i in 0..self.action_dim.min(output.len()) {
                let std = self
                    .log_std
                    .as_ref()
                    .and_then(|ls| ls.get(i).copied())
                    .unwrap_or(0.0_f32)
                    .exp()
                    .max(1e-6_f32);
                let mean = output.get(i).copied().unwrap_or(0.0_f32);
                let dist = Normal::new(mean, std).map_err(|e| {
                    NeuralError::InvalidArgument(format!(
                        "Normal distribution construction failed: {e}"
                    ))
                })?;
                action[i] = dist.sample(&mut r);
            }
            Ok(action)
        } else {
            let u = Uniform::new(0.0f32, 1.0)
                .map_err(|e| NeuralError::InvalidArgument(format!("Uniform distribution: {e}")))?
                .sample(&mut rng());
            let mut sum = 0.0;
            let chosen = output.iter().position(|p| {
                sum += p;
                u < sum
            });
            // Rounding can leave the sum below u.
            Ok(one_hot(
                chosen.unwrap_or(largest(&output.view())),
                self.action_dim,
            ))
        }
    }

    /// The most probable action: the mean, or a one-hot vector at the largest probability
    pub fn best_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let output = self.forward(state)?;
        if self.continuous {
            Ok(output)
        } else {
            Ok(one_hot(largest(&output.view()), self.action_dim))
        }
    }

    /// Log probability of an action
    pub fn log_prob(&self, state: &ArrayView1<f32>, action: &ArrayView1<f32>) -> Result<f32> {
        let states = state.insert_axis(Axis(0));
        let actions = action.insert_axis(Axis(0));
        Ok(self.log_probs(&states, &actions)?[0])
    }

    /// Log-probabilities of a batch of actions
    pub(crate) fn log_probs(
        &self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
    ) -> Result<Vec<f32>> {
        let output = self.outputs(states)?;
        self.check_actions(states, actions)?;
        Ok(output
            .outer_iter()
            .zip(actions.outer_iter())
            .map(|(output, action)| match &self.log_std {
                Some(log_std) => -output
                    .iter()
                    .zip(action)
                    .zip(log_std)
                    .map(|((mean, a), ls)| {
                        0.5 * ((a - mean) / ls.exp()).powi(2)
                            + ls
                            + 0.5 * std::f32::consts::TAU.ln()
                    })
                    .sum::<f32>(),
                None => output[largest(&action)].max(SMALLEST).ln(),
            })
            .collect())
    }

    fn check_actions(&self, states: &ArrayView2<f32>, actions: &ArrayView2<f32>) -> Result<()> {
        if actions.dim() != (states.nrows(), self.action_dim) {
            return Err(NeuralError::ShapeMismatch(format!(
                "Actions of shape {:?} for {} states and {} dimensions",
                actions.dim(),
                states.nrows(),
                self.action_dim
            )));
        }
        Ok(())
    }

    /// Probabilities or means `[batch, action_dim]`
    pub(crate) fn outputs(&self, states: &ArrayView2<f32>) -> Result<Array2<f32>> {
        matrix(stack::forward(&self.layers, states.to_owned().into_dyn())?.output)
    }

    /// Mean entropy of the policy at the states
    pub(crate) fn mean_entropy(&self, output: &Array2<f32>) -> f32 {
        match &self.log_std {
            Some(log_std) => {
                log_std.sum() + 0.5 * log_std.len() as f32 * (std::f32::consts::TAU.ln() + 1.0)
            }
            None => {
                -output.iter().map(|p| p * p.max(SMALLEST).ln()).sum::<f32>()
                    / output.nrows().max(1) as f32
            }
        }
    }

    /// Gradient of `Σ_i w_i log π(a_i|s_i) + c H`, where `H` is the mean entropy
    ///
    /// The order is that of `parameter_tensors`.
    pub(crate) fn score_gradient(
        &self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
        weights: &[f32],
        entropy_coef: f32,
    ) -> Result<Tensors> {
        self.check_actions(states, actions)?;
        let trace = stack::forward(&self.layers, states.to_owned().into_dyn())?;
        let output = matrix(trace.output.clone())?;
        let n = states.nrows() as f32;
        let mut grad = Array2::zeros(output.raw_dim());
        let mut log_std_grad = None;
        if let Some(log_std) = &self.log_std {
            let mut of_log_std = Array1::from_elem(log_std.len(), entropy_coef);
            for ((i, j), mean) in output.indexed_iter() {
                let std = log_std[j].exp();
                let z = (actions[[i, j]] - mean) / std;
                grad[[i, j]] = weights[i] * z / std;
                of_log_std[j] += weights[i] * (z * z - 1.0);
            }
            log_std_grad = Some(of_log_std.into_dyn());
        } else {
            if entropy_coef != 0.0 {
                grad = output.mapv(|p| -entropy_coef / n * (p.max(SMALLEST).ln() + 1.0));
            }
            for (i, action) in actions.outer_iter().enumerate() {
                let chosen = largest(&action);
                grad[[i, chosen]] += weights[i] / output[[i, chosen]].max(SMALLEST);
            }
        }
        let (mut gradients, _) = stack::backward(&self.layers, &trace, grad.into_dyn())?;
        gradients.extend(log_std_grad);
        Ok(gradients)
    }

    /// Gradient of `Σ_ij g_ij output_ij(s_i)`
    pub(crate) fn output_gradient(
        &self,
        states: &ArrayView2<f32>,
        g: Array2<f32>,
    ) -> Result<Tensors> {
        let trace = stack::forward(&self.layers, states.to_owned().into_dyn())?;
        let (mut gradients, _) = stack::backward(&self.layers, &trace, g.into_dyn())?;
        if let Some(log_std) = &self.log_std {
            gradients.push(ArrayD::zeros(IxDyn(&[log_std.len()])));
        }
        Ok(gradients)
    }

    /// Product of the Fisher information of the policy, averaged over the states, with a vector
    ///
    /// The Fisher information is `E[Jᵀ M J]` with the derivatives `J` of the outputs and the
    /// Fisher information `M` of the distribution in terms of the outputs (appendix C of
    /// Schulman et al., 2015). `J v` is a derivative in the direction `v`.
    pub(crate) fn fisher_product(
        &self,
        states: &ArrayView2<f32>,
        v: &[ArrayD<f32>],
    ) -> Result<Tensors> {
        let params = stack::parameters(&self.layers);
        let mut x = states.to_owned();
        let mut dx = Array2::<f32>::zeros(x.raw_dim());
        for (k, (p, dp)) in params.chunks(2).zip(v.chunks(2)).enumerate() {
            let (w, dw) = (matrix(p[0].clone())?, matrix(dp[0].clone())?);
            let dz = matrix((dx.dot(&w) + x.dot(&dw) + &dp[1]).into_dyn())?;
            let z = matrix((x.dot(&w) + &p[1]).into_dyn())?;
            if k + 1 < self.layers.len() {
                dx = dz;
                dx.zip_mut_with(&z, |d, z| {
                    if *z <= 0.0 {
                        *d = 0.0;
                    }
                });
                x = z.mapv(|z| z.max(0.0));
            } else {
                x = self.outputs(states)?;
                dx = dz;
            }
        }
        let n = states.nrows().max(1) as f32;
        let mut log_std_part = None;
        // `M J v` for the outputs; for probabilities p, M = diag(1/p) and dp = p (dz - p·dz)
        let weighted = if let Some(log_std) = &self.log_std {
            let scale = log_std.mapv(|ls| (-2.0 * ls).exp() / n);
            if let Some(d) = v.last() {
                log_std_part = Some(d * 2.0);
            }
            dx * &scale
        } else {
            let mut weighted = dx;
            for (mut dz, p) in weighted.outer_iter_mut().zip(x.outer_iter()) {
                let mean = dz.dot(&p);
                dz.mapv_inplace(|dz| (dz - mean) / n);
            }
            weighted
        };
        let mut product = self.output_gradient(states, weighted)?;
        if let (Some(last), Some(part)) = (product.last_mut(), log_std_part) {
            *last = part;
        }
        Ok(product)
    }

    /// Mean Kullback-Leibler divergence from an earlier policy, given by its outputs and
    /// `log_std`, to this one
    pub(crate) fn divergence_from(
        &self,
        old: &Array2<f32>,
        old_log_std: Option<&Array1<f32>>,
        states: &ArrayView2<f32>,
    ) -> Result<f32> {
        let new = self.outputs(states)?;
        let mut sum = 0.0f64;
        for ((i, j), &new) in new.indexed_iter() {
            let old = old[[i, j]];
            let term = match (&self.log_std, old_log_std) {
                (Some(new_ls), Some(old_ls)) => {
                    let (new_ls, old_ls) = (new_ls[j], old_ls[j]);
                    let ratio = (2.0 * (old_ls - new_ls)).exp();
                    let shift = (old - new) / new_ls.exp();
                    new_ls - old_ls + 0.5 * (ratio + shift * shift - 1.0)
                }
                _ => old * (old.max(SMALLEST).ln() - new.max(SMALLEST).ln()),
            };
            sum += f64::from(term);
        }
        Ok((sum / states.nrows().max(1) as f64) as f32)
    }

    /// The parameters of the layers, followed by `log_std`
    pub(crate) fn parameter_tensors(&self) -> Tensors {
        let mut params = stack::parameters(&self.layers);
        params.extend(self.log_std.iter().map(|ls| ls.clone().into_dyn()));
        params
    }

    pub(crate) fn set_parameter_tensors(&mut self, params: &[ArrayD<f32>]) -> Result<()> {
        let own = match (&mut self.log_std, params.split_last()) {
            (Some(log_std), Some((last, own))) => {
                if last.shape() != log_std.shape() {
                    return Err(NeuralError::ShapeMismatch(format!(
                        "log_std of shape {:?} for {} dimensions",
                        last.shape(),
                        log_std.len()
                    )));
                }
                *log_std = last.iter().copied().collect();
                own
            }
            _ => params,
        };
        stack::set_parameters(&mut self.layers, own)
    }

    /// A network of the same shape with a copy of the parameters
    pub(crate) fn duplicate(&self) -> Result<Self> {
        Ok(Self {
            layers: stack::copy_layers(&self.layers)?,
            action_dim: self.action_dim,
            continuous: self.continuous,
            log_std: self.log_std.clone(),
        })
    }

    /// Whether the policy operates in continuous action space
    pub fn is_continuous(&self) -> bool {
        self.continuous
    }

    /// Action dimensionality
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Extract all trainable parameters as flat `(data, shape)` pairs.
    ///
    /// Returns one pair per parameter tensor across all layers, followed by
    /// the flattened `log_std` (if present) as a 1-D tensor.
    pub fn collect_params(&self) -> Vec<(Vec<f32>, Vec<usize>)> {
        let mut out = Vec::new();
        for layer in &self.layers {
            for arr in layer.params() {
                let shape = arr.shape().to_vec();
                let data = arr.iter().copied().collect::<Vec<f32>>();
                out.push((data, shape));
            }
        }
        // Append log_std as a 1-D tensor so it round-trips through save/load.
        if let Some(ls) = &self.log_std {
            out.push((ls.to_vec(), vec![ls.len()]));
        }
        out
    }

    /// Restore parameters from the output of [`collect_params`].
    ///
    /// The slice must have the same length as produced by `collect_params`.
    /// Returns an error if any shape is mismatched.
    pub fn restore_params(&mut self, params: &[(Vec<f32>, Vec<usize>)]) -> Result<()> {
        // Count how many parameter tensors the layers own
        let layer_param_count: usize = self.layers.iter().map(|l| l.params().len()).sum();
        let has_log_std = self.log_std.is_some();
        let expected = layer_param_count + if has_log_std { 1 } else { 0 };
        if params.len() != expected {
            return Err(NeuralError::InvalidArchitecture(format!(
                "PolicyNetwork restore_params: expected {expected} tensors, got {}",
                params.len()
            )));
        }

        let mut idx = 0usize;
        for layer in &mut self.layers {
            let n = layer.params().len();
            let slice = &params[idx..idx + n];
            let arrays: Vec<scirs2_core::ndarray::ArrayD<f32>> = slice
                .iter()
                .map(|(data, shape)| {
                    let dim = scirs2_core::ndarray::IxDyn(shape);
                    scirs2_core::ndarray::ArrayD::from_shape_vec(dim, data.clone()).map_err(|e| {
                        NeuralError::InvalidArchitecture(format!(
                            "PolicyNetwork: cannot rebuild param array: {e}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            layer.set_params(&arrays)?;
            idx += n;
        }

        if has_log_std {
            let (data, shape) = &params[idx];
            if shape.len() != 1 || shape[0] != data.len() {
                return Err(NeuralError::InvalidArchitecture(
                    "PolicyNetwork: log_std shape mismatch".to_string(),
                ));
            }
            self.log_std = Some(Array1::from_vec(data.clone()));
        }
        Ok(())
    }
}

/// Smallest probability in a logarithm
const SMALLEST: f32 = 1e-30;

fn matrix(array: ArrayD<f32>) -> Result<Array2<f32>> {
    array
        .into_dimensionality::<Ix2>()
        .map_err(|e| NeuralError::InvalidArgument(format!("not a matrix: {e}")))
}

/// Index of the first largest entry
pub(crate) fn largest(values: &ArrayView1<f32>) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

fn one_hot(index: usize, len: usize) -> Array1<f32> {
    Array1::from_shape_fn(len, |i| if i == index { 1.0 } else { 0.0 })
}

impl Policy for PolicyNetwork {
    fn sample_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        PolicyNetwork::sample_action(self, state)
    }

    fn log_prob(&self, state: &ArrayView1<f32>, action: &ArrayView1<f32>) -> Result<f32> {
        PolicyNetwork::log_prob(self, state, action)
    }

    fn parameters(&self) -> Vec<Array2<f32>> {
        self.parameter_tensors()
            .into_iter()
            .map(crate::continual::as_matrix)
            .collect()
    }

    fn set_parameters(&mut self, params: &[Array2<f32>]) -> Result<()> {
        let old = self.parameter_tensors();
        if !old
            .iter()
            .map(|p| p.len())
            .eq(params.iter().map(|p| p.len()))
        {
            return Err(NeuralError::ShapeMismatch(
                "The parameters belong to another network".to_string(),
            ));
        }
        let new = old
            .iter()
            .zip(params)
            .map(|(old, new)| ArrayD::from_shape_vec(old.raw_dim(), new.iter().copied().collect()))
            .collect::<std::result::Result<Tensors, _>>()
            .map_err(|e| NeuralError::ShapeMismatch(e.to_string()))?;
        self.set_parameter_tensors(&new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discrete_policy_network() {
        let policy = PolicyNetwork::new(4, 2, vec![8], false).expect("create ok");
        let state = Array1::from_vec(vec![0.1, -0.2, 0.5, 0.3]);
        let action = policy.sample_action(&state.view()).expect("sample ok");
        assert_eq!(action.len(), 2);
        // One-hot: exactly one entry should be 1.0
        assert_eq!(action.iter().filter(|&&x| x > 0.5).count(), 1);
    }

    #[test]
    fn test_continuous_policy_network() {
        let policy = PolicyNetwork::new(4, 3, vec![8], true).expect("create ok");
        let state = Array1::from_vec(vec![0.1, -0.2, 0.5, 0.3]);
        let action = policy.sample_action(&state.view()).expect("sample ok");
        assert_eq!(action.len(), 3);
    }

    #[test]
    fn test_policy_log_prob_discrete() {
        let policy = PolicyNetwork::new(4, 2, vec![8], false).expect("create ok");
        let state = Array1::from_vec(vec![0.1, -0.2, 0.5, 0.3]);
        let action = Array1::from_vec(vec![1.0, 0.0]);
        let lp = policy
            .log_prob(&state.view(), &action.view())
            .expect("log_prob ok");
        assert!(lp <= 0.0, "log-prob of a valid action must be ≤ 0");
    }

    #[test]
    fn test_policy_log_prob_continuous() {
        let policy = PolicyNetwork::new(4, 3, vec![8], true).expect("create ok");
        let state = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0]);
        let action = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let lp = policy
            .log_prob(&state.view(), &action.view())
            .expect("log_prob ok");
        assert!(lp.is_finite());
    }

    #[test]
    fn test_policy_gradient_loss() {
        let policy = PolicyNetwork::new(2, 2, vec![4], false).expect("create ok");
        let pg = PolicyGradient::new(policy, 1e-3);
        let log_probs = vec![-0.5, -0.3, -0.7];
        let returns = vec![1.0, 2.0, 0.5];
        let loss = pg.compute_loss(&log_probs, &returns);
        assert!(loss.is_finite());
        assert!(loss >= 0.0, "REINFORCE loss should be positive");
    }

    /// Verify that consecutive samples from a continuous policy are stochastic
    /// (i.e. not identical), confirming the stub that returned just the mean
    /// has been replaced with proper N(mean, std) sampling.
    #[test]
    fn test_continuous_policy_stochastic_sampling() {
        let policy = PolicyNetwork::new(4, 3, vec![8], true).expect("create ok");
        let state = Array1::from_vec(vec![0.1, -0.2, 0.5, 0.3]);

        // Draw multiple samples and confirm they are not all identical.
        let mut all_same = true;
        let first = policy.sample_action(&state.view()).expect("sample 1");
        for _ in 0..10 {
            let next = policy.sample_action(&state.view()).expect("sample n");
            if next
                .iter()
                .zip(first.iter())
                .any(|(a, b)| (a - b).abs() > 1e-9)
            {
                all_same = false;
                break;
            }
        }
        assert!(!all_same, "continuous policy should sample stochastically");
    }

    /// Verify that the parameter round-trip for PolicyNetwork is lossless.
    #[test]
    fn test_policy_network_collect_restore_params() {
        let mut policy = PolicyNetwork::new(4, 3, vec![8], true).expect("create ok");
        let before = policy.collect_params();

        // Restore into itself (idempotent)
        policy.restore_params(&before).expect("restore ok");
        let after = policy.collect_params();

        assert_eq!(before.len(), after.len(), "param count must match");
        for (orig, loaded) in before.iter().zip(after.iter()) {
            assert_eq!(orig.1, loaded.1, "shape mismatch");
            for (&a, &b) in orig.0.iter().zip(loaded.0.iter()) {
                assert!((a - b).abs() < 1e-10, "param changed on round-trip");
            }
        }
    }

    fn batch(continuous: bool) -> (Array2<f32>, Array2<f32>) {
        let states = Array2::from_shape_fn((6, 3), |(i, j)| ((5 * i + 3 * j) as f32).sin());
        let actions = Array2::from_shape_fn((6, 2), |(i, j)| {
            if continuous {
                ((i + 4 * j) as f32).cos()
            } else {
                f32::from(u8::from(i % 2 == j))
            }
        });
        (states, actions)
    }

    /// Set the biases so that no unit of the hidden layer is near the kink of ReLU
    fn smooth(policy: &mut PolicyNetwork) -> Tensors {
        let mut params = policy.parameter_tensors();
        for (i, bias) in params[1].iter_mut().enumerate() {
            *bias = if i % 3 == 0 { -3.0 } else { 3.0 };
        }
        policy.set_parameter_tensors(&params).expect("set");
        params
    }

    /// Derivative of a function of the parameters in a direction
    fn slope(
        policy: &mut PolicyNetwork,
        direction: &[ArrayD<f32>],
        f: impl Fn(&PolicyNetwork) -> f32,
    ) -> f64 {
        let params = policy.parameter_tensors();
        let h = 1e-2 / stack::dot(direction, direction).sqrt() as f32;
        let mut at = |h: f32| {
            let mut moved = params.clone();
            stack::add_scaled(&mut moved, h, direction);
            policy.set_parameter_tensors(&moved).expect("set");
            f64::from(f(policy))
        };
        let result = (at(h) - at(-h)) / (2.0 * f64::from(h));
        policy.set_parameter_tensors(&params).expect("set");
        result
    }

    #[test]
    fn score_gradients_are_derivatives() {
        for continuous in [false, true] {
            let mut policy = PolicyNetwork::new(3, 2, vec![7], continuous).expect("policy");
            if continuous {
                policy.log_std = Some(array![0.3, -0.4]);
            }
            smooth(&mut policy);
            let (states, actions) = batch(continuous);
            let weights = [0.5f32, -1.0, 0.3, 0.8, -0.2, 0.1];
            let gradient = policy
                .score_gradient(&states.view(), &actions.view(), &weights, 0.4)
                .expect("gradient");
            let value = |policy: &PolicyNetwork| {
                let lp = policy
                    .log_probs(&states.view(), &actions.view())
                    .expect("log-probs");
                let output = policy.outputs(&states.view()).expect("outputs");
                lp.iter().zip(&weights).map(|(l, w)| l * w).sum::<f32>()
                    + 0.4 * policy.mean_entropy(&output)
            };
            for k in 0..gradient.len() {
                let mut direction: Tensors = gradient
                    .iter()
                    .map(|g| ArrayD::zeros(g.raw_dim()))
                    .collect();
                direction[k] = gradient[k].clone();
                let square = stack::dot(&direction, &direction);
                if square > 1e-6 {
                    let numeric = slope(&mut policy, &direction, value);
                    assert!(
                        (numeric - square).abs() < 0.02 * square + 1e-3,
                        "{numeric} {square}"
                    );
                }
            }
        }
    }

    /// The Fisher information is the second derivative of the divergence
    #[test]
    fn fisher_products_are_second_derivatives() {
        for continuous in [false, true] {
            let mut policy = PolicyNetwork::new(3, 2, vec![7], continuous).expect("policy");
            if continuous {
                policy.log_std = Some(array![0.3, -0.4]);
            }
            let (states, _) = batch(continuous);
            let params = smooth(&mut policy);
            let v: Tensors = params
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    ArrayD::from_shape_fn(p.raw_dim(), |i| {
                        ((k + i.slice().iter().fold(1, |a, b| 3 * a + b)) as f32).sin()
                    })
                })
                .collect();
            let product = policy.fisher_product(&states.view(), &v).expect("product");
            let square = stack::dot(&product, &v);
            let old = policy.outputs(&states.view()).expect("outputs");
            let old_log_std = policy.log_std.clone();
            let mut divergence = |h: f32| {
                let mut moved = params.clone();
                stack::add_scaled(&mut moved, h, &v);
                policy.set_parameter_tensors(&moved).expect("set");
                f64::from(
                    policy
                        .divergence_from(&old, old_log_std.as_ref(), &states.view())
                        .expect("divergence"),
                )
            };
            let h = 0.01f32;
            let numeric = (divergence(h) + divergence(-h)) / f64::from(h * h);
            assert!(
                (numeric - square).abs() < 0.03 * square,
                "{numeric} {square}"
            );
        }
    }

    #[test]
    fn discrete_actions_have_the_probabilities_of_the_policy() {
        let policy = PolicyNetwork::new(2, 3, vec![], false).expect("policy");
        let state = array![0.4f32, -0.9];
        let p = policy.forward(&state.view()).expect("probabilities");
        let mut counts = Array1::<f32>::zeros(3);
        for _ in 0..4000 {
            counts += &policy.sample_action(&state.view()).expect("action");
        }
        for (count, p) in counts.iter().zip(&p) {
            // Five standard deviations
            assert!((count / 4000.0 - p).abs() < 5.0 * (p * (1.0 - p) / 4000.0).sqrt());
        }
        let best = policy.best_action(&state.view()).expect("action");
        assert_eq!(largest(&best.view()), largest(&p.view()));
    }

    #[test]
    fn parameters_are_set_through_the_trait() {
        let source = PolicyNetwork::new(3, 2, vec![4], true).expect("policy");
        let mut target = PolicyNetwork::new(3, 2, vec![4], true).expect("policy");
        let params = Policy::parameters(&source);
        assert_eq!(params.len(), 5);
        Policy::set_parameters(&mut target, &params).expect("set");
        assert_eq!(source.collect_params(), target.collect_params());
        assert!(Policy::set_parameters(&mut target, &params[1..]).is_err());
    }
}
