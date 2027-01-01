//! Value-based reinforcement learning algorithms

use crate::continual::stack::{self, Stepper, Tensors};
use crate::error::{NeuralError, Result};
use crate::layers::{Dense, Layer};
use crate::reinforcement::policy::largest;
use crate::reinforcement::trpo::check_lengths;
use crate::reinforcement::{ExperienceBatch, LossInfo};
use scirs2_core::ndarray::prelude::*;
use scirs2_core::random::rng;

/// Value function network (V(s))
pub struct ValueNetwork {
    layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
    output_dim: usize,
}

impl ValueNetwork {
    /// Create a new value network
    pub fn new(input_dim: usize, output_dim: usize, hidden_sizes: Vec<usize>) -> Result<Self> {
        let mut layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();
        let mut current_dim = input_dim;
        for hidden_size in &hidden_sizes {
            layers.push(Box::new(Dense::new(
                current_dim,
                *hidden_size,
                Some("relu"),
                &mut rng(),
            )?));
            current_dim = *hidden_size;
        }
        layers.push(Box::new(Dense::new(
            current_dim,
            output_dim,
            None,
            &mut rng(),
        )?));
        Ok(Self { layers, output_dim })
    }

    /// Forward pass for a batch of states
    pub fn forward(&self, input: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let mut x: ArrayD<f32> = input.to_owned().into_dyn();
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        x.into_dimensionality::<Ix2>()
            .map_err(|e| NeuralError::InvalidArgument(format!("value forward reshape: {e}")))
    }

    /// Predict V(s) for a single state
    pub fn predict(&self, state: &ArrayView1<f32>) -> Result<f32> {
        let input = state.to_owned().insert_axis(Axis(0));
        let output = self.forward(&input.view())?;
        Ok(output[[0, 0]])
    }

    /// Predict V(s) for a batch of states → shape `[batch]`
    pub fn predict_batch(&self, states: &ArrayView2<f32>) -> Result<Array1<f32>> {
        let output = self.forward(states)?;
        Ok(output.column(0).to_owned())
    }

    /// Mean of `(V(x) - target)²` and its gradient for the parameters
    pub(crate) fn squared_error(
        &self,
        inputs: &ArrayView2<f32>,
        targets: &[f32],
    ) -> Result<(f32, Tensors)> {
        if inputs.nrows() != targets.len() || targets.is_empty() {
            return Err(NeuralError::ShapeMismatch(format!(
                "{} inputs with {} targets",
                inputs.nrows(),
                targets.len()
            )));
        }
        let trace = stack::forward(&self.layers, inputs.to_owned().into_dyn())?;
        let n = targets.len() as f32;
        let mut grad = ArrayD::zeros(trace.output.raw_dim());
        let mut loss = 0.0;
        for (i, target) in targets.iter().enumerate() {
            let error = trace.output[[i, 0]] - target;
            loss += error * error / n;
            grad[[i, 0]] = 2.0 * error / n;
        }
        let (gradients, _) = stack::backward(&self.layers, &trace, grad)?;
        Ok((loss, gradients))
    }

    /// One step to smaller squared errors; the result is the mean error before it
    pub(crate) fn fit_step(
        &mut self,
        inputs: &ArrayView2<f32>,
        targets: &[f32],
        stepper: &mut Stepper,
    ) -> Result<f32> {
        let (loss, gradients) = self.squared_error(inputs, targets)?;
        let mut params = stack::parameters(&self.layers);
        stepper.step(&mut params, &gradients);
        stack::set_parameters(&mut self.layers, &params)?;
        Ok(loss)
    }

    /// Adam for the parameters of this network
    pub(crate) fn stepper(&self, rate: f32) -> Stepper {
        Stepper::adam(rate, &stack::parameters(&self.layers))
    }

    /// Values of the inputs and their gradients with respect to the inputs
    pub(crate) fn input_gradient(
        &self,
        inputs: &ArrayView2<f32>,
    ) -> Result<(Vec<f32>, Array2<f32>)> {
        let trace = stack::forward(&self.layers, inputs.to_owned().into_dyn())?;
        let mut ones = ArrayD::zeros(trace.output.raw_dim());
        for i in 0..inputs.nrows() {
            ones[[i, 0]] = 1.0;
        }
        let (_, grad) = stack::backward(&self.layers, &trace, ones)?;
        let grad = grad
            .into_dimensionality::<Ix2>()
            .map_err(|e| NeuralError::InvalidArgument(format!("value gradient: {e}")))?;
        let values = (0..inputs.nrows()).map(|i| trace.output[[i, 0]]).collect();
        Ok((values, grad))
    }

    /// The same start in every run of a test
    #[cfg(test)]
    pub(crate) fn fix(&mut self, scale: f32) {
        let fixed = stack::fixed_like(&stack::parameters(&self.layers), scale);
        stack::set_parameters(&mut self.layers, &fixed).expect("same shapes");
    }

    pub(crate) fn duplicate(&self) -> Result<Self> {
        Ok(Self {
            layers: stack::copy_layers(&self.layers)?,
            output_dim: self.output_dim,
        })
    }

    /// Move the parameters towards those of another network: `θ ← (1 - τ) θ + τ θ'`
    pub(crate) fn follow(&mut self, other: &Self, tau: f32) -> Result<()> {
        let params = stack::mix(
            &stack::parameters(&self.layers),
            &stack::parameters(&other.layers),
            tau,
        );
        stack::set_parameters(&mut self.layers, &params)
    }

    /// Output dimensionality
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Extract all trainable parameters as flat `(data, shape)` pairs.
    pub fn collect_params(&self) -> Vec<(Vec<f32>, Vec<usize>)> {
        let mut out = Vec::new();
        for layer in &self.layers {
            for arr in layer.params() {
                let shape = arr.shape().to_vec();
                let data = arr.iter().copied().collect::<Vec<f32>>();
                out.push((data, shape));
            }
        }
        out
    }

    /// Restore parameters from the output of [`collect_params`].
    pub fn restore_params(&mut self, params: &[(Vec<f32>, Vec<usize>)]) -> Result<()> {
        let layer_param_count: usize = self.layers.iter().map(|l| l.params().len()).sum();
        if params.len() != layer_param_count {
            return Err(NeuralError::InvalidArchitecture(format!(
                "ValueNetwork restore_params: expected {layer_param_count} tensors, got {}",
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
                            "ValueNetwork: cannot rebuild param array: {e}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            layer.set_params(&arrays)?;
            idx += n;
        }
        Ok(())
    }
}

// ── Q-Network ─────────────────────────────────────────────────────────────────

/// Action-value network Q(s, a)
pub struct QNetwork {
    layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
    state_dim: usize,
    action_dim: usize,
    dueling: bool,
    /// Advantage head layers (only in dueling mode)
    advantage_layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
    /// Value head layers (only in dueling mode)
    value_layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
}

impl QNetwork {
    /// Create a new Q-network, optionally with dueling architecture
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        dueling: bool,
    ) -> Result<Self> {
        let mut layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();
        let mut current_dim = state_dim;

        // All hidden layers except the last go into the shared trunk
        let trunk_depth = if dueling && hidden_sizes.len() > 1 {
            hidden_sizes.len() - 1
        } else {
            hidden_sizes.len()
        };

        for &h in &hidden_sizes[..trunk_depth] {
            layers.push(Box::new(Dense::new(
                current_dim,
                h,
                Some("relu"),
                &mut rng(),
            )?));
            current_dim = h;
        }

        let mut advantage_layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();
        let mut value_layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();

        if dueling {
            let last_hidden = hidden_sizes.last().copied().unwrap_or(64);
            advantage_layers.push(Box::new(Dense::new(
                current_dim,
                last_hidden,
                Some("relu"),
                &mut rng(),
            )?));
            advantage_layers.push(Box::new(Dense::new(
                last_hidden,
                action_dim,
                None,
                &mut rng(),
            )?));

            value_layers.push(Box::new(Dense::new(
                current_dim,
                last_hidden,
                Some("relu"),
                &mut rng(),
            )?));
            value_layers.push(Box::new(Dense::new(last_hidden, 1, None, &mut rng())?));
        } else {
            layers.push(Box::new(Dense::new(
                current_dim,
                action_dim,
                None,
                &mut rng(),
            )?));
        }

        Ok(Self {
            layers,
            state_dim,
            action_dim,
            dueling,
            advantage_layers,
            value_layers,
        })
    }

    /// Compute Q-values for a batch of states → shape `[batch, action_dim]`
    pub fn forward(&self, states: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let mut x: ArrayD<f32> = states.to_owned().into_dyn();
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        if self.dueling {
            // Advantage stream
            let mut a = x.clone();
            for layer in &self.advantage_layers {
                a = layer.forward(&a)?;
            }
            // Value stream
            let mut v = x;
            for layer in &self.value_layers {
                v = layer.forward(&v)?;
            }
            // Q = V + (A - mean(A))
            let a2 = a.into_dimensionality::<Ix2>().map_err(|e| {
                NeuralError::InvalidArgument(format!("dueling advantage reshape: {e}"))
            })?;
            let v2 = v
                .into_dimensionality::<Ix2>()
                .map_err(|e| NeuralError::InvalidArgument(format!("dueling value reshape: {e}")))?;
            let a_mean = a2.mean_axis(Axis(1)).expect("non-empty");
            let q = Array2::from_shape_fn((a2.nrows(), a2.ncols()), |(i, j)| {
                v2[[i, 0]] + a2[[i, j]] - a_mean[i]
            });
            Ok(q)
        } else {
            x.into_dimensionality::<Ix2>()
                .map_err(|e| NeuralError::InvalidArgument(format!("qnetwork forward reshape: {e}")))
        }
    }

    /// Mean of `(Q(s_i, a_i) - target_i)²` and its gradient for the parameters in the order of `parameter_tensors`
    pub(crate) fn td_gradient(
        &self,
        states: &ArrayView2<f32>,
        actions: &[usize],
        targets: &[f32],
    ) -> Result<(f32, Tensors)> {
        let q = self.forward(states)?;
        let n = actions.len() as f32;
        let mut grad = Array2::zeros(q.raw_dim());
        let mut loss = 0.0;
        for (i, (&action, target)) in actions.iter().zip(targets).enumerate() {
            let error = q[[i, action]] - target;
            loss += error * error / n;
            grad[[i, action]] = 2.0 * error / n;
        }
        let trunk = stack::forward(&self.layers, states.to_owned().into_dyn())?;
        if !self.dueling {
            return Ok((
                loss,
                stack::backward(&self.layers, &trunk, grad.into_dyn())?.0,
            ));
        }
        // Q = V + A - mean(A)
        let sums = grad.sum_axis(Axis(1)).insert_axis(Axis(1));
        let of_advantages = &grad - &(&sums / self.action_dim as f32);
        let advantage = stack::forward(&self.advantage_layers, trunk.output.clone())?;
        let (advantage_gradients, grad_a) =
            stack::backward(&self.advantage_layers, &advantage, of_advantages.into_dyn())?;
        let value = stack::forward(&self.value_layers, trunk.output.clone())?;
        let (value_gradients, grad_v) =
            stack::backward(&self.value_layers, &value, sums.into_dyn())?;
        let (mut gradients, _) = stack::backward(&self.layers, &trunk, grad_a + grad_v)?;
        gradients.extend(advantage_gradients);
        gradients.extend(value_gradients);
        Ok((loss, gradients))
    }

    /// Parameters of the common layers, the advantage head and the value head
    pub(crate) fn parameter_tensors(&self) -> Tensors {
        let mut params = stack::parameters(&self.layers);
        params.extend(stack::parameters(&self.advantage_layers));
        params.extend(stack::parameters(&self.value_layers));
        params
    }

    pub(crate) fn set_parameter_tensors(&mut self, params: &[ArrayD<f32>]) -> Result<()> {
        let common = stack::parameters(&self.layers).len();
        let advantage = stack::parameters(&self.advantage_layers).len();
        if params.len() < common + advantage {
            return Err(NeuralError::InvalidArgument(
                "The parameters belong to another network".to_string(),
            ));
        }
        stack::set_parameters(&mut self.layers, &params[..common])?;
        let (own, rest) = params[common..].split_at(advantage);
        stack::set_parameters(&mut self.advantage_layers, own)?;
        stack::set_parameters(&mut self.value_layers, rest)
    }

    /// Q-values for a single state → shape `[action_dim]`
    pub fn predict(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let input = state.to_owned().insert_axis(Axis(0));
        let q = self.forward(&input.view())?;
        Ok(q.row(0).to_owned())
    }

    /// State and action dimensionalities
    pub fn dims(&self) -> (usize, usize) {
        (self.state_dim, self.action_dim)
    }

    /// Whether this is a dueling architecture
    pub fn is_dueling(&self) -> bool {
        self.dueling
    }
}

// ── DQN ──────────────────────────────────────────────────────────────────────

/// Deep Q-Network agent (Mnih et al., 2015)
///
/// Minimizes `(r + γ max_a Q'(s', a) - Q(s, a))²` with Adam, where the target network `Q'` gets
/// the parameters of `Q` at the start and after every `target_update_freq` updates.
pub struct DQN {
    q_network: QNetwork,
    target_network: QNetwork,
    stepper: Stepper,
    gamma: f32,
    exploration_rate: f32,
    target_update_freq: usize,
    update_step: usize,
    rng_state: u64,
}

impl DQN {
    /// Create a new DQN agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        learning_rate: f32,
        gamma: f32,
        exploration_initial: f32,
        target_update_freq: usize,
    ) -> Result<Self> {
        let q_network = QNetwork::new(state_dim, action_dim, hidden_sizes.clone(), false)?;
        let mut target_network = QNetwork::new(state_dim, action_dim, hidden_sizes, false)?;
        let params = q_network.parameter_tensors();
        target_network.set_parameter_tensors(&params)?;
        Ok(Self {
            q_network,
            target_network,
            stepper: Stepper::adam(learning_rate, &params),
            gamma,
            exploration_rate: exploration_initial,
            target_update_freq,
            update_step: 0,
            rng_state: 0xdeadcafe_babe1337,
        })
    }

    /// Select an action with ε-greedy exploration
    pub fn select_action(&mut self, state: &ArrayView1<f32>, training: bool) -> Result<usize> {
        if training {
            self.rng_state ^= self.rng_state << 13;
            self.rng_state ^= self.rng_state >> 7;
            self.rng_state ^= self.rng_state << 17;
            let u = (self.rng_state >> 33) as f32 / u32::MAX as f32;
            if u < self.exploration_rate {
                let (_, action_dim) = self.q_network.dims();
                return Ok((self.rng_state as usize) % action_dim);
            }
        }
        let q_vals = self.q_network.predict(state)?;
        let best = q_vals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).expect("non-NaN"))
            .map(|(i, _)| i)
            .unwrap_or(0);
        Ok(best)
    }

    /// Update the Q-network from a batch of experiences
    ///
    /// The action of a row is the index of its largest entry. Returns the mean squared error
    /// before the step.
    ///
    /// # Errors
    ///
    /// For an empty batch, and parts of different length.
    pub fn update(&mut self, batch: &ExperienceBatch) -> Result<f32> {
        self.step(batch, false)
    }

    /// With `double`, `Q` chooses the action whose value `Q'` gives
    fn step(&mut self, batch: &ExperienceBatch, double: bool) -> Result<f32> {
        let n = batch.states.nrows();
        check_lengths(
            n,
            &[
                batch.actions.nrows(),
                batch.rewards.len(),
                batch.next_states.nrows(),
                batch.dones.len(),
            ],
        )?;
        if n == 0 || batch.actions.ncols() != self.q_network.action_dim {
            return Err(NeuralError::InvalidArgument(format!(
                "A batch of {n} actions with {} entries for {} actions",
                batch.actions.ncols(),
                self.q_network.action_dim
            )));
        }
        let next = self.target_network.forward(&batch.next_states.view())?;
        let chooser = if double {
            self.q_network.forward(&batch.next_states.view())?
        } else {
            next.clone()
        };
        let targets: Vec<f32> = (0..n)
            .map(|i| {
                let future = next[[i, largest(&chooser.row(i))]];
                let future = if batch.dones[i] { 0.0 } else { future };
                batch.rewards[i] + self.gamma * future
            })
            .collect();
        let actions: Vec<usize> = batch.actions.outer_iter().map(|a| largest(&a)).collect();
        let (loss, gradients) =
            self.q_network
                .td_gradient(&batch.states.view(), &actions, &targets)?;
        let mut params = self.q_network.parameter_tensors();
        self.stepper.step(&mut params, &gradients);
        self.q_network.set_parameter_tensors(&params)?;

        self.update_step += 1;
        if self.update_step.is_multiple_of(self.target_update_freq) {
            self.target_network.set_parameter_tensors(&params)?;
        }
        Ok(loss)
    }

    /// Number of gradient steps taken
    pub fn update_steps(&self) -> usize {
        self.update_step
    }

    /// Current exploration rate
    pub fn exploration_rate(&self) -> f32 {
        self.exploration_rate
    }

    /// Decay exploration rate
    pub fn decay_exploration(&mut self, decay: f32, min_rate: f32) {
        self.exploration_rate = (self.exploration_rate - decay).max(min_rate);
    }
}

/// Double DQN variant (van Hasselt, Guez and Silver, 2016): the network chooses the action
/// whose value the target network gives
pub struct DoubleDQN {
    inner: DQN,
}

impl DoubleDQN {
    /// Create a Double DQN from an existing DQN configuration
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        learning_rate: f32,
        gamma: f32,
        exploration_initial: f32,
        target_update_freq: usize,
    ) -> Result<Self> {
        let inner = DQN::new(
            state_dim,
            action_dim,
            hidden_sizes,
            learning_rate,
            gamma,
            exploration_initial,
            target_update_freq,
        )?;
        Ok(Self { inner })
    }

    /// Select action (delegates to inner DQN)
    pub fn select_action(&mut self, state: &ArrayView1<f32>, training: bool) -> Result<usize> {
        self.inner.select_action(state, training)
    }

    /// Update using Double DQN targets
    pub fn update(&mut self, batch: &ExperienceBatch) -> Result<LossInfo> {
        let loss = self.inner.step(batch, true)?;
        Ok(LossInfo {
            policy_loss: None,
            value_loss: Some(loss),
            entropy_loss: None,
            total_loss: loss,
            metrics: std::collections::HashMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reinforcement::ExperienceBatch;

    #[test]
    fn test_value_network_predict() {
        let vn = ValueNetwork::new(4, 1, vec![8]).expect("create ok");
        let state = Array1::from_vec(vec![0.1, 0.2, -0.3, 0.5]);
        let val = vn.predict(&state.view()).expect("predict ok");
        assert!(val.is_finite());
    }

    #[test]
    fn test_value_network_batch() {
        let vn = ValueNetwork::new(4, 1, vec![8]).expect("create ok");
        let states = Array2::from_shape_fn((5, 4), |(i, j)| (i * j) as f32 * 0.1);
        let vals = vn.predict_batch(&states.view()).expect("batch predict ok");
        assert_eq!(vals.len(), 5);
    }

    #[test]
    fn test_qnetwork_standard() {
        let qn = QNetwork::new(4, 2, vec![8], false).expect("create ok");
        let state = Array1::from_vec(vec![0.0; 4]);
        let q = qn.predict(&state.view()).expect("predict ok");
        assert_eq!(q.len(), 2);
    }

    #[test]
    fn test_qnetwork_dueling() {
        let qn = QNetwork::new(4, 3, vec![16, 8], true).expect("create ok");
        let states = Array2::zeros((2, 4));
        let q = qn.forward(&states.view()).expect("forward ok");
        assert_eq!(q.shape(), &[2, 3]);
    }

    #[test]
    fn test_dqn_select_action() {
        let mut dqn = DQN::new(4, 2, vec![8], 1e-3, 0.99, 1.0, 100).expect("create ok");
        let state = Array1::zeros(4);
        // With exploration_rate = 1.0, action is always random
        let action = dqn.select_action(&state.view(), true).expect("action ok");
        assert!(action < 2);
        // Without exploration (training=false, exploration_rate=1.0 still applies)
        let action2 = dqn.select_action(&state.view(), false).expect("action ok");
        assert!(action2 < 2);
    }

    #[test]
    fn test_dqn_update() {
        let mut dqn = DQN::new(4, 2, vec![8], 1e-3, 0.99, 0.1, 10).expect("create ok");
        let batch = ExperienceBatch {
            states: Array2::zeros((4, 4)),
            actions: Array2::from_shape_fn((4, 2), |(i, j)| if j == i % 2 { 1.0 } else { 0.0 }),
            rewards: Array1::from_vec(vec![1.0, 0.5, -1.0, 0.0]),
            next_states: Array2::zeros((4, 4)),
            dones: Array1::from_vec(vec![false, false, true, false]),
            info: None,
        };
        let loss = dqn.update(&batch).expect("update ok");
        assert!(loss.is_finite());
    }

    #[test]
    fn test_double_dqn() {
        let mut ddqn = DoubleDQN::new(4, 2, vec![8], 1e-3, 0.99, 0.5, 10).expect("create ok");
        let state = Array1::zeros(4);
        let action = ddqn.select_action(&state.view(), true).expect("action ok");
        assert!(action < 2);
    }

    #[test]
    fn td_gradients_are_derivatives() {
        let states = Array2::from_shape_fn((5, 3), |(i, j)| ((3 * i + j) as f32).cos());
        let (actions, targets) = ([0, 1, 1, 0, 1], [0.5f32, -1.0, 2.0, 0.0, 1.0]);
        for dueling in [false, true] {
            let mut net = QNetwork::new(3, 2, vec![6, 5], dueling).expect("network");
            let fixed = stack::fixed_like(&net.parameter_tensors(), 0.7);
            net.set_parameter_tensors(&fixed).expect("set");
            let (_, gradient) = net
                .td_gradient(&states.view(), &actions, &targets)
                .expect("gradient");
            let params = net.parameter_tensors();
            assert_eq!(params.len(), gradient.len());
            for k in 0..params.len() {
                let square = f64::from(gradient[k].iter().map(|g| g * g).sum::<f32>());
                let h = 3e-3 / square.sqrt().max(1e-3) as f32;
                let mut loss = |h: f32| {
                    let mut p = params.clone();
                    p[k].scaled_add(h, &gradient[k]);
                    net.set_parameter_tensors(&p).expect("set");
                    let result = net.td_gradient(&states.view(), &actions, &targets);
                    f64::from(result.expect("loss").0)
                };
                let numeric = (loss(h) - loss(-h)) / f64::from(2.0 * h);
                assert!(
                    (numeric - square).abs() < 0.03 * square + 1e-2,
                    "{numeric} {square}"
                );
            }
        }
    }

    /// A chain of five states: right ends with the reward 1, left goes back without one
    fn chain() -> ExperienceBatch {
        let hot = |k: usize, n: usize| Array1::from_shape_fn(n, |i| f32::from(u8::from(i == k)));
        let (mut s, mut a, mut ns) = (
            Array2::zeros((10, 5)),
            Array2::zeros((10, 2)),
            Array2::zeros((10, 5)),
        );
        for k in 0..10 {
            let (state, right) = (k / 2, k % 2);
            s.row_mut(k).assign(&hot(state, 5));
            a.row_mut(k).assign(&hot(right, 2));
            let next = if right == 1 {
                (state + 1).min(4)
            } else {
                state.saturating_sub(1)
            };
            ns.row_mut(k).assign(&hot(next, 5));
        }
        let last = |k: usize| k == 9;
        ExperienceBatch {
            states: s,
            actions: a,
            rewards: Array1::from_shape_fn(10, |k| if last(k) { 1.0 } else { 0.0 }),
            next_states: ns,
            dones: Array1::from_shape_fn(10, last),
            info: None,
        }
    }

    #[test]
    fn dqn_learns_the_optimal_values() {
        let batch = chain();
        let mut dqn = DQN::new(5, 2, vec![32], 5e-3, 0.8, 0.0, 20).expect("DQN");
        let mut double = DoubleDQN::new(5, 2, vec![32], 5e-3, 0.8, 0.0, 20).expect("DQN");
        for _ in 0..1500 {
            dqn.update(&batch).expect("update");
            double.update(&batch).expect("update");
        }
        for net in [&dqn.q_network, &double.inner.q_network] {
            for state in 0..5 {
                let q = net.predict(&batch.states.row(2 * state)).expect("values");
                let right = 0.8f32.powi(4 - state as i32);
                let left = 0.8 * 0.8f32.powi(4 - state.saturating_sub(1) as i32);
                assert!((q[1] - right).abs() < 0.05, "{state} {q} {right}");
                assert!((q[0] - left).abs() < 0.05, "{state} {q} {left}");
            }
        }
        let mut wrong = chain();
        wrong.rewards = Array1::zeros(3);
        assert!(dqn.update(&wrong).is_err());
    }
}
