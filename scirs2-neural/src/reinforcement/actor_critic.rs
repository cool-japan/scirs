//! Actor-Critic reinforcement learning algorithms

use crate::continual::stack::Stepper;
use crate::error::{NeuralError, Result};
use crate::reinforcement::policy::PolicyNetwork;
use crate::reinforcement::trpo::check_lengths;
use crate::reinforcement::value::ValueNetwork;
use crate::reinforcement::{ExperienceBatch, LossInfo};
use crate::rl::replay_buffer::{Transition, XorShift64};
use crate::rl::sac as squashed;
use oxicode::{config as oxicode_config, serde as oxicode_serde};
use scirs2_core::ndarray::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The vectors as the rows of a matrix
fn rows(vectors: &[Array1<f32>]) -> Result<Array2<f32>> {
    let views: Vec<_> = vectors.iter().map(|v| v.view()).collect();
    scirs2_core::ndarray::stack(Axis(0), &views)
        .map_err(|e| NeuralError::ShapeMismatch(format!("Vectors of different length: {e}")))
}

/// Base Actor-Critic structure combining a policy (actor) and value function (critic)
pub struct ActorCritic {
    actor: PolicyNetwork,
    critic: ValueNetwork,
    actor_lr: f32,
    critic_lr: f32,
    discount_factor: f32,
    actor_stepper: Stepper,
    critic_stepper: Stepper,
}

impl ActorCritic {
    /// Create a new Actor-Critic
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        actor_lr: f32,
        critic_lr: f32,
        discount_factor: f32,
    ) -> Result<Self> {
        let actor = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), continuous)?;
        let critic = ValueNetwork::new(state_dim, 1, hidden_sizes)?;
        Ok(Self {
            actor_stepper: Stepper::adam(actor_lr, &actor.parameter_tensors()),
            critic_stepper: critic.stepper(critic_lr),
            actor,
            critic,
            actor_lr,
            critic_lr,
            discount_factor,
        })
    }

    /// One step of Adam to larger `Σ_i w_i log π(a_i|s_i) + c H`
    fn actor_step(
        &mut self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
        weights: &[f32],
        entropy_coef: f32,
    ) -> Result<()> {
        let mut gradient = self
            .actor
            .score_gradient(states, actions, weights, entropy_coef)?;
        for tensor in &mut gradient {
            tensor.mapv_inplace(|g| -g);
        }
        let mut params = self.actor.parameter_tensors();
        self.actor_stepper.step(&mut params, &gradient);
        self.actor.set_parameter_tensors(&params)
    }

    /// One update of the advantage actor-critic (Mnih et al., 2016, without the asynchronous
    /// workers) from consecutive steps
    ///
    /// The advantage is the discounted sum of the rewards up to the end of the steps, where the
    /// critic gives the value of the next state, minus the value of the state. Returns the loss
    /// of the actor, the mean squared error of the critic and the mean entropy before the step.
    fn learn(
        &mut self,
        states: &[Array1<f32>],
        actions: &[Array1<f32>],
        rewards: &[f32],
        dones: &[bool],
        next_state: &ArrayView1<f32>,
        entropy_coef: f32,
    ) -> Result<(f32, f32, f32)> {
        let n = states.len();
        check_lengths(n, &[actions.len(), rewards.len(), dones.len()])?;
        if n == 0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let states = rows(states)?;
        let actions = rows(actions)?;
        let values = self.critic.predict_batch(&states.view())?;
        let mut returns = vec![0.0f32; n];
        let mut next = self.get_value(next_state)?;
        for i in (0..n).rev() {
            next = rewards[i]
                + if dones[i] {
                    0.0
                } else {
                    self.discount_factor * next
                };
            returns[i] = next;
        }
        let log_probs = self.actor.log_probs(&states.view(), &actions.view())?;
        let entropy = self
            .actor
            .mean_entropy(&self.actor.outputs(&states.view())?);
        let weights: Vec<f32> = returns
            .iter()
            .zip(&values)
            .map(|(r, v)| (r - v) / n as f32)
            .collect();
        let actor_loss: f32 = -log_probs
            .iter()
            .zip(&weights)
            .map(|(l, w)| l * w)
            .sum::<f32>();
        self.actor_step(&states.view(), &actions.view(), &weights, entropy_coef)?;
        let value_loss =
            self.critic
                .fit_step(&states.view(), &returns, &mut self.critic_stepper)?;
        Ok((actor_loss, value_loss, entropy))
    }

    /// Start the optimizers again, for parameters from elsewhere
    fn reset_steppers(&mut self) {
        self.actor_stepper = Stepper::adam(self.actor_lr, &self.actor.parameter_tensors());
        self.critic_stepper = self.critic.stepper(self.critic_lr);
    }

    /// Sample an action from the actor
    pub fn get_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.actor.sample_action(state)
    }

    /// Estimate V(s) from the critic
    pub fn get_value(&self, state: &ArrayView1<f32>) -> Result<f32> {
        self.critic.predict(state)
    }

    /// Compute one-step TD advantages
    pub fn calculate_advantages(
        &self,
        rewards: &[f32],
        values: &[f32],
        next_value: f32,
        dones: &[bool],
    ) -> Vec<f32> {
        let mut advantages = Vec::with_capacity(rewards.len());
        for i in 0..rewards.len() {
            let next_val = if i + 1 < values.len() {
                values[i + 1]
            } else {
                next_value
            };
            let td_error = rewards[i]
                + if dones[i] {
                    0.0
                } else {
                    self.discount_factor * next_val
                }
                - values[i];
            advantages.push(td_error);
        }
        advantages
    }

    /// Learning rates
    pub fn learning_rates(&self) -> (f32, f32) {
        (self.actor_lr, self.critic_lr)
    }
}

// ── A2C ──────────────────────────────────────────────────────────────────────

/// Advantage Actor-Critic (A2C)
pub struct A2C {
    actor_critic: ActorCritic,
    entropy_coef: f32,
    value_loss_coef: f32,
}

impl A2C {
    /// Create a new A2C agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        actor_lr: f32,
        critic_lr: f32,
        discount_factor: f32,
        entropy_coef: f32,
        value_loss_coef: f32,
    ) -> Result<Self> {
        let actor_critic = ActorCritic::new(
            state_dim,
            action_dim,
            hidden_sizes,
            continuous,
            actor_lr,
            critic_lr,
            discount_factor,
        )?;
        Ok(Self {
            actor_critic,
            entropy_coef,
            value_loss_coef,
        })
    }

    /// Update the actor and critic from a trajectory: one step of Adam for each
    ///
    /// Returns `(actor_loss, value_loss, entropy_bonus)` before the step, the last two with
    /// their coefficients.
    ///
    /// # Errors
    ///
    /// For parts of different length.
    pub fn update(
        &mut self,
        states: &[Array1<f32>],
        actions: &[Array1<f32>],
        rewards: &[f32],
        dones: &[bool],
        next_state: &ArrayView1<f32>,
    ) -> Result<(f32, f32, f32)> {
        let (actor_loss, value_loss, entropy) = self.actor_critic.learn(
            states,
            actions,
            rewards,
            dones,
            next_state,
            self.entropy_coef,
        )?;
        Ok((
            actor_loss,
            value_loss * self.value_loss_coef,
            entropy * self.entropy_coef,
        ))
    }
}

// ── A3C ──────────────────────────────────────────────────────────────────────

/// Asynchronous Advantage Actor-Critic (A3C) wrapper
///
/// A3C uses multiple worker threads sharing a global network. This struct holds
/// the shared global actor-critic. The caller makes the workers, each with its own
/// environment; they share the struct, and each calls [`update`](A3C::update) with its own
/// steps whenever it has some.
pub struct A3C {
    global: Arc<std::sync::Mutex<ActorCritic>>,
    n_workers: usize,
}

impl A3C {
    /// Create a new A3C with `n_workers` async worker slots
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        actor_lr: f32,
        critic_lr: f32,
        discount_factor: f32,
        n_workers: usize,
    ) -> Result<Self> {
        let ac = ActorCritic::new(
            state_dim,
            action_dim,
            hidden_sizes,
            continuous,
            actor_lr,
            critic_lr,
            discount_factor,
        )?;
        Ok(Self {
            global: Arc::new(std::sync::Mutex::new(ac)),
            n_workers,
        })
    }

    /// Get action from the global network
    pub fn get_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.global
            .lock()
            .map_err(|_| {
                crate::error::NeuralError::InvalidArgument("A3C lock poisoned".to_string())
            })?
            .get_action(state)
    }

    /// Update the global network with consecutive steps of one worker, as [`A2C::update`]
    /// does without an entropy bonus
    ///
    /// Returns the loss of the actor and the mean squared error of the critic.
    pub fn update(
        &self,
        states: &[Array1<f32>],
        actions: &[Array1<f32>],
        rewards: &[f32],
        dones: &[bool],
        next_state: &ArrayView1<f32>,
    ) -> Result<(f32, f32)> {
        let (actor_loss, value_loss, _) = self
            .global
            .lock()
            .map_err(|_| NeuralError::InvalidArgument("A3C lock poisoned".to_string()))?
            .learn(states, actions, rewards, dones, next_state, 0.0)?;
        Ok((actor_loss, value_loss))
    }

    /// Number of worker slots
    pub fn n_workers(&self) -> usize {
        self.n_workers
    }
}

// ── PPO ──────────────────────────────────────────────────────────────────────

/// Steps of [`PPO::train_batch`] with the same batch
const PPO_EPOCHS: usize = 10;

/// Proximal Policy Optimization (PPO) with clipped surrogate (Schulman et al., 2017)
pub struct PPO {
    actor_critic: ActorCritic,
    clip_epsilon: f32,
    entropy_coef: f32,
    value_loss_coef: f32,
}

impl PPO {
    /// Create a new PPO agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        actor_lr: f32,
        critic_lr: f32,
        discount_factor: f32,
        clip_epsilon: f32,
        entropy_coef: f32,
        value_loss_coef: f32,
    ) -> Result<Self> {
        let actor_critic = ActorCritic::new(
            state_dim,
            action_dim,
            hidden_sizes,
            continuous,
            actor_lr,
            critic_lr,
            discount_factor,
        )?;
        Ok(Self {
            actor_critic,
            clip_epsilon,
            entropy_coef,
            value_loss_coef,
        })
    }

    /// Act: sample from the policy
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.actor_critic.get_action(state)
    }

    /// Update the policy and the critic with ten steps for the clipped objective
    ///
    /// `actions` must come from the present policy, whose probabilities are the old ones in the
    /// ratios. The advantages and the targets of the critic are those of one step,
    /// `r + γ V(s') - V(s)` with the present critic.
    ///
    /// Returns `(policy_loss, value_loss, entropy_loss)`, the means over the steps, the last
    /// two with their coefficients.
    ///
    /// # Errors
    ///
    /// For parts of different length.
    pub fn train_batch(
        &mut self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
        rewards: &ArrayView1<f32>,
        next_states: &ArrayView2<f32>,
        dones: &ArrayView1<bool>,
    ) -> Result<(f32, f32, f32)> {
        let n = states.nrows();
        check_lengths(
            n,
            &[
                actions.nrows(),
                rewards.len(),
                next_states.nrows(),
                dones.len(),
            ],
        )?;
        if n == 0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let agent = &mut self.actor_critic;
        let next_values = agent.critic.predict_batch(next_states)?;
        let targets: Vec<f32> = (0..n)
            .map(|i| {
                let future = if dones[i] { 0.0 } else { next_values[i] };
                rewards[i] + agent.discount_factor * future
            })
            .collect();
        let values = agent.critic.predict_batch(states)?;
        let old_log_probs = agent.actor.log_probs(states, actions)?;
        let (low, high) = (1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon);

        let mut sums = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..PPO_EPOCHS {
            let log_probs = agent.actor.log_probs(states, actions)?;
            let mut weights = vec![0.0f32; n];
            for (i, weight) in weights.iter_mut().enumerate() {
                let advantage = targets[i] - values[i];
                let ratio = (log_probs[i] - old_log_probs[i]).exp();
                let free = ratio * advantage;
                let clipped = ratio.clamp(low, high) * advantage;
                sums.0 -= free.min(clipped) / n as f32;
                // Where the clipped term is the smaller one, it is constant.
                if free <= clipped {
                    *weight = free / n as f32;
                }
            }
            sums.2 += agent.actor.mean_entropy(&agent.actor.outputs(states)?);
            agent.actor_step(states, actions, &weights, self.entropy_coef)?;
            sums.1 += agent
                .critic
                .fit_step(states, &targets, &mut agent.critic_stepper)?;
        }
        let epochs = PPO_EPOCHS as f32;
        Ok((
            sums.0 / epochs,
            sums.1 / epochs * self.value_loss_coef,
            sums.2 / epochs * self.entropy_coef,
        ))
    }

    /// Clip epsilon accessor
    pub fn clip_epsilon(&self) -> f32 {
        self.clip_epsilon
    }

    /// Save PPO model parameters to `path` using oxicode binary serialization.
    ///
    /// All actor (policy) layer weights plus the critic (value) layer weights
    /// are extracted and written atomically.  Reload with [`PPO::load`].
    pub fn save(&self, path: &str) -> Result<()> {
        let snapshot = PpoSnapshot {
            actor_params: self.actor_critic.actor.collect_params(),
            critic_params: self.actor_critic.critic.collect_params(),
            clip_epsilon: self.clip_epsilon,
            entropy_coef: self.entropy_coef,
            value_loss_coef: self.value_loss_coef,
        };
        let cfg = oxicode_config::standard();
        let bytes = oxicode_serde::encode_to_vec(&snapshot, cfg)
            .map_err(|e| NeuralError::SerializationError(format!("PPO save: {e}")))?;
        std::fs::write(path, &bytes)
            .map_err(|e| NeuralError::IOError(format!("PPO save write: {e}")))
    }

    /// Restore PPO model parameters from `path` produced by [`PPO::save`].
    ///
    /// The model architecture (hidden sizes, dims) must match the saved one.
    pub fn load(&mut self, path: &str) -> Result<()> {
        let bytes =
            std::fs::read(path).map_err(|e| NeuralError::IOError(format!("PPO load read: {e}")))?;
        let cfg = oxicode_config::standard();
        let (snapshot, _): (PpoSnapshot, _) =
            oxicode_serde::decode_owned_from_slice(&bytes, cfg)
                .map_err(|e| NeuralError::DeserializationError(format!("PPO load: {e}")))?;
        self.actor_critic
            .actor
            .restore_params(&snapshot.actor_params)?;
        self.actor_critic
            .critic
            .restore_params(&snapshot.critic_params)?;
        self.clip_epsilon = snapshot.clip_epsilon;
        self.entropy_coef = snapshot.entropy_coef;
        self.value_loss_coef = snapshot.value_loss_coef;
        self.actor_critic.reset_steppers();
        Ok(())
    }
}

/// Serializable snapshot of PPO model parameters.
#[derive(Serialize, Deserialize)]
struct PpoSnapshot {
    /// Flattened actor layer parameters: `(data, shape)` per tensor
    actor_params: Vec<(Vec<f32>, Vec<usize>)>,
    /// Flattened critic layer parameters
    critic_params: Vec<(Vec<f32>, Vec<usize>)>,
    clip_epsilon: f32,
    entropy_coef: f32,
    value_loss_coef: f32,
}

// ── SAC ──────────────────────────────────────────────────────────────────────

/// Configuration for Soft Actor-Critic
#[derive(Debug, Clone)]
pub struct SACConfig {
    pub state_dim: usize,
    pub action_dim: usize,
    pub hidden_sizes: Vec<usize>,
    pub actor_lr: f32,
    pub critic_lr: f32,
    /// Entropy temperature, which stays fixed
    pub alpha: f32,
    pub gamma: f32,
    pub tau: f32,
}

impl Default for SACConfig {
    fn default() -> Self {
        Self {
            state_dim: 4,
            action_dim: 2,
            hidden_sizes: vec![64, 64],
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            alpha: 0.2,
            gamma: 0.99,
            tau: 5e-3,
        }
    }
}

/// Soft Actor-Critic (maximum-entropy RL, Haarnoja et al. 2018)
///
/// The algorithm of [`rl::sac::SAC`](crate::rl::sac::SAC) for batches from elsewhere, with a
/// fixed temperature: two critics with target networks, and a policy whose actions are `tanh` of
/// normally distributed values, so that they are between -1 and 1.
pub struct SAC {
    agent: squashed::SAC<f64>,
    config: SACConfig,
}

impl SAC {
    /// Create a new SAC agent
    ///
    /// # Errors
    ///
    /// For a dimension of zero, and for a temperature that is not positive.
    pub fn new(config: SACConfig) -> Result<Self> {
        if config.state_dim == 0 || config.action_dim == 0 || config.hidden_sizes.contains(&0) {
            return Err(NeuralError::InvalidArchitecture(
                "All dimensions must be positive".to_string(),
            ));
        }
        if config.alpha.is_nan() || config.alpha <= 0.0 {
            return Err(NeuralError::InvalidArgument(format!(
                "The temperature must be positive, not {}",
                config.alpha
            )));
        }
        let agent = squashed::SAC::new(
            config.state_dim,
            config.action_dim,
            squashed::SACConfig {
                // The batches come from the caller.
                buffer_size: 1,
                gamma: f64::from(config.gamma),
                tau: f64::from(config.tau),
                alpha: f64::from(config.alpha),
                auto_alpha: false,
                actor_lr: f64::from(config.actor_lr),
                critic_lr: f64::from(config.critic_lr),
                hidden_dims: config.hidden_sizes.clone(),
                ..Default::default()
            },
        );
        Ok(Self { agent, config })
    }

    fn check(&self, what: &str, found: usize, expected: usize) -> Result<()> {
        if found != expected {
            return Err(NeuralError::ShapeMismatch(format!(
                "{what} with {found} entries instead of {expected}"
            )));
        }
        Ok(())
    }

    /// Sample an action between -1 and 1 in every dimension
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.check("A state", state.len(), self.config.state_dim)?;
        let mut rng = XorShift64::new(scirs2_core::random::random::<u64>());
        let states = state.mapv(f64::from).insert_axis(Axis(0));
        let (actions, _) = self.agent.actor.sample(&states, &mut rng);
        Ok(actions.row(0).mapv(|a| a as f32))
    }

    /// One step for the critics, the policy and the target networks from a batch of experiences
    ///
    /// The losses are those before the step; `entropy_loss` is an estimate of the entropy of the
    /// policy, and `total_loss` the sum of the other two.
    ///
    /// # Errors
    ///
    /// For parts of different length or dimension.
    pub fn update(&mut self, batch: &ExperienceBatch) -> Result<LossInfo> {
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
        if n == 0 {
            return Ok(LossInfo {
                policy_loss: Some(0.0),
                value_loss: Some(0.0),
                entropy_loss: Some(0.0),
                total_loss: 0.0,
                metrics: std::collections::HashMap::new(),
            });
        }
        self.check("States", batch.states.ncols(), self.config.state_dim)?;
        self.check(
            "Next states",
            batch.next_states.ncols(),
            self.config.state_dim,
        )?;
        self.check("Actions", batch.actions.ncols(), self.config.action_dim)?;
        let info = self.agent.train_on(Transition {
            states: batch.states.mapv(f64::from),
            actions: batch.actions.mapv(f64::from),
            rewards: batch.rewards.mapv(f64::from),
            next_states: batch.next_states.mapv(f64::from),
            dones: batch.dones.clone(),
        });
        let (policy, value) = (info.actor_loss as f32, info.critic_loss as f32);
        let entropy = info.entropy as f32;
        Ok(LossInfo {
            policy_loss: Some(policy),
            value_loss: Some(value),
            entropy_loss: Some(entropy),
            total_loss: policy + value,
            metrics: std::collections::HashMap::from([("entropy".to_string(), entropy)]),
        })
    }

    /// Configuration accessor
    pub fn config(&self) -> &SACConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_actor_critic_get_action() {
        let ac = ActorCritic::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99).expect("create ok");
        let state = Array1::zeros(4);
        let action = ac.get_action(&state.view()).expect("get_action ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_actor_critic_get_value() {
        let ac = ActorCritic::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99).expect("create ok");
        let state = Array1::zeros(4);
        let val = ac.get_value(&state.view()).expect("get_value ok");
        assert!(val.is_finite());
    }

    #[test]
    fn test_actor_critic_advantages() {
        let ac = ActorCritic::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99).expect("create ok");
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.5, 0.5, 0.5];
        let dones = vec![false, false, true];
        let advs = ac.calculate_advantages(&rewards, &values, 0.0, &dones);
        assert_eq!(advs.len(), 3);
        assert!((advs[2] - 0.5).abs() < 1e-5, "terminal advantage");
    }

    #[test]
    fn test_a2c_create_and_update() {
        let mut a2c =
            A2C::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99, 0.01, 0.5).expect("create ok");
        let states = vec![Array1::zeros(4); 4];
        let actions: Vec<Array1<f32>> = (0..4).map(|_| Array1::from_vec(vec![1.0, 0.0])).collect();
        let rewards = vec![1.0f32; 4];
        let dones = vec![false; 4];
        let next_state = Array1::zeros(4);
        let (pl, vl, el) = a2c
            .update(&states, &actions, &rewards, &dones, &next_state.view())
            .expect("update ok");
        assert!(pl.is_finite());
        assert!(vl.is_finite());
        assert!(el.is_finite());
    }

    #[test]
    fn test_a3c_create() {
        let a3c = A3C::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99, 4).expect("create ok");
        assert_eq!(a3c.n_workers(), 4);
        let state = Array1::zeros(4);
        let action = a3c.get_action(&state.view()).expect("action ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_ppo_create_and_act() {
        let ppo =
            PPO::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99, 0.2, 0.01, 0.5).expect("create ok");
        let state = Array1::zeros(4);
        let action = ppo.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_ppo_train_batch() {
        let mut ppo =
            PPO::new(4, 2, vec![8], false, 1e-3, 1e-3, 0.99, 0.2, 0.01, 0.5).expect("create ok");
        let states = Array2::zeros((4, 4));
        let actions = Array2::from_shape_fn((4, 2), |(i, j)| if j == i % 2 { 1.0 } else { 0.0 });
        let rewards = Array1::ones(4);
        let next_states = Array2::zeros((4, 4));
        let dones = Array1::from_elem(4, false);
        let (pl, vl, el) = ppo
            .train_batch(
                &states.view(),
                &actions.view(),
                &rewards.view(),
                &next_states.view(),
                &dones.view(),
            )
            .expect("train_batch ok");
        assert!(pl.is_finite());
        assert!(vl.is_finite());
        assert!(el.is_finite());
    }

    #[test]
    fn test_sac_create_and_act() {
        let config = SACConfig {
            state_dim: 4,
            action_dim: 2,
            hidden_sizes: vec![8],
            ..SACConfig::default()
        };
        let sac = SAC::new(config).expect("create ok");
        let state = Array1::zeros(4);
        let action = sac.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_ppo_save_load_round_trip() {
        let tmp = std::env::temp_dir().join("ppo_test_save_load.oxicode");
        let path = tmp.to_str().expect("valid temp path");

        // Create PPO (continuous so log_std is exercised)
        let ppo_orig =
            PPO::new(4, 3, vec![8, 8], true, 1e-3, 1e-3, 0.99, 0.2, 0.01, 0.5).expect("create ppo");

        // Capture original actor and critic params
        let actor_before = ppo_orig.actor_critic.actor.collect_params();
        let critic_before = ppo_orig.actor_critic.critic.collect_params();

        // Save
        ppo_orig.save(path).expect("ppo save");

        // Load into a fresh instance with the same architecture
        let mut ppo_loaded = PPO::new(4, 3, vec![8, 8], true, 1e-3, 1e-3, 0.99, 0.2, 0.01, 0.5)
            .expect("create ppo for load");
        ppo_loaded.load(path).expect("ppo load");

        let actor_after = ppo_loaded.actor_critic.actor.collect_params();
        let critic_after = ppo_loaded.actor_critic.critic.collect_params();

        // Verify all actor parameters are bit-exact
        assert_eq!(actor_before.len(), actor_after.len());
        for (orig, loaded) in actor_before.iter().zip(actor_after.iter()) {
            assert_eq!(orig.1, loaded.1, "actor param shape mismatch");
            for (&a, &b) in orig.0.iter().zip(loaded.0.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "actor param diff {} vs {} exceeds tolerance",
                    a,
                    b
                );
            }
        }
        // Verify all critic parameters are bit-exact
        assert_eq!(critic_before.len(), critic_after.len());
        for (orig, loaded) in critic_before.iter().zip(critic_after.iter()) {
            assert_eq!(orig.1, loaded.1, "critic param shape mismatch");
            for (&a, &b) in orig.0.iter().zip(loaded.0.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "critic param diff {} vs {} exceeds tolerance",
                    a,
                    b
                );
            }
        }
        // Scalars preserved
        assert!((ppo_orig.clip_epsilon - ppo_loaded.clip_epsilon).abs() < 1e-10);

        // Clean up
        let _ = std::fs::remove_file(path);
    }

    /// States of two kinds; the reward is 1 for the action with the index of the kind
    fn play(act: impl Fn(&ArrayView1<f32>) -> Array1<f32>) -> [Array2<f32>; 2] {
        let states = Array2::from_shape_fn((50, 2), |(i, j)| f32::from(u8::from(i % 2 == j)));
        let mut actions = Array2::zeros((50, 2));
        for (state, mut action) in states.outer_iter().zip(actions.outer_iter_mut()) {
            action.assign(&act(&state));
        }
        [states, actions]
    }

    fn mean_reward(states: &Array2<f32>, actions: &Array2<f32>) -> f32 {
        (states * actions).sum() / states.nrows() as f32
    }

    fn vectors(matrix: &Array2<f32>) -> Vec<Array1<f32>> {
        matrix.outer_iter().map(|r| r.to_owned()).collect()
    }

    #[test]
    fn a2c_a3c_and_ppo_learn() {
        let mut a2c = A2C::new(2, 2, vec![16], false, 0.01, 0.01, 0.9, 1e-3, 0.5).expect("A2C");
        let a3c = A3C::new(2, 2, vec![16], false, 0.01, 0.01, 0.9, 2).expect("A3C");
        let mut ppo =
            PPO::new(2, 2, vec![16], false, 0.01, 0.01, 0.9, 0.2, 1e-3, 0.5).expect("PPO");
        let dones = [true; 50];
        for _ in 0..200 {
            let [states, actions] = play(|s| a2c.actor_critic.get_action(s).expect("action"));
            let rewards = (&states * &actions).sum_axis(Axis(1)).to_vec();
            let (s, a) = (vectors(&states), vectors(&actions));
            a2c.update(&s, &a, &rewards, &dones, &states.row(0))
                .expect("update");

            let [states, actions] = play(|s| a3c.get_action(s).expect("action"));
            let rewards = (&states * &actions).sum_axis(Axis(1)).to_vec();
            let (s, a) = (vectors(&states), vectors(&actions));
            a3c.update(&s, &a, &rewards, &dones, &states.row(0))
                .expect("update");
        }
        for _ in 0..40 {
            let [states, actions] = play(|s| ppo.act(s).expect("action"));
            let rewards = (&states * &actions).sum_axis(Axis(1));
            ppo.train_batch(
                &states.view(),
                &actions.view(),
                &rewards.view(),
                &states.view(),
                &Array1::from_elem(50, true).view(),
            )
            .expect("update");
        }
        let [s, a] = play(|s| a2c.actor_critic.get_action(s).expect("action"));
        assert!(mean_reward(&s, &a) > 0.85);
        let [s, a] = play(|s| a3c.get_action(s).expect("action"));
        assert!(mean_reward(&s, &a) > 0.85);
        let [s, a] = play(|s| ppo.act(s).expect("action"));
        assert!(mean_reward(&s, &a) > 0.85);
        let value = ppo.actor_critic.get_value(&s.row(0)).expect("value");
        assert!((value - 1.0).abs() < 0.2, "{value}");
    }

    #[test]
    fn returns_reach_back_through_the_steps() {
        // The critic learns 0.5², 0.5 and 1 from the only reward at the end.
        let mut a2c = A2C::new(3, 2, vec![16], false, 1e-3, 0.01, 0.5, 0.0, 1.0).expect("A2C");
        let states: Vec<Array1<f32>> = vectors(&Array2::eye(3));
        let actions = vec![array![1.0f32, 0.0]; 3];
        let mut loss = f32::NAN;
        for _ in 0..600 {
            let result = a2c.update(
                &states,
                &actions,
                &[0.0, 0.0, 1.0],
                &[false, false, true],
                &states[0].view(),
            );
            loss = result.expect("update").1;
        }
        assert!(loss < 1e-4, "{loss}");
        for (state, value) in states.iter().zip([0.25, 0.5, 1.0]) {
            let found = a2c.actor_critic.get_value(&state.view()).expect("value");
            assert!((found - value).abs() < 0.03, "{found} {value}");
        }
    }

    #[test]
    fn sac_learns_from_batches() {
        let config = SACConfig {
            state_dim: 1,
            action_dim: 1,
            hidden_sizes: vec![16],
            actor_lr: 5e-3,
            critic_lr: 1e-2,
            alpha: 0.02,
            ..SACConfig::default()
        };
        let mut sac = SAC::new(config).expect("SAC");
        let actions = Array2::from_shape_fn((40, 1), |(i, _)| i as f32 / 20.0 - 0.975);
        let batch = ExperienceBatch {
            states: Array2::ones((40, 1)),
            rewards: actions.iter().map(|a| -(a + 0.5) * (a + 0.5)).collect(),
            actions,
            next_states: Array2::ones((40, 1)),
            dones: Array1::from_elem(40, true),
            info: None,
        };
        for _ in 0..1500 {
            sac.update(&batch).expect("update");
        }
        let state = array![1.0f32];
        let mean = (0..300)
            .map(|_| sac.act(&state.view()).expect("action")[0])
            .sum::<f32>()
            / 300.0;
        assert!((mean + 0.5).abs() < 0.1, "{mean}");
        assert!(sac.act(&array![1.0f32, 2.0].view()).is_err());
    }
}
