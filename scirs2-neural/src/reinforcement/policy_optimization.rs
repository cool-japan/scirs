//! Advanced policy optimisation — NPG, MAML, curiosity-driven agents

use crate::continual::stack::{self, Stepper};
use crate::error::{NeuralError, Result};
use crate::reinforcement::curiosity::ICM;
use crate::reinforcement::policy::PolicyNetwork;
use crate::reinforcement::trpo::check_lengths;
use crate::reinforcement::value::ValueNetwork;
use crate::reinforcement::{ExperienceBatch, LossInfo};
use scirs2_core::ndarray::prelude::*;
use std::collections::HashMap;

// ── Natural Policy Gradient ───────────────────────────────────────────────────

/// Configuration for Natural Policy Gradient
#[derive(Debug, Clone)]
pub struct NPGConfig {
    /// Policy learning rate
    pub learning_rate: f32,
    /// Discount factor
    pub gamma: f32,
    /// GAE lambda
    pub lambda: f32,
    /// Conjugate-gradient iterations
    pub cg_iterations: usize,
    /// Conjugate-gradient tolerance
    pub cg_tolerance: f32,
    /// Fisher matrix damping
    pub fisher_damping: f32,
    /// Batch size for Fisher estimation
    pub fisher_batch_size: usize,
    /// Value function learning rate
    pub value_lr: f32,
}

impl Default for NPGConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            cg_iterations: 10,
            cg_tolerance: 1e-8,
            fisher_damping: 1e-2,
            fisher_batch_size: 128,
            value_lr: 1e-3,
        }
    }
}

/// Natural Policy Gradient agent (Kakade, 2001)
///
/// A step is `learning_rate` times the solution `x` of `(F + damping) x = g`, with the Fisher
/// information `F` of the policy and the policy gradient `g`.
pub struct NaturalPolicyGradient {
    policy: PolicyNetwork,
    value_function: ValueNetwork,
    value_stepper: Stepper,
    config: NPGConfig,
}

impl NaturalPolicyGradient {
    /// Create a new NPG agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        config: NPGConfig,
    ) -> Result<Self> {
        let policy = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), continuous)?;
        let value_function = ValueNetwork::new(state_dim, 1, hidden_sizes)?;
        Ok(Self {
            policy,
            value_stepper: value_function.stepper(config.value_lr),
            value_function,
            config,
        })
    }

    /// One natural gradient step of the policy, for advantages of its own actions
    ///
    /// At most `fisher_batch_size` of the states, at regular distances, are used for the Fisher
    /// information. Returns the loss `-mean(A log π(a|s))` before the step.
    ///
    /// # Errors
    ///
    /// For parts of different length, and advantages that are not finite.
    pub fn update(
        &mut self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
        advantages: &ArrayView1<f32>,
    ) -> Result<f32> {
        let n = states.nrows();
        check_lengths(n, &[actions.nrows(), advantages.len()])?;
        if advantages.iter().any(|a| !a.is_finite()) {
            return Err(NeuralError::InvalidArgument(
                "The advantages must be finite".to_string(),
            ));
        }
        if n == 0 {
            return Ok(0.0);
        }
        let weights: Vec<f32> = advantages.iter().map(|a| a / n as f32).collect();
        let log_probs = self.policy.log_probs(states, actions)?;
        let loss = -log_probs
            .iter()
            .zip(&weights)
            .map(|(l, w)| l * w)
            .sum::<f32>();
        let gradient = self.policy.score_gradient(states, actions, &weights, 0.0)?;
        let used = self.config.fisher_batch_size.clamp(1, n);
        let rows: Vec<usize> = (0..used).map(|i| i * n / used).collect();
        let sample = states.select(Axis(0), &rows);
        let damping = self.config.fisher_damping;
        let (step, _) = stack::conjugate_gradient(
            |v| {
                let mut product = self.policy.fisher_product(&sample.view(), v)?;
                stack::add_scaled(&mut product, damping, v);
                Ok(product)
            },
            &gradient,
            self.config.cg_iterations,
            f64::from(self.config.cg_tolerance),
        )?;
        let mut params = self.policy.parameter_tensors();
        stack::add_scaled(&mut params, self.config.learning_rate, &step);
        self.policy.set_parameter_tensors(&params)?;
        Ok(loss)
    }

    /// One step of Adam for the value function; returns the mean squared error before it
    pub fn update_value(
        &mut self,
        states: &ArrayView2<f32>,
        returns: &ArrayView1<f32>,
    ) -> Result<f32> {
        self.value_function
            .fit_step(states, &returns.to_vec(), &mut self.value_stepper)
    }

    /// Estimate V(s)
    pub fn value(&self, state: &ArrayView1<f32>) -> Result<f32> {
        self.value_function.predict(state)
    }

    /// Compute GAE advantages
    pub fn compute_gae(&self, rewards: &[f32], values: &[f32], dones: &[bool]) -> Vec<f32> {
        let n = rewards.len();
        let mut advantages = vec![0.0f32; n];
        let mut gae = 0.0f32;
        for i in (0..n).rev() {
            let next_v = if i + 1 < n { values[i + 1] } else { 0.0 };
            let delta = rewards[i]
                + if dones[i] {
                    0.0
                } else {
                    self.config.gamma * next_v
                }
                - values[i];
            gae = delta
                + if dones[i] {
                    0.0
                } else {
                    self.config.gamma * self.config.lambda * gae
                };
            advantages[i] = gae;
        }
        advantages
    }

    /// Sample an action
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.policy.sample_action(state)
    }

    /// Compute policy loss from a batch
    pub fn compute_policy_loss(&self, batch: &ExperienceBatch) -> Result<f32> {
        let n = batch.states.nrows();
        let mut loss = 0.0f32;
        for i in 0..n {
            let s = batch.states.row(i);
            let a = batch.actions.row(i);
            let lp = self.policy.log_prob(&s, &a)?;
            loss -= lp * batch.rewards[i];
        }
        Ok(loss / n.max(1) as f32)
    }
}

// ── MAML ─────────────────────────────────────────────────────────────────────

/// MAML configuration
#[derive(Debug, Clone)]
pub struct MAMLConfig {
    /// Inner-loop learning rate (per task)
    pub inner_lr: f32,
    /// Outer-loop learning rate
    pub outer_lr: f32,
    /// Number of inner gradient steps per task
    pub n_inner_steps: usize,
    /// Number of tasks per outer update
    pub n_tasks: usize,
    /// Inner-loop batch size
    pub inner_batch_size: usize,
}

impl Default for MAMLConfig {
    fn default() -> Self {
        Self {
            inner_lr: 0.01,
            outer_lr: 3e-4,
            n_inner_steps: 5,
            n_tasks: 8,
            inner_batch_size: 32,
        }
    }
}

/// Model-Agnostic Meta-Learning (MAML) agent: the adaptation to a task
///
/// The training of the meta-policy itself needs new episodes of the adapted policies and is not
/// part of this type; for classifiers see
/// [`MetaContinualLearner`](crate::continual::MetaContinualLearner).
pub struct MAMLAgent {
    meta_policy: PolicyNetwork,
    config: MAMLConfig,
}

impl MAMLAgent {
    /// Create a new MAML agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        config: MAMLConfig,
    ) -> Result<Self> {
        let meta_policy = PolicyNetwork::new(state_dim, action_dim, hidden_sizes, continuous)?;
        Ok(Self {
            meta_policy,
            config,
        })
    }

    /// Act using the meta-policy (before task adaptation)
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.meta_policy.sample_action(state)
    }

    /// The policy after `n_inner_steps` steps with the rate `inner_lr` for a smaller loss
    /// `-mean(R log π(a|s))` on the support data; the meta-policy stays as it is
    pub fn adapt(&self, support_batch: &ExperienceBatch) -> Result<PolicyNetwork> {
        let n = support_batch.states.nrows();
        check_lengths(
            n,
            &[support_batch.actions.nrows(), support_batch.rewards.len()],
        )?;
        let weights: Vec<f32> = support_batch
            .rewards
            .iter()
            .map(|r| r / n.max(1) as f32)
            .collect();
        let mut policy = self.meta_policy.duplicate()?;
        if n > 0 {
            for _ in 0..self.config.n_inner_steps {
                let gradient = policy.score_gradient(
                    &support_batch.states.view(),
                    &support_batch.actions.view(),
                    &weights,
                    0.0,
                )?;
                let mut params = policy.parameter_tensors();
                stack::add_scaled(&mut params, self.config.inner_lr, &gradient);
                policy.set_parameter_tensors(&params)?;
            }
        }
        Ok(policy)
    }

    /// Adapt to the support data and return the loss of the adapted policy on them
    pub fn adapt_and_evaluate(&self, support_batch: &ExperienceBatch) -> Result<f32> {
        let n = support_batch.states.nrows();
        let log_probs = self
            .adapt(support_batch)?
            .log_probs(&support_batch.states.view(), &support_batch.actions.view())?;
        let gain: f32 = log_probs
            .iter()
            .zip(&support_batch.rewards)
            .map(|(l, r)| l * r)
            .sum();
        Ok(-gain / n.max(1) as f32)
    }

    /// Configuration accessor
    pub fn config(&self) -> &MAMLConfig {
        &self.config
    }
}

// ── Curiosity-driven agent ────────────────────────────────────────────────────

/// Configuration for the curiosity-driven agent
#[derive(Debug, Clone)]
pub struct CuriosityConfig {
    /// Scaling factor for intrinsic reward
    pub eta: f32,
    /// Forward/inverse loss mixing (β)
    pub beta: f32,
    /// Feature dimension
    pub feature_dim: usize,
    /// Hidden sizes for curiosity networks
    pub hidden_sizes: Vec<usize>,
}

impl Default for CuriosityConfig {
    fn default() -> Self {
        Self {
            eta: 0.01,
            beta: 0.2,
            feature_dim: 32,
            hidden_sizes: vec![64, 64],
        }
    }
}

/// Curiosity-driven agent combining intrinsic and extrinsic rewards
pub struct CuriosityDrivenAgent {
    policy: PolicyNetwork,
    value_fn: ValueNetwork,
    icm: ICM,
    curiosity_config: CuriosityConfig,
    curiosity_weight: f32,
}

impl CuriosityDrivenAgent {
    /// Create a new curiosity-driven agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        curiosity_config: CuriosityConfig,
        curiosity_weight: f32,
    ) -> Result<Self> {
        let policy = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), continuous)?;
        let value_fn = ValueNetwork::new(state_dim, 1, hidden_sizes)?;
        let icm = ICM::new(
            state_dim,
            action_dim,
            curiosity_config.feature_dim,
            curiosity_config.hidden_sizes.clone(),
            curiosity_config.eta,
            curiosity_config.beta,
        )?;
        Ok(Self {
            policy,
            value_fn,
            icm,
            curiosity_config,
            curiosity_weight,
        })
    }

    /// Select action
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.policy.sample_action(state)
    }

    /// Compute augmented reward = extrinsic + curiosity_weight × intrinsic
    pub fn augment_reward(
        &self,
        state: &ArrayView1<f32>,
        action: &ArrayView1<f32>,
        next_state: &ArrayView1<f32>,
        extrinsic_reward: f32,
    ) -> Result<f32> {
        let intrinsic = self
            .icm
            .compute_intrinsic_reward(state, action, next_state)?;
        Ok(extrinsic_reward + self.curiosity_weight * intrinsic)
    }

    /// Compute the combined training loss (policy + curiosity)
    pub fn compute_loss(
        &self,
        batch: &ExperienceBatch,
        next_states: &ArrayView2<f32>,
    ) -> Result<LossInfo> {
        let n = batch.states.nrows();
        let mut policy_loss = 0.0f32;
        let mut curiosity_loss = 0.0f32;

        for i in 0..n {
            let s = batch.states.row(i);
            let a = batch.actions.row(i);
            let ns = next_states.row(i);
            let lp = self.policy.log_prob(&s, &a)?;
            policy_loss -= lp * batch.rewards[i];
            curiosity_loss += self.icm.compute_loss(&s, &a, &ns)?;
        }
        policy_loss /= n.max(1) as f32;
        curiosity_loss /= n.max(1) as f32;
        let total = policy_loss + self.curiosity_weight * curiosity_loss;

        let mut metrics = HashMap::new();
        metrics.insert("curiosity_loss".to_string(), curiosity_loss);

        Ok(LossInfo {
            policy_loss: Some(policy_loss),
            value_loss: None,
            entropy_loss: None,
            total_loss: total,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reinforcement::ExperienceBatch;

    #[test]
    fn test_npg_config_default() {
        let config = NPGConfig::default();
        assert_eq!(config.cg_iterations, 10);
        assert!((config.gamma - 0.99).abs() < 1e-6);
    }

    #[test]
    fn test_npg_create_and_act() {
        let npg = NaturalPolicyGradient::new(4, 2, vec![8], false, NPGConfig::default())
            .expect("create ok");
        let state = Array1::zeros(4);
        let action = npg.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_npg_compute_gae() {
        let npg = NaturalPolicyGradient::new(4, 2, vec![8], false, NPGConfig::default())
            .expect("create ok");
        let rewards = vec![1.0f32; 5];
        let values = vec![0.5f32; 5];
        let dones = vec![false; 5];
        let advs = npg.compute_gae(&rewards, &values, &dones);
        assert_eq!(advs.len(), 5);
        for a in &advs {
            assert!(a.is_finite());
        }
    }

    #[test]
    fn test_maml_create_and_act() {
        let maml = MAMLAgent::new(4, 2, vec![8], false, MAMLConfig::default()).expect("create ok");
        let state = Array1::zeros(4);
        let action = maml.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_maml_adapt_evaluate() {
        let maml = MAMLAgent::new(4, 2, vec![8], false, MAMLConfig::default()).expect("create ok");
        let batch = ExperienceBatch {
            states: Array2::zeros((4, 4)),
            actions: Array2::from_shape_fn((4, 2), |(i, j)| if j == i % 2 { 1.0 } else { 0.0 }),
            rewards: Array1::ones(4),
            next_states: Array2::zeros((4, 4)),
            dones: Array1::from_elem(4, false),
            info: None,
        };
        let loss = maml.adapt_and_evaluate(&batch).expect("adapt ok");
        assert!(loss.is_finite());
    }

    #[test]
    fn test_curiosity_driven_agent_act() {
        let agent =
            CuriosityDrivenAgent::new(4, 2, vec![8], false, CuriosityConfig::default(), 0.1)
                .expect("create ok");
        let state = Array1::zeros(4);
        let action = agent.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_curiosity_augment_reward() {
        let agent =
            CuriosityDrivenAgent::new(4, 2, vec![8], false, CuriosityConfig::default(), 0.5)
                .expect("create ok");
        let state = Array1::zeros(4);
        let action = Array1::from_vec(vec![1.0, 0.0]);
        let next_state = Array1::ones(4);
        let augmented = agent
            .augment_reward(&state.view(), &action.view(), &next_state.view(), 1.0)
            .expect("augment ok");
        assert!(augmented.is_finite());
        assert!(augmented >= 1.0, "augmented reward must be ≥ extrinsic");
    }

    #[test]
    fn natural_gradient_learns() {
        let config = NPGConfig {
            learning_rate: 0.3,
            ..NPGConfig::default()
        };
        let mut npg = NaturalPolicyGradient::new(2, 2, vec![8], false, config).expect("NPG");
        let states = Array2::from_shape_fn((60, 2), |(i, j)| f32::from(u8::from(i % 2 == j)));
        let mut mean = 0.0;
        for _ in 0..100 {
            let mut actions = Array2::zeros((60, 2));
            for (state, mut action) in states.outer_iter().zip(actions.outer_iter_mut()) {
                action.assign(&npg.act(&state).expect("action"));
            }
            let rewards = (&states * &actions).sum_axis(Axis(1));
            mean = rewards.mean().unwrap_or(0.0);
            let values: Array1<f32> = states
                .outer_iter()
                .map(|s| npg.value(&s).expect("value"))
                .collect();
            let advantages = &rewards - &values;
            npg.update(&states.view(), &actions.view(), &advantages.view())
                .expect("update");
            npg.update_value(&states.view(), &rewards.view())
                .expect("value");
        }
        assert!(mean > 0.85, "{mean}");
    }

    #[test]
    fn adaptation_makes_the_loss_smaller() {
        let config = MAMLConfig {
            n_inner_steps: 0,
            inner_lr: 0.1,
            ..MAMLConfig::default()
        };
        let mut agent = MAMLAgent::new(2, 2, vec![8], false, config).expect("agent");
        let batch = ExperienceBatch {
            states: Array2::from_shape_fn((6, 2), |(i, j)| ((i + 2 * j) as f32).sin()),
            actions: Array2::from_shape_fn((6, 2), |(_, j)| j as f32),
            rewards: Array1::ones(6),
            next_states: Array2::zeros((6, 2)),
            dones: Array1::from_elem(6, true),
            info: None,
        };
        let before = agent.adapt_and_evaluate(&batch).expect("loss");
        agent.config.n_inner_steps = 20;
        let after = agent.adapt_and_evaluate(&batch).expect("loss");
        assert!(after < 0.7 * before, "{before} {after}");
        agent.config.n_inner_steps = 0;
        assert_eq!(before, agent.adapt_and_evaluate(&batch).expect("loss"));
    }
}
