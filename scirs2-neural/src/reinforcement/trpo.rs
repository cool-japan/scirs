//! Trust Region Policy Optimization (TRPO)
//!
//! An update of the policy `π` maximizes, for the advantages `A` of the actions of the old
//! policy `π₀`, the surrogate objective
//!
//! ```text
//! L = mean(π(a|s) / π₀(a|s) · A) + c · mean(H(π(·|s)))    with    mean KL(π₀ ‖ π) ≤ δ
//! ```
//!
//! to first order in `L` and second order in the divergence: conjugate gradients with products
//! of the Fisher information `F` solve `(F + damping) x = ∇L`, the step is `x` with the length
//! for which the quadratic model of the divergence is `δ`, and a backtracking line search halves
//! it until the true divergence and the true improvement are as required.
//!
//! # References
//!
//! - Schulman et al. (2015), "Trust Region Policy Optimization"
//! - Schulman et al. (2016), "High-Dimensional Continuous Control Using Generalized Advantage
//!   Estimation"

use crate::continual::stack::{self, Stepper};
use crate::error::{NeuralError, Result};
use crate::reinforcement::policy::PolicyNetwork;
use crate::reinforcement::value::ValueNetwork;
use oxicode::{config as oxicode_config, serde as oxicode_serde};
use scirs2_core::ndarray::prelude::*;
use serde::{Deserialize, Serialize};

/// TRPO configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TRPOConfig {
    /// Maximum KL divergence between old and new policy
    pub max_kl: f32,
    /// Fisher matrix damping coefficient
    pub damping: f32,
    /// Smallest accepted ratio of the improvement to the one that the gradient predicts
    pub accept_ratio: f32,
    /// Maximum line-search iterations; each one halves the step
    pub max_line_search_iter: usize,
    /// Conjugate-gradient iterations
    pub cg_iters: usize,
    /// Conjugate-gradient tolerance for the squared length of the residual
    pub cg_tol: f32,
    /// Value function update iterations per policy update
    pub vf_iters: usize,
    /// Value function learning rate (Adam)
    pub vf_lr: f32,
    /// GAE λ
    pub gae_lambda: f32,
    /// Discount factor γ
    pub gamma: f32,
    /// Entropy coefficient
    pub entropy_coef: f32,
}

impl Default for TRPOConfig {
    fn default() -> Self {
        Self {
            max_kl: 0.01,
            damping: 0.1,
            accept_ratio: 0.1,
            max_line_search_iter: 10,
            cg_iters: 10,
            cg_tol: 1e-8,
            vf_iters: 5,
            vf_lr: 1e-3,
            gae_lambda: 0.97,
            gamma: 0.99,
            entropy_coef: 0.0,
        }
    }
}

/// Trust Region Policy Optimization agent
pub struct TRPO {
    policy: PolicyNetwork,
    value_fn: ValueNetwork,
    value_stepper: Stepper,
    config: TRPOConfig,
}

/// Lengths of the parts of a batch must agree
pub(super) fn check_lengths(states: usize, others: &[usize]) -> Result<()> {
    if others.iter().any(|&n| n != states) {
        return Err(NeuralError::ShapeMismatch(format!(
            "A batch with {states} states has other parts of the lengths {others:?}"
        )));
    }
    Ok(())
}

impl TRPO {
    /// Create a new TRPO agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        config: TRPOConfig,
    ) -> Result<Self> {
        let policy = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), continuous)?;
        let value_fn = ValueNetwork::new(state_dim, 1, hidden_sizes)?;
        Ok(Self {
            policy,
            value_stepper: value_fn.stepper(config.vf_lr),
            value_fn,
            config,
        })
    }

    /// Sample an action from the current policy
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.policy.sample_action(state)
    }

    /// Estimate V(s)
    pub fn value(&self, state: &ArrayView1<f32>) -> Result<f32> {
        self.value_fn.predict(state)
    }

    /// Compute GAE advantages
    ///
    /// `next_value` is the value of the state after the last one.
    pub fn compute_gae(
        &self,
        rewards: &[f32],
        values: &[f32],
        dones: &[bool],
        next_value: f32,
    ) -> Vec<f32> {
        let n = rewards.len();
        let mut advantages = vec![0.0f32; n];
        let mut gae = 0.0f32;
        for i in (0..n).rev() {
            let next_val = if i + 1 < n { values[i + 1] } else { next_value };
            let delta = rewards[i]
                + if dones[i] {
                    0.0
                } else {
                    self.config.gamma * next_val
                }
                - values[i];
            gae = delta
                + if dones[i] {
                    0.0
                } else {
                    self.config.gamma * self.config.gae_lambda * gae
                };
            advantages[i] = gae;
        }
        advantages
    }

    /// Run one policy update step
    ///
    /// `actions` must come from the present policy, and `advantages` belong to them. Returns the
    /// loss `-L` after the step; if the line search finds no step that is good enough, the policy
    /// stays as it is.
    ///
    /// # Errors
    ///
    /// For parts of different length, actions of the wrong dimension, and advantages that are
    /// not finite.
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
        let entropy_coef = self.config.entropy_coef;
        let old_log_probs = self.policy.log_probs(states, actions)?;
        let old_outputs = self.policy.outputs(states)?;
        let old_log_std = self.policy.log_std.clone();
        let objective = |policy: &PolicyNetwork| -> Result<f32> {
            let ratios = policy.log_probs(states, actions)?;
            let gain: f32 = ratios
                .iter()
                .zip(&old_log_probs)
                .zip(advantages)
                .map(|((new, old), a)| (new - old).exp() * a)
                .sum();
            let entropy = if entropy_coef == 0.0 {
                0.0
            } else {
                policy.mean_entropy(&policy.outputs(states)?)
            };
            Ok(gain / n as f32 + entropy_coef * entropy)
        };
        let before = objective(&self.policy)?;

        let weights: Vec<f32> = advantages.iter().map(|a| a / n as f32).collect();
        let gradient = self
            .policy
            .score_gradient(states, actions, &weights, entropy_coef)?;
        let damping = self.config.damping;
        let (mut step, energy) = stack::conjugate_gradient(
            |v| {
                let mut product = self.policy.fisher_product(states, v)?;
                stack::add_scaled(&mut product, damping, v);
                Ok(product)
            },
            &gradient,
            self.config.cg_iters,
            f64::from(self.config.cg_tol),
        )?;
        if !energy.is_finite() || energy <= 0.0 {
            return Ok(-before);
        }
        let length = (2.0 * f64::from(self.config.max_kl) / energy).sqrt();
        for tensor in &mut step {
            *tensor *= length as f32;
        }
        let predicted = (length * energy) as f32;

        let old = self.policy.parameter_tensors();
        let mut share = 1.0f32;
        for _ in 0..self.config.max_line_search_iter {
            let mut params = old.clone();
            stack::add_scaled(&mut params, share, &step);
            self.policy.set_parameter_tensors(&params)?;
            let after = objective(&self.policy)?;
            let divergence =
                self.policy
                    .divergence_from(&old_outputs, old_log_std.as_ref(), states)?;
            let improvement = after - before;
            if divergence <= self.config.max_kl
                && improvement > 0.0
                && improvement >= self.config.accept_ratio * share * predicted
            {
                return Ok(-after);
            }
            share *= 0.5;
        }
        self.policy.set_parameter_tensors(&old)?;
        Ok(-before)
    }

    /// Fit the value function to observed returns with `vf_iters` steps
    ///
    /// Returns the mean squared error before the last step.
    pub fn update_value(
        &mut self,
        states: &ArrayView2<f32>,
        returns: &ArrayView1<f32>,
    ) -> Result<f32> {
        let targets = returns.to_vec();
        let mut loss = self.value_fn.squared_error(states, &targets)?.0;
        for _ in 0..self.config.vf_iters {
            loss = self
                .value_fn
                .fit_step(states, &targets, &mut self.value_stepper)?;
        }
        Ok(loss)
    }

    /// One iteration of the algorithm for consecutive steps of the present policy
    ///
    /// Computes the advantages by GAE, updates the policy, and fits the value function.
    /// `next_state` is the state after the last step. Returns the losses of the policy and of
    /// the value function.
    pub fn update_from_trajectory(
        &mut self,
        states: &ArrayView2<f32>,
        actions: &ArrayView2<f32>,
        rewards: &[f32],
        dones: &[bool],
        next_state: &ArrayView1<f32>,
    ) -> Result<(f32, f32)> {
        check_lengths(
            states.nrows(),
            &[actions.nrows(), rewards.len(), dones.len()],
        )?;
        if rewards.is_empty() {
            return Ok((0.0, 0.0));
        }
        let values = self.value_fn.predict_batch(states)?.to_vec();
        let advantages = self.compute_gae(rewards, &values, dones, self.value(next_state)?);
        let returns: Array1<f32> = advantages.iter().zip(&values).map(|(a, v)| a + v).collect();
        let policy_loss = self.update(states, actions, &Array1::from(advantages).view())?;
        let value_loss = self.update_value(states, &returns.view())?;
        Ok((policy_loss, value_loss))
    }

    /// Configuration accessor
    pub fn config(&self) -> &TRPOConfig {
        &self.config
    }

    /// Save TRPO model parameters to `path` using oxicode binary serialization.
    pub fn save(&self, path: &str) -> Result<()> {
        let snapshot = TrpoSnapshot {
            policy_params: self.policy.collect_params(),
            value_params: self.value_fn.collect_params(),
            config: self.config.clone(),
        };
        let cfg = oxicode_config::standard();
        let bytes = oxicode_serde::encode_to_vec(&snapshot, cfg)
            .map_err(|e| NeuralError::SerializationError(format!("TRPO save: {e}")))?;
        std::fs::write(path, &bytes)
            .map_err(|e| NeuralError::IOError(format!("TRPO save write: {e}")))
    }

    /// Restore TRPO model parameters from `path` produced by [`TRPO::save`].
    pub fn load(&mut self, path: &str) -> Result<()> {
        let bytes = std::fs::read(path)
            .map_err(|e| NeuralError::IOError(format!("TRPO load read: {e}")))?;
        let cfg = oxicode_config::standard();
        let (snapshot, _): (TrpoSnapshot, _) = oxicode_serde::decode_owned_from_slice(&bytes, cfg)
            .map_err(|e| NeuralError::DeserializationError(format!("TRPO load: {e}")))?;
        self.policy.restore_params(&snapshot.policy_params)?;
        self.value_fn.restore_params(&snapshot.value_params)?;
        self.config = snapshot.config;
        self.value_stepper = self.value_fn.stepper(self.config.vf_lr);
        Ok(())
    }
}

/// Serializable snapshot of TRPO model parameters.
#[derive(Serialize, Deserialize)]
struct TrpoSnapshot {
    policy_params: Vec<(Vec<f32>, Vec<usize>)>,
    value_params: Vec<(Vec<f32>, Vec<usize>)>,
    config: TRPOConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trpo_config_default() {
        let config = TRPOConfig::default();
        assert_eq!(config.cg_iters, 10);
        assert!((config.max_kl - 0.01).abs() < 1e-6);
    }

    #[test]
    fn test_trpo_create_and_act() {
        let trpo = TRPO::new(4, 2, vec![8], false, TRPOConfig::default()).expect("create ok");
        let state = Array1::zeros(4);
        let action = trpo.act(&state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_trpo_compute_gae() {
        let trpo = TRPO::new(4, 2, vec![8], false, TRPOConfig::default()).expect("create ok");
        let rewards = vec![1.0f32; 5];
        let values = vec![0.5f32; 5];
        let dones = vec![false; 5];
        let advs = trpo.compute_gae(&rewards, &values, &dones, 0.0);
        assert_eq!(advs.len(), 5);
        for a in &advs {
            assert!(a.is_finite());
        }
    }

    #[test]
    fn test_trpo_update() {
        let mut trpo = TRPO::new(4, 2, vec![8], false, TRPOConfig::default()).expect("create ok");
        let states = Array2::zeros((4, 4));
        let actions = Array2::from_shape_fn((4, 2), |(i, j)| if j == i % 2 { 1.0 } else { 0.0 });
        let advantages = Array1::ones(4);
        let loss = trpo
            .update(&states.view(), &actions.view(), &advantages.view())
            .expect("update ok");
        assert!(loss.is_finite());
    }

    #[test]
    fn test_trpo_save_load_round_trip() {
        let tmp = std::env::temp_dir().join("trpo_test_save_load.oxicode");
        let path = tmp.to_str().expect("valid temp path");

        // Discrete TRPO
        let trpo_orig =
            TRPO::new(4, 2, vec![8, 8], false, TRPOConfig::default()).expect("create trpo");

        let policy_before = trpo_orig.policy.collect_params();
        let value_before = trpo_orig.value_fn.collect_params();

        trpo_orig.save(path).expect("trpo save");

        let mut trpo_loaded =
            TRPO::new(4, 2, vec![8, 8], false, TRPOConfig::default()).expect("create trpo load");
        trpo_loaded.load(path).expect("trpo load");

        let policy_after = trpo_loaded.policy.collect_params();
        let value_after = trpo_loaded.value_fn.collect_params();

        assert_eq!(policy_before.len(), policy_after.len());
        for (orig, loaded) in policy_before.iter().zip(policy_after.iter()) {
            assert_eq!(orig.1, loaded.1, "policy param shape mismatch");
            for (&a, &b) in orig.0.iter().zip(loaded.0.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "policy param diff {} vs {} exceeds tolerance",
                    a,
                    b
                );
            }
        }
        assert_eq!(value_before.len(), value_after.len());
        for (orig, loaded) in value_before.iter().zip(value_after.iter()) {
            assert_eq!(orig.1, loaded.1, "value param shape mismatch");
            for (&a, &b) in orig.0.iter().zip(loaded.0.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "value param diff {} vs {} exceeds tolerance",
                    a,
                    b
                );
            }
        }

        // Config round-trips
        assert!((trpo_orig.config.max_kl - trpo_loaded.config.max_kl).abs() < 1e-10);

        let _ = std::fs::remove_file(path);
    }

    /// Contexts of two kinds; the right action depends on the kind
    fn contextual_batch(trpo: &TRPO, n: usize, continuous: bool) -> [Array2<f32>; 2] {
        let states = Array2::from_shape_fn((n, 2), |(i, j)| f32::from(u8::from(i % 2 == j)));
        let mut actions = Array2::zeros((n, if continuous { 1 } else { 2 }));
        for (state, mut action) in states.outer_iter().zip(actions.outer_iter_mut()) {
            action.assign(&trpo.act(&state).expect("action"));
        }
        [states, actions]
    }

    fn rewards(states: &Array2<f32>, actions: &Array2<f32>, continuous: bool) -> Array1<f32> {
        states
            .outer_iter()
            .zip(actions.outer_iter())
            .map(|(s, a)| {
                if continuous {
                    -(a[0] - (s[0] - s[1])).powi(2)
                } else {
                    s.dot(&a)
                }
            })
            .collect()
    }

    #[test]
    fn steps_stay_in_the_trust_region_and_improve() {
        for continuous in [false, true] {
            let config = TRPOConfig {
                damping: 1e-3,
                ..TRPOConfig::default()
            };
            let actions = if continuous { 1 } else { 2 };
            let mut trpo = TRPO::new(2, actions, vec![16], continuous, config).expect("TRPO");
            let [states, actions] = contextual_batch(&trpo, 400, continuous);
            let r = rewards(&states, &actions, continuous);
            let advantages = &r - r.mean().unwrap_or(0.0);
            let old = trpo.policy.duplicate().expect("copy");
            let before = old
                .log_probs(&states.view(), &actions.view())
                .expect("log-probs");
            let loss = trpo
                .update(&states.view(), &actions.view(), &advantages.view())
                .expect("update");
            let outputs = old.outputs(&states.view()).expect("outputs");
            let divergence = trpo
                .policy
                .divergence_from(&outputs, old.log_std.as_ref(), &states.view())
                .expect("divergence");
            // The step uses the trust region: the line search halves it once or twice at most.
            assert!(divergence <= 0.01 && divergence > 0.0005, "{divergence}");
            let after = trpo
                .policy
                .log_probs(&states.view(), &actions.view())
                .expect("log-probs");
            let gain: f32 = after
                .iter()
                .zip(&before)
                .zip(&advantages)
                .map(|((new, old), a)| (new - old).exp() * a / 400.0)
                .sum();
            assert!(gain > 0.0 && (gain + loss).abs() < 1e-4, "{gain} {loss}");
        }
    }

    #[test]
    fn trpo_learns() {
        for continuous in [false, true] {
            let actions = if continuous { 1 } else { 2 };
            let mut trpo =
                TRPO::new(2, actions, vec![16], continuous, TRPOConfig::default()).expect("TRPO");
            let mut first = None;
            let mut last = 0.0;
            for _ in 0..80 {
                let [states, actions] = contextual_batch(&trpo, 100, continuous);
                let r = rewards(&states, &actions, continuous);
                last = r.mean().unwrap_or(f32::NAN);
                first.get_or_insert(last);
                trpo.update_from_trajectory(
                    &states.view(),
                    &actions.view(),
                    &r.to_vec(),
                    &[true; 100],
                    &states.row(0),
                )
                .expect("update");
            }
            // The best rewards are 1 and 0, and the first ones about 0.5 and -2.
            let wanted = if continuous { -0.35 } else { 0.9 };
            assert!(last > wanted, "{first:?} {last}");
        }
    }

    #[test]
    fn the_value_function_learns_the_returns() {
        let config = TRPOConfig {
            vf_iters: 400,
            vf_lr: 1e-2,
            ..TRPOConfig::default()
        };
        let mut trpo = TRPO::new(2, 2, vec![16], false, config).expect("TRPO");
        let states = Array2::from_shape_fn((40, 2), |(i, j)| ((i + 9 * j) as f32).sin());
        let returns: Array1<f32> = states
            .outer_iter()
            .map(|s| 2.0 * s[0] - s[1] + 1.0)
            .collect();
        let loss = trpo
            .update_value(&states.view(), &returns.view())
            .expect("value");
        assert!(loss < 0.02, "{loss}");
        let value = trpo.value(&states.row(3)).expect("value");
        assert!((value - returns[3]).abs() < 0.5);
    }

    #[test]
    fn wrong_batches_are_refused() {
        let mut trpo = TRPO::new(2, 2, vec![4], false, TRPOConfig::default()).expect("TRPO");
        let (states, actions) = (Array2::ones((3, 2)), Array2::ones((3, 2)));
        let short = Array1::ones(2);
        assert!(trpo
            .update(&states.view(), &actions.view(), &short.view())
            .is_err());
        let nan = Array1::from_elem(3, f32::NAN);
        assert!(trpo
            .update(&states.view(), &actions.view(), &nan.view())
            .is_err());
    }
}
