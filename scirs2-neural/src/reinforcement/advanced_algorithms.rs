//! Advanced RL algorithms: TD3, Rainbow DQN, IMPALA, MADDPG

use crate::continual::stack::{self, Stepper};
use crate::error::{NeuralError, Result};
use crate::reinforcement::policy::PolicyNetwork;
use crate::reinforcement::replay_buffer::{PrioritizedReplayBuffer, ReplayBuffer};
use crate::reinforcement::value::{QNetwork, ValueNetwork};
use crate::reinforcement::{ExperienceBatch, LossInfo, RLAgent};
use scirs2_core::ndarray::concatenate;
use scirs2_core::ndarray::prelude::*;
use std::collections::HashMap;

// ── TD3 ──────────────────────────────────────────────────────────────────────

/// TD3 configuration
#[derive(Debug, Clone)]
pub struct TD3Config {
    pub actor_lr: f32,
    pub critic_lr: f32,
    pub gamma: f32,
    pub tau: f32,
    /// Standard deviation of the noise of the target actions, in units of the actions
    pub policy_noise: f32,
    /// Largest noise of the target actions
    pub noise_clip: f32,
    /// Updates of the critics for each one of the actor and the target networks
    pub policy_delay: usize,
    /// Standard deviation of the noise of [`TD3::select_action`]
    pub exploration_noise: f32,
    pub buffer_size: usize,
    pub batch_size: usize,
    /// Smallest action in every dimension; a single value stands for all
    pub action_low: Array1<f32>,
    /// Largest action in every dimension; a single value stands for all
    pub action_high: Array1<f32>,
}

impl Default for TD3Config {
    fn default() -> Self {
        Self {
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            gamma: 0.99,
            tau: 5e-3,
            policy_noise: 0.2,
            noise_clip: 0.5,
            policy_delay: 2,
            exploration_noise: 0.1,
            buffer_size: 1_000_000,
            batch_size: 256,
            action_low: Array1::from_vec(vec![-1.0]),
            action_high: Array1::from_vec(vec![1.0]),
        }
    }
}

/// Twin Delayed Deep Deterministic Policy Gradients (Fujimoto et al. 2018)
///
/// The action is `tanh` of the output of the actor, scaled to the limits. All networks are
/// trained with Adam.
pub struct TD3 {
    actor: PolicyNetwork,
    target_actor: PolicyNetwork,
    /// The critics, each with its target network and its optimizer
    critics: [(ValueNetwork, ValueNetwork, Stepper); 2],
    actor_stepper: Stepper,
    low: Array1<f32>,
    high: Array1<f32>,
    replay_buffer: ReplayBuffer,
    config: TD3Config,
    step_count: usize,
    rng_state: u64,
}

impl TD3 {
    /// Create a new TD3 agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        config: TD3Config,
    ) -> Result<Self> {
        let limits = |values: &Array1<f32>| {
            values
                .broadcast(action_dim)
                .map(|v| v.to_owned())
                .ok_or_else(|| {
                    NeuralError::InvalidArgument(format!(
                        "{} limits for {action_dim} dimensions of the actions",
                        values.len()
                    ))
                })
        };
        let (low, high) = (limits(&config.action_low)?, limits(&config.action_high)?);
        if !low.iter().zip(&high).all(|(low, high)| low < high) || config.policy_delay == 0 {
            return Err(NeuralError::InvalidArgument(
                "The lower limits must be below the upper ones, and policy_delay positive"
                    .to_string(),
            ));
        }
        let actor = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), true)?;
        let target_actor = actor.duplicate()?;
        // Critic takes (state, action) concatenated
        let critic = || -> Result<_> {
            let critic = ValueNetwork::new(state_dim + action_dim, 1, hidden_sizes.clone())?;
            let target = critic.duplicate()?;
            let stepper = critic.stepper(config.critic_lr);
            Ok((critic, target, stepper))
        };
        let critics = [critic()?, critic()?];
        let buffer_size = config.buffer_size;
        Ok(Self {
            actor_stepper: Stepper::adam(config.actor_lr, &actor.parameter_tensors()),
            actor,
            target_actor,
            critics,
            low,
            high,
            replay_buffer: ReplayBuffer::new(buffer_size),
            config,
            step_count: 0,
            rng_state: 0xcafe_1234_beef_5678,
        })
    }

    fn gauss_noise(&mut self) -> f32 {
        // Box-Muller from xorshift64
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        let u1 = (self.rng_state >> 33) as f32 / u32::MAX as f32;
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        let u2 = (self.rng_state >> 33) as f32 / u32::MAX as f32;
        (-2.0 * u1.max(1e-10).ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    /// Scale values between -1 and 1 to the limits
    fn to_limits(&self, mut squashed: Array2<f32>) -> Array2<f32> {
        for mut row in squashed.outer_iter_mut() {
            for ((a, low), high) in row.iter_mut().zip(&self.low).zip(&self.high) {
                *a = 0.5 * (low + high) + 0.5 * (high - low) * *a;
            }
        }
        squashed
    }

    /// Actions of a policy without noise
    fn actions(&self, policy: &PolicyNetwork, states: &ArrayView2<f32>) -> Result<Array2<f32>> {
        Ok(self.to_limits(policy.outputs(states)?.mapv(f32::tanh)))
    }

    /// Select the action of the policy without noise
    pub fn best_action(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let states = state.insert_axis(Axis(0));
        Ok(self.actions(&self.actor, &states)?.row(0).to_owned())
    }

    /// Select action with exploration noise
    pub fn select_action(&mut self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let mut action = self.best_action(state)?;
        for (i, a) in action.iter_mut().enumerate() {
            let noise = self.gauss_noise() * self.config.exploration_noise;
            *a = (*a + noise).clamp(self.low[i], self.high[i]);
        }
        Ok(action)
    }

    /// Store experience
    pub fn store(
        &mut self,
        s: Array1<f32>,
        a: Array1<f32>,
        r: f32,
        ns: Array1<f32>,
        d: bool,
    ) -> Result<()> {
        self.replay_buffer.add(s, a, r, ns, d)
    }

    /// Train from the replay buffer: one step for the critics, and for the actor and the target
    /// networks after every `policy_delay` of them
    ///
    /// Without enough stored experiences for a batch, nothing happens, and there are no losses.
    pub fn update(&mut self) -> Result<LossInfo> {
        if self.replay_buffer.len() < self.config.batch_size {
            return Ok(LossInfo {
                policy_loss: None,
                value_loss: None,
                entropy_loss: None,
                total_loss: 0.0,
                metrics: HashMap::new(),
            });
        }
        let batch = self.replay_buffer.sample(self.config.batch_size)?;
        let n = batch.states.nrows();
        let join = |states: &Array2<f32>, actions: &Array2<f32>| {
            concatenate(Axis(1), &[states.view(), actions.view()])
                .map_err(|e| NeuralError::ShapeMismatch(format!("States and actions: {e}")))
        };

        let mut next_actions = self.actions(&self.target_actor, &batch.next_states.view())?;
        let (std, limit) = (self.config.policy_noise, self.config.noise_clip);
        for mut row in next_actions.outer_iter_mut() {
            for (i, a) in row.iter_mut().enumerate() {
                let noise = (self.gauss_noise() * std).clamp(-limit, limit);
                *a = (*a + noise).clamp(self.low[i], self.high[i]);
            }
        }
        let next = join(&batch.next_states, &next_actions)?;
        let next_1 = self.critics[0].1.predict_batch(&next.view())?;
        let next_2 = self.critics[1].1.predict_batch(&next.view())?;
        let targets: Vec<f32> = (0..n)
            .map(|i| {
                let future = if batch.dones[i] {
                    0.0
                } else {
                    next_1[i].min(next_2[i])
                };
                batch.rewards[i] + self.config.gamma * future
            })
            .collect();
        let inputs = join(&batch.states, &batch.actions)?;
        let mut critic_loss = 0.0;
        for (critic, _, stepper) in &mut self.critics {
            critic_loss += critic.fit_step(&inputs.view(), &targets, stepper)?;
        }

        // Policy loss (delayed updates)
        self.step_count += 1;
        let policy_loss = if self.step_count.is_multiple_of(self.config.policy_delay) {
            let squashed = self.actor.outputs(&batch.states.view())?.mapv(f32::tanh);
            let inputs = join(&batch.states, &self.to_limits(squashed.clone()))?;
            let (values, slopes) = self.critics[0].0.input_gradient(&inputs.view())?;
            // Gradient of -mean(Q) for the outputs of the actor
            let first = batch.states.ncols();
            let grad = Array2::from_shape_fn(squashed.raw_dim(), |(i, j)| {
                let scale = 0.5 * (self.high[j] - self.low[j]);
                let slope = 1.0 - squashed[[i, j]] * squashed[[i, j]];
                -slopes[[i, first + j]] * scale * slope / n as f32
            });
            let gradients = self.actor.output_gradient(&batch.states.view(), grad)?;
            let mut params = self.actor.parameter_tensors();
            self.actor_stepper.step(&mut params, &gradients);
            self.actor.set_parameter_tensors(&params)?;

            let tau = self.config.tau;
            let target = stack::mix(&self.target_actor.parameter_tensors(), &params, tau);
            self.target_actor.set_parameter_tensors(&target)?;
            for (critic, target, _) in &mut self.critics {
                target.follow(critic, tau)?;
            }
            Some(-values.iter().sum::<f32>() / n as f32)
        } else {
            None
        };

        let total = critic_loss + policy_loss.unwrap_or(0.0);
        let mut metrics = HashMap::new();
        metrics.insert("critic_loss".to_string(), critic_loss);

        Ok(LossInfo {
            policy_loss,
            value_loss: Some(critic_loss),
            entropy_loss: None,
            total_loss: total,
            metrics,
        })
    }

    /// Configuration accessor
    pub fn config(&self) -> &TD3Config {
        &self.config
    }
}

// ── Rainbow DQN ───────────────────────────────────────────────────────────────

/// Rainbow DQN configuration
#[derive(Debug, Clone)]
pub struct RainbowConfig {
    pub gamma: f32,
    pub n_atoms: usize,
    pub v_min: f32,
    pub v_max: f32,
    pub n_step: usize,
    pub per_alpha: f32,
    pub per_beta0: f32,
    pub buffer_size: usize,
    pub batch_size: usize,
    pub target_update_freq: usize,
    pub noisy_std: f32,
}

impl Default for RainbowConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            n_atoms: 51,
            v_min: -10.0,
            v_max: 10.0,
            n_step: 3,
            per_alpha: 0.6,
            per_beta0: 0.4,
            buffer_size: 1_000_000,
            batch_size: 32,
            target_update_freq: 8000,
            noisy_std: 0.5,
        }
    }
}

/// The networks and the buffer of Rainbow DQN (Hessel et al. 2018), without its training
///
/// Rainbow needs distributions of the values and noisy layers, which [`QNetwork`] does not have,
/// so [`update`](Self::update) is an error. [`DoubleDQN`](crate::reinforcement::value::DoubleDQN)
/// can be trained.
pub struct RainbowDQN {
    online_net: QNetwork,
    per_buffer: PrioritizedReplayBuffer,
}

impl RainbowDQN {
    /// Create a new Rainbow DQN agent
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        config: RainbowConfig,
    ) -> Result<Self> {
        let online_net = QNetwork::new(state_dim, action_dim, hidden_sizes, true)?;
        let buffer =
            PrioritizedReplayBuffer::new(config.buffer_size, config.per_alpha, config.per_beta0);
        Ok(Self {
            online_net,
            per_buffer: buffer,
        })
    }

    /// Select a greedy action
    pub fn select_action(&self, state: &ArrayView1<f32>) -> Result<usize> {
        let q = self.online_net.predict(state)?;
        Ok(q.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).expect("non-NaN"))
            .map(|(i, _)| i)
            .unwrap_or(0))
    }

    /// Store an experience
    pub fn store(
        &mut self,
        s: Array1<f32>,
        a: Array1<f32>,
        r: f32,
        ns: Array1<f32>,
        d: bool,
    ) -> Result<()> {
        self.per_buffer.add(s, a, r, ns, d)
    }

    /// Not implemented
    ///
    /// # Errors
    ///
    /// Always `NotImplementedError`.
    pub fn update(&mut self) -> Result<LossInfo> {
        Err(NeuralError::NotImplementedError(
            "Rainbow needs distributional and noisy Q-networks, which do not exist here: \
             use DoubleDQN"
                .to_string(),
        ))
    }
}

// ── IMPALA ────────────────────────────────────────────────────────────────────

/// IMPALA configuration
#[derive(Debug, Clone)]
pub struct IMPALAConfig {
    pub learning_rate: f32,
    pub gamma: f32,
    pub rho_bar: f32,
    pub c_bar: f32,
    pub entropy_coef: f32,
    pub n_workers: usize,
}

impl Default for IMPALAConfig {
    fn default() -> Self {
        Self {
            learning_rate: 6e-4,
            gamma: 0.99,
            rho_bar: 1.0,
            c_bar: 1.0,
            entropy_coef: 0.01,
            n_workers: 4,
        }
    }
}

/// Policy, value function and V-trace targets of IMPALA (Espeholt et al. 2018)
pub struct IMPALA {
    policy: PolicyNetwork,
    value_fn: ValueNetwork,
    config: IMPALAConfig,
}

impl IMPALA {
    /// Create a new IMPALA learner
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        continuous: bool,
        config: IMPALAConfig,
    ) -> Result<Self> {
        let policy = PolicyNetwork::new(state_dim, action_dim, hidden_sizes.clone(), continuous)?;
        let value_fn = ValueNetwork::new(state_dim, 1, hidden_sizes)?;
        Ok(Self {
            policy,
            value_fn,
            config,
        })
    }

    /// Compute V-trace targets from a trajectory
    ///
    /// These are `v_t = V_t + δ_t + γ c_t (v_{t+1} - V_{t+1})` with the clipped ratios `ρ` and
    /// `c` of the probabilities and `δ_t = ρ_t (r_t + γ V_{t+1} - V_t)` (equation 1 of the
    /// paper). After the last step, `V_{t+1}` is one more entry of `values`; without it, and if
    /// the episode is not done, the last target is the value itself.
    ///
    /// # Panics
    ///
    /// Panics if one of the other slices is shorter than `rewards`.
    pub fn compute_vtrace_targets(
        &self,
        rewards: &[f32],
        values: &[f32],
        log_probs: &[f32],
        behaviour_log_probs: &[f32],
        dones: &[bool],
    ) -> Vec<f32> {
        let gamma = self.config.gamma;
        let mut targets = vec![0.0f32; rewards.len()];
        // v_{t+1} - V_{t+1}
        let mut correction = 0.0;
        for t in (0..rewards.len()).rev() {
            let next = if dones[t] {
                correction = 0.0;
                Some(0.0)
            } else {
                values.get(t + 1).copied()
            };
            let change = next.map_or(0.0, |next| {
                let ratio = (log_probs[t] - behaviour_log_probs[t]).exp();
                let delta =
                    ratio.min(self.config.rho_bar) * (rewards[t] + gamma * next - values[t]);
                delta + gamma * ratio.min(self.config.c_bar) * correction
            });
            targets[t] = values[t] + change;
            correction = change;
        }
        targets
    }

    /// Act
    pub fn act(&self, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        self.policy.sample_action(state)
    }

    /// Number of worker threads
    pub fn n_workers(&self) -> usize {
        self.config.n_workers
    }
}

// ── MADDPG ────────────────────────────────────────────────────────────────────

/// MADDPG configuration
#[derive(Debug, Clone)]
pub struct MADDPGConfig {
    pub n_agents: usize,
    pub state_dim: usize,
    pub action_dim: usize,
    pub hidden_sizes: Vec<usize>,
    pub actor_lr: f32,
    pub critic_lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub buffer_size: usize,
    pub batch_size: usize,
}

impl Default for MADDPGConfig {
    fn default() -> Self {
        Self {
            n_agents: 2,
            state_dim: 4,
            action_dim: 2,
            hidden_sizes: vec![64, 64],
            actor_lr: 1e-3,
            critic_lr: 1e-3,
            gamma: 0.95,
            tau: 0.01,
            buffer_size: 100_000,
            batch_size: 128,
        }
    }
}

/// The networks of Multi-Agent DDPG (Lowe et al. 2017), without its training
pub struct MADDPG {
    agents: Vec<PolicyNetwork>,
    critics: Vec<ValueNetwork>,
    replay_buffers: Vec<ReplayBuffer>,
    config: MADDPGConfig,
}

impl MADDPG {
    /// Create a new MADDPG multi-agent system
    pub fn new(config: MADDPGConfig) -> Result<Self> {
        let n = config.n_agents;
        let mut agents = Vec::with_capacity(n);
        let mut critics = Vec::with_capacity(n);
        let mut replay_buffers = Vec::with_capacity(n);
        for _ in 0..n {
            agents.push(PolicyNetwork::new(
                config.state_dim,
                config.action_dim,
                config.hidden_sizes.clone(),
                true,
            )?);
            // Centralised critic: observes all agents' states and actions
            critics.push(ValueNetwork::new(
                config.state_dim * n + config.action_dim * n,
                1,
                config.hidden_sizes.clone(),
            )?);
            replay_buffers.push(ReplayBuffer::new(config.buffer_size));
        }
        Ok(Self {
            agents,
            critics,
            replay_buffers,
            config,
        })
    }

    /// Act for agent `agent_idx`
    pub fn act(&self, agent_idx: usize, state: &ArrayView1<f32>) -> Result<Array1<f32>> {
        let agent = self.agents.get(agent_idx).ok_or_else(|| {
            NeuralError::InvalidArgument(format!("Agent {agent_idx} of {}", self.agents.len()))
        })?;
        agent.sample_action(state)
    }

    /// Number of agents
    pub fn n_agents(&self) -> usize {
        self.config.n_agents
    }
}

/// Dueling Q-network; the noise is for the caller to add, as the layers have none
pub struct EnhancedQNetwork {
    inner: QNetwork,
    noisy_std: f32,
}

impl EnhancedQNetwork {
    /// Create an enhanced Q-network
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_sizes: Vec<usize>,
        noisy_std: f32,
    ) -> Result<Self> {
        let inner = QNetwork::new(state_dim, action_dim, hidden_sizes, true)?;
        Ok(Self { inner, noisy_std })
    }

    /// Q-values for a batch of states
    pub fn forward(&self, states: &ArrayView2<f32>) -> Result<Array2<f32>> {
        self.inner.forward(states)
    }

    /// Noisy standard deviation
    pub fn noisy_std(&self) -> f32 {
        self.noisy_std
    }
}

/// Exploration strategy enum
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExplorationStrategy {
    Greedy,
    EpsilonGreedy,
    Boltzmann,
    NoisyNetwork,
    UCB,
}

/// Exploration strategy type (alias for compatibility)
pub type ExplorationStrategyType = ExplorationStrategy;

/// Configuration for exploration behaviour
#[derive(Debug, Clone)]
pub struct ExplorationConfig {
    pub strategy: ExplorationStrategy,
    pub epsilon: f32,
    pub epsilon_final: f32,
    pub epsilon_decay_steps: usize,
    pub temperature: f32,
    pub ucb_c: f32,
}

impl Default for ExplorationConfig {
    fn default() -> Self {
        Self {
            strategy: ExplorationStrategy::EpsilonGreedy,
            epsilon: 1.0,
            epsilon_final: 0.05,
            epsilon_decay_steps: 100_000,
            temperature: 1.0,
            ucb_c: 2.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_td3_config_default() {
        let config = TD3Config::default();
        assert!((config.gamma - 0.99).abs() < 1e-6);
        assert_eq!(config.policy_delay, 2);
    }

    #[test]
    fn test_td3_create_and_select_action() {
        let mut td3 = TD3::new(4, 2, vec![8], TD3Config::default()).expect("create ok");
        let state = Array1::zeros(4);
        let action = td3.select_action(&state.view()).expect("action ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_td3_store_and_update() {
        let mut td3 = TD3::new(
            4,
            2,
            vec![8],
            TD3Config {
                batch_size: 4,
                ..TD3Config::default()
            },
        )
        .expect("create ok");
        for _ in 0..10 {
            td3.store(
                Array1::zeros(4),
                Array1::zeros(2),
                1.0,
                Array1::zeros(4),
                false,
            )
            .expect("store ok");
        }
        let info = td3.update().expect("update ok");
        assert!(info.total_loss.is_finite());
    }

    #[test]
    fn test_rainbow_create() {
        let config = RainbowConfig {
            batch_size: 4,
            ..RainbowConfig::default()
        };
        let rainbow = RainbowDQN::new(4, 2, vec![8], config).expect("create ok");
        let state = Array1::zeros(4);
        let action = rainbow.select_action(&state.view()).expect("action ok");
        assert!(action < 2);
    }

    #[test]
    fn test_impala_vtrace() {
        let config = IMPALAConfig::default();
        let impala = IMPALA::new(4, 2, vec![8], false, config).expect("create ok");
        let rewards = vec![1.0f32; 5];
        let values = vec![0.5f32; 5];
        let log_probs = vec![-0.5f32; 5];
        let beh_log_probs = vec![-0.6f32; 5];
        let dones = vec![false; 5];
        let targets =
            impala.compute_vtrace_targets(&rewards, &values, &log_probs, &beh_log_probs, &dones);
        assert_eq!(targets.len(), 5);
        for t in &targets {
            assert!(t.is_finite());
        }
    }

    #[test]
    fn test_maddpg_create_and_act() {
        let config = MADDPGConfig {
            n_agents: 2,
            state_dim: 4,
            action_dim: 2,
            hidden_sizes: vec![8],
            ..MADDPGConfig::default()
        };
        let maddpg = MADDPG::new(config).expect("create ok");
        assert_eq!(maddpg.n_agents(), 2);
        let state = Array1::zeros(4);
        let action = maddpg.act(0, &state.view()).expect("act ok");
        assert_eq!(action.len(), 2);
    }

    #[test]
    fn test_exploration_config_default() {
        let config = ExplorationConfig::default();
        assert_eq!(config.strategy, ExplorationStrategy::EpsilonGreedy);
        assert!((config.epsilon - 1.0).abs() < 1e-6);
    }

    #[test]
    fn td3_learns() {
        let config = TD3Config {
            actor_lr: 1e-3,
            critic_lr: 3e-3,
            batch_size: 80,
            tau: 0.05,
            action_low: array![0.0, -4.0],
            action_high: array![2.0, 4.0],
            ..TD3Config::default()
        };
        let mut td3 = TD3::new(1, 2, vec![32], config).expect("TD3");
        let fixed = stack::fixed_like(&td3.actor.parameter_tensors(), 0.2);
        td3.actor.set_parameter_tensors(&fixed).expect("set");
        td3.target_actor = td3.actor.duplicate().expect("copy");
        for (critic, target, _) in &mut td3.critics {
            critic.fix(0.5);
            *target = critic.duplicate().expect("copy");
        }
        // One step with the best action (1.5, -2)
        let reward = |a: f32, b: f32| -(a - 1.5).powi(2) - 0.25 * (b + 2.0).powi(2);
        for i in 0..400 {
            let action = array![(i % 20) as f32 / 9.5, (i / 20) as f32 / 2.375 - 4.0];
            let r = reward(action[0], action[1]);
            td3.store(array![1.0], action, r, array![1.0], true)
                .expect("store");
        }
        let mut policy_losses = 0;
        for _ in 0..2500 {
            let info = td3.update().expect("update");
            policy_losses += usize::from(info.policy_loss.is_some());
        }
        assert_eq!(policy_losses, 1250);
        let action = td3.best_action(&array![1.0f32].view()).expect("action");
        // The mean reward of random actions is -2.9, and the best one 0.
        let found = reward(action[0], action[1]);
        // The actor follows the critic, whose maximum is only near the one of the reward.
        let q = |a: f32, b: f32| {
            let value = td3.critics[0].0.predict(&array![1.0f32, a, b].view());
            value.expect("value")
        };
        let best = (0..=40 * 41)
            .map(|k| q((k % 41) as f32 / 20.0, (k / 41) as f32 / 5.0 - 4.0))
            .fold(f32::MIN, f32::max);
        let gap = best - q(action[0], action[1]);
        assert!(found > -0.25 && gap < 0.1, "{action} {found} {gap}");
        let noisy = td3.select_action(&array![1.0f32].view()).expect("action");
        assert!(noisy != action && noisy[0] <= 2.0);

        let wrong = TD3Config {
            action_low: array![-1.0, -1.0, -1.0],
            ..TD3Config::default()
        };
        assert!(TD3::new(1, 2, vec![4], wrong).is_err());
    }

    #[test]
    fn td3_bootstraps_from_the_targets() {
        let config = TD3Config {
            critic_lr: 1e-2,
            batch_size: 16,
            tau: 0.1,
            gamma: 0.5,
            ..TD3Config::default()
        };
        let mut td3 = TD3::new(1, 1, vec![16], config).expect("TD3");
        for i in 0..64 {
            let action = array![i as f32 / 32.0 - 1.0];
            td3.store(array![1.0], action, 1.0, array![1.0], false)
                .expect("store");
        }
        for _ in 0..1500 {
            td3.update().expect("update");
        }
        // 1 + 0.5 + 0.25 + ...
        let (q, _, _) = &td3.critics[0];
        let value = q.predict(&array![1.0f32, 0.2].view()).expect("value");
        assert!((value - 2.0).abs() < 0.15, "{value}");
    }

    #[test]
    fn rainbow_does_not_invent_losses() {
        let mut rainbow = RainbowDQN::new(4, 2, vec![8], RainbowConfig::default()).expect("nets");
        assert!(rainbow.update().is_err());
    }

    #[test]
    fn vtrace_targets() {
        let config = IMPALAConfig {
            gamma: 0.5,
            ..IMPALAConfig::default()
        };
        let impala = IMPALA::new(4, 2, vec![8], false, config).expect("IMPALA");
        let targets = |values: &[f32], ratios: [f32; 3], dones: [bool; 3]| {
            let log_probs = ratios.map(f32::ln);
            impala.compute_vtrace_targets(&[1.0, 2.0, 3.0], values, &log_probs, &[0.0; 3], &dones)
        };
        let close = |a: &[f32], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        let values = [0.5f32, 1.0, -1.0, 4.0];
        // For the own policy these are the discounted sums with the value at the end.
        let found = targets(&values, [1.0; 3], [false; 3]);
        assert!(close(&found, [3.25, 4.5, 5.0]), "{found:?}");
        // Ratios 2 (clipped to 1), 0.5 and 0.25, and the end of an episode after the second step
        let found = targets(&values, [2.0, 0.5, 0.25], [false, true, false]);
        assert!(close(&found, [1.75, 1.5, 0.5]), "{found:?}");
        // 1 + 0.5 * 2 + 0.25 * -1 and 2 + 0.5 * -1
        let found = targets(&values[..3], [1.0; 3], [false; 3]);
        assert!(close(&found, [1.75, 1.5, -1.0]), "{found:?}");
    }
}
