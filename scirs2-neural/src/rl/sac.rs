//! Soft Actor-Critic (SAC) — off-policy maximum-entropy RL algorithm.
//!
//! Implements the variant from Haarnoja et al. 2018 (v2) with:
//! - Dual soft Q-functions; the smaller value is used in the targets and for the policy
//! - Target Q-networks, which start as copies and follow via Polyak averaging
//! - Entropy temperature `α`, fixed or tuned for a target entropy
//! - Squashed Gaussian policy (tanh transform of a Gaussian), trained through the
//!   reparameterization `a = tanh(μ(s) + σ(s) ε)`
//!
//! All parameters are trained with Adam.
//!
//! # References
//! Haarnoja, T., Zhou, A., Hartikainen, K., Tucker, G., Ha, S., Tan, J., ... & Levine, S. (2018).
//! *Soft Actor-Critic Algorithms and Applications*. arXiv:1812.05905.

use crate::rl::environments::Environment;
use crate::rl::replay_buffer::{ReplayBuffer, Transition, XorShift64};
use scirs2_core::ndarray::{Array1, Array2, Axis};

// ──────────────────────────────────────────────────────────────────────────────
// Configuration
// ──────────────────────────────────────────────────────────────────────────────

/// Hyper-parameters for [`SAC`].
#[derive(Debug, Clone)]
pub struct SACConfig {
    /// Replay buffer capacity (default 1_000_000).
    pub buffer_size: usize,
    /// Mini-batch size for each gradient step (default 256).
    pub batch_size: usize,
    /// Number of gradient steps per environment step (default 1).
    pub gradient_steps: usize,
    /// Minimum number of transitions before training begins (default 1_000).
    pub learning_starts: usize,
    /// Discount factor γ (default 0.99).
    pub gamma: f64,
    /// Polyak averaging coefficient τ for target-network updates (default 0.005).
    pub tau: f64,
    /// Entropy temperature α, or its initial value when `auto_alpha = true` (default 0.2).
    pub alpha: f64,
    /// Whether to automatically tune α (default `true`).
    pub auto_alpha: bool,
    /// Target entropy for auto-α (default `-act_dim`).
    pub target_entropy: Option<f64>,
    /// Actor learning rate (default 3e-4).
    pub actor_lr: f64,
    /// Critic learning rate (default 3e-4).
    pub critic_lr: f64,
    /// Alpha (temperature) learning rate (default 3e-4).
    pub alpha_lr: f64,
    /// Hidden layer widths (default [256, 256]).
    pub hidden_dims: Vec<usize>,
    /// Log-std bounds for the squashed Gaussian policy.
    pub log_std_min: f64,
    pub log_std_max: f64,
}

impl Default for SACConfig {
    fn default() -> Self {
        Self {
            buffer_size: 1_000_000,
            batch_size: 256,
            gradient_steps: 1,
            learning_starts: 1_000,
            gamma: 0.99,
            tau: 0.005,
            alpha: 0.2,
            auto_alpha: true,
            target_entropy: None, // set to -act_dim at construction time
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            alpha_lr: 3e-4,
            hidden_dims: vec![256, 256],
            log_std_min: -20.0,
            log_std_max: 2.0,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Training info
// ──────────────────────────────────────────────────────────────────────────────

/// Diagnostic statistics returned by [`SAC::train_step`].
#[derive(Debug, Clone, Default)]
pub struct SACInfo {
    /// Mean critic loss (average of critic1 and critic2).
    pub critic_loss: f64,
    /// Actor loss `E[α log π(a|s) - Q(s, a)]`.
    pub actor_loss: f64,
    /// Current entropy temperature α.
    pub alpha: f64,
    /// Alpha loss `E[-α (log π(a|s) + target entropy)]` (0 when `auto_alpha = false`).
    pub alpha_loss: f64,
    /// Estimate of the entropy of the policy, `-E[log π(a|s)]`.
    pub entropy: f64,
}

/// Rate of decay, first moment
const BETA1: f64 = 0.9;
/// Rate of decay, second moment
const BETA2: f64 = 0.999;

/// Moments of one parameter tensor for Adam (Kingma and Ba, 2015)
#[derive(Debug, Clone)]
struct Moments<D: scirs2_core::ndarray::Dimension> {
    first: scirs2_core::ndarray::Array<f64, D>,
    second: scirs2_core::ndarray::Array<f64, D>,
}

impl<D: scirs2_core::ndarray::Dimension> Moments<D> {
    fn like(tensor: &scirs2_core::ndarray::Array<f64, D>) -> Self {
        Self {
            first: scirs2_core::ndarray::Array::zeros(tensor.raw_dim()),
            second: scirs2_core::ndarray::Array::zeros(tensor.raw_dim()),
        }
    }

    /// Step number `step`, counted from one
    fn apply(
        &mut self,
        tensor: &mut scirs2_core::ndarray::Array<f64, D>,
        gradient: &scirs2_core::ndarray::Array<f64, D>,
        lr: f64,
        step: i32,
    ) {
        let (c1, c2) = (1.0 - BETA1.powi(step), 1.0 - BETA2.powi(step));
        let moments = self.first.iter_mut().zip(self.second.iter_mut());
        for ((p, g), (m, v)) in tensor.iter_mut().zip(gradient).zip(moments) {
            *m = BETA1 * *m + (1.0 - BETA1) * g;
            *v = BETA2 * *v + (1.0 - BETA2) * g * g;
            *p -= lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
        }
    }
}

// Type alias for the complex return type of Mlp::forward_cache.
type MlpForwardCache = (Array2<f64>, Vec<(Array2<f64>, Array2<f64>)>);

// ──────────────────────────────────────────────────────────────────────────────
// Minimal Mlp (re-uses same construction as ppo.rs but in this file for independence)
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct Linear {
    w: Array2<f64>,
    b: Array1<f64>,
    w_moments: Moments<scirs2_core::ndarray::Ix2>,
    b_moments: Moments<scirs2_core::ndarray::Ix1>,
}

impl Linear {
    fn new(in_d: usize, out_d: usize, rng: &mut XorShift64) -> Self {
        let scale = (2.0 / in_d as f64).sqrt();
        let w = Array2::from_shape_fn((in_d, out_d), |_| {
            let u1 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 + 1e-20;
            let u2 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let n = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            n * scale
        });
        let b = Array1::zeros(out_d);
        Self {
            w_moments: Moments::like(&w),
            b_moments: Moments::like(&b),
            w,
            b,
        }
    }

    fn forward(&self, x: &Array2<f64>) -> Array2<f64> {
        x.dot(&self.w) + &self.b
    }

    fn backward(
        &self,
        x: &Array2<f64>,
        g: &Array2<f64>,
    ) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
        (x.t().dot(g), g.sum_axis(Axis(0)), g.dot(&self.w.t()))
    }

    fn apply(&mut self, gw: &Array2<f64>, gb: &Array1<f64>, lr: f64, step: i32) {
        self.w_moments.apply(&mut self.w, gw, lr, step);
        self.b_moments.apply(&mut self.b, gb, lr, step);
    }

    /// Polyak average: self ← τ·other + (1-τ)·self.
    fn polyak_update(&mut self, other: &Linear, tau: f64) {
        self.w = self.w.mapv(|v| v * (1.0 - tau)) + other.w.mapv(|v| v * tau);
        self.b = self.b.mapv(|v| v * (1.0 - tau)) + other.b.mapv(|v| v * tau);
    }
}

fn relu(x: &Array2<f64>) -> Array2<f64> {
    x.mapv(|v| v.max(0.0))
}

fn relu_bwd(pre: &Array2<f64>, g: &Array2<f64>) -> Array2<f64> {
    g * &pre.mapv(|v| if v > 0.0 { 1.0 } else { 0.0 })
}

#[derive(Debug, Clone)]
struct Mlp {
    layers: Vec<Linear>,
    /// Steps of Adam so far
    steps: i32,
}

/// Gradients of the weights and biases of all layers, and of the input
type LayerGradients = Vec<(Array2<f64>, Array1<f64>)>;
type MlpGradients = (LayerGradients, Array2<f64>);

impl Mlp {
    fn new(in_d: usize, hidden: &[usize], out_d: usize, rng: &mut XorShift64) -> Self {
        let mut dims = vec![in_d];
        dims.extend_from_slice(hidden);
        dims.push(out_d);
        let layers = dims
            .windows(2)
            .map(|w| Linear::new(w[0], w[1], rng))
            .collect();
        Self { layers, steps: 0 }
    }

    fn forward_cache(&self, x: &Array2<f64>) -> MlpForwardCache {
        let mut cur = x.clone();
        let mut cache = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let pre = l.forward(&cur);
            let post = if i < self.layers.len() - 1 {
                relu(&pre)
            } else {
                pre.clone()
            };
            cache.push((cur.clone(), pre));
            cur = post;
        }
        (cur, cache)
    }

    fn forward(&self, x: &Array2<f64>) -> Array2<f64> {
        self.forward_cache(x).0
    }

    fn backward(&self, cache: &[(Array2<f64>, Array2<f64>)], g: Array2<f64>) -> MlpGradients {
        let n = self.layers.len();
        let mut grads = Vec::new();
        let mut g = g;
        for i in (0..n).rev() {
            let (x_in, pre) = &cache[i];
            if i < n - 1 {
                g = relu_bwd(pre, &g);
            }
            let (gw, gb, gx) = self.layers[i].backward(x_in, &g);
            grads.push((gw, gb));
            g = gx;
        }
        grads.reverse();
        (grads, g)
    }

    fn apply_grads(&mut self, grads: &[(Array2<f64>, Array1<f64>)], lr: f64) {
        self.steps = self.steps.saturating_add(1);
        for (l, (gw, gb)) in self.layers.iter_mut().zip(grads) {
            l.apply(gw, gb, lr, self.steps);
        }
    }

    fn polyak_update(&mut self, other: &Mlp, tau: f64) {
        for (a, b) in self.layers.iter_mut().zip(other.layers.iter()) {
            a.polyak_update(b, tau);
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Stochastic actor (squashed Gaussian)
// ──────────────────────────────────────────────────────────────────────────────

/// Stochastic actor outputting a squashed Gaussian policy.
///
/// The network maps observations to `(mean, log_std)`, samples actions from
/// the Gaussian and squashes them through tanh.
pub struct StochasticActor {
    net: Mlp,
    act_dim: usize,
    log_std_min: f64,
    log_std_max: f64,
}

impl StochasticActor {
    fn new(
        obs_dim: usize,
        act_dim: usize,
        hidden: &[usize],
        log_std_min: f64,
        log_std_max: f64,
        rng: &mut XorShift64,
    ) -> Self {
        // Network outputs 2 * act_dim: first half = mean, second half = log_std
        let net = Mlp::new(obs_dim, hidden, act_dim * 2, rng);
        Self {
            net,
            act_dim,
            log_std_min,
            log_std_max,
        }
    }

    /// Actions of the policy for given standard normal noise, and their log-probabilities.
    fn squash(&self, out: &Array2<f64>, noise: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
        let mut actions = Array2::zeros(noise.raw_dim());
        let mut log_probs = Array1::zeros(noise.nrows());
        for ((b, a), &z) in noise.indexed_iter() {
            let (raw, log_std, _) = self.raw_action(out, b, a, z);
            actions[[b, a]] = raw.tanh();
            // log π(a|s) = log N(raw; μ, σ) - log(1 - tanh(raw)²)
            log_probs[b] +=
                -0.5 * z * z - log_std - 0.5 * std::f64::consts::TAU.ln() - log_slope(raw);
        }
        (actions, log_probs)
    }

    /// `μ + σ z`, `log σ`, and whether the limits leave `log σ` free
    fn raw_action(&self, out: &Array2<f64>, b: usize, a: usize, z: f64) -> (f64, f64, bool) {
        let free = out[[b, self.act_dim + a]];
        let log_std = free.clamp(self.log_std_min, self.log_std_max);
        (out[[b, a]] + log_std.exp() * z, log_std, log_std == free)
    }

    fn noise(&self, batch: usize, rng: &mut XorShift64) -> Array2<f64> {
        Array2::from_shape_simple_fn((batch, self.act_dim), || {
            // Box-Muller
            let u1 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 + 1e-20;
            let u2 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        })
    }

    /// Sample squashed actions `[batch, act_dim]` and their log-probabilities `[batch]`.
    pub(crate) fn sample(
        &self,
        obs: &Array2<f64>,
        rng: &mut XorShift64,
    ) -> (Array2<f64>, Array1<f64>) {
        let noise = self.noise(obs.nrows(), rng);
        self.squash(&self.net.forward(obs), &noise)
    }

    /// Deterministic action (tanh of mean) for evaluation.
    pub fn deterministic_action(&self, obs: &Array1<f64>) -> Array1<f64> {
        let obs_2d = obs.clone().insert_axis(Axis(0));
        let out = self.net.forward(&obs_2d);
        Array1::from_iter((0..self.act_dim).map(|a| out[[0, a]].tanh()))
    }

    /// Loss `E[α log π(a|s) - min Q(s, a)]` for given noise, the gradients of the network,
    /// and the mean log-probability.
    fn objective(
        &self,
        critics: [&Critic; 2],
        obs: &Array2<f64>,
        noise: &Array2<f64>,
        alpha: f64,
    ) -> (f64, LayerGradients, f64) {
        let (out, cache) = self.net.forward_cache(obs);
        let (actions, log_probs) = self.squash(&out, noise);
        let (q, slopes) = Critic::minimum(critics, obs, &actions);
        let n = obs.nrows() as f64;
        let mean_log_prob = log_probs.sum() / n;
        let loss = alpha * mean_log_prob - q.sum() / n;

        let mut g_out = Array2::zeros(out.raw_dim());
        for ((b, a), &z) in noise.indexed_iter() {
            let (_, log_std, free) = self.raw_action(&out, b, a, z);
            let action = actions[[b, a]];
            // With raw = μ + σ z: ∂ log π/∂ raw = 2 tanh(raw), ∂ log π/∂ log σ = -1 besides
            let d_raw = 2.0 * alpha * action - slopes[[b, a]] * (1.0 - action * action);
            g_out[[b, a]] = d_raw / n;
            if free {
                g_out[[b, self.act_dim + a]] = (d_raw * log_std.exp() * z - alpha) / n;
            }
        }
        let (grads, _) = self.net.backward(&cache, g_out);
        (loss, grads, mean_log_prob)
    }
}

/// `log(1 - tanh(u)²)`, without the cancellation for large `|u|`
fn log_slope(u: f64) -> f64 {
    let v = u.abs();
    2.0 * (std::f64::consts::LN_2 - v - (-2.0 * v).exp().ln_1p())
}

// ──────────────────────────────────────────────────────────────────────────────
// Critic (soft Q-function)
// ──────────────────────────────────────────────────────────────────────────────

/// Soft Q-function: maps `(observation, action)` → scalar Q-value.
#[derive(Clone)]
pub struct Critic {
    net: Mlp,
}

impl Critic {
    fn new(obs_dim: usize, act_dim: usize, hidden: &[usize], rng: &mut XorShift64) -> Self {
        let net = Mlp::new(obs_dim + act_dim, hidden, 1, rng);
        Self { net }
    }

    fn forward(&self, obs: &Array2<f64>, actions: &Array2<f64>) -> Array1<f64> {
        let sa = ndarray_hstack(obs, actions);
        self.net.forward(&sa).column(0).to_owned()
    }

    /// The smaller of both Q-values, and its gradient with respect to the actions.
    fn minimum(
        critics: [&Critic; 2],
        obs: &Array2<f64>,
        actions: &Array2<f64>,
    ) -> (Array1<f64>, Array2<f64>) {
        let sa = ndarray_hstack(obs, actions);
        let [first, second] = critics.map(|critic| critic.net.forward_cache(&sa));
        let q = Array1::from_shape_fn(sa.nrows(), |b| first.0[[b, 0]].min(second.0[[b, 0]]));
        let mut slopes = Array2::zeros(actions.raw_dim());
        for (critic, own, other) in [(critics[0], &first, &second), (critics[1], &second, &first)] {
            let ties = if std::ptr::eq(own, &first) { 1.0 } else { 0.0 };
            // One for the samples where this critic has the smaller value
            let chosen = Array2::from_shape_fn(own.0.raw_dim(), |i| {
                match own.0[i].partial_cmp(&other.0[i]) {
                    Some(std::cmp::Ordering::Less) => 1.0,
                    Some(std::cmp::Ordering::Equal) => ties,
                    _ => 0.0,
                }
            });
            let (_, gradient) = critic.net.backward(&own.1, chosen);
            slopes += &gradient.slice(scirs2_core::ndarray::s![.., obs.ncols()..]);
        }
        (q, slopes)
    }

    /// MSE update toward `targets`.  Returns the loss before the step.
    fn update(
        &mut self,
        obs: &Array2<f64>,
        actions: &Array2<f64>,
        targets: &Array1<f64>,
        lr: f64,
    ) -> f64 {
        let sa = ndarray_hstack(obs, actions);
        let (pred, cache) = self.net.forward_cache(&sa);
        let pred_1d = pred.column(0).to_owned();
        let batch = obs.shape()[0] as f64;

        let mut g_out = Array2::zeros((obs.shape()[0], 1));
        let mut loss = 0.0_f64;
        for b in 0..obs.shape()[0] {
            let residual = pred_1d[b] - targets[b];
            loss += residual * residual;
            g_out[[b, 0]] = 2.0 * residual / batch;
        }
        loss /= batch;

        let (grads, _) = self.net.backward(&cache, g_out);
        self.net.apply_grads(&grads, lr);
        loss
    }

    fn polyak_update(&mut self, other: &Critic, tau: f64) {
        self.net.polyak_update(&other.net, tau);
    }
}

fn ndarray_hstack(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let rows = a.shape()[0];
    let ca = a.shape()[1];
    let cb = b.shape()[1];
    let mut out = Array2::zeros((rows, ca + cb));
    out.slice_mut(scirs2_core::ndarray::s![.., ..ca]).assign(a);
    out.slice_mut(scirs2_core::ndarray::s![.., ca..]).assign(b);
    out
}

// ──────────────────────────────────────────────────────────────────────────────
// SAC
// ──────────────────────────────────────────────────────────────────────────────

/// Soft Actor-Critic agent.
///
/// # Example (abbreviated)
/// ```rust,ignore
/// use scirs2_neural::rl::{sac::{SAC, SACConfig}, environments::CartPole};
/// let cfg = SACConfig {
///     learning_starts: 100,
///     batch_size: 64,
///     ..Default::default()
/// };
/// let mut agent: SAC<f64> = SAC::new(4, 1, cfg);
/// let mut env = CartPole::new();
/// let rewards = agent.train(&mut env, 5_000);
/// ```
pub struct SAC<F> {
    _phantom: std::marker::PhantomData<F>,
    /// Stochastic Gaussian policy.
    pub actor: StochasticActor,
    /// First soft Q-function.
    pub critic1: Critic,
    /// Second soft Q-function.
    pub critic2: Critic,
    /// Target of critic1 (Polyak-averaged copy).
    pub target_critic1: Critic,
    /// Target of critic2 (Polyak-averaged copy).
    pub target_critic2: Critic,
    /// Experience replay buffer.
    pub replay_buffer: ReplayBuffer<f64>,
    /// Hyper-parameters.
    pub config: SACConfig,
    /// Logarithm of the current entropy temperature.
    log_alpha: f64,
    /// Moments and steps of Adam for `log_alpha`
    alpha_moments: Moments<scirs2_core::ndarray::Ix1>,
    alpha_steps: i32,
    target_entropy: f64,
    rng: XorShift64,
    obs_dim: usize,
    act_dim: usize,
}

impl<F: 'static> SAC<F> {
    /// Construct a new SAC agent.
    pub fn new(obs_dim: usize, act_dim: usize, config: SACConfig) -> Self {
        let mut rng = XorShift64::new(obs_dim as u64 ^ act_dim as u64 ^ 0xcafef00d);
        let actor = StochasticActor::new(
            obs_dim,
            act_dim,
            &config.hidden_dims.clone(),
            config.log_std_min,
            config.log_std_max,
            &mut rng,
        );
        let critic1 = Critic::new(obs_dim, act_dim, &config.hidden_dims.clone(), &mut rng);
        let critic2 = Critic::new(obs_dim, act_dim, &config.hidden_dims.clone(), &mut rng);
        let target_critic1 = critic1.clone();
        let target_critic2 = critic2.clone();

        let replay_buffer = ReplayBuffer::new(config.buffer_size, obs_dim, act_dim);
        let target_entropy = config.target_entropy.unwrap_or(-(act_dim as f64));
        let log_alpha = config.alpha.max(1e-6).ln();

        Self {
            _phantom: std::marker::PhantomData,
            actor,
            critic1,
            critic2,
            target_critic1,
            target_critic2,
            replay_buffer,
            log_alpha,
            alpha_moments: Moments::like(&Array1::zeros(1)),
            alpha_steps: 0,
            target_entropy,
            config,
            rng,
            obs_dim,
            act_dim,
        }
    }

    /// Select an action for a single observation (with exploration noise).
    pub fn select_action(&mut self, obs: &Array1<f64>) -> Array1<f64> {
        let obs_2d = obs.clone().insert_axis(Axis(0));
        let (actions, _) = self.actor.sample(&obs_2d, &mut self.rng);
        actions.row(0).to_owned()
    }

    /// Deterministic action (for evaluation without exploration).
    pub fn select_action_deterministic(&self, obs: &Array1<f64>) -> Array1<f64> {
        self.actor.deterministic_action(obs)
    }

    /// Perform one gradient step using a mini-batch from the replay buffer.
    ///
    /// Returns diagnostic info.
    ///
    /// # Panics
    ///
    /// Panics if the replay buffer is empty.
    pub fn train_step(&mut self) -> SACInfo {
        let batch_size = self.config.batch_size;
        let batch = self.replay_buffer.sample(batch_size, &mut self.rng);
        self.train_on(batch)
    }

    /// Perform one gradient step with the given transitions.
    pub(crate) fn train_on(&mut self, batch: Transition<f64>) -> SACInfo {
        let alpha = self.log_alpha.exp();
        let gamma = self.config.gamma;
        let tau = self.config.tau;
        let critic_lr = self.config.critic_lr;
        let actor_lr = self.config.actor_lr;

        let Transition {
            states,
            actions,
            rewards,
            next_states,
            dones,
        } = batch;

        // ── Critic targets ───────────────────────────────────────────────
        let (next_actions, next_log_probs) = self.actor.sample(&next_states, &mut self.rng);
        let q1_next = self.target_critic1.forward(&next_states, &next_actions);
        let q2_next = self.target_critic2.forward(&next_states, &next_actions);
        let q_next_min: Array1<f64> = q1_next
            .iter()
            .zip(q2_next.iter())
            .map(|(a, b)| a.min(*b))
            .collect();

        let targets: Array1<f64> = rewards
            .iter()
            .zip(dones.iter())
            .zip(q_next_min.iter())
            .zip(next_log_probs.iter())
            .map(|(((r, d), q_n), lp)| {
                let mask = if *d { 0.0 } else { 1.0 };
                r + gamma * mask * (q_n - alpha * lp)
            })
            .collect();

        // ── Critic updates ───────────────────────────────────────────────
        let c1_loss = self.critic1.update(&states, &actions, &targets, critic_lr);
        let c2_loss = self.critic2.update(&states, &actions, &targets, critic_lr);
        let critic_loss = (c1_loss + c2_loss) * 0.5;

        // ── Actor update ─────────────────────────────────────────────────
        let noise = self.actor.noise(states.nrows(), &mut self.rng);
        let (actor_loss, grads, mean_log_prob) =
            self.actor
                .objective([&self.critic1, &self.critic2], &states, &noise, alpha);
        self.actor.net.apply_grads(&grads, actor_lr);

        // ── Alpha update ─────────────────────────────────────────────────
        let alpha_loss = if self.config.auto_alpha {
            // The loss is also its own derivative with respect to log α.
            let loss = -alpha * (mean_log_prob + self.target_entropy);
            self.alpha_steps = self.alpha_steps.saturating_add(1);
            let mut log_alpha = Array1::from_elem(1, self.log_alpha);
            self.alpha_moments.apply(
                &mut log_alpha,
                &Array1::from_elem(1, loss),
                self.config.alpha_lr,
                self.alpha_steps,
            );
            self.log_alpha = log_alpha[0];
            loss
        } else {
            0.0
        };

        // ── Polyak target updates ────────────────────────────────────────
        self.target_critic1.polyak_update(&self.critic1, tau);
        self.target_critic2.polyak_update(&self.critic2, tau);

        SACInfo {
            critic_loss,
            actor_loss,
            alpha: self.log_alpha.exp(),
            alpha_loss,
            entropy: -mean_log_prob,
        }
    }

    /// Full training loop.
    ///
    /// Returns episodic rewards (one entry per completed episode).
    pub fn train<E>(&mut self, env: &mut E, total_timesteps: usize) -> Vec<f64>
    where
        E: Environment<State = Array1<f64>, Action = Array1<f64>>,
    {
        let mut episode_rewards: Vec<f64> = Vec::new();
        let mut ep_reward = 0.0_f64;
        let mut state = env.reset();
        let learning_starts = self.config.learning_starts;
        let gradient_steps = self.config.gradient_steps;
        let batch_size = self.config.batch_size;

        for t in 0..total_timesteps {
            // Random actions during warm-up
            let action = if t < learning_starts {
                // Random action (uniform in [-1, 1] for squashed Gaussian)
                Array1::from_shape_fn(self.act_dim, |_| {
                    let u = (self.rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                    u * 2.0 - 1.0
                })
            } else {
                self.select_action(&state)
            };

            let (next_state, reward, done) = env.step(&action);
            ep_reward += reward;

            self.replay_buffer
                .push(state.clone(), action, reward, next_state.clone(), done);

            if done {
                episode_rewards.push(ep_reward);
                ep_reward = 0.0;
                state = env.reset();
            } else {
                state = next_state;
            }

            // Gradient updates
            if t >= learning_starts && self.replay_buffer.len() >= batch_size {
                for _ in 0..gradient_steps {
                    let _ = self.train_step();
                }
            }
        }

        episode_rewards
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Tests
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::environments::ContinuousCartPole;

    fn small_config() -> SACConfig {
        SACConfig {
            buffer_size: 1_000,
            batch_size: 32,
            gradient_steps: 1,
            learning_starts: 50,
            hidden_dims: vec![32, 32],
            ..Default::default()
        }
    }

    #[test]
    fn sac_new_and_config() {
        let cfg = small_config();
        let agent: SAC<f64> = SAC::new(4, 1, cfg.clone());
        assert_eq!(agent.obs_dim, 4);
        assert_eq!(agent.act_dim, 1);
        assert_eq!(agent.replay_buffer.capacity(), cfg.buffer_size);
    }

    #[test]
    fn sac_select_action_shape() {
        let mut agent: SAC<f64> = SAC::new(4, 2, small_config());
        let obs = Array1::zeros(4);
        let act = agent.select_action(&obs);
        assert_eq!(act.len(), 2);
        // Squashed actions must lie in (-1, 1)
        assert!(act.iter().all(|&a| a > -1.0 && a < 1.0));
    }

    #[test]
    fn sac_replay_buffer_fills() {
        let mut agent: SAC<f64> = SAC::new(4, 1, small_config());
        let mut env = ContinuousCartPole::new();
        let mut state = env.reset();
        for _ in 0..60 {
            let act = agent.select_action(&state);
            let (ns, r, done) = env.step(&act);
            agent
                .replay_buffer
                .push(state.clone(), act, r, ns.clone(), done);
            state = if done { env.reset() } else { ns };
        }
        assert!(agent.replay_buffer.len() > 0);
    }

    #[test]
    fn sac_train_step_returns_finite_losses() {
        let cfg = small_config();
        let mut agent: SAC<f64> = SAC::new(4, 1, cfg.clone());
        let mut env = ContinuousCartPole::new();

        // Fill the buffer
        let mut state = env.reset();
        for _ in 0..cfg.batch_size * 2 {
            let act = agent.select_action(&state);
            let (ns, r, done) = env.step(&act);
            agent
                .replay_buffer
                .push(state.clone(), act, r, ns.clone(), done);
            state = if done { env.reset() } else { ns };
        }

        let info = agent.train_step();
        assert!(info.critic_loss.is_finite());
        assert!(info.actor_loss.is_finite());
        assert!(info.alpha > 0.0);
    }

    #[test]
    fn sac_short_train_loop() {
        let cfg = SACConfig {
            buffer_size: 500,
            batch_size: 16,
            learning_starts: 32,
            hidden_dims: vec![16, 16],
            ..Default::default()
        };
        let mut agent: SAC<f64> = SAC::new(4, 1, cfg);
        let mut env = ContinuousCartPole::new();
        let _rewards = agent.train(&mut env, 200);
        // Just ensure it runs without panic
    }

    /// Transitions of episodes with one step and the reward `-(a - target)²`
    fn bandit(n: usize, target: f64, seed: u64) -> Transition<f64> {
        let mut rng = XorShift64::new(seed);
        let actions = Array2::from_shape_simple_fn((n, 1), || {
            (rng.next_u64() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        });
        Transition {
            states: Array2::ones((n, 1)),
            rewards: actions.iter().map(|a| -(a - target).powi(2)).collect(),
            next_states: Array2::ones((n, 1)),
            dones: Array1::from_elem(n, true),
            actions,
        }
    }

    #[test]
    fn log_slope_is_accurate() {
        for u in [0.0, 0.3, -2.0, 5.0f64] {
            assert!((log_slope(u) - (1.0 - u.tanh().powi(2)).ln()).abs() < 1e-9);
        }
        // log(4) - 2 u for large u
        assert!((log_slope(-400.0) - (4f64.ln() - 800.0)).abs() < 1e-12);
    }

    #[test]
    fn actor_gradient_is_the_derivative_of_its_loss() {
        let config = SACConfig {
            hidden_dims: vec![6],
            ..small_config()
        };
        let mut agent: SAC<f64> = SAC::new(3, 2, config);
        // One of the outputs for log σ beyond the limit
        agent.actor.log_std_max = 0.2;
        agent.actor.net.layers[1].b[3] = 5.0;
        let mut rng = XorShift64::new(3);
        let states = Array2::from_shape_fn((5, 3), |(i, j)| ((3 * i + 7 * j) as f64).sin());
        let noise = agent.actor.noise(5, &mut rng);
        let (_, grads, _) =
            agent
                .actor
                .objective([&agent.critic1, &agent.critic2], &states, &noise, 0.7);
        for layer in 0..2 {
            let weights = agent.actor.net.layers[layer].w.dim();
            for index in 0..weights.0 * weights.1 {
                let at = (index / weights.1, index % weights.1);
                let mut loss = |h: f64| {
                    agent.actor.net.layers[layer].w[at] += h;
                    let critics = [&agent.critic1, &agent.critic2];
                    let loss = agent.actor.objective(critics, &states, &noise, 0.7).0;
                    agent.actor.net.layers[layer].w[at] -= h;
                    loss
                };
                let numeric = (loss(1e-6) - loss(-1e-6)) / 2e-6;
                let exact = grads[layer].0[at];
                assert!((numeric - exact).abs() < 1e-7, "{numeric} {exact}");
            }
        }
    }

    /// The optimal policy has a density proportional to `exp(reward / α)`
    #[test]
    fn learns_the_policy_of_maximal_entropy() {
        let config = SACConfig {
            hidden_dims: vec![16],
            auto_alpha: false,
            alpha: 0.05,
            actor_lr: 5e-3,
            critic_lr: 1e-2,
            tau: 0.05,
            ..small_config()
        };
        let mut agent: SAC<f64> = SAC::new(1, 1, config);
        for step in 0..3000 {
            agent.train_on(bandit(64, 0.4, step + 1));
        }
        // Moments of exp(-(a - 0.4)²/0.05) on (-1, 1)
        let points: Vec<f64> = (0..2000)
            .map(|i| (f64::from(i) + 0.5) / 1000.0 - 1.0)
            .collect();
        let density: Vec<f64> = points
            .iter()
            .map(|a| (-(a - 0.4f64).powi(2) / 0.05).exp())
            .collect();
        let mass: f64 = density.iter().sum();
        let mean: f64 = points.iter().zip(&density).map(|(a, d)| a * d / mass).sum();
        let variance: f64 = points
            .iter()
            .zip(&density)
            .map(|(a, d)| (a - mean).powi(2) * d / mass)
            .sum();

        let mut rng = XorShift64::new(11);
        let (actions, _) = agent.actor.sample(&Array2::ones((20_000, 1)), &mut rng);
        let found = actions.mean().unwrap_or(f64::NAN);
        let spread = actions.iter().map(|a| (a - found).powi(2)).sum::<f64>() / 20_000.0;
        assert!((found - mean).abs() < 0.06, "{found} {mean}");
        assert!(
            (spread.sqrt() - variance.sqrt()).abs() < 0.04,
            "{spread} {variance}"
        );
    }

    #[test]
    fn temperature_reaches_the_target_entropy() {
        for initial in [0.01, 2.0] {
            let config = SACConfig {
                hidden_dims: vec![16],
                alpha: initial,
                actor_lr: 5e-3,
                critic_lr: 1e-2,
                alpha_lr: 1e-2,
                tau: 0.05,
                target_entropy: Some(-0.5),
                ..small_config()
            };
            let mut agent: SAC<f64> = SAC::new(1, 1, config);
            for step in 0..3000 {
                agent.train_on(bandit(64, 0.4, step + 1));
            }
            let mut rng = XorShift64::new(11);
            let (_, log_probs) = agent.actor.sample(&Array2::ones((20_000, 1)), &mut rng);
            let entropy = -log_probs.mean().unwrap_or(f64::NAN);
            assert!((entropy + 0.5).abs() < 0.15, "{initial}: {entropy}");
        }
    }

    #[test]
    fn target_critics_start_as_copies() {
        let agent: SAC<f64> = SAC::new(3, 2, small_config());
        let (obs, act) = (Array2::ones((2, 3)), Array2::ones((2, 2)));
        assert_eq!(
            agent.critic2.forward(&obs, &act),
            agent.target_critic2.forward(&obs, &act)
        );
    }
}
