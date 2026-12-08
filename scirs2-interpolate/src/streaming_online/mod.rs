//! Online RBF interpolation on a sliding window with incremental Cholesky updates
//!
//! [`OnlineRbfInterpolator`] keeps the last `max_points` samples `(x_i, y_i)` of a 1-D stream
//! and, after every update, the exact kernel interpolant (or smoother) of that window:
//!
//! ```text
//! s(x) = Σ_i α_i exp(−(x − x_i)² / (2σ²)),     (K + λ I) α = y
//! ```
//!
//! with the Gaussian kernel `K_ij = exp(−(x_i − x_j)² / (2σ²))` and the nugget `λ ≥ 0`
//! ([`OnlineConfig::nugget`]; `λ = 0`, the default, interpolates the window, `λ > 0` smooths it –
//! kernel ridge regression with penalty `λ`).
//!
//! * **Updates.**  A new point extends the Cholesky factor of `K + λ I` by one row (`O(n²)`,
//!   bit-identical to the batch factorization); a point leaving the window is removed by a
//!   rank-one update of the trailing block (plane rotations, `O(n²)`), and the factor is
//!   recomputed from scratch after every `n` removals so that rounding cannot accumulate.
//!   [`UpdateStrategy::FullRecompute`] factorizes the window from scratch after every change
//!   instead.  Both strategies give the same model up to rounding (the tests compare them after
//!   every step).
//! * **Condition rule.**  After every change the 1-norm condition number of `K + λ I` is
//!   computed (exactly up to 128 points, `O(n³)`; a lower bound above) and an update is refused
//!   with [`InterpolateError::NumericalInstability`] when it exceeds `1/ε` or the factorization
//!   meets a pivot at rounding level.  A refused update changes nothing.  Densely sampled data
//!   with a wide kernel reach the limit quickly; a positive nugget or a smaller `σ` is the
//!   remedy, never a hidden ridge.
//! * **Duplicates.**  A sample whose `x` equals (`==`) a stored one replaces it and becomes the
//!   newest point ([`PointOutcome::ReplacedDuplicate`]).
//! * **Uncertainty.**  [`OnlineRbfInterpolator::power_function`] returns
//!   `P(x) = sqrt(1 − k(x)ᵀ (K + λ I)⁻¹ k(x))`, the posterior standard deviation of a zero-mean
//!   Gaussian process with covariance `k` (unit prior variance – dimensionless; multiply by the
//!   process standard deviation for units of `y`).
//!
//! # Example
//!
//! ```rust
//! use scirs2_interpolate::streaming_online::{OnlineConfig, OnlineRbfInterpolator};
//!
//! let mut interp = OnlineRbfInterpolator::new(OnlineConfig::default(), 1.0).expect("sigma > 0");
//! interp.add_point(0.0, 0.0).expect("add");
//! interp.add_point(1.0, 1.0).expect("add");
//! interp.add_point(2.0, 4.0).expect("add");
//! // the interpolant reproduces the data ...
//! assert!((interp.predict(1.0).expect("predict") - 1.0).abs() < 1e-12);
//! // ... and its power function vanishes there
//! assert!(interp.power_function(1.0).expect("power") < 1e-6);
//! ```

mod kernel_window;

pub use kernel_window::PointOutcome;
pub(crate) use kernel_window::{KernelWindow, RadialKernel};

use crate::error::{InterpolateError, InterpolateResult};

// ---------------------------------------------------------------------------
// UpdateStrategy
// ---------------------------------------------------------------------------

/// How the Cholesky factor of `K + λ I` follows the window.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UpdateStrategy {
    /// Bordered extension of the factor for a new point (`O(n²)`), rank-one update by plane
    /// rotations for a removed point (`O(n²)`), a factorization from scratch after every `n`
    /// removals.
    #[default]
    Incremental,
    /// Factorize the whole window from scratch after every change (`O(n³)`).
    FullRecompute,
}

// ---------------------------------------------------------------------------
// OnlineConfig
// ---------------------------------------------------------------------------

/// Configuration for [`OnlineRbfInterpolator`].
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineConfig {
    /// Window size: the model is fitted to the last `max_points` samples; when a new sample
    /// arrives at a full window the oldest one is removed.  At least 1.
    pub max_points: usize,
    /// Nugget `λ ≥ 0` added to the diagonal of the kernel matrix (`K + λ I`), in units of the
    /// kernel (whose diagonal is 1).  0 interpolates; a positive value smooths (kernel ridge
    /// regression; in Gaussian-process terms the noise variance relative to the prior
    /// variance).
    pub nugget: f64,
    /// How the factorization follows the window.
    pub update_strategy: UpdateStrategy,
}

impl Default for OnlineConfig {
    fn default() -> Self {
        Self {
            max_points: 1000,
            nugget: 0.0,
            update_strategy: UpdateStrategy::Incremental,
        }
    }
}

// ---------------------------------------------------------------------------
// OnlineRbfInterpolator
// ---------------------------------------------------------------------------

/// Gaussian kernel interpolant / smoother of the last `max_points` samples of a 1-D stream
/// (see the [module documentation](self) for the model, the update algorithms, the condition
/// rule and the duplicate policy).
#[derive(Debug, Clone)]
pub struct OnlineRbfInterpolator {
    config: OnlineConfig,
    sigma: f64,
    core: KernelWindow<f64>,
}

impl OnlineRbfInterpolator {
    /// Create an empty interpolator with the Gaussian kernel `exp(−r² / (2σ²))`.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] when `sigma` is not finite and positive,
    /// `config.max_points` is 0 or `config.nugget` is negative or not finite.
    pub fn new(config: OnlineConfig, sigma: f64) -> InterpolateResult<Self> {
        let core = KernelWindow::new(
            RadialKernel::GaussianSigma(sigma),
            1,
            config.max_points,
            config.nugget,
            1.0,
            config.update_strategy == UpdateStrategy::FullRecompute,
        )?;
        Ok(Self {
            config,
            sigma,
            core,
        })
    }

    /// Number of data points currently in the window.
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Whether the window is empty.
    pub fn is_empty(&self) -> bool {
        self.core.len() == 0
    }

    /// The configuration.
    pub fn config(&self) -> &OnlineConfig {
        &self.config
    }

    /// The kernel parameter `σ`.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Add one sample.  Atomic: on error the window and the model are unchanged.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] for a NaN / infinite `x` or `y`;
    /// [`InterpolateError::NumericalInstability`] when the resulting system violates the
    /// condition rule (see the module documentation).
    pub fn add_point(&mut self, x: f64, y: f64) -> InterpolateResult<PointOutcome> {
        self.core.push(&[x], y)
    }

    /// Add samples one after the other with [`add_point`](Self::add_point).  Stops at the first
    /// error, which is returned; the samples before it remain added.
    pub fn add_batch(&mut self, xs: &[f64], ys: &[f64]) -> InterpolateResult<Vec<PointOutcome>> {
        if xs.len() != ys.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "xs len {} != ys len {}",
                xs.len(),
                ys.len()
            )));
        }
        xs.iter()
            .zip(ys)
            .map(|(&x, &y)| self.add_point(x, y))
            .collect()
    }

    /// Remove the `n` oldest points (all of them if `n >= len()`).  Atomic.
    pub fn remove_oldest(&mut self, n: usize) -> InterpolateResult<()> {
        self.core.remove_oldest(n)
    }

    /// `s(x)`, the value of the model at `x`.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InsufficientData`] while the window is empty.
    pub fn predict(&self, x: f64) -> InterpolateResult<f64> {
        self.core.predict(&[x])
    }

    /// [`predict`](Self::predict) at several points.
    pub fn predict_batch(&self, xs: &[f64]) -> InterpolateResult<Vec<f64>> {
        xs.iter().map(|&x| self.predict(x)).collect()
    }

    /// The power function `P(x) = sqrt(1 − k(x)ᵀ (K + λ I)⁻¹ k(x))`: the posterior standard
    /// deviation at `x` of a zero-mean Gaussian process with covariance
    /// `exp(−r² / (2σ²))` (unit prior variance) observed at the window with noise variance
    /// `λ`.  Dimensionless, in `[0, 1]`; 0 at a data point when `λ = 0`, tending to 1 far
    /// from the data.  For `λ = 0` it bounds the interpolation error of every function `f` of
    /// the kernel's native space, `|f(x) − s(x)| ≤ P(x) ‖f‖`.  A rounding-level negative
    /// radicand is reported as 0.
    pub fn power_function(&self, x: f64) -> InterpolateResult<f64> {
        self.core.power_function(&[x])
    }

    /// The 1-norm condition number `‖K + λI‖₁ ‖(K + λI)⁻¹‖₁` of the current system (exact up to
    /// 128 points, a lower bound above; 0 for an empty window).  The rounding error of a
    /// prediction is of the order of this number times `ε` relative to the data.
    pub fn condition_number(&self) -> f64 {
        self.core.condition()
    }

    /// The coefficients `α` of the current model (window order, oldest first).
    pub fn coefficients(&self) -> &[f64] {
        self.core.coefficients()
    }

    /// Number of factorizations from scratch performed so far (a diagnostic of the update
    /// strategy: with [`UpdateStrategy::Incremental`] one per `n` removals).
    pub fn factorization_count(&self) -> usize {
        self.core.factorizations()
    }

    /// The x-coordinates of the window, oldest first.
    pub fn x_data(&self) -> &[f64] {
        self.core.points()
    }

    /// The y-coordinates of the window, oldest first.
    pub fn y_data(&self) -> &[f64] {
        self.core.values()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn config(max_points: usize, strategy: UpdateStrategy) -> OnlineConfig {
        OnlineConfig {
            max_points,
            nugget: 0.0,
            update_strategy: strategy,
        }
    }

    #[test]
    fn incremental_matches_full_recompute_after_every_step() {
        let mut inc =
            OnlineRbfInterpolator::new(config(6, UpdateStrategy::Incremental), 0.8).expect("new");
        let mut full =
            OnlineRbfInterpolator::new(config(6, UpdateStrategy::FullRecompute), 0.8).expect("new");
        for i in 0..40 {
            let x = 0.55 * i as f64;
            let y = x.sin() + 0.2 * x;
            assert_eq!(
                inc.add_point(x, y).expect("inc"),
                full.add_point(x, y).expect("full")
            );
            let n = full.len() as f64;
            let alpha_l1: f64 = full.coefficients().iter().map(|a| a.abs()).sum();
            let bound =
                8.0 * (n + 1.0) * (n + 2.0) * f64::EPSILON * full.condition_number() * alpha_l1;
            for q in [x - 0.3, x - 1.4, x + 0.2] {
                let d = (inc.predict(q).expect("inc") - full.predict(q).expect("full")).abs();
                assert!(d <= bound, "step {i} q={q}: {d:e} > {bound:e}");
            }
        }
        assert!(inc.factorization_count() < full.factorization_count());
    }

    #[test]
    fn window_keeps_the_most_recent_points() {
        let mut interp =
            OnlineRbfInterpolator::new(config(5, UpdateStrategy::FullRecompute), 1.0).expect("new");
        for i in 0..10 {
            let outcome = interp.add_point(i as f64, (i * i) as f64).expect("add");
            let expected = if i < 5 {
                PointOutcome::Added
            } else {
                PointOutcome::AddedEvictingOldest
            };
            assert_eq!(outcome, expected);
        }
        assert_eq!(interp.x_data(), &[5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn remove_oldest_refits_the_rest() {
        let mut interp =
            OnlineRbfInterpolator::new(config(100, UpdateStrategy::Incremental), 1.0).expect("new");
        for i in 0..8 {
            interp.add_point(i as f64, (i * i) as f64).expect("add");
        }
        interp.remove_oldest(3).expect("remove");
        assert_eq!(interp.x_data(), &[3.0, 4.0, 5.0, 6.0, 7.0]);
        // still interpolates the remaining data (to rounding: n ε κ relative to max|y| = 49)
        let tol = 64.0 * f64::EPSILON * interp.condition_number() * 49.0;
        for (&x, &y) in interp.x_data().iter().zip(interp.y_data()) {
            let v = interp.predict(x).expect("predict");
            assert!((v - y).abs() <= tol, "{v} vs {y} (tol {tol:e})");
        }
    }

    #[test]
    fn duplicate_x_replaces_the_stored_sample() {
        let mut interp =
            OnlineRbfInterpolator::new(config(10, UpdateStrategy::Incremental), 0.7).expect("new");
        interp
            .add_batch(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0])
            .expect("add");
        let outcome = interp.add_point(1.0, -4.0).expect("replace");
        assert_eq!(outcome, PointOutcome::ReplacedDuplicate);
        assert_eq!(interp.x_data(), &[0.0, 2.0, 1.0]);
        assert!((interp.predict(1.0).expect("predict") + 4.0).abs() < 1e-12);
    }

    #[test]
    fn dense_wide_kernel_is_refused_and_a_nugget_smooths_instead() {
        // spacing 0.2 with sigma = 1: the Gaussian system passes 1/eps after a few points
        let mut interp =
            OnlineRbfInterpolator::new(config(100, UpdateStrategy::Incremental), 1.0).expect("new");
        let mut refused = None;
        for i in 0..25 {
            let x = i as f64 * 0.2;
            if let Err(e) = interp.add_point(x, x.sin()) {
                assert!(matches!(e, InterpolateError::NumericalInstability { .. }));
                refused = Some(i);
                break;
            }
        }
        let refused = refused.expect("the dense window must be refused");
        assert_eq!(interp.len(), refused, "the refused point was not added");
        let mut smooth = OnlineRbfInterpolator::new(
            OnlineConfig {
                nugget: 1e-6,
                ..config(100, UpdateStrategy::Incremental)
            },
            1.0,
        )
        .expect("new");
        for i in 0..25 {
            let x = i as f64 * 0.2;
            smooth
                .add_point(x, x.sin())
                .expect("a nugget keeps the system solvable");
        }
        assert!((smooth.predict(1.0).expect("predict") - 1.0f64.sin()).abs() < 1e-3);
    }

    #[test]
    fn invalid_input_is_rejected() {
        assert!(OnlineRbfInterpolator::new(OnlineConfig::default(), 0.0).is_err());
        assert!(OnlineRbfInterpolator::new(OnlineConfig::default(), -1.0).is_err());
        assert!(OnlineRbfInterpolator::new(OnlineConfig::default(), f64::NAN).is_err());
        let mut interp = OnlineRbfInterpolator::new(OnlineConfig::default(), 1.0).expect("new");
        assert!(interp.add_point(f64::NAN, 1.0).is_err());
        assert!(interp.add_point(1.0, f64::INFINITY).is_err());
        assert!(interp.add_batch(&[1.0, 2.0], &[1.0]).is_err());
        assert!(interp.is_empty());
        assert!(interp.predict(0.5).is_err());
        assert!(interp.power_function(0.5).is_err());
    }

    #[test]
    fn single_point_model() {
        // s(x) = y0 exp(-(x - x0)^2 / 2) / (1 + lambda), P(x)^2 = 1 - exp(-(x - x0)^2) / (1 + lambda)
        let mut interp = OnlineRbfInterpolator::new(
            OnlineConfig {
                nugget: 0.25,
                ..OnlineConfig::default()
            },
            1.0,
        )
        .expect("new");
        interp.add_point(2.0, 5.0).expect("add");
        let v = interp.predict(3.0).expect("predict");
        assert!((v - 5.0 * (-0.5f64).exp() / 1.25).abs() < 1e-15);
        let p = interp.power_function(3.0).expect("power");
        assert!((p * p - (1.0 - (-1.0f64).exp() / 1.25)).abs() < 1e-15);
    }

    #[test]
    fn defaults() {
        let config = OnlineConfig::default();
        assert_eq!(config.max_points, 1000);
        assert_eq!(config.nugget, 0.0);
        assert_eq!(config.update_strategy, UpdateStrategy::Incremental);
        assert_eq!(UpdateStrategy::default(), UpdateStrategy::Incremental);
    }
}
