//! Online RBF interpolation of scattered n-D data on a sliding window.
//!
//! [`StreamingRbf`] keeps the last `window_size` samples `(x_i, y_i)`, `x_i ∈ ℝᵈ`, and after
//! every update the model
//!
//! ```text
//! s(x) = Σ_i α_i φ(‖x − x_i‖),   (G + D) α = y,   G_ij = φ(‖x_i − x_j‖),
//! φ(r) = 1 / sqrt(1 + (ε r)²)                       (inverse multiquadric, ε = shape_param)
//! D = diag(λ γ^(−age_i))                            (age 0 = newest sample)
//! ```
//!
//! with the nugget `λ ≥ 0` and the forget factor `0 < γ ≤ 1`.  `λ = 0` interpolates the window;
//! `λ > 0` is kernel ridge regression, and `γ < 1` turns it into *exponentially weighted* ridge
//! regression – it minimises `Σ_i γ^(age_i) (y_i − s(x_i))² + λ ‖s‖²`, so older samples are
//! fitted more loosely.  (Forgetting needs `λ > 0`: an interpolant reproduces every sample of the
//! window whatever its age.)
//!
//! It is the same model, with the same update algorithms, as
//! [`OnlineRbfInterpolator`](crate::streaming_online::OnlineRbfInterpolator): a new sample extends
//! the Cholesky factor of `G + D` by one row, the sample leaving the window is removed by a
//! rank-one update (with a factorization from scratch after every `n` removals); with `γ < 1`
//! all diagonal entries change at each step and the window is factorized from scratch
//! (`O(n³)`).  After every change the 1-norm condition number of `G + D` must not exceed `1/ε`,
//! otherwise the update is refused with
//! [`InterpolateError::NumericalInstability`] and nothing changes.  A sample whose coordinates
//! equal (`==`) those of a stored one replaces it.

use crate::error::{InterpolateError, InterpolateResult};
use crate::streaming_online::{KernelWindow, PointOutcome, RadialKernel};

// ─────────────────────────────────────────────────────────────────────────────
// Configuration
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for [`StreamingRbf`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingRbfConfig {
    /// Number of most recent samples the model is fitted to (at least 1).
    pub window_size: usize,
    /// Shape parameter `ε > 0` of the inverse multiquadric `1 / sqrt(1 + (ε r)²)`, in inverse
    /// units of the coordinates.
    pub shape_param: f64,
    /// Nugget `λ ≥ 0` on the diagonal of the kernel matrix (units of the kernel, whose diagonal
    /// is 1).  0 interpolates.
    pub nugget: f64,
    /// Forget factor `0 < γ ≤ 1`: the sample of age `a` (0 = newest) carries the nugget
    /// `λ γ^(−a)`.  1 (the default) weights every sample of the window equally; a value below
    /// 1 requires `nugget > 0`.
    pub forget_factor: f64,
}

impl Default for StreamingRbfConfig {
    fn default() -> Self {
        Self {
            window_size: 200,
            shape_param: 1.0,
            nugget: 0.0,
            forget_factor: 1.0,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Streaming RBF struct
// ─────────────────────────────────────────────────────────────────────────────

/// Online inverse-multiquadric RBF interpolant / smoother of n-D scattered data (see the
/// [module documentation](self)).
#[derive(Debug, Clone)]
pub struct StreamingRbf {
    config: StreamingRbfConfig,
    /// Created at the first sample, which fixes the dimension.
    core: Option<KernelWindow<f64>>,
}

impl StreamingRbf {
    /// Create an empty model.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] for a window size of 0, a shape parameter that is not
    /// finite and positive, a negative or non-finite nugget, a forget factor outside `(0, 1]`,
    /// or a forget factor below 1 with a zero nugget.
    pub fn new(config: StreamingRbfConfig) -> InterpolateResult<Self> {
        // validate now, with a placeholder dimension
        Self::make_core(&config, 1)?;
        Ok(Self { config, core: None })
    }

    fn make_core(config: &StreamingRbfConfig, dim: usize) -> InterpolateResult<KernelWindow<f64>> {
        KernelWindow::new(
            RadialKernel::InverseMultiquadric(config.shape_param),
            dim,
            config.window_size,
            config.nugget,
            config.forget_factor,
            false,
        )
    }

    /// The configuration.
    pub fn config(&self) -> &StreamingRbfConfig {
        &self.config
    }

    /// Number of samples currently in the window.
    pub fn n_points(&self) -> usize {
        self.core.as_ref().map_or(0, KernelWindow::len)
    }

    /// Dimension of the points (`None` before the first sample).
    pub fn dim(&self) -> Option<usize> {
        self.core.as_ref().map(KernelWindow::dim)
    }

    /// Add the sample `(x, y)` and refit (atomic: on error nothing changes).  The first sample
    /// fixes the dimension.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::DimensionMismatch`] for a point of another dimension than the
    /// stored ones; [`InterpolateError::InvalidInput`] for an empty point or a NaN / infinite
    /// coordinate or value; [`InterpolateError::NumericalInstability`] when the updated system
    /// violates the condition rule.
    pub fn update(&mut self, x: &[f64], y: f64) -> InterpolateResult<PointOutcome> {
        match self.core.as_mut() {
            Some(core) => core.push(x, y),
            None => {
                if x.is_empty() {
                    return Err(InterpolateError::InvalidInput {
                        message: "a point needs at least one coordinate".into(),
                    });
                }
                let mut core = Self::make_core(&self.config, x.len())?;
                let outcome = core.push(x, y)?;
                self.core = Some(core);
                Ok(outcome)
            }
        }
    }

    fn core(&self) -> InterpolateResult<&KernelWindow<f64>> {
        self.core
            .as_ref()
            .ok_or_else(|| InterpolateError::InvalidState("StreamingRbf has no data yet".into()))
    }

    /// `s(x)`, the value of the model at `x`.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidState`] before the first sample,
    /// [`InterpolateError::DimensionMismatch`] for a point of the wrong dimension.
    pub fn predict(&self, x: &[f64]) -> InterpolateResult<f64> {
        self.core()?.predict(x)
    }

    /// The power function `P(x) = sqrt(1 − φ(x)ᵀ (G + D)⁻¹ φ(x))`: the posterior standard
    /// deviation at `x` of a zero-mean Gaussian process with covariance `φ` (unit prior
    /// variance) observed at the window with noise variances `D`.  Dimensionless, in `[0, 1]`;
    /// a rounding-level negative radicand is reported as 0.
    pub fn power_function(&self, x: &[f64]) -> InterpolateResult<f64> {
        self.core()?.power_function(x)
    }

    /// The 1-norm condition number of `G + D` (exact up to 128 samples, a lower bound above;
    /// 0 before the first sample).
    pub fn condition_number(&self) -> f64 {
        self.core.as_ref().map_or(0.0, KernelWindow::condition)
    }

    /// The window, oldest sample first: the points (one `Vec` per point) and the values.
    pub fn window(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
        match &self.core {
            Some(core) => (
                (0..core.len()).map(|i| core.point(i).to_vec()).collect(),
                core.values().to_vec(),
            ),
            None => (Vec::new(), Vec::new()),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn config(window_size: usize, nugget: f64, forget_factor: f64) -> StreamingRbfConfig {
        StreamingRbfConfig {
            window_size,
            shape_param: 1.0,
            nugget,
            forget_factor,
        }
    }

    #[test]
    fn interpolates_the_window() {
        let mut rbf = StreamingRbf::new(config(20, 0.0, 1.0)).expect("config");
        for i in 0..10 {
            let xi = (i as f64) * PI / 9.0;
            rbf.update(&[xi], xi.sin()).expect("update");
        }
        assert_eq!(rbf.n_points(), 10);
        let (points, values) = rbf.window();
        for (p, v) in points.iter().zip(&values) {
            let s = rbf.predict(p).expect("predict");
            let tol = 64.0 * f64::EPSILON * rbf.condition_number() * v.abs().max(1.0);
            assert!((s - v).abs() <= tol, "{s} vs {v} (tol {tol:e})");
        }
    }

    #[test]
    fn window_eviction_keeps_the_newest_samples() {
        let mut rbf = StreamingRbf::new(config(5, 0.0, 1.0)).expect("config");
        for i in 0..10 {
            let xi = i as f64 * 0.1;
            rbf.update(&[xi], xi * xi).expect("update");
        }
        assert_eq!(rbf.n_points(), 5);
        let (points, _) = rbf.window();
        assert_eq!(points[0], vec![0.5]);
    }

    #[test]
    fn errors() {
        let mut rbf = StreamingRbf::new(StreamingRbfConfig::default()).expect("config");
        assert!(rbf.predict(&[0.5]).is_err());
        rbf.update(&[0.0, 1.0], 1.0)
            .expect("first point fixes the dimension");
        assert!(rbf.update(&[0.0], 1.0).is_err());
        assert!(rbf.predict(&[0.5]).is_err());
        assert!(rbf.update(&[0.5, f64::NAN], 1.0).is_err());
        assert_eq!(rbf.n_points(), 1);
        assert!(StreamingRbf::new(config(0, 0.0, 1.0)).is_err());
        assert!(StreamingRbf::new(config(5, 0.0, 0.9)).is_err());
        assert!(StreamingRbf::new(config(5, -1.0, 1.0)).is_err());
    }

    #[test]
    fn forgetting_fits_old_samples_more_loosely() {
        // Two conflicting samples next to each other: with forgetting the newer one wins.
        let mut forget = StreamingRbf::new(config(10, 0.1, 0.25)).expect("config");
        let mut plain = StreamingRbf::new(config(10, 0.1, 1.0)).expect("config");
        for rbf in [&mut forget, &mut plain] {
            rbf.update(&[0.0], 0.0).expect("old");
            rbf.update(&[0.01], 1.0).expect("new");
        }
        let f = forget.predict(&[0.005]).expect("predict");
        let p = plain.predict(&[0.005]).expect("predict");
        assert!(f > p, "forgetting must favour the newer sample: {f} vs {p}");
    }
}
