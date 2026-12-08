//! Streaming interpolation: models of the most recent points of a 1-D data stream
//!
//! Every type of this module keeps a **window** of the last `window_size` accepted samples
//! `(x, y)` (in order of arrival; a sample arriving at a full window removes the oldest one)
//! and, after every update, the exact model of that window — there is no lagging or
//! approximate model, and nothing in this module reads a clock.
//!
//! | Type | Model of the window |
//! |------|---------------------|
//! | [`OnlineSplineInterpolator`] | natural cubic spline ([`CubicSpline::new`]) of the window sorted by `x`; outside `[x_min, x_max]` the end cubic pieces are continued (as `scipy.interpolate.CubicSpline(x, y, bc_type='natural')`) |
//! | [`StreamingRBFInterpolator`] | Gaussian kernel interpolant / smoother `s(x) = Σ α_i exp(−((x − x_i)/w)²)`, `(K + λI) α = y`, with Cholesky updates and the power function as uncertainty |
//! | [`EnsembleStreamingInterpolator`] | fixed convex combination `Σ w_j s_j(x)` of member models that all see the same stream |
//!
//! Common policies:
//!
//! * **Duplicates.**  A sample whose `x` equals (`==`) that of a stored sample replaces it and
//!   becomes the newest sample ([`PointOutcome::ReplacedDuplicate`]).  Nearly coincident `x`
//!   are kept: the spline is defined for any distinct abscissae, and for the kernel model the
//!   condition rule decides.
//! * **Failures are explicit and atomic.**  A non-finite sample is an
//!   [`InterpolateError::InvalidInput`]; a kernel system whose 1-norm condition number exceeds
//!   `1/ε` is refused with [`InterpolateError::NumericalInstability`].  A refused update leaves
//!   the window and the model exactly as they were.
//! * **Uncertainty** is offered only by the kernel model, whose Gaussian-process interpretation
//!   defines one ([`StreamingRBFInterpolator::power_function`]); the spline and the ensemble
//!   have no probabilistic model and offer none.
//!
//! For multi-dimensional streams see [`crate::physics_informed::StreamingRbf`]; for a 1-D
//! kernel model with a choice of update strategy see
//! [`crate::streaming_online::OnlineRbfInterpolator`] (all three kernel types share one
//! implementation).
//!
//! [`CubicSpline::new`]: crate::spline::CubicSpline::new

use crate::error::{InterpolateError, InterpolateResult};
use crate::spline::CubicSpline;
use crate::streaming_online::{KernelWindow, RadialKernel};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::collections::VecDeque;
use std::fmt::Debug;

pub use crate::streaming_online::PointOutcome;

/// Configuration shared by the streaming interpolators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingConfig {
    /// Number of most recent samples the model is fitted to.  At least 2 for the spline (a
    /// natural cubic spline needs two points), at least 1 for the kernel model.
    pub window_size: usize,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self { window_size: 1_000 }
    }
}

/// Counters of a streaming interpolator (since construction or the last `reset`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamingStats {
    /// Samples accepted into the window (including those that replaced a duplicate).
    pub points_processed: usize,
    /// Accepted samples that replaced a stored sample with the same `x`.
    pub duplicates_replaced: usize,
    /// Samples removed from the window to keep its size (at a full window, or when the window
    /// size was reduced by `set_config`).
    pub points_evicted: usize,
    /// Number of times the model was refitted (once per accepted sample or window change).
    pub model_updates: usize,
    /// Current number of samples in the window.
    pub memory_usage: usize,
}

/// A sample of the stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingPoint<T> {
    /// x-coordinate
    pub x: T,
    /// value
    pub y: T,
}

impl<T> StreamingPoint<T> {
    /// The sample `(x, y)`.
    pub fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

/// Common interface of the streaming interpolators.
pub trait StreamingInterpolator<T: Float + Debug + FromPrimitive> {
    /// Add a sample and refit the model of the window.  Atomic: on error the window and the
    /// model are unchanged.
    fn add_point(&mut self, point: StreamingPoint<T>) -> InterpolateResult<PointOutcome>;

    /// Add samples one after the other with [`add_point`](Self::add_point).  Stops at the first
    /// error, which is returned; the samples before it remain added.
    fn add_points(&mut self, points: &[StreamingPoint<T>]) -> InterpolateResult<Vec<PointOutcome>> {
        points.iter().map(|&p| self.add_point(p)).collect()
    }

    /// Value of the current model at `x`.
    fn predict(&self, x: T) -> InterpolateResult<T>;

    /// [`predict`](Self::predict) at several points.
    fn predict_batch(&self, xvalues: &[T]) -> InterpolateResult<Vec<T>> {
        xvalues.iter().map(|&x| self.predict(x)).collect()
    }

    /// The samples of the window, oldest first.
    fn window(&self) -> Vec<StreamingPoint<T>>;

    /// Remove every sample and reset the counters.
    fn reset(&mut self);

    /// The counters.
    fn get_stats(&self) -> StreamingStats;

    /// The configuration.
    fn get_config(&self) -> &StreamingConfig;

    /// Change the configuration; a smaller window removes the oldest samples and refits.
    /// Atomic.
    fn set_config(&mut self, config: StreamingConfig) -> InterpolateResult<()>;

    /// A boxed copy (lets an ensemble roll its members back when one of them refuses a sample).
    fn boxed_clone(&self) -> Box<dyn StreamingInterpolator<T>>;
}

fn check_sample<T: Float>(point: &StreamingPoint<T>) -> InterpolateResult<()> {
    if point.x.is_finite() && point.y.is_finite() {
        Ok(())
    } else {
        Err(InterpolateError::InvalidInput {
            message: "the sample has a NaN or infinite coordinate or value".to_string(),
        })
    }
}

fn record(stats: &mut StreamingStats, outcome: PointOutcome, window: usize) {
    stats.points_processed += 1;
    stats.model_updates += 1;
    match outcome {
        PointOutcome::ReplacedDuplicate => stats.duplicates_replaced += 1,
        PointOutcome::AddedEvictingOldest => stats.points_evicted += 1,
        PointOutcome::Added => {}
    }
    stats.memory_usage = window;
}

// ---------------------------------------------------------------------------------------------
// Natural cubic spline of the window
// ---------------------------------------------------------------------------------------------

/// Natural cubic spline of the most recent `window_size` samples.
///
/// After every update the model is [`CubicSpline::new`](crate::spline::CubicSpline::new) (natural
/// boundary conditions, `S'' = 0` at both ends) of the window sorted by `x`; two samples give the
/// straight line through them.  Outside `[x_min, x_max]` of the window the first / last cubic
/// piece is continued, as `scipy.interpolate.CubicSpline(x, y, bc_type='natural')` does with its
/// default `extrapolate=True` (the continuation of a cubic grows like `|x|³`: use it near the
/// data only).  With fewer than two samples there is no spline and `predict` is an error.
/// Refitting costs `O(n log n)` per sample (sorting the window and the tridiagonal solve).
#[derive(Debug, Clone)]
pub struct OnlineSplineInterpolator<T: InterpolationFloat> {
    config: StreamingConfig,
    /// arrival order, oldest first
    window: VecDeque<StreamingPoint<T>>,
    spline: Option<CubicSpline<T>>,
    stats: StreamingStats,
}

impl<T: InterpolationFloat> OnlineSplineInterpolator<T> {
    /// An empty interpolator.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] when `config.window_size < 2`.
    pub fn new(config: StreamingConfig) -> InterpolateResult<Self> {
        Self::check_config(&config)?;
        Ok(Self {
            config,
            window: VecDeque::new(),
            spline: None,
            stats: StreamingStats::default(),
        })
    }

    fn check_config(config: &StreamingConfig) -> InterpolateResult<()> {
        if config.window_size < 2 {
            return Err(InterpolateError::InvalidInput {
                message: format!(
                    "a natural cubic spline needs a window of at least 2 samples, got {}",
                    config.window_size
                ),
            });
        }
        Ok(())
    }

    fn fit(window: &VecDeque<StreamingPoint<T>>) -> InterpolateResult<Option<CubicSpline<T>>> {
        if window.len() < 2 {
            return Ok(None);
        }
        let mut sorted: Vec<StreamingPoint<T>> = window.iter().copied().collect();
        // the coordinates are finite (checked on entry) and distinct (duplicates are replaced)
        sorted.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
        let x = Array1::from_iter(sorted.iter().map(|p| p.x));
        let y = Array1::from_iter(sorted.iter().map(|p| p.y));
        CubicSpline::new(&x.view(), &y.view()).map(Some)
    }

    /// The current spline (`None` with fewer than two samples).
    pub fn spline(&self) -> Option<&CubicSpline<T>> {
        self.spline.as_ref()
    }

    fn evaluate(spline: &CubicSpline<T>, x: T) -> InterpolateResult<T> {
        let xs = spline.x();
        let (first, last) = (xs[0], xs[xs.len() - 1]);
        let end = if x < first {
            first
        } else if x > last {
            last
        } else {
            return spline.evaluate(x);
        };
        // continuation of the end piece: its Taylor polynomial at the end knot (exact for a cubic)
        let d = spline.derivatives_all(end, 3)?;
        let h = x - end;
        let two = T::one() + T::one();
        let six = two + two + two;
        Ok(d[0] + h * (d[1] + h * (d[2] / two + h * d[3] / six)))
    }
}

impl<T: InterpolationFloat> StreamingInterpolator<T> for OnlineSplineInterpolator<T> {
    fn add_point(&mut self, point: StreamingPoint<T>) -> InterpolateResult<PointOutcome> {
        check_sample(&point)?;
        let mut window = self.window.clone();
        let outcome = if let Some(i) = window.iter().position(|p| p.x == point.x) {
            window.remove(i);
            PointOutcome::ReplacedDuplicate
        } else if window.len() >= self.config.window_size {
            window.pop_front();
            PointOutcome::AddedEvictingOldest
        } else {
            PointOutcome::Added
        };
        window.push_back(point);
        let spline = Self::fit(&window)?;
        self.window = window;
        self.spline = spline;
        record(&mut self.stats, outcome, self.window.len());
        Ok(outcome)
    }

    fn predict(&self, x: T) -> InterpolateResult<T> {
        if !x.is_finite() {
            return Err(InterpolateError::InvalidInput {
                message: "the query is NaN or infinite".to_string(),
            });
        }
        let spline = self.spline.as_ref().ok_or_else(|| {
            InterpolateError::InsufficientData(format!(
                "a natural cubic spline needs at least 2 samples, the window holds {}",
                self.window.len()
            ))
        })?;
        Self::evaluate(spline, x)
    }

    fn window(&self) -> Vec<StreamingPoint<T>> {
        self.window.iter().copied().collect()
    }

    fn reset(&mut self) {
        self.window.clear();
        self.spline = None;
        self.stats = StreamingStats::default();
    }

    fn get_stats(&self) -> StreamingStats {
        self.stats.clone()
    }

    fn get_config(&self) -> &StreamingConfig {
        &self.config
    }

    fn set_config(&mut self, config: StreamingConfig) -> InterpolateResult<()> {
        Self::check_config(&config)?;
        let mut window = self.window.clone();
        let excess = window.len().saturating_sub(config.window_size);
        window.drain(..excess);
        let spline = if excess > 0 {
            Self::fit(&window)?
        } else {
            self.spline.clone()
        };
        self.window = window;
        self.spline = spline;
        self.config = config;
        if excess > 0 {
            self.stats.points_evicted += excess;
            self.stats.model_updates += 1;
        }
        self.stats.memory_usage = self.window.len();
        Ok(())
    }

    fn boxed_clone(&self) -> Box<dyn StreamingInterpolator<T>> {
        Box::new(self.clone())
    }
}

/// A natural cubic spline interpolator of the last `config.window_size` samples (default
/// configuration: 1000 samples).
///
/// # Errors
///
/// As [`OnlineSplineInterpolator::new`].
pub fn make_online_spline_interpolator<T: InterpolationFloat>(
    config: Option<StreamingConfig>,
) -> InterpolateResult<OnlineSplineInterpolator<T>> {
    OnlineSplineInterpolator::new(config.unwrap_or_default())
}

// ---------------------------------------------------------------------------------------------
// Gaussian kernel model of the window
// ---------------------------------------------------------------------------------------------

/// Gaussian kernel interpolant / smoother of the most recent `window_size` samples.
///
/// After every update the model is
///
/// ```text
/// s(x) = Σ_i α_i exp(−((x − x_i) / w)²),     (K + λ I) α = y,     K_ij = exp(−((x_i − x_j) / w)²)
/// ```
///
/// with the kernel width `w > 0` (units of `x`) and the nugget `λ ≥ 0` (units of the kernel,
/// whose diagonal is 1): `λ = 0` interpolates the window, `λ > 0` is kernel ridge regression.
/// The Cholesky factor of `K + λ I` is extended by one row per new sample and updated by plane
/// rotations when a sample leaves the window (`O(n²)`; a factorization from scratch after every
/// `n` removals), see [`streaming_online`](crate::streaming_online).  After every change the
/// 1-norm condition number of `K + λ I` is computed (exact up to 128 samples, `O(n³)`; a lower
/// bound above) and a sample that would push it above `1/ε` is refused with
/// [`InterpolateError::NumericalInstability`] (the window stays as it was).  Densely sampled data
/// with a wide kernel reach that limit after a few samples: use a smaller width or a positive
/// nugget.
#[derive(Debug, Clone)]
pub struct StreamingRBFInterpolator<T: InterpolationFloat> {
    config: StreamingConfig,
    kernel_width: T,
    core: KernelWindow<T>,
    stats: StreamingStats,
}

impl<T: InterpolationFloat> StreamingRBFInterpolator<T> {
    /// An empty interpolator with kernel width `kernel_width` and nugget 0 (interpolation).
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] when the width is not finite and positive or
    /// `config.window_size` is 0.
    pub fn new(config: StreamingConfig, kernel_width: T) -> InterpolateResult<Self> {
        Self::with_nugget(config, kernel_width, T::zero())
    }

    /// An empty interpolator with kernel width `kernel_width` and nugget `nugget ≥ 0`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), and for a negative or non-finite nugget.
    pub fn with_nugget(
        config: StreamingConfig,
        kernel_width: T,
        nugget: T,
    ) -> InterpolateResult<Self> {
        let core = KernelWindow::new(
            RadialKernel::GaussianWidth(kernel_width),
            1,
            config.window_size,
            nugget,
            T::one(),
            false,
        )?;
        Ok(Self {
            config,
            kernel_width,
            core,
            stats: StreamingStats::default(),
        })
    }

    /// The kernel width `w`.
    pub fn kernel_width(&self) -> T {
        self.kernel_width
    }

    /// The nugget `λ`.
    pub fn nugget(&self) -> T {
        self.core.nugget()
    }

    /// The power function `P(x) = sqrt(1 − k(x)ᵀ (K + λ I)⁻¹ k(x))`, `k(x)_i = exp(−((x −
    /// x_i)/w)²)`: the posterior standard deviation at `x` of a zero-mean Gaussian process with
    /// covariance `exp(−(r/w)²)` (unit prior variance) observed at the window with noise
    /// variance `λ`.  Dimensionless, in `[0, 1]`: 0 at a sample when `λ = 0`, tending to 1 far
    /// from the data; multiply by the standard deviation of the process for units of `y`.  For
    /// `λ = 0` it bounds the error of the interpolant for every function `f` of the native
    /// space of the kernel, `|f(x) − s(x)| ≤ P(x) ‖f‖`.  A rounding-level negative radicand is
    /// reported as 0.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InsufficientData`] while the window is empty.
    pub fn power_function(&self, x: T) -> InterpolateResult<T> {
        self.core.power_function(&[x])
    }

    /// The 1-norm condition number `‖K + λI‖₁ ‖(K + λI)⁻¹‖₁` of the current system (exact up
    /// to 128 samples, a lower bound above; 0 for an empty window).
    pub fn condition_number(&self) -> T {
        self.core.condition()
    }

    /// The coefficients `α` (window order, oldest first).
    pub fn coefficients(&self) -> &[T] {
        self.core.coefficients()
    }
}

impl<T: InterpolationFloat> StreamingInterpolator<T> for StreamingRBFInterpolator<T> {
    fn add_point(&mut self, point: StreamingPoint<T>) -> InterpolateResult<PointOutcome> {
        check_sample(&point)?;
        let outcome = self.core.push(&[point.x], point.y)?;
        record(&mut self.stats, outcome, self.core.len());
        Ok(outcome)
    }

    fn predict(&self, x: T) -> InterpolateResult<T> {
        self.core.predict(&[x])
    }

    fn window(&self) -> Vec<StreamingPoint<T>> {
        self.core
            .points()
            .iter()
            .zip(self.core.values())
            .map(|(&x, &y)| StreamingPoint::new(x, y))
            .collect()
    }

    fn reset(&mut self) {
        self.core.clear();
        self.stats = StreamingStats::default();
    }

    fn get_stats(&self) -> StreamingStats {
        self.stats.clone()
    }

    fn get_config(&self) -> &StreamingConfig {
        &self.config
    }

    fn set_config(&mut self, config: StreamingConfig) -> InterpolateResult<()> {
        let before = self.core.len();
        self.core.set_capacity(config.window_size)?;
        let excess = before - self.core.len();
        if excess > 0 {
            self.stats.points_evicted += excess;
            self.stats.model_updates += 1;
        }
        self.stats.memory_usage = self.core.len();
        self.config = config;
        Ok(())
    }

    fn boxed_clone(&self) -> Box<dyn StreamingInterpolator<T>> {
        Box::new(self.clone())
    }
}

/// A Gaussian kernel interpolator (nugget 0) of the last `config.window_size` samples (default
/// configuration: 1000 samples) with kernel width `kernel_width` (units of `x`; there is no
/// default width, as no width suits every scale of data).
///
/// # Errors
///
/// As [`StreamingRBFInterpolator::new`].
pub fn make_streaming_rbf_interpolator<T: InterpolationFloat>(
    config: Option<StreamingConfig>,
    kernel_width: T,
) -> InterpolateResult<StreamingRBFInterpolator<T>> {
    StreamingRBFInterpolator::new(config.unwrap_or_default(), kernel_width)
}

// ---------------------------------------------------------------------------------------------
// Ensemble
// ---------------------------------------------------------------------------------------------

/// Fixed convex combination of streaming models: `s(x) = Σ_j w_j s_j(x)` with the weights
/// normalised to sum 1.
///
/// Every member receives every sample; the configuration of the ensemble (the window size) is
/// imposed on all members, so they model the same window.  A sample is added atomically: if
/// one member refuses it, the members that had already accepted it are rolled back and the
/// error is returned.  The returned [`PointOutcome`] is that of the first member (all members
/// apply the same window and duplicate policy).  The ensemble offers no uncertainty: the
/// spread of the member predictions is not the variance of any model.
pub struct EnsembleStreamingInterpolator<T: InterpolationFloat> {
    config: StreamingConfig,
    methods: Vec<Box<dyn StreamingInterpolator<T>>>,
    weights: Vec<T>,
    stats: StreamingStats,
}

impl<T: InterpolationFloat> EnsembleStreamingInterpolator<T> {
    /// Combine `methods` with `weights` (default: equal weights), imposing `config` on every
    /// member.
    ///
    /// # Errors
    ///
    /// [`InterpolateError::InvalidInput`] for an empty list of methods, a weight vector of
    /// another length, a negative or non-finite weight or weights that sum to 0; the error of a
    /// member that does not accept `config`.
    pub fn new(
        config: StreamingConfig,
        methods: Vec<Box<dyn StreamingInterpolator<T>>>,
        weights: Option<Array1<f64>>,
    ) -> InterpolateResult<Self> {
        let n_methods = methods.len();
        if n_methods == 0 {
            return Err(InterpolateError::invalid_input(
                "At least one method required".to_string(),
            ));
        }
        let weights = weights.unwrap_or_else(|| Array1::from_elem(n_methods, 1.0));
        if weights.len() != n_methods {
            return Err(InterpolateError::invalid_input(format!(
                "{} weights for {} methods",
                weights.len(),
                n_methods
            )));
        }
        if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
            return Err(InterpolateError::invalid_input(
                "the weights must be finite and non-negative".to_string(),
            ));
        }
        let total: f64 = weights.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "the weights must have a positive finite sum".to_string(),
            ));
        }
        let weights = weights
            .iter()
            .map(|&w| {
                T::from_f64(w / total).ok_or_else(|| {
                    InterpolateError::invalid_input("a weight is not representable".to_string())
                })
            })
            .collect::<InterpolateResult<Vec<T>>>()?;
        let mut methods = methods;
        for method in &mut methods {
            method.set_config(config.clone())?;
        }
        Ok(Self {
            config,
            methods,
            weights,
            stats: StreamingStats::default(),
        })
    }

    /// The normalised weights.
    pub fn weights(&self) -> &[T] {
        &self.weights
    }

    /// Number of members.
    pub fn n_methods(&self) -> usize {
        self.methods.len()
    }

    /// Member `i` (`None` out of range).
    pub fn method(&self, i: usize) -> Option<&dyn StreamingInterpolator<T>> {
        self.methods.get(i).map(|m| m.as_ref())
    }
}

impl<T: InterpolationFloat> StreamingInterpolator<T> for EnsembleStreamingInterpolator<T> {
    fn add_point(&mut self, point: StreamingPoint<T>) -> InterpolateResult<PointOutcome> {
        check_sample(&point)?;
        let mut updated: Vec<Box<dyn StreamingInterpolator<T>>> =
            self.methods.iter().map(|m| m.boxed_clone()).collect();
        let mut outcome = None;
        for method in &mut updated {
            let o = method.add_point(point)?;
            outcome.get_or_insert(o);
        }
        let outcome = outcome.unwrap_or(PointOutcome::Added);
        self.methods = updated;
        let len = self.methods.first().map_or(0, |m| m.window().len());
        record(&mut self.stats, outcome, len);
        Ok(outcome)
    }

    fn predict(&self, x: T) -> InterpolateResult<T> {
        let mut sum = T::zero();
        for (method, &w) in self.methods.iter().zip(&self.weights) {
            sum += w * method.predict(x)?;
        }
        Ok(sum)
    }

    fn window(&self) -> Vec<StreamingPoint<T>> {
        self.methods.first().map_or_else(Vec::new, |m| m.window())
    }

    fn reset(&mut self) {
        for method in &mut self.methods {
            method.reset();
        }
        self.stats = StreamingStats::default();
    }

    fn get_stats(&self) -> StreamingStats {
        self.stats.clone()
    }

    fn get_config(&self) -> &StreamingConfig {
        &self.config
    }

    fn set_config(&mut self, config: StreamingConfig) -> InterpolateResult<()> {
        let mut updated: Vec<Box<dyn StreamingInterpolator<T>>> =
            self.methods.iter().map(|m| m.boxed_clone()).collect();
        for method in &mut updated {
            method.set_config(config.clone())?;
        }
        let before = self.window().len();
        self.methods = updated;
        let after = self.window().len();
        if after < before {
            self.stats.points_evicted += before - after;
            self.stats.model_updates += 1;
        }
        self.stats.memory_usage = after;
        self.config = config;
        Ok(())
    }

    fn boxed_clone(&self) -> Box<dyn StreamingInterpolator<T>> {
        Box::new(Self {
            config: self.config.clone(),
            methods: self.methods.iter().map(|m| m.boxed_clone()).collect(),
            weights: self.weights.clone(),
            stats: self.stats.clone(),
        })
    }
}

/// An ensemble of a natural cubic spline and a Gaussian kernel interpolator of width
/// `kernel_width`, both on the window of `config` (default: 1000 samples), with `weights`
/// (default: equal).
///
/// # Errors
///
/// As [`OnlineSplineInterpolator::new`], [`StreamingRBFInterpolator::new`] and
/// [`EnsembleStreamingInterpolator::new`].
pub fn make_ensemble_streaming_interpolator<T: InterpolationFloat>(
    config: Option<StreamingConfig>,
    kernel_width: T,
    weights: Option<Array1<f64>>,
) -> InterpolateResult<EnsembleStreamingInterpolator<T>> {
    let config = config.unwrap_or_default();
    let methods: Vec<Box<dyn StreamingInterpolator<T>>> = vec![
        Box::new(OnlineSplineInterpolator::new(config.clone())?),
        Box::new(StreamingRBFInterpolator::new(config.clone(), kernel_width)?),
    ];
    EnsembleStreamingInterpolator::new(config, methods, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(window_size: usize) -> StreamingConfig {
        StreamingConfig { window_size }
    }

    #[test]
    fn spline_is_the_natural_spline_of_the_window() {
        let mut interp = make_online_spline_interpolator::<f64>(Some(config(10))).expect("new");
        assert!(interp.predict(0.5).is_err(), "no spline without data");
        interp
            .add_point(StreamingPoint::new(0.0, 0.0))
            .expect("add");
        assert!(interp.predict(0.5).is_err(), "no spline with one sample");
        interp
            .add_point(StreamingPoint::new(2.0, 4.0))
            .expect("add");
        // two samples: the straight line, also outside the data
        assert!((interp.predict(0.5).expect("p") - 1.0).abs() < 1e-15);
        assert!((interp.predict(3.0).expect("p") - 6.0).abs() < 1e-14);
        interp
            .add_point(StreamingPoint::new(1.0, 1.0))
            .expect("add");
        // natural spline through (0,0), (1,1), (2,4): M1 = 3, S(1.5) = 2.3125, and the
        // continued last piece gives S(2.5) = 4 + 3.5/2 - 3/48 = 5.6875
        assert!((interp.predict(1.5).expect("p") - 2.3125).abs() < 1e-14);
        assert!((interp.predict(2.5).expect("p") - 5.6875).abs() < 1e-14);
        assert_eq!(interp.get_stats().points_processed, 3);
    }

    #[test]
    fn spline_replaces_duplicates() {
        let mut interp = make_online_spline_interpolator::<f64>(Some(config(4))).expect("new");
        for (x, y) in [(0.0, 1.0), (1.0, 2.0), (2.0, 0.5)] {
            interp.add_point(StreamingPoint::new(x, y)).expect("add");
        }
        let outcome = interp
            .add_point(StreamingPoint::new(1.0, 3.0))
            .expect("add");
        assert_eq!(outcome, PointOutcome::ReplacedDuplicate);
        assert_eq!(interp.predict(1.0).expect("p"), 3.0);
        assert_eq!(interp.window().len(), 3);
        assert_eq!(interp.get_stats().duplicates_replaced, 1);
    }

    #[test]
    fn rbf_interpolates_and_offers_the_power_function() {
        let mut interp = make_streaming_rbf_interpolator::<f64>(None, 0.5).expect("new");
        interp
            .add_point(StreamingPoint::new(0.0, 0.0))
            .expect("add");
        interp
            .add_point(StreamingPoint::new(1.0, 1.0))
            .expect("add");
        assert!((interp.predict(1.0).expect("p") - 1.0).abs() < 1e-14);
        assert!(interp.power_function(1.0).expect("P") < 1e-6);
        assert!(interp.power_function(10.0).expect("P") > 1.0 - 1e-12);
        assert!(make_streaming_rbf_interpolator::<f64>(None, 0.0).is_err());
    }

    #[test]
    fn ensemble_rolls_back_when_a_member_refuses() {
        // the kernel member refuses x = 1 + 2^-32 (condition number ~1e19); the spline would
        // accept it, but must be rolled back
        let mut ensemble =
            make_ensemble_streaming_interpolator::<f64>(Some(config(8)), 1.0, None).expect("new");
        assert_eq!(ensemble.n_methods(), 2);
        for (x, y) in [(0.0, 1.0), (1.0, 0.5), (2.0, 1.5)] {
            ensemble.add_point(StreamingPoint::new(x, y)).expect("add");
        }
        let before = ensemble.predict(1.5).expect("p");
        let err = ensemble
            .add_point(StreamingPoint::new(1.0 + 2f64.powi(-32), 0.75))
            .expect_err("refused");
        assert!(matches!(err, InterpolateError::NumericalInstability { .. }));
        for i in 0..2 {
            assert_eq!(ensemble.method(i).map(|m| m.window().len()), Some(3));
        }
        assert_eq!(ensemble.predict(1.5).expect("p"), before);
        assert_eq!(ensemble.get_stats().points_processed, 3);
    }

    #[test]
    fn ensemble_weights_are_validated_and_normalised() {
        let make = |w: Vec<f64>| {
            make_ensemble_streaming_interpolator::<f64>(None, 1.0, Some(Array1::from(w)))
        };
        assert!(make(vec![1.0]).is_err());
        assert!(make(vec![-1.0, 2.0]).is_err());
        assert!(make(vec![0.0, 0.0]).is_err());
        assert!(make(vec![f64::NAN, 1.0]).is_err());
        let e = make(vec![1.0, 3.0]).expect("valid");
        assert_eq!(e.weights(), &[0.25, 0.75]);
    }
}
