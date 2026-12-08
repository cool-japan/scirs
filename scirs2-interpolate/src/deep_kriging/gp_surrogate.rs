//! Gaussian Process Surrogate Model
//!
//! Full GP regression with Cholesky-based inference, marginal log-likelihood
//! computation, hyperparameter optimisation, and acquisition functions for
//! Bayesian optimisation.
//!
//! ## The model
//!
//! A **zero-mean** Gaussian process prior with covariance `k` (see
//! [`KernelType`]): the targets are used as given, they are neither centred nor
//! scaled, so far from the data the posterior mean returns to 0, not to the
//! mean of the data.  Add a constant to the data (or subtract the mean before
//! fitting) when a non-zero level is wanted.  The `n` observations carry
//! independent Gaussian noise of variance `noise`, added to the diagonal:
//! `K = k(X, X) + noise * I`, `k* = k(X, x*)`, `K = L L^T` (Cholesky).
//!
//! | quantity | formula |
//! |---|---|
//! | posterior mean | `mu(x*) = k*^T K^-1 y` |
//! | latent variance | `k(x*, x*) - k*^T K^-1 k*` |
//! | predictive variance (returned by `predict`) | latent variance `+ noise` |
//! | log marginal likelihood | `-1/2 (y^T K^-1 y + log det K + n log 2 pi)` |
//!
//! The predictive variance is the variance of a new *noisy observation*
//! `y* = f(x*) + eps`; subtract [`GaussianProcessSurrogate::noise`] to get the
//! variance of the latent function.  Round-off can make the subtraction
//! `k(x*, x*) + noise - |L^-1 k*|^2` slightly negative; it is then clamped to 0
//! (the only clamp; a matrix that is not positive definite is an error).
//!
//! No jitter is ever added: if `K` is not numerically positive definite (for
//! instance duplicate points with `noise = 0`), `fit` returns an error.  The
//! `noise` of the configuration *is* the documented, explicit jitter.
//!
//! ## Key features
//!
//! - Multiple kernel functions (SE, Matern 1/2, 3/2, 5/2, Rational Quadratic)
//! - Cholesky-based O(n^3) inference
//! - Predictive mean **and** variance
//! - Marginal log-likelihood for model comparison / hyperparameter tuning
//! - Acquisition functions: EI, PI, UCB, LCB
//! - `suggest_next_point` for Bayesian optimisation loops
//!
//! ## References
//!
//! - Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for
//!   Machine Learning*. MIT Press.

use super::types::{AcquisitionFunction, GPSurrogateConfig, KernelType, SurrogateResult};
use crate::error::{InterpolateError, InterpolateResult};

// ---------------------------------------------------------------------------
// Gaussian Process Surrogate
// ---------------------------------------------------------------------------

/// Gaussian process surrogate model for interpolation and Bayesian optimisation.
///
/// After fitting, the model stores the Cholesky factor of the kernel matrix
/// and the weights `alpha = L^T \ (L \ y)` so that prediction is O(n) per
/// query point.  See the [module documentation](self) for the exact model.
#[derive(Debug, Clone)]
pub struct GaussianProcessSurrogate {
    /// Training data locations (n x d).
    train_x: Vec<Vec<f64>>,
    /// Training target values (n,).
    train_y: Vec<f64>,
    /// Kernel specification.
    kernel: KernelType,
    /// Observation noise variance.
    noise: f64,
    /// Lower-triangular Cholesky factor L of (K + noise*I), row-major.
    chol_l: Vec<f64>,
    /// Weights alpha = L^T \ (L \ y).
    alpha: Vec<f64>,
    /// Number of training points.
    n: usize,
    /// Input dimensionality.
    dim: usize,
    /// Log-marginal-likelihood (cached after fitting).
    log_marginal_likelihood: f64,
}

/// Cholesky factor, weights and log marginal likelihood of one `(kernel, noise)`.
struct Factorisation {
    chol_l: Vec<f64>,
    alpha: Vec<f64>,
    log_marginal_likelihood: f64,
}

impl GaussianProcessSurrogate {
    /// Fit a Gaussian process to training data.
    ///
    /// With `config.optimize_hyperparams = false` the kernel and noise of the
    /// configuration are used as they are.  With `true`, lengthscale, signal
    /// variance and noise (the kernel family, `nu` of the Matern kernel and
    /// `alpha` of the rational quadratic kernel stay fixed) are chosen by
    /// maximising the log marginal likelihood: see
    /// `GPSurrogateConfig::n_restarts` and
    /// `GPSurrogateConfig::max_opt_iterations`.  The optimised model never
    /// has a lower likelihood than the configured hyperparameters.
    ///
    /// # Errors
    ///
    /// Empty or inconsistent data (ragged points, non-finite entries), an
    /// invalid kernel (non-positive lengthscale / variance / alpha, a Matern
    /// `nu` other than 0.5, 1.5, 2.5), a negative or non-finite noise, or a
    /// kernel matrix that is not numerically positive definite (with
    /// optimisation: no hyperparameters in the search box give one).
    pub fn fit(
        train_x: Vec<Vec<f64>>,
        train_y: Vec<f64>,
        config: GPSurrogateConfig,
    ) -> InterpolateResult<Self> {
        if train_x.is_empty() {
            return Err(InterpolateError::invalid_input(
                "GP surrogate requires at least one training point",
            ));
        }
        if train_y.len() != train_x.len() {
            return Err(InterpolateError::shape_mismatch(
                format!("{}", train_x.len()),
                format!("{}", train_y.len()),
                "train_y",
            ));
        }

        let dim = train_x[0].len();
        if dim == 0 || train_x.iter().any(|p| p.len() != dim) {
            return Err(InterpolateError::invalid_input(
                "every training point needs the same, non-zero number of coordinates",
            ));
        }
        if train_x.iter().flatten().any(|v| !v.is_finite())
            || train_y.iter().any(|v| !v.is_finite())
        {
            return Err(InterpolateError::invalid_input(
                "training points and targets must be finite",
            ));
        }
        config.kernel.validate()?;
        validate_noise(config.noise)?;

        if config.optimize_hyperparams {
            Self::fit_with_optimization(train_x, train_y, dim, config)
        } else {
            Self::fit_internal(train_x, train_y, dim, config.kernel, config.noise)
        }
    }

    /// Internal fit with fixed hyperparameters.
    fn fit_internal(
        train_x: Vec<Vec<f64>>,
        train_y: Vec<f64>,
        dim: usize,
        kernel: KernelType,
        noise: f64,
    ) -> InterpolateResult<Self> {
        let n = train_x.len();
        let f = factorise(&train_x, &train_y, &kernel, noise)?;
        Ok(Self {
            train_x,
            train_y,
            kernel,
            noise,
            chol_l: f.chol_l,
            alpha: f.alpha,
            n,
            dim,
            log_marginal_likelihood: f.log_marginal_likelihood,
        })
    }

    /// Fit with hyperparameter optimisation (multi-start Nelder-Mead on the
    /// log marginal likelihood, see `optimise_hyperparameters`).
    fn fit_with_optimization(
        train_x: Vec<Vec<f64>>,
        train_y: Vec<f64>,
        dim: usize,
        config: GPSurrogateConfig,
    ) -> InterpolateResult<Self> {
        let (kernel, noise) = optimise_hyperparameters(&train_x, &train_y, &config)?;
        Self::fit_internal(train_x, train_y, dim, kernel, noise)
    }

    /// Predict at a single query point.
    ///
    /// Returns `(mean, variance)`: the posterior mean `k*^T K^-1 y` and the
    /// **predictive** variance of a new noisy observation, i.e. the latent
    /// posterior variance plus [`GaussianProcessSurrogate::noise`], clamped at
    /// 0 against round-off (see the [module documentation](self)).
    ///
    /// # Errors
    ///
    /// The query has the wrong dimension or a non-finite coordinate.
    pub fn predict(&self, x: &[f64]) -> InterpolateResult<(f64, f64)> {
        if x.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected dim {}, got {}",
                self.dim,
                x.len()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "query coordinates must be finite",
            ));
        }

        // k* = [k(x, x_1), ..., k(x, x_n)]
        let k_star: Vec<f64> = self
            .train_x
            .iter()
            .map(|xi| self.kernel.evaluate(x, xi))
            .collect();

        // Predictive mean: mu* = k*^T alpha
        let mean: f64 = k_star
            .iter()
            .zip(self.alpha.iter())
            .map(|(k, a)| k * a)
            .sum();

        // Predictive variance: k(x,x) + noise - v^T v where v = L \ k*
        let k_xx = self.kernel.evaluate(x, x) + self.noise;
        let v = forward_solve(&self.chol_l, &k_star, self.n);
        let v_sq: f64 = v.iter().map(|vi| vi * vi).sum();
        let variance = (k_xx - v_sq).max(0.0);

        Ok((mean, variance))
    }

    /// Predict at multiple query points.
    pub fn predict_batch(&self, points: &[Vec<f64>]) -> InterpolateResult<SurrogateResult> {
        let mut predictions = Vec::with_capacity(points.len());
        let mut variances = Vec::with_capacity(points.len());

        for p in points {
            let (mean, var) = self.predict(p)?;
            predictions.push(mean);
            variances.push(var);
        }

        let hyperparameters = self.hyperparameter_vector();

        Ok(SurrogateResult {
            predictions,
            variances,
            hyperparameters,
        })
    }

    /// Return the cached log-marginal-likelihood
    /// `-1/2 (y^T K^-1 y + log det K + n log 2 pi)`.
    pub fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Evaluate an acquisition function at a query point.
    ///
    /// `f_best` is the best (minimum) observed value so far.  The posterior
    /// mean and the predictive standard deviation of [`predict`](Self::predict)
    /// are passed to [`AcquisitionFunction::value`], which documents the
    /// conventions (EI, PI and LCB are for minimisation, UCB for maximisation)
    /// and the limit of a vanishing standard deviation.
    pub fn acquisition(
        &self,
        x: &[f64],
        acq: AcquisitionFunction,
        f_best: f64,
    ) -> InterpolateResult<f64> {
        let (mean, variance) = self.predict(x)?;
        acq.value(mean, variance.sqrt(), f_best)
    }

    /// Suggest the next evaluation point by maximising the acquisition function.
    ///
    /// Searches a regular grid over `bounds` (`[lower, upper]` per dimension)
    /// with `ceil(n_candidates^(1/d))` (at least 2) points per dimension, the
    /// first dimension varying slowest; the first grid point with the largest
    /// value wins.  EI, PI and UCB are maximised; LCB is minimised.
    ///
    /// # Errors
    ///
    /// Wrong number of bounds, a bound that is not finite or has `lower >
    /// upper`, `n_candidates = 0`, a grid too large to enumerate, or an error
    /// of the acquisition function at a candidate.
    pub fn suggest_next_point(
        &self,
        bounds: &[(f64, f64)],
        acq: AcquisitionFunction,
        f_best: f64,
        n_candidates: usize,
    ) -> InterpolateResult<Vec<f64>> {
        if bounds.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "bounds dim {} != data dim {}",
                bounds.len(),
                self.dim
            )));
        }
        if bounds
            .iter()
            .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
        {
            return Err(InterpolateError::invalid_input(
                "every bound must be finite with lower <= upper",
            ));
        }
        if n_candidates == 0 {
            return Err(InterpolateError::invalid_input(
                "n_candidates must be at least 1",
            ));
        }

        let n_per_dim = ((n_candidates as f64).powf(1.0 / self.dim as f64).ceil() as usize).max(2);
        let total = u32::try_from(self.dim)
            .ok()
            .and_then(|d| n_per_dim.checked_pow(d))
            .filter(|&t| t <= 100_000_000)
            .ok_or_else(|| {
                InterpolateError::invalid_input("the candidate grid is too large to enumerate")
            })?;

        // LCB is minimised: maximise its negative.
        let negate = matches!(acq, AcquisitionFunction::LCB(_));
        let mut best: Option<(f64, Vec<f64>)> = None;
        let mut candidate = vec![0.0; self.dim];
        for flat in 0..total {
            // mixed-radix digits of `flat`, the first dimension the most significant
            let mut rest = flat;
            for d in (0..self.dim).rev() {
                let i = rest % n_per_dim;
                rest /= n_per_dim;
                let (lo, hi) = bounds[d];
                let t = i as f64 / (n_per_dim - 1) as f64;
                candidate[d] = lo + t * (hi - lo);
            }
            let value = self.acquisition(&candidate, acq, f_best)?;
            let value = if negate { -value } else { value };
            if best.as_ref().is_none_or(|(b, _)| value > *b) {
                best = Some((value, candidate.clone()));
            }
        }
        best.map(|(_, point)| point)
            .ok_or_else(|| InterpolateError::ComputationError("the candidate grid is empty".into()))
    }

    /// Return kernel and noise as a flat vector.
    pub fn hyperparameter_vector(&self) -> Vec<f64> {
        #[allow(unreachable_patterns)]
        match self.kernel {
            KernelType::SquaredExponential {
                lengthscale,
                variance,
            } => vec![lengthscale, variance, self.noise],
            KernelType::Matern {
                nu,
                lengthscale,
                variance,
            } => vec![nu, lengthscale, variance, self.noise],
            KernelType::RationalQuadratic {
                alpha,
                lengthscale,
                variance,
            } => vec![alpha, lengthscale, variance, self.noise],
            _ => vec![self.noise],
        }
    }

    /// Access the fitted kernel.
    pub fn kernel(&self) -> &KernelType {
        &self.kernel
    }

    /// Access the noise variance.
    pub fn noise(&self) -> f64 {
        self.noise
    }

    /// Number of training points.
    pub fn n_train(&self) -> usize {
        self.n
    }

    /// Input dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The training targets the model was fitted to.
    pub fn train_targets(&self) -> &[f64] {
        &self.train_y
    }
}

fn validate_noise(noise: f64) -> InterpolateResult<()> {
    if noise.is_finite() && noise >= 0.0 {
        Ok(())
    } else {
        Err(InterpolateError::invalid_input(
            "noise variance must be finite and non-negative",
        ))
    }
}

/// Build `K + noise I`, factorise it and compute `alpha` and the log
/// marginal likelihood.  Errors if the matrix is not positive definite.
fn factorise(
    train_x: &[Vec<f64>],
    train_y: &[f64],
    kernel: &KernelType,
    noise: f64,
) -> InterpolateResult<Factorisation> {
    let n = train_x.len();
    let mut k_mat = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = kernel.evaluate(&train_x[i], &train_x[j]);
            k_mat[i * n + j] = v;
            k_mat[j * n + i] = v;
        }
        k_mat[i * n + i] += noise;
    }

    let chol_l = cholesky_factor(&k_mat, n)?;
    let tmp = forward_solve(&chol_l, train_y, n);
    let alpha = backward_solve_transpose(&chol_l, &tmp, n);

    // -0.5 * (y^T alpha + log det K + n log 2 pi), log det K = 2 sum log L_ii
    let yt_alpha: f64 = train_y.iter().zip(alpha.iter()).map(|(y, a)| y * a).sum();
    let log_det: f64 = (0..n).map(|i| chol_l[i * n + i].ln()).sum::<f64>() * 2.0;
    let lml = -0.5 * (yt_alpha + log_det + n as f64 * (2.0 * std::f64::consts::PI).ln());
    if !lml.is_finite() {
        return Err(InterpolateError::ComputationError(
            "the log marginal likelihood is not finite".into(),
        ));
    }
    Ok(Factorisation {
        chol_l,
        alpha,
        log_marginal_likelihood: lml,
    })
}

// ---------------------------------------------------------------------------
// Hyperparameter optimisation
// ---------------------------------------------------------------------------

/// Deterministic xorshift64 generator for the restarts.
struct Xorshift(u64);

impl Xorshift {
    fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `[ln lengthscale, ln variance, ln noise]` -> kernel and noise.
fn kernel_with(kernel: &KernelType, theta: &[f64]) -> (KernelType, f64) {
    let (lengthscale, variance, noise) = (theta[0].exp(), theta[1].exp(), theta[2].exp());
    #[allow(unreachable_patterns)]
    let k = match *kernel {
        KernelType::SquaredExponential { .. } => KernelType::SquaredExponential {
            lengthscale,
            variance,
        },
        KernelType::Matern { nu, .. } => KernelType::Matern {
            nu,
            lengthscale,
            variance,
        },
        KernelType::RationalQuadratic { alpha, .. } => KernelType::RationalQuadratic {
            alpha,
            lengthscale,
            variance,
        },
        _ => *kernel,
    };
    (k, noise)
}

/// Maximise the log marginal likelihood over `(lengthscale, variance, noise)`.
///
/// The search runs in log space inside a box set by the data: lengthscale in
/// `[1e-3, 1e3] x` the largest pairwise distance of the inputs, variance in
/// `[1e-4, 1e4] x` the mean square of the targets, noise in
/// `[1e-10, 1] x` the mean square of the targets.  It consists of one
/// Nelder-Mead run of at most `max_opt_iterations` iterations from the
/// configured values (moved into the box) and `n_restarts` more from
/// deterministic pseudo-random log-uniform points of the box.  A point whose
/// kernel matrix is not positive definite has likelihood `-inf`.  The
/// configured hyperparameters themselves are a candidate too, so the result is
/// never worse than them.
fn optimise_hyperparameters(
    train_x: &[Vec<f64>],
    train_y: &[f64],
    config: &GPSurrogateConfig,
) -> InterpolateResult<(KernelType, f64)> {
    let n = train_x.len();
    let mut spread = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let d: f64 = train_x[i]
                .iter()
                .zip(train_x[j].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            spread = spread.max(d);
        }
    }
    if spread <= 0.0 {
        spread = 1.0;
    }
    let mut power = train_y.iter().map(|y| y * y).sum::<f64>() / n as f64;
    if power <= 0.0 {
        power = 1.0;
    }
    let lo = [
        (1e-3 * spread).ln(),
        (1e-4 * power).ln(),
        (1e-10 * power).ln(),
    ];
    let hi = [(1e3 * spread).ln(), (1e4 * power).ln(), power.ln()];

    let mut best: Option<(f64, KernelType, f64)> = None;
    let mut consider = |lml: f64, kernel: KernelType, noise: f64| {
        if best.as_ref().is_none_or(|(b, _, _)| lml > *b) {
            best = Some((lml, kernel, noise));
        }
    };

    // the configured hyperparameters themselves
    if let Ok(f) = factorise(train_x, train_y, &config.kernel, config.noise) {
        consider(f.log_marginal_likelihood, config.kernel, config.noise);
    }

    let objective = |theta: &[f64]| -> f64 {
        if theta
            .iter()
            .zip(lo.iter().zip(hi.iter()))
            .any(|(t, (l, h))| !(*t >= *l && *t <= *h))
        {
            return f64::NEG_INFINITY;
        }
        let (kernel, noise) = kernel_with(&config.kernel, theta);
        match factorise(train_x, train_y, &kernel, noise) {
            Ok(f) => f.log_marginal_likelihood,
            Err(_) => f64::NEG_INFINITY,
        }
    };

    let clamp = |v: f64, l: f64, h: f64| if v.is_nan() { l } else { v.max(l).min(h) };
    let mut starts: Vec<[f64; 3]> = vec![[
        clamp(config.kernel.lengthscale().ln(), lo[0], hi[0]),
        clamp(config.kernel.signal_variance().ln(), lo[1], hi[1]),
        clamp(config.noise.ln(), lo[2], hi[2]),
    ]];
    let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
    for _ in 0..config.n_restarts {
        let mut s = [0.0; 3];
        for d in 0..3 {
            s[d] = lo[d] + rng.uniform() * (hi[d] - lo[d]);
        }
        starts.push(s);
    }

    for start in &starts {
        let (theta, value) = nelder_mead_maximise(&objective, start, config.max_opt_iterations);
        if value.is_finite() {
            let (kernel, noise) = kernel_with(&config.kernel, &theta);
            consider(value, kernel, noise);
        }
    }

    best.map(|(_, kernel, noise)| (kernel, noise))
        .ok_or_else(|| {
            InterpolateError::ComputationError(
                "no hyperparameters give a positive definite kernel matrix".into(),
            )
        })
}

/// Nelder-Mead maximisation of `f` (which may return `-inf`) from `start`,
/// with at most `max_iter` iterations; returns the best vertex and its value.
fn nelder_mead_maximise(
    f: &dyn Fn(&[f64]) -> f64,
    start: &[f64; 3],
    max_iter: usize,
) -> (Vec<f64>, f64) {
    const N: usize = 3;
    // minimise g = -f
    let g = |x: &[f64]| -> f64 {
        let v = f(x);
        if v.is_nan() {
            f64::INFINITY
        } else {
            -v
        }
    };
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(N + 1);
    simplex.push((start.to_vec(), g(start)));
    for d in 0..N {
        let mut x = start.to_vec();
        x[d] += 0.7;
        let value = g(&x);
        simplex.push((x, value));
    }
    let order = |s: &mut Vec<(Vec<f64>, f64)>| {
        s.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    };
    let along = |c: &[f64], w: &[f64], t: f64| -> Vec<f64> {
        c.iter()
            .zip(w.iter())
            .map(|(c, w)| c + t * (w - c))
            .collect()
    };

    for _ in 0..max_iter {
        order(&mut simplex);
        let (best, worst) = (simplex[0].1, simplex[N].1);
        if best.is_finite() && worst.is_finite() && worst - best <= 1e-10 * (1.0 + best.abs()) {
            break;
        }
        let centroid: Vec<f64> = (0..N)
            .map(|d| simplex[..N].iter().map(|v| v.0[d]).sum::<f64>() / N as f64)
            .collect();
        let worst_x = simplex[N].0.clone();
        let reflected = along(&centroid, &worst_x, -1.0);
        let f_r = g(&reflected);
        if f_r < simplex[0].1 {
            let expanded = along(&centroid, &worst_x, -2.0);
            let f_e = g(&expanded);
            simplex[N] = if f_e < f_r {
                (expanded, f_e)
            } else {
                (reflected, f_r)
            };
        } else if f_r < simplex[N - 1].1 {
            simplex[N] = (reflected, f_r);
        } else {
            let (contracted, f_c) = if f_r < simplex[N].1 {
                let c = along(&centroid, &worst_x, -0.5);
                let v = g(&c);
                (c, v)
            } else {
                let c = along(&centroid, &worst_x, 0.5);
                let v = g(&c);
                (c, v)
            };
            if f_c < f_r.min(simplex[N].1) {
                simplex[N] = (contracted, f_c);
            } else {
                // shrink towards the best vertex
                let best_x = simplex[0].0.clone();
                for v in simplex.iter_mut().skip(1) {
                    let x = along(&best_x, &v.0, 0.5);
                    let value = g(&x);
                    *v = (x, value);
                }
            }
        }
    }
    order(&mut simplex);
    let (x, value) = simplex.swap_remove(0);
    (x, -value)
}

// ---------------------------------------------------------------------------
// Linear algebra helpers: Cholesky, forward/backward solve
// ---------------------------------------------------------------------------

/// Compute the Cholesky factorisation L of a symmetric positive-definite
/// matrix A (row-major, n x n) such that A = L * L^T.
///
/// The matrix is positive definite when every pivot is a positive, finite
/// number; there is no tolerance and no jitter: anything else is an error.
pub(super) fn cholesky_factor(a: &[f64], n: usize) -> InterpolateResult<Vec<f64>> {
    let mut l = vec![0.0; n * n];

    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..j {
                s += l[i * n + k] * l[j * n + k];
            }
            if i == j {
                let diag = a[i * n + i] - s;
                // `!(diag > 0.0)` also rejects NaN
                // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(diag > 0.0) || !diag.is_finite() {
                    return Err(InterpolateError::ComputationError(format!(
                        "Cholesky failed: matrix not positive definite at index {i} (pivot={diag:.3e})"
                    )));
                }
                l[i * n + j] = diag.sqrt();
            } else {
                l[i * n + j] = (a[i * n + j] - s) / l[j * n + j];
            }
        }
    }

    Ok(l)
}

/// Forward solve L * x = b where L is lower triangular with a positive
/// diagonal (row-major, n x n).
pub(super) fn forward_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Backward solve L^T * x = b where L is lower triangular with a positive
/// diagonal (row-major, n x n).
pub(super) fn backward_solve_transpose(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::numeric::erf::norm_cdf;

    /// Reference (mpmath 1.3.0): `mpmath.ncdf(-8)` = 6.2209605742717841e-16.
    /// The old A&S 7.1.26 route returned ~1e-8-level garbage (or 0) in this tail.
    #[test]
    fn norm_cdf_far_lower_tail_matches_mpmath() {
        let got = norm_cdf(-8.0);
        let want = 6.220_960_574_271_784e-16_f64;
        assert!(
            ((got - want) / want).abs() < 1e-12,
            "got {got:e}, want {want:e}"
        );
    }

    fn make_1d_data() -> (Vec<Vec<f64>>, Vec<f64>) {
        let xs: Vec<f64> = (0..6).map(|i| i as f64 * 0.5).collect();
        let pts: Vec<Vec<f64>> = xs.iter().map(|&x| vec![x]).collect();
        let vals: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        (pts, vals)
    }

    #[test]
    fn test_gp_interpolates_training_points_zero_noise() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            kernel: KernelType::SquaredExponential {
                lengthscale: 1.0,
                variance: 1.0,
            },
            noise: 1e-10,
            optimize_hyperparams: false,
            ..GPSurrogateConfig::default()
        };

        let gp =
            GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), config).expect("test: fit");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (mean, _var) = gp.predict(p).expect("test: predict");
            assert!(
                (mean - v).abs() < 1e-4,
                "at {:?}: expected {v}, got {mean}",
                p
            );
        }
    }

    #[test]
    fn test_predictive_variance_near_zero_at_training() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };

        let gp = GaussianProcessSurrogate::fit(pts.clone(), vals, config).expect("test: fit");

        for p in &pts {
            let (_mean, var) = gp.predict(p).expect("test: predict");
            assert!(
                var < 1e-4,
                "variance at training point {:?} should be near zero, got {var}",
                p
            );
        }
    }

    #[test]
    fn test_predictive_variance_increases_away() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };

        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit");

        let (_, var_near) = gp.predict(&[1.0]).expect("test: near");
        let (_, var_far) = gp.predict(&[10.0]).expect("test: far");

        assert!(
            var_far > var_near,
            "variance far from data ({var_far}) should exceed near ({var_near})"
        );
    }

    #[test]
    fn test_marginal_likelihood_is_finite() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig::default();
        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit");

        let lml = gp.log_marginal_likelihood();
        assert!(
            lml.is_finite(),
            "log-marginal-likelihood should be finite: {lml}"
        );
    }

    #[test]
    fn test_ei_is_non_negative() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-6,
            ..GPSurrogateConfig::default()
        };
        let gp = GaussianProcessSurrogate::fit(pts, vals.clone(), config).expect("test: fit");

        let f_best = vals.iter().cloned().fold(f64::INFINITY, f64::min);

        for x in [0.25, 0.75, 1.25, 3.0, 5.0] {
            let ei = gp
                .acquisition(&[x], AcquisitionFunction::EI, f_best)
                .expect("test: acquisition");
            assert!(ei >= 0.0, "EI at {x} should be non-negative, got {ei}");
        }
    }

    #[test]
    fn test_ei_zero_at_best_point() {
        // At a training point with near-zero variance, EI should be ~0
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };
        let gp =
            GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), config).expect("test: fit");

        let f_best = vals.iter().cloned().fold(f64::INFINITY, f64::min);

        // Find the training point that achieves f_best
        let best_idx = vals
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let ei = gp
            .acquisition(&pts[best_idx], AcquisitionFunction::EI, f_best)
            .expect("test: acquisition at best");
        assert!(
            ei < 1e-4,
            "EI at best training point should be ~0, got {ei}"
        );
    }

    #[test]
    fn test_ucb_exceeds_mean() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-6,
            ..GPSurrogateConfig::default()
        };
        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit");

        let x = &[1.5];
        let (mean, _) = gp.predict(x).expect("test: predict");
        let ucb = gp
            .acquisition(x, AcquisitionFunction::UCB(2.0), 0.0)
            .expect("test: ucb");

        assert!(ucb >= mean, "UCB ({ucb}) should >= mean ({mean})");
    }

    #[test]
    fn test_hyperparameter_optimization_improves_likelihood() {
        let (pts, vals) = make_1d_data();

        // Without optimisation (intentionally bad hyperparams)
        let config_bad = GPSurrogateConfig {
            kernel: KernelType::SquaredExponential {
                lengthscale: 100.0,
                variance: 0.01,
            },
            noise: 1e-6,
            optimize_hyperparams: false,
            ..GPSurrogateConfig::default()
        };
        let gp_bad = GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), config_bad)
            .expect("test: fit bad");

        // With optimisation
        let config_opt = GPSurrogateConfig {
            kernel: KernelType::SquaredExponential {
                lengthscale: 100.0,
                variance: 0.01,
            },
            noise: 1e-6,
            optimize_hyperparams: true,
            ..GPSurrogateConfig::default()
        };
        let gp_opt = GaussianProcessSurrogate::fit(pts, vals, config_opt).expect("test: fit opt");

        assert!(
            gp_opt.log_marginal_likelihood() >= gp_bad.log_marginal_likelihood(),
            "optimised LML ({}) should >= bad LML ({})",
            gp_opt.log_marginal_likelihood(),
            gp_bad.log_marginal_likelihood()
        );
    }

    #[test]
    fn test_suggest_next_point_in_bounds() {
        let pts = vec![vec![0.0], vec![1.0], vec![2.0]];
        let vals = vec![1.0, 0.5, 0.8];
        let config = GPSurrogateConfig {
            noise: 1e-6,
            ..GPSurrogateConfig::default()
        };
        let gp = GaussianProcessSurrogate::fit(pts, vals.clone(), config).expect("test: fit");

        let f_best = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let bounds = vec![(0.0, 3.0)];
        let next = gp
            .suggest_next_point(&bounds, AcquisitionFunction::EI, f_best, 50)
            .expect("test: suggest");

        assert_eq!(next.len(), 1);
        assert!(
            (0.0..=3.0).contains(&next[0]),
            "suggested point {:.3} should be within bounds",
            next[0]
        );
    }

    #[test]
    fn test_predict_batch() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig::default();
        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit");

        let query = vec![vec![0.25], vec![1.5], vec![3.0]];
        let result = gp.predict_batch(&query).expect("test: batch");

        assert_eq!(result.predictions.len(), 3);
        assert_eq!(result.variances.len(), 3);
        for v in &result.variances {
            assert!(*v >= 0.0);
        }
    }

    #[test]
    fn test_matern_kernel() {
        let pts = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let vals = vec![0.0, 1.0, 0.0, -1.0];
        let config = GPSurrogateConfig {
            kernel: KernelType::Matern {
                nu: 2.5,
                lengthscale: 1.0,
                variance: 1.0,
            },
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };

        let gp = GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), config)
            .expect("test: fit matern");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (mean, _) = gp.predict(p).expect("test: predict matern");
            assert!(
                (mean - v).abs() < 1e-3,
                "matern at {:?}: expected {v}, got {mean}",
                p
            );
        }
    }

    #[test]
    fn test_rational_quadratic_kernel() {
        let pts = vec![vec![0.0], vec![1.0], vec![2.0]];
        let vals = vec![0.0, 1.0, 0.5];
        let config = GPSurrogateConfig {
            kernel: KernelType::RationalQuadratic {
                alpha: 1.0,
                lengthscale: 1.0,
                variance: 1.0,
            },
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };

        let gp =
            GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), config).expect("test: fit rq");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (mean, _) = gp.predict(p).expect("test: predict rq");
            assert!(
                (mean - v).abs() < 1e-3,
                "rq at {:?}: expected {v}, got {mean}",
                p
            );
        }
    }

    #[test]
    fn test_empty_training_error() {
        let config = GPSurrogateConfig::default();
        let result = GaussianProcessSurrogate::fit(vec![], vec![], config);
        assert!(result.is_err());
    }

    #[test]
    fn test_dimension_mismatch_predict() {
        let pts = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        let vals = vec![0.0, 1.0];
        let config = GPSurrogateConfig {
            noise: 1e-6,
            ..GPSurrogateConfig::default()
        };
        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit");
        let result = gp.predict(&[0.5]); // wrong dim
        assert!(result.is_err());
    }

    #[test]
    fn test_2d_gp() {
        let pts = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
        ];
        let vals = vec![0.0, 1.0, 1.0, 2.0]; // f(x,y) = x + y
        let config = GPSurrogateConfig {
            noise: 1e-10,
            ..GPSurrogateConfig::default()
        };

        let gp = GaussianProcessSurrogate::fit(pts, vals, config).expect("test: fit 2d");

        let (mean, _) = gp.predict(&[0.5, 0.5]).expect("test: predict 2d");
        assert!((mean - 1.0).abs() < 0.3, "2d GP: expected ~1.0, got {mean}");
    }

    #[test]
    fn test_pi_acquisition() {
        let (pts, vals) = make_1d_data();
        let config = GPSurrogateConfig {
            noise: 1e-6,
            ..GPSurrogateConfig::default()
        };
        let gp = GaussianProcessSurrogate::fit(pts, vals.clone(), config).expect("test: fit");

        let f_best = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let pi = gp
            .acquisition(&[1.5], AcquisitionFunction::PI, f_best)
            .expect("test: pi");
        assert!((0.0..=1.0).contains(&pi), "PI should be in [0,1], got {pi}");
    }

    #[test]
    fn test_invalid_configuration_is_an_error() {
        let (pts, vals) = make_1d_data();
        let fit = |kernel: KernelType, noise: f64| {
            GaussianProcessSurrogate::fit(
                pts.clone(),
                vals.clone(),
                GPSurrogateConfig {
                    kernel,
                    noise,
                    ..GPSurrogateConfig::default()
                },
            )
        };
        let se = |lengthscale: f64, variance: f64| KernelType::SquaredExponential {
            lengthscale,
            variance,
        };
        assert!(fit(se(1.0, 1.0), -1e-3).is_err());
        assert!(fit(se(1.0, 1.0), f64::NAN).is_err());
        assert!(fit(se(0.0, 1.0), 1e-6).is_err());
        assert!(fit(se(1.0, -1.0), 1e-6).is_err());
        assert!(fit(se(f64::INFINITY, 1.0), 1e-6).is_err());
        // a Matern nu that is not implemented is an error, not a squared exponential
        let bad_nu = KernelType::Matern {
            nu: 3.5,
            lengthscale: 1.0,
            variance: 1.0,
        };
        assert!(fit(bad_nu, 1e-6).is_err());
        assert!(bad_nu.evaluate(&[0.0], &[1.0]).is_nan());
        let rq = KernelType::RationalQuadratic {
            alpha: 0.0,
            lengthscale: 1.0,
            variance: 1.0,
        };
        assert!(fit(rq, 1e-6).is_err());
        // ragged / non-finite data
        let cfg = GPSurrogateConfig::default();
        assert!(GaussianProcessSurrogate::fit(
            vec![vec![0.0], vec![1.0, 2.0]],
            vec![0.0, 1.0],
            cfg.clone()
        )
        .is_err());
        assert!(GaussianProcessSurrogate::fit(
            vec![vec![0.0], vec![1.0]],
            vec![0.0, f64::NAN],
            cfg
        )
        .is_err());
    }

    /// Duplicate points without noise: not positive definite, an explicit
    /// error and no hidden jitter; with noise the same data is a valid model.
    #[test]
    fn test_not_positive_definite_is_an_error() {
        let pts = vec![vec![0.0], vec![1.0], vec![1.0]];
        let vals = vec![0.0, 1.0, 1.2];
        let cfg = |noise: f64| GPSurrogateConfig {
            noise,
            ..GPSurrogateConfig::default()
        };
        assert!(GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), cfg(0.0)).is_err());
        let gp = GaussianProcessSurrogate::fit(pts, vals, cfg(0.05)).expect("test: noisy fit");
        let (mean, var) = gp.predict(&[1.0]).expect("test: predict");
        assert!(mean > 1.0 && mean < 1.2, "smoothed mean {mean}");
        assert!(var >= 0.05);
    }

    #[test]
    fn test_cholesky_rejects_nan_and_indefinite() {
        assert!(cholesky_factor(&[f64::NAN], 1).is_err());
        assert!(cholesky_factor(&[0.0], 1).is_err());
        assert!(cholesky_factor(&[1.0, 2.0, 2.0, 1.0], 2).is_err());
        assert!(cholesky_factor(&[1e-300], 1).is_ok());
    }

    #[test]
    fn test_acquisition_limits_for_vanishing_sigma() {
        // sigma = 0: UCB / LCB are the mean (not 0), EI is the improvement, PI the indicator
        let ucb = AcquisitionFunction::UCB(2.0);
        let lcb = AcquisitionFunction::LCB(2.0);
        assert_eq!(ucb.value(3.0, 0.0, 1.0).expect("test: ucb"), 3.0);
        assert_eq!(lcb.value(3.0, 0.0, 1.0).expect("test: lcb"), 3.0);
        assert_eq!(
            AcquisitionFunction::EI
                .value(3.0, 0.0, 5.0)
                .expect("test: ei"),
            2.0
        );
        assert_eq!(
            AcquisitionFunction::EI
                .value(3.0, 0.0, 1.0)
                .expect("test: ei"),
            0.0
        );
        assert_eq!(
            AcquisitionFunction::PI
                .value(3.0, 0.0, 5.0)
                .expect("test: pi"),
            1.0
        );
        assert_eq!(
            AcquisitionFunction::PI
                .value(3.0, 0.0, 1.0)
                .expect("test: pi"),
            0.0
        );
        // a standard deviation so small that z overflows
        let ei = AcquisitionFunction::EI
            .value(0.5, 1e-308, 0.75)
            .expect("test: ei tiny sigma");
        assert_eq!(ei, 0.25);
        assert!(AcquisitionFunction::EI.value(0.5, -1.0, 0.0).is_err());
        assert!(AcquisitionFunction::EI.value(f64::NAN, 1.0, 0.0).is_err());
        assert!(AcquisitionFunction::UCB(f64::NAN)
            .value(0.0, 1.0, 0.0)
            .is_err());
    }

    #[test]
    fn test_ei_far_tail_is_positive_and_continuous() {
        // z << 0: z Phi(z) + phi(z) written naively is 0 or negative
        let mut previous = f64::INFINITY;
        for z in [-1.9_f64, -2.0, -2.1, -5.0, -10.0, -20.0, -30.0] {
            let ei = AcquisitionFunction::EI
                .value(0.0, 1.0, z)
                .expect("test: ei tail");
            assert!(ei > 0.0 && ei < previous, "EI({z}) = {ei:e}");
            previous = ei;
        }
        // across the switch between the two evaluations (|z| = 2) the value is continuous
        let below = AcquisitionFunction::EI
            .value(0.0, 1.0, -2.0 + 1e-12)
            .expect("test: below");
        let above = AcquisitionFunction::EI
            .value(0.0, 1.0, -2.0 - 1e-12)
            .expect("test: above");
        assert!((below - above).abs() < 1e-11 * below);
    }

    #[test]
    fn test_suggest_next_point_errors() {
        let (pts, vals) = make_1d_data();
        let gp = GaussianProcessSurrogate::fit(pts, vals, GPSurrogateConfig::default())
            .expect("test: fit");
        let ei = AcquisitionFunction::EI;
        assert!(gp.suggest_next_point(&[(0.0, 1.0)], ei, 0.0, 0).is_err());
        assert!(gp.suggest_next_point(&[(1.0, 0.0)], ei, 0.0, 10).is_err());
        assert!(gp
            .suggest_next_point(&[(0.0, f64::NAN)], ei, 0.0, 10)
            .is_err());
        assert!(gp
            .suggest_next_point(&[(0.0, 1.0), (0.0, 1.0)], ei, 0.0, 10)
            .is_err());
    }

    #[test]
    fn test_hyperparameter_optimisation_is_deterministic_and_uses_its_budget() {
        let (pts, vals) = make_1d_data();
        let config = |restarts: usize, iterations: usize| GPSurrogateConfig {
            optimize_hyperparams: true,
            n_restarts: restarts,
            max_opt_iterations: iterations,
            ..GPSurrogateConfig::default()
        };
        let fit = |c: GPSurrogateConfig| {
            GaussianProcessSurrogate::fit(pts.clone(), vals.clone(), c).expect("test: fit")
        };
        let a = fit(config(3, 100));
        let b = fit(config(3, 100));
        assert_eq!(a.hyperparameter_vector(), b.hyperparameter_vector());
        assert_eq!(
            a.log_marginal_likelihood().to_bits(),
            b.log_marginal_likelihood().to_bits()
        );
        let configured = fit(GPSurrogateConfig::default());
        assert!(a.log_marginal_likelihood() >= configured.log_marginal_likelihood());
        // more iterations / restarts cannot make the optimum worse
        let short = fit(config(0, 5));
        let long = fit(config(6, 200));
        assert!(long.log_marginal_likelihood() >= short.log_marginal_likelihood() - 1e-9);
        assert!(short.log_marginal_likelihood() >= configured.log_marginal_likelihood());
    }
}
