//! Comprehensive Kernel Density Estimation (KDE)
//!
//! This module provides production-ready kernel density estimation for 1D and 2D data,
//! with multiple kernel functions, bandwidth selection methods, and statistical utilities.
//!
//! # Features
//!
//! - **7 kernel types**: Gaussian, Epanechnikov, Triangular, Uniform, Biweight, Triweight, Cosine
//! - **Bandwidth selection**: Silverman's rule, Scott's rule, Improved Sheather-Jones, LSCV
//! - **1D KDE**: density evaluation, CDF, quantile, log-likelihood, sampling, weighted KDE
//! - **2D KDE**: bivariate density estimation with grid evaluation
//!
//! # Example
//!
//! ```rust
//! use scirs2_stats::kde::{KernelDensityEstimate, Kernel};
//!
//! let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
//! let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
//! let density = kde.evaluate(3.0);
//! assert!(density > 0.0);
//! ```

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array2, Ix2};
use scirs2_core::random::core::{seeded_rng, thread_rng, Random};

// ---------------------------------------------------------------------------
// Kernel enum
// ---------------------------------------------------------------------------

/// Kernel functions for density estimation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Gaussian (normal) kernel: K(u) = (2pi)^{-1/2} exp(-u^2/2)
    Gaussian,
    /// Epanechnikov kernel: K(u) = 3/4 (1 - u^2) for |u| <= 1
    Epanechnikov,
    /// Triangular kernel: K(u) = (1 - |u|) for |u| <= 1
    Triangular,
    /// Uniform (rectangular) kernel: K(u) = 1/2 for |u| <= 1
    Uniform,
    /// Biweight (quartic) kernel: K(u) = 15/16 (1 - u^2)^2 for |u| <= 1
    Biweight,
    /// Triweight kernel: K(u) = 35/32 (1 - u^2)^3 for |u| <= 1
    Triweight,
    /// Cosine kernel: K(u) = pi/4 cos(pi u / 2) for |u| <= 1
    Cosine,
}

impl Kernel {
    /// Evaluate the kernel function at point `u`.
    pub fn evaluate(&self, u: f64) -> f64 {
        match self {
            Kernel::Gaussian => {
                let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
                inv_sqrt_2pi * (-0.5 * u * u).exp()
            }
            Kernel::Epanechnikov => {
                if u.abs() <= 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
            Kernel::Triangular => {
                if u.abs() <= 1.0 {
                    1.0 - u.abs()
                } else {
                    0.0
                }
            }
            Kernel::Uniform => {
                if u.abs() <= 1.0 {
                    0.5
                } else {
                    0.0
                }
            }
            Kernel::Biweight => {
                if u.abs() <= 1.0 {
                    let t = 1.0 - u * u;
                    (15.0 / 16.0) * t * t
                } else {
                    0.0
                }
            }
            Kernel::Triweight => {
                if u.abs() <= 1.0 {
                    let t = 1.0 - u * u;
                    (35.0 / 32.0) * t * t * t
                } else {
                    0.0
                }
            }
            Kernel::Cosine => {
                if u.abs() <= 1.0 {
                    (std::f64::consts::PI / 4.0) * (std::f64::consts::FRAC_PI_2 * u).cos()
                } else {
                    0.0
                }
            }
        }
    }

    /// Return the finite support radius for bounded kernels, or `f64::INFINITY` for Gaussian.
    pub fn support_radius(&self) -> f64 {
        match self {
            Kernel::Gaussian => f64::INFINITY,
            _ => 1.0,
        }
    }

    /// Second moment of the kernel: integral of u^2 K(u) du.
    /// Used in bandwidth selection formulas.
    fn variance(&self) -> f64 {
        match self {
            Kernel::Gaussian => 1.0,
            Kernel::Epanechnikov => 1.0 / 5.0,
            Kernel::Triangular => 1.0 / 6.0,
            Kernel::Uniform => 1.0 / 3.0,
            Kernel::Biweight => 1.0 / 7.0,
            Kernel::Triweight => 1.0 / 9.0,
            Kernel::Cosine => 1.0 - 8.0 / (std::f64::consts::PI * std::f64::consts::PI),
        }
    }

    /// Integral of K(u)^2 du — the roughness of the kernel.
    fn roughness(&self) -> f64 {
        match self {
            Kernel::Gaussian => 0.5 / std::f64::consts::PI.sqrt(),
            Kernel::Epanechnikov => 3.0 / 5.0,
            Kernel::Triangular => 2.0 / 3.0,
            Kernel::Uniform => 0.5,
            Kernel::Biweight => 5.0 / 7.0,
            Kernel::Triweight => 350.0 / 429.0,
            Kernel::Cosine => {
                // integral of (pi/4 cos(pi u/2))^2 from -1 to 1
                // = (pi^2/16) * (1 + sin(pi)/pi) = pi^2 / 16
                std::f64::consts::PI * std::f64::consts::PI / 16.0
            }
        }
    }

    /// The convolution `∫ K(s) K(s - u) ds`, a density with twice the support radius
    fn convolution(&self, u: f64) -> f64 {
        use std::f64::consts::PI;
        let t = u.abs();
        if let Kernel::Gaussian = self {
            return (-0.25 * t * t).exp() * self.roughness();
        }
        if t >= 2.0 {
            return 0.0;
        }
        // The polynomials have a zero at the end of the support
        let d = 2.0 - t;
        match self {
            Kernel::Gaussian => 0.0,
            Kernel::Epanechnikov => 3.0 / 160.0 * d.powi(3) * (4.0 + t * (6.0 + t)),
            Kernel::Triangular => {
                if t <= 1.0 {
                    2.0 / 3.0 - t * t * (1.0 - 0.5 * t)
                } else {
                    d.powi(3) / 6.0
                }
            }
            Kernel::Uniform => 0.25 * d,
            Kernel::Biweight => {
                5.0 / 3584.0 * d.powi(5) * (16.0 + t * (40.0 + t * (36.0 + t * (10.0 + t))))
            }
            Kernel::Triweight => {
                let factor = 320.0
                    + t * (1120.0
                        + t * (1616.0 + t * (1176.0 + t * (404.0 + t * (70.0 + 5.0 * t)))));
                35.0 / 1757184.0 * d.powi(7) * factor
            }
            Kernel::Cosine => {
                let (sin, cos) = (0.5 * PI * t).sin_cos();
                PI * PI / 32.0 * (d * cos + 2.0 / PI * sin)
            }
        }
    }

    /// Scale `(R(K) / μ₂(K)²)^(1/5)`, to which the optimal bandwidth of the kernel is proportional
    /// (the canonical bandwidth of Marron & Nolan 1988)
    fn canonical_bandwidth(&self) -> f64 {
        (self.roughness() / self.variance().powi(2)).powf(0.2)
    }

    /// Logarithm of the kernel function, also where the Gaussian kernel itself underflows.
    fn ln_evaluate(&self, u: f64) -> f64 {
        match self {
            Kernel::Gaussian => -0.5 * u * u - 0.5 * (2.0 * std::f64::consts::PI).ln(),
            _ => self.evaluate(u).ln(),
        }
    }

    /// CDF of the kernel: integral of K(t) dt from -inf to u.
    ///
    /// The polynomials are factored at the lower end of the support, which keeps small
    /// probabilities accurate. The kernels are symmetric, so `cdf_kernel(-u)` is the survival
    /// function.
    fn cdf_kernel(&self, u: f64) -> f64 {
        let radius = self.support_radius();
        if u <= -radius {
            return 0.0;
        }
        if u >= radius {
            return 1.0;
        }
        let s = 1.0 + u;
        match self {
            Kernel::Gaussian => scirs2_core::numeric::erf::norm_cdf(u),
            Kernel::Epanechnikov => 0.25 * s * s * (2.0 - u),
            Kernel::Triangular => {
                if u < 0.0 {
                    0.5 * s * s
                } else {
                    1.0 - 0.5 * (1.0 - u) * (1.0 - u)
                }
            }
            Kernel::Uniform => 0.5 * s,
            Kernel::Biweight => s.powi(3) * ((3.0 * u - 9.0) * u + 8.0) / 16.0,
            Kernel::Triweight => s.powi(4) * (((20.0 - 5.0 * u) * u - 29.0) * u + 16.0) / 32.0,
            Kernel::Cosine => (std::f64::consts::FRAC_PI_4 * s).sin().powi(2),
        }
    }
}

// ---------------------------------------------------------------------------
// 1D KDE
// ---------------------------------------------------------------------------

/// One-dimensional kernel density estimate.
///
/// # Example
///
/// ```rust
/// use scirs2_stats::kde::{KernelDensityEstimate, Kernel};
///
/// let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
/// let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
/// let d = kde.evaluate(2.0);
/// assert!(d > 0.0);
/// ```
pub struct KernelDensityEstimate {
    data: Vec<f64>,
    bandwidth: f64,
    kernel: Kernel,
    /// Positive weights relative to the largest one
    weights: Option<Vec<f64>>,
}

impl KernelDensityEstimate {
    /// Create a new 1-D KDE with automatic bandwidth (Silverman's rule).
    ///
    /// Panics will not occur; if data is empty, bandwidth is set to 1.0 as a fallback.
    pub fn new(data: &[f64], kernel: Kernel) -> Self {
        let bw = if data.len() < 2 {
            1.0
        } else {
            silverman_bandwidth(data)
        };
        Self {
            data: data.to_vec(),
            bandwidth: bw,
            kernel,
            weights: None,
        }
    }

    /// Create a KDE with a user-specified bandwidth.
    pub fn with_bandwidth(data: &[f64], bandwidth: f64, kernel: Kernel) -> Self {
        Self {
            data: data.to_vec(),
            bandwidth: if bandwidth > 0.0 { bandwidth } else { 1.0 },
            kernel,
            weights: None,
        }
    }

    /// Create a weighted KDE.
    ///
    /// `weights` must have the same length as `data`; only their ratios matter. Points of weight
    /// zero have no influence at all: they count neither for the bandwidth nor for the support.
    ///
    /// # Errors
    ///
    /// Returns an error if the lengths differ, if a weight is negative, infinite or NaN, or if
    /// all weights are zero.
    pub fn with_weights(data: &[f64], weights: &[f64], kernel: Kernel) -> StatsResult<Self> {
        if data.len() != weights.len() {
            return Err(StatsError::DimensionMismatch(format!(
                "data length ({}) != weights length ({})",
                data.len(),
                weights.len()
            )));
        }
        if !weights.iter().all(|&w| w >= 0.0 && w.is_finite()) {
            return Err(StatsError::InvalidArgument(
                "Weights must be non-negative and finite".to_string(),
            ));
        }
        let largest = weights.iter().copied().fold(0.0, f64::max);
        if largest == 0.0 && !weights.is_empty() {
            return Err(StatsError::InvalidArgument(
                "At least one weight must be positive".to_string(),
            ));
        }

        // Relative weights, because the sum of the weights themselves could overflow
        let (data, weights): (Vec<f64>, Vec<f64>) = data
            .iter()
            .zip(weights)
            .map(|(&x, &w)| (x, w / largest))
            .filter(|&(_, w)| w > 0.0)
            .unzip();
        Ok(Self {
            bandwidth: silverman_bandwidth(&data),
            data,
            kernel,
            weights: Some(weights),
        })
    }

    /// The data points with their weights
    fn points(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.data
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, self.weights.as_ref().map_or(1.0, |w| w[i])))
    }

    /// Weighted mean of `value` at the distances `(x - xi) / h` from the data points
    fn average<G: Fn(f64) -> f64>(&self, x: f64, value: G) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let (mut sum, mut total) = (0.0, 0.0);
        for (xi, w) in self.points() {
            sum += w * value((x - xi) / self.bandwidth);
            total += w;
        }
        sum / total
    }

    /// Return the selected bandwidth.
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    /// Evaluate the density estimate at a single point.
    pub fn evaluate(&self, x: f64) -> f64 {
        self.average(x, |u| self.kernel.evaluate(u)) / self.bandwidth
    }

    /// Evaluate the density at multiple points (vectorised).
    pub fn evaluate_batch(&self, xs: &[f64]) -> Vec<f64> {
        xs.iter().map(|&x| self.evaluate(x)).collect()
    }

    /// Logarithm of the density at `x`, without the data point `left_out` if there is one.
    ///
    /// The terms of the sum are added relative to the largest one, so that the result is finite
    /// also where all Gaussian kernels underflow.
    fn ln_density(&self, x: f64, left_out: Option<usize>) -> f64 {
        let terms = || {
            self.points()
                .enumerate()
                .filter(move |&(j, _)| Some(j) != left_out)
                .map(|(_, (xj, w))| (w, self.kernel.ln_evaluate((x - xj) / self.bandwidth)))
        };
        let largest = terms().map(|(_, ln)| ln).fold(f64::NEG_INFINITY, f64::max);
        if largest == f64::NEG_INFINITY {
            return largest;
        }
        let (mut sum, mut total) = (0.0, 0.0);
        for (w, ln) in terms() {
            sum += w * (ln - largest).exp();
            total += w;
        }
        // Divided first: the weights near `x` can be tiny compared to the total
        largest + (sum / total).ln() - self.bandwidth.ln()
    }

    /// Log-likelihood of `test_data` under the KDE: the sum of `ln f(x)` over the test points.
    ///
    /// The weights of a weighted estimate enter the density `f`; every test point counts once.
    /// To evaluate the data of the estimate itself, use [`Self::loo_log_likelihood`].
    pub fn log_likelihood(&self, test_data: &[f64]) -> f64 {
        if self.data.is_empty() {
            return f64::NEG_INFINITY;
        }
        test_data.iter().map(|&x| self.ln_density(x, None)).sum()
    }

    /// Leave-one-out log-likelihood evaluated on the training data itself.
    ///
    /// For each data point i, the density is estimated using all *other* points.
    /// The returned value is sum_i ln f_{-i}(x_i).
    ///
    /// The weights of a weighted estimate enter the densities f_{-i}; every data point of
    /// positive weight counts once in the sum.
    pub fn loo_log_likelihood(&self) -> f64 {
        if self.data.len() < 2 {
            return f64::NEG_INFINITY;
        }
        self.data
            .iter()
            .enumerate()
            .map(|(i, &x)| self.ln_density(x, Some(i)))
            .sum()
    }

    /// Draw `n` random samples from the KDE.
    ///
    /// Each sample is drawn by picking a data point at random (according to weights
    /// if provided) and then adding noise drawn from the scaled kernel.
    pub fn sample(&self, n: usize, seed: Option<u64>) -> Vec<f64> {
        if self.data.is_empty() || n == 0 {
            return Vec::new();
        }
        let mut rng = match seed {
            Some(s) => seeded_rng(s),
            None => {
                // Use a thread rng to pick a seed, then create a seeded rng
                let mut trng = thread_rng();
                let s: u64 = trng.gen_range(0..u64::MAX);
                seeded_rng(s)
            }
        };

        let h = self.bandwidth;
        let data_len = self.data.len();

        let mut total = 0.0;
        let cumulative: Vec<f64> = self
            .points()
            .map(|(_, w)| {
                total += w;
                total
            })
            .collect();

        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            // Pick a data point according to weights
            let u = total * rng.gen_range(0.0..1.0);
            let idx = cumulative.partition_point(|&c| c <= u).min(data_len - 1);

            // Add noise from scaled kernel
            let noise = sample_from_kernel(&self.kernel, &mut rng) * h;
            samples.push(self.data[idx] + noise);
        }

        samples
    }

    /// Estimate the CDF at point `x` — i.e. integral of the KDE from -inf to x.
    pub fn cdf(&self, x: f64) -> f64 {
        self.average(x, |u| self.kernel.cdf_kernel(u))
    }

    /// Estimate the p-th quantile (0 <= p <= 1) by inverting the CDF via bisection.
    ///
    /// The quantiles of 0 and 1 are the ends of the support: infinite for the Gaussian kernel,
    /// one bandwidth outside of the data for the others.
    pub fn quantile(&self, p: f64) -> StatsResult<f64> {
        if !(0.0..=1.0).contains(&p) {
            return Err(StatsError::InvalidArgument(format!(
                "Quantile probability must be in [0, 1], got {}",
                p
            )));
        }
        if self.data.is_empty() {
            return Err(StatsError::InvalidArgument(
                "Cannot compute quantile for empty data".to_string(),
            ));
        }

        let h = self.bandwidth;
        let min_val = self.data.iter().copied().fold(f64::INFINITY, f64::min);
        let max_val = self.data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if p == 0.0 {
            return Ok(min_val - h * self.kernel.support_radius());
        }
        if p == 1.0 {
            return Ok(max_val + h * self.kernel.support_radius());
        }

        // Whether the quantile is above `x`. In the upper half the survival function decides,
        // because the CDF is too coarse close to 1.
        let is_above = |x: f64| {
            if p <= 0.5 {
                self.cdf(x) < p
            } else {
                self.average(x, |u| self.kernel.cdf_kernel(-u)) > 1.0 - p
            }
        };

        // The steps to the left and right of the data are only repeated for the Gaussian kernel
        let (mut lo, mut hi) = (min_val - h, max_val + h);
        let mut step = h;
        while !is_above(lo) && self.cdf(lo) > 0.0 {
            step *= 2.0;
            lo = min_val - step;
        }
        step = h;
        while is_above(hi) {
            step *= 2.0;
            hi = max_val + step;
        }

        while hi - lo > 1e-17 * h {
            let mid = 0.5 * (lo + hi);
            if !(mid > lo && mid < hi) {
                break;
            }
            if is_above(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(hi)
    }
}

// ---------------------------------------------------------------------------
// Bandwidth selection
// ---------------------------------------------------------------------------

/// Silverman's rule-of-thumb bandwidth.
///
/// h = 0.9 * min(sigma, IQR/1.34) * n^{-1/5}
pub fn silverman_bandwidth(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 2 {
        return 1.0;
    }
    let sigma = sample_std(data);
    let iqr = interquartile_range(data);
    let a = if iqr > 0.0 {
        sigma.min(iqr / 1.34)
    } else {
        sigma
    };
    if a <= 0.0 {
        return 1.0;
    }
    0.9 * a * (n as f64).powf(-0.2)
}

/// Scott's rule-of-thumb bandwidth.
///
/// h = 1.059 * sigma * n^{-1/5}
pub fn scott_bandwidth(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 2 {
        return 1.0;
    }
    let sigma = sample_std(data);
    if sigma <= 0.0 {
        return 1.0;
    }
    1.059 * sigma * (n as f64).powf(-0.2)
}

/// Sheather-Jones plug-in bandwidth for the Gaussian kernel.
///
/// The bandwidth `h = (R(K) / (n ψ₄))^(1/5)` with the smallest asymptotic mean integrated squared
/// error contains the functional `ψ₄ = ∫ f⁗ f = ∫ (f'')²` of the unknown density. It is estimated
/// with a kernel too, whose bandwidth depends on `ψ₆`, and only `ψ₈` in the bandwidth for `ψ₆`
/// comes from a normal reference: the two-stage direct plug-in method (Sheather & Jones 1991;
/// Wand & Jones 1995, section 3.6.1).
/// It is generally considered more accurate than Silverman's or Scott's rule
/// for multimodal or non-Gaussian data.
pub fn improved_sheather_jones(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 2 {
        return 1.0;
    }

    let sigma = sample_std(data);
    if sigma <= 0.0 {
        return 1.0;
    }

    // Standardize data
    let mean = data.iter().sum::<f64>() / n as f64;
    let z: Vec<f64> = data.iter().map(|&x| (x - mean) / sigma).collect();
    let n_f = n as f64;

    // The same robust scale as in Silverman's rule
    let iqr = interquartile_range(&z);
    let scale = if iqr > 0.0 {
        (iqr / 1.34).min(1.0)
    } else {
        1.0
    };
    let psi_8 = 105.0 / (32.0 * std::f64::consts::PI.sqrt() * scale.powi(9));

    // The bandwidth for ψᵣ that cancels the leading bias: g^(r+3) = -2 φ^(r)(0) / (n ψᵣ₊₂)
    let pilot = |r: usize, next: f64| {
        (-2.0 * gaussian_derivative(0.0, r) / (n_f * next)).powf(1.0 / (r as f64 + 3.0))
    };
    let psi_6 = estimate_psi_internal(&z, 6, pilot(6, psi_8));
    let psi_4 = estimate_psi_internal(&z, 4, pilot(4, psi_6));

    let h = (Kernel::Gaussian.roughness() / (n_f * psi_4)).powf(0.2) * sigma;
    if h.is_finite() && h > 0.0 {
        h
    } else {
        silverman_bandwidth(data)
    }
}

/// Least-squares cross-validation (LSCV) bandwidth selection.
///
/// Searches over a grid of candidate bandwidths and returns the one that
/// minimizes `∫ f̂² - (2/n) Σᵢ f̂₋ᵢ(xᵢ)`, an unbiased estimate of the integrated squared error up
/// to a constant. The grid goes from 0.1 to 3 times Silverman's bandwidth, converted from the
/// Gaussian to the given kernel.
pub fn cross_validation_bandwidth(data: &[f64], kernel: &Kernel) -> f64 {
    let n = data.len();
    if n < 2 {
        return 1.0;
    }

    let h_ref = silverman_bandwidth(data) * kernel.canonical_bandwidth()
        / Kernel::Gaussian.canonical_bandwidth();
    if h_ref <= 0.0 {
        return 1.0;
    }

    let n_grid = 40;
    let mut best_h = h_ref;
    let mut best_score = f64::INFINITY;

    for i in 0..n_grid {
        let ratio = 0.1 + 2.9 * (i as f64) / (n_grid as f64 - 1.0);
        let h = h_ref * ratio;
        if h <= 0.0 {
            continue;
        }

        let score = lscv_score(data, kernel, h);
        if score < best_score {
            best_score = score;
            best_h = h;
        }
    }

    if best_h > 0.0 && best_h.is_finite() {
        best_h
    } else {
        h_ref
    }
}

/// `∫ f̂² - (2/n) Σᵢ f̂₋ᵢ(xᵢ)` for the bandwidth `h` and at least two points
fn lscv_score(data: &[f64], kernel: &Kernel, h: f64) -> f64 {
    let n = data.len() as f64;
    // Sums over the pairs i < j
    let (mut overlaps, mut densities) = (0.0, 0.0);
    for (i, &xi) in data.iter().enumerate() {
        for &xj in &data[i + 1..] {
            let u = (xi - xj) / h;
            overlaps += kernel.convolution(u);
            densities += kernel.evaluate(u);
        }
    }
    let integral = (kernel.roughness() + 2.0 * overlaps / n) / (n * h);
    integral - 4.0 * densities / (n * (n - 1.0) * h)
}

// ---------------------------------------------------------------------------
// 2D KDE
// ---------------------------------------------------------------------------

/// Two-dimensional kernel density estimator.
pub struct KDE2D {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
    bandwidth_x: f64,
    bandwidth_y: f64,
    kernel: Kernel,
}

impl KDE2D {
    /// Create a 2D KDE from paired data vectors.
    ///
    /// Bandwidths are selected automatically (Silverman's rule for each marginal).
    pub fn new(x: &[f64], y: &[f64], kernel: Kernel) -> StatsResult<Self> {
        if x.len() != y.len() {
            return Err(StatsError::DimensionMismatch(format!(
                "x length ({}) != y length ({})",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Err(StatsError::InvalidArgument(
                "Data arrays must not be empty".to_string(),
            ));
        }
        let bw_x = silverman_bandwidth(x);
        let bw_y = silverman_bandwidth(y);

        Ok(Self {
            x_data: x.to_vec(),
            y_data: y.to_vec(),
            bandwidth_x: bw_x,
            bandwidth_y: bw_y,
            kernel,
        })
    }

    /// Create a 2D KDE with explicit bandwidths.
    pub fn with_bandwidths(
        x: &[f64],
        y: &[f64],
        bandwidth_x: f64,
        bandwidth_y: f64,
        kernel: Kernel,
    ) -> StatsResult<Self> {
        if x.len() != y.len() {
            return Err(StatsError::DimensionMismatch(format!(
                "x length ({}) != y length ({})",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Err(StatsError::InvalidArgument(
                "Data arrays must not be empty".to_string(),
            ));
        }
        if !(bandwidth_x > 0.0 && bandwidth_y > 0.0) {
            return Err(StatsError::InvalidArgument(
                "Bandwidths must be positive".to_string(),
            ));
        }

        Ok(Self {
            x_data: x.to_vec(),
            y_data: y.to_vec(),
            bandwidth_x,
            bandwidth_y,
            kernel,
        })
    }

    /// Evaluate the 2D density estimate at a single point (x, y).
    ///
    /// Uses the product kernel: K_h(x, y) = K(u_x / h_x) * K(u_y / h_y) / (h_x h_y).
    pub fn evaluate(&self, x: f64, y: f64) -> f64 {
        let n = self.x_data.len();
        if n == 0 {
            return 0.0;
        }
        let hx = self.bandwidth_x;
        let hy = self.bandwidth_y;
        let radius = self.kernel.support_radius();

        let sum: f64 = self
            .x_data
            .iter()
            .zip(self.y_data.iter())
            .filter(|(&xi, &yi)| {
                if radius.is_infinite() {
                    true
                } else {
                    ((x - xi) / hx).abs() <= radius && ((y - yi) / hy).abs() <= radius
                }
            })
            .map(|(&xi, &yi)| {
                let kx = self.kernel.evaluate((x - xi) / hx);
                let ky = self.kernel.evaluate((y - yi) / hy);
                kx * ky
            })
            .sum();

        sum / (n as f64 * hx * hy)
    }

    /// Evaluate the 2D density on a grid.
    ///
    /// Returns an Array2 of shape (x_grid.len(), y_grid.len()) where
    /// entry (`i`, `j`) is the density at (x_grid\[i\], y_grid\[j\]).
    pub fn evaluate_grid(&self, x_grid: &[f64], y_grid: &[f64]) -> Array2<f64> {
        let nx = x_grid.len();
        let ny = y_grid.len();
        let mut grid = Array2::zeros(Ix2(nx, ny));

        for (i, &xg) in x_grid.iter().enumerate() {
            for (j, &yg) in y_grid.iter().enumerate() {
                grid[[i, j]] = self.evaluate(xg, yg);
            }
        }

        grid
    }

    /// Return the selected bandwidths.
    pub fn bandwidths(&self) -> (f64, f64) {
        (self.bandwidth_x, self.bandwidth_y)
    }
}

// ---------------------------------------------------------------------------
// Helper: sample standard deviation
// ---------------------------------------------------------------------------

fn sample_std(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 2 {
        return 0.0;
    }
    let mean = data.iter().sum::<f64>() / n as f64;
    let var = data.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64 - 1.0);
    var.sqrt()
}

// ---------------------------------------------------------------------------
// Helper: interquartile range
// ---------------------------------------------------------------------------

fn interquartile_range(data: &[f64]) -> f64 {
    if data.len() < 4 {
        return 0.0;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q1 = percentile_sorted(&sorted, 25.0);
    let q3 = percentile_sorted(&sorted, 75.0);
    q3 - q1
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let idx = (pct / 100.0) * (n as f64 - 1.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    if hi >= n {
        sorted[n - 1]
    } else {
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ---------------------------------------------------------------------------
// Helper: estimate psi_r (integrated r-th derivative of density)
// ---------------------------------------------------------------------------

/// Estimate the functional psi_r = integral f^{(r)}(x) f(x) dx
/// using a direct plug-in estimator with a given pilot bandwidth g.
fn estimate_psi_internal(z: &[f64], r: usize, g: f64) -> f64 {
    let n = z.len();
    if n < 2 || g <= 0.0 {
        return 0.0;
    }

    let n_f = n as f64;
    let mut total = 0.0;

    for i in 0..n {
        for j in 0..n {
            let u = (z[i] - z[j]) / g;
            // For a Gaussian kernel, the r-th derivative of the kernel at u/g is:
            // (1/g^{r+1}) * phi^{(r)}(u)
            // where phi^{(r)} is the r-th derivative of the standard normal density.
            total += gaussian_derivative(u, r);
        }
    }

    let g_power = g.powi(r as i32 + 1);
    total / (n_f * n_f * g_power)
}

/// Evaluate the r-th derivative of the standard normal density at u.
/// phi^{(r)}(u) = (-1)^r * H_r(u) * phi(u)
/// where H_r is the (probabilists') Hermite polynomial.
fn gaussian_derivative(u: f64, r: usize) -> f64 {
    let phi = (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
    sign * hermite_prob(u, r) * phi
}

/// Evaluate the probabilists' Hermite polynomial H_r(x) using the recurrence:
/// H_0(x) = 1, H_1(x) = x, H_{n+1}(x) = x H_n(x) - n H_{n-1}(x)
fn hermite_prob(x: f64, r: usize) -> f64 {
    if r == 0 {
        return 1.0;
    }
    if r == 1 {
        return x;
    }
    let mut h_prev2 = 1.0;
    let mut h_prev1 = x;
    for k in 2..=r {
        let h_curr = x * h_prev1 - (k as f64 - 1.0) * h_prev2;
        h_prev2 = h_prev1;
        h_prev1 = h_curr;
    }
    h_prev1
}

// ---------------------------------------------------------------------------
// Helper: sample from a standard kernel distribution
// ---------------------------------------------------------------------------

/// Generate a single sample from the standard (unit bandwidth) version of the kernel.
fn sample_from_kernel<R: scirs2_core::random::Rng>(kernel: &Kernel, rng: &mut Random<R>) -> f64 {
    match kernel {
        Kernel::Gaussian => {
            // Box-Muller
            let u1: f64 = rng.gen_range(1e-15..1.0);
            let u2: f64 = rng.gen_range(0.0..1.0);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        Kernel::Epanechnikov => {
            // Acceptance-rejection with uniform proposal
            loop {
                let u: f64 = rng.gen_range(-1.0..1.0);
                let v: f64 = rng.gen_range(0.0..1.0);
                if v <= 0.75 * (1.0 - u * u) {
                    break u;
                }
            }
        }
        Kernel::Triangular => {
            // Inverse CDF: two uniform samples
            let u: f64 = rng.gen_range(0.0..1.0);
            if u < 0.5 {
                (2.0 * u).sqrt() - 1.0
            } else {
                1.0 - (2.0 * (1.0 - u)).sqrt()
            }
        }
        Kernel::Uniform => rng.gen_range(-1.0..1.0),
        Kernel::Biweight => {
            // Acceptance-rejection
            let k_max = 15.0 / 16.0;
            loop {
                let u: f64 = rng.gen_range(-1.0..1.0);
                let v: f64 = rng.gen_range(0.0..k_max);
                let t = 1.0 - u * u;
                if v <= (15.0 / 16.0) * t * t {
                    break u;
                }
            }
        }
        Kernel::Triweight => {
            // Acceptance-rejection
            let k_max = 35.0 / 32.0;
            loop {
                let u: f64 = rng.gen_range(-1.0..1.0);
                let v: f64 = rng.gen_range(0.0..k_max);
                let t = 1.0 - u * u;
                if v <= (35.0 / 32.0) * t * t * t {
                    break u;
                }
            }
        }
        Kernel::Cosine => {
            // Acceptance-rejection
            let k_max = std::f64::consts::PI / 4.0;
            loop {
                let u: f64 = rng.gen_range(-1.0..1.0);
                let v: f64 = rng.gen_range(0.0..k_max);
                if v <= (std::f64::consts::PI / 4.0) * (std::f64::consts::FRAC_PI_2 * u).cos() {
                    break u;
                }
            }
        }
    }
}

// =====================================================================
// Tests
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- Kernel evaluation tests ---

    #[test]
    fn test_gaussian_kernel_peak() {
        let k = Kernel::Gaussian;
        let val = k.evaluate(0.0);
        let expected = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        assert!((val - expected).abs() < 1e-12);
    }

    #[test]
    fn test_gaussian_kernel_symmetry() {
        let k = Kernel::Gaussian;
        let v1 = k.evaluate(1.5);
        let v2 = k.evaluate(-1.5);
        assert!((v1 - v2).abs() < 1e-15);
    }

    #[test]
    fn test_epanechnikov_kernel() {
        let k = Kernel::Epanechnikov;
        assert!((k.evaluate(0.0) - 0.75).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
        assert!(k.evaluate(-1.5).abs() < 1e-15);
    }

    #[test]
    fn test_triangular_kernel() {
        let k = Kernel::Triangular;
        assert!((k.evaluate(0.0) - 1.0).abs() < 1e-12);
        assert!((k.evaluate(0.5) - 0.5).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
    }

    #[test]
    fn test_uniform_kernel() {
        let k = Kernel::Uniform;
        assert!((k.evaluate(0.0) - 0.5).abs() < 1e-12);
        assert!((k.evaluate(0.9) - 0.5).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
    }

    #[test]
    fn test_biweight_kernel() {
        let k = Kernel::Biweight;
        assert!((k.evaluate(0.0) - 15.0 / 16.0).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
    }

    #[test]
    fn test_triweight_kernel() {
        let k = Kernel::Triweight;
        assert!((k.evaluate(0.0) - 35.0 / 32.0).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
    }

    #[test]
    fn test_cosine_kernel() {
        let k = Kernel::Cosine;
        assert!((k.evaluate(0.0) - std::f64::consts::PI / 4.0).abs() < 1e-12);
        assert!(k.evaluate(1.5).abs() < 1e-15);
    }

    #[test]
    fn test_support_radius() {
        assert!(Kernel::Gaussian.support_radius().is_infinite());
        assert!((Kernel::Epanechnikov.support_radius() - 1.0).abs() < 1e-15);
        assert!((Kernel::Biweight.support_radius() - 1.0).abs() < 1e-15);
    }

    // --- Kernel integration tests (verify kernels integrate to 1) ---

    #[test]
    fn test_kernel_integrates_to_one() {
        let kernels = [
            Kernel::Gaussian,
            Kernel::Epanechnikov,
            Kernel::Triangular,
            Kernel::Uniform,
            Kernel::Biweight,
            Kernel::Triweight,
            Kernel::Cosine,
        ];

        for kernel in &kernels {
            let n = 10000;
            let (lo, hi) = if kernel.support_radius().is_infinite() {
                (-10.0, 10.0)
            } else {
                (-1.0, 1.0)
            };
            let dx = (hi - lo) / n as f64;
            let integral: f64 = (0..n)
                .map(|i| {
                    let x = lo + (i as f64 + 0.5) * dx;
                    kernel.evaluate(x) * dx
                })
                .sum();
            assert!(
                (integral - 1.0).abs() < 0.01,
                "Kernel {:?} integrates to {} instead of 1.0",
                kernel,
                integral
            );
        }
    }

    // --- Bandwidth selection tests ---

    #[test]
    fn test_silverman_bandwidth_normal_data() {
        let data: Vec<f64> = (0..1000).map(|i| (i as f64 - 500.0) / 100.0).collect();
        let bw = silverman_bandwidth(&data);
        assert!(bw > 0.0);
        assert!(bw < 5.0);
    }

    #[test]
    fn test_scott_bandwidth_normal_data() {
        let data: Vec<f64> = (0..1000).map(|i| (i as f64 - 500.0) / 100.0).collect();
        let bw = scott_bandwidth(&data);
        assert!(bw > 0.0);
        assert!(bw < 5.0);
    }

    #[test]
    fn test_isj_bandwidth() {
        let data: Vec<f64> = (0..500).map(|i| (i as f64 - 250.0) / 50.0).collect();
        let bw = improved_sheather_jones(&data);
        assert!(bw > 0.0, "ISJ bandwidth should be positive, got {}", bw);
        assert!(bw.is_finite());
    }

    #[test]
    fn test_cross_validation_bandwidth() {
        let data: Vec<f64> = (0..100).map(|i| (i as f64 - 50.0) / 10.0).collect();
        let bw = cross_validation_bandwidth(&data, &Kernel::Gaussian);
        assert!(bw > 0.0);
        assert!(bw.is_finite());
    }

    // --- 1D KDE tests ---

    #[test]
    fn test_kde_evaluate_positive() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let d = kde.evaluate(2.0);
        assert!(d > 0.0, "Density at data point should be positive");
    }

    #[test]
    fn test_kde_evaluate_batch() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let densities = kde.evaluate_batch(&xs);
        assert_eq!(densities.len(), 5);
        for &d in &densities {
            assert!(d > 0.0);
        }
    }

    #[test]
    fn test_kde_integrates_approx_one() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let n = 5000;
        let lo = -10.0;
        let hi = 15.0;
        let dx = (hi - lo) / n as f64;
        let integral: f64 = (0..n)
            .map(|i| {
                let x = lo + (i as f64 + 0.5) * dx;
                kde.evaluate(x) * dx
            })
            .sum();
        assert!(
            (integral - 1.0).abs() < 0.05,
            "KDE should integrate to ~1.0, got {}",
            integral
        );
    }

    #[test]
    fn test_kde_with_bandwidth() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KernelDensityEstimate::with_bandwidth(&data, 0.5, Kernel::Gaussian);
        assert!((kde.bandwidth() - 0.5).abs() < 1e-12);
        let d = kde.evaluate(2.0);
        assert!(d > 0.0);
    }

    #[test]
    fn test_kde_with_weights() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let weights = vec![1.0, 1.0, 3.0, 1.0, 1.0];
        let kde = KernelDensityEstimate::with_weights(&data, &weights, Kernel::Gaussian)
            .expect("Should create weighted KDE");
        // Density near x=2 should be higher due to weight
        let d_at_2 = kde.evaluate(2.0);
        let d_at_0 = kde.evaluate(0.0);
        assert!(
            d_at_2 > d_at_0,
            "Weighted KDE should peak near heavier data"
        );
    }

    #[test]
    fn test_kde_weight_dimension_mismatch() {
        let data = vec![0.0, 1.0, 2.0];
        let weights = vec![1.0, 1.0];
        let result = KernelDensityEstimate::with_weights(&data, &weights, Kernel::Gaussian);
        assert!(result.is_err());
    }

    #[test]
    fn test_kde_cdf_monotone() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let xs: Vec<f64> = (-50..=100).map(|i| i as f64 * 0.1).collect();
        let cdfs: Vec<f64> = xs.iter().map(|&x| kde.cdf(x)).collect();
        for i in 1..cdfs.len() {
            assert!(
                cdfs[i] >= cdfs[i - 1] - 1e-12,
                "CDF should be monotonically non-decreasing"
            );
        }
    }

    #[test]
    fn test_kde_cdf_boundary_values() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        assert!(kde.cdf(-100.0) < 0.01, "CDF at far left should be near 0");
        assert!(kde.cdf(100.0) > 0.99, "CDF at far right should be near 1");
    }

    #[test]
    fn test_kde_quantile() {
        let data: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let q50 = kde.quantile(0.5).expect("Should compute median quantile");
        // Median should be roughly near 5.0 for data 0..10
        assert!(
            (q50 - 4.95).abs() < 1.0,
            "Median quantile should be near 5, got {}",
            q50
        );
    }

    #[test]
    fn test_kde_quantile_invalid() {
        let data = vec![0.0, 1.0, 2.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        assert!(kde.quantile(1.5).is_err());
        assert!(kde.quantile(-0.1).is_err());
    }

    #[test]
    fn test_kde_sample() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let samples = kde.sample(1000, Some(42));
        assert_eq!(samples.len(), 1000);
        // Mean of samples should be close to mean of data (2.5)
        let sample_mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        assert!(
            (sample_mean - 2.5).abs() < 1.0,
            "Sample mean should be near data mean, got {}",
            sample_mean
        );
    }

    #[test]
    fn test_kde_log_likelihood() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let ll = kde.log_likelihood(&[1.0, 2.0, 3.0]);
        assert!(ll.is_finite(), "Log-likelihood should be finite");
        assert!(
            ll < 0.0,
            "Log-likelihood of a density < 1 should be negative for these points"
        );
    }

    #[test]
    fn test_kde_loo_log_likelihood() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let loo = kde.loo_log_likelihood();
        assert!(loo.is_finite(), "LOO log-likelihood should be finite");
    }

    #[test]
    fn test_kde_all_kernels_evaluate() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let kernels = [
            Kernel::Gaussian,
            Kernel::Epanechnikov,
            Kernel::Triangular,
            Kernel::Uniform,
            Kernel::Biweight,
            Kernel::Triweight,
            Kernel::Cosine,
        ];
        for kernel in &kernels {
            let kde = KernelDensityEstimate::with_bandwidth(&data, 1.0, *kernel);
            let d = kde.evaluate(2.5);
            assert!(
                d > 0.0,
                "Density with {:?} kernel should be positive at data center",
                kernel
            );
        }
    }

    // --- 2D KDE tests ---

    #[test]
    fn test_kde2d_basic() {
        let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KDE2D::new(&x, &y, Kernel::Gaussian).expect("Should create 2D KDE");
        let d = kde.evaluate(2.0, 2.0);
        assert!(d > 0.0, "2D density at data centre should be positive");
    }

    #[test]
    fn test_kde2d_dimension_mismatch() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0];
        let result = KDE2D::new(&x, &y, Kernel::Gaussian);
        assert!(result.is_err());
    }

    #[test]
    fn test_kde2d_grid() {
        let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KDE2D::new(&x, &y, Kernel::Gaussian).expect("Should create 2D KDE");
        let xg = vec![0.0, 2.0, 4.0];
        let yg = vec![0.0, 2.0, 4.0];
        let grid = kde.evaluate_grid(&xg, &yg);
        assert_eq!(grid.shape(), &[3, 3]);
        // All values should be non-negative
        for &val in grid.iter() {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_kde2d_with_bandwidths() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let kde = KDE2D::with_bandwidths(&x, &y, 0.5, 0.5, Kernel::Epanechnikov)
            .expect("Should create 2D KDE");
        let (bx, by) = kde.bandwidths();
        assert!((bx - 0.5).abs() < 1e-12);
        assert!((by - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_kde2d_integrates_approx_one() {
        let x_data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let y_data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KDE2D::new(&x_data, &y_data, Kernel::Gaussian).expect("Should create 2D KDE");
        let n = 100;
        let lo = -5.0;
        let hi = 9.0;
        let dx = (hi - lo) / n as f64;
        let mut integral = 0.0;
        for i in 0..n {
            for j in 0..n {
                let x = lo + (i as f64 + 0.5) * dx;
                let y = lo + (j as f64 + 0.5) * dx;
                integral += kde.evaluate(x, y) * dx * dx;
            }
        }
        assert!(
            (integral - 1.0).abs() < 0.1,
            "2D KDE should integrate to ~1.0, got {}",
            integral
        );
    }

    // --- Edge case tests ---

    #[test]
    fn test_kde_empty_data() {
        let kde = KernelDensityEstimate::new(&[], Kernel::Gaussian);
        assert!((kde.evaluate(0.0)).abs() < 1e-15);
    }

    #[test]
    fn test_kde_single_point() {
        let kde = KernelDensityEstimate::new(&[5.0], Kernel::Gaussian);
        let d = kde.evaluate(5.0);
        assert!(d > 0.0);
    }

    #[test]
    fn test_kde_constant_data() {
        let data = vec![3.0; 50];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let d = kde.evaluate(3.0);
        assert!(d > 0.0);
    }

    #[test]
    fn test_kde_sample_reproducible() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let kde = KernelDensityEstimate::new(&data, Kernel::Gaussian);
        let s1 = kde.sample(100, Some(12345));
        let s2 = kde.sample(100, Some(12345));
        assert_eq!(s1, s2, "Same seed should produce same samples");
    }

    #[test]
    fn test_kernel_variance_positive() {
        let kernels = [
            Kernel::Gaussian,
            Kernel::Epanechnikov,
            Kernel::Triangular,
            Kernel::Uniform,
            Kernel::Biweight,
            Kernel::Triweight,
            Kernel::Cosine,
        ];
        for k in &kernels {
            assert!(
                k.variance() > 0.0,
                "Kernel {:?} variance should be positive",
                k
            );
        }
    }

    #[test]
    fn test_kernel_roughness_positive() {
        let kernels = [
            Kernel::Gaussian,
            Kernel::Epanechnikov,
            Kernel::Triangular,
            Kernel::Uniform,
            Kernel::Biweight,
            Kernel::Triweight,
            Kernel::Cosine,
        ];
        for k in &kernels {
            assert!(
                k.roughness() > 0.0,
                "Kernel {:?} roughness should be positive",
                k
            );
        }
    }

    #[test]
    fn test_kernel_cdf_boundary() {
        let kernels = [
            Kernel::Gaussian,
            Kernel::Epanechnikov,
            Kernel::Triangular,
            Kernel::Uniform,
            Kernel::Biweight,
            Kernel::Triweight,
            Kernel::Cosine,
        ];
        for k in &kernels {
            let lo = if k.support_radius().is_infinite() {
                -20.0
            } else {
                -2.0
            };
            let hi = if k.support_radius().is_infinite() {
                20.0
            } else {
                2.0
            };
            assert!(
                k.cdf_kernel(lo) < 0.01,
                "Kernel {:?} CDF at far left should be near 0, got {}",
                k,
                k.cdf_kernel(lo)
            );
            assert!(
                k.cdf_kernel(hi) > 0.99,
                "Kernel {:?} CDF at far right should be near 1, got {}",
                k,
                k.cdf_kernel(hi)
            );
        }
    }

    #[test]
    fn test_hermite_polynomials() {
        // H_0(x) = 1, H_1(x) = x, H_2(x) = x^2 - 1, H_3(x) = x^3 - 3x
        assert!((hermite_prob(2.0, 0) - 1.0).abs() < 1e-12);
        assert!((hermite_prob(2.0, 1) - 2.0).abs() < 1e-12);
        assert!((hermite_prob(2.0, 2) - 3.0).abs() < 1e-12); // 4 - 1 = 3
        assert!((hermite_prob(2.0, 3) - 2.0).abs() < 1e-12); // 8 - 6 = 2
    }

    #[test]
    fn test_gaussian_cdf_kernel_values() {
        // mpmath 1.3.0: ncdf(0), ncdf(1), ncdf(-1), ncdf(-10)
        let k = Kernel::Gaussian;
        assert_eq!(k.cdf_kernel(0.0), 0.5);
        assert!((k.cdf_kernel(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((k.cdf_kernel(-1.0) - 0.158_655_253_931_457_05).abs() < 1e-15);
        let tail = 7.619_853_024_160_526e-24;
        assert!(((k.cdf_kernel(-10.0) - tail) / tail).abs() < 1e-13);
    }

    fn assert_close(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "{got:e} vs {want:e}"
        );
    }

    const POINTS: [f64; 4] = [0.0, 0.5, 2.0, 7.0];
    const WEIGHTS: [f64; 4] = [1.0, 3.0, 0.5, 2.0];

    /// The search started 6 bandwidths from the data. References: mpmath.
    #[test]
    fn test_kde_extreme_quantiles() {
        let kde = KernelDensityEstimate::with_bandwidth(&[0.0], 1.0, Kernel::Gaussian);
        for (p, want) in [
            (1e-100, -21.273453560965324),
            (1e-310, -37.663060331949524),
            (0.3, -0.52440051270804082),
            (1.0 - 2.0_f64.powi(-50), 7.956038125481531),
        ] {
            assert_close(kde.quantile(p).expect("valid p"), want, 1e-14);
        }
        assert!(kde.quantile(0.5).expect("valid p").abs() < 1e-15);
        assert_eq!(kde.quantile(0.0).expect("valid p"), f64::NEG_INFINITY);
        assert_eq!(kde.quantile(1.0).expect("valid p"), f64::INFINITY);
        assert!(kde.quantile(f64::NAN).is_err());
    }

    /// Near the lower end of the support, the CDF is c (1 + u)^k
    #[test]
    fn test_kde_compact_quantiles() {
        for (kernel, c, k) in [
            (Kernel::Epanechnikov, 0.75, 2.0),
            (Kernel::Triangular, 0.5, 2.0),
            (Kernel::Uniform, 0.5, 1.0),
            (Kernel::Biweight, 1.25, 3.0),
            (Kernel::Triweight, 70.0 / 32.0, 4.0),
            (Kernel::Cosine, std::f64::consts::PI.powi(2) / 16.0, 2.0),
        ] {
            let kde = KernelDensityEstimate::with_bandwidth(&[2.0], 2.0, kernel);
            assert_eq!(kde.quantile(0.0).expect("valid p"), 0.0);
            assert_eq!(kde.quantile(1.0).expect("valid p"), 4.0);
            let p = c * 1e-6_f64.powf(k);
            assert_close(kde.quantile(p).expect("valid p"), 2e-6, 1e-5);
            assert_close(kde.quantile(1.0 - 1e-6).expect("valid p"), 4.0, 2e-2);
            for p in [0.1, 0.4, 0.6, 0.95] {
                assert_close(kde.cdf(kde.quantile(p).expect("valid p")), p, 1e-14);
            }
        }
    }

    /// References: mpmath
    #[test]
    fn test_kde_weighted_references() {
        let kde = KernelDensityEstimate::with_weights(&POINTS, &WEIGHTS, Kernel::Gaussian)
            .expect("valid weights");
        assert_close(kde.bandwidth(), 1.4634017223304683, 1e-14);
        assert_close(kde.log_likelihood(&[1.0, 3.5]), -5.1332974662368477, 1e-14);
        // The density itself is 0 in double precision here
        assert_close(kde.log_likelihood(&[200.0]), -8699.2386264024546, 1e-13);
        assert_close(kde.loo_log_likelihood(), -15.776152666512303, 1e-14);
        for (p, want) in [
            (1e-60, -23.829737446168901),
            (0.25, -0.015359857487783227),
            (0.5, 1.4587037632188555),
            (0.9, 7.6640947290414476),
        ] {
            assert_close(kde.quantile(p).expect("valid p"), want, 1e-12);
        }
    }

    #[test]
    fn test_kde_likelihood_of_single_point() {
        let kde = KernelDensityEstimate::with_bandwidth(&[0.0], 1.0, Kernel::Gaussian);
        let want = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * 1e6;
        assert_close(kde.log_likelihood(&[1000.0]), want, 1e-15);
        assert_eq!(kde.loo_log_likelihood(), f64::NEG_INFINITY);
        let compact = KernelDensityEstimate::with_bandwidth(&[0.0], 1.0, Kernel::Biweight);
        assert_eq!(compact.log_likelihood(&[1.5]), f64::NEG_INFINITY);
    }

    #[test]
    fn test_kde_weight_validation() {
        let data = [1.0, 2.0, 3.0];
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            let weights = [1.0, bad, 1.0];
            assert!(
                KernelDensityEstimate::with_weights(&data, &weights, Kernel::Gaussian).is_err()
            );
        }
        assert!(KernelDensityEstimate::with_weights(&data, &[0.0; 3], Kernel::Gaussian).is_err());
    }

    /// Only the ratios of the weights matter, and a point of weight zero does not exist
    #[test]
    fn test_kde_weight_scale_and_zero_weights() {
        for kernel in [Kernel::Gaussian, Kernel::Epanechnikov] {
            let plain = KernelDensityEstimate::with_weights(&POINTS, &WEIGHTS, kernel)
                .expect("valid weights");
            let scaled = WEIGHTS.map(|w| w * 2.0_f64.powi(1020));
            let scaled = KernelDensityEstimate::with_weights(&POINTS, &scaled, kernel)
                .expect("valid weights");
            let padded = KernelDensityEstimate::with_weights(
                &[0.0, 0.5, -1e6, 2.0, 7.0, 1e6],
                &[1.0, 3.0, 0.0, 0.5, 2.0, 0.0],
                kernel,
            )
            .expect("valid weights");
            for other in [scaled, padded] {
                assert_eq!(plain.bandwidth(), other.bandwidth());
                assert_eq!(plain.evaluate(1.0), other.evaluate(1.0));
                assert_eq!(plain.cdf(1.0), other.cdf(1.0));
                assert_eq!(plain.loo_log_likelihood(), other.loo_log_likelihood());
                assert_eq!(plain.sample(20, Some(3)), other.sample(20, Some(3)));
                for p in [0.0, 1e-9, 0.7, 1.0] {
                    assert_eq!(plain.quantile(p).ok(), other.quantile(p).ok());
                }
            }
        }
    }

    const ALL_KERNELS: [Kernel; 7] = [
        Kernel::Gaussian,
        Kernel::Epanechnikov,
        Kernel::Triangular,
        Kernel::Uniform,
        Kernel::Biweight,
        Kernel::Triweight,
        Kernel::Cosine,
    ];

    /// Midpoint rule, whose error for these integrands is far below the tolerances used
    fn integrate<G: Fn(f64) -> f64>(f: G, lo: f64, hi: f64) -> f64 {
        let n = 200_000;
        let step = (hi - lo) / n as f64;
        (0..n).map(|i| f(lo + (i as f64 + 0.5) * step)).sum::<f64>() * step
    }

    #[test]
    fn test_kernel_constants_match_the_kernel() {
        for kernel in ALL_KERNELS {
            let reach = kernel.support_radius().min(12.0);
            let variance = integrate(|u| u * u * kernel.evaluate(u), -reach, reach);
            let roughness = integrate(|u| kernel.evaluate(u).powi(2), -reach, reach);
            assert_close(kernel.variance(), variance, 1e-9);
            assert_close(kernel.roughness(), roughness, 1e-9);
            assert_close(kernel.convolution(0.0), roughness, 1e-9);
            for t in [0.3_f64, 0.9, 1.1, 1.7] {
                // The product is only different from 0 where both supports overlap
                let (lo, hi) = (t - reach, reach);
                let want = integrate(|s| kernel.evaluate(s) * kernel.evaluate(s - t), lo, hi);
                assert_close(kernel.convolution(t), want, 1e-8);
                assert_eq!(kernel.convolution(t), kernel.convolution(-t));
            }
        }
        assert_eq!(Kernel::Epanechnikov.convolution(2.5), 0.0);
    }

    /// Two normal samples without randomness: quantiles of N(-2, 1/4) and N(2, 1)
    fn bimodal_data() -> Vec<f64> {
        let quantiles = |n: usize, mean: f64, sd: f64| {
            (0..n).map(move |i| {
                mean + sd * scirs2_core::numeric::erf::norm_ppf((i as f64 + 0.5) / n as f64)
            })
        };
        quantiles(80, -2.0, 0.5)
            .chain(quantiles(120, 2.0, 1.0))
            .collect()
    }

    fn exponential_data() -> Vec<f64> {
        (0..200)
            .map(|i| -(-(i as f64 + 0.5) / 200.0).ln_1p())
            .collect()
    }

    /// References: the formulas of Wand & Jones (1995), section 3.6.1, in NumPy
    #[test]
    fn test_sheather_jones_references() {
        assert_close(
            improved_sheather_jones(&bimodal_data()),
            0.3762906153270349,
            1e-9,
        );
        assert_close(
            improved_sheather_jones(&exponential_data()),
            0.173617712464033,
            1e-9,
        );
    }

    /// References: the score with its integral by piecewise Gauss-Legendre quadrature of the
    /// squared density estimate between all ends of supports (NumPy)
    #[test]
    fn test_cross_validation_references() {
        let (bimodal, exponential) = (bimodal_data(), exponential_data());
        for (kernel, h, score, best_bimodal, best_exponential) in [
            (
                Kernel::Gaussian,
                0.8,
                -0.164608361423813,
                0.363569684807429,
                0.138824247584798,
            ),
            (
                Kernel::Epanechnikov,
                0.8,
                -0.181031599822895,
                0.80487215297653,
                0.265486710296114,
            ),
            (
                Kernel::Triangular,
                0.8,
                -0.178975025925995,
                0.884200789665862,
                0.291653224703453,
            ),
            (
                Kernel::Uniform,
                0.8,
                -0.179645839525116,
                0.546499001023776,
                0.175784635266492,
            ),
            (
                Kernel::Biweight,
                0.8,
                -0.180176581562177,
                0.953503428472438,
                0.314512668310187,
            ),
            (
                Kernel::Triweight,
                0.8,
                -0.178897370932672,
                1.08274903240968,
                0.357144271456896,
            ),
            (
                Kernel::Cosine,
                0.8,
                -0.180897912746652,
                0.827112552970402,
                0.27282269602777,
            ),
        ] {
            assert_close(lscv_score(&bimodal, &kernel, h), score, 1e-9);
            assert_close(
                cross_validation_bandwidth(&bimodal, &kernel),
                best_bimodal,
                1e-9,
            );
            assert_close(
                cross_validation_bandwidth(&exponential, &kernel),
                best_exponential,
                1e-9,
            );
        }
    }
}
