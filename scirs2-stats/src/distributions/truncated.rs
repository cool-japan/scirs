//! Truncated distribution support for scirs2-stats
//!
//! This module provides truncated versions of common continuous distributions,
//! where samples are constrained to lie within a specified interval [a, b].
//!
//! # Overview
//!
//! A truncated distribution is derived from a base distribution by restricting
//! the support to a bounded interval [a, b]. The PDF is renormalized so it
//! integrates to 1 over [a, b].
//!
//! # Mathematical Background
//!
//! For a base distribution with CDF F(x) and PDF f(x), the truncated
//! distribution on [a, b] has:
//!
//! - PDF: `f_T(x) = f(x) / (F(b) - F(a))`  for `x ∈ [a, b]`
//! - CDF: `F_T(x) = (F(x) - F(a)) / (F(b) - F(a))`  for `x ∈ [a, b]`
//! - Mean: analytically computed for each distribution
//!
//! # Example
//!
//! ```rust
//! use scirs2_stats::distributions::truncated::{TruncatedNormal, TruncatedExponential};
//!
//! // Normal distribution truncated to [0, 3]
//! let tn = TruncatedNormal::new(1.0f64, 0.5, 0.0, 3.0).expect("valid params");
//! let pdf_val = tn.pdf(1.5);
//! assert!(pdf_val > 0.0);
//!
//! // Exponential distribution truncated to [0.5, 5.0]
//! let te = TruncatedExponential::new(1.0f64, 0.5, 5.0).expect("valid params");
//! let cdf_val = te.cdf(2.0);
//! assert!(cdf_val > 0.0 && cdf_val < 1.0);
//! ```

use super::normal_tail::{div_dd, two_sum, Point, TruncStdNormal};
use crate::error::{StatsError, StatsResult};
use crate::traits::{ContinuousDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::{rngs::StdRng, Rng, RngExt, SeedableRng};
use std::fmt::Debug;

// ============================================================
// TruncatedNormal
// ============================================================

/// Truncated Normal distribution
///
/// A normal distribution with support restricted to [lower, upper].
///
/// All functions are evaluated in `f64` by a kernel that keeps every mass
/// relative to the density at a reference point chosen by where the
/// interval sits (both bounds in one tail, or straddling the mean), with
/// exponents in double-double and narrow sub-intervals integrated directly.
/// `pdf`, `cdf`, `sf`, `ppf` and `isf` therefore keep ~1e-15 relative
/// accuracy for intervals anywhere from (-40, -38) to (38, 39) standard
/// deviations, for half-infinite intervals and for intervals of width 1e-10,
/// with probabilities down to 1e-300 in either tail.
///
/// # Fields
///
/// - `mu`: Mean of the underlying normal distribution
/// - `sigma`: Standard deviation of the underlying normal (> 0)
/// - `lower`: Lower truncation bound
/// - `upper`: Upper truncation bound (upper > lower)
///
/// # Example
///
/// ```rust
/// use scirs2_stats::distributions::truncated::TruncatedNormal;
///
/// let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).expect("valid params");
/// let pdf = tn.pdf(0.0);
/// // PDF at mean should be higher than standard normal due to renormalization
/// assert!(pdf > 0.3989); // std normal PDF at 0
/// ```
#[derive(Debug, Clone)]
pub struct TruncatedNormal<F: Float> {
    /// Mean of the base normal distribution
    pub mu: F,
    /// Standard deviation of the base normal distribution
    pub sigma: F,
    /// Lower truncation bound
    pub lower: F,
    /// Upper truncation bound
    pub upper: F,
    /// `f64` copies of the parameters used by the kernel.
    params: [f64; 4],
    /// Standardized, scaled kernel on `[(lower - mu) / sigma, (upper - mu) / sigma]`.
    kernel: TruncStdNormal,
}

impl<F: Float + NumCast + Debug + std::fmt::Display> TruncatedNormal<F> {
    /// Create a new truncated normal distribution.
    ///
    /// # Arguments
    ///
    /// * `mu` - Mean of the underlying normal
    /// * `sigma` - Standard deviation (> 0)
    /// * `lower` - Lower truncation bound
    /// * `upper` - Upper truncation bound (must be > lower)
    ///
    /// # Errors
    ///
    /// Returns error if a parameter is NaN, `mu` or `sigma` is not finite,
    /// sigma <= 0, lower >= upper, or the interval carries no representable
    /// probability mass.
    pub fn new(mu: F, sigma: F, lower: F, upper: F) -> StatsResult<Self> {
        let convert = |value: F, name: &str| -> StatsResult<f64> {
            value.to_f64().ok_or_else(|| {
                StatsError::InvalidArgument(format!("{name} is not representable as f64"))
            })
        };
        let mu_f = convert(mu, "mu")?;
        let sigma_f = convert(sigma, "sigma")?;
        let lower_f = convert(lower, "lower")?;
        let upper_f = convert(upper, "upper")?;
        if mu_f.is_nan() || sigma_f.is_nan() || lower_f.is_nan() || upper_f.is_nan() {
            return Err(StatsError::InvalidArgument(
                "parameters must not be NaN".to_string(),
            ));
        }
        if !mu_f.is_finite() || !sigma_f.is_finite() {
            return Err(StatsError::InvalidArgument(
                "mu and sigma must be finite".to_string(),
            ));
        }
        if sigma_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "sigma must be positive".to_string(),
            ));
        }
        if lower_f >= upper_f {
            return Err(StatsError::InvalidArgument(
                "lower bound must be strictly less than upper bound".to_string(),
            ));
        }
        // Standardized bounds with the low-order parts of their rounding.
        let standardize = |bound: f64| {
            if bound.is_finite() {
                let (s, e) = two_sum(bound, -mu_f);
                div_dd(s, e, sigma_f)
            } else {
                (bound, 0.0)
            }
        };
        let (alpha, alpha_err) = standardize(lower_f);
        let (beta, beta_err) = standardize(upper_f);
        // The width straight from the bounds: (b - a) after standardizing
        // would carry the rounding of both bounds into a narrow interval.
        let width = (upper_f - lower_f) / sigma_f;
        let kernel =
            TruncStdNormal::new(alpha, alpha_err, beta, beta_err, width).ok_or_else(|| {
                StatsError::InvalidArgument(
                    "Normalization constant (Φ(β) - Φ(α)) is zero; \
                 truncation interval likely too narrow relative to sigma"
                        .to_string(),
                )
            })?;
        Ok(Self {
            mu,
            sigma,
            lower,
            upper,
            params: [mu_f, sigma_f, lower_f, upper_f],
            kernel,
        })
    }

    /// Kernel point for `x` in `(lower, upper)` (working frame).
    ///
    /// The standardized value and the distances to the bounds are formed in
    /// double-double (exact difference, then a corrected division), so the
    /// exponent `t^2 / 2` of a far-tail point keeps full accuracy.
    fn point(&self, x: f64) -> Point {
        let [mu, sigma, lower, upper] = self.params;
        let scaled_diff = |from: f64, to: f64| {
            let (s, e) = two_sum(to, -from);
            div_dd(s, e, sigma)
        };
        let (t, t_err) = scaled_diff(mu, x);
        let (d_lo, d_lo_err) = if lower.is_finite() {
            scaled_diff(lower, x)
        } else {
            (f64::INFINITY, 0.0)
        };
        let (d_hi, d_hi_err) = if upper.is_finite() {
            scaled_diff(x, upper)
        } else {
            (f64::INFINITY, 0.0)
        };
        if self.kernel.mirrored() {
            Point {
                t: -t,
                d_lo: d_hi,
                d_hi: d_lo,
                t_err: -t_err,
                d_lo_err: d_hi_err,
            }
        } else {
            Point {
                t,
                d_lo,
                d_hi,
                t_err,
                d_lo_err,
            }
        }
    }

    fn to_f(value: f64) -> F {
        F::from(value).unwrap_or_else(F::nan)
    }

    /// PDF of the truncated normal at x.
    pub fn pdf(&self, x: F) -> F {
        let Some(x) = x.to_f64() else {
            return F::nan();
        };
        let [_, sigma, lower, upper] = self.params;
        if x.is_nan() {
            return F::nan();
        }
        if x < lower || x > upper {
            return F::zero();
        }
        Self::to_f(self.kernel.density(self.point(x)) / (sigma * self.kernel.total()))
    }

    /// Log-PDF of the truncated normal at x (finite wherever the density is
    /// positive, also where the density itself underflows).
    pub fn logpdf(&self, x: F) -> F {
        let Some(x) = x.to_f64() else {
            return F::nan();
        };
        let [_, sigma, lower, upper] = self.params;
        if x.is_nan() {
            return F::nan();
        }
        if x < lower || x > upper {
            return F::neg_infinity();
        }
        Self::to_f(self.kernel.ln_density(self.point(x)) - (sigma * self.kernel.total()).ln())
    }

    /// CDF of the truncated normal at x.
    pub fn cdf(&self, x: F) -> F {
        let Some(x) = x.to_f64() else {
            return F::nan();
        };
        let [_, _, lower, upper] = self.params;
        if x.is_nan() {
            return F::nan();
        }
        if x <= lower {
            return F::zero();
        }
        if x >= upper {
            return F::one();
        }
        let point = self.point(x);
        let mass = if self.kernel.mirrored() {
            self.kernel.mass_hi(point)
        } else {
            self.kernel.mass_lo(point)
        };
        Self::to_f((mass / self.kernel.total()).clamp(0.0, 1.0))
    }

    /// Survival function `P(X > x) = 1 - CDF(x)`, computed directly (never as
    /// `1 - cdf`), so the upper tail keeps full relative accuracy.
    pub fn sf(&self, x: F) -> F {
        let Some(x) = x.to_f64() else {
            return F::nan();
        };
        let [_, _, lower, upper] = self.params;
        if x.is_nan() {
            return F::nan();
        }
        if x <= lower {
            return F::one();
        }
        if x >= upper {
            return F::zero();
        }
        let point = self.point(x);
        let mass = if self.kernel.mirrored() {
            self.kernel.mass_lo(point)
        } else {
            self.kernel.mass_hi(point)
        };
        Self::to_f((mass / self.kernel.total()).clamp(0.0, 1.0))
    }

    /// Quantile whose lower-tail (`is_upper_tail = false`) or upper-tail
    /// probability is `tail`, the exactly known (smaller) tail.
    fn quantile(&self, tail: f64, is_upper_tail: bool) -> StatsResult<F> {
        let [mu, sigma, lower, upper] = self.params;
        let target = tail * self.kernel.total();
        // In the working frame a lower tail of the caller is a lower tail
        // unless the frame is reflected.
        let solve_upper = is_upper_tail != self.kernel.mirrored();
        let t = self.kernel.solve(target, solve_upper);
        if t.is_nan() {
            return Err(StatsError::ComputationError(
                "truncated normal quantile iteration did not converge".to_string(),
            ));
        }
        let standardized = if self.kernel.mirrored() { -t } else { t };
        let x = (mu + sigma * standardized).max(lower).min(upper);
        Ok(Self::to_f(x))
    }

    /// Validates a probability argument.
    fn probability(p: F) -> StatsResult<f64> {
        let value = p.to_f64().unwrap_or(f64::NAN);
        if value.is_nan() || !(0.0..=1.0).contains(&value) {
            return Err(StatsError::InvalidArgument(
                "probability p must be in [0, 1]".to_string(),
            ));
        }
        Ok(value)
    }

    /// Inverse CDF (quantile function) of the truncated normal.
    ///
    /// For `p <= 1/2` the lower-tail mass `p Z` is matched; above, the
    /// upper-tail mass `(1 - p) Z` (`1 - p` is exact there), so both tails are
    /// solved where they carry relative accuracy.
    ///
    /// # Errors
    ///
    /// Returns error if p is NaN or outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        let p = Self::probability(p)?;
        if p == 0.0 {
            return Ok(self.lower);
        }
        if p == 1.0 {
            return Ok(self.upper);
        }
        if p <= 0.5 {
            self.quantile(p, false)
        } else {
            self.quantile(1.0 - p, true)
        }
    }

    /// Inverse survival function: the `x` with `sf(x) = q`.
    ///
    /// Solved from `q` itself (not as `ppf(1 - q)`, which cannot represent
    /// upper-tail probabilities below ~1e-16), so upper quantiles keep full
    /// relative accuracy for `q` down to 1e-300.
    ///
    /// # Errors
    ///
    /// Returns error if q is NaN or outside [0, 1].
    pub fn isf(&self, q: F) -> StatsResult<F> {
        let q = Self::probability(q)?;
        if q == 0.0 {
            return Ok(self.upper);
        }
        if q == 1.0 {
            return Ok(self.lower);
        }
        if q <= 0.5 {
            self.quantile(q, true)
        } else {
            self.quantile(1.0 - q, false)
        }
    }

    /// Generate random samples using the inverse-CDF method.
    ///
    /// # Arguments
    ///
    /// * `size` - Number of samples to draw
    /// * `seed` - Optional random seed
    pub fn rvs(&self, size: usize, seed: Option<u64>) -> StatsResult<Array1<F>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42);
                StdRng::seed_from_u64(s)
            }
        };

        let mut samples = Vec::with_capacity(size);
        for _ in 0..size {
            let u: f64 = rng.random();
            let p = F::from(u).expect("F::from should not fail for f64 uniform sample in [0,1)");
            let x = self.ppf(p)?;
            samples.push(x);
        }
        Ok(Array1::from_vec(samples))
    }

    /// Scaled densities at the two bounds of the working frame and the
    /// standardized bounds (`0 * inf` terms are dropped).
    fn bound_moments(&self) -> (f64, f64, f64, f64) {
        let [mu, sigma, lower, upper] = self.params;
        let alpha = (lower - mu) / sigma;
        let beta = (upper - mu) / sigma;
        let (a, b) = if self.kernel.mirrored() {
            (-beta, -alpha)
        } else {
            (alpha, beta)
        };
        let width = (upper - lower) / sigma;
        let at = |t: f64, d_lo: f64| {
            if t.is_infinite() {
                0.0
            } else {
                self.kernel.density(Point::new(t, d_lo, width - d_lo))
            }
        };
        (a, b, at(a, 0.0), at(b, width))
    }

    /// Mean of the truncated normal distribution.
    ///
    /// Formula: μ + σ * (φ(α) - φ(β)) / Z
    /// where φ is the standard normal PDF, Z = Φ(β) - Φ(α); evaluated with the
    /// kernel's scaled densities and mass, so it stays finite in the far tails.
    pub fn mean(&self) -> F {
        let [mu, sigma, _, _] = self.params;
        let (_, _, phi_a, phi_b) = self.bound_moments();
        let shift = (phi_a - phi_b) / self.kernel.total();
        let shift = if self.kernel.mirrored() {
            -shift
        } else {
            shift
        };
        Self::to_f(mu + sigma * shift)
    }

    /// Variance of the truncated normal distribution.
    ///
    /// Formula: σ² * (1 + (α·φ(α) - β·φ(β))/Z - ((φ(α) - φ(β))/Z)²)
    pub fn var(&self) -> F {
        let [_, sigma, _, _] = self.params;
        let (a, b, phi_a, phi_b) = self.bound_moments();
        let total = self.kernel.total();
        let ratio = (phi_a - phi_b) / total;
        let term = |t: f64, phi: f64| if phi == 0.0 { 0.0 } else { t * phi };
        let correction = (term(a, phi_a) - term(b, phi_b)) / total;
        Self::to_f(sigma * sigma * (1.0 + correction - ratio * ratio))
    }
}

// ============================================================
// TruncatedExponential
// ============================================================

/// Truncated Exponential distribution
///
/// An exponential distribution with support restricted to [lower, upper].
///
/// # Example
///
/// ```
/// use scirs2_stats::distributions::truncated::TruncatedExponential;
///
/// // Exponential with rate=1, restricted to [0, 3]
/// let te = TruncatedExponential::new(1.0f64, 0.0, 3.0).expect("valid params");
/// let mean = te.mean();
/// // Mean should be positive and less than the upper bound
/// assert!(mean > 0.0 && mean < 3.0);
/// ```
#[derive(Debug, Clone)]
pub struct TruncatedExponential<F: Float> {
    /// Rate parameter λ > 0
    pub rate: F,
    /// Lower truncation bound (>= 0 for exponential)
    pub lower: F,
    /// Upper truncation bound
    pub upper: F,
    /// Probability mass of the residual interval [0, upper - lower].
    z: F,
}

impl<F: Float + NumCast + Debug + std::fmt::Display> TruncatedExponential<F> {
    /// Create a new truncated exponential distribution.
    ///
    /// # Arguments
    ///
    /// * `rate` - Rate parameter λ > 0
    /// * `lower` - Lower bound (>= 0)
    /// * `upper` - Upper bound (> lower)
    ///
    /// # Errors
    ///
    /// Returns an error if the rate or lower bound is nonfinite, the upper bound is NaN,
    /// rate <= 0, lower < 0, or lower >= upper.
    pub fn new(rate: F, lower: F, upper: F) -> StatsResult<Self> {
        if !rate.is_finite() || rate <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "rate must be positive".to_string(),
            ));
        }
        if !lower.is_finite() || lower < F::zero() {
            return Err(StatsError::InvalidArgument(
                "lower bound must be >= 0 for exponential distribution".to_string(),
            ));
        }
        if upper.is_nan() || lower >= upper {
            return Err(StatsError::InvalidArgument(
                "lower bound must be strictly less than upper bound".to_string(),
            ));
        }

        // By memorylessness, X - lower has the same exponential law on
        // [0, upper - lower]. This also works when both original CDFs round to 1.
        let z = -(-rate * (upper - lower)).exp_m1();

        if z <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "Normalization constant is zero".to_string(),
            ));
        }

        Ok(Self {
            rate,
            lower,
            upper,
            z,
        })
    }

    /// PDF of the truncated exponential at x.
    pub fn pdf(&self, x: F) -> F {
        if x < self.lower || x > self.upper {
            return F::zero();
        }
        self.rate * (-self.rate * (x - self.lower)).exp() / self.z
    }

    /// Log-PDF of the truncated exponential at x.
    pub fn logpdf(&self, x: F) -> F {
        if x < self.lower || x > self.upper {
            return F::neg_infinity();
        }
        self.rate.ln() - self.rate * (x - self.lower) - self.z.ln()
    }

    /// CDF of the truncated exponential at x.
    pub fn cdf(&self, x: F) -> F {
        if x <= self.lower {
            return F::zero();
        }
        if x >= self.upper {
            return F::one();
        }
        -(-self.rate * (x - self.lower)).exp_m1() / self.z
    }

    /// Inverse CDF (quantile function).
    ///
    /// # Errors
    ///
    /// Returns error if p is outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if p.is_nan() || p < F::zero() || p > F::one() {
            return Err(StatsError::InvalidArgument(
                "probability p must be in [0, 1]".to_string(),
            ));
        }
        if p == F::zero() {
            return Ok(self.lower);
        }
        if p == F::one() {
            return Ok(self.upper);
        }
        // Near the upper endpoint form 1 - p*z as a sum of two positive
        // terms, retaining the exponential tail even when z rounded to one.
        let half = F::from(0.5).expect("0.5 is representable");
        let log_tail = if p * self.z > half {
            let width = self.upper - self.lower;
            (F::one() - p + p * (-self.rate * width).exp()).ln()
        } else {
            (-p * self.z).ln_1p()
        };
        Ok((self.lower - log_tail / self.rate).min(self.upper))
    }

    /// Generate random samples using the inverse-CDF method.
    pub fn rvs(&self, size: usize, seed: Option<u64>) -> StatsResult<Array1<F>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42);
                StdRng::seed_from_u64(s)
            }
        };

        let mut samples = Vec::with_capacity(size);
        for _ in 0..size {
            let u: f64 = rng.random();
            let p = F::from(u).expect("F::from should not fail for f64 uniform sample in [0,1)");
            let x = self.ppf(p)?;
            samples.push(x);
        }
        Ok(Array1::from_vec(samples))
    }

    /// Mean of the truncated exponential.
    pub fn mean(&self) -> F {
        let width = self.upper - self.lower;
        let u = self.rate * width;
        if u.is_infinite() {
            return self.lower + self.rate.recip();
        }
        // For a short interval expand 1/u - 1/expm1(u) at zero.
        if u < F::from(0.05).expect("constant") {
            let c = |x| F::from(x).expect("constant");
            let u2 = u * u;
            let correction = c(1.0 / 12.0)
                - u2 * (c(1.0 / 720.0) - u2 * (c(1.0 / 30240.0) - u2 * c(1.0 / 1209600.0)));
            return self.lower + width * (c(0.5) - u * correction);
        }
        self.lower + (self.rate.recip() - width / u.exp_m1())
    }

    /// Variance of the truncated exponential.
    pub fn var(&self) -> F {
        let width = self.upper - self.lower;
        let u = self.rate * width;
        if u.is_infinite() {
            return self.rate.recip().powi(2);
        }
        // The variance is the negative rate derivative of the mean. Work
        // entirely in the residual interval to avoid subtracting large moments.
        if u < F::from(0.05).expect("constant") {
            let c = |x| F::from(x).expect("constant");
            let u2 = u * u;
            let factor = c(1.0 / 12.0)
                - u2 * (c(1.0 / 240.0) - u2 * (c(1.0 / 6048.0) - u2 * c(1.0 / 172800.0)));
            return width * (width * factor);
        }
        let ratio = u / self.z * (-(u / F::from(2.0).expect("constant"))).exp();
        (F::one() - ratio * ratio) / self.rate / self.rate
    }
}

// ============================================================
// TruncatedGamma
// ============================================================

/// Truncated Gamma distribution
///
/// A gamma distribution with support restricted to [lower, upper].
///
/// The Gamma(α, β) distribution has shape parameter α > 0 and rate β > 0
/// (equivalently, scale θ = 1/β).
///
/// # Example
///
/// ```rust
/// use scirs2_stats::distributions::truncated::TruncatedGamma;
///
/// // Gamma(shape=2, rate=1) restricted to [0, 5]
/// let tg = TruncatedGamma::new(2.0f64, 1.0, 0.0, 5.0).expect("valid params");
/// let pdf_at_2 = tg.pdf(2.0);
/// assert!(pdf_at_2 > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct TruncatedGamma<F: Float> {
    /// Shape parameter α > 0
    pub shape: F,
    /// Rate parameter β > 0
    pub rate: F,
    /// Lower truncation bound (>= 0 for gamma)
    pub lower: F,
    /// Upper truncation bound
    pub upper: F,
    /// Normalization constant: Γ_reg(α, β·lower) - ... Actually CDF(upper) - CDF(lower)
    z: F,
}

impl<F: Float + NumCast + Debug + std::fmt::Display> TruncatedGamma<F> {
    /// Create a new truncated gamma distribution.
    ///
    /// # Arguments
    ///
    /// * `shape` - Shape parameter α > 0
    /// * `rate` - Rate parameter β > 0 (scale = 1/rate)
    /// * `lower` - Lower truncation bound (>= 0)
    /// * `upper` - Upper truncation bound
    ///
    /// # Errors
    ///
    /// Returns error if shape <= 0, rate <= 0, lower < 0, or lower >= upper.
    pub fn new(shape: F, rate: F, lower: F, upper: F) -> StatsResult<Self> {
        if shape <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "shape must be positive".to_string(),
            ));
        }
        if rate <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "rate must be positive".to_string(),
            ));
        }
        if lower < F::zero() {
            return Err(StatsError::InvalidArgument(
                "lower bound must be >= 0 for gamma distribution".to_string(),
            ));
        }
        if lower >= upper {
            return Err(StatsError::InvalidArgument(
                "lower bound must be strictly less than upper bound".to_string(),
            ));
        }

        let cdf_lower = gamma_cdf(shape, rate, lower);
        let cdf_upper = gamma_cdf(shape, rate, upper);
        let z = cdf_upper - cdf_lower;

        if z <= F::from(1e-15).expect("F::from should not fail for 1e-15") {
            return Err(StatsError::InvalidArgument(
                "Normalization constant is effectively zero; \
                 truncation interval may be too narrow or outside main support"
                    .to_string(),
            ));
        }

        Ok(Self {
            shape,
            rate,
            lower,
            upper,
            z,
        })
    }

    /// PDF of the truncated gamma at x.
    pub fn pdf(&self, x: F) -> F {
        if x < self.lower || x > self.upper {
            return F::zero();
        }
        gamma_pdf(self.shape, self.rate, x) / self.z
    }

    /// Log-PDF of the truncated gamma at x.
    pub fn logpdf(&self, x: F) -> F {
        if x < self.lower || x > self.upper {
            return F::neg_infinity();
        }
        gamma_logpdf(self.shape, self.rate, x) - self.z.ln()
    }

    /// CDF of the truncated gamma at x.
    pub fn cdf(&self, x: F) -> F {
        if x <= self.lower {
            return F::zero();
        }
        if x >= self.upper {
            return F::one();
        }
        let cdf_lower = gamma_cdf(self.shape, self.rate, self.lower);
        (gamma_cdf(self.shape, self.rate, x) - cdf_lower) / self.z
    }

    /// Inverse CDF via bisection.
    ///
    /// # Errors
    ///
    /// Returns error if p is outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if p < F::zero() || p > F::one() {
            return Err(StatsError::InvalidArgument(
                "probability p must be in [0, 1]".to_string(),
            ));
        }
        if p == F::zero() {
            return Ok(self.lower);
        }
        if p == F::one() {
            return Ok(self.upper);
        }
        // Bisection on the CDF
        let mut lo = self.lower;
        let mut hi = self.upper;
        let eps = F::from(1e-10).expect("F::from should not fail for 1e-10");
        for _ in 0..100 {
            let mid = (lo + hi) / F::from(2.0).expect("F::from should not fail for 2.0");
            if self.cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo < eps {
                break;
            }
        }
        Ok((lo + hi) / F::from(2.0).expect("F::from should not fail for 2.0"))
    }

    /// Generate random samples using the inverse-CDF method.
    pub fn rvs(&self, size: usize, seed: Option<u64>) -> StatsResult<Array1<F>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42);
                StdRng::seed_from_u64(s)
            }
        };

        let mut samples = Vec::with_capacity(size);
        for _ in 0..size {
            let u: f64 = rng.random();
            let p = F::from(u).expect("F::from should not fail for f64 uniform sample in [0,1)");
            let x = self.ppf(p)?;
            samples.push(x);
        }
        Ok(Array1::from_vec(samples))
    }

    /// Mean of the truncated gamma (numerical via quadrature).
    pub fn mean(&self) -> F {
        // Numerical integration via midpoint rule (100 points)
        let n = 200usize;
        let h =
            (self.upper - self.lower) / F::from(n).expect("F::from should not fail for usize n");
        let mut sum = F::zero();
        for i in 0..n {
            let x = self.lower
                + h * F::from(i).expect("F::from should not fail for usize i")
                + h / F::from(2.0).expect("F::from should not fail for 2.0");
            sum = sum + x * self.pdf(x);
        }
        sum * h
    }

    /// Variance of the truncated gamma (numerical via quadrature).
    pub fn var(&self) -> F {
        let mu = self.mean();
        let n = 200usize;
        let h =
            (self.upper - self.lower) / F::from(n).expect("F::from should not fail for usize n");
        let mut sum = F::zero();
        for i in 0..n {
            let x = self.lower
                + h * F::from(i).expect("F::from should not fail for usize i")
                + h / F::from(2.0).expect("F::from should not fail for 2.0");
            let diff = x - mu;
            sum = sum + diff * diff * self.pdf(x);
        }
        let v = sum * h;
        if v < F::zero() {
            F::zero()
        } else {
            v
        }
    }
}

// ============================================================
// Gamma distribution helpers
// ============================================================

/// Gamma PDF: f(x) = β^α / Γ(α) * x^(α-1) * exp(-β*x)
fn gamma_pdf<F: Float>(shape: F, rate: F, x: F) -> F {
    if x <= F::zero() {
        return F::zero();
    }
    gamma_logpdf(shape, rate, x).exp()
}

fn gamma_logpdf<F: Float>(shape: F, rate: F, x: F) -> F {
    if x <= F::zero() {
        return F::neg_infinity();
    }
    shape * rate.ln() - log_gamma(shape) + (shape - F::one()) * x.ln() - rate * x
}

/// Regularized incomplete gamma function P(a, x) via series expansion
/// (for the CDF: P(shape, rate*x))
fn gamma_cdf<F: Float>(shape: F, rate: F, x: F) -> F {
    if x <= F::zero() {
        return F::zero();
    }
    let x_scaled: F = rate * x;
    regularized_inc_gamma(shape, x_scaled)
}

/// Regularized incomplete gamma P(a, x) via series for x < a+1 and CF for x >= a+1
fn regularized_inc_gamma<F: Float>(a: F, x: F) -> F {
    if x < F::zero() {
        return F::zero();
    }
    if x == F::zero() {
        return F::zero();
    }
    if x < a + F::one() {
        // Series expansion
        inc_gamma_series(a, x)
    } else {
        // Continued fraction (complement)
        F::one() - inc_gamma_cf(a, x)
    }
}

/// Series expansion for the lower incomplete gamma function
fn inc_gamma_series<F: Float>(a: F, x: F) -> F {
    let max_iter = 200;
    let eps = F::from(3e-7).expect("F::from should not fail for 3e-7");

    let log_gam_a = log_gamma(a);
    let lnx = x.ln();

    let mut ap = a;
    let mut sum = F::one() / a;
    let mut del = sum;

    for _ in 0..max_iter {
        ap = ap + F::one();
        del = del * x / ap;
        sum = sum + del;
        if del.abs() < sum.abs() * eps {
            break;
        }
    }

    let result = sum * (-(x) + a * lnx - log_gam_a).exp();
    if result > F::one() {
        F::one()
    } else {
        result
    }
}

/// Continued fraction for the upper incomplete gamma function
fn inc_gamma_cf<F: Float>(a: F, x: F) -> F {
    let max_iter = 200;
    let eps = F::from(3e-7).expect("F::from should not fail for 3e-7");
    let fpmin = F::from(1e-300).expect("F::from should not fail for 1e-300");

    let log_gam_a = log_gamma(a);
    let lnx = x.ln();

    let mut b = x + F::one() - a;
    let mut c = F::one() / fpmin;
    let mut d = F::one() / b;
    let mut h = d;

    for i in 1..=max_iter {
        let fi = F::from(i).expect("F::from should not fail for loop index i");
        let an = -fi * (fi - a);
        b = b + F::from(2.0).expect("F::from should not fail for 2.0");
        d = an * d + b;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = b + an / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = F::one() / d;
        let del = d * c;
        h = h * del;
        if (del - F::one()).abs() < eps {
            break;
        }
    }

    let result = h * (-(x) + a * lnx - log_gam_a).exp();
    if result > F::one() {
        F::one()
    } else {
        result
    }
}

/// Natural logarithm of the Gamma function via Stirling's approximation
/// (Lanczos approximation, g=7, n=9)
fn log_gamma<F: Float>(x: F) -> F {
    // Lanczos coefficients for g=7
    let c = [
        0.99999999999980993_f64,
        676.5203681218851_f64,
        -1259.1392167224028_f64,
        771.323_428_777_653_1_f64,
        -176.615_029_162_140_6_f64,
        12.507_343_278_686_905_f64,
        -0.138_571_095_265_720_12_f64,
        9.984_369_578_019_572e-6_f64,
        1.505_632_735_149_311_6e-7_f64,
    ];

    let x_f64: f64 = NumCast::from(x).unwrap_or(1.0);

    if x_f64 < 0.5 {
        // Reflection formula: Γ(x)Γ(1-x) = π/sin(πx)
        let result = std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x_f64).sin().ln()
            - log_gamma_f64(1.0 - x_f64);
        return F::from(result).expect("F::from should not fail for log_gamma result");
    }

    F::from(log_gamma_f64(x_f64)).expect("F::from should not fail for log_gamma_f64 result")
}

fn log_gamma_f64(x: f64) -> f64 {
    let c = [
        0.99999999999980993_f64,
        676.5203681218851_f64,
        -1259.1392167224028_f64,
        771.3234287776531_f64,
        -176.6150291621406_f64,
        12.507343278686905_f64,
        -0.13857109526572012_f64,
        9.984369578019572e-6_f64,
        1.5056327351493116e-7_f64,
    ];
    if x < 0.5 {
        let v =
            std::f64::consts::PI - (std::f64::consts::PI * x).sin().ln() - log_gamma_f64(1.0 - x);
        return v;
    }
    let x = x - 1.0;
    let mut s = c[0];
    for (i, &ci) in c[1..].iter().enumerate() {
        s += ci / (x + (i + 1) as f64);
    }
    let t = x + 7.5; // g + 0.5
    (2.0 * std::f64::consts::PI).sqrt().ln() + t.ln() * (x + 0.5) - t + s.ln()
}

// ============================================================
// TruncatedBeta
// ============================================================

/// Truncated Beta distribution
///
/// A Beta distribution with support restricted to [lower, upper] ⊆ [0, 1].
///
/// # Example
///
/// ```rust
/// use scirs2_stats::distributions::truncated::TruncatedBeta;
///
/// // Beta(2, 5) restricted to [0.1, 0.9]
/// let tb = TruncatedBeta::new(2.0f64, 5.0, 0.1, 0.9).expect("valid params");
/// let pdf_val = tb.pdf(0.3);
/// assert!(pdf_val > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct TruncatedBeta<F: Float> {
    /// First shape parameter α > 0
    pub alpha: F,
    /// Second shape parameter β > 0
    pub beta_param: F,
    /// Lower truncation bound (in [0, 1])
    pub lower: F,
    /// Upper truncation bound (in [0, 1])
    pub upper: F,
    /// Normalization constant
    z: F,
}

impl<F: Float + NumCast + Debug + std::fmt::Display> TruncatedBeta<F> {
    /// Create a new truncated Beta distribution.
    ///
    /// # Arguments
    ///
    /// * `alpha` - First shape parameter α > 0
    /// * `beta_param` - Second shape parameter β > 0
    /// * `lower` - Lower bound (in [0, 1])
    /// * `upper` - Upper bound (in (lower, 1])
    ///
    /// # Errors
    ///
    /// Returns error if parameters are invalid.
    pub fn new(alpha: F, beta_param: F, lower: F, upper: F) -> StatsResult<Self> {
        if alpha <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "alpha must be positive".to_string(),
            ));
        }
        if beta_param <= F::zero() {
            return Err(StatsError::InvalidArgument(
                "beta must be positive".to_string(),
            ));
        }
        if lower < F::zero() || lower >= F::one() {
            return Err(StatsError::InvalidArgument(
                "lower must be in [0, 1)".to_string(),
            ));
        }
        if upper <= lower || upper > F::one() {
            return Err(StatsError::InvalidArgument(
                "upper must be in (lower, 1]".to_string(),
            ));
        }

        let cdf_lower = beta_cdf(alpha, beta_param, lower);
        let cdf_upper = beta_cdf(alpha, beta_param, upper);
        let z = cdf_upper - cdf_lower;

        if z <= F::from(1e-15).expect("F::from should not fail for 1e-15") {
            return Err(StatsError::InvalidArgument(
                "Normalization constant is effectively zero".to_string(),
            ));
        }

        Ok(Self {
            alpha,
            beta_param,
            lower,
            upper,
            z,
        })
    }

    /// PDF of the truncated beta at x.
    pub fn pdf(&self, x: F) -> F {
        if x < self.lower || x > self.upper {
            return F::zero();
        }
        beta_pdf(self.alpha, self.beta_param, x) / self.z
    }

    /// CDF of the truncated beta at x.
    pub fn cdf(&self, x: F) -> F {
        if x <= self.lower {
            return F::zero();
        }
        if x >= self.upper {
            return F::one();
        }
        let cdf_lower = beta_cdf(self.alpha, self.beta_param, self.lower);
        (beta_cdf(self.alpha, self.beta_param, x) - cdf_lower) / self.z
    }

    /// Inverse CDF via bisection.
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if p < F::zero() || p > F::one() {
            return Err(StatsError::InvalidArgument(
                "probability p must be in [0, 1]".to_string(),
            ));
        }
        if p == F::zero() {
            return Ok(self.lower);
        }
        if p == F::one() {
            return Ok(self.upper);
        }
        let mut lo = self.lower;
        let mut hi = self.upper;
        let eps = F::from(1e-10).expect("F::from should not fail for 1e-10");
        for _ in 0..100 {
            let mid = (lo + hi) / F::from(2.0).expect("F::from should not fail for 2.0");
            if self.cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo < eps {
                break;
            }
        }
        Ok((lo + hi) / F::from(2.0).expect("F::from should not fail for 2.0"))
    }

    /// Generate random samples.
    pub fn rvs(&self, size: usize, seed: Option<u64>) -> StatsResult<Array1<F>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42);
                StdRng::seed_from_u64(s)
            }
        };

        let mut samples = Vec::with_capacity(size);
        for _ in 0..size {
            let u: f64 = rng.random();
            let p = F::from(u).expect("F::from should not fail for f64 uniform sample in [0,1)");
            let x = self.ppf(p)?;
            samples.push(x);
        }
        Ok(Array1::from_vec(samples))
    }

    /// Mean of the truncated Beta (numerical).
    pub fn mean(&self) -> F {
        let n = 200usize;
        let h =
            (self.upper - self.lower) / F::from(n).expect("F::from should not fail for usize n");
        let mut sum = F::zero();
        for i in 0..n {
            let x = self.lower
                + h * F::from(i).expect("F::from should not fail for usize i")
                + h / F::from(2.0).expect("F::from should not fail for 2.0");
            sum = sum + x * self.pdf(x);
        }
        sum * h
    }

    /// Variance of the truncated Beta (numerical).
    pub fn var(&self) -> F {
        let mu = self.mean();
        let n = 200usize;
        let h =
            (self.upper - self.lower) / F::from(n).expect("F::from should not fail for usize n");
        let mut sum = F::zero();
        for i in 0..n {
            let x = self.lower
                + h * F::from(i).expect("F::from should not fail for usize i")
                + h / F::from(2.0).expect("F::from should not fail for 2.0");
            let diff = x - mu;
            sum = sum + diff * diff * self.pdf(x);
        }
        let v = sum * h;
        if v < F::zero() {
            F::zero()
        } else {
            v
        }
    }
}

// ============================================================
// Beta distribution helpers
// ============================================================

fn beta_pdf<F: Float>(a: F, b: F, x: F) -> F {
    if x <= F::zero() || x >= F::one() {
        return F::zero();
    }
    let log_beta_ab = log_beta(a, b);
    ((a - F::one()) * x.ln() + (b - F::one()) * (F::one() - x).ln() - log_beta_ab).exp()
}

fn beta_cdf<F: Float>(a: F, b: F, x: F) -> F {
    if x <= F::zero() {
        return F::zero();
    }
    if x >= F::one() {
        return F::one();
    }
    regularized_inc_beta(a, b, x)
}

fn log_beta<F: Float>(a: F, b: F) -> F {
    log_gamma(a) + log_gamma(b) - log_gamma(a + b)
}

/// Regularized incomplete beta function I_x(a, b) via continued fraction
fn regularized_inc_beta<F: Float>(a: F, b: F, x: F) -> F {
    if x < (a + F::one()) / (a + b + F::from(2.0).expect("F::from should not fail for 2.0")) {
        inc_beta_cf(a, b, x) * beta_prefactor(a, b, x)
    } else {
        F::one() - inc_beta_cf(b, a, F::one() - x) * beta_prefactor(b, a, F::one() - x)
    }
}

fn beta_prefactor<F: Float>(a: F, b: F, x: F) -> F {
    (a * x.ln() + b * (F::one() - x).ln() - log_beta(a, b)).exp() / a
}

fn inc_beta_cf<F: Float>(a: F, b: F, x: F) -> F {
    let max_iter = 200;
    let eps = F::from(3e-7).expect("F::from should not fail for 3e-7");
    let fpmin = F::from(1e-300).expect("F::from should not fail for 1e-300");

    let qab = a + b;
    let qap = a + F::one();
    let qam = a - F::one();

    let mut c = F::one();
    let mut d = F::one() - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = F::one() / d;
    let mut h = d;

    for m in 1..=max_iter {
        let mf = F::from(m).expect("F::from should not fail for loop index m");
        let two_mf = F::from(2 * m).expect("F::from should not fail for 2*m");

        // Even step
        let aa = mf * (b - mf) * x / ((qam + two_mf) * (a + two_mf));
        d = F::one() + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = F::one() + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = F::one() / d;
        h = h * d * c;

        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + two_mf) * (qap + two_mf));
        d = F::one() + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = F::one() + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = F::one() / d;
        let del = d * c;
        h = h * del;
        if (del - F::one()).abs() < eps {
            break;
        }
    }
    h
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- TruncatedNormal tests ---

    #[test]
    fn test_truncated_normal_pdf_zero_outside() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        assert_eq!(tn.pdf(-3.0), 0.0);
        assert_eq!(tn.pdf(3.0), 0.0);
    }

    #[test]
    fn test_truncated_normal_pdf_positive_inside() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        assert!(tn.pdf(0.0) > 0.0);
        assert!(tn.pdf(-1.0) > 0.0);
        assert!(tn.pdf(1.0) > 0.0);
    }

    #[test]
    fn test_truncated_normal_pdf_integrates_to_one() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        // Numerical integration with 1000 points
        let n = 1000;
        let h = 4.0 / n as f64;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = -2.0 + h * i as f64 + h / 2.0;
            sum += tn.pdf(x);
        }
        sum *= h;
        assert!((sum - 1.0).abs() < 1e-5, "Integral = {}", sum);
    }

    #[test]
    fn test_truncated_normal_cdf_bounds() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        assert_eq!(tn.cdf(-3.0), 0.0);
        assert_eq!(tn.cdf(-2.0), 0.0);
        assert_eq!(tn.cdf(2.0), 1.0);
        assert_eq!(tn.cdf(3.0), 1.0);
        let mid = tn.cdf(0.0);
        assert!(mid > 0.0 && mid < 1.0, "CDF at mean = {}", mid);
    }

    #[test]
    fn test_truncated_normal_cdf_monotone() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        let xs = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let mut prev = 0.0f64;
        for &x in &xs {
            let c = tn.cdf(x);
            assert!(c > prev, "CDF not monotone at x={}: {} <= {}", x, c, prev);
            prev = c;
        }
    }

    #[test]
    fn test_truncated_normal_mean() {
        // Half-normal: N(0,1) truncated to [0, ∞) → mean = √(2/π) ≈ 0.7979
        let tn = TruncatedNormal::new(0.0f64, 1.0, 0.0, 10.0).unwrap();
        let mean = tn.mean();
        assert!(
            (mean - 0.7979).abs() < 0.01,
            "Half-normal mean = {}, expected ≈ 0.7979",
            mean
        );
    }

    #[test]
    fn test_truncated_normal_ppf_roundtrip() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        for p in [0.1, 0.25, 0.5, 0.75, 0.9] {
            let x = tn.ppf(p).unwrap();
            let cdf_x = tn.cdf(x);
            assert!(
                (cdf_x - p).abs() < 1e-5,
                "PPF roundtrip failed: ppf({}) = {}, cdf = {}",
                p,
                x,
                cdf_x
            );
        }
    }

    #[test]
    fn test_truncated_normal_rvs() {
        let tn = TruncatedNormal::new(0.0f64, 1.0, -2.0, 2.0).unwrap();
        let samples = tn.rvs(500, Some(42)).unwrap();
        assert_eq!(samples.len(), 500);
        for &s in samples.iter() {
            assert!(s >= -2.0 && s <= 2.0, "Sample {} outside bounds [-2, 2]", s);
        }
    }

    #[test]
    fn test_truncated_normal_invalid_params() {
        assert!(TruncatedNormal::new(0.0f64, -1.0, -2.0, 2.0).is_err());
        assert!(TruncatedNormal::new(0.0f64, 1.0, 2.0, -2.0).is_err());
        assert!(TruncatedNormal::new(0.0f64, 1.0, 2.0, 2.0).is_err());
    }

    // --- TruncatedExponential tests ---

    #[test]
    fn test_truncated_exponential_tail_translation() {
        // scipy.stats.truncexpon(3, loc=1000). The two original CDFs both
        // round to one, although the conditional distribution is well-defined.
        let dist = TruncatedExponential::new(1.0_f64, 1000.0, 1003.0).expect("valid tail");
        assert!((dist.pdf(1000.0) - 1.052395696491256).abs() < 1e-14);
        assert!((dist.logpdf(1000.0) - 0.051069180942701596).abs() < 1e-14);
        let median = dist.ppf(0.5).expect("valid probability");
        assert!((median - 1000.6445598289862).abs() < 1e-12);
        assert!((dist.cdf(median) - 0.5).abs() < 1e-12);
        assert!((dist.mean() - 1000.8428129105262).abs() < 1e-12);
        assert!((dist.var() - 0.5037309504814621).abs() < 1e-14);
    }

    #[test]
    fn test_truncated_exponential_narrow_and_unbounded() {
        let width = 1e-8_f64;
        let dist = TruncatedExponential::new(1.0, 0.0, width).expect("narrow interval");
        assert!((dist.mean() / width - (0.5 - width / 12.0)).abs() < 1e-15);
        assert!((dist.var() / width.powi(2) - 1.0 / 12.0).abs() < 1e-15);
        let tail = TruncatedExponential::new(2.0, 40.0, f64::INFINITY).expect("open tail");
        assert_eq!(tail.mean(), 40.5);
        assert_eq!(tail.var(), 0.25);
        assert_eq!(tail.ppf(1.0).expect("endpoint"), f64::INFINITY);
        assert!(tail.ppf(f64::NAN).is_err());
    }

    #[test]
    fn test_truncated_exponential_pdf_bounds() {
        let te = TruncatedExponential::new(1.0f64, 0.0, 3.0).unwrap();
        assert_eq!(te.pdf(-1.0), 0.0);
        assert_eq!(te.pdf(4.0), 0.0);
        assert!(te.pdf(1.0) > 0.0);
    }

    #[test]
    fn test_truncated_exponential_cdf_bounds() {
        let te = TruncatedExponential::new(1.0f64, 0.0, 3.0).unwrap();
        assert_eq!(te.cdf(-1.0), 0.0);
        assert_eq!(te.cdf(0.0), 0.0);
        assert_eq!(te.cdf(3.0), 1.0);
    }

    #[test]
    fn test_truncated_exponential_pdf_integrates_to_one() {
        let te = TruncatedExponential::new(2.0f64, 0.5, 3.0).unwrap();
        let n = 1000;
        let h = 2.5 / n as f64;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = 0.5 + h * i as f64 + h / 2.0;
            sum += te.pdf(x);
        }
        sum *= h;
        assert!((sum - 1.0).abs() < 1e-5, "Integral = {}", sum);
    }

    #[test]
    fn test_truncated_exponential_mean() {
        // Exp(rate=1) truncated to [0, 3]
        // E[X | 0 <= X <= 3] = 1/lambda + (a*e^{-a} - b*e^{-b})/(e^{-a} - e^{-b})
        //   = 1 + (0 - 3*e^{-3})/(1 - e^{-3}) = 1 - 3*e^{-3}/(1 - e^{-3}) ≈ 0.8428
        let te = TruncatedExponential::new(1.0f64, 0.0, 3.0).expect("valid truncated exponential");
        let mean = te.mean();
        assert!(
            (mean - 0.8428).abs() < 0.005,
            "Mean = {}, expected ≈ 0.8428",
            mean
        );
    }

    #[test]
    fn test_truncated_exponential_ppf_roundtrip() {
        let te = TruncatedExponential::new(1.5f64, 0.2, 4.0).unwrap();
        for p in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let x = te.ppf(p).unwrap();
            let cdf_x = te.cdf(x);
            assert!(
                (cdf_x - p).abs() < 1e-8,
                "PPF roundtrip: ppf({}) = {}, cdf = {}",
                p,
                x,
                cdf_x
            );
        }
    }

    #[test]
    fn test_truncated_exponential_rvs() {
        let te = TruncatedExponential::new(1.0f64, 0.5, 5.0).unwrap();
        let samples = te.rvs(200, Some(123)).unwrap();
        assert_eq!(samples.len(), 200);
        for &s in samples.iter() {
            assert!(s >= 0.5 && s <= 5.0, "Sample {} outside [0.5, 5]", s);
        }
    }

    // --- TruncatedGamma tests ---

    #[test]
    fn test_truncated_gamma_pdf_bounds() {
        let tg = TruncatedGamma::new(2.0f64, 1.0, 0.0, 5.0).unwrap();
        assert_eq!(tg.pdf(-1.0), 0.0);
        assert_eq!(tg.pdf(6.0), 0.0);
        assert!(tg.pdf(2.0) > 0.0);
    }

    #[test]
    fn test_truncated_gamma_pdf_integrates_to_one() {
        let tg = TruncatedGamma::new(2.0f64, 1.0, 0.5, 5.0).unwrap();
        let n = 1000;
        let h = 4.5 / n as f64;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = 0.5 + h * i as f64 + h / 2.0;
            sum += tg.pdf(x);
        }
        sum *= h;
        assert!((sum - 1.0).abs() < 1e-4, "Integral = {}", sum);
    }

    #[test]
    fn test_truncated_gamma_cdf_monotone() {
        let tg = TruncatedGamma::new(3.0f64, 0.5, 1.0, 8.0).unwrap();
        let xs = [2.0, 3.0, 4.0, 5.0, 6.0];
        let mut prev = 0.0f64;
        for &x in &xs {
            let c = tg.cdf(x);
            assert!(c > prev, "CDF not monotone at {}", x);
            prev = c;
        }
    }

    #[test]
    fn test_truncated_gamma_ppf_roundtrip() {
        let tg = TruncatedGamma::new(2.0f64, 0.5, 0.0, 10.0).unwrap();
        for p in [0.2, 0.4, 0.6, 0.8] {
            let x = tg.ppf(p).unwrap();
            let c = tg.cdf(x);
            assert!(
                (c - p).abs() < 1e-5,
                "PPF roundtrip: ppf({}) = {}, cdf = {}",
                p,
                x,
                c
            );
        }
    }

    #[test]
    fn test_truncated_gamma_rvs() {
        let tg = TruncatedGamma::new(2.0f64, 1.0, 0.5, 5.0).unwrap();
        let samples = tg.rvs(200, Some(99)).unwrap();
        assert_eq!(samples.len(), 200);
        for &s in samples.iter() {
            assert!(s >= 0.5 && s <= 5.0, "Sample {} outside [0.5, 5]", s);
        }
    }

    // --- TruncatedBeta tests ---

    #[test]
    fn test_truncated_beta_pdf_bounds() {
        let tb = TruncatedBeta::new(2.0f64, 5.0, 0.1, 0.9).unwrap();
        assert_eq!(tb.pdf(-0.1), 0.0);
        assert_eq!(tb.pdf(0.95), 0.0);
        assert!(tb.pdf(0.3) > 0.0);
    }

    #[test]
    fn test_truncated_beta_pdf_integrates_to_one() {
        let tb = TruncatedBeta::new(2.0f64, 3.0, 0.1, 0.9).unwrap();
        let n = 1000;
        let h = 0.8 / n as f64;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = 0.1 + h * i as f64 + h / 2.0;
            sum += tb.pdf(x);
        }
        sum *= h;
        assert!((sum - 1.0).abs() < 1e-4, "Integral = {}", sum);
    }

    #[test]
    fn test_truncated_beta_ppf_roundtrip() {
        let tb = TruncatedBeta::new(3.0f64, 2.0, 0.0, 0.8).unwrap();
        for p in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let x = tb.ppf(p).unwrap();
            let c = tb.cdf(x);
            assert!(
                (c - p).abs() < 1e-5,
                "PPF roundtrip: ppf({}) = {}, cdf = {}",
                p,
                x,
                c
            );
        }
    }
}
