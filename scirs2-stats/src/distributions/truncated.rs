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
use super::truncated_kernel::{Family, TruncatedKernel};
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
    /// rate, lower bound, and `rate * (upper - lower)`
    params: [f64; 3],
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
    /// Returns error if rate <= 0, lower < 0, or lower >= upper.
    pub fn new(rate: F, lower: F, upper: F) -> StatsResult<Self> {
        let ([rate_f, lower_f], upper_f) = to_parameters([rate, lower], upper)?;
        if rate_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "rate must be positive".to_string(),
            ));
        }
        if lower_f < 0.0 {
            return Err(StatsError::InvalidArgument(
                "lower bound must be >= 0 for exponential distribution".to_string(),
            ));
        }
        if lower_f >= upper_f {
            return Err(StatsError::InvalidArgument(
                "lower bound must be strictly less than upper bound".to_string(),
            ));
        }

        Ok(Self {
            rate,
            lower,
            upper,
            params: [rate_f, lower_f, rate_f * (upper_f - lower_f)],
        })
    }

    // The exponential distribution is memoryless: X - lower is an exponential variable
    // truncated to [0, upper - lower]. All methods work with that distance, which keeps the
    // factor exp(-rate * lower) (0 far out in the tail) out of every formula.

    /// `rate * (x - lower)`
    fn scaled_distance(&self, x: F) -> f64 {
        let [rate, lower, _] = self.params;
        rate * (x.to_f64().unwrap_or(f64::NAN) - lower)
    }

    /// PDF of the truncated exponential at x.
    pub fn pdf(&self, x: F) -> F {
        from_f64(self.ln_density(x).exp())
    }

    /// Log-PDF of the truncated exponential at x.
    pub fn logpdf(&self, x: F) -> F {
        from_f64(self.ln_density(x))
    }

    fn ln_density(&self, x: F) -> f64 {
        if x < self.lower || x > self.upper {
            return f64::NEG_INFINITY;
        }
        let [rate, _, width] = self.params;
        rate.ln() - self.scaled_distance(x) - (-(-width).exp_m1()).ln()
    }

    /// CDF of the truncated exponential at x.
    pub fn cdf(&self, x: F) -> F {
        if x <= self.lower {
            return F::zero();
        }
        if x >= self.upper {
            return F::one();
        }
        let [_, _, width] = self.params;
        from_f64((-self.scaled_distance(x)).exp_m1() / (-width).exp_m1())
    }

    /// Inverse CDF (quantile function).
    ///
    /// # Errors
    ///
    /// Returns error if p is outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if !(p >= F::zero() && p <= F::one()) {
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
        let [rate, lower, width] = self.params;
        let p = p.to_f64().unwrap_or(f64::NAN);
        // exp(-distance) = 1 - p (1 - exp(-width))
        let distance = if p <= 0.5 {
            -(p * (-width).exp_m1()).ln_1p()
        } else {
            -((1.0 - p) + p * (-width).exp()).ln()
        };
        let x: F = from_f64(lower + distance / rate);
        Ok(x.max(self.lower).min(self.upper))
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
    ///
    /// With `w = λ (upper - lower)`: `lower + (1 - w / (e^w - 1)) / λ`
    pub fn mean(&self) -> F {
        let [rate, lower, width] = self.params;
        // 1 - w / (e^w - 1) = (e^w - 1 - w) / (e^w - 1)
        let mean_distance = if width < 1.0 {
            exp_series(width, 2, 1) / width.exp_m1()
        } else if width > 700.0 {
            1.0
        } else {
            1.0 - width / width.exp_m1()
        };
        from_f64(lower + mean_distance / rate)
    }

    /// Variance of the truncated exponential.
    ///
    /// With `h = λ (upper - lower) / 2`: `(1 - (h / sinh h)^2) / λ^2`
    pub fn var(&self) -> F {
        let [rate, _, width] = self.params;
        let h = 0.5 * width;
        let (ratio, complement) = if h < 1.0 {
            // sinh h - h = h^3/3! + h^5/5! + ...
            (h / h.sinh(), exp_series(h, 3, 2) / h.sinh())
        } else if h > 700.0 {
            (0.0, 1.0)
        } else {
            let ratio = h / h.sinh();
            (ratio, 1.0 - ratio)
        };
        from_f64(complement * (1.0 + ratio) / rate / rate)
    }
}

/// `F` for an `f64` result, `NaN` if it has no representation
fn from_f64<F: Float>(value: f64) -> F {
    F::from(value).unwrap_or_else(F::nan)
}

/// Parameters as `f64`; all must be finite, except for `upper`, which may be infinite.
fn to_parameters<F: Float, const N: usize>(
    finite: [F; N],
    upper: F,
) -> StatsResult<([f64; N], f64)> {
    let finite = finite.map(|value| value.to_f64().unwrap_or(f64::NAN));
    let upper = upper.to_f64().unwrap_or(f64::NAN);
    if finite.iter().any(|value| !value.is_finite()) || upper.is_nan() {
        return Err(StatsError::InvalidArgument(
            "parameters must be finite; only the upper bound may be infinite".to_string(),
        ));
    }
    Ok((finite, upper))
}

/// `x^first / first! + x^(first + step) / (first + step)! + ...` for `0 <= x <= 1`
fn exp_series(x: f64, first: u32, step: u32) -> f64 {
    let mut term = 1.0;
    let mut index = 0;
    let mut sum = 0.0;
    while index < 24 {
        index += 1;
        term *= x / index as f64;
        if index >= first && (index - first) % step == 0 {
            sum += term;
        }
    }
    sum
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
    kernel: TruncatedKernel,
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
        let ([shape_f, rate_f, lower_f], upper_f) = to_parameters([shape, rate, lower], upper)?;
        if shape_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "shape must be positive".to_string(),
            ));
        }
        if rate_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "rate must be positive".to_string(),
            ));
        }
        if lower_f < 0.0 {
            return Err(StatsError::InvalidArgument(
                "lower bound must be >= 0 for gamma distribution".to_string(),
            ));
        }
        if lower_f >= upper_f {
            return Err(StatsError::InvalidArgument(
                "lower bound must be strictly less than upper bound".to_string(),
            ));
        }

        let family = Family::Gamma {
            shape: shape_f,
            rate: rate_f,
        };
        let kernel = TruncatedKernel::new(family, lower_f, upper_f).ok_or_else(|| {
            StatsError::InvalidArgument(
                "the density cannot be normalized on the truncation interval".to_string(),
            )
        })?;

        Ok(Self {
            shape,
            rate,
            lower,
            upper,
            kernel,
        })
    }

    /// PDF of the truncated gamma at x.
    pub fn pdf(&self, x: F) -> F {
        self.logpdf(x).exp()
    }

    /// Log-PDF of the truncated gamma at x.
    pub fn logpdf(&self, x: F) -> F {
        from_f64(self.kernel.ln_pdf(x.to_f64().unwrap_or(f64::NAN)))
    }

    /// CDF of the truncated gamma at x.
    pub fn cdf(&self, x: F) -> F {
        from_f64(self.kernel.cdf(x.to_f64().unwrap_or(f64::NAN)))
    }

    /// Inverse CDF.
    ///
    /// # Errors
    ///
    /// Returns error if p is outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if !(p >= F::zero() && p <= F::one()) {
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
        let x: F = from_f64(self.kernel.quantile(p.to_f64().unwrap_or(f64::NAN)));
        Ok(x.max(self.lower).min(self.upper))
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

    /// Mean of the truncated gamma.
    pub fn mean(&self) -> F {
        from_f64(self.kernel.moments().0)
    }

    /// Variance of the truncated gamma.
    pub fn var(&self) -> F {
        from_f64(self.kernel.moments().1)
    }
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
    kernel: TruncatedKernel,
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
        let ([alpha_f, beta_f, lower_f], upper_f) =
            to_parameters([alpha, beta_param, lower], upper)?;
        if alpha_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "alpha must be positive".to_string(),
            ));
        }
        if beta_f <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "beta must be positive".to_string(),
            ));
        }
        if !(0.0..1.0).contains(&lower_f) {
            return Err(StatsError::InvalidArgument(
                "lower must be in [0, 1)".to_string(),
            ));
        }
        if upper_f <= lower_f || upper_f > 1.0 {
            return Err(StatsError::InvalidArgument(
                "upper must be in (lower, 1]".to_string(),
            ));
        }

        let family = Family::Beta {
            a: alpha_f,
            b: beta_f,
        };
        let kernel = TruncatedKernel::new(family, lower_f, upper_f).ok_or_else(|| {
            StatsError::InvalidArgument(
                "the density cannot be normalized on the truncation interval".to_string(),
            )
        })?;

        Ok(Self {
            alpha,
            beta_param,
            lower,
            upper,
            kernel,
        })
    }

    /// PDF of the truncated beta at x.
    pub fn pdf(&self, x: F) -> F {
        self.logpdf(x).exp()
    }

    /// Log-PDF of the truncated beta at x.
    pub fn logpdf(&self, x: F) -> F {
        from_f64(self.kernel.ln_pdf(x.to_f64().unwrap_or(f64::NAN)))
    }

    /// CDF of the truncated beta at x.
    pub fn cdf(&self, x: F) -> F {
        from_f64(self.kernel.cdf(x.to_f64().unwrap_or(f64::NAN)))
    }

    /// Inverse CDF.
    ///
    /// # Errors
    ///
    /// Returns error if p is outside [0, 1].
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if !(p >= F::zero() && p <= F::one()) {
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
        let x: F = from_f64(self.kernel.quantile(p.to_f64().unwrap_or(f64::NAN)));
        Ok(x.max(self.lower).min(self.upper))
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

    /// Mean of the truncated beta.
    pub fn mean(&self) -> F {
        from_f64(self.kernel.moments().0)
    }

    /// Variance of the truncated beta.
    pub fn var(&self) -> F {
        from_f64(self.kernel.moments().1)
    }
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

    fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "{what}: got {got:e}, want {want:e}"
        );
    }

    /// Far tail, infinite upper bound, and very narrow intervals. References: mpmath.
    #[test]
    fn test_truncated_exponential_references() {
        // rate, lower, upper, x, p, [pdf(x), cdf(x), ppf(p), mean, var]
        let cases: [(f64, f64, f64, f64, f64, [f64; 5]); 5] = [
            (
                1.0,
                40.0,
                43.0,
                41.0,
                0.25,
                [
                    0.38715474071643406,
                    0.66524095577482189,
                    40.271222586587537,
                    40.842812910526232,
                    0.50373095048146213,
                ],
            ),
            (
                2.0,
                1000.0,
                f64::INFINITY,
                1000.3,
                0.9,
                [
                    1.0976232721881527,
                    0.45118836390592365,
                    1001.151292546497,
                    1000.5,
                    0.25,
                ],
            ),
            (
                1.0,
                3.0,
                3.0 + 1e-9,
                3.0 + 4e-10,
                0.75,
                [
                    999999917.35963585,
                    0.40000000012000001,
                    3.0000000007500001,
                    3.0000000005,
                    8.3333347123395737e-20,
                ],
            ),
            (
                0.5,
                0.0,
                3.0,
                1.0,
                0.3,
                [
                    0.39036826286660711,
                    0.50648039105565403,
                    0.53069589754387995,
                    1.1383492496333953,
                    0.67260573329285281,
                ],
            ),
            (
                3.0,
                0.0,
                1e4,
                0.5,
                0.6,
                [
                    0.66939048044528949,
                    0.77686983985157017,
                    0.30543024395805167,
                    0.33333333333333333,
                    0.11111111111111111,
                ],
            ),
        ];
        for (rate, lower, upper, x, p, [pdf, cdf, ppf, mean, var]) in cases {
            let te = TruncatedExponential::new(rate, lower, upper).expect("valid parameters");
            assert_close(te.pdf(x), pdf, 1e-13, "pdf");
            assert_close(te.logpdf(x), pdf.ln(), 1e-13, "logpdf");
            assert_close(te.cdf(x), cdf, 1e-13, "cdf");
            assert_close(te.ppf(p).expect("valid p"), ppf, 1e-15, "ppf");
            assert_close(te.mean(), mean, 1e-15, "mean");
            assert_close(te.var(), var, 1e-14, "var");
        }
        let te = TruncatedExponential::new(2.0, 1000.0, f64::INFINITY).expect("valid parameters");
        assert_eq!(te.ppf(1.0).expect("valid p"), f64::INFINITY);
        assert!(te
            .rvs(100, Some(1))
            .expect("sampling")
            .iter()
            .all(|&x| x >= 1000.0 && x < 1030.0));
    }

    #[test]
    fn test_truncated_invalid_bounds() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        assert!(TruncatedExponential::new(1.0, nan, 3.0).is_err());
        assert!(TruncatedExponential::new(1.0, 1.0, nan).is_err());
        assert!(TruncatedExponential::new(inf, 1.0, 2.0).is_err());
        assert!(TruncatedExponential::new(1.0, inf, inf).is_err());
        assert!(TruncatedGamma::new(1.0, nan, 1.0, 2.0).is_err());
        assert!(TruncatedBeta::new(1.0, 1.0, 0.5, nan).is_err());
        let te = TruncatedExponential::new(1.0, 1.0, 2.0).expect("valid parameters");
        assert!(te.ppf(nan).is_err());
    }

    /// References: mpmath quadrature. Ordinary interval, far tails, a narrow interval.
    #[test]
    fn test_truncated_gamma_references() {
        // shape, rate, lower, upper, x, p, [pdf(x), cdf(x), ppf(p), mean, var]
        let cases: [(f64, f64, f64, f64, f64, f64, [f64; 5]); 5] = [
            (
                2.0,
                1.0,
                60.0,
                65.0,
                61.0,
                0.5,
                [
                    0.37058106523775077,
                    0.63068761093889606,
                    60.697248865001684,
                    60.979683685025751,
                    0.84768529002200795,
                ],
            ),
            (
                2.5,
                1.0,
                800.0,
                f64::INFINITY,
                801.0,
                0.5,
                [
                    0.36787922624437542,
                    0.63143143158214649,
                    800.6944470788341,
                    801.00187382594005,
                    1.003746475647464,
                ],
            ),
            (
                3.0,
                2.0,
                1.0,
                1.0 + 1e-9,
                1.0 + 4e-10,
                0.25,
                [
                    999999917.25963585,
                    0.4,
                    1.00000000025,
                    1.0000000005,
                    8.3333347123395737e-20,
                ],
            ),
            (
                50.0,
                1.0,
                1e-3,
                2e-3,
                1.9e-3,
                0.5,
                [
                    2024.9908528811488,
                    0.076952519265989652,
                    0.0019724643440244913,
                    0.0019607828349506748,
                    1.4788284325726573e-9,
                ],
            ),
            (
                2.0,
                1.0,
                0.5,
                5.0,
                2.0,
                0.5,
                [
                    0.31134165360640311,
                    0.57948988417199275,
                    1.7591150549657844,
                    1.980657208340277,
                    1.1373779163357185,
                ],
            ),
        ];
        for (shape, rate, lower, upper, x, p, [pdf, cdf, ppf, mean, var]) in cases {
            let tg = TruncatedGamma::new(shape, rate, lower, upper).expect("valid parameters");
            assert_close(tg.pdf(x), pdf, 1e-12, "pdf");
            assert_close(tg.cdf(x), cdf, 1e-12, "cdf");
            assert_close(tg.ppf(p).expect("valid p"), ppf, 1e-13, "ppf");
            assert_close(tg.mean(), mean, 1e-13, "mean");
            assert_close(tg.var(), var, 1e-12, "var");
        }
    }

    /// Without truncation, all moments are known, also for a density that is infinite at 0
    #[test]
    fn test_truncated_gamma_full_support() {
        for shape in [1e-3, 0.3, 1.0, 7.5, 1e6] {
            let tg = TruncatedGamma::new(shape, 2.0, 0.0, f64::INFINITY).expect("valid");
            assert_close(tg.mean(), shape / 2.0, 1e-13, "mean");
            assert_close(tg.var(), shape / 4.0, 1e-12, "var");
        }
        let tg = TruncatedGamma::new(1.0, 2.0, 0.0, f64::INFINITY).expect("valid");
        assert_close(tg.pdf(0.0), 2.0, 1e-14, "pdf(0)");
        assert!(tg.cdf(f64::NAN).is_nan() && tg.pdf(f64::NAN).is_nan());
    }

    /// References: mpmath quadrature
    #[test]
    fn test_truncated_beta_references() {
        // a, b, lower, upper, x, p, [pdf(x), cdf(x), ppf(p), mean, var]
        let cases: [(f64, f64, f64, f64, f64, f64, [f64; 5]); 3] = [
            (
                2.0,
                5.0,
                0.1,
                0.9,
                0.3,
                0.5,
                [
                    2.4398202511064945,
                    0.52565260590732541,
                    0.28961170672505578,
                    0.31424829348232835,
                    0.021560409233090481,
                ],
            ),
            (
                200.0,
                3.0,
                0.01,
                0.02,
                0.019,
                0.5,
                [
                    0.36965375767267658,
                    3.5123875268008205e-5,
                    0.019930791253142051,
                    0.0199004775069316,
                    9.8066205888450435e-9,
                ],
            ),
            (
                3.0,
                2.0,
                0.5,
                0.5 + 1e-10,
                0.5 + 4e-11,
                0.25,
                [
                    9999999172.3963585,
                    0.399999999976,
                    0.500000000025,
                    0.50000000005,
                    8.3333347123395737e-22,
                ],
            ),
        ];
        for (a, b, lower, upper, x, p, [pdf, cdf, ppf, mean, var]) in cases {
            let tb = TruncatedBeta::new(a, b, lower, upper).expect("valid parameters");
            assert_close(tb.pdf(x), pdf, 1e-12, "pdf");
            assert_close(tb.cdf(x), cdf, 1e-12, "cdf");
            assert_close(tb.ppf(p).expect("valid p"), ppf, 1e-13, "ppf");
            assert_close(tb.mean(), mean, 1e-13, "mean");
            assert_close(tb.var(), var, 1e-12, "var");
        }
        for (a, b) in [(0.5, 0.25), (1.0, 1.0), (300.0, 0.01)] {
            let tb = TruncatedBeta::new(a, b, 0.0, 1.0).expect("valid parameters");
            let (mean, n): (f64, f64) = (a / (a + b), a + b);
            assert_close(tb.mean(), mean, 1e-13, "mean");
            assert_close(tb.var(), a * b / (n * n * (n + 1.0)), 1e-12, "var");
        }
    }
}
