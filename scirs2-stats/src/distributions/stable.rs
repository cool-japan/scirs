//! Lévy alpha-stable distribution
//!
//! The alpha-stable (or stable) distribution family is a rich class of heavy-tailed
//! distributions that generalise the Normal and Cauchy distributions. A random
//! variable X ~ S(α, β, γ, δ) is characterised by four parameters:
//!
//! - **α ∈ (0, 2]** (stability index): controls tail heaviness. α=2 → Normal; α=1 → Cauchy.
//! - **β ∈ [-1, 1]** (skewness): 0 gives a symmetric distribution.
//! - **γ > 0** (scale): analogous to standard deviation for the Normal.
//! - **δ ∈ ℝ** (location / shift).
//!
//! # Characteristic function (S₁ parameterisation)
//!
//! This is the parameterisation of Samorodnitsky & Taqqu, `S(α, β, γ, δ; 1)` of Nolan, and the
//! default of SciPy's `levy_stable`. For α > 1 the location δ is the mean. For β ≠ 0 the bulk of
//! the distribution is near `δ + β γ tan(πα/2)`, which goes to infinity for α → 1.
//!
//! For α ≠ 1:
//! ```text
//! log φ(t) = -γ^α |t|^α (1 - iβ·sign(t)·tan(πα/2)) + iδt
//! ```
//! For α = 1:
//! ```text
//! log φ(t) = -γ|t|(1 + iβ·sign(t)·(2/π)·log|t|) + iδt
//! ```
//!
//! # Sampling (Chambers-Mallows-Stuck method)
//!
//! Exact simulation via the CMS algorithm avoids costly numerical inversion.
//!
//! # PDF / CDF
//!
//! No closed-form expressions exist for general (α, β). This implementation uses the integral
//! representations of Zolotarev and Nolan (1997), in a form that keeps both tails accurate and
//! covers α close to 1. The quantile function inverts the smaller of the two tails.
//!
//! # Special cases (closed-form)
//!
//! | α | β | Distribution |
//! |---|---|---|
//! | 2 | 0 | Normal(δ, √2 γ) |
//! | 1 | 0 | Cauchy(δ, γ) |
//! | 0.5 | 1 | Lévy(δ, γ) |

use super::stable_kernel::{standard_quantile, standard_sample, standard_stable};
use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::prelude::*;

/// Lévy alpha-stable distribution S(α, β, γ, δ)
///
/// # Examples
///
/// ```
/// use scirs2_stats::distributions::stable::StableDistribution;
///
/// // Standard Cauchy distribution: S(1, 0, 1, 0)
/// let cauchy = StableDistribution::new(1.0f64, 0.0, 1.0, 0.0).expect("valid params");
/// // PDF at 0 for Cauchy(0,1): 1/π ≈ 0.3183
/// let pdf_0 = cauchy.pdf(0.0);
/// assert!((pdf_0 - std::f64::consts::FRAC_1_PI).abs() < 1e-5, "pdf={}", pdf_0);
/// ```
pub struct StableDistribution<F: Float> {
    /// Stability index α ∈ (0, 2]
    pub alpha: F,
    /// Skewness β ∈ [-1, 1]
    pub beta: F,
    /// Scale γ > 0
    pub gamma: F,
    /// Location δ ∈ ℝ
    pub delta: F,
}

impl<F: Float + NumCast + std::fmt::Display> StableDistribution<F> {
    /// Create a new alpha-stable distribution.
    ///
    /// # Arguments
    ///
    /// * `alpha` - Stability index in (0, 2]
    /// * `beta` - Skewness in [-1, 1]
    /// * `gamma` - Scale (> 0)
    /// * `delta` - Location (shift)
    pub fn new(alpha: F, beta: F, gamma: F, delta: F) -> StatsResult<Self> {
        let alpha_f64: f64 = NumCast::from(alpha).unwrap_or(f64::NAN);
        let beta_f64: f64 = NumCast::from(beta).unwrap_or(f64::NAN);
        let gamma_f64: f64 = NumCast::from(gamma).unwrap_or(f64::NAN);

        // Written so that NaN is rejected, too
        if !(alpha_f64 > 0.0 && alpha_f64 <= 2.0) {
            return Err(StatsError::DomainError(
                "Stability index alpha must be in (0, 2]".to_string(),
            ));
        }
        if !(-1.0..=1.0).contains(&beta_f64) {
            return Err(StatsError::DomainError(
                "Skewness beta must be in [-1, 1]".to_string(),
            ));
        }
        if !(gamma_f64 > 0.0 && gamma_f64.is_finite()) {
            return Err(StatsError::DomainError(
                "Scale gamma must be positive and finite".to_string(),
            ));
        }
        if !delta.is_finite() {
            return Err(StatsError::DomainError(
                "Location delta must be finite".to_string(),
            ));
        }

        Ok(Self {
            alpha,
            beta,
            gamma,
            delta,
        })
    }

    /// Standard stable distribution S(α, β, 1, 0).
    pub fn standard(alpha: F, beta: F) -> StatsResult<Self> {
        Self::new(alpha, beta, F::one(), F::zero())
    }

    /// The parameters as `f64`: α, β, γ and the location of the standard variable
    ///
    /// For α = 1 and β ≠ 0, a scaled stable variable is shifted as well.
    fn parameters(&self) -> (f64, f64, f64, f64) {
        let to_f64 = |value: F| value.to_f64().unwrap_or(f64::NAN);
        let (alpha, beta) = (to_f64(self.alpha), to_f64(self.beta));
        let (gamma, delta) = (to_f64(self.gamma), to_f64(self.delta));
        let location = if alpha == 1.0 && beta != 0.0 {
            delta + std::f64::consts::FRAC_2_PI * beta * gamma * gamma.ln()
        } else {
            delta
        };
        (alpha, beta, gamma, location)
    }

    fn standard_point(&self, x: F) -> super::stable_kernel::StablePoint {
        let (alpha, beta, gamma, location) = self.parameters();
        let z = (x.to_f64().unwrap_or(f64::NAN) - location) / gamma;
        standard_stable(alpha, beta, z)
    }

    /// Generate one sample from S(α, β, γ, δ) with the Chambers-Mallows-Stuck method.
    fn sample_one<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let (alpha, beta, gamma, location) = self.parameters();
        // Both uniforms are in (0, 1]
        let angle = 1.0 - rng.random::<f64>();
        let exponential = -(1.0 - rng.random::<f64>()).ln();
        // Away from 0 and 1, where the variable is infinite
        let angle = angle.min(1.0 - 0.5 * f64::EPSILON);
        let exponential = exponential.max(f64::MIN_POSITIVE);
        gamma * standard_sample(alpha, beta, angle, exponential) + location
    }

    /// Probability density function.
    pub fn pdf(&self, x: F) -> F {
        let gamma = self.gamma.to_f64().unwrap_or(f64::NAN);
        F::from(self.standard_point(x).density / gamma).unwrap_or_else(F::nan)
    }

    /// Cumulative distribution function.
    pub fn cdf(&self, x: F) -> F {
        F::from(self.standard_point(x).below).unwrap_or_else(F::nan)
    }

    /// Survival function `P(X > x)`, accurate also where the CDF rounds to 1.
    pub fn sf(&self, x: F) -> F {
        F::from(self.standard_point(x).above).unwrap_or_else(F::nan)
    }

    /// Quantile function, the inverse of [`Self::cdf`].
    ///
    /// The quantiles of 0 and 1 are the ends of the support. They are infinite, except for the
    /// one-sided laws with α < 1 and β = ±1, whose support ends at δ.
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::stable::StableDistribution;
    ///
    /// let stable = StableDistribution::new(1.5f64, 0.5, 2.0, 1.0).expect("valid params");
    /// let x = stable.ppf(0.9).expect("valid probability");
    /// assert!((stable.cdf(x) - 0.9).abs() < 1e-12);
    /// ```
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if !(p >= F::zero() && p <= F::one()) {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }
        let (alpha, beta, gamma, location) = self.parameters();
        let p = p.to_f64().unwrap_or(f64::NAN);
        let z = if p == 0.0 {
            if alpha < 1.0 && beta == 1.0 {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        } else if p == 1.0 {
            if alpha < 1.0 && beta == -1.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            standard_quantile(alpha, beta, p, 1.0 - p)
        };
        F::from(location + gamma * z).ok_or_else(|| {
            StatsError::ComputationError("The quantile is not representable".to_string())
        })
    }

    /// Generate random samples.
    pub fn rvs<R: Rng + ?Sized>(&self, n: usize, rng: &mut R) -> StatsResult<Vec<F>> {
        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            let s = self.sample_one(rng);
            let f_s = F::from(s).ok_or_else(|| {
                StatsError::ComputationError("Failed to convert sample to F".to_string())
            })?;
            samples.push(f_s);
        }
        Ok(samples)
    }

    /// Mean of the distribution.
    ///
    /// Exists only when α > 1. For α ≤ 1 the mean is infinite.
    pub fn mean(&self) -> Option<F> {
        let alpha_f64: f64 = NumCast::from(self.alpha).unwrap_or(0.0);
        if alpha_f64 > 1.0 {
            Some(self.delta)
        } else {
            None
        }
    }

    /// Variance of the distribution.
    ///
    /// Exists and is finite only when α = 2. For α < 2 the variance is infinite.
    pub fn variance(&self) -> Option<F> {
        let alpha_f64: f64 = NumCast::from(self.alpha).unwrap_or(0.0);
        if alpha_f64 == 2.0 {
            let two = F::from(2.0).unwrap_or(F::one() + F::one());
            Some(two * self.gamma * self.gamma)
        } else {
            None
        }
    }
}

impl<F: Float + NumCast + std::fmt::Display> SampleableDistribution<F> for StableDistribution<F> {
    fn rvs(&self, size: usize) -> StatsResult<Vec<F>> {
        use scirs2_core::random::rngs::SmallRng;
        use scirs2_core::random::SeedableRng;
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15);
        let mut rng = SmallRng::seed_from_u64(seed);
        self.rvs(size, &mut rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::random::{
        rngs::{SmallRng, StdRng},
        SeedableRng,
    };
    use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};

    #[test]
    fn test_normal_special_case() {
        // S(2, 0, 1, 0) should be N(0, √2)
        let stable = StableDistribution::new(2.0f64, 0.0, 1.0, 0.0).expect("valid params");
        // PDF at 0: 1/(√2·√(2π)) = 1/(2√π) ≈ 0.2821
        let pdf_0 = stable.pdf(0.0);
        let expected = 1.0 / (2.0 * std::f64::consts::PI.sqrt());
        assert!((pdf_0 - expected).abs() < 1e-6, "pdf_0={}", pdf_0);
    }

    #[test]
    fn test_cauchy_special_case() {
        // S(1, 0, 1, 0) = Cauchy(0, 1)
        let stable = StableDistribution::new(1.0f64, 0.0, 1.0, 0.0).expect("valid params");
        let pdf_0 = stable.pdf(0.0);
        let expected = std::f64::consts::FRAC_1_PI;
        assert!((pdf_0 - expected).abs() < 1e-6, "pdf_0={}", pdf_0);
    }

    #[test]
    fn test_sampling() {
        let mut rng = SmallRng::seed_from_u64(42);
        let stable = StableDistribution::new(1.5f64, 0.0, 1.0, 0.0).expect("valid params");
        let samples = stable.rvs(500, &mut rng).expect("sampling should succeed");
        assert_eq!(samples.len(), 500);
        // Median of S(1.5,0,1,0) should be close to 0
        let mut s: Vec<f64> = samples;
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = s[250];
        assert!(
            median.abs() < 2.0,
            "median {} far from 0 for symmetric stable",
            median
        );
    }

    #[test]
    fn test_mean_variance() {
        let stable_normal = StableDistribution::new(2.0f64, 0.0, 1.0, 0.0).expect("valid");
        assert!(stable_normal.mean().is_some());
        assert!(stable_normal.variance().is_some());

        let stable_cauchy = StableDistribution::new(1.0f64, 0.0, 1.0, 0.0).expect("valid");
        assert!(stable_cauchy.mean().is_none()); // undefined for α≤1
        assert!(stable_cauchy.variance().is_none());

        let stable_15 = StableDistribution::new(1.5f64, 0.0, 1.0, 5.0).expect("valid");
        assert_eq!(stable_15.mean().expect("mean should exist"), 5.0_f64);
        assert!(stable_15.variance().is_none());
    }

    #[test]
    fn test_invalid_params() {
        assert!(StableDistribution::new(0.0f64, 0.0, 1.0, 0.0).is_err()); // α=0
        assert!(StableDistribution::new(2.5f64, 0.0, 1.0, 0.0).is_err()); // α>2
        assert!(StableDistribution::new(1.5f64, 1.5, 1.0, 0.0).is_err()); // |β|>1
        assert!(StableDistribution::new(1.5f64, 0.0, -1.0, 0.0).is_err()); // γ≤0
    }

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!(
            (got - want).abs() <= tolerance * want.abs(),
            "{what}: {got:e} instead of {want:e}"
        );
    }

    /// References: inversion integrals of the characteristic function in the documentation on a
    /// rotated contour (mpmath, 45 digits); columns alpha, beta, x, pdf, cdf, 1 - cdf
    #[test]
    fn references() {
        for (alpha, beta, x, pdf, cdf, sf) in [
            (
                1.5,
                0.0,
                -2.0,
                0.08453962312613752,
                0.10503982965482917,
                0.89496017034517083,
            ),
            (
                1.5,
                0.0,
                20.0,
                0.00017336690689247097,
                0.99772944696004865,
                0.0022705530399513484,
            ),
            (
                1.5,
                0.5,
                0.0,
                0.25411268660222945,
                0.59838907843362218,
                0.40161092156637782,
            ),
            (
                1.5,
                0.5,
                -2.0,
                0.13330660809619309,
                0.11629980196823656,
                0.88370019803176344,
            ),
            (
                1.5,
                0.5,
                3.0,
                0.029413663451496111,
                0.93901647768248263,
                0.060983522317517371,
            ),
            (
                1.5,
                -1.0,
                2.0,
                0.21448383283298982,
                0.83740104474802148,
                0.16259895525197852,
            ),
            (
                1.5,
                1.0,
                -4.0,
                0.0046698198495145724,
                0.0012038892273291323,
                0.99879611077267087,
            ),
            (
                1.0,
                0.5,
                -2.0,
                0.040886666216885513,
                0.075011203747582558,
                0.92498879625241744,
            ),
            (
                1.0,
                0.5,
                3.0,
                0.045800034810538935,
                0.84020019597055338,
                0.15979980402944662,
            ),
            (
                1.0,
                0.5,
                20.0,
                0.0012681709075651157,
                0.97516859696081782,
                0.024831403039182179,
            ),
            (
                0.8,
                0.3,
                -2.0,
                0.022447432006229323,
                0.090609311552943077,
                0.90939068844705692,
            ),
            (
                0.5,
                -0.5,
                20.0,
                0.00085738997897089473,
                0.96080769445190255,
                0.039192305548097451,
            ),
            (
                1.9,
                -0.9,
                5.0,
                0.00051150255117679661,
                0.99957326301869783,
                0.0004267369813021738,
            ),
            (
                0.99,
                0.5,
                30.0,
                0.049686429699756177,
                0.083123155150814306,
                0.91687684484918569,
            ),
            (
                1.5,
                0.5,
                1000.0,
                1.4193336563738686e-8,
                0.99999053801432554,
                9.4619856744646721e-6,
            ),
            (
                1.0,
                1.0,
                5.0,
                0.026558893129344276,
                0.85880422708086209,
                0.14119577291913791,
            ),
            (
                0.8,
                0.3,
                3.0,
                0.062753934682522737,
                0.78202759798478326,
                0.21797240201521674,
            ),
            (
                0.3,
                1.0,
                0.05,
                1.3466068191151888,
                0.074046628722069785,
                0.92595337127793021,
            ),
            (
                1.01,
                0.5,
                -32.0,
                0.30431462287662656,
                0.38655260436477459,
                0.61344739563522541,
            ),
            (
                1.001,
                0.0,
                1.0,
                0.15927987176910896,
                0.75002199410150527,
                0.24997800589849473,
            ),
            (
                1.0,
                0.5,
                100000.0,
                4.7749702086826879e-11,
                0.99999522518315222,
                4.7748168477774727e-6,
            ),
            (
                1.0,
                -0.01,
                0.3,
                0.29286473342270908,
                0.59408596005826128,
                0.40591403994173872,
            ),
            (
                0.5,
                1.0,
                0.7,
                0.33346684575982147,
                0.2319977236287341,
                0.7680022763712659,
            ),
            (
                1.9,
                0.5,
                1.0,
                0.20772188304137952,
                0.76661501571318812,
                0.23338498428681188,
            ),
            (
                1.01,
                0.5,
                -30.0,
                0.091116757771723996,
                0.76586541972030502,
                0.23413458027969498,
            ),
            (
                1.001,
                1.0,
                -634.0,
                0.070095778236956445,
                0.75513669857727791,
                0.24486330142272209,
            ),
            (
                1.2,
                -0.3,
                -500.0,
                5.0001529900932354e-7,
                0.00020843240866952729,
                0.99979156759133047,
            ),
            (
                0.99,
                1.0,
                62.0,
                0.045545766123780931,
                0.00780257502696656,
                0.99219742497303344,
            ),
            (
                0.3,
                0.5,
                0.1,
                0.70244897894611474,
                0.36562653846224906,
                0.63437346153775094,
            ),
            (
                0.5,
                0.25,
                1e6,
                2.4918972141252616e-10,
                0.99950147135464765,
                0.00049852864535235293,
            ),
        ] {
            let d = StableDistribution::standard(alpha, beta).expect("valid");
            let what = format!("alpha={alpha} beta={beta} x={x}");
            // The location moves with tan(pi alpha / 2), which magnifies rounding near alpha = 1
            let tolerance = 1e-13 * (1.0 + x.abs() * pdf / cdf.min(sf));
            close(d.pdf(x), pdf, tolerance, &what);
            close(d.cdf(x), cdf, tolerance, &what);
            close(d.sf(x), sf, tolerance, &what);
            if x != 0.0 {
                close(d.ppf(cdf).expect("valid"), x, 1e-9, &what);
            }
            // Reflection, location and scale
            let (gamma, delta) = (2.5, -1.5);
            let moved = StableDistribution::new(alpha, -beta, gamma, delta).expect("valid");
            let extra = if alpha == 1.0 {
                FRAC_2_PI * -beta * gamma * gamma.ln()
            } else {
                0.0
            };
            let y = delta + extra - gamma * x;
            close(moved.cdf(y), sf, 1e-11, &what);
            close(moved.pdf(y), pdf / gamma, 1e-11, &what);
        }
    }

    #[test]
    fn closed_forms() {
        let levy = StableDistribution::standard(0.5, 1.0).expect("valid");
        let cauchy = StableDistribution::standard(1.0, 0.0).expect("valid");
        let normal = StableDistribution::standard(2.0, 0.7).expect("valid");
        for x in [0.01_f64, 0.3, 1.0, 7.0, 1e4] {
            let density = (-0.5 / x).exp() / (2.0 * PI * x.powi(3)).sqrt();
            close(levy.pdf(x), density, 1e-12, "Levy");
            close(cauchy.pdf(x), 1.0 / (PI * (1.0 + x * x)), 1e-14, "Cauchy");
            close(cauchy.sf(x), (1.0 / x).atan() / PI, 1e-14, "Cauchy");
        }
        assert_eq!(levy.cdf(0.0), 0.0);
        assert_eq!(levy.pdf(-1.0), 0.0);
        assert_eq!(levy.ppf(0.0).expect("valid"), 0.0);
        close(
            normal.pdf(1.0),
            (-0.25_f64).exp() / (4.0 * PI).sqrt(),
            1e-14,
            "normal",
        );
        // erfc(5) / 2 (mpmath)
        close(normal.sf(10.0), 7.6872989721401743e-13, 1e-12, "normal");
    }

    /// In this parameterization the location runs away with beta tan(pi alpha / 2)
    #[test]
    fn continuous_at_alpha_one() {
        for beta in [-1.0, -0.4, 0.0, 0.7] {
            let one = StableDistribution::standard(1.0, beta).expect("valid");
            for epsilon in [-1e-7, 1e-7] {
                let alpha: f64 = 1.0 + epsilon;
                let near = StableDistribution::standard(alpha, beta).expect("valid");
                let location = -beta / (FRAC_PI_2 * (alpha - 1.0)).tan();
                for x in [-3.0, 0.2, 10.0] {
                    assert!((near.cdf(location + x) - one.cdf(x)).abs() < 1e-6);
                    assert!((near.pdf(location + x) - one.pdf(x)).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn quantiles_invert_the_masses() {
        for alpha in [0.1, 0.5, 0.95, 1.0, 1.01, 1.5, 1.999] {
            for beta in [-1.0, -0.3, 0.0, 1e-6, 1.0] {
                let d = StableDistribution::standard(alpha, beta).expect("valid");
                let mut last = f64::NEG_INFINITY;
                for p in [1e-300, 1e-20, 1e-3, 0.2, 0.5, 0.9, 1.0 - 1e-9] {
                    let x = d.ppf(p).expect("valid");
                    assert!(x >= last, "alpha={alpha} beta={beta} p={p}");
                    last = x;
                    if !x.is_finite() || x == 0.0 {
                        continue;
                    }
                    let what = format!("alpha={alpha} beta={beta} p={p}");
                    if p < 0.5 {
                        close(d.cdf(x), p, 1e-9, &what);
                    } else {
                        close(d.sf(x), 1.0 - p, 1e-9, &what);
                    }
                }
            }
        }
    }

    /// Kolmogorov-Smirnov distance, which exceeds 1.95 / sqrt(n) with probability 0.001
    #[test]
    fn samples_follow_the_cdf() {
        let n = 4000;
        for (alpha, beta, gamma, delta) in [
            (0.4, 0.8, 1.0, 0.0),
            (0.7, -1.0, 2.0, 1.0),
            (0.999, 0.5, 1.0, 0.0),
            (1.0, 0.6, 3.0, -2.0),
            (1.0, -1.0, 0.2, 1.0),
            (1.001, 0.5, 2.0, 0.0),
            (1.5, 0.9, 2.0, 5.0),
            (2.0, 0.0, 1.5, -1.0),
        ] {
            let d = StableDistribution::new(alpha, beta, gamma, delta).expect("valid");
            let mut rng = StdRng::seed_from_u64(20240607);
            let mut samples = d.rvs(n, &mut rng).expect("samples");
            samples.sort_by(f64::total_cmp);
            let size = n as f64;
            let distance = samples
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let p: f64 = d.cdf(x);
                    (p - i as f64 / size).max((i + 1) as f64 / size - p)
                })
                .fold(0.0, f64::max);
            assert!(
                distance < 1.95 / size.sqrt(),
                "alpha={alpha} beta={beta}: {distance}"
            );
        }
    }

    #[test]
    fn invalid_arguments() {
        for (alpha, beta, gamma, delta) in [
            (0.0, 0.0, 1.0, 0.0),
            (2.1, 0.0, 1.0, 0.0),
            (1.5, 1.1, 1.0, 0.0),
            (1.5, 0.0, 0.0, 0.0),
            (f64::NAN, 0.0, 1.0, 0.0),
            (1.5, f64::NAN, 1.0, 0.0),
            (1.5, 0.0, f64::INFINITY, 0.0),
            (1.5, 0.0, 1.0, f64::NAN),
        ] {
            assert!(StableDistribution::new(alpha, beta, gamma, delta).is_err());
        }
        let d = StableDistribution::standard(1.5, 0.3).expect("valid");
        assert!(d.ppf(-0.1).is_err() && d.ppf(f64::NAN).is_err());
        assert_eq!((d.cdf(f64::NEG_INFINITY), d.cdf(f64::INFINITY)), (0.0, 1.0));
        assert_eq!(d.pdf(f64::INFINITY), 0.0);
        assert!(d.pdf(f64::NAN).is_nan());
    }
}
