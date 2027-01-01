//! Tweedie distribution family
//!
//! The Tweedie distribution is a special case of the exponential dispersion
//! family with power variance function V(μ) = μ^p. It encompasses several
//! well-known distributions as special cases:
//!
//! | p | Distribution |
//! |---|---|
//! | 0 | Normal |
//! | 1 | Poisson |
//! | (1, 2) | **Compound Poisson-Gamma** (mixed discrete-continuous, with mass at 0) |
//! | 2 | Gamma |
//! | 3 | Inverse Gaussian |
//!
//! The compound Poisson-Gamma (1 < p < 2) case is the most commonly used
//! in actuarial science and insurance modelling.
//!
//! # Parameterisation
//!
//! The Tweedie distribution is parameterised by:
//! - **μ > 0**: mean parameter
//! - **φ > 0**: dispersion parameter
//! - **p ∈ [0, ∞) \ (0, 1)**: power parameter (Tweedie power)
//!
//! The probability density function for p ∈ (1, 2) does not have a simple
//! closed form; it is expressed as an infinite sum via the Tweedie series.
//!
//! # References
//!
//! - Tweedie, M. C. K. (1984). An index which distinguishes between some important
//!   exponential families. In Statistics: Applications and New Directions,
//!   Edited by J. K. Ghosh and J. Roy, pp. 579-604.
//! - Dunn, P. K. & Smyth, G. K. (2005). Series evaluation of Tweedie exponential
//!   dispersion model densities. Statistics and Computing 15: 267-280.

use super::special::{ln_gamma, ln_poisson_kernel};
use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::prelude::*;
use scirs2_core::random::rand_distributions::Distribution as _;
use scirs2_core::random::{Poisson as RandPoisson, Uniform as RandUniform};
use std::f64::consts::PI;

// ──────────────────────────────────────────────────────────────────────────────
// Tweedie distribution
// ──────────────────────────────────────────────────────────────────────────────

/// Tweedie exponential dispersion distribution.
///
/// # Examples
///
/// ```
/// use scirs2_stats::distributions::tweedie::Tweedie;
///
/// // Compound Poisson-Gamma (p=1.5, insurance-style)
/// let tw = Tweedie::new(2.0f64, 1.0, 1.5).expect("valid params");
/// // There is a point mass at 0
/// assert!(tw.prob_zero() > 0.0);
/// ```
pub struct Tweedie<F: Float> {
    /// Mean μ > 0
    pub mu: F,
    /// Dispersion φ > 0
    pub phi: F,
    /// Power parameter p (∉ (0,1))
    pub p: F,
    uniform_distr: RandUniform<f64>,
}

impl<F: Float + NumCast + std::fmt::Display> Tweedie<F> {
    /// Create a new Tweedie distribution.
    ///
    /// # Arguments
    ///
    /// * `mu` - Mean (> 0)
    /// * `phi` - Dispersion (> 0)
    /// * `p` - Power parameter: 0, 1, [1, ∞). Value p ∈ (0, 1) is invalid.
    pub fn new(mu: F, phi: F, p: F) -> StatsResult<Self> {
        let mu_f64: f64 = NumCast::from(mu).unwrap_or(0.0);
        let phi_f64: f64 = NumCast::from(phi).unwrap_or(0.0);
        let p_f64: f64 = NumCast::from(p).unwrap_or(0.0);

        if mu_f64 <= 0.0 {
            return Err(StatsError::DomainError(
                "Mean mu must be positive".to_string(),
            ));
        }
        if phi_f64 <= 0.0 {
            return Err(StatsError::DomainError(
                "Dispersion phi must be positive".to_string(),
            ));
        }
        if p_f64 > 0.0 && p_f64 < 1.0 {
            return Err(StatsError::DomainError(
                "Tweedie power p cannot be in the open interval (0, 1)".to_string(),
            ));
        }

        let uniform_distr = RandUniform::new(0.0_f64, 1.0_f64).map_err(|_| {
            StatsError::ComputationError(
                "Failed to create uniform distribution for Tweedie sampling".to_string(),
            )
        })?;

        Ok(Self {
            mu,
            phi,
            p,
            uniform_distr,
        })
    }

    /// Variance of the distribution: Var(X) = φ · μ^p.
    pub fn variance(&self) -> F {
        self.phi * self.mu.powf(self.p)
    }

    /// Probability of observing exactly zero (only non-zero for 1 < p < 2).
    ///
    /// P(X=0) = exp(-λ) where λ = μ^{2-p} / (φ(2-p))
    pub fn prob_zero(&self) -> f64 {
        let mu_f64: f64 = NumCast::from(self.mu).unwrap_or(1.0);
        let phi_f64: f64 = NumCast::from(self.phi).unwrap_or(1.0);
        let p_f64: f64 = NumCast::from(self.p).unwrap_or(1.5);

        if p_f64 <= 1.0 || p_f64 >= 2.0 {
            return 0.0; // No point mass at 0 outside (1,2) range
        }

        (-CompoundParameters::new(mu_f64, phi_f64, p_f64).lambda).exp()
    }

    /// Logarithm of the probability density function.
    ///
    /// For p ∈ (1, 2) the density is a series over the number of gamma summands. It is summed
    /// outwards from its largest term, and `max_terms` limits the number of terms: about
    /// `10 sqrt(λ)` contribute, where λ is the Poisson rate (see [`Self::prob_zero`]); with a
    /// smaller limit the result is too small. [`Self::pdf`] has no limit.
    ///
    /// The value at x = 0 is then the logarithm of the point mass at zero. For p = 1 the
    /// distribution is discrete, `φ · Poisson(μ / φ)`, and this is the logarithm of its mass.
    pub fn log_pdf(&self, x: F, max_terms: usize) -> f64 {
        let x_f64: f64 = NumCast::from(x).unwrap_or(f64::NAN);
        if x_f64.is_nan() {
            return x_f64;
        }
        let mu_f64: f64 = NumCast::from(self.mu).unwrap_or(1.0);
        let phi_f64: f64 = NumCast::from(self.phi).unwrap_or(1.0);
        let p_f64: f64 = NumCast::from(self.p).unwrap_or(1.5);

        // Special cases
        if (p_f64 - 0.0).abs() < 1e-10 {
            return self.log_pdf_normal(x_f64, mu_f64, phi_f64);
        }
        if (p_f64 - 1.0).abs() < 1e-10 {
            return self.log_pdf_poisson(x_f64, mu_f64, phi_f64);
        }
        if (p_f64 - 2.0).abs() < 1e-10 {
            return self.log_pdf_gamma(x_f64, mu_f64, phi_f64);
        }
        if (p_f64 - 3.0).abs() < 1e-10 {
            return self.log_pdf_inverse_gaussian(x_f64, mu_f64, phi_f64);
        }

        // Compound Poisson-Gamma (1 < p < 2)
        if p_f64 > 1.0 && p_f64 < 2.0 {
            if x_f64 < 0.0 {
                return f64::NEG_INFINITY;
            }
            let compound = CompoundParameters::new(mu_f64, phi_f64, p_f64);
            if x_f64 == 0.0 {
                return -compound.lambda;
            }
            return compound.log_pdf(x_f64, max_terms);
        }

        // General case (p > 2): no closed form, use saddlepoint approximation
        self.log_pdf_saddlepoint(x_f64, mu_f64, phi_f64, p_f64)
    }

    /// Probability density function, see [`Self::log_pdf`].
    pub fn pdf(&self, x: F) -> f64 {
        self.log_pdf(x, usize::MAX).exp()
    }

    // ── Closed-form special cases ──────────────────────────────────────────────

    fn log_pdf_normal(&self, x: f64, mu: f64, phi: f64) -> f64 {
        let z = (x - mu) / phi.sqrt();
        -0.5 * (z * z + (2.0 * PI * phi).ln())
    }

    fn log_pdf_poisson(&self, x: f64, mu: f64, phi: f64) -> f64 {
        // X = φ N with N ~ Poisson(μ/φ), which has the variance φ μ of the family
        let count = x / phi;
        let k = count.round();
        if k < 0.0 || (count - k).abs() > 1e-10 * k.max(1.0) {
            return f64::NEG_INFINITY;
        }
        ln_poisson_kernel(k, mu / phi)
    }

    fn log_pdf_gamma(&self, x: f64, mu: f64, phi: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // Gamma(shape=1/phi, scale=mu*phi)
        let shape = 1.0 / phi;
        let scale = mu * phi;
        (shape - 1.0) * x.ln() - x / scale - shape * scale.ln() - ln_gamma(shape)
    }

    fn log_pdf_inverse_gaussian(&self, x: f64, mu: f64, phi: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // IG(mu, lambda=1/phi)
        let lambda = 1.0 / phi;
        0.5 * (lambda.ln() - (2.0 * PI * x * x * x).ln())
            - lambda * (x - mu) * (x - mu) / (2.0 * mu * mu * x)
    }

    // ── Saddlepoint approximation for p > 2 ───────────────────────────────────

    fn log_pdf_saddlepoint(&self, x: f64, mu: f64, phi: f64, p: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // Saddlepoint: log f ≈ -0.5 log(2π φ V(x)) - d(x,mu)/phi
        // where V(x) = x^p and d(x,mu) is the unit deviance
        let vx = x.powf(p);
        let deviance = if (p - 2.0).abs() < 1e-10 {
            2.0 * (x / mu).ln() + 2.0 * (mu - x) / mu
        } else {
            2.0 * (x.powf(2.0 - p) / (2.0 - p) - x * mu.powf(1.0 - p) / (1.0 - p)
                + mu.powf(2.0 - p) / (2.0 - p))
        };
        -0.5 * (2.0 * PI * phi * vx).ln() - deviance / (2.0 * phi)
    }

    // ── Sampling ──────────────────────────────────────────────────────────────

    /// Generate a single sample from the Tweedie distribution.
    fn sample_one<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let mu_f64: f64 = NumCast::from(self.mu).unwrap_or(1.0);
        let phi_f64: f64 = NumCast::from(self.phi).unwrap_or(1.0);
        let p_f64: f64 = NumCast::from(self.p).unwrap_or(1.5);

        if p_f64 > 1.0 && p_f64 < 2.0 {
            self.sample_cpg(mu_f64, phi_f64, p_f64, rng)
        } else if (p_f64 - 1.0).abs() < 1e-10 {
            phi_f64 * self.sample_poisson(mu_f64 / phi_f64, rng)
        } else if (p_f64 - 2.0).abs() < 1e-10 {
            self.sample_gamma_dist(mu_f64, phi_f64, rng)
        } else if (p_f64 - 0.0).abs() < 1e-10 {
            self.sample_normal(mu_f64, phi_f64, rng)
        } else {
            // Fallback: approximate via rejection or moments (simplified)
            self.sample_approximate(mu_f64, phi_f64, p_f64, rng)
        }
    }

    fn sample_normal<R: Rng + ?Sized>(&self, mu: f64, phi: f64, rng: &mut R) -> f64 {
        let u1: f64 = self.uniform_distr.sample(rng).max(f64::EPSILON);
        let u2: f64 = self.uniform_distr.sample(rng);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        mu + phi.sqrt() * z
    }

    fn sample_gamma_dist<R: Rng + ?Sized>(&self, mu: f64, phi: f64, rng: &mut R) -> f64 {
        let shape = 1.0 / phi;
        let scale = mu * phi;
        self.sample_gamma_raw(shape, scale, rng)
    }

    /// Compound Poisson-Gamma sampling: N ~ Poisson(λ), Y = sum_{i=1}^N Gamma(α, β)
    fn sample_cpg<R: Rng + ?Sized>(&self, mu: f64, phi: f64, p: f64, rng: &mut R) -> f64 {
        let CompoundParameters {
            lambda,
            shape,
            scale,
        } = CompoundParameters::new(mu, phi, p);
        let n = self.sample_poisson(lambda, rng);
        if n == 0.0 {
            return 0.0;
        }
        // The sum of n gamma variables of equal scale is a gamma variable
        self.sample_gamma_raw(n * shape, scale, rng)
    }

    fn sample_poisson<R: Rng + ?Sized>(&self, lambda: f64, rng: &mut R) -> f64 {
        match RandPoisson::new(lambda) {
            Ok(poisson) => poisson.sample(rng),
            // A rate beyond the sampler's range: the relative spread is below 1e-8
            Err(_) => lambda,
        }
    }

    fn sample_gamma_raw<R: Rng + ?Sized>(&self, shape: f64, scale: f64, rng: &mut R) -> f64 {
        // Marsaglia-Tsang
        if shape < 1.0 {
            let u: f64 = self.uniform_distr.sample(rng).max(f64::EPSILON);
            return self.sample_gamma_raw(1.0 + shape, scale, rng) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let u1: f64 = self.uniform_distr.sample(rng).max(f64::EPSILON);
            let u2: f64 = self.uniform_distr.sample(rng);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            let v = (1.0 + c * z).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u3: f64 = self.uniform_distr.sample(rng);
            if u3 < 1.0 - 0.0331 * z.powi(4) || u3.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
                return d * v * scale;
            }
        }
    }

    /// Approximate sampling via moment-matched Gamma for p > 2.
    fn sample_approximate<R: Rng + ?Sized>(&self, mu: f64, phi: f64, p: f64, rng: &mut R) -> f64 {
        let variance = phi * mu.powf(p);
        let shape = mu * mu / variance;
        let scale = variance / mu;
        self.sample_gamma_raw(shape, scale, rng)
    }

    /// Generate n random variates.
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
}

/// The distribution for 1 < p < 2 as the sum of N ~ Poisson(λ) independent gamma variables
struct CompoundParameters {
    lambda: f64,
    shape: f64,
    scale: f64,
}

impl CompoundParameters {
    fn new(mu: f64, phi: f64, p: f64) -> Self {
        Self {
            lambda: mu.powf(2.0 - p) / (phi * (2.0 - p)),
            shape: (2.0 - p) / (p - 1.0),
            scale: phi * (p - 1.0) * mu.powf(p - 1.0),
        }
    }

    /// Log-density at x > 0: the sum over j of P(N = j) and the density of j gamma variables
    ///
    /// The terms have a single maximum in j (Dunn & Smyth 2005), and the sum starts there.
    fn log_pdf(&self, x: f64, max_terms: usize) -> f64 {
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let y = x / self.scale;
        let ln_term = |j: f64| {
            let shape = j * self.shape;
            ln_poisson_kernel(j, self.lambda) + ln_poisson_kernel(shape, y) + shape.ln()
        };

        // Without the slowly varying factors the maximum is where
        // (λ / j) (y / (j α))^α = 1, with α the shape of one summand.
        let alpha = self.shape;
        let estimate = ((self.lambda.ln() + alpha * (y / alpha).ln()) / (1.0 + alpha)).exp();
        let mut peak = estimate.round().max(1.0);
        let mut ln_peak = ln_term(peak);
        for direction in [1.0, -1.0] {
            while peak + direction >= 1.0 {
                let next = ln_term(peak + direction);
                // `>` also ends the search where j + 1 == j
                if !(next > ln_peak) {
                    break;
                }
                peak += direction;
                ln_peak = next;
            }
        }
        if ln_peak == f64::NEG_INFINITY {
            return ln_peak;
        }

        let mut sum = 1.0;
        let mut terms = 1;
        let (mut up, mut down) = (Some(peak + 1.0), Some(peak - 1.0).filter(|&j| j >= 1.0));
        while (up.is_some() || down.is_some()) && terms < max_terms {
            for (next, direction) in [(&mut up, 1.0), (&mut down, -1.0)] {
                if let Some(j) = *next {
                    let term = (ln_term(j) - ln_peak).exp();
                    sum += term;
                    terms += 1;
                    let follower = j + direction;
                    *next = (term > 1e-18 * sum && follower >= 1.0 && follower != j)
                        .then_some(follower);
                }
            }
        }
        ln_peak + sum.ln() - x.ln()
    }
}

impl<F: Float + NumCast + std::fmt::Display> SampleableDistribution<F> for Tweedie<F> {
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
    use scirs2_core::random::{rngs::SmallRng, SeedableRng};

    #[test]
    fn test_normal_special_case_p0() {
        let tw = Tweedie::new(3.0f64, 1.0, 0.0).expect("valid params");
        // pdf(3.0) for N(3,1) = 1/sqrt(2π) ≈ 0.3989
        let log_p = tw.log_pdf(3.0f64, 50);
        let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
        assert!((log_p - expected).abs() < 1e-10, "log_p={}", log_p);
    }

    #[test]
    fn test_gamma_special_case_p2() {
        let tw = Tweedie::new(2.0f64, 0.5, 2.0).expect("valid params");
        let p = tw.pdf(1.0f64);
        assert!(p > 0.0);
        assert!(p.is_finite());
    }

    #[test]
    fn test_prob_zero_cpg() {
        // For p=1.5, phi=1, mu=2: P(X=0) = exp(-lambda), lambda = 2^{0.5}/(0.5) = 2√2
        let tw = Tweedie::new(2.0f64, 1.0, 1.5).expect("valid params");
        let p0 = tw.prob_zero();
        let lambda = 2.0_f64.powf(0.5) / (1.0 * 0.5);
        let expected = (-lambda).exp();
        assert!(
            (p0 - expected).abs() < 1e-12,
            "p0={} expected={}",
            p0,
            expected
        );
    }

    #[test]
    fn test_variance() {
        let tw = Tweedie::new(3.0f64, 2.0, 1.5).expect("valid params");
        // Var = phi * mu^p = 2 * 3^1.5 ≈ 10.3923
        let expected = 2.0 * 3.0_f64.powf(1.5);
        let var: f64 = NumCast::from(tw.variance()).unwrap_or(0.0);
        assert!((var - expected).abs() < 1e-10);
    }

    #[test]
    fn test_cpg_sampling_mean() {
        let mut rng = SmallRng::seed_from_u64(42);
        let mu = 3.0_f64;
        let tw = Tweedie::new(mu, 0.5, 1.5).expect("valid params");
        let n = 5000_usize;
        let samples = tw.rvs(n, &mut rng).expect("sampling should succeed");
        assert_eq!(samples.len(), n);

        let sum: f64 = samples.iter().sum();
        let empirical_mean = sum / n as f64;
        // Within 10% of true mean
        assert!(
            (empirical_mean - mu).abs() < 0.5,
            "empirical mean {} far from {}",
            empirical_mean,
            mu
        );
    }

    #[test]
    fn test_invalid_power() {
        assert!(Tweedie::new(1.0f64, 1.0, 0.5).is_err()); // p in (0,1) is invalid
    }

    #[test]
    fn test_log_pdf_cpg() {
        let tw = Tweedie::new(2.0f64, 1.0, 1.5).expect("valid params");
        // log_pdf at x=0 should equal log(prob_zero)
        let log_p0 = tw.log_pdf(0.0f64, 100);
        let expected = tw.prob_zero().ln();
        assert!(
            (log_p0 - expected).abs() < 1e-10,
            "log_p0={} expected={}",
            log_p0,
            expected
        );

        // log_pdf at x>0 should be finite
        let log_p1 = tw.log_pdf(1.0f64, 100);
        assert!(log_p1.is_finite(), "log_p1={}", log_p1);
    }

    /// The series had the wrong summands and normalization. References: direct summation of the
    /// compound Poisson-gamma density with mpmath; the rates λ go from 0.2 to 7e5.
    #[test]
    fn test_compound_density_references() {
        for (mu, phi, p, x, want) in [
            (1.0, 1.0, 1.5, 1.0, -1.0286152203419826),
            (1.0, 0.004, 1.5, 1.0, 1.8414167380621767),
            (2.0, 1e-05, 1.25, 2.001, 4.3829762158320286),
            (3.0, 2.0, 1.9, 0.01, 0.76961021886859287),
            (0.5, 1.0, 1.05, 2.0, -2.3724175028771401),
            (1.0, 1.0, 1.01, 0.5, -17.555711475741896),
            (1.0, 1.0, 1.5, 1e-06, -0.61370563888077605),
            (1.0, 1.0, 1.5, 500.0, -918.14139180463425),
        ] {
            let tw = Tweedie::new(mu, phi, p).expect("valid params");
            let got = tw.log_pdf(x, usize::MAX);
            assert!(
                (got - want).abs() < 2e-13 * want.abs().max(1.0),
                "({mu}, {phi}, {p}) at {x}: {got} vs {want}"
            );
            let pdf = tw.pdf(x);
            assert!((pdf - want.exp()).abs() <= 1e-11 * want.exp(), "pdf {pdf}");
        }
    }

    /// Point mass and density add up to 1, and the mean is μ
    #[test]
    fn test_compound_density_is_normalized() {
        let tw = Tweedie::new(2.0f64, 0.5, 1.5).expect("valid params");
        let n = 40_000;
        let h = 40.0 / n as f64;
        let (mut mass, mut mean) = (tw.prob_zero(), 0.0);
        for i in 0..n {
            let x = (i as f64 + 0.5) * h;
            mass += h * tw.pdf(x);
            mean += h * x * tw.pdf(x);
        }
        assert!((mass - 1.0).abs() < 1e-6, "mass {mass}");
        assert!((mean - 2.0).abs() < 1e-6, "mean {mean}");
    }

    #[test]
    fn test_support() {
        let tw = Tweedie::new(1.0f64, 1.0, 1.5).expect("valid params");
        assert_eq!(tw.pdf(-1.0), 0.0);
        assert_eq!(tw.pdf(f64::INFINITY), 0.0);
        assert!(tw.pdf(f64::NAN).is_nan());
        assert_eq!(tw.pdf(0.0), tw.prob_zero());
        // p = 1 is φ Poisson(μ/φ): P(X = 1) = P(N = 2) with mean 2
        let poisson = Tweedie::new(1.0f64, 0.5, 1.0).expect("valid params");
        assert!((poisson.pdf(1.0) - 2.0 * (-2.0_f64).exp()).abs() < 1e-15);
        assert_eq!(poisson.pdf(-1.0), 0.0);
        assert_eq!(poisson.pdf(0.75), 0.0);
        let mut rng = SmallRng::seed_from_u64(7);
        let samples = poisson.rvs(4000, &mut rng).expect("sampling");
        assert!(samples.iter().all(|x| (2.0 * x).fract() == 0.0));
        let mean = samples.iter().sum::<f64>() / 4000.0;
        assert!((mean - 1.0).abs() < 0.06, "mean {mean}");
    }

    /// Mean and variance of the samples at a large Poisson rate
    #[test]
    fn test_sampling_moments_large_rate() {
        let tw = Tweedie::new(1.0f64, 0.004, 1.5).expect("valid params");
        let mut rng = SmallRng::seed_from_u64(11);
        let samples = tw.rvs(20_000, &mut rng).expect("sampling");
        let mean = samples.iter().sum::<f64>() / 20_000.0;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 20_000.0;
        assert!((mean - 1.0).abs() < 0.0025, "mean {mean}");
        assert!((var / 0.004 - 1.0).abs() < 0.05, "variance {var}");
    }
}
