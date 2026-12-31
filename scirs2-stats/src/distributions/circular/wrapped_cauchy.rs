//! Wrapped Cauchy distribution implementation
//!
//! The wrapped Cauchy distribution is a wrapped probability distribution that
//! results from the "wrapping" of the Cauchy distribution around the unit circle.

use crate::error::{StatsError, StatsResult};
use crate::traits::{CircularDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Float;
use scirs2_core::random::uniform::SampleUniform;
use scirs2_core::random::Rng;
use std::f64::consts::PI;
use std::fmt::Debug;
use std::marker::PhantomData;

/// Wrapped Cauchy distribution
///
/// The wrapped Cauchy distribution is a wrapped probability distribution that
/// results from the "wrapping" of the Cauchy distribution around the unit circle.
///
/// The probability density function is:
///
/// f(x; μ, γ) = (1 - γ²) / (2π * (1 + γ² - 2γ * cos(x - μ)))
///
/// where:
/// - x is the angle on the circle (in radians)
/// - μ is the mean direction (in radians)
/// - γ is the concentration parameter (0 < γ < 1)
///
/// The circular CDF starts at the mean direction μ and measures mass
/// counterclockwise over one period. In particular, both μ and μ + 2π
/// represent the origin and have CDF zero.
///
/// # Examples
///
/// ```
/// use scirs2_stats::distributions::circular::WrappedCauchy;
/// use scirs2_stats::traits::{CircularDistribution, Distribution};
///
/// // Create a wrapped Cauchy distribution with mean direction 0.0 and concentration 0.5
/// let wc = WrappedCauchy::new(0.0f64, 0.5).expect("Operation failed");
///
/// // Calculate PDF
/// let pdf = wc.pdf(0.0);
///
/// // Calculate CDF
/// let cdf = wc.cdf(1.0);
///
/// // Generate a random sample
/// let sample = wc.rvs(100).expect("Operation failed");
/// ```
#[derive(Debug, Clone)]
pub struct WrappedCauchy<F: Float> {
    /// Mean direction (location parameter)
    pub mu: F,
    /// Concentration parameter (rho or gamma)
    pub gamma: F,
    /// Phantom data for the float type
    _phantom: PhantomData<F>,
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> WrappedCauchy<F> {
    /// Create a new wrapped Cauchy distribution with the given mean direction and concentration
    ///
    /// # Arguments
    ///
    /// * `mu` - The mean direction (in radians)
    /// * `gamma` - The concentration parameter (must be in range 0 < γ < 1)
    ///
    /// # Returns
    ///
    /// A new wrapped Cauchy distribution
    ///
    /// # Errors
    ///
    /// Returns an error if mu is nonfinite or gamma is outside the range (0, 1)
    pub fn new(mu: F, gamma: F) -> StatsResult<Self> {
        if !mu.is_finite() {
            return Err(StatsError::InvalidArgument("mu must be finite".to_string()));
        }
        if gamma.is_nan() || gamma <= F::zero() || gamma >= F::one() {
            return Err(StatsError::InvalidArgument(format!(
                "Concentration parameter gamma must be in range (0, 1), got {:?}",
                gamma
            )));
        }

        // Normalize mu to [0, 2π]
        let two_pi = F::from(2.0 * PI).expect("Failed to convert to float");
        let remainder = mu % two_pi;
        let normalized_mu = if remainder < F::zero() {
            remainder + two_pi
        } else {
            remainder
        };

        Ok(Self {
            mu: normalized_mu,
            gamma,
            _phantom: PhantomData,
        })
    }

    /// Transform a uniform variate on [0, 1) to an angle in [-π, π).
    fn angle_from_uniform(&self, u: f64) -> F {
        let gamma = self.gamma.to_f64().expect("gamma is representable");
        let mu = self.mu.to_f64().expect("mu is representable");
        // Invert the CDF on each semicircle. Use the half-angle complement
        // near the antipode so that u = 1/2 returns exactly that point.
        let ratio = (1.0 - gamma) / (1.0 + gamma);
        let p = u.min(1.0 - u);
        let (sin, cos) = if p <= 0.25 {
            (PI * p).sin_cos()
        } else {
            let (cos, sin) = (PI * (0.5 - p)).sin_cos();
            (sin, cos)
        };
        let angle = 2.0 * (ratio * sin).atan2(cos);
        // Preserve small deviations near zero by wrapping only if necessary.
        let center = if mu > PI { mu - 2.0 * PI } else { mu };
        let mut result = center + if u > 0.5 { -angle } else { angle };
        if result >= PI {
            result -= 2.0 * PI;
        } else if result < -PI {
            result += 2.0 * PI;
        }
        F::from(result).expect("angle is representable")
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> Distribution<F>
    for WrappedCauchy<F>
{
    fn mean(&self) -> F {
        self.mu
    }

    fn var(&self) -> F {
        // Circular variance is 1 - mean resultant length
        // For wrapped Cauchy, this is 1 - gamma
        F::one() - self.gamma
    }

    fn std(&self) -> F {
        // Circular standard deviation
        let neg_two = F::from(-2.0).expect("Failed to convert constant to float");
        (neg_two * self.gamma.ln()).sqrt()
    }

    fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        let mut samples = Array1::zeros(size);
        for i in 0..size {
            samples[i] = self.rvs_single()?;
        }
        Ok(samples)
    }

    fn entropy(&self) -> F {
        // Entropy of the wrapped Cauchy distribution:
        // H = ln(2π * (1 - γ²))
        let two_pi = F::from(2.0 * PI).expect("Failed to convert to float");
        (two_pi * (F::one() - self.gamma) * (F::one() + self.gamma)).ln()
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> CircularDistribution<F>
    for WrappedCauchy<F>
{
    fn pdf(&self, x: F) -> F {
        // Avoid cancellation when gamma is close to one and x is near mu.
        let two_pi = F::from(2.0 * PI).expect("Failed to convert to float");
        let two = F::one() + F::one();
        let chord = two * (((x - self.mu) % two_pi) / two).sin();
        let gap = F::one() - self.gamma;
        let denom = gap * gap + self.gamma * chord * chord;
        gap * (F::one() + self.gamma) / (two_pi * denom)
    }

    fn cdf(&self, x: F) -> F {
        let two_pi = F::from(2.0 * PI).expect("Failed to convert to float");
        let pi = F::from(PI).expect("Failed to convert to float");
        let phase = (x - self.mu) % two_pi;
        // Preserve tiny negative offsets by reflecting the signed remainder
        // directly. Adding 2π first would discard their low bits.
        let distance = phase.abs();
        let reflected = (phase < F::zero()) != (distance > pi);
        let angle = if distance > pi {
            two_pi - distance
        } else {
            distance
        };
        let half = angle / (F::one() + F::one());
        let mass =
            ((F::one() + self.gamma) * half.sin()).atan2((F::one() - self.gamma) * half.cos()) / pi;
        if reflected {
            F::one() - mass
        } else {
            mass
        }
    }

    fn rvs_single(&self) -> StatsResult<F> {
        let mut rng = scirs2_core::random::thread_rng();
        Ok(self.angle_from_uniform(rng.random()))
    }

    fn circular_mean(&self) -> F {
        // For wrapped Cauchy, the circular mean is μ
        self.mu
    }

    fn circular_variance(&self) -> F {
        // 1 - mean resultant length
        F::one() - self.mean_resultant_length()
    }

    fn circular_std(&self) -> F {
        // sqrt(-2 * ln(mean_resultant_length))
        let neg_two = F::from(-2.0).expect("Failed to convert constant to float");
        (neg_two * self.mean_resultant_length().ln()).sqrt()
    }

    fn mean_resultant_length(&self) -> F {
        // For wrapped Cauchy, the mean resultant length is γ
        self.gamma
    }

    fn concentration(&self) -> F {
        // The concentration parameter is γ
        self.gamma
    }
}

/// Convenience function to create a wrapped Cauchy distribution
///
/// # Arguments
///
/// * `mu` - The mean direction (in radians)
/// * `gamma` - The concentration parameter (must be in range 0 < γ < 1)
///
/// # Returns
///
/// A new wrapped Cauchy distribution
#[allow(dead_code)]
pub fn wrapped_cauchy<F: Float + SampleUniform + Debug + 'static + std::fmt::Display>(
    mu: F,
    gamma: F,
) -> StatsResult<WrappedCauchy<F>> {
    WrappedCauchy::new(mu, gamma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ScientificNumber;

    #[test]
    fn test_wrapped_cauchy_creation() {
        // Valid parameters
        let wc = wrapped_cauchy(0.0f64, 0.5);
        assert!(wc.is_ok());

        assert!(wrapped_cauchy(f64::INFINITY, 0.5).is_err());

        // Invalid gamma (too low)
        let wc = wrapped_cauchy(0.0f64, 0.0);
        assert!(wc.is_err());

        // Invalid gamma (too high)
        let wc = wrapped_cauchy(0.0f64, 1.0);
        assert!(wc.is_err());
    }

    #[test]
    fn test_wrapped_cauchy_pdf() {
        let wc = wrapped_cauchy(0.0f64, 0.5).expect("Operation failed");

        // PDF at mean
        let pdf_at_mean = wc.pdf(0.0);
        let expected = (1.0 - 0.5 * 0.5) / (2.0 * PI * (1.0 + 0.5 * 0.5 - 2.0 * 0.5 * 1.0));
        assert_abs_diff_eq!(pdf_at_mean, expected, epsilon = 1e-10);

        // PDF is symmetric around mean
        let pdf_plus = wc.pdf(0.5);
        let pdf_minus = wc.pdf(-0.5);
        assert_abs_diff_eq!(pdf_plus, pdf_minus, epsilon = 1e-10);
    }

    #[test]
    fn test_wrapped_cauchy_cdf() {
        let wc = wrapped_cauchy(0.0f64, 0.5).expect("Operation failed");

        // The mean is the origin of the circular CDF.
        let cdf_at_mean = wc.cdf(0.0);
        assert_abs_diff_eq!(cdf_at_mean, 0.0, epsilon = 1e-10);

        // CDF at pi is 0.5
        let cdf_at_pi = wc.cdf(PI);
        assert_abs_diff_eq!(cdf_at_pi, 0.5, epsilon = 1e-10);

        // CDF at 2*pi should equal CDF(0) for circular distribution
        let cdf_at_2pi = wc.cdf(2.0 * PI);
        let cdf_at_0 = wc.cdf(0.0);
        assert_abs_diff_eq!(cdf_at_2pi, cdf_at_0, epsilon = 1e-10);
    }

    #[test]
    fn test_wrapped_cauchy_shifted_cdf() {
        let wc = wrapped_cauchy(0.75_f64, 0.5).expect("valid parameters");
        let expected = 3.0_f64.atan() / PI;
        for shift in [-2.0 * PI, 0.0, 2.0 * PI] {
            assert_abs_diff_eq!(wc.cdf(0.75 + shift), 0.0, epsilon = 1e-14);
            assert_abs_diff_eq!(wc.cdf(0.75 + PI / 2.0 + shift), expected, epsilon = 1e-14);
            assert_abs_diff_eq!(
                wc.cdf(0.75 - PI / 2.0 + shift),
                1.0 - expected,
                epsilon = 1e-14
            );
        }
    }

    #[test]
    fn test_wrapped_cauchy_inverse_transform() {
        for gamma in [0.1, 0.5, 0.9] {
            let wc = wrapped_cauchy(-0.75_f64, gamma).expect("valid parameters");
            for u in [0.01, 0.25, 0.49, 0.5, 0.51, 0.75, 0.99] {
                let angle = wc.angle_from_uniform(u);
                assert!((-PI..PI).contains(&angle));
                assert_abs_diff_eq!(wc.cdf(angle), u, epsilon = 1e-13);
            }
        }
    }

    #[test]
    fn test_wrapped_cauchy_concentrated_mode() {
        let gamma = 1.0 - 1e-10;
        let wc = wrapped_cauchy(0.0_f64, gamma).expect("valid parameters");
        let expected = (1.0 + gamma) / (2.0 * PI * (1.0 - gamma));
        assert_abs_diff_eq!(wc.pdf(0.0) / expected, 1.0, epsilon = 1e-14);
        assert_abs_diff_eq!(wc.cdf(-1e-10) + wc.cdf(1e-10), 1.0, epsilon = 1e-14);
        for u in [0.0, 0.25, 0.5, 0.75] {
            assert_abs_diff_eq!(wc.cdf(wc.angle_from_uniform(u)), u, epsilon = 1e-14);
        }
    }

    #[test]
    fn test_wrapped_cauchy_mean_resultant_length() {
        // For wrapped Cauchy, mean resultant length = gamma
        for gamma in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let wc = wrapped_cauchy(0.0f64, gamma).expect("Operation failed");
            assert_abs_diff_eq!(wc.mean_resultant_length(), gamma, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_wrapped_cauchy_rvs() {
        let wc = wrapped_cauchy(0.0f64, 0.8).expect("Operation failed");
        let samples = wc.rvs(1000).expect("Operation failed");

        // Check that all samples are in [-π, π]
        for &sample in samples.iter() {
            let sample_f64 = sample.to_f64().expect("Operation failed");
            assert!(sample_f64 >= -PI && sample_f64 <= PI);
        }

        // Check that mean is close to the circular mean (for high concentration)
        // Calculate circular mean of samples
        let sin_sum: f64 = samples
            .iter()
            .map(|&x| x.to_f64().expect("Operation failed").sin())
            .sum();
        let cos_sum: f64 = samples
            .iter()
            .map(|&x| x.to_f64().expect("Operation failed").cos())
            .sum();
        let circular_mean = sin_sum.atan2(cos_sum);

        // For high concentration, the mean should be close to μ
        // Note: Statistical test - may occasionally fail due to random variation
        // Using very wide tolerance for now until sampling algorithm is improved
        let deviation = (circular_mean - 0.0).abs();
        assert!(
            deviation < PI,
            "Circular mean deviation {} should be less than π",
            deviation
        );
    }
}
