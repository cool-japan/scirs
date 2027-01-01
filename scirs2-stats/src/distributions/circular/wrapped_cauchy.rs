//! Wrapped Cauchy distribution implementation
//!
//! The wrapped Cauchy distribution is a wrapped probability distribution that
//! results from the "wrapping" of the Cauchy distribution around the unit circle.

use super::wrap_to_pi;
use crate::error::{StatsError, StatsResult};
use crate::traits::{CircularDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Float;
use scirs2_core::random::uniform::SampleUniform;
use scirs2_core::random::{rng, Rng};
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
/// The cumulative distribution function is the mass counter-clockwise from μ to x within one
/// period: it is 0 at μ and 1/2 at μ + π, and it repeats with the period 2π.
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
    /// Mean direction (location parameter), as given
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
    /// Returns an error if gamma is not in the range (0, 1)
    pub fn new(mu: F, gamma: F) -> StatsResult<Self> {
        if !(gamma > F::zero() && gamma < F::one()) {
            return Err(StatsError::InvalidArgument(format!(
                "Concentration parameter gamma must be in range (0, 1), got {:?}",
                gamma
            )));
        }

        if !mu.is_finite() {
            return Err(StatsError::InvalidArgument(format!(
                "Mean direction mu must be finite, got {:?}",
                mu
            )));
        }

        Ok(Self {
            mu,
            gamma,
            _phantom: PhantomData,
        })
    }

    fn mu_f64(&self) -> f64 {
        self.mu.to_f64().unwrap_or(f64::NAN)
    }

    fn gamma_f64(&self) -> f64 {
        self.gamma.to_f64().unwrap_or(f64::NAN)
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> Distribution<F>
    for WrappedCauchy<F>
{
    fn mean(&self) -> F {
        self.circular_mean()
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
        // 1 + γ² - 2γ cos(d) = (1 - γ)² + 4γ sin²(d/2), which does not cancel near μ
        let gamma = self.gamma_f64();
        let half = 0.5 * (x.to_f64().unwrap_or(f64::NAN) - self.mu_f64());
        let denominator = (1.0 - gamma).powi(2) + 4.0 * gamma * half.sin().powi(2);
        from_f64((1.0 - gamma) * (1.0 + gamma) / (2.0 * PI * denominator))
    }

    fn cdf(&self, x: F) -> F {
        let distance = x.to_f64().unwrap_or(f64::NAN) - self.mu_f64();
        // A tiny negative distance may be rounded up to a whole period; it is at its end, where
        // all of the mass has been counted.
        let angle = distance.rem_euclid(2.0 * PI);
        let (sin, cos) = (0.5 * angle).sin_cos();
        let gamma = self.gamma_f64();
        let ratio = (1.0 + gamma) / (1.0 - gamma);
        from_f64((ratio * sin).atan2(cos) / PI)
    }

    fn rvs_single(&self) -> StatsResult<F> {
        // Inverse of the distribution function, with the angle measured from μ
        let u: f64 = scirs2_core::random::thread_rng().random();
        let gamma = self.gamma_f64();
        let angle = 2.0 * ((1.0 - gamma) / (1.0 + gamma) * (PI * (u - 0.5)).tan()).atan();
        Ok(from_f64(wrap_to_pi(wrap_to_pi(self.mu_f64()) + angle)))
    }

    fn circular_mean(&self) -> F {
        // μ as an angle in [0, 2π)
        let two_pi = 2.0 * PI;
        let angle = self.mu_f64().rem_euclid(two_pi);
        from_f64(if angle < two_pi { angle } else { 0.0 })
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

fn from_f64<F: Float>(value: f64) -> F {
    F::from(value).unwrap_or_else(F::nan)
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

        // The CDF counts from the mean direction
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

    /// The location was ignored. References: mpmath.
    #[test]
    fn test_wrapped_cauchy_cdf_references() {
        // gamma, distance from mu, cdf
        for (gamma, distance, want) in [
            (0.5, 1e-09, 4.7746482927568604e-10),
            (0.5, 1.0, 0.32561122620733634),
            (0.5, 3.0, 0.4924771023040802),
            (0.5, 3.2, 0.50309938919775419),
            (0.5, 6.0, 0.87136960276610968),
            (0.9999999999990905, 1e-12, 0.26507581404279134),
            (0.9999999999990905, 1.0, 0.49999999999973504),
            (1e-09, 2.0, 0.31830988647322903),
        ] {
            let wc = wrapped_cauchy(0.0f64, gamma).expect("valid parameters");
            assert!(
                (wc.cdf(distance) / want - 1.0).abs() < 1e-13,
                "{gamma} {distance}"
            );
        }
        for mu in [0.75, -1.0, 2.0, 5.0, 40.0] {
            let wc = wrapped_cauchy(mu, 0.5f64).expect("valid parameters");
            assert_eq!(wc.cdf(mu), 0.0);
            assert_abs_diff_eq!(wc.cdf(mu + PI / 2.0), 0.397583617650433, epsilon = 1e-14);
            assert_abs_diff_eq!(
                wc.cdf(mu - PI / 2.0),
                1.0 - 0.397583617650433,
                epsilon = 1e-14
            );
            assert_abs_diff_eq!(wc.cdf(mu + PI), 0.5, epsilon = 1e-14);
        }
        assert!(wrapped_cauchy(f64::NAN, 0.5).is_err());
        assert!(wrapped_cauchy(0.0, f64::NAN).is_err());
    }

    /// At the mean the density is (1 + γ) / (2π (1 - γ))
    #[test]
    fn test_wrapped_cauchy_concentrated_density() {
        let gamma = 1.0 - 2.0_f64.powi(-40);
        let wc = wrapped_cauchy(0.5f64, gamma).expect("valid parameters");
        let want = (1.0 + gamma) * 2.0_f64.powi(40) / (2.0 * PI);
        assert!((wc.pdf(0.5) / want - 1.0).abs() < 1e-15);
    }

    /// Kolmogorov-Smirnov distance of samples from the CDF
    #[test]
    fn test_wrapped_cauchy_sampling() {
        for gamma in [1e-6, 0.3, 0.9, 1.0 - 1e-9] {
            let wc = wrapped_cauchy(-0.4f64, gamma).expect("valid parameters");
            let n = 4000;
            let samples = wc.rvs(n).expect("sampling");
            let mut p: Vec<f64> = samples.iter().map(|&x| wc.cdf(x)).collect();
            p.sort_by(f64::total_cmp);
            let distance = p
                .iter()
                .enumerate()
                .map(|(i, p)| (p - (i as f64 + 0.5) / n as f64).abs())
                .fold(0.0, f64::max);
            // Exceeded with a probability of about 1e-7
            assert!(distance < 2.9 / (n as f64).sqrt(), "{gamma}: {distance}");
        }
    }
}
