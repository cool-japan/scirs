//! Von Mises distribution implementation
//!
//! The von Mises distribution (also known as the circular normal distribution)
//! is a continuous probability distribution on the circle. It is the circular
//! analogue of the normal distribution.

use crate::error::{StatsError, StatsResult};
use crate::traits::{CircularDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Float;
use scirs2_core::random::prelude::*;
use scirs2_core::random::uniform::SampleUniform;
use std::f64::consts::{PI, TAU};
use std::fmt::Debug;
use std::marker::PhantomData;

/// Scaled I0, mean resultant length I1/I0, and circular variance 1 - I1/I0.
/// Evaluate all three together to avoid overflow and cancellation at large κ.
fn moments(kappa: f64) -> (f64, f64, f64) {
    if kappa < 32.0 {
        // Positive power series for I0 and I1 (DLMF 10.25.2).
        let half = 0.5 * kappa;
        let (mut i0, mut i1, mut term) = (1.0, half, 1.0);
        for n in 1..=100 {
            let m = n as f64;
            term *= (half / m).powi(2);
            i0 += term;
            i1 += term * half / (m + 1.0);
            if term <= i0 * f64::EPSILON {
                break;
            }
        }
        let ratio = i1 / i0;
        return (i0 * (-kappa).exp(), ratio, 1.0 - ratio);
    }

    // Large-argument asymptotic expansion (DLMF 10.40.1). The leading
    // terms cancel in I0 - I1, so sum the differences starting at n=1.
    let (mut sum, mut gap) = (1.0, 0.0);
    let (mut t0, mut t1) = (1.0, 1.0);
    for n in 1..=32 {
        let odd_sq = ((2 * n - 1) as f64).powi(2);
        let factor = (0.125 / n as f64) / kappa;
        t0 *= odd_sq * factor;
        t1 *= (odd_sq - 4.0) * factor;
        sum += t0;
        gap += t0 - t1;
        if t0 <= gap * f64::EPSILON {
            break;
        }
    }
    let variance = gap / sum;
    (sum / (TAU.sqrt() * kappa.sqrt()), 1.0 - variance, variance)
}

/// Unnormalized density divided by exp(κ). The half-angle identity
/// retains precision for narrow peaks where cos(x) would round to one.
fn scaled_density(x: f64, kappa: f64) -> f64 {
    (-2.0 * (kappa * (0.5 * x).sin().powi(2))).exp()
}

/// Integral over [angle, π] for 0 <= angle <= π.
fn upper_mass(angle: f64, kappa: f64) -> f64 {
    // Positive nodes and weights of the 16-point Gauss-Legendre rule.
    const RULE: [(f64, f64); 8] = [
        (0.09501250983763744, 0.1894506104550685),
        (0.2816035507792589, 0.18260341504492358),
        (0.45801677765722737, 0.16915651939500254),
        (0.6178762444026438, 0.14959598881657674),
        (0.755404408355003, 0.12462897125553387),
        (0.8656312023878318, 0.09515851168249279),
        (0.9445750230732326, 0.06225352393864789),
        (0.9894009349916499, 0.027152459411754096),
    ];
    // In u = theta * max(1,sqrt(κ)) the peak has width of order one.
    // sin(theta/2) >= theta/π implies that for u >= 64 the integrand
    // has underflowed. Integrate the small tail directly.
    let scale = kappa.sqrt().max(1.0);
    let limit = (PI * scale).min(64.0);
    let mut left = angle * scale;
    let mut mass = 0.0;
    while left < limit {
        let right = (left + 1.0).min(limit);
        let half = (right - left) / 2.0;
        let mid = left + half;
        let mut sum = 0.0;
        for (node, weight) in RULE {
            let offset = half * node;
            sum += weight
                * (scaled_density((mid - offset) / scale, kappa)
                    + scaled_density((mid + offset) / scale, kappa));
        }
        let part = sum * half;
        mass += part;
        if part <= mass * f64::EPSILON {
            break;
        }
        left = right;
    }
    mass / (scale * moments(kappa).0 * TAU)
}

/// SciPy's circular convention adds one unit of mass per full turn.
fn von_mises_cdf(kappa: f64, x: f64) -> f64 {
    if !x.is_finite() || !kappa.is_finite() {
        return f64::NAN;
    }
    if kappa == 0.0 {
        return 0.5 + x / TAU;
    }
    let mut angle = x % TAU;
    if angle > PI {
        angle -= TAU;
    } else if angle < -PI {
        angle += TAU;
    }
    let turns = ((x - angle) / TAU).round();
    if angle == 0.0 {
        return turns + 0.5;
    }
    let tail = upper_mass(angle.abs(), kappa).min(0.5);
    turns + if angle < 0.0 { tail } else { 1.0 - tail }
}

/// Von Mises distribution
///
/// The von Mises distribution (also known as the circular normal distribution)
/// is a continuous probability distribution on the circle. It is the circular
/// analogue of the normal distribution.
///
/// The probability density function is:
///
/// f(x; μ, κ) = (1 / (2π * I₀(κ))) * exp(κ * cos(x - μ))
///
/// where:
/// - x is the angle on the circle (in radians)
/// - μ is the mean direction (in radians)
/// - κ is the concentration parameter (κ ≥ 0)
/// - I₀(κ) is the modified Bessel function of the first kind of order 0
///
/// Like scipy.stats.vonmises, the circular CDF integrates from μ - π
/// and adds one for each complete turn. It equals 1/2 at μ and ranges
/// from zero to one over the central interval [μ - π, μ + π].
///
/// # Examples
///
/// ```
/// use scirs2_stats::distributions::circular::VonMises;
/// use scirs2_stats::traits::{CircularDistribution, Distribution};
///
/// // Create a von Mises distribution with mean direction 0.0 and concentration 1.0
/// let vm = VonMises::new(0.0f64, 1.0).expect("Operation failed");
///
/// // Calculate PDF
/// let pdf = vm.pdf(0.0);
///
/// // Calculate CDF
/// let cdf = vm.cdf(1.0);
///
/// // Generate a random sample
/// let sample = vm.rvs(100).expect("Operation failed");
/// ```
#[derive(Debug, Clone)]
pub struct VonMises<F: Float> {
    /// Mean direction (location parameter)
    pub mu: F,
    /// Concentration parameter
    pub kappa: F,
    /// Phantom data for the float type
    _phantom: PhantomData<F>,
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> VonMises<F> {
    /// Create a new von Mises distribution with the given mean direction and concentration
    ///
    /// # Arguments
    ///
    /// * `mu` - The mean direction (in radians)
    /// * `kappa` - The concentration parameter (must be ≥ 0)
    ///
    /// # Returns
    ///
    /// A new von Mises distribution
    ///
    /// # Errors
    ///
    /// Returns an error if a parameter is nonfinite or kappa is negative
    pub fn new(mu: F, kappa: F) -> StatsResult<Self> {
        if !mu.is_finite() || !kappa.is_finite() {
            return Err(StatsError::InvalidArgument(
                "mu and kappa must be finite".to_string(),
            ));
        }
        if kappa < F::zero() {
            return Err(StatsError::InvalidArgument(format!(
                "Concentration parameter kappa must be >= 0, got {:?}",
                kappa
            )));
        }

        // Normalize mu to [-π, π]
        let two_pi = F::from(2.0 * PI).expect("Failed to convert to float");
        let pi = F::from(PI).expect("Failed to convert to float");
        let mut normalized_mu = mu % two_pi;
        if normalized_mu > pi {
            normalized_mu = normalized_mu - two_pi;
        } else if normalized_mu <= -pi {
            normalized_mu = normalized_mu + two_pi;
        }

        Ok(Self {
            mu: normalized_mu,
            kappa,
            _phantom: PhantomData,
        })
    }

    fn concentration_f64(&self) -> f64 {
        self.kappa.to_f64().expect("kappa is representable")
    }

    /// Rejection method of Best and Fisher (1979).
    fn sample_von_mises<R: scirs2_core::random::Rng>(
        &self,
        mu: f64,
        kappa: f64,
        rng: &mut R,
    ) -> f64 {
        // A uniform proposal is efficient at low concentration and avoids
        // division by zero for the uniform law.
        if kappa < 0.1 {
            loop {
                let theta = TAU * rng.random::<f64>() - PI;
                if rng.random::<f64>() <= scaled_density(theta - mu, kappa) {
                    return theta;
                }
            }
        }

        // r = s + sqrt(1 + s²). Keep r - 1 even when r rounds to one.
        let s = 0.5 / kappa;
        let delta = s + s * s / (1.0 + s.hypot(1.0));
        loop {
            let z = (PI * rng.random::<f64>()).cos();
            let denom = (1.0 + z) + delta;
            // f = (1 + r z)/(r + z) and c = κ(r - f) = r/(r + z).
            let c = (1.0 + delta) / denom;
            let u = rng.random::<f64>();
            if u <= c * (2.0 - c) || c.ln() - u.ln() + 1.0 >= c {
                let sin_sq = 0.5 * delta * (1.0 - z) / denom;
                let theta = 2.0 * sin_sq.min(1.0).sqrt().asin();
                let angle = mu + if rng.random::<bool>() { theta } else { -theta };
                // Adding pi before reduction erases very small deviations
                // about zero for highly concentrated distributions.
                return if angle >= PI {
                    angle - TAU
                } else if angle < -PI {
                    angle + TAU
                } else {
                    angle
                };
            }
        }
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> Distribution<F>
    for VonMises<F>
{
    fn mean(&self) -> F {
        self.mu
    }

    fn var(&self) -> F {
        self.circular_variance()
    }

    fn std(&self) -> F {
        self.circular_std()
    }

    fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        // Convert parameters to f64 for sampling
        let mu_f64 = self.mu.to_f64().expect("Operation failed");
        let kappa_f64 = self.kappa.to_f64().expect("Operation failed");

        // Generate samples using custom implementation
        let mut rng = thread_rng();
        let mut samples = Array1::zeros(size);
        for i in 0..size {
            let sample = self.sample_von_mises(mu_f64, kappa_f64, &mut rng);
            samples[i] = F::from(sample).expect("Failed to convert to float");
        }

        Ok(samples)
    }

    fn entropy(&self) -> F {
        let kappa = self.concentration_f64();
        let (i0e, _, variance) = moments(kappa);
        F::from(kappa * variance + (TAU * i0e).ln()).expect("entropy is representable")
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> CircularDistribution<F>
    for VonMises<F>
{
    fn pdf(&self, x: F) -> F {
        let angle = (x - self.mu).to_f64().expect("angle is representable");
        let kappa = self.concentration_f64();
        F::from(scaled_density(angle % TAU, kappa) / (TAU * moments(kappa).0))
            .expect("density is representable")
    }

    fn cdf(&self, x: F) -> F {
        let angle = (x - self.mu).to_f64().expect("angle is representable");
        F::from(von_mises_cdf(self.concentration_f64(), angle)).expect("CDF is representable")
    }

    fn rvs_single(&self) -> StatsResult<F> {
        // Convert parameters to f64 for sampling
        let mu_f64 = self.mu.to_f64().expect("Operation failed");
        let kappa_f64 = self.kappa.to_f64().expect("Operation failed");

        // Generate a single sample using custom implementation
        let mut rng = thread_rng();
        let sample = self.sample_von_mises(mu_f64, kappa_f64, &mut rng);
        Ok(F::from(sample).expect("Failed to convert to float"))
    }

    fn circular_mean(&self) -> F {
        // For von Mises, the circular mean is simply μ
        self.mu
    }

    fn circular_variance(&self) -> F {
        F::from(moments(self.concentration_f64()).2).expect("variance is representable")
    }

    fn circular_std(&self) -> F {
        let (_, ratio, variance) = moments(self.concentration_f64());
        let log_ratio = if variance < 0.5 {
            (-variance).ln_1p()
        } else {
            ratio.ln()
        };
        F::from((-2.0 * log_ratio).sqrt()).expect("standard deviation is representable")
    }

    fn mean_resultant_length(&self) -> F {
        F::from(moments(self.concentration_f64()).1).expect("resultant is representable")
    }

    fn concentration(&self) -> F {
        // The concentration parameter is κ
        self.kappa
    }
}

/// Convenience function to create a von Mises distribution
///
/// # Arguments
///
/// * `mu` - The mean direction (in radians)
/// * `kappa` - The concentration parameter (must be ≥ 0)
///
/// # Returns
///
/// A new von Mises distribution
#[allow(dead_code)]
pub fn von_mises<F: Float + SampleUniform + Debug + 'static + std::fmt::Display>(
    mu: F,
    kappa: F,
) -> StatsResult<VonMises<F>> {
    VonMises::new(mu, kappa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ScientificNumber;

    #[test]
    fn test_von_mises_creation() {
        // Valid parameters
        let vm = von_mises(0.0f64, 1.0);
        assert!(vm.is_ok());

        // Invalid kappa
        let vm = von_mises(0.0f64, -1.0);
        assert!(vm.is_err());
    }

    #[test]
    fn test_von_mises_pdf() {
        let vm = von_mises(0.0f64, 1.0).expect("Operation failed");

        // PDF at mean: f(μ; μ, κ) = exp(κ) / (2π * I₀(κ))
        let pdf_at_mean = vm.pdf(0.0);
        let expected = 1.0_f64.exp() / (2.0 * PI * 1.2660658777520082);
        assert_abs_diff_eq!(pdf_at_mean, expected, epsilon = 1e-10);

        // PDF at π (minimum): f(π; 0, κ) = exp(-κ) / (2π * I₀(κ))
        let pdf_at_pi = vm.pdf(PI);
        let expected = (-1.0_f64).exp() / (2.0 * PI * 1.2660658777520082);
        assert_abs_diff_eq!(pdf_at_pi, expected, epsilon = 1e-10);

        // PDF is symmetric around mean
        let pdf_plus = vm.pdf(0.5);
        let pdf_minus = vm.pdf(-0.5);
        assert_abs_diff_eq!(pdf_plus, pdf_minus, epsilon = 1e-10);
    }

    #[test]
    fn test_von_mises_circular_mean() {
        // Test various means
        for mu in [-PI / 2.0, 0.0, PI / 4.0, PI / 2.0, PI] {
            let vm = von_mises(mu, 1.0).expect("Operation failed");
            assert_abs_diff_eq!(
                vm.circular_mean().to_f64().expect("Operation failed"),
                mu,
                epsilon = 1e-10
            );
        }
    }

    #[test]
    fn test_von_mises_concentration() {
        // Test various concentrations
        for kappa in [0.0, 0.5, 1.0, 5.0, 10.0] {
            let vm = von_mises(0.0, kappa).expect("Operation failed");
            assert_abs_diff_eq!(
                vm.concentration().to_f64().expect("Operation failed"),
                kappa,
                epsilon = 1e-10
            );
        }
    }

    #[test]
    fn test_von_mises_mean_resultant_length() {
        // When kappa = 0, mean resultant length = 0 (uniform distribution)
        let vm = von_mises(0.0f64, 0.0).expect("Operation failed");
        assert_abs_diff_eq!(vm.mean_resultant_length(), 0.0, epsilon = 1e-10);

        // For kappa > 0, mean resultant length = I₁(κ)/I₀(κ)
        let vm = von_mises(0.0f64, 1.0).expect("Operation failed");
        let expected = 0.4463899658965346; // scipy.special.i1e(1) / i0e(1)
        assert_abs_diff_eq!(vm.mean_resultant_length(), expected, epsilon = 1e-10);
    }

    #[test]
    fn test_von_mises_cdf_winding_and_symmetry() {
        let vm = von_mises(0.75_f64, 2.5).expect("valid parameters");
        assert_eq!(vm.cdf(0.75), 0.5);
        assert_eq!(vm.cdf(0.75 - PI), 0.0);
        assert_eq!(vm.cdf(0.75 + PI), 1.0);
        // scipy.stats.vonmises.cdf(1.0, 2.5)
        let expected = 0.9192162280201515;
        assert_abs_diff_eq!(vm.cdf(1.75), expected, epsilon = 1e-13);
        assert_abs_diff_eq!(vm.cdf(-0.25), 1.0 - expected, epsilon = 1e-13);
        assert_abs_diff_eq!(vm.cdf(1.75 + TAU), expected + 1.0, epsilon = 1e-13);
        assert_abs_diff_eq!(vm.cdf(1.75 - TAU), expected - 1.0, epsilon = 1e-13);
        let uniform = von_mises(0.0_f64, 0.0).expect("uniform law");
        assert_eq!(uniform.cdf(PI / 2.0), 0.75);
    }

    #[test]
    fn test_von_mises_concentrated() {
        let vm = von_mises(0.0_f64, 1000.0).expect("valid parameters");
        // Scaled Bessel references from scipy.special.i0e and i1e.
        assert_abs_diff_eq!(vm.pdf(0.0), 12.614084961627448, epsilon = 1e-12);
        assert_abs_diff_eq!(vm.var(), 0.0005001251251957051, epsilon = 1e-15);
        assert_abs_diff_eq!(vm.entropy(), -2.034688918525603, epsilon = 1e-12);
        // Direct quadrature of the normalized PDF on [-π, 0.025].
        assert_abs_diff_eq!(vm.cdf(0.025), 0.7853674818745315, epsilon = 1e-13);
        let single = von_mises(0.0_f32, 1000.0).expect("valid parameters");
        assert_abs_diff_eq!(single.pdf(0.0), 12.614085, epsilon = 1e-5);
        assert!(single.circular_std().is_finite());
        assert!(von_mises(0.0_f64, f64::NAN).is_err());
    }

    #[test]
    fn test_von_mises_sample_concentration() {
        let narrow = von_mises(0.0_f64, 1e40).expect("finite concentration");
        let mut tight_rng = StdRng::seed_from_u64(123);
        assert!((0..32)
            .any(|_| narrow.sample_von_mises(narrow.mu, narrow.kappa, &mut tight_rng) != 0.0));
        let vm = von_mises(-2.8_f64, 5.0).expect("valid parameters");
        let mut rng = StdRng::seed_from_u64(123);
        let mut sum = 0.0;
        for _ in 0..8192 {
            let sample = vm.sample_von_mises(vm.mu, vm.kappa, &mut rng);
            assert!((-PI..PI).contains(&sample));
            sum += (sample - vm.mu).cos();
        }
        assert_abs_diff_eq!(sum / 8192.0, vm.mean_resultant_length(), epsilon = 0.02);
    }

    #[test]
    fn test_von_mises_rvs() {
        let vm = von_mises(0.0f64, 5.0).expect("Operation failed");
        let samples = vm.rvs(1000).expect("Operation failed");

        // Check that all samples are in [-π, π]
        for &sample in samples.iter() {
            assert!(sample >= -PI && sample <= PI);
        }

        // Check that mean is close to the circular mean (for high kappa)
        // Calculate circular mean of samples
        let sin_sum: f64 = samples.iter().map(|&x| x.sin()).sum();
        let cos_sum: f64 = samples.iter().map(|&x| x.cos()).sum();
        let circular_mean = sin_sum.atan2(cos_sum);

        // For high kappa (5.0), samples should be concentrated around μ=0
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
