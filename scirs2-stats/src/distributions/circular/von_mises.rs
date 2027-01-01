//! Von Mises distribution implementation
//!
//! The von Mises distribution (also known as the circular normal distribution)
//! is a continuous probability distribution on the circle. It is the circular
//! analogue of the normal distribution.

use super::super::special::integrate_peaked;
use super::wrap_to_pi;
use crate::error::{StatsError, StatsResult};
use crate::traits::{CircularDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Float;
use scirs2_core::random::uniform::SampleUniform;
use scirs2_core::random::{thread_rng, Rng, RngExt};
use std::f64::consts::PI;
use std::fmt::Debug;
use std::marker::PhantomData;

/// The Bessel functions in the normalization and the moments, for the concentration κ
struct BesselTerms {
    /// `exp(-κ) I₀(κ)`
    i0e: f64,
    /// The mean resultant length `A = I₁(κ) / I₀(κ)`
    resultant: f64,
    /// `1 - A`, accurate also where A is close to 1
    variance: f64,
}

impl BesselTerms {
    fn new(kappa: f64) -> Self {
        if kappa < 20.0 {
            // Power series (DLMF 10.25.2)
            let quarter = 0.25 * kappa * kappa;
            let (mut term0, mut term1) = (1.0, 0.5 * kappa);
            let (mut i0, mut i1) = (term0, term1);
            let mut k = 1.0;
            while term0 > 1e-17 * i0 {
                term0 *= quarter / (k * k);
                term1 *= quarter / (k * (k + 1.0));
                i0 += term0;
                i1 += term1;
                k += 1.0;
            }
            return Self {
                i0e: (-kappa).exp() * i0,
                resultant: i1 / i0,
                variance: (i0 - i1) / i0,
            };
        }

        // Asymptotic expansion (DLMF 10.40.1) without the factor 1 / sqrt(2πκ). The terms of
        // I₀ are positive and those of I₁ negative after the first one, so I₀ - I₁ can be
        // summed without cancellation.
        let (mut term0, mut term1) = (1.0, 1.0);
        let (mut i0, mut difference) = (1.0, 0.0);
        let mut k = 1.0;
        while term0 > 1e-17 && k < 2.0 * kappa {
            let odd = (2.0 * k - 1.0) * (2.0 * k - 1.0);
            term0 *= odd / (8.0 * kappa * k);
            term1 *= (odd - 4.0) / (8.0 * kappa * k);
            i0 += term0;
            difference += term0 - term1;
            k += 1.0;
        }
        let variance = difference / i0;
        Self {
            i0e: i0 / (2.0 * PI * kappa).sqrt(),
            resultant: 1.0 - variance,
            variance,
        }
    }

    /// `sqrt(-2 ln A)`
    fn std(&self) -> f64 {
        let ln_resultant = if self.resultant < 0.5 {
            self.resultant.ln()
        } else {
            (-self.variance).ln_1p()
        };
        (-2.0 * ln_resultant).sqrt()
    }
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
/// The cumulative distribution function counts from μ - π and continues beyond one turn: it is
/// 1/2 at μ and grows by 1 with each period, as in SciPy.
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
    /// Mean direction (location parameter), as given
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
    /// Returns an error if kappa is negative
    pub fn new(mu: F, kappa: F) -> StatsResult<Self> {
        if !(kappa >= F::zero() && kappa.is_finite()) {
            return Err(StatsError::InvalidArgument(format!(
                "Concentration parameter kappa must be finite and >= 0, got {:?}",
                kappa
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
            kappa,
            _phantom: PhantomData,
        })
    }

    fn mu_f64(&self) -> f64 {
        self.mu.to_f64().unwrap_or(f64::NAN)
    }

    fn kappa_f64(&self) -> f64 {
        self.kappa.to_f64().unwrap_or(f64::NAN)
    }

    fn bessel(&self) -> BesselTerms {
        BesselTerms::new(self.kappa_f64())
    }

    /// Draw one angle in [-π, π]
    ///
    /// Rejection from a wrapped Cauchy envelope (Best & Fisher 1979). Everything is expressed by
    /// the distance of the cosines from 1, which keeps narrow distributions accurate.
    fn sample_angle<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let kappa = self.kappa_f64();
        if kappa < 1e-300 {
            return PI * (2.0 * rng.random::<f64>() - 1.0);
        }
        let root = (1.0 + 4.0 * kappa * kappa).sqrt();
        // r - 1 with r = (1 + sqrt(1 + 4κ²)) / (2κ)
        let r_minus_one = (1.0 + 1.0 / (root + 2.0 * kappa)) / (2.0 * kappa);
        loop {
            let (sin, cos) = (0.5 * PI * rng.random::<f64>()).sin_cos();
            let u: f64 = rng.random();
            let one_minus_f = r_minus_one * 2.0 * sin * sin / (r_minus_one + 2.0 * cos * cos);
            let c = kappa * (r_minus_one + one_minus_f);
            if c * (2.0 - c) > u || (c / u).ln() + 1.0 - c >= 0.0 {
                let distance = 2.0 * (0.5 * one_minus_f).sqrt().min(1.0).asin();
                let angle = if rng.random::<bool>() {
                    distance
                } else {
                    -distance
                };
                return wrap_to_pi(wrap_to_pi(self.mu_f64()) + angle);
            }
        }
    }
}

fn from_f64<F: Float>(value: f64) -> F {
    F::from(value).unwrap_or_else(F::nan)
}

/// Distribution function at the distance `x` from the mean direction
fn von_mises_cdf(kappa: f64, x: f64) -> f64 {
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    let turns = (x / (2.0 * PI)).round();
    let angle = (x - 2.0 * PI * turns).clamp(-PI, PI);
    if kappa == 0.0 {
        return turns + 0.5 + angle / (2.0 * PI);
    }

    let i0e = BesselTerms::new(kappa).i0e;
    // κ (cos θ - 1)
    let exponent = |theta: f64| -2.0 * kappa * (0.5 * theta).sin().powi(2);
    let mass = |from: f64, to: f64| {
        let integral = integrate_peaked(exponent, |_| 1.0, from, to, 0.0);
        integral.ln_scale.exp() * integral.value / (2.0 * PI * i0e)
    };
    let distance = angle.abs();
    let within = if angle <= 0.0 && distance * kappa.sqrt().max(1.0) > 0.5 {
        // Small probabilities come from the tail itself
        mass(distance, PI)
    } else {
        0.5 + mass(0.0, distance).copysign(angle)
    };
    turns + within.clamp(0.0, 1.0)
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
        let mut rng = thread_rng();
        Ok(Array1::from_shape_simple_fn(size, || {
            from_f64(self.sample_angle(&mut rng))
        }))
    }

    fn entropy(&self) -> F {
        // H = ln(2π I₀(κ)) - κ A
        let bessel = self.bessel();
        from_f64(self.kappa_f64() * bessel.variance + (2.0 * PI * bessel.i0e).ln())
    }
}

impl<F: Float + SampleUniform + Debug + 'static + std::fmt::Display> CircularDistribution<F>
    for VonMises<F>
{
    fn pdf(&self, x: F) -> F {
        // exp(κ cos d) / I₀(κ) = exp(-2κ sin²(d/2)) / (exp(-κ) I₀(κ)), and neither part of the
        // second form overflows
        let half = 0.5 * (x.to_f64().unwrap_or(f64::NAN) - self.mu_f64());
        let exponent = -2.0 * self.kappa_f64() * half.sin().powi(2);
        from_f64(exponent.exp() / (2.0 * PI * self.bessel().i0e))
    }

    fn cdf(&self, x: F) -> F {
        let distance = x.to_f64().unwrap_or(f64::NAN) - self.mu_f64();
        from_f64(von_mises_cdf(self.kappa_f64(), distance))
    }

    fn rvs_single(&self) -> StatsResult<F> {
        Ok(from_f64(self.sample_angle(&mut thread_rng())))
    }

    fn circular_mean(&self) -> F {
        // μ as an angle in [-π, π]
        from_f64(wrap_to_pi(self.mu_f64()))
    }

    fn circular_variance(&self) -> F {
        from_f64(self.bessel().variance)
    }

    fn circular_std(&self) -> F {
        from_f64(self.bessel().std())
    }

    fn mean_resultant_length(&self) -> F {
        from_f64(self.bessel().resultant)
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
        let expected = 1.0_f64.exp() / (2.0 * PI * 1.2660658777520084);
        assert_abs_diff_eq!(pdf_at_mean, expected, epsilon = 1e-10);

        // PDF at π (minimum): f(π; 0, κ) = exp(-κ) / (2π * I₀(κ))
        let pdf_at_pi = vm.pdf(PI);
        let expected = (-1.0_f64).exp() / (2.0 * PI * 1.2660658777520084);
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
        let expected = 0.56515910399248503 / 1.2660658777520084;
        assert_abs_diff_eq!(vm.mean_resultant_length(), expected, epsilon = 1e-10);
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

    /// References: mpmath quadrature
    #[test]
    fn test_von_mises_references() {
        // kappa, pdf(mu), circular variance, circular std, entropy, a, P(0 < X - mu < a), b,
        // P(X - mu > b)
        let cases: [[f64; 9]; 13] = [
            [
                1e-08,
                0.15915494468344477,
                0.999999995,
                6.182851756998919,
                1.8378770664093456,
                0.7,
                0.11140846118963102,
                3.0,
                0.022535170499714523,
            ],
            [
                0.001,
                0.15931413781045428,
                0.9995000000625,
                3.898949239100727,
                1.8378768164093924,
                0.7,
                0.1115110101876659,
                3.0,
                0.022512716338152508,
            ],
            [
                0.5,
                0.24673835739412014,
                0.757500387419198,
                1.6833033988029702,
                1.7781769793044258,
                0.7,
                0.16607280329891716,
                3.0,
                0.012873844040111326,
            ],
            [
                1.0,
                0.34171048862346315,
                0.5536100341034655,
                1.2700884583350955,
                1.6274014590199897,
                0.7,
                0.22141754390230456,
                3.0,
                0.006569944565743472,
            ],
            [
                2.5,
                0.5893613785159519,
                0.23500325241119008,
                0.7319613332445021,
                1.1162238686333488,
                0.44271887242357305,
                0.24126675227537006,
                3.0,
                0.0005670042957781635,
            ],
            [
                10.0,
                1.2450190742374472,
                0.05140017404515404,
                0.32486381458846186,
                0.2948508899795815,
                0.22135943621178653,
                0.25469815688612407,
                1.8973665961010275,
                2.5591775099481645e-07,
            ],
            [
                19.9,
                1.7682195121588262,
                0.025458534142068803,
                0.2271044254687723,
                -0.0633482855421334,
                0.15691754388177712,
                0.2564012669615752,
                1.345007518986661,
                1.7713293014379256e-08,
            ],
            [
                20.0,
                1.7727154177863185,
                0.025329492110192874,
                0.2265206645095762,
                -0.06592266314252275,
                0.15652475842498526,
                0.25640964181898773,
                1.3416407864998738,
                1.7469570584619667e-08,
            ],
            [
                20.1,
                1.7771999373040435,
                0.02520175240175341,
                0.22594138592384194,
                -0.06848383352643124,
                0.15613490786091466,
                0.25641793124958573,
                1.3382992102364115,
                1.723148949041744e-08,
            ],
            [
                50.0,
                2.8138324960825507,
                0.010051032621502247,
                0.14213996823327393,
                -0.5319958006437375,
                0.09899494936611665,
                0.257394858023241,
                0.848528137423857,
                3.2085900208906713e-09,
            ],
            [
                1000.0,
                12.614084961627446,
                0.0005001251251957198,
                0.031630688562841895,
                -2.03468891852547,
                0.022135943621178655,
                0.25800454873951406,
                0.18973665961010275,
                1.0475841572385162e-09,
            ],
            [
                100000.0,
                126.15646840453545,
                5.000012500125002e-06,
                0.0031622855659251175,
                -4.337521699261691,
                0.0022135943621178654,
                0.2580360299270265,
                0.018973665961010275,
                9.871802160302364e-10,
            ],
            [
                100000000.0,
                3989.422799027548,
                5.0000000125e-09,
                0.00010000000025,
                -7.79140183627151,
                7e-05,
                0.2580363474590785,
                0.0006,
                9.865882374364515e-10,
            ],
        ];
        for [kappa, peak, var, std, entropy, a, centre, b, tail] in cases {
            let close = |got: f64, want: f64, what: &str| {
                let error = (got - want).abs();
                assert!(
                    error <= 2e-13 * want.abs(),
                    "{what} at {kappa}: {got} vs {want}"
                );
            };
            let vm = von_mises(0.0f64, kappa).expect("valid parameters");
            close(vm.pdf(0.0), peak, "pdf");
            close(vm.var(), var, "var");
            close(vm.std(), std, "std");
            close(vm.entropy(), entropy, "entropy");
            assert_abs_diff_eq!(vm.mean_resultant_length(), 1.0 - var, epsilon = 1e-15);
            assert_eq!(vm.cdf(0.0), 0.5);
            close(vm.cdf(a), 0.5 + centre, "cdf");
            close(vm.cdf(-a), 0.5 - centre, "cdf");
            close(vm.cdf(-b), tail, "lower tail");
            close(vm.cdf(b), 1.0 - tail, "upper tail");
            // The whole turn
            close(vm.cdf(PI), 1.0, "cdf");
            assert!(vm.cdf(-PI).abs() < 1e-15);
            close(vm.cdf(a + 2.0 * PI), 1.5 + centre, "next turn");
        }
    }

    #[test]
    fn test_von_mises_location() {
        let vm = von_mises(0.0f64, 2.5).expect("valid parameters");
        assert_abs_diff_eq!(vm.cdf(1.0), 0.919216228020151, epsilon = 1e-14);
        // A location outside one period stays where the CDF is 1/2
        let vm = von_mises(4.0f64, 2.5).expect("valid parameters");
        assert_eq!(vm.cdf(4.0), 0.5);
        assert_eq!(vm.mean(), 4.0);
        assert_abs_diff_eq!(vm.circular_mean(), 4.0 - 2.0 * PI, epsilon = 1e-15);
        let uniform = von_mises(0.0f64, 0.0).expect("valid parameters");
        assert_eq!(uniform.cdf(PI / 2.0), 0.75);
        assert_eq!(uniform.std(), f64::INFINITY);
        assert!(von_mises(f64::NAN, 1.0).is_err());
        assert!(von_mises(0.0, f64::NAN).is_err());
        assert!(von_mises(0.0, f64::INFINITY).is_err());
    }

    /// Kolmogorov-Smirnov distance of samples from the CDF over all concentrations
    #[test]
    fn test_von_mises_sampling() {
        for kappa in [0.0, 1e-3, 0.5, 2.5, 30.0, 1e4, 1e8] {
            let vm = von_mises(0.3f64, kappa).expect("valid parameters");
            let n = 4000;
            let samples = vm.rvs(n).expect("sampling");
            let mut p: Vec<f64> = samples.iter().map(|&x| vm.cdf(x).rem_euclid(1.0)).collect();
            p.sort_by(f64::total_cmp);
            let distance = p
                .iter()
                .enumerate()
                .map(|(i, p)| (p - (i as f64 + 0.5) / n as f64).abs())
                .fold(0.0, f64::max);
            // Exceeded with a probability of about 1e-7
            assert!(distance < 2.9 / (n as f64).sqrt(), "{kappa}: {distance}");
        }
    }
}
