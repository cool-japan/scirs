//! Gamma distribution functions
//!
//! This module provides functionality for the Gamma distribution.

use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use crate::traits::{ContinuousCDF, ContinuousDistribution, Distribution as ScirsDist};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::gammainc::{regularized_gamma, standard_density, standard_quantile};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::{Distribution, Gamma as RandGamma};
use statrs::function::gamma::{digamma, ln_gamma};
use std::fmt::Debug;

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + NumCast>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Gamma distribution structure
pub struct Gamma<F: Float + Send + Sync> {
    /// Shape parameter (k or α) - determines the shape of the distribution
    pub shape: F,
    /// Scale parameter (θ) - inverse of the rate parameter (β)
    pub scale: F,
    /// Location parameter - shifts the distribution
    pub loc: F,
    /// Random number generator for this distribution
    rand_distr: RandGamma<f64>,
}

impl<F: Float + NumCast + Debug + Send + Sync + 'static + std::fmt::Display> Gamma<F> {
    /// Create a new gamma distribution with given shape, scale, and location parameters
    ///
    /// # Arguments
    ///
    /// * `shape` - Shape parameter (k or α) > 0
    /// * `scale` - Scale parameter (θ) > 0
    /// * `loc` - Location parameter
    ///
    /// # Returns
    ///
    /// * A new Gamma distribution instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// ```
    pub fn new(shape: F, scale: F, loc: F) -> StatsResult<Self> {
        if shape <= F::zero() {
            return Err(StatsError::DomainError(
                "Shape parameter must be positive".to_string(),
            ));
        }

        if scale <= F::zero() {
            return Err(StatsError::DomainError(
                "Scale parameter must be positive".to_string(),
            ));
        }

        // Convert to f64 for rand_distr
        let shape_f64 = NumCast::from(shape).expect("Failed to convert to f64");
        let scale_f64 = NumCast::from(scale).expect("Failed to convert to f64");

        // rand_distr uses shape and scale parameters directly
        // FIXED: Previous bug passed 1.0/scale_f64 (rate), but rand_distr expects scale
        match RandGamma::new(shape_f64, scale_f64) {
            Ok(rand_distr) => Ok(Gamma {
                shape,
                scale,
                loc,
                rand_distr,
            }),
            Err(_) => Err(StatsError::ComputationError(
                "Failed to create gamma distribution".to_string(),
            )),
        }
    }

    /// Standardized argument `z = (x - loc) / scale` and the shape, in `f64`.
    fn standardize(&self, x: F) -> Option<(f64, f64)> {
        let z: f64 = NumCast::from((x - self.loc) / self.scale)?;
        let shape: f64 = NumCast::from(self.shape)?;
        Some((z, shape))
    }

    /// Calculate the probability density function (PDF) at a given point
    ///
    /// # Arguments
    ///
    /// * `x` - The point at which to evaluate the PDF
    ///
    /// # Returns
    ///
    /// * The value of the PDF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// let pdf_at_one = gamma.pdf(1.0);
    /// assert!((pdf_at_one - 0.36787944117144233).abs() < 1e-15);
    /// ```
    #[inline]
    pub fn pdf(&self, x: F) -> F {
        // PDF = z^(shape-1) e^(-z) / (Gamma(shape) * scale) with
        // z = (x - loc) / scale, evaluated through the shared prefix
        // z^shape e^(-z) / Gamma(shape) (see `incomplete_gamma`), which stays
        // finite and accurate for large shapes (cool-japan/scirs#131 defect
        // class) and keeps the SciPy limits at z = 0.
        let Some((z, shape)) = self.standardize(x) else {
            return F::nan();
        };
        let Some(scale) = <f64 as NumCast>::from(self.scale) else {
            return F::nan();
        };
        F::from(standard_density(shape, z) / scale).unwrap_or_else(F::nan)
    }

    /// Calculate the cumulative distribution function (CDF) at a given point
    ///
    /// # Arguments
    ///
    /// * `x` - The point at which to evaluate the CDF
    ///
    /// # Returns
    ///
    /// * The value of the CDF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// let cdf_at_one = gamma.cdf(1.0);
    /// assert!((cdf_at_one - 0.26424111765711533).abs() < 1e-15);
    /// ```
    #[inline]
    pub fn cdf(&self, x: F) -> F {
        // CDF = P(shape, (x - loc) / scale), the regularized lower incomplete
        // gamma function. No shape-specific shortcuts: the former
        // `1 - exp(-x/scale)` for shape 1 lost ~1e-4 relative accuracy at
        // p = 1e-12.
        let Some((z, shape)) = self.standardize(x) else {
            return F::nan();
        };
        F::from(regularized_gamma(shape, z).0).unwrap_or_else(F::nan)
    }

    /// Survival function `P(X > x) = 1 - CDF(x)`, evaluated directly.
    ///
    /// Computing `1 - cdf(x)` loses every digit once the CDF rounds to 1
    /// (e.g. beyond ~8 standard deviations for a normal), so the upper tail is
    /// computed from its own closed or regularized form instead.
    pub fn sf(&self, x: F) -> F {
        // P(X > x) = Q(shape, (x - loc) / scale), from its continued fraction
        // whenever it is the smaller tail.
        let Some((z, shape)) = self.standardize(x) else {
            return F::nan();
        };
        F::from(regularized_gamma(shape, z).1).unwrap_or_else(F::nan)
    }

    /// Solve for the quantile whose lower / upper tail probabilities are
    /// `p` / `q` (`p + q = 1`; the smaller one must be exact).
    fn quantile_from_tails(&self, p: f64, q: f64) -> StatsResult<F> {
        let shape: f64 = NumCast::from(self.shape).ok_or_else(|| {
            StatsError::ComputationError("shape is not representable as f64".to_string())
        })?;
        let z = standard_quantile(shape, p, q);
        if z.is_nan() {
            // Valid inputs reach here, so NaN means the kernel did not
            // converge: report it instead of returning a non-answer.
            return Err(StatsError::ComputationError(
                "gamma quantile iteration did not converge".to_string(),
            ));
        }
        let z_f: F = F::from(z).ok_or_else(|| {
            StatsError::ComputationError("quantile is not representable".to_string())
        })?;
        Ok(self.loc + self.scale * z_f)
    }

    /// Inverse of the cumulative distribution function (quantile function)
    ///
    /// One algorithm for every shape (see `scirs2_core::numeric::gammainc::standard_quantile`):
    /// a safeguarded Newton iteration on the logarithm of the smaller tail
    /// probability, with a relative stopping rule. Lower quantiles are matched
    /// against `p` and upper quantiles against `1 - p`, which is exact for
    /// `p >= 0.5`, so both tails are resolved to near machine precision.
    ///
    /// Edge cases follow `scipy.stats.gamma.ppf`: `ppf(0) = loc`,
    /// `ppf(1) = inf`, `ppf(nan) = nan`; probabilities outside `[0, 1]` (NaN
    /// in SciPy) are reported as a `DomainError`.
    ///
    /// # Arguments
    ///
    /// * `p` - Probability value (between 0 and 1)
    ///
    /// # Returns
    ///
    /// * The value x such that CDF(x) = p
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// let x = gamma.ppf(0.5).expect("test/example should not fail");
    /// assert!((x - 1.6783469900166607).abs() < 1e-14);
    /// ```
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if p.is_nan() {
            return Ok(F::nan());
        }
        if p < F::zero() || p > F::one() {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }
        if p == F::zero() {
            return Ok(self.loc);
        }
        if p == F::one() {
            return Ok(F::infinity());
        }
        let p_f64: f64 = NumCast::from(p).ok_or_else(|| {
            StatsError::ComputationError("probability is not representable as f64".to_string())
        })?;
        // For p >= 0.5, 1 - p is exact (Sterbenz) and is the solved-for tail.
        self.quantile_from_tails(p_f64, 1.0 - p_f64)
    }

    /// Inverse survival function: the `x` with `sf(x) = q`.
    ///
    /// Solved from `q` directly (not as `ppf(1 - q)`), so upper quantiles for
    /// tiny `q` keep full accuracy. Edge cases mirror [`Gamma::ppf`]:
    /// `isf(0) = inf`, `isf(1) = loc`, `isf(nan) = nan`, and `q` outside
    /// `[0, 1]` is a `DomainError`.
    pub fn isf(&self, q: F) -> StatsResult<F> {
        if q.is_nan() {
            return Ok(F::nan());
        }
        if q < F::zero() || q > F::one() {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }
        if q == F::zero() {
            return Ok(F::infinity());
        }
        if q == F::one() {
            return Ok(self.loc);
        }
        let q_f64: f64 = NumCast::from(q).ok_or_else(|| {
            StatsError::ComputationError("probability is not representable as f64".to_string())
        })?;
        // For q >= 0.5, 1 - q is exact and is the solved-for tail.
        self.quantile_from_tails(1.0 - q_f64, q_f64)
    }

    /// Generate random samples from the distribution as an Array1
    ///
    /// # Arguments
    ///
    /// * `size` - Number of samples to generate
    ///
    /// # Returns
    ///
    /// * Array1 of random samples
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// let samples = gamma.rvs(1000).expect("test/example should not fail");
    /// assert_eq!(samples.len(), 1000);
    /// ```
    #[inline]
    pub fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        let samples = self.rvs_vec(size)?;
        Ok(Array1::from_vec(samples))
    }

    /// Generate random samples from the distribution as a Vec
    ///
    /// # Arguments
    ///
    /// * `size` - Number of samples to generate
    ///
    /// # Returns
    ///
    /// * Vector of random samples
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::gamma::Gamma;
    ///
    /// let gamma = Gamma::new(2.0f64, 1.0, 0.0).expect("test/example should not fail");
    /// let samples = gamma.rvs_vec(1000).expect("test/example should not fail");
    /// assert_eq!(samples.len(), 1000);
    /// ```
    #[inline]
    pub fn rvs_vec(&self, size: usize) -> StatsResult<Vec<F>> {
        // For small sample sizes, use the serial implementation
        if size < 1000 {
            let mut rng = scirs2_core::random::thread_rng();
            let mut samples = Vec::with_capacity(size);

            for _ in 0..size {
                let sample = self.rand_distr.sample(&mut rng);
                samples.push(const_f64::<F>(sample) + self.loc);
            }

            return Ok(samples);
        }

        // For larger sample sizes, use parallel implementation with scirs2-core's parallel module
        use scirs2_core::parallel_ops::parallel_map;

        // Clone distribution parameters for thread safety
        let shape_f64 = NumCast::from(self.shape).expect("Failed to convert to f64");
        let scale_f64 = NumCast::from(self.scale).expect("Failed to convert to f64");
        let loc = self.loc;

        // Create indices for parallelization
        let indices: Vec<usize> = (0..size).collect();

        // Generate samples in parallel
        let samples = parallel_map(&indices, move |_| {
            let mut rng = scirs2_core::random::thread_rng();
            // FIXED: Pass scale_f64 directly, not 1.0/scale_f64 (rate)
            let rand_distr =
                RandGamma::new(shape_f64, scale_f64).expect("test/example should not fail");
            let sample = rand_distr.sample(&mut rng);
            const_f64::<F>(sample) + loc
        });

        Ok(samples)
    }
}

/// Implementation of the Distribution trait for Gamma
impl<F: Float + NumCast + Debug + Send + Sync + 'static + std::fmt::Display> ScirsDist<F>
    for Gamma<F>
{
    fn mean(&self) -> F {
        self.loc + self.shape * self.scale
    }

    fn var(&self) -> F {
        // For Gamma distribution, variance = shape * scale^2
        self.shape * self.scale * self.scale
    }

    fn std(&self) -> F {
        // Standard deviation is sqrt of variance
        self.var().sqrt()
    }

    fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        self.rvs(size)
    }

    fn entropy(&self) -> F {
        // Entropy of Gamma distribution
        // = shape + ln(scale) + ln(Gamma(shape)) + (1-shape)*digamma(shape)
        //
        // `ln(Gamma(shape))` and `digamma(shape)` are now the real functions
        // from statrs rather than `gamma_fn(shape).ln()` (`inf` above shape
        // ~171, same defect class as cool-japan/scirs#131) and a `ln(x) -
        // 1/(2x)` stand-in for digamma that was never more than a rough
        // approximation even for the smaller shapes it claimed to handle.
        let shape_f64: f64 = match NumCast::from(self.shape) {
            Some(value) => value,
            None => return F::nan(),
        };
        let scale_f64: f64 = match NumCast::from(self.scale) {
            Some(value) => value,
            None => return F::nan(),
        };
        if shape_f64.is_nan() {
            return F::nan();
        }

        let entropy = shape_f64
            + scale_f64.ln()
            + ln_gamma(shape_f64)
            + (1.0 - shape_f64) * digamma(shape_f64);

        F::from(entropy).unwrap_or_else(F::nan)
    }
}

/// Implementation of the ContinuousDistribution trait for Gamma
impl<F: Float + NumCast + Debug + Send + Sync + 'static + std::fmt::Display>
    ContinuousDistribution<F> for Gamma<F>
{
    fn pdf(&self, x: F) -> F {
        // Call the implementation from the struct
        Gamma::pdf(self, x)
    }

    fn cdf(&self, x: F) -> F {
        // Call the implementation from the struct
        Gamma::cdf(self, x)
    }

    fn ppf(&self, p: F) -> StatsResult<F> {
        // Call the implementation from the struct
        Gamma::ppf(self, p)
    }
}

impl<F: Float + NumCast + Debug + Send + Sync + 'static + std::fmt::Display> ContinuousCDF<F>
    for Gamma<F>
{
    /// Direct upper tail (see the inherent `sf`), not `1 - cdf`.
    fn sf(&self, x: F) -> F {
        Gamma::sf(self, x)
    }

    /// Direct inverse of the upper tail (see the inherent `isf`).
    fn isf(&self, q: F) -> StatsResult<F> {
        Gamma::isf(self, q)
    }
}

/// Implementation of SampleableDistribution for Gamma
impl<F: Float + NumCast + Debug + Send + Sync + 'static + std::fmt::Display>
    SampleableDistribution<F> for Gamma<F>
{
    fn rvs(&self, size: usize) -> StatsResult<Vec<F>> {
        self.rvs_vec(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{ContinuousDistribution, Distribution as ScirsDist};
    use approx::assert_relative_eq;

    #[test]
    fn test_gamma_creation() {
        // Basic gamma distribution
        let gamma = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");
        assert_eq!(gamma.shape, 2.0);
        assert_eq!(gamma.scale, 1.0);
        assert_eq!(gamma.loc, 0.0);

        // Custom gamma
        let custom = Gamma::new(3.0, 2.0, 1.0).expect("test/example should not fail");
        assert_eq!(custom.shape, 3.0);
        assert_eq!(custom.scale, 2.0);
        assert_eq!(custom.loc, 1.0);

        // Error cases
        assert!(Gamma::<f64>::new(0.0, 1.0, 0.0).is_err());
        assert!(Gamma::<f64>::new(-1.0, 1.0, 0.0).is_err());
        assert!(Gamma::<f64>::new(1.0, 0.0, 0.0).is_err());
        assert!(Gamma::<f64>::new(1.0, -1.0, 0.0).is_err());
    }

    #[test]
    fn test_gamma_pdf() {
        // Exponential distribution (gamma with shape=1)
        let exp = Gamma::new(1.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(exp.pdf(0.0), 1.0, epsilon = 1e-6);
        assert_relative_eq!(exp.pdf(1.0), 0.36787944, epsilon = 1e-6);

        // Gamma(2,1) - chi-square with 4 degrees of freedom
        let gamma2 = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(gamma2.pdf(0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(gamma2.pdf(1.0), 0.36787944, epsilon = 1e-6);
        assert_relative_eq!(gamma2.pdf(2.0), 0.27067057, epsilon = 1e-6);

        // Shifted gamma
        let shifted = Gamma::new(2.0, 1.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(shifted.pdf(1.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(shifted.pdf(2.0), 0.36787944, epsilon = 1e-6);
    }

    #[test]
    fn test_gamma_cdf() {
        // Exponential distribution (gamma with shape=1)
        let exp = Gamma::new(1.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(exp.cdf(0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(exp.cdf(1.0), 0.63212056, epsilon = 1e-6);
        assert_relative_eq!(exp.cdf(2.0), 0.86466472, epsilon = 1e-6);

        // Gamma(2,1)
        let gamma2 = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(gamma2.cdf(0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(gamma2.cdf(1.0), 0.26424112, epsilon = 1e-6);
        assert_relative_eq!(gamma2.cdf(2.0), 0.59399415, epsilon = 1e-6);

        // Shifted gamma
        let shifted = Gamma::new(2.0, 1.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(shifted.cdf(1.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(shifted.cdf(2.0), 0.26424112, epsilon = 1e-6);
    }

    #[test]
    fn test_gamma_ppf() {
        // References: scipy.stats.gamma.ppf (SciPy 1.17.0). The Gamma(2, 1)
        // median used to be a hard-coded 1.678346 (mpmath:
        // 1.6783469900166606534...)
        // and every other shape-2 quantile came from a formula that is not
        // the Gamma(2) quantile at all.
        let exp = Gamma::new(1.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(
            exp.ppf(0.5).expect("test/example should not fail"),
            0.6931471805599453,
            max_relative = 1e-14
        );
        assert_relative_eq!(
            exp.ppf(0.95).expect("test/example should not fail"),
            2.99573227355399,
            max_relative = 1e-14
        );

        // Gamma(2,1)
        let gamma2 = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");
        assert_relative_eq!(
            gamma2.ppf(0.5).expect("test/example should not fail"),
            1.6783469900166607,
            max_relative = 1e-14
        );
        assert_relative_eq!(
            gamma2.ppf(0.9).expect("test/example should not fail"),
            3.889720169867429,
            max_relative = 1e-14
        );

        // Shifted gamma
        let shifted = Gamma::new(2.0, 1.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(
            shifted.ppf(0.5).expect("test/example should not fail"),
            2.678346990016661,
            max_relative = 1e-14
        );

        // Error cases
        assert!(exp.ppf(-0.1).is_err());
        assert!(exp.ppf(1.1).is_err());
    }

    #[test]
    fn test_gamma_rvs() {
        let gamma = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");

        // Generate samples using Vec method
        let samples_vec = gamma.rvs_vec(1000).expect("test/example should not fail");
        assert_eq!(samples_vec.len(), 1000);

        // Generate samples using Array1 method
        let samples_array = gamma.rvs(1000).expect("test/example should not fail");
        assert_eq!(samples_array.len(), 1000);

        // Basic statistical checks
        let sum: f64 = samples_vec.iter().sum();
        let mean = sum / 1000.0;

        // For Gamma(2,1), mean should be shape*scale = 2
        assert!((mean - 2.0).abs() < 0.2);

        // Variance check - for Gamma, variance = shape*scale^2 = 2
        let variance: f64 = samples_vec
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / 1000.0;

        assert!((variance - 2.0).abs() < 0.5);

        // Check all samples are non-negative
        for &sample in &samples_vec {
            assert!(sample >= 0.0);
        }
    }

    #[test]
    fn test_gamma_distribution_trait() {
        let gamma = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");

        // Test Distribution trait methods
        assert_relative_eq!(gamma.mean(), 2.0, epsilon = 1e-10);
        assert_relative_eq!(gamma.var(), 2.0, epsilon = 1e-10);
        assert_relative_eq!(gamma.std(), 1.414213, epsilon = 1e-6);

        // Check that rvs returns correct size and type
        let samples = gamma.rvs(100).expect("test/example should not fail");
        assert_eq!(samples.len(), 100);

        // Entropy should be a reasonable value
        let entropy = gamma.entropy();
        assert!(entropy > 0.0);
    }

    #[test]
    fn test_gamma_continuous_distribution_trait() {
        let gamma = Gamma::new(2.0, 1.0, 0.0).expect("test/example should not fail");

        // Test as a ContinuousDistribution
        let dist: &dyn ContinuousDistribution<f64> = &gamma;

        // Check PDF
        assert_relative_eq!(dist.pdf(1.0), 0.36787944, epsilon = 1e-6);

        // Check CDF
        assert_relative_eq!(dist.cdf(1.0), 0.26424112, epsilon = 1e-6);

        // Check PPF (scipy.stats.gamma.ppf(0.5, 2))
        assert_relative_eq!(
            dist.ppf(0.5).expect("test/example should not fail"),
            1.6783469900166607,
            max_relative = 1e-14
        );

        // Check derived methods using concrete type
        assert_relative_eq!(gamma.sf(1.0), 1.0 - 0.26424112, epsilon = 1e-6);

        // Hazard function should be positive
        assert!(gamma.hazard(1.0) > 0.0);

        // Cumulative hazard function
        assert!(gamma.cumhazard(1.0) > 0.0);
    }

    /// Regression test for the numerical-stability defect class of
    /// cool-japan/scirs#131. `pdf`/`cdf` used to divide by (or take the log
    /// of) a direct `gamma_fn(shape)`, which overflows to `inf` above ~171:
    /// the density silently became 0 for every x with `shape >= 172` and the
    /// CDF likewise via `lower_incomplete_gamma_regularized`. Reference
    /// values computed independently with mpmath at 50 digits, NOT derived
    /// from this crate.
    #[test]
    fn test_gamma_pdf_matches_reference_values_including_large_shape() {
        let cases: &[(f64, f64, f64, f64)] = &[
            (1.0, 2.0, 1.0, 0.36787944117144232),
            (5.0, 3.0, 2.0, 0.12825781034984187),
            (180.0, 200.0, 1.0, 0.010724156141534887),
            (200.0, 200.0, 1.0, 0.028197727685920822),
            (300.0, 300.0, 1.0, 0.023026546149187352),
            (1000.0, 1000.0, 1.0, 0.0126146113487215),
            (0.5, 0.5, 1.0, 0.4839414490382867),
        ];

        for &(x, shape, scale, expected) in cases {
            let dist = Gamma::new(shape, scale, 0.0).expect("test/example should not fail");
            let pdf = dist.pdf(x);
            assert!(
                pdf.is_finite() && pdf > 0.0,
                "pdf({x}) for shape = {shape} is {pdf}"
            );
            let relative = ((pdf - expected) / expected).abs();
            assert!(
                relative < 1e-9,
                "pdf({x}) for shape = {shape}: got {pdf:e}, want {expected:e} (relative {relative:e})"
            );
        }
    }

    #[test]
    fn test_gamma_cdf_matches_reference_values_including_large_shape() {
        let cases: &[(f64, f64, f64, f64)] = &[
            (1.0, 2.0, 1.0, 0.26424111765711536),
            (5.0, 3.0, 2.0, 0.45618688411667048),
            (180.0, 200.0, 1.0, 0.074858034984159582),
            (200.0, 200.0, 1.0, 0.50940341800723633),
            (300.0, 300.0, 1.0, 0.5076777888862635),
            (1000.0, 1000.0, 1.0, 0.50420524418021551),
        ];

        for &(x, shape, scale, expected) in cases {
            let dist = Gamma::new(shape, scale, 0.0).expect("test/example should not fail");
            let cdf = dist.cdf(x);
            assert!(
                cdf.is_finite() && (0.0..=1.0).contains(&cdf),
                "cdf({x}) for shape = {shape} is {cdf}"
            );
            let relative = ((cdf - expected) / expected).abs();
            assert!(
                relative < 1e-9,
                "cdf({x}) for shape = {shape}: got {cdf:e}, want {expected:e} (relative {relative:e})"
            );
        }
    }

    /// `entropy` used `gamma_fn(shape).ln()` (`inf` above shape ~171) and a
    /// crude `ln(x) - 1/(2x)` digamma stand-in. References:
    /// `shape + ln(scale) + ln Gamma(shape) + (1-shape)*psi(shape)` in mpmath.
    #[test]
    fn test_gamma_entropy_matches_reference_values_including_large_shape() {
        let cases: &[(f64, f64, f64)] = &[
            (2.0, 1.0, 1.5772156649015329),
            (3.0, 2.0, 2.5407256909229563),
            (200.0, 1.0, 4.0664284650950253),
            (300.0, 1.0, 4.2697177330852444),
            (1000.0, 1.0, 4.8724827560179718),
            (0.5, 1.0, 0.090609929913988347),
        ];

        for &(shape, scale, expected) in cases {
            let dist = Gamma::new(shape, scale, 0.0).expect("test/example should not fail");
            let entropy = ScirsDist::entropy(&dist);
            assert!(
                entropy.is_finite(),
                "entropy for shape = {shape} is not finite: {entropy}"
            );
            let relative = ((entropy - expected) / expected).abs();
            assert!(
                relative < 1e-9,
                "entropy for shape = {shape}: got {entropy}, want {expected} (relative {relative:e})"
            );
        }
    }

    #[test]
    fn test_gamma_mean_includes_location() {
        let gamma = Gamma::new(3.0, 2.0, 10.0).expect("valid parameters");
        assert_eq!(ScirsDist::mean(&gamma), 16.0);
    }
}
