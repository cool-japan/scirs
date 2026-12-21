//! Chi-square distribution functions
//!
//! This module provides functionality for the Chi-square distribution.

use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use crate::traits::{ContinuousCDF, ContinuousDistribution, Distribution as ScirsDist};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::gammainc::{chi2_cdf, chi2_isf, chi2_ppf, chi2_sf};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::prelude::*;
use scirs2_core::random::{ChiSquared as RandChiSquared, Distribution};
use statrs::function::gamma::{digamma, ln_gamma};
use std::f64::consts::PI;

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + NumCast>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Chi-square distribution structure
pub struct ChiSquare<F: Float + Send + Sync> {
    /// Degrees of freedom
    pub df: F,
    /// Location parameter
    pub loc: F,
    /// Scale parameter
    pub scale: F,
    /// Random number generator for this distribution
    rand_distr: RandChiSquared<f64>,
}

impl<F: Float + NumCast + Send + Sync + 'static + std::fmt::Display> ChiSquare<F> {
    /// Create a new Chi-square distribution with given degrees of freedom, location, and scale
    ///
    /// # Arguments
    ///
    /// * `df` - Degrees of freedom (> 0)
    /// * `loc` - Location parameter (default: 0)
    /// * `scale` - Scale parameter (default: 1, must be > 0)
    ///
    /// # Returns
    ///
    /// * A new ChiSquare distribution instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::chi_square::ChiSquare;
    ///
    /// // Chi-square distribution with 2 degrees of freedom
    /// let chi2 = ChiSquare::new(2.0f64, 0.0, 1.0).expect("test/example should not fail");
    /// ```
    pub fn new(df: F, loc: F, scale: F) -> StatsResult<Self> {
        if df <= F::zero() {
            return Err(StatsError::DomainError(
                "Degrees of freedom must be positive".to_string(),
            ));
        }

        if scale <= F::zero() {
            return Err(StatsError::DomainError(
                "Scale parameter must be positive".to_string(),
            ));
        }

        // Convert to f64 for rand_distr
        let df_f64 = NumCast::from(df).expect("Failed to convert to f64");

        match RandChiSquared::new(df_f64) {
            Ok(rand_distr) => Ok(ChiSquare {
                df,
                loc,
                scale,
                rand_distr,
            }),
            Err(_) => Err(StatsError::ComputationError(
                "Failed to create Chi-square distribution".to_string(),
            )),
        }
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
    /// use scirs2_stats::distributions::chi_square::ChiSquare;
    ///
    /// let chi2 = ChiSquare::new(2.0f64, 0.0, 1.0).expect("test/example should not fail");
    /// let pdf_at_one = chi2.pdf(1.0);
    /// assert!((pdf_at_one - 0.303).abs() < 1e-3);
    /// ```
    #[inline]
    pub fn pdf(&self, x: F) -> F {
        // Standardize the variable
        let x_std = (x - self.loc) / self.scale;

        if x_std < F::zero() || x_std == F::infinity() {
            return F::zero();
        }
        // The right-hand limit depends on the exponent df/2 - 1 at the origin.
        if x_std == F::zero() {
            let two = const_f64::<F>(2.0);
            return if self.df < two {
                F::infinity()
            } else if self.df == two {
                const_f64::<F>(0.5) / self.scale
            } else {
                F::zero()
            };
        }

        // Calculate PDF using the formula:
        // PDF = (1 / (2^(k/2) * Gamma(k/2))) * x^(k/2 - 1) * exp(-x/2)
        // where k is the degrees of freedom, evaluated in log space:
        // ln PDF = (k/2 - 1)*ln(x) - x/2 - (k/2)*ln(2) - ln Gamma(k/2) - ln(scale)
        //
        // Every factor of the direct form overflows on ordinary inputs: the
        // Lanczos `gamma_function(k/2)` becomes `inf` for k >= 284 (making the
        // normalization 0, so the density silently vanished for every x),
        // `2^(k/2)` overflows for k >= 2048, and `x^(k/2 - 1)` overflows long
        // before that, leaving `inf * 0 = NaN`. Same defect class as
        // cool-japan/scirs#131.
        let half = const_f64::<F>(0.5);
        let one = F::one();
        let two = const_f64::<F>(2.0);

        let df_half = self.df * half;

        // `x_std > 0` here, so `ln` is finite; for k = 2 the first term is
        // exactly `0 * ln(x) = 0`, reproducing the exponential density.
        let ln_pdf = (df_half - one) * x_std.ln()
            - x_std * half
            - df_half * two.ln()
            - ln_gamma_chi(df_half)
            - self.scale.ln();

        ln_pdf.exp()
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
    /// use scirs2_stats::distributions::chi_square::ChiSquare;
    ///
    /// let chi2 = ChiSquare::new(2.0f64, 0.0, 1.0).expect("test/example should not fail");
    /// let cdf_at_two = chi2.cdf(2.0);
    /// assert!((cdf_at_two - 0.632).abs() < 1e-3);
    /// ```
    #[inline]
    pub fn cdf(&self, x: F) -> F {
        self.tail(x, chi2_cdf)
    }

    /// Survival function computed directly from the upper incomplete gamma tail.
    pub fn sf(&self, x: F) -> F {
        self.tail(x, chi2_sf)
    }

    fn tail(&self, x: F, evaluate: fn(f64, f64) -> f64) -> F {
        let (Some(z), Some(df)) = (
            <f64 as NumCast>::from((x - self.loc) / self.scale),
            <f64 as NumCast>::from(self.df),
        ) else {
            return F::nan();
        };
        F::from(evaluate(z, df)).unwrap_or_else(F::nan)
    }

    // Invert the requested tail directly, including probabilities too small
    // to survive a subtraction from one.
    fn quantile(&self, p: F, invert: fn(f64, f64) -> f64) -> StatsResult<F> {
        if p.is_nan() {
            return Ok(F::nan());
        }
        let p = <f64 as NumCast>::from(p).ok_or_else(|| {
            StatsError::ComputationError("Probability is not representable as f64".to_string())
        })?;
        let df = <f64 as NumCast>::from(self.df).ok_or_else(|| {
            StatsError::ComputationError(
                "Degrees of freedom are not representable as f64".to_string(),
            )
        })?;
        let z = invert(p, df);
        if z.is_nan() {
            return Err(StatsError::ComputationError(
                "Chi-square quantile did not converge".to_string(),
            ));
        }
        let z = F::from(z).ok_or_else(|| {
            StatsError::ComputationError("Chi-square quantile is not representable".to_string())
        })?;
        Ok(self.loc + self.scale * z)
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
    /// use scirs2_stats::distributions::chi_square::ChiSquare;
    ///
    /// let chi2 = ChiSquare::new(2.0f64, 0.0, 1.0).expect("test/example should not fail");
    /// let samples = chi2.rvs(1000).expect("test/example should not fail");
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
    /// use scirs2_stats::distributions::chi_square::ChiSquare;
    ///
    /// let chi2 = ChiSquare::new(2.0f64, 0.0, 1.0).expect("test/example should not fail");
    /// let samples = chi2.rvs_vec(1000).expect("test/example should not fail");
    /// assert_eq!(samples.len(), 1000);
    /// ```
    #[inline]
    pub fn rvs_vec(&self, size: usize) -> StatsResult<Vec<F>> {
        // For small sample sizes, use the serial implementation
        if size < 1000 {
            let mut rng = thread_rng();
            return Ok(self.rvs_vec_serial(size, &mut rng));
        }

        // For larger sample sizes, use parallel implementation with scirs2-core's parallel module
        use scirs2_core::parallel_ops::parallel_map;

        // Clone distribution parameters for thread safety
        let df_f64 = NumCast::from(self.df).expect("Failed to convert to f64");
        let loc = self.loc;
        let scale = self.scale;

        // Create indices for parallelization
        let indices: Vec<usize> = (0..size).collect();

        // Generate samples in parallel
        let samples = parallel_map(&indices, move |_| {
            let mut rng = thread_rng();
            let rand_distr = RandChiSquared::new(df_f64).expect("test/example should not fail");
            let sample = rand_distr.sample(&mut rng);
            const_f64::<F>(sample) * scale + loc
        });

        Ok(samples)
    }

    /// Like [`rvs_vec`](Self::rvs_vec), but seeds the RNG deterministically
    /// and always uses the serial path, instead of drawing from the
    /// thread-local RNG (and, at `size >= 1000`, splitting across worker
    /// threads each with their own thread-local RNG).
    ///
    /// `rvs_vec`'s randomness means sample statistics vary from run to run;
    /// use this when reproducibility matters (tests, debugging a reported
    /// sampling issue).
    #[allow(dead_code)]
    pub fn rvs_vec_with_seed(&self, size: usize, seed: u64) -> Vec<F> {
        let mut rng = scirs2_core::random::rngs::StdRng::seed_from_u64(seed);
        self.rvs_vec_serial(size, &mut rng)
    }

    fn rvs_vec_serial<R: scirs2_core::Rng>(&self, size: usize, rng: &mut R) -> Vec<F> {
        let mut samples = Vec::with_capacity(size);
        for _ in 0..size {
            // Generate a standard chi-square random variable
            let std_sample = self.rand_distr.sample(rng);
            // Scale and shift according to loc and scale parameters
            let sample = const_f64::<F>(std_sample) * self.scale + self.loc;
            samples.push(sample);
        }
        samples
    }
}

/// Log-gamma function for chi-square internal use
#[inline]
#[allow(dead_code)]
fn ln_gamma_chi<F: Float>(x: F) -> F {
    let one = F::one();
    let half = const_f64::<F>(0.5);
    let pi = const_f64::<F>(PI);

    if x < half {
        let sin_val = (pi * x).sin();
        if sin_val.abs() < const_f64::<F>(1e-300) {
            return F::infinity();
        }
        return pi.ln() - sin_val.abs().ln() - ln_gamma_chi(one - x);
    }

    let g = const_f64::<F>(7.0);
    let coefficients: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];

    let xx = x - one;
    let mut sum = const_f64::<F>(coefficients[0]);
    for (i, &c) in coefficients.iter().enumerate().skip(1) {
        sum = sum + const_f64::<F>(c) / (xx + const_f64::<F>(i as f64));
    }

    let t = xx + g + half;
    half * (const_f64::<F>(2.0) * pi).ln() + (xx + half) * t.ln() - t + sum.ln()
}

/// Approximation of the gamma function for floating point types
///
/// Only usable for small arguments: the recurrence below reaches the f64
/// overflow threshold at x ~ 171 (and this Lanczos form already returns `inf`
/// above ~142). Anything that may see a large `df/2` must use
/// [`ln_gamma_chi`] and stay in log space -- see the note on `pdf`.
#[inline]
#[allow(dead_code)]
fn gamma_function<F: Float>(x: F) -> F {
    if x == F::one() {
        return F::one();
    }

    if x == const_f64::<F>(0.5) {
        return const_f64::<F>(PI).sqrt();
    }

    // For integers and half-integers, use recurrence relation
    if x > F::one() {
        return (x - F::one()) * gamma_function(x - F::one());
    }

    // Use Lanczos approximation for other values
    let p = [
        const_f64::<F>(676.5203681218851),
        const_f64::<F>(-1259.1392167224028),
        const_f64::<F>(771.323_428_777_653_1),
        const_f64::<F>(-176.615_029_162_140_6),
        const_f64::<F>(12.507343278686905),
        const_f64::<F>(-0.13857109526572012),
        const_f64::<F>(9.984_369_578_019_572e-6),
        const_f64::<F>(1.5056327351493116e-7),
    ];

    let x_adj = x - F::one();
    let t = x_adj + const_f64::<F>(7.5);

    let mut sum = F::zero();
    for (i, &coef) in p.iter().enumerate() {
        sum = sum + coef / (x_adj + const_f64::<F>((i + 1) as f64));
    }

    let pi = const_f64::<F>(PI);
    let sqrt_2pi = (const_f64::<F>(2.0) * pi).sqrt();

    sqrt_2pi * sum * t.powf(x_adj + const_f64::<F>(0.5)) * (-t).exp()
}

/// Implementation of Distribution trait for ChiSquare
impl<F: Float + NumCast + Send + Sync + 'static + std::fmt::Display> ScirsDist<F> for ChiSquare<F> {
    fn mean(&self) -> F {
        // Mean of chi-square is degrees of freedom * scale + loc
        self.df * self.scale + self.loc
    }

    fn var(&self) -> F {
        // Variance of chi-square is 2 * degrees of freedom * scale^2
        const_f64::<F>(2.0) * self.df * self.scale * self.scale
    }

    fn std(&self) -> F {
        // Standard deviation is sqrt(var)
        self.var().sqrt()
    }

    fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        self.rvs(size)
    }

    fn entropy(&self) -> F {
        // Entropy of chi-square distribution with df = k
        // is k/2 + ln(2*Gamma(k/2)) + (1-k/2)*digamma(k/2)
        //
        // Evaluated through log-gamma and a real digamma. The previous version
        // formed `ln(2 * gamma_function(k/2))` from the Lanczos *gamma*
        // approximation, which overflows to `inf` for k >= 284 and made the
        // entropy `+inf` (same defect class as cool-japan/scirs#131); it also
        // replaced the digamma by `ln(x) - 1/(2x)` (off by ~1/(12x^2)) and
        // special-cased k = 2 to `1 + euler_gamma`, which is not this
        // distribution's entropy (that is `1 + ln(2)`).
        let df_f64: f64 = match NumCast::from(self.df) {
            Some(value) => value,
            None => return F::nan(),
        };
        let scale_f64: f64 = match NumCast::from(self.scale) {
            Some(value) => value,
            None => return F::nan(),
        };

        if df_f64.is_nan() || df_f64 <= 0.0 {
            return F::nan();
        }

        let k_half = df_f64 / 2.0;
        let entropy = k_half
            + std::f64::consts::LN_2
            + ln_gamma(k_half)
            + (1.0 - k_half) * digamma(k_half)
            + scale_f64.ln();

        F::from(entropy).unwrap_or_else(F::nan)
    }
}

/// Implementation of ContinuousDistribution trait for ChiSquare
impl<F: Float + NumCast + Send + Sync + 'static + std::fmt::Display> ContinuousDistribution<F>
    for ChiSquare<F>
{
    fn pdf(&self, x: F) -> F {
        // Call the implementation from the struct
        ChiSquare::pdf(self, x)
    }

    fn cdf(&self, x: F) -> F {
        // Call the implementation from the struct
        ChiSquare::cdf(self, x)
    }

    fn ppf(&self, p: F) -> StatsResult<F> {
        if p < F::zero() || p > F::one() {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }

        self.quantile(p, chi2_ppf)
    }
}

impl<F: Float + NumCast + Send + Sync + 'static + std::fmt::Display> ContinuousCDF<F>
    for ChiSquare<F>
{
    /// Direct upper tail (see the inherent `sf`), not `1 - cdf`.
    fn sf(&self, x: F) -> F {
        ChiSquare::sf(self, x)
    }

    fn isf(&self, q: F) -> StatsResult<F> {
        if q < F::zero() || q > F::one() {
            return Err(StatsError::InvalidArgument(
                "Probability must be in [0, 1]".to_string(),
            ));
        }
        self.quantile(q, chi2_isf)
    }
}

/// Implementation of SampleableDistribution for ChiSquare
impl<F: Float + NumCast + Send + Sync + 'static + std::fmt::Display> SampleableDistribution<F>
    for ChiSquare<F>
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
    fn test_chi_square_creation() {
        // Chi-square with 2 degrees of freedom
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");
        assert_eq!(chi2.df, 2.0);
        assert_eq!(chi2.loc, 0.0);
        assert_eq!(chi2.scale, 1.0);

        // Custom chi-square
        let custom = ChiSquare::new(5.0, 1.0, 2.0).expect("test/example should not fail");
        assert_eq!(custom.df, 5.0);
        assert_eq!(custom.loc, 1.0);
        assert_eq!(custom.scale, 2.0);

        // Error cases
        assert!(ChiSquare::<f64>::new(0.0, 0.0, 1.0).is_err());
        assert!(ChiSquare::<f64>::new(-1.0, 0.0, 1.0).is_err());
        assert!(ChiSquare::<f64>::new(5.0, 0.0, 0.0).is_err());
        assert!(ChiSquare::<f64>::new(5.0, 0.0, -1.0).is_err());
    }

    #[test]
    fn test_chi_square_pdf() {
        // Chi-square with 2 degrees of freedom
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // PDF at x = 0 should be 0.5 for 2 df
        let pdf_at_zero = chi2.pdf(0.0);
        assert_eq!(pdf_at_zero, 0.5);
        let shifted = ChiSquare::new(2.0_f64, -1.0, 2.0).expect("valid parameters");
        assert_eq!(shifted.pdf(-1.0), 0.25);
        assert_eq!(shifted.pdf(-2.0), 0.0);
        for (df, expected) in [(1.0, f64::INFINITY), (3.0, 0.0)] {
            let dist = ChiSquare::new(df, 0.0, 1.0).expect("valid parameters");
            assert_eq!(dist.pdf(0.0), expected);
        }

        // PDF at x = 1
        let pdf_at_one = chi2.pdf(1.0);
        assert_relative_eq!(pdf_at_one, 0.303, epsilon = 1e-3);

        // PDF at x = 2
        let pdf_at_two = chi2.pdf(2.0);
        assert_relative_eq!(pdf_at_two, 0.184, epsilon = 1e-3);

        // Chi-square with 5 degrees of freedom
        let chi5 = ChiSquare::new(5.0, 0.0, 1.0).expect("test/example should not fail");

        // PDF at x = 5 (mode of chi-square df=5 is at x=3)
        let pdf_at_five = chi5.pdf(5.0);
        assert_relative_eq!(pdf_at_five, 0.122, epsilon = 1e-3);
    }

    #[test]
    fn test_chi_square_cdf() {
        // Chi-square with 1 degree of freedom
        let chi1 = ChiSquare::new(1.0, 0.0, 1.0).expect("test/example should not fail");

        // CDF at x = 0
        let cdf_at_zero = chi1.cdf(0.0);
        assert_eq!(cdf_at_zero, 0.0);

        // Chi-square(1) is the square of a standard normal variate.
        assert_relative_eq!(chi1.cdf(4.0), 0.9544997361036415, epsilon = 1e-13);

        // Chi-square with 2 degrees of freedom
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // CDF at x = 2 for 2 df
        let cdf_at_two = chi2.cdf(2.0);
        assert_relative_eq!(cdf_at_two, 0.632, epsilon = 1e-3);

        // Chi-square with 5 degrees of freedom
        let chi5 = ChiSquare::new(5.0, 0.0, 1.0).expect("test/example should not fail");

        // scipy: chi2.cdf(5, df=5) ≈ 0.58374
        let cdf_at_five = chi5.cdf(5.0);
        assert_relative_eq!(cdf_at_five, 0.58374, epsilon = 1e-3);
    }

    #[test]
    fn test_chi_square_ppf() {
        // Chi-square with 1 degree of freedom
        let chi1 = ChiSquare::new(1.0, 0.0, 1.0).expect("test/example should not fail");

        // Test PPF at 95th percentile (critical value for chi-square df=1)
        let p95 = chi1.ppf(0.95).expect("test/example should not fail");
        assert_relative_eq!(p95, 3.841458820694124, epsilon = 1e-12);

        // Chi-square with 2 degrees of freedom (exponential)
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // Test PPF at 95th percentile for df=2
        let p95_2 = chi2.ppf(0.95).expect("test/example should not fail");
        assert_relative_eq!(p95_2, 5.991, epsilon = 1e-3);
    }

    #[test]
    fn test_chi_square_quantiles_and_round_trips() -> StatsResult<()> {
        // scipy.stats.chi2.ppf(p, df) at interior and near-critical probabilities.
        for (df, p, expected) in [
            (1.0_f64, 0.5, 0.454936423119572),
            (1.0, 0.9505, 3.8583155809944274),
            (2.0005, 0.95, 5.992432907041089),
            (5.0, 0.95, 11.070497693516351),
            (7.5, 0.999, 25.230054920678604),
        ] {
            let dist = ChiSquare::new(df, -1.25, 2.0)?;
            let x = dist.ppf(p)?;
            assert_relative_eq!(x, -1.25 + 2.0 * expected, epsilon = 1e-11);
            assert_relative_eq!(dist.cdf(x), p, epsilon = 1e-13);
            assert_relative_eq!(dist.sf(x), 1.0 - p, epsilon = 1e-13);
        }
        Ok(())
    }

    #[test]
    fn test_chi_square_small_tails_and_endpoints() -> StatsResult<()> {
        // For df=2 the survival function is exp(-x/2).
        let dist = ChiSquare::new(2.0_f64, 0.0, 1.0)?;
        let p = 1e-30_f64;
        assert_relative_eq!(
            dist.ppf(p)?,
            -2.0 * (-p).ln_1p(),
            max_relative = 1e-12,
            epsilon = 0.0
        );
        assert_relative_eq!(dist.isf(p)?, -2.0 * p.ln(), epsilon = 1e-11);
        assert_eq!(dist.ppf(0.0)?, 0.0);
        assert_eq!(dist.ppf(1.0)?, f64::INFINITY);
        assert_eq!(dist.isf(0.0)?, f64::INFINITY);
        assert_eq!(dist.isf(1.0)?, 0.0);
        assert!(dist.ppf(-0.01).is_err());
        assert!(dist.isf(1.01).is_err());
        Ok(())
    }

    #[test]
    fn test_chi_square_rvs() {
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // Deterministic seed so the sample mean's distance from df=2.0 is
        // reproducible rather than occasionally exceeding tolerance by pure
        // statistical variability (see rvs_vec_with_seed).
        let samples_vec = chi2.rvs_vec_with_seed(1000, 42);
        assert_eq!(samples_vec.len(), 1000);

        // Generate samples using Array1 method
        let samples_array = chi2.rvs(1000).expect("test/example should not fail");
        assert_eq!(samples_array.len(), 1000);

        // Basic statistical checks
        let sum: f64 = samples_vec.iter().sum();
        let mean = sum / 1000.0;

        // Mean should be close to df (2.0 in this case)
        assert!((mean - 2.0).abs() < 0.2);
    }

    #[test]
    fn test_chi_square_distribution_trait() {
        // Chi-square with 2 degrees of freedom
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // Check mean and variance
        assert_relative_eq!(chi2.mean(), 2.0, epsilon = 1e-10);
        assert_relative_eq!(chi2.var(), 4.0, epsilon = 1e-10);
        assert_relative_eq!(chi2.std(), 2.0, epsilon = 1e-10);

        // Check that entropy returns a reasonable value
        let entropy = chi2.entropy();
        assert!(entropy > 0.0);

        // Chi-square with 5 degrees of freedom and scale 2
        let chi5_scale2 = ChiSquare::new(5.0, 0.0, 2.0).expect("test/example should not fail");
        assert_relative_eq!(chi5_scale2.mean(), 10.0, epsilon = 1e-10); // df * scale = 5 * 2
        assert_relative_eq!(chi5_scale2.var(), 40.0, epsilon = 1e-10); // 2 * df * scale^2 = 2 * 5 * 2^2
    }

    #[test]
    fn test_chi_square_continuous_distribution_trait() {
        // Chi-square with 2 degrees of freedom
        let chi2 = ChiSquare::new(2.0, 0.0, 1.0).expect("test/example should not fail");

        // Test as a ContinuousDistribution
        let dist: &dyn ContinuousDistribution<f64> = &chi2;

        // Check PDF
        assert_relative_eq!(dist.pdf(1.0), 0.303, epsilon = 1e-3);

        // Check CDF
        assert_relative_eq!(dist.cdf(2.0), 0.632, epsilon = 1e-3);

        // Check PPF
        assert_relative_eq!(
            dist.ppf(0.95).expect("test/example should not fail"),
            5.991,
            epsilon = 1e-3
        );

        // Check derived methods using concrete type
        assert_relative_eq!(chi2.sf(2.0), 1.0 - 0.632, epsilon = 1e-3);
        assert!(chi2.hazard(2.0) > 0.0);
        assert!(chi2.cumhazard(2.0) > 0.0);

        // Check that isf and ppf are consistent
        assert_relative_eq!(
            chi2.isf(0.95).expect("test/example should not fail"),
            dist.ppf(0.05).expect("test/example should not fail"),
            epsilon = 1e-3
        );
    }

    #[test]
    fn test_gamma_function() {
        // Check known values
        assert_relative_eq!(gamma_function(1.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(gamma_function(0.5), 1.772453850905516, epsilon = 1e-6);
        assert_relative_eq!(gamma_function(5.0), 24.0, epsilon = 1e-10);
    }

    /// Regression test for the numerical-stability defect class of
    /// cool-japan/scirs#131. The density used to be assembled as
    /// `x^(k/2-1) * exp(-x/2) / (2^(k/2) * gamma_function(k/2))`, and the
    /// Lanczos `gamma_function` overflows to `inf` for k >= 284: the
    /// normalization collapsed to 0 and the density silently returned 0 for
    /// *every* x. Reference values computed independently with mpmath at 50
    /// digits, NOT derived from this crate.
    #[test]
    fn test_chi_square_pdf_matches_reference_values_including_large_df() {
        let cases: &[(f64, f64, f64)] = &[
            (1.0, 1.0, 0.24197072451914335),
            (2.0, 2.0, 0.18393972058572116),
            (5.0, 3.0, 0.073224912809632436),
            (283.0, 283.0, 0.016758922106072065),
            (300.0, 300.0, 0.016277704728418276),
            (280.0, 300.0, 0.012303189182262703),
            (1000.0, 1000.0, 0.0089191339347558895),
            (2500.0, 2500.0, 0.0056415197216338222),
            (10.0, 300.0, 1.2394416585465248e-159),
        ];

        for &(x, df, expected) in cases {
            let dist = ChiSquare::new(df, 0.0, 1.0).expect("test/example should not fail");
            let pdf = dist.pdf(x);
            assert!(pdf.is_finite(), "pdf({x}) for df = {df} is {pdf}");
            assert!(pdf > 0.0, "pdf({x}) for df = {df} vanished: {pdf}");
            let relative = ((pdf - expected) / expected).abs();
            assert!(
                relative < 1e-10,
                "pdf({x}) for df = {df}: got {pdf:e}, want {expected:e} (relative {relative:e})"
            );
        }

        // Outside the support and with a location/scale shift.
        let shifted = ChiSquare::new(300.0, 5.0, 2.0).expect("test/example should not fail");
        assert_eq!(shifted.pdf(5.0), 0.0);
        let standard = ChiSquare::new(300.0, 0.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(
            shifted.pdf(5.0 + 2.0 * 300.0),
            standard.pdf(300.0) / 2.0,
            epsilon = 1e-14
        );
    }

    /// `entropy` used to be `k/2 + ln(2*gamma_function(k/2)) + ...`, i.e.
    /// `+inf` for k >= 284, used an approximate digamma everywhere else, and
    /// special-cased k = 2 to `1 + euler_gamma` instead of `1 + ln(2)`.
    /// References: `k/2 + ln(2*Gamma(k/2)) + (1-k/2)*psi(k/2)` in mpmath.
    #[test]
    fn test_chi_square_entropy_matches_reference_values() {
        let cases: &[(f64, f64)] = &[
            (1.0, 0.78375711047393366),
            (2.0, 1.6931471805599453),
            (3.0, 2.0541199559354118),
            (5.0, 2.4230950900649997),
            (10.0, 2.846730337180689),
            (283.0, 4.5858756937658465),
            (300.0, 4.6151774316111622),
            (1000.0, 5.2187227628869585),
        ];

        for &(df, expected) in cases {
            let dist = ChiSquare::new(df, 0.0, 1.0).expect("test/example should not fail");
            let entropy = ScirsDist::entropy(&dist);
            assert!(
                entropy.is_finite(),
                "entropy for df = {df} is not finite: {entropy}"
            );
            let relative = ((entropy - expected) / expected).abs();
            assert!(
                relative < 1e-12,
                "entropy for df = {df}: got {entropy}, want {expected} (relative {relative:e})"
            );
        }

        // chi-square with 2 df is Exp(mean 2), whose entropy is 1 + ln(2).
        let chi2 = ChiSquare::new(2.0_f64, 0.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(
            ScirsDist::entropy(&chi2),
            1.0 + std::f64::consts::LN_2,
            epsilon = 1e-12
        );

        // Scaling shifts the entropy by ln(scale).
        let scaled = ChiSquare::new(300.0, 0.0, 4.0).expect("test/example should not fail");
        let standard = ChiSquare::new(300.0, 0.0, 1.0).expect("test/example should not fail");
        assert_relative_eq!(
            ScirsDist::entropy(&scaled),
            ScirsDist::entropy(&standard) + 4.0_f64.ln(),
            epsilon = 1e-12
        );
    }
}
