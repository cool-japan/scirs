//! Binomial distribution functions
//!
//! This module provides functionality for the Binomial distribution.

use super::special::{discrete_entropy, inc_beta, ln_poisson_kernel};
use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::{Binomial as RandBinomial, Distribution};

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + NumCast>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Binomial distribution structure
///
/// The Binomial distribution is a discrete probability distribution that models
/// the number of successes in a sequence of n independent trials, each with a success
/// probability p. It is a generalization of the Bernoulli distribution for n > 1.
pub struct Binomial<F: Float> {
    /// Number of trials
    pub n: usize,
    /// Success probability (0 ≤ p ≤ 1)
    pub p: F,
    /// Random number generator
    rand_distr: RandBinomial,
}

impl<F: Float + NumCast + std::fmt::Display> Binomial<F> {
    /// Create a new Binomial distribution with given parameters
    ///
    /// # Arguments
    ///
    /// * `n` - Number of trials (n ≥ 0)
    /// * `p` - Success probability (0 ≤ p ≤ 1)
    ///
    /// # Returns
    ///
    /// * A new Binomial distribution instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// ```
    pub fn new(n: usize, p: F) -> StatsResult<Self> {
        // Validate parameters
        if p < F::zero() || p > F::one() {
            return Err(StatsError::DomainError(
                "Success probability must be between 0 and 1".to_string(),
            ));
        }

        // Create RNG for Binomial distribution
        let p_f64 = <f64 as scirs2_core::numeric::NumCast>::from(p).expect("Test/example failed");
        let rand_distr = match RandBinomial::new(n as u64, p_f64) {
            Ok(distr) => distr,
            Err(_) => {
                return Err(StatsError::ComputationError(
                    "Failed to create Binomial distribution for sampling".to_string(),
                ))
            }
        };

        Ok(Binomial { n, p, rand_distr })
    }

    /// Calculate the probability mass function (PMF) at a given point
    ///
    /// # Arguments
    ///
    /// * `k` - The point at which to evaluate the PMF (0 ≤ k ≤ n)
    ///
    /// # Returns
    ///
    /// * The value of the PMF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let pmf_at_5 = binom.pmf(5.0);
    /// assert!((pmf_at_5 - 0.24609375).abs() < 1e-7);
    /// ```
    pub fn pmf(&self, k: F) -> F {
        self.log_pmf(k).exp()
    }

    /// Calculate the log of the probability mass function (log-PMF) at a given point
    ///
    /// # Arguments
    ///
    /// * `k` - The point at which to evaluate the log-PMF (0 ≤ k ≤ n)
    ///
    /// # Returns
    ///
    /// * The value of the log-PMF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let log_pmf_at_5 = binom.log_pmf(5.0);
    /// assert!((log_pmf_at_5 - (-1.402)) < 1e-3);
    /// ```
    pub fn log_pmf(&self, k: F) -> F {
        F::from(self.ln_pmf(k.to_f64().unwrap_or(f64::NAN))).unwrap_or_else(F::nan)
    }

    /// Calculate the cumulative distribution function (CDF) at a given point
    ///
    /// # Arguments
    ///
    /// * `k` - The point at which to evaluate the CDF
    ///
    /// # Returns
    ///
    /// * The value of the CDF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let cdf_at_5 = binom.cdf(5.0);
    /// assert!((cdf_at_5 - 0.623046875).abs() < 1e-7);
    /// ```
    pub fn cdf(&self, k: F) -> F {
        let k = k.to_f64().unwrap_or(f64::NAN).floor();
        let n = self.n as f64;
        if k.is_nan() {
            return F::nan();
        }
        if k < 0.0 {
            return F::zero();
        }
        if k >= n {
            return F::one();
        }
        // DLMF 8.17.5
        let p = self.p.to_f64().unwrap_or(f64::NAN);
        F::from(inc_beta(n - k, k + 1.0, 1.0 - p, p).0).unwrap_or_else(F::nan)
    }

    /// Inverse of the cumulative distribution function (quantile function)
    ///
    /// # Arguments
    ///
    /// * `pval` - Probability value (between 0 and 1)
    ///
    /// # Returns
    ///
    /// * The value k such that CDF(k) = p
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let quant = binom.ppf(0.5).expect("Test/example failed");
    /// assert_eq!(quant, 5.0);
    /// ```
    pub fn ppf(&self, pval: F) -> StatsResult<F> {
        let zero = F::zero();
        let one = F::one();

        if pval < zero || pval > one {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }

        // Special cases
        if pval == zero {
            return Ok(zero);
        }
        if pval == one {
            return Ok(F::from(self.n).expect("Failed to convert to float"));
        }

        // Binary search to find the quantile
        let mut low = 0;
        let mut high = self.n;
        let mut mid;

        // Maximum number of iterations to avoid infinite loops
        let max_iter = 100;
        let mut iter = 0;

        while low < high && iter < max_iter {
            mid = (low + high) / 2;
            let mid_f = F::from(mid).expect("Failed to convert to float");
            let cdf_mid = self.cdf(mid_f);

            if cdf_mid < pval {
                low = mid + 1;
            } else {
                high = mid;
            }

            iter += 1;
        }

        // Return the quantile
        Ok(F::from(low).expect("Failed to convert to float"))
    }

    /// Generate random samples from the distribution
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
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let samples = binom.rvs(5).expect("Test/example failed");
    /// assert_eq!(samples.len(), 5);
    /// ```
    pub fn rvs(&self, size: usize) -> StatsResult<Vec<F>> {
        let mut rng = scirs2_core::random::thread_rng();
        let mut samples = Vec::with_capacity(size);

        for _ in 0..size {
            // Generate random Binomial sample
            let sample = self.rand_distr.sample(&mut rng);
            let sample_f = F::from(sample).expect("Failed to convert to float");
            samples.push(sample_f);
        }

        Ok(samples)
    }

    /// Calculate the mean of the distribution
    ///
    /// # Returns
    ///
    /// * The mean of the distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.3f64).expect("Test/example failed");
    /// let mean = binom.mean();
    /// assert!((mean - 3.0).abs() < 1e-7);
    /// ```
    pub fn mean(&self) -> F {
        // Mean = n * p
        F::from(self.n).expect("Failed to convert to float") * self.p
    }

    /// Calculate the variance of the distribution
    ///
    /// # Returns
    ///
    /// * The variance of the distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.3f64).expect("Test/example failed");
    /// let variance = binom.var();
    /// assert!((variance - 2.1).abs() < 1e-7);
    /// ```
    pub fn var(&self) -> F {
        // Variance = n * p * (1 - p)
        let one = F::one();
        F::from(self.n).expect("Failed to convert to float") * self.p * (one - self.p)
    }

    /// Calculate the standard deviation of the distribution
    ///
    /// # Returns
    ///
    /// * The standard deviation of the distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.3f64).expect("Test/example failed");
    /// let std_dev = binom.std();
    /// assert!((std_dev - 1.449138).abs() < 1e-6);
    /// ```
    pub fn std(&self) -> F {
        // Std = sqrt(variance)
        self.var().sqrt()
    }

    /// Calculate the skewness of the distribution
    ///
    /// # Returns
    ///
    /// * The skewness of the distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.3f64).expect("Test/example failed");
    /// let skewness = binom.skewness();
    /// assert!((skewness - 0.277350) < 1e-6);
    /// ```
    pub fn skewness(&self) -> F {
        // Skewness = (1 - 2p) / sqrt(n * p * (1 - p))
        let one = F::one();
        let two = const_f64::<F>(2.0);

        let n_f = F::from(self.n).expect("Failed to convert to float");
        let q = one - self.p; // q = 1 - p

        // Handle special cases
        if self.p == F::zero() || self.p == F::one() || self.n == 0 {
            return F::zero(); // Undefined case
        }

        (one - two * self.p) / (n_f * self.p * q).sqrt()
    }

    /// Calculate the kurtosis of the distribution
    ///
    /// # Returns
    ///
    /// * The excess kurtosis of the distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.3f64).expect("Test/example failed");
    /// let kurtosis = binom.kurtosis();
    /// assert!((kurtosis - (-0.12380952)).abs() < 1e-6);
    /// ```
    pub fn kurtosis(&self) -> F {
        // Excess Kurtosis = (1 - 6p(1-p)) / (np(1-p))
        let one = F::one();
        let six = const_f64::<F>(6.0);

        let n_f = F::from(self.n).expect("Failed to convert to float");
        let q = one - self.p; // q = 1 - p
        let pq = self.p * q;

        // Handle special cases
        if pq == F::zero() || self.n == 0 {
            return F::zero(); // Undefined case
        }

        (one - six * pq) / (n_f * pq)
    }

    /// Calculate the entropy of the distribution
    ///
    /// # Returns
    ///
    /// * Approximate entropy value using normal approximation
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let entropy = binom.entropy();
    /// assert!(entropy > 0.0);
    /// ```
    pub fn entropy(&self) -> F {
        let p = self.p.to_f64().unwrap_or(f64::NAN);
        let n = self.n as f64;
        if self.n == 0 || p == 0.0 || p == 1.0 {
            return F::zero();
        }
        let mode = ((n + 1.0) * p).floor();
        F::from(discrete_entropy(|k| self.ln_probability(k, p), mode, n)).unwrap_or_else(F::nan)
    }

    /// Calculate the mode of the distribution
    ///
    /// # Returns
    ///
    /// * The mode(s) of the distribution as a vector (may have one or two values)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let modes = binom.mode();
    /// assert_eq!(modes, vec![5.0]);
    /// ```
    pub fn mode(&self) -> Vec<F> {
        // The general formula leaves the support for a certain outcome
        if self.p == F::zero() {
            return vec![F::zero()];
        }
        if self.p == F::one() {
            return vec![F::from(self.n).unwrap_or_else(F::nan)];
        }

        let n_plus_1 = F::from(self.n + 1).expect("Failed to convert to float");

        // Mode calculation: floor((n+1)*p) and/or ceil((n+1)*p) - 1
        let lower_mode = ((n_plus_1) * self.p).floor();
        let upper_mode = ((n_plus_1) * self.p).ceil() - F::one();

        // Return both modes if they are different
        if lower_mode == upper_mode {
            vec![lower_mode]
        } else {
            vec![lower_mode, upper_mode]
        }
    }

    /// Calculate the median of the distribution
    ///
    /// # Returns
    ///
    /// * The median of the distribution (the smallest `k` with `P(X <= k) >= 1/2`)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::binomial::Binomial;
    ///
    /// let binom = Binomial::new(10, 0.5f64).expect("Test/example failed");
    /// let median = binom.median();
    /// assert_eq!(median, 5.0);
    /// ```
    pub fn median(&self) -> F {
        let p = self.p.to_f64().unwrap_or(f64::NAN);
        let n = self.n as f64;
        // No median is further from the mean than the next integer (Kaas & Buhrman 1980)
        let below = (n * p).floor().min(n);
        // By symmetry P(X <= below) is at least 1/2, and exactly 1/2 for odd n
        let median = if p == 0.5 || below >= n {
            below
        } else {
            let (lower, upper) = inc_beta(n - below, below + 1.0, 1.0 - p, p);
            if lower >= upper {
                below
            } else {
                below + 1.0
            }
        };
        F::from(median).unwrap_or_else(F::nan)
    }

    fn ln_pmf(&self, k: f64) -> f64 {
        let p = self.p.to_f64().unwrap_or(f64::NAN);
        let n = self.n as f64;
        if k.is_nan() {
            return k;
        }
        if k < 0.0 || k > n || k != k.floor() {
            return f64::NEG_INFINITY;
        }
        if p == 0.0 || p == 1.0 || n == 0.0 {
            let certain = if p == 1.0 { n } else { 0.0 };
            return if k == certain { 0.0 } else { f64::NEG_INFINITY };
        }
        self.ln_probability(k, p)
    }

    /// Log-probability in the form of Loader (2000), without the large canceling logarithms of
    /// the binomial coefficient: the Poisson masses of both outcomes given their expected
    /// numbers, over that of the total.
    fn ln_probability(&self, k: f64, p: f64) -> f64 {
        let n = self.n as f64;
        ln_poisson_kernel(k, n * p) + ln_poisson_kernel(n - k, n * (1.0 - p))
            - ln_poisson_kernel(n, n)
    }
}

/// Create a Binomial distribution with the given parameters.
///
/// This is a convenience function to create a Binomial distribution with
/// the given number of trials and success probability.
///
/// # Arguments
///
/// * `n` - Number of trials (n ≥ 0)
/// * `p` - Success probability (0 ≤ p ≤ 1)
///
/// # Returns
///
/// * A Binomial distribution object
///
/// # Examples
///
/// ```
/// use scirs2_stats::distributions;
///
/// let b = distributions::binom(10, 0.5f64).expect("Test/example failed");
/// let pmf_at_5 = b.pmf(5.0);
/// assert!((pmf_at_5 - 0.24609375).abs() < 1e-7);
/// ```
#[allow(dead_code)]
pub fn binom<F>(n: usize, p: F) -> StatsResult<Binomial<F>>
where
    F: Float + NumCast + std::fmt::Display,
{
    Binomial::new(n, p)
}

/// Implementation of SampleableDistribution for Binomial
impl<F: Float + NumCast + std::fmt::Display> SampleableDistribution<F> for Binomial<F> {
    fn rvs(&self, size: usize) -> StatsResult<Vec<F>> {
        self.rvs(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_binomial_creation() {
        // Valid parameters
        let binom1 = Binomial::new(10, 0.3).expect("Test/example failed");
        assert_eq!(binom1.n, 10);
        assert_eq!(binom1.p, 0.3);

        let binom2 = Binomial::new(0, 0.5).expect("Test/example failed");
        assert_eq!(binom2.n, 0);
        assert_eq!(binom2.p, 0.5);

        // Invalid p values
        assert!(Binomial::<f64>::new(10, -0.1).is_err());
        assert!(Binomial::<f64>::new(10, 1.1).is_err());
    }

    #[test]
    fn test_binomial_pmf() {
        // Binomial(10, 0.5)
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // PMF values for different k
        assert_relative_eq!(binom.pmf(0.0), 0.0009765625, epsilon = 1e-10);
        assert_relative_eq!(binom.pmf(3.0), 0.1171875, epsilon = 1e-10);
        assert_relative_eq!(binom.pmf(5.0), 0.24609375, epsilon = 1e-10);
        assert_relative_eq!(binom.pmf(10.0), 0.0009765625, epsilon = 1e-10);

        // PMF should be 0 outside the domain
        assert_eq!(binom.pmf(-1.0), 0.0);
        assert_eq!(binom.pmf(11.0), 0.0);

        // PMF should be 0 for non-integer k
        assert_eq!(binom.pmf(3.5), 0.0);

        // Special case: Binomial(0, 0.5)
        let binom_zero = Binomial::new(0, 0.5).expect("Test/example failed");
        assert_eq!(binom_zero.pmf(0.0), 1.0);
        assert_eq!(binom_zero.pmf(1.0), 0.0);

        // Special case: Binomial(n, 0)
        let binom_p0 = Binomial::new(10, 0.0).expect("Test/example failed");
        assert_eq!(binom_p0.pmf(0.0), 1.0);
        assert_eq!(binom_p0.pmf(1.0), 0.0);

        // Special case: Binomial(n, 1)
        let binom_p1 = Binomial::new(10, 1.0).expect("Test/example failed");
        assert_eq!(binom_p1.pmf(10.0), 1.0);
        assert_eq!(binom_p1.pmf(9.0), 0.0);
    }

    #[test]
    fn test_binomial_log_pmf() {
        // Binomial(10, 0.5)
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // Check log_pmf against pmf
        for k in 0..=10 {
            let k_f = k as f64;
            let pmf = binom.pmf(k_f);
            let log_pmf = binom.log_pmf(k_f);

            if pmf > 0.0 {
                assert_relative_eq!(log_pmf, pmf.ln(), epsilon = 1e-10);
            } else {
                assert!(log_pmf.is_infinite() && log_pmf.is_sign_negative());
            }
        }

        // log_pmf should be -infinity outside the domain
        assert!(binom.log_pmf(-1.0).is_infinite() && binom.log_pmf(-1.0).is_sign_negative());
        assert!(binom.log_pmf(11.0).is_infinite() && binom.log_pmf(11.0).is_sign_negative());

        // log_pmf should be -infinity for non-integer k
        assert!(binom.log_pmf(3.5).is_infinite() && binom.log_pmf(3.5).is_sign_negative());
    }

    #[test]
    fn test_binomial_cdf() {
        // Binomial(10, 0.5)
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // CDF values for different k
        assert_relative_eq!(binom.cdf(-1.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(binom.cdf(0.0), 0.0009765625, epsilon = 1e-10);
        assert_relative_eq!(binom.cdf(3.0), 0.171875, epsilon = 1e-10);
        assert_relative_eq!(binom.cdf(5.0), 0.623046875, epsilon = 1e-10);
        assert_relative_eq!(binom.cdf(10.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(binom.cdf(11.0), 1.0, epsilon = 1e-10);

        // Non-integer k should be handled correctly (floor of k is used)
        assert_relative_eq!(binom.cdf(3.7), binom.cdf(3.0), epsilon = 1e-10);
    }

    #[test]
    fn test_binomial_ppf() {
        // Binomial(10, 0.5)
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // PPF should be the inverse of CDF
        for k in 0..=10 {
            let k_f = k as f64;
            let cdf = binom.cdf(k_f);
            let ppf = binom.ppf(cdf).expect("Test/example failed");

            // Tolerance - PPF may give the smallest k such that CDF(k) >= p
            assert!(ppf <= k_f + 1.0);
        }

        // Specific values
        assert_eq!(binom.ppf(0.0).expect("Operation failed"), 0.0);
        assert_eq!(binom.ppf(1.0).expect("Operation failed"), 10.0);

        // PPF should be 5 for p = 0.5
        assert_eq!(binom.ppf(0.5).expect("Operation failed"), 5.0);

        // Invalid probability values
        assert!(binom.ppf(-0.1).is_err());
        assert!(binom.ppf(1.1).is_err());
    }

    #[test]
    fn test_binomial_rvs() {
        // Binomial(10, 0.5)
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // Generate samples
        let samples = binom.rvs(100).expect("Test/example failed");

        // Check number of samples
        assert_eq!(samples.len(), 100);

        // All samples should be integers between 0 and 10
        for &s in &samples {
            assert!(s >= 0.0 && s <= 10.0);
            assert_eq!(s, s.floor());
        }

        // Mean should be approximately n*p = 10*0.5 = 5
        let sum: f64 = samples.iter().sum();
        let mean = sum / samples.len() as f64;

        // The mean could deviate somewhat due to randomness
        assert!(mean > 4.0 && mean < 6.0);
    }

    #[test]
    fn test_binomial_moments() {
        // Test with n = 10, p = 0.3
        let binom = Binomial::new(10, 0.3).expect("Test/example failed");

        // Mean = n * p = 10 * 0.3 = 3
        assert_eq!(binom.mean(), 3.0);

        // Variance = n * p * (1 - p) = 10 * 0.3 * 0.7 = 2.1
        assert_relative_eq!(binom.var(), 2.1, epsilon = 1e-10);

        // Standard deviation = sqrt(variance) = sqrt(2.1) ≈ 1.449138
        assert_relative_eq!(binom.std(), 2.1_f64.sqrt(), epsilon = 1e-10);

        // Skewness = (1 - 2p) / sqrt(n * p * (1 - p)) = (1 - 2*0.3) / sqrt(10 * 0.3 * 0.7) ≈ 0.277350
        let expected_skewness = (1.0 - 2.0 * 0.3) / (10.0 * 0.3 * 0.7).sqrt();
        assert_relative_eq!(binom.skewness(), expected_skewness, epsilon = 1e-6);

        // Kurtosis = (1 - 6p(1-p)) / (np(1-p)) = (1 - 6*0.3*0.7) / (10*0.3*0.7) ≈ -0.133333
        let expected_kurtosis = (1.0 - 6.0 * 0.3 * 0.7) / (10.0 * 0.3 * 0.7);
        assert_relative_eq!(binom.kurtosis(), expected_kurtosis, epsilon = 1e-6);
    }

    #[test]
    fn test_binomial_mode() {
        // Binomial(10, 0.3) - mode = floor((n+1)*p) = floor(11*0.3) = 3
        let binom1 = Binomial::new(10, 0.3).expect("Test/example failed");
        let modes1 = binom1.mode();
        assert_eq!(modes1, vec![3.0]);

        // Binomial(10, 0.5) - mode = floor((n+1)*p) = floor(11*0.5) = 5
        let binom2 = Binomial::new(10, 0.5).expect("Test/example failed");
        let modes2 = binom2.mode();
        assert_eq!(modes2, vec![5.0]);

        // Edge case: Binomial(9, 0.4) - modes = {floor(10*0.4), ceil(10*0.4)-1} = {4, 3}
        // For bimodal case, both modes should be returned
        let binom3 = Binomial::new(9, 0.4).expect("Test/example failed");
        let modes3 = binom3.mode();
        assert!(modes3.contains(&3.0) && modes3.contains(&4.0) && modes3.len() == 2);
    }

    #[test]
    fn test_binomial_median() {
        // Binomial(10, 0.5) - median should be equal to mean = 5
        let binom1 = Binomial::new(10, 0.5).expect("Test/example failed");
        assert_eq!(binom1.median(), 5.0);

        // Binomial(10, 0.3) - median is approximately equal to mean = 3
        let binom2 = Binomial::new(10, 0.3).expect("Test/example failed");
        assert_eq!(binom2.median(), 3.0);

        // Binomial(9, 0.4) - median is approximately equal to mean = 3.6 → 4
        let binom3 = Binomial::new(9, 0.4).expect("Test/example failed");
        assert_eq!(binom3.median(), 4.0);

        // Exact rational sums
        for (n, p, median) in [
            (3, 0.2, 0.0),
            (5, 0.9, 5.0),
            (7, 0.35, 2.0),
            (101, 0.5, 50.0),
            (50, 0.13, 6.0),
            (1000, 0.0007, 1.0),
            (1000, 0.0006, 0.0),
            (40, 0.985, 40.0),
            (10, 0.17, 2.0),
            (10, 0.0, 0.0),
            (10, 1.0, 10.0),
        ] {
            let binom = Binomial::new(n, p).expect("valid parameters");
            assert_eq!(binom.median(), median, "n={n} p={p}");
        }
    }

    #[test]
    fn test_binomial_coef() {
        let binom = Binomial::new(10, 0.5).expect("Test/example failed");

        // The coefficient is pmf(k) 2^n for p = 1/2
        for (k, want) in [
            (0.0, 1.0),
            (1.0, 10.0),
            (2.0, 45.0),
            (5.0, 252.0),
            (10.0, 1.0),
        ] {
            assert_relative_eq!(binom.pmf(k) * 1024.0, want, max_relative = 1e-14);
        }

        // Test with larger n
        let binom_large = Binomial::new(100, 0.5).expect("Test/example failed");
        for (k, want) in [(0.0, 1.0), (1.0, 100.0), (2.0, 4950.0)] {
            let coefficient = binom_large.pmf(k) * 2.0_f64.powi(100);
            assert_relative_eq!(coefficient, want, max_relative = 1e-13);
        }
    }

    /// The coefficient overflowed for n above about 1000, and ppf searched on a NaN CDF.
    /// References: mpmath.
    #[test]
    fn test_binomial_large_n() {
        // n, p, k, pmf, cdf
        for (n, p, k, pmf, cdf) in [
            (2000, 0.5, 1000.0, 0.017839011145854321, 0.50891950557292716),
            (
                2000,
                0.5,
                875.0,
                2.8258896080873813e-9,
                1.2390122663094963e-8,
            ),
            (
                1000000,
                0.25,
                249000.0,
                6.3949889989525102e-5,
                0.010469538162867196,
            ),
            (
                1000000000,
                1e-09,
                3.0,
                0.061313240164583774,
                0.98101184318515943,
            ),
            (
                1500,
                0.3,
                0.0,
                4.4366995681112509e-233,
                4.4366995681112509e-233,
            ),
        ] {
            let binom = Binomial::new(n, p).expect("valid parameters");
            assert_relative_eq!(binom.pmf(k), pmf, max_relative = 2e-13);
            assert_relative_eq!(binom.cdf(k), cdf, max_relative = 2e-13);
            assert_eq!(binom.ppf(cdf * (1.0 - 1e-9)).expect("valid p"), k);
        }
        let binom = Binomial::new(10, 0.5).expect("valid parameters");
        assert!(binom.pmf(f64::NAN).is_nan() && binom.cdf(f64::NAN).is_nan());
        assert_eq!(binom.pmf(f64::INFINITY), 0.0);
    }

    /// The entropy was that of the normal distribution. References: summation with mpmath.
    #[test]
    fn test_binomial_entropy() {
        for (n, p, want) in [
            (1, 0.3, 0.61086430205489345),
            (20, 0.1, 1.6671380516507136),
            (2000, 0.5, 4.5262425615615691),
            (1000000, 1e-06, 1.3048420052060397),
        ] {
            let binom = Binomial::new(n, p).expect("valid parameters");
            assert_relative_eq!(binom.entropy(), want, max_relative = 1e-13);
        }
        // Wide enough for the integral: ln(2 pi e v) / 2 up to terms of order 1 / v
        for n in [1_000_000_000_000, 1_000_000_000_000_000] {
            let binom = Binomial::new(n, 0.5).expect("valid parameters");
            let variance = 0.25 * n as f64;
            let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
            let normal = 0.5 * (two_pi_e * variance).ln();
            assert_relative_eq!(binom.entropy(), normal, max_relative = 1e-11);
        }
        let binom = Binomial::new(10, 0.0).expect("valid parameters");
        assert_eq!(binom.entropy(), 0.0);
        assert_eq!(binom.mode(), vec![0.0]);
        let certain = Binomial::new(10, 1.0).expect("valid parameters");
        assert_eq!(certain.mode(), vec![10.0]);
        assert_eq!((certain.pmf(10.0), certain.cdf(9.0)), (1.0, 0.0));
    }
}
