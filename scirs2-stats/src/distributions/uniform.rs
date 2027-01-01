//! Uniform distribution functions
//!
//! This module provides functionality for the Uniform distribution.

use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use crate::traits::{ContinuousCDF, ContinuousDistribution, Distribution};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::{Distribution as RandDistribution, Uniform as RandUniform};

/// Uniform distribution structure
///
/// The density of [`Uniform::new`] is zero at the upper bound. [`Uniform::new_closed`] includes
/// it. The bound has probability zero, so this is the only difference: the distribution function
/// and its inverse are the same.
pub struct Uniform<F: Float> {
    /// Lower bound (inclusive)
    pub low: F,
    /// Upper bound (exclusive unless the interval is closed)
    pub high: F,
    /// Whether the density at the upper bound is that of the interior
    closed: bool,
    /// Random number generator for this distribution
    rand_distr: RandUniform<f64>,
}

impl<F: Float + NumCast + std::fmt::Display> Uniform<F> {
    /// Create a new uniform distribution with given bounds
    ///
    /// # Arguments
    ///
    /// * `low` - Lower bound (inclusive)
    /// * `high` - Upper bound (exclusive)
    ///
    /// # Returns
    ///
    /// * A new Uniform distribution instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let unif = Uniform::new(0.0f64, 1.0).expect("Operation failed");
    /// ```
    pub fn new(low: F, high: F) -> StatsResult<Self> {
        if low >= high {
            return Err(StatsError::DomainError(
                "Lower bound must be less than upper bound".to_string(),
            ));
        }

        // Convert to f64 for rand_distr
        let low_f64 = <f64 as NumCast>::from(low).expect("Operation failed");
        let high_f64 = <f64 as NumCast>::from(high).expect("Operation failed");

        match RandUniform::new_inclusive(low_f64, high_f64) {
            Ok(rand_distr) => Ok(Uniform {
                low,
                high,
                closed: false,
                rand_distr,
            }),
            Err(_) => Err(StatsError::ComputationError(
                "Failed to create uniform distribution".to_string(),
            )),
        }
    }

    /// Create a uniform distribution on the closed interval `[low, high]`
    ///
    /// The density at `high` is that of the interior, as in SciPy, instead of zero.
    ///
    /// # Arguments
    ///
    /// * `low` - Lower bound (inclusive)
    /// * `high` - Upper bound (inclusive)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let closed = Uniform::new_closed(0.0f64, 2.0).expect("valid bounds");
    /// assert_eq!(closed.pdf(2.0), 0.5);
    ///
    /// let half_open = Uniform::new(0.0f64, 2.0).expect("valid bounds");
    /// assert_eq!(half_open.pdf(2.0), 0.0);
    /// ```
    pub fn new_closed(low: F, high: F) -> StatsResult<Self> {
        Ok(Self {
            closed: true,
            ..Self::new(low, high)?
        })
    }

    /// Whether the upper bound belongs to the interval, see [`Self::new_closed`]
    pub fn is_closed(&self) -> bool {
        self.closed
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
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let unif = Uniform::new(0.0f64, 2.0).expect("Operation failed");
    /// let pdf_at_one = unif.pdf(1.0);
    /// assert!((pdf_at_one - 0.5).abs() < 1e-10);
    /// ```
    pub fn pdf(&self, x: F) -> F {
        let inside = x >= self.low && (x < self.high || (self.closed && x == self.high));
        if inside {
            F::one() / (self.high - self.low)
        } else {
            F::zero()
        }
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
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let unif = Uniform::new(0.0f64, 1.0).expect("Operation failed");
    /// let cdf_at_half = unif.cdf(0.5);
    /// assert!((cdf_at_half - 0.5).abs() < 1e-10);
    /// ```
    pub fn cdf(&self, x: F) -> F {
        if x <= self.low {
            F::zero()
        } else if x >= self.high {
            F::one()
        } else {
            (x - self.low) / (self.high - self.low)
        }
    }

    /// Survival function `P(X > x) = 1 - CDF(x)`, evaluated directly.
    ///
    /// Computing `1 - cdf(x)` loses every digit once the CDF rounds to 1
    /// (e.g. beyond ~8 standard deviations for a normal), so the upper tail is
    /// computed from its own closed or regularized form instead.
    pub fn sf(&self, x: F) -> F {
        if x <= self.low {
            F::one()
        } else if x >= self.high {
            F::zero()
        } else {
            (self.high - x) / (self.high - self.low)
        }
    }

    /// Inverse survival function: the `x` with `sf(x) = q`.
    pub fn isf(&self, q: F) -> StatsResult<F> {
        if q < F::zero() || q > F::one() {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }
        Ok(self.high - q * (self.high - self.low))
    }

    /// Inverse of the cumulative distribution function (quantile function)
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
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let unif = Uniform::new(0.0f64, 1.0).expect("Operation failed");
    /// let x = unif.ppf(0.75).expect("Operation failed");
    /// assert!((x - 0.75).abs() < 1e-10);
    /// ```
    pub fn ppf(&self, p: F) -> StatsResult<F> {
        if p < F::zero() || p > F::one() {
            return Err(StatsError::DomainError(
                "Probability must be between 0 and 1".to_string(),
            ));
        }

        // Quantile function is the inverse of CDF: low + p*(high-low)
        Ok(self.low + p * (self.high - self.low))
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
    /// use scirs2_stats::distributions::uniform::Uniform;
    ///
    /// let unif = Uniform::new(0.0f64, 1.0).expect("Operation failed");
    /// let samples = unif.rvs(1000).expect("Operation failed");
    /// assert_eq!(samples.len(), 1000);
    /// ```
    pub fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        let mut rng = scirs2_core::random::thread_rng();
        let mut samples = Vec::with_capacity(size);

        for _ in 0..size {
            let sample = self.rand_distr.sample(&mut rng);
            samples.push(F::from(sample).expect("Failed to convert to float"));
        }

        Ok(Array1::from(samples))
    }
}

// Implement the Distribution trait for Uniform
impl<F: Float + NumCast + std::fmt::Display> Distribution<F> for Uniform<F> {
    fn mean(&self) -> F {
        (self.low + self.high) / F::from(2.0).expect("Failed to convert constant to float")
    }

    fn var(&self) -> F {
        let range = self.high - self.low;
        range * range / F::from(12.0).expect("Failed to convert constant to float")
    }

    fn std(&self) -> F {
        self.var().sqrt()
    }

    fn rvs(&self, size: usize) -> StatsResult<Array1<F>> {
        self.rvs(size)
    }

    fn entropy(&self) -> F {
        (self.high - self.low).ln()
    }
}

// Implement the ContinuousDistribution trait for Uniform
impl<F: Float + NumCast + std::fmt::Display> ContinuousDistribution<F> for Uniform<F> {
    fn pdf(&self, x: F) -> F {
        self.pdf(x)
    }

    fn cdf(&self, x: F) -> F {
        self.cdf(x)
    }

    fn ppf(&self, p: F) -> StatsResult<F> {
        self.ppf(p)
    }
}

/// Tail-accurate survival functions for the `ContinuousCDF` helpers
/// (`sf`, `isf`, `hazard`, `cumhazard`).
impl<F: Float + NumCast + std::fmt::Display> ContinuousCDF<F> for Uniform<F> {
    /// Direct upper tail (see the inherent `sf`), not `1 - cdf`.
    fn sf(&self, x: F) -> F {
        Uniform::sf(self, x)
    }

    /// Tail-accurate inverse survival function (see the inherent `isf`).
    fn isf(&self, q: F) -> StatsResult<F> {
        Uniform::isf(self, q)
    }
}

/// Implementation of SampleableDistribution for Uniform
impl<F: Float + NumCast + std::fmt::Display> SampleableDistribution<F> for Uniform<F> {
    fn rvs(&self, size: usize) -> StatsResult<Vec<F>> {
        let array = self.rvs(size)?;
        Ok(array.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_uniform_creation() {
        // Standard uniform
        let unif = Uniform::new(0.0, 1.0).expect("Operation failed");
        assert_eq!(unif.low, 0.0);
        assert_eq!(unif.high, 1.0);

        // Custom uniform
        let custom = Uniform::new(-1.0, 1.0).expect("Operation failed");
        assert_eq!(custom.low, -1.0);
        assert_eq!(custom.high, 1.0);

        // Error cases
        assert!(Uniform::<f64>::new(0.0, 0.0).is_err());
        assert!(Uniform::<f64>::new(1.0, 0.0).is_err());
    }

    #[test]
    fn test_uniform_pdf() {
        // Standard uniform PDF values
        let unif = Uniform::new(0.0, 1.0).expect("Operation failed");

        // PDF at x in range
        let pdf_in_range = unif.pdf(0.5);
        assert_relative_eq!(pdf_in_range, 1.0, epsilon = 1e-10);

        // PDF at x = low (inclusive)
        let pdf_at_low = unif.pdf(0.0);
        assert_relative_eq!(pdf_at_low, 1.0, epsilon = 1e-10);

        // PDF at x = high (exclusive)
        let pdf_at_high = unif.pdf(1.0);
        assert_relative_eq!(pdf_at_high, 0.0, epsilon = 1e-10);

        // PDF outside range
        let pdf_outside = unif.pdf(2.0);
        assert_relative_eq!(pdf_outside, 0.0, epsilon = 1e-10);

        // Non-unit range
        let unif2 = Uniform::new(0.0, 2.0).expect("Operation failed");
        let pdf2 = unif2.pdf(1.0);
        assert_relative_eq!(pdf2, 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_uniform_cdf() {
        // Standard uniform CDF values
        let unif = Uniform::new(0.0, 1.0).expect("Operation failed");

        // CDF at midpoint
        let cdf_mid = unif.cdf(0.5);
        assert_relative_eq!(cdf_mid, 0.5, epsilon = 1e-10);

        // CDF at x = low
        let cdf_at_low = unif.cdf(0.0);
        assert_relative_eq!(cdf_at_low, 0.0, epsilon = 1e-10);

        // CDF at x = high
        let cdf_at_high = unif.cdf(1.0);
        assert_relative_eq!(cdf_at_high, 1.0, epsilon = 1e-10);

        // CDF outside range
        let cdf_below = unif.cdf(-1.0);
        assert_relative_eq!(cdf_below, 0.0, epsilon = 1e-10);

        let cdf_above = unif.cdf(2.0);
        assert_relative_eq!(cdf_above, 1.0, epsilon = 1e-10);

        // Non-unit range
        let unif2 = Uniform::new(-1.0, 1.0).expect("Operation failed");
        let cdf2 = unif2.cdf(0.0);
        assert_relative_eq!(cdf2, 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_uniform_ppf() {
        // Standard uniform quantiles
        let unif = Uniform::new(0.0, 1.0).expect("Operation failed");

        // Median (50th percentile)
        let median = unif.ppf(0.5).expect("Operation failed");
        assert_relative_eq!(median, 0.5, epsilon = 1e-10);

        // 75th percentile
        let p75 = unif.ppf(0.75).expect("Operation failed");
        assert_relative_eq!(p75, 0.75, epsilon = 1e-10);

        // 25th percentile
        let p25 = unif.ppf(0.25).expect("Operation failed");
        assert_relative_eq!(p25, 0.25, epsilon = 1e-10);

        // Error cases
        assert!(unif.ppf(-0.1).is_err());
        assert!(unif.ppf(1.1).is_err());

        // Non-unit range
        let unif2 = Uniform::new(-1.0, 1.0).expect("Operation failed");
        let median2 = unif2.ppf(0.5).expect("Operation failed");
        assert_relative_eq!(median2, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_uniform_rvs() {
        let unif = Uniform::new(0.0, 1.0).expect("Operation failed");

        // Generate samples
        let samples = unif.rvs(1000).expect("Operation failed");

        // Check the number of samples
        assert_eq!(samples.len(), 1000);

        // Basic statistical checks
        let sum: f64 = samples.iter().sum();
        let mean = sum / 1000.0;

        // Mean should be close to 0.5 (within reason for random samples)
        assert!((mean - 0.5).abs() < 0.1);

        // Check that all values are within range
        for &sample in samples.iter() {
            assert!((0.0..=1.0).contains(&sample));
        }
    }

    #[test]
    fn test_uniform_closed_interval() {
        let half_open = Uniform::new(2.0f64, 4.0).expect("valid bounds");
        let closed = Uniform::new_closed(2.0f64, 4.0).expect("valid bounds");
        assert!(!half_open.is_closed() && closed.is_closed());
        assert_eq!((half_open.pdf(4.0), closed.pdf(4.0)), (0.0, 0.5));
        for x in [1.0, 2.0, 3.0, 4.0 + 1e-12, f64::NAN] {
            assert_eq!(half_open.pdf(x), closed.pdf(x));
        }
        for x in [1.0, 2.5, 4.0, 5.0] {
            assert_eq!(half_open.cdf(x), closed.cdf(x));
        }
        assert!(Uniform::new_closed(1.0, 1.0).is_err());
    }
}
