//! Normality tests
//!
//! This module provides tests for assessing whether a sample of data comes from
//! a normal distribution.

use crate::error::{StatsError, StatsResult};
use crate::rank_tests::{self, from_f64, to_ordered, Tail};
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::numeric::erf::{norm_cdf, norm_sf};
use scirs2_core::numeric::{Float, NumCast};

/// Performs the Shapiro-Wilk test for normality.
///
/// The Shapiro-Wilk test tests the null hypothesis that the data was drawn from a
/// normal distribution.
///
/// Royston's algorithm AS R94, the routine behind `scipy.stats.shapiro`
/// (W agrees with SciPy to about 1e-14 and the p-value to about 1e-10
/// relative); [`crate::shapiro`] is the same test.
///
/// # Arguments
///
/// * `x` - Input data array (any order), 3 to 5000 finite values
///
/// # Returns
///
/// A tuple containing the test statistic (W) and p-value
///
/// # Errors
///
/// [`StatsError::InvalidArgument`] when `x` is empty, has fewer than 3 or
/// more than 5000 elements, contains NaN or an infinite value, or has zero
/// range (all values equal; SciPy returns `(1, 1)` with a warning there).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::shapiro_wilk;
///
/// // Create some normally distributed data
/// let normaldata = array![0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, 0.0, -0.2, 0.3];
///
/// // Test for normality
/// let (stat, p_value) = shapiro_wilk(&normaldata.view()).expect("Operation failed");
///
/// println!("W statistic: {}, p-value: {}", stat, p_value);
/// assert!(stat > 0.0 && stat <= 1.0);
/// // For a significance level of 0.05, we would reject normality if p < 0.05
/// let is_normal = p_value >= 0.05;
/// ```
pub fn shapiro_wilk<F>(x: &ArrayView1<F>) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    super::shapiro(x)
}

/// Performs the Anderson-Darling test for normality.
///
/// The Anderson-Darling test tests the null hypothesis that the data
/// was drawn from a normal distribution. It is often more powerful than
/// the Shapiro-Wilk test, especially for detecting deviations in the tails.
///
/// # Arguments
///
/// * `x` - Input data array
///
/// # Returns
///
/// A tuple containing the statistic modified for estimated mean and variance,
/// `A*² = A² (1 + 0.75/n + 2.25/n²)`, and its approximate p-value (D'Agostino &
/// Stephens 1986, table 4.9). `scipy.stats.anderson` returns the unmodified A².
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::anderson_darling;
///
/// // Create some normally distributed data
/// let normaldata = array![0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, 0.0, -0.2, 0.3];
///
/// // Test for normality
/// let (stat, p_value) = anderson_darling(&normaldata.view()).expect("Operation failed");
///
/// println!("A² statistic: {}, p-value: {}", stat, p_value);
/// // For a significance level of 0.05, we would reject normality if p < 0.05
/// let is_normal = p_value >= 0.05;
/// ```
#[allow(dead_code)]
pub fn anderson_darling<F>(x: &ArrayView1<F>) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    // Check if the input array is empty
    if x.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Input array cannot be empty".to_string(),
        ));
    }

    // Need at least 8 observations for reliable results
    if x.len() < 8 {
        return Err(StatsError::InvalidArgument(
            "Sample size must be at least 8 for the Anderson-Darling test".to_string(),
        ));
    }

    let data = to_ordered(x, "x")?;
    let (statistic, p) = anderson_darling_kernel(&data)
        .ok_or_else(|| StatsError::InvalidArgument("Sample has zero variance".to_string()))?;
    Ok((from_f64(statistic), from_f64(p)))
}

/// Anderson-Darling statistic for normality with estimated mean and variance,
/// modified for the sample size, and its p-value; `None` for a constant sample.
///
/// Modification and p-value: D'Agostino & Stephens (1986), *Goodness-of-Fit
/// Techniques*, table 4.9.
pub(crate) fn anderson_darling_kernel(x: &[f64]) -> Option<(f64, f64)> {
    let mut z = scaled_deviations(x)?;
    z.sort_by(f64::total_cmp);
    let n = z.len() as f64;
    let sd = (z.iter().map(|d| d * d).sum::<f64>() / (n - 1.0)).sqrt();
    z.iter_mut().for_each(|d| *d /= sd);
    let sum: f64 = z
        .iter()
        .zip(z.iter().rev())
        .enumerate()
        .map(|(i, (&low, &high))| (2 * i + 1) as f64 * (ln_norm_cdf(low) + ln_norm_cdf(-high)))
        .sum();
    let a2 = -n - sum / n;
    let modified = a2 * (1.0 + 0.75 / n + 2.25 / (n * n));

    let quadratic = |c0: f64, c1: f64, c2: f64, a: f64| (c0 + a * (c1 + a * c2)).exp();
    let p = if modified >= 0.6 {
        // The fitted exponent is a parabola; past its vertex it would let the
        // p-value rise again (p < 1e-180 there).
        quadratic(1.2937, -5.709, 0.0186, modified.min(5.709 / (2.0 * 0.0186)))
    } else if modified >= 0.34 {
        quadratic(0.9177, -4.279, -1.38, modified)
    } else if modified >= 0.2 {
        1.0 - quadratic(-8.318, 42.796, -59.938, modified)
    } else {
        1.0 - quadratic(-13.436, 101.14, -223.73, modified)
    };
    Some((modified, p.clamp(0.0, 1.0)))
}

/// `ln Phi(z)`, also where `Phi(z)` underflows.
fn ln_norm_cdf(z: f64) -> f64 {
    if z < -37.0 {
        // Mills ratio, DLMF 7.12.1
        let w = 1.0 / (z * z);
        -0.5 * z * z - (-z).ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
            + (-w * (1.0 - w * (3.0 - 15.0 * w))).ln_1p()
    } else if z > 1.0 {
        (-norm_sf(z)).ln_1p()
    } else {
        norm_cdf(z).ln()
    }
}

/// `(x - mean) / u` for a power of two `u` near the largest deviation, or `None`
/// if all values are equal. The division is exact, so it removes the units of
/// `x` (whose powers may under- or overflow) without adding rounding errors.
fn scaled_deviations(x: &[f64]) -> Option<Vec<f64>> {
    let first = *x.first()?;
    if x.iter().all(|&v| v == first) {
        return None;
    }
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let largest = x.iter().fold(0.0f64, |m, v| m.max((v - mean).abs()));
    let unit = largest.log2().floor().exp2();
    Some(x.iter().map(|v| (v - mean) / unit).collect())
}

/// Performs D'Agostino's K-squared test for normality.
///
/// This test combines skewness and kurtosis to produce an omnibus test of normality.
///
/// # Arguments
///
/// * `x` - Input data array, at least 20 observations
///
/// # Returns
///
/// A tuple containing the test statistic (K²) and p-value, as
/// `scipy.stats.normaltest`
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::dagostino_k2;
///
/// // Create some data to test (at least 20 samples are required)
/// let data = array![
///     1.1, 2.3, 1.9, 5.2, 3.1, 1.8, 4.5, 3.1, 2.9, 3.0,
///     2.5, 3.7, 2.8, 4.1, 3.3, 3.7, 4.2, 3.9, 3.1, 4.5
/// ];
///
/// // Test for normality
/// let (k2, p_value) = dagostino_k2(&data.view()).expect("Operation failed");
///
/// println!("K² statistic: {}, p-value: {}", k2, p_value);
/// // For a significance level of 0.05, we would reject normality if p < 0.05
/// let is_normal = p_value >= 0.05;
/// ```
#[allow(dead_code)]
pub fn dagostino_k2<F>(x: &ArrayView1<F>) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    // Check if the input array is empty
    if x.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Input array cannot be empty".to_string(),
        ));
    }

    // Need a decent sample size for reliable results
    if x.len() < 20 {
        return Err(StatsError::InvalidArgument(
            "Sample size must be at least 20 for the D'Agostino K² test".to_string(),
        ));
    }

    let data = to_ordered(x, "x")?;
    let d = scaled_deviations(&data)
        .ok_or_else(|| StatsError::InvalidArgument("Sample has zero variance".to_string()))?;
    let n = d.len() as f64;
    let moment = |power: i32| d.iter().map(|v| v.powi(power)).sum::<f64>() / n;
    let m2 = moment(2);
    let skewness = moment(3) / (m2 * m2.sqrt());
    let kurtosis = moment(4) / (m2 * m2);
    let (z1, z2) = (skewness_z(skewness, n), kurtosis_z(kurtosis, n));
    let k2 = z1 * z1 + z2 * z2;

    // Chi-square with two degrees of freedom: the upper tail is exp(-K^2/2).
    Ok((from_f64(k2), from_f64((-0.5 * k2).exp())))
}

/// Normal deviate of the sample skewness `sqrt(b1)`: D'Agostino (1970),
/// "Transformation to normality of the null distribution of g1".
///
/// A skewness of exactly zero is mapped to `y = 1`, not `y = 0`. The published
/// transformation has no such case; it is what `scipy.stats.skewtest` and
/// therefore `normaltest` do, and exactly symmetric samples would otherwise get
/// a different K^2 than SciPy reports.
fn skewness_z(skewness: f64, n: f64) -> f64 {
    let y = skewness * ((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0))).sqrt();
    let y = if y == 0.0 { 1.0 } else { y };
    let beta2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = (2.0 * (beta2 - 1.0)).sqrt() - 1.0;
    let delta = (0.5 * w2.ln()).sqrt().recip();
    let alpha = (2.0 / (w2 - 1.0)).sqrt();
    delta * (y / alpha).asinh()
}

/// Normal deviate of the sample kurtosis `b2` (3 for a normal distribution):
/// Anscombe & Glynn (1983), "Distribution of the kurtosis statistic b2 for
/// normal samples".
fn kurtosis_z(kurtosis: f64, n: f64) -> f64 {
    let mean = 3.0 * (n - 1.0) / (n + 1.0);
    let variance =
        24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let x = (kurtosis - mean) / variance.sqrt();
    // Third standardized moment of b2
    let skew = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * (6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a = 6.0 + 8.0 / skew * (2.0 / skew + (1.0 + 4.0 / (skew * skew)).sqrt());
    let ratio = (1.0 - 2.0 / a) / (1.0 + x * (2.0 / (a - 4.0)).sqrt());
    (1.0 - 2.0 / (9.0 * a) - ratio.cbrt()) / (2.0 / (9.0 * a)).sqrt()
}

/// Performs the Kolmogorov-Smirnov two-sample test.
///
/// The Kolmogorov-Smirnov two-sample test tests the null hypothesis that
/// two samples come from the same distribution, without making any assumptions
/// about what that common distribution is.
///
/// # Arguments
///
/// * `x` - First sample
/// * `y` - Second sample
/// * `alternative` - The alternative hypothesis: "two-sided"; "less" (the CDF of x
///   lies below that of y somewhere, so x tends to be larger); or "greater" (the
///   CDF of x lies above that of y somewhere, so x tends to be smaller)
///
/// # Returns
///
/// A tuple containing the test statistic (D) and p-value. The p-value is exact
/// (for continuous distributions) up to `n1 * n2 = 10^8` and asymptotic beyond.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::ks_2samp;
///
/// // Create two samples
/// let sample1 = array![0.1, 0.2, 0.3, 0.4, 0.5];
/// let sample2 = array![0.6, 0.7, 0.8, 0.9, 1.0];
///
/// // Test if they come from the same distribution
/// let (stat, p_value) = ks_2samp(&sample1.view(), &sample2.view(), "two-sided").expect("Operation failed");
///
/// println!("KS test statistic: {}, p-value: {}", stat, p_value);
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let same_distribution = p_value >= 0.05;
/// ```
#[allow(dead_code)]
pub fn ks_2samp<F>(x: &ArrayView1<F>, y: &ArrayView1<F>, alternative: &str) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    // Check if the arrays are empty
    if x.is_empty() {
        return Err(StatsError::InvalidArgument(
            "First sample array cannot be empty".to_string(),
        ));
    }
    if y.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Second sample array cannot be empty".to_string(),
        ));
    }

    let tail = Tail::parse(alternative)?;
    let (d, p) = rank_tests::ks::two_sample(&to_ordered(x, "x")?, &to_ordered(y, "y")?, tail);
    Ok((from_f64(d), from_f64(p)))
}
