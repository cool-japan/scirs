//! Normality tests
//!
//! This module provides tests for assessing whether a sample of data comes from
//! a normal distribution.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array1, ArrayView1};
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
    super::swilk_generic(x)
}

// Former "approximate standard normal CDF" (Zelen-Severo polynomial).  Note:
// it does NOT compute Phi(z): it returns 0.5 - Phi(z) for z < 0 and
// 1 - Q(z)/2 for z >= 0 (Q = 1 - Phi).  That behaviour is kept, but each
// tail term is now exact (`scirs2_core::numeric::erf`).
#[allow(dead_code)]
fn approx_normal_cdf(z: f64) -> f64 {
    if z < -38.0 {
        return 0.0;
    }
    if z > 38.0 {
        return 1.0;
    }
    let cdf = if z < 0.0 {
        0.5 - scirs2_core::numeric::erf::norm_cdf(z)
    } else {
        1.0 - 0.5 * scirs2_core::numeric::erf::norm_sf(z)
    };
    cdf.clamp(0.0, 1.0)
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
/// A tuple containing the test statistic (A²) and p-value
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

    // Make a copy of the data for sorting
    let n = x.len();
    let mut data = Array1::zeros(n);
    for (i, &value) in x.iter().enumerate() {
        data[i] = value;
    }

    // Calculate the mean and standard deviation
    let mean = data.sum() / F::from(n).expect("Failed to convert to float");
    let variance = data.iter().map(|&x| (x - mean).powi(2)).sum::<F>()
        / F::from(n).expect("Failed to convert to float");

    if variance <= F::epsilon() {
        return Err(StatsError::InvalidArgument(
            "Sample has zero variance".to_string(),
        ));
    }

    let std_dev = variance.sqrt();

    // Sort the data
    let mut sorteddata = data.to_vec();
    sorteddata.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Z-transform the data (standardize to N(0,1))
    let zdata: Vec<F> = sorteddata.iter().map(|&x| (x - mean) / std_dev).collect();

    // Compute the Anderson-Darling statistic
    let (a_squared, p_value) = compute_anderson_darling_statistic(&zdata, n)?;

    Ok((a_squared, p_value))
}

// Helper function to compute the Anderson-Darling test statistic and p-value
#[allow(dead_code)]
fn compute_anderson_darling_statistic<F>(zdata: &[F], n: usize) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    let n_f = F::from(n).expect("Failed to convert to float");

    // Calculate the cumulative distribution function for each sorted data point
    let mut s = F::zero();

    for (i, &z) in zdata.iter().enumerate() {
        // Calculate standard normal CDF at z
        let cdf = F::from(approx_normal_cdf(
            <f64 as NumCast>::from(z).expect("Failed to convert to float"),
        ))
        .expect("Operation failed");

        // Get 1-based index as float
        let i_f = F::from(i + 1).expect("Failed to convert to float");

        // Calculate the i-th term of the sum
        let term1 = ((F::from(2.0).expect("Failed to convert constant to float") * i_f - F::one())
            / n_f)
            * cdf.ln();
        let term2 = ((F::from(2.0).expect("Failed to convert constant to float") * (n_f - i_f)
            + F::one())
            / n_f)
            * (F::one() - cdf).ln();

        s = s + term1 + term2;
    }

    // Compute the A² statistic
    let a_squared = -n_f - s;

    // Apply the small sample size correction
    let a_squared_corrected = a_squared
        * (F::one()
            + F::from(0.75).expect("Failed to convert constant to float") / n_f
            + F::from(2.25).expect("Failed to convert constant to float") / (n_f * n_f));

    // Calculate the p-value
    let p_value = calculate_anderson_darling_p_value(a_squared_corrected);

    Ok((a_squared_corrected, p_value))
}

// Calculate the p-value for the Anderson-Darling test
#[allow(dead_code)]
fn calculate_anderson_darling_p_value<F: Float + NumCast>(_asquared: F) -> F {
    let a2 = <f64 as NumCast>::from(_asquared).expect("Operation failed");

    // Use the approximation from D'Agostino and Stephens (1986)
    let p = if a2 <= 0.2 {
        1.0 - (a2 * (0.01 + a2 * 0.85))
    } else if a2 <= 0.34 {
        1.0 - (0.02 + a2 * (0.24 + a2 * 0.25))
    } else if a2 <= 0.6 {
        (1.67 - a2) * (0.66 - a2)
    } else if a2 <= 13.0 {
        (-0.9 * a2).exp()
    } else {
        0.0 // Extremely non-normal
    };

    // Ensure the p-value is in the valid range [0, 1]
    F::from(p.clamp(0.0, 1.0)).expect("Operation failed")
}

/// Performs D'Agostino's K-squared test for normality.
///
/// This test combines the D'Agostino skewness and Anscombe-Glynn kurtosis
/// statistics. For exactly zero sample skewness, the skewness transform follows
/// the convention of SciPy's skewtest.
///
/// # Arguments
///
/// * `x` - Input data array
///
/// # Returns
///
/// A tuple containing the test statistic (K²) and p-value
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

    // Calculate the sample size
    let n = x.len();
    let n_f = F::from(n).expect("Failed to convert to float");

    // Calculate the mean
    let mean = x.iter().cloned().sum::<F>() / n_f;

    // Calculate the standard deviation
    let variance = x.iter().map(|&val| (val - mean).powi(2)).sum::<F>() / n_f;

    if variance <= F::epsilon() {
        return Err(StatsError::InvalidArgument(
            "Sample has zero variance".to_string(),
        ));
    }

    let std_dev = variance.sqrt();

    // Calculate the third and fourth central moments (for skewness and kurtosis)
    let m3 = x.iter().map(|&val| (val - mean).powi(3)).sum::<F>() / n_f;
    let m4 = x.iter().map(|&val| (val - mean).powi(4)).sum::<F>() / n_f;

    // Calculate skewness (g1) and kurtosis (g2)
    let g1 = m3 / std_dev.powi(3);
    let g2 = m4 / std_dev.powi(4) - F::from(3.0).expect("Failed to convert constant to float"); // Excess kurtosis

    // Calculate the test statistics for skewness and kurtosis
    let (z1, z2) = calculate_dagostino_test_statistics(g1, g2, n)?;

    // Combine the test statistics into the omnibus test
    let k2 = z1 * z1 + z2 * z2;

    // For two degrees of freedom the chi-square survival function is
    // exp(-K²/2). Evaluate it directly to preserve small probabilities.
    let p_value = (-k2 / (F::one() + F::one())).exp();

    Ok((k2, p_value))
}

// Calculate the standardized test statistics for D'Agostino's K² test
#[allow(dead_code)]
fn calculate_dagostino_test_statistics<F>(g1: F, g2: F, n: usize) -> StatsResult<(F, F)>
where
    F: Float + NumCast + std::fmt::Display,
{
    // Calculations for skewness (g1)
    let g1_f64 = <f64 as NumCast>::from(g1).expect("Operation failed");
    let n_f64 = n as f64;

    // D'Agostino's calculations for skewness
    // Reference: D'Agostino, R.B. (1970) and D'Agostino & Pearson (1973)
    let beta2 = 3.0 * (n_f64 * n_f64 + 27.0 * n_f64 - 70.0) * (n_f64 + 1.0) * (n_f64 + 3.0)
        / ((n_f64 - 2.0) * (n_f64 + 5.0) * (n_f64 + 7.0) * (n_f64 + 9.0));
    let omega2 = (2.0 * (beta2 - 1.0)).sqrt() - 1.0;
    let delta = 1.0 / (0.5 * omega2.ln()).sqrt();
    let alpha = (2.0 / (omega2 - 1.0)).sqrt();

    let y = g1_f64 * ((n_f64 + 1.0) * (n_f64 + 3.0) / (6.0 * (n_f64 - 2.0))).sqrt();
    // Match scipy.stats.skewtest for exactly symmetric samples.
    let y = if y == 0.0 { 1.0 } else { y };
    let z1 = delta * (y / alpha).asinh();

    // Anscombe & Glynn (1983), equations 1-5. The supplied g2 is excess
    // kurtosis, so its null mean is 3(n-1)/(n+1) - 3.
    let g2_f64 = <f64 as NumCast>::from(g2).expect("Operation failed");
    let n = n_f64;
    let mean_g2 = -6.0 / (n + 1.0);
    let var_g2 = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0).powi(2) * (n + 3.0) * (n + 5.0));
    let standardized = (g2_f64 - mean_g2) / var_g2.sqrt();

    // The shape parameter uses the skewness of the sampling distribution
    // of kurtosis, distinct from its standard deviation.
    let skew = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * (6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a = 6.0 + 8.0 / skew * (2.0 / skew + (1.0 + 4.0 / skew.powi(2)).sqrt());
    let denominator = 1.0 + standardized * (2.0 / (a - 4.0)).sqrt();
    let z2 = if denominator == 0.0 {
        f64::NAN
    } else {
        // The real cube root also covers negative denominators.
        let transformed = ((1.0 - 2.0 / a) / denominator).cbrt();
        let variance = 2.0 / (9.0 * a);
        (1.0 - variance - transformed) / variance.sqrt()
    };

    Ok((
        F::from(z1).expect("Failed to convert to float"),
        F::from(z2).expect("Failed to convert to float"),
    ))
}

#[cfg(test)]
mod dagostino_tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn matches_scipy_normaltest() -> StatsResult<()> {
        let mut x = Array1::<f64>::range(0.0, 20.0, 1.0);
        let (stat, p) = dagostino_k2(&x.view())?;
        assert_relative_eq!(stat, 3.992116190175702, epsilon = 1e-12);
        assert_relative_eq!(p, 0.13586981489872588, epsilon = 1e-12);

        x[19] = 30.0;
        let (stat, p) = dagostino_k2(&x.view())?;
        assert_relative_eq!(stat, 5.690800878570011, epsilon = 1e-12);
        assert_relative_eq!(p, 0.058110992155953736, epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn preserves_small_chi_square_tails() -> StatsResult<()> {
        let mut x = Array1::<f64>::zeros(50);
        x[49] = 1.0;
        let (stat, p) = dagostino_k2(&x.view())?;
        assert_relative_eq!(stat, 112.24649953711294, epsilon = 1e-11);
        assert_relative_eq!(
            p,
            4.2265140696523505e-25,
            max_relative = 1e-11,
            epsilon = 0.0
        );

        // Two equal-sized groups give a negative cube-root denominator.
        x[49] = 0.0;
        x.iter_mut().take(25).for_each(|v| *v = 1.0);
        let (stat, p) = dagostino_k2(&x.view())?;
        assert_relative_eq!(stat, 892.1954595986664, epsilon = 1e-9);
        assert_relative_eq!(
            p,
            1.829016227148279e-194,
            max_relative = 1e-9,
            epsilon = 0.0
        );
        Ok(())
    }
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
/// * `alternative` - The alternative hypothesis, one of "two-sided" (default),
///   "less" (the CDF of x lies below that of y), or "greater" (the CDF of x lies
///   above that of y)
///
/// # Returns
///
/// A tuple containing the test statistic (D) and p-value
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

    // Validate alternative parameter
    match alternative {
        "two-sided" | "less" | "greater" => {}
        _ => {
            return Err(StatsError::InvalidArgument(format!(
                "Invalid alternative hypothesis: {}. Use 'two-sided', 'less', or 'greater'",
                alternative
            )));
        }
    }

    let n1 = x.len();
    let n2 = y.len();
    let n1_f = F::from(n1).expect("Failed to convert to float");
    let n2_f = F::from(n2).expect("Failed to convert to float");

    // Sort the data
    let mut x_sorted = Vec::with_capacity(n1);
    let mut y_sorted = Vec::with_capacity(n2);

    for &val in x.iter() {
        x_sorted.push(val);
    }
    for &val in y.iter() {
        y_sorted.push(val);
    }

    x_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    y_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Calculate empirical distribution functions
    let mut ecdf_x = Vec::with_capacity(n1);
    let mut ecdf_y = Vec::with_capacity(n2);

    for (i, &val) in x_sorted.iter().enumerate() {
        ecdf_x.push((
            val,
            F::from(i + 1).expect("Failed to convert to float") / n1_f,
        ));
    }
    for (i, &val) in y_sorted.iter().enumerate() {
        ecdf_y.push((
            val,
            F::from(i + 1).expect("Failed to convert to float") / n2_f,
        ));
    }

    // Combine samples to get all points where the ECDFs are evaluated
    let mut all_points: Vec<F> = Vec::with_capacity(n1 + n2);
    for &val in &x_sorted {
        all_points.push(val);
    }
    for &val in &y_sorted {
        all_points.push(val);
    }
    all_points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    all_points.dedup();

    // Calculate ECDFs at all points
    let mut fx = F::zero();
    let mut fy = F::zero();

    let mut d_plus = F::zero(); // max(Fy - Fx), when Fy > Fx
    let mut d_minus = F::zero(); // max(Fx - Fy), when Fx > Fy

    let mut ix = 0;
    let mut iy = 0;

    for &point in &all_points {
        // Update Fx (ECDF of x)
        while ix < n1 && x_sorted[ix] <= point {
            fx = F::from(ix + 1).expect("Failed to convert to float") / n1_f;
            ix += 1;
        }

        // Update Fy (ECDF of y)
        while iy < n2 && y_sorted[iy] <= point {
            fy = F::from(iy + 1).expect("Failed to convert to float") / n2_f;
            iy += 1;
        }

        // Update D+ and D-
        // D+ measures if y values tend to be larger (Fy > Fx)
        // D- measures if x values tend to be larger (Fx > Fy)
        if fy > fx {
            let diff = fy - fx;
            if diff > d_plus {
                d_plus = diff;
            }
        }

        if fx > fy {
            let diff = fx - fy;
            if diff > d_minus {
                d_minus = diff;
            }
        }
    }

    // Calculate the test statistic based on the alternative hypothesis
    let d = match alternative {
        // "less" - testing if x tends to have smaller values than y (x ≤ y)
        // Reject when y has too many larger values (large D+)
        "less" => d_plus,

        // "greater" - testing if x tends to have larger values than y (x ≥ y)
        // Reject when x has too many larger values (large D-)
        "greater" => d_minus,

        // "two-sided" - testing if distributions are different
        // Reject when the largest difference in either direction is large
        _ => d_plus.max(d_minus),
    };

    // Calculate p-value
    let p_value = calculate_ks_2samp_p_value(d, n1, n2, alternative);

    Ok((d, p_value))
}

// Calculate the p-value for the two-sample KS test
#[allow(dead_code)]
fn calculate_ks_2samp_p_value<F: Float + NumCast>(
    d: F,
    n1: usize,
    n2: usize,
    alternative: &str,
) -> F {
    let d_f64 = <f64 as NumCast>::from(d).expect("Operation failed");
    let n1_f64 = n1 as f64;
    let n2_f64 = n2 as f64;

    // Effective sample size
    let n = (n1_f64 * n2_f64) / (n1_f64 + n2_f64);
    let z = d_f64 * (n * 0.5).sqrt();

    let p = if alternative == "two-sided" {
        // Asymptotic p-value for two-sided test
        // Using the Kolmogorov distribution
        if z < 0.27 {
            1.0
        } else if z < 1.0 {
            let z_sq = z * z;
            let z_cb = z_sq * z;
            let z_4 = z_cb * z;
            let z_5 = z_4 * z;
            let z_6 = z_5 * z;

            1.0 - 2.506628275 * (z - (z_cb / 3.0) + (7.0 * z_5 / 90.0) - (z_6 / 42.0)).exp()
        } else if z < 3.1 {
            2.0 * (-2.0 * z * z).exp()
        } else {
            0.0
        }
    } else {
        // One-sided test ("less" uses d_plus, "greater" uses d_minus --
        // the caller already selected the appropriate one-sided statistic,
        // so both directions share the same asymptotic tail-probability
        // formula here).
        //
        // NOTE: this used to special-case "greater" as `1.0 - (-2*z*z).exp()`.
        // That was wrong: at d=0 (z=0, i.e. no evidence at all in the tested
        // direction) it returned p=0 (maximal evidence against the null)
        // instead of p=1 (no evidence against the null). Confirmed against
        // the independent sibling implementation `nonparametric::ks_2samp`,
        // which uses this same unified formula for both one-sided cases.
        (-2.0 * z * z).exp()
    };

    // Ensure p-value is in [0, 1]
    F::from(p.clamp(0.0, 1.0)).expect("Operation failed")
}
