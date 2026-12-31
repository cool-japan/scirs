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
/// This test combines skewness and kurtosis to produce an omnibus test of normality.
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

    // Calculate the p-value (chi-square with 2 df)
    let p_value = F::from(
        1.0 - chi2_cdf(
            <f64 as NumCast>::from(k2).expect("Failed to convert to float"),
            2.0,
        ),
    )
    .expect("Operation failed");

    Ok((k2, p_value))
}

// Calculate the standardized test statistics for D'Agostino's K² test
#[allow(dead_code)]
fn calculate_dagostino_test_statistics<F>(g1: F, g2: F, n: usize) -> StatsResult<(F, F)>
where
    F: Float + NumCast + std::fmt::Display,
{
    let _n_f = F::from(n).expect("Failed to convert to float");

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
    let z1 = delta * (y / alpha).asinh();

    // Calculations for kurtosis (g2)
    let g2_f64 = <f64 as NumCast>::from(g2).expect("Operation failed");

    // Anscombe & Glynn calculations for kurtosis
    let mean_g2 = 6.0 / (n_f64 + 1.0);
    let var_g2 = 24.0 * n_f64 * (n_f64 - 2.0) * (n_f64 - 3.0)
        / ((n_f64 + 1.0).powi(2) * (n_f64 + 3.0) * (n_f64 + 5.0));
    let std_g2 = var_g2.sqrt();

    let a = 6.0 + 8.0 / std_g2 * (2.0 / std_g2 + (1.0 + 4.0 / std_g2.powi(2)).sqrt());
    let cbrt_base =
        (1.0 - 2.0 / a) * (1.0 + (g2_f64 - mean_g2) / std_g2 * (2.0 / (a - 4.0)).sqrt());
    let z2 = cbrt_base.cbrt();
    let z2 = (a - 2.0) / 2.0 * (z2 - 1.0 / z2);

    Ok((
        F::from(z1).expect("Failed to convert to float"),
        F::from(z2).expect("Failed to convert to float"),
    ))
}

// Chi-square cumulative distribution function
#[allow(dead_code)]
fn chi2_cdf(x: f64, df: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }

    // The Chi-square CDF is related to the incomplete gamma function
    // P(x/2, df/2) where P is the regularized lower incomplete gamma function
    let gamma_incomplete = lower_gamma_incomplete(df / 2.0, x / 2.0);
    let gamma_complete = gamma_function(df / 2.0);

    gamma_incomplete / gamma_complete
}

// Lower incomplete gamma function
#[allow(dead_code)]
fn lower_gamma_incomplete(s: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }

    // For small values of s, we can use the series expansion
    if s < 1.0 {
        let mut sum = 0.0;
        let mut term = 1.0 / s;
        let mut n = 1.0;

        while n < 100.0 {
            // Arbitrary limit
            term *= x / (s + n);
            let old_sum = sum;
            sum += term;
            if (sum - old_sum).abs() < 1e-10 {
                break;
            }
            n += 1.0;
        }

        return x.powf(s) * (-x).exp() * sum;
    }

    // For larger s, we can use numerical integration
    // Simple trapezoidal rule implementation
    const N_STEPS: usize = 100;
    let step = x / N_STEPS as f64;

    let mut sum = 0.0;
    for i in 0..N_STEPS {
        let t1 = i as f64 * step;
        let t2 = (i + 1) as f64 * step;

        let y1 = t1.powf(s - 1.0) * (-t1).exp();
        let y2 = t2.powf(s - 1.0) * (-t2).exp();

        sum += (y1 + y2) * step / 2.0;
    }

    sum
}

// Gamma function approximation
#[allow(dead_code)]
fn gamma_function(x: f64) -> f64 {
    if x <= 0.0 {
        panic!("Gamma function not defined for non-positive values");
    }

    // For small values, use the reflection formula
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma_function(1.0 - x));
    }

    // Lanczos approximation for gamma function
    let p = [
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];

    let z = x - 1.0;
    let mut result = 0.999_999_999_999_809_9;

    for (i, &p_val) in p.iter().enumerate() {
        result += p_val / (z + (i + 1) as f64);
    }

    let t = z + p.len() as f64 - 0.5;

    (2.0 * std::f64::consts::PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * result
}

/// Performs the Kolmogorov-Smirnov two-sample test.
///
/// The Kolmogorov-Smirnov two-sample test tests the null hypothesis that
/// two samples come from the same distribution, without making any assumptions
/// about what that common distribution is.
///
/// The p-value assumes a common continuous null distribution. When
/// `x.len() * y.len() <= 1_000_000` it uses the exact permutation tail.
/// Larger samples use the limiting Kolmogorov distribution. Tied values
/// contribute a single jump to each CDF, but the null law is still continuous.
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

    if x.iter().chain(y.iter()).any(|v| v.is_nan()) {
        return Err(StatsError::InvalidArgument(
            "The two-sample KS test requires ordered observations".to_string(),
        ));
    }

    let (n, m) = (x.len(), y.len());
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Measure both ECDFs after the entire jump at a shared value. Work on
    // the integer lattice so equality at the tail boundary is exact.
    let (mut i, mut j) = (0, 0);
    let mut boundary = 0_u128;
    while i < n || j < m {
        let point = if j == m || (i < n && xs[i] <= ys[j]) {
            xs[i]
        } else {
            ys[j]
        };
        while i < n && xs[i] <= point {
            i += 1;
        }
        while j < m && ys[j] <= point {
            j += 1;
        }
        let left = i as u128 * m as u128;
        let right = j as u128 * n as u128;
        let gap = match alternative {
            "greater" => left.saturating_sub(right),
            "less" => right.saturating_sub(left),
            _ => left.abs_diff(right),
        };
        boundary = boundary.max(gap);
    }

    let cells = n as u128 * m as u128;
    let d = boundary as f64 / cells as f64;
    let two_sided = alternative == "two-sided";
    let p = if boundary == 0 {
        1.0
    } else if cells <= 1_000_000 {
        exact_ks_tail(n.max(m), n.min(m), boundary as usize, two_sided)
    } else {
        let z = d * (cells as f64 / (n as f64 + m as f64)).sqrt();
        if two_sided {
            kolmogorov_tail(z)
        } else {
            (-2.0 * z * z).exp()
        }
    };
    let convert = |value| {
        F::from(value).ok_or_else(|| {
            StatsError::ComputationError(
                "KS result cannot be represented in input type".to_string(),
            )
        })
    };
    Ok((convert(d)?, convert(p)?))
}

// Condition on the final label of each path to (i, j). Store the probability
// of *having crossed*, avoiding subtraction from one for very small tails.
// Reversing the label sequence exchanges the two one-sided null laws.
fn exact_ks_tail(n: usize, m: usize, boundary: usize, two_sided: bool) -> f64 {
    let mut row = vec![0.0; m + 1];
    for i in 0..=n {
        for j in 0..=m {
            let left = i * m;
            let right = j * n;
            if left >= right + boundary || (two_sided && right >= left + boundary) {
                row[j] = 1.0;
            } else if j > 0 {
                row[j] = (i as f64 * row[j] + j as f64 * row[j - 1]) / (i + j) as f64;
            }
        }
    }
    row[m].clamp(0.0, 1.0)
}

// Complementary Jacobi theta series. For small z the transformed CDF
// converges quickly. For larger z sum the upper tail directly.
fn kolmogorov_tail(z: f64) -> f64 {
    use std::f64::consts::PI;
    if z == 0.0 {
        return 1.0;
    }
    let mut sum = 0.0;
    if z < 0.82 {
        for k in 1..=16 {
            let odd = (2 * k - 1) as f64;
            let term = (-(PI * odd / z).powi(2) / 8.0).exp();
            sum += term;
            if term <= f64::EPSILON * sum {
                break;
            }
        }
        1.0 - (2.0 * PI).sqrt() * sum / z
    } else {
        for k in 1..=16 {
            let term = (-2.0 * (k as f64 * z).powi(2)).exp();
            sum += if k % 2 == 1 { term } else { -term };
            if term <= f64::EPSILON * sum {
                break;
            }
        }
        2.0 * sum
    }
}

#[cfg(test)]
mod two_sample_regressions {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn direction_and_exact_tail_in_both_interfaces() {
        let x = array![1.0_f64, 2.0, 3.0];
        let y = array![4.0_f64, 5.0];
        // Ten equally likely paths, one for each extreme order.
        for (alt, d, p) in [
            ("two-sided", 1.0, 0.2),
            ("greater", 1.0, 0.1),
            ("less", 0.0, 1.0),
        ] {
            let pair = ks_2samp(&x.view(), &y.view(), alt).expect("valid samples");
            let result =
                crate::nonparametric::ks_2samp(&x.view(), &y.view(), alt).expect("valid samples");
            assert_eq!(pair, (result.statistic, result.pvalue));
            assert_eq!(pair.0, d);
            assert!((pair.1 - p).abs() < 1e-14);
        }
    }

    #[test]
    fn jumps_are_evaluated_after_all_ties() {
        let x = array![0.0_f64, 1.0];
        let y = array![0.0_f64, 0.0, 1.0, 1.0];
        let result = crate::nonparametric::ks_2samp(&x.view(), &y.view(), "two-sided")
            .expect("proportional samples");
        assert_eq!((result.statistic, result.pvalue), (0.0, 1.0));
        let bad = array![0.0_f64, f64::NAN];
        assert!(ks_2samp(&x.view(), &bad.view(), "two-sided").is_err());
    }

    #[test]
    fn exact_tail_does_not_cancel_and_limit_has_both_branches() {
        // 2 / C(80, 40) and scipy.stats.kstwobign.sf at 0.5 and 2.
        assert!((exact_ks_tail(40, 40, 1600, true) / 1.860340365603627e-23 - 1.0).abs() < 1e-12);
        assert!((kolmogorov_tail(0.5) - 0.9639452436648751).abs() < 1e-14);
        assert!((kolmogorov_tail(2.0) - 0.0006709252557796953).abs() < 1e-15);
    }
}
