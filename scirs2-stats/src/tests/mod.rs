//! Statistical tests module
//!
//! This module provides functions for statistical hypothesis testing,
//! following SciPy's `stats` module.

use crate::error::{StatsError, StatsResult};
use crate::rank_tests::{from_f64, ks, Tail};
use crate::tests::ttest::{Alternative, TTestResult};
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::numeric::{Float, NumCast};

// Export submodules
pub mod anova;
pub mod chi2_test;
pub mod homogeneity;
#[cfg(test)]
mod homogeneity_tests;
pub mod nonparametric;
#[cfg(test)]
mod nonparametric_tests;
pub mod normality;
#[cfg(test)]
mod normality_tests;
mod studentized_range;
mod swilk;
pub mod ttest;

// Re-export test functions
pub use anova::{one_way_anova, tukey_hsd};
pub use chi2_test::{chi2_gof, chi2_independence, chi2_yates};
pub use homogeneity::{bartlett, brown_forsythe, levene};
pub use nonparametric::{friedman, kruskal_wallis, mann_whitney, wilcoxon};
pub use normality::{anderson_darling, dagostino_k2, ks_2samp, shapiro_wilk};
pub use swilk::NormalScores;
// Re-export but rename to avoid conflicts with legacy functions
pub use ttest::{
    ttest_1samp as enhanced_ttest_1samp, ttest_ind as enhanced_ttest_ind, ttest_ind_from_stats,
    ttest_rel as enhanced_ttest_rel,
};

/// Perform a one-sample t-test.
///
/// # Arguments
///
/// * `x` - Input data
/// * `popmean` - Population mean for null hypothesis
/// * `alternative` - Alternative hypothesis about the mean of `x`
/// * `nan_policy` - "propagate" (NaN in, NaN out), "raise" (an error) or "omit" (NaN are
///   dropped)
///
/// # Returns
///
/// A [`TTestResult`] with the statistic, the p-value and the degrees of freedom
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::tests::ttest::{ttest_1samp, Alternative};
///
/// let data = array![5.1, 4.9, 6.2, 5.7, 5.5, 5.1, 5.2, 5.0];
/// let null_mean = 5.0;
///
/// // Test if the sample mean is significantly different from 5.0
/// let result = ttest_1samp(&data.view(), null_mean, Alternative::TwoSided, "propagate").expect("Test operation failed");
/// let t_stat = result.statistic;
/// let p_value = result.pvalue;
///
/// // t-statistic and p-value for a two-tailed test
/// println!("t-statistic: {}, p-value: {}", t_stat, p_value);
///
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn ttest_1samp<F>(
    x: &ArrayView1<F>,
    popmean: F,
    alternative: Alternative,
    nan_policy: &str,
) -> StatsResult<TTestResult<F>>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + std::marker::Send
        + std::marker::Sync
        + std::fmt::Display
        + 'static
        + scirs2_core::simd_ops::SimdUnifiedOps,
{
    // Delegate to the enhanced implementation
    crate::tests::ttest::ttest_1samp(x, popmean, alternative, nan_policy)
}

/// Perform a two-sample t-test.
///
/// # Arguments
///
/// * `x` - First input data
/// * `y` - Second input data
/// * `equal_var` - Whether to assume equal variances (Student) or not (Welch)
/// * `alternative` - Alternative hypothesis about mean(`x`) - mean(`y`)
/// * `nan_policy` - "propagate" (NaN in, NaN out), "raise" (an error) or "omit" (NaN are
///   dropped)
///
/// # Returns
///
/// A [`TTestResult`] with the statistic, the p-value and the degrees of freedom
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::tests::ttest::{ttest_ind, Alternative};
///
/// let group1 = array![5.1, 4.9, 6.2, 5.7, 5.5];
/// let group2 = array![4.8, 5.2, 5.1, 4.7, 4.9];
///
/// // Test if the means of two groups are significantly different
/// // First, assume equal variances (the default behavior in most statistical software)
/// let result = ttest_ind(&group1.view(), &group2.view(), true, Alternative::TwoSided, "propagate").expect("Test operation failed");
/// let t_stat = result.statistic;
/// let p_value = result.pvalue;
///
/// println!("Equal variances: t-statistic: {}, p-value: {}", t_stat, p_value);
///
/// // Now, without assuming equal variances (Welch's t-test)
/// let result_welch = ttest_ind(&group1.view(), &group2.view(), false, Alternative::TwoSided, "propagate").expect("Test operation failed");
/// let welch_t = result_welch.statistic;
/// let welch_p = result_welch.pvalue;
///
/// println!("Welch's t-test: t-statistic: {}, p-value: {}", welch_t, welch_p);
/// ```
#[allow(dead_code)]
pub fn ttest_ind<F>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    equal_var: bool,
    alternative: Alternative,
    nan_policy: &str,
) -> StatsResult<TTestResult<F>>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + std::marker::Send
        + std::marker::Sync
        + std::fmt::Display
        + 'static
        + scirs2_core::simd_ops::SimdUnifiedOps,
{
    crate::tests::ttest::ttest_ind(x, y, equal_var, alternative, nan_policy)
}

/// Perform a paired t-test.
///
/// # Arguments
///
/// * `x` - First input data
/// * `y` - Second input data
/// * `alternative` - Alternative hypothesis about the mean of `x - y`
/// * `nan_policy` - "propagate" (NaN in, NaN out), "raise" (an error) or "omit" (pairs
///   with a NaN are dropped)
///
/// # Returns
///
/// A [`TTestResult`] with the statistic, the p-value and the degrees of freedom
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::tests::ttest::{ttest_rel, Alternative};
///
/// // Data from paired measurements (e.g., before and after treatment)
/// let before = array![68.5, 70.2, 65.3, 72.1, 69.8];
/// let after = array![67.2, 68.5, 66.1, 70.3, 68.7];
///
/// // Test if there's a significant difference between paired measurements
/// let result = ttest_rel(&before.view(), &after.view(), Alternative::TwoSided, "propagate").expect("Test operation failed");
/// let t_stat = result.statistic;
/// let p_value = result.pvalue;
///
/// println!("Paired t-test: t-statistic: {}, p-value: {}", t_stat, p_value);
///
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn ttest_rel<F>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    alternative: Alternative,
    nan_policy: &str,
) -> StatsResult<TTestResult<F>>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + std::marker::Send
        + std::marker::Sync
        + std::fmt::Display
        + 'static
        + scirs2_core::simd_ops::SimdUnifiedOps,
{
    crate::tests::ttest::ttest_rel(x, y, alternative, nan_policy)
}

/// Perform a Kolmogorov-Smirnov test.
///
/// # Arguments
///
/// * `x` - Input data
/// * `cdf` - Theoretical cumulative distribution function
///
/// # Returns
///
/// * A tuple containing (statistic, p-value)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::{kstest, distributions};
///
/// // Test if data follows a normal distribution
/// let data = array![0.2, 0.5, -0.3, 0.1, -0.4, 0.3, -0.2, 0.0, 0.1, -0.1];
///
/// // Create a standard normal distribution
/// let normal = distributions::norm(0.0f64, 1.0).expect("Test operation failed");
///
/// // Perform the K-S test
/// let (ks_stat, p_value) = kstest(&data.view(), |x| normal.cdf(x)).expect("Test operation failed");
///
/// println!("KS test: statistic: {}, p-value: {}", ks_stat, p_value);
///
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let is_normal = p_value >= 0.05;
/// ```
#[allow(dead_code)]
pub fn kstest<F, G>(x: &ArrayView1<F>, cdf: G) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast,
    G: Fn(F) -> F,
{
    // Check if the input array is empty
    if x.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Input array cannot be empty".to_string(),
        ));
    }

    let probabilities = x.iter().map(|&v| cdf(v).to_f64().unwrap_or(f64::NAN));
    let (d, p) = ks::one_sample(probabilities.collect(), Tail::TwoSided)?;
    Ok((from_f64(d), from_f64(p)))
}

/// Perform a Shapiro-Wilk test for normality.
///
/// Royston's algorithm AS R94, the routine behind `scipy.stats.shapiro`
/// (W agrees with SciPy to about 1e-14 and the p-value to about 1e-10
/// relative). This function and [`shapiro_wilk`] are the same test.
///
/// # Arguments
///
/// * `x` - Input data (any order), 3 to 5000 finite values
///
/// # Returns
///
/// * A tuple containing (statistic, p-value)
///
/// # Errors
///
/// [`StatsError::InvalidArgument`] when `x` is empty, has fewer than 3 or
/// more than 5000 elements, contains NaN or an infinite value, or has zero
/// range (all values equal).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::shapiro;
///
/// // Test if data follows a normal distribution
/// let data = array![0.2, 0.5, -0.3, 0.1, -0.4, 0.3, -0.2, 0.0, 0.1, -0.1, 0.4, -0.5];
///
/// // Perform the Shapiro-Wilk test
/// let (w_stat, p_value) = shapiro(&data.view()).expect("Test operation failed");
///
/// println!("Shapiro-Wilk test: W statistic: {}, p-value: {}", w_stat, p_value);
/// assert!(w_stat > 0.0 && w_stat <= 1.0);
///
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let is_normal = p_value >= 0.05;
/// ```
pub fn shapiro<F>(x: &ArrayView1<F>) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    shapiro_wilk_with_scores(x, NormalScores::default())
}

/// Shapiro-Wilk test with a choice of the normal scores
///
/// The coefficients of the W statistic are built from the scores
/// `Phi^{-1}((i - 3/8) / (n + 1/4))`. [`shapiro`] and [`shapiro_wilk`] use
/// [`NormalScores::As111`]; pass [`NormalScores::Exact`] to reproduce
/// `scipy.stats.shapiro` of SciPy 1.18 and later to rounding accuracy. W differs
/// by at most about 1e-7 between the two, which matters for comparisons, not for
/// decisions.
///
/// # Arguments
///
/// * `x` - Input data (any order), 3 to 5000 finite values
/// * `scores` - How the normal scores are computed
///
/// # Returns
///
/// * A tuple containing (statistic, p-value)
///
/// # Errors
///
/// As [`shapiro`].
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::{shapiro_wilk_with_scores, NormalScores};
///
/// let data = array![0.0f64, 1.0, 2.0, 4.0, 8.0];
/// let (w, p) = shapiro_wilk_with_scores(&data.view(), NormalScores::Exact)
///     .expect("Test operation failed");
/// // scipy.stats.shapiro, SciPy 1.18
/// assert!((w - 0.912400656158813).abs() < 1e-14);
/// assert!((p - 0.482150530173392).abs() < 1e-12);
/// ```
pub fn shapiro_wilk_with_scores<F>(x: &ArrayView1<F>, scores: NormalScores) -> StatsResult<(F, F)>
where
    F: Float + NumCast,
{
    if x.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Input array cannot be empty".to_string(),
        ));
    }
    let data = x
        .iter()
        .map(|&v| <f64 as NumCast>::from(v))
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| {
            StatsError::InvalidArgument(
                "Shapiro-Wilk test input cannot be represented as f64".to_string(),
            )
        })?;
    let (w, p) = swilk::swilk(&data, scores)?;
    let to_f = |v: f64| {
        F::from(v).ok_or_else(|| {
            StatsError::ComputationError(format!(
                "Shapiro-Wilk result {v} cannot be represented in the input type"
            ))
        })
    };
    Ok((to_f(w)?, to_f(p)?))
}

/// Calculate the p-value for the Mann-Whitney U test
#[allow(dead_code)]
fn calculate_mann_whitney_p_value<F: Float + NumCast>(u: F, n1: usize, n2: usize) -> F {
    // For large samples (n1, n2 > 20), we can approximate the distribution with a normal distribution

    let n1_f = F::from(n1).expect("Failed to convert to float");
    let n2_f = F::from(n2).expect("Failed to convert to float");

    // Mean of the sampling distribution of U under the null hypothesis
    let mu_u = n1_f * n2_f / F::from(2.0).expect("Failed to convert constant to float");

    // Standard deviation of the sampling distribution of U
    let sigma_u = (n1_f * n2_f * (n1_f + n2_f + F::one())
        / F::from(12.0).expect("Failed to convert constant to float"))
    .sqrt();

    // Calculate z-score (with continuity correction)
    let z = (u - mu_u).abs() / sigma_u;

    // Convert z-score to p-value (two-tailed test)
    let z_f64 = <f64 as NumCast>::from(z).expect("Test operation failed");

    // The former code formed cdf = 1 - Q(z)/2 (0.5 for z < 0) and returned
    // 2 * (1 - cdf), i.e. Q(z) (1 for z < 0); kept as is, computed exactly.
    let p_tail = if z_f64 < 0.0 {
        1.0
    } else {
        scirs2_core::numeric::erf::norm_sf(z_f64)
    };
    let p_value = F::from(p_tail).expect("Test operation failed");

    // Ensure the p-value is in the valid range [0, 1]
    p_value.min(F::one()).max(F::zero())
}
