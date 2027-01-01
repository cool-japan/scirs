//! Analysis of variance (ANOVA) tests
//!
//! This module provides functions for performing ANOVA tests
//! to analyze the differences among group means.

use super::studentized_range::studentized_range_sf;
use crate::error::{StatsError, StatsResult};
use crate::mean;
use crate::rank_tests::from_f64;
use crate::regression::stat_tests::f_test_p_value;
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

/// Result of a one-way ANOVA test
#[derive(Debug, Clone)]
pub struct AnovaResult<F> {
    /// F-statistic of the test
    pub f_statistic: F,
    /// p-value of the test
    pub p_value: F,
    /// Degrees of freedom for treatments (between groups)
    pub df_treatment: usize,
    /// Degrees of freedom for error (within groups)
    pub df_error: usize,
    /// Sum of squares for treatments
    pub ss_treatment: F,
    /// Sum of squares for error
    pub ss_error: F,
    /// Mean square for treatments
    pub ms_treatment: F,
    /// Mean square for error
    pub ms_error: F,
    /// Total sum of squares
    pub ss_total: F,
}

/// Perform a one-way ANOVA test.
///
/// # Arguments
///
/// * `groups` - A slice of arrays, where each array contains the data for a group
///
/// # Returns
///
/// * An `AnovaResult` struct containing the test statistics
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::tests::anova::one_way_anova;
///
/// // Create three groups for comparison
/// let group1 = array![85.0, 82.0, 78.0, 88.0, 91.0];
/// let group2 = array![76.0, 80.0, 82.0, 84.0, 79.0];
/// let group3 = array![91.0, 89.0, 93.0, 87.0, 90.0];
///
/// // Perform one-way ANOVA
/// let groups = [&group1.view(), &group2.view(), &group3.view()];
/// let anova_result = one_way_anova(&groups).expect("Test: operation failed");
///
/// println!("F-statistic: {}", anova_result.f_statistic);
/// println!("p-value: {}", anova_result.p_value);
///
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant_differences = anova_result.p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn one_way_anova<F>(groups: &[&ArrayView1<F>]) -> StatsResult<AnovaResult<F>>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + Debug
        + std::fmt::Display
        + scirs2_core::simd_ops::SimdUnifiedOps,
{
    // Check if there are at least two groups
    if groups.len() < 2 {
        return Err(StatsError::InvalidArgument(
            "At least two groups are required for ANOVA".to_string(),
        ));
    }

    // Check if any group is empty
    for (i, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(StatsError::InvalidArgument(format!(
                "Group {} is empty",
                i + 1
            )));
        }
    }

    // Calculate the total number of observations
    let n_total = groups.iter().map(|group| group.len()).sum::<usize>();

    // Check if there's enough data for the analysis
    if n_total <= groups.len() {
        return Err(StatsError::InvalidArgument(
            "Not enough data for ANOVA (need more observations than groups)".to_string(),
        ));
    }

    // Calculate the overall mean of all observations
    let mut all_values = Array1::<F>::zeros(n_total);
    let mut index = 0;
    for group in groups {
        for &value in group.iter() {
            all_values[index] = value;
            index += 1;
        }
    }
    let grand_mean = mean(&all_values.view())?;

    // Calculate means for each group
    let mut group_means = Vec::with_capacity(groups.len());
    let mut groupsizes = Vec::with_capacity(groups.len());

    for group in groups {
        group_means.push(mean(group)?);
        groupsizes.push(group.len());
    }

    // Calculate sum of squares
    let mut ss_treatment = F::zero();
    let mut ss_error = F::zero();
    let mut ss_total = F::zero();

    // Calculate treatment sum of squares
    for (&group_mean, &groupsize) in group_means.iter().zip(groupsizes.iter()) {
        let size_f = F::from(groupsize).expect("Failed to convert to float");
        ss_treatment = ss_treatment + size_f * (group_mean - grand_mean).powi(2);
    }

    // Calculate error and total sum of squares
    for (group, &group_mean) in groups.iter().zip(group_means.iter()) {
        for &value in group.iter() {
            ss_error = ss_error + (value - group_mean).powi(2);
            ss_total = ss_total + (value - grand_mean).powi(2);
        }
    }

    // Degrees of freedom
    let df_treatment = groups.len() - 1;
    let df_error = n_total - groups.len();

    // Mean squares
    let ms_treatment = ss_treatment / F::from(df_treatment).expect("Failed to convert to float");
    let ms_error = ss_error / F::from(df_error).expect("Failed to convert to float");

    // F-statistic
    let f_statistic = ms_treatment / ms_error;

    // Calculate p-value using F-distribution
    let p_value = f_test_p_value(f_statistic, df_treatment, df_error);

    Ok(AnovaResult {
        f_statistic,
        p_value,
        df_treatment,
        df_error,
        ss_treatment,
        ss_error,
        ms_treatment,
        ms_error,
        ss_total,
    })
}

/// One entry per pair of groups:
/// (group1_index, group2_index, |mean difference|, p-value, significant)
pub type TukeyHSDResult<F> = Vec<(usize, usize, F, F, bool)>;

/// Perform Tukey's HSD (Honestly Significant Difference) post-hoc test.
///
/// This test is used after ANOVA to determine which specific groups' means are
/// different from each other.
///
/// # Arguments
///
/// * `groups` - A slice of arrays, where each array contains the data for a group
/// * `alpha` - Significance level between 0 and 1 (e.g., 0.05)
///
/// # Returns
///
/// * A vector of tuples, each containing (group1_index, group2_index,
///   |mean_difference|, p_value, significant). The p-values come from the
///   studentized range distribution with the Tukey-Kramer standard error for
///   unequal group sizes, as in `scipy.stats.tukey_hsd`; `significant` means
///   `p_value <= alpha`.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::tests::anova::{one_way_anova, tukey_hsd};
///
/// // Create three groups for comparison
/// let group1 = array![85.0, 82.0, 78.0, 88.0, 91.0];
/// let group2 = array![76.0, 80.0, 82.0, 84.0, 79.0];
/// let group3 = array![91.0, 89.0, 93.0, 87.0, 90.0];
///
/// // Perform one-way ANOVA
/// let groups = [&group1.view(), &group2.view(), &group3.view()];
/// let anova_result = one_way_anova(&groups).expect("Test: operation failed");
///
/// // If ANOVA shows significant differences, perform Tukey's HSD
/// if anova_result.p_value < 0.05 {
///     let tukey_results = tukey_hsd(&groups, 0.05).expect("Test: operation failed");
///     
///     for (i, j, diff, p, sig) in tukey_results {
///         println!(
///             "Group {} vs Group {}: Difference = {:.2}, p = {:.4}, Significant = {}",
///             i + 1, j + 1, diff, p, sig
///         );
///     }
/// }
/// ```
#[allow(dead_code)]
pub fn tukey_hsd<F>(groups: &[&ArrayView1<F>], alpha: F) -> StatsResult<TukeyHSDResult<F>>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + Debug
        + std::fmt::Display
        + scirs2_core::simd_ops::SimdUnifiedOps,
{
    // Check if there are at least two groups
    if groups.len() < 2 {
        return Err(StatsError::InvalidArgument(
            "At least two groups are required for Tukey's HSD".to_string(),
        ));
    }

    if !(alpha > F::zero() && alpha < F::one()) {
        return Err(StatsError::InvalidArgument(
            "Alpha must be between 0 and 1".to_string(),
        ));
    }

    // Perform one-way ANOVA first to get the mean square error
    let anova_result = one_way_anova(groups)?;

    // Calculate group means
    let mut group_means = Vec::with_capacity(groups.len());
    let mut groupsizes = Vec::with_capacity(groups.len());

    for group in groups {
        group_means.push(mean(group)?);
        groupsizes.push(F::from(group.len()).expect("Test: operation failed"));
    }

    let mut results = Vec::new();

    // Compare each pair of groups
    for i in 0..groups.len() {
        for j in (i + 1)..groups.len() {
            // Calculate mean difference
            let mean_diff = (group_means[i] - group_means[j]).abs();

            // Calculate the standard error for this comparison
            let harmonic_mean_n = (F::from(2.0).expect("Failed to convert constant to float")
                * groupsizes[i]
                * groupsizes[j])
                / (groupsizes[i] + groupsizes[j]);
            let std_error = (anova_result.ms_error / harmonic_mean_n).sqrt();

            // Without any within-group variation 0/0 would be undefined: equal
            // means are no evidence of a difference.
            let q_stat = if mean_diff == F::zero() {
                F::zero()
            } else {
                mean_diff / std_error
            };

            let p_value: F = from_f64(studentized_range_sf(
                <f64 as NumCast>::from(q_stat).unwrap_or(f64::NAN),
                groups.len() as f64,
                anova_result.df_error as f64,
            ));
            let significant = p_value <= alpha;

            // Store the result
            results.push((i, j, mean_diff, p_value, significant));
        }
    }

    Ok(results)
}
