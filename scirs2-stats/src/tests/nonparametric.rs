//! Non-parametric statistical tests
//!
//! This module provides implementations of various non-parametric statistical tests,
//! including the Wilcoxon signed-rank test, Mann-Whitney U test, and the Kruskal-Wallis test.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::numeric::{Float, NumCast};
use statrs::function::gamma::gamma_ur;
use std::cmp::Ordering;

/// Performs the Wilcoxon signed-rank test for paired samples.
///
/// The Wilcoxon signed-rank test is a non-parametric statistical test that compares
/// two related samples to assess whether their population mean ranks differ. It's an
/// alternative to the paired t-test when the data cannot be assumed to be normally
/// distributed.
///
/// # Arguments
///
/// * `x` - First array of observations
/// * `y` - Second array of observations (paired with `x`)
/// * `zero_method` - How to handle zero differences: "wilcox" (default), "pratt", or "zsplit"
/// * `correction` - Whether to apply continuity correction
///
/// # Returns
///
/// The smaller of the positive and negative rank sums and a two-sided
/// p-value from a normal approximation with average ranks for ties.
/// The wilcox method discards zeros before ranking. Pratt includes zeros
/// in the ranking but omits their ranks from the test. The zsplit method
/// divides their ranks equally between the two sums.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::wilcoxon;
///
/// // Create two paired samples
/// let before = array![125.0, 115.0, 130.0, 140.0, 140.0, 115.0, 140.0, 125.0, 140.0, 135.0];
/// let after = array![110.0, 122.0, 125.0, 120.0, 140.0, 124.0, 123.0, 137.0, 135.0, 145.0];
///
/// // Perform the Wilcoxon signed-rank test
/// let (stat, p_value) = wilcoxon(&before.view(), &after.view(), "wilcox", true).expect("Operation failed");
///
/// println!("Wilcoxon signed-rank test: W = {}, p-value = {}", stat, p_value);
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn wilcoxon<F>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    zero_method: &str,
    correction: bool,
) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    wilcoxon_impl(x, y, zero_method, "two-sided", correction)
}

// Both public interfaces use the same signed ranks and normal approximation.
pub(crate) fn wilcoxon_impl<F: Float + NumCast>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    zero_method: &str,
    alternative: &str,
    correction: bool,
) -> StatsResult<(F, F)> {
    if x.is_empty() || y.is_empty() {
        return Err(StatsError::InvalidArgument(
            "Input arrays cannot be empty".to_string(),
        ));
    }
    if x.len() != y.len() {
        return Err(StatsError::DimensionMismatch(
            "Input arrays must have the same length for paired test".to_string(),
        ));
    }
    if !matches!(zero_method, "wilcox" | "pratt" | "zsplit") {
        return Err(StatsError::InvalidArgument(format!(
            "Unknown zero_method: {}. Use 'wilcox', 'pratt', or 'zsplit'",
            zero_method
        )));
    }
    if !matches!(alternative, "two-sided" | "less" | "greater") {
        return Err(StatsError::InvalidArgument(format!(
            "alternative must be 'two-sided', 'less', or 'greater', got '{}'",
            alternative
        )));
    }

    let mut differences: Vec<_> = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| a - b)
        .filter(|d| zero_method != "wilcox" || !d.is_zero())
        .collect();
    if differences.iter().any(|d| d.is_nan()) {
        return Ok((F::nan(), F::nan()));
    }
    differences.sort_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap_or(Ordering::Equal));

    let mut plus = 0.0_f64;
    let mut minus = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut start = 0;
    while start < differences.len() {
        let magnitude = differences[start].abs();
        let mut end = start + 1;
        while end < differences.len() && differences[end].abs() == magnitude {
            end += 1;
        }
        // The group occupies one-based ranks start+1 through end.
        let rank = (start + 1 + end) as f64 / 2.0;
        let size = (end - start) as f64;
        if !magnitude.is_zero() {
            for &d in &differences[start..end] {
                if d > F::zero() {
                    plus += rank;
                } else {
                    minus += rank;
                }
            }
            sum_sq += size * rank * rank;
        } else if zero_method == "zsplit" {
            plus += size * rank / 2.0;
            minus += size * rank / 2.0;
            sum_sq += size * rank * rank;
        }
        start = end;
    }
    if sum_sq == 0.0 {
        return Err(StatsError::InvalidArgument(
            "All differences are zero, cannot perform Wilcoxon test".to_string(),
        ));
    }

    // Each eligible rank r contributes r/2 to the null mean and r^2/4
    // to the variance. Using midranks accounts for ties directly.
    let delta = (plus - minus) / 2.0;
    let sd = sum_sq.sqrt() / 2.0;
    let cc = if correction { 0.5 } else { 0.0 };
    let (w, p) = match alternative {
        "less" => (plus, normal_cdf((delta + cc) / sd)),
        "greater" => (plus, scirs2_core::numeric::erf::norm_sf((delta - cc) / sd)),
        _ => {
            let z = if delta == 0.0 {
                0.0
            } else {
                (delta.abs() - cc) / sd
            };
            (plus.min(minus), 2.0 * normal_cdf(-z.abs()))
        }
    };
    Ok((
        F::from(w).expect("Failed to convert signed rank sum"),
        F::from(p).expect("Failed to convert p-value"),
    ))
}

/// Performs the Mann-Whitney U test for independent samples.
///
/// The Mann-Whitney U test (also known as Wilcoxon rank-sum test) is a non-parametric
/// test for assessing whether two independent samples come from the same distribution.
/// It's an alternative to the independent t-test when the data cannot be assumed to be
/// normally distributed.
///
/// # Arguments
///
/// * `x` - First array of observations
/// * `y` - Second array of observations
/// * `alternative` - Alternative hypothesis: "two-sided" (default), "less", or "greater"
/// * `use_continuity` - Whether to apply continuity correction
///
/// # Returns
///
/// A tuple containing the U statistic for sample x and the p-value from
/// a tie-corrected normal approximation.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::mann_whitney;
///
/// // Create two independent samples
/// let group1 = array![2.9, 3.0, 2.5, 2.6, 3.2, 2.8];
/// let group2 = array![3.8, 3.7, 3.9, 4.0, 4.2];
///
/// // Perform the Mann-Whitney U test
/// let (stat, p_value) = mann_whitney(&group1.view(), &group2.view(), "two-sided", true).expect("Operation failed");
///
/// println!("Mann-Whitney U test: U = {}, p-value = {}", stat, p_value);
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn mann_whitney<F>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    alternative: &str,
    use_continuity: bool,
) -> StatsResult<(F, F)>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + std::fmt::Debug
        + std::fmt::Display,
{
    crate::nonparametric::mann_whitney_impl(x, y, alternative, use_continuity)
}

/// Performs the Kruskal-Wallis H-test for independent samples.
///
/// The Kruskal-Wallis H-test is a non-parametric method for testing whether
/// samples originate from the same distribution. It is used for comparing
/// two or more independent samples of equal or different sizes.
///
/// # Arguments
///
/// * `samples` - A vector of arrays, where each array contains the observations for one group
///
/// # Returns
///
/// A tuple containing (H statistic, p-value)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::kruskal_wallis;
///
/// // Create three independent samples
/// let group1 = array![2.9, 3.0, 2.5, 2.6, 3.2];
/// let group2 = array![3.8, 3.7, 3.9, 4.0, 4.2];
/// let group3 = array![2.8, 3.4, 3.7, 2.2, 2.0];
///
/// // Perform the Kruskal-Wallis test
/// let samples = vec![group1.view(), group2.view(), group3.view()];
/// let (h, p_value) = kruskal_wallis(&samples).expect("Operation failed");
///
/// println!("Kruskal-Wallis H-test: H = {}, p-value = {}", h, p_value);
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn kruskal_wallis<F>(samples: &[ArrayView1<F>]) -> StatsResult<(F, F)>
where
    F: Float + std::iter::Sum<F> + std::ops::Div<Output = F> + NumCast + std::fmt::Display,
{
    // Check if there are at least two groups
    if samples.len() < 2 {
        return Err(StatsError::InvalidArgument(
            "At least two samples are required for Kruskal-Wallis test".to_string(),
        ));
    }

    // Check if any group is empty
    for (i, sample) in samples.iter().enumerate() {
        if sample.is_empty() {
            return Err(StatsError::InvalidArgument(format!(
                "Sample {} is empty",
                i
            )));
        }
    }

    // Combine all _samples into a single vector, keeping track of the group
    let mut all_values = Vec::new();
    let mut groupsizes = Vec::with_capacity(samples.len());

    for (group_idx, sample) in samples.iter().enumerate() {
        groupsizes.push(sample.len());
        for &value in sample.iter() {
            all_values.push((value, group_idx));
        }
    }

    // Sort all values
    all_values.sort_by(|a_, b_| a_.partial_cmp(b_).unwrap_or(Ordering::Equal));

    // Assign ranks, handling ties
    let n = all_values.len();
    let mut ranks = vec![F::zero(); n];
    let mut i = 0;
    while i < n {
        let current_value = all_values[i].0;
        let mut j = i;

        // Find the end of the tie group
        while j < n - 1 && all_values[j + 1].0 == current_value {
            j += 1;
        }

        // Calculate average rank for this tie group
        let avg_rank = F::from(i + j).expect("Failed to convert to float")
            / F::from(2.0).expect("Failed to convert constant to float")
            + F::one();

        // Assign ranks to all tied values
        for rank in ranks.iter_mut().take(j + 1).skip(i) {
            *rank = avg_rank;
        }

        i = j + 1;
    }

    // Calculate rank sums for each group
    let mut rank_sums = vec![F::zero(); samples.len()];
    for i in 0..n {
        let group = all_values[i].1;
        rank_sums[group] = rank_sums[group] + ranks[i];
    }

    // Calculate the H statistic
    let n_f = F::from(n).expect("Failed to convert to float");
    let mut h = F::zero();

    for (i, &rank_sum) in rank_sums.iter().enumerate() {
        let n_i = F::from(groupsizes[i]).expect("Failed to convert to float");
        h = h + (rank_sum * rank_sum) / n_i;
    }

    h = (F::from(12.0).expect("Failed to convert constant to float") / (n_f * (n_f + F::one())))
        * h
        - F::from(3.0).expect("Failed to convert constant to float") * (n_f + F::one());

    // Check for ties
    let mut tie_correction = F::one();
    let mut i = 0;
    while i < n {
        let current_value = all_values[i].0;
        let mut j = i;

        // Find the end of the tie group
        while j < n - 1 && all_values[j + 1].0 == current_value {
            j += 1;
        }

        // If there are ties, calculate the correction factor
        if j > i {
            let t = F::from(j - i + 1).expect("Failed to convert to float");
            tie_correction = tie_correction - (t.powi(3) - t) / (n_f.powi(3) - n_f);
        }

        i = j + 1;
    }

    // Apply tie correction if necessary
    if tie_correction < F::one() {
        h = h / tie_correction;
    }

    // Calculate p-value (chi-square distribution with k-1 degrees of freedom)
    let df = F::from(samples.len() - 1).expect("Operation failed");
    let p_value = chi_square_sf(h, df);

    Ok((h, p_value))
}

/// Performs the Friedman test for repeated measures.
///
/// The Friedman test is a non-parametric statistical test used to detect differences
/// in treatments across multiple test attempts. It is similar to the Kruskal-Wallis test,
/// but used for dependent samples (repeated measures design).
///
/// # Arguments
///
/// * `data` - A matrix where rows represent subjects and columns represent treatments/conditions
///
/// # Returns
///
/// A tuple containing (chi-square statistic, p-value)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_stats::friedman;
///
/// // Create a 2D array where each row is a subject and each column is a treatment
/// let data = array![
///     [7.0, 9.0, 8.0],
///     [6.0, 5.0, 7.0],
///     [9.0, 7.0, 6.0],
///     [8.0, 5.0, 6.0]
/// ];
///
/// // Perform the Friedman test
/// let (chi2, p_value) = friedman(&data.view()).expect("Operation failed");
///
/// println!("Friedman test: Chi² = {}, p-value = {}", chi2, p_value);
/// // For a significance level of 0.05, we would reject the null hypothesis if p < 0.05
/// let significant = p_value < 0.05;
/// ```
#[allow(dead_code)]
pub fn friedman<F>(data: &scirs2_core::ndarray::ArrayView2<F>) -> StatsResult<(F, F)>
where
    F: Float
        + std::iter::Sum<F>
        + std::ops::Div<Output = F>
        + NumCast
        + std::ops::AddAssign
        + std::fmt::Display,
{
    // Get the number of subjects (n) and treatments (k)
    let n = data.nrows();
    let k = data.ncols();

    // Check if there are at least 2 subjects and 2 treatments
    if n < 2 || k < 2 {
        return Err(StatsError::InvalidArgument(
            "At least 2 subjects and 2 treatments are required for Friedman test".to_string(),
        ));
    }

    // Rank data within each subject (row)
    let mut ranks = scirs2_core::ndarray::Array2::<F>::zeros((n, k));

    for i in 0..n {
        // Extract the row
        let row = data.row(i);

        // Create a vector of (value, column_index) pairs
        let mut rowdata = Vec::with_capacity(k);
        for j in 0..k {
            rowdata.push((row[j], j));
        }

        // Sort by value
        rowdata.sort_by(|a_, b_| a_.partial_cmp(b_).unwrap_or(Ordering::Equal));

        // Assign ranks, handling ties
        let mut rank_idx = 0;
        while rank_idx < k {
            let current_value = rowdata[rank_idx].0;
            let mut tied_idx = rank_idx;

            // Find the end of the tie group
            while tied_idx < k - 1 && rowdata[tied_idx + 1].0 == current_value {
                tied_idx += 1;
            }

            // Calculate average rank for this tie group
            let _tie_count = tied_idx - rank_idx + 1;
            let avg_rank = F::from(rank_idx + tied_idx).expect("Failed to convert to float")
                / F::from(2.0).expect("Failed to convert constant to float")
                + F::one();

            // Assign average rank to all tied values
            for data_item in rowdata.iter().take(tied_idx + 1).skip(rank_idx) {
                let col_idx = data_item.1;
                ranks[[i, col_idx]] = avg_rank;
            }

            // Move to the next group
            rank_idx = tied_idx + 1;
        }
    }

    // Calculate rank sums for each treatment (column)
    let mut rank_sums = vec![F::zero(); k];
    for j in 0..k {
        let mut col_sum = F::zero();
        for i in 0..n {
            col_sum += ranks[[i, j]];
        }
        rank_sums[j] = col_sum;
    }

    // Calculate the test statistic
    let n_f = F::from(n).expect("Failed to convert to float");
    let k_f = F::from(k).expect("Failed to convert to float");

    let mut sum_ranks_squared = F::zero();
    for &rank_sum in &rank_sums {
        sum_ranks_squared += rank_sum.powi(2);
    }

    let chi2 = (F::from(12.0).expect("Failed to convert constant to float")
        / (n_f * k_f * (k_f + F::one())))
        * sum_ranks_squared
        - F::from(3.0).expect("Failed to convert constant to float") * n_f * (k_f + F::one());

    // Calculate p-value (chi-square distribution with k-1 degrees of freedom)
    let df = k_f - F::one();
    let p_value = chi_square_sf(chi2, df);

    Ok((chi2, p_value))
}

// Helper function: standard normal CDF (`scirs2_core::numeric::erf`)
fn normal_cdf<F: Float + NumCast>(x: F) -> F {
    scirs2_core::numeric::erf::norm_cdf_generic(x)
}

// Helper function: Chi-square survival function (1 - CDF)
//
// `P(X^2 >= x) = Q(df/2, x/2)`, the regularized upper incomplete gamma
// function from `statrs::function::gamma::gamma_ur`, evaluated directly (no
// `1 - CDF` cancellation). Used by `kruskal_wallis` and `friedman`.
//
// The previous version was a normal approximation: for 1 < df <= 100 it used
// `z = (x/df - 1) * sqrt(df/2)`, which is not the Wilson-Hilferty transform at
// all (chi2 = 5.99 on 2 df, the textbook 5% critical value, gave p = 0.023),
// and the df > 100 branch divided by `1/sqrt(3*df)` instead of multiplying by
// `sqrt(9*df/2)`. Its `1 - normal_cdf` step also floored every p-value at the
// ~1e-7 accuracy of the Abramowitz-Stegun normal CDF approximation.
#[allow(dead_code)]
fn chi_square_sf<F: Float + NumCast>(x: F, df: F) -> F {
    let x_f64 = <f64 as NumCast>::from(x).expect("Operation failed");
    let df_f64 = <f64 as NumCast>::from(df).expect("Operation failed");

    if x_f64.is_nan() || df_f64.is_nan() {
        return F::nan();
    }

    if x_f64 <= 0.0 {
        return F::one();
    }

    // Degree of freedom must be positive (`gamma_ur` panics otherwise)
    if df_f64 <= 0.0 {
        return F::zero();
    }
    if x_f64.is_infinite() {
        return F::zero();
    }

    let p = gamma_ur(df_f64 / 2.0, x_f64 / 2.0).clamp(0.0, 1.0);

    F::from(p).expect("Failed to convert to float")
}

#[cfg(test)]
mod chi_square_sf_tests {
    use super::{chi_square_sf, friedman, kruskal_wallis};
    use scirs2_core::ndarray::{array, Array1};

    fn assert_close(got: f64, want: f64, max_relative: f64) {
        let relative = ((got - want) / want).abs();
        assert!(
            relative <= max_relative,
            "got {got:e}, want {want:e}, relative error {relative:e} > {max_relative:e}"
        );
    }

    /// `(x, df, P(X^2 >= x))`, mpmath references (50 digits). The old normal
    /// approximation gave 0.023 for the textbook 5% critical value 5.99 on 2 df.
    #[test]
    fn test_nonparametric_chi_square_sf_matches_high_precision_references() {
        let cases: &[(f64, f64, f64)] = &[
            (1.0, 1.0, 0.3173105078629141),
            (3.84, 1.0, 0.050043521248705103),
            (5.991464547107979, 2.0, 0.05),
            (6.95, 2.0, 0.03096183382317688),
            (10.0, 3.0, 0.018566135463043233),
            (100.0, 5.0, 5.2851483609432401e-20),
            (350.0, 300.0, 0.024730797264387422),
            (1000.0, 600.0, 1.6933836864708698e-22),
        ];
        for &(x, df, expected) in cases {
            assert_close(chi_square_sf(x, df), expected, 1e-9);
        }
        assert_eq!(chi_square_sf(0.0, 3.0), 1.0);
        assert_eq!(chi_square_sf(f64::INFINITY, 3.0), 0.0);
        assert_eq!(chi_square_sf(4.0, 0.0), 0.0);
        assert!(chi_square_sf(f64::NAN, 3.0).is_nan());
    }

    /// Both callers must now report the exact chi-square tail of their own
    /// statistic (checked against the mpmath value for that statistic).
    #[test]
    fn test_kruskal_wallis_and_friedman_use_exact_chi_square_tail() {
        let a: Array1<f64> = array![2.9, 3.0, 2.5, 2.6, 3.2];
        let b: Array1<f64> = array![3.8, 2.7, 4.0, 2.4];
        let c: Array1<f64> = array![2.8, 3.4, 3.7, 2.2, 2.0];
        let (h, p) = kruskal_wallis(&[a.view(), b.view(), c.view()]).expect("kruskal failed");
        // H = 0.7714285714285722 on 2 df; scipy.stats.kruskal gives the same.
        assert!((h - 0.771_428_571_428_571_4).abs() < 1e-9, "H = {h}");
        assert_close(p, (-h / 2.0).exp(), 1e-12);

        let data = array![
            [1.0, 2.0, 3.0],
            [1.0, 3.0, 2.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [1.0, 2.0, 3.0]
        ];
        let (chi2, p) = friedman(&data.view()).expect("friedman failed");
        // chi2 on 2 df: the survival function is exactly exp(-chi2/2).
        assert_close(p, (-chi2 / 2.0).exp(), 1e-12);
    }
}
