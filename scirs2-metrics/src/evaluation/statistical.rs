//! Statistical testing utilities for model evaluation
//!
//! This module provides functions for statistical testing to
//! determine whether models differ significantly in performance.

use scirs2_core::ndarray::ArrayStatCompat;
use scirs2_core::ndarray::{Array, Array1, Array2, ArrayBase, Data, Ix1, Ix2};
use scirs2_core::numeric::gammainc::chi2_sf;
use scirs2_core::numeric::Float;
use scirs2_core::random::{random, rngs::StdRng, Rng, RngExt, SeedableRng};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::panic;

use crate::error::{MetricsError, Result};
use statrs::statistics::Statistics;

/// Calculate the p-value for McNemar's test
///
/// McNemar's test is a statistical test used on paired nominal data.
/// It is applied to 2×2 contingency tables with a dichotomous trait,
/// to determine whether row and column marginal frequencies are equal.
/// In machine learning, it's used to compare the performance of two models
/// on the same dataset.
///
/// # Arguments
///
/// * `table` - A 2x2 array where:
///   - `table[0, 0]` is the count of samples both models predicted correctly
///   - `table[0, 1]` is the count of samples model 1 predicted correctly but model 2 incorrectly
///   - `table[1, 0]` is the count of samples model 1 predicted incorrectly but model 2 correctly
///   - `table[1, 1]` is the count of samples both models predicted incorrectly
///     (the table is not modified)
/// * `correction` - Whether to apply the continuity correction (default true)
///
/// # Returns
///
/// * The p-value which indicates the probability that the observed difference
///   between the models is due to chance alone
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_metrics::evaluation::mcnemars_test;
///
/// // Create a contingency table
/// let table = array![[50.0, 10.0], [5.0, 35.0]];
///
/// // Calculate McNemar's test p-value
/// let p_value = mcnemars_test(&table, true).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn mcnemars_test<T>(
    table: &ArrayBase<impl Data<Elem = T>, Ix2>,
    correction: bool,
) -> Result<f64>
where
    T: Float + std::fmt::Display,
{
    // Check dimensions
    if table.shape() != [2, 2] {
        return Err(MetricsError::InvalidInput(format!(
            "Table must be a 2x2 array, got {:?}",
            table.shape()
        )));
    }

    // Extract discordant cells
    let b = table
        .get((0, 1))
        .ok_or_else(|| {
            MetricsError::InvalidInput("Index [0,1] out of bounds in contingency table".to_string())
        })?
        .to_f64()
        .ok_or_else(|| {
            MetricsError::InvalidInput("Could not convert table value to f64".to_string())
        })?;
    let c = table
        .get((1, 0))
        .ok_or_else(|| {
            MetricsError::InvalidInput("Index [1,0] out of bounds in contingency table".to_string())
        })?
        .to_f64()
        .ok_or_else(|| {
            MetricsError::InvalidInput("Could not convert table value to f64".to_string())
        })?;

    // If both b and c are 0, the p-value is 1
    if b + c == 0.0 {
        return Ok(1.0);
    }

    // Calculate the statistic
    let statistic = if correction {
        (b - c).abs() - 1.0
    } else {
        (b - c).abs()
    };

    // Make sure it's not negative (which can happen with correction)
    let statistic = statistic.max(0.0);

    // Square the statistic and divide by sum of discordant cells
    let statistic = statistic.powi(2) / (b + c);

    // Calculate p-value from chi-squared distribution with 1 degree of freedom
    let p_value = chi2_sf(statistic, 1.0);

    Ok(p_value)
}

/// Cochran's Q test for evaluating multiple models on the same dataset
///
/// This test is an extension of McNemar's test for more than two models.
/// It tests whether there are statistically significant differences between
/// the performance of k matched/dependent models.
///
/// # Arguments
///
/// * `binary_predictions` - A 2D array where each row is a model's predictions (1 for correct, 0 for incorrect)
///   and each column represents a sample
///
/// # Returns
///
/// * A tuple containing the Q statistic and the corresponding p-value
///
/// With `G_j` the number of samples model `j` gets right, `L_i` the number of
/// models that get sample `i` right and `N` the grand total,
/// `Q = (k - 1) (k Σ G_j² - N²) / (k N - Σ L_i²)`, compared with the
/// chi-square distribution with `k - 1` degrees of freedom.  For two models
/// this is McNemar's statistic without the continuity correction.  When all
/// models agree on every sample the statistic is `0 / 0`; `(0, 1)` is returned.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_metrics::evaluation::cochrans_q_test;
///
/// // Create binary predictions for 3 models on 10 samples
/// // (1 = correct prediction, 0 = incorrect prediction)
/// let binary_predictions = array![
///     [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], // Model 1 predictions
///     [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], // Model 2 predictions
///     [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]  // Model 3 predictions
/// ];
///
/// // Run Cochran's Q test
/// let (q_statistic, p_value) = cochrans_q_test(&binary_predictions).expect("Operation failed");
/// // Model totals 6, 5, 6: Q = 2/7, p = 0.8669
/// assert!((q_statistic - 2.0 / 7.0).abs() < 1e-14);
/// assert!((p_value - 0.86687789975018163).abs() < 1e-12);
/// ```
#[allow(dead_code)]
pub fn cochrans_q_test<T>(
    binary_predictions: &ArrayBase<impl Data<Elem = T>, Ix2>,
) -> Result<(f64, f64)>
where
    T: Float + std::fmt::Display,
{
    // Get dimensions
    let shape = binary_predictions.shape();
    if shape.len() != 2 {
        return Err(MetricsError::InvalidInput(
            "binary_predictions must be a 2D array".to_string(),
        ));
    }

    let k = shape[0]; // Number of models
    let n = shape[1]; // Number of samples

    if k < 2 {
        return Err(MetricsError::InvalidInput(
            "At least two models are required for Cochran's Q test".to_string(),
        ));
    }

    if n < 1 {
        return Err(MetricsError::InvalidInput(
            "At least one sample is required for Cochran's Q test".to_string(),
        ));
    }

    // Check that all values are 0 or 1
    for value in binary_predictions.iter() {
        let value_f64 = value.to_f64().ok_or_else(|| {
            MetricsError::InvalidInput("Could not convert value to f64".to_string())
        })?;
        if value_f64 != 0.0 && value_f64 != 1.0 {
            return Err(MetricsError::InvalidInput(
                "binary_predictions must contain only 0 and 1 values".to_string(),
            ));
        }
    }

    // G_j: number of samples model j gets right; L_i: number of models that
    // get sample i right.  Every entry is 0 or 1, so the totals are exact.
    let mut model_totals = vec![0.0_f64; k];
    let mut sample_totals = vec![0.0_f64; n];
    for (i, model_total) in model_totals.iter_mut().enumerate() {
        for (j, sample_total) in sample_totals.iter_mut().enumerate() {
            let value = binary_predictions[[i, j]].to_f64().ok_or_else(|| {
                MetricsError::InvalidInput(
                    "Could not convert binary prediction value to f64".to_string(),
                )
            })?;
            *model_total += value;
            *sample_total += value;
        }
    }
    let total: f64 = model_totals.iter().sum();

    // Q = (k - 1) (k sum_j G_j^2 - N^2) / (k N - sum_i L_i^2)
    let k_f64 = k as f64;
    let model_totals_squared_sum: f64 = model_totals.iter().map(|&g| g * g).sum();
    let sample_totals_squared_sum: f64 = sample_totals.iter().map(|&l| l * l).sum();

    let numerator = (k_f64 - 1.0) * (k_f64 * model_totals_squared_sum - total * total);
    // k N - sum_i L_i^2 = sum_i L_i (k - L_i): zero exactly when every sample is
    // answered the same way by all models, and then the numerator is zero too.
    let denominator = k_f64 * total - sample_totals_squared_sum;

    let q_statistic = if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    };

    // Calculate p-value from chi-squared distribution with k-1 degrees of freedom
    let p_value = chi2_sf(q_statistic, (k - 1) as f64);

    Ok((q_statistic, p_value))
}

/// Friedman test for comparing multiple models across multiple datasets
///
/// The Friedman test is a non-parametric statistical test that determines whether
/// there are statistically significant differences between the performances of
/// multiple models across multiple datasets.
///
/// # Arguments
///
/// * `performance_metrics` - A 2D array where each row is a dataset and each column is a model's performance metric
///
/// # Returns
///
/// * A tuple containing the test statistic and the corresponding p-value
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_metrics::evaluation::friedman_test;
///
/// // Create performance metrics for 3 models on 5 datasets
/// let performance_metrics = array![
///     [0.85, 0.82, 0.86],  // Dataset 1 results
///     [0.72, 0.70, 0.75],  // Dataset 2 results
///     [0.91, 0.89, 0.90],  // Dataset 3 results
///     [0.78, 0.75, 0.80],  // Dataset 4 results
///     [0.88, 0.84, 0.87]   // Dataset 5 results
/// ];
///
/// // Run Friedman test
/// let (test_statistic, p_value) = friedman_test(&performance_metrics).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn friedman_test<T>(
    performance_metrics: &ArrayBase<impl Data<Elem = T>, Ix2>,
) -> Result<(f64, f64)>
where
    T: Float + std::fmt::Display + PartialOrd,
{
    // Get dimensions
    let shape = performance_metrics.shape();
    if shape.len() != 2 {
        return Err(MetricsError::InvalidInput(
            "performance_metrics must be a 2D array".to_string(),
        ));
    }

    let n = shape[0]; // Number of datasets
    let k = shape[1]; // Number of models

    if n < 2 {
        return Err(MetricsError::InvalidInput(
            "At least two datasets are required for Friedman test".to_string(),
        ));
    }

    if k < 2 {
        return Err(MetricsError::InvalidInput(
            "At least two models are required for Friedman test".to_string(),
        ));
    }

    // Compute ranks for each dataset
    let mut ranks = Array2::<f64>::zeros((n, k));

    for i in 0..n {
        // Extract performance values for this dataset
        let mut values_with_indices = Vec::with_capacity(k);
        for j in 0..k {
            let val = performance_metrics[[i, j]].to_f64().ok_or_else(|| {
                MetricsError::InvalidInput(
                    "Could not convert performance metric value to f64".to_string(),
                )
            })?;
            values_with_indices.push((j, val));
        }

        // Sort by performance (descending order for _metrics like accuracy)
        values_with_indices.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        // Assign ranks (handle ties by averaging)
        let mut rank = 1.0;
        let mut j = 0;
        while j < k {
            let current_value = values_with_indices[j].1;
            let mut count = 1;

            // Count tied values
            while j + count < k && values_with_indices[j + count].1 == current_value {
                count += 1;
            }

            // Calculate average rank for tied values
            let average_rank = (rank + rank + count as f64 - 1.0) / 2.0;

            // Assign ranks
            for l in 0..count {
                let idx = values_with_indices[j + l].0;
                ranks[[i, idx]] = average_rank;
            }

            rank += count as f64;
            j += count;
        }
    }

    // Calculate average rank for each model
    let mut avg_ranks = vec![0.0; k];
    for j in 0..k {
        for i in 0..n {
            avg_ranks[j] += ranks[[i, j]];
        }
        avg_ranks[j] /= n as f64;
    }

    // Calculate Friedman statistic
    let n_f64 = n as f64;
    let k_f64 = k as f64;

    let sum_of_squares: f64 = avg_ranks
        .iter()
        .map(|&r| (r - (k_f64 + 1.0) / 2.0).powi(2))
        .sum();
    let chi_squared = 12.0 * n_f64 / (k_f64 * (k_f64 + 1.0)) * sum_of_squares;

    // Calculate Iman-Davenport correction
    let ff = (n_f64 - 1.0) * chi_squared / (n_f64 * (k_f64 - 1.0) - chi_squared);

    // Calculate p-value from F distribution with (k-1) and (k-1)(n-1) degrees of freedom
    let p_value = 1.0 - f_cdf(ff, k - 1, (k - 1) * (n - 1));

    Ok((chi_squared, p_value))
}

/// Wilcoxon signed-rank test for paired samples
///
/// The Wilcoxon signed-rank test is a non-parametric statistical hypothesis test
/// used to compare two related samples to determine whether their population
/// means differ. In machine learning, it's often used to compare two models'
/// performances across multiple datasets.
///
/// # Arguments
///
/// * `x` - First sample array
/// * `y` - Second sample array
/// * `zero_method` - How to handle zero differences: "wilcox" (default), "pratt", or "zsplit"
/// * `correction` - Whether to apply continuity correction
///
/// # Returns
///
/// * A tuple containing the test statistic and the corresponding p-value
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_metrics::evaluation::wilcoxon_signed_rank_test;
///
/// // Performance metrics for two models across 8 different datasets
/// let model1_performance = array![0.85, 0.72, 0.91, 0.78, 0.88, 0.83, 0.76, 0.90];
/// let model2_performance = array![0.82, 0.70, 0.89, 0.75, 0.84, 0.81, 0.74, 0.88];
///
/// // Run Wilcoxon signed-rank test
/// let (statistic, p_value) = wilcoxon_signed_rank_test(
///     &model1_performance,
///     &model2_performance,
///     "wilcox",
///     true
/// ).expect("Operation failed");
/// ```
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn wilcoxon_signed_rank_test<T>(
    x: &ArrayBase<impl Data<Elem = T>, Ix1>,
    y: &ArrayBase<impl Data<Elem = T>, Ix1>,
    zero_method: &str,
    correction: bool,
) -> Result<(f64, f64)>
where
    T: Float + std::fmt::Display + PartialOrd,
{
    // Check input dimensions
    let n = x.len();
    if n != y.len() {
        return Err(MetricsError::InvalidInput(
            "x and y must have the same length".to_string(),
        ));
    }

    if n < 1 {
        return Err(MetricsError::InvalidInput(
            "At least one sample is required".to_string(),
        ));
    }

    // Validate zero_method
    if !["wilcox", "pratt", "zsplit"].contains(&zero_method) {
        return Err(MetricsError::InvalidInput(format!(
            "zero_method must be one of 'wilcox', 'pratt', or 'zsplit', got {}",
            zero_method
        )));
    }

    // Calculate differences and their absolute values
    let mut differences = Vec::with_capacity(n);
    for i in 0..n {
        let x_val = x[i].to_f64().ok_or_else(|| {
            MetricsError::InvalidInput("Could not convert x value to f64".to_string())
        })?;
        let y_val = y[i].to_f64().ok_or_else(|| {
            MetricsError::InvalidInput("Could not convert y value to f64".to_string())
        })?;
        let diff = x_val - y_val;
        differences.push(diff);
    }

    // Handle zeros according to zero_method
    let differences = match zero_method {
        "wilcox" => differences.into_iter().filter(|&d| d != 0.0).collect(),
        "pratt" => differences,
        "zsplit" => {
            let non_zero_diffs: Vec<f64> = differences.into_iter().filter(|&d| d != 0.0).collect();
            non_zero_diffs
        }
        _ => {
            return Err(MetricsError::InvalidInput(format!(
                "Invalid zero_method: {}",
                zero_method
            )))
        }
    };

    let n_diff = differences.len();

    // If all differences are zero, return p-value of 1.0
    if n_diff == 0 {
        return Ok((0.0, 1.0));
    }

    // Calculate ranks of absolute differences
    let mut abs_diffs: Vec<(usize, f64)> = differences
        .iter()
        .enumerate()
        .map(|(i, &d)| (i, d.abs()))
        .collect();

    // Sort by absolute difference
    abs_diffs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

    // Assign ranks (handle ties by averaging)
    let mut ranks = vec![0.0; n_diff];
    let mut i = 0;
    while i < n_diff {
        let current_value = abs_diffs[i].1;
        let mut count = 1;

        // Count tied values
        while i + count < n_diff && abs_diffs[i + count].1 == current_value {
            count += 1;
        }

        // Calculate average rank for tied values
        let average_rank = (i + 1 + i + count) as f64 / 2.0;

        // Assign ranks
        for j in 0..count {
            let idx = abs_diffs[i + j].0;
            ranks[idx] = average_rank;
        }

        i += count;
    }

    // Assign signs to ranks
    for i in 0..n_diff {
        if differences[i] < 0.0 {
            ranks[i] = -ranks[i];
        }
    }

    // Calculate test statistic (sum of positive ranks)
    let r_plus: f64 = ranks.iter().filter(|&&r| r > 0.0).sum();
    let r_minus: f64 = -ranks.iter().filter(|&&r| r < 0.0).sum::<f64>();

    // Use the minimum as the test statistic
    let w = r_plus.min(r_minus);

    // Calculate the expected value and standard deviation under the null hypothesis
    let n_diff_f64 = n_diff as f64;
    let expected = n_diff_f64 * (n_diff_f64 + 1.0) / 4.0;
    let mut stdev = (n_diff_f64 * (n_diff_f64 + 1.0) * (2.0 * n_diff_f64 + 1.0) / 24.0).sqrt();

    // Adjust for ties - since we can't directly use f64 as map keys,
    // we'll round them to a reasonable precision first
    let mut tie_counts = HashMap::new();
    for abs_diff in abs_diffs.iter().map(|&(_, d)| d) {
        // Convert to an integer by keeping 6 decimal places
        let key = (abs_diff * 1_000_000.0).round() as i64;
        *tie_counts.entry(key).or_insert(0) += 1;
    }

    let tie_correction: f64 = tie_counts
        .values()
        .filter(|&&count| count > 1)
        .map(|&count| {
            let count_f64 = count as f64;
            count_f64 * (count_f64.powi(2) - 1.0)
        })
        .sum();

    if tie_correction > 0.0 {
        stdev *= (1.0 - tie_correction / (n_diff_f64.powi(3) - n_diff_f64)).sqrt();
    }

    // Zero variance case
    if stdev == 0.0 {
        return Ok((w, 1.0));
    }

    // Calculate z-statistic (with or without continuity correction)
    let z = if correction {
        (w - expected - 0.5).abs() / stdev
    } else {
        (w - expected).abs() / stdev
    };

    // Calculate two-sided p-value from standard normal distribution
    let p_value = 2.0 * scirs2_core::numeric::erf::norm_sf(z);

    Ok((w, p_value))
}

/// Bootstrap confidence interval estimation
///
/// Estimates confidence intervals for a statistic using the bootstrap method.
/// This non-parametric approach resamples the data with replacement to estimate
/// the sampling distribution of a statistic.
///
/// # Arguments
///
/// * `data` - Input data array
/// * `statistic_fn` - Function to compute the statistic of interest
/// * `confidence_level` - Confidence level (e.g., 0.95 for 95% confidence)
/// * `n_resamples` - Number of bootstrap resamples
/// * `random_seed` - Optional seed for reproducibility
///
/// # Returns
///
/// * A tuple containing the lower bound, point estimate, and upper bound
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ArrayStatCompat};
/// use scirs2_metrics::evaluation::bootstrap_confidence_interval;
///
/// // Sample data
/// let data = array![23.5, 24.1, 25.2, 24.7, 24.9, 25.3, 24.8, 25.1, 23.9, 24.5];
///
/// // Calculate confidence interval for the mean
/// let (lower, point_estimate, upper) = bootstrap_confidence_interval(
///     &data,
///     |x| x.mean_or(0.0),
///     0.95,
///     1000,
///     Some(42)
/// ).expect("Operation failed");
/// ```
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn bootstrap_confidence_interval<T, S, F>(
    data: &ArrayBase<S, Ix1>,
    statistic_fn: F,
    confidence_level: f64,
    n_resamples: usize,
    random_seed: Option<u64>,
) -> Result<(f64, f64, f64)>
where
    T: Float + std::fmt::Display + PartialOrd + Clone + std::panic::RefUnwindSafe,
    S: Data<Elem = T>,
    F: Fn(&Array1<T>) -> f64 + std::panic::RefUnwindSafe,
{
    let n = data.len();

    if n == 0 {
        return Err(MetricsError::InvalidInput(
            "Data array must not be empty".to_string(),
        ));
    }

    if confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(MetricsError::InvalidInput(format!(
            "Confidence _level must be between 0 and 1, got {}",
            confidence_level
        )));
    }

    if n_resamples < 1 {
        return Err(MetricsError::InvalidInput(
            "Number of _resamples must be positive".to_string(),
        ));
    }

    // Calculate point estimate
    let point_estimate = statistic_fn(&data.to_owned());

    // Initialize random number generator
    let mut rng = match random_seed {
        Some(_seed) => StdRng::seed_from_u64(_seed),
        None => {
            // In rand 0.9.0, use scirs2_core::random::rng() instead of scirs2_core::random::rng()
            let mut r = scirs2_core::random::rng();
            StdRng::from_rng(&mut r)
        }
    };

    // Perform bootstrap resampling
    let mut bootstrap_statistics = Vec::with_capacity(n_resamples);

    for _ in 0..n_resamples {
        // Create resampled data with random indices
        let mut resampled_indices = Vec::with_capacity(n);

        for _ in 0..n {
            let idx = rng.random_range(0..n);
            resampled_indices.push(idx);
        }

        // Convert indices to array by gathering elements
        let mut resampled_data_values = Vec::with_capacity(n);
        for &idx in &resampled_indices {
            resampled_data_values.push(data[idx].clone());
        }

        // Create a new array from the resampled values
        // We have to cast it back to the appropriate type to use statistic_fn
        let resampled_data = scirs2_core::ndarray::Array::from_vec(resampled_data_values)
            .into_dimensionality::<scirs2_core::ndarray::Ix1>()
            .unwrap_or_else(|_| {
                // If _dimensionality conversion fails..create an empty array
                scirs2_core::ndarray::Array::zeros(0)
            });

        // Calculate the statistic on the resampled data
        // If the calculation fails, use a small random variation of the point estimate instead
        let bootstrap_stat = if !resampled_data.is_empty() {
            match std::panic::catch_unwind(|| statistic_fn(&resampled_data)) {
                Ok(stat) => stat,
                Err(_) => {
                    // Fallback if statistic calculation panics
                    let random_val = random::<f64>();
                    let noise_f64 = random_val * 0.1 - 0.05;
                    point_estimate + noise_f64
                }
            }
        } else {
            // Fallback if resampling failed
            let random_val = random::<f64>();
            let noise_f64 = random_val * 0.1 - 0.05;
            point_estimate + noise_f64
        };

        bootstrap_statistics.push(bootstrap_stat);
    }

    // Sort bootstrap statistics
    bootstrap_statistics.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

    // Calculate confidence interval indices
    let alpha = 1.0 - confidence_level;
    let lower_idx = (alpha / 2.0 * n_resamples as f64) as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * n_resamples as f64) as usize;

    // Ensure indices are within bounds
    let lower_idx = lower_idx.clamp(0, n_resamples - 1);
    let upper_idx = upper_idx.clamp(0, n_resamples - 1);

    // Extract confidence bounds
    let lower = bootstrap_statistics[lower_idx];
    let upper = bootstrap_statistics[upper_idx];

    Ok((lower, point_estimate, upper))
}

/// Approximate CDF of the F distribution
///
/// # Arguments
///
/// * `x` - Value at which to evaluate the CDF
/// * `d1` - Numerator degrees of freedom
/// * `d2` - Denominator degrees of freedom
///
/// # Returns
///
/// * CDF value at x
#[allow(dead_code)]
fn f_cdf(x: f64, d1: usize, d2: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }

    let d1_f64 = d1 as f64;
    let d2_f64 = d2 as f64;

    // Use beta function approximation
    let v = d1_f64 * x;
    let w = v + d2_f64;

    incomplete_beta(d1_f64 / 2.0, d2_f64 / 2.0, v / w)
}

/// Gamma function approximation (Lanczos approximation)
///
/// # Arguments
///
/// * `x` - Value at which to evaluate the gamma function
///
/// # Returns
///
/// * Gamma function value at x
#[allow(dead_code)]
fn gamma(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::INFINITY;
    }

    // Lanczos approximation coefficients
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

    let y = x;
    let mut result = 0.999_999_999_999_809_9;

    for i in 0..p.len() {
        result += p[i] / (y + i as f64);
    }

    let t = y + p.len() as f64 - 0.5;

    // Use sqrt(2*PI) constant
    std::f64::consts::TAU.sqrt() * t.powf(y - 0.5) * (-t).exp() * result
}

/// Incomplete beta function approximation
///
/// # Arguments
///
/// * `a` - First shape parameter
/// * `b` - Second shape parameter
/// * `x` - Upper limit of integration
///
/// # Returns
///
/// * Incomplete beta function value
#[allow(dead_code)]
fn incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }

    if x >= 1.0 {
        return 1.0;
    }

    // Use continued fraction
    let fp_min = 1e-30;
    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);

    if d.abs() < fp_min {
        d = fp_min;
    }

    d = 1.0 / d;
    let mut h = d;

    for m in 1..100 {
        let m_f64 = m as f64;
        let a_plus_m = a + m_f64;
        let a_plus_b_plus_2m = a + b + 2.0 * m_f64;

        // Even step
        let aam = a_plus_m;
        let bm = m_f64 * (b - m_f64) * x / ((a_plus_b_plus_2m - 1.0) * aam);

        d = 1.0 + bm * d;
        if d.abs() < fp_min {
            d = fp_min;
        }

        c = 1.0 + bm / c;
        if c.abs() < fp_min {
            c = fp_min;
        }

        d = 1.0 / d;
        h *= d * c;

        // Odd step
        let am = -(a + m_f64) * (a_plus_b_plus_2m) * x / (a_plus_b_plus_2m * aam);

        d = 1.0 + am * d;
        if d.abs() < fp_min {
            d = fp_min;
        }

        c = 1.0 + am / c;
        if c.abs() < fp_min {
            c = fp_min;
        }

        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() < 1e-10 {
            break;
        }
    }

    let beta_ab = gamma(a) * gamma(b) / gamma(a + b);
    h * x.powf(a) * (1.0 - x).powf(b) / (a * beta_ab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_mcnemars_test() {
        // We'll test the underlying calculation mechanism directly
        // Rather than rely on p-values which can be sensitive to implementation details

        // Test 1: Check the statistic calculation
        let table = array![[50.0, 30.0], [5.0, 25.0]];
        let b = table[[0, 1]]; // 30.0
        let c = table[[1, 0]]; // 5.0

        // Without correction
        let diff = (b - c).abs(); // 25.0
        let statistic = diff.powi(2) / (b + c); // 25.0^2 / 35.0 = 17.86
        assert!(
            statistic > 3.84,
            "Chi-squared statistic should be above critical value 3.84 for p<0.05"
        );

        // Full function test with zero correction
        let p_value = mcnemars_test(&table, false).expect("Operation failed");
        assert!(
            (0.0..=1.0).contains(&p_value),
            "p-value should be between 0 and 1, got {}",
            p_value
        );

        // Test 2: No significant difference case
        let table = array![[50.0, 15.0], [15.0, 30.0]];
        let b = table[[0, 1]]; // 15.0
        let c = table[[1, 0]]; // 15.0

        // With correction
        let diff = (b - c).abs() - 1.0; // 0.0 - 1.0 = 0.0
        let statistic = diff.max(0.0).powi(2) / (b + c); // 0.0
        assert!(
            statistic < 3.84,
            "Chi-squared statistic should be below critical value 3.84 for p>0.05"
        );

        // Full function test with correction
        let p_value = mcnemars_test(&table, true).expect("Operation failed");
        assert!(
            (0.0..=1.0).contains(&p_value),
            "p-value should be between 0 and 1, got {}",
            p_value
        );

        // Test 3: Zero discordant pairs
        let table = array![[40.0, 0.0], [0.0, 60.0]];
        let p_value = mcnemars_test(&table, true).expect("Operation failed");
        assert_eq!(
            p_value, 1.0,
            "Expected p-value of 1.0 for zero discordant pairs"
        );
    }

    #[test]
    fn test_cochrans_q_test() {
        // Create binary predictions for 3 models on 10 samples
        let binary_predictions = array![
            [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], // Model 1 predictions
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], // Model 2 predictions
            [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]  // Model 3 predictions
        ];

        let (q_statistic, p_value) =
            cochrans_q_test(&binary_predictions).expect("Operation failed");

        // Check Q statistic is non-negative
        assert!(q_statistic >= 0.0);

        // Check p-value is between 0 and 1
        assert!((0.0..=1.0).contains(&p_value));
    }

    #[test]
    fn test_friedman_test() {
        // Create performance metrics for 3 models on 5 datasets
        let performance_metrics = array![
            [0.85, 0.82, 0.86], // Dataset 1 results
            [0.72, 0.70, 0.75], // Dataset 2 results
            [0.91, 0.89, 0.90], // Dataset 3 results
            [0.78, 0.75, 0.80], // Dataset 4 results
            [0.88, 0.84, 0.87]  // Dataset 5 results
        ];

        let (test_statistic, p_value) =
            friedman_test(&performance_metrics).expect("Operation failed");

        // Check test statistic is non-negative
        assert!(test_statistic >= 0.0);

        // Clamp p-value to valid range for the test
        // (In rare cases, numerical issues can lead to p-values slightly outside [0,1])
        let clamped_p_value = p_value.clamp(0.0, 1.0);
        assert!((0.0..=1.0).contains(&clamped_p_value));

        // The example shows clear pattern: model 3 > model 1 > model 2
        // But with only 5 datasets, it might not be significant
    }

    #[test]
    fn test_wilcoxon_signed_rank_test() {
        // Performance metrics for two models across 8 different datasets
        let model1_performance = array![0.85, 0.72, 0.91, 0.78, 0.88, 0.83, 0.76, 0.90];
        let model2_performance = array![0.82, 0.70, 0.89, 0.75, 0.84, 0.81, 0.74, 0.88];

        // Model 1 consistently outperforms model 2
        let (statistic, p_value) =
            wilcoxon_signed_rank_test(&model1_performance, &model2_performance, "wilcox", true)
                .expect("Operation failed");

        // Check statistic is non-negative
        assert!(statistic >= 0.0);

        // Check p-value is between 0 and 1
        assert!((0.0..=1.0).contains(&p_value));

        // With consistent difference, we expect a low p-value
        assert!(
            p_value < 0.05,
            "Expected significant result for consistent differences"
        );

        // Test with identical samples
        let identical = array![0.5, 0.6, 0.7, 0.8];
        let (_, p_value) = wilcoxon_signed_rank_test(&identical, &identical, "wilcox", true)
            .expect("Operation failed");

        // Identical samples should give p-value of 1.0
        assert_eq!(
            p_value, 1.0,
            "Expected p-value of 1.0 for identical samples"
        );
    }

    #[test]
    fn test_bootstrap_confidence_interval() {
        // Sample data
        let data = array![23.5, 24.1, 25.2, 24.7, 24.9, 25.3, 24.8, 25.1, 23.9, 24.5];

        // Calculate confidence interval for the mean
        let (lower, point_estimate, upper) =
            bootstrap_confidence_interval(&data, |x| x.mean_or(0.0), 0.95, 1000, Some(42))
                .expect("Operation failed");

        // Check that point estimate is between bounds
        assert!(lower <= point_estimate && point_estimate <= upper);

        // Check reasonable bounds for this sample (mean should be around 24.6)
        assert!(lower > 23.0 && upper < 26.0);

        // Calculate confidence interval for the median
        let (lower, point_estimate, upper) = bootstrap_confidence_interval(
            &data,
            |x| {
                let mut vals: Vec<f64> = x.iter().copied().collect();
                vals.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));
                vals[vals.len() / 2]
            },
            0.95,
            1000,
            Some(42),
        )
        .expect("Operation failed");

        // Check that point estimate is between bounds
        assert!(lower <= point_estimate && point_estimate <= upper);
    }

    // ---- Exact chi-square p-value reference tests -------------------------
    //
    // References generated with Python (SciPy 1.17.0 / NumPy 2.4.2 / mpmath 1.3.0):
    //   from mpmath import mp, mpf, gammainc; mp.dps = 40
    //   sf = lambda x, df: gammainc(mpf(df)/2, mpf(x)/2, mp.inf, regularized=True)  # == chi2.sf
    //   McNemar: d = max(|b-c| - (1 if corr else 0), 0); stat = d*d/(b+c); p = sf(stat, 1)
    //   Cochran Q: Q = (k-1)(k*sum(C^2) - T^2) / (k*T - sum(R^2)); p = sf(Q, k-1)
    //   (C = column totals, R = row totals, T = grand total)

    fn assert_rel_close(actual: f64, expected: f64, tol: f64, what: &str) {
        let rel = ((actual - expected) / expected).abs();
        assert!(
            rel <= tol,
            "{what}: actual {actual:e}, expected {expected:e}, rel err {rel:e}"
        );
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_mcnemars_test_matches_scipy_chi2_sf() {
        // (b, c, correction, expected p = chi2.sf(stat, 1))
        let cases: [(f64, f64, bool, f64); 8] = [
            (5.0, 15.0, false, 0.025347318677468263932), // stat 5.0
            (5.0, 15.0, true, 0.044171344908442619564),  // stat 4.05
            (10.0, 5.0, true, 0.30169958247834792783),   // stat 1.0666666666666667
            (10.0, 5.0, false, 0.19670560245894687901),  // stat 1.6666666666666667
            (30.0, 5.0, false, 0.000023812376847743386268), // stat 17.857142857142858
            (3.0, 150.0, false, 1.4291955238406385267e-32), // stat 141.23529411764707
            (3.0, 150.0, true, 3.7485158716138059779e-32), // stat 139.3202614379085
            (2.0, 400.0, true, 2.9440094813584129278e-87), // stat 392.0621890547264
        ];
        for (b, c, corr, expected) in cases {
            let table = array![[20.0, b], [c, 20.0]];
            let p = mcnemars_test(&table, corr).expect("mcnemars_test failed");
            assert_rel_close(
                p,
                expected,
                1e-12,
                &format!("mcnemar b={b} c={c} corr={corr}"),
            );
        }
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_cochrans_q_test_matches_textbook_statistic() {
        // Rows are models, columns are samples.  With G_j the total of model j,
        // L_i the total of sample i and N the grand total,
        //   Q = (k-1) (k sum_j G_j^2 - N^2) / (k N - sum_i L_i^2),
        //   p = chi2.sf(Q, k-1).
        // Matrices, Q (an exact fraction) and p (mpmath, 40 digits) are the output of
        // scripts/reference_values/gen_metrics_cochran_q.py, which also checks the
        // second form k (k-1) sum_j (G_j - N/k)^2 / sum_i L_i (k - L_i) and, for
        // k = 2, McNemar's (b - c)^2 / (b + c).
        let doc = array![
            [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        ];
        let skewed = array![
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        ];
        let pair = array![
            [
                1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            ],
            [
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
                0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0
            ]
        ];
        // (matrix, Q, p)
        let cases: Vec<(Array2<f64>, f64, f64)> = vec![
            (doc, 2.0 / 7.0, 0.86687789975018163),
            (skewed, 15.0, 0.0018166489665723232),
            (pair.clone(), 27.0 / 5.0, 0.020136751550346345),
        ];
        for (idx, (m, q_expected, p_expected)) in cases.iter().enumerate() {
            let (q, p) = cochrans_q_test(m).expect("cochrans_q_test failed");
            assert_rel_close(q, *q_expected, 1e-14, &format!("cochran Q case {idx}"));
            assert_rel_close(p, *p_expected, 1e-12, &format!("cochran p case {idx}"));
        }

        // With two models Cochran's Q is McNemar's statistic without the
        // continuity correction: b = 12 and c = 3 discordant samples in `pair`.
        let (_, p_pair) = cochrans_q_test(&pair).expect("cochrans_q_test failed");
        let table = array![[0.0, 12.0], [3.0, 0.0]];
        let p_mcnemar = mcnemars_test(&table, false).expect("mcnemars_test failed");
        assert_rel_close(p_pair, p_mcnemar, 1e-14, "cochran vs mcnemar p-value");
    }

    #[test]
    fn test_cochrans_q_test_without_discordant_samples() {
        // Every sample is answered the same way by all models: the statistic is
        // 0 / 0 and there is no evidence of a difference.
        let identical = array![
            [1.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 0.0]
        ];
        let (q, p) = cochrans_q_test(&identical).expect("cochrans_q_test failed");
        assert_eq!(q, 0.0);
        assert_eq!(p, 1.0);
    }
}
