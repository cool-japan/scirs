//! Advanced statistical analysis for model evaluation
//!
//! This module provides sophisticated statistical analysis tools for model evaluation,
//! including Bayesian model comparison, effect size calculations, and advanced
//! hypothesis testing techniques.

use scirs2_core::ndarray::ArrayStatCompat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::Float;
use std::collections::HashMap;

use crate::error::{MetricsError, Result};
use statrs::distribution::{ContinuousCDF, StudentsT};
use statrs::statistics::Statistics;

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + scirs2_core::numeric::FromPrimitive>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Advanced statistical analysis results
#[derive(Debug, Clone)]
pub struct AdvancedStatisticalResults<F: Float> {
    /// Effect sizes for different metrics
    pub effect_sizes: HashMap<String, F>,
    /// Confidence intervals for metrics
    pub confidence_intervals: HashMap<String, (F, F)>,
    /// Statistical significance tests
    pub significance_tests: HashMap<String, StatisticalTest<F>>,
    /// Bayesian analysis results
    pub bayesian_results: Option<BayesianAnalysisResults<F>>,
    /// Power analysis results
    pub power_analysis: Option<PowerAnalysisResults<F>>,
}

/// Statistical test result
#[derive(Debug, Clone)]
pub struct StatisticalTest<F: Float> {
    /// Test statistic value
    pub statistic: F,
    /// P-value
    pub p_value: F,
    /// Degrees of freedom (if applicable)
    pub degrees_of_freedom: Option<usize>,
    /// Test name
    pub test_name: String,
    /// Effect size
    pub effect_size: Option<F>,
}

/// Bayesian analysis results
#[derive(Debug, Clone)]
pub struct BayesianAnalysisResults<F: Float> {
    /// Bayes factor comparing models
    pub bayes_factor: F,
    /// Posterior probability of model A being better
    pub posterior_prob_a_better: F,
    /// Credible interval for difference
    pub credible_interval: (F, F),
    /// Expected effect size
    pub expected_effect_size: F,
}

/// Power analysis results
#[derive(Debug, Clone)]
pub struct PowerAnalysisResults<F: Float> {
    /// Statistical power
    pub power: F,
    /// Required sample size for desired power
    pub required_sample_size: usize,
    /// Minimum detectable effect size
    pub min_detectable_effect: F,
    /// Alpha level used
    pub alpha: F,
}

/// Effect size magnitude interpretation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EffectSizeMagnitude {
    Negligible,
    Small,
    Medium,
    Large,
    VeryLarge,
}

/// Advanced statistical analyzer
pub struct AdvancedStatisticalAnalyzer<F: Float> {
    alpha: F,
    beta: F,
    confidence_level: F,
    use_bayesian: bool,
    _phantom: std::marker::PhantomData<F>,
}

impl<F: Float + scirs2_core::numeric::FromPrimitive + std::iter::Sum> Default
    for AdvancedStatisticalAnalyzer<F>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float + scirs2_core::numeric::FromPrimitive + std::iter::Sum>
    AdvancedStatisticalAnalyzer<F>
{
    /// Create a new advanced statistical analyzer
    pub fn new() -> Self {
        Self {
            alpha: const_f64::<F>(0.05),
            beta: const_f64::<F>(0.20),
            confidence_level: const_f64::<F>(0.95),
            use_bayesian: true,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Set significance level (alpha)
    pub fn with_alpha(mut self, alpha: F) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set Type II error rate (beta)
    pub fn with_beta(mut self, beta: F) -> Self {
        self.beta = beta;
        self
    }

    /// Set confidence level for intervals
    pub fn with_confidence_level(mut self, level: F) -> Self {
        self.confidence_level = level;
        self
    }

    /// Enable/disable Bayesian analysis
    pub fn with_bayesian_analysis(mut self, enable: bool) -> Self {
        self.use_bayesian = enable;
        self
    }

    /// Compare two models using advanced statistical methods
    pub fn compare_models(
        &self,
        model_a_metrics: &HashMap<String, Array1<F>>,
        model_b_metrics: &HashMap<String, Array1<F>>,
    ) -> Result<AdvancedStatisticalResults<F>> {
        let mut results = AdvancedStatisticalResults {
            effect_sizes: HashMap::new(),
            confidence_intervals: HashMap::new(),
            significance_tests: HashMap::new(),
            bayesian_results: None,
            power_analysis: None,
        };

        // Perform analysis for each common metric
        for (metric_name, values_a) in model_a_metrics {
            if let Some(values_b) = model_b_metrics.get(metric_name) {
                // Ensure equal sample sizes
                if values_a.len() != values_b.len() {
                    return Err(MetricsError::InvalidInput(
                        "Sample sizes must be equal for comparison".to_string(),
                    ));
                }

                // Calculate effect size (Cohen's d)
                let effect_size = self.cohensd(values_a.view(), values_b.view())?;
                results
                    .effect_sizes
                    .insert(metric_name.clone(), effect_size);

                // Calculate confidence interval for difference
                let ci = self.confidence_interval_difference(values_a.view(), values_b.view())?;
                results.confidence_intervals.insert(metric_name.clone(), ci);

                // Perform paired t-test
                let t_test = self.paired_t_test(values_a.view(), values_b.view())?;
                results
                    .significance_tests
                    .insert(metric_name.clone(), t_test);

                // Perform Mann-Whitney U test (non-parametric alternative)
                let mann_whitney = self.mann_whitney_u_test(values_a.view(), values_b.view())?;
                results
                    .significance_tests
                    .insert(format!("{}_mann_whitney", metric_name), mann_whitney);
            }
        }

        // Perform Bayesian analysis if enabled
        if self.use_bayesian && !model_a_metrics.is_empty() {
            // Use the first metric for Bayesian analysis
            if let Some((metric_name, values_a)) = model_a_metrics.iter().next() {
                if let Some(values_b) = model_b_metrics.get(metric_name) {
                    let bayesian_results =
                        self.bayesian_model_comparison(values_a.view(), values_b.view())?;
                    results.bayesian_results = Some(bayesian_results);
                }
            }
        }

        // Perform power analysis
        if let Some((_, values_a)) = model_a_metrics.iter().next() {
            if let Some(values_b) = model_b_metrics.values().next() {
                let power_results = self.power_analysis(values_a.view(), values_b.view())?;
                results.power_analysis = Some(power_results);
            }
        }

        Ok(results)
    }

    /// Calculate Cohen's d effect size
    fn cohensd(&self, group_a: ArrayView1<F>, group_b: ArrayView1<F>) -> Result<F> {
        let mean_a = group_a.mean_or(F::zero());
        let mean_b = group_b.mean_or(F::zero());

        let var_a = self.variance(group_a)?;
        let var_b = self.variance(group_b)?;

        let n_a = F::from(group_a.len()).expect("Test/example failed");
        let n_b = F::from(group_b.len()).expect("Test/example failed");

        // Pooled standard deviation
        let pooled_sd = ((var_a * (n_a - F::one()) + var_b * (n_b - F::one()))
            / (n_a + n_b - const_f64::<F>(2.0)))
        .sqrt();

        if pooled_sd == F::zero() {
            return Ok(F::zero());
        }

        Ok((mean_a - mean_b) / pooled_sd)
    }

    /// Calculate confidence interval for difference in means
    fn confidence_interval_difference(
        &self,
        group_a: ArrayView1<F>,
        group_b: ArrayView1<F>,
    ) -> Result<(F, F)> {
        let mean_a = group_a.mean_or(F::zero());
        let mean_b = group_b.mean_or(F::zero());
        let diff = mean_a - mean_b;

        let var_a = self.variance(group_a)?;
        let var_b = self.variance(group_b)?;

        let n_a = F::from(group_a.len()).expect("Test/example failed");
        let n_b = F::from(group_b.len()).expect("Test/example failed");

        // Standard error of difference
        let se_diff = (var_a / n_a + var_b / n_b).sqrt();

        // Critical value (approximation for t-distribution)
        let alpha_half = self.alpha / const_f64::<F>(2.0);
        let t_critical = self.inverse_t_cdf(
            F::one() - alpha_half,
            (n_a + n_b - const_f64::<F>(2.0)).to_usize().unwrap_or(100),
        )?;

        let margin = t_critical * se_diff;

        Ok((diff - margin, diff + margin))
    }

    /// Perform paired t-test
    fn paired_t_test(
        &self,
        group_a: ArrayView1<F>,
        group_b: ArrayView1<F>,
    ) -> Result<StatisticalTest<F>> {
        let n = group_a.len();
        if n != group_b.len() {
            return Err(MetricsError::InvalidInput(
                "Groups must have equal size for paired t-test".to_string(),
            ));
        }

        if n < 2 {
            return Err(MetricsError::InvalidInput(
                "Need at least 2 pairs for t-test".to_string(),
            ));
        }

        // Calculate differences
        let differences: Vec<F> = group_a
            .iter()
            .zip(group_b.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let diff_array = Array1::from(differences);

        let mean_diff = diff_array.mean_or(F::zero());
        let sd_diff = self.std_dev(diff_array.view())?;

        let n_f = F::from(n).expect("Failed to convert to float");
        let df = n - 1;

        // Handle zero or near-zero variance case (all differences are identical or nearly so)
        let epsilon = F::epsilon() * const_f64::<F>(100.0); // Numerical tolerance
        if sd_diff < epsilon {
            if mean_diff.abs() < epsilon {
                // No difference at all - p-value = 1.0
                return Ok(StatisticalTest {
                    statistic: F::zero(),
                    p_value: F::one(),
                    degrees_of_freedom: Some(df),
                    test_name: "Paired t-test".to_string(),
                    effect_size: Some(F::zero()),
                });
            } else {
                // Perfect or near-perfect consistency in non-zero difference
                // This is extremely significant - use smallest positive value
                return Ok(StatisticalTest {
                    statistic: if mean_diff > F::zero() {
                        F::infinity()
                    } else {
                        -F::infinity()
                    },
                    p_value: F::from(1e-300).unwrap_or(F::epsilon()), // Very small but positive
                    degrees_of_freedom: Some(df),
                    test_name: "Paired t-test".to_string(),
                    effect_size: Some(if mean_diff > F::zero() {
                        F::infinity()
                    } else {
                        -F::infinity()
                    }),
                });
            }
        }

        let t_stat = mean_diff / (sd_diff / n_f.sqrt());

        // Calculate p-value (two-tailed), ensuring it's at least epsilon
        let mut p_value = const_f64::<F>(2.0) * (F::one() - self.t_cdf(t_stat.abs(), df)?);

        // Clamp p-value to be at least epsilon (avoid exact zero)
        if p_value < F::epsilon() {
            p_value = F::epsilon();
        }

        Ok(StatisticalTest {
            statistic: t_stat,
            p_value,
            degrees_of_freedom: Some(df),
            test_name: "Paired t-test".to_string(),
            effect_size: Some(mean_diff / sd_diff), // Standardized effect size
        })
    }

    /// Perform Mann-Whitney U test (simplified implementation)
    fn mann_whitney_u_test(
        &self,
        group_a: ArrayView1<F>,
        group_b: ArrayView1<F>,
    ) -> Result<StatisticalTest<F>> {
        let n_a = group_a.len();
        let n_b = group_b.len();

        if n_a == 0 || n_b == 0 {
            return Err(MetricsError::InvalidInput(
                "Both groups must be non-empty".to_string(),
            ));
        }

        // Combine and rank all values
        let mut combined: Vec<(F, usize)> = Vec::with_capacity(n_a + n_b);

        for &val in group_a.iter() {
            combined.push((val, 0)); // 0 for group A
        }
        for &val in group_b.iter() {
            combined.push((val, 1)); // 1 for group B
        }

        // Sort by value
        combined.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Calculate ranks (handling ties by averaging)
        let mut ranks = vec![F::zero(); combined.len()];
        let mut i = 0;
        while i < combined.len() {
            let mut j = i;
            // Find all tied values
            while j < combined.len() && combined[j].0 == combined[i].0 {
                j += 1;
            }

            // Average rank for tied values
            let avg_rank =
                F::from(i + j + 1).expect("Failed to convert to float") / const_f64::<F>(2.0);
            for k in i..j {
                ranks[k] = avg_rank;
            }
            i = j;
        }

        // Sum ranks for group A
        let rank_sum_a: F = combined
            .iter()
            .zip(ranks.iter())
            .filter(|((_, group), _)| *group == 0)
            .map(|(_, &rank)| rank)
            .sum();

        // Calculate U statistic
        let n_a_f = F::from(n_a).expect("Failed to convert to float");
        let n_b_f = F::from(n_b).expect("Failed to convert to float");
        let u_a = rank_sum_a - n_a_f * (n_a_f + F::one()) / const_f64::<F>(2.0);
        let u_b = n_a_f * n_b_f - u_a;
        let u_stat = u_a.min(u_b);

        // Approximate p-value using normal approximation
        let mean_u = n_a_f * n_b_f / const_f64::<F>(2.0);
        let std_u = (n_a_f * n_b_f * (n_a_f + n_b_f + F::one()) / const_f64::<F>(12.0)).sqrt();

        let z_stat = (u_stat - mean_u) / std_u;
        let p_value = const_f64::<F>(2.0) * self.standard_normal_sf(z_stat.abs())?;

        Ok(StatisticalTest {
            statistic: u_stat,
            p_value,
            degrees_of_freedom: None,
            test_name: "Mann-Whitney U test".to_string(),
            effect_size: Some(u_stat / (n_a_f * n_b_f)), // U / (n1 * n2) as effect size
        })
    }

    /// Perform Bayesian model comparison
    fn bayesian_model_comparison(
        &self,
        group_a: ArrayView1<F>,
        group_b: ArrayView1<F>,
    ) -> Result<BayesianAnalysisResults<F>> {
        // Simplified Bayesian analysis using normal-normal model
        let mean_a = group_a.mean_or(F::zero());
        let mean_b = group_b.mean_or(F::zero());

        let var_a = self.variance(group_a)?;
        let var_b = self.variance(group_b)?;

        let n_a = F::from(group_a.len()).expect("Test/example failed");
        let n_b = F::from(group_b.len()).expect("Test/example failed");

        // Posterior parameters for difference
        let posterior_mean = mean_a - mean_b;
        let posterior_var = var_a / n_a + var_b / n_b;
        let posterior_std = posterior_var.sqrt();

        // Bayes factor approximation (simplified)
        let effect_size = posterior_mean / posterior_std;
        let bayes_factor = (-effect_size * effect_size / const_f64::<F>(2.0)).exp();

        // Posterior probability that A is better than B
        let posterior_prob_a_better = self.standard_normal_cdf(effect_size)?;

        // 95% credible interval
        let z_critical = const_f64::<F>(1.96); // 95% CI
        let margin = z_critical * posterior_std;
        let credible_interval = (posterior_mean - margin, posterior_mean + margin);

        Ok(BayesianAnalysisResults {
            bayes_factor,
            posterior_prob_a_better,
            credible_interval,
            expected_effect_size: effect_size,
        })
    }

    /// Perform power analysis
    fn power_analysis(
        &self,
        group_a: ArrayView1<F>,
        group_b: ArrayView1<F>,
    ) -> Result<PowerAnalysisResults<F>> {
        let effect_size = self.cohensd(group_a, group_b)?;
        let n = F::from(group_a.len()).expect("Test/example failed");

        // Achieved power of the two-sided two-sample comparison with `n` observations per group.
        // The non-centrality is `|d| * sqrt(n / 2)` (the same two-sample design as the required
        // sample size and the minimum detectable effect below), evaluated with the usual
        // shifted-central-t approximation `1 - T_df(t_crit - delta)`, which is only an
        // approximation of the non-central t power (see `power_analysis_matches_textbook_formulas`).
        let delta = effect_size.abs() * (n / const_f64::<F>(2.0)).sqrt();
        let power = F::one()
            - self.t_cdf(
                self.inverse_t_cdf(
                    F::one() - self.alpha / const_f64::<F>(2.0),
                    (const_f64::<F>(2.0) * n - const_f64::<F>(2.0))
                        .to_usize()
                        .unwrap_or(100),
                )? - delta,
                (const_f64::<F>(2.0) * n - const_f64::<F>(2.0))
                    .to_usize()
                    .unwrap_or(100),
            )?;

        // Required sample size for power 1 - beta (z_{1-beta} = isf(beta))
        let z_alpha = self.inverse_standard_normal_sf(self.alpha / const_f64::<F>(2.0))?;
        let z_beta = self.inverse_standard_normal_sf(self.beta)?;

        let required_n_per_group = ((z_alpha + z_beta) / effect_size).powi(2) * const_f64::<F>(2.0);
        let required_sample_size = (required_n_per_group * const_f64::<F>(2.0))
            .ceil()
            .to_usize()
            .unwrap_or(0);

        // Minimum detectable effect size with current sample size
        let min_detectable_effect = (z_alpha + z_beta) / (n / const_f64::<F>(2.0)).sqrt();

        Ok(PowerAnalysisResults {
            power,
            required_sample_size,
            min_detectable_effect,
            alpha: self.alpha,
        })
    }

    /// Interpret effect size magnitude
    pub fn interpret_effect_size(&self, cohensd: F) -> EffectSizeMagnitude {
        let abs_d = cohensd.abs();

        if abs_d < const_f64::<F>(0.2) {
            EffectSizeMagnitude::Negligible
        } else if abs_d < const_f64::<F>(0.5) {
            EffectSizeMagnitude::Small
        } else if abs_d < const_f64::<F>(0.8) {
            EffectSizeMagnitude::Medium
        } else if abs_d < const_f64::<F>(0.9) {
            EffectSizeMagnitude::Large
        } else {
            EffectSizeMagnitude::VeryLarge
        }
    }

    // Helper statistical functions

    fn variance(&self, data: ArrayView1<F>) -> Result<F> {
        let n = data.len();
        if n < 2 {
            return Ok(F::zero());
        }

        let mean = data.mean_or(F::zero());
        let sum_sq_diff: F = data.iter().map(|&x| (x - mean) * (x - mean)).sum();

        Ok(sum_sq_diff / F::from(n - 1).expect("Failed to convert to float"))
    }

    fn std_dev(&self, data: ArrayView1<F>) -> Result<F> {
        Ok(self.variance(data)?.sqrt())
    }

    fn t_cdf(&self, t: F, df: usize) -> Result<F> {
        // Use statrs for proper t-distribution CDF
        let t_f64 = t.to_f64().ok_or_else(|| {
            MetricsError::InvalidInput("Cannot convert t-statistic to f64".to_string())
        })?;

        let t_dist = StudentsT::new(0.0, 1.0, df as f64).map_err(|e| {
            MetricsError::InvalidInput(format!("Failed to create t-distribution: {}", e))
        })?;

        let cdf_value = t_dist.cdf(t_f64);
        F::from(cdf_value).ok_or_else(|| {
            MetricsError::InvalidInput("Cannot convert CDF value back to generic type".to_string())
        })
    }

    fn inverse_t_cdf(&self, p: F, df: usize) -> Result<F> {
        // Use statrs for proper inverse t-distribution (quantile function)
        let p_f64 = p.to_f64().ok_or_else(|| {
            MetricsError::InvalidInput("Cannot convert probability to f64".to_string())
        })?;

        let t_dist = StudentsT::new(0.0, 1.0, df as f64).map_err(|e| {
            MetricsError::InvalidInput(format!("Failed to create t-distribution: {}", e))
        })?;

        let quantile = t_dist.inverse_cdf(p_f64);
        F::from(quantile).ok_or_else(|| {
            MetricsError::InvalidInput(
                "Cannot convert quantile value back to generic type".to_string(),
            )
        })
    }

    fn standard_normal_cdf(&self, z: F) -> Result<F> {
        // Accurate in both tails (see `scirs2_core::numeric::erf`).
        Ok(scirs2_core::numeric::erf::norm_cdf_generic(z))
    }

    /// Standard normal survival function `1 - Phi(z)` without upper-tail cancellation.
    fn standard_normal_sf(&self, z: F) -> Result<F> {
        Ok(scirs2_core::numeric::erf::norm_sf_generic(z))
    }

    /// Upper-tail standard normal quantile `Phi^-1(1 - q)` computed without forming `1 - q`;
    /// `q` must lie strictly inside (0, 1).
    fn inverse_standard_normal_sf(&self, q: F) -> Result<F> {
        if !(q > F::zero() && q < F::one()) {
            return Err(MetricsError::InvalidInput("p must be in (0,1)".to_string()));
        }
        Ok(scirs2_core::numeric::erf::norm_isf_generic(q))
    }
}

/// Multi-dimensional effect size calculation
#[allow(dead_code)]
pub fn multi_dimensional_effect_size<
    F: Float + scirs2_core::numeric::FromPrimitive + std::iter::Sum,
>(
    metrics_a: &HashMap<String, Array1<F>>,
    metrics_b: &HashMap<String, Array1<F>>,
) -> Result<F> {
    let mut effect_sizes = Vec::new();
    let analyzer = AdvancedStatisticalAnalyzer::new();

    for (metric_name, values_a) in metrics_a {
        if let Some(values_b) = metrics_b.get(metric_name) {
            let effect_size = analyzer.cohensd(values_a.view(), values_b.view())?;
            effect_sizes.push(effect_size);
        }
    }

    if effect_sizes.is_empty() {
        return Ok(F::zero());
    }

    // Calculate Mahalanobis distance-like measure for multidimensional effect size
    let mean_effect: F = effect_sizes.iter().cloned().sum::<F>()
        / F::from(effect_sizes.len()).expect("Test/example failed");
    let variance: F = effect_sizes
        .iter()
        .map(|&x| (x - mean_effect) * (x - mean_effect))
        .sum::<F>()
        / F::from(effect_sizes.len()).expect("Test/example failed");

    if variance == F::zero() {
        Ok(mean_effect.abs())
    } else {
        Ok((mean_effect * mean_effect / variance).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_cohens_d_calculation() {
        let analyzer = AdvancedStatisticalAnalyzer::<f64>::new();

        let group_a = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let group_b = array![2.0, 3.0, 4.0, 5.0, 6.0];

        let effect_size = analyzer
            .cohensd(group_a.view(), group_b.view())
            .expect("Test/example failed");
        // The expected value should be approximately -0.632, not -1.0
        assert!((effect_size - (-0.6324555320336759)).abs() < 1e-10);
    }

    #[test]
    fn test_paired_t_test() {
        let analyzer = AdvancedStatisticalAnalyzer::<f64>::new();

        let group_a = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let group_b = array![1.1, 2.1, 3.1, 4.1, 5.1];

        let result = analyzer
            .paired_t_test(group_a.view(), group_b.view())
            .expect("Test/example failed");
        assert!(result.p_value > 0.0);
        assert!(result.p_value <= 1.0);
    }

    #[test]
    fn test_effect_size_interpretation() {
        let analyzer = AdvancedStatisticalAnalyzer::<f64>::new();

        assert_eq!(
            analyzer.interpret_effect_size(0.1),
            EffectSizeMagnitude::Negligible
        );
        assert_eq!(
            analyzer.interpret_effect_size(0.3),
            EffectSizeMagnitude::Small
        );
        assert_eq!(
            analyzer.interpret_effect_size(0.6),
            EffectSizeMagnitude::Medium
        );
        assert_eq!(
            analyzer.interpret_effect_size(0.9),
            EffectSizeMagnitude::VeryLarge
        );
    }

    #[test]
    fn test_model_comparison() {
        let analyzer = AdvancedStatisticalAnalyzer::<f64>::new();

        let mut model_a = HashMap::new();
        let mut model_b = HashMap::new();

        model_a.insert("accuracy".to_string(), array![0.85, 0.87, 0.86, 0.88, 0.84]);
        model_b.insert("accuracy".to_string(), array![0.82, 0.84, 0.83, 0.85, 0.81]);

        let results = analyzer
            .compare_models(&model_a, &model_b)
            .expect("Test/example failed");

        assert!(results.effect_sizes.contains_key("accuracy"));
        assert!(results.confidence_intervals.contains_key("accuracy"));
        assert!(results.significance_tests.contains_key("accuracy"));
    }

    #[test]
    fn test_multi_dimensional_effect_size() {
        let mut metrics_a = HashMap::new();
        let mut metrics_b = HashMap::new();

        metrics_a.insert("accuracy".to_string(), array![0.85, 0.87, 0.86]);
        metrics_a.insert("precision".to_string(), array![0.80, 0.82, 0.81]);

        metrics_b.insert("accuracy".to_string(), array![0.82, 0.84, 0.83]);
        metrics_b.insert("precision".to_string(), array![0.77, 0.79, 0.78]);

        let effect_size =
            multi_dimensional_effect_size(&metrics_a, &metrics_b).expect("Test/example failed");
        assert!(effect_size > 0.0);
    }
}

#[cfg(test)]
mod erf_tail_tests {
    use super::*;
    use scirs2_core::ndarray::array;

    fn assert_rel(actual: f64, expected: f64, what: &str) {
        let rel = ((actual - expected) / expected).abs();
        assert!(
            rel < 1e-12,
            "{what}: got {actual:e}, expected {expected:e}, rel err {rel:e}"
        );
    }

    // scipy.stats: float(norm.cdf(-8.0)) -> 6.22096057427174e-16
    #[test]
    fn standard_normal_cdf_far_tail_matches_scipy() {
        let analyzer = AdvancedStatisticalAnalyzer::<f64>::new();
        let p = analyzer.standard_normal_cdf(-8.0).expect("cdf");
        assert_rel(p, 6.22096057427174e-16, "Phi(-8)");
    }

    // Power analysis of `compare_models` (equal groups of n = 5, a = [1..5], b = a + shift, so the
    // pooled-sd Cohen's d is |d| = shift / sqrt(2.5)). The function implements the two-sided
    // two-sample design with n observations per group:
    //   n_per_group = 2 ((z_{1-alpha/2} + z_{1-beta}) / d)^2,  required_sample_size = 2 n_per_group
    //   (both groups, rounded up), min_detectable_effect = (z_{1-alpha/2} + z_{1-beta}) sqrt(2 / n),
    //   power = 1 - T_df(t_{1-alpha/2, df} - |d| sqrt(n / 2)) with df = 2n - 2.
    // python3 -c "
    //   from scipy.stats import norm, t, nct; import math
    //   for al, be, sh in [(0.05, 0.20, 1.0), (0.01, 0.10, 2.0), (0.10, 0.05, 0.5)]:
    //       d = sh / math.sqrt(2.5); za = norm.isf(al / 2); zb = norm.isf(be)
    //       tot = 4 * ((za + zb) / d) ** 2; mde = (za + zb) * math.sqrt(2 / 5)
    //       dl = d * math.sqrt(5 / 2); tc = t.ppf(1 - al / 2, 8)
    //       print(al, be, sh, repr(tot), math.ceil(tot), repr(mde),
    //             repr(1 - t.cdf(tc - dl, 8)), repr(nct.sf(tc, 8, dl) + nct.cdf(-tc, 8, dl)))"   (SciPy 1.17.0)
    #[test]
    fn power_analysis_matches_textbook_formulas() {
        // (alpha, beta, shift, required total, min detectable effect, shifted-t power, exact power)
        let cases = [
            (
                0.05,
                0.20,
                1.0,
                79_usize,
                1.7718780696593195,
                0.11392525762702566,
                0.14325596430400786,
            ),
            (
                0.01,
                0.10,
                2.0,
                38,
                2.439621869819053,
                0.10615882100255258,
                0.16723487734893258,
            ),
            (
                0.10,
                0.05,
                0.5,
                433,
                2.08059355150223,
                0.10552578621902797,
                0.13546857599941714,
            ),
        ];
        for (alpha, beta, shift, want_n, want_mde, want_power, exact_power) in cases {
            let a = array![1.0, 2.0, 3.0, 4.0, 5.0];
            let b = a.mapv(|v| v + shift);
            let mut ma = HashMap::new();
            ma.insert("m".to_string(), a);
            let mut mb = HashMap::new();
            mb.insert("m".to_string(), b);
            let analyzer = AdvancedStatisticalAnalyzer::<f64>::new()
                .with_alpha(alpha)
                .with_beta(beta);
            let res = analyzer
                .compare_models(&ma, &mb)
                .expect("comparison")
                .power_analysis
                .expect("power analysis");
            assert_eq!(
                res.required_sample_size, want_n,
                "alpha={alpha} beta={beta}"
            );
            assert!(
                ((res.min_detectable_effect - want_mde) / want_mde).abs() < 1e-12,
                "mde {} vs {want_mde}",
                res.min_detectable_effect
            );
            assert!(
                ((res.power - want_power) / want_power).abs() < 1e-9,
                "power {} vs {want_power}",
                res.power
            );
            // The shifted-central-t power is only an approximation of the non-central-t power
            // (here n = 5 per group, df = 8): it is documented to stay within 0.07 absolute.
            assert!(
                (res.power - exact_power).abs() < 0.07,
                "shifted-t power {} too far from exact {exact_power}",
                res.power
            );
        }
    }
}
