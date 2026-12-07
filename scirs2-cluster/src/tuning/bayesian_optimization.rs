//! Bayesian optimization implementation for hyperparameter tuning
//!
//! This module provides Gaussian Process-based Bayesian optimization
//! for efficient hyperparameter search.

use scirs2_core::ndarray::Array2;
use scirs2_core::random::{rng, Rng, RngExt, SeedableRng};
use std::collections::HashMap;

use crate::error::{ClusteringError, Result};

use super::config::*;

/// Bayesian optimizer using Gaussian Processes
pub struct BayesianOptimizer {
    parameter_names: Vec<String>,
    acquisition_function: AcquisitionFunction,
    bayesian_state: BayesianState,
    random_seed: Option<u64>,
}

impl BayesianOptimizer {
    /// Create a new Bayesian optimizer
    pub fn new(
        parameter_names: Vec<String>,
        acquisition_function: AcquisitionFunction,
        random_seed: Option<u64>,
    ) -> Self {
        let bayesian_state = BayesianState {
            observations: Vec::new(),
            gp_mean: None,
            gp_covariance: None,
            acquisition_values: Vec::new(),
            parameter_names: parameter_names.clone(),
            gp_hyperparameters: GpHyperparameters {
                length_scales: vec![1.0; parameter_names.len()],
                signal_variance: 1.0,
                noise_variance: 0.1,
                kernel_type: KernelType::RBF { length_scale: 1.0 },
            },
            noise_level: 0.1,
            currentbest: f64::NEG_INFINITY,
        };

        Self {
            parameter_names,
            acquisition_function,
            bayesian_state,
            random_seed,
        }
    }

    /// Update observations with new parameter combinations
    pub fn update_observations(&mut self, combinations: &[HashMap<String, f64>]) {
        if combinations.is_empty() {
            return;
        }

        let n_samples = combinations.len();
        let _n_features = self.parameter_names.len();

        if n_samples < 2 {
            return;
        }

        self.optimize_gp_hyperparameters(combinations);
        self.build_covariance_matrix(combinations);
    }

    /// Optimize acquisition function to find next evaluation point
    pub fn optimize_acquisition_function(
        &self,
        search_space: &SearchSpace,
    ) -> Result<HashMap<String, f64>> {
        let mut best_acquisition = f64::NEG_INFINITY;
        let mut best_point = HashMap::new();

        let n_candidates = 1000;
        let candidates = self.generate_random_candidates(search_space, n_candidates)?;

        for candidate in candidates {
            let acquisition_value = self.evaluate_acquisition_function(&candidate);

            if acquisition_value > best_acquisition {
                best_acquisition = acquisition_value;
                best_point = candidate;
            }
        }

        Ok(best_point)
    }

    /// Generate random candidate points for acquisition optimization
    fn generate_random_candidates(
        &self,
        search_space: &SearchSpace,
        n_candidates: usize,
    ) -> Result<Vec<HashMap<String, f64>>> {
        let mut candidates = Vec::new();
        let mut rng = match self.random_seed {
            Some(seed) => scirs2_core::random::rngs::StdRng::seed_from_u64(seed),
            None => scirs2_core::random::rngs::StdRng::seed_from_u64(42),
        };

        for _ in 0..n_candidates {
            let mut candidate = HashMap::new();

            for (name, param) in &search_space.parameters {
                let value = match param {
                    HyperParameter::Integer { min, max } => rng.random_range(*min..=*max) as f64,
                    HyperParameter::Float { min, max } => rng.random_range(*min..=*max),
                    HyperParameter::Categorical { choices } => {
                        rng.random_range(0..choices.len()) as f64
                    }
                    HyperParameter::Boolean => {
                        if rng.random_range(0.0..1.0) < 0.5 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    HyperParameter::LogUniform { min, max } => {
                        let log_min = min.ln();
                        let log_max = max.ln();
                        let log_value = rng.random_range(log_min..=log_max);
                        log_value.exp()
                    }
                    HyperParameter::IntegerChoices { choices } => {
                        let idx = rng.random_range(0..choices.len());
                        choices[idx] as f64
                    }
                };

                candidate.insert(name.clone(), value);
            }

            candidates.push(candidate);
        }

        Ok(candidates)
    }

    /// Evaluate acquisition function at a point
    fn evaluate_acquisition_function(&self, point: &HashMap<String, f64>) -> f64 {
        let x = self.extract_feature_vector(point);
        let (mean, variance) = self.predict_gp(&x);
        let std_dev = variance.sqrt();

        match &self.acquisition_function {
            AcquisitionFunction::ExpectedImprovement => {
                self.expected_improvement(mean, std_dev, self.bayesian_state.currentbest)
            }
            AcquisitionFunction::UpperConfidenceBound { beta } => mean + beta * std_dev,
            AcquisitionFunction::ProbabilityOfImprovement => {
                self.probability_of_improvement(mean, std_dev, self.bayesian_state.currentbest)
            }
            AcquisitionFunction::EntropySearch => -variance * (variance.ln()),
            AcquisitionFunction::KnowledgeGradient => std_dev * (1.0 / (1.0 + variance)),
            AcquisitionFunction::ThompsonSampling => {
                let mut rng = scirs2_core::random::rng();
                let sample: f64 = rng.random_range(0.0..1.0);
                mean + std_dev * self.inverse_normal_cdf(sample)
            }
        }
    }

    /// Expected Improvement acquisition function
    fn expected_improvement(&self, mean: f64, std_dev: f64, currentbest: f64) -> f64 {
        if std_dev <= 1e-10 {
            return 0.0;
        }

        let improvement = mean - currentbest;
        let z = improvement / std_dev;

        improvement * self.normal_cdf(z) + std_dev * self.normal_pdf(z)
    }

    /// Probability of Improvement acquisition function
    fn probability_of_improvement(&self, mean: f64, std_dev: f64, currentbest: f64) -> f64 {
        if std_dev <= 1e-10 {
            return if mean > currentbest { 1.0 } else { 0.0 };
        }

        let z = (mean - currentbest) / std_dev;
        self.normal_cdf(z)
    }

    /// Gaussian Process prediction
    fn predict_gp(&self, x: &[f64]) -> (f64, f64) {
        if self.bayesian_state.observations.is_empty() {
            return (0.0, 1.0);
        }

        let mut mean = 0.0;
        let mut variance = 1.0;

        let mut total_weight = 0.0;
        for (params, score) in &self.bayesian_state.observations {
            let x_obs = self.extract_feature_vector(params);
            let similarity = self.compute_kernel(x, &x_obs);
            mean += similarity * score;
            total_weight += similarity;
        }

        if total_weight > 1e-10 {
            mean /= total_weight;
            variance = 1.0 - total_weight.min(1.0);
        }

        (mean, variance.max(1e-6))
    }

    /// Compute kernel function
    fn compute_kernel(&self, x1: &[f64], x2: &[f64]) -> f64 {
        match &self.bayesian_state.gp_hyperparameters.kernel_type {
            KernelType::RBF { length_scale } => {
                let squared_distance: f64 =
                    x1.iter().zip(x2.iter()).map(|(a, b)| (a - b).powi(2)).sum();
                self.bayesian_state.gp_hyperparameters.signal_variance
                    * (-squared_distance / (2.0 * length_scale.powi(2))).exp()
            }
            KernelType::Matern { length_scale, nu } => {
                let distance: f64 = x1
                    .iter()
                    .zip(x2.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();

                if distance == 0.0 {
                    self.bayesian_state.gp_hyperparameters.signal_variance
                } else {
                    let scaled_distance = (2.0 * nu).sqrt() * distance / length_scale;
                    let bessel_term = if nu == &0.5 {
                        (-scaled_distance).exp()
                    } else if nu == &1.5 {
                        (1.0 + scaled_distance) * (-scaled_distance).exp()
                    } else {
                        (-scaled_distance).exp()
                    };
                    self.bayesian_state.gp_hyperparameters.signal_variance * bessel_term
                }
            }
            KernelType::Linear => {
                let dot_product: f64 = x1.iter().zip(x2.iter()).map(|(a, b)| a * b).sum();
                self.bayesian_state.gp_hyperparameters.signal_variance * dot_product
            }
            KernelType::Polynomial { degree } => {
                let dot_product: f64 = x1.iter().zip(x2.iter()).map(|(a, b)| a * b).sum();
                self.bayesian_state.gp_hyperparameters.signal_variance
                    * (1.0 + dot_product).powf(*degree as f64)
            }
        }
    }

    /// Optimize GP hyperparameters using maximum likelihood
    fn optimize_gp_hyperparameters(&mut self, combinations: &[HashMap<String, f64>]) {
        if combinations.len() < 3 {
            return;
        }

        for (i, param_name) in self.parameter_names.iter().enumerate() {
            let values: Vec<f64> = combinations
                .iter()
                .filter_map(|c| c.get(param_name))
                .copied()
                .collect();

            if !values.is_empty() {
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let variance =
                    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;

                if i < self.bayesian_state.gp_hyperparameters.length_scales.len() {
                    self.bayesian_state.gp_hyperparameters.length_scales[i] =
                        variance.sqrt().max(0.1);
                }
            }
        }

        if !self.bayesian_state.observations.is_empty() {
            let scores: Vec<f64> = self
                .bayesian_state
                .observations
                .iter()
                .map(|(_, s)| *s)
                .collect();
            let score_mean = scores.iter().sum::<f64>() / scores.len() as f64;
            let score_variance =
                scores.iter().map(|s| (s - score_mean).powi(2)).sum::<f64>() / scores.len() as f64;

            self.bayesian_state.gp_hyperparameters.signal_variance = score_variance.max(0.1);
            self.bayesian_state.gp_hyperparameters.noise_variance =
                (score_variance * 0.1).max(0.01);
        }
    }

    /// Build covariance matrix for Gaussian Process
    fn build_covariance_matrix(&mut self, combinations: &[HashMap<String, f64>]) {
        let n_samples = combinations.len();
        let mut covariance = Array2::zeros((n_samples, n_samples));

        for i in 0..n_samples {
            for j in 0..n_samples {
                let x_i = self.extract_feature_vector(&combinations[i]);
                let x_j = self.extract_feature_vector(&combinations[j]);
                covariance[[i, j]] = self.compute_kernel(&x_i, &x_j);
            }
        }

        for i in 0..n_samples {
            covariance[[i, i]] += self.bayesian_state.gp_hyperparameters.noise_variance;
        }

        self.bayesian_state.gp_covariance = Some(covariance);
    }

    /// Extract feature vector from parameter map
    fn extract_feature_vector(&self, params: &HashMap<String, f64>) -> Vec<f64> {
        self.parameter_names
            .iter()
            .map(|name| params.get(name).copied().unwrap_or(0.0))
            .collect()
    }

    /// Standard normal CDF (accurate in both tails).
    fn normal_cdf(&self, x: f64) -> f64 {
        scirs2_core::numeric::erf::norm_cdf(x)
    }

    /// Standard normal PDF.
    fn normal_pdf(&self, x: f64) -> f64 {
        scirs2_core::numeric::erf::norm_pdf(x)
    }

    /// Inverse standard normal CDF `Phi^-1(p)` (accurate to a few ulps); `-inf` at 0, `+inf` at 1.
    fn inverse_normal_cdf(&self, p: f64) -> f64 {
        scirs2_core::numeric::erf::norm_ppf(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inverse_normal_cdf_matches_scipy() {
        // Truth (SciPy 1.17.0):
        //   python3 -c "import scipy.stats as st; [print(repr(float(st.norm.ppf(p)))) for p in
        //   (0.975, 0.5 + 1e-6, 1e-10)]"
        let opt = BayesianOptimizer::new(
            vec!["p".to_string()],
            AcquisitionFunction::ExpectedImprovement,
            Some(0),
        );
        let cases = [
            (0.975_f64, 1.959_963_984_540_054_f64),
            (0.5 + 1e-6, 2.506_628_274_705_705_2e-6),
            (1e-10, -6.361_340_902_404_056),
        ];
        for (p, want) in cases {
            let got = opt.inverse_normal_cdf(p);
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "inverse_normal_cdf({p:e}) = {got:e}, want {want:e}"
            );
        }
        assert_eq!(opt.inverse_normal_cdf(0.0), f64::NEG_INFINITY);
        assert_eq!(opt.inverse_normal_cdf(1.0), f64::INFINITY);
    }

    #[test]
    fn test_expected_improvement_far_lower_tail() {
        // Truth (mpmath 1.3.0, 40 digits):
        //   from mpmath import mp, ncdf, npdf; mp.dps = 40
        //   npdf(-8) + (-8)*ncdf(-8) = 7.550262411946498913738848e-17   (z = -8, sigma = 1)
        let opt = BayesianOptimizer::new(
            vec!["p".to_string()],
            AcquisitionFunction::ExpectedImprovement,
            Some(0),
        );
        let ei = opt.expected_improvement(-8.0, 1.0, 0.0);
        let want = 7.550_262_411_946_499e-17_f64;
        assert!(((ei - want) / want).abs() < 1e-12, "ei = {ei:e}");
        // Lower tail of the normal CDF keeps relative accuracy as well.
        let cdf = opt.normal_cdf(-8.0);
        let want_cdf = 6.220_960_574_271_784e-16_f64;
        assert!(((cdf - want_cdf) / want_cdf).abs() < 1e-12, "cdf = {cdf:e}");
    }
}
