//! Factor Analysis
//!
//! Factor analysis is a dimensionality reduction technique that identifies latent factors
//! that explain the correlations among observed variables.

use crate::error::{StatsError, StatsResult as Result};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Axis};
use scirs2_core::random::{rngs::StdRng, SeedableRng};
use scirs2_core::validation::*;

/// Factor Analysis model
#[derive(Debug, Clone)]
pub struct FactorAnalysis {
    /// Number of factors to extract
    pub n_factors: usize,
    /// Maximum number of evaluations of the likelihood, for each of the two starts of the fit
    pub max_iter: usize,
    /// Convergence tolerance: gain in the log-likelihood that a further step would bring
    pub tol: f64,
    /// Rotation of the loadings
    pub rotation: RotationType,
    /// Without effect: the fit uses no random numbers
    pub random_state: Option<u64>,
}

/// Type of factor rotation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RotationType {
    /// No rotation
    None,
    /// Varimax rotation (orthogonal)
    Varimax,
    /// Promax rotation (oblique)
    Promax,
}

/// Result of factor analysis
#[derive(Debug, Clone)]
pub struct FactorAnalysisResult {
    /// Factor loadings matrix (p x k), after the rotation. Without a rotation and with varimax the
    /// covariance matrix of the model is `L L' + diag(noise_variance)`; promax gives correlated
    /// factors, for which this does not hold.
    pub loadings: Array2<f64>,
    /// Specific variances (unique factors). A variance that is very small against the variance of
    /// its variable (a communality above 0.99, say) marks a Heywood case: the likelihood hardly
    /// depends on this variance, and usually there are more factors than the data support.
    pub noise_variance: Array1<f64>,
    /// Factor scores for training data (n x k), by weighted least squares (Bartlett)
    pub scores: Array2<f64>,
    /// Mean of training data
    pub mean: Array1<f64>,
    /// Log-likelihood of the model for all samples
    pub log_likelihood: f64,
    /// Number of evaluations of the likelihood until convergence
    pub n_iter: usize,
    /// Proportion of the variance of the data explained by each factor
    pub explained_variance_ratio: Array1<f64>,
    /// Communalities (proportion of variance in each variable explained by factors)
    pub communalities: Array1<f64>,
}

impl Default for FactorAnalysis {
    fn default() -> Self {
        Self {
            n_factors: 2,
            max_iter: 1000,
            tol: 1e-6,
            rotation: RotationType::Varimax,
            random_state: None,
        }
    }
}

impl FactorAnalysis {
    /// Create a new factor analysis instance
    pub fn new(n_factors: usize) -> Result<Self> {
        check_positive(n_factors, "n_factors")?;
        Ok(Self {
            n_factors,
            ..Default::default()
        })
    }

    /// Set maximum iterations
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set convergence tolerance
    pub fn with_tolerance(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set rotation type
    pub fn with_rotation(mut self, rotation: RotationType) -> Self {
        self.rotation = rotation;
        self
    }

    /// Set random state
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = Some(seed);
        self
    }

    /// Fit the factor analysis model by maximum likelihood.
    ///
    /// For given noise variances the best loadings are known in closed form (from the singular
    /// value decomposition of the scaled data), so that only the noise variances are iterated, by a
    /// quasi-Newton method (BFGS) for their logarithms. No step lowers the likelihood. It runs on
    /// standardized variables: the result does not depend on the units of the data. With too many
    /// factors the likelihood can have several maxima; the better one from two starts is returned.
    ///
    /// The noise variance of a variable is kept above `1e-6` times its variance. With more factors
    /// than the data support, one of the variances often goes towards zero (Heywood case) while
    /// the likelihood is flat. The fit ends then as in every other case, when the likelihood gains
    /// no more than `tol`; see [`FactorAnalysisResult::noise_variance`] for how to notice it.
    ///
    /// # Errors
    ///
    /// If the data are not finite, have fewer than two samples or a constant variable, if there
    /// are not fewer factors than variables, or if the likelihood still rises after `max_iter`
    /// evaluations.
    pub fn fit(&self, data: ArrayView2<f64>) -> Result<FactorAnalysisResult> {
        Ok(self.fit_with_correlations(data)?.0)
    }

    /// [`fit`](Self::fit), and the correlations of the factors, which are the identity except for
    /// promax
    pub(crate) fn fit_with_correlations(
        &self,
        data: ArrayView2<f64>,
    ) -> Result<(FactorAnalysisResult, Array2<f64>)> {
        checkarray_finite(&data, "data")?;
        let (n_samples, n_features) = data.dim();

        if n_samples < 2 {
            return Err(StatsError::InvalidArgument(
                "n_samples must be at least 2".to_string(),
            ));
        }

        if self.n_factors == 0 || self.n_factors >= n_features {
            return Err(StatsError::InvalidArgument(format!(
                "n_factors ({}) must be positive and less than n_features ({})",
                self.n_factors, n_features
            )));
        }

        // Center and standardize the data
        let mean = data
            .mean_axis(Axis(0))
            .ok_or_else(|| StatsError::InvalidArgument("the data are empty".to_string()))?;
        let centereddata = &data - &mean;
        let deviations = centereddata.map_axis(Axis(0), |x| {
            let largest = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if largest == 0.0 {
                return 0.0;
            }
            // relative to the largest value, so that the squares stay in the range
            let sum: f64 = x.iter().map(|v| (v / largest).powi(2)).sum();
            largest * (sum / n_samples as f64).sqrt()
        });
        for (j, (deviation, m)) in deviations.iter().zip(&mean).enumerate() {
            if *deviation <= 1e-14 * m.abs() {
                return Err(StatsError::InvalidArgument(format!(
                    "variable {j} is constant; factor analysis needs a variance"
                )));
            }
        }
        // `root' * root` is the correlation matrix, with as few rows as possible
        let standardized = &centereddata / &deviations / (n_samples as f64).sqrt();
        let (_, s, vt) = svd(&standardized)?;
        let root = &vt * &s.insert_axis(Axis(1));

        let (psi, log_likelihood, n_iter) = self.maximize(&root, n_samples)?;
        let loadings = self.profile(&root, &psi)?.loadings;
        let loadings = &loadings * &deviations.view().insert_axis(Axis(1));
        let noise_variance = &psi * &deviations * &deviations;
        let log_likelihood =
            log_likelihood - n_samples as f64 * deviations.iter().map(|d| d.ln()).sum::<f64>();

        // The rotation changes neither the covariance matrix nor the likelihood.
        let common = loadings.map_axis(Axis(1), |row| row.dot(&row));
        let total = &common + &noise_variance;
        let (rotated, correlations) = match self.rotation {
            RotationType::None => (loadings, Array2::eye(self.n_factors)),
            RotationType::Varimax => (varimax(&loadings), Array2::eye(self.n_factors)),
            RotationType::Promax => promax(&varimax(&loadings))?,
        };
        // Common variance of a factor; for correlated factors it includes half of what the factor
        // shares with each of the others, so that the sum is the common variance of all.
        let per_factor = (rotated.t().dot(&rotated) * &correlations).sum_axis(Axis(1));

        let scores = factor_scores(&centereddata, &rotated, &noise_variance)?;

        let result = FactorAnalysisResult {
            explained_variance_ratio: per_factor / total.sum(),
            communalities: common / &total,
            loadings: rotated,
            noise_variance,
            scores,
            mean,
            log_likelihood,
            n_iter,
        };
        Ok((result, correlations))
    }

    /// Best loadings for the noise variances `psi` (of standardized variables), the common
    /// variances that belong to them, and the log-likelihood per sample.
    fn profile(&self, root: &Array2<f64>, psi: &Array1<f64>) -> Result<Profile> {
        let scales = psi.mapv(f64::sqrt);
        let (_, s, vt) = svd(&(root / &scales))?;
        let mut loadings = Array2::zeros((psi.len(), self.n_factors));
        let mut deviance = psi.len() as f64 * (2.0 * std::f64::consts::PI).ln()
            + psi.iter().map(|p| p.ln()).sum::<f64>();
        for (i, sigma) in s.iter().enumerate() {
            let square = sigma * sigma;
            if i < self.n_factors && square > 1.0 {
                deviance += square.ln() + 1.0;
                let column = &vt.row(i) * &scales * (square - 1.0).sqrt();
                loadings.column_mut(i).assign(&column);
            } else {
                deviance += square;
            }
        }
        let common = loadings.map_axis(Axis(1), |row| row.dot(&row));
        Ok(Profile {
            loadings,
            common,
            log_likelihood: -0.5 * deviance,
        })
    }

    /// Maximizes the likelihood over the noise variances of standardized variables. Returns them
    /// with the log-likelihood of all samples and the number of evaluations.
    fn maximize(&self, root: &Array2<f64>, n_samples: usize) -> Result<(Array1<f64>, f64, usize)> {
        let p = root.ncols();
        let mut evaluations = 0;

        // First start: some steps of the expectation maximization, away from poor maxima
        let mut em = Array1::from_elem(p, 1.0 - 1e-3);
        for _ in 0..EM_STEPS.min(self.max_iter) {
            let common = self.profile(root, &em)?.common;
            em = common.mapv(|x| (1.0 - x).clamp(SMALLEST_NOISE, 1.0));
            evaluations += 1;
        }
        let mut best = self.ascend(root, em, n_samples, &mut evaluations)?;

        // Second start: from the squared multiple correlations (K. G. Joereskog 1967)
        if let Some(start) = self.multiple_correlations(root) {
            let other = self.ascend(root, start, n_samples, &mut evaluations)?;
            let better = |a: &Maximum, b: &Maximum| a.log_likelihood > b.log_likelihood;
            if other.converged && (!best.converged || better(&other, &best)) {
                best = other;
            }
        }
        if !best.converged {
            return Err(StatsError::ConvergenceError(format!(
                "factor analysis: the log-likelihood still rises after {} evaluations",
                self.max_iter
            )));
        }
        Ok((best.psi, best.log_likelihood, evaluations))
    }

    /// `(1 - k / 2p) / diag(R^-1)`, if the correlation matrix `R` has an inverse
    fn multiple_correlations(&self, root: &Array2<f64>) -> Option<Array1<f64>> {
        let p = root.ncols();
        if root.nrows() < p {
            return None;
        }
        let inverse = scirs2_linalg::inv(&root.t().dot(root).view(), None).ok()?;
        let factor = 1.0 - 0.5 * self.n_factors as f64 / p as f64;
        let start = inverse.diag().mapv(|x| factor / x);
        start
            .iter()
            .all(|x| x.is_finite() && *x > 0.0)
            .then(|| start.mapv(|x| x.clamp(SMALLEST_NOISE, 1.0)))
    }

    /// Climbs to a maximum from the noise variances `start`: BFGS for the logarithms between
    /// their bounds, with a line search that never lowers the likelihood.
    fn ascend(
        &self,
        root: &Array2<f64>,
        start: Array1<f64>,
        n_samples: usize,
        evaluations: &mut usize,
    ) -> Result<Maximum> {
        let samples = n_samples as f64;
        let lowest = SMALLEST_NOISE.ln();
        // negative log-likelihood and its gradient for the logarithms
        let mut evaluate = |x: &Array1<f64>| -> Result<(f64, Array1<f64>)> {
            *evaluations += 1;
            let psi = x.mapv(f64::exp);
            let there = self.profile(root, &psi)?;
            let gradient = (&psi + &there.common - 1.0) / &psi * (0.5 * samples);
            Ok((-samples * there.log_likelihood, gradient))
        };
        let end = |x: &Array1<f64>, value: f64, converged: bool| Maximum {
            psi: x.mapv(f64::exp),
            log_likelihood: -value,
            converged,
        };

        let mut x = start.mapv(f64::ln);
        let p = x.len();
        let plain = Array2::<f64>::eye(p) * (2.0 / samples);
        let (mut value, mut gradient) = evaluate(&x)?;
        let mut spent = 1;
        let mut inverse = plain.clone();
        // no curvature has been seen yet
        let mut fresh = true;
        while spent < self.max_iter {
            // variables that the gradient presses against a bound stay there
            let held = |i: usize| {
                (x[i] <= lowest && gradient[i] > 0.0) || (x[i] >= 0.0 && gradient[i] < 0.0)
            };
            let free = Array1::from_shape_fn(p, |i| if held(i) { 0.0 } else { 1.0 });
            let pull = &gradient * &free;
            let mut direction = inverse.dot(&pull) * &free * -1.0;
            // what a step would gain if the likelihood were quadratic
            let expected = -0.5 * pull.dot(&direction);
            if (!fresh && expected < self.tol) || pull.iter().all(|g| *g == 0.0) {
                return Ok(end(&x, value, true));
            }
            let longest = direction.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
            direction *= (3.0 / longest).min(1.0);

            let mut length = 1.0;
            let mut found = None;
            while found.is_none() && length > 1e-6 && spent < self.max_iter {
                let there = (&x + &(&direction * length)).mapv(|v| v.clamp(lowest, 0.0));
                let (v, g) = evaluate(&there)?;
                spent += 1;
                if v <= value + 1e-4 * gradient.dot(&(&there - &x)) {
                    found = Some((there, v, g));
                }
                length *= 0.4;
            }
            let Some((there, v, g)) = found else {
                if spent >= self.max_iter {
                    break;
                }
                if fresh {
                    // not even the gradient leads upwards: the maximum within rounding
                    return Ok(end(&x, value, true));
                }
                inverse.assign(&plain);
                fresh = true;
                continue;
            };

            let step = &there - &x;
            let change = &g - &gradient;
            let curvature = step.dot(&change);
            if curvature > 1e-10 * (step.dot(&step) * change.dot(&change)).sqrt() {
                if fresh {
                    inverse = Array2::eye(p) * (curvature / change.dot(&change));
                    fresh = false;
                }
                let moved = inverse.dot(&change);
                let scale = (1.0 + change.dot(&moved) / curvature) / curvature;
                for ((i, j), h) in inverse.indexed_iter_mut() {
                    *h += scale * step[i] * step[j]
                        - (moved[i] * step[j] + step[i] * moved[j]) / curvature;
                }
            }
            (x, value, gradient) = (there, v, g);
        }
        Ok(end(&x, value, false))
    }

    /// Transform new data to factor space
    pub fn transform(
        &self,
        data: ArrayView2<f64>,
        result: &FactorAnalysisResult,
    ) -> Result<Array2<f64>> {
        checkarray_finite(&data, "data")?;

        if data.ncols() != result.mean.len() {
            return Err(StatsError::DimensionMismatch(format!(
                "data has {} features, expected {}",
                data.ncols(),
                result.mean.len()
            )));
        }

        // Center the data
        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= &result.mean;
        }

        factor_scores(&centered, &result.loadings, &result.noise_variance)
    }
}

/// Smallest noise variance of a standardized variable
const SMALLEST_NOISE: f64 = 1e-6;

/// Steps of the expectation maximization before the quasi-Newton method
const EM_STEPS: usize = 20;

/// What the noise variances determine, see [`FactorAnalysis::profile`]
struct Profile {
    loadings: Array2<f64>,
    common: Array1<f64>,
    log_likelihood: f64,
}

/// Where [`FactorAnalysis::ascend`] ended
struct Maximum {
    psi: Array1<f64>,
    log_likelihood: f64,
    converged: bool,
}

fn svd(a: &Array2<f64>) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>)> {
    scirs2_linalg::svd(&a.view(), false, None)
        .map_err(|e| StatsError::ComputationError(format!("singular value decomposition: {e}")))
}

/// Varimax rotation: the orthogonal rotation of the loadings that maximizes the variance of their
/// squares, by plane rotations with the best angle for every pair of factors.
fn varimax(loadings: &Array2<f64>) -> Array2<f64> {
    orthomax(loadings, 1.0)
}

/// Orthogonal rotation that maximizes the sum over the factors of `sum(l^4) - gamma / p *
/// sum(l^2)^2`: varimax for `gamma = 1`, quartimax for `gamma = 0`.
pub(crate) fn orthomax(loadings: &Array2<f64>, gamma: f64) -> Array2<f64> {
    let (p, k) = loadings.dim();
    let weight = gamma / p as f64;
    let mut rotated = loadings.clone();
    for _ in 0..1000 {
        let mut largest = 0.0_f64;
        for i in 0..k {
            for j in i + 1..k {
                let (mut a, mut b, mut c, mut d) = (0.0, 0.0, 0.0, 0.0);
                for row in rotated.rows() {
                    let u = row[i] * row[i] - row[j] * row[j];
                    let v = 2.0 * row[i] * row[j];
                    a += u;
                    b += v;
                    c += u * u - v * v;
                    d += 2.0 * u * v;
                }
                let angle = 0.25 * (d - 2.0 * weight * a * b).atan2(c - weight * (a * a - b * b));
                largest = largest.max(angle.abs());
                let (sin, cos) = angle.sin_cos();
                for mut row in rotated.rows_mut() {
                    let (x, y) = (row[i], row[j]);
                    row[i] = x * cos + y * sin;
                    row[j] = y * cos - x * sin;
                }
            }
        }
        if largest < 1e-10 {
            break;
        }
    }
    rotated
}

/// Promax rotation of varimax loadings, as `(pattern, correlations of the factors)`: a least
/// squares fit to the fourth powers of the loadings (with their signs), scaled so that the factors
/// have variance 1. `pattern * correlations * pattern'` is the common covariance.
fn promax(varimax: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)> {
    let k = varimax.ncols();
    let failed = |e| StatsError::ComputationError(format!("promax rotation: {e}"));
    let sizes = varimax.map_axis(Axis(0), |column| column.dot(&column));
    let largest = sizes.fold(0.0_f64, |m, x| m.max(*x));
    // factors without loadings cannot be rotated
    let active: Vec<usize> = (0..k).filter(|&i| sizes[i] > 1e-20 * largest).collect();
    let mut pattern = varimax.clone();
    let mut correlations = Array2::eye(k);
    if active.len() > 1 {
        let v = varimax.select(Axis(1), &active);
        let target = v.mapv(|x| x * x.abs().powi(3));
        let normal = scirs2_linalg::inv(&v.t().dot(&v).view(), None).map_err(failed)?;
        let fit = normal.dot(&v.t().dot(&target));
        let variances = scirs2_linalg::inv(&fit.t().dot(&fit).view(), None).map_err(failed)?;
        let deviations = variances.diag().mapv(f64::sqrt);
        let rotated = v.dot(&(&fit * &deviations));
        for (a, &i) in active.iter().enumerate() {
            pattern.column_mut(i).assign(&rotated.column(a));
            for (b, &j) in active.iter().enumerate() {
                correlations[[i, j]] = variances[[a, b]] / (deviations[a] * deviations[b]);
            }
        }
    }
    Ok((pattern, correlations))
}

/// Factor scores by weighted least squares (Bartlett): `(L' Psi^-1 L)^-1 L' Psi^-1 x`. A factor
/// without loadings gets the score 0.
fn factor_scores(
    centered: &Array2<f64>,
    loadings: &Array2<f64>,
    noise_variance: &Array1<f64>,
) -> Result<Array2<f64>> {
    // least squares for `x / sd` with the matrix `L / sd`
    let deviations = noise_variance.mapv(f64::sqrt);
    let scaled = loadings / &deviations.view().insert_axis(Axis(1));
    let (u, s, vt) = svd(&scaled)?;
    let largest = s.fold(0.0_f64, |m, x| m.max(*x));
    let inverse = s.mapv(|x| if x > 1e-10 * largest { 1.0 / x } else { 0.0 });
    let weights = (&u * &inverse).dot(&vt);
    Ok((centered / &deviations).dot(&weights))
}

/// Exploratory Factor Analysis (EFA) utilities
pub mod efa {
    use super::*;

    /// Determine optimal number of factors using parallel analysis
    pub fn parallel_analysis(
        data: ArrayView2<f64>,
        n_simulations: usize,
        percentile: f64,
        seed: Option<u64>,
    ) -> Result<usize> {
        checkarray_finite(&data, "data")?;
        check_positive(n_simulations, "n_simulations")?;

        if percentile <= 0.0 || percentile >= 100.0 {
            return Err(StatsError::InvalidArgument(
                "percentile must be between 0 and 100".to_string(),
            ));
        }

        let (n_samples, n_features) = data.dim();

        // Compute eigenvalues of real data correlation matrix
        let real_eigenvalues = compute_correlation_eigenvalues(data)?;

        // Initialize RNG
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                use std::time::{SystemTime, UNIX_EPOCH};
                let s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                StdRng::seed_from_u64(s)
            }
        };

        // Generate random data and compute eigenvalues
        let mut simulated_eigenvalues = Vec::with_capacity(n_simulations);

        for _ in 0..n_simulations {
            // Generate random normal data with same dimensions
            let mut randomdata = Array2::zeros((n_samples, n_features));
            use scirs2_core::random::{Distribution, Normal};
            let normal = Normal::new(0.0, 1.0).map_err(|e| {
                StatsError::ComputationError(format!("Failed to create normal distribution: {}", e))
            })?;

            for i in 0..n_samples {
                for j in 0..n_features {
                    randomdata[[i, j]] = normal.sample(&mut rng);
                }
            }

            let eigenvalues = compute_correlation_eigenvalues(randomdata.view())?;
            simulated_eigenvalues.push(eigenvalues);
        }

        // Compute percentile thresholds
        let mut thresholds = Array1::zeros(n_features);
        for i in 0..n_features {
            let mut values: Vec<f64> = simulated_eigenvalues.iter().map(|ev| ev[i]).collect();
            values.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

            let index = ((percentile / 100.0) * (n_simulations - 1) as f64).round() as usize;
            thresholds[i] = values[index.min(n_simulations - 1)];
        }

        // Count factors where real eigenvalue > threshold
        let mut n_factors = 0;
        for i in 0..n_features {
            if real_eigenvalues[i] > thresholds[i] {
                n_factors += 1;
            } else {
                break;
            }
        }

        Ok(n_factors.max(1)) // At least 1 factor
    }

    /// Compute eigenvalues of correlation matrix
    fn compute_correlation_eigenvalues(data: ArrayView2<f64>) -> Result<Array1<f64>> {
        // Center data
        let mean = data.mean_axis(Axis(0)).expect("Operation failed");
        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= &mean;
        }

        // Compute correlation matrix
        let cov = centered.t().dot(&centered) / (data.nrows() - 1) as f64;

        // Standardize to correlation
        let mut corr = cov.clone();
        for i in 0..corr.nrows() {
            for j in 0..corr.ncols() {
                let std_i = cov[[i, i]].sqrt();
                let std_j = cov[[j, j]].sqrt();
                if std_i > 1e-10 && std_j > 1e-10 {
                    corr[[i, j]] = cov[[i, j]] / (std_i * std_j);
                }
            }
        }

        // Compute eigenvalues using scirs2_linalg
        let (eigenvalues, _eigenvectors) =
            scirs2_linalg::eigh_f64_lapack(&corr.view()).map_err(|e| {
                StatsError::ComputationError(format!("Eigenvalue decomposition failed: {}", e))
            })?;

        // Sort in descending order
        let mut sorted_eigenvalues: Vec<f64> = eigenvalues.to_vec();
        sorted_eigenvalues.sort_by(|a: &f64, b: &f64| b.partial_cmp(a).expect("Operation failed"));

        Ok(Array1::from_vec(sorted_eigenvalues))
    }

    /// Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy
    pub fn kmo_test(data: ArrayView2<f64>) -> Result<f64> {
        checkarray_finite(&data, "data")?;

        // Compute correlation matrix
        let mean = data.mean_axis(Axis(0)).expect("Operation failed");
        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= &mean;
        }

        let cov = centered.t().dot(&centered) / (data.nrows() - 1) as f64;
        let n = cov.nrows();

        // Standardize to correlation
        let mut corr = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let std_i = cov[[i, i]].sqrt();
                let std_j = cov[[j, j]].sqrt();
                if std_i > 1e-10 && std_j > 1e-10 {
                    corr[[i, j]] = cov[[i, j]] / (std_i * std_j);
                } else if i == j {
                    corr[[i, j]] = 1.0;
                }
            }
        }

        // Compute anti-image correlation matrix
        let corr_inv = scirs2_linalg::inv(&corr.view(), None).map_err(|e| {
            StatsError::ComputationError(format!("Failed to invert correlation matrix: {}", e))
        })?;

        // Compute KMO statistic
        let mut sum_squared_corr = 0.0;
        let mut sum_squared_partial = 0.0;

        for i in 0..n {
            for j in 0..n {
                if i != j {
                    sum_squared_corr += corr[[i, j]] * corr[[i, j]];

                    // Partial correlation
                    let partial = -corr_inv[[i, j]] / (corr_inv[[i, i]] * corr_inv[[j, j]]).sqrt();
                    sum_squared_partial += partial * partial;
                }
            }
        }

        let kmo = sum_squared_corr / (sum_squared_corr + sum_squared_partial);
        Ok(kmo)
    }

    /// Bartlett's test of sphericity
    pub fn bartlett_test(data: ArrayView2<f64>) -> Result<(f64, f64)> {
        checkarray_finite(&data, "data")?;
        let (n, p) = data.dim();

        if n <= p {
            return Err(StatsError::InvalidArgument(
                "Number of samples must exceed number of variables".to_string(),
            ));
        }

        // Compute correlation matrix
        let mean = data.mean_axis(Axis(0)).expect("Operation failed");
        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= &mean;
        }

        let cov = centered.t().dot(&centered) / (n - 1) as f64;

        // Standardize to correlation
        let mut corr = Array2::zeros((p, p));
        for i in 0..p {
            for j in 0..p {
                let std_i = cov[[i, i]].sqrt();
                let std_j = cov[[j, j]].sqrt();
                if std_i > 1e-10 && std_j > 1e-10 {
                    corr[[i, j]] = cov[[i, j]] / (std_i * std_j);
                } else if i == j {
                    corr[[i, j]] = 1.0;
                }
            }
        }

        // Compute test statistic
        let det_corr = scirs2_linalg::det(&corr.view(), None).map_err(|e| {
            StatsError::ComputationError(format!("Failed to compute determinant: {}", e))
        })?;

        if det_corr <= 0.0 {
            return Err(StatsError::ComputationError(
                "Correlation matrix must be positive definite".to_string(),
            ));
        }

        let chi2 = -(n as f64 - 1.0 - (2.0 * p as f64 + 5.0) / 6.0) * det_corr.ln();
        let df = p * (p - 1) / 2;

        // p-value from the chi-square distribution
        let p_value = scirs2_core::numeric::gammainc::chi2_sf(chi2, df as f64);

        Ok((chi2, p_value))
    }
}
