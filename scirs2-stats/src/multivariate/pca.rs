//! Principal Component Analysis (PCA)
//!
//! PCA is a dimensionality reduction technique that finds the directions of maximum variance
//! in high-dimensional data and projects the data onto a lower-dimensional subspace.

use crate::error::{StatsError, StatsResult as Result};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Axis};
use scirs2_core::validation::*;

/// Principal Component Analysis
#[derive(Debug, Clone)]
pub struct PCA {
    /// Number of components to keep
    pub n_components: Option<usize>,
    /// Whether to use SVD instead of eigendecomposition  
    pub svd_solver: SvdSolver,
    /// Whether to center the data
    pub center: bool,
    /// Whether to scale the data to unit variance
    pub scale: bool,
    /// Random state for randomized solver
    pub random_state: Option<u64>,
}

/// SVD solver type
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SvdSolver {
    /// Full SVD
    Full,
    /// Randomized SVD (for large datasets)
    Randomized,
    /// Automatically choose based on data size
    Auto,
}

/// Result of PCA fit
#[derive(Debug, Clone)]
pub struct PCAResult {
    /// Principal components (eigenvectors)
    pub components: Array2<f64>,
    /// Explained variance for each component
    pub explained_variance: Array1<f64>,
    /// Fraction of the variance of the whole data that each component explains. The sum is less
    /// than 1 if there are fewer components than features with a variance.
    pub explained_variance_ratio: Array1<f64>,
    /// Singular values corresponding to each component
    pub singular_values: Array1<f64>,
    /// Mean of the training data
    pub mean: Array1<f64>,
    /// Standard deviation of the training data (if scaling was used)
    pub scale: Option<Array1<f64>>,
    /// Number of samples used for fitting
    pub n_samples_: usize,
    /// Number of features
    pub n_features: usize,
}

impl Default for PCA {
    fn default() -> Self {
        Self {
            n_components: None,
            svd_solver: SvdSolver::Auto,
            center: true,
            scale: false,
            random_state: None,
        }
    }
}

impl PCA {
    /// Create a new PCA instance
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of components to keep
    pub fn with_n_components(mut self, n_components: usize) -> Self {
        self.n_components = Some(n_components);
        self
    }

    /// Set the SVD solver
    pub fn with_svd_solver(mut self, solver: SvdSolver) -> Self {
        self.svd_solver = solver;
        self
    }

    /// Enable or disable centering
    pub fn with_center(mut self, center: bool) -> Self {
        self.center = center;
        self
    }

    /// Enable or disable scaling
    pub fn with_scale(mut self, scale: bool) -> Self {
        self.scale = scale;
        self
    }

    /// Set random state for reproducibility
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = Some(seed);
        self
    }

    /// Fit the PCA model to the data
    pub fn fit(&self, data: ArrayView2<f64>) -> Result<PCAResult> {
        checkarray_finite(&data, "data")?;
        let (n_samples, n_features) = data.dim();
        if n_samples < 2 {
            return Err(StatsError::InvalidArgument(
                "n_samples must be at least 2".to_string(),
            ));
        }
        if n_features < 1 {
            return Err(StatsError::InvalidArgument(
                "n_features must be at least 1".to_string(),
            ));
        }

        // Determine number of components
        let max_components = n_samples.min(n_features);
        let n_components = match self.n_components {
            Some(k) => {
                check_positive(k, "n_components")?;
                if k > max_components {
                    return Err(StatsError::InvalidArgument(format!(
                        "n_components ({}) cannot be larger than min(n_samples, n_features) = {}",
                        k, max_components
                    )));
                }
                k
            }
            None => max_components,
        };

        // Center the data
        let mean = if self.center {
            data.mean_axis(Axis(0)).expect("Operation failed")
        } else {
            Array1::zeros(n_features)
        };

        let mut centereddata = data.to_owned();
        if self.center {
            for mut row in centereddata.rows_mut() {
                row -= &mean;
            }
        }

        // Scale the data
        let scale = if self.scale {
            let std = centereddata.std_axis(Axis(0), 1.0);
            // Avoid division by zero
            let std = std.mapv(|s| if s > 1e-10 { s } else { 1.0 });

            for (mut col, &s) in centereddata.columns_mut().into_iter().zip(std.iter()) {
                col /= s;
            }
            Some(std)
        } else {
            None
        };

        // Choose solver
        let solver = match self.svd_solver {
            SvdSolver::Auto => {
                if n_samples >= 500 && n_features >= 500 && n_components < max_components / 2 {
                    SvdSolver::Randomized
                } else {
                    SvdSolver::Full
                }
            }
            solver => solver,
        };

        // Perform PCA
        let result = match solver {
            SvdSolver::Full => self.pca_svd(&centereddata, n_components, n_samples)?,
            SvdSolver::Randomized => self.pca_randomized(&centereddata, n_components, n_samples)?,
            _ => unreachable!(),
        };

        Ok(PCAResult {
            components: result.0,
            explained_variance: result.1,
            explained_variance_ratio: result.2,
            singular_values: result.3,
            mean,
            scale,
            n_samples_: n_samples,
            n_features,
        })
    }

    /// Perform PCA using SVD
    fn pca_svd(
        &self,
        data: &Array2<f64>,
        n_components: usize,
        n_samples: usize,
    ) -> Result<(Array2<f64>, Array1<f64>, Array1<f64>, Array1<f64>)> {
        // Perform SVD: X = U * S * V^T using scirs2_linalg
        let (_u, s, vt) = scirs2_linalg::svd(&data.view(), false, None)
            .map_err(|e| StatsError::ComputationError(format!("SVD failed: {}", e)))?;
        let v = vt.t().to_owned();

        // Extract _components
        let components = v
            .slice(scirs2_core::ndarray::s![.., ..n_components])
            .to_owned();

        // Compute explained variance
        let singular_values = s.slice(scirs2_core::ndarray::s![..n_components]).to_owned();
        let explained_variance = &singular_values * &singular_values / (n_samples - 1) as f64;
        let explained_variance_ratio = variance_ratio(&explained_variance, data, n_samples);

        Ok((
            components.t().to_owned(),
            explained_variance,
            explained_variance_ratio,
            singular_values,
        ))
    }

    /// Perform PCA using randomized SVD
    fn pca_randomized(
        &self,
        data: &Array2<f64>,
        n_components: usize,
        n_samples: usize,
    ) -> Result<(Array2<f64>, Array1<f64>, Array1<f64>, Array1<f64>)> {
        use scirs2_core::random::{rngs::StdRng, SeedableRng};
        use scirs2_core::random::{Distribution, Normal};

        let n_features = data.ncols();
        let n_random = (n_components + 10).min(n_features);

        // Initialize RNG
        let mut rng = match self.random_state {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => {
                // Use a simple fallback seed based on current time or a fixed seed
                use std::time::{SystemTime, UNIX_EPOCH};
                let seed = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                StdRng::seed_from_u64(seed)
            }
        };

        // Generate random matrix
        let normal = Normal::new(0.0, 1.0).map_err(|e| {
            StatsError::ComputationError(format!("Failed to create normal distribution: {}", e))
        })?;
        let omega = Array2::from_shape_fn((n_features, n_random), |_| normal.sample(&mut rng));

        // Power iterations for better approximation
        let n_iter = 4;
        let mut q = orthonormal_basis(&data.dot(&omega))?;
        for _ in 0..n_iter {
            let z = orthonormal_basis(&data.t().dot(&q))?;
            q = orthonormal_basis(&data.dot(&z))?;
        }

        // Project data onto subspace
        let b = q.t().dot(data);

        // SVD of small matrix B using scirs2_linalg
        let (_u_small, s, vt) = scirs2_linalg::svd(&b.view(), false, None).map_err(|e| {
            StatsError::ComputationError(format!("SVD of projected matrix failed: {}", e))
        })?;

        let v = vt.t().to_owned();

        // Extract _components
        let components = v
            .slice(scirs2_core::ndarray::s![.., ..n_components])
            .to_owned();

        // Compute explained variance
        let singular_values = s.slice(scirs2_core::ndarray::s![..n_components]).to_owned();
        let explained_variance = &singular_values * &singular_values / (n_samples - 1) as f64;
        let explained_variance_ratio = variance_ratio(&explained_variance, data, n_samples);

        Ok((
            components.t().to_owned(),
            explained_variance,
            explained_variance_ratio,
            singular_values,
        ))
    }

    /// Transform data using the fitted PCA model
    pub fn transform(&self, data: ArrayView2<f64>, result: &PCAResult) -> Result<Array2<f64>> {
        checkarray_finite(&data, "data")?;
        if data.ncols() != result.n_features {
            return Err(StatsError::DimensionMismatch(format!(
                "data has {} features, expected {}",
                data.ncols(),
                result.n_features
            )));
        }

        let mut transformed = data.to_owned();

        // Center
        if self.center {
            for mut row in transformed.rows_mut() {
                row -= &result.mean;
            }
        }

        // Scale
        if let Some(ref scale) = result.scale {
            for (mut col, &s) in transformed.columns_mut().into_iter().zip(scale.iter()) {
                col /= s;
            }
        }

        // Project onto components
        Ok(transformed.dot(&result.components.t()))
    }

    /// Inverse transform from component space back to original space
    pub fn inverse_transform(
        &self,
        data: ArrayView2<f64>,
        result: &PCAResult,
    ) -> Result<Array2<f64>> {
        checkarray_finite(&data, "data")?;
        let n_components = result.components.nrows();
        if data.ncols() != n_components {
            return Err(StatsError::DimensionMismatch(format!(
                "data has {} components, expected {}",
                data.ncols(),
                n_components
            )));
        }

        // Project back to original space
        let mut reconstructed = data.dot(&result.components);

        // Inverse scale
        if let Some(ref scale) = result.scale {
            for (mut col, &s) in reconstructed.columns_mut().into_iter().zip(scale.iter()) {
                col *= s;
            }
        }

        // Add mean back
        if self.center {
            for mut row in reconstructed.rows_mut() {
                row += &result.mean;
            }
        }

        Ok(reconstructed)
    }

    /// Fit and transform in one step
    pub fn fit_transform(&self, data: ArrayView2<f64>) -> Result<(Array2<f64>, PCAResult)> {
        let result = self.fit(data)?;
        let transformed = self.transform(data, &result)?;
        Ok((transformed, result))
    }
}

/// The explained variances as fractions of the variance of all columns of the centered data
fn variance_ratio(
    explained_variance: &Array1<f64>,
    data: &Array2<f64>,
    n_samples: usize,
) -> Array1<f64> {
    let total_variance = data.iter().map(|v| v * v).sum::<f64>() / (n_samples - 1) as f64;
    if total_variance > 0.0 {
        explained_variance / total_variance
    } else {
        Array1::zeros(explained_variance.len())
    }
}

/// An orthonormal basis of the space that the columns of a matrix span: its left singular
/// vectors, one for each column or row, whichever are fewer
fn orthonormal_basis(a: &Array2<f64>) -> Result<Array2<f64>> {
    let (u, _, _) = scirs2_linalg::svd(&a.view(), false, None)
        .map_err(|e| StatsError::ComputationError(format!("Orthonormalization failed: {}", e)))?;
    Ok(u)
}

/// Compute the optimal number of components using Minka's MLE
#[allow(dead_code)]
pub fn mle_components(data: ArrayView2<f64>, maxcomponents: Option<usize>) -> Result<usize> {
    checkarray_finite(&data, "data")?;
    let (n_samples, n_features) = data.dim();

    let pca = PCA::new().with_n_components(maxcomponents.unwrap_or(n_features.min(n_samples)));
    let result = pca.fit(data)?;

    let eigenvalues = &result.explained_variance;
    let n = n_samples as f64;
    let p = n_features as f64;

    // Minka's MLE for PCA
    let mut best_k = 0;
    let mut best_ll = f64::NEG_INFINITY;

    for k in 0..eigenvalues.len() {
        let k_f64 = k as f64;

        // Average of remaining eigenvalues
        let sigma2 = if k < eigenvalues.len() - 1 {
            eigenvalues.slice(scirs2_core::ndarray::s![k + 1..]).sum() / (p - k_f64 - 1.0)
        } else {
            1e-10
        };

        // Log-likelihood
        let ll = -n / 2.0
            * (eigenvalues
                .slice(scirs2_core::ndarray::s![..=k])
                .mapv(f64::ln)
                .sum()
                + (p - k_f64 - 1.0) * sigma2.ln()
                + p * (2.0 * std::f64::consts::PI).ln());

        // AIC penalty
        let aic_penalty = k_f64 * (2.0 * p - k_f64 - 1.0);
        let aic = ll - aic_penalty;

        if aic > best_ll {
            best_ll = aic;
            best_k = k + 1;
        }
    }

    Ok(best_k)
}

/// Incremental PCA for large datasets that don't fit in memory
#[derive(Debug, Clone)]
pub struct IncrementalPCA {
    /// Base PCA configuration
    pub pca: PCA,
    /// Batch size for incremental updates
    pub batchsize: usize,
    /// Running mean
    mean: Option<Array1<f64>>,
    /// Running components
    components: Option<Array2<f64>>,
    /// Singular values
    singular_values: Option<Array1<f64>>,
    /// Number of samples seen
    n_samples_seen: usize,
}

impl IncrementalPCA {
    /// Create a new incremental PCA instance
    pub fn new(n_components: usize, batchsize: usize) -> Result<Self> {
        check_positive(n_components, "n_components")?;
        check_positive(batchsize, "batchsize")?;

        Ok(Self {
            pca: PCA::new().with_n_components(n_components),
            batchsize,
            mean: None,
            components: None,
            singular_values: None,
            n_samples_seen: 0,
        })
    }

    /// Update the model with a batch of samples
    ///
    /// The samples seen so far are represented by their mean and the components that were kept
    /// (Ross, Lim, Lin, Yang, "Incremental Learning for Robust Visual Tracking", 2008). The model
    /// is that of a PCA of all samples as long as the components left out had no variance, and an
    /// approximation of it otherwise.
    ///
    /// The first batch needs at least as many samples as there are components.
    pub fn partial_fit(&mut self, batch: ArrayView2<f64>) -> Result<()> {
        checkarray_finite(&batch, "batch")?;
        let (n_batch, n_features) = batch.dim();
        let batch_mean = batch.mean_axis(Axis(0)).ok_or_else(|| {
            StatsError::InvalidArgument("the batch needs at least one sample".to_string())
        })?;
        let mut centered_batch = batch.to_owned();
        for mut row in centered_batch.rows_mut() {
            row -= &batch_mean;
        }

        // The rows whose singular values and right singular vectors are those of all samples
        let (rows, mean) = match (&self.mean, &self.components, &self.singular_values) {
            (Some(mean), Some(components), Some(singular_values)) => {
                if n_features != mean.len() {
                    return Err(StatsError::DimensionMismatch(format!(
                        "the batch has {} features, expected {}",
                        n_features,
                        mean.len()
                    )));
                }
                let (n_old, n_new) = (self.n_samples_seen as f64, n_batch as f64);
                let n_total = n_old + n_new;
                let k = components.nrows();
                let mut rows = Array2::zeros((k + n_batch + 1, n_features));
                for (i, &value) in singular_values.iter().enumerate() {
                    rows.row_mut(i).assign(&(&components.row(i) * value));
                }
                rows.slice_mut(scirs2_core::ndarray::s![k..k + n_batch, ..])
                    .assign(&centered_batch);
                let shift = (mean - &batch_mean) * (n_old * n_new / n_total).sqrt();
                rows.row_mut(k + n_batch).assign(&shift);
                (rows, (mean * n_old + &batch_mean * n_new) / n_total)
            }
            _ => (centered_batch, batch_mean),
        };

        let largest = n_batch.min(n_features);
        let n_components = match &self.components {
            Some(components) => components.nrows(),
            None => self.pca.n_components.unwrap_or(largest),
        };
        if self.components.is_none() && n_components > largest {
            return Err(StatsError::InvalidArgument(format!(
                "n_components ({}) cannot be larger than the number of features or of samples in the first batch ({})",
                n_components, largest
            )));
        }

        let (_u, s, vt) = scirs2_linalg::svd(&rows.view(), false, None)
            .map_err(|e| StatsError::ComputationError(format!("SVD failed: {}", e)))?;
        self.components = Some(
            vt.slice(scirs2_core::ndarray::s![..n_components, ..])
                .to_owned(),
        );
        self.singular_values = Some(s.slice(scirs2_core::ndarray::s![..n_components]).to_owned());
        self.mean = Some(mean);
        self.n_samples_seen += n_batch;
        Ok(())
    }

    /// Transform new data
    pub fn transform(&self, data: ArrayView2<f64>) -> Result<Array2<f64>> {
        let (Some(mean), Some(components)) = (&self.mean, &self.components) else {
            return Err(StatsError::ComputationError(
                "IncrementalPCA must be fitted before transform".to_string(),
            ));
        };
        checkarray_finite(&data, "data")?;
        if data.ncols() != mean.len() {
            return Err(StatsError::DimensionMismatch(format!(
                "data has {} features, expected {}",
                data.ncols(),
                mean.len()
            )));
        }

        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= mean;
        }
        Ok(centered.dot(&components.t()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 14 samples with three features
    fn waves() -> Array2<f64> {
        Array2::from_shape_fn((14, 3), |(i, k)| {
            let i = i as f64;
            match k {
                0 => i.sin(),
                1 => (1.7 * i).cos(),
                _ => (2.3 * i + 1.0).sin(),
            }
        })
    }

    /// Column `j` of an orthogonal matrix of cosines; its sum is 0
    fn wave(j: usize, n: usize) -> Array1<f64> {
        let step = std::f64::consts::PI * j as f64 / n as f64;
        Array1::from_shape_fn(n, |i| {
            (2.0 / n as f64).sqrt() * (step * (i as f64 + 0.5)).cos()
        })
    }

    const SINGULAR_VALUES: [f64; 4] = [9.0, 5.0, 2.0, 1.0];

    /// The matrix with these singular values and with `wave(1, _)` to `wave(4, _)` as vectors
    fn known(n: usize, p: usize) -> Array2<f64> {
        let mut x = Array2::zeros((n, p));
        for (j, s) in SINGULAR_VALUES.iter().enumerate() {
            let (u, v) = (wave(j + 1, n), wave(j + 1, p));
            x += &Array2::from_shape_fn((n, p), |(i, k)| s * u[i] * v[k]);
        }
        x
    }

    #[test]
    fn every_solver_finds_known_components() {
        for (n, p, solver) in [
            (40, 6, SvdSolver::Randomized),
            (6, 40, SvdSolver::Randomized),
            (600, 500, SvdSolver::Auto),
            (40, 6, SvdSolver::Full),
            (6, 40, SvdSolver::Full),
        ] {
            let result = PCA::new()
                .with_n_components(3)
                .with_svd_solver(solver)
                .with_random_state(5)
                .fit(known(n, p).view())
                .expect("a model");
            assert_eq!(result.components.dim(), (3, p));
            for (k, s) in SINGULAR_VALUES[..3].iter().enumerate() {
                let name = format!("{solver:?} {n} {p} {k}");
                assert!((result.singular_values[k] - s).abs() < 1e-10, "{name}");
                let variance = s * s / (n - 1) as f64;
                assert!(
                    (result.explained_variance[k] - variance).abs() < 1e-10,
                    "{name}"
                );
                // 81 + 25 + 4 + 1
                let ratio = s * s / 111.0;
                assert!(
                    (result.explained_variance_ratio[k] - ratio).abs() < 1e-10,
                    "{name}"
                );
                let along = result.components.row(k).dot(&wave(k + 1, p));
                assert!((along.abs() - 1.0).abs() < 1e-10, "{name}: {along}");
            }
        }
    }

    #[test]
    fn incremental_model_of_all_samples() {
        let x = known(60, 8);
        let mut model = IncrementalPCA::new(4, 20).expect("a model");
        for (from, to) in [(0, 20), (20, 21), (21, 27), (27, 60)] {
            let batch = x.slice(scirs2_core::ndarray::s![from..to, ..]);
            model.partial_fit(batch).expect("an update");
        }
        let scores = model.transform(x.view()).expect("scores");
        assert_eq!(scores.dim(), (60, 4));
        for (k, s) in SINGULAR_VALUES.iter().enumerate() {
            // The scores are the left singular vector times the singular value
            let along = scores.column(k).dot(&wave(k + 1, 60));
            assert!((along.abs() - s).abs() < 1e-10, "{k}: {along}");
            let size = scores.column(k).dot(&scores.column(k)).sqrt();
            assert!((size - s).abs() < 1e-10, "{k}: {size}");
        }
    }

    #[test]
    fn incremental_model_agrees_with_scikit_learn() {
        // scikit-learn: IncrementalPCA(n_components=2), partial_fit(x[0:5]), x[5:10], x[10:14]
        let x = waves();
        let mut model = IncrementalPCA::new(2, 5).expect("a model");
        for (from, to) in [(0, 5), (5, 10), (10, 14)] {
            let batch = x.slice(scirs2_core::ndarray::s![from..to, ..]);
            model.partial_fit(batch).expect("an update");
        }
        let values = model.singular_values.as_ref().expect("singular values");
        assert!((values[0] - 3.0799343744688343).abs() < 1e-12, "{values}");
        assert!((values[1] - 2.2633138854016814).abs() < 1e-12, "{values}");
        let sample = x.slice(scirs2_core::ndarray::s![3..4, ..]);
        let scores = model.transform(sample).expect("scores");
        // Up to the sign of a component
        assert!((scores[[0, 0]].abs() - 0.7109747888141774).abs() < 1e-12);
        assert!((scores[[0, 1]].abs() - 0.4207599686549605).abs() < 1e-12);
    }

    #[test]
    fn incremental_model_refuses_unusable_batches() {
        let x = waves();
        let mut model = IncrementalPCA::new(3, 5).expect("a model");
        assert!(model.transform(x.view()).is_err());
        let few = x.slice(scirs2_core::ndarray::s![..2, ..]);
        assert!(model.partial_fit(few).is_err());
        assert!(model.partial_fit(Array2::zeros((0, 3)).view()).is_err());
        model.partial_fit(x.view()).expect("an update");
        let before = model.transform(x.view()).expect("scores");
        assert!(model.partial_fit(Array2::zeros((5, 2)).view()).is_err());
        assert!(model.transform(Array2::zeros((5, 2)).view()).is_err());
        assert!(model
            .partial_fit(Array2::from_elem((5, 3), f64::NAN).view())
            .is_err());
        assert_eq!(before, model.transform(x.view()).expect("scores"));
    }

    #[test]
    fn ratio_counts_the_variance_that_is_left_out() {
        // scikit-learn: PCA(n_components=2).fit(x)
        let variance = [0.7299033413957511, 0.44992875072352567];
        let ratio = [0.4622615296830839, 0.28494834968167015];
        for solver in [SvdSolver::Full, SvdSolver::Randomized, SvdSolver::Auto] {
            let result = PCA::new()
                .with_n_components(2)
                .with_svd_solver(solver)
                .with_random_state(1)
                .fit(waves().view())
                .expect("a model");
            for k in 0..2 {
                let (a, b) = (result.explained_variance[k], variance[k]);
                assert!((a - b).abs() < 1e-6, "{solver:?} {k}: {a} {b}");
                let (a, b) = (result.explained_variance_ratio[k], ratio[k]);
                assert!((a - b).abs() < 1e-6, "{solver:?} {k}: {a} {b}");
            }
        }
        // All components together explain everything
        let all = PCA::new().fit(waves().view()).expect("a model");
        assert!((all.explained_variance_ratio.sum() - 1.0).abs() < 1e-12);
        // Nothing varies
        let constant = Array2::from_elem((5, 3), 2.0);
        let none = PCA::new().fit(constant.view()).expect("a model");
        assert!(none.explained_variance_ratio.iter().all(|r| *r == 0.0));
    }
}
