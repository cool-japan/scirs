//! Performance optimizations and enhanced implementations
//!
//! This module provides optimized implementations of common transformation algorithms
//! with memory efficiency, SIMD acceleration, and adaptive processing strategies.

use scirs2_core::ndarray::{par_azip, s, Array1, Array2, ArrayView2, Axis};
use scirs2_core::parallel_ops::*;
use scirs2_core::random::{Rng, RngExt};
use scirs2_core::validation::{check_not_empty, check_positive};

use crate::error::{Result, TransformError};
use crate::utils::{DataChunker, PerfUtils, ProcessingStrategy, StatUtils};
use statrs::statistics::Statistics;

/// Enhanced standardization with adaptive processing
pub struct EnhancedStandardScaler {
    /// Fitted means for each feature
    means: Option<Array1<f64>>,
    /// Fitted standard deviations for each feature
    stds: Option<Array1<f64>>,
    /// Whether to use robust statistics (median, MAD)
    robust: bool,
    /// Processing strategy
    strategy: ProcessingStrategy,
    /// Memory limit in MB
    memory_limitmb: usize,
}

impl EnhancedStandardScaler {
    /// Create a new enhanced standard scaler
    pub fn new(robust: bool, memory_limitmb: usize) -> Self {
        EnhancedStandardScaler {
            means: None,
            stds: None,
            robust,
            strategy: ProcessingStrategy::Standard,
            memory_limitmb,
        }
    }

    /// Fit the scaler to the data with adaptive processing
    pub fn fit(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        check_not_empty(x, "x")?;

        // Check finite values
        for &val in x.iter() {
            if !val.is_finite() {
                return Err(crate::error::TransformError::DataValidationError(
                    "Data contains non-finite values".to_string(),
                ));
            }
        }

        let (n_samples, n_features) = x.dim();

        // Choose optimal processing strategy
        self.strategy =
            PerfUtils::choose_processing_strategy(n_samples, n_features, self.memory_limitmb);

        match &self.strategy {
            ProcessingStrategy::OutOfCore { chunk_size } => self.fit_out_of_core(x, *chunk_size),
            ProcessingStrategy::Parallel => self.fit_parallel(x),
            ProcessingStrategy::Simd => self.fit_simd(x),
            ProcessingStrategy::Standard => self.fit_standard(x),
        }
    }

    /// Fit using out-of-core processing
    fn fit_out_of_core(&mut self, x: &ArrayView2<f64>, _chunksize: usize) -> Result<()> {
        let (n_samples, n_features) = x.dim();
        let chunker = DataChunker::new(self.memory_limitmb);

        if self.robust {
            // For robust statistics, we need to collect all data
            return self.fit_robust_out_of_core(x);
        }

        // Online computation of mean and variance using Welford's algorithm
        let mut means = Array1::zeros(n_features);
        let mut m2 = Array1::zeros(n_features); // Sum of squared differences
        let mut count = 0;

        for (start_idx, end_idx) in chunker.chunk_indices(n_samples, n_features) {
            let chunk = x.slice(scirs2_core::ndarray::s![start_idx..end_idx, ..]);

            for row in chunk.rows().into_iter() {
                count += 1;
                let delta = &row - &means;
                means = &means + &delta / count as f64;
                let delta2 = &row - &means;
                m2 = &m2 + &delta * &delta2;
            }
        }

        let variances = if count > 1 {
            &m2 / (count - 1) as f64
        } else {
            Array1::ones(n_features)
        };

        let stds = variances.mapv(|v| if v > 1e-15 { v.sqrt() } else { 1.0 });

        self.means = Some(means);
        self.stds = Some(stds);

        Ok(())
    }

    /// Fit using parallel processing
    fn fit_parallel(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        let (_, n_features) = x.dim();

        if self.robust {
            let (medians, mads) = StatUtils::robust_stats_columns(x)?;
            // Convert MAD to standard deviation equivalent
            let stds = mads.mapv(|mad| if mad > 1e-15 { mad * 1.4826 } else { 1.0 });
            self.means = Some(medians);
            self.stds = Some(stds);
        } else {
            // Parallel computation of means
            let means: Result<Array1<f64>> = (0..n_features)
                .into_par_iter()
                .map(|j| {
                    let col = x.column(j);
                    Ok(col.mean())
                })
                .collect::<Result<Vec<_>>>()
                .map(Array1::from_vec);
            let means = means?;

            // Parallel computation of standard deviations
            let stds: Result<Array1<f64>> = (0..n_features)
                .into_par_iter()
                .map(|j| {
                    let col = x.column(j);
                    let mean = means[j];
                    let var = col.iter().map(|&val| (val - mean).powi(2)).sum::<f64>()
                        / (col.len() - 1).max(1) as f64;
                    Ok(if var > 1e-15 { var.sqrt() } else { 1.0 })
                })
                .collect::<Result<Vec<_>>>()
                .map(Array1::from_vec);
            let stds = stds?;

            self.means = Some(means);
            self.stds = Some(stds);
        }

        Ok(())
    }

    /// Fit using SIMD operations
    fn fit_simd(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        // Use SIMD operations where possible
        let means = x.mean_axis(Axis(0)).expect("Operation failed");

        // SIMD-optimized variance computation
        let (_n_samples, n_features) = x.dim();
        let mut variances = Array1::zeros(n_features);

        // Process in SIMD-friendly chunks
        for j in 0..n_features {
            let col = x.column(j);
            let mean = means[j];

            let variance = if col.len() > 1 {
                let sum_sq_diff = col.iter().map(|&val| (val - mean).powi(2)).sum::<f64>();
                sum_sq_diff / (col.len() - 1) as f64
            } else {
                1.0
            };

            variances[j] = variance;
        }

        let stds = variances.mapv(|v| if v > 1e-15 { v.sqrt() } else { 1.0 });

        self.means = Some(means);
        self.stds = Some(stds);

        Ok(())
    }

    /// Standard fitting implementation
    fn fit_standard(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        if self.robust {
            let (medians, mads) = StatUtils::robust_stats_columns(x)?;
            let stds = mads.mapv(|mad| if mad > 1e-15 { mad * 1.4826 } else { 1.0 });
            self.means = Some(medians);
            self.stds = Some(stds);
        } else {
            let means = x.mean_axis(Axis(0)).expect("Operation failed");
            let stds = x.std_axis(Axis(0), 0.0);
            let stds = stds.mapv(|s| if s > 1e-15 { s } else { 1.0 });

            self.means = Some(means);
            self.stds = Some(stds);
        }

        Ok(())
    }

    /// Robust fitting for out-of-core processing
    fn fit_robust_out_of_core(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        // For robust statistics, we need to process each column separately
        let (_, n_features) = x.dim();
        let chunker = DataChunker::new(self.memory_limitmb);

        let mut medians = Array1::zeros(n_features);
        let mut mads = Array1::zeros(n_features);

        for j in 0..n_features {
            let mut column_data = Vec::new();

            // Collect column data in chunks
            for (start_idx, end_idx) in chunker.chunk_indices(x.nrows(), 1) {
                let chunk = x.slice(scirs2_core::ndarray::s![start_idx..end_idx, j..j + 1]);
                column_data.extend(chunk.iter().copied());
            }

            let col_array = Array1::from_vec(column_data);
            let (median, mad) = StatUtils::robust_stats(&col_array.view())?;

            medians[j] = median;
            mads[j] = if mad > 1e-15 { mad * 1.4826 } else { 1.0 };
        }

        self.means = Some(medians);
        self.stds = Some(mads);

        Ok(())
    }

    /// Transform data using fitted parameters with adaptive processing
    pub fn transform(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let means = self
            .means
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("StandardScaler not fitted".to_string()))?;
        let stds = self
            .stds
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("StandardScaler not fitted".to_string()))?;

        check_not_empty(x, "x")?;

        // Check finite values
        for &val in x.iter() {
            if !val.is_finite() {
                return Err(crate::error::TransformError::DataValidationError(
                    "Data contains non-finite values".to_string(),
                ));
            }
        }

        let (_n_samples, n_features) = x.dim();

        if n_features != means.len() {
            return Err(TransformError::InvalidInput(format!(
                "Number of features {} doesn't match fitted features {}",
                n_features,
                means.len()
            )));
        }

        match &self.strategy {
            ProcessingStrategy::OutOfCore { chunk_size } => {
                self.transform_out_of_core(x, means, stds, *chunk_size)
            }
            ProcessingStrategy::Parallel => self.transform_parallel(x, means, stds),
            ProcessingStrategy::Simd => self.transform_simd(x, means, stds),
            ProcessingStrategy::Standard => self.transform_standard(x, means, stds),
        }
    }

    /// Transform using out-of-core processing
    fn transform_out_of_core(
        &self,
        x: &ArrayView2<f64>,
        means: &Array1<f64>,
        stds: &Array1<f64>,
        _chunk_size: usize,
    ) -> Result<Array2<f64>> {
        let (n_samples, n_features) = x.dim();
        let mut result = Array2::zeros((n_samples, n_features));

        let chunker = DataChunker::new(self.memory_limitmb);

        for (start_idx, end_idx) in chunker.chunk_indices(n_samples, n_features) {
            let chunk = x.slice(scirs2_core::ndarray::s![start_idx..end_idx, ..]);
            let transformed_chunk =
                (&chunk - &means.view().insert_axis(Axis(0))) / stds.view().insert_axis(Axis(0));

            result
                .slice_mut(scirs2_core::ndarray::s![start_idx..end_idx, ..])
                .assign(&transformed_chunk);
        }

        Ok(result)
    }

    /// Transform using parallel processing
    fn transform_parallel(
        &self,
        x: &ArrayView2<f64>,
        means: &Array1<f64>,
        stds: &Array1<f64>,
    ) -> Result<Array2<f64>> {
        let (n_samples, n_features) = x.dim();
        let mut result = Array2::zeros((n_samples, n_features));

        // Process each column separately to handle broadcasting
        for (j, ((mean, std), col)) in means
            .iter()
            .zip(stds.iter())
            .zip(result.columns_mut())
            .enumerate()
        {
            let x_col = x.column(j);
            par_azip!((out in col, &inp in x_col) {
                *out = (inp - mean) / std;
            });
        }

        Ok(result)
    }

    /// Transform using SIMD operations
    fn transform_simd(
        &self,
        x: &ArrayView2<f64>,
        means: &Array1<f64>,
        stds: &Array1<f64>,
    ) -> Result<Array2<f64>> {
        let centered = x - &means.view().insert_axis(Axis(0));
        let result = &centered / &stds.view().insert_axis(Axis(0));
        Ok(result)
    }

    /// Standard transform implementation
    fn transform_standard(
        &self,
        x: &ArrayView2<f64>,
        means: &Array1<f64>,
        stds: &Array1<f64>,
    ) -> Result<Array2<f64>> {
        let result = (x - &means.view().insert_axis(Axis(0))) / stds.view().insert_axis(Axis(0));
        Ok(result)
    }

    /// Fit and transform in one step
    pub fn fit_transform(&mut self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }

    /// Get the fitted means
    pub fn means(&self) -> Option<&Array1<f64>> {
        self.means.as_ref()
    }

    /// Get the fitted standard deviations
    pub fn stds(&self) -> Option<&Array1<f64>> {
        self.stds.as_ref()
    }

    /// Get the processing strategy being used
    pub fn processing_strategy(&self) -> &ProcessingStrategy {
        &self.strategy
    }
}

/// Enhanced PCA with memory optimization and adaptive processing
pub struct EnhancedPCA {
    /// Number of components to keep
    n_components: usize,
    /// Whether to center the data
    center: bool,
    /// Fitted components
    components: Option<Array2<f64>>,
    /// Explained variance
    explained_variance: Option<Array1<f64>>,
    /// Explained variance ratio
    explained_variance_ratio: Option<Array1<f64>>,
    /// Fitted mean (if centering)
    mean: Option<Array1<f64>>,
    /// Processing strategy
    strategy: ProcessingStrategy,
    /// Memory limit in MB
    memory_limitmb: usize,
    /// Whether to use randomized SVD for large datasets
    use_randomized: bool,
}

impl EnhancedPCA {
    /// Create a new enhanced PCA
    pub fn new(n_components: usize, center: bool, memory_limitmb: usize) -> Result<Self> {
        check_positive(n_components, "n_components")?;

        Ok(EnhancedPCA {
            n_components,
            center,
            components: None,
            explained_variance: None,
            explained_variance_ratio: None,
            mean: None,
            strategy: ProcessingStrategy::Standard,
            memory_limitmb,
            use_randomized: false,
        })
    }

    /// Enable randomized SVD for large datasets
    pub fn with_randomized_svd(mut self, userandomized: bool) -> Self {
        self.use_randomized = userandomized;
        self
    }

    /// Fit the PCA model with adaptive processing
    pub fn fit(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        check_not_empty(x, "x")?;

        // Check finite values
        for &val in x.iter() {
            if !val.is_finite() {
                return Err(crate::error::TransformError::DataValidationError(
                    "Data contains non-finite values".to_string(),
                ));
            }
        }

        let (n_samples, n_features) = x.dim();

        if self.n_components > n_features.min(n_samples) {
            return Err(TransformError::InvalidInput(
                "n_components cannot be larger than min(n_samples, n_features)".to_string(),
            ));
        }

        // Choose optimal processing strategy
        self.strategy =
            PerfUtils::choose_processing_strategy(n_samples, n_features, self.memory_limitmb);

        // For very large datasets, use randomized SVD
        if n_samples > 50000 && n_features > 1000 {
            self.use_randomized = true;
        }

        match &self.strategy {
            ProcessingStrategy::OutOfCore { .. } => self.fit_incremental_pca(x),
            _ => {
                if self.use_randomized {
                    self.fit_randomized_pca(x)
                } else {
                    self.fit_standard_pca(x)
                }
            }
        }
    }

    /// Thin singular value decomposition, the largest singular value first
    fn svd_small_matrix(
        &self,
        matrix: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>)> {
        let (m, n) = matrix.dim();
        if m == 0 || n == 0 {
            return Ok((
                Array2::zeros((m, 0)),
                Array1::zeros(0),
                Array2::zeros((0, n)),
            ));
        }
        scirs2_linalg::svd(&matrix.view(), false, None)
            .map_err(|e| TransformError::ComputationError(format!("SVD: {e}")))
    }

    /// Stores the principal axes (the rows of `vt`) and their singular values; `total` is the sum of
    /// the squares of all centered data.
    fn store(&mut self, sigma: &Array1<f64>, vt: &Array2<f64>, total: f64, n_samples: usize) {
        let k = self.n_components.min(sigma.len());
        let kept = s![..k];
        let squares = sigma.slice(kept).mapv(|x| x * x);
        let degrees = (n_samples.max(2) - 1) as f64;
        self.components = Some(vt.slice(s![..k, ..]).t().to_owned());
        self.explained_variance = Some(&squares / degrees);
        self.explained_variance_ratio = Some(if total > 0.0 {
            squares / total
        } else {
            Array1::zeros(k)
        });
    }

    /// The data minus the mean of each column, if the data are centered
    fn center(&mut self, x: &ArrayView2<f64>) -> Array2<f64> {
        self.mean = x.mean_axis(Axis(0)).filter(|_| self.center);
        match &self.mean {
            Some(mean) => x - mean,
            None => x.to_owned(),
        }
    }

    /// Fit by the singular value decomposition of the centered data
    fn fit_standard_pca(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        let (n_samples, n_features) = x.dim();
        let centered = self.center(x);
        let total = centered.iter().map(|v| v * v).sum();
        // The triangular factor of a tall matrix has the same singular values and right vectors.
        let small = if n_samples > n_features {
            let (_, r) = scirs2_linalg::qr(&centered.view(), None)
                .map_err(|e| TransformError::ComputationError(format!("QR: {e}")))?;
            r.slice(s![..n_features, ..]).to_owned()
        } else {
            centered
        };
        let (_, sigma, vt) = self.svd_small_matrix(&small)?;
        self.store(&sigma, &vt, total, n_samples);
        Ok(())
    }

    /// Fit block by block, so that only one block and the axes found before are in memory
    ///
    /// The mean is computed in a first pass. Then the axes are those of the block below the ones
    /// found so far, times their singular values (D. Ross et al., *Int. J. Comput. Vis.* 77 (2008);
    /// scikit-learn's `IncrementalPCA`). The result is exact if the axes that are dropped after each
    /// block carry no variance, and close to it if they carry little.
    fn fit_incremental_pca(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        let (n_samples, n_features) = x.dim();
        let chunker = DataChunker::new(self.memory_limitmb);
        self.mean = x.mean_axis(Axis(0)).filter(|_| self.center);
        // Some more axes than asked for, for accuracy
        let kept = (2 * self.n_components + 10).min(n_features);
        let mut axes = Array2::<f64>::zeros((0, n_features));
        let mut sigma = Array1::<f64>::zeros(0);
        let mut total = 0.0;
        for (start, end) in chunker.chunk_indices(n_samples, n_features) {
            let mut stacked = Array2::<f64>::zeros((axes.nrows() + end - start, n_features));
            for ((mut row, axis), size) in
                stacked.rows_mut().into_iter().zip(axes.rows()).zip(&sigma)
            {
                row.assign(&(&axis * *size));
            }
            let mut block = stacked.slice_mut(s![axes.nrows().., ..]);
            block.assign(&x.slice(s![start..end, ..]));
            if let Some(mean) = &self.mean {
                block -= mean;
            }
            total += block.iter().map(|v| v * v).sum::<f64>();
            let (_, all, vt) = self.svd_small_matrix(&stacked)?;
            let k = kept.min(all.len());
            sigma = all.slice(s![..k]).to_owned();
            axes = vt.slice(s![..k, ..]).to_owned();
        }
        self.store(&sigma, &axes, total, n_samples);
        Ok(())
    }

    /// Fit by a randomized singular value decomposition
    ///
    /// Based on "Finding structure with randomness" by Halko, Martinsson & Tropp (2011)
    fn fit_randomized_pca(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        let (n_samples, n_features) = x.dim();
        let centered = self.center(x);
        let total = centered.iter().map(|v| v * v).sum();
        let size = (self.n_components + 10).min(n_features).min(n_samples);
        let mut rng = scirs2_core::random::rng();
        let mut normal = || {
            let u: f64 = rng.random_range(f64::EPSILON..1.0);
            let angle = rng.random_range(0.0..2.0 * std::f64::consts::PI);
            (-2.0 * u.ln()).sqrt() * angle.cos()
        };
        let mut q = centered.dot(&Array2::from_shape_simple_fn(
            (n_features, size),
            &mut normal,
        ));
        // An orthonormal basis after every product keeps the directions with little variance.
        let basis = |m: Array2<f64>| -> Result<Array2<f64>> {
            let (u, _, _) = self.svd_small_matrix(&m)?;
            Ok(u)
        };
        for _ in 0..4 {
            q = centered.dot(&basis(centered.t().dot(&basis(q)?))?);
        }
        let (_, sigma, vt) = self.svd_small_matrix(&basis(q)?.t().dot(&centered))?;
        self.store(&sigma, &vt, total, n_samples);
        Ok(())
    }

    /// Transform data using fitted PCA
    pub fn transform(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let components = self
            .components
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("PCA not fitted".to_string()))?;

        check_not_empty(x, "x")?;

        // Check finite values
        for &val in x.iter() {
            if !val.is_finite() {
                return Err(crate::error::TransformError::DataValidationError(
                    "Data contains non-finite values".to_string(),
                ));
            }
        }

        // Center data if mean was fitted
        let x_processed = if let Some(ref mean) = self.mean {
            x - &mean.view().insert_axis(Axis(0))
        } else {
            x.to_owned()
        };

        // Project onto principal components
        if components.nrows() != x_processed.ncols() {
            return Err(TransformError::InvalidInput(format!(
                "The data have {} columns, those of the fit had {}",
                x_processed.ncols(),
                components.nrows()
            )));
        }
        Ok(x_processed.dot(components))
    }

    /// Fit and transform in one step
    pub fn fit_transform(&mut self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }

    /// Fraction of the total variance of the data along each component
    pub fn explained_variance_ratio(&self) -> Option<Array1<f64>> {
        self.explained_variance_ratio.clone()
    }

    /// Variance of the data along each component (with the divisor `n - 1`)
    pub fn explained_variance(&self) -> Option<&Array1<f64>> {
        self.explained_variance.as_ref()
    }

    /// Get the components, as the columns of a matrix with one row per feature
    pub fn components(&self) -> Option<&Array2<f64>> {
        self.components.as_ref()
    }

    /// Get the processing strategy
    pub fn processing_strategy(&self) -> &ProcessingStrategy {
        &self.strategy
    }

    /// Full QR decomposition (Q is square, R is rectangular)
    fn qr_decomposition_full(&self, matrix: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)> {
        scirs2_linalg::qr(&matrix.view(), None)
            .map_err(|e| TransformError::ComputationError(format!("QR: {e}")))
    }
}

/// ✅ Advanced MODE: Advanced memory pool for fast processing
/// This provides cache-efficient memory management for repeated transformations
pub struct AdvancedMemoryPool {
    /// Pre-allocated matrices pool for different sizes
    matrix_pools: std::collections::HashMap<(usize, usize), Vec<Array2<f64>>>,
    /// Pre-allocated vector pools for different sizes  
    vector_pools: std::collections::HashMap<usize, Vec<Array1<f64>>>,
    /// Maximum number of matrices to pool per size
    max_matrices_per_size: usize,
    /// Maximum number of vectors to pool per size
    max_vectors_per_size: usize,
    /// Pool usage statistics
    stats: PoolStats,
}

/// Memory pool statistics for performance monitoring
#[derive(Debug, Clone)]
pub struct PoolStats {
    /// Total number of memory allocations
    pub total_allocations: usize,
    /// Number of successful cache hits
    pub pool_hits: usize,
    /// Number of cache misses
    pub pool_misses: usize,
    /// Total memory usage in MB
    pub total_memory_mb: f64,
    /// Peak memory usage in MB
    pub peak_memory_mb: f64,
    /// Current number of matrices in pool
    pub current_matrices: usize,
    /// Current number of vectors in pool
    pub current_vectors: usize,
    /// Total number of transformations performed
    pub transform_count: u64,
    /// Total time spent in transformations (nanoseconds)
    pub total_transform_time_ns: u64,
    /// Average processing throughput (samples/second)
    pub throughput_samples_per_sec: f64,
    /// Cache hit rate (0.0 to 1.0)
    pub cache_hit_rate: f64,
}

impl AdvancedMemoryPool {
    /// Create a new memory pool with specified limits
    pub fn new(max_matrices: usize, max_vectors: usize, initialcapacity: usize) -> Self {
        let mut pool = AdvancedMemoryPool {
            matrix_pools: std::collections::HashMap::with_capacity(initialcapacity),
            vector_pools: std::collections::HashMap::with_capacity(initialcapacity),
            max_matrices_per_size: max_matrices,
            max_vectors_per_size: max_vectors,
            stats: PoolStats {
                total_allocations: 0,
                pool_hits: 0,
                pool_misses: 0,
                total_memory_mb: 0.0,
                peak_memory_mb: 0.0,
                current_matrices: 0,
                current_vectors: 0,
                transform_count: 0,
                total_transform_time_ns: 0,
                throughput_samples_per_sec: 0.0,
                cache_hit_rate: 0.0,
            },
        };

        // Pre-warm common sizes for better performance
        pool.prewarm_common_sizes();
        pool
    }

    /// Total bytes `prewarm_common_sizes` is allowed to allocate up front.
    ///
    /// Pre-warming used to push `max_matrices_per_size / 4` (25) copies of every
    /// entry in the size list, including a 50000x500 matrix — 25 x 200 MB = 5 GB
    /// for that one size, ~5.5 GB overall, allocated eagerly just to construct
    /// an `AdvancedPCA`. Linux hides this because `Array2::zeros` gets lazily
    /// faulted zero pages from the kernel, so the memory is never really
    /// committed; Windows has no overcommit and must back the whole reservation,
    /// so the allocation fails and Rust aborts the process
    /// (STATUS_STACK_BUFFER_OVERRUN, 0xC0000409, which is how a Rust `abort()`
    /// surfaces on Windows).
    ///
    /// 64 MB keeps the cache useful for the sizes that actually recur while
    /// staying far below any plausible allocation limit.
    const PREWARM_BUDGET_BYTES: usize = 64 * 1024 * 1024;

    /// ✅ Advanced OPTIMIZATION: Pre-warm pool with common matrix sizes
    ///
    /// Buffers are pre-allocated cheapest-first and stop as soon as
    /// [`Self::PREWARM_BUDGET_BYTES`] is exhausted, so large entries are simply
    /// not pre-warmed rather than being allocated eagerly. Sizes that miss the
    /// budget still work — `get_matrix`/`get_vector` allocate them on demand.
    fn prewarm_common_sizes(&mut self) {
        const ELEM: usize = std::mem::size_of::<f64>();
        // Cap the copies per size as well: 25 identical spare buffers per shape
        // is far more than any call site reuses concurrently.
        let matrix_copies = (self.max_matrices_per_size / 4).min(4);
        let vector_copies = (self.max_vectors_per_size / 4).min(8);

        let mut budget = Self::PREWARM_BUDGET_BYTES;

        // Common PCA matrix sizes, smallest first so the budget is spent on the
        // shapes that are cheapest to keep resident.
        let common_matrix_sizes = [
            (100, 10),
            (500, 20),
            (1000, 50),
            (5000, 100),
            (10000, 200),
            (50000, 500),
        ];

        for (rows, cols) in common_matrix_sizes {
            let bytes = rows * cols * ELEM;
            let pool = self.matrix_pools.entry((rows, cols)).or_default();
            for _ in 0..matrix_copies {
                let Some(remaining) = budget.checked_sub(bytes) else {
                    break;
                };
                budget = remaining;
                pool.push(Array2::zeros((rows, cols)));
                self.stats.current_matrices += 1;
            }
        }

        // Common vector sizes
        let common_vector_sizes = [10, 20, 50, 100, 200, 500, 1000, 5000];
        for size in common_vector_sizes {
            let bytes = size * ELEM;
            let pool = self.vector_pools.entry(size).or_default();
            for _ in 0..vector_copies {
                let Some(remaining) = budget.checked_sub(bytes) else {
                    break;
                };
                budget = remaining;
                pool.push(Array1::zeros(size));
                self.stats.current_vectors += 1;
            }
        }

        self.update_memory_stats();
    }

    /// ✅ Advanced OPTIMIZATION: Get matrix from pool or allocate new one
    pub fn get_matrix(&mut self, rows: usize, cols: usize) -> Array2<f64> {
        self.stats.total_allocations += 1;

        if let Some(pool) = self.matrix_pools.get_mut(&(rows, cols)) {
            if let Some(mut matrix) = pool.pop() {
                // Zero out the matrix for reuse
                matrix.fill(0.0);
                self.stats.pool_hits += 1;
                self.stats.current_matrices -= 1;
                return matrix;
            }
        }

        // Pool miss - allocate new matrix
        self.stats.pool_misses += 1;
        Array2::zeros((rows, cols))
    }

    /// ✅ Advanced OPTIMIZATION: Get vector from pool or allocate new one
    pub fn get_vector(&mut self, size: usize) -> Array1<f64> {
        self.stats.total_allocations += 1;

        if let Some(pool) = self.vector_pools.get_mut(&size) {
            if let Some(mut vector) = pool.pop() {
                // Zero out the vector for reuse
                vector.fill(0.0);
                self.stats.pool_hits += 1;
                self.stats.current_vectors -= 1;
                return vector;
            }
        }

        // Pool miss - allocate new vector
        self.stats.pool_misses += 1;
        Array1::zeros(size)
    }

    /// ✅ Advanced OPTIMIZATION: Return matrix to pool for reuse
    pub fn return_matrix(&mut self, matrix: Array2<f64>) {
        let shape = (matrix.nrows(), matrix.ncols());
        let pool = self.matrix_pools.entry(shape).or_default();

        if pool.len() < self.max_matrices_per_size {
            pool.push(matrix);
            self.stats.current_matrices += 1;
            self.update_memory_stats();
        }
    }

    /// ✅ Advanced OPTIMIZATION: Return vector to pool for reuse
    pub fn return_vector(&mut self, vector: Array1<f64>) {
        let size = vector.len();
        let pool = self.vector_pools.entry(size).or_default();

        if pool.len() < self.max_vectors_per_size {
            pool.push(vector);
            self.stats.current_vectors += 1;
            self.update_memory_stats();
        }
    }

    /// Update memory usage statistics
    fn update_memory_stats(&mut self) {
        let mut total_memory = 0.0;

        // Calculate matrix memory usage
        for ((rows, cols), pool) in &self.matrix_pools {
            total_memory += (rows * cols * 8 * pool.len()) as f64; // 8 bytes per f64
        }

        // Calculate vector memory usage
        for (size, pool) in &self.vector_pools {
            total_memory += (size * 8 * pool.len()) as f64; // 8 bytes per f64
        }

        self.stats.total_memory_mb = total_memory / (1024.0 * 1024.0);
        if self.stats.total_memory_mb > self.stats.peak_memory_mb {
            self.stats.peak_memory_mb = self.stats.total_memory_mb;
        }

        // Update cache hit rate
        self.update_cache_hit_rate();
    }

    /// Get current pool statistics
    pub fn stats(&self) -> &PoolStats {
        &self.stats
    }

    /// ✅ Advanced OPTIMIZATION: Get pool efficiency (hit rate)
    pub fn efficiency(&self) -> f64 {
        if self.stats.total_allocations == 0 {
            0.0
        } else {
            self.stats.pool_hits as f64 / self.stats.total_allocations as f64
        }
    }

    /// Update cache hit rate in stats
    fn update_cache_hit_rate(&mut self) {
        self.stats.cache_hit_rate = self.efficiency();
    }

    /// Update performance statistics
    pub fn update_stats(&mut self, transform_time_ns: u64, samplesprocessed: usize) {
        self.stats.transform_count += 1;
        self.stats.total_transform_time_ns += transform_time_ns;

        if self.stats.transform_count > 0 {
            let avg_time_per_transform =
                self.stats.total_transform_time_ns / self.stats.transform_count;
            if avg_time_per_transform > 0 {
                self.stats.throughput_samples_per_sec =
                    (samplesprocessed as f64) / (avg_time_per_transform as f64 / 1_000_000_000.0);
            }
        }

        // Update memory statistics
        self.update_memory_stats();
    }

    /// Clear all pools to free memory
    pub fn clear(&mut self) {
        self.matrix_pools.clear();
        self.vector_pools.clear();
        self.stats.current_matrices = 0;
        self.stats.current_vectors = 0;
        self.update_memory_stats();
    }

    /// ✅ Advanced OPTIMIZATION: Adaptive pool resizing based on usage patterns
    pub fn adaptive_resize(&mut self) {
        let efficiency = self.efficiency();

        if efficiency > 0.8 {
            // High efficiency - expand pools
            self.max_matrices_per_size = (self.max_matrices_per_size as f32 * 1.2) as usize;
            self.max_vectors_per_size = (self.max_vectors_per_size as f32 * 1.2) as usize;
        } else if efficiency < 0.3 {
            // Low efficiency - shrink pools
            self.max_matrices_per_size = (self.max_matrices_per_size as f32 * 0.8) as usize;
            self.max_vectors_per_size = (self.max_vectors_per_size as f32 * 0.8) as usize;

            // Remove excess items from pools
            for pool in self.matrix_pools.values_mut() {
                pool.truncate(self.max_matrices_per_size);
            }
            for pool in self.vector_pools.values_mut() {
                pool.truncate(self.max_vectors_per_size);
            }
        }

        self.update_memory_stats();
    }

    /// Get array from pool (alias for get_matrix)
    pub fn get_array(&mut self, rows: usize, cols: usize) -> Array2<f64> {
        self.get_matrix(rows, cols)
    }

    /// Return array to pool (alias for return_matrix)
    pub fn return_array(&mut self, array: Array2<f64>) {
        self.return_matrix(array);
    }

    /// Get temporary array from pool (alias for get_vector)
    pub fn get_temp_array(&mut self, size: usize) -> Array1<f64> {
        self.get_vector(size)
    }

    /// Return temporary array to pool (alias for return_vector)
    pub fn return_temp_array(&mut self, temp: Array1<f64>) {
        self.return_vector(temp);
    }

    /// Optimize pool performance
    pub fn optimize(&mut self) {
        self.adaptive_resize();
    }
}

/// ✅ Advanced MODE: Fast PCA with memory pooling
pub struct AdvancedPCA {
    enhanced_pca: EnhancedPCA,
    memory_pool: AdvancedMemoryPool,
}

impl AdvancedPCA {
    /// Create a new optimized PCA with memory pooling
    pub fn new(_n_components: usize, _n_samples_hint: usize, hint: usize) -> Self {
        let enhanced_pca = EnhancedPCA::new(_n_components, true, 1024).expect("Operation failed");
        let memory_pool = AdvancedMemoryPool::new(
            100, // max matrices per size
            200, // max vectors per size
            20,  // initial capacity
        );

        AdvancedPCA {
            enhanced_pca,
            memory_pool,
        }
    }

    /// Fit the PCA model
    pub fn fit(&mut self, x: &ArrayView2<f64>) -> Result<()> {
        self.enhanced_pca.fit(x)
    }

    /// Fit the PCA model and transform the data
    pub fn fit_transform(&mut self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        self.enhanced_pca.fit_transform(x)
    }

    /// Get the fitted components
    pub fn components(&self) -> Option<&Array2<f64>> {
        self.enhanced_pca.components()
    }

    /// Get the fitted mean
    pub fn mean(&self) -> Option<&Array1<f64>> {
        self.enhanced_pca.mean.as_ref()
    }

    /// Get the explained variance ratio
    pub fn explained_variance_ratio(&self) -> Result<Array1<f64>> {
        self.enhanced_pca.explained_variance_ratio().ok_or_else(|| {
            TransformError::NotFitted(
                "PCA must be fitted before getting explained variance ratio".to_string(),
            )
        })
    }

    /// The same as [`transform`](Self::transform)
    pub fn fast_transform(&mut self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        self.transform(x)
    }

    /// Get memory pool performance statistics
    pub fn performance_stats(&self) -> &PoolStats {
        self.memory_pool.stats()
    }

    /// Give the memory of the pool back
    pub fn cleanup_cache(&mut self) {
        self.memory_pool.clear();
    }

    /// Transform data using the fitted PCA model
    pub fn transform(&mut self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let start_time = std::time::Instant::now();
        let result = self.enhanced_pca.transform(x)?;

        // Update performance statistics
        let duration = start_time.elapsed();
        let samples = x.shape()[0];
        self.memory_pool
            .update_stats(duration.as_nanos() as u64, samples);

        Ok(result)
    }

    /// QR decomposition optimized method
    pub fn qr_decomposition_optimized(
        &self,
        matrix: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.enhanced_pca.qr_decomposition_full(matrix)
    }

    /// SVD for small matrices
    pub fn svd_small_matrix(
        &self,
        matrix: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>)> {
        self.enhanced_pca.svd_small_matrix(matrix)
    }
}

#[cfg(test)]
#[path = "performance_tests.rs"]
mod tests;
