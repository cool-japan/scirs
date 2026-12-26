//! Kernel PCA (Principal Component Analysis)
//!
//! Kernel PCA is a nonlinear extension of PCA that uses the kernel trick to
//! perform PCA in a high-dimensional (potentially infinite-dimensional) feature
//! space without explicitly computing the feature map.
//!
//! ## Algorithm
//!
//! 1. Compute the kernel (Gram) matrix K
//! 2. Center K in feature space
//! 3. Eigendecompose the centered K
//! 4. Project data on the top eigenvectors: the squares of the projections of the training data
//!    on one axis add up to its eigenvalue, as in scikit-learn
//!
//! ## Features
//!
//! - Nonlinear dimensionality reduction via kernel trick
//! - Pre-image estimation (approximate reconstruction to input space)
//! - Automatic kernel parameter selection via grid search on reconstruction error
//! - Support for all kernel types in the kernels module

use scirs2_core::ndarray::{Array1, Array2, ArrayBase, ArrayView1, Axis, Data, Ix2, Zip};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_linalg::eigh;

use super::kernels::{
    center_kernel_matrix, center_kernel_matrix_test, cross_gram_matrix, gram_matrix, kernel_eval,
    KernelType,
};
use crate::error::{Result, TransformError};

/// Kernel PCA for nonlinear dimensionality reduction
///
/// # Example
///
/// ```rust,no_run
/// use scirs2_transform::kernel::{KernelPCA, KernelType};
/// use scirs2_core::ndarray::Array2;
///
/// let data = Array2::<f64>::zeros((50, 10));
/// let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 0.1 });
/// let embedding = kpca.fit_transform(&data).expect("should succeed");
/// assert_eq!(embedding.shape(), &[50, 2]);
/// ```
#[derive(Debug, Clone)]
pub struct KernelPCA {
    /// Number of components to retain
    n_components: usize,
    /// Kernel function type
    kernel: KernelType,
    /// Whether to center the kernel matrix
    center: bool,
    /// Eigenvalues from the decomposition
    eigenvalues: Option<Array1<f64>>,
    /// Eigenvectors (alphas) from the decomposition
    alphas: Option<Array2<f64>>,
    /// The centered training kernel matrix
    k_train_centered: Option<Array2<f64>>,
    /// The raw training kernel matrix (for test centering)
    k_train_raw: Option<Array2<f64>>,
    /// Training data (for pre-image and out-of-sample)
    training_data: Option<Array2<f64>>,
    /// Explained variance ratio
    explained_variance_ratio: Option<Array1<f64>>,
}

impl KernelPCA {
    /// Create a new KernelPCA instance
    ///
    /// # Arguments
    /// * `n_components` - Number of principal components to retain
    /// * `kernel` - The kernel function to use
    pub fn new(n_components: usize, kernel: KernelType) -> Self {
        KernelPCA {
            n_components,
            kernel,
            center: true,
            eigenvalues: None,
            alphas: None,
            k_train_centered: None,
            k_train_raw: None,
            training_data: None,
            explained_variance_ratio: None,
        }
    }

    /// Set whether to center the kernel matrix (default: true)
    pub fn with_centering(mut self, center: bool) -> Self {
        self.center = center;
        self
    }

    /// Get the kernel type
    pub fn kernel(&self) -> &KernelType {
        &self.kernel
    }

    /// Get the eigenvalues
    pub fn eigenvalues(&self) -> Option<&Array1<f64>> {
        self.eigenvalues.as_ref()
    }

    /// Get the explained variance ratio
    pub fn explained_variance_ratio(&self) -> Option<&Array1<f64>> {
        self.explained_variance_ratio.as_ref()
    }

    /// Get the principal axes (eigenvectors scaled by 1/sqrt(eigenvalue))
    pub fn alphas(&self) -> Option<&Array2<f64>> {
        self.alphas.as_ref()
    }

    /// Fit the Kernel PCA model to the input data
    ///
    /// # Arguments
    /// * `x` - Input data, shape (n_samples, n_features)
    pub fn fit<S>(&mut self, x: &ArrayBase<S, Ix2>) -> Result<()>
    where
        S: Data,
        S::Elem: Float + NumCast,
    {
        let n_samples = x.nrows();
        let n_features = x.ncols();

        if n_samples == 0 || n_features == 0 {
            return Err(TransformError::InvalidInput("Empty input data".to_string()));
        }

        if self.n_components > n_samples {
            return Err(TransformError::InvalidInput(format!(
                "n_components={} must be <= n_samples={}",
                self.n_components, n_samples
            )));
        }

        // Convert to f64
        let x_f64 = x.mapv(|v| NumCast::from(v).unwrap_or(0.0));

        // Compute kernel matrix
        let k = gram_matrix(&x_f64.view(), &self.kernel)?;
        if k.iter().any(|v| !v.is_finite()) {
            return Err(TransformError::InvalidInput(
                "The kernel of the data has values that are not finite".to_string(),
            ));
        }

        // Center kernel matrix if requested
        let k_centered_raw = if self.center {
            center_kernel_matrix(&k)?
        } else {
            k.clone()
        };

        // Enforce numerical symmetry (centering can introduce tiny asymmetries)
        let mut k_centered = Array2::zeros((n_samples, n_samples));
        for i in 0..n_samples {
            for j in i..n_samples {
                let sym = 0.5 * (k_centered_raw[[i, j]] + k_centered_raw[[j, i]]);
                k_centered[[i, j]] = sym;
                k_centered[[j, i]] = sym;
            }
        }

        // Eigendecomposition of the centered kernel matrix
        let (eigenvalues, eigenvectors) =
            eigh(&k_centered.view(), None).map_err(TransformError::LinalgError)?;

        // Sort eigenvalues in descending order
        let mut indices: Vec<usize> = (0..n_samples).collect();
        indices.sort_by(|&i, &j| {
            eigenvalues[j]
                .partial_cmp(&eigenvalues[i])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Eigenvalues that are zero but for rounding belong to no axis
        let largest = eigenvalues[indices[0]].max(0.0);

        // Extract top n_components
        let mut top_eigenvalues = Array1::zeros(self.n_components);
        let mut top_eigenvectors = Array2::zeros((n_samples, self.n_components));

        for j in 0..self.n_components {
            let idx = indices[j];
            let eigval = eigenvalues[idx].max(0.0);
            top_eigenvalues[j] = eigval;

            // Normalize eigenvectors by sqrt(eigenvalue)
            let scale = if eigval > 1e-12 * largest {
                1.0 / eigval.sqrt()
            } else {
                0.0
            };

            for i in 0..n_samples {
                top_eigenvectors[[i, j]] = eigenvectors[[i, idx]] * scale;
            }
        }

        // Compute explained variance ratio
        let total_variance: f64 = eigenvalues.iter().map(|&v| v.max(0.0)).sum();
        let explained_variance_ratio = if total_variance > 0.0 {
            top_eigenvalues.mapv(|v| v / total_variance)
        } else {
            Array1::zeros(self.n_components)
        };

        self.eigenvalues = Some(top_eigenvalues);
        self.alphas = Some(top_eigenvectors);
        self.k_train_centered = Some(k_centered);
        self.k_train_raw = Some(k);
        self.training_data = Some(x_f64);
        self.explained_variance_ratio = Some(explained_variance_ratio);

        Ok(())
    }

    /// Transform data using the fitted model
    ///
    /// # Arguments
    /// * `x` - Input data, shape (n_samples, n_features)
    ///
    /// # Returns
    /// * Projected data, shape (n_samples, n_components)
    pub fn transform<S>(&self, x: &ArrayBase<S, Ix2>) -> Result<Array2<f64>>
    where
        S: Data,
        S::Elem: Float + NumCast,
    {
        let alphas = self
            .alphas
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("KernelPCA not fitted".to_string()))?;
        let training_data = self
            .training_data
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("Training data not available".to_string()))?;
        let x_f64 = x.mapv(|v| NumCast::from(v).unwrap_or(0.0));
        if x_f64.ncols() != training_data.ncols() {
            return Err(TransformError::InvalidInput(format!(
                "The data have {} features, the training data {}",
                x_f64.ncols(),
                training_data.ncols()
            )));
        }
        if x_f64 == *training_data {
            return self.transform_training_data();
        }

        // Compute cross-kernel matrix between test and training
        let k_test = cross_gram_matrix(&x_f64.view(), &training_data.view(), &self.kernel)?;

        // Center the test kernel matrix
        let k_test_centered = if self.center {
            let k_train = self.k_train_raw.as_ref().ok_or_else(|| {
                TransformError::NotFitted("Training kernel matrix not available".to_string())
            })?;
            center_kernel_matrix_test(&k_test, k_train)?
        } else {
            k_test
        };

        // The axes are `sum_t alpha_t phi(x_t)`, and `alphas` already has the factor
        // `1 / sqrt(eigenvalue)` that gives them unit length
        Ok(k_test_centered.dot(alphas))
    }

    /// Transform the training data (using stored centered kernel)
    fn transform_training_data(&self) -> Result<Array2<f64>> {
        let alphas = self
            .alphas
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("KernelPCA not fitted".to_string()))?;
        let k_centered = self.k_train_centered.as_ref().ok_or_else(|| {
            TransformError::NotFitted("Centered kernel not available".to_string())
        })?;
        Ok(k_centered.dot(alphas))
    }

    /// Fit and transform in one step
    pub fn fit_transform<S>(&mut self, x: &ArrayBase<S, Ix2>) -> Result<Array2<f64>>
    where
        S: Data,
        S::Elem: Float + NumCast,
    {
        self.fit(x)?;
        self.transform(x)
    }

    /// Pre-image estimation: approximate reconstruction from kernel space to input space
    ///
    /// Projections belong to a point `P = sum_t g_t phi(x_t)` of the feature space, which in
    /// general is not the image of any input. This looks for the input `x` whose image is nearest
    /// to `P`, that is for a small value of `k(x, x) - 2 sum_t g_t k(x, x_t)`. It begins with the
    /// training sample whose projections are nearest, and takes the steps of the fixed-point
    /// iteration of Mika et al. (1998), shorter ones where a whole step does not make the value
    /// smaller. The result can be a local minimum. RBF kernels need a few steps, polynomial and
    /// Laplacian kernels can need hundreds.
    ///
    /// # Arguments
    /// * `projected` - Projected data in kernel PCA space, shape (n_samples, n_components)
    /// * `max_iter` - Maximum number of iterations for the fixed-point method
    /// * `tol` - Convergence tolerance: the iteration ends when `x` moves by less than this
    ///
    /// # Returns
    /// * Approximate reconstruction in input space, shape (n_samples, n_features)
    pub fn inverse_transform(
        &self,
        projected: &Array2<f64>,
        max_iter: usize,
        tol: f64,
    ) -> Result<Array2<f64>> {
        let training_data = self
            .training_data
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("Training data not available".to_string()))?;
        let alphas = self
            .alphas
            .as_ref()
            .ok_or_else(|| TransformError::NotFitted("KernelPCA not fitted".to_string()))?;
        if projected.ncols() != self.n_components {
            return Err(TransformError::InvalidInput(format!(
                "The projections have {} components, the model has {}",
                projected.ncols(),
                self.n_components
            )));
        }

        if projected.iter().any(|v| !v.is_finite()) {
            return Err(TransformError::InvalidInput(
                "The projections have values that are not finite".to_string(),
            ));
        }

        let training_projections = self.transform_training_data()?;
        let distance = |a: ArrayView1<f64>, b: ArrayView1<f64>| {
            Zip::from(&a)
                .and(&b)
                .fold(0.0, |sum: f64, a, b| sum + (a - b) * (a - b))
        };
        let mut reconstructed = Array2::zeros((projected.nrows(), training_data.ncols()));
        for (projection, mut result) in projected
            .axis_iter(Axis(0))
            .zip(reconstructed.axis_iter_mut(Axis(0)))
        {
            let coefficients = self.image_coefficients(projection, alphas);
            let nearest = training_projections
                .axis_iter(Axis(0))
                .map(|p| distance(p, projection))
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(t, _)| t);
            let mut x = training_data.row(nearest).to_owned();
            let mut value = self.image_distance(&x, &coefficients, training_data)?;
            for _ in 0..max_iter {
                let step = self.toward_pre_image(&x, &coefficients, training_data) - &x;
                let Some((next, next_value)) =
                    self.downhill(&x, value, &step, &coefficients, training_data)?
                else {
                    break;
                };
                let moved = distance(next.view(), x.view()).sqrt();
                x = next;
                value = next_value;
                if moved < tol {
                    break;
                }
            }
            result.assign(&x);
        }

        Ok(reconstructed)
    }

    /// The numbers `g_t` of the point `sum_t g_t phi(x_t)` that has these projections
    fn image_coefficients(&self, projection: ArrayView1<f64>, alphas: &Array2<f64>) -> Array1<f64> {
        let mut coefficients = alphas.dot(&projection);
        if self.center {
            // The axes begin at the mean of the images
            let mean = (1.0 - coefficients.sum()) / coefficients.len() as f64;
            coefficients += mean;
        }
        coefficients
    }

    /// `k(x, x) - 2 sum_t g_t k(x, x_t)`: the squared distance of `phi(x)` from
    /// `sum_t g_t phi(x_t)`, but for a constant
    fn image_distance(
        &self,
        x: &Array1<f64>,
        coefficients: &Array1<f64>,
        training_data: &Array2<f64>,
    ) -> Result<f64> {
        let mut value = kernel_eval(x, x, &self.kernel)?;
        for (sample, g) in training_data.axis_iter(Axis(0)).zip(coefficients) {
            value -= 2.0 * g * kernel_eval(x, &sample, &self.kernel)?;
        }
        Ok(value)
    }

    /// The first of the points `x + step`, `x + step / 2`, `x + step / 4`, ... with a smaller
    /// value than `x`, or of the points on the other side if the step leads uphill
    fn downhill(
        &self,
        x: &Array1<f64>,
        value: f64,
        step: &Array1<f64>,
        coefficients: &Array1<f64>,
        training_data: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, f64)>> {
        if step.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        for side in [1.0, -1.0] {
            let mut part = side;
            for _ in 0..40 {
                let next = x + &(step * part);
                let next_value = self.image_distance(&next, coefficients, training_data)?;
                if next_value < value {
                    return Ok(Some((next, next_value)));
                }
                part /= 2.0;
            }
        }
        Ok(None)
    }

    /// One step of the fixed-point iteration: where the derivative of
    /// [`image_distance`](Self::image_distance) is zero, `x` is this mean of the training samples
    fn toward_pre_image(
        &self,
        x: &Array1<f64>,
        coefficients: &Array1<f64>,
        training_data: &Array2<f64>,
    ) -> Array1<f64> {
        // Kernels `f(x^T y)`: x = sum_t g_t f'(x^T x_t) x_t / f'(x^T x)
        let from_products = |derivative: &dyn Fn(f64) -> f64| {
            let weights = training_data.dot(x).mapv(derivative) * coefficients;
            weights.dot(training_data) / derivative(x.dot(x))
        };
        match &self.kernel {
            KernelType::Linear => from_products(&|_| 1.0),
            KernelType::Polynomial {
                gamma,
                coef0,
                degree,
            } => from_products(&|product| {
                // without the factor `gamma * degree`, which cancels out
                match degree {
                    0 => 0.0,
                    degree => (gamma * product + coef0).powi(*degree as i32 - 1),
                }
            }),
            KernelType::Sigmoid { gamma, coef0 } => {
                from_products(&|product| 1.0 - (gamma * product + coef0).tanh().powi(2))
            }
            // Kernels of the distance: x is the mean of the samples with the weights g_t k(x, x_t)
            KernelType::RBF { gamma } => {
                let mut weights = coefficients.clone();
                Zip::from(&mut weights)
                    .and(training_data.rows())
                    .for_each(|w, sample| {
                        let d2: f64 = sample.iter().zip(x).map(|(a, b)| (a - b) * (a - b)).sum();
                        *w *= (-gamma * d2).exp();
                    });
                weights.dot(training_data) / weights.sum()
            }
            // and for the sum of absolute differences also with 1 / |x - x_t| for every feature
            KernelType::Laplacian { gamma } => {
                let mut sum = Array1::<f64>::zeros(x.len());
                let mut total = Array1::<f64>::zeros(x.len());
                for (sample, g) in training_data.axis_iter(Axis(0)).zip(coefficients) {
                    let l1: f64 = sample.iter().zip(x).map(|(a, b)| (a - b).abs()).sum();
                    let weight = g * (-gamma * l1).exp();
                    for (((sum, total), &a), &b) in
                        sum.iter_mut().zip(&mut total).zip(sample).zip(x)
                    {
                        let near = 1e-9 * b.abs().max(1.0 / gamma.abs());
                        let w = weight / (a - b).abs().max(near);
                        *sum += w * a;
                        *total += w;
                    }
                }
                sum / total
            }
        }
    }

    /// Automatic kernel parameter selection via grid search
    ///
    /// Tries multiple gamma values of an RBF kernel and selects the one that minimizes the
    /// reconstruction error of samples that the model has not seen: every fifth sample is held
    /// out in turn. (The error of the training samples themselves says nothing, because it
    /// vanishes for large gamma.)
    ///
    /// # Arguments
    /// * `x` - Input data, shape (n_samples, n_features)
    /// * `gamma_values` - List of gamma values to try
    /// * `preimage_iter` - Number of pre-image iterations
    ///
    /// # Returns
    /// * The best gamma value and corresponding reconstruction error, the mean of
    ///   `||x - reconstruction||^2` over the samples
    pub fn auto_select_gamma<S>(
        x: &ArrayBase<S, Ix2>,
        n_components: usize,
        gamma_values: &[f64],
        preimage_iter: usize,
    ) -> Result<(f64, f64)>
    where
        S: Data,
        S::Elem: Float + NumCast,
    {
        if gamma_values.is_empty() {
            return Err(TransformError::InvalidInput(
                "gamma_values must not be empty".to_string(),
            ));
        }

        let x_f64: Array2<f64> = x.mapv(|v| NumCast::from(v).unwrap_or(0.0));

        // Every sample is held out once: five parts, or one sample at a time if there are few
        let n_samples = x_f64.nrows();
        if n_samples <= n_components {
            return Err(TransformError::InvalidInput(format!(
                "n_components={n_components} must be < n_samples={n_samples}"
            )));
        }
        let folds = if n_samples - n_samples.div_ceil(5) >= n_components {
            n_samples.min(5)
        } else {
            n_samples
        };

        let mut best_gamma = gamma_values[0];
        let mut best_error = f64::INFINITY;
        for &gamma in gamma_values {
            let mut error = 0.0;
            for fold in 0..folds {
                let (held_out, others): (Vec<usize>, Vec<usize>) =
                    (0..n_samples).partition(|i| i % folds == fold);
                let held_out = x_f64.select(Axis(0), &held_out);
                let mut kpca = KernelPCA::new(n_components, KernelType::RBF { gamma });
                let reconstructed = kpca
                    .fit(&x_f64.select(Axis(0), &others))
                    .and_then(|()| kpca.transform(&held_out))
                    .and_then(|p| kpca.inverse_transform(&p, preimage_iter, 1e-6));
                error += match reconstructed {
                    Ok(reconstructed) => (reconstructed - held_out).mapv(|d| d * d).sum(),
                    Err(_) => f64::INFINITY,
                };
            }
            error /= n_samples as f64;

            if error < best_error {
                best_error = error;
                best_gamma = gamma;
            }
        }

        if best_error.is_infinite() {
            return Err(TransformError::ComputationError(
                "All gamma values failed".to_string(),
            ));
        }

        Ok((best_gamma, best_error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array;

    fn make_circular_data(n: usize) -> Array2<f64> {
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            let r = 1.0 + 0.3 * (i as f64 / n as f64);
            data.push(r * t.cos());
            data.push(r * t.sin());
        }
        Array::from_shape_vec((n, 2), data).expect("Failed to create data")
    }

    #[test]
    fn test_kpca_rbf_basic() {
        let data = make_circular_data(30);
        let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 1.0 });
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[30, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_linear_matches_pca() {
        // Linear kernel PCA should give similar results to regular PCA
        let data = Array::from_shape_vec(
            (6, 3),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                9.0, 10.0,
            ],
        )
        .expect("Failed");

        let mut kpca = KernelPCA::new(2, KernelType::Linear);
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[6, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }

        // Check explained variance ratio sums to less than or equal to 1
        let evr = kpca.explained_variance_ratio().expect("EVR should exist");
        assert!(evr.sum() <= 1.0 + 1e-10);
        assert!(evr.sum() > 0.0);
    }

    #[test]
    fn test_kpca_polynomial() {
        let data = make_circular_data(20);
        let kernel = KernelType::Polynomial {
            gamma: 1.0,
            coef0: 1.0,
            degree: 2,
        };
        let mut kpca = KernelPCA::new(2, kernel);
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[20, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_laplacian() {
        let data = make_circular_data(20);
        let mut kpca = KernelPCA::new(2, KernelType::Laplacian { gamma: 1.0 });
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[20, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_out_of_sample() {
        let data = make_circular_data(30);
        let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 0.5 });
        kpca.fit(&data).expect("KPCA fit failed");

        let test_data =
            Array::from_shape_vec((3, 2), vec![0.5, 0.5, -0.5, 0.5, 0.0, -1.0]).expect("Failed");

        let test_projected = kpca.transform(&test_data).expect("KPCA transform failed");
        assert_eq!(test_projected.shape(), &[3, 2]);
        for val in test_projected.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_eigenvalues() {
        let data = make_circular_data(20);
        let mut kpca = KernelPCA::new(3, KernelType::RBF { gamma: 0.5 });
        kpca.fit(&data).expect("KPCA fit failed");

        let eigenvalues = kpca.eigenvalues().expect("Eigenvalues should exist");
        assert_eq!(eigenvalues.len(), 3);

        // Eigenvalues should be non-negative and in descending order
        for i in 0..eigenvalues.len() {
            assert!(eigenvalues[i] >= -1e-10);
            if i > 0 {
                assert!(eigenvalues[i] <= eigenvalues[i - 1] + 1e-10);
            }
        }
    }

    #[test]
    fn test_kpca_preimage() {
        let data = make_circular_data(15);
        let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 0.5 });
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        let reconstructed = kpca
            .inverse_transform(&projected, 50, 1e-6)
            .expect("Pre-image estimation failed");

        assert_eq!(reconstructed.shape(), &[15, 2]);
        for val in reconstructed.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_auto_gamma() {
        let data = make_circular_data(15);
        let gammas = vec![0.01, 0.1, 0.5, 1.0, 5.0];

        let (best_gamma, best_error) = KernelPCA::auto_select_gamma(&data.view(), 2, &gammas, 10)
            .expect("Auto gamma selection failed");

        assert!(best_gamma > 0.0);
        assert!(best_error >= 0.0);
        assert!(best_error.is_finite());
    }

    #[test]
    fn test_kpca_empty_data() {
        let data: Array2<f64> = Array2::zeros((0, 5));
        let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 1.0 });
        assert!(kpca.fit(&data).is_err());
    }

    #[test]
    fn test_kpca_too_many_components() {
        let data = make_circular_data(5);
        let mut kpca = KernelPCA::new(10, KernelType::RBF { gamma: 1.0 });
        assert!(kpca.fit(&data).is_err());
    }

    #[test]
    fn test_kpca_not_fitted() {
        let kpca = KernelPCA::new(2, KernelType::RBF { gamma: 1.0 });
        let data = make_circular_data(10);
        assert!(kpca.transform(&data).is_err());
    }

    #[test]
    fn test_kpca_sigmoid() {
        let data = make_circular_data(20);
        let kernel = KernelType::Sigmoid {
            gamma: 0.1,
            coef0: 0.0,
        };
        let mut kpca = KernelPCA::new(2, kernel);
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[20, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_kpca_no_centering() {
        let data = make_circular_data(20);
        let mut kpca = KernelPCA::new(2, KernelType::RBF { gamma: 0.5 }).with_centering(false);
        let projected = kpca
            .fit_transform(&data)
            .expect("KPCA fit_transform failed");

        assert_eq!(projected.shape(), &[20, 2]);
        for val in projected.iter() {
            assert!(val.is_finite());
        }
    }
    /// Samples and new points for which scikit-learn 1.7.0 gave the numbers below
    fn waves() -> (Array2<f64>, Array2<f64>) {
        let x = Array2::from_shape_fn((14, 3), |(i, k)| {
            let i = i as f64;
            match k {
                0 => i.sin(),
                1 => (1.7 * i).cos(),
                _ => (2.3 * i + 1.0).sin(),
            }
        });
        let new = Array::from_shape_vec((2, 3), vec![0.5, -0.25, 0.125, 1.5, 0.0, -1.0])
            .expect("two points");
        (x, new)
    }

    /// The sign of an axis is arbitrary
    fn assert_same_up_to_signs(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
        assert_eq!(a.dim(), b.dim());
        for (a, b) in a.columns().into_iter().zip(b.columns()) {
            let sign = if a.dot(&b) < 0.0 { -1.0 } else { 1.0 };
            for (a, b) in a.iter().zip(b) {
                assert!((a - sign * b).abs() < tolerance, "{a} {b}");
            }
        }
    }

    #[test]
    fn projections_agree_with_scikit_learn() {
        let (x, new) = waves();
        for (kernel, eigenvalues, expected) in [
            (
                KernelType::RBF { gamma: 0.5 },
                [2.3280789851088266, 2.0171946598942676],
                // the samples 0 and 9, then the two new points
                [
                    [0.7008251964953134, -0.2179623256635277],
                    [-0.42141771359990554, -0.31411447687860233],
                    [-0.21309587469783944, -0.3411346160170822],
                    [-0.18972911796500885, -0.2108639995779321],
                ],
            ),
            (
                KernelType::Polynomial {
                    gamma: 1.0,
                    coef0: 1.0,
                    degree: 2,
                },
                [19.938711819502306, 13.413427192330364],
                [
                    [1.8855611948258315, -0.6342449533423172],
                    [-1.0460818288067333, -0.7814082753058261],
                    [-0.5548238774794989, -0.3680783250434228],
                    [-1.4940594607880529, -0.4705076781798132],
                ],
            ),
            (
                KernelType::Linear,
                [9.48874343814476, 5.849073759405838],
                [
                    [1.1646612951969173, 0.5472053563294527],
                    [-0.7065573320894064, 0.47174544858020745],
                    [-0.34045142076881396, 0.43390587601091335],
                    [-1.184671534166312, 0.43155254326232995],
                ],
            ),
        ] {
            let mut kpca = KernelPCA::new(2, kernel);
            let projected = kpca.fit_transform(&x).expect("projections");
            for (a, b) in kpca
                .eigenvalues()
                .expect("eigenvalues")
                .iter()
                .zip(eigenvalues)
            {
                assert!((a - b).abs() < 1e-9 * b);
            }
            let new = kpca.transform(&new).expect("projections");
            let mut all = Array2::zeros((4, 2));
            all.row_mut(0).assign(&projected.row(0));
            all.row_mut(1).assign(&projected.row(9));
            all.row_mut(2).assign(&new.row(0));
            all.row_mut(3).assign(&new.row(1));
            assert_same_up_to_signs(&all, &scirs2_core::ndarray::arr2(&expected), 1e-9);
        }
    }

    #[test]
    fn eigenvalues_are_the_variance_of_the_projections() {
        for (unit, kernel) in [
            (1e-9, KernelType::Linear),
            (1.0, KernelType::Linear),
            (1e9, KernelType::Linear),
            (1.0, KernelType::RBF { gamma: 0.5 }),
            (1.0, KernelType::Laplacian { gamma: 0.5 }),
        ] {
            let x = waves().0.mapv(|v| v * unit);
            {
                let mut kpca = KernelPCA::new(3, kernel);
                let projected = kpca.fit_transform(&x).expect("projections");
                let products = projected.t().dot(&projected);
                let eigenvalues = kpca.eigenvalues().expect("eigenvalues");
                for ((i, j), product) in products.indexed_iter() {
                    let expected = if i == j { eigenvalues[i] } else { 0.0 };
                    assert!((product - expected).abs() < 1e-9 * eigenvalues[0]);
                }
                assert!(eigenvalues[2] > 0.0);

                // Samples of the training data given alone have the same projections
                let some = x.slice(scirs2_core::ndarray::s![3..7, ..]);
                let alone = kpca.transform(&some).expect("projections");
                let size = eigenvalues[0].sqrt();
                for (a, b) in alone
                    .iter()
                    .zip(projected.slice(scirs2_core::ndarray::s![3..7, ..]))
                {
                    assert!((a - b).abs() < 1e-7 * size, "{a} {b}");
                }
            }
        }
    }

    #[test]
    fn linear_kernel_is_pca() {
        let (x, new) = waves();
        let mut pca = crate::reduction::PCA::new(2, true, false);
        let expected = pca.fit_transform(&x).expect("projections");
        let mut kpca = KernelPCA::new(2, KernelType::Linear);
        let projected = kpca.fit_transform(&x).expect("projections");
        assert_same_up_to_signs(&projected, &expected, 1e-9);
        let of_new = kpca.transform(&new).expect("projections");
        assert_same_up_to_signs(&of_new, &pca.transform(&new).expect("projections"), 1e-9);

        // The nearest input to a projection lies in the plane of the two components
        let mean = x.mean_axis(Axis(0)).expect("a mean");
        let axes = pca.components().expect("components");
        for (data, projected) in [(&x, &projected), (&new, &of_new)] {
            let pre_images = kpca
                .inverse_transform(projected, 50, 1e-12)
                .expect("pre-images");
            let in_plane = (data - &mean).dot(&axes.t()).dot(axes) + &mean;
            for (a, b) in pre_images.iter().zip(&in_plane) {
                assert!((a - b).abs() < 1e-9, "{a} {b}");
            }
        }
    }

    fn mean_distance(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let squares = (a - b).mapv(|d| d * d).sum_axis(Axis(1));
        squares.mapv(f64::sqrt).mean().expect("a mean")
    }

    #[test]
    fn pre_images() {
        // A closed curve, and samples of it with noise
        let curve = Array2::from_shape_fn((60, 3), |(i, k)| {
            let t = std::f64::consts::TAU * i as f64 / 60.0;
            match k {
                0 => t.cos(),
                1 => t.sin(),
                _ => 0.3 * (2.0 * t).cos(),
            }
        });
        let noise = Array2::from_shape_fn((60, 3), |(i, k)| {
            0.07 * ((i * 60 + 17 * k + 1) as f64 * 12.9898).sin()
        });
        let x = &curve + &noise;
        let polynomial = KernelType::Polynomial {
            gamma: 1.0,
            coef0: 1.0,
            degree: 3,
        };

        // With all components a sample is its own pre-image
        for kernel in [
            KernelType::Linear,
            KernelType::RBF { gamma: 1.0 },
            KernelType::Laplacian { gamma: 1.0 },
            polynomial.clone(),
        ] {
            let mut kpca = KernelPCA::new(60, kernel.clone());
            let projected = kpca.fit_transform(&x).expect("projections");
            let same = kpca
                .inverse_transform(&projected, 200, 1e-10)
                .expect("pre-images");
            let distance = mean_distance(&same, &x);
            assert!(distance < 1e-3, "{kernel:?}: {distance}");
        }

        // The first components have less of the noise. An independent program finds the mean
        // distances 0.0859 of the samples from the curve, 0.0825 and 0.0832 of the pre-images,
        // and 0.0322 and 0.0119 between pre-images and samples
        for (kernel, from_curve, from_samples) in [
            (KernelType::RBF { gamma: 1.0 }, 0.0825, 0.0322),
            (polynomial, 0.0832, 0.0119),
        ] {
            let mut kpca = KernelPCA::new(7, kernel.clone());
            let projected = kpca.fit_transform(&x).expect("projections");
            let smoothed = kpca
                .inverse_transform(&projected, 200, 1e-10)
                .expect("pre-images");
            let noise = mean_distance(&x, &curve);
            assert!((noise - 0.0859).abs() < 1e-4, "{noise}");
            let left = mean_distance(&smoothed, &curve);
            assert!((left - from_curve).abs() < 1e-4, "{kernel:?}: {left}");
            let moved = mean_distance(&smoothed, &x);
            assert!((moved - from_samples).abs() < 1e-4, "{kernel:?}: {moved}");

            // In no direction is there an input whose image is nearer. (200 steps do not bring
            // the polynomial kernel quite as far.)
            if matches!(kernel, KernelType::Polynomial { .. }) {
                continue;
            }
            let alphas = kpca.alphas.as_ref().expect("a model");
            for (projection, pre_image) in projected.outer_iter().zip(smoothed.outer_iter()) {
                let g = kpca.image_coefficients(projection, alphas);
                let value = |k: usize, step: f64| {
                    let mut near = pre_image.to_owned();
                    near[k] += step;
                    kpca.image_distance(&near, &g, &x).expect("a distance")
                };
                for k in 0..3 {
                    let slope = (value(k, 1e-4) - value(k, -1e-4)) / 2e-4;
                    assert!(slope.abs() < 1e-3, "{kernel:?}: {slope}");
                    assert!(value(k, 1e-2) > value(k, 0.0) && value(k, -1e-2) > value(k, 0.0));
                }
            }
        }
    }

    #[test]
    fn gamma_is_chosen_with_samples_held_out() {
        // With a large gamma every training sample is its own reconstruction, but nothing else is
        let circle = make_circular_data(60);
        let gammas = [0.5, 1e4];
        let (gamma, error) =
            KernelPCA::auto_select_gamma(&circle.view(), 4, &gammas, 100).expect("a gamma");
        assert_eq!(gamma, 0.5);
        assert!(error < 0.01, "{error}");
        let (_, error) =
            KernelPCA::auto_select_gamma(&circle.view(), 4, &gammas[1..], 100).expect("a gamma");
        assert!(error > 0.5, "{error}");

        // One sample at a time is held out if there are few
        let few = circle.slice(scirs2_core::ndarray::s![..4, ..]);
        assert!(KernelPCA::auto_select_gamma(&few, 3, &gammas, 10).is_ok());
        assert!(KernelPCA::auto_select_gamma(&few, 4, &gammas, 10).is_err());
    }

    #[test]
    fn data_that_are_not_finite_are_refused() {
        let (mut x, _) = waves();
        let mut kpca = KernelPCA::new(2, KernelType::Linear);
        let mut projected = kpca.fit_transform(&x).expect("projections");
        projected[[3, 1]] = f64::NAN;
        assert!(kpca.inverse_transform(&projected, 10, 1e-6).is_err());
        x[[2, 1]] = f64::INFINITY;
        assert!(kpca.fit(&x).is_err());
        x[[2, 1]] = f64::NAN;
        assert!(kpca.fit(&x).is_err());
    }

    #[test]
    fn wrong_shapes_are_refused() {
        let (x, _) = waves();
        let mut kpca = KernelPCA::new(2, KernelType::Linear);
        kpca.fit(&x).expect("a model");
        assert!(kpca.transform(&Array2::<f64>::zeros((4, 2))).is_err());
        assert!(kpca
            .inverse_transform(&Array2::zeros((4, 3)), 10, 1e-6)
            .is_err());
    }
}
