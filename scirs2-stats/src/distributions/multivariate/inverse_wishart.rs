//! Inverse Wishart distribution functions
//!
//! This module provides functionality for the Inverse Wishart distribution.

use crate::error::{StatsError, StatsResult};
use crate::sampling::SampleableDistribution;
use scirs2_core::ndarray::{Array2, ArrayBase, Data, Ix2};
use scirs2_core::random::prelude::*;
use scirs2_core::random::{ChiSquared, Distribution, Normal as RandNormal};
use std::fmt::Debug;

// Import helper functions from the multivariate module
use super::normal::{cholesky_ln_det, compute_cholesky, compute_inverse_from_cholesky};

/// Inverse Wishart distribution structure
#[derive(Debug, Clone)]
pub struct InverseWishart {
    /// Scale matrix
    pub scale: Array2<f64>,
    /// Degrees of freedom
    pub df: f64,
    /// Dimension of the distribution (p x p)
    pub dim: usize,
    /// Cholesky decomposition of the scale matrix
    scale_chol: Array2<f64>,
    /// Logarithm of the determinant of the scale matrix
    scale_ln_det: f64,
}

impl InverseWishart {
    /// Create a new Inverse Wishart distribution with given parameters
    ///
    /// # Arguments
    ///
    /// * `scale` - Scale matrix (p x p, symmetric positive-definite)
    /// * `df` - Degrees of freedom (must be greater than p - 1; the mean exists above p + 1 only)
    ///
    /// # Returns
    ///
    /// * A new Inverse Wishart distribution instance
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// // Create a 2D Inverse Wishart distribution with 5 degrees of freedom
    /// let scale = array![[1.0, 0.5], [0.5, 2.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    /// ```
    pub fn new<D>(scale: ArrayBase<D, Ix2>, df: f64) -> StatsResult<Self>
    where
        D: Data<Elem = f64>,
    {
        let scale_owned = scale.to_owned();
        let dim = scale_owned.shape()[0];

        // Check if the matrix is square
        if scale_owned.shape()[1] != dim {
            return Err(StatsError::DimensionMismatch(
                "Scale matrix must be square".to_string(),
            ));
        }

        // The density is integrable for every real df > p - 1
        if !(df > dim as f64 - 1.0 && df.is_finite()) {
            return Err(StatsError::DomainError(format!(
                "Degrees of freedom ({}) must be finite and greater than dimension - 1 ({})",
                df,
                dim as f64 - 1.0
            )));
        }

        // Compute Cholesky decomposition to check if the matrix is positive definite
        let scale_chol = compute_cholesky(&scale_owned).map_err(|_| {
            StatsError::DomainError("Scale matrix must be positive definite".to_string())
        })?;

        let scale_ln_det = cholesky_ln_det(&scale_chol);

        Ok(InverseWishart {
            scale: scale_owned,
            df,
            dim,
            scale_chol,
            scale_ln_det,
        })
    }

    /// Calculate the probability density function (PDF) at a given matrix point
    ///
    /// # Arguments
    ///
    /// * `x` - The matrix at which to evaluate the PDF (p x p)
    ///
    /// # Returns
    ///
    /// * The value of the PDF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.0], [0.0, 1.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// let x = array![[0.2, 0.05], [0.05, 0.3]];
    /// let pdf_value = inv_wishart.pdf(&x);
    /// ```
    pub fn pdf<D>(&self, x: &ArrayBase<D, Ix2>) -> f64
    where
        D: Data<Elem = f64>,
    {
        // Check if x has the right dimensions
        if x.shape()[0] != self.dim || x.shape()[1] != self.dim {
            return 0.0;
        }

        // Check if x is symmetric and positive definite
        let x_owned = x.to_owned();
        let x_chol = match compute_cholesky(&x_owned) {
            Ok(chol) => chol,
            Err(_) => return 0.0, // Not positive definite, PDF is 0
        };

        // Compute the log PDF and exponentiate
        self.logpdf_with_cholesky(x, &x_chol).exp()
    }

    /// Calculate the log PDF with precomputed Cholesky decomposition of x
    fn logpdf_with_cholesky<D>(&self, x: &ArrayBase<D, Ix2>, xchol: &Array2<f64>) -> f64
    where
        D: Data<Elem = f64>,
    {
        // Compute x_inv using its Cholesky decomposition
        let x_inv = compute_inverse_from_cholesky(xchol).expect("Failed to compute matrix inverse");

        // Calculate trace(Ψ·X^-1)
        let mut trace = 0.0;
        for i in 0..self.dim {
            for j in 0..self.dim {
                trace += self.scale[[i, j]] * x_inv[[j, i]];
            }
        }

        // Calculate log PDF
        // ln(PDF) = -0.5 * [tr(Ψ·X^-1) - n ln|Ψ| + n p ln 2 + 2 ln Γₚ(n/2)]
        //           - 0.5 * (n + p + 1) ln|X|
        let p = self.dim as f64;
        let n = self.df;

        let term1 = -0.5 * trace;
        let term2 = 0.5 * n * self.scale_ln_det;
        let term3 = -0.5 * n * p * std::f64::consts::LN_2;
        let term4 = -super::wishart::lmultigamma(n, self.dim);
        let term5 = -0.5 * (n + p + 1.0) * cholesky_ln_det(xchol);

        term1 + term2 + term3 + term4 + term5
    }

    /// Calculate the log probability density function (log PDF) at a given matrix point
    ///
    /// # Arguments
    ///
    /// * `x` - The matrix at which to evaluate the log PDF (p x p)
    ///
    /// # Returns
    ///
    /// * The value of the log PDF at the given point
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.0], [0.0, 1.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// let x = array![[0.2, 0.05], [0.05, 0.3]];
    /// let logpdf_value = inv_wishart.logpdf(&x);
    /// ```
    pub fn logpdf<D>(&self, x: &ArrayBase<D, Ix2>) -> f64
    where
        D: Data<Elem = f64>,
    {
        // Check if x has the right dimensions
        if x.shape()[0] != self.dim || x.shape()[1] != self.dim {
            return f64::NEG_INFINITY;
        }

        // Check if x is symmetric and positive definite
        let x_owned = x.to_owned();
        let x_chol = match compute_cholesky(&x_owned) {
            Ok(chol) => chol,
            Err(_) => return f64::NEG_INFINITY, // Not positive definite, log PDF is -∞
        };

        // Compute the log PDF
        self.logpdf_with_cholesky(x, &x_chol)
    }

    /// Generate random samples from the distribution
    ///
    /// # Arguments
    ///
    /// * `size` - Number of samples to generate
    ///
    /// # Returns
    ///
    /// * Vector of random matrix samples
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.5], [0.5, 2.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// let samples = inv_wishart.rvs(10).expect("Operation failed");
    /// assert_eq!(samples.len(), 10);
    /// assert_eq!(samples[0].shape(), &[2, 2]);
    /// ```
    pub fn rvs(&self, size: usize) -> StatsResult<Vec<Array2<f64>>> {
        // X ~ IW(Ψ, ν) exactly if X^-1 ~ W(Ψ^-1, ν). With Bartlett's triangular factor A of a
        // W(I, ν) matrix and Ψ = L·L', X = C·C' for C·A' = L. The Wishart matrix itself is not
        // formed, because for a small ν it is often singular to working precision.
        let computation_error = |message: &str| StatsError::ComputationError(message.to_string());
        let mut rng = thread_rng();
        let normal = RandNormal::new(0.0, 1.0)
            .map_err(|_| computation_error("Failed to create normal distribution"))?;
        let chi_squared = (0..self.dim)
            .map(|i| {
                ChiSquared::new(self.df - i as f64)
                    .map_err(|_| computation_error("Failed to create chi-square distribution"))
            })
            .collect::<StatsResult<Vec<_>>>()?;

        let mut inv_wishart_samples = Vec::with_capacity(size);
        for _ in 0..size {
            let mut c = self.scale_chol.clone();
            for j in 0..self.dim {
                let row: Vec<f64> = (0..j).map(|_| normal.sample(&mut rng)).collect();
                let diagonal: f64 = chi_squared[j].sample(&mut rng);
                for i in 0..self.dim {
                    let known: f64 = row.iter().enumerate().map(|(k, a)| c[[i, k]] * a).sum();
                    c[[i, j]] = (c[[i, j]] - known) / diagonal.sqrt();
                }
            }
            let sample = c.dot(&c.t());
            if !sample.iter().all(|x| x.is_finite()) {
                return Err(computation_error("A sample is not representable"));
            }
            inv_wishart_samples.push(sample);
        }

        Ok(inv_wishart_samples)
    }

    /// Generate a single random sample from the distribution
    ///
    /// # Returns
    ///
    /// * A random matrix sample
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.5], [0.5, 2.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// let sample = inv_wishart.rvs_single().expect("Operation failed");
    /// assert_eq!(sample.shape(), &[2, 2]);
    /// ```
    pub fn rvs_single(&self) -> StatsResult<Array2<f64>> {
        let samples = self.rvs(1)?;
        Ok(samples[0].clone())
    }

    /// Mean of the Inverse Wishart distribution
    ///
    /// # Returns
    ///
    /// * Mean matrix (Ψ / (ν - p - 1))
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.5], [0.5, 2.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// if let Ok(mean) = inv_wishart.mean() {
    ///     println!("Mean: {:?}", mean);
    /// }
    /// ```
    pub fn mean(&self) -> StatsResult<Array2<f64>> {
        let p = self.dim as f64;
        let nu = self.df;

        // Mean exists only when ν > p + 1
        if nu <= p + 1.0 {
            return Err(StatsError::DomainError(
                "Mean is undefined for degrees of freedom <= dimension + 1".to_string(),
            ));
        }

        // E[X] = Ψ / (ν - p - 1)
        let mut mean = self.scale.clone();
        mean /= nu - p - 1.0;
        Ok(mean)
    }

    /// Mode of the Inverse Wishart distribution
    ///
    /// # Returns
    ///
    /// * Mode matrix (Ψ / (ν + p + 1))
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_stats::distributions::multivariate::inverse_wishart::InverseWishart;
    ///
    /// let scale = array![[1.0, 0.5], [0.5, 2.0]];
    /// let df = 5.0;
    /// let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");
    ///
    /// let mode = inv_wishart.mode();
    /// ```
    pub fn mode(&self) -> Array2<f64> {
        let p = self.dim as f64;
        let nu = self.df;

        // Mode = Ψ / (ν + p + 1)
        let mut mode = self.scale.clone();
        mode /= nu + p + 1.0;
        mode
    }
}

/// Create an Inverse Wishart distribution with the given parameters.
///
/// This is a convenience function to create an Inverse Wishart distribution with
/// the given scale matrix and degrees of freedom.
///
/// # Arguments
///
/// * `scale` - Scale matrix (p x p, symmetric positive-definite)
/// * `df` - Degrees of freedom (must be greater than dimension - 1)
///
/// # Returns
///
/// * An Inverse Wishart distribution object
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::distributions::multivariate;
///
/// let scale = array![[1.0, 0.5], [0.5, 2.0]];
/// let df = 5.0;
/// let inv_wishart = multivariate::inverse_wishart(scale, df).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn inverse_wishart<D>(scale: ArrayBase<D, Ix2>, df: f64) -> StatsResult<InverseWishart>
where
    D: Data<Elem = f64>,
{
    InverseWishart::new(scale, df)
}

/// Implementation of SampleableDistribution for InverseWishart
impl SampleableDistribution<Array2<f64>> for InverseWishart {
    fn rvs(&self, size: usize) -> StatsResult<Vec<Array2<f64>>> {
        self.rvs(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_inverse_wishart_creation() {
        // 2x2 Inverse Wishart with identity scale
        let scale = array![[1.0, 0.0], [0.0, 1.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale.clone(), df).expect("Operation failed");

        assert_eq!(inv_wishart.dim, 2);
        assert_eq!(inv_wishart.df, df);
        assert_eq!(inv_wishart.scale, scale);

        // 3x3 Inverse Wishart with custom scale
        let scale3 = array![[2.0, 0.5, 0.3], [0.5, 1.0, 0.1], [0.3, 0.1, 1.5]];
        let df3 = 10.0;
        let inv_wishart3 = InverseWishart::new(scale3.clone(), df3).expect("Operation failed");

        assert_eq!(inv_wishart3.dim, 3);
        assert_eq!(inv_wishart3.df, df3);
        assert_eq!(inv_wishart3.scale, scale3);
    }

    #[test]
    fn test_inverse_wishart_creation_errors() {
        // Non-square scale matrix
        let non_square_scale = array![[1.0, 0.5, 0.3], [0.5, 1.0, 0.1]];
        assert!(InverseWishart::new(non_square_scale, 5.0).is_err());

        // Degrees of freedom too small
        let scale = array![[1.0, 0.0], [0.0, 1.0]];
        for df in [1.0, 0.5, f64::NAN, f64::INFINITY] {
            assert!(InverseWishart::new(scale.clone(), df).is_err());
        }

        // Non-positive definite scale matrix
        let non_pd_scale = array![[1.0, 2.0], [2.0, 1.0]]; // Not positive definite
        assert!(InverseWishart::new(non_pd_scale, 5.0).is_err());
    }

    #[test]
    fn test_inverse_wishart_mean() {
        let scale = array![[1.0, 0.5], [0.5, 2.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale.clone(), df).expect("Operation failed");

        let mean = inv_wishart.mean().expect("Operation failed");
        let expected_mean = scale.clone() / (df - 3.0); // (df - p - 1) where p = 2

        for i in 0..2 {
            for j in 0..2 {
                assert_relative_eq!(mean[[i, j]], expected_mean[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_inverse_wishart_mode() {
        let scale = array![[1.0, 0.5], [0.5, 2.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale.clone(), df).expect("Operation failed");

        let mode = inv_wishart.mode();
        let expected_mode = scale.clone() / (df + 3.0); // (df + p + 1) where p = 2

        for i in 0..2 {
            for j in 0..2 {
                assert_relative_eq!(mode[[i, j]], expected_mode[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_inverse_wishart_pdf() {
        // Simple identity scale case
        let scale = array![[1.0, 0.0], [0.0, 1.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");

        // PDF at identity matrix (should be positive)
        let x = array![[1.0, 0.0], [0.0, 1.0]];
        let pdf_at_id = inv_wishart.pdf(&x);
        assert!(pdf_at_id > 0.0);

        // PDF at another matrix
        let x2 = array![[0.5, 0.1], [0.1, 0.8]];
        let pdf_at_x2 = inv_wishart.pdf(&x2);
        assert!(pdf_at_x2 > 0.0);

        // Check pdf of non-positive definite matrix is zero
        let non_pd = array![[1.0, 2.0], [2.0, 1.0]];
        assert_eq!(inv_wishart.pdf(&non_pd), 0.0);
    }

    #[test]
    fn test_inverse_wishart_logpdf() {
        let scale = array![[1.0, 0.0], [0.0, 1.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");

        // Check that exp(logPDF) = PDF
        let x = array![[0.5, 0.1], [0.1, 0.8]];
        let pdf = inv_wishart.pdf(&x);
        let logpdf = inv_wishart.logpdf(&x);
        assert_relative_eq!(logpdf.exp(), pdf, epsilon = 1e-10);

        // Check logpdf of non-positive definite matrix is -∞
        let non_pd = array![[1.0, 2.0], [2.0, 1.0]];
        assert_eq!(inv_wishart.logpdf(&non_pd), f64::NEG_INFINITY);
    }

    #[test]
    fn test_inverse_wishart_rvs() {
        let scale = array![[1.0, 0.5], [0.5, 2.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale.clone(), df).expect("Operation failed");

        // Generate samples
        let n_samples_ = 100;
        let samples = inv_wishart.rvs(n_samples_).expect("Operation failed");

        // Check number of samples
        assert_eq!(samples.len(), n_samples_);

        // Check dimensions of each sample
        for sample in &samples {
            assert_eq!(sample.shape(), &[2, 2]);
        }

        // Compute sample mean
        let mut sample_mean = Array2::<f64>::zeros((2, 2));
        for sample in &samples {
            sample_mean += sample;
        }
        sample_mean /= n_samples_ as f64;

        // Expected mean is Ψ/(ν-p-1) where p=2
        let expected_mean = scale.clone() / (df - 3.0);

        // Check that sample mean is close to expected mean (allowing for sampling variation)
        for i in 0..2 {
            for j in 0..2 {
                assert_relative_eq!(
                    sample_mean[[i, j]],
                    expected_mean[[i, j]],
                    epsilon = 1.0, // Larger epsilon for random sampling with higher variance
                    max_relative = 0.8  // Higher tolerance for relative error
                );
            }
        }
    }

    #[test]
    fn test_inverse_wishart_rvs_single() {
        let scale = array![[1.0, 0.5], [0.5, 2.0]];
        let df = 5.0;
        let inv_wishart = InverseWishart::new(scale, df).expect("Operation failed");

        let sample = inv_wishart.rvs_single().expect("Operation failed");

        // Check dimensions
        assert_eq!(sample.shape(), &[2, 2]);

        // Check that sample is symmetric
        assert_relative_eq!(sample[[0, 1]], sample[[1, 0]], epsilon = 1e-10);

        // Check that sample is positive definite (can compute Cholesky)
        assert!(compute_cholesky(&sample).is_ok());
    }

    fn scale4() -> Array2<f64> {
        array![
            [2.0, 0.5, 0.25, 0.0],
            [0.5, 1.0, 0.0, 0.25],
            [0.25, 0.0, 3.0, 0.5],
            [0.0, 0.25, 0.5, 1.0]
        ]
    }

    fn point4() -> Array2<f64> {
        array![
            [5.0, 1.0, 0.5, 0.5],
            [1.0, 4.0, 0.25, 0.0],
            [0.5, 0.25, 6.0, 1.0],
            [0.5, 0.0, 1.0, 3.0]
        ]
    }

    /// References: mpmath
    #[test]
    fn test_logpdf_references() {
        let s2 = array![[2.0, 0.5], [0.5, 1.0]];
        let x2 = array![[1.5, 0.25], [0.25, 3.0]];
        let s3 = array![[2.0, 0.5, 0.3], [0.5, 1.0, 0.1], [0.3, 0.1, 1.5]];
        let x3 = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 5.0]];
        for (scale, x, df, want) in [
            (array![[2.0]], array![[3.0]], 2.5, -2.706939146414767),
            (s2.clone(), x2.clone(), 7.0, -13.627217914435733),
            (s2.clone(), x2.clone(), 1.25, -7.4526320166116934),
            (s3.clone(), x3.clone(), 2.5, -18.077656836094966),
            (s2, x2, 3.5, -7.4960771501109106),
            (s3, x3, 5.25, -24.075551186820498),
            (scale4(), point4(), 6.75, -44.175437184334826),
            (scale4() * 1e-120, point4() * 1e-120, 6.75, 2718.92667440852),
            (
                scale4() * 1e120,
                point4() * 1e120,
                6.75,
                -2807.2775487771896,
            ),
        ] {
            let got = InverseWishart::new(scale, df).expect("valid").logpdf(&x);
            assert_relative_eq!(got, want, max_relative = 1e-13);
        }
    }

    /// The samples used Ψ where its inverse belongs
    #[test]
    fn test_inverse_wishart_sample_mean_scales_with_psi() {
        let scale = array![[100.0, 20.0], [20.0, 50.0]];
        let dist = InverseWishart::new(scale.clone(), 30.0).expect("valid");
        let samples = dist.rvs(4000).expect("sampling");
        let mut mean = Array2::<f64>::zeros((2, 2));
        for sample in &samples {
            mean += sample;
        }
        mean /= samples.len() as f64;
        let expected = scale / 27.0;
        for (got, want) in mean.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 0.15, "got {got}, want {want}");
        }
    }

    /// Between p - 1 and p + 1 the law exists but its mean does not
    #[test]
    fn inverse_wishart_without_mean() {
        let scale = array![[2.0, 0.5], [0.5, 1.0]];
        for df in [1.25, 3.0] {
            let dist = InverseWishart::new(scale.clone(), df).expect("valid");
            assert!(dist.mean().is_err());
            assert_relative_eq!(dist.mode()[[0, 0]], 2.0 / (df + 3.0), epsilon = 1e-15);
            // Ψ₁₁ / X₁₁ has the chi-squared distribution with df - p + 1 degrees of freedom
            let n = 4000;
            let samples = dist.rvs(n).expect("samples");
            let mean = samples.iter().map(|x| 2.0 / x[[0, 0]]).sum::<f64>() / n as f64;
            let want = df - 1.0;
            let error = (2.0 * want / n as f64).sqrt();
            assert!((mean - want).abs() < 5.0 * error, "df={df}: {mean}");
        }
    }
}
