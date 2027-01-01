//! Implicitly Restarted Arnoldi Method (IRAM) for sparse eigenvalue problems
//!
//! This module implements the IRAM (ARPACK-like) algorithm for computing a few
//! eigenvalues and eigenvectors of large sparse matrices. It supports:
//!
//! - Standard eigenvalue problem: A x = lambda x
//! - Shift-invert mode for interior eigenvalues
//! - Selection by largest/smallest magnitude, real part, or imaginary part
//!
//! The restarts follow:
//!   Stewart, G.W. "A Krylov-Schur Algorithm for Large Eigenproblems",
//!   SIAM J. Matrix Anal. Appl., 23(3):601-614, 2001,
//! which is mathematically equivalent to the implicit restarts of
//!   Sorensen, D.C. "Implicit Application of Polynomial Filters in a k-Step
//!   Arnoldi Method", SIAM J. Matrix Anal. Appl., 13(1):357-385, 1992.

use super::general::{
    general_pairs, general_shift_invert_pairs, square_order, triplets, ComplexEigenResult,
};
use super::lanczos::EigenResult;
use super::restarted::{Request, Target};
use crate::error::{SparseError, SparseResult};
use crate::sparray::SparseArray;
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, Zero};
use scirs2_core::SparseElement;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// Configuration for the Implicitly Restarted Arnoldi Method
#[derive(Debug, Clone)]
pub struct ArnoldiConfig {
    /// Number of desired eigenvalues
    pub num_eigenvalues: usize,
    /// Size of the Arnoldi factorization (num_eigenvalues < arnoldi_size <= n)
    pub arnoldi_size: usize,
    /// Maximum number of implicit restart iterations
    pub max_restarts: usize,
    /// Convergence tolerance
    pub tol: f64,
    /// Which eigenvalues to target: "LM", "SM", "LR", "SR"
    pub which: String,
}

impl Default for ArnoldiConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            arnoldi_size: 20,
            max_restarts: 300,
            tol: 1e-10,
            which: "LM".to_string(),
        }
    }
}

impl ArnoldiConfig {
    /// Create a new ArnoldiConfig
    pub fn new(num_eigenvalues: usize) -> Self {
        let arnoldi_size = (2 * num_eigenvalues + 1).max(20);
        Self {
            num_eigenvalues,
            arnoldi_size,
            ..Default::default()
        }
    }

    /// Set the Arnoldi subspace size
    pub fn with_arnoldi_size(mut self, size: usize) -> Self {
        self.arnoldi_size = size;
        self
    }

    /// Set convergence tolerance
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum restarts
    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    /// Set which eigenvalues to target
    pub fn with_which(mut self, which: &str) -> Self {
        self.which = which.to_string();
        self
    }
}

/// Implicitly Restarted Arnoldi Method (IRAM) for computing eigenvalues
/// of a general sparse matrix.
///
/// Computes `k` eigenvalues and optionally eigenvectors of A using an
/// Arnoldi factorization of size `m`, where `k < m <= n`.
///
/// # Arguments
/// * `matrix` - The sparse matrix A
/// * `config` - Algorithm configuration
/// * `initial_vector` - Optional starting vector (random if None)
///
/// # Returns
/// `EigenResult` with the computed eigenvalues and eigenvectors; an error if one
/// of the eigenvalues is complex (see [`eigs_complex`](super::eigs_complex))
pub fn iram<T, S>(
    matrix: &S,
    config: &ArnoldiConfig,
    initial_vector: Option<&Array1<T>>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::ndarray::ScalarOperand
        + 'static,
    S: SparseArray<T>,
{
    let (n, request) = arnoldi_request(matrix, config)?;
    let start = initial_vector.map(|v| v.to_vec());
    if start
        .as_ref()
        .is_some_and(|v| v.iter().all(|&x| x == <T as Zero>::zero()))
    {
        return Err(SparseError::ValueError(
            "Initial vector has zero norm".to_string(),
        ));
    }
    let a = triplets(matrix);
    let pairs = general_pairs(&a, n, start.as_deref(), &request)?;
    ComplexEigenResult::from_pairs(&a, pairs, true)?.into_real()
}

/// IRAM with shift-invert mode for finding eigenvalues near a target sigma.
///
/// Instead of computing eigenvalues of A, computes eigenvalues of (A - sigma I)^{-1},
/// which magnifies eigenvalues of A near sigma. The eigenvalues of A are recovered
/// as: lambda_A = sigma + 1/lambda_inv.
///
/// # Arguments
/// * `matrix` - The sparse matrix A
/// * `sigma` - The shift (target value)
/// * `config` - Algorithm configuration; the eigenvalues closest to `sigma` are
///   returned whatever `which` says
pub fn iram_shift_invert<T, S>(
    matrix: &S,
    sigma: T,
    config: &ArnoldiConfig,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::ndarray::ScalarOperand
        + 'static,
    S: SparseArray<T>,
{
    let (n, request) = arnoldi_request(matrix, config)?;
    let a = triplets(matrix);
    let pairs = general_shift_invert_pairs(&a, n, sigma, None, &request)?;
    ComplexEigenResult::from_pairs(&a, pairs, true)?.into_real()
}

fn arnoldi_request<T, S>(matrix: &S, config: &ArnoldiConfig) -> SparseResult<(usize, Request<T>)>
where
    T: Float + SparseElement + Debug + Copy + 'static,
    S: SparseArray<T>,
{
    let n = square_order(matrix)?;
    let count = config.num_eigenvalues;
    if count == 0 {
        return Err(SparseError::ValueError(
            "Number of eigenvalues must be positive".to_string(),
        ));
    }
    if count >= config.arnoldi_size.min(n) {
        return Err(SparseError::ValueError(
            "Arnoldi size must be greater than number of desired eigenvalues".to_string(),
        ));
    }
    let request = Request {
        count,
        target: Target::parse(&config.which)?,
        subspace: config.arnoldi_size,
        grow: false,
        max_restarts: config.max_restarts,
        tolerance: T::from(config.tol).unwrap_or_else(T::epsilon),
    };
    Ok((n, request))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr_array::CsrArray;
    use approx::assert_relative_eq;

    fn make_symmetric_test_matrix() -> CsrArray<f64> {
        // 3x3 SPD matrix:
        // [4, 1, 0]
        // [1, 3, 1]
        // [0, 1, 2]
        CsrArray::from_triplets(
            &[0, 0, 1, 1, 1, 2, 2],
            &[0, 1, 0, 1, 2, 1, 2],
            &[4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0],
            (3, 3),
            false,
        )
        .expect("matrix creation")
    }

    fn make_nonsymmetric_test_matrix() -> CsrArray<f64> {
        // 3x3 non-symmetric:
        // [2, 1, 0]
        // [0, 3, 1]
        // [0, 0, 1]
        // Eigenvalues: 2, 3, 1
        CsrArray::from_triplets(
            &[0, 0, 1, 1, 2],
            &[0, 1, 1, 2, 2],
            &[2.0, 1.0, 3.0, 1.0, 1.0],
            (3, 3),
            false,
        )
        .expect("matrix creation")
    }

    #[test]
    fn test_iram_symmetric() {
        let matrix = make_symmetric_test_matrix();
        let config = ArnoldiConfig::new(2)
            .with_arnoldi_size(3)
            .with_which("LM")
            .with_tol(1e-8);

        let result = iram(&matrix, &config, None).expect("IRAM should succeed");

        assert!(result.converged);
        assert!(!result.eigenvalues.is_empty());

        // The largest eigenvalue of the test matrix should be around 4.41
        let max_eig = result
            .eigenvalues
            .iter()
            .max_by(|a, b| {
                a.abs()
                    .partial_cmp(&b.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap_or(0.0);
        assert!(max_eig > 3.0 && max_eig < 6.0);
    }

    #[test]
    fn test_iram_nonsymmetric() {
        let matrix = make_nonsymmetric_test_matrix();
        let config = ArnoldiConfig::new(2)
            .with_arnoldi_size(3)
            .with_which("LM")
            .with_tol(1e-8);

        let result = iram(&matrix, &config, None).expect("IRAM should succeed");

        assert!(result.converged);
        // Eigenvalues should be 3 and 2 (largest magnitude)
        let eigs = &result.eigenvalues;
        assert!(!eigs.is_empty());

        // The largest eigenvalue should be close to 3
        let max_eig = eigs
            .iter()
            .max_by(|a, b| {
                a.abs()
                    .partial_cmp(&b.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap_or(0.0);
        assert_relative_eq!(max_eig, 3.0, epsilon = 0.5);
    }

    #[test]
    fn test_iram_eigenvectors() {
        let matrix = make_symmetric_test_matrix();
        let config = ArnoldiConfig::new(1)
            .with_arnoldi_size(3)
            .with_which("LM")
            .with_tol(1e-8);

        let result = iram(&matrix, &config, None).expect("IRAM");

        assert!(result.eigenvectors.is_some());
        let vecs = result.eigenvectors.as_ref().expect("should have vecs");
        assert!(vecs.ncols() >= 1);

        // Check that eigenvector is approximately normalized
        let mut norm_sq = 0.0f64;
        for i in 0..3 {
            norm_sq += vecs[[i, 0]] * vecs[[i, 0]];
        }
        assert_relative_eq!(norm_sq.sqrt(), 1.0, epsilon = 0.1);
    }

    #[test]
    fn test_iram_shift_invert() {
        let matrix = make_symmetric_test_matrix();
        let config = ArnoldiConfig::new(1)
            .with_arnoldi_size(3)
            .with_which("LM")
            .with_tol(1e-6);

        // Look for eigenvalues near 2.0
        let result = iram_shift_invert(&matrix, 2.0, &config).expect("shift-invert should succeed");

        assert!(!result.eigenvalues.is_empty());

        // The eigenvalue closest to 2.0 should be found
        let closest = result.eigenvalues[0];
        // One eigenvalue is around 1.59, so closest to 2.0 should be near there
        assert!((closest - 2.0).abs() < 2.0);
    }

    #[test]
    fn test_iram_diagonal_matrix() {
        // Diagonal matrix with known eigenvalues [1, 3, 5]
        let matrix =
            CsrArray::from_triplets(&[0, 1, 2], &[0, 1, 2], &[1.0, 3.0, 5.0], (3, 3), false)
                .expect("matrix");

        let config = ArnoldiConfig::new(2)
            .with_arnoldi_size(3)
            .with_which("LM")
            .with_tol(1e-8);

        let result = iram(&matrix, &config, None).expect("IRAM");

        assert!(result.converged);
        let eigs = &result.eigenvalues;
        assert!(!eigs.is_empty());

        // Largest eigenvalue should be close to 5
        let max_eig = eigs
            .iter()
            .max_by(|a, b| {
                a.abs()
                    .partial_cmp(&b.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap_or(0.0);
        assert_relative_eq!(max_eig, 5.0, epsilon = 0.5);
    }

    #[test]
    fn test_iram_residuals() {
        let matrix = make_symmetric_test_matrix();
        let config = ArnoldiConfig::new(2).with_arnoldi_size(3).with_which("LM");

        let result = iram(&matrix, &config, None).expect("IRAM");

        // Residuals should be computed and relatively small
        assert_eq!(result.residuals.len(), result.eigenvalues.len());
        for &r in result.residuals.iter() {
            assert!(r >= 0.0);
        }
    }

    #[test]
    fn test_arnoldi_config_builder() {
        let config = ArnoldiConfig::new(5)
            .with_arnoldi_size(30)
            .with_tol(1e-12)
            .with_max_restarts(500)
            .with_which("SR");

        assert_eq!(config.num_eigenvalues, 5);
        assert_eq!(config.arnoldi_size, 30);
        assert_eq!(config.tol, 1e-12);
        assert_eq!(config.max_restarts, 500);
        assert_eq!(config.which, "SR");
    }
}
