//! Lanczos algorithm for sparse matrix eigenvalue computation
//!
//! This module implements the Lanczos algorithm for finding eigenvalues and
//! eigenvectors of large symmetric sparse matrices.

use super::restarted::{self, Eigenpairs, Request, Target};
use crate::error::SparseResult;
use crate::linalg::krylov_core::{axpy, norm2, Apply};
use crate::sym_csr::SymCsrMatrix;
use crate::sym_ops::sym_csr_matvec;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::Float;
use scirs2_core::SparseElement;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// Configuration options for the Lanczos algorithm
#[derive(Debug, Clone)]
pub struct LanczosOptions {
    /// Maximum number of restarts
    pub max_iter: usize,
    /// Maximum dimension of the Krylov subspace
    pub max_subspace_size: usize,
    /// Convergence tolerance
    pub tol: f64,
    /// Number of eigenvalues to compute
    pub numeigenvalues: usize,
    /// Whether to compute eigenvectors
    pub compute_eigenvectors: bool,
}

impl Default for LanczosOptions {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            max_subspace_size: 20,
            tol: 1e-8,
            numeigenvalues: 1,
            compute_eigenvectors: true,
        }
    }
}

/// Result of an eigenvalue computation
#[derive(Debug, Clone)]
pub struct EigenResult<T>
where
    T: Float + Debug + Copy,
{
    /// Converged eigenvalues
    pub eigenvalues: Array1<T>,
    /// Corresponding eigenvectors (if requested)
    pub eigenvectors: Option<Array2<T>>,
    /// How often the operator was applied to a vector
    pub iterations: usize,
    /// Residual norms for each eigenpair
    pub residuals: Array1<T>,
    /// Whether the algorithm converged
    pub converged: bool,
}

impl<T: Float + Debug + Copy> EigenResult<T> {
    /// Collects eigenpairs and computes `||A x - λ B x||` for each of them;
    /// without `b` for `B = I`.
    pub(crate) fn from_pairs(
        pairs: Eigenpairs<T>,
        a: Apply<T>,
        b: Option<Apply<T>>,
        with_vectors: bool,
    ) -> SparseResult<Self> {
        let n = pairs.vectors.first().map_or(0, Vec::len);
        let mut residuals = Array1::from_elem(pairs.values.len(), T::zero());
        for ((residual, &lambda), x) in residuals.iter_mut().zip(&pairs.values).zip(&pairs.vectors)
        {
            let mut r = a(x)?;
            match b {
                Some(b) => axpy(-lambda, &b(x)?, &mut r),
                None => axpy(-lambda, x, &mut r),
            }
            *residual = norm2(&r);
        }
        let eigenvectors = with_vectors
            .then(|| Array2::from_shape_fn((n, pairs.vectors.len()), |(i, k)| pairs.vectors[k][i]));
        Ok(Self {
            eigenvalues: Array1::from_vec(pairs.values),
            eigenvectors,
            iterations: pairs.applications,
            residuals,
            converged: pairs.converged,
        })
    }
}

/// Computes the largest eigenvalues and corresponding eigenvectors of a symmetric
/// matrix using the Lanczos algorithm.
///
/// Returns `options.numeigenvalues` eigenvalues in descending order. The
/// method is restarted until they have converged or `options.max_iter` restarts
/// were made; `options.max_subspace_size` bounds the memory (two vectors more
/// than there are eigenvalues are used at least). For other parts of the
/// spectrum see [`eigsh`](super::eigsh).
///
/// # Arguments
///
/// * `matrix` - The symmetric matrix
/// * `options` - Configuration options
/// * `initial_guess` - Initial guess for the first Lanczos vector (optional)
///
/// # Returns
///
/// Result containing eigenvalues and eigenvectors
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_sparse::{
///     sym_csr::SymCsrMatrix,
///     linalg::{lanczos, LanczosOptions},
/// };
///
/// // Create a symmetric matrix
/// let data = vec![2.0, 1.0, 2.0, 3.0];
/// let indices = vec![0, 0, 1, 2];
/// let indptr = vec![0, 1, 3, 4];
/// let matrix = SymCsrMatrix::new(data, indptr, indices, (3, 3)).expect("Operation failed");
///
/// // Configure options
/// let options = LanczosOptions {
///     max_iter: 100,
///     max_subspace_size: 3, // Matrix is 3x3
///     tol: 1e-8,
///     numeigenvalues: 1,   // Find the largest eigenvalue
///     compute_eigenvectors: true,
/// };
///
/// // Compute eigenvalues and eigenvectors
/// let result = lanczos(&matrix, &options, None).expect("Operation failed");
///
/// // Check the result
/// println!("Eigenvalues: {:?}", result.eigenvalues);
/// println!("Converged in {} iterations", result.iterations);
/// println!("Final residuals: {:?}", result.residuals);
/// assert!(result.converged);
/// ```
#[allow(unused_assignments)]
#[allow(dead_code)]
pub fn lanczos<T>(
    matrix: &SymCsrMatrix<T>,
    options: &LanczosOptions,
    initial_guess: Option<ArrayView1<T>>,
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
        + scirs2_core::simd_ops::SimdUnifiedOps
        + Send
        + Sync
        + 'static,
{
    let (n, _) = matrix.shape();
    let request = Request {
        count: options.numeigenvalues,
        target: Target::LargestReal,
        subspace: options.max_subspace_size,
        grow: false,
        max_restarts: options.max_iter,
        tolerance: T::from(options.tol).unwrap_or_else(T::epsilon),
    };
    let apply = |x: &[T]| Ok(sym_csr_matvec(matrix, &ArrayView1::from(x))?.to_vec());
    let start = initial_guess.map(|v| v.to_vec());
    let pairs = restarted::lanczos(n, &apply, None, start.as_deref(), &request)?;
    EigenResult::from_pairs(pairs, &apply, None, options.compute_eigenvectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym_csr::SymCsrMatrix;

    #[test]
    fn test_lanczos_simple() {
        // Create a simple 2x2 symmetric matrix [[2, 1], [1, 2]]
        // Only store lower triangular part for symmetric CSR
        let data = vec![2.0, 1.0, 2.0]; // values: diag[0], [1,0], diag[1]
        let indptr = vec![0, 1, 3]; // row 0 has 1 element, row 1 has 2 elements
        let indices = vec![0, 0, 1]; // column indices
        let matrix = SymCsrMatrix::new(data, indptr, indices, (2, 2)).expect("Operation failed");

        let options = LanczosOptions {
            max_iter: 100,
            max_subspace_size: 2,
            tol: 1e-8,
            numeigenvalues: 1,
            compute_eigenvectors: true,
        };
        let result = lanczos(&matrix, &options, None).expect("Operation failed");

        assert!(result.converged);
        assert_eq!(result.eigenvalues.len(), 1);
        assert!((result.eigenvalues[0] - 3.0).abs() < 1e-14);
    }
}
