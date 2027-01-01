//! Generalized eigenvalue solvers for sparse matrices
//!
//! This module provides solvers for generalized eigenvalue problems of the form
//! Ax = λBx where A and B are sparse matrices.

use super::lanczos::{EigenResult, LanczosOptions};
use super::restarted::Target;
use super::symmetric::{shift_invert_pencil, symmetric_pencil, symmetric_triplets, Transform};
use crate::error::{SparseError, SparseResult};
use crate::sym_csr::SymCsrMatrix;
use scirs2_core::numeric::Float;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// Solve the generalized symmetric eigenvalue problem Ax = λBx
///
/// This function computes eigenvalues and eigenvectors for the generalized
/// eigenvalue problem where both A and B are symmetric sparse matrices.
///
/// # Arguments
///
/// * `a_matrix` - The A matrix (left-hand side)
/// * `b_matrix` - The B matrix (right-hand side, usually mass matrix)
/// * `k` - Number of eigenvalues to compute (optional, defaults to 6)
/// * `which` - Which eigenvalues to compute ("LA", "SA", "LM", "SM")
/// * `options` - Additional options for the solver
///
/// # Returns
///
/// Eigenvalue computation result where λ values satisfy Ax = λBx, and the
/// eigenvectors `xᵀ B x = 1`. B has to be positive definite.
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::eigsh_generalized;
/// use scirs2_sparse::sym_csr::SymCsrMatrix;
///
/// // Create matrices A and B
/// // Symmetric 2x2 A stored as lower: (0,0)=4, (1,0)=2, (1,1)=3
/// let a_data = vec![4.0, 2.0, 3.0];
/// let a_indptr = vec![0, 1, 3];
/// let a_indices = vec![0, 0, 1];
/// let amatrix = SymCsrMatrix::new(a_data, a_indptr, a_indices, (2, 2)).expect("Operation failed");
///
/// // Symmetric 2x2 B stored as lower: (0,0)=2, (1,0)=1, (1,1)=2
/// let b_data = vec![2.0, 1.0, 2.0];
/// let b_indptr = vec![0, 1, 3];
/// let b_indices = vec![0, 0, 1];
/// let bmatrix = SymCsrMatrix::new(b_data, b_indptr, b_indices, (2, 2)).expect("Operation failed");
///
/// // Solve Ax = λBx
/// let result = eigsh_generalized(&amatrix, &bmatrix, Some(2), None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn eigsh_generalized<T>(
    a_matrix: &SymCsrMatrix<T>,
    b_matrix: &SymCsrMatrix<T>,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + scirs2_core::SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    let n = pencil_order(a_matrix, b_matrix)?;
    symmetric_pencil(
        &symmetric_triplets(a_matrix),
        Some(&symmetric_triplets(b_matrix)),
        n,
        k.unwrap_or(6),
        Target::parse(which.unwrap_or("LA"))?,
        &options.unwrap_or_default(),
    )
}

/// Enhanced generalized eigenvalue solver with additional features
///
/// This function provides an enhanced interface to generalized eigenvalue
/// computation with additional transformation modes and options.
///
/// # Arguments
///
/// * `a_matrix` - The A matrix (left-hand side)
/// * `b_matrix` - The B matrix (right-hand side)
/// * `k` - Number of eigenvalues to compute
/// * `which` - Which eigenvalues to compute
/// * `mode` - Transformation mode: "standard", "buckling", "cayley". With a shift,
///   `which` refers to the transformed eigenvalues, and "LM" are the ones closest
///   to it. "buckling" needs a positive definite A, the others a positive
///   definite B.
/// * `sigma` - Shift for shift and invert; "buckling" and "cayley" need one
/// * `options` - Additional solver options
///
/// # Returns
///
/// Enhanced generalized eigenvalue computation result
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::eigsh_generalized_enhanced;
/// use scirs2_sparse::sym_csr::SymCsrMatrix;
///
/// let a_data = vec![5.0, 1.0, 4.0];
/// let a_indptr = vec![0, 1, 3];
/// let a_indices = vec![0, 0, 1];
/// let amatrix = SymCsrMatrix::new(a_data, a_indptr, a_indices, (2, 2)).expect("Operation failed");
///
/// let b_data = vec![2.0, 0.5, 1.5];
/// let b_indptr = vec![0, 1, 3];
/// let b_indices = vec![0, 0, 1];
/// let bmatrix = SymCsrMatrix::new(b_data, b_indptr, b_indices, (2, 2)).expect("Operation failed");
///
/// let result = eigsh_generalized_enhanced(
///     &amatrix, &bmatrix, Some(2), None, Some("standard"), None, None
/// ).expect("Operation failed");
/// ```
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn eigsh_generalized_enhanced<T>(
    a_matrix: &SymCsrMatrix<T>,
    b_matrix: &SymCsrMatrix<T>,
    k: Option<usize>,
    which: Option<&str>,
    mode: Option<&str>,
    sigma: Option<T>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + scirs2_core::SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    let mode = mode.unwrap_or("standard");
    let Some(sigma) = sigma else {
        return match mode {
            "standard" | "normal" => eigsh_generalized(a_matrix, b_matrix, k, which, options),
            _ => Err(SparseError::ValueError(format!(
                "The mode '{mode}' needs a shift sigma"
            ))),
        };
    };
    transformed(
        a_matrix,
        b_matrix,
        Transform::parse(mode, sigma)?,
        k,
        which,
        options,
    )
}

/// Solve generalized eigenvalue problem using shift-invert transformation
#[allow(dead_code)]
pub fn eigsh_generalized_shift_invert<T>(
    a_matrix: &SymCsrMatrix<T>,
    b_matrix: &SymCsrMatrix<T>,
    sigma: T,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + scirs2_core::SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    transformed(
        a_matrix,
        b_matrix,
        Transform::ShiftInvert(sigma),
        k,
        which,
        options,
    )
}

fn transformed<T: Float + Debug + Copy + scirs2_core::SparseElement>(
    a_matrix: &SymCsrMatrix<T>,
    b_matrix: &SymCsrMatrix<T>,
    transform: Transform<T>,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>> {
    let n = pencil_order(a_matrix, b_matrix)?;
    shift_invert_pencil(
        &symmetric_triplets(a_matrix),
        Some(&symmetric_triplets(b_matrix)),
        n,
        transform,
        k.unwrap_or(6),
        Target::parse(which.unwrap_or("LM"))?,
        &options.unwrap_or_default(),
    )
}

/// The common order of two square matrices.
fn pencil_order<T: Float + Debug + Copy + scirs2_core::SparseElement>(
    a: &SymCsrMatrix<T>,
    b: &SymCsrMatrix<T>,
) -> SparseResult<usize> {
    let ((n_a, m_a), (n_b, m_b)) = (a.shape(), b.shape());
    if n_a != m_a || n_b != m_b {
        return Err(SparseError::ValueError(
            "Both matrices must be square for generalized eigenvalue problem".to_string(),
        ));
    }
    if n_a != n_b {
        return Err(SparseError::DimensionMismatch {
            expected: n_a,
            found: n_b,
        });
    }
    Ok(n_a)
}

/// Generalized eigenvalue problem solver configuration
#[derive(Debug, Clone)]
pub struct GeneralizedEigenSolverConfig {
    /// Number of eigenvalues to compute
    pub k: usize,
    /// Which eigenvalues to compute
    pub which: String,
    /// Transformation mode
    pub mode: String,
    /// Shift value for shift-invert modes
    pub sigma: Option<f64>,
    /// Whether to use enhanced solver
    pub enhanced: bool,
    /// Lanczos algorithm options
    pub lanczos_options: LanczosOptions,
}

impl Default for GeneralizedEigenSolverConfig {
    fn default() -> Self {
        Self {
            k: 6,
            which: "LA".to_string(),
            mode: "standard".to_string(),
            sigma: None,
            enhanced: false,
            lanczos_options: LanczosOptions::default(),
        }
    }
}

impl GeneralizedEigenSolverConfig {
    /// Create a new configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Set number of eigenvalues to compute
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Set which eigenvalues to compute
    pub fn with_which(mut self, which: &str) -> Self {
        self.which = which.to_string();
        self
    }

    /// Set transformation mode
    pub fn with_mode(mut self, mode: &str) -> Self {
        self.mode = mode.to_string();
        self
    }

    /// Set shift value
    pub fn with_sigma(mut self, sigma: f64) -> Self {
        self.sigma = Some(sigma);
        self
    }

    /// Enable enhanced solver
    pub fn with_enhanced(mut self, enhanced: bool) -> Self {
        self.enhanced = enhanced;
        self
    }

    /// Set Lanczos options
    pub fn with_lanczos_options(mut self, options: LanczosOptions) -> Self {
        self.lanczos_options = options;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym_csr::SymCsrMatrix;

    #[test]
    fn test_eigsh_generalized_basic() {
        // Create simple symmetric matrices A and B (lower triangular only)
        // Matrix A: [[2, 1], [1, 3]] stored as lower: [[2], [1, 3]]
        let a_data = vec![2.0, 1.0, 3.0];
        let a_indptr = vec![0, 1, 3];
        let a_indices = vec![0, 0, 1];
        let a_matrix =
            SymCsrMatrix::new(a_data, a_indptr, a_indices, (2, 2)).expect("Operation failed");

        // Matrix B: [[1, 0.5], [0.5, 2]] stored as lower: [[1], [0.5, 2]]
        let b_data = vec![1.0, 0.5, 2.0];
        let b_indptr = vec![0, 1, 3];
        let b_indices = vec![0, 0, 1];
        let b_matrix =
            SymCsrMatrix::new(b_data, b_indptr, b_indices, (2, 2)).expect("Operation failed");

        let result = eigsh_generalized(&a_matrix, &b_matrix, Some(1), None, None);

        // det(A - λB) = 1.75 λ² - 6 λ + 5
        let result = result.expect("Operation failed");
        assert!(result.converged);
        assert!((result.eigenvalues[0] - 2.0).abs() < 1e-14);
    }

    #[test]
    fn test_generalized_config() {
        let config = GeneralizedEigenSolverConfig::new()
            .with_k(5)
            .with_which("SA")
            .with_mode("buckling")
            .with_sigma(1.5)
            .with_enhanced(true);

        assert_eq!(config.k, 5);
        assert_eq!(config.which, "SA");
        assert_eq!(config.mode, "buckling");
        assert_eq!(config.sigma, Some(1.5));
        assert!(config.enhanced);
    }

    #[test]
    fn test_eigsh_generalized_enhanced() {
        // Matrix A: [[4, 1], [1, 2]] stored as lower: [[4], [1, 2]]
        let a_data = vec![4.0, 1.0, 2.0];
        let a_indptr = vec![0, 1, 3];
        let a_indices = vec![0, 0, 1];
        let a_matrix =
            SymCsrMatrix::new(a_data, a_indptr, a_indices, (2, 2)).expect("Operation failed");

        // Matrix B: [[2, 0.5], [0.5, 1]] stored as lower: [[2], [0.5, 1]]
        let b_data = vec![2.0, 0.5, 1.0];
        let b_indptr = vec![0, 1, 3];
        let b_indices = vec![0, 0, 1];
        let b_matrix =
            SymCsrMatrix::new(b_data, b_indptr, b_indices, (2, 2)).expect("Operation failed");

        let result = eigsh_generalized_enhanced(
            &a_matrix,
            &b_matrix,
            Some(1),
            Some("LA"),
            Some("standard"),
            None,
            None,
        );

        // A = 2 B
        let result = result.expect("Operation failed");
        assert!((result.eigenvalues[0] - 2.0).abs() < 1e-14);
    }
}
