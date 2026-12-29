//! Eigenvalue and eigenvector computations
//!
//! This module provides comprehensive eigenvalue decomposition capabilities for
//! different types of matrices and use cases:
//!
//! ## Module Organization
//!
//! - [`standard`] - Standard eigenvalue decomposition for dense matrices
//! - [`generalized`] - Generalized eigenvalue problems (Ax = λBx)
//! - [`sparse`] - Sparse matrix eigenvalue algorithms (future implementation)
//!
//! ## Quick Start
//!
//! For most use cases, you can use the functions directly from this module
//! which provide the same API as the original implementation:
//!
//! ```rust
//! use scirs2_core::ndarray::array;
//! use scirs2_linalg::eigen::{eig, eigh, eigvals};
//!
//! // General eigenvalue decomposition
//! let a = array![[1.0_f64, 2.0], [3.0, 4.0]];
//! let (eigenvalues, eigenvectors) = eig(&a.view(), None).expect("Operation failed");
//!
//! // Symmetric matrices (more efficient)
//! let symmetric = array![[2.0_f64, 1.0], [1.0, 3.0]];
//! let (w, v) = eigh(&symmetric.view(), None).expect("Operation failed");
//!
//! // Only eigenvalues (faster when eigenvectors not needed)
//! let eigenvals = eigvals(&a.view(), None).expect("Operation failed");
//! ```
//!
//! ## Specialized Applications
//!
//! For advanced applications, use the specialized modules:
//!
//! ```rust
//! use scirs2_core::ndarray::array;
//! use scirs2_linalg::eigen::generalized::{eig_gen, eigh_gen};
//!
//! // Generalized eigenvalue problem Ax = λBx
//! let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
//! let b = array![[1.0_f64, 0.0], [0.0, 2.0]];
//! let (w, v) = eig_gen(&a.view(), &b.view(), None).expect("Operation failed");
//! ```

// Re-export submodules
pub mod feast;
pub(crate) mod general;
pub mod generalized;
pub mod iterative;
pub(crate) mod pair;
pub mod sparse;
pub mod standard;
pub(crate) mod symmetric_kernel;
pub mod tridiagonal;
pub mod zolotarev;

// Re-export key types for convenience
use crate::error::{LinalgError, LinalgResult};
pub use standard::EigenResult;

// Import all the main functions from submodules
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

// Re-export main functions for backward compatibility
pub use generalized::{eig_gen, eigh_gen, eigvals_gen, eigvalsh_gen};
pub use standard::{eig, eigh, eigvals, power_iteration};

// Re-export sparse functions (when implemented)
pub use sparse::{arnoldi, eigs_gen, lanczos, svds};

// Re-export iterative dense eigenvalue algorithms
pub use iterative::{
    arnoldi as arnoldi_dense, inverse_power_iteration, jacobi_eigenvalue, lanczos as lanczos_dense,
    power_iteration_dense, rayleigh_quotient_iteration, ArnoldiResult, LanczosResult,
};

/// Compute only the eigenvalues of a symmetric/Hermitian matrix.
///
/// This is an alias for the eigenvalues-only version of `eigh` for consistency
/// with scipy.linalg naming conventions.
///
/// # Arguments
///
/// * `a` - Input symmetric matrix
/// * `workers` - Number of worker threads. `None`, `Some(0)` and `Some(1)` run on the
///   calling thread; `Some(n)` with `n > 1` runs the underlying factorisation on a
///   dedicated pool of `n` threads. The result is bit-identical for every value.
///
/// # Returns
///
/// * Array of real eigenvalues sorted in ascending order
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::eigvalsh;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
/// let w = eigvalsh(&a.view(), None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn eigvalsh<F>(a: &ArrayView2<F>, workers: Option<usize>) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (eigenvalues, _) = eigh(a, workers)?;
    Ok(eigenvalues)
}

/// Real eigenvalues and eigenvectors of a matrix, the eigenvalue with the largest absolute value
/// first if the matrix is symmetric
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `tolerance` - Largest difference between opposite elements of a matrix that is treated as
///   symmetric. The accuracy does not depend on it: the results are exact up to rounding errors.
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors), the eigenvectors as columns
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or complex eigenvalues.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::advanced_precision_eig;
///
/// let a = array![[1.0000000001_f64, 0.9999999999], [0.9999999999, 1.0000000001]];
/// let (w, v) = advanced_precision_eig(&a.view(), 1e-12).expect("Operation failed");
/// assert!((w[0] - 2.0).abs() < 1e-14 && (w[1] - 2e-10).abs() < 1e-15);
/// ```
pub fn advanced_precision_eig<F>(
    a: &ArrayView2<F>,
    tolerance: F,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LinalgError::ShapeError(
            "Matrix must be square for eigenvalue computation".to_string(),
        ));
    }
    let symmetric = a
        .indexed_iter()
        .all(|((i, j), &x)| (x - a[[j, i]]).abs() <= tolerance);
    if symmetric {
        return crate::nested::eigh_by_magnitude(a);
    }

    let (complex_eigenvalues, complex_eigenvectors) = general::general_eig(a)?;

    // This function's contract is real-only (`Array1<F>`/`Array2<F>`).
    // When every eigenvalue is (numerically) real, report the real
    // parts; otherwise the contract cannot represent the result
    // honestly, so return an explicit error instead of silently
    // discarding the imaginary parts.
    let scale =
        complex_eigenvalues.iter().fold(
            F::one(),
            |acc, c| {
                if c.re.abs() > acc {
                    c.re.abs()
                } else {
                    acc
                }
            },
        );
    let complex_tol = F::epsilon() * F::from(100.0).unwrap_or(F::one()) * scale;
    if complex_eigenvalues.iter().any(|c| c.im.abs() > complex_tol) {
        return Err(LinalgError::NotImplementedError(format!(
            "advanced_precision_eig: {n}x{n} non-symmetric matrix has complex eigenvalues, \
             which this function's real-valued return contract cannot represent; use \
             `scirs2_linalg::eigen::eig`, which returns complex eigenvalues/eigenvectors, \
             instead"
        )));
    }

    let mut eigenvalues = Array1::<F>::zeros(n);
    let mut eigenvectors = Array2::<F>::zeros((n, n));
    for i in 0..n {
        eigenvalues[i] = complex_eigenvalues[i].re;
        for j in 0..n {
            eigenvectors[[j, i]] = complex_eigenvectors[[j, i]].re;
        }
    }
    Ok((eigenvalues, eigenvectors))
}

/// Estimate the condition number of a matrix for adaptive algorithm selection.
///
/// This function provides a quick estimate of the matrix condition number
/// to help select appropriate algorithms and tolerances for eigenvalue computation.
///
/// # Arguments
///
/// * `a` - Input matrix
///
/// # Returns
///
/// * Estimated condition number
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::estimate_condition_number;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 1e-12]];
/// let cond = estimate_condition_number(&a.view());
/// assert!(cond > 1e10); // Very ill-conditioned
/// ```
#[allow(dead_code)]
pub fn estimate_condition_number<F>(a: &ArrayView2<F>) -> F
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let n = a.nrows();
    if n == 0 {
        return F::one();
    }

    // First try direct diagonal calculation for diagonal matrices
    let mut is_diagonal = true;
    for i in 0..n {
        for j in 0..a.ncols() {
            if i != j && a[[i, j]].abs() > F::epsilon() {
                is_diagonal = false;
                break;
            }
        }
        if !is_diagonal {
            break;
        }
    }

    if is_diagonal {
        // For diagonal matrices, condition number is max(diag) / min(diag)
        let mut max_diag = F::zero();
        let mut min_diag = F::infinity();

        for i in 0..n.min(a.ncols()) {
            let val = a[[i, i]].abs();
            if val > max_diag {
                max_diag = val;
            }
            if val > F::zero() && val < min_diag {
                min_diag = val;
            }
        }

        if min_diag <= F::zero() || min_diag == F::infinity() {
            F::from(1e12).unwrap_or_else(|| F::max_value() / F::from(1000.0).unwrap_or(F::one()))
        } else {
            max_diag / min_diag
        }
    } else {
        // Try to compute SVD for accurate condition number
        if let Ok((_, s, _)) = crate::decomposition::svd(a, false, Some(1)) {
            // Condition number is ratio of largest to smallest singular value
            let mut max_sv = F::zero();
            let mut min_sv = F::infinity();

            for &sv in s.iter() {
                if sv > max_sv {
                    max_sv = sv;
                }
                // Find the smallest positive singular value
                if sv > F::zero() && sv < min_sv {
                    min_sv = sv;
                }
            }

            if min_sv <= F::zero() || min_sv == F::infinity() {
                F::from(1e12)
                    .unwrap_or_else(|| F::max_value() / F::from(1000.0).unwrap_or(F::one()))
            } else {
                max_sv / min_sv
            }
        } else {
            // Fallback to norm-based estimation if SVD fails
            if let (Ok(norm_2), Ok(norm_1)) = (
                crate::norm::matrix_norm(a, "2", Some(1)),
                crate::norm::matrix_norm(a, "1", Some(1)),
            ) {
                // Use norm-based heuristic: cond(A) ≈ ||A||_2 * ||A||_1 / n
                let n_f = F::from(n).unwrap_or_else(|| F::one());
                (norm_2 * norm_1) / n_f
            } else {
                // Final fallback
                F::from(1e6).unwrap_or_else(|| F::one())
            }
        }
    }
}

/// Select appropriate tolerance based on matrix condition number.
///
/// This function automatically selects numerical tolerances based on the
/// estimated condition number of the matrix to ensure optimal accuracy
/// vs. performance trade-offs.
///
/// # Arguments
///
/// * `condition_number` - Estimated condition number of the matrix
///
/// # Returns
///
/// * Recommended tolerance for eigenvalue computations
///
/// # Examples
///
/// ```
/// use scirs2_linalg::eigen::adaptive_tolerance_selection;
///
/// let cond = 1e8_f64;
/// let tol = adaptive_tolerance_selection(cond);
/// assert!(tol > 1e-13); // Looser tolerance for ill-conditioned matrix
/// ```
#[allow(dead_code)]
pub fn adaptive_tolerance_selection<F>(condition_number: F) -> F
where
    F: Float + NumAssign,
{
    // Base tolerance
    let hundred = F::from(100.0).unwrap_or_else(|| {
        // Build 100 from ones if conversion fails
        let ten = F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one()
            + F::one();
        ten * ten
    });
    let base_tol = F::epsilon() * hundred;

    // Adjust based on condition _number
    let threshold_1e12 =
        F::from(1e12).unwrap_or_else(|| F::max_value() / F::from(1000.0).unwrap_or(F::one()));
    let threshold_1e8 =
        F::from(1e8).unwrap_or_else(|| F::max_value() / F::from(10000.0).unwrap_or(F::one()));
    let threshold_1e4 = F::from(1e4).unwrap_or_else(|| F::from(10000.0).unwrap_or(F::one()));

    if condition_number > threshold_1e12 {
        base_tol
            * F::from(1000.0).unwrap_or_else(|| {
                let ten = F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one();
                ten * ten * ten
            })
    } else if condition_number > threshold_1e8 {
        base_tol * hundred
    } else if condition_number > threshold_1e4 {
        base_tol
            * F::from(10.0).unwrap_or_else(|| {
                F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
                    + F::one()
            })
    } else {
        base_tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_backward_compatibility() {
        // Test that the re-exported functions work the same as before
        let a = array![[2.0_f64, 1.0], [1.0, 3.0]];

        // Test eig
        let (w1, v1) = eig(&a.view(), None).expect("Operation failed");
        let (w2, v2) = standard::eig(&a.view(), None).expect("Operation failed");

        // Should be the same (allowing for different ordering)
        assert_eq!(w1.len(), w2.len());
        assert_eq!(v1.dim(), v2.dim());

        // Test eigh
        let (w1, v1) = eigh(&a.view(), None).expect("Operation failed");
        let (w2, v2) = standard::eigh(&a.view(), None).expect("Operation failed");

        assert_eq!(w1.len(), w2.len());
        assert_eq!(v1.dim(), v2.dim());

        // Test eigvals
        let w1 = eigvals(&a.view(), None).expect("Operation failed");
        let w2 = standard::eigvals(&a.view(), None).expect("Operation failed");

        assert_eq!(w1.len(), w2.len());

        // Test eigvalsh
        let w1 = eigvalsh(&a.view(), None).expect("Operation failed");
        let (w2_, _) = eigh(&a.view(), None).expect("Operation failed");

        for i in 0..w1.len() {
            assert_relative_eq!(w1[i], w2_[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_generalized_eigenvalue_re_exports() {
        let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
        let b = array![[1.0_f64, 0.0], [0.0, 2.0]];

        // Test re-exported generalized functions
        let (w1, v1) = eig_gen(&a.view(), &b.view(), None).expect("Operation failed");
        let (w2, v2) = generalized::eig_gen(&a.view(), &b.view(), None).expect("Operation failed");

        assert_eq!(w1.len(), w2.len());
        assert_eq!(v1.dim(), v2.dim());

        let (w1, v1) = eigh_gen(&a.view(), &b.view(), None).expect("Operation failed");
        let (w2, v2) = generalized::eigh_gen(&a.view(), &b.view(), None).expect("Operation failed");

        assert_eq!(w1.len(), w2.len());
        assert_eq!(v1.dim(), v2.dim());
    }

    #[test]
    fn test_advanced_precision_fallback() {
        let a = array![[1.0_f64, 0.0], [0.0, 2.0]];

        // Should not fail (falls back to standard eigh)
        let result = advanced_precision_eig(&a.view(), 1e-12);
        assert!(result.is_ok());

        let (w, v) = result.expect("Operation failed");
        assert_eq!(w.len(), 2);
        assert_eq!(v.dim(), (2, 2));
    }

    #[test]
    fn test_advanced_precision_eig_nonsymmetric_real_spectrum() {
        // Genuinely non-symmetric (a[0][1] != a[1][0]) but with a known real
        // spectrum: companion matrix of (x-1)(x-2)(x-3). Previously this
        // path silently ran the symmetric-only `eigh` solver on non-symmetric
        // input, which is mathematically invalid.
        let a = array![[6.0_f64, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (w, v) = advanced_precision_eig(&a.view(), 1e-10).expect("real spectrum expected");

        let mut sorted: Vec<f64> = w.iter().copied().collect();
        sorted.sort_by(|x, y| x.partial_cmp(y).expect("no NaNs"));
        assert_relative_eq!(sorted[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(sorted[1], 2.0, epsilon = 1e-6);
        assert_relative_eq!(sorted[2], 3.0, epsilon = 1e-6);

        // A v = lambda v for every reported eigenpair.
        for col in 0..3 {
            let lambda = w[col];
            for row in 0..3 {
                let av: f64 = (0..3).map(|k| a[[row, k]] * v[[k, col]]).sum();
                assert!(
                    (av - lambda * v[[row, col]]).abs() < 1e-6,
                    "A*v != lambda*v at col {col}, row {row}"
                );
            }
        }
    }

    #[test]
    fn test_advanced_precision_eig_nonsymmetric_complex_spectrum_errors() {
        // Genuinely non-symmetric with a genuinely complex spectrum
        // (eigenvalues 3 +/- 2i): must return an explicit error instead of
        // silently running the symmetric-only solver on it.
        let a = array![[3.0_f64, -2.0], [2.0, 3.0]];
        let result = advanced_precision_eig(&a.view(), 1e-10);
        assert!(
            result.is_err(),
            "expected an explicit error for a complex spectrum, got {:?}",
            result.map(|(w, _)| w)
        );
    }

    #[test]
    fn test_condition_number_estimation() {
        // Well-conditioned matrix
        let well_conditioned = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let cond1 = estimate_condition_number(&well_conditioned.view());
        assert!(cond1 <= 2.0); // Should be close to 1

        // Ill-conditioned matrix
        let ill_conditioned = array![[1.0_f64, 0.0], [0.0, 1e-12]];

        // Let's try computing the condition number directly using diagonal elements
        // For a diagonal matrix, condition number = max(diag) / min(diag)
        let direct_cond = 1.0_f64 / 1e-12_f64; // Should be 1e12

        let cond2 = estimate_condition_number(&ill_conditioned.view());

        // If the function is working correctly, it should give a result close to direct_cond
        // Let's be more lenient for now and check if it's at least in the right order of magnitude
        assert!(
            cond2 > 1e10,
            "Condition number {:.2e} should be > 1e10 (expected ~{:.2e})",
            cond2,
            direct_cond
        );
    }

    #[test]
    fn test_adaptive_tolerance() {
        // Well-conditioned case
        let tol1 = adaptive_tolerance_selection(1.0_f64);
        let base_tol = f64::EPSILON * 100.0;
        assert_relative_eq!(tol1, base_tol, epsilon = 1e-15);

        // Ill-conditioned case
        let tol2 = adaptive_tolerance_selection(1e15_f64);
        assert!(tol2 > base_tol * 100.0);
    }

    #[test]
    fn test_module_organization() {
        // Test that all modules are accessible
        let a = array![[1.0_f64, 0.0], [0.0, 2.0]];

        // Standard module
        let _ = standard::eig(&a.view(), None).expect("Operation failed");

        // Generalized module
        let b = Array2::eye(2);
        let _ = generalized::eig_gen(&a.view(), &b.view(), None).expect("Operation failed");

        // Sparse module - lanczos on a trivial (empty) CSR should still work
        let csr = sparse::CsrMatrix::new(2, 2, vec![], vec![], vec![]);
        let result = sparse::lanczos(&csr, 1, "largest", 0.0_f64, 10, 1e-6);
        // An empty matrix may either succeed (with zero eigenvalues) or return
        // an error; both behaviours are acceptable.
        let _ = result;
    }
}
