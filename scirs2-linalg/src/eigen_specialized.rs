//! Specialized eigenvalue solvers for structured matrices
//!
//! This module provides optimized eigenvalue solvers for matrices with special structure,
//! including tridiagonal, banded, Toeplitz, and circulant matrices. These specialized
//! algorithms can be significantly faster than general-purpose eigenvalue solvers.

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign, One, Zero};
use std::iter::Sum;

// Compatibility wrapper functions for the compat module
/// Wrapper for banded matrix eigenvalues and eigenvectors (SciPy-style)
#[allow(dead_code)]
pub fn banded_eigh<F>(
    matrix: &ArrayView2<F>,
    bandwidth: usize,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (eigenvals, eigenvecs_opt) = banded_eigen(matrix, bandwidth, true)?;
    let eigenvecs = eigenvecs_opt.ok_or_else(|| {
        LinalgError::ComputationError("Failed to compute eigenvectors".to_string())
    })?;
    Ok((eigenvals, eigenvecs))
}

/// Wrapper for banded matrix eigenvalues only (SciPy-style)
#[allow(dead_code)]
pub fn banded_eigvalsh<F>(matrix: &ArrayView2<F>, bandwidth: usize) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (eigenvals, _) = banded_eigen(matrix, bandwidth, false)?;
    Ok(eigenvals)
}

/// Wrapper for tridiagonal matrix eigenvalues and eigenvectors (SciPy-style)
#[allow(dead_code)]
pub fn tridiagonal_eigh<F>(
    diagonal: &ArrayView1<F>,
    sub_diagonal: &ArrayView1<F>,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (eigenvals, eigenvecs_opt) = tridiagonal_eigen(diagonal, sub_diagonal, true)?;
    let eigenvecs = eigenvecs_opt.ok_or_else(|| {
        LinalgError::ComputationError("Failed to compute eigenvectors".to_string())
    })?;
    Ok((eigenvals, eigenvecs))
}

/// Wrapper for tridiagonal matrix eigenvalues only (SciPy-style)
#[allow(dead_code)]
pub fn tridiagonal_eigvalsh<F>(
    diagonal: &ArrayView1<F>,
    sub_diagonal: &ArrayView1<F>,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (eigenvals, _) = tridiagonal_eigen(diagonal, sub_diagonal, false)?;
    Ok(eigenvals)
}

/// Find the k largest eigenvalues and eigenvectors of a symmetric matrix
///
/// This is a wrapper around the partial_eigen function for compatibility.
///
/// # Arguments
///
/// * `matrix` - Symmetric matrix
/// * `k` - Number of largest eigenvalues to compute
/// * `max_iter`, `tol` - Without effect since 0.6.8
///
/// # Returns
///
/// * k largest eigenvalues and corresponding eigenvectors
#[allow(dead_code)]
pub fn largest_k_eigh<F>(
    matrix: &ArrayView2<F>,
    k: usize,
    max_iter: usize,
    tol: F,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    if k == 0 {
        let n = matrix.nrows();
        return Ok((Array1::zeros(0), Array2::zeros((n, 0))));
    }

    partial_eigen(matrix, k, "largest", Some(max_iter), Some(tol))
}

/// Find the k smallest eigenvalues and eigenvectors of a symmetric matrix
///
/// This is a wrapper around the partial_eigen function for compatibility.
///
/// # Arguments
///
/// * `matrix` - Symmetric matrix
/// * `k` - Number of smallest eigenvalues to compute
/// * `max_iter`, `tol` - Without effect since 0.6.8
///
/// # Returns
///
/// * k smallest eigenvalues and corresponding eigenvectors
#[allow(dead_code)]
pub fn smallest_k_eigh<F>(
    matrix: &ArrayView2<F>,
    k: usize,
    max_iter: usize,
    tol: F,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    if k == 0 {
        let n = matrix.nrows();
        return Ok((Array1::zeros(0), Array2::zeros((n, 0))));
    }

    partial_eigen(matrix, k, "smallest", Some(max_iter), Some(tol))
}

/// Eigenvalue solver for symmetric tridiagonal matrices
///
/// Uses the implicit QL algorithm with Givens rotations for O(n²) complexity.
/// This is much faster than general eigenvalue algorithms for tridiagonal matrices.
///
/// # Arguments
///
/// * `diagonal` - Main diagonal elements
/// * `sub_diagonal` - Sub-diagonal elements (length n-1)
/// * `compute_eigenvectors` - Whether to compute eigenvectors
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors) where eigenvectors is None if not computed
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen_specialized::tridiagonal_eigen;
///
/// let diagonal = array![4.0, 4.0, 4.0];
/// let sub_diagonal = array![1.0, 1.0];
/// let (eigenvals, eigenvecs) = tridiagonal_eigen(&diagonal.view(), &sub_diagonal.view(), true).expect("Operation failed");
/// assert_eq!(eigenvals.len(), 3);
/// ```
#[allow(dead_code)]
pub fn tridiagonal_eigen<F>(
    diagonal: &ArrayView1<F>,
    sub_diagonal: &ArrayView1<F>,
    compute_eigenvectors: bool,
) -> LinalgResult<(Array1<F>, Option<Array2<F>>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = diagonal.len();

    if sub_diagonal.len() != n.saturating_sub(1) {
        return Err(LinalgError::ShapeError(format!(
            "Sub-diagonal length {} must be n-1 = {}",
            sub_diagonal.len(),
            n.saturating_sub(1)
        )));
    }

    if n == 0 {
        return Ok((Array1::zeros(0), Some(Array2::zeros((0, 0)))));
    }

    if n == 1 {
        let eigenvals = Array1::from_elem(1, diagonal[0]);
        let eigenvecs = if compute_eigenvectors {
            Some(Array2::eye(1))
        } else {
            None
        };
        return Ok((eigenvals, eigenvecs));
    }

    // Copy data for in-place computation
    let mut d = diagonal.to_owned();
    let mut e = Array1::zeros(n);
    for i in 0..n - 1 {
        e[i] = sub_diagonal[i];
    }

    let mut z = if compute_eigenvectors {
        Some(Array2::eye(n))
    } else {
        None
    };

    // Implicit QL algorithm with shifts
    let eps = F::epsilon();
    let max_iter = 30 * n;
    let mut iter = 0;

    let mut l = 0;
    while l < n - 1 && iter < max_iter {
        iter += 1;

        // Find the largest m such that e[m] is negligible
        let mut m = l;
        while m < n - 1 {
            let tst = d[m].abs() + d[m + 1].abs();
            if e[m].abs() <= eps * tst {
                e[m] = F::zero();
                break;
            }
            m += 1;
        }

        if m == l {
            // Eigenvalue converged
            l += 1;
            continue;
        }

        // Choose shift (Wilkinson's shift)
        let mut g = (d[l + 1] - d[l]) / (F::from(2.0).expect("Operation failed") * e[l]);
        let mut r = (g * g + F::one()).sqrt();
        if g < F::zero() {
            r = -r;
        }
        g = d[m] - d[l] + e[l] / (g + r);

        // QL transformation
        let mut s = F::one();
        let mut c = F::one();
        let mut p = F::zero();
        let mut ended_early = false;

        for i in (l..m).rev() {
            let f = s * e[i];
            let b = c * e[i];

            r = (f * f + g * g).sqrt();
            e[i + 1] = r;

            if r == F::zero() {
                d[i + 1] -= p;
                e[m] = F::zero();
                ended_early = true;
                break;
            }

            s = f / r;
            c = g / r;
            g = d[i + 1] - p;
            r = (d[i] - g) * s + F::from(2.0).expect("Operation failed") * c * b;
            p = s * r;
            d[i + 1] = g + p;
            g = c * r - b;

            // Accumulate _eigenvectors if needed
            if let Some(ref mut z_mat) = z {
                for k in 0..n {
                    let temp = z_mat[[k, i + 1]];
                    z_mat[[k, i + 1]] = s * z_mat[[k, i]] + c * temp;
                    z_mat[[k, i]] = c * z_mat[[k, i]] - s * temp;
                }
            }
        }

        if ended_early {
            continue;
        }
        d[l] -= p;
        e[l] = g;
        e[m] = F::zero();
    }

    if iter >= max_iter {
        return Err(LinalgError::ConvergenceError(
            "Tridiagonal eigenvalue algorithm did not converge".to_string(),
        ));
    }

    // Sort eigenvalues and _eigenvectors in ascending order
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap_or(std::cmp::Ordering::Equal));

    let mut sorted_eigenvals = Array1::zeros(n);
    let sorted_eigenvecs = if compute_eigenvectors {
        let mut sorted_vecs = Array2::zeros((n, n));
        for (new_idx, &old_idx) in indices.iter().enumerate() {
            sorted_eigenvals[new_idx] = d[old_idx];
            if let Some(ref z_mat) = z {
                for row in 0..n {
                    sorted_vecs[[row, new_idx]] = z_mat[[row, old_idx]];
                }
            }
        }
        Some(sorted_vecs)
    } else {
        for (new_idx, &old_idx) in indices.iter().enumerate() {
            sorted_eigenvals[new_idx] = d[old_idx];
        }
        None
    };

    Ok((sorted_eigenvals, sorted_eigenvecs))
}

/// Eigenvalue solver for symmetric banded matrices
///
/// Elements outside of the band are not read. The eigenvalues ascend.
///
/// # Arguments
///
/// * `matrix` - Symmetric banded matrix (full storage)
/// * `bandwidth` - Number of super/sub-diagonals
/// * `compute_eigenvectors` - Whether to compute eigenvectors
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors)
#[allow(dead_code)]
pub fn banded_eigen<F>(
    matrix: &ArrayView2<F>,
    bandwidth: usize,
    compute_eigenvectors: bool,
) -> LinalgResult<(Array1<F>, Option<Array2<F>>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = matrix.nrows();

    if matrix.ncols() != n {
        return Err(LinalgError::ShapeError("Matrix must be square".to_string()));
    }

    if bandwidth >= n {
        // Use general eigenvalue solver for dense matrices
        return Err(LinalgError::InvalidInputError(
            "Bandwidth too large for banded algorithm".to_string(),
        ));
    }

    if bandwidth <= 1 {
        let (diagonal, sub_diagonal) = tridiagonal_part(matrix);
        return tridiagonal_eigen(&diagonal.view(), &sub_diagonal.view(), compute_eigenvectors);
    }

    let band = Array2::from_shape_fn((n, n), |(i, j)| {
        if i.abs_diff(j) <= bandwidth {
            matrix[[i, j]]
        } else {
            F::zero()
        }
    });
    let (values, vectors) = sorted_eigen(&band.view(), n, "smallest")?;
    Ok((values, compute_eigenvectors.then_some(vectors)))
}

/// Eigenvalue solver for circulant matrices
///
/// Uses the FFT-based approach where eigenvalues are the discrete Fourier transform
/// of the first column. This is an O(n log n) algorithm.
///
/// # Arguments
///
/// * `first_column` - First column of the circulant matrix
///
/// # Returns
///
/// * Complex eigenvalues of the circulant matrix
#[allow(dead_code)]
pub fn circulant_eigenvalues<F>(
    first_column: &ArrayView1<F>,
) -> LinalgResult<Array1<scirs2_core::numeric::Complex<F>>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = first_column.len();

    if n == 0 {
        return Ok(Array1::zeros(0));
    }

    // For circulant matrices, eigenvalues are DFT of the first _column
    // This is a simplified version - in practice you'd use an FFT library
    let mut eigenvals = Array1::zeros(n);

    for k in 0..n {
        let mut sum = scirs2_core::numeric::Complex::new(F::zero(), F::zero());
        for j in 0..n {
            let theta = F::from(-2.0 * std::f64::consts::PI).expect("Operation failed")
                * F::from(k).expect("Operation failed")
                * F::from(j).expect("Operation failed")
                / F::from(n).expect("Operation failed");
            let complex_exp = scirs2_core::numeric::Complex::new(theta.cos(), theta.sin());
            sum += scirs2_core::numeric::Complex::new(first_column[j], F::zero()) * complex_exp;
        }
        eigenvals[k] = sum;
    }

    Ok(eigenvals)
}

/// Find the k largest (or smallest) eigenvalues using partial eigenvalue computation
///
/// They are taken from the full decomposition, so that repeated and close eigenvalues are complete.
///
/// # Arguments
///
/// * `matrix` - Symmetric matrix
/// * `k` - Number of eigenvalues to compute
/// * `which` - "largest" or "smallest" eigenvalues
/// * `max_iter`, `tol` - Without effect since 0.6.8
///
/// # Returns
///
/// * k eigenvalues and corresponding eigenvectors
#[allow(dead_code)]
pub fn partial_eigen<F>(
    matrix: &ArrayView2<F>,
    k: usize,
    which: &str,
    max_iter: Option<usize>,
    tol: Option<F>,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = matrix.nrows();

    if matrix.ncols() != n {
        return Err(LinalgError::ShapeError("Matrix must be square".to_string()));
    }

    // Check if matrix is symmetric
    let largest = matrix.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let allowed = largest * F::epsilon() * F::from(1000.0).unwrap_or_else(F::one);
    for i in 0..n {
        for j in (i + 1)..n {
            if (matrix[[i, j]] - matrix[[j, i]]).abs() > allowed {
                return Err(LinalgError::ShapeError(
                    "Matrix must be symmetric for partial eigenvalue computation".to_string(),
                ));
            }
        }
    }

    if k > n {
        return Err(LinalgError::InvalidInputError(
            "k must be less than or equal to matrix dimension".to_string(),
        ));
    }

    let _ = (max_iter, tol); // the full decomposition needs neither
    sorted_eigen(matrix, k, which)
}

/// The diagonal and the elements below it
fn tridiagonal_part<F: Float>(matrix: &ArrayView2<F>) -> (Array1<F>, Array1<F>) {
    let n = matrix.nrows();
    let below = (1..n).map(|i| matrix[[i, i - 1]]).collect();
    (matrix.diag().to_owned(), below)
}

/// The first `k` eigenvalues of a symmetric matrix with their vectors, from the `largest` or from
/// the `smallest` on.
fn sorted_eigen<F>(
    matrix: &ArrayView2<F>,
    k: usize,
    which: &str,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = matrix.nrows();
    let from_the_smallest = match which {
        "largest" => false,
        "smallest" => true,
        _ => {
            return Err(LinalgError::InvalidInputError(
                "which must be 'largest' or 'smallest'".to_string(),
            ))
        }
    };
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }
    let (values, vectors) = crate::eigen::symmetric_kernel::symmetric_eigen(matrix, false)?;
    let order: Vec<usize> = if from_the_smallest {
        (n - k..n).rev().collect()
    } else {
        (0..k).collect()
    };
    Ok((
        values.select(Axis(0), &order),
        vectors.select(Axis(1), &order),
    ))
}

// Sub-modules providing additional specialized eigenvalue solvers
pub mod banded;
pub mod sparse;
pub mod symmetric;
pub mod tridiagonal;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_tridiagonal_eigen_simple() {
        let diagonal = array![2.0, 2.0, 2.0];
        let sub_diagonal = array![1.0, 1.0];

        let (eigenvals, eigenvecs) =
            tridiagonal_eigen(&diagonal.view(), &sub_diagonal.view(), true)
                .expect("Operation failed");

        assert_eq!(eigenvals.len(), 3);
        assert!(eigenvals.iter().all(|&x| x.is_finite()));

        if let Some(vecs) = eigenvecs {
            assert_eq!(vecs.dim(), (3, 3));
        }
    }

    #[test]
    fn test_tridiagonal_eigen_diagonal() {
        // Test diagonal matrix (sub_diagonal = 0)
        let diagonal = array![1.0, 2.0, 3.0];
        let sub_diagonal = array![0.0, 0.0];

        let (eigenvals, _) = tridiagonal_eigen(&diagonal.view(), &sub_diagonal.view(), false)
            .expect("Operation failed");

        assert_abs_diff_eq!(eigenvals[0], 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(eigenvals[1], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(eigenvals[2], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_circulant_eigenvalues() {
        let first_col = array![1.0, 2.0, 3.0];
        let eigenvals = circulant_eigenvalues(&first_col.view()).expect("Operation failed");

        assert_eq!(eigenvals.len(), 3);
        assert!(eigenvals.iter().all(|x| x.norm().is_finite()));

        // First eigenvalue should be the sum of the first column (for circulant matrices)
        assert_abs_diff_eq!(eigenvals[0].re, 6.0, epsilon = 1e-10);
        assert_abs_diff_eq!(eigenvals[0].im, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_partial_eigen() {
        let matrix = array![[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]];

        let (eigenvals, eigenvecs) =
            partial_eigen(&matrix.view(), 2, "largest", None, None).expect("Operation failed");

        assert_eq!(eigenvals.len(), 2);
        assert_eq!(eigenvecs.dim(), (3, 2));
        assert!(eigenvals.iter().all(|&x| x.is_finite()));
        assert!(eigenvecs.iter().all(|&x| x.is_finite()));
    }
}
