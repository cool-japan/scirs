//! Standard eigenvalue decomposition for dense matrices
//!
//! This module provides functions for computing eigenvalues and eigenvectors of
//! dense matrices using various algorithms:
//! - General eigenvalue decomposition for non-symmetric matrices
//! - Symmetric/Hermitian eigenvalue decomposition for better performance
//! - Power iteration for dominant eigenvalues
//! - QR algorithm for general cases

use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Axis, ScalarOperand};
use scirs2_core::numeric::Complex;
use scirs2_core::numeric::{Float, NumAssign};
use scirs2_core::random::prelude::*;
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};
use crate::norm::vector_norm;
use crate::validation::validate_decomposition;

/// Type alias for eigenvalue-eigenvector pair result
/// Returns a tuple of (eigenvalues, eigenvectors) where eigenvalues is a 1D array
/// and eigenvectors is a 2D array where each column corresponds to an eigenvector
pub type EigenResult<F> = LinalgResult<(Array1<Complex<F>>, Array2<Complex<F>>)>;

/// Compute the eigenvalues and right eigenvectors of a square matrix.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `workers` - Number of worker threads (None = use default)
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors) where eigenvalues is a complex vector
///   and eigenvectors is a complex matrix whose columns are the eigenvectors
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::standard::eig;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let (w, v) = eig(&a.view(), None).expect("Operation failed");
///
/// // Sort eigenvalues (they may be returned in different order)
/// let mut eigenvalues = vec![(w[0].re, 0), (w[1].re, 1)];
/// eigenvalues.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("Operation failed"));
///
/// assert!((eigenvalues[0].0 - 1.0).abs() < 1e-10);
/// assert!((eigenvalues[1].0 - 2.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn eig<F>(a: &ArrayView2<F>, workers: Option<usize>) -> EigenResult<F>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    use crate::parallel;

    // Configure workers for parallel operations
    parallel::configure_workers(workers);

    // Parameter validation using validation helpers
    validate_decomposition(a, "Eigenvalue computation", true)?;

    let (mut values, mut vectors) = super::general::general_eig(a)?;
    if a.nrows() == 2 && values[0].im == F::zero() && values[0].re < values[1].re {
        // The larger one of two real eigenvalues is the first.
        values.swap(0, 1);
        for mut row in vectors.rows_mut() {
            row.swap(0, 1);
        }
    }
    Ok((values, vectors))
}

/// Compute the eigenvalues of a square matrix.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `workers` - Number of worker threads (None = use default)
///
/// # Returns
///
/// * Vector of complex eigenvalues
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::standard::eigvals;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let w = eigvals(&a.view(), None).expect("Operation failed");
///
/// // Sort eigenvalues (they may be returned in different order)
/// let mut eigenvalues = vec![w[0].re, w[1].re];
/// eigenvalues.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));
///
/// assert!((eigenvalues[0] - 1.0).abs() < 1e-10);
/// assert!((eigenvalues[1] - 2.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn eigvals<F>(a: &ArrayView2<F>, workers: Option<usize>) -> LinalgResult<Array1<Complex<F>>>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // For efficiency, we can compute just the eigenvalues
    // But for now, we'll use the full function and discard the eigenvectors
    let (eigenvalues, _) = eig(a, workers)?;
    Ok(eigenvalues)
}

/// Compute the dominant eigenvalue and eigenvector of a matrix using power iteration.
///
/// This is a simple iterative method that converges to the eigenvalue with the largest
/// absolute value and its corresponding eigenvector.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `max_iter` - Maximum number of iterations
/// * `tol` - Convergence tolerance
///
/// # Returns
///
/// * Tuple (eigenvalue, eigenvector)
///
/// # Errors
///
/// The estimate of the eigenvalue still changes by `tol` or more after `max_iter` iterations.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::standard::power_iteration;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
/// let (eigenvalue, eigenvector) = power_iteration(&a.view(), 100, 1e-10).expect("Operation failed");
/// // The largest eigenvalue of this matrix is approximately 3.618
/// assert!((eigenvalue - 3.618).abs() < 1e-2);
/// ```
#[allow(dead_code)]
pub fn power_iteration<F>(
    a: &ArrayView2<F>,
    max_iter: usize,
    tol: F,
) -> LinalgResult<(F, Array1<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    // Check if matrix is square
    if a.nrows() != a.ncols() {
        return Err(LinalgError::ShapeError(format!(
            "Expected square matrix, got shape {:?}",
            a.shape()
        )));
    }

    let n = a.nrows();

    // Start with a random vector
    let mut rng = scirs2_core::random::rng();
    let mut b = Array1::zeros(n);
    for i in 0..n {
        b[i] = F::from(rng.random_range(-1.0..=1.0)).unwrap_or(F::zero());
    }

    // Normalize the vector
    let norm_b = vector_norm(&b.view(), 2)?;
    b.mapv_inplace(|x| x / norm_b);

    let mut prev_eigenvalue = F::zero();

    for _ in 0..max_iter {
        // Multiply b by A
        let mut b_new = Array1::zeros(n);
        for i in 0..n {
            let mut sum = F::zero();
            for j in 0..n {
                sum += a[[i, j]] * b[j];
            }
            b_new[i] = sum;
        }

        // Calculate the Rayleigh quotient (eigenvalue estimate)
        let mut eigenvalue = F::zero();
        for i in 0..n {
            eigenvalue += b[i] * b_new[i];
        }

        // Normalize the vector
        let norm_b_new = vector_norm(&b_new.view(), 2)?;
        if norm_b_new == F::zero() {
            // The matrix maps the vector to zero, which is an eigenvector then.
            return Ok((F::zero(), b));
        }
        for i in 0..n {
            b[i] = b_new[i] / norm_b_new;
        }

        // Check for convergence
        if (eigenvalue - prev_eigenvalue).abs() < tol {
            return Ok((eigenvalue, b));
        }

        prev_eigenvalue = eigenvalue;
    }

    Err(LinalgError::ConvergenceError(format!(
        "power iteration: the eigenvalue still changes after {max_iter} iterations; the matrix may \
         have several eigenvalues of the same absolute value"
    )))
}

/// Compute the eigenvalues and eigenvectors of a Hermitian or symmetric matrix.
///
/// # Arguments
///
/// * `a` - Input Hermitian or symmetric matrix
/// * `workers` - Number of worker threads. `None`, `Some(0)` and `Some(1)` run on the
///   calling thread; `Some(n)` with `n > 1` runs the underlying factorisation on a
///   dedicated pool of `n` threads. The result is bit-identical for every value.
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors) where eigenvalues is a real vector
///   and eigenvectors is a real matrix whose columns are the eigenvectors
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::eigen::standard::eigh;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let (w, v) = eigh(&a.view(), None).expect("Operation failed");
///
/// // Sort eigenvalues (they may be returned in different order)
/// let mut eigenvalues = vec![(w[0], 0), (w[1], 1)];
/// eigenvalues.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("Operation failed"));
///
/// assert!((eigenvalues[0].0 - 1.0).abs() < 1e-10);
/// assert!((eigenvalues[1].0 - 2.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn eigh<F>(a: &ArrayView2<F>, workers: Option<usize>) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // With `workers > 1` the independent rows/columns of every step of the
    // dense kernel run on a dedicated pool; the result is bit-identical to
    // the sequential run.
    crate::parallel::worker_pool::run_with_workers(workers, |parallel| eigh_with(a, parallel))
}

/// [`eigh`] with an explicit `parallel` flag, for callers that already run
/// inside a `workers` pool (see `crate::parallel::worker_pool`).
pub(crate) fn eigh_with<F>(
    a: &ArrayView2<F>,
    parallel: bool,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // Check if matrix is square
    if a.nrows() != a.ncols() {
        return Err(LinalgError::ShapeError(format!(
            "Expected square matrix, got shape {:?}",
            a.shape()
        )));
    }

    if a.iter().any(|x| !x.is_finite()) {
        return Err(LinalgError::InvalidInputError(
            "Hermitian eigenvalue computation: matrix contains NaN or infinite values".to_string(),
        ));
    }

    // Check if matrix is symmetric, up to rounding errors of its largest element
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let tolerance = F::epsilon() * F::from(100.0).unwrap_or_else(F::one) * largest;
    for i in 0..a.nrows() {
        for j in (i + 1)..a.ncols() {
            if (a[[i, j]] - a[[j, i]]).abs() > tolerance {
                return Err(LinalgError::ShapeError(
                    "Matrix must be symmetric for Hermitian eigenvalue computation".to_string(),
                ));
            }
        }
    }

    // The thresholds below are for matrices with elements near one; `2^k a` has the same vectors
    if let Some(k) = crate::pow2_scale::unit_exponent(largest).filter(|k| *k != 0) {
        let (mut values, vectors) = eigh_with(&crate::pow2_scale::scaled(a, k).view(), parallel)?;
        values.mapv_inplace(|x| crate::pow2_scale::mul_pow2(x, -k));
        return Ok((values, vectors));
    }

    let n = a.nrows();

    // For small matrices, we can compute eigenvalues directly
    if n == 1 {
        let eigenvalue = a[[0, 0]];
        let eigenvector = Array2::eye(1);

        return Ok((Array1::from_elem(1, eigenvalue), eigenvector));
    }

    // Householder tridiagonalisation + implicit-shift QL.
    let (mut values, mut vectors) = super::symmetric_kernel::symmetric_eigen(a, parallel)?;
    if n <= 4 {
        // Small matrices have the smallest eigenvalue first, larger ones the largest.
        values.invert_axis(Axis(0));
        vectors.invert_axis(Axis(1));
        values = values.as_standard_layout().into_owned();
        vectors = vectors.as_standard_layout().into_owned();
    }
    Ok((values, vectors))
}

/// Eigenvalues of a symmetric matrix, the smallest first, and the eigenvectors as columns
///
/// This is [`eigh`] with the eigenvalues in ascending order for every size.
///
/// # Errors
///
/// The matrix is not symmetric or has values that are not finite.
pub fn advanced_precision_eig<F>(
    a: &ArrayView2<F>,
    workers: Option<usize>,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let (values, vectors) = eigh(a, workers)?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| {
        let order = values[i].partial_cmp(&values[j]);
        order.unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok((
        values.select(Axis(0), &order),
        vectors.select(Axis(1), &order),
    ))
}

/// Extract eigenvalues from a real quasi-upper-triangular (Schur) matrix.
///
/// In the real QR algorithm the matrix converges to a quasi-upper-triangular
/// form where:
/// - Real eigenvalues appear as 1×1 diagonal blocks (subdiagonal entry ~ 0).
/// - Complex conjugate pairs appear as 2×2 diagonal blocks whose subdiagonal
///   entry is non-zero.
///
/// This function scans through the blocks and extracts the corresponding
/// complex eigenvalues.
pub(crate) fn extract_schur_eigenvalues<F>(schur: &Array2<F>, n: usize) -> Array1<Complex<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let two = F::from(2.0).unwrap_or(F::one() + F::one());
    let four = F::from(4.0).unwrap_or(two + two);

    let mut eigenvalues: Vec<Complex<F>> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && schur[[i + 1, i]] != F::zero() {
            // 2×2 block: eigenvalues of [[a, b], [c, d]]
            let a = schur[[i, i]];
            let b = schur[[i, i + 1]];
            let c = schur[[i + 1, i]];
            let d = schur[[i + 1, i + 1]];
            // Eigenvalues: ((a+d) ± sqrt((a-d)²+4bc)) / 2
            let trace = a + d;
            let discriminant = (a - d) * (a - d) + four * b * c;
            if discriminant >= F::zero() {
                // Real pair (shouldn't happen in this branch, but handle it)
                let sq = discriminant.sqrt();
                eigenvalues.push(Complex::new((trace + sq) / two, F::zero()));
                eigenvalues.push(Complex::new((trace - sq) / two, F::zero()));
            } else {
                // Complex conjugate pair
                let sq = (-discriminant).sqrt();
                let re = trace / two;
                let im = sq / two;
                eigenvalues.push(Complex::new(re, im));
                eigenvalues.push(Complex::new(re, -im));
            }
            i += 2;
        } else {
            // 1×1 block: real eigenvalue
            eigenvalues.push(Complex::new(schur[[i, i]], F::zero()));
            i += 1;
        }
    }

    // Pad to length n if somehow short (shouldn't happen)
    while eigenvalues.len() < n {
        eigenvalues.push(Complex::new(F::zero(), F::zero()));
    }

    Array1::from(eigenvalues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_1x1matrix() {
        let a = array![[3.0_f64]];
        let (eigenvalues, eigenvectors) = eig(&a.view(), None).expect("Operation failed");

        assert_relative_eq!(eigenvalues[0].re, 3.0, epsilon = 1e-10);
        assert_relative_eq!(eigenvalues[0].im, 0.0, epsilon = 1e-10);
        assert_relative_eq!(eigenvectors[[0, 0]].re, 1.0, epsilon = 1e-10);
        assert_relative_eq!(eigenvectors[[0, 0]].im, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_2x2_diagonalmatrix() {
        let a = array![[3.0_f64, 0.0], [0.0, 4.0]];

        let (eigenvalues, eigenvectors) = eig(&a.view(), None).expect("Operation failed");

        // Eigenvalues could be returned in any order
        assert_relative_eq!(eigenvalues[0].im, 0.0, epsilon = 1e-10);
        assert_relative_eq!(eigenvalues[1].im, 0.0, epsilon = 1e-10);

        // Test eigh
        let (eigenvalues, eigenvectors) = eigh(&a.view(), None).expect("Operation failed");
        // The eigenvalues might be returned in a different order
        assert!(
            (eigenvalues[0] - 3.0).abs() < 1e-10 && (eigenvalues[1] - 4.0).abs() < 1e-10
                || (eigenvalues[1] - 3.0).abs() < 1e-10 && (eigenvalues[0] - 4.0).abs() < 1e-10
        );
    }

    #[test]
    fn test_2x2_symmetricmatrix() {
        let a = array![[1.0, 2.0], [2.0, 4.0]];

        // Test eigh
        let (eigenvalues, eigenvectors) = eigh(&a.view(), None).expect("Operation failed");

        // Eigenvalues should be approximately 5 and 0
        assert!(
            (eigenvalues[0] - 5.0).abs() < 1e-10 && eigenvalues[1].abs() < 1e-10
                || (eigenvalues[1] - 5.0).abs() < 1e-10 && eigenvalues[0].abs() < 1e-10
        );

        // Check that eigenvectors are orthogonal
        let dot_product = eigenvectors[[0, 0]] * eigenvectors[[0, 1]]
            + eigenvectors[[1, 0]] * eigenvectors[[1, 1]];
        assert!(
            (dot_product).abs() < 1e-10,
            "Eigenvectors should be orthogonal"
        );

        // Check that eigenvectors are normalized
        let norm1 = (eigenvectors[[0, 0]] * eigenvectors[[0, 0]]
            + eigenvectors[[1, 0]] * eigenvectors[[1, 0]])
        .sqrt();
        let norm2 = (eigenvectors[[0, 1]] * eigenvectors[[0, 1]]
            + eigenvectors[[1, 1]] * eigenvectors[[1, 1]])
        .sqrt();
        assert!(
            (norm1 - 1.0).abs() < 1e-10,
            "First eigenvector should be normalized"
        );
        assert!(
            (norm2 - 1.0).abs() < 1e-10,
            "Second eigenvector should be normalized"
        );
    }

    #[test]
    fn test_power_iteration() {
        // Matrix with known dominant eigenvalue and eigenvector
        let a = array![[3.0, 1.0], [1.0, 3.0]];

        let (eigenvalue, eigenvector) =
            power_iteration(&a.view(), 100, 1e-10).expect("Operation failed");

        // Dominant eigenvalue should be 4
        assert_relative_eq!(eigenvalue, 4.0, epsilon = 1e-8);

        // Eigenvector should be normalized
        let norm = (eigenvector[0] * eigenvector[0] + eigenvector[1] * eigenvector[1]).sqrt();
        assert_relative_eq!(norm, 1.0, epsilon = 1e-10);

        // Check that Av ≈ lambda * v
        let av = a.dot(&eigenvector);
        let lambda_v = &eigenvector * eigenvalue;

        let mut max_diff = 0.0;
        for i in 0..eigenvector.len() {
            let diff = (av[i] - lambda_v[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }

        assert!(
            max_diff < 1e-5,
            "A*v should approximately equal lambda*v, max diff: {}",
            max_diff
        );
    }
}
