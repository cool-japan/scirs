//! Eigenvalue solvers for large sparse matrices
//!
//! This module provides specialized solvers for large sparse matrices where we might
//! only need a few eigenvalues/eigenvectors, not the full spectrum.

use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use scirs2_core::random::{self, Rng, RngExt};
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};
use crate::norm::vector_norm;

/// Compute the k largest eigenvalues and eigenvectors of a symmetric matrix.
///
/// They are taken from the full decomposition.
///
/// # Arguments
///
/// * `a` - Symmetric matrix
/// * `k` - Number of eigenvalues/eigenvectors to compute
/// * `max_iter`, `tol` - Without effect since 0.6.8
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors) where eigenvalues is a vector of length k
///   and eigenvectors is a matrix with k columns
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::largest_k_eigh;
///
/// let a = array![[4.0_f64, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
/// let (eigenvalues, eigenvectors) = largest_k_eigh(&a.view(), 2, 100, 1e-10).expect("Operation failed");
///
/// // The two largest eigenvalues should be approximately 4.618 and 2.382
/// assert!((eigenvalues[0] - 4.618).abs() < 1e-1);
/// assert!((eigenvalues[1] - 2.382).abs() < 1e-1);
/// ```
#[allow(dead_code)]
pub fn largest_k_eigh<F>(
    a: &ArrayView2<F>,
    k: usize,
    max_iter: usize,
    tol: F,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    super::largest_k_eigh(a, k, max_iter, tol)
}

/// Compute the k smallest eigenvalues and eigenvectors of a symmetric matrix.
///
/// They are taken from the full decomposition.
///
/// # Arguments
///
/// * `a` - Symmetric matrix
/// * `k` - Number of eigenvalues/eigenvectors to compute
/// * `max_iter`, `tol` - Without effect since 0.6.8
///
/// # Returns
///
/// * Tuple (eigenvalues, eigenvectors) where eigenvalues is a vector of length k
///   and eigenvectors is a matrix with k columns
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::smallest_k_eigh;
///
/// let a = array![[4.0_f64, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
/// let (eigenvalues, eigenvectors) = smallest_k_eigh(&a.view(), 2, 100, 1e-10).expect("Operation failed");
///
/// // The two smallest eigenvalues should be approximately 2.0 and 2.382
/// assert!((eigenvalues[0] - 2.0).abs() < 1e-1);
/// assert!((eigenvalues[1] - 2.382).abs() < 1e-1);
/// ```
#[allow(dead_code)]
pub fn smallest_k_eigh<F>(
    a: &ArrayView2<F>,
    k: usize,
    max_iter: usize,
    tol: F,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    super::smallest_k_eigh(a, k, max_iter, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_largest_k_eigh_simple() {
        let a = array![[2.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]];
        let (eigenvalues, eigenvectors) =
            largest_k_eigh(&a.view(), 2, 100, 1e-10).expect("Operation failed");

        // The two largest eigenvalues should be 3.0 and 2.0
        assert_relative_eq!(eigenvalues[0], 3.0, epsilon = 1e-8);
        assert_relative_eq!(eigenvalues[1], 2.0, epsilon = 1e-8);

        // Check that eigenvectors are unit vectors aligned with the coordinate axes
        // First eigenvector should correspond to the largest eigenvalue (3.0) -> z-axis [0,0,±1]
        // Second eigenvector should correspond to the second largest eigenvalue (2.0) -> x-axis [±1,0,0]

        let first_is_z_axis = eigenvectors[[0, 0]].abs() < 1e-3
            && eigenvectors[[1, 0]].abs() < 1e-3
            && (eigenvectors[[2, 0]].abs() - 1.0).abs() < 1e-3;

        let second_is_x_axis = (eigenvectors[[0, 1]].abs() - 1.0).abs() < 1e-3
            && eigenvectors[[1, 1]].abs() < 1e-3
            && eigenvectors[[2, 1]].abs() < 1e-3;

        // Verify the eigenvalue-eigenvector correspondence
        assert!(
            first_is_z_axis,
            "First eigenvector (λ=3.0) should be along z-axis: [{}, {}, {}]",
            eigenvectors[[0, 0]],
            eigenvectors[[1, 0]],
            eigenvectors[[2, 0]]
        );
        assert!(
            second_is_x_axis,
            "Second eigenvector (λ=2.0) should be along x-axis: [{}, {}, {}]",
            eigenvectors[[0, 1]],
            eigenvectors[[1, 1]],
            eigenvectors[[2, 1]]
        );
    }

    #[test]
    fn test_smallest_k_eigh_simple() {
        let a = array![[2.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]];
        let (eigenvalues, eigenvectors) =
            smallest_k_eigh(&a.view(), 2, 100, 1e-10).expect("Operation failed");

        // The two smallest eigenvalues should be 1.0 and 2.0
        assert_relative_eq!(eigenvalues[0], 1.0, epsilon = 1e-8);
        assert_relative_eq!(eigenvalues[1], 2.0, epsilon = 1e-8);

        // Check that eigenvectors are unit vectors aligned with the coordinate axes
        // First eigenvector should correspond to the smallest eigenvalue (1.0) -> y-axis [0,±1,0]
        // Second eigenvector should correspond to the second smallest eigenvalue (2.0) -> x-axis [±1,0,0]

        let first_is_y_axis = eigenvectors[[0, 0]].abs() < 1e-3
            && (eigenvectors[[1, 0]].abs() - 1.0).abs() < 1e-3
            && eigenvectors[[2, 0]].abs() < 1e-3;

        let second_is_x_axis = (eigenvectors[[0, 1]].abs() - 1.0).abs() < 1e-3
            && eigenvectors[[1, 1]].abs() < 1e-3
            && eigenvectors[[2, 1]].abs() < 1e-3;

        // Verify the eigenvalue-eigenvector correspondence
        assert!(
            first_is_y_axis,
            "First eigenvector (λ=1.0) should be along y-axis: [{}, {}, {}]",
            eigenvectors[[0, 0]],
            eigenvectors[[1, 0]],
            eigenvectors[[2, 0]]
        );
        assert!(
            second_is_x_axis,
            "Second eigenvector (λ=2.0) should be along x-axis: [{}, {}, {}]",
            eigenvectors[[0, 1]],
            eigenvectors[[1, 1]],
            eigenvectors[[2, 1]]
        );
    }
}
