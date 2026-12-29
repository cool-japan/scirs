//! Matrix exponential computation for sparse matrices
//!
//! The exponential of a sparse matrix is dense as a rule: every element of the inverse of the
//! denominator of a Padé approximant is different from zero. It is therefore computed as a dense
//! matrix, see [`scirs2_core::numeric::matrix_functions`]. For large matrices use
//! [`expm_multiply`](super::expm_multiply), which needs products with vectors only.

use crate::csr::CsrMatrix;
use crate::error::{SparseError, SparseResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::matrix_functions::{self, map_real};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::iter::Sum;

/// Compute the matrix exponential using scaling and squaring with Padé approximation
///
/// This function computes exp(A) for a sparse matrix A. Memory and time are those of a dense
/// matrix.
///
/// # Arguments
///
/// * `a` - The sparse matrix A (must be square)
///
/// # Returns
///
/// The matrix exponential exp(A) as a sparse matrix
///
/// # Errors
///
/// If the matrix is not square or not finite.
#[allow(dead_code)]
pub fn expm<F>(a: &CsrMatrix<F>) -> SparseResult<CsrMatrix<F>>
where
    F: Float + NumAssign + Sum + SparseElement + 'static + std::fmt::Debug,
{
    let (rows, cols) = a.shape();
    if rows != cols {
        return Err(SparseError::ValueError(
            "Matrix must be square for expm".to_string(),
        ));
    }
    let mut dense = Array2::<F>::zeros((rows, cols));
    for row in 0..rows {
        for k in a.indptr[row]..a.indptr[row + 1] {
            dense[[row, a.indices[k]]] += a.data[k];
        }
    }
    let e = map_real(&dense.view(), matrix_functions::expm)
        .map_err(|e| SparseError::ComputationError(e.to_string()))?;
    let (mut i, mut j, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for ((row, col), x) in e.indexed_iter() {
        if *x != F::sparse_zero() {
            i.push(row);
            j.push(col);
            values.push(*x);
        }
    }
    CsrMatrix::new(values, i, j, (rows, cols))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_expm_identity() {
        // exp(0) = I
        let n = 3;
        let zero_matrix = CsrMatrix::<f64>::empty((n, n));
        let exp_zero = expm(&zero_matrix).expect("Operation failed");

        // Check that exp(0) is identity
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                let actual = exp_zero.get(i, j);
                assert_relative_eq!(actual, expected, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_expm_diagonal() {
        // For diagonal matrix D, exp(D) is diagonal with exp(d_ii) on diagonal
        let n = 3;
        let diag_values = [0.5, 1.0, 2.0];
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();

        for (i, &val) in diag_values.iter().enumerate() {
            rows.push(i);
            cols.push(i);
            values.push(val);
        }

        let diag_matrix = CsrMatrix::new(values, rows, cols, (n, n)).expect("Operation failed");
        let exp_diag = expm(&diag_matrix).expect("Operation failed");

        // Check diagonal values with high precision
        for (i, &val) in diag_values.iter().enumerate() {
            let expected = val.exp();
            let actual = exp_diag.get(i, i);
            assert_relative_eq!(actual, expected, epsilon = 1e-10);
        }

        // Check off-diagonal values are zero
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let actual = exp_diag.get(i, j);
                    assert_relative_eq!(actual, 0.0, epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_expm_small_matrix() {
        // Test on a small 2x2 matrix with known exponential
        // A = [[0, 1], [0, 0]]
        // exp(A) = [[1, 1], [0, 1]]
        let rows = vec![0, 1];
        let cols = vec![1, 0];
        let values = vec![1.0, 0.0];

        let a = CsrMatrix::new(values, rows, cols, (2, 2)).expect("Operation failed");
        let exp_a = expm(&a).expect("Operation failed");

        // Check the result
        assert_relative_eq!(exp_a.get(0, 0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(exp_a.get(0, 1), 1.0, epsilon = 1e-10);
        assert_relative_eq!(exp_a.get(1, 0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(exp_a.get(1, 1), 1.0, epsilon = 1e-10);
    }
}
