//! Eigenvalues for all modules of the crate, by the kernels of `scirs2-core`

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::matrix_functions::{
    complex_schur, eigenvalues, hermitian_eigen, symmetric_eigen, MatrixFunctionError,
};
use scirs2_core::numeric::Complex64;

fn error(e: MatrixFunctionError) -> SignalError {
    SignalError::ComputationError(format!("Eigenvalues: {e}"))
}

fn matrix<T: Copy>(a: &[T], n: usize) -> SignalResult<ArrayView2<'_, T>> {
    ArrayView2::from_shape((n, n), a).map_err(|_| {
        SignalError::DimensionMismatch(format!("{} values for a matrix of {n} x {n}", a.len()))
    })
}

/// Eigenvalues of a symmetric matrix (by rows), the largest first, and the eigenvector of each
pub(crate) fn symmetric_descending(a: &[f64], n: usize) -> SignalResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let (values, vectors) = symmetric_eigen(&matrix(a, n)?).map_err(error)?;
    let pairs = (0..n)
        .rev()
        .map(|k| (values[k], vectors.column(k).to_vec()));
    Ok(pairs.unzip())
}

/// Eigenvalues of a Hermitian matrix (by rows), the largest first, and the eigenvector of each
pub(crate) fn hermitian_descending(
    a: &[Complex64],
    n: usize,
) -> SignalResult<(Vec<f64>, Vec<Vec<Complex64>>)> {
    let (values, vectors) = hermitian_eigen(&matrix(a, n)?).map_err(error)?;
    let pairs = (0..n)
        .rev()
        .map(|k| (values[k], vectors.column(k).to_vec()));
    Ok(pairs.unzip())
}

/// Eigenvalues of a complex matrix (by rows)
pub(crate) fn complex(a: &[Complex64], n: usize) -> SignalResult<Vec<Complex64>> {
    let (_, t) = complex_schur(&matrix(a, n)?).map_err(error)?;
    Ok(t.diag().to_vec())
}

/// Eigenvalues of a real matrix
pub(crate) fn real(a: &Array2<f64>) -> SignalResult<Vec<Complex64>> {
    eigenvalues(&a.view()).map_err(error)
}

/// Eigenvalues of a real matrix `a` and, for each, the vector `c x` of its eigenvector `x`, with a
/// real and positive largest element
pub(crate) fn real_with_shapes(
    a: &Array2<f64>,
    c: &ArrayView2<f64>,
) -> SignalResult<Vec<(Complex64, Vec<Complex64>)>> {
    let (values, vectors) = scirs2_linalg::eig(&a.view(), None)
        .map_err(|e| SignalError::ComputationError(format!("Eigenvalues: {e}")))?;
    let shape = |k: usize| -> Vec<Complex64> {
        let x = vectors.column(k);
        let mut y: Vec<Complex64> = c
            .rows()
            .into_iter()
            .map(|row| row.iter().zip(&x).map(|(c, x)| x * *c).sum())
            .collect();
        let largest = y.iter().copied().fold(Complex64::new(0.0, 0.0), |m, z| {
            if z.norm() > m.norm() {
                z
            } else {
                m
            }
        });
        if largest.norm() > 0.0 {
            let phase = largest.conj() / largest.norm();
            y.iter_mut().for_each(|z| *z *= phase);
        }
        y
    };
    Ok((0..values.len()).map(|k| (values[k], shape(k))).collect())
}
