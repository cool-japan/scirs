//! Solutions of homogeneous systems of equations, for all modules of the crate

use crate::error::{Result, VisionError};
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView2};
use scirs2_core::numeric::matrix_functions::{symmetric_eigen, MatrixFunctionError};

fn error(e: MatrixFunctionError) -> VisionError {
    VisionError::OperationError(format!("Eigenvalues: {e}"))
}

/// The vector `x` of length one with the smallest `|a x|`, its largest element positive
pub(crate) fn null_vector(a: &ArrayView2<f64>) -> Result<Array1<f64>> {
    // From `a` itself: the eigenvectors of `a^T a` have the square of its condition number. Rows of
    // zeros make a wide matrix square, so that the decomposition has all right vectors.
    let (rows, cols) = a.dim();
    let mut tall = Array2::<f64>::zeros((rows.max(cols), cols));
    tall.slice_mut(s![..rows, ..]).assign(a);
    let (_, _, vt) = scirs2_linalg::svd(&tall.view(), false, None)
        .map_err(|e| VisionError::OperationError(format!("SVD: {e}")))?;
    let last = vt.outer_iter().next_back().map(|row| row.to_owned());
    let mut x = last.ok_or_else(|| VisionError::OperationError("Empty matrix".to_string()))?;
    let peak = x
        .iter()
        .fold(0.0_f64, |m, v| if v.abs() > m.abs() { *v } else { m });
    x *= peak.signum();
    Ok(x)
}

/// The eigenvector of the smallest eigenvalue of a symmetric matrix
pub(crate) fn smallest_eigenvector(a: &Array2<f64>) -> Result<Array1<f64>> {
    if a.is_empty() {
        return Err(VisionError::OperationError("Empty matrix".to_string()));
    }
    let (_, vectors) = symmetric_eigen(&a.view()).map_err(error)?;
    Ok(vectors.column(0).to_owned())
}

/// The same for a matrix in an array, or `None` if it is not finite
pub(crate) fn smallest_eigenvector_of<const N: usize>(a: &[[f64; N]; N]) -> Option<[f64; N]> {
    let a = Array2::from_shape_fn((N, N), |(i, j)| a[i][j]);
    let x = smallest_eigenvector(&a).ok()?;
    Some(std::array::from_fn(|i| x[i]))
}

/// Eigenvalues of a symmetric matrix, the largest first, and the eigenvectors as columns; NaN if
/// the matrix is not finite
pub(crate) fn descending_eigen(a: &Array2<f64>) -> (Vec<f64>, Array2<f64>) {
    let n = a.nrows();
    match symmetric_eigen(&a.view()) {
        Ok((values, vectors)) => (
            values.iter().rev().copied().collect(),
            Array2::from_shape_fn((n, n), |(i, k)| vectors[[i, n - 1 - k]]),
        ),
        Err(_) => (vec![f64::NAN; n], Array2::from_elem((n, n), f64::NAN)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two singular values that differ by little; the iterations used before this module were cut
    /// long before they could tell the vectors apart.
    #[test]
    fn close_singular_values() {
        let n = 9;
        let u = Array1::from_shape_fn(n, |i| ((i * i) as f64 + 0.3).sin());
        let reflection = Array2::from_shape_fn((n, n), |(i, j)| {
            f64::from(u8::from(i == j)) - 2.0 * u[i] * u[j] / u.dot(&u)
        });
        let sizes: Array1<f64> = (0..n).map(|i| 1.0 + 0.01 * i as f64).collect();
        let a = reflection.dot(&Array2::from_diag(&sizes)).dot(&reflection);
        let x = null_vector(&a.view()).expect("a finite matrix");
        let along = x.dot(&reflection.column(0));
        assert!((along.abs() - 1.0).abs() < 1e-12, "{along}");
        let (values, vectors) = descending_eigen(&a);
        assert!((values[0] - 1.08).abs() < 1e-13 && (values[8] - 1.0).abs() < 1e-13);
        assert!((vectors.column(8).dot(&x).abs() - 1.0).abs() < 1e-12);
    }
}
