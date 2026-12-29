//! Dense decompositions for the modules that keep matrices as `Vec<Vec<f64>>` or have fewer trait
//! bounds than [`crate::svd`]

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2};
use scirs2_core::numeric::matrix_functions::symmetric_eigen;
use scirs2_core::numeric::{Float, NumAssign};

/// The leading `rows` rows and `cols` columns
fn dense(a: &[Vec<f64>], rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| a[i][j])
}

/// Eigenvalues of a symmetric matrix, the smallest first, and the eigenvectors, one in each `Vec`
pub(crate) fn eigh(a: &[Vec<f64>], n: usize) -> LinalgResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let (values, vectors) = symmetric_eigen(&dense(a, n, n).view())?;
    let vectors = vectors.columns().into_iter().map(|v| v.to_vec()).collect();
    Ok((values.to_vec(), vectors))
}

/// `(U, s, Vt)` row by row, of the shapes `(rows, k)`, `(k,)` and `(k, cols)`
#[allow(clippy::type_complexity)]
pub(crate) fn svd(
    a: &[Vec<f64>],
    rows: usize,
    cols: usize,
) -> LinalgResult<(Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>)> {
    let (u, s, vt) = crate::decomposition::svd(&dense(a, rows, cols).view(), false, None)?;
    let nested = |m: Array2<f64>| m.rows().into_iter().map(|r| r.to_vec()).collect();
    Ok((nested(u), s.to_vec(), nested(vt)))
}

/// [`eigh`] for functions that cannot return an error: NaN if the matrix is not finite
pub(crate) fn eigh_or_nan(a: &[Vec<f64>], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    eigh(a, n).unwrap_or_else(|_| (vec![f64::NAN; n], vec![vec![f64::NAN; n]; n]))
}

/// [`svd`] for functions that cannot return an error: NaN if the matrix is not finite
#[allow(clippy::type_complexity)]
pub(crate) fn svd_or_nan(
    a: &[Vec<f64>],
    rows: usize,
    cols: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let k = rows.min(cols);
    let nan = |m: usize, n: usize| vec![vec![f64::NAN; n]; m];
    svd(a, rows, cols).unwrap_or_else(|_| (nan(rows, k), vec![f64::NAN; k], nan(k, cols)))
}

/// Eigenvalues of a symmetric matrix, the one with the largest absolute value first, and the
/// eigenvectors as columns
pub(crate) fn eigh_by_magnitude<F>(a: &ArrayView2<F>) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign,
{
    let (values, vectors) = symmetric_eigen(a)?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| {
        let (x, y) = (values[i].abs(), values[j].abs());
        y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal)
    });
    let sorted = Array1::from_iter(order.iter().map(|&i| values[i]));
    let columns = Array2::from_shape_fn(vectors.raw_dim(), |(i, j)| vectors[[i, order[j]]]);
    Ok((sorted, columns))
}

/// [`crate::svd`], computed in `f64`
pub(crate) fn svd_in_f64<F: Float>(
    a: &ArrayView2<F>,
    full_matrices: bool,
) -> LinalgResult<(Array2<F>, Array1<F>, Array2<F>)> {
    let wide = to_f64(a)?;
    let (u, s, vt) = crate::decomposition::svd(&wide.view(), full_matrices, None)?;
    Ok((u.mapv(narrow), s.mapv(narrow), vt.mapv(narrow)))
}

pub(crate) fn to_f64<F: Float>(a: &ArrayView2<F>) -> LinalgResult<Array2<f64>> {
    let mut wide = Array2::zeros(a.raw_dim());
    for (x, y) in wide.iter_mut().zip(a) {
        *x = y.to_f64().ok_or_else(|| {
            LinalgError::ComputationError("an element cannot be converted to f64".into())
        })?;
    }
    Ok(wide)
}

pub(crate) fn narrow<F: Float>(x: f64) -> F {
    F::from(x).unwrap_or_else(F::nan)
}
