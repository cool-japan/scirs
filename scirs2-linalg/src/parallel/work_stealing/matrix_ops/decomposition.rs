//! Decompositions with an explicit worker count.
//!
//! These are thin entry points over the crate's dense kernels, run on a
//! dedicated pool of `num_workers` threads (see
//! `crate::parallel::worker_pool`). The kernels parallelise only over
//! independent rows/columns of each algorithmic step, so every result is
//! bit-identical to the corresponding `workers = None` call.

use crate::error::{LinalgError, LinalgResult};
use crate::lapack::{apply_householder, lu_factor_with};
use crate::parallel::worker_pool::{for_each_row, run_with_workers};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign, One, Zero};
use std::iter::Sum;

/// Cholesky decomposition `A = L Lᵀ` on `num_workers` threads.
///
/// Same result as [`crate::cholesky`]`(matrix, Some(num_workers))`.
pub fn parallel_cholesky_work_stealing<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    if matrix.nrows() != matrix.ncols() {
        return Err(LinalgError::ShapeError(
            "Cholesky decomposition requires square matrix".to_string(),
        ));
    }
    crate::decomposition::cholesky(matrix, Some(num_workers))
}

/// Householder QR decomposition `A = Q R` (`Q` is `m x m`) on `num_workers`
/// threads.
///
/// Same result as [`crate::qr`]`(matrix, Some(num_workers))`.
pub fn parallel_qr_work_stealing<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<(Array2<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    crate::decomposition::qr(matrix, Some(num_workers))
}

/// Thin singular value decomposition `A = U diag(s) Vᵀ` on `num_workers`
/// threads.
///
/// Same result as [`crate::svd`]`(matrix, false, Some(num_workers))`.
pub fn parallel_svd_work_stealing<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<(Array2<F>, Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    crate::decomposition::svd(matrix, false, Some(num_workers))
}

/// LU decomposition with partial pivoting of a square matrix on
/// `num_workers` threads.
///
/// Returns `(L, U, p)` with unit lower-triangular `L`, upper-triangular `U`
/// and the row permutation `p` (row `i` of `L U` is row `p[i]` of `A`).
pub fn parallel_lu_work_stealing<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<(Array2<F>, Array2<F>, Array1<usize>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(LinalgError::ShapeError(
            "LU decomposition requires square matrix".to_string(),
        ));
    }
    let factor = run_with_workers(Some(num_workers), |parallel| {
        lu_factor_with(matrix, parallel)
    })?;

    let mut l = Array2::<F>::eye(n);
    let mut u = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            if i > j {
                l[(i, j)] = factor.lu[(i, j)];
            } else {
                u[(i, j)] = factor.lu[(i, j)];
            }
        }
    }
    Ok((l, u, Array1::from_vec(factor.piv)))
}

/// Dominant eigenpair by power iteration, with the matrix-vector products on
/// `num_workers` threads.
pub fn parallel_power_iteration<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
    max_iterations: usize,
    tolerance: F,
) -> LinalgResult<(F, Array1<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    use super::gemm::parallel_matvec_work_stealing;

    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(LinalgError::ShapeError(
            "Power iteration requires square matrix".to_string(),
        ));
    }

    let mut v = Array1::ones(n);
    let mut eigenvalue = F::zero();

    for _iter in 0..max_iterations {
        let result = parallel_matvec_work_stealing(matrix, &v.view(), num_workers)?;

        // Rayleigh quotient
        let new_eigenvalue = v
            .iter()
            .zip(result.iter())
            .map(|(vi, rvi)| *vi * *rvi)
            .sum::<F>()
            / v.iter().map(|x| *x * *x).sum::<F>();

        let norm = result.iter().map(|x| *x * *x).sum::<F>().sqrt();
        if norm == F::zero() {
            // `v` is in the null space: eigenvalue 0 with eigenvector `v`.
            return Ok((F::zero(), v));
        }
        v = result.mapv(|x| x / norm);

        if (new_eigenvalue - eigenvalue).abs() < tolerance {
            eigenvalue = new_eigenvalue;
            break;
        }
        eigenvalue = new_eigenvalue;
    }

    Ok((eigenvalue, v))
}

/// Householder reduction to upper Hessenberg form, `A = Q H Qᵀ`, on
/// `num_workers` threads. Returns `(H, Q)`.
pub fn parallel_hessenberg_reduction<F>(
    matrix: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<(Array2<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(LinalgError::ShapeError(
            "Hessenberg reduction requires square matrix".to_string(),
        ));
    }

    let mut h = Array2::<F>::zeros((n, n));
    h.assign(matrix);
    let mut q = Array2::<F>::eye(n);
    let layout = || LinalgError::ComputationError("internal: non-contiguous workspace".into());

    run_with_workers(Some(num_workers), |parallel| -> LinalgResult<()> {
        let two = F::one() + F::one();
        let mut work = vec![F::zero(); n];
        for k in 0..n.saturating_sub(2) {
            // Householder vector annihilating h[k+2.., k].
            let x: Vec<F> = ((k + 1)..n).map(|i| h[(i, k)]).collect();
            let alpha = x.iter().map(|&xi| xi * xi).sum::<F>().sqrt();
            if alpha <= F::epsilon() {
                continue;
            }
            let alpha = if x[0] >= F::zero() { -alpha } else { alpha };
            let mut v = x;
            v[0] -= alpha;
            let v_norm = v.iter().map(|&vi| vi * vi).sum::<F>().sqrt();
            if v_norm <= F::epsilon() {
                continue;
            }
            for vi in v.iter_mut() {
                *vi /= v_norm;
            }

            // H <- P H (rows k+1.., columns k..), then H <- H P and Q <- Q P
            // (columns k+1.., all rows).
            let h_data = h.as_slice_mut().ok_or_else(layout)?;
            apply_householder(h_data, n, k + 1, k, &v, two, &mut work, parallel);
            apply_householder_right(h_data, n, k + 1, &v, two, parallel);
            let q_data = q.as_slice_mut().ok_or_else(layout)?;
            apply_householder_right(q_data, n, k + 1, &v, two, parallel);
        }
        Ok(())
    })?;

    // Clean the entries below the first sub-diagonal (round-off only).
    for j in 0..n {
        for i in (j + 2)..n {
            h[(i, j)] = F::zero();
        }
    }
    Ok((h, q))
}

/// `X <- X (I - two v vᵀ)` on columns `col0..col0 + v.len()` of every row of
/// the row-major `data` (rows are independent).
fn apply_householder_right<F>(
    data: &mut [F],
    ncols: usize,
    col0: usize,
    v: &[F],
    two: F,
    parallel: bool,
) where
    F: Float + NumAssign + Send + Sync,
{
    for_each_row(data, ncols, 0, parallel, 4 * v.len(), |_, row| {
        let block = &mut row[col0..col0 + v.len()];
        let mut dot = F::zero();
        for (&x, &vi) in block.iter().zip(v) {
            dot += x * vi;
        }
        let scaled = two * dot;
        for (x, &vi) in block.iter_mut().zip(v) {
            *x -= scaled * vi;
        }
    });
}

/// Symmetric eigendecomposition on `workers` threads.
///
/// Same result as [`crate::eigh`]`(a, Some(workers))`: eigenvalues in
/// descending order and the corresponding eigenvectors as columns.
pub fn parallel_eigvalsh_work_stealing<F>(
    a: &ArrayView2<F>,
    workers: usize,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    crate::eigen::eigh(a, Some(workers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            ((i * 13 + j * 7) as f64 * 0.31).sin() + if i == j { 3.0 } else { 0.0 }
        })
    }

    #[test]
    fn decompositions_match_sequential_bits() {
        let a = sample(140);
        let spd = a.dot(&a.t());
        let l = parallel_cholesky_work_stealing(&spd.view(), 3).expect("chol");
        assert_eq!(l, crate::cholesky(&spd.view(), None).expect("chol"));
        let qr = parallel_qr_work_stealing(&a.view(), 3).expect("qr");
        assert_eq!(qr, crate::qr(&a.view(), None).expect("qr"));
        let svd = parallel_svd_work_stealing(&a.view(), 3).expect("svd");
        assert_eq!(svd, crate::svd(&a.view(), false, None).expect("svd"));
        let (l, u, p) = parallel_lu_work_stealing(&a.view(), 3).expect("lu");
        let lu = l.dot(&u);
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((lu[(i, j)] - a[(p[i], j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn hessenberg_is_similarity_and_upper_hessenberg() {
        let a = sample(60);
        let (h, q) = parallel_hessenberg_reduction(&a.view(), 4).expect("hess");
        let (h1, q1) = parallel_hessenberg_reduction(&a.view(), 1).expect("hess");
        assert_eq!(h, h1);
        assert_eq!(q, q1);
        let back = q.dot(&h).dot(&q.t());
        for (x, y) in back.iter().zip(a.iter()) {
            assert!((x - y).abs() < 1e-10);
        }
        for j in 0..60 {
            for i in (j + 2)..60 {
                assert_eq!(h[(i, j)], 0.0);
            }
        }
        let qtq = q.t().dot(&q);
        for i in 0..60 {
            for j in 0..60 {
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((qtq[(i, j)] - e).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn power_iteration_finds_dominant_eigenvalue() {
        let a = scirs2_core::ndarray::array![[4.0, 1.0], [1.0, 3.0]];
        let (lambda, _) = parallel_power_iteration(&a.view(), 2, 500, 1e-13).expect("power");
        let expected = (7.0 + 5.0_f64.sqrt()) / 2.0;
        assert!((lambda - expected).abs() < 1e-8);
    }
}
