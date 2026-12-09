//! Matrix-vector and matrix-matrix products on a `workers` pool.
//!
//! Every output row is computed by one task with a fixed, sequential
//! summation order, so the results are identical for every worker count.

use crate::error::{LinalgError, LinalgResult};
use crate::parallel::worker_pool::{fill_indexed, for_each_row, run_with_workers};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign, Zero};
use std::iter::Sum;

/// Row-major copy of `b` so the inner loops below read contiguous rows.
fn standard_copy<F: Float>(a: &ArrayView2<F>) -> Array2<F> {
    let mut out = Array2::<F>::zeros(a.raw_dim());
    out.assign(a);
    out
}

fn layout_error() -> LinalgError {
    LinalgError::ComputationError("internal: workspace matrix is not contiguous".to_string())
}

/// Matrix-vector product `matrix · vector` with the rows split across
/// `num_workers` threads.
pub fn parallel_matvec_work_stealing<F>(
    matrix: &ArrayView2<F>,
    vector: &ArrayView1<F>,
    num_workers: usize,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (m, n) = matrix.dim();
    if n != vector.len() {
        return Err(LinalgError::ShapeError(
            "Matrix and vector dimensions don't match".to_string(),
        ));
    }
    let mut result = vec![F::zero(); m];
    run_with_workers(Some(num_workers), |parallel| {
        fill_indexed(&mut result, parallel, n, |i| {
            let mut sum = F::zero();
            for (&a, &x) in matrix.row(i).iter().zip(vector.iter()) {
                sum += a * x;
            }
            sum
        })
    });
    Ok(Array1::from_vec(result))
}

/// Matrix product `a · b` with the rows of the result split across
/// `num_workers` threads.
pub fn parallel_gemm_work_stealing<F>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    num_workers: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    blocked_gemm(a, b, num_workers, a.ncols().max(1))
}

/// Matrix product `a · b` blocked over the inner dimension (`blocksize`,
/// default chosen for a 32 KiB L1 cache) with the rows of the result split
/// across `num_workers` threads.
pub fn parallel_block_gemm<F>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    num_workers: usize,
    blocksize: Option<usize>,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    let optimal_blocksize = blocksize.unwrap_or_else(|| {
        let l1_cachesize = 32 * 1024; // 32KB L1 cache assumption
        let elementsize = std::mem::size_of::<F>();
        (l1_cachesize / (3 * elementsize)).clamp(64, 512)
    });
    blocked_gemm(a, b, num_workers, optimal_blocksize.max(1))
}

/// Row-parallel GEMM: row `i` of the result accumulates
/// `a[i][k] * b[k][..]` for `k` in increasing order, in panels of `kblock`
/// rows of `b` (which only changes cache behaviour, not the order).
fn blocked_gemm<F>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    num_workers: usize,
    kblock: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    let (m, k1) = a.dim();
    let (k2, n) = b.dim();
    if k1 != k2 {
        return Err(LinalgError::ShapeError(
            "Matrix dimensions don't match for multiplication".to_string(),
        ));
    }
    let b_std = standard_copy(b);
    let b_data = b_std.as_slice().ok_or_else(layout_error)?;
    let mut result = Array2::<F>::zeros((m, n));
    if n == 0 {
        return Ok(result);
    }
    let out = result.as_slice_mut().ok_or_else(layout_error)?;
    run_with_workers(Some(num_workers), |parallel| {
        for_each_row(out, n, 0, parallel, k1 * n, |i, row| {
            let a_row = a.row(i);
            for k0 in (0..k1).step_by(kblock) {
                for k in k0..(k0 + kblock).min(k1) {
                    let aik = a_row[k];
                    let b_row = &b_data[k * n..(k + 1) * n];
                    for (c, &bkj) in row.iter_mut().zip(b_row) {
                        *c += aik * bkj;
                    }
                }
            }
        })
    });
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    fn sample(m: usize, n: usize, seed: f64) -> Array2<f64> {
        Array2::from_shape_fn((m, n), |(i, j)| ((i * 7 + j * 3) as f64 * seed).sin())
    }

    #[test]
    fn gemm_matches_ndarray_and_is_worker_independent() {
        let a = sample(130, 70, 0.37);
        let b = sample(70, 90, 0.11);
        let expected = a.dot(&b);
        let r1 = parallel_gemm_work_stealing(&a.view(), &b.view(), 1).expect("gemm");
        for workers in [2usize, 4, 64] {
            let r = parallel_gemm_work_stealing(&a.view(), &b.view(), workers).expect("gemm");
            assert_eq!(r, r1);
            let rb = parallel_block_gemm(&a.view(), &b.view(), workers, Some(16)).expect("block");
            assert_eq!(rb, r1);
        }
        for (x, y) in r1.iter().zip(expected.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn matvec_matches_ndarray() {
        let a = sample(150, 40, 0.21);
        let x = Array1::from_shape_fn(40, |i| (i as f64).cos());
        let expected = a.dot(&x);
        for workers in [1usize, 3] {
            let y = parallel_matvec_work_stealing(&a.view(), &x.view(), workers).expect("matvec");
            for (p, q) in y.iter().zip(expected.iter()) {
                assert!((p - q).abs() < 1e-12);
            }
        }
        let bad = Array1::<f64>::zeros(3);
        assert!(parallel_matvec_work_stealing(&a.view(), &bad.view(), 2).is_err());
    }
}
