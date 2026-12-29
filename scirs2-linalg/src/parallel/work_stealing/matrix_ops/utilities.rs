//! Banded solves, matrix functions, batch operations and norms with an
//! explicit worker count.
//!
//! The work runs on a dedicated pool of `workers` threads (see
//! `crate::parallel::worker_pool`). Reductions over floating-point values
//! are always summed sequentially in a fixed order, so results do not depend
//! on the worker count.

use crate::error::{LinalgError, LinalgResult};
use crate::parallel::worker_pool::{fill_indexed, for_each_row, run_with_workers};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign, One, Zero};
use scirs2_core::parallel_ops::{IntoParallelRefIterator, ParallelIterator};
use std::iter::Sum;

use super::gemm::parallel_gemm_work_stealing;

/// Solve `A x = rhs` for a banded matrix `A` given in dense storage, where
/// `A[i][j] == 0` whenever `|i - j| > bandwidth`.
///
/// Gaussian elimination with partial pivoting restricted to the band
/// (`O(n · bandwidth²)` work; the up to `bandwidth` row updates of each step
/// run on `num_workers` threads), followed by back substitution with the
/// widened upper bandwidth `2 · bandwidth`.
pub fn parallel_band_solve<F>(
    bandmatrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    bandwidth: usize,
    num_workers: usize,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = bandmatrix.nrows();
    if n != bandmatrix.ncols() {
        return Err(LinalgError::ShapeError(
            "Band solve requires a square matrix".to_string(),
        ));
    }
    if n != rhs.len() {
        return Err(LinalgError::ShapeError(
            "Matrix and RHS dimensions don't match".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Array1::zeros(0));
    }

    // Augmented row-major system [A | b].
    let width = n + 1;
    let mut aug = vec![F::zero(); n * width];
    for i in 0..n {
        for j in 0..n {
            aug[i * width + j] = bandmatrix[(i, j)];
        }
        aug[i * width + n] = rhs[i];
    }
    let upper = (2 * bandwidth).min(n - 1);

    run_with_workers(Some(num_workers), |parallel| -> LinalgResult<()> {
        for k in 0..n {
            let last_row = (k + bandwidth).min(n - 1);
            let last_col = (k + upper).min(n - 1);

            let mut pivot = k;
            let mut max_val = aug[k * width + k].abs();
            for i in (k + 1)..=last_row {
                let v = aug[i * width + k].abs();
                if v > max_val {
                    max_val = v;
                    pivot = i;
                }
            }
            if max_val <= F::epsilon() {
                return Err(LinalgError::SingularMatrixError(format!(
                    "Band matrix is singular at row {k}"
                )));
            }
            if pivot != k {
                for j in k..=last_col {
                    aug.swap(k * width + j, pivot * width + j);
                }
                aug.swap(k * width + n, pivot * width + n);
            }

            let (head, tail) = aug.split_at_mut((k + 1) * width);
            let pivot_row = &head[k * width..];
            let rows = &mut tail[..(last_row - k) * width];
            for_each_row(rows, width, k + 1, parallel, last_col - k + 1, |_, row| {
                let factor = row[k] / pivot_row[k];
                if factor != F::zero() {
                    row[k] = F::zero();
                    for j in (k + 1)..=last_col {
                        row[j] -= factor * pivot_row[j];
                    }
                    row[n] -= factor * pivot_row[n];
                }
            });
        }
        Ok(())
    })?;

    // Back substitution with upper bandwidth `upper`.
    let mut x = Array1::<F>::zeros(n);
    for i in (0..n).rev() {
        let mut sum = aug[i * width + n];
        for j in (i + 1)..=(i + upper).min(n - 1) {
            sum -= aug[i * width + j] * x[j];
        }
        x[i] = sum / aug[i * width + i];
    }
    Ok(x)
}

/// Matrix exponential by scaling and squaring of a degree-18 Taylor
/// polynomial (its remainder for a norm of 1 is 1 / 19! < 2^-56), with the matrix products on `workers` threads.
pub fn parallel_matrix_exponential_work_stealing<F>(
    a: &ArrayView2<F>,
    workers: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LinalgError::ShapeError(
            "Matrix must be square for matrix exponential".to_string(),
        ));
    }

    // Small matrices use the sequential algorithm; the choice depends only
    // on the size, so every worker count gives the same result.
    if n < 32 {
        return crate::matrix_functions::expm(a, None);
    }

    // Scale so that the 1-norm is at most 1.
    let norm_a = parallel_matrix_1_norm(a, workers)?;
    let scaling_factor = if norm_a > F::one() {
        (norm_a.log2().ceil()).to_usize().unwrap_or(0)
    } else {
        0
    };
    let two = F::one() + F::one();
    let scaled_factor = two.powi(-(scaling_factor as i32));
    let scaled_matrix = a.mapv(|x| x * scaled_factor);

    let mut result = taylor_exponential(&scaled_matrix.view(), 18, workers)?;
    for _ in 0..scaling_factor {
        result = parallel_gemm_work_stealing(&result.view(), &result.view(), workers)?;
    }
    Ok(result)
}

/// Principal square root of a symmetric positive (semi-)definite matrix by
/// the coupled Newton-Schulz iteration, with the matrix products on
/// `workers` threads.
///
/// The iteration runs on `A / ‖A‖_F`, for which it converges whenever all
/// eigenvalues are positive. If it has not converged after its iteration
/// budget (very ill-conditioned or indefinite input), the result of
/// [`crate::matrix_functions::sqrtm`] is returned instead.
pub fn parallel_matrix_sqrt_work_stealing<F>(
    a: &ArrayView2<F>,
    workers: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LinalgError::ShapeError(
            "Matrix must be square for matrix square root".to_string(),
        ));
    }
    let max_iter = 50;
    let tolerance = F::epsilon().sqrt();

    // Small matrices use the sequential algorithm; the choice depends only
    // on the size, so every worker count gives the same result.
    if n < 32 {
        return crate::matrix_functions::sqrtm(a, max_iter, tolerance);
    }

    let scale = parallel_frobenius_norm(a, workers)?;
    if scale == F::zero() {
        return Ok(Array2::zeros((n, n)));
    }
    let a_scaled = a.mapv(|x| x / scale);
    let three = F::one() + F::one() + F::one();
    let half = F::one() / (F::one() + F::one());
    let eye = Array2::<F>::eye(n);

    let mut y = a_scaled.clone();
    let mut z = eye.clone();
    for _ in 0..max_iter {
        let zy = parallel_gemm_work_stealing(&z.view(), &y.view(), workers)?;
        let t = (&eye * three - &zy) * half;
        y = parallel_gemm_work_stealing(&y.view(), &t.view(), workers)?;
        z = parallel_gemm_work_stealing(&t.view(), &z.view(), workers)?;

        let y2 = parallel_gemm_work_stealing(&y.view(), &y.view(), workers)?;
        let residual = parallel_frobenius_norm(&(&y2 - &a_scaled).view(), workers)?;
        if !residual.is_finite() {
            break;
        }
        if residual < tolerance {
            return Ok(y.mapv(|x| x * scale.sqrt()));
        }
    }

    crate::matrix_functions::sqrtm(a, max_iter, tolerance)
}

/// Apply `operation` to every matrix of `matrices` on `workers` threads.
/// Results are returned in input order; the first error (in input order) is
/// returned if any operation fails.
pub fn parallel_batch_operations_work_stealing<F, Op, R>(
    matrices: &[ArrayView2<F>],
    operation: Op,
    workers: usize,
) -> LinalgResult<Vec<R>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
    Op: Fn(&ArrayView2<F>) -> LinalgResult<R> + Send + Sync,
    R: Send + Sync,
{
    run_with_workers(Some(workers), |parallel| {
        if parallel {
            matrices.par_iter().map(&operation).collect()
        } else {
            matrices.iter().map(&operation).collect()
        }
    })
}

/// Matrix norm on `workers` threads: `"fro"`, `"nuc"`, `"1"`, `"2"` or
/// `"inf"` (and their long names).
pub fn parallel_matrix_norm_work_stealing<F>(
    a: &ArrayView2<F>,
    norm_type: &str,
    workers: usize,
) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    match norm_type {
        "fro" | "frobenius" => parallel_frobenius_norm(a, workers),
        "nuc" | "nuclear" => parallel_nuclear_norm(a, workers),
        "1" => parallel_matrix_1_norm(a, workers),
        "2" | "spectral" => parallel_spectral_norm(a, workers),
        "inf" | "infinity" => parallel_matrix_inf_norm(a, workers),
        _ => Err(LinalgError::InvalidInputError(format!(
            "Unknown norm type: {norm_type}"
        ))),
    }
}

/// Per-row values `op(i)` computed on `workers` threads.
fn per_index<F, Op>(count: usize, work: usize, workers: usize, op: Op) -> Vec<F>
where
    F: Float + Send + Sync,
    Op: Fn(usize) -> F + Send + Sync,
{
    let mut out = vec![F::zero(); count];
    run_with_workers(Some(workers), |parallel| {
        fill_indexed(&mut out, parallel, work, &op)
    });
    out
}

/// Frobenius norm: row sums of squares in parallel, then a sequential sum.
pub fn parallel_frobenius_norm<F>(a: &ArrayView2<F>, workers: usize) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (m, n) = a.dim();
    let rows = per_index(m, n, workers, |i| {
        a.row(i).iter().fold(F::zero(), |acc, &x| acc + x * x)
    });
    Ok(rows.iter().fold(F::zero(), |acc, &x| acc + x).sqrt())
}

/// Nuclear norm (sum of singular values).
pub fn parallel_nuclear_norm<F>(a: &ArrayView2<F>, workers: usize) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    use super::decomposition::parallel_svd_work_stealing;
    let (_, s, _) = parallel_svd_work_stealing(a, workers)?;
    Ok(s.iter().fold(F::zero(), |acc, &x| acc + x))
}

/// Matrix 1-norm (maximum absolute column sum).
pub fn parallel_matrix_1_norm<F>(a: &ArrayView2<F>, workers: usize) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (m, n) = a.dim();
    let cols = per_index(n, m, workers, |j| {
        a.column(j).iter().fold(F::zero(), |acc, &x| acc + x.abs())
    });
    Ok(cols.into_iter().fold(F::zero(), |acc, x| acc.max(x)))
}

/// Spectral norm (largest singular value).
pub fn parallel_spectral_norm<F>(a: &ArrayView2<F>, workers: usize) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    use super::decomposition::parallel_svd_work_stealing;
    let (_, s, _) = parallel_svd_work_stealing(a, workers)?;
    Ok(s.iter().fold(F::zero(), |acc, &x| acc.max(x)))
}

/// Matrix infinity norm (maximum absolute row sum).
pub fn parallel_matrix_inf_norm<F>(a: &ArrayView2<F>, workers: usize) -> LinalgResult<F>
where
    F: Float + NumAssign + Zero + Sum + Send + Sync + ScalarOperand + 'static,
{
    let (m, n) = a.dim();
    let rows = per_index(m, n, workers, |i| {
        a.row(i).iter().fold(F::zero(), |acc, &x| acc + x.abs())
    });
    Ok(rows.into_iter().fold(F::zero(), |acc, x| acc.max(x)))
}

/// Degree-`degree` Taylor polynomial of `exp(a)`, with the matrix powers on
/// `workers` threads (accurate for `‖a‖ <= 1`).
fn taylor_exponential<F>(
    a: &ArrayView2<F>,
    degree: usize,
    workers: usize,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Zero + One + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = a.nrows();
    let mut result = Array2::<F>::eye(n);
    let mut term = Array2::<F>::eye(n);
    for k in 1..=degree {
        // term = a^k / k!
        let k_f = F::from(k).ok_or_else(|| {
            LinalgError::NumericalError(format!("cannot represent {k} in the element type"))
        })?;
        term = parallel_gemm_work_stealing(&term.view(), a, workers)?.mapv(|x| x / k_f);
        result += &term;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn band_solve_solves_tridiagonal_and_pentadiagonal_systems() {
        for (n, bw) in [(50usize, 1usize), (80, 2), (120, 5)] {
            let a = Array2::from_shape_fn((n, n), |(i, j)| {
                let d = i.abs_diff(j);
                if d == 0 {
                    // Small diagonal so that pivoting is exercised.
                    if i % 3 == 0 {
                        0.1
                    } else {
                        4.0
                    }
                } else if d <= bw {
                    1.0 / (1.0 + d as f64) + 0.01 * (i as f64)
                } else {
                    0.0
                }
            });
            let x_true = Array1::from_shape_fn(n, |i| (i as f64 * 0.7).sin());
            let b = a.dot(&x_true);
            for workers in [1usize, 4] {
                let x = parallel_band_solve(&a.view(), &b.view(), bw, workers).expect("solve");
                for (p, q) in x.iter().zip(x_true.iter()) {
                    assert!((p - q).abs() < 1e-9, "n={n} bw={bw}: {p} vs {q}");
                }
            }
        }
    }

    #[test]
    fn norms_match_definitions() {
        let a = array![[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]];
        let fro = parallel_frobenius_norm(&a.view(), 3).expect("fro");
        assert!((fro - 91.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(parallel_matrix_1_norm(&a.view(), 3).expect("1"), 9.0);
        assert_eq!(parallel_matrix_inf_norm(&a.view(), 3).expect("inf"), 15.0);
        assert!(parallel_matrix_norm_work_stealing(&a.view(), "bogus", 2).is_err());
    }

    #[test]
    fn matrix_sqrt_squares_back() {
        let n = 40;
        let b = Array2::from_shape_fn((n, n), |(i, j)| ((i * 5 + j * 3) as f64 * 0.17).sin());
        let a = b.dot(&b.t()) + Array2::<f64>::eye(n) * (n as f64);
        let s = parallel_matrix_sqrt_work_stealing(&a.view(), 4).expect("sqrt");
        let s1 = parallel_matrix_sqrt_work_stealing(&a.view(), 1).expect("sqrt");
        assert_eq!(s, s1);
        let back = s.dot(&s);
        for (x, y) in back.iter().zip(a.iter()) {
            assert!((x - y).abs() < 1e-6 * (n as f64));
        }
    }

    #[test]
    fn matrix_exponential_matches_sequential() {
        let n = 40;
        let a = Array2::from_shape_fn((n, n), |(i, j)| ((i + 2 * j) as f64 * 0.05).cos() * 0.05);
        let e = parallel_matrix_exponential_work_stealing(&a.view(), 4).expect("expm");
        // Independent reference: plain Taylor series (converges fast, |A| < 1).
        let mut reference = Array2::<f64>::eye(n);
        let mut term = Array2::<f64>::eye(n);
        for k in 1..40 {
            term = term.dot(&a) / k as f64;
            reference += &term;
        }
        let worst = e
            .iter()
            .zip(reference.iter())
            .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()));
        assert!(worst < 1e-12, "max |expm - taylor| = {worst:e}");
        let e1 = parallel_matrix_exponential_work_stealing(&a.view(), 1).expect("expm");
        assert_eq!(e, e1);
    }

    #[test]
    fn batch_operations_keep_order() {
        let mats: Vec<Array2<f64>> = (0..20).map(|k| Array2::eye(3) * k as f64).collect();
        let views: Vec<_> = mats.iter().map(|m| m.view()).collect();
        let traces = parallel_batch_operations_work_stealing(
            &views,
            |m| Ok(m.diag().iter().sum::<f64>()),
            4,
        )
        .expect("batch");
        assert_eq!(traces, (0..20).map(|k| 3.0 * k as f64).collect::<Vec<_>>());
    }
}
