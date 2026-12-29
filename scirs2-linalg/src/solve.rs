//! Linear equation solvers

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign, One};
use std::iter::Sum;

use crate::basic::inv;
use crate::decomposition::{lu, qr, svd};
use crate::error::{LinalgError, LinalgResult};
use crate::parallel::worker_pool::run_with_workers;
use crate::validation::{
    validate_finite_vector, validate_finitematrix, validate_least_squares, validate_linear_system,
    validate_multiple_linear_systems, validate_not_empty_vector, validate_not_emptymatrix,
    validate_squarematrix, validatematrix_vector_dimensions,
};
use scirs2_core::parallel_ops::{IntoParallelIterator, ParallelIterator};

// OxiBLAS solver (replaces ndarray-linalg)
use scirs2_core::linalg::solve_ndarray;

/// OxiBLAS-accelerated linear system solver for f64
///
/// Solves Ax = b using OxiBLAS, providing significant speedup.
pub fn solve_f64_lapack(a: &ArrayView2<f64>, b: &ArrayView1<f64>) -> LinalgResult<Array1<f64>> {
    // Validate
    if a.nrows() != a.ncols() {
        return Err(LinalgError::ShapeError(format!(
            "Matrix must be square: got {}×{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if a.nrows() != b.len() {
        return Err(LinalgError::ShapeError(format!(
            "Incompatible dimensions: A is {}×{}, b is {}",
            a.nrows(),
            a.ncols(),
            b.len()
        )));
    }

    // Use OxiBLAS solver (replaces LAPACK)
    solve_ndarray(&a.to_owned(), &b.to_owned())
        .map_err(|e| LinalgError::ComputationError(format!("OxiBLAS solve failed: {:?}", e)))
}

/// Solution to a least-squares problem
pub struct LstsqResult<F: Float> {
    /// Least-squares solution
    pub x: Array1<F>,
    /// Sum of squared residuals
    pub residuals: F,
    /// Rank of coefficient matrix
    pub rank: usize,
    /// Singular values
    pub s: Array1<F>,
}

/// Solve a linear system of equations.
///
/// Solves the equation a x = b for x, assuming a is a square matrix.
///
/// # Arguments
///
/// * `a` - Coefficient matrix
/// * `b` - Ordinate or "dependent variable" values
/// * `workers` - Number of worker threads. `None`, `Some(0)` and `Some(1)` run on the
///   calling thread; `Some(n)` with `n > 1` runs the underlying factorisation on a
///   dedicated pool of `n` threads. The result is bit-identical for every value.
///
/// # Returns
///
/// * Solution vector x
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::solve;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let b = array![2.0_f64, 3.0];
/// let x = solve(&a.view(), &b.view(), None).expect("Operation failed");
/// assert!((x[0] - 2.0).abs() < 1e-10);
/// assert!((x[1] - 3.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn solve<F>(
    a: &ArrayView2<F>,
    b: &ArrayView1<F>,
    workers: Option<usize>,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + One + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // Parameter validation using helper function
    validate_linear_system(a, b, "Linear system solve")?;

    // Small systems are not worth the machinery for larger ones
    if a.nrows() <= 4 {
        let (elements, right): (Vec<F>, Vec<F>) =
            (a.iter().copied().collect(), b.iter().copied().collect());
        return scirs2_core::numeric::small_matrix::solve(a.nrows(), &elements, &right)
            .map(Array1::from)
            .ok_or_else(|| {
                LinalgError::singularmatrix_with_suggestions("linear system solve", a.dim(), None)
            });
    }

    // For larger systems, use LU decomposition
    let (p, l, u) = match lu(a, workers) {
        Err(LinalgError::SingularMatrixError(_)) => {
            return Err(LinalgError::singularmatrix_with_suggestions(
                "linear system solve",
                a.dim(),
                None,
            ))
        }
        Err(e) => return Err(e),
        Ok(result) => result,
    };

    // Compute P*b
    let mut pb = Array1::zeros(b.len());
    for i in 0..p.nrows() {
        for j in 0..p.ncols() {
            pb[i] += p[[i, j]] * b[j];
        }
    }

    // Solve L*y = P*b by forward substitution
    let y = solve_triangular(&l.view(), &pb.view(), true, true)?;

    // Solve U*x = y by back substitution
    let x = solve_triangular(&u.view(), &y.view(), false, false)?;

    Ok(x)
}

/// Solve a linear system with a lower or upper triangular coefficient matrix.
///
/// # Arguments
///
/// * `a` - Triangular coefficient matrix
/// * `b` - Ordinate or "dependent variable" values
/// * `lower` - If true, the matrix is lower triangular, if false, upper triangular
/// * `unit_diagonal` - If true, the diagonal elements of a are assumed to be 1
///
/// The matrix counts as singular if a diagonal element is zero.
///
/// # Returns
///
/// * Solution vector x
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::solve_triangular;
///
/// // Lower triangular system
/// let a = array![[1.0_f64, 0.0], [2.0, 3.0]];
/// let b = array![2.0_f64, 8.0];
/// let x = solve_triangular(&a.view(), &b.view(), true, false).expect("Operation failed");
/// assert!((x[0] - 2.0).abs() < 1e-10);
/// assert!((x[1] - 4.0/3.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn solve_triangular<F>(
    a: &ArrayView2<F>,
    b: &ArrayView1<F>,
    lower: bool,
    unit_diagonal: bool,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    // Parameter validation using helper functions
    validate_not_emptymatrix(a, "Triangular system solve")?;
    validate_not_empty_vector(b, "Triangular system solve")?;
    validate_squarematrix(a, "Triangular system solve")?;
    validatematrix_vector_dimensions(a, b, "Triangular system solve")?;
    validate_finitematrix(a, "Triangular system solve")?;
    validate_finite_vector(b, "Triangular system solve")?;

    let n = a.nrows();
    let mut x = Array1::zeros(n);

    if lower {
        // Forward substitution for lower triangular matrix
        for i in 0..n {
            let mut sum = b[i];
            for j in 0..i {
                sum -= a[[i, j]] * x[j];
            }
            if unit_diagonal {
                x[i] = sum;
            } else {
                if a[[i, i]] == F::zero() {
                    return Err(LinalgError::singularmatrix_with_suggestions(
                        "triangular system solve (forward substitution)",
                        a.dim(),
                        Some(1e16), // Very high condition number due to zero _diagonal
                    ));
                }
                x[i] = sum / a[[i, i]];
            }
        }
    } else {
        // Back substitution for upper triangular matrix
        for i in (0..n).rev() {
            let mut sum = b[i];
            for j in (i + 1)..n {
                sum -= a[[i, j]] * x[j];
            }
            if unit_diagonal {
                x[i] = sum;
            } else {
                if a[[i, i]] == F::zero() {
                    return Err(LinalgError::singularmatrix_with_suggestions(
                        "triangular system solve (back substitution)",
                        a.dim(),
                        Some(1e16), // Very high condition number due to zero _diagonal
                    ));
                }
                x[i] = sum / a[[i, i]];
            }
        }
    }

    Ok(x)
}

/// Compute least-squares solution to a linear matrix equation.
///
/// Computes the vector x that solves the least squares equation
/// a x = b by computing the full least squares solution.
///
/// # Arguments
///
/// * `a` - Coefficient matrix
/// * `b` - Ordinate or "dependent variable" values
/// * `workers` - Number of worker threads. `None`, `Some(0)` and `Some(1)` run on the
///   calling thread; `Some(n)` with `n > 1` runs the underlying factorisation on a
///   dedicated pool of `n` threads. The result is bit-identical for every value.
///
/// # Returns
///
/// * A LstsqResult struct containing:
///   * x: Least-squares solution
///   * residuals: Sum of squared residuals
///   * rank: Rank of matrix a
///   * s: Singular values of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lstsq;
///
/// let a = array![[1.0_f64, 1.0], [1.0, 2.0], [1.0, 3.0]];
/// let b = array![6.0_f64, 9.0, 12.0];
/// let result = lstsq(&a.view(), &b.view(), None).expect("Operation failed");
/// // result.x should be approximately [3.0, 3.0]
/// ```
#[allow(dead_code)]
pub fn lstsq<F>(
    a: &ArrayView2<F>,
    b: &ArrayView1<F>,
    workers: Option<usize>,
) -> LinalgResult<LstsqResult<F>>
where
    F: Float + NumAssign + Sum + One + scirs2_core::ndarray::ScalarOperand + Send + Sync + 'static,
{
    // Parameter validation using helper function
    validate_least_squares(a, b, "Least squares solve")?;

    // Solve with `a` scaled by an exact power of two into [0.5, 1): the QR
    // and SVD stages then never see entries near the ends of the
    // floating-point range. If `(2^k a) y = b` then `x = 2^k y`, the singular
    // values of `a` are `2^-k` times those of `2^k a`, and the residual is
    // unchanged. Exact, so results stay bit-identical for every `workers`.
    let amax = a.iter().fold(F::zero(), |acc, &x| acc.max(x.abs()));
    match crate::pow2_scale::unit_exponent(amax) {
        Some(k) if k != 0 => {
            let a_scaled = crate::pow2_scale::scaled(a, k);
            let mut result = lstsq_unscaled(&a_scaled.view(), b, workers)?;
            result.x.mapv_inplace(|x| crate::pow2_scale::mul_pow2(x, k));
            result
                .s
                .mapv_inplace(|x| crate::pow2_scale::mul_pow2(x, -k));
            Ok(result)
        }
        _ => lstsq_unscaled(a, b, workers),
    }
}

/// [`lstsq`] on an already-validated `a` (no range scaling).
fn lstsq_unscaled<F>(
    a: &ArrayView2<F>,
    b: &ArrayView1<F>,
    workers: Option<usize>,
) -> LinalgResult<LstsqResult<F>>
where
    F: Float + NumAssign + Sum + One + scirs2_core::ndarray::ScalarOperand + Send + Sync + 'static,
{
    // For underdetermined systems with full rank, use the normal equation approach
    if a.nrows() >= a.ncols() {
        // Determine the *true* rank via singular values, mirroring the
        // underdetermined branch below, instead of unconditionally assuming
        // full column rank. A rank-deficient (or merely ill-conditioned) `a`
        // previously produced a silently-misreported `rank` and a garbage
        // solution (back substitution against a near/exactly-singular R).
        let (svd_u, svd_s, svd_vt) = svd(a, false, workers)?;
        let max_dim = a.nrows().max(a.ncols());
        let max_dim_f = F::from(max_dim).ok_or_else(|| {
            LinalgError::NumericalError(format!(
                "Failed to convert matrix dimension {max_dim} to numeric type"
            ))
        })?;
        let sv_threshold = if svd_s.is_empty() {
            F::zero()
        } else {
            svd_s[0] * max_dim_f * F::epsilon()
        };
        let rank = svd_s.iter().filter(|&&val| val > sv_threshold).count();

        let x = if rank == a.ncols() {
            // Full column rank: the efficient QR back-substitution path is
            // numerically well-posed.
            let (q, r) = qr(a, workers)?;

            // Compute Q^T * b
            let qt = q.t().to_owned();
            let mut qt_b = Array1::zeros(qt.nrows());
            for i in 0..qt.nrows() {
                for j in 0..qt.ncols() {
                    qt_b[i] += qt[[i, j]] * b[j];
                }
            }

            // Extract the first part of Q^T * b corresponding to the rank
            let qt_b_truncated = qt_b.slice(scirs2_core::ndarray::s![0..rank]).to_owned();

            // Solve R * x = Q^T * b using back substitution
            let r_truncated = r
                .slice(scirs2_core::ndarray::s![0..rank, 0..a.ncols()])
                .to_owned();
            solve_triangular(&r_truncated.view(), &qt_b_truncated.view(), false, false)?
        } else {
            // Rank-deficient: fall back to the SVD minimum-norm solution
            // (same formula as the underdetermined branch below), since
            // back substitution against a rank-deficient R would divide by
            // a near-zero pivot and blow up.
            let ut = svd_u.t().to_owned();
            let mut ut_b = Array1::zeros(ut.nrows());
            for i in 0..ut.nrows() {
                for j in 0..ut.ncols() {
                    ut_b[i] += ut[[i, j]] * b[j];
                }
            }

            let mut x = Array1::zeros(a.ncols());
            for i in 0..rank {
                let s_inv = F::one() / svd_s[i];
                for j in 0..a.ncols() {
                    x[j] += svd_vt[[i, j]] * ut_b[i] * s_inv;
                }
            }
            x
        };

        // Compute residuals: ||Ax - b||²
        let mut residuals = F::zero();
        for i in 0..a.nrows() {
            let mut a_x_i = F::zero();
            for j in 0..a.ncols() {
                a_x_i += a[[i, j]] * x[j];
            }
            let diff = b[i] - a_x_i;
            residuals += diff * diff;
        }

        Ok(LstsqResult {
            x,
            residuals,
            rank,
            s: svd_s,
        })
    } else {
        // Underdetermined system, use SVD
        let (u, s, vt) = svd(a, false, workers)?;

        // Determine effective rank by thresholding singular values
        let max_dim = a.nrows().max(a.ncols());
        let max_dim_f = F::from(max_dim).ok_or_else(|| {
            LinalgError::NumericalError(format!(
                "Failed to convert matrix dimension {max_dim} to numeric type"
            ))
        })?;
        let threshold = s[0] * max_dim_f * F::epsilon();
        let rank = s.iter().filter(|&&val| val > threshold).count();

        // Compute U^T * b
        let ut = u.t().to_owned();
        let mut ut_b = Array1::zeros(ut.nrows());
        for i in 0..ut.nrows() {
            for j in 0..ut.ncols() {
                ut_b[i] += ut[[i, j]] * b[j];
            }
        }

        // Initialize solution vector
        let mut x = Array1::zeros(a.ncols());

        // Solve using SVD components
        for i in 0..rank {
            let s_inv = F::one() / s[i];
            for j in 0..a.ncols() {
                x[j] += vt[[i, j]] * ut_b[i] * s_inv;
            }
        }

        // Compute residuals: ||Ax - b||²
        let mut residuals = F::zero();
        for i in 0..a.nrows() {
            let mut a_x_i = F::zero();
            for j in 0..a.ncols() {
                a_x_i += a[[i, j]] * x[j];
            }
            let diff = b[i] - a_x_i;
            residuals += diff * diff;
        }

        Ok(LstsqResult {
            x,
            residuals,
            rank,
            s,
        })
    }
}

/// Solve the linear system Ax = B for x with multiple right-hand sides.
///
/// # Arguments
///
/// * `a` - Coefficient matrix
/// * `b` - Matrix of right-hand sides where each column is a different right-hand side
/// * `workers` - Number of worker threads. `None`, `Some(0)` and `Some(1)` run on the
///   calling thread; `Some(n)` with `n > 1` runs the underlying factorisation on a
///   dedicated pool of `n` threads. The result is bit-identical for every value.
///
/// # Returns
///
/// * Solution matrix x where each column is a solution vector
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::solve_multiple;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let b = array![[2.0_f64, 4.0], [3.0, 5.0]];
/// let x = solve_multiple(&a.view(), &b.view(), None).expect("Operation failed");
/// // First column of x should be [2.0, 3.0]
/// // Second column of x should be [4.0, 5.0]
/// ```
#[allow(dead_code)]
pub fn solve_multiple<F>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    workers: Option<usize>,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + One + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // Parameter validation using helper function
    validate_multiple_linear_systems(a, b, "Multiple linear systems solve")?;

    // For efficiency, perform LU decomposition once
    let (p, l, u) = match lu(a, workers) {
        Err(LinalgError::SingularMatrixError(_)) => {
            return Err(LinalgError::singularmatrix_with_suggestions(
                "multiple linear systems solve",
                a.dim(),
                None,
            ))
        }
        Err(e) => return Err(e),
        Ok(result) => result,
    };

    // Initialize solution matrix
    let mut x = Array2::zeros((a.ncols(), b.ncols()));

    // L and U are checked once here (as `solve_triangular` would check them
    // for every column); P is a permutation matrix, so P*b is a gather.
    let n = a.nrows();
    validate_finitematrix(&l.view(), "Triangular system solve")?;
    validate_finitematrix(&u.view(), "Triangular system solve")?;
    let perm: Vec<usize> = (0..n)
        .map(|i| (0..n).find(|&k| p[[i, k]] == F::one()).unwrap_or(i))
        .collect();
    let l_std = l.as_standard_layout();
    let u_std = u.as_standard_layout();
    let l_data = l_std
        .as_slice()
        .ok_or_else(|| LinalgError::ComputationError("internal: non-contiguous L".into()))?;
    let u_data = u_std
        .as_slice()
        .ok_or_else(|| LinalgError::ComputationError("internal: non-contiguous U".into()))?;

    // Solve for one right-hand side (forward then back substitution, with the
    // arithmetic of `solve_triangular`).
    let solve_column = |j: usize| -> LinalgResult<Array1<F>> {
        // y = L^-1 (P b), L unit lower triangular
        let mut y = vec![F::zero(); n];
        for i in 0..n {
            let mut sum = b[[perm[i], j]];
            let l_row = &l_data[i * n..i * n + i];
            for (&lij, &yj) in l_row.iter().zip(&y[..i]) {
                sum -= lij * yj;
            }
            y[i] = sum;
        }
        validate_finite_vector(&ArrayView1::from(&y[..]), "Triangular system solve")?;

        // x = U^-1 y
        let mut x_j = Array1::<F>::zeros(n);
        for i in (0..n).rev() {
            let mut sum = y[i];
            let u_row = &u_data[i * n..(i + 1) * n];
            for jj in (i + 1)..n {
                sum -= u_row[jj] * x_j[jj];
            }
            if u_row[i] == F::zero() {
                return Err(LinalgError::singularmatrix_with_suggestions(
                    "triangular system solve (back substitution)",
                    u.dim(),
                    Some(1e16), // Very high condition number due to zero _diagonal
                ));
            }
            x_j[i] = sum / u_row[i];
        }
        Ok(x_j)
    };

    // The right-hand sides are independent; with `workers > 1` they are
    // solved on a dedicated pool (each column with the same arithmetic).
    let columns: Vec<LinalgResult<Array1<F>>> = run_with_workers(workers, |parallel| {
        if parallel && b.ncols() > 1 {
            (0..b.ncols()).into_par_iter().map(solve_column).collect()
        } else {
            (0..b.ncols()).map(solve_column).collect()
        }
    });

    for (j, column) in columns.into_iter().enumerate() {
        let x_j = column?;
        // Store solution in the j-th column of x
        for i in 0..x_j.len() {
            x[[i, j]] = x_j[i];
        }
    }

    Ok(x)
}

// Convenience wrapper functions for backward compatibility

/// Solve linear system using default thread count
#[allow(dead_code)]
pub fn solve_default<F>(a: &ArrayView2<F>, b: &ArrayView1<F>) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + One + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    solve(a, b, None)
}

/// Compute least-squares solution using default thread count
#[allow(dead_code)]
pub fn lstsq_default<F>(a: &ArrayView2<F>, b: &ArrayView1<F>) -> LinalgResult<LstsqResult<F>>
where
    F: Float + NumAssign + Sum + One + scirs2_core::ndarray::ScalarOperand + Send + Sync + 'static,
{
    lstsq(a, b, None)
}

/// Solve multiple linear systems using default thread count
#[allow(dead_code)]
pub fn solve_multiple_default<F>(a: &ArrayView2<F>, b: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + One + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    solve_multiple(a, b, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_solve() {
        // Identity matrix
        let a = array![[1.0, 0.0], [0.0, 1.0]];
        let b = array![2.0, 3.0];
        let x =
            solve(&a.view(), &b.view(), None).expect("Solve should succeed for identity matrix");
        assert_relative_eq!(x[0], 2.0);
        assert_relative_eq!(x[1], 3.0);

        // General 2x2 matrix
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![5.0, 11.0];
        let x =
            solve(&a.view(), &b.view(), None).expect("Solve should succeed for this test system");
        assert_relative_eq!(x[0], 1.0);
        assert_relative_eq!(x[1], 2.0);
    }

    #[test]
    fn test_solve_triangular_lower() {
        // Lower triangular system
        let a = array![[1.0, 0.0], [2.0, 3.0]];
        let b = array![2.0, 8.0];
        let x = solve_triangular(&a.view(), &b.view(), true, false)
            .expect("Lower triangular solve should succeed");
        assert_relative_eq!(x[0], 2.0);
        assert_relative_eq!(x[1], 4.0 / 3.0);

        // With unit diagonal
        let a = array![[1.0, 0.0], [2.0, 1.0]];
        let b = array![2.0, 6.0];
        let x = solve_triangular(&a.view(), &b.view(), true, true)
            .expect("Upper triangular solve should succeed");
        assert_relative_eq!(x[0], 2.0);
        assert_relative_eq!(x[1], 2.0);
    }

    #[test]
    fn test_solve_triangular_upper() {
        // Upper triangular system
        let a = array![[3.0, 2.0], [0.0, 1.0]];
        let b = array![8.0, 2.0];
        let x = solve_triangular(&a.view(), &b.view(), false, false)
            .expect("Lower triangular unit diagonal solve should succeed");
        assert_relative_eq!(x[0], 4.0 / 3.0);
        assert_relative_eq!(x[1], 2.0);

        // With unit diagonal
        let a = array![[1.0, 2.0], [0.0, 1.0]];
        let b = array![6.0, 2.0];
        let x = solve_triangular(&a.view(), &b.view(), false, true)
            .expect("Upper triangular unit diagonal solve should succeed");
        assert_relative_eq!(x[0], 2.0);
        assert_relative_eq!(x[1], 2.0);
    }

    #[test]
    fn test_lstsq_overdetermined_full_rank() {
        // Full column rank overdetermined system: fitting y = a + b*x through
        // (1,6), (2,9), (3,12), an exact line y = 3 + 3x.
        let a = array![[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
        let b = array![6.0, 9.0, 12.0];
        let result = lstsq(&a.view(), &b.view(), None).expect("lstsq should succeed");

        assert_eq!(
            result.rank, 2,
            "well-conditioned 3x2 system must be full column rank"
        );
        assert_relative_eq!(result.x[0], 3.0, epsilon = 1e-8);
        assert_relative_eq!(result.x[1], 3.0, epsilon = 1e-8);
        assert!(result.residuals < 1e-10);
    }

    #[test]
    fn test_lstsq_overdetermined_rank_deficient_reports_true_rank() {
        // Overdetermined (3 rows, 2 cols) but RANK-DEFICIENT: column 2 is
        // exactly twice column 1, so `a` has rank 1, not 2. The old code
        // unconditionally reported `rank = a.ncols() = 2` and ran back
        // substitution against a (near-)singular R; the real rank must be
        // detected via singular values, exactly like the underdetermined
        // branch already did.
        let a = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
        // b lies exactly in the (rank-1) column space of `a` (b = 1 * column 1).
        let b = array![1.0, 2.0, 3.0];

        let result = lstsq(&a.view(), &b.view(), None).expect("lstsq should succeed");

        assert_eq!(
            result.rank, 1,
            "rank-deficient 3x2 matrix (col2 = 2*col1) must report rank 1, not ncols=2"
        );

        // The solution must still actually (approximately) solve the system,
        // and the residual must be (near) zero since b is exactly reachable.
        assert!(result.residuals < 1e-10, "residuals={}", result.residuals);
        for i in 0..3 {
            let ax_i: f64 = (0..2).map(|j| a[[i, j]] * result.x[j]).sum();
            assert_relative_eq!(ax_i, b[i], epsilon = 1e-6);
        }

        // Minimum-norm solution for this exact rank-1 system is (0.2, 0.4)
        // (the unique least-squares solution among all x with A x = b that
        // minimizes ||x||_2), which the SVD-based fallback path computes.
        assert_relative_eq!(result.x[0], 0.2, epsilon = 1e-6);
        assert_relative_eq!(result.x[1], 0.4, epsilon = 1e-6);
    }
}
