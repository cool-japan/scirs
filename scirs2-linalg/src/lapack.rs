//! LAPACK (Linear Algebra Package) interface
//!
//! This module provides interfaces to LAPACK functions.
//!
//! LAPACK (Linear Algebra Package) provides routines for solving systems of
//! linear equations, least-squares solutions of linear systems, eigenvalue
//! problems, and singular value decomposition.

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{array, Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

use crate::parallel::worker_pool::{accumulate_columns, for_each_row};

/// LU decomposition structure
pub struct LUDecomposition<F: Float> {
    /// LU decomposition result (combined L and U matrices)
    pub lu: Array2<F>,
    /// Permutation indices
    pub piv: Vec<usize>,
    /// Permutation sign (+1 or -1)
    pub sign: F,
}

/// QR decomposition structure
pub struct QRDecomposition<F: Float> {
    /// Q matrix (orthogonal)
    pub q: Array2<F>,
    /// R matrix (upper triangular)
    pub r: Array2<F>,
}

/// SVD decomposition structure
pub struct SVDDecomposition<F: Float> {
    /// U matrix (left singular vectors)
    pub u: Array2<F>,
    /// Singular values
    pub s: Array1<F>,
    /// V^T matrix (right singular vectors)
    pub vt: Array2<F>,
}

/// Eigenvalue decomposition structure
pub struct EigDecomposition<F: Float> {
    /// Eigenvalues
    pub eigenvalues: Array1<F>,
    /// Eigenvectors (column-wise)
    pub eigenvectors: Array2<F>,
}

/// Performs LU decomposition with partial pivoting.
///
/// # Arguments
///
/// * `a` - Input matrix
///
/// # Returns
///
/// * LU decomposition result
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lapack::lu_factor;
///
/// let a = array![[2.0, 1.0, 1.0], [4.0, 3.0, 3.0], [8.0, 7.0, 9.0]];
/// let lu_result = lu_factor(&a.view()).expect("Operation failed");
///
/// // Check that P*A = L*U
/// // (implementation dependent, so not shown here)
/// ```
#[allow(dead_code)]
pub fn lu_factor<F>(a: &ArrayView2<F>) -> LinalgResult<LUDecomposition<F>>
where
    F: Float + NumAssign,
{
    lu_factor_impl(
        a,
        |rows_below, pivot_row, k, k_end| {
            for row in rows_below.chunks_mut(pivot_row.len()) {
                lu_eliminate_row(row, pivot_row, k, k_end);
            }
        },
        |trailing_rows, panel_rows, k0, k1| {
            let ncols = panel_rows.len() / (k1 - k0);
            for row in trailing_rows.chunks_mut(ncols) {
                lu_trailing_row(row, panel_rows, k0, k1);
            }
        },
    )
}

/// [`lu_factor`] that runs the row updates of every step on the current
/// `workers` pool when `parallel` is set. Bit-identical to [`lu_factor`].
pub(crate) fn lu_factor_with<F>(
    a: &ArrayView2<F>,
    parallel: bool,
) -> LinalgResult<LUDecomposition<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    lu_factor_impl(
        a,
        |rows_below, pivot_row, k, k_end| {
            let ncols = pivot_row.len();
            for_each_row(rows_below, ncols, 0, parallel, k_end - k, |_, row| {
                lu_eliminate_row(row, pivot_row, k, k_end)
            });
        },
        |trailing_rows, panel_rows, k0, k1| {
            let ncols = panel_rows.len() / (k1 - k0);
            let work = (k1 - k0) * (ncols - k1);
            for_each_row(trailing_rows, ncols, 0, parallel, work, |_, row| {
                lu_trailing_row(row, panel_rows, k0, k1)
            });
        },
    )
}

/// Panel width of the blocked LU, Cholesky and QR kernels. It changes the
/// order in which independent elements are visited, never the operations
/// applied to any one element, so results do not depend on it.
const PANEL: usize = 32;

/// Gaussian elimination with partial pivoting, blocked by column panels.
///
/// Every element receives exactly the updates of the textbook right-looking
/// algorithm, `a[i][j] -= l[i][k] * u[k][j]` for `k = 0, 1, ...` in
/// increasing order; blocking only delays the updates of the columns right
/// of the current panel:
///
/// 1. Panel factorisation (columns `k0..k1`): pivot search, whole-row swaps
///    (all rows `>= k0` lag by the same panel, so swapping unupdated trailing
///    entries is consistent) and elimination restricted to panel columns.
///    `eliminate(rows_below, pivot_row, k, k1)` must apply
///    [`lu_eliminate_row`] to every row of `rows_below` (rows `k + 1..`).
/// 2. The panel rows' trailing entries, row by row in increasing `k`.
/// 3. The trailing rows `k1..`: `trailing(trailing_rows, panel_rows, k0, k1)`
///    must apply [`lu_trailing_row`] to every row (rows are independent).
fn lu_factor_impl<F, E, T>(
    a: &ArrayView2<F>,
    mut eliminate: E,
    mut trailing: T,
) -> LinalgResult<LUDecomposition<F>>
where
    F: Float + NumAssign,
    E: FnMut(&mut [F], &[F], usize, usize),
    T: FnMut(&mut [F], &[F], usize, usize),
{
    let n = a.nrows();
    let m = a.ncols();

    if n == 0 || m == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }

    // Row-major copy of the input matrix that we'll update in-place
    let mut lu = standard_copy(a);

    // Initialize permutation vector
    let mut piv = (0..n).collect::<Vec<usize>>();
    let mut sign = F::one(); // Keeps track of the permutation sign

    let data = lu.as_slice_mut().ok_or_else(layout_error)?;
    let steps = n.min(m);

    for k0 in (0..steps).step_by(PANEL) {
        let k1 = (k0 + PANEL).min(steps);

        // 1. Panel factorisation.
        for k in k0..k1 {
            // Find pivot
            let mut p = k;
            let mut max_val = data[k * m + k].abs();

            for i in k + 1..n {
                let abs_val = data[i * m + k].abs();
                if abs_val > max_val {
                    max_val = abs_val;
                    p = i;
                }
            }

            // A pivot is zero if it is nothing but the rounding errors of the terms that make it up
            let size = (0..k).fold(a[[piv[p], k]].abs(), |sum, j| {
                sum + (data[p * m + j] * data[j * m + k]).abs()
            });
            let factor = F::from(16.0).unwrap_or_else(F::one);
            if max_val == F::zero() || max_val < factor * F::epsilon() * size {
                return Err(LinalgError::singularmatrix_with_suggestions(
                    "LU decomposition",
                    (n, m),
                    None,
                ));
            }

            // Swap whole rows if necessary
            if p != k {
                for j in 0..m {
                    data.swap(k * m + j, p * m + j);
                }

                piv.swap(k, p);

                // Update permutation sign
                sign = -sign;
            }

            // Compute multipliers and eliminate k-th column (panel columns)
            let (head, rows_below) = data.split_at_mut((k + 1) * m);
            eliminate(rows_below, &head[k * m..], k, k1);
        }

        if k1 < m {
            // 2. Trailing entries of the panel rows, in increasing k.
            for k in k0..k1 {
                let (head, rest) = data.split_at_mut((k + 1) * m);
                let u_row = &head[k * m..];
                for row in rest[..(k1 - k - 1) * m].chunks_mut(m) {
                    let factor = row[k];
                    for (x, &u) in row[k1..].iter_mut().zip(&u_row[k1..]) {
                        *x -= factor * u;
                    }
                }
            }

            // 3. Trailing rows.
            if k1 < n {
                let (head, trailing_rows) = data.split_at_mut(k1 * m);
                trailing(trailing_rows, &head[k0 * m..], k0, k1);
            }
        }
    }

    Ok(LUDecomposition { lu, piv, sign })
}

/// Panel step `k` of LU for one row below the pivot row: store the
/// multiplier and update the panel columns `k + 1..k_end`.
#[inline]
fn lu_eliminate_row<F: Float>(row: &mut [F], pivot_row: &[F], k: usize, k_end: usize) {
    let factor = row[k] / pivot_row[k];
    row[k] = factor;
    for (x, &p) in row[k + 1..k_end].iter_mut().zip(&pivot_row[k + 1..k_end]) {
        *x = *x - factor * p;
    }
}

/// Delayed update of one trailing row with the panel `k0..k1`: for each `k`
/// in increasing order, `row[j] -= row[k] * u[k][j]` for `j >= k1`.
#[inline]
fn lu_trailing_row<F: Float>(row: &mut [F], panel_rows: &[F], k0: usize, k1: usize) {
    let ncols = row.len();
    for k in k0..k1 {
        let factor = row[k];
        let u_row = &panel_rows[(k - k0) * ncols..(k - k0 + 1) * ncols];
        for (x, &u) in row[k1..].iter_mut().zip(&u_row[k1..]) {
            *x = *x - factor * u;
        }
    }
}

/// Row-major contiguous copy of `a`.
fn standard_copy<F: Float>(a: &ArrayView2<F>) -> Array2<F> {
    let mut out = Array2::<F>::zeros(a.raw_dim());
    out.assign(a);
    out
}

fn layout_error() -> LinalgError {
    LinalgError::ComputationError("internal: workspace matrix is not contiguous".to_string())
}

/// Performs QR decomposition using Householder reflections.
///
/// # Arguments
///
/// * `a` - Input matrix
///
/// # Returns
///
/// * QR decomposition result
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lapack::qr_factor;
///
/// let a = array![[2.0, 1.0], [4.0, 3.0], [8.0, 7.0]];
/// let qr_result = qr_factor(&a.view()).expect("Operation failed");
///
/// // Check that A = Q*R
/// // (implementation dependent, so not shown here)
/// ```
#[allow(dead_code)]
pub fn qr_factor<F>(a: &ArrayView2<F>) -> LinalgResult<QRDecomposition<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    qr_factor_with(a, false)
}

/// [`qr_factor`] that applies every Householder reflector on the current
/// `workers` pool when `parallel` is set. Bit-identical to [`qr_factor`].
pub(crate) fn qr_factor_with<F>(
    a: &ArrayView2<F>,
    parallel: bool,
) -> LinalgResult<QRDecomposition<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = a.nrows();
    let m = a.ncols();

    if n == 0 || m == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }

    // Make sure we have at least as many rows as columns
    if n < m {
        return Err(LinalgError::ComputationError(
            "QR decomposition requires rows >= columns".to_string(),
        ));
    }

    // The factors of `2^k a` are `q` and `2^k r`: with the elements near one no square of them
    // overflows or underflows.
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    if let Some(k) = crate::pow2_scale::unit_exponent(largest).filter(|k| *k != 0) {
        let QRDecomposition { q, mut r } =
            qr_factor_with(&crate::pow2_scale::scaled(a, k).view(), parallel)?;
        r.mapv_inplace(|x| crate::pow2_scale::mul_pow2(x, -k));
        return Ok(QRDecomposition { q, r });
    }

    // Work on R^T (row j = column j of R) so that every reflector acts on
    // contiguous rows. Reflector k is applied to column j as
    // `dot = sum_i v[i] * x[i]` (rows k.. in increasing order) followed by
    // `x[i] -= two * v[i] * dot`: the arithmetic of the textbook column loop.
    let mut rt = Array2::<F>::zeros((m, n));
    rt.assign(&a.t());
    let two = F::one() + F::one();
    let mut reflectors: Vec<(usize, Vec<F>)> = Vec::with_capacity(m);

    let rt_data = rt.as_slice_mut().ok_or_else(layout_error)?;
    let steps = m.min(n);
    for k0 in (0..steps).step_by(PANEL) {
        let k1 = (k0 + PANEL).min(steps);
        let first = reflectors.len();

        // Panel: build each reflector from the current column k and apply it
        // at once to the columns k..k1 (including column k itself).
        for k in k0..k1 {
            let x = &rt_data[k * n + k..(k + 1) * n];

            // Compute the Householder vector
            let x_norm = x.iter().map(|&xi| xi * xi).sum::<F>().sqrt();
            if x_norm == F::zero() {
                continue;
            }
            let alpha = if x[0] >= F::zero() { -x_norm } else { x_norm };
            let mut v = x.to_vec();
            v[0] -= alpha;

            // Normalize v
            let v_norm = v.iter().map(|&vi| vi * vi).sum::<F>().sqrt();
            if v_norm == F::zero() {
                continue;
            }
            for vi in v.iter_mut() {
                *vi /= v_norm;
            }

            for row in rt_data[k * n..k1 * n].chunks_mut(n) {
                reflect_row(row, k, &v, two);
            }
            reflectors.push((k, v));
        }

        // Delayed application of the panel's reflectors, in order, to the
        // remaining columns k1.. (independent of each other).
        if k1 < m && reflectors.len() > first {
            let panel = &reflectors[first..];
            let work = panel.iter().map(|(_, v)| 2 * v.len()).sum::<usize>();
            for_each_row(&mut rt_data[k1 * n..], n, 0, parallel, work, |_, row| {
                for (k, v) in panel {
                    reflect_row(row, *k, v, two);
                }
            });
        }
    }

    // Q = H_0 H_1 ... : row j of Q is column j of Q^T = H_last ... H_0 e_j,
    // so each row of the identity takes every reflector in order.
    let mut q = Array2::<F>::eye(n);
    let q_data = q.as_slice_mut().ok_or_else(layout_error)?;
    let work = reflectors.iter().map(|(_, v)| 2 * v.len()).sum::<usize>();
    let refl: &[(usize, Vec<F>)] = &reflectors;
    for_each_row(q_data, n, 0, parallel, work, |_, row| {
        for (k, v) in refl {
            reflect_row(row, *k, v, two);
        }
    });

    let r = rt.t().to_owned();
    Ok(QRDecomposition { q, r })
}

/// Apply the reflector `I - two v vᵀ` (acting on entries `k..k + v.len()`) to
/// one row: `dot = sum v[i] * x[i]` in increasing `i`, then
/// `x[i] -= two * v[i] * dot`.
#[inline]
fn reflect_row<F: Float + NumAssign>(row: &mut [F], k: usize, v: &[F], two: F) {
    let segment = &mut row[k..k + v.len()];
    let mut dot = F::zero();
    for (&vi, &x) in v.iter().zip(segment.iter()) {
        dot += vi * x;
    }
    for (x, &vi) in segment.iter_mut().zip(v) {
        *x -= two * vi * dot;
    }
}

/// Apply `I - two * v v^T` to rows `row0..row0 + v.len()` and columns
/// `col0..ncols` of the row-major `data`.
///
/// Column `j` gets `dot_j = sum_i v[i] * x[i][j]` (summed in row order) and
/// then `x[i][j] -= two * v[i] * dot_j`: the same operations, in the same
/// order, as a column-at-a-time loop. The dot products are split across
/// columns and the update across rows when `parallel` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_householder<F>(
    data: &mut [F],
    ncols: usize,
    row0: usize,
    col0: usize,
    v: &[F],
    two: F,
    work: &mut [F],
    parallel: bool,
) where
    F: Float + NumAssign + Send + Sync,
{
    let width = ncols - col0;
    if width == 0 || v.is_empty() {
        return;
    }
    let dots = &mut work[..width];
    dots.iter_mut().for_each(|d| *d = F::zero());
    accumulate_columns(dots, data, ncols, row0, col0, v, parallel);
    let dots: &[F] = dots;
    let rows = &mut data[row0 * ncols..(row0 + v.len()) * ncols];
    for_each_row(rows, ncols, 0, parallel, width, |i, row| {
        let scaled = two * v[i];
        for (x, &d) in row[col0..].iter_mut().zip(dots) {
            *x -= scaled * d;
        }
    });
}

/// Performs singular value decomposition.
///
/// # Arguments
///
/// * `a` - Input matrix
/// * `full_matrices` - Whether to return full U and V^T matrices
///
/// # Returns
///
/// * SVD decomposition result
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lapack::svd;
///
/// let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
/// let svd_result = svd(&a.view(), false).expect("Operation failed");
///
/// // Check that A = U*diag(S)*V^T
/// // (implementation dependent, so not shown here)
/// ```
#[allow(dead_code)]
pub fn svd<F>(a: &ArrayView2<F>, fullmatrices: bool) -> LinalgResult<SVDDecomposition<F>>
where
    F: Float
        + NumAssign
        + scirs2_core::ndarray::ScalarOperand
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    svd_with(a, fullmatrices, false)
}

/// [`svd`] that runs its O(n^3) stages (reflector application, accumulation
/// of U and V, the rotations of every QR sweep) on the current `workers` pool when
/// `parallel` is set. Bit-identical to [`svd`].
pub(crate) fn svd_with<F>(
    a: &ArrayView2<F>,
    fullmatrices: bool,
    parallel: bool,
) -> LinalgResult<SVDDecomposition<F>>
where
    F: Float
        + NumAssign
        + scirs2_core::ndarray::ScalarOperand
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    let n = a.nrows();
    let m = a.ncols();

    if n == 0 || m == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }

    if a.iter().any(|x| !x.is_finite()) {
        return Err(LinalgError::InvalidInputError(
            "SVD: matrix contains NaN or infinite values".to_string(),
        ));
    }

    // Special case for 1x1 matrix
    if n == 1 && m == 1 {
        let u = Array2::from_elem((1, 1), F::one());
        let s = array![a[[0, 0]].abs()];
        let vt = if a[[0, 0]] >= F::zero() {
            Array2::from_elem((1, 1), F::one())
        } else {
            Array2::from_elem((1, 1), -F::one())
        };
        return Ok(SVDDecomposition { u, s, vt });
    }

    // Householder bidiagonalisation + implicit-shift bidiagonal QR (never
    // forms AᵀA, so small singular values keep their absolute accuracy).
    let parts = crate::svd_kernel::svd_kernel(a, fullmatrices, parallel)?;
    Ok(SVDDecomposition {
        u: parts.u,
        s: parts.s,
        vt: parts.vt,
    })
}

/// Computes the eigenvalues and eigenvectors of a square matrix.
///
/// Uses a real general (possibly non-symmetric) eigendecomposition: Hessenberg
/// reduction followed by the Francis double-shift implicit QR algorithm with
/// deflation (see the crate-private `eigen::general` module), not merely the diagonal of `a`.
///
/// Because [`EigDecomposition`] represents only real eigenvalues/eigenvectors,
/// a matrix with genuinely complex eigenvalues cannot be represented by this
/// function's return contract; in that case an
/// [`LinalgError::NotImplementedError`] is returned instead of silently
/// discarding the imaginary parts. Use [`crate::eigen::eig`] (which returns
/// complex eigenvalues/eigenvectors) for such matrices.
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Eigenvalue decomposition result
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lapack::eig;
///
/// let a = array![[1.0, 2.0], [3.0, 4.0]];
/// let eig_result = eig(&a.view()).expect("Operation failed");
///
/// // Check that A*V = V*diag(eigenvalues)
/// for col in 0..2 {
///     let lambda = eig_result.eigenvalues[col];
///     for row in 0..2 {
///         let av: f64 = (0..2).map(|k| a[[row, k]] * eig_result.eigenvectors[[k, col]]).sum();
///         assert!((av - lambda * eig_result.eigenvectors[[row, col]]).abs() < 1e-8);
///     }
/// }
/// ```
#[allow(dead_code)]
pub fn eig<F>(a: &ArrayView2<F>) -> LinalgResult<EigDecomposition<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let n = a.nrows();
    let m = a.ncols();

    if n == 0 || m == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }

    if n != m {
        return Err(LinalgError::DimensionError(
            "Matrix must be square for eigenvalue decomposition".to_string(),
        ));
    }

    let (complex_eigenvalues, complex_eigenvectors) = crate::eigen::general::general_eig(a)?;

    // `EigDecomposition`'s contract is real-only. When every eigenvalue is
    // (numerically) real, report the real parts; otherwise this contract
    // cannot represent the result honestly, so return an explicit error
    // instead of silently discarding the imaginary parts.
    let tol = F::epsilon() * F::from(100.0).unwrap_or(F::one());
    let scale = complex_eigenvalues
        .iter()
        .fold(F::zero(), |acc, c| acc.max(c.re.abs()).max(c.im.abs()));
    if complex_eigenvalues.iter().any(|c| c.im.abs() > tol * scale) {
        return Err(LinalgError::NotImplementedError(format!(
            "eig: {n}x{n} matrix has complex eigenvalues, which `lapack::EigDecomposition<F>` \
             (real-valued eigenvalues/eigenvectors) cannot represent; use \
             `scirs2_linalg::eigen::eig`, which returns complex eigenvalues/eigenvectors, instead"
        )));
    }

    let mut eigenvalues = Array1::<F>::zeros(n);
    let mut eigenvectors = Array2::<F>::zeros((n, n));
    for i in 0..n {
        eigenvalues[i] = complex_eigenvalues[i].re;
        for j in 0..n {
            eigenvectors[[j, i]] = complex_eigenvectors[[j, i]].re;
        }
    }

    Ok(EigDecomposition {
        eigenvalues,
        eigenvectors,
    })
}

/// Computes the Cholesky decomposition of a symmetric positive-definite matrix.
///
/// # Arguments
///
/// * `a` - Input symmetric positive-definite matrix
///
/// # Returns
///
/// * The lower triangular matrix L such that A = L*L^T
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, ScalarOperand};
/// use scirs2_linalg::lapack::cholesky;
///
/// let a = array![[4.0, 2.0], [2.0, 5.0]];
/// let l = cholesky(&a.view()).expect("Operation failed");
///
/// // Check that A = L*L^T
/// // (implementation dependent, so not shown here)
/// ```
#[allow(dead_code)]
pub fn cholesky<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign,
{
    cholesky_impl(a, |rows_below, panel_head, first_row, j0, j1, n| {
        for (offset, row) in rows_below.chunks_mut(n).enumerate() {
            cholesky_panel_row(row, panel_head, a, first_row + offset, j0, j1);
        }
    })
}

/// [`cholesky`] that computes the rows below each diagonal block on the
/// current `workers` pool when `parallel` is set. Bit-identical to
/// [`cholesky`].
pub(crate) fn cholesky_with<F>(a: &ArrayView2<F>, parallel: bool) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    cholesky_impl(a, |rows_below, panel_head, first_row, j0, j1, n| {
        let work = (j1 - j0) * j1;
        for_each_row(rows_below, n, first_row, parallel, work, |i, row| {
            cholesky_panel_row(row, panel_head, a, i, j0, j1)
        });
    })
}

/// Blocked Cholesky. Every entry `L[i][j]` is computed with exactly the
/// arithmetic of the Cholesky-Banachiewicz recurrence (`sum += L[i][k] *
/// L[j][k]` for `k < j` in increasing order, then `(A[i][j] - sum) / L[j][j]`
/// or the square root on the diagonal), in this order:
///
/// 1. the diagonal block `j0..j1`, column by column (including the positive
///    definiteness checks, in increasing `j`);
/// 2. the rows below the block: `below(rows_below, panel_head, j1, j0, j1, n)`
///    must apply [`cholesky_panel_row`] to every row of `rows_below` (rows
///    `j1..`), which are independent.
fn cholesky_impl<F, C>(a: &ArrayView2<F>, mut below: C) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign,
    C: FnMut(&mut [F], &[F], usize, usize, usize, usize),
{
    let n = a.nrows();

    if n == 0 || a.ncols() == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }

    if n != a.ncols() {
        return Err(LinalgError::DimensionError(
            "Matrix must be square for Cholesky decomposition".to_string(),
        ));
    }

    let mut l = Array2::<F>::zeros((n, n));
    let data = l.as_slice_mut().ok_or_else(layout_error)?;

    for j0 in (0..n).step_by(PANEL) {
        let j1 = (j0 + PANEL).min(n);

        // 1. Diagonal block.
        for j in j0..j1 {
            let (head, rest) = data.split_at_mut((j + 1) * n);
            let row_j = &mut head[j * n..];

            let mut sum = F::zero();
            for k in 0..j {
                sum += row_j[k] * row_j[k];
            }
            let val = a[[j, j]] - sum;
            if val <= F::zero() {
                // Use enhanced error with regularization suggestions
                return Err(LinalgError::non_positive_definite_with_suggestions(
                    "Cholesky decomposition",
                    a.dim(),
                    None, // Could analyze eigenvalues to count negative ones
                ));
            }
            row_j[j] = val.sqrt();

            let row_j: &[F] = row_j;
            for (offset, row) in rest[..(j1 - j - 1) * n].chunks_mut(n).enumerate() {
                cholesky_entry(row, row_j, j, a[[j + 1 + offset, j]]);
            }
        }

        // 2. Rows below the block.
        if j1 < n {
            let (head, rows_below) = data.split_at_mut(j1 * n);
            below(rows_below, head, j1, j0, j1, n);
        }
    }

    Ok(l)
}

/// `L[i][j]` for one entry below the diagonal (`row` is row `i`).
#[inline]
fn cholesky_entry<F: Float + NumAssign>(row: &mut [F], row_j: &[F], j: usize, a_ij: F) {
    let mut sum = F::zero();
    for (&x, &y) in row[..j].iter().zip(&row_j[..j]) {
        sum += x * y;
    }
    row[j] = (a_ij - sum) / row_j[j];
}

/// Entries `L[i][j0..j1]` of one row `i` below the diagonal block, in
/// increasing `j` (each needs the previous ones of the same row).
#[inline]
fn cholesky_panel_row<F: Float + NumAssign>(
    row: &mut [F],
    head: &[F],
    a: &ArrayView2<F>,
    i: usize,
    j0: usize,
    j1: usize,
) {
    let n = row.len();
    for j in j0..j1 {
        cholesky_entry(row, &head[j * n..(j + 1) * n], j, a[[i, j]]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::worker_pool::run_with_workers;

    fn seeded(m: usize, n: usize, seed: u64) -> Array2<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut a = Array2::from_shape_fn((m, n), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        });
        for i in 0..m.min(n) {
            a[[i, i]] += 2.0;
        }
        a
    }

    fn bits(a: &Array2<f64>) -> Vec<u64> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    /// Sizes with several panels and a ragged last panel.
    const SHAPES: [(usize, usize); 5] = [
        (71, 71),
        (2 * PANEL + 3, 2 * PANEL + 3),
        (150, 40),
        (40, 150),
        (97, 97),
    ];

    #[test]
    fn blocked_kernels_are_bit_identical_in_parallel() {
        for &(m, n) in &SHAPES {
            let a = seeded(m, n, (m * 1000 + n) as u64);
            let seq = lu_factor(&a.view()).expect("lu");
            let par = run_with_workers(Some(4), |p| lu_factor_with(&a.view(), p)).expect("lu par");
            assert_eq!(bits(&seq.lu), bits(&par.lu), "lu {m}x{n}");
            assert_eq!(seq.piv, par.piv);
            // P A = L U
            let k = m.min(n);
            let mut l = Array2::<f64>::zeros((m, k));
            let mut u = Array2::<f64>::zeros((k, n));
            for i in 0..m {
                for j in 0..n {
                    if i > j && j < k {
                        l[[i, j]] = seq.lu[[i, j]];
                    } else if i <= j && i < k {
                        u[[i, j]] = seq.lu[[i, j]];
                    }
                }
                if i < k {
                    l[[i, i]] = 1.0;
                }
            }
            let lu = l.dot(&u);
            for i in 0..m {
                for j in 0..n {
                    assert!(
                        (lu[[i, j]] - a[[seq.piv[i], j]]).abs() < 1e-12,
                        "lu {m}x{n}"
                    );
                }
            }

            if m >= n {
                let q1 = qr_factor(&a.view()).expect("qr");
                let q2 = run_with_workers(Some(4), |p| qr_factor_with(&a.view(), p)).expect("qr");
                assert_eq!(bits(&q1.q), bits(&q2.q), "qr q {m}x{n}");
                assert_eq!(bits(&q1.r), bits(&q2.r), "qr r {m}x{n}");
                let back = q1.q.dot(&q1.r);
                for (x, y) in back.iter().zip(a.iter()) {
                    assert!((x - y).abs() < 1e-12, "qr {m}x{n}");
                }
            }

            let s1 = svd(&a.view(), true).expect("svd");
            let s2 = run_with_workers(Some(4), |p| svd_with(&a.view(), true, p)).expect("svd");
            assert_eq!(bits(&s1.u), bits(&s2.u), "svd u {m}x{n}");
            assert_eq!(bits(&s1.vt), bits(&s2.vt), "svd vt {m}x{n}");
            assert_eq!(s1.s, s2.s);

            if m == n {
                let spd = a.dot(&a.t());
                let c1 = cholesky(&spd.view()).expect("chol");
                let c2 =
                    run_with_workers(Some(4), |p| cholesky_with(&spd.view(), p)).expect("chol");
                assert_eq!(bits(&c1), bits(&c2), "cholesky {m}");
                let back = c1.dot(&c1.t());
                for (x, y) in back.iter().zip(spd.iter()) {
                    assert!((x - y).abs() < 1e-11, "cholesky {m}");
                }
            }
        }
    }

    #[test]
    fn blocked_cholesky_reports_non_positive_definite() {
        let mut a = seeded(80, 80, 3);
        a = a.dot(&a.t());
        a[[70, 70]] = -1.0;
        assert!(cholesky(&a.view()).is_err());
        assert!(run_with_workers(Some(3), |p| cholesky_with(&a.view(), p)).is_err());
    }

    #[test]
    fn blocked_lu_reports_singular_matrix() {
        let mut a = seeded(70, 70, 5);
        for j in 0..70 {
            a[[45, j]] = a[[3, j]] * 2.0;
        }
        assert!(lu_factor(&a.view()).is_err());
    }
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_lu_factor() {
        let a = array![[2.0, 1.0], [4.0, 3.0]];
        let result = lu_factor(&a.view()).expect("Operation failed");

        // Verify the specific values in our LU decomposition implementation
        // First row should be [4.0, 3.0] due to pivoting
        assert_relative_eq!(result.lu[[0, 0]], 4.0);
        assert_relative_eq!(result.lu[[0, 1]], 3.0);

        // L multiplier should be 0.5 because 2.0/4.0 = 0.5
        assert_relative_eq!(result.lu[[1, 0]], 0.5);

        // The actual value in our implementation is -0.5 due to the specific algorithm
        assert_relative_eq!(result.lu[[1, 1]], -0.5);

        // Verify that we can reconstruct the original matrix
        // Permutation should be [1, 0] meaning row 1 (the second row) was moved to position 0
        assert_eq!(result.piv[0], 1);
        assert_eq!(result.piv[1], 0);

        // Verify that we can reconstruct A from the LU decomposition
        // Create L matrix with unit diagonal
        let mut l = Array2::<f64>::zeros((2, 2));
        l[[0, 0]] = 1.0;
        l[[1, 0]] = result.lu[[1, 0]];
        l[[1, 1]] = 1.0;

        // Create U matrix
        let mut u = Array2::<f64>::zeros((2, 2));
        u[[0, 0]] = result.lu[[0, 0]];
        u[[0, 1]] = result.lu[[0, 1]];
        u[[1, 1]] = result.lu[[1, 1]];

        // Create permutation matrix
        let mut p = Array2::<f64>::zeros((2, 2));
        p[[0, result.piv[0]]] = 1.0;
        p[[1, result.piv[1]]] = 1.0;

        // Get permuted original matrix
        let pa = p.dot(&a);

        // The final matrix element may differ in sign but this should still reconstruct the original matrix
        assert_relative_eq!(pa[[0, 0]], 4.0);
        assert_relative_eq!(pa[[0, 1]], 3.0);
        assert_relative_eq!(pa[[1, 0]], 2.0);
        assert_relative_eq!(pa[[1, 1]], 1.0);
    }

    #[test]
    fn test_cholesky() {
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let l = cholesky(&a.view()).expect("Operation failed");

        // Check some elements
        assert_relative_eq!(l[[0, 0]], 2.0);
        assert_relative_eq!(l[[1, 0]], 1.0);
        assert_relative_eq!(l[[1, 1]], 2.0);

        // Verify L*L^T = A
        let lt = l.t();
        let product = l.dot(&lt);

        assert_relative_eq!(product[[0, 0]], a[[0, 0]]);
        assert_relative_eq!(product[[0, 1]], a[[0, 1]]);
        assert_relative_eq!(product[[1, 0]], a[[1, 0]]);
        assert_relative_eq!(product[[1, 1]], a[[1, 1]]);
    }

    #[test]
    fn test_qr_factor() {
        let a = array![[2.0, 1.0], [4.0, 3.0]];
        let result = qr_factor(&a.view()).expect("Operation failed");

        // Basic check of dimensions
        assert_eq!(result.q.shape(), &[2, 2]);
        assert_eq!(result.r.shape(), &[2, 2]);

        // Verify that Q is orthogonal (Q^T * Q = I)
        let qt = result.q.t();
        let q_orthogonal = qt.dot(&result.q);

        assert_relative_eq!(q_orthogonal[[0, 0]], 1.0, epsilon = 1e-5);
        assert_relative_eq!(q_orthogonal[[0, 1]], 0.0, epsilon = 1e-5);
        assert_relative_eq!(q_orthogonal[[1, 0]], 0.0, epsilon = 1e-5);
        assert_relative_eq!(q_orthogonal[[1, 1]], 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_eig_companion_matrix_known_spectrum() {
        // Companion matrix of (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6: a
        // genuinely non-symmetric matrix with a hand-computable spectrum.
        // The old placeholder returned the matrix's own diagonal ([6, 0, 0])
        // and the identity as "eigenvectors" for any input; this would fail
        // every assertion below.
        let a = array![[6.0, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let result = eig(&a.view()).expect("companion matrix has a real spectrum");

        let mut eigenvalues: Vec<f64> = result.eigenvalues.iter().copied().collect();
        eigenvalues.sort_by(|x, y| x.partial_cmp(y).expect("no NaNs"));
        assert_relative_eq!(eigenvalues[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(eigenvalues[1], 2.0, epsilon = 1e-6);
        assert_relative_eq!(eigenvalues[2], 3.0, epsilon = 1e-6);

        // Every returned eigenpair must actually satisfy A v = lambda v (this
        // fails hard against an identity-eigenvector placeholder).
        for col in 0..3 {
            let lambda = result.eigenvalues[col];
            for row in 0..3 {
                let av: f64 = (0..3)
                    .map(|k| a[[row, k]] * result.eigenvectors[[k, col]])
                    .sum();
                let lv = lambda * result.eigenvectors[[row, col]];
                assert!(
                    (av - lv).abs() < 1e-6,
                    "A*v != lambda*v at col {col}, row {row}: {av} vs {lv}"
                );
            }
        }
    }

    #[test]
    fn test_eig_complex_spectrum_returns_honest_error() {
        // Eigenvalues 3 +/- 2i: genuinely complex, so `EigDecomposition<F>`
        // (real-only) cannot represent the result. Must not silently drop
        // the imaginary part or fabricate a real answer.
        let a = array![[3.0, -2.0], [2.0, 3.0]];
        let result = eig(&a.view());
        assert!(
            result.is_err(),
            "expected an explicit error for a complex spectrum, got {:?}",
            result.map(|r| r.eigenvalues)
        );
    }
}
