//! Control theory linear algebra computations.
//!
//! Provides:
//! - Continuous Lyapunov equation: `AX + XAᵀ + Q = 0`
//! - Discrete Lyapunov equation: `AXAᵀ - X + Q = 0`
//! - Continuous algebraic Riccati equation (CARE): `AᵀX + XA - XBR⁻¹BᵀX + Q = 0`
//! - Discrete algebraic Riccati equation (DARE): `AᵀXA - X - AᵀXB(R + BᵀXB)⁻¹BᵀXA + Q = 0`
//! - Controllability matrix and Gramian
//! - Observability matrix and Gramian
//! - Balanced truncation model reduction
//!
//! # References
//! - Golub & Van Loan, *Matrix Computations*, 4th ed., Ch. 7.7
//! - Skogestad & Postlethwaite, *Multivariable Feedback Design*, 2nd ed.
//! - Zhou, Doyle & Glover, *Robust and Optimal Control*, Ch. 16

use crate::equation_kernels::{balance, narrow, widen};
use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::{Debug, Display};
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Trait alias
// ---------------------------------------------------------------------------

/// Trait alias for floating-point scalars used throughout this module.
pub trait CtrlFloat:
    Float + NumAssign + Sum + ScalarOperand + Debug + Display + Send + Sync + 'static
{
}
impl<F> CtrlFloat for F where
    F: Float + NumAssign + Sum + ScalarOperand + Debug + Display + Send + Sync + 'static
{
}

// ---------------------------------------------------------------------------
// Internal dense matrix utilities (Vec<Vec<F>> based for solver internals)
// ---------------------------------------------------------------------------

/// Solve a dense n×n linear system Ax = b via Gaussian elimination with partial pivoting.
fn solve_linear<F: CtrlFloat>(a: &[Vec<F>], b: &[F], n: usize) -> LinalgResult<Vec<F>> {
    let mut aug: Vec<Vec<F>> = a
        .iter()
        .zip(b.iter())
        .map(|(row, &bi)| {
            let mut r = row.clone();
            r.push(bi);
            r
        })
        .collect();

    let eps = F::epsilon() * F::from(1_000.0).unwrap_or(F::one());

    for col in 0..n {
        let pivot_row = (col..n)
            .max_by(|&r1, &r2| {
                aug[r1][col]
                    .abs()
                    .partial_cmp(&aug[r2][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        aug.swap(col, pivot_row);

        let pivot = aug[col][col];
        if pivot.abs() < eps {
            return Err(LinalgError::SingularMatrixError(
                "Singular system in solve_linear (control_theory)".into(),
            ));
        }
        let inv_pivot = F::one() / pivot;
        for elem in aug[col].iter_mut() {
            *elem *= inv_pivot;
        }
        for i in 0..n {
            if i != col {
                let factor = aug[i][col];
                if factor == F::zero() {
                    continue;
                }
                let col_row = aug[col].clone();
                for (j, &v) in col_row.iter().enumerate() {
                    aug[i][j] -= factor * v;
                }
            }
        }
    }
    Ok(aug.iter().map(|row| row[n]).collect())
}

// ---------------------------------------------------------------------------
// Lyapunov Equation Solvers
// ---------------------------------------------------------------------------

/// Solve the **continuous Lyapunov equation**: `AX + XAᵀ + Q = 0`.
///
/// Forms the Kronecker-product linear system
/// `(I ⊗ A + A ⊗ I) vec(X) = −vec(Q)` and solves it via Gaussian elimination.
///
/// # Arguments
/// * `a` - Stable matrix A (n×n); all eigenvalues must have negative real part for
///   a unique solution to exist.
/// * `q` - Symmetric matrix Q (n×n).
///
/// # Returns
/// Symmetric solution matrix X (n×n).
///
/// # Errors
/// Returns `LinalgError::SingularMatrixError` if the Kronecker system is singular
/// (which occurs when A is not stable or has repeated eigenvalues summing to zero).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::lyapunov_continuous;
///
/// // Stable A: eigenvalues −1, −2
/// let a = array![[-1.0_f64, 0.0], [0.0, -2.0]];
/// let q = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let x = lyapunov_continuous(&a.view(), &q.view()).expect("lyapunov_continuous failed");
///
/// // Verify AX + XAᵀ + Q ≈ 0
/// let residual = a.dot(&x) + x.dot(&a.t()) + &q;
/// for &v in residual.iter() { assert!(v.abs() < 1e-10, "residual = {v}"); }
/// ```
pub fn lyapunov_continuous<F: CtrlFloat>(
    a: &ArrayView2<F>,
    q: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    check_square(a, "lyapunov_continuous: A")?;
    if q.nrows() != n || q.ncols() != n {
        return Err(LinalgError::ShapeError(
            "lyapunov_continuous: Q must be the same size as A".into(),
        ));
    }

    let n2 = n * n;
    // Build Kronecker system: K = (I ⊗ A) + (A ⊗ I)
    // Index mapping: vec(X) has index i*n + j  →  X[i][j]
    // (I ⊗ A)[i*n+k, i*n+j] = A[k][j]  for all i
    // (A ⊗ I)[i*n+k, j*n+k] = A[i][j]  for all k
    let mut kron: Vec<Vec<F>> = vec![vec![F::zero(); n2]; n2];
    for i in 0..n {
        for j in 0..n {
            // I ⊗ A contribution: row i*n+k, col i*n+j += A[k][j]
            for k in 0..n {
                kron[i * n + k][i * n + j] += a[[k, j]];
            }
            // A ⊗ I contribution: row i*n+k, col j*n+k += A[i][j]
            let a_ij = a[[i, j]];
            for k in 0..n {
                kron[i * n + k][j * n + k] += a_ij;
            }
        }
    }

    // RHS: −vec(Q)
    let rhs: Vec<F> = (0..n)
        .flat_map(|i| (0..n).map(move |j| -q[[i, j]]))
        .collect();

    let x_vec = solve_linear(&kron, &rhs, n2)?;

    let mut x = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            x[[i, j]] = x_vec[i * n + j];
        }
    }
    Ok(x)
}

/// Solve the **discrete Lyapunov (Stein) equation**: `AXAᵀ - X + Q = 0`.
///
/// Forms the Kronecker-product linear system
/// `(A ⊗ A − I ⊗ I) vec(X) = −vec(Q)` and solves via Gaussian elimination.
///
/// # Arguments
/// * `a` - Stable matrix A (n×n); spectral radius < 1 for unique solution.
/// * `q` - Symmetric matrix Q (n×n).
///
/// # Returns
/// Symmetric solution matrix X (n×n).
///
/// # Errors
/// Returns `LinalgError::SingularMatrixError` if the Kronecker system is singular.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::lyapunov_discrete;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 0.3]];
/// let q = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let x = lyapunov_discrete(&a.view(), &q.view()).expect("lyapunov_discrete failed");
///
/// // Verify A X Aᵀ - X + Q ≈ 0
/// let residual = a.dot(&x).dot(&a.t()) - &x + &q;
/// for &v in residual.iter() { assert!(v.abs() < 1e-10, "residual = {v}"); }
/// ```
pub fn lyapunov_discrete<F: CtrlFloat>(
    a: &ArrayView2<F>,
    q: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    check_square(a, "lyapunov_discrete: A")?;
    if q.nrows() != n || q.ncols() != n {
        return Err(LinalgError::ShapeError(
            "lyapunov_discrete: Q must be the same size as A".into(),
        ));
    }

    let n2 = n * n;
    // K = A ⊗ A − I
    // (A ⊗ A)[i*n+k, j*n+l] = A[i][j] * A[k][l]
    let mut kron: Vec<Vec<F>> = vec![vec![F::zero(); n2]; n2];
    for i in 0..n {
        for j in 0..n {
            let a_ij = a[[i, j]];
            for k in 0..n {
                for l in 0..n {
                    kron[i * n + k][j * n + l] += a_ij * a[[k, l]];
                }
            }
        }
    }
    // Subtract identity
    for i in 0..n2 {
        kron[i][i] -= F::one();
    }

    // RHS: −vec(Q)
    let rhs: Vec<F> = (0..n)
        .flat_map(|i| (0..n).map(move |j| -q[[i, j]]))
        .collect();

    let x_vec = solve_linear(&kron, &rhs, n2)?;

    let mut x = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            x[[i, j]] = x_vec[i * n + j];
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// Riccati Equation Solvers
// ---------------------------------------------------------------------------

/// Solve the **Continuous Algebraic Riccati Equation (CARE)**:
/// `AᵀX + XA − XBR⁻¹BᵀX + Q = 0`.
///
/// The invariant subspace of the Hamiltonian matrix comes from the matrix sign function, followed by
/// Newton's method.
///
/// # Arguments
/// * `a` - System matrix A (n×n)
/// * `b` - Input matrix B (n×m)
/// * `q` - State cost matrix Q (n×n), symmetric PSD
/// * `r` - Input cost matrix R (m×m), symmetric PD
///
/// # Returns
/// The symmetric positive semi-definite solution matrix X (n×n) that stabilizes the system.
///
/// # Errors
/// Returns `LinalgError` if no control stabilizes the system.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::riccati_continuous;
///
/// let a = array![[0.0_f64, 1.0], [-1.0, -1.0]];
/// let b = array![[0.0_f64], [1.0]];
/// let q = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let r = array![[1.0_f64]];
/// let x = riccati_continuous(&a.view(), &b.view(), &q.view(), &r.view())
///     .expect("riccati_continuous failed");
/// assert_eq!(x.nrows(), 2);
/// ```
pub fn riccati_continuous<F: CtrlFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    q: &ArrayView2<F>,
    r: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    let m = b.ncols();
    check_square(a, "riccati_continuous: A")?;
    if b.nrows() != n {
        return Err(LinalgError::ShapeError(
            "riccati_continuous: B must have n rows".into(),
        ));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LinalgError::ShapeError(
            "riccati_continuous: Q must be n×n".into(),
        ));
    }
    if r.nrows() != m || r.ncols() != m {
        return Err(LinalgError::ShapeError(
            "riccati_continuous: R must be m×m".into(),
        ));
    }

    crate::matrix_equations::solve_continuous_riccati(a, b, q, r)
}

/// Solve the **Discrete Algebraic Riccati Equation (DARE)**:
/// `AᵀXA − X − AᵀXB(R + BᵀXB)⁻¹BᵀXA + Q = 0`.
///
/// See [`crate::matrix_equations::solve_discrete_riccati`].
///
/// # Arguments
/// * `a` - System matrix A (n×n)
/// * `b` - Input matrix B (n×m)
/// * `q` - State cost matrix Q (n×n), symmetric PSD
/// * `r` - Input cost matrix R (m×m), symmetric PD
///
/// # Returns
/// The symmetric positive semi-definite solution matrix X (n×n) that stabilizes the system.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::riccati_discrete;
///
/// let a = array![[1.0_f64, 1.0], [0.0, 1.0]];
/// let b = array![[0.0_f64], [1.0]];
/// let q = array![[1.0_f64, 0.0], [0.0, 0.0]];
/// let r = array![[1.0_f64]];
/// let x = riccati_discrete(&a.view(), &b.view(), &q.view(), &r.view())
///     .expect("riccati_discrete failed");
/// assert_eq!(x.nrows(), 2);
/// ```
pub fn riccati_discrete<F: CtrlFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    q: &ArrayView2<F>,
    r: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    let m = b.ncols();
    check_square(a, "riccati_discrete: A")?;
    if b.nrows() != n {
        return Err(LinalgError::ShapeError(
            "riccati_discrete: B must have n rows".into(),
        ));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LinalgError::ShapeError(
            "riccati_discrete: Q must be n×n".into(),
        ));
    }
    if r.nrows() != m || r.ncols() != m {
        return Err(LinalgError::ShapeError(
            "riccati_discrete: R must be m×m".into(),
        ));
    }

    crate::matrix_equations::solve_discrete_riccati(a, b, q, r)
}

// ---------------------------------------------------------------------------
// Controllability & Observability
// ---------------------------------------------------------------------------

/// Compute the **controllability matrix** `C = [B, AB, A²B, …, A^{n-1}B]`.
///
/// # Arguments
/// * `a` - System matrix A (n×n)
/// * `b` - Input matrix B (n×m)
///
/// # Returns
/// Controllability matrix of shape (n, n·m).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::controllability_matrix;
///
/// let a = array![[0.0_f64, 1.0], [-2.0, -3.0]];
/// let b = array![[0.0_f64], [1.0]];
/// let ctrl = controllability_matrix(&a.view(), &b.view());
/// // Rank of ctrl equals 2 (fully controllable)
/// assert_eq!(ctrl.nrows(), 2);
/// assert_eq!(ctrl.ncols(), 2); // n*m = 2*1
/// ```
pub fn controllability_matrix<F: CtrlFloat>(a: &ArrayView2<F>, b: &ArrayView2<F>) -> Array2<F> {
    let n = a.nrows();
    let m = b.ncols();
    let total_cols = n * m;
    let mut result = Array2::<F>::zeros((n, total_cols));

    let mut ab = b.to_owned();
    for k in 0..n {
        // Copy A^k B into columns k*m .. (k+1)*m
        for i in 0..n {
            for j in 0..m {
                result[[i, k * m + j]] = ab[[i, j]];
            }
        }
        // Update: A^{k+1} B = A · (A^k B)
        let mut new_ab = Array2::<F>::zeros((n, m));
        for i in 0..n {
            for l in 0..n {
                let a_il = a[[i, l]];
                if a_il == F::zero() {
                    continue;
                }
                for j in 0..m {
                    new_ab[[i, j]] += a_il * ab[[l, j]];
                }
            }
        }
        ab = new_ab;
    }
    result
}

/// Compute the **observability matrix** `O = [C; CA; CA²; …; CA^{n-1}]`.
///
/// # Arguments
/// * `a` - System matrix A (n×n)
/// * `c` - Output matrix C (p×n)
///
/// # Returns
/// Observability matrix of shape (n·p, n).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::observability_matrix;
///
/// let a = array![[0.0_f64, 1.0], [-2.0, -3.0]];
/// let c = array![[1.0_f64, 0.0]];
/// let obs = observability_matrix(&a.view(), &c.view());
/// assert_eq!(obs.nrows(), 2); // n*p = 2*1
/// assert_eq!(obs.ncols(), 2);
/// ```
pub fn observability_matrix<F: CtrlFloat>(a: &ArrayView2<F>, c: &ArrayView2<F>) -> Array2<F> {
    let n = a.nrows();
    let p = c.nrows();
    let total_rows = n * p;
    let mut result = Array2::<F>::zeros((total_rows, n));

    let mut ca = c.to_owned();
    for k in 0..n {
        // Copy CA^k into rows k*p .. (k+1)*p
        for i in 0..p {
            for j in 0..n {
                result[[k * p + i, j]] = ca[[i, j]];
            }
        }
        // Update: CA^{k+1} = (CA^k) · A
        let mut new_ca = Array2::<F>::zeros((p, n));
        for i in 0..p {
            for l in 0..n {
                let ca_il = ca[[i, l]];
                if ca_il == F::zero() {
                    continue;
                }
                for j in 0..n {
                    new_ca[[i, j]] += ca_il * a[[l, j]];
                }
            }
        }
        ca = new_ca;
    }
    result
}

/// Compute the **controllability Gramian** by solving the continuous Lyapunov equation
/// `A Wc + Wc Aᵀ + BBᵀ = 0`.
///
/// Valid only when A is stable (all eigenvalues have strictly negative real parts).
///
/// # Arguments
/// * `a` - Stable system matrix A (n×n)
/// * `b` - Input matrix B (n×m)
///
/// # Returns
/// Controllability Gramian Wc (n×n).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::controllability_gramian;
///
/// let a = array![[-1.0_f64, 0.0], [0.0, -2.0]];
/// let b = array![[1.0_f64], [1.0]];
/// let wc = controllability_gramian(&a.view(), &b.view()).expect("gramian failed");
/// assert_eq!(wc.nrows(), 2);
/// ```
pub fn controllability_gramian<F: CtrlFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    let m = b.ncols();
    check_square(a, "controllability_gramian: A")?;
    if b.nrows() != n {
        return Err(LinalgError::ShapeError(
            "controllability_gramian: B must have n rows".into(),
        ));
    }

    // BBᵀ  (n×n)
    let mut bbt = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for k in 0..m {
            let b_ik = b[[i, k]];
            for j in 0..n {
                bbt[[i, j]] += b_ik * b[[j, k]];
            }
        }
    }

    lyapunov_continuous(a, &bbt.view())
}

/// Compute the **observability Gramian** by solving the continuous Lyapunov equation
/// `Aᵀ Wo + Wo A + CᵀC = 0`.
///
/// Valid only when A is stable.
///
/// # Arguments
/// * `a` - Stable system matrix A (n×n)
/// * `c` - Output matrix C (p×n)
///
/// # Returns
/// Observability Gramian Wo (n×n).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::observability_gramian;
///
/// let a = array![[-1.0_f64, 0.0], [0.0, -2.0]];
/// let c = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let wo = observability_gramian(&a.view(), &c.view()).expect("gramian failed");
/// assert_eq!(wo.nrows(), 2);
/// ```
pub fn observability_gramian<F: CtrlFloat>(
    a: &ArrayView2<F>,
    c: &ArrayView2<F>,
) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    let p = c.nrows();
    check_square(a, "observability_gramian: A")?;
    if c.ncols() != n {
        return Err(LinalgError::ShapeError(
            "observability_gramian: C must have n columns".into(),
        ));
    }

    // CᵀC  (n×n)
    let mut ctc = Array2::<F>::zeros((n, n));
    for k in 0..p {
        for i in 0..n {
            let c_ki = c[[k, i]];
            for j in 0..n {
                ctc[[i, j]] += c_ki * c[[k, j]];
            }
        }
    }

    // Solve Aᵀ Wo + Wo A + CᵀC = 0
    lyapunov_continuous(&a.t(), &ctc.view())
}

// ---------------------------------------------------------------------------
// Balanced Truncation
// ---------------------------------------------------------------------------

/// Result of a balanced truncation model reduction.
#[derive(Debug, Clone)]
pub struct BalancedTruncationResult<F: CtrlFloat> {
    /// Reduced-order system matrix Ar (r×r)
    pub a_r: Array2<F>,
    /// Reduced-order input matrix Br (r×m)
    pub b_r: Array2<F>,
    /// Reduced-order output matrix Cr (p×r)
    pub c_r: Array2<F>,
    /// Hankel singular values (sorted descending)
    pub hankel_singular_values: Array1<F>,
    /// Transformation matrix T with x ≈ T x_r (n×r)
    pub transform: Array2<F>,
}

/// Perform **balanced truncation** model reduction.
///
/// Computes controllability and observability Gramians, forms the balanced
/// realization, and truncates to order `r` by retaining the `r` largest Hankel
/// singular values.
///
/// # Arguments
/// * `a` - Stable system matrix A (n×n)
/// * `b` - Input matrix B (n×m)
/// * `c` - Output matrix C (p×n)
/// * `r` - Desired reduced order (r ≤ n)
///
/// # Returns
/// [`BalancedTruncationResult`] containing the reduced matrices and Hankel singular values.
///
/// # Errors
/// Returns `LinalgError` if the Gramian computations fail, if `r > n`, or if fewer than `r` states are
/// both controllable and observable.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::control_theory::balanced_truncation;
///
/// let a = array![[-1.0_f64, 0.0], [0.0, -10.0]];
/// let b = array![[1.0_f64], [1.0]];
/// let c = array![[1.0_f64, 1.0]];
/// let result = balanced_truncation(&a.view(), &b.view(), &c.view(), 1)
///     .expect("balanced_truncation failed");
/// assert_eq!(result.a_r.nrows(), 1);
/// assert_eq!(result.hankel_singular_values.len(), 2);
/// ```
pub fn balanced_truncation<F: CtrlFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    c: &ArrayView2<F>,
    r: usize,
) -> LinalgResult<BalancedTruncationResult<F>> {
    let n = a.nrows();
    check_square(a, "balanced_truncation: A")?;
    if b.nrows() != n {
        return Err(LinalgError::ShapeError(
            "balanced_truncation: B must have n rows".into(),
        ));
    }
    if c.ncols() != n {
        return Err(LinalgError::ShapeError(
            "balanced_truncation: C must have n columns".into(),
        ));
    }
    if r == 0 || r > n {
        return Err(LinalgError::ValueError(format!(
            "balanced_truncation: r={r} must be in 1..={n}"
        )));
    }

    let wc = controllability_gramian(a, b)?;
    let wo = observability_gramian(a, c)?;
    let balanced = balance(&widen(&wc.view()), &widen(&wo.view()), r)?;
    let (left, right) = (balanced.left.t(), &balanced.transform);
    let values = Array1::from(balanced.hankel_singular_values);
    Ok(BalancedTruncationResult {
        a_r: narrow(&left.dot(&widen(a)).dot(right)),
        b_r: narrow(&left.dot(&widen(b))),
        c_r: narrow(&widen(c).dot(right)),
        hankel_singular_values: values.mapv(|v| F::from(v).unwrap_or_else(F::nan)),
        transform: narrow(right),
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn check_square<F: CtrlFloat>(a: &ArrayView2<F>, ctx: &str) -> LinalgResult<usize> {
    let n = a.nrows();
    if n == 0 {
        return Err(LinalgError::DimensionError(format!(
            "{ctx}: matrix is empty"
        )));
    }
    if a.ncols() != n {
        return Err(LinalgError::ShapeError(format!(
            "{ctx}: matrix must be square"
        )));
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Backward-compatibility type alias for callers that import by the old path
// ---------------------------------------------------------------------------

/// Type alias for [`BalancedTruncationResult`] (for convenience).
pub type BtResult<F> = BalancedTruncationResult<F>;

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    // ------------------------------------------------------------------
    // Continuous Lyapunov
    // ------------------------------------------------------------------
    #[test]
    fn test_continuous_lyapunov_diagonal() {
        // Diagonal stable A → analytic solution
        // AX + XAᵀ + Q = 0  with A = diag(-1,-2), Q = I
        // Solution: X_ij = -Q_ij / (A_ii + A_jj)
        // X_11 = -1/(-1-1) = 0.5, X_22 = -1/(-2-2) = 0.25, X_12 = 0
        let a = array![[-1.0_f64, 0.0], [0.0, -2.0]];
        let q = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let x = lyapunov_continuous(&a.view(), &q.view()).expect("continuous_lyapunov failed");

        let expected = array![[0.5_f64, 0.0], [0.0, 0.25]];
        for i in 0..2 {
            for j in 0..2 {
                let diff = (x[[i, j]] - expected[[i, j]]).abs();
                assert!(
                    diff < 1e-10,
                    "Lyapunov solution mismatch at ({i},{j}): got {}, expected {}",
                    x[[i, j]],
                    expected[[i, j]]
                );
            }
        }

        // Residual check: AX + XAᵀ + Q ≈ 0
        let res = a.dot(&x) + x.dot(&a.t()) + &q;
        for &v in res.iter() {
            assert!(v.abs() < 1e-10, "Residual = {v}");
        }
    }

    #[test]
    fn test_discrete_lyapunov_residual() {
        // AXAᵀ - X + Q = 0
        let a = array![[0.5_f64, 0.1], [0.0, 0.3]];
        let q = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let x = lyapunov_discrete(&a.view(), &q.view()).expect("discrete_lyapunov failed");

        // Verify residual
        let res = a.dot(&x).dot(&a.t()) - &x + &q;
        for &v in res.iter() {
            assert!(v.abs() < 1e-8, "Discrete Lyapunov residual = {v}");
        }
    }

    // ------------------------------------------------------------------
    // Controllability matrix rank
    // ------------------------------------------------------------------
    #[test]
    fn test_controllability_matrix_rank() {
        // Fully controllable system: A = [[0,1],[-2,-3]], B = [[0],[1]]
        let a = array![[0.0_f64, 1.0], [-2.0, -3.0]];
        let b = array![[0.0_f64], [1.0]];
        let ctrl = controllability_matrix(&a.view(), &b.view());

        // ctrl = [B, AB] = [[0, 1], [1, -3]]
        assert_eq!(ctrl.nrows(), 2);
        assert_eq!(ctrl.ncols(), 2);

        // det(ctrl) = 0*(-3) - 1*1 = -1 ≠ 0  → full rank
        let det = ctrl[[0, 0]] * ctrl[[1, 1]] - ctrl[[0, 1]] * ctrl[[1, 0]];
        assert!(
            det.abs() > 1e-10,
            "Controllability matrix should be full rank, det = {det}"
        );
    }

    #[test]
    fn test_observability_matrix() {
        // Observable system: A = [[0,1],[-2,-3]], C = [[1,0]]
        let a = array![[0.0_f64, 1.0], [-2.0, -3.0]];
        let c = array![[1.0_f64, 0.0]];
        let obs = observability_matrix(&a.view(), &c.view());

        // obs = [C; CA] = [[1,0], [0,1]]
        assert_eq!(obs.nrows(), 2);
        assert_eq!(obs.ncols(), 2);

        // det([[1,0],[0,1]]) = 1 → full rank → observable
        let det = obs[[0, 0]] * obs[[1, 1]] - obs[[0, 1]] * obs[[1, 0]];
        assert!(
            det.abs() > 1e-10,
            "Observability matrix should be full rank, det = {det}"
        );
    }

    // ------------------------------------------------------------------
    // Controllability Gramian
    // ------------------------------------------------------------------
    #[test]
    fn test_controllability_gramian() {
        let a = array![[-1.0_f64, 0.0], [0.0, -2.0]];
        let b = array![[1.0_f64], [1.0]];
        let wc = controllability_gramian(&a.view(), &b.view()).expect("gramian failed");

        // Verify: A Wc + Wc Aᵀ + BBᵀ ≈ 0
        let bbt = b.dot(&b.t());
        let res = a.dot(&wc) + wc.dot(&a.t()) + &bbt;
        for &v in res.iter() {
            assert!(v.abs() < 1e-8, "Gramian Lyapunov residual = {v}");
        }
    }

    // ------------------------------------------------------------------
    // Balanced truncation
    // ------------------------------------------------------------------
    #[test]
    fn test_balanced_truncation_output_shapes() {
        let a = array![[-1.0_f64, 0.0], [0.0, -10.0]];
        let b = array![[1.0_f64], [1.0]];
        let c = array![[1.0_f64, 1.0]];
        let result =
            balanced_truncation(&a.view(), &b.view(), &c.view(), 1).expect("balanced_truncation");
        assert_eq!(result.a_r.nrows(), 1);
        assert_eq!(result.a_r.ncols(), 1);
        assert_eq!(result.b_r.nrows(), 1);
        assert_eq!(result.b_r.ncols(), 1);
        assert_eq!(result.c_r.nrows(), 1);
        assert_eq!(result.c_r.ncols(), 1);
        assert_eq!(result.hankel_singular_values.len(), 2);
        // HSV should be non-negative
        for &v in result.hankel_singular_values.iter() {
            assert!(v >= 0.0, "HSV must be non-negative, got {v}");
        }
    }
}
