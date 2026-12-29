//! Matrix roots and logarithm via Schur decomposition and Padé approximation
//!
//! Provides:
//! - `sqrtm`                - Principal matrix square root via Schur decomposition
//! - `sqrtm_denman_beavers` - Matrix square root via Denman-Beavers iteration
//! - `pth_root_schur`       - Matrix p-th root via Schur decomposition + Newton
//! - `logm_schur`           - Matrix logarithm via inverse Schur + diagonal Padé
//!
//! # References
//!
//! - Björck, Å. & Hammarling, S. (1983). "A Schur method for the square root
//!   of a matrix." Linear Algebra and its Applications.
//! - Iannazzo, B. (2006). "On the Newton method for the matrix p-th root."
//!   SIAM Journal on Matrix Analysis.
//! - Al-Mohy, A.H. & Higham, N.J. (2012). "Improved inverse scaling and
//!   squaring algorithms for the matrix logarithm." SIAM Journal on Scientific Computing.

use super::kernel::{common_exponent, evaluate, is_square_root, times_power_of_two};
use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{matrix_functions as kernel, Float, NumAssign};
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Trait alias
// ---------------------------------------------------------------------------

/// Trait alias for floating-point bounds used in matrix root algorithms.
pub trait RootsFloat: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}
impl<T> RootsFloat for T where T: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Dense square matrix multiplication.
fn matmul_nn<F: RootsFloat>(a: &Array2<F>, b: &Array2<F>) -> Array2<F> {
    let n = a.nrows();
    let mut c = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for k in 0..n {
            let aik = a[[i, k]];
            if aik == F::zero() {
                continue;
            }
            for j in 0..n {
                c[[i, j]] += aik * b[[k, j]];
            }
        }
    }
    c
}

/// Frobenius norm of a matrix.
fn frobenius_norm<F: RootsFloat>(m: &Array2<F>) -> F {
    let mut acc = F::zero();
    for &v in m.iter() {
        acc += v * v;
    }
    acc.sqrt()
}

/// Check if matrix is square.
fn check_square<F: RootsFloat>(a: &ArrayView2<F>, name: &str) -> LinalgResult<usize> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::ShapeError(format!(
            "{name}: matrix must be square, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Matrix square root via Schur decomposition
// ---------------------------------------------------------------------------

/// Compute the principal matrix square root via the Björck-Hammarling Schur method.
///
/// Algorithm:
///   1. Compute Schur decomposition A = Q T Q^T (T quasi-upper-triangular)
///   2. Compute square root of triangular T element-by-element using recurrence
///   3. Back-transform: sqrt(A) = Q * sqrt(T) * Q^T
///
/// The principal square root is the unique square root S such that all
/// eigenvalues of S have non-negative real part.
///
/// # Arguments
/// * `a` - Input square matrix (must have no eigenvalues on the closed negative real axis)
///
/// # Returns
/// * `Ok(S)` where S is the principal square root (S * S = A)
/// * `Err(...)` if a has negative real eigenvalues (no principal sqrt)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::roots::sqrtm;
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let s = sqrtm(&a.view()).expect("sqrtm failed");
/// assert!((s[[0, 0]] - 2.0).abs() < 1e-8);
/// assert!((s[[1, 1]] - 3.0).abs() < 1e-8);
/// ```
pub fn sqrtm<F: RootsFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::sqrtm)
}

// ---------------------------------------------------------------------------
// Matrix square root via Denman-Beavers iteration
// ---------------------------------------------------------------------------

/// Compute the matrix square root via the Denman-Beavers iteration.
///
/// The Denman-Beavers iteration simultaneously converges:
///   Y_k -> S (square root of A)
///   Z_k -> S^{-1}
///
/// Update rules:
///   Y_{k+1} = (Y_k + Z_k^{-1}) / 2
///   Z_{k+1} = (Z_k + Y_k^{-1}) / 2
///
/// Converges quadratically once near the solution.
///
/// # Arguments
/// * `a`        - Input nonsingular square matrix
/// * `max_iter` - Maximum number of iterations (default: 100)
/// * `tol`      - Convergence tolerance in Frobenius norm, for a matrix scaled to elements
///   near 1 (default: 1e-12)
///
/// # Returns
/// * `Ok(S)` where S satisfies S*S ≈ A
/// * `Err(...)` if the iteration fails
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::roots::sqrtm_denman_beavers;
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let s = sqrtm_denman_beavers(&a.view(), None, None).expect("sqrtm_db failed");
/// assert!((s[[0, 0]] - 2.0).abs() < 1e-8);
/// assert!((s[[1, 1]] - 3.0).abs() < 1e-8);
/// ```
pub fn sqrtm_denman_beavers<F: RootsFloat>(
    a: &ArrayView2<F>,
    max_iter: Option<usize>,
    tol: Option<F>,
) -> LinalgResult<Array2<F>> {
    let n = check_square(a, "sqrtm_denman_beavers")?;

    let max_it = max_iter.unwrap_or(100);
    let eps = tol.unwrap_or_else(|| F::from(1e-12).unwrap_or(F::epsilon()));
    let half =
        F::from(0.5).ok_or_else(|| LinalgError::ComputationError("Cannot convert 0.5".into()))?;

    // The tolerance and the test for singular matrices are absolute: a matrix near 1 fits them.
    let e = common_exponent(a);
    let scaled = times_power_of_two(a, -e);
    let mut y = scaled.clone();
    let mut z = Array2::<F>::eye(n);

    for _ in 0..max_it {
        let z_inv = crate::inv(&z.view(), None)?;
        let y_inv = crate::inv(&y.view(), None)?;

        let y_new = (&y + &z_inv) * half;
        let z_new = (&z + &y_inv) * half;

        let diff = frobenius_norm(&(&y_new - &y));
        y = y_new;
        z = z_new;

        if diff < eps {
            break;
        }
    }
    if !is_square_root(&y, &scaled) {
        return Err(LinalgError::ConvergenceError(format!(
            "sqrtm_denman_beavers: no root after {max_it} iterations (does the matrix have a \
             negative eigenvalue?)"
        )));
    }
    Ok(times_power_of_two(&y.view(), e / 2))
}

// ---------------------------------------------------------------------------
// Matrix p-th root via Schur decomposition + coupled Newton iteration
// ---------------------------------------------------------------------------

/// Compute the principal p-th root of a matrix via Schur decomposition.
///
/// Algorithm (Iannazzo, 2006):
///   1. Compute Schur decomposition A = Q T Q^T
///   2. Compute p-th root of upper-triangular T via the diagonal recurrence
///   3. Back-transform: A^{1/p} = Q * T^{1/p} * Q^T
///
/// # Arguments
/// * `a` - Input square matrix (must have no eigenvalues on the closed negative real axis)
/// * `p` - Root degree (must be >= 2)
///
/// # Returns
/// * `Ok(R)` where R satisfies R^p ≈ A
/// * `Err(...)` if invalid arguments or computation fails
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::roots::pth_root;
///
/// // Cube root of diag(8, 27) = diag(2, 3)
/// let a = array![[8.0_f64, 0.0], [0.0, 27.0]];
/// let r = pth_root(&a.view(), 3).expect("pth_root failed");
/// assert!((r[[0, 0]] - 2.0).abs() < 1e-8);
/// assert!((r[[1, 1]] - 3.0).abs() < 1e-8);
/// ```
pub fn pth_root<F: RootsFloat>(a: &ArrayView2<F>, p: u32) -> LinalgResult<Array2<F>> {
    if p == 0 {
        return Err(LinalgError::ValueError("pth_root: p must be >= 1".into()));
    }
    evaluate(a, |x| kernel::powm(x, 1.0 / f64::from(p)))
}

// ---------------------------------------------------------------------------
// Matrix logarithm via Schur decomposition + diagonal Padé
// ---------------------------------------------------------------------------

/// Compute the principal matrix logarithm via inverse scaling-and-squaring + Padé.
///
/// Algorithm (Al-Mohy & Higham, 2012):
///   1. Scale A by repeated square-rooting until ||A - I||_F < threshold
///   2. Compute log(A_scaled) via Padé approximant on X = A_scaled - I
///   3. Undo scaling: log(A) = 2^s * log(A_scaled)
///
/// # Arguments
/// * `a` - Input square matrix (must have no eigenvalues on the closed negative real axis)
///
/// # Returns
/// * `Ok(L)` where L = log(A) (principal logarithm)
/// * `Err(...)` if A has non-positive real eigenvalues
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::roots::logm;
///
/// let e = std::f64::consts::E;
/// let a = array![[e, 0.0], [0.0, e * e]];
/// let l = logm(&a.view()).expect("logm failed");
/// assert!((l[[0, 0]] - 1.0).abs() < 1e-4);
/// assert!((l[[1, 1]] - 2.0).abs() < 1e-4);
/// assert!(l[[0, 1]].abs() < 1e-8);
/// assert!(l[[1, 0]].abs() < 1e-8);
/// ```
pub fn logm<F: RootsFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::logm)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    // --- sqrtm (Schur) ---

    #[test]
    fn test_sqrtm_diagonal() {
        let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
        let s = sqrtm(&a.view()).expect("sqrtm failed");
        assert_abs_diff_eq!(s[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(s[[1, 1]], 3.0, epsilon = 1e-8);
        assert!(s[[0, 1]].abs() < 1e-10);
        assert!(s[[1, 0]].abs() < 1e-10);
    }

    #[test]
    fn test_sqrtm_identity() {
        let eye = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let s = sqrtm(&eye.view()).expect("sqrtm failed");
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_abs_diff_eq!(s[[i, j]], expected, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_sqrtm_general_spd() {
        // Symmetric positive definite: [[5, 2], [2, 5]]
        // eigenvalues 3 and 7
        let a = array![[5.0_f64, 2.0], [2.0, 5.0]];
        let s = sqrtm(&a.view()).expect("sqrtm failed");
        // Verify S*S = A
        let ss = matmul_nn(&s, &s);
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(ss[[i, j]], a[[i, j]], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_sqrtm_negative_eigenvalue_fails() {
        // Matrix with negative eigenvalue
        let a = array![[-4.0_f64, 0.0], [0.0, 9.0]];
        let result = sqrtm(&a.view());
        assert!(result.is_err());
    }

    // --- sqrtm_denman_beavers ---

    #[test]
    fn test_sqrtm_db_diagonal() {
        let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
        let s = sqrtm_denman_beavers(&a.view(), None, None).expect("sqrtm_db failed");
        assert_abs_diff_eq!(s[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(s[[1, 1]], 3.0, epsilon = 1e-8);
    }

    #[test]
    fn test_sqrtm_db_general() {
        let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
        let s = sqrtm_denman_beavers(&a.view(), None, None).expect("sqrtm_db failed");
        // Verify S*S = A
        let ss = matmul_nn(&s, &s);
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(ss[[i, j]], a[[i, j]], epsilon = 1e-8);
            }
        }
    }

    // --- pth_root ---

    #[test]
    fn test_pth_root_square_root() {
        let a = array![[4.0_f64, 0.0], [0.0, 16.0]];
        let r = pth_root(&a.view(), 2).expect("pth_root failed");
        assert_abs_diff_eq!(r[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(r[[1, 1]], 4.0, epsilon = 1e-8);
    }

    #[test]
    fn test_pth_root_cube_root() {
        let a = array![[8.0_f64, 0.0], [0.0, 27.0]];
        let r = pth_root(&a.view(), 3).expect("pth_root cube failed");
        assert_abs_diff_eq!(r[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(r[[1, 1]], 3.0, epsilon = 1e-8);
    }

    #[test]
    fn test_pth_root_identity() {
        let eye = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let r = pth_root(&eye.view(), 5).expect("pth_root identity failed");
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_abs_diff_eq!(r[[i, j]], expected, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_pth_root_p_eq_1() {
        let a = array![[3.0_f64, 1.0], [0.0, 2.0]];
        let r = pth_root(&a.view(), 1).expect("pth_root p=1 failed");
        // p=1 root is just A
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(r[[i, j]], a[[i, j]], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_pth_root_general_spd() {
        // 4th root of diag(16, 81) = diag(2, 3)
        let a = array![[16.0_f64, 0.0], [0.0, 81.0]];
        let r = pth_root(&a.view(), 4).expect("pth_root 4th failed");
        assert_abs_diff_eq!(r[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(r[[1, 1]], 3.0, epsilon = 1e-8);
    }

    // --- logm ---

    #[test]
    fn test_logm_identity() {
        let eye = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let l = logm(&eye.view()).expect("logm identity failed");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(l[[i, j]], 0.0, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_logm_diagonal() {
        let e = std::f64::consts::E;
        let a = array![[e, 0.0], [0.0, e * e]];
        let l = logm(&a.view()).expect("logm diagonal failed");
        assert_abs_diff_eq!(l[[0, 0]], 1.0, epsilon = 1e-4);
        assert_abs_diff_eq!(l[[1, 1]], 2.0, epsilon = 1e-4);
        assert!(l[[0, 1]].abs() < 1e-8);
        assert!(l[[1, 0]].abs() < 1e-8);
    }

    #[test]
    fn test_logm_inverse_of_expm() {
        // log(exp(A)) should give back A for a suitable A
        let a = array![[0.5_f64, 0.2], [0.1, 0.3]];
        let exp_a = crate::matrix_functions::pade::pade_expm(&a.view()).expect("expm failed");
        let log_exp_a = logm(&exp_a.view()).expect("logm failed");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(log_exp_a[[i, j]], a[[i, j]], epsilon = 1e-6);
            }
        }
    }

    #[test]
    fn test_logm_spd_matrix() {
        // [[5, 2], [2, 5]] has eigenvalues 3 and 7
        let a = array![[5.0_f64, 2.0], [2.0, 5.0]];
        let l = logm(&a.view()).expect("logm SPD failed");

        // Verify exp(log(A)) = A
        let exp_l = crate::matrix_functions::pade::pade_expm(&l.view()).expect("expm failed");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(exp_l[[i, j]], a[[i, j]], epsilon = 1e-6);
            }
        }
    }

    #[test]
    fn test_logm_non_positive_fails() {
        let a = array![[-1.0_f64, 0.0], [0.0, 4.0]];
        let result = logm(&a.view());
        assert!(result.is_err());
    }
}
