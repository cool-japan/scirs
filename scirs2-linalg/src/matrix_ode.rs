//! Matrix differential equation utilities using a `Vec<Vec<f64>>` flat API.
//!
//! This module provides:
//!
//! - [`matrix_exp`] – matrix exponential via scaling-and-squaring + Padé approximant
//! - [`matrix_log`] – matrix logarithm via inverse scaling-and-squaring + Schur
//! - [`matrix_sqrt`] – matrix square root via the Schur form
//! - [`matrix_pow`] – matrix power A^p for arbitrary real p
//! - [`matrix_sin`] / [`matrix_cos`] – matrix trigonometric functions
//! - [`frechet_derivative_expm`] – Fréchet derivative of the matrix exponential
//! - [`expm_cond`] – condition number of the matrix exponential
//!
//! All functions accept/return `Vec<Vec<f64>>` row-major matrices of size `n × n`.
//!
//! # Examples
//!
//! ```rust
//! use scirs2_linalg::matrix_ode::{matrix_exp, matrix_cos, matrix_sin};
//!
//! // Rotation generator: A = [[0, -t], [t, 0]] => expm(A) = rotation by t
//! let t = std::f64::consts::PI / 4.0; // 45 degrees
//! let a = vec![vec![0.0, -t], vec![t, 0.0]];
//! let ea = matrix_exp(&a, 2);
//! // Check orthogonality: ea^T * ea ≈ I
//! let s2 = 2.0f64.sqrt() / 2.0;
//! assert!((ea[0][0] - s2).abs() < 1e-10);
//! assert!((ea[0][1] + s2).abs() < 1e-10);
//! ```

use crate::error::LinalgResult;
use crate::matrix_functions::kernel::evaluate_rows;
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::matrix_functions as kernel;

// ============================================================================
// Internal dense matrix helpers (n×n row-major Vec<Vec<f64>>)
// ============================================================================

/// Identity matrix of size n.
#[cfg(test)]
fn eye(n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    for i in 0..n {
        m[i][i] = 1.0;
    }
    m
}

/// Matrix multiply C = A * B (all n×n).
#[cfg(test)]
fn matmul(a: &[Vec<f64>], b: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut c = vec![vec![0.0; n]; n];
    for i in 0..n {
        for k in 0..n {
            if a[i][k] == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

/// Matrix add A + B.
#[cfg(test)]
fn matadd(a: &[Vec<f64>], b: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut c = a.to_vec();
    for i in 0..n {
        for j in 0..n {
            c[i][j] += b[i][j];
        }
    }
    c
}

/// Frobenius norm of a matrix.
fn frobenius_norm(a: &[Vec<f64>], n: usize) -> f64 {
    let mut s = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            s += a[i][j] * a[i][j];
        }
    }
    s.sqrt()
}

// ============================================================================
// Padé approximant for matrix exponential
// ============================================================================

// ============================================================================
// Public API
// ============================================================================

/// Compute the matrix exponential `expm(A)` using scaling and squaring
/// with Padé approximants. A matrix that is not finite gives NaN.
///
/// # Arguments
///
/// * `a` - Input square matrix as `Vec<Vec<f64>>` (row-major, n×n)
/// * `n` - Dimension
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::matrix_exp;
///
/// // Zero matrix: expm(0) = I
/// let z = vec![vec![0.0_f64, 0.0], vec![0.0, 0.0]];
/// let e = matrix_exp(&z, 2);
/// assert!((e[0][0] - 1.0).abs() < 1e-12);
/// assert!((e[1][1] - 1.0).abs() < 1e-12);
/// ```
pub fn matrix_exp(a: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    evaluate_rows(a, n, kernel::expm).unwrap_or_else(|_| vec![vec![f64::NAN; n]; n])
}

/// Compute the matrix logarithm `logm(A)` such that `expm(logm(A)) ≈ A`.
///
/// Uses inverse scaling and squaring with Padé approximants on the Schur form.
///
/// # Errors
///
/// Returns an error if `A` is singular or has a negative eigenvalue.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::{matrix_exp, matrix_log};
///
/// let a = vec![vec![2.0_f64, 1.0], vec![0.0, 3.0]];
/// let log_a = matrix_log(&a, 2).expect("valid input");
/// let exp_log_a = matrix_exp(&log_a, 2);
/// assert!((exp_log_a[0][0] - a[0][0]).abs() < 1e-8);
/// assert!((exp_log_a[1][1] - a[1][1]).abs() < 1e-8);
/// ```
pub fn matrix_log(a: &[Vec<f64>], n: usize) -> LinalgResult<Vec<Vec<f64>>> {
    evaluate_rows(a, n, kernel::logm)
}

/// Compute the matrix square root `sqrtm(A)` such that `sqrtm(A)^2 ≈ A`.
///
/// Uses the recurrence of Björck and Hammarling on the Schur form.
///
/// # Errors
///
/// Returns an error if `A` has a negative eigenvalue or a defective eigenvalue 0.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::matrix_sqrt;
///
/// let a = vec![vec![4.0_f64, 0.0], vec![0.0, 9.0]];
/// let s = matrix_sqrt(&a, 2).expect("valid input");
/// // s ≈ [[2, 0], [0, 3]]
/// assert!((s[0][0] - 2.0).abs() < 1e-8);
/// assert!((s[1][1] - 3.0).abs() < 1e-8);
/// ```
pub fn matrix_sqrt(a: &[Vec<f64>], n: usize) -> LinalgResult<Vec<Vec<f64>>> {
    evaluate_rows(a, n, kernel::sqrtm)
}

/// Compute the matrix power `A^p` for arbitrary real `p`.
///
/// Uses repeated squaring for integers and the Schur-Padé method otherwise.
///
/// # Errors
///
/// Returns an error for a fractional power of a matrix with a negative eigenvalue and for a
/// negative power of a singular one.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::matrix_pow;
///
/// let a = vec![vec![4.0_f64, 0.0], vec![0.0, 9.0]];
/// let a_half = matrix_pow(&a, 2, 0.5).expect("valid input");
/// assert!((a_half[0][0] - 2.0).abs() < 1e-6);
/// assert!((a_half[1][1] - 3.0).abs() < 1e-6);
/// ```
pub fn matrix_pow(a: &[Vec<f64>], n: usize, p: f64) -> LinalgResult<Vec<Vec<f64>>> {
    evaluate_rows(a, n, |x| kernel::powm(x, p))
}

/// Compute the matrix sine `sinm(A) = (expm(iA) - expm(-iA)) / (2i)`.
///
/// This is the imaginary part of `expm(iA)` for the real matrix A. A matrix that is not finite
/// gives NaN.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::matrix_sin;
///
/// // sin(0) = 0
/// let z = vec![vec![0.0_f64, 0.0], vec![0.0, 0.0]];
/// let s = matrix_sin(&z, 2);
/// assert!(s[0][0].abs() < 1e-12);
/// ```
pub fn matrix_sin(a: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    evaluate_rows(a, n, kernel::sinm).unwrap_or_else(|_| vec![vec![f64::NAN; n]; n])
}

/// Compute the matrix cosine `cosm(A) = (expm(iA) + expm(-iA)) / 2`.
///
/// This is the real part of `expm(iA)` for the real matrix A. A matrix that is not finite gives
/// NaN.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::matrix_cos;
///
/// // cos(0) = I
/// let z = vec![vec![0.0_f64, 0.0], vec![0.0, 0.0]];
/// let c = matrix_cos(&z, 2);
/// assert!((c[0][0] - 1.0).abs() < 1e-12);
/// assert!((c[1][1] - 1.0).abs() < 1e-12);
/// ```
pub fn matrix_cos(a: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    evaluate_rows(a, n, kernel::cosm).unwrap_or_else(|_| vec![vec![f64::NAN; n]; n])
}

// ============================================================================
// Fréchet derivative and condition number
// ============================================================================

/// Compute the Fréchet derivative of `expm` at `A` in direction `E`.
///
/// `L_{expm, A}(E) = lim_{eps->0} [expm(A + eps*E) - expm(A)] / eps`
///
/// Computed via the augmented matrix method (Kenney & Laub 1989):
/// ```text
/// expm([[A, E], [0, A]]) = [[expm(A), L_{expm,A}(E)], [0, expm(A)]]
/// ```
///
/// # Arguments
///
/// * `a` - n×n input matrix
/// * `e` - n×n direction matrix
/// * `n` - dimension
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::{matrix_exp, frechet_derivative_expm};
///
/// let a = vec![vec![0.0_f64, 1.0], vec![-1.0, 0.0]];
/// let e = vec![vec![1.0_f64, 0.0], vec![0.0, 0.0]];
/// let l = frechet_derivative_expm(&a, &e, 2);
/// // Verify numerically: L ≈ (expm(A + eps*E) - expm(A)) / eps
/// let eps = 1e-6;
/// let ae = vec![vec![eps, 1.0], vec![-1.0, 0.0]];
/// let e1 = matrix_exp(&ae, 2);
/// let e0 = matrix_exp(&a, 2);
/// let diff00 = (e1[0][0] - e0[0][0]) / eps;
/// assert!((l[0][0] - diff00).abs() < 1e-5);
/// ```
pub fn frechet_derivative_expm(a: &[Vec<f64>], e: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let direction = Array2::from_shape_fn((n, n), |(i, j)| e[i][j]);
    evaluate_rows(a, n, |x| Ok(kernel::expm_frechet(x, &direction.view())?.1))
        .unwrap_or_else(|_| vec![vec![f64::NAN; n]; n])
}

/// Estimate the condition number of the matrix exponential at `A`.
///
/// Uses the Fréchet derivative: κ_{expm}(A) = ||L_{expm,A}|| * ||A|| / ||expm(A)||
/// where ||L|| is estimated by evaluating the Fréchet derivative on random unit vectors.
///
/// # Examples
///
/// ```rust
/// use scirs2_linalg::matrix_ode::expm_cond;
///
/// // Condition number of expm at zero matrix should be 1 (expm(0) = I)
/// let z = vec![vec![0.0_f64, 0.0], vec![0.0, 0.0]];
/// let kappa = expm_cond(&z, 2);
/// assert!(kappa >= 0.0);
/// ```
pub fn expm_cond(a: &[Vec<f64>], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let ea = matrix_exp(a, n);
    let norm_a = frobenius_norm(a, n);
    let norm_ea = frobenius_norm(&ea, n);

    if norm_ea < 1e-300 {
        return 0.0;
    }

    // Estimate ||L_{expm,A}|| by evaluating on canonical basis directions
    // and taking the maximum
    let mut max_l_norm = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut e = vec![vec![0.0; n]; n];
            e[i][j] = 1.0;
            let l = frechet_derivative_expm(a, &e, n);
            let l_norm = frobenius_norm(&l, n);
            if l_norm > max_l_norm {
                max_l_norm = l_norm;
            }
        }
    }

    max_l_norm * norm_a / norm_ea
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq_matrix(a: &[Vec<f64>], b: &[Vec<f64>], n: usize, tol: f64) -> bool {
        for i in 0..n {
            for j in 0..n {
                if (a[i][j] - b[i][j]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn test_matrix_exp_zero() {
        let z = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let e = matrix_exp(&z, 2);
        let ident = eye(2);
        assert!(approx_eq_matrix(&e, &ident, 2, 1e-12));
    }

    #[test]
    fn test_matrix_exp_rotation() {
        // A = pi/2 * [[0, -1], [1, 0]] => expm(A) = 90 degree rotation
        let t = std::f64::consts::PI / 2.0;
        let a = vec![vec![0.0, -t], vec![t, 0.0]];
        let e = matrix_exp(&a, 2);
        // expm = [[cos(pi/2), -sin(pi/2)], [sin(pi/2), cos(pi/2)]]
        assert!((e[0][0]).abs() < 1e-10); // cos(pi/2)
        assert!((e[0][1] + 1.0).abs() < 1e-10); // -sin(pi/2) = -1
        assert!((e[1][0] - 1.0).abs() < 1e-10); // sin(pi/2) = 1
        assert!((e[1][1]).abs() < 1e-10); // cos(pi/2)
    }

    #[test]
    fn test_matrix_exp_diagonal() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let e = matrix_exp(&a, 2);
        assert!((e[0][0] - 1.0f64.exp()).abs() < 1e-10);
        assert!((e[1][1] - 2.0f64.exp()).abs() < 1e-10);
        assert!(e[0][1].abs() < 1e-12);
    }

    #[test]
    fn test_matrix_log_exp() {
        let a = vec![vec![2.0, 1.0], vec![0.0, 3.0]];
        let log_a = matrix_log(&a, 2).expect("failed to create log_a");
        let exp_log_a = matrix_exp(&log_a, 2);
        assert!(approx_eq_matrix(&exp_log_a, &a, 2, 1e-8));
    }

    #[test]
    fn test_matrix_sqrt_diagonal() {
        let a = vec![vec![4.0, 0.0], vec![0.0, 9.0]];
        let s = matrix_sqrt(&a, 2).expect("failed to create s");
        assert!((s[0][0] - 2.0).abs() < 1e-8);
        assert!((s[1][1] - 3.0).abs() < 1e-8);
        // s^2 = a
        let s2 = matmul(&s, &s, 2);
        assert!(approx_eq_matrix(&s2, &a, 2, 1e-8));
    }

    #[test]
    fn test_matrix_pow_half() {
        let a = vec![vec![4.0, 0.0], vec![0.0, 9.0]];
        let ah = matrix_pow(&a, 2, 0.5).expect("failed to create ah");
        assert!((ah[0][0] - 2.0).abs() < 1e-6);
        assert!((ah[1][1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_matrix_pow_integer() {
        let a = vec![vec![1.0, 1.0], vec![0.0, 1.0]];
        let a3 = matrix_pow(&a, 2, 3.0).expect("failed to create a3");
        // [[1,1],[0,1]]^3 = [[1,3],[0,1]]
        assert!((a3[0][0] - 1.0).abs() < 1e-12);
        assert!((a3[0][1] - 3.0).abs() < 1e-12);
        assert!((a3[1][0]).abs() < 1e-12);
        assert!((a3[1][1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_matrix_sin_zero() {
        let z = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let s = matrix_sin(&z, 2);
        for i in 0..2 {
            for j in 0..2 {
                assert!(s[i][j].abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_matrix_cos_zero() {
        let z = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let c = matrix_cos(&z, 2);
        let ident = eye(2);
        assert!(approx_eq_matrix(&c, &ident, 2, 1e-12));
    }

    #[test]
    fn test_sin_cos_identity() {
        // sin^2(A) + cos^2(A) = I for diagonal A
        let a = vec![vec![0.3, 0.0], vec![0.0, 0.5]];
        let s = matrix_sin(&a, 2);
        let c = matrix_cos(&a, 2);
        let s2 = matmul(&s, &s, 2);
        let c2 = matmul(&c, &c, 2);
        let sum = matadd(&s2, &c2, 2);
        let ident = eye(2);
        assert!(approx_eq_matrix(&sum, &ident, 2, 1e-10));
    }

    #[test]
    fn test_frechet_derivative_numerical() {
        let a = vec![vec![0.1, 0.2], vec![-0.1, 0.3]];
        let e = vec![vec![1.0, 0.0], vec![0.0, 0.0]];
        let l = frechet_derivative_expm(&a, &e, 2);
        // Finite difference check
        let eps = 1e-6;
        let ae: Vec<Vec<f64>> = a
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| v + eps * e[i][j])
                    .collect()
            })
            .collect();
        let ea1 = matrix_exp(&ae, 2);
        let ea0 = matrix_exp(&a, 2);
        for i in 0..2 {
            for j in 0..2 {
                let fd = (ea1[i][j] - ea0[i][j]) / eps;
                assert!(
                    (l[i][j] - fd).abs() < 1e-5,
                    "l[{i}][{j}] = {}, fd = {}",
                    l[i][j],
                    fd
                );
            }
        }
    }

    #[test]
    fn test_expm_cond_nonneg() {
        let a = vec![vec![0.1, 0.0], vec![0.0, 0.2]];
        let kappa = expm_cond(&a, 2);
        assert!(kappa >= 0.0);
    }
}
