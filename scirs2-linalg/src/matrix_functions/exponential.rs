//! Matrix exponential, logarithm, square root, and power functions

use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign, One};
use std::iter::Sum;

use super::kernel::evaluate;
use crate::error::LinalgResult;
use scirs2_core::numeric::matrix_functions as kernel;

/// Compute the matrix exponential using Padé approximation.
///
/// The matrix exponential is defined as the power series:
/// exp(A) = I + A + A²/2! + A³/3! + ...
///
/// Scaling and squaring with the Padé approximants of degree 3 to 13 and the bounds of Higham
/// (2005) and Al-Mohy and Higham (2009), see [`scirs2_core::numeric::matrix_functions`]. The
/// relative error is of the order of the condition number of the exponential times the unit
/// roundoff. Elements beyond the range of the type become infinite or NaN.
///
/// # Errors
///
/// If the matrix is not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `workers` - Number of worker threads (None = use default)
///
/// # Returns
///
/// * Matrix exponential of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::expm;
///
/// let a = array![[0.0_f64, 1.0], [-1.0, 0.0]]; // Rotation matrix
/// let exp_a = expm(&a.view(), None).expect("Operation failed");
///
/// // [[cos(1), sin(1)], [-sin(1), cos(1)]]
/// assert!((exp_a[[0, 0]] - 1.0_f64.cos()).abs() < 1e-15);
/// assert!((exp_a[[0, 1]] - 1.0_f64.sin()).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn expm<F>(a: &ArrayView2<F>, workers: Option<usize>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + scirs2_core::ndarray::ScalarOperand + Send + Sync + 'static,
{
    crate::parallel::configure_workers(workers);
    evaluate(a, kernel::expm)
}

/// Compute the matrix logarithm.
///
/// The matrix logarithm is the inverse of the matrix exponential:
/// if expm(B) = A, then logm(A) = B.
///
/// This is the principal logarithm: inverse scaling and squaring on the complex Schur form
/// with Padé approximants (Al-Mohy and Higham 2012), see
/// [`scirs2_core::numeric::matrix_functions`], whose `logm_complex` also serves matrices with
/// negative eigenvalues.
///
/// # Errors
///
/// If the matrix has a negative eigenvalue (its principal logarithm is not real), is singular,
/// not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix (must have eigenvalues with positive real parts for real result)
///
/// # Returns
///
/// * Matrix logarithm of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::logm;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let log_a = logm(&a.view()).expect("Operation failed");
/// // log_a should be approximately [[0.0, 0.0], [0.0, ln(2)]]
/// assert!((log_a[[0, 0]]).abs() < 1e-10);
/// assert!((log_a[[0, 1]]).abs() < 1e-10);
/// assert!((log_a[[1, 0]]).abs() < 1e-10);
/// assert!((log_a[[1, 1]] - 2.0_f64.ln()).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn logm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::logm)
}

/// Compute the matrix logarithm with parallel processing support.
///
/// The result is that of [`logm`]; `workers` only sets the number of threads for the operations
/// of this crate that follow.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `workers` - Number of worker threads (None = use default)
///
/// # Returns
///
/// * Matrix logarithm of the input
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::logm_parallel;
///
/// let a = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let log_a = logm_parallel(&a.view(), Some(4)).expect("Operation failed");
/// assert!((log_a[[0, 0]]).abs() < 1e-10);
/// assert!((log_a[[1, 1]] - 2.0_f64.ln()).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn logm_parallel<F>(a: &ArrayView2<F>, workers: Option<usize>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    crate::parallel::configure_workers(workers);
    logm(a)
}

/// Compute the principal matrix square root.
///
/// The matrix square root X of matrix A satisfies X^2 = A. It comes from the recurrence of
/// Björck and Hammarling on the complex Schur form, see
/// [`scirs2_core::numeric::matrix_functions`], whose `sqrtm_complex` also serves matrices with
/// negative eigenvalues.
///
/// # Errors
///
/// If the matrix has a negative eigenvalue (its principal root is not real), a defective
/// eigenvalue 0 (it has no root), or is not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix (should be positive definite for real result)
/// * `maxiter`, `tol` - Without effect: this method does not iterate towards the root
///
/// # Returns
///
/// * Matrix square root of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::sqrtm;
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let sqrt_a = sqrtm(&a.view(), 20, 1e-10).expect("Operation failed");
/// // sqrt_a should be approximately [[2.0, 0.0], [0.0, 3.0]]
/// assert!((sqrt_a[[0, 0]] - 2.0).abs() < 1e-10);
/// assert!((sqrt_a[[0, 1]] - 0.0).abs() < 1e-10);
/// assert!((sqrt_a[[1, 0]] - 0.0).abs() < 1e-10);
/// assert!((sqrt_a[[1, 1]] - 3.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn sqrtm<F>(a: &ArrayView2<F>, maxiter: usize, tol: F) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let _ = (maxiter, tol);
    evaluate(a, kernel::sqrtm)
}

/// Compute the matrix square root with parallel processing support.
///
/// The result is that of [`sqrtm`]; `workers` only sets the number of threads for the operations
/// of this crate that follow.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `maxiter`, `tol` - Without effect, see [`sqrtm`]
/// * `workers` - Number of worker threads (None = use default)
///
/// # Returns
///
/// * Matrix square root of a
#[allow(dead_code)]
pub fn sqrtm_parallel<F>(
    a: &ArrayView2<F>,
    maxiter: usize,
    tol: F,
    workers: Option<usize>,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    crate::parallel::configure_workers(workers);
    sqrtm(a, maxiter, tol)
}

/// Compute the matrix power A^p for a real number p.
///
/// Integer powers come from repeated squaring (of the inverse, if `p` is negative), others from
/// the Schur-Padé method of Higham and Lin (2011), see [`scirs2_core::numeric::matrix_functions`].
///
/// # Errors
///
/// For a fractional power of a matrix with a negative eigenvalue, a negative power of a singular
/// matrix, and for matrices that are not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix
/// * `p` - Power (real number)
///
/// # Returns
///
/// * Matrix power A^p
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::matrix_power;
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let a_half = matrix_power(&a.view(), 0.5).expect("Operation failed");
/// assert!((a_half[[0, 0]] - 2.0).abs() < 1e-15);
/// assert!((a_half[[1, 1]] - 3.0).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn matrix_power<F>(a: &ArrayView2<F>, p: F) -> LinalgResult<Array2<F>>
where
    F: Float
        + NumAssign
        + Sum
        + One
        + 'static
        + Send
        + Sync
        + scirs2_core::ndarray::ScalarOperand
        + std::fmt::Display,
{
    let p = p.to_f64().unwrap_or(f64::NAN);
    evaluate(a, |x| kernel::powm(x, p))
}
