//! Matrix trigonometric and hyperbolic functions, and functions given by a closure
//!
//! - `sinm_schur`  / `cosm_schur`  / `tanm_schur` and `sinhm_schur` / `coshm_schur` /
//!   `tanhm_schur`: other names of the functions in [`trigonometric`](super::trigonometric) and
//!   [`hyperbolic`](super::hyperbolic). They do not use the recurrence of Parlett any more, which
//!   fails for close eigenvalues and needs complex arithmetic for complex ones
//! - [`apply_schur`]: any function of real numbers, for matrices with real eigenvalues
//!
//! # Algorithm of `apply_schur`
//!
//!   1. Compute the Schur decomposition A = Q T Q*
//!   2. Apply the scalar function to each diagonal entry of T
//!   3. Compute the entries above the diagonal with the recurrence of Parlett
//!   4. Back-transform: f(A) = Q f(T) Q*
//!
//! # References
//!
//! - Higham, N.J. (2008). "Functions of Matrices: Theory and Computation."
//!   SIAM. Chapter 12.
//! - Parlett, B.N. (1974). "Computation of Functions of Triangular Matrices."
//!   EECS Memorandum UCB/ERL M74/49.

use super::kernel::evaluate;
use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{matrix_functions as kernel, Complex64, Float, NumAssign};
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Trait alias
// ---------------------------------------------------------------------------

/// Trait alias for floating-point bounds used in trig Schur methods.
pub trait TrigFloat: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}
impl<T> TrigFloat for T where T: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Dense square matrix multiplication.
#[cfg(test)]
fn matmul_nn<F: TrigFloat>(a: &Array2<F>, b: &Array2<F>) -> Array2<F> {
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

/// Applies a function of real numbers to a matrix through its Schur form.
///
/// Symmetric matrices need the function at the eigenvalues only. For others the recurrence of
/// Parlett divides by differences of eigenvalues; if two of them are too close, or if some are
/// not real, the function on the real line does not determine the result, or not accurately, and
/// this returns an error.
fn schur_function<F: TrigFloat>(
    a: &ArrayView2<F>,
    scalar_fn: fn(F) -> F,
    name: &str,
) -> LinalgResult<Array2<F>> {
    let value = |x: f64| -> LinalgResult<Complex64> {
        F::from(x)
            .and_then(|x| scalar_fn(x).to_f64())
            .filter(|y| y.is_finite())
            .map(|y| Complex64::new(y, 0.0))
            .ok_or_else(|| {
                LinalgError::DomainError(format!("{name}: no finite value at the eigenvalue {x}"))
            })
    };
    let n = a.nrows();
    let symmetric = a.ncols() == n && a.indexed_iter().all(|((i, j), x)| *x == a[[j, i]]);
    let wide = a.mapv(|x| Complex64::new(x.to_f64().unwrap_or(f64::NAN), 0.0));
    let (q, t) = kernel::complex_schur(&wide.view())?;
    let size = t.iter().fold(0.0_f64, |m, z| m.max(z.norm()));
    if t.diag()
        .iter()
        .any(|z| z.im.abs() > 1e-12 * n as f64 * size)
    {
        return Err(LinalgError::DomainError(format!(
            "{name}: the matrix has eigenvalues that are not real"
        )));
    }
    let mut f = Array2::<Complex64>::zeros((n, n));
    for j in 0..n {
        f[[j, j]] = value(t[[j, j]].re)?;
        if symmetric {
            continue;
        }
        for i in (0..j).rev() {
            let gap = t[[i, i]] - t[[j, j]];
            let mut sum = t[[i, j]] * (f[[i, i]] - f[[j, j]]);
            for k in i + 1..j {
                sum += f[[i, k]] * t[[k, j]] - t[[i, k]] * f[[k, j]];
            }
            if (i..j).all(|k| t[[i, k + 1]].norm() == 0.0) {
                // row i is zero up to column j, and so is its function
                continue;
            }
            if gap.norm() <= 1e-6 * size {
                return Err(LinalgError::NotImplementedError(format!(
                    "{name}: the matrix is not symmetric and has two eigenvalues near {}",
                    t[[i, i]].re
                )));
            }
            f[[i, j]] = sum / gap;
        }
    }
    let x = q.dot(&f).dot(&q.t().mapv(|z| z.conj()));
    Ok(x.mapv(|z| F::from(z.re).unwrap_or_else(F::nan)))
}

/// Public entry point: apply a scalar function f to a matrix via Schur decomposition.
///
/// The same function as [`apply_schur`].
///
/// # Arguments
/// * `a`         - Input square matrix
/// * `scalar_fn` - Scalar function applied to each diagonal element of the Schur form
/// * `name`      - Function name used in error messages
pub fn schur_apply<F: TrigFloat>(
    a: &ArrayView2<F>,
    scalar_fn: fn(F) -> F,
    name: &str,
) -> LinalgResult<Array2<F>> {
    schur_function(a, scalar_fn, name)
}

// ---------------------------------------------------------------------------
// Public API: Trigonometric functions via Schur decomposition
// ---------------------------------------------------------------------------

/// Compute the matrix sine via Schur decomposition.
///
/// The same function as [`sinm`](super::sinm).
///
/// # Arguments
/// * `a` - Input square matrix
///
/// # Returns
/// * sin(A) - the matrix sine
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::sinm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]]; // Zero matrix
/// let s = sinm_schur(&a.view()).expect("sinm_schur failed");
/// // sin(0) = 0
/// assert!(s[[0, 0]].abs() < 1e-12);
/// assert!(s[[1, 1]].abs() < 1e-12);
/// ```
pub fn sinm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::sinm)
}

/// Compute the matrix cosine via Schur decomposition.
///
/// The same function as [`cosm`](super::cosm).
///
/// # Arguments
/// * `a` - Input square matrix
///
/// # Returns
/// * cos(A) - the matrix cosine
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::cosm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]]; // Zero matrix
/// let c = cosm_schur(&a.view()).expect("cosm_schur failed");
/// // cos(0) = I
/// assert!((c[[0, 0]] - 1.0).abs() < 1e-12);
/// assert!((c[[1, 1]] - 1.0).abs() < 1e-12);
/// ```
pub fn cosm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::cosm)
}

/// Compute the matrix tangent via Schur decomposition.
///
/// The same function as [`tanm`](super::tanm).
///
/// # Arguments
/// * `a` - Input square matrix (cos(A) must be invertible)
///
/// # Returns
/// * tan(A) - the matrix tangent
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::tanm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]]; // Zero matrix
/// let t = tanm_schur(&a.view()).expect("tanm_schur failed");
/// // tan(0) = 0
/// assert!(t[[0, 0]].abs() < 1e-12);
/// ```
pub fn tanm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::tanm)
}

// ---------------------------------------------------------------------------
// Public API: Hyperbolic functions via Schur decomposition
// ---------------------------------------------------------------------------

/// Compute the matrix hyperbolic sine via Schur decomposition.
///
/// The same function as [`sinhm`](super::sinhm).
///
/// # Arguments
/// * `a` - Input square matrix
///
/// # Returns
/// * sinh(A) - the matrix hyperbolic sine
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::sinhm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
/// let s = sinhm_schur(&a.view()).expect("sinhm_schur failed");
/// assert!(s[[0, 0]].abs() < 1e-12);
/// ```
pub fn sinhm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::sinhm)
}

/// Compute the matrix hyperbolic cosine via Schur decomposition.
///
/// The same function as [`coshm`](super::coshm).
///
/// # Arguments
/// * `a` - Input square matrix
///
/// # Returns
/// * cosh(A) - the matrix hyperbolic cosine
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::coshm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
/// let c = coshm_schur(&a.view()).expect("coshm_schur failed");
/// // cosh(0) = I
/// assert!((c[[0, 0]] - 1.0).abs() < 1e-12);
/// assert!((c[[1, 1]] - 1.0).abs() < 1e-12);
/// ```
pub fn coshm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::coshm)
}

/// Compute the matrix hyperbolic tangent via Schur decomposition.
///
/// The same function as [`tanhm`](super::tanhm).
///
/// # Arguments
/// * `a` - Input square matrix (cosh(A) must be invertible)
///
/// # Returns
/// * tanh(A) - the matrix hyperbolic tangent
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::tanhm_schur;
///
/// let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
/// let t = tanhm_schur(&a.view()).expect("tanhm_schur failed");
/// // tanh(0) = 0
/// assert!(t[[0, 0]].abs() < 1e-12);
/// ```
pub fn tanhm_schur<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    evaluate(a, kernel::tanhm)
}

// ---------------------------------------------------------------------------
// Additional utility: generic Schur matrix function
// ---------------------------------------------------------------------------

/// Apply a general scalar function to a matrix via Schur decomposition.
///
/// Computes f(A) using Parlett's method:
///   1. Compute Schur decomposition A = Q T Q^T
///   2. Compute f(T) via the recurrence for upper-triangular matrices
///   3. f(A) = Q f(T) Q^T
///
/// # Errors
///
/// If the matrix has eigenvalues that are not real or at which `f` is not finite, if it is not
/// symmetric and has two eigenvalues that are (nearly) equal, which would need derivatives of
/// `f`, or if it is not square or not finite.
///
/// # Arguments
/// * `a`   - Input square matrix
/// * `f`   - Scalar function to apply
/// * `name`- Name for error messages
///
/// # Returns
/// * f(A) - the matrix function result
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::apply_schur;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
/// // Compute exp(A) via Schur method
/// let exp_a = apply_schur(&a.view(), |x| x.exp(), "exp").expect("apply_schur failed");
/// assert!((exp_a[[0, 0]] - 0.5_f64.exp()).abs() < 1e-10);
/// assert!((exp_a[[1, 1]] - 1.0_f64.exp()).abs() < 1e-10);
/// ```
pub fn apply_schur<F: TrigFloat>(
    a: &ArrayView2<F>,
    f: fn(F) -> F,
    name: &str,
) -> LinalgResult<Array2<F>> {
    schur_function(a, f, name)
}

// ---------------------------------------------------------------------------
// Additional: sin and cos from matrix exponential (complex arithmetic)
// ---------------------------------------------------------------------------

/// Compute sin(A) and cos(A) simultaneously from the real and imaginary parts
/// of exp(iA).
///
/// Using the formula:
///   exp(iA) = cos(A) + i * sin(A)  (for real A, taken formally)
///
/// The results are those of [`cosm`](super::cosm) and [`sinm`](super::sinm).
///
/// # Arguments
/// * `a` - Input square n x n real matrix
///
/// # Returns
/// * `(cos(A), sin(A))` - a tuple of (matrix cosine, matrix sine)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::trig_schur::sincos_expm;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 0.3]];
/// let (cos_a, sin_a) = sincos_expm(&a.view()).expect("sincos_expm failed");
/// assert!((cos_a[[0, 0]] - 0.5_f64.cos()).abs() < 1e-10);
/// assert!((sin_a[[0, 0]] - 0.5_f64.sin()).abs() < 1e-10);
/// ```
pub fn sincos_expm<F: TrigFloat>(a: &ArrayView2<F>) -> LinalgResult<(Array2<F>, Array2<F>)> {
    Ok((evaluate(a, kernel::cosm)?, evaluate(a, kernel::sinm)?))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    // --- sinm_schur ---

    #[test]
    fn test_sinm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let s = sinm_schur(&a.view()).expect("sinm_schur zero");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(s[[i, j]], 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_sinm_schur_diagonal() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let s = sinm_schur(&a.view()).expect("sinm_schur diagonal");
        assert_abs_diff_eq!(s[[0, 0]], 0.5_f64.sin(), epsilon = 1e-10);
        assert_abs_diff_eq!(s[[1, 1]], 1.0_f64.sin(), epsilon = 1e-10);
        assert!(s[[0, 1]].abs() < 1e-10);
        assert!(s[[1, 0]].abs() < 1e-10);
    }

    #[test]
    fn test_sinm_schur_nilpotent() {
        // sin([[0, t], [0, 0]]) = [[0, t], [0, 0]] for small t (since A^2 = 0)
        let t_val = 0.1_f64;
        let a = array![[0.0, t_val], [0.0, 0.0]];
        let s = sinm_schur(&a.view()).expect("sinm_schur nilpotent");
        // For nilpotent: sin(A) = A - A^3/6 + ... = A (since A^2 = 0)
        assert_abs_diff_eq!(s[[0, 0]], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s[[0, 1]], t_val, epsilon = 1e-10);
        assert_abs_diff_eq!(s[[1, 0]], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s[[1, 1]], 0.0, epsilon = 1e-12);
    }

    // --- cosm_schur ---

    #[test]
    fn test_cosm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let c = cosm_schur(&a.view()).expect("cosm_schur zero");
        // cos(0) = I
        assert_abs_diff_eq!(c[[0, 0]], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(c[[1, 1]], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(c[[0, 1]], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(c[[1, 0]], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_cosm_schur_diagonal() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let c = cosm_schur(&a.view()).expect("cosm_schur diagonal");
        assert_abs_diff_eq!(c[[0, 0]], 0.5_f64.cos(), epsilon = 1e-10);
        assert_abs_diff_eq!(c[[1, 1]], 1.0_f64.cos(), epsilon = 1e-10);
    }

    #[test]
    fn test_sin2_cos2_identity() {
        // sin^2(A) + cos^2(A) = I only for diagonal/normal matrices in general
        // For diagonal A it must hold exactly
        let a = array![[0.3_f64, 0.0], [0.0, 0.7]];
        let sin_a = sinm_schur(&a.view()).expect("sinm");
        let cos_a = cosm_schur(&a.view()).expect("cosm");
        let s2 = matmul_nn(&sin_a, &sin_a);
        let c2 = matmul_nn(&cos_a, &cos_a);
        for i in 0..2 {
            for j in 0..2 {
                let sum = s2[[i, j]] + c2[[i, j]];
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_abs_diff_eq!(sum, expected, epsilon = 1e-10);
            }
        }
    }

    // --- tanm_schur ---

    #[test]
    fn test_tanm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let t = tanm_schur(&a.view()).expect("tanm_schur zero");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(t[[i, j]], 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_tanm_schur_diagonal() {
        let a = array![[0.3_f64, 0.0], [0.0, 0.5]];
        let t = tanm_schur(&a.view()).expect("tanm_schur diagonal");
        assert_abs_diff_eq!(t[[0, 0]], 0.3_f64.tan(), epsilon = 1e-10);
        assert_abs_diff_eq!(t[[1, 1]], 0.5_f64.tan(), epsilon = 1e-10);
    }

    // --- sinhm_schur ---

    #[test]
    fn test_sinhm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let s = sinhm_schur(&a.view()).expect("sinhm_schur zero");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(s[[i, j]], 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_sinhm_schur_diagonal() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let s = sinhm_schur(&a.view()).expect("sinhm_schur diagonal");
        assert_abs_diff_eq!(s[[0, 0]], 0.5_f64.sinh(), epsilon = 1e-10);
        assert_abs_diff_eq!(s[[1, 1]], 1.0_f64.sinh(), epsilon = 1e-10);
    }

    // --- coshm_schur ---

    #[test]
    fn test_coshm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let c = coshm_schur(&a.view()).expect("coshm_schur zero");
        // cosh(0) = I
        assert_abs_diff_eq!(c[[0, 0]], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(c[[1, 1]], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_coshm_schur_diagonal() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let c = coshm_schur(&a.view()).expect("coshm_schur diagonal");
        assert_abs_diff_eq!(c[[0, 0]], 0.5_f64.cosh(), epsilon = 1e-10);
        assert_abs_diff_eq!(c[[1, 1]], 1.0_f64.cosh(), epsilon = 1e-10);
    }

    #[test]
    fn test_cosh2_sinh2_identity() {
        // cosh^2(A) - sinh^2(A) = I for diagonal A
        let a = array![[0.3_f64, 0.0], [0.0, 0.7]];
        let sinh_a = sinhm_schur(&a.view()).expect("sinhm");
        let cosh_a = coshm_schur(&a.view()).expect("coshm");
        let c2 = matmul_nn(&cosh_a, &cosh_a);
        let s2 = matmul_nn(&sinh_a, &sinh_a);
        for i in 0..2 {
            for j in 0..2 {
                let diff = c2[[i, j]] - s2[[i, j]];
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_abs_diff_eq!(diff, expected, epsilon = 1e-10);
            }
        }
    }

    // --- tanhm_schur ---

    #[test]
    fn test_tanhm_schur_zero() {
        let a = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let t = tanhm_schur(&a.view()).expect("tanhm_schur zero");
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(t[[i, j]], 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_tanhm_schur_diagonal() {
        let a = array![[0.3_f64, 0.0], [0.0, 0.5]];
        let t = tanhm_schur(&a.view()).expect("tanhm_schur diagonal");
        assert_abs_diff_eq!(t[[0, 0]], 0.3_f64.tanh(), epsilon = 1e-10);
        assert_abs_diff_eq!(t[[1, 1]], 0.5_f64.tanh(), epsilon = 1e-10);
    }

    // --- sincos_expm ---

    #[test]
    fn test_sincos_expm_diagonal() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let (cos_a, sin_a) = sincos_expm(&a.view()).expect("sincos_expm failed");
        assert_abs_diff_eq!(cos_a[[0, 0]], 0.5_f64.cos(), epsilon = 1e-10);
        assert_abs_diff_eq!(cos_a[[1, 1]], 1.0_f64.cos(), epsilon = 1e-10);
        assert_abs_diff_eq!(sin_a[[0, 0]], 0.5_f64.sin(), epsilon = 1e-10);
        assert_abs_diff_eq!(sin_a[[1, 1]], 1.0_f64.sin(), epsilon = 1e-10);
    }

    #[test]
    fn test_sincos_expm_rotation() {
        // For the rotation generator a = [[0, theta], [-theta, 0]]:
        // cos(a) = cos(theta) * I,  sin(a) = sin(theta) * [[0, 1], [-1, 0]]
        let theta = 0.7_f64;
        let a = array![[0.0_f64, theta], [-theta, 0.0]];
        let (cos_a, sin_a) = sincos_expm(&a.view()).expect("sincos_expm rotation");

        // For A = [[0,θ],[-θ,0]] = θJ where J = [[0,1],[-1,0]], J^2 = -I:
        //   A^{2k} = (θJ)^{2k} = θ^{2k} J^{2k} = θ^{2k} (-I)^k = (-1)^k θ^{2k} I
        // Therefore:
        //   cos(A) = Σ (-1)^k A^{2k}/(2k)! = Σ (-1)^k (-1)^k θ^{2k} I /(2k)! = cosh(θ) * I
        //   sin(A) = Σ (-1)^k A^{2k+1}/(2k+1)! = A * sinh(θ)/θ
        //          = [[0,θ],[-θ,0]] * sinh(θ)/θ = [[0,sinh(θ)],[-sinh(θ),0]]
        assert_abs_diff_eq!(cos_a[[0, 0]], theta.cosh(), epsilon = 1e-10);
        assert_abs_diff_eq!(cos_a[[1, 1]], theta.cosh(), epsilon = 1e-10);
        assert_abs_diff_eq!(cos_a[[0, 1]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(cos_a[[1, 0]], 0.0, epsilon = 1e-10);

        assert_abs_diff_eq!(sin_a[[0, 0]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(sin_a[[1, 1]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(sin_a[[0, 1]], theta.sinh(), epsilon = 1e-10);
        assert_abs_diff_eq!(sin_a[[1, 0]], -theta.sinh(), epsilon = 1e-10);
    }

    // --- apply_schur ---

    #[test]
    fn test_apply_schur_exp() {
        let a = array![[0.5_f64, 0.0], [0.0, 1.0]];
        let exp_a = apply_schur(&a.view(), |x: f64| x.exp(), "exp").expect("apply_schur exp");
        assert_abs_diff_eq!(exp_a[[0, 0]], 0.5_f64.exp(), epsilon = 1e-10);
        assert_abs_diff_eq!(exp_a[[1, 1]], 1.0_f64.exp(), epsilon = 1e-10);
    }

    #[test]
    fn test_apply_schur_sqrt() {
        let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
        let sqrt_a = apply_schur(&a.view(), |x: f64| x.sqrt(), "sqrt").expect("apply_schur sqrt");
        assert_abs_diff_eq!(sqrt_a[[0, 0]], 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(sqrt_a[[1, 1]], 3.0, epsilon = 1e-8);
    }
}
