//! Square root, sign and logarithm of symmetric matrices under the names of Zolotarev.
//!
//! The functions compute the eigenvalues of the matrix, or its Schur form, and then need no
//! rational approximation: the square root and the sign of a number are exact. Zolotarev's
//! approximation of the sign itself is [`crate::eigen::zolotarev::zolotarev_sign`].
//!
//! ## Methods
//!
//! - **`sqrtm_zolotarev`**: Matrix square root of a symmetric positive definite matrix.
//! - **`signm_zolotarev`**: Matrix sign function of a symmetric matrix.
//! - **`logm_zolotarev`**: Matrix logarithm, see [`crate::matrix_functions::logm`].
//! - **`matfun_auto`**: Dispatcher for all three functions.
//!
//! ## References
//!
//! - Nakatsukasa, Y. & Freund, R. W. (2016). "Computing fundamental matrix
//!   decompositions accurately via the matrix sign function in two iterations."
//! - Higham, N. J. (2008). "Functions of Matrices: Theory and Computation."
//! - Golub, G. H. & Welsch, J. H. (1969). "Calculation of Gauss Quadrature Rules."

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::Debug;
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for Zolotarev-based matrix function approximations. The functions of this
/// module validate nothing against it and do not use it any more.
#[derive(Debug, Clone)]
pub struct ZolotarevConfig {
    /// Degree of the Zolotarev rational approximation (number of pole-residue pairs).
    pub degree: usize,
    /// Spectral gap parameter δ: eigenvalues are assumed to lie in [δ, 1] after
    /// normalisation, or in [-1, -δ] ∪ [δ, 1] for the sign function.
    pub delta: f64,
    /// Convergence tolerance for iterative refinement and SVD truncation.
    pub tol: f64,
}

impl Default for ZolotarevConfig {
    fn default() -> Self {
        Self {
            degree: 8,
            delta: 0.1,
            tol: 1e-10,
        }
    }
}

// ---------------------------------------------------------------------------
// Matrix function selector
// ---------------------------------------------------------------------------

/// Select which matrix function to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatFun {
    /// Matrix square root A^{1/2}.
    Sqrt,
    /// Matrix sign function sign(A).
    Sign,
    /// Matrix logarithm log(A).
    Log,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Trait alias for floating-point types used in this module.
pub trait ZolotarevFloat:
    Float
    + NumAssign
    + Sum
    + Debug
    + Clone
    + scirs2_core::ndarray::ScalarOperand
    + scirs2_core::numeric::FromPrimitive
    + Send
    + Sync
    + 'static
{
}

impl<F> ZolotarevFloat for F where
    F: Float
        + NumAssign
        + Sum
        + Debug
        + Clone
        + scirs2_core::ndarray::ScalarOperand
        + scirs2_core::numeric::FromPrimitive
        + Send
        + Sync
        + 'static
{
}

/// Simple n×n matrix multiply.
fn matmul<F: ZolotarevFloat>(a: &Array2<F>, b: &Array2<F>) -> LinalgResult<Array2<F>> {
    let (m, k) = (a.nrows(), a.ncols());
    let (k2, n) = (b.nrows(), b.ncols());
    if k != k2 {
        return Err(LinalgError::DimensionError(format!(
            "matmul: inner dims {} != {}",
            k, k2
        )));
    }
    let mut c = Array2::<F>::zeros((m, n));
    for i in 0..m {
        for l in 0..k {
            let a_il = a[[i, l]];
            if a_il == F::zero() {
                continue;
            }
            for j in 0..n {
                c[[i, j]] += a_il * b[[l, j]];
            }
        }
    }
    Ok(c)
}

/// Frobenius norm.
#[cfg(test)]
fn frob_norm<F: ZolotarevFloat>(a: &Array2<F>) -> F {
    let mut s = F::zero();
    for &v in a.iter() {
        s += v * v;
    }
    s.sqrt()
}

/// Apply a scalar function `r` to a **real diagonal** matrix.
///
/// `t` contains the diagonal entries; returns diag(r(t[0]), …, r(t[n-1])).
fn apply_to_diagonal<F, R>(t: &Array2<F>, r: R) -> Array2<F>
where
    F: ZolotarevFloat,
    R: Fn(F) -> F,
{
    let n = t.nrows();
    let mut result = Array2::<F>::zeros((n, n));
    for i in 0..n {
        result[[i, i]] = r(t[[i, i]]);
    }
    result
}

// ---------------------------------------------------------------------------
// Schur decomposition (real, symmetric case via eigendecomposition)
// ---------------------------------------------------------------------------

/// Compute a decomposition A = Q·T·Q^T of a symmetric matrix.
///
/// Returns `(Q, T)` where T is diagonal with the eigenvalues; a matrix that is not symmetric is
/// an error.
fn schur_spd<F: ZolotarevFloat>(a: &ArrayView2<F>) -> LinalgResult<(Array2<F>, Array2<F>)> {
    let (eigenvalues, q) = crate::matrix_functions::kernel::symmetric_eigen(a)?;
    let narrow = |x: f64| <F as scirs2_core::numeric::NumCast>::from(x).unwrap_or_else(F::nan);
    let mut t = Array2::<F>::zeros(a.raw_dim());
    for (d, x) in t.diag_mut().iter_mut().zip(eigenvalues) {
        *d = narrow(x);
    }
    Ok((q.mapv(narrow), t))
}

// ---------------------------------------------------------------------------
// sqrtm_zolotarev
// ---------------------------------------------------------------------------

/// Compute the matrix square root of a symmetric positive definite matrix.
///
/// The algorithm:
/// 1. Compute the eigendecomposition A = Q·Λ·Qᵀ; a matrix that is not symmetric is an error.
/// 2. Reconstruct A^{1/2} = Q · diag(√λ) · Qᵀ.
///
/// # Arguments
///
/// * `a`      — Symmetric positive definite matrix.
/// * `config` — Without effect.
///
/// # Returns
///
/// Matrix square root of `a`.
///
/// # Examples
///
/// ```ignore
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions_zolotarev::{ZolotarevConfig, sqrtm_zolotarev};
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let s = sqrtm_zolotarev(&a.view(), &ZolotarevConfig::default()).unwrap();
/// // s ≈ [[2.0, 0.0], [0.0, 3.0]]
/// assert!((s[[0,0]] - 2.0).abs() < 1e-6);
/// ```
pub fn sqrtm_zolotarev<F>(a: &ArrayView2<F>, config: &ZolotarevConfig) -> LinalgResult<Array2<F>>
where
    F: ZolotarevFloat,
{
    let n = a.nrows();
    if n == 0 {
        return Err(LinalgError::ShapeError(
            "sqrtm_zolotarev: empty matrix".to_string(),
        ));
    }
    if a.ncols() != n {
        return Err(LinalgError::ShapeError(
            "sqrtm_zolotarev: must be square".to_string(),
        ));
    }

    // Eigendecomposition A = Q Λ Qᵀ
    let (q, t) = schur_spd(a)?;

    // The eigenvalues are known here, and the square root of a number needs no approximation.
    let _ = config;
    if let Some(lambda) = t.diag().iter().find(|x| **x <= F::zero()) {
        return Err(LinalgError::NonPositiveDefiniteError(format!(
            "sqrtm_zolotarev: matrix has the non-positive eigenvalue {}",
            lambda.to_f64().unwrap_or(f64::NAN)
        )));
    }
    let sqrt_t = apply_to_diagonal(&t, |v| v.sqrt());

    // A^{1/2} = Q · sqrt(T) · Qᵀ
    let q_sqrt_t = matmul(&q, &sqrt_t)?;
    let qt = q.t().to_owned();
    let result = matmul(&q_sqrt_t, &qt)?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// signm_zolotarev
// ---------------------------------------------------------------------------

/// Compute the matrix sign function of a symmetric matrix.
///
/// For A = Q·Λ·Qᵀ this is sign(A) = Q·sign(Λ)·Qᵀ. A matrix that is not symmetric is an error:
/// use [`crate::matrix_functions::signm`].
///
/// # Arguments
///
/// * `a`      — Symmetric matrix without the eigenvalue 0.
/// * `config` — Without effect.
///
/// # Returns
///
/// Matrix sign function of `a`.
///
/// # Examples
///
/// ```ignore
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions_zolotarev::{ZolotarevConfig, signm_zolotarev};
///
/// let a = array![[2.0_f64, 0.0], [0.0, 3.0]];
/// let s = signm_zolotarev(&a.view(), &ZolotarevConfig::default()).unwrap();
/// // sign of positive definite = identity
/// assert!((s[[0,0]] - 1.0).abs() < 1e-6);
/// ```
pub fn signm_zolotarev<F>(a: &ArrayView2<F>, config: &ZolotarevConfig) -> LinalgResult<Array2<F>>
where
    F: ZolotarevFloat,
{
    let n = a.nrows();
    if n == 0 {
        return Err(LinalgError::ShapeError(
            "signm_zolotarev: empty matrix".to_string(),
        ));
    }
    if a.ncols() != n {
        return Err(LinalgError::ShapeError(
            "signm_zolotarev: must be square".to_string(),
        ));
    }

    // Eigendecomposition
    let (q, t) = schur_spd(a)?;

    // The eigenvalues are known here, and so are their signs: a rational approximation would only
    // add its error (2.7e-2 with the default degree for a matrix with a condition number of 8).
    let _ = config;
    if t.diag().iter().any(|x| *x == F::zero()) {
        return Err(LinalgError::SingularMatrixError(
            "signm_zolotarev: the sign of a singular matrix is not defined".to_string(),
        ));
    }
    let sign_t = apply_to_diagonal(&t, |v| v.signum());

    // Reconstruct sign(A) = Q · sign(T) · Qᵀ
    let q_sign_t = matmul(&q, &sign_t)?;
    let qt = q.t().to_owned();
    matmul(&q_sign_t, &qt)
}

// ---------------------------------------------------------------------------
// logm_zolotarev
// ---------------------------------------------------------------------------

/// Compute the matrix logarithm, the same function as [`crate::matrix_functions::logm`].
///
/// Gauss–Legendre quadrature of the integral representation
///   `log(A) = (A - I) · ∫₀¹ [t·I + (1-t)·A]⁻¹ dt`
/// is accurate near the identity only (there it is the Padé approximant), so that square roots
/// bring the matrix there first.
///
/// # Arguments
///
/// * `a`      — Square positive definite matrix.
/// * `config` — Without effect.
///
/// # Returns
///
/// Matrix logarithm of `a`.
///
/// # Examples
///
/// ```ignore
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions_zolotarev::{ZolotarevConfig, logm_zolotarev};
///
/// let a = array![[std::f64::consts::E, 0.0], [0.0, 1.0]];
/// let l = logm_zolotarev(&a.view(), &ZolotarevConfig::default()).unwrap();
/// assert!((l[[0,0]] - 1.0).abs() < 1e-6);
/// assert!((l[[1,1]]).abs() < 1e-6);
/// ```
pub fn logm_zolotarev<F>(a: &ArrayView2<F>, config: &ZolotarevConfig) -> LinalgResult<Array2<F>>
where
    F: ZolotarevFloat,
{
    if a.is_empty() {
        return Err(LinalgError::ShapeError(
            "logm_zolotarev: empty matrix".to_string(),
        ));
    }
    let _ = config;
    crate::matrix_functions::kernel::evaluate(a, scirs2_core::numeric::matrix_functions::logm)
}

// ---------------------------------------------------------------------------
// matfun_auto dispatcher
// ---------------------------------------------------------------------------

/// Compute a matrix function by its name.
///
/// Dispatches to `sqrtm_zolotarev`, `signm_zolotarev`, or `logm_zolotarev`
/// based on the `fun` parameter.
///
/// # Arguments
///
/// * `a`      — Input square matrix.
/// * `fun`    — Which matrix function to compute.
/// * `config` — Without effect.
///
/// # Returns
///
/// The requested matrix function of `a`.
///
/// # Examples
///
/// ```ignore
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions_zolotarev::{ZolotarevConfig, MatFun, matfun_auto};
///
/// let a = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let config = ZolotarevConfig::default();
/// let s = matfun_auto(&a.view(), MatFun::Sqrt, &config).unwrap();
/// assert!((s[[0,0]] - 2.0).abs() < 1e-6);
/// assert!((s[[1,1]] - 3.0).abs() < 1e-6);
/// ```
pub fn matfun_auto<F>(
    a: &ArrayView2<F>,
    fun: MatFun,
    config: &ZolotarevConfig,
) -> LinalgResult<Array2<F>>
where
    F: ZolotarevFloat,
{
    match fun {
        MatFun::Sqrt => sqrtm_zolotarev(a, config),
        MatFun::Sign => signm_zolotarev(a, config),
        MatFun::Log => logm_zolotarev(a, config),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// Simple positive definite 2×2 test matrix.
    fn spd2() -> Array2<f64> {
        array![[4.0, 0.0], [0.0, 9.0]]
    }

    /// Scaled identity.
    fn scaled_id(n: usize, s: f64) -> Array2<f64> {
        let mut m = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            m[[i, i]] = s;
        }
        m
    }

    #[test]
    fn test_zolotarev_config_defaults() {
        let cfg = ZolotarevConfig::default();
        assert_eq!(cfg.degree, 8);
        assert!((cfg.delta - 0.1).abs() < 1e-12);
        assert!(cfg.tol < 1e-9);
    }

    #[test]
    fn test_sqrtm_zolotarev_spd2() {
        let a = spd2();
        let config = ZolotarevConfig::default();
        let s = sqrtm_zolotarev(&a.view(), &config).expect("sqrtm failed");
        // s·s should equal a
        let ss = matmul(&s, &s).expect("matmul");
        let err = frob_norm(&(ss - a));
        assert!(err < 1e-8, "sqrtm·sqrtm ≠ a: Frobenius error = {}", err);
    }

    #[test]
    fn test_sqrtm_positive_definite_eigenvalues() {
        let a = array![[5.0_f64, 1.0], [1.0, 3.0]];
        let config = ZolotarevConfig::default();
        let s = sqrtm_zolotarev(&a.view(), &config).expect("sqrtm");
        // All diagonal entries of the sqrt of a SPD matrix must be positive
        assert!(
            s[[0, 0]] > 0.0,
            "sqrt eigenvalue 0 not positive: {}",
            s[[0, 0]]
        );
        assert!(
            s[[1, 1]] > 0.0,
            "sqrt eigenvalue 1 not positive: {}",
            s[[1, 1]]
        );
    }

    #[test]
    fn test_sqrtm_identity() {
        let n = 4;
        let id = Array2::<f64>::eye(n);
        let config = ZolotarevConfig::default();
        let s = sqrtm_zolotarev(&id.view(), &config).expect("sqrtm identity");
        // sqrt(I) = I
        let err = frob_norm(&(s - &id));
        assert!(err < 1e-8, "sqrt(I) ≠ I: error = {}", err);
    }

    #[test]
    fn test_signm_positive_definite_is_identity() {
        let a = spd2();
        let config = ZolotarevConfig::default();
        let s = signm_zolotarev(&a.view(), &config).expect("signm");
        // sign of positive definite = I
        let id = Array2::<f64>::eye(2);
        let err = frob_norm(&(s - id));
        assert!(err < 1e-6, "sign(PD) ≠ I: error = {}", err);
    }

    #[test]
    fn test_signm_of_squared_positive_definite() {
        // A positive definite, so sign(A) = I; A² is also PD so sign(A²) = I
        let a = array![[2.0_f64, 0.0], [0.0, 3.0]];
        let a2 = matmul(&a, &a).expect("matmul");
        let config = ZolotarevConfig::default();
        let s = signm_zolotarev(&a2.view(), &config).expect("signm a2");
        let id = Array2::<f64>::eye(2);
        let err = frob_norm(&(s - id));
        assert!(err < 1e-6, "sign(A²) ≠ I: error = {}", err);
    }

    #[test]
    fn test_logm_identity_is_zero() {
        let n = 2;
        let id = Array2::<f64>::eye(n);
        let config = ZolotarevConfig::default();
        let l = logm_zolotarev(&id.view(), &config).expect("logm I");
        let err = frob_norm(&l);
        assert!(err < 1e-8, "logm(I) ≠ 0: Frobenius norm = {}", err);
    }

    #[test]
    fn test_logm_explogm_roundtrip() {
        // exp(log(A)) ≈ A for positive definite A
        let a = array![[3.0_f64, 0.5], [0.5, 2.0]];
        let config = ZolotarevConfig::default();
        let la = logm_zolotarev(&a.view(), &config).expect("logm");
        let ela = crate::matrix_functions::expm(&la.view(), None).expect("expm");
        let err = frob_norm(&(ela - &a));
        assert!(err < 5e-3, "exp(log(A)) ≠ A: error = {}", err);
    }

    #[test]
    fn test_logm_near_identity() {
        // log(I + ε·X) ≈ ε·X + O(ε²) for small ε
        let eps = 0.01_f64;
        let x = array![[0.5_f64, 0.3], [0.1, 0.4]];
        let id = Array2::<f64>::eye(2);
        let a = &id + &x * eps;
        let config = ZolotarevConfig::default();
        let l = logm_zolotarev(&a.view(), &config).expect("logm near id");
        // l ≈ eps * x
        for i in 0..2 {
            for j in 0..2 {
                let expected = eps * x[[i, j]];
                assert!(
                    (l[[i, j]] - expected).abs() < 1e-4,
                    "logm near id mismatch [{},{}]: got {} expected {}",
                    i,
                    j,
                    l[[i, j]],
                    expected
                );
            }
        }
    }

    #[test]
    fn test_matfun_auto_sqrt_dispatch() {
        let a = spd2();
        let config = ZolotarevConfig::default();
        let s_direct = sqrtm_zolotarev(&a.view(), &config).expect("direct sqrt");
        let s_auto = matfun_auto(&a.view(), MatFun::Sqrt, &config).expect("auto sqrt");
        let err = frob_norm(&(s_direct - s_auto));
        assert!(
            err < 1e-12,
            "matfun_auto Sqrt diverges from direct: {}",
            err
        );
    }

    #[test]
    fn test_matfun_auto_sign_dispatch() {
        let a = spd2();
        let config = ZolotarevConfig::default();
        let s_direct = signm_zolotarev(&a.view(), &config).expect("direct sign");
        let s_auto = matfun_auto(&a.view(), MatFun::Sign, &config).expect("auto sign");
        let err = frob_norm(&(s_direct - s_auto));
        assert!(
            err < 1e-12,
            "matfun_auto Sign diverges from direct: {}",
            err
        );
    }

    #[test]
    fn test_matfun_auto_log_dispatch() {
        let a = array![[2.0_f64, 0.0], [0.0, 3.0]];
        let config = ZolotarevConfig::default();
        let l_direct = logm_zolotarev(&a.view(), &config).expect("direct logm");
        let l_auto = matfun_auto(&a.view(), MatFun::Log, &config).expect("auto logm");
        let err = frob_norm(&(l_direct - l_auto));
        assert!(err < 1e-12, "matfun_auto Log diverges from direct: {}", err);
    }

    #[test]
    fn test_sqrtm_scaled_identity() {
        // sqrt(s·I) = sqrt(s)·I
        let s = 9.0_f64;
        let n = 3;
        let a = scaled_id(n, s);
        let config = ZolotarevConfig::default();
        let sq = sqrtm_zolotarev(&a.view(), &config).expect("sqrtm scaled id");
        let expected = scaled_id(n, s.sqrt());
        let err = frob_norm(&(sq - expected));
        assert!(err < 1e-8, "sqrtm(s·I) error = {}", err);
    }
}
