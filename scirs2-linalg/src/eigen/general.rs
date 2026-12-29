//! Real Schur decomposition and general (possibly non-symmetric) eigenvalue
//! decomposition, shared across the crate.
//!
//! This module implements the standard textbook pipeline (Golub & Van Loan,
//! *Matrix Computations*, the Francis double-shift QR algorithm; see also the
//! classic EISPACK `hqr`/`hqr2` routines):
//!
//! 1. Reduce the input matrix to upper Hessenberg form via Householder
//!    similarity transforms.
//! 2. Drive the Hessenberg form to real (quasi-upper-triangular) Schur form
//!    via the implicit double-shift QR algorithm with deflation
//!    ([`real_schur`]; both steps are
//!    [`scirs2_core::numeric::matrix_functions::real_schur`]).
//! 3. Extract eigenvalues from the Schur form's 1×1 / 2×2 diagonal blocks
//!    (real eigenvalues and complex-conjugate pairs respectively; see
//!    [`standard::extract_schur_eigenvalues`](super::standard::extract_schur_eigenvalues)).
//! 4. Recover right eigenvectors by back-substitution on the Schur form,
//!    then transform back through the accumulated orthogonal factor
//!    ([`general_eig`]).
//!
//! This is the single, real (non-placeholder) engine backing:
//! - [`crate::decomposition::schur`]
//! - [`crate::lapack::eig`]
//! - [`crate::eigen::advanced_precision_eig`]'s genuinely non-symmetric path
//!
//! Each of those used to carry its own independent, broken implementation
//! (a fixed count of *unshifted* QR iterations with no convergence check, or
//! an outright placeholder that only worked for already-diagonal input). This
//! module replaces all of them with one correct, convergence-checked
//! algorithm, per the crate's "no duplicated / fabricated implementations"
//! policy.
//!
//! # Scope note
//!
//! Unlike LAPACK's `dgebal`/EISPACK's `balanc`, this implementation does not
//! perform an explicit diagonal balancing pre-pass. Balancing improves
//! accuracy and iteration count for *badly scaled* matrices (entries
//! differing by many orders of magnitude); it is not required for
//! correctness. All eigenvalues/eigenvectors are still computed exactly (to
//! floating-point precision) for well-scaled input, which covers this
//! crate's documented use cases and test matrices.

use scirs2_core::ndarray::{Array1, Array2, ArrayView2};
use scirs2_core::numeric::matrix_functions::MatrixFunctionError;
use scirs2_core::numeric::{Complex, Float, NumAssign};
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};

/// Compute the real Schur decomposition `A = Z T Zᵀ` of a square matrix via
/// Hessenberg reduction followed by the Francis double-shift implicit QR
/// algorithm with deflation.
///
/// `t` is quasi-upper-triangular: 1×1 diagonal blocks are real eigenvalues;
/// 2×2 diagonal blocks (non-zero sub-diagonal entry) are complex-conjugate
/// eigenvalue pairs. `z` is orthogonal. Returns
/// [`LinalgError::ConvergenceError`] if the iteration budget is exhausted
/// before the whole matrix deflates (this should not happen for any
/// reasonably well-scaled input; see the module-level scope note).
pub(crate) fn real_schur<F>(a: &ArrayView2<F>) -> LinalgResult<(Array2<F>, Array2<F>)>
where
    F: Float + NumAssign,
{
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LinalgError::ShapeError(format!(
            "Matrix must be square for Schur decomposition, got shape {:?}",
            a.shape()
        )));
    }
    // `2^k a` has the same `z`, and no square of its elements overflows
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let k = crate::pow2_scale::unit_exponent(largest).unwrap_or(0);
    let scaled = crate::pow2_scale::scaled(a, k);
    let (z, mut t) = scirs2_core::numeric::matrix_functions::real_schur(&scaled.view()).map_err(
        |e| match e {
            MatrixFunctionError::NoConvergence => LinalgError::ConvergenceError(format!(
                "Real Schur decomposition of a {n}x{n} matrix: {e}"
            )),
            _ => LinalgError::InvalidInputError(format!("Real Schur decomposition: {e}")),
        },
    )?;
    t.mapv_inplace(|x| crate::pow2_scale::mul_pow2(x, -k));
    Ok((z, t))
}

/// Right eigenvectors of `z t zᵀ` for a real Schur form `(z, t)`, as the columns that belong to
/// `eigenvalues` (in the order of the diagonal of `t`, as
/// [`standard::extract_schur_eigenvalues`](super::standard::extract_schur_eigenvalues) gives them).
///
/// The columns have length one, and their largest element is real and positive; so the vector of a
/// real eigenvalue is real, and those of two conjugate eigenvalues are conjugate.
fn schur_eigenvectors<F>(
    t: &Array2<F>,
    z: &Array2<F>,
    eigenvalues: &Array1<Complex<F>>,
) -> Array2<Complex<F>>
where
    F: Float + NumAssign,
{
    let n = t.nrows();
    let zero = Complex::new(F::zero(), F::zero());
    let one = Complex::new(F::one(), F::zero());
    let mut upper = t.mapv(|x| Complex::new(x, F::zero()));
    let mut basis = z.mapv(|x| Complex::new(x, F::zero()));
    let mut diagonal = eigenvalues.to_owned();
    // A unitary rotation makes each block of two rows triangular.
    for k in 0..n.saturating_sub(1) {
        let below = upper[[k + 1, k]];
        if below == zero {
            continue;
        }
        // Eigenvector `(x, y)` of the block
        let x = eigenvalues[k] - upper[[k + 1, k + 1]];
        let size = x.norm().hypot(below.norm());
        let (c, s) = (x / size, below / size);
        for j in 0..n {
            let (p, q) = (upper[[k, j]], upper[[k + 1, j]]);
            upper[[k, j]] = c.conj() * p + s.conj() * q;
            upper[[k + 1, j]] = c * q - s * p;
        }
        for matrix in [&mut upper, &mut basis] {
            for i in 0..n {
                let (p, q) = (matrix[[i, k]], matrix[[i, k + 1]]);
                matrix[[i, k]] = p * c + q * s;
                matrix[[i, k + 1]] = q * c.conj() - p * s.conj();
            }
        }
        upper[[k + 1, k]] = zero;
        diagonal[k + 1] = eigenvalues[k + 1];
    }

    let size = t.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let smallest = (F::epsilon() * size).max(F::min_positive_value());
    let large = F::one() / F::epsilon();
    let mut vectors = Array2::from_elem((n, n), zero);
    for col in 0..n {
        let mut x = vec![zero; col + 1];
        x[col] = one;
        for i in (0..col).rev() {
            let sum = (i + 1..=col).fold(zero, |s, j| s + upper[[i, j]] * x[j]);
            let mut difference = diagonal[col] - diagonal[i];
            if difference.norm() < smallest {
                // Equal eigenvalues: another vector, or nearly the same one if there is no other
                difference = Complex::new(smallest, F::zero());
            }
            x[i] = sum / difference;
            let length = x[i].norm();
            if length > large {
                x[i..].iter_mut().for_each(|v| *v /= length);
            }
        }
        let column = Array1::from_shape_fn(n, |i| {
            (x.iter().enumerate()).fold(zero, |s, (j, v)| s + basis[[i, j]] * v)
        });
        let norm = column.iter().fold(F::zero(), |s, v| s.hypot(v.norm()));
        let peak = column
            .iter()
            .fold(zero, |m, v| if v.norm() > m.norm() { *v } else { m });
        let factor = peak.conj() / (peak.norm() * norm);
        let real = eigenvalues[col].im == F::zero();
        for (target, v) in vectors.column_mut(col).iter_mut().zip(&column) {
            let v = *v * factor;
            *target = if real {
                Complex::new(v.re, F::zero())
            } else {
                v
            };
        }
        if eigenvalues[col].im < F::zero() && col > 0 {
            let conjugate = vectors.column(col - 1).mapv(|v| v.conj());
            vectors.column_mut(col).assign(&conjugate);
        }
    }
    vectors
}

/// Compute eigenvalues *and* right eigenvectors of a general (possibly
/// non-symmetric) square matrix via [`real_schur`] followed by
/// back-substitution.
pub(crate) fn general_eig<F>(a: &ArrayView2<F>) -> super::standard::EigenResult<F>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let n = a.nrows();
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    if let Some(k) = crate::pow2_scale::unit_exponent(largest).filter(|k| *k != 0) {
        let (values, vectors) = general_eig(&crate::pow2_scale::scaled(a, k).view())?;
        let unscale = |x| crate::pow2_scale::mul_pow2(x, -k);
        let values = values.mapv(|z| Complex::new(unscale(z.re), unscale(z.im)));
        return Ok((values, vectors));
    }
    let (z, t) = real_schur(a)?;
    let eigenvalues = super::standard::extract_schur_eigenvalues(&t, n);
    let eigenvectors = schur_eigenvectors(&t, &z, &eigenvalues);
    Ok((eigenvalues, eigenvectors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    fn assert_orthogonal(q: &Array2<f64>, tol: f64) {
        let n = q.nrows();
        let qtq = q.t().dot(q);
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qtq[[i, j]] - expected).abs() < tol,
                    "Q not orthogonal at ({i},{j}): {}",
                    qtq[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_real_schur_nonsymmetric_companion() {
        // Companion matrix of (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6.
        let a = array![[6.0, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (z, t) = real_schur(&a.view()).expect("real_schur should converge");
        assert_orthogonal(&z, 1e-7);

        let recon = z.dot(&t).dot(&z.t());
        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(recon[[i, j]], a[[i, j]], epsilon = 1e-6);
            }
        }

        let n = 3;
        let eigenvalues = super::super::standard::extract_schur_eigenvalues(&t, n);
        let mut reals: Vec<f64> = eigenvalues.iter().map(|c| c.re).collect();
        reals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_relative_eq!(reals[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(reals[1], 2.0, epsilon = 1e-6);
        assert_relative_eq!(reals[2], 3.0, epsilon = 1e-6);
        for c in eigenvalues.iter() {
            assert!(c.im.abs() < 1e-6);
        }
    }

    #[test]
    fn test_general_eig_complex_pair() {
        // Rotation-like matrix with a genuine complex-conjugate pair:
        // eigenvalues 3 +/- 2i.
        let a = array![[3.0, -2.0], [2.0, 3.0]];
        let (eigenvalues, _eigenvectors) = general_eig(&a.view()).expect("general_eig failed");
        let mut ims: Vec<f64> = eigenvalues.iter().map(|c| c.im).collect();
        ims.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_relative_eq!(ims[0], -2.0, epsilon = 1e-8);
        assert_relative_eq!(ims[1], 2.0, epsilon = 1e-8);
        for c in eigenvalues.iter() {
            assert_relative_eq!(c.re, 3.0, epsilon = 1e-8);
        }
    }

    #[test]
    fn test_general_eig_eigenvector_residual_companion() {
        // Same companion matrix as above; verify A v = lambda v for every
        // computed (real) eigenpair using genuinely non-constant data.
        let a = array![[6.0, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (eigenvalues, eigenvectors) = general_eig(&a.view()).expect("general_eig failed");
        let n = 3;
        for col in 0..n {
            let lambda = eigenvalues[col];
            for i in 0..n {
                let mut av = Complex::new(0.0, 0.0);
                for j in 0..n {
                    av += Complex::new(a[[i, j]], 0.0) * eigenvectors[[j, col]];
                }
                let lv = lambda * eigenvectors[[i, col]];
                assert!(
                    (av - lv).norm() < 1e-6,
                    "A v != lambda v at col {col}, row {i}: {av:?} vs {lv:?}"
                );
            }
        }
    }
}
