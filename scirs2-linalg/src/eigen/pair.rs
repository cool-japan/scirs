//! Eigenvalues and the real generalized Schur form of a pair of square matrices `A x = λ B x`.
//!
//! `B` may be singular. For a number `σ` that is not an eigenvalue, `M = (A - σ B)⁻¹ B` has the same
//! eigenvectors and the eigenvalues `μ = 1 / (λ - σ)`, zero where `λ` is infinite; of a few numbers
//! that one is taken whose matrix `A - σ B` has the smallest condition number.

use super::standard::{eig, EigenResult};
use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{small_matrix, Complex, Float, NumAssign};
use std::iter::Sum;

/// The matrices in units of their largest elements, and the shift
struct ShiftedPair<F> {
    a_unit: F,
    b_unit: F,
    shift: F,
    /// `A - σ B`
    shifted: Array2<F>,
    b: Array2<F>,
    /// `(A - σ B)⁻¹ B`
    m: Array2<F>,
}

impl<F> ShiftedPair<F>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    fn new(a: &ArrayView2<F>, b: &ArrayView2<F>) -> LinalgResult<Self> {
        let n = a.nrows();
        if a.dim() != (n, n) || b.dim() != (n, n) || n == 0 {
            return Err(LinalgError::ShapeError(format!(
                "a pair of square matrices of the same size is needed, got {:?} and {:?}",
                a.shape(),
                b.shape()
            )));
        }
        if a.iter().chain(b.iter()).any(|x| !x.is_finite()) {
            return Err(LinalgError::InvalidInputError(
                "generalized eigenvalues: the matrices have values that are not finite".into(),
            ));
        }
        let unit = |m: &ArrayView2<F>| {
            let largest = m.iter().fold(F::zero(), |s, x| s.max(x.abs()));
            if largest > F::zero() {
                largest
            } else {
                F::one()
            }
        };
        let (a_unit, b_unit) = (unit(a), unit(b));
        let (a, b) = (a.mapv(|x| x / a_unit), b.mapv(|x| x / b_unit));
        let mut best: Option<(F, F, Array2<F>, Array2<F>)> = None;
        for shift in [0.0, 1.0, -1.0, 0.618, -1.732, 2.236] {
            let shift = F::from(shift).unwrap_or_else(F::zero);
            let shifted = &a - &(&b * shift);
            let elements: Vec<F> = shifted.iter().copied().collect();
            let Some(inverse) = small_matrix::inverse(n, &elements) else {
                continue;
            };
            let size = |m: &[F]| m.iter().fold(F::zero(), |s, x| s.max(x.abs()));
            let condition = size(&elements) * size(&inverse);
            if best.as_ref().is_none_or(|(c, ..)| condition < *c) {
                let inverse = Array2::from_shape_vec((n, n), inverse)
                    .map_err(|e| LinalgError::ShapeError(e.to_string()))?;
                best = Some((condition, shift, shifted, inverse));
            }
        }
        let (_, shift, shifted, inverse) = best.ok_or_else(|| {
            LinalgError::SingularMatrixError(
                "generalized eigenvalues: A - s B is singular for every number s".into(),
            )
        })?;
        let m = inverse.dot(&b);
        Ok(Self {
            a_unit,
            b_unit,
            shift,
            shifted,
            b,
            m,
        })
    }
}

/// Eigenvalues, infinite ones as `(∞, 0)`, and the eigenvectors of length one as columns
pub(crate) fn eig_pair<F>(a: &ArrayView2<F>, b: &ArrayView2<F>) -> EigenResult<F>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let pair = ShiftedPair::new(a, b)?;
    let (inverses, vectors) = eig(&pair.m.view(), None)?;
    let size = pair.m.iter().fold(F::zero(), |s, x| s + x.abs());
    let limit = F::epsilon() * size;
    let unit = pair.a_unit / pair.b_unit;
    let values = inverses.mapv(|mu| {
        if mu.norm() <= limit {
            return Complex::new(F::infinity(), F::zero());
        }
        let value = mu.inv();
        Complex::new((value.re + pair.shift) * unit, value.im * unit)
    });
    Ok((values, vectors))
}

/// Orthogonal `q`, `z`, quasi-triangular `s` and triangular `t` with `a = q s zᵀ` and `b = q t zᵀ`
#[allow(clippy::type_complexity)]
pub(crate) fn generalized_schur<F>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<(Array2<F>, Array2<F>, Array2<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + ScalarOperand + 'static,
{
    let pair = ShiftedPair::new(a, b)?;
    let n = pair.m.nrows();
    // With M = z w zᵀ and (A - σ B) z = q r, qᵀ B z = r w has the blocks of w, and so has
    // qᵀ A z = r + σ r w.
    let (z, w) = super::general::real_schur(&pair.m.view())?;
    let (mut q, _) = crate::decomposition::qr(&pair.shifted.dot(&z).view(), None)?;
    let mut s_form = q
        .t()
        .dot(&(&pair.shifted + &(&pair.b * pair.shift)))
        .dot(&z);
    let mut t_form = q.t().dot(&pair.b).dot(&z);
    for i in 1..n {
        if w[[i, i - 1]] != F::zero() {
            // A rotation of the two rows makes the block of `t` triangular.
            let (x, y) = (t_form[[i - 1, i - 1]], t_form[[i, i - 1]]);
            let r = x.hypot(y);
            if r > F::zero() {
                let (cos, sin) = (x / r, y / r);
                rotate_rows(&mut s_form, i, cos, sin);
                rotate_rows(&mut t_form, i, cos, sin);
                q.swap_axes(0, 1);
                rotate_rows(&mut q, i, cos, sin);
                q.swap_axes(0, 1);
            }
        }
    }
    for i in 0..n {
        let blocked = i > 0 && w[[i, i - 1]] != F::zero();
        let first = if blocked { i - 1 } else { i };
        s_form.slice_mut(s![i, ..first]).fill(F::zero());
        t_form.slice_mut(s![i, ..i]).fill(F::zero());
    }
    let (a_unit, b_unit) = (pair.a_unit, pair.b_unit);
    Ok((
        q,
        s_form.mapv(|x| x * a_unit),
        t_form.mapv(|x| x * b_unit),
        z,
    ))
}

/// Rotates the rows `i - 1` and `i`.
fn rotate_rows<F: Float + NumAssign>(m: &mut Array2<F>, i: usize, cos: F, sin: F) {
    for mut column in m.columns_mut() {
        let (x, y) = (column[i - 1], column[i]);
        column[i - 1] = cos * x + sin * y;
        column[i] = cos * y - sin * x;
    }
}

/// The columns of a complex matrix of eigenvectors in the form of LAPACK: of a pair of complex
/// eigenvalues, the first column holds the real part and the second one the imaginary part of the
/// vector of the first eigenvalue.
pub(crate) fn real_columns<F: Float>(
    values: &Array1<Complex<F>>,
    vectors: &Array2<Complex<F>>,
) -> Array2<F> {
    let n = values.len();
    let mut columns = vectors.mapv(|x| x.re);
    let mut i = 0;
    while i < n {
        if values[i].im != F::zero() && i + 1 < n {
            columns
                .column_mut(i + 1)
                .assign(&vectors.column(i).mapv(|x| x.im));
            i += 1;
        }
        i += 1;
    }
    columns
}
