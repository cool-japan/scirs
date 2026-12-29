//! The real Schur form: Householder reduction to Hessenberg form and the implicit double-shift QR
//! iteration of J. G. F. Francis, as in Golub and Van Loan, *Matrix Computations*.

use super::MatrixFunctionError;
use crate::ndarray::{Array2, ArrayView2};
use crate::numeric::{Float, NumAssign};

/// Real Schur form `a = z t z^T` of a square matrix, as `(z, t)`
///
/// `z` is orthogonal. `t` is zero below the diagonal except for the blocks of two rows whose
/// eigenvalues are a pair of complex conjugates.
///
/// # Errors
///
/// The matrix is not square, has values that are not finite, or the iteration does not converge.
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_core::numeric::matrix_functions::real_schur;
///
/// let a = array![[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
/// let (z, t) = real_schur(&a.view()).expect("a finite square matrix");
/// let error: f64 = (z.dot(&t).dot(&z.t()) - &a).iter().map(|x| x.abs()).sum();
/// assert!(error < 1e-13);
/// assert_eq!(t[[1, 0]], 0.0);
/// ```
pub fn real_schur<F>(a: &ArrayView2<F>) -> Result<(Array2<F>, Array2<F>), MatrixFunctionError>
where
    F: Float + NumAssign,
{
    let (n, cols) = a.dim();
    if n != cols {
        return Err(MatrixFunctionError::NotSquare { rows: n, cols });
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(MatrixFunctionError::NotFinite);
    }

    // The thresholds are for matrices with elements up to one
    let largest = a.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    if largest == F::zero() {
        return Ok((Array2::eye(n), a.to_owned()));
    }
    let two = F::one() + F::one();
    let unit = if largest <= F::one() && largest >= F::one() / two {
        F::one()
    } else {
        largest
    };

    let (mut t, mut z) = hessenberg_form(&a.mapv(|x| x / unit).view());
    let size = t.iter().fold(F::zero(), |s, &x| s + x * x).sqrt();
    let mut p = n;
    let max_total_iter = 30 * n + 100;
    let mut total_iter = 0usize;
    let mut iter_since_deflation = 0usize;

    while p > 2 {
        // Find the largest l such that t[l, l-1] is negligible (or 0 if none).
        let mut l = p - 1;
        while l > 0 {
            let sub = t[[l, l - 1]].abs();
            let scale = t[[l - 1, l - 1]].abs() + t[[l, l]].abs();
            // The first criterion is the exact one for small eigenvalues beside large ones. With
            // many equal eigenvalues the rounding errors of a step may stay above it; then an
            // element is dropped that is a rounding error of the whole matrix.
            let threshold = if scale > F::zero() && iter_since_deflation < 10 {
                F::epsilon() * scale
            } else {
                F::epsilon() * size
            };
            if sub <= threshold {
                t[[l, l - 1]] = F::zero();
                break;
            }
            l -= 1;
        }

        if l == p - 1 {
            p -= 1;
            iter_since_deflation = 0;
        } else if l == p - 2 {
            deflate_or_split_2x2(&mut t, &mut z, l);
            p -= 2;
            iter_since_deflation = 0;
        } else {
            total_iter += 1;
            iter_since_deflation += 1;
            if total_iter > max_total_iter {
                return Err(MatrixFunctionError::NoConvergence);
            }
            let exceptional = iter_since_deflation > 0 && iter_since_deflation % 12 == 0;
            francis_double_shift_step(&mut t, &mut z, l, p, exceptional);
        }
    }

    if p == 2 {
        deflate_or_split_2x2(&mut t, &mut z, 0);
    }

    // What is left below the blocks are rounding errors
    for ((i, j), x) in t.indexed_iter_mut() {
        *x = if i > j + 1 { F::zero() } else { *x * unit };
    }
    Ok((z, t))
}

/// Build a normalized Householder vector `v` such that applying the
/// reflector `I - 2 v vᵀ` to `x` zeroes every component but the first.
/// Returns `None` when `x` is already (numerically) proportional to `e₁`.
fn householder_reflector<F>(x: &[F]) -> Option<Vec<F>>
where
    F: Float + NumAssign,
{
    let norm_sq = x.iter().fold(F::zero(), |acc, &v| acc + v * v);
    let norm = norm_sq.sqrt();
    if norm <= F::epsilon() {
        return None;
    }
    let alpha = if x[0] >= F::zero() { -norm } else { norm };
    let mut v: Vec<F> = x.to_vec();
    v[0] -= alpha;
    let v_norm = v.iter().fold(F::zero(), |acc, &val| acc + val * val).sqrt();
    if v_norm <= F::epsilon() {
        return None;
    }
    for item in v.iter_mut() {
        *item /= v_norm;
    }
    Some(v)
}

/// Apply the similarity transform `M := (I - 2 v vᵀ) M (I - 2 v vᵀ)` to `t`,
/// restricted to the rows/columns listed in `idx` (`v[k]` corresponds to row
/// / column `idx[k]`), and accumulate the same reflector into `z`'s columns
/// (`z := z (I - 2 v vᵀ)`), so that `t = zᵀ · (original t) · z` is preserved
/// as an invariant across repeated calls when `t`/`z` start as `(A, I)`.
fn apply_householder_similarity<F>(t: &mut Array2<F>, z: &mut Array2<F>, idx: &[usize], v: &[F])
where
    F: Float + NumAssign,
{
    let n = t.nrows();
    let two = F::one() + F::one();

    // Left: T := (I - 2vvᵀ) T  (only rows in `idx` change).
    for j in 0..n {
        let mut dot = F::zero();
        for (k, &r) in idx.iter().enumerate() {
            dot += v[k] * t[[r, j]];
        }
        let f = two * dot;
        for (k, &r) in idx.iter().enumerate() {
            t[[r, j]] -= f * v[k];
        }
    }
    // Right: T := T (I - 2vvᵀ)  (only columns in `idx` change).
    for i in 0..n {
        let mut dot = F::zero();
        for (k, &c) in idx.iter().enumerate() {
            dot += t[[i, c]] * v[k];
        }
        let f = two * dot;
        for (k, &c) in idx.iter().enumerate() {
            t[[i, c]] -= f * v[k];
        }
    }
    // Z := Z (I - 2vvᵀ).
    for i in 0..n {
        let mut dot = F::zero();
        for (k, &c) in idx.iter().enumerate() {
            dot += z[[i, c]] * v[k];
        }
        let f = two * dot;
        for (k, &c) in idx.iter().enumerate() {
            z[[i, c]] -= f * v[k];
        }
    }
}

/// Reduce a general real matrix to upper Hessenberg form via Householder
/// similarity transforms. Returns `(h, q)` with `q` orthogonal and
/// `a ≈ q · h · qᵀ`.
pub(super) fn hessenberg_form<F>(a: &ArrayView2<F>) -> (Array2<F>, Array2<F>)
where
    F: Float + NumAssign,
{
    let n = a.nrows();
    let mut h = a.to_owned();
    let mut q = Array2::<F>::eye(n);

    if n < 3 {
        return (h, q);
    }

    for k in 0..n - 2 {
        let col_len = n - k - 1;
        let mut x: Vec<F> = Vec::with_capacity(col_len);
        for i in 0..col_len {
            x.push(h[[k + 1 + i, k]]);
        }
        if let Some(v) = householder_reflector(&x) {
            let idx: Vec<usize> = (0..col_len).map(|i| k + 1 + i).collect();
            apply_householder_similarity(&mut h, &mut q, &idx, &v);
        }
        (k + 2..n).for_each(|i| h[[i, k]] = F::zero());
    }

    (h, q)
}

/// Apply a plane rotation `R = [[cs, -sn], [sn, cs]]` (embedded at rows/cols
/// `l, l+1` of the full `n×n` matrices) as a similarity transform:
/// `t := Rᵀ t R`, `z := z R`.
fn apply_plane_rotation<F>(t: &mut Array2<F>, z: &mut Array2<F>, l: usize, cs: F, sn: F)
where
    F: Float + NumAssign,
{
    let n = t.nrows();
    let i0 = l;
    let i1 = l + 1;

    for j in 0..n {
        let a0 = t[[i0, j]];
        let a1 = t[[i1, j]];
        t[[i0, j]] = cs * a0 + sn * a1;
        t[[i1, j]] = cs * a1 - sn * a0;
    }
    for i in 0..n {
        let a0 = t[[i, i0]];
        let a1 = t[[i, i1]];
        t[[i, i0]] = cs * a0 + sn * a1;
        t[[i, i1]] = cs * a1 - sn * a0;
    }
    for i in 0..n {
        let a0 = z[[i, i0]];
        let a1 = z[[i, i1]];
        z[[i, i0]] = cs * a0 + sn * a1;
        z[[i, i1]] = cs * a1 - sn * a0;
    }
}

/// Given a 2×2 diagonal block of an (otherwise already-deflated) quasi-Schur
/// matrix at rows/columns `(l, l+1)`, either confirm it as a genuine
/// complex-conjugate eigenvalue pair (left untouched — its trace/determinant
/// already encode the pair correctly) or, if its eigenvalues are real, apply
/// a similarity rotation that zeroes the sub-diagonal entry exactly so the
/// two real eigenvalues land cleanly on the diagonal.
fn deflate_or_split_2x2<F>(t: &mut Array2<F>, z: &mut Array2<F>, l: usize)
where
    F: Float + NumAssign,
{
    let a = t[[l, l]];
    let b = t[[l, l + 1]];
    let c = t[[l + 1, l]];
    let d = t[[l + 1, l + 1]];

    if c == F::zero() {
        return; // Already upper triangular.
    }

    let two = F::one() + F::one();
    let four = two + two;
    let trace = a + d;
    let disc = (a - d) * (a - d) + four * b * c;
    if disc < F::zero() {
        return; // Genuine complex-conjugate pair; leave the block intact.
    }

    let sqrt_disc = disc.sqrt();
    let lambda1 = (trace + sqrt_disc) / two;

    // Null vector of (block - lambda1 * I): the longer one of two, for small rounding errors
    let first = (b, lambda1 - a);
    let second = (lambda1 - d, c);
    let length = |v: (F, F)| v.0.abs() + v.1.abs();
    let (mut v0, mut v1) = if length(first) >= length(second) {
        first
    } else {
        second
    };
    let norm = (v0 * v0 + v1 * v1).sqrt();
    if norm <= F::epsilon() {
        return;
    }
    v0 /= norm;
    v1 /= norm;

    apply_plane_rotation(t, z, l, v0, v1);
    t[[l + 1, l]] = F::zero();
}

/// One double-shift step on the rows and columns `l..p` (at least three): the shifts are the
/// eigenvalues of the last two rows, or fixed ones if `exceptional`.
fn francis_double_shift_step<F>(
    t: &mut Array2<F>,
    z: &mut Array2<F>,
    l: usize,
    p: usize,
    exceptional: bool,
) where
    F: Float + NumAssign,
{
    let two = F::one() + F::one();
    let n = t.nrows();
    let (sum, product) = if exceptional {
        // The values of EISPACK's `hqr`
        let size = t[[p - 1, p - 2]].abs() + t[[p - 2, p - 3]].abs();
        ((F::one() + F::one() / two) * size, size * size)
    } else {
        let (a, b) = (t[[p - 2, p - 2]], t[[p - 2, p - 1]]);
        let (c, d) = (t[[p - 1, p - 2]], t[[p - 1, p - 1]]);
        (a + d, a * d - b * c)
    };

    // First column of `t^2 - sum t + product`, divided by the first element below the diagonal
    let below = t[[l + 1, l]];
    let mut column = [
        (t[[l, l]] * (t[[l, l]] - sum) + product) / below + t[[l, l + 1]],
        t[[l, l]] + t[[l + 1, l + 1]] - sum,
        t[[l + 2, l + 1]],
    ];
    for k in l..p - 1 {
        let size = 3.min(p - k);
        let scale = column[..size].iter().fold(F::zero(), |m, x| m.max(x.abs()));
        let reflector = if scale > F::zero() {
            let scaled: Vec<F> = column[..size].iter().map(|&x| x / scale).collect();
            householder_reflector(&scaled)
        } else {
            None
        };
        if let Some(v) = reflector {
            // Only the elements that are not zero by construction
            for j in k.max(l + 1) - 1..n {
                let share = (0..size).fold(F::zero(), |s, i| s + v[i] * t[[k + i, j]]) * two;
                (0..size).for_each(|i| t[[k + i, j]] -= share * v[i]);
            }
            for i in 0..p.min(k + 4) {
                let share = (0..size).fold(F::zero(), |s, j| s + v[j] * t[[i, k + j]]) * two;
                (0..size).for_each(|j| t[[i, k + j]] -= share * v[j]);
            }
            for i in 0..n {
                let share = (0..size).fold(F::zero(), |s, j| s + v[j] * z[[i, k + j]]) * two;
                (0..size).for_each(|j| z[[i, k + j]] -= share * v[j]);
            }
        }
        if k > l {
            (1..size).for_each(|i| t[[k + i, k - 1]] = F::zero());
        }
        let at = |i: usize| if i < p { t[[i, k]] } else { F::zero() };
        column = [at(k + 1), at(k + 2), at(k + 3)];
    }
}
