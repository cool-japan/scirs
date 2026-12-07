//! Dense singular value decomposition: Householder bidiagonalisation
//! followed by the implicit-shift Golub-Kahan bidiagonal QR iteration
//! (Golub & Van Loan, *Matrix Computations*, 4th ed., §8.6).
//!
//! The algorithm is backward stable: every singular value is computed to an
//! absolute accuracy of about `eps * sigma_max`, without forming `AᵀA` (which
//! would square the condition number and lose every singular value below
//! about `sqrt(eps) * sigma_max`).
//!
//! # Range
//!
//! The input is first multiplied by an exact power of two so that
//! `max |a_ij|` lies in `[0.5, 1)` (and the singular values are scaled back
//! at the end), so entries anywhere from subnormal to near overflow are
//! handled. Inside, no quantity that can under- or overflow is squared: the
//! Householder norms are computed from entries divided by their largest
//! magnitude, and the Wilkinson shift of each QR step from the trailing
//! entries divided by their largest magnitude. NaN or infinite input is an
//! error, and a result is only returned if every entry of `U`, `S` and `Vᵀ`
//! is finite.
//!
//! # Parallelism and reproducibility
//!
//! The scalar recurrences (reflector construction, the bidiagonal QR sweeps
//! on `(d, e)`) are sequential. The O(n^3) work, applying reflectors to the
//! matrix and accumulating `U` and `V`, is split over independent rows or
//! columns, each of which receives exactly the operations of the sequential
//! loop in the same order. The Givens rotations of a sweep are recorded and
//! applied afterwards to every row of `U` and `V` in order. The result is
//! therefore bit-identical for every `workers` setting.

use crate::error::{LinalgError, LinalgResult};
use crate::lapack::apply_householder;
use crate::parallel::worker_pool::{for_each_row, for_each_row_block};
use crate::pow2_scale::{finite_max_abs, mul_pow2, scaled, unit_exponent};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign};

/// Result of [`svd_kernel`]: `a = u * diag(s) * vt`.
pub(crate) struct SvdParts<F> {
    pub(crate) u: Array2<F>,
    pub(crate) s: Array1<F>,
    pub(crate) vt: Array2<F>,
}

/// One recorded plane rotation acting on the columns `p` and `q` of `U` or
/// `V`: `(x_p, x_q) <- (c x_p + s x_q, c x_q - s x_p)`.
type Rotation<F> = (usize, usize, F, F);

fn layout_error() -> LinalgError {
    LinalgError::ComputationError("internal: non-contiguous SVD workspace".to_string())
}

/// SVD of `a` (`m x n`). With `full`, `u` is `m x m` and `vt` is `n x n`;
/// otherwise `u` is `m x k` and `vt` is `k x n` with `k = min(m, n)`.
/// Singular values are non-negative and sorted in descending order.
pub(crate) fn svd_kernel<F>(
    a: &ArrayView2<F>,
    full: bool,
    parallel: bool,
) -> LinalgResult<SvdParts<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    let (m, n) = a.dim();
    if m == 0 || n == 0 {
        return Err(LinalgError::ComputationError(
            "Empty matrix provided".to_string(),
        ));
    }
    let amax = finite_max_abs(a).ok_or_else(|| {
        LinalgError::InvalidInputError("SVD: matrix contains NaN or infinite values".to_string())
    })?;
    let Some(k) = unit_exponent(amax) else {
        // All-zero matrix: S = 0, U and V identities.
        return Ok(zero_svd(m, n, full));
    };
    // Exact power-of-two scaling into [0.5, 1); undone on S below.
    let a_scaled = scaled(a, k);
    let a_scaled = a_scaled.view();
    let mut parts = if m >= n {
        tall_svd(&a_scaled, full, parallel)?
    } else {
        // A = (Aᵀ)ᵀ = (U' S V'ᵀ)ᵀ = V' S U'ᵀ.
        let at = a_scaled.t();
        let parts = tall_svd(&at, full, parallel)?;
        // Row-major copies: callers reshape the factors.
        SvdParts {
            u: parts.vt.t().as_standard_layout().into_owned(),
            s: parts.s,
            vt: parts.u.t().as_standard_layout().into_owned(),
        }
    };
    parts.s.mapv_inplace(|x| mul_pow2(x, -k));
    let finite = parts.s.iter().all(|x| x.is_finite())
        && parts.u.iter().all(|x| x.is_finite())
        && parts.vt.iter().all(|x| x.is_finite());
    if !finite {
        return Err(LinalgError::ComputationError(
            "SVD: a singular value or singular vector is not representable (non-finite)"
                .to_string(),
        ));
    }
    Ok(parts)
}

/// SVD of the `m x n` zero matrix.
fn zero_svd<F: Float>(m: usize, n: usize, full: bool) -> SvdParts<F> {
    let k = m.min(n);
    let (u_cols, vt_rows) = if full { (m, n) } else { (k, k) };
    let mut u = Array2::<F>::zeros((m, u_cols));
    for i in 0..m.min(u_cols) {
        u[[i, i]] = F::one();
    }
    let mut vt = Array2::<F>::zeros((vt_rows, n));
    for i in 0..vt_rows.min(n) {
        vt[[i, i]] = F::one();
    }
    SvdParts {
        u,
        s: Array1::zeros(k),
        vt,
    }
}

/// `(max |x_i|, sqrt(sum (x_i / max)^2))`, so that `‖x‖ = max * root` with
/// no under- or overflow in the squares (`root` is in `[1, sqrt(len)]`).
fn scaled_norm<F: Float + NumAssign>(x: &[F]) -> (F, F) {
    let xmax = x.iter().fold(F::zero(), |acc, &xi| acc.max(xi.abs()));
    if xmax == F::zero() {
        return (xmax, F::zero());
    }
    let mut sq = F::zero();
    for &xi in x {
        let t = xi / xmax;
        sq += t * t;
    }
    (xmax, sq.sqrt())
}

/// Householder vector `v` (unit norm) with `(I - 2 v vᵀ) x = beta e_1`, or
/// `None` when `x` is zero.
///
/// Norms are formed from the entries divided by their largest magnitude, so
/// a column of tiny (even subnormal) or huge entries gets a reflector that
/// is accurate to full relative precision.
fn householder<F: Float + NumAssign>(x: &[F]) -> Option<Vec<F>> {
    let (xmax, root) = scaled_norm(x);
    if xmax == F::zero() {
        return None;
    }
    let x_norm = xmax * root;
    let alpha = if x[0] >= F::zero() { -x_norm } else { x_norm };
    let mut v = x.to_vec();
    v[0] -= alpha;
    let (vmax, v_root) = scaled_norm(&v);
    if vmax == F::zero() {
        return None;
    }
    for vi in v.iter_mut() {
        *vi = (*vi / vmax) / v_root;
    }
    Some(v)
}

/// Apply `I - two v vᵀ` from the right to the columns `col0..col0 + v.len()`
/// of the rows `row0..` of the row-major `data` (rows are independent).
fn reflect_rows_right<F>(
    data: &mut [F],
    ncols: usize,
    row0: usize,
    col0: usize,
    v: &[F],
    two: F,
    parallel: bool,
) where
    F: Float + NumAssign + Send + Sync,
{
    let rows = &mut data[row0 * ncols..];
    for_each_row(rows, ncols, row0, parallel, 4 * v.len(), |_, row| {
        let block = &mut row[col0..col0 + v.len()];
        let mut dot = F::zero();
        for (&x, &vi) in block.iter().zip(v) {
            dot += vi * x;
        }
        let scaled = two * dot;
        for (x, &vi) in block.iter_mut().zip(v) {
            *x -= scaled * vi;
        }
    });
}

/// `X = H_0 H_1 ... H_last [I; 0]` (`rows x cols`) for reflectors `(k, v)`
/// acting on the rows `k..k + v.len()`, accumulated backwards so that each
/// reflector only touches the columns it can reach.
fn accumulate_reflectors<F>(
    reflectors: &[(usize, Vec<F>)],
    rows: usize,
    cols: usize,
    two: F,
    parallel: bool,
) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    let mut x = Array2::<F>::zeros((rows, cols));
    for i in 0..rows.min(cols) {
        x[[i, i]] = F::one();
    }
    let data = x.as_slice_mut().ok_or_else(layout_error)?;
    let mut work = vec![F::zero(); cols];
    for (k, v) in reflectors.iter().rev() {
        // Columns j < k are e_j, which H_k (rows >= k) leaves unchanged.
        if *k < cols {
            apply_householder(data, cols, *k, *k, v, two, &mut work, parallel);
        }
    }
    Ok(x)
}

/// Rows per block when a sweep's rotations are applied to `U` / `V`.
const ROTATION_BLOCK_ROWS: usize = 16;

/// Apply the recorded rotations, in order, to every row of the row-major
/// `data` (`ncols` wide).
///
/// Rows are taken in blocks of [`ROTATION_BLOCK_ROWS`] with the rotation loop
/// outside the row loop: the rows of a block are independent, so the CPU
/// overlaps them instead of waiting on one row's chain of dependent
/// rotations. Every row still receives the rotations in sweep order, so the
/// result is bit-identical to applying them row by row, for every `workers`.
fn apply_rotations<F>(data: &mut [F], ncols: usize, rotations: &[Rotation<F>], parallel: bool)
where
    F: Float + Send + Sync,
{
    if rotations.is_empty() {
        return;
    }
    for_each_row_block(
        data,
        ncols,
        ROTATION_BLOCK_ROWS,
        parallel,
        6 * rotations.len(),
        |_, block| {
            for &(p, q, c, s) in rotations {
                for row in block.chunks_exact_mut(ncols) {
                    let x = row[p];
                    let y = row[q];
                    row[p] = c * x + s * y;
                    row[q] = c * y - s * x;
                }
            }
        },
    );
}

/// `(c, s, r)` with `c a + s b = r = hypot(a, b)` and `c b - s a = 0`.
fn givens<F: Float>(a: F, b: F) -> (F, F, F) {
    if b == F::zero() {
        (F::one(), F::zero(), a)
    } else {
        let r = a.hypot(b);
        (a / r, b / r, r)
    }
}

/// SVD of a matrix with at least as many rows as columns.
fn tall_svd<F>(a: &ArrayView2<F>, full: bool, parallel: bool) -> LinalgResult<SvdParts<F>>
where
    F: Float + NumAssign + Send + Sync,
{
    let (m, n) = a.dim();
    let two = F::one() + F::one();

    // ---- 1. Bidiagonalisation: A = Ub B Vbᵀ, B upper bidiagonal. ----
    let mut b = a.as_standard_layout().into_owned();
    let mut left: Vec<(usize, Vec<F>)> = Vec::with_capacity(n);
    let mut right: Vec<(usize, Vec<F>)> = Vec::with_capacity(n.saturating_sub(1));
    {
        let data = b.as_slice_mut().ok_or_else(layout_error)?;
        let mut work = vec![F::zero(); n];
        for k in 0..n {
            let column: Vec<F> = (k..m).map(|i| data[i * n + k]).collect();
            if let Some(v) = householder(&column) {
                apply_householder(data, n, k, k, &v, two, &mut work, parallel);
                left.push((k, v));
            }
            if k + 1 < n {
                let row = data[k * n + k + 1..(k + 1) * n].to_vec();
                if let Some(v) = householder(&row) {
                    reflect_rows_right(data, n, k, k + 1, &v, two, parallel);
                    right.push((k + 1, v));
                }
            }
        }
    }
    let mut d: Vec<F> = (0..n).map(|i| b[[i, i]]).collect();
    let mut e: Vec<F> = (0..n.saturating_sub(1)).map(|i| b[[i, i + 1]]).collect();
    drop(b);

    let u_cols = if full { m } else { n };
    let mut u = accumulate_reflectors(&left, m, u_cols, two, parallel)?;
    let mut v = accumulate_reflectors(&right, n, n, two, parallel)?;

    // ---- 2. Implicit-shift QR on the bidiagonal (d, e). ----
    {
        let u_data = u.as_slice_mut().ok_or_else(layout_error)?;
        let v_data = v.as_slice_mut().ok_or_else(layout_error)?;
        bidiagonal_qr(&mut d, &mut e, u_data, u_cols, v_data, n, parallel)?;
    }

    // ---- 3. Signs and ordering. ----
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        d[j].abs()
            .partial_cmp(&d[i].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    let s = Array1::from_iter(order.iter().map(|&i| d[i].abs()));

    // Vᵀ rows: column order[r] of V, negated where d < 0.
    let mut vt = Array2::<F>::zeros((n, n));
    for (r, &i) in order.iter().enumerate() {
        let negate = d[i] < F::zero();
        for c in 0..n {
            let x = v[[c, i]];
            vt[[r, c]] = if negate { -x } else { x };
        }
    }
    // U columns: the first n are permuted; any further columns (full) stay.
    let mut u_sorted = u.clone();
    for (r, &i) in order.iter().enumerate() {
        if r != i {
            u_sorted.column_mut(r).assign(&u.column(i));
        }
    }

    Ok(SvdParts { u: u_sorted, s, vt })
}

/// Diagonalise the upper bidiagonal matrix `(d, e)` by Golub-Kahan SVD
/// steps, applying the left rotations to the columns of `u` (row-major,
/// `u_cols` wide) and the right rotations to the columns of `v` (`v_cols`
/// wide). On return `d` holds the (signed) singular values.
fn bidiagonal_qr<F>(
    d: &mut [F],
    e: &mut [F],
    u: &mut [F],
    u_cols: usize,
    v: &mut [F],
    v_cols: usize,
    parallel: bool,
) -> LinalgResult<()>
where
    F: Float + NumAssign + Send + Sync,
{
    let n = d.len();
    if n < 2 {
        return Ok(());
    }
    let eps = F::epsilon();
    let mut anorm = F::zero();
    for i in 0..n {
        let off = if i + 1 < n { e[i].abs() } else { F::zero() };
        anorm = anorm.max(d[i].abs() + off);
    }
    if anorm == F::zero() {
        return Ok(());
    }
    let tiny = eps * anorm;
    let max_sweeps = 75 * n;
    let mut left_rot: Vec<Rotation<F>> = Vec::new();
    let mut right_rot: Vec<Rotation<F>> = Vec::new();

    let mut hi = n - 1;
    let mut sweeps = 0usize;
    while hi > 0 {
        // Deflate negligible super-diagonal entries.
        for i in 0..hi {
            if e[i].abs() <= eps * (d[i].abs() + d[i + 1].abs())
                || e[i].abs() <= F::min_positive_value()
            {
                e[i] = F::zero();
            }
        }
        if e[hi - 1] == F::zero() {
            hi -= 1;
            continue;
        }
        // Unreduced block lo..=hi.
        let mut lo = hi - 1;
        while lo > 0 && e[lo - 1] != F::zero() {
            lo -= 1;
        }

        sweeps += 1;
        if sweeps > max_sweeps {
            return Err(LinalgError::ConvergenceError(format!(
                "SVD: bidiagonal QR did not converge in {max_sweeps} sweeps"
            )));
        }
        left_rot.clear();
        right_rot.clear();

        if let Some(z) = (lo..hi).find(|&i| d[i].abs() <= tiny) {
            // Zero diagonal inside the block: chase e[z] along row z to the
            // right with left rotations, splitting the block.
            d[z] = F::zero();
            let mut f = e[z];
            e[z] = F::zero();
            for j in z + 1..=hi {
                let (c, s, r) = givens(d[j], f);
                d[j] = r;
                left_rot.push((j, z, c, s));
                if j < hi {
                    f = -s * e[j];
                    e[j] = c * e[j];
                }
            }
        } else if d[hi].abs() <= tiny {
            // Zero last diagonal: chase e[hi - 1] up column hi with right
            // rotations.
            d[hi] = F::zero();
            let mut f = e[hi - 1];
            e[hi - 1] = F::zero();
            for j in (lo..hi).rev() {
                let (c, s, r) = givens(d[j], f);
                d[j] = r;
                right_rot.push((j, hi, c, s));
                if j > lo {
                    f = -s * e[j - 1];
                    e[j - 1] = c * e[j - 1];
                }
            }
        } else {
            golub_kahan_step(d, e, lo, hi, &mut left_rot, &mut right_rot);
        }

        apply_rotations(u, u_cols, &left_rot, parallel);
        apply_rotations(v, v_cols, &right_rot, parallel);
    }
    Ok(())
}

/// One implicit-shift Golub-Kahan SVD step on the unreduced block `lo..=hi`
/// (Golub & Van Loan, Algorithm 8.6.1), with the Wilkinson shift `mu` from
/// the trailing 2x2 block of `BᵀB`.
///
/// No square of a matrix entry is formed: the four entries that define the
/// trailing block are divided by their largest magnitude `c` first (so the
/// scaled block, and `mu / c^2`, are of order one), and the first rotation
/// is taken from `((d_lo^2 - mu) / d_lo, e_lo)`, the usual
/// `(d_lo^2 - mu, d_lo e_lo)` divided by `d_lo`, evaluated as
/// `d_lo - c (c (mu / c^2) / d_lo)`. `d[lo]` is non-zero (the caller deflates
/// negligible diagonals first) and `c > 0` (`e[hi - 1] != 0` in an unreduced
/// block), and after the power-of-two scaling of the input `c <= 1`, so
/// nothing here can overflow.
fn golub_kahan_step<F: Float + NumAssign>(
    d: &mut [F],
    e: &mut [F],
    lo: usize,
    hi: usize,
    left_rot: &mut Vec<Rotation<F>>,
    right_rot: &mut Vec<Rotation<F>>,
) {
    let two = F::one() + F::one();
    let em2 = if hi >= lo + 2 { e[hi - 2] } else { F::zero() };
    let c = d[hi - 1]
        .abs()
        .max(em2.abs())
        .max(e[hi - 1].abs())
        .max(d[hi].abs());
    let (dm1, em2, em1, dm) = (d[hi - 1] / c, em2 / c, e[hi - 1] / c, d[hi] / c);
    // Trailing 2x2 of BᵀB / c^2 and its eigenvalue closer to t22.
    let t11 = dm1 * dm1 + em2 * em2;
    let t12 = dm1 * em1;
    let t22 = dm * dm + em1 * em1;
    let delta = (t11 - t22) / two;
    let root = delta.hypot(t12);
    let denom = if delta >= F::zero() {
        delta + root
    } else {
        delta - root
    };
    let mu_scaled = if denom == F::zero() {
        t22
    } else {
        t22 - t12 * t12 / denom
    };

    let mut y = d[lo] - c * (c * mu_scaled / d[lo]);
    let mut z = e[lo];
    for k in lo..hi {
        // Right rotation on columns k, k+1: zero z against y.
        let (c, s, r) = givens(y, z);
        if k > lo {
            e[k - 1] = r;
        }
        let dk = d[k];
        let ek = e[k];
        d[k] = c * dk + s * ek;
        e[k] = c * ek - s * dk;
        let bulge = s * d[k + 1];
        d[k + 1] = c * d[k + 1];
        right_rot.push((k, k + 1, c, s));

        // Left rotation on rows k, k+1: zero the bulge below the diagonal.
        let (c, s, r) = givens(d[k], bulge);
        d[k] = r;
        let ek = e[k];
        let dk1 = d[k + 1];
        e[k] = c * ek + s * dk1;
        d[k + 1] = c * dk1 - s * ek;
        left_rot.push((k, k + 1, c, s));
        if k + 1 < hi {
            y = e[k];
            z = s * e[k + 1];
            e[k + 1] = c * e[k + 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::worker_pool::run_with_workers;

    fn seeded(m: usize, n: usize, seed: u64) -> Array2<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        Array2::from_shape_fn((m, n), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
    }

    fn check(a: &Array2<f64>, full: bool) {
        let p = svd_kernel(&a.view(), full, false).expect("svd");
        let (m, n) = a.dim();
        let k = m.min(n);
        assert_eq!(p.s.len(), k);
        assert_eq!(p.u.dim(), (m, if full { m } else { k }));
        assert_eq!(p.vt.dim(), (if full { n } else { k }, n));
        for w in p.s.windows(2) {
            assert!(w[0] >= w[1] && w[1] >= 0.0);
        }
        let scale = p.s[0].max(1.0);
        let mut us = p.u.slice(scirs2_core::ndarray::s![.., ..k]).to_owned();
        for j in 0..k {
            us.column_mut(j).mapv_inplace(|x| x * p.s[j]);
        }
        let rec = us.dot(&p.vt.slice(scirs2_core::ndarray::s![..k, ..]));
        for (x, y) in rec.iter().zip(a.iter()) {
            assert!(
                (x - y).abs() < 1e-12 * scale * (m.max(n) as f64),
                "{m}x{n} reconstruction"
            );
        }
        let utu = p.u.t().dot(&p.u);
        let vvt = p.vt.dot(&p.vt.t());
        for (g, dim) in [(utu, p.u.ncols()), (vvt, p.vt.nrows())] {
            for i in 0..dim {
                for j in 0..dim {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((g[[i, j]] - target).abs() < 1e-12 * (m.max(n) as f64));
                }
            }
        }
        assert!(p.u.is_standard_layout() && p.vt.is_standard_layout());
        let q = run_with_workers(Some(4), |par| svd_kernel(&a.view(), full, par)).expect("svd");
        assert_eq!(p.u, q.u);
        assert_eq!(p.s, q.s);
        assert_eq!(p.vt, q.vt);
    }

    #[test]
    fn shapes_and_identities() {
        for &(m, n) in &[
            (1, 1),
            (1, 5),
            (5, 1),
            (2, 2),
            (7, 3),
            (3, 7),
            (40, 40),
            (90, 35),
            (35, 90),
        ] {
            let a = seeded(m, n, (m * 31 + n) as u64);
            check(&a, false);
            check(&a, true);
        }
    }

    #[test]
    fn rank_deficient_and_zero() {
        let left = seeded(30, 4, 1);
        let right = seeded(4, 20, 2);
        let a = left.dot(&right);
        check(&a, false);
        check(&a, true);
        let p = svd_kernel(&a.view(), false, false).expect("svd");
        assert!(p.s[4] < 1e-13 * p.s[0]);
        check(&Array2::<f64>::zeros((6, 4)), true);
        let mut diag = Array2::<f64>::zeros((5, 5));
        diag[[1, 1]] = -3.0;
        diag[[3, 3]] = 2.0;
        check(&diag, false);
    }

    #[test]
    fn graded_singular_values_are_accurate() {
        // Q1 diag(sigma) Q2ᵀ with sigma from 1 down to 1e-12.
        let n = 60;
        let q1 = svd_kernel(&seeded(n, n, 5).view(), false, false)
            .expect("svd")
            .u;
        let q2 = svd_kernel(&seeded(n, n, 6).view(), false, false)
            .expect("svd")
            .u;
        let sigma: Vec<f64> = (0..n)
            .map(|j| 10f64.powf(-12.0 * j as f64 / (n - 1) as f64))
            .collect();
        let mut q1s = q1.clone();
        for j in 0..n {
            q1s.column_mut(j).mapv_inplace(|x| x * sigma[j]);
        }
        let a = q1s.dot(&q2.t());
        let p = svd_kernel(&a.view(), false, false).expect("svd");
        for (j, (&got, &want)) in p.s.iter().zip(&sigma).enumerate() {
            assert!(
                (got - want).abs() < 1e-13,
                "sigma[{j}] = {got:e}, expected {want:e}"
            );
        }
    }
}
