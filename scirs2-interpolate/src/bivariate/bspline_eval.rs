// THIRD-PARTY NOTICE
//
// Parts of this file are translations into Rust of the FITPACK routines
// `bispev` / `fpbisp`, `parder` / `pardtc`, `dblint` and `fpintb`.
// FITPACK was written by P. Dierckx and is available from netlib (`dierckx`);
// the version translated here is the one distributed in the SciPy 1.17.0
// source tree (`scipy/interpolate/fitpack/`), which includes changes made by
// the SciPy developers.  That tree carries no separate terms for FITPACK (its
// README credits P. Dierckx and netlib), so the translated material is used
// under the licence of the distribution it was taken from, reproduced here as
// its conditions require:
//
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Evaluation, differentiation and integration of tensor-product B-splines
//! `s(x, y) = sum_ij c[i * ny1 + j] B_i(x; tx, kx) B_j(y; ty, ky)` (`ny1 = ty.len() - ky - 1`).
//!
//! The kernels follow FITPACK as SciPy 1.17.0 calls it:
//!
//! * [`evaluate_bispline`] / [`bispev_grid`]: `bispev` / `fpbisp` — the arguments are
//!   **clamped** to the base rectangle `[tx[kx], tx[nx-kx-1]] x [ty[ky], ty[ny-ky-1]]` (a point
//!   outside is evaluated at the nearest boundary point), a point on a knot uses the piece to
//!   the right of it and the right / top end uses the last piece; NaN stays NaN.
//! * [`derivative_tck`]: `parder` / `pardtc` — the knots, degrees and coefficients of
//!   `d^(nux+nuy) s / dx^nux dy^nuy`, a tensor-product spline of degrees `(kx-nux, ky-nuy)`
//!   on the knots `tx[nux..nx-nux]`, `ty[nuy..ny-nuy]`.  Orders up to the degree are allowed
//!   (SciPy stops at `nux < kx`); order `nux = kx` gives the piecewise-constant derivative.
//! * [`integrate_bispline`] / [`dblint`]: `dblint` / `fpintb` — the integral over
//!   `[xa, xb] x [ya, yb]` intersected with the base rectangle (outside it the spline counts as
//!   zero); reversed bounds change the sign.
//!
//! The one-dimensional helpers [`find_span`] and [`basis_funs`] are the crate's verified
//! B-spline routines (`bspline_modules::core::find_interval` / `basis_values`).

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::Float;

use super::fitpack::{fpbspl, v1};
use crate::bspline_modules::core::{basis_values, find_interval};

/// The knot interval used to evaluate a degree-`k` spline with knots `knots` at `x`: the
/// index `i` with `knots[i] <= x < knots[i+1]`, `n - 1` at and beyond the right end
/// `x >= knots[n]` (`n = knots.len() - k - 1`), `k` at and before the left end.
///
/// This is the crate's single interval search (`bspline_modules::core::find_interval`, the
/// equivalent of `scipy.interpolate._bspl.find_interval`).
pub fn find_span<F: crate::traits::InterpolationFloat>(
    x: F,
    knots: &ArrayView1<F>,
    k: usize,
) -> usize {
    find_interval(knots, k, x)
}

/// The `k + 1` B-spline basis functions of degree `k` that are non-zero on the knot interval
/// `span` (from [`find_span`]), evaluated at `x`: entry `j` is `B_{span-k+j,k}(x)`.
pub fn basis_funs<F: crate::traits::InterpolationFloat>(
    x: F,
    span: usize,
    knots: &ArrayView1<F>,
    k: usize,
) -> Array1<F> {
    Array1::from_vec(basis_values(knots, k, span, x))
}

/// Derivatives of orders `0..=min(n, k)` of the `k + 1` basis functions that are non-zero on
/// the interval `span`: row `m`, column `j` is `d^m/dx^m B_{span-k+j,k}(x)`.
///
/// Computed by raising the degree from `k - m` with the derivative recursion
/// `B'_{i,q} = q (B_{i,q-1} / (t_{i+q} - t_i) - B_{i+1,q-1} / (t_{i+q+1} - t_{i+1}))`
/// (terms with a zero denominator vanish).
pub fn basis_funs_derivatives<F: crate::traits::InterpolationFloat>(
    x: F,
    span: usize,
    knots: &ArrayView1<F>,
    k: usize,
    n: usize,
) -> Array2<F> {
    let n = n.min(k);
    let mut derivs = Array2::zeros((n + 1, k + 1));
    for m in 0..=n {
        // values of the degree p = k - m basis functions B_{span-p..=span, p}
        let p = k - m;
        let mut vals = basis_values(knots, p, span, x);
        // raise the degree m times, differentiating each time
        for q in (p + 1)..=k {
            // vals holds D^(q-1-p) B_{span-(q-1)..=span, q-1}; build D^(q-p) B_{span-q..=span, q}
            let mut next = vec![F::zero(); q + 1];
            let qf = F::from(q).unwrap_or_else(F::zero);
            for (jj, slot) in next.iter_mut().enumerate() {
                // global index i = span - q + jj
                let i = span + jj - q;
                let left = if jj >= 1 { vals[jj - 1] } else { F::zero() };
                let right = if jj < q { vals[jj] } else { F::zero() };
                let d1 = knots[i + q] - knots[i];
                let d2 = knots[i + q + 1] - knots[i + 1];
                let a = if d1 == F::zero() {
                    F::zero()
                } else {
                    left / d1
                };
                let b = if d2 == F::zero() {
                    F::zero()
                } else {
                    right / d2
                };
                *slot = qf * (a - b);
            }
            vals = next;
        }
        for (j, v) in vals.into_iter().enumerate() {
            derivs[[m, j]] = v;
        }
    }
    derivs
}

/// Value of the tensor-product spline at `(x, y)` (FITPACK `bispev` semantics: the point is
/// clamped to the base rectangle).  `coeffs` has `(nx - kx - 1) * (ny - ky - 1)` entries, y
/// index fastest.  Returns NaN when the arrays are inconsistent.
pub fn evaluate_bispline<F: crate::traits::InterpolationFloat>(
    x: F,
    y: F,
    knots_x: &ArrayView1<F>,
    knots_y: &ArrayView1<F>,
    coeffs: &ArrayView1<F>,
    kx: usize,
    ky: usize,
) -> F {
    evaluate_bispline_derivative(x, y, knots_x, knots_y, coeffs, kx, ky, 0, 0)
}

/// Value of `d^(dx+dy) s / dx^dx dy^dy` at `(x, y)` (clamped to the base rectangle; zero for
/// `dx > kx` or `dy > ky`).  Returns NaN when the arrays are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_bispline_derivative<F: crate::traits::InterpolationFloat>(
    x: F,
    y: F,
    knots_x: &ArrayView1<F>,
    knots_y: &ArrayView1<F>,
    coeffs: &ArrayView1<F>,
    kx: usize,
    ky: usize,
    dx: usize,
    dy: usize,
) -> F {
    let tx = to_f64_vec(knots_x.iter().copied());
    let ty = to_f64_vec(knots_y.iter().copied());
    let c = to_f64_vec(coeffs.iter().copied());
    if check_tck(&tx, &ty, &c, kx, ky).is_err() {
        return F::nan();
    }
    if dx > kx || dy > ky {
        return F::zero();
    }
    let (dtx, dty, dc) = derivative_tck(&tx, &ty, &c, kx, ky, dx, dy);
    let v = bispev_grid(
        &dtx,
        &dty,
        &dc,
        kx - dx,
        ky - dy,
        &[f64_of(x)],
        &[f64_of(y)],
    );
    F::from(v[0]).unwrap_or_else(F::nan)
}

/// Integral of the tensor-product spline over `[xa, xb] x [ya, yb]` (FITPACK `dblint`: the
/// rectangle is intersected with the base rectangle, reversed bounds change the sign).
///
/// The integral is exact (B-spline antiderivatives); `n_quad` is ignored and kept only for
/// compatibility with earlier versions, which used a quadrature rule.  Returns NaN when the
/// arrays are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn integrate_bispline<F: crate::traits::InterpolationFloat>(
    xa: F,
    xb: F,
    ya: F,
    yb: F,
    knots_x: &ArrayView1<F>,
    knots_y: &ArrayView1<F>,
    coeffs: &ArrayView1<F>,
    kx: usize,
    ky: usize,
    n_quad: Option<usize>,
) -> F {
    let _ = n_quad;
    let tx = to_f64_vec(knots_x.iter().copied());
    let ty = to_f64_vec(knots_y.iter().copied());
    let c = to_f64_vec(coeffs.iter().copied());
    if check_tck(&tx, &ty, &c, kx, ky).is_err() {
        return F::nan();
    }
    let v = dblint(
        &tx,
        &ty,
        &c,
        kx,
        ky,
        [f64_of(xa), f64_of(xb), f64_of(ya), f64_of(yb)],
    );
    F::from(v).unwrap_or_else(F::nan)
}

// ---------------------------------------------------------------------------
// f64 kernels (0-based slices in, 0-based results out)
// ---------------------------------------------------------------------------

/// `F -> f64` (NaN if the value is not representable).
pub(crate) fn f64_of<F: Float>(v: F) -> f64 {
    v.to_f64().unwrap_or(f64::NAN)
}

pub(crate) fn to_f64_vec<F: Float>(it: impl Iterator<Item = F>) -> Vec<f64> {
    it.map(f64_of).collect()
}

/// Consistency of a `(tx, ty, c, kx, ky)` representation: degrees at most 5, at least
/// `2 (k + 1)` non-decreasing finite knots per direction, a non-degenerate base rectangle and
/// `(nx - kx - 1) (ny - ky - 1)` finite coefficients.
pub(crate) fn check_tck(
    tx: &[f64],
    ty: &[f64],
    c: &[f64],
    kx: usize,
    ky: usize,
) -> Result<(), String> {
    for (name, t, k) in [("x", tx, kx), ("y", ty, ky)] {
        if k > 5 {
            return Err(format!("degree in {name} must be at most 5, got {k}"));
        }
        if t.len() < 2 * (k + 1) {
            return Err(format!(
                "{} knots in {name} are too few for degree {k} (at least {})",
                t.len(),
                2 * (k + 1)
            ));
        }
        if t.iter().any(|v| !v.is_finite()) {
            return Err(format!("the knots in {name} must be finite"));
        }
        if t.windows(2).any(|w| w[1] < w[0]) {
            return Err(format!("the knots in {name} must be non-decreasing"));
        }
        let n = t.len() - k - 1;
        if t[k] >= t[n] {
            return Err(format!(
                "the base interval [t[k], t[n]] in {name} is empty ({} >= {})",
                t[k], t[n]
            ));
        }
    }
    let need = (tx.len() - kx - 1) * (ty.len() - ky - 1);
    if c.len() != need {
        return Err(format!(
            "{} coefficients, the knots and degrees require (nx-kx-1)*(ny-ky-1) = {need}",
            c.len()
        ));
    }
    Ok(())
}

/// The B-spline values `wx[i][0..=k]` and the interval offsets `lx[i]` (FITPACK `fpbisp`'s
/// first part) for the abscissae `xs`, clamped to `[t[k], t[n]]`.
fn basis_rows(t1: &[f64], n: usize, k: usize, xs: &[f64]) -> (Vec<[f64; 8]>, Vec<usize>) {
    let k1 = k + 1;
    let nk1 = n - k1;
    let tb = t1[k1];
    let te = t1[nk1 + 1];
    let mut rows = Vec::with_capacity(xs.len());
    let mut offs = Vec::with_capacity(xs.len());
    for &x in xs {
        // clamp (NaN stays NaN: both comparisons are false)
        let arg = if x < tb {
            tb
        } else if x > te {
            te
        } else {
            x
        };
        // independent search for every point (FITPACK continues from the previous point,
        // which gives the same interval for sorted input)
        let mut l = k1;
        let mut l1 = l + 1;
        while !(arg < t1[l1] || l == nk1) {
            l = l1;
            l1 = l + 1;
        }
        rows.push(fpbspl(t1, k, arg, l));
        offs.push(l - k1);
    }
    (rows, offs)
}

/// FITPACK `fpbisp`: values on the grid `xs x ys` (row-major, `ys` fastest).  The input need
/// not be sorted.
pub(crate) fn bispev_grid(
    tx: &[f64],
    ty: &[f64],
    c: &[f64],
    kx: usize,
    ky: usize,
    xs: &[f64],
    ys: &[f64],
) -> Vec<f64> {
    let (tx1, ty1) = (one_based(tx), one_based(ty));
    let (wx, lx) = basis_rows(&tx1, tx.len(), kx, xs);
    let (wy, ly) = basis_rows(&ty1, ty.len(), ky, ys);
    let nky1 = ty.len() - ky - 1;
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for i in 0..xs.len() {
        let l = lx[i] * nky1;
        for j in 0..ys.len() {
            out.push(tensor_sum(c, &wx[i], &wy[j], l + ly[j], kx, ky, nky1));
        }
    }
    out
}

/// FITPACK `bispeu` / `fpbisp` per point: values at the points `(xs[i], ys[i])`.
pub(crate) fn bispev_points(
    tx: &[f64],
    ty: &[f64],
    c: &[f64],
    kx: usize,
    ky: usize,
    xs: &[f64],
    ys: &[f64],
) -> Vec<f64> {
    let (tx1, ty1) = (one_based(tx), one_based(ty));
    let (wx, lx) = basis_rows(&tx1, tx.len(), kx, xs);
    let (wy, ly) = basis_rows(&ty1, ty.len(), ky, ys);
    let nky1 = ty.len() - ky - 1;
    (0..xs.len())
        .map(|i| tensor_sum(c, &wx[i], &wy[i], lx[i] * nky1 + ly[i], kx, ky, nky1))
        .collect()
}

/// `sum_{i1, j1} c(l1 + ...) wx(i1) wy(j1)` in FITPACK's order (`c` 0-based here).
#[allow(clippy::explicit_counter_loop)]
fn tensor_sum(
    c: &[f64],
    wx: &[f64; 8],
    wy: &[f64; 8],
    l: usize,
    kx: usize,
    ky: usize,
    nky1: usize,
) -> f64 {
    let mut sp = 0.0;
    let mut l1 = l;
    for &hx in wx.iter().skip(1).take(kx + 1) {
        let mut l2 = l1;
        for &hy in wy.iter().skip(1).take(ky + 1) {
            sp += c[l2] * hx * hy;
            l2 += 1;
        }
        l1 += nky1;
    }
    sp
}

fn one_based(t: &[f64]) -> Vec<f64> {
    let mut v = v1(t.len());
    v[1..].copy_from_slice(t);
    v
}

/// FITPACK `parder` / `pardtc` (coefficient part): knots `tx[nux..nx-nux]`,
/// `ty[nuy..ny-nuy]` and the coefficients of `d^(nux+nuy) s / dx^nux dy^nuy`, a spline of
/// degrees `(kx - nux, ky - nuy)`.  Requires `nux <= kx`, `nuy <= ky`.  A B-spline with an
/// empty support (`t[i+q] == t[i]`, only possible for repeated knots) contributes zero.
pub(crate) fn derivative_tck(
    tx: &[f64],
    ty: &[f64],
    c: &[f64],
    kx: usize,
    ky: usize,
    nux: usize,
    nuy: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nkx1 = tx.len() - kx - 1;
    let nky1 = ty.len() - ky - 1;
    // working copy as a (nkx1 x nky1) row-major matrix; the live block shrinks
    let mut w = c.to_vec();
    let mut nxx = nkx1;
    let mut nyy = nky1;
    let mut kkx = kx;
    for j in 1..=nux {
        let ak = kkx as f64;
        nxx -= 1;
        for i in 0..nxx {
            // FITPACK: l1 = lx + i (1-based, lx = j), l2 = l1 + kkx
            let l1 = j + i; // 0-based index of tx(l1 + 1) is l1
            let fac = tx[l1 + kkx] - tx[l1];
            for m in 0..nyy {
                let a = w[(i + 1) * nky1 + m];
                let b = w[i * nky1 + m];
                w[i * nky1 + m] = if fac > 0.0 { (a - b) * ak / fac } else { 0.0 };
            }
        }
        kkx -= 1;
    }
    let mut kky = ky;
    for j in 1..=nuy {
        let ak = kky as f64;
        nyy -= 1;
        for i in 0..nyy {
            let l1 = j + i;
            let fac = ty[l1 + kky] - ty[l1];
            for m in 0..nxx {
                let a = w[m * nky1 + i + 1];
                let b = w[m * nky1 + i];
                w[m * nky1 + i] = if fac > 0.0 { (a - b) * ak / fac } else { 0.0 };
            }
        }
        kky -= 1;
    }
    let mut out = Vec::with_capacity(nxx * nyy);
    for i in 0..nxx {
        out.extend_from_slice(&w[i * nky1..i * nky1 + nyy]);
    }
    (
        tx[nux..tx.len() - nux].to_vec(),
        ty[nuy..ty.len() - nuy].to_vec(),
        out,
    )
}

/// FITPACK `fpintb` (ported with its index structure): the integrals of the `n - k - 1` B-splines of degree `k` (knots `t`) over
/// `[x, y]` intersected with the base interval; reversed bounds change the sign.
#[allow(
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::manual_memcpy
)]
pub(crate) fn fpintb(t0: &[f64], k: usize, x: f64, y: f64) -> Vec<f64> {
    let n = t0.len();
    let nk1 = n - k - 1;
    let k1 = k + 1;
    let ak = k1 as f64;
    let t = one_based(t0);
    let mut bint = v1(nk1);
    let (mut a, mut b, negate) = if x < y {
        (x, y, false)
    } else if x == y {
        return bint[1..].to_vec();
    } else if x > y {
        (y, x, true)
    } else {
        // a NaN bound
        return vec![f64::NAN; nk1];
    };
    if a < t[k1] {
        a = t[k1];
    }
    if b > t[nk1 + 1] {
        b = t[nk1 + 1];
    }
    if a > b {
        return bint[1..].to_vec();
    }
    let mut l = k1;
    let mut l0 = l + 1;
    let mut arg = a;
    let mut aint = [0.0_f64; 8];
    let mut h = [0.0_f64; 8];
    let mut h1 = [0.0_f64; 8];
    let mut ia = 0usize;
    for it in 1..=2 {
        while !(arg < t[l0] || l == nk1) {
            l = l0;
            l0 = l + 1;
        }
        aint = [0.0; 8];
        aint[1] = (arg - t[l]) / (t[l + 1] - t[l]);
        h1[1] = 1.0;
        for j in 1..=k {
            h[1] = 0.0;
            for i in 1..=j {
                let li = l + i;
                let lj = li - j;
                let f = h1[i] / (t[li] - t[lj]);
                h[i] += f * (t[li] - arg);
                h[i + 1] = f * (arg - t[lj]);
            }
            let j1 = j + 1;
            for i in 1..=j1 {
                let li = l + i;
                let lj = li - j1;
                aint[i] += h[i] * (arg - t[lj]) / (t[li] - t[lj]);
                h1[i] = h[i];
            }
        }
        if it == 2 {
            break;
        }
        let mut lk = l - k;
        ia = lk;
        for &v in aint.iter().skip(1).take(k1) {
            bint[lk] = -v;
            lk += 1;
        }
        arg = b;
    }
    let mut lk = l - k;
    let ib = lk - 1;
    for &v in aint.iter().skip(1).take(k1) {
        bint[lk] += v;
        lk += 1;
    }
    if ib >= ia {
        for v in bint.iter_mut().take(ib + 1).skip(ia) {
            *v += 1.0;
        }
    }
    let f = 1.0 / ak;
    for i in 1..=nk1 {
        let j = i + k1;
        bint[i] = bint[i] * (t[j] - t[i]) * f;
    }
    if negate {
        for v in bint.iter_mut().skip(1) {
            *v = -*v;
        }
    }
    bint[1..].to_vec()
}

/// FITPACK `dblint`: the integral over `[xa, xb] x [ya, yb]` (see [`fpintb`]).
pub(crate) fn dblint(tx: &[f64], ty: &[f64], c: &[f64], kx: usize, ky: usize, r: [f64; 4]) -> f64 {
    let wx = fpintb(tx, kx, r[0], r[1]);
    let wy = fpintb(ty, ky, r[2], r[3]);
    let nky1 = wy.len();
    let mut res = 0.0;
    for (i, &rx) in wx.iter().enumerate() {
        if rx == 0.0 {
            continue;
        }
        for (j, &ry) in wy.iter().enumerate() {
            res += rx * ry * c[i * nky1 + j];
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bspline::{BSpline, ExtrapolateMode};
    use scirs2_core::ndarray::array;

    #[test]
    fn find_span_right_end_and_interior_knots() {
        let knots = array![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0];
        let k = 3;
        assert_eq!(find_span(0.0, &knots.view(), k), 3);
        assert_eq!(find_span(0.5, &knots.view(), k), 3);
        assert_eq!(find_span(1.0, &knots.view(), k), 4);
        assert_eq!(find_span(2.0, &knots.view(), k), 5);
        assert_eq!(find_span(3.0, &knots.view(), k), 6);
        // the right end of the base interval belongs to the last interval
        assert_eq!(find_span(4.0, &knots.view(), k), 6);
    }

    /// Every basis function and derivative row against the crate's verified 1-D
    /// `BSpline::basis_element(..).derivative(x, m)`, including a double interior knot and
    /// the right end of the base interval.
    #[test]
    fn basis_derivatives_match_the_verified_one_dimensional_code() {
        let knots = array![0.0, 0.0, 0.0, 0.0, 0.7, 1.5, 1.5, 2.6, 3.0, 3.0, 3.0, 3.0];
        let k = 3;
        let n = knots.len() - k - 1;
        for &x in &[0.0, 0.3, 0.7, 1.2, 1.5, 2.0, 2.6, 2.99, 3.0] {
            let span = find_span(x, &knots.view(), k);
            let d = basis_funs_derivatives(x, span, &knots.view(), k, 3);
            let b = basis_funs(x, span, &knots.view(), k);
            for j in 0..=k {
                let idx = span - k + j;
                assert!(idx < n);
                let elem =
                    BSpline::basis_element(k, idx, &knots.view(), ExtrapolateMode::Extrapolate)
                        .expect("basis element");
                let v = elem.evaluate(x).expect("value");
                assert!((b[j] - v).abs() < 1e-13, "x={x} j={j}: {} vs {v}", b[j]);
                assert!((d[[0, j]] - v).abs() < 1e-13);
                for m in 1..=3 {
                    let want = elem.derivative(x, m).expect("derivative");
                    let got = d[[m, j]];
                    assert!(
                        (got - want).abs() <= 1e-10 * (1.0 + want.abs()),
                        "x={x} j={j} m={m}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn bilinear_corners_and_clamping() {
        let knots_x = array![0.0, 0.0, 1.0, 1.0];
        let knots_y = array![0.0, 0.0, 1.0, 1.0];
        let coeffs = array![0.0, 0.0, 0.0, 1.0];
        let ev = |x: f64, y: f64| {
            evaluate_bispline(x, y, &knots_x.view(), &knots_y.view(), &coeffs.view(), 1, 1)
        };
        assert_eq!(ev(0.0, 0.0), 0.0);
        assert_eq!(ev(1.0, 1.0), 1.0);
        assert!((ev(0.5, 0.5) - 0.25).abs() < 1e-15);
        // outside: the nearest boundary point
        assert_eq!(ev(2.0, 3.0), 1.0);
        assert!((ev(-1.0, 0.5) - 0.0).abs() < 1e-15);
        assert!(ev(f64::NAN, 0.5).is_nan());
    }

    #[test]
    fn integral_of_bilinear_patch_is_exact() {
        let knots_x = array![0.0, 0.0, 1.0, 1.0];
        let knots_y = array![0.0, 0.0, 1.0, 1.0];
        // s(x, y) = x y
        let coeffs = array![0.0, 0.0, 0.0, 1.0];
        let int = |a: f64, b: f64, c: f64, d: f64| {
            integrate_bispline(
                a,
                b,
                c,
                d,
                &knots_x.view(),
                &knots_y.view(),
                &coeffs.view(),
                1,
                1,
                None,
            )
        };
        assert!((int(0.0, 1.0, 0.0, 1.0) - 0.25).abs() < 1e-15);
        assert!((int(0.0, 0.5, 0.0, 0.5) - 1.0 / 64.0).abs() < 1e-15);
        // clipped to the box and sign of reversed bounds
        assert!((int(-3.0, 5.0, 0.0, 1.0) - 0.25).abs() < 1e-15);
        assert!((int(1.0, 0.0, 0.0, 1.0) + 0.25).abs() < 1e-15);
        assert_eq!(int(2.0, 3.0, 0.0, 1.0), 0.0);
    }
}
