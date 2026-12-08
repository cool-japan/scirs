// THIRD-PARTY NOTICE
//
// This file is a translation into Rust of the FITPACK routines `regrid`,
// `fpregr` and `fpgrre`.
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

//! FITPACK `regrid` / `fpregr` / `fpgrre`: tensor-product spline fits to data on a
//! rectangular grid (SciPy `RectBivariateSpline`), ported line by line from the sources
//! shipped with SciPy 1.17.0 (including SciPy's `onlyxknots` modification of `fpregr`).
//!
//! All arrays are 1-based (see `fitpack.rs`).  The loops keep FITPACK's index structure
//! line by line, so that the port can be checked against the Fortran source.
#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]

use super::fitpack::{fpback, fpbspl, fpdisc, fpgivs, fpknot, fprota, v1, Mat, PIteration};

/// `ier` reported when the residual becomes non-finite (an addition to FITPACK, which has no
/// such check: it is reached only through SciPy's `onlyxknots` defect for odd `kx`, which can
/// insert a repeated interior knot).
pub(crate) const BREAKDOWN: i32 = 10;

/// Result of [`regrid`].
#[derive(Debug, Clone)]
pub(crate) struct RegridFit {
    /// Knots in x (0-based, `nx` values).
    pub(crate) tx: Vec<f64>,
    /// Knots in y (0-based, `ny` values).
    pub(crate) ty: Vec<f64>,
    /// Coefficients, `(nx - kx - 1) * (ny - ky - 1)` values, y index fastest.
    pub(crate) c: Vec<f64>,
    /// Sum of squared residuals.
    pub(crate) fp: f64,
    /// FITPACK's `ier` (0, -1, -2 normal; 1, 2, 3 failures).
    pub(crate) ier: i32,
}

/// Work arrays of `fpgrre` that survive between calls (FITPACK keeps them in `wrk`).
struct GrreWork {
    ifsx: bool,
    ifsy: bool,
    ifbx: bool,
    ifby: bool,
    spx: Mat,
    spy: Mat,
    nrx: Vec<usize>,
    nry: Vec<usize>,
    bx: Mat,
    by: Mat,
}

/// `regrid` with `iopt = 0` as called by SciPy's `RectBivariateSpline` (`regrid_smth`:
/// `nxest = mx + kx + 1`, `nyest = my + ky + 1`, `tol = 0.001`).  The caller has validated
/// the input (`regrid`'s `ier = 10` conditions).  `x`, `y` are 0-based slices, `z` is the
/// `mx * my` grid of values with the y index fastest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn regrid(
    x0: &[f64],
    y0: &[f64],
    z0: &[f64],
    bbox: [f64; 4],
    kx: usize,
    ky: usize,
    s: f64,
    maxit: usize,
) -> RegridFit {
    let mx = x0.len();
    let my = y0.len();
    let [xb, xe, yb, ye] = bbox;
    let mut x = v1(mx);
    x[1..].copy_from_slice(x0);
    let mut y = v1(my);
    y[1..].copy_from_slice(y0);
    let mut z = v1(mx * my);
    z[1..].copy_from_slice(z0);
    let nxest = mx + kx + 1;
    let nyest = my + ky + 1;
    let tol = 0.001;

    let kx1 = kx + 1;
    let ky1 = ky + 1;
    let kx2 = kx1 + 1;
    let ky2 = ky1 + 1;
    let nminx = 2 * kx1;
    let nminy = 2 * ky1;
    let nmaxx = mx + kx1;
    let nmaxy = my + ky1;
    let nxe = nmaxx.min(nxest);
    let nye = nmaxy.min(nyest);
    let acc = tol * s;
    let nc = (nxest - kx1) * (nyest - ky1);

    let mut tx = v1(nxest + 1);
    let mut ty = v1(nyest + 1);
    let mut c = v1(nc);
    let mut fpintx = v1(nxest + 1);
    let mut fpinty = v1(nyest + 1);
    let mut nrdatx = vec![0usize; nxest + 2];
    let mut nrdaty = vec![0usize; nyest + 2];
    let mut fp = 0.0_f64;
    let mut fp0 = 0.0_f64;
    let mut fpold = 0.0_f64;
    let mut reducx = 0.0_f64;
    let mut reducy = 0.0_f64;
    let mut lastdi: i32 = 0;
    let mut nplusx = 0usize;
    let mut nplusy = 0usize;
    let mut ier: i32 = 0;
    let mut onlyxknots = false;
    let mut nx;
    let mut ny;

    let mut work = GrreWork {
        ifsx: false,
        ifsy: false,
        ifbx: false,
        ifby: false,
        spx: Mat::zeros(mx, kx1),
        spy: Mat::zeros(my, ky1),
        nrx: vec![0usize; mx + 1],
        nry: vec![0usize; my + 1],
        bx: Mat::zeros(1, 1),
        by: Mat::zeros(1, 1),
    };

    // Which entry point of the knot-placement section to run next (FITPACK labels 10 / 60 /
    // 120).
    #[derive(PartialEq)]
    enum Goto {
        L10,
        L60,
        L120,
    }

    let mut entry;
    if s > 0.0 {
        // label 115 (iopt = 0)
        nx = nminx;
        ny = nminy;
        nrdatx[1] = mx - 2;
        nrdaty[1] = my - 2;
        entry = Goto::L120;
    } else {
        nx = nmaxx;
        ny = nmaxy;
        entry = Goto::L10;
    }

    let mut fpms = 0.0_f64;
    'restart: loop {
        if entry == Goto::L10 {
            // interior x-knots of the interpolating spline
            let mk1 = mx as isize - kx1 as isize;
            let mut goto60 = true;
            if mk1 > 0 {
                let k3 = kx / 2;
                let mut i = kx1 + 1;
                let mut j = k3 + 2;
                if k3 * 2 == kx {
                    for _ in 0..mk1 {
                        tx[i] = (x[j] + x[j - 1]) * 0.5;
                        i += 1;
                        j += 1;
                    }
                    if onlyxknots {
                        onlyxknots = false;
                        goto60 = false;
                    }
                } else {
                    for _ in 0..mk1 {
                        tx[i] = x[j];
                        i += 1;
                        j += 1;
                    }
                }
            }
            entry = if goto60 { Goto::L60 } else { Goto::L120 };
        }
        if entry == Goto::L60 {
            let mk1 = my as isize - ky1 as isize;
            if mk1 > 0 {
                let k3 = ky / 2;
                let mut i = ky1 + 1;
                let mut j = k3 + 2;
                if k3 * 2 == ky {
                    for _ in 0..mk1 {
                        ty[i] = (y[j] + y[j - 1]) * 0.5;
                        i += 1;
                        j += 1;
                    }
                } else {
                    for _ in 0..mk1 {
                        ty[i] = y[j];
                        i += 1;
                        j += 1;
                    }
                }
            }
        }

        // label 120: main loop for the different sets of knots
        let mpm = mx + my;
        work.ifsx = false;
        work.ifsy = false;
        work.ifbx = false;
        work.ifby = false;
        let mut p = -1.0_f64;
        for _iter in 1..=mpm {
            if nx == nminx && ny == nminy {
                ier = -2;
            }
            let mut nrintx = nx - nminx + 1;
            let mut nrinty = ny - nminy + 1;
            {
                let mut i = nx;
                for j in 1..=kx1 {
                    tx[j] = xb;
                    tx[i] = xe;
                    i -= 1;
                }
                let mut i = ny;
                for j in 1..=ky1 {
                    ty[j] = yb;
                    ty[i] = ye;
                    i -= 1;
                }
            }
            fpgrre(
                &mut work,
                &x,
                &y,
                &z,
                kx,
                ky,
                &tx,
                nx,
                &ty,
                ny,
                p,
                &mut c,
                &mut fp,
                &mut fpintx,
                &mut fpinty,
            );
            if !fp.is_finite() {
                // not in FITPACK: a non-finite residual means the knot placement broke down
                // (FITPACK would continue with NaN comparisons); report it as ier = 10
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, BREAKDOWN);
            }
            if ier == -2 {
                fp0 = fp;
            }
            fpms = fp - s;
            if fpms.abs() < acc {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, ier);
            }
            if fpms < 0.0 {
                break;
            }
            if nx == nmaxx && ny == nmaxy {
                // label 430
                return finish(&tx, nx, &ty, ny, &c, kx, ky, 0.0, -1);
            }
            if nx == nxe && ny == nye {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, 1);
            }
            ier = 0;
            if lastdi < 0 {
                reducx = fpold - fp;
            } else if lastdi > 0 {
                reducy = fpold - fp;
            }
            fpold = fp;
            let mut nplx = 1usize;
            if nx != nminx {
                let mut npl1 = (nplusx * 2) as isize;
                let rn = nplusx as f64;
                if reducx > acc {
                    npl1 = (rn * fpms / reducx) as isize;
                }
                let lower = npl1.max((nplusx / 2) as isize).max(1);
                nplx = ((nplusx * 2) as isize).min(lower) as usize;
            }
            let mut nply = 1usize;
            if ny != nminy {
                let mut npl1 = (nplusy * 2) as isize;
                let rn = nplusy as f64;
                if reducy > acc {
                    npl1 = (rn * fpms / reducy) as isize;
                }
                let lower = npl1.max((nplusy / 2) as isize).max(1);
                nply = ((nplusy * 2) as isize).min(lower) as usize;
            }
            // decide the direction (labels 190 - 240)
            let mut add_x = if nplx < nply {
                true
            } else if nplx == nply {
                lastdi >= 0
            } else {
                false
            };
            // 210: if(nx.eq.nxe) go to 230; 230: if(ny.eq.nye) go to 210
            if add_x && nx == nxe {
                add_x = false;
            } else if !add_x && ny == nye {
                add_x = true;
            }
            if add_x {
                lastdi = -1;
                nplusx = nplx;
                work.ifsx = false;
                for _ in 1..=nplusx {
                    fpknot(
                        &x,
                        &mut tx,
                        &mut nx,
                        &mut fpintx,
                        &mut nrdatx,
                        &mut nrintx,
                        1,
                    );
                    if nx == nmaxx {
                        onlyxknots = true;
                        entry = Goto::L10;
                        continue 'restart;
                    }
                    if nx == nxe {
                        break;
                    }
                }
            } else {
                lastdi = 1;
                nplusy = nply;
                work.ifsy = false;
                for _ in 1..=nplusy {
                    fpknot(
                        &y,
                        &mut ty,
                        &mut ny,
                        &mut fpinty,
                        &mut nrdaty,
                        &mut nrinty,
                        1,
                    );
                    if ny == nmaxy {
                        entry = Goto::L60;
                        continue 'restart;
                    }
                    if ny == nye {
                        break;
                    }
                }
            }
        }
        // label 300 (also reached when the loop is exhausted)
        if ier == -2 {
            return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, ier);
        }
        // part 2: determination of the smoothing spline sp(x,y)
        let mut it = PIteration::new(1.0, fp0 - s, fpms, acc);
        for iter in 1..=maxit {
            p = it.p;
            fpgrre(
                &mut work,
                &x,
                &y,
                &z,
                kx,
                ky,
                &tx,
                nx,
                &ty,
                ny,
                p,
                &mut c,
                &mut fp,
                &mut fpintx,
                &mut fpinty,
            );
            if !fp.is_finite() {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, BREAKDOWN);
            }
            fpms = fp - s;
            if fpms.abs() < acc {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, ier);
            }
            if iter == maxit {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, 3);
            }
            if let Err(code) = it.step(fpms) {
                return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, code);
            }
        }
        // maxit == 0: FITPACK's do-loop does not execute and falls through to ier = 3
        return finish(&tx, nx, &ty, ny, &c, kx, ky, fp, 3);
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    tx: &[f64],
    nx: usize,
    ty: &[f64],
    ny: usize,
    c: &[f64],
    kx: usize,
    ky: usize,
    fp: f64,
    ier: i32,
) -> RegridFit {
    let ncof = (nx - kx - 1) * (ny - ky - 1);
    RegridFit {
        tx: tx[1..=nx].to_vec(),
        ty: ty[1..=ny].to_vec(),
        c: c[1..=ncof].to_vec(),
        fp,
        ier,
    }
}

/// `fpgrre`: the (smoothing, if `p > 0`) least-squares spline with the given knots on the
/// grid, computed with Givens rotations in each direction separately.
#[allow(clippy::too_many_arguments)]
fn fpgrre(
    work: &mut GrreWork,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    kx: usize,
    ky: usize,
    tx: &[f64],
    nx: usize,
    ty: &[f64],
    ny: usize,
    p: f64,
    c: &mut [f64],
    fp: &mut f64,
    fpx: &mut [f64],
    fpy: &mut [f64],
) {
    let mx = x.len() - 1;
    let my = y.len() - 1;
    let kx1 = kx + 1;
    let ky1 = ky + 1;
    let kx2 = kx1 + 1;
    let ky2 = ky1 + 1;
    let nk1x = nx - kx1;
    let nk1y = ny - ky1;
    let pinv = if p > 0.0 { 1.0 / p } else { 0.0 };

    // B-spline values at the data points and their interval numbers
    if !work.ifsx {
        let mut l = kx1;
        let mut l1 = kx2;
        let mut number = 0usize;
        for it in 1..=mx {
            let arg = x[it];
            while !(arg < tx[l1] || l == nk1x) {
                l = l1;
                l1 = l + 1;
                number += 1;
            }
            let h = fpbspl(tx, kx, arg, l);
            for i in 1..=kx1 {
                work.spx[(it, i)] = h[i];
            }
            work.nrx[it] = number;
        }
        work.ifsx = true;
    }
    if !work.ifsy {
        let mut l = ky1;
        let mut l1 = ky2;
        let mut number = 0usize;
        for it in 1..=my {
            let arg = y[it];
            while !(arg < ty[l1] || l == nk1y) {
                l = l1;
                l1 = l + 1;
                number += 1;
            }
            let h = fpbspl(ty, ky, arg, l);
            for i in 1..=ky1 {
                work.spy[(it, i)] = h[i];
            }
            work.nry[it] = number;
        }
        work.ifsy = true;
    }
    if p > 0.0 {
        if !work.ifbx && nx != 2 * kx1 {
            work.bx = fpdisc(tx, nx, kx2);
            work.ifbx = true;
        }
        if !work.ifby && ny != 2 * ky1 {
            work.by = fpdisc(ty, ny, ky2);
            work.ifby = true;
        }
    }

    // reduce the matrix (ax) to upper triangular form (rx) using Givens rotations; apply the
    // same transformations to the rows of matrix q
    let mm = (nx + 1).max(my);
    let mut right = v1(mm.max(nk1x).max(my));
    let mut q = v1(my * nk1x);
    let mut ax = Mat::zeros(nk1x, kx2);
    let mut h = [0.0_f64; 8];
    let mut l = 0usize;
    let mut nrold = 0usize;
    let mut ibandx = kx1;
    for it in 1..=mx {
        let number = work.nrx[it];
        loop {
            let mut irot;
            if nrold == number {
                h[ibandx] = 0.0;
                h[1..=kx1].copy_from_slice(&work.spx.row(it)[..kx1]);
                for j in 1..=my {
                    l += 1;
                    right[j] = z[l];
                }
                irot = number;
            } else {
                if p <= 0.0 {
                    nrold += 1;
                    continue;
                }
                ibandx = kx2;
                let n1 = nrold + 1;
                for j in 1..=kx2 {
                    h[j] = work.bx[(n1, j)] * pinv;
                }
                for r in right.iter_mut().take(my + 1).skip(1) {
                    *r = 0.0;
                }
                irot = nrold;
            }
            // rotate the new row of matrix (ax) into triangle
            for i in 1..=ibandx {
                irot += 1;
                let piv = h[i];
                if piv == 0.0 {
                    continue;
                }
                let (cos, sin) = fpgivs(piv, &mut ax[(irot, 1)]);
                let mut iq = (irot - 1) * my;
                for rj in right.iter_mut().take(my + 1).skip(1) {
                    iq += 1;
                    fprota(cos, sin, rj, &mut q[iq]);
                }
                if i == ibandx {
                    break;
                }
                let mut i2 = 1;
                for j in (i + 1)..=ibandx {
                    i2 += 1;
                    let mut hj = h[j];
                    fprota(cos, sin, &mut hj, &mut ax[(irot, i2)]);
                    h[j] = hj;
                }
            }
            if nrold == number {
                break;
            }
            nrold += 1;
        }
    }

    // reduce the matrix (ay) to upper triangular form (ry) using Givens rotations; apply the
    // same transformations to the columns of matrix q (stored in c)
    let ncof = nk1x * nk1y;
    for v in c.iter_mut().take(ncof + 1).skip(1) {
        *v = 0.0;
    }
    let mut ay = Mat::zeros(nk1y, ky2);
    let mut nrold = 0usize;
    let mut ibandy = ky1;
    for it in 1..=my {
        let number = work.nry[it];
        loop {
            let mut irot;
            if nrold == number {
                h[ibandy] = 0.0;
                h[1..=ky1].copy_from_slice(&work.spy.row(it)[..ky1]);
                let mut l = it;
                for rj in right.iter_mut().take(nk1x + 1).skip(1) {
                    *rj = q[l];
                    l += my;
                }
                irot = number;
            } else {
                if p <= 0.0 {
                    nrold += 1;
                    continue;
                }
                ibandy = ky2;
                let n1 = nrold + 1;
                for j in 1..=ky2 {
                    h[j] = work.by[(n1, j)] * pinv;
                }
                for r in right.iter_mut().take(nk1x + 1).skip(1) {
                    *r = 0.0;
                }
                irot = nrold;
            }
            for i in 1..=ibandy {
                irot += 1;
                let piv = h[i];
                if piv == 0.0 {
                    continue;
                }
                let (cos, sin) = fpgivs(piv, &mut ay[(irot, 1)]);
                let mut ic = irot;
                for rj in right.iter_mut().take(nk1x + 1).skip(1) {
                    fprota(cos, sin, rj, &mut c[ic]);
                    ic += nk1y;
                }
                if i == ibandy {
                    break;
                }
                let mut i2 = 1;
                for j in (i + 1)..=ibandy {
                    i2 += 1;
                    let mut hj = h[j];
                    fprota(cos, sin, &mut hj, &mut ay[(irot, i2)]);
                    h[j] = hj;
                }
            }
            if nrold == number {
                break;
            }
            nrold += 1;
        }
    }

    // backward substitution to obtain the b-spline coefficients as the solution of the
    // linear system (ry) c (rx)' = h; first step: solve (ry) k = h (in place, per row block)
    let mut k = 1usize;
    for _ in 1..=nk1x {
        let mut zz = v1(nk1y);
        zz[1..=nk1y].copy_from_slice(&c[k..k + nk1y]);
        let sol = fpback(&ay, &zz, nk1y, ibandy);
        c[k..k + nk1y].copy_from_slice(&sol[1..=nk1y]);
        k += nk1y;
    }
    // second step: solve c (rx)' = k
    let mut k = 0usize;
    for _ in 1..=nk1y {
        k += 1;
        let mut l = k;
        for ri in right.iter_mut().take(nk1x + 1).skip(1) {
            *ri = c[l];
            l += nk1y;
        }
        let sol = fpback(&ax, &right, nk1x, ibandx);
        let mut l = k;
        for &v in sol.iter().take(nk1x + 1).skip(1) {
            c[l] = v;
            l += nk1y;
        }
    }

    // sum of squared residuals, and its distribution over the knot intervals
    *fp = 0.0;
    for v in fpx.iter_mut().take(nx + 1).skip(1) {
        *v = 0.0;
    }
    for v in fpy.iter_mut().take(ny + 1).skip(1) {
        *v = 0.0;
    }
    let mut iz = 0usize;
    let mut nroldx = 0usize;
    for i1 in 1..=mx {
        let numx = work.nrx[i1];
        let numx1 = numx + 1;
        let mut nroldy = 0usize;
        for i2 in 1..=my {
            let numy = work.nry[i2];
            let numy1 = numy + 1;
            iz += 1;
            let mut term = 0.0;
            let mut k1 = numx * nk1y + numy;
            for l1 in 1..=kx1 {
                let mut k2 = k1;
                let fac = work.spx[(i1, l1)];
                for l2 in 1..=ky1 {
                    k2 += 1;
                    term += fac * work.spy[(i2, l2)] * c[k2];
                }
                k1 += nk1y;
            }
            term = (z[iz] - term) * (z[iz] - term);
            *fp += term;
            fpx[numx1] += term;
            fpy[numy1] += term;
            let fac = term * 0.5;
            if numy != nroldy {
                fpy[numy1] -= fac;
                fpy[numy] += fac;
            }
            nroldy = numy;
            if numx != nroldx {
                fpx[numx1] -= fac;
                fpx[numx] += fac;
            }
        }
        nroldx = numx;
    }
}
