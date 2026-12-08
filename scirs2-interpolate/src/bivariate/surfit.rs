// THIRD-PARTY NOTICE
//
// This file is a translation into Rust of the FITPACK routines `surfit`,
// `fpsurf`, `fprank` and `fporde`.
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

//! FITPACK `surfit` / `fpsurf` / `fprank` / `fporde`: tensor-product spline fits to scattered
//! data (SciPy `SmoothBivariateSpline` with `iopt = 0`, `LSQBivariateSpline` with
//! `iopt = -1`), ported line by line from the sources shipped with SciPy 1.17.0.
//!
//! All arrays are 1-based (see `fitpack.rs`).  The loops keep FITPACK's index structure
//! line by line, so that the port can be checked against the Fortran source.
#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]

use super::fitpack::{fpback, fpbspl, fpdisc, fpgivs, fprota, v1, Mat, PIteration};

/// Result of [`surfit`].
#[derive(Debug, Clone)]
pub(crate) struct SurfitFit {
    /// Knots in x (0-based, `nx` values).
    pub(crate) tx: Vec<f64>,
    /// Knots in y (0-based, `ny` values).
    pub(crate) ty: Vec<f64>,
    /// Coefficients, `(nx - kx - 1) * (ny - ky - 1)` values, y index fastest.
    pub(crate) c: Vec<f64>,
    /// Weighted sum of squared residuals.
    pub(crate) fp: f64,
    /// FITPACK's `ier`: 0, -1, -2 normal; `-rank` (< -2) rank deficient; 1 .. 5 warnings.
    pub(crate) ier: i32,
    /// Numerical rank of the final system.
    pub(crate) rank: usize,
}

/// Inputs of [`surfit`] (already validated against `surfit`'s `ier = 10` conditions).
pub(crate) struct SurfitInput<'a> {
    /// -1: least squares with the knots in `tx` / `ty`; 0: smoothing with knot insertion.
    pub(crate) iopt: i32,
    pub(crate) x: &'a [f64],
    pub(crate) y: &'a [f64],
    pub(crate) z: &'a [f64],
    pub(crate) w: &'a [f64],
    pub(crate) bbox: [f64; 4],
    pub(crate) kx: usize,
    pub(crate) ky: usize,
    pub(crate) s: f64,
    pub(crate) nxest: usize,
    pub(crate) nyest: usize,
    pub(crate) eps: f64,
    /// For `iopt = -1`: the complete knot vectors (0-based, ends included).
    pub(crate) tx: &'a [f64],
    pub(crate) ty: &'a [f64],
}

/// `surfit` + `fpsurf` (FITPACK, `tol = 0.001`, `maxit = 20`).
pub(crate) fn surfit(inp: &SurfitInput<'_>) -> SurfitFit {
    let m = inp.x.len();
    let maxit = 20usize;
    let tol = 0.001;
    let nxest = inp.nxest;
    let nyest = inp.nyest;
    let nmax = nxest.max(nyest);
    let kmax = inp.kx.max(inp.ky);
    // sizes as in surfit (generous: both orientations)
    let nxk = nxest - (inp.kx + 1);
    let nyk = nyest - (inp.ky + 1);
    let ncest = nxk * nyk;
    let ib1 = (inp.kx * nyk + inp.ky + 1).max(inp.ky * nxk + inp.kx + 1) + 2;
    let ib3 = ((inp.kx + 1) * nyk).max((inp.ky + 1) * nxk) + 2;
    let nmx = nxest - 2 * (inp.kx + 1) + 1;
    let nmy = nyest - 2 * (inp.ky + 1) + 1;
    let intest = nmx + nmy;
    let nrest = nmx * nmy;

    let mut x = v1(m);
    x[1..].copy_from_slice(inp.x);
    let mut y = v1(m);
    y[1..].copy_from_slice(inp.y);
    let mut z = v1(m);
    z[1..].copy_from_slice(inp.z);
    let mut w = v1(m);
    w[1..].copy_from_slice(inp.w);
    let mut tx = v1(nmax + 1);
    let mut ty = v1(nmax + 1);
    let (mut nx, mut ny) = (0usize, 0usize);
    if inp.iopt < 0 {
        nx = inp.tx.len();
        ny = inp.ty.len();
        tx[1..=nx].copy_from_slice(inp.tx);
        ty[1..=ny].copy_from_slice(inp.ty);
    }

    let [mut x0, mut x1, mut y0, mut y1] = [inp.bbox[0], inp.bbox[1], inp.bbox[2], inp.bbox[3]];
    let mut kx = inp.kx;
    let mut ky = inp.ky;
    let mut kx1 = kx + 1;
    let mut ky1 = ky + 1;
    let mut nxe = nxest;
    let mut nye = nyest;
    let eps = inp.eps.sqrt();
    let s = inp.s;
    let acc = tol * s;
    let mut ichang: i32 = -1;
    let mut ier: i32 = 0;
    let mut fp = 0.0_f64;
    let mut fp0 = 0.0_f64;
    let mut rank = 0usize;

    if inp.iopt >= 0 {
        nx = 2 * kx1;
        ny = 2 * ky1;
        ier = -2;
    }

    let mut c = v1(ncest);
    let mut f = v1(ncest);
    let mut ff = v1(ncest);
    let mut a = Mat::zeros(ncest, ib1);
    let mut q = Mat::zeros(ncest, ib3);
    let mut spx = Mat::zeros(m, kmax + 1);
    let mut spy = Mat::zeros(m, kmax + 1);
    let mut h = v1(ib1.max(ib3) + 2);
    let mut fpint = v1(intest + 1);
    let mut coord = v1(intest + 1);
    let mut index = vec![0usize; nrest + 1];
    let mut nummer = vec![0usize; m + 1];

    // state carried from the knot loop into the smoothing part
    let mut nxx;
    let mut nyy;
    let mut nreg;
    let mut iband;
    let mut iband1;
    let mut nk1x;
    let mut nk1y;
    let mut ncof;
    let mut fpms = 0.0_f64;

    #[derive(PartialEq)]
    enum Exit {
        /// label 430: start the smoothing part (or return the polynomial when ier = -2)
        Smooth,
        /// label 820: normal return (`ier = -rank` when rank deficient)
        Done,
        /// label 830: return with `ier` as it is
        Return,
    }

    let mut exit = Exit::Smooth;
    'knots: for _iter in 1..=m {
        // boundary knots
        let mut l = nx;
        for i in 1..=kx1 {
            tx[i] = x0;
            tx[l] = x1;
            l -= 1;
        }
        let mut l = ny;
        for i in 1..=ky1 {
            ty[i] = y0;
            ty[l] = y1;
            l -= 1;
        }
        nxx = nx - 2 * kx1 + 1;
        nyy = ny - 2 * ky1 + 1;
        nreg = nxx * nyy;
        iband1 = kx * (ny - ky1) + ky;
        let l = ky * (nx - kx1) + kx;
        if iband1 > l {
            // interchange the roles of x and y to minimise the band width
            iband1 = l;
            ichang = -ichang;
            for i in 1..=m {
                std::mem::swap(&mut x[i], &mut y[i]);
            }
            std::mem::swap(&mut x0, &mut y0);
            std::mem::swap(&mut x1, &mut y1);
            let n = nx.min(ny);
            for i in 1..=n {
                std::mem::swap(&mut tx[i], &mut ty[i]);
            }
            let n1 = n + 1;
            if nx < ny {
                tx[n1..=ny].copy_from_slice(&ty[n1..=ny]);
            } else if nx > ny {
                ty[n1..=nx].copy_from_slice(&tx[n1..=nx]);
            }
            std::mem::swap(&mut nx, &mut ny);
            std::mem::swap(&mut nxe, &mut nye);
            std::mem::swap(&mut nxx, &mut nyy);
            std::mem::swap(&mut kx, &mut ky);
            kx1 = kx + 1;
            ky1 = ky + 1;
        }
        iband = iband1 + 1;
        fporde(
            &x,
            &y,
            m,
            kx,
            ky,
            &tx,
            nx,
            &ty,
            ny,
            &mut nummer,
            &mut index,
            nreg,
        );
        nk1x = nx - kx1;
        nk1y = ny - ky1;
        ncof = nk1x * nk1y;
        for i in 1..=ncof {
            f[i] = 0.0;
            for j in 1..=iband {
                a[(i, j)] = 0.0;
            }
        }
        fp = 0.0;
        // fetch the data points in the new order; for each point compute the B-spline
        // values and rotate the observation into the triangular system
        for num in 1..=nreg {
            let num1 = num - 1;
            let lx = num1 / nyy;
            let l1 = lx + kx1;
            let ly = num1 - lx * nyy;
            let l2 = ly + ky1;
            let jrot = lx * nk1y + ly;
            let mut inn = index[num];
            while inn != 0 {
                let wi = w[inn];
                let mut zi = z[inn] * wi;
                let hx = fpbspl(&tx, kx, x[inn], l1);
                let hy = fpbspl(&ty, ky, y[inn], l2);
                for i in 1..=kx1 {
                    spx[(inn, i)] = hx[i];
                }
                for i in 1..=ky1 {
                    spy[(inn, i)] = hy[i];
                }
                for v in h.iter_mut().take(iband + 1).skip(1) {
                    *v = 0.0;
                }
                let mut i1 = 0usize;
                for &hxi in hx.iter().take(kx1 + 1).skip(1) {
                    let mut j1 = i1;
                    for &hyj in hy.iter().take(ky1 + 1).skip(1) {
                        j1 += 1;
                        h[j1] = hxi * hyj * wi;
                    }
                    i1 += nk1y;
                }
                let mut irot = jrot;
                for i in 1..=iband {
                    irot += 1;
                    let piv = h[i];
                    if piv == 0.0 {
                        continue;
                    }
                    let (cos, sin) = fpgivs(piv, &mut a[(irot, 1)]);
                    fprota(cos, sin, &mut zi, &mut f[irot]);
                    if i == iband {
                        break;
                    }
                    let mut i2 = 1;
                    for j in (i + 1)..=iband {
                        i2 += 1;
                        let mut hj = h[j];
                        fprota(cos, sin, &mut hj, &mut a[(irot, i2)]);
                        h[j] = hj;
                    }
                }
                fp += zi * zi;
                inn = nummer[inn];
            }
        }
        // find dmax, the maximum value for the diagonal elements in the reduced triangle
        let mut dmax = 0.0_f64;
        for i in 1..=ncof {
            if a[(i, 1)] > dmax {
                dmax = a[(i, 1)];
            }
        }
        let sigma = eps * dmax;
        let full_rank = (1..=ncof).all(|i| a[(i, 1)] > sigma);
        if full_rank {
            let sol = fpback(&a, &f, ncof, iband);
            c[1..=ncof].copy_from_slice(&sol[1..=ncof]);
            rank = ncof;
        } else {
            let mut qq = a.clone();
            let mut fcopy = f.clone();
            let (sol, sq, rk) = fprank(&mut qq, &mut fcopy, ncof, iband, sigma);
            c[1..=ncof].copy_from_slice(&sol[1..=ncof]);
            rank = rk;
            fp += sq;
        }
        if !fp.is_finite() {
            // not in FITPACK: a non-finite residual is a numerical breakdown (ier = 10)
            ier = 10;
            exit = Exit::Return;
            break 'knots;
        }
        if ier == -2 {
            fp0 = fp;
        }
        if inp.iopt < 0 {
            exit = Exit::Done;
            break 'knots;
        }
        fpms = fp - s;
        if fpms.abs() <= acc {
            if fp <= 0.0 {
                ier = -1;
                fp = 0.0;
            }
            exit = Exit::Done;
            break 'knots;
        }
        if fpms < 0.0 {
            exit = Exit::Smooth;
            break 'knots;
        }
        if ncof > m {
            ier = 4;
            exit = Exit::Return;
            break 'knots;
        }
        ier = 0;
        // residual sums over the panels: fpint(i) (x intervals i = 1..nxx, y intervals
        // i = nxx + 1 .. nxx + nyy) and the residual-weighted coordinates coord(i)
        let nrint = nxx + nyy;
        for i in 1..=nrint {
            fpint[i] = 0.0;
            coord[i] = 0.0;
        }
        for num in 1..=nreg {
            let num1 = num - 1;
            let lx = num1 / nyy;
            let l1 = lx + 1;
            let ly = num1 - lx * nyy;
            let l2 = ly + 1 + nxx;
            let jrot = lx * nk1y + ly;
            let mut inn = index[num];
            while inn != 0 {
                let mut store = 0.0;
                let mut i1 = jrot;
                for i in 1..=kx1 {
                    let hxi = spx[(inn, i)];
                    let mut j1 = i1;
                    for j in 1..=ky1 {
                        j1 += 1;
                        store += hxi * spy[(inn, j)] * c[j1];
                    }
                    i1 += nk1y;
                }
                let r = w[inn] * (z[inn] - store);
                let store = r * r;
                fpint[l1] += store;
                coord[l1] += store * x[inn];
                fpint[l2] += store;
                coord[l2] += store * y[inn];
                inn = nummer[inn];
            }
        }
        // find the interval with the largest residual sum where a knot can be added
        loop {
            let mut l = 0usize;
            let mut fpmax = 0.0_f64;
            let mut l1 = 1usize;
            let mut l2 = nrint;
            if nx == nxe {
                l1 = nxx + 1;
            }
            if ny == nye {
                l2 = nxx;
            }
            if l1 > l2 {
                ier = 1;
                exit = Exit::Return;
                break 'knots;
            }
            for i in l1..=l2 {
                if fpmax >= fpint[i] {
                    continue;
                }
                l = i;
                fpmax = fpint[i];
            }
            if l == 0 {
                ier = 5;
                exit = Exit::Return;
                break 'knots;
            }
            let arg = coord[l] / fpint[l];
            if l <= nxx {
                // a new knot in the x-direction
                let jxy = l + kx1;
                fpint[l] = 0.0;
                let fac1 = tx[jxy] - arg;
                let fac2 = arg - tx[jxy - 1];
                if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                    continue;
                }
                let mut j = nx;
                for _ in jxy..=nx {
                    tx[j + 1] = tx[j];
                    j -= 1;
                }
                tx[jxy] = arg;
                nx += 1;
            } else {
                // a new knot in the y-direction
                let jxy = l + ky1 - nxx;
                fpint[l] = 0.0;
                let fac1 = ty[jxy] - arg;
                let fac2 = arg - ty[jxy - 1];
                if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                    continue;
                }
                let mut j = ny;
                for _ in jxy..=ny {
                    ty[j + 1] = ty[j];
                    j -= 1;
                }
                ty[jxy] = arg;
                ny += 1;
            }
            break;
        }
        // the loop over iter falls through to label 430 when exhausted
        exit = Exit::Smooth;
    }

    if exit == Exit::Smooth {
        if ier == -2 {
            exit = Exit::Return;
        } else {
            // part 2: the smoothing spline with the current knots
            nk1x = nx - kx1;
            nk1y = ny - ky1;
            ncof = nk1x * nk1y;
            nxx = nx - 2 * kx1 + 1;
            nyy = ny - 2 * ky1 + 1;
            nreg = nxx * nyy;
            iband1 = (kx * (ny - ky1) + ky).min(ky * (nx - kx1) + kx);
            iband = iband1 + 1;
            let kx2 = kx1 + 1;
            let ky2 = ky1 + 1;
            let bx = if nk1x == kx1 {
                Mat::zeros(1, kx2)
            } else {
                fpdisc(&tx, nx, kx2)
            };
            let by = if nk1y == ky1 {
                Mat::zeros(1, ky2)
            } else {
                fpdisc(&ty, ny, ky2)
            };
            let mut p = 0.0;
            for i in 1..=ncof {
                p += a[(i, 1)];
            }
            let rn = ncof as f64;
            p = rn / p;
            let iband3 = kx1 * nk1y;
            let iband4 = iband3 + 1;
            let mut it = PIteration::new(p, fp0 - s, fpms, acc);
            let mut done = false;
            for iter in 1..=maxit {
                let pinv = 1.0 / it.p;
                for i in 1..=ncof {
                    ff[i] = f[i];
                    for j in 1..=iband {
                        q[(i, j)] = a[(i, j)];
                    }
                    for j in (iband + 1)..=iband4 {
                        q[(i, j)] = 0.0;
                    }
                }
                if nk1y != ky1 {
                    for i in ky2..=nk1y {
                        let ii = i - ky1;
                        for j in 1..=nk1x {
                            for v in h.iter_mut().take(iband + 1).skip(1) {
                                *v = 0.0;
                            }
                            for l in 1..=ky2 {
                                h[l] = by[(ii, l)] * pinv;
                            }
                            let mut zi = 0.0;
                            let jrot = (j - 1) * nk1y + ii;
                            for irot in jrot..=ncof {
                                let piv = h[1];
                                let i2 = iband1.min(ncof - irot);
                                if piv == 0.0 {
                                    if i2 == 0 {
                                        break;
                                    }
                                } else {
                                    let (cos, sin) = fpgivs(piv, &mut q[(irot, 1)]);
                                    fprota(cos, sin, &mut zi, &mut ff[irot]);
                                    if i2 == 0 {
                                        break;
                                    }
                                    for l in 1..=i2 {
                                        let l1 = l + 1;
                                        let mut hv = h[l1];
                                        fprota(cos, sin, &mut hv, &mut q[(irot, l1)]);
                                        h[l1] = hv;
                                    }
                                }
                                for l in 1..=i2 {
                                    h[l] = h[l + 1];
                                }
                                h[i2 + 1] = 0.0;
                            }
                        }
                    }
                }
                if nk1x != kx1 {
                    for i in kx2..=nk1x {
                        let ii = i - kx1;
                        for j in 1..=nk1y {
                            for v in h.iter_mut().take(iband4 + 1).skip(1) {
                                *v = 0.0;
                            }
                            let mut j1 = 1usize;
                            for l in 1..=kx2 {
                                h[j1] = bx[(ii, l)] * pinv;
                                j1 += nk1y;
                            }
                            let mut zi = 0.0;
                            let jrot = (i - kx2) * nk1y + j;
                            for irot in jrot..=ncof {
                                let piv = h[1];
                                let i2 = iband3.min(ncof - irot);
                                if piv == 0.0 {
                                    if i2 == 0 {
                                        break;
                                    }
                                } else {
                                    let (cos, sin) = fpgivs(piv, &mut q[(irot, 1)]);
                                    fprota(cos, sin, &mut zi, &mut ff[irot]);
                                    if i2 == 0 {
                                        break;
                                    }
                                    for l in 1..=i2 {
                                        let l1 = l + 1;
                                        let mut hv = h[l1];
                                        fprota(cos, sin, &mut hv, &mut q[(irot, l1)]);
                                        h[l1] = hv;
                                    }
                                }
                                for l in 1..=i2 {
                                    h[l] = h[l + 1];
                                }
                                h[i2 + 1] = 0.0;
                            }
                        }
                    }
                }
                let mut dmax = 0.0_f64;
                for i in 1..=ncof {
                    if q[(i, 1)] > dmax {
                        dmax = q[(i, 1)];
                    }
                }
                let sigma = eps * dmax;
                let full_rank = (1..=ncof).all(|i| q[(i, 1)] > sigma);
                if full_rank {
                    let sol = fpback(&q, &ff, ncof, iband4);
                    c[1..=ncof].copy_from_slice(&sol[1..=ncof]);
                    rank = ncof;
                } else {
                    let (sol, _sq, rk) = fprank(&mut q, &mut ff, ncof, iband4, sigma);
                    c[1..=ncof].copy_from_slice(&sol[1..=ncof]);
                    rank = rk;
                }
                // the sum of squared residuals
                fp = 0.0;
                for num in 1..=nreg {
                    let num1 = num - 1;
                    let lx = num1 / nyy;
                    let ly = num1 - lx * nyy;
                    let jrot = lx * nk1y + ly;
                    let mut inn = index[num];
                    while inn != 0 {
                        let mut store = 0.0;
                        let mut i1 = jrot;
                        for i in 1..=kx1 {
                            let hxi = spx[(inn, i)];
                            let mut j1 = i1;
                            for j in 1..=ky1 {
                                j1 += 1;
                                store += hxi * spy[(inn, j)] * c[j1];
                            }
                            i1 += nk1y;
                        }
                        let r = w[inn] * (z[inn] - store);
                        fp += r * r;
                        inn = nummer[inn];
                    }
                }
                if !fp.is_finite() {
                    ier = 10;
                    exit = Exit::Return;
                    done = true;
                    break;
                }
                fpms = fp - s;
                if fpms.abs() <= acc {
                    exit = Exit::Done;
                    done = true;
                    break;
                }
                if iter == maxit {
                    ier = 3;
                    exit = Exit::Return;
                    done = true;
                    break;
                }
                if let Err(code) = it.step(fpms) {
                    ier = code;
                    exit = Exit::Return;
                    done = true;
                    break;
                }
            }
            if !done {
                ier = 3;
                exit = Exit::Return;
            }
        }
    }

    nk1x = nx - kx1;
    nk1y = ny - ky1;
    ncof = nk1x * nk1y;
    if exit == Exit::Done && ncof != rank {
        ier = -(rank as i32);
    }
    // label 830: undo an interchange of x and y
    if ichang >= 0 {
        let mut l1 = 1usize;
        for i in 1..=nk1x {
            let mut l2 = i;
            for _ in 1..=nk1y {
                f[l2] = c[l1];
                l1 += 1;
                l2 += nk1x;
            }
        }
        c[1..=ncof].copy_from_slice(&f[1..=ncof]);
        let n = nx.min(ny);
        for i in 1..=n {
            std::mem::swap(&mut tx[i], &mut ty[i]);
        }
        let n1 = n + 1;
        if nx < ny {
            tx[n1..=ny].copy_from_slice(&ty[n1..=ny]);
        } else if nx > ny {
            ty[n1..=nx].copy_from_slice(&tx[n1..=nx]);
        }
        std::mem::swap(&mut nx, &mut ny);
    }
    SurfitFit {
        tx: tx[1..=nx].to_vec(),
        ty: ty[1..=ny].to_vec(),
        c: c[1..=ncof].to_vec(),
        fp,
        ier,
        rank,
    }
}

/// `fporde`: sort the data points by panel; `index(num)` is the last point of panel `num`
/// and `nummer(i)` the previous point of the same panel (0 ends the chain).
#[allow(clippy::too_many_arguments)]
fn fporde(
    x: &[f64],
    y: &[f64],
    m: usize,
    kx: usize,
    ky: usize,
    tx: &[f64],
    nx: usize,
    ty: &[f64],
    ny: usize,
    nummer: &mut [usize],
    index: &mut [usize],
    nreg: usize,
) {
    let kx1 = kx + 1;
    let ky1 = ky + 1;
    let nk1x = nx - kx1;
    let nk1y = ny - ky1;
    let nyy = nk1y - ky;
    for v in index.iter_mut().take(nreg + 1).skip(1) {
        *v = 0;
    }
    for im in 1..=m {
        let xi = x[im];
        let yi = y[im];
        let mut l = kx1;
        let mut l1 = l + 1;
        while !(xi < tx[l1] || l == nk1x) {
            l = l1;
            l1 = l + 1;
        }
        let mut k = ky1;
        let mut k1 = k + 1;
        while !(yi < ty[k1] || k == nk1y) {
            k = k1;
            k1 = k + 1;
        }
        let num = (l - kx1) * nyy + k - ky;
        nummer[im] = index[num];
        index[num] = im;
    }
}

/// `fprank`: the minimum-norm least-squares solution of the upper-triangular banded system
/// `a c = f` (band width `m`, `n` rows) whose diagonal elements `<= tol` mark a rank
/// deficiency.  Returns `(c, sq, rank)` where `sq` is the contribution of the rank
/// deficiency to the residual.  `a` and `f` are overwritten.
fn fprank(a: &mut Mat, f: &mut [f64], n: usize, m: usize, tol: f64) -> (Vec<f64>, f64, usize) {
    let m1 = m - 1;
    let mut h = v1(m + 1);
    let mut nl = 0usize;
    let mut sq = 0.0_f64;
    // reduce the rows with a (numerically) zero diagonal element
    for i in 1..=n {
        if a[(i, 1)] > tol {
            continue;
        }
        nl += 1;
        if i == n {
            continue;
        }
        let mut yi = f[i];
        for j in 1..=m1 {
            h[j] = a[(i, j + 1)];
        }
        h[m] = 0.0;
        let i1 = i + 1;
        for ii in i1..=n {
            let i2 = (n - ii).min(m1);
            let piv = h[1];
            if piv == 0.0 {
                if i2 == 0 {
                    break;
                }
                for j in 1..=i2 {
                    h[j] = h[j + 1];
                }
            } else {
                let (cos, sin) = fpgivs(piv, &mut a[(ii, 1)]);
                fprota(cos, sin, &mut yi, &mut f[ii]);
                if i2 == 0 {
                    break;
                }
                for j in 1..=i2 {
                    let j1 = j + 1;
                    let mut hv = h[j1];
                    fprota(cos, sin, &mut hv, &mut a[(ii, j1)]);
                    h[j1] = hv;
                    h[j] = h[j1];
                }
            }
            h[i2 + 1] = 0.0;
        }
        sq += yi * yi;
    }
    let rank = n - nl;
    let mut aa = Mat::zeros(n.max(1), m);
    let mut ffv = v1(n.max(1));
    // the transpose of the remaining upper triangle
    let mut ii = 0usize;
    for i in 1..=n {
        if a[(i, 1)] <= tol {
            continue;
        }
        ii += 1;
        ffv[ii] = f[i];
        aa[(ii, 1)] = a[(i, 1)];
        let mut jj = ii;
        let mut kk = 1usize;
        let mut j = i;
        let j1 = (j - 1).min(m1);
        for k in 1..=j1 {
            j -= 1;
            if a[(j, 1)] <= tol {
                continue;
            }
            kk += 1;
            jj -= 1;
            aa[(jj, kk)] = a[(j, k + 1)];
        }
    }
    // reduce the lower triangle (aa) to upper triangular form
    let mut ii = 0usize;
    for i in 1..=n {
        ii += 1;
        if a[(i, 1)] > tol {
            continue;
        }
        ii -= 1;
        if ii == 0 {
            continue;
        }
        let mut jj = 1usize;
        let mut j = i;
        let j1 = (j - 1).min(m1);
        for k in 1..=j1 {
            j -= 1;
            if a[(j, 1)] <= tol {
                continue;
            }
            h[jj] = a[(j, k + 1)];
            jj += 1;
        }
        for kk in jj..=m {
            h[kk] = 0.0;
        }
        let mut jj = ii;
        let mut j3 = 1usize;
        for _ in 1..=ii {
            let j1 = (jj - 1).min(m1);
            let piv = h[1];
            if piv != 0.0 {
                let (cos, sin) = fpgivs(piv, &mut aa[(jj, 1)]);
                if j1 == 0 {
                    break;
                }
                let mut kk = jj;
                for j2 in 1..=j1 {
                    j3 = j2 + 1;
                    kk -= 1;
                    let mut hv = h[j3];
                    fprota(cos, sin, &mut hv, &mut aa[(kk, j3)]);
                    h[j3] = hv;
                    h[j2] = h[j3];
                }
            } else {
                if j1 == 0 {
                    break;
                }
                for j2 in 1..=j1 {
                    j3 = j2 + 1;
                    h[j2] = h[j3];
                }
            }
            jj -= 1;
            h[j3] = 0.0;
        }
    }
    // solve (aa)' (aa) ... : backward then forward substitution
    if rank >= 1 {
        ffv[rank] /= aa[(rank, 1)];
        let mut i = rank - 1;
        if i != 0 {
            for j in 2..=rank {
                let mut store = ffv[i];
                let i1 = (j - 1).min(m1);
                let mut k = i;
                for iic in 1..=i1 {
                    k += 1;
                    store -= ffv[k] * aa[(i, iic + 1)];
                }
                ffv[i] = store / aa[(i, 1)];
                i -= 1;
            }
        }
        ffv[1] /= aa[(1, 1)];
        if rank != 1 {
            for j in 2..=rank {
                let mut store = ffv[j];
                let i1 = (j - 1).min(m1);
                let mut k = j;
                for iic in 1..=i1 {
                    k -= 1;
                    store -= ffv[k] * aa[(k, iic + 1)];
                }
                ffv[j] = store / aa[(j, 1)];
            }
        }
    }
    // premultiply f by the transpose of a
    let mut c = v1(n);
    let mut k = 0usize;
    for i in 1..=n {
        let mut store = 0.0;
        if a[(i, 1)] > tol {
            k += 1;
        }
        let j1 = i.min(m);
        let mut kk = k;
        let mut ij = i + 1;
        for j in 1..=j1 {
            ij -= 1;
            if a[(ij, 1)] <= tol {
                continue;
            }
            store += a[(ij, j)] * ffv[kk];
            kk -= 1;
        }
        c[i] = store;
    }
    // add the contribution of the rank deficiency to the sum of squared residuals
    let mut stor3 = 0.0_f64;
    for i in 1..=n {
        if a[(i, 1)] > tol {
            continue;
        }
        let mut store = f[i];
        let i1 = (n - i).min(m1);
        for j in 1..=i1 {
            let ij = i + j;
            store -= c[ij] * a[(i, j + 1)];
        }
        let stor1 = a[(i, 1)] * c[i];
        stor3 += stor1 * (stor1 - store - store);
    }
    sq += stor3;
    (c, sq, rank)
}
