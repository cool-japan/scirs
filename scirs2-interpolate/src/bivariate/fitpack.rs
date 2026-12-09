// THIRD-PARTY NOTICE
//
// This file is a translation into Rust of the FITPACK routines `fpbspl`,
// `fpgivs`, `fprota`, `fpback`, `fpdisc`, `fprati` and `fpknot`.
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

//! Low-level FITPACK routines shared by the bivariate fits (a line-by-line port of
//! `fpbspl`, `fpgivs`, `fprota`, `fpback`, `fpdisc`, `fprati` and `fpknot` from P. Dierckx's
//! FITPACK as shipped with SciPy 1.17.0).
//!
//! The fitting routines (`regrid`, `surfit`) make discrete decisions (which knot interval
//! receives the next knot, whether a column of the observation matrix is numerically zero)
//! from floating-point comparisons, so they are ported with FITPACK's own arithmetic, in
//! FITPACK's order.  To keep the translation verifiable every array in this module and in
//! `regrid.rs` / `surfit.rs` is **1-based**: element 0 of a vector is unused and a matrix
//! is addressed as `m[(i, j)]` with `i, j >= 1`, exactly like the Fortran source.

#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]

use std::ops::{Index, IndexMut};

/// A dense matrix with 1-based `(row, column)` indexing (row-major storage).
#[derive(Debug, Clone)]
pub(crate) struct Mat {
    cols: usize,
    data: Vec<f64>,
}

impl Mat {
    /// A `rows x cols` matrix of zeros.
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            cols,
            data: vec![0.0; rows.max(1) * cols.max(1)],
        }
    }

    /// Number of columns.
    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    /// Row `i` (1-based) as a slice of `cols` values (column `j` at position `j - 1`).
    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.data[(i - 1) * self.cols..i * self.cols]
    }

    /// Set every entry to zero.
    pub(crate) fn clear(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 0.0);
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = f64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[(i - 1) * self.cols + (j - 1)]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[(i - 1) * self.cols + (j - 1)]
    }
}

/// A 1-based vector of `n` zeros (element 0 unused).
pub(crate) fn v1(n: usize) -> Vec<f64> {
    vec![0.0; n + 1]
}

/// `fpbspl`: the `k + 1` B-splines of degree `k` that are non-zero at `x`, where
/// `t(l) <= x < t(l+1)` (1-based knots `t`).  Returns `h` with `h[1..=k+1]` =
/// `B_{l-k}(x) .. B_l(x)` (1-based basis indices).  Equal knots contribute zero instead of
/// a division by zero.
pub(crate) fn fpbspl(t: &[f64], k: usize, x: f64, l: usize) -> [f64; 8] {
    let mut h = [0.0_f64; 8];
    let mut hh = [0.0_f64; 8];
    h[1] = 1.0;
    for j in 1..=k {
        hh[1..=j].copy_from_slice(&h[1..=j]);
        h[1] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li] == t[lj] {
                h[i + 1] = 0.0;
                continue;
            }
            let f = hh[i] / (t[li] - t[lj]);
            h[i] += f * (t[li] - x);
            h[i + 1] = f * (x - t[lj]);
        }
    }
    h
}

/// `fpgivs`: the Givens rotation that annihilates `piv` against `ww`; `ww` is replaced by
/// the rotated diagonal element.  Returns `(cos, sin)`.
#[inline]
pub(crate) fn fpgivs(piv: f64, ww: &mut f64) -> (f64, f64) {
    let store = piv.abs();
    let dd = if store >= *ww {
        store * (1.0 + (*ww / piv) * (*ww / piv)).sqrt()
    } else {
        *ww * (1.0 + (piv / *ww) * (piv / *ww)).sqrt()
    };
    let cos = *ww / dd;
    let sin = piv / dd;
    *ww = dd;
    (cos, sin)
}

/// `fprota`: apply the rotation `(cos, sin)` to the pair `(a, b)`.
#[inline]
pub(crate) fn fprota(cos: f64, sin: f64, a: &mut f64, b: &mut f64) {
    let stor1 = *a;
    let stor2 = *b;
    *b = cos * stor2 + sin * stor1;
    *a = cos * stor1 - sin * stor2;
}

/// `fpback`: solve the upper-triangular banded system `A c = z` (band width `k`, rows
/// `1..=n` of `a`).  `z` and the result are 1-based.
pub(crate) fn fpback(a: &Mat, z: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut c = v1(n);
    if n == 0 {
        return c;
    }
    let k1 = k - 1;
    c[n] = z[n] / a[(n, 1)];
    let mut i = n - 1;
    if i == 0 {
        return c;
    }
    for j in 2..=n {
        let mut store = z[i];
        let i1 = if j <= k1 { j - 1 } else { k1 };
        let mut m = i;
        for l in 1..=i1 {
            m += 1;
            store -= c[m] * a[(i, l + 1)];
        }
        c[i] = store / a[(i, 1)];
        i -= 1;
    }
    c
}

/// `fpdisc`: the discontinuity jumps of the `k`-th derivative of the B-splines of degree
/// `k = k2 - 2` at the interior knots of `t` (1-based, `n` knots), scaled as in FITPACK.
/// Row `l - k1` of the result (`l = k2 ..= n - k1`) holds the `k2` jumps at knot `t(l)`.
pub(crate) fn fpdisc(t: &[f64], n: usize, k2: usize) -> Mat {
    let k1 = k2 - 1;
    let k = k1 - 1;
    let nk1 = n - k1;
    let nrint = nk1 - k;
    let an = nrint as f64;
    let fac = an / (t[nk1 + 1] - t[k1]);
    let mut b = Mat::zeros(n.max(1), k2);
    let mut h = [0.0_f64; 13];
    for l in k2..=nk1 {
        let lmk = l - k1;
        for j in 1..=k1 {
            let ik = j + k1;
            let lj = l + j;
            let lk = lj - k2;
            h[j] = t[l] - t[lk];
            h[ik] = t[l] - t[lj];
        }
        let mut lp = lmk;
        for j in 1..=k2 {
            let mut jk = j;
            let mut prod = h[j];
            for _ in 1..=k {
                jk += 1;
                prod = prod * h[jk] * fac;
            }
            let lk = lp + k1;
            b[(lmk, j)] = (t[lk] - t[lp]) / prod;
            lp += 1;
        }
    }
    b
}

/// `fprati`: the zero of the rational interpolant `r(p) = (u p + v) / (p + w)` through
/// `(p1, f1)`, `(p2, f2)`, `(p3, f3)` (`p3 <= 0` stands for infinity); afterwards the bracket
/// `(p1, f1) .. (p3, f3)` is narrowed with `(p2, f2)`.
pub(crate) fn fprati(
    p1: &mut f64,
    f1: &mut f64,
    p2: f64,
    f2: f64,
    p3: &mut f64,
    f3: &mut f64,
) -> f64 {
    let p = if *p3 > 0.0 {
        let h1 = *f1 * (f2 - *f3);
        let h2 = f2 * (*f3 - *f1);
        let h3 = *f3 * (*f1 - f2);
        -(*p1 * p2 * h3 + p2 * *p3 * h1 + *p3 * *p1 * h2) / (*p1 * h1 + p2 * h2 + *p3 * h3)
    } else {
        (*p1 * (*f1 - *f3) * f2 - p2 * (f2 - *f3) * *f1) / ((*f1 - f2) * *f3)
    };
    if f2 < 0.0 {
        *p3 = p2;
        *f3 = f2;
    } else {
        *p1 = p2;
        *f1 = f2;
    }
    p
}

/// `fpknot`: insert a new knot into the interval with the largest residual sum `fpint`
/// among those that still contain data points (`nrdata` > 0); the knot is the data point in
/// the middle of that interval.  `x` (1-based, `m` points), `t`, `fpint`, `nrdata` are
/// 1-based; `n` and `nrint` are incremented.
pub(crate) fn fpknot(
    x: &[f64],
    t: &mut [f64],
    n: &mut usize,
    fpint: &mut [f64],
    nrdata: &mut [usize],
    nrint: &mut usize,
    istart: usize,
) {
    let k = (*n - *nrint - 1) / 2;
    let mut fpmax = 0.0_f64;
    let mut jbegin = istart;
    let mut found = false;
    let mut number = 0usize;
    let mut maxpt = 0usize;
    let mut maxbeg = 0usize;
    for j in 1..=*nrint {
        let jpoint = nrdata[j];
        // FITPACK: if (fpmax >= fpint(j) .or. jpoint == 0) skip
        let skip = fpmax >= fpint[j] || jpoint == 0;
        if !skip {
            found = true;
            fpmax = fpint[j];
            number = j;
            maxpt = jpoint;
            maxbeg = jbegin;
        }
        jbegin = jbegin + jpoint + 1;
    }
    if found {
        let ihalf = maxpt / 2 + 1;
        let nrx = maxbeg + ihalf;
        let next = number + 1;
        if next <= *nrint {
            for j in next..=*nrint {
                let jj = next + *nrint - j;
                fpint[jj + 1] = fpint[jj];
                nrdata[jj + 1] = nrdata[jj];
                let jk = jj + k;
                t[jk + 1] = t[jk];
            }
        }
        nrdata[number] = ihalf - 1;
        nrdata[next] = maxpt - ihalf;
        let am = maxpt as f64;
        let an = nrdata[number] as f64;
        fpint[number] = fpmax * an / am;
        let an = nrdata[next] as f64;
        fpint[next] = fpmax * an / am;
        let jk = next + k;
        t[jk] = x[nrx];
    }
    *n += 1;
    *nrint += 1;
}

/// The p-iteration bookkeeping shared by `fpregr` and `fpsurf` (FITPACK labels 300-350 /
/// 450-770): given the residual `fpms = fp - s` of the spline for the current `p`, update the
/// bracket and return the next `p`, or `Err(2)` when the iteration found a theoretically
/// impossible configuration (FITPACK `ier = 2`).
#[derive(Debug, Clone)]
pub(crate) struct PIteration {
    pub(crate) p: f64,
    p1: f64,
    f1: f64,
    p3: f64,
    f3: f64,
    ich1: bool,
    ich3: bool,
    acc: f64,
}

impl PIteration {
    /// Start with `p`, `f1 = fp0 - s` (at p = 0) and `f3 = fpms` (at p = infinity).
    pub(crate) fn new(p: f64, f1: f64, f3: f64, acc: f64) -> Self {
        Self {
            p,
            p1: 0.0,
            f1,
            p3: -1.0,
            f3,
            ich1: false,
            ich3: false,
            acc,
        }
    }

    /// One step (FITPACK: after `fpms = fp - s` was found not to satisfy the tolerance).
    pub(crate) fn step(&mut self, fpms: f64) -> Result<(), i32> {
        const CON1: f64 = 0.1;
        const CON9: f64 = 0.9;
        const CON4: f64 = 0.04;
        let p2 = self.p;
        let f2 = fpms;
        if !self.ich3 {
            if (f2 - self.f3) > self.acc {
                if f2 < 0.0 {
                    self.ich3 = true;
                }
            } else {
                // our initial choice of p is too large
                self.p3 = p2;
                self.f3 = f2;
                self.p *= CON4;
                if self.p <= self.p1 {
                    self.p = self.p1 * CON9 + p2 * CON1;
                }
                return Ok(());
            }
        }
        if !self.ich1 {
            if (self.f1 - f2) > self.acc {
                if f2 > 0.0 {
                    self.ich1 = true;
                }
            } else {
                // our initial choice of p is too small
                self.p1 = p2;
                self.f1 = f2;
                self.p /= CON4;
                if self.p3 < 0.0 {
                    return Ok(());
                }
                if self.p >= self.p3 {
                    self.p = p2 * CON1 + self.p3 * CON9;
                }
                return Ok(());
            }
        }
        // test whether the iteration process proceeds as theoretically expected
        if f2 >= self.f1 || f2 <= self.f3 {
            return Err(2);
        }
        self.p = fprati(
            &mut self.p1,
            &mut self.f1,
            p2,
            f2,
            &mut self.p3,
            &mut self.f3,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fpbspl_partition_of_unity_and_repeated_knots() {
        // 1-based knots 0,0,0,0,1,2,2,3,3,3,3 (cubic, a double interior knot)
        let t = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0];
        for &(x, l) in &[(0.0, 4usize), (0.5, 4), (1.5, 5), (2.0, 7), (2.9, 7)] {
            let h = fpbspl(&t, 3, x, l);
            let sum: f64 = h[1..=4].iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "x={x}: sum={sum}");
            assert!(h[1..=4].iter().all(|v| v.is_finite() && *v >= -1e-15));
        }
    }

    #[test]
    fn fpback_solves_banded_triangular_system() {
        // A = [[2, 1, 0], [0, 4, 2], [0, 0, 5]] in band storage (band width 2)
        let mut a = Mat::zeros(3, 2);
        a[(1, 1)] = 2.0;
        a[(1, 2)] = 1.0;
        a[(2, 1)] = 4.0;
        a[(2, 2)] = 2.0;
        a[(3, 1)] = 5.0;
        let z = [0.0, 4.0, 10.0, 10.0];
        let c = fpback(&a, &z, 3, 2);
        // c3 = 2, c2 = (10 - 4)/4 = 1.5, c1 = (4 - 1.5)/2 = 1.25
        assert_eq!(&c[1..], &[1.25, 1.5, 2.0]);
    }

    #[test]
    fn givens_rotation_annihilates_the_pivot() {
        let mut ww = 3.0;
        let (cos, sin) = fpgivs(4.0, &mut ww);
        assert!((ww - 5.0).abs() < 1e-15);
        let mut a = 4.0;
        let mut b = 3.0;
        fprota(cos, sin, &mut a, &mut b);
        assert!(a.abs() < 1e-15 && (b - 5.0).abs() < 1e-15);
    }
}
