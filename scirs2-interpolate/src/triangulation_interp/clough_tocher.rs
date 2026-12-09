// THIRD-PARTY NOTICE
//
// The Clough-Tocher element of this file and its gradient estimation
// (`estimate_gradients_2d_global`) follow the implementation in the SciPy
// 1.17.0 source tree (`scipy/interpolate/_interpnd.pyx`: the same element
// construction, the same sweep order, stopping rule and defaults of the
// gradient iteration), so that the values agree with
// `scipy.interpolate.CloughTocher2DInterpolator` to rounding.  The material
// taken over from that implementation is used under SciPy's licence,
// reproduced here as its conditions require:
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

//! The Clough-Tocher C1 interpolant on a 2-D triangulation, as in
//! `scipy.interpolate.CloughTocher2DInterpolator`.
//!
//! **Element.**  Every triangle is split at its centroid `Q` into three sub-triangles and a
//! cubic is defined on each, written in Bernstein-Bezier form (19 coefficients on the macro
//! triangle).  The coefficients are determined by
//!
//! * the values `f_i` and gradients `g_i` at the three vertices (the 9 coefficients at the
//!   vertices and next to them on the edges, and the 3 next to the vertices on the spokes
//!   `P_i Q`),
//! * the cross-boundary derivative along each macro edge being *linear*, in a transversal
//!   direction `d`: for an edge shared with a neighbour triangle `d` is the vector joining the two
//!   vertices opposite to the edge (so that both sides use the same function and the interpolant
//!   is C1 across the edge); for a hull edge `d` is the vector from the edge midpoint to the
//!   opposite vertex,
//! * C1 continuity across the three spokes `P_i Q`, which fixes the remaining coefficients in
//!   closed form: with `m_k` the inner coefficient of the sub-triangle opposite vertex `k`
//!   and `n_i = f_i + g_i . (Q - P_i) / 3`, the spoke coefficient next to `Q` is
//!   `s_i = (m_j + m_k + n_i) / 3` and the value at `Q` is `(s_1 + s_2 + s_3) / 3`.
//!
//! This is the element of SciPy (the Rust code reproduces SciPy's values to rounding); for exact
//! gradients of a quadratic it reproduces the quadratic exactly.
//!
//! **Gradients.**  `estimate_gradients_2d_global` is SciPy's global curvature-minimising
//! iteration: Gauss-Seidel sweeps over the vertices (in index order, starting from zero
//! gradients) solving at each vertex the 2x2 system built from its triangulation neighbours,
//! stopping when the largest change of a gradient component in a sweep is below `tol`
//! (absolute) or after `maxiter` sweeps.

use super::delaunay_nd::DelaunayNd;
use crate::error::{InterpolateError, InterpolateResult};

/// Default tolerance of the gradient iteration (SciPy: `tol=1e-6`).
pub(crate) const DEFAULT_TOL: f64 = 1e-6;
/// Default maximum number of sweeps (SciPy: `maxiter=400`).
pub(crate) const DEFAULT_MAXITER: usize = 400;

/// Result of the gradient estimation.
pub(crate) struct GradientEstimate {
    pub gradients: Vec<[f64; 2]>,
    pub sweeps: usize,
}

/// Neighbours of every vertex in the triangulation (sorted, without duplicates).
pub(crate) fn vertex_neighbors(tri: &DelaunayNd) -> Vec<Vec<usize>> {
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); tri.n_points()];
    for s in 0..tri.n_simplices() {
        let vs = tri.simplex(s);
        for &a in vs {
            for &b in vs {
                if a != b {
                    nb[a].push(b);
                }
            }
        }
    }
    for list in &mut nb {
        list.sort_unstable();
        list.dedup();
    }
    nb
}

/// SciPy's `estimate_gradients_2d_global` for one set of values.
pub(crate) fn estimate_gradients(
    tri: &DelaunayNd,
    values: &[f64],
    tol: f64,
    maxiter: usize,
) -> InterpolateResult<GradientEstimate> {
    let n = tri.n_points();
    if values.iter().any(|v| !v.is_finite()) {
        // The estimator couples all vertices of a connected triangulation, so a NaN or infinite
        // datum makes every gradient (and hence every value inside the hull) NaN, as in SciPy.
        return Ok(GradientEstimate {
            gradients: vec![[f64::NAN; 2]; n],
            sweeps: 0,
        });
    }
    let neighbors = vertex_neighbors(tri);
    let mut grad = vec![[0.0_f64; 2]; n];
    for sweep in 1..=maxiter {
        let mut err = 0.0_f64;
        for ip in 0..n {
            if neighbors[ip].is_empty() {
                continue; // not a vertex of the triangulation (a duplicated point)
            }
            let pi = tri.point(ip);
            let mut q = [0.0_f64; 4];
            let mut s = [0.0_f64; 2];
            for &jp in &neighbors[ip] {
                let pj = tri.point(jp);
                let ex = pj[0] - pi[0];
                let ey = pj[1] - pi[1];
                let l = (ex * ex + ey * ey).sqrt();
                let l3 = l * l * l;
                let f1 = values[ip];
                let f2 = values[jp];
                let df2 = -ex * grad[jp][0] - ey * grad[jp][1];
                q[0] += 4.0 * ex * ex / l3;
                q[1] += 4.0 * ex * ey / l3;
                q[3] += 4.0 * ey * ey / l3;
                s[0] += (6.0 * (f1 - f2) - 2.0 * df2) * ex / l3;
                s[1] += (6.0 * (f1 - f2) - 2.0 * df2) * ey / l3;
            }
            q[2] = q[1];
            let det = q[0] * q[3] - q[1] * q[2];
            let r0 = (q[3] * s[0] - q[1] * s[1]) / det;
            let r1 = (-q[2] * s[0] + q[0] * s[1]) / det;
            // change of the gradient, relative to its size where that exceeds 1 (SciPy:
            // `change /= max(1, max(|r0|, |r1|))`)
            let change = (grad[ip][0] + r0).abs().max((grad[ip][1] + r1).abs())
                / 1.0_f64.max(r0.abs().max(r1.abs()));
            grad[ip] = [-r0, -r1];
            if change.is_nan() {
                err = f64::NAN;
            } else if !err.is_nan() {
                err = err.max(change);
            }
        }
        if err < tol {
            return Ok(GradientEstimate {
                gradients: grad,
                sweeps: sweep,
            });
        }
        if err.is_nan() {
            return Err(InterpolateError::ComputationError(
                "Clough-Tocher gradient estimation produced non-finite values (NaN or infinite \
                 data values)"
                    .to_string(),
            ));
        }
    }
    Err(InterpolateError::convergence_failure(
        "Clough-Tocher gradient estimation",
        maxiter,
    ))
}

#[inline]
fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn sub(a: &[f64], b: &[f64]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// The Clough-Tocher cubic of triangle `s` at the point with barycentric coordinates `lam`
/// (with respect to the vertex order of `tri.simplex(s)`).
pub(crate) fn evaluate_in_triangle(
    tri: &DelaunayNd,
    s: usize,
    lam: &[f64],
    values: &[f64],
    grads: &[[f64; 2]],
) -> f64 {
    let vs = tri.simplex(s);
    let pts: [&[f64]; 3] = [tri.point(vs[0]), tri.point(vs[1]), tri.point(vs[2])];
    let f = [values[vs[0]], values[vs[1]], values[vs[2]]];
    let g = [grads[vs[0]], grads[vs[1]], grads[vs[2]]];
    let q = [
        (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0,
        (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0,
    ];

    // value / gradient coefficients next to the vertices on the spokes
    let near = |i: usize| f[i] + dot(g[i], sub(&q, pts[i])) / 3.0;
    let near_c = [near(0), near(1), near(2)];

    // inner coefficient of the sub-triangle opposite each vertex
    let mut m = [0.0_f64; 3];
    for k in 0..3 {
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let e = sub(pts[j], pts[i]);
        let mid = [0.5 * (pts[i][0] + pts[j][0]), 0.5 * (pts[i][1] + pts[j][1])];
        let qm = [q[0] - mid[0], q[1] - mid[1]];
        // transversal direction of the linear cross-boundary derivative
        let d = match tri.neighbor(s, k) {
            None => sub(pts[k], &mid),
            Some(nb) => {
                let other = tri
                    .simplex(nb)
                    .iter()
                    .copied()
                    .find(|v| !vs.contains(v))
                    .unwrap_or(vs[k]);
                sub(tri.point(other), pts[k])
            }
        };
        // d = alpha * (Q - M) + tau * e
        let det = qm[0] * e[1] - qm[1] * e[0];
        let alpha = (d[0] * e[1] - d[1] * e[0]) / det;
        let tau = (qm[0] * d[1] - qm[1] * d[0]) / det;
        let gsum = [g[i][0] + g[j][0], g[i][1] + g[j][1]];
        let q1 = dot(gsum, d) / 2.0;
        let c210 = f[i] + dot(g[i], e) / 3.0;
        let c120 = f[j] - dot(g[j], e) / 3.0;
        let da = -0.5 * alpha - tau;
        let db = -0.5 * alpha + tau;
        m[k] = (q1 / 3.0 - da * c210 - db * c120) / alpha;
    }
    let sc = [
        (m[1] + m[2] + near_c[0]) / 3.0,
        (m[2] + m[0] + near_c[1]) / 3.0,
        (m[0] + m[1] + near_c[2]) / 3.0,
    ];
    let z = (sc[0] + sc[1] + sc[2]) / 3.0;

    // the sub-triangle (P_i, P_j, Q) opposite the vertex with the smallest coordinate
    let mut kk = 0;
    if lam[1] < lam[kk] {
        kk = 1;
    }
    if lam[2] < lam[kk] {
        kk = 2;
    }
    let i = (kk + 1) % 3;
    let j = (kk + 2) % 3;
    let e = sub(pts[j], pts[i]);
    // Bernstein-Bezier coefficients c[a][b][c] of the cubic, a + b + c = 3, indexed by the
    // exponents of the sub-triangle coordinates (P_i, P_j, Q)
    let coef_300 = f[i];
    let coef_030 = f[j];
    let coef_210 = f[i] + dot(g[i], e) / 3.0;
    let coef_120 = f[j] - dot(g[j], e) / 3.0;
    let coef_201 = near_c[i];
    let coef_021 = near_c[j];
    let coef_111 = m[kk];
    let coef_102 = sc[i];
    let coef_012 = sc[j];
    let coef_003 = z;
    let a = lam[i] - lam[kk];
    let b = lam[j] - lam[kk];
    let c = 3.0 * lam[kk];
    a * a * a * coef_300
        + b * b * b * coef_030
        + c * c * c * coef_003
        + 3.0 * a * a * b * coef_210
        + 3.0 * a * b * b * coef_120
        + 3.0 * a * a * c * coef_201
        + 3.0 * b * b * c * coef_021
        + 3.0 * a * c * c * coef_102
        + 3.0 * b * c * c * coef_012
        + 6.0 * a * b * c * coef_111
}
