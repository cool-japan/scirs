//! Exact Sibson natural-neighbour coordinates in 2-D.
//!
//! For a query `q` inside the convex hull of the data, insert `q` into the Delaunay
//! triangulation (Bowyer-Watson: the *cavity* is the connected set of triangles whose
//! circumcircle contains `q`).  The natural neighbours of `q` are the vertices of the cavity
//! boundary and the Voronoi cell `C_q` of `q` in the augmented set is the polygon of the
//! circumcentres of the new triangles `(edge, q)`.  The Sibson coordinate of neighbour `i` is
//! the fraction of the area of `C_q` that was taken from the old Voronoi cell of `i`:
//!
//! `w_i = area(C_q ∩ V_i) / area(C_q)`, with `C_q ∩ V_i = C_q` clipped by the half-planes
//! `|x - p_i| <= |x - p_j|` for all other natural neighbours `j` (only natural neighbours can
//! own part of `C_q`).
//!
//! The coordinates are non-negative, sum to one, reproduce linear functions exactly
//! (`sum w_i p_i = q`) and are continuous.  On the boundary of the hull the cell is unbounded:
//! within `1e-9` (barycentric) of a hull edge the coordinates of that edge's two end points are
//! used (the limit of the Sibson coordinates there is linear interpolation along the edge).

use crate::error::{InterpolateError, InterpolateResult};
use crate::triangulation_interp::delaunay_nd::DelaunayNd;
use std::collections::HashMap;

/// Result of a Sibson evaluation.
pub(crate) enum Sibson {
    /// `(data index, weight)` pairs summing to one
    Weights(Vec<(usize, f64)>),
    /// the query is outside the convex hull (or not finite)
    Outside,
}

fn orient(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// True if `q` is strictly inside the circumcircle of the counter-clockwise triangle `abc`.
fn in_circle(a: &[f64], b: &[f64], c: &[f64], q: &[f64]) -> bool {
    let (ax, ay) = (a[0] - q[0], a[1] - q[1]);
    let (bx, by) = (b[0] - q[0], b[1] - q[1]);
    let (cx, cy) = (c[0] - q[0], c[1] - q[1]);
    let det = (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay)
        + (cx * cx + cy * cy) * (ax * by - bx * ay);
    let magnitude = (ax * ax + ay * ay) * (bx * cy - cx * by).abs()
        + (bx * bx + by * by) * (ax * cy - cx * ay).abs()
        + (cx * cx + cy * cy) * (ax * by - bx * ay).abs();
    det > 1e-14 * magnitude
}

/// Circumcentre of the triangle `abc` (coordinates relative to the origin).
fn circumcenter(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let bx = b[0] - a[0];
    let by = b[1] - a[1];
    let cx = c[0] - a[0];
    let cy = c[1] - a[1];
    let d = 2.0 * (bx * cy - by * cx);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    Some([
        a[0] + (cy * b2 - by * c2) / d,
        a[1] + (bx * c2 - cx * b2) / d,
    ])
}

/// Sutherland-Hodgman clip of a convex polygon by `{x : n . x <= h}`.
fn clip(poly: &[[f64; 2]], n: [f64; 2], h: f64) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let m = poly.len();
    for i in 0..m {
        let cur = poly[i];
        let nxt = poly[(i + 1) % m];
        let dc = n[0] * cur[0] + n[1] * cur[1] - h;
        let dn = n[0] * nxt[0] + n[1] * nxt[1] - h;
        if dc <= 0.0 {
            out.push(cur);
        }
        if (dc < 0.0 && dn > 0.0) || (dc > 0.0 && dn < 0.0) {
            let t = dc / (dc - dn);
            out.push([
                cur[0] + t * (nxt[0] - cur[0]),
                cur[1] + t * (nxt[1] - cur[1]),
            ]);
        }
    }
    out
}

fn polygon_area(poly: &[[f64; 2]]) -> f64 {
    let m = poly.len();
    let mut a = 0.0;
    for i in 0..m {
        let p = poly[i];
        let q = poly[(i + 1) % m];
        a += p[0] * q[1] - p[1] * q[0];
    }
    0.5 * a
}

/// Sibson coordinates of `q` with respect to the data triangulated by `tri`.
pub(crate) fn coordinates(tri: &DelaunayNd, q: &[f64; 2]) -> InterpolateResult<Sibson> {
    let mut start = 0;
    let Some((s0, bary)) = tri.find_simplex(q, &mut start) else {
        return Ok(Sibson::Outside);
    };
    let vs0 = tri.simplex(s0);
    // coincident with a data point
    for &v in vs0 {
        let p = tri.point(v);
        if p[0] == q[0] && p[1] == q[1] {
            return Ok(Sibson::Weights(vec![(v, 1.0)]));
        }
    }
    // on a hull edge: linear along the edge
    for k in 0..3 {
        if tri.neighbor(s0, k).is_none() && bary[k].abs() <= 1e-9 {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            let (wi, wj) = (bary[i], bary[j]);
            let total = wi + wj;
            return Ok(Sibson::Weights(vec![
                (vs0[i], wi / total),
                (vs0[j], wj / total),
            ]));
        }
    }

    // cavity by flood fill from the containing triangle
    let ccw = |s: usize| -> [usize; 3] {
        let v = tri.simplex(s);
        if orient(tri.point(v[0]), tri.point(v[1]), tri.point(v[2])) >= 0.0 {
            [v[0], v[1], v[2]]
        } else {
            [v[0], v[2], v[1]]
        }
    };
    let mut in_cavity: HashMap<usize, bool> = HashMap::new();
    in_cavity.insert(s0, true);
    let mut stack = vec![s0];
    let mut cavity = vec![s0];
    while let Some(s) = stack.pop() {
        for k in 0..3 {
            if let Some(nb) = tri.neighbor(s, k) {
                if in_cavity.contains_key(&nb) {
                    continue;
                }
                let t = ccw(nb);
                let inside = in_circle(tri.point(t[0]), tri.point(t[1]), tri.point(t[2]), q);
                in_cavity.insert(nb, inside);
                if inside {
                    cavity.push(nb);
                    stack.push(nb);
                }
            }
        }
    }
    // boundary edges, directed counter-clockwise around the cavity
    let mut next_of: HashMap<usize, usize> = HashMap::new();
    for &s in &cavity {
        let t = ccw(s);
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            // the neighbour across edge (a, b) is the one opposite the third vertex
            let c = t[(e + 2) % 3];
            let pos = tri.simplex(s).iter().position(|&v| v == c).unwrap_or(0);
            let across = tri.neighbor(s, pos);
            let shared = matches!(across, Some(nb) if in_cavity.get(&nb) == Some(&true));
            if !shared && next_of.insert(a, b).is_some() {
                return Err(InterpolateError::ComputationError(
                    "natural neighbour cavity is not a simple polygon (degenerate input)"
                        .to_string(),
                ));
            }
        }
    }
    // order the boundary loop
    let first = *next_of.keys().min().ok_or_else(|| {
        InterpolateError::ComputationError("empty natural neighbour cavity".to_string())
    })?;
    let mut loop_v = vec![first];
    let mut cur = next_of[&first];
    while cur != first {
        loop_v.push(cur);
        cur = *next_of.get(&cur).ok_or_else(|| {
            InterpolateError::ComputationError("natural neighbour cavity is not closed".to_string())
        })?;
        if loop_v.len() > next_of.len() {
            return Err(InterpolateError::ComputationError(
                "natural neighbour cavity loop does not close".to_string(),
            ));
        }
    }
    let m = loop_v.len();
    if m < 3 || m != next_of.len() {
        return Err(InterpolateError::ComputationError(
            "natural neighbour cavity is not a single closed polygon".to_string(),
        ));
    }

    // coordinates relative to q; Voronoi cell of q = polygon of circumcentres of (a_k, a_{k+1}, q)
    let rel = |v: usize| -> [f64; 2] {
        let p = tri.point(v);
        [p[0] - q[0], p[1] - q[1]]
    };
    let mut cell: Vec<[f64; 2]> = Vec::with_capacity(m);
    for k in 0..m {
        let a = rel(loop_v[k]);
        let b = rel(loop_v[(k + 1) % m]);
        let c = circumcenter(a, b, [0.0, 0.0]).ok_or_else(|| {
            InterpolateError::ComputationError(
                "degenerate natural neighbour triangle (query on a Delaunay edge of a hull \
                 vertex)"
                    .to_string(),
            )
        })?;
        cell.push(c);
    }
    let mut areas = vec![0.0; m];
    let mut total = 0.0;
    for i in 0..m {
        let pi = rel(loop_v[i]);
        let mut poly = cell.clone();
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for j in 0..m {
            if i == j {
                continue;
            }
            let pj = rel(loop_v[j]);
            // |x - pi|^2 <= |x - pj|^2  <=>  (pj - pi) . x <= (|pj|^2 - |pi|^2) / 2
            let n = [pj[0] - pi[0], pj[1] - pi[1]];
            let h = 0.5 * ((pj[0] * pj[0] + pj[1] * pj[1]) - (pi[0] * pi[0] + pi[1] * pi[1]));
            poly = clip(&poly, n, h);
            if poly.is_empty() {
                break;
            }
        }
        let area = if poly.len() >= 3 {
            polygon_area(&poly).abs()
        } else {
            0.0
        };
        areas[i] = area;
        total += area;
    }
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(total > 0.0) || !total.is_finite() {
        return Err(InterpolateError::ComputationError(
            "natural neighbour coordinates: the Voronoi cell of the query has zero area"
                .to_string(),
        ));
    }
    Ok(Sibson::Weights(
        loop_v
            .iter()
            .zip(areas.iter())
            .filter(|(_, a)| **a > 0.0)
            .map(|(v, a)| (*v, a / total))
            .collect(),
    ))
}
