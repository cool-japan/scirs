//! N-dimensional Delaunay triangulation by the lifted convex hull.
//!
//! The Delaunay triangulation of points `x_i` in `R^d` is the projection of the *lower* convex
//! hull of the lifted points `(x_i, |x_i|^2)` in `R^(d+1)`.  The hull is built incrementally
//! (beneath-beyond): each point sees the facets whose plane it lies above, those facets are
//! replaced by the cone from the point over the horizon.  As in Qhull's `Qz` option a point at
//! infinity (above the paraboloid, over the centroid) is added so that the lifted set is always
//! full-dimensional even when the input points are co-spherical (a regular lattice, four corners
//! of a square); its facets are the upper hull and are discarded, as are the vertical facets
//! over the boundary of the convex hull.
//!
//! The result is a *triangulation* of the convex hull of the points for every input: co-spherical
//! points (where the Delaunay triangulation is not unique) are split into simplices in an
//! arbitrary but valid way.  Point location uses SciPy's convention: a point is inside a simplex
//! when all its barycentric coordinates lie in `[-eps, 1 + eps]` with `eps = 100 * f64::EPSILON`.
//!
//! Exactly coincident input points are triangulated once (the first occurrence is kept).

use crate::error::{InterpolateError, InterpolateResult};
use std::collections::HashMap;

/// Barycentric tolerance of the point-location test (`100 * DBL_EPSILON`, as in SciPy).
pub(crate) const INSIDE_EPS: f64 = 100.0 * f64::EPSILON;

const NONE: usize = usize::MAX;

/// A triangulation of the convex hull of a point set in `R^dim` (`dim >= 2`) into simplices.
#[derive(Debug, Clone)]
pub(crate) struct DelaunayNd {
    dim: usize,
    n_points: usize,
    points: Vec<f64>,
    /// `n_simplices * (dim + 1)` vertex indices into the input points
    simplices: Vec<usize>,
    /// `n_simplices * (dim + 1)`: neighbour opposite to the vertex, `NONE` on the hull
    neighbors: Vec<usize>,
    /// per simplex: row-major inverse of `T` (dim * dim) followed by `r0` (dim); NaN if degenerate
    transforms: Vec<f64>,
    bbox_min: Vec<f64>,
    bbox_max: Vec<f64>,
}

// ---------------------------------------------------------------------------------------------
// small dense linear algebra
// ---------------------------------------------------------------------------------------------

/// Determinant of an `n x n` row-major matrix (destroyed) by LU with partial pivoting.
fn determinant(a: &mut [f64], n: usize) -> f64 {
    let mut det = 1.0;
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col * n + col].abs();
        for row in col + 1..n {
            let v = a[row * n + col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best == 0.0 {
            return 0.0;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            det = -det;
        }
        let diag = a[col * n + col];
        det *= diag;
        for row in col + 1..n {
            let factor = a[row * n + col] / diag;
            if factor != 0.0 {
                for k in col..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
            }
        }
    }
    det
}

/// Inverse of an `n x n` row-major matrix by Gauss-Jordan with partial pivoting.  Returns `None`
/// when the matrix is numerically singular (smallest / largest pivot below `1e-14`).
fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let mut max_pivot = 0.0_f64;
    let mut min_pivot = f64::INFINITY;
    for col in 0..n {
        let mut pivot = col;
        let mut best = m[col * n + col].abs();
        for row in col + 1..n {
            let v = m[row * n + col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best == 0.0 || best.is_nan() {
            return None;
        }
        max_pivot = max_pivot.max(best);
        min_pivot = min_pivot.min(best);
        if pivot != col {
            for k in 0..n {
                m.swap(col * n + k, pivot * n + k);
                inv.swap(col * n + k, pivot * n + k);
            }
        }
        let diag = m[col * n + col];
        for k in 0..n {
            m[col * n + k] /= diag;
            inv[col * n + k] /= diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = m[row * n + col];
            if factor != 0.0 {
                for k in 0..n {
                    m[row * n + k] -= factor * m[col * n + k];
                    inv[row * n + k] -= factor * inv[col * n + k];
                }
            }
        }
    }
    if min_pivot < 1e-14 * max_pivot {
        return None;
    }
    Some(inv)
}

/// The unit normal and offset of the hyperplane through `dim_h` points of `R^dim_h`
/// (`verts` holds the coordinates, `dim_h` per point).  `None` if the points are affinely
/// dependent.
fn hyperplane(verts: &[f64], dim_h: usize) -> Option<(Vec<f64>, f64)> {
    let mut normal = vec![0.0; dim_h];
    let m = dim_h - 1;
    let mut work = vec![0.0; m * m];
    // indexes several arrays in step; an iterator would not be clearer
    #[allow(clippy::needless_range_loop)]
    for k in 0..dim_h {
        // minor: rows = differences v_{r+1} - v_0, columns = all but k
        for r in 0..m {
            let mut cc = 0;
            for c in 0..dim_h {
                if c == k {
                    continue;
                }
                work[r * m + cc] = verts[(r + 1) * dim_h + c] - verts[c];
                cc += 1;
            }
        }
        let det = determinant(&mut work, m);
        normal[k] = if k % 2 == 0 { det } else { -det };
    }
    let norm = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(norm > 0.0) || !norm.is_finite() {
        return None;
    }
    for v in &mut normal {
        *v /= norm;
    }
    let offset: f64 = normal
        .iter()
        .zip(verts[..dim_h].iter())
        .map(|(n, v)| n * v)
        .sum();
    Some((normal, offset))
}

// ---------------------------------------------------------------------------------------------
// hull construction
// ---------------------------------------------------------------------------------------------

struct Hull {
    d: usize, // dimension of the lifted space (dim + 1); a facet has d vertices
    coords: Vec<f64>,
    interior: Vec<f64>,
    verts: Vec<usize>,
    nbr: Vec<usize>,
    normal: Vec<f64>,
    offset: Vec<f64>,
    alive: Vec<bool>,
    free: Vec<usize>,
    stamp: Vec<usize>,
}

impl Hull {
    fn point(&self, i: usize) -> &[f64] {
        &self.coords[i * self.d..(i + 1) * self.d]
    }

    fn n_slots(&self) -> usize {
        self.alive.len()
    }

    /// Allocates a facet slot (reusing freed ones) with the given vertices; computes its plane
    /// oriented away from the interior point.
    fn add_facet(&mut self, vertices: &[usize]) -> InterpolateResult<usize> {
        let d = self.d;
        let mut buf = Vec::with_capacity(d * d);
        for &v in vertices {
            buf.extend_from_slice(self.point(v));
        }
        let (mut normal, mut offset) = hyperplane(&buf, d).ok_or_else(|| {
            InterpolateError::ComputationError(
                "Delaunay triangulation failed: degenerate facet (points too close together or \
                 numerically co-spherical beyond the tolerance)"
                    .to_string(),
            )
        })?;
        let side: f64 = normal
            .iter()
            .zip(self.interior.iter())
            .map(|(n, c)| n * c)
            .sum::<f64>()
            - offset;
        if side > 0.0 {
            for v in &mut normal {
                *v = -*v;
            }
            offset = -offset;
        }
        let slot = if let Some(s) = self.free.pop() {
            for k in 0..d {
                self.verts[s * d + k] = vertices[k];
                self.nbr[s * d + k] = NONE;
                self.normal[s * d + k] = normal[k];
            }
            self.offset[s] = offset;
            self.alive[s] = true;
            self.stamp[s] = NONE;
            s
        } else {
            let s = self.alive.len();
            self.verts.extend_from_slice(vertices);
            self.nbr.extend(std::iter::repeat_n(NONE, d));
            self.normal.extend_from_slice(&normal);
            self.offset.push(offset);
            self.alive.push(true);
            self.stamp.push(NONE);
            s
        };
        Ok(slot)
    }

    fn distance(&self, facet: usize, p: &[f64]) -> f64 {
        let d = self.d;
        let n = &self.normal[facet * d..(facet + 1) * d];
        n.iter().zip(p.iter()).map(|(a, b)| a * b).sum::<f64>() - self.offset[facet]
    }
}

/// Builds the lifted hull of `lifted` points (`d` coordinates each) starting from the initial
/// simplex `init` (d + 1 point indices); returns the hull.
fn build_hull(
    lifted: Vec<f64>,
    d: usize,
    init: &[usize],
    order: &[usize],
    tol: f64,
) -> InterpolateResult<Hull> {
    let mut interior = vec![0.0; d];
    for &i in init {
        for k in 0..d {
            interior[k] += lifted[i * d + k] / (d + 1) as f64;
        }
    }
    let mut hull = Hull {
        d,
        coords: lifted,
        interior,
        verts: Vec::new(),
        nbr: Vec::new(),
        normal: Vec::new(),
        offset: Vec::new(),
        alive: Vec::new(),
        free: Vec::new(),
        stamp: Vec::new(),
    };
    // initial simplex: facet i omits vertex init[i]
    for i in 0..=d {
        let vs: Vec<usize> = (0..=d).filter(|&k| k != i).map(|k| init[k]).collect();
        hull.add_facet(&vs)?;
    }
    for i in 0..=d {
        for (slot, k) in (0..=d).filter(|&k| k != i).enumerate() {
            hull.nbr[i * d + slot] = k; // the facet omitting vertex k
        }
    }

    let mut visible: Vec<usize> = Vec::new();
    let mut counter = 0_usize;
    for &p in order {
        counter += 1;
        let pt: Vec<f64> = hull.point(p).to_vec();
        visible.clear();
        for f in 0..hull.n_slots() {
            if hull.alive[f] && hull.distance(f, &pt) > tol {
                visible.push(f);
                hull.stamp[f] = counter;
            }
        }
        if visible.is_empty() {
            // within the tolerance of the hull: a coplanar point, not a vertex (as in Qhull)
            continue;
        }
        // horizon ridges: (ridge vertices, outside facet, visible facet)
        let mut horizon: Vec<(Vec<usize>, usize, usize)> = Vec::new();
        for &v in &visible {
            for k in 0..d {
                let n = hull.nbr[v * d + k];
                if n == NONE {
                    return Err(InterpolateError::ComputationError(
                        "Delaunay triangulation failed: open hull".to_string(),
                    ));
                }
                if hull.stamp[n] != counter {
                    let ridge: Vec<usize> = (0..d)
                        .filter(|&j| j != k)
                        .map(|j| hull.verts[v * d + j])
                        .collect();
                    horizon.push((ridge, n, v));
                }
            }
        }
        for &v in &visible {
            hull.alive[v] = false;
        }
        // cone facets
        let mut created: Vec<usize> = Vec::with_capacity(horizon.len());
        let mut ridge_map: HashMap<Vec<usize>, (usize, usize)> = HashMap::new();
        for (ridge, outside, old) in &horizon {
            let mut vs = ridge.clone();
            vs.push(p);
            // the free list must not be reused inside one insertion (stale ids are compared)
            let saved_free = std::mem::take(&mut hull.free);
            let f = hull.add_facet(&vs)?;
            hull.free = saved_free;
            created.push(f);
            // neighbour opposite p (slot d - 1) is the outside facet
            hull.nbr[f * d + d - 1] = *outside;
            let mut replaced = false;
            for k in 0..d {
                if hull.nbr[*outside * d + k] == *old {
                    hull.nbr[*outside * d + k] = f;
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                return Err(InterpolateError::ComputationError(
                    "Delaunay triangulation failed: inconsistent hull adjacency".to_string(),
                ));
            }
            // neighbours between cone facets share p and d - 2 ridge vertices
            for j in 0..d - 1 {
                let mut key: Vec<usize> = ridge
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != j)
                    .map(|(_, v)| *v)
                    .collect();
                key.sort_unstable();
                if let Some((other, other_slot)) = ridge_map.remove(&key) {
                    hull.nbr[f * d + j] = other;
                    hull.nbr[other * d + other_slot] = f;
                } else {
                    ridge_map.insert(key, (f, j));
                }
            }
        }
        if !ridge_map.is_empty() {
            return Err(InterpolateError::ComputationError(
                "Delaunay triangulation failed: the horizon of a point is not a closed surface \
                 (numerically degenerate input)"
                    .to_string(),
            ));
        }
        for &v in &visible {
            hull.free.push(v);
        }
        let _ = created;
    }
    Ok(hull)
}

// ---------------------------------------------------------------------------------------------
// public engine
// ---------------------------------------------------------------------------------------------

impl DelaunayNd {
    /// Triangulates `n` points of `R^dim` given row-major in `points`.
    pub(crate) fn new(points: &[f64], n: usize, dim: usize) -> InterpolateResult<Self> {
        if dim < 2 {
            return Err(InterpolateError::invalid_input(
                "Delaunay triangulation needs at least 2-D points",
            ));
        }
        if points.len() != n * dim {
            return Err(InterpolateError::invalid_input(
                "Delaunay triangulation: point array has the wrong length",
            ));
        }
        if points.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "Points cannot contain NaN or infinity",
            ));
        }
        if n < dim + 1 {
            return Err(InterpolateError::insufficient_points(
                dim + 1,
                n,
                "Delaunay triangulation",
            ));
        }

        // exact duplicates: keep the first occurrence
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            for k in 0..dim {
                match points[a * dim + k].partial_cmp(&points[b * dim + k]) {
                    Some(std::cmp::Ordering::Equal) | None => {}
                    Some(o) => return o,
                }
            }
            a.cmp(&b)
        });
        let mut keep: Vec<usize> = Vec::with_capacity(n);
        for &i in &idx {
            if let Some(&last) = keep.last() {
                if (0..dim).all(|k| points[last * dim + k] == points[i * dim + k]) {
                    continue;
                }
            }
            keep.push(i);
        }
        keep.sort_unstable();
        if keep.len() < dim + 1 {
            return Err(InterpolateError::invalid_input(
                "Delaunay triangulation: fewer than dim + 1 distinct points",
            ));
        }

        // normalise: one common scale keeps the geometry (and hence the triangulation)
        let mut lo = vec![f64::INFINITY; dim];
        let mut hi = vec![f64::NEG_INFINITY; dim];
        for i in 0..n {
            for k in 0..dim {
                lo[k] = lo[k].min(points[i * dim + k]);
                hi[k] = hi[k].max(points[i * dim + k]);
            }
        }
        let scale = (0..dim).map(|k| hi[k] - lo[k]).fold(0.0_f64, f64::max);
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(scale > 0.0) {
            return Err(InterpolateError::invalid_input(
                "Delaunay triangulation: all points coincide",
            ));
        }
        let center: Vec<f64> = (0..dim).map(|k| 0.5 * (lo[k] + hi[k])).collect();
        let m = keep.len();
        let d = dim + 1;
        let mut xs = vec![0.0; m * dim];
        for (r, &i) in keep.iter().enumerate() {
            for k in 0..dim {
                xs[r * dim + k] = (points[i * dim + k] - center[k]) / scale;
            }
        }

        // initial simplex: greedy farthest-from-affine-hull points
        let first = (0..m)
            .min_by(|&a, &b| {
                xs[a * dim]
                    .partial_cmp(&xs[b * dim])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        let mut chosen = vec![first];
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for _ in 0..dim {
            let mut best = (0.0_f64, usize::MAX, Vec::new());
            for r in 0..m {
                if chosen.contains(&r) {
                    continue;
                }
                let mut v: Vec<f64> = (0..dim)
                    .map(|k| xs[r * dim + k] - xs[first * dim + k])
                    .collect();
                for b in &basis {
                    let proj: f64 = v.iter().zip(b.iter()).map(|(a, c)| a * c).sum();
                    for k in 0..dim {
                        v[k] -= proj * b[k];
                    }
                }
                let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                if norm > best.0 {
                    best = (norm, r, v);
                }
            }
            if best.1 == usize::MAX || best.0 < 1e-10 {
                return Err(InterpolateError::ComputationError(
                    "Delaunay triangulation failed: the points do not span the space (initial \
                     simplex is flat; e.g. collinear points in 2-D)"
                        .to_string(),
                ));
            }
            let norm = best.0;
            basis.push(best.2.iter().map(|a| a / norm).collect());
            chosen.push(best.1);
        }

        // lift
        let mut zmax = 0.0_f64;
        let mut zmin = f64::INFINITY;
        let mut lifted = vec![0.0; (m + 1) * d];
        for r in 0..m {
            let mut z = 0.0;
            for k in 0..dim {
                lifted[r * d + k] = xs[r * dim + k];
                z += xs[r * dim + k] * xs[r * dim + k];
            }
            lifted[r * d + dim] = z;
            zmax = zmax.max(z);
            zmin = zmin.min(z);
        }
        // the point at infinity, above everything over the centroid of the bounding box
        let apex = m;
        lifted[apex * d + dim] = zmax + 1.0 + (zmax - zmin);
        let mut init: Vec<usize> = chosen.clone();
        init.push(apex);
        let order: Vec<usize> = (0..m).filter(|r| !chosen.contains(r)).collect();
        let tol = 1e-12;
        let hull = build_hull(lifted, d, &init, &order, tol)?;

        // lower facets that do not contain the apex
        let mut facet_to_simplex = vec![NONE; hull.n_slots()];
        let mut simplices: Vec<usize> = Vec::new();
        let mut lower: Vec<usize> = Vec::new();
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for f in 0..hull.n_slots() {
            if !hull.alive[f] {
                continue;
            }
            let vs = &hull.verts[f * d..(f + 1) * d];
            if vs.contains(&apex) {
                continue;
            }
            if hull.normal[f * d + dim] < -1e-13 {
                facet_to_simplex[f] = lower.len();
                lower.push(f);
                simplices.extend(vs.iter().map(|&r| keep[r]));
            }
        }
        if lower.is_empty() {
            return Err(InterpolateError::ComputationError(
                "Delaunay triangulation failed: no simplices".to_string(),
            ));
        }
        let mut neighbors = vec![NONE; lower.len() * d];
        for (s, &f) in lower.iter().enumerate() {
            for k in 0..d {
                let nb = hull.nbr[f * d + k];
                neighbors[s * d + k] = if nb == NONE {
                    NONE
                } else {
                    facet_to_simplex[nb]
                };
            }
        }

        let mut tri = Self {
            dim,
            n_points: n,
            points: points.to_vec(),
            simplices,
            neighbors,
            transforms: Vec::new(),
            bbox_min: lo,
            bbox_max: hi,
        };
        tri.compute_transforms();
        Ok(tri)
    }

    fn compute_transforms(&mut self) {
        let dim = self.dim;
        let stride = dim * dim + dim;
        let n_s = self.n_simplices();
        let mut transforms = vec![f64::NAN; n_s * stride];
        for s in 0..n_s {
            let vs = &self.simplices[s * (dim + 1)..(s + 1) * (dim + 1)];
            let last = vs[dim];
            let mut t = vec![0.0; dim * dim];
            for (col, &v) in vs[..dim].iter().enumerate() {
                for row in 0..dim {
                    t[row * dim + col] = self.points[v * dim + row] - self.points[last * dim + row];
                }
            }
            if let Some(inv) = invert(&t, dim) {
                transforms[s * stride..s * stride + dim * dim].copy_from_slice(&inv);
                for k in 0..dim {
                    transforms[s * stride + dim * dim + k] = self.points[last * dim + k];
                }
            }
        }
        self.transforms = transforms;
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn n_points(&self) -> usize {
        self.n_points
    }

    pub(crate) fn n_simplices(&self) -> usize {
        self.simplices.len() / (self.dim + 1)
    }

    pub(crate) fn simplex(&self, s: usize) -> &[usize] {
        &self.simplices[s * (self.dim + 1)..(s + 1) * (self.dim + 1)]
    }

    /// Neighbour of simplex `s` opposite to its vertex `k`, `None` on the hull.
    pub(crate) fn neighbor(&self, s: usize, k: usize) -> Option<usize> {
        let v = self.neighbors[s * (self.dim + 1) + k];
        if v == NONE {
            None
        } else {
            Some(v)
        }
    }

    pub(crate) fn point(&self, i: usize) -> &[f64] {
        &self.points[i * self.dim..(i + 1) * self.dim]
    }

    /// Volume of simplex `s` (absolute determinant / dim!); NaN for a degenerate simplex.
    #[cfg(test)]
    pub(crate) fn simplex_volume(&self, s: usize) -> f64 {
        let dim = self.dim;
        let vs = self.simplex(s);
        let mut t = vec![0.0; dim * dim];
        for (col, &v) in vs[..dim].iter().enumerate() {
            for row in 0..dim {
                t[row * dim + col] = self.point(v)[row] - self.point(vs[dim])[row];
            }
        }
        let mut f = 1.0;
        for k in 2..=dim {
            f *= k as f64;
        }
        determinant(&mut t, dim).abs() / f
    }

    /// Barycentric coordinates of `x` in simplex `s` (`None` for a degenerate simplex).
    pub(crate) fn barycentric(&self, s: usize, x: &[f64], out: &mut [f64]) -> bool {
        let dim = self.dim;
        let stride = dim * dim + dim;
        let tr = &self.transforms[s * stride..(s + 1) * stride];
        if tr[0].is_nan() {
            return false;
        }
        let mut sum = 0.0;
        for i in 0..dim {
            let mut c = 0.0;
            for j in 0..dim {
                c += tr[i * dim + j] * (x[j] - tr[dim * dim + j]);
            }
            out[i] = c;
            sum += c;
        }
        out[dim] = 1.0 - sum;
        true
    }

    fn inside(c: &[f64]) -> bool {
        c.iter()
            .all(|&v| (-INSIDE_EPS..=1.0 + INSIDE_EPS).contains(&v))
    }

    /// Finds the simplex containing `x` (SciPy's rule: barycentric coordinates in
    /// `[-eps, 1 + eps]`).  `start` is the simplex where the directed walk begins and is updated
    /// to the simplex found.  Returns the simplex and its barycentric coordinates.
    pub(crate) fn find_simplex(&self, x: &[f64], start: &mut usize) -> Option<(usize, Vec<f64>)> {
        let dim = self.dim;
        if x.len() != dim || x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // bounding box pre-check (generous, like SciPy's eps_broad)
        let eps_broad = f64::EPSILON.sqrt();
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for k in 0..dim {
            let span = self.bbox_max[k] - self.bbox_min[k];
            let slack = eps_broad * span.max(f64::MIN_POSITIVE);
            if x[k] < self.bbox_min[k] - slack || x[k] > self.bbox_max[k] + slack {
                return None;
            }
        }
        let n_s = self.n_simplices();
        let mut c = vec![0.0; dim + 1];
        // directed walk
        let mut s = if *start < n_s { *start } else { 0 };
        let max_steps = 10 + n_s;
        let mut walking = true;
        let mut steps = 0;
        while walking && steps < max_steps {
            steps += 1;
            if !self.barycentric(s, x, &mut c) {
                break;
            }
            if Self::inside(&c) {
                *start = s;
                return Some((s, c));
            }
            walking = false;
            let mut worst = 0;
            let mut worst_val = f64::INFINITY;
            for (k, &v) in c.iter().enumerate() {
                if v < worst_val {
                    worst_val = v;
                    worst = k;
                }
            }
            if worst_val < -INSIDE_EPS {
                if let Some(nb) = self.neighbor(s, worst) {
                    s = nb;
                    walking = true;
                }
            }
        }
        // brute force (outside the hull, or the walk got stuck on a degenerate simplex)
        for t in 0..n_s {
            if self.barycentric(t, x, &mut c) && Self::inside(&c) {
                *start = t;
                return Some((t, c));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halton(mut i: usize, base: usize) -> f64 {
        let mut f = 1.0;
        let mut r = 0.0;
        while i > 0 {
            f /= base as f64;
            r += f * (i % base) as f64;
            i /= base;
        }
        r
    }

    fn halton_points(n: usize, dim: usize) -> Vec<f64> {
        let primes = [2, 3, 5, 7, 11, 13];
        let mut v = Vec::new();
        for i in 0..n {
            for p in primes.iter().take(dim) {
                v.push(halton(i + 1, *p));
            }
        }
        v
    }

    /// The in-sphere determinant of simplex `s` for the point `p` (its sign is positive or
    /// negative depending on the orientation, so callers compare with the centroid's sign) and
    /// the magnitude of its terms.
    fn insphere(t: &DelaunayNd, s: usize, p: &[f64]) -> (f64, f64) {
        let dim = t.dim();
        let vs = t.simplex(s);
        let n = dim + 1;
        let mut a = vec![0.0; n * n];
        let mut mag = 0.0;
        for (r, &v) in vs.iter().enumerate() {
            let mut sq = 0.0;
            for k in 0..dim {
                let d = t.point(v)[k] - p[k];
                a[r * n + k] = d;
                sq += d * d;
            }
            a[r * n + dim] = sq;
            mag += sq;
        }
        (determinant(&mut a, n), mag)
    }

    /// True if `p` is inside the circumsphere of simplex `s` beyond the rounding noise.
    fn strictly_inside_sphere(t: &DelaunayNd, s: usize, p: &[f64]) -> bool {
        let dim = t.dim();
        let vs = t.simplex(s);
        let centroid: Vec<f64> = (0..dim)
            .map(|k| vs.iter().map(|&v| t.point(v)[k]).sum::<f64>() / vs.len() as f64)
            .collect();
        let (reference, _) = insphere(t, s, &centroid);
        let (det, _) = insphere(t, s, p);
        det * reference.signum() > 1e-10 * reference.abs()
    }

    #[test]
    fn halton_sets_are_delaunay_in_2_3_4_5_d() {
        for (dim, n) in [(2, 40), (3, 30), (4, 25), (5, 18)] {
            let pts = halton_points(n, dim);
            let t = DelaunayNd::new(&pts, n, dim).expect("triangulation");
            assert!(t.n_simplices() > 0);
            let mut pairs = 0;
            for s in 0..t.n_simplices() {
                for p in 0..n {
                    if t.simplex(s).contains(&p) {
                        continue;
                    }
                    if strictly_inside_sphere(&t, s, t.point(p)) {
                        pairs += 1;
                    }
                }
            }
            assert_eq!(
                pairs, 0,
                "{dim}-D: {pairs} violations of the empty-sphere property"
            );
        }
    }

    #[test]
    fn collinear_points_are_rejected() {
        let pts = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        assert!(DelaunayNd::new(&pts, 4, 2).is_err());
    }

    #[test]
    fn square_is_split_into_two_triangles() {
        let pts = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let t = DelaunayNd::new(&pts, 4, 2).expect("triangulation");
        assert_eq!(t.n_simplices(), 2);
        let area: f64 = (0..2).map(|s| t.simplex_volume(s)).sum();
        assert!((area - 1.0).abs() < 1e-14);
    }
}
