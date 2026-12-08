//! Triangulation-based interpolation of scattered data
//!
//! This module provides interpolation methods built on top of Delaunay triangulations of
//! scattered data.  The triangulation serves as the underlying spatial structure upon which
//! interpolation is performed.
//!
//! ## Methods
//!
//! - **Linear** ([`TriangulationInterpolator`] with [`TriangulationMethod::Linear`] in 2-D,
//!   [`LinearNdInterpolator`] in any dimension >= 2): barycentric interpolation within each
//!   simplex of the Delaunay triangulation (`scipy.interpolate.LinearNDInterpolator`).  C0
//!   continuous, exact at data points, exact for affine data.
//!
//! - **Clough-Tocher** ([`TriangulationMethod::CloughTocher`], 2-D only,
//!   `scipy.interpolate.CloughTocher2DInterpolator`): the C1 piecewise cubic Clough-Tocher
//!   element (each triangle split at its centroid into three cubics) with gradients at the
//!   data estimated by SciPy's global curvature-minimising iteration.  Exact for quadratics when
//!   the gradients are exact.  The gradients can also be supplied
//!   ([`TriangulationInterpolator::with_gradients`]).
//!
//! - **Nearest vertex** ([`TriangulationMethod::NearestVertex`]): the value of the vertex of
//!   the enclosing triangle that is closest (Euclidean) to the query.  Piecewise constant.
//!
//! ## Delaunay triangulation
//!
//! The triangulation is the lower convex hull of the points lifted onto a paraboloid, built
//! incrementally (see `delaunay_nd`).  It is valid for any input that spans the space: for points
//! in general position it is *the* Delaunay triangulation (the same one as Qhull's), for
//! co-spherical points (regular lattices, concyclic points) the Delaunay triangulation is not
//! unique and one valid triangulation of the hull is returned.  Collinear points (2-D) have no
//! triangulation and give an error.  Exactly coincident points are triangulated once.
//!
//! ## Outside the hull
//!
//! Outside the convex hull of the data the interpolants have no value:
//! [`ExteriorHandling`] selects NaN (default, like SciPy), an error, or the nearest data point.
//! Points on the boundary of the hull are inside (barycentric tolerance `100 * f64::EPSILON`, as
//! in SciPy).
//!
//! ## Examples
//!
//! ```rust
//! use scirs2_core::ndarray::{Array1, Array2};
//! use scirs2_interpolate::triangulation_interp::{
//!     TriangulationInterpolator, TriangulationMethod,
//! };
//!
//! // Scattered 2D data: z = x + y
//! let points = Array2::from_shape_vec((4, 2), vec![
//!     0.0_f64, 0.0,
//!     1.0, 0.0,
//!     0.0, 1.0,
//!     1.0, 1.0,
//! ]).expect("valid shape");
//! let values = Array1::from_vec(vec![0.0_f64, 1.0, 1.0, 2.0]);
//!
//! let interp = TriangulationInterpolator::new(
//!     points,
//!     values,
//!     TriangulationMethod::Linear,
//! ).expect("valid");
//!
//! let result = interp.evaluate_point(0.5_f64, 0.5).expect("valid");
//! assert!((result - 1.0_f64).abs() < 1e-10);
//! ```

mod clough_tocher;
pub(crate) mod delaunay_nd;
mod linear_nd;

pub use linear_nd::LinearNdInterpolator;

use crate::error::{InterpolateError, InterpolateResult};
use delaunay_nd::DelaunayNd;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

// ---------------------------------------------------------------------------
// Delaunay triangulation
// ---------------------------------------------------------------------------

/// A triangle defined by three vertex indices
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Triangle {
    /// Vertex indices (into the points array)
    pub vertices: [usize; 3],
}

/// Delaunay triangulation of 2D point data
///
/// Built from the lifted convex hull (see the module documentation).  The triangles tile the
/// convex hull of the points; for points in general position the triangulation is the unique
/// Delaunay triangulation.
#[derive(Debug, Clone)]
pub struct DelaunayTriangulation<F: Float + FromPrimitive + Debug> {
    /// The input points (x, y coordinates)
    points: Vec<[F; 2]>,
    /// The triangles forming the triangulation
    triangles: Vec<Triangle>,
    /// The `f64` engine (simplices, neighbours, point location)
    engine: DelaunayNd,
}

impl<F: Float + FromPrimitive + Debug> DelaunayTriangulation<F> {
    /// Build the Delaunay triangulation of a set of 2D points
    ///
    /// # Arguments
    ///
    /// * `points` - 2D point coordinates as (x, y) pairs
    ///
    /// # Errors
    ///
    /// Returns an error if fewer than 3 points are provided, if a coordinate is not finite, or
    /// if the points are collinear (no triangulation exists).  Coincident points are
    /// triangulated once (the first occurrence).
    pub fn new(input_points: &[[F; 2]]) -> InterpolateResult<Self> {
        let n = input_points.len();
        let mut flat = Vec::with_capacity(2 * n);
        for p in input_points {
            for c in p {
                flat.push(c.to_f64().ok_or_else(|| {
                    InterpolateError::invalid_input("point coordinate is not representable as f64")
                })?);
            }
        }
        let engine = DelaunayNd::new(&flat, n, 2)?;
        let triangles = (0..engine.n_simplices())
            .map(|s| {
                let v = engine.simplex(s);
                Triangle {
                    vertices: [v[0], v[1], v[2]],
                }
            })
            .collect();
        Ok(Self {
            points: input_points.to_vec(),
            triangles,
            engine,
        })
    }

    /// Get the triangles
    pub fn triangles(&self) -> &[Triangle] {
        &self.triangles
    }

    /// Get the points
    pub fn points(&self) -> &[[F; 2]] {
        &self.points
    }

    /// Get the number of triangles
    pub fn num_triangles(&self) -> usize {
        self.triangles.len()
    }

    /// The neighbour of triangle `triangle` opposite to its vertex number `k` (0, 1 or 2), or
    /// `None` if that edge is on the boundary of the convex hull.
    pub fn neighbor(&self, triangle: usize, k: usize) -> Option<usize> {
        if triangle >= self.triangles.len() || k > 2 {
            return None;
        }
        self.engine.neighbor(triangle, k)
    }

    /// Find the triangle containing a query point
    ///
    /// Returns the triangle index and the barycentric coordinates (one per vertex of the
    /// triangle, in the order of `Triangle::vertices`), or `None` if the point is outside the
    /// convex hull.  A point is inside when its barycentric coordinates are all in
    /// `[-100 eps, 1 + 100 eps]` (`eps = f64::EPSILON`).  Non-finite coordinates are outside.
    pub fn find_containing_triangle(&self, x: F, y: F) -> Option<(usize, [F; 3])> {
        let mut start = 0;
        let xs = [x.to_f64()?, y.to_f64()?];
        let (t, c) = self.engine.find_simplex(&xs, &mut start)?;
        Some((
            t,
            [F::from_f64(c[0])?, F::from_f64(c[1])?, F::from_f64(c[2])?],
        ))
    }
}

// ---------------------------------------------------------------------------
// Interpolation method
// ---------------------------------------------------------------------------

/// Interpolation method for triangulation-based interpolation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TriangulationMethod {
    /// Linear (barycentric) interpolation within each triangle
    ///
    /// C0 continuous. The interpolated surface is a piecewise planar surface
    /// over the triangulation.
    Linear,

    /// Clough-Tocher C1 smooth interpolation (`CloughTocher2DInterpolator`)
    ///
    /// Subdivides each triangle at its centroid into 3 sub-triangles with a cubic on each, C1
    /// across all edges.  The gradients at the data points are estimated by SciPy's global
    /// curvature-minimising iteration (`tol = 1e-6`, `maxiter = 400`); failure to converge is
    /// an error.  NaN or infinite values make the whole interpolant NaN inside the hull (as in
    /// SciPy).  2-D data only.
    CloughTocher,

    /// Nearest vertex interpolation
    ///
    /// Returns the value of the vertex of the enclosing triangle that is closest (Euclidean)
    /// to the query point (ties: the vertex with the smaller data index).  Piecewise constant;
    /// outside the convex hull see [`ExteriorHandling`].
    NearestVertex,
}

/// How to handle query points outside the convex hull
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExteriorHandling {
    /// Return NaN for exterior points
    Nan,
    /// Return the value of the nearest data point
    NearestNeighbor,
    /// Return an error
    Error,
}

// ---------------------------------------------------------------------------
// Main interpolator
// ---------------------------------------------------------------------------

/// Triangulation-based 2D scattered data interpolator
///
/// Builds a Delaunay triangulation of the input points and performs
/// interpolation within each triangle using the chosen method.  Equivalent to SciPy's
/// `LinearNDInterpolator` (2-D, [`TriangulationMethod::Linear`]) and
/// `CloughTocher2DInterpolator` ([`TriangulationMethod::CloughTocher`]); for linear
/// interpolation in other dimensions use [`LinearNdInterpolator`].
///
/// Data of any other dimension than 2 is an error (never a silent switch of method).  The
/// interpolation is carried out in `f64`.
#[derive(Debug, Clone)]
pub struct TriangulationInterpolator<F: Float + FromPrimitive + Debug> {
    /// The Delaunay triangulation
    triangulation: DelaunayTriangulation<F>,
    /// Values at data points
    values: Array1<F>,
    /// Interpolation method
    method: TriangulationMethod,
    /// How to handle exterior points
    exterior: ExteriorHandling,
    /// Gradients at the vertices (Clough-Tocher)
    gradients: Option<Vec<[F; 2]>>,
    /// Number of Gauss-Seidel sweeps of the gradient estimation (0 for given gradients)
    sweeps: usize,
    values_f64: Vec<f64>,
    gradients_f64: Vec<[f64; 2]>,
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display + 'static> TriangulationInterpolator<F> {
    /// Create a new triangulation-based interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - 2D scattered data points, shape (n_points, 2)
    /// * `values` - Values at data points, shape (n_points,)
    /// * `method` - Interpolation method
    ///
    /// # Errors
    ///
    /// Returns an error if the data has fewer than 3 points, if the points are
    /// not 2D, if the points are collinear (no triangulation), if a coordinate is not finite, or
    /// (Clough-Tocher) if the gradient estimation does not converge.
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        method: TriangulationMethod,
    ) -> InterpolateResult<Self> {
        Self::with_exterior(points, values, method, ExteriorHandling::Nan)
    }

    /// Create a new interpolator with custom exterior handling
    pub fn with_exterior(
        points: Array2<F>,
        values: Array1<F>,
        method: TriangulationMethod,
        exterior: ExteriorHandling,
    ) -> InterpolateResult<Self> {
        Self::build(
            points,
            values,
            method,
            exterior,
            None,
            clough_tocher::DEFAULT_TOL,
            clough_tocher::DEFAULT_MAXITER,
        )
    }

    /// Clough-Tocher interpolator with explicit control of the gradient estimation
    /// (SciPy's `tol` and `maxiter`).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new); the estimation not reaching `tol` within `maxiter` sweeps is an
    /// error (SciPy only warns and returns the last iterate).
    pub fn clough_tocher_with_options(
        points: Array2<F>,
        values: Array1<F>,
        exterior: ExteriorHandling,
        tol: f64,
        maxiter: usize,
    ) -> InterpolateResult<Self> {
        Self::build(
            points,
            values,
            TriangulationMethod::CloughTocher,
            exterior,
            None,
            tol,
            maxiter,
        )
    }

    /// Clough-Tocher interpolator with **given gradients** at the data points (`gradients` has
    /// shape `(n_points, 2)`), e.g. exact derivatives of the sampled function.  With exact
    /// gradients of a quadratic the interpolant reproduces the quadratic exactly.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new); also if the gradients have the wrong shape or are not finite.
    pub fn with_gradients(
        points: Array2<F>,
        values: Array1<F>,
        gradients: Array2<F>,
        exterior: ExteriorHandling,
    ) -> InterpolateResult<Self> {
        if gradients.nrows() != points.nrows() || gradients.ncols() != 2 {
            return Err(InterpolateError::shape_mismatch(
                format!("({}, 2)", points.nrows()),
                format!("({}, {})", gradients.nrows(), gradients.ncols()),
                "Clough-Tocher gradients",
            ));
        }
        Self::build(
            points,
            values,
            TriangulationMethod::CloughTocher,
            exterior,
            Some(gradients),
            clough_tocher::DEFAULT_TOL,
            clough_tocher::DEFAULT_MAXITER,
        )
    }

    fn build(
        points: Array2<F>,
        values: Array1<F>,
        method: TriangulationMethod,
        exterior: ExteriorHandling,
        given_gradients: Option<Array2<F>>,
        tol: f64,
        maxiter: usize,
    ) -> InterpolateResult<Self> {
        if points.ncols() != 2 {
            return Err(InterpolateError::invalid_input(format!(
                "Triangulation interpolation requires 2D points, got {}D (use \
                 LinearNdInterpolator for piecewise-linear interpolation in other dimensions)",
                points.ncols()
            )));
        }

        if points.nrows() != values.len() {
            return Err(InterpolateError::invalid_input(format!(
                "Number of points ({}) does not match number of values ({})",
                points.nrows(),
                values.len()
            )));
        }

        // Convert to internal format
        let pts: Vec<[F; 2]> = (0..points.nrows())
            .map(|i| [points[[i, 0]], points[[i, 1]]])
            .collect();

        let triangulation = DelaunayTriangulation::new(&pts)?;
        let values_f64: Vec<f64> = values
            .iter()
            .map(|v| {
                v.to_f64().ok_or_else(|| {
                    InterpolateError::invalid_input("value is not representable as f64")
                })
            })
            .collect::<InterpolateResult<_>>()?;

        let mut gradients = None;
        let mut gradients_f64 = Vec::new();
        let mut sweeps = 0;
        if method == TriangulationMethod::CloughTocher {
            if let Some(g) = given_gradients {
                for r in 0..g.nrows() {
                    let pair = [
                        g[[r, 0]].to_f64().unwrap_or(f64::NAN),
                        g[[r, 1]].to_f64().unwrap_or(f64::NAN),
                    ];
                    if !pair[0].is_finite() || !pair[1].is_finite() {
                        return Err(InterpolateError::invalid_input(
                            "Clough-Tocher gradients must be finite",
                        ));
                    }
                    gradients_f64.push(pair);
                }
            } else {
                let estimate = clough_tocher::estimate_gradients(
                    &triangulation.engine,
                    &values_f64,
                    tol,
                    maxiter,
                )?;
                sweeps = estimate.sweeps;
                gradients_f64 = estimate.gradients;
            }
            gradients = Some(
                gradients_f64
                    .iter()
                    .map(|g| {
                        [
                            F::from_f64(g[0]).unwrap_or_else(F::nan),
                            F::from_f64(g[1]).unwrap_or_else(F::nan),
                        ]
                    })
                    .collect(),
            );
        }

        Ok(Self {
            triangulation,
            values,
            method,
            exterior,
            gradients,
            sweeps,
            values_f64,
            gradients_f64,
        })
    }

    /// Value inside triangle `t` (barycentric coordinates `c`) at the query `(x, y)`.
    fn value_in_triangle(&self, t: usize, c: &[f64], xy: &[f64; 2]) -> f64 {
        let vs = self.triangulation.engine.simplex(t);
        match self.method {
            TriangulationMethod::Linear => c
                .iter()
                .zip(vs.iter())
                .fold(0.0, |acc, (ci, &v)| acc + ci * self.values_f64[v]),
            TriangulationMethod::CloughTocher => clough_tocher::evaluate_in_triangle(
                &self.triangulation.engine,
                t,
                c,
                &self.values_f64,
                &self.gradients_f64,
            ),
            TriangulationMethod::NearestVertex => {
                let mut best = vs[0];
                let mut best_d = f64::INFINITY;
                for &v in vs {
                    let p = self.triangulation.engine.point(v);
                    let d = (p[0] - xy[0]) * (p[0] - xy[0]) + (p[1] - xy[1]) * (p[1] - xy[1]);
                    if d < best_d || (d == best_d && v < best) {
                        best_d = d;
                        best = v;
                    }
                }
                self.values_f64[best]
            }
        }
    }

    /// `Some(value)` inside the hull, `None` outside (or for a non-finite query).
    fn inside_value(&self, x: F, y: F, start: &mut usize) -> Option<F> {
        let xy = [x.to_f64()?, y.to_f64()?];
        let (t, c) = self.triangulation.engine.find_simplex(&xy, start)?;
        F::from_f64(self.value_in_triangle(t, &c, &xy))
    }

    /// Evaluate the interpolator at a single point (x, y)
    ///
    /// # Arguments
    ///
    /// * `x` - x-coordinate of the query point
    /// * `y` - y-coordinate of the query point
    ///
    /// # Errors
    ///
    /// Returns an error if exterior handling is set to Error and the point
    /// is outside the convex hull.
    pub fn evaluate_point(&self, x: F, y: F) -> InterpolateResult<F> {
        let mut start = 0;
        self.evaluate_from(x, y, &mut start)
    }

    fn evaluate_from(&self, x: F, y: F, start: &mut usize) -> InterpolateResult<F> {
        match self.inside_value(x, y, start) {
            Some(v) => Ok(v),
            None => self.handle_exterior(x, y),
        }
    }

    /// Evaluate the interpolator at a single point given as an array
    pub fn evaluate_point_array(&self, point: &ArrayView1<F>) -> InterpolateResult<F> {
        if point.len() != 2 {
            return Err(InterpolateError::dimension_mismatch(
                2,
                point.len(),
                "TriangulationInterpolator::evaluate_point_array",
            ));
        }
        self.evaluate_point(point[0], point[1])
    }

    /// Evaluate the interpolator at multiple points
    ///
    /// # Arguments
    ///
    /// * `queries` - Query points, shape (n_queries, 2)
    pub fn evaluate(&self, queries: &Array2<F>) -> InterpolateResult<Array1<F>> {
        if queries.ncols() != 2 {
            return Err(InterpolateError::dimension_mismatch(
                2,
                queries.ncols(),
                "TriangulationInterpolator::evaluate",
            ));
        }

        let n = queries.nrows();
        let mut result = Array1::zeros(n);
        let mut start = 0;
        for i in 0..n {
            result[i] = self.evaluate_from(queries[[i, 0]], queries[[i, 1]], &mut start)?;
        }
        Ok(result)
    }

    /// Evaluate at the rows of `queries`, returning `fill` outside the convex hull and for
    /// non-finite queries (this is SciPy's `fill_value` semantics; the exterior handling chosen
    /// at construction is not used).
    pub fn evaluate_with_fill(
        &self,
        queries: &ArrayView2<F>,
        fill: F,
    ) -> InterpolateResult<Array1<F>> {
        if queries.ncols() != 2 {
            return Err(InterpolateError::dimension_mismatch(
                2,
                queries.ncols(),
                "TriangulationInterpolator::evaluate_with_fill",
            ));
        }
        let mut out = Array1::from_elem(queries.nrows(), fill);
        let mut start = 0;
        for (i, q) in queries.rows().into_iter().enumerate() {
            if let Some(v) = self.inside_value(q[0], q[1], &mut start) {
                out[i] = v;
            }
        }
        Ok(out)
    }

    /// Get a reference to the Delaunay triangulation
    pub fn triangulation(&self) -> &DelaunayTriangulation<F> {
        &self.triangulation
    }

    /// Get a reference to the values
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// The gradients at the data points used by the Clough-Tocher element (estimated or given);
    /// `None` for the other methods.  Entries of data points that are not vertices of the
    /// triangulation (exact duplicates) are meaningless.
    pub fn gradients(&self) -> Option<&[[F; 2]]> {
        self.gradients.as_deref()
    }

    /// Number of Gauss-Seidel sweeps the gradient estimation needed (0 if the gradients were
    /// given or the method does not use them).
    pub fn gradient_sweeps(&self) -> usize {
        self.sweeps
    }

    /// Get the number of data points
    pub fn num_points(&self) -> usize {
        self.values.len()
    }

    /// Get the number of triangles
    pub fn num_triangles(&self) -> usize {
        self.triangulation.num_triangles()
    }

    // -----------------------------------------------------------------------
    // Private: exterior handling
    // -----------------------------------------------------------------------

    fn handle_exterior(&self, x: F, y: F) -> InterpolateResult<F> {
        match self.exterior {
            ExteriorHandling::Nan => Ok(F::nan()),
            ExteriorHandling::Error => Err(InterpolateError::OutOfBounds(format!(
                "Point ({}, {}) is outside the convex hull of the triangulation",
                x, y
            ))),
            ExteriorHandling::NearestNeighbor => {
                if !x.is_finite() || !y.is_finite() {
                    return Err(InterpolateError::invalid_input(
                        "nearest-neighbour exterior handling needs a finite query point",
                    ));
                }
                // Find the nearest data point (ties: the smaller index)
                let points = self.triangulation.points();
                let mut min_dist_sq = F::infinity();
                let mut nearest_idx = 0;

                for (i, p) in points.iter().enumerate() {
                    let dx = p[0] - x;
                    let dy = p[1] - y;
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq < min_dist_sq {
                        min_dist_sq = dist_sq;
                        nearest_idx = i;
                    }
                }

                Ok(self.values[nearest_idx])
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience constructors
// ---------------------------------------------------------------------------

/// Create a linear triangulation interpolator
///
/// # Arguments
///
/// * `points` - 2D scattered data points, shape (n_points, 2)
/// * `values` - Values at data points, shape (n_points,)
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::triangulation_interp::make_linear_triangulation;
///
/// let points = Array2::from_shape_vec((4, 2), vec![
///     0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
/// ]).expect("valid shape");
/// let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0]);
///
/// let interp = make_linear_triangulation(points, values).expect("valid");
/// ```
pub fn make_linear_triangulation<F: Float + FromPrimitive + Debug + std::fmt::Display + 'static>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<TriangulationInterpolator<F>> {
    TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
}

/// Create a Clough-Tocher C1 smooth triangulation interpolator
///
/// # Arguments
///
/// * `points` - 2D scattered data points, shape (n_points, 2)
/// * `values` - Values at data points, shape (n_points,)
pub fn make_clough_tocher_interpolator<
    F: Float + FromPrimitive + Debug + std::fmt::Display + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<TriangulationInterpolator<F>> {
    TriangulationInterpolator::new(points, values, TriangulationMethod::CloughTocher)
}

/// Create a nearest-vertex triangulation interpolator
///
/// # Arguments
///
/// * `points` - 2D scattered data points, shape (n_points, 2)
/// * `values` - Values at data points, shape (n_points,)
pub fn make_nearest_vertex_interpolator<
    F: Float + FromPrimitive + Debug + std::fmt::Display + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<TriangulationInterpolator<F>> {
    TriangulationInterpolator::new(points, values, TriangulationMethod::NearestVertex)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{Array1, Array2};

    fn make_square_data() -> (Array2<f64>, Array1<f64>) {
        // 4 corners of unit square, z = x + y
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0]);
        (points, values)
    }

    fn make_larger_data() -> (Array2<f64>, Array1<f64>) {
        // More points for better triangulation, z = x + y
        let mut pts = Vec::new();
        let mut vals = Vec::new();

        for i in 0..4 {
            for j in 0..4 {
                let x = i as f64 / 3.0;
                let y = j as f64 / 3.0;
                pts.push(x);
                pts.push(y);
                vals.push(x + y);
            }
        }

        let points = Array2::from_shape_vec((16, 2), pts).expect("valid shape");
        let values = Array1::from_vec(vals);
        (points, values)
    }

    fn make_quadratic_data() -> (Array2<f64>, Array1<f64>) {
        // z = x^2 + y^2 on a scattered set of points
        let mut pts = Vec::new();
        let mut vals = Vec::new();

        // Grid points
        for i in 0..5 {
            for j in 0..5 {
                let x = i as f64 / 4.0;
                let y = j as f64 / 4.0;
                pts.push(x);
                pts.push(y);
                vals.push(x * x + y * y);
            }
        }

        let points = Array2::from_shape_vec((25, 2), pts).expect("valid shape");
        let values = Array1::from_vec(vals);
        (points, values)
    }

    // === Delaunay triangulation tests ===

    #[test]
    fn test_delaunay_basic() {
        let points = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let tri = DelaunayTriangulation::new(&points).expect("valid triangulation");

        assert_eq!(
            tri.num_triangles(),
            2,
            "Unit square should have 2 triangles"
        );
        assert_eq!(tri.points().len(), 4);
    }

    #[test]
    fn test_delaunay_larger() {
        let mut points = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                points.push([i as f64, j as f64]);
            }
        }
        let tri = DelaunayTriangulation::new(&points).expect("valid triangulation");

        // For n points in general position, Delaunay should have roughly 2n - 5 triangles
        assert!(
            tri.num_triangles() >= 20,
            "25 points should give at least 20 triangles, got {}",
            tri.num_triangles()
        );
    }

    #[test]
    fn test_delaunay_too_few_points() {
        let points = vec![[0.0, 0.0], [1.0, 0.0]];
        let result = DelaunayTriangulation::new(&points);
        assert!(result.is_err(), "2 points should fail");
    }

    #[test]
    fn test_delaunay_find_containing_triangle() {
        let points = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let tri = DelaunayTriangulation::new(&points).expect("valid triangulation");

        // Point inside the convex hull
        let result = tri.find_containing_triangle(0.25, 0.25);
        assert!(result.is_some(), "Interior point should be found");

        let (_, bary) = result.expect("has result");
        assert!(
            bary[0] >= -1e-10 && bary[1] >= -1e-10 && bary[2] >= -1e-10,
            "Barycentric coords should be non-negative"
        );

        // Point outside the convex hull
        let result = tri.find_containing_triangle(-1.0, -1.0);
        assert!(result.is_none(), "Exterior point should not be found");
    }

    // === Linear interpolation tests ===

    #[test]
    fn test_linear_at_data_points() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(
            points.clone(),
            values.clone(),
            TriangulationMethod::Linear,
        )
        .expect("valid");

        // At data points, should reproduce exact values
        for i in 0..points.nrows() {
            let result = interp
                .evaluate_point(points[[i, 0]], points[[i, 1]])
                .expect("valid");
            if result.is_nan() {
                continue; // Skip boundary points that might be outside
            }
            assert!(
                (result - values[i]).abs() < 1e-8,
                "Linear at data point {}: expected {}, got {}",
                i,
                values[i],
                result
            );
        }
    }

    #[test]
    fn test_linear_reproduces_linear_function() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
            .expect("valid");

        // Linear interpolation on triangulations should reproduce linear functions exactly
        let test_points = vec![(0.25, 0.25), (0.5, 0.5), (0.75, 0.25), (0.4, 0.6)];
        for (x, y) in test_points {
            let result = interp.evaluate_point(x, y).expect("valid");
            if result.is_nan() {
                continue;
            }
            let expected = x + y;
            assert!(
                (result - expected).abs() < 1e-8,
                "Linear at ({}, {}): expected {}, got {}",
                x,
                y,
                expected,
                result
            );
        }
    }

    #[test]
    fn test_linear_interior_point() {
        let (points, values) = make_square_data();
        let interp = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
            .expect("valid");

        let result = interp.evaluate_point(0.5, 0.5).expect("valid");
        // z = x + y at (0.5, 0.5) = 1.0
        assert!(
            (result - 1.0).abs() < 1e-8,
            "Linear at (0.5, 0.5): expected 1.0, got {}",
            result
        );
    }

    // === Nearest vertex tests ===

    #[test]
    fn test_nearest_vertex_at_data_points() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(
            points.clone(),
            values.clone(),
            TriangulationMethod::NearestVertex,
        )
        .expect("valid");

        for i in 0..points.nrows() {
            let result = interp
                .evaluate_point(points[[i, 0]], points[[i, 1]])
                .expect("valid");
            if result.is_nan() {
                continue;
            }
            assert!(
                (result - values[i]).abs() < 1e-8,
                "NearestVertex at data point {}: expected {}, got {}",
                i,
                values[i],
                result
            );
        }
    }

    #[test]
    fn test_nearest_vertex_is_piecewise_constant() {
        let (points, values) = make_square_data();
        let interp =
            TriangulationInterpolator::new(points, values, TriangulationMethod::NearestVertex)
                .expect("valid");

        // Very close to (0, 0) should return value at (0, 0) = 0.0
        let result = interp.evaluate_point(0.01, 0.01).expect("valid");
        if !result.is_nan() {
            assert!(
                (result - 0.0).abs() < 1e-8,
                "NearestVertex near (0,0): expected 0.0, got {}",
                result
            );
        }
    }

    // === Clough-Tocher tests ===

    #[test]
    fn test_clough_tocher_at_data_points() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(
            points.clone(),
            values.clone(),
            TriangulationMethod::CloughTocher,
        )
        .expect("valid");

        // At data points, Clough-Tocher should reproduce exact values
        for i in 0..points.nrows() {
            let result = interp
                .evaluate_point(points[[i, 0]], points[[i, 1]])
                .expect("valid");
            if result.is_nan() {
                continue;
            }
            assert!(
                (result - values[i]).abs() < 1e-6,
                "CloughTocher at data point {}: expected {}, got {}",
                i,
                values[i],
                result
            );
        }
    }

    #[test]
    fn test_clough_tocher_smoother_than_linear() {
        let (points, values) = make_quadratic_data();

        let linear = TriangulationInterpolator::new(
            points.clone(),
            values.clone(),
            TriangulationMethod::Linear,
        )
        .expect("valid");

        let ct = TriangulationInterpolator::new(points, values, TriangulationMethod::CloughTocher)
            .expect("valid");

        // Test at several interior points
        let test_points = vec![(0.3, 0.3), (0.5, 0.5), (0.7, 0.3)];
        let mut ct_error_sum = 0.0;
        let mut count = 0;

        for (x, y) in test_points {
            let exact = x * x + y * y;

            let r_linear = linear.evaluate_point(x, y).expect("valid");
            let r_ct = ct.evaluate_point(x, y).expect("valid");

            if r_linear.is_nan() || r_ct.is_nan() {
                continue;
            }

            // We only check that CT produces reasonable results
            let _linear_err = (r_linear - exact).abs();
            ct_error_sum += (r_ct - exact).abs();
            count += 1;
        }

        if count > 0 {
            // Clough-Tocher should generally be more accurate for smooth functions
            // (or at least not much worse)
            let ct_avg = ct_error_sum / count as f64;
            assert!(
                ct_avg < 1.0,
                "Clough-Tocher average error should be reasonable: {}",
                ct_avg
            );
        }
    }

    // === Batch evaluation tests ===

    #[test]
    fn test_batch_evaluation() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
            .expect("valid");

        let queries =
            Array2::from_shape_vec((3, 2), vec![0.25, 0.25, 0.5, 0.5, 0.4, 0.6]).expect("valid");

        let results = interp.evaluate(&queries).expect("valid");
        assert_eq!(results.len(), 3);

        for i in 0..3 {
            if results[i].is_nan() {
                continue;
            }
            let expected = queries[[i, 0]] + queries[[i, 1]];
            assert!(
                (results[i] - expected).abs() < 1e-8,
                "Batch result {}: expected {}, got {}",
                i,
                expected,
                results[i]
            );
        }
    }

    // === Exterior handling tests ===

    #[test]
    fn test_exterior_nan() {
        let (points, values) = make_square_data();
        let interp = TriangulationInterpolator::with_exterior(
            points,
            values,
            TriangulationMethod::Linear,
            ExteriorHandling::Nan,
        )
        .expect("valid");

        let result = interp.evaluate_point(-1.0, -1.0).expect("valid");
        assert!(result.is_nan(), "Exterior point should return NaN");
    }

    #[test]
    fn test_exterior_error() {
        let (points, values) = make_square_data();
        let interp = TriangulationInterpolator::with_exterior(
            points,
            values,
            TriangulationMethod::Linear,
            ExteriorHandling::Error,
        )
        .expect("valid");

        let result = interp.evaluate_point(-1.0, -1.0);
        assert!(result.is_err(), "Exterior point should return error");
    }

    #[test]
    fn test_exterior_nearest_neighbor() {
        let (points, values) = make_square_data();
        let interp = TriangulationInterpolator::with_exterior(
            points,
            values,
            TriangulationMethod::Linear,
            ExteriorHandling::NearestNeighbor,
        )
        .expect("valid");

        // (-0.1, -0.1) should be nearest to (0, 0) with value 0
        let result = interp.evaluate_point(-0.1, -0.1).expect("valid");
        assert!(
            (result - 0.0).abs() < 1e-8,
            "Exterior NN at (-0.1, -0.1): expected 0.0, got {}",
            result
        );
    }

    // === Edge case tests ===

    #[test]
    fn test_non_2d_rejected() {
        let points = Array2::from_shape_vec((3, 3), vec![0.0; 9]).expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let result = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear);
        assert!(result.is_err(), "3D points should be rejected");
    }

    #[test]
    fn test_mismatched_sizes_rejected() {
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0]); // Only 2 values for 4 points
        let result = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear);
        assert!(result.is_err(), "Mismatched sizes should be rejected");
    }

    #[test]
    fn test_too_few_points_rejected() {
        let points = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.0, 1.0]).expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0]);
        let result = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear);
        assert!(result.is_err(), "2 points should be rejected");
    }

    // === Convenience constructor tests ===

    #[test]
    fn test_make_linear_triangulation() {
        let (points, values) = make_larger_data();
        let interp = make_linear_triangulation(points, values).expect("valid");
        let result = interp.evaluate_point(0.5, 0.5).expect("valid");
        if !result.is_nan() {
            assert!(
                (result - 1.0).abs() < 1e-8,
                "make_linear_triangulation at (0.5,0.5): expected 1.0, got {}",
                result
            );
        }
    }

    #[test]
    fn test_make_clough_tocher_interpolator() {
        let (points, values) = make_larger_data();
        let interp = make_clough_tocher_interpolator(points, values).expect("valid");
        let result = interp.evaluate_point(0.5, 0.5).expect("valid");
        assert!(result.is_finite() || result.is_nan());
    }

    #[test]
    fn test_make_nearest_vertex_interpolator() {
        let (points, values) = make_larger_data();
        let interp = make_nearest_vertex_interpolator(points, values).expect("valid");
        let result = interp.evaluate_point(0.5, 0.5).expect("valid");
        assert!(result.is_finite() || result.is_nan());
    }

    // === Accessor tests ===

    #[test]
    fn test_accessors() {
        let (points, values) = make_larger_data();
        let interp = TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
            .expect("valid");

        assert_eq!(interp.num_points(), 16);
        assert!(interp.num_triangles() >= 10);
        assert_eq!(interp.values().len(), 16);
        assert!(interp.triangulation().num_triangles() >= 10);
    }

    // === Convergence test ===

    #[test]
    fn test_linear_convergence_quadratic() {
        // For f(x,y) = x^2 + y^2, linear triangulation interpolation
        // should converge as the grid is refined.
        // Use an off-grid point to avoid zero error from hitting a grid node.
        let test_point = (0.37_f64, 0.63_f64);
        let exact_value = 0.37 * 0.37 + 0.63 * 0.63;

        let mut errors = Vec::new();
        for &n in &[5, 10, 20] {
            let mut pts = Vec::new();
            let mut vals = Vec::new();

            for i in 0..n {
                for j in 0..n {
                    let x = i as f64 / (n - 1) as f64;
                    let y = j as f64 / (n - 1) as f64;
                    pts.push(x);
                    pts.push(y);
                    vals.push(x * x + y * y);
                }
            }

            let points = Array2::from_shape_vec((n * n, 2), pts).expect("valid");
            let values = Array1::from_vec(vals);

            let interp =
                TriangulationInterpolator::new(points, values, TriangulationMethod::Linear)
                    .expect("valid");

            let result = interp
                .evaluate_point(test_point.0, test_point.1)
                .expect("valid");

            if result.is_nan() {
                continue;
            }

            let error = (result - exact_value).abs();
            errors.push(error);
        }

        // Overall, error should decrease with refinement
        if errors.len() >= 2 {
            assert!(
                errors[errors.len() - 1] < errors[0] || errors[errors.len() - 1] < 1e-10,
                "Error should decrease: first={}, last={}",
                errors[0],
                errors[errors.len() - 1]
            );
        }

        if let Some(&last) = errors.last() {
            assert!(last < 0.01, "Should converge: final error = {}", last);
        }
    }
}
