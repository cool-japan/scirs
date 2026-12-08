//! Piecewise-linear interpolation on the Delaunay triangulation in any dimension
//! (`scipy.interpolate.LinearNDInterpolator`).

use super::delaunay_nd::DelaunayNd;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Piecewise-linear interpolant on the Delaunay triangulation of scattered points in
/// `R^d`, `d >= 2` (SciPy: `LinearNDInterpolator`).
///
/// The convex hull of the points is tessellated into simplices (Delaunay triangulation, built
/// by the lifted convex hull, see the module documentation of `triangulation_interp`); inside a
/// simplex the interpolant is the unique affine function through the vertex values.
///
/// * Points on the boundary of the hull and on faces shared by simplices are inside: a query is
///   inside a simplex when its barycentric coordinates are all in `[-eps, 1 + eps]` with
///   `eps = 100 * f64::EPSILON` (SciPy's rule), so queries up to about `2.2e-14` (relative to the
///   simplex) outside the hull still get an (extrapolated) value.
/// * Outside the hull, and for a non-finite query, the result is `fill_value` (NaN by default).
/// * Exactly coincident data points are triangulated once; the **first** occurrence's value is
///   used (as in SciPy).
/// * NaN values propagate to every simplex that has the NaN vertex, even with a barycentric
///   weight of zero (`0 * NaN = NaN`), as in SciPy.
/// * The data must span `R^d` (collinear points in 2-D have no triangulation and give an error)
///   and there must be at least `d + 1` points.
///
/// The calculation is done in `f64` whatever the type `F` of the data.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array1};
/// use scirs2_interpolate::triangulation_interp::LinearNdInterpolator;
///
/// // z = 1 + x + 2y + 3w in 3-D is reproduced exactly inside the hull
/// let points = array![
///     [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]
/// ];
/// let values: Array1<f64> =
///     points.rows().into_iter().map(|p| 1.0 + p[0] + 2.0 * p[1] + 3.0 * p[2]).collect();
/// let interp = LinearNdInterpolator::new(&points.view(), &values, None)?;
/// let v = interp.evaluate_point(&array![0.2, 0.3, 0.1].view())?;
/// assert!((v - (1.0 + 0.2 + 0.6 + 0.3)).abs() < 1e-12);
/// assert!(interp.evaluate_point(&array![2.0, 2.0, 2.0].view())?.is_nan());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct LinearNdInterpolator<F: Float + FromPrimitive + Debug> {
    tri: DelaunayNd,
    values: Vec<f64>,
    fill: F,
}

fn to_f64<F: Float>(v: F, what: &str) -> InterpolateResult<f64> {
    v.to_f64().ok_or_else(|| {
        InterpolateError::invalid_input(format!("{what} is not representable as f64"))
    })
}

impl<F: Float + FromPrimitive + Debug> LinearNdInterpolator<F> {
    /// Builds the triangulation.  `fill_value` is returned outside the convex hull (`None`
    /// means NaN).
    ///
    /// # Errors
    ///
    /// Fewer than `d + 1` points, `d < 2`, non-finite point coordinates, a values array of the
    /// wrong length, points that do not span `R^d`.
    pub fn new(
        points: &ArrayView2<F>,
        values: &Array1<F>,
        fill_value: Option<F>,
    ) -> InterpolateResult<Self> {
        let n = points.nrows();
        let dim = points.ncols();
        if n != values.len() {
            return Err(InterpolateError::invalid_input(format!(
                "Number of points ({n}) does not match number of values ({})",
                values.len()
            )));
        }
        let mut flat = Vec::with_capacity(n * dim);
        for v in points.iter() {
            flat.push(to_f64(*v, "point coordinate")?);
        }
        let tri = DelaunayNd::new(&flat, n, dim)?;
        let mut vals = Vec::with_capacity(n);
        for v in values.iter() {
            vals.push(to_f64(*v, "value")?);
        }
        Ok(Self {
            tri,
            values: vals,
            fill: fill_value.unwrap_or_else(F::nan),
        })
    }

    /// The dimension of the data.
    pub fn ndim(&self) -> usize {
        self.tri.dim()
    }

    /// Number of simplices of the triangulation.
    pub fn num_simplices(&self) -> usize {
        self.tri.n_simplices()
    }

    /// The vertex indices (into the data points) of simplex `s`.
    pub fn simplex(&self, s: usize) -> &[usize] {
        self.tri.simplex(s)
    }

    pub(crate) fn evaluate_from(&self, x: &[f64], start: &mut usize) -> F {
        match self.tri.find_simplex(x, start) {
            None => self.fill,
            Some((s, c)) => {
                let vs = self.tri.simplex(s);
                let mut acc = 0.0;
                for (ci, &v) in c.iter().zip(vs.iter()) {
                    acc += ci * self.values[v];
                }
                F::from_f64(acc).unwrap_or_else(F::nan)
            }
        }
    }

    /// Evaluates at one point (`fill_value` outside the hull).
    ///
    /// # Errors
    ///
    /// The point has the wrong number of coordinates.
    pub fn evaluate_point(&self, x: &ArrayView1<F>) -> InterpolateResult<F> {
        if x.len() != self.ndim() {
            return Err(InterpolateError::dimension_mismatch(
                self.ndim(),
                x.len(),
                "LinearNdInterpolator::evaluate_point",
            ));
        }
        let xs: Vec<f64> = x.iter().map(|v| v.to_f64().unwrap_or(f64::NAN)).collect();
        let mut start = 0;
        Ok(self.evaluate_from(&xs, &mut start))
    }

    /// Evaluates at the rows of `queries` (shape `(m, d)`; `m = 0` gives an empty result).
    ///
    /// # Errors
    ///
    /// The number of columns is not the data dimension.
    pub fn evaluate(&self, queries: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        if queries.ncols() != self.ndim() {
            return Err(InterpolateError::dimension_mismatch(
                self.ndim(),
                queries.ncols(),
                "LinearNdInterpolator::evaluate",
            ));
        }
        let mut out = Array1::from_elem(queries.nrows(), self.fill);
        let mut start = 0;
        let mut xs = vec![0.0; self.ndim()];
        for (i, row) in queries.rows().into_iter().enumerate() {
            for (k, v) in row.iter().enumerate() {
                xs[k] = v.to_f64().unwrap_or(f64::NAN);
            }
            out[i] = self.evaluate_from(&xs, &mut start);
        }
        Ok(out)
    }
}
