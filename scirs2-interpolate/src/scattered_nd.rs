//! N-dimensional scattered data interpolation
//!
//! This module provides interpolation methods for scattered (unstructured) data
//! in arbitrary dimensions. Unlike grid-based methods, scattered data interpolation
//! can handle irregularly placed data points.
//!
//! ## Methods
//!
//! - **Shepard's method** (Inverse Distance Weighting): Weighted average using
//!   inverse distance powers. Works in any dimension. Simple but effective for
//!   smooth data. Convergence rate depends on power parameter.
//!
//! - **Natural neighbor interpolation** (Sibson's method, **2-D only**): exact Sibson
//!   coordinates (the fraction of the Voronoi cell of the query taken from each natural
//!   neighbour).  C1 except at the data points, reproduces linear functions exactly.  NaN
//!   outside the convex hull.  3-D data is an error (not implemented).
//!
//! - **Nearest-neighbor interpolation** (`scipy.interpolate.NearestNDInterpolator`): the value
//!   of the closest data point, found with an exact k-d tree; among equidistant data points the
//!   one with the **smallest index** is returned.  Piecewise constant.
//!
//! - **K-nearest-neighbor averaging**: unweighted mean of the values of the `k` closest points
//!   (in the chosen metric; ties by smallest index).
//!
//! ## Distance Metrics
//!
//! All methods support configurable distance metrics:
//! - Euclidean (L2 norm)
//! - Manhattan (L1 norm)
//! - Chebyshev (L-infinity norm)
//! - Minkowski (Lp norm with configurable p)
//!
//! ## Examples
//!
//! ```rust
//! use scirs2_core::ndarray::{Array1, Array2};
//! use scirs2_interpolate::scattered_nd::{
//!     ScatteredNdInterpolator, ScatteredNdMethod, DistanceMetric,
//! };
//!
//! // 2D scattered data: z = x + y
//! let points = Array2::from_shape_vec((4, 2), vec![
//!     0.0_f64, 0.0,
//!     1.0, 0.0,
//!     0.0, 1.0,
//!     1.0, 1.0,
//! ]).expect("valid shape");
//! let values = Array1::from_vec(vec![0.0_f64, 1.0, 1.0, 2.0]);
//!
//! let interp = ScatteredNdInterpolator::new(
//!     points,
//!     values,
//!     ScatteredNdMethod::Shepard { power: 2.0_f64 },
//!     DistanceMetric::Euclidean,
//! ).expect("valid interpolator");
//!
//! let query = Array1::from_vec(vec![0.5_f64, 0.5]);
//! let result = interp.evaluate_point(&query.view()).expect("valid evaluation");
//! assert!((result - 1.0_f64).abs() < 0.5); // Should be close to 1.0
//! ```

pub(crate) mod exact_kdtree;
mod sibson;

use crate::error::{InterpolateError, InterpolateResult};
use crate::triangulation_interp::delaunay_nd::DelaunayNd;
use exact_kdtree::{ExactKdTree, Norm};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

// ---------------------------------------------------------------------------
// Distance metrics
// ---------------------------------------------------------------------------

/// Distance metric for computing distances between points
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceMetric {
    /// Euclidean distance (L2 norm): sqrt(sum((x_i - y_i)^2))
    Euclidean,
    /// Manhattan distance (L1 norm): sum(|x_i - y_i|)
    Manhattan,
    /// Chebyshev distance (L-infinity norm): max(|x_i - y_i|)
    Chebyshev,
    /// Minkowski distance (Lp norm): (sum(|x_i - y_i|^p))^(1/p)
    Minkowski(f64),
}

impl DistanceMetric {
    fn norm(self) -> Norm {
        match self {
            DistanceMetric::Euclidean => Norm::L2,
            DistanceMetric::Manhattan => Norm::L1,
            DistanceMetric::Chebyshev => Norm::LInf,
            DistanceMetric::Minkowski(p) => Norm::Lp(p),
        }
    }
}

/// Distance between two points (as `f64`) in the given metric
fn distance_f64(a: &[f64], b: &[f64], metric: DistanceMetric) -> f64 {
    metric.norm().distance(a, b)
}

// ---------------------------------------------------------------------------
// Interpolation methods
// ---------------------------------------------------------------------------

/// Interpolation method for scattered N-dimensional data
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScatteredNdMethod {
    /// Shepard's method (Inverse Distance Weighting)
    ///
    /// `f(x) = sum_i f_i / d_i^p / sum_i 1 / d_i^p` with `d_i` the distance (in the chosen
    /// metric) to data point `i`, and `f(x_i) = f_i` exactly at a data point.  The `power`
    /// parameter controls the rate of distance falloff:
    /// - power = 1: linear falloff (more influence from distant points)
    /// - power = 2: quadratic falloff (default, balanced)
    /// - power > 2: sharper falloff (more local behavior)
    Shepard {
        /// Power parameter for inverse distance weighting (must be > 0)
        power: f64,
    },

    /// Modified Shepard's method with local support
    ///
    /// Shepard's formula over only the `num_neighbors` data points closest to the query (in the
    /// chosen metric; ties by smallest index), providing better local behavior and faster
    /// evaluation for large datasets.  Not continuous where the neighbour set changes.
    ModifiedShepard {
        /// Power parameter for inverse distance weighting (must be > 0)
        power: f64,
        /// Number of nearest neighbors to use (0 = use all)
        num_neighbors: usize,
    },

    /// Nearest-neighbor interpolation (`NearestNDInterpolator`)
    ///
    /// Returns the value of the nearest data point (in the chosen metric; among equidistant
    /// points the smallest index).  Produces piecewise constant results.
    NearestNeighbor,

    /// K-nearest-neighbor averaging
    ///
    /// Returns the unweighted average of the k nearest data points (in the chosen metric; ties
    /// by smallest index).
    KNearestNeighbor {
        /// Number of nearest neighbors to average
        k: usize,
    },

    /// Natural neighbor interpolation (Sibson's method)
    ///
    /// Exact Sibson coordinates from the Voronoi diagram.  **2-D data only** (3-D and higher
    /// is an error); the result is NaN outside the convex hull of the data.  The metric is
    /// always Euclidean.
    NaturalNeighbor,
}

// ---------------------------------------------------------------------------
// Main interpolator
// ---------------------------------------------------------------------------

/// N-dimensional scattered data interpolator
///
/// Supports multiple interpolation methods with configurable distance metrics
/// for interpolating scattered data in arbitrary dimensions.  Distances are computed in `f64`.
/// Non-finite data coordinates are rejected; a non-finite query is an error for the
/// neighbour-search methods.
#[derive(Debug, Clone)]
pub struct ScatteredNdInterpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + std::cmp::PartialOrd
        + ordered_float::FloatCore
        + 'static,
> {
    /// Data points, shape (n_points, n_dims)
    points: Array2<F>,
    /// Values at data points, shape (n_points,)
    values: Array1<F>,
    /// Interpolation method
    method: ScatteredNdMethod,
    /// Distance metric
    metric: DistanceMetric,
    /// Exact k-d tree for neighbor searches
    tree: Option<ExactKdTree>,
    /// Data points as f64 (row-major)
    flat: Vec<f64>,
    /// Delaunay triangulation (natural neighbour method)
    triangulation: Option<DelaunayNd>,
    /// Dimensionality of the data
    ndim: usize,
}

impl<
        F: Float
            + FromPrimitive
            + Debug
            + scirs2_core::ndarray::ScalarOperand
            + std::cmp::PartialOrd
            + ordered_float::FloatCore
            + 'static,
    > ScatteredNdInterpolator<F>
{
    /// Create a new scattered N-dimensional interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - Data point coordinates, shape (n_points, n_dims)
    /// * `values` - Values at data points, shape (n_points,)
    /// * `method` - Interpolation method to use
    /// * `metric` - Distance metric for computing distances
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `points` and `values` have incompatible sizes
    /// - `points` is empty or has a non-finite coordinate
    /// - Natural neighbor method is used with dimension other than 2, or the points are
    ///   collinear
    /// - Shepard power parameter is not positive
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        method: ScatteredNdMethod,
        metric: DistanceMetric,
    ) -> InterpolateResult<Self> {
        let n_points = points.nrows();
        let ndim = points.ncols();

        // Validate inputs
        if n_points == 0 {
            return Err(InterpolateError::empty_data("ScatteredNdInterpolator"));
        }

        if n_points != values.len() {
            return Err(InterpolateError::invalid_input(format!(
                "Number of points ({}) does not match number of values ({})",
                n_points,
                values.len()
            )));
        }

        let mut flat = Vec::with_capacity(n_points * ndim);
        for v in points.iter() {
            let x = v.to_f64().unwrap_or(f64::NAN);
            if !x.is_finite() {
                return Err(InterpolateError::invalid_input(
                    "data points must be finite (no NaN or infinity)",
                ));
            }
            flat.push(x);
        }

        // Validate method-specific constraints
        match method {
            ScatteredNdMethod::Shepard { power }
            | ScatteredNdMethod::ModifiedShepard { power, .. } => {
                // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(power > 0.0) || !power.is_finite() {
                    return Err(InterpolateError::invalid_parameter(
                        "power",
                        "> 0",
                        power,
                        "Shepard's method",
                    ));
                }
            }
            ScatteredNdMethod::NaturalNeighbor => {
                if ndim != 2 {
                    return Err(InterpolateError::UnsupportedOperation(format!(
                        "Natural neighbor interpolation is implemented for 2-D data only, got \
                         {}D",
                        ndim
                    )));
                }
                if n_points < 3 {
                    return Err(InterpolateError::insufficient_points(
                        3,
                        n_points,
                        "Natural neighbor interpolation",
                    ));
                }
            }
            ScatteredNdMethod::KNearestNeighbor { k } => {
                if k == 0 {
                    return Err(InterpolateError::invalid_parameter(
                        "k",
                        ">= 1",
                        k,
                        "K-nearest-neighbor interpolation",
                    ));
                }
                if k > n_points {
                    return Err(InterpolateError::invalid_parameter(
                        "k",
                        format!("<= {} (number of data points)", n_points),
                        k,
                        "K-nearest-neighbor interpolation",
                    ));
                }
            }
            ScatteredNdMethod::NearestNeighbor => {}
        }

        if let DistanceMetric::Minkowski(p) = metric {
            // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(p > 0.0) || !p.is_finite() {
                return Err(InterpolateError::invalid_parameter(
                    "p",
                    "> 0",
                    p,
                    "Minkowski distance metric",
                ));
            }
        }

        // Build the k-d tree for methods that need it
        let needs_tree = matches!(
            method,
            ScatteredNdMethod::NearestNeighbor
                | ScatteredNdMethod::KNearestNeighbor { .. }
                | ScatteredNdMethod::ModifiedShepard { .. }
        );
        let tree = if needs_tree {
            Some(ExactKdTree::new(&flat, n_points, ndim))
        } else {
            None
        };
        let triangulation = if method == ScatteredNdMethod::NaturalNeighbor {
            Some(DelaunayNd::new(&flat, n_points, ndim)?)
        } else {
            None
        };

        Ok(Self {
            points,
            values,
            method,
            metric,
            tree,
            flat,
            triangulation,
            ndim,
        })
    }

    /// Evaluate the interpolator at a single query point
    ///
    /// # Arguments
    ///
    /// * `query` - Query point coordinates, shape (n_dims,)
    ///
    /// # Errors
    ///
    /// Returns an error if the query point dimension does not match the data dimension, or
    /// (nearest / k-nearest / modified Shepard) if the query is not finite.
    pub fn evaluate_point(&self, query: &ArrayView1<F>) -> InterpolateResult<F> {
        if query.len() != self.ndim {
            return Err(InterpolateError::dimension_mismatch(
                self.ndim,
                query.len(),
                "ScatteredNdInterpolator::evaluate_point",
            ));
        }
        let q: Vec<f64> = query
            .iter()
            .map(|v| v.to_f64().unwrap_or(f64::NAN))
            .collect();

        match self.method {
            ScatteredNdMethod::Shepard { power } => self.shepard_interpolate(&q, power, None),
            ScatteredNdMethod::ModifiedShepard {
                power,
                num_neighbors,
            } => {
                let k = if num_neighbors == 0 {
                    self.points.nrows()
                } else {
                    num_neighbors.min(self.points.nrows())
                };
                self.shepard_interpolate(&q, power, Some(k))
            }
            ScatteredNdMethod::NearestNeighbor => self.nearest_neighbor_interpolate(&q),
            ScatteredNdMethod::KNearestNeighbor { k } => self.knn_interpolate(&q, k),
            ScatteredNdMethod::NaturalNeighbor => self.natural_neighbor_interpolate(&q),
        }
    }

    /// Evaluate the interpolator at multiple query points
    ///
    /// # Arguments
    ///
    /// * `queries` - Query point coordinates, shape (n_queries, n_dims)
    ///
    /// # Errors
    ///
    /// Returns an error if the query point dimensions do not match the data dimensions.
    pub fn evaluate(&self, queries: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        if queries.ncols() != self.ndim {
            return Err(InterpolateError::dimension_mismatch(
                self.ndim,
                queries.ncols(),
                "ScatteredNdInterpolator::evaluate",
            ));
        }

        let n_queries = queries.nrows();
        let mut result = Array1::zeros(n_queries);

        for i in 0..n_queries {
            let query = queries.row(i);
            result[i] = self.evaluate_point(&query)?;
        }

        Ok(result)
    }

    /// Get the number of data points
    pub fn num_points(&self) -> usize {
        self.points.nrows()
    }

    /// Get the dimensionality of the data
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// Get a reference to the data points
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Get a reference to the values
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    // -----------------------------------------------------------------------
    // Private implementation methods
    // -----------------------------------------------------------------------

    fn value(&self, idx: usize) -> InterpolateResult<F> {
        Ok(self.values[idx])
    }

    fn from_f64(v: f64) -> InterpolateResult<F> {
        F::from_f64(v)
            .ok_or_else(|| InterpolateError::numerical_error("result not representable in F"))
    }

    fn require_finite(q: &[f64]) -> InterpolateResult<()> {
        if q.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "query point must be finite (no NaN or infinity)",
            ));
        }
        Ok(())
    }

    /// Shepard's inverse distance weighting interpolation
    ///
    /// `sum_i f_i d_i^-p / sum_i d_i^-p`, evaluated as `w_i = (d_min / d_i)^p` so that neither
    /// tiny distances nor large powers overflow; exactly at a data point (`d = 0`) the value of
    /// that point (the smallest index among coincident ones) is returned.
    fn shepard_interpolate(
        &self,
        q: &[f64],
        power: f64,
        max_neighbors: Option<usize>,
    ) -> InterpolateResult<F> {
        let n = self.points.nrows();
        let dist_of = |idx: usize| -> f64 {
            distance_f64(
                &self.flat[idx * self.ndim..(idx + 1) * self.ndim],
                q,
                self.metric,
            )
        };
        let candidates: Vec<(usize, f64)> = match (max_neighbors, &self.tree) {
            (Some(k), Some(tree)) if k < n => {
                Self::require_finite(q)?;
                tree.k_nearest(q, k, self.metric.norm())
            }
            _ => (0..n).map(|i| (i, dist_of(i))).collect(),
        };
        let mut dmin = f64::INFINITY;
        let mut imin = 0;
        for &(i, d) in &candidates {
            if d.is_nan() {
                return Self::from_f64(f64::NAN);
            }
            if d < dmin {
                dmin = d;
                imin = i;
            }
        }
        if dmin == 0.0 {
            return self.value(imin);
        }
        if !dmin.is_finite() {
            return Err(InterpolateError::numerical_error(
                "all distances are infinite in Shepard interpolation",
            ));
        }
        let mut sum_w = 0.0;
        let mut sum_wv = 0.0;
        for &(i, d) in &candidates {
            let w = (dmin / d).powf(power);
            sum_w += w;
            sum_wv += w * self.values[i].to_f64().unwrap_or(f64::NAN);
        }
        Self::from_f64(sum_wv / sum_w)
    }

    /// Nearest neighbor interpolation using the exact k-d tree
    fn nearest_neighbor_interpolate(&self, q: &[f64]) -> InterpolateResult<F> {
        Self::require_finite(q)?;
        let tree = self.tree.as_ref().ok_or_else(|| {
            InterpolateError::InvalidState("k-d tree not built for nearest neighbor".to_string())
        })?;
        let (idx, _) = tree
            .nearest(q, self.metric.norm())
            .ok_or_else(|| InterpolateError::InvalidState("empty k-d tree".to_string()))?;
        self.value(idx)
    }

    /// K-nearest-neighbor averaging
    fn knn_interpolate(&self, q: &[f64], k: usize) -> InterpolateResult<F> {
        Self::require_finite(q)?;
        let tree = self.tree.as_ref().ok_or_else(|| {
            InterpolateError::InvalidState("k-d tree not built for KNN".to_string())
        })?;
        let neighbors = tree.k_nearest(q, k, self.metric.norm());
        if neighbors.is_empty() {
            return Err(InterpolateError::numerical_error(
                "No neighbors found for KNN interpolation",
            ));
        }
        let sum: f64 = neighbors
            .iter()
            .map(|&(i, _)| self.values[i].to_f64().unwrap_or(f64::NAN))
            .sum();
        Self::from_f64(sum / neighbors.len() as f64)
    }

    /// Natural neighbor interpolation (Sibson's method, 2-D)
    ///
    /// NaN outside the convex hull of the data.
    fn natural_neighbor_interpolate(&self, q: &[f64]) -> InterpolateResult<F> {
        let tri = self.triangulation.as_ref().ok_or_else(|| {
            InterpolateError::InvalidState("triangulation not built for natural neighbor".into())
        })?;
        let qq = [q[0], q[1]];
        match sibson::coordinates(tri, &qq)? {
            sibson::Sibson::Outside => Self::from_f64(f64::NAN),
            sibson::Sibson::Weights(w) => {
                let mut acc = 0.0;
                for (i, wi) in w {
                    acc += wi * self.values[i].to_f64().unwrap_or(f64::NAN);
                }
                Self::from_f64(acc)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience constructors
// ---------------------------------------------------------------------------

/// Create a Shepard (inverse distance weighting) interpolator
///
/// # Arguments
///
/// * `points` - Data point coordinates, shape (n_points, n_dims)
/// * `values` - Values at data points, shape (n_points,)
/// * `power` - Power parameter for distance weighting (default: 2.0)
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::scattered_nd::make_shepard_interpolator;
///
/// let points = Array2::from_shape_vec((3, 2), vec![
///     0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
/// ]).expect("valid shape");
/// let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
///
/// let interp = make_shepard_interpolator(points, values, 2.0).expect("valid");
/// ```
pub fn make_shepard_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + std::cmp::PartialOrd
        + ordered_float::FloatCore
        + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
    power: f64,
) -> InterpolateResult<ScatteredNdInterpolator<F>> {
    ScatteredNdInterpolator::new(
        points,
        values,
        ScatteredNdMethod::Shepard { power },
        DistanceMetric::Euclidean,
    )
}

/// Create a nearest-neighbor interpolator
///
/// # Arguments
///
/// * `points` - Data point coordinates, shape (n_points, n_dims)
/// * `values` - Values at data points, shape (n_points,)
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::scattered_nd::make_nearest_neighbor_interpolator;
///
/// let points = Array2::from_shape_vec((3, 2), vec![
///     0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
/// ]).expect("valid shape");
/// let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
///
/// let interp = make_nearest_neighbor_interpolator(points, values).expect("valid");
/// ```
pub fn make_nearest_neighbor_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + std::cmp::PartialOrd
        + ordered_float::FloatCore
        + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<ScatteredNdInterpolator<F>> {
    ScatteredNdInterpolator::new(
        points,
        values,
        ScatteredNdMethod::NearestNeighbor,
        DistanceMetric::Euclidean,
    )
}

/// Create a natural neighbor (Sibson) interpolator (2D only)
///
/// # Arguments
///
/// * `points` - Data point coordinates, shape (n_points, 2)
/// * `values` - Values at data points, shape (n_points,)
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::scattered_nd::make_natural_neighbor_nd_interpolator;
///
/// let points = Array2::from_shape_vec((4, 2), vec![
///     0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
/// ]).expect("valid shape");
/// let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0]);
///
/// let interp = make_natural_neighbor_nd_interpolator(points, values).expect("valid");
/// ```
pub fn make_natural_neighbor_nd_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + std::cmp::PartialOrd
        + ordered_float::FloatCore
        + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
) -> InterpolateResult<ScatteredNdInterpolator<F>> {
    ScatteredNdInterpolator::new(
        points,
        values,
        ScatteredNdMethod::NaturalNeighbor,
        DistanceMetric::Euclidean,
    )
}

/// Create a K-nearest-neighbor interpolator
///
/// # Arguments
///
/// * `points` - Data point coordinates, shape (n_points, n_dims)
/// * `values` - Values at data points, shape (n_points,)
/// * `k` - Number of nearest neighbors to average
pub fn make_knn_nd_interpolator<
    F: Float
        + FromPrimitive
        + Debug
        + scirs2_core::ndarray::ScalarOperand
        + std::cmp::PartialOrd
        + ordered_float::FloatCore
        + 'static,
>(
    points: Array2<F>,
    values: Array1<F>,
    k: usize,
) -> InterpolateResult<ScatteredNdInterpolator<F>> {
    ScatteredNdInterpolator::new(
        points,
        values,
        ScatteredNdMethod::KNearestNeighbor { k },
        DistanceMetric::Euclidean,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_distance<F: Float>(
        a: &ArrayView1<F>,
        b: &ArrayView1<F>,
        metric: DistanceMetric,
    ) -> f64 {
        let x: Vec<f64> = a.iter().map(|v| v.to_f64().unwrap_or(f64::NAN)).collect();
        let y: Vec<f64> = b.iter().map(|v| v.to_f64().unwrap_or(f64::NAN)).collect();
        distance_f64(&x, &y, metric)
    }
    use scirs2_core::ndarray::{array, Array2};

    fn make_test_data_2d() -> (Array2<f64>, Array1<f64>) {
        // z = x + y
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 1.0]);
        (points, values)
    }

    fn make_test_data_3d() -> (Array2<f64>, Array1<f64>) {
        // z = x + y + z
        let points = Array2::from_shape_vec(
            (5, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5,
            ],
        )
        .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 1.0, 1.5]);
        (points, values)
    }

    fn make_test_data_5d() -> (Array2<f64>, Array1<f64>) {
        // High-dimensional test data
        let points = Array2::from_shape_vec(
            (6, 5),
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, // origin
                1.0, 0.0, 0.0, 0.0, 0.0, // along dim 0
                0.0, 1.0, 0.0, 0.0, 0.0, // along dim 1
                0.0, 0.0, 1.0, 0.0, 0.0, // along dim 2
                0.0, 0.0, 0.0, 1.0, 0.0, // along dim 3
                0.0, 0.0, 0.0, 0.0, 1.0, // along dim 4
            ],
        )
        .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        (points, values)
    }

    // === Shepard's method tests ===

    #[test]
    fn test_shepard_exact_at_data_points() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // Should reproduce exact values at data points
        for i in 0..points.nrows() {
            let query = points.row(i);
            let result = interp.evaluate_point(&query).expect("valid evaluation");
            assert!(
                (result - values[i]).abs() < 1e-10,
                "Shepard should reproduce exact values at data points: got {}, expected {}",
                result,
                values[i]
            );
        }
    }

    #[test]
    fn test_shepard_interpolation_2d() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // Interpolate at center of domain
        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        // For z = x + y, expect approximately 1.0 at (0.5, 0.5)
        assert!(
            (result - 1.0).abs() < 0.3,
            "Expected ~1.0 at (0.5, 0.5), got {}",
            result
        );
    }

    #[test]
    fn test_shepard_3d() {
        let (points, values) = make_test_data_3d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        // Should be close to 1.5
        assert!(
            (result - 1.5).abs() < 0.5,
            "Expected ~1.5 at (0.5, 0.5, 0.5), got {}",
            result
        );
    }

    #[test]
    fn test_shepard_5d() {
        let (points, values) = make_test_data_5d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // At the origin, should return 0.0 (exact data point)
        let query = array![0.0, 0.0, 0.0, 0.0, 0.0];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            result.abs() < 1e-10,
            "Expected 0.0 at origin, got {}",
            result
        );
    }

    #[test]
    fn test_shepard_different_powers() {
        let (points, values) = make_test_data_2d();
        let query = array![0.25, 0.25];

        // Power 1: more global influence
        let interp1 = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::Shepard { power: 1.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid");
        let r1 = interp1.evaluate_point(&query.view()).expect("valid");

        // Power 4: more local influence
        let interp4 = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 4.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid");
        let r4 = interp4.evaluate_point(&query.view()).expect("valid");

        // With higher power, result should be closer to the nearest data point value
        // (0.0 at origin, which is the nearest point to (0.25, 0.25))
        assert!(
            r4.abs() < r1.abs() || (r4 - r1).abs() < 0.5,
            "Higher power should produce more local results: p=1: {}, p=4: {}",
            r1,
            r4
        );
    }

    // === Modified Shepard tests ===

    #[test]
    fn test_modified_shepard() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::ModifiedShepard {
                power: 2.0,
                num_neighbors: 3,
            },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        // Should be a reasonable interpolated value
        assert!(
            result > -1.0 && result < 3.0,
            "Modified Shepard result out of range: {}",
            result
        );
    }

    // === Nearest neighbor tests ===

    #[test]
    fn test_nearest_neighbor_exact() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::NearestNeighbor,
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // At data points, should return exact values
        for i in 0..points.nrows() {
            let query = points.row(i);
            let result = interp.evaluate_point(&query).expect("valid evaluation");
            assert!(
                (result - values[i]).abs() < 1e-10,
                "NN should return exact value at data point {}",
                i
            );
        }
    }

    #[test]
    fn test_nearest_neighbor_between_points() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::NearestNeighbor,
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // Query close to (0,0) - should return 0.0
        let query = array![0.1, 0.1];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            (result - 0.0).abs() < 1e-10,
            "Expected 0.0 near (0,0), got {}",
            result
        );

        // Query close to (1,1) - should return 2.0
        let query = array![0.9, 0.9];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            (result - 2.0).abs() < 1e-10,
            "Expected 2.0 near (1,1), got {}",
            result
        );
    }

    // === KNN tests ===

    #[test]
    fn test_knn_interpolation() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::KNearestNeighbor { k: 3 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        // Average of 3 nearest neighbors to (0.5, 0.5)
        // The nearest is (0.5, 0.5) itself with value 1.0
        assert!(
            result > 0.0 && result < 2.5,
            "KNN result out of range: {}",
            result
        );
    }

    #[test]
    fn test_knn_k_equals_1_is_nearest_neighbor() {
        let (points, values) = make_test_data_2d();

        let interp_nn = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::NearestNeighbor,
            DistanceMetric::Euclidean,
        )
        .expect("valid");

        let interp_knn = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::KNearestNeighbor { k: 1 },
            DistanceMetric::Euclidean,
        )
        .expect("valid");

        let query = array![0.3, 0.7];
        let r_nn = interp_nn.evaluate_point(&query.view()).expect("valid");
        let r_knn = interp_knn.evaluate_point(&query.view()).expect("valid");

        assert!(
            (r_nn - r_knn).abs() < 1e-10,
            "KNN(k=1) should equal NN: NN={}, KNN={}",
            r_nn,
            r_knn
        );
    }

    // === Natural neighbor tests ===

    #[test]
    fn test_natural_neighbor_2d() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::NaturalNeighbor,
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        // Should be close to 1.0 for z = x + y
        assert!(
            (result - 1.0).abs() < 0.5,
            "Natural neighbor should be ~1.0 at (0.5, 0.5), got {}",
            result
        );
    }

    #[test]
    fn test_natural_neighbor_3d_is_not_implemented() {
        // Sibson coordinates are implemented in 2-D only; 3-D is an explicit error (it used to
        // be accepted and silently computed an ad-hoc inverse-distance weighting)
        let (points, values) = make_test_data_3d();
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::NaturalNeighbor,
            DistanceMetric::Euclidean,
        );
        assert!(matches!(
            result,
            Err(InterpolateError::UnsupportedOperation(_))
        ));
    }

    #[test]
    fn test_natural_neighbor_rejects_high_dim() {
        let (points, values) = make_test_data_5d();
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::NaturalNeighbor,
            DistanceMetric::Euclidean,
        );
        assert!(result.is_err(), "Natural neighbor should reject 5D data");
    }

    // === Distance metric tests ===

    #[test]
    fn test_distance_euclidean() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 4.0];
        let d = compute_distance::<f64>(&a.view(), &b.view(), DistanceMetric::Euclidean);
        assert!(
            (d - 5.0).abs() < 1e-10,
            "Euclidean: expected 5.0, got {}",
            d
        );
    }

    #[test]
    fn test_distance_manhattan() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 4.0];
        let d = compute_distance::<f64>(&a.view(), &b.view(), DistanceMetric::Manhattan);
        assert!(
            (d - 7.0).abs() < 1e-10,
            "Manhattan: expected 7.0, got {}",
            d
        );
    }

    #[test]
    fn test_distance_chebyshev() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 4.0];
        let d = compute_distance::<f64>(&a.view(), &b.view(), DistanceMetric::Chebyshev);
        assert!(
            (d - 4.0).abs() < 1e-10,
            "Chebyshev: expected 4.0, got {}",
            d
        );
    }

    #[test]
    fn test_distance_minkowski_p2_equals_euclidean() {
        let a = array![1.0, 2.0, 3.0];
        let b = array![4.0, 5.0, 6.0];
        let d_euc = compute_distance::<f64>(&a.view(), &b.view(), DistanceMetric::Euclidean);
        let d_mink = compute_distance::<f64>(&a.view(), &b.view(), DistanceMetric::Minkowski(2.0));
        assert!(
            (d_euc - d_mink).abs() < 1e-10,
            "Minkowski(2) should equal Euclidean: {} vs {}",
            d_euc,
            d_mink
        );
    }

    #[test]
    fn test_shepard_with_manhattan_metric() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Manhattan,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            result > 0.0 && result < 2.5,
            "Manhattan Shepard result out of range: {}",
            result
        );
    }

    #[test]
    fn test_shepard_with_chebyshev_metric() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Chebyshev,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            result > 0.0 && result < 2.5,
            "Chebyshev Shepard result out of range: {}",
            result
        );
    }

    // === Batch evaluation tests ===

    #[test]
    fn test_batch_evaluation() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let queries = Array2::from_shape_vec((3, 2), vec![0.25, 0.25, 0.5, 0.5, 0.75, 0.75])
            .expect("valid shape");
        let results = interp.evaluate(&queries.view()).expect("valid evaluation");

        assert_eq!(results.len(), 3);
        for i in 0..3 {
            assert!(
                results[i] > -1.0 && results[i] < 3.0,
                "Batch result {} out of range: {}",
                i,
                results[i]
            );
        }
    }

    // === Edge case tests ===

    #[test]
    fn test_empty_points_rejected() {
        let points = Array2::<f64>::zeros((0, 2));
        let values = Array1::<f64>::zeros(0);
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        );
        assert!(result.is_err(), "Empty points should be rejected");
    }

    #[test]
    fn test_mismatched_points_values_rejected() {
        let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0]); // Only 2 values for 3 points
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        );
        assert!(
            result.is_err(),
            "Mismatched points/values should be rejected"
        );
    }

    #[test]
    fn test_invalid_power_rejected() {
        let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: -1.0 },
            DistanceMetric::Euclidean,
        );
        assert!(result.is_err(), "Negative power should be rejected");
    }

    #[test]
    fn test_invalid_k_rejected() {
        let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::KNearestNeighbor { k: 0 },
            DistanceMetric::Euclidean,
        );
        assert!(result.is_err(), "k=0 should be rejected");
    }

    #[test]
    fn test_wrong_dimension_query_rejected() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        let query = array![0.5, 0.5, 0.5]; // 3D query for 2D data
        let result = interp.evaluate_point(&query.view());
        assert!(result.is_err(), "Wrong dimension query should be rejected");
    }

    #[test]
    fn test_single_point_data() {
        let points = Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).expect("valid shape");
        let values = Array1::from_vec(vec![42.0]);
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // At the data point
        let query = array![1.0, 1.0];
        let result = interp
            .evaluate_point(&query.view())
            .expect("valid evaluation");
        assert!(
            (result - 42.0).abs() < 1e-10,
            "Single point: expected 42.0, got {}",
            result
        );
    }

    // === Convergence tests ===

    #[test]
    fn test_shepard_reproduces_linear_function() {
        // For a linear function z = 2x + 3y + 1, Shepard's method should
        // give reasonable approximations (not exact due to method limitations)
        let mut pts = Vec::new();
        let mut vals = Vec::new();

        for i in 0..5 {
            for j in 0..5 {
                let x = i as f64 * 0.25;
                let y = j as f64 * 0.25;
                pts.push(x);
                pts.push(y);
                vals.push(2.0 * x + 3.0 * y + 1.0);
            }
        }

        let points = Array2::from_shape_vec((25, 2), pts).expect("valid shape");
        let values = Array1::from_vec(vals);
        let interp = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        // Test at several interior points
        let test_points = vec![(0.3, 0.3), (0.6, 0.4), (0.8, 0.2)];
        for (x, y) in test_points {
            let query = array![x, y];
            let result = interp
                .evaluate_point(&query.view())
                .expect("valid evaluation");
            let expected = 2.0 * x + 3.0 * y + 1.0;
            assert!(
                (result - expected).abs() < 0.5,
                "Shepard linear function: at ({}, {}), expected {}, got {}",
                x,
                y,
                expected,
                result
            );
        }
    }

    // === Accessor tests ===

    #[test]
    fn test_accessors() {
        let (points, values) = make_test_data_2d();
        let interp = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Euclidean,
        )
        .expect("valid interpolator");

        assert_eq!(interp.num_points(), 5);
        assert_eq!(interp.ndim(), 2);
        assert_eq!(interp.points().nrows(), 5);
        assert_eq!(interp.values().len(), 5);
    }

    #[test]
    fn test_invalid_minkowski_p_rejected() {
        let points = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
            .expect("valid shape");
        let values = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let result = ScatteredNdInterpolator::new(
            points,
            values,
            ScatteredNdMethod::Shepard { power: 2.0 },
            DistanceMetric::Minkowski(-1.0),
        );
        assert!(result.is_err(), "Negative Minkowski p should be rejected");
    }

    // === Convenience constructor tests ===

    #[test]
    fn test_make_shepard_interpolator() {
        let (points, values) = make_test_data_2d();
        let interp = make_shepard_interpolator(points, values, 2.0).expect("valid");
        let query = array![0.5, 0.5];
        let result = interp.evaluate_point(&query.view()).expect("valid");
        assert!(result.is_finite());
    }

    #[test]
    fn test_make_nearest_neighbor_interpolator() {
        let (points, values) = make_test_data_2d();
        let interp = make_nearest_neighbor_interpolator(points, values).expect("valid");
        let query = array![0.1, 0.1];
        let result = interp.evaluate_point(&query.view()).expect("valid");
        assert!((result - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_make_knn_nd_interpolator() {
        let (points, values) = make_test_data_2d();
        let interp = make_knn_nd_interpolator(points, values, 3).expect("valid");
        let query = array![0.5, 0.5];
        let result = interp.evaluate_point(&query.view()).expect("valid");
        assert!(result.is_finite());
    }

    #[test]
    fn test_make_natural_neighbor_nd_interpolator() {
        let (points, values) = make_test_data_2d();
        let interp = make_natural_neighbor_nd_interpolator(points, values).expect("valid");
        let query = array![0.5, 0.5];
        let result = interp.evaluate_point(&query.view()).expect("valid");
        assert!(result.is_finite());
    }
}
