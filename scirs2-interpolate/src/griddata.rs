//! Grid data interpolation - SciPy-compatible griddata implementation
//!
//! This module provides the `griddata` function, which interpolates unstructured
//! data to a regular grid or arbitrary points
//! (`scipy.interpolate.griddata`).
//!
//! | [`GriddataMethod`] | SciPy `method` | what it computes |
//! |---|---|---|
//! | `Nearest` | `"nearest"` | the value of the closest data point (`NearestNDInterpolator`, `cKDTree`); in 1-D `interp1d(kind="nearest")` with extrapolation |
//! | `Linear` | `"linear"` | piecewise-linear interpolation on the Delaunay triangulation (`LinearNDInterpolator`) in 2-D and higher; in 1-D `interp1d(kind="linear")` |
//! | `Cubic` | `"cubic"` | 2-D: the C1 Clough-Tocher interpolant (`CloughTocher2DInterpolator`); 1-D: the not-a-knot cubic spline of `interp1d(kind="cubic")`; **any other dimension is an error** |
//! | `Rbf`, `RbfCubic`, `RbfThinPlate` | none | radial basis function interpolation (a scirs2 extension) |
//!
//! Unlike SciPy, `rescale` is not offered (the points are never rescaled to the unit cube).
//!
//! # Examples
//!
//! ```
//! use scirs2_core::ndarray::{array, Array2};
//! use scirs2_interpolate::griddata::{griddata, GriddataMethod};
//!
//! // Scattered data points
//! let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
//! let values = array![0.0, 1.0, 1.0, 2.0];
//!
//! // Grid to interpolate onto
//! let xi = array![[0.5, 0.5], [0.25, 0.75]];
//!
//! // Interpolate using linear method
//! let result = griddata(&points.view(), &values.view(), &xi.view(),
//!                       GriddataMethod::Linear, None, None)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::advanced::rbf::{RBFInterpolator, RBFKernel};
use crate::error::{InterpolateError, InterpolateResult};
use crate::scattered_nd::exact_kdtree::{ExactKdTree, Norm};
use crate::spline::{interp1d_scipy_with, Interp1dFill};
use crate::triangulation_interp::{
    ExteriorHandling, LinearNdInterpolator, TriangulationInterpolator, TriangulationMethod,
};
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, Range};

/// Interpolation methods available for griddata
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GriddataMethod {
    /// Linear interpolation using Delaunay triangulation (`method="linear"`)
    Linear,
    /// Nearest neighbor interpolation (`method="nearest"`); ties between equidistant data
    /// points go to the one with the smaller index
    Nearest,
    /// Cubic interpolation (`method="cubic"`): the Clough-Tocher C1 interpolant for 2-D data,
    /// the not-a-knot cubic spline for 1-D data; an error for other dimensions
    Cubic,
    /// Radial basis function interpolation with linear kernel
    Rbf,
    /// Radial basis function interpolation with cubic kernel
    RbfCubic,
    /// Radial basis function interpolation with thin plate spline
    RbfThinPlate,
}

/// Interpolate unstructured D-dimensional data to arbitrary points.
///
/// This function provides a SciPy-compatible interface for interpolating
/// scattered data points to a regular grid or arbitrary query points
/// (`scipy.interpolate.griddata(points, values, xi, method, fill_value)`).
///
/// # Arguments
///
/// * `points` - Data point coordinates with shape (n_points, n_dims)
/// * `values` - Data values at each point with shape (n_points,)  
/// * `xi` - Points at which to interpolate data with shape (n_queries, n_dims); an empty
///   `xi` gives an empty result
/// * `method` - Interpolation method to use
/// * `fill_value` - Value to use for query points outside the convex hull of the data (None
///   uses NaN).  Only the triangulation-based methods (`Linear`, and `Cubic` in 2-D) and the 1-D
///   `Linear` / `Cubic` have an "outside" and honour it (a non-finite query point of the
///   triangulation-based methods also gets `fill_value`).  `Nearest` is defined everywhere
///   (and, in 1-D, extrapolates by the nearest end value) and the RBF methods extrapolate the
///   fitted radial basis function, so they ignore `fill_value`.
///
/// # Dimensions
///
/// * `Linear`: any dimension >= 1; 1-D is linear interpolation of the sorted data, and
///   dimension >= 2 uses the Delaunay triangulation (at least `d + 1` points spanning the
///   space are needed, otherwise an error, e.g. for collinear points in 2-D).
/// * `Cubic`: 1-D (>= 4 distinct points) and 2-D (>= 3 points spanning the plane); an
///   [`InterpolateError::UnsupportedOperation`] for 3-D and higher.  There is **no** fall-back
///   to a radial basis function (use the `Rbf*` methods explicitly).
/// * `Nearest`: any dimension, at least one point.
///
/// # Duplicates and non-finite data
///
/// Exactly coincident data points are used once (the first occurrence's value) by `Linear` and
/// `Cubic` in 2-D and higher, as in SciPy; in 1-D `Linear` / `Nearest` keep the first
/// occurrence and `Cubic` reports an error (strictly increasing abscissae are required).
/// Non-finite point coordinates are an error.  Non-finite query points give `fill_value`
/// (`Linear`, `Cubic` in 2-D) and are an error for `Nearest` (N-D).  NaN data values propagate
/// into the simplices that have the NaN vertex.
///
/// # Returns
///
/// Array of interpolated values with shape (n_queries,)
///
/// # Errors
///
/// * `ShapeMismatch` - If input arrays have incompatible shapes
/// * `InvalidParameter` - If method parameters are invalid
/// * `ComputationFailed` - If interpolation setup fails
///
/// # Examples
///
/// ## Basic usage with scattered 2D data
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::griddata::{griddata, GriddataMethod};
///
/// // Scattered data: z = x² + y²
/// let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
/// let values = array![0.0, 1.0, 1.0, 2.0, 0.5];
///
/// // Query points
/// let xi = array![[0.25, 0.25], [0.75, 0.75]];
///
/// // Linear interpolation
/// let result = griddata(&points.view(), &values.view(), &xi.view(),
///                       GriddataMethod::Linear, None, None)?;
///
/// println!("Interpolated values: {:?}", result);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Using different interpolation methods
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::griddata::{griddata, GriddataMethod};
///
/// let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
/// let values = array![0.0, 1.0, 1.0];
/// let xi = array![[0.5, 0.5]];
///
/// // Compare different methods
/// let linear = griddata(&points.view(), &values.view(), &xi.view(),
///                      GriddataMethod::Linear, None, None)?;
/// let nearest = griddata(&points.view(), &values.view(), &xi.view(),
///                       GriddataMethod::Nearest, None, None)?;
/// let rbf = griddata(&points.view(), &values.view(), &xi.view(),
///                    GriddataMethod::Rbf, None, None)?;
///
/// println!("Linear: {}, Nearest: {}, RBF: {}", linear[0], nearest[0], rbf[0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Performance Notes
///
/// - **Linear / Cubic (2-D)**: the triangulation is built once, O(n log n) typical for
///   well-distributed points, then a walk through the triangulation per query
/// - **Nearest**: k-d tree, O(n log n) setup, O(log n) per query
/// - **RBF methods**: Slow setup O(n³), medium evaluation O(n)
///
/// For large datasets (n > 1000), consider using FastRBF or other approximation methods.
pub fn griddata<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    method: GriddataMethod,
    fill_value: Option<F>,
    workers: Option<usize>,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + Display
        + AddAssign
        + std::ops::SubAssign
        + std::fmt::LowerExp
        + std::ops::MulAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Decide whether to use parallel or serial execution
    let use_parallel = match workers {
        Some(1) => false, // Explicitly requested serial execution
        Some(_) => true,  // Explicitly requested parallel execution with n > 1 workers
        None => {
            // Automatic decision based on dataset size
            // Use parallel for large datasets (threshold based on empirical testing)
            let n_points = points.nrows();
            let n_queries = xi.nrows();
            n_queries >= 100 && n_points >= 50
        }
    };
    let config = match workers {
        Some(n_workers) => crate::parallel::ParallelConfig::new().with_workers(n_workers),
        None => crate::parallel::ParallelConfig::new(),
    };
    griddata_dispatch(
        points,
        values,
        xi,
        method,
        fill_value,
        use_parallel,
        &config,
    )
}

/// Parallel version of griddata for large datasets
///
/// This function provides the same functionality as `griddata` (the results are identical) but
/// uses parallel processing to speed up interpolation for large query sets. The interpolation
/// setup (triangulation, k-d tree, RBF fitting) is done once, then queries are processed
/// in parallel chunks.
///
/// # Arguments
///
/// * `points` - Data point coordinates with shape (n_points, n_dims)
/// * `values` - Data values at each point with shape (n_points,)  
/// * `xi` - Points at which to interpolate data with shape (n_queries, n_dims)
/// * `method` - Interpolation method to use
/// * `fill_value` - Value to use for query points outside the convex hull of the data (None
///   uses NaN); see [`griddata`] for which methods honour it
/// * `workers` - Number of worker threads to use (None = automatic)
///
/// # Returns
///
/// Array of interpolated values with shape (n_queries,)
///
/// # Performance
///
/// The parallel version provides significant speedup for:
/// - Large query sets (n_queries > 1000)
/// - Expensive interpolation methods (RBF, Cubic)
/// - High-dimensional data (n_dims > 3)
///
/// For small query sets (< 100 points), the overhead may make it slower than
/// the standard `griddata` function, so those are evaluated serially.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::griddata::{griddata_parallel, GriddataMethod};
///
/// // Large dataset interpolation
/// let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
/// let values = array![0.0, 1.0, 1.0, 2.0];
///
/// // Many query points
/// let mut xi_vec = Vec::new();
/// for i in 0..1000 {
///     let x = (i as f64) / 1000.0;
///     xi_vec.extend_from_slice(&[x, x]);
/// }
/// let xi = Array2::from_shape_vec((1000, 2), xi_vec).expect("Operation failed");
///
/// // Use 4 worker threads for parallel interpolation
/// let result = griddata_parallel(&points.view(), &values.view(), &xi.view(),
///                                GriddataMethod::Linear, None, Some(4))?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn griddata_parallel<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    method: GriddataMethod,
    fill_value: Option<F>,
    workers: Option<usize>,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + Send
        + Sync
        + Display
        + AddAssign
        + std::ops::SubAssign
        + std::fmt::LowerExp
        + std::ops::MulAssign
        + std::ops::DivAssign
        + 'static,
{
    // Set up parallel configuration
    let parallel_config = if let Some(n_workers) = workers {
        crate::parallel::ParallelConfig::new().with_workers(n_workers)
    } else {
        crate::parallel::ParallelConfig::new()
    };
    // For small query sets the overhead is not worth it
    let use_parallel = xi.nrows() >= 100;
    griddata_dispatch(
        points,
        values,
        xi,
        method,
        fill_value,
        use_parallel,
        &parallel_config,
    )
}

fn griddata_dispatch<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    method: GriddataMethod,
    fill_value: Option<F>,
    use_parallel: bool,
    config: &crate::parallel::ParallelConfig,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + Display
        + AddAssign
        + std::ops::SubAssign
        + std::fmt::LowerExp
        + std::ops::MulAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    validate_griddata_inputs(points, values, xi)?;
    match method {
        GriddataMethod::Linear | GriddataMethod::Nearest | GriddataMethod::Cubic => {
            griddata_scipy_methods(points, values, xi, method, fill_value, use_parallel, config)
        }
        GriddataMethod::Rbf | GriddataMethod::RbfCubic | GriddataMethod::RbfThinPlate => {
            // the RBF fit needs at least d + 1 points
            if points.nrows() < points.ncols() + 1 {
                return Err(InterpolateError::invalid_input(format!(
                    "Need at least {} points for {}-dimensional interpolation, got {}",
                    points.ncols() + 1,
                    points.ncols(),
                    points.nrows()
                )));
            }
            let kernel = match method {
                GriddataMethod::Rbf => RBFKernel::Linear,
                GriddataMethod::RbfCubic => RBFKernel::Cubic,
                _ => RBFKernel::ThinPlateSpline,
            };
            if use_parallel && xi.nrows() >= 100 {
                griddata_rbf_parallel(points, values, xi, kernel, fill_value, config)
            } else {
                griddata_rbf(points, values, xi, kernel, fill_value)
            }
        }
    }
}

/// Evaluates `eval_range` over chunks of the query rows (in parallel when asked to) and
/// concatenates the results in order.
fn evaluate_in_chunks<F, G>(
    n_queries: usize,
    use_parallel: bool,
    cost: f64,
    config: &crate::parallel::ParallelConfig,
    eval_range: G,
) -> InterpolateResult<Array1<F>>
where
    F: Float + Send + Sync,
    G: Fn(Range<usize>) -> InterpolateResult<Vec<F>> + Send + Sync,
{
    use scirs2_core::parallel_ops::*;

    if !use_parallel || n_queries == 0 {
        return Ok(Array1::from_vec(eval_range(0..n_queries)?));
    }
    let chunk = crate::parallel::estimate_chunk_size(n_queries, cost, config).max(1);
    let ranges: Vec<Range<usize>> = (0..n_queries)
        .step_by(chunk)
        .map(|start| start..(start + chunk).min(n_queries))
        .collect();
    let parts: Result<Vec<Vec<F>>, InterpolateError> =
        ranges.into_par_iter().map(eval_range).collect();
    Ok(Array1::from_vec(parts?.into_iter().flatten().collect()))
}

fn to_f64_vec<F: Float>(
    values: impl Iterator<Item = F>,
    what: &str,
) -> InterpolateResult<Vec<f64>> {
    values
        .map(|v| {
            v.to_f64().ok_or_else(|| {
                InterpolateError::invalid_input(format!("{what} is not representable as f64"))
            })
        })
        .collect()
}

/// `Linear`, `Nearest` and `Cubic`: the SciPy methods.
fn griddata_scipy_methods<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    method: GriddataMethod,
    fill_value: Option<F>,
    use_parallel: bool,
    config: &crate::parallel::ParallelConfig,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + Clone + Send + Sync + 'static,
{
    let dim = points.ncols();
    let fill = fill_value.unwrap_or_else(F::nan);
    let n_queries = xi.nrows();

    if dim == 1 {
        return griddata_1d(points, values, xi, method, fill);
    }

    match method {
        GriddataMethod::Nearest => {
            let flat = to_f64_vec(points.iter().copied(), "point coordinate")?;
            if flat.iter().any(|v| !v.is_finite()) {
                return Err(InterpolateError::invalid_input(
                    "data must be finite, check for nan or inf values",
                ));
            }
            let tree = ExactKdTree::new(&flat, points.nrows(), dim);
            evaluate_in_chunks(n_queries, use_parallel, 1.0, config, |range| {
                let mut out = Vec::with_capacity(range.len());
                for i in range {
                    let q = to_f64_vec(xi.row(i).iter().copied(), "query coordinate")?;
                    if q.iter().any(|v| !v.is_finite()) {
                        return Err(InterpolateError::invalid_input(
                            "'x' must be finite, check for nan or inf values",
                        ));
                    }
                    let (idx, _) = tree.nearest(&q, Norm::L2).ok_or_else(|| {
                        InterpolateError::invalid_input("At least one data point is required")
                    })?;
                    out.push(values[idx]);
                }
                Ok(out)
            })
        }
        GriddataMethod::Linear => {
            let owned_values = values.to_owned();
            let interp = LinearNdInterpolator::new(points, &owned_values, Some(fill))?;
            evaluate_in_chunks(n_queries, use_parallel, 2.0, config, |range| {
                let block = xi.slice(s![range.start..range.end, ..]);
                Ok(interp.evaluate(&block)?.to_vec())
            })
        }
        GriddataMethod::Cubic => {
            if dim != 2 {
                return Err(InterpolateError::UnsupportedOperation(format!(
                    "Unknown interpolation method 'cubic' for {dim} dimensional data: cubic \
                     griddata is available for 1-D and 2-D data only (use an RBF method for \
                     higher dimensions)"
                )));
            }
            let interp = TriangulationInterpolator::with_exterior(
                points.to_owned(),
                values.to_owned(),
                TriangulationMethod::CloughTocher,
                ExteriorHandling::Nan,
            )?;
            evaluate_in_chunks(n_queries, use_parallel, 5.0, config, |range| {
                let block = xi.slice(s![range.start..range.end, ..]);
                Ok(interp.evaluate_with_fill(&block, fill)?.to_vec())
            })
        }
        // handled by the caller
        GriddataMethod::Rbf | GriddataMethod::RbfCubic | GriddataMethod::RbfThinPlate => Err(
            InterpolateError::invalid_input("not a SciPy griddata method"),
        ),
    }
}

/// One-dimensional `griddata`: SciPy sorts the data and calls `interp1d(kind=method,
/// bounds_error=False, fill_value=fill_value)`, with `fill_value="extrapolate"` for `nearest`.
fn griddata_1d<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    method: GriddataMethod,
    fill: F,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Clone,
{
    let x_all = to_f64_vec(points.column(0).iter().copied(), "point coordinate")?;
    let y_all = to_f64_vec(values.iter().copied(), "value")?;
    if x_all.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "data must be finite, check for nan or inf values",
        ));
    }
    // stable sort by x, as np.argsort(kind="mergesort")
    let mut order: Vec<usize> = (0..x_all.len()).collect();
    order.sort_by(|&a, &b| {
        x_all[a]
            .partial_cmp(&x_all[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut xs: Vec<f64> = Vec::with_capacity(order.len());
    let mut ys: Vec<f64> = Vec::with_capacity(order.len());
    for &i in &order {
        // duplicated abscissae: keep the first occurrence (cubic then fails below)
        if method != GriddataMethod::Cubic && xs.last() == Some(&x_all[i]) {
            continue;
        }
        xs.push(x_all[i]);
        ys.push(y_all[i]);
    }
    let (kind, fill_mode) = match method {
        GriddataMethod::Linear => (
            "linear",
            Interp1dFill::Value(fill.to_f64().unwrap_or(f64::NAN)),
        ),
        GriddataMethod::Cubic => (
            "cubic",
            Interp1dFill::Value(fill.to_f64().unwrap_or(f64::NAN)),
        ),
        _ => ("nearest", Interp1dFill::Extrapolate),
    };
    let x_arr = Array1::from_vec(xs);
    let y_arr = Array1::from_vec(ys);
    let evaluator = interp1d_scipy_with(
        &x_arr.view(),
        &y_arr.view(),
        kind,
        Some(false),
        fill_mode,
        true,
    )?;
    let queries = Array1::from_vec(to_f64_vec(
        xi.column(0).iter().copied(),
        "query coordinate",
    )?);
    let out = evaluator(&queries.view())?;
    Ok(out
        .iter()
        .map(|v| F::from_f64(*v).unwrap_or_else(F::nan))
        .collect())
}

/// Validate input arrays for griddata
fn validate_griddata_inputs<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
) -> InterpolateResult<()>
where
    F: Float + Debug,
{
    // Check that points and values have compatible shapes
    if points.nrows() != values.len() {
        return Err(InterpolateError::shape_mismatch(
            format!("points.nrows() = {}", points.nrows()),
            format!("values.len() = {}", values.len()),
            "griddata input validation",
        ));
    }

    // Check that xi has the same number of dimensions as points
    if points.ncols() != xi.ncols() {
        return Err(InterpolateError::shape_mismatch(
            format!("points.ncols() = {}", points.ncols()),
            format!("xi.ncols() = {}", xi.ncols()),
            "griddata dimension consistency",
        ));
    }

    if points.nrows() == 0 || points.ncols() == 0 {
        return Err(InterpolateError::invalid_input(
            "At least one data point with at least one coordinate is required".to_string(),
        ));
    }

    Ok(())
}

/// Parallel implementation of RBF interpolation
fn griddata_rbf_parallel<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    kernel: RBFKernel,
    fill_value: Option<F>,
    config: &crate::parallel::ParallelConfig,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + Send
        + Sync
        + Display
        + AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::fmt::LowerExp
        + 'static,
{
    use scirs2_core::parallel_ops::*;

    // First, set up the RBF interpolator (this is not parallelized); same epsilon as the serial
    // path.  The RBF methods are defined everywhere, so `fill_value` is not used here either.
    let _ = fill_value;
    let rbf_interpolator =
        RBFInterpolator::new(points, values, kernel, estimate_rbf_epsilon(points))?;

    let n_queries = xi.nrows();
    let chunk_size = crate::parallel::estimate_chunk_size(n_queries, 10.0, config);

    // Evaluate in parallel
    let results: Result<Vec<F>, InterpolateError> = (0..n_queries)
        .into_par_iter()
        .with_min_len(chunk_size)
        .map(|i| {
            let query_point = xi.slice(scirs2_core::ndarray::s![i, ..]);
            let query_2d = query_point.to_shape((1, query_point.len())).map_err(|e| {
                InterpolateError::ComputationError(format!("cannot reshape query point: {e}"))
            })?;

            // errors are propagated, never replaced by a fill value
            rbf_interpolator
                .interpolate(&query_2d.view())
                .map(|result| result[0])
        })
        .collect();

    Ok(Array1::from_vec(results?))
}

/// RBF-based interpolation
///
/// The interpolant `sum_j c_j phi(|x - x_j|)` is defined for every query point, so there is no
/// "outside the convex hull" and `_fill_value` is deliberately unused (the RBF methods
/// extrapolate; see the documentation of [`griddata`]).  The system is solved directly and a
/// numerically singular system (e.g. duplicate points) is an error.
fn griddata_rbf<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    xi: &ArrayView2<F>,
    kernel: RBFKernel,
    _fill_value: Option<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Clone
        + Display
        + AddAssign
        + std::ops::SubAssign
        + std::fmt::LowerExp
        + std::ops::MulAssign
        + std::ops::DivAssign
        + Send
        + Sync
        + 'static,
{
    // Determine appropriate epsilon based on data scale
    let epsilon = estimate_rbf_epsilon(points);

    // Create RBF interpolator
    let interpolator = RBFInterpolator::new(points, values, kernel, epsilon)?;

    // Interpolate at query points
    interpolator.interpolate(xi)
}

/// Estimate appropriate epsilon parameter for RBF interpolation
fn estimate_rbf_epsilon<F>(points: &ArrayView2<F>) -> F
where
    F: Float + FromPrimitive,
{
    let n_points = points.nrows();

    if n_points < 2 {
        return F::one();
    }

    // Estimate data scale using mean nearest neighbor distance
    let mut total_dist = F::zero();
    let mut count = 0;

    for i in 0..n_points.min(100) {
        // Sample for efficiency
        let mut min_dist = F::infinity();
        let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);

        for j in 0..n_points {
            if i == j {
                continue;
            }

            let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
            let mut dist_sq = F::zero();

            for k in 0..point_i.len() {
                let diff = point_i[k] - point_j[k];
                dist_sq = dist_sq + diff * diff;
            }

            let dist = dist_sq.sqrt();
            if dist < min_dist && dist > F::zero() {
                min_dist = dist;
            }
        }

        if min_dist.is_finite() {
            total_dist = total_dist + min_dist;
            count += 1;
        }
    }

    if count > 0 {
        total_dist / F::from_usize(count).unwrap_or(F::one())
    } else {
        F::one()
    }
}

/// Create a regular grid for interpolation
///
/// This is a convenience function to create regular grids similar to
/// numpy.mgrid or scipy's RegularGridInterpolator.
///
/// # Arguments
///
/// * `bounds` - List of (min, max) bounds for each dimension
/// * `resolution` - Number of points in each dimension
///
/// # Returns
///
/// Array of grid points with shape (n_total_points, n_dims)
///
/// # Examples
///
/// ```
/// use scirs2_interpolate::griddata::make_regular_grid;
///
/// // Create a 2D grid from (0,0) to (1,1) with 3x3 points
/// let bounds = vec![(0.0, 1.0), (0.0, 1.0)];
/// let resolution = vec![3, 3];
/// let grid = make_regular_grid(&bounds, &resolution)?;
///
/// assert_eq!(grid.nrows(), 9); // 3 * 3 = 9 points
/// assert_eq!(grid.ncols(), 2); // 2 dimensions
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(dead_code)]
pub fn make_regular_grid<F>(bounds: &[(F, F)], resolution: &[usize]) -> InterpolateResult<Array2<F>>
where
    F: Float + FromPrimitive + Clone,
{
    if bounds.len() != resolution.len() {
        return Err(InterpolateError::shape_mismatch(
            format!("bounds.len() = {}", bounds.len()),
            format!("resolution.len() = {}", resolution.len()),
            "make_regular_grid dimension consistency",
        ));
    }

    let n_dims = bounds.len();
    let total_points: usize = resolution.iter().product();

    let mut grid = Array2::zeros((total_points, n_dims));

    // Generate coordinates for each point
    for (point_idx, (_, indices)) in (0..total_points)
        .map(|i| {
            let mut coords = vec![0; n_dims];
            let mut temp = i;
            for d in (0..n_dims).rev() {
                coords[d] = temp % resolution[d];
                temp /= resolution[d];
            }
            (i, coords)
        })
        .enumerate()
    {
        for (dim, &idx) in indices.iter().enumerate() {
            let (min_val, max_val) = bounds[dim];
            let coord = if resolution[dim] > 1 {
                let t = F::from_usize(idx).expect("Operation failed")
                    / F::from_usize(resolution[dim] - 1).expect("Operation failed");
                min_val + t * (max_val - min_val)
            } else {
                (min_val + max_val) / (F::one() + F::one())
            };
            grid[[point_idx, dim]] = coord;
        }
    }

    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_griddata_nearest() -> InterpolateResult<()> {
        let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let values = array![0.0, 1.0, 2.0];
        let xi = array![[0.1, 0.1], [0.9, 0.1]];

        let result = griddata(
            &points.view(),
            &values.view(),
            &xi.view(),
            GriddataMethod::Nearest,
            None,
            None,
        )?;

        assert_eq!(result.len(), 2);
        assert_abs_diff_eq!(result[0], 0.0, epsilon = 1e-10); // Nearest to (0,0)
        assert_abs_diff_eq!(result[1], 1.0, epsilon = 1e-10); // Nearest to (1,0)

        Ok(())
    }

    #[test]
    fn test_griddata_rbf() -> InterpolateResult<()> {
        let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let values = array![0.0, 1.0, 1.0, 2.0]; // z = x + y
        let xi = array![[0.5, 0.5]];

        let result = griddata(
            &points.view(),
            &values.view(),
            &xi.view(),
            GriddataMethod::Rbf,
            None,
            None,
        )?;

        assert_eq!(result.len(), 1);
        // Should be close to 1.0 (0.5 + 0.5) for this function
        assert!((result[0] - 1.0).abs() < 0.5); // Loose tolerance for RBF

        Ok(())
    }

    #[test]
    fn test_make_regular_grid() -> InterpolateResult<()> {
        let bounds = vec![(0.0, 1.0), (0.0, 2.0)];
        let resolution = vec![3, 2];

        let grid = make_regular_grid(&bounds, &resolution)?;

        assert_eq!(grid.nrows(), 6); // 3 * 2 = 6
        assert_eq!(grid.ncols(), 2);

        // Check corner points
        assert_abs_diff_eq!(grid[[0, 0]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid[[0, 1]], 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid[[5, 0]], 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grid[[5, 1]], 2.0, epsilon = 1e-10);

        Ok(())
    }

    #[test]
    fn test_validation() {
        let points = array![[0.0, 0.0], [1.0, 0.0]];
        let values = array![0.0, 1.0, 2.0]; // Wrong length
        let xi = array![[0.5, 0.5]];

        let result = griddata(
            &points.view(),
            &values.view(),
            &xi.view(),
            GriddataMethod::Nearest,
            None,
            None,
        );

        assert!(result.is_err());
    }
}
