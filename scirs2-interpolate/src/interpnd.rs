//! N-dimensional interpolation methods
//!
//! This module provides functionality for interpolating multidimensional data:
//! [`RegularGridInterpolator`] for data on a rectilinear grid (SciPy's
//! `scipy.interpolate.RegularGridInterpolator`, which `scipy.interpolate.interpn` wraps) and
//! [`ScatteredInterpolator`] for unstructured data.
//!
//! # `RegularGridInterpolator` and SciPy
//!
//! | `InterpolationMethod` | SciPy `method=` | definition |
//! |---|---|---|
//! | `Linear` | `"linear"` | multilinear in the grid cell containing the query |
//! | `Nearest` | `"nearest"` | per axis the nearer node of the cell (`y = (x - g_i)/(g_{i+1} - g_i)`: node `i` if `y <= 0.5`, else `i + 1`, so a tie goes to the lower node) |
//! | `Slinear` | `"slinear"` | tensor-product interpolating B-spline of degree 1 (needs 2 points per axis) |
//! | `Cubic` (`Spline`) | `"cubic"` | tensor-product interpolating B-spline of degree 3, not-a-knot (4 points per axis) |
//! | `Quintic` | `"quintic"` | tensor-product interpolating B-spline of degree 5, not-a-knot (6 points per axis) |
//! | `Pchip` | `"pchip"` | `PchipInterpolator` along the last axis first, folded towards the first axis (4 points per axis, like SciPy) |
//!
//! The spline methods are the *exact* interpolants.  SciPy 1.17 computes `slinear` / `cubic` /
//! `quintic` with an iterative sparse solver (`gcrotmk`, `atol=1e-6`), so its default output
//! deviates from the exact interpolant by up to about 1e-4 inside the grid (and more when
//! extrapolating); the reference tests compare with SciPy's direct solve
//! (`solver=scipy.sparse.linalg.spsolve`).
//!
//! | `ExtrapolateMode` | SciPy |
//! |---|---|
//! | `Error` | `bounds_error=True` (an `Err` instead of `ValueError`; a NaN coordinate is an error too, as in SciPy) |
//! | `Nan` | `bounds_error=False, fill_value=nan`; with [`RegularGridInterpolator::with_fill_value`] `fill_value=<number>` |
//! | `Extrapolate` | `bounds_error=False, fill_value=None`: `Linear` / `Slinear` continue the affine function of the edge cell, `Nearest` takes the edge node, `Cubic` / `Quintic` / `Pchip` continue the polynomial piece of the edge cell |
//! | `Nearest` | no SciPy counterpart: the query is clipped to the grid box and the method evaluated there |
//!
//! Descending axes are accepted (SciPy flips them).  A NaN coordinate gives NaN (in `Error`
//! mode an error).  Differences from SciPy that are deliberate: axes must be finite (SciPy
//! accepts `+-inf` coordinates and then returns meaningless values); NaN data are refused by the
//! spline and PCHIP methods at construction (SciPy raises at construction for the splines and
//! at the first call for PCHIP; `Linear` / `Nearest` propagate NaN like SciPy); NaN in the
//! last coordinate gives NaN for `Pchip` where SciPy raises `ValueError`.  Not provided:
//! trailing value dimensions (`values.ndim > len(points)`), complex data, the `nu` derivative
//! argument and the `method=` override of `__call__`.

use crate::error::{InterpolateError, InterpolateResult};
use crate::rbf_interpolation::{RbfKernel, ScatteredRbf};
use crate::scattered_nd::{DistanceMetric, ScatteredNdInterpolator, ScatteredNdMethod};
use scirs2_core::ndarray::{Array, Array1, Array2, ArrayView1, ArrayView2, Axis, IxDyn};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};

mod tensor_spline;
use tensor_spline::{find_cell, pchip_fold, row_major_strides, TensorSpline};

/// Available grid types for N-dimensional interpolation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GridType {
    /// Regular grid (evenly spaced points in each dimension)
    Regular,
    /// Rectilinear grid (unevenly spaced points along each axis)
    Rectilinear,
    /// Unstructured grid (arbitrary point positions)
    Unstructured,
}

/// Behaviour of an interpolator for queries outside the interpolation domain
///
/// For [`RegularGridInterpolator`] the modes are SciPy's `bounds_error` / `fill_value`
/// combinations, see the [module documentation](self).  ([`ScatteredInterpolator`] stores the
/// mode but does not use it: it always evaluates its method at the query.)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExtrapolateMode {
    /// Return the fill value (NaN unless set with
    /// [`RegularGridInterpolator::with_fill_value`]) for points outside the interpolation
    /// domain (`bounds_error=False, fill_value=nan`)
    Nan,
    /// Return an error for points outside the interpolation domain (`bounds_error=True`)
    Error,
    /// Clamp out-of-range coordinates to the grid boundary before interpolating
    /// (no SciPy counterpart)
    Nearest,
    /// Extrapolate beyond the grid (`bounds_error=False, fill_value=None`): the affine
    /// function of the edge cell for the linear methods, the edge node for `Nearest`, the
    /// polynomial piece of the edge cell for the cubic / quintic / PCHIP methods
    Extrapolate,
}

/// N-dimensional interpolation object for rectilinear grids
///
/// This interpolator works with data defined on a rectilinear grid,
/// where each dimension has its own set of coordinates.  It reproduces
/// `scipy.interpolate.RegularGridInterpolator`; see the [module documentation](self) for the
/// mapping of methods and modes.
#[derive(Debug, Clone)]
pub struct RegularGridInterpolator<F: Float + FromPrimitive + Debug + Display> {
    /// Grid points in each dimension (strictly increasing)
    points: Vec<Array1<F>>,
    /// Values at grid points (row-major; axes that were given descending are flipped)
    values: Array<F, IxDyn>,
    /// Method to use for interpolation
    method: InterpolationMethod,
    /// How to handle points outside the domain
    extrapolate: ExtrapolateMode,
    /// Value returned outside the domain in `ExtrapolateMode::Nan`
    fill_value: F,
    /// Coefficients of the tensor-product spline (spline methods only)
    spline: Option<TensorSpline<F>>,
}

/// Available interpolation methods for N-dimensional interpolation
///
/// The names are those of `scipy.interpolate.RegularGridInterpolator`'s `method`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InterpolationMethod {
    /// Nearest neighbor interpolation (`"nearest"`)
    Nearest,
    /// Multilinear interpolation (`"linear"`)
    Linear,
    /// Tensor-product cubic spline: the same as [`InterpolationMethod::Cubic`].  (Before 0.6.6
    /// this was a natural cubic spline for 2-D grids only, which matched no SciPy method.)
    Spline,
    /// Tensor-product interpolating B-spline of degree 1 (`"slinear"`)
    Slinear,
    /// Tensor-product interpolating B-spline of degree 3, not-a-knot (`"cubic"`)
    Cubic,
    /// Tensor-product interpolating B-spline of degree 5, not-a-knot (`"quintic"`)
    Quintic,
    /// PCHIP applied axis by axis, last axis first (`"pchip"`)
    Pchip,
}

impl InterpolationMethod {
    /// B-spline degree of the spline methods, `None` for the others.
    fn spline_degree(self) -> Option<usize> {
        match self {
            InterpolationMethod::Slinear => Some(1),
            InterpolationMethod::Cubic | InterpolationMethod::Spline => Some(3),
            InterpolationMethod::Quintic => Some(5),
            InterpolationMethod::Nearest
            | InterpolationMethod::Linear
            | InterpolationMethod::Pchip => None,
        }
    }

    /// Smallest number of points per axis (SciPy: `k + 1`; 1 for linear / nearest).
    fn min_points(self) -> usize {
        match self {
            InterpolationMethod::Nearest | InterpolationMethod::Linear => 1,
            InterpolationMethod::Slinear => 2,
            InterpolationMethod::Cubic
            | InterpolationMethod::Spline
            | InterpolationMethod::Pchip => 4,
            InterpolationMethod::Quintic => 6,
        }
    }
}

impl<F: crate::traits::InterpolationFloat> RegularGridInterpolator<F> {
    /// Create a new RegularGridInterpolator
    ///
    /// # Arguments
    ///
    /// * `points` - A vector of arrays, where each array contains the points in one dimension
    ///   (strictly increasing or strictly decreasing, finite)
    /// * `values` - An N-dimensional array of values at the grid points
    /// * `method` - Interpolation method to use
    /// * `extrapolate` - How to handle points outside the domain
    ///
    /// # Returns
    ///
    /// A new RegularGridInterpolator object
    ///
    /// # Errors
    ///
    /// * If points dimensions don't match values dimensions or the shapes disagree
    /// * If an axis is empty, not strictly monotonic or contains a non-finite coordinate
    /// * If an axis has fewer points than the method needs: 2 for `Slinear`, 4 for
    ///   `Cubic` / `Pchip`, 6 for `Quintic` (SciPy's `k + 1`, and 4 for PCHIP); 1 for
    ///   `Linear` / `Nearest`
    /// * If the spline and PCHIP methods are given non-finite values
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::{Array, Array1, Dim, IxDyn};
    /// use scirs2_interpolate::interpnd::{
    ///     RegularGridInterpolator, InterpolationMethod, ExtrapolateMode
    /// };
    ///
    /// // Create a 3D grid
    /// let x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    /// let y = Array1::from_vec(vec![0.0, 1.0]);
    /// let z = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
    /// let points = vec![x, y, z];
    ///
    /// // Create values on the grid (3 × 2 × 4 = 24 values)
    /// let mut values = Array::zeros(IxDyn(&[3, 2, 4]));
    /// for i in 0..3 {
    ///     for j in 0..2 {
    ///         for k in 0..4 {
    ///             let idx = [i, j, k];
    ///             values[idx.as_slice()] = (i + j + k) as f64;
    ///         }
    ///     }
    /// }
    ///
    /// let interpolator = RegularGridInterpolator::new(
    ///     points,
    ///     values,
    ///     InterpolationMethod::Linear,
    ///     ExtrapolateMode::Extrapolate,
    /// ).expect("Operation failed");
    /// ```
    pub fn new(
        points: Vec<Array1<F>>,
        values: Array<F, IxDyn>,
        method: InterpolationMethod,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        if points.is_empty() {
            return Err(InterpolateError::invalid_input(
                "at least one grid axis is required",
            ));
        }
        // Check that points dimensions match values dimensions
        if points.len() != values.ndim() {
            return Err(InterpolateError::invalid_input(format!(
                "Points dimensions ({}) do not match values dimensions ({})",
                points.len(),
                values.ndim()
            )));
        }

        let min_points = method.min_points();
        let mut points = points;
        let mut values = values;
        for (i, p) in points.iter_mut().enumerate() {
            if p.is_empty() {
                return Err(InterpolateError::invalid_input(format!(
                    "Dimension {i} has no points"
                )));
            }
            if p.iter().any(|v| !v.is_finite()) {
                return Err(InterpolateError::invalid_input(format!(
                    "Points in dimension {i} must be finite"
                )));
            }
            // Check that values dimension matches points dimension
            if p.len() != values.shape()[i] {
                return Err(InterpolateError::invalid_input(format!(
                    "Values dimension {} size {} does not match points dimension size {}",
                    i,
                    values.shape()[i],
                    p.len()
                )));
            }
            if p.len() < min_points {
                return Err(InterpolateError::invalid_input(format!(
                    "There are {} points in dimension {i}, but method {method:?} requires at \
                     least {min_points} points per dimension",
                    p.len()
                )));
            }

            // strictly increasing, or strictly decreasing (flip the axis, like SciPy)
            let ascending = p.windows(2).into_iter().all(|w| w[1] > w[0]);
            if !ascending {
                let descending = p.windows(2).into_iter().all(|w| w[1] < w[0]);
                if !descending {
                    return Err(InterpolateError::invalid_input(format!(
                        "Points in dimension {i} must be strictly ascending or descending"
                    )));
                }
                *p = p.iter().rev().copied().collect();
                values.invert_axis(Axis(i));
            }
        }
        let values = values.as_standard_layout().to_owned();

        let needs_finite_values =
            method.spline_degree().is_some() || method == InterpolationMethod::Pchip;
        if needs_finite_values && values.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(format!(
                "method {method:?} requires finite values (NaN or infinite data)"
            )));
        }
        let spline = match method.spline_degree() {
            Some(k) => Some(TensorSpline::new(&points, &values, k)?),
            None => None,
        };

        Ok(Self {
            points,
            values,
            method,
            extrapolate,
            fill_value: F::nan(),
            spline,
        })
    }

    /// Set the value returned for points outside the domain (SciPy's
    /// `bounds_error=False, fill_value=value`).
    ///
    /// Only meaningful with [`ExtrapolateMode::Nan`]; with any other mode the value would never
    /// be used, so the call is refused instead of silently doing nothing.
    ///
    /// # Errors
    ///
    /// If the extrapolation mode is not `ExtrapolateMode::Nan`.
    pub fn with_fill_value(mut self, value: F) -> InterpolateResult<Self> {
        if self.extrapolate != ExtrapolateMode::Nan {
            return Err(InterpolateError::invalid_input(format!(
                "a fill value is only used with ExtrapolateMode::Nan, not {:?}",
                self.extrapolate
            )));
        }
        self.fill_value = value;
        Ok(self)
    }

    /// Grid coordinates of every axis, ascending (descending input axes are flipped).
    pub fn grid(&self) -> &[Array1<F>] {
        &self.points
    }

    /// The interpolation method.
    pub fn method(&self) -> InterpolationMethod {
        self.method
    }

    /// The treatment of queries outside the domain.
    pub fn extrapolate_mode(&self) -> ExtrapolateMode {
        self.extrapolate
    }

    /// Interpolate at the given points
    ///
    /// # Arguments
    ///
    /// * `xi` - Array of points to interpolate at, shape (n_points, n_dims)
    ///
    /// # Returns
    ///
    /// Interpolated values at the given points, shape (n_points,)
    ///
    /// # Errors
    ///
    /// * If xi dimensions don't match grid dimensions
    /// * If the mode is `ExtrapolateMode::Error` and a coordinate is outside the domain or NaN
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::{Array, Array1, Array2, IxDyn};
    /// use scirs2_interpolate::interpnd::{
    ///     RegularGridInterpolator, InterpolationMethod, ExtrapolateMode
    /// };
    ///
    /// // Create a simple 2D grid
    /// let x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    /// let y = Array1::from_vec(vec![0.0, 1.0]);
    /// let points = vec![x, y];
    ///
    /// let mut values = Array::zeros(IxDyn(&[3, 2]));
    /// for i in 0..3 {
    ///     for j in 0..2 {
    ///         let idx = [i, j];
    ///         values[idx.as_slice()] = (i * i + j * j) as f64;
    ///     }
    /// }
    ///
    /// let interpolator = RegularGridInterpolator::new(
    ///     points, values, InterpolationMethod::Linear, ExtrapolateMode::Extrapolate
    /// ).expect("Operation failed");
    ///
    /// // Interpolate at multiple points
    /// let xi = Array2::from_shape_vec((3, 2), vec![
    ///     0.5, 0.5,
    ///     1.0, 0.0,
    ///     1.5, 0.5,
    /// ]).expect("Operation failed");
    ///
    /// let results = interpolator.__call__(&xi.view()).expect("Operation failed");
    /// assert_eq!(results.len(), 3);
    /// ```
    pub fn __call__(&self, xi: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check that xi dimensions match grid dimensions
        if xi.shape()[1] != self.points.len() {
            return Err(InterpolateError::invalid_input(format!(
                "Dimensions of interpolation points ({}) do not match grid dimensions ({})",
                xi.shape()[1],
                self.points.len()
            )));
        }

        // bounds_error=True: every coordinate must lie in the grid box (a NaN does not)
        if self.extrapolate == ExtrapolateMode::Error {
            for (dim, g) in self.points.iter().enumerate() {
                let (lo, hi) = (g[0], g[g.len() - 1]);
                for &x in xi.column(dim).iter() {
                    if !(lo <= x && x <= hi) {
                        return Err(InterpolateError::OutOfBounds(format!(
                            "One of the requested xi is out of bounds in dimension {dim}: \
                             {x} not in [{lo}, {hi}]"
                        )));
                    }
                }
            }
        }

        let n_points = xi.shape()[0];
        let mut result = Array1::zeros(n_points);
        let mut query: Vec<F> = Vec::with_capacity(self.points.len());
        for i in 0..n_points {
            result[i] = self.interpolate_point(&xi.row(i), &mut query)?;
        }
        Ok(result)
    }

    /// Interpolate at a single point (`query` is scratch space)
    fn interpolate_point(&self, point: &ArrayView1<F>, query: &mut Vec<F>) -> InterpolateResult<F> {
        query.clear();
        let mut outside = false;
        let mut has_nan = false;
        for (dim, dim_points) in self.points.iter().enumerate() {
            let x = point[dim];
            if x.is_nan() {
                has_nan = true;
            } else if x < dim_points[0] || x > dim_points[dim_points.len() - 1] {
                outside = true;
            }
            query.push(x);
        }
        // f(nan) = nan, whatever the mode (SciPy applies it after the fill value)
        if has_nan {
            return Ok(F::nan());
        }
        if outside {
            match self.extrapolate {
                ExtrapolateMode::Error => {
                    return Err(InterpolateError::OutOfBounds(
                        "requested point is outside the grid".to_string(),
                    ));
                }
                ExtrapolateMode::Nan => return Ok(self.fill_value),
                ExtrapolateMode::Nearest => {
                    for (dim, dim_points) in self.points.iter().enumerate() {
                        query[dim] = query[dim]
                            .max(dim_points[0])
                            .min(dim_points[dim_points.len() - 1]);
                    }
                }
                ExtrapolateMode::Extrapolate => {}
            }
        }

        match self.method {
            InterpolationMethod::Nearest => Ok(self.nearest_interpolate(query)),
            InterpolationMethod::Linear => Ok(self.linear_interpolate(query)),
            InterpolationMethod::Slinear
            | InterpolationMethod::Cubic
            | InterpolationMethod::Spline
            | InterpolationMethod::Quintic => match &self.spline {
                Some(spline) => Ok(spline.evaluate(query)),
                None => Err(InterpolateError::ComputationError(
                    "spline coefficients were not built".to_string(),
                )),
            },
            InterpolationMethod::Pchip => {
                let strides = row_major_strides(self.values.shape());
                let data = self.values.as_slice().ok_or_else(|| {
                    InterpolateError::ComputationError("values are not contiguous".to_string())
                })?;
                pchip_fold(&self.points, data, &strides, query)
            }
        }
    }

    /// Cell index and normalised position `y = (x - g_i) / (g_{i+1} - g_i)` along one axis
    /// (SciPy's `find_indices`); `(0, 0)` for a one-point axis.
    fn locate(&self, dim: usize, x: F) -> (usize, F) {
        let g = &self.points[dim];
        if g.len() < 2 {
            return (0, F::zero());
        }
        let i = find_cell(g, x);
        (i, (x - g[i]) / (g[i + 1] - g[i]))
    }

    /// Nearest-neighbour value: per axis node `i` if `y <= 0.5`, else `i + 1`.
    fn nearest_interpolate(&self, query: &[F]) -> F {
        let half = F::one() / (F::one() + F::one());
        let strides = row_major_strides(self.values.shape());
        let mut offset = 0usize;
        for (dim, &x) in query.iter().enumerate() {
            let (i, y) = self.locate(dim, x);
            let node = if self.points[dim].len() < 2 || y <= half {
                i
            } else {
                i + 1
            };
            offset += node * strides[dim];
        }
        self.values.as_slice().map_or_else(F::nan, |s| s[offset])
    }

    /// Multilinear value: the weighted sum over the `2^d` corners of the cell (zero-weight
    /// corners are included, so NaN data propagate exactly like in SciPy).
    fn linear_interpolate(&self, query: &[F]) -> F {
        let d = query.len();
        let strides = row_major_strides(self.values.shape());
        let Some(data) = self.values.as_slice() else {
            return F::nan();
        };
        let mut lower = Vec::with_capacity(d);
        let mut upper = Vec::with_capacity(d);
        let mut weight_up = Vec::with_capacity(d);
        for (dim, &x) in query.iter().enumerate() {
            let (i, y) = self.locate(dim, x);
            let one_point = self.points[dim].len() < 2;
            lower.push(i * strides[dim]);
            upper.push(if one_point { 0 } else { (i + 1) * strides[dim] });
            weight_up.push(y);
        }
        let mut result = F::zero();
        for corner in 0..(1usize << d) {
            let mut offset = 0usize;
            let mut weight = F::one();
            for dim in 0..d {
                if (corner >> dim) & 1 == 1 {
                    offset += upper[dim];
                    weight *= weight_up[dim];
                } else {
                    offset += lower[dim];
                    weight *= F::one() - weight_up[dim];
                }
            }
            result += weight * data[offset];
        }
        result
    }
}

/// N-dimensional interpolation on unstructured data (scattered points)
///
/// This interpolator works with data defined on scattered points without
/// a regular grid structure.  The model is built once, at construction, by the crate's
/// implementations:
///
/// | method | implementation | SciPy counterpart |
/// |---|---|---|
/// | [`ScatteredInterpolationMethod::Nearest`] | [`crate::scattered_nd::ScatteredNdInterpolator`] (`NearestNeighbor`, Euclidean) | `NearestNDInterpolator` |
/// | [`ScatteredInterpolationMethod::IDW`] | [`crate::scattered_nd::ScatteredNdInterpolator`] (`Shepard { power }`) | none (Shepard's inverse distance weighting) |
/// | [`ScatteredInterpolationMethod::RBF`] | [`crate::rbf_interpolation::ScatteredRbf`] with the kernel and shape parameter of [`ScatteredInterpolatorParams::RBF`] | `RBFInterpolator(kernel, epsilon, degree)` |
///
/// For the RBF method the kernels are those of [`RBFType`] in the convention of SciPy
/// (`epsilon` multiplies the distance): `Gaussian` is `exp(-(eps r)^2)` (SciPy
/// `"gaussian"`, `degree=-1`), `Multiquadric` `sqrt(1 + (eps r)^2)` (`"multiquadric"`) and
/// `InverseMultiquadric` `1/sqrt(1 + (eps r)^2)` (`"inverse_multiquadric"`), `ThinPlateSpline`
/// `(eps r)^2 ln(eps r)` (`"thin_plate_spline"`; the factor `eps` only adds a quadratic
/// that the polynomial part absorbs, so `epsilon` has no effect).  Multiquadric and thin plate
/// spline are augmented by the polynomials of degree <= 1 (`degree=1`), the other two have no
/// polynomial part, as in [`crate::rbf_interpolation::ScatteredRbf`].
///
/// The "domain" for [`ExtrapolateMode`] is the axis-aligned bounding box of the data points:
/// `Error` fails for a query outside it, `Nan` returns NaN there, `Nearest` clamps the query to
/// the box, `Extrapolate` evaluates the method as it is (nearest value / Shepard weights / the
/// radial basis function expansion).  A NaN coordinate gives NaN (an error in `Error` mode).
#[derive(Debug, Clone)]
pub struct ScatteredInterpolator<
    F: crate::traits::InterpolationFloat
        + ordered_float::FloatCore
        + scirs2_core::ndarray::ScalarOperand,
> {
    /// Points coordinates, shape (n_points, n_dims)
    points: Array2<F>,
    /// Values at points, shape (n_points,)
    values: Array1<F>,
    /// Method to use for interpolation
    method: ScatteredInterpolationMethod,
    /// How to handle points outside the bounding box of the data
    extrapolate: ExtrapolateMode,
    /// Additional parameters for specific methods
    params: ScatteredInterpolatorParams<F>,
    /// Lower / upper corner of the bounding box of the points
    lower: Vec<F>,
    upper: Vec<F>,
    /// The model built at construction
    model: ScatteredModel<F>,
}

/// The fitted model behind a [`ScatteredInterpolator`].
#[derive(Debug, Clone)]
// private enum, one value per interpolator; boxing would add an indirection to every evaluation
#[allow(clippy::large_enum_variant)]
enum ScatteredModel<
    F: crate::traits::InterpolationFloat
        + ordered_float::FloatCore
        + scirs2_core::ndarray::ScalarOperand,
> {
    Nd(ScatteredNdInterpolator<F>),
    Rbf(ScatteredRbf<F>),
}

/// Parameters for scattered interpolation methods
#[derive(Debug, Clone)]
pub enum ScatteredInterpolatorParams<F: Float + FromPrimitive + Debug + Display> {
    /// No additional parameters
    None,
    /// Parameters for IDW (Inverse Distance Weighting)
    IDW {
        /// Power parameter for IDW (default: 2.0)
        power: F,
    },
    /// Parameters for RBF (Radial Basis Function)
    RBF {
        /// Shape parameter for RBF (default: 1.0), multiplies the distance
        epsilon: F,
        /// Type of radial basis function
        rbf_type: RBFType,
    },
}

/// Types of radial basis functions (`epsilon` multiplies the distance, as in SciPy)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RBFType {
    /// Gaussian: exp(-(εr)²)
    Gaussian,
    /// Multiquadric: sqrt(1 + (εr)²)
    Multiquadric,
    /// Inverse multiquadric: 1/sqrt(1 + (εr)²)
    InverseMultiquadric,
    /// Thin plate spline: (εr)² log(εr)
    ThinPlateSpline,
}

/// Available interpolation methods for scattered data
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScatteredInterpolationMethod {
    /// Nearest neighbor interpolation
    Nearest,
    /// Inverse Distance Weighting
    IDW,
    /// Radial Basis Function interpolation
    RBF,
}

impl<
        F: crate::traits::InterpolationFloat
            + ordered_float::FloatCore
            + scirs2_core::ndarray::ScalarOperand,
    > ScatteredInterpolator<F>
{
    /// Create a new ScatteredInterpolator
    ///
    /// The model (nearest-neighbour search tree, Shepard weights, or the RBF weights) is built
    /// here, once.
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of sample points, shape (n_points, n_dims)
    /// * `values` - Values at sample points, shape (n_points,)
    /// * `method` - Interpolation method to use
    /// * `extrapolate` - How to handle points outside the bounding box of the data
    /// * `params` - Additional parameters for specific methods; `None` selects the defaults
    ///   (IDW power 2, RBF multiquadric with `epsilon = 1`).  Parameters of another method
    ///   (e.g. `IDW` parameters for `RBF`) are an error, not silently ignored.
    ///
    /// # Returns
    ///
    /// A new ScatteredInterpolator object
    ///
    /// # Errors
    ///
    /// * If points and values dimensions don't match, or there are no points
    /// * If the parameters do not belong to the method, the IDW power is not positive, or the
    ///   RBF `epsilon` is not positive and finite
    /// * If the RBF system cannot be solved
    ///
    /// # Examples
    ///
    /// ```rust
    /// use scirs2_core::ndarray::{Array1, Array2};
    /// use scirs2_interpolate::interpnd::{
    ///     ScatteredInterpolator, ScatteredInterpolationMethod,
    ///     ExtrapolateMode, ScatteredInterpolatorParams
    /// };
    ///
    /// // Create scattered 3D data
    /// let points = Array2::from_shape_vec((5, 3), vec![
    ///     0.0, 0.0, 0.0,
    ///     1.0, 0.0, 0.0,
    ///     0.0, 1.0, 0.0,
    ///     0.0, 0.0, 1.0,
    ///     0.5, 0.5, 0.5,
    /// ]).expect("Operation failed");
    /// let values = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 1.5]);
    ///
    /// // Create IDW interpolator with custom power
    /// let interpolator = ScatteredInterpolator::new(
    ///     points,
    ///     values,
    ///     ScatteredInterpolationMethod::IDW,
    ///     ExtrapolateMode::Extrapolate,
    ///     Some(ScatteredInterpolatorParams::IDW { power: 3.0 }),
    /// ).expect("Operation failed");
    /// ```
    pub fn new(
        points: Array2<F>,
        values: Array1<F>,
        method: ScatteredInterpolationMethod,
        extrapolate: ExtrapolateMode,
        params: Option<ScatteredInterpolatorParams<F>>,
    ) -> InterpolateResult<Self> {
        // Check that points and values have compatible dimensions
        if points.shape()[0] != values.len() {
            return Err(InterpolateError::invalid_input(format!(
                "Number of points ({}) does not match number of values ({})",
                points.shape()[0],
                values.len()
            )));
        }
        if points.nrows() == 0 || points.ncols() == 0 {
            return Err(InterpolateError::invalid_input(
                "at least one point with at least one coordinate is required",
            ));
        }

        // Set default parameters based on method if not provided
        let two = F::one() + F::one();
        let params = match (params, method) {
            (None | Some(ScatteredInterpolatorParams::None), ScatteredInterpolationMethod::IDW) => {
                ScatteredInterpolatorParams::IDW { power: two }
            }
            (None | Some(ScatteredInterpolatorParams::None), ScatteredInterpolationMethod::RBF) => {
                ScatteredInterpolatorParams::RBF {
                    epsilon: F::one(),
                    rbf_type: RBFType::Multiquadric,
                }
            }
            (
                None | Some(ScatteredInterpolatorParams::None),
                ScatteredInterpolationMethod::Nearest,
            ) => ScatteredInterpolatorParams::None,
            (
                Some(p @ ScatteredInterpolatorParams::IDW { .. }),
                ScatteredInterpolationMethod::IDW,
            )
            | (
                Some(p @ ScatteredInterpolatorParams::RBF { .. }),
                ScatteredInterpolationMethod::RBF,
            ) => p,
            (Some(other), _) => {
                return Err(InterpolateError::invalid_input(format!(
                    "parameters {other:?} do not belong to the method {method:?}"
                )));
            }
        };

        let model = match (&params, method) {
            (_, ScatteredInterpolationMethod::Nearest) => {
                ScatteredModel::Nd(ScatteredNdInterpolator::new(
                    points.clone(),
                    values.clone(),
                    ScatteredNdMethod::NearestNeighbor,
                    DistanceMetric::Euclidean,
                )?)
            }
            (ScatteredInterpolatorParams::IDW { power }, _) => {
                let power = power.to_f64().ok_or_else(|| {
                    InterpolateError::invalid_input("IDW power is not representable as f64")
                })?;
                if !(power.is_finite() && power > 0.0) {
                    return Err(InterpolateError::invalid_input(format!(
                        "IDW power must be positive and finite, got {power}"
                    )));
                }
                ScatteredModel::Nd(ScatteredNdInterpolator::new(
                    points.clone(),
                    values.clone(),
                    ScatteredNdMethod::Shepard { power },
                    DistanceMetric::Euclidean,
                )?)
            }
            (ScatteredInterpolatorParams::RBF { epsilon, rbf_type }, _) => {
                if !(Float::is_finite(*epsilon) && *epsilon > F::zero()) {
                    return Err(InterpolateError::invalid_input(
                        "RBF epsilon must be positive and finite",
                    ));
                }
                // SciPy convention (epsilon multiplies r)  ->  ScatteredRbf (r / eps_rust)
                let eps_rust = F::one() / *epsilon;
                let kernel = match rbf_type {
                    RBFType::Gaussian => RbfKernel::Gaussian,
                    RBFType::Multiquadric => RbfKernel::Multiquadric,
                    RBFType::InverseMultiquadric => RbfKernel::InverseMultiquadric,
                    RBFType::ThinPlateSpline => RbfKernel::ThinPlateSpline,
                };
                ScatteredModel::Rbf(ScatteredRbf::new(&points, &values, kernel, Some(eps_rust))?)
            }
            (ScatteredInterpolatorParams::None, _) => {
                return Err(InterpolateError::ComputationError(
                    "no parameters resolved for the method".to_string(),
                ));
            }
        };

        let lower: Vec<F> = (0..points.ncols())
            .map(|j| {
                points
                    .column(j)
                    .iter()
                    .copied()
                    .fold(<F as Float>::infinity(), <F as Float>::min)
            })
            .collect();
        let upper: Vec<F> = (0..points.ncols())
            .map(|j| {
                points
                    .column(j)
                    .iter()
                    .copied()
                    .fold(<F as Float>::neg_infinity(), <F as Float>::max)
            })
            .collect();

        Ok(Self {
            points,
            values,
            method,
            extrapolate,
            params,
            lower,
            upper,
            model,
        })
    }

    /// The (resolved) parameters of the method.
    pub fn params(&self) -> &ScatteredInterpolatorParams<F> {
        &self.params
    }

    /// The interpolation method.
    pub fn method(&self) -> ScatteredInterpolationMethod {
        self.method
    }

    /// Interpolate at the given points
    ///
    /// # Arguments
    ///
    /// * `xi` - Array of points to interpolate at, shape (n_points, n_dims)
    ///
    /// # Returns
    ///
    /// Interpolated values at the given points, shape (n_points,)
    ///
    /// # Errors
    ///
    /// * If xi dimensions don't match input dimensions
    /// * With `ExtrapolateMode::Error`, if a coordinate is outside the bounding box of the data
    ///   or NaN
    pub fn __call__(&self, xi: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check that xi dimensions match input dimensions
        if xi.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::invalid_input(format!(
                "Dimensions of interpolation points ({}) do not match input dimensions ({})",
                xi.shape()[1],
                self.points.shape()[1]
            )));
        }

        if self.extrapolate == ExtrapolateMode::Error {
            for (dim, (&lo, &hi)) in self.lower.iter().zip(&self.upper).enumerate() {
                for &x in xi.column(dim).iter() {
                    if !(lo <= x && x <= hi) {
                        return Err(InterpolateError::OutOfBounds(format!(
                            "query coordinate {x} in dimension {dim} is outside [{lo}, {hi}] \
                             or NaN"
                        )));
                    }
                }
            }
        }

        let n_points = xi.shape()[0];
        let mut result = Array1::zeros(n_points);
        let mut query: Vec<F> = Vec::with_capacity(xi.ncols());
        for i in 0..n_points {
            query.clear();
            query.extend(xi.row(i).iter().copied());
            result[i] = self.interpolate_point(&mut query)?;
        }

        Ok(result)
    }

    /// Interpolate at a single point (`query` may be clamped in place)
    fn interpolate_point(&self, query: &mut [F]) -> InterpolateResult<F> {
        if query.iter().any(|&v| Float::is_nan(v)) {
            return Ok(<F as Float>::nan());
        }
        let outside = query
            .iter()
            .zip(self.lower.iter().zip(&self.upper))
            .any(|(&x, (&lo, &hi))| x < lo || x > hi);
        if outside {
            match self.extrapolate {
                ExtrapolateMode::Error => {
                    return Err(InterpolateError::OutOfBounds(
                        "query point is outside the bounding box of the data".to_string(),
                    ));
                }
                ExtrapolateMode::Nan => return Ok(<F as Float>::nan()),
                ExtrapolateMode::Nearest => {
                    for (x, (&lo, &hi)) in query.iter_mut().zip(self.lower.iter().zip(&self.upper))
                    {
                        *x = Float::min(Float::max(*x, lo), hi);
                    }
                }
                ExtrapolateMode::Extrapolate => {}
            }
        }
        match &self.model {
            ScatteredModel::Nd(model) => model.evaluate_point(&ArrayView1::from(&*query)),
            ScatteredModel::Rbf(model) => model.evaluate(query),
        }
    }
}

/// Create an N-dimensional interpolator on a regular grid
///
/// # Arguments
///
/// * `points` - A vector of arrays, where each array contains the points in one dimension
/// * `values` - An N-dimensional array of values at the grid points
/// * `method` - Interpolation method to use
/// * `extrapolate` - How to handle points outside the domain
///
/// # Returns
///
/// A new RegularGridInterpolator object
///
/// # Errors
///
/// * If points dimensions don't match values dimensions
/// * If any dimension has less than 2 points
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array, Array1, Dim, IxDyn};
/// use scirs2_core::numeric::Float;
/// use scirs2_interpolate::interpnd::{
///     make_interp_nd, InterpolationMethod, ExtrapolateMode
/// };
///
/// // Create a 2D grid
/// let x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
/// let y = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
/// let points = vec![x, y];
///
/// // Create values on the grid (z = x^2 + y^2)
/// let mut values = Array::zeros(IxDyn(&[3, 4]));
/// for i in 0..3 {
///     for j in 0..4 {
///         let idx = [i, j];
///         values[idx.as_slice()] = (i * i + j * j) as f64;
///     }
/// }
///
/// // Create the interpolator
/// let interp = make_interp_nd(
///     points,
///     values,
///     InterpolationMethod::Linear,
///     ExtrapolateMode::Extrapolate,
/// ).expect("Operation failed");
///
/// // Interpolate at a point
/// use scirs2_core::ndarray::Array2;
/// let points_to_interp = Array2::from_shape_vec((1, 2), vec![1.5, 2.5]).expect("Operation failed");
/// let result = interp.__call__(&points_to_interp.view()).expect("Operation failed");
/// assert!((result[0] - 9.0).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn make_interp_nd<F: crate::traits::InterpolationFloat>(
    points: Vec<Array1<F>>,
    values: Array<F, IxDyn>,
    method: InterpolationMethod,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<RegularGridInterpolator<F>> {
    RegularGridInterpolator::new(points, values, method, extrapolate)
}

/// Create an N-dimensional interpolator for scattered data
///
/// # Arguments
///
/// * `points` - Coordinates of sample points, shape (n_points, n_dims)
/// * `values` - Values at sample points, shape (n_points,)
/// * `method` - Interpolation method to use
/// * `extrapolate` - How to handle points outside the domain
/// * `params` - Additional parameters for specific methods
///
/// # Returns
///
/// A new ScatteredInterpolator object
///
/// # Errors
///
/// * If points and values dimensions don't match
#[allow(dead_code)]
pub fn make_interp_scattered<
    F: crate::traits::InterpolationFloat
        + ordered_float::FloatCore
        + scirs2_core::ndarray::ScalarOperand,
>(
    points: Array2<F>,
    values: Array1<F>,
    method: ScatteredInterpolationMethod,
    extrapolate: ExtrapolateMode,
    params: Option<ScatteredInterpolatorParams<F>>,
) -> InterpolateResult<ScatteredInterpolator<F>> {
    ScatteredInterpolator::new(points, values, method, extrapolate, params)
}

/// Map values on a rectilinear grid to a new grid
///
/// # Arguments
///
/// * `old_grid` - Vec of Arrays representing the old grid points in each dimension
/// * `old_values` - Values at old grid points
/// * `new_grid` - Vec of Arrays representing the new grid points in each dimension
/// * `method` - Interpolation method to use
///
/// # Returns
///
/// Values at new grid points
///
/// # Errors
///
/// * If dimensions don't match
/// * If any dimension has less than 2 points
#[allow(dead_code)]
pub fn map_coordinates<F: crate::traits::InterpolationFloat>(
    old_grid: Vec<Array1<F>>,
    old_values: Array<F, IxDyn>,
    new_grid: Vec<Array1<F>>,
    method: InterpolationMethod,
) -> InterpolateResult<Array<F, IxDyn>> {
    // Create the interpolator
    let interp =
        RegularGridInterpolator::new(old_grid, old_values, method, ExtrapolateMode::Error)?;

    // Determine the shape of the output array
    let outshape: Vec<usize> = new_grid.iter().map(|x| x.len()).collect();
    let n_dims = outshape.len();

    // Create meshgrid of coordinates
    let mut indices = vec![Vec::<F>::new(); n_dims];
    let mut shape = vec![1; n_dims];

    for (i, grid) in new_grid.iter().enumerate() {
        let mut idx = vec![F::from_f64(0.0).expect("Operation failed"); grid.len()];
        for (j, val) in grid.iter().enumerate() {
            idx[j] = *val;
        }
        indices[i] = idx;
        shape[i] = grid.len();
    }

    // Calculate total number of points
    let total_points: usize = shape.iter().product();

    // Create the output array
    let mut out_values = Array::zeros(IxDyn(&outshape));

    // Create a 2D array of all points to interpolate
    let mut points = Array2::zeros((total_points, n_dims));

    // Create a multi-index for traversing the _grid
    let mut multi_index = vec![0; n_dims];

    for flat_idx in 0..total_points {
        // Convert flat index to multi-index
        let mut temp = flat_idx;
        for i in (0..n_dims).rev() {
            multi_index[i] = temp % shape[i];
            temp /= shape[i];
        }

        // Set point coordinates
        for i in 0..n_dims {
            points[[flat_idx, i]] = indices[i][multi_index[i]];
        }
    }

    // Perform interpolation for all points
    let values = interp.__call__(&points.view())?;

    // Reshape the result to match the output _grid
    let mut out_idx_vec = Vec::with_capacity(n_dims);
    for flat_idx in 0..total_points {
        // Convert flat index to multi-index
        let mut temp = flat_idx;
        for i in (0..n_dims).rev() {
            multi_index[i] = temp % shape[i];
            temp /= shape[i];
        }

        // Convert multi-index to output index vector
        out_idx_vec.clear();
        out_idx_vec.extend_from_slice(&multi_index[..n_dims]);

        // Set the value in the output array
        *out_values
            .get_mut(out_idx_vec.as_slice())
            .expect("Operation failed") = values[flat_idx];
    }

    Ok(out_values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{Array2, IxDyn}; // 配列操作用

    #[test]
    fn test_regular_grid_interpolator_2d() {
        // Create a 2D grid
        let x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let y = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
        let points = vec![x, y];

        // Create values on the grid (z = x^2 + y^2)
        let mut values = Array::zeros(IxDyn(&[3, 4]));
        for i in 0..3 {
            for j in 0..4 {
                let idx = [i, j];
                values[idx.as_slice()] = (i * i + j * j) as f64;
            }
        }

        // Create the interpolator
        let interp = RegularGridInterpolator::new(
            points.clone(),
            values.clone(),
            InterpolationMethod::Linear,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        // Test interpolation at grid points
        let grid_point = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).expect("Operation failed");
        let result = interp
            .__call__(&grid_point.view())
            .expect("Operation failed");
        assert_abs_diff_eq!(result[0], 5.0, epsilon = 1e-10);

        // Test interpolation at non-grid points
        let non_grid_point =
            Array2::from_shape_vec((1, 2), vec![1.5, 2.5]).expect("Operation failed");
        let result = interp
            .__call__(&non_grid_point.view())
            .expect("Operation failed");

        // For point (1.5, 2.5):
        // We're interpolating between grid points:
        // (1,2) -> value = 5.0
        // (1,3) -> value = 10.0
        // (2,2) -> value = 8.0
        // (2,3) -> value = 13.0
        // With weights: x=0.5, y=0.5
        // Expected = (1-0.5)(1-0.5)*5.0 + (1-0.5)(0.5)*10.0 + (0.5)(1-0.5)*8.0 + (0.5)(0.5)*13.0
        //          = 0.25*5.0 + 0.25*10.0 + 0.25*8.0 + 0.25*13.0
        //          = 1.25 + 2.5 + 2.0 + 3.25 = 9.0
        assert_abs_diff_eq!(result[0], 9.0, epsilon = 1e-10);

        // Test multiple points at once
        let multiple_points =
            Array2::from_shape_vec((2, 2), vec![1.0, 1.0, 2.0, 2.0]).expect("Operation failed");
        let result = interp
            .__call__(&multiple_points.view())
            .expect("Operation failed");
        assert_abs_diff_eq!(result[0], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result[1], 8.0, epsilon = 1e-10);

        // Test nearest neighbor interpolation
        let interp_nearest = RegularGridInterpolator::new(
            points.clone(),
            values.clone(),
            InterpolationMethod::Nearest,
            ExtrapolateMode::Extrapolate,
        )
        .expect("Operation failed");

        let point = Array2::from_shape_vec((1, 2), vec![1.6, 1.7]).expect("Operation failed");
        let result = interp_nearest
            .__call__(&point.view())
            .expect("Operation failed");
        // Point (1.6, 1.7) is closest to grid point (2,2) which has value 8.0
        assert_abs_diff_eq!(result[0], 8.0, epsilon = 1e-10);
    }

    #[test]
    fn test_scattered_interpolator() {
        // Create scattered points in 2D
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("Operation failed");

        // Create values at those points (z = x^2 + y^2)
        let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 0.5]);

        // Create the interpolator with IDW
        let interp = ScatteredInterpolator::new(
            points.clone(),
            values.clone(),
            ScatteredInterpolationMethod::IDW,
            ExtrapolateMode::Extrapolate,
            Some(ScatteredInterpolatorParams::IDW { power: 2.0 }),
        )
        .expect("Operation failed");

        // Test interpolation at a point
        let test_point = Array2::from_shape_vec((1, 2), vec![0.5, 0.0]).expect("Operation failed");
        let result = interp
            .__call__(&test_point.view())
            .expect("Operation failed");
        // Value should be between 0.0 and 1.0, closer to 0.5
        assert!(result[0] > 0.0 && result[0] < 1.0);

        // Test nearest neighbor interpolator
        let interp_nearest = ScatteredInterpolator::new(
            points,
            values,
            ScatteredInterpolationMethod::Nearest,
            ExtrapolateMode::Extrapolate,
            None,
        )
        .expect("Operation failed");

        let test_point = Array2::from_shape_vec((1, 2), vec![0.6, 0.6]).expect("Operation failed");
        let result = interp_nearest
            .__call__(&test_point.view())
            .expect("Operation failed");
        assert_abs_diff_eq!(result[0], 0.5, epsilon = 1e-10); // Should pick the center point
    }
}
