//! 2D interpolation on regular grids
//!
//! [`Interp2d`] interpolates `z[i, j] = f(y[i], x[j])` on a rectilinear grid (`z` has shape
//! `(len(y), len(x))`, the layout of the removed `scipy.interpolate.interp2d`).
//!
//! # Which definition each kind implements
//!
//! `scipy.interpolate.interp2d` was removed in SciPy 1.14; its documented replacements are
//! `RegularGridInterpolator` for gridded data and `RectBivariateSpline`.  `interp2d(kind=...)`
//! itself was a FITPACK bivariate spline (not-a-knot knots), **not** what the cubic and quintic
//! kinds here compute:
//!
//! | [`Interp2dKind`] | definition | SciPy counterpart |
//! |---|---|---|
//! | `Linear` | bilinear interpolation in the grid cell | `RegularGridInterpolator((y, x), z, method="linear")` (equal inside the grid) |
//! | `Cubic` | tensor-product **natural** cubic spline: a natural cubic spline along `x` through every row of `z`, then a natural cubic spline along `y` through the values obtained | `CubicSpline(x, z[i], bc_type="natural")` applied along `x` and then `y` (no single SciPy object); *not* `RectBivariateSpline(kx=ky=3, s=0)` / `interp2d(kind="cubic")`, which use not-a-knot end conditions (equal to `RegularGridInterpolator(method="cubic")`, see [`crate::interpnd`]) |
//! | `Quintic` | tensor-product **natural** quintic spline (degree 5, C4, third and fourth derivative zero at both ends), built along `x` then `y` | none (`interp2d(kind="quintic")` was a not-a-knot FITPACK spline); pinned by an independent dense mpmath solution of the documented conditions |
//!
//! Queries outside the grid are evaluated at the nearest point of the grid box (clamped
//! coordinates), the default of the removed `interp2d` (`bounds_error=False`,
//! `fill_value=None`: "nearest-neighbor extrapolation").  A NaN coordinate gives NaN.

use crate::error::{InterpolateError, InterpolateResult};
use crate::interpnd::{ExtrapolateMode, InterpolationMethod, RegularGridInterpolator};
use crate::numerical_stability::solve_with_stability_monitoring;
use crate::spline::CubicSpline;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, DivAssign, MulAssign, SubAssign};

/// 2D interpolation methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Interp2dKind {
    /// Bilinear interpolation (`RegularGridInterpolator(method="linear")`)
    Linear,
    /// Tensor-product natural cubic spline (a natural cubic spline along each axis in turn);
    /// not SciPy's FITPACK / not-a-knot cubic, see the [module documentation](self)
    Cubic,
    /// Quintic interpolation: a natural, C4-continuous, degree-5 piecewise
    /// polynomial spline (the direct higher-order analogue of `Cubic`'s
    /// natural cubic spline), applied separably along each axis.
    Quintic,
}

/// 2D interpolator for data on regular grids
///
/// Interpolates data `z[i, j] = f(y[i], x[j])` on a rectilinear grid with the definitions
/// documented in the [module documentation](self) (SciPy's removed `interp2d` was a FITPACK
/// spline; use [`crate::interpnd::RegularGridInterpolator`] for SciPy's replacement).
/// Out-of-grid queries are evaluated at the nearest point of the grid.
#[derive(Debug, Clone)]
pub struct Interp2d<F: crate::traits::InterpolationFloat> {
    /// X coordinates (strictly increasing)
    x: Array1<F>,
    /// Y coordinates (strictly increasing)
    y: Array1<F>,
    /// Z values with shape (len(y), len(x))
    z: Array2<F>,
    /// Interpolation method
    kind: Interp2dKind,
    /// Bilinear interpolator over `(y, x)` (kind `Linear`)
    linear: Option<RegularGridInterpolator<F>>,
    /// Natural cubic spline along `x` through every row of `z` (kind `Cubic`)
    row_cubic: Vec<CubicSpline<F>>,
    /// Natural quintic spline along `x` through every row of `z` (kind `Quintic`)
    row_quintic: Vec<QuinticSpline1D<F>>,
}

impl<F> Interp2d<F>
where
    F: Float + FromPrimitive + Debug + Clone + crate::traits::InterpolationFloat,
{
    /// Create a new 2D interpolator
    ///
    /// # Arguments
    ///
    /// * `x` - X coordinates (strictly increasing, finite), length n_x
    /// * `y` - Y coordinates (strictly increasing, finite), length n_y
    /// * `z` - Z values with shape (n_y, n_x)
    /// * `kind` - Interpolation method
    ///
    /// # Returns
    ///
    /// New 2D interpolator
    ///
    /// # Errors
    ///
    /// * `ShapeMismatch` - If z.shape() != (y.len(), x.len())
    /// * `InvalidInput` - If x or y are not strictly increasing and finite, have fewer than 2
    ///   points (3 for `Quintic`), or the spline construction fails
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::interp2d::{Interp2d, Interp2dKind};
    ///
    /// // Define grid
    /// let x = array![0.0, 1.0, 2.0];
    /// let y = array![0.0, 1.0];
    ///
    /// // Define function z = x + y on the grid
    /// let z = Array2::from_shape_fn((2, 3), |(i, j)| {
    ///     y[i] + x[j]
    /// });
    ///
    /// let interp = Interp2d::new(&x.view(), &y.view(), &z.view(),
    ///                           Interp2dKind::Linear)?;
    ///
    /// // Interpolate at a point
    /// let result = interp.evaluate(0.5, 0.5)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        x: &ArrayView1<F>,
        y: &ArrayView1<F>,
        z: &ArrayView2<F>,
        kind: Interp2dKind,
    ) -> InterpolateResult<Self> {
        // Validate shapes
        if z.nrows() != y.len() || z.ncols() != x.len() {
            return Err(InterpolateError::shape_mismatch(
                format!("({}, {})", y.len(), x.len()),
                format!("({}, {})", z.nrows(), z.ncols()),
                "interp2d z array shape",
            ));
        }

        // Check that x and y are strictly increasing and finite
        if !is_strictly_increasing(x) {
            return Err(InterpolateError::invalid_input(
                "x coordinates must be finite and strictly increasing",
            ));
        }

        if !is_strictly_increasing(y) {
            return Err(InterpolateError::invalid_input(
                "y coordinates must be finite and strictly increasing",
            ));
        }

        // Check for minimum grid size
        if x.len() < 2 || y.len() < 2 {
            return Err(InterpolateError::invalid_input(
                "need at least 2 points in each dimension",
            ));
        }

        let mut linear = None;
        let mut row_cubic = Vec::new();
        let mut row_quintic = Vec::new();
        match kind {
            Interp2dKind::Linear => {
                linear = Some(RegularGridInterpolator::new(
                    vec![y.to_owned(), x.to_owned()],
                    z.to_owned().into_dyn(),
                    InterpolationMethod::Linear,
                    ExtrapolateMode::Nearest,
                )?);
            }
            Interp2dKind::Cubic => {
                for row in z.rows() {
                    row_cubic.push(CubicSpline::new(x, &row)?);
                }
            }
            Interp2dKind::Quintic => {
                if x.len() < 3 || y.len() < 3 {
                    return Err(InterpolateError::invalid_input(
                        "quintic interpolation requires at least 3 points in each dimension",
                    ));
                }
                for row in z.rows() {
                    row_quintic.push(QuinticSpline1D::new(x, &row)?);
                }
            }
        }

        Ok(Self {
            x: x.to_owned(),
            y: y.to_owned(),
            z: z.to_owned(),
            kind,
            linear,
            row_cubic,
            row_quintic,
        })
    }

    /// Evaluate the interpolator at a single point
    ///
    /// Points outside the grid are evaluated at the nearest point of the grid box; a NaN
    /// coordinate gives NaN.
    ///
    /// # Arguments
    ///
    /// * `x_new` - X coordinate for evaluation
    /// * `ynew` - Y coordinate for evaluation
    ///
    /// # Returns
    ///
    /// Interpolated value at (x_new, ynew)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::interp2d::{Interp2d, Interp2dKind};
    ///
    /// let x = array![0.0, 1.0, 2.0];
    /// let y = array![0.0, 1.0];
    /// let z = Array2::from_shape_fn((2, 3), |(i, j)| {
    ///     y[i] + x[j] // z = x + y
    /// });
    ///
    /// let interp = Interp2d::new(&x.view(), &y.view(), &z.view(),
    ///                           Interp2dKind::Linear)?;
    ///
    /// let result = interp.evaluate(0.5, 0.5)?;
    /// // Should be approximately 1.0 (0.5 + 0.5)
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluate(&self, x_new: F, ynew: F) -> InterpolateResult<F> {
        if x_new.is_nan() || ynew.is_nan() {
            return Ok(F::nan());
        }
        match self.kind {
            Interp2dKind::Linear => {
                let xi = Array2::from_shape_vec((1, 2), vec![ynew, x_new])
                    .map_err(|e| InterpolateError::ComputationError(format!("query array: {e}")))?;
                Ok(self.linear_interpolator()?.__call__(&xi.view())?[0])
            }
            Interp2dKind::Cubic | Interp2dKind::Quintic => {
                let column = self.values_along_y(self.clamp_x(x_new))?;
                self.evaluate_along_y(&column, &[self.clamp_y(ynew)])
                    .map(|v| v[0])
            }
        }
    }

    /// Evaluate at multiple points
    ///
    /// # Arguments
    ///
    /// * `x_new` - X coordinates for evaluation
    /// * `ynew` - Y coordinates for evaluation (must have same length as x_new)
    ///
    /// # Returns
    ///
    /// Array of interpolated values
    pub fn evaluate_array(
        &self,
        x_new: &ArrayView1<F>,
        ynew: &ArrayView1<F>,
    ) -> InterpolateResult<Array1<F>> {
        if x_new.len() != ynew.len() {
            return Err(InterpolateError::shape_mismatch(
                format!("x_new.len() = {}", x_new.len()),
                format!("ynew.len() = {}", ynew.len()),
                "interp2d coordinate arrays",
            ));
        }

        if self.kind == Interp2dKind::Linear {
            let mut xi = Array2::zeros((x_new.len(), 2));
            for i in 0..x_new.len() {
                xi[[i, 0]] = ynew[i];
                xi[[i, 1]] = x_new[i];
            }
            return self.linear_interpolator()?.__call__(&xi.view());
        }
        let mut result = Array1::zeros(x_new.len());
        for i in 0..x_new.len() {
            result[i] = self.evaluate(x_new[i], ynew[i])?;
        }
        Ok(result)
    }

    /// Evaluate on a regular grid
    ///
    /// # Arguments
    ///
    /// * `x_new` - X coordinates for output grid
    /// * `ynew` - Y coordinates for output grid
    ///
    /// # Returns
    ///
    /// 2D array with shape (len(ynew), len(x_new))
    pub fn evaluate_grid(
        &self,
        x_new: &ArrayView1<F>,
        ynew: &ArrayView1<F>,
    ) -> InterpolateResult<Array2<F>> {
        let mut result = Array2::zeros((ynew.len(), x_new.len()));

        if self.kind == Interp2dKind::Linear {
            let mut xi = Array2::zeros((ynew.len() * x_new.len(), 2));
            for (i, &y_val) in ynew.iter().enumerate() {
                for (j, &x_val) in x_new.iter().enumerate() {
                    xi[[i * x_new.len() + j, 0]] = y_val;
                    xi[[i * x_new.len() + j, 1]] = x_val;
                }
            }
            let flat = self.linear_interpolator()?.__call__(&xi.view())?;
            for (i, row) in result.rows_mut().into_iter().enumerate() {
                for (j, cell) in row.into_iter().enumerate() {
                    *cell = flat[i * x_new.len() + j];
                }
            }
            return Ok(result);
        }

        // splines: the spline along y through the values at one x serves every y
        let y_clamped: Vec<F> = ynew.iter().map(|&v| self.clamp_y(v)).collect();
        for (j, &x_val) in x_new.iter().enumerate() {
            if x_val.is_nan() {
                for i in 0..ynew.len() {
                    result[[i, j]] = F::nan();
                }
                continue;
            }
            let column = self.values_along_y(self.clamp_x(x_val))?;
            let along_y = self.evaluate_along_y(&column, &y_clamped)?;
            for i in 0..ynew.len() {
                result[[i, j]] = if ynew[i].is_nan() {
                    F::nan()
                } else {
                    along_y[i]
                };
            }
        }

        Ok(result)
    }

    fn linear_interpolator(&self) -> InterpolateResult<&RegularGridInterpolator<F>> {
        self.linear.as_ref().ok_or_else(|| {
            InterpolateError::ComputationError("bilinear interpolator was not built".to_string())
        })
    }

    fn clamp_x(&self, v: F) -> F {
        v.max(self.x[0]).min(self.x[self.x.len() - 1])
    }

    fn clamp_y(&self, v: F) -> F {
        v.max(self.y[0]).min(self.y[self.y.len() - 1])
    }

    /// Values at `x_new` of the 1-D splines along `x` of every row: a function of `y` sampled
    /// at the grid `y`.
    fn values_along_y(&self, x_new: F) -> InterpolateResult<Array1<F>> {
        let n_y = self.y.len();
        let mut values_at_x = Array1::zeros(n_y);
        match self.kind {
            Interp2dKind::Cubic => {
                for (i, spline) in self.row_cubic.iter().enumerate() {
                    values_at_x[i] = spline.evaluate(x_new)?;
                }
            }
            Interp2dKind::Quintic => {
                for (i, spline) in self.row_quintic.iter().enumerate() {
                    values_at_x[i] = spline.evaluate(x_new);
                }
            }
            Interp2dKind::Linear => {
                return Err(InterpolateError::ComputationError(
                    "values_along_y is only used by the spline kinds".to_string(),
                ));
            }
        }
        Ok(values_at_x)
    }

    /// Spline along `y` through `column` evaluated at the (clamped) `y_new`.
    fn evaluate_along_y(&self, column: &Array1<F>, y_new: &[F]) -> InterpolateResult<Vec<F>> {
        match self.kind {
            Interp2dKind::Cubic => {
                let spline = CubicSpline::new(&self.y.view(), &column.view())?;
                y_new.iter().map(|&v| spline.evaluate(v)).collect()
            }
            Interp2dKind::Quintic => {
                let spline = QuinticSpline1D::new(&self.y.view(), &column.view())?;
                Ok(y_new.iter().map(|&v| spline.evaluate(v)).collect())
            }
            Interp2dKind::Linear => Err(InterpolateError::ComputationError(
                "evaluate_along_y is only used by the spline kinds".to_string(),
            )),
        }
    }
}

/// Build a small non-negative integer constant for a generic float type
/// without any fallible conversion: `FromPrimitive::from_u32` is tried
/// first, falling back to repeated addition of `F::one()` (which can never
/// fail) if that conversion is somehow unavailable.
fn small_const<F: Float + FromPrimitive>(value: u32) -> F {
    F::from_u32(value).unwrap_or_else(|| {
        let mut acc = F::zero();
        for _ in 0..value {
            acc = acc + F::one();
        }
        acc
    })
}

/// A single degree-5 polynomial segment of a [`QuinticSpline1D`], expressed
/// in the local variable `t = x - x_i` and valid on `t in [0, h_i]`.
#[derive(Debug, Clone)]
struct QuinticSegment<F> {
    /// Coefficients `[a0, a1, a2, a3, a4, a5]` such that
    /// `p(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5`.
    coeffs: [F; 6],
}

impl<F: Float> QuinticSegment<F> {
    /// Evaluate the segment polynomial at local coordinate `t` via Horner's
    /// method.
    fn evaluate(&self, t: F) -> F {
        let mut result = self.coeffs[5];
        for k in (0..5).rev() {
            result = result * t + self.coeffs[k];
        }
        result
    }

    /// Build the segment from Hermite-style endpoint data: values `y0`,
    /// `y1`, first derivatives `m0`, `m1`, and second derivatives `mm0`,
    /// `mm1` at the two ends of an interval of width `h`.
    #[allow(clippy::too_many_arguments)]
    fn from_hermite_quintic(y0: F, y1: F, m0: F, m1: F, mm0: F, mm1: F, h: F) -> Self
    where
        F: FromPrimitive,
    {
        let two = small_const::<F>(2);
        let three = small_const::<F>(3);
        let six = small_const::<F>(6);
        let seven = small_const::<F>(7);
        let eight = small_const::<F>(8);
        let twelve = small_const::<F>(12);
        let fifteen = small_const::<F>(15);
        let twenty = small_const::<F>(20);

        let h2 = h * h;
        let h3 = h2 * h;
        let h4 = h2 * h2;
        let h5 = h4 * h;

        let a0 = y0;
        let a1 = m0;
        let a2 = mm0 / two;
        let a3 = (-three * mm0 * h2 + mm1 * h2 - twelve * h * m0 - eight * h * m1 - twenty * y0
            + twenty * y1)
            / (two * h3);
        let a4 =
            (three / two * mm0 * h2 - mm1 * h2 + eight * h * m0 + seven * h * m1 + fifteen * y0
                - fifteen * y1)
                / h4;
        let a5 = (-mm0 * h2 + mm1 * h2 - six * h * m0 - six * h * m1 - twelve * y0 + twelve * y1)
            / (two * h5);

        Self {
            coeffs: [a0, a1, a2, a3, a4, a5],
        }
    }
}

/// A natural quintic spline: a C4-continuous, degree-5 piecewise polynomial
/// interpolant through 1D data.
///
/// This is the direct higher-order generalization of the classical
/// "natural" cubic spline (which enforces continuity of the function value,
/// first, and second derivatives, and sets the second derivative to zero at
/// the two endpoints). Here, continuity is additionally enforced for the
/// third and fourth derivatives at every interior knot, and the "natural"
/// boundary condition sets the third *and* fourth derivatives to zero at
/// the two endpoints (the two missing degrees of freedom needed to close
/// the system).
///
/// Internally this is built by solving a single linear system for the
/// first and second derivatives at every knot (`m_i`, `M_i`), then
/// constructing each segment as a quintic Hermite polynomial matching
/// `y`, `m`, and `M` at both of its endpoints -- which automatically
/// guarantees continuity of the function value and its first two
/// derivatives, while the linear system enforces continuity of the third
/// and fourth derivatives as well.
#[derive(Debug, Clone)]
struct QuinticSpline1D<F> {
    /// First knot and length of the knot interval: the spline is built and evaluated in the
    /// normalised coordinate `u = (x - origin) / span` (so the knots lie in `[0, 1]`).  The
    /// derivative system mixes the unknowns `m` (units y / x) and `M` (units y / x^2), so with
    /// raw coordinates its condition number grows like a power of the scale of `x`; in `u` it
    /// does not depend on the units of `x` (a power-of-two rescaling of `x` gives bit-identical
    /// results).
    origin: F,
    span: F,
    /// Normalised knots `u_i`
    u: Array1<F>,
    segments: Vec<QuinticSegment<F>>,
}

impl<F> QuinticSpline1D<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + Clone
        + 'static,
{
    fn new(x: &ArrayView1<F>, y: &ArrayView1<F>) -> InterpolateResult<Self> {
        let n = x.len();
        if n != y.len() {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{n} elements"),
                actual: format!("{} elements", y.len()),
                object: "quintic spline y values".to_string(),
            });
        }
        if n < 3 {
            return Err(InterpolateError::invalid_input(
                "quintic spline construction requires at least 3 points",
            ));
        }

        for i in 0..n - 1 {
            // also rejects NaN (every comparison with NaN is false)
            // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(x[i + 1] > x[i]) {
                return Err(InterpolateError::invalid_input(format!(
                    "quintic spline requires strictly increasing x values \
                     (non-increasing step between indices {i} and {})",
                    i + 1
                )));
            }
        }
        let origin = x[0];
        let span = x[n - 1] - x[0];
        let u: Array1<F> = x.iter().map(|&v| (v - origin) / span).collect();
        let h: Vec<F> = (0..n - 1).map(|i| u[i + 1] - u[i]).collect();
        for (i, &hi) in h.iter().enumerate() {
            if hi <= F::zero() {
                return Err(InterpolateError::invalid_input(format!(
                    "quintic spline requires strictly increasing x values \
                     (non-increasing step between indices {i} and {})",
                    i + 1
                )));
            }
        }

        let two = small_const::<F>(2);
        let three = small_const::<F>(3);
        let eight = small_const::<F>(8);
        let twelve = small_const::<F>(12);
        let fourteen = small_const::<F>(14);
        let sixteen = small_const::<F>(16);
        let twenty = small_const::<F>(20);
        let thirty = small_const::<F>(30);

        // Unknowns, in order: [m_0, M_0, m_1, M_1, ..., m_{n-1}, M_{n-1}]
        // (first and second derivatives at every knot).
        let dim = 2 * n;
        let mut a = Array2::<F>::zeros((dim, dim));
        let mut rhs = Array1::<F>::zeros(dim);
        let idx_m = |i: usize| 2 * i;
        let idx_mm = |i: usize| 2 * i + 1;

        let mut row = 0usize;

        // Left natural boundary condition: third and fourth derivatives of
        // the first segment vanish at its left end (t = 0).
        {
            let h0 = h[0];
            let h0_2 = h0 * h0;

            a[(row, idx_m(0))] = -twelve * h0;
            a[(row, idx_m(1))] = -eight * h0;
            a[(row, idx_mm(0))] = -three * h0_2;
            a[(row, idx_mm(1))] = h0_2;
            rhs[row] = twenty * (y[0] - y[1]);
            row += 1;

            a[(row, idx_m(0))] = sixteen * h0;
            a[(row, idx_m(1))] = fourteen * h0;
            a[(row, idx_mm(0))] = three * h0_2;
            a[(row, idx_mm(1))] = -two * h0_2;
            rhs[row] = -thirty * (y[0] - y[1]);
            row += 1;
        }

        // Interior continuity: third and fourth derivative continuity at
        // every interior knot i = 1 ..= n-2, linking segment (i-1) and
        // segment i.
        for i in 1..n - 1 {
            let h_prev = h[i - 1];
            let h_next = h[i];
            let a_coef = F::one() / (h_prev * h_prev * h_prev);
            let b_coef = F::one() / (h_next * h_next * h_next);
            let c_coef = a_coef / h_prev;
            let d_coef = b_coef / h_next;

            // Third-derivative continuity.
            a[(row, idx_m(i - 1))] += -eight * a_coef * h_prev;
            a[(row, idx_m(i))] += -twelve * a_coef * h_prev + twelve * b_coef * h_next;
            a[(row, idx_m(i + 1))] += eight * b_coef * h_next;
            a[(row, idx_mm(i - 1))] += -a_coef * h_prev * h_prev;
            a[(row, idx_mm(i))] +=
                three * a_coef * h_prev * h_prev + three * b_coef * h_next * h_next;
            a[(row, idx_mm(i + 1))] += -b_coef * h_next * h_next;
            rhs[row] = twenty * a_coef * y[i - 1] - twenty * (a_coef + b_coef) * y[i]
                + twenty * b_coef * y[i + 1];
            row += 1;

            // Fourth-derivative continuity.
            a[(row, idx_m(i - 1))] += -fourteen * c_coef * h_prev;
            a[(row, idx_m(i))] += -sixteen * c_coef * h_prev - sixteen * d_coef * h_next;
            a[(row, idx_m(i + 1))] += -fourteen * d_coef * h_next;
            a[(row, idx_mm(i - 1))] += -two * c_coef * h_prev * h_prev;
            a[(row, idx_mm(i))] +=
                three * c_coef * h_prev * h_prev - three * d_coef * h_next * h_next;
            a[(row, idx_mm(i + 1))] += two * d_coef * h_next * h_next;
            rhs[row] = thirty * c_coef * (y[i - 1] - y[i]) + thirty * d_coef * (y[i] - y[i + 1]);
            row += 1;
        }

        // Right natural boundary condition: third and fourth derivatives of
        // the last segment vanish at its right end (t = h_last).
        {
            let h_last = h[n - 2];
            let h_last_2 = h_last * h_last;

            a[(row, idx_m(n - 2))] = -eight * h_last;
            a[(row, idx_m(n - 1))] = -twelve * h_last;
            a[(row, idx_mm(n - 2))] = -h_last_2;
            a[(row, idx_mm(n - 1))] = three * h_last_2;
            rhs[row] = twenty * (y[n - 2] - y[n - 1]);
            row += 1;

            a[(row, idx_m(n - 2))] = -fourteen * h_last;
            a[(row, idx_m(n - 1))] = -sixteen * h_last;
            a[(row, idx_mm(n - 2))] = -two * h_last_2;
            a[(row, idx_mm(n - 1))] = three * h_last_2;
            rhs[row] = thirty * (y[n - 2] - y[n - 1]);
            row += 1;
        }

        debug_assert_eq!(row, dim);

        let solution = solve_with_stability_monitoring(&a.view(), &rhs.view()).map_err(|e| {
            InterpolateError::NumericalInstability {
                message: format!("failed to solve quintic spline derivative system: {e}"),
            }
        })?;

        let mut segments = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            segments.push(QuinticSegment::from_hermite_quintic(
                y[i],
                y[i + 1],
                solution[idx_m(i)],
                solution[idx_m(i + 1)],
                solution[idx_mm(i)],
                solution[idx_mm(i + 1)],
                h[i],
            ));
        }

        Ok(Self {
            origin,
            span,
            u,
            segments,
        })
    }

    /// Evaluate the spline at `x_new` (a NaN gives NaN); outside `[x[0], x[n-1]]` the polynomial
    /// of the first / last segment is continued.
    fn evaluate(&self, x_new: F) -> F {
        if x_new.is_nan() {
            return F::nan();
        }
        let n = self.u.len();
        let u_new = (x_new - self.origin) / self.span;
        let idx = find_interval(&self.u.view(), u_new).min(n - 2);
        let t = u_new - self.u[idx];
        self.segments[idx].evaluate(t)
    }
}

/// Whether every entry is finite and each is larger than its predecessor
fn is_strictly_increasing<F: Float>(arr: &ArrayView1<F>) -> bool {
    arr.iter().all(|v| v.is_finite()) && arr.windows(2).into_iter().all(|w| w[1] > w[0])
}

/// Index `i` of the interval `[arr[i], arr[i + 1])` containing `value`, clipped to the first /
/// last interval (`value` must not be NaN)
fn find_interval<F: PartialOrd + Copy>(arr: &ArrayView1<F>, value: F) -> usize {
    let count = arr.iter().take_while(|&&x| x <= value).count();
    count.saturating_sub(1).min(arr.len().saturating_sub(2))
}

/// Create a 2D interpolator (convenience function)
///
/// This function provides a simple interface similar to SciPy's interp2d.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::interp2d::{interp2d, Interp2dKind};
///
/// let x = array![0.0, 1.0, 2.0];
/// let y = array![0.0, 1.0];
/// let z = Array2::from_shape_fn((2, 3), |(i, j)| {
///     y[i] * x[j] // z = x * y
/// });
///
/// let interp = interp2d(&x.view(), &y.view(), &z.view(), Interp2dKind::Linear)?;
/// let result = interp.evaluate(1.5, 0.5)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(dead_code)]
pub fn interp2d<F>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    z: &ArrayView2<F>,
    kind: Interp2dKind,
) -> InterpolateResult<Interp2d<F>>
where
    F: Float + FromPrimitive + Debug + Clone + crate::traits::InterpolationFloat,
{
    Interp2d::new(x, y, z, kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{array, Array2};

    #[test]
    fn test_linear_interpolation() -> InterpolateResult<()> {
        // Create a simple 2x3 grid where z = x + y
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0];
        let z = Array2::from_shape_fn((2, 3), |(i, j)| y[i] + x[j]);

        let interp = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Linear)?;

        // Test exact grid points
        assert_abs_diff_eq!(interp.evaluate(0.0, 0.0)?, 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(interp.evaluate(1.0, 0.0)?, 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(interp.evaluate(0.0, 1.0)?, 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(interp.evaluate(2.0, 1.0)?, 3.0, epsilon = 1e-10);

        // Test interpolated point
        assert_abs_diff_eq!(interp.evaluate(0.5, 0.5)?, 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(interp.evaluate(1.5, 0.5)?, 2.0, epsilon = 1e-10);

        Ok(())
    }

    #[test]
    fn test_cubic_interpolation() -> InterpolateResult<()> {
        // Create a 4x4 grid for cubic interpolation
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 2.0, 3.0];
        let z = Array2::from_shape_fn((4, 4), |(i, j)| {
            let x_val = x[j];
            let y_val = y[i];
            x_val * x_val + y_val * y_val // z = x² + y²
        });

        let interp = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Cubic)?;

        // Test exact grid points
        assert_abs_diff_eq!(interp.evaluate(0.0, 0.0)?, 0.0, epsilon = 1e-10);
        assert_abs_diff_eq!(interp.evaluate(1.0, 1.0)?, 2.0, epsilon = 1e-10);

        // Test interpolated point (should be close to the function value)
        let result = interp.evaluate(1.5, 1.5)?;
        let expected = 1.5 * 1.5 + 1.5 * 1.5; // 4.5
        assert!((result - expected).abs() < 0.5); // Reasonable tolerance for cubic

        Ok(())
    }

    #[test]
    fn test_grid_evaluation() -> InterpolateResult<()> {
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        let z = Array2::from_shape_fn((2, 2), |(i, j)| y[i] + x[j]);

        let interp = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Linear)?;

        let x_new = array![0.0, 0.5, 1.0];
        let ynew = array![0.0, 0.5, 1.0];

        let result = interp.evaluate_grid(&x_new.view(), &ynew.view())?;

        assert_eq!(result.shape(), &[3, 3]);
        assert_abs_diff_eq!(result[[0, 0]], 0.0, epsilon = 1e-10); // (0,0)
        assert_abs_diff_eq!(result[[1, 1]], 1.0, epsilon = 1e-10); // (0.5,0.5)
        assert_abs_diff_eq!(result[[2, 2]], 2.0, epsilon = 1e-10); // (1,1)

        Ok(())
    }

    #[test]
    fn test_validation() {
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        let z = Array2::zeros((3, 2)); // Wrong shape

        let result = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Linear);
        assert!(result.is_err());
    }

    #[test]
    fn test_unsorted_coordinates() {
        let x = array![1.0, 0.0]; // Not sorted
        let y = array![0.0, 1.0];
        let z = Array2::zeros((2, 2));

        let result = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Linear);
        assert!(result.is_err());
    }

    #[test]
    fn test_quintic_spline_1d_exact_quadratic_reproduction() -> InterpolateResult<()> {
        // A natural quintic spline (third and fourth derivatives zero at
        // the two endpoints) exactly reproduces any polynomial of degree
        // <= 2, exactly as a natural cubic spline exactly reproduces any
        // polynomial of degree <= 1 -- both because such low-degree
        // polynomials trivially satisfy the "natural" boundary condition
        // everywhere. Non-uniform grid, non-constant data.
        let x = array![0.0, 0.3, 0.9, 1.5, 2.2, 3.0, 3.7];
        let poly = |v: f64| 3.0 - 2.0 * v + 0.5 * v * v;
        let y = x.mapv(poly);

        let spline = QuinticSpline1D::new(&x.view(), &y.view())?;

        for &xq in &[0.05, 0.6, 1.1, 1.9, 2.6, 3.5] {
            let got = spline.evaluate(xq);
            let expected = poly(xq);
            assert!(
                (got - expected).abs() < 1e-9,
                "quintic spline should exactly reproduce a quadratic: got {got}, \
                 expected {expected} at x={xq}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_quintic_spline_1d_converges_faster_than_cubic_order() -> InterpolateResult<()> {
        // Genuine quintic-order accuracy on a smooth, non-polynomial
        // function (sin) must converge dramatically faster than a cubic
        // spline's well-known O(h^4) rate as the grid is refined: doubling
        // the resolution should shrink the error by far more than cubic's
        // ~16x (2^4) per halving. A silent fallback to cubic would only
        // ever show ~16x here, never the >50x required below.
        fn error_at(n: usize) -> InterpolateResult<f64> {
            let x = Array1::linspace(0.0, 2.0 * std::f64::consts::PI, n);
            let y = x.mapv(|v: f64| v.sin());
            let spline = QuinticSpline1D::new(&x.view(), &y.view())?;
            let h = x[1] - x[0];
            let xq = std::f64::consts::PI + 0.31 * h; // off-node, near domain center
            Ok((spline.evaluate(xq) - xq.sin()).abs())
        }

        let e11 = error_at(11)?;
        let e21 = error_at(21)?;
        let e41 = error_at(41)?;

        assert!(e11 > 0.0 && e21 > 0.0 && e41 > 0.0);
        assert!(
            e11 / e21 > 50.0,
            "expected quintic-order convergence (>50x per doubling), got {}x \
             (e11={e11}, e21={e21})",
            e11 / e21
        );
        assert!(
            e21 / e41 > 50.0,
            "expected quintic-order convergence (>50x per doubling), got {}x \
             (e21={e21}, e41={e41})",
            e21 / e41
        );

        Ok(())
    }

    #[test]
    fn test_quintic_spline_1d_rejects_degenerate_input() {
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        // Fewer than 3 points: cannot build the natural quintic system.
        assert!(QuinticSpline1D::new(&x.view(), &y.view()).is_err());

        let x2 = array![0.0, 1.0, 1.0];
        let y2 = array![0.0, 1.0, 2.0];
        // Non-strictly-increasing x.
        assert!(QuinticSpline1D::new(&x2.view(), &y2.view()).is_err());
    }

    #[test]
    fn test_interp2d_quintic_reproduces_separable_quadratic_exactly() -> InterpolateResult<()> {
        // z = x^2 + y^2 is additively separable into two degree-2 pieces,
        // so the tensor-product quintic construction (a quintic spline
        // along x for every row, then a quintic spline along y) must
        // reproduce it to near machine precision -- a stronger, more
        // reliable check than merely comparing against a cubic spline
        // (whose own accuracy is data- and resolution-dependent).
        let x = array![0.0, 0.4, 1.1, 1.8, 2.6, 3.5];
        let y = array![0.0, 0.5, 1.3, 2.1, 2.9];
        let z = Array2::from_shape_fn((y.len(), x.len()), |(i, j)| x[j] * x[j] + y[i] * y[i]);

        let interp = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Quintic)?;

        for &(xq, yq) in &[(0.2, 0.3), (1.5, 1.0), (3.2, 2.5), (0.05, 2.85)] {
            let got = interp.evaluate(xq, yq)?;
            let expected = xq * xq + yq * yq;
            assert!(
                (got - expected).abs() < 1e-8,
                "quintic Interp2d should exactly reproduce x^2+y^2: got {got}, \
                 expected {expected} at ({xq}, {yq})"
            );
        }

        Ok(())
    }

    #[test]
    fn test_interp2d_quintic_is_not_a_silent_cubic_fallback() -> InterpolateResult<()> {
        // On identical, smooth (non-polynomial) data, Quintic must produce
        // a genuinely different result from Cubic. Under the previous
        // implementation, `Interp2dKind::Quintic` silently called
        // `evaluate_cubic`, so the two would have been bit-for-bit
        // identical; a real quintic implementation must differ by far more
        // than any floating-point rounding noise (~1e-13 here).
        let n = 9;
        let x = Array1::linspace(0.0, 3.0, n);
        let y = Array1::linspace(0.0, 2.0, n);
        let z = Array2::from_shape_fn((n, n), |(i, j)| x[j].sin() + y[i].cos());

        let quintic = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Quintic)?;
        let cubic = Interp2d::new(&x.view(), &y.view(), &z.view(), Interp2dKind::Cubic)?;

        let (xq, yq) = (1.35, 0.83);
        let quintic_val = quintic.evaluate(xq, yq)?;
        let cubic_val = cubic.evaluate(xq, yq)?;

        assert!(
            (quintic_val - cubic_val).abs() > 1e-8,
            "Quintic ({quintic_val}) must not silently match Cubic ({cubic_val})"
        );

        Ok(())
    }
}
