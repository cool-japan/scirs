//! Public API functions for cubic spline interpolation
//!
//! This module provides SciPy-compatible public functions for creating
//! and using cubic splines. These functions offer convenient interfaces
//! that match the behavior of SciPy's interpolation functions.

use super::core::CubicSpline;
use super::types::SplineBoundaryCondition;
use crate::bspline::{make_interp_bspline, BSpline, ExtrapolateMode};
use crate::error::{InterpolateError, InterpolateResult};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Create a cubic spline with SciPy-compatible interface
///
/// This function provides the same interface as SciPy's `CubicSpline` constructor,
/// allowing for easy migration from Python-based workflows.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates (must have the same length as x)
/// * `bc_type` - Boundary condition type as string
///   - "natural": Zero second derivative at endpoints
///   - "not-a-knot": Continuous third derivative at second and second-to-last points
///   - "clamped": Specified first derivatives at endpoints (`bc_values`; zero
///     derivatives when `None`, which is SciPy's meaning of `bc_type='clamped'`)
///   - "periodic": Function and derivatives match at endpoints (requires
///     `y[0] == y[n-1]` within machine precision)
/// * `bc_values` - Boundary condition values for clamped splines (left_deriv, right_deriv)
/// * `_extrapolate` - Accepted for source compatibility with SciPy's `extrapolate` argument and
///   ignored: the returned [`CubicSpline`] carries no extrapolation flag and evaluates inside
///   `[x[0], x[n-1]]` only (an `OutOfBounds` error outside).  For SciPy's extrapolation modes
///   (`True`: continue the end cubics, `False`: NaN, `'periodic'`) use
///   `scipy_complete_parity::SciPyCubicSpline`.
///
/// # Returns
///
/// A new `CubicSpline` object with the specified boundary conditions
///
/// # Errors
///
/// Returns an error if:
/// - Arrays have different lengths
/// - Insufficient points for the boundary condition
/// - x coordinates are not sorted
/// - Invalid boundary condition type
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::cubic_spline_scipy;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// // Natural boundary conditions
/// let spline1 = cubic_spline_scipy(&x.view(), &y.view(), "natural", None, false).expect("doc example: should succeed");
///
/// // Clamped boundary conditions
/// let spline2 = cubic_spline_scipy(&x.view(), &y.view(), "clamped", Some((0.0, 6.0)), false).expect("doc example: should succeed");
///
/// // Not-a-knot boundary conditions
/// let spline3 = cubic_spline_scipy(&x.view(), &y.view(), "not-a-knot", None, false).expect("doc example: should succeed");
/// ```
pub fn cubic_spline_scipy<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc_type: &str,
    bc_values: Option<(F, F)>,
    _extrapolate: bool,
) -> InterpolateResult<CubicSpline<F>> {
    match bc_type {
        "natural" => CubicSpline::new(x, y),
        "not-a-knot" => CubicSpline::new_not_a_knot(x, y),
        "clamped" => {
            // SciPy's bc_type='clamped' means zero first derivatives at both ends.
            let (left_deriv, right_deriv) = bc_values.unwrap_or((F::zero(), F::zero()));
            CubicSpline::with_boundary_condition(
                x,
                y,
                SplineBoundaryCondition::Clamped(left_deriv, right_deriv),
            )
        }
        "periodic" => CubicSpline::with_boundary_condition(x, y, SplineBoundaryCondition::Periodic),
        _ => Err(InterpolateError::invalid_input(format!(
            "Unknown boundary condition type: {}. Use 'natural', 'not-a-knot', 'clamped', or 'periodic'",
            bc_type
        ))),
    }
}

/// Create an interpolating spline with flexible boundary conditions
///
/// This function provides a more flexible interface for creating cubic splines
/// with various boundary conditions, similar to SciPy's `make_interp_spline`.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates (must have the same length as x)
/// * `bc_type` - Boundary condition type as string
///   - "natural": Zero second derivative at endpoints
///   - "not-a-knot": Continuous third derivative at second and second-to-last points
///   - "clamped": Specified first derivatives at endpoints (`bc_params`; zero
///     derivatives when `None`, which is SciPy's meaning of `bc_type='clamped'`)
///   - "periodic": Function and derivatives match at endpoints (requires
///     `y[0] == y[n-1]` within machine precision)
/// * `bc_params` - Optional boundary condition parameters
///   - For "clamped": Array of [left_derivative, right_derivative] (default zeros)
///   - For other types: unused
///
/// # Returns
///
/// A new `CubicSpline` object with the specified boundary conditions
///
/// # Errors
///
/// Returns an error if:
/// - Arrays have different lengths
/// - Insufficient points for the boundary condition
/// - x coordinates are not sorted
/// - Invalid boundary condition type
/// - Invalid boundary condition parameters
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::make_interp_spline;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// // Natural boundary conditions
/// let spline1 = make_interp_spline(&x.view(), &y.view(), "natural", None).expect("doc example: should succeed");
///
/// // Clamped boundary conditions with derivatives
/// let bc_params = array![0.0, 6.0];  // [left_deriv, right_deriv]
/// let spline2 = make_interp_spline(&x.view(), &y.view(), "clamped", Some(&bc_params.view())).expect("doc example: should succeed");
/// ```
pub fn make_interp_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc_type: &str,
    bc_params: Option<&ArrayView1<F>>,
) -> InterpolateResult<CubicSpline<F>> {
    match bc_type {
        "natural" => CubicSpline::new(x, y),
        "not-a-knot" => CubicSpline::new_not_a_knot(x, y),
        "clamped" => {
            if let Some(params) = bc_params {
                if params.len() != 2 {
                    return Err(InterpolateError::invalid_input(
                        "clamped boundary conditions require 2 parameters: [first_deriv_start, first_deriv_end]".to_string(),
                    ));
                }
                CubicSpline::with_boundary_condition(
                    x,
                    y,
                    SplineBoundaryCondition::Clamped(params[0], params[1]),
                )
            } else {
                // SciPy's bc_type='clamped' means zero first derivatives at both ends.
                CubicSpline::with_boundary_condition(
                    x,
                    y,
                    SplineBoundaryCondition::Clamped(F::zero(), F::zero()),
                )
            }
        }
        "periodic" => CubicSpline::with_boundary_condition(x, y, SplineBoundaryCondition::Periodic),
        _ => Err(InterpolateError::invalid_input(format!(
            "Unknown boundary condition type: {}. Use 'natural', 'not-a-knot', 'clamped', or 'periodic'",
            bc_type
        ))),
    }
}

/// SciPy's `fill_value` argument of `interp1d`
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Interp1dFill<F> {
    /// One value for all points outside `[x[0], x[n-1]]` (`fill_value=v`; SciPy's default is NaN)
    Value(F),
    /// `fill_value=(below, above)`: one value below `x[0]`, one above `x[n-1]`
    Pair(F, F),
    /// `fill_value="extrapolate"`: continue the interpolant (the first / last linear piece,
    /// the nearest value, the end polynomials of a spline).  `previous` extrapolates to NaN
    /// below and to the last value above, `next` to the first value below and NaN above, as
    /// in SciPy.
    Extrapolate,
}

/// The interpolation kinds of `scipy.interpolate.interp1d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interp1dKind {
    Linear,
    Nearest,
    NearestUp,
    Previous,
    Next,
    /// `zero`, `slinear`, `quadratic`, `cubic`: interpolating splines of degree 0..3
    Spline(usize),
}

impl Interp1dKind {
    fn parse(kind: &str) -> InterpolateResult<Self> {
        Ok(match kind {
            "linear" => Self::Linear,
            "nearest" => Self::Nearest,
            "nearest-up" => Self::NearestUp,
            "previous" => Self::Previous,
            "next" => Self::Next,
            "zero" => Self::Spline(0),
            "slinear" => Self::Spline(1),
            "quadratic" => Self::Spline(2),
            "cubic" => Self::Spline(3),
            other => {
                return Err(InterpolateError::invalid_input(format!(
                    "Unsupported interpolation kind: {other}. Use 'linear', 'nearest', \
                     'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic', 'previous' or 'next'"
                )));
            }
        })
    }

    /// Smallest number of data points (SciPy: `order + 1` for splines, 1 otherwise; a
    /// straight line needs two points to be evaluated at all).
    fn min_points(self) -> usize {
        match self {
            Self::Linear => 2,
            Self::Nearest | Self::NearestUp | Self::Previous | Self::Next => 1,
            Self::Spline(order) => order + 1,
        }
    }
}

/// The evaluator behind [`interp1d_scipy_with`].
struct Interp1dCore<F: InterpolationFloat> {
    kind: Interp1dKind,
    x: Array1<F>,
    y: Array1<F>,
    /// `nearest` / `nearest-up`: the interval midpoints `x[i+1]/2 + x[i]/2` (SciPy's `x_bds`)
    midpoints: Vec<F>,
    spline: Option<BSpline<F>>,
    /// quadratic / cubic with a NaN ordinate: SciPy returns NaN everywhere
    all_nan: bool,
    /// `fill_value="extrapolate"`: linear uses the extended end pieces instead of `np.interp`
    extrapolate: bool,
}

impl<F: InterpolationFloat> Interp1dCore<F> {
    /// Number of `x[i]` for which `pred(x[i])` holds, `x` being sorted and `pred` monotone
    /// (true for a prefix).
    fn count_prefix(values: &[F], pred: impl Fn(F) -> bool) -> usize {
        let mut lo = 0usize;
        let mut hi = values.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(values[mid]) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn value(&self, xq: F) -> InterpolateResult<F> {
        if xq.is_nan() || self.all_nan {
            return Ok(F::nan());
        }
        let n = self.x.len();
        let xs = self
            .x
            .as_slice()
            .ok_or_else(|| InterpolateError::ComputationError("x is not contiguous".to_string()))?;
        Ok(match self.kind {
            Interp1dKind::Linear => {
                if self.extrapolate {
                    // SciPy's `_call_linear`: the interval (x[i-1], x[i]], clipped to the end
                    // intervals, slope * (xq - x_lo) + y_lo
                    let idx = Self::count_prefix(xs, |v| v < xq).clamp(1, n - 1);
                    let (lo, hi) = (idx - 1, idx);
                    let slope = (self.y[hi] - self.y[lo]) / (self.x[hi] - self.x[lo]);
                    slope * (xq - self.x[lo]) + self.y[lo]
                } else {
                    // `np.interp`: the interval [x[j], x[j+1]), the last point maps to y[n-1]
                    if xq >= self.x[n - 1] {
                        self.y[n - 1]
                    } else if xq <= self.x[0] {
                        self.y[0]
                    } else {
                        let j = Self::count_prefix(xs, |v| v <= xq).clamp(1, n - 1) - 1;
                        let slope = (self.y[j + 1] - self.y[j]) / (self.x[j + 1] - self.x[j]);
                        slope * (xq - self.x[j]) + self.y[j]
                    }
                }
            }
            Interp1dKind::Nearest => {
                // ties (xq == midpoint) go to the lower neighbour: searchsorted(side='left')
                let idx = Self::count_prefix(&self.midpoints, |b| b < xq);
                self.y[idx.min(n - 1)]
            }
            Interp1dKind::NearestUp => {
                let idx = Self::count_prefix(&self.midpoints, |b| b <= xq);
                self.y[idx.min(n - 1)]
            }
            Interp1dKind::Previous => {
                // the last knot at or below xq (SciPy shifts the knots by one ulp downwards
                // and searches side='left'); below x[0] the first value
                let idx = Self::count_prefix(xs, |v| v <= xq).clamp(1, n);
                self.y[idx - 1]
            }
            Interp1dKind::Next => {
                // the first knot at or above xq (knots shifted up by one ulp, side='right')
                let idx = Self::count_prefix(xs, |v| v < xq).min(n - 1);
                self.y[idx]
            }
            Interp1dKind::Spline(_) => match &self.spline {
                Some(spline) => spline.evaluate(xq)?,
                None => F::nan(),
            },
        })
    }
}

/// `scipy.interpolate.interp1d(x, y, kind, bounds_error, fill_value, assume_sorted)`, all
/// kinds, as a closure over the query points.
///
/// * `kind`: `"linear"`, `"nearest"`, `"nearest-up"` (`nearest` rounds a point halfway between
///   two data points down, `nearest-up` up; the midpoint is computed as SciPy does, `x[i+1]/2 +
///   x[i]/2`), `"zero"`, `"slinear"`, `"quadratic"`, `"cubic"` (interpolating B-splines of
///   degree 0..3 with SciPy's default knots, [`make_interp_bspline`]: not-a-knot for
///   quadratic / cubic), `"previous"`, `"next"`.  Other kinds (including SciPy's integer
///   `kind`) are rejected.
/// * `bounds_error`: `Some(true)`: an out-of-range query is an error; `Some(false)`: it is
///   replaced by the fill value; `None`: SciPy's default, an error unless
///   `fill_value` is [`Interp1dFill::Extrapolate`].  `Some(true)` with `Extrapolate` is an
///   error (SciPy: "Cannot extrapolate and raise at the same time").
/// * `fill_value`: see [`Interp1dFill`].
/// * `assume_sorted`: `false` sorts the data by `x` (stable) as SciPy does; `true` requires the
///   data to be sorted already.
///
/// Differences from SciPy, all of the kind "an error where SciPy returns garbage or raises
/// later": the `x` values must be finite and strictly increasing after sorting (SciPy does not
/// check duplicates for the non-spline kinds), `linear` needs at least two points, and NaN
/// query points give NaN for every kind (SciPy's `nearest` returns the last value for them).
/// `y` is one-dimensional; non-finite `y` is accepted for `linear`, `nearest`, `nearest-up`,
/// `previous`, `next`, `zero` and `slinear`; a NaN in `y` makes `quadratic` / `cubic` return
/// NaN everywhere, as in SciPy.
///
/// # Errors
///
/// Mismatched lengths, too few points for the kind, unsupported `kind`, unsorted / duplicate /
/// non-finite `x`, the `bounds_error` / `fill_value` conflict above, spline construction
/// failure, and (when the closure is called) an out-of-range query with errors enabled.
pub fn interp1d_scipy_with<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    kind: &str,
    bounds_error: Option<bool>,
    fill_value: Interp1dFill<F>,
    assume_sorted: bool,
) -> InterpolateResult<impl Fn(&ArrayView1<F>) -> InterpolateResult<Array1<F>>> {
    let kind = Interp1dKind::parse(kind)?;
    if x.len() != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }
    if x.len() < kind.min_points() {
        return Err(InterpolateError::insufficient_points(
            kind.min_points(),
            x.len(),
            &format!("interp1d {kind:?} interpolation"),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "x values must be finite".to_string(),
        ));
    }

    // sort by x (stable), as `np.argsort(x, kind="mergesort")`
    let mut order: Vec<usize> = (0..x.len()).collect();
    if !assume_sorted {
        order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    }
    let xs: Array1<F> = order.iter().map(|&i| x[i]).collect();
    let ys: Array1<F> = order.iter().map(|&i| y[i]).collect();
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if xs.windows(2).into_iter().any(|w| !(w[0] < w[1])) {
        return Err(InterpolateError::invalid_input(
            "x values must be strictly increasing (distinct and sorted)".to_string(),
        ));
    }
    let n = xs.len();

    // bounds_error / fill_value as in `interp1d.fill_value`'s setter
    let extrapolate = matches!(fill_value, Interp1dFill::Extrapolate);
    let (raise, below, above, extrapolate_formula) = if extrapolate {
        if bounds_error == Some(true) {
            return Err(InterpolateError::invalid_input(
                "Cannot extrapolate and raise at the same time".to_string(),
            ));
        }
        match kind {
            // previous / next cannot extrapolate: SciPy turns it into a one-sided fill
            Interp1dKind::Previous => (false, Some(F::nan()), Some(ys[n - 1]), false),
            Interp1dKind::Next => (false, Some(ys[0]), Some(F::nan()), false),
            _ => (false, None, None, true),
        }
    } else {
        let (below, above) = match fill_value {
            Interp1dFill::Value(v) => (v, v),
            Interp1dFill::Pair(b, a) => (b, a),
            Interp1dFill::Extrapolate => (F::nan(), F::nan()),
        };
        (
            bounds_error.unwrap_or(true),
            Some(below),
            Some(above),
            false,
        )
    };

    let half = F::one() / (F::one() + F::one());
    let midpoints: Vec<F> = (0..n.saturating_sub(1))
        .map(|i| xs[i + 1] * half + xs[i] * half)
        .collect();
    let (spline, all_nan) = match kind {
        Interp1dKind::Spline(order) => {
            let has_nan = ys.iter().any(|v| v.is_nan());
            if order > 1 && has_nan {
                (None, true)
            } else if order <= 1 {
                // the coefficients are the data (no linear system), NaN passes through
                let mut t = Array1::<F>::zeros(n + order + 1);
                if order == 0 {
                    for i in 0..n {
                        t[i] = xs[i];
                    }
                    t[n] = xs[n - 1];
                } else {
                    t[0] = xs[0];
                    for i in 0..n {
                        t[i + 1] = xs[i];
                    }
                    t[n + 1] = xs[n - 1];
                }
                (
                    Some(BSpline::new(
                        &t.view(),
                        &ys.view(),
                        order,
                        ExtrapolateMode::Extrapolate,
                    )?),
                    false,
                )
            } else {
                (
                    Some(make_interp_bspline(
                        &xs.view(),
                        &ys.view(),
                        order,
                        ExtrapolateMode::Extrapolate,
                    )?),
                    false,
                )
            }
        }
        _ => (None, false),
    };
    let core = Interp1dCore {
        kind,
        x: xs,
        y: ys,
        midpoints,
        spline,
        all_nan,
        extrapolate: extrapolate_formula,
    };

    Ok(
        move |x_new: &ArrayView1<F>| -> InterpolateResult<Array1<F>> {
            let (lo, hi) = (core.x[0], core.x[core.x.len() - 1]);
            let mut result = Array1::zeros(x_new.len());
            for (i, &xq) in x_new.iter().enumerate() {
                let is_below = xq < lo;
                let is_above = xq > hi;
                if (is_below || is_above) && raise {
                    return Err(InterpolateError::OutOfBounds(format!(
                        "A value ({xq}) in x_new is {} the interpolation range's {} value.",
                        if is_below { "below" } else { "above" },
                        if is_below { "minimum" } else { "maximum" },
                    )));
                }
                result[i] = match (is_below, is_above, below, above) {
                    (true, _, Some(b), _) => b,
                    (_, true, _, Some(a)) => a,
                    _ => core.value(xq)?,
                };
            }
            Ok(result)
        },
    )
}

/// Create a SciPy-compatible interpolation function
///
/// `scipy.interpolate.interp1d(x, y, kind, bounds_error=..., fill_value=...)` for every kind:
/// `"linear"`, `"nearest"`, `"nearest-up"`, `"zero"`, `"slinear"`, `"quadratic"`, `"cubic"`
/// (the not-a-knot cubic spline, as SciPy uses for `kind='cubic'`; at least 4 points),
/// `"previous"` and `"next"`.  It returns a closure that can be used to interpolate values.
/// See [`interp1d_scipy_with`] for the exact semantics of every kind, of data that are not
/// sorted, and for SciPy's `fill_value=(below, above)`, `fill_value="extrapolate"` and
/// `bounds_error=None`.
///
/// # Arguments
///
/// * `x` - Known x values (sorted or not; they are sorted like SciPy's `assume_sorted=False`)
/// * `y` - Known y values (must have same length as x)
/// * `kind` - Interpolation kind (see above)
/// * `bounds_error` - `true`: a query outside `[x_min, x_max]` is an error; `false`: it is
///   replaced by `fill_value`
/// * `fill_value` - Value for out-of-range queries if `bounds_error` is `false` (`None` is
///   SciPy's default NaN)
///
/// # Returns
///
/// A closure that takes an array of x values and returns interpolated y values
///
/// # Errors
///
/// Returns an error if:
/// - Input validation fails
/// - Unsupported interpolation kind
/// - Spline construction fails
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::interp1d_scipy;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// let interp_fn = interp1d_scipy(&x.view(), &y.view(), "cubic", true, None).expect("doc example: should succeed");
///
/// let x_new = array![0.5, 1.5, 2.5];
/// let y_interp = interp_fn(&x_new.view()).expect("doc example: should succeed");
///
/// // piecewise linear interpolation and nearest neighbour
/// let linear = interp1d_scipy(&x.view(), &y.view(), "linear", true, None).expect("doc example: should succeed");
/// assert_eq!(linear(&array![1.5].view()).expect("doc example: should succeed")[0], 2.5);
/// let nearest = interp1d_scipy(&x.view(), &y.view(), "nearest", true, None).expect("doc example: should succeed");
/// // 1.5 is halfway between x = 1 and x = 2: 'nearest' takes the lower neighbour
/// assert_eq!(nearest(&array![1.5].view()).expect("doc example: should succeed")[0], 1.0);
/// ```
pub fn interp1d_scipy<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    kind: &str,
    bounds_error: bool,
    fill_value: Option<F>,
) -> InterpolateResult<impl Fn(&ArrayView1<F>) -> InterpolateResult<Array1<F>>> {
    interp1d_scipy_with(
        x,
        y,
        kind,
        Some(bounds_error),
        Interp1dFill::Value(fill_value.unwrap_or_else(F::nan)),
        false,
    )
}

/// Create a spline with specified second derivatives at endpoints
///
/// This function creates a cubic spline with specified second derivative
/// boundary conditions, which is useful for certain physical constraints.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates (must have the same length as x)
/// * `d2y0` - Second derivative at the left endpoint
/// * `d2yn` - Second derivative at the right endpoint
///
/// # Returns
///
/// A new `CubicSpline` object with specified second derivative boundary conditions
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::cubic_spline_second_derivative;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// // Specify curvature at endpoints
/// let spline = cubic_spline_second_derivative(&x.view(), &y.view(), 1.0, -1.0).expect("doc example: should succeed");
/// ```
pub fn cubic_spline_second_derivative<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    d2y0: F,
    d2yn: F,
) -> InterpolateResult<CubicSpline<F>> {
    CubicSpline::with_boundary_condition(
        x,
        y,
        SplineBoundaryCondition::SecondDerivative(d2y0, d2yn),
    )
}

/// Create a spline with parabolic runout boundary conditions
///
/// This creates a cubic spline with parabolic runout boundary conditions,
/// which is a specialized condition for certain applications.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A new `CubicSpline` object with parabolic runout boundary conditions
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::spline::cubic_spline_parabolic_runout;
///
/// let x = array![0.0, 1.0, 2.0, 3.0];
/// let y = array![0.0, 1.0, 4.0, 9.0];
///
/// let spline = cubic_spline_parabolic_runout(&x.view(), &y.view()).expect("doc example: should succeed");
/// ```
pub fn cubic_spline_parabolic_runout<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<CubicSpline<F>> {
    CubicSpline::with_boundary_condition(x, y, SplineBoundaryCondition::ParabolicRunout)
}

/// Utility function to validate boundary condition parameters
///
/// This internal helper function validates that boundary condition parameters
/// are appropriate for the chosen boundary condition type.
///
/// # Arguments
///
/// * `bc_type` - The boundary condition type
/// * `bc_params` - The boundary condition parameters
/// * `n_points` - Number of data points
///
/// # Returns
///
/// `Ok(())` if parameters are valid, error otherwise
fn validate_boundary_conditions<F: InterpolationFloat>(
    bc_type: &str,
    bc_params: Option<&ArrayView1<F>>,
    n_points: usize,
) -> InterpolateResult<()> {
    match bc_type {
        "natural" | "periodic" | "not-a-knot" => {
            if bc_params.is_some() {
                return Err(InterpolateError::invalid_input(format!(
                    "Boundary condition '{}' does not accept parameters",
                    bc_type
                )));
            }
        }
        "clamped" => {
            if let Some(params) = bc_params {
                if params.len() != 2 {
                    return Err(InterpolateError::invalid_input(
                        "Clamped boundary conditions require exactly 2 parameters".to_string(),
                    ));
                }
            }
        }
        _ => {
            return Err(InterpolateError::invalid_input(format!(
                "Unknown boundary condition type: {}",
                bc_type
            )));
        }
    }

    // Check minimum points for specific boundary conditions
    // Every string boundary condition is defined for two or more points (SciPy).
    let min_points = 2;

    if n_points < min_points {
        return Err(InterpolateError::insufficient_points(
            min_points,
            n_points,
            &format!("cubic spline with {} boundary conditions", bc_type),
        ));
    }

    Ok(())
}
