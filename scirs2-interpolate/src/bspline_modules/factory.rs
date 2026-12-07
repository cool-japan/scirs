//! Factory functions for creating B-splines
//!
//! This module provides convenient factory functions for creating B-splines
//! with different fitting methods and knot configurations.

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, RemAssign, Sub, SubAssign};

use crate::error::{InterpolateError, InterpolateResult};

use super::core::{basis_values, find_interval, BSpline};
use super::solvers::{solve_banded_partial_pivoting, solve_least_squares, solve_linear_system};
use super::types::ExtrapolateMode;

/// Create a B-spline from a set of points using interpolation
///
/// The result is the spline `scipy.interpolate.make_interp_spline(x, y, k)` builds with its
/// default boundary conditions: `n = x.len()` coefficients, interpolating `(x_i, y_i)`, on
/// SciPy's **not-a-knot** knot vector (`scipy.interpolate._bsplines._not_a_knot`, de Boor,
/// *A Practical Guide to Splines*, XIII(12)):
///
/// * `k = 0`: knots `[x_0, .., x_{n-1}, x_{n-1}]` and coefficients `y` (piecewise constant,
///   right-continuous; the last value also holds for `x >= x_{n-1}`);
/// * `k = 1`: knots `[x_0, x_0, x_1, .., x_{n-1}, x_{n-1}]` (the knots are the data points) and
///   coefficients `y`: the piecewise linear interpolant;
/// * odd `k >= 3`: `k + 1` copies of `x_0`, the data points `x_{(k+1)/2} .. x_{n-1-(k+1)/2}`
///   (the first and last `(k+1)/2 - 1` interior data points are omitted from the knots, which
///   for `k = 3` means `x_2 .. x_{n-3}`), then `k + 1` copies of `x_{n-1}`;
/// * even `k >= 2`: the same with the midpoints `(x_i + x_{i+1}) / 2` of the data intervals
///   (indices `k/2 ..= n-2-k/2`) as interior knots.
///
/// The coefficients solve the banded (`k` sub- and super-diagonals), non-symmetric
/// collocation system `sum_j c_j B_j(x_i) = y_i` by LU factorisation with partial pivoting.
/// There is no fallback: a singular system or a non-finite solution is an error (it is never
/// answered with a least-squares fit or with a lower degree).
///
/// # Arguments
///
/// * `x` - Sample points (strictly increasing, finite, at least `k + 1` of them)
/// * `y` - Sample values (finite)
/// * `k` - Degree of the B-spline (3 gives a cubic spline)
/// * `extrapolate` - Extrapolation mode of the returned spline
///
/// # Returns
///
/// A new `BSpline` object that interpolates the given points
pub fn make_interp_bspline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    k: usize,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<BSpline<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    if x.len() != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }

    if x.len() < k + 1 {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            x.len(),
            &format!("degree {} B-spline", k),
        ));
    }

    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "x and y values must be finite".to_string(),
        ));
    }

    // Check that x is strictly increasing
    for i in 1..x.len() {
        if x[i] <= x[i - 1] {
            return Err(InterpolateError::invalid_input(
                "x values must be sorted in ascending order".to_string(),
            ));
        }
    }

    // The number of coefficients equals the number of data points.
    let n = x.len();
    let x_first = x[0];
    let x_last = x[n - 1];

    // k = 0 and k = 1: the coefficients are the data values (no linear system).
    if k <= 1 {
        let mut t = Array1::zeros(n + k + 1);
        if k == 0 {
            for i in 0..n {
                t[i] = x[i];
            }
            t[n] = x_last;
        } else {
            t[0] = x_first;
            for i in 0..n {
                t[i + 1] = x[i];
            }
            t[n + 1] = x_last;
        }
        return BSpline::new(&t.view(), &y.to_owned().view(), k, extrapolate);
    }

    let t = not_a_knot_vector(x, k)?;

    // Collocation matrix: row i holds the k + 1 non-zero basis functions at x_i; it is banded
    // with k sub- and k super-diagonals for the not-a-knot vector.
    let mut bands = scirs2_core::ndarray::Array2::<T>::zeros((n, 3 * k + 1));
    let t_view = t.view();
    for i in 0..n {
        let span = find_interval(&t_view, k, x[i]);
        let values = basis_values(&t_view, k, span, x[i]);
        for (j, &value) in values.iter().enumerate() {
            let column = span - k + j;
            // band position of (i, column): column + k - i must lie in 0..=2k
            if column + k < i || column > i + k {
                return Err(InterpolateError::ComputationError(format!(
                    "collocation matrix is not banded as expected at x[{i}] (basis {column}); \
                     the data do not satisfy the Schoenberg-Whitney conditions"
                )));
            }
            bands[[i, column + k - i]] = value;
        }
    }
    let c = solve_banded_partial_pivoting(k, k, bands, y.to_owned())?;

    // Create the B-spline with the computed coefficients
    BSpline::new(&t.view(), &c.view(), k, extrapolate)
}

/// SciPy's not-a-knot knot vector for `k >= 1` (see [`make_interp_bspline`]).
fn not_a_knot_vector<T>(x: &ArrayView1<T>, k: usize) -> InterpolateResult<Array1<T>>
where
    T: Float + FromPrimitive + Debug,
{
    let n = x.len();
    let half = T::one() / (T::one() + T::one());
    // candidate interior knots: the data points (odd k) or the interval midpoints (even k)
    let (candidates, skip): (Vec<T>, usize) = if k % 2 == 1 {
        (x.iter().copied().collect(), (k + 1) / 2)
    } else {
        (
            (0..n - 1).map(|i| (x[i] + x[i + 1]) * half).collect(),
            k / 2,
        )
    };
    if candidates.len() < 2 * skip {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            n,
            &format!("degree {} B-spline", k),
        ));
    }
    let interior = &candidates[skip..candidates.len() - skip];

    let mut t = Vec::with_capacity(n + k + 1);
    t.extend(std::iter::repeat(x[0]).take(k + 1));
    t.extend_from_slice(interior);
    t.extend(std::iter::repeat(x[n - 1]).take(k + 1));
    if t.len() != n + k + 1 {
        return Err(InterpolateError::ComputationError(format!(
            "not-a-knot knot vector has {} knots, expected {}",
            t.len(),
            n + k + 1
        )));
    }
    Ok(Array1::from_vec(t))
}

/// Generate a sequence of knots for use with B-splines
///
/// The returned vector has `x.len() + k + 1` knots (so `x.len()` coefficients), clamped at
/// both ends: the first and last `k + 1` knots are `x[0]` and `x[n-1]`.  The `n - k - 1`
/// interior knots depend on `knot_style`:
///
/// * `"uniform"`: equally spaced between `x[0]` and `x[n-1]` with spacing
///   `(x[n-1] - x[0]) / (n - k)`, independent of where the data points are (for `k = 1` this
///   is a uniform knot grid, **not** the data points; SciPy's `make_interp_spline` uses the
///   data points for `k = 1`, which is what [`make_interp_bspline`] does);
/// * `"average"`: de Boor's averaging, `t[k + i] = (x[i] + .. + x[i+k-1]) / k` for
///   `i = 1 .. n-k-1` (not defined for `k = 0`);
/// * `"clamped"`: the data points `x[1] .. x[n-k-1]` themselves.
///
/// These are general purpose knot vectors, not the not-a-knot vector of
/// [`make_interp_bspline`].
///
/// # Arguments
///
/// * `x` - Sample points (must be strictly increasing, at least `k + 1` of them)
/// * `k` - Degree of the B-spline
/// * `knot_style` - Style of knot placement (one of "uniform", "average", or "clamped")
///
/// # Returns
///
/// A knot vector suitable for use with B-splines
pub fn generate_knots<T>(
    x: &ArrayView1<T>,
    k: usize,
    knot_style: &str,
) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    let n = x.len();

    if n < k + 1 {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            n,
            &format!("degree {} knot vector", k),
        ));
    }

    // Check that x is sorted
    for i in 1..n {
        if x[i] <= x[i - 1] {
            return Err(InterpolateError::invalid_input(
                "x values must be sorted in ascending order".to_string(),
            ));
        }
    }

    let mut t = Array1::zeros(n + k + 1);

    match knot_style {
        "uniform" => {
            // Create a uniform knot vector in the range [x_min, x_max]
            let x_min = x[0];
            let x_max = x[n - 1];
            let step = (x_max - x_min)
                / T::from_usize(n - k).ok_or_else(|| {
                    InterpolateError::ComputationError("knot count conversion".to_string())
                })?;

            for i in 0..=k {
                t[i] = x_min;
            }

            for i in k + 1..n {
                t[i] = x_min
                    + T::from_usize(i - k).ok_or_else(|| {
                        InterpolateError::ComputationError("knot index conversion".to_string())
                    })? * step;
            }

            for i in n..n + k + 1 {
                t[i] = x_max;
            }
        }
        "average" => {
            if k == 0 {
                return Err(InterpolateError::invalid_input(
                    "the 'average' knot style is not defined for degree 0".to_string(),
                ));
            }
            // Average of sample points for internal knots
            for i in 0..=k {
                t[i] = x[0];
            }

            let k_f = T::from_usize(k).ok_or_else(|| {
                InterpolateError::ComputationError("degree conversion".to_string())
            })?;
            for i in 1..n - k {
                // Average the k points x[i], .., x[i + k - 1]
                let mut avg = T::zero();
                for j in 0..k {
                    avg += x[i + j];
                }
                t[i + k] = avg / k_f;
            }

            for i in 0..=k {
                t[n + i] = x[n - 1];
            }
        }
        "clamped" => {
            // Clamped knot vector: k+1 copies of end points
            for i in 0..=k {
                t[i] = x[0];
                t[n + i] = x[n - 1];
            }

            // Internal knots are placed at the sample points x[1] .. x[n-k-1]
            for i in 1..n - k {
                t[i + k] = x[i];
            }
        }
        _ => {
            return Err(InterpolateError::invalid_input(format!(
                "unknown knot style: {}. Use one of 'uniform', 'average', or 'clamped'",
                knot_style
            )));
        }
    }

    Ok(t)
}

/// Create a B-spline for least-squares fitting of data
///
/// # Arguments
///
/// * `x` - Sample points (must be sorted)
/// * `y` - Sample values
/// * `t` - Knot vector
/// * `k` - Degree of the B-spline
/// * `w` - Optional weights for the sample points
/// * `extrapolate` - Extrapolation mode
///
/// # Returns
///
/// A new `BSpline` object that fits the given points in a least-squares sense
pub fn make_lsq_bspline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    t: &ArrayView1<T>,
    k: usize,
    w: Option<&ArrayView1<T>>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<BSpline<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    if x.len() != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }

    // Check that t satisfies the constraints
    if t.len() < 2 * (k + 1) {
        return Err(InterpolateError::invalid_input(format!(
            "need at least 2(k+1) = {} knots for degree {} spline",
            2 * (k + 1),
            k
        )));
    }

    // Number of coefficients will be n = len(t) - k - 1
    let n = t.len() - k - 1;

    // Create the design matrix
    let mut b = scirs2_core::ndarray::Array2::zeros((x.len(), n));

    // Setup the matrix of basis function values
    for i in 0..x.len() {
        for j in 0..n {
            // Create a basis element
            let basis = BSpline::basis_element(k, j, t, extrapolate)?;
            b[(i, j)] = basis.evaluate(x[i])?;
        }
    }

    // Apply weights if provided
    let (weighted_b, weighted_y) = if let Some(weights) = w {
        if weights.len() != x.len() {
            return Err(InterpolateError::invalid_input(
                "weights array must have the same length as x and y".to_string(),
            ));
        }

        let mut weighted_b = scirs2_core::ndarray::Array2::zeros((x.len(), n));
        let mut weighted_y = Array1::zeros(y.len());

        for i in 0..x.len() {
            let sqrt_w = weights[i].sqrt();
            for j in 0..n {
                weighted_b[(i, j)] = b[(i, j)] * sqrt_w;
            }
            weighted_y[i] = y[i] * sqrt_w;
        }

        (weighted_b, weighted_y)
    } else {
        (b, y.to_owned())
    };

    // Solve the least-squares problem
    let c = solve_least_squares(&weighted_b.view(), &weighted_y.view())?;

    // Create the B-spline with the computed coefficients
    BSpline::new(t, &c.view(), k, extrapolate)
}

/// Create a B-spline with automatic knot selection
///
/// This function automatically chooses appropriate knots based on the data distribution
/// and desired smoothness properties.
///
/// # Arguments
///
/// * `x` - Sample points (must be sorted)
/// * `y` - Sample values
/// * `k` - Degree of the B-spline
/// * `smoothing_factor` - Controls the trade-off between fitting and smoothness
/// * `extrapolate` - Extrapolation mode
///
/// # Returns
///
/// A new `BSpline` object with automatically selected knots
pub fn make_auto_bspline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    k: usize,
    smoothing_factor: T,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<BSpline<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    if x.len() != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }

    if x.len() < k + 1 {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            x.len(),
            &format!("degree {} B-spline", k),
        ));
    }

    // Determine number of knots based on data size and smoothing factor
    let base_knots = std::cmp::max(k + 1, x.len() / 4);
    let smoothing_adjustment = (smoothing_factor * T::from_f64(10.0).expect("Operation failed"))
        .to_usize()
        .unwrap_or(0);
    let num_internal_knots = if smoothing_adjustment > base_knots / 2 {
        base_knots / 2
    } else {
        base_knots - smoothing_adjustment
    };

    // Generate knots using a hybrid approach
    let mut t = Array1::zeros(num_internal_knots + 2 * (k + 1));

    // Clamped boundary knots
    let t_len = t.len();
    let x_len = x.len();
    for i in 0..=k {
        t[i] = x[0];
        t[t_len - 1 - i] = x[x_len - 1];
    }

    // Internal knots based on data distribution
    if num_internal_knots > 0 {
        for i in 0..num_internal_knots {
            let position = (i + 1) as f64 / (num_internal_knots + 1) as f64;
            let index = (position * (x.len() - 1) as f64) as usize;
            let index = index.min(x.len() - 1);
            t[k + 1 + i] = x[index];
        }
    }

    // Create least-squares B-spline with the generated knots
    make_lsq_bspline(x, y, &t.view(), k, None, extrapolate)
}

/// Create a smoothing B-spline with regularization
///
/// This function creates a B-spline that balances fitting the data with
/// smoothness constraints, useful for noisy data.
///
/// # Arguments
///
/// * `x` - Sample points (must be sorted)
/// * `y` - Sample values
/// * `k` - Degree of the B-spline
/// * `lambda` - Regularization parameter (higher = smoother)
/// * `extrapolate` - Extrapolation mode
///
/// # Returns
///
/// A new `BSpline` object with smoothing regularization
pub fn make_smoothing_bspline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    k: usize,
    lambda: T,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<BSpline<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Copy,
{
    if x.len() != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }

    // Generate a reasonable number of knots
    let num_knots = std::cmp::min(x.len(), 2 * k + 10);
    let t = generate_knots(x, k, "clamped")?;
    let n = t.len() - k - 1;

    // Create the design matrix
    let mut b = scirs2_core::ndarray::Array2::zeros((x.len(), n));
    for i in 0..x.len() {
        for j in 0..n {
            let basis = BSpline::basis_element(k, j, &t.view(), extrapolate)?;
            b[(i, j)] = basis.evaluate(x[i])?;
        }
    }

    // Create regularization matrix (penalizes roughness)
    let mut reg_matrix = scirs2_core::ndarray::Array2::zeros((n, n));
    if k >= 2 {
        // Penalize second derivatives (common choice)
        for i in 0..n - 2 {
            reg_matrix[(i, i)] += lambda;
            reg_matrix[(i, i + 1)] += -T::from_f64(2.0).expect("Operation failed") * lambda;
            reg_matrix[(i, i + 2)] += lambda;
            reg_matrix[(i + 1, i)] += -T::from_f64(2.0).expect("Operation failed") * lambda;
            reg_matrix[(i + 1, i + 1)] += T::from_f64(4.0).expect("Operation failed") * lambda;
            reg_matrix[(i + 1, i + 2)] += -T::from_f64(2.0).expect("Operation failed") * lambda;
            reg_matrix[(i + 2, i)] += lambda;
            reg_matrix[(i + 2, i + 1)] += -T::from_f64(2.0).expect("Operation failed") * lambda;
            reg_matrix[(i + 2, i + 2)] += lambda;
        }
    }

    // Solve the regularized least-squares problem: (B^T B + λR) c = B^T y
    let bt = super::solvers::transpose_matrix(&b.view());
    let btb = super::solvers::matrix_multiply(&bt.view(), &b.view())?;
    let system_matrix = btb + reg_matrix;
    let rhs = super::solvers::matrix_vector_multiply(&bt.view(), y)?;

    let c = solve_linear_system(&system_matrix.view(), &rhs.view())?;

    BSpline::new(&t.view(), &c.view(), k, extrapolate)
}

/// Create a periodic B-spline
///
/// The result is the spline `scipy.interpolate.make_interp_spline(x, y, k,
/// bc_type='periodic')` builds: the periodic interpolating spline of degree `k` on the
/// knots `scipy.interpolate._bsplines._periodic_knots(x, k)` (the data points with `k` knots
/// continued on either side by wrapping the interval widths around the circle; for even `k` the
/// interior data points are first moved to the interval midpoints), with `n + k - 1`
/// coefficients, `c[i] = c[i + n - 1]` for the first `k` of them, and extrapolation mode
/// [`ExtrapolateMode::Periodic`].
///
/// * `k = 0` and `k = 1`: the knots and coefficients of the ordinary interpolating spline of
///   that degree (SciPy returns exactly those, with `extrapolate=True`; here the mode is
///   `Periodic`, the interpolant is the same inside `[x_0, x_{n-1}]`).
/// * `k >= 2`: the `n - 1` distinct coefficients solve the cyclic banded collocation system
///   `sum_j c_j B_j(x_i) = y_i`, `i = 0 .. n-2` (the last data point repeats the first); it is
///   made banded by folding the index circle (`0, n-2, 1, n-3, ...`), which doubles the
///   bandwidth, and solved by LU with partial pivoting in `O(n k^2)`.  A singular system is an
///   error, never a fallback.
///
/// # Arguments
///
/// * `x` - Sample points (strictly increasing, finite, spanning exactly one period)
/// * `y` - Sample values; as in SciPy `y[0]` and `y[n-1]` must agree:
///   `|y[0] - y[n-1]| <= 1e-15 + 1e-5 |y[n-1]|` (`numpy.allclose(y[0], y[-1], atol=1e-15)`
///   with its default `rtol = 1e-5`), otherwise an error is returned.  The last value is not
///   used (the first one is the function value at both ends).
/// * `k` - Degree of the B-spline
/// * `period` - Period of the function; it must equal `x[n-1] - x[0]` (to a relative `1e-10`),
///   SciPy's periodic spline has no other period
///
/// # Returns
///
/// A new periodic `BSpline` object
pub fn make_periodic_bspline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    k: usize,
    period: T,
) -> InterpolateResult<BSpline<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    let n = x.len();
    if n != y.len() {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }
    if n < 2 {
        return Err(InterpolateError::insufficient_points(
            2,
            n,
            "periodic B-spline",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "x and y values must be finite".to_string(),
        ));
    }
    if (1..n).any(|i| !(x[i] > x[i - 1])) {
        return Err(InterpolateError::invalid_input(
            "x values must be strictly increasing".to_string(),
        ));
    }
    let range = x[n - 1] - x[0];
    let tolerance = T::from_f64(1e-10).unwrap_or_else(T::epsilon);
    if !((period - range).abs() <= tolerance * range) {
        return Err(InterpolateError::invalid_input(format!(
            "period {period} must equal x[n-1] - x[0] = {range}"
        )));
    }
    // numpy.allclose(y[0], y[-1], atol=1e-15), rtol = 1e-5
    let atol = T::from_f64(1e-15).unwrap_or_else(T::epsilon);
    let rtol = T::from_f64(1e-5).unwrap_or_else(T::epsilon);
    if !((y[0] - y[n - 1]).abs() <= atol + rtol * y[n - 1].abs()) {
        return Err(InterpolateError::invalid_input(
            "First and last points do not match while the periodic case is expected".to_string(),
        ));
    }

    // k = 0, 1: the ordinary interpolating splines (coefficients are the data)
    if k <= 1 {
        let mut t = Array1::zeros(n + k + 1);
        if k == 0 {
            for i in 0..n {
                t[i] = x[i];
            }
            t[n] = x[n - 1];
        } else {
            t[0] = x[0];
            for i in 0..n {
                t[i + 1] = x[i];
            }
            t[n + 1] = x[n - 1];
        }
        return BSpline::new(
            &t.view(),
            &y.to_owned().view(),
            k,
            ExtrapolateMode::Periodic,
        );
    }

    let t = periodic_knots(x, k);
    let m = n - 1; // distinct coefficients
    let cc = solve_periodic_system(&t, x, y, k)?;
    let mut c = Array1::<T>::zeros(m + k);
    for i in 0..m + k {
        c[i] = cc[i % m];
    }
    BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Periodic)
}

/// SciPy's `_periodic_knots(x, k)`: `n + 2 k` knots "taken on a circle".
fn periodic_knots<T>(x: &ArrayView1<T>, k: usize) -> Array1<T>
where
    T: Float + FromPrimitive + Debug,
{
    let n = x.len();
    let two = T::one() + T::one();
    let mut xc: Vec<T> = x.iter().copied().collect();
    if k % 2 == 0 {
        // interior points move to the interval midpoints: xc[1:-1] -= diff(x)[:-1] / 2
        for i in 1..n - 1 {
            xc[i] = xc[i] - (x[i] - x[i - 1]) / two;
        }
    }
    let dx: Vec<T> = (0..n - 1).map(|i| xc[i + 1] - xc[i]).collect();
    let mut t = Array1::<T>::zeros(n + 2 * k);
    for i in 0..n {
        t[k + i] = xc[i];
    }
    for i in 0..k {
        // dx[-(i % (n - 1)) - 1]
        t[k - i - 1] = t[k - i] - dx[n - 1 - (i % (n - 1)) - 1];
        // t[-k + i] = t[-k + i - 1] + dx[i % (n - 1)]
        t[n + k + i] = t[n + k + i - 1] + dx[i % (n - 1)];
    }
    t
}

/// The `m = n - 1` distinct coefficients of the periodic interpolating spline: they solve
/// `sum_j c_j B_j(x_i) = y_i` for `i = 0 .. m - 1`, where the coefficient sequence repeats with
/// period `m` (`c_j = cc[j mod m]`).  The matrix is cyclic banded; folding the index circle
/// (`0, m-1, 1, m-2, ..`) turns it into a banded matrix of at most doubled width.
fn solve_periodic_system<T>(
    t: &Array1<T>,
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    k: usize,
) -> InterpolateResult<Array1<T>>
where
    T: Float + FromPrimitive + Debug,
{
    let m = x.len() - 1;
    // folded position <-> index of the unknowns and equations
    let order: Vec<usize> = (0..m)
        .map(|p| if p % 2 == 0 { p / 2 } else { m - 1 - p / 2 })
        .collect();
    let mut position = vec![0usize; m];
    for (p, &idx) in order.iter().enumerate() {
        position[idx] = p;
    }

    let t_view = t.view();
    let mut entries: Vec<(usize, usize, T)> = Vec::with_capacity(m * (k + 1));
    let (mut kl, mut ku) = (0usize, 0usize);
    for i in 0..m {
        let span = find_interval(&t_view, k, x[i]);
        let values = basis_values(&t_view, k, span, x[i]);
        for (j, &value) in values.iter().enumerate() {
            let column = (span - k + j) % m;
            let (row_p, col_p) = (position[i], position[column]);
            kl = kl.max(row_p.saturating_sub(col_p));
            ku = ku.max(col_p.saturating_sub(row_p));
            entries.push((row_p, col_p, value));
        }
    }
    let mut bands = scirs2_core::ndarray::Array2::<T>::zeros((m, 2 * kl + ku + 1));
    for &(row_p, col_p, value) in &entries {
        // column j of row i lives at index j + kl - i
        let slot = col_p + kl - row_p;
        bands[[row_p, slot]] = bands[[row_p, slot]] + value;
    }
    let rhs: Array1<T> = order.iter().map(|&idx| y[idx]).collect();
    let solved = solve_banded_partial_pivoting(kl, ku, bands, rhs)?;
    let mut cc = Array1::<T>::zeros(m);
    for (p, &idx) in order.iter().enumerate() {
        cc[idx] = solved[p];
    }
    Ok(cc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_generate_knots() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let k = 3;

        let uniform_knots = generate_knots(&x.view(), k, "uniform").expect("Operation failed");
        assert_eq!(uniform_knots.len(), x.len() + k + 1);

        let clamped_knots = generate_knots(&x.view(), k, "clamped").expect("Operation failed");
        assert_eq!(clamped_knots.len(), x.len() + k + 1);

        // Check clamped knot properties
        for i in 0..=k {
            assert_eq!(clamped_knots[i], 0.0);
            assert_eq!(clamped_knots[x.len() + i], 4.0);
        }
    }

    #[test]
    fn test_make_auto_bspline() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0]; // y = x^2
        let k = 2;
        let smoothing = 0.1;

        let spline = make_auto_bspline(
            &x.view(),
            &y.view(),
            k,
            smoothing,
            ExtrapolateMode::Extrapolate,
        );
        assert!(spline.is_ok());

        let spline = spline.expect("Operation failed");
        // Test that the spline can be evaluated
        let val = spline.evaluate(2.5);
        assert!(val.is_ok());
    }

    #[test]
    fn test_knot_style_validation() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let k = 2;

        let result = generate_knots(&x.view(), k, "invalid_style");
        assert!(result.is_err());
    }

    #[test]
    fn test_make_periodic_bspline_is_periodic_and_interpolates() {
        // sin on one period, 9 points, cubic: s(x_i) = y_i and the first and second derivatives
        // at both ends of the period agree (what the old placeholder did not enforce)
        let n = 9;
        let x: Array1<f64> = (0..n)
            .map(|i| 2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64)
            .collect();
        let mut y: Array1<f64> = x.mapv(f64::sin);
        y[n - 1] = y[0];
        let period = x[n - 1] - x[0];
        let s = make_periodic_bspline(&x.view(), &y.view(), 3, period).expect("periodic spline");
        for i in 0..n {
            assert!((s.evaluate(x[i]).expect("eval") - y[i]).abs() < 1e-13);
        }
        for order in 1..=2 {
            let left = s.derivative(x[0], order).expect("d at left");
            let right = s.derivative(x[n - 1] - 1e-12, order).expect("d at right");
            assert!(
                (left - right).abs() < 1e-8,
                "order {order}: {left} vs {right}"
            );
        }
        // 1.5 periods away
        let shifted = s.evaluate(1.0 + 1.5 * period).expect("eval");
        let direct = s.evaluate(1.0 + 0.5 * period).expect("eval");
        assert!((shifted - direct).abs() < 1e-12);
    }

    #[test]
    fn test_make_periodic_bspline_rejects_mismatched_ends_and_wrong_period() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 0.0, -1.0, 0.5];
        assert!(make_periodic_bspline(&x.view(), &y.view(), 3, 4.0).is_err());
        let y = array![0.5, 1.0, 0.0, -1.0, 0.5];
        assert!(make_periodic_bspline(&x.view(), &y.view(), 3, 3.0).is_err());
        assert!(make_periodic_bspline(&x.view(), &y.view(), 3, 4.0).is_ok());
    }
}
