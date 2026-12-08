//! Factory functions for creating B-splines
//!
//! This module provides convenient factory functions for creating B-splines
//! with different fitting methods and knot configurations.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, RemAssign, Sub, SubAssign};

use crate::advanced::barycentric::{frexp, ldexp};
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::solve_any_scale;

use super::core::{basis_values, find_interval, BSpline};
use super::solvers::{
    eliminate_banded, solve_banded_least_squares_givens, solve_banded_partial_pivoting,
    solve_linear_system,
};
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
        (x.iter().copied().collect(), k.div_ceil(2))
    } else {
        (
            (0..n - 1)
                .map(|i| {
                    let mid = (x[i] + x[i + 1]) * half;
                    if mid.is_finite() {
                        mid
                    } else {
                        // the sum overflows only for abscissae near the top of the range,
                        // whose halves are exact
                        x[i] * half + x[i + 1] * half
                    }
                })
                .collect(),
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
    t.extend(std::iter::repeat_n(x[0], k + 1));
    t.extend_from_slice(interior);
    t.extend(std::iter::repeat_n(x[n - 1], k + 1));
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
/// The result is the spline `scipy.interpolate.make_lsq_spline(x, y, t, k, w)` (method `"qr"`)
/// returns: the coefficients `c` minimising `sum_j (w_j (S(x_j) - y_j))^2` over the splines
/// `S = sum_i c_i B_i(.; t)` of degree `k` on the **full** knot vector `t` (`t.len() - k - 1`
/// coefficients; there is no automatic padding of the end knots).
///
/// **The weights multiply the residuals, as in SciPy** (`w_j` enters the objective squared; a
/// conventional "inverse variance" weight `v_j` corresponds to `w_j = sqrt(v_j)`).  Before this
/// was aligned with SciPy the function minimised `sum_j w_j (S(x_j) - y_j)^2`, i.e. it used
/// `sqrt(w_j)` where SciPy uses `w_j`.
///
/// The problem is solved on the banded design matrix by Givens rotations (`O(m k^2)`), not
/// through the normal equations: the conditioning of the fit enters once and not squared (for a
/// degree 5 fit on strongly clustered knots the normal equations lose about five more digits).
///
/// # Errors
///
/// Like SciPy the function validates its input and returns an error for: `x` and `y` (and `w`)
/// of different length, non-finite `x`, `y`, `t` or `w`, `x` not sorted non-decreasingly, `t` not
/// non-decreasing, fewer than `k + 1` data points, a data point outside the base interval
/// `[t[k], t[n]]` of the spline (`n = t.len() - k - 1`; SciPy rejects the same points either with
/// its "Out of bounds" check or when its interval search fails), fewer than `2 (k + 1)` knots.
/// Where SciPy returns garbage (`NaN` coefficients, or an arbitrary minimiser) for a rank
/// deficient problem, this function returns an error as well: the Schoenberg-Whitney conditions
/// (strictly increasing data points `x_{i_j}` with `B_j(x_{i_j}) > 0`, `j = 0 .. n-1`, among the
/// points with non-zero weight) are checked explicitly, and a numerically singular triangular
/// factor is an error too.  A zero weight removes the point; a negative weight acts like its
/// absolute value (as in SciPy).
///
/// # Arguments
///
/// * `x` - Sample points (non-decreasing; repeated abscissae are allowed)
/// * `y` - Sample values
/// * `t` - Full knot vector (non-decreasing, length `n + k + 1`)
/// * `k` - Degree of the B-spline
/// * `w` - Optional weights (multiplying the residuals, see above)
/// * `extrapolate` - Extrapolation mode of the returned spline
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
    let m = x.len();
    if m != y.len() {
        return Err(InterpolateError::invalid_input(format!(
            "x and y must have the same length, got {} and {}",
            m,
            y.len()
        )));
    }
    if let Some(weights) = w {
        if weights.len() != m {
            return Err(InterpolateError::invalid_input(format!(
                "weights must have the same length as x, got {} and {}",
                weights.len(),
                m
            )));
        }
        if weights.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "weights must be finite".to_string(),
            ));
        }
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "x and y must be finite".to_string(),
        ));
    }
    if t.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "the knot vector must be finite".to_string(),
        ));
    }
    if m < k + 1 {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            m,
            &format!("degree {k} least-squares B-spline"),
        ));
    }
    if t.windows(2).into_iter().any(|p| p[1] < p[0]) {
        return Err(InterpolateError::invalid_input(
            "the knot vector must be non-decreasing".to_string(),
        ));
    }
    if x.windows(2).into_iter().any(|p| p[1] < p[0]) {
        return Err(InterpolateError::invalid_input(
            "x must be sorted in non-decreasing order".to_string(),
        ));
    }
    if t.len() < 2 * (k + 1) {
        return Err(InterpolateError::invalid_input(format!(
            "need at least 2(k+1) = {} knots for degree {} spline, got {}",
            2 * (k + 1),
            k,
            t.len()
        )));
    }

    // number of coefficients; the base interval of the spline is [t[k], t[n]]
    let n = t.len() - k - 1;
    let lo = t[k];
    let hi = t[n];
    if let Some(bad) = x.iter().find(|&&v| v < lo || v > hi) {
        return Err(InterpolateError::invalid_input(format!(
            "data point {bad} lies outside the base interval [{lo}, {hi}] = [t[k], t[n]] of the spline"
        )));
    }

    // banded weighted design matrix: row i holds B_{off_i}(x_i) .. B_{off_i + k}(x_i), times w_i
    let width = k + 1;
    let mut offsets = Vec::with_capacity(m);
    let mut values = scirs2_core::ndarray::Array2::<T>::zeros((m, width));
    let mut weights = Vec::with_capacity(m);
    // the same rows without the weights, for the Schoenberg-Whitney check
    let mut active = Vec::with_capacity(m);
    for i in 0..m {
        let span = find_interval(t, k, x[i]);
        let basis = basis_values(t, k, span, x[i]);
        let weight = w.map_or_else(T::one, |ws| ws[i]);
        offsets.push(span - k);
        for (p, &b) in basis.iter().enumerate() {
            values[[i, p]] = b * weight;
        }
        weights.push(weight);
        active.push(weight != T::zero());
    }

    check_schoenberg_whitney(x, &offsets, &values, &active, n)?;

    // The coefficients are linear in y.  The fit runs on the ordinates as they are, so that
    // each keeps its digits whatever the size of the others; where a product w_i y_i or a sum
    // of the rotations leaves the range it is repeated in two parts (`solve_any_scale`).
    let c = solve_any_scale(y, T::one(), "least-squares B-spline", |ordinates| {
        let rhs: Vec<T> = ordinates
            .iter()
            .zip(weights.iter())
            .map(|(&v, &weight)| v * weight)
            .collect();
        if rhs.iter().any(|v| !v.is_finite()) {
            // w_i y_i is beyond the range: not a solution, the caller scales and repeats
            return Ok(Array1::from_elem(n, T::nan()));
        }
        solve_banded_least_squares_givens(n, &offsets, &values, &rhs)
    })?;
    BSpline::new(t, &c.view(), k, extrapolate)
}

/// The binary exponent `e` (`frexp`) of the largest finite non-zero `|v|`, or 0.
fn max_exponent_of<T: Float>(values: impl Iterator<Item = T>) -> i32 {
    values
        .filter(|v| *v != T::zero() && v.is_finite())
        .map(|v| frexp(v).1)
        .max()
        .unwrap_or(0)
}

/// `2^shift * c` for coefficients fitted to data divided by `2^shift`; `Overflow` if one of
/// them is not representable.
fn scale_coefficients_back<T: Float>(mut c: Array1<T>, shift: i32) -> InterpolateResult<Array1<T>> {
    if shift != 0 {
        c.mapv_inplace(|v| ldexp(v, shift));
    }
    if c.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::overflow(
            "B-spline fit: a coefficient is not representable in the floating-point type",
        ));
    }
    Ok(c)
}

/// Check the Schoenberg-Whitney conditions for a banded collocation matrix.
///
/// The matrix has full column rank iff there are rows `i_0 < i_1 < .. < i_{n-1}` (rows with a
/// non-zero weight, strictly increasing abscissae) such that the entry of row `i_j` in column `j`
/// is positive (i.e. `t_j < x_{i_j} < t_{j+k+1}`, with the usual conventions at multiple knots and
/// at the end points).  The supports of the columns are intervals of rows with non-decreasing
/// ends, so the greedy choice of the first admissible row for each column decides.
fn check_schoenberg_whitney<T: Float + Debug>(
    x: &ArrayView1<T>,
    offsets: &[usize],
    values: &scirs2_core::ndarray::Array2<T>,
    active: &[bool],
    n: usize,
) -> InterpolateResult<()> {
    let m = offsets.len();
    let width = values.ncols();
    let mut cursor = 0usize;
    let mut last_x: Option<T> = None;
    for j in 0..n {
        let mut found = false;
        while cursor < m {
            let i = cursor;
            cursor += 1;
            if !active[i] {
                continue;
            }
            if let Some(prev) = last_x {
                if x[i] <= prev {
                    continue;
                }
            }
            let off = offsets[i];
            if j >= off && j < off + width && values[[i, j - off]].abs() > T::zero() {
                found = true;
                last_x = Some(x[i]);
                break;
            }
        }
        if !found {
            return Err(InterpolateError::invalid_input(format!(
                "the Schoenberg-Whitney conditions are violated: no admissible data point is left \
                 for basis function {j} of {n} (too few data points, or a gap in the data wider \
                 than the support of a basis function, or data of zero weight)"
            )));
        }
    }
    Ok(())
}

/// Create a B-spline with automatic knot selection
///
/// The function fits a least-squares spline ([`make_lsq_bspline`], unweighted) of degree `k` on
/// the following clamped knot vector, which is a heuristic that depends only on the number of
/// points and on `smoothing_factor`:
///
/// 1. `base = max(k + 1, m / 4)` (`m = x.len()`, integer division) and
///    `adjustment = floor(10 * smoothing_factor)`;
/// 2. the number of interior knots is `base / 2` if `adjustment > base / 2`, else
///    `base - adjustment`, and it is capped at `m - k - 1` so that the fit has no more
///    coefficients than data points;
/// 3. the `q` interior knots are the data abscissae `x[floor(i (m - 1) / (q + 1))]`,
///    `i = 1 .. q`; the end knots are `x[0]` and `x[m - 1]`, each with multiplicity `k + 1`.
///
/// A larger `smoothing_factor` therefore never increases the number of interior knots (a
/// smaller spline space: a smoother and less flexible fit), `smoothing_factor = 0` keeps the
/// maximum of `base`.  The knot sets for different factors are not nested, so the roughness of
/// the fitted spline is not guaranteed to be monotone in the factor.  When `q + k + 1 = m` the
/// fit interpolates the data.  This is not a SciPy function (`make_lsq_spline` with the same
/// knots gives the same coefficients).
///
/// # Arguments
///
/// * `x` - Sample points (sorted, finite, `x[0] < x[m-1]`)
/// * `y` - Sample values
/// * `k` - Degree of the B-spline
/// * `smoothing_factor` - Non-negative finite number controlling the number of knots (see above)
/// * `extrapolate` - Extrapolation mode
///
/// # Errors
///
/// Invalid input as for [`make_lsq_bspline`]; fewer than `k + 1` points; a negative or
/// non-finite `smoothing_factor`; data whose knots violate the Schoenberg-Whitney conditions
/// (e.g. large gaps) give an error and never a degenerate fit.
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

    let m = x.len();
    if m < k + 1 {
        return Err(InterpolateError::insufficient_points(
            k + 1,
            m,
            &format!("degree {} B-spline", k),
        ));
    }
    if !smoothing_factor.is_finite() || smoothing_factor < T::zero() {
        return Err(InterpolateError::invalid_input(
            "smoothing_factor must be finite and non-negative".to_string(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || x.windows(2).into_iter().any(|p| p[1] < p[0]) {
        return Err(InterpolateError::invalid_input(
            "x must be finite and sorted in non-decreasing order".to_string(),
        ));
    }

    // number of interior knots (documented rule)
    let base_knots = std::cmp::max(k + 1, m / 4);
    let ten = T::from_f64(10.0)
        .ok_or_else(|| InterpolateError::invalid_input("cannot convert 10.0".to_string()))?;
    let smoothing_adjustment = (smoothing_factor * ten)
        .floor()
        .to_usize()
        .unwrap_or(usize::MAX);
    let num_internal_knots = if smoothing_adjustment > base_knots / 2 {
        base_knots / 2
    } else {
        base_knots - smoothing_adjustment
    };
    let num_internal_knots = num_internal_knots.min(m - k - 1);

    let mut t = Array1::zeros(num_internal_knots + 2 * (k + 1));
    let t_len = t.len();
    for i in 0..=k {
        t[i] = x[0];
        t[t_len - 1 - i] = x[m - 1];
    }
    for i in 0..num_internal_knots {
        // x[floor(i (m - 1) / (q + 1))], i = 1 .. q, in exact integer arithmetic
        let index = ((i + 1) * (m - 1)) / (num_internal_knots + 1);
        t[k + 1 + i] = x[index];
    }

    make_lsq_bspline(x, y, &t.view(), k, None, extrapolate)
}

/// Create a smoothing B-spline with regularization
///
/// This is `scipy.interpolate.make_smoothing_spline(x, y, w=None, lam=lambda)`: the **natural
/// cubic smoothing spline** with knots at the data points that minimises
///
/// `sum_i (y_i - s(x_i))^2 + lambda * integral_{x_0}^{x_{n-1}} s''(u)^2 du`
///
/// (the minimiser over all twice differentiable functions is this spline, Reinsch 1967; larger
/// `lambda` gives a smoother curve, `lambda = 0` the natural cubic interpolating spline).  The
/// returned [`BSpline`] has degree 3, the knots `[x_0 x3, x_0 .. x_{n-1}, x_{n-1} x3]`
/// and `n + 2` coefficients, exactly SciPy's representation.  See [`make_smoothing_spline`] for
/// weights and for the automatic (generalized cross-validation) choice of `lambda`.
///
/// Before this function was aligned with SciPy it solved a different problem: an unweighted
/// least-squares fit on `generate_knots(x, k, "clamped")` knots with the penalty
/// `lambda * sum_i (c_i - 2 c_{i+1} + c_{i+2})^2` on second differences of the coefficients
/// (a P-spline penalty, not the integral of `s''^2`; for `k < 2` no penalty at all).
///
/// # Arguments
///
/// * `x` - Sample points (strictly increasing, finite, at least 5)
/// * `y` - Sample values (finite)
/// * `k` - Degree of the B-spline; it must be 3 (the natural smoothing spline is cubic, SciPy has
///   no other degree), any other value is an error
/// * `lambda` - Regularization parameter, finite and non-negative (higher = smoother)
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
    if k != 3 {
        return Err(InterpolateError::invalid_input(format!(
            "make_smoothing_bspline builds the natural cubic smoothing spline: the degree must be 3, got {k}"
        )));
    }
    make_smoothing_spline(x, y, None, Some(lambda), extrapolate)
}

// THIRD-PARTY NOTICE
//
// The smoothing-spline code from here down to `minimize_bounded` — the banded systems of
// `SmoothingSystem`, the band inverse after Hutchinson and de Hoog, and the generalized
// cross-validation score — follows the implementation of
// `scipy.interpolate.make_smoothing_spline` in SciPy 1.17.0
// (`scipy/interpolate/_bsplines.py`) closely enough to be treated as derived from it: the
// same matrices in the same storage, the same recursion, the same search interval for the
// regularization parameter.  It is used under SciPy's licence.  The copyright notice and the
// licence text are reproduced once in this file, in the notice above `minimize_bounded`
// below, and apply to this part as well.

/// The banded systems of the natural smoothing spline problem (SciPy's `make_smoothing_spline`).
///
/// `x_bands` is the 5 x n matrix `X` of the Reinsch-type formulation in the basis of natural
/// splines and `w_e` the 5 x n penalty matrix `W^{-1} E` (both in LAPACK storage for two sub- and
/// two super-diagonals: `ab[2 + i - j][j] = A[i][j]`); the coefficients `c` in the natural basis
/// solve `(X + lambda W^{-1} E) c = y` (de Boor, *A Practical Guide to Splines*, and
/// Zemlyanoy 2022 as used by SciPy).
struct SmoothingSystem<T> {
    x_bands: Array2<T>,
    w_e: Array2<T>,
    t: Array1<T>,
}

/// Coefficients of the divided difference `[x_0 .. x_{p-1}]`: `1 / prod_{j != i} (x_i - x_j)`.
fn divided_difference_coefficients<T: Float>(x: &[T]) -> Vec<T> {
    (0..x.len())
        .map(|i| {
            let mut prod = T::one();
            for (j, &xj) in x.iter().enumerate() {
                if j != i {
                    prod = prod * (x[i] - xj);
                }
            }
            T::one() / prod
        })
        .collect()
}

fn build_smoothing_system<T>(x: &ArrayView1<T>, w: &[T]) -> InterpolateResult<SmoothingSystem<T>>
where
    T: Float + FromPrimitive + Debug,
{
    let n = x.len();
    let xs: Vec<T> = x.iter().copied().collect();
    let mut t = Array1::<T>::zeros(n + 6);
    for i in 0..3 {
        t[i] = xs[0];
        t[n + 3 + i] = xs[n - 1];
    }
    for i in 0..n {
        t[3 + i] = xs[i];
    }

    // design matrix of the cubic B-spline basis on the knots t: row i, columns span-3 .. span
    let tv = t.view();
    let mut first_col = vec![0usize; n];
    let mut rows: Vec<Vec<T>> = Vec::with_capacity(n);
    for i in 0..n {
        let span = find_interval(&tv, 3, xs[i]);
        first_col[i] = span - 3;
        rows.push(basis_values(&tv, 3, span, xs[i]));
    }
    // Xb[i][j] of SciPy's code (design matrix, n rows and n + 2 columns)
    let xb = |i: usize, j: usize| -> T {
        let c0 = first_col[i];
        if j >= c0 && j < c0 + 4 {
            rows[i][j - c0]
        } else {
            T::zero()
        }
    };

    let two = T::one() + T::one();
    let six = T::from_f64(6.0)
        .ok_or_else(|| InterpolateError::invalid_input("cannot convert 6.0".to_string()))?;

    // X in the basis of natural splines, (2.1.7) of Zemlyanoy / de Boor
    let mut xm = Array2::<T>::zeros((5, n));
    for i in 1..4 {
        for j in 0..n - 4 {
            xm[[i, 2 + j]] = xb(i + j, 3 + j);
        }
    }
    // first elements
    xm[[1, 1]] = xb(0, 0);
    xm[[2, 0]] = (xs[2] + xs[1] - two * xs[0]) * xb(0, 0);
    xm[[2, 1]] = xb(1, 1) + xb(1, 2);
    xm[[3, 0]] = (xs[2] - xs[0]) * xb(1, 1);
    xm[[3, 1]] = xb(2, 2);
    // last elements
    xm[[1, n - 2]] = xb(n - 3, n - 1);
    xm[[1, n - 1]] = (xs[n - 1] - xs[n - 3]) * xb(n - 2, n);
    xm[[2, n - 2]] = xb(n - 2, n - 1) + xb(n - 2, n);
    xm[[2, n - 1]] = (two * xs[n - 1] - xs[n - 2] - xs[n - 3]) * xb(n - 1, n + 1);
    xm[[3, n - 2]] = xb(n - 1, n + 1);

    // penalty matrix divided by the weights: W^{-1} E
    let mut we = Array2::<T>::zeros((5, n));
    let d = divided_difference_coefficients(&xs[..3]);
    for (r, v) in d.iter().enumerate() {
        we[[2 + r, 0]] = *v / w[r];
    }
    let d = divided_difference_coefficients(&xs[..4]);
    for (r, v) in d.iter().enumerate() {
        we[[1 + r, 1]] = *v / w[r];
    }
    for j in 2..n - 2 {
        let d = divided_difference_coefficients(&xs[j - 2..j + 3]);
        let scale = xs[j + 2] - xs[j - 2];
        for (r, v) in d.iter().enumerate() {
            we[[r, j]] = scale * *v / w[j - 2 + r];
        }
    }
    let d = divided_difference_coefficients(&xs[n - 4..]);
    for (r, v) in d.iter().enumerate() {
        we[[r, n - 2]] = -*v / w[n - 4 + r];
    }
    let d = divided_difference_coefficients(&xs[n - 3..]);
    for (r, v) in d.iter().enumerate() {
        we[[r, n - 1]] = *v / w[n - 3 + r];
    }
    we.mapv_inplace(|v| v * six);

    Ok(SmoothingSystem {
        x_bands: xm,
        w_e: we,
        t,
    })
}

/// Solve `(X + lambda W^{-1} E) c = y` (5 banded, LU with partial pivoting) for `y` as it is.
/// The unknowns `c` are larger than the B-spline coefficients formed from them (by the
/// reciprocal of a knot gap of the normalised abscissae), so for data next to the largest
/// number of the type the result may not be finite although the coefficients are: the
/// caller decides (`make_smoothing_spline` repeats the solve for scaled ordinates).
fn solve_smoothing_bands<T>(
    sys: &SmoothingSystem<T>,
    lambda: T,
    y: &[T],
) -> InterpolateResult<Array1<T>>
where
    T: Float + Debug,
{
    let n = y.len();
    // LAPACK band storage (2, 2) -> the row layout of `solve_banded_partial_pivoting`
    // (entry (i, j - i + 2)), plus 2 workspace columns for the fill-in
    let mut bands = Array2::<T>::zeros((n, 7));
    for i in 0..n {
        let j_lo = i.saturating_sub(2);
        let j_hi = (i + 2).min(n - 1);
        for j in j_lo..=j_hi {
            let r = 2 + i - j;
            bands[[i, j + 2 - i]] = sys.x_bands[[r, j]] + lambda * sys.w_e[[r, j]];
        }
    }
    eliminate_banded(2, 2, bands, Array1::from_vec(y.to_vec()))
}

/// `X^T W Y` for 5-banded `X`, `Y` (storage 5 x n): the 4 upper bands of the (symmetric) product,
/// `res[3 - d][i + d] = (X^T W Y)[i][i + d]`.
fn banded_xt_w_y<T: Float>(x: &Array2<T>, w: &[T], y: &Array2<T>) -> Array2<T> {
    let n = x.ncols();
    let mut wy = y.clone();
    for r in 0..5 {
        for j in 0..n {
            // row index of the matrix entry stored at (r, j)
            let i = (j + r) as isize - 2;
            if i >= 0 && (i as usize) < n {
                wy[[r, j]] = wy[[r, j]] * w[i as usize];
            }
        }
    }
    let mut res = Array2::<T>::zeros((4, n));
    for i in 0..n {
        for j in 0..(n - i).min(4) {
            let mut sum = T::zero();
            for q in 0..(5 - j) {
                sum = sum + x[[j + q, i]] * wy[[q, i + j]];
            }
            res[[3 - j, i + j]] = sum;
        }
    }
    res
}

/// Three central bands of the inverse of the symmetric positive definite band matrix
/// `A = U^T D^{-1} U` (`A` given by its 4 upper bands, Hutchinson and de Hoog, *Numer. Math.*
/// 47 (1985), as in SciPy).  The first output row (third super-diagonal) is zero, like SciPy's.
fn banded_inverse_bands<T: Float + Debug>(a: &Array2<T>) -> InterpolateResult<Array2<T>> {
    let n = a.ncols();
    // upper Cholesky factor in the same storage, U[3 - d][j] = U[j - d][j]
    let mut u = Array2::<T>::zeros((4, n));
    for i in 0..n {
        let mut s = a[[3, i]];
        for k in i.saturating_sub(3)..i {
            let v = u[[3 - (i - k), i]];
            s = s - v * v;
        }
        // a NaN pivot is rejected as well
        if s.is_nan() || s <= T::zero() {
            return Err(InterpolateError::numerical_error(
                "the smoothing problem is ill-posed (the matrix of the GCV criterion is not positive definite)",
            ));
        }
        let diag = s.sqrt();
        u[[3, i]] = diag;
        for j in (i + 1)..(i + 4).min(n) {
            let mut sum = a[[3 - (j - i), j]];
            for k in j.saturating_sub(3)..i {
                sum = sum - u[[3 - (i - k), i]] * u[[3 - (j - k), j]];
            }
            u[[3 - (j - i), j]] = sum / diag;
        }
    }
    // unit upper triangular factor and D = 1 / diag^2
    let mut dvec = vec![T::zero(); n];
    for i in 0..n {
        dvec[i] = T::one() / (u[[3, i]] * u[[3, i]]);
    }
    for d in 1..4 {
        for j in d..n {
            let a_diag = u[[3, j - d]];
            u[[3 - d, j]] = u[[3 - d, j]] / a_diag;
        }
    }
    for i in 0..n {
        u[[3, i]] = T::one();
    }

    let mut b = Array2::<T>::zeros((4, n));
    for i in (0..n).rev() {
        let rng = 3.min(n - i - 1);
        for j in (0..=rng).rev() {
            let mut sum = T::zero();
            if j == 0 {
                for k in 1..=rng {
                    sum = sum - u[[3 - k, i + k]] * b[[3 - k, i + k]];
                }
                sum = sum + dvec[i];
                b[[3, i]] = sum;
            } else {
                for k in 1..=rng {
                    let diag = k.abs_diff(j);
                    let ind = i + k.min(j);
                    sum = sum - u[[3 - k, i + k]] * b[[3 - diag, ind + diag]];
                }
                b[[3 - j, i + j]] = sum;
            }
        }
    }
    for j in 0..n {
        b[[0, j]] = T::zero();
    }
    Ok(b)
}

/// Pre-computed banded products for evaluating the GCV criterion at many `lambda`.
struct GcvContext<T> {
    xt_wx: Array2<T>,
    xt_e: Array2<T>,
}

/// The generalized cross-validation score (Wahba 1990; Craven and Wahba 1979)
/// `GCV(lambda) = (|y - S_lambda y|^2 / n) / (1 - tr(S_lambda) / n)^2`, where `S_lambda` is the
/// linear smoother `y -> s`; computed in `O(n)` operations as in SciPy's `_gcv`.
fn gcv_score<T>(
    sys: &SmoothingSystem<T>,
    ctx: &GcvContext<T>,
    lambda: T,
    y: &[T],
) -> InterpolateResult<T>
where
    T: Float + Debug,
{
    let n = y.len();
    let c = solve_smoothing_bands(sys, lambda, y)?;
    // (y is normalised here: a solution that is not finite is a singular system)
    if c.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::NumericalInstability {
            message: "the smoothing spline system is singular to working precision".to_string(),
        });
    }
    // residual y - s = lambda W^{-1} E c
    let mut numer = T::zero();
    for i in 0..n {
        let mut res = T::zero();
        for r in 0..5 {
            let col = (i + 2) as isize - r as isize;
            if col >= 0 && (col as usize) < n {
                let col = col as usize;
                res = res + sys.w_e[[r, col]] * c[col];
            }
        }
        let v = lambda * res;
        numer = numer + v * v;
    }
    let n_t = T::from(n)
        .ok_or_else(|| InterpolateError::invalid_input("n not representable".to_string()))?;
    numer = numer / n_t;

    let mut lhs = ctx.xt_wx.clone();
    lhs.zip_mut_with(&ctx.xt_e, |l, &e| *l = *l + lambda * e);
    let b_inv = banded_inverse_bands(&lhs)?;
    let mut trace = T::zero();
    for r in 0..4 {
        let factor = if r < 3 { T::one() + T::one() } else { T::one() };
        for j in 0..n {
            trace = trace + factor * b_inv[[r, j]] * ctx.xt_wx[[r, j]];
        }
    }
    let denom = T::one() - trace / n_t;
    Ok(numer / (denom * denom))
}

// THIRD-PARTY NOTICE
//
// The function below is a translation into Rust of the bounded scalar
// minimizer of SciPy 1.17.0 (`scipy.optimize.fminbound`,
// `scipy/optimize/_optimize.py`), used under SciPy's licence, reproduced here
// as its conditions require:
//
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
/// Bounded Brent minimisation (`scipy.optimize.minimize_scalar(method='bounded')`, i.e.
/// `fminbound`) of `f` on `[lo, hi]` with the absolute tolerance `xatol` (SciPy's GCV uses
/// `1e-5`; the caller passes it in the units of its, possibly rescaled, variable) and at most 500
/// evaluations: a faithful port, so that the chosen `lambda` is the one SciPy's GCV selection
/// finds.
fn minimize_bounded<T, F>(mut f: F, lo: T, hi: T, xatol: T) -> InterpolateResult<T>
where
    T: Float + Debug,
    F: FnMut(T) -> InterpolateResult<T>,
{
    // SciPy uses the literal 2.2e-16 here
    let sqrt_eps = T::from(2.2e-16_f64.sqrt())
        .ok_or_else(|| InterpolateError::invalid_input("sqrt_eps not representable".to_string()))?;
    let half = T::from(0.5).ok_or_else(|| InterpolateError::invalid_input("0.5".to_string()))?;
    let three = T::from(3.0).ok_or_else(|| InterpolateError::invalid_input("3".to_string()))?;
    let two = T::from(2.0).ok_or_else(|| InterpolateError::invalid_input("2".to_string()))?;
    let five = T::from(5.0).ok_or_else(|| InterpolateError::invalid_input("5".to_string()))?;
    let golden_mean = half * (three - five.sqrt());
    let sign_of = |v: T| -> T {
        // np.sign(v) + (v == 0)
        if v > T::zero() {
            T::one()
        } else if v < T::zero() {
            -T::one()
        } else {
            T::one()
        }
    };

    let (mut a, mut b) = (lo, hi);
    let mut fulc = a + golden_mean * (b - a);
    let mut nfc = fulc;
    let mut xf = fulc;
    let mut rat = T::zero();
    let mut e = T::zero();
    let mut fx = f(xf)?;
    let mut num = 1usize;
    let mut ffulc = fx;
    let mut fnfc = fx;
    let mut xm = half * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / three;
    let mut tol2 = two * tol1;
    let mut fu = T::infinity();

    while (xf - xm).abs() > (tol2 - half * (b - a)) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = two * (q - r);
            if q > T::zero() {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;
            if p.abs() < (half * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                let x_try = xf + rat;
                if (x_try - a) < tol2 || (b - x_try) < tol2 {
                    rat = tol1 * sign_of(xm - xf);
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let x_new = xf + sign_of(rat) * rat.abs().max(tol1);
        fu = f(x_new)?;
        num += 1;
        if fu <= fx {
            if x_new >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x_new;
            fx = fu;
        } else {
            if x_new < xf {
                a = x_new;
            } else {
                b = x_new;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x_new;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x_new;
                ffulc = fu;
            }
        }
        xm = half * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / three;
        tol2 = two * tol1;
        if num >= 500 {
            return Err(InterpolateError::numerical_error(
                "unable to find the minimum of the GCV function: maximum number of function calls reached",
            ));
        }
    }
    if xf.is_nan() || fx.is_nan() || fu.is_nan() {
        return Err(InterpolateError::numerical_error(
            "unable to find the minimum of the GCV function: NaN encountered",
        ));
    }
    Ok(xf)
}

fn validate_smoothing_input<T: Float + Debug>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    w: Option<&ArrayView1<T>>,
) -> InterpolateResult<Vec<T>> {
    let n = x.len();
    if y.len() != n {
        return Err(InterpolateError::invalid_input(format!(
            "x and y must have the same length, got {} and {}",
            n,
            y.len()
        )));
    }
    if n < 5 {
        return Err(InterpolateError::insufficient_points(
            5,
            n,
            "natural cubic smoothing spline",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::invalid_input(
            "x and y must be finite".to_string(),
        ));
    }
    if x.windows(2).into_iter().any(|p| p[1] <= p[0]) {
        return Err(InterpolateError::invalid_input(
            "x must be strictly increasing".to_string(),
        ));
    }
    match w {
        None => Ok(vec![T::one(); n]),
        Some(weights) => {
            if weights.len() != n {
                return Err(InterpolateError::invalid_input(format!(
                    "weights must have the same length as x, got {} and {}",
                    weights.len(),
                    n
                )));
            }
            // written so that NaN and infinity are rejected as well
            if weights
                .iter()
                .any(|&v| v.is_nan() || v.is_infinite() || v <= T::zero())
            {
                return Err(InterpolateError::invalid_input(
                    "weights must be finite and positive".to_string(),
                ));
            }
            Ok(weights.iter().copied().collect())
        }
    }
}

/// Create the natural cubic smoothing spline of SciPy's `make_smoothing_spline`
///
/// `scipy.interpolate.make_smoothing_spline(x, y, w, lam)`: the minimiser of
///
/// `sum_i w_i (y_i - s(x_i))^2 + lam * integral_{x_0}^{x_{n-1}} s''(u)^2 du`
///
/// among all twice differentiable functions; it is a natural cubic spline with knots at the
/// data (Reinsch 1967).  The returned [`BSpline`] has degree 3, the knot vector
/// `[x_0, x_0, x_0, x_0, x_1, .., x_{n-2}, x_{n-1}, x_{n-1}, x_{n-1}, x_{n-1}]` and `n + 2`
/// coefficients, the same representation SciPy returns.  The weights `w` multiply the squared
/// residuals here (SciPy's `make_lsq_spline` multiplies the residuals instead).
///
/// The banded system is the one SciPy solves (the basis of natural splines of de Boor's book,
/// solved by LU with partial pivoting in `O(n)`).
///
/// With `lam = None` the parameter is chosen by generalized cross-validation exactly as SciPy
/// does: the minimiser of `GCV(lam)` on `(0, n)` found by bounded Brent minimisation (`xatol =
/// 1e-5`, a port of `scipy.optimize.fminbound`), with the criterion evaluated in `O(n)` by the
/// Hutchinson-de Hoog recursion.  The same `lambda` is available from
/// [`gcv_smoothing_lambda`].  GCV can have several local minima; like SciPy's, the result is the
/// local minimum the bounded search finds.
///
/// # Arguments
///
/// * `x` - Abscissae: strictly increasing, finite, at least 5
/// * `y` - Ordinates (finite)
/// * `w` - Optional positive finite weights (default: all ones)
/// * `lam` - Optional regularization parameter, finite and `>= 0`; `None` selects it by GCV
/// * `extrapolate` - Extrapolation mode of the returned spline
///
/// # Errors
///
/// As in SciPy (`ValueError`): fewer than 5 points, `x` not strictly increasing, a non-positive
/// weight, a negative `lam`, a GCV problem that is ill posed or whose minimisation fails.  Non
/// finite inputs and a NaN `lam` are errors as well.
///
/// # Scale of the data
///
/// The problem is solved on abscissae divided by an even power of two `2^a` (span in
/// `[1/4, 4)`) and ordinates divided by a power of two, with `lam` replaced by
/// `lam 2^(-3a)` (the penalty `integral s''(x)^2 dx` scales with `2^(-3a)`; the B-spline
/// coefficients are unchanged): subnormal, tiny or huge abscissa gaps and data up to
/// `f64::MAX` work with an explicit `lam`, and scaling `x` by `2^a` together with `lam` by
/// `2^(3a)` gives the same coefficients (bit for bit when the scaled abscissae are exact, that
/// is, not subnormal).  A coefficient out of range is `Overflow`; a `lam` whose rescaled value
/// `lam 2^(-3a)` exceeds the range, and abscissae with a gap below the smallest positive
/// number times their span, are `NumericalInstability`.  A gap that is merely far smaller
/// than the span is accepted and costs about `eps / gap` of accuracy (the system is that
/// badly conditioned, as it is in SciPy): for `x = [0, g, 2g, 1, 2, 3]` and `lam = 0` the
/// largest deviation of the spline from the data is `7e-9` for `g = 1e-8`, `8.5e-5` for
/// `1e-12` and `0.24` for `1e-16`.
///
/// The GCV choice (`lam = None`) keeps SciPy's definition — search interval `(0, n)` and
/// tolerance `1e-5` in the units of `lam` — which is not scale-invariant, and it fails where
/// SciPy's does.  For a small span the interval `(0, n)` holds only values of `lam` that
/// smooth the data away entirely, and the search ends in the "ill-posed" error, as
/// `scipy.interpolate.make_smoothing_spline` does (SciPy 1.17.0, uniformly spaced data: below a
/// span of about `2e-3` for 50 points, `3e-4` for 20, `7e-6` for 8).  For a large span it
/// returns the interpolating limit.  Where the rescaled interval or tolerance is not a normal
/// number of the type — spans below about `2^-339` or above about `2^336` in double precision
/// — the result is `NumericalInstability` (SciPy still answers for some data up to `2^348`).
/// Pass `lam` explicitly in all these cases.
pub fn make_smoothing_spline<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    w: Option<&ArrayView1<T>>,
    lam: Option<T>,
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
    let wv = validate_smoothing_input(x, y, w)?;
    let n = x.len();
    // the problem on normalised abscissae (see `normalised_abscissae`); lambda is rescaled
    let (xn, x_shift) = normalised_abscissae(x)?;
    let sys = build_smoothing_system(&ArrayView1::from(&xn[..]), &wv)?;
    // The GCV choice of lambda does not depend on the scale of y: it is made for
    // y / 2^shift (max |y| / 2^shift in [1/2, 1)), so that the residual sums of squares exist
    // for data at either end of the range.  The spline itself is linear in y and is solved
    // for the ordinates as they are (see below).
    let shift = max_exponent_of(y.iter().copied());
    let yv: Vec<T> = y.iter().map(|&v| ldexp(v, -shift)).collect();
    let lambda = match lam {
        Some(l) => {
            if l.is_nan() || l < T::zero() || l.is_infinite() {
                return Err(InterpolateError::invalid_input(
                    "the regularization parameter must be finite and non-negative".to_string(),
                ));
            }
            let scaled = ldexp(l, -3 * x_shift);
            if !scaled.is_finite() {
                return Err(InterpolateError::NumericalInstability {
                    message: format!(
                        "the regularization parameter {l:?} is too large for the scale of the \
                         abscissae: lambda / (abscissa scale)^3 exceeds the range of the \
                         floating-point type"
                    ),
                });
            }
            scaled
        }
        None => optimal_lambda(&sys, &wv, &yv, x_shift)?,
    };
    // The coefficients are linear in y: solved for the ordinates as they are, so that each
    // keeps its digits whatever the size of the others, and in two parts where a sum leaves
    // the range (`solve_any_scale`: `Overflow` for a coefficient that is not representable,
    // `NumericalInstability` for a system that is singular to working precision).
    let t = &sys.t;
    let two = T::one() + T::one();
    let coef = solve_any_scale(y, T::one(), "smoothing spline", |ordinates| {
        let values: Vec<T> = ordinates.iter().copied().collect();
        let c = solve_smoothing_bands(&sys, lambda, &values)?;
        // back to the B-spline basis, (2.2.10) of de Boor / SciPy
        let mut coef = Array1::<T>::zeros(n + 2);
        let (c0, c1) = (c[0], c[1]);
        let (cm0, cm1) = (c[n - 1], c[n - 2]);
        coef[0] = c0 * (t[5] + t[4] - two * t[3]) + c1;
        coef[1] = c0 * (t[5] - t[3]) + c1;
        for i in 1..n - 1 {
            coef[1 + i] = c[i];
        }
        coef[n] = cm0 * (t[n + 2] - t[n]) + cm1;
        coef[n + 1] = cm0 * (two * t[n + 2] - t[n + 1] - t[n]) + cm1;
        Ok(coef)
    })?;
    // the B-spline coefficients do not depend on the scale of x; the knots are the data
    let mut knots = Array1::<T>::zeros(n + 6);
    for i in 0..3 {
        knots[i] = x[0];
        knots[n + 3 + i] = x[n - 1];
    }
    for i in 0..n {
        knots[3 + i] = x[i];
    }
    BSpline::new(&knots.view(), &coef.view(), 3, extrapolate)
}

/// The GCV choice of the regularization parameter of the normalised problem (abscissae divided
/// by `2^x_shift`): SciPy searches `lambda` on `(0, n)` with the absolute tolerance `1e-5`; in
/// the normalised problem the same search is `lambda' = lambda 2^(-3 x_shift)` on
/// `(0, n 2^(-3 x_shift))` with the tolerance `1e-5 2^(-3 x_shift)` (exact power-of-two
/// scalings, so Brent's iteration is the same).  An error when that interval or tolerance is
/// not representable (abscissae spanning less than about `2^-340` or more than about `2^350`).
fn optimal_lambda<T>(
    sys: &SmoothingSystem<T>,
    w: &[T],
    y: &[T],
    x_shift: i32,
) -> InterpolateResult<T>
where
    T: Float + Debug,
{
    let n = y.len();
    let ctx = GcvContext {
        xt_wx: banded_xt_w_y(&sys.x_bands, w, &sys.x_bands),
        xt_e: banded_xt_w_y(&sys.x_bands, w, &sys.w_e),
    };
    let upper = T::from(n)
        .ok_or_else(|| InterpolateError::invalid_input("n not representable".to_string()))?;
    let xatol = T::from(1e-5)
        .ok_or_else(|| InterpolateError::invalid_input("xatol not representable".to_string()))?;
    let upper = ldexp(upper, -3 * x_shift);
    let xatol = ldexp(xatol, -3 * x_shift);
    if !upper.is_finite() || xatol < T::min_positive_value() {
        return Err(InterpolateError::NumericalInstability {
            message: "generalized cross-validation cannot select lambda at this scale of the \
                      abscissae: SciPy's search interval (0, n) and tolerance 1e-5 for lambda, \
                      which scale with the cube of the abscissa spacing, leave the range of the \
                      floating-point type; pass lambda explicitly"
                .to_string(),
        });
    }
    minimize_bounded(|lam| gcv_score(sys, &ctx, lam, y), T::zero(), upper, xatol)
}

/// The abscissae of a smoothing problem divided by an even power of two `2^a` (`a` such that
/// the span lies in `[1/4, 4)`): the smoothing spline is equivariant under `x -> 2^a x`,
/// `lambda -> 2^(3a) lambda` (the penalty `integral s''(x)^2 dx` scales with `2^(-3a)`; the
/// B-spline coefficients do not change), and the normalised problem has neither overflowing
/// nor subnormal divided differences.  The exponent is even so that the square roots of the
/// GCV recursion scale exactly.  The scaling is exact unless a scaled abscissa is subnormal.
///
/// # Errors
///
/// `NumericalInstability` when two abscissae are no longer distinct after the scaling: a gap
/// below the smallest positive number of the type times the span (two points `1e-320` apart
/// in a data set that reaches to `1e300`).  The divided differences of the penalty are not
/// representable for such a gap, in whatever way the abscissae are shifted or scaled.
fn normalised_abscissae<T: Float>(x: &ArrayView1<T>) -> InterpolateResult<(Vec<T>, i32)> {
    let n = x.len();
    let span = x[n - 1] - x[0];
    let span_exp = if span.is_finite() {
        frexp(span).1
    } else {
        let two = T::one() + T::one();
        frexp(x[n - 1] / two - x[0] / two).1 + 1
    };
    let a = 2 * span_exp.div_euclid(2);
    let scaled: Vec<T> = x.iter().map(|&v| ldexp(v, -a)).collect();
    let increasing = scaled.windows(2).all(|p| p[0] < p[1]);
    if increasing && scaled.iter().all(|v| v.is_finite()) {
        Ok((scaled, a))
    } else {
        Err(InterpolateError::NumericalInstability {
            message: "smoothing spline: two abscissae coincide at the scale of their span (a \
                      gap below the smallest positive number of the floating-point type times \
                      the span); the penalty is not representable for such data"
                .to_string(),
        })
    }
}

/// The regularization parameter `scipy.interpolate.make_smoothing_spline(x, y, w, lam=None)`
/// chooses by generalized cross-validation (see [`make_smoothing_spline`]).
///
/// # Errors
///
/// The input errors of [`make_smoothing_spline`] and a failure of the GCV minimisation;
/// `NumericalInstability` where SciPy's search interval for `lambda` cannot be represented at
/// the scale of the abscissae (see [`make_smoothing_spline`], "Scale of the data").
pub fn gcv_smoothing_lambda<T>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    w: Option<&ArrayView1<T>>,
) -> InterpolateResult<T>
where
    T: Float + FromPrimitive + Debug,
{
    let wv = validate_smoothing_input(x, y, w)?;
    let (xn, x_shift) = normalised_abscissae(x)?;
    let sys = build_smoothing_system(&ArrayView1::from(&xn[..]), &wv)?;
    // GCV(lambda) scales with y^2 only: the minimiser of the normalised data is the same
    let shift = max_exponent_of(y.iter().copied());
    let yv: Vec<T> = y.iter().map(|&v| ldexp(v, -shift)).collect();
    let lambda = ldexp(optimal_lambda(&sys, &wv, &yv, x_shift)?, 3 * x_shift);
    if lambda.is_finite() {
        Ok(lambda)
    } else {
        Err(InterpolateError::overflow(
            "the GCV regularization parameter is not representable in the floating-point type",
        ))
    }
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
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if (1..n).any(|i| !(x[i] > x[i - 1])) {
        return Err(InterpolateError::invalid_input(
            "x values must be strictly increasing".to_string(),
        ));
    }
    let range = x[n - 1] - x[0];
    let tolerance = T::from_f64(1e-10).unwrap_or_else(T::epsilon);
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !((period - range).abs() <= tolerance * range) {
        return Err(InterpolateError::invalid_input(format!(
            "period {period} must equal x[n-1] - x[0] = {range}"
        )));
    }
    // numpy.allclose(y[0], y[-1], atol=1e-15), rtol = 1e-5
    let atol = T::from_f64(1e-15).unwrap_or_else(T::epsilon);
    let rtol = T::from_f64(1e-5).unwrap_or_else(T::epsilon);
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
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
    if k.is_multiple_of(2) {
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
