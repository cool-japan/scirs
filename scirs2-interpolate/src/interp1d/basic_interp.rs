//! Basic interpolation methods (linear, nearest, cubic)
//!
//! This module provides the fundamental interpolation methods behind
//! [`Interp1d`](super::Interp1d): nearest neighbour, piecewise linear and the uniform
//! Catmull-Rom cubic.
//!
//! ## Computational Complexity
//!
//! | Method | Construction | Single Eval | Batch Eval | Memory |
//! |--------|-------------|-------------|------------|--------|
//! | Nearest | O(1) | O(1) | O(m) | O(1) |
//! | Linear | O(1) | O(1) | O(m) | O(1) |
//! | Cubic | O(1) | O(1) | O(m) | O(1) |
//!
//! Where n = number of data points, m = number of evaluation points (the segment search of
//! `Interp1d` adds O(log n) per point).
//!
//! ## Method Selection Guide
//!
//! - **Nearest neighbor**: Use for data with discrete jumps or when preserving exact values is critical
//! - **Linear**: Best balance of speed and smoothness for most applications
//! - **Cubic**: A smoother curve through the data; C1 on uniformly spaced knots only
//!
//! ## Numerical Stability
//!
//! The linear and the cubic formula are evaluated with the fraction
//! `t = (x - x_i) / (x_{i+1} - x_i)` in one of three ways, which give the same result bit for
//! bit wherever more than one applies:
//!
//! 1. on the numbers as they are, when every ordinate involved is zero or between `2^-145`
//!    and `2^145` in magnitude (`f64`; `2^±17` for `f32`) and so is the fraction: then no
//!    operation of the formula can over- or underflow;
//! 2. on the ordinates divided by a common power of two (so that no sum, difference or
//!    product of ordinates can over- or underflow), the result being multiplied back in one
//!    correctly rounded step;
//! 3. in the extended-exponent arithmetic of
//!    `numerical_stability_modules::extended_exponent`, where that is not enough (a span
//!    `x_{i+1} - x_i` above the largest number, a fraction or a result that would be rounded
//!    in the subnormal range, far extrapolation).
//!
//! Consequently a value is returned whenever it is representable, an
//! `InterpolateError::Overflow` when it exceeds the range, and multiplying all abscissae and
//! ordinates by powers of two scales the result exactly as long as inputs and result are
//! normal numbers.

use crate::error::InterpolateResult;
use crate::numerical_stability_modules::extended_exponent::{
    difference, exponent_of, floor_value, in_range, ldexp, min_exponent, pow2, Scalar, Xf,
};
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};

/// Perform nearest neighbor interpolation between two data points
///
/// Returns the value of the nearest data point (the left one when `x_new` is exactly
/// halfway). This method provides O(1) evaluation and preserves exact data values, making it
/// ideal for discrete or categorical data.
///
/// # Arguments
///
/// * `x` - Sorted array of x-coordinates (must be monotonically increasing)
/// * `y` - Array of y-coordinates corresponding to x values
/// * `idx` - Index of the left endpoint of the interval containing `x_new` (0 ≤ idx < x.len()-1)
/// * `x_new` - Target x-coordinate for interpolation (should satisfy x[idx] ≤ x_new ≤ x[idx+1])
///
/// # Returns
///
/// The y-value of the nearest data point to `x_new`
///
/// # Example
///
/// ```rust
/// # use scirs2_core::ndarray::array;
/// # use scirs2_interpolate::interp1d::nearest_interpolate;
/// let x = array![1.0, 2.0, 3.0];
/// let y = array![10.0, 20.0, 30.0];
/// let x_new = array![1.3, 1.7];
///
/// let result = nearest_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// // Interpolate at x=1.3 (closer to x[0]=1.0)
/// assert_eq!(result[0], 10.0);
/// // Interpolate at x=1.7 (closer to x[1]=2.0)
/// assert_eq!(result[1], 20.0);
/// ```
pub(crate) fn nearest_interp<F: Float>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    idx: usize,
    x_new: F,
) -> InterpolateResult<F> {
    // Find which of the two points is closer.  (For a point inside the interval at most one
    // of the two distances can exceed the largest number, and then it is the larger one.)
    let dist_left = (x_new - x[idx]).abs();
    let dist_right = (x_new - x[idx + 1]).abs();

    if dist_left <= dist_right {
        Ok(y[idx])
    } else {
        Ok(y[idx + 1])
    }
}

/// Perform linear interpolation between two data points
///
/// Computes `y₀ + t (y₁ - y₀)` with `t = (x - x₀) / (x₁ - x₀)`, see [`lerp_segment`].
///
/// # Arguments
///
/// * `x` - Sorted array of x-coordinates (must be monotonically increasing)
/// * `y` - Array of y-coordinates corresponding to x values
/// * `idx` - Index of the left endpoint of the interval containing `x_new` (0 ≤ idx < x.len()-1)
/// * `x_new` - Target x-coordinate for interpolation (should satisfy x[idx] ≤ x_new ≤ x[idx+1])
/// * `ordinary_ordinates` - `true` if the caller has established that every ordinate is zero
///   or of ordinary size (see `ordinates_are_ordinary`); `false` is always correct
///
/// # Returns
///
/// The linearly interpolated y-value at `x_new`
///
/// # Errors
///
/// Inside the interval the value lies between the two ordinates and no error occurs
/// (`y₀` is returned for a degenerate interval `x₀ = x₁`).
///
/// # Example
///
/// ```rust
/// # use scirs2_core::ndarray::array;
/// # use scirs2_interpolate::interp1d::linear_interpolate;
/// let x = array![1.0, 2.0, 3.0];
/// let y = array![10.0, 20.0, 30.0];
/// let x_new = array![1.5, 1.25];
///
/// let result = linear_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// // Interpolate at x=1.5 (midpoint between x[0] and x[1])
/// assert_eq!(result[0], 15.0); // Exactly halfway between y[0]=10 and y[1]=20
/// // Interpolate at x=1.25 (25% of the way from x[0] to x[1])
/// assert_eq!(result[1], 12.5);
/// ```
pub(crate) fn linear_interp<F: Float>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    idx: usize,
    x_new: F,
    ordinary_ordinates: bool,
) -> InterpolateResult<F> {
    let x0 = x[idx];
    let x1 = x[idx + 1];
    let y0 = y[idx];
    let y1 = y[idx + 1];

    // Avoid division by zero
    if x0 == x1 {
        return Ok(y0); // or y1, they should be the same
    }

    lerp_segment(x0, x1, y0, y1, x_new, ordinary_ordinates)
}

/// `p[0] + t (p[1] - p[0])`.
#[inline]
fn lerp<S: Scalar>(p: [S; 2], t: S) -> S {
    p[0] + t * (p[1] - p[0])
}

/// The largest binary exponent (in the sense of `exponent_of`) of the non-zero numbers in
/// `values`; `None` when all are zero.
#[inline]
fn top_exponent<F: Float>(values: &[F]) -> Option<i32> {
    let mut top: Option<i32> = None;
    for &v in values {
        if v != F::zero() {
            let e = exponent_of(v);
            top = Some(top.map_or(e, |t| t.max(e)));
        }
    }
    top
}

/// `2^w`, `w` a seventh of the exponent range below one (`2^145` for `f64`, `2^17` for
/// `f32`).  With ordinates and fraction that are zero or between `2^-w` and `2^w` in
/// magnitude, the smallest non-zero product of the linear and of the Catmull-Rom formula
/// is `t^3` times a difference of ordinates, at least `2^-(4 w + p)` (`p` the mantissa
/// digits), and the largest number is below `2^(w + 4)`: every operation stays in the normal
/// range, also after the ordinates are divided by their common power of two (`2^-(5 w + p)`).
#[inline]
fn ordinary<F: Float>() -> F {
    match pow2::<F>(-min_exponent::<F>() / 7) {
        Some(p) => p,
        None => F::one(),
    }
}

/// `true` when `v` is zero or between `1 / bound` and `bound` in magnitude (`false` for NaN).
#[inline]
fn zero_or_within<F: Float>(v: F, bound: F) -> bool {
    let size = v.abs();
    size <= bound && (size * bound >= F::one() || v == F::zero())
}

/// `true` when every ordinate is zero or of ordinary size (see [`ordinary`]): the property
/// [`Interp1d`](super::Interp1d) establishes once at construction, so that an evaluation only
/// has to look at its fraction.
pub(crate) fn ordinates_are_ordinary<F: Float>(y: &ArrayView1<F>) -> bool {
    let w = ordinary::<F>();
    y.iter().all(|&v| zero_or_within(v, w))
}

/// First way (see the module documentation): the formula on the numbers as they are, when
/// the ordinates `p` and the fraction `t` of a point at the offset `dx` are all zero or of
/// ordinary size (`known_ordinary`: the caller has established that for the ordinates).  No
/// operation can then over- or underflow, so the result is the one the other two ways give.
#[inline]
fn evaluate_plain<F: Float, const N: usize>(
    p: [F; N],
    t: F,
    dx: F,
    known_ordinary: bool,
    formula: impl Fn([F; N], F) -> F,
) -> Option<F> {
    let w = ordinary::<F>();
    let size = t.abs();
    if size <= w
        && (size * w >= F::one() || dx == F::zero())
        && (known_ordinary || p.iter().all(|&v| zero_or_within(v, w)))
    {
        Some(formula(p, t))
    } else {
        None
    }
}

/// Second way: the formula on the ordinates divided by the power of two that puts the largest
/// one into `[1/2, 1)`, multiplied back with one rounding.  `None` when the fraction is not
/// finite or was rounded in the subnormal range, or the result on the normalised ordinates
/// is too small to be trusted (or zero); `Some(0)` when all ordinates are zero.  An infinite
/// result means that the value exceeds the floating-point range.
#[inline]
fn evaluate_normalised<F: Float, const N: usize>(
    p: [F; N],
    t: F,
    dx: F,
    formula: impl Fn([F; N], F) -> F,
) -> Option<F> {
    let Some(e) = top_exponent(&p) else {
        return Some(F::zero());
    };
    if t.is_finite() && (t.abs() >= F::min_positive_value() || dx == F::zero()) {
        let k = -i64::from(e);
        let v = formula(p.map(|v| ldexp(v, k)), t);
        if v.abs() >= floor_value::<F>() && v.is_finite() {
            return Some(ldexp(v, i64::from(e)));
        }
    }
    None
}

/// Third way: the formula in extended-exponent arithmetic, for the point `x` of the interval
/// `[x_left, x_right]` (or of its continuation).  Infinite when the value exceeds the range.
#[cold]
#[inline(never)]
fn evaluate_extended<F: Float, const N: usize>(
    p: [F; N],
    x_left: F,
    x_right: F,
    x: F,
    formula: impl Fn([Xf<F>; N], Xf<F>) -> Xf<F>,
) -> F {
    let t = if x_right != x_left {
        difference(x_left, x) / difference(x_left, x_right)
    } else {
        Xf::zero()
    };
    formula(p.map(Xf::new), t).to_f()
}

/// The value at `x` of the straight line through `(x0, y0)` and `(x1, y1)`:
/// `y0 + t (y1 - y0)` with `t = (x - x0) / (x1 - x0)`; `x` may lie outside `[x0, x1]`
/// (extrapolation).
///
/// No slope `(y1 - y0) / (x1 - x0)` and no product `(x - x0) (y1 - y0)` is formed, and the
/// ordinates are divided by a common power of two unless everything is of ordinary size, so
/// neither tiny gaps, nor huge or tiny values, nor ordinates of opposite sign next to the
/// largest number disturb the result.  An error ([`crate::InterpolateError::Overflow`]) is
/// returned only if the value itself is not representable (far extrapolation).
///
/// `ordinary_ordinates`: the caller knows that both ordinates are zero or of ordinary size
/// (`false` is always correct).
pub(crate) fn lerp_segment<F: Float>(
    x0: F,
    x1: F,
    y0: F,
    y1: F,
    x: F,
    ordinary_ordinates: bool,
) -> InterpolateResult<F> {
    let dx = x - x0;
    let t = dx / (x1 - x0);
    let p = [y0, y1];
    if let Some(v) = evaluate_plain(p, t, dx, ordinary_ordinates, lerp) {
        return Ok(v);
    }
    if let Some(v) = evaluate_normalised(p, t, dx, lerp) {
        return in_range(v, "interpolated value");
    }
    in_range(evaluate_extended(p, x0, x1, x, lerp), "interpolated value")
}

/// The uniform Catmull-Rom segment through the ordinates `p0, p1, p2, p3` at the parameter
/// `t` (`p1` at `t = 0`, `p2` at `t = 1`):
/// `0.5 (2 p1 + (p2 - p0) t + (2 p0 - 5 p1 + 4 p2 - p3) t^2 + (-p0 + 3 p1 - 3 p2 + p3) t^3)`.
#[inline]
fn catmull_rom<S: Scalar>(p: [S; 4], t: S) -> S {
    let [p0, p1, p2, p3] = p;
    let two = S::int(2);
    let three = S::int(3);
    let four = S::int(4);
    let five = S::int(5);
    let half = S::int(1) / two;

    let t2 = t * t;
    let t3 = t2 * t;

    let c0 = two * p1;
    let c1 = -p0 + p2;
    let c2 = two * p0 - five * p1 + four * p2 - p3;
    let c3 = -p0 + three * p1 - three * p2 + p3;

    half * (c0 + c1 * t + c2 * t2 + c3 * t3)
}

/// Perform cubic interpolation with the uniform Catmull-Rom segment
///
/// On the interval `[x_i, x_{i+1}]` the value is the Catmull-Rom cubic through the four
/// ordinates `y_{i-1}, y_i, y_{i+1}, y_{i+2}` in the parameter
/// `t = (x - x_i) / (x_{i+1} - x_i)`:
///
/// ```text
/// p(t) = 0.5 (2 p1 + (p2 - p0) t + (2 p0 - 5 p1 + 4 p2 - p3) t² + (-p0 + 3 p1 - 3 p2 + p3) t³)
/// ```
///
/// with `(p0, p1, p2, p3) = (y_{i-1}, y_i, y_{i+1}, y_{i+2})`.  It passes through the data
/// (`p(0) = y_i`, `p(1) = y_{i+1}`) with the end tangents `(p2 - p0) / 2` and `(p3 - p1) / 2`
/// *per unit of `t`*: the positions of the outer knots `x_{i-1}`, `x_{i+2}` do not enter, so
/// the first derivative is continuous across the knots only when they are equally spaced.
/// (This is not the four-point Lagrange cubic, and not a C2 spline: see
/// `spline::CubicSpline` for that.)
///
/// # Arguments
///
/// * `x` - Sorted array of x-coordinates (must be monotonically increasing, length ≥ 3)
/// * `y` - Array of y-coordinates corresponding to x values
/// * `idx` - Index of the left endpoint of the interval containing `x_new` (0 ≤ idx < x.len()-1)
/// * `x_new` - Target x-coordinate for interpolation
/// * `ordinary_ordinates` - `true` if the caller has established that every ordinate is zero
///   or of ordinary size (see `ordinates_are_ordinary`); `false` is always correct
///
/// # Returns
///
/// The cubic-interpolated y-value at `x_new`
///
/// # Errors
///
/// [`crate::InterpolateError::Overflow`] if the value exceeds the floating-point range (the
/// cubic can overshoot ordinates that lie next to the largest number).
///
/// # Example
///
/// ```rust
/// # use scirs2_core::ndarray::array;
/// # use scirs2_interpolate::interp1d::cubic_interpolate;
/// let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
/// let y = array![0.0f64, 1.0, 8.0, 27.0, 64.0]; // y = x³
/// let x_new = array![1.5f64];
///
/// let result = cubic_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// // Should be close to 1.5³ = 3.375
/// assert!((result[0] - 3.375_f64).abs() < 0.1);
/// ```
///
/// # Boundary Handling
///
/// The missing outer ordinate is replaced by the end ordinate:
/// - first interval (`idx = 0`): ordinates `[y_0, y_0, y_1, y_2]`
/// - last interval (`idx = n - 2`): ordinates `[y_{n-3}, y_{n-2}, y_{n-1}, y_{n-1}]`
/// - interior: ordinates `[y_{idx-1}, y_idx, y_{idx+1}, y_{idx+2}]`
pub(crate) fn cubic_interp<F: Float + FromPrimitive>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    idx: usize,
    x_new: F,
    ordinary_ordinates: bool,
) -> InterpolateResult<F> {
    // We need 4 points for cubic interpolation
    // If we're near the edges, we need to adjust the indices
    let (i0, i1, i2, i3) = if idx == 0 {
        (0, 0, 1, 2)
    } else if idx == x.len() - 2 {
        (idx - 1, idx, idx + 1, idx + 1)
    } else {
        // Handles both idx == x.len() - 3 and idx > x.len() - 3 cases since they're identical
        (idx - 1, idx, idx + 1, idx + 2)
    };

    let x1 = x[i1];
    let x2 = x[i2];
    let p = [y[i0], y[i1], y[i2], y[i3]];

    // Normalized position within the interval [x1, x2]
    let dx = x_new - x1;
    let t = if x2 != x1 { dx / (x2 - x1) } else { F::zero() };

    if let Some(v) = evaluate_plain(p, t, dx, ordinary_ordinates, catmull_rom) {
        return Ok(v);
    }
    if let Some(v) = evaluate_normalised(p, t, dx, catmull_rom) {
        return in_range(v, "cubic interpolated value");
    }
    in_range(
        evaluate_extended(p, x1, x2, x_new, catmull_rom),
        "cubic interpolated value",
    )
}

/// Nearest neighbor interpolation convenience function
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `x_new` - The points at which to interpolate
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::nearest_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let x_new = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = nearest_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// let diff0 = (y_interp[0] - 0.0).abs();
/// let diff1 = (y_interp[1] - 1.0).abs();
/// let diff2 = (y_interp[2] - 4.0).abs();
///
/// assert!(diff0 < 1e-10);  // Nearest value to x=0.5 is y=0.0
/// assert!(diff1 < 1e-10);  // Nearest value to x=1.5 is y=1.0
/// assert!(diff2 < 1e-10);  // Nearest value to x=2.5 is y=4.0
/// ```
#[allow(dead_code)]
pub fn nearest_interpolate<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    x_new: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>> {
    use super::{ExtrapolateMode, Interp1d, InterpolationMethod};
    let interp = Interp1d::new(x, y, InterpolationMethod::Nearest, ExtrapolateMode::Error)?;
    interp.evaluate_array(x_new)
}

/// Linear interpolation convenience function
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `x_new` - The points at which to interpolate
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::linear_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let x_new = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = linear_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// let diff0 = (y_interp[0] - 0.5).abs();
/// let diff1 = (y_interp[1] - 2.5).abs();
/// let diff2 = (y_interp[2] - 6.5).abs();
///
/// assert!(diff0 < 1e-10);  // Linear interpolation at x=0.5
/// assert!(diff1 < 1e-10);  // Linear interpolation at x=1.5
/// assert!(diff2 < 1e-10);  // Linear interpolation at x=2.5
/// ```
#[allow(dead_code)]
pub fn linear_interpolate<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    x_new: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>> {
    use super::{ExtrapolateMode, Interp1d, InterpolationMethod};
    let interp = Interp1d::new(
        x,
        y,
        InterpolationMethod::Linear,
        ExtrapolateMode::Extrapolate,
    )?;
    interp.evaluate_array(x_new)
}

/// Cubic interpolation convenience function
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order)
/// * `y` - The y coordinates
/// * `x_new` - The points at which to interpolate
///
/// # Returns
///
/// The interpolated values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::cubic_interpolate;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0];
/// let x_new = array![0.5f64, 1.5, 2.5];
///
/// let y_interp = cubic_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
/// // Values will be close to but not exactly the same as linear interpolation
/// let diff0 = (y_interp[0] - 0.5).abs();
/// let diff1 = (y_interp[1] - 2.5).abs();
/// let diff2 = (y_interp[2] - 6.5).abs();
///
/// assert!(diff0 < 0.3);  // Using a wider tolerance for cubic interpolation
/// assert!(diff1 < 0.3);  // as the specific implementation may vary
/// assert!(diff2 < 0.3);
/// ```
#[allow(dead_code)]
pub fn cubic_interpolate<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    x_new: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>> {
    use super::{ExtrapolateMode, Interp1d, InterpolationMethod};
    let interp = Interp1d::new(
        x,
        y,
        InterpolationMethod::Cubic,
        ExtrapolateMode::Extrapolate,
    )?;
    interp.evaluate_array(x_new)
}

#[cfg(test)]
mod tests {
    use super::super::{ExtrapolateMode, Interp1d, InterpolationMethod};
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_nearest_interpolation() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Nearest,
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        // Test points exactly at data points
        assert_relative_eq!(interp.evaluate(0.0).expect("Operation failed"), 0.0);
        assert_relative_eq!(interp.evaluate(1.0).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(2.0).expect("Operation failed"), 4.0);
        assert_relative_eq!(interp.evaluate(3.0).expect("Operation failed"), 9.0);

        // Test points between data points
        assert_relative_eq!(interp.evaluate(0.4).expect("Operation failed"), 0.0);
        assert_relative_eq!(interp.evaluate(0.6).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(1.4).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(1.6).expect("Operation failed"), 4.0);
    }

    #[test]
    fn test_linear_interpolation() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Linear,
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        // Test points exactly at data points
        assert_relative_eq!(interp.evaluate(0.0).expect("Operation failed"), 0.0);
        assert_relative_eq!(interp.evaluate(1.0).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(2.0).expect("Operation failed"), 4.0);
        assert_relative_eq!(interp.evaluate(3.0).expect("Operation failed"), 9.0);

        // Test points between data points
        assert_relative_eq!(interp.evaluate(0.5).expect("Operation failed"), 0.5);
        assert_relative_eq!(interp.evaluate(1.5).expect("Operation failed"), 2.5);
        assert_relative_eq!(interp.evaluate(2.5).expect("Operation failed"), 6.5);
    }

    #[test]
    fn test_cubic_interpolation() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];

        let interp = Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Cubic,
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        // Test points exactly at data points
        assert_relative_eq!(interp.evaluate(0.0).expect("Operation failed"), 0.0);
        assert_relative_eq!(interp.evaluate(1.0).expect("Operation failed"), 1.0);
        assert_relative_eq!(interp.evaluate(2.0).expect("Operation failed"), 4.0);
        assert_relative_eq!(interp.evaluate(3.0).expect("Operation failed"), 9.0);

        // For this particular dataset (a quadratic y = x²),
        // cubic interpolation might not reproduce it exactly due to the specific spline algorithm
        // so we use wider tolerances
        assert_relative_eq!(
            interp.evaluate(0.5).expect("Operation failed"),
            0.25,
            epsilon = 0.1
        );
        assert_relative_eq!(
            interp.evaluate(1.5).expect("Operation failed"),
            2.25,
            epsilon = 0.1
        );
        assert_relative_eq!(
            interp.evaluate(2.5).expect("Operation failed"),
            6.25,
            epsilon = 1.0
        );
    }

    #[test]
    fn test_convenience_functions() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let x_new = array![0.5, 1.5, 2.5];

        // Test nearest interpolation
        let y_nearest =
            nearest_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
        // Point 0.5 is exactly halfway between x[0]=0.0 and x[1]=1.0, so we default to the left point's value
        assert_relative_eq!(y_nearest[0], 0.0);
        // Point 1.5 is exactly halfway between x[1]=1.0 and x[2]=2.0, so we default to the left point's value
        assert_relative_eq!(y_nearest[1], 1.0);
        // Point 2.5 is exactly halfway between x[2]=2.0 and x[3]=3.0, so we default to the left point's value
        assert_relative_eq!(y_nearest[2], 4.0);

        // Test linear interpolation
        let y_linear =
            linear_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
        assert_relative_eq!(y_linear[0], 0.5);
        assert_relative_eq!(y_linear[1], 2.5);
        assert_relative_eq!(y_linear[2], 6.5);

        // Test cubic interpolation
        let y_cubic =
            cubic_interpolate(&x.view(), &y.view(), &x_new.view()).expect("Operation failed");
        // Allow a wider tolerance for cubic interpolation since it depends on the specific spline implementation
        assert!((y_cubic[0] - 0.25).abs() < 0.15);
        assert!((y_cubic[1] - 2.25).abs() < 0.15);
        // For point 2.5, allow an even wider tolerance
        assert!((y_cubic[2] - 6.25).abs() < 1.0);
    }

    /// The three ways to evaluate the linear and the Catmull-Rom formula give the same result,
    /// bit for bit, wherever more than one applies: on ordinary data all three, on the same
    /// data scaled out of the ordinary range the second and the third (and those are the
    /// scaled results of the first).
    #[test]
    fn the_three_evaluation_paths_agree_bit_for_bit() {
        let ordinates = [
            [0.0, 1.0, 4.0, 9.0],
            [1.5, -2.25, 3.0, -0.5],
            [0.0, 0.0, 1.0, 1.0],
            [1e-3, 1e3, -1e3, 1e-3],
            [7.0, 7.0, 7.0, 7.0],
            [-1e40, 2e-40, 3.0, 1e40],
        ];
        let fractions = [
            0.0,
            1e-30,
            0.1,
            0.25,
            1.0 / 3.0,
            0.5,
            0.999_999_9,
            1.0,
            -0.75,
            3.5,
        ];
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0);
        let mut compared = 0;
        for p in ordinates {
            for t in fractions {
                // a segment [x0, x1] and the point with the fraction t (dyadic, so that the
                // fraction is the same on the scaled segment)
                let (x0, x1) = (0.0_f64, 2.0);
                let x = x0 + t * (x1 - x0);
                let dx = x - x0;
                let frac = dx / (x1 - x0);
                for (scale_x, scale_y) in [(1.0, 1.0), (2f64.powi(-900), 2f64.powi(700))] {
                    let (a, b, q) = (x0 * scale_x, x1 * scale_x, x * scale_x);
                    let (dq, tq) = (q - a, (q - a) / (b - a));
                    assert_eq!(tq, frac);
                    // linear
                    let line = [p[1] * scale_y, p[2] * scale_y];
                    let base =
                        evaluate_plain([p[1], p[2]], frac, dx, false, lerp).expect("ordinary");
                    let plain = evaluate_plain(line, tq, dq, false, lerp);
                    let normalised = evaluate_normalised(line, tq, dq, lerp);
                    let extended = evaluate_extended(line, a, b, q, lerp);
                    assert_eq!(plain.is_some(), scale_y == 1.0);
                    for got in [plain, normalised].into_iter().flatten() {
                        assert!(
                            same(got, extended),
                            "lerp {p:?} t={t}: {got:e} vs {extended:e}"
                        );
                    }
                    assert!(same(extended, base * scale_y), "lerp {p:?} t={t} scaled");
                    assert!(same(
                        lerp_segment(a, b, line[0], line[1], q, false).expect("value"),
                        extended
                    ));
                    // Catmull-Rom
                    let cubic = p.map(|v| v * scale_y);
                    let base = evaluate_plain(p, frac, dx, false, catmull_rom).expect("ordinary");
                    let plain = evaluate_plain(cubic, tq, dq, false, catmull_rom);
                    let normalised = evaluate_normalised(cubic, tq, dq, catmull_rom);
                    let extended = evaluate_extended(cubic, a, b, q, catmull_rom);
                    assert_eq!(plain.is_some(), scale_y == 1.0);
                    for got in [plain, normalised].into_iter().flatten() {
                        assert!(
                            same(got, extended),
                            "cubic {p:?} t={t}: {got:e} vs {extended:e}"
                        );
                    }
                    assert!(same(extended, base * scale_y), "cubic {p:?} t={t} scaled");
                    compared += 2;
                }
            }
        }
        assert_eq!(compared, 6 * 10 * 2 * 2);
    }

    /// Ordinates outside the ordinary window, a fraction below it and a span above the largest
    /// number leave the first way; the value is still right.
    #[test]
    fn data_outside_the_ordinary_window_take_the_other_paths() {
        // |y| = 1e300: second way
        assert!(evaluate_plain([1e300, 3e300], 0.5, 0.5, false, lerp).is_none());
        assert_eq!(
            lerp_segment(0.0, 1e10, 1e300, 3e300, 5e9, false).expect("value"),
            2e300
        );
        // a fraction of 1e-320 (rounded in the subnormal range): third way
        assert!(evaluate_normalised([0.0, 1.0], 1e-320, 1e-320, lerp).is_none());
        let v = lerp_segment(0.0, 1e300, 0.0, 1e300, 1e-20, false).expect("value");
        assert!((v - 1e-20).abs() <= 4.0 * f64::EPSILON * 1e-20, "{v:e}");
        // a span above the largest number: third way
        assert_eq!(
            lerp_segment(-1.7e308, 1.7e308, 0.0, 1.0, 0.0, false).expect("value"),
            0.5
        );
        // ordinates of opposite sign next to the largest number
        let v = lerp_segment(0.0, 1.0, -1.7e308, 1.7e308, 0.75, false).expect("value");
        assert!((v - 8.5e307).abs() <= 4.0 * f64::EPSILON * 8.5e307, "{v:e}");
        // extrapolation beyond the range is an overflow, not a number
        assert!(matches!(
            lerp_segment(0.0, 1.0, 1e300, 3e300, 1e9, false),
            Err(crate::InterpolateError::Overflow { .. })
        ));
    }
}
