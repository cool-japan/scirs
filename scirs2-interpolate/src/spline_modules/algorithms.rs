//! Core cubic spline interpolation algorithms
//!
//! This module contains the computational functions for cubic spline interpolation
//! with the different boundary conditions.  The formulation follows SciPy's
//! `scipy.interpolate.CubicSpline` exactly: the unknowns are the first derivatives
//! (slopes) `s_i = S'(x_i)` at the knots, which satisfy, for every interior knot,
//!
//! ```text
//! h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1}
//!     = 3 (h_i m_{i-1} + h_{i-1} m_i),      h_i = x_{i+1} - x_i,  m_i = (y_{i+1} - y_i) / h_i
//! ```
//!
//! plus one equation per end that encodes the boundary condition:
//!
//! - **Natural**: `S''(x_0) = S''(x_n) = 0`
//! - **Not-a-knot**: `S'''` continuous at `x_1` and `x_{n-1}`
//! - **Clamped**: `S'(x_0)`, `S'(x_n)` given
//! - **Second derivative**: `S''(x_0)`, `S''(x_n)` given
//! - **Parabolic runout**: the first and last pieces are quadratics (`S''' = 0` there,
//!   equivalently `S''(x_0) = S''(x_1)` and `S''(x_{n-1}) = S''(x_n)`)
//! - **Periodic**: `S`, `S'`, `S''` agree at `x_0` and `x_n` (requires `y_0 = y_n`);
//!   the system is cyclic tridiagonal.
//!
//! Small sizes follow SciPy as well: with two points, not-a-knot and periodic use the
//! chord slope at both ends (a straight line, or a constant for periodic data); with
//! three points, not-a-knot yields the parabola through the three points and periodic
//! uses SciPy's closed-form slope.
//!
//! The systems are set up and solved in `spline_modules::systems`: every row is diagonally
//! dominant (the not-a-knot end unknown is eliminated by hand; four points with not-a-knot
//! ends are the cubic through the points, in closed form), and the elimination runs without
//! row interchanges.  The second derivatives at the knots, from which the second and the
//! third derivative of the spline are evaluated, are the solution of a second system of the
//! same kind (`spline_knot_moments`).
//!
//! # Accuracy
//!
//! A knot slope (a knot second derivative) `v_i` is accurate to a few `eps kappa_i` with
//! `kappa = |A^-1| (|A| |v| + |b|)`: `eps` times the sum of the absolute values of what
//! contributes to it, its own right-hand side and, through couplings that decay from knot
//! to knot, those of its neighbours.  This holds for every grading of the knots (gaps that
//! differ by any number of orders of magnitude) and every scale of the data, and no pivot
//! can vanish, so construction cannot fail for finite data with strictly increasing
//! abscissae.  What it does not give is relative accuracy of a knot value that is far
//! smaller than its `kappa` because the contributions cancel: such a value is returned with
//! an absolute error of a few `eps kappa_i`.
//!
//! # Range
//!
//! The slopes have the units `y / x` and can lie outside the floating-point range although the
//! spline does not (`x = [0, 1e200]`, `y = [0, 1e-200]`).  The systems are therefore solved in
//! arithmetic that cannot over- or underflow, see
//! `numerical_stability_modules::extended_exponent::knot_slopes`: on plain numbers in units in
//! which the largest gap and the largest ordinate difference lie in `[1, 2)` when all gaps and
//! all non-zero differences are within `2^-169` of the largest (`f64`) and no slope comes out
//! more than `2^-791` below these units (a component of the spline decays geometrically away
//! from the data that excite it, by `2 - sqrt(3)` per knot on a uniform grid, and would leave
//! the range of plain numbers after some hundred knots of constant data), and in
//! extended-exponent arithmetic, in the same units, otherwise (both paths execute the same
//! operations on the same mantissas and agree bit for bit).  One global scaling of plain
//! numbers would not do in the second case: a gap or a difference more than the
//! floating-point range below the largest one would vanish, and with it the shape of the
//! spline next to it.  The slopes are returned in a form that holds them whatever their
//! size.
//!
//! The resulting coefficients define cubic polynomials of the form:
//! ```text
//! y(x) = a + b(x-xᵢ) + c(x-xᵢ)² + d(x-xᵢ)³
//! ```

use super::moments;
use super::systems::{EndCondition, PeriodicSystem, SplineSystem, Unknown};
use super::types::SplineBoundaryCondition;
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{
    difference, knot_values, with_slices, HermitePieces, KnotSlopes, Point, Scalar, Segment, Xf,
};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array2, ArrayView1};

/// Validate the data of a spline: equal lengths, enough points, distinct abscissae.
fn validate<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    min_points: usize,
    what: &str,
) -> InterpolateResult<()> {
    let n = x.len();
    if y.len() != n {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }
    if n < min_points {
        return Err(InterpolateError::insufficient_points(min_points, n, what));
    }
    for i in 0..n.saturating_sub(1) {
        if x[i + 1] == x[i] {
            return Err(InterpolateError::ComputationError(format!(
                "Zero interval length in {what} computation"
            )));
        }
    }
    Ok(())
}

/// Knot slopes `S'(x_i)` of the spline with boundary condition `bc`, in a form that holds
/// them whatever their size.  Errors for invalid data (lengths, too few points, repeated or
/// non-finite abscissae, non-finite ordinates or end-condition values).
pub(crate) fn spline_knot_slopes<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc: SplineBoundaryCondition<F>,
) -> InterpolateResult<KnotSlopes<F>> {
    spline_knot_values(x, y, bc, Unknown::Slopes)
}

/// Knot second derivatives `S''(x_i)` of the spline with boundary condition `bc`, from their
/// own system (see `spline_modules::systems`), in a form that holds them whatever their
/// size.
pub(crate) fn spline_knot_moments<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc: SplineBoundaryCondition<F>,
) -> InterpolateResult<KnotSlopes<F>> {
    spline_knot_values(x, y, bc, Unknown::Moments)
}

fn spline_knot_values<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc: SplineBoundaryCondition<F>,
    unknown: Unknown,
) -> InterpolateResult<KnotSlopes<F>> {
    let x_power = match unknown {
        Unknown::Slopes => 1,
        Unknown::Moments => 2,
    };
    let (min_points, what, start, end) = match bc {
        SplineBoundaryCondition::Natural => (
            2,
            "natural cubic spline",
            EndCondition::SecondDerivative(F::zero()),
            EndCondition::SecondDerivative(F::zero()),
        ),
        SplineBoundaryCondition::NotAKnot => (
            2,
            "not-a-knot cubic spline",
            EndCondition::NotAKnot,
            EndCondition::NotAKnot,
        ),
        SplineBoundaryCondition::Clamped(left, right) => (
            2,
            "clamped cubic spline",
            EndCondition::FirstDerivative(left),
            EndCondition::FirstDerivative(right),
        ),
        SplineBoundaryCondition::SecondDerivative(left, right) => (
            2,
            "second derivative cubic spline",
            EndCondition::SecondDerivative(left),
            EndCondition::SecondDerivative(right),
        ),
        SplineBoundaryCondition::ParabolicRunout => (
            3,
            "parabolic runout cubic spline",
            EndCondition::ParabolicRunout,
            EndCondition::ParabolicRunout,
        ),
        SplineBoundaryCondition::Periodic => {
            validate(x, y, 2, "periodic cubic spline")?;
            return with_slices(x, y, |xs, ys| {
                knot_values(xs, ys, &PeriodicSystem { unknown }, x_power)
                    .map_err(|e| name_the_spacing(e, xs))
            });
        }
    };
    validate(x, y, min_points, what)?;
    with_slices(x, y, |xs, ys| {
        knot_values(
            xs,
            ys,
            &SplineSystem {
                start,
                end,
                unknown,
            },
            x_power,
        )
        .map_err(|e| name_the_spacing(e, xs))
    })
}

/// A vanished pivot of a spline system as an error that says what the knots look like.  The
/// elimination cannot produce one for strictly increasing knots (every pivot is at least as
/// large as an off-diagonal entry of its row, see `spline_modules::systems`); this is the
/// truthful report should it happen all the same.
fn name_the_spacing<F: InterpolationFloat>(error: InterpolateError, x: &[F]) -> InterpolateError {
    match error {
        InterpolateError::NumericalInstability { .. } => {
            let mut smallest = F::infinity();
            let mut largest = F::zero();
            for w in x.windows(2) {
                let gap = w[1] - w[0];
                if gap < smallest {
                    smallest = gap;
                }
                if gap > largest {
                    largest = gap;
                }
            }
            InterpolateError::NumericalInstability {
                message: format!(
                    "cubic spline: a pivot of the knot system vanished in the working \
                     precision; the knot spacing ranges from {smallest:?} to {largest:?} over \
                     {} knots",
                    x.len()
                ),
            }
        }
        other => other,
    }
}

/// Knot slopes of the natural cubic spline through `(x, y)` (the starting point of the Hyman
/// filter).
pub(crate) fn natural_spline_slopes<F: InterpolationFloat>(
    x: &[F],
    y: &[F],
) -> InterpolateResult<KnotSlopes<F>> {
    spline_knot_slopes(
        &ArrayView1::from(x),
        &ArrayView1::from(y),
        SplineBoundaryCondition::Natural,
    )
}

/// Power-basis coefficients `[a, b, c, d]` of each piece from the knot slopes
/// (cubic Hermite form, the arrangement of SciPy's `CubicHermiteSpline`: exact for
/// straight-line data), computed in extended-exponent arithmetic and converted at the end.
///
/// An entry outside the floating-point range comes out as `±inf` (or `0` / a subnormal
/// number below it); see [`coefficients_from_slopes`] for the strict variant.  Nothing in the
/// crate computes from these coefficients: every evaluation uses the scaled Hermite form of
/// [`HermitePieces`].
pub(crate) fn power_basis_coefficients<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    s: &[Xf<F>],
) -> Array2<F> {
    let two = Xf::<F>::int(2);
    let n_segments = x.len().saturating_sub(1);
    let mut coeffs = Array2::<F>::zeros((n_segments, 4));
    for i in 0..n_segments {
        let h = difference(x[i], x[i + 1]);
        let m = difference(y[i], y[i + 1]) / h;
        let t = (s[i] + s[i + 1] - two * m) / h;
        coeffs[[i, 0]] = y[i];
        coeffs[[i, 1]] = s[i].to_f();
        coeffs[[i, 2]] = ((m - s[i]) / h - t).to_f();
        coeffs[[i, 3]] = (t / h).to_f();
    }
    coeffs
}

/// Strict variant of [`power_basis_coefficients`]: `Overflow` if a coefficient is not a
/// finite number (it exceeds the floating-point range).
fn coefficients_from_slopes<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    s: &[Xf<F>],
) -> InterpolateResult<Array2<F>> {
    let coeffs = power_basis_coefficients(x, y, s);
    if coeffs.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::overflow(
            "cubic spline power-basis coefficients are not representable in the floating-point type",
        ));
    }
    Ok(coeffs)
}

/// One piece of a cubic spline in scaled cubic Hermite form.
///
/// With `u = (x - x_i) / h` in `[0, 1]`, `D = y_{i+1} - y_i` and the scaled end slopes
/// `h s_i`, `h s_{i+1}`,
///
/// ```text
/// S(x) = y_i + u (h s_i + u (q2 + u q3)),   q3 = h s_i + h s_{i+1} - 2 D,
///                                            q2 = 3 D - 2 h s_i - h s_{i+1}
/// ```
///
/// Every quantity has the units of `y` and no power of `h` is formed, so the piece is
/// evaluated correctly for knot spacings anywhere in the floating-point range (the
/// power basis needs `h^-3`, which under- or overflows for `h ~ 1e±100`).  The numbers
/// themselves are held divided by a power of two (see [`HermitePieces`]), so neither a
/// slope outside the floating-point range nor ordinates next to its end disturb the
/// evaluation.  The methods return an infinite number when the result is out of range.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HermitePiece<'a, F> {
    pieces: &'a HermitePieces<F>,
    /// The knot second derivatives of the spline (the second and the third derivative are
    /// taken from them, see `spline_modules::moments`); `None`: from the Hermite form.
    moments: Option<&'a KnotSlopes<F>>,
    segment: Segment<F>,
    /// The piece whose knot second derivatives give the third derivative (see
    /// `CubicSpline::third_derivative_piece`).
    third: Segment<F>,
}

impl<'a, F: InterpolationFloat> HermitePiece<'a, F> {
    pub(crate) fn new(
        pieces: &'a HermitePieces<F>,
        moments: Option<&'a KnotSlopes<F>>,
        segment: Segment<F>,
        third: Segment<F>,
    ) -> Self {
        Self {
            pieces,
            moments,
            segment,
            third,
        }
    }

    /// Value at the offset `dx = x - x_i` from the left knot.
    pub(crate) fn value(&self, dx: F) -> F {
        self.pieces.value(
            crate::numerical_stability_modules::extended_exponent::Form::Power,
            &self.segment,
            Point::Offset(dx),
        )
    }

    /// `order`-th derivative (`order` in 1..=3) at the offset `dx` from the left knot.
    pub(crate) fn derivative(&self, dx: F, order: usize) -> F {
        match (self.moments, order) {
            (Some(m), 2) => moments::second_derivative(m, &self.segment, Point::Offset(dx)),
            (Some(m), 3) => moments::third_derivative(m, &self.third),
            _ => self
                .pieces
                .derivative(&self.segment, Point::Offset(dx), order),
        }
    }

    /// `int_0^dx S` for the offset `dx` from the left knot.
    pub(crate) fn primitive(&self, dx: F) -> F {
        self.pieces
            .primitive(&self.segment, Point::Offset(dx))
            .to_f()
    }

    /// The coefficients `[y_i, h s_i, q2, q3]` of the power form in `u` as plain numbers
    /// (infinite / zero where one is out of range).
    pub(crate) fn scaled_coefficients(&self) -> [F; 4] {
        let c = self.pieces.power_coefficients(&self.segment);
        [c[0].to_f(), c[1].to_f(), c[2].to_f(), c[3].to_f()]
    }
}

fn compute_with_ends<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc: SplineBoundaryCondition<F>,
) -> InterpolateResult<Array2<F>> {
    let s = spline_knot_slopes(x, y, bc)?.to_vec();
    coefficients_from_slopes(x, y, &s)
}

/// Compute the coefficients for a natural cubic spline
///
/// Natural boundary conditions: second derivative is zero at the endpoints.
/// This minimizes the total curvature of the spline and is often the default choice
/// when no specific endpoint behavior is required.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
/// Each row contains [a, b, c, d] for the polynomial: a + b(x-xᵢ) + c(x-xᵢ)² + d(x-xᵢ)³
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length (duplicate x values)
/// - The data are not finite
/// - A coefficient exceeds the floating-point range ([`InterpolateError::Overflow`]; the
///   same holds for the other `compute_*` functions of this module.  The spline itself may
///   still be representable: [`CubicSpline`](super::core::CubicSpline) evaluates it in a
///   scaled form)
pub fn compute_natural_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(x, y, SplineBoundaryCondition::Natural)
}

/// Compute the coefficients for a not-a-knot cubic spline
///
/// Not-a-knot boundary conditions: third derivative is continuous across the
/// first and last interior knots, i.e. the first two and the last two pieces are
/// the same cubic.  With three points the result is the interpolating parabola and
/// with two points the straight line, matching SciPy.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_not_a_knot_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(x, y, SplineBoundaryCondition::NotAKnot)
}

/// Compute the coefficients for a clamped cubic spline
///
/// Clamped boundary conditions: first derivative specified at endpoints.
/// This provides exact control over endpoint slopes and is most accurate
/// when derivative information is known.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
/// * `left_deriv` - First derivative at the left endpoint
/// * `right_deriv` - First derivative at the right endpoint
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_clamped_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    left_deriv: F,
    right_deriv: F,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        SplineBoundaryCondition::Clamped(left_deriv, right_deriv),
    )
}

/// Compute the coefficients for a periodic cubic spline
///
/// Periodic boundary conditions: the value, first and second derivative agree at
/// both ends, `S(x₀) = S(xₙ)`, `S'(x₀) = S'(xₙ)`, `S''(x₀) = S''(xₙ)`.  The cyclic
/// tridiagonal system is solved by elimination without row interchanges, the last
/// unknown being a border.  The caller is responsible for checking `y[0] == y[n-1]`;
/// this function uses `y[n-1]` as given for the last piece.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_periodic_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(x, y, SplineBoundaryCondition::Periodic)
}

/// Compute the coefficients for a cubic spline with specified second derivatives
///
/// Second derivative boundary conditions: second derivative is specified at endpoints.
/// This provides direct control over the curvature at the boundaries.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
/// * `left_d2` - Second derivative at the left endpoint
/// * `right_d2` - Second derivative at the right endpoint
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_second_derivative_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    left_d2: F,
    right_d2: F,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        SplineBoundaryCondition::SecondDerivative(left_d2, right_d2),
    )
}

/// Compute the coefficients for a parabolic runout cubic spline
///
/// Parabolic runout boundary conditions: the first and the last piece are
/// quadratics, i.e. the third derivative vanishes on the end intervals
/// (`S''(x₀) = S''(x₁)` and `S''(xₙ₋₁) = S''(xₙ)`).
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 3 points;
///   with two points both end conditions are the same equation)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 3 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_parabolic_runout_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(x, y, SplineBoundaryCondition::ParabolicRunout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// A slope far above the range (gaps of 1e-303, data of 1e60) is not a singular system:
    /// the slopes come out in extended-exponent form.
    #[test]
    fn slopes_beyond_the_range_are_not_reported_as_singular() {
        let x = array![3.5e-303_f64, 3.6e-303, 5.8e-302, 5.84e-302];
        let y = array![2.6e60_f64, -1.7e59, -3.7e60, 2.6e60];
        for bc in [
            SplineBoundaryCondition::Natural,
            SplineBoundaryCondition::NotAKnot,
            SplineBoundaryCondition::Periodic,
            SplineBoundaryCondition::ParabolicRunout,
            SplineBoundaryCondition::Clamped(0.0, 0.0),
        ] {
            let s = spline_knot_slopes(&x.view(), &y.view(), bc)
                .expect("slopes")
                .to_vec();
            assert_eq!(s.len(), 4);
            // about 1e362: not a double
            assert!(
                s.iter().any(|v| v.to_f().is_infinite()),
                "{bc:?}: {:?}",
                s.iter().map(|v| v.to_f()).collect::<Vec<_>>()
            );
            // the power-basis coefficients are then not representable, and say so
            assert!(matches!(
                compute_with_ends(&x.view(), &y.view(), bc),
                Err(InterpolateError::Overflow { .. })
            ));
        }
    }

    #[test]
    fn periodic_slopes_match_at_both_ends() {
        let x = array![0.0_f64, 0.4, 1.1, 1.5, 2.3, 3.0];
        let y = array![0.5_f64, -0.2, 0.9, 1.4, -0.7, 0.5];
        let c: Array2<f64> = compute_periodic_cubic_spline(&x.view(), &y.view()).expect("periodic");
        let last = c.nrows() - 1;
        let h: f64 = x[5] - x[4];
        let d1_end: f64 = c[[last, 1]] + 2.0 * c[[last, 2]] * h + 3.0 * c[[last, 3]] * h * h;
        let d2_end: f64 = 2.0 * c[[last, 2]] + 6.0 * c[[last, 3]] * h;
        assert!(
            (d1_end - c[[0, 1]]).abs() < 1e-13,
            "{d1_end} vs {}",
            c[[0, 1]]
        );
        assert!(
            (d2_end - 2.0 * c[[0, 2]]).abs() < 1e-12,
            "{d2_end} vs {}",
            2.0 * c[[0, 2]]
        );
    }

    /// A component of a spline decays geometrically away from the data that excite it.  On a
    /// uniform grid the knot slopes of the natural spline through `y = [c, 0, 0, ...]`
    /// satisfy `s_{i-1} + 4 s_i + s_{i+1} = 0` for `i >= 2`; the decaying solution of this
    /// recurrence has the ratio `s_{i+1} / s_i = sqrt(3) - 2` (the growing one, excited at
    /// the far end, is below `(2 - sqrt(3))^60` of it 30 knots before that end).  After some
    /// hundred knots the slopes are smaller than the smallest number relative to the largest
    /// secant.  They must keep their ratio, hence their digits, there, and so must the values
    /// of the spline, which are normal numbers when `c` is large:
    /// `S(x_i + 1/2) = (s_i - s_{i+1}) / 8` between two zero ordinates.
    #[test]
    fn decaying_slopes_keep_their_digits_below_the_range_of_the_frame() {
        use super::super::core::CubicSpline;

        // f64: (2 - sqrt(3))^i passes 2^-1074 at knot 566
        let ratio = 3.0_f64.sqrt() - 2.0;
        let n = 900;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mut y = vec![0.0_f64; n];
        y[0] = 2.0_f64.powi(1000);
        let tol = 64.0 * n as f64 * f64::EPSILON;
        let s = natural_spline_slopes(&x, &y).expect("slopes");
        for i in (20..n - 40).step_by(7) {
            let q = (s.get(i + 1) / s.get(i)).to_f();
            assert!(
                (q - ratio).abs() <= tol,
                "f64 slopes at knot {i}: ratio {q}"
            );
        }
        let spline =
            CubicSpline::new(&ArrayView1::from(&x[..]), &ArrayView1::from(&y[..])).expect("spline");
        for i in [100_usize, 560, 600, 800] {
            let a = spline.evaluate(i as f64 + 0.5).expect("value");
            let b = spline.evaluate(i as f64 + 1.5).expect("value");
            assert!(
                a.is_normal() && b.is_normal(),
                "f64 values at knot {i}: {a}, {b}"
            );
            assert!(
                (b / a - ratio).abs() <= tol,
                "f64 values at knot {i}: {}",
                b / a
            );
        }

        // f32: the ratio passes 2^-149 at knot 79
        let ratio = 3.0_f32.sqrt() - 2.0;
        let n = 200;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let mut y = vec![0.0_f32; n];
        y[0] = 2.0_f32.powi(100);
        let tol = 64.0 * n as f32 * f32::EPSILON;
        let s = natural_spline_slopes(&x, &y).expect("slopes");
        for i in (20..n - 40).step_by(7) {
            let q = (s.get(i + 1) / s.get(i)).to_f();
            assert!(
                (q - ratio).abs() <= tol,
                "f32 slopes at knot {i}: ratio {q}"
            );
        }
        let spline =
            CubicSpline::new(&ArrayView1::from(&x[..]), &ArrayView1::from(&y[..])).expect("spline");
        for i in [30_usize, 70, 80, 100] {
            let a = spline.evaluate(i as f32 + 0.5).expect("value");
            let b = spline.evaluate(i as f32 + 1.5).expect("value");
            assert!(
                a.is_normal() && b.is_normal(),
                "f32 values at knot {i}: {a}, {b}"
            );
            assert!(
                (b / a - ratio).abs() <= tol,
                "f32 values at knot {i}: {}",
                b / a
            );
        }
    }
}
