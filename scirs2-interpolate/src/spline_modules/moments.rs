//! Second and third derivative of a C2 cubic spline from its knot second derivatives.
//!
//! `S''` is piecewise linear, `S''(x) = M_i + u (M_{i+1} - M_i)` with `u = (x - x_i) / h_i`,
//! and `S''' = (M_{i+1} - M_i) / h_i` on the interval.  The knot values `M_i` come from
//! their own linear system (`spline_modules::systems`), in the frame or in the
//! extended-exponent form of `numerical_stability_modules::extended_exponent`, so:
//!
//! * the result is accurate to a few `eps (|M_i| + |M_{i+1}|)` plus the sensitivity of the
//!   knot values to the data, also on an interval that is short compared with its
//!   neighbours (where the second derivative of the Hermite form of the piece,
//!   `(6 - 12 u) (y_{i+1} - y_i) / h^2 + ...`, has lost its digits);
//! * it is returned whenever it is representable (the knot values themselves may lie
//!   outside the floating-point range), and an infinite number means that it is not;
//! * scaling the abscissae and the ordinates by powers of two scales it exactly.

use crate::numerical_stability_modules::extended_exponent::{
    difference, floor_value, ldexp, KnotSlopes, Point, Scalar, Segment,
};
use scirs2_core::numeric::Float;

/// `M_0 + u (M_1 - M_0)` at the point `ahead` past the left knot and `back` before the right
/// one (`ahead + back = h`), formed from the nearer knot with the distance to *that* knot:
/// `M_0` at the left knot and `M_1` at the right one exactly, and next to a knot accurate
/// relative to that knot's value.  A second derivative prescribed at the right end is
/// returned as it was given, however small it is next to its neighbour
/// (`M_0 + 1 (M_1 - M_0)` rounds it away, and `1 - u` formed from the rounded `u` is wrong by
/// a rounding error of the larger value just before the knot).
#[inline]
fn between<S: Scalar>(m0: S, m1: S, ahead: S, back: S, h: S) -> S {
    if ahead <= back {
        m0 + ahead / h * (m1 - m0)
    } else {
        m1 - back / h * (m1 - m0)
    }
}

/// `S''` at `at` on (or on the continuation of) the piece `seg`, from the knot second
/// derivatives `moments`.
#[inline]
pub(crate) fn second_derivative<F: Float>(
    moments: &KnotSlopes<F>,
    seg: &Segment<F>,
    at: Point<F>,
) -> F {
    let i = seg.index;
    if let Some((values, _, unit, _)) = moments.frame() {
        let (m0, m1) = (values[i], values[i + 1]);
        let dx = at.offset(seg.xl);
        if dx == F::zero() {
            return ldexp(m0, unit);
        }
        let h = seg.xr - seg.xl;
        let u = dx / h;
        let back = match at {
            Point::At(x) => seg.xr - x,
            Point::Offset(d) => h - d,
        };
        let v = between(m0, m1, dx, back, h);
        // (a NaN, from a coordinate that overflowed, fails the comparisons)
        let size = v.abs();
        if size >= floor_value::<F>()
            && size <= F::max_value()
            && u.abs() >= F::min_positive_value()
        {
            return ldexp(v, unit);
        }
        if m0 == F::zero() && m1 == F::zero() {
            return F::zero();
        }
    }
    second_derivative_extended(moments, seg, at)
}

#[cold]
#[inline(never)]
fn second_derivative_extended<F: Float>(
    moments: &KnotSlopes<F>,
    seg: &Segment<F>,
    at: Point<F>,
) -> F {
    let i = seg.index;
    let (m0, m1) = (moments.get(i), moments.get(i + 1));
    let h = difference(seg.xl, seg.xr);
    let ahead = at.exact_offset(seg.xl);
    let back = match at {
        Point::At(x) => difference(x, seg.xr),
        Point::Offset(_) => h - ahead,
    };
    between(m0, m1, ahead, back, h).to_f()
}

/// `S'''` on the piece `seg`.
#[inline]
pub(crate) fn third_derivative<F: Float>(moments: &KnotSlopes<F>, seg: &Segment<F>) -> F {
    let i = seg.index;
    if let Some((values, gaps, unit, ex)) = moments.frame() {
        // the frame holds the gaps divided by 2^ex: no operation leaves the normal range
        let jump = values[i + 1] - values[i];
        if jump == F::zero() {
            return F::zero();
        }
        return ldexp(jump / gaps[i], unit - ex);
    }
    let jump = moments.get(i + 1) - moments.get(i);
    if jump.vanishes() {
        return F::zero();
    }
    (jump / difference(seg.xl, seg.xr)).to_f()
}

#[cfg(test)]
mod tests {
    use super::super::algorithms::spline_knot_moments;
    use super::super::types::SplineBoundaryCondition;
    use super::*;
    use scirs2_core::ndarray::{array, Array1};

    /// The second derivative is the knot value at a knot, the linear interpolant of the knot
    /// values in between and its continuation outside the interval; the third derivative is
    /// their difference quotient; and the frame form and the extended form of the same knot
    /// values give the same bits.
    #[test]
    fn derivatives_from_the_knot_second_derivatives() {
        let x = array![0.0_f64, 1.0, 3.0, 3.5, 6.0];
        let y = array![1.0_f64, -0.5, 2.0, 0.25, 1.5];
        for bc in [
            SplineBoundaryCondition::Natural,
            SplineBoundaryCondition::NotAKnot,
            SplineBoundaryCondition::Clamped(0.5, -1.0),
            SplineBoundaryCondition::SecondDerivative(2.0, -3.0),
            SplineBoundaryCondition::ParabolicRunout,
        ] {
            let frame = spline_knot_moments(&x.view(), &y.view(), bc).expect("moments");
            assert!(
                frame.frame().is_some(),
                "{bc:?}: ordinary data use the frame"
            );
            let extended = KnotSlopes::from_vec(frame.to_vec());
            for i in 0..x.len() - 1 {
                let seg = Segment {
                    index: i,
                    xl: x[i],
                    xr: x[i + 1],
                    yl: y[i],
                    yr: y[i + 1],
                };
                let (m0, m1) = (frame.get(i).to_f(), frame.get(i + 1).to_f());
                let h = x[i + 1] - x[i];
                for u in [0.0, 0.125, 0.5, 0.75, 1.0, 1.5, -0.25] {
                    let at = Point::Offset(u * h);
                    let got = second_derivative(&frame, &seg, at);
                    let want = m0 + u * (m1 - m0);
                    assert!(
                        (got - want).abs() <= 4.0 * f64::EPSILON * (m0.abs() + m1.abs()),
                        "{bc:?}, piece {i}, u = {u}: {got} vs {want}"
                    );
                    assert_eq!(
                        got.to_bits(),
                        second_derivative(&extended, &seg, at).to_bits(),
                        "{bc:?}, piece {i}, u = {u}: frame and extended form"
                    );
                }
                assert_eq!(second_derivative(&frame, &seg, Point::At(x[i])), m0);
                assert_eq!(second_derivative(&frame, &seg, Point::At(x[i + 1])), m1);
                let third = third_derivative(&frame, &seg);
                assert!(
                    (third - (m1 - m0) / h).abs() <= 4.0 * f64::EPSILON * (m0.abs() + m1.abs()) / h,
                    "{bc:?}, piece {i}: {third}"
                );
                assert_eq!(
                    third.to_bits(),
                    third_derivative(&extended, &seg).to_bits(),
                    "{bc:?}, piece {i}: frame and extended form"
                );
            }
        }
    }

    /// Knot second derivatives far outside the floating-point range (gaps of 1e-200): the
    /// derivative is an overflow (an infinite number here), not a NaN and not zero.
    #[test]
    fn second_derivatives_beyond_the_range_are_infinite() {
        let x = array![0.0_f64, 1e-200, 2e-200, 4e-200];
        let y = array![0.0_f64, 1.0, -1.0, 2.0];
        let m = spline_knot_moments(&x.view(), &y.view(), SplineBoundaryCondition::NotAKnot)
            .expect("moments");
        let seg = Segment {
            index: 1,
            xl: x[1],
            xr: x[2],
            yl: y[1],
            yr: y[2],
        };
        let d2 = second_derivative(&m, &seg, Point::At(1.5e-200));
        assert!(d2.is_infinite(), "{d2}");
        assert!(third_derivative(&m, &seg).is_infinite());
    }

    /// A prescribed second derivative at the right end is returned as it was given.  (A
    /// verification pass: with `SecondDerivative(1.1e-10, -3.8e-17)` on graded single
    /// precision knots `S''(x_n)` came back as 0, because the neighbouring knot value is
    /// larger by more than a rounding error of the prescribed one.)
    #[test]
    fn a_prescribed_end_value_is_returned_exactly() {
        use crate::spline::CubicSpline;
        let x = Array1::from(vec![
            -78642.14_f32,
            -4.956_142_6e-5,
            8.499_443_5e-11,
            6.276_046e-9,
            2.710_335_4e-7,
            0.000_268_205,
            35.987_328,
            26_572_096.0,
        ]);
        let y = Array1::from(vec![
            -0.680_439_7_f32,
            0.299_950_45,
            0.3,
            0.3,
            0.300_000_28,
            0.300_268_1,
            -1.282_61,
            -1.216_283_6,
        ]);
        let (first, last) = (1.109_650_8e-10_f32, -3.757_479_5e-17_f32);
        let spline = CubicSpline::with_boundary_condition(
            &x.view(),
            &y.view(),
            SplineBoundaryCondition::SecondDerivative(first, last),
        )
        .expect("spline");
        let n = x.len();
        assert_eq!(spline.derivative_n(x[0], 2).expect("left end"), first);
        assert_eq!(spline.derivative_n(x[n - 1], 2).expect("right end"), last);
        // just before the right knot the value is the prescribed one plus the distance to the
        // knot times the slope of S'' on the last interval: S'' is linear there, so the
        // values at 6 and at 12 before the knot have the prescribed value as their extrapolation
        let (near, far) = (
            f64::from(spline.derivative_n(x[n - 1] - 6.0, 2).expect("6 before")),
            f64::from(spline.derivative_n(x[n - 1] - 12.0, 2).expect("12 before")),
        );
        let extrapolated = 2.0 * near - far;
        assert!(
            (extrapolated / f64::from(last) - 1.0).abs() < 1e-4,
            "S'' at 6 and 12 before the knot: {near:e}, {far:e}, extrapolated {extrapolated:e}"
        );
    }
}
