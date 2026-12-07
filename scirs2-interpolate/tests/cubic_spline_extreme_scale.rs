//! `CubicSpline` on knot vectors spanning ~1e150 and ~1e-150 (review finding G22).
//!
//! The piece polynomials are evaluated in the scaled (Hermite) form, so the value and
//! the derivatives are right whenever the result is representable; a result that
//! over- or underflows must be reported as an error (or an honest zero), never as a
//! wrong finite number.
//!
//! Reference values come from mpmath (80 digits) solving the same slope system as
//! SciPy's `CubicSpline`:
//!
//! ```python
//! from mpmath import mp, mpf
//! mp.dps = 80
//! # x = [0, 0.3*L, L] (doubles), y = [1, 3, 2], clamped S'(x0) = S'(xn) = 0
//! # h_i = x_{i+1}-x_i, m_i = (y_{i+1}-y_i)/h_i,
//! # s_1 = (3*(h_1*m_0 + h_0*m_1)) / (2*(h_0+h_1)), s_0 = s_2 = 0
//! # piece i: t=(s_i+s_{i+1}-2m_i)/h_i; c=[y_i, s_i, (m_i-s_i)/h_i - t, t/h_i]
//! # two-knot case: x=[0,L], y=[0, 0.7071], S = y1*(3u^2-2u^3), u = x/L
//! ```

// The mpmath reference values are printed with 17 significant digits; 0.7071 is data, not
// 1/sqrt(2).
#![allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::manual_range_contains
)]

use scirs2_core::ndarray::{array, Array1};
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};

fn assert_close(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        got.is_finite() && (got - want).abs() <= 1e-13 * scale.max(want.abs()),
        "{what}: got {got:e}, want {want:e} (scale {scale:e})"
    );
}

struct Reference {
    span: f64,
    xs: [f64; 7],
    d0: [f64; 7],
    d1: [f64; 7],
    d2: [f64; 7],
    integral_full: f64,
    integral_sub: f64,
    integral_sub2: f64,
}

fn reference_large() -> Reference {
    Reference {
        span: 1e150,
        xs: [0.0, 1e149, 3e149, 5e149, 7.7e149, 9.1e149, 1e150],
        d0: [
            1.0,
            1.3772486772486773,
            3.0,
            3.4504373177842565,
            2.5754995626822157,
            2.1094444606413993,
            2.0,
        ],
        d1: [
            0.0,
            6.76984126984127e-150,
            6.3571428571428569e-150,
            -1.1005830903790087e-150,
            -4.0095772594752186e-150,
            -2.2797813411078706e-150,
            0.0,
        ],
        d2: [
            9.0952380952380951e-299,
            4.4444444444444442e-299,
            -4.8571428571428572e-299,
            -2.6005830903790089e-299,
            4.4577259475218673e-300,
            2.0253644314868811e-299,
            3.0408163265306123e-299,
        ],
        integral_full: 2.5619047619047618e150,
        integral_sub: 1.9401769658109275e150,
        integral_sub2: 2.067042301047403e150,
    }
}

fn reference_small() -> Reference {
    Reference {
        span: 1e-150,
        xs: [
            0.0,
            1.0000000000000001e-151,
            2.9999999999999998e-151,
            5e-151,
            7.7e-151,
            9.100000000000001e-151,
            1e-150,
        ],
        d0: [
            1.0,
            1.3772486772486774,
            3.0,
            3.4504373177842566,
            2.5754995626822159,
            2.1094444606413992,
            2.0,
        ],
        d1: [
            0.0,
            6.7698412698412709e150,
            6.3571428571428578e150,
            -1.100583090379009e150,
            -4.0095772594752189e150,
            -2.2797813411078702e150,
            0.0,
        ],
        d2: [
            9.0952380952380962e301,
            4.4444444444444442e301,
            -4.8571428571428573e301,
            -2.6005830903790087e301,
            4.4577259475218632e300,
            2.0253644314868814e301,
            3.0408163265306123e301,
        ],
        integral_full: 2.561904761904762e-150,
        integral_sub: 1.9401769658109275e-150,
        integral_sub2: 2.0670423010474032e-150,
    }
}

fn three_knot_spline(span: f64) -> CubicSpline<f64> {
    let x = array![0.0, 0.3 * span, span];
    let y = array![1.0, 3.0, 2.0];
    CubicSpline::with_boundary_condition(
        &x.view(),
        &y.view(),
        SplineBoundaryCondition::Clamped(0.0, 0.0),
    )
    .unwrap_or_else(|e| panic!("construction at span {span:e} failed: {e}"))
}

fn check_reference(r: &Reference) {
    let spline = three_knot_spline(r.span);
    for (i, &xq) in r.xs.iter().enumerate() {
        let v = spline
            .evaluate(xq)
            .unwrap_or_else(|e| panic!("evaluate({xq:e}) failed: {e}"));
        assert!(
            v >= 1.0 - 1e-12 && v <= 3.5,
            "value {v} at {xq:e} outside the range of the data"
        );
        assert_close(v, r.d0[i], 1.0, &format!("value at {xq:e}"));
        let d1 = spline
            .derivative_n(xq, 1)
            .unwrap_or_else(|e| panic!("d1({xq:e}) failed: {e}"));
        assert_close(d1, r.d1[i], 1.0 / r.span, &format!("d1 at {xq:e}"));
        let d2 = spline
            .derivative_n(xq, 2)
            .unwrap_or_else(|e| panic!("d2({xq:e}) failed: {e}"));
        assert_close(
            d2,
            r.d2[i],
            1.0 / (r.span * r.span),
            &format!("d2 at {xq:e}"),
        );
    }
    let full = spline
        .integrate(0.0, r.span)
        .unwrap_or_else(|e| panic!("integrate failed: {e}"));
    assert_close(
        full,
        r.integral_full,
        r.span,
        "integral over the full range",
    );
    let sub = spline
        .integrate(0.1 * r.span, 0.77 * r.span)
        .unwrap_or_else(|e| panic!("integrate failed: {e}"));
    assert_close(sub, r.integral_sub, r.span, "integral over [0.1L, 0.77L]");
    let sub2 = spline
        .integrate(0.2 * r.span, 0.9 * r.span)
        .unwrap_or_else(|e| panic!("integrate failed: {e}"));
    assert_close(sub2, r.integral_sub2, r.span, "integral over [0.2L, 0.9L]");
}

#[test]
fn three_knot_clamped_spline_with_span_1e150() {
    check_reference(&reference_large());
    // The third derivative (~1e-448) is below the smallest subnormal: an honest zero.
    let spline = three_knot_spline(1e150);
    let d3 = spline
        .derivative_n(3e149, 3)
        .unwrap_or_else(|e| panic!("d3 failed: {e}"));
    assert!(
        d3.abs() < 1e-300,
        "third derivative {d3:e} should underflow to 0"
    );
}

#[test]
fn three_knot_clamped_spline_with_span_1e_minus_150() {
    check_reference(&reference_small());
    // The third derivative (~1e452) is not representable: error, never a wrong number.
    let spline = three_knot_spline(1e-150);
    assert!(
        spline.derivative_n(3e-151, 3).is_err(),
        "an overflowing third derivative must be reported as an error"
    );
}

#[test]
fn two_knot_clamped_spline_at_extreme_spans() {
    // x = [0, L], y = [0, 0.7071], S'(0) = S'(L) = 0:  S(x) = y1 (3u^2 - 2u^3), u = x/L
    let want_value = [
        0.0,
        0.11048437499999999,
        0.35354999999999998,
        0.69094842179999997,
        0.70709999999999995,
    ];
    let fractions = [0.0, 0.25, 0.5, 0.91, 1.0];
    let want_slope = [
        0.0,
        7.9548749999999996e-1,
        1.0606499999999999,
        3.4746893999999979e-1,
        0.0,
    ];
    for span in [1e150, 1e-150] {
        let x = array![0.0, span];
        let y = array![0.0, 0.7071];
        let spline = CubicSpline::with_boundary_condition(
            &x.view(),
            &y.view(),
            SplineBoundaryCondition::Clamped(0.0, 0.0),
        )
        .unwrap_or_else(|e| panic!("construction at span {span:e} failed: {e}"));
        for (i, &f) in fractions.iter().enumerate() {
            let xq = f * span;
            let v = spline
                .evaluate(xq)
                .unwrap_or_else(|e| panic!("evaluate failed: {e}"));
            assert!(
                (0.0..=0.7071 + 1e-15).contains(&v),
                "value {v} at {f}*{span:e} outside the data range"
            );
            assert_close(v, want_value[i], 1.0, &format!("value at {f}*{span:e}"));
            let d1 = spline
                .derivative_n(xq, 1)
                .unwrap_or_else(|e| panic!("d1 failed: {e}"));
            assert_close(
                d1,
                want_slope[i] / span,
                1.0 / span,
                &format!("d1 at {f}*{span:e}"),
            );
        }
    }
}

#[test]
fn moderate_spans_are_unchanged() {
    // Spans where the power basis was already exact must give the same answers.
    let x: Array1<f64> = array![0.0, 1.0, 2.5, 4.0];
    let y: Array1<f64> = array![0.0, 2.0, 1.0, 3.0];
    let spline = CubicSpline::new(&x.view(), &y.view())
        .unwrap_or_else(|e| panic!("construction failed: {e}"));
    for (xq, yq) in x.iter().zip(y.iter()) {
        let v = spline
            .evaluate(*xq)
            .unwrap_or_else(|e| panic!("evaluate failed: {e}"));
        assert!(
            (v - yq).abs() < 1e-14,
            "interpolation property at {xq}: {v} vs {yq}"
        );
    }
}
