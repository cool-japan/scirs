//! A NaN argument is an invalid input: every evaluation, derivative and integration entry point
//! of the barycentric interpolant and of the B-spline answers `InterpolateError::InvalidInput`
//! — never `Ok(NaN)` and never an error that says something else (the entry points gave four
//! different answers before: `Overflow` "not representable", `OutOfBounds`, `InvalidInput` and
//! NaN with `Ok`).  The piecewise-cubic family has the same test in its own files.
//!
//! No reference table: the expected outcome is the error variant.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::barycentric::BarycentricInterpolator;
use scirs2_interpolate::bspline::{make_interp_bspline, ExtrapolateMode};
use scirs2_interpolate::error::{InterpolateError, InterpolateResult};

fn must_be_invalid_input<T: std::fmt::Debug>(what: &str, result: InterpolateResult<T>) {
    match result {
        Err(InterpolateError::InvalidInput { message }) => {
            assert!(
                message.contains("NaN"),
                "{what}: the message must name NaN: {message}"
            );
        }
        other => panic!("{what}: expected InvalidInput for a NaN argument, got {other:?}"),
    }
}

fn data() -> (Array1<f64>, Array1<f64>) {
    (
        Array1::from(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        Array1::from(vec![0.0, 1.0, 0.5, 2.0, 1.5, 3.0]),
    )
}

#[test]
fn barycentric_entry_points_refuse_a_nan_argument() {
    let (x, y) = data();
    let nan = f64::NAN;
    // the global polynomial and a local window
    for order in [5usize, 3] {
        let p = BarycentricInterpolator::new(&x.view(), &y.view(), order).expect("interpolant");
        must_be_invalid_input("evaluate", p.evaluate(nan));
        must_be_invalid_input("derivative", p.derivative(nan));
        let queries = Array1::from(vec![0.5, nan, 2.5]);
        must_be_invalid_input("evaluate_array", p.evaluate_array(&queries.view()));
        must_be_invalid_input("derivative_array", p.derivative_array(&queries.view()));
        // a finite argument still works
        assert!(p.evaluate(2.5).expect("finite argument").is_finite());
    }
}

#[test]
fn bspline_entry_points_refuse_a_nan_argument_in_every_mode() {
    let (x, y) = data();
    let nan = f64::NAN;
    for mode in [
        ExtrapolateMode::Extrapolate,
        ExtrapolateMode::Periodic,
        ExtrapolateMode::Nan,
        ExtrapolateMode::Error,
    ] {
        let spline = make_interp_bspline(&x.view(), &y.view(), 3, mode).expect("spline");
        let label = |what: &str| format!("{mode:?}: {what}");
        must_be_invalid_input(&label("evaluate"), spline.evaluate(nan));
        must_be_invalid_input(
            &label("evaluate_fast_recursive"),
            spline.evaluate_fast_recursive(nan),
        );
        let queries = Array1::from(vec![0.5, nan, 2.5]);
        must_be_invalid_input(
            &label("evaluate_array"),
            spline.evaluate_array(&queries.view()),
        );
        for nu in 0..=3 {
            must_be_invalid_input(&label("derivative"), spline.derivative(nan, nu));
        }
        must_be_invalid_input(
            &label("evaluate_derivatives"),
            spline.evaluate_derivatives(nan, 2),
        );
        must_be_invalid_input(
            &label("evaluate_basis_functions"),
            spline.evaluate_basis_functions(nan),
        );
        must_be_invalid_input(&label("integrate(NaN, 1)"), spline.integrate(nan, 1.0));
        must_be_invalid_input(&label("integrate(1, NaN)"), spline.integrate(1.0, nan));
        // a finite argument inside the base interval still works in every mode
        assert!(spline.evaluate(2.5).expect("finite argument").is_finite());
    }
    // the `Nan` mode keeps its meaning for real arguments outside the base interval
    let spline =
        make_interp_bspline(&x.view(), &y.view(), 3, ExtrapolateMode::Nan).expect("spline");
    assert!(spline.evaluate(7.0).expect("outside, Nan mode").is_nan());
}

/// The root and extremum searches of the common trait refuse a NaN bound and a NaN tolerance.
/// (They returned an empty list: a NaN bound fails the comparison that orders the interval.)
#[test]
fn root_and_extremum_searches_refuse_nan_bounds_and_tolerances() {
    use scirs2_interpolate::spline::CubicSpline;
    use scirs2_interpolate::traits::SplineInterpolator;

    let (x, y) = data();
    let shifted = y.mapv(|v| v - 1.2);
    let nan = f64::NAN;
    let bspline = make_interp_bspline(&x.view(), &shifted.view(), 3, ExtrapolateMode::Extrapolate)
        .expect("B-spline");
    let cubic = CubicSpline::new(&x.view(), &shifted.view()).expect("cubic spline");
    let splines: [(&str, &dyn SplineInterpolator<f64>); 2] =
        [("BSpline", &bspline), ("CubicSpline", &cubic)];
    for (name, spline) in splines {
        must_be_invalid_input(
            &format!("{name}: find_roots, NaN lower bound"),
            spline.find_roots(&[(nan, 3.0)], 1e-6),
        );
        must_be_invalid_input(
            &format!("{name}: find_roots, NaN upper bound"),
            spline.find_roots(&[(0.0, 5.0), (1.0, nan)], 1e-6),
        );
        must_be_invalid_input(
            &format!("{name}: find_roots, NaN tolerance"),
            spline.find_roots(&[(0.0, 5.0)], nan),
        );
        must_be_invalid_input(
            &format!("{name}: find_extrema, NaN bound"),
            spline.find_extrema(&[(0.0, nan)], 1e-6),
        );
        must_be_invalid_input(
            &format!("{name}: find_extrema, NaN tolerance"),
            spline.find_extrema(&[(0.0, 5.0)], nan),
        );
        // an infinite tolerance would accept the first point looked at as a root
        for outcome in [
            spline.find_roots(&[(0.0, 5.0)], f64::INFINITY).map(|_| ()),
            spline
                .find_extrema(&[(0.0, 5.0)], f64::INFINITY)
                .map(|_| ()),
        ] {
            assert!(
                matches!(outcome, Err(InterpolateError::InvalidInput { .. })),
                "{name}: infinite tolerance: {outcome:?}"
            );
        }
        // finite arguments still search
        assert!(spline.find_roots(&[(0.0, 5.0)], 1e-9).is_ok(), "{name}");
    }
}

/// `Periodic` mode: an infinite argument has no image in the base interval and is an invalid
/// input for values, derivatives and integrals alike (the value was `Overflow`, the derivative
/// the slope of an end piece and `integrate(inf, inf)` zero); and a base interval longer than
/// the largest number still wraps (the argument was used as it was, i.e. extrapolated).
#[test]
fn periodic_mode_refuses_infinite_arguments_and_wraps_a_period_beyond_the_range() {
    let x = Array1::from(vec![-3.5, -1.5, 0.5, 2.5, 4.5]);
    let y = Array1::from(vec![0.25, 1.5, -0.75, 2.0, 0.25]);
    let spline =
        make_interp_bspline(&x.view(), &y.view(), 1, ExtrapolateMode::Periodic).expect("spline");
    for infinite in [f64::INFINITY, f64::NEG_INFINITY] {
        for (what, outcome) in [
            ("evaluate", spline.evaluate(infinite).map(|_| ())),
            ("derivative", spline.derivative(infinite, 1).map(|_| ())),
            (
                "integrate(0, inf)",
                spline.integrate(0.0, infinite).map(|_| ()),
            ),
            (
                "integrate(inf, inf)",
                spline.integrate(infinite, infinite).map(|_| ()),
            ),
        ] {
            assert!(
                matches!(outcome, Err(InterpolateError::InvalidInput { .. })),
                "{what} at {infinite}: {outcome:?}"
            );
        }
    }
    // finite arguments far away still wrap: 1e300 is a multiple of the period 8 plus 0, and
    // -3.5 + ((0 + 3.5) mod 8) = 0, where the linear spline is halfway between 1.5 and -0.75
    let at_zero = spline.evaluate(0.0).expect("value");
    assert_eq!(spline.evaluate(8.0e300).expect("far value"), at_zero);

    // knots from -1.6e308 to 1.6e308: the period 3.2e308 is not a double
    let huge = 1.6e308_f64;
    let x = Array1::from(vec![-huge, -0.5 * huge, 0.0, 0.5 * huge, huge]);
    let y = Array1::from(vec![0.25, 1.5, -0.75, 2.0, 0.25]);
    let spline =
        make_interp_bspline(&x.view(), &y.view(), 1, ExtrapolateMode::Periodic).expect("spline");
    // 1.7e308 is 1e307 beyond the right end: the periodic image is 1e307 beyond the left end
    let beyond = spline
        .evaluate(1.7e308)
        .expect("value beyond the right end");
    let image = spline
        .evaluate(-huge + 1.0e307)
        .expect("value at the image");
    assert!(
        (beyond - image).abs() <= 4.0 * f64::EPSILON,
        "{beyond} against {image}"
    );
    let before = spline
        .evaluate(-1.7e308)
        .expect("value before the left end");
    let image = spline.evaluate(huge - 1.0e307).expect("value at the image");
    assert!(
        (before - image).abs() <= 4.0 * f64::EPSILON,
        "{before} against {image}"
    );
}
