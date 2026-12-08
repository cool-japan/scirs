//! Data whose entries differ by more than the range of the exponent keep their digits: the
//! B-spline constructors solve for the ordinates as they are, and a dense solve for its
//! right-hand side as it is.
//!
//! These are the reproducers of a verification pass.  A first protection against overflow
//! divided the whole right-hand side by the power of two of its largest entry; entries more
//! than `2^1022` (single precision: `2^126`) below the largest became subnormal or zero, so
//! that an interpolating B-spline through `y = 1e-120` with one ordinate of `1e200` returned
//! `1.00067e-120` far away from that ordinate, and a single precision spline with one ordinate
//! of `3e38` returned 0 everywhere else.  The QR factorization had the opposite defect at one
//! stage: its reflectors were multiplied with a right-hand side as it was, and the products
//! of a matrix around `1e-138` with a right-hand side around `1e-200` underflowed.
//!
//! Expected values: the constant (the influence of the one large ordinate on an interpolating
//! cubic spline decays by `2 − √3` per knot and is far below rounding at the queries); the
//! values of the same spline computed before the scaling was introduced, as measured by the
//! verification pass; and the solution of the same system in ordinary units.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::bspline::{
    make_interp_bspline, make_lsq_bspline, make_smoothing_spline, ExtrapolateMode,
};
use scirs2_interpolate::numerical_stability_modules::dense::HouseholderQr;

#[test]
fn an_interpolating_bspline_keeps_small_ordinates_next_to_a_huge_one() {
    for (small, huge) in [(1e-120_f64, 1e200_f64), (1e-20, 1e300), (1e-10, 1.7e308)] {
        let n = 700;
        let x = Array1::from_shape_fn(n, |i| i as f64);
        let y = Array1::from_shape_fn(n, |i| if i == 0 { huge } else { small });
        let spline = make_interp_bspline(&x.view(), &y.view(), 3, ExtrapolateMode::Extrapolate)
            .unwrap_or_else(|e| panic!("{small:e} next to {huge:e}: {e}"));
        let value = spline.evaluate(680.5).expect("value");
        assert!(
            (value / small - 1.0).abs() <= 8.0 * f64::EPSILON,
            "{small:e} next to {huge:e}: s(680.5) = {value:e}"
        );
        // at the huge ordinate itself
        let at_knot = spline.evaluate(0.0).expect("value at the first knot");
        assert!(
            (at_knot / huge - 1.0).abs() <= 8.0 * f64::EPSILON,
            "{at_knot:e}"
        );
    }
    for (small, huge) in [(1e-12_f32, 1e30_f32), (1e-22, 1e20)] {
        let n = 150;
        let x = Array1::from_shape_fn(n, |i| i as f32);
        let y = Array1::from_shape_fn(n, |i| if i == 0 { huge } else { small });
        let spline = make_interp_bspline(&x.view(), &y.view(), 3, ExtrapolateMode::Extrapolate)
            .unwrap_or_else(|e| panic!("f32 {small:e} next to {huge:e}: {e}"));
        let value = spline.evaluate(140.5).expect("value");
        assert!(
            (value / small - 1.0).abs() <= 8.0 * f32::EPSILON,
            "f32 {small:e} next to {huge:e}: s(140.5) = {value:e}"
        );
    }
}

/// 900 single precision samples of `1e-7 (sin 0.37 i + 0.2)` with the first one replaced by
/// `3e38`: far from it the interpolating spline is the spline of the samples.  The four values
/// are those of the code before the scaling and of the crate's `CubicSpline` on the same data.
#[test]
fn a_huge_first_ordinate_does_not_erase_the_rest_in_single_precision() {
    let n = 900;
    let x = Array1::from_shape_fn(n, |i| i as f32);
    let y = Array1::from_shape_fn(n, |i| {
        if i == 0 {
            3e38_f32
        } else {
            1e-7 * ((0.37 * i as f32).sin() + 0.2)
        }
    });
    let spline = make_interp_bspline(&x.view(), &y.view(), 3, ExtrapolateMode::Extrapolate)
        .expect("interpolating spline");
    for (query, expected) in [
        (600.5_f32, 9.630_459e-8_f32),
        (700.5, 1.199_942_3e-7),
        (800.25, 9.052_354e-8),
        (880.5, -6.078_903_4e-8),
    ] {
        let value = spline.evaluate(query).expect("value");
        assert!(
            (value - expected).abs() <= 1e-4 * expected.abs(),
            "s({query}) = {value:e}, expected {expected:e}"
        );
    }
    // The smoothing spline: far from the first sample it is the smoothing spline of the
    // samples without the huge one (its influence decays as well).  Its B-spline coefficients
    // are representable (the largest is 0.998 of the huge sample), although the unknowns of
    // the system they are formed from are not: the solve is repeated for scaled ordinates.
    let ordinary = Array1::from_shape_fn(n, |i| 1e-7 * ((0.37 * i as f32).sin() + 0.2));
    let smooth = |values: &Array1<f32>| {
        make_smoothing_spline(
            &x.view(),
            &values.view(),
            None,
            Some(1e-3),
            ExtrapolateMode::Extrapolate,
        )
        .expect("smoothing spline")
    };
    let (with_huge, without) = (smooth(&y), smooth(&ordinary));
    for query in [600.5_f32, 700.5, 800.25, 880.5] {
        let (a, b) = (
            with_huge.evaluate(query).expect("value"),
            without.evaluate(query).expect("value"),
        );
        assert!(
            b != 0.0 && (a - b).abs() <= 1e-3 * b.abs(),
            "smoothing spline at {query}: {a:e} with the huge sample, {b:e} without"
        );
    }
}

/// The least-squares B-spline: 2,000 single precision samples, one knot interval per four of
/// them.  Far from the first sample the fit with a first ordinate of `1e30` is the fit of the
/// ordinary data.
#[test]
fn a_least_squares_bspline_keeps_small_ordinates_next_to_a_huge_one() {
    let n = 2000usize;
    let x = Array1::from_shape_fn(n, |i| i as f32);
    let signal = |i: usize| 1e-12_f32 * (1.5 + (0.05 * i as f32).sin());
    let ordinary = Array1::from_shape_fn(n, signal);
    let mut with_huge = ordinary.clone();
    with_huge[0] = 1e30;
    // clamped cubic knots: every fourth abscissa inside
    let last = (n - 1) as f32;
    let mut knots = vec![0.0_f32; 4];
    knots.extend((1..(n - 1) / 4).map(|j| 4.0 * j as f32));
    knots.extend([last; 4]);
    let t = Array1::from(knots);
    let fit = |values: &Array1<f32>| {
        make_lsq_bspline(
            &x.view(),
            &values.view(),
            &t.view(),
            3,
            None,
            ExtrapolateMode::Extrapolate,
        )
        .expect("least-squares spline")
    };
    let (a, b) = (fit(&with_huge), fit(&ordinary));
    for query in [1500.5_f32, 1750.25, 1990.0] {
        let (va, vb) = (
            a.evaluate(query).expect("value"),
            b.evaluate(query).expect("value"),
        );
        assert!(
            vb > 0.0 && (va - vb).abs() <= 1e-4 * vb,
            "fit at {query}: {va:e} with the huge sample, {vb:e} without"
        );
    }
}

/// `HouseholderQr` with a matrix and a right-hand side whose product underflows: the solution
/// is that of the same system in ordinary units, times the ratio of the two scales.
#[test]
fn qr_products_of_small_matrices_and_small_right_hand_sides_do_not_underflow() {
    let entries: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs: [f64; 3] = [1.0, 2.0, 4.0];
    let unit = Array2::from_shape_vec((3, 2), entries.to_vec()).expect("shape");
    let qr = HouseholderQr::factor(&unit.view()).expect("QR");
    let reference: Array1<f64> = qr
        .solve(&Array1::from(rhs.to_vec()).view())
        .expect("ordinary system");
    // the least-squares solution of this system is (2/3, 1/12)
    assert!((reference[0] - 2.0 / 3.0).abs() < 1e-14 && (reference[1] - 1.0 / 12.0).abs() < 1e-14);
    let rotated = qr
        .apply_qt(&Array1::from(rhs.to_vec()).view())
        .expect("ordinary product");
    for (sa, sb) in [
        (1e-138_f64, 1e-200_f64),
        (1e-100, 1e-250),
        (1e-60, 1e-260),
        (1e-138, 1e-180),
        (1e150, 1e-150),
        (1e-150, 1e150),
    ] {
        let a = Array2::from_shape_vec((3, 2), entries.iter().map(|v| v * sa).collect())
            .expect("shape");
        let b = Array1::from(rhs.iter().map(|v| v * sb).collect::<Vec<f64>>());
        let qr = HouseholderQr::factor(&a.view()).expect("QR");
        let x = qr
            .solve(&b.view())
            .unwrap_or_else(|e| panic!("sa = {sa:e}, sb = {sb:e}: {e}"));
        for i in 0..2 {
            let expected = reference[i] * (sb / sa);
            assert!(
                (x[i] / expected - 1.0).abs() <= 1e-12,
                "sa = {sa:e}, sb = {sb:e}: x[{i}] = {:e}, expected {expected:e}",
                x[i]
            );
        }
        let qt_b = qr.apply_qt(&b.view()).expect("product");
        for i in 0..3 {
            let expected = rotated[i] * sb;
            assert!(
                (qt_b[i] - expected).abs() <= 1e-12 * sb * 5.0,
                "sa = {sa:e}, sb = {sb:e}: (Q^T b)[{i}] = {:e}, expected {expected:e}",
                qt_b[i]
            );
        }
    }
    // single precision
    let a = Array2::from_shape_vec((3, 2), entries.iter().map(|&v| v as f32 * 1e-11).collect())
        .expect("shape");
    let b = Array1::from(rhs.iter().map(|&v| v as f32 * 1e-30).collect::<Vec<f32>>());
    let x = HouseholderQr::factor(&a.view())
        .and_then(|qr| qr.solve(&b.view()))
        .expect("single precision");
    for (i, exact) in [2.0_f32 / 3.0, 1.0 / 12.0].into_iter().enumerate() {
        let expected = exact * 1e-19;
        assert!(
            (x[i] / expected - 1.0).abs() <= 1e-4,
            "f32: x[{i}] = {:e}, expected {expected:e}",
            x[i]
        );
    }
}
