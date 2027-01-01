//! Integrands that need refinement, against values from mpmath

use scirs2_core::ndarray::arr1;
use scirs2_integrate::quad::{quad, QuadOptions};
use scirs2_integrate::quad_vec::{quad_vec, QuadRule, QuadVecOptions};
use scirs2_integrate::quadrature::cubature;
use scirs2_integrate::romberg::{multi_romberg_with_details, romberg};
use std::f64::consts::PI;

type Case = (fn(f64) -> f64, f64, f64, f64);

fn cases() -> [Case; 9] {
    [
        (|x| x.sqrt(), 0.0, 2.0, 1.8856180831641267),
        (|x| (30.0 * x).cos(), 0.0, 2.0, -0.010160354036740557),
        (
            |x| 1.0 / (1.0 + 25.0 * x * x),
            -1.0,
            1.0,
            0.549_360_306_778_006_3,
        ),
        (|x| x.powi(3) * x.sin(), 0.0, 2.0 * PI, -210.35110159932104),
        (
            |x| (-((x - 0.37) / 0.01).powi(2)).exp(),
            0.0,
            1.0,
            0.01772453850905516,
        ),
        (|x| x.ln(), 0.0, 1.0, -1.0),
        (|x| 1.0 / x.sqrt(), 0.0, 1.0, 2.0),
        (|x| (x - 0.3).abs(), -1.0, 2.0, 2.29),
        (|x| x.exp() * 1e-6, 3.0, -1.0, -1.9717657482016225e-5),
    ]
}

#[test]
fn adaptive_quadrature() {
    for (k, (f, a, b, exact)) in cases().into_iter().enumerate() {
        let found = quad(f, a, b, None).expect("converges");
        assert!(found.converged, "{k}");
        let error = (found.value - exact).abs();
        assert!(error <= 3.0 * found.abs_error, "{k}: {error:e}");
        assert!(error < 3e-8 * (1.0 + exact.abs()), "{k}: {error:e}");
    }
}

#[test]
fn adaptive_quadrature_of_vectors() {
    for rule in [QuadRule::GK15, QuadRule::GK21, QuadRule::Trapezoid] {
        for (k, (f, a, b, exact)) in cases().into_iter().enumerate() {
            let is_trapezoid = rule == QuadRule::Trapezoid;
            if is_trapezoid && (k == 5 || k == 6) {
                continue; // infinite at an end
            }
            let options = QuadVecOptions {
                rule,
                limit: 4000,
                epsrel: if is_trapezoid { 1e-5 } else { 1e-8 },
                epsabs: if is_trapezoid { 1e-6 } else { 1e-10 },
                ..Default::default()
            };
            let found = quad_vec(|x| arr1(&[f(x), 2.0 * f(x)]), a, b, Some(options)).expect("ok");
            assert!(found.success, "{rule:?} {k}: {}", found.error);
            let error = (found.integral[0] - exact).abs() + (found.integral[1] - 2.0 * exact).abs();
            let bound = if is_trapezoid { 1e-4 } else { 1e-7 };
            assert!(
                error < bound * (1.0 + exact.abs()),
                "{rule:?} {k}: {error:e}"
            );
        }
    }
    // The interval with the largest error is split, so that few are enough.
    let peak = |x: f64| arr1(&[(-((x - 0.37) / 0.01).powi(2)).exp()]);
    let found = quad_vec(peak, 0.0, 1.0, None).expect("ok");
    assert!(
        found.success && found.nintervals < 20,
        "{}",
        found.nintervals
    );
}

#[test]
fn limits_of_the_accuracy_are_told() {
    let few = QuadOptions {
        max_evals: 200,
        ..Default::default()
    };
    assert!(quad(|x: f64| 1.0 / x.sqrt(), 0.0, 1.0, Some(few)).is_err());
    assert!(quad(|x: f64| 1.0 / x, -1.0, 1.0, None).is_err());
    assert!(quad(|x: f64| (-x * x).exp(), 0.0, f64::INFINITY, None).is_err());
    let exact = QuadOptions {
        abs_tol: 0.0,
        rel_tol: 0.0,
        ..Default::default()
    };
    let found = quad(f64::exp, 0.0, 1.0, Some(exact)).expect("a value");
    assert!(!found.converged);
    assert!((found.value - (1f64.exp() - 1.0)).abs() < 1e-15);
    let simpson = QuadOptions {
        use_simpson: true,
        ..Default::default()
    };
    let found = quad(f64::sqrt, 0.0, 2.0, Some(simpson)).expect("a value");
    assert!(!found.converged);
    assert!((found.value - 2f64.powf(1.5) / 1.5).abs() < 4.0 * found.abs_error);
}

/// Smooth integrands, one of which vanishes at the first five points
#[test]
fn romberg_does_not_stop_too_early() {
    for k in [1, 2, 3, 4, 8] {
        let (f, a, b, exact) = cases()[k];
        let found = romberg(f, a, b, None).expect("ok");
        assert!(found.converged, "{k}");
        assert!(
            (found.value - exact).abs() < 1e-8 * (1.0 + exact.abs()),
            "{k}"
        );
        if a < b {
            let value = cubature::romberg(f, a, b, 20, 1e-10).expect("ok");
            assert!((value - exact).abs() < 1e-8 * (1.0 + exact.abs()), "{k}");
        }
    }
    assert!(
        !romberg(
            f64::sqrt,
            0.0,
            2.0,
            Some(scirs2_integrate::romberg::RombergOptions {
                max_iters: 8,
                ..Default::default()
            })
        )
        .expect("ok")
        .converged
    );
    assert!(cubature::romberg(f64::sqrt, 0.0, 2.0, 8, 1e-12).is_err());
}

/// exp(x y) cos(x + y) and exp(x y) cos(x + y + z) on [0, 1] × [0, 2] × [-1, 1]
#[test]
fn romberg_in_two_and_three_dimensions() {
    let ranges = [(0.0f64, 1.0f64), (0.0, 2.0), (-1.0, 1.0)];
    let found = multi_romberg_with_details(
        |p| (p[0] * p[1]).exp() * (p[0] + p[1]).cos(),
        &ranges[..2],
        None,
    )
    .expect("ok");
    assert!((found.value + 0.686_478_804_269_350_5).abs() < 1e-11 && found.abs_error < 1e-9);
    let found = multi_romberg_with_details(
        |p| (p[0] * p[1]).exp() * (p[0] + p[1] + p[2]).cos(),
        &ranges,
        None,
    )
    .expect("ok");
    assert!((found.value + 1.1553039909565552).abs() < 1e-11 && found.abs_error < 1e-9);
    let kink = multi_romberg_with_details(|p| (p[0] - 0.3 * p[1]).abs(), &ranges[..2], None);
    let kink = kink.expect("ok");
    let error = (kink.value - 0.64).abs();
    assert!(
        error < 1e-4 && error < 10.0 * kink.abs_error,
        "{error:e} {:e}",
        kink.abs_error
    );
}
