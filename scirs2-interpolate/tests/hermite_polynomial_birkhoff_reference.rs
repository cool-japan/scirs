//! Reference test of `hermite_birkhoff::HermiteBirkhoff` against an exact solution of its documented
//! definition.
//!
//! The module documents: the polynomial `P` of degree at most `N - 1` (`N` = number of conditions) with
//! `P^(j)(x_i) = y_ij` for every given condition.  SciPy has no counterpart for gaps in the derivative
//! orders (`scipy.interpolate.KroghInterpolator` covers the standard Hermite case, see
//! `hermite_polynomial_krogh_reference.rs`), so the reference is the exact solution of the collocation
//! system in the monomial basis computed in mpmath (120 digits, the double precision inputs taken
//! as exact), written by `scripts/reference_values/gen_interpolate_hermite_polynomial.py`.
//!
//! Stated tolerances: values and derivatives `1e-11 * max(S, |P^(k)(x)|)` with the sensitivity
//! `S = sum_i |phi_i^(k)(x)| |data_i|` (`phi_i` the fundamental polynomials of the problem: the
//! data enter the answer through these, so `S` is the natural scale of the result), plus
//! `16 eps max|P^(k)|` over the grid for the rounding of the coefficients.  The monomial
//! coefficients (`coefficients()`) are compared at `1e-9 max|c|` for the well-conditioned cases only
//! (expanding in the monomial basis about 0 is as ill-conditioned as the problem allows).  Singular
//! condition sets (rank-deficient collocation matrix: the Polya condition violated, repeated or
//! dependent conditions) must be an error, never a fit.  Scaling the points by 2^a and the values by
//! 2^b (`y_ij -> 2^(b - a j) y_ij`) is checked bit for bit.

mod hermite_polynomial_common;

use hermite_polynomial_common::{float, floats, load, max_abs, name, section, uint, Report};
use scirs2_interpolate::hermite_birkhoff::{
    check_polya_conditions, HermiteBirkhoff, InterpolationCondition,
};
use serde_json::Value;

const REFERENCE: &str = include_str!("data/hermite_polynomial_birkhoff_reference.json");

fn conditions(case: &Value) -> Vec<InterpolationCondition> {
    case["conds"]
        .as_array()
        .unwrap_or_else(|| panic!("conds"))
        .iter()
        .map(|c| InterpolationCondition {
            point: hermite_polynomial_common::num(&c[0]),
            derivative_order: c[1].as_u64().unwrap_or_else(|| panic!("order")) as usize,
            value: hermite_polynomial_common::num(&c[2]),
        })
        .collect()
}

#[test]
fn hermite_birkhoff_matches_exact_solution() {
    let data = load(REFERENCE);
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "birkhoff", 10) {
        let nm = name(case);
        let conds = conditions(case);
        let n = conds.len();
        let grid = floats(case, "grid");
        let well = case["well_conditioned"].as_bool().unwrap_or(false);
        let interp = match HermiteBirkhoff::fit(&conds) {
            Ok(i) => i,
            Err(e) => {
                rep.fail(format!("{nm}: fit failed: {e}"));
                continue;
            }
        };
        rep.property(
            "HermiteBirkhoff",
            "degree = N - 1",
            interp.degree() == n - 1,
            || nm.clone(),
        );
        for k in 0..4usize {
            let want = floats(case, &format!("d{k}"));
            let sens = floats(case, &format!("sens{k}"));
            // plus the rounding of the coefficients, relative to the size of P^(k) on the grid
            // (where P^(k)(x) and the sensitivity vanish at a point, only that remains)
            let floor = 16.0 * f64::EPSILON * max_abs(&want);
            for (i, &g) in grid.iter().enumerate() {
                let got = if k == 0 {
                    interp.evaluate(g)
                } else {
                    interp.evaluate_derivative(g, k)
                };
                match got {
                    Ok(v) => rep.check(
                        "HermiteBirkhoff",
                        &format!("P^({k})(x)"),
                        v,
                        want[i],
                        1e-11 * sens[i].max(want[i].abs()) + floor,
                        format!("{nm} x={g:e}"),
                    ),
                    Err(e) => rep.fail(format!("{nm} d{k} x={g:e}: {e}")),
                }
            }
        }
        // evaluate_derivative(x, 0) is the value
        for &g in &grid {
            rep.property(
                "HermiteBirkhoff",
                "evaluate_derivative(x, 0) = evaluate(x)",
                matches!((interp.evaluate(g), interp.evaluate_derivative(g, 0)), (Ok(a), Ok(b)) if a == b),
                || format!("{nm} x={g:e}"),
            );
        }
        // every condition is met
        for (ci, c) in conds.iter().enumerate() {
            let got = interp
                .evaluate_derivative(c.point, c.derivative_order)
                .unwrap_or(f64::NAN);
            let scale = conds.iter().map(|q| q.value.abs()).fold(0.0_f64, f64::max);
            rep.check(
                "HermiteBirkhoff",
                "the conditions are met (1e-9 of the data scale times 1e3 per order)",
                got,
                c.value,
                1e-9 * scale.max(c.value.abs()) * 1e3,
                format!("{nm} condition {ci}"),
            );
        }
        if well {
            let want = floats(case, "coeffs");
            let tol = 1e-9 * max_abs(&want);
            for (m, &w) in want.iter().enumerate() {
                match interp.coefficients().get(m) {
                    Some(&c) => rep.check(
                        "HermiteBirkhoff",
                        "monomial coefficients",
                        c,
                        w,
                        tol,
                        format!("{nm} c[{m}]"),
                    ),
                    None => rep.fail(format!("{nm}: coefficient {m} missing")),
                }
            }
            rep.property(
                "HermiteBirkhoff",
                "number of coefficients",
                interp.coefficients().len() == n,
                || nm.clone(),
            );
        }
        // fit_from_arrays is the same fit
        let pts: Vec<f64> = conds.iter().map(|c| c.point).collect();
        let ords: Vec<usize> = conds.iter().map(|c| c.derivative_order).collect();
        let vals: Vec<f64> = conds.iter().map(|c| c.value).collect();
        match HermiteBirkhoff::fit_from_arrays(&pts, &ords, &vals) {
            Ok(other) => {
                let g = grid[grid.len() / 2];
                rep.property(
                    "HermiteBirkhoff::fit_from_arrays",
                    "equals fit",
                    other.evaluate(g).ok() == interp.evaluate(g).ok(),
                    || nm.clone(),
                );
            }
            Err(e) => rep.fail(format!("{nm}: fit_from_arrays: {e}")),
        }
        // power-of-two scaling: points by 2^a, y_ij by 2^(b - a j): bit exact
        for (a, b) in [(5, -3), (-17, 12)] {
            let sx = 2.0_f64.powi(a);
            let scaled: Vec<InterpolationCondition> = conds
                .iter()
                .map(|c| InterpolationCondition {
                    point: c.point * sx,
                    derivative_order: c.derivative_order,
                    value: c.value * 2.0_f64.powi(b - a * c.derivative_order as i32),
                })
                .collect();
            match HermiteBirkhoff::fit(&scaled) {
                Ok(s) => {
                    for &g in &grid {
                        let base = interp.evaluate(g).unwrap_or(f64::NAN) * 2.0_f64.powi(b);
                        let got = s.evaluate(g * sx).unwrap_or(f64::NAN);
                        rep.property(
                            "HermiteBirkhoff",
                            "power-of-two scaling is bit exact",
                            got == base,
                            || format!("{nm} 2^{a} 2^{b} x={g:e}: {got:e} vs {base:e}"),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{nm} scaled 2^{a}, 2^{b}: {e}")),
            }
        }
    }
    rep.print_and_assert("HermiteBirkhoff against the exact solution");
}

#[test]
fn singular_condition_sets_are_errors() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "singular", 4) {
        let nm = name(case);
        let conds = conditions(case);
        rep.property(
            "HermiteBirkhoff::fit",
            "singular conditions are an error",
            HermiteBirkhoff::fit(&conds).is_err(),
            || nm.clone(),
        );
        let pts: Vec<f64> = conds.iter().map(|c| c.point).collect();
        let ords: Vec<usize> = conds.iter().map(|c| c.derivative_order).collect();
        let vals: Vec<f64> = conds.iter().map(|c| c.value).collect();
        rep.property(
            "HermiteBirkhoff::fit_from_arrays",
            "singular conditions are an error",
            HermiteBirkhoff::fit_from_arrays(&pts, &ords, &vals).is_err(),
            || nm.clone(),
        );
    }
    // the Polya condition: necessary, checked for the "no value condition" case
    let derivative_only = [
        InterpolationCondition {
            point: 0.0,
            derivative_order: 1,
            value: 1.0,
        },
        InterpolationCondition {
            point: 1.0,
            derivative_order: 1,
            value: 2.0,
        },
    ];
    rep.property(
        "check_polya_conditions",
        "violated",
        check_polya_conditions(&derivative_only).is_err(),
        || "derivative only".into(),
    );
    let gap = [
        InterpolationCondition {
            point: 0.0,
            derivative_order: 0,
            value: 0.0,
        },
        InterpolationCondition {
            point: 1.0,
            derivative_order: 1,
            value: 2.0,
        },
        InterpolationCondition {
            point: 2.0,
            derivative_order: 0,
            value: 4.0,
        },
    ];
    rep.property(
        "check_polya_conditions",
        "satisfied by f(0), f'(1), f(2)",
        check_polya_conditions(&gap).is_ok(),
        || "gap".into(),
    );
    rep.property(
        "HermiteBirkhoff::fit",
        "f(0), f'(1), f(2) is singular nevertheless",
        HermiteBirkhoff::fit(&gap).is_err(),
        || "gap".into(),
    );
    rep.property(
        "check_polya_conditions",
        "empty is an error",
        check_polya_conditions(&[]).is_err() && HermiteBirkhoff::fit(&[]).is_err(),
        || "empty".into(),
    );
    let bad = [
        InterpolationCondition {
            point: f64::NAN,
            derivative_order: 0,
            value: 1.0,
        },
        InterpolationCondition {
            point: 1.0,
            derivative_order: 0,
            value: 2.0,
        },
    ];
    rep.property(
        "HermiteBirkhoff::fit",
        "NaN point is an error",
        HermiteBirkhoff::fit(&bad).is_err(),
        || "NaN".into(),
    );
    let bad = [
        InterpolationCondition {
            point: 0.0,
            derivative_order: 0,
            value: f64::INFINITY,
        },
        InterpolationCondition {
            point: 1.0,
            derivative_order: 0,
            value: 2.0,
        },
    ];
    rep.property(
        "HermiteBirkhoff::fit",
        "infinite value is an error",
        HermiteBirkhoff::fit(&bad).is_err(),
        || "inf".into(),
    );
    rep.property(
        "HermiteBirkhoff::fit_from_arrays",
        "length mismatch is an error",
        HermiteBirkhoff::fit_from_arrays(&[0.0, 1.0], &[0], &[0.0, 1.0]).is_err(),
        || "mismatch".into(),
    );
    let _ = (float, uint);
    rep.print_and_assert("singular Hermite-Birkhoff conditions");
}

#[test]
fn two_hundred_conditions_do_not_overflow() {
    // The collocation matrix used factorial(m) / factorial(m - j), which is inf / inf = NaN for
    // m > 170 even at j = 0.  Chebyshev nodes (first kind) with N = 200 values of an analytic
    // function: the interpolation error of exp(x) cos(3x) is far below 1e-12 (Lebesgue constant < 3)
    // and the collocation problem is well conditioned in a stable basis.
    let n = 200usize;
    let f = |t: f64| t.exp() * (3.0 * t).cos();
    let conds: Vec<InterpolationCondition> = (0..n)
        .map(|k| {
            let x = ((2 * k + 1) as f64 * std::f64::consts::PI / (2.0 * n as f64)).cos();
            InterpolationCondition {
                point: x,
                derivative_order: 0,
                value: f(x),
            }
        })
        .collect();
    let fit = HermiteBirkhoff::fit(&conds).unwrap_or_else(|e| panic!("N = 200 conditions: {e}"));
    for k in 0..40 {
        let t = -0.97 + 0.0485 * f64::from(k);
        let v = fit.evaluate(t).unwrap_or(f64::NAN);
        assert!(
            (v - f(t)).abs() <= 1e-12,
            "N = 200: P({t}) = {v}, f = {}",
            f(t)
        );
    }
}
