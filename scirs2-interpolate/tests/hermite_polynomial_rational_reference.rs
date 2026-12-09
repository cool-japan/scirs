//! Reference test of `rational_interpolation` (Floater-Hormann barycentric rational
//! interpolation) against SciPy 1.17.0 (`scipy.interpolate.FloaterHormannInterpolator`) and mpmath.
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_hermite_polynomial.py`.
//!
//! * `FloaterHormann::new(x, y, d)` + `evaluate(t)` -> `FloaterHormannInterpolator(x, y, d=d)(t)`
//!   (SciPy: `0 <= d < n`, the same range as the Rust constructor; `weights()` -> `.weights`, which
//!   are the weights of Eq. (18) of Floater & Hormann, Numer. Math. 107 (2007)).  The reference is
//!   an mpmath (120 digits) evaluation of that definition, which the generator also checks against
//!   SciPy.  Copies of the data with spans of 2^500 and 2^-500 (SciPy overflows there) and a cluster of
//!   nodes 2^-70 apart exercise scale independence.  The stated bound of the second barycentric form
//!   is `8 (n + 2) eps (kappa_N + kappa_D) |r|`, with the two condition numbers
//!   `kappa_N = sum |w_i y_i / (t - x_i)| / |sum w_i y_i / (t - x_i)|` and
//!   `kappa_D = sum |w_i / (t - x_i)| / |sum w_i / (t - x_i)|` (recorded by the generator).
//! * `evaluate_derivative(t)` -> the derivative of the barycentric quotient computed in mpmath (SciPy has
//!   no derivative); stated bound `16 (n + 2) eps (kappa_N + kappa_D + 1) S` with `S` the sum of the
//!   absolute values of the terms of the quotient-rule formula (recorded by the generator), at least
//!   1e-12 of the derivative scale `max(max|r'|, max|y| / range)`; the derivative at the nodes (a limit)
//!   is compared at 1e-10 of that scale.
//! * `auto_select_order(x, y, max_d)` -> leave-one-out cross-validation errors of the documented rule
//!   computed with SciPy's `FloaterHormannInterpolator` for every `d`; near ties (relative gap
//!   below 1e-6) accept either order, otherwise the order must equal the first minimiser.
//! * Power-of-two scaling of x and y is checked bit for bit.

mod hermite_polynomial_common;

use hermite_polynomial_common::{
    float, floats, load, max_abs, name, section, text, uint, Report, EPS,
};
use scirs2_core::ndarray::Array1;
use scirs2_interpolate::rational_interpolation::{
    auto_select_order, make_floater_hormann, make_floater_hormann_auto, FloaterHormann,
};
use serde_json::Value;

const REFERENCE: &str = include_str!("data/hermite_polynomial_rational_reference.json");

fn build(case: &Value) -> (Array1<f64>, Array1<f64>, usize) {
    (
        Array1::from_vec(floats(case, "x")),
        Array1::from_vec(floats(case, "y")),
        uint(case, "d"),
    )
}

#[test]
fn floater_hormann_matches_scipy_and_mpmath() {
    let data = load(REFERENCE);
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "floater_hormann", 30) {
        let nm = name(case);
        let kind = text(case, "kind").to_string();
        let (x, y, d) = build(case);
        let n = x.len();
        let q = floats(case, "query");
        let mp = floats(case, "mp");
        let mp_d1 = floats(case, "mp_d1");
        let kn = floats(case, "kappa_n");
        let kd = floats(case, "kappa_d");
        let nodes_d1 = floats(case, "nodes_d1");
        let fh = match FloaterHormann::new(&x.view(), &y.view(), d) {
            Ok(f) => f,
            Err(e) => {
                rep.fail(format!("{nm}: construction failed: {e}"));
                continue;
            }
        };
        rep.property("FloaterHormann", "order()", fh.order() == d, || nm.clone());
        let factor = 8.0 * (n as f64 + 2.0) * EPS;
        let scipy = case.get("scipy").map(|_| floats(case, "scipy"));
        let abs_d1 = floats(case, "abs_d1");
        // units of the derivative: y / x
        let range = x[n - 1] - x[0];
        let dscale = max_abs(&mp_d1)
            .max(max_abs(&nodes_d1))
            .max(max_abs(&y.to_vec()) / range)
            .max(1e-300);
        for (i, &t) in q.iter().enumerate() {
            let loc = format!("{nm} t={t:e}");
            let tol = factor * (kn[i] + kd[i]) * mp[i].abs();
            match fh.evaluate(t) {
                Ok(v) => {
                    rep.check(
                        "FloaterHormann::evaluate",
                        "mpmath definition",
                        v,
                        mp[i],
                        tol,
                        loc.clone(),
                    );
                    if let Some(s) = &scipy {
                        rep.check(
                            "FloaterHormann::evaluate",
                            "scipy FloaterHormannInterpolator",
                            v,
                            s[i],
                            2.0 * tol,
                            loc.clone(),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{loc}: evaluate failed: {e}")),
            }
            match fh.evaluate_derivative(t) {
                Ok(v) => rep.check(
                    "FloaterHormann::evaluate_derivative",
                    "mpmath quotient rule",
                    v,
                    mp_d1[i],
                    // the quotient rule: rounding of the terms and of r(t) itself
                    (16.0 * (n as f64 + 2.0) * EPS * (kn[i] + kd[i] + 1.0) * abs_d1[i])
                        .max(1e-12 * dscale),
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{loc}: evaluate_derivative failed: {e}")),
            }
        }
        for k in 0..n {
            let loc = format!("{nm} node {k}");
            rep.property(
                "FloaterHormann::evaluate",
                "exact at the nodes",
                matches!(fh.evaluate(x[k]), Ok(v) if v == y[k]),
                || loc.clone(),
            );
            match fh.evaluate_derivative(x[k]) {
                Ok(v) => rep.check(
                    "FloaterHormann::evaluate_derivative",
                    "derivative at a node (limit)",
                    v,
                    nodes_d1[k],
                    1e-10 * dscale,
                    loc,
                ),
                Err(e) => rep.fail(format!("{loc}: evaluate_derivative failed: {e}")),
            }
        }
        // weights: the weights of the definition (all terms of a weight have one sign)
        if let Some(sw) = case
            .get("scipy_weights")
            .map(|_| floats(case, "scipy_weights"))
        {
            let mw = floats(case, "mp_weights");
            let w = fh.weights();
            for k in 0..n {
                let tol = 16.0 * (d as f64 + 3.0) * EPS * mw[k].abs();
                rep.check(
                    "FloaterHormann::weights",
                    "mpmath (Eq. 18)",
                    w[k],
                    mw[k],
                    tol,
                    format!("{nm} w[{k}]"),
                );
                rep.check(
                    "FloaterHormann::weights",
                    "scipy .weights",
                    w[k],
                    sw[k],
                    2.0 * tol,
                    format!("{nm} w[{k}]"),
                );
            }
        }
        // scale invariance: x -> 2^a x, y -> 2^b y scales the result by 2^b exactly
        if kind != "huge" && kind != "small" && kind != "tiny_cluster" {
            for (a, b) in [(9, -7), (-30, 40)] {
                let sx = 2.0_f64.powi(a);
                let sy = 2.0_f64.powi(b);
                let x2 = x.mapv(|v| v * sx);
                let y2 = y.mapv(|v| v * sy);
                match FloaterHormann::new(&x2.view(), &y2.view(), d) {
                    Ok(f2) => {
                        for &t in q.iter().take(10) {
                            let base = fh.evaluate(t).unwrap_or(f64::NAN);
                            let got = f2.evaluate(t * sx).unwrap_or(f64::NAN);
                            rep.property(
                                "FloaterHormann::evaluate",
                                "power-of-two scaling is bit exact",
                                got == base * sy,
                                || format!("{nm} 2^{a} 2^{b} t={t:e}: {got:e} vs {:e}", base * sy),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{nm} scaled: {e}")),
                }
            }
        }
    }
    rep.print_and_assert("Floater-Hormann interpolation");
}

#[test]
fn floater_hormann_input_validation_and_properties() {
    let mut rep = Report::default();
    let x = Array1::from_vec(vec![0.0, 1.0, 2.5, 3.0, 4.2]);
    let y = Array1::from_vec(vec![1.0, -1.0, 0.5, 2.0, 0.0]);
    let ok = |xv: &Array1<f64>, yv: &Array1<f64>, d: usize| {
        FloaterHormann::new(&xv.view(), &yv.view(), d).is_ok()
    };
    rep.property(
        "FloaterHormann::new",
        "valid input",
        ok(&x, &y, 0) && ok(&x, &y, 4),
        || "valid".into(),
    );
    rep.property(
        "FloaterHormann::new",
        "d >= n is an error",
        !ok(&x, &y, 5),
        || "d = n".into(),
    );
    rep.property(
        "FloaterHormann::new",
        "length mismatch is an error",
        !ok(&x, &Array1::from_vec(vec![1.0, 2.0]), 1),
        || "mismatch".into(),
    );
    rep.property(
        "FloaterHormann::new",
        "unsorted / repeated x are errors",
        !ok(
            &Array1::from_vec(vec![0.0, 2.0, 1.0]),
            &Array1::from_vec(vec![0.0, 1.0, 2.0]),
            1,
        ) && !ok(
            &Array1::from_vec(vec![0.0, 1.0, 1.0]),
            &Array1::from_vec(vec![0.0, 1.0, 2.0]),
            1,
        ),
        || "unsorted".into(),
    );
    rep.property(
        "FloaterHormann::new",
        "NaN / infinite x or y are errors",
        !ok(
            &Array1::from_vec(vec![0.0, f64::NAN, 2.0]),
            &Array1::from_vec(vec![0.0, 1.0, 2.0]),
            1,
        ) && !ok(
            &Array1::from_vec(vec![0.0, 1.0, f64::INFINITY]),
            &Array1::from_vec(vec![0.0, 1.0, 2.0]),
            1,
        ) && !ok(
            &Array1::from_vec(vec![0.0, 1.0, 2.0]),
            &Array1::from_vec(vec![0.0, f64::NAN, 2.0]),
            1,
        ),
        || "non-finite".into(),
    );
    rep.property(
        "FloaterHormann::new",
        "empty input is an error",
        !ok(&Array1::zeros(0), &Array1::zeros(0), 0),
        || "empty".into(),
    );
    // d = n - 1 is polynomial interpolation: reproduces a polynomial of degree n - 1 (exactly up to
    // the conditioning of the data: cubic on 5 nodes)
    let poly = |t: f64| 0.5 - 1.5 * t + 0.25 * t * t + 0.125 * t * t * t;
    let yp = x.mapv(poly);
    if let Ok(fh) = FloaterHormann::new(&x.view(), &yp.view(), 4) {
        for k in 0..30 {
            let t = -1.0 + 0.2 * f64::from(k);
            rep.check(
                "FloaterHormann (d = n - 1)",
                "reproduces polynomials",
                fh.evaluate(t).unwrap_or(f64::NAN),
                poly(t),
                1e-12 * (1.0 + poly(t).abs()) * 10.0,
                format!("t={t}"),
            );
        }
    }
    // the constructors
    rep.property(
        "make_floater_hormann",
        "is FloaterHormann::new",
        matches!(make_floater_hormann(&x.view(), &y.view(), 2), Ok(f) if f.order() == 2),
        || "make".into(),
    );
    rep.print_and_assert("Floater-Hormann validation");
}

#[test]
fn auto_select_order_minimises_leave_one_out_error() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "loocv", 4) {
        let nm = name(case);
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let errs = floats(case, "errs");
        let n = x.len();
        let best = errs.iter().copied().fold(f64::INFINITY, f64::min);
        let first_min = errs.iter().position(|&e| e == best).unwrap_or(0);
        let gap = errs
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != first_min)
            .map(|(_, e)| *e)
            .fold(f64::INFINITY, f64::min);
        match auto_select_order(&x.view(), &y.view(), None) {
            Ok(d) => {
                rep.property(
                    "auto_select_order",
                    "chosen order within a near tie of the minimum",
                    d < errs.len() && errs[d] <= best * (1.0 + 1e-6),
                    || {
                        format!(
                            "{nm}: chose d = {d} (loocv {:e}), minimum {best:e} at {first_min}",
                            errs.get(d).copied().unwrap_or(f64::NAN)
                        )
                    },
                );
                if gap > best * (1.0 + 1e-6) {
                    rep.property(
                        "auto_select_order",
                        "unique minimum is found",
                        d == first_min,
                        || format!("{nm}: chose {d}, minimum at {first_min}"),
                    );
                }
                match make_floater_hormann_auto(&x.view(), &y.view()) {
                    Ok(f) => rep.property(
                        "make_floater_hormann_auto",
                        "uses the selected order",
                        f.order() == d,
                        || nm.clone(),
                    ),
                    Err(e) => rep.fail(format!("{nm}: make_floater_hormann_auto: {e}")),
                }
            }
            Err(e) => rep.fail(format!("{nm}: auto_select_order: {e}")),
        }
        // restricted search
        for cap in [0usize, 1, 2, 5] {
            let cap = cap.min(n - 1);
            let best_cap = errs[..=cap].iter().copied().fold(f64::INFINITY, f64::min);
            match auto_select_order(&x.view(), &y.view(), Some(cap)) {
                Ok(d) => rep.property(
                    "auto_select_order",
                    "restricted search respects max_d and the minimum",
                    d <= cap && errs[d] <= best_cap * (1.0 + 1e-6),
                    || format!("{nm}: cap {cap}, chose {d}"),
                ),
                Err(e) => rep.fail(format!("{nm}: cap {cap}: {e}")),
            }
        }
    }
    rep.property(
        "auto_select_order",
        "fewer than two points gives 0",
        matches!(
            auto_select_order(
                &Array1::from_vec(vec![1.0]).view(),
                &Array1::from_vec(vec![2.0]).view(),
                None
            ),
            Ok(0)
        ),
        || "n = 1".into(),
    );
    let _ = float;
    rep.print_and_assert("auto_select_order");
}
