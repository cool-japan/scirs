//! Reference test of `spline_calculus` on knot spans of 1e-150, 1e-100, 1e100 and 1e150
//! against mpmath (80 digits).
//!
//! The data (`calculus.extreme` of `data/scipy_parity_calculus_reference.json`, produced by
//! `scripts/reference_values/gen_interpolate_scipy_parity.py`) are clamped cubic splines
//! (`S'(x_0) = S'(x_n) = 0`) with knots `span * f_i`, `f = [0, .11, .35, .5, .83, 1]` and
//! `y = [1, 3, 2, 2.6, .4, 1.7]`; mpmath solves the same slope system as SciPy's `CubicSpline`
//! and gives the derivatives of order 0..3, the antiderivative, definite integrals and the
//! solutions of `S(x) = y`.  Checked routes: `spline_derivative(nu).evaluate`,
//! `PiecewisePolynomial::{derivative_n, antiderivative, integrate, find_roots}`,
//! `spline_antiderivative`, `spline_integral`, `spline_solve`.
//!
//! Results below 1e-280 are not compared (not representable); a derivative that exceeds the
//! floating-point range (the reference has an infinite value) must be reported as an error
//! by the evaluation.  `spline_derivative` itself succeeds: the piecewise polynomial keeps its
//! coefficients in a scaled form and only a value can be out of range.  (Until 2026-12-08
//! this test required `spline_derivative` to fail in that case; that made the derivative
//! unavailable also at the points where it is representable.)
//!
//! Tolerances (stated, not fitted): values `1e-12 * max(max|y|, |reference|)`, derivatives
//! `1e-10 * max|reference of that order|`, antiderivative and integrals `1e-11 * max|y| * span`,
//! roots `1e-10 * span`.  `find_roots` takes an absolute merge tolerance; the test passes 0
//! because any positive absolute value swallows distinct roots at span 1e-150.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
use scirs2_interpolate::spline_calculus::{
    spline_antiderivative, spline_derivative, spline_integral, spline_solve,
};
use scirs2_interpolate::traits::SplineInterpolator;
use scirs2_interpolate::InterpolateError;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_calculus_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_ROOT_EXTREME: f64 = 1e-10;
/// Reference values below this are not representable results of the scaled computation.
const UNREPRESENTABLE: f64 = 1e-280;

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

fn build(
    x: &[f64],
    y: &[f64],
    bc: SplineBoundaryCondition<f64>,
) -> Result<CubicSpline<f64>, String> {
    CubicSpline::with_boundary_condition(
        &Array1::from_vec(x.to_vec()).view(),
        &Array1::from_vec(y.to_vec()).view(),
        bc,
    )
    .map_err(|e| e.to_string())
}

fn roots_match(got: &[f64], want: &[f64], tol: f64) -> bool {
    let want: Vec<f64> = want.iter().copied().filter(|v| !v.is_nan()).collect();
    got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= tol)
}

#[test]
fn spline_calculus_at_extreme_knot_spans_matches_mpmath() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data["calculus"], "extreme", 4) {
        let name = text(case, "name").to_string();
        let span = float(case, "span");
        let x = floats(case, "x");
        let y = floats(case, "y");
        let q = floats(case, "q");
        let ymax = max_abs(&y);
        let spline = match build(&x, &y, SplineBoundaryCondition::Clamped(0.0, 0.0)) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: CubicSpline construction failed: {e}"));
                continue;
            }
        };
        for d in section(case, "derivative", 4) {
            let nu = d["nu"].as_u64().unwrap_or(0) as usize;
            let want: Vec<f64> = d["value"]
                .as_array()
                .unwrap_or(&Vec::new())
                .iter()
                .map(num)
                .collect();
            let scale_nu = max_abs(&want).max(if nu == 0 { ymax } else { 0.0 });
            let rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
            let derived = spline_derivative(&spline, nu);
            let pp = match derived {
                Ok(p) => p,
                Err(e) => {
                    rep.fail(format!("{name}: spline_derivative({nu}): {e}"));
                    continue;
                }
            };
            for (i, &xi) in q.iter().enumerate() {
                if want[i].is_infinite() {
                    // the true derivative exceeds the floating-point range: the evaluation
                    // reports it, never a number
                    rep.expect(
                        "spline_derivative(nu)",
                        "unrepresentable derivative is reported",
                        matches!(pp.evaluate(xi), Err(InterpolateError::Overflow { .. })),
                        format!("{name} nu={nu} x={xi:e}"),
                    );
                    continue;
                }
                if want[i].abs() < UNREPRESENTABLE && scale_nu < UNREPRESENTABLE {
                    continue;
                }
                let loc = format!("{name} nu={nu} x={xi:e}");
                match pp.evaluate(xi) {
                    Ok(v) => rep.check(
                        "spline_derivative(nu).evaluate",
                        "value",
                        v,
                        want[i],
                        rel * scale_nu.max(want[i].abs()),
                        loc,
                    ),
                    Err(e) => rep.fail(format!("{loc}: {e}")),
                }
            }
        }
        let want_anti: Vec<f64> = case["antiderivative"]
            .as_array()
            .unwrap_or(&Vec::new())
            .iter()
            .map(num)
            .collect();
        match spline_antiderivative(&spline) {
            Ok(p) => {
                for (i, &xi) in q.iter().enumerate() {
                    if want_anti[i].abs() < UNREPRESENTABLE {
                        continue;
                    }
                    match p.evaluate(xi) {
                        Ok(v) => rep.check(
                            "spline_antiderivative.evaluate",
                            "value",
                            v,
                            want_anti[i],
                            1e-11 * ymax * span,
                            format!("{name} x={xi:e}"),
                        ),
                        Err(e) => {
                            rep.fail(format!("{name}: antiderivative evaluate x={xi:e}: {e}"))
                        }
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: spline_antiderivative: {e}")),
        }
        for row in section(case, "integrals", 1) {
            let (a, b) = (num(&row[0]), num(&row[1]));
            let want = num(&row[2]);
            if want.abs() < UNREPRESENTABLE && a != b {
                continue;
            }
            match spline_integral(&spline, a, b) {
                Ok(v) => rep.check(
                    "spline_integral",
                    "integral",
                    v,
                    want,
                    1e-11 * ymax * span,
                    format!("{name} [{a:e}, {b:e}]"),
                ),
                Err(e) => rep.fail(format!("{name}: spline_integral({a:e}, {b:e}): {e}")),
            }
        }
        for s in section(case, "solve", 1) {
            let yv = float(s, "y");
            let want: Vec<f64> = s["roots"]
                .as_array()
                .unwrap_or(&Vec::new())
                .iter()
                .map(num)
                .collect();
            match spline_solve(&spline, yv) {
                Ok(r) => rep.expect(
                    "spline_solve",
                    "roots",
                    roots_match(&r, &want, TOL_ROOT_EXTREME * span),
                    format!("{name} y={yv:e}: got {r:?} want {want:?}"),
                ),
                Err(e) => rep.fail(format!("{name}: spline_solve({yv:e}): {e}")),
            }
        }

        // the same quantities through `PiecewisePolynomial` itself: derivative_n, integrate,
        // antiderivative, find_roots
        let Ok(base) = spline_derivative(&spline, 0) else {
            rep.fail(format!("{name}: spline_derivative(0) failed"));
            continue;
        };
        for d in section(case, "derivative", 4) {
            let nu = d["nu"].as_u64().unwrap_or(0) as usize;
            let want: Vec<f64> = d["value"]
                .as_array()
                .unwrap_or(&Vec::new())
                .iter()
                .map(num)
                .collect();
            let scale_nu = max_abs(&want).max(if nu == 0 { ymax } else { 0.0 });
            let rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
            for (i, &xi) in q.iter().enumerate() {
                let loc = format!("{name} nu={nu} x={xi:e}");
                if want[i].is_infinite() {
                    rep.expect(
                        "PiecewisePolynomial::derivative_n",
                        "unrepresentable derivative is reported",
                        base.derivative_n(xi, nu).is_err(),
                        loc,
                    );
                } else if want[i].abs() >= UNREPRESENTABLE || scale_nu >= UNREPRESENTABLE {
                    match base.derivative_n(xi, nu) {
                        Ok(v) => rep.check(
                            "PiecewisePolynomial::derivative_n",
                            "value",
                            v,
                            want[i],
                            rel * scale_nu.max(want[i].abs()),
                            loc,
                        ),
                        Err(e) => rep.fail(format!("{loc}: {e}")),
                    }
                }
            }
        }
        match base.antiderivative() {
            Ok(anti) => {
                for (i, &xi) in q.iter().enumerate() {
                    if want_anti[i].abs() < UNREPRESENTABLE {
                        continue;
                    }
                    match anti.evaluate(xi) {
                        Ok(v) => rep.check(
                            "PiecewisePolynomial::antiderivative",
                            "value",
                            v,
                            want_anti[i],
                            1e-11 * ymax * span,
                            format!("{name} x={xi:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name}: antiderivative evaluate: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: antiderivative: {e}")),
        }
        for row in section(case, "integrals", 1) {
            let (a, b) = (num(&row[0]), num(&row[1]));
            let want = num(&row[2]);
            if want.abs() < UNREPRESENTABLE && a != b {
                continue;
            }
            match base.integrate(a, b) {
                Ok(v) => rep.check(
                    "PiecewisePolynomial::integrate",
                    "integral",
                    v,
                    want,
                    1e-11 * ymax * span,
                    format!("{name} [{a:e}, {b:e}]"),
                ),
                Err(e) => rep.fail(format!("{name}: integrate({a:e}, {b:e}): {e}")),
            }
        }
        for s in section(case, "solve", 1) {
            let yv = float(s, "y");
            let want: Vec<f64> = s["roots"]
                .as_array()
                .unwrap_or(&Vec::new())
                .iter()
                .map(num)
                .collect();
            // the target is a level of the spline: roots of `spline - y`, found as the zeros of the
            // shifted pieces; `find_roots` searches zeros of the spline itself, so shift the data
            let shifted_y: Vec<f64> = y.iter().map(|v| v - yv).collect();
            if let Ok(shifted) = build(&x, &shifted_y, SplineBoundaryCondition::Clamped(0.0, 0.0)) {
                if let Ok(pp) = spline_derivative(&shifted, 0) {
                    // an absolute merge tolerance would swallow roots 1e-150 apart: use 0
                    match SplineInterpolator::find_roots(&pp, &[(x[0], x[x.len() - 1])], 0.0) {
                        Ok(r) => rep.expect(
                            "PiecewisePolynomial::find_roots",
                            "roots",
                            roots_match(&r, &want, TOL_ROOT_EXTREME * span),
                            format!("{name} y={yv:e}: got {r:?} want {want:?}"),
                        ),
                        Err(e) => rep.fail(format!("{name}: find_roots: {e}")),
                    }
                }
            }
        }
    }
    rep.print_and_assert("spline_calculus (extreme scale)");
}

// ---------------------------------------------------------------------------
// helpers shared (by copy) with the other `*_reference.rs` files of this crate
// ---------------------------------------------------------------------------

/// The array stored under `key`, which must exist and hold at least `min_rows` rows.
/// A missing or truncated section must fail the test, never silently skip checks.
fn section<'a>(data: &'a Value, key: &str, min_rows: usize) -> &'a Vec<Value> {
    let rows = data
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("reference data lacks the section \"{key}\""));
    assert!(
        rows.len() >= min_rows,
        "reference section \"{key}\" has {} rows, expected at least {min_rows}",
        rows.len()
    );
    rows
}

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("number is not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {v}: {e}"))
}

fn floats(v: &Value, key: &str) -> Vec<f64> {
    v.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(num)
        .collect()
}

fn float(v: &Value, key: &str) -> f64 {
    num(v.get(key).unwrap_or_else(|| panic!("missing number {key}")))
}

fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string {key}"))
}

fn max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Worst error of one (route, quantity) bucket.
#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_ratio: f64,
    worst_abs: f64,
    worst_where: String,
}

impl Worst {
    /// Record one comparison; `tol` is an absolute tolerance.  A NaN reference must be
    /// matched by NaN, an infinite one by the same infinity.  Returns true on failure.
    fn record(&mut self, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) -> bool {
        self.checked += 1;
        let (abs, bad) = if want.is_nan() {
            (
                if got.is_nan() { 0.0 } else { f64::INFINITY },
                !got.is_nan(),
            )
        } else if want.is_infinite() {
            let same = got == want;
            (if same { 0.0 } else { f64::INFINITY }, !same)
        } else {
            let abs = if got.is_finite() {
                (got - want).abs()
            } else {
                f64::INFINITY
            };
            (abs, abs.is_nan() || abs > tol)
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else if abs == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if bad {
            self.failed += 1;
        }
        if ratio > self.worst_ratio || self.worst_where.is_empty() {
            self.worst_ratio = ratio;
            self.worst_abs = abs;
            self.worst_where = format!("{} got={got:e} want={want:e}", loc());
        }
        bad
    }
}

#[derive(Default)]
struct Report {
    buckets: BTreeMap<String, Worst>,
    failures: Vec<String>,
}

impl Report {
    /// Compare `got` with `want`; on failure remember a line.  `route` and
    /// `quantity` identify the bucket, `loc` the query.
    fn check(&mut self, route: &str, quantity: &str, got: f64, want: f64, tol: f64, loc: String) {
        let key = format!("{route} | {quantity}");
        let bucket = self.buckets.entry(key).or_default();
        if bucket.record(got, want, tol, || loc.clone()) {
            self.failures.push(format!(
                "{route} {quantity} {loc}: got={got:e} want={want:e} err={:.3e} tol={tol:.3e}",
                (got - want).abs()
            ));
        }
    }

    /// A check that holds or not (counts as one comparison in `route | quantity`).
    fn expect(&mut self, route: &str, quantity: &str, ok: bool, loc: String) {
        let got = if ok { 0.0 } else { 1.0 };
        self.check(route, quantity, got, 0.0, 0.0, loc);
    }

    fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<62} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<62} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let total: usize = self.buckets.values().map(|w| w.failed).sum();
        let checked: usize = self.buckets.values().map(|w| w.checked).sum();
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {checked} comparisons, {total} mismatching, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the SciPy reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
