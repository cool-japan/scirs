//! Reference test of every `CubicSpline` boundary condition against SciPy 1.17.0
//! (`scipy.interpolate.CubicSpline`).
//!
//! The data file is produced by
//! `scripts/reference_values/gen_interpolate_cubic_spline.py`; see that script for
//! the exact SciPy call used for each boundary condition.  Every public
//! constructor that builds a given boundary condition is checked against the same
//! reference: values, first/second/third derivatives on a dense grid (interior
//! points and exactly at the knots, where SciPy uses the interval to the right of
//! the knot), the antiderivative (zero at `x[0]`, as in SciPy) and definite
//! integrals over sub-ranges, including ranges spanning knots and reversed limits.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::spline::{
    cubic_spline_parabolic_runout, cubic_spline_scipy, cubic_spline_second_derivative,
    interp1d_scipy, make_interp_spline, CubicSpline, SplineBoundaryCondition,
};
use scirs2_interpolate::traits::{Interpolator, SplineInterpolator};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/cubic_spline_reference.json");

// Requested tolerances were 1e-12 (values, integrals) and 1e-10 (derivatives);
// tightened to what the implementation achieves with margin (observed worst:
// values 6.2e-14, d1 4.5e-13, d2 2.4e-12, d3 2.3e-11, integrals 2.9e-15).
const TOL_VALUE: f64 = 2e-13;
const TOL_DERIV: [f64; 3] = [1e-11, 1e-11, 1e-10];
const TOL_INTEGRAL: f64 = 1e-14;

/// Minimum number of rows each section of the reference file must contain.  A missing
/// section (renamed key, regenerated file with a different layout) or a truncated one
/// must fail the test, never silently skip the checks that depend on it.
const MIN_CASES: usize = 165;
const MIN_ERROR_CASES: usize = 3;
const MIN_EXTRAPOLATION_ROWS: usize = 3;

/// The array stored under `key`, which must exist and hold at least `min_rows` rows.
fn required_section<'a>(data: &'a Value, key: &str, min_rows: usize) -> &'a Vec<Value> {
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

type Built = Result<CubicSpline<f64>, String>;

fn floats(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| e.as_f64().unwrap_or_else(|| panic!("non-number in {key}")))
        .collect()
}

/// All public constructors that should produce the given boundary condition.
fn constructors(bc: &str, x: &Array1<f64>, y: &Array1<f64>, bcv: &[f64]) -> Vec<(String, Built)> {
    let xv = x.view();
    let yv = y.view();
    let s =
        |r: scirs2_interpolate::InterpolateResult<CubicSpline<f64>>| r.map_err(|e| e.to_string());
    let mut out: Vec<(String, Built)> = Vec::new();
    match bc {
        "natural" => {
            out.push(("CubicSpline::new".into(), s(CubicSpline::new(&xv, &yv))));
            out.push((
                "with_boundary_condition(Natural)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::Natural,
                )),
            ));
            out.push((
                "builder(Natural)".into(),
                s(CubicSpline::builder()
                    .x(x.clone())
                    .y(y.clone())
                    .boundary_condition(SplineBoundaryCondition::Natural)
                    .build()),
            ));
            out.push((
                "cubic_spline_scipy(natural)".into(),
                s(cubic_spline_scipy(&xv, &yv, "natural", None, false)),
            ));
            out.push((
                "make_interp_spline(natural)".into(),
                s(make_interp_spline(&xv, &yv, "natural", None)),
            ));
            out.push((
                "cubic_spline_second_derivative(0,0)".into(),
                s(cubic_spline_second_derivative(&xv, &yv, 0.0, 0.0)),
            ));
        }
        "not-a-knot" => {
            out.push((
                "CubicSpline::new_not_a_knot".into(),
                s(CubicSpline::new_not_a_knot(&xv, &yv)),
            ));
            out.push((
                "with_boundary_condition(NotAKnot)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::NotAKnot,
                )),
            ));
            out.push((
                "cubic_spline_scipy(not-a-knot)".into(),
                s(cubic_spline_scipy(&xv, &yv, "not-a-knot", None, false)),
            ));
            out.push((
                "make_interp_spline(not-a-knot)".into(),
                s(make_interp_spline(&xv, &yv, "not-a-knot", None)),
            ));
        }
        "clamped" => {
            out.push((
                "with_boundary_condition(Clamped)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::Clamped(bcv[0], bcv[1]),
                )),
            ));
            out.push((
                "cubic_spline_scipy(clamped, Some)".into(),
                s(cubic_spline_scipy(
                    &xv,
                    &yv,
                    "clamped",
                    Some((bcv[0], bcv[1])),
                    false,
                )),
            ));
            let params = Array1::from_vec(vec![bcv[0], bcv[1]]);
            out.push((
                "make_interp_spline(clamped, Some)".into(),
                s(make_interp_spline(
                    &xv,
                    &yv,
                    "clamped",
                    Some(&params.view()),
                )),
            ));
        }
        "clamped-zero" => {
            out.push((
                "with_boundary_condition(Clamped(0,0))".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::Clamped(0.0, 0.0),
                )),
            ));
            out.push((
                "cubic_spline_scipy(clamped, None)".into(),
                s(cubic_spline_scipy(&xv, &yv, "clamped", None, false)),
            ));
            out.push((
                "make_interp_spline(clamped, None)".into(),
                s(make_interp_spline(&xv, &yv, "clamped", None)),
            ));
        }
        "second-derivative" => {
            out.push((
                "with_boundary_condition(SecondDerivative)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::SecondDerivative(bcv[0], bcv[1]),
                )),
            ));
            out.push((
                "cubic_spline_second_derivative".into(),
                s(cubic_spline_second_derivative(&xv, &yv, bcv[0], bcv[1])),
            ));
        }
        "periodic" => {
            out.push((
                "with_boundary_condition(Periodic)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::Periodic,
                )),
            ));
            out.push((
                "cubic_spline_scipy(periodic)".into(),
                s(cubic_spline_scipy(&xv, &yv, "periodic", None, false)),
            ));
            out.push((
                "make_interp_spline(periodic)".into(),
                s(make_interp_spline(&xv, &yv, "periodic", None)),
            ));
        }
        "parabolic-runout" => {
            out.push((
                "with_boundary_condition(ParabolicRunout)".into(),
                s(CubicSpline::with_boundary_condition(
                    &xv,
                    &yv,
                    SplineBoundaryCondition::ParabolicRunout,
                )),
            ));
            out.push((
                "cubic_spline_parabolic_runout".into(),
                s(cubic_spline_parabolic_runout(&xv, &yv)),
            ));
        }
        other => panic!("unknown bc {other}"),
    }
    out
}

/// Worst error for one (bc, quantity) bucket.
#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_scaled: f64,
    worst_abs: f64,
    worst_where: String,
}

impl Worst {
    fn record(&mut self, got: f64, want: f64, tol: f64, location: impl FnOnce() -> String) {
        self.checked += 1;
        let abs = (got - want).abs();
        let scaled = if got.is_finite() {
            abs / want.abs().max(1.0)
        } else {
            f64::INFINITY
        };
        if scaled > tol || !got.is_finite() {
            self.failed += 1;
        }
        if scaled > self.worst_scaled || (!got.is_finite() && self.worst_scaled.is_finite()) {
            self.worst_scaled = scaled;
            self.worst_abs = abs;
            self.worst_where = format!("{} got={got:e} want={want:e}", location());
        }
    }
}

#[derive(Default)]
struct Report {
    buckets: BTreeMap<(String, String), Worst>,
    build_failures: Vec<String>,
    other_failures: Vec<String>,
}

impl Report {
    fn bucket(&mut self, bc: &str, q: &str) -> &mut Worst {
        self.buckets
            .entry((bc.to_string(), q.to_string()))
            .or_default()
    }
}

fn check_case(case: &Value, report: &mut Report) {
    let name = case["name"].as_str().unwrap_or("?").to_string();
    let bc = case["bc"].as_str().unwrap_or("?").to_string();
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let bcv = if case.get("bc_values").is_some() {
        floats(case, "bc_values")
    } else {
        vec![]
    };
    let grid = floats(case, "grid");
    let want_value = floats(case, "value");
    let want_d = [floats(case, "d1"), floats(case, "d2"), floats(case, "d3")];
    let want_anti = floats(case, "antiderivative");
    let integrals = case
        .get("integrals")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("case {name} lacks the \"integrals\" rows"));
    assert!(!integrals.is_empty(), "case {name} has no integral rows");

    for (ctor, built) in constructors(&bc, &x, &y, &bcv) {
        let spline = match built {
            Ok(s) => s,
            Err(e) => {
                report.build_failures.push(format!("{name} [{ctor}]: {e}"));
                report.bucket(&bc, "construct").failed += 1;
                continue;
            }
        };
        report.bucket(&bc, "construct").checked += 1;

        for (i, &g) in grid.iter().enumerate() {
            let loc = || format!("{name} [{ctor}] x={g:e}");
            match spline.evaluate(g) {
                Ok(v) => report
                    .bucket(&bc, "value")
                    .record(v, want_value[i], TOL_VALUE, loc),
                Err(e) => report
                    .other_failures
                    .push(format!("{} evaluate: {e}", loc())),
            }
            for (k, want) in want_d.iter().enumerate() {
                let q = ["d1", "d2", "d3"][k];
                match spline.derivative_n(g, k + 1) {
                    Ok(v) => report.bucket(&bc, q).record(v, want[i], TOL_DERIV[k], loc),
                    Err(e) => report.other_failures.push(format!("{} {q}: {e}", loc())),
                }
            }
        }

        // Antiderivative through the generic trait interface.
        match SplineInterpolator::antiderivative(&spline) {
            Ok(anti) => {
                let pts = Array2::from_shape_vec((grid.len(), 1), grid.clone())
                    .unwrap_or_else(|_| panic!("grid shape"));
                match Interpolator::evaluate(&*anti, &pts.view()) {
                    Ok(vals) => {
                        for (i, &v) in vals.iter().enumerate() {
                            let g = grid[i];
                            report.bucket(&bc, "antiderivative").record(
                                v,
                                want_anti[i],
                                TOL_INTEGRAL,
                                || format!("{name} [{ctor}] x={g:e}"),
                            );
                        }
                    }
                    Err(e) => report
                        .other_failures
                        .push(format!("{name} [{ctor}] antiderivative eval: {e}")),
                }
            }
            Err(e) => report
                .other_failures
                .push(format!("{name} [{ctor}] antiderivative: {e}")),
        }

        for item in &integrals {
            check_integral(item, &spline, &name, &ctor, &bc, report);
        }
    }

    // interp1d(kind='cubic') in SciPy is the not-a-knot spline (n >= 4).
    if bc == "not-a-knot" && x.len() >= 4 {
        match interp1d_scipy(&x.view(), &y.view(), "cubic", true, None) {
            Ok(f) => {
                let g = Array1::from_vec(grid.clone());
                match f(&g.view()) {
                    Ok(vals) => {
                        for (i, &v) in vals.iter().enumerate() {
                            let gi = grid[i];
                            report.bucket(&bc, "interp1d value").record(
                                v,
                                want_value[i],
                                TOL_VALUE,
                                || format!("{name} [interp1d_scipy] x={gi:e}"),
                            );
                        }
                    }
                    Err(e) => report
                        .other_failures
                        .push(format!("{name} [interp1d_scipy]: {e}")),
                }
            }
            Err(e) => report
                .other_failures
                .push(format!("{name} [interp1d_scipy]: {e}")),
        }
    }
}

fn check_integral(
    item: &Value,
    spline: &CubicSpline<f64>,
    name: &str,
    ctor: &str,
    bc: &str,
    report: &mut Report,
) {
    let a = item[0].as_f64().unwrap_or(f64::NAN);
    let b = item[1].as_f64().unwrap_or(f64::NAN);
    let want = item[2].as_f64().unwrap_or(f64::NAN);
    match spline.integrate(a, b) {
        Ok(v) => report
            .bucket(bc, "integral")
            .record(v, want, TOL_INTEGRAL, || {
                format!("{name} [{ctor}] [{a:e}, {b:e}]")
            }),
        Err(e) => report
            .other_failures
            .push(format!("{name} [{ctor}] integrate({a:e},{b:e}): {e}")),
    }
}

#[test]
fn cubic_spline_matches_scipy_reference() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));

    let mut report = Report::default();
    let cases = required_section(&data, "cases", MIN_CASES);
    for case in cases {
        check_case(case, &mut report);
    }

    // Periodic data whose ends differ by more than SciPy's tolerance must be rejected.
    for case in required_section(&data, "error_cases", MIN_ERROR_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        for (ctor, built) in constructors("periodic", &x, &y, &[]) {
            if built.is_ok() {
                report.other_failures.push(format!(
                    "{name} [{ctor}]: accepted, SciPy raises ValueError"
                ));
            }
        }
    }

    // Extrapolation: the crate documents OutOfBounds; SciPy extrapolates.  Record it.
    for ex in required_section(&data, "extrapolation", MIN_EXTRAPOLATION_ROWS) {
        let bc = ex["bc"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(ex, "x"));
        let y = Array1::from_vec(floats(ex, "y"));
        let q = floats(ex, "query");
        let v = floats(ex, "value");
        for (ctor, built) in constructors(&bc, &x, &y, &[]) {
            if let Ok(s) = built {
                for (qi, vi) in q.iter().zip(v.iter()) {
                    let got = s.evaluate(*qi);
                    println!("extrapolation {bc} [{ctor}] x={qi}: scipy={vi:e} crate={got:?}");
                    if got.is_ok() {
                        report.other_failures.push(format!(
                            "extrapolation {bc} [{ctor}] x={qi}: expected documented OutOfBounds"
                        ));
                    }
                }
            }
        }
    }

    println!(
        "{:<18} {:<15} {:>8} {:>8} {:>12} {:>12}  worst at",
        "bc", "quantity", "checked", "failed", "worst_rel", "worst_abs"
    );
    let mut total_failed = 0usize;
    for ((bc, q), w) in &report.buckets {
        total_failed += w.failed;
        println!(
            "{:<18} {:<15} {:>8} {:>8} {:>12.3e} {:>12.3e}  {}",
            bc, q, w.checked, w.failed, w.worst_scaled, w.worst_abs, w.worst_where
        );
    }
    for f in report.build_failures.iter().take(40) {
        println!("BUILD FAILURE: {f}");
    }
    if report.build_failures.len() > 40 {
        println!(
            "... {} build failures in total",
            report.build_failures.len()
        );
    }
    for f in report.other_failures.iter().take(40) {
        println!("FAILURE: {f}");
    }
    if report.other_failures.len() > 40 {
        println!(
            "... {} other failures in total",
            report.other_failures.len()
        );
    }
    println!(
        "SUMMARY: {} mismatching checks, {} constructor failures, {} other failures",
        total_failed,
        report.build_failures.len(),
        report.other_failures.len()
    );
    assert!(
        total_failed == 0 && report.other_failures.is_empty(),
        "cubic spline deviates from SciPy 1.17.0 reference (see table above)"
    );
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "cases": [] });
    let _ = required_section(&data, "extrapolation", MIN_EXTRAPOLATION_ROWS);
}

#[test]
#[should_panic(expected = "expected at least")]
fn short_section_is_a_failure() {
    let data: Value = serde_json::json!({ "error_cases": [1, 2] });
    let _ = required_section(&data, "error_cases", MIN_ERROR_CASES);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = required_section(&data, "cases", MIN_CASES);
    let _ = required_section(&data, "error_cases", MIN_ERROR_CASES);
    let _ = required_section(&data, "extrapolation", MIN_EXTRAPOLATION_ROWS);
}
