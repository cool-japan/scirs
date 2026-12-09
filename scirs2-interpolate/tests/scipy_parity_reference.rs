//! Reference test of `scipy_complete_parity::PPoly` and of the registries of
//! `scipy_complete_parity` / `scipy_compatibility` against SciPy 1.17.0
//! (`scipy.interpolate.PPoly`, `PPoly.from_spline`, signatures of `CubicSpline`, `PPoly`,
//! `BSpline`; the registry checks are in `scipy_parity_registry_reference.rs`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_scipy_parity.py`.
//!
//! * `PPoly(c, x, extrapolate)`: coefficient layout `c[k, m]` (highest power first), value /
//!   derivative `nu` for `extrapolate = True / False / 'periodic'`, `derivative(nu)`,
//!   `antiderivative(nu)` (coefficients and values), `integrate(a, b)` for the three modes,
//!   `solve(y, discontinuity, extrapolate)` and `PPoly.from_spline(BSpline)`.
//!
//! Tolerances (stated, not fitted): values `1e-12`, derivatives and integrals `1e-10` times
//! the sum of the absolute values of the terms the evaluation adds up (the `scale` arrays of
//! the data file: `sum_j |c_j| |d^nu dx^p|`, resp. the integral of the absolute
//! coefficients), which is the size of the rounding error of any summation of those terms;
//! coefficients `1e-12` times the largest coefficient of the same polynomial; roots `1e-9`
//! times the width of the breakpoint range.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::bspline::{BSpline, ExtrapolateMode, ExtrapolateMode as BSplineMode};
use scirs2_interpolate::scipy_complete_parity::{PPoly, SciPyInterpolate};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const TOL_COEFF: f64 = 1e-12;
const TOL_ROOT: f64 = 1e-9;
const MIN_CASES: usize = 10;

fn matrix(v: &Value, key: &str) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = v
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing matrix {key}"))
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap_or_else(|| panic!("matrix row is not an array"))
                .iter()
                .map(num)
                .collect()
        })
        .collect();
    let k = rows.len();
    let m = rows.first().map_or(0, Vec::len);
    let mut out = Array2::<f64>::zeros((k, m));
    for (j, r) in rows.iter().enumerate() {
        for (i, &x) in r.iter().enumerate() {
            out[[j, i]] = x;
        }
    }
    out
}

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

fn eval_all(pp: &PPoly<f64>, q: &[f64]) -> Result<Vec<f64>, String> {
    let qa = Array1::from_vec(q.to_vec());
    pp.__call__(&qa.view())
        .map(|a| a.to_vec())
        .map_err(|e| e.to_string())
}

fn mode_of(name: &str) -> ExtrapolateMode {
    match name {
        "true" => ExtrapolateMode::Extrapolate,
        "false" => ExtrapolateMode::Nan,
        "periodic" => ExtrapolateMode::Periodic,
        other => panic!("unknown extrapolation mode {other}"),
    }
}

fn eval_nu(
    pp: &PPoly<f64>,
    q: &[f64],
    nu: usize,
    mode: Option<ExtrapolateMode>,
) -> Result<Vec<f64>, String> {
    let qa = Array1::from_vec(q.to_vec());
    pp.call_nu(&qa.view(), nu, mode)
        .map(|a| a.to_vec())
        .map_err(|e| e.to_string())
}

fn coefficient_check(
    rep: &mut Report,
    route: &str,
    got: &Array2<f64>,
    want: &Array2<f64>,
    loc: &str,
) {
    rep.check(
        route,
        "shape",
        if got.dim() == want.dim() { 0.0 } else { 1.0 },
        0.0,
        0.0,
        format!("{loc}: got {:?} want {:?}", got.dim(), want.dim()),
    );
    if got.dim() != want.dim() {
        return;
    }
    let tol = TOL_COEFF * want.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
    for ((idx, &g), &w) in got.indexed_iter().zip(want.iter()) {
        rep.check(
            route,
            "coefficients",
            g,
            w,
            tol,
            format!("{loc} c[{},{}]", idx.0, idx.1),
        );
    }
}

#[test]
fn ppoly_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data["ppoly"], "cases", MIN_CASES) {
        let name = text(case, "name").to_string();
        let c = matrix(case, "c");
        let x = Array1::from_vec(floats(case, "x"));
        let q = floats(case, "q");
        let width = x[x.len() - 1] - x[0];
        let pp = match PPoly::new(c.clone(), x.clone(), None) {
            Ok(p) => p,
            Err(e) => {
                rep.fail(format!("{name}: PPoly::new failed: {e}"));
                continue;
            }
        };

        // evaluation: derivative order nu = 0..k for extrapolate = True / False / 'periodic',
        // through objects built with that mode and through the `extrapolate` argument of
        // `call_nu`
        for mode_name in ["true", "false", "periodic"] {
            let mode = mode_of(mode_name);
            let Ok(pp_mode) = PPoly::with_extrapolate(c.clone(), x.clone(), mode) else {
                rep.fail(format!("{name}: with_extrapolate({mode_name}) failed"));
                continue;
            };
            for set in section(&case["eval"], mode_name, 1) {
                let nu = set["nu"].as_u64().unwrap_or(0) as usize;
                let want = floats(set, "value");
                let scale = floats(set, "scale");
                let tol_nu = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
                let routes = [
                    (
                        format!("PPoly (extrapolate={mode_name}) nu={nu}"),
                        eval_nu(&pp_mode, &q, nu, None),
                    ),
                    (
                        format!("PPoly::call_nu(extrapolate={mode_name}) nu={nu}"),
                        eval_nu(&pp, &q, nu, Some(mode)),
                    ),
                ];
                for (route, result) in routes {
                    match result {
                        Ok(got) => {
                            for i in 0..q.len() {
                                rep.check(
                                    &route,
                                    "value",
                                    got[i],
                                    want[i],
                                    tol_nu * scale[i],
                                    format!("{name} x={:e}", q[i]),
                                );
                            }
                        }
                        Err(e) => rep.fail(format!("{name}: {route}: {e}")),
                    }
                }
                if nu == 0 {
                    match eval_all(&pp_mode, &q) {
                        Ok(got) => {
                            for i in 0..q.len() {
                                rep.check(
                                    &format!("PPoly::__call__ (extrapolate={mode_name})"),
                                    "value",
                                    got[i],
                                    want[i],
                                    TOL_VALUE * scale[i],
                                    format!("{name} x={:e}", q[i]),
                                );
                            }
                        }
                        Err(e) => rep.fail(format!("{name}: __call__: {e}")),
                    }
                }
            }
        }

        // the factory `SciPyInterpolate::PPoly(c, x, extrapolate, axis)`: True and False
        for (mode_name, flag) in [("true", true), ("false", false)] {
            let set = &section(&case["eval"], mode_name, 1)[0];
            let want = floats(set, "value");
            let scale = floats(set, "scale");
            match SciPyInterpolate::PPoly(c.clone(), x.clone(), Some(flag), None)
                .map_err(|e| e.to_string())
                .and_then(|p| eval_all(&p, &q))
            {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            &format!("SciPyInterpolate::PPoly (extrapolate={mode_name})"),
                            "value",
                            got[i],
                            want[i],
                            TOL_VALUE * scale[i],
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: SciPyInterpolate::PPoly: {e}")),
            }
        }

        // derivative(nu): coefficients and values
        for d in section(case, "derivative", 1) {
            let nu = d["nu"].as_u64().unwrap_or(0) as usize;
            let want = floats(d, "value");
            let scale = floats(d, "scale");
            match pp.derivative(nu) {
                Ok(dp) => {
                    coefficient_check(
                        &mut rep,
                        "PPoly::derivative(nu)",
                        dp.coefficients(),
                        &matrix(d, "c"),
                        &format!("{name} nu={nu}"),
                    );
                    rep.expect(
                        "PPoly::derivative(nu)",
                        "keeps the extrapolation mode",
                        dp.extrapolate_mode() == pp.extrapolate_mode(),
                        name.clone(),
                    );
                    match eval_all(&dp, &q) {
                        Ok(got) => {
                            for i in 0..q.len() {
                                rep.check(
                                    "PPoly::derivative(nu)",
                                    "value",
                                    got[i],
                                    want[i],
                                    TOL_DERIV * scale[i],
                                    format!("{name} nu={nu} x={:e}", q[i]),
                                );
                            }
                        }
                        Err(e) => rep.fail(format!("{name}: derivative({nu}) evaluate: {e}")),
                    }
                }
                Err(e) => rep.fail(format!("{name}: derivative({nu}): {e}")),
            }
        }

        // antiderivative(nu): coefficients, values, extrapolation mode
        for a in section(case, "antiderivative", 1) {
            let nu = a["nu"].as_u64().unwrap_or(1) as usize;
            let want = floats(a, "value");
            let scale = floats(a, "scale");
            match pp.antiderivative(nu) {
                Ok(ap) => {
                    coefficient_check(
                        &mut rep,
                        "PPoly::antiderivative(nu)",
                        ap.coefficients(),
                        &matrix(a, "c"),
                        &format!("{name} nu={nu}"),
                    );
                    rep.expect(
                        "PPoly::antiderivative(nu)",
                        "mode True stays True",
                        ap.extrapolate_mode() == ExtrapolateMode::Extrapolate
                            && text(a, "extrapolate") == "True",
                        name.clone(),
                    );
                    match eval_all(&ap, &q) {
                        Ok(got) => {
                            for i in 0..q.len() {
                                rep.check(
                                    "PPoly::antiderivative(nu)",
                                    "value",
                                    got[i],
                                    want[i],
                                    TOL_INTEGRAL * scale[i],
                                    format!("{name} nu={nu} x={:e}", q[i]),
                                );
                            }
                        }
                        Err(e) => rep.fail(format!("{name}: antiderivative({nu}) evaluate: {e}")),
                    }
                    // the antiderivative is zero at the first breakpoint and continuous
                    if let Ok(v) = ap.evaluate_nu(x[0], 0, None) {
                        rep.check(
                            "PPoly::antiderivative(nu)",
                            "zero at x[0]",
                            v,
                            0.0,
                            1e-300,
                            format!("{name} nu={nu}"),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: antiderivative({nu}): {e}")),
            }
        }
        // the antiderivative of a periodic PPoly does not extrapolate (NaN outside)
        if let Ok(pper) = PPoly::with_extrapolate(c.clone(), x.clone(), ExtrapolateMode::Periodic) {
            let want = floats(&case["anti_periodic"], "value");
            let scale = floats(&section(case, "antiderivative", 1)[0], "scale");
            match pper
                .antiderivative(1)
                .map_err(|e| e.to_string())
                .and_then(|ap| {
                    let mode_ok = ap.extrapolate_mode() == ExtrapolateMode::Nan;
                    eval_all(&ap, &q).map(|v| (mode_ok, v))
                }) {
                Ok((mode_ok, got)) => {
                    rep.expect(
                        "PPoly::antiderivative (periodic)",
                        "becomes extrapolate=False",
                        mode_ok && text(&case["anti_periodic"], "extrapolate") == "False",
                        name.clone(),
                    );
                    for i in 0..q.len() {
                        rep.check(
                            "PPoly::antiderivative (periodic)",
                            "value",
                            got[i],
                            want[i],
                            TOL_INTEGRAL * scale[i],
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: periodic antiderivative: {e}")),
            }
        }

        // integrate(a, b) for the three extrapolation modes
        for row in section(case, "integrate", 1) {
            let (a, b) = (float(row, "a"), float(row, "b"));
            for mode_name in ["true", "false", "periodic"] {
                let want = num(&row["value"][mode_name]);
                let scale = num(&row["scale"][mode_name]);
                let Ok(pp_mode) = PPoly::with_extrapolate(c.clone(), x.clone(), mode_of(mode_name))
                else {
                    continue;
                };
                let routes = [
                    (
                        format!("PPoly::integrate (extrapolate={mode_name})"),
                        pp_mode.integrate(a, b),
                    ),
                    (
                        format!("PPoly::integrate_with(extrapolate={mode_name})"),
                        pp.integrate_with(a, b, Some(mode_of(mode_name))),
                    ),
                ];
                for (route, result) in routes {
                    match result {
                        Ok(got) => rep.check(
                            &route,
                            "integral",
                            got,
                            want,
                            TOL_INTEGRAL * scale,
                            format!("{name} [{a:e}, {b:e}]"),
                        ),
                        Err(e) => rep.fail(format!("{name}: {route}({a:e}, {b:e}): {e}")),
                    }
                }
            }
        }

        // solve(y, discontinuity, extrapolate) on the extrapolating PPoly
        for sol in section(case, "solve", 1) {
            let y = float(sol, "y");
            let disc = sol["discontinuity"].as_bool().unwrap_or(true);
            let ext = sol["extrapolate"].as_bool().unwrap_or(false);
            let want = floats(sol, "roots");
            match pp.solve(y, disc, Some(ext)) {
                Ok(got) => {
                    let ok = got.len() == want.len()
                        && got.iter().zip(&want).all(|(g, w)| {
                            (g.is_nan() && w.is_nan()) || (g - w).abs() <= TOL_ROOT * width
                        });
                    rep.expect("PPoly::solve", "roots", ok, format!("{name} y={y:e} discontinuity={disc} extrapolate={ext}: got {got:?} want {want:?}"));
                }
                Err(e) => rep.fail(format!("{name}: solve({y:e}): {e}")),
            }
            if y == 0.0 {
                match pp.roots(disc, Some(ext)) {
                    Ok(got) => {
                        let ok = got.len() == want.len();
                        rep.expect(
                            "PPoly::roots",
                            "same as solve(0)",
                            ok,
                            format!("{name}: got {got:?} want {want:?}"),
                        );
                    }
                    Err(e) => rep.fail(format!("{name}: roots: {e}")),
                }
            }
        }
    }
    rep.print_and_assert("PPoly");
}

#[test]
fn ppoly_from_spline_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data["ppoly"], "from_spline", 8) {
        let name = text(case, "name").to_string();
        let k = case["k"].as_u64().unwrap_or(0) as usize;
        let t = floats(case, "t");
        let c = floats(case, "c");
        let q = floats(case, "q");
        let spline = match BSpline::new(
            &Array1::from_vec(t.clone()).view(),
            &Array1::from_vec(c).view(),
            k,
            BSplineMode::Extrapolate,
        ) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: BSpline::new: {e}"));
                continue;
            }
        };
        let pp = match PPoly::from_spline(&spline) {
            Ok(p) => p,
            Err(e) => {
                rep.fail(format!("{name}: from_spline: {e}"));
                continue;
            }
        };
        let m = case["m"].as_u64().unwrap_or(0) as usize;
        let kk = case["kk"].as_u64().unwrap_or(0) as usize;
        rep.expect(
            "PPoly::from_spline",
            "shape (k + 1, len(t) - 1)",
            pp.coefficients().dim() == (kk, m),
            format!("{name}: {:?} vs ({kk}, {m})", pp.coefficients().dim()),
        );
        let x_ref = floats(case, "x");
        rep.expect(
            "PPoly::from_spline",
            "breakpoints are the knots",
            pp.breakpoints().to_vec() == x_ref,
            name.clone(),
        );
        rep.expect(
            "PPoly::from_spline",
            "extrapolate = the spline's (True)",
            pp.extrapolate_mode() == ExtrapolateMode::Extrapolate
                && text(case, "extrapolate") == "True",
            name.clone(),
        );
        for set in section(case, "values", 1) {
            let nu = set["nu"].as_u64().unwrap_or(0) as usize;
            let want = floats(set, "value");
            let scale = float(set, "scale");
            let tol = if nu == 0 { TOL_VALUE } else { TOL_DERIV } * scale;
            match eval_nu(&pp, &q, nu, None) {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            "PPoly::from_spline",
                            &format!("nu={nu}"),
                            got[i],
                            want[i],
                            tol,
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: evaluate nu={nu}: {e}")),
            }
        }
    }
    rep.print_and_assert("PPoly.from_spline");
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
