//! Reference test of `scipy_complete_parity::SciPyBSpline` and `SciPyCubicSpline` against SciPy
//! 1.17.0 (`scipy.interpolate.BSpline`, `scipy.interpolate.CubicSpline`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_scipy_parity.py`.
//!
//! * `BSpline(t, c, k, extrapolate)` for clamped, repeated-knot and unclamped knot vectors,
//!   k = 1..5: values inside and outside the base interval `[t[k], t[n]]` for
//!   `extrapolate = True / False / 'periodic'`, `derivative(nu)`, `antiderivative(nu)`
//!   (SciPy's antiderivative vanishes at `t[0]`), `integrate(a, b)`.  Where SciPy raises
//!   `ValueError` (derivative order above the degree) the Rust object returns the
//!   mathematical zero spline; the reference uses the order up to the degree only.
//! * `CubicSpline(x, y, bc_type, extrapolate)` for natural, not-a-knot, clamped, periodic and
//!   second-derivative boundary conditions: values and derivatives 0..4 inside and outside the
//!   data range (`True` continues the end cubics, `False` gives NaN, `'periodic'` wraps),
//!   `integrate`, `antiderivative(nu)`, `solve` (a double root at a zero-slope end node: SciPy
//!   reports a pair of roots, this crate one root, compared by the rule stated in the test).
//! * the factories `SciPyInterpolate::{CubicSpline, BSpline, PPoly}`.
//!
//! Tolerances (stated, not fitted): values `1e-12 * max(scale, |SciPy value|)` with
//! `scale = max|c|` (BSpline) resp. `max|y|` (CubicSpline); derivatives, antiderivatives and
//! integrals `1e-10 * max(scale * length, |SciPy value|)`; roots `1e-9 * (x[n] - x[0])`.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::bspline::ExtrapolateMode;
use scirs2_interpolate::scipy_complete_parity::{
    SciPyBSpline, SciPyBoundaryCondition, SciPyCubicSpline, SciPyInterpolate,
};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_wrappers_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const TOL_ROOT: f64 = 1e-9;
const MIN_CASES: usize = 10;

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

fn arr(v: &[f64]) -> Array1<f64> {
    Array1::from_vec(v.to_vec())
}

fn bspline_mode(mode: &str) -> ExtrapolateMode {
    match mode {
        "true" => ExtrapolateMode::Extrapolate,
        "false" => ExtrapolateMode::Nan,
        "periodic" => ExtrapolateMode::Periodic,
        other => panic!("unknown mode {other}"),
    }
}

/// `BSpline(t, c, k, extrapolate=mode)`; `True` / `False` through the `Option<bool>` constructor,
/// all three through `with_extrapolate_mode`.
fn bspline(t: &[f64], c: &[f64], k: usize, mode: &str) -> Result<SciPyBSpline<f64>, String> {
    SciPyBSpline::with_extrapolate_mode(&arr(t).view(), &arr(c).view(), k, bspline_mode(mode), None)
        .map_err(|e| e.to_string())
}

fn bspline_bool(t: &[f64], c: &[f64], k: usize, mode: &str) -> Result<SciPyBSpline<f64>, String> {
    let extrapolate = match mode {
        "true" => Some(true),
        "false" => Some(false),
        other => return Err(format!("mode {other} not expressible as a bool")),
    };
    SciPyBSpline::new(&arr(t).view(), &arr(c).view(), k, extrapolate, None)
        .map_err(|e| e.to_string())
}

fn call(s: &SciPyBSpline<f64>, q: &[f64]) -> Result<Vec<f64>, String> {
    s.__call__(&arr(q).view())
        .map(|a| a.to_vec())
        .map_err(|e| e.to_string())
}

#[test]
fn scipy_bspline_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "bspline", MIN_CASES) {
        let name = text(case, "name").to_string();
        let k = case["k"].as_u64().unwrap_or(0) as usize;
        let t = floats(case, "t");
        let c = floats(case, "c");
        let q = floats(case, "q");
        let n_base = case["n_base"].as_u64().unwrap_or(0) as usize;
        let scale = float(case, "scale");
        let span = t[t.len() - 1] - t[0];

        for mode in ["true", "false", "periodic"] {
            let want = floats(&case["value"], mode);
            let routes = [
                ("with_extrapolate_mode", bspline(&t, &c, k, mode)),
                ("new(Option<bool>)", bspline_bool(&t, &c, k, mode)),
            ];
            for (ctor, built) in routes {
                if built.is_err() && ctor == "new(Option<bool>)" && mode == "periodic" {
                    continue;
                }
                match built.and_then(|s| call(&s, &q)) {
                    Ok(got) => {
                        for i in 0..q.len() {
                            let part = if i < n_base { "inside" } else { "outside" };
                            rep.check(
                                &format!("SciPyBSpline::__call__ via {ctor} (extrapolate={mode})"),
                                part,
                                got[i],
                                want[i],
                                TOL_VALUE * scale.max(want[i].abs()),
                                format!("{name} x={:e}", q[i]),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{name} extrapolate={mode}: {e}")),
                }
            }
        }

        // the factory `SciPyInterpolate::BSpline(t, c, k, extrapolate, axis)`
        match SciPyInterpolate::BSpline(&arr(&t).view(), &arr(&c).view(), k, Some(true), None)
            .and_then(|f| f.__call__(&arr(&q).view()))
        {
            Ok(got) => {
                let want = floats(&case["value"], "true");
                for i in 0..q.len() {
                    rep.check(
                        "SciPyInterpolate::BSpline",
                        "value",
                        got[i],
                        want[i],
                        TOL_VALUE * scale.max(want[i].abs()),
                        format!("{name} x={:e}", q[i]),
                    );
                }
            }
            Err(e) => rep.fail(format!("{name}: SciPyInterpolate::BSpline: {e}")),
        }
        let Ok(base) = bspline(&t, &c, k, "true") else {
            rep.fail(format!("{name}: construction failed"));
            continue;
        };
        for d in section(case, "derivative", 1) {
            let nu = d["nu"].as_u64().unwrap_or(1) as usize;
            let want = floats(d, "value");
            let tol = TOL_DERIV * scale.max(max_abs(&want));
            match base
                .derivative(nu)
                .map_err(|e| e.to_string())
                .and_then(|s| call(&s, &q))
            {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            "SciPyBSpline::derivative(nu)",
                            "value",
                            got[i],
                            want[i],
                            tol,
                            format!("{name} nu={nu} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: derivative({nu}): {e}")),
            }
            // `b(x, nu, extrapolate=True)` on a spline built with extrapolate=False
            let off = bspline(&t, &c, k, "false");
            match off.and_then(|s| {
                s.call_nu(&arr(&q).view(), nu, Some(ExtrapolateMode::Extrapolate))
                    .map(|a| a.to_vec())
                    .map_err(|e| e.to_string())
            }) {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            "SciPyBSpline::call_nu(extrapolate=True)",
                            "value",
                            got[i],
                            want[i],
                            tol,
                            format!("{name} nu={nu} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: call_nu({nu}): {e}")),
            }
        }
        for a in section(case, "antiderivative", 1) {
            let nu = a["nu"].as_u64().unwrap_or(1) as usize;
            let want = floats(a, "value");
            let tol = TOL_INTEGRAL * (scale * span.max(1.0).powi(nu as i32)).max(max_abs(&want));
            match base
                .antiderivative(nu)
                .map_err(|e| e.to_string())
                .and_then(|s| call(&s, &q))
            {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            "SciPyBSpline::antiderivative(nu)",
                            "value",
                            got[i],
                            want[i],
                            tol,
                            format!("{name} nu={nu} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: antiderivative({nu}): {e}")),
            }
        }
        for row in section(case, "integrate", 1) {
            let (a, b) = (float(row, "a"), float(row, "b"));
            for mode in ["true", "false", "periodic"] {
                let want = num(&row["value"][mode]);
                let tol = TOL_INTEGRAL * (scale * ((b - a).abs() + span)).max(want.abs());
                let routes = [
                    (
                        "integrate",
                        bspline(&t, &c, k, mode)
                            .and_then(|s| s.integrate(a, b).map_err(|e| e.to_string())),
                    ),
                    (
                        "integrate_with",
                        base.integrate_with(a, b, Some(bspline_mode(mode)))
                            .map_err(|e| e.to_string()),
                    ),
                ];
                for (route, result) in routes {
                    match result {
                        Ok(got) => rep.check(
                            &format!("SciPyBSpline::{route} (extrapolate={mode})"),
                            "integral",
                            got,
                            want,
                            tol,
                            format!("{name} [{a:e}, {b:e}]"),
                        ),
                        Err(e) => rep.fail(format!("{name}: {route}({a:e}, {b:e}) {mode}: {e}")),
                    }
                }
            }
        }
    }
    rep.print_and_assert("SciPyBSpline");
}

fn bc_of(name: &str) -> Option<SciPyBoundaryCondition> {
    Some(match name {
        "natural" => SciPyBoundaryCondition::Natural,
        "not-a-knot" => SciPyBoundaryCondition::NotAKnot,
        "clamped" => SciPyBoundaryCondition::Clamped(0.7, -1.3),
        "clamped-zero" => SciPyBoundaryCondition::Clamped(0.0, 0.0),
        "second-derivative" => SciPyBoundaryCondition::SecondDerivative(2.5, -0.8),
        "periodic" => SciPyBoundaryCondition::Periodic,
        _ => return None,
    })
}

fn cubic(
    x: &[f64],
    y: &[f64],
    bc: SciPyBoundaryCondition,
    extrapolate: Option<bool>,
) -> Result<SciPyCubicSpline<f64>, String> {
    SciPyCubicSpline::new(&arr(x).view(), &arr(y).view(), None, Some(bc), extrapolate)
        .map_err(|e| e.to_string())
}

#[test]
fn scipy_cubic_spline_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "cubic", MIN_CASES) {
        let name = text(case, "name").to_string();
        let bc_name = text(case, "bc").to_string();
        let Some(bc) = bc_of(&bc_name) else {
            continue;
        };
        let x = floats(case, "x");
        let y = floats(case, "y");
        let q = floats(case, "q");
        let n_base = case["n_base"].as_u64().unwrap_or(0) as usize;
        let scale = float(case, "scale");
        let w = x[x.len() - 1] - x[0];

        let modes: [(&str, Option<ExtrapolateMode>); 4] = [
            ("true", Some(ExtrapolateMode::Extrapolate)),
            ("false", Some(ExtrapolateMode::Nan)),
            ("periodic", Some(ExtrapolateMode::Periodic)),
            ("default", None),
        ];
        for (mode, extrapolate) in modes {
            let spline = match SciPyCubicSpline::with_extrapolate_mode(
                &arr(&x).view(),
                &arr(&y).view(),
                None,
                Some(bc.clone()),
                extrapolate,
            ) {
                Ok(s) => s,
                Err(e) => {
                    rep.fail(format!("{name}: construction failed: {e}"));
                    continue;
                }
            };
            // the default of SciPy: 'periodic' for bc_type='periodic', True otherwise
            if mode == "default" {
                let want_mode = if bc_name == "periodic" {
                    ExtrapolateMode::Periodic
                } else {
                    ExtrapolateMode::Extrapolate
                };
                rep.expect(
                    "SciPyCubicSpline default extrapolate",
                    "periodic for periodic bc, True otherwise",
                    spline.extrapolate_mode() == want_mode
                        && text(case, "default_extrapolate")
                            == if bc_name == "periodic" {
                                "periodic"
                            } else {
                                "True"
                            },
                    name.clone(),
                );
            }
            for set in section(&case["eval"], mode, 1) {
                let nu = set["nu"].as_u64().unwrap_or(0) as usize;
                let want = floats(set, "value");
                let scale_nu = max_abs(&want[..n_base]).max(scale);
                let tol_rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
                match spline.call_with_mode(&arr(&q).view(), nu, None) {
                    Ok(got) => {
                        for i in 0..q.len() {
                            let part = if i < n_base { "inside" } else { "outside" };
                            rep.check(
                                &format!("SciPyCubicSpline::__call__ (extrapolate={mode}) nu={nu}"),
                                part,
                                got[i],
                                want[i],
                                tol_rel * scale_nu.max(want[i].abs()),
                                format!("{name} x={:e}", q[i]),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{name} extrapolate={mode} nu={nu}: {e}")),
                }
            }
            for row in section(case, "integrate", 1) {
                let (a, b) = (float(row, "a"), float(row, "b"));
                let want = num(&row["value"][mode]);
                let tol = TOL_INTEGRAL * (scale * ((b - a).abs() + w)).max(want.abs());
                match spline.integrate_with(a, b, None) {
                    Ok(got) => rep.check(
                        &format!("SciPyCubicSpline::integrate (extrapolate={mode})"),
                        "integral",
                        got,
                        want,
                        tol,
                        format!("{name} [{a:e}, {b:e}]"),
                    ),
                    Err(e) => rep.fail(format!("{name}: integrate({a:e}, {b:e}) {mode}: {e}")),
                }
            }
        }

        // the `Option<bool>` constructor and the per-call `extrapolate` argument
        for (mode, flag) in [("true", Some(true)), ("false", Some(false))] {
            let Ok(spline) = cubic(&x, &y, bc.clone(), flag) else {
                rep.fail(format!("{name}: construction failed"));
                continue;
            };
            let set = &section(&case["eval"], mode, 1)[0];
            let want = floats(set, "value");
            let scale_nu = max_abs(&want[..n_base]).max(scale);
            match spline.__call__(&arr(&q).view(), Some(0), None) {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            &format!("SciPyCubicSpline::new(Some({mode})).__call__"),
                            "value",
                            got[i],
                            want[i],
                            TOL_VALUE * scale_nu.max(want[i].abs()),
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: __call__ {mode}: {e}")),
            }
            // per-call override on the opposite construction
            let other = SciPyCubicSpline::new(
                &arr(&x).view(),
                &arr(&y).view(),
                None,
                Some(bc.clone()),
                Some(mode != "true"),
            )
            .ok();
            if let Some(other) = other {
                match other.__call__(&arr(&q).view(), Some(0), flag) {
                    Ok(got) => {
                        for i in 0..q.len() {
                            rep.check(
                                &format!("SciPyCubicSpline::__call__(extrapolate=Some({mode}))"),
                                "value",
                                got[i],
                                want[i],
                                TOL_VALUE * scale_nu.max(want[i].abs()),
                                format!("{name} x={:e}", q[i]),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{name}: override {mode}: {e}")),
                }
            }
        }
        let Ok(spline) = cubic(&x, &y, bc.clone(), Some(true)) else {
            continue;
        };
        for a in section(case, "antiderivative", 1) {
            let nu = a["nu"].as_u64().unwrap_or(1) as usize;
            let want = floats(a, "value");
            match spline.antiderivative(Some(nu)) {
                Ok(p) => {
                    for (i, w_i) in want.iter().enumerate() {
                        let got = p.evaluate(q[i]).unwrap_or(f64::NAN);
                        rep.check(
                            "SciPyCubicSpline::antiderivative(nu)",
                            "value",
                            got,
                            *w_i,
                            TOL_INTEGRAL * (scale * w.max(1.0).powi(nu as i32)).max(w_i.abs()),
                            format!("{name} nu={nu} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: antiderivative({nu}): {e}")),
            }
        }
        for s in section(case, "solve", 1) {
            let yv = float(s, "y");
            let ext = s["extrapolate"].as_bool().unwrap_or(false);
            let want = floats(s, "roots");
            match spline.solve(yv, None, Some(ext)) {
                Ok(got) => {
                    let ok = got.len() == want.len()
                        && got
                            .iter()
                            .zip(&want)
                            .all(|(g, e)| (g - e).abs() <= TOL_ROOT * w);
                    rep.expect(
                        "SciPyCubicSpline::solve",
                        "roots",
                        ok,
                        format!("{name} y={yv:e} extrapolate={ext}: got {got:?} want {want:?}"),
                    );
                }
                Err(e) => rep.fail(format!("{name}: solve({yv:e}): {e}")),
            }
        }

        // A target equal to an end node of a clamped-zero spline is a double root (zero
        // slope).  SciPy's eigenvalue solver reports a pair of roots about sqrt(eps) apart,
        // this implementation the exact root once; the rule: every root of one list lies
        // within 1e-7 * (x[n-1] - x[0]) of a root of the other, and there is at least one.
        if let Some(rows) = case.get("solve_double").and_then(Value::as_array) {
            for s in rows {
                let yv = float(s, "y");
                let ext = s["extrapolate"].as_bool().unwrap_or(false);
                let want = floats(s, "roots");
                let near = |a: &[f64], b: &[f64]| {
                    a.iter()
                        .all(|r| b.iter().any(|v| (r - v).abs() <= 1e-7 * w))
                };
                match spline.solve(yv, None, Some(ext)) {
                    Ok(got) => rep.expect(
                        "SciPyCubicSpline::solve (double root)",
                        "one root where SciPy has a pair",
                        !got.is_empty() && near(&got, &want) && near(&want, &got),
                        format!("{name} y={yv:e} extrapolate={ext}: got {got:?} want {want:?}"),
                    ),
                    Err(e) => rep.fail(format!("{name}: solve({yv:e}) double root: {e}")),
                }
            }
        }

        // the factory `SciPyInterpolate::CubicSpline(x, y, axis, bc_type, extrapolate)`
        let bc_str = match bc_name.as_str() {
            "natural" | "not-a-knot" | "periodic" => Some(bc_name.as_str()),
            "clamped-zero" => Some("clamped"),
            _ => None,
        };
        if let Some(bc_str) = bc_str {
            let want = floats(&section(&case["eval"], "true", 1)[0], "value");
            let scale_nu = max_abs(&want[..n_base]).max(scale);
            match SciPyInterpolate::CubicSpline(
                &arr(&x).view(),
                &arr(&y).view(),
                None,
                Some(bc_str),
                Some(true),
            )
            .and_then(|f| f.__call__(&arr(&q).view(), None, None))
            {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            "SciPyInterpolate::CubicSpline",
                            "value",
                            got[i],
                            want[i],
                            TOL_VALUE * scale_nu.max(want[i].abs()),
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!(
                    "{name}: SciPyInterpolate::CubicSpline({bc_str}): {e}"
                )),
            }
        }
    }
    rep.print_and_assert("SciPyCubicSpline");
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
