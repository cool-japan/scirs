//! Reference test of Akima interpolation against SciPy 1.17.0
//! (`scipy.interpolate.Akima1DInterpolator`, `method='akima'` and `method='makima'`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_akima.py`.
//!
//! Rust routes compared with the reference (all in `scirs2_interpolate`):
//! * `advanced::akima::AkimaSpline::new(x, y)` / `make_akima_spline` (Akima) and
//!   `AkimaSpline::new_makima` / `make_makima_spline` / `with_method(.., AkimaMethod::Makima)`
//!   (makima): `evaluate`, `evaluate_array`, `derivative`, `second_derivative` and
//!   `integrate(a, b)`; `akima_interpolate(x, y, xnew)` (values);
//! * the same quantities taken through the public `symbolic_derivative::Differentiable`
//!   trait (`PiecewisePolynomial::derivative_n`, `evaluate`, `integrate`) for Akima;
//! * the sections "cases" (n = 5 ... 40, including data that are piecewise linear with
//!   ripples of 1e-12 ... 1e-7, on both sides of SciPy's `1e-9 * max` weight cutoff) and
//!   "small_n" (n = 2, 3, 4: SciPy accepts them; so must the crate).
//!
//! Information only (printed, never counted):
//! * `MonotonicMethod::ModifiedAkima` (`interp1d/monotonic.rs`) is a different algorithm
//!   (Akima-like weights followed by a monotonicity clamp, documented there) and is only
//!   compared to makima and to plain Akima for the record;
//! * behaviour outside the data range (the crate returns `OutOfBounds`; SciPy 1.17 returns NaN by
//!   default and extrapolates with the end cubic only for `extrapolate=True`).
//!
//! `src/pchip.rs` contains a second `AkimaInterpolator`; that file is not reachable from
//! `lib.rs` and cannot be tested.
//!
//! Tolerances (stated, not fitted):
//! * values:       1e-12 * max|y|
//! * derivatives:  1e-10 * max(max|y|, max over the grid of |SciPy derivative|)
//! * integrals:    1e-10 * max(max|y| * (x_n - x_0), max |SciPy integral|)

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::akima::{
    akima_interpolate, make_akima_spline, make_makima_spline, AkimaMethod, AkimaSpline,
};
use scirs2_interpolate::interp1d::{MonotonicInterpolator, MonotonicMethod};
use scirs2_interpolate::symbolic_derivative::Differentiable;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/akima_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const MIN_CASES: usize = 38;
const MIN_SMALL: usize = 5;
const MIN_OUTSIDE: usize = 3;

/// Compare one spline (`label` names the method) with the SciPy record `rec`.
#[allow(clippy::too_many_arguments)]
fn check_spline(
    rep: &mut Report,
    label: &str,
    name: &str,
    spline: &AkimaSpline<f64>,
    ys: f64,
    span: f64,
    grid: &[f64],
    rec: &Value,
) {
    let want = floats(rec, "value");
    let want_d1 = floats(rec, "d1");
    let want_d2 = rec.get("d2").map(|_| floats(rec, "d2"));
    let integrals = section(rec, "integrals", 1);
    let tol_v = TOL_VALUE * ys;
    let tol_d1 = TOL_DERIV * ys.max(max_abs(&want_d1));
    let tol_d2 = want_d2
        .as_ref()
        .map(|w| TOL_DERIV * ys.max(max_abs(w)))
        .unwrap_or(0.0);
    let grid_arr = Array1::from_vec(grid.to_vec());
    let route = |r: &str| format!("{label} {r}");

    match spline.evaluate_array(&grid_arr.view()) {
        Ok(vals) => {
            for (i, &v) in vals.iter().enumerate() {
                let loc = format!("{name} x={:e}", grid[i]);
                rep.check(&route("evaluate_array"), "value", v, want[i], tol_v, loc);
            }
        }
        Err(e) => rep.fail(format!("{name}: {label} evaluate_array: {e}")),
    }
    for (i, &g) in grid.iter().enumerate() {
        let loc = format!("{name} x={g:e}");
        match spline.evaluate(g) {
            Ok(v) => rep.check(&route("evaluate"), "value", v, want[i], tol_v, loc.clone()),
            Err(e) => rep.fail(format!("{name} {label} evaluate {loc}: {e}")),
        }
        match spline.derivative(g) {
            Ok(v) => rep.check(
                &route("derivative"),
                "d1",
                v,
                want_d1[i],
                tol_d1,
                loc.clone(),
            ),
            Err(e) => rep.fail(format!("{name} {label} derivative {loc}: {e}")),
        }
        if let Some(w2) = &want_d2 {
            match spline.second_derivative(g) {
                Ok(v) => rep.check(&route("second_derivative"), "d2", v, w2[i], tol_d2, loc),
                Err(e) => rep.fail(format!("{name} {label} second_derivative {loc}: {e}")),
            }
        }
    }
    for item in integrals {
        let a = num(&item[0]);
        let b = num(&item[1]);
        let w = num(&item[2]);
        let tol = TOL_INTEGRAL * (ys * span).max(w.abs());
        let loc = format!("{name} [{a:e}, {b:e}]");
        match spline.integrate(a, b) {
            Ok(v) => rep.check(&route("integrate"), "integral", v, w, tol, loc),
            Err(e) => rep.fail(format!("{name} {label} integrate {loc}: {e}")),
        }
    }
}

#[test]
fn akima_matches_scipy_reference() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    // information only: ModifiedAkima vs makima / akima
    let mut info_worst: BTreeMap<&'static str, (f64, String)> = BTreeMap::new();

    let all_cases = section(&data, "cases", MIN_CASES)
        .iter()
        .chain(section(&data, "small_n", MIN_SMALL).iter());
    for case in all_cases {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = floats(case, "grid");
        let ak = &case["akima"];
        let mk = &case["makima"];
        let want = floats(ak, "value");
        let want_d1 = floats(ak, "d1");
        let want_d2 = floats(ak, "d2");
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let tol_v = TOL_VALUE * ys;
        let tol_d1 = TOL_DERIV * ys.max(max_abs(&want_d1));
        let tol_d2 = TOL_DERIV * ys.max(max_abs(&want_d2));
        let grid_arr = Array1::from_vec(grid.clone());

        // --- Akima: native API ---------------------------------------------------------
        let spline = match AkimaSpline::new(&x.view(), &y.view()) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: AkimaSpline::new failed: {e}"));
                continue;
            }
        };
        assert_eq!(spline.method(), AkimaMethod::Akima);
        check_spline(&mut rep, "AkimaSpline", &name, &spline, ys, span, &grid, ak);
        match make_akima_spline(&x.view(), &y.view()) {
            Ok(s2) => {
                for (i, &g) in grid.iter().enumerate() {
                    let loc = format!("{name} x={g:e}");
                    match s2.evaluate(g) {
                        Ok(v) => rep.check(
                            "make_akima_spline.evaluate",
                            "value",
                            v,
                            want[i],
                            tol_v,
                            loc,
                        ),
                        Err(e) => rep.fail(format!("{name} make_akima_spline.evaluate {loc}: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: make_akima_spline: {e}")),
        }
        match akima_interpolate(&x.view(), &y.view(), &grid_arr.view()) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let loc = format!("{name} x={:e}", grid[i]);
                    rep.check("akima_interpolate", "value", v, want[i], tol_v, loc);
                }
            }
            Err(e) => rep.fail(format!("{name}: akima_interpolate: {e}")),
        }

        // --- makima: native API (three constructors) ------------------------------------
        match AkimaSpline::new_makima(&x.view(), &y.view()) {
            Ok(s) => {
                assert_eq!(s.method(), AkimaMethod::Makima);
                check_spline(
                    &mut rep,
                    "makima AkimaSpline",
                    &name,
                    &s,
                    ys,
                    span,
                    &grid,
                    mk,
                );
            }
            Err(e) => rep.fail(format!("{name}: AkimaSpline::new_makima failed: {e}")),
        }
        match AkimaSpline::with_method(&x.view(), &y.view(), AkimaMethod::Makima) {
            Ok(s) => {
                let want_mk = floats(mk, "value");
                let tol = TOL_VALUE * ys;
                for (i, &g) in grid.iter().enumerate() {
                    match s.evaluate(g) {
                        Ok(v) => rep.check(
                            "makima with_method",
                            "value",
                            v,
                            want_mk[i],
                            tol,
                            format!("{name} x={g:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name} with_method(Makima) evaluate: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: with_method(Makima) failed: {e}")),
        }
        match make_makima_spline(&x.view(), &y.view()) {
            Ok(s) => {
                let want_mk = floats(mk, "d1");
                let tol = TOL_DERIV * ys.max(max_abs(&want_mk));
                for (i, &g) in grid.iter().enumerate() {
                    match s.derivative(g) {
                        Ok(v) => rep.check(
                            "make_makima_spline.derivative",
                            "d1",
                            v,
                            want_mk[i],
                            tol,
                            format!("{name} x={g:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name} make_makima_spline derivative: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: make_makima_spline failed: {e}")),
        }

        // --- Akima through the Differentiable trait ------------------------------------
        let route = "Differentiable -> PiecewisePolynomial";
        match Differentiable::derivative(&spline, 0) {
            Ok(pp) => {
                for (i, &g) in grid.iter().enumerate() {
                    let loc = format!("{name} x={g:e}");
                    for (q, order, w, tol) in [
                        ("value (order 0)", 0usize, want[i], tol_v),
                        ("d1 (derivative_n)", 1, want_d1[i], tol_d1),
                        ("d2 (derivative_n)", 2, want_d2[i], tol_d2),
                    ] {
                        match pp.derivative_n(g, order) {
                            Ok(v) => rep.check(route, q, v, w, tol, loc.clone()),
                            Err(e) => rep.fail(format!("{name} {route} {q} {loc}: {e}")),
                        }
                    }
                }
                for item in section(ak, "integrals", 1) {
                    let a = num(&item[0]);
                    let b = num(&item[1]);
                    let w = num(&item[2]);
                    let tol = TOL_INTEGRAL * (ys * span).max(w.abs());
                    let loc = format!("{name} [{a:e}, {b:e}]");
                    match pp.integrate(a, b) {
                        Ok(v) => rep.check(route, "integral", v, w, tol, loc),
                        Err(e) => rep.fail(format!("{name} {route} integrate {loc}: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: Differentiable::derivative(order 0): {e}")),
        }
        for (order, label, w_all, tol) in [
            (1usize, "d1 (derivative(1).evaluate)", &want_d1, tol_d1),
            (2, "d2 (derivative(2).evaluate)", &want_d2, tol_d2),
        ] {
            match Differentiable::derivative(&spline, order) {
                Ok(pp) => {
                    for (i, &g) in grid.iter().enumerate() {
                        let loc = format!("{name} x={g:e}");
                        match pp.evaluate(g) {
                            Ok(v) => rep.check(route, label, v, w_all[i], tol, loc),
                            Err(e) => rep.fail(format!("{name} {route} {label} {loc}: {e}")),
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: Differentiable::derivative({order}): {e}")),
            }
        }

        // --- information: MonotonicMethod::ModifiedAkima vs SciPy makima / akima -----------
        let want_mk = floats(mk, "value");
        if let Ok(mi) =
            MonotonicInterpolator::new(&x.view(), &y.view(), MonotonicMethod::ModifiedAkima, false)
        {
            for (i, &g) in grid.iter().enumerate() {
                if let Ok(v) = mi.evaluate(g) {
                    for (label, w) in [("vs makima", want_mk[i]), ("vs akima", want[i])] {
                        let d = (v - w).abs() / ys;
                        let e = info_worst.entry(label).or_insert((0.0, String::new()));
                        if d > e.0 {
                            *e = (d, format!("{name} x={g:e} got={v:e} want={w:e}"));
                        }
                    }
                }
            }
        }
    }
    for (label, (d, at)) in &info_worst {
        println!(
            "INFO MonotonicMethod::ModifiedAkima {label}: worst |diff|/max|y| = {d:.3e} at {at}"
        );
    }
    rep.print_and_assert("Akima / makima vs SciPy Akima1DInterpolator");
}

/// n = 2, 3, 4 are accepted (as in SciPy); n = 1 and unsorted / repeated x are not.
#[test]
fn akima_accepts_two_to_four_points_and_rejects_invalid_input() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut sizes = Vec::new();
    for case in section(&data, "small_n", MIN_SMALL) {
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        assert!(x.len() < 5);
        sizes.push(x.len());
        assert!(
            AkimaSpline::new(&x.view(), &y.view()).is_ok(),
            "n = {} rejected",
            x.len()
        );
        assert!(AkimaSpline::new_makima(&x.view(), &y.view()).is_ok());
    }
    sizes.sort_unstable();
    sizes.dedup();
    assert_eq!(sizes, vec![2, 3, 4], "small_n must cover n = 2, 3 and 4");

    let one = Array1::from_vec(vec![1.0]);
    assert!(AkimaSpline::new(&one.view(), &one.view()).is_err());
    let y3 = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    let repeated = Array1::from_vec(vec![0.0, 1.0, 1.0]);
    assert!(AkimaSpline::new(&repeated.view(), &y3.view()).is_err());
    let unsorted = Array1::from_vec(vec![0.0, 2.0, 1.0]);
    assert!(AkimaSpline::new(&unsorted.view(), &y3.view()).is_err());
    let nan = Array1::from_vec(vec![0.0, f64::NAN, 2.0]);
    assert!(AkimaSpline::new(&nan.view(), &y3.view()).is_err());
}

/// Outside the data range: the crate returns an error; SciPy 1.17 gives NaN (default) or extrapolates (`extrapolate=True`).  Printed only.
#[test]
fn akima_outside_range_is_reported() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    for row in section(&data, "outside", MIN_OUTSIDE) {
        let name = row["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(row, "x"));
        let y = Array1::from_vec(floats(row, "y"));
        let q = floats(row, "query");
        let want = floats(row, "scipy_extrapolate_true_value");
        let nan_flags = row["scipy_default_is_nan"]
            .as_array()
            .unwrap_or_else(|| panic!("missing scipy_default_is_nan"));
        assert!(nan_flags.iter().all(|b| b.as_bool() == Some(true)));
        let s = AkimaSpline::new(&x.view(), &y.view()).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (i, &qi) in q.iter().enumerate() {
            match s.evaluate(qi) {
                Ok(v) => println!(
                    "INFO {name} x={qi:e}: crate returns {v:e}, SciPy {:e}",
                    want[i]
                ),
                Err(e) => println!(
                    "INFO {name} x={qi:e}: crate error ({e}); SciPy extrapolate=True gives {:e} (SciPy default: NaN)",
                    want[i]
                ),
            }
            assert!(s.derivative(qi).is_err() && s.second_derivative(qi).is_err());
            assert!(s.integrate(x[0], qi).is_err());
        }
    }
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "cases": [] });
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

#[test]
#[should_panic(expected = "expected at least")]
fn short_section_is_a_failure() {
    let data: Value = serde_json::json!({ "outside": [1, 2] });
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "cases", MIN_CASES);
    let _ = section(&data, "small_n", MIN_SMALL);
    let _ = section(&data, "outside", MIN_OUTSIDE);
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

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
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
    /// Record one comparison; `tol` is an absolute tolerance.  Returns true on failure.
    fn record(&mut self, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) -> bool {
        self.checked += 1;
        let abs = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else if abs == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        let bad = abs.is_nan() || abs > tol;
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

    fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<58} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<58} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let total: usize = self.buckets.values().map(|w| w.failed).sum();
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {total} mismatching comparisons, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the SciPy reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
