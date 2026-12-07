//! Reference test of PCHIP interpolation against SciPy 1.17.0
//! (`scipy.interpolate.PchipInterpolator`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_pchip.py`.
//!
//! Rust routes compared with the reference (all in `scirs2_interpolate`):
//! * `interp1d::pchip::PchipInterpolator::new(x, y, false)` with `evaluate` /
//!   `evaluate_array` (values);
//! * `pchip_interpolate(x, y, xnew, false)` (values);
//! * `Interp1d::new(.., InterpolationMethod::Pchip, ..)` (values);
//! * `MonotonicInterpolator::new(.., MonotonicMethod::Pchip, false)` (values); its PCHIP
//!   derivatives come from the same routine as `PchipInterpolator`'s (there is a single
//!   implementation of the derivative rule), only the evaluation code is separate;
//! * derivatives and integrals: `PchipInterpolator` exposes none directly, so they are
//!   taken through the public `symbolic_derivative::Differentiable` trait, which turns
//!   the interpolant into a `PiecewisePolynomial` (orders 0, 1, 2) whose `derivative_n`,
//!   `evaluate` and `integrate` are compared with SciPy's `p(x, 1)`, `p(x, 2)` and
//!   `p.integrate(a, b)`.
//!
//! `src/pchip.rs` (a second `PchipInterpolator` with `derivative` / `antiderivative`)
//! is not reachable from `lib.rs` (no `mod pchip;` declaration) and so cannot be tested.
//!
//! Tolerances (stated, not fitted).  PCHIP is local and its derivative formulas are
//! well conditioned, so the bounds are the generous ones of the task:
//! * values:       1e-12 * max|y|
//! * derivatives:  1e-10 * max(max|y|, max over the grid of |SciPy derivative|)
//! * integrals:    1e-10 * max(max|y| * (x_n - x_0), max |SciPy integral|)
//!
//! Outside the data range SciPy (default `extrapolate=None`) continues the end cubic.
//! The crate's `extrapolate = true` defaults to a *linear* continuation instead
//! (`PchipExtrapolateMode::Linear`); only `PchipExtrapolateMode::Polynomial` (and
//! `Interp1d` with `ExtrapolateMode::Extrapolate`) is SciPy-compatible.  Those two are
//! counted; the default mode and the error returned for `extrapolate = false` are
//! printed as information.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::interp1d::pchip::{
    pchip_interpolate, PchipExtrapolateMode, PchipInterpolator,
};
use scirs2_interpolate::interp1d::{
    ExtrapolateMode, Interp1d, InterpolationMethod, MonotonicInterpolator, MonotonicMethod,
};
use scirs2_interpolate::symbolic_derivative::Differentiable;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/pchip_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const MIN_CASES: usize = 52;
const MIN_OUTSIDE: usize = 4;

#[test]
fn pchip_matches_scipy_reference() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();

    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = floats(case, "grid");
        let want = floats(case, "value");
        let want_d1 = floats(case, "d1");
        let want_d2 = floats(case, "d2");
        let integrals = section(case, "integrals", 1);
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let tol_v = TOL_VALUE * ys;
        let tol_d1 = TOL_DERIV * ys.max(max_abs(&want_d1));
        let tol_d2 = TOL_DERIV * ys.max(max_abs(&want_d2));
        let grid_arr = Array1::from_vec(grid.clone());

        // --- values: PchipInterpolator -------------------------------------------------
        let p = match PchipInterpolator::new(&x.view(), &y.view(), false) {
            Ok(p) => p,
            Err(e) => {
                rep.fail(format!("{name}: PchipInterpolator::new failed: {e}"));
                continue;
            }
        };
        match p.evaluate_array(&grid_arr.view()) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let loc = format!("{name} x={:e}", grid[i]);
                    rep.check(
                        "PchipInterpolator::evaluate_array",
                        "value",
                        v,
                        want[i],
                        tol_v,
                        loc,
                    );
                }
            }
            Err(e) => rep.fail(format!("{name}: PchipInterpolator::evaluate_array: {e}")),
        }
        for (i, &g) in grid.iter().enumerate() {
            let loc = format!("{name} x={g:e}");
            match p.evaluate(g) {
                Ok(v) => rep.check(
                    "PchipInterpolator::evaluate",
                    "value",
                    v,
                    want[i],
                    tol_v,
                    loc,
                ),
                Err(e) => rep.fail(format!("{name} PchipInterpolator::evaluate {loc}: {e}")),
            }
        }

        // --- values: convenience function, Interp1d, MonotonicInterpolator ---------------
        match pchip_interpolate(&x.view(), &y.view(), &grid_arr.view(), false) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let loc = format!("{name} x={:e}", grid[i]);
                    rep.check("pchip_interpolate", "value", v, want[i], tol_v, loc);
                }
            }
            Err(e) => rep.fail(format!("{name}: pchip_interpolate: {e}")),
        }
        match Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Pchip,
            ExtrapolateMode::Error,
        ) {
            Ok(it) => {
                for (i, &g) in grid.iter().enumerate() {
                    let loc = format!("{name} x={g:e}");
                    match it.evaluate(g) {
                        Ok(v) => rep.check("Interp1d(Pchip)", "value", v, want[i], tol_v, loc),
                        Err(e) => rep.fail(format!("{name} Interp1d(Pchip) {loc}: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: Interp1d::new(Pchip): {e}")),
        }
        match MonotonicInterpolator::new(&x.view(), &y.view(), MonotonicMethod::Pchip, false) {
            Ok(mi) => {
                for (i, &g) in grid.iter().enumerate() {
                    let loc = format!("{name} x={g:e}");
                    match mi.evaluate(g) {
                        Ok(v) => rep.check(
                            "MonotonicInterpolator(Pchip)",
                            "value",
                            v,
                            want[i],
                            tol_v,
                            loc,
                        ),
                        Err(e) => {
                            rep.fail(format!("{name} MonotonicInterpolator(Pchip) {loc}: {e}"))
                        }
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: MonotonicInterpolator::new(Pchip): {e}")),
        }

        // --- derivatives and integrals through Differentiable ----------------------------
        let route = "Differentiable -> PiecewisePolynomial";
        match Differentiable::derivative(&p, 0) {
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
                for item in integrals {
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
            match Differentiable::derivative(&p, order) {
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
    }
    rep.print_and_assert("PCHIP vs SciPy PchipInterpolator");
}

#[test]
fn pchip_outside_range_matches_scipy_where_the_crate_extrapolates() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for row in section(&data, "outside", MIN_OUTSIDE) {
        let name = row["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(row, "x"));
        let y = Array1::from_vec(floats(row, "y"));
        let q = floats(row, "query");
        let want = floats(row, "scipy_default_value");
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        // the cubic continuation grows like d^3; allow the larger magnitude
        let tol = |w: f64| TOL_VALUE * ys.max(w.abs());
        let nan_flags = row["scipy_extrapolate_false_is_nan"]
            .as_array()
            .unwrap_or_else(|| panic!("missing scipy_extrapolate_false_is_nan"));
        assert!(nan_flags.iter().all(|b| b.as_bool() == Some(true)));

        let linear = PchipInterpolator::new(&x.view(), &y.view(), true);
        let poly = PchipInterpolator::new(&x.view(), &y.view(), true)
            .map(|p| p.with_extrapolate_mode(PchipExtrapolateMode::Polynomial));
        let via_interp1d = Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Pchip,
            ExtrapolateMode::Extrapolate,
        );
        let no_extrap = PchipInterpolator::new(&x.view(), &y.view(), false);

        for (i, &qi) in q.iter().enumerate() {
            let w = want[i];
            if let Ok(p) = &poly {
                match p.evaluate(qi) {
                    Ok(v) => rep.check(
                        "PchipInterpolator(Polynomial)",
                        "outside value",
                        v,
                        w,
                        tol(w),
                        format!("{name} x={qi:e}"),
                    ),
                    Err(e) => rep.fail(format!("{name} Polynomial x={qi:e}: {e}")),
                }
            }
            match &via_interp1d {
                Ok(it) => match it.evaluate(qi) {
                    Ok(v) => rep.check(
                        "Interp1d(Pchip, Extrapolate)",
                        "outside value",
                        v,
                        w,
                        tol(w),
                        format!("{name} x={qi:e}"),
                    ),
                    Err(e) => rep.fail(format!("{name} Interp1d x={qi:e}: {e}")),
                },
                Err(e) => rep.fail(format!("{name} Interp1d::new: {e}")),
            }
            if let Ok(p) = &linear {
                match p.evaluate(qi) {
                    Ok(v) => println!(
                        "INFO {name} x={qi:e}: crate default extrapolate=true (Linear) = {v:e}, SciPy = {w:e}, diff = {:.3e}",
                        (v - w).abs()
                    ),
                    Err(e) => println!("INFO {name} x={qi:e}: crate Linear mode error {e}"),
                }
            }
            if let Ok(p) = &no_extrap {
                match p.evaluate(qi) {
                    Ok(v) => rep.fail(format!(
                        "{name} extrapolate=false x={qi:e}: crate returned {v:e}, SciPy returns NaN"
                    )),
                    Err(e) => println!("INFO {name} x={qi:e}: extrapolate=false -> crate error ({e}); SciPy -> NaN"),
                }
            }
        }
    }
    rep.print_and_assert("PCHIP outside the data range");
}

/// PCHIP has no absolute thresholds, so multiplying x and y by powers of two must scale
/// the result exactly: `f(2^a x; 2^b y) = 2^b f(x; y)` bit for bit, for both PCHIP
/// implementations (`PchipInterpolator` and `MonotonicInterpolator` with
/// `MonotonicMethod::Pchip`).  No SciPy number is involved: the unscaled outputs of the
/// same code are the reference.  y is scaled by 2^-200 and 2^200, x by 2^-40 and 2^40
/// (and by both together).
#[test]
fn pchip_is_exactly_invariant_under_power_of_two_scaling() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let scales: [(f64, f64); 6] = [
        (1.0, 2.0_f64.powi(-200)),
        (1.0, 2.0_f64.powi(200)),
        (2.0_f64.powi(-40), 1.0),
        (2.0_f64.powi(40), 1.0),
        (2.0_f64.powi(-40), 2.0_f64.powi(-200)),
        (2.0_f64.powi(40), 2.0_f64.powi(200)),
    ];
    let mut checked = 0usize;
    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = floats(case, "grid");
        let base_p = PchipInterpolator::new(&x.view(), &y.view(), false)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let base_m =
            MonotonicInterpolator::new(&x.view(), &y.view(), MonotonicMethod::Pchip, false)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        for &(sx, sy) in &scales {
            let xs: Array1<f64> = x.iter().map(|v| v * sx).collect();
            let ys: Array1<f64> = y.iter().map(|v| v * sy).collect();
            let p = PchipInterpolator::new(&xs.view(), &ys.view(), false)
                .unwrap_or_else(|e| panic!("{name} scaled: {e}"));
            let m =
                MonotonicInterpolator::new(&xs.view(), &ys.view(), MonotonicMethod::Pchip, false)
                    .unwrap_or_else(|e| panic!("{name} scaled: {e}"));
            for &g in &grid {
                let want_p = base_p.evaluate(g).unwrap_or_else(|e| panic!("{name}: {e}")) * sy;
                let got_p = p.evaluate(g * sx).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(
                    got_p.to_bits(),
                    want_p.to_bits(),
                    "{name} PchipInterpolator x={g:e} sx={sx:e} sy={sy:e}: got {got_p:e}, want {want_p:e}"
                );
                let want_m = base_m.evaluate(g).unwrap_or_else(|e| panic!("{name}: {e}")) * sy;
                let got_m = m.evaluate(g * sx).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(
                    got_m.to_bits(),
                    want_m.to_bits(),
                    "{name} MonotonicInterpolator(Pchip) x={g:e} sx={sx:e} sy={sy:e}: got {got_m:e}, want {want_m:e}"
                );
                checked += 2;
            }
        }
    }
    assert!(checked > 10_000, "only {checked} scaled comparisons ran");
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
