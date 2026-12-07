//! Reference test of 1-D linear interpolation against SciPy 1.17.0 / NumPy 2.4.2
//! (`numpy.interp`, `scipy.interpolate.interp1d(kind='linear')`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_linear_1d.py`.
//! Inside the data range every public route to the linear interpolant is compared
//! with the reference: `Interp1d` (`evaluate`, `evaluate_array`) and the convenience
//! function `linear_interpolate`.  Outside the range the three `ExtrapolateMode`s are
//! compared with `interp1d(fill_value='extrapolate')`, `numpy.interp` (clamping) and
//! SciPy's default `ValueError`.
//!
//! Tolerance (stated, not fitted): `1e-12 * max|y|` absolute, for every query.  Linear
//! interpolation has a condition number of 1 and costs a handful of roundings, so
//! 1e-12 relative to the scale of the data is generous.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::interp1d::{
    linear_interpolate, ExtrapolateMode, Interp1d, InterpolationMethod,
};
use scirs2_interpolate::spline::interp1d_scipy;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/linear_1d_reference.json");
const TOL_REL: f64 = 1e-12;
const MIN_CASES: usize = 21;
const MIN_OUTSIDE: usize = 4;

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
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(num)
        .collect()
}

#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_abs: f64,
    worst_where: String,
}

impl Worst {
    fn record(&mut self, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) -> bool {
        self.checked += 1;
        let err = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let bad = err > tol || !got.is_finite();
        if bad {
            self.failed += 1;
        }
        if err > self.worst_abs || self.worst_where.is_empty() {
            self.worst_abs = err;
            self.worst_where = format!("{} got={got:e} want={want:e}", loc());
        }
        bad
    }
}

#[test]
fn linear_matches_scipy_inside_range() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut buckets: BTreeMap<String, Worst> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();

    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = Array1::from_vec(floats(case, "grid"));
        let want = floats(case, "value");
        let scale = y.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
        let tol = TOL_REL * scale;

        let interp = match Interp1d::new(
            &x.view(),
            &y.view(),
            InterpolationMethod::Linear,
            ExtrapolateMode::Error,
        ) {
            Ok(i) => i,
            Err(e) => {
                failures.push(format!("{name}: Interp1d::new failed: {e}"));
                continue;
            }
        };

        // Interp1d::evaluate, point by point.
        for (i, &g) in grid.iter().enumerate() {
            let w = buckets.entry("Interp1d::evaluate".into()).or_default();
            match interp.evaluate(g) {
                Ok(v) => {
                    if w.record(v, want[i], tol, || format!("{name} x={g:e}")) {
                        failures.push(format!(
                            "{name} Interp1d::evaluate x={g:e} got={v:e} want={:e}",
                            want[i]
                        ));
                    }
                }
                Err(e) => failures.push(format!("{name} Interp1d::evaluate x={g:e}: {e}")),
            }
        }
        // Interp1d::evaluate_array
        match interp.evaluate_array(&grid.view()) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let g = grid[i];
                    let w = buckets
                        .entry("Interp1d::evaluate_array".into())
                        .or_default();
                    if w.record(v, want[i], tol, || format!("{name} x={g:e}")) {
                        failures.push(format!(
                            "{name} Interp1d::evaluate_array x={g:e} got={v:e} want={:e}",
                            want[i]
                        ));
                    }
                }
            }
            Err(e) => failures.push(format!("{name} Interp1d::evaluate_array: {e}")),
        }
        // linear_interpolate (convenience function)
        match linear_interpolate(&x.view(), &y.view(), &grid.view()) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let g = grid[i];
                    let w = buckets.entry("linear_interpolate".into()).or_default();
                    if w.record(v, want[i], tol, || format!("{name} x={g:e}")) {
                        failures.push(format!(
                            "{name} linear_interpolate x={g:e} got={v:e} want={:e}",
                            want[i]
                        ));
                    }
                }
            }
            Err(e) => failures.push(format!("{name} linear_interpolate: {e}")),
        }
    }

    println!(
        "{:<26} {:>8} {:>8} {:>12}  worst at",
        "route", "checked", "failed", "worst_abs"
    );
    let mut total = 0usize;
    for (k, w) in &buckets {
        total += w.failed;
        println!(
            "{:<26} {:>8} {:>8} {:>12.3e}  {}",
            k, w.checked, w.failed, w.worst_abs, w.worst_where
        );
    }

    // `interp1d_scipy` is the crate's SciPy-style entry point: kind='linear' is the
    // default kind of scipy.interpolate.interp1d.  Report, do not count.
    let probe_x = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    let probe_y = Array1::from_vec(vec![0.0, 1.0, 4.0]);
    match interp1d_scipy(&probe_x.view(), &probe_y.view(), "linear", true, None) {
        Ok(_) => println!("INFO interp1d_scipy(kind=\"linear\"): supported"),
        Err(e) => {
            println!("INFO interp1d_scipy(kind=\"linear\") is rejected (SciPy default kind): {e}")
        }
    }

    for f in failures.iter().take(20) {
        println!("FAILURE: {f}");
    }
    println!(
        "SUMMARY: {} mismatching checks, {} failure lines",
        total,
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} linear-interpolation checks deviate from SciPy/NumPy; first 20 are printed above",
        failures.len()
    );
}

#[test]
fn linear_outside_range_modes_match_scipy_or_numpy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut failures: Vec<String> = Vec::new();
    for row in section(&data, "outside", MIN_OUTSIDE) {
        let name = row["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(row, "x"));
        let y = Array1::from_vec(floats(row, "y"));
        let q = floats(row, "query");
        let extrap = floats(row, "scipy_extrapolate");
        let clamp = floats(row, "numpy_clamp");
        assert_eq!(row["scipy_default"].as_str(), Some("ValueError"));
        let scale = y.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
        // linear extrapolation of the end segment grows with the distance; allow for it
        let tol = TOL_REL * scale * 4.0;

        for (mode, label) in [
            (ExtrapolateMode::Error, "Error"),
            (ExtrapolateMode::Extrapolate, "Extrapolate"),
            (ExtrapolateMode::Nearest, "Nearest"),
        ] {
            let interp =
                match Interp1d::new(&x.view(), &y.view(), InterpolationMethod::Linear, mode) {
                    Ok(i) => i,
                    Err(e) => {
                        failures.push(format!("{name} [{label}] construction: {e}"));
                        continue;
                    }
                };
            for (i, &qi) in q.iter().enumerate() {
                let got = interp.evaluate(qi);
                let want = match mode {
                    ExtrapolateMode::Extrapolate => Some(extrap[i]),
                    ExtrapolateMode::Nearest => Some(clamp[i]),
                    _ => None,
                };
                match (got, want) {
                    (Ok(v), Some(w)) => {
                        let err = (v - w).abs();
                        println!("outside {name} [{label}] x={qi:e}: crate={v:e} reference={w:e} err={err:.2e}");
                        if err > tol {
                            failures.push(format!("{name} [{label}] x={qi:e}: crate={v:e} reference={w:e}"));
                        }
                    }
                    (Err(e), Some(w)) => {
                        println!("outside {name} [{label}] x={qi:e}: crate returns error ({e}), reference={w:e}");
                        failures.push(format!("{name} [{label}] x={qi:e}: crate errors, reference={w:e}"));
                    }
                    (Ok(v), None) => failures.push(format!(
                        "{name} [{label}] x={qi:e}: crate returned {v:e}, SciPy default raises ValueError"
                    )),
                    (Err(_), None) => {}
                }
            }
        }
    }
    for f in failures.iter().take(20) {
        println!("FAILURE: {f}");
    }
    println!("SUMMARY: {} outside-range mismatches", failures.len());
    assert!(
        failures.is_empty(),
        "{} outside-range mismatches",
        failures.len()
    );
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "cases": [] });
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "cases", MIN_CASES);
    let _ = section(&data, "outside", MIN_OUTSIDE);
}
