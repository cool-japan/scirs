//! Shared helpers of the `hermite_polynomial_*_reference` tests (JSON access and the
//! worst-error report).  The tables are written by
//! `scripts/reference_values/gen_interpolate_hermite_polynomial.py`.

#![allow(dead_code)]

use serde_json::Value;
use std::collections::BTreeMap;

pub const EPS: f64 = f64::EPSILON;

pub fn load(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("bad JSON: {e}"))
}

pub fn section<'a>(data: &'a Value, key: &str, min_rows: usize) -> &'a Vec<Value> {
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

pub fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("number is not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {v}: {e}"))
}

pub fn floats(v: &Value, key: &str) -> Vec<f64> {
    v.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(num)
        .collect()
}

pub fn float(v: &Value, key: &str) -> f64 {
    num(v.get(key).unwrap_or_else(|| panic!("missing number {key}")))
}

pub fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string {key}"))
}

pub fn uint(v: &Value, key: &str) -> usize {
    v.get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("missing integer {key}")) as usize
}

pub fn name(v: &Value) -> String {
    v.get("name")
        .and_then(Value::as_str)
        .unwrap_or("?")
        .to_string()
}

pub fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Worst error of one (route, quantity) bucket.
#[derive(Default)]
pub struct Worst {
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
pub struct Report {
    buckets: BTreeMap<String, Worst>,
    failures: Vec<String>,
}

impl Report {
    /// Compare `got` with `want` (absolute tolerance `tol`; a NaN `want` requires a NaN `got`).
    pub fn check(
        &mut self,
        route: &str,
        quantity: &str,
        got: f64,
        want: f64,
        tol: f64,
        loc: String,
    ) {
        let key = format!("{route} | {quantity}");
        let bucket = self.buckets.entry(key).or_default();
        if want.is_nan() {
            bucket.checked += 1;
            if !got.is_nan() {
                bucket.failed += 1;
                self.failures
                    .push(format!("{route} {quantity} {loc}: got={got:e} want=NaN"));
            }
            return;
        }
        if bucket.record(got, want, tol, || loc.clone()) {
            self.failures.push(format!(
                "{route} {quantity} {loc}: got={got:e} want={want:e} err={:.3e} tol={tol:.3e}",
                (got - want).abs()
            ));
        }
    }

    /// Count a boolean property (`ok = false` is a failure).
    pub fn property(
        &mut self,
        route: &str,
        quantity: &str,
        ok: bool,
        loc: impl FnOnce() -> String,
    ) {
        let key = format!("{route} | {quantity}");
        let bucket = self.buckets.entry(key).or_default();
        bucket.checked += 1;
        if !ok {
            bucket.failed += 1;
            self.failures.push(format!("{route} {quantity} {}", loc()));
        }
    }

    pub fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    pub fn print_and_assert(&self, what: &str) {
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
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {total} mismatching comparisons, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
