//! Reference test of `spline::interp1d_scipy` against SciPy 1.17.0 `scipy.interpolate.interp1d`
//! for every kind (`linear`, `nearest`, `nearest-up`, `zero`, `slinear`, `quadratic`, `cubic`,
//! `previous`, `next`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_scipy_parity.py`.
//! Each case stores the data, the queries (every knot, every interval midpoint, SciPy's own
//! `nearest` tie points `x/2 + x/2` and their floating-point neighbours, and four points
//! outside the range) and SciPy's answers for the `bounds_error` / `fill_value` variants
//! `nan-fill`, `scalar-fill`, `pair-fill`, `raise` and `extrapolate`.
//!
//! Mapping of the Rust signature: `interp1d_scipy(x, y, kind, bounds_error, fill_value)` takes
//! `bounds_error: bool` and `fill_value: Option<F>` (`None` is SciPy's default NaN); the
//! variants SciPy spells `fill_value=(below, above)` and `fill_value="extrapolate"` are
//! `Interp1dFill::Pair` / `Interp1dFill::Extrapolate` of `interp1d_scipy_with`.
//!
//! Tolerance (stated, not fitted): values `1e-12 * max(max|y|, |SciPy value|)`.  The kinds
//! `nearest`, `nearest-up`, `previous`, `next` return data values, so a wrong neighbour is an error
//! of the size of the data differences, orders of magnitude above the tolerance.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::spline::{interp1d_scipy, interp1d_scipy_with, Interp1dFill};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_interp1d_reference.json");

const TOL_VALUE: f64 = 1e-12;
const MIN_CASES: usize = 30;

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

/// The values of one call, or the stage (`constructor` / `call`) at which it failed.
type Outcome = Result<Vec<f64>, String>;

/// One variant of SciPy's `bounds_error` / `fill_value` arguments of a stored case.
struct Variant {
    label: String,
    bounds_error: bool,
    fill_scalar: Option<f64>,
    raises_ctor: bool,
    raises_call: bool,
    value: Vec<f64>,
}

fn variants(case: &Value) -> Vec<Variant> {
    section(case, "config", 1)
        .iter()
        .map(|c| Variant {
            label: text(c, "label").to_string(),
            bounds_error: c["bounds_error"].as_bool().unwrap_or(false),
            fill_scalar: c["fill"].as_str().and_then(|s| s.parse::<f64>().ok()),
            raises_ctor: c["raises_ctor"].as_bool().unwrap_or(false),
            raises_call: c["raises_call"].as_bool().unwrap_or(false),
            value: if c["raises_ctor"].as_bool().unwrap_or(false)
                || c["raises_call"].as_bool().unwrap_or(false)
            {
                Vec::new()
            } else {
                floats(c, "value")
            },
        })
        .collect()
}

#[test]
fn interp1d_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "interp1d", MIN_CASES) {
        let name = text(case, "name").to_string();
        let kind = text(case, "kind").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let q = Array1::from_vec(floats(case, "q"));
        let scale = float(case, "scale");
        for v in variants(case) {
            // route A: the SciPy-style signature `interp1d_scipy(.., bounds_error, fill_value)`
            // (expresses `nan-fill`, `scalar-fill` and `raise`); route B: `interp1d_scipy_with`,
            // which also has SciPy's `fill_value=(below, above)` and `"extrapolate"`
            let fill_a = match v.label.as_str() {
                "nan-fill" | "raise" => Some(None),
                "scalar-fill" => Some(v.fill_scalar),
                _ => None,
            };
            let fill_b = match v.label.as_str() {
                "pair-fill" => Interp1dFill::Pair(-7.5, 11.25),
                "extrapolate" => Interp1dFill::Extrapolate,
                "scalar-fill" => Interp1dFill::Value(-7.5),
                _ => Interp1dFill::Value(f64::NAN),
            };
            let bounds_b = match v.label.as_str() {
                "extrapolate" => None,
                _ => Some(v.bounds_error),
            };
            let routes: [(&str, Option<Outcome>); 2] = [
                (
                    "interp1d_scipy",
                    fill_a.map(|fill| {
                        interp1d_scipy(&x.view(), &y.view(), &kind, v.bounds_error, fill)
                            .map_err(|e| format!("constructor: {e}"))
                            .and_then(|f| {
                                f(&q.view())
                                    .map(|a| a.to_vec())
                                    .map_err(|e| format!("call: {e}"))
                            })
                    }),
                ),
                (
                    "interp1d_scipy_with",
                    Some(
                        interp1d_scipy_with(&x.view(), &y.view(), &kind, bounds_b, fill_b, false)
                            .map_err(|e| format!("constructor: {e}"))
                            .and_then(|f| {
                                f(&q.view())
                                    .map(|a| a.to_vec())
                                    .map_err(|e| format!("call: {e}"))
                            }),
                    ),
                ),
            ];
            for (name_route, outcome) in routes {
                let Some(outcome) = outcome else {
                    continue;
                };
                let route = format!("{name_route}[{kind}] {}", v.label);
                let is_ctor_error = matches!(&outcome, Err(e) if e.starts_with("constructor"));
                if v.raises_ctor {
                    rep.expect(&route, "constructor rejects", is_ctor_error, name.clone());
                    continue;
                }
                if v.raises_call {
                    rep.expect(
                        &route,
                        "call rejects out-of-range",
                        matches!(&outcome, Err(e) if e.starts_with("call")),
                        name.clone(),
                    );
                    continue;
                }
                match outcome {
                    Ok(got) => {
                        for i in 0..q.len() {
                            let want = v.value[i];
                            rep.check(
                                &route,
                                "value",
                                got[i],
                                want,
                                TOL_VALUE * scale.max(want.abs()),
                                format!("{name} x={:e}", q[i]),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{name} [{}] {name_route}: {e}", v.label)),
                }
            }
        }
    }
    rep.print_and_assert("interp1d");
}

#[test]
fn interp1d_sorts_unsorted_input_like_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "interp1d_unsorted", 9) {
        let name = text(case, "name").to_string();
        let kind = text(case, "kind").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let q = Array1::from_vec(floats(case, "q"));
        let want = floats(case, "value");
        let scale = float(case, "scale");
        match interp1d_scipy(&x.view(), &y.view(), &kind, false, None) {
            Ok(f) => match f(&q.view()) {
                Ok(got) => {
                    for i in 0..q.len() {
                        rep.check(
                            &format!("interp1d_scipy[{kind}] unsorted"),
                            "value",
                            got[i],
                            want[i],
                            TOL_VALUE * scale.max(want[i].abs()),
                            format!("{name} x={:e}", q[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: call failed: {e}")),
            },
            Err(e) => rep.fail(format!("{name}: constructor failed: {e}")),
        }
    }
    rep.print_and_assert("interp1d unsorted");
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
