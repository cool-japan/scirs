//! Reference test of the compatibility registries of `scipy_complete_parity`
//! (`SciPyCompatInterface`) and `scipy_compatibility` (`SciPyCompatibilityChecker`) against
//! SciPy 1.17.0.
//!
//! The data (`compat` section of `data/scipy_parity_reference.json`, produced by
//! `scripts/reference_values/gen_interpolate_scipy_parity.py`) holds the signatures of
//! `scipy.interpolate.CubicSpline`, `PPoly`, `BSpline` (parameter names, order, required
//! flags, defaults), the information which names exist in `scipy.interpolate` of SciPy 1.17.0
//! and that `interp2d` (removed) only raises.  The checks: the registry of parameter
//! descriptors equals the SciPy signatures and targets 1.17.0; every name in the checker's API
//! table is a real SciPy name, listed once, and every `Verified` entry cites an existing
//! reference test; the counts of the report add up; the behaviour checks (which compare with
//! numbers SciPy returned) pass.

use scirs2_interpolate::scipy_complete_parity::SciPyCompatInterface;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_reference.json");

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

// ---------------------------------------------------------------------------
// registries (scipy_complete_parity::SciPyCompatInterface)
// ---------------------------------------------------------------------------

#[test]
fn registry_signatures_match_scipy() {
    let data = data();
    let mut rep = Report::default();
    let iface = SciPyCompatInterface::<f64>::new();
    let sigs = &data["compat"]["signatures"];
    for name in ["CubicSpline", "PPoly", "BSpline"] {
        let want = sigs[name]
            .as_array()
            .unwrap_or_else(|| panic!("no signature of {name}"));
        let Some(method) = iface.get_method_info(name) else {
            rep.fail(format!("{name}: not in the registry"));
            continue;
        };
        rep.expect(
            "registry",
            "parameter count",
            method.parameters.len() == want.len(),
            format!(
                "{name}: registry has {} parameters, SciPy {}",
                method.parameters.len(),
                want.len()
            ),
        );
        for (i, w) in want.iter().enumerate() {
            let Some(p) = method.parameters.get(i) else {
                continue;
            };
            let wn = text(w, "name");
            rep.expect(
                "registry",
                "parameter name/order",
                p.name == wn,
                format!("{name}[{i}]: {} vs {wn}", p.name),
            );
            let required = w["required"].as_bool().unwrap_or(false);
            rep.expect(
                "registry",
                "required flag",
                p.required == required,
                format!("{name}.{wn}: required {} vs {required}", p.required),
            );
            let want_default = w["default"]
                .as_str()
                .map(|s| s.trim_matches('\'').to_string());
            rep.expect(
                "registry",
                "default",
                p.default == want_default,
                format!(
                    "{name}.{wn}: default {:?} vs SciPy {:?}",
                    p.default, want_default
                ),
            );
        }
    }
    let report = iface.validate_compatibility();
    match report {
        Ok(r) => rep.expect(
            "registry",
            "scipy_version",
            r.scipy_version == "1.17.0",
            format!(
                "registry targets SciPy {}, the reference is 1.17.0",
                r.scipy_version
            ),
        ),
        Err(e) => rep.fail(format!("validate_compatibility: {e}")),
    }
    rep.print_and_assert("registry");
}

#[test]
fn compatibility_table_only_lists_real_scipy_names() {
    use scirs2_interpolate::scipy_compatibility::{ApiStatus, SciPyCompatibilityChecker};
    let data = data();
    let mut rep = Report::default();
    let names = &data["compat"]["scipy_names"];
    rep.expect(
        "compat",
        "interp2d was removed from SciPy",
        data["compat"]["interp2d_raises"].as_bool() == Some(true),
        "interp2d".to_string(),
    );
    let table = SciPyCompatibilityChecker::api_table();
    let mut seen = std::collections::BTreeSet::new();
    for e in table {
        rep.expect(
            "compat",
            "name exists in scipy.interpolate",
            names[e.scipy_name].as_bool() == Some(true),
            format!(
                "{} is not a name checked against SciPy 1.17.0",
                e.scipy_name
            ),
        );
        rep.expect(
            "compat",
            "name listed once",
            seen.insert(e.scipy_name),
            e.scipy_name.to_string(),
        );
        if e.status == ApiStatus::Verified {
            let path = format!(
                "{}/{}",
                env!("CARGO_MANIFEST_DIR"),
                e.reference_test
                    .unwrap_or("")
                    .split(',')
                    .next()
                    .unwrap_or("")
                    .trim()
            );
            rep.expect(
                "compat",
                "Verified entries cite an existing reference test",
                std::path::Path::new(&path).is_file(),
                format!("{}: {path}", e.scipy_name),
            );
        }
    }
    // every SciPy name of the generator list is either in the table or interp2d
    for (name, exists) in names.as_object().cloned().unwrap_or_default() {
        rep.expect(
            "compat",
            "every generator name is assessed",
            exists.as_bool() != Some(true) || seen.contains(name.as_str()) || name == "interp2d",
            name,
        );
    }
    let mut checker = SciPyCompatibilityChecker::new(Default::default());
    match checker.run_full_analysis() {
        Ok(report) => {
            let cov = &report.api_coverage;
            rep.expect(
                "compat",
                "total = table length",
                cov.total_scipy_functions == table.len(),
                format!("{} vs {}", cov.total_scipy_functions, table.len()),
            );
            rep.expect(
                "compat",
                "behaviour checks pass",
                report.behavior_validation.tests_failed == 0,
                format!("{:?}", report.behavior_validation.failed_tests),
            );
            for (module, coverage) in &cov.module_coverage {
                rep.expect(
                    "compat",
                    "module coverage is a fraction",
                    (0.0..=1.0).contains(coverage),
                    module.clone(),
                );
            }
        }
        Err(e) => rep.fail(format!("run_full_analysis: {e}")),
    }
    rep.print_and_assert("compatibility table");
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
