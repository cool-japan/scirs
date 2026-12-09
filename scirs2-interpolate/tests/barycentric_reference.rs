//! Reference test of barycentric polynomial interpolation against SciPy 1.17.0
//! (`scipy.interpolate.BarycentricInterpolator`) and against the exact interpolating
//! polynomial evaluated with mpmath 1.3.0 at 120 digits.
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_barycentric.py`:
//! the Runge function `1 / (1 + 25 x^2)` on equispaced nodes and on Chebyshev nodes of the
//! first and second kind, n = 5, 11, 21, 41; queries at every node, at midpoints, at
//! 1e-12 and 5e-15 from every node and on 61 equispaced points of [-1, 1].
//!
//! Rust API exercised: `advanced::barycentric::BarycentricInterpolator::new(x, y, order)`
//! with `order = n - 1` (the crate's `order` is the degree of a *local* polynomial through
//! the `order + 1` nearest nodes; `n - 1` selects all nodes and so the global interpolating
//! polynomial that SciPy builds), `evaluate`, `evaluate_array`, and
//! `make_barycentric_interpolator`, and the first derivative `derivative` /
//! `derivative_array` (SciPy: `BarycentricInterpolator.derivative(x, der=1)`).  There is no
//! Krogh interpolator in the crate (`src/barycentric.rs`, which has `BarycentricLagrange`,
//! is not reachable from `lib.rs`), so SciPy's `KroghInterpolator` is not compared.
//!
//! Tolerance (stated, justified).  Polynomial interpolation at high degree on equispaced
//! nodes is ill conditioned: rounding errors of relative size delta in the barycentric
//! weights or terms change the result by about `delta * sum_i |l_i(x)| |y_i - p(x)|`
//! (`cond` in the data file, which reaches ~1e10 at the ends of 41 equispaced nodes), with
//! `delta` of order `n * u`, `u = 2^-53`.  The bound used is
//!
//! `tol(x) = max(1e-12 * max|y|, 16 * (n + 1) * u * cond(x))`
//!
//! against the exact polynomial, and twice that against SciPy (both are allowed the
//! error).  The generator verifies that SciPy itself stays within this bound.  Evaluation
//! exactly at a node must return `y_i` bit for bit.
//!
//! The first derivative is judged the same way with `cond_d1(x) = sum_i |l_i'(x)| (|y_i| +
//! |p(x)|)` (`d1_cond` in the data file): `p'(x) = sum_i l_i'(x) y_i` is linear in the data,
//! so relative errors `delta ~ n u` in the data / weights / terms change it by at most
//! `delta * cond_d1`.  The floor is `1e-12 * max(max|y|, max|p'|)` over the query set of
//! the case, the scale of the derivative values themselves.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::barycentric::{
    make_barycentric_interpolator, BarycentricInterpolator,
};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/barycentric_reference.json");

const TOL_VALUE: f64 = 1e-12;
const UNIT_ROUNDOFF: f64 = 1.1102230246251565e-16;
const MIN_CASES: usize = 12;

fn cond_values(v: &Value) -> Vec<f64> {
    floats(v, "cond")
}

/// First derivative of the global polynomial against SciPy's `derivative(x, der=1)` and
/// the exact derivative (mpmath), including the points 1e-12 and 5e-15 from a node and the
/// nodes themselves.
#[test]
fn barycentric_derivative_matches_scipy_and_exact_polynomial() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let n = x.len();
        let q = floats(case, "query");
        let scipy = floats(case, "d1_scipy");
        let exact = floats(case, "d1_exact");
        let cond = floats(case, "d1_cond");
        let ys = max_abs(y.as_slice().unwrap_or(&[]))
            .max(max_abs(&exact))
            .max(1e-300);
        let q_arr = Array1::from_vec(q.clone());
        let kind_of = |i: usize| -> &'static str {
            if i < n {
                "node"
            } else if i < n + (n - 1) {
                "midpoint"
            } else if i < 2 * n + (n - 1) {
                "1e-12 from node"
            } else if i < 3 * n + (n - 1) {
                "5e-15 from node"
            } else {
                "dense grid"
            }
        };
        let tol_exact = |i: usize| -> f64 {
            (TOL_VALUE * ys).max(16.0 * (n as f64 + 1.0) * UNIT_ROUNDOFF * cond[i])
        };
        let interp = BarycentricInterpolator::new(&x.view(), &y.view(), n - 1)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let family = name.split('/').next().unwrap_or("?");
        let array = interp.derivative_array(&q_arr.view());
        let mut routes: Vec<(&str, Vec<Option<f64>>)> = vec![(
            "derivative",
            q.iter().map(|&qi| interp.derivative(qi).ok()).collect(),
        )];
        match array {
            Ok(v) => routes.push(("derivative_array", v.iter().map(|&t| Some(t)).collect())),
            Err(e) => rep.fail(format!("{name} derivative_array: {e}")),
        }
        for (route, values) in &routes {
            for (i, got) in values.iter().enumerate() {
                let loc = format!("{name} x={:e} ({})", q[i], kind_of(i));
                let Some(got) = *got else {
                    rep.fail(format!("{route} {loc}: derivative returned an error"));
                    continue;
                };
                let bucket = format!("{route} {family}/n{n}");
                rep.check(
                    &bucket,
                    &format!("d1 {} vs exact", kind_of(i)),
                    got,
                    exact[i],
                    tol_exact(i),
                    loc.clone(),
                );
                rep.check(
                    &bucket,
                    &format!("d1 {} vs SciPy", kind_of(i)),
                    got,
                    scipy[i],
                    2.0 * tol_exact(i),
                    loc,
                );
            }
        }
    }
    rep.print_and_assert("barycentric derivative vs SciPy / exact polynomial");
}

#[test]
fn barycentric_matches_scipy_and_exact_polynomial() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();

    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let n = x.len();
        let q = floats(case, "query");
        let scipy = floats(case, "scipy");
        let exact = floats(case, "exact");
        let cond = cond_values(case);
        assert_eq!(
            q.len(),
            n + (n - 1) + n + n + 61,
            "unexpected query layout in {name}"
        );
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        let q_arr = Array1::from_vec(q.clone());
        let kind_of = |i: usize| -> &'static str {
            if i < n {
                "node"
            } else if i < n + (n - 1) {
                "midpoint"
            } else if i < 2 * n + (n - 1) {
                "1e-12 from node"
            } else if i < 3 * n + (n - 1) {
                "5e-15 from node"
            } else {
                "dense grid"
            }
        };
        let tol_exact = |i: usize| -> f64 {
            (TOL_VALUE * ys).max(16.0 * (n as f64 + 1.0) * UNIT_ROUNDOFF * cond[i])
        };

        let interp = match BarycentricInterpolator::new(&x.view(), &y.view(), n - 1) {
            Ok(b) => b,
            Err(e) => {
                rep.fail(format!(
                    "{name}: BarycentricInterpolator::new(order = {}) failed: {e}",
                    n - 1
                ));
                continue;
            }
        };
        let family = name.split('/').next().unwrap_or("?");

        let mut results: Vec<(&str, Vec<Option<f64>>)> = Vec::new();
        let pointwise: Vec<Option<f64>> = q
            .iter()
            .map(|&qi| match interp.evaluate(qi) {
                Ok(v) => Some(v),
                Err(e) => {
                    rep.fail(format!("{name} evaluate x={qi:e}: {e}"));
                    None
                }
            })
            .collect();
        results.push(("evaluate", pointwise));
        match interp.evaluate_array(&q_arr.view()) {
            Ok(v) => results.push(("evaluate_array", v.iter().map(|&t| Some(t)).collect())),
            Err(e) => rep.fail(format!("{name} evaluate_array: {e}")),
        }
        match make_barycentric_interpolator(&x.view(), &y.view(), n - 1) {
            Ok(b) => {
                let v: Vec<Option<f64>> = q.iter().map(|&qi| b.evaluate(qi).ok()).collect();
                results.push(("make_barycentric_interpolator", v));
            }
            Err(e) => rep.fail(format!("{name} make_barycentric_interpolator: {e}")),
        }

        for (route, values) in &results {
            for (i, got) in values.iter().enumerate() {
                let Some(got) = *got else { continue };
                let loc = format!("{name} x={:e} ({})", q[i], kind_of(i));
                let bucket = format!("{route} {family}/n{n}");
                if i < n {
                    // exactly at a node the node value must come back unchanged
                    rep.check(&bucket, "node: y_i exactly", got, y[i], 0.0, loc.clone());
                }
                rep.check(
                    &bucket,
                    &format!("{} vs exact", kind_of(i)),
                    got,
                    exact[i],
                    tol_exact(i),
                    loc.clone(),
                );
                rep.check(
                    &bucket,
                    &format!("{} vs SciPy", kind_of(i)),
                    got,
                    scipy[i],
                    2.0 * tol_exact(i),
                    loc,
                );
            }
        }
    }
    rep.print_and_assert("barycentric vs SciPy / exact polynomial");
}

/// Only the global polynomial (`order = n - 1`) is comparable with SciPy.  The same data
/// with a lower `order` must still reproduce the nodes exactly.
#[test]
fn barycentric_local_order_reproduces_nodes() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    let mut orders_seen: BTreeMap<usize, usize> = BTreeMap::new();
    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        for order in [1usize, 3, 4] {
            if x.len() <= order {
                continue;
            }
            *orders_seen.entry(order).or_default() += 1;
            match BarycentricInterpolator::new(&x.view(), &y.view(), order) {
                Ok(b) => {
                    for i in 0..x.len() {
                        match b.evaluate(x[i]) {
                            Ok(v) => rep.check(
                                &format!("order {order}"),
                                "node: y_i exactly",
                                v,
                                y[i],
                                0.0,
                                format!("{name} node {i}"),
                            ),
                            Err(e) => rep.fail(format!("{name} order {order} node {i}: {e}")),
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name} order {order}: {e}")),
            }
        }
    }
    assert!(!orders_seen.is_empty());
    rep.print_and_assert("barycentric local orders at nodes");
}

/// Coincident nodes have no barycentric weights and must be rejected, not papered over
/// (the old code replaced the weight by 1e14 when nodes were closer than 1e-14).
#[test]
fn coincident_nodes_are_rejected() {
    for order in [0usize, 1, 2] {
        let x = Array1::from_vec(vec![0.0, 1.0, 1.0, 3.0]);
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            BarycentricInterpolator::new(&x.view(), &y.view(), order).is_err(),
            "duplicate node accepted for order {order}"
        );
        // duplicates anywhere in the input, not only adjacent ones
        let x = Array1::from_vec(vec![3.0, 0.5, 1.0, 0.5]);
        assert!(BarycentricInterpolator::new(&x.view(), &y.view(), order).is_err());
    }
    let x = Array1::from_vec(vec![0.0, f64::NAN, 1.0]);
    let y = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    assert!(BarycentricInterpolator::new(&x.view(), &y.view(), 2).is_err());
}

/// The barycentric weights and the formula involve no absolute length: scaling the nodes by
/// a power of two (here 2^+-600, whose naive weight products 1/prod(x_i - x_j) of 41 nodes
/// would overflow / underflow by hundreds of orders of magnitude) must reproduce the
/// values bit for bit and scale the derivative exactly; shifting the nodes by a number
/// that keeps all differences exact (a multiple of the node spacing grid) must as well.
/// Nodes 1e-14 or less apart (the old code's "coincident" radius) must interpolate
/// correctly.
#[test]
fn barycentric_is_invariant_under_scaling_and_shifting() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut checked = 0usize;
    for case in section(&data, "cases", MIN_CASES) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let q = floats(case, "query");
        let n = x.len();
        let base = BarycentricInterpolator::new(&x.view(), &y.view(), n - 1)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let w_base = base.weights();
        for k in [-600i32, -40, 40, 600] {
            let s = 2.0_f64.powi(k);
            let xs: Array1<f64> = x.iter().map(|v| v * s).collect();
            let scaled = BarycentricInterpolator::new(&xs.view(), &y.view(), n - 1)
                .unwrap_or_else(|e| panic!("{name} scaled by 2^{k}: {e}"));
            let w = scaled.weights();
            for i in 0..n {
                assert_eq!(
                    w[i].to_bits(),
                    w_base[i].to_bits(),
                    "{name}: weights not invariant under x -> 2^{k} x"
                );
            }
            for &qi in &q {
                let want = base.evaluate(qi).unwrap_or_else(|e| panic!("{name}: {e}"));
                let got = scaled
                    .evaluate(qi * s)
                    .unwrap_or_else(|e| panic!("{name} 2^{k}: {e}"));
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{name} x={qi:e} 2^{k}: {got:e} vs {want:e}"
                );
                let want_d = base
                    .derivative(qi)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let got_d = scaled
                    .derivative(qi * s)
                    .unwrap_or_else(|e| panic!("{name} 2^{k} d1: {e}"));
                // d/dx scales with 1/s; compare after undoing it (exact for powers of two
                // unless the derivative leaves the normal range, which these do not)
                assert_eq!(
                    (got_d / (1.0 / s)).to_bits(),
                    want_d.to_bits(),
                    "{name} x={qi:e} 2^{k} derivative: {got_d:e} vs {want_d:e}"
                );
                checked += 2;
            }
        }
    }
    assert!(checked > 1000);

    // shift by a multiple of the grid: nodes j/8 on [0, 5] shifted by 4096 keep exact differences
    let x0: Vec<f64> = (0..41).map(|j| f64::from(j) / 8.0).collect();
    let y0: Vec<f64> = x0.iter().map(|v| (v * 0.7).sin()).collect();
    let xa = Array1::from_vec(x0.clone());
    let ya = Array1::from_vec(y0);
    let xb: Array1<f64> = x0.iter().map(|v| v + 4096.0).collect();
    let a = BarycentricInterpolator::new(&xa.view(), &ya.view(), 40).expect("a");
    let b = BarycentricInterpolator::new(&xb.view(), &ya.view(), 40).expect("b");
    for t in 0..200 {
        let q = 0.0123 + f64::from(t) * 0.0251;
        // q is rounded once, then shifted exactly: use the shifted-rounded query on both sides
        let qb = q + 4096.0;
        let qa = qb - 4096.0;
        let va = a.evaluate(qa).expect("va");
        let vb = b.evaluate(qb).expect("vb");
        assert_eq!(va.to_bits(), vb.to_bits(), "shift: x={qa:e}");
    }

    // distances to a node at which w_j / (x - x_j) is not even representable: the formula's
    // limit (the node value) and the exact derivative of p(x) = 2 + 1.5 x + 0.5 x^2 are returned
    let xq = Array1::from_vec(vec![-1.0, 0.0, 1.0]);
    let yq = Array1::from_vec(vec![1.0, 2.0, 4.0]);
    let quad = BarycentricInterpolator::new(&xq.view(), &yq.view(), 2).expect("quadratic");
    for tiny_dist in [1e-300, 1e-320, 5e-324] {
        let v = quad.evaluate(tiny_dist).expect("value next to a node");
        assert_eq!(v, 2.0, "value at {tiny_dist:e}");
        let d = quad
            .derivative(tiny_dist)
            .expect("derivative next to a node");
        assert!(
            (d - 1.5_f64).abs() <= 1e-15,
            "derivative at {tiny_dist:e}: {d:e}"
        );
    }

    // nodes closer than 1e-14: the data is the exact quadratic 1 + 2 (x - c) + 3 (x - c)^2
    // sampled at three nodes 4e-15 apart; the interpolant must reproduce it.
    let c = 0.25_f64;
    let h = 2.0_f64.powi(-48); // ~3.6e-15
    let nodes = Array1::from_vec(vec![c, c + h, c + 2.0 * h]);
    let vals: Array1<f64> = nodes
        .iter()
        .map(|&v| 1.0 + 2.0 * (v - c) + 3.0 * (v - c) * (v - c))
        .collect();
    let tiny = BarycentricInterpolator::new(&nodes.view(), &vals.view(), 2).expect("tiny spacing");
    let probe = c + 0.5 * h;
    let want = 1.0 + 2.0 * (probe - c) + 3.0 * (probe - c) * (probe - c);
    let got = tiny.evaluate(probe).expect("probe");
    assert!(
        (got - want).abs() <= 4.0 * f64::EPSILON,
        "tiny spacing: {got:e} vs {want:e}"
    );
    let d = tiny.derivative(probe).expect("probe derivative");
    assert!((d - 2.0).abs() <= 1e-12, "tiny spacing derivative {d:e}");
}

/// `weights()` returns the weights of the global polynomial, in input order, up to the
/// documented normalisation: `w_i * prod_{j != i} (x_i - x_j)` must be the same positive
/// number for every i.  Checked on shuffled Chebyshev nodes (well conditioned) -- the
/// order of the input must not matter -- and for a local order.
#[test]
fn weights_are_the_barycentric_weights_in_input_order() {
    let n = 9usize;
    let x: Vec<f64> = (0..n)
        .map(|k| (std::f64::consts::PI * (2.0 * k as f64 + 1.0) / (2.0 * n as f64)).cos())
        .collect();
    let y: Vec<f64> = x.iter().map(|v| 1.0 / (1.0 + 25.0 * v * v)).collect();
    let xa = Array1::from_vec(x.clone());
    let ya = Array1::from_vec(y.clone());
    for order in [n - 1, 3] {
        let b = BarycentricInterpolator::new(&xa.view(), &ya.view(), order).expect("new");
        let w = b.weights();
        assert_eq!(w.len(), n);
        let mut factors = Vec::new();
        for i in 0..n {
            let prod: f64 = (0..n).filter(|&j| j != i).map(|j| x[i] - x[j]).product();
            factors.push(w[i] * prod);
        }
        let first = factors[0];
        assert!(first > 0.0);
        for f in &factors {
            assert!(
                (f - first).abs() <= 1e-12 * first.abs(),
                "w_i * prod differs: {f:e} vs {first:e}"
            );
        }
        let wmax = w.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            (0.5..1.0).contains(&wmax),
            "largest weight {wmax} not in [1/2, 1)"
        );
    }
    // the same nodes in another order give the interpolant at the same values
    let rev_x: Vec<f64> = x.iter().rev().copied().collect();
    let rev_y: Vec<f64> = y.iter().rev().copied().collect();
    let r = BarycentricInterpolator::new(
        &Array1::from_vec(rev_x).view(),
        &Array1::from_vec(rev_y).view(),
        n - 1,
    )
    .expect("reversed");
    let f = BarycentricInterpolator::new(&xa.view(), &ya.view(), n - 1).expect("forward");
    for t in 0..50 {
        let q = -0.97 + 0.0391 * f64::from(t);
        assert_eq!(
            f.evaluate(q).expect("f").to_bits(),
            r.evaluate(q).expect("r").to_bits()
        );
    }
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "other": [] });
    let _ = section(&data, "cases", MIN_CASES);
}

#[test]
#[should_panic(expected = "expected at least")]
fn short_section_is_a_failure() {
    let data: Value = serde_json::json!({ "cases": [1, 2] });
    let _ = section(&data, "cases", MIN_CASES);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "cases", MIN_CASES);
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
