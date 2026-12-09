//! Accuracy of `BSpline::evaluate` and `BSpline::integrate` relative to the sums of absolute
//! values (review findings P1 and P2 of verification pass 5, 2026-12-08).
//!
//! Reference: `scripts/reference_values/gen_interpolate_bspline_accuracy.py` (the exact piecewise
//! polynomial, mpmath at 200 digits, rounded once).
//!
//! * Values: `|evaluate(x) - S(x)| <= (5k + 1) u absval(x) + 16 * 2^-1074`, `u` the unit
//!   roundoff and `absval` de Boor's recurrence on `|c|` with `|weights|` (inside the base
//!   interval `sum_i |c_i| B_i(x)`): each de Boor level forms `alpha` and `beta` from two
//!   differences and a quotient (3 roundings each), a product and a sum.  (With the old
//!   complementary weight `1 - alpha` a weight near zero kept an absolute error `u`.)
//! * Integrals over intervals whose ends lie on one knot interval or on two neighbouring ones,
//!   from `b - a = 1e-13 * span` down to one ulp: `|integrate(a, b) - I| <= (8k + 6) u T + 16 *
//!   2^-1074` with `T` the sum of the absolute Taylor terms of the formula the crate uses
//!   (see the generator).  (The old difference of two antiderivative values lost
//!   `u * (knot interval) / (b - a)`.)
//! * Single precision: the two reproducers of the review with `BSpline<f32>`.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::bspline::{BSpline, ExtrapolateMode};
use scirs2_interpolate::InterpolateError;
use serde_json::Value;

const REFERENCE: &str = include_str!("data/bspline_accuracy_reference.json");
const FLOOR: f64 = 16.0 * f64::from_bits(1);

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|_| panic!("bad number {v}"))
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(num)
        .collect()
}

fn pow2(v: &Value) -> f64 {
    match v.as_str() {
        Some("-inf") => 0.0,
        Some(s) => s
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("bad log2 {s}"))
            .exp2(),
        None => panic!("not a string: {v}"),
    }
}

fn spline(case: &Value) -> (BSpline<f64>, usize) {
    let t = Array1::from_vec(nums(&case["t"]));
    let c = Array1::from_vec(nums(&case["c"]));
    let k = case["k"].as_u64().unwrap_or_else(|| panic!("k")) as usize;
    let s = BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Extrapolate)
        .unwrap_or_else(|e| panic!("BSpline::new: {e}"));
    (s, k)
}

fn data() -> Value {
    serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"))
}

#[test]
fn evaluate_is_accurate_relative_to_the_sum_of_absolute_terms() {
    let d = data();
    let u = f64::EPSILON / 2.0;
    let (mut checks, mut worst) = (0usize, 0.0f64);
    let mut failures = Vec::new();
    for case in d["values"].as_array().unwrap_or_else(|| panic!("values")) {
        let name = case["name"].as_str().unwrap_or("?");
        let (s, k) = spline(case);
        for row in case["rows"].as_array().unwrap_or_else(|| panic!("rows")) {
            let x = num(&row[0]);
            let want = num(&row[1]);
            let tol = (5 * k + 1) as f64 * u * pow2(&row[2]) + FLOOR;
            checks += 1;
            match s.evaluate(x) {
                Ok(v) => {
                    let err = (v - want).abs();
                    worst = worst.max(err / tol);
                    if err.is_nan() || err > tol {
                        failures.push(format!("{name}: evaluate({x:e}) = {v:e}, want {want:e}, error {err:e} > {tol:e}"));
                    }
                }
                Err(e) => failures.push(format!("{name}: evaluate({x:e}): {e}")),
            }
        }
    }
    println!(
        "evaluate accuracy: {checks} checks, {} failed, worst error / bound {worst:.3e}",
        failures.len()
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(
        checks > 500 && failures.is_empty(),
        "{} failures",
        failures.len()
    );
}

#[test]
fn short_integrals_are_accurate_relative_to_the_sum_of_absolute_terms() {
    let d = data();
    let u = f64::EPSILON / 2.0;
    let (mut checks, mut worst) = (0usize, 0.0f64);
    let mut failures = Vec::new();
    for case in d["integrals"]
        .as_array()
        .unwrap_or_else(|| panic!("integrals"))
    {
        let name = case["name"].as_str().unwrap_or("?");
        let (s, k) = spline(case);
        for row in case["rows"].as_array().unwrap_or_else(|| panic!("rows")) {
            let (a, b) = (num(&row[0]), num(&row[1]));
            let want = num(&row[2]);
            let tol = (8 * k + 6) as f64 * u * pow2(&row[3]) + FLOOR;
            checks += 1;
            match s.integrate(a, b) {
                Ok(v) => {
                    let err = (v - want).abs();
                    worst = worst.max(err / tol);
                    if err.is_nan() || err > tol {
                        failures.push(format!(
                            "{name}: integrate({a:e}, {b:e}) = {v:e}, want {want:e}, error {err:e} > {tol:e}"
                        ));
                    }
                }
                Err(e) => failures.push(format!("{name}: integrate({a:e}, {b:e}): {e}")),
            }
        }
    }
    println!(
        "short-integral accuracy: {checks} checks, {} failed, worst error / bound {worst:.3e}",
        failures.len()
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(
        checks > 1000 && failures.is_empty(),
        "{} failures",
        failures.len()
    );
}

#[test]
fn single_precision_reproducers() {
    let d = data();
    let u32_ = f32::EPSILON as f64 / 2.0;
    for case in d["f32"].as_array().unwrap_or_else(|| panic!("f32")) {
        let name = case["name"].as_str().unwrap_or("?");
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("k")) as usize;
        // every input is a single-precision number (exact conversion)
        let t: Array1<f32> = nums(&case["t"]).iter().map(|&v| v as f32).collect();
        let c: Array1<f32> = nums(&case["c"]).iter().map(|&v| v as f32).collect();
        let s = BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Extrapolate)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let s64 = spline(case).0;
        let want = num(&case["exact"]);
        let abs = pow2(&case["abs_log2"]);
        match case["kind"].as_str() {
            Some("value") => {
                let x = num(&case["x"]);
                let tol32 = (5 * k + 1) as f64 * u32_ * abs + f32::EPSILON as f64 * want.abs();
                let got = s
                    .evaluate(x as f32)
                    .unwrap_or_else(|e| panic!("{name}: {e}")) as f64;
                assert!(
                    (got - want).abs() <= tol32,
                    "{name}: f32 {got} vs exact {want} (bound {tol32})"
                );
                let tol64 = (5 * k + 1) as f64 * (f64::EPSILON / 2.0) * abs + FLOOR;
                let got = s64.evaluate(x).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    (got - want).abs() <= tol64,
                    "{name}: f64 {got} vs exact {want} (bound {tol64})"
                );
            }
            Some("integral") => {
                let (a, b) = (num(&case["a"]), num(&case["b"]));
                let tol64 = (8 * k + 6) as f64 * (f64::EPSILON / 2.0) * abs + FLOOR;
                let got = s64
                    .integrate(a, b)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    (got - want).abs() <= tol64,
                    "{name}: f64 {got:e} vs exact {want:e} (bound {tol64:e})"
                );
                let r = s.integrate(a as f32, b as f32);
                if case["f32_overflows"].as_bool().unwrap_or(false) {
                    assert!(
                        matches!(r, Err(InterpolateError::Overflow { .. })),
                        "{name}: f32 integral beyond f32::MAX must be Overflow, got {r:?}"
                    );
                } else {
                    let got = r.unwrap_or_else(|e| panic!("{name}: {e}")) as f64;
                    let tol32 = (8 * k + 6) as f64 * u32_ * abs + f32::EPSILON as f64 * want.abs();
                    assert!(
                        (got - want).abs() <= tol32,
                        "{name}: f32 {got:e} vs exact {want:e}"
                    );
                }
            }
            other => panic!("{name}: unknown kind {other:?}"),
        }
    }
}

/// Review D8: integrals in `Extrapolate` mode that reach from outside into (or across) the base
/// interval.  Bound `(8k + 6) u (T + I) + floor`: `T` the absolute Taylor terms of the pieces the
/// crate expands (the parts outside at the end knot), `I` the integral of `sum |c_m| B_m` over
/// the part where the spread formula is used.  Outcome classes from the exact value: a finite
/// value where the exact integral overflows, or `Overflow` where it is representable, is a
/// failure (f64 and, for single-precision data, f32).
#[test]
fn integrals_reaching_outside_the_base_interval() {
    let d = data();
    let mut checks = 0usize;
    let mut worst = [0.0f64; 2];
    let mut classes = std::collections::BTreeMap::<String, usize>::new();
    let mut failures = Vec::new();
    for case in d["outside"].as_array().unwrap_or_else(|| panic!("outside")) {
        let name = case["name"].as_str().unwrap_or("?");
        let (s64, k) = spline(case);
        let single = case["f32"].as_bool().unwrap_or(false);
        let s32 = if single {
            let t: Array1<f32> = nums(&case["t"]).iter().map(|&v| v as f32).collect();
            let c: Array1<f32> = nums(&case["c"]).iter().map(|&v| v as f32).collect();
            Some(
                BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Extrapolate)
                    .unwrap_or_else(|e| panic!("{name}: {e}")),
            )
        } else {
            None
        };
        for row in case["rows"].as_array().unwrap_or_else(|| panic!("rows")) {
            let (a, b) = (num(&row[0]), num(&row[1]));
            let scale = pow2(&row[4]) + pow2(&row[5]);
            // f64
            checks += 1;
            let tol = (8 * k + 6) as f64 * (f64::EPSILON / 2.0) * scale + FLOOR;
            let loc = format!("{name}: f64 integrate({a:e}, {b:e})");
            match (row[2].as_str(), s64.integrate(a, b)) {
                (Some("overflow"), Err(InterpolateError::Overflow { .. })) => {
                    *classes
                        .entry("f64 overflow -> Overflow".into())
                        .or_insert(0) += 1;
                }
                (Some("overflow"), other) => {
                    failures.push(format!("{loc}: exact overflows, got {other:?}"))
                }
                (_, Ok(v)) => {
                    let want = num(&row[2]);
                    let err = (v - want).abs();
                    worst[0] = worst[0].max(err / tol);
                    *classes.entry("f64 value".into()).or_insert(0) += 1;
                    if err.is_nan() || err > tol {
                        failures.push(format!(
                            "{loc} = {v:e}, want {want:e}, error {err:e} > {tol:e}"
                        ));
                    }
                }
                (_, Err(e)) => failures.push(format!("{loc}: {e}")),
            }
            // f32
            if let Some(s32) = &s32 {
                checks += 1;
                let u32_ = f32::EPSILON as f64 / 2.0;
                let tol = (8 * k + 6) as f64 * u32_ * scale + 16.0 * f32::from_bits(1) as f64;
                let loc = format!("{name}: f32 integrate({a:e}, {b:e})");
                match (row[3].as_str(), s32.integrate(a as f32, b as f32)) {
                    (Some("overflow"), Err(InterpolateError::Overflow { .. })) => {
                        *classes
                            .entry("f32 overflow -> Overflow".into())
                            .or_insert(0) += 1;
                    }
                    (Some("overflow"), other) => {
                        failures.push(format!("{loc}: exact beyond f32::MAX, got {other:?}"))
                    }
                    (_, Ok(v)) => {
                        let want = num(&row[2]);
                        // the rounding of the exact value to f32 comes on top of the bound
                        let tol = tol + f32::EPSILON as f64 * want.abs();
                        let err = (v as f64 - want).abs();
                        worst[1] = worst[1].max(err / tol);
                        *classes.entry("f32 value".into()).or_insert(0) += 1;
                        if err.is_nan() || err > tol {
                            failures.push(format!(
                                "{loc} = {v:e}, want {want:e}, error {err:e} > {tol:e}"
                            ));
                        }
                    }
                    (_, Err(e)) => failures.push(format!("{loc}: {e}")),
                }
            }
        }
    }
    println!(
        "outside integrals: {checks} checks, {} failed, worst error / bound f64 {:.3e}, f32 {:.3e}; classes {classes:?}",
        failures.len(),
        worst[0],
        worst[1]
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(
        checks > 300 && failures.is_empty(),
        "{} failures",
        failures.len()
    );
}

/// The periodic argument reduction is exact: a degree-0 spline on t = 0..7 with alternating
/// coefficients takes at x + 7m the value of x (the exact remainder, not a rounded quotient),
/// and for integer data any number of periods away gives the bits of the reduced argument;
/// periodic integrals shifted by whole periods are unchanged.
#[test]
fn periodic_reduction_is_exact() {
    fn run<T>()
    where
        T: scirs2_core::numeric::Float
            + scirs2_core::numeric::FromPrimitive
            + std::fmt::Debug
            + std::fmt::Display
            + std::ops::AddAssign
            + std::ops::SubAssign
            + std::ops::MulAssign
            + std::ops::DivAssign
            + std::ops::RemAssign,
    {
        let f = |v: f64| T::from_f64(v).unwrap_or_else(T::nan);
        let t: Array1<T> = (0..8).map(|i| f(i as f64)).collect();
        let c: Array1<T> = (0..7)
            .map(|i| f(if i % 2 == 0 { 1.0 } else { -1.0 }))
            .collect();
        let s0 = BSpline::new(&t.view(), &c.view(), 0, ExtrapolateMode::Periodic)
            .unwrap_or_else(|e| panic!("{e}"));
        // x -> reduced point -> value c[floor(reduced)]
        for (x, reduced) in [
            (-6.0, 1.0),
            (-16.0, 5.0),
            (13.0, 6.0),
            (8.0, 1.0),
            (7_000_003.0, 3.0),
            (-7_000_003.0, 4.0),
            (7.0, 0.0),
            (-0.5, 6.5),
        ] {
            let want = if (reduced as usize).is_multiple_of(2) {
                f(1.0)
            } else {
                f(-1.0)
            };
            let got = s0.evaluate(f(x)).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(got, want, "degree 0: evaluate({x}) (= {reduced} mod 7)");
        }
        // cubic on integer knots: shifts by whole periods give the bits of the reduced argument
        let tk: Array1<T> = [
            -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
        ]
        .iter()
        .map(|&v| f(v))
        .collect();
        let ck: Array1<T> = (0..10).map(|i| f(((3 * i) % 7) as f64 - 2.5)).collect();
        let s3 = BSpline::new(&tk.view(), &ck.view(), 3, ExtrapolateMode::Periodic)
            .unwrap_or_else(|e| panic!("{e}"));
        // base interval [0, 7)
        for &x in &[0.25, 1.5, 3.0, 6.75] {
            let base = s3.evaluate(f(x)).unwrap_or_else(|e| panic!("{e}"));
            for m in [-1000.0, -3.0, -1.0, 1.0, 2.0, 50.0, 1000.0] {
                let got = s3
                    .evaluate(f(x + 7.0 * m))
                    .unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(
                    got.to_f64(),
                    base.to_f64(),
                    "cubic: evaluate({x} + 7 * {m})"
                );
            }
            let ib = s3
                .integrate(f(x), f(x + 2.0))
                .unwrap_or_else(|e| panic!("{e}"));
            for m in [-5.0, 3.0] {
                let got = s3
                    .integrate(f(x + 7.0 * m), f(x + 2.0 + 7.0 * m))
                    .unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(
                    got.to_f64(),
                    ib.to_f64(),
                    "cubic: integrate shifted by {m} periods"
                );
            }
        }
    }
    run::<f64>();
    run::<f32>();
}
