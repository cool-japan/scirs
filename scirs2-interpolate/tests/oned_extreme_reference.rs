//! PCHIP, Akima / makima and the cubic spline (natural, not-a-knot) on knot vectors with
//! gaps of 1e-300, 1e-310 (subnormal) and 5e-324 (the smallest subnormal) and data of size
//! 1e300, 1e-300 and 1 (review finding: NaN returned together with `Ok`).
//!
//! Reference: the SciPy 1.17.0 algorithms (`PchipInterpolator`, `Akima1DInterpolator`,
//! `CubicSpline`) evaluated in mpmath at 80 digits by
//! `scripts/reference_values/gen_interpolate_oned_extreme.py` (float64 SciPy cannot be the
//! reference here: it produces inf / NaN for these inputs; the generator checks the mpmath
//! implementation against SciPy for ordinary input).
//!
//! Contract checked (the knot slopes of these cases reach about 1e623, far outside the range, and
//! are held in extended-exponent form by the library):
//! * construction succeeds for every case;
//! * where the table holds a number, the call returns it: values within `1e-12 max|y|`, first
//!   derivatives within `1e-10 max|y'|` (`max` over the representable derivatives of the
//!   case's queries);
//! * where the table holds "overflow" (the exact result exceeds the largest double), the call
//!   returns `InterpolateError::Overflow`;
//! * no other error, and never a wrong or non-finite `Ok`.
//!
//! (Until 2026-12-08 this test accepted any explicit error for the cases whose slopes are not
//! representable; the values of those cases are ordinary numbers and are now required.)
//!
//! API: `PchipInterpolator::{new, evaluate}`, `AkimaSpline::{new, new_makima, evaluate,
//! derivative}`, `CubicSpline::{new, new_not_a_knot, evaluate, derivative}`.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::akima::AkimaSpline;
use scirs2_interpolate::interp1d::pchip::PchipInterpolator;
use scirs2_interpolate::spline::CubicSpline;
use scirs2_interpolate::InterpolateError;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/oned_extreme_reference.json");
const TOL_VALUE: f64 = 1e-12;
const TOL_DERIVATIVE: f64 = 1e-10;

fn floats(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| {
            e.as_str()
                .unwrap_or_else(|| panic!("{key}: not a string"))
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("{key}: bad number"))
        })
        .collect()
}

/// `None` for the table entry "overflow"
fn expected(v: &Value, key: &str) -> Vec<Option<f64>> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| match e.as_str() {
            Some("overflow") => None,
            Some(s) => Some(
                s.parse::<f64>()
                    .unwrap_or_else(|_| panic!("{key}: bad number")),
            ),
            None => panic!("{key}: not a string"),
        })
        .collect()
}

#[derive(Default)]
struct Report {
    checks: usize,
    overflow_reported: usize,
    failures: Vec<String>,
    worst: BTreeMap<String, f64>,
}

impl Report {
    fn check(
        &mut self,
        bucket: &str,
        got: Result<f64, InterpolateError>,
        want: Option<f64>,
        tol: f64,
        loc: String,
    ) {
        self.checks += 1;
        match (got, want) {
            (Err(InterpolateError::Overflow { .. }), None) => self.overflow_reported += 1,
            (Err(e), None) => self
                .failures
                .push(format!("{loc}: expected Overflow, got the error {e:?}")),
            (Err(e), Some(w)) => self.failures.push(format!(
                "{loc}: unexpected error {e:?}, the result {w:e} is representable"
            )),
            (Ok(g), None) => self
                .failures
                .push(format!("{loc}: expected overflow, got Ok({g:e})")),
            (Ok(g), Some(w)) => {
                if !g.is_finite() {
                    self.failures.push(format!("{loc}: non-finite {g} with Ok"));
                    return;
                }
                let err = (g - w).abs();
                let e = self.worst.entry(bucket.to_string()).or_insert(0.0);
                *e = e.max(err / tol.max(f64::MIN_POSITIVE));
                if err > tol {
                    self.failures.push(format!(
                        "{loc}: got {g:e}, want {w:e}, error {err:e} > {tol:e}"
                    ));
                }
            }
        }
    }
}

fn max_abs_opt(v: &[Option<f64>]) -> f64 {
    v.iter().flatten().fold(0.0f64, |m, t| m.max(t.abs()))
}

#[test]
fn extreme_gaps_and_scales_agree_with_the_mpmath_reference() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= 45, "reference table too small");
    let mut rep = Report::default();
    let mut representable_cases = 0usize;
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let kind = case["kind"].as_str().unwrap_or("?");
        let representable = case["representable"].as_bool().unwrap_or(false);
        representable_cases += usize::from(representable);
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let q = floats(case, "query");
        let want = expected(case, "value");
        let want_d = expected(case, "deriv");
        let ymax = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tol_v = TOL_VALUE * ymax;
        let tol_d = TOL_DERIVATIVE * max_abs_opt(&want_d).max(f64::MIN_POSITIVE);

        // (evaluate, derivative) closures per type; a construction error fails every check of
        // the case
        type Eval = Box<dyn Fn(f64) -> Result<f64, InterpolateError>>;
        let (eval, deriv): (Result<Eval, String>, Option<Result<Eval, String>>) = match kind {
            "pchip" => {
                let r = PchipInterpolator::new(&x.view(), &y.view(), false)
                    .map(|p| Box::new(move |v: f64| p.evaluate(v)) as Eval)
                    .map_err(|e| e.to_string());
                (r, None)
            }
            "akima" | "makima" => {
                let build = |s: &Array1<f64>, t: &Array1<f64>| {
                    if kind == "akima" {
                        AkimaSpline::new(&s.view(), &t.view())
                    } else {
                        AkimaSpline::new_makima(&s.view(), &t.view())
                    }
                };
                let a = build(&x, &y);
                let b = build(&x, &y);
                (
                    a.map(|p| Box::new(move |v: f64| p.evaluate(v)) as Eval)
                        .map_err(|e| e.to_string()),
                    Some(
                        b.map(|p| Box::new(move |v: f64| p.derivative(v)) as Eval)
                            .map_err(|e| e.to_string()),
                    ),
                )
            }
            _ => {
                let build = || {
                    if kind == "natural" {
                        CubicSpline::new(&x.view(), &y.view())
                    } else {
                        CubicSpline::new_not_a_knot(&x.view(), &y.view())
                    }
                };
                (
                    build()
                        .map(|p| Box::new(move |v: f64| p.evaluate(v)) as Eval)
                        .map_err(|e| e.to_string()),
                    Some(
                        build()
                            .map(|p| Box::new(move |v: f64| p.derivative(v)) as Eval)
                            .map_err(|e| e.to_string()),
                    ),
                )
            }
        };
        for (i, &qi) in q.iter().enumerate() {
            let loc = format!("{name} q={qi:e}");
            let failed = |e: &String| {
                Err(InterpolateError::ComputationError(format!(
                    "construction failed: {e}"
                )))
            };
            let g = match &eval {
                Ok(f) => f(qi),
                Err(e) => failed(e),
            };
            rep.check(kind, g, want[i], tol_v, format!("{loc} value"));
            if let Some(d) = &deriv {
                let g = match d {
                    Ok(f) => f(qi),
                    Err(e) => failed(e),
                };
                rep.check(
                    &format!("{kind} derivative"),
                    g,
                    want_d[i],
                    tol_d,
                    format!("{loc} derivative"),
                );
            }
        }
    }
    println!(
        "{} checks, {} results beyond the range reported as Overflow, {} cases with representable slopes of {}, {} failures",
        rep.checks,
        rep.overflow_reported,
        representable_cases,
        cases.len(),
        rep.failures.len()
    );
    for (k, v) in &rep.worst {
        println!("  worst error / tol  {k}: {v:.3e}");
    }
    for f in rep.failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(representable_cases >= 15);
    assert!(rep.failures.is_empty(), "{} failures", rep.failures.len());
}
