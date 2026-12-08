//! `BarycentricInterpolator` on nodes spread over +-1e6, on clustered nodes (gaps 1e-12 ..
//! 1e4), on nodes with gaps of 1e-300 / 1e-310 (subnormal) / 5e-324, and on data of size
//! 1e300, 1e-300 and 1e6 (review finding: +-inf / NaN returned together with `Ok`).
//!
//! Reference: the exact interpolating polynomial through the double-precision nodes and
//! values, evaluated by mpmath at 400 digits (generator
//! `scripts/reference_values/gen_interpolate_barycentric_wide.py`).  Where the exact value
//! (or derivative) lies outside the double range the table says `"overflow"` and the Rust
//! call must return an `Err`; everywhere else it must return the value within
//!
//! `tol = 16 (n + 1) u cond(q)`,  `u = 2^-53`,
//!
//! the bound used by `barycentric_reference.rs` (`cond` = `sum_i |l_i(q)| (|y_i| + |p(q)|)`
//! divided by `max|y|`, `d1_cond` the same for the first derivative times `(x_n - x_0) / max|y|`; the polynomial interpolation problem
//! itself amplifies rounding errors of relative size `n u` in the data by `cond`).
//!
//! A non-finite number returned together with `Ok` is always a failure.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::barycentric::BarycentricInterpolator;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/barycentric_wide_reference.json");
const UNIT_ROUNDOFF: f64 = 1.1102230246251565e-16;
/// Relative floor of the tolerance: the 250-digit mpmath reference is exact only to ~1e-250.
const REFERENCE_FLOOR: f64 = 1e-150;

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

/// `Some(value)` or `None` for the table entry "overflow"
fn expected(v: &Value, key: &str) -> Vec<Option<f64>> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| {
            let s = e.as_str().unwrap_or_else(|| panic!("{key}: not a string"));
            if s == "overflow" {
                None
            } else {
                Some(
                    s.parse::<f64>()
                        .unwrap_or_else(|_| panic!("{key}: bad number")),
                )
            }
        })
        .collect()
}

#[derive(Default)]
struct Report {
    checks: usize,
    failures: Vec<String>,
    worst: BTreeMap<String, f64>,
}

impl Report {
    fn check(
        &mut self,
        bucket: &str,
        got: Result<f64, String>,
        want: Option<f64>,
        tol: f64,
        loc: String,
    ) {
        self.checks += 1;
        match (got, want) {
            (Err(_), None) => {}
            (Ok(g), None) => self.failures.push(format!(
                "{loc}: expected an error (overflow), got Ok({g:e})"
            )),
            (Err(e), Some(w)) => self
                .failures
                .push(format!("{loc}: expected {w:e}, got error: {e}")),
            (Ok(g), Some(w)) => {
                if !g.is_finite() {
                    self.failures
                        .push(format!("{loc}: non-finite {g} returned with Ok"));
                    return;
                }
                let err = (g - w).abs();
                let ratio = err / tol.max(f64::MIN_POSITIVE);
                let e = self.worst.entry(bucket.to_string()).or_insert(0.0);
                *e = e.max(ratio);
                if err > tol {
                    self.failures.push(format!(
                        "{loc}: got {g:e}, want {w:e}, error {err:e} > tol {tol:e}"
                    ));
                }
            }
        }
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{what}: {} checks, {} failed",
            self.checks,
            self.failures.len()
        );
        for (k, v) in &self.worst {
            println!("  worst error / tol  {k}: {v:.3e}");
        }
        for f in self.failures.iter().take(20) {
            println!("  FAIL {f}");
        }
        assert!(self.failures.is_empty(), "{} failures", self.failures.len());
    }
}

fn run(what: &str, derivative: bool) {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= 80, "reference table too small");
    let mut rep = Report::default();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let n = x.len();
        let q = floats(case, "query");
        let (want, cond) = if derivative {
            (expected(case, "d1_exact"), floats(case, "d1_cond"))
        } else {
            (expected(case, "exact"), floats(case, "cond"))
        };
        let b = BarycentricInterpolator::new(&x.view(), &y.view(), n - 1)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let ymax = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let span = x[n - 1] - x[0];
        let family = name.split('/').next().unwrap_or("?");
        for (i, &qi) in q.iter().enumerate() {
            let got = if derivative {
                b.derivative(qi)
            } else {
                b.evaluate(qi)
            };
            // floor: the mpmath reference itself carries a rounding residue of ~1e-250 (relative)
            // where the exact value is zero (e.g. at a node with y = 0)
            // (cond is stored relative to the data scale max|y|, resp. max|y| / span)
            let unit = if derivative { ymax / span } else { ymax };
            let tol = (16.0 * (n as f64 + 1.0) * UNIT_ROUNDOFF * cond[i] * unit)
                .max(REFERENCE_FLOOR * unit);
            rep.check(
                &format!("{family}/n{n}"),
                got.map_err(|e| e.to_string()),
                want[i],
                tol,
                format!("{name} q={qi:e}"),
            );
        }
    }
    rep.print_and_assert(what);
}

#[test]
fn barycentric_value_on_extreme_nodes_matches_exact_polynomial() {
    run("barycentric value, extreme nodes / data", false);
}

#[test]
fn barycentric_derivative_on_extreme_nodes_matches_exact_polynomial() {
    run("barycentric derivative, extreme nodes / data", true);
}
