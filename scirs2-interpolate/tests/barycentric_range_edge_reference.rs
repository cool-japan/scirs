//! `BarycentricInterpolator` at the edges of the double range: extrapolation far outside the
//! nodes, node spans near and above `f64::MAX`, constant / low-degree data of size up to
//! `f64::MAX`, local polynomials (order < n - 1) on such nodes, and the accuracy family of the
//! review (three nodes 1e-9 * range apart plus one far node).
//!
//! Review findings pinned here (final verification pass, 2026-12-08): `evaluate` returned
//! `Overflow` "(the polynomial value does as well)" for x = [0, 1e-300], y = [0, 1e-300] at
//! 1e10 (true 1e10), x = [-1.7e308, 1.7e308], y = [0, 1] at 0 (true 0.5) and x = [1, 2, 3],
//! y = [1, 1, 1] at 1e308 (true 1); on the clustered family the evaluation was about 20 times
//! less accurate than the old second form.
//!
//! Reference: `scripts/reference_values/gen_interpolate_barycentric_range_edge.py` (exact
//! Lagrange form through the double nodes and values, mpmath at 2500 digits, rounded once;
//! "overflow" where the exact value does not round to a finite double).  Outcome classes:
//! representable -> `Ok(v)` within the bound; out of range -> `Err(InterpolateError::Overflow)`;
//! never `Ok` with a non-finite number.
//!
//! Expected outcome per check (`class` / `d1_class` in the table, from the documented rule
//! of `BarycentricInterpolator::evaluate` applied to the exact quantities):
//! * "value": `Ok(v)` within the bound below;
//! * "overflow": `Err(InterpolateError::Overflow)`;
//! * "refused": `Err(InterpolateError::NumericalInstability)` -- the first formula is used
//!   (Lebesgue function `> 2^11`) and its error bound `B = (3n + 4) u min_c sum_j |l_j| |y_j - c|`
//!   exceeds both `|p(q)|` and `max_j |y_j|` by more than a factor 4 (derivative: `B' = (4n + 6) u
//!   min_c sum_j |l_j| (|sum_{k != j} 1/(q - x_k)| + sum_k |1/(q - x_k)|) |y_j - c|` against
//!   `|p'(q)|` and `max|y| / (smallest node gap)`);
//! * "excluded": within a factor 4 of that threshold, where the computed value decides (none in
//!   the current table; counted if present).
//!
//! Exactly one outcome is accepted per check.
//!
//! Bounds for "value" (stated, not fitted), with the Lebesgue function `L = sum_j |l_j(q)|`:
//! * `L <= 2^9` (second formula): `1000 n eps sum_j |l_j(q) y_j| + 4 * 2^-1074` (`eps = 2^-52`;
//!   `l_j'` for the derivative) -- the bound of the verification pass;
//! * `L > 2^11` (first formula): `2 B + 2 u |p(q)| + 4 * 2^-1074` (`2 B' + 2 u |p'(q)| + ...`),
//!   `u = 2^-53`: the error bound of the first formula (Higham, IMA J. Numer. Anal. 24 (2004),
//!   Thm. 3.1: `(3n + 4) u sum_j |l_j y_j|`) applied to the data shifted by the weighted median
//!   `y_r` the evaluation subtracts, doubled; the derivative formula has `n + 2` more
//!   roundings, and its inner sums can cancel;
//! * in between (either formula may be used): the larger of the two.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::advanced::barycentric::BarycentricInterpolator;
use scirs2_interpolate::InterpolateError;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/barycentric_range_edge_reference.json");
const EPS: f64 = f64::EPSILON;
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
const FLOOR: f64 = 4.0 * f64::from_bits(1);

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

/// `2^log2` of the stored strings ("-inf" -> 0); `+inf` where it exceeds the double range
fn pow2s(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .iter()
        .map(|e| match e.as_str() {
            Some("-inf") => 0.0,
            Some(s) => s
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("{key}: bad number"))
                .exp2(),
            None => panic!("{key}: not a string"),
        })
        .collect()
}

#[derive(Default)]
struct Report {
    checks: usize,
    failures: Vec<String>,
    worst: BTreeMap<String, f64>,
    classes: BTreeMap<String, usize>,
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
        let class = match (got, want) {
            (Err(InterpolateError::Overflow { .. }), None) => "overflow -> Overflow",
            (Err(e), None) => {
                self.failures.push(format!(
                    "{loc}: expected InterpolateError::Overflow, got another error: {e}"
                ));
                return;
            }
            (Err(e), Some(w)) => {
                self.failures
                    .push(format!("{loc}: expected {w:e}, got error: {e}"));
                return;
            }
            (Ok(g), _) if !g.is_finite() => {
                self.failures
                    .push(format!("{loc}: non-finite {g} returned with Ok"));
                return;
            }
            (Ok(g), None) => {
                self.failures
                    .push(format!("{loc}: the exact value overflows, got Ok({g:e})"));
                return;
            }
            (Ok(g), Some(w)) => {
                let err = (g - w).abs();
                let e = self.worst.entry(bucket.to_string()).or_insert(0.0);
                *e = e.max(err / tol);
                if err > tol {
                    self.failures.push(format!(
                        "{loc}: got {g:e}, want {w:e}, error {err:e} > tol {tol:e}"
                    ));
                }
                "representable -> value"
            }
        };
        *self
            .classes
            .entry(format!("{bucket}: {class}"))
            .or_insert(0) += 1;
    }

    /// a check whose value the documented rule refuses: `NumericalInstability` only
    fn refused(&mut self, bucket: &str, got: Result<f64, InterpolateError>, loc: String) {
        self.checks += 1;
        match got {
            Err(InterpolateError::NumericalInstability { .. }) => {
                *self
                    .classes
                    .entry(format!("{bucket}: refused -> NumericalInstability"))
                    .or_insert(0) += 1;
            }
            other => self.failures.push(format!(
                "{loc}: the value is not determined in this precision (bound above both the \
                 value and the data scale), expected NumericalInstability, got {other:?}"
            )),
        }
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{what}: {} checks, {} failed",
            self.checks,
            self.failures.len()
        );
        for (k, v) in &self.classes {
            println!("  class {k}: {v}");
        }
        for (k, v) in &self.worst {
            println!("  worst error / tol  {k}: {v:.3e}");
        }
        for f in self.failures.iter().take(20) {
            println!("  FAIL {f}");
        }
        assert!(self.failures.is_empty(), "{} failures", self.failures.len());
    }
}

fn run(derivative: bool) -> Report {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= 20, "reference table too small");
    let mut rep = Report::default();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let family = name.split('/').next().unwrap_or("?");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let order = case["order"]
            .as_u64()
            .unwrap_or_else(|| panic!("{name}: order")) as usize;
        let n = (order + 1) as f64;
        let interp = BarycentricInterpolator::new(&x.view(), &y.view(), order)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let q = floats(case, "query");
        let (want, cond, med) = if derivative {
            (
                expected(case, "d1_exact"),
                pow2s(case, "d1_cond_log2"),
                pow2s(case, "d1_first_log2"),
            )
        } else {
            (
                expected(case, "exact"),
                pow2s(case, "cond_log2"),
                pow2s(case, "med_log2"),
            )
        };
        let lebesgue = pow2s(case, "lebesgue_log2");
        let classes: Vec<String> = case[if derivative { "d1_class" } else { "class" }]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: class"))
            .iter()
            .map(|v| v.as_str().unwrap_or("?").to_string())
            .collect();
        for (i, &qi) in q.iter().enumerate() {
            let got = if derivative {
                interp.derivative(qi)
            } else {
                interp.evaluate(qi)
            };
            let loc = format!("{name} q={qi:e}");
            match classes[i].as_str() {
                "refused" => {
                    rep.refused(family, got, loc);
                    continue;
                }
                "excluded" => {
                    *rep.classes
                        .entry("excluded (borderline, not checked)".into())
                        .or_insert(0) += 1;
                    continue;
                }
                "value" | "overflow" => {}
                other => panic!("{loc}: unknown class {other}"),
            }
            let w = want[i].unwrap_or(0.0);
            let constant = if derivative {
                4.0 * n + 6.0
            } else {
                3.0 * n + 4.0
            };
            let first =
                2.0 * constant * UNIT_ROUNDOFF * med[i] + 2.0 * UNIT_ROUNDOFF * w.abs() + FLOOR;
            let second = 1000.0 * n * EPS * cond[i] + FLOOR;
            let (bucket, tol) = if lebesgue[i] > 2048.0 {
                (format!("{family} (first formula bound)"), first)
            } else if lebesgue[i] < 512.0 {
                (family.to_string(), second)
            } else {
                (family.to_string(), first.max(second))
            };
            rep.check(&bucket, got, want[i], tol, loc);
        }
    }
    rep
}

#[test]
fn barycentric_values_at_the_range_edges() {
    run(false).print_and_assert("barycentric value at the range edges");
}

#[test]
fn barycentric_derivatives_at_the_range_edges() {
    run(true).print_and_assert("barycentric derivative at the range edges");
}

#[test]
fn review_reproducers() {
    let cases: [(&[f64], &[f64], f64, f64); 3] = [
        (&[0.0, 1e-300], &[0.0, 1e-300], 1e10, 1e10),
        (&[-1.7e308, 1.7e308], &[0.0, 1.0], 0.0, 0.5),
        (&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], 1e308, 1.0),
    ];
    for (x, y, q, want) in cases {
        let xv = Array1::from_vec(x.to_vec());
        let yv = Array1::from_vec(y.to_vec());
        let b = BarycentricInterpolator::new(&xv.view(), &yv.view(), x.len() - 1)
            .unwrap_or_else(|e| panic!("{e}"));
        let got = b
            .evaluate(q)
            .unwrap_or_else(|e| panic!("x={x:?} y={y:?} evaluate({q:e}): {e}"));
        // exact values of the polynomials p(x) = x, (x + 1.7e308) / 3.4e308 and 1
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want.abs(),
            "x={x:?} evaluate({q:e}) = {got:e}, want {want:e}"
        );
    }
}
