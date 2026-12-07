//! Reference-value tests for the scalar error-function family of scirs2-core.
//!
//! Reference data: `tests/data/erf_reference.json`, produced by
//! `scripts/reference_values/gen_core_erf.py` (mpmath 1.3.0, 40 digits).
//!
//! Covered entry points:
//! * `scirs2_core::numeric::erf::*` (f64, f32 and generic variants), including
//!   the inverses `erfinv`, `erfcinv`, `norm_ppf`, `norm_isf`;
//! * `scirs2_core::ndarray_ext::elementwise::{erf_simd, erfc_simd, gelu_simd,
//!   erfinv_simd, erfcinv_simd}` (the public front-ends of
//!   `SimdUnifiedOps::{simd_erf, simd_erfc, simd_gelu, simd_erfinv, simd_erfcinv}`);
//! * `scirs2_core::finance::options::{normal_cdf, normal_pdf}`.
//!
//! Tolerances: relative 1e-15 (f64) / 1e-6 (f32) where the reference is a
//! normal number; below the normal range an absolute tolerance of
//! `tol * MIN_POSITIVE` (a handful of subnormal ulps).  This holds for the
//! inverses too, including `erfcinv` around `x = 1` and `norm_ppf` around
//! `p = 1/2`, where the result crosses zero (relative, not absolute, accuracy).
//! Each test collects every mismatch, prints the count plus the worst
//! offenders, and asserts at the end.
//!
//! Round trips (`norm_cdf(norm_ppf(p)) ~= p`, ...) are checked against a bound
//! scaled by the condition number of the forward function: a 0.5-ulp error in
//! `x = norm_ppf(1e-300) ~= -37` alone moves `norm_cdf(x)` by `x^2 * 1.1e-16
//! ~= 1.5e-13` relative, so a flat few-ulp bound on `p` would be meaningless in
//! the tails.

use scirs2_core::finance::options::{normal_cdf, normal_pdf};
use scirs2_core::ndarray::Array1;
use scirs2_core::ndarray_ext::elementwise::{
    erf_simd, erfc_simd, erfcinv_simd, erfinv_simd, gelu_simd,
};
use scirs2_core::numeric::erf as cerf;
use serde_json::Value;

const REF_JSON: &str = include_str!("data/erf_reference.json");
const TOL_F64: f64 = 1e-15;
const TOL_F32: f64 = 1e-6;

#[derive(Debug, Clone)]
struct Row {
    x: f64,
    erf: f64,
    erfc: f64,
    norm_cdf: f64,
    norm_sf: f64,
    norm_pdf: f64,
}

fn parse_num(v: &Value, key: &str) -> f64 {
    let s = v
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string field {key}"));
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {s:?} for {key}: {e}"))
}

fn rows(section: &str) -> Vec<Row> {
    let doc: Value = serde_json::from_str(REF_JSON).expect("reference JSON parses");
    doc.get(section)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing section {section}"))
        .iter()
        .map(|r| Row {
            x: parse_num(r, "x"),
            erf: parse_num(r, "erf"),
            erfc: parse_num(r, "erfc"),
            norm_cdf: parse_num(r, "norm_cdf"),
            norm_sf: parse_num(r, "norm_sf"),
            norm_pdf: parse_num(r, "norm_pdf"),
        })
        .collect()
}

#[derive(Debug)]
struct Mismatch {
    func: String,
    x: f64,
    got: f64,
    want: f64,
    /// error divided by the allowed error (> 1 means failure)
    score: f64,
}

#[derive(Default)]
struct Checker {
    checked: usize,
    bad: Vec<Mismatch>,
    /// per function: worst relative error over normal-range references
    worst_rel: std::collections::BTreeMap<String, f64>,
}

impl Checker {
    /// `min_normal` is the smallest normal number of the type under test.
    fn check(&mut self, func: &str, x: f64, got: f64, want: f64, tol: f64, min_normal: f64) {
        self.checked += 1;
        let err = (got - want).abs();
        if want.abs() >= min_normal {
            let rel = if err.is_nan() {
                f64::INFINITY
            } else {
                err / want.abs()
            };
            let slot = self.worst_rel.entry(func.to_string()).or_insert(0.0);
            if rel > *slot {
                *slot = rel;
            }
        }
        let allowed = if want.abs() >= min_normal {
            tol * want.abs()
        } else {
            tol * min_normal
        };
        let score = if got.is_nan() || err.is_nan() {
            f64::INFINITY
        } else if allowed > 0.0 {
            err / allowed
        } else if err == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if score > 1.0 {
            self.bad.push(Mismatch {
                func: func.to_string(),
                x,
                got,
                want,
                score,
            });
        }
    }

    fn check64(&mut self, func: &str, x: f64, got: f64, want: f64) {
        self.check(func, x, got, want, TOL_F64, f64::MIN_POSITIVE);
    }

    fn check32(&mut self, func: &str, x: f64, got: f32, want: f64) {
        self.check(
            func,
            x,
            f64::from(got),
            want,
            TOL_F32,
            f64::from(f32::MIN_POSITIVE),
        );
    }

    fn finish(mut self, label: &str) {
        self.bad.sort_by(|a, b| b.score.total_cmp(&a.score));
        println!(
            "[{label}] checked {} values, {} mismatches",
            self.checked,
            self.bad.len()
        );
        for (func, rel) in &self.worst_rel {
            println!("  max rel err {func:<16} {rel:.3e}");
        }
        for m in self.bad.iter().take(8) {
            let rel = if m.want != 0.0 {
                ((m.got - m.want) / m.want).abs()
            } else {
                f64::INFINITY
            };
            println!(
                "  {:<14} x = {:>24e}  got = {:>24e}  want = {:>24e}  rel = {:.3e}  ({:.3e} x tol)",
                m.func, m.x, m.got, m.want, rel, m.score
            );
        }
        assert!(
            self.bad.is_empty(),
            "[{label}] {} of {} values out of tolerance (worst shown above)",
            self.bad.len(),
            self.checked
        );
    }
}

fn is_neg_zero_f64(v: f64) -> bool {
    v == 0.0 && v.is_sign_negative()
}

fn is_pos_zero_f64(v: f64) -> bool {
    v == 0.0 && v.is_sign_positive()
}

// ---------------------------------------------------------------------------
// numeric::erf
// ---------------------------------------------------------------------------

#[test]
fn module_f64_matches_reference() {
    let mut c = Checker::default();
    for r in rows("f64_grid") {
        let x = r.x;
        c.check64("erf", x, cerf::erf(x), r.erf);
        c.check64("erfc", x, cerf::erfc(x), r.erfc);
        c.check64("norm_cdf", x, cerf::norm_cdf(x), r.norm_cdf);
        c.check64("norm_sf", x, cerf::norm_sf(x), r.norm_sf);
        c.check64("norm_pdf", x, cerf::norm_pdf(x), r.norm_pdf);
        c.check64("erf_generic", x, cerf::erf_generic(x), r.erf);
        c.check64("erfc_generic", x, cerf::erfc_generic(x), r.erfc);
        c.check64("norm_cdf_gen", x, cerf::norm_cdf_generic(x), r.norm_cdf);
        c.check64("norm_sf_gen", x, cerf::norm_sf_generic(x), r.norm_sf);
        c.check64("norm_pdf_gen", x, cerf::norm_pdf_generic(x), r.norm_pdf);
    }
    c.finish("numeric::erf f64");
}

#[test]
fn module_f32_matches_reference() {
    let mut c = Checker::default();
    for r in rows("f32_grid") {
        let x = r.x as f32;
        assert_eq!(
            f64::from(x),
            r.x,
            "f32_grid argument must be exact binary32"
        );
        c.check32("erf_f32", r.x, cerf::erf_f32(x), r.erf);
        c.check32("erfc_f32", r.x, cerf::erfc_f32(x), r.erfc);
        c.check32("norm_cdf_f32", r.x, cerf::norm_cdf_f32(x), r.norm_cdf);
        c.check32("norm_sf_f32", r.x, cerf::norm_sf_f32(x), r.norm_sf);
        c.check32("norm_pdf_f32", r.x, cerf::norm_pdf_f32(x), r.norm_pdf);
        c.check32("erf_gen<f32>", r.x, cerf::erf_generic(x), r.erf);
        c.check32(
            "norm_cdf_g<f32>",
            r.x,
            cerf::norm_cdf_generic(x),
            r.norm_cdf,
        );
    }
    c.finish("numeric::erf f32");
}

#[test]
fn module_special_values() {
    // f64
    assert!(is_pos_zero_f64(cerf::erf(0.0)));
    assert!(is_neg_zero_f64(cerf::erf(-0.0)));
    assert_eq!(cerf::erf(f64::INFINITY), 1.0);
    assert_eq!(cerf::erf(f64::NEG_INFINITY), -1.0);
    assert!(cerf::erf(f64::NAN).is_nan());
    assert_eq!(cerf::erfc(0.0), 1.0);
    assert_eq!(cerf::erfc(-0.0), 1.0);
    assert!(is_pos_zero_f64(cerf::erfc(f64::INFINITY)));
    assert_eq!(cerf::erfc(f64::NEG_INFINITY), 2.0);
    assert!(cerf::erfc(f64::NAN).is_nan());
    for (cdf, sf) in [
        (
            cerf::norm_cdf as fn(f64) -> f64,
            cerf::norm_sf as fn(f64) -> f64,
        ),
        (cerf::norm_cdf_generic::<f64>, cerf::norm_sf_generic::<f64>),
    ] {
        assert_eq!(cdf(0.0), 0.5);
        assert_eq!(cdf(-0.0), 0.5);
        assert_eq!(sf(0.0), 0.5);
        assert_eq!(sf(-0.0), 0.5);
        assert_eq!(cdf(f64::INFINITY), 1.0);
        assert!(is_pos_zero_f64(cdf(f64::NEG_INFINITY)));
        assert!(is_pos_zero_f64(sf(f64::INFINITY)));
        assert_eq!(sf(f64::NEG_INFINITY), 1.0);
        assert!(cdf(f64::NAN).is_nan());
        assert!(sf(f64::NAN).is_nan());
    }
    assert_eq!(cerf::norm_pdf(0.0), cerf::norm_pdf(-0.0));
    assert!(is_pos_zero_f64(cerf::norm_pdf(f64::INFINITY)));
    assert!(is_pos_zero_f64(cerf::norm_pdf(f64::NEG_INFINITY)));
    assert!(cerf::norm_pdf(f64::NAN).is_nan());

    // f32
    assert!(cerf::erf_f32(0.0) == 0.0 && cerf::erf_f32(0.0).is_sign_positive());
    assert!(cerf::erf_f32(-0.0) == 0.0 && cerf::erf_f32(-0.0).is_sign_negative());
    assert_eq!(cerf::erf_f32(f32::INFINITY), 1.0);
    assert_eq!(cerf::erf_f32(f32::NEG_INFINITY), -1.0);
    assert!(cerf::erf_f32(f32::NAN).is_nan());
    assert_eq!(cerf::erfc_f32(-0.0), 1.0);
    assert_eq!(cerf::erfc_f32(f32::INFINITY), 0.0);
    assert_eq!(cerf::erfc_f32(f32::NEG_INFINITY), 2.0);
    assert!(cerf::erfc_f32(f32::NAN).is_nan());
    assert_eq!(cerf::norm_cdf_f32(-0.0), 0.5);
    assert_eq!(cerf::norm_cdf_f32(f32::INFINITY), 1.0);
    assert_eq!(cerf::norm_cdf_f32(f32::NEG_INFINITY), 0.0);
    assert_eq!(cerf::norm_sf_f32(f32::INFINITY), 0.0);
    assert_eq!(cerf::norm_sf_f32(f32::NEG_INFINITY), 1.0);
    assert!(cerf::norm_cdf_f32(f32::NAN).is_nan());
    assert!(cerf::norm_sf_f32(f32::NAN).is_nan());
    assert_eq!(cerf::norm_pdf_f32(f32::INFINITY), 0.0);
    assert!(cerf::norm_pdf_f32(f32::NAN).is_nan());
}

// ---------------------------------------------------------------------------
// ndarray_ext::elementwise (SimdUnifiedOps front-ends)
// ---------------------------------------------------------------------------

#[test]
fn simd_erf_erfc_f64_match_reference() {
    let rs = rows("f64_grid");
    let xs: Array1<f64> = rs.iter().map(|r| r.x).collect();
    let e = erf_simd(&xs.view());
    let ec = erfc_simd(&xs.view());
    let mut c = Checker::default();
    for (i, r) in rs.iter().enumerate() {
        c.check64("erf_simd", r.x, e[i], r.erf);
        c.check64("erfc_simd", r.x, ec[i], r.erfc);
    }
    c.finish("erf_simd / erfc_simd f64");
}

#[test]
fn simd_erf_erfc_f32_match_reference() {
    let rs = rows("f32_grid");
    let xs: Array1<f32> = rs.iter().map(|r| r.x as f32).collect();
    let e = erf_simd(&xs.view());
    let ec = erfc_simd(&xs.view());
    let mut c = Checker::default();
    for (i, r) in rs.iter().enumerate() {
        c.check32("erf_simd", r.x, e[i], r.erf);
        c.check32("erfc_simd", r.x, ec[i], r.erfc);
    }
    c.finish("erf_simd / erfc_simd f32");
}

#[test]
fn simd_gelu_matches_reference() {
    // GELU(x) = x * Phi(x); the reference product adds at most one rounding.
    let rs = rows("f64_grid");
    let xs: Array1<f64> = rs.iter().map(|r| r.x).collect();
    let g = gelu_simd(&xs.view());
    let mut c = Checker::default();
    for (i, r) in rs.iter().enumerate() {
        c.check64("gelu_simd", r.x, g[i], r.x * r.norm_cdf);
    }
    let rs32 = rows("f32_grid");
    let xs32: Array1<f32> = rs32.iter().map(|r| r.x as f32).collect();
    let g32 = gelu_simd(&xs32.view());
    for (i, r) in rs32.iter().enumerate() {
        c.check32("gelu_simd f32", r.x, g32[i], r.x * r.norm_cdf);
    }
    c.finish("gelu_simd");
}

#[test]
fn simd_special_values() {
    let xs = Array1::from(vec![
        0.0_f64,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]);
    let e = erf_simd(&xs.view());
    assert!(is_pos_zero_f64(e[0]), "erf_simd(+0) = {:e}", e[0]);
    assert!(is_neg_zero_f64(e[1]), "erf_simd(-0) = {:e}", e[1]);
    assert_eq!(e[2], 1.0);
    assert_eq!(e[3], -1.0);
    assert!(e[4].is_nan());
    let ec = erfc_simd(&xs.view());
    assert_eq!(ec[0], 1.0);
    assert_eq!(ec[1], 1.0);
    assert!(is_pos_zero_f64(ec[2]));
    assert_eq!(ec[3], 2.0);
    assert!(ec[4].is_nan());
    let g = gelu_simd(&xs.view());
    assert!(is_pos_zero_f64(g[0]));
    assert!(is_neg_zero_f64(g[1]));
    assert!(g[4].is_nan());

    let xs32 = Array1::from(vec![
        0.0_f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ]);
    let e32 = erf_simd(&xs32.view());
    assert!(e32[0] == 0.0 && e32[0].is_sign_positive());
    assert!(e32[1] == 0.0 && e32[1].is_sign_negative());
    assert_eq!(e32[2], 1.0);
    assert_eq!(e32[3], -1.0);
    assert!(e32[4].is_nan());
    let ec32 = erfc_simd(&xs32.view());
    assert_eq!(ec32[0], 1.0);
    assert_eq!(ec32[1], 1.0);
    assert_eq!(ec32[2], 0.0);
    assert_eq!(ec32[3], 2.0);
    assert!(ec32[4].is_nan());
}

// ---------------------------------------------------------------------------
// finance::options
// ---------------------------------------------------------------------------

#[test]
fn finance_normal_cdf_pdf_match_reference() {
    let mut c = Checker::default();
    for r in rows("f64_grid") {
        c.check64("normal_cdf", r.x, normal_cdf(r.x), r.norm_cdf);
        c.check64("normal_cdf(-x)", r.x, normal_cdf(-r.x), r.norm_sf);
        c.check64("normal_pdf", r.x, normal_pdf(r.x), r.norm_pdf);
    }
    c.finish("finance::options");
}

#[test]
fn finance_special_values() {
    assert_eq!(normal_cdf(0.0), 0.5);
    assert_eq!(normal_cdf(-0.0), 0.5);
    assert_eq!(normal_cdf(f64::INFINITY), 1.0);
    assert!(is_pos_zero_f64(normal_cdf(f64::NEG_INFINITY)));
    assert!(normal_cdf(f64::NAN).is_nan());
    assert_eq!(normal_pdf(f64::INFINITY), 0.0);
    assert_eq!(normal_pdf(f64::NEG_INFINITY), 0.0);
    assert!(normal_pdf(f64::NAN).is_nan());
}

// ---------------------------------------------------------------------------
// Inverse functions: norm_ppf / norm_isf / erfinv / erfcinv
// ---------------------------------------------------------------------------

/// `(argument, value)` pairs of an inverse section (`{"x": .., "v": ..}`).
fn inv_rows(section: &str) -> Vec<(f64, f64)> {
    let doc: Value = serde_json::from_str(REF_JSON).expect("reference JSON parses");
    doc.get(section)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing section {section}"))
        .iter()
        .map(|r| (parse_num(r, "x"), parse_num(r, "v")))
        .collect()
}

#[test]
fn inverse_f64_matches_reference() {
    let mut c = Checker::default();
    for (p, v) in inv_rows("norm_ppf") {
        c.check64("norm_ppf", p, cerf::norm_ppf(p), v);
        // norm_isf(p) = Phi^{-1}(1 - p) = -Phi^{-1}(p)
        c.check64("norm_isf", p, cerf::norm_isf(p), -v);
        c.check64("norm_ppf_gen", p, cerf::norm_ppf_generic(p), v);
        c.check64("norm_isf_gen", p, cerf::norm_isf_generic(p), -v);
    }
    for (y, v) in inv_rows("erfinv") {
        c.check64("erfinv", y, cerf::erfinv(y), v);
        c.check64("erfinv(-y)", -y, cerf::erfinv(-y), -v);
        c.check64("erfinv_gen", y, cerf::erfinv_generic(y), v);
    }
    for (x, v) in inv_rows("erfcinv") {
        c.check64("erfcinv", x, cerf::erfcinv(x), v);
        c.check64("erfcinv_gen", x, cerf::erfcinv_generic(x), v);
    }
    c.finish("numeric::erf inverses f64");
}

#[test]
fn inverse_f32_matches_reference() {
    let mut c = Checker::default();
    for (p, v) in inv_rows("norm_ppf_f32") {
        let p32 = p as f32;
        assert_eq!(
            f64::from(p32),
            p,
            "norm_ppf_f32 argument must be exact binary32"
        );
        c.check32("norm_ppf_f32", p, cerf::norm_ppf_f32(p32), v);
        c.check32("norm_isf_f32", p, cerf::norm_isf_f32(p32), -v);
        c.check32("norm_ppf_g<f32>", p, cerf::norm_ppf_generic(p32), v);
        c.check32("norm_isf_g<f32>", p, cerf::norm_isf_generic(p32), -v);
    }
    for (y, v) in inv_rows("erfinv_f32") {
        let y32 = y as f32;
        assert_eq!(
            f64::from(y32),
            y,
            "erfinv_f32 argument must be exact binary32"
        );
        c.check32("erfinv_f32", y, cerf::erfinv_f32(y32), v);
        c.check32("erfinv_f32(-y)", -y, cerf::erfinv_f32(-y32), -v);
        c.check32("erfinv_g<f32>", y, cerf::erfinv_generic(y32), v);
    }
    for (x, v) in inv_rows("erfcinv_f32") {
        let x32 = x as f32;
        assert_eq!(
            f64::from(x32),
            x,
            "erfcinv_f32 argument must be exact binary32"
        );
        c.check32("erfcinv_f32", x, cerf::erfcinv_f32(x32), v);
        c.check32("erfcinv_g<f32>", x, cerf::erfcinv_generic(x32), v);
    }
    c.finish("numeric::erf inverses f32");
}

/// Round-trip checker: `|back - target| <= 4 eps (|target| + |slope|) + 1e-322`,
/// where `slope = x * f'(x)` is the forward function's sensitivity to a
/// relative change of `x` (so the bound allows ~4 ulp of `x` plus ~4 ulp of
/// the target, and a few subnormal ulps).
struct RoundTrip {
    label: &'static str,
    checked: usize,
    worst: f64,
    worst_at: f64,
    bad: Vec<(f64, f64, f64)>,
}

impl RoundTrip {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            checked: 0,
            worst: 0.0,
            worst_at: f64::NAN,
            bad: Vec::new(),
        }
    }

    fn check(&mut self, target: f64, back: f64, slope: f64) {
        self.checked += 1;
        let allowed = 4.0 * f64::EPSILON * (target.abs() + slope.abs()) + 1e-322;
        let score = if back.is_nan() {
            f64::INFINITY
        } else {
            (back - target).abs() / allowed
        };
        if score > self.worst {
            self.worst = score;
            self.worst_at = target;
        }
        if score > 1.0 {
            self.bad.push((target, back, score));
        }
    }

    fn finish(self) {
        println!(
            "[round trip {}] checked {}, worst {:.3} x bound at {:e}",
            self.label, self.checked, self.worst, self.worst_at
        );
        for (t, b, s) in self.bad.iter().take(8) {
            println!("  target = {t:e}  back = {b:e}  ({s:.3} x bound)");
        }
        assert!(
            self.bad.is_empty(),
            "[round trip {}] {} of {} out of bound",
            self.label,
            self.bad.len(),
            self.checked
        );
    }
}

#[test]
fn inverse_round_trips() {
    let two_over_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI;
    let mut ppf = RoundTrip::new("norm_cdf(norm_ppf(p))");
    let mut isf = RoundTrip::new("norm_sf(norm_isf(p))");
    for (p, _) in inv_rows("norm_ppf") {
        let x = cerf::norm_ppf(p);
        ppf.check(p, cerf::norm_cdf(x), x * cerf::norm_pdf(x));
        let z = cerf::norm_isf(p);
        isf.check(p, cerf::norm_sf(z), z * cerf::norm_pdf(z));
    }
    let mut erfinv = RoundTrip::new("erf(erfinv(y))");
    for (y, _) in inv_rows("erfinv") {
        for y in [y, -y] {
            let x = cerf::erfinv(y);
            erfinv.check(y, cerf::erf(x), x * two_over_sqrt_pi * (-x * x).exp());
        }
    }
    let mut erfcinv = RoundTrip::new("erfc(erfcinv(x))");
    for (x, _) in inv_rows("erfcinv") {
        let w = cerf::erfcinv(x);
        erfcinv.check(x, cerf::erfc(w), w * two_over_sqrt_pi * (-w * w).exp());
    }
    ppf.finish();
    isf.finish();
    erfinv.finish();
    erfcinv.finish();
}

#[test]
fn inverse_special_values() {
    // norm_ppf / norm_isf (f64 and generic)
    for (ppf, isf) in [
        (
            cerf::norm_ppf as fn(f64) -> f64,
            cerf::norm_isf as fn(f64) -> f64,
        ),
        (cerf::norm_ppf_generic::<f64>, cerf::norm_isf_generic::<f64>),
    ] {
        assert_eq!(ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(ppf(-0.0), f64::NEG_INFINITY);
        assert_eq!(ppf(1.0), f64::INFINITY);
        assert!(is_pos_zero_f64(ppf(0.5)), "norm_ppf(0.5) = {:e}", ppf(0.5));
        assert_eq!(isf(0.0), f64::INFINITY);
        assert_eq!(isf(1.0), f64::NEG_INFINITY);
        assert!(is_pos_zero_f64(isf(0.5)), "norm_isf(0.5) = {:e}", isf(0.5));
        for bad in [
            -1e-300,
            1.0 + f64::EPSILON,
            -1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            assert!(ppf(bad).is_nan(), "norm_ppf({bad:e}) must be NaN");
            assert!(isf(bad).is_nan(), "norm_isf({bad:e}) must be NaN");
        }
    }
    // erfinv
    assert!(is_pos_zero_f64(cerf::erfinv(0.0)));
    assert!(is_neg_zero_f64(cerf::erfinv(-0.0)));
    assert_eq!(cerf::erfinv(1.0), f64::INFINITY);
    assert_eq!(cerf::erfinv(-1.0), f64::NEG_INFINITY);
    for bad in [
        1.0 + f64::EPSILON,
        -1.0 - f64::EPSILON,
        2.0,
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(cerf::erfinv(bad).is_nan(), "erfinv({bad:e}) must be NaN");
    }
    // tiny and subnormal arguments: erfinv(y) = y sqrt(pi)/2
    let half_sqrt_pi = 0.886_226_925_452_758_f64;
    for y in [1e-300, -1e-300, 1e-310, f64::MIN_POSITIVE] {
        let got = cerf::erfinv(y);
        assert!(
            (got - y * half_sqrt_pi).abs() <= 3e-16 * (y * half_sqrt_pi).abs() + 1e-323,
            "erfinv({y:e}) = {got:e}"
        );
    }
    // erfcinv
    assert_eq!(cerf::erfcinv(0.0), f64::INFINITY);
    assert_eq!(cerf::erfcinv(2.0), f64::NEG_INFINITY);
    assert!(is_pos_zero_f64(cerf::erfcinv(1.0)));
    for bad in [
        -1e-300,
        2.0 + 2.0 * f64::EPSILON,
        -0.5,
        3.0,
        f64::NAN,
        f64::NEG_INFINITY,
    ] {
        assert!(cerf::erfcinv(bad).is_nan(), "erfcinv({bad:e}) must be NaN");
    }
    // f32 twins
    assert!(cerf::erfinv_f32(-0.0) == 0.0 && cerf::erfinv_f32(-0.0).is_sign_negative());
    assert_eq!(cerf::erfinv_f32(1.0), f32::INFINITY);
    assert!(cerf::erfinv_f32(1.5).is_nan());
    assert_eq!(cerf::erfcinv_f32(0.0), f32::INFINITY);
    assert_eq!(cerf::erfcinv_f32(2.0), f32::NEG_INFINITY);
    assert!(cerf::erfcinv_f32(f32::NAN).is_nan());
    assert_eq!(cerf::norm_ppf_f32(0.0), f32::NEG_INFINITY);
    assert_eq!(cerf::norm_ppf_f32(0.5), 0.0);
    assert_eq!(cerf::norm_isf_f32(0.0), f32::INFINITY);
    assert!(cerf::norm_isf_f32(-0.5).is_nan());
    // the tail that norm_ppf(1 - p) cannot reach
    let z = cerf::norm_isf(1e-20);
    assert!(
        (z - 9.262_340_089_798_408).abs() < 1e-15 * z,
        "norm_isf(1e-20) = {z}"
    );
    assert_eq!(cerf::norm_ppf(1.0 - 1e-20), f64::INFINITY);
}

// ---------------------------------------------------------------------------
// ndarray_ext::elementwise inverse front-ends (SimdUnifiedOps::simd_erf(c)inv)
// ---------------------------------------------------------------------------

#[test]
fn simd_erfinv_erfcinv_f64_match_reference() {
    let mut c = Checker::default();
    let ys = inv_rows("erfinv");
    let arg: Array1<f64> = ys.iter().map(|r| r.0).collect();
    let got = erfinv_simd(&arg.view());
    for (i, &(y, v)) in ys.iter().enumerate() {
        c.check64("erfinv_simd", y, got[i], v);
    }
    let xs = inv_rows("erfcinv");
    let arg: Array1<f64> = xs.iter().map(|r| r.0).collect();
    let got = erfcinv_simd(&arg.view());
    for (i, &(x, v)) in xs.iter().enumerate() {
        c.check64("erfcinv_simd", x, got[i], v);
    }
    c.finish("erfinv_simd / erfcinv_simd f64");
}

#[test]
fn simd_erfinv_erfcinv_f32_match_reference() {
    let mut c = Checker::default();
    let ys = inv_rows("erfinv_f32");
    let arg: Array1<f32> = ys.iter().map(|r| r.0 as f32).collect();
    let got = erfinv_simd(&arg.view());
    for (i, &(y, v)) in ys.iter().enumerate() {
        c.check32("erfinv_simd", y, got[i], v);
    }
    let xs = inv_rows("erfcinv_f32");
    let arg: Array1<f32> = xs.iter().map(|r| r.0 as f32).collect();
    let got = erfcinv_simd(&arg.view());
    for (i, &(x, v)) in xs.iter().enumerate() {
        c.check32("erfcinv_simd", x, got[i], v);
    }
    c.finish("erfinv_simd / erfcinv_simd f32");
}

#[test]
fn simd_inverse_hard_arguments() {
    // erfcinv(1e-20) = 6.6015806223551425656 (mpmath).  The old kernel
    // computed erfinv(1 - 1e-20) = erfinv(1) = inf.
    let x = Array1::from(vec![1e-20_f64, 1e-300]);
    let got = erfcinv_simd(&x.view());
    assert!(
        (got[0] - 6.601_580_622_355_143).abs() < 1e-15 * 6.6,
        "erfcinv_simd(1e-20) = {}",
        got[0]
    );
    // erfcinv(1e-300) = 26.209_469_960_516_124 (mpmath)
    assert!(
        (got[1] - 26.209_469_960_516_124).abs() < 1e-15 * 26.2,
        "erfcinv_simd(1e-300) = {}",
        got[1]
    );
    // erfinv(1 - 2^-53) = 5.8635847487551679272 (mpmath).  The old
    // Winitzki + Halley kernel returned 5.8729 (relative error 1.6e-3): it
    // formed ln(1 - y^2), and Halley on erf(x) - y cannot refine where erf
    // has saturated to 1.
    let y = Array1::from(vec![1.0 - f64::EPSILON / 2.0, -(1.0 - f64::EPSILON / 2.0)]);
    let got = erfinv_simd(&y.view());
    for (g, s) in got.iter().zip([1.0, -1.0]) {
        assert!(
            (g - s * 5.863_584_748_755_168).abs() < 1e-15 * 5.87,
            "erfinv_simd(+-(1 - 2^-53)) = {g}"
        );
    }
}
