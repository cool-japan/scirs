//! `TruncatedNormal` `pdf` / `cdf` / `sf` / `ppf` / `isf` against mpmath
//! (60 digits) reference values.
//!
//! The data file is produced by
//! `scripts/reference_values/gen_stats_truncnorm.py`; see its header for how
//! each value was obtained.  The intervals run from (-40, -38) to (38, 39),
//! include half-infinite and infinite intervals, intervals straddling 0 and
//! intervals of width 1e-10, and non-standard `mu` / `sigma`; probabilities
//! run from 1e-300 to 1 - 1e-16.  Each row is a quantile `x` (`ppf(prob)` or
//! `isf(prob)`) with `pdf`, `cdf` and `sf` referenced at that double `x`.

use scirs2_stats::distributions::truncated::TruncatedNormal;
use serde_json::Value;

const REFERENCE_JSON: &str = include_str!("data/truncnorm_reference.json");

/// Relative tolerance for every comparison.
const REL_TOL: f64 = 1e-13;

struct Case {
    mu: f64,
    sigma: f64,
    lower: f64,
    upper: f64,
    is_ppf: bool,
    prob: f64,
    x: f64,
    pdf: f64,
    cdf: f64,
    sf: f64,
}

fn field(entry: &Value, key: &str) -> f64 {
    let text = entry
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string field {key}"));
    text.parse::<f64>()
        .unwrap_or_else(|err| panic!("field {key} = {text:?} is not a float: {err}"))
}

fn load_cases() -> Vec<Case> {
    let doc: Value = serde_json::from_str(REFERENCE_JSON).expect("reference JSON parses");
    let cases = doc
        .get("cases")
        .and_then(Value::as_array)
        .expect("reference JSON has a `cases` array");
    cases
        .iter()
        .map(|entry| Case {
            mu: field(entry, "mu"),
            sigma: field(entry, "sigma"),
            lower: field(entry, "lower"),
            upper: field(entry, "upper"),
            is_ppf: entry.get("kind").and_then(Value::as_str) == Some("ppf"),
            prob: field(entry, "prob"),
            x: field(entry, "x"),
            pdf: field(entry, "pdf"),
            cdf: field(entry, "cdf"),
            sf: field(entry, "sf"),
        })
        .collect()
}

/// Relative error. References that are zero, non-finite or subnormal (where
/// a double has no relative precision left) are compared absolutely against
/// `REL_TOL * f64::MIN_POSITIVE`.
fn rel_err(got: f64, want: f64) -> f64 {
    if !want.is_finite() {
        return if got == want { 0.0 } else { f64::INFINITY };
    }
    if !got.is_finite() {
        return f64::INFINITY;
    }
    if want.abs() < f64::MIN_POSITIVE {
        let diff = (got - want).abs();
        return if diff <= REL_TOL * f64::MIN_POSITIVE {
            0.0
        } else {
            diff / f64::MIN_POSITIVE
        };
    }
    ((got - want) / want).abs()
}

struct Tally {
    name: &'static str,
    rows: Vec<(f64, String)>,
}

impl Tally {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            rows: Vec::new(),
        }
    }

    fn push(&mut self, err: f64, label: String) {
        self.rows.push((err, label));
    }

    fn report(&mut self) -> usize {
        self.rows
            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let failures = self
            .rows
            .iter()
            .filter(|(err, _)| err.is_nan() || *err > REL_TOL)
            .count();
        let worst = self.rows.first().map(|(err, _)| *err).unwrap_or(0.0);
        println!(
            "[{}] {} checks, {} over {REL_TOL:e}, worst relative error {worst:e}",
            self.name,
            self.rows.len(),
            failures
        );
        for (err, label) in self.rows.iter().take(8) {
            println!("    rel {err:.3e}  {label}");
        }
        failures
    }
}

fn label(case: &Case, got: f64, want: f64) -> String {
    format!(
        "mu={} sigma={} ({}, {}) {}({:e}): got {got:e}, want {want:e}",
        case.mu,
        case.sigma,
        case.lower,
        case.upper,
        if case.is_ppf { "ppf" } else { "isf" },
        case.prob
    )
}

#[test]
fn truncnorm_pdf_cdf_sf_ppf_isf_match_reference() {
    let cases = load_cases();
    assert_eq!(cases.len(), 572, "reference grid size changed");

    let mut pdf_tally = Tally::new("pdf");
    let mut cdf_tally = Tally::new("cdf");
    let mut sf_tally = Tally::new("sf");
    let mut ppf_tally = Tally::new("ppf");
    let mut isf_tally = Tally::new("isf");

    for case in &cases {
        let dist = TruncatedNormal::new(case.mu, case.sigma, case.lower, case.upper)
            .expect("valid parameters");
        let x = case.x;
        let pdf = dist.pdf(x);
        pdf_tally.push(rel_err(pdf, case.pdf), label(case, pdf, case.pdf));
        let cdf = dist.cdf(x);
        cdf_tally.push(rel_err(cdf, case.cdf), label(case, cdf, case.cdf));
        let sf = dist.sf(x);
        sf_tally.push(rel_err(sf, case.sf), label(case, sf, case.sf));
        if case.is_ppf {
            let got = dist.ppf(case.prob).unwrap_or(f64::NAN);
            ppf_tally.push(rel_err(got, x), label(case, got, x));
        } else {
            let got = dist.isf(case.prob).unwrap_or(f64::NAN);
            isf_tally.push(rel_err(got, x), label(case, got, x));
        }
    }

    let failures = pdf_tally.report()
        + cdf_tally.report()
        + sf_tally.report()
        + ppf_tally.report()
        + isf_tally.report();
    assert_eq!(failures, 0, "reference mismatches (see stdout above)");
}

/// Boundary behaviour and invalid input.
#[test]
fn truncnorm_edges_and_invalid_input() {
    for &(lower, upper) in &[
        (-40.0, -38.0),
        (38.0, 39.0),
        (-1.0, 2.0),
        (30.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
    ] {
        let dist = TruncatedNormal::new(0.0_f64, 1.0, lower, upper).expect("valid parameters");
        assert_eq!(dist.ppf(0.0).expect("p = 0 is valid"), lower);
        assert_eq!(dist.ppf(1.0).expect("p = 1 is valid"), upper);
        assert_eq!(dist.isf(0.0).expect("q = 0 is valid"), upper);
        assert_eq!(dist.isf(1.0).expect("q = 1 is valid"), lower);
        assert!(dist.ppf(-0.1).is_err());
        assert!(dist.ppf(1.1).is_err());
        assert!(dist.ppf(f64::NAN).is_err());
        assert!(dist.isf(-0.1).is_err());
        assert!(dist.isf(1.1).is_err());
        assert!(dist.isf(f64::NAN).is_err());
        if lower.is_finite() {
            assert_eq!(dist.cdf(lower), 0.0);
            assert_eq!(dist.sf(lower), 1.0);
            assert_eq!(dist.pdf(lower - 1.0), 0.0);
        }
        if upper.is_finite() {
            assert_eq!(dist.cdf(upper), 1.0);
            assert_eq!(dist.sf(upper), 0.0);
            assert_eq!(dist.pdf(upper + 1.0), 0.0);
        }
        assert!(dist.cdf(f64::NAN).is_nan());
        assert!(dist.sf(f64::NAN).is_nan());
        assert!(dist.pdf(f64::NAN).is_nan());
    }
    assert!(TruncatedNormal::new(0.0_f64, 0.0, -1.0, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, -1.0, -1.0, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, 1.0, 1.0, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, 1.0, 2.0, 1.0).is_err());
    assert!(TruncatedNormal::new(f64::NAN, 1.0, -1.0, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, f64::NAN, -1.0, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, 1.0, f64::NAN, 1.0).is_err());
    assert!(TruncatedNormal::new(0.0_f64, 1.0, -1.0, f64::NAN).is_err());
    // Far beyond (38, 39): the interval still has positive mass, which the
    // scaled kernel represents even though Phi(39) - Phi(38) underflows.
    let far = TruncatedNormal::new(0.0_f64, 1.0, 39.0, 40.0).expect("positive scaled mass");
    let median = far.ppf(0.5).expect("valid p");
    assert!(median > 39.0 && median < 39.1, "median {median}");
    assert!((far.cdf(median) - 0.5).abs() < 1e-14);
}
