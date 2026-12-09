//! Gamma distribution `pdf` / `cdf` / `sf` / `ppf` against SciPy 1.17.0 +
//! mpmath (50 digits) reference values.
//!
//! The data file is produced by `scripts/reference_values/gen_stats_gamma.py`;
//! see its header for how each value was obtained. The grid is
//! shape x scale x loc x p with
//! shape in {0.05, 0.1, 0.5, 1, 1.5, 2, 3.5, 10, 100, 1000},
//! scale in {0.5, 1, 3}, loc in {0, 1.5} and 13 probabilities from 1e-12 to
//! 1 - 1e-12.  `pdf`, `cdf` and `sf` are referenced at the double `x`
//! returned for the quantile, so they test exactly the input the code sees.
//!
//! Two further sections (same file) probe outside that grid at the 1e-13
//! relative target: `small_shape_cases` (shape 1e-300 .. 1e-2 on an x grid
//! from 1e-300 to 100, with `isf` / `ppf` where the inverse is well
//! conditioned) and `large_shape_cases` (shape 1e4 .. 1e15, probabilities
//! 1e-100 .. 1 - 1e-12 and upper tails down to 1e-100).

use scirs2_stats::distributions::gamma::Gamma;
use scirs2_stats::traits::ContinuousCDF;
use serde_json::Value;
use std::time::{Duration, Instant};

const REFERENCE_JSON: &str = include_str!("data/gamma_reference.json");

/// Relative tolerance for every reference comparison. The requirement is
/// 1e-10; the implementation reaches <= 5e-14 on this grid, so 1e-12 keeps a
/// 20x margin while still catching any real regression.
const REL_TOL: f64 = 1e-12;

struct Case {
    shape: f64,
    scale: f64,
    loc: f64,
    p: f64,
    ppf: f64,
    z_is_zero: bool,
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
            shape: field(entry, "shape"),
            scale: field(entry, "scale"),
            loc: field(entry, "loc"),
            p: field(entry, "p"),
            ppf: field(entry, "ppf"),
            z_is_zero: entry
                .get("z_is_zero")
                .and_then(Value::as_bool)
                .expect("z_is_zero flag"),
            pdf: field(entry, "pdf"),
            cdf: field(entry, "cdf"),
            sf: field(entry, "sf"),
        })
        .collect()
}

/// Relative error, with exact agreement required for zero / non-finite
/// references.
fn rel_err(got: f64, want: f64) -> f64 {
    if want == 0.0 || !want.is_finite() {
        if got == want || (got.is_nan() && want.is_nan()) {
            0.0
        } else {
            f64::INFINITY
        }
    } else if !got.is_finite() {
        f64::INFINITY
    } else {
        ((got - want) / want).abs()
    }
}

/// Collects every comparison for one quantity, then reports the worst ones
/// before asserting, so a failing run shows the whole picture.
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

    /// Returns the number of failures; prints the summary and worst cases.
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
        for (err, label) in self.rows.iter().take(6) {
            println!("    rel {err:.3e}  {label}");
        }
        failures
    }
}

fn label(case: &Case, got: f64, want: f64) -> String {
    format!(
        "shape={} scale={} loc={} p={:e}: got {got:e}, want {want:e}",
        case.shape, case.scale, case.loc, case.p
    )
}

#[test]
fn gamma_pdf_cdf_sf_ppf_match_reference() {
    let cases = load_cases();
    assert_eq!(cases.len(), 780, "reference grid size changed");

    let mut pdf_tally = Tally::new("pdf");
    let mut cdf_tally = Tally::new("cdf");
    let mut sf_tally = Tally::new("sf");
    let mut ppf_tally = Tally::new("ppf");

    for case in &cases {
        let dist = Gamma::new(case.shape, case.scale, case.loc).expect("valid parameters");
        let x = case.ppf;

        let pdf = dist.pdf(x);
        pdf_tally.push(rel_err(pdf, case.pdf), label(case, pdf, case.pdf));
        let cdf = dist.cdf(x);
        cdf_tally.push(rel_err(cdf, case.cdf), label(case, cdf, case.cdf));
        let sf = dist.sf(x);
        sf_tally.push(rel_err(sf, case.sf), label(case, sf, case.sf));
        let ppf = dist.ppf(case.p).unwrap_or(f64::NAN);
        ppf_tally.push(rel_err(ppf, case.ppf), label(case, ppf, case.ppf));
    }

    let failures = pdf_tally.report() + cdf_tally.report() + sf_tally.report() + ppf_tally.report();
    assert_eq!(failures, 0, "reference mismatches (see stdout above)");
}

/// `cdf(ppf(p)) == p` (lower half) and `sf(ppf(p)) == 1 - p` (upper half),
/// plus `ppf(cdf(x)) == x` and `isf(sf(x)) == x`.  Restricted to `loc = 0`:
/// with `loc = 1.5` a small standardized quantile is rounded away by the
/// addition (`1.5 + 1e-10` keeps only ~6 digits of the offset), which is a
/// property of doubles, not of the algorithm.
#[test]
fn gamma_round_trips() {
    let cases = load_cases();
    let mut forward = Tally::new("cdf(ppf(p)) / sf(ppf(p))");
    let mut backward = Tally::new("ppf(cdf(x)) / isf(sf(x))");

    for case in cases.iter().filter(|c| c.loc == 0.0 && !c.z_is_zero) {
        let dist = Gamma::new(case.shape, case.scale, case.loc).expect("valid parameters");
        let x = dist.ppf(case.p).unwrap_or(f64::NAN);
        if case.p <= 0.5 {
            let back = dist.cdf(x);
            forward.push(rel_err(back, case.p), label(case, back, case.p));
            let x_ref = case.ppf;
            let again = dist.ppf(dist.cdf(x_ref)).unwrap_or(f64::NAN);
            backward.push(rel_err(again, x_ref), label(case, again, x_ref));
        } else {
            let q = 1.0 - case.p;
            let back = dist.sf(x);
            forward.push(rel_err(back, q), label(case, back, q));
            let x_ref = case.ppf;
            let again = dist.isf(dist.sf(x_ref)).unwrap_or(f64::NAN);
            backward.push(rel_err(again, x_ref), label(case, again, x_ref));
        }
    }

    let failures = forward.report() + backward.report();
    assert_eq!(failures, 0, "round-trip mismatches (see stdout above)");
}

/// Edge behaviour, following `scipy.stats.gamma`:
/// `ppf(0) = loc`, `ppf(1) = inf`, `ppf(nan) = nan`; out-of-range `p` is
/// SciPy's `nan`, reported here through the crate's `Err` convention.
#[test]
fn gamma_edge_behaviour() {
    for &(shape, scale, loc) in &[(0.05, 1.0, 0.0), (2.0, 3.0, 1.5), (1000.0, 0.5, 0.0)] {
        let dist = Gamma::new(shape, scale, loc).expect("valid parameters");
        assert_eq!(dist.ppf(0.0).expect("p = 0 is valid"), loc);
        assert_eq!(dist.ppf(1.0).expect("p = 1 is valid"), f64::INFINITY);
        assert!(dist.ppf(f64::NAN).expect("nan maps to nan").is_nan());
        assert!(dist.ppf(-0.1).is_err());
        assert!(dist.ppf(1.1).is_err());
        assert_eq!(dist.isf(0.0).expect("q = 0 is valid"), f64::INFINITY);
        assert_eq!(dist.isf(1.0).expect("q = 1 is valid"), loc);
        assert!(dist.isf(f64::NAN).expect("nan maps to nan").is_nan());
        assert!(dist.isf(-0.1).is_err());

        assert_eq!(dist.cdf(loc - 1.0), 0.0);
        assert_eq!(dist.sf(loc - 1.0), 1.0);
        assert_eq!(dist.pdf(loc - 1.0), 0.0);
        assert_eq!(dist.cdf(f64::INFINITY), 1.0);
        assert_eq!(dist.sf(f64::INFINITY), 0.0);
        assert_eq!(dist.pdf(f64::INFINITY), 0.0);
        assert!(dist.cdf(f64::NAN).is_nan());
        assert!(dist.sf(f64::NAN).is_nan());
        assert!(dist.pdf(f64::NAN).is_nan());
    }
    // Density at the boundary x = loc: inf for shape < 1, 1/scale for
    // shape = 1, 0 for shape > 1 (SciPy convention).
    let small = Gamma::new(0.5, 2.0, 1.0).expect("valid parameters");
    assert_eq!(small.pdf(1.0), f64::INFINITY);
    let exponential = Gamma::new(1.0, 2.0, 1.0).expect("valid parameters");
    assert_eq!(exponential.pdf(1.0), 0.5);
    let large = Gamma::new(3.0, 2.0, 1.0).expect("valid parameters");
    assert_eq!(large.pdf(1.0), 0.0);
}

/// Relative tolerance for the small- and large-shape sections.
const EXT_REL_TOL: f64 = 1e-13;

/// One row of `small_shape_cases` / `large_shape_cases`.
struct ExtCase {
    shape: f64,
    scale: f64,
    loc: f64,
    x: f64,
    pdf: f64,
    cdf: f64,
    sf: f64,
    /// `(is_isf, probability, quantile)`.
    inverses: Vec<(bool, f64, f64)>,
}

fn load_ext_cases(section: &str) -> Vec<ExtCase> {
    let doc: Value = serde_json::from_str(REFERENCE_JSON).expect("reference JSON parses");
    let cases = doc
        .get(section)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("reference JSON has a `{section}` array"));
    cases
        .iter()
        .map(|entry| ExtCase {
            shape: field(entry, "shape"),
            scale: field(entry, "scale"),
            loc: field(entry, "loc"),
            x: field(entry, "x"),
            pdf: field(entry, "pdf"),
            cdf: field(entry, "cdf"),
            sf: field(entry, "sf"),
            inverses: entry
                .get("inverses")
                .and_then(Value::as_array)
                .expect("inverses array")
                .iter()
                .map(|inv| {
                    (
                        inv.get("kind").and_then(Value::as_str) == Some("isf"),
                        field(inv, "prob"),
                        field(inv, "value"),
                    )
                })
                .collect(),
        })
        .collect()
}

/// Relative error; zero, non-finite and subnormal references (no relative
/// precision left in a double) are compared absolutely against
/// `EXT_REL_TOL * f64::MIN_POSITIVE`.
fn ext_rel_err(got: f64, want: f64) -> f64 {
    if !want.is_finite() {
        return if got == want { 0.0 } else { f64::INFINITY };
    }
    if !got.is_finite() {
        return f64::INFINITY;
    }
    if want.abs() < f64::MIN_POSITIVE {
        let diff = (got - want).abs();
        return if diff <= EXT_REL_TOL * f64::MIN_POSITIVE {
            0.0
        } else {
            diff / f64::MIN_POSITIVE
        };
    }
    ((got - want) / want).abs()
}

fn ext_label(case: &ExtCase, what: &str, got: f64, want: f64) -> String {
    format!(
        "shape={:e} scale={} loc={} {what}: got {got:e}, want {want:e}",
        case.shape, case.scale, case.loc
    )
}

fn ext_report(name: &'static str, rows: &mut [(f64, String)]) -> usize {
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let failures = rows
        .iter()
        .filter(|(err, _)| err.is_nan() || *err > EXT_REL_TOL)
        .count();
    let worst = rows.first().map(|(err, _)| *err).unwrap_or(0.0);
    println!(
        "[{name}] {} checks, {failures} over {EXT_REL_TOL:e}, worst relative error {worst:e}",
        rows.len()
    );
    for (err, label) in rows.iter().take(8) {
        println!("    rel {err:.3e}  {label}");
    }
    failures
}

fn check_ext_section(section: &str, expected_rows: usize) {
    let cases = load_ext_cases(section);
    assert_eq!(cases.len(), expected_rows, "{section} size changed");
    let mut pdf_rows = Vec::new();
    let mut cdf_rows = Vec::new();
    let mut sf_rows = Vec::new();
    let mut ppf_rows = Vec::new();
    let mut isf_rows = Vec::new();
    for case in &cases {
        let dist = Gamma::new(case.shape, case.scale, case.loc).expect("valid parameters");
        let x = case.x;
        let at = format!("x={x:e}");
        let pdf = dist.pdf(x);
        pdf_rows.push((
            ext_rel_err(pdf, case.pdf),
            ext_label(case, &format!("pdf({at})"), pdf, case.pdf),
        ));
        let cdf = dist.cdf(x);
        cdf_rows.push((
            ext_rel_err(cdf, case.cdf),
            ext_label(case, &format!("cdf({at})"), cdf, case.cdf),
        ));
        let sf = dist.sf(x);
        sf_rows.push((
            ext_rel_err(sf, case.sf),
            ext_label(case, &format!("sf({at})"), sf, case.sf),
        ));
        for &(is_isf, prob, want) in &case.inverses {
            if is_isf {
                let got = dist.isf(prob).unwrap_or(f64::NAN);
                isf_rows.push((
                    ext_rel_err(got, want),
                    ext_label(case, &format!("isf({prob:e})"), got, want),
                ));
            } else {
                let got = dist.ppf(prob).unwrap_or(f64::NAN);
                ppf_rows.push((
                    ext_rel_err(got, want),
                    ext_label(case, &format!("ppf({prob:e})"), got, want),
                ));
            }
        }
    }
    let failures = ext_report("pdf", &mut pdf_rows)
        + ext_report("cdf", &mut cdf_rows)
        + ext_report("sf", &mut sf_rows)
        + ext_report("ppf", &mut ppf_rows)
        + ext_report("isf", &mut isf_rows);
    assert_eq!(
        failures, 0,
        "{section}: reference mismatches (see stdout above)"
    );
}

/// Shape 1e-300 .. 1e-2: the upper tail must be computed directly, not as
/// `1 - P` (which keeps only `eps / Q` relative accuracy).
#[test]
fn gamma_small_shape_match_reference() {
    check_ext_section("small_shape_cases", 104);
}

/// Shape 1e4 .. 1e15: Temme's uniform asymptotic expansion.
#[test]
fn gamma_large_shape_match_reference() {
    check_ext_section("large_shape_cases", 140);
}

/// The large-shape kernel runs in bounded time: a loop over extreme shapes
/// and arguments (forward functions at the mean and +-1, 10, 30 standard
/// deviations, quantiles from 1e-100 to 1 - 1e-12 and upper tails down to
/// 1e-100) must finish well inside a generous budget, and every value must
/// be a real answer (finite, in [0, 1], complementary to rounding).
#[test]
fn gamma_large_shape_bounded_time() {
    let shapes: [f64; 8] = [1e8, 1e10, 1e12, 3e13, 1e14, 1e15, 1e16, 1e18];
    let offsets = [-30.0, -10.0, -1.0, 0.0, 1.0, 10.0, 30.0];
    let probs = [1e-100, 1e-12, 0.01, 0.5, 0.99, 1.0 - 1e-12];
    let start = Instant::now();
    let mut evaluations = 0usize;
    for &shape in &shapes {
        let dist = Gamma::new(shape, 1.0, 0.0).expect("valid parameters");
        let sd = shape.sqrt();
        for &k in &offsets {
            let x = shape + k * sd;
            let (cdf, sf) = (dist.cdf(x), dist.sf(x));
            assert!(
                (0.0..=1.0).contains(&cdf) && (0.0..=1.0).contains(&sf),
                "shape {shape:e}, x = mean {k:+} sd: cdf {cdf}, sf {sf}"
            );
            assert!(
                (cdf + sf - 1.0).abs() < 1e-14,
                "shape {shape:e}, x = mean {k:+} sd: cdf + sf = {}",
                cdf + sf
            );
            evaluations += 2;
        }
        for &p in &probs {
            let x = dist.ppf(p).expect("valid p");
            let q = dist.isf(p).expect("valid q");
            assert!(x.is_finite() && q.is_finite(), "shape {shape:e}, p {p:e}");
            let z = (x - shape) / sd;
            assert!(z.abs() < 25.0, "shape {shape:e}: ppf({p:e}) = {x:e}");
            evaluations += 2;
        }
    }
    let elapsed = start.elapsed();
    println!("{evaluations} large-shape evaluations in {elapsed:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "large-shape evaluations took {elapsed:?}"
    );
}
