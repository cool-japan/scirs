//! Scale-equivariance sweep of the 1-D piecewise-linear / piecewise-cubic family over the whole
//! floating-point range.
//!
//! The interpolant of `(x * 2^a, y * 2^b)` is the scaled interpolant of `(x, y)`: values scale
//! by `2^b`, the k-th derivative by `2^(b - k a)`, integrals by `2^(b + a)`.  The base problems
//! (`tests/data/oned_range_scaling_reference.json` and, for the cubic spline,
//! `tests/data/oned_range_scaling_cubic_reference.json`, both written by
//! `scripts/reference_values/gen_interpolate_oned_range.py`) live on dyadic grids in an ordinary
//! range, so scaling the inputs is exact; their results are computed from the definitions in
//! mpmath at 4096 bits.  Shapes: two and three points, monotone, oscillating, flat segments with
//! zeros, a step, a kink, clustered knots, gap ratios of 2^11, data from 2^-20 to 3.5.
//!
//! Every base problem is scaled by `2^a` in x and `2^b` in y: large and tiny `|y|` with large
//! and with tiny gaps, knot slopes far outside the range in both directions, ordinate
//! differences that overflow, subnormal gaps and ordinates.  A combination is used when every
//! scaled input is exact.
//!
//! Two modes (the convention of `tests/spatial_search_common/mod.rs`):
//! * default, reduced: 16 pairs `(a, b)` of the grid below, chosen so that every method,
//!   quantity, view and base problem meets every regime of the scaled inputs (everything
//!   normal; slopes that overflow / underflow; subnormal gaps; subnormal ordinates; ordinate
//!   differences that overflow; and their combinations) -- 680,983 checks with the present
//!   tables, at most about three seconds per method in a debug build on a loaded machine;
//! * `SCIRS2_FULL_SWEEP` set: the whole grid, 14 exponents in x (-1064 .. 1015) times 12 in y
//!   (-1054 .. 1021), all 167 scaled combinations -- 6,606,528 checks.
//!
//! Each test prints which mode ran and its totals; both modes assert that every regime
//! expected for the method occurred.
//!
//! Contract checked for every public view (`oned_range_common::views`) of the value, the first,
//! second and third derivative and the integral from `x[0]`:
//! * exact result representable: the call returns it within `tol * 2^k`, `tol = 16 eps B` from
//!   the table (`B`: the sum of the absolute values of the terms of the formula plus the
//!   sensitivity of the knot derivatives); one quantum `2^-1074` more for results in the
//!   subnormal range;
//! * inputs, ordinate differences and the result all normal: in addition the result equals the
//!   result of the base problem times the power of two, bit for bit;
//! * exact result not representable: `InterpolateError::Overflow`;
//! * a constructor never fails, an `Ok` is never NaN or infinite, no other error appears.
//!
//! There is one test per method (they run in parallel); each prints its totals per regime of
//! the scaled inputs and per quantity, with the worst error measured in units of the
//! tolerance.

mod oned_range_common;

use oned_range_common::{
    expectation, floats, full_sweep, judge, load, mode_name, number, params, scale, scale_exact,
    strings, text, views, Expect, Tally,
};
use scirs2_interpolate::InterpolateResult;

const REFERENCE: &str = include_str!("data/oned_range_scaling_reference.json");
const REFERENCE_CUBIC: &str = include_str!("data/oned_range_scaling_cubic_reference.json");

const X_EXPS: [i32; 14] = [
    -1064, -1040, -1000, -800, -520, -300, -60, 0, 60, 300, 520, 800, 1000, 1015,
];
const Y_EXPS: [i32; 12] = [
    -1054, -1030, -900, -500, -200, 0, 200, 500, 900, 1010, 1020, 1021,
];

/// The pairs `(a, b)` of the reduced default mode, one or two per regime of the scaled inputs
/// (the regime named is the one most base problems fall into):
const REDUCED_PAIRS: [(i32, i32); 16] = [
    (60, -200),     // everything normal
    (800, 0),       // everything normal, derivatives tiny
    (-800, 0),      // everything normal, derivatives huge
    (-520, 500),    // slopes overflow
    (520, -500),    // slopes underflow
    (-1040, -200),  // subnormal gaps
    (-1064, 1020),  // subnormal gaps, slopes overflow
    (-1064, 1021),  // subnormal gaps, ordinate differences overflow, slopes overflow
    (-1064, -1054), // subnormal gaps and ordinates
    (60, 1021),     // ordinate differences overflow
    (0, 1021),      // ordinate differences overflow, slopes overflow
    (-520, -1030),  // subnormal ordinates
    (1015, -1054),  // subnormal ordinates, slopes underflow
    (1015, 1021),   // the largest gaps with the largest ordinates: integrals overflow
    (300, 900),     // integrals overflow
    (-300, -900),   // integrals underflow
];

/// The regimes of the scaled inputs that must occur for a method (see `regime`).  The two
/// methods with non-zero end-condition values lose the combinations in which those values
/// (a slope `v 2^(b - a)`, a second derivative `v 2^(b - 2a)`) are not representable; the same
/// end conditions with zero values (`clamped0`, `natural`) meet every regime.
fn expected_regimes(method: &str) -> Vec<&'static str> {
    if method == "second" {
        return vec!["everything normal", "y difference overflows"];
    }
    let mut all = vec![
        "everything normal",
        "slope overflows",
        "slope underflows",
        "x or gap subnormal",
        "x or gap subnormal, y subnormal",
        "y difference overflows",
        "y difference overflows, slope overflows",
        "y subnormal",
    ];
    if method != "clamped" {
        all.extend([
            "x or gap subnormal, slope overflows",
            "x or gap subnormal, y difference overflows, slope overflows",
            "y subnormal, slope underflows",
        ]);
    }
    all
}

/// The scale pairs of the mode that runs.
fn scale_pairs() -> Vec<(i32, i32)> {
    for (ex, ey) in REDUCED_PAIRS {
        assert!(
            X_EXPS.contains(&ex) && Y_EXPS.contains(&ey),
            "({ex}, {ey}) is not on the full grid"
        );
    }
    if full_sweep() {
        X_EXPS
            .iter()
            .flat_map(|&ex| Y_EXPS.iter().map(move |&ey| (ex, ey)))
            .filter(|&pair| pair != (0, 0))
            .collect()
    } else {
        REDUCED_PAIRS.to_vec()
    }
}

/// Binary exponent by which `quantity` scales when x is scaled by `2^ex` and y by `2^ey`.
fn shift(quantity: &str, ex: i32, ey: i32) -> i32 {
    match quantity {
        "value" => ey,
        "d1" => ey - ex,
        "d2" => ey - 2 * ex,
        "d3" => ey - 3 * ex,
        "integral" => ey + ex,
        other => panic!("unknown quantity {other}"),
    }
}

fn normal_or_zero(v: f64) -> bool {
    v == 0.0 || (v.is_finite() && v.abs() >= f64::MIN_POSITIVE)
}

/// The regime of a scaled problem, for the report, and whether the inputs (abscissae, gaps,
/// ordinates, ordinate differences, end-condition values) are all normal numbers.
fn regime(
    xs: &[f64],
    ys: &[f64],
    ps: Option<(f64, f64)>,
    base_slopes: &[f64],
    ex: i32,
    ey: i32,
) -> (String, bool) {
    let mut tags = Vec::new();
    let gaps: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    let diffs: Vec<f64> = ys.windows(2).map(|w| w[1] - w[0]).collect();
    let x_normal = xs.iter().chain(gaps.iter()).all(|&v| normal_or_zero(v));
    let y_normal = ys
        .iter()
        .chain(diffs.iter())
        .all(|&v| !v.is_finite() || normal_or_zero(v));
    let p_normal = match ps {
        Some((a, b)) => normal_or_zero(a) && normal_or_zero(b),
        None => true,
    };
    if !x_normal {
        tags.push("x or gap subnormal");
    }
    if !y_normal || !p_normal {
        tags.push("y subnormal");
    }
    if diffs.iter().any(|v| !v.is_finite()) {
        tags.push("y difference overflows");
    }
    let k = ey - ex;
    if base_slopes
        .iter()
        .any(|&s| s != 0.0 && scale(s, k).abs() < f64::MIN_POSITIVE)
    {
        tags.push("slope underflows");
    }
    if base_slopes.iter().any(|&s| !scale(8.0 * s, k).is_finite()) {
        tags.push("slope overflows");
    }
    if tags.is_empty() {
        tags.push("everything normal");
    }
    (tags.join(", "), x_normal && y_normal && p_normal)
}

/// One reference number of the table.
#[derive(Clone, Copy)]
enum Reference {
    /// Not compared (the third derivative at the last knot).
    Skip,
    /// The exact result of the base problem and its tolerance.
    Number {
        truth: f64,
        tol: f64,
    },
    /// The base result itself is not representable (does not occur for the base problems).
    Overflow,
    Edge,
}

fn references(entry: &serde_json::Value, quantity: &str) -> Vec<Reference> {
    let truth = strings(entry, quantity);
    let tol = strings(entry, &format!("{quantity}_tol"));
    truth
        .iter()
        .zip(&tol)
        .map(|(t, tol)| match *t {
            "skip" => Reference::Skip,
            "overflow" => Reference::Overflow,
            "edge" => Reference::Edge,
            number_text => Reference::Number {
                truth: number(number_text),
                tol: number(tol),
            },
        })
        .collect()
}

/// The sweep for one method of the tables: the base problems against the mpmath reference,
/// then every scaling against the scaled reference and, bit for bit, against the scaled
/// result of the base problem.
fn sweep(method: &str) {
    let data = load(REFERENCE);
    let data_cubic = load(REFERENCE_CUBIC);
    let problems = data["problems"]
        .as_array()
        .unwrap_or_else(|| panic!("no problems"));
    let problems_cubic = data_cubic["problems"]
        .as_array()
        .unwrap_or_else(|| panic!("no problems (cubic)"));
    assert!(problems.len() >= 20, "reference table too small");
    assert_eq!(problems.len(), problems_cubic.len());
    let mut by_quantity = Tally::default();
    let mut by_regime = Tally::default();
    let mut combos_used = 0usize;
    let mut combos_skipped = 0usize;
    let mut base_problems = 0usize;
    let pairs = scale_pairs();
    for (problem, problem_cubic) in problems.iter().zip(problems_cubic) {
        let pname = text(problem, "name");
        assert_eq!(pname, text(problem_cubic, "name"));
        let x = floats(problem, "x");
        let y0 = floats(problem, "y");
        let methods = problem["methods"]
            .as_array()
            .unwrap_or_else(|| panic!("{pname}: no methods"));
        let methods_cubic = problem_cubic["methods"]
            .as_array()
            .unwrap_or_else(|| panic!("{pname}: no methods (cubic)"));
        for entry in methods
            .iter()
            .chain(methods_cubic)
            .filter(|e| text(e, "method") == method)
        {
            base_problems += 1;
            let y = if entry.get("y").is_some() {
                floats(entry, "y")
            } else {
                y0.clone()
            };
            let p = params(entry);
            let queries = floats(entry, "query");
            let outside: Vec<bool> = queries
                .iter()
                .map(|&q| q < x[0] || q > x[x.len() - 1])
                .collect();
            let quantities: Vec<&str> = ["value", "d1", "d2", "d3", "integral"]
                .into_iter()
                .filter(|q| entry.get(*q).is_some())
                .collect();
            let tables: Vec<Vec<Reference>> = quantities
                .iter()
                .map(|quantity| references(entry, quantity))
                .collect();
            let base_secants: Vec<f64> = x
                .windows(2)
                .zip(y.windows(2))
                .map(|(xw, yw)| (yw[1] - yw[0]) / (xw[1] - xw[0]))
                .collect();
            let mut base_slopes = base_secants.clone();
            if entry.get("d1").is_some() {
                for s in strings(entry, "d1") {
                    if let Ok(v) = s.parse::<f64>() {
                        base_slopes.push(v);
                    }
                }
            }

            // ---- the base problem against the mpmath reference; its results are kept for the
            // bit-for-bit comparison of the scaled problems
            let mut base_results: Vec<Vec<Vec<Option<f64>>>> = Vec::new();
            for (qi, &quantity) in quantities.iter().enumerate() {
                let mut per_view = Vec::new();
                for v in views(method, quantity, &x, &y, p) {
                    let mut row = Vec::with_capacity(queries.len());
                    for (i, &q) in queries.iter().enumerate() {
                        let Reference::Number { truth, tol } = tables[qi][i] else {
                            assert!(
                                matches!(tables[qi][i], Reference::Skip),
                                "{pname}: the base result of {method} {quantity} is not a number"
                            );
                            row.push(None);
                            continue;
                        };
                        if outside[i] && oned_range_common::inside_only(v.name) {
                            row.push(None);
                            continue;
                        }
                        let want = expectation(truth, tol, 0);
                        let got: InterpolateResult<f64> = match &v.eval {
                            Ok(f) => f(q),
                            Err(e) => Err(scirs2_interpolate::InterpolateError::ComputationError(
                                format!("CONSTRUCTOR {}: {e}", oned_range_common::variant(e)),
                            )),
                        };
                        let (outcome, ratio) = judge(&got, want);
                        let outcome = match (&v.eval, outcome) {
                            (Err(_), _) => Err("CONSTRUCTOR error"),
                            (_, Ok(_)) => Ok("base problem: within tolerance"),
                            (_, Err(e)) => Err(e),
                        };
                        if let Some(r) = ratio {
                            by_quantity.ratio(quantity, r);
                        }
                        let describe = || {
                            format!(
                                "[{pname}] base problem, {} at q = {q:e}: got {got:?}, want {want:?}",
                                v.name
                            )
                        };
                        by_quantity.note(quantity, outcome, describe);
                        by_regime.note("base problems (unscaled)", outcome, describe);
                        row.push(got.ok().filter(|g| g.is_finite()));
                    }
                    per_view.push(row);
                }
                base_results.push(per_view);
            }

            // ---- every scaling of the mode
            for &(ex, ey) in &pairs {
                let xs: Option<Vec<f64>> = x.iter().map(|&v| scale_exact(v, ex)).collect();
                let ys: Option<Vec<f64>> = y.iter().map(|&v| scale_exact(v, ey)).collect();
                let ps = match (p, method) {
                    (None, _) => Some(None),
                    (Some((a, b)), "second") => scale_exact(a, ey - 2 * ex)
                        .zip(scale_exact(b, ey - 2 * ex))
                        .map(Some),
                    (Some((a, b)), _) => scale_exact(a, ey - ex)
                        .zip(scale_exact(b, ey - ex))
                        .map(Some),
                };
                let (Some(xs), Some(ys), Some(ps)) = (xs, ys, ps) else {
                    combos_skipped += 1;
                    continue;
                };
                combos_used += 1;
                let scaled_queries: Vec<Option<f64>> =
                    queries.iter().map(|&q| scale_exact(q, ex)).collect();
                let (regime_name, inputs_normal) = regime(&xs, &ys, ps, &base_slopes, ex, ey);
                for (qi, &quantity) in quantities.iter().enumerate() {
                    let k = shift(quantity, ex, ey);
                    for (vi, v) in views(method, quantity, &xs, &ys, ps)
                        .into_iter()
                        .enumerate()
                    {
                        for (i, &scaled_query) in scaled_queries.iter().enumerate() {
                            let Some(qs) = scaled_query else {
                                continue;
                            };
                            if outside[i] && oned_range_common::inside_only(v.name) {
                                continue;
                            }
                            let want = match tables[qi][i] {
                                Reference::Skip => continue,
                                Reference::Overflow => Expect::Overflow,
                                Reference::Edge => Expect::Edge { floor: 0.0 },
                                Reference::Number { truth, tol } => expectation(truth, tol, k),
                            };
                            let got: InterpolateResult<f64> = match &v.eval {
                                Ok(f) => f(qs),
                                Err(e) => {
                                    Err(scirs2_interpolate::InterpolateError::ComputationError(
                                        format!(
                                            "CONSTRUCTOR {}: {e}",
                                            oned_range_common::variant(e)
                                        ),
                                    ))
                                }
                            };
                            let (outcome, ratio) = judge(&got, want);
                            let mut outcome = match (&v.eval, outcome) {
                                (Err(_), _) => Err("CONSTRUCTOR error"),
                                (_, o) => o,
                            };
                            let mut below_normal = false;
                            if let (Ok("finite, within tolerance"), Ok(g)) = (outcome, &got) {
                                // the result of the base problem times 2^k, when that is
                                // an exact normal number (or zero)
                                let exact = base_results[qi][vi][i]
                                    .and_then(|b| scale_exact(b, k))
                                    .filter(|e| e.abs() >= f64::MIN_POSITIVE || *e == 0.0);
                                below_normal = g.abs() < f64::MIN_POSITIVE;
                                outcome = match exact {
                                        // (a zero matches a zero of either sign)
                                        Some(e)
                                            if e.to_bits() == g.to_bits()
                                                || (e == 0.0 && *g == 0.0) =>
                                        {
                                            if inputs_normal {
                                                Ok("bit for bit (inputs and result normal)")
                                            } else {
                                                Ok("bit for bit (subnormal inputs)")
                                            }
                                        }
                                        Some(_) if inputs_normal => Err(
                                            "NOT BIT FOR BIT although inputs and result are normal",
                                        ),
                                        Some(_) => Ok("within tolerance (subnormal inputs)"),
                                        None if below_normal => Ok(
                                            "below the normal range: rounded subnormal or zero, within tolerance",
                                        ),
                                        None => Ok("within tolerance (no exact base result)"),
                                    };
                            }
                            if let Some(r) = ratio {
                                if below_normal {
                                    // measured against tol + one quantum 2^-1074
                                    by_quantity.ratio("results below the normal range", r);
                                } else {
                                    by_quantity.ratio(quantity, r);
                                }
                            }
                            let describe = || {
                                format!(
                                        "[{pname}] x*2^{ex} y*2^{ey} ({regime_name}) {} at q = {qs:e}: got {got:?}, want {want:?}, base result {:?}; xs = {xs:?} ys = {ys:?}",
                                        v.name, base_results[qi][vi][i]
                                    )
                            };
                            by_quantity.note(quantity, outcome, describe);
                            by_regime.note(&regime_name, outcome, describe);
                        }
                    }
                }
            }
        }
    }
    println!(
        "method {method}, {}: {base_problems} base problems x {} scale pairs; {combos_used} scaled problems used, {combos_skipped} skipped (a scaled input or end-condition value is not exact)",
        mode_name(),
        pairs.len()
    );
    by_regime.print(&format!("{method} by regime"));
    by_quantity.print(&format!("{method} by quantity"));
    println!(
        "{method}: worst error / (tolerance + 2^-1074) of the results below the normal range: {:.3}",
        by_quantity
            .worst
            .get("results below the normal range")
            .copied()
            .unwrap_or(0.0)
    );
    assert!(
        base_problems >= 14,
        "{method}: only {base_problems} base problems"
    );
    for regime in expected_regimes(method) {
        assert!(
            by_regime.cells.keys().any(|(name, _)| name == regime),
            "{method}: no scaled problem in the regime \"{regime}\""
        );
    }
    assert_eq!(
        by_quantity.failures, 0,
        "{method}: {} of {} checks failed",
        by_quantity.failures, by_quantity.checks
    );
}

/// One test per method, so that they run in parallel and report separately.
macro_rules! sweeps {
    ($($name:ident => $method:literal,)*) => {
        $(
            #[test]
            fn $name() {
                sweep($method);
            }
        )*

        /// Every method of the reference tables has a sweep above.
        #[test]
        fn every_method_of_the_tables_is_swept() {
            let swept = [$($method),*];
            for table in [REFERENCE, REFERENCE_CUBIC] {
                let data = load(table);
                for problem in data["problems"].as_array().unwrap_or_else(|| panic!("no problems")) {
                    for entry in problem["methods"].as_array().unwrap_or_else(|| panic!("no methods")) {
                        let method = text(entry, "method");
                        assert!(swept.contains(&method), "no sweep for the method {method}");
                    }
                }
            }
        }
    };
}

sweeps! {
    scaling_commutes_linear => "linear",
    scaling_commutes_linear_extrapolation => "linear_extrapolate",
    scaling_commutes_nearest => "nearest",
    scaling_commutes_catmull_rom => "catmull",
    scaling_commutes_pchip => "pchip",
    scaling_commutes_pchip_linear_continuation => "pchip_linear",
    scaling_commutes_pchip_cubic_continuation => "pchip_poly",
    scaling_commutes_akima => "akima",
    scaling_commutes_makima => "makima",
    scaling_commutes_cubic_natural => "natural",
    scaling_commutes_cubic_not_a_knot => "not-a-knot",
    scaling_commutes_cubic_clamped => "clamped",
    scaling_commutes_cubic_clamped_zero => "clamped0",
    scaling_commutes_cubic_second_derivative => "second",
    scaling_commutes_cubic_parabolic_runout => "parabolic",
    scaling_commutes_cubic_periodic => "periodic",
    scaling_commutes_monotone_pchip => "mono_pchip",
    scaling_commutes_hyman => "hyman",
    scaling_commutes_steffen => "steffen",
    scaling_commutes_modified_akima => "modakima",
}
