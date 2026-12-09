//! Named regression cases for the 1-D piecewise-linear / piecewise-cubic family at the edges
//! of the floating-point range: the reproducers of the verification pass of 2026-12-08
//! (findings B1, B2, B3, the cubic-spline constructors, "Overflow although the result is
//! representable", integrals whose partial sums leave the range, and extrapolation).
//!
//! Reference: every method evaluated from its definition in mpmath at 4096 bits by
//! `scripts/reference_values/gen_interpolate_oned_range.py` (SciPy 1.17.0 cannot be the
//! reference here, its float64 arithmetic over- and underflows on these inputs; the generator
//! checks its mpmath implementations against SciPy on ordinary input).
//!
//! Contract checked for every public view of a quantity (see `oned_range_common::views`):
//! * the table holds a number: the call returns it within `tol = 16 eps B`, `B` being the sum of
//!   the absolute values of the terms of the formula plus the sensitivity of the knot
//!   derivatives (one more quantum `2^-1074` is allowed for results in the subnormal range);
//! * the table holds "overflow" (the correctly rounded result is infinite): the call returns
//!   `InterpolateError::Overflow`;
//! * a constructor never fails for these inputs, an `Ok` is never NaN or infinite, and no other
//!   error variant appears.
//!
//! A second table, `tests/data/oned_range_graded_reference.json` (same generator), holds cubic
//! splines on graded knots -- gaps that differ by up to 120 orders of magnitude -- in double and
//! in single precision: the data sets of the second verification pass of 2026-12-08 (a
//! not-a-knot constructor that reported a singular system, values with 3 to 13 lost digits, a
//! second derivative of zero at the last knot of a periodic spline) and generated ones.  Its
//! tolerances follow from the linear systems the knot values come from, see the two tests at
//! the end of this file.

mod oned_range_common;

use oned_range_common::{
    expectation_from_table, floats, judge, load, number, params, text, views, Tally,
};

const REFERENCE: &str = include_str!("data/oned_range_regression_reference.json");

#[test]
fn reproducers_of_the_range_edge_findings_match_the_mpmath_reference() {
    let data = load(REFERENCE);
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= 90, "reference table too small");
    let mut tally = Tally::default();
    let mut by_finding = Tally::default();
    for case in cases {
        let name = text(case, "name");
        let finding = text(case, "finding");
        let method = text(case, "method");
        let x = floats(case, "x");
        let y = floats(case, "y");
        let p = params(case);
        let checks = case["checks"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no checks"));
        // views per quantity, built once per case
        let mut built: Vec<(String, Vec<oned_range_common::View>)> = Vec::new();
        for check in checks {
            let quantity = text(check, "quantity");
            if !built.iter().any(|(q, _)| q == quantity) {
                built.push((quantity.to_string(), views(method, quantity, &x, &y, p)));
            }
        }
        for check in checks {
            let quantity = text(check, "quantity");
            let q = number(text(check, "q"));
            let want = expectation_from_table(text(check, "expect"), text(check, "tol"));
            let outside = q < x[0] || q > x[x.len() - 1];
            let vs = &built
                .iter()
                .find(|(name, _)| name == quantity)
                .unwrap_or_else(|| panic!("views of {quantity}"))
                .1;
            for v in vs {
                if outside && oned_range_common::inside_only(v.name) {
                    continue;
                }
                let got = match &v.eval {
                    Ok(f) => f(q),
                    Err(e) => Err(scirs2_interpolate::InterpolateError::ComputationError(
                        format!("CONSTRUCTOR {}: {e}", oned_range_common::variant(e)),
                    )),
                };
                let (outcome, ratio) = judge(&got, want);
                let outcome = match (&v.eval, outcome) {
                    (Err(_), _) => Err("CONSTRUCTOR error"),
                    (_, o) => o,
                };
                let group = format!("{method} {quantity}");
                if let Some(r) = ratio {
                    tally.ratio(&group, r);
                }
                let describe = || {
                    format!(
                        "[{name}] {} at q = {q:e}: got {got:?}, want {want:?}",
                        v.name
                    )
                };
                tally.note(&group, outcome, describe);
                by_finding.note(finding, outcome, describe);
            }
        }
    }
    by_finding.print("by finding");
    tally.print("by method and quantity");
    assert_eq!(
        tally.failures, 0,
        "{} of {} checks failed",
        tally.failures, tally.checks
    );
}

// ------------------------------------------------------------------------------------------
// graded knots
// ------------------------------------------------------------------------------------------

const GRADED: &str = include_str!("data/oned_range_graded_reference.json");
const QUANTITIES: [&str; 5] = ["value", "d1", "d2", "d3", "integral"];

/// The expectation of one point of a graded case: `[number, tolerance]`, `["overflow", _]`
/// (the result exceeds the range) or `["edge", floor]` (the overflow threshold lies within
/// the tolerance of the result: `Overflow`, or a finite number of at least the magnitude
/// `floor`).  `None`: the quantity is not compared at this point.  `quantum` is the spacing
/// of the subnormal numbers of the type.
fn graded_expectation(
    entry: &serde_json::Value,
    quantum: f64,
) -> Option<oned_range_common::Expect> {
    use oned_range_common::Expect;
    let pair = entry.as_array()?;
    let expect = pair[0].as_str().unwrap_or_else(|| panic!("expectation"));
    let tol = pair[1].as_str().unwrap_or_else(|| panic!("tolerance"));
    Some(match expect {
        "overflow" => Expect::Overflow,
        "edge" => Expect::Edge { floor: number(tol) },
        s => {
            let value = number(s);
            let tol = number(tol);
            Expect::Finite {
                value,
                tol: if value != 0.0 || tol != 0.0 {
                    tol + quantum
                } else {
                    tol
                },
            }
        }
    })
}

/// Cubic splines on graded knots (gaps that differ by up to 120 orders of magnitude), double
/// precision: the data sets of the second verification pass of 2026-12-08 (a not-a-knot
/// constructor that reported a singular system, lost digits, a second derivative of zero at
/// the last knot of a periodic spline) and generated ones, each with every end condition,
/// through every public view of the value, the three derivatives and the integral.
///
/// The tolerance is the one that follows from the way the knot slopes and the knot second
/// derivatives are computed (two diagonally dominant systems, elimination without
/// interchanges): `16 eps` times the terms of the evaluation formula in absolute value plus
/// `|A^-1| (3 |A| |v| + |b|)` for the knot values used.  It contains no "largest secant of
/// the data" and no "largest gap".
#[test]
fn graded_knots_match_the_mpmath_reference() {
    let data = load(GRADED);
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= 140, "reference table too small");
    let mut tally = Tally::default();
    let mut by_origin = Tally::default();
    for case in cases {
        let name = text(case, "name");
        let method = text(case, "method");
        let x = floats(case, "x");
        let y = floats(case, "y");
        let p = params(case);
        let queries = floats(case, "q");
        let origin = if name.contains("(set ") {
            "generated data sets"
        } else {
            "data sets of the verification pass"
        };
        for quantity in QUANTITIES {
            let column = case[quantity]
                .as_array()
                .unwrap_or_else(|| panic!("{name}: no {quantity}"));
            assert_eq!(column.len(), queries.len(), "{name}: {quantity}");
            let vs = views(method, quantity, &x, &y, p);
            for (&q, entry) in queries.iter().zip(column) {
                let Some(want) = graded_expectation(entry, f64::from_bits(1)) else {
                    continue;
                };
                for v in &vs {
                    let got = match &v.eval {
                        Ok(f) => f(q),
                        Err(e) => Err(scirs2_interpolate::InterpolateError::ComputationError(
                            format!("CONSTRUCTOR {}: {e}", oned_range_common::variant(e)),
                        )),
                    };
                    let (outcome, ratio) = judge(&got, want);
                    let outcome = match (&v.eval, outcome) {
                        (Err(_), _) => Err("CONSTRUCTOR error"),
                        (_, o) => o,
                    };
                    let group = format!("{method} {quantity}");
                    if let Some(r) = ratio {
                        tally.ratio(&group, r);
                    }
                    let describe = || {
                        format!(
                            "[{name}] {} at q = {q:e}: got {got:?}, want {want:?}",
                            v.name
                        )
                    };
                    tally.note(&group, outcome, describe);
                    by_origin.note(origin, outcome, describe);
                }
            }
        }
    }
    by_origin.print("graded knots, double precision, by origin");
    tally.print("graded knots, double precision, by end condition and quantity");
    assert_eq!(
        tally.failures, 0,
        "{} of {} checks failed",
        tally.failures, tally.checks
    );
}

/// The same in single precision (where a gap ratio of `1e8` already exceeds `1 / eps`),
/// through `CubicSpline<f32>` and the piecewise polynomials made from it.
#[test]
fn graded_knots_in_single_precision_match_the_mpmath_reference() {
    use scirs2_core::ndarray::Array1;
    use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
    use scirs2_interpolate::spline_calculus::{spline_antiderivative, spline_derivative};
    use scirs2_interpolate::InterpolateResult;

    let data = load(GRADED);
    let cases = data["single"]
        .as_array()
        .unwrap_or_else(|| panic!("no single-precision cases"));
    assert!(cases.len() >= 90, "reference table too small");
    let quantum = f64::from(f32::from_bits(1));
    let widen = |r: InterpolateResult<f32>| r.map(f64::from);
    let mut tally = Tally::default();
    for case in cases {
        let name = text(case, "name");
        let method = text(case, "method");
        let x: Array1<f32> = floats(case, "x").iter().map(|&v| v as f32).collect();
        let y: Array1<f32> = floats(case, "y").iter().map(|&v| v as f32).collect();
        let p = params(case).map(|(a, b)| (a as f32, b as f32));
        let bc = match (method, p) {
            ("natural", _) => SplineBoundaryCondition::Natural,
            ("not-a-knot", _) => SplineBoundaryCondition::NotAKnot,
            ("parabolic", _) => SplineBoundaryCondition::ParabolicRunout,
            ("periodic", _) => SplineBoundaryCondition::Periodic,
            ("clamped", Some((a, b))) => SplineBoundaryCondition::Clamped(a, b),
            ("second", Some((a, b))) => SplineBoundaryCondition::SecondDerivative(a, b),
            other => panic!("{name}: {other:?}"),
        };
        let queries: Vec<f32> = floats(case, "q").iter().map(|&v| v as f32).collect();
        let spline = CubicSpline::with_boundary_condition(&x.view(), &y.view(), bc);
        for (order, quantity) in QUANTITIES.iter().enumerate() {
            let column = case[*quantity]
                .as_array()
                .unwrap_or_else(|| panic!("{name}: no {quantity}"));
            // the polynomial views of the quantity
            let polynomial = spline.as_ref().ok().map(|s| {
                if *quantity == "integral" {
                    spline_antiderivative(s)
                } else {
                    spline_derivative(s, order)
                }
            });
            for (&q, entry) in queries.iter().zip(column) {
                let Some(want) = graded_expectation(entry, quantum) else {
                    continue;
                };
                let mut results: Vec<(&str, InterpolateResult<f64>)> = Vec::new();
                match &spline {
                    Err(e) => results.push((
                        "CubicSpline<f32>",
                        Err(scirs2_interpolate::InterpolateError::ComputationError(
                            format!("CONSTRUCTOR {}: {e}", oned_range_common::variant(e)),
                        )),
                    )),
                    Ok(s) => {
                        let native = match *quantity {
                            "value" => s.evaluate(q),
                            "integral" => s.integrate(x[0], q),
                            _ => s.derivative_n(q, order),
                        };
                        results.push(("CubicSpline<f32>", widen(native)));
                        // the last knot of a periodic spline belongs to its first piece for
                        // the spline and to the last piece for the polynomial: S''' differs
                        // there (and is not in the table), everything else agrees
                        match &polynomial {
                            Some(Ok(pp)) => {
                                results.push(("piecewise polynomial", widen(pp.evaluate(q))))
                            }
                            Some(Err(e)) => results.push((
                                "piecewise polynomial",
                                Err(scirs2_interpolate::InterpolateError::ComputationError(
                                    format!("CONVERSION {}: {e}", oned_range_common::variant(e)),
                                )),
                            )),
                            None => {}
                        }
                    }
                }
                for (view, got) in results {
                    let (outcome, ratio) = judge(&got, want);
                    let outcome = if spline.is_err() {
                        Err("CONSTRUCTOR error")
                    } else {
                        outcome
                    };
                    let group = format!("{method} {quantity}");
                    if let Some(r) = ratio {
                        tally.ratio(&group, r);
                    }
                    tally.note(&group, outcome, || {
                        format!("[{name}] {view} at q = {q:e}: got {got:?}, want {want:?}")
                    });
                }
            }
        }
    }
    tally.print("graded knots, single precision, by end condition and quantity");
    assert_eq!(
        tally.failures, 0,
        "{} of {} checks failed",
        tally.failures, tally.checks
    );
}
