//! Reference test of constrained splines (`scirs2_interpolate::constrained`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_constrained.py`
//! (SciPy 1.17.0, NumPy 2.4.2).  Every case there is the convex quadratic program of the
//! module documentation, built independently of the Rust code from SciPy's B-spline
//! routines (`BSpline.design_matrix`, `BSpline(...).derivative()`, an exact roughness
//! matrix) on the knot vector the Rust builder documents, solved by a different algorithm
//! (Lawson-Hanson NNLS reduction plus an active-set polish with `numpy.linalg.solve`) and
//! CERTIFIED by the KKT conditions to 1e-10 before it is written (stationarity, primal
//! feasibility, multipliers >= 0, complementarity).  For a strictly convex QP the KKT point
//! is the unique optimum, so the table does not depend on the solver that found it.
//!
//! Compared per case: the knot vector, the optimal coefficients, the objective value, the
//! counts of coefficients / equalities / inequalities, the active set (every strictly
//! active reference condition must be active in Rust and every active condition in Rust
//! must be strictly or weakly active in the reference), and the spline value, first and
//! second derivative on a grid that avoids the knots.  Infeasible interpolation cases must
//! be an error whose message names the reason; they are certified infeasible in the
//! generator by an LP (HiGHS, status 2).
//!
//! Tolerances (stated, not fitted): coefficients, values, derivatives and the objective
//! `max(1e-9, 1e-12 * cond) * scale`, where `cond` is the 2-norm condition number of the
//! reduced Hessian recorded in the table and `scale` the data scale
//! (`max(max|y|, max|reference quantity|)`).  Interpolation conditions: `1e-12 * scale`.
//!
//! Property tests without tables (below): every constraint holds on a fine grid (2,500 points by default, 10,000 under
//! `SCIRS2_FULL_SWEEP`);
//! invariance under scaling x and y by powers of two; the unconstrained fits reproduce
//! `make_interp_bspline` (not-a-knot knots) and `make_lsq_bspline`; error behaviour.

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_interpolate::bspline::{make_interp_bspline, make_lsq_bspline, ExtrapolateMode};
use scirs2_interpolate::constrained::{
    concave_spline, convex_spline, monotone_convex_spline, monotone_decreasing_spline,
    monotone_increasing_spline, positive_spline, BoundaryCondition, ConstrainedSpline,
    ConstrainedSplineBuilder, Constraint, ConstraintType, FittingMethod, KnotPlacement,
};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/constrained_reference.json");

const MIN_CASES: usize = 90;
const MIN_INFEASIBLE: usize = 5;

// ---------------------------------------------------------------------------------------
// reference-case plumbing
// ---------------------------------------------------------------------------------------

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("expected a string-encoded number, got {v}"))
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

fn constraint_from(c: &Value) -> Constraint<f64> {
    let ty = c["type"].as_str().unwrap_or("?");
    let lo = c.get("x_min").map(num);
    let hi = c.get("x_max").map(num);
    let bound = c.get("bound").map(num).unwrap_or(0.0);
    match ty {
        "monotone_increasing" => Constraint::monotone_increasing(lo, hi),
        "monotone_decreasing" => Constraint::monotone_decreasing(lo, hi),
        "convex" => Constraint::convex(lo, hi),
        "concave" => Constraint::concave(lo, hi),
        "positive" => Constraint::positive(lo, hi),
        "upper_bound" => Constraint::upper_bound(lo, hi, bound),
        "lower_bound" => Constraint::lower_bound(lo, hi, bound),
        other => panic!("unknown constraint type {other}"),
    }
}

fn boundary_from(v: &Value) -> BoundaryCondition {
    if v.is_null() {
        return BoundaryCondition::None;
    }
    if v.as_str() == Some("periodic") {
        return BoundaryCondition::Periodic;
    }
    let arr = v.as_array().unwrap_or_else(|| panic!("bad boundary {v}"));
    let kind = arr[0].as_str().unwrap_or("?");
    let val = num(&arr[1]);
    match kind {
        "first" => BoundaryCondition::FirstDerivative(val),
        "second" => BoundaryCondition::SecondDerivative(val),
        "natural" => BoundaryCondition::Natural,
        other => panic!("unknown boundary condition {other}"),
    }
}

/// Fit one case through the public API: the plain constructors where they suffice, the
/// builder for weights, fixed conditions, boundary conditions and non-default knots.
fn fit_case(case: &Value) -> Result<ConstrainedSpline<f64>, String> {
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let k = case["k"].as_u64().unwrap_or(3) as usize;
    let method = case["method"].as_str().unwrap_or("?");
    let constraints: Vec<Constraint<f64>> = case["constraints"]
        .as_array()
        .map(|a| a.iter().map(constraint_from).collect())
        .unwrap_or_default();
    let num_knots = case
        .get("num_knots")
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let lambda = case.get("lambda").map(num);
    let knots = case["knots"].as_str().unwrap_or("auto");
    let fixed = case["fixed"].as_array().cloned().unwrap_or_default();
    let weights = case.get("w").map(|_| Array1::from_vec(floats(case, "w")));
    let left = boundary_from(&case["left"]);
    let right = boundary_from(&case["right"]);
    let ext = ExtrapolateMode::Extrapolate;

    let plain = knots == "auto"
        && fixed.is_empty()
        && weights.is_none()
        && left == BoundaryCondition::None
        && right == BoundaryCondition::None;
    if plain {
        let r = match method {
            "interpolation" => {
                ConstrainedSpline::interpolate(&x.view(), &y.view(), constraints, k, ext)
            }
            "least_squares" => ConstrainedSpline::least_squares(
                &x.view(),
                &y.view(),
                constraints,
                num_knots.unwrap_or(0),
                k,
                ext,
            ),
            "penalized" => ConstrainedSpline::penalized(
                &x.view(),
                &y.view(),
                constraints,
                num_knots.unwrap_or(0),
                k,
                lambda.unwrap_or(0.0),
                ext,
            ),
            other => panic!("unknown method {other}"),
        };
        return r.map_err(|e| e.to_string());
    }

    let mut b = ConstrainedSplineBuilder::new(&x.view(), &y.view())
        .degree(k)
        .constraints(constraints)
        .extrapolate(ext)
        .left_boundary(left)
        .right_boundary(right);
    b = match method {
        "interpolation" => b.method(FittingMethod::Interpolation),
        "least_squares" => b.method(FittingMethod::LeastSquares),
        "penalized" => b.method(FittingMethod::Penalized),
        other => panic!("unknown method {other}"),
    };
    if let Some(nk) = num_knots {
        b = b.num_knots(nk);
    }
    if let Some(l) = lambda {
        b = b.lambda(l);
    }
    match knots {
        "auto" => {}
        "notaknot" => b = b.knots(KnotPlacement::NotAKnot),
        "interior" => b = b.knots(KnotPlacement::Interior(floats(case, "interior"))),
        other => panic!("unknown knot placement {other}"),
    }
    if let Some(w) = &weights {
        b = b.weights(&w.view());
    }
    for f in &fixed {
        let fx = num(&f[0]);
        let order = f[1].as_u64().unwrap_or(0) as usize;
        let val = num(&f[2]);
        b = if order == 0 {
            b.fix_value(fx, val)
        } else {
            b.fix_derivative(fx, order, val)
        };
    }
    b.build().map_err(|e| e.to_string())
}

#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_ratio: f64,
    worst_abs: f64,
    worst_where: String,
}

#[derive(Default)]
struct Report {
    buckets: BTreeMap<String, Worst>,
    failures: Vec<String>,
}

impl Report {
    fn check(&mut self, quantity: &str, got: f64, want: f64, tol: f64, loc: &str) {
        let bucket = self.buckets.entry(quantity.to_string()).or_default();
        bucket.checked += 1;
        let abs = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let ratio = abs / tol;
        let bad = abs.is_nan() || abs > tol;
        if bad {
            bucket.failed += 1;
            self.failures.push(format!(
                "{quantity} {loc}: got={got:e} want={want:e} err={abs:.3e} tol={tol:.3e}"
            ));
        }
        if ratio > bucket.worst_ratio || bucket.worst_where.is_empty() {
            bucket.worst_ratio = ratio;
            bucket.worst_abs = abs;
            bucket.worst_where = format!("{loc} got={got:e} want={want:e}");
        }
    }

    fn check_true(&mut self, quantity: &str, ok: bool, loc: String) {
        let bucket = self.buckets.entry(quantity.to_string()).or_default();
        bucket.checked += 1;
        if !ok {
            bucket.failed += 1;
            self.failures.push(format!("{quantity} {loc}"));
        }
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<40} {:>8} {:>7} {:>11} {:>11}  worst at",
            "quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<40} {:>8} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let checked: usize = self.buckets.values().map(|w| w.checked).sum();
        let failed: usize = self.buckets.values().map(|w| w.failed).sum();
        for f in self.failures.iter().take(30) {
            println!("FAILURE: {f}");
        }
        println!("SUMMARY ({what}): {checked} checks run, {failed} failed");
        assert!(
            self.failures.is_empty(),
            "{what}: {failed} of {checked} checks deviate from the reference; the first 30 are printed above"
        );
    }
}

fn pairs(v: &Value, key: &str) -> Vec<(usize, usize)> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|p| {
                    (
                        p[0].as_u64().unwrap_or(0) as usize,
                        p[1].as_u64().unwrap_or(0) as usize,
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn constrained_splines_match_certified_reference_qp() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let cases = data["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("no cases"));
    assert!(cases.len() >= MIN_CASES, "only {} cases", cases.len());
    let mut rep = Report::default();
    let mut infeasible = 0usize;

    for case in cases {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let result = fit_case(case);

        if case.get("expect_error").and_then(Value::as_bool) == Some(true) {
            infeasible += 1;
            match result {
                Ok(_) => rep.check_true(
                    "infeasible case is an error",
                    false,
                    format!("{name}: a spline was returned"),
                ),
                Err(msg) => {
                    rep.check_true(
                        "infeasible case is an error",
                        msg.contains("infeasible"),
                        format!("{name}: message does not say infeasible: {msg}"),
                    );
                    let reason = case["error_reason"].as_str().unwrap_or("");
                    let named = match reason {
                        "data" => msg.contains("the data"),
                        _ => msg.contains("coefficient condition"),
                    };
                    rep.check_true(
                        "error names the reason",
                        named,
                        format!("{name}: reason {reason} not named in: {msg}"),
                    );
                }
            }
            continue;
        }

        let spline = match result {
            Ok(s) => s,
            Err(e) => {
                rep.check_true("fit succeeds", false, format!("{name}: {e}"));
                continue;
            }
        };
        let y = floats(case, "y");
        let ymax = max_abs(&y).max(1e-300);
        let cond = num(&case["cond_reduced_hessian"]);
        let rel = 1e-9_f64.max(1e-12 * cond);
        let k = case["k"].as_u64().unwrap_or(3) as usize;

        // knots
        let t_ref = floats(case, "t");
        let t_got: Vec<f64> = spline.bspline().knot_vector().to_vec();
        rep.check_true(
            "knot count",
            t_got.len() == t_ref.len(),
            format!("{name}: {} vs {}", t_got.len(), t_ref.len()),
        );
        if t_got.len() == t_ref.len() {
            for (i, (a, b)) in t_got.iter().zip(&t_ref).enumerate() {
                rep.check(
                    "knots",
                    *a,
                    *b,
                    1e-12 * ymax.max(b.abs()).max(1.0),
                    &format!("{name} t[{i}]"),
                );
            }
        }

        // coefficients
        let c_ref = floats(case, "c");
        let c_got: Vec<f64> = spline.bspline().coefficients().to_vec();
        rep.check_true(
            "coefficient count",
            c_got.len() == c_ref.len(),
            format!("{name}: {} vs {}", c_got.len(), c_ref.len()),
        );
        let cscale = ymax.max(max_abs(&c_ref));
        if c_got.len() == c_ref.len() {
            for (i, (a, b)) in c_got.iter().zip(&c_ref).enumerate() {
                rep.check(
                    "coefficients",
                    *a,
                    *b,
                    rel * cscale,
                    &format!("{name} c[{i}]"),
                );
            }
        }

        // diagnostics: objective, counts, active set
        let diag = spline.diagnostics();
        let obj_ref = num(&case["objective"]);
        rep.check(
            "objective",
            diag.objective,
            obj_ref,
            rel * obj_ref.abs().max(ymax * ymax * 1e-3).max(1e-12),
            &name,
        );
        rep.check_true(
            "num_coefficients",
            diag.num_coefficients == case["num_coefficients"].as_u64().unwrap_or(0) as usize,
            format!("{name}: {}", diag.num_coefficients),
        );
        rep.check_true(
            "num_equalities",
            diag.num_equalities == case["num_equalities"].as_u64().unwrap_or(0) as usize,
            format!(
                "{name}: {} vs {}",
                diag.num_equalities, case["num_equalities"]
            ),
        );
        rep.check_true(
            "num_inequalities",
            diag.num_inequalities == case["num_inequalities"].as_u64().unwrap_or(0) as usize,
            format!(
                "{name}: {} vs {}",
                diag.num_inequalities, case["num_inequalities"]
            ),
        );
        let strict = pairs(case, "active_strict");
        let weak = pairs(case, "active_weak");
        let got_active: Vec<(usize, usize)> = diag
            .active
            .iter()
            .map(|a| (a.constraint_index, a.row_index))
            .collect();
        for p in &strict {
            rep.check_true(
                "strictly active condition is active",
                got_active.contains(p),
                format!("{name}: reference active {p:?}, Rust active {got_active:?}"),
            );
        }
        for p in &got_active {
            rep.check_true(
                "active condition is active in the reference",
                strict.contains(p) || weak.contains(p),
                format!("{name}: Rust active {p:?} is inactive in the reference ({strict:?} / {weak:?})"),
            );
        }

        // spline values on the grid
        let grid = floats(case, "grid");
        let v_ref = floats(case, "value");
        let d1_ref = floats(case, "d1");
        let d2_ref = floats(case, "d2");
        let tol_v = rel * ymax.max(max_abs(&v_ref));
        let tol_d1 = rel * ymax.max(max_abs(&d1_ref));
        let tol_d2 = rel * ymax.max(max_abs(&d2_ref));
        for (i, &g) in grid.iter().enumerate() {
            let loc = format!("{name} x={g:e}");
            match spline.evaluate(g) {
                Ok(v) => rep.check("value", v, v_ref[i], tol_v, &loc),
                Err(e) => rep.check_true("evaluate", false, format!("{loc}: {e}")),
            }
            match spline.derivative(g, 1) {
                Ok(v) => rep.check("first derivative", v, d1_ref[i], tol_d1, &loc),
                Err(e) => rep.check_true("derivative", false, format!("{loc}: {e}")),
            }
            if k >= 2 {
                match spline.derivative(g, 2) {
                    Ok(v) => rep.check("second derivative", v, d2_ref[i], tol_d2, &loc),
                    Err(e) => rep.check_true("derivative", false, format!("{loc}: {e}")),
                }
            }
        }

        // interpolation: the data are reproduced
        if case["method"].as_str() == Some("interpolation") {
            let x = floats(case, "x");
            for (i, &xi) in x.iter().enumerate() {
                match spline.evaluate(xi) {
                    Ok(v) => rep.check(
                        "interpolation condition",
                        v,
                        y[i],
                        1e-12 * ymax,
                        &format!("{name} x={xi:e}"),
                    ),
                    Err(e) => rep.check_true("evaluate", false, format!("{name}: {e}")),
                }
            }
        }

        // the guarantee: the coefficient conditions hold and the sampled report agrees
        rep.check_true(
            "coefficient conditions hold",
            spline.check_coefficient_conditions().unwrap_or(false),
            name.clone(),
        );
        rep.check_true(
            "validate_constraints",
            spline.validate_constraints(200).unwrap_or(false),
            name.clone(),
        );
        rep.check_true(
            "KKT certificate of the solver",
            diag.kkt_residual <= 1e-8,
            format!("{name}: {:e}", diag.kkt_residual),
        );
    }
    assert!(
        infeasible >= MIN_INFEASIBLE,
        "only {infeasible} infeasible cases"
    );
    rep.print_and_assert("constrained splines vs certified reference QP");
}

// ---------------------------------------------------------------------------------------
// property tests (no tables)
// ---------------------------------------------------------------------------------------

fn noisy_increasing(n: usize) -> (Array1<f64>, Array1<f64>) {
    let x = Array1::linspace(0.0, 5.0, n);
    let y = x.mapv(|v: f64| 1.0 - (-0.6 * v).exp())
        + Array1::from_iter((0..n).map(|i| 0.06 * (12.9898 * i as f64).sin()));
    (x, y)
}

fn fine_grid(lo: f64, hi: f64) -> Vec<f64> {
    grid_of(lo, hi, FULL_GRID_POINTS)
}

/// `m` equidistant points from `lo` to `hi` (both included).
fn grid_of(lo: f64, hi: f64, m: usize) -> Vec<f64> {
    (0..m)
        .map(|i| lo + (hi - lo) * (i as f64) / ((m - 1) as f64))
        .collect()
}

/// Grid size of the full sweep.
const FULL_GRID_POINTS: usize = 10_000;
/// Grid size of the default (reduced) sweep: the B-spline pieces have degree <= 5 and the
/// fits have at most a dozen knot intervals, so a violation narrower than 1/2,500 of the
/// domain is not a realistic failure; `SCIRS2_FULL_SWEEP` runs the 10,000 point grid.
const REDUCED_GRID_POINTS: usize = 2_500;

/// `SCIRS2_FULL_SWEEP` set (any value): the full sizes of the sweep tests.
fn full_sweep() -> bool {
    std::env::var_os("SCIRS2_FULL_SWEEP").is_some()
}

/// Check every constraint of `spline` on a grid of `points` points (to rounding); returns the
/// number of point checks made.
fn assert_constraints_on_grid(
    spline: &ConstrainedSpline<f64>,
    label: &str,
    points: usize,
) -> usize {
    let mut checked = 0usize;
    let (lo, hi) = spline.bspline().domain();
    for c in spline.constraints() {
        let a = c.x_min().unwrap_or(lo).max(lo);
        let b = c.x_max().unwrap_or(hi).min(hi);
        let grid = grid_of(a, b, points);
        let scale = spline
            .bspline()
            .coefficients()
            .iter()
            .fold(1.0_f64, |m, v| m.max(v.abs()));
        let order = match c.constraint_type() {
            ConstraintType::MonotoneIncreasing | ConstraintType::MonotoneDecreasing => 1,
            ConstraintType::Convex | ConstraintType::Concave => 2,
            _ => 0,
        };
        // the derivative of the order the scale uses; the monotone / convex checks below need
        // exactly this value again, so it is computed once per point
        let dvals: Vec<f64> = grid
            .iter()
            .map(|&x| spline.derivative(x, order).unwrap_or(f64::NAN))
            .collect();
        let dscale = dvals.iter().map(|d| d.abs()).fold(scale, f64::max);
        let tol = 1e-9 * dscale;
        for (&x, &dval) in grid.iter().zip(&dvals) {
            let (v, ok) = match c.constraint_type() {
                ConstraintType::MonotoneIncreasing => (dval, dval >= -tol),
                ConstraintType::MonotoneDecreasing => (dval, dval <= tol),
                ConstraintType::Convex => (dval, dval >= -tol),
                ConstraintType::Concave => (dval, dval <= tol),
                ConstraintType::Positive => {
                    let d = spline.evaluate(x).unwrap_or(f64::NAN);
                    (d, d >= -tol)
                }
                ConstraintType::LowerBound => {
                    let d = spline.evaluate(x).unwrap_or(f64::NAN);
                    let bnd = c.parameter().unwrap_or(0.0);
                    (d - bnd, d >= bnd - tol)
                }
                ConstraintType::UpperBound => {
                    let d = spline.evaluate(x).unwrap_or(f64::NAN);
                    let bnd = c.parameter().unwrap_or(0.0);
                    (d - bnd, d <= bnd + tol)
                }
            };
            assert!(
                ok,
                "{label}: {:?} violated at x={x}: {v:e} (tol {tol:e})",
                c.constraint_type()
            );
            checked += 1;
        }
    }
    checked
}

#[test]
fn constraints_hold_everywhere_on_a_fine_grid() {
    let (x, y) = noisy_increasing(16);
    let xd = Array1::linspace(-1.0, 2.0, 14);
    let yd = xd.mapv(|v: f64| 0.5 * v * v + 0.3 * v)
        + Array1::from_iter((0..14).map(|i| 0.12 * (12.9898 * i as f64 + 1.0).sin()));
    let ext = ExtrapolateMode::Extrapolate;
    let points = if full_sweep() {
        FULL_GRID_POINTS
    } else {
        REDUCED_GRID_POINTS
    };
    let mut point_checks = 0usize;
    let mut count = 0;
    for k in [1usize, 2, 3, 5] {
        // least squares, penalized, interpolation x several constraint types
        let mono = vec![Constraint::monotone_increasing(None, None)];
        let s = ConstrainedSpline::least_squares(&x.view(), &y.view(), mono.clone(), 4, k, ext)
            .expect("ls monotone");
        point_checks += assert_constraints_on_grid(&s, &format!("ls monotone k={k}"), points);
        let s = ConstrainedSpline::penalized(&x.view(), &y.view(), mono, 6, k, 1e-6, ext)
            .expect("pen monotone");
        point_checks += assert_constraints_on_grid(&s, &format!("pen monotone k={k}"), points);
        let dec = vec![Constraint::monotone_decreasing(None, None)];
        let s = ConstrainedSpline::least_squares(&x.view(), &y.view(), dec, 3, k, ext)
            .expect("ls decreasing");
        point_checks += assert_constraints_on_grid(&s, &format!("ls decreasing k={k}"), points);
        let pos = vec![
            Constraint::positive(None, None),
            Constraint::upper_bound(Some(1.0), Some(4.0), 0.8),
        ];
        let s = ConstrainedSpline::least_squares(&x.view(), &y.view(), pos, 4, k, ext)
            .expect("ls positive/upper");
        point_checks += assert_constraints_on_grid(&s, &format!("ls positive+upper k={k}"), points);
        let low = vec![Constraint::lower_bound(Some(0.0), Some(2.0), 0.3)];
        let s = ConstrainedSpline::penalized(&x.view(), &y.view(), low, 5, k, 1e-3, ext)
            .expect("pen lower");
        point_checks += assert_constraints_on_grid(&s, &format!("pen lower k={k}"), points);
        count += 5;
        if k >= 2 {
            let cvx = vec![Constraint::convex(None, None)];
            let s =
                ConstrainedSpline::least_squares(&xd.view(), &yd.view(), cvx.clone(), 3, k, ext)
                    .expect("ls convex");
            point_checks += assert_constraints_on_grid(&s, &format!("ls convex k={k}"), points);
            let s = ConstrainedSpline::penalized(&xd.view(), &yd.view(), cvx, 5, k, 1e-3, ext)
                .expect("pen convex");
            point_checks += assert_constraints_on_grid(&s, &format!("pen convex k={k}"), points);
            let ccv = vec![Constraint::concave(Some(0.0), Some(1.5))];
            let s = ConstrainedSpline::least_squares(&xd.view(), &yd.view(), ccv, 3, k, ext)
                .expect("ls concave sub");
            point_checks +=
                assert_constraints_on_grid(&s, &format!("ls concave sub k={k}"), points);
            let both = vec![
                Constraint::monotone_increasing(None, None),
                Constraint::convex(None, None),
            ];
            let xe = Array1::linspace(0.0, 3.0, 12);
            let ye = xe.mapv(|v: f64| (0.8 * v).exp() - 1.0);
            let s = ConstrainedSpline::interpolate(&xe.view(), &ye.view(), both, k, ext)
                .expect("interp monotone+convex");
            point_checks +=
                assert_constraints_on_grid(&s, &format!("interp monotone+convex k={k}"), points);
            count += 4;
        }
    }
    // the convenience functions interpolate and satisfy their constraint everywhere,
    // including the original (previously non-monotone) data of the validate_constraints doc test
    let xo = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let yo = Array1::from_vec(vec![0.0, 0.8, 1.5, 1.9, 2.3, 2.5]);
    for k in [1usize, 2, 3, 5] {
        let s = monotone_increasing_spline(&xo.view(), &yo.view(), k, ext).expect("monotone inc");
        point_checks +=
            assert_constraints_on_grid(&s, &format!("monotone_increasing_spline k={k}"), points);
        for (i, &xi) in xo.iter().enumerate() {
            assert!((s.evaluate(xi).expect("eval") - yo[i]).abs() < 1e-12);
        }
        let yr = Array1::from_iter(yo.iter().rev().copied());
        let s = monotone_decreasing_spline(&xo.view(), &yr.view(), k, ext).expect("monotone dec");
        point_checks +=
            assert_constraints_on_grid(&s, &format!("monotone_decreasing_spline k={k}"), points);
        count += 2;
    }
    let xq = Array1::linspace(-1.0, 2.0, 8);
    let yq = xq.mapv(|v: f64| 0.5 * v * v + 0.3 * v);
    for k in [2usize, 3, 5] {
        let s = convex_spline(&xq.view(), &yq.view(), k, ext).expect("convex");
        point_checks += assert_constraints_on_grid(&s, &format!("convex_spline k={k}"), points);
        let yc = yq.mapv(|v| -v);
        let s = concave_spline(&xq.view(), &yc.view(), k, ext).expect("concave");
        point_checks += assert_constraints_on_grid(&s, &format!("concave_spline k={k}"), points);
        let xp = Array1::from_vec((0..7).map(|i| i as f64).collect());
        let yp = Array1::from_vec(vec![1.0, 0.04, 0.01, 0.01, 0.05, 0.6, 1.3]);
        let s = positive_spline(&xp.view(), &yp.view(), k, ext).expect("positive");
        point_checks += assert_constraints_on_grid(&s, &format!("positive_spline k={k}"), points);
        let xe = Array1::linspace(0.0, 3.0, 8);
        let ye = xe.mapv(|v: f64| (0.8 * v).exp() - 1.0);
        let s = monotone_convex_spline(&xe.view(), &ye.view(), true, true, k, ext).expect("mc");
        point_checks +=
            assert_constraints_on_grid(&s, &format!("monotone_convex_spline k={k}"), points);
        count += 4;
    }
    println!(
        "constraints_hold_everywhere_on_a_fine_grid: mode={}, {count} fits, {points} grid points per \
         constraint, {point_checks} point checks",
        if full_sweep() {
            "FULL sweep (SCIRS2_FULL_SWEEP set)"
        } else {
            "reduced default sweep (SCIRS2_FULL_SWEEP=1 runs the full one)"
        }
    );
    assert!(count >= 50, "only {count} property fits ran");
}

#[test]
fn results_are_invariant_under_power_of_two_scaling() {
    let (x, y) = noisy_increasing(16);
    let ext = ExtrapolateMode::Extrapolate;
    for (ax, ay) in [(3i32, -2i32), (-2, 4), (5, 5)] {
        let sx = 2.0_f64.powi(ax);
        let sy = 2.0_f64.powi(ay);
        let x2 = x.mapv(|v| v * sx);
        let y2 = y.mapv(|v| v * sy);
        let probe: Vec<f64> = (0..400).map(|i| 5.0 * (i as f64) / 399.0).collect();
        for k in [2usize, 3, 5] {
            let cons = |sx: f64, sy: f64| {
                vec![
                    Constraint::monotone_increasing(None, None),
                    Constraint::upper_bound(Some(1.0 * sx), Some(4.0 * sx), 0.8 * sy),
                ]
            };
            // least squares
            let a =
                ConstrainedSpline::least_squares(&x.view(), &y.view(), cons(1.0, 1.0), 4, k, ext)
                    .expect("base ls");
            let b =
                ConstrainedSpline::least_squares(&x2.view(), &y2.view(), cons(sx, sy), 4, k, ext)
                    .expect("scaled ls");
            // penalized: lambda scales as sx^3 (k >= 2: lambda * L^(1 - 2d) is invariant)
            let lam = 1e-3;
            let pa =
                ConstrainedSpline::penalized(&x.view(), &y.view(), cons(1.0, 1.0), 6, k, lam, ext)
                    .expect("base pen");
            let pb = ConstrainedSpline::penalized(
                &x2.view(),
                &y2.view(),
                cons(sx, sy),
                6,
                k,
                lam * sx.powi(3),
                ext,
            )
            .expect("scaled pen");
            // interpolation
            let ia = ConstrainedSpline::interpolate(
                &x.view(),
                &y.view(),
                vec![Constraint::monotone_increasing(None, None)],
                k,
                ext,
            );
            let ib = ConstrainedSpline::interpolate(
                &x2.view(),
                &y2.view(),
                vec![Constraint::monotone_increasing(None, None)],
                k,
                ext,
            );
            let pairs: Vec<(&str, ConstrainedSpline<f64>, ConstrainedSpline<f64>)> = {
                let mut v = vec![("ls", a, b), ("pen", pa, pb)];
                match (ia, ib) {
                    (Ok(p), Ok(q)) => v.push(("interp", p, q)),
                    (Err(_), Err(_)) => {}
                    (Ok(_), Err(e)) | (Err(e), Ok(_)) => {
                        panic!("feasibility changed under scaling (k={k}): {e}")
                    }
                }
                v
            };
            for (label, p, q) in pairs {
                let ymax = max_abs(y.as_slice().unwrap_or(&[]));
                for &xv in &probe {
                    let va = p.evaluate(xv).expect("eval");
                    let vb = q.evaluate(xv * sx).expect("eval scaled");
                    assert!(
                        (vb - va * sy).abs() <= 1e-9 * ymax * sy,
                        "{label} k={k} scaling ({ax},{ay}) x={xv}: {va} * {sy} vs {vb}"
                    );
                    let da = p.derivative(xv, 1).expect("d");
                    let db = q.derivative(xv * sx, 1).expect("d scaled");
                    assert!(
                        (db - da * sy / sx).abs()
                            <= 1e-8 * (ymax * sy / sx).max(da.abs() * sy / sx),
                        "{label} k={k} derivative scaling ({ax},{ay}) x={xv}"
                    );
                }
            }
        }
    }
}

#[test]
fn unconstrained_fits_reproduce_the_plain_interpolant_and_least_squares_fit() {
    let ext = ExtrapolateMode::Extrapolate;
    // not-a-knot interpolation == make_interp_bspline (knots and coefficients)
    let x = Array1::from_vec(vec![0.0, 0.3, 0.45, 1.0, 1.7, 2.1, 3.2, 3.6, 5.0]);
    let y = x.mapv(|v: f64| (1.0 + v).ln() + 0.03 * (3.7 * v).sin());
    for k in [1usize, 2, 3, 4, 5] {
        let plain = make_interp_bspline(&x.view(), &y.view(), k, ext).expect("plain interp");
        let built = ConstrainedSplineBuilder::new(&x.view(), &y.view())
            .degree(k)
            .knots(KnotPlacement::NotAKnot)
            .build()
            .expect("builder not-a-knot");
        let tp = plain.knot_vector();
        let tb = built.bspline().knot_vector();
        assert_eq!(tp.len(), tb.len(), "k={k}");
        for i in 0..tp.len() {
            assert!((tp[i] - tb[i]).abs() < 1e-13, "k={k} knot {i}");
        }
        let cp = plain.coefficients();
        let cb = built.bspline().coefficients();
        for i in 0..cp.len() {
            assert!(
                (cp[i] - cb[i]).abs() < 1e-10,
                "k={k} coefficient {i}: {} vs {}",
                cp[i],
                cb[i]
            );
        }
        // a constraint that the plain interpolant satisfies changes nothing
        let mono = ConstrainedSplineBuilder::new(&x.view(), &y.view())
            .degree(k)
            .knots(KnotPlacement::NotAKnot)
            .constraint(Constraint::positive(None, None))
            .build()
            .expect("positive data keep the interpolant");
        for i in 0..cp.len() {
            assert!((mono.bspline().coefficients()[i] - cp[i]).abs() < 1e-10);
        }
    }

    // unconstrained least squares == make_lsq_bspline on the same knots
    let (xn, yn) = noisy_increasing(16);
    for k in [1usize, 2, 3, 5] {
        let nk = 4usize;
        let interior: Vec<f64> = (1..=nk)
            .map(|i| 5.0 * i as f64 / (nk as f64 + 1.0))
            .collect();
        let mut t = vec![0.0; k + 1];
        t.extend(&interior);
        t.extend(std::iter::repeat_n(5.0, k + 1));
        let ta = Array1::from_vec(t);
        let plain =
            make_lsq_bspline(&xn.view(), &yn.view(), &ta.view(), k, None, ext).expect("lsq");
        let built = ConstrainedSpline::least_squares(&xn.view(), &yn.view(), vec![], nk, k, ext)
            .expect("constrained ls without constraints");
        let cp = plain.coefficients();
        let cb = built.bspline().coefficients();
        assert_eq!(cp.len(), cb.len());
        for i in 0..cp.len() {
            assert!(
                (cp[i] - cb[i]).abs() < 1e-9,
                "lsq k={k} c[{i}]: {} vs {}",
                cp[i],
                cb[i]
            );
        }
    }

    // penalized with lambda = 0 is least squares
    let a =
        ConstrainedSpline::least_squares(&xn.view(), &yn.view(), vec![], 4, 3, ext).expect("ls");
    let b =
        ConstrainedSpline::penalized(&xn.view(), &yn.view(), vec![], 4, 3, 0.0, ext).expect("pen0");
    for i in 0..a.bspline().coefficients().len() {
        assert!((a.bspline().coefficients()[i] - b.bspline().coefficients()[i]).abs() < 1e-11);
    }
}

#[test]
fn large_lambda_approaches_the_least_squares_line_and_small_lambda_the_ls_fit() {
    let ext = ExtrapolateMode::Extrapolate;
    let (x, y) = noisy_increasing(16);
    // lambda -> infinity: the second-derivative penalty forces a straight line, the
    // ordinary least-squares line
    let big =
        ConstrainedSpline::penalized(&x.view(), &y.view(), vec![], 6, 3, 1e6, ext).expect("big");
    let n = x.len() as f64;
    let sx: f64 = x.sum();
    let sy: f64 = y.sum();
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxy: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let icpt = (sy - slope * sx) / n;
    for xv in [0.0, 1.3, 2.5, 4.9] {
        let v = big.evaluate(xv).expect("eval");
        assert!(
            (v - (icpt + slope * xv)).abs() < 1e-4,
            "x={xv}: {v} vs {}",
            icpt + slope * xv
        );
    }
}

#[test]
fn infeasible_and_invalid_problems_are_errors() {
    let ext = ExtrapolateMode::Extrapolate;
    let x = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let bad = Array1::from_vec(vec![0.0, 1.0, 0.5, 2.0, 3.0, 4.0]);
    let r = monotone_increasing_spline(&x.view(), &bad.view(), 3, ext);
    let msg = r.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(
        msg.contains("infeasible") && msg.contains("the data decrease"),
        "{msg}"
    );
    // contradictory bounds
    let y = Array1::from_vec(vec![0.0, 0.8, 1.5, 1.9, 2.3, 2.5]);
    let r = ConstrainedSpline::interpolate(
        &x.view(),
        &y.view(),
        vec![Constraint::upper_bound(None, None, 1.0)],
        3,
        ext,
    );
    assert!(r.is_err());
    // not strictly increasing x
    let xb = Array1::from_vec(vec![0.0, 1.0, 1.0, 3.0, 4.0, 5.0]);
    assert!(ConstrainedSpline::interpolate(&xb.view(), &y.view(), vec![], 3, ext).is_err());
    // degree 0, too few points
    assert!(ConstrainedSpline::interpolate(&x.view(), &y.view(), vec![], 0, ext).is_err());
    assert!(ConstrainedSpline::interpolate(&x.view(), &y.view(), vec![], 6, ext).is_err());
    // non-unique least squares: more coefficients than data
    let r = ConstrainedSpline::least_squares(&x.view(), &y.view(), vec![], 8, 3, ext);
    let msg = r.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(msg.contains("no unique solution"), "{msg}");
    // penalized without lambda, negative lambda, bad weights
    let b = ConstrainedSplineBuilder::new(&x.view(), &y.view()).method(FittingMethod::Penalized);
    assert!(b.clone().build().is_err());
    assert!(b.clone().lambda(-1.0).build().is_err());
    let w = Array1::from_vec(vec![1.0, 1.0, -1.0, 1.0, 1.0, 1.0]);
    assert!(ConstrainedSplineBuilder::new(&x.view(), &y.view())
        .method(FittingMethod::LeastSquares)
        .num_knots(1)
        .weights(&w.view())
        .build()
        .is_err());
    // periodic needs both ends; periodic interpolation of non-periodic data is infeasible
    assert!(ConstrainedSplineBuilder::new(&x.view(), &y.view())
        .left_boundary(BoundaryCondition::Periodic)
        .build()
        .is_err());
    let r = ConstrainedSplineBuilder::new(&x.view(), &y.view())
        .boundary_conditions(BoundaryCondition::Periodic)
        .build();
    assert!(r
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default()
        .contains("infeasible"));
    // a region that does not overlap the data
    let r = ConstrainedSpline::interpolate(
        &x.view(),
        &y.view(),
        vec![Constraint::monotone_increasing(Some(10.0), Some(12.0))],
        3,
        ext,
    );
    assert!(r.is_err());
    // NotAKnot only for interpolation
    let r = ConstrainedSplineBuilder::new(&x.view(), &y.view())
        .method(FittingMethod::LeastSquares)
        .num_knots(1)
        .knots(KnotPlacement::NotAKnot)
        .build();
    assert!(r.is_err());
}

#[test]
fn builder_options_have_their_documented_effect() {
    let ext = ExtrapolateMode::Extrapolate;
    let (x, y) = noisy_increasing(16);
    let xv: ArrayView1<f64> = x.view();
    // fixed value and fixed derivative
    let s = ConstrainedSplineBuilder::new(&xv, &y.view())
        .method(FittingMethod::LeastSquares)
        .num_knots(4)
        .fix_value(2.0, 0.7)
        .fix_derivative(2.0, 1, 0.2)
        .fix_derivative(2.0, 2, -0.1)
        .extrapolate(ext)
        .build()
        .expect("fixed");
    assert!((s.evaluate(2.0).expect("v") - 0.7).abs() < 1e-10);
    assert!((s.derivative(2.0, 1).expect("d1") - 0.2).abs() < 1e-9);
    assert!((s.derivative(2.0, 2).expect("d2") + 0.1).abs() < 1e-8);
    // boundary conditions
    let s = ConstrainedSplineBuilder::new(&xv, &y.view())
        .method(FittingMethod::Penalized)
        .lambda(1e-3)
        .num_knots(5)
        .left_boundary(BoundaryCondition::FirstDerivative(0.4))
        .right_boundary(BoundaryCondition::Natural)
        .build()
        .expect("bc");
    assert!((s.derivative(0.0, 1).expect("d1") - 0.4).abs() < 1e-9);
    assert!(s.derivative(5.0, 2).expect("d2").abs() < 1e-8);
    // weights: a huge weight on one point makes the fit pass through it
    let mut w = Array1::from_elem(x.len(), 1.0);
    w[7] = 1e8;
    let s = ConstrainedSplineBuilder::new(&xv, &y.view())
        .method(FittingMethod::LeastSquares)
        .num_knots(4)
        .weights(&w.view())
        .build()
        .expect("weights");
    assert!((s.evaluate(x[7]).expect("v") - y[7]).abs() < 1e-5);
    // the smoothing parameter: the roughness decreases with lambda
    let rough = |lam: f64| {
        let s = ConstrainedSpline::penalized(&xv, &y.view(), vec![], 6, 3, lam, ext).expect("pen");
        let g = fine_grid(0.0, 5.0);
        g.iter()
            .map(|&v| s.derivative(v, 2).expect("d2").powi(2))
            .sum::<f64>()
    };
    assert!(rough(1e-4) > rough(1e-2) && rough(1e-2) > rough(1.0));
    // the number of interior knots
    let a = ConstrainedSpline::least_squares(&xv, &y.view(), vec![], 2, 3, ext).expect("2 knots");
    let b = ConstrainedSpline::least_squares(&xv, &y.view(), vec![], 5, 3, ext).expect("5 knots");
    assert_eq!(a.bspline().coefficients().len(), 6);
    assert_eq!(b.bspline().coefficients().len(), 9);
    // diagnostics expose the active conditions of a binding constraint
    let m = ConstrainedSpline::least_squares(
        &xv,
        &y.view(),
        vec![Constraint::monotone_decreasing(None, None)],
        3,
        3,
        ext,
    )
    .expect("decreasing fit of increasing data");
    assert!(!m.diagnostics().active.is_empty());
    assert!(m.diagnostics().active.iter().all(|a| a.multiplier >= 0.0));
    let summary = m.constraint_satisfaction_summary(100).expect("summary");
    assert!(summary.all_satisfied());
}
