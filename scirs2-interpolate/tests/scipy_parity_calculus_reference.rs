//! Reference test of `spline_calculus` against SciPy 1.17.0 (`scipy.interpolate.PPoly`,
//! `scipy.interpolate.CubicSpline`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_scipy_parity.py`.
//!
//! * `spline_derivative`, `spline_antiderivative`, `spline_integral`, `spline_roots` and
//!   `spline_solve` of a `CubicSpline` against `CubicSpline.derivative(nu)`,
//!   `.antiderivative()`, `.integrate(a, b)` and `.solve(y, extrapolate=False)` for natural,
//!   not-a-knot, clamped, second-derivative and periodic boundary conditions.
//! * `PiecewisePolynomial` (ascending local coefficients, one row per piece) built from the
//!   coefficients of a SciPy `PPoly` of degree 0..5: `evaluate`, `derivative_n`, `integrate`,
//!   `antiderivative`, `find_roots` (SciPy `solve(0, discontinuity=False, extrapolate=False)`)
//!   and `find_extrema` (the roots of `derivative(1)` and the sign of the second derivative).
//!   `PiecewisePolynomial` evaluates inside its breakpoint range only (an error outside, where
//!   SciPy extrapolates).
//! * the knot spans of 1e-150 .. 1e150 are in `scipy_parity_extreme_reference.rs` (same table).
//!
//! Tolerances (stated, not fitted): values `1e-12 * scale_i`, derivatives and integrals
//! `1e-10 * scale_i` (`scale_i` = sum of the absolute terms for the PPoly cases, `max(max|y|,
//! |reference|)` for the splines), roots `1e-9 * (x[n] - x[0])`.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
use scirs2_interpolate::spline_calculus::{
    spline_antiderivative, spline_derivative, spline_integral, spline_roots, spline_solve,
    PiecewisePolynomial,
};
use scirs2_interpolate::traits::SplineInterpolator;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scipy_parity_calculus_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const TOL_ROOT: f64 = 1e-9;

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

fn bc_of(name: &str) -> SplineBoundaryCondition<f64> {
    match name {
        "natural" => SplineBoundaryCondition::Natural,
        "not-a-knot" => SplineBoundaryCondition::NotAKnot,
        "clamped" => SplineBoundaryCondition::Clamped(0.7, -1.3),
        "clamped-zero" => SplineBoundaryCondition::Clamped(0.0, 0.0),
        "second-derivative" => SplineBoundaryCondition::SecondDerivative(2.5, -0.8),
        "periodic" => SplineBoundaryCondition::Periodic,
        other => panic!("unknown boundary condition {other}"),
    }
}

fn build(
    x: &[f64],
    y: &[f64],
    bc: SplineBoundaryCondition<f64>,
) -> Result<CubicSpline<f64>, String> {
    CubicSpline::with_boundary_condition(
        &Array1::from_vec(x.to_vec()).view(),
        &Array1::from_vec(y.to_vec()).view(),
        bc,
    )
    .map_err(|e| e.to_string())
}

fn roots_match(got: &[f64], want: &[f64], tol: f64) -> bool {
    let want: Vec<f64> = want.iter().copied().filter(|v| !v.is_nan()).collect();
    got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= tol)
}

#[test]
fn cubic_spline_calculus_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data["calculus"], "cubic", 10) {
        let name = text(case, "name").to_string();
        let x = floats(case, "x");
        let y = floats(case, "y");
        let g = floats(case, "g");
        let scale = float(case, "scale");
        let w = x[x.len() - 1] - x[0];
        let spline = match build(&x, &y, bc_of(text(case, "bc"))) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: CubicSpline construction failed: {e}"));
                continue;
            }
        };

        for d in section(case, "derivative", 5) {
            let nu = d["nu"].as_u64().unwrap_or(0) as usize;
            let want = floats(d, "value");
            let scale_nu = max_abs(&want).max(scale);
            let rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
            let pp = match spline_derivative(&spline, nu) {
                Ok(p) => p,
                Err(e) => {
                    rep.fail(format!("{name}: spline_derivative({nu}): {e}"));
                    continue;
                }
            };
            let base = match spline_derivative(&spline, 0) {
                Ok(p) => p,
                Err(e) => {
                    rep.fail(format!("{name}: spline_derivative(0): {e}"));
                    continue;
                }
            };
            for (i, &xi) in g.iter().enumerate() {
                let tol = rel * scale_nu.max(want[i].abs());
                let loc = format!("{name} nu={nu} x={xi:e}");
                match pp.evaluate(xi) {
                    Ok(v) => rep.check(
                        "spline_derivative(nu).evaluate",
                        "value",
                        v,
                        want[i],
                        tol,
                        loc.clone(),
                    ),
                    Err(e) => rep.fail(format!("{loc}: evaluate: {e}")),
                }
                match base.derivative_n(xi, nu) {
                    Ok(v) => rep.check(
                        "PiecewisePolynomial::derivative_n",
                        "value",
                        v,
                        want[i],
                        tol,
                        loc.clone(),
                    ),
                    Err(e) => rep.fail(format!("{loc}: derivative_n: {e}")),
                }
            }
        }

        let want_anti = floats(case, "antiderivative");
        match spline_antiderivative(&spline) {
            Ok(p) => {
                let tol = TOL_INTEGRAL * scale * w.max(1.0);
                let pa = p.antiderivative().ok();
                for (i, &xi) in g.iter().enumerate() {
                    match p.evaluate(xi) {
                        Ok(v) => rep.check(
                            "spline_antiderivative.evaluate",
                            "value",
                            v,
                            want_anti[i],
                            tol,
                            format!("{name} x={xi:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name}: antiderivative evaluate: {e}")),
                    }
                    let _ = &pa;
                }
            }
            Err(e) => rep.fail(format!("{name}: spline_antiderivative: {e}")),
        }

        for row in section(case, "integrals", 1) {
            let (a, b) = (num(&row[0]), num(&row[1]));
            let want = num(&row[2]);
            let tol = TOL_INTEGRAL * (scale * w).max(want.abs());
            let loc = format!("{name} [{a:e}, {b:e}]");
            match spline_integral(&spline, a, b) {
                Ok(v) => rep.check("spline_integral", "integral", v, want, tol, loc.clone()),
                Err(e) => rep.fail(format!("{loc}: spline_integral: {e}")),
            }
            match spline_derivative(&spline, 0).and_then(|p| p.integrate(a, b)) {
                Ok(v) => rep.check(
                    "PiecewisePolynomial::integrate",
                    "integral",
                    v,
                    want,
                    tol,
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{loc}: integrate: {e}")),
            }
        }

        for (i, s) in section(case, "solve", 1).iter().enumerate() {
            let yv = float(s, "y");
            let want = floats(s, "roots");
            let got = if i == 0 {
                spline_roots(&spline)
            } else {
                spline_solve(&spline, yv)
            };
            match got {
                Ok(r) => rep.expect(
                    if i == 0 {
                        "spline_roots"
                    } else {
                        "spline_solve"
                    },
                    "roots",
                    roots_match(&r, &want, TOL_ROOT * w),
                    format!("{name} y={yv:e}: got {r:?} want {want:?}"),
                ),
                Err(e) => rep.fail(format!("{name}: roots for y={yv:e}: {e}")),
            }
        }
    }
    rep.print_and_assert("spline_calculus (CubicSpline)");
}

fn piecewise(case: &Value) -> (PiecewisePolynomial<f64>, Vec<f64>, usize) {
    let rows: Vec<Vec<f64>> = case["c"]
        .as_array()
        .unwrap_or_else(|| panic!("missing c"))
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap_or_else(|| panic!("bad row"))
                .iter()
                .map(num)
                .collect()
        })
        .collect();
    let k = rows.len();
    let m = rows[0].len();
    let mut coeffs = Array2::<f64>::zeros((m, k));
    for (j, row) in rows.iter().enumerate() {
        for (i, &v) in row.iter().enumerate() {
            coeffs[[i, k - 1 - j]] = v;
        }
    }
    let x = floats(case, "x");
    let pp = PiecewisePolynomial::new(Array1::from_vec(x.clone()), coeffs)
        .unwrap_or_else(|e| panic!("PiecewisePolynomial::new: {e}"));
    (pp, x, k)
}

#[test]
fn piecewise_polynomial_matches_scipy_ppoly() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data["calculus"], "ppoly", 6) {
        let name = text(case, "name").to_string();
        let (pp, x, _k) = piecewise(case);
        let g = floats(case, "g");
        let w = x[x.len() - 1] - x[0];

        for set in section(case, "eval", 1) {
            let nu = set["nu"].as_u64().unwrap_or(0) as usize;
            let want = floats(set, "value");
            let scale = floats(set, "scale");
            let rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
            for (i, &xi) in g.iter().enumerate() {
                let loc = format!("{name} nu={nu} x={xi:e}");
                match pp.derivative_n(xi, nu) {
                    Ok(v) => rep.check(
                        "PiecewisePolynomial::derivative_n",
                        "value",
                        v,
                        want[i],
                        rel * scale[i],
                        loc,
                    ),
                    Err(e) => rep.fail(format!("{loc}: {e}")),
                }
            }
            if nu == 0 {
                for (i, &xi) in g.iter().enumerate() {
                    match pp.evaluate(xi) {
                        Ok(v) => rep.check(
                            "PiecewisePolynomial::evaluate",
                            "value",
                            v,
                            want[i],
                            TOL_VALUE * scale[i],
                            format!("{name} x={xi:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name}: evaluate: {e}")),
                    }
                }
            }
        }
        match pp.antiderivative() {
            Ok(a) => {
                let want = floats(case, "antiderivative");
                let scale = floats(case, "antiderivative_scale");
                for (i, &xi) in g.iter().enumerate() {
                    match a.evaluate(xi) {
                        Ok(v) => rep.check(
                            "PiecewisePolynomial::antiderivative",
                            "value",
                            v,
                            want[i],
                            TOL_INTEGRAL * scale[i],
                            format!("{name} x={xi:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name}: antiderivative evaluate: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: antiderivative: {e}")),
        }
        for row in section(case, "integrals", 1) {
            let (a, b) = (float(row, "a"), float(row, "b"));
            let want = float(row, "value");
            let scale = float(row, "scale");
            match pp.integrate(a, b) {
                Ok(v) => rep.check(
                    "PiecewisePolynomial::integrate",
                    "integral",
                    v,
                    want,
                    TOL_INTEGRAL * scale,
                    format!("{name} [{a:e}, {b:e}]"),
                ),
                Err(e) => rep.fail(format!("{name}: integrate({a:e}, {b:e}): {e}")),
            }
        }
        let want_roots = floats(case, "roots");
        match SplineInterpolator::find_roots(&pp, &[(x[0], x[x.len() - 1])], 1e-12) {
            Ok(r) => rep.expect(
                "PiecewisePolynomial::find_roots",
                "roots",
                roots_match(&r, &want_roots, TOL_ROOT * w),
                format!("{name}: got {r:?} want {want_roots:?}"),
            ),
            Err(e) => rep.fail(format!("{name}: find_roots: {e}")),
        }
        let extrema = case["extrema"].as_array().cloned().unwrap_or_default();
        match SplineInterpolator::find_extrema(&pp, &[(x[0], x[x.len() - 1])], 1e-12) {
            Ok(r) => {
                let ok = r.len() == extrema.len()
                    && r.iter().zip(&extrema).all(|(g, e)| {
                        let d2 = float(e, "d2");
                        (g.0 - float(e, "x")).abs() <= TOL_ROOT * w
                            && (g.1 - float(e, "value")).abs()
                                <= TOL_VALUE * 1e3 * float(e, "value").abs().max(1.0)
                            && (d2.abs() < 1e-9
                                || (d2 > 0.0)
                                    == matches!(
                                        g.2,
                                        scirs2_interpolate::traits::ExtremaType::Minimum
                                    ))
                    });
                rep.expect(
                    "PiecewisePolynomial::find_extrema",
                    "extrema",
                    ok,
                    format!("{name}: got {r:?} want {extrema:?}"),
                );
            }
            Err(e) => rep.fail(format!("{name}: find_extrema: {e}")),
        }
    }
    rep.print_and_assert("spline_calculus (PiecewisePolynomial)");
}

// ---------------------------------------------------------------------------
// helpers shared (by copy) with the other `*_reference.rs` files of this crate
// ---------------------------------------------------------------------------

/// The array stored under `key`, which must exist and hold at least `min_rows` rows.
/// A missing or truncated section must fail the test, never silently skip checks.
fn section<'a>(data: &'a Value, key: &str, min_rows: usize) -> &'a Vec<Value> {
    let rows = data
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("reference data lacks the section \"{key}\""));
    assert!(
        rows.len() >= min_rows,
        "reference section \"{key}\" has {} rows, expected at least {min_rows}",
        rows.len()
    );
    rows
}

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("number is not a string: {v}"))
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

fn float(v: &Value, key: &str) -> f64 {
    num(v.get(key).unwrap_or_else(|| panic!("missing number {key}")))
}

fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing string {key}"))
}

fn max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Worst error of one (route, quantity) bucket.
#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_ratio: f64,
    worst_abs: f64,
    worst_where: String,
}

impl Worst {
    /// Record one comparison; `tol` is an absolute tolerance.  A NaN reference must be
    /// matched by NaN, an infinite one by the same infinity.  Returns true on failure.
    fn record(&mut self, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) -> bool {
        self.checked += 1;
        let (abs, bad) = if want.is_nan() {
            (
                if got.is_nan() { 0.0 } else { f64::INFINITY },
                !got.is_nan(),
            )
        } else if want.is_infinite() {
            let same = got == want;
            (if same { 0.0 } else { f64::INFINITY }, !same)
        } else {
            let abs = if got.is_finite() {
                (got - want).abs()
            } else {
                f64::INFINITY
            };
            (abs, abs.is_nan() || abs > tol)
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else if abs == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if bad {
            self.failed += 1;
        }
        if ratio > self.worst_ratio || self.worst_where.is_empty() {
            self.worst_ratio = ratio;
            self.worst_abs = abs;
            self.worst_where = format!("{} got={got:e} want={want:e}", loc());
        }
        bad
    }
}

#[derive(Default)]
struct Report {
    buckets: BTreeMap<String, Worst>,
    failures: Vec<String>,
}

impl Report {
    /// Compare `got` with `want`; on failure remember a line.  `route` and
    /// `quantity` identify the bucket, `loc` the query.
    fn check(&mut self, route: &str, quantity: &str, got: f64, want: f64, tol: f64, loc: String) {
        let key = format!("{route} | {quantity}");
        let bucket = self.buckets.entry(key).or_default();
        if bucket.record(got, want, tol, || loc.clone()) {
            self.failures.push(format!(
                "{route} {quantity} {loc}: got={got:e} want={want:e} err={:.3e} tol={tol:.3e}",
                (got - want).abs()
            ));
        }
    }

    /// A check that holds or not (counts as one comparison in `route | quantity`).
    fn expect(&mut self, route: &str, quantity: &str, ok: bool, loc: String) {
        let got = if ok { 0.0 } else { 1.0 };
        self.check(route, quantity, got, 0.0, 0.0, loc);
    }

    fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<62} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<62} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let total: usize = self.buckets.values().map(|w| w.failed).sum();
        let checked: usize = self.buckets.values().map(|w| w.checked).sum();
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {checked} comparisons, {total} mismatching, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the SciPy reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
