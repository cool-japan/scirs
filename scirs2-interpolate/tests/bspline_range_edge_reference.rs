//! B-splines at the edges of the double range: construction, evaluation, derivatives and
//! definite integrals with knot gaps and data scaled by powers of two across the whole range
//! (subnormal knot gaps, |y| up to 1e308).
//!
//! Review findings pinned here (final verification pass, 2026-12-08):
//! * `BSpline::integrate(a, a)` returned `Overflow` where the answer is 0, and every definite
//!   integral failed when the antiderivative over the whole base interval overflowed;
//! * `make_interp_bspline` (and the other constructors that solve a banded system) returned
//!   `NumericalInstability` ("banded system is singular: zero pivot") for subnormal knot
//!   gaps and for |y| ~ 3e307.
//!
//! Reference: `scripts/reference_values/gen_interpolate_bspline_range_edge.py` (exact values
//! from mpmath at 200 digits, rounded once; "overflow" where the exact value does not round
//! to a finite double).  Outcome classes:
//! * representable -> `Ok(v)` with `|v - exact| <= tol`;
//! * out of range -> `Err(InterpolateError::Overflow)`;
//! * never `Ok` with a non-finite number; never another error.
//!
//! Tolerances (stated, not fitted): values `1e-12 * max|c|`, derivatives of order nu
//! `1e-10 * max|d_nu|` (`c`, `d_nu` the exact coefficients of the spline and of its nu-th
//! derivative; inside the base interval the value is a convex combination of them, and the
//! interpolation problems here are well conditioned), definite integrals `1e-12 * S` with `S`
//! the sum of `|c_m| (t_{m+k+1} - t_m) / (k + 1)` over the coefficients that enter the local
//! antiderivative sums at both end points (times `(1 + d / h)^(k + 1)` for an end point at
//! distance `d` outside the base interval).  Every bound gets an absolute floor of
//! `16 * 2^-1074`: below `2^-1022` each operation carries an absolute rounding error of up to
//! `2^-1075`, so a result in the subnormal range is accurate to a few units of `2^-1074`;
//! for derivatives that floor is amplified by `(2 k / h)^nu` (see `subnormal_floor`).
//!
//! Scaling: where the generator flags a problem as "normal" (every input, every exact
//! coefficient and every exact result zero or normal with a margin of 2^8), the result of
//! the problem scaled by `(2^a, 2^b)` must equal the result of the unscaled problem times
//! `2^(b - nu a)` bit for bit.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::bspline::{
    make_interp_bspline, make_lsq_bspline, BSpline, ExtrapolateMode,
};
use scirs2_interpolate::InterpolateError;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/bspline_range_edge_reference.json");
const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-12;
/// `16 * 2^-1074`, the absolute floor of every bound (see the module documentation)
const FLOOR: f64 = 16.0 * f64::from_bits(1);

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|_| panic!("bad number {v}"))
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(num)
        .collect()
}

/// `None` for "overflow"
fn expected(v: &Value) -> Option<f64> {
    match v.as_str() {
        Some("overflow") => None,
        _ => Some(num(v)),
    }
}

/// `2^e` as a double for `e` in -1074 ..= 1023
fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// `v * 2^e`, exact whenever the result is a normal double (done in steps of at most 2^600)
fn ldexp(mut v: f64, mut e: i32) -> f64 {
    while e > 600 {
        v *= pow2(600);
        e -= 600;
    }
    while e < -600 {
        v *= pow2(-600);
        e += 600;
    }
    v * pow2(e)
}

/// Absolute error of the nu-th derivative caused by coefficients in the subnormal range:
/// each such coefficient carries an absolute rounding error of up to `2^-1075`, and the nu-th
/// derivative amplifies it by at most `(2 k / h)^nu` (`h` half the smallest data gap, a lower
/// bound of the knot gaps of the not-a-knot vector).  Computed through log2 so that it
/// saturates at `f64::MAX` instead of overflowing.
fn subnormal_floor(x: &[f64], k: usize, nu: usize) -> f64 {
    let h = x
        .windows(2)
        .map(|w| (w[1] - w[0]) * 0.5)
        .fold(f64::INFINITY, f64::min);
    let log2 = FLOOR.log2() + nu as f64 * ((2 * k) as f64).log2() - nu as f64 * h.log2();
    log2.exp2().min(f64::MAX)
}

/// `2^log2` for a stored "log2" string ("-inf" -> 0)
fn from_log2(v: &Value) -> f64 {
    match v.as_str() {
        Some("-inf") => 0.0,
        Some(s) => {
            let l: f64 = s.parse().unwrap_or_else(|_| panic!("bad log2 {s}"));
            l.exp2()
        }
        None => panic!("not a string: {v}"),
    }
}

#[derive(Default)]
struct Report {
    checks: usize,
    failures: Vec<String>,
    worst: BTreeMap<String, f64>,
    classes: BTreeMap<String, usize>,
}

impl Report {
    fn class(&mut self, name: &str) {
        *self.classes.entry(name.to_string()).or_insert(0) += 1;
    }

    /// outcome check: `want = None` means the exact value overflows
    fn check(
        &mut self,
        bucket: &str,
        got: Result<f64, InterpolateError>,
        want: Option<f64>,
        tol: f64,
        borderline: bool,
        loc: String,
    ) -> Option<f64> {
        self.checks += 1;
        match (got, want) {
            (Err(InterpolateError::Overflow { .. }), None) => {
                self.class(&format!("{bucket}: overflow -> Overflow"));
                None
            }
            (Err(InterpolateError::Overflow { .. }), Some(_)) if borderline => {
                self.class(&format!("{bucket}: borderline -> Overflow"));
                None
            }
            (Err(e), None) => {
                self.failures.push(format!(
                    "{loc}: expected InterpolateError::Overflow, got another error: {e}"
                ));
                None
            }
            (Err(e), Some(w)) => {
                self.failures
                    .push(format!("{loc}: expected {w:e}, got error: {e}"));
                None
            }
            (Ok(g), _) if !g.is_finite() => {
                self.failures
                    .push(format!("{loc}: non-finite {g} returned with Ok"));
                None
            }
            (Ok(g), None) => {
                if borderline {
                    self.class(&format!("{bucket}: borderline -> value"));
                } else {
                    self.failures
                        .push(format!("{loc}: the exact value overflows, got Ok({g:e})"));
                }
                Some(g)
            }
            (Ok(g), Some(w)) => {
                self.class(&format!("{bucket}: representable -> value"));
                let tol = tol + FLOOR;
                let err = (g - w).abs();
                let e = self.worst.entry(bucket.to_string()).or_insert(0.0);
                *e = e.max(err / tol);
                if err.is_nan() || err > tol {
                    self.failures.push(format!(
                        "{loc}: got {g:e}, want {w:e}, error {err:e} > tol {tol:e}"
                    ));
                }
                Some(g)
            }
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

fn data() -> Value {
    serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"))
}

fn array(v: &Value, key: &str) -> Vec<Value> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("missing array {key}"))
        .clone()
}

/// the base problem `name` scaled by `(2^a, 2^b)`: (x, y, queries)
fn scaled_problem(d: &Value, name: &str, a: i32, b: i32) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let base = &d["bases"][name];
    let x = nums(&base["x"]).iter().map(|&v| ldexp(v, a)).collect();
    let y = nums(&base["y"]).iter().map(|&v| ldexp(v, b)).collect();
    let q = nums(&base["q"]).iter().map(|&v| ldexp(v, a)).collect();
    (x, y, q)
}

fn int(v: &Value, key: &str) -> i64 {
    v[key]
        .as_i64()
        .unwrap_or_else(|| panic!("missing integer {key}"))
}

/// SciPy's not-a-knot knot vector (the documented formula of `make_interp_bspline`)
fn not_a_knot(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    if k == 1 {
        let mut t = vec![x[0]];
        t.extend_from_slice(x);
        t.push(x[n - 1]);
        return t;
    }
    let mut t = vec![x[0]; k + 1];
    let (cand, skip): (Vec<f64>, usize) = if k % 2 == 1 {
        (x.to_vec(), k.div_ceil(2))
    } else {
        ((0..n - 1).map(|i| (x[i] + x[i + 1]) * 0.5).collect(), k / 2)
    };
    t.extend_from_slice(&cand[skip..cand.len() - skip]);
    t.extend(std::iter::repeat_n(x[n - 1], k + 1));
    t
}

/// value, first derivative and derivative of order min(k, 2) at one query (`None`: no value)
type QueryResults = [Option<f64>; 3];
/// (base, k, a, b, results per query) of a problem scaled by (2^a, 2^b)
type ScaledRun = (String, usize, i32, i32, Vec<QueryResults>);

#[test]
fn interpolation_values_and_derivatives_across_the_range() {
    let d = data();
    let cases = array(&d, "interp");
    assert!(cases.len() >= 200, "reference table too small");
    let mut rep = Report::default();
    // unscaled results per (base, k): value / d1 / d2 per query
    let mut unscaled: BTreeMap<(String, usize), Vec<QueryResults>> = BTreeMap::new();
    let mut scaled_runs: Vec<ScaledRun> = Vec::new();
    for case in &cases {
        let base = case["base"].as_str().unwrap_or("?").to_string();
        let (a, b) = (int(case, "a") as i32, int(case, "b") as i32);
        let k = int(case, "k") as usize;
        let nu_hi = int(case, "nu_hi") as usize;
        let border = case["borderline"].as_bool().unwrap_or(false);
        let (x, y, q) = scaled_problem(&d, &base, a, b);
        let loc = format!("{base} k={k} x*2^{a} y*2^{b}");
        let xv = Array1::from_vec(x.clone());
        let yv = Array1::from_vec(y.clone());
        let built = make_interp_bspline(&xv.view(), &yv.view(), k, ExtrapolateMode::Extrapolate);
        let ctor_overflow = case["ctor"].as_str() == Some("overflow");
        rep.checks += 1;
        let spline = match (built, ctor_overflow) {
            (Ok(s), false) => {
                rep.class("constructor: representable -> spline");
                s
            }
            (Err(InterpolateError::Overflow { .. }), true) => {
                rep.class("constructor: overflow -> Overflow");
                continue;
            }
            (Ok(_), true) if border => continue,
            (Err(InterpolateError::Overflow { .. }), false) if border => continue,
            (Ok(_), true) => {
                rep.failures.push(format!(
                    "{loc}: a coefficient overflows, but the constructor returned Ok"
                ));
                continue;
            }
            (Err(e), _) => {
                rep.failures.push(format!(
                    "{loc}: constructor: {e} (expected {})",
                    if ctor_overflow {
                        "Overflow"
                    } else {
                        "a spline"
                    }
                ));
                continue;
            }
        };
        // least squares with the same knots and as many data as coefficients interpolates too
        let t = Array1::from_vec(not_a_knot(&x, k));
        let lsq = make_lsq_bspline(
            &xv.view(),
            &yv.view(),
            &t.view(),
            k,
            None,
            ExtrapolateMode::Extrapolate,
        );
        let c_scale = from_log2(&case["c_log2"]);
        let d_scale = [
            c_scale,
            from_log2(&case["d1_log2"]),
            from_log2(&case["d2_log2"]),
        ];
        let wants = [array(case, "value"), array(case, "d1"), array(case, "d2")];
        let mut results = Vec::with_capacity(q.len());
        for (i, &qi) in q.iter().enumerate() {
            let mut row = [None, None, None];
            for (slot, nu) in [(0usize, 0usize), (1, 1), (2, nu_hi)] {
                let want = expected(&wants[slot][i]);
                let tol = if nu == 0 {
                    TOL_VALUE * d_scale[0]
                } else {
                    TOL_DERIV * d_scale[nu] + subnormal_floor(&x, k, nu)
                };
                let got = if nu == 0 {
                    spline.evaluate(qi)
                } else {
                    spline.derivative(qi, nu)
                };
                let bucket = match nu {
                    0 => "value".to_string(),
                    _ => format!("derivative {nu}"),
                };
                row[slot] = rep.check(
                    &bucket,
                    got,
                    want,
                    tol,
                    border,
                    format!("{loc} q={qi:e} nu={nu}"),
                );
            }
            if let Ok(s) = &lsq {
                rep.check(
                    "lsq value",
                    s.evaluate(qi),
                    expected(&wants[0][i]),
                    TOL_VALUE * d_scale[0],
                    border,
                    format!("{loc} make_lsq_bspline q={qi:e}"),
                );
            }
            results.push(row);
        }
        if let Err(e) = &lsq {
            rep.failures.push(format!(
                "{loc}: make_lsq_bspline with the not-a-knot knots: {e}"
            ));
        }
        if a == 0 && b == 0 {
            unscaled.insert((base.clone(), k), results);
        } else if case["normal"].as_bool().unwrap_or(false) {
            scaled_runs.push((base, k, a, b, results));
        }
    }
    // bit-exact scaling in the normal regime
    for (base, k, a, b, results) in scaled_runs {
        let reference = unscaled
            .get(&(base.clone(), k))
            .unwrap_or_else(|| panic!("no unscaled run for {base} k={k}"));
        let nu_hi = k.min(2) as i32;
        for (i, row) in results.iter().enumerate() {
            for (slot, nu) in [(0usize, 0i32), (1, 1), (2, nu_hi)] {
                rep.checks += 1;
                if let (Some(g), Some(r)) = (row[slot], reference[i][slot]) {
                    let want = ldexp(r, b - nu * a);
                    if g.to_bits() == want.to_bits() {
                        rep.class("scaling: bit-exact");
                    } else {
                        rep.failures.push(format!(
                            "{base} k={k} x*2^{a} y*2^{b} query {i} nu={nu}: {g:e} is not the unscaled \
                             result times 2^{} = {want:e}",
                            b - nu * a
                        ));
                    }
                } else {
                    rep.failures.push(format!(
                        "{base} k={k} x*2^{a} y*2^{b} query {i} nu={nu}: no result to compare in the \
                         normal regime"
                    ));
                }
            }
        }
    }
    rep.print_and_assert("B-spline interpolation across the double range");
}

#[test]
fn definite_integrals_across_the_range() {
    let d = data();
    let cases = array(&d, "integral");
    assert!(cases.len() >= 30, "reference table too small");
    let mut rep = Report::default();
    for case in &cases {
        let base = case["base"].as_str().unwrap_or("?").to_string();
        let (a, b) = (int(case, "a") as i32, int(case, "b") as i32);
        let k = int(case, "k") as usize;
        let (x, y, _) = scaled_problem(&d, &base, a, b);
        let loc = format!("{base} k={k} x*2^{a} y*2^{b}");
        let xv = Array1::from_vec(x);
        let yv = Array1::from_vec(y);
        let modes = [
            ExtrapolateMode::Extrapolate,
            ExtrapolateMode::Nan,
            ExtrapolateMode::Periodic,
            ExtrapolateMode::Error,
        ];
        let mut splines: Vec<BSpline<f64>> = Vec::with_capacity(modes.len());
        for m in modes {
            match make_interp_bspline(&xv.view(), &yv.view(), k, m) {
                Ok(s) => splines.push(s),
                Err(e) => {
                    rep.checks += 1;
                    rep.failures.push(format!(
                        "{loc}: constructor {m:?}: {e} (every coefficient is representable)"
                    ));
                }
            }
        }
        if splines.len() != modes.len() {
            continue;
        }
        for row in array(case, "rows") {
            let (lo, hi) = (num(&row["a"]), num(&row["b"]));
            let want = expected(&row["want"]);
            let tol = TOL_INTEGRAL * from_log2(&row["iscale_log2"]);
            let border = row["borderline"].as_bool().unwrap_or(false);
            let inside = row["inside"].as_bool().unwrap_or(false);
            for (spline, mode) in splines.iter().zip(modes) {
                // outside the base interval only `Extrapolate` integrates the continued pieces
                if !inside && mode != ExtrapolateMode::Extrapolate {
                    continue;
                }
                rep.check(
                    "integral",
                    spline.integrate(lo, hi),
                    want,
                    tol,
                    border,
                    format!("{loc} {mode:?} integrate({lo:e}, {hi:e})"),
                );
            }
        }
    }
    rep.print_and_assert("B-spline definite integrals across the double range");
}

#[test]
fn review_reproducers_and_named_cases() {
    let d = data();
    let mut rep = Report::default();
    for case in array(&d, "named") {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(nums(&case["x"]));
        let y = Array1::from_vec(nums(&case["y"]));
        let k = int(&case, "k") as usize;
        let built = make_interp_bspline(&x.view(), &y.view(), k, ExtrapolateMode::Extrapolate);
        rep.checks += 1;
        let spline = match (built, case["ctor"].as_str()) {
            (Ok(s), Some("ok")) => {
                rep.class("constructor: representable -> spline");
                s
            }
            (Err(InterpolateError::Overflow { .. }), Some("overflow")) => {
                rep.class("constructor: overflow -> Overflow");
                continue;
            }
            (Ok(_), _) => {
                rep.failures.push(format!(
                    "{name}: a coefficient overflows, constructor returned Ok"
                ));
                continue;
            }
            (Err(e), want) => {
                rep.failures
                    .push(format!("{name}: constructor: {e} (expected {want:?})"));
                continue;
            }
        };
        let c_scale = from_log2(&case["c_log2"]);
        for row in array(&case, "values") {
            let q = num(&row[0]);
            rep.check(
                "named value",
                spline.evaluate(q),
                expected(&row[1]),
                TOL_VALUE * c_scale,
                false,
                format!("{name}: evaluate({q:e})"),
            );
        }
        for row in array(&case, "derivatives") {
            let q = num(&row[0]);
            rep.check(
                "named derivative",
                spline.derivative(q, 1),
                expected(&row[1]),
                TOL_DERIV * from_log2(&row[2]),
                false,
                format!("{name}: derivative({q:e}, 1)"),
            );
        }
        for row in array(&case, "integrals") {
            let (lo, hi) = (num(&row[0]), num(&row[1]));
            rep.check(
                "named integral",
                spline.integrate(lo, hi),
                expected(&row[2]),
                TOL_INTEGRAL * from_log2(&row[3]),
                false,
                format!("{name}: integrate({lo:e}, {hi:e})"),
            );
        }
    }
    rep.print_and_assert("B-spline review reproducers");
}

#[test]
fn degree0_integrals_are_unchanged() {
    let d = data();
    let deg0 = &d["degree0"];
    let t = Array1::from_vec(nums(&deg0["t"]));
    let c = Array1::from_vec(nums(&deg0["c"]));
    let spline = BSpline::new(&t.view(), &c.view(), 0, ExtrapolateMode::Extrapolate)
        .unwrap_or_else(|e| panic!("{e}"));
    for row in array(deg0, "rows") {
        let (a, b, want) = (num(&row[0]), num(&row[1]), num(&row[2]));
        let got = spline
            .integrate(a, b)
            .unwrap_or_else(|e| panic!("integrate({a}, {b}): {e}"));
        // the exact integral rounded once; the computation is exact up to that rounding
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "integrate({a}, {b}) = {got}, want {want}"
        );
    }
}

/// Property test (no reference table): the periodic and the smoothing-spline constructors are
/// linear in `y`, so multiplying `y` by `2^b` must multiply every coefficient by `2^b` exactly
/// (bit for bit while the coefficients are normal), and a coefficient beyond the range must be
/// `InterpolateError::Overflow`.  The periodic constructor's coefficients do not depend on a
/// scaling of `x` by a power of two (subnormal knot gaps included), the smoothing spline's do
/// not when `lam` is chosen by GCV.
#[test]
fn periodic_and_smoothing_constructors_scale_exactly() {
    use scirs2_interpolate::bspline::{make_periodic_bspline, make_smoothing_spline};
    let xb = [0.0, 2.0, 6.0, 8.0, 14.0, 16.0, 22.0];
    let yb = [3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 3.0];
    let mut checks = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let mut compare =
        |what: String, base: &Array1<f64>, got: Result<BSpline<f64>, InterpolateError>, b: i32| {
            checks += 1;
            let want: Vec<f64> = base.iter().map(|&c| ldexp(c, b)).collect();
            let overflows = want.iter().any(|v| !v.is_finite());
            match got {
                Ok(s) => {
                    if overflows {
                        failures.push(format!("{what}: a coefficient overflows, got Ok"));
                    } else if s
                        .coefficients()
                        .iter()
                        .zip(&want)
                        .any(|(g, w)| g.to_bits() != w.to_bits())
                    {
                        failures.push(format!(
                            "{what}: coefficients are not the unscaled ones times 2^{b}"
                        ));
                    }
                }
                Err(InterpolateError::Overflow { .. }) if overflows => {}
                Err(e) => failures.push(format!("{what}: {e}")),
            }
        };
    for k in 2..=5usize {
        let x = Array1::from_vec(xb.to_vec());
        let y = Array1::from_vec(yb.to_vec());
        let base = make_periodic_bspline(&x.view(), &y.view(), k, 22.0)
            .unwrap_or_else(|e| panic!("periodic k={k}: {e}"))
            .coefficients()
            .clone();
        for a in [-1074, -1000, 0, 1000] {
            for b in [-1000, 0, 1018, 1019] {
                let xs: Array1<f64> = x.mapv(|v| ldexp(v, a));
                let ys: Array1<f64> = y.mapv(|v| ldexp(v, b));
                let got = make_periodic_bspline(&xs.view(), &ys.view(), k, ldexp(22.0, a));
                compare(format!("periodic k={k} x*2^{a} y*2^{b}"), &base, got, b);
            }
        }
    }
    let x = Array1::from_vec(vec![0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0, 12.0]);
    let y = Array1::from_vec(vec![3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0]);
    for lam in [Some(0.5), None] {
        let base = make_smoothing_spline(
            &x.view(),
            &y.view(),
            None,
            lam,
            ExtrapolateMode::Extrapolate,
        )
        .unwrap_or_else(|e| panic!("smoothing lam={lam:?}: {e}"))
        .coefficients()
        .clone();
        for b in [-1000, -500, 500, 1000, 1018, 1019] {
            let ys: Array1<f64> = y.mapv(|v| ldexp(v, b));
            let got = make_smoothing_spline(
                &x.view(),
                &ys.view(),
                None,
                lam,
                ExtrapolateMode::Extrapolate,
            );
            compare(format!("smoothing lam={lam:?} y*2^{b}"), &base, got, b);
        }
    }
    println!(
        "periodic / smoothing scaling: {checks} checks, {} failed",
        failures.len()
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Property test (no reference table): the natural smoothing spline is equivariant under
/// `x -> 2^a x`, `lam -> 2^(3a) lam` (the penalty `integral s''(x)^2 dx` scales with `2^(-3a)`),
/// with unchanged B-spline coefficients and knots scaled by `2^a`.  The implementation solves
/// the problem on abscissae normalised by an even power of two, so for these data (small
/// integers times a power of two) the coefficients must be bit-identical to the unscaled
/// ones, also for subnormal and huge abscissa gaps.  GCV searches SciPy's interval (0, n) for
/// lam, which is not scale-invariant (see the comments below); where that interval leaves the
/// range in the normalised problem (spans below about 2^-340 or above 2^350) GCV is
/// `NumericalInstability`, never NaN or a wrong spline.
#[test]
fn smoothing_spline_is_equivariant_under_scaling_of_x() {
    use scirs2_interpolate::bspline::{gcv_smoothing_lambda, make_smoothing_spline};
    let xb = [0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0, 12.0];
    let y = Array1::from_vec(vec![3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0]);
    let x = Array1::from_vec(xb.to_vec());
    let mode = ExtrapolateMode::Extrapolate;
    let mut checks = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let same = |a: &BSpline<f64>, b: &BSpline<f64>| {
        a.coefficients()
            .iter()
            .zip(b.coefficients().iter())
            .all(|(p, q)| p.to_bits() == q.to_bits())
    };
    let lam_base = 0.5;
    let base_lam = make_smoothing_spline(&x.view(), &y.view(), None, Some(lam_base), mode)
        .unwrap_or_else(|e| panic!("base lam: {e}"));
    let base_interp = make_smoothing_spline(&x.view(), &y.view(), None, Some(0.0), mode)
        .unwrap_or_else(|e| panic!("base lam=0: {e}"));
    let base_gcv = make_smoothing_spline(&x.view(), &y.view(), None, None, mode)
        .unwrap_or_else(|e| panic!("base GCV: {e}"));
    let gcv_lam = gcv_smoothing_lambda(&x.view(), &y.view(), None)
        .unwrap_or_else(|e| panic!("base GCV lambda: {e}"));
    for a in [-1074, -1060, -1000, -300, -100, 100, 300, 1000, 1010] {
        let xs: Array1<f64> = x.mapv(|v| ldexp(v, a));
        let knots_ok = |s: &BSpline<f64>| {
            let t = s.knot_vector();
            t[0] == xs[0] && t[t.len() - 1] == xs[xs.len() - 1] && t[3] == xs[0] && t[4] == xs[1]
        };
        // lam = 0: the natural interpolating spline, for every scale
        checks += 1;
        match make_smoothing_spline(&xs.view(), &y.view(), None, Some(0.0), mode) {
            Ok(s) if same(&s, &base_interp) && knots_ok(&s) => {}
            Ok(_) => failures.push(format!("lam=0, x*2^{a}: coefficients or knots differ")),
            Err(e) => failures.push(format!("lam=0, x*2^{a}: {e}")),
        }
        // lam scaled by 2^(3a), where that is representable
        let lam = ldexp(lam_base, 3 * a);
        if lam.is_finite() && lam >= f64::MIN_POSITIVE {
            checks += 1;
            match make_smoothing_spline(&xs.view(), &y.view(), None, Some(lam), mode) {
                Ok(s) if same(&s, &base_lam) && knots_ok(&s) => {}
                Ok(_) => failures.push(format!("lam*2^{}, x*2^{a}: coefficients differ", 3 * a)),
                Err(e) => failures.push(format!("lam*2^{}, x*2^{a}: {e}", 3 * a)),
            }
        }
        // GCV (SciPy's definition: lam searched on (0, n), tolerance 1e-5) is *not*
        // equivariant: in the normalised problem the interval is (0, n 2^(-3a)).  Expected,
        // per scale (SciPy 1.17.0 gives the same outcomes for a = -100, -30 and 30, 100):
        // * |a| < 340: a = 30 .. 300: lam' <= n 2^-90, the spline is the lam = 0 spline up to
        //   rounding (SciPy: the interpolant for a = 30, 100; NaN error for a = 300);
        //   a = -300 .. -30: lam' up to n 2^90 and beyond, the GCV matrix loses positive
        //   definiteness ("ill-posed", SciPy raises the same ValueError);
        // * otherwise the interval or the tolerance is not representable: NumericalInstability.
        checks += 2;
        let gcv = make_smoothing_spline(&xs.view(), &y.view(), None, None, mode);
        let lam_gcv = gcv_smoothing_lambda(&xs.view(), &y.view(), None);
        let interp = make_smoothing_spline(&xs.view(), &y.view(), None, Some(0.0), mode);
        match a {
            30..=339 => {
                let ok = match (&gcv, &interp) {
                    (Ok(g), Ok(i)) => g
                        .coefficients()
                        .iter()
                        .zip(i.coefficients().iter())
                        .all(|(p, q)| (p - q).abs() <= 1e-12 * 20.0),
                    _ => false,
                };
                if !ok {
                    failures.push(format!("GCV, x*2^{a}: not the lam = 0 spline: {gcv:?}"));
                }
                if !matches!(lam_gcv, Ok(l) if l.is_finite() && (0.0..=9.0).contains(&l)) {
                    failures.push(format!("gcv_smoothing_lambda, x*2^{a}: {lam_gcv:?}"));
                }
            }
            -339..=-30 => {
                if !matches!(gcv, Err(InterpolateError::NumericalError(_))) {
                    failures.push(format!("GCV, x*2^{a}: expected ill-posed, got {gcv:?}"));
                }
                if !matches!(lam_gcv, Err(InterpolateError::NumericalError(_))) {
                    failures.push(format!("gcv_smoothing_lambda, x*2^{a}: {lam_gcv:?}"));
                }
            }
            _ => {
                if !matches!(gcv, Err(InterpolateError::NumericalInstability { .. })) {
                    failures.push(format!(
                        "GCV, x*2^{a}: expected NumericalInstability, got {gcv:?}"
                    ));
                }
                if !matches!(lam_gcv, Err(InterpolateError::NumericalInstability { .. })) {
                    failures.push(format!("gcv_smoothing_lambda, x*2^{a}: {lam_gcv:?}"));
                }
            }
        }
    }
    // GCV at the original scale: the reference test (bspline_fit_reference.rs) compares it with
    // SciPy; here only that it is a valid choice
    checks += 1;
    if !(gcv_lam.is_finite() && gcv_lam > 0.0)
        || base_gcv.coefficients().iter().any(|v| !v.is_finite())
    {
        failures.push(format!("GCV at the original scale: lam = {gcv_lam}"));
    }
    // a lambda that cannot be represented in the normalised problem is refused, not NaN
    checks += 1;
    let xs: Array1<f64> = x.mapv(|v| ldexp(v, -1000));
    match make_smoothing_spline(&xs.view(), &y.view(), None, Some(1e300), mode) {
        Err(InterpolateError::NumericalInstability { .. }) => {}
        other => failures.push(format!(
            "lam=1e300, x*2^-1000: expected NumericalInstability, got {:?}",
            other.map(|s| s.coefficients().to_vec())
        )),
    }
    println!(
        "smoothing spline scaling: {checks} checks, {} failed",
        failures.len()
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Review follow-up: `SciPyBSpline::call_nu` built the whole derivative spline and returned
/// `Overflow` when one of its coefficients overflowed, although the derivative at the point is
/// ordinary.  Data: the "local derivative" case of the reference table (k = 1, x = 0, 2^-1070,
/// 1, 2, 3, 4): the exact derivatives (mpmath) at 0.5, 2.5, 3.5 are -1, -1, 1 (rounded); the
/// derivative spline itself has the coefficient 2^1070 and stays an `Overflow`.
#[test]
fn scipy_bspline_point_derivatives_are_local() {
    use scirs2_interpolate::scipy_complete_parity::SciPyBSpline;
    let d = data();
    let case = array(&d, "named")
        .into_iter()
        .find(|c| c["name"].as_str() == Some("local derivative, k=1"))
        .unwrap_or_else(|| panic!("named case missing"));
    let x = nums(&case["x"]);
    let y = Array1::from_vec(nums(&case["y"]));
    let t = Array1::from_vec(not_a_knot(&x, 1));
    let b = SciPyBSpline::new(&t.view(), &y.view(), 1, None, None)
        .unwrap_or_else(|e| panic!("SciPyBSpline::new: {e}"));
    let mut finite = 0usize;
    for row in array(&case, "derivatives") {
        let q = num(&row[0]);
        let qv = Array1::from_vec(vec![q]);
        match (expected(&row[1]), b.call_nu(&qv.view(), 1, None)) {
            (Some(w), Ok(v)) => {
                assert_eq!(v[0], w, "call_nu at {q}: {} vs {w}", v[0]);
                finite += 1;
            }
            // the derivative on [0, 2^-1070] itself is 2^1070: out of range
            (None, Err(InterpolateError::Overflow { .. })) => {}
            (w, other) => panic!("call_nu at {q}: expected {w:?}, got {other:?}"),
        }
    }
    assert!(finite >= 3);
    assert!(matches!(
        b.derivative(1),
        Err(InterpolateError::Overflow { .. })
    ));
}
