//! Reference test of B-splines against SciPy 1.17.0 (`scipy.interpolate.BSpline`,
//! `scipy.interpolate.make_interp_spline`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_bspline.py`.
//!
//! (a) Evaluation of a given spline `(t, c, k)`, k = 1, 2, 3, 5, with clamped knots,
//!     an interior knot of multiplicity 2, an interior knot of multiplicity k, and
//!     uniform unclamped knots (base interval `[t[k], t[n]]`, which includes the right
//!     end point).  Rust API: `bspline::BSpline::new(t, c, k, ExtrapolateMode::Extrapolate)`
//!     with `evaluate`, `evaluate_array`, `derivative(x, nu)` (orders 1..min(k, 3)),
//!     `symbolic_derivative::Differentiable::derivative(&spline, nu)` (the B-spline of the
//!     derivative, then `evaluate`), `antiderivative(1)` (compared as
//!     `A(x) - A(t[k])`, i.e. independent of SciPy's additive constant) and
//!     `integrate(a, b)`.  The derivative of order k + 1 must vanish (SciPy raises
//!     ValueError for nu > k; the mathematical value is 0).
//! (b) Interpolation: `bspline::make_interp_bspline(x, y, k, ExtrapolateMode::Extrapolate)`
//!     against `make_interp_spline(x, y, k)` with SciPy's default boundary conditions
//!     (not-a-knot knot vector; for k = 0 and k = 1 the knots are the data points), k = 0..5.
//!     The knot vector and the coefficients must equal SciPy's; values, first and second
//!     derivative on a grid inside the data range are compared as well, and the
//!     interpolation property `s(x_i) = y_i` is counted separately.
//! (c) Outside the base interval: evaluation, first / second derivative and definite
//!     integrals for the modes `Extrapolate` (SciPy `extrapolate=True`), `Nan`
//!     (`extrapolate=False`: NaN values, integrals clipped to the base interval) and
//!     `Periodic` (`extrapolate="periodic"`), plus the `Error` mode.
//!
//! (d) Periodic interpolation: `bspline::make_periodic_bspline(x, y, k, x[n-1] - x[0])` against
//!     `make_interp_spline(x, y, k, bc_type='periodic')` for k = 0..5: knot vector (SciPy's
//!     `_periodic_knots`), the `n + k - 1` coefficients, values / derivatives inside the data
//!     range, the values outside it for k >= 2 (SciPy's `extrapolate='periodic'`), and the
//!     acceptance rule for `y[0] != y[-1]` (`numpy.allclose(.., atol=1e-15)`).
//!
//! Tolerances (stated, not fitted): values 1e-12 * scale; derivatives and integrals
//! 1e-10 * max(scale, max |SciPy value|) (integrals: scale * interval length), where scale
//! is max|c| for (a) and max|y| for (b).
//!
//! Outside the base interval the checks of (c) are counted in their own `#[test]`.

use scirs2_core::ndarray::Array1;
use scirs2_interpolate::bspline::{make_interp_bspline, BSpline, ExtrapolateMode};
use scirs2_interpolate::symbolic_derivative::Differentiable;
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/bspline_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const MIN_EVALUATION: usize = 20;
const MIN_INTERPOLATION: usize = 40;
const MIN_OUTSIDE: usize = 8;

#[test]
fn bspline_evaluation_matches_scipy() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();

    for case in section(&data, "evaluation", MIN_EVALUATION) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let t = Array1::from_vec(floats(case, "t"));
        let c = Array1::from_vec(floats(case, "c"));
        let grid = floats(case, "grid");
        let want = floats(case, "value");
        let int_left = floats(case, "int_from_left");
        let integrals = section(case, "integrals", 1);
        let scale = max_abs(c.as_slice().unwrap_or(&[])).max(1e-300);
        let tol_v = TOL_VALUE * scale;
        let n = c.len();
        let lo = t[k];
        let hi = t[n];
        let at = |g: f64| {
            if g == hi {
                " (x = t[n], right end)"
            } else {
                " (x < t[n])"
            }
        };
        let grid_arr = Array1::from_vec(grid.clone());

        let spline = match BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Extrapolate) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: BSpline::new failed: {e}"));
                continue;
            }
        };

        for (i, &g) in grid.iter().enumerate() {
            let loc = format!("{name} x={g:e}");
            match spline.evaluate(g) {
                Ok(v) => rep.check(
                    "BSpline::evaluate",
                    &format!("value{}", at(g)),
                    v,
                    want[i],
                    tol_v,
                    loc,
                ),
                Err(e) => rep.fail(format!("{name} BSpline::evaluate {loc}: {e}")),
            }
        }
        match spline.evaluate_array(&grid_arr.view()) {
            Ok(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    let loc = format!("{name} x={:e}", grid[i]);
                    rep.check(
                        "BSpline::evaluate_array",
                        &format!("value{}", at(grid[i])),
                        v,
                        want[i],
                        tol_v,
                        loc,
                    );
                }
            }
            Err(e) => rep.fail(format!("{name}: BSpline::evaluate_array: {e}")),
        }

        // derivatives of order 1..min(k, 3)
        for nu in 1..=k.min(3) {
            let want_d = floats(case, &format!("d{nu}"));
            let tol_d = TOL_DERIV * scale.max(max_abs(&want_d));
            for (i, &g) in grid.iter().enumerate() {
                let loc = format!("{name} x={g:e}");
                match spline.derivative(g, nu) {
                    Ok(v) => rep.check(
                        "BSpline::derivative(x, nu)",
                        &format!("d{nu}"),
                        v,
                        want_d[i],
                        tol_d,
                        loc,
                    ),
                    Err(e) => rep.fail(format!("{name} BSpline::derivative nu={nu} {loc}: {e}")),
                }
            }
            match Differentiable::derivative(&spline, nu) {
                Ok(db) => {
                    for (i, &g) in grid.iter().enumerate() {
                        let loc = format!("{name} x={g:e}");
                        match db.evaluate(g) {
                            Ok(v) => rep.check(
                                "Differentiable::derivative(nu).evaluate",
                                &format!("d{nu}{}", at(g)),
                                v,
                                want_d[i],
                                tol_d,
                                loc,
                            ),
                            Err(e) => rep.fail(format!("{name} Differentiable nu={nu} {loc}: {e}")),
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: Differentiable::derivative({nu}): {e}")),
            }
        }

        // derivative of order k + 1 is identically zero
        match Differentiable::derivative(&spline, k + 1) {
            Ok(db) => {
                for &g in &grid {
                    match db.evaluate(g) {
                        Ok(v) => rep.check(
                            "Differentiable::derivative(k+1).evaluate",
                            "d(k+1) = 0",
                            v,
                            0.0,
                            TOL_DERIV * scale,
                            format!("{name} x={g:e}"),
                        ),
                        Err(e) => rep.fail(format!("{name} Differentiable k+1 x={g:e}: {e}")),
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: Differentiable::derivative(k+1): {e}")),
        }
        for &g in &grid {
            match spline.derivative(g, k + 1) {
                Ok(v) => rep.check(
                    "BSpline::derivative(x, k+1)",
                    "d(k+1) = 0",
                    v,
                    0.0,
                    TOL_DERIV * scale,
                    format!("{name} x={g:e}"),
                ),
                Err(e) => rep.fail(format!("{name} BSpline::derivative k+1 x={g:e}: {e}")),
            }
        }

        // antiderivative relative to its value at t[k]
        match spline.antiderivative(1) {
            Ok(anti) => match anti.evaluate(lo) {
                Ok(a_lo) => {
                    let tol = TOL_INTEGRAL * (scale * (hi - lo)).max(max_abs(&int_left));
                    for (i, &g) in grid.iter().enumerate() {
                        let loc = format!("{name} x={g:e}");
                        match anti.evaluate(g) {
                            Ok(v) => rep.check(
                                "BSpline::antiderivative(1)",
                                "A(x) - A(t[k])",
                                v - a_lo,
                                int_left[i],
                                tol,
                                loc,
                            ),
                            Err(e) => {
                                rep.fail(format!("{name} antiderivative evaluate {loc}: {e}"))
                            }
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: antiderivative evaluate at t[k]: {e}")),
            },
            Err(e) => rep.fail(format!("{name}: BSpline::antiderivative(1): {e}")),
        }
        for item in integrals {
            let a = num(&item[0]);
            let b = num(&item[1]);
            let w = num(&item[2]);
            let tol = TOL_INTEGRAL * (scale * (hi - lo)).max(w.abs());
            let loc = format!("{name} [{a:e}, {b:e}]");
            match spline.integrate(a, b) {
                Ok(v) => rep.check("BSpline::integrate", "integral", v, w, tol, loc),
                Err(e) => rep.fail(format!("{name} integrate {loc}: {e}")),
            }
        }
    }
    rep.print_and_assert("BSpline evaluation vs SciPy BSpline(t, c, k)");
}

#[test]
fn make_interp_bspline_matches_make_interp_spline() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();

    for case in section(&data, "interpolation", MIN_INTERPOLATION) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let t_ref = floats(case, "t");
        let c_ref = floats(case, "c");
        let grid = floats(case, "grid");
        let want = floats(case, "value");
        let want_d1 = floats(case, "d1");
        let want_d2 = floats(case, "d2");
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        let tol_v = TOL_VALUE * ys;
        let tol_d1 = TOL_DERIV * ys.max(max_abs(&want_d1));
        let tol_d2 = TOL_DERIV * ys.max(max_abs(&want_d2));

        let spline =
            match make_interp_bspline(&x.view(), &y.view(), k, ExtrapolateMode::Extrapolate) {
                Ok(s) => s,
                Err(e) => {
                    rep.fail(format!("{name}: make_interp_bspline failed: {e}"));
                    continue;
                }
            };
        if spline.degree() != k {
            rep.fail(format!(
                "{name}: make_interp_bspline silently returned degree {} instead of {k}",
                spline.degree()
            ));
        }

        // the knot vector is SciPy's (exactly: the knots are copies of data points or
        // midpoints of them)
        let t_got = spline.knot_vector();
        if t_got.len() != t_ref.len() {
            rep.fail(format!(
                "{name}: {} knots, SciPy has {}",
                t_got.len(),
                t_ref.len()
            ));
        }
        for (i, (&got, &want_t)) in t_got.iter().zip(t_ref.iter()).enumerate() {
            rep.check(
                &format!("make_interp_bspline k={k}"),
                "knots",
                got,
                want_t,
                1e-13 * (1.0 + want_t.abs()),
                format!("{name} t[{i}]"),
            );
        }
        let c_got = spline.coefficients();
        if c_got.len() != c_ref.len() {
            rep.fail(format!(
                "{name}: {} coefficients, SciPy has {}",
                c_got.len(),
                c_ref.len()
            ));
        }
        for (i, (&got, &cr)) in c_got.iter().zip(c_ref.iter()).enumerate() {
            rep.check(
                &format!("make_interp_bspline k={k}"),
                "coefficients",
                got,
                cr,
                1e-10 * ys.max(max_abs(&c_ref)),
                format!("{name} c[{i}]"),
            );
        }

        // interpolation property
        for i in 0..x.len() {
            match spline.evaluate(x[i]) {
                Ok(v) => rep.check(
                    &format!("make_interp_bspline k={k}"),
                    "interpolation property s(x_i) = y_i",
                    v,
                    y[i],
                    tol_v,
                    format!("{name} node {i} x={:e}", x[i]),
                ),
                Err(e) => rep.fail(format!("{name} evaluate at node {i}: {e}")),
            }
        }

        let route = format!("make_interp_bspline k={k}");
        for (i, &g) in grid.iter().enumerate() {
            let loc = format!("{name} x={g:e}");
            match spline.evaluate(g) {
                Ok(v) => rep.check(&route, "value", v, want[i], tol_v, loc.clone()),
                Err(e) => rep.fail(format!("{name} evaluate {loc}: {e}")),
            }
            match spline.derivative(g, 1) {
                Ok(v) => rep.check(&route, "d1", v, want_d1[i], tol_d1, loc.clone()),
                Err(e) => rep.fail(format!("{name} derivative(1) {loc}: {e}")),
            }
            if k >= 2 {
                match spline.derivative(g, 2) {
                    Ok(v) => rep.check(&route, "d2", v, want_d2[i], tol_d2, loc),
                    Err(e) => rep.fail(format!("{name} derivative(2) {loc}: {e}")),
                }
            }
        }
    }
    rep.print_and_assert("make_interp_bspline vs make_interp_spline");
}

/// The public building blocks (`BSpline::basis_element`, `evaluate`, `solve_linear_system`)
/// assemble SciPy's collocation system on SciPy's not-a-knot knot vector and reproduce SciPy's
/// coefficients; the last row (x = x_max, the right end of the base interval) is evaluated like
/// every other row.
#[test]
fn collocation_from_public_pieces_reproduces_scipy_coefficients() {
    use scirs2_core::ndarray::Array2;
    use scirs2_interpolate::bspline::solve_linear_system;
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "interpolation", MIN_INTERPOLATION) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let x = floats(case, "x");
        let y = Array1::from_vec(floats(case, "y"));
        let t = Array1::from_vec(floats(case, "t"));
        let c_ref = floats(case, "c");
        let n = x.len();
        let mut a = Array2::<f64>::zeros((n, n));
        let mut ok = true;
        for j in 0..n {
            let basis = match BSpline::basis_element(k, j, &t.view(), ExtrapolateMode::Extrapolate)
            {
                Ok(b) => b,
                Err(e) => {
                    rep.fail(format!("{name}: basis_element({j}): {e}"));
                    ok = false;
                    break;
                }
            };
            for i in 0..n {
                match basis.evaluate(x[i]) {
                    Ok(v) => a[(i, j)] = v,
                    Err(e) => {
                        rep.fail(format!("{name}: basis evaluate: {e}"));
                        ok = false;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        match solve_linear_system(&a.view(), &y.view()) {
            Ok(c) => {
                let tol = 1e-8 * max_abs(&c_ref).max(1.0);
                for (i, &cr) in c_ref.iter().enumerate() {
                    rep.check(
                        &format!("collocation (public pieces) k={k}"),
                        "coefficients",
                        c[i],
                        cr,
                        tol,
                        format!("{name} c[{i}]"),
                    );
                }
            }
            Err(e) => rep.fail(format!("{name}: solve_linear_system: {e}")),
        }
    }
    rep.print_and_assert("collocation assembled from the public pieces");
}

#[test]
fn bspline_outside_base_interval_matches_scipy_extrapolation() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for row in section(&data, "outside", MIN_OUTSIDE) {
        let name = row["name"].as_str().unwrap_or("?").to_string();
        let k = row["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let t = Array1::from_vec(floats(row, "t"));
        let c = Array1::from_vec(floats(row, "c"));
        let q = floats(row, "query");
        let want = floats(row, "scipy_default_value");
        let want_periodic = floats(row, "periodic_value");
        let want_d1 = floats(row, "d1");
        let want_d2 = floats(row, "d2");
        let nan_flags: Vec<bool> = row["scipy_extrapolate_false_is_nan"]
            .as_array()
            .unwrap_or_else(|| panic!("missing scipy_extrapolate_false_is_nan"))
            .iter()
            .map(|b| b.as_bool().unwrap_or_else(|| panic!("flag is not a bool")))
            .collect();
        let integrals = section(row, "integrals", 8);
        let scale = max_abs(c.as_slice().unwrap_or(&[])).max(1e-300);
        let n = c.len();
        let width = t[n] - t[k];
        let build = |mode| {
            BSpline::new(&t.view(), &c.view(), k, mode).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let spline = build(ExtrapolateMode::Extrapolate);
        let periodic = build(ExtrapolateMode::Periodic);
        let nan_mode = build(ExtrapolateMode::Nan);
        let error_mode = build(ExtrapolateMode::Error);
        for (i, &qi) in q.iter().enumerate() {
            let loc = format!("{name} x={qi:e}");
            let tol = TOL_VALUE * scale.max(want[i].abs());
            match spline.evaluate(qi) {
                Ok(v) => rep.check(
                    "BSpline::evaluate (Extrapolate)",
                    "outside value",
                    v,
                    want[i],
                    tol,
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{loc}: Extrapolate evaluate failed: {e}")),
            }
            if k >= 1 {
                for (nu, wd) in [(1usize, want_d1[i]), (2, want_d2[i])] {
                    if nu > k {
                        continue;
                    }
                    let tol_d = TOL_DERIV * scale.max(wd.abs());
                    match spline.derivative(qi, nu) {
                        Ok(v) => rep.check(
                            "BSpline::derivative (Extrapolate)",
                            &format!("outside d{nu}"),
                            v,
                            wd,
                            tol_d,
                            loc.clone(),
                        ),
                        Err(e) => rep.fail(format!("{loc}: derivative({nu}) failed: {e}")),
                    }
                }
            }
            // Periodic mode: the argument is wrapped into the base interval
            match periodic.evaluate(qi) {
                Ok(v) => rep.check(
                    "BSpline::evaluate (Periodic)",
                    "outside value",
                    v,
                    want_periodic[i],
                    TOL_VALUE * scale.max(want_periodic[i].abs()),
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{loc}: Periodic evaluate failed: {e}")),
            }
            // Nan mode: NaN outside the base interval, a number at its end points
            match nan_mode.evaluate(qi) {
                Ok(v) => {
                    if v.is_nan() != nan_flags[i] {
                        rep.fail(format!(
                            "{loc}: Nan mode returned {v:e}, SciPy extrapolate=False is NaN: {}",
                            nan_flags[i]
                        ));
                    } else if !nan_flags[i] {
                        rep.check(
                            "BSpline::evaluate (Nan)",
                            "end point value",
                            v,
                            want[i],
                            tol,
                            loc.clone(),
                        );
                    } else {
                        rep.check(
                            "BSpline::evaluate (Nan)",
                            "NaN outside",
                            0.0,
                            0.0,
                            0.0,
                            loc.clone(),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{loc}: Nan mode evaluate failed: {e}")),
            }
            // Error mode: an error outside the base interval, a number at its end points
            let r = error_mode.evaluate(qi);
            if r.is_err() != nan_flags[i] {
                rep.fail(format!(
                    "{loc}: Error mode returned {r:?}, expected an error: {}",
                    nan_flags[i]
                ));
            }
        }
        // definite integrals: [a, b, extrapolate=True, extrapolate=False, periodic]
        for item in integrals {
            let a = num(&item[0]);
            let b = num(&item[1]);
            let loc = format!("{name} [{a:e}, {b:e}]");
            for (mode_spline, idx, label) in [
                (&spline, 2usize, "Extrapolate"),
                (&nan_mode, 3, "Nan (clipped)"),
                (&periodic, 4, "Periodic"),
            ] {
                let w = num(&item[idx]);
                let tol = TOL_INTEGRAL * (scale * width).max(w.abs());
                match mode_spline.integrate(a, b) {
                    Ok(v) => rep.check(
                        &format!("BSpline::integrate ({label})"),
                        "outside integral",
                        v,
                        w,
                        tol,
                        loc.clone(),
                    ),
                    Err(e) => rep.fail(format!("{loc}: integrate ({label}) failed: {e}")),
                }
            }
            let inside = a >= t[k] && a <= t[n] && b >= t[k] && b <= t[n];
            if error_mode.integrate(a, b).is_err() == inside {
                rep.fail(format!("{loc}: Error mode integrate: inside={inside}"));
            }
        }
    }
    rep.print_and_assert("BSpline outside the base interval");
}

// ---------------------------------------------------------------------------
// (e) degree 0: the integral is that of the piecewise constant function the spline evaluates
// ---------------------------------------------------------------------------

/// Degree-0 spline of `make_interp_spline(x, y, 0)` on 12 knots in [0, 5].  Values: SciPy's
/// evaluation (the last value from `x[-1]` on, the first one to the left).  Integrals: the
/// exact integral of that piecewise constant function (summed in the generator from SciPy's
/// evaluation at the cell midpoints) in the modes `Extrapolate`, `Nan` (bounds clipped) and
/// `Periodic`.  SciPy's own `BSpline(k=0).integrate` is *not* that integral (it is stored in
/// the table as `scipy_integrate` for information only), so the crate deliberately differs
/// from SciPy here; the reference is the generator's piecewise-constant integral.
/// Tolerance: `1e-12 * (sum of |value| * width)`, the rounding of the sum.
#[test]
fn bspline_degree0_integral_is_the_integral_of_the_evaluated_function() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let case = &data["degree0"];
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let q = floats(case, "query");
    let want_values = floats(case, "value");
    let mut rep = Report::default();

    // make_interp_bspline(k = 0) must be SciPy's spline: knots [x, x[-1]], coefficients y
    let base = make_interp_bspline(&x.view(), &y.view(), 0, ExtrapolateMode::Extrapolate)
        .unwrap_or_else(|e| panic!("make_interp_bspline(k=0): {e}"));
    let t_want = floats(case, "t");
    let c_want = floats(case, "c");
    for (i, (g, w)) in base.knot_vector().iter().zip(&t_want).enumerate() {
        rep.check("degree0 knots", "t", *g, *w, 0.0, format!("t[{i}]"));
    }
    for (i, (g, w)) in base.coefficients().iter().zip(&c_want).enumerate() {
        rep.check("degree0 coefficients", "c", *g, *w, 0.0, format!("c[{i}]"));
    }
    let y_scale = max_abs(y.as_slice().unwrap_or(&[]));
    for (i, &qi) in q.iter().enumerate() {
        match base.evaluate(qi) {
            Ok(v) => rep.check(
                "degree0 evaluate",
                "value",
                v,
                want_values[i],
                TOL_VALUE * y_scale,
                format!("x={qi:e}"),
            ),
            Err(e) => rep.fail(format!("degree0 evaluate x={qi:e}: {e}")),
        }
    }

    let rows = section(case, "integrals", 10);
    let (lo, hi) = (x[0], x[x.len() - 1]);
    for row in rows {
        let cells = row.as_array().unwrap_or_else(|| panic!("integral row"));
        let a = num(&cells[0]);
        let b = num(&cells[1]);
        let want = [num(&cells[2]), num(&cells[3]), num(&cells[4])];
        let width = (b - a).abs();
        let tol = TOL_INTEGRAL * 1e-2 * (y_scale * width).max(1e-300);
        for (mode_name, mode, w) in [
            ("Extrapolate", ExtrapolateMode::Extrapolate, want[0]),
            ("Nan", ExtrapolateMode::Nan, want[1]),
            ("Periodic", ExtrapolateMode::Periodic, want[2]),
        ] {
            let spline = make_interp_bspline(&x.view(), &y.view(), 0, mode)
                .unwrap_or_else(|e| panic!("make_interp_bspline(k=0, {mode_name}): {e}"));
            match spline.integrate(a, b) {
                Ok(v) => rep.check(
                    &format!("degree0 integrate ({mode_name})"),
                    "integral",
                    v,
                    w,
                    tol,
                    format!("[{a:e}, {b:e}]"),
                ),
                Err(e) => rep.fail(format!(
                    "degree0 integrate ({mode_name}) [{a:e}, {b:e}]: {e}"
                )),
            }
        }
        // Error mode: an error exactly when the interval leaves the base interval
        let err_mode = make_interp_bspline(&x.view(), &y.view(), 0, ExtrapolateMode::Error)
            .unwrap_or_else(|e| panic!("make_interp_bspline(k=0, Error): {e}"));
        let outside = a.min(b) < lo || a.max(b) > hi;
        if err_mode.integrate(a, b).is_err() != outside {
            rep.fail(format!(
                "Error mode integrate [{a:e}, {b:e}]: outside={outside}"
            ));
        }
    }

    // integral and value agree: the integral over a short interval is value * length for
    // every point, including the right of the base interval
    let spline = make_interp_bspline(&x.view(), &y.view(), 0, ExtrapolateMode::Extrapolate)
        .unwrap_or_else(|e| panic!("{e}"));
    for &(a, b) in &[
        (hi, hi + 0.6),
        (hi + 1.0, hi + 1.5),
        (lo - 0.9, lo - 0.2),
        (hi - 0.001, hi),
    ] {
        let mid = 0.5 * (a + b);
        let value = spline.evaluate(mid).unwrap_or_else(|e| panic!("{e}"));
        let integral = spline.integrate(a, b).unwrap_or_else(|e| panic!("{e}"));
        rep.check(
            "degree0 integral vs value",
            "integral / length",
            integral / (b - a),
            value,
            1e-12 * y_scale,
            format!("[{a:e}, {b:e}]"),
        );
    }
    rep.print_and_assert("degree-0 B-spline integral");
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "evaluation": [] });
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

#[test]
#[should_panic(expected = "expected at least")]
fn short_section_is_a_failure() {
    let data: Value = serde_json::json!({ "outside": [1, 2] });
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

#[test]
fn reference_file_has_every_section() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "evaluation", MIN_EVALUATION);
    let _ = section(&data, "interpolation", MIN_INTERPOLATION);
    let _ = section(&data, "outside", MIN_OUTSIDE);
}

// ---------------------------------------------------------------------------
// (d) periodic interpolation: make_periodic_bspline vs
//     make_interp_spline(x, y, k, bc_type='periodic')
// ---------------------------------------------------------------------------

const MIN_PERIODIC: usize = 30;
const MIN_PERIODIC_CHECK: usize = 12;

/// `make_periodic_bspline(x, y, k, x[n-1] - x[0])` must be SciPy's periodic interpolating
/// spline: the same knot vector (`_periodic_knots`), the same `n + k - 1` coefficients, the
/// same values / derivatives inside the data range, and for k >= 2 (where SciPy sets
/// `extrapolate='periodic'`) the same values outside it.  Tolerances as in (b): knots
/// `1e-13 (1 + |t|)`, coefficients `1e-10 max(max|y|, max|c|)`, values `1e-12 max|y|`,
/// derivatives `1e-10 max(max|y|, max|d|)`.
#[test]
fn make_periodic_bspline_matches_make_interp_spline_periodic() {
    use scirs2_interpolate::bspline::make_periodic_bspline;
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();

    for case in section(&data, "periodic", MIN_PERIODIC) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let t_ref = floats(case, "t");
        let c_ref = floats(case, "c");
        let grid = floats(case, "grid");
        let want = floats(case, "value");
        let want_d1 = floats(case, "d1");
        let want_d2 = floats(case, "d2");
        let want_d1_end_wrapped = float(case, "d1_end_wrapped");
        let outside = floats(case, "outside");
        let want_outside = floats(case, "outside_value");
        let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        let tol_v = TOL_VALUE * ys;
        let tol_d1 = TOL_DERIV * ys.max(max_abs(&want_d1));
        let tol_d2 = TOL_DERIV * ys.max(max_abs(&want_d2));
        let route = format!("make_periodic_bspline k={k}");

        let period = x[x.len() - 1] - x[0];
        let spline = match make_periodic_bspline(&x.view(), &y.view(), k, period) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: make_periodic_bspline failed: {e}"));
                continue;
            }
        };
        if spline.degree() != k {
            rep.fail(format!("{name}: degree {} instead of {k}", spline.degree()));
        }
        let t_got = spline.knot_vector();
        if t_got.len() != t_ref.len() {
            rep.fail(format!(
                "{name}: {} knots, SciPy has {}",
                t_got.len(),
                t_ref.len()
            ));
        }
        for (i, (&got, &want_t)) in t_got.iter().zip(t_ref.iter()).enumerate() {
            rep.check(
                &route,
                "knots",
                got,
                want_t,
                1e-13 * (1.0 + want_t.abs()),
                format!("{name} t[{i}]"),
            );
        }
        let c_got = spline.coefficients();
        if c_got.len() != c_ref.len() {
            rep.fail(format!(
                "{name}: {} coefficients, SciPy has {}",
                c_got.len(),
                c_ref.len()
            ));
        }
        for (i, (&got, &cr)) in c_got.iter().zip(c_ref.iter()).enumerate() {
            rep.check(
                &route,
                "coefficients",
                got,
                cr,
                1e-10 * ys.max(max_abs(&c_ref)),
                format!("{name} c[{i}]"),
            );
        }
        for i in 0..x.len() {
            match spline.evaluate(x[i]) {
                Ok(v) => rep.check(
                    &route,
                    "interpolation property s(x_i) = y_i",
                    v,
                    y[i],
                    tol_v,
                    format!("{name} node {i}"),
                ),
                Err(e) => rep.fail(format!("{name} evaluate at node {i}: {e}")),
            }
        }
        for (i, &g) in grid.iter().enumerate() {
            let loc = format!("{name} x={g:e}");
            // Derivatives are the piece to the right of a knot (the reference is SciPy's spline
            // without its periodic wrap, which is rounding noise at a knot).  At the right end
            // of the data range the reference is SciPy's own value, the first piece, except for
            // k <= 1 where SciPy's object is an ordinary spline (extrapolate=True: the last
            // piece) and ours is periodic: that stated deviation is checked against the
            // first-piece value `d1_end_wrapped`.
            let at_end = g == x[x.len() - 1];
            let want_d1_here = if k == 1 && at_end {
                want_d1_end_wrapped
            } else {
                want_d1[i]
            };
            match spline.evaluate(g) {
                Ok(v) => rep.check(&route, "value", v, want[i], tol_v, loc.clone()),
                Err(e) => rep.fail(format!("{name} evaluate {loc}: {e}")),
            }
            if k >= 1 {
                let quantity = if k == 1 && at_end {
                    "d1 at x[n-1] (periodic, SciPy k<=1: not periodic)"
                } else {
                    "d1"
                };
                match spline.derivative(g, 1) {
                    Ok(v) => rep.check(&route, quantity, v, want_d1_here, tol_d1, loc.clone()),
                    Err(e) => rep.fail(format!("{name} derivative(1) {loc}: {e}")),
                }
            }
            if k >= 2 {
                match spline.derivative(g, 2) {
                    Ok(v) => rep.check(&route, "d2", v, want_d2[i], tol_d2, loc.clone()),
                    Err(e) => rep.fail(format!("{name} derivative(2) {loc}: {e}")),
                }
            }
        }
        if k >= 2 {
            for (i, &g) in outside.iter().enumerate() {
                match spline.evaluate(g) {
                    Ok(v) => rep.check(
                        &route,
                        "periodic value outside the data range",
                        v,
                        want_outside[i],
                        tol_v,
                        format!("{name} x={g:e}"),
                    ),
                    Err(e) => rep.fail(format!("{name} evaluate outside x={g:e}: {e}")),
                }
            }
        }
    }
    rep.print_and_assert("make_periodic_bspline vs make_interp_spline(bc_type='periodic')");
}

/// SciPy accepts `y[0] != y[-1]` when `np.allclose(y[0], y[-1], atol=1e-15)` (rtol 1e-5) and
/// raises `ValueError` otherwise; `make_periodic_bspline` applies the same rule.
#[test]
fn make_periodic_bspline_uses_the_acceptance_rule_of_scipy() {
    use scirs2_interpolate::bspline::make_periodic_bspline;
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "periodic_check", MIN_PERIODIC_CHECK) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let k = case["k"].as_u64().unwrap_or_else(|| panic!("missing k")) as usize;
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let raises = case["raises"].as_bool().unwrap_or(false);
        let result = make_periodic_bspline(&x.view(), &y.view(), k, x[x.len() - 1] - x[0]);
        let agrees = if result.is_err() == raises { 0.0 } else { 1.0 };
        rep.check(
            "make_periodic_bspline",
            "accepts / rejects like SciPy",
            agrees,
            0.0,
            0.0,
            format!(
                "{name}: SciPy raises = {raises}, got {:?}",
                result.as_ref().err()
            ),
        );
        if let (false, Ok(spline)) = (raises, result) {
            let c_ref = floats(case, "c");
            let t_ref = floats(case, "t");
            let ys = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
            for (i, (&got, &cr)) in spline.coefficients().iter().zip(c_ref.iter()).enumerate() {
                rep.check(
                    "make_periodic_bspline",
                    "coefficients (accepted mismatch)",
                    got,
                    cr,
                    1e-10 * ys.max(max_abs(&c_ref)),
                    format!("{name} c[{i}]"),
                );
            }
            for (i, (&got, &wt)) in spline.knot_vector().iter().zip(t_ref.iter()).enumerate() {
                rep.check(
                    "make_periodic_bspline",
                    "knots (accepted mismatch)",
                    got,
                    wt,
                    1e-13 * (1.0 + wt.abs()),
                    format!("{name} t[{i}]"),
                );
            }
        }
    }
    rep.print_and_assert("make_periodic_bspline acceptance rule");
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

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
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
    /// Record one comparison; `tol` is an absolute tolerance.  Returns true on failure.
    fn record(&mut self, got: f64, want: f64, tol: f64, loc: impl FnOnce() -> String) -> bool {
        self.checked += 1;
        let abs = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else if abs == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        let bad = abs.is_nan() || abs > tol;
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

    fn fail(&mut self, line: String) {
        self.failures.push(line);
    }

    fn print_and_assert(&self, what: &str) {
        println!(
            "{:<58} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<58} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
                k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.worst_where
            );
        }
        let total: usize = self.buckets.values().map(|w| w.failed).sum();
        for f in self.failures.iter().take(20) {
            println!("FAILURE: {f}");
        }
        println!(
            "SUMMARY ({what}): {total} mismatching comparisons, {} failure lines",
            self.failures.len()
        );
        assert!(
            self.failures.is_empty(),
            "{what}: {} checks deviate from the SciPy reference; the first 20 are printed above",
            self.failures.len()
        );
    }
}
