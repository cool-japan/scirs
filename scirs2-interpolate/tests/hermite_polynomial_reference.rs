//! Reference test of `hermite::HermiteSpline` against SciPy 1.17.0
//! (`scipy.interpolate.CubicHermiteSpline`, `scipy.interpolate.BPoly.from_derivatives`,
//! `numpy.gradient`) and against mpmath for knot spans of 1e150 / 1e-150.
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_hermite_polynomial.py`.
//!
//! Rust API -> SciPy:
//! * `HermiteSpline::new(x, y, Some(dydx), DerivativeSpec::Direct, mode)` ->
//!   `CubicHermiteSpline(x, y, dydx, extrapolate=...)`; `ExtrapolateMode::Extrapolate` is
//!   `extrapolate=True` (end cubics continued), `Nan` is `extrapolate=False`, the opt-in
//!   `with_periodic_extension()` is `extrapolate='periodic'`; `Nearest` (clamp, no SciPy
//!   counterpart) is checked against the SciPy spline evaluated at `clip(x)`; `Error` must fail
//!   outside the data range.
//! * `evaluate`, `derivative(nu, x)` (nu = 1..3; nu = 4 is the mathematical 0 - SciPy returns 0 as
//!   well), `antiderivative(x)` = `A(x) - A(x[0])` of `CubicHermiteSpline.antiderivative()`
//!   (`integrate(x[0], x)` for the periodic mode, where SciPy drops the periodicity of the
//!   antiderivative object), `integrate(a, b)` (`CubicHermiteSpline.integrate`).
//! * `HermiteSpline::new_quintic(x, y, y', y'', ..)` -> `BPoly.from_derivatives(x, [[y, y', y'']..])`
//!   (derivatives 0..5, integrals).
//! * `DerivativeSpec::Estimated` / `ZeroAtEndpoints` / `Fixed` / `Periodic` -> the documented rule,
//!   pinned with `numpy.gradient(y, x, edge_order=1)`.
//! * Knot spans 1e150 / 1e-150 -> an mpmath (120 digits) solve of the Hermite conditions.
//!
//! Tolerances (stated): values 1e-12 * max(data scale, |reference|) (the reference itself carries a
//! rounding error proportional to the size of the polynomial pieces at far extrapolation points),
//! derivatives 1e-10 * max(data scale, largest |reference derivative|), integrals
//! 1e-10 * scale * |b - a| + 1e-14 * scale * (span + |a - x0| + |b - x0|) (the second term is the
//! rounding of SciPy's `P(b) - P(a)` form).  mpmath comparisons: 1e-12 (values) and 1e-10 (derivatives
//! and integrals) relative to the scaled data of the piece.

mod hermite_polynomial_common;

use hermite_polynomial_common::{float, floats, load, max_abs, name, section, text, uint, Report};
use scirs2_core::ndarray::{array, Array1};
use scirs2_interpolate::hermite::{DerivativeSpec, HermiteSpline};
use scirs2_interpolate::ExtrapolateMode;
use serde_json::Value;

const REFERENCE: &str = include_str!("data/hermite_polynomial_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;

fn cubic_spline(case: &Value, mode: ExtrapolateMode) -> HermiteSpline<f64> {
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let d = Array1::from_vec(floats(case, "dydx"));
    HermiteSpline::new(
        &x.view(),
        &y.view(),
        Some(&d.view()),
        DerivativeSpec::Direct,
        mode,
    )
    .unwrap_or_else(|e| panic!("{}: HermiteSpline::new failed: {e}", name(case)))
}

fn quintic_spline(case: &Value, mode: ExtrapolateMode) -> HermiteSpline<f64> {
    let x = Array1::from_vec(floats(case, "x"));
    let y = Array1::from_vec(floats(case, "y"));
    let d = Array1::from_vec(floats(case, "dydx"));
    let dd = Array1::from_vec(floats(case, "d2ydx2"));
    HermiteSpline::new_quintic(&x.view(), &y.view(), &d.view(), &dd.view(), mode)
        .unwrap_or_else(|e| panic!("{}: new_quintic failed: {e}", name(case)))
}

fn at(sp: &HermiteSpline<f64>, nu: usize, v: f64) -> Result<f64, String> {
    let arr = array![v];
    sp.derivative(nu, &arr.view())
        .map(|r| r[0])
        .map_err(|e| e.to_string())
}

fn anti_at(sp: &HermiteSpline<f64>, v: f64) -> Result<f64, String> {
    let arr = array![v];
    sp.antiderivative(&arr.view())
        .map(|r| r[0])
        .map_err(|e| e.to_string())
}

fn integral_tol(scale: f64, x0: f64, span: f64, a: f64, b: f64, want: f64) -> f64 {
    // the last term is the rounding of the result itself
    TOL_INTEGRAL * scale * (b - a).abs()
        + 1e-14 * scale * (span + (a - x0).abs() + (b - x0).abs())
        + 16.0 * f64::EPSILON * want.abs()
}

#[test]
fn cubic_hermite_inside_matches_scipy() {
    let data = load(REFERENCE);
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "cubic", 7) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let dy = floats(case, "dydx");
        let grid = floats(case, "grid");
        let scale = max_abs(&y).max(max_abs(&dy)).max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let sp = cubic_spline(case, ExtrapolateMode::Extrapolate);
        let garr = Array1::from_vec(grid.clone());

        let vals = sp.evaluate(&garr.view());
        match vals {
            Ok(v) => {
                let want = floats(case, "in_d0");
                for (i, &g) in grid.iter().enumerate() {
                    rep.check(
                        "HermiteSpline::evaluate",
                        "value",
                        v[i],
                        want[i],
                        TOL_VALUE * scale.max(want[i].abs()),
                        format!("{nm} x={g:e}"),
                    );
                }
            }
            Err(e) => rep.fail(format!("{nm}: evaluate failed: {e}")),
        }
        for nu in 1..=3usize {
            let want = floats(case, &format!("in_d{nu}"));
            let tol = TOL_DERIV * scale.max(max_abs(&want));
            match sp.derivative(nu, &garr.view()) {
                Ok(v) => {
                    for (i, &g) in grid.iter().enumerate() {
                        rep.check(
                            "HermiteSpline::derivative",
                            &format!("d{nu}"),
                            v[i],
                            want[i],
                            tol,
                            format!("{nm} x={g:e}"),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{nm}: derivative({nu}) failed: {e}")),
            }
        }
        match sp.derivative(4, &garr.view()) {
            Ok(v) => {
                for (i, &g) in grid.iter().enumerate() {
                    rep.check(
                        "HermiteSpline::derivative",
                        "d4 (= 0)",
                        v[i],
                        0.0,
                        0.0,
                        format!("{nm} x={g:e}"),
                    );
                }
            }
            Err(e) => rep.fail(format!("{nm}: derivative(4) failed: {e}")),
        }
        let want = floats(case, "in_anti");
        match sp.antiderivative(&garr.view()) {
            Ok(v) => {
                for (i, &g) in grid.iter().enumerate() {
                    rep.check(
                        "HermiteSpline::antiderivative",
                        "A(x) - A(x0)",
                        v[i],
                        want[i],
                        integral_tol(scale, x[0], span, x[0], g, want[i]),
                        format!("{nm} x={g:e}"),
                    );
                }
            }
            Err(e) => rep.fail(format!("{nm}: antiderivative failed: {e}")),
        }
    }
    rep.print_and_assert("CubicHermiteSpline inside the data range");
}

#[test]
fn cubic_hermite_outside_and_modes_match_scipy() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "cubic", 7) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let dy = floats(case, "dydx");
        let outside = floats(case, "outside");
        let scale = max_abs(&y).max(max_abs(&dy)).max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let modes: [(&str, ExtrapolateMode, bool); 3] = [
            ("extrapolate", ExtrapolateMode::Extrapolate, false),
            ("nan", ExtrapolateMode::Nan, false),
            ("periodic", ExtrapolateMode::Extrapolate, true),
        ];
        for (key, mode, periodic) in modes {
            let mut sp = cubic_spline(case, mode);
            if periodic {
                sp = sp.with_periodic_extension();
            }
            for nu in 0..=3usize {
                let want = floats(case, &format!("{key}_d{nu}"));
                let finite: Vec<f64> = want.iter().copied().filter(|v| v.is_finite()).collect();
                let tol_rel = if nu == 0 { TOL_VALUE } else { TOL_DERIV };
                let tol_scale = if nu == 0 {
                    scale
                } else {
                    scale.max(max_abs(&finite))
                };
                for (i, &o) in outside.iter().enumerate() {
                    match at(&sp, nu, o) {
                        Ok(v) => rep.check(
                            &format!("outside {key}"),
                            &format!("d{nu}"),
                            v,
                            want[i],
                            tol_rel * tol_scale.max(if nu == 0 { want[i].abs() } else { 0.0 }),
                            format!("{nm} x={o:e}"),
                        ),
                        Err(e) => rep.fail(format!("{nm} {key} d{nu} x={o:e}: {e}")),
                    }
                }
            }
            let want = floats(case, &format!("{key}_anti"));
            for (i, &o) in outside.iter().enumerate() {
                match anti_at(&sp, o) {
                    Ok(v) => rep.check(
                        &format!("outside {key}"),
                        "antiderivative",
                        v,
                        want[i],
                        integral_tol(scale, x[0], span, x[0], o, want[i]),
                        format!("{nm} x={o:e}"),
                    ),
                    Err(e) => rep.fail(format!("{nm} {key} antiderivative x={o:e}: {e}")),
                }
            }
        }

        // Nearest: the value is the SciPy spline at clip(x); the derivatives of the constant
        // extension are 0; Error: outside points fail.
        let sp_n = cubic_spline(case, ExtrapolateMode::Nearest);
        let want = floats(case, "nearest_d0");
        for (i, &o) in outside.iter().enumerate() {
            match at(&sp_n, 0, o) {
                Ok(v) => rep.check(
                    "outside nearest",
                    "d0",
                    v,
                    want[i],
                    TOL_VALUE * scale.max(want[i].abs()),
                    format!("{nm} x={o:e}"),
                ),
                Err(e) => rep.fail(format!("{nm} nearest value x={o:e}: {e}")),
            }
            for nu in 1..=3usize {
                match at(&sp_n, nu, o) {
                    Ok(v) => rep.check(
                        "outside nearest",
                        &format!("d{nu} (= 0)"),
                        v,
                        0.0,
                        0.0,
                        format!("{nm} x={o:e}"),
                    ),
                    Err(e) => rep.fail(format!("{nm} nearest d{nu} x={o:e}: {e}")),
                }
            }
        }
        let sp_e = cubic_spline(case, ExtrapolateMode::Error);
        for &o in &outside {
            rep.property(
                "outside error mode",
                "evaluate fails",
                at(&sp_e, 0, o).is_err(),
                || format!("{nm} x={o:e}"),
            );
            rep.property(
                "outside error mode",
                "antiderivative fails",
                anti_at(&sp_e, o).is_err(),
                || format!("{nm} x={o:e}"),
            );
        }
        for &g in &floats(case, "grid") {
            rep.property(
                "inside error mode",
                "evaluate succeeds",
                at(&sp_e, 0, g).is_ok(),
                || format!("{nm} x={g:e}"),
            );
        }
        // NaN input is NaN output in every mode
        for mode in [
            ExtrapolateMode::Extrapolate,
            ExtrapolateMode::Nan,
            ExtrapolateMode::Nearest,
        ] {
            let sp = cubic_spline(case, mode);
            for nu in 0..=2usize {
                rep.property(
                    "NaN input",
                    "NaN output",
                    matches!(at(&sp, nu, f64::NAN), Ok(v) if v.is_nan()),
                    || format!("{nm} {mode:?} d{nu}"),
                );
            }
        }
    }
    rep.print_and_assert("CubicHermiteSpline outside the data range and extrapolation modes");
}

#[test]
fn cubic_hermite_integrals_match_scipy() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "cubic", 7) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let dy = floats(case, "dydx");
        let scale = max_abs(&y).max(max_abs(&dy)).max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let rows = section(case, "integrals", 10);
        let sp_ext = cubic_spline(case, ExtrapolateMode::Extrapolate);
        let sp_nan = cubic_spline(case, ExtrapolateMode::Nan);
        let sp_near = cubic_spline(case, ExtrapolateMode::Nearest);
        let sp_err = cubic_spline(case, ExtrapolateMode::Error);
        let sp_per = cubic_spline(case, ExtrapolateMode::Extrapolate).with_periodic_extension();
        for row in rows {
            let a = float(row, "a");
            let b = float(row, "b");
            let inside = row["inside"].as_bool().unwrap_or(false);
            let loc = format!("{nm} [{a:e}, {b:e}]");
            let tol = |periods: f64, want: f64| {
                integral_tol(scale, x[0], span, a, b, want) * (1.0 + periods)
            };
            let n_periods = ((b - a).abs() / span).floor();
            let routes: [(&str, &HermiteSpline<f64>, f64); 4] = [
                ("extrapolate", &sp_ext, 0.0),
                ("nan", &sp_nan, 0.0),
                ("nearest", &sp_near, 0.0),
                ("periodic", &sp_per, n_periods),
            ];
            for (key, sp, periods) in routes {
                let want = float(row, key);
                match sp.integrate(a, b) {
                    Ok(v) => rep.check(
                        &format!("integrate {key}"),
                        if inside { "inside" } else { "outside" },
                        v,
                        want,
                        tol(periods, want),
                        loc.clone(),
                    ),
                    Err(e) => rep.fail(format!("{loc} integrate {key}: {e}")),
                }
            }
            match sp_err.integrate(a, b) {
                Ok(v) if inside => rep.check(
                    "integrate error mode",
                    "inside",
                    v,
                    float(row, "extrapolate"),
                    tol(0.0, float(row, "extrapolate")),
                    loc.clone(),
                ),
                Ok(_) => rep.fail(format!(
                    "{loc}: Error mode integrated outside the data range"
                )),
                Err(_) => rep.property("integrate error mode", "fails outside", !inside, || {
                    format!("{loc}: Error mode refused an inside interval")
                }),
            }
        }
    }
    rep.print_and_assert("CubicHermiteSpline definite integrals");
}

#[test]
fn quintic_hermite_matches_bpoly_from_derivatives() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "quintic", 7) {
        let nm = name(case);
        let x = floats(case, "x");
        let scale = max_abs(&floats(case, "y"))
            .max(max_abs(&floats(case, "dydx")))
            .max(max_abs(&floats(case, "d2ydx2")))
            .max(1e-300);
        let span = x[x.len() - 1] - x[0];
        let sp = quintic_spline(case, ExtrapolateMode::Extrapolate);
        rep.property("quintic", "order() = 5", sp.get_order() == 5, || nm.clone());
        for (set, pts_key) in [("in", "grid"), ("out", "outside")] {
            let pts = floats(case, pts_key);
            for nu in 0..=5usize {
                // SciPy's Bernstein-basis evaluation loses digits far outside the data (the
                // generator documents it): the outside values are compared with mpmath
                let key = if set == "out" {
                    format!("out_mp_d{nu}")
                } else {
                    format!("in_d{nu}")
                };
                let want = floats(case, &key);
                let tol_scale = scale.max(max_abs(&want));
                for (i, &p) in pts.iter().enumerate() {
                    match at(&sp, nu, p) {
                        Ok(v) => rep.check(
                            &format!("quintic {set}side"),
                            &format!("d{nu}"),
                            v,
                            want[i],
                            if nu == 0 {
                                TOL_VALUE * scale.max(want[i].abs())
                            } else {
                                TOL_DERIV * tol_scale
                            },
                            format!("{nm} x={p:e}"),
                        ),
                        Err(e) => rep.fail(format!("{nm} d{nu} x={p:e}: {e}")),
                    }
                }
            }
            // above the degree: 0
            for &p in &pts {
                rep.check(
                    "quintic derivative",
                    "d6 (= 0)",
                    at(&sp, 6, p).unwrap_or(f64::NAN),
                    0.0,
                    0.0,
                    format!("{nm} x={p:e}"),
                );
            }
        }
        for row in section(case, "integrals", 10) {
            let a = float(row, "a");
            let b = float(row, "b");
            let inside = row["inside"].as_bool().unwrap_or(false);
            // inside the data range: SciPy; everywhere: mpmath
            for (key, label) in [("extrapolate", "scipy"), ("mp", "mpmath")] {
                if key == "extrapolate" && !inside {
                    continue;
                }
                let want = float(row, key);
                match sp.integrate(a, b) {
                    Ok(v) => rep.check(
                        "quintic integrate",
                        label,
                        v,
                        want,
                        integral_tol(scale, x[0], span, a, b, want),
                        format!("{nm} [{a:e}, {b:e}]"),
                    ),
                    Err(e) => rep.fail(format!("{nm} integrate [{a:e}, {b:e}]: {e}")),
                }
            }
        }
        // the quintic matches y, y', y'' at the knots
        let y = floats(case, "y");
        let dy = floats(case, "dydx");
        let ddy = floats(case, "d2ydx2");
        for (i, &xi) in x.iter().enumerate() {
            for (nu, want) in [(0usize, y[i]), (1, dy[i]), (2, ddy[i])] {
                rep.check(
                    "quintic at the knots",
                    &format!("d{nu}"),
                    at(&sp, nu, xi).unwrap_or(f64::NAN),
                    want,
                    1e-12 * scale * 100.0,
                    format!("{nm} knot {i}"),
                );
            }
        }
    }
    rep.print_and_assert("quintic Hermite spline");
}

#[test]
fn estimated_derivative_rules_match_numpy_gradient() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "estimated", 8) {
        let nm = name(case);
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = floats(case, "grid");
        let garr = Array1::from_vec(grid.clone());
        let fi = uint(case, "fixed_index");
        let fv = float(case, "fixed_value");
        let rules = case["rules"].as_object().unwrap_or_else(|| panic!("rules"));
        for (rule, row) in rules {
            let spec = match rule.as_str() {
                "estimated" => DerivativeSpec::Estimated,
                "zero_ends" => DerivativeSpec::ZeroAtEndpoints,
                "fixed" => DerivativeSpec::Fixed(fi, fv),
                other => panic!("unknown rule {other}"),
            };
            let sp = HermiteSpline::new(
                &x.view(),
                &y.view(),
                None,
                spec,
                ExtrapolateMode::Extrapolate,
            )
            .unwrap_or_else(|e| panic!("{nm} {rule}: {e}"));
            let want_d = floats(row, "deriv");
            let got_d = sp.get_derivatives();
            let dscale = max_abs(&want_d).max(1e-300);
            for (i, &w) in want_d.iter().enumerate() {
                rep.check(
                    &format!("derivative rule {rule}"),
                    "derivative at the knots",
                    got_d[i],
                    w,
                    1e-12 * dscale,
                    format!("{nm} knot {i}"),
                );
            }
            let scale = max_abs(&y.to_vec()).max(dscale);
            for nu in 0..=2usize {
                let want = floats(row, &format!("d{nu}"));
                let tol_scale = scale.max(max_abs(&want));
                match sp.derivative(nu, &garr.view()) {
                    Ok(v) => {
                        for (i, &g) in grid.iter().enumerate() {
                            rep.check(
                                &format!("spline of rule {rule}"),
                                &format!("d{nu}"),
                                v[i],
                                want[i],
                                if nu == 0 {
                                    TOL_VALUE * tol_scale
                                } else {
                                    TOL_DERIV * tol_scale
                                },
                                format!("{nm} x={g:e}"),
                            );
                        }
                    }
                    Err(e) => rep.fail(format!("{nm} {rule} d{nu}: {e}")),
                }
            }
        }
    }
    for case in section(&data, "periodic_estimated", 3) {
        let nm = name(case);
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let grid = floats(case, "grid");
        let garr = Array1::from_vec(grid.clone());
        let sp = HermiteSpline::new(
            &x.view(),
            &y.view(),
            None,
            DerivativeSpec::Periodic,
            ExtrapolateMode::Extrapolate,
        )
        .unwrap_or_else(|e| panic!("{nm}: {e}"));
        let want_d = floats(case, "deriv");
        let dscale = max_abs(&want_d);
        for (i, &w) in want_d.iter().enumerate() {
            rep.check(
                "derivative rule periodic",
                "derivative at the knots",
                sp.get_derivatives()[i],
                w,
                1e-12 * dscale,
                format!("{nm} knot {i}"),
            );
        }
        let scale = max_abs(&y.to_vec()).max(dscale);
        for nu in 0..=2usize {
            let want = floats(case, &format!("d{nu}"));
            let tol_scale = scale.max(max_abs(&want));
            if let Ok(v) = sp.derivative(nu, &garr.view()) {
                for (i, &g) in grid.iter().enumerate() {
                    rep.check(
                        "spline of rule periodic",
                        &format!("d{nu}"),
                        v[i],
                        want[i],
                        if nu == 0 {
                            TOL_VALUE * tol_scale
                        } else {
                            TOL_DERIV * tol_scale
                        },
                        format!("{nm} x={g:e}"),
                    );
                }
            }
        }
        // periodic acceptance: the end values may differ by 1e-5 * max|y| (documented rule),
        // independent of the units of the data
        for unit in [1e-9_f64, 1.0, 1e9] {
            let ys = y.mapv(|v| v * unit);
            let ok = HermiteSpline::new(
                &x.view(),
                &ys.view(),
                None,
                DerivativeSpec::Periodic,
                ExtrapolateMode::Extrapolate,
            );
            rep.property(
                "periodic acceptance",
                "nearly periodic data accepted",
                ok.is_ok(),
                || format!("{nm} unit {unit:e}"),
            );
            let mut bad = ys.clone();
            let last = bad.len() - 1;
            bad[last] += 0.01 * max_abs(&ys.to_vec());
            let err = HermiteSpline::new(
                &x.view(),
                &bad.view(),
                None,
                DerivativeSpec::Periodic,
                ExtrapolateMode::Extrapolate,
            );
            rep.property(
                "periodic acceptance",
                "mismatching data rejected",
                err.is_err(),
                || format!("{nm} unit {unit:e}"),
            );
        }
    }
    rep.print_and_assert("derivative estimation rules");
}

#[test]
fn extreme_knot_spans_match_mpmath() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "extreme", 4) {
        let nm = name(case);
        let order = uint(case, "order");
        let x = floats(case, "x");
        let sp = if order == 3 {
            cubic_spline(case, ExtrapolateMode::Extrapolate)
        } else {
            quintic_spline(case, ExtrapolateMode::Extrapolate)
        };
        let grid = floats(case, "grid");
        for k in 0..=order {
            let wants: Vec<f64> = case[format!("d{k}")]
                .as_array()
                .unwrap_or_else(|| panic!("d{k}"))
                .iter()
                .map(hermite_polynomial_common::num)
                .collect();
            for (i, &g) in grid.iter().enumerate() {
                let want = wants[i];
                // width of the piece that holds g (the end pieces continue outside)
                let piece = x[..3].iter().rposition(|&xj| g >= xj).unwrap_or(0);
                let h = x[piece + 1] - x[piece];
                // scaled data magnitude of the piece (data are O(1) after scaling by h^k) / h^k,
                // divided one factor at a time so that it can not overflow before it should
                let mut local = 5.0_f64;
                for _ in 0..k {
                    local /= h;
                }
                let loc = format!("{nm} x={g:e} order {k}");
                let res = at(&sp, k, g);
                if !want.is_finite() {
                    rep.property(
                        "extreme span",
                        "overflowing result is an error",
                        res.is_err(),
                        || format!("{loc}: got {res:?}, the exact value overflows"),
                    );
                } else if want != 0.0 && want.abs() < f64::MIN_POSITIVE {
                    rep.property(
                        "extreme span",
                        "underflowing result is zero or tiny",
                        matches!(res, Ok(v) if v.abs() <= 4.0 * f64::MIN_POSITIVE),
                        || format!("{loc}: got {res:?}, want {want:e}"),
                    );
                } else {
                    match res {
                        Ok(v) => {
                            let rel = if k == 0 { TOL_VALUE } else { TOL_DERIV };
                            let scale = if local.is_finite() { local } else { 0.0 };
                            rep.check(
                                "extreme span",
                                &format!("d{k}"),
                                v,
                                want,
                                rel * scale.max(want.abs()),
                                loc,
                            );
                        }
                        Err(e) => rep.fail(format!("{loc}: error {e}, want {want:e}")),
                    }
                }
            }
        }
        for row in section(case, "integrals", 5) {
            let a = float(row, "a");
            let b = float(row, "b");
            let want = float(row, "value");
            let loc = format!("{nm} [{a:e}, {b:e}]");
            match sp.integrate(a, b) {
                Ok(v) => rep.check(
                    "extreme span",
                    "integral",
                    v,
                    want,
                    TOL_INTEGRAL * want.abs().max(5.0 * (b - a).abs()),
                    loc,
                ),
                Err(e) => rep.fail(format!("{loc}: integrate: {e}")),
            }
        }
    }
    rep.print_and_assert("knot spans of 1e150 and 1e-150");
}

fn cubic_poly(x: f64) -> f64 {
    0.3 - 1.1 * x + 0.7 * x * x - 0.2 * x * x * x
}
fn cubic_poly_d1(x: f64) -> f64 {
    -1.1 + 1.4 * x - 0.6 * x * x
}
fn cubic_poly_anti(x: f64) -> f64 {
    0.3 * x - 0.55 * x * x + 0.7 / 3.0 * x * x * x - 0.05 * x * x * x * x
}
fn quintic_poly(x: f64) -> f64 {
    1.0 - 0.5 * x + 0.25 * x * x - 0.125 * x.powi(3) + 0.0625 * x.powi(4) - 0.03125 * x.powi(5)
}
fn quintic_poly_d1(x: f64) -> f64 {
    -0.5 + 0.5 * x - 0.375 * x * x + 0.25 * x.powi(3) - 0.15625 * x.powi(4)
}
fn quintic_poly_d2(x: f64) -> f64 {
    0.5 - 0.75 * x + 0.75 * x * x - 0.625 * x.powi(3)
}

#[test]
fn polynomials_are_reproduced_exactly_and_scaling_is_bit_exact() {
    let mut rep = Report::default();
    let knots = [-1.3, -0.4, 0.15, 0.9, 1.4, 2.6, 3.1];
    let x = Array1::from_vec(knots.to_vec());
    let y = x.mapv(cubic_poly);
    let d = x.mapv(cubic_poly_d1);
    let sp = HermiteSpline::new(
        &x.view(),
        &y.view(),
        Some(&d.view()),
        DerivativeSpec::Direct,
        ExtrapolateMode::Extrapolate,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for k in 0..40 {
        let t = -2.5 + 0.2 * f64::from(k);
        rep.check(
            "cubic polynomial data",
            "value",
            at(&sp, 0, t).unwrap_or(f64::NAN),
            cubic_poly(t),
            1e-13 * 30.0,
            format!("x={t}"),
        );
        rep.check(
            "cubic polynomial data",
            "d1",
            at(&sp, 1, t).unwrap_or(f64::NAN),
            cubic_poly_d1(t),
            1e-12 * 30.0,
            format!("x={t}"),
        );
        rep.check(
            "cubic polynomial data",
            "d3 (= -1.2)",
            at(&sp, 3, t).unwrap_or(f64::NAN),
            -1.2,
            1e-11,
            format!("x={t}"),
        );
        rep.check(
            "cubic polynomial data",
            "antiderivative",
            anti_at(&sp, t).unwrap_or(f64::NAN),
            cubic_poly_anti(t) - cubic_poly_anti(knots[0]),
            1e-12 * 30.0,
            format!("x={t}"),
        );
    }
    // quintic data from a degree 5 polynomial
    let yq = x.mapv(quintic_poly);
    let dq = x.mapv(quintic_poly_d1);
    let ddq = x.mapv(quintic_poly_d2);
    let spq = HermiteSpline::new_quintic(
        &x.view(),
        &yq.view(),
        &dq.view(),
        &ddq.view(),
        ExtrapolateMode::Extrapolate,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for k in 0..40 {
        let t = -2.5 + 0.2 * f64::from(k);
        rep.check(
            "quintic polynomial data",
            "value",
            at(&spq, 0, t).unwrap_or(f64::NAN),
            quintic_poly(t),
            1e-12 * 30.0,
            format!("x={t}"),
        );
        rep.check(
            "quintic polynomial data",
            "d2",
            at(&spq, 2, t).unwrap_or(f64::NAN),
            quintic_poly_d2(t),
            1e-11 * 30.0,
            format!("x={t}"),
        );
    }

    // scaling x by 2^a, y by 2^b: bit-exact (t = (x - x_i) / h does not change)
    let case_data = load(REFERENCE);
    for case in section(&case_data, "cubic", 7).iter().take(3) {
        let nm = name(case);
        let xs = floats(case, "x");
        let ys = floats(case, "y");
        let ds = floats(case, "dydx");
        let grid = floats(case, "grid");
        let base = cubic_spline(case, ExtrapolateMode::Extrapolate);
        for (a, b) in [(30, -20), (-45, 33), (0, 60), (-100, 100)] {
            let sx = 2.0_f64.powi(a);
            let sy = 2.0_f64.powi(b);
            let x2 = Array1::from_vec(xs.iter().map(|v| v * sx).collect::<Vec<_>>());
            let y2 = Array1::from_vec(ys.iter().map(|v| v * sy).collect::<Vec<_>>());
            let d2 = Array1::from_vec(ds.iter().map(|v| v * sy / sx).collect::<Vec<_>>());
            let sp2 = HermiteSpline::new(
                &x2.view(),
                &y2.view(),
                Some(&d2.view()),
                DerivativeSpec::Direct,
                ExtrapolateMode::Extrapolate,
            )
            .unwrap_or_else(|e| panic!("{nm}: {e}"));
            for &g in &grid {
                for nu in 0..=3usize {
                    let want = at(&base, nu, g).unwrap_or(f64::NAN) * sy / sx.powi(nu as i32);
                    let got = at(&sp2, nu, g * sx).unwrap_or(f64::NAN);
                    rep.property(
                        "power-of-two scaling",
                        "bit-exact derivatives",
                        got == want,
                        || format!("{nm} 2^{a}, 2^{b}, d{nu}, x={g:e}: {got:e} vs {want:e}"),
                    );
                }
            }
            let want = base.integrate(xs[0], xs[xs.len() - 1]).unwrap_or(f64::NAN) * sy * sx;
            let got = sp2
                .integrate(xs[0] * sx, xs[xs.len() - 1] * sx)
                .unwrap_or(f64::NAN);
            rep.property(
                "power-of-two scaling",
                "bit-exact integral",
                got == want,
                || format!("{nm} 2^{a}, 2^{b}: {got:e} vs {want:e}"),
            );
        }
        // interpolation property and C1 continuity across the knots
        let sp = &base;
        let n = xs.len();
        for i in 0..n {
            let got = at(sp, 0, xs[i]).unwrap_or(f64::NAN);
            let scale = max_abs(&ys);
            rep.check(
                "interpolation property",
                "s(x_i) = y_i",
                got,
                ys[i],
                if i + 1 < n {
                    0.0
                } else {
                    4.0 * f64::EPSILON * scale * 10.0
                },
                format!("{nm} knot {i}"),
            );
            if i > 0 && i + 1 < n {
                let h = xs[i] - xs[i - 1];
                let left = at(sp, 0, xs[i] - 1e-9 * h).unwrap_or(f64::NAN);
                rep.check(
                    "continuity",
                    "value across a knot",
                    left,
                    got,
                    1e-6 * 1e-3 * scale * 10.0,
                    format!("{nm} knot {i}"),
                );
                let dl = at(sp, 1, xs[i] - 1e-9 * h).unwrap_or(f64::NAN);
                let dr = at(sp, 1, xs[i]).unwrap_or(f64::NAN);
                rep.check(
                    "continuity",
                    "first derivative across a knot",
                    dl,
                    dr,
                    1e-6 * (1.0 + max_abs(&ds)) * 1e-2,
                    format!("{nm} knot {i}"),
                );
            }
        }
    }
    rep.print_and_assert("polynomial reproduction, scaling, continuity");
}

#[test]
fn invalid_input_is_an_error() {
    let x = array![0.0, 1.0, 2.0];
    let y = array![0.0, 1.0, 0.0];
    let d = array![1.0, 0.0, -1.0];
    let ok = |xv: &Array1<f64>,
              yv: &Array1<f64>,
              dv: Option<&Array1<f64>>,
              spec: DerivativeSpec<f64>| {
        HermiteSpline::new(
            &xv.view(),
            &yv.view(),
            dv.map(|a| a.view()).as_ref(),
            spec,
            ExtrapolateMode::Extrapolate,
        )
        .is_ok()
    };
    assert!(ok(&x, &y, Some(&d), DerivativeSpec::Direct));
    assert!(
        !ok(&array![0.0, 0.0, 2.0], &y, Some(&d), DerivativeSpec::Direct),
        "repeated x"
    );
    assert!(
        !ok(&array![0.0, 2.0, 1.0], &y, Some(&d), DerivativeSpec::Direct),
        "decreasing x"
    );
    assert!(
        !ok(
            &array![0.0, f64::NAN, 2.0],
            &y,
            Some(&d),
            DerivativeSpec::Direct
        ),
        "NaN in x"
    );
    assert!(
        !ok(
            &array![0.0, 1.0, f64::INFINITY],
            &y,
            Some(&d),
            DerivativeSpec::Direct
        ),
        "infinite x"
    );
    assert!(
        !ok(&x, &array![0.0, 1.0], Some(&d), DerivativeSpec::Direct),
        "length mismatch"
    );
    assert!(
        !ok(&x, &y, None, DerivativeSpec::Direct),
        "Direct without derivatives"
    );
    assert!(
        !ok(&x, &y, Some(&array![1.0, 0.0]), DerivativeSpec::Direct),
        "derivative length mismatch"
    );
    assert!(
        !ok(&x, &y, Some(&d), DerivativeSpec::Estimated),
        "derivatives supplied but ignored by Estimated"
    );
    assert!(
        !ok(&array![0.0], &array![1.0], None, DerivativeSpec::Estimated),
        "one point"
    );
    assert!(
        !ok(
            &x,
            &array![0.0, f64::NAN, 0.0],
            None,
            DerivativeSpec::Estimated
        ),
        "NaN in y"
    );
    assert!(
        !ok(&x, &y, None, DerivativeSpec::Fixed(3, 1.0)),
        "fixed index out of range"
    );
    assert!(
        !ok(&x, &array![0.0, 1.0, 0.5], None, DerivativeSpec::Periodic),
        "non periodic data"
    );
    assert!(ok(
        &x,
        &array![0.5, 1.0, 0.5],
        None,
        DerivativeSpec::Periodic
    ));
    // derivatives that overflow the scaled representation are reported
    assert!(
        !ok(
            &array![0.0, 1e300, 2e300],
            &y,
            Some(&array![1e300, 0.0, 1.0]),
            DerivativeSpec::Direct
        ),
        "derivative * span overflows"
    );
}
