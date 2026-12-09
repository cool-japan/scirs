//! Reference test of the bivariate splines against SciPy 1.17.0 (`scipy.interpolate`
//! `RectBivariateSpline`, `LSQBivariateSpline`, `SmoothBivariateSpline`; FITPACK `regrid`,
//! `surfit`, `bispev`, `parder`, `dblint`).
//!
//! The data files (`data/bivariate_reference.json`: interpolation and input validation;
//! `data/bivariate_smoothing_reference.json`: `RectBivariateSpline` with `s > 0`,
//! `LSQBivariateSpline`, `SmoothBivariateSpline`) are produced by
//! `scripts/reference_values/gen_interpolate_bivariate.py`.
//!
//! (a) `RectBivariateSpline::new(x, y, z, bbox, kx, ky, s)` (SciPy `RectBivariateSpline(x, y, z,
//!     bbox, kx, ky, s)`; `bbox: None` is SciPy's default `[x[0], x[-1], y[0], y[-1]]`, `s: None`
//!     is SciPy's default 0): knots, coefficients, residual, grid values (`evaluate(gx, gy,
//!     true)` = `spline(gx, gy)`), the interpolation property for `s = 0`, partial derivatives
//!     (`evaluate_derivative(.., dx, dy, true)` = `spline(sx, sy, dx=dx, dy=dy)`), pointwise
//!     values (`ev(px, py, dx, dy)` = `spline.ev(px, py, dx, dy)`), integrals
//!     (`integral(xa, xb, ya, yb)`), `partial_derivative(1, 1)` (knots, coefficients, values),
//!     and inputs SciPy rejects.  Derivatives with `dx >= kx` or `dy >= ky`, which SciPy
//!     refuses, are compared with an independent tensor-product evaluation
//!     (`BSpline(tx, I, kx)(x, nu=dx) @ C @ BSpline(ty, I, ky)(y, nu=dy).T`, source "tensor")
//!     or with the mathematical 0 above the degree (source "zero").
//! (b) `LSQBivariateSpline::new` (see its test).
//! (c) `SmoothBivariateSplineBuilder::new(x, y, z).with_weights(w).with_bbox(bbox)
//!     .with_degrees(kx, ky).with_smoothing(s).with_epsilon(eps).build()` (SciPy
//!     `SmoothBivariateSpline(x, y, z, w, bbox, kx, ky, s, eps)`; unset = SciPy's default):
//!     FITPACK's ier (`status()`), knots, coefficients, residual and values on a grid.
//!
//! Tolerances (stated, not fitted), with `scale = max |z|`:
//! * interpolation (`s = 0`): coefficients, values and the interpolation property
//!   `max(1e-12, 1e-14 cond) * scale`, where `cond` (stored in the table) is the product of the
//!   condition numbers of the two 1-D collocation matrices (a backward-stable solve of the
//!   tensor-product system loses at most a small multiple of `eps * cond`);
//! * derivatives `max(1e-10, 1e-12 cond) * max(scale, max |reference|)`, at least
//!   `1e-14 * abs_sum`, where `abs_sum` (stored per derivative order) is the largest
//!   `sum_ij |Bx_i^(dx)| |c_ij| |By_j^(dy)|` on the grid — the size of the terms that cancel in
//!   the value (it reaches 1e6 for the order-(5, 5) derivative of a quintic);
//! * integrals `1e-10 * scale * area of the box`;
//! * knots `1e-13 * (1 + |t|)` (they are data points, midpoints of data points or bbox ends);
//! * smoothing (`s > 0`): the same arithmetic as FITPACK is executed, but the smoothing
//!   parameter `p` is found by an iteration that stops on `|fp - s| < 0.001 s`, so rounding
//!   differences are amplified by that iteration: coefficients, values and the residual are
//!   compared with `1e-9 * scale` (residual: `1e-9 * max(s, fp)`).
//!
//! Outside the box FITPACK evaluates at the nearest boundary point (`bispev` / `parder` clamp
//! the arguments); the tables include such points.

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::{
    BivariateInterpolator, LSQBivariateSpline, RectBivariateSpline, SmoothBivariateSplineBuilder,
};
use serde_json::Value;
use std::collections::BTreeMap;

const RECT: &str = include_str!("data/bivariate_reference.json");
const SMOOTHING: &str = include_str!("data/bivariate_smoothing_reference.json");

const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
const TOL_INTEGRAL: f64 = 1e-10;
const TOL_KNOT: f64 = 1e-13;
const TOL_SMOOTH: f64 = 1e-9;
const MIN_RECT: usize = 24;
const MIN_RECT_ERRORS: usize = 10;
const MIN_LSQ: usize = 10;
const MIN_RECT_SMOOTHING: usize = 12;
const MIN_RECT_DEFECT: usize = 2;
const MIN_SMOOTH: usize = 10;

#[test]
fn rect_bivariate_spline_matches_scipy() {
    let data: Value = serde_json::from_str(RECT).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let smoothing: Value =
        serde_json::from_str(SMOOTHING).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();

    let cases = section(&data, "rect", MIN_RECT)
        .iter()
        .chain(section(&smoothing, "rect_smoothing", MIN_RECT_SMOOTHING).iter());
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let kx = uint(case, "kx");
        let ky = uint(case, "ky");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let zf = floats(case, "z");
        let z = Array2::from_shape_vec((x.len(), y.len()), zf.clone())
            .unwrap_or_else(|e| panic!("{name}: z shape: {e}"));
        let s = float(case, "s");
        let bbox = opt_box(case, "bbox");
        let scale = max_abs(&zf).max(1e-300);
        let cond = float(case, "cond");
        let smoothing = s > 0.0;
        let (tol_v, tol_d_factor) = if smoothing {
            (TOL_SMOOTH * scale, TOL_SMOOTH)
        } else {
            (
                TOL_VALUE.max(1e-14 * cond) * scale,
                TOL_DERIV.max(1e-12 * cond),
            )
        };
        let route = if smoothing {
            format!("RectBivariateSpline s>0 kx={kx} ky={ky}")
        } else {
            format!("RectBivariateSpline s=0 kx={kx} ky={ky}")
        };
        let s_arg = if s == 0.0 { None } else { Some(s) };

        let spline =
            match RectBivariateSpline::new(&x.view(), &y.view(), &z.view(), bbox, kx, ky, s_arg) {
                Ok(sp) => sp,
                Err(e) => {
                    rep.fail(format!("{name}: RectBivariateSpline::new failed: {e}"));
                    continue;
                }
            };

        // knots and coefficients
        let (tx, ty) = spline.get_spline().get_knots();
        compare_knots(
            &mut rep,
            &route,
            &name,
            "tx",
            tx.as_slice().unwrap_or(&[]),
            &floats(case, "tx"),
        );
        compare_knots(
            &mut rep,
            &route,
            &name,
            "ty",
            ty.as_slice().unwrap_or(&[]),
            &floats(case, "ty"),
        );
        let c_ref = floats(case, "c");
        let c_got = spline.get_spline().get_coeffs();
        if c_got.len() != c_ref.len() {
            rep.fail(format!(
                "{name}: {} coefficients, SciPy has {}",
                c_got.len(),
                c_ref.len()
            ));
        }
        for (i, (&g, &w)) in c_got.iter().zip(c_ref.iter()).enumerate() {
            rep.check(
                &route,
                "coefficients",
                g,
                w,
                tol_v.max(TOL_VALUE * max_abs(&c_ref)),
                format!("{name} c[{i}]"),
            );
        }
        let fp_ref = float(case, "fp");
        match spline.get_spline().get_residual() {
            Some(fp) => rep.check(
                &route,
                "residual fp",
                fp,
                fp_ref,
                if smoothing {
                    TOL_SMOOTH * s.max(fp_ref)
                } else {
                    0.0
                },
                name.clone(),
            ),
            None => rep.fail(format!("{name}: get_residual() is None")),
        }

        // values on the grid gx x gy (includes edges, corners, outside points)
        let gx = Array1::from_vec(floats(case, "gx"));
        let gy = Array1::from_vec(floats(case, "gy"));
        let want = floats(case, "value");
        match spline.evaluate(&gx.view(), &gy.view(), true) {
            Ok(v) => {
                for i in 0..gx.len() {
                    for j in 0..gy.len() {
                        let w = want[i * gy.len() + j];
                        rep.check(
                            &route,
                            &format!("grid value{}", where_is(gx[i], gy[j], &x, &y, bbox)),
                            v[[i, j]],
                            w,
                            tol_v,
                            format!("{name} ({:e}, {:e})", gx[i], gy[j]),
                        );
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: evaluate(grid): {e}")),
        }

        // interpolation property
        if !smoothing {
            match spline.evaluate(&x.view(), &y.view(), true) {
                Ok(v) => {
                    for i in 0..x.len() {
                        for j in 0..y.len() {
                            rep.check(
                                &route,
                                "interpolation property s(x_i, y_j) = z_ij",
                                v[[i, j]],
                                z[[i, j]],
                                tol_v,
                                format!("{name} node ({i}, {j})"),
                            );
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: evaluate at the data: {e}")),
            }
        }

        // derivatives on sx x sy
        let sx = Array1::from_vec(floats(case, "sx"));
        let sy = Array1::from_vec(floats(case, "sy"));
        for d in case["derivs"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: derivs"))
        {
            let dx = uint(d, "dx");
            let dy = uint(d, "dy");
            let source = d["source"].as_str().unwrap_or("?");
            let want_d: Vec<f64> = if source == "zero" {
                vec![0.0; sx.len() * sy.len()]
            } else {
                floats(d, "value")
            };
            // rounding of a derivative value is bounded by a small multiple of eps times the
            // magnitude of the cancelling terms (`abs_sum`, stored by the generator)
            let tol = (tol_d_factor * scale.max(max_abs(&want_d))).max(1e-14 * float(d, "abs_sum"));
            let quantity = format!("d({dx},{dy}) [{source}]");
            match spline.evaluate_derivative(&sx.view(), &sy.view(), dx, dy, true) {
                Ok(v) => {
                    for i in 0..sx.len() {
                        for j in 0..sy.len() {
                            rep.check(
                                &route,
                                &quantity,
                                v[[i, j]],
                                want_d[i * sy.len() + j],
                                tol,
                                format!("{name} ({:e}, {:e})", sx[i], sy[j]),
                            );
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: evaluate_derivative({dx}, {dy}): {e}")),
            }
        }

        // pointwise (unsorted) evaluation
        let px = Array1::from_vec(floats(case, "px"));
        let py = Array1::from_vec(floats(case, "py"));
        for (key, dx, dy) in [("ev", 0usize, 0usize), ("ev11", 1, 1)] {
            let want_p = floats(case, key);
            let tol = if dx == 0 {
                tol_v
            } else {
                tol_d_factor * scale.max(max_abs(&want_p))
            };
            match spline.ev(&px.view(), &py.view(), dx, dy) {
                Ok(v) => {
                    for i in 0..px.len() {
                        rep.check(
                            &route,
                            &format!(
                                "ev(dx={dx}, dy={dy}){}",
                                where_is(px[i], py[i], &x, &y, bbox)
                            ),
                            v[i],
                            want_p[i],
                            tol,
                            format!("{name} ({:e}, {:e})", px[i], py[i]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{name}: ev(dx={dx}, dy={dy}): {e}")),
            }
        }

        // integrals
        let (xb, xe, yb, ye) = match bbox {
            Some(b) => (b[0], b[1], b[2], b[3]),
            None => (x[0], x[x.len() - 1], y[0], y[y.len() - 1]),
        };
        let area = (xe - xb) * (ye - yb);
        for item in case["integrals"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: integrals"))
        {
            let a = num(&item[0]);
            let b = num(&item[1]);
            let c = num(&item[2]);
            let d = num(&item[3]);
            let w = num(&item[4]);
            let tol = (if smoothing { TOL_SMOOTH } else { TOL_INTEGRAL }) * scale * area;
            match spline.integral(a, b, c, d) {
                Ok(v) => rep.check(
                    &route,
                    "integral",
                    v,
                    w,
                    tol,
                    format!("{name} [{a:e}, {b:e}] x [{c:e}, {d:e}]"),
                ),
                Err(e) => rep.fail(format!(
                    "{name}: integral [{a:e}, {b:e}] x [{c:e}, {d:e}]: {e}"
                )),
            }
        }

        // partial_derivative(1, 1): knots and coefficients of SciPy's derived spline, and its
        // values against the (1, 1) derivative on sx x sy
        if let Some(pd_ref) = case.get("pd11") {
            match spline.partial_derivative(1, 1) {
                Ok(pd) => {
                    let (ptx, pty) = pd.get_knots();
                    compare_knots(
                        &mut rep,
                        &route,
                        &name,
                        "partial_derivative(1,1) tx",
                        ptx.as_slice().unwrap_or(&[]),
                        &floats(pd_ref, "tx"),
                    );
                    compare_knots(
                        &mut rep,
                        &route,
                        &name,
                        "partial_derivative(1,1) ty",
                        pty.as_slice().unwrap_or(&[]),
                        &floats(pd_ref, "ty"),
                    );
                    let pc = floats(pd_ref, "c");
                    let got = pd.get_coeffs();
                    if got.len() != pc.len() {
                        rep.fail(format!(
                            "{name}: partial_derivative(1,1) has {} coefficients, SciPy {}",
                            got.len(),
                            pc.len()
                        ));
                    }
                    let tol = tol_d_factor * scale.max(max_abs(&pc));
                    for (i, (&g, &w)) in got.iter().zip(pc.iter()).enumerate() {
                        rep.check(
                            &route,
                            "partial_derivative(1,1) coefficients",
                            g,
                            w,
                            tol,
                            format!("{name} c[{i}]"),
                        );
                    }
                    let d11 = case["derivs"]
                        .as_array()
                        .and_then(|ds| ds.iter().find(|d| uint(d, "dx") == 1 && uint(d, "dy") == 1))
                        .unwrap_or_else(|| panic!("{name}: no (1,1) derivative"));
                    let want_d = floats(d11, "value");
                    match pd.evaluate(&sx.view(), &sy.view(), true) {
                        Ok(v) => {
                            for i in 0..sx.len() {
                                for j in 0..sy.len() {
                                    rep.check(
                                        &route,
                                        "partial_derivative(1,1) values",
                                        v[[i, j]],
                                        want_d[i * sy.len() + j],
                                        tol_d_factor * scale.max(max_abs(&want_d)),
                                        format!("{name} ({:e}, {:e})", sx[i], sy[j]),
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            rep.fail(format!("{name}: partial_derivative(1,1).evaluate: {e}"))
                        }
                    }
                }
                Err(e) => rep.fail(format!("{name}: partial_derivative(1, 1): {e}")),
            }
        }
    }
    rep.print_and_assert("RectBivariateSpline vs SciPy RectBivariateSpline");
}

/// SciPy's `fpregr` (odd kx, `onlyxknots` branch) returns a spline with a non-monotone y-knot
/// vector for these inputs (the generator asserts it; the crate-internal unit test
/// `bivariate::tests::regrid_port_reproduces_scipy_defect` checks that the port computes the
/// same knots, coefficients and residual).  `RectBivariateSpline::new` must report an error
/// instead of returning that invalid spline.
#[test]
fn rect_bivariate_spline_reports_scipys_invalid_knots_as_error() {
    let data: Value = serde_json::from_str(SMOOTHING).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "rect_scipy_defect", MIN_RECT_DEFECT) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let z = Array2::from_shape_vec((x.len(), y.len()), floats(case, "z"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let ty = floats(case, "ty");
        let sorted = ty.windows(2).all(|w| w[1] >= w[0]);
        if sorted || case["scipy_knots_valid"].as_bool() != Some(false) {
            rep.fail(format!(
                "{name}: the table does not hold SciPy's defective knots"
            ));
        }
        let r = RectBivariateSpline::new(
            &x.view(),
            &y.view(),
            &z.view(),
            None,
            uint(case, "kx"),
            uint(case, "ky"),
            Some(float(case, "s")),
        );
        let is_err = if r.is_err() { 0.0 } else { 1.0 };
        rep.check(
            "RectBivariateSpline::new",
            "error where SciPy returns unsorted knots",
            is_err,
            0.0,
            0.0,
            format!(
                "{name}: got {:?}",
                r.as_ref().map(|sp| sp.get_knots().1.to_vec())
            ),
        );
    }
    rep.print_and_assert("RectBivariateSpline on SciPy's defective onlyxknots branch");
}

/// Inputs that SciPy rejects (`ValueError`) must be errors; inputs it accepts must build.
#[test]
fn rect_bivariate_spline_rejects_what_scipy_rejects() {
    let data: Value = serde_json::from_str(RECT).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "rect_errors", MIN_RECT_ERRORS) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let shape: Vec<usize> = case["z_shape"]
            .as_array()
            .unwrap_or_else(|| panic!("z_shape"))
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let z = Array2::from_shape_vec((shape[0], shape[1]), floats(case, "z"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let kx = uint(case, "kx");
        let ky = uint(case, "ky");
        let s = float(case, "s");
        let raises = case["raises"].as_bool().unwrap_or(false);
        let r = RectBivariateSpline::new(
            &x.view(),
            &y.view(),
            &z.view(),
            opt_box(case, "bbox"),
            kx,
            ky,
            Some(s),
        );
        let agrees = if r.is_err() == raises { 0.0 } else { 1.0 };
        rep.check(
            "RectBivariateSpline::new",
            "accepts / rejects like SciPy",
            agrees,
            0.0,
            0.0,
            format!(
                "{name}: SciPy raises = {raises}, got {:?}",
                r.as_ref().err()
            ),
        );
    }
    rep.print_and_assert("RectBivariateSpline input validation");
}

#[test]
fn smooth_bivariate_spline_matches_scipy() {
    let data: Value = serde_json::from_str(SMOOTHING).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "smooth", MIN_SMOOTH) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let kx = uint(case, "kx");
        let ky = uint(case, "ky");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let z = Array1::from_vec(floats(case, "z"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let scale = max_abs(z.as_slice().unwrap_or(&[])).max(1e-300);
        let route = format!("SmoothBivariateSpline kx={kx} ky={ky}");
        let (xv, yv, zv) = (x.view(), y.view(), z.view());
        let wv = w.as_ref().map(|a| a.view());
        let mut builder = SmoothBivariateSplineBuilder::new(&xv, &yv, &zv).with_degrees(kx, ky);
        if let Some(wv) = wv.as_ref() {
            builder = builder.with_weights(wv);
        }
        if let Some(b) = opt_box(case, "bbox") {
            builder = builder.with_bbox(b);
        }
        if !case["s"].is_null() {
            builder = builder.with_smoothing(float(case, "s"));
        }
        if !case["eps"].is_null() {
            builder = builder.with_epsilon(float(case, "eps"));
        }
        let spline = match builder.build() {
            Ok(sp) => sp,
            Err(e) => {
                rep.fail(format!("{name}: build failed: {e}"));
                continue;
            }
        };
        let ier = case["ier"]
            .as_i64()
            .unwrap_or_else(|| panic!("{name}: ier")) as i32;
        let got_ier = spline.status().fitpack_ier();
        rep.check(
            &route,
            "FITPACK ier (status)",
            f64::from(got_ier),
            f64::from(ier),
            0.0,
            format!("{name}: status {:?}", spline.status()),
        );
        let warned = case["warned"].as_bool().unwrap_or(false);
        if spline.status().is_warning() != warned {
            rep.fail(format!(
                "{name}: status {:?}: is_warning() = {}, SciPy warned = {warned}",
                spline.status(),
                spline.status().is_warning()
            ));
        }
        let (tx, ty) = spline.get_spline().get_knots();
        let width = (max_abs(&floats(case, "tx")) + 1.0).max(1.0);
        compare_knots_tol(
            &mut rep,
            &route,
            &name,
            "tx",
            tx.as_slice().unwrap_or(&[]),
            &floats(case, "tx"),
            TOL_SMOOTH * width,
        );
        compare_knots_tol(
            &mut rep,
            &route,
            &name,
            "ty",
            ty.as_slice().unwrap_or(&[]),
            &floats(case, "ty"),
            TOL_SMOOTH * width,
        );
        let c_ref = floats(case, "c");
        let c_got = spline.get_spline().get_coeffs();
        if c_got.len() != c_ref.len() {
            rep.fail(format!(
                "{name}: {} coefficients, SciPy has {}",
                c_got.len(),
                c_ref.len()
            ));
        } else {
            for (i, (&g, &wc)) in c_got.iter().zip(c_ref.iter()).enumerate() {
                rep.check(
                    &route,
                    "coefficients",
                    g,
                    wc,
                    TOL_SMOOTH * scale.max(max_abs(&c_ref)),
                    format!("{name} c[{i}]"),
                );
            }
        }
        let fp_ref = float(case, "fp");
        match spline.get_spline().get_residual() {
            Some(fp) => rep.check(
                &route,
                "residual fp",
                fp,
                fp_ref,
                TOL_SMOOTH * fp_ref.abs().max(scale * scale * 1e-6),
                name.clone(),
            ),
            None => rep.fail(format!("{name}: get_residual() is None")),
        }
        let gx = Array1::from_vec(floats(case, "gx"));
        let gy = Array1::from_vec(floats(case, "gy"));
        let want = floats(case, "value");
        match spline.evaluate(&gx.view(), &gy.view(), true) {
            Ok(v) => {
                for i in 0..gx.len() {
                    for j in 0..gy.len() {
                        rep.check(
                            &route,
                            "grid value",
                            v[[i, j]],
                            want[i * gy.len() + j],
                            TOL_SMOOTH * scale,
                            format!("{name} ({:e}, {:e})", gx[i], gy[j]),
                        );
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: evaluate: {e}")),
        }
    }
    rep.print_and_assert("SmoothBivariateSpline vs SciPy SmoothBivariateSpline");
}

/// (b) `LSQBivariateSpline::new(x, y, z, tx, ty, w, bbox, kx, ky, eps)` (SciPy
/// `LSQBivariateSpline(x, y, z, tx, ty, w, bbox, kx, ky, eps)`; `tx`, `ty` are the interior
/// knots; the box is always passed, see the generator) against SciPy: knots, coefficients,
/// residual, FITPACK's ier (`status()`) and values on a grid.  Full-rank systems: coefficients
/// and values `max(1e-12, 1e-14 cond) * scale` (`cond` of the weighted observation matrix,
/// stored).  Rank-deficient systems (`cond` = inf): the minimum-norm solution of the truncated
/// system computed by the same Givens sequence; the truncation decisions are discrete and
/// identical, the solve has no conditioning bound, so `TOL_SMOOTH * scale` is used.
#[test]
fn lsq_bivariate_spline_matches_scipy() {
    let data: Value = serde_json::from_str(SMOOTHING).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let mut rep = Report::default();
    for case in section(&data, "lsq", MIN_LSQ) {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let kx = uint(case, "kx");
        let ky = uint(case, "ky");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let z = Array1::from_vec(floats(case, "z"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let txi = Array1::from_vec(floats(case, "tx_interior"));
        let tyi = Array1::from_vec(floats(case, "ty_interior"));
        let eps = if case["eps"].is_null() {
            None
        } else {
            Some(float(case, "eps"))
        };
        let scale = max_abs(z.as_slice().unwrap_or(&[])).max(1e-300);
        let cond = float(case, "cond");
        let tol = if cond.is_finite() {
            TOL_VALUE.max(1e-14 * cond) * scale
        } else {
            TOL_SMOOTH * scale
        };
        let route = format!(
            "LSQBivariateSpline kx={kx} ky={ky}{}",
            if cond.is_finite() {
                ""
            } else {
                " (rank deficient)"
            }
        );
        let wv = w.as_ref().map(|a| a.view());
        let spline = match LSQBivariateSpline::new(
            &x.view(),
            &y.view(),
            &z.view(),
            &txi.view(),
            &tyi.view(),
            wv.as_ref(),
            opt_box(case, "bbox"),
            kx,
            ky,
            eps,
        ) {
            Ok(sp) => sp,
            Err(e) => {
                rep.fail(format!("{name}: LSQBivariateSpline::new failed: {e}"));
                continue;
            }
        };
        let ier = case["ier"]
            .as_i64()
            .unwrap_or_else(|| panic!("{name}: ier")) as i32;
        rep.check(
            &route,
            "FITPACK ier (status)",
            f64::from(spline.status().fitpack_ier()),
            f64::from(ier),
            0.0,
            format!("{name}: {:?}", spline.status()),
        );
        let warned = case["warned"].as_bool().unwrap_or(false);
        if spline.status().is_warning() != warned {
            rep.fail(format!(
                "{name}: status {:?}: is_warning() = {}, SciPy warned = {warned}",
                spline.status(),
                spline.status().is_warning()
            ));
        }
        let (tx, ty) = spline.get_knots();
        compare_knots(
            &mut rep,
            &route,
            &name,
            "tx",
            tx.as_slice().unwrap_or(&[]),
            &floats(case, "tx"),
        );
        compare_knots(
            &mut rep,
            &route,
            &name,
            "ty",
            ty.as_slice().unwrap_or(&[]),
            &floats(case, "ty"),
        );
        let c_ref = floats(case, "c");
        let c_got = spline.get_coeffs();
        if c_got.len() != c_ref.len() {
            rep.fail(format!(
                "{name}: {} coefficients, SciPy has {}",
                c_got.len(),
                c_ref.len()
            ));
        }
        for (i, (&g, &wc)) in c_got.iter().zip(c_ref.iter()).enumerate() {
            rep.check(
                &route,
                "coefficients",
                g,
                wc,
                tol.max(TOL_VALUE * max_abs(&c_ref)),
                format!("{name} c[{i}]"),
            );
        }
        let fp_ref = float(case, "fp");
        match spline.get_residual() {
            Some(fp) => rep.check(
                &route,
                "residual fp",
                fp,
                fp_ref,
                TOL_SMOOTH * fp_ref.abs().max(scale * scale * 1e-6),
                name.clone(),
            ),
            None => rep.fail(format!("{name}: get_residual() is None")),
        }
        let gx = Array1::from_vec(floats(case, "gx"));
        let gy = Array1::from_vec(floats(case, "gy"));
        let want = floats(case, "value");
        match spline.evaluate(&gx.view(), &gy.view(), true) {
            Ok(v) => {
                for i in 0..gx.len() {
                    for j in 0..gy.len() {
                        rep.check(
                            &route,
                            "grid value",
                            v[[i, j]],
                            want[i * gy.len() + j],
                            tol,
                            format!("{name} ({:e}, {:e})", gx[i], gy[j]),
                        );
                    }
                }
            }
            Err(e) => rep.fail(format!("{name}: evaluate: {e}")),
        }
    }
    rep.print_and_assert("LSQBivariateSpline vs SciPy LSQBivariateSpline");
}

#[test]
fn reference_files_have_every_section() {
    let data: Value = serde_json::from_str(RECT).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "rect", MIN_RECT);
    let _ = section(&data, "rect_errors", MIN_RECT_ERRORS);
    let data: Value = serde_json::from_str(SMOOTHING).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    let _ = section(&data, "lsq", MIN_LSQ);
    let _ = section(&data, "smooth", MIN_SMOOTH);
    let _ = section(&data, "rect_smoothing", MIN_RECT_SMOOTHING);
    let _ = section(&data, "rect_scipy_defect", MIN_RECT_DEFECT);
}

#[test]
#[should_panic(expected = "lacks the section")]
fn missing_section_is_a_failure() {
    let data: Value = serde_json::json!({ "rect": [] });
    let _ = section(&data, "smooth", MIN_SMOOTH);
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Classifies a query point for the bucket name: inside the box, on its boundary, outside.
fn where_is(
    px: f64,
    py: f64,
    x: &Array1<f64>,
    y: &Array1<f64>,
    bbox: Option<[f64; 4]>,
) -> &'static str {
    let (xb, xe, yb, ye) = match bbox {
        Some(b) => (b[0], b[1], b[2], b[3]),
        None => (x[0], x[x.len() - 1], y[0], y[y.len() - 1]),
    };
    if px < xb || px > xe || py < yb || py > ye {
        " (outside the box)"
    } else if (px == xb || px == xe) && (py == yb || py == ye) {
        " (corner)"
    } else if px == xe || py == ye {
        " (right / top edge)"
    } else if px == xb || py == yb {
        " (left / bottom edge)"
    } else {
        ""
    }
}

fn compare_knots(
    rep: &mut Report,
    route: &str,
    name: &str,
    which: &str,
    got: &[f64],
    want: &[f64],
) {
    if got.len() != want.len() {
        rep.fail(format!(
            "{name}: {} knots {which}, SciPy has {}",
            got.len(),
            want.len()
        ));
    }
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        rep.check(
            route,
            &format!("knots {which}"),
            g,
            w,
            TOL_KNOT * (1.0 + w.abs()),
            format!("{name} {which}[{i}]"),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_knots_tol(
    rep: &mut Report,
    route: &str,
    name: &str,
    which: &str,
    got: &[f64],
    want: &[f64],
    tol: f64,
) {
    if got.len() != want.len() {
        rep.fail(format!(
            "{name}: {} knots {which}, SciPy has {}",
            got.len(),
            want.len()
        ));
    }
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        rep.check(
            route,
            &format!("knots {which}"),
            g,
            w,
            tol,
            format!("{name} {which}[{i}]"),
        );
    }
}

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

fn opt_floats(v: &Value, key: &str) -> Option<Vec<f64>> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(_) => Some(floats(v, key)),
    }
}

fn opt_box(v: &Value, key: &str) -> Option<[f64; 4]> {
    opt_floats(v, key).map(|b| [b[0], b[1], b[2], b[3]])
}

fn float(v: &Value, key: &str) -> f64 {
    num(v.get(key).unwrap_or_else(|| panic!("missing number {key}")))
}

fn uint(v: &Value, key: &str) -> usize {
    v.get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("missing integer {key}")) as usize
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
            "{:<72} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<72} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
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
