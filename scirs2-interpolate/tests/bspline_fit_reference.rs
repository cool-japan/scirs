//! Reference test of B-spline fitting against SciPy 1.17.0
//! (`scipy.interpolate.make_lsq_spline`, `scipy.interpolate.make_smoothing_spline`).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_bspline_fit.py`.
//!
//! (a) `bspline::make_lsq_bspline(x, y, t, k, w, mode)` against `make_lsq_spline(x, y, t, k, w)`
//!     (method "qr"; the same full knot vector `t`; the weights multiply the residuals in both).
//!     The coefficients are compared with SciPy's and with the exact solution of the weighted
//!     least-squares problem (mpmath).  Tolerance (stated, not fitted): the error of a backward
//!     stable solver is bounded by `m u (kappa + kappa^2 rho) |c|` with the unit roundoff `u`, the
//!     2-norm condition number `kappa` of the weighted design matrix and `rho = |r| / (|A| |c|)`
//!     (both recorded in the table), with a floor of 1e-12 |c|; the bound is doubled when
//!     comparing with SciPy (two solvers).  Data in the spline space must give the generating
//!     coefficients back.  Rejections: every input SciPy refuses (or answers with non-finite /
//!     arbitrary coefficients) must be an `Err`; unusual inputs SciPy accepts must give its answer.
//! (b) `bspline_modules::factory::make_smoothing_spline(x, y, w, lam, mode)` and
//!     `make_smoothing_bspline(x, y, 3, lam, mode)` against `make_smoothing_spline(x, y, w, lam)`:
//!     knot vector, the `n + 2` coefficients, values and first / second derivative on a grid in
//!     and outside the data range; and independent of SciPy the values at the data points against
//!     a dense mpmath solve of the Reinsch system.  With `lam = None`: the GCV choice
//!     (`gcv_smoothing_lambda`) against SciPy's, and the spline against SciPy's.
//! (c) `make_auto_bspline`: the documented knot rule against its independent Python
//!     implementation, the fit against `make_lsq_spline` on those knots, plus properties.
//! (d) `MultiscaleBSpline` properties (see `multiscale_levels_are_valid_least_squares_fits`).
//!
//! Values: 1e-12 * scale; derivatives: 1e-10 * max(scale, max |SciPy derivative|).

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_interpolate::bspline::{gcv_smoothing_lambda, make_smoothing_spline};
use scirs2_interpolate::bspline::{
    make_auto_bspline, make_lsq_bspline, make_smoothing_bspline, BSpline, ExtrapolateMode,
};
use scirs2_interpolate::{make_adaptive_bspline, ExtrapolateMode as MultiMode, MultiscaleBSpline};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/bspline_fit_reference.json");
const UNIT_ROUNDOFF: f64 = 1.110_223_024_625_156_5e-16;
const TOL_VALUE: f64 = 1e-12;
const TOL_DERIV: f64 = 1e-10;
/// absolute tolerance on the GCV parameter: SciPy's bounded minimiser stops at `xatol = 1e-5`,
/// both searches end within that distance of the same local minimum
const TOL_LAMBDA: f64 = 2e-5;

fn data() -> Value {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    data
}

fn opt_floats(v: &Value, key: &str) -> Option<Vec<f64>> {
    match v.get(key) {
        Some(Value::Array(_)) => Some(floats(v, key)),
        _ => None,
    }
}

#[test]
fn lsq_matches_scipy_and_exact_solution() {
    let data = data();
    let mut rep = Report::default();
    let mut worst_condition = 0.0_f64;
    for case in section(&data, "lsq", 50) {
        let name = case["name"].as_str().unwrap_or("?");
        let k = case["k"].as_u64().unwrap_or(0) as usize;
        let m = case["m"].as_u64().unwrap_or(0) as f64;
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let t = Array1::from_vec(floats(case, "t"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let scipy_c = floats(case, "scipy_c");
        let exact_c: Vec<f64> = case["exact_c"]
            .as_array()
            .unwrap_or_else(|| panic!("exact_c"))
            .iter()
            .map(num)
            .collect();
        let kappa = float(case, "kappa");
        let rho = float(case, "rho");
        worst_condition = worst_condition.max(kappa);
        let scale = max_abs(&exact_c);
        let bound = (TOL_VALUE).max(m * UNIT_ROUNDOFF * (kappa + kappa * kappa * rho)) * scale;
        let tag = case["tag"].as_str().unwrap_or("");
        let route = format!("make_lsq_bspline [{tag}]");

        let spline = match make_lsq_bspline(
            &x.view(),
            &y.view(),
            &t.view(),
            k,
            w.as_ref().map(|a| a.view()).as_ref(),
            ExtrapolateMode::Extrapolate,
        ) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: make_lsq_bspline failed: {e}"));
                continue;
            }
        };
        let c = spline.coefficients();
        if c.len() != exact_c.len() || spline.degree() != k || spline.knot_vector().len() != t.len()
        {
            rep.fail(format!(
                "{name}: wrong number of coefficients / degree / knots"
            ));
            continue;
        }
        for (j, &cj) in c.iter().enumerate() {
            let loc = format!("{name} c[{j}] (kappa={kappa:.2e}, rho={rho:.2e})");
            rep.check(
                &route,
                "coefficient vs SciPy",
                cj,
                scipy_c[j],
                2.0 * bound,
                loc.clone(),
            );
            rep.check(&route, "coefficient vs exact", cj, exact_c[j], bound, loc);
        }
        if let Some(gen) = opt_floats(case, "generating_c") {
            for (j, &cj) in c.iter().enumerate() {
                rep.check(
                    &route,
                    "coefficient vs generating (exact data)",
                    cj,
                    gen[j],
                    bound.max(1e-12 * max_abs(&gen)),
                    format!("{name} c[{j}]"),
                );
            }
        }
        // the fit evaluates inside the base interval: the data points are reproduced to the
        // (bounded) coefficient error times the basis partition of unity
        for i in 0..x.len() {
            let want: f64 = {
                // exact-solution spline value at x_i from the exact coefficients
                match BSpline::new(
                    &t.view(),
                    &Array1::from_vec(exact_c.clone()).view(),
                    k,
                    ExtrapolateMode::Extrapolate,
                ) {
                    Ok(e) => e.evaluate(x[i]).unwrap_or(f64::NAN),
                    Err(_) => f64::NAN,
                }
            };
            let got = spline.evaluate(x[i]).unwrap_or(f64::NAN);
            rep.check(
                &route,
                "fitted value at data vs exact",
                got,
                want,
                bound,
                format!("{name} x[{i}]"),
            );
        }
    }
    println!(
        "largest condition number of a weighted design matrix in the table: {worst_condition:.3e}"
    );
    assert!(
        worst_condition > 1e4,
        "the table must contain ill-conditioned fits (largest kappa {worst_condition:.2e})"
    );
    rep.print_and_assert("make_lsq_bspline vs make_lsq_spline");
}

#[test]
fn lsq_rejects_what_scipy_rejects() {
    let data = data();
    let mut rep = Report::default();
    let mut errors = 0usize;
    let mut accepted = 0usize;
    for case in section(&data, "lsq_invalid", 20) {
        let name = case["name"].as_str().unwrap_or("?");
        let k = case["k"].as_u64().unwrap_or(0) as usize;
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let t = Array1::from_vec(floats(case, "t"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let result = make_lsq_bspline(
            &x.view(),
            &y.view(),
            &t.view(),
            k,
            w.as_ref().map(|a| a.view()).as_ref(),
            ExtrapolateMode::Extrapolate,
        );
        let expected = case["expected"].as_str().unwrap_or("?");
        let scipy = case["scipy"].as_str().unwrap_or("?");
        match (expected, result) {
            ("error", Err(_)) => errors += 1,
            ("error", Ok(s)) => rep.fail(format!(
                "{name}: SciPy {scipy} but make_lsq_bspline returned Ok with c = {:?}",
                s.coefficients()
            )),
            ("ok", Ok(s)) => {
                accepted += 1;
                let scipy_c = floats(case, "scipy_c");
                let scale = max_abs(&scipy_c).max(1e-300);
                for (j, &cj) in s.coefficients().iter().enumerate() {
                    // these small problems are well conditioned (kappa < 1e3): 1e-9 relative
                    rep.check(
                        "make_lsq_bspline (unusual accepted input)",
                        "coefficient vs SciPy",
                        cj,
                        scipy_c[j],
                        1e-9 * scale,
                        format!("{name} c[{j}]"),
                    );
                }
            }
            ("ok", Err(e)) => rep.fail(format!(
                "{name}: SciPy accepts it but make_lsq_bspline: {e}"
            )),
            _ => rep.fail(format!("{name}: bad table row")),
        }
    }
    println!("{errors} rejections checked, {accepted} accepted inputs compared");
    assert!(errors >= 15 && accepted >= 5);
    rep.print_and_assert("make_lsq_bspline input validation");
}

#[test]
fn lsq_weights_multiply_residuals_and_scale_invariance() {
    // weights: w = 2 everywhere leaves the minimiser unchanged; a weight vector scaled by any
    // factor too; scaling x, t by 2^p and y by 2^q scales the coefficients by 2^q
    let n = 40usize;
    let x: Array1<f64> = (0..n)
        .map(|i| 0.3 + 1.7 * (i as f64) / (n as f64 - 1.0))
        .collect();
    let y: Array1<f64> = x.mapv(|v| (2.1 * v).sin() + 0.1 * (13.0 * v).cos());
    let t = Array1::from_vec(vec![0.3, 0.3, 0.3, 0.3, 0.8, 1.1, 1.5, 2.0, 2.0, 2.0, 2.0]);
    let base = make_lsq_bspline(
        &x.view(),
        &y.view(),
        &t.view(),
        3,
        None,
        ExtrapolateMode::Extrapolate,
    )
    .expect("fit");
    let two = Array1::from_elem(n, 2.0);
    let weighted = make_lsq_bspline(
        &x.view(),
        &y.view(),
        &t.view(),
        3,
        Some(&two.view()),
        ExtrapolateMode::Extrapolate,
    )
    .expect("weighted fit");
    let mut worst = 0.0_f64;
    for (a, b) in base
        .coefficients()
        .iter()
        .zip(weighted.coefficients().iter())
    {
        worst = worst.max((a - b).abs());
    }
    println!("constant weights: worst coefficient change {worst:e}");
    assert!(
        worst < 1e-13,
        "constant weights changed the fit by {worst:e}"
    );

    let xs = x.mapv(|v| v * 8.0);
    let ts = t.mapv(|v| v * 8.0);
    let ys = y.mapv(|v| v * 0.25);
    let scaled = make_lsq_bspline(
        &xs.view(),
        &ys.view(),
        &ts.view(),
        3,
        None,
        ExtrapolateMode::Extrapolate,
    )
    .expect("scaled fit");
    let mut worst = 0.0_f64;
    for (a, b) in base.coefficients().iter().zip(scaled.coefficients().iter()) {
        worst = worst.max((a * 0.25 - b).abs());
    }
    println!("power-of-two scaling: worst coefficient change {worst:e}");
    assert!(
        worst < 1e-14,
        "power-of-two scaling is not exact: {worst:e}"
    );
}

// NEW-API-BEGIN
#[test]
fn smoothing_matches_scipy_for_fixed_lambda() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "smoothing", 25) {
        let name = case["name"].as_str().unwrap_or("?");
        let lam = float(case, "lam");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let t_ref = floats(case, "t");
        let c_ref = floats(case, "c");
        let scale = max_abs(y.as_slice().unwrap_or(&[])).max(1e-300);
        // conditioning of the banded system the algorithm solves (recorded in the table): the
        // error of the LU solve is bounded by about 2 u kappa relative to the solution
        let kappa = float(case, "kappa");
        let spline = match make_smoothing_spline(
            &x.view(),
            &y.view(),
            w.as_ref().map(|a| a.view()).as_ref(),
            Some(lam),
            ExtrapolateMode::Extrapolate,
        ) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!("{name}: make_smoothing_spline failed: {e}"));
                continue;
            }
        };
        let relax = (2.0 * UNIT_ROUNDOFF * kappa / TOL_VALUE).max(1.0);
        check_smoothing_spline(
            &mut rep,
            "make_smoothing_spline",
            name,
            &spline,
            case,
            &t_ref,
            &c_ref,
            scale,
            relax,
        );
        if w.is_none() {
            match make_smoothing_bspline(&x.view(), &y.view(), 3, lam, ExtrapolateMode::Extrapolate)
            {
                Ok(s) => check_smoothing_spline(
                    &mut rep,
                    "make_smoothing_bspline (k = 3)",
                    name,
                    &s,
                    case,
                    &t_ref,
                    &c_ref,
                    scale,
                    relax,
                ),
                Err(e) => rep.fail(format!("{name}: make_smoothing_bspline failed: {e}")),
            }
        }
        if let Some(dense) = case.get("dense_g").and_then(Value::as_array) {
            for (i, g) in dense.iter().enumerate() {
                let want = num(g);
                let got = spline.evaluate(x[i]).unwrap_or(f64::NAN);
                // the banded natural-basis system has a condition number up to about 1e6 here
                rep.check(
                    "make_smoothing_spline",
                    "value at data vs dense mpmath Reinsch solve",
                    got,
                    want,
                    1e-10 * relax * scale,
                    format!("{name} x[{i}]"),
                );
            }
        }
    }
    rep.print_and_assert("natural cubic smoothing spline, fixed lambda");
}

#[allow(clippy::too_many_arguments)]
fn check_smoothing_spline(
    rep: &mut Report,
    route: &str,
    name: &str,
    spline: &BSpline<f64>,
    case: &Value,
    t_ref: &[f64],
    c_ref: &[f64],
    scale: f64,
    relax: f64,
) {
    if spline.degree() != 3
        || spline.knot_vector().len() != t_ref.len()
        || spline.coefficients().len() != c_ref.len()
    {
        rep.fail(format!(
            "{name} [{route}]: wrong degree / knot count / coefficient count"
        ));
        return;
    }
    for (j, (&a, &b)) in spline.knot_vector().iter().zip(t_ref.iter()).enumerate() {
        rep.check(route, "knot", a, b, 0.0, format!("{name} t[{j}]"));
    }
    for (j, (&a, &b)) in spline.coefficients().iter().zip(c_ref.iter()).enumerate() {
        rep.check(
            route,
            "coefficient",
            a,
            b,
            TOL_VALUE * relax * scale.max(max_abs(c_ref)),
            format!("{name} c[{j}]"),
        );
    }
    let grid = floats(case, "grid");
    let value = floats(case, "value");
    let d1 = floats(case, "d1");
    let d2 = floats(case, "d2");
    let tol_d1 = TOL_DERIV * relax * scale.max(max_abs(&d1));
    let tol_d2 = TOL_DERIV * relax * scale.max(max_abs(&d2));
    for (i, &g) in grid.iter().enumerate() {
        let loc = format!("{name} x={g:e}");
        rep.check(
            route,
            "value",
            spline.evaluate(g).unwrap_or(f64::NAN),
            value[i],
            TOL_VALUE * relax * scale,
            loc.clone(),
        );
        rep.check(
            route,
            "d1",
            spline.derivative(g, 1).unwrap_or(f64::NAN),
            d1[i],
            tol_d1,
            loc.clone(),
        );
        rep.check(
            route,
            "d2",
            spline.derivative(g, 2).unwrap_or(f64::NAN),
            d2[i],
            tol_d2,
            loc,
        );
    }
    let outside = floats(case, "outside");
    let outside_value = floats(case, "outside_value");
    for (i, &g) in outside.iter().enumerate() {
        rep.check(
            route,
            "value outside the data range (extrapolation, linear)",
            spline.evaluate(g).unwrap_or(f64::NAN),
            outside_value[i],
            TOL_VALUE * relax * scale.max(max_abs(&outside_value)),
            format!("{name} x={g:e}"),
        );
    }
}

#[test]
fn smoothing_gcv_matches_scipy() {
    let data = data();
    let mut rep = Report::default();
    println!(
        "SciPy's _gcv versus the dense GCV score (generator assertion): relative difference {}",
        data["meta"]["scipy_gcv_equals_dense_gcv_relative_difference"]
    );
    for case in section(&data, "gcv", 5) {
        let name = case["name"].as_str().unwrap_or("?");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let w = opt_floats(case, "w").map(Array1::from_vec);
        let wv = w.as_ref().map(|a| a.view());
        let scipy_lam = float(case, "scipy_lam");
        let dc = float(case, "dc_dlam");
        let scale = max_abs(y.as_slice().unwrap_or(&[]));
        let lam = match gcv_smoothing_lambda(&x.view(), &y.view(), wv.as_ref()) {
            Ok(l) => l,
            Err(e) => {
                rep.fail(format!("{name}: gcv_smoothing_lambda failed: {e}"));
                continue;
            }
        };
        rep.check(
            "gcv_smoothing_lambda",
            "lambda (xatol of the bounded minimiser)",
            lam,
            scipy_lam,
            TOL_LAMBDA,
            name.to_string(),
        );
        let spline = match make_smoothing_spline(
            &x.view(),
            &y.view(),
            wv.as_ref(),
            None,
            ExtrapolateMode::Extrapolate,
        ) {
            Ok(s) => s,
            Err(e) => {
                rep.fail(format!(
                    "{name}: make_smoothing_spline(lam = None) failed: {e}"
                ));
                continue;
            }
        };
        let t_ref = floats(case, "t");
        let c_ref = floats(case, "c");
        // coefficients: 1e-10 scale plus the sensitivity to lambda times the lambda tolerance
        let tol_c = 1e-10 * scale.max(max_abs(&c_ref)) + dc * TOL_LAMBDA;
        for (j, (&a, &b)) in spline.coefficients().iter().zip(c_ref.iter()).enumerate() {
            rep.check(
                "make_smoothing_spline(lam = None)",
                "coefficient",
                a,
                b,
                tol_c,
                format!("{name} c[{j}] (dc/dlam = {dc:.2e})"),
            );
        }
        for (j, (&a, &b)) in spline.knot_vector().iter().zip(t_ref.iter()).enumerate() {
            rep.check(
                "make_smoothing_spline(lam = None)",
                "knot",
                a,
                b,
                0.0,
                format!("{name} t[{j}]"),
            );
        }
        let grid = floats(case, "grid");
        let value = floats(case, "value");
        for (i, &g) in grid.iter().enumerate() {
            rep.check(
                "make_smoothing_spline(lam = None)",
                "value",
                spline.evaluate(g).unwrap_or(f64::NAN),
                value[i],
                1e-10 * scale + dc * TOL_LAMBDA * 4.0,
                format!("{name} x={g:e}"),
            );
        }
        // the table's dense GCV curve: SciPy's choice is no worse than every sampled lambda
        // (up to the flatness of the minimum) -- checks the definition of the criterion
        if let Some(curve) = case.get("gcv_dense").and_then(Value::as_array) {
            let at_scipy = curve
                .iter()
                .find(|p| (num(&p[0]) - scipy_lam).abs() <= 0.0)
                .map(|p| num(&p[1]));
            match at_scipy {
                Some(best) => {
                    for p in curve {
                        if num(&p[1]) < best * (1.0 - 1e-6) {
                            rep.fail(format!(
                                "{name}: dense GCV({:e}) = {:e} is below GCV at SciPy's lambda {:e} = {:e}",
                                num(&p[0]),
                                num(&p[1]),
                                scipy_lam,
                                best
                            ));
                        }
                    }
                }
                None => rep.fail(format!(
                    "{name}: SciPy's lambda is missing from the dense GCV curve"
                )),
            }
        }
    }
    rep.print_and_assert("smoothing spline GCV");
}

#[test]
fn smoothing_rejects_what_scipy_rejects() {
    let x = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let y = Array1::from_vec(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    let ok = |lam: Option<f64>| {
        make_smoothing_spline(
            &x.view(),
            &y.view(),
            None,
            lam,
            ExtrapolateMode::Extrapolate,
        )
    };
    assert!(ok(Some(0.5)).is_ok());
    assert!(ok(Some(-1.0)).is_err(), "negative lam");
    assert!(ok(Some(f64::NAN)).is_err(), "NaN lam");
    let short = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
    assert!(make_smoothing_spline(
        &short.view(),
        &short.view(),
        None,
        Some(1.0),
        ExtrapolateMode::Extrapolate
    )
    .is_err());
    let dup = Array1::from_vec(vec![0.0, 1.0, 1.0, 3.0, 4.0, 5.0]);
    assert!(make_smoothing_spline(
        &dup.view(),
        &y.view(),
        None,
        Some(1.0),
        ExtrapolateMode::Extrapolate
    )
    .is_err());
    let w0 = Array1::from_vec(vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
    assert!(make_smoothing_spline(
        &x.view(),
        &y.view(),
        Some(&w0.view()),
        Some(1.0),
        ExtrapolateMode::Extrapolate
    )
    .is_err());
    let wshort = Array1::from_vec(vec![1.0; 5]);
    assert!(make_smoothing_spline(
        &x.view(),
        &y.view(),
        Some(&wshort.view()),
        Some(1.0),
        ExtrapolateMode::Extrapolate
    )
    .is_err());
    // the old signature accepted any degree: only the cubic natural spline exists
    assert!(
        make_smoothing_bspline(&x.view(), &y.view(), 2, 1.0, ExtrapolateMode::Extrapolate).is_err()
    );
    assert!(
        make_smoothing_bspline(&x.view(), &y.view(), 3, 1.0, ExtrapolateMode::Extrapolate).is_ok()
    );
}

#[test]
fn smoothing_limits_and_invariances() {
    // lam -> 0: interpolation; lam -> infinity: the least-squares straight line
    let n = 12usize;
    let x: Array1<f64> = (0..n)
        .map(|i| (i as f64) * 0.5 + 0.1 * ((i * i) as f64).sin())
        .collect();
    let y: Array1<f64> = x.mapv(|v| (0.9 * v).sin() + 0.3 * v);
    let interp = make_smoothing_spline(
        &x.view(),
        &y.view(),
        None,
        Some(0.0),
        ExtrapolateMode::Extrapolate,
    )
    .expect("lam = 0");
    for i in 0..n {
        let v = interp.evaluate(x[i]).expect("eval");
        assert!(
            (v - y[i]).abs() < 1e-12,
            "lam = 0 does not interpolate at {i}: {v} vs {}",
            y[i]
        );
    }
    let line = make_smoothing_spline(
        &x.view(),
        &y.view(),
        None,
        Some(1e7),
        ExtrapolateMode::Extrapolate,
    )
    .expect("lam huge");
    // least-squares line through the data
    let nf = n as f64;
    let (sx, sy) = (x.sum(), y.sum());
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxy: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    let slope = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
    let icpt = (sy - slope * sx) / nf;
    for i in 0..n {
        let v = line.evaluate(x[i]).expect("eval");
        // SciPy's own spline at lam = 1e7 deviates from the LS line by 3.5e-6 (its banded system
        // has condition number ~1e8 there): 1e-5 bounds both
        assert!(
            (v - (icpt + slope * x[i])).abs() < 1e-5,
            "lam huge is not the LS line at {i}"
        );
    }
    // scaling x by 2^p scales the roughness penalty by 2^-3p: the same spline arises when lam is
    // multiplied by 2^3p; y by 2^q scales the spline by 2^q
    let (p, q) = (2, -1);
    let xs = x.mapv(|v| v * 4.0);
    let ys = y.mapv(|v| v * 0.5);
    let lam = 0.37;
    let a = make_smoothing_spline(
        &x.view(),
        &y.view(),
        None,
        Some(lam),
        ExtrapolateMode::Extrapolate,
    )
    .expect("base");
    let b = make_smoothing_spline(
        &xs.view(),
        &ys.view(),
        None,
        Some(lam * 2f64.powi(3 * p)),
        ExtrapolateMode::Extrapolate,
    )
    .expect("scaled");
    let mut worst = 0.0_f64;
    for i in 0..n {
        let u = a.evaluate(x[i] + 0.1).expect("eval") * 2f64.powi(q);
        let v = b.evaluate(xs[i] + 0.4).expect("eval");
        worst = worst.max((u - v).abs());
    }
    println!("scaling invariance of the smoothing spline: worst value difference {worst:e}");
    assert!(worst < 1e-12, "scaling invariance violated: {worst:e}");
}
// NEW-API-END

#[test]
fn auto_bspline_documented_knots_and_fit() {
    let data = data();
    let mut rep = Report::default();
    for case in section(&data, "auto", 10) {
        let name = case["name"].as_str().unwrap_or("?");
        let k = case["k"].as_u64().unwrap_or(0) as usize;
        let sf = float(case, "sf");
        let x = Array1::from_vec(floats(case, "x"));
        let y = Array1::from_vec(floats(case, "y"));
        let t_ref = floats(case, "t");
        let c_ref = floats(case, "c");
        let scale = max_abs(&c_ref);
        let spline =
            match make_auto_bspline(&x.view(), &y.view(), k, sf, ExtrapolateMode::Extrapolate) {
                Ok(s) => s,
                Err(e) => {
                    rep.fail(format!("{name}: make_auto_bspline failed: {e}"));
                    continue;
                }
            };
        if spline.knot_vector().len() != t_ref.len() {
            rep.fail(format!(
                "{name}: {} knots, documented rule gives {}",
                spline.knot_vector().len(),
                t_ref.len()
            ));
            continue;
        }
        for (j, (&a, &b)) in spline.knot_vector().iter().zip(t_ref.iter()).enumerate() {
            rep.check(
                "make_auto_bspline",
                "knot (documented rule)",
                a,
                b,
                0.0,
                format!("{name} t[{j}]"),
            );
        }
        for (j, (&a, &b)) in spline.coefficients().iter().zip(c_ref.iter()).enumerate() {
            // these fits are well conditioned (data dense in every support): 1e-10 relative
            rep.check(
                "make_auto_bspline",
                "coefficient vs make_lsq_spline on the documented knots",
                a,
                b,
                1e-10 * scale,
                format!("{name} c[{j}]"),
            );
        }
        let n_int = case["n_interior"].as_u64().unwrap_or(0) as usize;
        assert_eq!(spline.knot_vector().len(), n_int + 2 * (k + 1), "{name}");
        // the fit is the least-squares spline on those knots: residual orthogonal to the basis
        // (checked through make_lsq_bspline on the returned knots)
        let direct = make_lsq_bspline(
            &x.view(),
            &y.view(),
            &spline.knot_vector().view(),
            k,
            None,
            ExtrapolateMode::Extrapolate,
        )
        .expect("direct fit");
        for (a, b) in spline
            .coefficients()
            .iter()
            .zip(direct.coefficients().iter())
        {
            rep.check(
                "make_auto_bspline",
                "equals make_lsq_bspline on its knots",
                *a,
                *b,
                0.0,
                name.to_string(),
            );
        }
    }
    rep.print_and_assert("make_auto_bspline");
}

#[test]
fn auto_bspline_properties() {
    let m = 80usize;
    let x: Array1<f64> = (0..m)
        .map(|i| (i as f64) / (m as f64 - 1.0) * 3.0)
        .collect();
    let y: Array1<f64> = x.mapv(|v| (2.0 * v).sin() + 0.05 * (31.0 * v).cos());
    // more smoothing never increases the number of interior knots
    let mut previous = usize::MAX;
    for step in 0..30 {
        let sf = 0.05 * step as f64;
        let s = make_auto_bspline(&x.view(), &y.view(), 3, sf, ExtrapolateMode::Extrapolate)
            .expect("auto");
        let interior = s.knot_vector().len() - 8;
        assert!(
            interior <= previous,
            "sf = {sf}: {interior} interior knots after {previous}"
        );
        previous = interior;
    }
    // sf = 0 gives max(k + 1, m / 4) interior knots
    let s0 = make_auto_bspline(&x.view(), &y.view(), 3, 0.0, ExtrapolateMode::Extrapolate)
        .expect("auto");
    assert_eq!(s0.knot_vector().len() - 8, m / 4);
    // as many coefficients as data points: interpolation
    let xi: Array1<f64> = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    let yi: Array1<f64> = Array1::from_vec(vec![0.0, 1.0, 4.0, 9.0, 16.0]);
    let si = make_auto_bspline(&xi.view(), &yi.view(), 3, 0.1, ExtrapolateMode::Extrapolate)
        .expect("auto");
    assert_eq!(si.coefficients().len(), 5);
    for i in 0..5 {
        assert!((si.evaluate(xi[i]).expect("eval") - yi[i]).abs() < 1e-12);
    }
    // a polynomial of degree <= k is reproduced
    let yp = x.mapv(|v| 1.0 - 2.0 * v + 0.5 * v * v * v);
    let sp = make_auto_bspline(&x.view(), &yp.view(), 3, 0.2, ExtrapolateMode::Extrapolate)
        .expect("auto");
    for i in 0..m {
        assert!((sp.evaluate(x[i]).expect("eval") - yp[i]).abs() < 1e-10 * 25.0);
    }
    // invalid factors / data are errors
    assert!(
        make_auto_bspline(&x.view(), &y.view(), 3, -0.1, ExtrapolateMode::Extrapolate).is_err()
    );
    assert!(make_auto_bspline(
        &x.view(),
        &y.view(),
        3,
        f64::NAN,
        ExtrapolateMode::Extrapolate
    )
    .is_err());
    let few = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    assert!(make_auto_bspline(
        &few.view(),
        &few.view(),
        3,
        0.1,
        ExtrapolateMode::Extrapolate
    )
    .is_err());
}

// ---------------------------------------------------------------------------------------------
// (d) multiscale B-splines
// ---------------------------------------------------------------------------------------------

/// Sum of squared residuals of a spline at the data.
fn residual_sq(s: &BSpline<f64>, x: &ArrayView1<f64>, y: &ArrayView1<f64>) -> f64 {
    x.iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| {
            let r = yi - s.evaluate(xi).unwrap_or(f64::NAN);
            r * r
        })
        .sum()
}

/// Check that `s` is the least-squares spline of the data on its own knots: its residual is
/// orthogonal to every B-spline of the basis (normal equations, evaluated through unit
/// coefficient vectors) to `tol` relative to `|y|`.
fn check_normal_equations(
    label: &str,
    s: &BSpline<f64>,
    x: &ArrayView1<f64>,
    y: &ArrayView1<f64>,
    tol: f64,
) -> f64 {
    let t = s.knot_vector();
    let k = s.degree();
    let n = t.len() - k - 1;
    let scale = y.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * (x.len() as f64).sqrt();
    let mut worst = 0.0_f64;
    for j in 0..n {
        let mut c = Array1::<f64>::zeros(n);
        c[j] = 1.0;
        let basis = BSpline::new(&t.view(), &c.view(), k, ExtrapolateMode::Extrapolate)
            .expect("basis element");
        let mut dot = 0.0;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            dot += basis.evaluate(xi).expect("basis eval") * (yi - s.evaluate(xi).expect("eval"));
        }
        worst = worst.max(dot.abs() / scale);
    }
    assert!(
        worst <= tol,
        "{label}: residual not orthogonal to the basis: {worst:e} > {tol:e}"
    );
    worst
}

fn distinct_interior(t: &Array1<f64>, k: usize) -> Vec<f64> {
    let mut v: Vec<f64> = t
        .iter()
        .skip(k + 1)
        .take(t.len() - 2 * (k + 1))
        .copied()
        .collect();
    v.dedup();
    v
}

#[test]
fn multiscale_levels_are_valid_least_squares_fits() {
    let cases: Vec<(&str, Array1<f64>, Array1<f64>)> = {
        let x1 = Array1::linspace(0.0, 2.0 * std::f64::consts::PI, 101);
        let y1 = x1.mapv(|v| v.sin())
            + Array1::from_vec((0..101).map(|i| 0.05 * (i as f64 * 0.3).sin()).collect());
        let x2: Array1<f64> = Array1::linspace(0.0, 10.0, 201);
        let y2 = x2.mapv(|v| {
            if v < 4.0 {
                0.5
            } else if v > 6.0 {
                2.5
            } else {
                0.5 + 2.0 / (1.0 + (-3.0 * (v - 5.0)).exp())
            }
        });
        // moderately non-uniform abscissae: with a stronger clustering (exponent 1.7) the refined
        // knot vectors reach condition numbers ~3e13 (SciPy's own fit then violates the same
        // orthogonality check at 1.6e-7), which no solver can satisfy to 1e-9
        let x3: Array1<f64> = (0..150)
            .map(|i| 1.0 + 4.0 * ((i as f64) / 149.0).powf(1.25))
            .collect();
        let y3 = x3.mapv(|v| (3.0 * v).sin() / v);
        vec![
            ("noisy sine", x1, y1),
            ("smooth step", x2, y2),
            ("non-uniform", x3, y3),
        ]
    };
    let mut checked_levels = 0usize;
    for (name, x, y) in &cases {
        for criterion in [
            scirs2_interpolate::RefinementCriterion::AbsoluteError,
            scirs2_interpolate::RefinementCriterion::RelativeError,
            scirs2_interpolate::RefinementCriterion::Curvature,
            scirs2_interpolate::RefinementCriterion::Combined,
        ] {
            for degree in [1usize, 2, 3, 5] {
                let threshold = match criterion {
                    scirs2_interpolate::RefinementCriterion::Curvature => 0.5,
                    _ => 0.01,
                };
                let mut ms = MultiscaleBSpline::new(
                    &x.view(),
                    &y.view(),
                    6,
                    degree,
                    6,
                    threshold,
                    MultiMode::Error,
                )
                .unwrap_or_else(|e| panic!("{name}/{criterion:?}/k{degree}: new failed: {e}"));
                ms.auto_refine(criterion, 4).unwrap_or_else(|e| {
                    panic!("{name}/{criterion:?}/k{degree}: auto_refine failed: {e}")
                });
                let mut prev_res = f64::INFINITY;
                let mut prev_knots: Vec<f64> = Vec::new();
                for level in 0..ms.get_num_levels() {
                    let s = ms
                        .get_level_spline(level)
                        .unwrap_or_else(|| panic!("no level {level}"));
                    let t = s.knot_vector();
                    let k = s.degree();
                    let label = format!("{name}/{criterion:?}/k{degree}/level {level}");
                    assert_eq!(k, degree, "{label}: degree");
                    // clamped at the data end points: the base interval is the data interval
                    for i in 0..=k {
                        assert_eq!(t[i], x[0], "{label}: left clamping");
                        assert_eq!(
                            t[t.len() - 1 - i],
                            x[x.len() - 1],
                            "{label}: right clamping"
                        );
                    }
                    assert!(
                        t.windows(2).into_iter().all(|p| p[1] >= p[0]),
                        "{label}: sorted"
                    );
                    assert!(
                        t.len() - k - 1 <= x.len(),
                        "{label}: more coefficients than data"
                    );
                    // a valid least-squares spline of the data
                    check_normal_equations(&label, s, &x.view(), &y.view(), 1e-9);
                    // refinement never increases the residual
                    let res = residual_sq(s, &x.view(), &y.view());
                    assert!(
                        res <= prev_res * (1.0 + 1e-12) + 1e-24,
                        "{label}: residual increased {prev_res:e} -> {res:e}"
                    );
                    prev_res = res;
                    // nested knot sets: every earlier interior knot is still there
                    let inter = distinct_interior(t, k);
                    for kn in &prev_knots {
                        assert!(inter.contains(kn), "{label}: interior knot {kn} lost");
                    }
                    if level > 0 {
                        assert!(
                            inter.len() > prev_knots.len(),
                            "{label}: level without a new knot"
                        );
                    }
                    prev_knots = inter;
                    checked_levels += 1;
                }
                // evaluation over the whole data range, in the Error mode, succeeds
                ms.evaluate(&x.view())
                    .unwrap_or_else(|e| panic!("{name}: evaluate failed: {e}"));
            }
        }
    }
    println!("{checked_levels} multiscale levels verified (normal equations, residual monotone, clamped, nested)");
    assert!(checked_levels > 60);
}

#[test]
fn multiscale_documented_behaviour() {
    let x: Array1<f64> = Array1::linspace(0.0, 10.0, 101);
    let y = x.mapv(|v: f64| v.sin());
    // initial_knots = number of distinct breakpoints (end points included)
    let ms =
        MultiscaleBSpline::new(&x.view(), &y.view(), 6, 3, 4, 0.01, MultiMode::Error).expect("new");
    let t = ms.get_level_spline(0).expect("level 0").knot_vector();
    assert_eq!(
        t.len(),
        (6 - 2) + 8,
        "6 breakpoints: 4 interior knots plus 2 x (k + 1) end knots"
    );
    let interior = distinct_interior(t, 3);
    assert_eq!(interior.len(), 4);
    for (i, v) in interior.iter().enumerate() {
        assert!(
            (v - 10.0 * (i as f64 + 1.0) / 5.0).abs() < 1e-12,
            "equally spaced breakpoints"
        );
    }
    // refining from a coarser level appends a level that becomes active and is the finest
    let mut ms =
        MultiscaleBSpline::new(&x.view(), &y.view(), 5, 3, 6, 1e-6, MultiMode::Error).expect("new");
    assert!(ms
        .refine(scirs2_interpolate::RefinementCriterion::AbsoluteError, 3)
        .expect("refine"));
    assert!(ms
        .refine(scirs2_interpolate::RefinementCriterion::AbsoluteError, 3)
        .expect("refine"));
    assert!(ms.switch_level(0));
    assert!(ms
        .refine(scirs2_interpolate::RefinementCriterion::AbsoluteError, 3)
        .expect("refine"));
    assert_eq!(ms.get_num_levels(), 4);
    assert_eq!(
        ms.get_active_level(),
        3,
        "a refinement makes the new (last) level active"
    );
    // the number of levels never exceeds max_levels
    let mut ms =
        MultiscaleBSpline::new(&x.view(), &y.view(), 5, 3, 3, 1e-9, MultiMode::Error).expect("new");
    let _ = ms
        .auto_refine(scirs2_interpolate::RefinementCriterion::AbsoluteError, 5)
        .expect("auto");
    assert!(ms.get_num_levels() <= 3);
    // invalid arguments are errors
    assert!(
        MultiscaleBSpline::new(&x.view(), &y.view(), 6, 3, 0, 0.01, MultiMode::Error).is_err(),
        "max_levels = 0"
    );
    assert!(
        MultiscaleBSpline::new(&x.view(), &y.view(), 1, 3, 3, 0.01, MultiMode::Error).is_err(),
        "< 2 breakpoints"
    );
    // the finest level of the adaptive constructor beats the coarse one on the data
    let sp = make_adaptive_bspline(
        &x.view(),
        &y.view(),
        5,
        3,
        1e-4,
        scirs2_interpolate::RefinementCriterion::AbsoluteError,
        6,
        MultiMode::Error,
    )
    .expect("adaptive");
    let coarse = sp.get_level_spline(0).expect("level 0");
    let fine = sp
        .get_level_spline(sp.get_num_levels() - 1)
        .expect("finest");
    assert!(residual_sq(fine, &x.view(), &y.view()) < residual_sq(coarse, &x.view(), &y.view()));
}

// ---------------------------------------------------------------------------------------------
// table plumbing (as in bspline_reference.rs)
// ---------------------------------------------------------------------------------------------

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

#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_ratio: f64,
    worst_abs: f64,
    worst_where: String,
}

impl Worst {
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
            "{:<70} {:>7} {:>7} {:>11} {:>11}  worst at",
            "route | quantity", "checked", "failed", "worst_abs", "worst/tol"
        );
        for (k, w) in &self.buckets {
            println!(
                "{:<70} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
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
