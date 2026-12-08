//! Reference test of `polynomial_interpolation` against SciPy 1.17.0 / NumPy 2.4.2 / mpmath.
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_hermite_polynomial.py`.
//!
//! * `lagrange_interpolate(x, y, t)` -> `scipy.interpolate.lagrange(x, y)(t)` (a `numpy.poly1d`; the
//!   Rust function returns the value, not the polynomial) for up to 8 nodes, where SciPy's monomial
//!   evaluation is accurate; everywhere else the exact (mpmath, 120 digits) value of the
//!   interpolation polynomial.  Polynomial interpolation is ill-conditioned for many equispaced
//!   nodes, so the stated bound is `16 (n + 1) eps sum_i |l_i(t)| |y_i|` (= `16 (n + 1) eps cond |p(t)|`
//!   with `cond = sum_i |l_i(t)| |y_i| / |p(t)|`); an error above it is numerical instability.
//! * `newton_divided_differences` -> exact divided differences: the recurrence rounds every step by
//!   at most 3 eps relative, so the error of the `k`-th difference is at most
//!   `8 k eps sum_j |y_j| / prod_{i != j} |x_j - x_i|`.
//! * `newton_polynomial` evaluates a given Newton form: its bound is
//!   `16 (n + 1) eps sum_k |c_k| prod_{j < k} |t - x_j|`; `make_newton_polynomial` is an interpolation
//!   entry point and must meet the Lagrange bound.
//! * `chebyshev_nodes(a, b, n)` -> `numpy.polynomial.chebyshev.chebpts1(n)` mapped to `[a, b]` (the Rust
//!   crate lists the nodes from the one nearest to `b`) and mpmath cosines.
//! * `vandermonde_matrix(x, degree)` -> `numpy.vander(x, degree + 1, increasing=True)`.
//! * `bivariate_polynomial` -> `numpy.polynomial.polynomial.polyvander2d` + `numpy.linalg.lstsq`
//!   (coefficients `c_ij` of `x^i y^j`, residual rms), compared with the exact least-squares solution of
//!   the same double precision design matrix (mpmath QR).  The stated bound is the Householder-QR
//!   bound in the column-equilibrated variables, `8 m n eps kappa_eq (1 + kappa_eq |r| / |c^|) |c^|`
//!   (`c^_j = c_j |A_j|`), because the monomial columns have wildly different scales.
//!   `eval_bivariate_polynomial` -> `numpy.polynomial.polynomial.polyval2d`.
//! * Power-of-two scaling of the coordinates and values is checked bit for bit.

mod hermite_polynomial_common;

use hermite_polynomial_common::{
    float, floats, load, max_abs, name, section, text, uint, Report, EPS,
};
use scirs2_core::ndarray::Array2;
use scirs2_interpolate::polynomial_interpolation::{
    bivariate_polynomial, chebyshev_newton_polynomial, chebyshev_nodes, eval_bivariate_polynomial,
    lagrange_interpolate, make_newton_polynomial, newton_divided_differences, newton_polynomial,
    vandermonde_matrix,
};
use serde_json::Value;

const REFERENCE: &str = include_str!("data/hermite_polynomial_poly_reference.json");

fn mp_floats(v: &Value, key: &str) -> Vec<f64> {
    floats(v, key)
}

#[test]
fn lagrange_interpolate_matches_exact_value_and_scipy() {
    let data = load(REFERENCE);
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "lagrange", 20) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let n = x.len();
        let q = floats(case, "query");
        let exact = mp_floats(case, "exact");
        let abssum = mp_floats(case, "abssum");
        let scipy = case.get("scipy").map(|_| floats(case, "scipy"));
        let bound_factor = 16.0 * (n as f64 + 1.0) * EPS;
        for (i, &t) in q.iter().enumerate() {
            let loc = format!("{nm} t={t:e} cond={:.2e}", abssum[i] / exact[i].abs());
            match lagrange_interpolate(&x, &y, t) {
                Ok(v) => {
                    rep.check(
                        "lagrange_interpolate",
                        "exact value (16 (n+1) eps cond |p|)",
                        v,
                        exact[i],
                        bound_factor * abssum[i],
                        loc.clone(),
                    );
                    if let Some(s) = &scipy {
                        rep.check(
                            "lagrange_interpolate",
                            "scipy.interpolate.lagrange (n <= 8)",
                            v,
                            s[i],
                            1e-9 * abssum[i].max(s[i].abs()),
                            loc.clone(),
                        );
                    }
                    if let Some(j) = x.iter().position(|&xj| xj == t) {
                        rep.property(
                            "lagrange_interpolate",
                            "exact at the nodes",
                            v == y[j],
                            || format!("{loc}: got {v:e} want {:e}", y[j]),
                        );
                    }
                }
                Err(e) => rep.fail(format!("{loc}: error {e}")),
            }
        }
        // scaling the nodes / query by 2^a and the values by 2^b is exact
        for (a, b) in [(7, -9), (-20, 30)] {
            let sx = 2.0_f64.powi(a);
            let sy = 2.0_f64.powi(b);
            if x.iter()
                .any(|v| v.abs() > 1e100 || (v.abs() < 1e-100 && *v != 0.0))
            {
                continue;
            }
            let x2: Vec<f64> = x.iter().map(|v| v * sx).collect();
            let y2: Vec<f64> = y.iter().map(|v| v * sy).collect();
            for &t in q.iter().take(12) {
                let base = lagrange_interpolate(&x, &y, t).unwrap_or(f64::NAN);
                let got = lagrange_interpolate(&x2, &y2, t * sx).unwrap_or(f64::NAN);
                rep.property(
                    "lagrange_interpolate",
                    "power-of-two scaling is bit exact",
                    got == base * sy,
                    || format!("{nm} 2^{a} 2^{b} t={t:e}: {got:e} vs {:e}", base * sy),
                );
            }
        }
    }
    // coincident nodes are an error, nodes closer than any absolute epsilon are fine
    rep.property(
        "lagrange_interpolate",
        "coincident nodes are an error",
        lagrange_interpolate(&[0.0, 1.0, 1.0], &[0.0, 1.0, 2.0], 0.5).is_err(),
        || "x = [0, 1, 1]".to_string(),
    );
    rep.property(
        "lagrange_interpolate",
        "nodes closer than 1e-14 are accepted",
        matches!(
            lagrange_interpolate(&[0.0, 1e-20, 3e-20], &[1.0, 2.0, 0.0], 1e-20),
            Ok(v) if v == 2.0
        ),
        || "x = [0, 1e-20, 3e-20]".to_string(),
    );
    rep.property(
        "lagrange_interpolate",
        "invalid input is an error",
        lagrange_interpolate(&[], &[], 0.5).is_err()
            && lagrange_interpolate(&[0.0, 1.0], &[0.0], 0.5).is_err()
            && lagrange_interpolate(&[0.0, f64::NAN], &[0.0, 1.0], 0.5).is_err()
            && lagrange_interpolate(&[0.0, f64::INFINITY], &[0.0, 1.0], 0.5).is_err(),
        || "empty / length mismatch / non-finite nodes".to_string(),
    );
    rep.print_and_assert("lagrange_interpolate");
}

#[test]
fn newton_form_matches_exact_divided_differences() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "newton", 15) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let n = x.len();
        let dd_ref = floats(case, "dd");
        let abs_dd = floats(case, "abs_dd");
        let q = floats(case, "query");
        let exact = floats(case, "exact");
        let exact_form = floats(case, "exact_form");
        let abssum_l = floats(case, "abssum_lagrange");
        let abssum_n = floats(case, "abssum_newton");
        let factor = 16.0 * (n as f64 + 1.0) * EPS;

        let dd = match newton_divided_differences(&x, &y) {
            Ok(d) => d,
            Err(e) => {
                rep.fail(format!("{nm}: newton_divided_differences: {e}"));
                continue;
            }
        };
        for k in 0..n {
            rep.check(
                "newton_divided_differences",
                "exact divided difference (8 k eps sum |y_j| / prod |x_j - x_i|)",
                dd[k],
                dd_ref[k],
                8.0 * k as f64 * EPS * abs_dd[k],
                format!("{nm} k={k}"),
            );
        }
        let closure = make_newton_polynomial(x.clone(), &y);
        for (i, &t) in q.iter().enumerate() {
            let loc = format!("{nm} t={t:e}");
            // evaluating the given (rounded exact) Newton form
            match newton_polynomial(&x, &dd_ref, t) {
                Ok(v) => rep.check(
                    "newton_polynomial",
                    "exact Newton form (16 (n+1) eps sum |c_k w_k|)",
                    v,
                    exact_form[i],
                    factor * abssum_n[i],
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{loc}: newton_polynomial: {e}")),
            }
            // the interpolation entry point must meet the Lagrange bound
            match &closure {
                Ok(f) => rep.check(
                    "make_newton_polynomial",
                    "exact interpolant (16 (n+1) eps cond |p|)",
                    f(t),
                    exact[i],
                    factor * abssum_l[i],
                    loc.clone(),
                ),
                Err(e) => rep.fail(format!("{nm}: make_newton_polynomial: {e}")),
            }
            // the pair (divided differences in the order of the nodes + Horner): its a-priori bound is
            // the evaluation bound plus the propagated error of the table,
            // sum_k 8 k eps |[x_0..x_k]|_abs prod_{j<k} |t - x_j|
            let mut omega = 1.0_f64;
            let mut table_err = 0.0_f64;
            for k in 0..n {
                table_err += 8.0 * k as f64 * EPS * abs_dd[k] * omega;
                omega *= (t - x[k]).abs();
            }
            match newton_polynomial(&x, &dd, t) {
                Ok(v) => {
                    rep.check(
                        "newton_divided_differences + newton_polynomial",
                        "exact interpolant (a-priori bound of the Newton pair)",
                        v,
                        exact[i],
                        factor * abssum_n[i] + table_err,
                        loc.clone(),
                    );
                }
                Err(e) => rep.fail(format!("{loc}: {e}")),
            }
        }
    }
    // properties
    rep.property(
        "newton_divided_differences",
        "coincident nodes are an error",
        newton_divided_differences(&[0.0, 1.0, 1.0], &[0.0, 1.0, 2.0]).is_err(),
        || "x = [0, 1, 1]".to_string(),
    );
    rep.property(
        "newton_divided_differences",
        "nodes closer than 1e-14 are accepted",
        matches!(
            newton_divided_differences(&[0.0, 1e-20, 3e-20], &[1.0, 2.0, 0.0]),
            Ok(ref d) if d[0] == 1.0 && (d[1] - 1e20).abs() <= 1e5
        ),
        || "x = [0, 1e-20, 3e-20]".to_string(),
    );
    rep.property(
        "newton_*",
        "invalid input is an error",
        newton_divided_differences(&[], &[]).is_err()
            && newton_divided_differences(&[0.0, 1.0], &[1.0]).is_err()
            && newton_divided_differences(&[0.0, f64::NAN], &[1.0, 2.0]).is_err()
            && newton_polynomial(&[], &[], 0.5).is_err()
            && newton_polynomial(&[0.0, 1.0], &[1.0], 0.5).is_err(),
        || "empty / length mismatch / non-finite".to_string(),
    );
    // power-of-two scaling is bit exact for the divided differences and the Newton form
    let x = [-0.7, 0.1, 0.35, 0.9, 1.6];
    let y = [0.3, -1.2, 0.8, 2.5, -0.4];
    let base = newton_divided_differences(&x, &y).unwrap_or_default();
    let (sx, sy) = (2.0_f64.powi(11), 2.0_f64.powi(-13));
    let x2: Vec<f64> = x.iter().map(|v| v * sx).collect();
    let y2: Vec<f64> = y.iter().map(|v| v * sy).collect();
    let scaled = newton_divided_differences(&x2, &y2).unwrap_or_default();
    for k in 0..x.len() {
        rep.property(
            "newton_divided_differences",
            "power-of-two scaling is bit exact",
            scaled.get(k).copied() == base.get(k).map(|d| d * sy / sx.powi(k as i32)),
            || format!("k={k}"),
        );
    }
    for t in [-0.3, 0.5, 1.1, 2.0] {
        let want = newton_polynomial(&x, &base, t).unwrap_or(f64::NAN) * sy;
        let got = newton_polynomial(&x2, &scaled, t * sx).unwrap_or(f64::NAN);
        rep.property(
            "newton_polynomial",
            "power-of-two scaling is bit exact",
            got == want,
            || format!("t={t}: {got:e} vs {want:e}"),
        );
    }
    // chebyshev_newton_polynomial: nodes and divided differences of f at those nodes
    let f = |t: f64| (2.0 * t).sin() + 0.1 * t;
    match (
        chebyshev_newton_polynomial(0.5, 3.5, 9, &f),
        chebyshev_nodes(0.5, 3.5, 9),
    ) {
        (Ok((nodes, dd)), Ok(expect_nodes)) => {
            rep.property(
                "chebyshev_newton_polynomial",
                "nodes are chebyshev_nodes",
                nodes == expect_nodes,
                || "nodes".to_string(),
            );
            let values: Vec<f64> = nodes.iter().map(|&t| f(t)).collect();
            let direct = newton_divided_differences(&nodes, &values).unwrap_or_default();
            rep.property(
                "chebyshev_newton_polynomial",
                "table is the divided-difference table",
                dd == direct,
                || "dd".to_string(),
            );
            // the interpolant reproduces f at the nodes to its conditioning
            let sum: f64 = values.iter().map(|v| v.abs()).sum();
            for (t, v) in nodes.iter().zip(&values) {
                let p = newton_polynomial(&nodes, &dd, *t).unwrap_or(f64::NAN);
                rep.check(
                    "chebyshev_newton_polynomial",
                    "interpolates at the nodes",
                    p,
                    *v,
                    16.0 * 10.0 * EPS * sum * 10.0,
                    format!("t={t}"),
                );
            }
        }
        _ => rep.fail("chebyshev_newton_polynomial failed".to_string()),
    }
    rep.print_and_assert("Newton interpolation");
}

#[test]
fn chebyshev_nodes_and_vandermonde_match_numpy() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "chebyshev_nodes", 12) {
        let nm = name(case);
        let a = float(case, "a");
        let b = float(case, "b");
        let n = uint(case, "n");
        let numpy = floats(case, "numpy");
        let exact = floats(case, "exact");
        match chebyshev_nodes(a, b, n) {
            Ok(nodes) => {
                rep.property("chebyshev_nodes", "length", nodes.len() == n, || nm.clone());
                let scale = 4.0 * EPS * (((a + b) * 0.5).abs() + ((b - a) * 0.5).abs());
                for k in 0..n.min(nodes.len()) {
                    rep.check(
                        "chebyshev_nodes",
                        "mpmath cosines",
                        nodes[k],
                        exact[k],
                        scale,
                        format!("{nm} k={k}"),
                    );
                    rep.check(
                        "chebyshev_nodes",
                        "numpy chebpts1 (mapped)",
                        nodes[k],
                        numpy[k],
                        2.0 * scale,
                        format!("{nm} k={k}"),
                    );
                }
            }
            Err(e) => rep.fail(format!("{nm}: {e}")),
        }
    }
    rep.property(
        "chebyshev_nodes",
        "invalid input is an error",
        chebyshev_nodes(0.0, 1.0, 0).is_err()
            && chebyshev_nodes(1.0, 0.0, 3).is_err()
            && chebyshev_nodes(1.0, 1.0, 3).is_err()
            && chebyshev_nodes(f64::NAN, 1.0, 3).is_err()
            && chebyshev_nodes(0.0, f64::INFINITY, 3).is_err(),
        || "n = 0, a >= b, NaN, infinite".to_string(),
    );
    for case in section(&data, "vandermonde", 5) {
        let nm = name(case);
        let x = floats(case, "x");
        let degree = uint(case, "degree");
        let want: Vec<Vec<f64>> = case["matrix"]
            .as_array()
            .unwrap_or_else(|| panic!("matrix"))
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap_or_else(|| panic!("row"))
                    .iter()
                    .map(hermite_polynomial_common::num)
                    .collect()
            })
            .collect();
        match vandermonde_matrix(&x, degree) {
            Ok(m) => {
                rep.property(
                    "vandermonde_matrix",
                    "shape",
                    m.shape() == [x.len(), degree + 1],
                    || nm.clone(),
                );
                for i in 0..x.len() {
                    for j in 0..=degree {
                        rep.check(
                            "vandermonde_matrix",
                            "numpy.vander(increasing=True)",
                            m[[i, j]],
                            want[i][j],
                            (degree.max(1) as f64) * EPS * want[i][j].abs(),
                            format!("{nm} [{i},{j}]"),
                        );
                    }
                }
            }
            Err(e) => rep.fail(format!("{nm}: {e}")),
        }
    }
    rep.property(
        "vandermonde_matrix",
        "empty input is an error",
        vandermonde_matrix(&[], 2).is_err(),
        || "empty".to_string(),
    );
    rep.print_and_assert("chebyshev_nodes and vandermonde_matrix");
}

fn matrix_of(v: &Value, key: &str) -> Vec<Vec<f64>> {
    matrix_value(&v[key])
}

fn matrix_value(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .unwrap_or_else(|| panic!("missing matrix"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("row"))
                .iter()
                .map(hermite_polynomial_common::num)
                .collect()
        })
        .collect()
}

#[test]
fn bivariate_polynomial_matches_numpy_lstsq() {
    let data = load(REFERENCE);
    let mut rep = Report::default();
    for case in section(&data, "bivariate", 7) {
        let nm = name(case);
        let x = floats(case, "x");
        let y = floats(case, "y");
        let z = floats(case, "z");
        let dx = uint(case, "degree_x");
        let dy = uint(case, "degree_y");
        let coeffs_ref = matrix_of(case, "coeffs");
        let rms_ref = float(case, "rms");
        let kappa = float(case, "kappa_eq");
        let norm_r = float(case, "norm_r");
        let norm_c = float(case, "norm_c");
        let norm_z = float(case, "norm_z");
        let m = x.len();
        let ncols = (dx + 1) * (dy + 1);
        let factor = 8.0 * (m * ncols) as f64 * EPS;
        // column norms of the monomial design matrix, and the equilibrated coefficient norm
        let colnorm: Vec<Vec<f64>> = (0..=dx)
            .map(|i| {
                (0..=dy)
                    .map(|j| {
                        x.iter()
                            .zip(&y)
                            .map(|(xv, yv)| {
                                let v = xv.powi(i as i32) * yv.powi(j as i32);
                                v * v
                            })
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect()
            })
            .collect();
        let norm_c_hat = (0..=dx)
            .flat_map(|i| (0..=dy).map(move |j| (i, j)))
            .map(|(i, j)| (coeffs_ref[i][j] * colnorm[i][j]).powi(2))
            .sum::<f64>()
            .sqrt();
        match bivariate_polynomial(&x, &y, &z, dx, dy) {
            Ok((c, rms)) => {
                for i in 0..=dx {
                    for j in 0..=dy {
                        let tol = factor * kappa * (1.0 + kappa * norm_r / norm_c_hat) * norm_c_hat
                            / colnorm[i][j];
                        rep.check(
                            "bivariate_polynomial",
                            "coefficients (exact least squares)",
                            c[[i, j]],
                            coeffs_ref[i][j],
                            tol,
                            format!("{nm} c[{i},{j}] kappa_eq={kappa:.2e}"),
                        );
                        if let Some(np) = case.get("numpy_coeffs") {
                            let np_c = matrix_value(np);
                            let kn = float(case, "numpy_kappa");
                            let max_col =
                                colnorm.iter().flatten().fold(0.0_f64, |mx, v| mx.max(*v));
                            // numpy works on the unscaled matrix: normwise bound with its kappa
                            rep.check(
                                "bivariate_polynomial",
                                "coefficients (numpy lstsq, normwise bound with numpy's kappa)",
                                c[[i, j]],
                                np_c[i][j],
                                factor * kn * (1.0 + kn * norm_r / (max_col * norm_c)) * norm_c,
                                format!("{nm} c[{i},{j}] kappa={kn:.2e}"),
                            );
                        }
                    }
                }
                rep.check(
                    "bivariate_polynomial",
                    "residual rms",
                    rms,
                    rms_ref,
                    factor * (1.0 + kappa) * norm_z / (m as f64).sqrt(),
                    nm.clone(),
                );
                rep.property(
                    "bivariate_polynomial",
                    "shape",
                    c.shape() == [dx + 1, dy + 1],
                    || nm.clone(),
                );
            }
            Err(e) => rep.fail(format!("{nm}: bivariate_polynomial failed: {e}")),
        }
        // power-of-two scaling of x, y, z: coefficients scale by 2^(s - a i - b j), rms by 2^s
        if let Ok((c0, rms0)) = bivariate_polynomial(&x, &y, &z, dx, dy) {
            for (a, b, s) in [(3, -5, 7), (-11, 9, -4), (20, 20, 20)] {
                let (sa, sb, ss) = (2.0_f64.powi(a), 2.0_f64.powi(b), 2.0_f64.powi(s));
                let x2: Vec<f64> = x.iter().map(|v| v * sa).collect();
                let y2: Vec<f64> = y.iter().map(|v| v * sb).collect();
                let z2: Vec<f64> = z.iter().map(|v| v * ss).collect();
                match bivariate_polynomial(&x2, &y2, &z2, dx, dy) {
                    Ok((c2, rms2)) => {
                        for i in 0..=dx {
                            for j in 0..=dy {
                                let want =
                                    c0[[i, j]] * ss / (sa.powi(i as i32) * sb.powi(j as i32));
                                rep.property(
                                    "bivariate_polynomial",
                                    "power-of-two scaling is bit exact",
                                    c2[[i, j]] == want,
                                    || format!("{nm} (2^{a}, 2^{b}, 2^{s}) c[{i},{j}]: {:e} vs {want:e}", c2[[i, j]]),
                                );
                            }
                        }
                        rep.property(
                            "bivariate_polynomial",
                            "rms scaling is bit exact",
                            rms2 == rms0 * ss,
                            || format!("{nm} (2^{a}, 2^{b}, 2^{s}): {rms2:e} vs {:e}", rms0 * ss),
                        );
                    }
                    Err(e) => rep.fail(format!("{nm} scaled (2^{a}, 2^{b}, 2^{s}): {e}")),
                }
            }
        }
    }
    for case in section(&data, "bivariate_eval", 5) {
        let nm = name(case);
        let cm = matrix_of(case, "coeffs");
        let dx = cm.len();
        let dy = cm[0].len();
        let c = Array2::from_shape_fn((dx, dy), |(i, j)| cm[i][j]);
        let pts = matrix_of(case, "points");
        let numpy = floats(case, "numpy");
        let exact = floats(case, "exact");
        let scale = floats(case, "scale");
        for (k, p) in pts.iter().enumerate() {
            let v = eval_bivariate_polynomial(&c, p[0], p[1]);
            let tol = 16.0 * (dx + dy) as f64 * EPS * scale[k];
            rep.check(
                "eval_bivariate_polynomial",
                "exact value",
                v,
                exact[k],
                tol,
                format!("{nm} point {k}"),
            );
            rep.check(
                "eval_bivariate_polynomial",
                "numpy polyval2d",
                v,
                numpy[k],
                2.0 * tol,
                format!("{nm} point {k}"),
            );
        }
    }
    // degenerate and invalid input is an error, never a garbage fit
    let xs: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.1).collect();
    let ys: Vec<f64> = vec![0.5; 12];
    let zs: Vec<f64> = xs.iter().map(|v| v * 2.0).collect();
    rep.property(
        "bivariate_polynomial",
        "rank deficient design (constant y, degree_y = 1) is an error",
        bivariate_polynomial(&xs, &ys, &zs, 2, 1).is_err(),
        || "constant y".to_string(),
    );
    rep.property(
        "bivariate_polynomial",
        "too few points / mismatching lengths / NaN are errors",
        bivariate_polynomial(&xs[..3], &xs[..3], &xs[..3], 1, 1).is_err()
            && bivariate_polynomial(&xs, &xs[..5], &zs, 1, 1).is_err()
            && bivariate_polynomial(&[], &[], &[], 0, 0).is_err()
            && {
                let mut bad = zs.clone();
                bad[3] = f64::NAN;
                bivariate_polynomial(&xs, &xs, &bad, 1, 0).is_err()
            },
        || "validation".to_string(),
    );
    // constant fit: the mean
    let zc: Vec<f64> = vec![1.0, 2.0, 4.0, 5.0];
    let (c, rms) = bivariate_polynomial(&[0.0, 1.0, 2.0, 3.0], &[1.0, 0.0, 1.0, 0.0], &zc, 0, 0)
        .unwrap_or_else(|e| panic!("constant fit: {e}"));
    rep.check(
        "bivariate_polynomial",
        "degree (0, 0) is the mean",
        c[[0, 0]],
        3.0,
        4.0 * EPS * 3.0,
        "mean".to_string(),
    );
    rep.check(
        "bivariate_polynomial",
        "degree (0, 0) rms",
        rms,
        (2.5_f64).sqrt(),
        8.0 * EPS * 2.0,
        "rms".to_string(),
    );
    let _ = (max_abs(&zc), text(&data["meta"], "scipy"));
    rep.print_and_assert("bivariate_polynomial");
}
