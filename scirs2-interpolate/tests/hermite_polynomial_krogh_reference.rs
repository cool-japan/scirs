//! Reference test of `polynomial_interpolation::KroghInterpolator` / `krogh_interpolate` against
//! SciPy 1.17.0 (`scipy.interpolate.KroghInterpolator`, `scipy.interpolate.krogh_interpolate`) and
//! against the exact (mpmath) Hermite interpolation polynomial.
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_hermite_polynomial.py`
//! (section "krogh" of `hermite_polynomial_birkhoff_reference.json`).
//!
//! Layout (SciPy's): `xi` lists the nodes, a node repeated `m` times (adjacently) means that the
//! corresponding `yi` are `y, y', ..., y^(m-1)` at that node.  `KroghInterpolator::new(xi, yi)` ->
//! `KroghInterpolator(xi, yi)`, `evaluate(x)` -> `__call__`, `derivative(x, der)` ->
//! `.derivative(x, der)`, `derivatives(x, n)` -> `.derivatives(x, n)`,
//! `krogh_interpolate(xi, yi, x, der)` -> `krogh_interpolate(xi, yi, x, der)`.
//!
//! Stated tolerances: against the exact polynomial `1e-11 * max(S, |P^(k)(x)|) + 16 eps max|P^(k)|`
//! with `S = sum_i |phi_i^(k)(x)| |data_i|` (the sensitivity of the answer to the data, `phi_i` the
//! fundamental polynomials); against SciPy (whose Newton form is itself only as accurate as that
//! form) `1e-8 * max(S, |P^(k)(x)|)`.

mod hermite_polynomial_common;

use hermite_polynomial_common::{floats, load, max_abs, name, section, Report};
use scirs2_interpolate::polynomial_interpolation::{krogh_interpolate, KroghInterpolator};
use serde_json::Value;

const REFERENCE: &str = include_str!("data/hermite_polynomial_birkhoff_reference.json");

#[test]
fn krogh_matches_scipy_and_exact_hermite_polynomial() {
    let data = load(REFERENCE);
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let mut rep = Report::default();
    for case in section(&data, "krogh", 7) {
        let nm = name(case);
        let xi = floats(case, "xi");
        let yi = floats(case, "yi");
        let grid = floats(case, "grid");
        let kr = match KroghInterpolator::new(&xi, &yi) {
            Ok(k) => k,
            Err(e) => {
                rep.fail(format!("{nm}: KroghInterpolator::new failed: {e}"));
                continue;
            }
        };
        rep.property(
            "KroghInterpolator",
            "degree = N - 1",
            kr.degree() == xi.len() - 1,
            || nm.clone(),
        );
        for k in 0..4usize {
            let scipy = floats(case, &format!("scipy_d{k}"));
            let exact = floats(case, &format!("exact_d{k}"));
            let sens = floats(case, &format!("sens{k}"));
            let floor = 16.0 * f64::EPSILON * max_abs(&exact);
            let all = kr.derivatives(grid[0], 4);
            rep.property(
                "KroghInterpolator::derivatives",
                "returns the requested orders",
                matches!(&all, Ok(v) if v.len() == 4),
                || nm.clone(),
            );
            for (i, &g) in grid.iter().enumerate() {
                let got = if k == 0 {
                    kr.evaluate(g)
                } else {
                    kr.derivative(g, k)
                };
                match got {
                    Ok(v) => {
                        rep.check(
                            "KroghInterpolator",
                            &format!("P^({k}) vs exact"),
                            v,
                            exact[i],
                            1e-11 * sens[i].max(exact[i].abs()) + floor,
                            format!("{nm} x={g:e}"),
                        );
                        rep.check(
                            "KroghInterpolator",
                            &format!("P^({k}) vs scipy"),
                            v,
                            scipy[i],
                            1e-8 * sens[i].max(exact[i].abs()) + floor,
                            format!("{nm} x={g:e}"),
                        );
                        if let Ok(list) = kr.derivatives(g, 4) {
                            rep.property(
                                "KroghInterpolator::derivatives",
                                "equals derivative(x, k)",
                                list.get(k).copied() == Some(v),
                                || format!("{nm} x={g:e} order {k}"),
                            );
                        }
                        match krogh_interpolate(&xi, &yi, &[g], k) {
                            Ok(w) => rep.property(
                                "krogh_interpolate",
                                "equals the class",
                                w.len() == 1 && w[0] == v,
                                || format!("{nm} x={g:e} order {k}"),
                            ),
                            Err(e) => rep.fail(format!("{nm}: krogh_interpolate: {e}")),
                        }
                    }
                    Err(e) => rep.fail(format!("{nm} order {k} x={g:e}: {e}")),
                }
            }
        }
        // the data are reproduced (distinct nodes: exactly the interpolation property)
        let mut pos = 0usize;
        while pos < xi.len() {
            let mut end = pos;
            while end + 1 < xi.len() && xi[end + 1] == xi[pos] {
                end += 1;
            }
            for o in 0..=(end - pos) {
                let got = if o == 0 {
                    kr.evaluate(xi[pos])
                } else {
                    kr.derivative(xi[pos], o)
                };
                let scale = max_abs(&yi).max(1.0);
                rep.check(
                    "KroghInterpolator",
                    "reproduces the data (1e-9 of the data scale)",
                    got.unwrap_or(f64::NAN),
                    yi[pos + o],
                    1e-9 * scale,
                    format!("{nm} node {} derivative {o}", xi[pos]),
                );
            }
            pos = end + 1;
        }
    }
    // invalid input
    rep.property(
        "KroghInterpolator::new",
        "non-adjacent repeated nodes are an error (SciPy: Elements of xi can't be equal)",
        KroghInterpolator::new(&[0.0, 1.0, 0.0], &[1.0, 2.0, 3.0]).is_err(),
        || "0, 1, 0".into(),
    );
    rep.property(
        "KroghInterpolator::new",
        "empty / mismatched / non-finite input is an error",
        KroghInterpolator::new(&[], &[]).is_err()
            && KroghInterpolator::new(&[0.0, 1.0], &[1.0]).is_err()
            && KroghInterpolator::new(&[0.0, f64::NAN], &[1.0, 2.0]).is_err()
            && KroghInterpolator::new(&[0.0, 1.0], &[1.0, f64::INFINITY]).is_err(),
        || "validation".into(),
    );
    // power-of-two scaling is exact (points by 2^a, y^(j) by 2^(b - a j))
    let xi = [0.0, 0.0, 0.5, 0.5, 0.5, 1.5];
    let yi = [1.0, 2.0, -1.0, 0.5, 3.0, 0.25];
    if let Ok(base) = KroghInterpolator::new(&xi, &yi) {
        let (a, b) = (6, -4);
        let sx = 2.0_f64.powi(a);
        let x2: Vec<f64> = xi.iter().map(|v| v * sx).collect();
        let order = [0, 1, 0, 1, 2, 0];
        let y2: Vec<f64> = yi
            .iter()
            .zip(order)
            .map(|(v, o)| v * 2.0_f64.powi(b - a * o))
            .collect();
        match KroghInterpolator::new(&x2, &y2) {
            Ok(s) => {
                for t in [-0.7, 0.1, 0.6, 1.0, 2.0] {
                    let want = base.evaluate(t).unwrap_or(f64::NAN) * 2.0_f64.powi(b);
                    let got = s.evaluate(t * sx).unwrap_or(f64::NAN);
                    rep.property(
                        "KroghInterpolator",
                        "power-of-two scaling is bit exact",
                        got == want,
                        || format!("t={t}: {got:e} vs {want:e}"),
                    );
                }
            }
            Err(e) => rep.fail(format!("scaled Krogh: {e}")),
        }
    }
    let _ = Value::Null;
    rep.print_and_assert("KroghInterpolator");
}
