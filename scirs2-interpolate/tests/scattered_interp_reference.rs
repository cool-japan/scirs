//! Reference test of `interpnd::ScatteredInterpolator` against SciPy 1.17.0
//! (`NearestNDInterpolator`, `RBFInterpolator`) and independent NumPy / mpmath computations
//! (Shepard inverse distance weighting).
//!
//! The data file is produced by `scripts/reference_values/gen_interpolate_scattered_interp.py`.
//!
//! Mapping: `ScatteredInterpolationMethod::Nearest` = `NearestNDInterpolator`;
//! `IDW` with `ScatteredInterpolatorParams::IDW { power }` = Shepard's `sum w v / sum w`,
//! `w = d^-power`; `RBF` with `ScatteredInterpolatorParams::RBF { epsilon, rbf_type }` =
//! `RBFInterpolator(kernel, epsilon=epsilon, degree)` with `degree = -1` for the Gaussian and the
//! inverse multiquadric and `degree = 1` for the multiquadric and the thin plate spline.
//! `ExtrapolateMode`: the domain is the bounding box of the data; `Extrapolate` evaluates the
//! method, `Nan` gives NaN outside, `Error` fails outside, `Nearest` clamps to the box (the
//! reference is SciPy at the clamped query).
//!
//! Tolerances (stated, not fitted): values 1e-12 * max(max|data|, |reference|); for the RBF
//! methods additionally `2 u cond * max|data|` with `u = 2^-53` and `cond` the 2-norm condition
//! number of the augmented system, recorded by the generator (first-order bound of a dense
//! solve).

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::interpnd::{
    make_interp_scattered, ExtrapolateMode, RBFType, ScatteredInterpolationMethod,
    ScatteredInterpolator, ScatteredInterpolatorParams,
};
use serde_json::Value;
use std::collections::BTreeMap;

const REFERENCE: &str = include_str!("data/scattered_interp_reference.json");
const TOL: f64 = 1e-12;
const UNIT_ROUNDOFF: f64 = 1.110_223_024_625_156_5e-16;

fn num(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_else(|| panic!("number is not a string: {v}"))
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {v}: {e}"))
}

fn floats_of(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(num)
        .collect()
}

fn matrix(v: &Value) -> Array2<f64> {
    let rows = v.as_array().unwrap_or_else(|| panic!("matrix"));
    let d = floats_of(&rows[0]).len();
    let mut out = Array2::zeros((rows.len(), d));
    for (i, r) in rows.iter().enumerate() {
        for (j, x) in floats_of(r).into_iter().enumerate() {
            out[[i, j]] = x;
        }
    }
    out
}

fn setup(
    key: &str,
    spec: &Value,
) -> (
    ScatteredInterpolationMethod,
    Option<ScatteredInterpolatorParams<f64>>,
) {
    if key == "nearest" {
        return (ScatteredInterpolationMethod::Nearest, None);
    }
    if key.starts_with("idw") {
        let power = num(&spec["power"]);
        return (
            ScatteredInterpolationMethod::IDW,
            Some(ScatteredInterpolatorParams::IDW { power }),
        );
    }
    let rbf_type = match spec["kernel"].as_str() {
        Some("gaussian") => RBFType::Gaussian,
        Some("inverse_multiquadric") => RBFType::InverseMultiquadric,
        Some("multiquadric") => RBFType::Multiquadric,
        Some("thin_plate_spline") => RBFType::ThinPlateSpline,
        other => panic!("unknown kernel {other:?}"),
    };
    (
        ScatteredInterpolationMethod::RBF,
        Some(ScatteredInterpolatorParams::RBF {
            epsilon: num(&spec["epsilon"]),
            rbf_type,
        }),
    )
}

#[derive(Default)]
struct Worst {
    checked: usize,
    failed: usize,
    worst_ratio: f64,
    worst_abs: f64,
    place: String,
}

#[test]
fn scattered_interpolator_matches_references() {
    let data: Value = serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("bad JSON: {e}"));
    assert_eq!(data["meta"]["scipy"].as_str(), Some("1.17.0"));
    let cases = data["cases"].as_array().unwrap_or_else(|| panic!("cases"));
    assert!(cases.len() >= 2);
    let mut buckets: BTreeMap<String, Worst> = BTreeMap::new();
    let failures: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let mut record = |bucket: String, got: f64, want: f64, tol: f64, place: String| {
        let w = buckets.entry(bucket.clone()).or_default();
        w.checked += 1;
        let abs = if got.is_finite() {
            (got - want).abs()
        } else {
            f64::INFINITY
        };
        let ratio = if tol > 0.0 {
            abs / tol
        } else {
            f64::INFINITY * abs
        };
        let bad = abs.is_nan() || abs > tol;
        if bad {
            w.failed += 1;
            failures.borrow_mut().push(format!(
                "{bucket} {place}: got={got:e} want={want:e} tol={tol:.2e}"
            ));
        }
        if ratio > w.worst_ratio || w.place.is_empty() {
            w.worst_ratio = ratio;
            w.worst_abs = abs;
            w.place = place;
        }
    };

    for case in cases {
        let name = case["name"].as_str().unwrap_or("?").to_string();
        let points = matrix(&case["points"]);
        let values = Array1::from_vec(floats_of(&case["values"]));
        let queries = matrix(&case["queries"]);
        let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let d = points.ncols();
        let lo: Vec<f64> = (0..d)
            .map(|j| {
                points
                    .column(j)
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let hi: Vec<f64> = (0..d)
            .map(|j| {
                points
                    .column(j)
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        let n_q = queries.nrows();
        let oob: Vec<bool> = (0..n_q)
            .map(|i| (0..d).any(|j| queries[[i, j]] < lo[j] || queries[[i, j]] > hi[j]))
            .collect();
        let oob_rows: Vec<usize> = (0..n_q).filter(|&i| oob[i]).collect();
        assert!(!oob_rows.is_empty());
        for (key, spec) in case["methods"]
            .as_object()
            .unwrap_or_else(|| panic!("methods"))
        {
            let extrap = floats_of(&spec["extrap"]);
            let clamp = floats_of(&spec["clamp"]);
            assert_eq!(clamp.len(), oob_rows.len());
            let cond = spec.get("condition").map_or(0.0, num);
            let tol = |w: f64| (TOL * scale.max(w.abs())).max(2.0 * UNIT_ROUNDOFF * cond * scale);
            let (method, params) = setup(key, spec);
            let build = |mode: ExtrapolateMode| {
                ScatteredInterpolator::new(
                    points.clone(),
                    values.clone(),
                    method,
                    mode,
                    params.clone(),
                )
            };
            let bucket = |mode: &str| format!("{key} | {mode}");

            match build(ExtrapolateMode::Extrapolate).and_then(|it| it.__call__(&queries.view())) {
                Ok(got) => {
                    for i in 0..n_q {
                        let kind = if oob[i] {
                            "extrapolate (outside)"
                        } else {
                            "extrapolate (inside)"
                        };
                        record(
                            bucket(kind),
                            got[i],
                            extrap[i],
                            tol(extrap[i]),
                            format!("{name} q={i}"),
                        );
                    }
                }
                Err(e) => failures
                    .borrow_mut()
                    .push(format!("{name} {key} Extrapolate: {e}")),
            }
            match build(ExtrapolateMode::Nan).and_then(|it| it.__call__(&queries.view())) {
                Ok(got) => {
                    for i in 0..n_q {
                        if oob[i] {
                            record(
                                bucket("nan (outside)"),
                                if got[i].is_nan() { 0.0 } else { 1.0 },
                                0.0,
                                0.0,
                                format!("{name} q={i}"),
                            );
                        } else {
                            record(
                                bucket("nan (inside)"),
                                got[i],
                                extrap[i],
                                tol(extrap[i]),
                                format!("{name} q={i}"),
                            );
                        }
                    }
                }
                Err(e) => failures.borrow_mut().push(format!("{name} {key} Nan: {e}")),
            }
            match build(ExtrapolateMode::Nearest).and_then(|it| it.__call__(&queries.view())) {
                Ok(got) => {
                    for i in 0..n_q {
                        if !oob[i] {
                            record(
                                bucket("clamp (inside)"),
                                got[i],
                                extrap[i],
                                tol(extrap[i]),
                                format!("{name} q={i}"),
                            );
                        }
                    }
                    for (k, &i) in oob_rows.iter().enumerate() {
                        record(
                            bucket("clamp (outside)"),
                            got[i],
                            clamp[k],
                            tol(clamp[k]),
                            format!("{name} q={i}"),
                        );
                    }
                }
                Err(e) => failures
                    .borrow_mut()
                    .push(format!("{name} {key} Nearest: {e}")),
            }
            match build(ExtrapolateMode::Error) {
                Ok(it) => {
                    for i in 0..n_q {
                        let one = queries
                            .slice(scirs2_core::ndarray::s![i..i + 1, ..])
                            .to_owned();
                        let res = it.__call__(&one.view());
                        match (oob[i], res) {
                            (true, Ok(_)) => failures.borrow_mut().push(format!(
                                "{name} {key} Error mode accepted outside query {i}"
                            )),
                            (false, Err(e)) => failures.borrow_mut().push(format!(
                                "{name} {key} Error mode rejected inside query {i}: {e}"
                            )),
                            (false, Ok(v)) => record(
                                bucket("error mode (inside)"),
                                v[0],
                                extrap[i],
                                tol(extrap[i]),
                                format!("{name} q={i}"),
                            ),
                            (true, Err(_)) => {}
                        }
                    }
                }
                Err(e) => failures
                    .borrow_mut()
                    .push(format!("{name} {key} Error construction: {e}")),
            }
            // make_interp_scattered is the same object
            if let Ok(it) = make_interp_scattered(
                points.clone(),
                values.clone(),
                method,
                ExtrapolateMode::Extrapolate,
                params.clone(),
            ) {
                if let Ok(got) = it.__call__(&queries.view()) {
                    for i in (0..n_q).step_by(5) {
                        record(
                            bucket("make_interp_scattered"),
                            got[i],
                            extrap[i],
                            tol(extrap[i]),
                            format!("{name} q={i}"),
                        );
                    }
                }
            }
        }
    }
    println!(
        "{:<46} {:>7} {:>7} {:>11} {:>11}  worst at",
        "method | mode", "checked", "failed", "worst_abs", "worst/tol"
    );
    for (k, w) in &buckets {
        println!(
            "{:<46} {:>7} {:>7} {:>11.3e} {:>11.3e}  {}",
            k, w.checked, w.failed, w.worst_abs, w.worst_ratio, w.place
        );
    }
    let failures = failures.into_inner();
    for f in failures.iter().take(20) {
        println!("FAILURE: {f}");
    }
    println!("SUMMARY: {} failure lines", failures.len());
    assert!(
        failures.is_empty(),
        "{} checks deviate from the references; the first 20 are printed above",
        failures.len()
    );
}

/// NaN coordinates give NaN, parameters of the wrong method and invalid parameters are errors,
/// parameters are really used (different epsilon / kernel / power give different values).
#[test]
fn options_are_honoured_or_refused() {
    let points = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.1, 0.2, 1.0, 1.1, 0.9, 0.5, 0.45],
    )
    .expect("shape");
    let values = Array1::from_vec(vec![0.0, 1.0, 2.0, 3.5, 1.2]);
    let q = Array2::from_shape_vec((3, 2), vec![f64::NAN, 0.5, 0.4, 0.3, 0.7, f64::NAN])
        .expect("shape");
    let mk = |m, p| {
        ScatteredInterpolator::new(
            points.clone(),
            values.clone(),
            m,
            ExtrapolateMode::Extrapolate,
            p,
        )
    };
    let rbf = |eps: f64, t| {
        Some(ScatteredInterpolatorParams::RBF {
            epsilon: eps,
            rbf_type: t,
        })
    };
    for (m, p) in [
        (ScatteredInterpolationMethod::Nearest, None),
        (ScatteredInterpolationMethod::IDW, None),
        (ScatteredInterpolationMethod::RBF, None),
    ] {
        let got = mk(m, p).expect("build").__call__(&q.view()).expect("call");
        assert!(
            got[0].is_nan() && got[2].is_nan() && got[1].is_finite(),
            "{m:?}: {got:?}"
        );
    }
    // wrong / invalid parameters
    assert!(mk(
        ScatteredInterpolationMethod::RBF,
        Some(ScatteredInterpolatorParams::IDW { power: 2.0 })
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::IDW,
        rbf(1.0, RBFType::Gaussian)
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::Nearest,
        Some(ScatteredInterpolatorParams::IDW { power: 2.0 })
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::IDW,
        Some(ScatteredInterpolatorParams::IDW { power: 0.0 })
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::IDW,
        Some(ScatteredInterpolatorParams::IDW { power: -1.0 })
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::RBF,
        rbf(0.0, RBFType::Gaussian)
    )
    .is_err());
    assert!(mk(
        ScatteredInterpolationMethod::RBF,
        rbf(f64::NAN, RBFType::Multiquadric)
    )
    .is_err());
    // parameters change the result
    let xi = Array2::from_shape_vec((1, 2), vec![0.3, 0.6]).expect("shape");
    let eval = |m, p| mk(m, p).expect("build").__call__(&xi.view()).expect("call")[0];
    let a = eval(
        ScatteredInterpolationMethod::RBF,
        rbf(1.0, RBFType::Gaussian),
    );
    let b = eval(
        ScatteredInterpolationMethod::RBF,
        rbf(2.0, RBFType::Gaussian),
    );
    let c = eval(
        ScatteredInterpolationMethod::RBF,
        rbf(1.0, RBFType::InverseMultiquadric),
    );
    assert!((a - b).abs() > 1e-6 && (a - c).abs() > 1e-6, "{a} {b} {c}");
    let p2 = eval(
        ScatteredInterpolationMethod::IDW,
        Some(ScatteredInterpolatorParams::IDW { power: 2.0 }),
    );
    let p4 = eval(
        ScatteredInterpolationMethod::IDW,
        Some(ScatteredInterpolatorParams::IDW { power: 4.0 }),
    );
    assert!((p2 - p4).abs() > 1e-6);
    // dimension mismatch, mismatched lengths
    let bad = Array2::from_shape_vec((1, 3), vec![0.0, 0.0, 0.0]).expect("shape");
    assert!(mk(ScatteredInterpolationMethod::Nearest, None)
        .expect("build")
        .__call__(&bad.view())
        .is_err());
    assert!(ScatteredInterpolator::new(
        points.clone(),
        Array1::from_vec(vec![1.0]),
        ScatteredInterpolationMethod::Nearest,
        ExtrapolateMode::Nan,
        None
    )
    .is_err());
    // an RBF model passes through its data (exact interpolation)
    let it = mk(
        ScatteredInterpolationMethod::RBF,
        rbf(1.0, RBFType::ThinPlateSpline),
    )
    .expect("build");
    let at_data = it.__call__(&points.view()).expect("call");
    for i in 0..5 {
        assert!((at_data[i] - values[i]).abs() < 1e-10, "{i}");
    }
}
