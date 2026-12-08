//! Reference tests for `scattered_nd::ScatteredNdInterpolator` (Shepard, modified Shepard,
//! nearest neighbour, k-nearest-neighbour averaging, natural neighbour / Sibson).
//!
//! None of these methods is a SciPy object (`NearestNDInterpolator` is covered in
//! `scattered_nd_reference.rs`), so the documented definitions are pinned by independent dense
//! computations: mpmath with 40 digits for the weighted means, NumPy + Qhull + polygon clipping
//! for the Sibson coordinates; see `scripts/reference_values/gen_interpolate_scattered_nd_methods.py`.
//!
//! Tolerances: `1e-13` relative for the means (a handful of roundings of well-scaled weights;
//! the queries are away from the data), `1e-11` for Sibson (areas from polygon clipping).

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_interpolate::scattered_nd::{
    DistanceMetric, ScatteredNdInterpolator, ScatteredNdMethod,
};
use serde_json::Value;

const REFERENCE_JSON: &str = include_str!("data/scattered_nd_methods_reference.json");
const MEAN_TOLERANCE: f64 = 1e-13;
const SIBSON_TOLERANCE: f64 = 1e-11;

fn load() -> Value {
    serde_json::from_str(REFERENCE_JSON).expect("reference JSON must parse")
}

fn field<'a>(row: &'a Value, key: &str) -> &'a Value {
    row.get(key)
        .unwrap_or_else(|| panic!("missing field {key}"))
}

fn text<'a>(row: &'a Value, key: &str) -> &'a str {
    field(row, key)
        .as_str()
        .unwrap_or_else(|| panic!("{key} is not a string"))
}

fn number(value: &Value) -> f64 {
    let s = value
        .as_str()
        .unwrap_or_else(|| panic!("expected a string number, got {value}"));
    if s == "nan" {
        return f64::NAN;
    }
    s.parse::<f64>()
        .unwrap_or_else(|e| panic!("cannot parse {s}: {e}"))
}

fn list(row: &Value, key: &str) -> Vec<f64> {
    field(row, key)
        .as_array()
        .unwrap_or_else(|| panic!("{key} is not a list"))
        .iter()
        .map(number)
        .collect()
}

fn matrix(row: &Value, key: &str) -> Array2<f64> {
    let rows = field(row, key)
        .as_array()
        .unwrap_or_else(|| panic!("{key} is not a matrix"));
    let width = rows[0].as_array().map_or(0, Vec::len);
    let flat: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.as_array().expect("row").iter().map(number))
        .collect();
    Array2::from_shape_vec((rows.len(), width), flat).expect("rectangular")
}

fn metric_of(name: &str) -> DistanceMetric {
    match name {
        "euclidean" => DistanceMetric::Euclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "chebyshev" => DistanceMetric::Chebyshev,
        "minkowski3" => DistanceMetric::Minkowski(3.0),
        other => panic!("unknown metric {other}"),
    }
}

fn check(label: &str, got: &[f64], want: &[f64], tol: f64, failures: &mut Vec<String>) -> f64 {
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g.is_nan() != w.is_nan() {
            failures.push(format!("{label} #{i}: got {g:e}, want {w:e}"));
            continue;
        }
        if g.is_nan() {
            continue;
        }
        let e = ((g - w) / scale).abs();
        worst = worst.max(e);
        if e > tol {
            failures.push(format!(
                "{label} #{i}: got {g:e}, want {w:e}, error {e:.2e}"
            ));
        }
    }
    worst
}

fn finish(what: &str, checks: usize, failures: &[String]) {
    for l in failures.iter().take(20) {
        println!("    {l}");
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} {what} checks failed",
        failures.len()
    );
}

#[test]
fn shepard_knn_and_nearest_match_the_documented_definitions() {
    let doc = load();
    let mut failures = Vec::new();
    let mut checks = 0;
    for set in field(&doc, "sets").as_array().expect("sets") {
        let name = text(set, "name");
        let points = matrix(set, "points");
        let values = Array1::from(list(set, "values"));
        let queries = matrix(set, "queries");
        let mut run = |label: String, method: ScatteredNdMethod, metric: &str, want: Vec<f64>| {
            let interp = ScatteredNdInterpolator::new(
                points.clone(),
                values.clone(),
                method,
                metric_of(metric),
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
            let got = interp
                .evaluate(&queries.view())
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            checks += 1;
            let worst = check(
                &label,
                got.as_slice().expect("contiguous"),
                &want,
                MEAN_TOLERANCE,
                &mut failures,
            );
            println!("[{label}] worst scaled error {worst:.2e}");
        };
        for row in field(set, "shepard").as_array().expect("shepard") {
            let metric = text(row, "metric");
            let power: f64 = text(row, "power").parse().expect("power");
            let k = field(row, "k").as_u64().expect("k") as usize;
            let method = if k == 0 {
                ScatteredNdMethod::Shepard { power }
            } else {
                ScatteredNdMethod::ModifiedShepard {
                    power,
                    num_neighbors: k,
                }
            };
            run(
                format!("{name} Shepard {metric} p={power} k={k}"),
                method,
                metric,
                list(row, "values"),
            );
        }
        for row in field(set, "knn").as_array().expect("knn") {
            let metric = text(row, "metric");
            let k = field(row, "k").as_u64().expect("k") as usize;
            run(
                format!("{name} KNN {metric} k={k}"),
                ScatteredNdMethod::KNearestNeighbor { k },
                metric,
                list(row, "values"),
            );
        }
        for row in field(set, "nearest").as_array().expect("nearest") {
            let metric = text(row, "metric");
            run(
                format!("{name} nearest {metric}"),
                ScatteredNdMethod::NearestNeighbor,
                metric,
                list(row, "values"),
            );
        }
    }
    finish("scattered methods", checks, &failures);
}

fn sibson_interpolator(points: &Array2<f64>, values: &[f64]) -> ScatteredNdInterpolator<f64> {
    ScatteredNdInterpolator::new(
        points.clone(),
        Array1::from(values.to_vec()),
        ScatteredNdMethod::NaturalNeighbor,
        DistanceMetric::Euclidean,
    )
    .expect("natural neighbour interpolator")
}

/// Sibson coordinates: the reference computes the stolen Voronoi areas with Qhull and polygon
/// clipping.  Linear data must be reproduced exactly (linear precision), data points return their
/// value, points outside the hull are NaN, a hull-edge midpoint is the average of the end points.
#[test]
fn natural_neighbour_is_sibson_interpolation() {
    let doc = load();
    let s = field(&doc, "sibson");
    let points = matrix(s, "points");
    let queries = matrix(s, "queries");
    let mut failures = Vec::new();

    let interp = sibson_interpolator(&points, &list(s, "values"));
    let got: Vec<f64> = queries
        .rows()
        .into_iter()
        .map(|q| interp.evaluate_point(&q).expect("evaluation"))
        .collect();
    let want = list(s, "reference");
    let worst = check("Sibson", &got, &want, SIBSON_TOLERANCE, &mut failures);
    println!(
        "[Sibson] {} queries, worst scaled error {worst:.2e}",
        want.len()
    );

    let lin = sibson_interpolator(&points, &list(s, "linear_values"));
    let got_lin: Vec<f64> = queries
        .rows()
        .into_iter()
        .map(|q| lin.evaluate_point(&q).expect("evaluation"))
        .collect();
    let want_lin = list(s, "linear_reference");
    let worst_lin = check(
        "Sibson linear precision",
        &got_lin,
        &want_lin,
        SIBSON_TOLERANCE,
        &mut failures,
    );
    // the reference of the linear data is itself the exact linear function
    let mut worst_exact = 0.0_f64;
    for (q, g) in queries.rows().into_iter().zip(got_lin.iter()) {
        if g.is_nan() {
            continue;
        }
        worst_exact = worst_exact.max((g - (1.0 + 2.0 * q[0] - 3.0 * q[1])).abs());
    }
    println!("[Sibson] linear data: error vs reference {worst_lin:.2e}, vs the exact linear function {worst_exact:.2e}");
    if worst_exact > 1e-11 {
        failures.push(format!("linear data not reproduced: {worst_exact:e}"));
    }
    // outside the hull: NaN (the last-but-two entries are outside points by construction)
    let n = want.len();
    for (idx, w) in want.iter().enumerate() {
        if w.is_nan() && !got[idx].is_nan() {
            failures.push(format!(
                "query {idx} is outside the hull but got {}",
                got[idx]
            ));
        }
    }
    let mid = field(s, "edge_midpoint_index").as_u64().expect("index") as usize;
    let edge_ref = number(field(s, "edge_midpoint_reference"));
    if (got[mid] - edge_ref).abs() > 1e-12 {
        failures.push(format!("hull edge midpoint {} vs {edge_ref}", got[mid]));
    }
    // data points: exact
    let values = list(s, "values");
    for (i, want_value) in values.iter().enumerate().take(3) {
        let g = interp.evaluate_point(&points.row(i)).expect("evaluation");
        if g != *want_value {
            failures.push(format!("data point {i}: {g} vs {want_value}"));
        }
    }
    finish("Sibson", n + 5, &failures);
}

#[test]
fn natural_neighbour_3d_is_an_explicit_error() {
    let pts = Array2::from_shape_vec(
        (5, 3),
        vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
    )
    .expect("5 x 3");
    let result = ScatteredNdInterpolator::new(
        pts,
        Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        ScatteredNdMethod::NaturalNeighbor,
        DistanceMetric::Euclidean,
    );
    assert!(result.is_err());
}

/// Distances scale exactly with a power-of-two scaling, so the means do too (no absolute
/// threshold such as "distance below 1e-12 means exact match" may remain).
#[test]
fn means_are_exactly_invariant_under_power_of_two_scaling() {
    let doc = load();
    let set = &field(&doc, "sets").as_array().expect("sets")[0];
    let points = matrix(set, "points");
    let values = Array1::from(list(set, "values"));
    let queries = matrix(set, "queries");
    for method in [
        ScatteredNdMethod::Shepard { power: 2.0 },
        ScatteredNdMethod::ModifiedShepard {
            power: 3.5,
            num_neighbors: 6,
        },
        ScatteredNdMethod::KNearestNeighbor { k: 4 },
        ScatteredNdMethod::NearestNeighbor,
    ] {
        let base = ScatteredNdInterpolator::new(
            points.clone(),
            values.clone(),
            method,
            DistanceMetric::Euclidean,
        )
        .expect("interpolator")
        .evaluate(&queries.view())
        .expect("evaluation");
        for (kp, kv) in [(-40_i32, 10_i32), (45, -20)] {
            let sp = 2.0_f64.powi(kp);
            let sv = 2.0_f64.powi(kv);
            let got = ScatteredNdInterpolator::new(
                points.mapv(|v| v * sp),
                values.mapv(|v| v * sv),
                method,
                DistanceMetric::Euclidean,
            )
            .expect("interpolator")
            .evaluate(&queries.mapv(|v| v * sp).view())
            .expect("evaluation");
            for (b, g) in base.iter().zip(got.iter()) {
                assert_eq!(g.to_bits(), (b * sv).to_bits(), "{method:?} scale 2^{kp}");
            }
        }
    }
    // a query closer than 1e-12 to a data point is NOT that data point (it used to be)
    let tiny = ScatteredNdInterpolator::new(
        Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1e-9, 0.0, 0.0, 1e-9]).expect("3 x 2"),
        Array1::from(vec![1.0, 2.0, 3.0]),
        ScatteredNdMethod::Shepard { power: 2.0 },
        DistanceMetric::Euclidean,
    )
    .expect("interpolator");
    let v = tiny
        .evaluate_point(&scirs2_core::ndarray::arr1(&[0.4e-9, 0.0]).view())
        .expect("value");
    assert!(
        v > 1.2 && v < 2.0,
        "tiny-scale data must be interpolated, got {v}"
    );
}

#[test]
fn invalid_input_is_an_error() {
    let pts = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).expect("3 x 2");
    let vals = Array1::from(vec![1.0, 2.0, 3.0]);
    let nn = ScatteredNdInterpolator::new(
        pts.clone(),
        vals.clone(),
        ScatteredNdMethod::NearestNeighbor,
        DistanceMetric::Euclidean,
    )
    .expect("interpolator");
    assert!(nn
        .evaluate_point(&scirs2_core::ndarray::arr1(&[f64::NAN, 0.0]).view())
        .is_err());
    let bad =
        Array2::from_shape_vec((3, 2), vec![0.0, f64::NAN, 1.0, 0.0, 0.0, 1.0]).expect("3 x 2");
    assert!(ScatteredNdInterpolator::new(
        bad,
        vals.clone(),
        ScatteredNdMethod::NearestNeighbor,
        DistanceMetric::Euclidean
    )
    .is_err());
    assert!(ScatteredNdInterpolator::new(
        pts.clone(),
        vals.clone(),
        ScatteredNdMethod::Shepard { power: 0.0 },
        DistanceMetric::Euclidean
    )
    .is_err());
    assert!(ScatteredNdInterpolator::new(
        pts,
        vals,
        ScatteredNdMethod::KNearestNeighbor { k: 4 },
        DistanceMetric::Euclidean
    )
    .is_err());
}
