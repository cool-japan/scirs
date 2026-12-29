//! The matrix functions against reference values with 200 digits (mpmath, see `data.rs`).
//!
//! The error allowed is a small multiple of the unit roundoff times the condition number of
//! the function at the matrix, which is the best that any algorithm can promise.

// the reference values are written as the other programs printed them
#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod copies;
mod data;

use data::REFERENCES;
use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_linalg::matrix_functions as mf;
use scirs2_linalg::LinalgResult;

fn norm1(a: &Array2<f64>) -> f64 {
    (0..a.ncols())
        .map(|j| a.column(j).iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, |m, x| if x > m || x.is_nan() { x } else { m })
}

fn matrix(n: usize, values: &[f64]) -> Array2<f64> {
    Array2::from_shape_vec((n, n), values.to_vec()).expect("reference shape")
}

fn evaluate_f64(function: &str, a: &ArrayView2<f64>) -> LinalgResult<Array2<f64>> {
    match function {
        "expm" => mf::expm(a, None),
        "logm" => mf::logm(a),
        "sqrtm" => mf::sqrtm(a, 100, 1e-14),
        "cosm" => mf::cosm(a),
        "sinm" => mf::sinm(a),
        "tanm" => mf::tanm(a),
        "coshm" => mf::coshm(a),
        "sinhm" => mf::sinhm(a),
        "tanhm" => mf::tanhm(a),
        "signm" => mf::signm(a),
        "acosm" => mf::acosm(a),
        "asinm" => mf::asinm(a),
        "atanm" => mf::atanm(a),
        "pow13" => mf::matrix_power(a, 0.3),
        "pow27" => mf::matrix_power(a, 2.7),
        "powm15" => mf::fractionalmatrix_power(a, -1.5, "schur"),
        other => panic!("no function for {other}"),
    }
}

fn evaluate_f32(function: &str, a: &ArrayView2<f32>) -> LinalgResult<Array2<f32>> {
    match function {
        "expm" => mf::expm(a, None),
        "logm" => mf::logm(a),
        "sqrtm" => mf::sqrtm(a, 100, 1e-6),
        "cosm" => mf::cosm(a),
        "sinm" => mf::sinm(a),
        "tanm" => mf::tanm(a),
        "coshm" => mf::coshm(a),
        "sinhm" => mf::sinhm(a),
        "tanhm" => mf::tanhm(a),
        "signm" => mf::signm(a),
        "acosm" => mf::acosm(a),
        "asinm" => mf::asinm(a),
        "atanm" => mf::atanm(a),
        "pow13" => mf::matrix_power(a, 0.3),
        "pow27" => mf::matrix_power(a, 2.7),
        "powm15" => mf::fractionalmatrix_power(a, -1.5, "schur"),
        other => panic!("no function for {other}"),
    }
}

/// Compares every reference value of the functions in `functions`; reports all misses at once.
fn check(functions: &[&str]) {
    let mut misses = Vec::new();
    let mut seen = 0;
    for r in REFERENCES
        .iter()
        .filter(|r| functions.contains(&r.function))
    {
        seen += 1;
        let expected = matrix(r.n, r.expected);
        let input = matrix(r.n, r.input);
        let scale = norm1(&expected);
        let mut judge = |kind: &str, unit: f64, value: Result<Array2<f64>, String>| {
            let allowed = 20.0 * r.n as f64 * unit * r.condition.max(1.0);
            match value {
                Ok(v) => {
                    let error = norm1(&(&v - &expected)) / scale;
                    println!(
                        "{} {} {kind}: {error:.2e} (allowed {allowed:.2e})",
                        r.function, r.name
                    );
                    if error.is_nan() || error > allowed {
                        misses.push(format!(
                            "{} {} {kind}: relative error {error:.2e}, allowed {allowed:.2e}",
                            r.function, r.name
                        ));
                    }
                }
                Err(e) => misses.push(format!("{} {} {kind}: {e}", r.function, r.name)),
            }
        };
        judge(
            "f64",
            f64::EPSILON,
            evaluate_f64(r.function, &input.view()).map_err(|e| e.to_string()),
        );
        judge(
            "f32",
            f64::from(f32::EPSILON),
            evaluate_f32(r.function, &input.mapv(|x| x as f32).view())
                .map(|v| v.mapv(f64::from))
                .map_err(|e| e.to_string()),
        );
    }
    assert!(seen > 0, "no reference values for {functions:?}");
    assert!(
        misses.is_empty(),
        "{} misses:\n{}",
        misses.len(),
        misses.join("\n")
    );
}

#[test]
fn expm_reference() {
    check(&["expm"]);
}

#[test]
fn logm_reference() {
    check(&["logm"]);
}

#[test]
fn sqrtm_reference() {
    check(&["sqrtm"]);
}

#[test]
fn sine_and_cosine_reference() {
    check(&["cosm", "sinm", "tanm"]);
}

#[test]
fn hyperbolic_reference() {
    check(&["coshm", "sinhm", "tanhm"]);
}

#[test]
fn inverse_trigonometric_reference() {
    check(&["acosm", "asinm", "atanm"]);
}

#[test]
fn signm_reference() {
    check(&["signm"]);
}

#[test]
fn fractional_power_reference() {
    check(&["pow13", "pow27", "powm15"]);
}

/// exp(b * J) of a nilpotent shift is a polynomial with known coefficients b^k / k!.
#[test]
fn expm_nilpotent_shift_of_order_30() {
    let n = 30;
    let b = 7.5_f64;
    let a = Array2::from_shape_fn((n, n), |(i, j)| if j == i + 1 { b } else { 0.0 });
    let e = mf::expm(&a.view(), None).expect("expm");
    let mut expected = Array2::<f64>::zeros((n, n));
    let mut c = 1.0;
    for k in 0..n {
        for i in 0..n - k {
            expected[[i, i + k]] = c;
        }
        c *= b / (k + 1) as f64;
    }
    let error = norm1(&(&e - &expected)) / norm1(&expected);
    assert!(error < 1e-13, "relative error {error:.2e}");
}

/// exp(u v') = I + (e^s - 1) / s * u v' with s = v'u, for n = 100.
#[test]
fn expm_rank_one_of_order_100() {
    let n = 100;
    let u: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
    let v: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.7 + 0.4).sin() * 0.05)
        .collect();
    let s: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
    let a = Array2::from_shape_fn((n, n), |(i, j)| u[i] * v[j]);
    let c = s.exp_m1() / s;
    let expected = Array2::from_shape_fn((n, n), |(i, j)| {
        c * a[[i, j]] + if i == j { 1.0 } else { 0.0 }
    });
    let e = mf::expm(&a.view(), None).expect("expm");
    let error = norm1(&(&e - &expected)) / norm1(&expected);
    assert!(error < 1e-13, "relative error {error:.2e}");
}

/// A matrix without a real logarithm or root must not get a wrong real one.
#[test]
fn no_real_result_is_an_error() {
    for rows in [
        [[1.0_f64, 2.0], [3.0, -4.0]], // one negative eigenvalue
        [[-1.0, 0.5], [0.0, -2.0]],    // two different negative eigenvalues
        [[-1.0, 1.0], [0.0, -1.0]],    // a defective negative eigenvalue
    ] {
        let a = Array2::from_shape_fn((2, 2), |(i, j)| rows[i][j]);
        assert!(mf::logm(&a.view()).is_err(), "logm {a}");
        assert!(mf::sqrtm(&a.view(), 100, 1e-12).is_err(), "sqrtm {a}");
        assert!(mf::matrix_power(&a.view(), 0.3).is_err(), "power {a}");
    }
    let singular = Array2::from_shape_vec((2, 2), vec![1.0_f64, 1.0, 1.0, 1.0]).expect("shape");
    assert!(
        mf::logm(&singular.view()).is_err(),
        "logm of a singular matrix"
    );
    // ... but its principal square root exists
    let root = mf::sqrtm(&singular.view(), 100, 1e-12).expect("sqrtm of a singular matrix");
    assert!(norm1(&(root.dot(&root) - &singular)) < 1e-12, "{root}");
}

#[test]
fn integer_powers_of_a_general_matrix() {
    let a = Array2::from_shape_vec(
        (3, 3),
        vec![1.0_f64, -2.0, 0.5, 2.0, 1.0, 0.25, 0.0, 0.5, 3.0],
    )
    .expect("shape");
    let inverse_square = mf::matrix_power(&a.view(), -2.0).expect("power -2");
    let identity = inverse_square.dot(&a).dot(&a);
    assert!(norm1(&(identity - Array2::<f64>::eye(3))) < 1e-13);
}

#[test]
fn values_that_are_not_finite_are_refused() {
    for bad in [f64::NAN, f64::INFINITY] {
        let a = Array2::from_shape_vec((2, 2), vec![1.0, bad, 0.0, 1.0]).expect("shape");
        assert!(mf::expm(&a.view(), None).is_err());
        assert!(mf::logm(&a.view()).is_err());
        assert!(mf::sqrtm(&a.view(), 100, 1e-12).is_err());
    }
}
