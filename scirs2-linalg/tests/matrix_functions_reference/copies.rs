//! Every public function of the crate that computes one of the matrix functions, under whatever
//! name, against the same reference values.

use super::{data::REFERENCES, matrix, norm1};
use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::Complex;
use scirs2_linalg::matrix_functions::{
    advanced, interpolation, pade, roots, sign_function, sqrt_matrix, trig_schur,
};
use scirs2_linalg::matrix_functions_zolotarev::{
    logm_zolotarev, signm_zolotarev, sqrtm_zolotarev, ZolotarevConfig,
};
use scirs2_linalg::{
    matrix_functions as mf, matrix_functions_extended as extended, matrix_ode, matrix_polynomial,
    special, LinalgResult,
};
use std::sync::mpsc;
use std::time::Duration;

type Copy = (
    &'static str,
    fn(&ArrayView2<f64>) -> LinalgResult<Array2<f64>>,
);

/// All names, or the symmetric positive definite matrix only
const ALL: &[&str] = &[
    "general2",
    "moler_van_loan",
    "rotation",
    "tiny",
    "small",
    "jordan3",
    "general5",
    "spd4",
    "complex_pair",
    "spread",
    "small_scale",
    "close_eigs",
];
const SPD: &[&str] = &["spd4", "small_scale"];

fn check(function: &str, names: &[&str], copies: &[Copy]) {
    let mut misses = Vec::new();
    for r in REFERENCES
        .iter()
        .filter(|r| r.function == function && names.contains(&r.name))
    {
        let a = matrix(r.n, r.input);
        let expected = matrix(r.n, r.expected);
        let allowed = 40.0 * r.n as f64 * f64::EPSILON * r.condition.max(1.0);
        for (name, copy) in copies {
            match copy(&a.view()) {
                Ok(x) => {
                    let error = norm1(&(x - &expected)) / norm1(&expected);
                    if error.is_nan() || error > allowed {
                        misses.push(format!("{name} {}: relative error {error:.2e}", r.name));
                    }
                }
                Err(e) => misses.push(format!("{name} {}: {e}", r.name)),
            }
        }
    }
    assert!(
        misses.is_empty(),
        "{} misses:\n{}",
        misses.len(),
        misses.join("\n")
    );
}

fn rows(a: &ArrayView2<f64>) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}

fn from_rows(rows: Vec<Vec<f64>>) -> Array2<f64> {
    let n = rows.len();
    Array2::from_shape_vec((n, n), rows.concat()).expect("square")
}

#[test]
fn exponentials() {
    check(
        "expm",
        ALL,
        &[
            ("special::expm", |a| special::expm(a, None)),
            ("pade::pade_expm", pade::pade_expm),
            ("pade::expm_frechet", |a| {
                Ok(pade::expm_frechet(a, &Array2::eye(a.nrows()).view())?.0)
            }),
            ("interpolation::pade_expm", interpolation::pade_expm),
            ("matrix_ode::matrix_exp", |a| {
                Ok(from_rows(matrix_ode::matrix_exp(&rows(a), a.nrows())))
            }),
            ("complex::enhanced_ops::matrix_exp", |a| {
                let c = a.mapv(|x| Complex::new(x, 0.0));
                Ok(scirs2_linalg::complex::enhanced_ops::matrix_exp(&c.view())?.mapv(|z| z.re))
            }),
        ],
    );
}

/// The derivative of the exponential in the direction of the matrix itself is `A exp(A)`.
#[test]
fn derivative_of_the_exponential() {
    for r in REFERENCES.iter().filter(|r| r.function == "expm") {
        let a = matrix(r.n, r.input);
        let expected = a.dot(&matrix(r.n, r.expected));
        let (_, l) = pade::expm_frechet(&a.view(), &a.view()).expect("expm_frechet");
        let l2 = from_rows(matrix_ode::frechet_derivative_expm(
            &rows(&a.view()),
            &rows(&a.view()),
            r.n,
        ));
        let allowed = 1e-13 * r.condition.max(1.0) * norm1(&a) * norm1(&matrix(r.n, r.expected));
        for (name, x) in [("pade", l), ("matrix_ode", l2)] {
            let error = norm1(&(x - &expected));
            assert!(
                error <= allowed,
                "{name} {}: {error:.2e} > {allowed:.2e}",
                r.name
            );
        }
    }
}

/// Runs a function that did not return for matrices with a norm above 1.
#[test]
fn action_of_the_exponential_returns() {
    use scirs2_linalg::matrix_dynamics::{matrix_exp_action, DynamicsConfig};
    for r in REFERENCES
        .iter()
        .filter(|r| r.function == "expm" && r.name != "nonnormal")
    {
        let a = matrix(r.n, r.input);
        let n = r.n;
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let x = matrix_exp_action(
                &a.view(),
                &Array2::eye(n).view(),
                1.0,
                &DynamicsConfig::default(),
            );
            let _ = sender.send(x);
        });
        let x = receiver
            .recv_timeout(Duration::from_secs(20))
            .unwrap_or_else(|_| panic!("{}: no result after 20 s", r.name))
            .expect("matrix_exp_action");
        let expected = matrix(r.n, r.expected);
        let error = norm1(&(x - &expected)) / norm1(&expected);
        assert!(
            error < 1e-13 * r.condition.max(1.0),
            "{}: {error:.2e}",
            r.name
        );
    }
}

#[test]
fn logarithms() {
    check(
        "logm",
        ALL,
        &[
            ("special::logm", special::logm),
            ("roots::logm", roots::logm),
            ("extended::logm_iss", |a| extended::logm_iss(a, None)),
            ("matrix_ode::matrix_log", |a| {
                Ok(from_rows(matrix_ode::matrix_log(&rows(a), a.nrows())?))
            }),
            (
                "matrix_polynomial::matrix_log_schur",
                matrix_polynomial::matrix_log_schur,
            ),
        ],
    );
    check(
        "logm",
        SPD,
        &[("logm_zolotarev", |a| {
            logm_zolotarev(a, &ZolotarevConfig::default())
        })],
    );
}

#[test]
fn square_roots() {
    check(
        "sqrtm",
        ALL,
        &[
            ("special::sqrtm", special::sqrtm),
            ("roots::sqrtm", roots::sqrtm),
            ("roots::sqrtm_denman_beavers", |a| {
                roots::sqrtm_denman_beavers(a, None, None)
            }),
            ("sqrt_matrix::sqrtm", |a| sqrt_matrix::sqrtm(a, None, None)),
            ("sqrt_matrix::sqrtm_product_db", |a| {
                sqrt_matrix::sqrtm_product_db(a, None, None)
            }),
            ("extended::sqrt_schur", extended::sqrt_schur),
            ("extended::sqrt_denman_beavers", |a| {
                Ok(extended::sqrt_denman_beavers(a, None, None)?.sqrt)
            }),
            ("matrix_ode::matrix_sqrt", |a| {
                Ok(from_rows(matrix_ode::matrix_sqrt(&rows(a), a.nrows())?))
            }),
            (
                "matrix_polynomial::matrix_sqrt_schur",
                matrix_polynomial::matrix_sqrt_schur,
            ),
        ],
    );
    check(
        "sqrtm",
        SPD,
        &[
            ("sqrtm_zolotarev", |a| {
                sqrtm_zolotarev(a, &ZolotarevConfig::default())
            }),
            (
                "sqrtm_positive_definite",
                sqrt_matrix::sqrtm_positive_definite,
            ),
        ],
    );
}

#[test]
fn signs() {
    check(
        "signm",
        ALL,
        &[
            ("special::signm", |a| special::signm(a, 100, 1e-14)),
            ("sign_function::signm", |a| {
                sign_function::signm(a, None, None)
            }),
            ("extended::sign_roberts", |a| {
                Ok(extended::sign_roberts(a, None, None)?.sign)
            }),
            ("advanced::matrix_sign", |a| {
                advanced::matrix_sign(a, None, None)
            }),
        ],
    );
    check(
        "signm",
        SPD,
        &[("signm_zolotarev", |a| {
            signm_zolotarev(a, &ZolotarevConfig::default())
        })],
    );
    // The iteration of Schulz converges for some matrices only. For others it returned NaN.
    let schulz: Copy = ("signm_schulz", |a| {
        sign_function::signm_schulz(a, None, None)
    });
    check(
        "signm",
        &["general2", "tiny", "small", "jordan3", "spd4"],
        &[schulz],
    );
    let diverges = REFERENCES
        .iter()
        .find(|r| r.function == "signm" && r.name == "complex_pair")
        .expect("reference");
    assert!(schulz.1(&matrix(diverges.n, diverges.input).view()).is_err());
}

#[test]
fn trigonometric_and_hyperbolic_functions() {
    check(
        "cosm",
        ALL,
        &[
            ("cosm_schur", trig_schur::cosm_schur),
            ("sincos_expm", |a| Ok(trig_schur::sincos_expm(a)?.0)),
            ("matrix_ode::matrix_cos", |a| {
                Ok(from_rows(matrix_ode::matrix_cos(&rows(a), a.nrows())))
            }),
        ],
    );
    check(
        "sinm",
        ALL,
        &[
            ("sinm_schur", trig_schur::sinm_schur),
            ("sincos_expm", |a| Ok(trig_schur::sincos_expm(a)?.1)),
            ("matrix_ode::matrix_sin", |a| {
                Ok(from_rows(matrix_ode::matrix_sin(&rows(a), a.nrows())))
            }),
        ],
    );
    check("tanm", ALL, &[("tanm_schur", trig_schur::tanm_schur)]);
    check("coshm", ALL, &[("coshm_schur", trig_schur::coshm_schur)]);
    check("sinhm", ALL, &[("sinhm_schur", trig_schur::sinhm_schur)]);
    check("tanhm", ALL, &[("tanhm_schur", trig_schur::tanhm_schur)]);
}

/// The dense functions behind the Krylov methods, applied to the unit vectors
#[test]
fn functions_applied_to_vectors() {
    use interpolation::{MatrixFunctionInterpolation, MatrixFunctionParams, MatrixFunctionType};
    use scirs2_core::ndarray::Array1;
    fn apply(a: &ArrayView2<f64>, function: MatrixFunctionType) -> LinalgResult<Array2<f64>> {
        let n = a.nrows();
        let mut x = Array2::zeros((n, n));
        for j in 0..n {
            let e = Array1::from_shape_fn(n, |i| if i == j { 1.0 } else { 0.0 });
            let params = MatrixFunctionParams::new(function).with_max_krylov_dim(n);
            let column = MatrixFunctionInterpolation::apply(a, &e.view(), &params)?;
            x.column_mut(j).assign(&column);
        }
        Ok(x)
    }
    let names: &[&str] = &["general2", "general5", "spd4", "complex_pair", "spread"];
    check(
        "expm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::Exponential))],
    );
    check(
        "logm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::Logarithm))],
    );
    check(
        "sqrtm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::SquareRoot))],
    );
    check(
        "signm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::Sign))],
    );
    check(
        "cosm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::Cosine))],
    );
    check(
        "sinm",
        names,
        &[("apply", |a| apply(a, MatrixFunctionType::Sine))],
    );
}

/// Cube roots of the cube of a matrix whose eigenvalues lie in the right half-plane
#[test]
fn roots_of_higher_degree() {
    let r = REFERENCES
        .iter()
        .find(|r| r.function == "sqrtm" && r.name == "complex_pair")
        .expect("reference");
    let x = matrix(r.n, r.expected);
    let cube = x.dot(&x).dot(&x);
    let copies: [Copy; 3] = [
        ("roots::pth_root", |a| roots::pth_root(a, 3)),
        ("extended::pth_root", |a| {
            Ok(extended::pth_root(a, 3, None, None)?.root)
        }),
        ("advanced::matrix_pth_root", |a| {
            advanced::matrix_pth_root(a, 3)
        }),
    ];
    let mut misses = Vec::new();
    // the root of 2^(3 k) A is 2^k times the root of A, also far away from 1
    for k in [0, -33, 33] {
        let (cube, x) = (&cube * 2.0_f64.powi(3 * k), &x * 2.0_f64.powi(k));
        for (name, copy) in copies {
            match copy(&cube.view()) {
                Ok(y) => {
                    let error = norm1(&(y - &x)) / norm1(&x);
                    if error.is_nan() || error > 1e-13 {
                        misses.push(format!("{name}, 2^{k}: relative error {error:.2e}"));
                    }
                }
                Err(e) => misses.push(format!("{name}, 2^{k}: {e}")),
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `sqrt(4^k A) = 2^k sqrt(A)` and `sign(4^k A) = sign(A)` for a matrix that is not symmetric:
/// tests with an absolute bound take a small one for symmetric, diagonal, zero or singular.
#[test]
fn small_and_large_matrices_that_are_not_symmetric() {
    let roots: [Copy; 9] = [
        ("special::sqrtm", special::sqrtm),
        ("mf::sqrtm", |a| mf::sqrtm(a, 100, 1e-14)),
        ("roots::sqrtm", roots::sqrtm),
        ("roots::sqrtm_denman_beavers", |a| {
            roots::sqrtm_denman_beavers(a, None, None)
        }),
        ("sqrt_matrix::sqrtm", |a| sqrt_matrix::sqrtm(a, None, None)),
        ("sqrt_matrix::sqrtm_product_db", |a| {
            sqrt_matrix::sqrtm_product_db(a, None, None)
        }),
        ("extended::sqrt_schur", extended::sqrt_schur),
        ("extended::sqrt_denman_beavers", |a| {
            Ok(extended::sqrt_denman_beavers(a, None, None)?.sqrt)
        }),
        (
            "matrix_polynomial::matrix_sqrt_schur",
            matrix_polynomial::matrix_sqrt_schur,
        ),
    ];
    let signs: [Copy; 5] = [
        ("special::signm", |a| special::signm(a, 100, 1e-14)),
        ("mf::signm", |a| mf::signm(a)),
        ("sign_function::signm", |a| {
            sign_function::signm(a, None, None)
        }),
        ("extended::sign_roberts", |a| {
            Ok(extended::sign_roberts(a, None, None)?.sign)
        }),
        ("advanced::matrix_sign", |a| {
            advanced::matrix_sign(a, None, None)
        }),
    ];
    let mut misses = Vec::new();
    for (function, copies) in [("sqrtm", &roots[..]), ("signm", &signs[..])] {
        for r in REFERENCES
            .iter()
            .filter(|r| r.function == function && ["general5", "complex_pair"].contains(&r.name))
        {
            for k in [-60, -30, 30, 60] {
                let a = matrix(r.n, r.input) * 4.0_f64.powi(k);
                let factor = if function == "sqrtm" { k } else { 0 };
                let expected = matrix(r.n, r.expected) * 2.0_f64.powi(factor);
                let allowed = 40.0 * r.n as f64 * f64::EPSILON * r.condition.max(1.0);
                for (name, copy) in copies {
                    match copy(&a.view()) {
                        Ok(x) => {
                            let error = norm1(&(x - &expected)) / norm1(&expected);
                            if error.is_nan() || error > allowed {
                                misses.push(format!("{name} {} 4^{k}: {error:.2e}", r.name));
                            }
                        }
                        Err(e) => misses.push(format!("{name} {} 4^{k}: {e}", r.name)),
                    }
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// More rows than the threshold for the Krylov method, and a norm for which 30 vectors are not
/// enough for one step
#[test]
fn action_of_the_exponential_of_a_large_matrix() {
    use scirs2_linalg::matrix_dynamics::{matrix_exp_action, DynamicsConfig};
    let n = 80;
    let a = Array2::from_shape_fn((n, n), |(i, j)| match j as i64 - i as i64 {
        0 => -40.0,
        1 => 25.0,
        -1 => 15.0,
        _ => 0.0,
    });
    let b = Array2::from_shape_fn((n, 2), |(i, j)| ((i * (j + 1)) as f64 * 0.1).cos());
    let expected = mf::expm(&(&a * 1.5).view(), None).expect("expm").dot(&b);
    let x = matrix_exp_action(&a.view(), &b.view(), 1.5, &DynamicsConfig::default());
    let error = norm1(&(x.expect("action") - &expected)) / norm1(&expected);
    assert!(error < 1e-6, "relative error {error:.2e}");
}

/// Functions given by a closure: right, or an error where the values on the real line do not
/// determine the result
#[test]
fn functions_given_by_a_closure() {
    let a = matrix(3, &[1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0]);
    let general = matrix(2, &[1.0, 2.0, 3.0, 4.0]);
    for x in [&a, &general] {
        let got = trig_schur::apply_schur(&x.view(), |v| v.exp(), "exp").expect("function");
        let expected = mf::expm(&x.view(), None).expect("expm");
        assert!(norm1(&(got - &expected)) < 1e-12 * norm1(&expected));
    }
    let turn = matrix(2, &[0.0, 1.0, -1.0, 0.0]);
    let defective = matrix(2, &[1.0, 1.0, 0.0, 1.0]);
    for x in [turn, defective] {
        assert!(trig_schur::apply_schur(&x.view(), |v| v.exp(), "exp").is_err());
    }
    assert!(trig_schur::apply_schur(&general.view(), |v| v.ln(), "log").is_err());
}

/// The versions with worker threads for matrices beyond their thresholds: a random matrix with
/// norm 8 (linear congruential generator) against `exp(A) exp(-A) = I` and `log(exp(A)) = A`.
#[test]
fn versions_with_workers() {
    use scirs2_linalg::parallel::work_stealing::matrix_ops as ws;
    let n = 60;
    let mut state = 7_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as f64 / 2.0_f64.powi(31) - 0.5
    };
    let a = Array2::from_shape_fn((n, n), |_| next());
    let a = &a * (2.0 / norm1(&a));
    let minus = ws::parallel_matrix_exponential_work_stealing(&(-&a).view(), 2).expect("exp(-A)");
    let e = ws::parallel_matrix_exponential_work_stealing(&a.view(), 2).expect("exp(A)");
    let eye = Array2::<f64>::eye(n);
    let error = norm1(&(e.dot(&minus) - &eye));
    assert!(error < 1e-12, "exponential: {error:.2e}");
    let l = mf::logm_parallel(&e.view(), Some(2)).expect("log");
    let error = norm1(&(l - &a)) / norm1(&a);
    assert!(error < 1e-12, "logarithm: {error:.2e}");
    let s = mf::sqrtm_parallel(&e.view(), 100, 1e-13, Some(2)).expect("root");
    let error = norm1(&(s.dot(&s) - &e)) / norm1(&e);
    assert!(error < 1e-12, "square root: {error:.2e}");
}
