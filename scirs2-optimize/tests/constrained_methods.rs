//! Every method of `constrained::minimize_constrained` on the same problems
//!
//! The minima follow from the optimality conditions by hand, or were computed with SciPy's SLSQP
//! (central differences, `ftol = 1e-15`).

use scirs2_core::ndarray::{array, Array1, ArrayView1};
use scirs2_optimize::constrained::trust_constr::{
    minimize_trust_constr_with_derivatives, HessianUpdate,
};
use scirs2_optimize::constrained::{
    minimize_constrained, minimize_constrained_with_jac, minimize_inequality_constrained,
    Constraint, Method, Options,
};
use std::f64::consts::FRAC_1_SQRT_2;

const METHODS: [Method; 6] = [
    Method::SLSQP,
    Method::SQP,
    Method::TrustConstr,
    Method::COBYLA,
    Method::InteriorPoint,
    Method::AugmentedLagrangian,
];

struct Case {
    name: &'static str,
    fun: fn(&[f64]) -> f64,
    x0: &'static [f64],
    constraints: fn() -> Vec<Constraint>,
    minimum: &'static [f64],
}

fn at_least_zero(fun: fn(&[f64]) -> f64) -> Constraint {
    Constraint::new(fun, Constraint::INEQUALITY)
}

fn zero(fun: fn(&[f64]) -> f64) -> Constraint {
    Constraint::new(fun, Constraint::EQUALITY)
}

fn rosenbrock(x: &[f64]) -> f64 {
    100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2)
}

fn weighted(w: &[f64]) -> f64 {
    w[0] * w[0] + 4.0 * w[1] * w[1]
}

fn distance(x: &[f64]) -> f64 {
    (x[0] - 1.0).powi(2) + (x[1] - 2.5).powi(2)
}

/// Variance of a portfolio
fn variance(w: &[f64]) -> f64 {
    0.04 * w[0] * w[0]
        + 0.09 * w[1] * w[1]
        + 0.0225 * w[2] * w[2]
        + 2.0 * (0.006 * w[0] * w[1] - 0.002 * w[0] * w[2] + 0.01 * w[1] * w[2])
}

fn income(w: &[f64]) -> f64 {
    0.08 * w[0] + 0.14 * w[1] + 0.06 * w[2]
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "equality and inequality",
            fun: weighted,
            x0: &[0.5, 0.5],
            constraints: || {
                vec![
                    zero(|w| w[0] + w[1] - 1.0),
                    at_least_zero(|w| w[0] + 3.0 * w[1] - 2.5),
                ]
            },
            minimum: &[0.25, 0.75],
        },
        Case {
            name: "one inequality",
            fun: weighted,
            x0: &[0.5, 0.5],
            constraints: || vec![at_least_zero(|w| w[0] + 3.0 * w[1] - 2.5)],
            minimum: &[10.0 / 13.0, 7.5 / 13.0],
        },
        Case {
            name: "half plane",
            fun: distance,
            x0: &[0.0, 0.0],
            constraints: || vec![at_least_zero(|x| 3.0 - x[0] - x[1])],
            minimum: &[0.75, 2.25],
        },
        Case {
            name: "start outside",
            fun: distance,
            x0: &[5.0, 9.0],
            constraints: || vec![at_least_zero(|x| 3.0 - x[0] - x[1])],
            minimum: &[0.75, 2.25],
        },
        Case {
            name: "inactive constraint",
            fun: distance,
            x0: &[0.0, 0.0],
            constraints: || vec![at_least_zero(|x| 10.0 - x[0] - x[1])],
            minimum: &[1.0, 2.5],
        },
        Case {
            name: "no constraint",
            fun: distance,
            x0: &[0.0, 0.0],
            constraints: Vec::new,
            minimum: &[1.0, 2.5],
        },
        Case {
            name: "Rosenbrock in the unit disc",
            fun: rosenbrock,
            x0: &[0.0, 0.0],
            constraints: || vec![at_least_zero(|x| 1.0 - x[0] * x[0] - x[1] * x[1])],
            minimum: &[0.786_415_154_2, 0.617_698_312_5],
        },
        Case {
            name: "linear function on a disc",
            fun: |x| -x[0] - x[1],
            x0: &[0.1, -0.3],
            constraints: || vec![at_least_zero(|x| 1.0 - x[0] * x[0] - x[1] * x[1])],
            minimum: &[FRAC_1_SQRT_2, FRAC_1_SQRT_2],
        },
        Case {
            name: "linear function on a circle",
            fun: |x| x[0] + 2.0 * x[1],
            x0: &[0.5, 0.5],
            constraints: || vec![zero(|x| x[0] * x[0] + x[1] * x[1] - 5.0)],
            minimum: &[-1.0, -2.0],
        },
        Case {
            name: "bounds",
            fun: |x| (x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2) + (x[2] - 0.5).powi(2),
            x0: &[1.0, 1.0, 1.0],
            constraints: || vec![Constraint::new_bounds(Some(0.0), Some(2.0))],
            minimum: &[2.0, 0.0, 0.5],
        },
        // Hock & Schittkowski, "Test Examples for Nonlinear Programming Codes", problem 71
        Case {
            name: "HS71",
            fun: |x| x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
            x0: &[1.0, 5.0, 5.0, 1.0],
            constraints: || {
                vec![
                    at_least_zero(|x| x[0] * x[1] * x[2] * x[3] - 25.0),
                    zero(|x| x.iter().map(|v| v * v).sum::<f64>() - 40.0),
                    Constraint::new_bounds(Some(1.0), Some(5.0)),
                ]
            },
            minimum: &[1.0, 4.742_999_64, 3.821_149_98, 1.379_408_29],
        },
        Case {
            name: "portfolio",
            fun: variance,
            x0: &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            constraints: || {
                vec![
                    zero(|w| w[0] + w[1] + w[2] - 1.0),
                    at_least_zero(|w| income(w) - 0.1),
                    Constraint::new_bounds(Some(0.0), Some(1.0)),
                ]
            },
            minimum: &[0.365_743_073, 0.408_564_231_7, 0.225_692_695_2],
        },
        Case {
            name: "feasible set of one point",
            fun: variance,
            x0: &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            constraints: || {
                vec![
                    zero(|w| w[0] + w[1] + w[2] - 1.0),
                    at_least_zero(|w| income(w) - 0.11),
                    Constraint::new_bounds(Some(0.0), Some(0.5)),
                ]
            },
            minimum: &[0.5, 0.5, 0.0],
        },
        Case {
            name: "portfolio at its bounds",
            fun: variance,
            x0: &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            constraints: || {
                vec![
                    zero(|w| w[0] + w[1] + w[2] - 1.0),
                    at_least_zero(|w| income(w) - 0.094),
                    Constraint::new_bounds(Some(0.0), Some(0.35)),
                ]
            },
            minimum: &[0.35, 0.3375, 0.3125],
        },
        Case {
            name: "HS80 without bounds",
            fun: |x| x.iter().product::<f64>().exp(),
            x0: &[-2.0, 2.0, 2.0, -1.0, -1.0],
            constraints: || {
                vec![
                    zero(|x| x.iter().map(|v| v * v).sum::<f64>() - 10.0),
                    zero(|x| x[1] * x[2] - 5.0 * x[3] * x[4]),
                    zero(|x| x[0].powi(3) + x[1].powi(3) + 1.0),
                ]
            },
            minimum: &[
                -1.717_143_570_4,
                1.595_709_690_2,
                1.827_245_752_9,
                -0.763_643_078_2,
                -0.763_643_078_2,
            ],
        },
    ]
}

#[test]
fn all_methods_find_the_minimum() {
    let mut wrong = Vec::new();
    for case in cases() {
        for method in METHODS {
            let x0 = Array1::from(case.x0.to_vec());
            let constraints = (case.constraints)();
            // Values alone do not tell the place of a minimum better than this.
            let cobyla = method == Method::COBYLA;
            let tolerance = if cobyla { 5e-4 } else { 2e-6 };
            let close = |f: f64| (f - (case.fun)(case.minimum)).abs() < 2e-6;
            match minimize_constrained(case.fun, &x0, &constraints, method, None) {
                Ok(r) => {
                    let error =
                        r.x.iter()
                            .zip(case.minimum)
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f64>();
                    println!(
                        "{:28} {:22} error {error:.1e} nit {} nfev {} {} {}",
                        case.name,
                        method.to_string(),
                        r.nit,
                        r.nfev,
                        r.success,
                        r.message
                    );
                    // That set has no interior, which the theory of the method needs. It gets to
                    // the point, but may say that its multipliers did not settle.
                    let may_fail =
                        case.name == "feasible set of one point" && method == Method::InteriorPoint;
                    if !(r.success || may_fail)
                        || error.is_nan()
                        || error >= tolerance
                        || !close(r.fun)
                    {
                        wrong.push(format!(
                            "{} {method}: {} instead of {:?}, {}",
                            case.name, r.x, case.minimum, r.message
                        ));
                    }
                }
                Err(e) => wrong.push(format!("{} {method}: {e}", case.name)),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn contradictions_and_missing_minima_are_no_success() {
    for method in METHODS {
        let constraints = vec![at_least_zero(|x| x[0] - 1.0), at_least_zero(|x| -x[0])];
        let result = minimize_constrained(
            |x: &[f64]| x[0] * x[0],
            &array![0.5],
            &constraints,
            method,
            None,
        );
        assert!(!result.is_ok_and(|r| r.success), "{method}");

        let falling = vec![at_least_zero(|x| 1.0 - x[1])];
        let result = minimize_constrained(
            |x: &[f64]| x[0] + x[1] * x[1],
            &array![0.5, 0.5],
            &falling,
            method,
            None,
        );
        assert!(
            !result.is_ok_and(|r| r.success),
            "{method} without a minimum"
        );

        let boxes = vec![
            Constraint::new_bounds(Some(0.0), None),
            Constraint::new_bounds(None, Some(1.0)),
        ];
        let result = minimize_constrained(distance, &array![0.5, 0.5], &boxes, method, None);
        assert!(
            result.is_err(),
            "{method}: it is not known what the boxes mean"
        );
    }
}

#[test]
fn given_derivatives_are_used() {
    let gradient = |x: &[f64]| {
        array![
            -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]),
            200.0 * (x[1] - x[0] * x[0])
        ]
    };
    let hessian = |x: &[f64]| {
        array![
            [1200.0 * x[0] * x[0] - 400.0 * x[1] + 2.0, -400.0 * x[0]],
            [-400.0 * x[0], 200.0]
        ]
    };
    let disc = || {
        vec![Constraint::new(
            |x: &[f64]| 1.0 - x[0] * x[0] - x[1] * x[1],
            Constraint::INEQUALITY,
        )
        .with_jacobian(|x: &[f64]| array![-2.0 * x[0], -2.0 * x[1]])]
    };
    let check = |x: &Array1<f64>, name: &str| {
        assert!((x[0] - 0.786_415_154_2).abs() < 1e-8, "{name}: {x}");
        assert!((x[1] - 0.617_698_312_5).abs() < 1e-8, "{name}: {x}");
    };
    let x0 = array![0.0, 0.0];
    for method in METHODS {
        let result =
            minimize_constrained_with_jac(rosenbrock, Some(gradient), &x0, &disc(), method, None)
                .expect("valid input");
        assert!(result.success, "{method}: {}", result.message);
        if method != Method::COBYLA {
            assert!((result.x[0] - 0.786_415_154_2).abs() < 1e-6, "{method}");
        }
    }
    for update in [
        HessianUpdate::BFGS,
        HessianUpdate::SR1,
        HessianUpdate::Exact,
    ] {
        let name = format!("{update:?}");
        let result = minimize_trust_constr_with_derivatives(
            rosenbrock,
            &x0,
            &disc(),
            &Options::default(),
            Some(gradient),
            Some(hessian),
            update,
        )
        .expect("valid input");
        assert!(result.success, "{name}: {}", result.message);
        check(&result.x, &name);
    }
}

/// The function of the module itself takes `c(x) <= 0`.
#[test]
fn augmented_lagrangian_multipliers() {
    let result = minimize_inequality_constrained(
        |w: &ArrayView1<f64>| w[0] * w[0] + 4.0 * w[1] * w[1],
        array![0.5, 0.5],
        |w: &ArrayView1<f64>| array![2.5 - w[0] - 3.0 * w[1], w[0] - 100.0],
        None,
    )
    .expect("valid input");
    assert!(result.success, "{}", result.message);
    let multipliers = result.lambda_ineq.expect("two inequalities");
    assert!((multipliers[0] - 20.0 / 13.0).abs() < 1e-5, "{multipliers}");
    assert_eq!(multipliers[1], 0.0);
    assert!((result.x[0] - 10.0 / 13.0).abs() < 1e-6);
}
