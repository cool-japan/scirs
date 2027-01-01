//! The solver objects of `constrained`, which take inequalities as `g(x) <= 0`
//!
//! Same minima as in `constrained_methods.rs`.

use scirs2_optimize::constrained::enhanced_sqp::SQPSolver;
use scirs2_optimize::constrained::lp_qp_interior::{LpInteriorPoint, QpInteriorPoint};
use scirs2_optimize::constrained::penalty::{
    AugmentedLagrangianSolver, PenaltyKind, PenaltyMethod, PenaltyOptions,
};
use scirs2_optimize::constrained::sqp_advanced::{solve_qp_subproblem, SqpSolver};
use scirs2_optimize::constrained::trust_constr_advanced::{
    EqualityConstrained, FilterMethodTR, InequalityHandling, TrustConstr,
};

type Fun = fn(&[f64]) -> f64;
type Boxed = Box<dyn Fn(&[f64]) -> f64>;

struct Case {
    name: &'static str,
    fun: Fun,
    x0: &'static [f64],
    equalities: &'static [Fun],
    inequalities: &'static [Fun],
    minimum: &'static [f64],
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

const CASES: [Case; 8] = [
    Case {
        name: "equality and inequality",
        fun: weighted,
        x0: &[0.5, 0.5],
        equalities: &[|w| w[0] + w[1] - 1.0],
        inequalities: &[|w| 2.5 - w[0] - 3.0 * w[1]],
        minimum: &[0.25, 0.75],
    },
    Case {
        name: "one inequality",
        fun: weighted,
        x0: &[0.5, 0.5],
        equalities: &[],
        inequalities: &[|w| 2.5 - w[0] - 3.0 * w[1]],
        minimum: &[10.0 / 13.0, 7.5 / 13.0],
    },
    Case {
        name: "start outside",
        fun: distance,
        x0: &[5.0, 9.0],
        equalities: &[],
        inequalities: &[|x| x[0] + x[1] - 3.0],
        minimum: &[0.75, 2.25],
    },
    Case {
        name: "inactive constraint",
        fun: distance,
        x0: &[0.0, 0.0],
        equalities: &[],
        inequalities: &[|x| x[0] + x[1] - 10.0],
        minimum: &[1.0, 2.5],
    },
    Case {
        name: "no constraint",
        fun: rosenbrock,
        x0: &[-1.2, 1.0],
        equalities: &[],
        inequalities: &[],
        minimum: &[1.0, 1.0],
    },
    Case {
        name: "Rosenbrock in the unit disc",
        fun: rosenbrock,
        x0: &[0.0, 0.0],
        equalities: &[],
        inequalities: &[|x| x[0] * x[0] + x[1] * x[1] - 1.0],
        minimum: &[0.786_415_154_2, 0.617_698_312_5],
    },
    Case {
        name: "linear function on a circle",
        fun: |x| x[0] + 2.0 * x[1],
        x0: &[0.5, 0.5],
        equalities: &[|x| x[0] * x[0] + x[1] * x[1] - 5.0],
        inequalities: &[],
        minimum: &[-1.0, -2.0],
    },
    Case {
        name: "HS71",
        fun: |x| x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
        x0: &[1.0, 5.0, 5.0, 1.0],
        equalities: &[|x| x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0],
        inequalities: &[
            |x| 25.0 - x[0] * x[1] * x[2] * x[3],
            |x| 1.0 - x[0],
            |x| 1.0 - x[1],
            |x| 1.0 - x[2],
            |x| 1.0 - x[3],
            |x| x[0] - 5.0,
            |x| x[1] - 5.0,
            |x| x[2] - 5.0,
            |x| x[3] - 5.0,
        ],
        minimum: &[1.0, 4.742_999_64, 3.821_149_98, 1.379_408_29],
    },
];

/// Name, tolerance, and the point with the claimed success
type Solver = (
    &'static str,
    f64,
    fn(&Case) -> Option<Result<(Vec<f64>, bool), String>>,
);

fn boxed(functions: &'static [Fun]) -> Vec<Boxed> {
    functions.iter().map(|f| Box::new(f) as Boxed).collect()
}

fn penalty(case: &Case, kind: PenaltyKind) -> Result<(Vec<f64>, bool), String> {
    PenaltyMethod::with_options(PenaltyOptions {
        kind,
        ..PenaltyOptions::default()
    })
    .solve_slice(case.fun, case.equalities, case.inequalities, case.x0)
    .map(|r| (r.x.to_vec(), r.success))
    .map_err(|e| e.to_string())
}

const SOLVERS: [Solver; 9] = [
    ("SQPSolver", 1e-5, |c| {
        Some(
            SQPSolver::new()
                .solve(
                    c.fun,
                    None::<fn(&[f64]) -> Vec<f64>>,
                    c.equalities,
                    c.inequalities,
                    c.x0,
                )
                .map(|r| (r.x.to_vec(), r.success))
                .map_err(|e| e.to_string()),
        )
    }),
    ("SqpSolver", 1e-5, |c| {
        let (equalities, inequalities) = (c.equalities, c.inequalities);
        let values = |functions: &'static [Fun]| {
            (!functions.is_empty()).then_some(move |x: &[f64]| -> Vec<f64> {
                functions.iter().map(|f| f(x)).collect()
            })
        };
        let r = SqpSolver::default().minimize(
            c.fun,
            None::<fn(&[f64]) -> Vec<f64>>,
            values(inequalities),
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            values(equalities),
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            c.x0,
            None,
        );
        Some(Ok((r.x, r.converged)))
    }),
    ("TrustConstr", 1e-5, |c| {
        Some(
            TrustConstr::default()
                .minimize(c.fun, c.x0, &boxed(c.equalities), &boxed(c.inequalities))
                .map(|r| (r.x, r.success))
                .map_err(|e| e.to_string()),
        )
    }),
    ("EqualityConstrained", 1e-5, |c| {
        c.inequalities.is_empty().then(|| {
            EqualityConstrained::default()
                .minimize(c.fun, c.x0, &boxed(c.equalities))
                .map(|r| (r.x, r.success))
                .map_err(|e| e.to_string())
        })
    }),
    ("InequalityHandling", 1e-5, |c| {
        c.equalities.is_empty().then(|| {
            InequalityHandling::default()
                .minimize(c.fun, c.x0, &boxed(c.inequalities))
                .map(|r| (r.x, r.success))
                .map_err(|e| e.to_string())
        })
    }),
    ("FilterMethodTR", 1e-5, |c| {
        c.equalities.is_empty().then(|| {
            FilterMethodTR::default()
                .minimize(c.fun, c.x0, &boxed(c.inequalities))
                .map(|r| (r.x, r.success))
                .map_err(|e| e.to_string())
        })
    }),
    ("external penalty", 1e-5, |c| {
        Some(penalty(c, PenaltyKind::External))
    }),
    ("L1 penalty", 1e-5, |c| {
        Some(penalty(c, PenaltyKind::ExactL1))
    }),
    ("AugmentedLagrangianSolver", 1e-5, |c| {
        Some(
            AugmentedLagrangianSolver::new()
                .solve(c.fun, c.equalities, c.inequalities, c.x0)
                .map(|r| (r.x.to_vec(), r.success))
                .map_err(|e| e.to_string()),
        )
    }),
];

fn distance_to(x: &[f64], minimum: &[f64]) -> f64 {
    x.iter()
        .zip(minimum)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
}

#[test]
fn all_solvers_find_the_minimum() {
    let mut wrong = Vec::new();
    for case in &CASES {
        for (name, tolerance, solve) in SOLVERS {
            match solve(case) {
                None => {}
                Some(Ok((x, success))) => {
                    let error = distance_to(&x, case.minimum);
                    if !success || error.is_nan() || error >= tolerance {
                        wrong.push(format!("{} {name}: {x:?} {success}", case.name));
                    }
                }
                Some(Err(e)) => wrong.push(format!("{} {name}: {e}", case.name)),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn log_barrier_from_inside() {
    let inside: [(&Case, &[f64]); 4] = [
        (&CASES[1], &[2.0, 2.0]),
        (&CASES[2], &[0.0, 0.0]),
        (&CASES[3], &[0.0, 0.0]),
        (&CASES[5], &[0.0, 0.0]),
    ];
    for (case, x0) in inside {
        let r = PenaltyMethod::with_options(PenaltyOptions {
            kind: PenaltyKind::Interior,
            ..PenaltyOptions::default()
        })
        .solve_slice(case.fun, case.equalities, case.inequalities, x0)
        .expect("a start inside");
        let error = distance_to(r.x.as_slice().unwrap_or(&[]), case.minimum);
        assert!(
            r.success && error < 1e-5,
            "{}: {} {}",
            case.name,
            r.x,
            r.message
        );
    }
}

#[test]
fn nothing_claims_success_for_a_contradiction() {
    static CONTRADICTION: Case = Case {
        name: "contradiction",
        fun: |x| x[0] * x[0],
        x0: &[0.5],
        equalities: &[],
        inequalities: &[|x| 1.0 - x[0], |x| x[0]],
        minimum: &[f64::NAN],
    };
    for (name, _, solve) in SOLVERS {
        if let Some(Ok((x, success))) = solve(&CONTRADICTION) {
            assert!(!success, "{name}: {x:?}");
        }
    }
}

/// Minima from the vertices (LP) and the optimality conditions (QP)
#[test]
fn linear_and_quadratic_programs() {
    // max 3x + 5y, x <= 4, 2y <= 12, 3x + 2y <= 18: (2, 6) with 36
    let a = vec![
        vec![1.0, 0.0, 1.0, 0.0, 0.0],
        vec![0.0, 2.0, 0.0, 1.0, 0.0],
        vec![3.0, 2.0, 0.0, 0.0, 1.0],
    ];
    let c = [-3.0, -5.0, 0.0, 0.0, 0.0];
    let r = LpInteriorPoint::default().solve(&c, &a, &[4.0, 12.0, 18.0], 5, 3);
    assert!(r.converged, "{r:?}");
    assert!(
        distance_to(&r.x, &[2.0, 6.0, 2.0, 0.0, 0.0]) < 1e-6,
        "{r:?}"
    );
    assert!(distance_to(&r.y, &[0.0, -1.5, -1.0]) < 1e-6, "{r:?}");

    // x >= 0 with x1 + x2 = -1 is empty
    let r = LpInteriorPoint::default().solve(&[1.0, 1.0], &[vec![1.0, 1.0]], &[-1.0], 2, 1);
    assert!(!r.converged, "{r:?}");

    // min x² + 4y² with x + 3y >= 2.5, and with x + y = 1 as two inequalities
    let h = vec![vec![2.0, 0.0], vec![0.0, 8.0]];
    let a = vec![vec![-1.0, -3.0], vec![-1.0, 0.0]];
    let r = QpInteriorPoint::default().solve(&h, &[0.0, 0.0], &a, &[-2.5, 0.0], 2, 2);
    assert!(r.converged, "{r:?}");
    assert!(
        distance_to(&r.x, &[10.0 / 13.0, 7.5 / 13.0]) < 1e-6,
        "{r:?}"
    );

    let d = solve_qp_subproblem(
        &h,
        &[0.0, 0.0],
        &[vec![1.0, 1.0]],
        &[-1.0],
        &[vec![-1.0, -3.0], vec![1.0, 0.0]],
        &[2.5, -9.0],
        2,
    );
    assert!(distance_to(&d, &[0.25, 0.75]) < 1e-10, "{d:?}");
}
