//! Every method of `unconstrained::minimize` on the same problems, with and without bounds
//!
//! The minima of the bounded problems were computed with SciPy (`L-BFGS-B`, `trust-constr` and
//! `SLSQP` with tight tolerances agree to the digits given).

use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_optimize::second_order::lbfgsb::LbfgsBOptimizer;
use scirs2_optimize::unconstrained::efficient_sparse::{
    minimize_efficient_sparse_newton, EfficientSparseOptions,
};
use scirs2_optimize::unconstrained::lbfgsb::{minimize_lbfgsb_advanced, LBFGSBOptions};
use scirs2_optimize::unconstrained::memory_efficient::{
    minimize_memory_efficient_lbfgs, MemoryOptions,
};
use scirs2_optimize::unconstrained::newton_cg::{
    minimize_newton_cg_advanced, DampedNewton, NewtonCGOptions,
};
use scirs2_optimize::unconstrained::simd_bfgs::{minimize_simd_bfgs, SimdBfgsOptions};
use scirs2_optimize::unconstrained::sparse_optimization::{
    minimize_sparse_bfgs, SparseOptimizationOptions,
};
use scirs2_optimize::unconstrained::{minimize, Bounds, Method, Options};

const METHODS: [Method; 15] = [
    Method::NelderMead,
    Method::Powell,
    Method::CG,
    Method::BFGS,
    Method::SR1,
    Method::DFP,
    Method::LBFGS,
    Method::LBFGSB,
    Method::NewtonCG,
    Method::TrustNCG,
    Method::TrustKrylov,
    Method::TrustExact,
    Method::TruncatedNewton,
    Method::TrustRegionNewton,
    Method::TrustRegionDogleg,
];

type Interval = (Option<f64>, Option<f64>);

struct Case {
    name: &'static str,
    fun: fn(&ArrayView1<f64>) -> f64,
    x0: &'static [f64],
    bounds: Option<&'static [Interval]>,
    minimum: &'static [f64],
    tolerance: f64,
}

fn rosenbrock(x: &ArrayView1<f64>) -> f64 {
    (0..x.len() - 1)
        .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
        .sum()
}

fn beale(x: &ArrayView1<f64>) -> f64 {
    (1.5 - x[0] + x[0] * x[1]).powi(2)
        + (2.25 - x[0] + x[0] * x[1].powi(2)).powi(2)
        + (2.625 - x[0] + x[0] * x[1].powi(3)).powi(2)
}

fn wood(x: &ArrayView1<f64>) -> f64 {
    100.0 * (x[1] - x[0] * x[0]).powi(2)
        + (1.0 - x[0]).powi(2)
        + 90.0 * (x[3] - x[2] * x[2]).powi(2)
        + (1.0 - x[2]).powi(2)
        + 10.1 * ((x[1] - 1.0).powi(2) + (x[3] - 1.0).powi(2))
        + 19.8 * (x[1] - 1.0) * (x[3] - 1.0)
}

/// Defined for `0 < x[0]` and `0 < x[1] < 2` only
fn logarithms(x: &ArrayView1<f64>) -> f64 {
    x[0] - 2.0 * x[0].ln() + (x[1] - 1.5).powi(2) - 0.1 * (2.0 - x[1]).ln() - 0.2 * x[1].ln()
}

fn far_from_zero(x: &ArrayView1<f64>) -> f64 {
    1e5 + (x[0] - 3.0).powi(2) + 10.0 * (x[1] + 2.0).powi(2) + (x[0] - 3.0) * (x[1] + 2.0)
}

fn coupled(x: &ArrayView1<f64>) -> f64 {
    let n = x.len();
    let mut sum = 0.0;
    for i in 0..n {
        let target = [3.0, -2.0, 0.5, 4.0, -1.0, 2.0][i];
        sum += (1.0 + i as f64) * (x[i] - target).powi(2);
        if i > 0 {
            sum += 0.8 * x[i] * x[i - 1];
        }
    }
    sum + 0.05 * x.iter().map(|v| v.powi(4)).sum::<f64>()
}

const CASES: &[Case] = &[
    Case {
        name: "Rosenbrock",
        fun: rosenbrock,
        x0: &[-1.2, 1.0],
        bounds: None,
        minimum: &[1.0, 1.0],
        tolerance: 1e-4,
    },
    Case {
        name: "Rosenbrock, minimum on a bound",
        fun: rosenbrock,
        x0: &[-1.2, 1.0],
        bounds: Some(&[(Some(-2.0), Some(0.5)), (Some(-2.0), Some(2.0))]),
        minimum: &[0.5, 0.25],
        tolerance: 1e-4,
    },
    Case {
        name: "Rosenbrock, start on the bound",
        fun: rosenbrock,
        x0: &[0.5, 2.0],
        bounds: Some(&[(Some(-2.0), Some(0.5)), (Some(-2.0), Some(2.0))]),
        minimum: &[0.5, 0.25],
        tolerance: 1e-4,
    },
    Case {
        name: "Rosenbrock, minimum inside the box",
        fun: rosenbrock,
        x0: &[-1.2, 1.0],
        bounds: Some(&[(Some(-1.5), Some(3.0)), (None, Some(4.0))]),
        minimum: &[1.0, 1.0],
        tolerance: 1e-4,
    },
    Case {
        name: "Rosenbrock with four variables",
        fun: rosenbrock,
        x0: &[0.3, 0.2, 0.4, 0.1],
        bounds: None,
        minimum: &[1.0, 1.0, 1.0, 1.0],
        tolerance: 3e-4,
    },
    Case {
        name: "Beale",
        fun: beale,
        x0: &[1.0, 1.0],
        bounds: None,
        minimum: &[3.0, 0.5],
        tolerance: 1e-4,
    },
    Case {
        name: "Beale, minimum on a bound",
        fun: beale,
        x0: &[1.0, 1.0],
        bounds: Some(&[(None, Some(2.0)), (Some(-1.0), None)]),
        minimum: &[2.0, 0.170_087_923],
        tolerance: 1e-4,
    },
    Case {
        name: "Wood",
        fun: wood,
        x0: &[-3.0, -1.0, -3.0, -1.0],
        bounds: None,
        minimum: &[1.0, 1.0, 1.0, 1.0],
        tolerance: 5e-4,
    },
    Case {
        name: "logarithms",
        fun: logarithms,
        x0: &[1.0, 1.0],
        bounds: Some(&[(Some(1e-3), Some(50.0)), (Some(1e-3), Some(1.999))]),
        minimum: &[2.0, 1.473_009_788_7],
        tolerance: 1e-4,
    },
    Case {
        name: "logarithms, minimum in a corner",
        fun: logarithms,
        x0: &[1.0, 1.0],
        bounds: Some(&[(Some(1e-3), Some(1.25)), (Some(1e-3), Some(1.25))]),
        minimum: &[1.25, 1.25],
        tolerance: 1e-6,
    },
    Case {
        name: "a large constant",
        fun: far_from_zero,
        x0: &[-20.0, 30.0],
        bounds: None,
        minimum: &[3.0, -2.0],
        tolerance: 1e-4,
    },
    Case {
        name: "six variables",
        fun: coupled,
        x0: &[0.0; 6],
        bounds: None,
        minimum: &[
            2.420_120_47,
            -2.093_952_38,
            0.344_946_54,
            3.246_592_13,
            -1.365_930_82,
            1.964_670_54,
        ],
        tolerance: 2e-4,
    },
    Case {
        name: "six variables in a box",
        fun: coupled,
        x0: &[0.0; 6],
        bounds: Some(&[
            (Some(-1.0), Some(1.0)),
            (Some(-1.0), None),
            (Some(0.0), Some(0.0)),
            (Some(-1.0), Some(5.0)),
            (Some(-0.5), Some(1.0)),
            (None, Some(1.5)),
        ]),
        minimum: &[1.0, -1.0, 0.0, 3.217_379_737, -0.5, 1.5],
        tolerance: 2e-4,
    },
];

/// The other minimizers of the module, which take the same options
#[test]
fn special_minimizers_find_the_minimum_and_stay_in_the_box() {
    let mut wrong = Vec::new();
    for case in CASES {
        let n = case.x0.len();
        let inside = |x: &ArrayView1<f64>| {
            if let Some(bounds) = case.bounds {
                for (&value, (lower, upper)) in x.iter().zip(bounds) {
                    assert!(
                        lower.is_none_or(|l| value >= l) && upper.is_none_or(|u| value <= u),
                        "{} evaluated at {x}",
                        case.name
                    );
                }
            }
            (case.fun)(x)
        };
        // Central differences that respect the bounds
        let grad = |x: &ArrayView1<f64>| -> Array1<f64> {
            (0..n)
                .map(|i| {
                    let (lower, upper) = case.bounds.map_or((None, None), |b| b[i]);
                    let h = 6e-6 * (1.0 + x[i].abs());
                    let at = |v: f64| {
                        let mut y = x.to_owned();
                        y[i] = v;
                        (case.fun)(&y.view())
                    };
                    if lower == upper && lower.is_some() {
                        0.0
                    } else if upper.is_some_and(|u| x[i] + h > u) {
                        (3.0 * at(x[i]) - 4.0 * at(x[i] - h) + at(x[i] - 2.0 * h)) / (2.0 * h)
                    } else if lower.is_some_and(|l| x[i] - h < l) {
                        (4.0 * at(x[i] + h) - 3.0 * at(x[i]) - at(x[i] + 2.0 * h)) / (2.0 * h)
                    } else {
                        (at(x[i] + h) - at(x[i] - h)) / (2.0 * h)
                    }
                })
                .collect()
        };
        let base = Options {
            bounds: case.bounds.map(Bounds::new),
            ..Options::default()
        };
        let x0 = Array1::from(case.x0.to_vec());

        let mut results = vec![
            (
                "memory-efficient",
                minimize_memory_efficient_lbfgs(
                    inside,
                    x0.clone(),
                    &MemoryOptions {
                        base_options: base.clone(),
                        ..MemoryOptions::default()
                    },
                ),
            ),
            (
                "SIMD",
                minimize_simd_bfgs(
                    inside,
                    None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
                    x0.clone(),
                    Some(SimdBfgsOptions {
                        base_options: base.clone(),
                        force_simd: true,
                        ..SimdBfgsOptions::default()
                    }),
                ),
            ),
            (
                "sparse Newton",
                minimize_efficient_sparse_newton(
                    inside,
                    grad,
                    x0.clone(),
                    &EfficientSparseOptions {
                        base_options: base.clone(),
                        ..EfficientSparseOptions::default()
                    },
                ),
            ),
            (
                "advanced L-BFGS-B",
                minimize_lbfgsb_advanced(
                    inside,
                    case.x0,
                    Some(LBFGSBOptions {
                        bounds: base.bounds.clone(),
                        ..LBFGSBOptions::default()
                    }),
                ),
            ),
            (
                "advanced Newton-CG",
                minimize_newton_cg_advanced(
                    inside,
                    case.x0,
                    Some(NewtonCGOptions {
                        bounds: base.bounds.clone(),
                        ..NewtonCGOptions::default()
                    }),
                ),
            ),
        ];
        for sparse in [false, true] {
            results.push((
                "sparse BFGS",
                minimize_sparse_bfgs(
                    inside,
                    x0.clone(),
                    &SparseOptimizationOptions {
                        base_options: base.clone(),
                        use_sparse_operations: sparse,
                        sparse_threshold: 1,
                        ..SparseOptimizationOptions::default()
                    },
                ),
            ));
        }
        type Found = Result<(Vec<f64>, bool), String>;
        let mut points: Vec<(&str, Found)> = results
            .into_iter()
            .map(|(name, r)| {
                let r = r
                    .map(|r| (r.x.to_vec(), r.success))
                    .map_err(|e| e.to_string());
                (name, r)
            })
            .collect();
        let damped = DampedNewton {
            bounds: base.bounds.clone(),
            ..DampedNewton::default()
        };
        points.push((
            "damped Newton",
            damped
                .minimize(inside, case.x0)
                .map(|r| (r.x.to_vec(), r.converged))
                .map_err(|e| e.to_string()),
        ));
        let limit = |upper: bool| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let (lo, hi) = case.bounds.map_or((None, None), |b| b[i]);
                    if upper {
                        hi.unwrap_or(f64::INFINITY)
                    } else {
                        lo.unwrap_or(f64::NEG_INFINITY)
                    }
                })
                .collect()
        };
        let both = |x: &[f64]| {
            let x = Array1::from(x.to_vec());
            (inside(&x.view()), grad(&x.view()).to_vec())
        };
        points.push((
            "second-order L-BFGS-B",
            LbfgsBOptimizer::default_config()
                .minimize(&both, case.x0, &limit(false), &limit(true))
                .map(|r| (r.x, r.converged))
                .map_err(|e| e.to_string()),
        ));

        for (name, result) in points {
            let good = result.as_ref().is_ok_and(|(x, success)| {
                *success
                    && x.iter()
                        .zip(case.minimum)
                        .all(|(a, b)| (a - b).abs() <= case.tolerance)
            });
            if !good {
                wrong.push(format!("{} {name}: {result:?}", case.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn all_methods_find_the_minimum_and_stay_in_the_box() {
    let mut wrong = Vec::new();
    for case in CASES {
        for method in METHODS {
            let inside = |x: &ArrayView1<f64>| {
                if let Some(bounds) = case.bounds {
                    for (&value, (lower, upper)) in x.iter().zip(bounds) {
                        assert!(
                            lower.is_none_or(|l| value >= l) && upper.is_none_or(|u| value <= u),
                            "{method} evaluated {} at {x}",
                            case.name
                        );
                    }
                }
                (case.fun)(x)
            };
            let options = Options {
                bounds: case.bounds.map(Bounds::new),
                ..Options::default()
            };
            let result = match minimize::<_, f64>(inside, case.x0, method, Some(options)) {
                Ok(result) => result,
                Err(error) => {
                    wrong.push(format!("{} {method}: {error}", case.name));
                    continue;
                }
            };
            let error = result
                .x
                .iter()
                .zip(case.minimum)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
            println!(
                "{:36} {:20} error {error:.1e} f {:.10} nit {} nfev {} {}",
                case.name,
                method.to_string(),
                result.fun,
                result.nit,
                result.nfev,
                result.success
            );
            if !result.success || error.is_nan() || error > case.tolerance {
                wrong.push(format!(
                    "{} {method}: {} instead of {:?}, {}",
                    case.name, result.x, case.minimum, result.message
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
