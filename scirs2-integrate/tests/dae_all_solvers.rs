//! Every DAE solver on problems of index 1, 2 and 3.
//!
//! The reference values are exact solutions or come from SciPy's DOP853 and Radau methods for the
//! equivalent ODE with tolerances of 1e-12 and below.

use scirs2_core::ndarray::{array, Array1, Array2, ArrayView1};
use scirs2_integrate::dae::{
    bdf_implicit_dae, bdf_implicit_with_index_reduction, bdf_semi_explicit_dae,
    bdf_with_index_reduction, krylov_bdf_implicit_dae, krylov_bdf_semi_explicit_dae, radau_iia_dae,
    solve_higher_index_dae, solve_implicit_dae, solve_semi_explicit_dae, DAEIndex, DAEOptions,
    DAEResult, ImplicitDAESystem,
};
use scirs2_integrate::ode::ODEMethod;
use scirs2_integrate::IntegrateResult;

type Equations = fn(f64, ArrayView1<f64>, ArrayView1<f64>) -> Array1<f64>;

fn options(rtol: f64, method: ODEMethod) -> DAEOptions<f64> {
    DAEOptions {
        method,
        rtol,
        atol: rtol * 1e-2,
        max_steps: 20_000,
        ..Default::default()
    }
}

type SemiExplicit = fn(
    Equations,
    Equations,
    [f64; 2],
    Array1<f64>,
    Array1<f64>,
    DAEOptions<f64>,
) -> IntegrateResult<DAEResult<f64>>;

const SEMI_EXPLICIT: [(&str, ODEMethod, SemiExplicit); 7] = [
    (
        "solve_semi_explicit_dae",
        ODEMethod::Radau,
        |f, g, t, x, y, o| solve_semi_explicit_dae(f, g, t, x, y, Some(o)),
    ),
    (
        "solve_semi_explicit_dae",
        ODEMethod::Bdf,
        |f, g, t, x, y, o| solve_semi_explicit_dae(f, g, t, x, y, Some(o)),
    ),
    (
        "solve_higher_index_dae",
        ODEMethod::Radau,
        |f, g, t, x, y, o| solve_higher_index_dae(f, g, t, x, y, Some(o)),
    ),
    (
        "solve_higher_index_dae",
        ODEMethod::Bdf,
        |f, g, t, x, y, o| solve_higher_index_dae(f, g, t, x, y, Some(o)),
    ),
    (
        "bdf_semi_explicit_dae",
        ODEMethod::Bdf,
        bdf_semi_explicit_dae,
    ),
    (
        "bdf_with_index_reduction",
        ODEMethod::Bdf,
        bdf_with_index_reduction,
    ),
    (
        "krylov_bdf_semi_explicit_dae",
        ODEMethod::Bdf,
        krylov_bdf_semi_explicit_dae,
    ),
];

fn check(
    name: &str,
    result: IntegrateResult<DAEResult<f64>>,
    end: f64,
    index: DAEIndex,
    expected: &dyn Fn(f64) -> Array1<f64>,
    tolerance: f64,
) {
    let result = result.unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(result.success, "{name}: {:?}", result.message);
    assert_eq!(result.t.last(), Some(&end), "{name}");
    assert_eq!(result.index, index, "{name}");
    for (i, t) in result.t.iter().enumerate() {
        let wanted = expected(*t);
        let found = result.x[i].iter().chain(&result.y[i]);
        assert_eq!(result.x[i].len() + result.y[i].len(), wanted.len());
        let error: f64 = found.zip(&wanted).map(|(a, b)| (a - b).abs()).sum();
        assert!(error <= tolerance, "{name} at {t}: {error:e}");
    }
}

/// x' = y, 0 = x + y: the algebraic variable has to follow.
#[test]
fn linear_system_of_index_1() {
    let f: Equations = |_, _, y| array![y[0]];
    let g: Equations = |_, x, y| array![x[0] + y[0]];
    let exact = |t: f64| array![(-t).exp(), -(-t).exp()];
    for (name, method, solve) in SEMI_EXPLICIT {
        for (rtol, bound) in [(1e-4, 1e-2), (1e-6, 1e-4), (1e-8, 2e-6)] {
            for end in [1.0, -1.0] {
                // With a correct and a wrong first value
                for y0 in [-1.0, 0.3] {
                    let o = options(rtol, method);
                    let result = solve(f, g, [0.0, end], array![1.0], array![y0], o);
                    check(name, result, end, DAEIndex::Index1, &exact, bound);
                }
            }
        }
    }
}

/// Robertson's problem with the conservation of mass as constraint
#[test]
fn robertson() {
    let f: Equations = |_, x, y| {
        let (a, b, c) = (0.04 * x[0], 1e4 * x[1] * y[0], 3e7 * x[1] * x[1]);
        array![b - a, a - b - c]
    };
    let g: Equations = |_, x, y| array![x[0] + x[1] + y[0] - 1.0];
    for (name, method, solve) in SEMI_EXPLICIT {
        let o = DAEOptions {
            atol: 1e-11,
            ..options(1e-7, method)
        };
        let result = solve(f, g, [0.0, 40.0], array![1.0, 0.0], array![0.0], o)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(result.success && result.t.last() == Some(&40.0), "{name}");
        let (x, y) = (result.x.last().expect("x"), result.y.last().expect("y"));
        let error = (x[0] - 0.715_827_068_72).abs()
            + 1e4 * (x[1] - 9.185_534_764_6e-6).abs()
            + (y[0] - 0.284_163_745_745).abs();
        assert!(error < 2e-5, "{name}: {error:e}");
    }
}

/// x = e^t (cos t, sin t) is held on a growing circle by y = 1.
#[test]
fn circle_of_index_2() {
    let f: Equations = |_, x, y| array![x[0] * y[0] - x[1], x[0] + x[1] * y[0]];
    let g: Equations = |t, x, _| array![x[0] * x[0] + x[1] * x[1] - (2.0 * t).exp()];
    let exact = |t: f64| array![t.exp() * t.cos(), t.exp() * t.sin(), 1.0];
    for (name, method, solve) in SEMI_EXPLICIT {
        for (rtol, bound) in [(1e-5, 2e-2), (1e-7, 1e-3)] {
            for end in [1.5, -1.5] {
                for y0 in [1.0, 0.0] {
                    let o = options(rtol, method);
                    let result = solve(f, g, [0.0, end], array![1.0, 0.0], array![y0], o);
                    check(name, result, end, DAEIndex::Index2, &exact, bound);
                }
            }
        }
    }
}

const GRAVITY: f64 = 9.81;

/// Position, velocity and tension after 2 units of time, from rest at 45°
const PENDULUM: [f64; 5] = [
    0.68870734932,
    -0.72503943823,
    0.43006435997,
    0.40851361977,
    7.46447562033,
];

/// Voltage and current after 2 units of time
const CIRCUIT: [f64; 2] = [0.72647566569, -0.75101409511];

fn pendulum(_: f64, x: ArrayView1<f64>, tension: ArrayView1<f64>) -> Array1<f64> {
    array![x[2], x[3], -tension[0] * x[0], -GRAVITY - tension[0] * x[1]]
}

/// The pendulum with its length as constraint has index 3, whatever the options say.
#[test]
fn pendulum_of_index_3() {
    let g: Equations = |_, x, _| array![x[0] * x[0] + x[1] * x[1] - 1.0];
    let half = 0.5f64.sqrt();
    let x0 = array![half, -half, 0.0, 0.0];
    let expected = PENDULUM;
    for (name, method, solve) in SEMI_EXPLICIT {
        for index in [DAEIndex::Index1, DAEIndex::Index3] {
            for end in [2.0, -2.0] {
                let o = DAEOptions {
                    index,
                    ..options(1e-7, method)
                };
                let tension = array![GRAVITY * half];
                let result = solve(pendulum, g, [0.0, end], x0.clone(), tension, o)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(result.success, "{name}: {:?}", result.message);
                assert_eq!(result.t.last(), Some(&end));
                assert_eq!(result.index, DAEIndex::Index3);
                let (x, y) = (result.x.last().expect("x"), result.y.last().expect("y"));
                // The motion is symmetric in time.
                let sign = end.signum();
                let error = (x[0] - expected[0]).abs()
                    + (x[1] - expected[1]).abs()
                    + (x[2] - sign * expected[2]).abs()
                    + (x[3] - sign * expected[3]).abs();
                assert!(error < 1e-4, "{name}: {error:e}");
                assert!((y[0] - expected[4]).abs() < 1e-2, "{name}: {}", y[0]);
                for x in &result.x {
                    assert!((x[0] * x[0] + x[1] * x[1] - 1.0).abs() < 1e-6, "{name}");
                }
            }
        }
    }
}

/// The derivative of the length is a constraint for the velocity as well.
#[test]
fn inconsistent_states_are_refused() {
    let g: Equations = |_, x, _| array![x[0] * x[0] + x[1] * x[1] - 1.0];
    for (name, method, solve) in SEMI_EXPLICIT {
        let radial = array![0.0, -1.0, 0.0, 0.5];
        let o = options(1e-6, method);
        let result = solve(pendulum, g, [0.0, 1.0], radial, array![GRAVITY], o.clone());
        assert!(result.is_err(), "{name}");
        // Only one of the functions promises to project the state.
        if name != "solve_higher_index_dae" {
            let longer = array![0.0, -1.1, 0.0, 0.0];
            let result = solve(pendulum, g, [0.0, 1.0], longer, array![GRAVITY], o);
            assert!(result.is_err(), "{name}");
        }
    }
}

struct Function(Equations, usize);

impl ImplicitDAESystem<f64> for Function {
    fn ndim(&self) -> usize {
        self.1
    }

    fn residual(&self, t: f64, y: &Array1<f64>, yp: &Array1<f64>) -> IntegrateResult<Array1<f64>> {
        Ok((self.0)(t, y.view(), yp.view()))
    }
}

type Implicit = fn(
    Equations,
    [f64; 2],
    Array1<f64>,
    Array1<f64>,
    DAEOptions<f64>,
) -> IntegrateResult<DAEResult<f64>>;

const IMPLICIT: [(&str, ODEMethod, Implicit); 6] = [
    ("solve_implicit_dae", ODEMethod::Radau, |f, t, y, yp, o| {
        solve_implicit_dae(f, t, y, yp, Some(o))
    }),
    ("solve_implicit_dae", ODEMethod::Bdf, |f, t, y, yp, o| {
        solve_implicit_dae(f, t, y, yp, Some(o))
    }),
    ("bdf_implicit_dae", ODEMethod::Bdf, bdf_implicit_dae),
    (
        "bdf_implicit_with_index_reduction",
        ODEMethod::Bdf,
        bdf_implicit_with_index_reduction,
    ),
    (
        "krylov_bdf_implicit_dae",
        ODEMethod::Bdf,
        krylov_bdf_implicit_dae,
    ),
    ("radau_iia_dae", ODEMethod::Radau, |f, t, y, yp, o| {
        let system = Function(f, y.len());
        let mut result = radau_iia_dae(&system, t, y, yp, &o)?;
        // This one gives the derivatives as y.
        assert_eq!(result.y.len(), result.t.len());
        result.y = vec![Array1::zeros(0); result.t.len()];
        Ok(result)
    }),
];

/// y' + y + z = 0, y - z = t
#[test]
fn implicit_system_of_index_1() {
    let f: Equations = |t, y, yp| array![yp[0] + y[0] + y[1], y[0] - y[1] - t];
    let exact = |t: f64| {
        let y = 1.25 * (-2.0 * t).exp() + 0.5 * t - 0.25;
        array![y, y - t]
    };
    for (name, method, solve) in IMPLICIT {
        for (rtol, bound) in [(1e-4, 2e-2), (1e-8, 5e-6)] {
            for end in [1.0, -1.0] {
                for yp in [array![-2.0, -3.0], array![0.0, 0.0]] {
                    let o = options(rtol, method);
                    let result = solve(f, [0.0, end], array![1.0, 1.0], yp, o);
                    check(name, result, end, DAEIndex::Index1, &exact, bound);
                }
            }
        }
    }
}

/// C v' + i + v/R = 0, L i' - v + sin t = 0
#[test]
fn implicit_circuit() {
    let f: Equations = |t, y, yp| array![0.1 * yp[0] + y[1] + y[0], yp[1] - y[0] + t.sin()];
    for (name, method, solve) in IMPLICIT {
        let o = options(1e-7, method);
        let start = (array![1.0, 0.0], array![-10.0, 1.0]);
        let result =
            solve(f, [0.0, 2.0], start.0, start.1, o).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(result.success && result.t.last() == Some(&2.0), "{name}");
        let y = result.x.last().expect("a value");
        let error = (y[0] - CIRCUIT[0]).abs() + (y[1] - CIRCUIT[1]).abs();
        assert!(error < 1e-5, "{name}: {error:e}");
    }
}

/// The pendulum, and the circle of index 2, as implicit systems
#[test]
fn implicit_systems_of_higher_index() {
    let swing: Equations = |t, y, yp| {
        let mut residual = -pendulum(
            t,
            y.slice(scirs2_core::ndarray::s![..4]),
            array![y[4]].view(),
        );
        for i in 0..4 {
            residual[i] += yp[i];
        }
        array![
            residual[0],
            residual[1],
            residual[2],
            residual[3],
            y[0] * y[0] + y[1] * y[1] - 1.0
        ]
    };
    let circle: Equations = |t, y, yp| {
        array![
            yp[0] - y[0] * y[2] + y[1],
            yp[1] - y[0] - y[1] * y[2],
            y[0] * y[0] + y[1] * y[1] - (2.0 * t).exp()
        ]
    };
    let exact = |t: f64| array![t.exp() * t.cos(), t.exp() * t.sin(), 1.0];
    let half = 0.5f64.sqrt();
    for (name, method, solve) in IMPLICIT {
        let o = options(1e-7, method);
        let start = (array![1.0, 0.0, 1.0], array![1.0, 1.0, 0.0]);
        let result = solve(circle, [0.0, 1.5], start.0, start.1, o.clone());
        check(name, result, 1.5, DAEIndex::Index2, &exact, 1e-3);

        let tension = GRAVITY * half;
        let y0 = array![half, -half, 0.0, 0.0, tension];
        let yp0 = array![0.0, 0.0, -tension * half, -GRAVITY + tension * half, 0.0];
        let result = solve(swing, [0.0, 2.0], y0, yp0, o).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(result.success, "{name}: {:?}", result.message);
        assert_eq!(result.index, DAEIndex::Index3);
        let y = result.x.last().expect("a value");
        let error: f64 = (0..4).map(|i| (y[i] - PENDULUM[i]).abs()).sum();
        assert!(error < 1e-4, "{name}: {error:e}");
    }
}

/// The remainder 0.1 is shorter than the smallest step 0.3.
#[test]
fn the_end_of_the_interval_wins_over_the_smallest_step() {
    let f: Equations = |_, _, y| array![y[0]];
    let g: Equations = |_, x, y| array![x[0] + y[0]];
    let implicit: Equations = |_, y, yp| array![yp[0] - y[1], y[0] + y[1]];
    for end in [1.0, -1.0] {
        let fixed = |method| DAEOptions {
            h0: Some(0.3),
            min_step: Some(0.3),
            max_step: Some(0.3),
            ..options(0.5, method)
        };
        let exact = |t: f64| array![(-t).exp(), -(-t).exp()];
        for (name, method, solve) in SEMI_EXPLICIT {
            let o = fixed(method);
            let result = solve(f, g, [0.0, end], array![1.0], array![-1.0], o);
            check(name, result, end, DAEIndex::Index1, &exact, 1.1);
        }
        for (name, method, solve) in IMPLICIT {
            let start = (array![1.0, -1.0], array![-1.0, 1.0]);
            let result = solve(implicit, [0.0, end], start.0, start.1, fixed(method));
            check(name, result, end, DAEIndex::Index1, &exact, 1.1);
        }
    }
}

/// Matrices that the user gives are used, and their sign is right in both directions.
#[test]
fn radau_with_given_jacobians() {
    struct Decay;
    impl ImplicitDAESystem<f64> for Decay {
        fn ndim(&self) -> usize {
            2
        }
        fn residual(
            &self,
            _: f64,
            y: &Array1<f64>,
            yp: &Array1<f64>,
        ) -> IntegrateResult<Array1<f64>> {
            Ok(array![2.0 * yp[0] - 2.0 * y[1], y[0] + y[1]])
        }
        fn jacobian_y(&self, _: f64, _: &Array1<f64>, _: &Array1<f64>) -> Option<Array2<f64>> {
            Some(array![[0.0, -2.0], [1.0, 1.0]])
        }
        fn jacobian_yp(&self, _: f64, _: &Array1<f64>, _: &Array1<f64>) -> Option<Array2<f64>> {
            Some(array![[2.0, 0.0], [0.0, 0.0]])
        }
    }
    for end in [1.0f64, -1.0] {
        let o = options(1e-8, ODEMethod::Radau);
        let start = (array![1.0, -1.0], array![-1.0, 1.0]);
        let result = radau_iia_dae(&Decay, [0.0, end], start.0, start.1, &o).expect("a solution");
        let (y, yp) = (result.x.last().expect("y"), result.y.last().expect("y'"));
        assert!((y[0] - (-end).exp()).abs() < 1e-7);
        assert!((yp[0] + (-end).exp()).abs() < 1e-4, "{yp}");
        assert!(result.n_steps < 60);
    }
}
