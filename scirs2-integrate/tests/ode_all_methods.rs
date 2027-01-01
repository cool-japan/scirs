//! Every method that `solve_ivp` offers, on the same problems.
//!
//! The reference values are exact solutions or come from SciPy's Radau and LSODA methods with
//! tolerances of 1e-12 and 1e-13, which agree to the digits that are compared here.

use scirs2_core::ndarray::{array, Array1, Array2, ArrayView1};
use scirs2_integrate::ode::utils::events::{EventAction, EventSpec, ODEOptionsWithEvents};
use scirs2_integrate::ode::{
    solve_ivp, solve_ivp_with_events, MassMatrix, ODEMethod, ODEOptions, ODEResult,
};
use scirs2_integrate::IntegrateResult;

const METHODS: [ODEMethod; 10] = [
    ODEMethod::Euler,
    ODEMethod::RK4,
    ODEMethod::RK45,
    ODEMethod::RK23,
    ODEMethod::Bdf,
    ODEMethod::DOP853,
    ODEMethod::Radau,
    ODEMethod::LSODA,
    ODEMethod::EnhancedLSODA,
    ODEMethod::EnhancedBDF,
];

const ADAPTIVE: [ODEMethod; 8] = [
    ODEMethod::RK45,
    ODEMethod::RK23,
    ODEMethod::DOP853,
    ODEMethod::Bdf,
    ODEMethod::Radau,
    ODEMethod::LSODA,
    ODEMethod::EnhancedLSODA,
    ODEMethod::EnhancedBDF,
];

const STIFF: [ODEMethod; 5] = [
    ODEMethod::Bdf,
    ODEMethod::Radau,
    ODEMethod::LSODA,
    ODEMethod::EnhancedLSODA,
    ODEMethod::EnhancedBDF,
];

fn tolerances(rtol: f64, atol: f64) -> ODEOptions<f64> {
    ODEOptions {
        rtol,
        atol,
        max_steps: 20_000,
        ..Default::default()
    }
}

/// The distance at the end of the interval; NaN stays NaN.
fn distance(result: &ODEResult<f64>, expected: &[f64]) -> f64 {
    let last = result.y.last().expect("a value");
    assert_eq!(last.len(), expected.len());
    last.iter().zip(expected).map(|(a, b)| (a - b).abs()).sum()
}

fn check(
    name: &str,
    method: ODEMethod,
    result: IntegrateResult<ODEResult<f64>>,
    end: f64,
    expected: &[f64],
    tolerance: f64,
) -> ODEResult<f64> {
    let result = result.unwrap_or_else(|e| panic!("{name}, {method:?}: {e}"));
    assert!(result.success, "{name}, {method:?}: {:?}", result.message);
    assert_eq!(result.t.last(), Some(&end), "{name}, {method:?}");
    assert_eq!(result.t.len(), result.y.len());
    let error = distance(&result, expected);
    assert!(
        error <= tolerance,
        "{name}, {method:?}: error {error:e} after {} steps",
        result.n_steps
    );
    result
}

fn decay(_: f64, y: ArrayView1<f64>) -> Array1<f64> {
    -&y.to_owned()
}

/// The remainder 0.1 is shorter than the smallest step 0.3.
///
/// The least accurate method is the backward Euler method, which gives `1 / (0.7³ · 0.9) = 3.24`
/// instead of `e`.
#[test]
fn the_end_of_the_interval_wins_over_the_smallest_step() {
    let e = 1f64.exp();
    for method in METHODS {
        let options = ODEOptions {
            method,
            h0: Some(0.3),
            min_step: Some(0.3),
            max_step: Some(0.3),
            rtol: 0.5,
            atol: 0.5,
            ..Default::default()
        };
        for (span, start, expected, t) in [
            ([0.0, 1.0], 1.0, 1.0 / e, [0.0, 0.3, 0.6, 0.9, 1.0]),
            ([1.0, 0.0], 1.0 / e, 1.0, [1.0, 0.7, 0.4, 0.1, 0.0]),
            ([-1.0, -2.0], 1.0, e, [-1.0, -1.3, -1.6, -1.9, -2.0]),
        ] {
            let options = ODEOptions {
                h0: options.h0.map(|h: f64| h.copysign(span[1] - span[0])),
                ..options.clone()
            };
            let result = solve_ivp(decay, span, array![start], Some(options));
            let result = check(
                "decay",
                method,
                result,
                span[1],
                &[expected],
                0.2 * expected,
            );
            assert_eq!(result.t.len(), t.len(), "{method:?}: {:?}", result.t);
            for (a, b) in result.t.iter().zip(t) {
                assert!((a - b).abs() < 1e-12, "{method:?}: {:?}", result.t);
            }
        }
    }
}

/// Steps that do not fit into the interval exactly must neither fail nor go further.
#[test]
fn many_lengths_of_the_interval() {
    for method in METHODS {
        for k in 1..60 {
            let end = 0.037 * f64::from(k);
            let options = ODEOptions {
                method,
                min_step: Some(0.05),
                max_step: Some(0.1),
                h0: Some(0.1),
                rtol: 1e-2,
                atol: 1e-2,
                ..Default::default()
            };
            for end in [end, -end] {
                // Euler's method with steps of 0.1 is wrong by exp(t · 0.1 / 2) - 1.
                let exact = (-end).exp();
                let result = solve_ivp(decay, [0.0, end], array![1.0], Some(options.clone()));
                check("decay", method, result, end, &[exact], 0.12 * exact);
            }
        }
    }
}

#[test]
fn empty_interval() {
    for method in METHODS {
        let options = ODEOptions {
            method,
            ..Default::default()
        };
        let result = solve_ivp(decay, [2.0, 2.0], array![1.5], Some(options));
        check("decay", method, result, 2.0, &[1.5], 0.0);
    }
}

#[test]
fn oscillator() {
    let f = |_: f64, y: ArrayView1<f64>| array![y[1], -y[0]];
    let exact = |t: f64| [t.cos(), -t.sin()];
    for method in ADAPTIVE {
        for (rtol, bound) in [(1e-4, 1e-2), (1e-6, 1e-4), (1e-8, 2e-6)] {
            for end in [10.0, -10.0] {
                let options = ODEOptions {
                    method,
                    ..tolerances(rtol, rtol * 1e-2)
                };
                let result = solve_ivp(f, [0.0, end], array![1.0, 0.0], Some(options));
                let result = check("oscillator", method, result, end, &exact(end), bound);
                for (t, y) in result.t.iter().zip(&result.y) {
                    let [a, b] = exact(*t);
                    let error = (y[0] - a).abs() + (y[1] - b).abs();
                    assert!(error <= bound, "{method:?} at {t}: {error:e}");
                }
            }
        }
    }
    // Euler's method increases the amplitude by exp(t h / 2) = 1.051.
    for (method, bound) in [(ODEMethod::Euler, 0.075), (ODEMethod::RK4, 2e-9)] {
        for end in [10.0, -10.0] {
            let options = ODEOptions {
                method,
                h0: Some(0.01_f64.copysign(end)),
                max_steps: 2000,
                ..Default::default()
            };
            let result = solve_ivp(f, [0.0, end], array![1.0, 0.0], Some(options));
            check("oscillator", method, result, end, &exact(end), bound);
        }
    }
}

#[test]
fn stiff_linear_problem() {
    let f = |t: f64, y: ArrayView1<f64>| array![-1e6 * (y[0] - t.cos()) - t.sin()];
    for method in STIFF {
        let options = ODEOptions {
            method,
            ..tolerances(1e-7, 1e-9)
        };
        // The first value is not on the slow solution.
        let result = solve_ivp(f, [0.0, 2.0], array![0.0], Some(options));
        let result = check("stiff", method, result, 2.0, &[2f64.cos()], 1e-6);
        assert!(result.n_steps < 1000, "{method:?}: {}", result.n_steps);
    }
}

#[test]
fn brusselator() {
    let f = |_: f64, y: ArrayView1<f64>| {
        let product = y[0] * y[0] * y[1];
        array![1.0 + product - 4.0 * y[0], 3.0 * y[0] - product]
    };
    for method in ADAPTIVE {
        let options = ODEOptions {
            method,
            ..tolerances(1e-7, 1e-9)
        };
        let result = solve_ivp(f, [0.0, 20.0], array![1.5, 3.0], Some(options));
        let expected = [0.498_637_071_268, 4.596_780_349_452];
        check("Brusselator", method, result, 20.0, &expected, 2e-5);
    }
}

#[test]
fn van_der_pol() {
    for (mu, end, expected, methods) in [
        (
            10.0,
            20.0,
            [1.939_358_532_78, -0.070_081_505_736],
            &ADAPTIVE[..],
        ),
        (
            1000.0,
            1000.0,
            [-1.863_646_254_80, 0.000_753_543_086_55],
            &STIFF[..],
        ),
    ] {
        for &method in methods {
            let f = move |_: f64, y: ArrayView1<f64>| {
                array![y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]]
            };
            let options = ODEOptions {
                method,
                ..tolerances(1e-7, 1e-10)
            };
            let result = solve_ivp(f, [0.0, end], array![2.0, 0.0], Some(options));
            check("Van der Pol", method, result, end, &expected, 1e-4);
        }
    }
}

#[test]
fn robertson() {
    let f = |_: f64, y: ArrayView1<f64>| {
        let (a, b, c) = (0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] * y[1]);
        array![b - a, a - b - c, c]
    };
    for method in STIFF {
        let options = ODEOptions {
            method,
            ..tolerances(1e-7, 1e-11)
        };
        let result = solve_ivp(f, [0.0, 40.0], array![1.0, 0.0, 0.0], Some(options));
        let expected = [0.715_827_068_72, 9.185_534_764_6e-6, 0.284_163_745_745];
        check("Robertson", method, result, 40.0, &expected, 2e-5);
    }
}

/// y' = y², y(0) = 1 has a pole at 1. No method may claim to have passed it.
#[test]
fn a_pole_is_no_success() {
    let f = |_: f64, y: ArrayView1<f64>| array![y[0] * y[0]];
    for method in ADAPTIVE {
        let options = ODEOptions {
            method,
            ..tolerances(1e-6, 1e-9)
        };
        if let Ok(result) = solve_ivp(f, [0.0, 2.0], array![1.0], Some(options)) {
            assert!(!result.success, "{method:?}: {:?}", result.y.last());
        }
    }
}

/// A slope that is no number must end the integration.
#[test]
fn an_undefined_slope_is_no_success() {
    let f = |t: f64, _: ArrayView1<f64>| array![(1.0 - t).sqrt()];
    for method in METHODS {
        let options = ODEOptions {
            method,
            ..tolerances(1e-6, 1e-9)
        };
        if let Ok(result) = solve_ivp(f, [0.0, 2.0], array![0.0], Some(options)) {
            assert!(!result.success, "{method:?}: {:?}", result.y.last());
        }
    }
}

/// `M(t, y) y' = f` with `y = (cos t, sin t)`
#[test]
fn regular_mass_matrices() {
    let constant = |_: f64, _: ArrayView1<f64>| array![[2.0, 1.0], [0.0, 4.0]];
    let of_time = |t: f64, _: ArrayView1<f64>| array![[2.0 + t, 0.5], [t * 0.25, 1.0]];
    let of_state =
        |t: f64, y: ArrayView1<f64>| array![[2.0 + y[0], y[1]], [0.0, 3.0 + t.sin() * y[0]]];
    type Matrix = fn(f64, ArrayView1<f64>) -> Array2<f64>;
    let problems: [(&str, Matrix, MassMatrix<f64>); 3] = [
        (
            "constant",
            constant,
            MassMatrix::constant(constant(0.0, array![0.0, 0.0].view())),
        ),
        (
            "of time",
            of_time,
            MassMatrix::time_dependent(move |t| of_time(t, array![0.0, 0.0].view())),
        ),
        ("of state", of_state, MassMatrix::state_dependent(of_state)),
    ];
    for (name, matrix, mass) in problems {
        let f = move |t: f64, y: ArrayView1<f64>| matrix(t, y).dot(&array![-y[1], y[0]]);
        for method in ADAPTIVE {
            for (start, end) in [(0.0f64, 3.0f64), (3.0, 0.0)] {
                let options = ODEOptions {
                    method,
                    mass_matrix: Some(mass.clone()),
                    ..tolerances(1e-7, 1e-9)
                };
                let y0 = array![start.cos(), start.sin()];
                let result = solve_ivp(f, [start, end], y0, Some(options));
                check(name, method, result, end, &[end.cos(), end.sin()], 2e-5);
            }
        }
    }
}

/// `diag(2, 1) y' = (2 y₁, -y₀)` gives (cos t, -sin t), whose first component vanishes at π/2
/// and 3π/2, falling and rising.
#[test]
fn events_with_and_without_mass_matrix() {
    let pi = std::f64::consts::PI;
    type Slope = fn(f64, ArrayView1<f64>) -> Array1<f64>;
    let plain: Slope = |_, y| array![y[1], -y[0]];
    let scaled: Slope = |_, y| array![2.0 * y[1], -y[0]];
    let matrix = || array![[2.0, 0.0], [0.0, 1.0]];
    let problems = [
        (plain, None),
        (plain, Some(MassMatrix::identity())),
        (scaled, Some(MassMatrix::constant(matrix()))),
        (scaled, Some(MassMatrix::time_dependent(move |_| matrix()))),
        (
            scaled,
            Some(MassMatrix::state_dependent(move |_, _| matrix())),
        ),
    ];
    for (f, mass_matrix) in problems {
        for method in ADAPTIVE {
            for sign in [1.0, -1.0] {
                let options = ODEOptions {
                    method,
                    mass_matrix: mass_matrix.clone(),
                    max_step: Some(0.05),
                    ..tolerances(1e-8, 1e-10)
                };
                let events = |action| {
                    vec![EventSpec {
                        id: "zero".to_string(),
                        action,
                        ..Default::default()
                    }]
                };
                let g = |_: f64, y: ArrayView1<f64>| y[0];
                let run = |action| {
                    let options = ODEOptionsWithEvents::new(options.clone(), events(action));
                    let y0 = array![1.0, 0.0];
                    solve_ivp_with_events(f, [0.0, 5.0 * sign], y0, vec![g], options)
                        .unwrap_or_else(|e| panic!("{method:?}: {e}"))
                };
                let all = run(EventAction::Continue);
                assert_eq!(all.base_result.t.last(), Some(&(5.0 * sign)));
                let found = all.get_events("zero");
                assert_eq!(found.len(), 2, "{method:?}");
                for (event, (time, direction)) in found.iter().zip([(pi / 2.0, -1), (1.5 * pi, 1)])
                {
                    assert!((event.time - sign * time).abs() < 2e-6, "{method:?}");
                    assert_eq!(event.direction, direction);
                }
                let middle = all.at_time(2.0 * sign).expect("inside").expect("dense");
                assert!((middle[0] - 2f64.cos()).abs() < 2e-6);

                let stopped = run(EventAction::Stop);
                assert!(stopped.event_termination && stopped.base_result.success);
                let end = stopped.base_result.t.last().expect("a time");
                assert!((end - sign * pi / 2.0).abs() < 2e-6, "{method:?}: {end}");
            }
        }
    }
}

/// y₀' = -y₁, 0 = y₀ - y₁ : both are exp(-t).
#[test]
fn singular_mass_matrix() {
    let f = |_: f64, y: ArrayView1<f64>| array![-y[1], y[0] - y[1]];
    let mass = MassMatrix::constant(array![[1.0, 0.0], [0.0, 0.0]]);
    for method in METHODS {
        let options = ODEOptions {
            method,
            mass_matrix: Some(mass.clone()),
            ..tolerances(1e-8, 1e-10)
        };
        let result = solve_ivp(f, [0.0, 2.0], array![1.0, 1.0], Some(options));
        if matches!(
            method,
            ODEMethod::Bdf | ODEMethod::EnhancedBDF | ODEMethod::Radau
        ) {
            let expected = (-2f64).exp();
            check("singular", method, result, 2.0, &[expected; 2], 1e-6);

            let options = ODEOptions {
                method,
                mass_matrix: Some(mass.clone()),
                ..tolerances(1e-8, 1e-10)
            };
            let events = vec![EventSpec::default()];
            let options = ODEOptionsWithEvents::new(options, events);
            let half = |_: f64, y: ArrayView1<f64>| y[1] - 0.5;
            let result =
                solve_ivp_with_events(f, [0.0, 2.0], array![1.0, 1.0], vec![half], options)
                    .expect("a solution");
            let time = result.first_event("default").expect("an event").time;
            assert!((time - 2f64.ln()).abs() < 1e-6, "{method:?}: {time}");
        } else {
            assert!(result.is_err(), "{method:?}");
        }
    }
}
