//! The remaining solvers that choose or shorten their own steps: they end at the end of the
//! interval, whatever rounding leaves over, and never return less without an error.

use scirs2_core::ndarray::{array, Array1, ArrayView1};
use scirs2_core::random::prelude::seeded_rng;
use scirs2_integrate::adaptive::embedded_rk::{bs23, dopri5, dopri5_dense, rkck};
use scirs2_integrate::dde::{solve_dde, DDEOptions, SimpleConstantDDE};
use scirs2_integrate::ode::ensemble::{EnsembleConfig, OdeEnsembleSolver};
use scirs2_integrate::sde::jump_diffusion::{kou_double_exponential, merton_jump_diffusion};

/// Ends whose sums of steps are rounded in many ways
fn ends() -> impl Iterator<Item = f64> {
    (1..=400).map(|k| 0.0173 * k as f64 * (1.0 + 1e-3 * (k as f64).sin()))
}

#[test]
fn embedded_runge_kutta_methods() {
    let decay = |_t: f64, y: &[f64]| vec![-y[0]];
    for (k, end) in ends().enumerate() {
        for start in [0.0, 0.1, end + 1.0] {
            let exact = (start - end).exp();
            let results = [
                dopri5(decay, start, &[1.0], end, 1e-7, 1e-9),
                bs23(decay, start, &[1.0], end, 1e-5, 1e-7),
                rkck(decay, start, &[1.0], end, 1e-7, 1e-9),
            ];
            for (method, result) in results.into_iter().enumerate() {
                let result = result.unwrap_or_else(|e| panic!("{method} {k} {start} {end}: {e}"));
                assert_eq!(result.t.last(), Some(&end), "{method} {k} {start}");
                let y = result.y.last().expect("a solution")[0];
                assert!(
                    (y - exact).abs() < 2e-5 * (1.0 + exact),
                    "{method} {k} {start}: {y}"
                );
            }
            let (result, dense) = dopri5_dense(decay, start, &[1.0], end, 1e-7, 1e-9)
                .unwrap_or_else(|e| panic!("dense {k} {start} {end}: {e}"));
            assert_eq!(result.t.last(), Some(&end));
            for piece in dense {
                for part in [0.25, 0.5, 0.8] {
                    let t = piece.t_prev + part * piece.h;
                    let error = piece.eval(t)[0] - (start - t).exp();
                    assert!(
                        error.abs() < 1e-6 * (1.0 + exact),
                        "{k} {start} {t}: {error}"
                    );
                }
            }
        }
    }
}

/// y'(t) = -y(t - tau), y = 1 before 0: the method of steps gives a polynomial on each interval
#[test]
fn delay_equation_passes_every_discontinuity() {
    for tau in [0.1, 1.0 / 3.0, 0.7, 1.0] {
        for end in ends().step_by(7) {
            let mut exact = 1.0;
            let mut factorial = 1.0;
            for k in 1..200 {
                let since = end - (k as f64 - 1.0) * tau;
                if since <= 0.0 {
                    break;
                }
                factorial *= k as f64;
                exact += (-since).powi(k) / factorial;
            }
            let system = SimpleConstantDDE::new(
                1,
                tau,
                |_t, _y: ArrayView1<f64>, old: ArrayView1<f64>| -> Array1<f64> { array![-old[0]] },
                |_t| array![1.0],
            );
            let options = DDEOptions {
                rtol: 1e-8,
                atol: 1e-10,
                ..Default::default()
            };
            let result = solve_dde(&system, [0.0, end], &options).expect("a solution");
            assert!(result.success, "{tau} {end}: {:?}", result.message);
            assert_eq!(result.t.last(), Some(&end), "{tau} {end}");
            let y = result.y.last().expect("a solution")[0];
            assert!(
                (y - exact).abs() < 1e-6,
                "{tau} {end}: {y} instead of {exact}"
            );
            let mut kinks = result.discontinuities.clone();
            kinks.dedup();
            assert_eq!(kinks, result.discontinuities, "{tau} {end}");
        }
    }
}

#[test]
fn ensemble_reports_members_that_fail() {
    let mut config = EnsembleConfig::default();
    config.n_ensemble = 2;
    config.n_threads = 1;
    config.max_steps = 1000;
    let solver = OdeEnsembleSolver::new(config.clone());
    let f = |t: f64, y: &[f64], bad: &bool| vec![if *bad && t > 0.5 { f64::NAN } else { -y[0] }];
    let result = solver
        .solve(f, &[false, true], &[vec![1.0], vec![1.0]], &config)
        .expect("results");
    assert_eq!(result.converged, [true, false]);
    let y = result.trajectories[0].last().expect("a solution")[0];
    assert!((y - (-1.0f64).exp()).abs() < 1e-5);
    assert_eq!(result.times[0].last(), Some(&1.0));
}

#[test]
fn jump_diffusion_paths_are_numbers() {
    for (k, end) in ends().enumerate() {
        for parts in [3.0, 7.0, 10.0, 49.0] {
            let dt = end / parts;
            for start in [0.0, 0.3, 7.7] {
                let span = (start, start + end);
                let mut rng = seeded_rng(k as u64);
                let paths = [
                    merton_jump_diffusion(0.1, 0.2, 1.0, 0.0, 0.1, 1.0, span, dt, &mut rng),
                    kou_double_exponential(0.1, 0.2, 1.0, 0.5, 5.0, 5.0, 1.0, span, dt, &mut rng),
                ];
                for path in paths {
                    let path = path.expect("a path");
                    assert!(path.iter().all(|(t, s)| t.is_finite() && s.is_finite()));
                    assert!(path.windows(2).all(|w| w[1].0 > w[0].0), "{span:?} {dt}");
                    assert_eq!(path.last().map(|p| p.0), Some(span.1));
                }
            }
        }
    }
}
