//! Tests for online/streaming interpolation.
//!
//! * `streaming_rbf_matches_full_resolve_per_step` – the incremental Cholesky updates of
//!   `OnlineRbfInterpolator` against a factorization from scratch, after every step;
//! * `streaming_rbf_sliding_window_bounded_memory` – the window is exactly the most recent
//!   `max_points` samples and the model interpolates them;
//! * `streaming_spline_reproduces_linear_data` – the natural cubic spline of the window
//!   (`OnlineSplineInterpolator`) reproduces linear data exactly, inside and outside the window.
//!
//! * `removing_the_partner_of_a_near_twin_keeps_the_factor` and
//!   `a_singular_window_is_refused_by_both_strategies` – the reproducers of a verification
//!   pass: the rank-one update on removal divided by the pivot and lost `ε / pivot`, after
//!   which a numerically singular window was accepted.
//!
//! The reference values for every streaming type are in `streaming_reference.rs`.

use scirs2_interpolate::streaming::{
    make_online_spline_interpolator, StreamingConfig, StreamingInterpolator, StreamingPoint,
};
use scirs2_interpolate::streaming_online::{OnlineConfig, OnlineRbfInterpolator, UpdateStrategy};

/// Add 10 points one at a time with both strategies and compare the predictions after every
/// step.  The two models solve the same system with different rounding, so they agree to the
/// bound `8 (n+1)(n+2) ε κ₁ ‖α‖₁` (condition number and coefficients of the full model).
#[test]
fn streaming_rbf_matches_full_resolve_per_step() {
    let sigma = 1.5_f64;
    let make = |strategy| {
        OnlineRbfInterpolator::new(
            OnlineConfig {
                max_points: 50,
                nugget: 0.0,
                update_strategy: strategy,
            },
            sigma,
        )
        .expect("valid configuration")
    };
    let mut inc = make(UpdateStrategy::Incremental);
    let mut full = make(UpdateStrategy::FullRecompute);

    for i in 0..10 {
        let x = i as f64 * 0.5;
        let y = x * x - 2.0 * x + 1.0;
        inc.add_point(x, y).expect("incremental add_point");
        full.add_point(x, y).expect("full add_point");
        let n = full.len() as f64;
        let alpha_l1: f64 = full.coefficients().iter().map(|a| a.abs()).sum();
        let bound = 8.0 * (n + 1.0) * (n + 2.0) * f64::EPSILON * full.condition_number() * alpha_l1;
        for xq in [0.25, 0.75, 1.5, 2.5, 3.0, 3.75] {
            let v_inc = inc.predict(xq).expect("incremental predict");
            let v_full = full.predict(xq).expect("full predict");
            assert!(
                (v_inc - v_full).abs() <= bound,
                "step {i}, x={xq}: incremental={v_inc}, full={v_full}, bound {bound:e}"
            );
        }
    }
    // the condition number of this window (spacing 0.5, sigma 1.5, 10 points) is 5.9e8
    // (mpmath): accepted, and every digit beyond ~1e-7 relative is rounding
    assert!(full.condition_number() > 1e8 && full.condition_number() < 1e10);
}

/// Add 100 points with max_points = 20: exactly the 20 most recent samples remain, and the
/// model interpolates them.
#[test]
fn streaming_rbf_sliding_window_bounded_memory() {
    let max_pts = 20_usize;
    let mut interp = OnlineRbfInterpolator::new(
        OnlineConfig {
            max_points: max_pts,
            nugget: 0.0,
            update_strategy: UpdateStrategy::Incremental,
        },
        1.0,
    )
    .expect("valid configuration");

    let n_total = 100_usize;
    for i in 0..n_total {
        interp
            .add_point(i as f64, (i as f64).sin())
            .expect("add_point");
    }

    assert_eq!(interp.len(), max_pts);
    let expected: Vec<f64> = ((n_total - max_pts)..n_total).map(|i| i as f64).collect();
    assert_eq!(interp.x_data(), expected.as_slice());
    let tol = 64.0 * f64::EPSILON * interp.condition_number();
    for (&x, &y) in interp.x_data().iter().zip(interp.y_data()) {
        let v = interp.predict(x).expect("predict");
        assert!((v - y).abs() <= tol, "x={x}: {v} vs {y} (tol {tol:e})");
    }
}

/// Insert 5 knots of f(x) = x one at a time: the natural cubic spline of the window is the
/// straight line (its second derivative vanishes at the ends and the data are linear), so it
/// reproduces f to rounding level at midpoints and outside the window.
#[test]
fn streaming_spline_reproduces_linear_data() {
    let mut interp =
        make_online_spline_interpolator::<f64>(Some(StreamingConfig { window_size: 50 }))
            .expect("valid configuration");
    for i in 0..5 {
        let x = i as f64;
        interp
            .add_point(StreamingPoint::new(x, x))
            .expect("insert knot");
    }
    for xq in [-0.75, 0.5, 1.5, 2.5, 3.5, 4.5] {
        let val = interp.predict(xq).expect("predict");
        assert!(
            (val - xq).abs() <= 16.0 * f64::EPSILON * 4.5,
            "x={xq}: got {val}"
        );
    }
}

fn online(strategy: UpdateStrategy, max_points: usize, sigma: f64) -> OnlineRbfInterpolator {
    OnlineRbfInterpolator::new(
        OnlineConfig {
            max_points,
            nugget: 0.0,
            update_strategy: strategy,
        },
        sigma,
    )
    .expect("valid configuration")
}

/// A window of 9 points whose first two are `g` apart (condition number about `1e12`: accepted)
/// loses the older of the two when a tenth point arrives.  The factor after that removal must
/// be the factor of the remaining, well-conditioned window: the coefficients of the incremental
/// model agree with those of a factorization from scratch to `64 n ε κ₁` (κ₁ = 113 for the
/// window that is left).  With the pivot-dividing form of the update they differed by `1e-10`.
#[test]
fn removing_the_partner_of_a_near_twin_keeps_the_factor() {
    let signal = |x: f64| (0.7 * x).sin() + 0.3 * (2.3 * x).cos();
    for gap in [1e-6, 3e-7, 1e-7] {
        let mut inc = online(UpdateStrategy::Incremental, 9, 1.1);
        let mut full = online(UpdateStrategy::FullRecompute, 9, 1.1);
        let mut xs = vec![0.0, gap];
        xs.extend((1..=7).map(f64::from));
        for &x in &xs {
            let y = signal(x) + if x == gap { 0.01 } else { 0.0 };
            inc.add_point(x, y).expect("incremental add_point");
            full.add_point(x, y).expect("full add_point");
        }
        assert!(
            full.condition_number() > 1e9,
            "gap {gap:e}: the pair must make the window ill-conditioned ({:e})",
            full.condition_number()
        );
        // the tenth point evicts x = 0, the older partner of the pair
        inc.add_point(9.0, signal(9.0))
            .expect("incremental eviction");
        full.add_point(9.0, signal(9.0)).expect("full eviction");
        let kappa = full.condition_number();
        assert!(
            kappa < 1e3,
            "gap {gap:e}: remaining window, condition {kappa:e}"
        );
        let scale = full
            .coefficients()
            .iter()
            .fold(0.0_f64, |acc, c| acc.max(c.abs()));
        let bound = 64.0 * 9.0 * f64::EPSILON * kappa * scale;
        for (i, (a, b)) in inc
            .coefficients()
            .iter()
            .zip(full.coefficients().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() <= bound,
                "gap {gap:e}, coefficient {i}: incremental {a:e}, full {b:e}, bound {bound:e}"
            );
        }
        assert!(
            (inc.condition_number() / kappa - 1.0).abs() < 1e-6,
            "gap {gap:e}: condition {} against {kappa}",
            inc.condition_number()
        );
    }
}

/// Eleven samples from a random stream (window 10): the seventh is `8.5e-7` from the first,
/// which is accepted; the eleventh is `1.6e-12` from the eighth, which makes the matrix
/// numerically singular (as stored in double precision it has a negative eigenvalue).  Both
/// strategies must refuse it and leave the window as it was; the incremental one accepted it
/// with a reported condition number of `1.5e14`.
#[test]
fn a_singular_window_is_refused_by_both_strategies() {
    let samples = [
        (139.63228872046002, -0.09867774447883952),
        (140.1812660711333, -0.7716403705379979),
        (137.68481755346028, 0.5923495109508832),
        (131.20027582551162, -0.3630522647753809),
        (142.860853875599, -0.6074335662300562),
        (143.9380912410095, 0.09721955386525619),
        (139.63228956672788, -0.10686249450368397),
        (146.02656015352423, 0.7033035485314839),
        (147.30788443389898, 0.7783548173016699),
        (149.29878811739954, -0.9172848266454247),
        (146.02656015352582, 0.6844615398284115),
    ];
    for strategy in [UpdateStrategy::Incremental, UpdateStrategy::FullRecompute] {
        let mut model = online(strategy, 10, 1.1);
        for &(x, y) in &samples[..10] {
            model
                .add_point(x, y)
                .unwrap_or_else(|e| panic!("{strategy:?}: sample at {x}: {e}"));
        }
        let before: Vec<f64> = model.coefficients().to_vec();
        let condition = model.condition_number();
        let (x, y) = samples[10];
        let outcome = model.add_point(x, y);
        assert!(
            matches!(
                outcome,
                Err(scirs2_interpolate::error::InterpolateError::NumericalInstability { .. })
            ),
            "{strategy:?}: the eleventh sample must be refused, got {outcome:?} (condition {:e})",
            model.condition_number()
        );
        // the refusal is atomic
        assert_eq!(model.len(), 10, "{strategy:?}");
        assert_eq!(model.coefficients(), &before[..], "{strategy:?}");
        assert_eq!(
            model.condition_number().to_bits(),
            condition.to_bits(),
            "{strategy:?}"
        );
    }
}
