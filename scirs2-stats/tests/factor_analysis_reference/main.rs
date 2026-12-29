//! `multivariate::FactorAnalysis` against scikit-learn and against a maximum likelihood fit of
//! its own (see `data.rs`). The maximum is unique up to a rotation of the factors, so that the
//! covariance `L L' + Psi` and the likelihood are compared, not the loadings.

mod data;

use data::*;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, Axis};
use scirs2_stats::multivariate::{FactorAnalysis, FactorAnalysisResult, RotationType};

fn matrix(values: &[f64], cols: usize) -> Array2<f64> {
    Array2::from_shape_vec((values.len() / cols, cols), values.to_vec()).expect("shape")
}

fn covariance(r: &FactorAnalysisResult) -> Array2<f64> {
    r.loadings.dot(&r.loadings.t()) + Array2::from_diag(&r.noise_variance)
}

/// Largest difference between two covariance matrices in units of the standard deviations
fn difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.indexed_iter()
        .map(|((i, j), x)| (x - b[[i, j]]).abs() / (b[[i, i]] * b[[j, j]]).sqrt())
        .fold(0.0, f64::max)
}

fn fit(x: ArrayView2<f64>, factors: usize, rotation: RotationType) -> FactorAnalysisResult {
    FactorAnalysis::new(factors)
        .expect("model")
        .with_rotation(rotation)
        .with_tolerance(1e-10)
        .with_max_iter(10_000)
        .fit(x)
        .expect("fit")
}

#[test]
fn maximum_likelihood() {
    let two = (
        &TWO_X[..],
        &TWO_COVARIANCE[..],
        &TWO_PSI[..],
        TWO_LOG_LIKELIHOOD,
        6,
        2,
    );
    let one = (
        &ONE_X[..],
        &ONE_COVARIANCE[..],
        &ONE_PSI[..],
        ONE_LOG_LIKELIHOOD,
        4,
        1,
    );
    for (x, expected, psi, likelihood, p, k) in [two, one] {
        for rotation in [RotationType::None, RotationType::Varimax] {
            let r = fit(matrix(x, p).view(), k, rotation);
            assert!(
                (r.log_likelihood - likelihood).abs() < 1e-7,
                "{}",
                r.log_likelihood
            );
            let error = difference(&covariance(&r), &matrix(expected, p));
            assert!(error < 1e-4, "covariance: {error:.1e}");
            for (a, b) in r.noise_variance.iter().zip(psi) {
                assert!(
                    (a / b - 1.0).abs() < 1e-3,
                    "noise variance {a} instead of {b}"
                );
            }
        }
    }
}

/// With the default options, as users call it
#[test]
fn default_options() {
    let r = FactorAnalysis::new(2)
        .expect("model")
        .fit(matrix(&TWO_X, 6).view())
        .expect("fit");
    assert!(
        (r.log_likelihood - TWO_LOG_LIKELIHOOD).abs() < 1e-4,
        "{}",
        r.log_likelihood
    );
    assert!(r.n_iter < 1000);
}

/// The model does not depend on the units of the variables: columns times `s` give loadings
/// times `s`, and the log-likelihood changes by `-n log(s)`.
#[test]
fn units_of_the_variables() {
    let units = Array1::from_vec(vec![1e-6, 1.0, 1e5, 10.0, 1e-2, 1.0]);
    let x = matrix(&TWO_X, 6) * &units;
    let r = fit(x.view(), 2, RotationType::None);
    let shift: f64 = units.iter().map(|u| u.ln()).sum::<f64>() * -40.0;
    assert!(
        (r.log_likelihood - shift - TWO_LOG_LIKELIHOOD).abs() < 1e-6,
        "{}",
        r.log_likelihood
    );
    let back = covariance(&r) / &units / &units.clone().insert_axis(Axis(1));
    let error = difference(&back, &matrix(&TWO_COVARIANCE, 6));
    assert!(error < 1e-4, "{error:.1e}");
}

/// Loadings up to the order and the signs of the factors
fn loadings_differ(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let distance = |i: usize, j: usize| {
        let (x, y) = (a.column(i), b.column(j));
        let worst = |s: f64| {
            x.iter()
                .zip(y.iter())
                .map(|(u, v)| (u - s * v).abs())
                .fold(0.0, f64::max)
        };
        worst(1.0).min(worst(-1.0))
    };
    let straight = distance(0, 0).max(distance(1, 1));
    straight.min(distance(0, 1).max(distance(1, 0)))
}

#[test]
fn rotations() {
    let x = matrix(&TWO_X, 6);
    let varimax = fit(x.view(), 2, RotationType::Varimax);
    let error = loadings_differ(&varimax.loadings, &matrix(&TWO_VARIMAX, 2));
    assert!(error < 1e-4, "varimax: {error:.1e}");
    let promax = fit(x.view(), 2, RotationType::Promax);
    let error = loadings_differ(&promax.loadings, &matrix(&TWO_PROMAX, 2));
    assert!(error < 2e-4, "promax: {error:.1e}");
    // a rotation does not change the model
    assert!((promax.log_likelihood - varimax.log_likelihood).abs() < 1e-9);
}

#[test]
fn scores_and_shares_of_the_variance() {
    let x = matrix(&TWO_X, 6);
    let model = FactorAnalysis::new(2)
        .expect("model")
        .with_tolerance(1e-10)
        .with_max_iter(10_000);
    let r = model.fit(x.view()).expect("fit");
    let common = r.scores.dot(&r.loadings.t());
    let expected = matrix(&TWO_COMMON, 6);
    for i in 0..3 {
        for j in 0..6 {
            assert!((common[[i, j]] - expected[[i, j]]).abs() < 1e-3);
        }
    }
    assert_eq!(model.transform(x.view(), &r).expect("transform"), r.scores);
    let c = matrix(&TWO_COVARIANCE, 6);
    let total: f64 = c.diag().sum();
    let share = (total - TWO_PSI.iter().sum::<f64>()) / total;
    assert!((r.explained_variance_ratio.sum() - share).abs() < 1e-3);
    for j in 0..6 {
        assert!((r.communalities[j] - (1.0 - TWO_PSI[j] / c[[j, j]])).abs() < 1e-3);
    }
}

/// More factors than the data have, a constant column, more variables than samples
#[test]
fn unusual_data() {
    let one = matrix(&ONE_X, 4);
    let r = fit(one.view(), 2, RotationType::Varimax);
    assert!(r.log_likelihood > ONE_LOG_LIKELIHOOD - 1e-6 && r.log_likelihood.is_finite());
    assert!(r.scores.iter().all(|x| x.is_finite()));
    let mut constant = matrix(&TWO_X, 6);
    constant.column_mut(2).fill(3.5);
    assert!(FactorAnalysis::new(2)
        .expect("model")
        .fit(constant.view())
        .is_err());
    let few = matrix(&TWO_X[..30], 6);
    let r = FactorAnalysis::new(1)
        .expect("model")
        .fit(few.view())
        .expect("fit");
    assert!(r.log_likelihood.is_finite() && r.noise_variance.iter().all(|x| *x > 0.0));
}

/// The generic variant: the same model, and the rotations that it offered did nothing
#[test]
fn enhanced_factor_analysis_agrees() {
    use scirs2_stats::multivariate::{
        enhanced_factor_analysis, EnhancedRotationMethod as Rotation,
    };
    let x = matrix(&TWO_X, 6);
    let run = |r| enhanced_factor_analysis(&x.view(), 2, Some(r)).expect("fit");
    let plain = run(Rotation::None);
    let c = plain.loadings.dot(&plain.loadings.t()) + Array2::from_diag(&plain.uniquenesses);
    assert!(difference(&c, &matrix(&TWO_COVARIANCE, 6)) < 1e-3);
    let likelihood = plain.log_likelihood.expect("likelihood");
    assert!(
        (likelihood - TWO_LOG_LIKELIHOOD).abs() < 1e-4,
        "{likelihood}"
    );
    for (rotation, expected) in [
        (Rotation::Varimax, &TWO_VARIMAX),
        (Rotation::Promax, &TWO_PROMAX),
    ] {
        let error = loadings_differ(&run(rotation).loadings, &matrix(expected, 2));
        assert!(error < 2e-3, "{error:.1e}");
    }
    let fourth = |l: &Array2<f64>| l.iter().map(|v| v.powi(4)).sum::<f64>();
    let quartimax = run(Rotation::Quartimax).loadings;
    assert!(fourth(&quartimax) >= fourth(&matrix(&TWO_VARIMAX, 2)) - 1e-3);
    assert!(fourth(&quartimax) > fourth(&plain.loadings) - 1e-9);
}

/// SciPy 1.17 `chi2.sf` for the statistic of the first eight samples
#[test]
fn bartlett_test_of_sphericity() {
    let x = matrix(&ONE_X[..32], 4);
    let (statistic, p) =
        scirs2_stats::multivariate::efa::bartlett_test(x.view()).expect("bartlett");
    assert!((statistic - 18.769763752524675).abs() < 1e-9, "{statistic}");
    assert!((p - 0.004570662505681448).abs() < 1e-11, "{p}");
}

/// 500 samples of 6 variables with 2 factors (linear congruential generator, Box and Muller)
fn two_factors() -> Array2<f64> {
    let loadings = [
        [0.9, 0.0],
        [0.8, 0.1],
        [0.7, -0.1],
        [0.0, 0.9],
        [0.1, 0.8],
        [-0.1, 0.7],
    ];
    let noise = [0.3, 0.4, 0.5, 0.3, 0.4, 0.5];
    let mut state = 57_u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut normal = move || {
        let (u, v) = (uniform(), uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    };
    let mut data = Array2::zeros((500, 6));
    for mut row in data.rows_mut() {
        let (f, g) = (normal(), normal());
        for (x, (l, s)) in row.iter_mut().zip(loadings.iter().zip(noise)) {
            *x = l[0] * f + l[1] * g + s * normal();
        }
    }
    data
}

/// One factor too many: a noise variance goes towards zero (Heywood case) and the likelihood is
/// flat. The maximum is the best of 20 runs of L-BFGS-B (SciPy); the expectation maximization of
/// scikit-learn has -2824.875 after 1,000 steps and -2824.840 after 200,000.
#[test]
fn more_factors_than_the_data_have() {
    let data = two_factors();
    for scale in [0.01, 1.0, 10.0] {
        let scaled = &data * scale;
        let shift = 3000.0 * f64::ln(scale);
        for (factors, maximum) in [
            (1, -3384.220524),
            (2, -2826.972551),
            (3, -2824.839543),
            (4, -2824.836151),
            (5, -2824.836151),
        ] {
            let default = FactorAnalysis::new(factors).expect("model");
            let default = default
                .fit(scaled.view())
                .expect("fit with the default options");
            for r in [default, fit(scaled.view(), factors, RotationType::None)] {
                let l = r.log_likelihood + shift;
                assert!((l - maximum).abs() < 1e-3, "{factors} factors: {l}");
                assert!(r.noise_variance.iter().all(|x| *x > 0.0));
                assert!(r.scores.iter().all(|x| x.is_finite()));
                if factors <= 3 {
                    // the reading that the documentation gives for a Heywood case
                    let heywood = r.communalities.iter().any(|x| *x > 0.99);
                    assert_eq!(heywood, factors == 3, "{}", r.communalities);
                }
            }
        }
    }
}

/// While the likelihood still rises, there is no result.
#[test]
fn too_few_evaluations() {
    let fa = FactorAnalysis::new(3).expect("options").with_max_iter(10);
    assert!(fa.fit(two_factors().view()).is_err());
}

/// Random data of many shapes, with too few, enough and too many factors: always a fit
#[test]
fn every_number_of_factors() {
    use scirs2_core::random::{rngs::StdRng, Distribution, Normal, SeedableRng};
    let mut rng = StdRng::seed_from_u64(5);
    let normal = Normal::new(0.0, 1.0).expect("normal");
    for (n, p, k) in [
        (12, 9, 2),
        (40, 5, 1),
        (60, 12, 3),
        (300, 8, 4),
        (25, 30, 2),
    ] {
        let scores = Array2::from_shape_fn((n, k), |_| normal.sample(&mut rng));
        let loadings = Array2::from_shape_fn((k, p), |_| normal.sample(&mut rng));
        let noise = Array2::from_shape_fn((n, p), |(_, j)| {
            (0.1 + 0.1 * j as f64) * normal.sample(&mut rng)
        });
        let data = scores.dot(&loadings) + noise;
        let mut last = f64::NEG_INFINITY;
        for factors in 1..p.min(n - 1) {
            let r = FactorAnalysis::new(factors)
                .expect("model")
                .fit(data.view())
                .unwrap_or_else(|e| panic!("{n} x {p}, {factors} factors: {e}"));
            // a model with one more factor contains the smaller one (up to another maximum)
            assert!(
                r.log_likelihood > last - 1.0,
                "{n} x {p}, {factors} factors: {} after {last}",
                r.log_likelihood
            );
            last = last.max(r.log_likelihood);
        }
    }
}
