//! Scores of generative models against SciPy and scikit-learn
//!
//! The expected Fréchet distances were computed with `scipy.linalg.svdvals` of the product of the
//! centred data, which is exact for singular covariances, and agree with `scipy.linalg.sqrtm`.

use scirs2_core::ndarray::{Array2, Axis};
use scirs2_metrics::domains::generative_ai::GANEvaluationMetrics;
use scirs2_metrics::generative::frechet_distance;

fn data(samples: usize, features: usize, phase: f64, scale: f64) -> Array2<f64> {
    Array2::from_shape_fn((samples, features), |(i, j)| {
        let k = (i * features + j) as f64 + phase;
        let x = (k * k * 0.37 + k).sin();
        x * (1.0 + scale * j as f64 / features as f64) + 0.1 * phase
    })
}

fn moments(x: &Array2<f64>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mean = x.mean_axis(Axis(0)).expect("samples");
    let centred = (x - &mean) / (x.nrows() as f64 - 1.0).sqrt();
    let covariance = centred.t().dot(&centred);
    (
        mean.to_vec(),
        covariance.rows().into_iter().map(|r| r.to_vec()).collect(),
    )
}

fn check(real: usize, generated: usize, features: usize, expected: f64) {
    let a = data(real, features, 0.5, 1.0);
    let b = data(generated, features, 7.25, 0.5);
    let ((mean_a, a), (mean_b, b)) = (moments(&a), moments(&b));
    let found = frechet_distance(&mean_a, &a, &mean_b, &b).expect("distance");
    assert!(
        (found / expected - 1.0).abs() < 1e-9,
        "{real} and {generated} samples of {features} features: {found} instead of {expected}"
    );
}

#[test]
fn frechet_distance_of_regular_covariances() {
    check(9, 12, 2, 2.38288400963135);
    check(60, 50, 16, 10.4608832317509);
    check(200, 150, 64, 40.3980547606636);
    check(400, 500, 200, 122.167125215687);
}

#[test]
fn frechet_distance_of_singular_covariances() {
    check(20, 30, 64, 108.618138926764);
    check(100, 80, 300, 549.095797733627);
}

/// The size of the features of the Inception network; takes a minute without optimization
#[test]
#[ignore = "slow without optimization"]
fn frechet_distance_of_inception_features() {
    check(300, 200, 2048, 2771.92496279751);
    check(3000, 2500, 2048, 1470.63510856625);
}

#[test]
fn covariances_that_are_none() {
    let mean = [0.0, 0.0];
    let good = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
    for bad in [
        vec![vec![1.0, 2.0], vec![2.0, 1.0]],
        vec![vec![1.0, 0.5], vec![0.0, 1.0]],
        vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]],
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
    ] {
        assert!(
            frechet_distance(&mean, &good, &mean, &bad).is_err(),
            "{bad:?}"
        );
    }
    let zero = vec![vec![0.0; 2]; 2];
    let found = frechet_distance(&mean, &good, &mean, &zero).expect("distance");
    assert!((found - 4.0).abs() < 1e-14, "{found}");
}

#[test]
fn scores_of_generated_images() {
    let metrics = GANEvaluationMetrics::<f64>::new();
    let a = data(60, 16, 0.5, 1.0);
    let b = data(50, 16, 7.25, 0.5);
    let fid = metrics.frechet_inception_distance(&a, &b).expect("FID");
    assert!((fid - 10.4608832317509).abs() < 1e-9, "FID {fid}");
    let same = metrics.frechet_inception_distance(&a, &a).expect("FID");
    assert!(same.abs() < 1e-12, "{same}");

    let score = metrics.inception_score(&(&a * 4.0), 3).expect("score");
    assert!(
        (score.mean_score - 3.4401289561476).abs() < 1e-9,
        "{score:?}"
    );
    assert!(
        (score.std_score - 0.181276908593705).abs() < 1e-9,
        "{score:?}"
    );
    assert!(metrics.inception_score(&a, 61).is_err());

    let kid = metrics
        .kernel_inception_distance(&a, &b, 3, None)
        .expect("KID");
    assert!(
        (kid.kid_corrected - 2.7178825733719).abs() < 1e-9,
        "{kid:?}"
    );
}
