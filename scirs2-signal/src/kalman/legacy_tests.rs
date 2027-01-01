use super::*;
use crate::prediction_error::tests::noise;

fn squares<'a>(x: impl IntoIterator<Item = &'a f64>) -> f64 {
    x.into_iter().map(|x| x * x).sum()
}

fn model() -> (Array2<f64>, Array2<f64>, KalmanConfig) {
    let matrix = |rows, values: Vec<f64>| {
        let columns = values.len() / rows;
        Array2::from_shape_vec((rows, columns), values).expect("shape")
    };
    let config = KalmanConfig {
        initial_p: Some(matrix(2, vec![2.0, 0.3, 0.3, 1.0])),
        q: Some(matrix(2, vec![1e-3, 2e-3, 2e-3, 0.02])),
        r: Some(matrix(1, vec![0.4])),
        ..KalmanConfig::default()
    };
    (
        matrix(2, vec![1.0, 1.0, -0.1, 0.95]),
        matrix(1, vec![1.0, 0.5]),
        config,
    )
}

/// The smoothed states are the least squares solution for the whole sequence:
/// NumPy, `lstsq` of all whitened equations of the model
#[test]
fn smoother_is_the_least_squares_solution() {
    let (f, h, config) = model();
    let signal = Array1::from(noise(12, 3)) * 4.0 + 1.0;
    let found = kalman_smooth(&signal, &f, &h, &config).expect("smoother");
    for (found, expected) in found.iter().zip(SMOOTH) {
        assert!((found - expected).abs() < 1e-11, "{found} {expected}");
    }
}

const SMOOTH: [f64; 12] = [
    -0.1976414321228716,
    0.11128863566775256,
    0.40316522500655116,
    0.6166331972528651,
    0.7414079994160732,
    0.7985057658931423,
    0.8002581559172369,
    0.7677527133876499,
    0.6870778912082218,
    0.5331166668216875,
    0.2898089822945651,
    -0.017647705406925757,
];

#[test]
fn ensemble_has_the_noise_of_the_configuration() {
    let (f, h, config) = model();
    let n = 20;
    let signal = Array1::from(noise(n, 3)) * 4.0 + 1.0;
    let initial = Array1::from(vec![1.0, -1.0]);
    let exact = filter_with_covariances(&signal, &f, &h, Some(initial.clone()), &config);
    let exact = exact.expect("filter");
    let measured = signal.clone().insert_axis(Axis(1));
    let found = ensemble_kalman_filter(
        &measured,
        |x| f.dot(x),
        |x| h.dot(x),
        initial,
        8000,
        &config,
    )
    .expect("ensemble");
    for i in 0..n {
        for j in 0..2 {
            let deviation = exact.covariances[i][[j, j]].sqrt();
            let error = (found[[i, j]] - exact.states[[i, j]]) / deviation;
            assert!(error.abs() < 0.15, "{i} {j} {error}");
        }
    }
}

#[test]
fn noise_is_removed() {
    let n = 400;
    let clean = Array1::from_shape_fn(n, |i| (i as f64 / 20.0).sin());
    let noisy = &clean + &Array1::from(noise(n, 7));
    let before = squares(&(&noisy - &clean));
    let found = kalman_denoise_1d(&noisy, Some(1e-5), Some(1.0 / 12.0)).expect("Kalman");
    let ratio = squares(&(&found - &clean)) / before;
    assert!(ratio < 0.15, "{ratio}");

    let clean = Array2::from_shape_fn((40, 50), |(i, j)| {
        2.0 + (i as f64 / 9.0).sin() * (j as f64 / 12.0).cos()
    });
    let disturbance = Array2::from_shape_vec((40, 50), noise(2000, 5)).expect("shape");
    let noisy = &clean + &disturbance;
    let found = kalman_denoise_2d(&noisy, Some(1e-4), Some(1.0 / 12.0)).expect("Kalman");
    let ratio = squares(&(&found - &clean)) / squares(&disturbance);
    assert!(ratio < 0.1, "{ratio}");

    let stack = Array3::from_shape_vec((40, 50, 3), noise(6000, 11)).expect("shape");
    let clean = Array3::from_shape_fn((40, 50, 3), |(i, j, c)| (c + 1) as f64 * clean[[i, j]]);
    let noisy = &clean + &stack;
    let ratio = |joint| {
        let found = kalman_denoise_color(&noisy, Some(1e-4), Some(1.0 / 12.0), joint);
        squares(&(&found.expect("Kalman") - &clean)) / squares(&stack)
    };
    let (each, joint) = (ratio(false), ratio(true));
    assert!(each < 0.4 && joint < 0.5 * each, "{each} {joint}");
}

/// A random walk with known variances
#[test]
fn parameters_and_adaptation() {
    let n = 20000;
    let mut level = 0.0;
    let clean: Array1<f64> = noise(n, 5)
        .into_iter()
        .map(|step| {
            level += 0.5 * step;
            level
        })
        .collect();
    let disturbance = Array1::from(noise(n, 9));
    let noisy = &clean + &disturbance;
    let (q, r) = estimate_noise_parameters(&noisy, 200).expect("estimate");
    assert!(
        (48.0 * q - 1.0).abs() < 0.15 && (12.0 * r - 1.0).abs() < 0.1,
        "{q} {r}"
    );

    let ratio = |x: Array1<f64>| squares(&(x - &clean)) / squares(&disturbance);
    let eye = Array2::<f64>::eye(1);
    let config = KalmanConfig {
        q: Some(&eye / 48.0),
        r: Some(&eye / 12.0),
        ..KalmanConfig::default()
    };
    let best = kalman_filter(&noisy, &eye, &eye, None, &config).expect("filter");
    let best = ratio(best.column(0).to_owned());
    let adaptive = ratio(adaptive_kalman_filter(&noisy, 100, 0.02).expect("filter"));
    assert!(adaptive < 1.2 * best, "{adaptive} {best}");
}

#[test]
fn outliers_are_limited_but_not_steps() {
    let n = 300;
    let clean = Array1::from_shape_fn(n, |i| if i < 150 { 1.0 } else { 3.0 });
    let mut noisy = &clean + &Array1::from(noise(n, 5)) * 0.3;
    noisy[60] = 40.0;
    let found = robust_kalman_filter(&noisy, 4.0).expect("filter");
    assert!((found[60] - 1.0).abs() < 0.1 && (found[61] - 1.0).abs() < 0.1);
    assert!((found[n - 1] - 3.0).abs() < 0.2, "{}", found[n - 1]);
}
