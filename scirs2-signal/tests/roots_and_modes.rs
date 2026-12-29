//! Roots of polynomials (zeros and poles) and what is computed from eigenvalues, against NumPy's
//! `roots` and against signals whose frequencies, dampings and directions are known.

use scirs2_core::ndarray::{array, Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_signal::beamforming::{MUSICEstimator, RootMUSIC, TlsESPRIT, ESPRIT};
use scirs2_signal::filter::application::minimum_phase;
use scirs2_signal::filter::parallel::parallel_minimum_phase;
use scirs2_signal::filter::transform::tf_to_zpk;
use scirs2_signal::filter_banks::{IirStabilizer, StabilizationMethod};
use scirs2_signal::lti::{LtiSystem, StateSpace, TransferFunction};
use scirs2_signal::modal_analysis::{era, ssi_cov, ERAConfig, IbrahimTimeDomain, OmaConfig};
use scirs2_signal::parametric::arma_spectrum_enhanced;
use std::f64::consts::PI;

fn assert_roots(mut found: Vec<Complex64>, expected: &[(f64, f64)], tolerance: f64) {
    found.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for (z, (re, im)) in found.iter().zip(expected) {
        let error = (z - Complex64::new(*re, *im)).norm();
        assert!(error < tolerance, "{z} instead of {re} {im:+}i");
    }
}

const SIXTH: [f64; 7] = [1.0, -3.2, 5.1, -2.7, 0.4, 1.9, -0.6];
const SIXTH_ROOTS: [(f64, f64); 6] = [
    (-0.606546162091239, 0.0),
    (0.31767219617198056, 0.0),
    (0.4032730810456193, -0.9091635173442854),
    (0.4032730810456193, 0.9091635173442854),
    (1.3411639019140102, -1.1615413999972506),
    (1.3411639019140102, 1.1615413999972506),
];

#[test]
fn zeros_and_poles() {
    let (zeros, poles, gain) = tf_to_zpk(&[1.0, -3.0, 3.0, -1.0], &SIXTH).expect("zpk");
    assert_eq!(gain, 1.0);
    assert_roots(poles, &SIXTH_ROOTS, 1e-13);
    // A triple zero is only known to the third root of the precision.
    assert_roots(zeros, &[(1.0, 0.0); 3], 3e-5);
    // Small coefficients are not zeros: the numerator of a narrow filter
    let (zeros, _, gain) = tf_to_zpk(&[1e-12, 2e-12, 1e-12], &[1.0, -0.5]).expect("zpk");
    assert_roots(zeros, &[(-1.0, 0.0), (-1.0, 0.0)], 1e-7);
    assert_eq!(gain, 1e-12);

    let system = TransferFunction::new(vec![1.0], SIXTH.to_vec(), Some(true)).expect("system");
    assert_roots(system.to_zpk().expect("zpk").poles, &SIXTH_ROOTS, 1e-13);
    // (z - 0.5) (z - 0.6) (z - 0.7) is stable, (z - 0.5) (z - 0.6) (z - 1.2) is not.
    for (a, stable) in [([1.8, -1.07, 0.21], true), ([2.3, -1.62, 0.36], false)] {
        let a = vec![a[0], a[1], a[2], 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (b, c) = (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]);
        let system = StateSpace::new(a, b, c, vec![0.0], Some(true)).expect("system");
        assert_eq!(system.is_stable().expect("stability"), stable);
    }
}

fn amplitude(c: &[f64], angle: f64) -> f64 {
    let z = Complex64::from_polar(1.0, -angle);
    let value: Complex64 = c
        .iter()
        .rev()
        .fold(Complex64::new(0.0, 0.0), |s, c| s * z + c);
    value.norm()
}

#[test]
fn minimum_phase_keeps_the_amplitude() {
    let long: Vec<f64> = (0..70).map(|i| (1.3 * i as f64).sin() + 0.2).collect();
    for b in [&[0.0, 1.0, -2.5, 1.0][..], &SIXTH, &long] {
        for result in [
            minimum_phase(b, true).expect("minimum phase"),
            parallel_minimum_phase(b, true, None).expect("minimum phase"),
        ] {
            assert_eq!(result.len(), b.len());
            for angle in [0.0, 0.3, 1.1, 2.0, 3.0] {
                let (found, expected) = (amplitude(&result, angle), amplitude(b, angle));
                assert!((found / expected - 1.0).abs() < 1e-6, "{found} {expected}");
            }
            let (zeros, _, _) = tf_to_zpk(&result, &[1.0]).expect("zeros");
            assert!(zeros.iter().all(|z| z.norm() < 1.0 + 1e-6));
        }
    }
    // Continuous time: s - 1 becomes s + 1.
    let result = minimum_phase(&[2.0, -2.0], false).expect("minimum phase");
    assert_eq!(result, [2.0, 2.0]);
}

#[test]
fn stabilized_filters() {
    let b = array![1.0, 0.5];
    // 2 (z - 1.25) (z - 0.5 - 0.5i) (z - 0.5 + 0.5i)
    let a = array![2.0, -4.5, 3.5, -1.25];
    let radial = StabilizationMethod::RadialProjection;
    let (_, stable) = IirStabilizer::stabilize_filter(&b, &a, radial).expect("filter");
    // 2 (z - 0.99) (z^2 - z + 0.5)
    for (x, y) in stable.iter().zip([2.0, -3.98, 2.98, -0.99]) {
        assert!((x - y).abs() < 1e-13, "{stable}");
    }
    let zeros = StabilizationMethod::ZeroPlacement;
    let (b_new, a_new) = IirStabilizer::stabilize_filter(&b, &a, zeros).expect("filter");
    let (_, poles, _) = tf_to_zpk(&[1.0], &a_new.to_vec()).expect("poles");
    assert!(poles.iter().all(|z| z.norm() < 0.81));
    for angle in [0.0, 0.7, 2.9] {
        let before = amplitude(&b.to_vec(), angle) / amplitude(&a.to_vec(), angle);
        let after = amplitude(&b_new.to_vec(), angle) / amplitude(&a_new.to_vec(), angle);
        assert!((after / before - 1.0).abs() < 1e-12);
    }
}

#[test]
fn poles_of_an_arma_model() {
    // Poles 0.9 exp(+-i pi/4), zero -0.4
    let ar = array![1.0, -1.8 * (PI / 4.0).cos(), 0.81];
    let ma = array![1.0, 0.4];
    let freqs = Array1::linspace(0.0, 0.5, 65);
    let result = arma_spectrum_enhanced(&ar, &ma, 1.0, &freqs, 1.0, None).expect("spectrum");
    let x = 0.9 * (PI / 4.0).cos();
    assert_roots(result.pole_zero_analysis.poles, &[(x, -x), (x, x)], 1e-14);
    assert_roots(result.pole_zero_analysis.zeros, &[(-0.4, 0.0)], 1e-15);
    assert!((result.pole_zero_analysis.stability_margin - 0.1).abs() < 1e-14);
}

/// Two uncorrelated sources at 10 and 25 degrees and noise, as the exact covariance of 8 sensors
#[test]
fn directions_of_two_sources() {
    let m = 8;
    let angles = [10.0_f64.to_radians(), 25.0_f64.to_radians()];
    let vector = |angle: f64, k: usize| {
        let step = scirs2_signal::beamforming::steering_vector_ula(m, angle, 0.5);
        step.expect("steering vector")[k]
    };
    for noise in [0.1, 0.0] {
        let covariance: Vec<Vec<Complex64>> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        let signal: Complex64 = angles
                            .iter()
                            .map(|a| vector(*a, i) * vector(*a, j).conj())
                            .sum();
                        signal + if i == j { noise } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let check = |mut found: Vec<f64>, tolerance: f64, name: &str| {
            found.sort_by(f64::total_cmp);
            assert_eq!(found.len(), 2, "{name}: {found:?}");
            for (x, y) in found.iter().zip(&angles) {
                assert!((x - y).abs() < tolerance, "{name}: {found:?}");
            }
        };
        let esprit = ESPRIT::new(m, 2, 0.5).expect("estimator");
        let result = esprit
            .estimate_from_covariance(&covariance)
            .expect("directions");
        check(result.doa_estimates, 1e-12, "ESPRIT");
        assert!((result.signal_eigenvalues.iter().sum::<f64>() - 16.0 - 2.0 * noise).abs() < 1e-12);
        let tls = TlsESPRIT::new(m, 2, 0.5).expect("estimator");
        let result = tls
            .estimate_from_covariance(&covariance)
            .expect("directions");
        check(result.doa_estimates, 1e-7, "TLS-ESPRIT");
        let root = RootMUSIC::new(m, 2, 0.5).expect("estimator");
        let result = root
            .estimate_from_covariance(&covariance)
            .expect("directions");
        check(result.doa_estimates, 1e-6, "Root-MUSIC");
    }
    let _ = MUSICEstimator::new;
}

const FREQUENCIES: [f64; 2] = [3.0, 7.5];
const DAMPINGS: [f64; 2] = [0.02, 0.01];
const SHAPES: [[f64; 3]; 2] = [[0.5, 0.8, 1.0], [1.0, 0.4, -0.7]];

/// Free vibration of two modes at three sensors, 100 samples per second
fn free_vibration(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((3, n), |(sensor, k)| {
        let time = k as f64 / 100.0;
        (0..2)
            .map(|mode| {
                let omega = 2.0 * PI * FREQUENCIES[mode];
                let damped = omega * (1.0 - DAMPINGS[mode].powi(2)).sqrt();
                let decay = (-DAMPINGS[mode] * omega * time).exp();
                SHAPES[mode][sensor] * decay * (damped * time + 0.3).cos()
            })
            .sum()
    })
}

fn assert_modes(frequencies: &[f64], dampings: &[f64], shapes: &[Vec<f64>], signs: bool) {
    let mut order: Vec<usize> = (0..frequencies.len()).collect();
    order.sort_by(|a, b| frequencies[*a].total_cmp(&frequencies[*b]));
    assert_eq!(order.len(), 2, "{frequencies:?}");
    for (mode, k) in order.into_iter().enumerate() {
        assert!((frequencies[k] - FREQUENCIES[mode]).abs() < 1e-6);
        assert!((dampings[k] - DAMPINGS[mode]).abs() < 1e-6);
        for sensor in 0..3 {
            let largest = usize::from(mode == 0) * 2;
            let found = shapes[k][sensor] / shapes[k][largest];
            let expected = SHAPES[mode][sensor];
            let expected = if signs { expected } else { expected.abs() };
            assert!((found - expected).abs() < 1e-5, "{shapes:?}");
        }
    }
}

#[test]
fn modes_of_a_free_vibration() {
    let data = free_vibration(400);
    let config = ERAConfig {
        fs: 100.0,
        model_order: 4,
        ..ERAConfig::default()
    };
    let result = era(&data, &config).expect("ERA");
    let shapes = &result.mode_shapes;
    assert_modes(
        &result.natural_frequencies,
        &result.damping_ratios,
        shapes,
        true,
    );
    assert!(result.mpc.iter().all(|x| (x - 1.0).abs() < 1e-6));

    let itd = IbrahimTimeDomain {
        fs: 100.0,
        model_order: 4,
        ..IbrahimTimeDomain::default()
    };
    let result = itd.identify(&data).expect("ITD");
    let shapes = &result.mode_shapes;
    assert_modes(
        &result.natural_frequencies,
        &result.damping_ratios,
        shapes,
        false,
    );
}

/// Response of the two modes to noise: SSI has to find the frequencies and the shapes.
#[test]
fn modes_of_a_response_to_noise() {
    let mut state = 12345_u64;
    let mut noise = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let mut modes = [[0.0_f64; 2]; 2];
    let n = 40_000;
    let mut data = Array2::<f64>::zeros((n, 3));
    for k in 0..n {
        for (mode, x) in modes.iter_mut().enumerate() {
            let omega = 2.0 * PI * FREQUENCIES[mode] / 100.0;
            let radius = (-DAMPINGS[mode] * omega).exp();
            let angle = omega * (1.0 - DAMPINGS[mode].powi(2)).sqrt();
            let next = 2.0 * radius * angle.cos() * x[0] - radius * radius * x[1] + noise();
            *x = [next, x[0]];
            for sensor in 0..3 {
                data[[k, sensor]] += SHAPES[mode][sensor] * next;
            }
        }
    }
    let config = OmaConfig {
        n_modes: 2,
        fs: 100.0,
        n_lags: 40,
        ..OmaConfig::default()
    };
    let result = ssi_cov(&data, &config).expect("SSI");
    assert_eq!(result.modes.len(), 2);
    for (mode, found) in result.modes.iter().enumerate() {
        assert!(
            (found.freq / FREQUENCIES[mode] - 1.0).abs() < 0.01,
            "{found:?}"
        );
        let norm = SHAPES[mode].iter().map(|x| x * x).sum::<f64>().sqrt();
        let along: f64 = (0..3).map(|s| SHAPES[mode][s] * found.mode_shape[s]).sum();
        assert!((along.abs() / norm - 1.0).abs() < 0.01, "{found:?}");
    }
}
