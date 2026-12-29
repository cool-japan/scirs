//! Analytic signals of any length, and properties of the time-frequency distributions

use scirs2_core::ndarray::Array1;
use scirs2_signal::hilbert::hilbert;
use scirs2_signal::time_frequency::{self as tf, TfDistribution};
use scirs2_signal::wiener::WienerConfig;
use scirs2_signal::wiener::{psd_wiener_filter, spectral_subtraction, wiener_filter_freq};
use std::f64::consts::PI;

/// Lengths that are no powers of two, and one that is
const LENGTHS: [usize; 5] = [5, 63, 64, 100, 129];

fn tone(n: usize, cycles: f64) -> Vec<f64> {
    let phase = |i: usize| 2.0 * PI * cycles * i as f64 / n as f64;
    (0..n).map(|i| phase(i).cos()).collect()
}

/// Something without symmetry
fn mixture(n: usize) -> Vec<f64> {
    let value = |x: f64| (0.9 * x).sin() + 0.3 * (0.05 * x * x).cos() + 0.1;
    (0..n).map(|i| value(i as f64)).collect()
}

fn same(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}");
    for (i, (f, e)) in found.iter().zip(expected).enumerate() {
        assert!((f - e).abs() <= tolerance, "{what}, {i}: {f}, expected {e}");
    }
}

fn peak(d: &TfDistribution, time: usize) -> f64 {
    let row = &d.data[time * d.n_freq..(time + 1) * d.n_freq];
    let best = (0..row.len()).fold(0, |b, f| if row[f] > row[b] { f } else { b });
    d.freq_axis[best]
}

#[test]
fn hilbert_transform_of_a_cosine_is_a_sine() {
    for n in LENGTHS {
        let analytic = hilbert(&tone(n, 2.0)).expect("hilbert");
        let expected = |i: usize| (4.0 * PI * i as f64 / n as f64).sin();
        let expected: Vec<f64> = (0..n).map(expected).collect();
        let found: Vec<f64> = analytic.iter().map(|c| c.im).collect();
        same(&found, &expected, 1e-12, "imaginary part");
        let amplitudes = tf::instantaneous_amplitude(&tone(n, 2.0)).expect("amplitude");
        same(&amplitudes, &vec![1.0; n], 1e-12, "amplitude");
    }
}

#[test]
fn filters_without_noise_return_the_signal() {
    for n in LENGTHS {
        let x = Array1::from(mixture(n));
        let nothing = Array1::zeros(n / 2 + 1);
        let config = WienerConfig {
            noise_power: Some(0.0),
            regularization: 0.0,
            ..WienerConfig::default()
        };
        let found = [
            wiener_filter_freq(&x, &config).expect("wiener"),
            psd_wiener_filter(&x, None, Some(&nothing)).expect("psd"),
            spectral_subtraction(&x, Some(&nothing), None, None).expect("subtraction"),
        ];
        for y in found {
            same(&y.to_vec(), &x.to_vec(), 1e-12, "without noise");
        }
    }
}

#[test]
fn gain_one_half_halves_signals_of_any_length() {
    for n in LENGTHS {
        let x = Array1::from(mixture(n));
        let half: Vec<f64> = x.iter().map(|v| v / 2.0).collect();
        let psd = Array1::from_elem(n / 2 + 1, 1e-12);
        let y = psd_wiener_filter(&x, Some(&psd), Some(&psd)).expect("psd");
        same(&y.to_vec(), &half, 1e-12, "equal power of signal and noise");
        // Everything is subtracted but the floor of one quarter of the power
        let all = Array1::from_elem(n / 2 + 1, 1e9);
        let y = spectral_subtraction(&x, Some(&all), None, Some(0.25)).expect("subtraction");
        same(&y.to_vec(), &half, 1e-12, "floor");
    }
}

#[test]
fn estimated_noise_is_subtracted() {
    // White noise from a linear congruential generator
    let mut state = 1_u64;
    let noise = Array1::from_shape_fn(2000, |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    });
    let rest = spectral_subtraction(&noise, None, Some(2.0), Some(0.01)).expect("subtraction");
    let power = |x: &Array1<f64>| x.iter().map(|v| v * v).sum::<f64>();
    let ratio = power(&rest) / power(&noise);
    assert!(ratio < 0.5, "{ratio} of the noise is left");
}

#[test]
fn distributions_find_the_frequency_of_an_oscillation() {
    let (n, fs) = (128, 1000.0);
    let x = tone(n, 16.0); // 125 Hz
    let window = tf::hann_window(41);
    let (bins, rate) = (Some(256), Some(fs));
    let found = [
        tf::wigner_ville(&x, bins, rate),
        tf::pseudo_wigner_ville(&x, &window, bins, rate),
        tf::smoothed_pseudo_wigner_ville(&x, &window, &window, bins, rate),
        tf::choi_williams(&x, 1.0, bins, rate),
        tf::cohens_class(&x, tf::kernel_born_jordan, bins, rate),
    ];
    for (i, d) in found.into_iter().enumerate() {
        let d = d.expect("distribution");
        assert_eq!(peak(&d, n / 2), 125.0, "distribution {i}");
    }
}

#[test]
fn kernels_of_cohens_class() {
    for n in [50, 64] {
        let x = mixture(n);
        let wigner = tf::wigner_ville(&x, None, None).expect("wigner");
        let identity = tf::cohens_class(&x, tf::kernel_wigner_ville, None, None).expect("cohen");
        same(&identity.data, &wigner.data, 1e-11, "kernel 1");
        let wide = tf::choi_williams(&x, 1e15, None, None).expect("wide");
        same(&wide.data, &wigner.data, 1e-9, "large sigma");

        // Sums over the frequencies are the instantaneous power
        let amplitudes = tf::instantaneous_amplitude(&x).expect("amplitude");
        let power: Vec<f64> = amplitudes.iter().map(|a| a * a).collect();
        for d in [
            tf::choi_williams(&x, 0.5, None, None).expect("choi"),
            tf::cohens_class(&x, tf::kernel_born_jordan, None, None).expect("born"),
        ] {
            let rows = d.data.chunks(d.n_freq);
            let sums: Vec<f64> = rows
                .map(|r| r.iter().sum::<f64>() / d.n_freq as f64)
                .collect();
            same(&sums, &power, 1e-11, "instantaneous power");
        }
    }
}

#[test]
fn choi_williams_suppresses_the_cross_term() {
    let n = 128;
    let x: Vec<f64> = tone(n, 16.0)
        .iter()
        .zip(tone(n, 40.0))
        .map(|(a, b)| a + b)
        .collect();
    // Bin 2 * 28 * 128 / 128 = 56 lies in the middle of the two oscillations
    let cross = |d: TfDistribution| {
        let values = (48..80).map(|t| d.data[t * d.n_freq + 56].abs());
        values.fold(0.0, f64::max)
    };
    let wigner = cross(tf::wigner_ville(&x, Some(128), None).expect("wigner"));
    let choi = cross(tf::choi_williams(&x, 0.05, Some(128), None).expect("choi"));
    assert!(choi < 0.25 * wigner, "{choi} instead of {wigner}");
}

#[test]
fn reassignment_finds_impulses_and_oscillations() {
    let fs = 100.0;
    let window = tf::hann_window(33);
    let mut impulse = vec![0.0; 128];
    impulse[50] = 1e-9;
    let r = tf::reassigned_spectrogram(&impulse, &window, 4, Some(64), Some(fs)).expect("impulse");
    let mut hits = 0;
    for (i, energy) in r.original.data.iter().enumerate() {
        if *energy > 0.0 {
            hits += 1;
            let time = r.reassigned_times[i];
            assert!((time - 0.5).abs() < 1e-9, "impulse at {time}");
        }
    }
    assert!(hits > 100, "{hits}");

    let x: Vec<f64> = (0..256)
        .map(|i| (2.0 * PI * 0.2113 * i as f64).cos())
        .collect();
    let r = tf::reassigned_spectrogram(&x, &window, 8, Some(64), Some(fs)).expect("tone");
    let largest = r.original.data.iter().fold(0.0_f64, |m, e| m.max(*e));
    for (i, energy) in r.original.data.iter().enumerate() {
        if *energy > 0.05 * largest {
            let frequency = r.reassigned_freqs[i];
            assert!(
                (frequency - 21.13).abs() < 0.02,
                "oscillation at {frequency}"
            );
        }
    }
    let sum = |d: &TfDistribution| d.data.iter().sum::<f64>();
    let ratio = sum(&r.reassigned) / sum(&r.original);
    assert!((ratio - 1.0).abs() < 1e-12, "energy times {ratio}");
}
