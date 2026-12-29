//! Cepstra against exact properties: the inverse gives the signal, the minimum phase its definition
use scirs2_signal::cepstral::{
    complex_cepstrum, inverse_complex_cepstrum, min_phase_reconstruction,
};
use std::f64::consts::PI;

fn distance(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Magnitude of the discrete Fourier transform by its definition
fn magnitude(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let part = |k: usize, f: fn(f64) -> f64| -> f64 {
        let angle = |i: usize| 2.0 * PI * ((i * k) % n) as f64 / n as f64;
        x.iter().enumerate().map(|(i, x)| x * f(angle(i))).sum()
    };
    (0..n)
        .map(|k| part(k, f64::cos).hypot(part(k, f64::sin)))
        .collect()
}

#[test]
fn complex_cepstrum_and_its_inverse() {
    for n in [1, 2, 7, 8, 63, 64] {
        for delay in [0, 1, 3] {
            // All zeros are inside of the unit circle
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    if i < delay {
                        0.0
                    } else {
                        (-0.7_f64).powi((i - delay) as i32)
                    }
                })
                .collect();
            if delay >= n {
                continue;
            }
            let (cepstrum, phase) = complex_cepstrum(&x).expect("cepstrum");
            let h = n / 2;
            let slope = (phase[h] - phase[0]) * n as f64 / (2.0 * PI * h.max(1) as f64);
            let slope = slope.round() as isize;
            let y = inverse_complex_cepstrum(&cepstrum, slope).expect("inverse");
            assert!(
                distance(&x, &y) < 1e-12,
                "{n} {delay}: {:.1e}",
                distance(&x, &y)
            );
            if n > 60 {
                // 1 / (1 + 0.7 / z) has the cepstrum (-0.7)^k / k
                assert_eq!(slope, -(delay as isize));
                assert!((cepstrum[1] + 0.7).abs() < 1e-8, "{}", cepstrum[1]);
                assert!((cepstrum[2] - 0.245).abs() < 1e-8, "{}", cepstrum[2]);
            }
        }
    }
}

#[test]
fn minimum_phase() {
    for n in [63, 64, 101] {
        // Zeros at -0.5 and 0.3: this filter has the minimum phase itself
        let mut x = vec![0.0; n];
        x[..3].copy_from_slice(&[1.0, 0.2, -0.15]);
        // Exchanged coefficients have the same magnitude, but the zeros outside
        let mut reversed = vec![0.0; n];
        reversed[..3].copy_from_slice(&[-0.15, 0.2, 1.0]);
        for signal in [&x, &reversed] {
            // Zeros at 0.5 leave 0.5^(n / 2) of the cepstrum folded back
            let y = min_phase_reconstruction(&magnitude(signal)).expect("minimum phase");
            assert!(distance(&x, &y) < 1e-9, "{n}: {:.1e}", distance(&x, &y));
        }
    }
}

/// The magnitude is kept exactly, whatever it is
#[test]
fn magnitude_of_the_minimum_phase() {
    for n in [2, 3, 7, 8, 21] {
        let wanted: Vec<f64> = (0..n)
            .map(|k: usize| 1.5 + (1.7 * k.min(n - k) as f64).sin())
            .collect();
        let y = min_phase_reconstruction(&wanted).expect("minimum phase");
        assert!(distance(&magnitude(&y), &wanted) < 1e-12, "{n}");
    }
}
