//! `fft` and `ifft` without a length transform the whole input, whatever its length is

use scirs2_core::numeric::Complex64;
use scirs2_fft::{fft, ifft, rfft};
use std::f64::consts::PI;

/// The definition, with angles reduced exactly
fn dft(x: &[Complex64]) -> Vec<Complex64> {
    let n = x.len();
    let turn = |k: usize| Complex64::from_polar(1.0, -2.0 * PI * (k % n) as f64 / n as f64);
    (0..n)
        .map(|k| x.iter().enumerate().map(|(j, v)| v * turn(j * k)).sum())
        .collect()
}

fn values(n: usize) -> Vec<Complex64> {
    let value = |i: f64| Complex64::new((1.3 * i).sin() + 0.2, (0.7 * i * i).cos());
    (0..n).map(|i| value(i as f64)).collect()
}

fn close(found: &[Complex64], expected: &[Complex64], what: &str) {
    assert_eq!(found.len(), expected.len(), "length of {what}");
    let size = expected.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
    for (i, (f, e)) in found.iter().zip(expected).enumerate() {
        let error = (f - e).norm();
        assert!(error <= 1e-11 * size, "{what}, {i}: {f}, expected {e}");
    }
}

fn lengths() -> impl Iterator<Item = usize> {
    // Large primes, a square of a prime and products of large primes
    (1..=130).chain([169, 257, 499, 509, 667, 1009, 1021])
}

#[test]
fn transforms_equal_the_definition() {
    for n in lengths() {
        let x = values(n);
        let expected = dft(&x);
        close(
            &fft(&x, None).expect("fft"),
            &expected,
            &format!("fft of {n}"),
        );
        let given = fft(&x, Some(n)).expect("fft");
        close(&given, &expected, &format!("fft of {n} with its length"));

        // ifft(x) = conj(dft(conj(x))) / n
        let conjugated: Vec<_> = x.iter().map(|v| v.conj()).collect();
        let inverse: Vec<_> = dft(&conjugated)
            .iter()
            .map(|v| v.conj() / n as f64)
            .collect();
        close(
            &ifft(&x, None).expect("ifft"),
            &inverse,
            &format!("ifft of {n}"),
        );
    }
}

#[test]
fn round_trips_return_the_input() {
    for n in lengths() {
        let x = values(n);
        let y = ifft(&fft(&x, None).expect("fft"), None).expect("ifft");
        close(&y, &x, &format!("ifft(fft) of {n}"));
        let y = fft(&ifft(&x, None).expect("ifft"), None).expect("fft");
        close(&y, &x, &format!("fft(ifft) of {n}"));
    }
}

#[test]
fn real_transform_is_the_first_half() {
    for n in lengths() {
        let real: Vec<f64> = values(n).iter().map(|v| v.re).collect();
        let whole = fft(&real, None).expect("fft");
        let half = rfft(&real, None).expect("rfft");
        close(&half, &whole[..n / 2 + 1], &format!("rfft of {n}"));
    }
}

#[test]
fn a_given_length_cuts_or_fills_up() {
    for n in [1, 5, 12, 63] {
        for m in [1, 4, 7, 64, 101] {
            let mut x = values(n);
            let found = fft(&x, Some(m)).expect("fft");
            x.resize(m, Complex64::new(0.0, 0.0));
            close(&found, &dft(&x), &format!("{n} values to {m}"));
        }
    }
}
