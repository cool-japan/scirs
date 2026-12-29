//! Tests for lines, confidence limits and coherence with Slepian tapers. The judges are the
//! distributions that the statistics must have, and signals that are known

use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_signal::multitaper as mt;
use scirs2_signal::parametric_advanced_enhanced::{
    multitaper_parametric_estimation, MultitaperParametricConfig,
};
use std::f64::consts::PI;

const N: usize = 256;
const K: usize = 7;

/// Normally distributed numbers (Box-Muller) from a linear congruential generator
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005);
        self.0 = self.0.wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (2.0 * PI * self.uniform()).cos()
    }

    fn vector(&mut self, n: usize, size: f64) -> Vec<f64> {
        (0..n).map(|_| size * self.next()).collect()
    }
}

/// Transforms of the tapered signal at every eighth bin: their bands do not overlap
fn eigenspectra(x: &[f64], tapers: &Array2<f64>) -> Array2<Complex64> {
    Array2::from_shape_fn((K, 15), |(k, j)| {
        let step = -2.0 * PI * (8 * (j + 1)) as f64 / N as f64;
        let terms = x.iter().zip(tapers.row(k)).enumerate();
        terms
            .map(|(i, (x, v))| Complex64::from_polar(x * v, step * i as f64))
            .sum()
    })
}

fn slepian() -> (Array2<f64>, Array1<f64>) {
    let (tapers, ratios) = mt::dpss_enhanced(N, 4.0, K, true).expect("tapers");
    (tapers, ratios.expect("ratios"))
}

#[test]
fn false_alarms_are_as_rare_as_promised() {
    let (tapers, ratios) = slepian();
    let mut noise = Noise(3);
    let (runs, mut alarms) = (400, [0.0; 2]);
    let (mut below_half, mut count) = (0.0, 0.0);
    for _ in 0..runs {
        let y = eigenspectra(&noise.vector(N, 1e-7), &tapers);
        let powers = y.mapv(|z| z.norm_sqr());
        let (_, _, found) = mt::multitaper_ftest_complex(&y, &tapers, &ratios, Some(0.05)).unwrap();
        alarms[0] += found.iter().filter(|f| **f).count() as f64;
        let (_, p, found) = mt::multitaper_ftest(&powers, &ratios, Some(0.05)).unwrap();
        alarms[1] += found.iter().filter(|f| **f).count() as f64;
        below_half += p.iter().filter(|p| **p < 0.5).count() as f64;
        count += p.len() as f64;
    }
    // 6000 independent tests: the standard deviation of these shares is 0.003 and 0.007
    for share in alarms.map(|a| a / count) {
        assert!((share - 0.05).abs() < 0.012, "{share}");
    }
    assert!(
        (below_half / count - 0.5).abs() < 0.03,
        "{}",
        below_half / count
    );
}

#[test]
fn lines_are_found_with_their_amplitude() {
    let (tapers, ratios) = slepian();
    let mut noise = Noise(5);
    let phase = 0.7;
    // Bin 5 of the test spectra is bin 48
    let angle = |i: usize| 2.0 * PI * 48.0 * i as f64 / N as f64 + phase;
    let mut x: Vec<f64> = (0..N).map(|i| 3.0 * angle(i).cos()).collect();
    let (_, clean, _) =
        mt::multitaper_ftest_complex(&eigenspectra(&x, &tapers), &tapers, &ratios, None).unwrap();
    let expected = Complex64::from_polar(1.5, phase);
    // Leakage from the negative frequency is all that is left
    assert!((clean[5] - expected).norm() < 1e-4, "{}", clean[5]);

    x.iter_mut().for_each(|x| *x += noise.next());
    let y = eigenspectra(&x, &tapers);
    let (f, amplitude, _) = mt::multitaper_ftest_complex(&y, &tapers, &ratios, Some(1e-4)).unwrap();
    assert!((amplitude[5] - expected).norm() < 0.2, "{}", amplitude[5]);
    let (g, p, _) = mt::multitaper_ftest(&y.mapv(|z| z.norm_sqr()), &ratios, None).unwrap();
    for j in 0..15 {
        assert_eq!(f[j] > 50.0, j == 5, "{j}: {}", f[j]);
        assert_eq!(p[j] < 1e-4, j == 5, "{j}: {} {}", g[j], p[j]);
    }
}

#[test]
fn harmonic_series_are_found() {
    let (tapers, ratios) = slepian();
    let mut noise = Noise(11);
    let wave = |i: usize, bin: f64| (2.0 * PI * bin * i as f64 / N as f64).sin();
    let sum = |i: usize| wave(i, 32.0) + wave(i, 64.0) + wave(i, 96.0);
    let x: Vec<f64> = (0..N).map(|i| sum(i) + 0.5 * noise.next()).collect();
    let powers = eigenspectra(&x, &tapers).mapv(|z| z.norm_sqr());
    let frequencies: Vec<f64> = (1..=15).map(|j| 8.0 * j as f64).collect();
    let find = |range| mt::harmonic_ftest(&powers, &ratios, &frequencies, range, 3, None).unwrap();
    let (fundamental, values, p) = find((8.0, 45.0));
    assert_eq!(fundamental, Some(32.0));
    assert_eq!(values.len(), 3);
    assert!(p < 1e-6, "{p}");
    // No frequency lies in this range
    assert_eq!(find((500.0, 600.0)).0, None);
}

#[test]
fn limits_contain_the_true_spectrum() {
    let (tapers, ratios) = slepian();
    let mut noise = Noise(17);
    let (mut inside, mut count) = (0.0, 0.0);
    for _ in 0..200 {
        let powers = eigenspectra(&noise.vector(N, 2.0), &tapers).mapv(|z| z.norm_sqr());
        let (_, low, high, _) =
            mt::jackknife_confidence_intervals(&powers, &ratios, Some(0.9), None).unwrap();
        inside += low
            .iter()
            .zip(&high)
            .filter(|(l, h)| **l < 4.0 && 4.0 < **h)
            .count() as f64;
        count += low.len() as f64;

        // The scale of the weights has no meaning
        let ones = Array2::from_elem(powers.dim(), 1.0);
        let one = mt::weighted_jackknife(&powers, &ones, Some(0.9)).unwrap();
        let seven = mt::weighted_jackknife(&powers, &(&ones * 7.0), Some(0.9)).unwrap();
        for (a, b) in [(&one.0, &seven.0), (&one.1, &seven.1), (&one.2, &seven.2)] {
            assert!(a.iter().zip(b).all(|(a, b)| (a / b - 1.0).abs() < 1e-10));
        }
    }
    let share = inside / count;
    assert!((share - 0.9).abs() < 0.05, "{share}");
}

#[test]
fn coherence_tells_related_from_unrelated_signals() {
    let mut noise = Noise(23);
    for n in [100, 128, 243] {
        let (mut unrelated, mut count) = (0.0, 0.0);
        for _ in 0..40 {
            let (x, y) = (noise.vector(n, 1.0), noise.vector(n, 1.0));
            let (_, c) = mt::coherence(&x, &y, None, None, None, None, None).expect("coherence");
            unrelated += c.iter().sum::<f64>();
            count += c.len() as f64;
        }
        // The expected value of 7 independent estimates is 1/7, near 0 and Nyquist more
        let mean = unrelated / count;
        assert!((mean - 1.0 / 7.0).abs() < 0.04, "{n}: {mean}");
        let x = noise.vector(n, 1.0);
        let y: Vec<f64> = x.iter().map(|x| -3.0 * x + 1e-3 * noise.next()).collect();
        let (_, c) = mt::coherence(&x, &y, None, None, None, None, None).expect("coherence");
        assert!(c.iter().all(|c| *c > 0.999), "{c:?}");
    }
    let short = [1.0; 64];
    assert!(mt::coherence(&short, &short, None, None, None, Some(32), None).is_err());
}

#[test]
fn a_filter_that_does_nothing_returns_the_signal() {
    let x = Noise(29).vector(200, 1.0);
    let y = mt::multitaper_filtfilt(&[1.0], &[1.0], &x, None, None, None).expect("filter");
    assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-12));
}

#[test]
fn parametric_spectrum_of_white_noise_has_its_power() {
    let x = Noise(31).vector(2048, 3.0);
    let config = MultitaperParametricConfig {
        ar_order: 2,
        ..Default::default()
    };
    let result = multitaper_parametric_estimation(&x, &config).expect("estimate");
    let psd = &result.combined_spectrum.psd;
    let mean = psd.sum() / psd.len() as f64;
    assert!((mean / 9.0 - 1.0).abs() < 0.1, "{mean}");
}
