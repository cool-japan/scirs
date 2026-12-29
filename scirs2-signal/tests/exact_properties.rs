//! Properties of filters, spectra, windows, splines and resampling that need no reference program

use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Complex64;
use scirs2_signal as signal;
use scirs2_signal::filter::{self, iir, FilterType};
use scirs2_signal::spline::{bspline_basis, bspline_coefficients, bspline_evaluate, SplineOrder};
use std::f64::consts::PI;

const ORDERS: [SplineOrder; 6] = [
    SplineOrder::Constant,
    SplineOrder::Linear,
    SplineOrder::Quadratic,
    SplineOrder::Cubic,
    SplineOrder::Quartic,
    SplineOrder::Quintic,
];

/// Gain of a digital filter at a frequency in units of the Nyquist frequency
fn gain((b, a): &(Vec<f64>, Vec<f64>), frequency: f64) -> f64 {
    let at = |c: &[f64]| -> Complex64 {
        let terms = c.iter().enumerate();
        terms
            .map(|(k, c)| Complex64::from_polar(*c, -PI * frequency * k as f64))
            .sum()
    };
    (at(b) / at(a)).norm()
}

fn grid(from: f64, to: f64) -> impl Iterator<Item = f64> {
    (0..=400).map(move |i| from + (to - from) * i as f64 / 400.0)
}

fn close(value: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{what}: {value}, expected {expected}"
    );
}

#[test]
fn gains_of_the_filter_families() {
    let (ripple, attenuation) = (10f64.powf(-0.05), 0.01);
    for order in 1..=6 {
        // Largest gain 1; at the edges -3 dB (Butterworth), the ripple (Chebyshev 1, elliptic) or
        // the attenuation (Chebyshev 2)
        let edge = [0.5f64.sqrt(), ripple, attenuation, ripple];
        for kind in [FilterType::Lowpass, FilterType::Highpass] {
            let designs = [
                filter::butter(order, 0.3, kind),
                filter::cheby1(order, 1.0, 0.3, kind),
                filter::cheby2(order, 40.0, 0.3, kind),
                filter::ellip(order, 1.0, 40.0, 0.3, kind),
            ];
            for (i, design) in designs.into_iter().enumerate() {
                let what = format!("{kind:?}, order {order}, family {i}");
                let design = design.expect("design");
                close(gain(&design, 0.3), edge[i], 1e-9, &what);
                let largest = grid(0.0, 1.0).fold(0.0f64, |m, f| m.max(gain(&design, f)));
                close(largest, 1.0, 1e-3, &what);
            }
        }
        for kind in [FilterType::Bandpass, FilterType::Bandstop] {
            let designs = [
                iir::butter_bandpass_bandstop(order, 0.2, 0.5, kind),
                iir::cheby1_bandpass_bandstop(order, 1.0, 0.2, 0.5, kind),
                iir::cheby2_bandpass_bandstop(order, 40.0, 0.2, 0.5, kind),
                iir::ellip_bandpass_bandstop(order, 1.0, 40.0, 0.2, 0.5, kind),
            ];
            for (i, design) in designs.into_iter().enumerate() {
                let what = format!("{kind:?}, order {order}, family {i}");
                let design = design.expect("design");
                close(gain(&design, 0.2), edge[i], 1e-7, &what);
                close(gain(&design, 0.5), edge[i], 1e-7, &what);
                // A band pass of low order has a narrow peak
                let fine = (0..=8000).map(|i| i as f64 / 8000.0);
                let largest = fine.fold(0.0f64, |m, f| m.max(gain(&design, f)));
                close(largest, 1.0, 1e-3, &what);
            }
        }
    }
}

#[test]
fn windowed_filters_have_gain_one() {
    for taps in [5, 21, 33] {
        for window in ["hamming", "hann", "blackman"] {
            let low = filter::firwin(taps, 0.3, window, true).expect("low pass");
            close(low.iter().sum(), 1.0, 1e-14, "gain at 0");
            let high = filter::firwin(taps, 0.3, window, false).expect("high pass");
            close(gain(&(high, vec![1.0]), 1.0), 1.0, 1e-14, "gain at Nyquist");
        }
    }
    // A filter of even length and type II is zero at the Nyquist frequency
    assert!(filter::firwin(20, 0.3, "hamming", false).is_err());
}

#[test]
fn equal_ripples() {
    let (bands, desired) = ([0.0, 0.3, 0.5, 1.0], [1.0, 1.0, 0.0, 0.0]);
    let taps = filter::remez(21, &bands, &desired, None, None, None).expect("low pass");
    let error = |f: f64| gain(&(taps.clone(), vec![1.0]), f) - if f < 0.4 { 1.0 } else { 0.0 };
    let pass = grid(0.0, 0.3).fold(0.0f64, |m, f| m.max(error(f).abs()));
    let stop = grid(0.5, 1.0).fold(0.0f64, |m, f| m.max(error(f).abs()));
    assert!((pass / stop - 1.0).abs() < 0.01, "{pass} and {stop}");
    close(pass, 0.01146, 3e-5, "ripple found by SciPy");
}

/// Several bands: the largest weighted error in each band that SciPy's `remez` finds
/// (`maxiter=400, grid_density=32`)
#[test]
#[allow(clippy::type_complexity)]
fn equal_ripples_in_many_bands() {
    let cases: [(usize, &[f64], &[f64], &[f64], f64); 14] = [
        (
            121,
            &[0.0, 0.1, 0.15, 0.25, 0.3, 0.4, 0.45, 0.55, 0.6, 1.0],
            &[1.0, 0.0, 1.0, 0.0, 0.5],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            1.520195e-03,
        ),
        (
            21,
            &[0.0, 0.113, 0.247, 0.469, 0.901, 1.0],
            &[0.5, 0.0, 0.5],
            &[1.0, 1.0, 1.0],
            1.267075e-02,
        ),
        (
            151,
            &[
                0.0, 0.049, 0.135, 0.219, 0.292, 0.646, 0.712, 0.842, 0.952, 1.0,
            ],
            &[1.0, 0.0, 0.0, 0.5, 0.0],
            &[10.0, 1.0, 1.0, 1.0, 1.0],
            1.956235e-05,
        ),
        (
            21,
            &[0.0, 0.385, 0.542, 1.0],
            &[0.0, 1.0],
            &[1.0, 1.0],
            2.013875e-02,
        ),
        (
            101,
            &[
                0.0, 0.308, 0.377, 0.449, 0.487, 0.571, 0.625, 0.726, 0.913, 1.0,
            ],
            &[0.0, 0.5, 0.0, 0.0, 1.0],
            &[10.0, 1.0, 5.0, 10.0, 5.0],
            9.505225e-03,
        ),
        (
            45,
            &[0.0, 0.472, 0.537, 0.697, 0.799, 1.0],
            &[0.5, 0.5, 0.0],
            &[5.0, 1.0, 10.0],
            1.112869e-02,
        ),
        (
            64,
            &[0.0, 0.201, 0.277, 0.357, 0.562, 1.0],
            &[0.0, 1.0, 0.0],
            &[1.0, 1.0, 10.0],
            3.195518e-03,
        ),
        (
            30,
            &[0.0, 0.183, 0.323, 0.441, 0.575, 0.77, 0.894, 1.0],
            &[0.5, 0.5, 0.5, 0.0],
            &[5.0, 1.0, 1.0, 1.0],
            7.804563e-03,
        ),
        (
            101,
            &[0.0, 0.374, 0.459, 0.681, 0.743, 1.0],
            &[0.0, 0.0, 1.0],
            &[10.0, 10.0, 1.0],
            4.076577e-03,
        ),
        (
            21,
            &[0.0, 0.185, 0.429, 1.0],
            &[1.0, 0.0],
            &[5.0, 5.0],
            2.697042e-02,
        ),
        (
            45,
            &[0.0, 0.134, 0.263, 0.545, 0.731, 1.0],
            &[1.0, 0.5, 0.5],
            &[1.0, 1.0, 1.0],
            8.797883e-04,
        ),
        (
            21,
            &[0.0, 0.558, 0.692, 0.777, 0.884, 1.0],
            &[1.0, 1.0, 0.0],
            &[1.0, 5.0, 5.0],
            2.347153e-01,
        ),
        (
            81,
            &[0.0, 0.15, 0.315, 0.458, 0.612, 1.0],
            &[0.0, 0.5, 1.0],
            &[10.0, 10.0, 1.0],
            6.842608e-06,
        ),
        (
            121,
            &[0.0, 0.251, 0.314, 0.552, 0.617, 1.0],
            &[0.0, 1.0, 1.0],
            &[5.0, 5.0, 10.0],
            2.248937e-03,
        ),
    ];
    for (count, bands, gains, weights, expected) in cases {
        let desired: Vec<f64> = gains.iter().flat_map(|&g| [g, g]).collect();
        let taps = filter::remez(count, bands, &desired, Some(weights), Some(100), Some(32))
            .unwrap_or_else(|error| panic!("{count} taps, {bands:?}: {error}"));
        let taps = (taps, vec![1.0]);
        let mut largest = 0.0f64;
        for (band, (wanted, weight)) in gains.iter().zip(weights).enumerate() {
            for f in grid(bands[2 * band], bands[2 * band + 1]) {
                largest = largest.max(weight * (gain(&taps, f) - wanted).abs());
            }
        }
        assert!(
            (largest / expected - 1.0).abs() < 0.03,
            "{count} taps, {bands:?}: {largest:e} for {expected:e}"
        );
    }
}

#[test]
fn special_filters() {
    let (frequency, quality) = (0.3, 5.0);
    let notch = filter::notch_filter(frequency, quality).expect("notch");
    close(gain(&notch, frequency), 0.0, 1e-13, "notch");
    close(gain(&notch, 0.0), 1.0, 1e-13, "notch at 0");
    close(gain(&notch, 1.0), 1.0, 1e-13, "notch at Nyquist");
    // The band at -3 dB has the width f0 / Q
    let edge = |mut inside: f64, mut outside: f64| {
        for _ in 0..60 {
            let middle = 0.5 * (inside + outside);
            if gain(&notch, middle) < 0.5f64.sqrt() {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        inside
    };
    close(
        edge(frequency, 0.6) - edge(frequency, 0.05),
        frequency / quality,
        1e-10,
        "width",
    );
    let allpass = filter::allpass_filter(0.2, 0.9).expect("allpass");
    for f in grid(0.0, 1.0) {
        close(gain(&allpass, f), 1.0, 1e-9, "allpass");
    }
    // The derivative of a slow sine
    let taps = filter::differentiator_filter(41).expect("differentiator");
    let x: Vec<f64> = (0..200).map(|i| (0.3 * i as f64).sin()).collect();
    let y = filter::lfilter(&taps, &[1.0], &x).expect("filter");
    for (i, value) in y.iter().enumerate().skip(60) {
        let expected = 0.3 * (0.3 * (i as f64 - 20.0)).cos();
        close(*value, expected, 0.02, "derivative");
    }
}

#[test]
fn savitzky_golay_reproduces_polynomials() {
    let p = |t: f64| 2.0 - t + 0.3 * t * t - 0.01 * t.powi(3);
    let slope = |t: f64| -1.0 + 0.6 * t - 0.03 * t * t;
    let x: Vec<f64> = (0..40).map(|i| p(0.5 * i as f64)).collect();
    for window in [5, 7, 11, 21] {
        let interp = Some("interp");
        let same = signal::savgol_filter(&x, window, 3, None, None, interp, None).expect("fit");
        let first = signal::savgol_filter(&x, window, 3, Some(1), Some(0.5), interp, None);
        let first = first.expect("slope");
        for i in 0..40 {
            close(same[i], x[i], 1e-10, "value");
            close(first[i], slope(0.5 * i as f64), 1e-10, "slope");
        }
    }
}

#[test]
fn spectra_contain_the_power_of_the_signal() {
    let x: Vec<f64> = (0..63).map(|i| ((i * i) % 17) as f64 - 6.0).collect();
    let fs = 8.0;
    let mean_square = x.iter().map(|x| x * x).sum::<f64>() / 63.0;
    let (f, p) = signal::periodogram(&x, Some(fs), Some("boxcar"), None, Some("none"), None)
        .expect("periodogram");
    close(
        p.iter().sum::<f64>() * (f[1] - f[0]),
        mean_square,
        1e-11,
        "Parseval",
    );
    // A sine of amplitude a has the power a^2 / 2 in the spectrum
    let sine: Vec<f64> = (0..64).map(|i| 3.0 * (PI * i as f64 / 4.0).sin()).collect();
    let (_, p) = signal::welch(
        &sine,
        Some(fs),
        Some("boxcar"),
        Some(16),
        Some(8),
        None,
        Some("none"),
        Some("spectrum"),
    )
    .expect("welch");
    close(p[2], 4.5, 1e-12, "power of the sine");
}

#[test]
fn splines_are_a_partition_of_one_and_interpolate() {
    let x: Vec<f64> = (0..20).map(|i| ((i * 7) % 13) as f64 * 0.3 - 1.0).collect();
    let nodes: Vec<f64> = (0..20).map(f64::from).collect();
    for order in ORDERS {
        for t in [0.0, 0.2, 0.5, 0.9] {
            let shifted: Vec<f64> = (0..=order.as_int()).map(|k| k as f64 + t).collect();
            let values = bspline_basis(&shifted, order).expect("basis");
            close(values.iter().sum(), 1.0, 1e-14, "partition of unity");
            assert!(values.iter().all(|v| *v >= 0.0), "{order:?}: {values:?}");
        }
        let coefficients = bspline_coefficients(&x, order).expect("coefficients");
        let values = bspline_evaluate(&coefficients, &nodes, order).expect("values");
        for (value, x) in values.iter().zip(&x) {
            close(*value, *x, 1e-12, "interpolation");
        }
        if order.as_int() < 2 {
            continue;
        }
        let (h, at) = (1e-4, 7.3);
        let v = bspline_evaluate(&coefficients, &[at - h, at + h], order).expect("values");
        let d = signal::spline::bspline_derivative(&coefficients, &[at], order, 1).expect("slope");
        close(d[0], (v[1] - v[0]) / (2.0 * h), 1e-6, "derivative");
    }
}

#[test]
fn spline_smoothing_keeps_constants_and_reduces_noise() {
    let level = vec![4.0; 20];
    let noisy: Vec<f64> = (0..50)
        .map(|i| 1.0 + if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    for order in [
        SplineOrder::Linear,
        SplineOrder::Cubic,
        SplineOrder::Quintic,
    ] {
        let same = signal::spline::bspline_smooth(&level, order, 10.0).expect("constant");
        assert!(same.iter().all(|v| (v - 4.0).abs() < 1e-10), "{same:?}");
        let smooth = signal::spline::bspline_smooth(&noisy, order, 10.0).expect("noise");
        for (i, v) in smooth.iter().enumerate() {
            // The reflection at the ends doubles a value, so that the noise is not balanced there
            let limit = if (15..35).contains(&i) { 0.02 } else { 0.12 };
            assert!((v - 1.0).abs() < limit, "{smooth:?}");
        }
    }
}

#[test]
fn resampling_keeps_slow_signals() {
    let slow = |t: f64| 2.0 + (0.1 * t).sin();
    let x: Vec<f64> = (0..400).map(|i| slow(i as f64)).collect();
    for (up, down) in [(3, 2), (2, 3), (1, 4), (5, 1)] {
        let y = signal::resample_poly(&x, up, down, None).expect("rational");
        let quarter = y.len() / 4;
        for (i, value) in y.iter().enumerate().skip(quarter).take(2 * quarter) {
            let expected = slow((i * down) as f64 / up as f64);
            close(*value, expected, 2e-3, "resample_poly");
        }
    }
    // Above the new Nyquist frequency, nothing is left
    let fast: Vec<f64> = (0..400).map(|i| (2.8 * i as f64).sin()).collect();
    for length in [100, 133] {
        let y = signal::resample_to_length(&fast, length, None).expect("shorter");
        for v in &y[length / 4..length * 3 / 4] {
            assert!(v.abs() < 5e-3, "{length}: {v}");
        }
    }
}

#[test]
fn autoregressive_models_find_the_recursion() {
    // x[t] = 1.5 x[t-1] - 0.7 x[t-2], without noise
    let mut x = vec![1.0, 1.5];
    for t in 2..60 {
        x.push(1.5 * x[t - 1] - 0.7 * x[t - 2]);
    }
    let x = Array1::from(x);
    use signal::parametric::ar_estimation as ar;
    for (name, model) in [
        ("covariance", ar::covariance_method(&x, 2)),
        ("least squares", ar::least_squares_method(&x, 2)),
    ] {
        let model = model.expect(name).0;
        close(model[1], -1.5, 1e-9, name);
        close(model[2], 0.7, 1e-9, name);
    }
    // A pure sine satisfies x[t] = 2 cos(w) x[t-1] - x[t-2] in both directions
    let sine: Array1<f64> = (0..200).map(|i| (0.7 * i as f64 + 0.2).sin()).collect();
    let both = ar::modified_covariance_method(&sine, 2)
        .expect("both directions")
        .0;
    close(both[1], -2.0 * 0.7f64.cos(), 1e-9, "both directions");
    let burg = ar::burg_method(&sine, 2).expect("Burg").0;
    close(burg[1], -2.0 * 0.7f64.cos(), 0.02, "Burg");
    close(burg[2], 1.0, 0.02, "Burg");
}

#[test]
fn window_tables_give_the_window_asked_for() {
    use scirs2_signal::window::optimization::lookup_tables::{cached_windows, interpolated_window};
    use scirs2_signal::window::optimization::simd_implementation::SimdWindowGenerator;
    let bessel = |x: f64| {
        let mut term = 1.0;
        let next = |k: usize| {
            term *= (x / (2 * k) as f64).powi(2);
            term
        };
        1.0 + (1..60).map(next).sum::<f64>()
    };
    let kaiser = |n: usize, beta: f64| -> Vec<f64> {
        let place = |i: usize| 2.0 * i as f64 / (n - 1) as f64 - 1.0;
        let arguments = (0..n).map(|i| beta * (1.0 - place(i).powi(2)).max(0.0).sqrt());
        arguments.map(|x| bessel(x) / bessel(beta)).collect()
    };
    for n in [20, 33, 100] {
        for beta in [2.0, 8.6] {
            let expected = kaiser(n, beta);
            let found = [
                interpolated_window("kaiser", n, &[beta], true).expect("table"),
                SimdWindowGenerator::new()
                    .kaiser_simd(n, beta, true)
                    .expect("simd"),
            ];
            for window in found {
                assert_eq!(window.len(), n);
                for (f, e) in window.iter().zip(&expected) {
                    close(*f, *e, 1e-13, "kaiser window");
                }
            }
        }
    }
    let nearly = cached_windows::kaiser(33, 3.0000001, true).expect("first");
    let exactly = cached_windows::kaiser(33, 3.0, true).expect("second");
    assert_ne!(nearly, exactly);
}
