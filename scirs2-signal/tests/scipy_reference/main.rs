//! Filter design, spectra, windows, responses and splines compared with SciPy
//!
//! The values in `data.rs` were computed with SciPy and NumPy, those for the Lomb-Scargle
//! periodogram and the autoregressive models from the definition as a least squares problem. Exact
//! properties, which need no other program, are in `tests/exact_properties.rs`.

mod data;

use scirs2_core::ndarray::Array1;
use scirs2_signal as signal;
use scirs2_signal::filter::{self, iir, FilterType};
use scirs2_signal::lti::design_tf;
use scirs2_signal::spline::{bspline_coefficients, bspline_evaluate, SplineOrder};
use scirs2_signal::window::families;

const TYPES: [(&str, FilterType); 4] = [
    ("lowpass", FilterType::Lowpass),
    ("highpass", FilterType::Highpass),
    ("bandpass", FilterType::Bandpass),
    ("bandstop", FilterType::Bandstop),
];

/// Compares in units of the largest reference value; collects the differences, so that a failing
/// test shows all of them
#[derive(Default)]
struct Comparison(Vec<String>);

impl Comparison {
    fn check(&mut self, name: &str, tolerance: f64, values: &[f64]) {
        let (_, expected) = data::REFERENCE
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no reference values for {name}"));
        if values.len() != expected.len() {
            let (n, m) = (values.len(), expected.len());
            self.0.push(format!("{name}: {n} values, expected {m}"));
            return;
        }
        let scale = expected
            .iter()
            .fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
        let errors = values.iter().zip(*expected).map(|(v, e)| (v - e).abs());
        let (at, error) = errors.enumerate().fold((0, 0.0), |worst, (i, error)| {
            if error > worst.1 || error.is_nan() {
                (i, error)
            } else {
                worst
            }
        });
        if error.is_nan() || error > tolerance * scale {
            let (value, reference) = (values[at], expected[at]);
            self.0
                .push(format!("{name}[{at}]: {value}, expected {reference}"));
        }
    }

    fn filter(&mut self, name: &str, tolerance: f64, (b, a): &(Vec<f64>, Vec<f64>)) {
        self.check(&format!("{name}.b"), tolerance, b);
        self.check(&format!("{name}.a"), tolerance, a);
    }
}

impl Drop for Comparison {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert!(self.0.is_empty(), "{}", self.0.join("\n"));
        }
    }
}

fn samples() -> Vec<f64> {
    (0..64)
        .map(|i| {
            let t = i as f64;
            let rest = (i * 37) % 11;
            (0.3 * t).sin() + 0.5 * (1.1 * t).cos() + 0.01 * t + rest as f64 * 0.05
        })
        .collect()
}

fn times() -> Vec<f64> {
    (0..30).map(|i| i as f64 * 0.1).collect()
}

#[test]
fn recursive_filters() {
    let mut c = Comparison::default();
    for order in [1, 4, 5] {
        for (name, kind) in TYPES {
            let band = matches!(kind, FilterType::Bandpass | FilterType::Bandstop);
            let (low, high) = (0.2, 0.5);
            let designs = if band {
                [
                    iir::butter_bandpass_bandstop(order, low, high, kind),
                    iir::bessel_bandpass_bandstop(order, low, high, kind),
                    iir::cheby1_bandpass_bandstop(order, 1.0, low, high, kind),
                    iir::cheby2_bandpass_bandstop(order, 40.0, low, high, kind),
                    iir::ellip_bandpass_bandstop(order, 1.0, 40.0, low, high, kind),
                ]
            } else {
                [
                    filter::butter(order, 0.3, kind),
                    iir::bessel(order, 0.3, kind),
                    filter::cheby1(order, 1.0, 0.3, kind),
                    filter::cheby2(order, 40.0, 0.3, kind),
                    filter::ellip(order, 1.0, 40.0, 0.3, kind),
                ]
            };
            for (family, design) in ["butter", "bessel", "cheby1", "cheby2", "ellip"]
                .iter()
                .zip(designs)
            {
                let name = format!("{family}_{name}_{order}");
                match design {
                    Ok(design) => c.filter(&name, 1e-9, &design),
                    Err(error) => c.0.push(format!("{name}: {error}")),
                }
            }
        }
    }
    let bessel = iir::bessel(12, 0.4, FilterType::Lowpass).expect("order 12");
    c.filter("bessel_lowpass_12", 1e-8, &bessel);
    c.filter(
        "notch",
        1e-13,
        &filter::notch_filter(0.3, 3.0).expect("notch"),
    );
}

#[test]
fn fir_filters() {
    let mut c = Comparison::default();
    for taps in [5, 32] {
        let low = filter::firwin(taps, 0.3, "hamming", true).expect("low pass");
        c.check(&format!("firwin_low_{taps}"), 1e-13, &low);
    }
    let high = filter::firwin(21, 0.3, "hann", false).expect("high pass");
    c.check("firwin_high_21", 1e-13, &high);
    // The exchange algorithm of SciPy stops at a relative change of the ripple below 1e-2 of it
    let (bands, desired) = ([0.0, 0.3, 0.5, 1.0], [1.0, 1.0, 0.0, 0.0]);
    let low = filter::remez(21, &bands, &desired, None, None, None).expect("type I");
    c.check("remez_21", 1e-4, &low);
    let (bands, desired) = (
        [0.0, 0.2, 0.3, 0.5, 0.6, 1.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    );
    let band = filter::remez(32, &bands, &desired, None, None, None).expect("type II");
    c.check("remez_32", 1e-3, &band);
}

#[test]
fn filters_applied_in_both_directions() {
    let mut c = Comparison::default();
    let x = samples();
    let (b, a) = filter::butter(3, 0.3, FilterType::Lowpass).expect("butter");
    c.check(
        "filtfilt",
        1e-10,
        &filter::filtfilt(&b, &a, &x).expect("IIR"),
    );
    let smooth = filter::filtfilt(&[0.25, 0.5, 0.25], &[1.0], &x).expect("FIR");
    c.check("filtfilt_fir", 1e-13, &smooth);
    let delay = filter::group_delay(&b, &a, &[0.1, 0.5, 1.0, 2.0]).expect("delay");
    c.check("group_delay", 1e-10, &delay);
}

#[test]
fn savitzky_golay() {
    let mut c = Comparison::default();
    let x = samples();
    for mode in ["interp", "nearest", "mirror", "wrap", "constant"] {
        let filter = |deriv, delta| {
            signal::savgol_filter(&x, 7, 3, Some(deriv), delta, Some(mode), Some(0.0))
        };
        match (filter(0, None), filter(1, Some(0.5))) {
            (Ok(smooth), Ok(slope)) => {
                c.check(&format!("savgol_{mode}"), 1e-12, &smooth);
                c.check(&format!("savgol_slope_{mode}"), 1e-12, &slope);
            }
            (Err(error), _) | (_, Err(error)) => c.0.push(format!("{mode}: {error}")),
        }
    }
    let conv = signal::savgol_coeffs(9, 4, Some(2), Some(0.5), Some(1.0), None);
    c.check("savgol_coeffs", 1e-12, &conv.expect("conv").to_vec());
    let dot = signal::savgol_coeffs(9, 4, Some(1), None, None, Some(false));
    c.check("savgol_coeffs_dot", 1e-12, &dot.expect("dot").to_vec());
}

#[test]
fn analytic_signal() {
    let mut c = Comparison::default();
    let x = samples();
    for n in [64, 63] {
        let analytic = signal::hilbert::hilbert(&x[..n]).expect("hilbert");
        let imaginary: Vec<f64> = analytic.iter().map(|z| z.im).collect();
        c.check(&format!("hilbert_{n}"), 1e-12, &imaginary);
    }
}

#[test]
fn power_spectra() {
    let mut c = Comparison::default();
    let (x, fs) = (samples(), Some(10.0));
    for scaling in ["density", "spectrum"] {
        let s = Some(scaling);
        let (_, p) =
            signal::periodogram(&x, fs, Some("hann"), None, Some("linear"), s).expect("one");
        c.check(&format!("periodogram_{scaling}"), 1e-12, &p);
        let (window, detrend) = (Some("hamming"), Some("constant"));
        let (_, p) = signal::welch(&x, fs, window, Some(15), Some(5), Some(20), detrend, s)
            .expect("mean of segments");
        c.check(&format!("welch_{scaling}"), 1e-12, &p);
        let (window, psd) = (Some("hann"), Some("psd"));
        let (_, t, p) =
            signal::spectrogram(&x, fs, window, Some(16), Some(8), None, detrend, s, psd)
                .expect("segments");
        c.check(&format!("spectrogram_{scaling}"), 1e-12, &p.concat());
        c.check("spectrogram_t", 1e-12, &t);
    }
    let (n, step, zeros) = (Some(16), Some(8), Some("zeros"));
    let detrend = Some("constant");
    let (_, t, z) = signal::stft(
        &x,
        fs,
        Some("hann"),
        n,
        step,
        None,
        detrend,
        zeros,
        Some(true),
    )
    .expect("transforms");
    let z = z.concat();
    c.check("stft_t", 1e-12, &t);
    c.check(
        "stft_re",
        1e-12,
        &z.iter().map(|z| z.re).collect::<Vec<_>>(),
    );
    c.check(
        "stft_im",
        1e-12,
        &z.iter().map(|z| z.im).collect::<Vec<_>>(),
    );
    let bins = signal::czt::goertzel(&x, &[1.0, 2.5], 10.0).expect("two frequencies");
    let parts: Vec<f64> = bins.iter().flat_map(|z| [z.re, z.im]).collect();
    c.check("goertzel", 1e-12, &parts);
}

#[test]
fn waveforms() {
    let mut c = Comparison::default();
    let t = times();
    for method in ["linear", "quadratic", "logarithmic", "hyperbolic"] {
        // This chirp is a sine and SciPy's a cosine: the phase differs by 90 degrees
        let up = signal::chirp(&t, 1.0, 2.0, 4.0, method, 30.0).expect("rising");
        c.check(&format!("chirp_{method}"), 1e-12, &up);
        // The frequency of the hyperbolic chirp is infinite at t = 4
        let end = if method == "hyperbolic" { 20 } else { 30 };
        let down = signal::chirp(&t[..end], 4.0, 2.0, 1.0, method, 30.0).expect("falling");
        c.check(&format!("chirp_down_{method}"), 1e-12, &down);
    }
    let pulse = signal::waveforms::gausspulse(&t, 5.0, 0.5, Some(-6.0), false).expect("pulse");
    c.check("gausspulse", 1e-12, &pulse);
}

#[test]
fn linear_systems() {
    let mut c = Comparison::default();
    let (x, t) = (samples(), times());
    let plain = design_tf(vec![1.0, 2.0], vec![1.0, 3.0, 5.0], None).expect("system");
    let direct = design_tf(vec![2.0, 1.0, 7.0], vec![1.0, 0.2, 4.0], None).expect("feedthrough");
    let step = signal::step_response(&plain, &t).expect("step");
    c.check("step", 1e-10, &step);
    let impulse = signal::impulse_response(&plain, &t).expect("impulse");
    c.check("impulse", 1e-10, &impulse);
    let driven = signal::lsim(&plain, &x[..30], &t).expect("lsim");
    c.check("lsim", 1e-10, &driven);
    let driven = signal::lsim(&direct, &x[..30], &t).expect("lsim");
    c.check("lsim_feedthrough", 1e-10, &driven);
    let discrete = design_tf(vec![1.0, 2.0], vec![1.0, -0.5, 0.06], Some(true)).expect("discrete");
    let n: Vec<f64> = (0..12).map(f64::from).collect();
    let step = signal::step_response(&discrete, &n).expect("step");
    c.check("dstep", 1e-12, &step);
    let impulse = signal::impulse_response(&discrete, &n).expect("impulse");
    c.check("dimpulse", 1e-12, &impulse);
}

#[test]
fn windows() {
    let mut c = Comparison::default();
    for n in [9, 10] {
        for name in ["nuttall", "barthann", "bartlett", "triang", "bohman"] {
            // The third argument of get_window is `periodic`
            let window = signal::window::get_window(name, n, false).expect("window");
            c.check(&format!("win_{name}_{n}"), 1e-12, &window);
        }
        let tukey = families::exponential::tukey(n, 0.4, true).expect("tukey");
        c.check(&format!("win_tukey_{n}"), 1e-12, &tukey);
        let kaiser = families::exponential::kaiser(n, 8.6, true).expect("kaiser");
        c.check(&format!("win_kaiser_{n}"), 1e-12, &kaiser);
    }
    let derived = signal::window::kaiser_bessel_derived(12, 4.0 * std::f64::consts::PI, true);
    c.check("win_kaiser_bessel_derived", 1e-12, &derived.expect("KBD"));
    for (n, nw, k) in [(64, 4.0, 7), (65, 3.0, 5), (64, 10.0, 18), (200, 4.0, 7)] {
        let (tapers, ratios) =
            signal::multitaper::dpss_enhanced(n, nw, k, true).expect("Slepian sequences");
        let tapers: Vec<f64> = tapers.iter().copied().collect();
        c.check(&format!("dpss_{n}_{nw}"), 1e-10, &tapers);
        let ratios = ratios.expect("ratios").to_vec();
        c.check(&format!("dpss_{n}_{nw}_ratios"), 1e-12, &ratios);
    }
}

#[test]
fn splines() {
    let mut c = Comparison::default();
    let x = samples();
    let quadratic = bspline_coefficients(&x, SplineOrder::Quadratic).expect("quadratic");
    c.check("quadratic_spline", 1e-8, &quadratic);
    let cubic = bspline_coefficients(&x, SplineOrder::Cubic).expect("cubic");
    c.check("cubic_spline", 1e-8, &cubic);
    let at = [0.25, 1.5, 30.7, 61.9];
    let values = bspline_evaluate(&cubic, &at, SplineOrder::Cubic).expect("values");
    c.check("cubic_spline_values", 1e-8, &values);
}

#[test]
fn uneven_samples_and_models() {
    let mut c = Comparison::default();
    let (x, t) = (samples(), times());
    for (name, mean) in [("lombscargle", false), ("lombscargle_mean", true)] {
        let (f, standard, center) = (Some(&[0.3, 0.7, 1.5][..]), Some("standard"), Some(mean));
        let result = signal::lombscargle::lombscargle(
            &t,
            &x[..30],
            f,
            standard,
            center,
            Some(mean),
            None,
            None,
        );
        c.check(name, 1e-10, &result.expect("periodogram").1);
    }
    let x = Array1::from(x);
    use signal::parametric::ar_estimation as ar;
    let burg = ar::burg_method(&x, 3).expect("Burg").0;
    c.check("ar_burg", 1e-12, &burg.to_vec());
    let covariance = ar::covariance_method(&x, 3).expect("covariance").0;
    c.check("ar_covariance", 1e-10, &covariance.to_vec());
    let modified = ar::modified_covariance_method(&x, 3)
        .expect("both directions")
        .0;
    c.check("ar_modified_covariance", 1e-10, &modified.to_vec());
}
