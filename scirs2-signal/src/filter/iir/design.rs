//! From an analog lowpass prototype to the coefficients of a digital filter
//!
//! A prototype has the edge of its passband (for Chebyshev type II: of its stopband) at 1 rad/s.
//! It is transformed to the wanted band and then to a digital filter with the bilinear transform
//! `s = 2 (z - 1) / (z + 1)`. All steps work on zeros, poles and gain, and no step guesses the
//! gain: it follows from the transformations.

use crate::error::{SignalError, SignalResult};
use crate::filter::common::{
    math::{butterworth_poles, prewarp_frequency},
    FilterCoefficients, FilterType, ZerosPolesGain,
};
use scirs2_core::numeric::Complex64;

/// Pass- or stopband of a digital filter; frequencies are between 0 and 1, the Nyquist frequency
#[derive(Debug, Clone, Copy)]
pub(crate) enum Band {
    Low(f64),
    High(f64),
    Pass(f64, f64),
    Stop(f64, f64),
}

impl Band {
    /// Band between two frequencies
    pub(crate) fn between(low: f64, high: f64, filter_type: FilterType) -> SignalResult<Self> {
        if !(low > 0.0 && low < high && high < 1.0) {
            return Err(SignalError::ValueError(
                "Invalid band frequencies: low must be positive, high must be less than 1, and low < high".to_string(),
            ));
        }
        match filter_type {
            FilterType::Bandpass => Ok(Band::Pass(low, high)),
            FilterType::Bandstop => Ok(Band::Stop(low, high)),
            _ => Err(SignalError::ValueError(
                "Filter type must be Bandpass or Bandstop".to_string(),
            )),
        }
    }

    /// Band for a function that takes only one frequency: for a bandpass or bandstop, this is the
    /// middle of a narrow band
    pub(crate) fn around(cutoff: f64, filter_type: FilterType) -> SignalResult<Self> {
        match filter_type {
            FilterType::Lowpass => Ok(Band::Low(cutoff)),
            FilterType::Highpass => Ok(Band::High(cutoff)),
            _ => {
                let half = (cutoff * 0.1).max(0.05).min(cutoff.min(1.0 - cutoff) * 0.4);
                Band::between(
                    (cutoff - half).max(1e-4),
                    (cutoff + half).min(1.0 - 1e-4),
                    filter_type,
                )
            }
        }
    }
}

/// `prod(-roots)`
fn product(roots: &[Complex64]) -> Complex64 {
    roots
        .iter()
        .fold(Complex64::new(1.0, 0.0), |product, root| product * -root)
}

/// Butterworth prototype: -3 dB at 1 rad/s
pub(crate) fn butterworth(order: usize) -> ZerosPolesGain {
    (Vec::new(), butterworth_poles(order), 1.0)
}

/// Chebyshev prototype of type I: `ripple` dB in the passband
pub(crate) fn chebyshev1(order: usize, ripple: f64) -> ZerosPolesGain {
    let epsilon = (ripple / 10.0 * std::f64::consts::LN_10).exp_m1().sqrt();
    let poles = chebyshev_poles(order, (1.0 / epsilon).asinh() / order as f64);
    let gain = product(&poles).re * even_order_gain(order, epsilon);
    (Vec::new(), poles, gain)
}

/// Chebyshev prototype of type II: at least `attenuation` dB in the stopband
pub(crate) fn chebyshev2(order: usize, attenuation: f64) -> ZerosPolesGain {
    let ratio = (attenuation / 10.0 * std::f64::consts::LN_10)
        .exp_m1()
        .sqrt();
    let poles: Vec<_> = chebyshev_poles(order, ratio.asinh() / order as f64)
        .iter()
        .map(|pole| pole.inv())
        .collect();
    let zeros: Vec<_> = (0..order)
        .filter(|k| 2 * k + 1 != order)
        .map(|k| Complex64::new(0.0, 1.0 / chebyshev_angle(order, k).cos()))
        .collect();
    let gain = (product(&poles) / product(&zeros)).re;
    (zeros, poles, gain)
}

fn chebyshev_angle(order: usize, k: usize) -> f64 {
    std::f64::consts::PI * (2 * k + 1) as f64 / (2 * order) as f64
}

fn chebyshev_poles(order: usize, mu: f64) -> Vec<Complex64> {
    (0..order)
        .map(|k| {
            let angle = chebyshev_angle(order, k);
            Complex64::new(-mu.sinh() * angle.sin(), mu.cosh() * angle.cos())
        })
        .collect()
}

/// Gain at frequency 0 of a filter with ripple in the passband: the ripple has its lower end there
/// if the order is even
pub(crate) fn even_order_gain(order: usize, epsilon: f64) -> f64 {
    if order.is_multiple_of(2) {
        1.0 / epsilon.hypot(1.0)
    } else {
        1.0
    }
}

/// Prototype with these zeros and poles and with the gain `dc` at frequency 0
pub(crate) fn with_dc_gain(
    zeros: Vec<Complex64>,
    poles: Vec<Complex64>,
    dc: f64,
) -> ZerosPolesGain {
    let gain = dc * (product(&poles) / product(&zeros)).re;
    (zeros, poles, gain)
}

/// Bessel prototype: the phase at 1 rad/s is halfway between its limits (`norm="phase"` in SciPy)
///
/// The poles are the roots of the reverse Bessel polynomial, in units in which their product is 1.
pub(crate) fn bessel(order: usize) -> SignalResult<ZerosPolesGain> {
    // Coefficient of s^k: (2n - k)! / (2^(n - k) k! (n - k)!), here divided by the one of s^0 and
    // with s in units of (that one)^(1/n)
    let n = order as f64;
    let log_constant: f64 = (1..=order).map(|j| (2.0 * j as f64 - 1.0).ln()).sum();
    let unit = (log_constant / n).exp();
    let mut coefficients = vec![1.0; order + 1];
    for k in 1..=order {
        let k_f = k as f64;
        // a_k / a_(k-1) = 2 (n - k + 1) / (k (2n - k + 1))
        let ratio = 2.0 * (n - k_f + 1.0) / (k_f * (2.0 * n - k_f + 1.0));
        coefficients[k] = coefficients[k - 1] * ratio * unit;
    }
    // Highest power first
    coefficients.reverse();
    let evaluate = |s: Complex64| {
        let zero = Complex64::new(0.0, 0.0);
        coefficients
            .iter()
            .fold((zero, zero), |(p, dp), c| (p * s + c, dp * s + p))
    };
    let mut poles = crate::poly::roots(&coefficients)?;
    for pole in &mut poles {
        for _ in 0..3 {
            let (p, dp) = evaluate(*pole);
            let step = p / dp;
            if step.is_finite() && step.norm() < 1e-3 * pole.norm() {
                *pole -= step;
            }
        }
    }
    if poles.len() != order || poles.iter().any(|pole| pole.re.is_nan() || pole.re >= 0.0) {
        return Err(SignalError::ComputationError(format!(
            "The poles of the Bessel filter of order {order} could not be computed"
        )));
    }
    Ok((Vec::new(), poles, 1.0))
}

/// Prototype to a lowpass with the edge `edge` rad/s
pub(crate) fn to_lowpass((zeros, poles, gain): &ZerosPolesGain, edge: f64) -> ZerosPolesGain {
    let degree = poles.len() as i32 - zeros.len() as i32;
    (
        zeros.iter().map(|z| z * edge).collect(),
        poles.iter().map(|p| p * edge).collect(),
        gain * edge.powi(degree),
    )
}

/// Prototype to a highpass with the edge `edge` rad/s (`s` becomes `edge / s`)
pub(crate) fn to_highpass((zeros, poles, gain): &ZerosPolesGain, edge: f64) -> ZerosPolesGain {
    let mut new_zeros: Vec<_> = zeros.iter().map(|z| edge / z).collect();
    new_zeros.resize(poles.len(), Complex64::new(0.0, 0.0));
    (
        new_zeros,
        poles.iter().map(|p| edge / p).collect(),
        gain * (product(zeros) / product(poles)).re,
    )
}

/// The two solutions of `s^2 - 2 half s + centre^2 = 0`
fn pair(half: Complex64, centre: f64) -> [Complex64; 2] {
    let root = (half * half - centre * centre).sqrt();
    [half + root, half - root]
}

/// Prototype to a bandpass from `low` to `high` rad/s (`s` becomes `(s^2 + w0^2) / (s bw)`)
pub(crate) fn to_bandpass(
    (zeros, poles, gain): &ZerosPolesGain,
    low: f64,
    high: f64,
) -> ZerosPolesGain {
    let (centre, width) = ((low * high).sqrt(), high - low);
    let degree = poles.len() - zeros.len();
    let transform = |roots: &[Complex64]| -> Vec<Complex64> {
        roots
            .iter()
            .flat_map(|root| pair(root * width / 2.0, centre))
            .collect()
    };
    let mut new_zeros = transform(zeros);
    new_zeros.resize(new_zeros.len() + degree, Complex64::new(0.0, 0.0));
    (
        new_zeros,
        transform(poles),
        gain * width.powi(degree as i32),
    )
}

/// Prototype to a bandstop from `low` to `high` rad/s (`s` becomes `s bw / (s^2 + w0^2)`)
pub(crate) fn to_bandstop(
    (zeros, poles, gain): &ZerosPolesGain,
    low: f64,
    high: f64,
) -> ZerosPolesGain {
    let (centre, width) = ((low * high).sqrt(), high - low);
    let transform = |roots: &[Complex64]| -> Vec<Complex64> {
        roots
            .iter()
            .flat_map(|root| pair(width / 2.0 / root, centre))
            .collect()
    };
    let mut new_zeros = transform(zeros);
    for _ in zeros.len()..poles.len() {
        new_zeros.extend([Complex64::new(0.0, centre), Complex64::new(0.0, -centre)]);
    }
    (
        new_zeros,
        transform(poles),
        gain * (product(zeros) / product(poles)).re,
    )
}

/// Bilinear transform `s = c (z - 1) / (z + 1)`, where `c` is twice the sampling rate
///
/// Zeros at infinity come to `z = -1`, so there are as many zeros as poles.
pub(crate) fn to_digital((zeros, poles, gain): &ZerosPolesGain, c: f64) -> ZerosPolesGain {
    let transform = |roots: &[Complex64]| -> Vec<Complex64> {
        roots.iter().map(|root| (c + root) / (c - root)).collect()
    };
    let factor = |roots: &[Complex64]| {
        roots
            .iter()
            .fold(Complex64::new(1.0, 0.0), |product, root| {
                product * (c - root)
            })
    };
    let mut new_zeros = transform(zeros);
    if new_zeros.len() < poles.len() {
        new_zeros.resize(poles.len(), Complex64::new(-1.0, 0.0));
    }
    (
        new_zeros,
        transform(poles),
        gain * (factor(zeros) / factor(poles)).re,
    )
}

/// Coefficients of the digital filter with this prototype and this band
pub(crate) fn digital_filter(
    prototype: &ZerosPolesGain,
    band: Band,
) -> SignalResult<FilterCoefficients> {
    let analog = match band {
        Band::Low(edge) => to_lowpass(prototype, prewarp_frequency(edge)),
        Band::High(edge) => to_highpass(prototype, prewarp_frequency(edge)),
        Band::Pass(low, high) => {
            to_bandpass(prototype, prewarp_frequency(low), prewarp_frequency(high))
        }
        Band::Stop(low, high) => {
            to_bandstop(prototype, prewarp_frequency(low), prewarp_frequency(high))
        }
    };
    let (zeros, poles, gain) = to_digital(&analog, 2.0);
    let b = crate::poly::from_roots(&zeros)
        .iter()
        .map(|c| c * gain)
        .collect();
    Ok((b, crate::poly::from_roots(&poles)))
}
