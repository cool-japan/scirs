//! Signal Processing and Filtering Integration
//!
//! This module provides advanced signal processing functionality that integrates
//! with the FFT module, enabling efficient filtering and analysis in the frequency domain.

use crate::error::{FFTError, FFTResult};
use crate::fft::{fft, ifft};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::f64::consts::PI;
use std::fmt::Debug;

/// Filter types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    /// Low-pass filter
    LowPass,
    /// High-pass filter
    HighPass,
    /// Band-pass filter
    BandPass,
    /// Band-stop filter
    BandStop,
    /// Custom filter
    Custom,
}

/// Window types for filter design
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterWindow {
    /// Rectangular window (no windowing)
    Rectangular,
    /// Hamming window
    Hamming,
    /// Hanning window
    Hanning,
    /// Blackman window
    Blackman,
    /// Kaiser window
    Kaiser,
}

/// Filter specification
#[derive(Debug, Clone)]
pub struct FilterSpec {
    /// Filter type
    pub filter_type: FilterType,
    /// Filter order; the filter has an odd number of coefficients, `order` or `order + 1`
    pub order: usize,
    /// Cutoff frequency as a fraction of half the sampling rate, between 0 and 1
    pub cutoff: f64,
    /// Second cutoff frequency for bandpass/bandstop in the same unit
    pub cutoff_high: Option<f64>,
    /// Window function for filter design
    pub window: FilterWindow,
    /// Kaiser beta parameter (if Kaiser window is used)
    pub kaiser_beta: Option<f64>,
    /// Values of the frequency response at the frequencies of an FFT (if filter_type is
    /// Custom). For [`frequency_filter`] there must be one for every sample.
    pub custom_coeffs: Option<Vec<f64>>,
}

impl Default for FilterSpec {
    fn default() -> Self {
        Self {
            filter_type: FilterType::LowPass,
            order: 64,
            cutoff: 0.25,
            cutoff_high: None,
            window: FilterWindow::Hamming,
            kaiser_beta: None,
            custom_coeffs: None,
        }
    }
}

/// Convert the input to f64
fn to_f64<T: NumCast + Copy + Debug>(values: &[T]) -> FFTResult<Vec<f64>> {
    values
        .iter()
        .map(|&val| {
            NumCast::from(val)
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {val:?} to f64")))
        })
        .collect()
}

/// Apply a filter to a signal in the frequency domain
///
/// The spectrum is multiplied with the frequency response of the filter of
/// [`design_fir_filter`], without its delay. The signal is taken as periodic. To treat
/// it as zero outside, use [`fir_filter`].
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `filterspec` - Filter specification
///
/// # Returns
///
/// * Filtered signal, with the length of the input
///
/// # Errors
///
/// Returns an error if the signal is empty or the specification is not valid.
pub fn frequency_filter<T>(signal: &[T], filterspec: &FilterSpec) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
{
    let n = signal.len();
    if n == 0 {
        return Err(FFTError::ValueError("The signal is empty".to_string()));
    }
    let response = if filterspec.filter_type == FilterType::Custom {
        let response = custom_response(filterspec)?;
        if response.len() != n {
            return Err(FFTError::ValueError(format!(
                "{} values of the frequency response for {n} samples",
                response.len()
            )));
        }
        response.iter().map(|&r| Complex64::new(r, 0.0)).collect()
    } else {
        let coefficients = design_fir_filter(filterspec)?;
        let middle = coefficients.len() / 2;
        let mut periodic = vec![Complex64::new(0.0, 0.0); n];
        for (i, c) in coefficients.iter().enumerate() {
            // Index i - middle modulo n
            periodic[(i + n - middle % n) % n] += c;
        }
        fft(&periodic, None)?
    };
    let samples: Vec<Complex64> = to_f64(signal)?
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    let product: Vec<Complex64> = fft(&samples, None)?
        .iter()
        .zip(&response)
        .map(|(s, r)| s * r)
        .collect();
    Ok(ifft(&product, None)?.iter().map(|c| c.re).collect())
}

fn custom_response(filter_spec: &FilterSpec) -> FFTResult<&[f64]> {
    filter_spec.custom_coeffs.as_deref().ok_or_else(|| {
        FFTError::ValueError("Custom filter type requires custom_coeffs to be provided".to_string())
    })
}

/// Modified Bessel function of the first kind, order 0
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * f64::EPSILON / 4.0 {
        term *= quarter / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Compute the convolution of two signals using FFT
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `kernel` - Convolution kernel
///
/// # Returns
///
/// * All `signal.len() + kernel.len() - 1` values of the linear convolution
///
/// # Errors
///
/// Returns an error if one of the inputs is empty.
pub fn convolve<T, U>(signal: &[T], kernel: &[U]) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
    U: NumCast + Copy + Debug,
{
    multiply_spectra(to_f64(signal)?, to_f64(kernel)?, |a, b| a * b)
}

/// Compute the cross-correlation of two signals using FFT
///
/// # Arguments
///
/// * `signal1` - First signal
/// * `signal2` - Second signal
///
/// # Returns
///
/// * The sums of `signal1[i + lag] * signal2[i]`. The lags are 0, 1, ...,
///   `signal1.len() - 1`, and then `-(signal2.len() - 1)`, ..., -1.
///
/// # Errors
///
/// Returns an error if one of the inputs is empty.
pub fn cross_correlate<T, U>(signal1: &[T], signal2: &[U]) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
    U: NumCast + Copy + Debug,
{
    multiply_spectra(to_f64(signal1)?, to_f64(signal2)?, |a, b| a * b.conj())
}

/// The inverse transform of a product of spectra, long enough to avoid overlap
fn multiply_spectra(
    mut a: Vec<f64>,
    mut b: Vec<f64>,
    product: impl Fn(Complex64, Complex64) -> Complex64,
) -> FFTResult<Vec<f64>> {
    if a.is_empty() || b.is_empty() {
        return Err(FFTError::ValueError("The signal is empty".to_string()));
    }
    let size = a.len() + b.len() - 1;
    a.resize(size, 0.0);
    b.resize(size, 0.0);
    let spectrum: Vec<Complex64> = fft(&a, None)?
        .into_iter()
        .zip(fft(&b, None)?)
        .map(|(a, b)| product(a, b))
        .collect();
    Ok(ifft(&spectrum, None)?.iter().map(|c| c.re).collect())
}

/// Design a FIR filter with the given specifications
///
/// The window method: the impulse response of the ideal filter times the window. The
/// gain is 1 at frequency 0 for low-pass and band-stop filters, at half the sampling
/// rate for high-pass and in the middle of the band for band-pass filters.
///
/// For the custom type the impulse response belongs to the given frequency response,
/// and is not scaled.
///
/// # Arguments
///
/// * `filter_spec` - Filter specification
///
/// # Returns
///
/// * Filter coefficients, an odd number
///
/// # Errors
///
/// Returns an error if the cutoff frequencies are not between 0 and 1 or not in
/// increasing order, if the second one is missing, or if there are fewer custom values
/// than coefficients.
pub fn design_fir_filter(filter_spec: &FilterSpec) -> FFTResult<Vec<f64>> {
    // An odd length fits all four types.
    let size = filter_spec.order | 1;
    let middle = size / 2;

    let between = |low: f64, high: f64| {
        if 0.0 < low && low < high && high < 1.0 {
            Ok(())
        } else {
            Err(FFTError::ValueError(format!(
                "Cutoff frequencies must be increasing and between 0 and 1: {:?}, {:?}",
                filter_spec.cutoff, filter_spec.cutoff_high
            )))
        }
    };
    let low = filter_spec.cutoff;
    let second = || -> FFTResult<f64> {
        let high = filter_spec.cutoff_high.ok_or_else(|| {
            FFTError::ValueError("This filter type requires cutoff_high".to_string())
        })?;
        between(low, high)?;
        Ok(high)
    };
    // Coefficient at the distance m from the middle of an ideal low-pass filter
    let ideal = |cutoff: f64, m: usize| {
        if m == 0 {
            cutoff
        } else {
            (PI * cutoff * m as f64).sin() / (PI * m as f64)
        }
    };
    let unit = |m: usize| if m == 0 { 1.0 } else { 0.0 };
    let (half, unity_at): (Vec<f64>, Option<f64>) = match filter_spec.filter_type {
        FilterType::LowPass => {
            between(low, (1.0 + low) / 2.0)?;
            ((0..=middle).map(|m| ideal(low, m)).collect(), Some(0.0))
        }
        FilterType::HighPass => {
            between(low, (1.0 + low) / 2.0)?;
            (
                (0..=middle).map(|m| unit(m) - ideal(low, m)).collect(),
                Some(1.0),
            )
        }
        FilterType::BandPass => {
            let high = second()?;
            (
                (0..=middle)
                    .map(|m| ideal(high, m) - ideal(low, m))
                    .collect(),
                Some((low + high) / 2.0),
            )
        }
        FilterType::BandStop => {
            let high = second()?;
            (
                (0..=middle)
                    .map(|m| unit(m) + ideal(low, m) - ideal(high, m))
                    .collect(),
                Some(0.0),
            )
        }
        FilterType::Custom => {
            let response = custom_response(filter_spec)?;
            if response.len() < size {
                return Err(FFTError::ValueError(format!(
                    "{} values of the frequency response for {size} coefficients",
                    response.len()
                )));
            }
            let response: Vec<Complex64> =
                response.iter().map(|&r| Complex64::new(r, 0.0)).collect();
            let impulse = ifft(&response, None)?;
            (impulse[..=middle].iter().map(|c| c.re).collect(), None)
        }
    };

    let window = |i: usize| {
        if size == 1 {
            return 1.0;
        }
        let x = i as f64 / (size - 1) as f64;
        match filter_spec.window {
            FilterWindow::Rectangular => 1.0,
            FilterWindow::Hamming => 0.54 - 0.46 * (2.0 * PI * x).cos(),
            FilterWindow::Hanning => 0.5 * (1.0 - (2.0 * PI * x).cos()),
            FilterWindow::Blackman => {
                0.42 - 0.5 * (2.0 * PI * x).cos() + 0.08 * (4.0 * PI * x).cos()
            }
            FilterWindow::Kaiser => {
                let beta = filter_spec.kaiser_beta.unwrap_or(3.0);
                bessel_i0(beta * (4.0 * x * (1.0 - x)).max(0.0).sqrt()) / bessel_i0(beta)
            }
        }
    };
    let mut coeffs: Vec<f64> = (0..size)
        .map(|i| half[i.abs_diff(middle)] * window(i))
        .collect();

    if let Some(frequency) = unity_at {
        let gain: f64 = coeffs
            .iter()
            .enumerate()
            .map(|(i, c)| c * (PI * frequency * i.abs_diff(middle) as f64).cos())
            .sum();
        coeffs.iter_mut().for_each(|c| *c /= gain);
    }
    Ok(coeffs)
}

/// Apply an FIR filter to a signal
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `filtercoeffs` - Filter coefficients
///
/// # Returns
///
/// * The full convolution, see [`convolve`]. A filter of [`design_fir_filter`] delays
///   the signal by half its length.
pub fn fir_filter<T>(signal: &[T], filtercoeffs: &[f64]) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug,
{
    convolve(signal, filtercoeffs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn close(a: &[f64], b: &[f64], tolerance: f64) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() < tolerance, "{i}: {a} {b}");
        }
    }

    fn sine(n: usize, cycles: f64) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * PI * cycles * i as f64 / n as f64).sin())
            .collect()
    }

    #[test]
    fn test_frequency_filter() {
        // Longer than the 1024 samples to which the signal was cut once
        for n in [128, 3000, 4097] {
            let (low, high) = (sine(n, (n / 64) as f64), sine(n, (n / 4) as f64));
            let signal: Vec<f64> = low.iter().zip(&high).map(|(a, b)| a + 0.5 * b).collect();
            for (filter_type, expected) in [
                (FilterType::LowPass, low.clone()),
                (FilterType::HighPass, high.iter().map(|v| 0.5 * v).collect()),
            ] {
                let spec = FilterSpec {
                    filter_type,
                    ..Default::default()
                };
                let filtered = frequency_filter(&signal, &spec).expect("valid filter");
                close(&filtered, &expected, 0.01);
            }
        }
    }

    #[test]
    fn test_frequency_filter_is_the_fir_filter() {
        // The whole period in the middle of three is free of the edges.
        let signal: Vec<f64> = (0..50).map(|i| ((i * i) as f64 * 0.1).sin()).collect();
        let spec = FilterSpec {
            filter_type: FilterType::BandPass,
            order: 41,
            cutoff: 0.2,
            cutoff_high: Some(0.6),
            ..Default::default()
        };
        let long = fir_filter(&signal.repeat(3), &design_fir_filter(&spec).expect("valid"));
        let filtered = frequency_filter(&signal, &spec).expect("valid");
        close(&filtered, &long.expect("valid")[70..120], 1e-13);

        let spec = FilterSpec {
            filter_type: FilterType::Custom,
            custom_coeffs: Some(vec![2.0; 50]),
            ..spec
        };
        let doubled: Vec<f64> = signal.iter().map(|v| 2.0 * v).collect();
        close(
            &frequency_filter(&signal, &spec).expect("valid"),
            &doubled,
            1e-13,
        );
        let coefficients = design_fir_filter(&spec).expect("valid");
        assert_relative_eq!(coefficients[20], 2.0, epsilon = 1e-13);
        assert!(frequency_filter(&signal[1..], &spec).is_err());
    }

    /// Values of `scipy.signal.firwin`, up to the middle
    #[test]
    fn test_design_fir_filter() {
        type Case = (
            FilterType,
            usize,
            f64,
            Option<f64>,
            FilterWindow,
            Option<f64>,
            &'static [f64],
        );
        let cases: [Case; 5] = [
            (
                FilterType::LowPass,
                8,
                0.25,
                None,
                FilterWindow::Hamming,
                None,
                &[
                    9.24157603577456e-19,
                    0.0190969251702118,
                    0.101875313412667,
                    0.230856124287772,
                    0.296343274258697,
                ],
            ),
            (
                FilterType::HighPass,
                10,
                0.6,
                None,
                FilterWindow::Hanning,
                None,
                &[
                    0.0,
                    -0.00713744733338469,
                    0.0212797565643637,
                    0.0604694241800842,
                    -0.270427486053875,
                    0.395040587327577,
                ],
            ),
            (
                FilterType::BandPass,
                9,
                0.2,
                Some(0.55),
                FilterWindow::Blackman,
                None,
                &[
                    -5.29304864238205e-34,
                    -0.0237947051057447,
                    -0.124930670552049,
                    0.180413619623194,
                    0.641271862884622,
                ],
            ),
            (
                FilterType::BandStop,
                12,
                0.3,
                Some(0.5),
                FilterWindow::Kaiser,
                Some(5.5),
                &[
                    -0.000730654569739627,
                    -0.0150444338855493,
                    -0.0135000615566173,
                    0.0717904855180563,
                    0.114063714350928,
                    -0.0567337683454279,
                    0.800309436976701,
                ],
            ),
            (
                FilterType::LowPass,
                6,
                0.7,
                None,
                FilterWindow::Rectangular,
                None,
                &[
                    0.0335293584483757,
                    -0.154789131762922,
                    0.263343000116479,
                    0.715833546396133,
                ],
            ),
        ];
        for (filter_type, order, cutoff, cutoff_high, window, kaiser_beta, expected) in cases {
            let coefficients = design_fir_filter(&FilterSpec {
                filter_type,
                order,
                cutoff,
                cutoff_high,
                window,
                kaiser_beta,
                custom_coeffs: None,
            })
            .expect("valid filter");
            let reversed: Vec<f64> = coefficients.iter().rev().copied().collect();
            close(&coefficients, &reversed, 1e-15);
            close(&coefficients[..expected.len()], expected, 1e-14);
        }
    }

    #[test]
    fn test_invalid_filters() {
        for (filter_type, cutoff, cutoff_high) in [
            (FilterType::LowPass, 0.0, None),
            (FilterType::HighPass, 1.0, None),
            (FilterType::LowPass, f64::NAN, None),
            (FilterType::BandPass, 0.3, None),
            (FilterType::BandStop, 0.3, Some(0.2)),
            (FilterType::Custom, 0.3, None),
        ] {
            let spec = FilterSpec {
                filter_type,
                cutoff,
                cutoff_high,
                ..Default::default()
            };
            assert!(design_fir_filter(&spec).is_err(), "{spec:?}");
            assert!(frequency_filter(&[1.0, 2.0], &spec).is_err(), "{spec:?}");
        }
        assert!(frequency_filter::<f64>(&[], &FilterSpec::default()).is_err());
        assert!(convolve::<f64, f64>(&[], &[1.0]).is_err());
        assert!(cross_correlate::<f64, f64>(&[1.0], &[]).is_err());
    }

    #[test]
    fn test_convolution() {
        let result = convolve(&[1.0, 2.0, 3.0], &[0.5, 0.5]).expect("Operation failed");
        close(&result, &[0.5, 1.5, 2.5, 1.5], 1e-14);
    }

    #[test]
    fn test_long_convolution_and_correlation() {
        for (n, m) in [(700, 600), (2000, 3), (1, 1500)] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() + 0.2).collect();
            let b: Vec<f64> = (0..m).map(|i| (i as f64 * 1.1).cos()).collect();
            let mut sums = vec![0.0; n + m - 1];
            let mut lags = vec![0.0; n + m - 1];
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    sums[i + j] += x * y;
                    lags[(i + n + m - 1 - j) % (n + m - 1)] += x * y;
                }
            }
            close(&convolve(&a, &b).expect("valid"), &sums, 1e-10);
            close(&cross_correlate(&a, &b).expect("valid"), &lags, 1e-10);
        }
    }
}
