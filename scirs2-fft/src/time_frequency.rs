//! Advanced Time-Frequency Analysis Tools
//!
//! Short-time Fourier and wavelet transforms, their reassigned and synchrosqueezed
//! forms, and the Wigner-Ville distribution.
//!
//! # References
//!
//! * C. Torrence, G. P. Compo, "A practical guide to wavelet analysis", Bull. Amer.
//!   Meteor. Soc. 79 (1998) 61-78.
//! * F. Auger, P. Flandrin, "Improving the readability of time-frequency and
//!   time-scale representations by the reassignment method", IEEE Trans. Signal
//!   Process. 43 (1995) 1068-1089.
//! * I. Daubechies, J. Lu, H.-T. Wu, "Synchrosqueezed wavelet transforms: an empirical
//!   mode decomposition-like tool", Appl. Comput. Harmon. Anal. 30 (2011) 243-261.

use crate::error::{FFTError, FFTResult};
use crate::fft::{fft, ifft};
use crate::{window, WindowFunction};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt::Debug;

/// Type of wavelet for continuous wavelet transform
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletType {
    /// Morlet wavelet (Gabor) with the angular frequency 6
    Morlet,

    /// Mexican hat wavelet (negative second derivative of a Gaussian)
    MexicanHat,

    /// Paul wavelet of order 4
    Paul,

    /// Derivative of Gaussian (DOG) of order 2, the same as the Mexican hat
    DOG,
}

/// Type of transform for time-frequency analysis
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TFTransform {
    /// Short-Time Fourier Transform (STFT); rows are times
    STFT,

    /// Continuous Wavelet Transform (CWT); rows are frequencies
    ///
    /// The wavelets have unit energy (Torrence and Compo 1998), and the signal is taken
    /// as periodic.
    CWT,

    /// Reassigned spectrogram; rows are times
    ///
    /// The energy of every value of the STFT is moved to its centre of gravity in time
    /// and frequency. The coefficients are energies, with zero imaginary part.
    ReassignedSpectrogram,

    /// Synchrosqueezed wavelet transform; rows are frequencies
    ///
    /// The values of the CWT are added up at their instantaneous frequency. The sum over
    /// the frequencies is the analytic signal, as far as the frequency range covers it.
    SynchrosqueezedWT,

    /// Wigner-Ville Distribution (WVD); rows are times
    WVD,

    /// Smoothed Pseudo Wigner-Ville Distribution (SPWVD); rows are times
    ///
    /// The lags are limited to half of `window_size`, and the distribution is averaged
    /// over `hop_size` samples to both sides.
    SPWVD,
}

/// Configuration for time-frequency transforms
#[derive(Debug, Clone)]
pub struct TFConfig {
    /// Type of transform
    pub transform_type: TFTransform,

    /// Window size for STFT
    pub window_size: usize,

    /// Hop size (step size between windows) for STFT
    pub hop_size: usize,

    /// Window function for STFT
    pub window_function: WindowFunction,

    /// Zero padding factor for STFT (e.g., 2 for doubling the window size)
    pub zero_padding: usize,

    /// Wavelet type for CWT
    pub wavelet_type: WaveletType,

    /// Frequency range for CWT (in Hz, if sample rate is provided), at most up to half of
    /// the sample rate
    pub frequency_range: (f64, f64),

    /// Number of frequency bins for CWT
    pub frequency_bins: usize,

    /// Re-sampling factor for reassignment (not used)
    pub resample_factor: usize,

    /// Longest signal; longer ones return an error. No limit by default.
    pub max_size: usize,
}

impl Default for TFConfig {
    fn default() -> Self {
        Self {
            transform_type: TFTransform::STFT,
            window_size: 256,
            hop_size: 64,
            window_function: WindowFunction::Hamming,
            zero_padding: 1,
            wavelet_type: WaveletType::Morlet,
            frequency_range: (20.0, 500.0),
            frequency_bins: 64,
            resample_factor: 4,
            max_size: usize::MAX,
        }
    }
}

/// Result of a time-frequency transform
#[derive(Debug, Clone)]
pub struct TFResult {
    /// Time points (in samples or seconds if sample rate is provided); the middle of the
    /// windows for the STFT and the reassigned spectrogram
    pub times: Vec<f64>,

    /// Frequency points (in normalized units or Hz if sample rate is provided)
    pub frequencies: Vec<f64>,

    /// Time-frequency representation (complex coefficients)
    pub coefficients: Array2<Complex64>,

    /// Sample rate (if provided)
    pub sample_rate: Option<f64>,

    /// Transform type
    pub transform_type: TFTransform,

    /// Metadata about the transform
    pub metadata: HashMap<String, f64>,
}

/// Compute a time-frequency representation of a signal
///
/// # Errors
///
/// Returns an error if the signal is longer than `max_size` or too short for the
/// transform, or if a size or the frequency range in the configuration is not valid.
pub fn time_frequency_transform<T>(
    signal: &[T],
    config: &TFConfig,
    sample_rate: Option<f64>,
) -> FFTResult<TFResult>
where
    T: NumCast + Copy + Debug,
{
    if signal.len() > config.max_size {
        return Err(FFTError::ValueError(format!(
            "{} samples are more than max_size = {}",
            signal.len(),
            config.max_size
        )));
    }
    if sample_rate.is_some_and(|fs| !(fs > 0.0 && fs.is_finite())) {
        return Err(FFTError::ValueError(
            "The sample rate must be positive".to_string(),
        ));
    }
    let signal: Vec<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val)
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {val:?} to f64")))
        })
        .collect::<FFTResult<Vec<_>>>()?;

    let (times, frequencies, coefficients, metadata) = match config.transform_type {
        TFTransform::STFT => stft(&signal, config)?,
        TFTransform::CWT => cwt(&signal, config, sample_rate)?,
        TFTransform::ReassignedSpectrogram => reassigned_spectrogram(&signal, config)?,
        TFTransform::SynchrosqueezedWT => synchrosqueezed(&signal, config, sample_rate)?,
        TFTransform::WVD => wigner_ville(&signal, signal.len(), 0)?,
        TFTransform::SPWVD => wigner_ville(&signal, config.window_size / 2, config.hop_size)?,
    };
    let fs = sample_rate.unwrap_or(1.0);
    Ok(TFResult {
        times: times.iter().map(|t| t / fs).collect(),
        frequencies: frequencies.iter().map(|f| f * fs).collect(),
        coefficients,
        sample_rate,
        transform_type: config.transform_type,
        metadata: metadata
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    })
}

/// Times in samples, frequencies in cycles per sample, coefficients, metadata
type Parts = (
    Vec<f64>,
    Vec<f64>,
    Array2<Complex64>,
    Vec<(&'static str, f64)>,
);

fn window_values(config: &TFConfig) -> FFTResult<Vec<f64>> {
    let window_type = match config.window_function {
        WindowFunction::None => crate::window::Window::Rectangular,
        WindowFunction::Hann => crate::window::Window::Hann,
        WindowFunction::Hamming => crate::window::Window::Hamming,
        WindowFunction::Blackman => crate::window::Window::Blackman,
        WindowFunction::FlatTop => crate::window::Window::FlatTop,
        WindowFunction::Kaiser => crate::window::Window::Kaiser(5.0), // Default beta
    };
    Ok(window::get_window(window_type, config.window_size, true)?.to_vec())
}

/// The spectra of all frames, each with time 0 at its first sample
///
/// The frames are moved by `shift` samples, and samples outside of the signal are zero.
fn frames(
    signal: &[f64],
    window: &[f64],
    config: &TFConfig,
    shift: isize,
) -> FFTResult<Array2<Complex64>> {
    let size = window.len();
    if size == 0 || config.hop_size == 0 || config.zero_padding == 0 {
        return Err(FFTError::ValueError(
            "window_size, hop_size and zero_padding must not be 0".to_string(),
        ));
    }
    if signal.len() < size {
        return Err(FFTError::ValueError(format!(
            "{} samples are fewer than window_size = {size}",
            signal.len()
        )));
    }
    let count = (signal.len() - size) / config.hop_size + 1;
    let padded = size * config.zero_padding;
    let mut result = Array2::zeros((count, padded / 2 + 1));
    for (frame, mut row) in result.rows_mut().into_iter().enumerate() {
        let mut values = vec![Complex64::new(0.0, 0.0); padded];
        for (i, (value, w)) in values.iter_mut().zip(window).enumerate() {
            let sample = (frame * config.hop_size + i)
                .checked_add_signed(shift)
                .and_then(|index| signal.get(index));
            value.re = sample.map_or(0.0, |x| x * w);
        }
        let spectrum = fft(&values, None)?;
        row.iter_mut().zip(spectrum).for_each(|(r, v)| *r = v);
    }
    Ok(result)
}

/// Compute Short-Time Fourier Transform (STFT)
fn stft(signal: &[f64], config: &TFConfig) -> FFTResult<Parts> {
    let window = window_values(config)?;
    let coefficients = frames(signal, &window, config, 0)?;
    let (count, bins) = coefficients.dim();
    let padded = (config.window_size * config.zero_padding) as f64;
    let middle = (config.window_size - 1) as f64 / 2.0;
    Ok((
        (0..count)
            .map(|i| (i * config.hop_size) as f64 + middle)
            .collect(),
        (0..bins).map(|k| k as f64 / padded).collect(),
        coefficients,
        vec![
            ("window_size", config.window_size as f64),
            ("hop_size", config.hop_size as f64),
            ("zero_padding", config.zero_padding as f64),
        ],
    ))
}

/// Compute reassigned spectrogram
fn reassigned_spectrogram(signal: &[f64], config: &TFConfig) -> FFTResult<Parts> {
    let (times, frequencies, values, mut metadata) = stft(signal, config)?;
    let window = window_values(config)?;
    let middle = (config.window_size - 1) as f64 / 2.0;
    let ramp: Vec<f64> = window
        .iter()
        .enumerate()
        .map(|(i, w)| w * (i as f64 - middle))
        .collect();
    let weighted = frames(signal, &ramp, config, 0)?;
    let before = frames(signal, &window, config, -1)?;
    let after = frames(signal, &window, config, 1)?;

    let (count, bins) = values.dim();
    let padded = (config.window_size * config.zero_padding) as f64;
    let nearest = |x: f64, size: usize| (x.round().max(0.0) as usize).min(size - 1);
    let mut energy = Array2::zeros((count, bins));
    for ((i, k), &value) in values.indexed_iter() {
        let power = value.norm_sqr();
        if power == 0.0 {
            continue;
        }
        let delay = (weighted[[i, k]] * value.conj()).re / power;
        // Advance of the phase in one sample, beyond the one of bin k. This needs no
        // derivative of the window, and is exact for a single oscillation.
        let bin = Complex64::cis(-2.0 * PI * frequencies[k]);
        let advance = (after[[i, k]] * value.conj() * bin).arg()
            + (value * before[[i, k]].conj() * bin).arg();
        let frequency = frequencies[k] + advance / (4.0 * PI);
        // The spectrum of a real signal is symmetric about 0 and 1/2.
        let folded = 0.5 - (0.5 - frequency.abs()).abs();
        let row = nearest(i as f64 + delay / config.hop_size as f64, count);
        energy[[row, nearest(folded * padded, bins)]] += Complex64::new(power, 0.0);
    }
    metadata.push(("reassigned", 1.0));
    Ok((times, frequencies, energy, metadata))
}

/// Fourier transform of a wavelet of unit energy, for a positive angular frequency
fn wavelet_spectrum(wavelet: WaveletType, omega: f64) -> f64 {
    match wavelet {
        WaveletType::Morlet => PI.powf(-0.25) * (-0.5 * (omega - 6.0).powi(2)).exp(),
        // 2^4 / sqrt(4 * 7!)
        WaveletType::Paul => 16.0 / 20160.0_f64.sqrt() * omega.powi(4) * (-omega).exp(),
        // 1 / sqrt(Gamma(5/2)), with Gamma(5/2) = 3 sqrt(pi) / 4
        WaveletType::MexicanHat | WaveletType::DOG => {
            (0.75 * PI.sqrt()).sqrt().recip() * omega.powi(2) * (-0.5 * omega.powi(2)).exp()
        }
    }
}

/// Angular frequency at which the spectrum of the wavelet is largest
fn wavelet_peak(wavelet: WaveletType) -> f64 {
    match wavelet {
        WaveletType::Morlet => 6.0,
        WaveletType::Paul => 4.0,
        WaveletType::MexicanHat | WaveletType::DOG => 2.0_f64.sqrt(),
    }
}

/// Logarithmically spaced frequencies in cycles per sample
fn wavelet_frequencies(config: &TFConfig, sample_rate: Option<f64>) -> FFTResult<Vec<f64>> {
    let (low, high) = config.frequency_range;
    let fs = sample_rate.unwrap_or(1.0);
    if !(0.0 < low && low <= high && high <= fs / 2.0) {
        return Err(FFTError::ValueError(format!(
            "The frequency range {low} to {high} is not between 0 and {}",
            fs / 2.0
        )));
    }
    let bins = config.frequency_bins;
    if bins == 0 {
        return Err(FFTError::ValueError(
            "frequency_bins must not be 0".to_string(),
        ));
    }
    let step = (high / low).ln() / (bins.max(2) - 1) as f64;
    Ok((0..bins)
        .map(|i| low / fs * (step * i as f64).exp())
        .collect())
}

fn spectrum_of(signal: &[f64]) -> FFTResult<Vec<Complex64>> {
    if signal.is_empty() {
        return Err(FFTError::ValueError("The signal is empty".to_string()));
    }
    let values: Vec<Complex64> = signal.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft(&values, None)
}

/// Compute Continuous Wavelet Transform (CWT)
fn cwt(signal: &[f64], config: &TFConfig, sample_rate: Option<f64>) -> FFTResult<Parts> {
    let n = signal.len();
    let frequencies = wavelet_frequencies(config, sample_rate)?;
    let spectrum = spectrum_of(signal)?;
    let wavelet = config.wavelet_type;
    // These wavelets are real, so their spectrum is the same for negative frequencies.
    let real = matches!(wavelet, WaveletType::MexicanHat | WaveletType::DOG);
    let mut coefficients = Array2::zeros((frequencies.len(), n));
    for (mut row, frequency) in coefficients.rows_mut().into_iter().zip(&frequencies) {
        let scale = wavelet_peak(wavelet) / frequency;
        let product: Vec<Complex64> = spectrum
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let positive = 2 * k <= n;
                if k == 0 || !(positive || real) {
                    return Complex64::new(0.0, 0.0);
                }
                let omega = k.min(n - k) as f64 / n as f64 * scale;
                v * wavelet_spectrum(wavelet, omega) * scale.sqrt()
            })
            .collect();
        row.iter_mut()
            .zip(ifft(&product, None)?)
            .for_each(|(r, v)| *r = v);
    }
    let metadata = vec![
        ("min_freq", config.frequency_range.0),
        ("max_freq", config.frequency_range.1),
        ("num_freqs", frequencies.len() as f64),
        (
            "wavelet_type",
            match wavelet {
                WaveletType::Morlet => 0.0,
                WaveletType::MexicanHat => 1.0,
                WaveletType::Paul => 2.0,
                WaveletType::DOG => 3.0,
            },
        ),
    ];
    let times = (0..n).map(|i| i as f64).collect();
    Ok((times, frequencies, coefficients, metadata))
}

/// Compute synchrosqueezed wavelet transform
fn synchrosqueezed(
    signal: &[f64],
    config: &TFConfig,
    sample_rate: Option<f64>,
) -> FFTResult<Parts> {
    let n = signal.len();
    let frequencies = wavelet_frequencies(config, sample_rate)?;
    let bins = frequencies.len();
    let step = (frequencies[bins - 1] / frequencies[0]).ln() / (bins.max(2) - 1) as f64;
    if step == 0.0 {
        return Err(FFTError::ValueError(
            "Synchrosqueezing requires at least two frequencies".to_string(),
        ));
    }
    let spectrum = spectrum_of(signal)?;
    let wavelet = config.wavelet_type;
    // The integral of the spectrum of the wavelet over the logarithm of the frequency.
    // The trapezoidal rule converges exponentially here.
    let integral: f64 = (-4000..=500)
        .map(|i| 0.01 * wavelet_spectrum(wavelet, (0.01 * i as f64).exp()))
        .sum();

    let mut coefficients = Array2::zeros((bins, n));
    for frequency in &frequencies {
        let scale = wavelet_peak(wavelet) / frequency;
        // The transform with an analytic wavelet, and its derivative in time
        let mut values = Vec::with_capacity(n);
        let mut derivative = Vec::with_capacity(n);
        for (k, v) in spectrum.iter().enumerate() {
            let position = k as f64 / n as f64;
            let weight = if k == 0 || 2 * k > n {
                0.0
            } else if 2 * k == n {
                0.5
            } else {
                1.0
            };
            let value = v * weight * wavelet_spectrum(wavelet, position * scale);
            values.push(value);
            derivative.push(value * position);
        }
        let values = ifft(&values, None)?;
        let derivative = ifft(&derivative, None)?;
        for (time, (value, derivative)) in values.iter().zip(&derivative).enumerate() {
            let power = value.norm_sqr();
            if power == 0.0 {
                continue;
            }
            let instantaneous = (derivative * value.conj()).re / power;
            let bin = ((instantaneous / frequencies[0]).ln() / step).round();
            if bin >= 0.0 && bin < bins as f64 {
                coefficients[[bin as usize, time]] += value * (2.0 * step / integral);
            }
        }
    }
    let metadata = vec![
        ("synchrosqueezed", 1.0),
        ("min_freq", config.frequency_range.0),
        ("max_freq", config.frequency_range.1),
        ("num_freqs", bins as f64),
    ];
    let times = (0..n).map(|i| i as f64).collect();
    Ok((times, frequencies, coefficients, metadata))
}

/// The signal without its negative frequencies; the real part is the signal
fn compute_analytic_signal(signal: &[f64]) -> FFTResult<Vec<Complex64>> {
    let n = signal.len();
    let mut spectrum = spectrum_of(signal)?;
    for (k, value) in spectrum.iter_mut().enumerate().skip(1) {
        if 2 * k < n {
            *value *= 2.0;
        } else if 2 * k > n {
            *value = Complex64::new(0.0, 0.0);
        }
    }
    ifft(&spectrum, None)
}

/// Compute the Wigner-Ville distribution
///
/// ```text
/// W(t, f) = ∫ z(t + τ/2) · z*(t - τ/2) · exp(-j·2π·f·τ) dτ
/// ```
///
/// with the analytic signal z, for even τ with |τ/2| up to `lags`, and averaged over
/// `smoothing` samples to both sides.
fn wigner_ville(signal: &[f64], lags: usize, smoothing: usize) -> FFTResult<Parts> {
    let n = signal.len();
    if n < 2 {
        return Err(FFTError::ValueError(
            "Signal too short for the Wigner-Ville distribution".to_string(),
        ));
    }
    let z = compute_analytic_signal(signal)?;
    let bins = n / 2 + 1;
    let mut coefficients = Array2::zeros((n, bins));
    for (t, mut row) in coefficients.rows_mut().into_iter().enumerate() {
        let first = t.saturating_sub(smoothing);
        let last = t.saturating_add(smoothing).min(n - 1);
        let mut kernel = vec![Complex64::new(0.0, 0.0); n];
        for middle in first..=last {
            for half in 0..=lags.min(middle).min(n - 1 - middle) {
                let value = z[middle + half] * z[middle - half].conj();
                // τ = 2 half, modulo n because only the frequencies k/n are needed
                let index = 2 * half % n;
                kernel[index] += value;
                if half > 0 {
                    kernel[(n - index) % n] += value.conj();
                }
            }
        }
        let scale = 2.0 / (last - first + 1) as f64;
        row.iter_mut()
            .zip(fft(&kernel, None)?)
            .for_each(|(r, v)| *r = v * scale);
    }
    let metadata = vec![
        ("nfft", n as f64),
        ("lag_half", lags.min(n / 2) as f64),
        ("time_half", smoothing as f64),
    ];
    Ok((
        (0..n).map(|i| i as f64).collect(),
        (0..bins).map(|k| k as f64 / n as f64).collect(),
        coefficients,
        metadata,
    ))
}

/// Calculate the spectrogram (magnitude squared of STFT)
pub fn spectrogram<T>(
    signal: &[T],
    config: &TFConfig,
    sample_rate: Option<f64>,
) -> FFTResult<(Vec<f64>, Vec<f64>, Array2<f64>)>
where
    T: NumCast + Copy + Debug,
{
    power_of(signal, config, TFTransform::STFT, sample_rate)
}

/// Calculate the scalogram (magnitude squared of CWT)
pub fn scalogram<T>(
    signal: &[T],
    config: &TFConfig,
    sample_rate: Option<f64>,
) -> FFTResult<(Vec<f64>, Vec<f64>, Array2<f64>)>
where
    T: NumCast + Copy + Debug,
{
    power_of(signal, config, TFTransform::CWT, sample_rate)
}

fn power_of<T>(
    signal: &[T],
    config: &TFConfig,
    transform_type: TFTransform,
    sample_rate: Option<f64>,
) -> FFTResult<(Vec<f64>, Vec<f64>, Array2<f64>)>
where
    T: NumCast + Copy + Debug,
{
    let config = TFConfig {
        transform_type,
        ..config.clone()
    };
    let result = time_frequency_transform(signal, &config, sample_rate)?;
    let power = result.coefficients.mapv(|c| c.norm_sqr());
    Ok((result.times, result.frequencies, power))
}

/// Extract ridge (maximum energy path) from a time-frequency representation
///
/// Returns the time and the frequency with the largest coefficient for every time.
pub fn extract_ridge(tf_result: &TFResult) -> Vec<(f64, f64)> {
    let rows_are_frequencies = matches!(
        tf_result.transform_type,
        TFTransform::CWT | TFTransform::SynchrosqueezedWT
    );
    let by_time = if rows_are_frequencies {
        tf_result.coefficients.t()
    } else {
        tf_result.coefficients.view()
    };
    by_time
        .rows()
        .into_iter()
        .zip(&tf_result.times)
        .filter_map(|(row, &time)| {
            row.iter()
                .zip(&tf_result.frequencies)
                .max_by(|(a, _), (b, _)| a.norm_sqr().total_cmp(&b.norm_sqr()))
                .map(|(_, &frequency)| (time, frequency))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stft() {
        // Create a test signal (sine wave)
        let sample_rate = 1000.0;
        let duration = 1.0;
        let n = (sample_rate * duration) as usize;
        let freq = 100.0;

        let mut signal = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sample_rate;
            signal.push((2.0 * std::f64::consts::PI * freq * t).sin());
        }

        // Create STFT configuration
        let config = TFConfig {
            transform_type: TFTransform::STFT,
            window_size: 256,
            hop_size: 128,
            window_function: WindowFunction::Hamming,
            zero_padding: 1,
            max_size: 1024, // Limit for testing
            ..Default::default()
        };

        // Compute STFT
        let result = time_frequency_transform(&signal, &config, Some(sample_rate))
            .expect("Operation failed");

        // Check dimensions
        assert!(!result.times.is_empty());
        assert!(!result.frequencies.is_empty());
        assert_eq!(
            result.coefficients.dim(),
            (result.times.len(), result.frequencies.len())
        );

        // Check if peak frequency is close to the input frequency
        let mut peak_bin = 0;
        let mut max_energy = 0.0;

        // Use the middle frame
        let mid_frame = result.times.len() / 2;
        for (bin, _) in result.frequencies.iter().enumerate() {
            let energy = result.coefficients[[mid_frame, bin]].norm_sqr();
            if energy > max_energy {
                max_energy = energy;
                peak_bin = bin;
            }
        }

        let peak_freq = result.frequencies[peak_bin];
        assert!((peak_freq - freq).abs() < 10.0); // Allow some margin due to frequency resolution
    }

    #[test]
    fn test_cwt() {
        // Create a test signal (sine wave)
        let sample_rate = 1000.0;
        let duration = 0.5; // Shorter duration for faster testing
        let n = (sample_rate * duration) as usize;
        let freq = 100.0;

        let mut signal = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sample_rate;
            signal.push((2.0 * std::f64::consts::PI * freq * t).sin());
        }

        // Create CWT configuration
        let config = TFConfig {
            transform_type: TFTransform::CWT,
            wavelet_type: WaveletType::Morlet,
            frequency_range: (50.0, 200.0),
            frequency_bins: 32,
            max_size: 512, // Limit for testing
            ..Default::default()
        };

        // Compute CWT
        let result = time_frequency_transform(&signal, &config, Some(sample_rate))
            .expect("Operation failed");

        assert_eq!(result.times.len(), signal.len());
        assert_eq!(result.frequencies.len(), 32);
        assert_eq!(result.coefficients.dim(), (32, n));

        // The step of the frequencies is 4.6 percent.
        for (time, frequency) in &extract_ridge(&result)[100..400] {
            assert!((frequency / freq - 1.0).abs() < 0.04, "{time}: {frequency}");
        }
    }
}

#[cfg(test)]
mod wvd_tests {
    use super::*;

    /// Helper: build a short dual-tone test signal
    fn dual_tone_signal(fs: f64, n: usize, f1: f64, f2: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (2.0 * std::f64::consts::PI * f1 * t).sin()
                    + (2.0 * std::f64::consts::PI * f2 * t).sin()
            })
            .collect()
    }

    #[test]
    fn test_wvd_basic_shape() {
        let n = 32;
        let signal = dual_tone_signal(256.0, n, 32.0, 96.0);
        let config = TFConfig {
            transform_type: TFTransform::WVD,
            max_size: n,
            ..Default::default()
        };
        let result =
            time_frequency_transform(&signal, &config, Some(256.0)).expect("WVD should succeed");

        assert_eq!(result.transform_type, TFTransform::WVD);
        assert_eq!(result.times.len(), n);
        // One-sided spectrum: n/2 + 1 bins
        assert_eq!(result.frequencies.len(), n / 2 + 1);
        assert_eq!(result.coefficients.dim(), (n, n / 2 + 1));
    }

    #[test]
    fn test_wvd_is_real_for_real_signal() {
        // The autocorrelation kernel is Hermitian in the lag.
        let n = 16;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 4.0 * i as f64 / n as f64).sin())
            .collect();
        let config = TFConfig {
            transform_type: TFTransform::WVD,
            max_size: n,
            ..Default::default()
        };
        let result = time_frequency_transform(&signal, &config, None).expect("WVD should succeed");

        for value in &result.coefficients {
            assert!(value.im.abs() < 1e-12, "{value}");
        }
    }

    #[test]
    fn test_spwvd_basic_shape() {
        let n = 32;
        let signal = dual_tone_signal(256.0, n, 32.0, 96.0);
        let config = TFConfig {
            transform_type: TFTransform::SPWVD,
            max_size: n,
            window_size: 8,
            hop_size: 2,
            ..Default::default()
        };
        let result =
            time_frequency_transform(&signal, &config, Some(256.0)).expect("SPWVD should succeed");

        assert_eq!(result.transform_type, TFTransform::SPWVD);
        assert_eq!(result.times.len(), n);
        assert_eq!(result.frequencies.len(), n / 2 + 1);
        assert_eq!(result.coefficients.dim(), (n, n / 2 + 1));
    }

    #[test]
    fn test_analytic_signal_length() {
        let sig = vec![1.0, 0.0, -1.0, 0.0];
        let analytic = super::compute_analytic_signal(&sig).expect("should succeed");
        assert_eq!(analytic.len(), sig.len());
        for n in [7, 8, 9] {
            let angle = |i: usize| 2.0 * PI * 3.0 * i as f64 / n as f64;
            let sig: Vec<f64> = (0..n).map(|i| angle(i).cos()).collect();
            let analytic = super::compute_analytic_signal(&sig).expect("should succeed");
            for (i, value) in analytic.iter().enumerate() {
                assert!((value - Complex64::cis(angle(i))).norm() < 1e-14, "{n} {i}");
            }
        }
    }
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    fn config(transform_type: TFTransform) -> TFConfig {
        TFConfig {
            transform_type,
            window_size: 64,
            hop_size: 16,
            ..Default::default()
        }
    }

    /// Nothing is cut beyond the former limits of 1024 samples, 32 scales, 500 times, ...
    #[test]
    fn long_signals() {
        let n = 3000;
        let fs = 1000.0;
        let signal: Vec<f64> = (0..n).map(|i| (2.0 * PI * 0.1 * i as f64).sin()).collect();
        for (transform_type, times) in [
            (TFTransform::STFT, (n - 64) / 16 + 1),
            (TFTransform::ReassignedSpectrogram, (n - 64) / 16 + 1),
            (TFTransform::CWT, n),
            (TFTransform::SynchrosqueezedWT, n),
        ] {
            let result = time_frequency_transform(&signal, &config(transform_type), Some(fs))
                .expect("valid configuration");
            let ridge = extract_ridge(&result);
            assert_eq!(ridge.len(), times);
            for (time, frequency) in &ridge[5..times - 5] {
                assert!((frequency / 100.0 - 1.0).abs() < 0.1, "{time} {frequency}");
            }
            let limited = TFConfig {
                max_size: 1024,
                ..config(transform_type)
            };
            assert!(time_frequency_transform(&signal, &limited, Some(fs)).is_err());
        }
    }

    /// The sum of the signal times the wavelet
    #[test]
    fn cwt_in_the_time_domain() {
        let n = 400;
        // Zero at the ends
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 - 190.0;
                (-(t / 30.0).powi(2)).exp() * (0.5 * t + 0.002 * t * t).cos()
            })
            .collect();
        let morlet = |x: f64| Complex64::from_polar(PI.powf(-0.25) * (-x * x / 2.0).exp(), 6.0 * x);
        let hat = |x: f64| {
            let norm = 2.0 / (3.0_f64.sqrt() * PI.powf(0.25));
            Complex64::new(norm * (1.0 - x * x) * (-x * x / 2.0).exp(), 0.0)
        };
        // 2^4 4! / sqrt(pi 8!) (1 - ix)^-5
        let paul = |x: f64| Complex64::new(1.0, -x).powi(-5) * (384.0 / (PI * 40320.0).sqrt());
        type Wavelet<'a> = &'a dyn Fn(f64) -> Complex64;
        for (wavelet_type, peak, wavelet, tolerance) in [
            (WaveletType::Morlet, 6.0, &morlet as Wavelet, 1e-7),
            (WaveletType::MexicanHat, 2.0_f64.sqrt(), &hat, 1e-10),
            (WaveletType::DOG, 2.0_f64.sqrt(), &hat, 1e-10),
            (WaveletType::Paul, 4.0, &paul, 2e-3),
        ] {
            let config = TFConfig {
                wavelet_type,
                frequency_range: (0.03, 0.1),
                frequency_bins: 5,
                ..config(TFTransform::CWT)
            };
            let result = time_frequency_transform(&signal, &config, None).expect("valid");
            for (i, frequency) in result.frequencies.iter().enumerate() {
                let scale = peak / (2.0 * PI * frequency);
                for t in (100..300).step_by(7) {
                    let expected: Complex64 = (0..n)
                        .map(|j| {
                            signal[j] * wavelet((j as f64 - t as f64) / scale).conj() / scale.sqrt()
                        })
                        .sum();
                    let error = (result.coefficients[[i, t]] - expected).norm();
                    assert!(
                        error < tolerance,
                        "{wavelet_type:?} {frequency} {t}: {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn reassignment_collects_the_energy() {
        let n = 1000;
        // Exactly in the middle between two frequencies of the STFT, and a pulse
        let frequency = 10.5 / 64.0;
        let tone: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * frequency * i as f64).cos())
            .collect();
        let config = TFConfig {
            zero_padding: 8,
            hop_size: 1,
            // The image at the negative frequency is out of reach of its side lobes.
            window_function: WindowFunction::Blackman,
            ..config(TFTransform::ReassignedSpectrogram)
        };
        let result = time_frequency_transform(&tone, &config, None).expect("valid");
        let plain = TFConfig {
            transform_type: TFTransform::STFT,
            ..config.clone()
        };
        let (_, _, power) = spectrogram(&tone, &plain, None).expect("valid");
        let total: f64 = result.coefficients.iter().map(|c| c.re).sum();
        assert!((total / power.sum() - 1.0).abs() < 1e-12);
        let near: f64 = result.coefficients.column(84).iter().map(|c| c.re).sum();
        assert_eq!(result.frequencies[84], frequency);
        assert!(near / total > 0.99, "{}", near / total);

        let mut pulse = vec![0.0; n];
        pulse[500] = 1.0;
        let result = time_frequency_transform(&pulse, &config, None).expect("valid");
        for (time, row) in result.times.iter().zip(result.coefficients.rows()) {
            let energy: f64 = row.iter().map(|c| c.re).sum();
            // The middle of a window of 64 samples is between two samples. Without the
            // reassignment 64 rows have energy.
            assert!(
                energy == 0.0 || (time - 500.0).abs() <= 0.5,
                "{time}: {energy}"
            );
        }
    }

    #[test]
    fn synchrosqueezing_gives_back_the_signal() {
        let n = 1024;
        let parts = [(0.03125, 1.0), (0.1875, 0.5)];
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                parts
                    .iter()
                    .map(|(f, a)| a * (2.0 * PI * f * i as f64).cos())
                    .sum()
            })
            .collect();
        let config = TFConfig {
            frequency_range: (0.005, 0.45),
            frequency_bins: 200,
            ..config(TFTransform::SynchrosqueezedWT)
        };
        let result = time_frequency_transform(&signal, &config, None).expect("valid");
        for t in [0, 300, 777] {
            for (frequency, amplitude) in parts {
                let sum: Complex64 = result
                    .frequencies
                    .iter()
                    .zip(result.coefficients.column(t))
                    .filter(|(f, _)| (*f / frequency - 1.0).abs() < 0.03)
                    .map(|(_, v)| v)
                    .sum();
                let angle = 2.0 * PI * frequency * t as f64;
                let expected = Complex64::from_polar(amplitude, angle);
                assert!(
                    (sum - expected).norm() < 1e-3,
                    "{t} {frequency}: {sum} {expected}"
                );
            }
        }
    }

    #[test]
    fn wigner_ville_distribution() {
        for n in [64, 65] {
            let fs = 100.0;
            let angle = |i: usize| 2.0 * PI * 12.0 * i as f64 / n as f64;
            let signal: Vec<f64> = (0..n).map(|i| angle(i).cos()).collect();
            let wvd = time_frequency_transform(&signal, &config(TFTransform::WVD), Some(fs))
                .expect("valid");
            for (k, f) in wvd.frequencies.iter().enumerate() {
                assert!((f - k as f64 * fs / n as f64).abs() < 1e-12);
            }
            // The sum over the lags for an oscillation is twice their number.
            for t in 0..n {
                let lags = 2 * t.min(n - 1 - t) + 1;
                let value = wvd.coefficients[[t, 12]];
                assert!((value.re - 2.0 * lags as f64).abs() < 1e-10, "{t}: {value}");
            }
            for (_, frequency) in &extract_ridge(&wvd)[10..n - 10] {
                assert!((frequency - 12.0 * fs / n as f64).abs() < 1e-12);
            }

            let smooth = TFConfig {
                window_size: 16,
                hop_size: 3,
                ..config(TFTransform::SPWVD)
            };
            let spwvd = time_frequency_transform(&signal, &smooth, Some(fs)).expect("valid");
            // 17 lags, and the whole average is free of the ends
            for t in 11..n - 11 {
                let value = spwvd.coefficients[[t, 12]];
                assert!((value.re - 34.0).abs() < 1e-10, "{t}: {value}");
            }
        }
    }

    #[test]
    fn invalid_arguments() {
        let signal = vec![1.0; 100];
        for invalid in [
            TFConfig {
                window_size: 101,
                ..config(TFTransform::STFT)
            },
            TFConfig {
                hop_size: 0,
                ..config(TFTransform::STFT)
            },
            TFConfig {
                zero_padding: 0,
                ..config(TFTransform::ReassignedSpectrogram)
            },
            TFConfig {
                frequency_range: (0.1, 0.6),
                ..config(TFTransform::CWT)
            },
            TFConfig {
                frequency_range: (0.0, 0.4),
                ..config(TFTransform::SynchrosqueezedWT)
            },
        ] {
            let result = time_frequency_transform(&signal, &invalid, None);
            assert!(result.is_err(), "{invalid:?}");
        }
        assert!(time_frequency_transform(&[1.0], &config(TFTransform::WVD), None).is_err());
        assert!(time_frequency_transform(&signal, &config(TFTransform::STFT), Some(0.0)).is_err());
    }
}
