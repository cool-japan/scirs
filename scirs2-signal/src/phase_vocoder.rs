// Phase vocoder implementation for time stretching and pitch shifting
//
// This module provides functions for time-scale modification and pitch shifting
// of audio signals using the phase vocoder technique. The phase vocoder works
// in the frequency domain, using the short-time Fourier transform (STFT) to
// analyze and modify signals while preserving their spectral characteristics.

use crate::error::{SignalError, SignalResult};
use crate::lombscargle_enhanced::WindowType;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast};
use std::f64::consts::PI;

use std::fmt::Debug;

#[allow(unused_imports)]
// Arrays are not used directly in this file
/// Phase vocoder configuration options
#[derive(Debug, Clone)]
pub struct PhaseVocoderConfig {
    /// Window size for STFT
    pub window_size: usize,
    /// Hop size for original signal
    pub hop_size: usize,
    /// Time stretch factor (>1.0 slows down, <1.0 speeds up)
    pub time_stretch: f64,
    /// Pitch shift factor in semitones (12 = octave up, -12 = octave down)
    pub pitch_shift: Option<f64>,
    /// Preserve formants during pitch shifting
    pub preserve_formants: bool,
    /// Window function (default is "hann")
    pub window: String,
    /// Enable phase locking for transient preservation
    pub phase_locking: bool,
}

impl Default for PhaseVocoderConfig {
    fn default() -> Self {
        Self {
            window_size: 2048,
            hop_size: 512,
            time_stretch: 1.0,
            pitch_shift: None,
            preserve_formants: false,
            window: WindowType::Hann.to_string(),
            phase_locking: true,
        }
    }
}

/// Process a signal using the phase vocoder algorithm
///
/// The phase vocoder uses the short-time Fourier transform (STFT) to analyze
/// a signal, manipulate its time-frequency representation, and synthesize a
/// modified signal that preserves spectral characteristics while changing
/// the time scale or pitch.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `config` - Phase vocoder configuration
///
/// # Returns
///
/// * Output signal with modified time scale and/or pitch
///
/// # Examples
///
/// ```
/// use scirs2_signal::phase_vocoder::{phase_vocoder, PhaseVocoderConfig};
/// use std::f64::consts::PI;
///
/// // Generate a simple test signal (a sine wave)
/// let n = 48000; // 1 second at 48kHz
/// let freq = 440.0; // 440 Hz (A4 note)
/// let signal: Vec<f64> = (0..n)
///     .map(|i| (2.0 * PI * freq * i as f64 / 48000.0).sin())
///     .collect();
///
/// // Create a configuration to slow down by factor of 2.0
/// let mut config = PhaseVocoderConfig::default();
/// config.time_stretch = 2.0;
///
/// // Apply phase vocoder
/// let result = phase_vocoder(&signal, &config).expect("Operation failed");
///
/// // Basic verification - function should succeed
/// assert!(result.len() > 0);
/// ```
#[allow(dead_code)]
pub fn phase_vocoder<T>(signal: &[T], config: &PhaseVocoderConfig) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    if signal.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }
    if !(config.time_stretch > 0.0 && config.time_stretch.is_finite()) {
        return Err(SignalError::ValueError(
            "Time stretch factor must be positive".to_string(),
        ));
    }
    let x: Vec<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;
    let frames = Frames::new(config)?;
    let length = (x.len() as f64 * config.time_stretch).round() as usize;
    let Some(semitones) = config.pitch_shift else {
        return frames.stretch(&x, config.time_stretch, length);
    };
    let factor = 2.0_f64.powf(semitones / 12.0);
    if !(factor > 0.0 && factor.is_finite()) {
        return Err(SignalError::ValueError(format!(
            "Invalid pitch shift of {semitones} semitones"
        )));
    }
    // Reading a signal faster shifts its frequencies and shortens it
    let longer = (length as f64 * factor).ceil() as usize + 1;
    let stretched = frames.stretch(&x, config.time_stretch * factor, longer)?;
    let shifted = read_faster(&stretched, factor, length);
    if config.preserve_formants {
        let original = frames.stretch(&x, config.time_stretch, length)?;
        return frames.with_envelope_of(&shifted, &original);
    }
    Ok(shifted)
}

/// Short-time spectra around given samples and their overlap-add
struct Frames {
    window: Vec<f64>,
    hop: usize,
    phase_locking: bool,
}

impl Frames {
    fn new(config: &PhaseVocoderConfig) -> SignalResult<Self> {
        if config.window_size < 4 || config.hop_size == 0 || config.hop_size >= config.window_size {
            return Err(SignalError::ValueError(
                "The window needs at least 4 samples and the hop must be between 0 and its size"
                    .to_string(),
            ));
        }
        Ok(Self {
            window: create_window(&config.window, config.window_size)?,
            hop: config.hop_size,
            phase_locking: config.phase_locking,
        })
    }

    /// Spectrum of the frame with the middle at `centre`; the signal is 0 outside
    fn spectrum(&self, x: &[f64], centre: isize) -> SignalResult<Vec<Complex64>> {
        let size = self.window.len();
        let start = centre - (size / 2) as isize;
        let frame: Vec<f64> = (0..size)
            .map(|i| {
                let place = start + i as isize;
                let inside = place >= 0 && (place as usize) < x.len();
                if inside {
                    x[place as usize] * self.window[i]
                } else {
                    0.0
                }
            })
            .collect();
        Ok(scirs2_fft::rfft(&frame, Some(size))?)
    }

    /// Signal whose frames around the multiples `p` of the hop have the spectra `frame(p)`, in the sense of least squares
    /// (Griffin and Lim, IEEE Trans. ASSP 32, 236, 1984)
    fn overlap_add(
        &self,
        length: usize,
        mut frame: impl FnMut(isize) -> SignalResult<Vec<Complex64>>,
    ) -> SignalResult<Vec<f64>> {
        let (size, hop) = (self.window.len(), self.hop as isize);
        let half = (size / 2) as isize;
        let mut sum = vec![0.0; length];
        let mut weight = vec![0.0; length];
        let last = (length as isize + half) / hop + 1;
        for p in -(size as isize / hop + 1)..=last {
            let values = scirs2_fft::irfft(&frame(p)?, Some(size))?;
            for (i, (value, w)) in values.iter().zip(&self.window).enumerate() {
                let place = p * hop - half + i as isize;
                if place >= 0 && (place as usize) < length {
                    sum[place as usize] += value * w;
                    weight[place as usize] += w * w;
                }
            }
        }
        if weight.iter().any(|w| *w < 1e-9) {
            return Err(SignalError::ValueError(
                "The hop is too large for the window".to_string(),
            ));
        }
        Ok(sum.iter().zip(&weight).map(|(s, w)| s / w).collect())
    }

    /// Change the duration by `ratio`
    ///
    /// The frames of the result have the distance `hop`, and so have the two frames of the signal whose phases are
    /// compared: the phase goes on by their difference, which needs no unwrapping. With phase locking, the bins around a
    /// peak keep their phases relative to it (Laroche and Dolson, IEEE Trans. Speech Audio Process. 7, 323, 1999).
    fn stretch(&self, x: &[f64], ratio: f64, length: usize) -> SignalResult<Vec<f64>> {
        let centre = |p: isize| ((p * self.hop as isize) as f64 / ratio).round() as isize;
        // Number of frames until the window has passed over an onset
        let onset = (self.window.len() as f64 * ratio / self.hop as f64).ceil() as isize;
        let pair = |p: isize| -> SignalResult<(Vec<Complex64>, Vec<Complex64>)> {
            let here = self.spectrum(x, centre(p))?;
            Ok((here, self.spectrum(x, centre(p) - self.hop as isize)?))
        };
        let steps = |here: &[Complex64], before: &[Complex64]| -> Vec<f64> {
            let products = here.iter().zip(before).map(|(a, b)| a * b.conj());
            products.map(|z| z.arg()).collect()
        };
        // None after a silent frame
        let mut phases: Option<Vec<f64>> = None;
        self.overlap_add(length, |p| {
            let (here, before) = pair(p)?;
            if here.iter().all(|z| z.norm_sqr() == 0.0) {
                phases = None;
                return Ok(here);
            }
            let next: Vec<f64> = if let Some(phases) = &phases {
                let steps = steps(&here, &before);
                phases.iter().zip(steps).map(|(p, step)| p + step).collect()
            } else {
                // The bins of a sound have the right relation when it fills the window: from there the phases are followed
                // backwards
                let mut start: Vec<f64> = self
                    .spectrum(x, centre(p + onset))?
                    .iter()
                    .map(|z| z.arg())
                    .collect();
                for later in p + 1..=p + onset {
                    let (here, before) = pair(later)?;
                    for (phase, step) in start.iter_mut().zip(steps(&here, &before)) {
                        *phase -= step;
                    }
                }
                start
            };
            let turned: Vec<Complex64> = if self.phase_locking {
                let owner = nearest_peaks(&here);
                here.iter()
                    .zip(&owner)
                    .map(|(z, &peak)| z * Complex64::from_polar(1.0, next[peak] - here[peak].arg()))
                    .collect()
            } else {
                here.iter()
                    .zip(&next)
                    .map(|(z, phase)| Complex64::from_polar(z.norm(), *phase))
                    .collect()
            };
            let angles = turned
                .iter()
                .zip(&next)
                .map(|(z, p)| if z.norm_sqr() > 0.0 { z.arg() } else { *p })
                .collect();
            phases = Some(angles);
            Ok(turned)
        })
    }

    /// Give the spectra of `x` the envelopes of the ones of `reference`
    fn with_envelope_of(&self, x: &[f64], reference: &[f64]) -> SignalResult<Vec<f64>> {
        let width = 20.min(self.window.len() / 8).max(1);
        self.overlap_add(x.len(), |p| {
            let centre = p * self.hop as isize;
            let mut spectrum = self.spectrum(x, centre)?;
            let present = compute_spectral_envelope(&spectrum, width);
            let wanted = compute_spectral_envelope(&self.spectrum(reference, centre)?, width);
            // Where the spectrum is nearly empty there is nothing to amplify but noise
            let floor = 1e-3 * present.iter().copied().fold(0.0, f64::max);
            for (k, z) in spectrum.iter_mut().enumerate() {
                if present[k] > floor {
                    *z *= wanted[k] / present[k];
                }
            }
            Ok(spectrum)
        })
    }
}

/// For each bin the peak of the magnitude to which it belongs; the borders are the minima between peaks
fn nearest_peaks(spectrum: &[Complex64]) -> Vec<usize> {
    let size: Vec<f64> = spectrum.iter().map(|z| z.norm()).collect();
    let n = size.len();
    let peaks: Vec<usize> = (0..n)
        .filter(|&k| {
            let around = k.saturating_sub(2)..(k + 3).min(n);
            around.into_iter().all(|j| {
                if j < k {
                    size[j] < size[k]
                } else {
                    size[j] <= size[k]
                }
            })
        })
        .collect();
    let mut owner = vec![peaks.first().copied().unwrap_or(0); n];
    for pair in peaks.windows(2) {
        let (low, high) = (pair[0], pair[1]);
        let valley = (low..=high).min_by(|&a, &b| size[a].total_cmp(&size[b]));
        owner[valley.unwrap_or(low)..].fill(high);
        owner[low] = low;
    }
    owner
}

/// Values at the multiples of `factor`, without the frequencies that would be reflected
fn read_faster(x: &[f64], factor: f64, length: usize) -> Vec<f64> {
    const LOBES: f64 = 32.0;
    let cutoff = (1.0 / factor).min(1.0);
    let reach = LOBES / cutoff;
    (0..length)
        .map(|i| {
            let place = i as f64 * factor;
            let first = (place - reach).ceil().max(0.0) as usize;
            let last = ((place + reach).floor() as usize + 1).min(x.len());
            (first..last)
                .map(|k| {
                    let distance = place - k as f64;
                    let angle = PI * cutoff * distance;
                    let sinc = if angle.abs() < 1e-9 {
                        1.0
                    } else {
                        angle.sin() / angle
                    };
                    let window = (0.5 * PI * distance / reach).cos().powi(2);
                    x[k] * cutoff * sinc * window
                })
                .sum()
        })
        .collect()
}

/// Root mean square of the magnitudes around each bin, with weights that fall to 0 at the distance `width + 1`
fn compute_spectral_envelope(frame: &[Complex64], width: usize) -> Vec<f64> {
    let weight = |d: usize| (0.5 * PI * d as f64 / (width + 1) as f64).cos().powi(2);
    (0..frame.len())
        .map(|i| {
            let range = i.saturating_sub(width)..(i + width + 1).min(frame.len());
            let (mut sum, mut total) = (0.0, 0.0);
            for k in range {
                let w = weight(k.abs_diff(i));
                sum += w * frame[k].norm_sqr();
                total += w;
            }
            (sum / total).sqrt()
        })
        .collect()
}

/// Create a window function
///
/// # Arguments
///
/// * `window_type` - Window type (e.g., "hann", "hamming", "blackman")
/// * `length` - Window length
///
/// # Returns
///
/// * Window function values
#[allow(dead_code)]
fn create_window(windowtype: &str, length: usize) -> SignalResult<Vec<f64>> {
    if length == 0 {
        return Err(SignalError::ValueError(
            "Window length must be positive".to_string(),
        ));
    }

    let mut window = vec![0.0; length];

    match windowtype.to_lowercase().as_str() {
        "hann" => {
            window.iter_mut().enumerate().for_each(|(n, w)| {
                *w = 0.5 * (1.0 - (2.0 * PI * n as f64 / (length - 1) as f64).cos());
            });
        }
        "hamming" => {
            window.iter_mut().enumerate().for_each(|(n, w)| {
                *w = 0.54 - 0.46 * (2.0 * PI * n as f64 / (length - 1) as f64).cos();
            });
        }
        "blackman" => {
            window.iter_mut().enumerate().for_each(|(n, w)| {
                *w = 0.42 - 0.5 * (2.0 * PI * n as f64 / (length - 1) as f64).cos()
                    + 0.08 * (4.0 * PI * n as f64 / (length - 1) as f64).cos();
            });
        }
        "rectangular" | "boxcar" => {
            window.iter_mut().for_each(|w| {
                *w = 1.0;
            });
        }
        _ => {
            return Err(SignalError::ValueError(format!(
                "Unknown window _type: {}",
                windowtype
            )));
        }
    }

    Ok(window)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    #[test]
    fn test_phase_vocoder_time_stretch() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a much smaller test signal to prevent numerical issues
        let sample_rate = 1000; // Reduced sample rate
        let duration = 0.1; // Shorter duration
        let n = (sample_rate as f64 * duration) as usize;
        let freq = 10.0; // Lower frequency

        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / sample_rate as f64).sin())
            .collect();

        // Create config for time stretching with mild settings
        let config = PhaseVocoderConfig {
            time_stretch: 1.5, // Lower stretch factor
            window_size: 32,   // Tiny window size
            hop_size: 8,       // Tiny hop size
            ..Default::default()
        };

        // Just test that the function runs without errors
        let result = phase_vocoder(&signal, &config).expect("Operation failed");

        // Since the phase vocoder algorithm's specific output length can vary with
        // different implementations, window sizes, etc., we just check that we got some output
        assert!(!result.is_empty(), "Expected non-empty result");

        // Ideally, we'd test specific audio quality metrics, but that's beyond
        // the scope of a basic unit test
    }

    #[test]
    fn test_create_window() {
        // Test Hann window
        let n = 11;
        let hann = create_window("hann", n).expect("Operation failed");

        // Check that window has correct length
        assert_eq!(hann.len(), n);

        // Check symmetry
        for i in 0..n / 2 {
            assert_relative_eq!(hann[i], hann[n - 1 - i], epsilon = 1e-10);
        }

        // Check endpoints
        assert_relative_eq!(hann[0], 0.0, epsilon = 1e-10);
        assert_relative_eq!(hann[n - 1], 0.0, epsilon = 1e-10);

        // Check midpoint
        assert_relative_eq!(hann[n / 2], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn reading_faster() {
        let x: Vec<f64> = (0..400).map(|i| (0.4 * i as f64).sin()).collect();
        for factor in [0.5, 0.8, 1.0, 1.5, 2.7] {
            let length = (300.0 / factor) as usize;
            let found = read_faster(&x, factor, length);
            let first = (90.0 / factor) as usize;
            for i in first..length {
                let expected = (0.4 * factor * i as f64).sin();
                assert!((found[i] - expected).abs() < 1e-3, "{factor} {i}");
            }
        }
    }

    fn configured(stretch: f64, pitch: Option<f64>, locking: bool) -> PhaseVocoderConfig {
        PhaseVocoderConfig {
            window_size: 256,
            hop_size: 48,
            time_stretch: stretch,
            pitch_shift: pitch,
            phase_locking: locking,
            ..Default::default()
        }
    }

    #[test]
    fn nothing_to_change() {
        let x = crate::prediction_error::tests::noise(1000, 6);
        for locking in [false, true] {
            for pitch in [None, Some(0.0)] {
                let found = phase_vocoder(&x, &configured(1.0, pitch, locking)).expect("signal");
                assert_eq!(found.len(), 1000);
                assert!(found.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-11));
            }
        }
    }

    /// A sinusoid of the expected frequency and amplitude is left
    #[test]
    fn sinusoids_are_stretched_and_shifted() {
        let x: Vec<f64> = (0..4000).map(|i| (0.31 * i as f64).sin()).collect();
        for locking in [false, true] {
            for (stretch, pitch) in [
                (0.6, None),
                (1.37, None),
                (2.0, None),
                (1.0, Some(7.0)),
                (1.0, Some(-5.0)),
                (1.5, Some(3.0)),
            ] {
                let found =
                    phase_vocoder(&x, &configured(stretch, pitch, locking)).expect("signal");
                assert_eq!(found.len(), (4000.0 * stretch).round() as usize);
                let frequency = 0.31 * 2.0_f64.powf(pitch.unwrap_or(0.0) / 12.0);
                let middle = &found[500..found.len() - 500];
                let columns = [f64::cos, f64::sin].map(|part: fn(f64) -> f64| -> Vec<f64> {
                    (0..middle.len())
                        .map(|i| part(frequency * i as f64))
                        .collect()
                });
                let (fit, _) = crate::prediction_error::least_squares(&columns, middle);
                let amplitude = fit[0].hypot(fit[1]);
                assert!(
                    (amplitude - 1.0).abs() < 0.01,
                    "{locking} {stretch} {pitch:?} {amplitude}"
                );
                let worst = (0..middle.len())
                    .map(|i| (middle[i] - fit[0] * columns[0][i] - fit[1] * columns[1][i]).abs())
                    .fold(0.0, f64::max);
                assert!(worst < 0.03, "{locking} {stretch} {pitch:?} {worst}");
            }
        }
    }

    /// The maximum of the spectrum's envelope stays where it was
    #[test]
    fn formants_stay() {
        let bump = |f: f64| (-((f - 0.8) / 0.25).powi(2)).exp();
        let x: Vec<f64> = (0..6000)
            .map(|i| {
                (1..40)
                    .map(|k| 0.07 * k as f64)
                    .map(|f| bump(f) * (f * i as f64).sin())
                    .sum()
            })
            .collect();
        let centre = |x: &[f64]| {
            let spectrum = scirs2_fft::rfft(&x[1000..5096], Some(4096)).expect("fft");
            let powers = spectrum.iter().map(|z| z.norm_sqr()).enumerate();
            let (sum, moment) = powers.fold((0.0, 0.0), |(s, m), (k, p)| (s + p, m + p * k as f64));
            2.0 * PI * moment / sum / 4096.0
        };
        let before = centre(&x);
        for semitones in [4.0, -4.0] {
            // The harmonics must be resolved
            let mut config = PhaseVocoderConfig {
                window_size: 1024,
                hop_size: 128,
                ..configured(1.0, Some(semitones), true)
            };
            let factor = 2.0_f64.powf(semitones / 12.0);
            let moved = centre(&phase_vocoder(&x, &config).expect("signal"));
            assert!((moved / before - factor).abs() < 0.03, "{moved} {before}");
            config.preserve_formants = true;
            let kept = centre(&phase_vocoder(&x, &config).expect("signal"));
            assert!((kept / before - 1.0).abs() < 0.05, "{kept} {before}");
        }
    }
}
