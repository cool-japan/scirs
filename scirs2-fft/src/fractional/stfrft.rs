//! Short-Time Fractional Fourier Transform (STFRFT) and Discrete FrFT.
//!
//! # Discrete Fractional Fourier Transform (DFrFT)
//!
//! The DFrFT of order α is the α-th power of the DFT matrix divided by √n. The
//! eigenvectors are those of a real symmetric matrix that commutes with the DFT:
//!
//! ```text
//! T[j,j]   = 2 cos(2πj/N)
//! T[j,j±1] = 1            (also in the corners)
//! ```
//!
//! Sorted by decreasing eigenvalue of T they have 0, 1, 2, ... sign changes, like the
//! Hermite functions, and the eigenvalues `(−i)^k` of the DFT. For even N the number
//! N − 1 is left out and N taken instead. Powers add up, and keep the energy.
//!
//! # Short-Time FrFT (STFRFT)
//!
//! STFRFT computes the DFrFT on overlapping windowed segments, producing a
//! 2-D time-fractional-frequency representation analogous to the STFT spectrogram.

use std::f64::consts::PI;

use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::Complex64;

use crate::dft_power;
use crate::error::{FFTError, FFTResult};

// ── Window type ───────────────────────────────────────────────────────────────

/// Window function to apply to each segment before the DFrFT.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum WindowType {
    /// Gaussian window: `w[n] = exp(-0.5 (n - (L-1)/2)^2 / sigma^2)`, sigma = L/6.
    Gaussian,
    /// Hamming window: 0.54 − 0.46 cos(2πn/(L−1)).
    Hamming,
    /// Hann window: 0.5 (1 − cos(2πn/(L−1))).
    Hann,
    /// Blackman window: 0.42 − 0.5 cos(2πn/(L−1)) + 0.08 cos(4πn/(L−1)).
    Blackman,
    /// Rectangular (boxcar) window: all ones.
    Rectangular,
}

impl WindowType {
    /// Evaluate the window at all sample positions for a window of `size` samples.
    pub fn samples(&self, size: usize) -> Vec<f64> {
        if size == 1 {
            return vec![1.0];
        }
        let l = size as f64;
        match self {
            WindowType::Gaussian => {
                let sigma = l / 6.0;
                let centre = (l - 1.0) / 2.0;
                (0..size)
                    .map(|n| {
                        let x = (n as f64 - centre) / sigma;
                        (-0.5 * x * x).exp()
                    })
                    .collect()
            }
            WindowType::Hamming => (0..size)
                .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f64 / (l - 1.0)).cos())
                .collect(),
            WindowType::Hann => (0..size)
                .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f64 / (l - 1.0)).cos()))
                .collect(),
            WindowType::Blackman => (0..size)
                .map(|n| {
                    let t = 2.0 * PI * n as f64 / (l - 1.0);
                    0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos()
                })
                .collect(),
            WindowType::Rectangular => vec![1.0; size],
        }
    }
}

// ── STFRFT config & result ────────────────────────────────────────────────────

/// Configuration for the Short-Time Fractional Fourier Transform.
#[derive(Debug, Clone)]
pub struct StfrftConfig {
    /// Fractional order α ∈ [0, 4]. α=0: identity, α=1: FFT, α=2: time-reversal.
    pub alpha: f64,
    /// Length of each analysis window in samples. Default: 256.
    pub window_size: usize,
    /// Number of samples to advance between consecutive frames. Default: 64.
    pub hop_size: usize,
    /// Window function applied to each frame before the DFrFT. Default: Gaussian.
    pub window_type: WindowType,
    /// If `true`, zero-pad signal to the next power-of-two before framing.
    /// Currently unused; reserved for future use.
    pub oversample: bool,
}

impl Default for StfrftConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            window_size: 256,
            hop_size: 64,
            window_type: WindowType::Gaussian,
            oversample: false,
        }
    }
}

/// Output of [`stfrft`].
#[derive(Debug, Clone)]
pub struct StfrftResult {
    /// Complex STFRFT coefficients, shape `[n_frames, window_size]`.
    pub coefficients: Array2<Complex64>,
    /// Time (in samples) of each frame centre.
    pub time_centers: Vec<f64>,
    /// Fractional frequency axis values (normalised: 0..1).
    pub fractional_freqs: Vec<f64>,
    /// The fractional order α used.
    pub alpha: f64,
    /// The window every frame was multiplied with.
    pub window: Vec<f64>,
}

// ── DFrFT ─────────────────────────────────────────────

/// Compute the Discrete Fractional Fourier Transform of order α.
///
/// The order 1 is the DFT divided by √n, the order 2 takes `x[k]` to `x[-k mod n]`.
/// The time grows with the third power of the length.
///
/// # Arguments
/// * `signal` – Complex input of arbitrary length.
/// * `alpha` – Fractional order; 4 is a period.
///
/// # Errors
/// Returns `FFTError` if the eigensolver fails.
///
/// # Examples
/// ```
/// use scirs2_fft::fractional::dfrft;
/// use scirs2_core::numeric::Complex64;
/// use approx::assert_relative_eq;
///
/// let n = 8;
/// let signal: Vec<Complex64> = (0..n)
///     .map(|i| Complex64::new(if i == 0 { 1.0 } else { 0.0 }, 0.0))
///     .collect();
///
/// // α = 0 is the identity
/// let out = dfrft(&signal, 0.0).unwrap();
/// assert_relative_eq!(out[0].re, 1.0, epsilon = 1e-12);
/// ```
pub fn dfrft(signal: &[Complex64], alpha: f64) -> FFTResult<Vec<Complex64>> {
    dft_power::exact(signal, dft_power::checked(alpha)?)
}

// ── STFRFT ────────────────────────────────────────────────────────────────────

/// Compute the Short-Time Fractional Fourier Transform.
///
/// Slides a window over the signal, applies the DFrFT of order `config.alpha`
/// to each frame, and stacks the results into a 2-D array of shape
/// `[n_frames, window_size]`.
///
/// # Arguments
/// * `signal` – Real-valued input signal.
/// * `config` – STFRFT parameters.
///
/// # Returns
/// [`StfrftResult`] containing the coefficient matrix and axis labels.
///
/// # Errors
/// Returns `FFTError` if the signal is empty or DFrFT computation fails.
///
/// # Examples
/// ```no_run
/// use scirs2_fft::fractional::{StfrftConfig, stfrft};
/// use std::f64::consts::PI;
///
/// let n = 1024;
/// let signal: Vec<f64> = (0..n)
///     .map(|i| (2.0 * PI * 50.0 * i as f64 / n as f64).sin())
///     .collect();
/// let cfg = StfrftConfig { alpha: 1.0, window_size: 64, hop_size: 16, ..Default::default() };
/// let result = stfrft(&signal, &cfg).unwrap();
/// assert_eq!(result.coefficients.shape()[1], 64);
/// ```
pub fn stfrft(signal: &[f64], config: &StfrftConfig) -> FFTResult<StfrftResult> {
    let sig_len = signal.len();
    if sig_len == 0 {
        return Err(FFTError::ValueError("Signal must be non-empty".to_string()));
    }
    let win_size = config.window_size;
    if win_size == 0 {
        return Err(FFTError::ValueError("Window size must be > 0".to_string()));
    }
    let hop = config.hop_size;
    if hop == 0 {
        return Err(FFTError::ValueError("Hop size must be > 0".to_string()));
    }

    let window = config.window_type.samples(win_size);

    // Zero-pad signal so all frames are fully inside
    let n_frames = if sig_len <= win_size {
        1
    } else {
        (sig_len - win_size) / hop + 1
    };

    let mut coefficients = Array2::zeros((n_frames, win_size));
    let mut time_centers = Vec::with_capacity(n_frames);

    for frame_idx in 0..n_frames {
        let start = frame_idx * hop;
        let centre = start as f64 + win_size as f64 / 2.0;
        time_centers.push(centre);

        // Extract and window the frame
        let frame_complex: Vec<Complex64> = (0..win_size)
            .map(|i| {
                let sig_idx = start + i;
                let sample = if sig_idx < sig_len {
                    signal[sig_idx]
                } else {
                    0.0
                };
                Complex64::new(sample * window[i], 0.0)
            })
            .collect();

        // Apply DFrFT
        let dfrft_out = dfrft(&frame_complex, config.alpha)?;

        for (k, val) in dfrft_out.into_iter().enumerate() {
            coefficients[[frame_idx, k]] = val;
        }
    }

    let fractional_freqs: Vec<f64> = (0..win_size).map(|k| k as f64 / win_size as f64).collect();

    Ok(StfrftResult {
        coefficients,
        time_centers,
        fractional_freqs,
        alpha: config.alpha,
        window,
    })
}

/// Inverse Short-Time Fractional Fourier Transform via overlap-add.
///
/// Reconstructs the time-domain signal from an [`StfrftResult`] by applying
/// the inverse DFrFT (order −α) to each frame and overlap-adding the results. The
/// frames are weighted with the window, and the sum is divided by the sum of the
/// squared windows, so that unchanged coefficients give back the signal. Samples that
/// no frame covers, or only with a window value of zero, are zero.
///
/// # Arguments
/// * `result` – STFRFT coefficients as returned by [`stfrft`].
/// * `signal_length` – Expected output length in samples.
/// * `hop_size` – Hop size used during analysis (samples per frame advance).
///
/// # Returns
/// Reconstructed real-valued signal of length `signal_length`.
///
/// # Errors
/// Returns `FFTError` if `hop_size` is zero or if the window does not have the length
/// of the frames.
///
/// # Examples
/// ```no_run
/// use scirs2_fft::fractional::{StfrftConfig, stfrft, istfrft};
/// use std::f64::consts::PI;
///
/// let n = 512;
/// let signal: Vec<f64> = (0..n)
///     .map(|i| (2.0 * PI * 10.0 * i as f64 / n as f64).sin())
///     .collect();
/// let cfg = StfrftConfig { alpha: 0.5, window_size: 64, hop_size: 32, ..Default::default() };
/// let result = stfrft(&signal, &cfg).unwrap();
/// let reconstructed = istfrft(&result, n, cfg.hop_size).unwrap();
/// assert_eq!(reconstructed.len(), n);
/// ```
pub fn istfrft(
    result: &StfrftResult,
    signal_length: usize,
    hop_size: usize,
) -> FFTResult<Vec<f64>> {
    let n_frames = result.coefficients.shape()[0];
    let win_size = result.coefficients.shape()[1];
    let window = &result.window;
    if hop_size == 0 {
        return Err(FFTError::ValueError("Hop size must be > 0".to_string()));
    }
    if window.len() != win_size {
        return Err(FFTError::ValueError(format!(
            "The window has {} values for frames of {win_size}",
            window.len()
        )));
    }

    let mut output = vec![0.0_f64; signal_length];
    let mut norm = vec![0.0_f64; signal_length];

    // Inverse DFrFT order = -alpha
    let inv_alpha = -result.alpha;

    for frame_idx in 0..n_frames {
        let start = frame_idx * hop_size;

        // Extract frame coefficients
        let frame: Vec<Complex64> = (0..win_size)
            .map(|k| result.coefficients[[frame_idx, k]])
            .collect();

        // Apply inverse DFrFT
        let recon = dfrft(&frame, inv_alpha)?;

        // Overlap-add real part
        for i in 0..win_size {
            let sig_idx = start + i;
            if sig_idx < signal_length {
                output[sig_idx] += recon[i].re * window[i];
                norm[sig_idx] += window[i] * window[i];
            }
        }
    }

    for i in 0..signal_length {
        if norm[i] > 0.0 {
            output[i] /= norm[i];
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    /// Helper: compute naive DFT for comparison.
    fn naive_dft(signal: &[f64]) -> Vec<Complex64> {
        let n = signal.len();
        (0..n)
            .map(|k| {
                (0..n).fold(Complex64::new(0.0, 0.0), |acc, j| {
                    let angle = -2.0 * PI * (j * k) as f64 / n as f64;
                    acc + Complex64::new(signal[j] * angle.cos(), signal[j] * angle.sin())
                })
            })
            .collect()
    }

    #[test]
    fn test_dfrft_alpha_0_identity() {
        // DFrFT with α=0 should return (approximately) the input unchanged.
        let n = 16;
        let signal: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((2.0 * PI * i as f64 / n as f64).sin(), 0.0))
            .collect();
        let out = dfrft(&signal, 0.0).expect("dfrft failed");
        for (a, b) in signal.iter().zip(out.iter()) {
            assert!((a.re - b.re).abs() < 1e-6, "real mismatch alpha=0 at re");
            assert!((a.im - b.im).abs() < 1e-6, "imag mismatch alpha=0 at im");
        }
    }

    #[test]
    fn test_dfrft_alpha_1_matches_dft() {
        let n = 8;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * i as f64 / n as f64).cos())
            .collect();
        let signal_complex: Vec<Complex64> =
            signal.iter().map(|&v| Complex64::new(v, 0.0)).collect();

        let dfrft_out = dfrft(&signal_complex, 1.0).expect("dfrft failed");
        let dft_ref = naive_dft(&signal);

        for (a, b) in dfrft_out.iter().zip(&dft_ref) {
            assert!((a - b / 8.0_f64.sqrt()).norm() < 1e-13, "{a} {b}");
        }
    }

    #[test]
    fn test_dfrft_alpha_2_time_reversal() {
        let n = 8;
        let signal: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((PI * i as f64 / n as f64).sin(), 0.0))
            .collect();

        let once = dfrft(&signal, 1.0).expect("dfrft step1 failed");
        let twice = dfrft(&once, 1.0).expect("dfrft step2 failed");
        for i in 0..n {
            assert!((twice[i] - signal[(n - i) % n]).norm() < 1e-13, "{i}");
        }
        let quarter = dfrft(&twice, 1.3).expect("dfrft step3 failed");
        let back = dfrft(&quarter, 0.7).expect("dfrft step4 failed");
        for i in 0..n {
            assert!((back[i] - signal[i]).norm() < 1e-13, "{i}");
        }
    }

    #[test]
    fn test_stfrft_output_shape() {
        let signal: Vec<f64> = (0..512).map(|i| (i as f64 * 0.1).sin()).collect();
        let cfg = StfrftConfig {
            alpha: 0.8,
            window_size: 64,
            hop_size: 16,
            window_type: WindowType::Hann,
            oversample: false,
        };
        let result = stfrft(&signal, &cfg).expect("stfrft failed");
        let n_frames = result.coefficients.shape()[0];
        let n_freqs = result.coefficients.shape()[1];

        // n_frames = (512 - 64) / 16 + 1 = 29
        assert_eq!(
            n_freqs, 64,
            "Expected window_size={} frequency bins",
            cfg.window_size
        );
        assert!(n_frames > 0, "Expected at least one frame");
        assert_eq!(result.time_centers.len(), n_frames);
        assert_eq!(result.fractional_freqs.len(), n_freqs);
        assert_eq!(result.alpha, 0.8);
    }

    #[test]
    fn test_stfrft_alpha_1_resembles_stft() {
        // With α=1, STFRFT should give the same shape as STFT (same DFrFT=DFT).
        let n = 256;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 5.0 * i as f64 / n as f64).sin())
            .collect();

        let cfg = StfrftConfig {
            alpha: 1.0,
            window_size: 32,
            hop_size: 8,
            window_type: WindowType::Rectangular,
            oversample: false,
        };
        let result = stfrft(&signal, &cfg).expect("stfrft failed");
        assert_eq!(result.coefficients.shape()[1], 32);
        assert!(result.coefficients.shape()[0] > 1);
    }

    #[test]
    fn test_stfrft_alpha_0_recovers_windowed_signal() {
        // With α=0 (identity), STFRFT coefficients should equal windowed samples.
        let n = 128;
        let signal: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();

        let win_size = 16;
        let hop = 4;
        let cfg = StfrftConfig {
            alpha: 0.0,
            window_size: win_size,
            hop_size: hop,
            window_type: WindowType::Rectangular,
            oversample: false,
        };
        let result = stfrft(&signal, &cfg).expect("stfrft failed");

        // For α=0 and rectangular window, DFrFT is identity, so coefficient[f,k] ≈ signal[f*hop+k]
        let frame_0: Vec<f64> = (0..win_size)
            .map(|k| result.coefficients[[0, k]].re)
            .collect();
        for k in 0..win_size {
            assert!(
                (frame_0[k] - signal[k]).abs() < 1e-6,
                "Frame 0 coefficient mismatch at k={k}: {} vs {}",
                frame_0[k],
                signal[k]
            );
        }
    }

    #[test]
    fn test_istfrft_output_length() {
        let n = 256;
        let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.05).cos()).collect();
        let cfg = StfrftConfig {
            alpha: 0.5,
            window_size: 32,
            hop_size: 16,
            window_type: WindowType::Hamming,
            oversample: false,
        };
        let result = stfrft(&signal, &cfg).expect("stfrft failed");
        let recon = istfrft(&result, n, cfg.hop_size).expect("istfrft failed");
        assert_eq!(recon.len(), n, "Reconstructed signal has wrong length");
    }

    #[test]
    fn test_istfrft_roundtrip_rectangular_window() {
        // With rectangular window and full overlap (hop=1), reconstruction
        // should be nearly perfect for α=0.
        let n = 64;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 3.0 * i as f64 / n as f64).sin())
            .collect();

        let win_size = 16;
        let hop = 4;
        let cfg = StfrftConfig {
            alpha: 0.0,
            window_size: win_size,
            hop_size: hop,
            window_type: WindowType::Rectangular,
            oversample: false,
        };
        let result = stfrft(&signal, &cfg).expect("stfrft failed");
        let recon = istfrft(&result, n, hop).expect("istfrft failed");

        // Check reconstruction in the central region (away from boundaries)
        let start = win_size;
        let end = n.saturating_sub(win_size);
        if start < end {
            for i in start..end {
                assert!(
                    (recon[i] - signal[i]).abs() < 0.1,
                    "Roundtrip mismatch at index {i}: {} vs {}",
                    recon[i],
                    signal[i]
                );
            }
        }
    }

    #[test]
    fn test_istfrft_roundtrip_with_windows() {
        let signal: Vec<f64> = (0..120).map(|i| (i as f64 * 0.3).sin() + 0.4).collect();
        for window_type in [
            WindowType::Gaussian,
            WindowType::Hamming,
            WindowType::Hann,
            WindowType::Blackman,
            WindowType::Rectangular,
        ] {
            for window_size in [15, 16] {
                let cfg = StfrftConfig {
                    alpha: 0.6,
                    window_size,
                    hop_size: 5,
                    window_type: window_type.clone(),
                    oversample: false,
                };
                let result = stfrft(&signal, &cfg).expect("stfrft failed");
                let recon = istfrft(&result, signal.len(), 5).expect("istfrft failed");
                // The last frame ends at a multiple of 5 plus the window size.
                for i in 1..115 {
                    let error = (recon[i] - signal[i]).abs();
                    assert!(error < 1e-10, "{window_type:?} {window_size} {i}: {error}");
                }
            }
        }
    }

    #[test]
    fn test_window_type_samples_correct_length() {
        for size in [8, 16, 64, 256] {
            for wt in [
                WindowType::Gaussian,
                WindowType::Hamming,
                WindowType::Hann,
                WindowType::Blackman,
                WindowType::Rectangular,
            ] {
                let samples = wt.samples(size);
                assert_eq!(
                    samples.len(),
                    size,
                    "Window {wt:?} has wrong sample count for size={size}"
                );
            }
        }
    }

    #[test]
    fn test_dfrft_energy_approximately_preserved() {
        let n = 16;
        let signal: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((PI * i as f64 / n as f64).sin(), 0.0))
            .collect();

        let out = dfrft(&signal, 0.4).expect("dfrft failed");

        let energy_in: f64 = signal.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        let energy_out: f64 = out.iter().map(|c| c.re * c.re + c.im * c.im).sum();

        assert!((energy_out / energy_in - 1.0).abs() < 1e-13);
    }
}
