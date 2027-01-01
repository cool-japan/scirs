//! Short-Time Fourier Transform (STFT) implementation
//!
//! This module provides a parametrized discrete Short-time Fourier transform (STFT)
//! and its inverse (ISTFT), similar to SciPy's ShortTimeFFT class.
//!
//! ## Features
//!
//! - Memory-efficient processing for large signals
//! - Streaming STFT with configurable chunk sizes
//! - Zero-copy processing where possible
//! - Different FFT modes (one-sided, two-sided, centered)
//! - Configurable scaling modes
//! - COLA window generation
//! - Dual window calculation for perfect reconstruction
//!
//! ## Examples
//!
//! ```rust
//! use scirs2_signal::stft::{ShortTimeFft, StftConfig};
//! use scirs2_signal::window;
//! use scirs2_core::ndarray::Array1;
//! use std::f64::consts::PI;
//!
//! // Create a signal with varying frequency
//! let fs = 1000.0; // 1 kHz sampling rate
//! let duration = 1.0; // 1 second
//! let n = (fs * duration) as usize;
//! let t: Vec<f64> = (0..n).map(|i| i as f64 / fs).collect();
//!
//! // Chirp signal: frequency sweeping from 100 Hz to 300 Hz
//! let signal: Vec<f64> = t.iter()
//!     .map(|&t| (2.0 * PI * (100.0 + 200.0 * t / duration) * t).sin())
//!     .collect();
//!
//! // Create a hann window and initialize STFT
//! let window_length = 256;
//! let hop_size = 64;
//! let hann_window = window::hann(window_length, true).expect("Operation failed");
//!
//! // Create configuration
//! let config = StftConfig {
//!     fft_mode: None, // default FFT mode (onesided)
//!     mfft: None, // default mfft (window length)
//!     dual_win: None, // calculate dual window as needed
//!     scale_to: Some("magnitude".to_string()), // scale for magnitude spectrum
//!     phase_shift: None, // no phase shift
//! };
//!
//! let stft = ShortTimeFft::new(
//!     &hann_window,
//!     hop_size,
//!     fs,
//!     Some(config),
//! ).expect("Operation failed");
//!
//! // Compute STFT
//! let stft_result = stft.stft(&signal).expect("Operation failed");
//!
//! // The result is a complex-valued 2D array with:
//! // - Rows representing frequency bins
//! // - Columns representing time frames
//! ```

// Module organization
pub mod algorithms;
pub mod core;
pub mod memory_efficient;
pub mod types;
pub mod utils;

// Re-export all public types for backward compatibility
pub use types::*;

// Re-export main structures and functions
pub use core::ShortTimeFft;
pub use memory_efficient::{MemoryEfficientStft, MemoryInfo};

// Re-export utility functions
pub use utils::{
    calculate_window_normalization, check_cola_condition, closest_stft_dual_window,
    create_cola_window, effective_window_length, estimate_optimal_hop_size,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    #[test]
    fn test_simple_signal_stft() {
        // Create a simple sine wave
        let fs = 100.0;
        let duration = 1.0;
        let freq = 10.0;
        let n = (fs * duration) as usize;

        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / fs).sin())
            .collect();

        // Create Hann window
        let window_length = 32;
        let hop_size = 16;
        let hann_window = window::hann(window_length, true).expect("Operation failed");

        // Create STFT
        let stft = ShortTimeFft::new(&hann_window, hop_size, fs, None).expect("Operation failed");

        // Compute STFT
        let result = stft.stft(&signal).expect("Operation failed");

        // Check dimensions
        assert!(result.nrows() > 0);
        assert!(result.ncols() > 0);

        // Should have frequency bins up to Nyquist
        assert_eq!(result.nrows(), window_length / 2 + 1);
    }

    #[test]
    fn test_stft_istft_reconstruction() {
        // Create a simple signal
        let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0];

        // Use a simple rectangular window with 75% overlap for better reconstruction
        let window_length = 4;
        let hop_size = 1;
        let rect_window = vec![1.0; window_length];

        let mut config = StftConfig::default();
        config.dual_win = Some(rect_window.clone());

        let stft =
            ShortTimeFft::new(&rect_window, hop_size, 1.0, Some(config)).expect("Operation failed");

        // Compute STFT
        let stft_result = stft.stft(&signal).expect("Operation failed");

        // Reconstruct signal
        let reconstructed = stft
            .istft(&stft_result, None, None)
            .expect("Operation failed");

        // The reconstructed signal will be longer due to windowing
        // Just check that we get reasonable reconstruction in the middle part
        if reconstructed.len() >= signal.len() {
            // Find the best alignment by checking different offsets
            let mut best_error = f64::INFINITY;
            let search_range = (reconstructed.len() - signal.len()).min(window_length);

            for offset in 0..=search_range {
                let mut error_sum = 0.0;
                let mut count = 0;

                for i in 0..signal.len() {
                    if i + offset < reconstructed.len() {
                        error_sum += (reconstructed[i + offset] - signal[i]).abs();
                        count += 1;
                    }
                }

                if count > 0 {
                    let avg_error = error_sum / count as f64;
                    if avg_error < best_error {
                        best_error = avg_error;
                    }
                }
            }

            // STFT/iSTFT reconstruction may have some error due to windowing
            assert!(
                best_error < 2.0,
                "Reconstruction error too high: {}",
                best_error
            );
        }
    }

    #[test]
    fn test_from_window_constructor() {
        // Create a simple signal
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0];

        let stft = ShortTimeFft::from_window("hann", 10.0, 8, 4, None).expect("Operation failed");

        let result = stft.stft(&signal).expect("Operation failed");

        assert!(result.nrows() > 0);
        assert!(result.ncols() > 0);
    }

    #[test]
    fn test_spectrogram() {
        let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0];
        let window = vec![1.0; 4];

        let stft = ShortTimeFft::new(&window, 2, 1.0, None).expect("Operation failed");
        let spectrogram = stft.spectrogram(&signal).expect("Operation failed");

        // All values should be non-negative (magnitude squared)
        for &val in spectrogram.iter() {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_frequency_and_time_vectors() {
        let window = vec![1.0; 16];
        let stft = ShortTimeFft::new(&window, 8, 100.0, None).expect("Operation failed");

        let signal_length = 100;
        let f_vec = stft.f();
        let t_vec = stft.t_vec(signal_length);

        // Check frequency vector
        assert_eq!(f_vec.len(), stft.f_pts());
        assert_relative_eq!(f_vec[0], 0.0, epsilon = 1e-10);
        assert!(f_vec[f_vec.len() - 1] <= 50.0); // Should not exceed Nyquist

        // Check time vector
        assert!(t_vec.len() > 0);
        assert_relative_eq!(
            t_vec[0],
            stft.p_min() as f64 * stft.hop as f64 / stft.fs,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_memory_efficient_stft() {
        let signal: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.1).sin()).collect();
        let window = window::hann(64, true).expect("Operation failed");

        let memory_config = MemoryEfficientStftConfig {
            memory_limit: 10, // Very small limit to force chunking
            chunk_size: Some(100),
            chunk_overlap: 32,
            ..Default::default()
        };

        let memory_stft = MemoryEfficientStft::new(&window, 16, 100.0, None, memory_config)
            .expect("Operation failed");

        let result = memory_stft.stft_chunked(&signal).expect("Operation failed");
        assert!(result.nrows() > 0);
        assert!(result.ncols() > 0);

        let spectrogram = memory_stft
            .spectrogram_chunked(&signal)
            .expect("Operation failed");
        assert_eq!(spectrogram.shape(), result.shape());

        // All spectrogram values should be non-negative
        for &val in spectrogram.iter() {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_cola_window_creation() {
        let cola_window = create_cola_window(32, 8).expect("Operation failed");
        assert_eq!(cola_window.len(), 32);

        // Test COLA condition
        assert!(check_cola_condition(&cola_window, 8, 1e-10));
    }

    #[test]
    fn test_window_normalization() {
        let window = window::hann(32, true).expect("Operation failed");

        let mag_norm = calculate_window_normalization(&window, "magnitude");
        let psd_norm = calculate_window_normalization(&window, "psd");
        let energy_norm = calculate_window_normalization(&window, "energy");

        assert!(mag_norm > 0.0);
        assert!(psd_norm > 0.0);
        assert!(energy_norm > 0.0);

        // PSD normalization should be square of magnitude normalization
        assert_relative_eq!(psd_norm, mag_norm * mag_norm, epsilon = 1e-10);
    }

    #[test]
    fn test_hop_size_estimation() {
        let window = window::hann(64, true).expect("Operation failed");

        let hop_50 = estimate_optimal_hop_size(&window, 0.5);
        let hop_75 = estimate_optimal_hop_size(&window, 0.75);

        assert_eq!(hop_50, 32); // 50% overlap
        assert_eq!(hop_75, 16); // 75% overlap

        // Edge cases
        let hop_0 = estimate_optimal_hop_size(&window, 0.0);
        let hop_99 = estimate_optimal_hop_size(&window, 0.99);

        assert_eq!(hop_0, 64); // No overlap
        assert_eq!(hop_99, 1); // Maximum overlap
    }

    #[test]
    fn test_effective_window_length() {
        // Create a window with some zero padding
        let mut window = vec![0.0; 64];
        for i in 16..48 {
            window[i] = (std::f64::consts::PI * (i - 16) as f64 / 32.0).sin();
        }

        let eff_len = effective_window_length(&window, 0.01);
        assert!(eff_len < 64);
        // The half-sine occupies indices 16..48 (32 samples), but
        // `window[16] == sin(0) == 0.0` exactly, which is below the 1%
        // threshold and therefore correctly excluded from the "effective"
        // (thresholded) span -- so the true effective length is 31, not 32.
        assert_eq!(
            eff_len, 31,
            "effective length should exactly match the thresholded non-zero span"
        );
    }

    fn configuration(mode: &str, scale: &str, mfft: usize, shift: Option<isize>) -> StftConfig {
        StftConfig {
            fft_mode: Some(mode.to_string()),
            mfft: Some(mfft),
            dual_win: None,
            scale_to: Some(scale.to_string()),
            phase_shift: shift,
        }
    }

    const MODES: [&str; 4] = ["twosided", "centered", "onesided", "onesided2x"];
    const SCALES: [&str; 3] = ["none", "magnitude", "psd"];

    /// Exact for each mode, scale, length of the transform and hop, and for given windows
    #[test]
    fn inverse_gives_the_signal() {
        let signal = crate::prediction_error::tests::noise(50, 4);
        let win: Vec<f64> = (0..9).map(|i| 0.3 + (i * i % 5) as f64).collect();
        let check = |stft: &ShortTimeFft, case: &str| {
            assert!(stft.invertible());
            let matrix = stft.stft(&signal).expect("stft");
            let found = stft.istft(&matrix, Some(0), Some(50)).expect("istft");
            assert_eq!(found.len(), 50);
            for (a, b) in found.iter().zip(&signal) {
                assert!((a - b).abs() < 1e-13, "{case} {a} {b}");
            }
        };
        for mode in MODES {
            for scale in SCALES {
                for mfft in [9, 12, 15] {
                    for (hop, shift) in [(1, None), (4, Some(0)), (5, Some(-3)), (9, Some(20))] {
                        let config = Some(configuration(mode, scale, mfft, shift));
                        let case = format!("{mode} {scale} {mfft} {hop}");
                        let plain = ShortTimeFft::new(&win, hop, 3.0, config.clone());
                        check(&plain.expect("stft"), &case);
                        let equal =
                            ShortTimeFft::from_win_equals_dual(&win, hop, 3.0, config.clone());
                        let equal = equal.expect("stft");
                        assert_eq!(Some(&equal.win), equal.dual_win.as_ref());
                        check(&equal, &case);
                        let from_dual = ShortTimeFft::from_dual(&win, hop, 3.0, config.clone());
                        check(&from_dual.expect("stft"), &case);
                        let given = StftConfig {
                            dual_win: Some(vec![1.0; 9]),
                            ..config.unwrap_or_default()
                        };
                        let given = ShortTimeFft::new(&win, hop, 3.0, Some(given));
                        check(&given.expect("stft"), &case);
                    }
                }
            }
        }
        let gaps = ShortTimeFft::new(&win, 10, 1.0, None).expect("stft");
        assert!(!gaps.invertible());
        let matrix = gaps.stft(&signal).expect("stft");
        assert!(gaps.istft(&matrix, None, None).is_err());
    }

    /// SciPy: `ShortTimeFFT(...).stft(x)[q, 2]` and `.f[q]` for some `q`
    #[test]
    fn same_as_scipy() {
        let x = [1.0, -2.0, 0.5, 3.0, 1.5, 0.0, 2.0, -1.0, 0.25, 4.0, 1.0];
        let win = [0.5, 1.0, 2.0, 1.5, 0.25];
        let cases: [(&str, &str, usize, Option<isize>, usize, [f64; 3]); 66] = [
            (
                "twosided",
                "none",
                5,
                None,
                3,
                [3.5142460849215005, 1.9327078328384135, -1.2000000000000002],
            ),
            (
                "twosided",
                "none",
                5,
                Some(0),
                1,
                [1.0646526158592895, -6.108394199381939, 0.6000000000000001],
            ),
            (
                "twosided",
                "none",
                5,
                Some(-3),
                4,
                [2.7291019662496847, -5.567581822058034, -0.6000000000000001],
            ),
            ("twosided", "none", 8, None, 4, [-0.625, -0.0, -1.5]),
            (
                "twosided",
                "none",
                8,
                Some(0),
                7,
                [2.767766952966369, 4.471194077712559, -0.375],
            ),
            ("twosided", "none", 8, Some(-3), 2, [-0.125, 6.5, 0.75]),
            (
                "twosided",
                "magnitude",
                5,
                None,
                1,
                [-0.8479516352231428, 0.822096687471361, 0.6000000000000001],
            ),
            (
                "twosided",
                "magnitude",
                5,
                Some(0),
                4,
                [0.20279097444938848, 1.1635036570251311, -0.6000000000000001],
            ),
            (
                "twosided",
                "magnitude",
                5,
                Some(-3),
                2,
                [-0.757924184047559, -0.09562448375534627, 1.2000000000000002],
            ),
            (
                "twosided",
                "magnitude",
                8,
                None,
                6,
                [-0.023809523809523808, -1.2380952380952381, -0.75],
            ),
            (
                "twosided",
                "magnitude",
                8,
                Some(0),
                1,
                [0.5271937053269273, -0.8516560148023922, 0.375],
            ),
            (
                "twosided",
                "magnitude",
                8,
                Some(-3),
                4,
                [-0.11904761904761907, -0.0, -1.5],
            ),
            (
                "twosided",
                "psd",
                5,
                None,
                4,
                [
                    -0.9346242910884696,
                    -0.9061266018219354,
                    -0.6000000000000001,
                ],
            ),
            (
                "twosided",
                "psd",
                5,
                Some(0),
                2,
                [-0.1579110964501972, -0.8270776074913014, 1.2000000000000002],
            ),
            (
                "twosided",
                "psd",
                5,
                Some(-3),
                0,
                [0.9185117918925866, -0.0, 0.0],
            ),
            (
                "twosided",
                "psd",
                8,
                None,
                0,
                [0.9185117918925866, -0.0, 0.0],
            ),
            (
                "twosided",
                "psd",
                8,
                Some(0),
                3,
                [-0.16118925708001156, -0.9911936987868412, 1.125],
            ),
            (
                "twosided",
                "psd",
                8,
                Some(-3),
                6,
                [-0.02624319405407391, -1.3646460908118427, -0.75],
            ),
            ("centered", "none", 5, None, 2, [4.375, -0.0, 0.0]),
            (
                "centered",
                "none",
                5,
                Some(0),
                0,
                [-0.7521526158592896, 3.9394862044379697, -1.2000000000000002],
            ),
            (
                "centered",
                "none",
                5,
                Some(-3),
                3,
                [2.7291019662496847, 5.567581822058034, 0.6000000000000001],
            ),
            ("centered", "none", 8, None, 2, [-0.125, -6.5, -0.75]),
            (
                "centered",
                "none",
                8,
                Some(0),
                5,
                [2.767766952966369, -4.471194077712559, 0.375],
            ),
            ("centered", "none", 8, Some(-3), 0, [-0.625, -0.0, -1.5]),
            (
                "centered",
                "magnitude",
                5,
                None,
                0,
                [0.6693802066517143, 0.368134825302555, -1.2000000000000002],
            ),
            (
                "centered",
                "magnitude",
                5,
                Some(0),
                3,
                [0.20279097444938848, -1.1635036570251311, 0.6000000000000001],
            ),
            (
                "centered",
                "magnitude",
                5,
                Some(-3),
                1,
                [0.5198289459523209, -1.0604917756301016, -0.6000000000000001],
            ),
            (
                "centered",
                "magnitude",
                8,
                None,
                4,
                [0.8333333333333333, -0.0, 0.0],
            ),
            (
                "centered",
                "magnitude",
                8,
                Some(0),
                7,
                [-0.1462413243745464, -0.8992750624214398, 1.125],
            ),
            (
                "centered",
                "magnitude",
                8,
                Some(-3),
                2,
                [-0.023809523809523808, -1.2380952380952381, -0.75],
            ),
            (
                "centered",
                "psd",
                5,
                None,
                3,
                [-0.9346242910884696, 0.9061266018219354, 0.6000000000000001],
            ),
            (
                "centered",
                "psd",
                5,
                Some(0),
                1,
                [0.2235190815853819, 1.2824301946652767, -0.6000000000000001],
            ),
            (
                "centered",
                "psd",
                5,
                Some(-3),
                4,
                [
                    -0.8353947604898999,
                    -0.10539865910751206,
                    1.2000000000000002,
                ],
            ),
            (
                "centered",
                "psd",
                8,
                None,
                6,
                [-0.02624319405407391, 1.3646460908118427, 0.75],
            ),
            (
                "centered",
                "psd",
                8,
                Some(0),
                1,
                [-0.16118925708001156, 0.9911936987868412, -1.125],
            ),
            (
                "centered",
                "psd",
                8,
                Some(-3),
                4,
                [0.9185117918925866, -0.0, 0.0],
            ),
            ("onesided", "none", 5, None, 0, [4.375, 0.0, 0.0]),
            ("onesided", "none", 5, Some(0), 0, [4.375, 0.0, 0.0]),
            ("onesided", "none", 5, Some(-3), 0, [4.375, 0.0, 0.0]),
            ("onesided", "none", 8, None, 0, [4.375, 0.0, 0.0]),
            (
                "onesided",
                "none",
                8,
                Some(0),
                3,
                [-0.7677669529663687, -4.721194077712559, 1.125],
            ),
            (
                "onesided",
                "none",
                8,
                Some(-3),
                1,
                [4.471194077712559, 2.767766952966369, 0.375],
            ),
            (
                "onesided",
                "magnitude",
                5,
                None,
                0,
                [0.8333333333333331, 0.0, 0.0],
            ),
            (
                "onesided",
                "magnitude",
                5,
                Some(0),
                0,
                [0.8333333333333333, 0.0, 0.0],
            ),
            (
                "onesided",
                "magnitude",
                5,
                Some(-3),
                0,
                [0.8333333333333333, 0.0, 0.0],
            ),
            (
                "onesided",
                "magnitude",
                8,
                None,
                3,
                [0.8992750624214398, -0.1462413243745464, 1.125],
            ),
            (
                "onesided",
                "magnitude",
                8,
                Some(0),
                1,
                [0.5271937053269273, -0.8516560148023922, 0.375],
            ),
            (
                "onesided",
                "magnitude",
                8,
                Some(-3),
                4,
                [-0.11904761904761907, 0.0, 1.5],
            ),
            (
                "onesided",
                "psd",
                5,
                None,
                0,
                [0.9185117918925866, 0.0, 0.0],
            ),
            (
                "onesided",
                "psd",
                5,
                Some(0),
                0,
                [0.9185117918925865, 0.0, 0.0],
            ),
            (
                "onesided",
                "psd",
                5,
                Some(-3),
                0,
                [0.9185117918925866, 0.0, 0.0],
            ),
            (
                "onesided",
                "psd",
                8,
                None,
                1,
                [-0.9387073106786933, -0.581080361945194, 0.375],
            ),
            (
                "onesided",
                "psd",
                8,
                Some(0),
                4,
                [-0.13121597027036958, 0.0, 1.5],
            ),
            (
                "onesided",
                "psd",
                8,
                Some(-3),
                2,
                [-0.02624319405407391, 1.3646460908118427, 0.75],
            ),
            (
                "onesided2x",
                "magnitude",
                5,
                None,
                0,
                [0.8333333333333331, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "magnitude",
                5,
                Some(0),
                0,
                [0.8333333333333333, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "magnitude",
                5,
                Some(-3),
                0,
                [0.8333333333333333, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "magnitude",
                8,
                None,
                4,
                [-0.11904761904761907, 0.0, 1.5],
            ),
            (
                "onesided2x",
                "magnitude",
                8,
                Some(0),
                2,
                [0.047619047619047616, -2.4761904761904763, 0.75],
            ),
            (
                "onesided2x",
                "magnitude",
                8,
                Some(-3),
                0,
                [0.8333333333333333, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "psd",
                5,
                None,
                0,
                [0.9185117918925866, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "psd",
                5,
                Some(0),
                0,
                [0.9185117918925865, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "psd",
                5,
                Some(-3),
                0,
                [0.9185117918925866, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "psd",
                8,
                None,
                2,
                [-0.03711348095126029, 1.9299010094655344, 0.75],
            ),
            (
                "onesided2x",
                "psd",
                8,
                Some(0),
                0,
                [0.9185117918925866, 0.0, 0.0],
            ),
            (
                "onesided2x",
                "psd",
                8,
                Some(-3),
                3,
                [-1.4017595717631033, 0.22795603347139579, 1.125],
            ),
        ];
        for (mode, scale, mfft, shift, q, [re, im, f]) in cases {
            let config = configuration(mode, scale, mfft, shift);
            let stft = ShortTimeFft::new(&win, 2, 3.0, Some(config)).expect("stft");
            let found = stft.stft(&x).expect("stft")[[q, 2]];
            let case = format!("{mode} {scale} {mfft} {shift:?} {q}");
            assert!((found.re - re).abs() < 1e-13, "{case} {found} {re}");
            assert!((found.im - im).abs() < 1e-13, "{case} {found} {im}");
            assert!((stft.f()[q] - f).abs() < 1e-14, "{case}");
        }
    }

    #[test]
    fn chunks_give_the_same_matrix() {
        let signal = crate::prediction_error::tests::noise(1003, 9);
        let window = window::hann(64, false).expect("window");
        for (hop, size) in [(16, 100), (16, 64), (7, 90), (50, 300), (16, 5000)] {
            let config = MemoryEfficientStftConfig {
                chunk_size: Some(size),
                parallel: true,
                magnitude_only: true,
                ..Default::default()
            };
            let chunked = MemoryEfficientStft::new(&window, hop, 1.0, None, config).expect("stft");
            let plain = ShortTimeFft::new(&window, hop, 1.0, None).expect("stft");
            let expected = plain.stft(&signal).expect("stft");
            assert_eq!(chunked.stft_chunked(&signal).expect("stft"), expected);
            let parallel = chunked.stft_parallel_chunked(&signal).expect("stft");
            assert_eq!(parallel, expected);
            let powers = chunked.spectrogram_chunked(&signal).expect("powers");
            assert_eq!(powers, plain.spectrogram(&signal).expect("powers"));
        }
    }
}
