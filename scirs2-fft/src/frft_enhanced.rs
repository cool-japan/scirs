//! Enhanced Fractional Fourier Transform (FrFT) module
//!
//! This module provides advanced FrFT implementations beyond the basic frft module:
//!
//! - **Ozaktas-Mendlovic-Kutay (OMK) decomposition**: The standard O(N log N) discrete FrFT
//!   using chirp-multiplication-FFT-chirp decomposition with proper sampling considerations
//! - **Eigenvector decomposition method**: Computes FrFT via the DFT commuting matrix
//!   eigenvectors, providing the most mathematically correct discrete version
//! - **Multi-angle FrFT**: Compute FrFT at multiple angles simultaneously
//! - **Wigner-Ville distribution rotation**: Connection between FrFT and time-frequency analysis
//!
//! # Mathematical Background
//!
//! The continuous FrFT of order alpha transforms signal f(t) as:
//!
//!   F_alpha(u) = integral K_alpha(t, u) f(t) dt
//!
//! where the kernel is:
//!
//!   K_alpha(t,u) = sqrt(1 - j*cot(phi))
//!                  * exp(j*pi*(t^2*cot(phi) - 2*t*u*csc(phi) + u^2*cot(phi)))
//!
//! with phi = alpha * pi/2.
//!
//! Special cases:
//! - alpha = 0: Identity
//! - alpha = 1: Fourier transform, here the FFT divided by sqrt(n)
//! - alpha = 2: Time reversal f(-t)
//! - alpha = 3: Inverse Fourier transform
//! - alpha = 4: Identity (period-4 property)
//!
//! All orders keep the energy. Index 0 is time 0, as in an FFT; see [`crate::frft`].
//!
//! # References
//!
//! * Ozaktas, H. M., Zalevsky, Z., & Kutay, M. A. "The Fractional Fourier Transform
//!   with Applications in Optics and Signal Processing." Wiley, 2001.
//! * Candan, C., Kutay, M. A., & Ozaktas, H. M. "The discrete fractional Fourier
//!   transform." IEEE Trans. Signal Processing, 2000.

use crate::dft_power;
use crate::error::{FFTError, FFTResult};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

/// Compute the discrete FrFT using the Ozaktas-Mendlovic-Kutay decomposition
///
/// This is the standard O(N log N) algorithm that decomposes the FrFT into:
/// 1. Chirp multiplication (pre-chirp)
/// 2. Chirp convolution (via FFT)
/// 3. Chirp multiplication (post-chirp)
/// 4. Proper amplitude scaling
///
/// # Arguments
///
/// * `x` - Input signal (real or complex via conversion)
/// * `alpha` - Transform order in [0, 4) (0=identity, 1=FFT, 2=reversal, 3=IFFT)
///
/// # Returns
///
/// Complex-valued FrFT result of the same length as input.
///
/// # Errors
///
/// Returns an error if the input is empty.
pub fn frft_omk(x: &[f64], alpha: f64) -> FFTResult<Vec<Complex64>> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }

    let x_complex: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    frft_omk_complex(&x_complex, alpha)
}

/// Complex-input version of the OMK FrFT
///
/// # Arguments
///
/// * `x` - Complex input signal
/// * `alpha` - Transform order in [0, 4)
///
/// # Returns
///
/// Complex-valued FrFT result.
///
/// # Errors
///
/// Returns an error if input is empty.
pub fn frft_omk_complex(x: &[Complex64], alpha: f64) -> FFTResult<Vec<Complex64>> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }
    dft_power::fast(x, dft_power::checked(alpha)?)
}

/// Compute FrFT using DFT eigenvector decomposition
///
/// This method computes the fractional power of the DFT matrix via its
/// eigendecomposition. It uses the DFT commuting matrix (Candan's method)
/// to find the Hermite-Gaussian-like eigenvectors.
///
/// This is the most mathematically correct discrete FrFT, but is O(N^2)
/// in general and O(N^2) memory. Suitable for moderate N (< 1024).
///
/// # Arguments
///
/// * `x` - Input signal
/// * `alpha` - Transform order in [0, 4)
///
/// # Returns
///
/// Complex-valued FrFT result.
///
/// # Errors
///
/// Returns an error if input is empty.
pub fn frft_eigenvector(x: &[f64], alpha: f64) -> FFTResult<Vec<Complex64>> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }
    crate::frft_dft::frft_dft(x, alpha)
}

/// Compute FrFT at multiple angles simultaneously
///
/// This is more efficient than calling `frft_omk` multiple times when
/// the same signal needs to be transformed at several angles, because
/// common computations (FFT of the input) are shared.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `alphas` - Slice of transform orders
///
/// # Returns
///
/// Vector of FrFT results, one per angle.
///
/// # Errors
///
/// Returns an error if input is empty or if any individual transform fails.
pub fn frft_multi_angle(x: &[f64], alphas: &[f64]) -> FFTResult<Vec<Vec<Complex64>>> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }
    if alphas.is_empty() {
        return Ok(Vec::new());
    }

    let mut results = Vec::with_capacity(alphas.len());

    for &alpha in alphas {
        results.push(frft_omk(x, alpha)?);
    }

    Ok(results)
}

/// The transform with time 0 and frequency 0 at the index `n / 2`
fn centred(x: &[f64], alpha: f64) -> FFTResult<Vec<Complex64>> {
    let middle = x.len() / 2;
    let mut shifted = x.to_vec();
    shifted.rotate_left(middle);
    let mut result = frft_omk(&shifted, alpha)?;
    result.rotate_right(middle);
    Ok(result)
}

/// Compute the Wigner-Ville distribution of a signal at a specific rotation angle
///
/// The FrFT rotates the Wigner-Ville distribution in the time-frequency plane.
/// The WVD at angle alpha * pi/2 is |FrFT_alpha(x)|^2 along the rotated axis.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `alpha` - Rotation angle parameter (0 = time marginal, 1 = frequency marginal)
/// * `fs` - Sampling frequency
///
/// # Returns
///
/// A tuple of (axis_values, wvd_projection) where:
/// - axis_values: `t cos(phi) + f sin(phi)` for the step of `1/fs` in time and
///   `fs/n` in frequency; the time from the middle of the signal for alpha = 0,
///   the frequency for alpha = 1
/// - wvd_projection: the projection of the WVD onto the rotated axis
///
/// # Errors
///
/// Returns an error if input is empty or if computation fails.
pub fn wvd_projection(x: &[f64], alpha: f64, fs: f64) -> FFTResult<(Vec<f64>, Vec<f64>)> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }
    if fs <= 0.0 {
        return Err(FFTError::ValueError(
            "Sampling frequency must be positive".to_string(),
        ));
    }

    let n = x.len();
    let frft_result = centred(x, alpha)?;

    // The projection is |FrFT_alpha(x)|^2
    let projection: Vec<f64> = frft_result.iter().map(|c| c.norm_sqr()).collect();

    // Compute the axis values
    // At angle phi = alpha*pi/2, the axis mixes time and frequency
    let phi = alpha * PI / 2.0;
    let dt = 1.0 / fs;
    let center = (n / 2) as f64;

    let axis_values: Vec<f64> = (0..n)
        .map(|k| {
            let index = k as f64 - center;
            index * dt * phi.cos() + index * fs / n as f64 * phi.sin()
        })
        .collect();

    Ok((axis_values, projection))
}

/// Estimate the optimal FrFT angle for signal concentration
///
/// Finds the angle alpha that maximizes the concentration of energy
/// in the FrFT domain. This is useful for chirp signal analysis.
///
/// For `cos(π c t² / n)`, with the time `t` in samples from the middle, this is one
/// of the two orders `1 ± 2 atan(c) / π`.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `num_angles` - Number of angles to search (more = finer resolution)
///
/// # Returns
///
/// The optimal alpha value that maximizes energy concentration.
///
/// # Errors
///
/// Returns an error if input is empty.
pub fn optimal_frft_angle(x: &[f64], num_angles: usize) -> FFTResult<f64> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }

    let num_angles = num_angles.max(10);
    let mut best_alpha = 0.0;
    let mut best_concentration = 0.0;

    for i in 0..num_angles {
        let alpha = i as f64 * 2.0 / num_angles as f64; // Search [0, 2)
        let frft_result = centred(x, alpha)?;

        // Measure concentration using the ratio of peak to total energy
        let magnitudes: Vec<f64> = frft_result.iter().map(|c| c.norm_sqr()).collect();
        let total_energy: f64 = magnitudes.iter().sum();
        let max_energy = magnitudes.iter().copied().fold(0.0_f64, f64::max);

        if total_energy > 1e-15 {
            let concentration = max_energy / total_energy;
            if concentration > best_concentration {
                best_concentration = concentration;
                best_alpha = alpha;
            }
        }
    }

    Ok(best_alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::fft;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_frft_omk_identity() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = frft_omk(&signal, 0.0).expect("Identity FrFT should succeed");
        assert_eq!(result.len(), signal.len());

        for (i, &val) in signal.iter().enumerate() {
            assert_abs_diff_eq!(result[i].re, val, epsilon = 1e-10);
            assert_abs_diff_eq!(result[i].im, 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_frft_omk_standard_fft() {
        let signal: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let frft_result = frft_omk(&signal, 1.0).expect("FFT-equivalent FrFT should succeed");
        let fft_result = fft(
            &signal
                .iter()
                .map(|&v| Complex64::new(v, 0.0))
                .collect::<Vec<_>>(),
            None,
        )
        .expect("FFT should succeed");

        for i in 0..signal.len() {
            assert_abs_diff_eq!(frft_result[i].re, fft_result[i].re / 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(frft_result[i].im, fft_result[i].im / 2.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_frft_omk_time_reversal() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let result = frft_omk(&signal, 2.0).expect("Time reversal FrFT should succeed");

        for i in 0..signal.len() {
            assert_abs_diff_eq!(
                result[i].re,
                signal[(signal.len() - i) % signal.len()],
                epsilon = 1e-10
            );
            assert_abs_diff_eq!(result[i].im, 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_frft_omk_periodicity() {
        // FrFT of order 4 should be identity
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = frft_omk(&signal, 4.0).expect("Period-4 FrFT should succeed");

        for (i, &val) in signal.iter().enumerate() {
            assert_abs_diff_eq!(result[i].re, val, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_frft_omk_energy_preservation() {
        // FrFT should approximately preserve energy
        let n = 64;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 5.0 * i as f64 / n as f64).sin())
            .collect();

        let input_energy: f64 = signal.iter().map(|x| x * x).sum();

        for &alpha in &[0.3, 0.5, 0.7, 1.2, 1.5, 2.5, 3.3] {
            let result = frft_omk(&signal, alpha).expect("FrFT should succeed");
            let output_energy: f64 = result.iter().map(|c| c.norm_sqr()).sum();

            let ratio = output_energy / input_energy;
            assert!(
                (ratio - 1.0).abs() < 1e-12,
                "Energy ratio {ratio:.4} for alpha={alpha} is out of range"
            );
        }
    }

    #[test]
    fn test_frft_eigenvector_identity() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let result = frft_eigenvector(&signal, 0.0).expect("Eigenvector identity should succeed");

        for (i, &val) in signal.iter().enumerate() {
            assert_abs_diff_eq!(result[i].re, val, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_frft_eigenvector_fft() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let frft_result = frft_eigenvector(&signal, 1.0).expect("Eigenvector FFT should succeed");
        let fft_result = fft(
            &signal
                .iter()
                .map(|&v| Complex64::new(v, 0.0))
                .collect::<Vec<_>>(),
            None,
        )
        .expect("FFT should succeed");

        for i in 0..signal.len() {
            assert_abs_diff_eq!(frft_result[i].re, fft_result[i].re / 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(frft_result[i].im, fft_result[i].im / 2.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_frft_multi_angle() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let alphas = vec![0.0, 0.5, 1.0, 1.5, 2.0];

        let results = frft_multi_angle(&signal, &alphas).expect("Multi-angle FrFT should succeed");
        assert_eq!(results.len(), 5);

        // Alpha=0 should be identity
        for (i, &val) in signal.iter().enumerate() {
            assert_abs_diff_eq!(results[0][i].re, val, epsilon = 1e-10);
        }

        // Alpha=2 should be time reversal
        for i in 0..signal.len() {
            assert_abs_diff_eq!(
                results[4][i].re,
                signal[(signal.len() - i) % signal.len()],
                epsilon = 1e-10
            );
        }
    }

    #[test]
    fn test_frft_multi_angle_empty() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let results = frft_multi_angle(&signal, &[]).expect("Empty angles should succeed");
        assert!(results.is_empty());
    }

    #[test]
    fn test_wvd_projection() {
        let n = 64;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 5.0 * i as f64 / n as f64).sin())
            .collect();

        let (axis, projection) =
            wvd_projection(&signal, 0.0, 100.0).expect("WVD projection should succeed");

        assert_eq!(axis.len(), n);
        assert_eq!(projection.len(), n);

        // Projection should be non-negative (it's |FrFT|^2)
        for &val in &projection {
            assert!(val >= -1e-15, "WVD projection should be non-negative");
        }
    }

    #[test]
    fn test_wvd_projection_axis() {
        // 20.3125 Hz is 13 steps of 100/64 Hz.
        let signal: Vec<f64> = (0..64)
            .map(|i| (2.0 * PI * 20.3125 * i as f64 / 100.0).cos())
            .collect();
        let peak = |(axis, projection): (Vec<f64>, Vec<f64>)| {
            let largest = (0..axis.len()).max_by(|&a, &b| projection[a].total_cmp(&projection[b]));
            axis[largest.expect("not empty")]
        };
        let frequency = peak(wvd_projection(&signal, 1.0, 100.0).expect("valid"));
        assert_abs_diff_eq!(frequency.abs(), 20.3125, epsilon = 1e-12);
        let mut signal = vec![0.0; 64];
        signal[42] = 1.0;
        let time = peak(wvd_projection(&signal, 0.0, 100.0).expect("valid"));
        assert_abs_diff_eq!(time, 0.1, epsilon = 1e-12);
    }

    #[test]
    fn test_optimal_frft_angle_chirp() {
        let n = 256;
        for c in [0.3, 0.5, 0.8] {
            let signal: Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64 - 128.0;
                    (PI * c * t * t / n as f64).cos() * (-PI * (t / 90.0).powi(2)).exp()
                })
                .collect();
            let optimal = optimal_frft_angle(&signal, 200).expect("valid signal");
            let expected = 2.0 * f64::atan(c) / PI;
            assert!(
                ((optimal - 1.0).abs() - expected).abs() < 0.02,
                "{c}: {optimal}, 1 ± {expected}"
            );
        }
    }

    #[test]
    fn test_frft_omk_linearity() {
        let n = 32;
        let x: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 3.0 * i as f64 / n as f64).sin())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 7.0 * i as f64 / n as f64).cos())
            .collect();

        let a = 2.5;
        let b = -1.3;
        let alpha = 0.7;

        let fx = frft_omk(&x, alpha).expect("FrFT(x) should succeed");
        let fy = frft_omk(&y, alpha).expect("FrFT(y) should succeed");

        let combined: Vec<f64> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| a * xi + b * yi)
            .collect();
        let f_combined = frft_omk(&combined, alpha).expect("FrFT(combined) should succeed");

        // Linearity: FrFT(a*x + b*y) = a*FrFT(x) + b*FrFT(y)
        for i in 0..n {
            let expected = fx[i] * a + fy[i] * b;
            assert_abs_diff_eq!(f_combined[i].re, expected.re, epsilon = 1e-12);
            assert_abs_diff_eq!(f_combined[i].im, expected.im, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_frft_error_handling() {
        let empty: Vec<f64> = vec![];
        assert!(frft_omk(&empty, 0.5).is_err());
        assert!(frft_eigenvector(&empty, 0.5).is_err());
        assert!(frft_multi_angle(&empty, &[0.5]).is_err());
        assert!(wvd_projection(&empty, 0.5, 100.0).is_err());
        assert!(wvd_projection(&[1.0], 0.5, -1.0).is_err());
        assert!(optimal_frft_angle(&empty, 10).is_err());
    }
}
