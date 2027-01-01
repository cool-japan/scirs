//! Fractional Fourier transform
//!
//! The transform of order α turns a signal by the angle `φ = α π/2` in the
//! time-frequency plane:
//!
//! F_α(u) = √(1 - i cot φ) ∫ f(t) exp(iπ (t² cot φ - 2tu csc φ + u² cot φ)) dt
//!
//! - α = 0: the signal itself
//! - α = 1: the Fourier transform
//! - α = 2: time reversal, f(t) → f(-t)
//! - α = 3: the inverse Fourier transform
//! - α = 4: the signal again
//!
//! # Discrete transform
//!
//! All functions keep the energy of the signal for every order. So the order 1 is
//! the FFT divided by √n, and the order 3 its inverse. The sample with index 0 is
//! at time 0 and the second half of the samples at negative times, as in an FFT,
//! and the order 2 takes `x[k]` to `x[-k mod n]`. To have time 0 in the middle
//! apply `ifftshift` before and `fftshift` after the transform.
//!
//! - [`frft`], [`frft_complex`] and [`frft_stable`] need `O(n log n)`. They agree
//!   with the integral if the signal is close to zero at the ends of the range in
//!   time and in frequency, |t| = √n/2 and |f| = √n/2 for samples in the distance
//!   1/√n. What leaves the range at one end comes back at the other.
//! - [`frft_dft`] uses the eigenvectors of the DFT. It satisfies
//!   `F_α F_β = F_(α+β)` for all signals, and needs `O(n³)`.

use crate::dft_power;
use crate::error::{FFTError, FFTResult};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::f64::consts::PI;

/// Computes the Fractional Fourier Transform of order `alpha`.
///
/// The Fractional Fourier Transform is a generalization of the Fourier transform
/// where the transform order can be any real number. Traditional Fourier transform
/// corresponds to alpha=1.
///
/// # Arguments
///
/// * `x` - Input signal (real-valued)
/// * `alpha` - Fractional order of the transform (0 to 4)
/// * `d` - Optional sampling interval in units of 1/√n (default: 1.0). The samples
///   of the result have the distance √(sin²φ + d⁴ cos²φ) / d in the same unit.
///
/// # Returns
///
/// * Complex-valued vector containing the fractional Fourier transform
///
/// # Errors
///
/// Returns an error if computation fails or if parameters are invalid.
///
/// # Examples
///
/// ```
/// use scirs2_fft::frft;
/// use std::f64::consts::PI;
///
/// // Create a simple signal
/// let n = 64;
/// let signal: Vec<f64> = (0..n).map(|i| (2.0 * PI * 10.0 * i as f64 / n as f64).sin()).collect();
///
/// // Compute FrFT with order 0.5 (halfway between time and frequency domain)
/// let result = frft(&signal, 0.5, None).expect("Operation failed");
///
/// // Result has same length as input
/// assert_eq!(result.len(), signal.len());
/// ```
///
/// For complex inputs, use `frft_complex` directly:
///
/// ```
/// use scirs2_fft::frft_complex;
/// use scirs2_core::numeric::Complex64;
/// use std::f64::consts::PI;
///
/// // Create a complex signal
/// let n = 64;
/// let signal: Vec<Complex64> = (0..n).map(|i| {
///     let t = i as f64 / n as f64;
///     Complex64::new((2.0 * PI * 5.0 * t).cos(), 0.0)
/// }).collect();
///
/// // Compute FrFT
/// let result = frft_complex(&signal, 0.5, None).expect("Operation failed");
/// assert_eq!(result.len(), signal.len());
/// ```
///
/// # Notes
///
/// See the [module documentation](crate::frft) for the scale and the origin. The
/// order 1 is the FFT divided by √n, and the order 2 takes `x[k]` to `x[-k mod n]`.
#[allow(dead_code)]
pub fn frft<T>(x: &[T], alpha: f64, d: Option<f64>) -> FFTResult<Vec<Complex64>>
where
    T: NumCast + Copy + std::fmt::Debug + 'static,
{
    // Validate inputs
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }

    // Convert input to complex vector
    let x_complex: Vec<Complex64> = x
        .iter()
        .map(|&val| {
            // Try to convert to f64 first
            if let Some(val_f64) = NumCast::from(val) {
                return Ok(Complex64::new(val_f64, 0.0));
            }

            // Try to convert to Complex64 directly using Any
            if let Some(complex) = try_as_complex(val) {
                return Ok(complex);
            }

            // If all conversions fail
            Err(FFTError::ValueError(format!(
                "Could not convert {val:?} to numeric type"
            )))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Helper function to try extracting Complex values using Any
    fn try_as_complex<U: 'static + Copy>(val: U) -> Option<Complex64> {
        use std::any::Any;

        // Try to use runtime type checking with Any for complex types
        if let Some(complex) = (&val as &dyn Any).downcast_ref::<Complex64>() {
            return Some(*complex);
        }

        // Try to handle f32 complex numbers
        if let Some(complex32) =
            (&val as &dyn Any).downcast_ref::<scirs2_core::numeric::Complex<f32>>()
        {
            return Some(Complex64::new(complex32.re as f64, complex32.im as f64));
        }

        None
    }

    // Delegate to frft_complex
    frft_complex(&x_complex, alpha, d)
}

/// Special implementation for Complex64 input to avoid conversion issues.
///
/// This function is optimized for complex inputs and should be used when working with
/// complex input signals.
///
/// # Arguments
///
/// * `x` - Complex input signal
/// * `alpha` - Fractional order of the transform (0 to 4)
/// * `d` - Optional sampling interval in units of 1/√n (default: 1.0). The samples
///   of the result have the distance √(sin²φ + d⁴ cos²φ) / d in the same unit.
///
/// # Returns
///
/// * Complex-valued vector containing the fractional Fourier transform
///
/// # Errors
///
/// Returns an error if computation fails or if parameters are invalid.
///
/// # Examples
///
/// ```
/// use scirs2_fft::frft_complex;
/// use scirs2_core::numeric::Complex64;
/// use std::f64::consts::PI;
///
/// // Create a complex signal
/// let n = 64;
/// let signal: Vec<Complex64> = (0..n).map(|i| {
///     let t = i as f64 / n as f64;
///     Complex64::new((2.0 * PI * 5.0 * t).cos(), 0.0)
/// }).collect();
///
/// // Compute FrFT with order 0.5
/// let result = frft_complex(&signal, 0.5, None).expect("Operation failed");
///
/// // Result has same length as input
/// assert_eq!(result.len(), signal.len());
/// ```
#[allow(dead_code)]
pub fn frft_complex(x: &[Complex64], alpha: f64, d: Option<f64>) -> FFTResult<Vec<Complex64>> {
    if x.is_empty() {
        return Err(FFTError::ValueError("Input signal is empty".to_string()));
    }
    let d = d.unwrap_or(1.0);
    if !(d > 0.0 && d.is_finite()) {
        return Err(FFTError::ValueError(
            "Sampling interval must be positive".to_string(),
        ));
    }
    dft_power::fast_scaled(x, dft_power::checked(alpha)?, d)
}

/// Computes the fractional Fourier transform with the algorithm of Ozaktas et al.
///
/// The same transform as [`frft`] with the default sampling interval.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `alpha` - Transform order (0 = identity, 1 = FFT / √n, 2 = time reversal, 3 = inverse of 1)
///
/// # Example
///
/// ```
/// use scirs2_fft::frft_stable;
///
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
/// let result = frft_stable(&signal, 0.5).expect("valid order");
/// let energy: f64 = result.iter().map(|v| v.norm_sqr()).sum();
/// assert!((energy - 30.0).abs() < 1e-12);
/// ```
pub fn frft_stable<T>(x: &[T], alpha: f64) -> FFTResult<Vec<Complex64>>
where
    T: Copy + Into<f64>,
{
    crate::frft_ozaktas::frft_ozaktas(x, alpha)
}

/// Computes the fractional Fourier transform from the eigenvectors of the DFT
///
/// Orders add up exactly for every signal, unlike with [`frft`]. The time grows with
/// the third power of the length.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `alpha` - Transform order
///
/// # Example
///
/// ```
/// use scirs2_fft::{frft_dft, fractional::dfrft};
///
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
/// let half = frft_dft(&signal, 0.5).expect("valid order");
/// let whole = dfrft(&half, 0.5).expect("valid order");
/// // The DFT of the signal is 10, -2 + 2i, -2, -2 - 2i, and √n = 2.
/// assert!((whole[0].re - 5.0).abs() < 1e-12);
/// assert!((whole[1].re + 1.0).abs() < 1e-12 && (whole[1].im - 1.0).abs() < 1e-12);
/// ```
pub fn frft_dft<T>(x: &[T], alpha: f64) -> FFTResult<Vec<Complex64>>
where
    T: Copy + Into<f64>,
{
    crate::frft_dft::frft_dft(x, alpha)
}

/// The same as [`frft_complex`]
///
/// The chirps are computed in double precision, and the FFT has its own vector code.
pub fn frft_bandwidth_saturated_simd(
    x: &[Complex64],
    alpha: f64,
    d: Option<f64>,
) -> FFTResult<Vec<Complex64>> {
    frft_complex(x, alpha, d)
}

/// The transform of [`frft_complex`] with the angle `alpha` in radians instead of the
/// order
///
/// No order needs a special case.
pub fn frft_near_special_case_bandwidth_saturated_simd(
    x: &[Complex64],
    alpha: f64,
) -> FFTResult<Vec<Complex64>> {
    frft_complex(x, alpha * 2.0 / PI, None)
}

/// The same as [`frft_stable`]
pub fn frft_stable_bandwidth_saturated_simd<T>(x: &[T], alpha: f64) -> FFTResult<Vec<Complex64>>
where
    T: Copy + Into<f64>,
{
    frft_stable(x, alpha)
}

#[cfg(test)]
mod tests {
    use super::{
        frft, frft_bandwidth_saturated_simd, frft_complex, frft_dft,
        frft_near_special_case_bandwidth_saturated_simd, frft_stable,
        frft_stable_bandwidth_saturated_simd,
    };
    use crate::fft::{fft, ifft};
    use scirs2_core::numeric::Complex64;
    use std::f64::consts::PI;

    fn close(a: &[Complex64], b: &[Complex64], tolerance: f64) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).norm() < tolerance, "{i}: {a} {b}");
        }
    }

    fn energy(x: &[Complex64]) -> f64 {
        x.iter().map(|v| v.norm_sqr()).sum()
    }

    /// Gaussian around `t0` with the frequency `f0`, and its transform for the angle
    /// `phi`, from the integral
    fn packet(t: f64, t0: f64, f0: f64, phi: f64) -> Complex64 {
        let (sin, cos) = phi.sin_cos();
        let (t1, f1) = (t0 * cos + f0 * sin, f0 * cos - t0 * sin);
        let phase = PI * (2.0 * f1 * t - t1 * f1 + t0 * f0);
        Complex64::from_polar((-PI * (t - t1).powi(2)).exp(), phase)
    }

    #[test]
    fn test_frft_whole_orders() {
        let signal = [1.0, 2.0, 3.0, 4.0];
        let x = signal.map(Complex64::from);
        close(&frft(&signal, 0.0, None).expect("0"), &x, 1e-14);
        let expected: Vec<_> = fft(&signal, None)
            .expect("fft")
            .iter()
            .map(|v| v / 2.0)
            .collect();
        close(&frft(&signal, 1.0, None).expect("1"), &expected, 1e-14);
        let expected = [1.0, 4.0, 3.0, 2.0].map(Complex64::from);
        close(&frft(&signal, 2.0, None).expect("2"), &expected, 1e-14);

        let x = [(1.0, 1.0), (2.0, -1.0), (3.0, 1.0), (4.0, -1.0)]
            .map(|(re, im)| Complex64::new(re, im));
        let expected: Vec<_> = ifft(&x, None)
            .expect("ifft")
            .iter()
            .map(|v| v * 2.0)
            .collect();
        close(&frft_complex(&x, 3.0, None).expect("3"), &expected, 1e-14);
        close(&frft_complex(&x, 4.0, None).expect("4"), &x, 1e-14);
    }

    #[test]
    fn test_frft_keeps_energy() {
        for n in [1, 2, 7, 64, 255, 1024] {
            let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.7).sin() + 0.1).collect();
            let expected: f64 = x.iter().map(|v| v * v).sum();
            for order in [0.05, 0.5, 0.97, 1.3, 1.99, 2.5, 3.6, -0.5, 7.7] {
                let z: Vec<_> = x.iter().map(|&v| Complex64::from(v)).collect();
                let mut results = vec![
                    frft(&x, order, None),
                    frft(&x, order, Some(0.5)),
                    frft_stable(&x, order),
                    frft_bandwidth_saturated_simd(&z, order, None),
                    frft_near_special_case_bandwidth_saturated_simd(&z, order),
                    frft_stable_bandwidth_saturated_simd(&x, order),
                ];
                if n < 300 {
                    results.push(frft_dft(&x, order));
                }
                for (i, y) in results.into_iter().enumerate() {
                    let ratio = energy(&y.expect("valid order")) / expected;
                    assert!((ratio - 1.0).abs() < 1e-11, "{i} {n} {order}: {ratio}");
                }
            }
        }
    }

    /// A wave packet moves along a circle in the time-frequency plane.
    #[test]
    fn test_frft_of_wave_packet() {
        let n = 256;
        let time = |j: usize, d: f64| {
            let j = if j < n / 2 {
                j as f64
            } else {
                j as f64 - n as f64
            };
            j * d / (n as f64).sqrt()
        };
        for (t0, f0) in [(0.0, 0.0), (2.0, 1.0), (-1.5, 2.5)] {
            for i in 0..27 {
                let order = f64::from(i) * 0.15;
                let phi = order * PI / 2.0;
                for d in [1.0, 0.9, 1.2] {
                    let x: Vec<_> = (0..n).map(|j| packet(time(j, d), t0, f0, 0.0)).collect();
                    let y = frft_complex(&x, order, Some(d)).expect("valid order");
                    let out = phi.sin().hypot(d * d * phi.cos()) / d;
                    let scale = (out / d).sqrt();
                    let expected: Vec<_> = (0..n)
                        .map(|j| packet(time(j, out), t0, f0, phi) * scale)
                        .collect();
                    close(&y, &expected, 1e-7);
                }
            }
        }
    }

    #[test]
    fn test_frft_additivity() {
        let n = 64;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 5.0 * f64::from(i) / f64::from(n)).sin())
            .collect();
        for (a, b) in [(0.25, 0.35), (0.5, 0.5), (1.9, 1.4)] {
            let direct = frft_dft(&signal, a + b).expect("a + b");
            let first = frft_dft(&signal, a).expect("a");
            let second = crate::fractional::dfrft(&first, b).expect("b");
            close(&direct, &second, 1e-12);
        }
        // The fast transform needs a signal that is zero at the ends.
        let x: Vec<_> = (0..n)
            .map(|j| {
                let j = if j < 32 {
                    f64::from(j)
                } else {
                    f64::from(j - n)
                };
                packet(j / 8.0, 0.5, -0.8, 0.0)
            })
            .collect();
        let direct = frft_complex(&x, 0.6, None).expect("0.6");
        let first = frft_complex(&x, 0.25, None).expect("0.25");
        close(
            &direct,
            &frft_complex(&first, 0.35, None).expect("0.35"),
            1e-7,
        );
    }

    #[test]
    fn test_frft_linearity() {
        let x: Vec<_> = (0..64)
            .map(|i| Complex64::cis(f64::from(i * i) * 0.1))
            .collect();
        let y: Vec<_> = (0..64).map(|i| Complex64::new(f64::from(i), 1.0)).collect();
        let sum: Vec<_> = x.iter().zip(&y).map(|(x, y)| x * 2.0 + y * 3.0).collect();
        let fx = frft_complex(&x, 0.5, None).expect("x");
        let fy = frft_complex(&y, 0.5, None).expect("y");
        let expected: Vec<_> = fx.iter().zip(&fy).map(|(x, y)| x * 2.0 + y * 3.0).collect();
        close(
            &frft_complex(&sum, 0.5, None).expect("sum"),
            &expected,
            1e-11,
        );
    }

    #[test]
    fn test_frft_invalid_arguments() {
        assert!(frft::<f64>(&[], 0.5, None).is_err());
        assert!(frft(&[1.0, 2.0], f64::NAN, None).is_err());
        assert!(frft(&[1.0, 2.0], 0.5, Some(0.0)).is_err());
        assert!(frft(&[1.0, 2.0], 0.5, Some(f64::NAN)).is_err());
        assert!(frft_dft(&[1.0, 2.0], f64::INFINITY).is_err());
    }
}
