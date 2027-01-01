//! Fast algorithm for the fractional Fourier transform
//!
//! H. M. Ozaktas, O. Arikan, M. A. Kutay, G. Bozdagi, "Digital computation of the
//! fractional Fourier transform", IEEE Trans. Signal Process. 44 (1996) 2141-2150.

use crate::dft_power;
use crate::error::FFTResult;
use scirs2_core::numeric::Complex64;

/// The fractional Fourier transform as a product of three chirps and an FFT
///
/// The result has the energy of the input. See [`crate::frft`] for the signals for
/// which it agrees with the integral.
pub fn frft_ozaktas<T>(x: &[T], alpha: f64) -> FFTResult<Vec<Complex64>>
where
    T: Copy + Into<f64>,
{
    let x: Vec<Complex64> = x.iter().map(|&v| Complex64::from(v.into())).collect();
    dft_power::fast(&x, dft_power::checked(alpha)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_ozaktas_identity() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let result = frft_ozaktas(&signal, 0.0).expect("Operation failed");
        for (i, &val) in signal.iter().enumerate() {
            assert_relative_eq!(result[i].re, val, epsilon = 1e-10);
            assert_relative_eq!(result[i].im, 0.0, epsilon = 1e-10);
        }
        assert!(frft_ozaktas::<f64>(&[], 0.3).expect("empty").is_empty());
    }

    #[test]
    fn test_ozaktas_energy_conservation() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for alpha in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5] {
            let result = frft_ozaktas(&signal, alpha).expect("Operation failed");
            let energy: f64 = result.iter().map(|c| c.norm_sqr()).sum();
            assert_relative_eq!(energy, 204.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_ozaktas_fourier() {
        let result = frft_ozaktas(&[1.0, 0.0, -1.0, 0.0], 1.0).expect("Operation failed");
        for (value, expected) in result.iter().zip([0.0, 1.0, 0.0, 1.0]) {
            assert_relative_eq!(value.re, expected, epsilon = 1e-14);
            assert_relative_eq!(value.im, 0.0, epsilon = 1e-14);
        }
    }
}
