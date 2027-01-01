//! Fractional Fourier transform from the eigenvectors of the DFT
//!
//! C. Candan, M. A. Kutay, H. M. Ozaktas, "The discrete fractional Fourier
//! transform", IEEE Trans. Signal Process. 48 (2000) 1329-1337.

use crate::dft_power;
use crate::error::FFTResult;
use scirs2_core::numeric::Complex64;

/// The DFT divided by √n, to the power `alpha`
///
/// The eigenvectors are taken from a matrix that commutes with the DFT, and sorted
/// like the Hermite functions. The result has the energy of the input, and orders
/// add up exactly.
pub fn frft_dft<T>(x: &[T], alpha: f64) -> FFTResult<Vec<Complex64>>
where
    T: Copy + Into<f64>,
{
    let x: Vec<Complex64> = x.iter().map(|&v| Complex64::from(v.into())).collect();
    dft_power::exact(&x, dft_power::checked(alpha)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_dft_identity() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let result = frft_dft(&signal, 0.0).expect("Operation failed");
        for (i, &val) in signal.iter().enumerate() {
            assert_relative_eq!(result[i].re, val, epsilon = 1e-10);
            assert_relative_eq!(result[i].im, 0.0, epsilon = 1e-10);
        }
        assert!(frft_dft::<f64>(&[], 0.3).expect("empty").is_empty());
    }

    #[test]
    fn test_dft_energy_conservation() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for alpha in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5] {
            let result = frft_dft(&signal, alpha).expect("Operation failed");
            let energy: f64 = result.iter().map(|c| c.norm_sqr()).sum();
            assert_relative_eq!(energy, 204.0, epsilon = 1e-10);
        }
    }
}
