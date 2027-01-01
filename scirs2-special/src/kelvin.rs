//! Kelvin functions
//!
//! This module provides implementations of Kelvin functions and their derivatives.
//! Kelvin functions arise in the study of wave propagation in cylindrical media
//! and are closely related to Bessel functions.
//!
//! The Kelvin functions include:
//!
//! - ber(x): Real part of I₀(x·e^(πi/4)) = J₀(x·e^(3πi/4))
//! - bei(x): Imaginary part of I₀(x·e^(πi/4))
//! - ker(x): Real part of K₀(x·e^(πi/4))
//! - kei(x): Imaginary part of K₀(x·e^(πi/4))
//!
//! And their derivatives:
//!
//! - berp(x): Derivative of ber(x)
//! - beip(x): Derivative of bei(x)
//! - kerp(x): Derivative of ker(x)
//! - keip(x): Derivative of kei(x)

use crate::bessel::modified::kernel::{i01_complex_scaled, k01_complex_scaled};
use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

/// Euler's constant γ
const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

/// Largest argument for which the power series are used.  Up to here the real and the
/// imaginary parts keep their relative accuracy, also where they differ widely in size.
const SERIES_LIMIT: f64 = 2.5;

/// Compute all Kelvin functions and their derivatives at once.
///
/// This function returns four complex numbers representing the Kelvin functions
/// and their derivatives:
/// - Be = ber(x) + i·bei(x)
/// - Ke = ker(x) + i·kei(x)
/// - Bep = berp(x) + i·beip(x)
/// - Kep = kerp(x) + i·keip(x)
///
/// Special arguments:
/// - x = 0: ber(0) = 1, bei(0) = 0, ker(0) = ∞, kei(0) = -π/4
/// - x < 0: ber and bei are even, their derivatives odd; ker and kei are complex
///   there, so that Ke and Kep are NaN (as in SciPy)
///
/// Power series (DLMF 10.65) are used for small x, exponentially convergent
/// trapezoidal sums of integral representations of I₀, I₁, K₀ and K₁ for the others.
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * A tuple of four complex numbers: (Be, Ke, Bep, Kep)
///
/// # Errors
///
/// Returns a `SpecialError::DomainError` error if the input is NaN
///
/// # Examples
///
/// ```
/// use scirs2_special::kelvin;
///
/// let (be, ke, bep, kep) = kelvin(2.0).unwrap();
/// assert!((be.re - 0.751_734_182_713_808_2).abs() < 1e-14); // ber(2)
/// assert!((ke.im + 0.202_400_067_764_704_3).abs() < 1e-14); // kei(2)
/// println!("ber'(2.0) + i·bei'(2.0) = {} + {}i", bep.re, bep.im);
/// println!("ker'(2.0) + i·kei'(2.0) = {} + {}i", kep.re, kep.im);
/// ```
pub fn kelvin(x: f64) -> SpecialResult<(Complex64, Complex64, Complex64, Complex64)> {
    if x.is_nan() {
        return Err(SpecialError::DomainError("NaN input to kelvin".to_string()));
    }

    if x == 0.0 {
        return Ok((
            Complex64::new(1.0, 0.0),
            Complex64::new(f64::INFINITY, -FRAC_PI_4),
            Complex64::new(0.0, 0.0),
            Complex64::new(f64::NEG_INFINITY, 0.0),
        ));
    }

    if x < 0.0 {
        let (be, _, bep, _) = kelvin(-x)?;
        let nan = Complex64::new(f64::NAN, f64::NAN);
        return Ok((be, nan, -bep, nan));
    }

    if x <= SERIES_LIMIT {
        return Ok(kelvin_series(x));
    }

    let zero = Complex64::new(0.0, 0.0);
    // ker and kei underflow for x > 1060, ber and bei overflow for x > 1010
    if x > 1.0e4 {
        let nan = Complex64::new(f64::NAN, f64::NAN);
        return Ok((nan, zero, nan, zero));
    }

    // d/dx I₀(ux) = u I₁(ux) and d/dx K₀(ux) = -u K₁(ux) with u = e^(iπ/4)
    let u = Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let z = u * x;
    let (i0, i1) = i01_complex_scaled(z);
    let (k0, k1) = k01_complex_scaled(z);
    let phase = Complex64::from_polar(1.0, z.im);
    // Half factors: ber(1000) is finite although exp(1000/√2) is close to the limit
    let grow = (0.5 * z.re).exp();
    let decay = (-0.5 * z.re).exp();
    Ok((
        i0 * phase * grow * grow,
        k0 * phase.conj() * decay * decay,
        u * i1 * phase * grow * grow,
        -u * k1 * phase.conj() * decay * decay,
    ))
}

/// Power series for `0 < x ≤ SERIES_LIMIT`.
fn kelvin_series(x: f64) -> (Complex64, Complex64, Complex64, Complex64) {
    // I₀(z) = Σ w^k/k!², K₀(z) = -(ln(z/2) + γ) I₀(z) + Σ H_k w^k/k!², w = z²/4 = ix²/4
    // (DLMF 10.25.2, 10.31.2).  Powers of w are purely real or purely imaginary, so real
    // and imaginary parts are summed without mixing.
    let quarter = 0.25 * x * x;
    let mut size = 1.0;
    let mut harmonic = 0.0;
    let mut be = Complex64::new(1.0, 0.0);
    let mut extra = Complex64::new(0.0, 0.0);
    // x·d/dx multiplies w^k by 2k
    let mut dbe = Complex64::new(0.0, 0.0);
    let mut dextra = Complex64::new(0.0, 0.0);
    for k in 1..=40u32 {
        let kf = f64::from(k);
        size *= quarter / (kf * kf);
        harmonic += 1.0 / kf;
        let term = match k % 4 {
            0 => Complex64::new(size, 0.0),
            1 => Complex64::new(0.0, size),
            2 => Complex64::new(-size, 0.0),
            _ => Complex64::new(0.0, -size),
        };
        be += term;
        extra += term * harmonic;
        dbe += term * (2.0 * kf);
        dextra += term * (2.0 * kf * harmonic);
        if size < 1e-20 * quarter {
            break;
        }
    }
    let log = -Complex64::new((0.5 * x).ln() + EULER_GAMMA, FRAC_PI_4);
    let ke = log * be + extra;
    let kep = (log * dbe - be + dextra) / x;
    (be, ke, dbe / x, kep)
}

/// Compute the ber function, the real part of the Kelvin function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the ber function
///
/// # Examples
///
/// ```
/// use scirs2_special::ber;
///
/// let value = ber(1.5).unwrap();
/// assert!((value - 0.9210721835_f64).abs() < 1e-7);
/// ```
pub fn ber(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.0.re)
}

/// Compute the bei function, the imaginary part of the Kelvin function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the bei function
///
/// # Examples
///
/// ```
/// use scirs2_special::bei;
///
/// let value = bei(1.5).unwrap();
/// assert!((value - 0.5575600623_f64).abs() < 1e-7);
/// ```
pub fn bei(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.0.im)
}

/// Compute the ker function, the real part of the Kelvin K function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the ker function
///
/// # Examples
///
/// ```
/// use scirs2_special::ker;
///
/// let value = ker(1.5).unwrap();
/// assert!((value - 0.05293491548771046_f64).abs() < 1e-14);
/// ```
pub fn ker(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.1.re)
}

/// Compute the kei function, the imaginary part of the Kelvin K function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the kei function
///
/// # Examples
///
/// ```
/// use scirs2_special::kei;
///
/// let value = kei(1.5).unwrap();
/// assert!((value - (-0.3313955623385585_f64)).abs() < 1e-14);
/// ```
pub fn kei(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.1.im)
}

/// Compute the derivative of the ber function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the derivative of the ber function
///
/// # Examples
///
/// ```
/// use scirs2_special::berp;
///
/// let value = berp(1.5).unwrap();
/// assert!((value - (-0.21001101733128838_f64)).abs() < 1e-14);
/// ```
pub fn berp(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.2.re)
}

/// Compute the derivative of the bei function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the derivative of the bei function
///
/// # Examples
///
/// ```
/// use scirs2_special::beip;
///
/// let value = beip(1.5).unwrap();
/// assert!((value - 0.7302506739002735_f64).abs() < 1e-14);
/// ```
pub fn beip(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.2.im)
}

/// Compute the derivative of the ker function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the derivative of the ker function
///
/// # Examples
///
/// ```
/// use scirs2_special::kerp;
///
/// let value = kerp(1.5).unwrap();
/// assert!((value - (-0.29418159693160245_f64)).abs() < 1e-14);
/// ```
pub fn kerp(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.3.re)
}

/// Compute the derivative of the kei function
///
/// # Arguments
///
/// * `x` - Real input value
///
/// # Returns
///
/// * Real value of the derivative of the kei function
///
/// # Examples
///
/// ```
/// use scirs2_special::keip;
///
/// let value = keip(1.5).unwrap();
/// assert!((value - 0.29560808726071125_f64).abs() < 1e-14);
/// ```
pub fn keip(x: f64) -> SpecialResult<f64> {
    Ok(kelvin(x)?.3.im)
}
