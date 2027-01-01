//! Logarithmic integral functions
//!
//! This module provides implementations of the logarithmic integral functions.
//!
//! ## Functions
//!
//! * `li(x)`: Logarithmic integral li(x) = ∫₀ˣ dt/ln(t), the principal value for x > 1
//! * `li_complex(z)`: Complex logarithmic integral
//! * `expint(n, x)`: Exponential integral Eₙ(x) = ∫₁^∞ e^(-xt)/tⁿ dt
//! * `e1(x)`: Exponential integral E₁(x) = ∫ₓ^∞ e⁻ᵗ/t dt
//! * `si(x)`: Sine integral Si(x) = ∫₀ˣ sin(t)/t dt
//! * `ci(x)`: Cosine integral Ci(x) = -∫ₓ^∞ cos(t)/t dt
//! * `shi(x)`: Hyperbolic sine integral Shi(x) = ∫₀ˣ sinh(t)/t dt
//! * `chi(x)`: Hyperbolic cosine integral Chi(x) = γ + ln(x) + ∫₀ˣ (cosh(t)-1)/t dt
//! * `polylog(s, x)`: Polylogarithm Li_s(x) = Σ_{k=1}^∞ x^k / k^s
//!
//! ## References
//!
//! 1. Abramowitz, M. and Stegun, I. A. (1972). Handbook of Mathematical Functions.
//! 2. NIST Digital Library of Mathematical Functions.
//! 3. Press, W. H., Teukolsky, S. A., Vetterling, W. T., and Flannery, B. P. (2007).
//!    Numerical Recipes in C++: The Art of Scientific Computing.

use crate::exponential_integrals as kernels;
use crate::validation::check_positive;
use crate::{SpecialError, SpecialResult};
use scirs2_core::numeric::Complex64;

/// Logarithmic integral li(x) = ∫₀ˣ dt/ln(t) = Ei(ln x)
///
/// For x > 1 the integral is the principal value, because the integrand has a pole at t = 1.
/// The integral from 2 on, often written Li(x), is `li(x) - li(2.0)`.
///
/// # Arguments
///
/// * `x` - Input value, x > 0 and x != 1
///
/// # Returns
///
/// * `SpecialResult<f64>` - The logarithmic integral of x
///
/// # Examples
///
/// ```
/// use scirs2_special::li;
///
/// // mpmath: li(3) = 2.163588594667192...
/// let result = li(3.0).unwrap();
/// assert!((result - 2.163588594667192).abs() < 1e-14);
///
/// // At x = 1 the integral diverges
/// assert!(li(1.0).is_err());
/// ```
///
/// # References
///
/// 1. Abramowitz, M. and Stegun, I. A. (1972). Handbook of Mathematical Functions, Section 5.
#[allow(dead_code)]
pub fn li(x: f64) -> SpecialResult<f64> {
    // Check for domain error
    check_positive(x, "x")?;

    if x == 1.0 {
        return Err(SpecialError::DomainError(String::from(
            "Logarithmic integral has a singularity at x = 1",
        )));
    }

    Ok(kernels::ei(x.ln()))
}

/// Logarithmic integral of a complex number, li(z) = ∫₀ᶻ dt/ln(t) = Ei(ln z)
///
/// The branch is that of mpmath's `li`: for x > 1 the values above and below the real axis differ
/// from the principal value `li(x)` by nothing, and for 0 < x < 1 by ±πi.
///
/// # Arguments
///
/// * `z` - A complex input value, not 0 or 1
///
/// # Returns
///
/// * `SpecialResult<Complex64>` - The logarithmic integral of z
///
/// # Examples
///
/// ```
/// use scirs2_special::{li, li_complex};
/// use scirs2_core::numeric::Complex64;
///
/// // On the positive real axis it is the real function
/// let result = li_complex(Complex64::new(3.0, 0.0)).unwrap();
/// assert_eq!(result.re, li(3.0).unwrap());
/// assert_eq!(result.im, 0.0);
///
/// // Test singularity
/// assert!(li_complex(Complex64::new(1.0, 0.0)).is_err());
/// ```
#[allow(dead_code)]
pub fn li_complex(z: Complex64) -> SpecialResult<Complex64> {
    if z.re == 0.0 && z.im == 0.0 {
        return Err(SpecialError::DomainError(
            "Logarithmic integral is not defined at z = 0".to_string(),
        ));
    }

    // For a positive real argument, use the real implementation
    if z.im == 0.0 && z.re > 0.0 {
        return Ok(Complex64::new(li(z.re)?, 0.0));
    }

    Ok(kernels::ei_strip(z.ln()))
}

/// Exponential integral E₁(x) = ∫ₓ^∞ e⁻ᵗ/t dt
///
/// # Arguments
///
/// * `x` - A floating-point input value, must be positive
///
/// # Returns
///
/// * `SpecialResult<f64>` - The exponential integral E₁(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::e1;
///
/// // Test positive argument
/// let result = e1(1.5).unwrap();
/// assert!(result > 0.0 && result < 1.0);
///
/// // Test domain error for non-positive argument
/// assert!(e1(0.0).is_err());
/// ```
#[allow(dead_code)]
pub fn e1(x: f64) -> SpecialResult<f64> {
    if x <= 0.0 {
        return Err(SpecialError::DomainError(String::from(
            "Exponential integral E₁(x) requires x > 0",
        )));
    }

    Ok(kernels::e1(x))
}

/// Exponential integral of order n, Eₙ(x) = ∫₁^∞ e^(-xt)/tⁿ dt
///
/// # Arguments
///
/// * `n` - Order of the exponential integral (integer)
/// * `x` - A floating-point input value, must be positive, or 0 for n > 1
///
/// # Returns
///
/// * `SpecialResult<f64>` - The exponential integral E₍ₙ₎(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::expint;
///
/// // Test E₁
/// let result1 = expint(1, 2.0).unwrap();
/// assert!(result1 > 0.0 && result1 < 1.0);
///
/// // Test E₂
/// let result2 = expint(2, 2.0).unwrap();
/// assert!(result2 > 0.0 && result2 < 1.0);
///
/// // Test domain error
/// assert!(expint(1, 0.0).is_err());
/// ```
#[allow(dead_code)]
pub fn expint(n: i32, x: f64) -> SpecialResult<f64> {
    if x.is_nan() || x < 0.0 || (x == 0.0 && n <= 1) {
        return Err(SpecialError::DomainError(format!(
            "Exponential integral E₍{n}₎({x}) is not defined"
        )));
    }

    let Ok(order) = u32::try_from(n) else {
        return Err(SpecialError::DomainError(String::from(
            "Order n must be non-negative",
        )));
    };

    if order == 0 {
        // E₀(x) = e^(-x)/x
        return Ok((-x).exp() / x);
    }

    Ok(kernels::en(order, x))
}

/// Sine integral, Si(x) = ∫₀ˣ sin(t)/t dt
///
/// The sine integral is a special function that appears in various
/// applications including signal processing, Fourier analysis, and
/// diffraction theory.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `SpecialResult<f64>` - The sine integral at x
///
/// # Examples
///
/// ```
/// use scirs2_special::si;
///
/// // Test at zero
/// assert_eq!(si(0.0).unwrap(), 0.0);
///
/// // Test positive value
/// let result = si(2.0).unwrap();
/// assert!(result > 1.0 && result < 2.0);
/// ```
#[allow(dead_code)]
pub fn si(x: f64) -> SpecialResult<f64> {
    // For x = 0, the sine integral is 0
    if x == 0.0 {
        return Ok(0.0);
    }

    Ok(kernels::sine_cosine_integrals(x.abs()).0.copysign(x))
}

/// Cosine integral, Ci(x) = -∫ₓ^∞ cos(t)/t dt = γ + ln(x) + ∫₀ˣ (cos(t)-1)/t dt
///
/// The cosine integral is a special function that appears in various
/// applications including wave phenomena and antenna theory.
///
/// # Arguments
///
/// * `x` - Input value, must be positive
///
/// # Returns
///
/// * `SpecialResult<f64>` - The cosine integral at x
///
/// # Examples
///
/// ```
/// use scirs2_special::ci;
///
/// let result = ci(1.0).unwrap();
/// // Ci(1) ≈ 0.337
/// assert!((result - 0.337).abs() < 1e-3);
/// ```
#[allow(dead_code)]
pub fn ci(x: f64) -> SpecialResult<f64> {
    // Check domain
    if x <= 0.0 {
        return Err(SpecialError::DomainError(String::from(
            "Cosine integral is defined only for x > 0",
        )));
    }

    Ok(kernels::sine_cosine_integrals(x).1)
}

/// Hyperbolic sine integral, Shi(x) = ∫₀ˣ sinh(t)/t dt
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `SpecialResult<f64>` - The hyperbolic sine integral at x
///
/// # Examples
///
/// ```
/// use scirs2_special::shi;
///
/// // Test at zero
/// assert_eq!(shi(0.0).unwrap(), 0.0);
///
/// // mpmath: Shi(1.5) = 1.7006525157682152...
/// let result = shi(1.5).unwrap();
/// assert!((result - 1.7006525157682152).abs() < 1e-14);
/// ```
#[allow(dead_code)]
pub fn shi(x: f64) -> SpecialResult<f64> {
    // For x = 0, the hyperbolic sine integral is 0
    if x == 0.0 {
        return Ok(0.0);
    }

    Ok(kernels::shi(x.abs()).copysign(x))
}

/// Hyperbolic cosine integral, Chi(x) = γ + ln(x) + ∫₀ˣ (cosh(t)-1)/t dt
///
/// # Arguments
///
/// * `x` - Input value, must be positive
///
/// # Returns
///
/// * `SpecialResult<f64>` - The hyperbolic cosine integral at x
///
/// # Examples
///
/// ```
/// use scirs2_special::chi;
///
/// // Test positive value
/// let result = chi(2.0).unwrap();
/// assert!(result > 2.0 && result < 4.0);
///
/// // Test domain error for non-positive
/// assert!(chi(0.0).is_err());
/// ```
#[allow(dead_code)]
pub fn chi(x: f64) -> SpecialResult<f64> {
    // Check domain
    if x <= 0.0 {
        return Err(SpecialError::DomainError(String::from(
            "Hyperbolic cosine integral is defined only for x > 0",
        )));
    }

    Ok(kernels::chi(x))
}

/// Polylogarithm function Li_s(x) = Σ_{k=1}^∞ x^k / k^s
///
/// # Arguments
///
/// * `s` - Order of the polylogarithm (real number)
/// * `x` - Real argument, −1 ≤ x ≤ 1
///
/// # Returns
///
/// * `SpecialResult<f64>` - The polylogarithm value.  Li_s(1) = ζ(s) for
///   s > 1; Li_s(−1) = −η(s) for every s.
///
/// # Errors
///
/// * `DomainError` for x = 1 with s ≤ 1 (divergent), for x > 1 (the value
///   is complex) and for x < −1 (not implemented for the real function; use
///   `polylogarithm::polylogarithm` with a complex argument).
///
/// # Accuracy
///
/// Absolute error ≤ 1e-14 · (1 + |Li_s(x)|) against mpmath on the tested
/// grid (s from −3 to 20, x from −1 to 1), and for −100 ≤ s ≤ −6 with
/// −1 < x < 0 (|Li| up to 1e108) absolute error ≤ 1e-13 · (|Li_s(x)| +
/// |Li_{s−1}(x)|) — relative where the function is well conditioned; near
/// its real zeros the rounding of x alone costs |Li_{s−1}(x)|·ε.  Other
/// orders below −3 (non-integer s with x > 0, or s < −100) are computed by
/// the same formulas but are not covered by the reference tests.  The
/// algorithms (series, Cohen–Villegas–Zagier acceleration, expansion about
/// x = 1 in ln x using the crate's ζ on the whole real line, Eulerian
/// polynomials for integer s ≤ 0, the expansion 2Γ(1−s) Re Σ (ln(1/|x|) −
/// iπ(2j+1))^(s−1) for s ≤ −6, x < 0) are described in `src/zeta/polylog.rs`.
///
/// # Examples
///
/// ```
/// use scirs2_special::polylog;
///
/// // Li₂(1/2) = π²/12 − (ln 2)²/2 = 0.5822405264650125...
/// let result = polylog(2.0, 0.5).unwrap();
/// assert!((result - 0.5822405264650125).abs() < 1e-15);
///
/// // Li₂(0.9) = 1.2997147230049588...
/// let li2 = polylog(2.0, 0.9).expect("polylog(2, 0.9) is defined");
/// assert!((li2 - 1.2997147230049588).abs() < 1e-14);
/// ```
pub fn polylog(s: f64, x: f64) -> SpecialResult<f64> {
    crate::zeta::li_real(s, x).map_err(|msg| SpecialError::DomainError(msg.to_string()))
}

/// Computes both sine and cosine integrals simultaneously: (Si(x), Ci(x))
///
/// This function efficiently computes both Si(x) and Ci(x) functions at once,
/// which is more efficient than calling them separately and is the same as SciPy's sici.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `SpecialResult<(f64, f64)>` - Tuple of (Si(x), Ci(x)).  For negative x the
///   second value is the real part Ci(|x|), and for x = 0 it is −∞
///
/// # Examples
///
/// ```
/// use scirs2_special::sici;
///
/// let (si_val, ci_val) = sici(1.0).unwrap();
/// // SciPy reference: sici(1.0) = (0.9460830703671831, 0.3374039229009682)
/// assert!((si_val - 0.9460830703671831).abs() < 1e-8);
/// assert!((ci_val - 0.3374039229009682).abs() < 1e-8);
/// ```
#[allow(dead_code)]
pub fn sici(x: f64) -> SpecialResult<(f64, f64)> {
    if x == 0.0 {
        return Ok((x, f64::NEG_INFINITY));
    }
    if x.is_infinite() {
        let si = std::f64::consts::FRAC_PI_2.copysign(x);
        return Ok((si, if x > 0.0 { 0.0 } else { f64::NAN }));
    }
    let (si, ci) = kernels::sine_cosine_integrals(x.abs());
    Ok((si.copysign(x), ci))
}

/// Computes both hyperbolic sine and cosine integrals simultaneously: (Shi(x), Chi(x))
///
/// This function efficiently computes both Shi(x) and Chi(x) functions at once,
/// which is more efficient than calling them separately and is the same as SciPy's shichi.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `SpecialResult<(f64, f64)>` - Tuple of (Shi(x), Chi(x)).  For negative x the
///   second value is the real part Chi(|x|), and for x = 0 it is −∞
///
/// # Examples
///
/// ```
/// use scirs2_special::shichi;
///
/// let (shi_val, chi_val) = shichi(1.0).unwrap();
/// // SciPy reference: shichi(1.0) = (1.0572508753757286, 0.8378669409802082)
/// assert!((shi_val - 1.0572508753757286).abs() < 1e-10);
/// assert!((chi_val - 0.8378669409802082).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn shichi(x: f64) -> SpecialResult<(f64, f64)> {
    if x == 0.0 {
        return Ok((x, f64::NEG_INFINITY));
    }
    if x.is_infinite() {
        return Ok((x, f64::INFINITY));
    }
    let size = x.abs();
    Ok((kernels::shi(size).copysign(x), kernels::chi(size)))
}

/// Spence's function (dilogarithm): Li₂(x) = -∫₀ˣ ln(1-t)/t dt
///
/// Spence's function in the SciPy convention,
/// spence(x) = ∫₁ˣ ln(t)/(t − 1) dt = Li₂(1 − x), real for x ≥ 0.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `SpecialResult<f64>` - Spence's function value
///
/// # Mathematical Properties
///
/// * spence(0) = π²/6
/// * spence(1) = 0
/// * spence(2) = Li₂(−1) = −π²/12
/// * x < 0: `DomainError` (the value is complex; SciPy returns NaN)
///
/// # Examples
///
/// ```
/// use scirs2_special::spence;
/// use std::f64::consts::PI;
///
/// // Test spence(0) = π²/6
/// let result = spence(0.0).unwrap();
/// let expected = PI * PI / 6.0;
/// assert!((result - expected).abs() < 1e-10);
///
/// // Test spence(1) = 0
/// let result = spence(1.0).unwrap();
/// assert!(result.abs() < 1e-10);
///
/// // spence(3) = Li₂(−2) = −1.4367463668836808... (mpmath)
/// let result = spence(3.0).expect("spence(3) is defined");
/// assert!((result + 1.4367463668836808).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn spence(x: f64) -> SpecialResult<f64> {
    if x.is_nan() {
        return Err(SpecialError::DomainError("Input is NaN".to_string()));
    }
    if x < 0.0 {
        return Err(SpecialError::DomainError(
            "spence: x < 0 gives a complex value (Li₂(1 - x) with 1 - x > 1)".to_string(),
        ));
    }
    if x == f64::INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    // spence(x) = Li₂(1 − x); 1 − x is exact for x in [0.5, 2], and the
    // real-polylogarithm kernel covers 1 − x ≤ −1 by the s = 2 inversion
    crate::zeta::li_real(2.0, 1.0 - x).map_err(|msg| SpecialError::DomainError(msg.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::numeric::Complex64;

    #[test]
    fn integral_pairs_on_the_whole_axis() {
        // mpmath: si(2), re(ci(-2)), shi(2), re(chi(-2))
        let (si, ci) = sici(-2.0).expect("real part");
        assert!((si + 1.6054129768026948).abs() < 1e-14 && (ci - 0.422980828774865).abs() < 1e-14);
        let (shi, chi) = shichi(-2.0).expect("real part");
        assert!(
            (shi + 2.5015674333549756).abs() < 1e-14 && (chi - 2.4526669226469147).abs() < 1e-14
        );
        for pair in [sici(0.0), shichi(0.0)] {
            assert_eq!(pair.expect("limit"), (0.0, f64::NEG_INFINITY));
        }
        assert_eq!(
            sici(f64::INFINITY).expect("limit"),
            (std::f64::consts::FRAC_PI_2, 0.0)
        );
        assert!(sici(f64::NEG_INFINITY).expect("limit").1.is_nan());
        assert_eq!(
            shichi(f64::NEG_INFINITY).expect("limit"),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
        assert!(sici(f64::NAN).expect("propagates").0.is_nan());
        assert!(shichi(f64::NAN).expect("propagates").1.is_nan());
    }

    #[test]
    fn test_logarithmic_integral_real() {
        // mpmath.li
        let test_cases = [
            (0.5, -0.378_671_043_061_087_98),
            (1.5, 0.125_064_986_315_296_36),
            (2.0, 1.045_163_780_117_492_8),
            (3.0, 2.163_588_594_667_192),
            (5.0, 3.634588310032652),
            (10.0, 6.165599504787298),
        ];

        for (x, expected) in test_cases {
            if let Ok(result) = li(x) {
                let rel_error = (result - expected).abs() / expected.abs();
                assert!(
                    rel_error < 1e-10,
                    "Li({x}) = {result}, expected {expected}, rel error: {rel_error}"
                );
            } else {
                panic!("Failed to compute Li({x})!");
            }
        }

        // Test singularity
        assert!(li(1.0).is_err());
    }

    #[test]
    fn test_exponential_integral() {
        // mpmath.e1
        let e1_cases = [
            (0.1, 1.8229239584193906),
            (0.5, 0.5597735947761608),
            (1.0, 0.21938393439552029),
            (2.0, 0.04890051070806112),
            (5.0, 0.0011482955912753257),
        ];

        for (x, expected) in e1_cases {
            if let Ok(result) = e1(x) {
                assert_relative_eq!(result, expected, epsilon = 1e-10);
            } else {
                panic!("Failed to compute E₁({x})!");
            }
        }

        // Test higher order exponential integrals
        for n in 1..=5 {
            if let Ok(result) = expint(n, 1.0) {
                // Just verify computation succeeds
                assert!(result.abs() < 1.0);
            } else {
                panic!("Failed to compute E₍{n}₎(1.0)!");
            }
        }
    }

    #[test]
    fn test_sine_cosine_integrals() {
        // Test Si(x) with SciPy reference values
        let si_test_cases = [
            (0.0, 0.0000000000000000),
            (1.0, 0.9460830703671831),  // SciPy: sici(1.0)[0]
            (2.0, 1.6054129768026950),  // SciPy: sici(2.0)[0]
            (5.0, 1.5499312449446740),  // SciPy: sici(5.0)[0]
            (10.0, 1.6583475942188739), // SciPy: sici(10.0)[0]
        ];

        for (x, expected) in si_test_cases {
            if let Ok(result) = si(x) {
                assert_relative_eq!(result, expected, epsilon = 1e-10);
            } else {
                panic!("Failed to compute Si({x})!");
            }
        }

        // Test Ci(x) with SciPy reference values
        let ci_test_cases = [
            (0.5, -0.1777840788066129), // SciPy: sici(0.5)[1]
            (1.0, 0.3374039229009682),  // SciPy: sici(1.0)[1]
            (2.0, 0.4229808287748650),  // SciPy: sici(2.0)[1]
            (5.0, -0.1900297496566439), // SciPy: sici(5.0)[1]
        ];

        for (x, expected) in ci_test_cases {
            if let Ok(result) = ci(x) {
                assert_relative_eq!(result, expected, epsilon = 1e-10);
            } else {
                panic!("Failed to compute Ci({x})!");
            }
        }
    }

    #[test]
    fn test_hyperbolic_integrals() {
        // Test Shi(x) with SciPy reference values
        let shi_values = [
            (0.0, 0.0),
            (0.1, 0.1000555722250570), // SciPy: shichi(0.1)[0]
            (0.5, 0.5069967498196671), // SciPy: shichi(0.5)[0]
            (1.0, 1.0572508753757286), // SciPy: shichi(1.0)[0]
            (2.0, 2.5015674333549760), // SciPy: shichi(2.0)[0]
        ];

        for (x, expected) in shi_values {
            if let Ok(result) = shi(x) {
                assert_relative_eq!(result, expected, epsilon = 1e-10);
            } else {
                panic!("Failed to compute Shi({x})!");
            }
        }

        // Test Chi(x) with SciPy reference values
        let chi_values = [
            (0.5, -0.0527768449564936), // SciPy: shichi(0.5)[1]
            (1.0, 0.8378669409802082),  // SciPy: shichi(1.0)[1]
            (2.0, 2.4526669226469147),  // SciPy: shichi(2.0)[1]
        ];

        for (x, expected) in chi_values {
            if let Ok(result) = chi(x) {
                assert_relative_eq!(result, expected, epsilon = 1e-10);
            } else {
                panic!("Failed to compute Chi({x})!");
            }
        }
    }

    #[test]
    fn test_polylogarithm() {
        // Test polylogarithm with exact computed values
        let li2_cases = [
            (0.0, 0.0),
            (0.5, 0.582_240_526_465_012_5),
            // mpmath: Li₂(0.9) = 1.2997147230049587...
            (0.9, 1.299_714_723_004_958_7),
        ];

        for (x, expected) in li2_cases {
            if let Ok(result) = polylog(2.0, x) {
                assert_relative_eq!(result, expected, epsilon = 1e-15);
            } else {
                panic!("Failed to compute Li₂({x})!");
            }
        }

        // Test special value: Li₂(1) = π²/6
        if let Ok(li2_1) = polylog(2.0, 1.0) {
            let pi_sq_6 = std::f64::consts::PI.powi(2) / 6.0;
            assert_relative_eq!(li2_1, pi_sq_6, epsilon = 4e-16);
        } else {
            panic!("Failed to compute Li₂(1)!");
        }
    }

    #[test]
    fn test_complex_li() {
        // Test li_complex for real values matches li
        let z1 = Complex64::new(2.0, 0.0);
        if let (Ok(li_real), Ok(li_complex)) = (li(2.0), li_complex(z1)) {
            assert_relative_eq!(li_real, li_complex.re, epsilon = 1e-10);
            assert_relative_eq!(li_complex.im, 0.0, epsilon = 1e-10);
        } else {
            panic!("Failed to compute li_complex for real value!");
        }

        // Test a complex value
        let z2 = Complex64::new(2.0, 1.0);
        if let Ok(result) = li_complex(z2) {
            // Just verify computation succeeds and result is complex
            assert!(result.im.abs() > 0.01);
        } else {
            panic!("Failed to compute li_complex for complex value!");
        }
    }
}
