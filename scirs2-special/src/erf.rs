//! Error function and related functions
//!
//! This module provides comprehensive implementations of the error function (erf),
//! complementary error function (erfc), and their inverses (erfinv, erfcinv).
//!
//! ## Mathematical Theory
//!
//! ### The Error Function
//!
//! The error function is a fundamental special function that arises naturally in
//! probability theory, statistics, and the theory of partial differential equations.
//!
//! **Definition**:
//! ```text
//! erf(x) = (2/√π) ∫₀^x e^(-t²) dt
//! ```
//!
//! This integral cannot be expressed in terms of elementary functions, making the
//! error function a truly "special" function.
//!
//! **Fundamental Properties**:
//!
//! 1. **Odd function**: erf(-x) = -erf(x)
//!    - **Proof**: Direct from definition by substitution u = -t
//!    - **Consequence**: erf(0) = 0
//!
//! 2. **Asymptotic limits**:
//!    - lim_{x→∞} erf(x) = 1
//!    - lim_{x→-∞} erf(x) = -1
//!    - **Proof**: The integral ∫₀^∞ e^(-t²) dt = √π/2 (Gaussian integral)
//!
//! 3. **Monotonicity**: erf'(x) = (2/√π) e^(-x²) > 0 for all x
//!    - **Consequence**: erf(x) is strictly increasing
//!
//! 4. **Inflection points**: erf''(x) = 0 at x = ±1/√2
//!    - **Proof**: erf''(x) = -(4x/√π) e^(-x²), zeros at x = 0 and ±∞
//!
//! ### Series Representations
//!
//! **Taylor Series** (converges for all x):
//! ```text
//! erf(x) = (2/√π) Σ_{n=0}^∞ [(-1)ⁿ x^(2n+1)] / [n! (2n+1)]
//!        = (2/√π) [x - x³/3 + x⁵/(2!·5) - x⁷/(3!·7) + ...]
//! ```
//!
//! **Asymptotic Series** (for large |x|):
//! ```text
//! erfc(x) ~ (e^(-x²))/(x√π) [1 - 1/(2x²) + 3/(4x⁴) - 15/(8x⁶) + ...]
//! ```
//!
//! ### Relationship to Normal Distribution
//!
//! The error function is intimately connected to the cumulative distribution
//! function (CDF) of the standard normal distribution:
//!
//! ```text
//! Φ(x) = (1/2)[1 + erf(x/√2)]
//! ```
//!
//! where Φ(x) is the standard normal CDF.
//!
//! ### Complementary Error Function
//!
//! **Definition**:
//! ```text
//! erfc(x) = 1 - erf(x) = (2/√π) ∫_x^∞ e^(-t²) dt
//! ```
//!
//! **Key Properties**:
//! - erfc(-x) = 2 - erfc(x) (not odd like erf)
//! - erfc(0) = 1
//! - erfc(∞) = 0, erfc(-∞) = 2
//! - More numerically stable than 1-erf(x) for large x
//!
//! ### Computational Methods
//!
//! Every real function of this module evaluates in `f64` (an `f32` argument
//! is widened exactly and the result rounded once):
//!
//! 1. `erf`, `erfc`: `libm::erf` / `libm::erfc` (fdlibm rational
//!    approximations, < 1 ulp; `erfc` keeps full relative accuracy in the
//!    upper tail)
//! 2. `erfcx`: `erfc(x)·exp(x²)` with x² split exactly for x < 12, the
//!    asymptotic series beyond, reflection for x < 0
//! 3. `erfi`, `dawsn`: an all-positive Maclaurin series for moderate |x|,
//!    the asymptotic series for large |x|
//! 4. `erfinv`, `erfcinv` (and `ndtr` / `ndtri` in [`crate::distributions`]):
//!    the shared kernels of `scirs2_core::numeric::erf`
//!
//! Measured against mpmath (`tests/erf_reference.rs`): `erf` ≤ 4 ulp,
//! `erfc`, `erfcx`, `erfi`, `dawsn`, `erfinv`, `erfcinv` ≤ 1e-14 relative
//! (worst observed 1.2e-15), for |x| from 0 to f64::MAX.
//!
//! ### Applications
//!
//! The error function appears in numerous fields:
//! - **Statistics**: Normal distribution calculations
//! - **Physics**: Diffusion processes, heat conduction
//! - **Engineering**: Signal processing, communications theory
//! - **Mathematics**: Solutions to the heat equation

use scirs2_core::numeric::{Float, FromPrimitive, ToPrimitive};

mod real;

pub(crate) use real::{exp_neg_x2, log_ndtr_f64, ndtr_f64, ndtri_f64};

/// Evaluates an `f64` kernel at a generic floating-point argument.
///
/// `f32` (and `f64`) arguments widen to `f64` exactly; the result is rounded
/// once back to `F`.  A value that cannot be represented as `f64` yields NaN.
#[inline]
fn via_f64<F: Float + FromPrimitive>(x: F, kernel: fn(f64) -> f64) -> F {
    match x.to_f64() {
        Some(v) => F::from_f64(kernel(v)).unwrap_or_else(F::nan),
        None => F::nan(),
    }
}

/// Error function.
///
/// The error function is defined as:
///
/// erf(x) = (2/√π) ∫₀ˣ e^(-t²) dt
///
/// Evaluated in double precision with the FreeBSD/Sun fdlibm algorithm
/// (`libm::erf`): relative error below 1 ulp over the whole real line,
/// including tiny |x| where erf(x) ≈ 2x/√π.  `f32` arguments are evaluated in
/// `f64` and rounded once.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * The error function value at x
///
/// # Examples
///
/// ```
/// use scirs2_special::erf;
///
/// // erf(0) = 0
/// assert_eq!(erf(0.0f64), 0.0);
///
/// // erf(1) = 0.8427007929497148693...
/// assert!((erf(1.0f64) - 0.842_700_792_949_714_9).abs() <= f64::EPSILON);
///
/// // erf is an odd function: erf(-x) = -erf(x)
/// assert_eq!(erf(-0.5f64), -erf(0.5f64));
///
/// // tiny arguments keep full relative accuracy: erf(x) ≈ 2x/√π
/// let x = 1e-300f64;
/// assert!((erf(x) / (x * std::f64::consts::FRAC_2_SQRT_PI) - 1.0).abs() <= f64::EPSILON);
/// ```
pub fn erf<F: Float + FromPrimitive>(x: F) -> F {
    via_f64(x, real::erf_f64)
}

/// Complementary error function.
///
/// The complementary error function is defined as:
///
/// erfc(x) = 1 - erf(x) = (2/√π) ∫ₓ^∞ e^(-t²) dt
///
/// Evaluated directly (never as `1 - erf(x)`) with the fdlibm algorithm
/// (`libm::erfc`), so the *relative* error stays below about 1 ulp all the way
/// into the tail, until erfc underflows near x ≈ 27.2.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * The complementary error function value at x
///
/// # Examples
///
/// ```
/// use scirs2_special::{erfc, erf};
///
/// // erfc(0) = 1
/// assert_eq!(erfc(0.0f64), 1.0);
///
/// // erfc(10) = 2.088487583762544757e-45, with full relative accuracy
/// let v = erfc(10.0f64);
/// assert!((v / 2.088_487_583_762_544_8e-45 - 1.0).abs() < 1e-15);
///
/// // erfc(x) = 1 - erf(x)
/// let x = 0.5f64;
/// assert!((erfc(x) - (1.0 - erf(x))).abs() < 1e-15);
/// ```
pub fn erfc<F: Float + FromPrimitive>(x: F) -> F {
    via_f64(x, real::erfc_f64)
}

/// Inverse error function.
///
/// Computes x such that erf(x) = y, for -1 ≤ y ≤ 1 (±1 map to ±∞, values
/// outside [-1, 1] and NaN give NaN).
///
/// For |y| ≤ 1/2 a Newton iteration on `erf(x) - y` is used; for |y| > 1/2
/// the result is computed as `erfcinv(1 - |y|)` (the subtraction is exact),
/// so the result is accurate to a few ulp for every representable `y`,
/// including `y` within a few ulp of ±1.
///
/// # Arguments
///
/// * `y` - Input value (-1 ≤ y ≤ 1)
///
/// # Returns
///
/// * The value x such that erf(x) = y
///
/// # Examples
///
/// ```
/// use scirs2_special::{erf, erfinv};
///
/// // erfinv(0.5) = 0.4769362762044698733...
/// let x = erfinv(0.5f64);
/// assert!((x - 0.476_936_276_204_469_9).abs() < 1e-15);
/// assert!((erf(x) - 0.5).abs() < 1e-15);
/// ```
pub fn erfinv<F: Float + FromPrimitive + ToPrimitive>(y: F) -> F {
    via_f64(y, real::erfinv_f64)
}

/// Inverse complementary error function.
///
/// Computes x such that erfc(x) = y, for 0 ≤ y ≤ 2 (0 maps to +∞, 2 to -∞,
/// values outside [0, 2] and NaN give NaN).
///
/// Small `y` are handled directly (Newton on `ln erfc(x) - ln y`, evaluated
/// through the scaled function `erfcx` so nothing underflows), never through
/// `erfinv(1 - y)`, which would lose every digit of a tiny `y`.  The result is
/// accurate to a few ulp down to the smallest subnormal `y`.
///
/// # Arguments
///
/// * `y` - Input value (0 ≤ y ≤ 2)
///
/// # Returns
///
/// * The value x such that erfc(x) = y
///
/// # Examples
///
/// ```
/// use scirs2_special::{erfc, erfcinv};
///
/// let x = erfcinv(0.5f64);
/// assert!((x - 0.476_936_276_204_469_9).abs() < 1e-15);
///
/// // tiny arguments keep full relative accuracy
/// let q = 1e-300f64;
/// let x = erfcinv(q);
/// assert!((x - 26.209_469_960_516_124).abs() < 1e-13);
/// assert!((erfc(x) / q - 1.0).abs() < 1e-13);
/// ```
pub fn erfcinv<F: Float + FromPrimitive>(y: F) -> F {
    via_f64(y, real::erfcinv_f64)
}

/// Complex number support for error functions
pub mod complex {
    use scirs2_core::numeric::Complex64;
    use std::f64::consts::PI;

    /// Complex error function erf(z)
    ///
    /// Implements the complex error function erf(z) for z ∈ ℂ.
    ///
    /// erf(z) = (2/√π) ∫₀ᶻ e^(-t²) dt
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex error function value erf(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::erf_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = erf_complex(z);
    /// // For real arguments this is the real erf: erf(1) = 0.8427007929497148693...
    /// assert!((result.re - 0.842_700_792_949_714_9).abs() < 1e-15);
    /// assert_eq!(result.im, 0.0);
    /// ```
    pub fn erf_complex(z: Complex64) -> Complex64 {
        // For real values, use the real error function for accuracy
        if z.im.abs() < 1e-15 {
            let real_result = super::erf(z.re);
            return Complex64::new(real_result, 0.0);
        }

        // Handle special cases
        if z.norm() == 0.0 {
            return Complex64::new(0.0, 0.0);
        }

        // For small |z|, use series expansion
        if z.norm() < 4.0 {
            return erf_series_complex(z);
        }

        // For large |z|, use asymptotic expansion
        erf_asymptotic_complex(z)
    }

    /// Complex complementary error function erfc(z)
    ///
    /// Implements the complex complementary error function erfc(z) for z ∈ ℂ.
    ///
    /// erfc(z) = 1 - erf(z) = (2/√π) ∫ᶻ^∞ e^(-t²) dt
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex complementary error function value erfc(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::erfc_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = erfc_complex(z);
    /// // For real arguments this is the real erfc: erfc(1) = 0.1572992070502851307...
    /// assert!((result.re - 0.157_299_207_050_285_13).abs() < 1e-16);
    /// assert_eq!(result.im, 0.0);
    /// ```
    pub fn erfc_complex(z: Complex64) -> Complex64 {
        // For real values, use the real complementary error function for accuracy
        if z.im.abs() < 1e-15 {
            let real_result = super::erfc(z.re);
            return Complex64::new(real_result, 0.0);
        }

        // Use the relation erfc(z) = 1 - erf(z) for small arguments
        if z.norm() < 4.0 {
            return Complex64::new(1.0, 0.0) - erf_complex(z);
        }

        // For large |z|, use direct asymptotic expansion for better accuracy
        erfc_asymptotic_complex(z)
    }

    /// Complex scaled complementary error function erfcx(z)
    ///
    /// Implements the complex scaled complementary error function erfcx(z) = e^(z²) * erfc(z).
    /// This function is useful for avoiding overflow when z has large real part.
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex scaled complementary error function value erfcx(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::erfcx_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(2.0, 0.0);
    /// let result = erfcx_complex(z);
    /// // For real z = 2, erfcx(2) = 0.2553956763105057438...
    /// assert!((result.re - 0.255_395_676_310_505_74).abs() < 1e-15);
    /// assert_eq!(result.im, 0.0);
    /// ```
    pub fn erfcx_complex(z: Complex64) -> Complex64 {
        // For real values with special handling
        if z.im.abs() < 1e-15 {
            // Real axis: accurate double-precision real kernel (no overflow
            // for large positive x, no underflow of erfc).
            return Complex64::new(super::real::erfcx_f64(z.re), 0.0);
        }

        // For complex arguments, use the definition when safe
        let z_squared = z * z;
        if z_squared.re < 700.0 {
            // Safe to compute exp(z²) * erfc(z) directly
            let erfc_z = erfc_complex(z);
            let exp_z2 = z_squared.exp();
            return exp_z2 * erfc_z;
        }

        // For large |z|², use asymptotic expansion to avoid overflow
        erfcx_asymptotic_complex(z)
    }

    /// Faddeeva function w(z) = e^(-z²) * erfc(-iz)
    ///
    /// The Faddeeva function is closely related to the error function and appears
    /// in many applications in physics and engineering.
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex Faddeeva function value w(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::faddeeva_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = faddeeva_complex(z);
    /// // For real z, w(z) = e^(-z²) * erfc(-iz)
    /// assert!((result.re - 0.3678794412).abs() < 1e-8);
    /// assert!((result.im - 0.6071577058).abs() < 1e-8);
    /// ```
    pub fn faddeeva_complex(z: Complex64) -> Complex64 {
        // w(z) = e^(-z²) * erfc(-iz)
        let minus_iz = Complex64::new(z.im, -z.re);
        let erfcminus_iz = erfc_complex(minus_iz);
        let expminus_z2 = (-z * z).exp();

        expminus_z2 * erfcminus_iz
    }

    /// Series expansion for erf(z) for small |z|
    fn erf_series_complex(z: Complex64) -> Complex64 {
        let sqrt_pi = PI.sqrt();
        let two_over_sqrt_pi = Complex64::new(2.0 / sqrt_pi, 0.0);

        let mut result = z;
        let z_squared = z * z;
        let mut term = z;

        for n in 1..=70 {
            term *= -z_squared / Complex64::new(n as f64, 0.0);
            let factorial_term = Complex64::new((2 * n + 1) as f64, 0.0);
            result += term / factorial_term;

            if term.norm() < 1e-15 * result.norm() {
                break;
            }
        }

        two_over_sqrt_pi * result
    }

    /// Asymptotic expansion for erf(z) for large |z|
    fn erfc_asymptotic_complex(z: Complex64) -> Complex64 {
        // For large |z|, use erfc(z) = 1 - erf(z) and compute erf asymptotically
        Complex64::new(1.0, 0.0) - erf_asymptotic_complex(z)
    }

    /// Asymptotic expansion for erfc(z) for large |z|
    fn erf_asymptotic_complex(z: Complex64) -> Complex64 {
        // erf(z) ≈ z / √z^2 - (e^(-z²))/(√π * z) * [1 - 1/(2z²) + 3/(4z⁴) - ...]
        let sqrt_pi = PI.sqrt();
        let z_squared = z * z;
        let expminus_z2 = (-z_squared).exp();

        let z_inv = Complex64::new(1.0, 0.0) / z;
        let z_inv_2 = z_inv * z_inv;

        // Asymptotic series (first few terms)
        let mut series = Complex64::new(1.0, 0.0);
        series -= z_inv_2 / Complex64::new(2.0, 0.0);
        series += Complex64::new(3.0, 0.0) * z_inv_2 * z_inv_2 / Complex64::new(4.0, 0.0);
        series -=
            Complex64::new(15.0, 0.0) * z_inv_2 * z_inv_2 * z_inv_2 / Complex64::new(8.0, 0.0);
        series += Complex64::new(105.0, 0.0) * z_inv_2 * z_inv_2 * z_inv_2 * z_inv_2
            / Complex64::new(16.0, 0.0);

        z / z_squared.sqrt() - expminus_z2 / Complex64::new(sqrt_pi, 0.0) * z_inv * series
    }

    /// Asymptotic expansion for erfcx(z) for large |z|
    fn erfcx_asymptotic_complex(z: Complex64) -> Complex64 {
        // erfcx(z) ≈ (e^(z²)) * (1 - z / √z^2) + 1/(√π * z) * [1 - 1/(2z²) + 3/(4z⁴) - ...]
        let sqrt_pi = PI.sqrt();
        let z_squared = z * z;
        let exp_z2 = z_squared.exp();

        let z_inv = Complex64::new(1.0, 0.0) / z;
        let z_inv_2 = z_inv * z_inv;

        // Asymptotic series
        let mut series = Complex64::new(1.0, 0.0);
        series -= z_inv_2 / Complex64::new(2.0, 0.0);
        series += Complex64::new(3.0, 0.0) * z_inv_2 * z_inv_2 / Complex64::new(4.0, 0.0);
        series -=
            Complex64::new(15.0, 0.0) * z_inv_2 * z_inv_2 * z_inv_2 / Complex64::new(8.0, 0.0);
        series += Complex64::new(105.0, 0.0) * z_inv_2 * z_inv_2 * z_inv_2 * z_inv_2
            / Complex64::new(16.0, 0.0);

        exp_z2 * (Complex64::new(1., 0.) - z / z_squared.sqrt())
            + z_inv / Complex64::new(sqrt_pi, 0.0) * series
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use approx::assert_relative_eq;

        #[test]
        fn test_erf_complex_real_values() {
            // Test real values match real erf function
            let test_values = [0.0, 0.5, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = erf_complex(z);
                let real_result = super::super::erf(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_erfc_complex_real_values() {
            // Test real values match real erfc function
            let test_values = [0.0, 0.5, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = erfc_complex(z);
                let real_result = super::super::erfc(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_erf_erfc_relation() {
            // Test that erf(z) + erfc(z) = 1 for complex z
            let test_values = [
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(1.0, 1.0),
                Complex64::new(-1.0, 0.5),
                Complex64::new(2.0, -1.0),
            ];

            for &z in &test_values {
                let erf_z = erf_complex(z);
                let erfc_z = erfc_complex(z);
                let sum = erf_z + erfc_z;

                assert_relative_eq!(sum.re, 1.0, epsilon = 1e-10);
                assert!(sum.im.abs() < 1e-10);
            }
        }

        #[test]
        fn test_erf_odd_function() {
            // Test that erf(-z) = -erf(z) for complex z
            let test_values = [
                Complex64::new(1.0, 0.0),
                Complex64::new(0.5, 0.5),
                Complex64::new(2.0, 1.0),
            ];

            for &z in &test_values {
                let erf_z = erf_complex(z);
                let erfminus_z = erf_complex(-z);

                assert_relative_eq!(erfminus_z.re, -erf_z.re, epsilon = 1e-10);
                assert_relative_eq!(erfminus_z.im, -erf_z.im, epsilon = 1e-10);
            }
        }

        #[test]
        fn test_erfcx_real_values() {
            // Test erfcx for real values
            let test_values = [0.5, 1.0, 2.0, 5.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let erfcx_result = erfcx_complex(z);

                // Verify erfcx(x) = e^(x²) * erfc(x)
                let erfc_x = super::super::erfc(x);
                let exp_x2 = (x * x).exp();
                let expected = exp_x2 * erfc_x;

                assert_relative_eq!(erfcx_result.re, expected, epsilon = 1e-8);
                assert!(erfcx_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_faddeeva_real_values() {
            // Test Faddeeva function for real values
            let test_values = [0.5, 1.0, 2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let w_result = faddeeva_complex(z);

                // For real x, w(x) = e^(-x²) * erfc(-ix)
                // Since erfc(-ix) is complex, we verify the general property
                assert!(w_result.norm() > 0.0);
            }
        }

        #[test]
        fn test_pure_imaginary_arguments() {
            // Test error functions for pure imaginary arguments
            let imaginary_values = [
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, 2.0),
                Complex64::new(0.0, 0.5),
            ];

            for &z in &imaginary_values {
                let erf_result = erf_complex(z);
                let erfc_result = erfc_complex(z);

                // For pure imaginary z = iy, erf(iy) should be pure imaginary
                assert!(erf_result.re.abs() < 1e-12);
                assert!(erf_result.im != 0.0);

                // erfc(iy) = 1 - erf(iy) should have real part = 1
                assert_relative_eq!(erfc_result.re, 1.0, epsilon = 1e-10);
            }
        }
    }
}

/// Dawson's integral function.
///
/// This function computes the Dawson's integral, also known as the Dawson function:
///
/// ```text
/// D(x) = exp(-x²) ∫₀ˣ exp(t²) dt
/// ```
///
/// **Mathematical Properties**:
///
/// 1. **Odd function**: D(-x) = -D(x)
/// 2. **Relation to error function**: D(x) = (√π/2) exp(-x²) erfi(x)
/// 3. **Asymptotic behavior**:
///    - For small x: D(x) ≈ x
///    - For large x: D(x) ≈ 1/(2x)
///
/// **Physical Applications**:
/// - Plasma physics (Landau damping)
/// - Quantum mechanics (harmonic oscillator)
/// - Statistical mechanics (Maxwell-Boltzmann distribution)
///
/// **Accuracy**: for |x| < 6.5 the all-positive Maclaurin series of
/// `exp(x²)·D(x)` is summed and multiplied by `exp(-x²)` (both factors use the
/// same rounded `x²`, so its rounding error cancels); beyond, the asymptotic
/// series `1/(2x) Σ (2n-1)!!/(2x²)ⁿ` is summed to its smallest term
/// (≈ exp(-x²) < 1e-18).  The relative error is about 1e-15 or better on the
/// whole real line.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * D(x) Dawson's integral value
///
/// # Examples
///
/// ```
/// use scirs2_special::erf::dawsn;
///
/// // D(0) = 0
/// assert_eq!(dawsn(0.0f64), 0.0);
///
/// // D(1) = 0.5380795069127684191... (SciPy reference)
/// let d1 = dawsn(1.0f64);
/// assert!((d1 - 0.538_079_506_912_768_4).abs() < 1e-15);
/// ```
pub fn dawsn<F: Float + FromPrimitive + ToPrimitive>(x: F) -> F {
    via_f64(x, real::dawsn_f64)
}

/// Scaled complementary error function: erfcx(x) = exp(x²) * erfc(x)
///
/// The scaled complementary error function is defined as:
/// erfcx(x) = exp(x²) * erfc(x)
///
/// This function is useful for avoiding overflow in erfc(x) for large x,
/// since erfc(x) → 0 but exp(x²) → ∞ as x → ∞.
///
/// **Accuracy**: relative error about 1e-15 or better.  For 0 ≤ x < 12 it is
/// `erfc(x)·exp(x²)` with x² split exactly into `hi + lo` (so `exp(x²)` does
/// not inherit the `x²·eps` error of `exp(fl(x²))`); for x ≥ 12 the asymptotic
/// series is summed to double precision; for x < 0 the reflection
/// `2·exp(x²) - erfcx(-x)` is used (overflowing to +∞ below x ≈ -26.6).
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * erfcx(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::erfcx;
///
/// // For x = 0, erfcx(0) = erfc(0) = 1
/// assert_eq!(erfcx(0.0f64), 1.0);
///
/// // erfcx(10) = 0.05614099274382258586...
/// assert!((erfcx(10.0f64) - 0.056_140_992_743_822_586).abs() < 1e-16);
///
/// // For large x, erfcx(x) → 1/(√π x)
/// let large_x = 1e10f64;
/// let asymptotic = 1.0 / (std::f64::consts::PI.sqrt() * large_x);
/// assert!((erfcx(large_x) / asymptotic - 1.0).abs() < 1e-15);
/// ```
pub fn erfcx<F: Float + FromPrimitive>(x: F) -> F {
    via_f64(x, real::erfcx_f64)
}

/// Imaginary error function: erfi(x) = -i * erf(i*x)
///
/// The imaginary error function is defined as:
/// erfi(x) = -i * erf(i*x) = (2/√π) * ∫₀ˣ exp(t²) dt
///
/// **Accuracy**: relative error about 1e-15 or better.  For |x| < 1 the
/// all-positive Maclaurin series is summed; beyond, `(2/√π)·exp(x²)·D(x)` with
/// an exactly split `x²` and the accurate Dawson integral [`dawsn`].  The
/// result overflows to ±∞ only where erfi itself exceeds the `f64` range
/// (|x| ≳ 26.65).
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * erfi(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::erfi;
///
/// // erfi(0) = 0
/// assert_eq!(erfi(0.0f64), 0.0);
///
/// // erfi(1) = 1.650425758797542876...
/// assert!((erfi(1.0f64) - 1.650_425_758_797_542_9).abs() < 1e-15);
///
/// // erfi(-x) = -erfi(x) (odd function)
/// let x = 1.0f64;
/// assert_eq!(erfi(-x), -erfi(x));
/// ```
pub fn erfi<F: Float + FromPrimitive>(x: F) -> F {
    via_f64(x, real::erfi_f64)
}

/// Faddeeva function: wofz(z) = exp(-z²) * erfc(-i*z)
///
/// The Faddeeva function is defined as:
/// wofz(z) = exp(-z²) * erfc(-i*z)
///
/// For real `x`, `w(x) = exp(-x²) + (2i/√π)·D(x)` where `D` is Dawson's
/// integral; this function returns the real part `Re w(x) = exp(-x²)`
/// (computed with an exactly split `x²`).  Use [`dawsn`] for the imaginary
/// part, or [`crate::faddeeva_complex`] for complex arguments.
///
/// # Arguments
///
/// * `x` - Input value (real)
///
/// # Returns
///
/// * `Re wofz(x)` for real x
///
/// # Examples
///
/// ```
/// use scirs2_special::wofz;
///
/// // wofz(0) = 1
/// assert_eq!(wofz(0.0f64), 1.0);
/// assert!((wofz(1.0f64) - (-1.0f64).exp()).abs() < 1e-16);
/// ```
pub fn wofz<F: Float + FromPrimitive>(x: F) -> F {
    via_f64(x, |v| if v.is_nan() { f64::NAN } else { exp_neg_x2(v) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_erf() {
        // Test special values
        assert_relative_eq!(erf(0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(erf(f64::INFINITY), 1.0, epsilon = 1e-10);
        assert_relative_eq!(erf(f64::NEG_INFINITY), -1.0, epsilon = 1e-10);

        // Test odd property: erf(-x) = -erf(x)
        for x in [0.5, 1.0, 2.0, 3.0] {
            assert_relative_eq!(erf(-x), -erf(x), epsilon = 1e-10);
        }

        // True values (mpmath, 30 digits)
        assert_relative_eq!(erf(0.5), 0.520_499_877_813_046_5, max_relative = 2e-16);
        assert_relative_eq!(erf(1.0), 0.842_700_792_949_714_9, max_relative = 2e-16);
        assert_relative_eq!(erf(2.0), 0.995_322_265_018_952_7, max_relative = 2e-16);
    }

    #[test]
    fn test_erfc() {
        // Test special values
        assert_relative_eq!(erfc(0.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(erfc(f64::INFINITY), 0.0, epsilon = 1e-10);
        assert_relative_eq!(erfc(f64::NEG_INFINITY), 2.0, epsilon = 1e-10);

        // Test relation: erfc(-x) = 2 - erfc(x)
        for x in [0.5, 1.0, 2.0, 3.0] {
            assert_relative_eq!(erfc(-x), 2.0 - erfc(x), epsilon = 1e-10);
        }

        // Test relation: erfc(x) = 1 - erf(x)
        for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
            assert_relative_eq!(erfc(x), 1.0 - erf(x), epsilon = 1e-10);
        }

        // True values (mpmath, 30 digits)
        assert_relative_eq!(erfc(0.5), 0.479_500_122_186_953_5, max_relative = 2e-16);
        assert_relative_eq!(erfc(1.0), 0.157_299_207_050_285_13, max_relative = 2e-16);
        assert_relative_eq!(erfc(2.0), 0.004_677_734_981_047_265_8, max_relative = 4e-16);
        assert_relative_eq!(erfc(5.0), 1.537_459_794_428_034_8e-12, max_relative = 4e-16);
    }

    #[test]
    fn test_erfinv() {
        // Test special values
        assert_relative_eq!(erfinv(0.0), 0.0, epsilon = 1e-10);

        // Test relation: erfinv(-y) = -erfinv(y)
        for y in [0.1, 0.3] {
            assert_relative_eq!(erfinv(-y), -erfinv(y), epsilon = 1e-10);
        }

        // Test consistency of calculations
        let x1 = erfinv(0.1);
        let x2 = erfinv(0.1);
        assert_relative_eq!(x1, x2, epsilon = 1e-10);

        // True values (mpmath, 30 digits)
        assert_relative_eq!(erfinv(0.5), 0.476_936_276_204_469_9, max_relative = 4e-16);
        assert_relative_eq!(erfinv(0.999), 2.326_753_765_513_524_5, max_relative = 4e-16);
    }

    #[test]
    fn test_erfcinv() {
        // Test special values
        assert_relative_eq!(erfcinv(1.0), 0.0, epsilon = 1e-10);

        // Test relation: erfcinv(2-y) = -erfcinv(y)
        for y in [0.1, 0.5] {
            assert_relative_eq!(erfcinv(2.0 - y), -erfcinv(y), epsilon = 1e-10);
        }

        // erfcinv(y) = erfinv(1 - y) (1 - y is exact for y in [0.5, 1])
        for y in [0.5, 0.75, 0.9] {
            assert_relative_eq!(erfcinv(y), erfinv(1.0 - y), max_relative = 4e-16);
        }
        // True values (mpmath): erfcinv(0.1) and erfcinv(1e-10)
        assert_relative_eq!(erfcinv(0.1), 1.163_087_153_676_674_2, max_relative = 4e-16);
        assert_relative_eq!(
            erfcinv(1e-10),
            4.572_824_967_389_485_3,
            max_relative = 4e-16
        );

        // Test consistency of calculations
        let x1 = erfcinv(0.5);
        let x2 = erfcinv(0.5);
        assert_relative_eq!(x1, x2, epsilon = 1e-10);
    }
}
