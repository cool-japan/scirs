//! Airy functions
//!
//! This module provides comprehensive implementations of Airy functions of the first kind (Ai)
//! and second kind (Bi), along with their derivatives.
//!
//! ## Mathematical Theory
//!
//! ### The Airy Differential Equation
//!
//! The Airy functions are solutions to the second-order linear differential equation:
//!
//! **Airy's Equation**:
//! ```text
//! d²y/dx² - x·y = 0
//! ```
//!
//! This equation appears in various physical contexts, particularly in optics and
//! quantum mechanics when dealing with problems involving slowly varying potentials.
//!
//! ### The Airy Functions
//!
//! There are two linearly independent solutions to Airy's equation:
//!
//! **Ai(x)** - **Airy function of the first kind**:
//! - Defined as the solution that decays exponentially as x → +∞
//! - Oscillates as x → -∞
//! - Has infinitely many zeros on the negative real axis
//!
//! **Bi(x)** - **Airy function of the second kind**:
//! - Defined as the solution that grows exponentially as x → +∞
//! - Oscillates as x → -∞ (π/2 out of phase with Ai(x))
//! - Has infinitely many zeros on the negative real axis
//!
//! ### Integral Representations
//!
//! **Ai(x)** can be expressed as:
//! ```text
//! Ai(x) = (1/π) ∫₀^∞ cos(t³/3 + xt) dt
//! ```
//!
//! **Bi(x)** can be expressed as:
//! ```text
//! Bi(x) = (1/π) ∫₀^∞ [exp(-t³/3 + xt) + sin(t³/3 + xt)] dt
//! ```
//!
//! ### Asymptotic Behavior
//!
//! **For large positive x** (x → +∞):
//! ```text
//! Ai(x) ~ (1/2) π^(-1/2) x^(-1/4) exp(-2x^(3/2)/3)
//! Bi(x) ~ π^(-1/2) x^(-1/4) exp(2x^(3/2)/3)
//! ```
//!
//! **For large negative x** (x → -∞, |x| → ∞):
//! ```text
//! Ai(x) ~ π^(-1/2) |x|^(-1/4) sin(2|x|^(3/2)/3 + π/4)
//! Bi(x) ~ π^(-1/2) |x|^(-1/4) cos(2|x|^(3/2)/3 + π/4)
//! ```
//!
//! **Near x = 0**:
//! ```text
//! Ai(0) = 3^(-2/3) / Γ(2/3) ≈ 0.35502805
//! Bi(0) = 3^(-1/6) / Γ(2/3) ≈ 0.61492663
//! Ai'(0) = -3^(-1/3) / Γ(1/3) ≈ -0.25881940
//! Bi'(0) = 3^(1/6) / Γ(1/3) ≈ 0.44828836
//! ```
//!
//! ### Key Properties
//!
//! 1. **Wronskian**: W[Ai(x), Bi(x)] = Ai(x)Bi'(x) - Ai'(x)Bi(x) = 1/π
//!    - **Significance**: Confirms linear independence of Ai and Bi
//!
//! 2. **Connection to Bessel functions**: For complex arguments, Airy functions
//!    can be expressed in terms of modified Bessel functions of order ±1/3
//!
//! 3. **Zeros**: Both Ai(x) and Bi(x) have infinitely many zeros on the negative
//!    real axis, with asymptotic spacing ~ π/(2|x|^(1/2))
//!
//! ### Derivatives
//!
//! The derivatives of Airy functions satisfy:
//! ```text
//! d/dx[Ai(x)] = Ai'(x)
//! d/dx[Bi(x)] = Bi'(x)
//! d/dx[Ai'(x)] = x·Ai(x)
//! d/dx[Bi'(x)] = x·Bi(x)
//! ```
//!
//! ### Physical Applications
//!
//! Airy functions appear in numerous physical contexts:
//!
//! 1. **Quantum Mechanics**:
//!    - Solutions to the Schrödinger equation with linear potential
//!    - Quantum tunneling through potential barriers
//!    - WKB approximation near turning points
//!
//! 2. **Optics**:
//!    - Fresnel diffraction patterns
//!    - Catastrophe optics (caustics)
//!    - Beam propagation in graded-index media
//!
//! 3. **Fluid Mechanics**:
//!    - Internal gravity waves in stratified fluids
//!    - Ship wave patterns
//!
//! 4. **Electromagnetics**:
//!    - Wave propagation in inhomogeneous media
//!    - Antenna radiation patterns
//!
//! ### Computational Methods
//!
//! This implementation uses several computational strategies:
//!
//! 1. **Maclaurin series** near z = 0
//! 2. **Trapezoidal sums** of the steepest-descent integral (DLMF 9.5.8), which
//!    converge exponentially fast, for all other arguments
//! 3. **Connection formulas** (DLMF 9.2.10-14) for Bi and for negative arguments

use crate::airy_kernel as kernel;
use crate::gamma::real_kernels::{from_f64, to_f64};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Airy function of the first kind, Ai(x).
///
/// The Airy function Ai(x) is a solution to the differential equation:
/// y''(x) - xy(x) = 0
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * Ai(x) Airy function value
///
/// # Examples
///
/// ```
/// use scirs2_special::ai;
///
/// // Ai(0) = 3^(-2/3) / Γ(2/3) ≈ 0.3550
/// assert!((ai(0.0f64) - 0.3550280538878172).abs() < 1e-10);
/// ```
pub fn ai<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::airy(to_f64(x)).ai)
}

/// Derivative of the Airy function of the first kind, Ai'(x).
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * Ai'(x) Derivative of the Airy function value
///
/// # Examples
///
/// ```
/// use scirs2_special::aip;
///
/// // Ai'(0) = -3^(-1/3) / Γ(1/3) ≈ -0.2588
/// assert!((aip(0.0f64) + 0.25881940379280677).abs() < 1e-10);
/// ```
pub fn aip<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::airy(to_f64(x)).aip)
}

/// Airy function of the second kind, Bi(x).
///
/// The Airy function Bi(x) is the second linearly independent solution to the differential equation:
/// y''(x) - xy(x) = 0
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * Bi(x) Airy function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bi;
///
/// // Bi(0) = 3^(-1/6) / Γ(2/3) ≈ 0.6149
/// assert!((bi(0.0f64) - 0.6149266274460007).abs() < 1e-10);
/// ```
pub fn bi<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::airy(to_f64(x)).bi)
}

/// Derivative of the Airy function of the second kind, Bi'(x).
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * Bi'(x) Derivative of the Airy function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bip;
///
/// // Bi'(0) = 3^(1/6) / Γ(1/3) ≈ 0.4483
/// assert!((bip(0.0f64) - 0.4482883573538264).abs() < 1e-10);
/// ```
pub fn bip<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::airy(to_f64(x)).bip)
}

/// Complex number support for Airy functions
pub mod complex {
    use crate::airy_kernel as kernel;
    use scirs2_core::numeric::Complex64;

    /// Complex Airy function of the first kind, Ai(z)
    ///
    /// Implements the complex Airy function Ai(z) for z ∈ ℂ.
    /// The Airy function is a solution to the differential equation:
    /// w''(z) - z*w(z) = 0
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex Airy function value Ai(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::ai_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = ai_complex(z);
    /// // For real arguments, should match real Ai(1) ≈ 0.1353
    /// assert!((result.re - 0.1352924163).abs() < 1e-8);
    /// assert!(result.im.abs() < 1e-10);
    /// ```
    pub fn ai_complex(z: Complex64) -> Complex64 {
        if z.im == 0.0 {
            return Complex64::new(super::ai(z.re), 0.0);
        }
        kernel::ai_pair(z).0
    }

    /// Complex derivative of Airy function of the first kind, Ai'(z)
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex derivative Ai'(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::aip_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = aip_complex(z);
    /// // For real arguments, should match real Ai'(1) ≈ -0.1591
    /// assert!((result.re + 0.15914744129679328).abs() < 1e-14);
    /// assert!(result.im.abs() < 1e-10);
    /// ```
    pub fn aip_complex(z: Complex64) -> Complex64 {
        if z.im == 0.0 {
            return Complex64::new(super::aip(z.re), 0.0);
        }
        kernel::ai_pair(z).1
    }

    /// Complex Airy function of the second kind, Bi(z)
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex Airy function value Bi(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::bi_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = bi_complex(z);
    /// // For real arguments, should match real Bi(1) ≈ 1.2074
    /// assert!((result.re - 1.2074235950).abs() < 1e-8);
    /// assert!(result.im.abs() < 1e-10);
    /// ```
    pub fn bi_complex(z: Complex64) -> Complex64 {
        if z.im == 0.0 {
            return Complex64::new(super::bi(z.re), 0.0);
        }
        kernel::bi_pair(z).0
    }

    /// Complex derivative of Airy function of the second kind, Bi'(z)
    ///
    /// # Arguments
    ///
    /// * `z` - Complex input value
    ///
    /// # Returns
    ///
    /// * Complex derivative Bi'(z)
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_special::bip_complex;
    /// use scirs2_core::numeric::Complex64;
    ///
    /// let z = Complex64::new(1.0, 0.0);
    /// let result = bip_complex(z);
    /// // For real arguments, should match real Bi'(1) ≈ 0.9324
    /// assert!((result.re - 0.9324359333927756).abs() < 1e-14);
    /// assert!(result.im.abs() < 1e-10);
    /// ```
    pub fn bip_complex(z: Complex64) -> Complex64 {
        if z.im == 0.0 {
            return Complex64::new(super::bip(z.re), 0.0);
        }
        kernel::bi_pair(z).1
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use approx::assert_relative_eq;
        use std::f64::consts::PI;

        #[test]
        fn test_ai_complex_real_values() {
            // Test real values match real Ai function
            let test_values = [0.0, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = ai_complex(z);
                let real_result = super::super::ai(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_aip_complex_real_values() {
            // Test real values match real Ai' function
            let test_values = [0.0, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = aip_complex(z);
                let real_result = super::super::aip(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_bi_complex_real_values() {
            // Test real values match real Bi function
            let test_values = [0.0, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = bi_complex(z);
                let real_result = super::super::bi(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_bip_complex_real_values() {
            // Test real values match real Bi' function
            let test_values = [0.0, 1.0, 2.0, -1.0, -2.0];

            for &x in &test_values {
                let z = Complex64::new(x, 0.0);
                let complex_result = bip_complex(z);
                let real_result = super::super::bip(x);

                assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
                assert!(complex_result.im.abs() < 1e-12);
            }
        }

        #[test]
        fn test_airy_differential_equation() {
            // Test that Ai(z) satisfies w''(z) - z*w(z) = 0
            // Only test simple cases for numerical stability
            let test_values = [Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0)];

            for &z in &test_values {
                let ai_z = ai_complex(z);

                // Numerical second derivative approximation
                let h = 1e-5; // Larger step size for stability
                let aip_z_plus = aip_complex(z + Complex64::new(h, 0.0));
                let aip_zminus = aip_complex(z - Complex64::new(h, 0.0));

                let aipp_z = (aip_z_plus - aip_zminus) / Complex64::new(2.0 * h, 0.0);

                // Check differential equation: w''(z) - z*w(z) ≈ 0
                let residual = aipp_z - z * ai_z;

                assert!(residual.norm() < 0.1); // Very loose tolerance due to numerical differentiation
            }
        }

        #[test]
        fn test_wronskian_identity() {
            // Test Wronskian: Ai(z)*Bi'(z) - Ai'(z)*Bi(z) = 1/π
            let test_values = [
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, -1.5),
                Complex64::new(-7.0, 0.3),
            ];

            for &z in &test_values {
                let ai_z = ai_complex(z);
                let aip_z = aip_complex(z);
                let bi_z = bi_complex(z);
                let bip_z = bip_complex(z);

                let wronskian = ai_z * bip_z - aip_z * bi_z;
                let expected = Complex64::new(1.0 / PI, 0.0);

                assert_relative_eq!(wronskian.re, expected.re, epsilon = 1e-14);
                assert!(wronskian.im.abs() < 1e-14);
            }
        }
    }
}

/// Exponentially scaled Airy function Ai(x) * exp(2/3 * x^(3/2)) for x >= 0
///
/// For negative x, returns Ai(x)
pub fn aie<F: Float + FromPrimitive + Debug>(x: F) -> F {
    airye(x).0
}

/// Exponentially scaled Airy function Bi(x) * exp(-2/3 * |x|^(3/2)) for x >= 0
///
/// For negative x, returns Bi(x)
pub fn bie<F: Float + FromPrimitive + Debug>(x: F) -> F {
    airye(x).2
}

/// Exponentially scaled Airy functions and their derivatives
///
/// Returns (Ai(x)*exp_factor, Ai'(x)*exp_factor, Bi(x)*exp_factor, Bi'(x)*exp_factor)
/// where exp_factor = exp(2/3 * x^(3/2)) for x >= 0, and 1 for x < 0
pub fn airye<F: Float + FromPrimitive + Debug>(x: F) -> (F, F, F, F) {
    let x = to_f64(x);
    let w = if x >= 0.0 && x.is_finite() {
        kernel::airy_scaled_nonnegative(x).0
    } else {
        kernel::airy(x)
    };
    (
        from_f64(w.ai),
        from_f64(w.aip),
        from_f64(w.bi),
        from_f64(w.bip),
    )
}

/// Compute zeros of Airy function Ai(x)
///
/// Returns the k-th negative zero of Ai(x)
pub fn ai_zeros<F: Float + FromPrimitive + Debug>(k: usize) -> crate::SpecialResult<F> {
    if k == 0 {
        return Err(crate::error::SpecialError::ValueError(
            "ai_zeros: k must be >= 1".to_string(),
        ));
    }
    Ok(from_f64(kernel::zero(false, k)))
}

/// Compute zeros of Airy function Bi(x)
///
/// Returns the k-th negative zero of Bi(x)
pub fn bi_zeros<F: Float + FromPrimitive + Debug>(k: usize) -> crate::SpecialResult<F> {
    if k == 0 {
        return Err(crate::error::SpecialError::ValueError(
            "bi_zeros: k must be >= 1".to_string(),
        ));
    }
    Ok(from_f64(kernel::zero(true, k)))
}

/// Integral of Airy functions: ∫₀^x Ai(t) dt and ∫₀^x Bi(t) dt
///
/// Returns (∫₀^x Ai(t) dt, ∫₀^x Bi(t) dt)
pub fn itairy<F: Float + FromPrimitive + Debug>(x: F) -> (F, F) {
    let (a, b) = kernel::integrals(to_f64(x));
    (from_f64(a), from_f64(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_ai() {
        // Test at x = 0
        assert_relative_eq!(ai(0.0), 0.3550280538878172, max_relative = 1e-13);

        // Test at positive values
        assert_relative_eq!(ai(1.0), 0.13529241631288141, max_relative = 1e-13);
        assert_relative_eq!(ai(2.0), 0.03492413042327438, max_relative = 1e-13);
        assert_relative_eq!(ai(5.0), 0.00010834442813607442, max_relative = 1e-13);

        // Test at negative values
        assert_relative_eq!(ai(-1.0), 0.5355608832923521, max_relative = 1e-13);
        assert_relative_eq!(ai(-2.0), 0.22740742820168558, max_relative = 1e-13);
        assert_relative_eq!(ai(-5.0), 0.35076100902411433, max_relative = 1e-13);
    }

    #[test]
    fn test_aip() {
        // Test at x = 0
        assert_relative_eq!(aip(0.0), -0.2588194037928068, max_relative = 1e-13);

        // Test at positive values
        assert_relative_eq!(aip(1.0), -0.1591474412967932, max_relative = 1e-13);
        assert_relative_eq!(aip(2.0), -0.05309038443365363, max_relative = 1e-13);
        assert_relative_eq!(aip(5.0), -0.0002474138908684625, max_relative = 1e-13);

        // Test at negative values
        assert_relative_eq!(aip(-1.0), -0.01016056711664521, max_relative = 1e-13);
        assert_relative_eq!(aip(-2.0), 0.618259020741691, max_relative = 1e-13);
        assert_relative_eq!(aip(-5.0), 0.32719281855444315, max_relative = 1e-13);
    }

    #[test]
    fn test_bi() {
        // Test at x = 0
        assert_relative_eq!(bi(0.0), 0.6149266274460007, max_relative = 1e-13);

        // Test at positive values
        assert_relative_eq!(bi(1.0), 1.2074235949528713, max_relative = 1e-13);
        assert_relative_eq!(bi(2.0), 3.2980949999782148, max_relative = 1e-13);
        assert_relative_eq!(bi(5.0), 657.7920441711711, max_relative = 1e-13);

        // Test at negative values
        assert_relative_eq!(bi(-1.0), 0.1039973894969446, max_relative = 1e-13);
        assert_relative_eq!(bi(-2.0), -0.4123025879563985, max_relative = 1e-13);
        assert_relative_eq!(bi(-5.0), -0.13836913490160058, max_relative = 1e-13);
    }

    #[test]
    fn test_bip() {
        // Test at x = 0
        assert_relative_eq!(bip(0.0), 0.4482883573538264, max_relative = 1e-13);

        // Test at positive values
        assert_relative_eq!(bip(1.0), 0.9324359333927756, max_relative = 1e-13);
        assert_relative_eq!(bip(2.0), 4.10068204993289, max_relative = 1e-13);
        assert_relative_eq!(bip(5.0), 1435.8190802179824, max_relative = 1e-13);

        // Test at negative values
        assert_relative_eq!(bip(-1.0), 0.5923756264227924, max_relative = 1e-13);
        assert_relative_eq!(bip(-2.0), 0.2787951669211695, max_relative = 1e-13);
        assert_relative_eq!(bip(-5.0), 0.7784117730018992, max_relative = 1e-13);
    }
}
