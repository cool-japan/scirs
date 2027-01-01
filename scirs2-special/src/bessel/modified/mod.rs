//! Modified Bessel functions
//!
//! This module provides implementations of modified Bessel functions
//! with enhanced numerical stability.
//!
//! Modified Bessel functions are solutions to the differential equation:
//!
//! x² d²y/dx² + x dy/dx - (x² + v²) y = 0
//!
//! Functions included in this module:
//! - i0(x): First kind, order 0
//! - i1(x): First kind, order 1
//! - iv(v, x): First kind, arbitrary order v
//! - k0(x): Second kind, order 0
//! - k1(x): Second kind, order 1
//! - kv(v, x): Second kind, arbitrary order v

use super::kernel::{from_f64, to_f64};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

pub(crate) mod kernel;

/// Modified Bessel function of the first kind of order 0 with enhanced numerical stability.
///
/// This implementation provides improved handling of:
/// - Very large arguments (avoiding overflow)
/// - Near-zero arguments (increased precision)
/// - Consistent results throughout the domain
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * I₀(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::i0;
///
/// // I₀(0) = 1
/// assert!((i0(0.0f64) - 1.0).abs() < 1e-10);
/// ```
pub fn i0<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::i_real(0.0, to_f64(x), false))
}

/// Modified Bessel function of the first kind of order 1 with enhanced numerical stability.
///
/// This implementation provides improved handling of:
/// - Very large arguments (avoiding overflow)
/// - Near-zero arguments (increased precision)
/// - Consistent results throughout the domain
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * I₁(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::i1;
///
/// // I₁(0) = 0
/// assert!(i1(0.0f64).abs() < 1e-10);
/// ```
pub fn i1<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::i_real(1.0, to_f64(x), false))
}

/// Modified Bessel function of the first kind of arbitrary order.
///
/// This implementation provides enhanced handling of:
/// - Very large arguments (avoiding overflow)
/// - Near-zero arguments (increased precision)
/// - Large orders (using specialized methods)
/// - Non-integer orders
/// - Consistent results throughout the domain
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value
///
/// # Returns
///
/// * Iᵥ(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::{i0, i1, iv};
///
/// // I₀(x) comparison
/// let x = 2.0f64;
/// assert!((iv(0.0f64, x) - i0(x)).abs() < 1e-10);
///
/// // I₁(x) comparison
/// assert!((iv(1.0f64, x) - i1(x)).abs() < 1e-10);
/// ```
pub fn iv<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    from_f64(kernel::i_real(to_f64(v), to_f64(x), false))
}

/// Modified Bessel function of the second kind of order 0 with enhanced numerical stability.
///
/// K₀(x) is the solution to the differential equation:
/// x² d²y/dx² + x dy/dx - x² y = 0
///
/// This implementation provides improved handling of:
/// - Very large arguments (avoiding underflow)
/// - Near-zero arguments
/// - Consistent precision throughout the domain
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * K₀(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::k0;
///
/// // K₀(1) ≈ 0.421
/// let k0_1 = k0(1.0f64);
/// assert!(k0_1 > 0.4 && k0_1 < 0.5);
/// ```
pub fn k0<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::k_real(0.0, to_f64(x), false))
}

/// Modified Bessel function of the second kind of order 1 with enhanced numerical stability.
///
/// K₁(x) is the solution to the differential equation:
/// x² d²y/dx² + x dy/dx - (x² + 1) y = 0
///
/// This implementation provides improved handling of:
/// - Very large arguments (avoiding underflow)
/// - Near-zero arguments
/// - Consistent precision throughout the domain
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * K₁(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::k1;
///
/// // K₁(1) ≈ 0.6019072301972346 (scipy verified)
/// let k1_1 = k1(1.0f64);
/// assert!((k1_1 - 0.6019072301972346).abs() < 1e-8);
/// ```
pub fn k1<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::k_real(1.0, to_f64(x), false))
}

/// Modified Bessel function of the second kind of arbitrary order with enhanced numerical stability.
///
/// Kᵥ(x) is the solution to the modified Bessel's differential equation:
/// x² d²y/dx² + x dy/dx - (x² + v²) y = 0
///
/// This implementation provides improved handling of:
/// - Very large arguments (avoiding underflow)
/// - Near-zero arguments
/// - Very high orders
/// - Non-integer orders
/// - Consistent precision throughout the domain
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Kᵥ(x) modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::{k0, k1, kv};
///
/// // K₀(x) comparison
/// let x = 2.0f64;
/// assert!((kv(0.0f64, x) - k0(x)).abs() < 1e-10);
///
/// // K₁(x) comparison
/// assert!((kv(1.0f64, x) - k1(x)).abs() < 1e-10);
/// ```
pub fn kv<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    from_f64(kernel::k_real(to_f64(v), to_f64(x), false))
}

/// Exponentially scaled modified Bessel function of the first kind of order 0.
///
/// This function computes i0e(x) = i0(x) * exp(-abs(x)) for real x,
/// which prevents overflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * I₀ₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::i0e;
///
/// let x = 10.0f64;
/// let result = i0e(x);
/// assert!(result.is_finite());
/// ```
pub fn i0e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::i_real(0.0, to_f64(x), true))
}

/// Exponentially scaled modified Bessel function of the first kind of order 1.
///
/// This function computes i1e(x) = i1(x) * exp(-abs(x)) for real x,
/// which prevents overflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * I₁ₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::i1e;
///
/// let x = 10.0f64;
/// let result = i1e(x);
/// assert!(result.is_finite());
/// ```
pub fn i1e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::i_real(1.0, to_f64(x), true))
}

/// Exponentially scaled modified Bessel function of the first kind of arbitrary order.
///
/// This function computes ive(v, x) = iv(v, x) * exp(-abs(x)) for real x,
/// which prevents overflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value
///
/// # Returns
///
/// * Iᵥₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::ive;
///
/// let x = 10.0f64;
/// let result = ive(2.5, x);
/// assert!(result.is_finite());
/// ```
pub fn ive<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    from_f64(kernel::i_real(to_f64(v), to_f64(x), true))
}

/// Exponentially scaled modified Bessel function of the second kind of order 0.
///
/// This function computes k0e(x) = k0(x) * exp(x) for real x,
/// which prevents underflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * K₀ₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::k0e;
///
/// let x = 10.0f64;
/// let result = k0e(x);
/// assert!(result.is_finite());
/// ```
pub fn k0e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::k_real(0.0, to_f64(x), true))
}

/// Exponentially scaled modified Bessel function of the second kind of order 1.
///
/// This function computes k1e(x) = k1(x) * exp(x) for real x,
/// which prevents underflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * K₁ₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::k1e;
///
/// let x = 10.0f64;
/// let result = k1e(x);
/// assert!(result.is_finite());
/// ```
pub fn k1e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    from_f64(kernel::k_real(1.0, to_f64(x), true))
}

/// Exponentially scaled modified Bessel function of the second kind of arbitrary order.
///
/// This function computes kve(v, x) = kv(v, x) * exp(x) for real x,
/// which prevents underflow for large positive arguments while preserving relative accuracy.
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Kᵥₑ(x) Exponentially scaled modified Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::modified::kve;
///
/// let x = 10.0f64;
/// let result = kve(2.5, x);
/// assert!(result.is_finite());
/// ```
pub fn kve<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    from_f64(kernel::k_real(to_f64(v), to_f64(x), true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_i0_special_cases() {
        // Test special values
        assert_relative_eq!(i0(0.0), 1.0, epsilon = 1e-10);

        // Test for very small argument
        let i0_small = i0(1e-10);
        assert_relative_eq!(i0_small, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_i0_moderate_values() {
        // mpmath
        assert_relative_eq!(i0(0.5), 1.0634833707413236, epsilon = 1e-8);
        assert_relative_eq!(i0(1.0), 1.2660658777520084, epsilon = 1e-8);
    }

    #[test]
    fn test_i1_special_cases() {
        // Test special values
        assert_relative_eq!(i1(0.0), 0.0, epsilon = 1e-10);

        // Test for very small argument
        let i1_small = i1(1e-10);
        assert_relative_eq!(i1_small, 5e-11, epsilon = 1e-12);
    }

    #[test]
    fn test_iv_integer_orders() {
        let x = 2.0;

        // Compare with i0, i1
        assert_relative_eq!(iv(0.0, x), i0(x), epsilon = 1e-8);
        assert_relative_eq!(iv(1.0, x), i1(x), epsilon = 1e-8);
    }

    /// Test I_{1/2}(x) = sqrt(2/(π*x)) * sinh(x)  (DLMF 10.49.1)
    #[test]
    fn test_iv_half_integer_order() {
        let pi = std::f64::consts::PI;
        for &x in &[0.5_f64, 1.0, 2.0, 3.0] {
            let expected = (2.0 / (pi * x)).sqrt() * x.sinh();
            let got = iv(0.5_f64, x);
            let rel_err = (got - expected).abs() / expected.abs();
            assert!(
                rel_err < 1e-9,
                "iv(0.5, {x}) = {got}, expected {expected}, rel_err = {rel_err}"
            );
        }
    }

    /// Test K₀ reference values from DLMF Table 10.25.1 (verified via scipy)
    #[test]
    fn test_k0_reference_values() {
        // k0(1.0) = 0.4210244382407083 (DLMF / scipy)
        let k0_1 = k0(1.0_f64);
        assert_relative_eq!(k0_1, 0.4210244382407083, epsilon = 1e-9);

        // k0(2.0) = 0.1138938727495334
        let k0_2 = k0(2.0_f64);
        assert_relative_eq!(k0_2, 0.1138938727495334, epsilon = 1e-9);

        // k0(5.0) = 0.003691098334043
        let k0_5 = k0(5.0_f64);
        assert_relative_eq!(k0_5, 0.003691098334043, epsilon = 1e-6);

        // k0(0.5) = 0.9244190712276663
        let k0_05 = k0(0.5_f64);
        assert_relative_eq!(k0_05, 0.9244190712276663, epsilon = 1e-9);
    }

    /// Test K₁ reference values (verified via scipy)
    #[test]
    fn test_k1_reference_values() {
        // k1(1.0) = 0.6019072301972346 (scipy)
        let k1_1 = k1(1.0_f64);
        assert_relative_eq!(k1_1, 0.6019072301972346, epsilon = 1e-8);

        // k1(0.5) = 1.6564411200033016 (scipy)
        let k1_05 = k1(0.5_f64);
        assert_relative_eq!(k1_05, 1.6564411200033016, epsilon = 1e-6);

        // k1(2.0) = 0.13986588181652243 (scipy)
        let k1_2 = k1(2.0_f64);
        assert_relative_eq!(k1_2, 0.13986588181652243, epsilon = 1e-8);

        // k1(5.0) = 0.004044613445452 (scipy)
        let k1_5 = k1(5.0_f64);
        assert_relative_eq!(k1_5, 0.004044613445452, epsilon = 1e-6);
    }

    /// Test K_{1/2}(x) = sqrt(π/(2*x)) * exp(-x)  (DLMF 10.49.9)
    #[test]
    fn test_kv_half_integer_order() {
        let pi = std::f64::consts::PI;
        for &x in &[0.5_f64, 1.0, 2.0, 3.0] {
            let expected = (pi / (2.0 * x)).sqrt() * (-x).exp();
            let got = kv(0.5_f64, x);
            let rel_err = (got - expected).abs() / expected.abs();
            assert!(
                rel_err < 1e-6,
                "kv(0.5, {x}) = {got}, expected {expected}, rel_err = {rel_err}"
            );
        }
    }

    /// Wronskian identity: I_v(x)*K_{v+1}(x) + I_{v+1}(x)*K_v(x) = 1/x  (DLMF 10.28.2)
    #[test]
    fn test_modified_bessel_wronskian_identity() {
        for &v in &[0.0_f64, 0.5, 1.0, 1.5, 2.0] {
            for &x in &[0.5_f64, 1.0, 2.0, 5.0] {
                let i_v = iv(v, x);
                let i_v1 = iv(v + 1.0, x);
                let k_v = kv(v, x);
                let k_v1 = kv(v + 1.0, x);
                let lhs = i_v * k_v1 + i_v1 * k_v;
                let expected = 1.0 / x;
                let rel_err = (lhs - expected).abs() / expected.abs();
                assert!(
                    rel_err < 1e-5,
                    "Wronskian: v={v}, x={x}: I_v*K_{{v+1}} + I_{{v+1}}*K_v = {lhs}, expected {expected}, rel_err={rel_err}"
                );
            }
        }
    }

    /// Debug test for kv at non-integer v, various x
    #[test]
    fn test_kv_debug_half() {
        // Test that kv returns finite, non-negative values for various non-integer v and x
        let test_cases = [
            (0.5_f64, 0.5_f64),
            (0.5, 1.0),
            (0.5, 2.0),
            (1.5, 0.5),
            (1.5, 1.0),
            (1.5, 2.0),
            (0.3, 1.0),
            (0.7, 1.0),
            (1.3, 1.0),
        ];
        for (v_val, x_val) in &test_cases {
            let kv_val = kv(*v_val, *x_val);
            let iv_val = iv(*v_val, *x_val);
            assert!(
                kv_val.is_finite() && kv_val > 0.0,
                "kv({v_val}, {x_val}) = {kv_val}"
            );
            assert!(
                iv_val.is_finite() && iv_val > 0.0,
                "iv({v_val}, {x_val}) = {iv_val}"
            );
            // Check Wronskian
            let i_v1 = iv(*v_val + 1.0, *x_val);
            let k_v1 = kv(*v_val + 1.0, *x_val);
            let lhs = iv_val * k_v1 + i_v1 * kv_val;
            let expected = 1.0 / x_val;
            let rel_err = (lhs - expected).abs() / expected.abs();
            assert!(rel_err < 1e-5,
                "Wronskian fail: v={v_val}, x={x_val}, lhs={lhs}, expected={expected}, rel_err={rel_err}");
        }
    }

    /// Test kv integer orders via forward recurrence
    #[test]
    fn test_kv_integer_orders() {
        let x = 1.0_f64;
        assert_relative_eq!(kv(0.0_f64, x), k0(x), epsilon = 1e-10);
        assert_relative_eq!(kv(1.0_f64, x), k1(x), epsilon = 1e-10);
        // K₂(1) = 1.6248389218904965 (scipy: kv(2,1))
        let k2_1 = kv(2.0_f64, x);
        assert_relative_eq!(k2_1, 1.6248389218904965, epsilon = 1e-6);
    }
}
