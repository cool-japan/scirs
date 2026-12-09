//! Bessel functions of the second kind
//!
//! This module provides implementations of Bessel functions of the second kind
//! with enhanced numerical stability.
//!
//! The Bessel functions of the second kind, denoted as Y_v(x), are solutions
//! to the differential equation:
//!
//! x² d²y/dx² + x dy/dx + (x² - v²) y = 0
//!
//! Functions included in this module:
//! - y0(x): Second kind, order 0
//! - y1(x): Second kind, order 1
//! - yn(n, x): Second kind, integer order n

use crate::bessel::kernel;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Bessel function of the second kind of order 0.
///
/// Y₀(x) is the second linearly independent solution to the differential equation:
/// x² d²y/dx² + x dy/dx + x² y = 0
///
/// Evaluated in double precision: `(2/π)·ln(x)·J₀(x)` plus a rational
/// approximation on `(0, 2]`, the asymptotic `P`/`Q` forms beyond. The result
/// is accurate to a few ulp of the envelope `sqrt(2/(πx))` for every `x > 0`.
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Y₀(x) Bessel function value; NaN for `x ≤ 0`
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::y0;
///
/// // Y₀(1) ≈ 0.0883
/// assert!((y0(1.0f64) - 0.08825696421567697).abs() < 1e-15);
///
/// // Logarithmic singularity towards the origin: Y₀(0.1) ≈ -1.5342
/// assert!((y0(0.1f64) + 1.5342386513503668).abs() < 1e-14);
/// ```
pub fn y0<F: Float + FromPrimitive + Debug>(x: F) -> F {
    kernel::from_f64(kernel::y0(kernel::to_f64(x)))
}

/// Bessel function of the second kind of order 1.
///
/// Y₁(x) is the second linearly independent solution to the differential equation:
/// x² d²y/dx² + x dy/dx + (x² - 1) y = 0
///
/// Evaluated in double precision with its own rational and asymptotic
/// approximations (it is *not* derived from `J₀`, `J₁` and `Y₀` through the
/// Wronskian, which is singular at the zeros of `J₀`).
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Y₁(x) Bessel function value; NaN for `x ≤ 0`
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::y1;
///
/// // Y₁(1) ≈ -0.7812
/// assert!((y1(1.0f64) + 0.7812128213002887).abs() < 1e-15);
/// ```
pub fn y1<F: Float + FromPrimitive + Debug>(x: F) -> F {
    kernel::from_f64(kernel::y1(kernel::to_f64(x)))
}

/// Bessel function of the second kind of integer order n.
///
/// Yₙ(x) is the second linearly independent solution to the differential equation:
/// x² d²y/dx² + x dy/dx + (x² - n²) y = 0
///
/// Computed by the forward recurrence from `Y₀` and `Y₁`, which is stable
/// for the second kind at every order. Negative orders follow
/// `Y₋ₙ(x) = (-1)ⁿ Yₙ(x)`.
///
/// # Arguments
///
/// * `n` - Order (integer)
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Yₙ(x) Bessel function value; NaN for `x ≤ 0`
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::{y0, y1, yn};
///
/// // Y₀(x) comparison
/// let x = 3.0f64;
/// assert!((yn(0, x) - y0(x)).abs() < 1e-10);
///
/// // Y₁(x) comparison
/// assert!((yn(1, x) - y1(x)).abs() < 1e-10);
///
/// // Y₂(1) ≈ -1.6507
/// assert!((yn(2, 1.0f64) + 1.6506826068162546).abs() < 1e-14);
/// ```
pub fn yn<F: Float + FromPrimitive + Debug>(n: i32, x: F) -> F {
    kernel::from_f64(kernel::yn(n, kernel::to_f64(x)))
}

/// Exponentially scaled Bessel function of the second kind of order 0.
///
/// This function computes y0e(x) = y0(x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply y0(x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Y₀ₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::y0e;
///
/// // For real arguments, y0e(x) = y0(x)
/// let x = 2.0f64;
/// let result = y0e(x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn y0e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore y0e(x) = y0(x) for real x
    y0(x)
}

/// Exponentially scaled Bessel function of the second kind of order 1.
///
/// This function computes y1e(x) = y1(x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply y1(x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Y₁ₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::y1e;
///
/// // For real arguments, y1e(x) = y1(x)
/// let x = 2.0f64;
/// let result = y1e(x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn y1e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore y1e(x) = y1(x) for real x
    y1(x)
}

/// Exponentially scaled Bessel function of the second kind of integer order n.
///
/// This function computes yne(n, x) = yn(n, x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply yn(n, x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `n` - Order (integer)
/// * `x` - Input value (must be positive)
///
/// # Returns
///
/// * Yₙₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::second_kind::yne;
///
/// // For real arguments, yne(n, x) = yn(n, x)
/// let x = 2.0f64;
/// let result = yne(3, x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn yne<F: Float + FromPrimitive + Debug>(n: i32, x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore yne(n, x) = yn(n, x) for real x
    yn(n, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_y0_special_cases() {
        // SciPy-verified reference values
        assert_relative_eq!(y0(1.0), 0.08825696421567697, epsilon = 1e-10);
        assert_relative_eq!(y0(2.0), 0.5103756726497451, epsilon = 1e-10);
        assert_relative_eq!(y0(5.0), -0.30851762524903314, epsilon = 1e-10);
    }
}
