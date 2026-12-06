//! Bessel functions of the first kind
//!
//! This module provides implementations of Bessel functions of the first kind
//! with enhanced numerical stability.
//!
//! The Bessel functions of the first kind, denoted as J_v(x), are solutions
//! to the differential equation:
//!
//! x² d²y/dx² + x dy/dx + (x² - v²) y = 0
//!
//! Functions included in this module:
//! - j0(x): First kind, order 0
//! - j1(x): First kind, order 1
//! - jn(n, x): First kind, integer order n
//! - jv(v, x): First kind, arbitrary order v (non-integer allowed)

use crate::bessel::kernel;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Bessel function of the first kind of order 0.
///
/// Evaluated in double precision (rational approximations on `[0, 2]`, the
/// asymptotic `P`/`Q` forms beyond) and accurate to a few ulp of the envelope
/// `sqrt(2/(πx))` over the whole real line, including very large arguments.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * J₀(x) Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::j0;
///
/// // J₀(0) = 1
/// assert!((j0(0.0f64) - 1.0).abs() < 1e-10);
///
/// // Large arguments keep full precision
/// assert!((j0(100.0f64) - 0.019985850304223122).abs() < 1e-15);
/// ```
pub fn j0<F: Float + FromPrimitive + Debug>(x: F) -> F {
    kernel::from_f64(kernel::j0(kernel::to_f64(x)))
}

/// Bessel function of the first kind of order 1.
///
/// Evaluated in double precision with the same method and accuracy as
/// [`j0`]; `J₁` is odd, `J₁(-x) = -J₁(x)`.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * J₁(x) Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::j1;
///
/// // J₁(0) = 0
/// assert!(j1(0.0f64).abs() < 1e-10);
///
/// // J₁(2) ≈ 0.5767248078
/// assert!((j1(2.0f64) - 0.5767248077568734).abs() < 1e-15);
/// ```
pub fn j1<F: Float + FromPrimitive + Debug>(x: F) -> F {
    kernel::from_f64(kernel::j1(kernel::to_f64(x)))
}

/// Bessel function of the first kind of integer order n.
///
/// Uses the forward recurrence from `J₀` and `J₁` where it is stable
/// (`n ≤ |x|`) and a continued fraction with backward recurrence where it is
/// not (`n > |x|`), so the result is accurate for small arguments at high
/// order as well as for large arguments.
///
/// Negative orders and arguments follow `J₋ₙ(x) = (-1)ⁿ Jₙ(x)` and
/// `Jₙ(-x) = (-1)ⁿ Jₙ(x)`.
///
/// # Arguments
///
/// * `n` - Order (integer)
/// * `x` - Input value
///
/// # Returns
///
/// * Jₙ(x) Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::{j0, j1, jn};
///
/// // J₀(x) comparison
/// let x = 3.0f64;
/// assert!((jn(0, x) - j0(x)).abs() < 1e-10);
///
/// // J₁(x) comparison
/// assert!((jn(1, x) - j1(x)).abs() < 1e-10);
///
/// // High order at a small argument: J₁₀(1) ≈ 2.63e-10
/// assert!((jn(10, 1.0f64) / 2.630615123687453e-10 - 1.0).abs() < 1e-12);
/// ```
pub fn jn<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(n: i32, x: F) -> F {
    kernel::from_f64(kernel::jn(n, kernel::to_f64(x)))
}

/// Bessel function of the first kind of arbitrary real order.
///
/// Integer orders are forwarded to [`jn`]. Non-integer orders combine three
/// methods, each used only where it is numerically stable:
///
/// - the power series where its terms decrease from the start
///   (`x²/4 ≤ v + 1`, or `x ≤ 2` for negative orders);
/// - Hankel's asymptotic expansion for large arguments (`v² ≤ 2x`);
/// - Miller's backward recurrence, normalised with a Neumann series, in
///   between. Negative orders continue the recurrence below order zero.
///
/// For a negative argument and a non-integer order the function is complex;
/// its real part `cos(πv) · Jᵥ(|x|)` is returned.
///
/// Arguments above about `3·10⁷` whose order is too large for Hankel's
/// expansion (`v² > 2x`) are outside the supported range: the result has
/// reduced accuracy there, or is NaN when no digit can be guaranteed.
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value
///
/// # Returns
///
/// * Jᵥ(x) Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::{j0, j1, jv};
///
/// // Integer order comparisons
/// let x = 2.0f64;
/// assert!((jv(0.0, x) - j0(x)).abs() < 1e-10);
/// assert!((jv(1.0, x) - j1(x)).abs() < 1e-10);
///
/// // Non-integer order: J₀.₅(1) = sqrt(2/π) · sin(1)
/// let j_half = jv(0.5f64, 1.0f64);
/// let exact = (2.0 / std::f64::consts::PI).sqrt() * 1.0f64.sin();
/// assert!((j_half - exact).abs() < 1e-15);
/// ```
pub fn jv<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    kernel::from_f64(kernel::jv(kernel::to_f64(v), kernel::to_f64(x)))
}

/// Exponentially scaled Bessel function of the first kind of order 0.
///
/// This function computes j0e(x) = j0(x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply j0(x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * J₀ₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::j0e;
///
/// // For real arguments, j0e(x) = j0(x)
/// let x = 2.0f64;
/// let result = j0e(x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn j0e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore j0e(x) = j0(x) for real x
    j0(x)
}

/// Exponentially scaled Bessel function of the first kind of order 1.
///
/// This function computes j1e(x) = j1(x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply j1(x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * J₁ₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::j1e;
///
/// // For real arguments, j1e(x) = j1(x)
/// let x = 2.0f64;
/// let result = j1e(x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn j1e<F: Float + FromPrimitive + Debug>(x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore j1e(x) = j1(x) for real x
    j1(x)
}

/// Exponentially scaled Bessel function of the first kind of integer order n.
///
/// This function computes jne(n, x) = jn(n, x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply jn(n, x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `n` - Order (integer)
/// * `x` - Input value
///
/// # Returns
///
/// * Jₙₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::jne;
///
/// // For real arguments, jne(n, x) = jn(n, x)
/// let x = 2.0f64;
/// let result = jne(5, x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn jne<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(n: i32, x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore jne(n, x) = jn(n, x) for real x
    jn(n, x)
}

/// Exponentially scaled Bessel function of the first kind of arbitrary real order.
///
/// This function computes jve(v, x) = jv(v, x) * exp(-abs(x.imag)) for complex x,
/// which prevents overflow for large arguments while preserving relative accuracy.
///
/// For real arguments, this is simply jv(v, x) since exp(-0) = 1.
///
/// # Arguments
///
/// * `v` - Order (any real number)
/// * `x` - Input value
///
/// # Returns
///
/// * Jᵥₑ(x) Exponentially scaled Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::bessel::first_kind::jve;
///
/// // For real arguments, jve(v, x) = jv(v, x)
/// let x = 2.0f64;
/// let result = jve(0.5, x);
/// assert!(result.is_finite());
/// ```
#[allow(dead_code)]
pub fn jve<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(v: F, x: F) -> F {
    // For real arguments, the imaginary part is zero, so exp(-abs(0)) = 1
    // Therefore jve(v, x) = jv(v, x) for real x
    jv(v, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_j0_special_cases() {
        // Test special values
        assert_relative_eq!(j0(0.0), 1.0, epsilon = 1e-10);

        // Test for very small argument
        let j0_small = j0(1e-10);
        assert_relative_eq!(j0_small, 1.0, epsilon = 1e-10);

        // Test that J₀ is close to zero at its first zero
        let first_zero = 2.404825557695773f64;
        let j0_at_zero = j0(first_zero);
        assert!(
            j0_at_zero.abs() < 1e-10,
            "J₀ should be close to zero at its first zero, got {}",
            j0_at_zero
        );
    }

    #[test]
    fn test_j0_moderate_values() {
        // SciPy-verified reference values
        assert_relative_eq!(j0(0.5), 0.9384698072408130, epsilon = 1e-10);
        assert_relative_eq!(j0(1.0), 0.7651976865579665, epsilon = 1e-10);
        assert_relative_eq!(j0(5.0), -0.1775967713143383, epsilon = 1e-10);
        assert_relative_eq!(j0(10.0), -0.2459357644513483, epsilon = 1e-10);
    }

    #[test]
    fn test_j0_large_values() {
        // Test large values
        let j0_50 = j0(50.0);
        let j0_100 = j0(100.0);
        let j0_1000 = j0(1000.0);

        // For large arguments, Bessel functions oscillate with decreasing amplitude
        assert!(j0_50.abs() < 0.1);
        assert!(j0_100.abs() < 0.1);
        assert!(j0_1000.abs() < 0.03);
    }

    #[test]
    fn test_j1_special_cases() {
        // Test special values
        assert_relative_eq!(j1(0.0), 0.0, epsilon = 1e-10);

        // Test for very small argument
        let j1_small = j1(1e-10);
        assert_relative_eq!(j1_small, 5e-11, epsilon = 1e-11);
    }

    #[test]
    fn test_j1_moderate_values() {
        // SciPy-verified reference values
        assert_relative_eq!(j1(0.5), 0.2422684576748739, epsilon = 1e-10);
        assert_relative_eq!(j1(1.0), 0.4400505857449335, epsilon = 1e-10);
        assert_relative_eq!(j1(5.0), -0.3275791375914653, epsilon = 1e-10);
        assert_relative_eq!(j1(10.0), 0.04347274616886141, epsilon = 1e-10);
    }

    #[test]
    fn test_jn_integer_orders() {
        let x = 5.0;

        // Compare with j0, j1
        assert_relative_eq!(jn(0, x), j0(x), epsilon = 1e-10);
        assert_relative_eq!(jn(1, x), j1(x), epsilon = 1e-10);

        // Test higher orders with SciPy-verified reference values
        assert_relative_eq!(jn(2, x), 0.04656511627775229, epsilon = 1e-10);
        assert_relative_eq!(jn(3, x), 0.36483123061366701, epsilon = 1e-10);
        assert_relative_eq!(jn(5, x), 0.26114054612017007, epsilon = 1e-10);
    }

    #[test]
    fn test_jv_integer_orders() {
        let x = 5.0;

        // Compare with j0, j1, jn
        assert_relative_eq!(jv(0.0, x), j0(x), epsilon = 1e-10);
        assert_relative_eq!(jv(1.0, x), j1(x), epsilon = 1e-10);
        assert_relative_eq!(jv(2.0, x), jn(2, x), epsilon = 1e-10);
        assert_relative_eq!(jv(5.0, x), jn(5, x), epsilon = 1e-10);
    }

    #[test]
    fn test_jv_half_integer_orders() {
        // Known values for half-integer orders
        // J_{1/2}(x) = sqrt(2/(πx)) * sin(x)
        let x = 2.0;
        let j_half = jv(0.5, x);
        let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * x.sin();
        assert_relative_eq!(j_half, exact, epsilon = 1e-8);

        // J_{3/2}(x) = sqrt(2/(πx)) * (sin(x)/x - cos(x))
        let j_three_half = jv(1.5, x);
        let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * (x.sin() / x - x.cos());
        assert_relative_eq!(j_three_half, exact, epsilon = 1e-8);
    }

    #[test]
    fn test_jv_negative_orders() {
        // Test the relationship between positive and negative orders
        // J_{-n}(x) = (-1)^n J_n(x) for integer n
        let x = 3.0;
        assert_relative_eq!(jv(-1.0, x), -j1(x), epsilon = 1e-10);
        assert_relative_eq!(jv(-2.0, x), jn(2, x), epsilon = 1e-10);

        // For non-integer order v, J_{-v}(x) ≠ (-1)^v J_v(x)
        // Instead we need the full relationship involving Gamma functions
        // This is a more complex test that would require a separate implementation
    }

    #[test]
    fn test_jv_negative_argument() {
        // For integer n, J_n(-x) = (-1)^n J_n(x)
        let x = 4.0;
        assert_relative_eq!(jv(0.0, -x), j0(x), epsilon = 1e-10);
        assert_relative_eq!(jv(1.0, -x), -j1(x), epsilon = 1e-10);
        assert_relative_eq!(jv(2.0, -x), jn(2, x), epsilon = 1e-10);
        assert_relative_eq!(jv(3.0, -x), -jn(3, x), epsilon = 1e-10);

        // For non-integer v, J_v(-x) is generally complex
        // The real part is cos(πv) J_v(x)
        let v = 0.5;
        let cos_pi_v = (std::f64::consts::PI * v).cos();
        let expected = cos_pi_v * jv(v, x);
        assert_relative_eq!(jv(v, -x), expected, epsilon = 1e-8);
    }
}
