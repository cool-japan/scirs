//! Mathieu Functions
//!
//! This module provides implementations of Mathieu functions, which are
//! solutions to the Mathieu differential equation:
//!
//! d²y/dz² + [a - 2q cos(2z)]y = 0
//!
//! These functions are important in the analysis of wave equations in elliptical
//! coordinates, vibration problems, and other physical systems with elliptical
//! symmetry.
//!
//! Characteristic values and Fourier coefficients are the eigenvalues (bisection
//! with Sturm counts) and eigenvectors (twisted factorisation) of the tridiagonal
//! matrices of DLMF §28.4.

pub mod advanced;
mod fourier;

use crate::error::SpecialResult;
use crate::gamma::real_kernels::{from_f64, to_f64};
use fourier::{characteristic_value, coefficients, evaluate, Kind};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Characteristic value of even Mathieu functions
///
/// Computes the characteristic value for the even solution, ce_m(z, q),
/// of Mathieu's differential equation.
///
/// # Arguments
///
/// * `m` - Order of the function (non-negative integer)
/// * `q` - Parameter of the function
///
/// # Returns
///
/// * Characteristic value for the even Mathieu function
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_a;
/// use approx::assert_relative_eq;
///
/// // a_0(0) = 0, a_1(0) = 1, etc.
/// assert_relative_eq!(mathieu_a(0, 0.0f64).unwrap(), 0.0, epsilon = 1e-10);
/// assert_relative_eq!(mathieu_a(1, 0.0f64).unwrap(), 1.0, epsilon = 1e-10);
///
/// // a_0(1.0) ≈ -0.4551386 (SciPy reference)
/// let a0 = mathieu_a(0, 1.0f64).unwrap();
/// assert_relative_eq!(a0, -0.4551386041, epsilon = 1e-6);
///
/// // a_1(1.0) ≈ 1.8591080725
/// let a1 = mathieu_a(1, 1.0f64).unwrap();
/// assert_relative_eq!(a1, 1.8591080725, epsilon = 1e-6);
/// ```
pub fn mathieu_a<F>(m: usize, q: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug,
{
    Ok(from_f64(characteristic_value(Kind::Even, m, to_f64(q))))
}

/// Characteristic value of odd Mathieu functions
///
/// Computes the characteristic value for the odd solution, se_m(z, q),
/// of Mathieu's differential equation.
///
/// # Arguments
///
/// * `m` - Order of the function (non-negative integer, ≥ 1)
/// * `q` - Parameter of the function
///
/// # Returns
///
/// * Characteristic value for the odd Mathieu function
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_b;
/// use approx::assert_relative_eq;
///
/// // b_1(0) = 1, b_2(0) = 4, etc.
/// assert_relative_eq!(mathieu_b(1, 0.0f64).unwrap(), 1.0, epsilon = 1e-10);
/// assert_relative_eq!(mathieu_b(2, 0.0f64).unwrap(), 4.0, epsilon = 1e-10);
///
/// // b_1(1.0) ≈ -0.1102488170 (SciPy reference)
/// let b1 = mathieu_b(1, 1.0f64).unwrap();
/// assert_relative_eq!(b1, -0.1102488170, epsilon = 1e-6);
///
/// // b_2(1.0) ≈ 3.9170247730
/// let b2 = mathieu_b(2, 1.0f64).unwrap();
/// assert_relative_eq!(b2, 3.9170247730, epsilon = 1e-6);
/// ```
pub fn mathieu_b<F>(m: usize, q: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug,
{
    if m == 0 {
        return Ok(F::infinity());
    }
    Ok(from_f64(characteristic_value(Kind::Odd, m, to_f64(q))))
}

/// Fourier coefficients for even Mathieu functions
///
/// Computes the Fourier coefficients for the even Mathieu functions.
/// For even m=2n, returns coefficients A_(2n)^(2k) for k=0,1,2,...
/// For odd m=2n+1, returns coefficients A_(2n+1)^(2k+1) for k=0,1,2,...
///
/// # Arguments
///
/// * `m` - Order of the Mathieu function (non-negative integer)
/// * `q` - Parameter of the function
///
/// # Returns
///
/// * Vector of Fourier coefficients for the even Mathieu function
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_even_coef;
/// use approx::assert_relative_eq;
///
/// // For q=0, only one non-zero coefficient; the norm 2 A_0² + A_2² + … is 1
/// let coeffs = mathieu_even_coef(0, 0.0f64).unwrap();
/// assert!(coeffs.len() > 0);
/// assert_relative_eq!(coeffs[0], std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-10);
///
/// // For q=0, m=2: A_2^2 = 1 at index 1
/// let coeffs2 = mathieu_even_coef(2, 0.0f64).unwrap();
/// assert_relative_eq!(coeffs2[1], 1.0, epsilon = 1e-10);
///
/// // SciPy: mathieu_even_coef(0, 1)[:2]
/// let coeffs_q1 = mathieu_even_coef(0, 1.0f64).unwrap();
/// assert_relative_eq!(coeffs_q1[0], 0.6729896723164999, epsilon = 1e-12);
/// assert_relative_eq!(coeffs_q1[1], -0.30630358003683744, epsilon = 1e-12);
/// ```
pub fn mathieu_even_coef<F>(m: usize, q: F) -> SpecialResult<Vec<F>>
where
    F: Float + FromPrimitive + Debug + std::iter::Sum,
{
    Ok(coefficients(Kind::Even, m, to_f64(q))
        .into_iter()
        .map(from_f64)
        .collect())
}

/// Fourier coefficients for odd Mathieu functions
///
/// Computes the Fourier coefficients for the odd Mathieu functions.
/// For odd m=2n+1, returns coefficients B_(2n+1)^(2k+1) for k=0,1,2,...
/// For even m=2n+2, returns coefficients B_(2n+2)^(2k+2) for k=0,1,2,...
///
/// # Arguments
///
/// * `m` - Order of the Mathieu function (non-negative integer, ≥ 1)
/// * `q` - Parameter of the function
///
/// # Returns
///
/// * Vector of Fourier coefficients for the odd Mathieu function
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_odd_coef;
/// use approx::assert_relative_eq;
///
/// // For q=0, m=1: B_1^1 = 1 at index 0
/// let coeffs = mathieu_odd_coef(1, 0.0f64).unwrap();
/// assert!(coeffs.len() > 0);
/// assert_relative_eq!(coeffs[0], 1.0, epsilon = 1e-10);
///
/// // For q=0, m=3: B_3^3 = 1 at index 1
/// let coeffs3 = mathieu_odd_coef(3, 0.0f64).unwrap();
/// assert_relative_eq!(coeffs3[1], 1.0, epsilon = 1e-10);
///
/// // For q=1, m=1: dominant coefficient is near 1 (normalized)
/// let coeffs_q1 = mathieu_odd_coef(1, 1.0f64).unwrap();
/// assert!(coeffs_q1[0].abs() > 0.5);
/// ```
pub fn mathieu_odd_coef<F>(m: usize, q: F) -> SpecialResult<Vec<F>>
where
    F: Float + FromPrimitive + Debug + std::iter::Sum,
{
    if m == 0 {
        return Ok(Vec::new());
    }
    Ok(coefficients(Kind::Odd, m, to_f64(q))
        .into_iter()
        .map(from_f64)
        .collect())
}

/// Even Mathieu function and its derivative
///
/// Computes the even Mathieu function, ce_m(x, q), and its derivative.
///
/// # Arguments
///
/// * `m` - Order of the function (non-negative integer)
/// * `q` - Parameter of the function
/// * `x` - Argument of the function in radians (SciPy's function takes degrees)
///
/// # Returns
///
/// * Tuple containing (function value, derivative value)
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_cem;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// // ce_0(0, x) = 1/√2 for all x (q=0)
/// let (ce0, ce0_p) = mathieu_cem(0, 0.0f64, PI/4.0).unwrap();
/// assert_relative_eq!(ce0, std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-10);
/// assert_relative_eq!(ce0_p, 0.0, epsilon = 1e-10);
///
/// // ce_1(0, π/4) = cos(π/4) (q=0)
/// let (ce1, _) = mathieu_cem(1, 0.0f64, PI/4.0).unwrap();
/// assert_relative_eq!(ce1, (PI/4.0).cos(), epsilon = 1e-10);
///
/// // ce_0(q=1, x=π/4): finite and bounded
/// let (ce, ce_p) = mathieu_cem(0, 1.0f64, PI/4.0).unwrap();
/// assert!(ce.is_finite() && ce_p.is_finite());
/// ```
pub fn mathieu_cem<F>(m: usize, q: F, x: F) -> SpecialResult<(F, F)>
where
    F: Float + FromPrimitive + Debug + std::iter::Sum,
{
    let series = coefficients(Kind::Even, m, to_f64(q));
    let (y, dy) = evaluate(Kind::Even, m, &series, to_f64(x));
    Ok((from_f64(y), from_f64(dy)))
}

/// Odd Mathieu function and its derivative
///
/// Computes the odd Mathieu function, se_m(x, q), and its derivative.
///
/// # Arguments
///
/// * `m` - Order of the function (non-negative integer)
/// * `q` - Parameter of the function
/// * `x` - Argument of the function in radians (SciPy's function takes degrees)
///
/// # Returns
///
/// * Tuple containing (function value, derivative value)
///
/// # Examples
///
/// ```
/// use scirs2_special::mathieu_sem;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// // se_1(0, π/4) = sin(π/4)
/// let (se1, se1_p) = mathieu_sem(1, 0.0f64, PI/4.0).unwrap();
/// assert_relative_eq!(se1, (PI/4.0).sin(), epsilon = 1e-10);
/// assert_relative_eq!(se1_p, (PI/4.0).cos(), epsilon = 1e-10);
///
/// // se_2(0, π/4) = sin(2*π/4) = sin(π/2) = 1
/// let (se2, _) = mathieu_sem(2, 0.0f64, PI/4.0).unwrap();
/// assert_relative_eq!(se2, (PI/2.0).sin(), epsilon = 1e-10);
///
/// // se_1(q=1, x=π/4): finite
/// let (se, se_p) = mathieu_sem(1, 1.0f64, PI/4.0).unwrap();
/// assert!(se.is_finite() && se_p.is_finite());
/// ```
pub fn mathieu_sem<F>(m: usize, q: F, x: F) -> SpecialResult<(F, F)>
where
    F: Float + FromPrimitive + Debug + std::iter::Sum,
{
    if m == 0 {
        return Ok((F::zero(), F::zero()));
    }
    let series = coefficients(Kind::Odd, m, to_f64(q));
    let (y, dy) = evaluate(Kind::Odd, m, &series, to_f64(x));
    Ok((from_f64(y), from_f64(dy)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    // Reference values from scipy.special.mathieu_a / mathieu_b
    const A0_Q1: f64 = -0.4551386041;
    const A1_Q1: f64 = 1.8591080725;
    const A2_Q1: f64 = 4.3713009827;
    const A3_Q1: f64 = 9.0783688472;
    const B1_Q1: f64 = -0.1102488170;
    const B2_Q1: f64 = 3.9170247730;
    const B3_Q1: f64 = 9.0477392598;

    const A0_Q01: f64 = -0.0049945438;
    const A1_Q01: f64 = 1.0987343130;
    const A2_Q01: f64 = 4.0041611598;
    const B1_Q01: f64 = 0.8987655570;
    const B2_Q01: f64 = 3.9991667028;

    #[test]
    fn test_mathieu_a_special_cases() {
        // q = 0: a_m = m²
        assert_relative_eq!(mathieu_a::<f64>(0, 0.0).unwrap(), 0.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_a::<f64>(1, 0.0).unwrap(), 1.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_a::<f64>(2, 0.0).unwrap(), 4.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_a::<f64>(3, 0.0).unwrap(), 9.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_a::<f64>(4, 0.0).unwrap(), 16.0, epsilon = 1e-10);
    }

    #[test]
    fn test_mathieu_b_special_cases() {
        // q = 0: b_m = m²
        assert_relative_eq!(mathieu_b::<f64>(1, 0.0).unwrap(), 1.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_b::<f64>(2, 0.0).unwrap(), 4.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_b::<f64>(3, 0.0).unwrap(), 9.0, epsilon = 1e-10);
        assert_relative_eq!(mathieu_b::<f64>(4, 0.0).unwrap(), 16.0, epsilon = 1e-10);
    }

    #[test]
    fn test_mathieu_a_q1_reference() {
        // Match SciPy reference values at q=1 to 1e-5 tolerance
        assert_relative_eq!(mathieu_a::<f64>(0, 1.0).unwrap(), A0_Q1, epsilon = 1e-5);
        assert_relative_eq!(mathieu_a::<f64>(1, 1.0).unwrap(), A1_Q1, epsilon = 1e-5);
        assert_relative_eq!(mathieu_a::<f64>(2, 1.0).unwrap(), A2_Q1, epsilon = 1e-5);
        assert_relative_eq!(mathieu_a::<f64>(3, 1.0).unwrap(), A3_Q1, epsilon = 1e-5);
    }

    #[test]
    fn test_mathieu_b_q1_reference() {
        // Match SciPy reference values at q=1 to 1e-5 tolerance
        assert_relative_eq!(mathieu_b::<f64>(1, 1.0).unwrap(), B1_Q1, epsilon = 1e-5);
        assert_relative_eq!(mathieu_b::<f64>(2, 1.0).unwrap(), B2_Q1, epsilon = 1e-5);
        assert_relative_eq!(mathieu_b::<f64>(3, 1.0).unwrap(), B3_Q1, epsilon = 1e-5);
    }

    #[test]
    fn test_mathieu_a_q01_reference() {
        assert_relative_eq!(mathieu_a::<f64>(0, 0.1).unwrap(), A0_Q01, epsilon = 1e-6);
        assert_relative_eq!(mathieu_a::<f64>(1, 0.1).unwrap(), A1_Q01, epsilon = 1e-6);
        assert_relative_eq!(mathieu_a::<f64>(2, 0.1).unwrap(), A2_Q01, epsilon = 1e-6);
    }

    #[test]
    fn test_mathieu_b_q01_reference() {
        assert_relative_eq!(mathieu_b::<f64>(1, 0.1).unwrap(), B1_Q01, epsilon = 1e-6);
        assert_relative_eq!(mathieu_b::<f64>(2, 0.1).unwrap(), B2_Q01, epsilon = 1e-6);
    }

    #[test]
    fn test_mathieu_small_q() {
        // Verify sign properties for small q
        let a0 = mathieu_a::<f64>(0, 0.1).unwrap();
        let a1 = mathieu_a::<f64>(1, 0.1).unwrap();
        let b1 = mathieu_b::<f64>(1, 0.1).unwrap();
        let b2 = mathieu_b::<f64>(2, 0.1).unwrap();

        // a₀ should be negative for small positive q
        assert!(a0 < 0.0);
        // a₁ should be > 1 for small positive q
        assert!(a1 > 1.0);
        // b₁ should be < 1 for small positive q
        assert!(b1 < 1.0);
        // b₂ should be < 4 for small positive q
        assert!(b2 < 4.0);
    }

    #[test]
    fn test_even_fourier_coefficients() {
        // For q=0, only one coefficient is non-zero
        let coeffs0 = mathieu_even_coef::<f64>(0, 0.0).unwrap();
        assert!(!coeffs0.is_empty());
        // 2A₀² + ΣA² = 1 (DLMF 28.4.9)
        assert_relative_eq!(coeffs0[0], std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-10);

        let coeffs2 = mathieu_even_coef::<f64>(2, 0.0).unwrap();
        assert!(coeffs2.len() > 1);
        assert_relative_eq!(coeffs2[1], 1.0, epsilon = 1e-10);

        // For small q, the dominant coefficient is large (near 1) and others are small
        let coeffs_small_q = mathieu_even_coef::<f64>(0, 0.1).unwrap();
        assert!(coeffs_small_q.len() > 1);
        // SciPy
        assert_relative_eq!(coeffs_small_q[0], 0.706666198353984, epsilon = 1e-10);
        // Second coefficient A_2 should be small
        assert!(coeffs_small_q[1].abs() < 0.15);
    }

    #[test]
    fn test_odd_fourier_coefficients() {
        // For q=0, only one coefficient is non-zero
        let coeffs1 = mathieu_odd_coef::<f64>(1, 0.0).unwrap();
        assert!(!coeffs1.is_empty());
        assert_relative_eq!(coeffs1[0], 1.0, epsilon = 1e-10);

        let coeffs3 = mathieu_odd_coef::<f64>(3, 0.0).unwrap();
        assert!(coeffs3.len() > 1);
        assert_relative_eq!(coeffs3[1], 1.0, epsilon = 1e-10);

        // For small q, the dominant coefficient is near 1
        let coeffs_small_q = mathieu_odd_coef::<f64>(1, 0.1).unwrap();
        assert!(coeffs_small_q.len() > 1);
        // Tightened tolerance: dominant coefficient B_1 should be near 1
        assert!(coeffs_small_q[0].abs() > 0.99);
        // Second coefficient B_3 should be small
        assert!(coeffs_small_q[1].abs() < 0.15);
    }

    #[test]
    fn test_mathieu_cem_sem_zero_q() {
        // For q=0, ce₀(x) = 1/√2
        let (ce0, ce0_prime) = mathieu_cem(0, 0.0f64, PI / 4.0).unwrap();
        assert_relative_eq!(ce0, std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-10);
        assert_relative_eq!(ce0_prime, 0.0, epsilon = 1e-10);

        // For q=0, ce₁(x) = cos(x)
        let (ce1, ce1_prime) = mathieu_cem(1, 0.0f64, PI / 4.0).unwrap();
        assert_relative_eq!(ce1, (PI / 4.0).cos(), epsilon = 1e-10);
        assert_relative_eq!(ce1_prime, -(PI / 4.0).sin(), epsilon = 1e-10);

        // For q=0, se₁(x) = sin(x)
        let (se1, se1_prime) = mathieu_sem(1, 0.0f64, PI / 4.0).unwrap();
        assert_relative_eq!(se1, (PI / 4.0).sin(), epsilon = 1e-10);
        assert_relative_eq!(se1_prime, (PI / 4.0).cos(), epsilon = 1e-10);

        // For q=0, se₂(x) = sin(2x)
        let (se2, se2_prime) = mathieu_sem(2, 0.0f64, PI / 4.0).unwrap();
        assert_relative_eq!(se2, (PI / 2.0).sin(), epsilon = 1e-10);
        assert_relative_eq!(se2_prime, 2.0 * (PI / 2.0).cos(), epsilon = 1e-10);
    }

    #[test]
    fn test_mathieu_cem_finite_nonzero_q() {
        let (ce, ce_p) = mathieu_cem(0, 1.0f64, PI / 4.0).unwrap();
        assert!(ce.is_finite() && ce_p.is_finite());
        let (ce1, ce1_p) = mathieu_cem(1, 1.0f64, PI / 4.0).unwrap();
        assert!(ce1.is_finite() && ce1_p.is_finite());
    }

    #[test]
    fn test_mathieu_sem_finite_nonzero_q() {
        let (se, se_p) = mathieu_sem(1, 1.0f64, PI / 4.0).unwrap();
        assert!(se.is_finite() && se_p.is_finite());
        let (se2, se2_p) = mathieu_sem(2, 1.0f64, PI / 4.0).unwrap();
        assert!(se2.is_finite() && se2_p.is_finite());
    }

    #[test]
    fn test_a_b_interleaving() {
        // For q > 0: a_0 < b_1 < a_1 < b_2 < a_2 < b_3 < a_3 < ...
        let q = 1.0_f64;
        let a0 = mathieu_a::<f64>(0, q).unwrap();
        let b1 = mathieu_b::<f64>(1, q).unwrap();
        let a1 = mathieu_a::<f64>(1, q).unwrap();
        let b2 = mathieu_b::<f64>(2, q).unwrap();
        let a2 = mathieu_a::<f64>(2, q).unwrap();
        let b3 = mathieu_b::<f64>(3, q).unwrap();
        let a3 = mathieu_a::<f64>(3, q).unwrap();
        assert!(a0 < b1, "a_0 < b_1 failed: {} vs {}", a0, b1);
        assert!(b1 < a1, "b_1 < a_1 failed: {} vs {}", b1, a1);
        assert!(a1 < b2, "a_1 < b_2 failed: {} vs {}", a1, b2);
        assert!(b2 < a2, "b_2 < a_2 failed: {} vs {}", b2, a2);
        assert!(a2 < b3, "a_2 < b_3 failed: {} vs {}", a2, b3);
        assert!(b3 < a3, "b_3 < a_3 failed: {} vs {}", b3, a3);
    }

    #[test]
    fn large_q_keeps_the_order_of_the_characteristic_values() {
        // a_0 < b_1 < a_1 < b_2 < ... for q > 0 (DLMF 28.2.16)
        for q in [1.0, 60.0, 1000.0] {
            let mut previous = f64::NEG_INFINITY;
            for m in 0..40 {
                if m > 0 {
                    let b = mathieu_b(m, q).expect("b");
                    assert!(b >= previous - 1e-9 * q, "b_{m}({q})");
                    previous = b;
                }
                let a = mathieu_a(m, q).expect("a");
                assert!(a >= previous - 1e-9 * q, "a_{m}({q})");
                previous = a;
            }
        }
    }
}
