//! Orthogonal polynomials
//!
//! This module provides implementations of various orthogonal polynomials,
//! including Legendre, Laguerre, Hermite, and Chebyshev polynomials.

use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + FromPrimitive>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Computes the value of the Legendre polynomial P_n(x) of degree n.
///
/// Legendre polynomials P_n(x) are solutions to the differential equation:
/// (1-x²) d²y/dx² - 2x dy/dx + n(n+1)y = 0
///
/// They are orthogonal with respect to the weight function w(x) = 1 on [-1, 1].
///
/// # Arguments
///
/// * `n` - Degree of the Legendre polynomial (non-negative integer)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of P_n(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::legendre;
///
/// // P₀(x) = 1
/// assert!((legendre(0, 0.5f64) - 1.0).abs() < 1e-10);
///
/// // P₁(x) = x
/// assert!((legendre(1, 0.5f64) - 0.5).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn legendre<F: Float + FromPrimitive + Debug>(n: usize, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        return x;
    }

    // Use recurrence relation:
    // (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x)

    let mut p_nminus_1 = F::one(); // P₀(x)
    let mut p_n = x; // P₁(x)

    for k in 1..n {
        let k_f = F::from(k).expect("Failed to convert to float");
        let k_plus_1 = k_f + F::one();
        let two_k_plus_1 = k_f + k_f + F::one();

        let p_n_plus_1 = (two_k_plus_1 * x * p_n - k_f * p_nminus_1) / k_plus_1;
        p_nminus_1 = p_n;
        p_n = p_n_plus_1;
    }

    p_n
}

/// Computes the associated Legendre function P_n^m(x).
///
/// Associated Legendre functions are the canonical solutions of the
/// general Legendre differential equation:
/// (1-x²) d²y/dx² - 2x dy/dx + [n(n+1) - m²/(1-x²)] y = 0
///
/// # Arguments
///
/// * `n` - Degree (non-negative integer)
/// * `m` - Order (integer with |m| ≤ n)
/// * `x` - Point at which to evaluate the function (|x| ≤ 1)
///
/// # Returns
///
/// * Value of P_n^m(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::{legendre, legendre_assoc};
///
/// // P₀⁰(x) = P₀(x) = 1
/// assert!((legendre_assoc(0, 0, 0.5f64) - legendre(0, 0.5f64)).abs() < 1e-10);
///
/// // P₁⁰(x) = P₁(x) = x
/// assert!((legendre_assoc(1, 0, 0.5f64) - legendre(1, 0.5f64)).abs() < 1e-10);
///
/// // P₁¹(x) = -sqrt(1-x²)
/// let expected = -(1.0f64 - 0.5f64*0.5f64).sqrt();
/// assert!((legendre_assoc(1, 1, 0.5f64) - expected).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn legendre_assoc<F: Float + FromPrimitive + Debug>(n: usize, m: i32, x: F) -> F {
    // Check if |m| <= n
    let m_abs = m.unsigned_abs() as usize;
    if m_abs > n {
        return F::zero();
    }

    // For m = 0, regular Legendre polynomial
    if m == 0 {
        return legendre(n, x);
    }

    // Special cases
    if n == 0 {
        return if m == 0 { F::one() } else { F::zero() };
    }

    if x.abs() == F::one() {
        // The factor (1-x²)^(m/2)
        return F::zero();
    }

    // For negative m, use relation:
    // P_n^{-m}(x) = (-1)^m * (n-m)!/(n+m)! * P_n^m(x)
    if m < 0 {
        let sign = if m % 2 == 0 { F::one() } else { -F::one() };

        // Calculate factorial ratio (n-|m|)!/(n+|m|)!
        let mut factor = F::one();
        let start = n - m_abs + 1;
        let end = n + m_abs;
        if start <= end {
            factor = (start..=end).fold(F::one(), |acc, k| {
                acc / F::from(k).expect("Failed to convert to float")
            });
        }

        return sign * factor * legendre_assoc(n, -m, x);
    }

    // Start from P_m^m(x) = (-1)^m (2m-1)!! (1-x²)^(m/2), with the Condon-Shortley phase
    let root = (F::one() - x * x).sqrt();
    let mut previous = F::zero(); // P_{m-1}^m(x)
    let mut current = (1..=m_abs).fold(F::one(), |product, k| {
        -product * F::from(2 * k - 1).expect("Failed to convert to float") * root
    });

    // (k-m) P_k^m(x) = (2k-1) x P_{k-1}^m(x) - (k+m-1) P_{k-2}^m(x)
    for k in m_abs + 1..=n {
        let convert = |value: usize| F::from(value).expect("Failed to convert to float");
        let next = (convert(2 * k - 1) * x * current - convert(k + m_abs - 1) * previous)
            / convert(k - m_abs);
        previous = current;
        current = next;
    }

    current
}

/// Computes the value of the Laguerre polynomial L_n(x) of degree n.
///
/// Laguerre polynomials L_n(x) are solutions to the differential equation:
/// x d²y/dx² + (1-x) dy/dx + ny = 0
///
/// They are orthogonal with respect to the weight function w(x) = e^(-x) on [0, ∞).
///
/// # Arguments
///
/// * `n` - Degree of the Laguerre polynomial (non-negative integer)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of L_n(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::laguerre;
///
/// // L₀(x) = 1
/// assert!((laguerre(0, 0.5f64) - 1.0).abs() < 1e-10);
///
/// // L₁(x) = 1 - x
/// assert!((laguerre(1, 0.5f64) - 0.5).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn laguerre<F: Float + FromPrimitive + Debug>(n: usize, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        return F::one() - x;
    }

    // Use recurrence relation:
    // (n+1) L_{n+1}(x) = (2n+1-x) L_n(x) - n L_{n-1}(x)

    let mut l_nminus_1 = F::one(); // L₀(x)
    let mut l_n = F::one() - x; // L₁(x)

    for k in 1..n {
        let k_f = F::from(k).expect("Failed to convert to float");
        let k_plus_1 = k_f + F::one();
        let two_k_plus_1 = k_f + k_f + F::one();

        let l_n_plus_1 = ((two_k_plus_1 - x) * l_n - k_f * l_nminus_1) / k_plus_1;
        l_nminus_1 = l_n;
        l_n = l_n_plus_1;
    }

    l_n
}

/// Computes the value of the generalized Laguerre polynomial L_n^(α)(x).
///
/// Generalized Laguerre polynomials L_n^(α)(x) are solutions to the differential equation:
/// x d²y/dx² + (α+1-x) dy/dx + ny = 0
///
/// They are orthogonal with respect to the weight function w(x) = x^α e^(-x) on [0, ∞).
///
/// # Arguments
///
/// * `n` - Degree of the polynomial (non-negative integer)
/// * `alpha` - Parameter (typically non-negative)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of L_n^(α)(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::{laguerre, laguerre_generalized};
///
/// // L₀⁽⁰⁾(x) = L₀(x) = 1
/// assert!((laguerre_generalized(0, 0.0f64, 0.5f64) - laguerre(0, 0.5f64)).abs() < 1e-10f64);
///
/// // L₁⁽¹⁾(x) = 2 - x
/// assert!((laguerre_generalized(1, 1.0f64, 0.5f64) - 1.5f64).abs() < 1e-10f64);
/// ```
#[allow(dead_code)]
pub fn laguerre_generalized<F: Float + FromPrimitive + Debug>(n: usize, alpha: F, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        return F::one() + alpha - x;
    }

    // Use recurrence relation:
    // (n+1) L_{n+1}^(α)(x) = (2n+1+α-x) L_n^(α)(x) - (n+α) L_{n-1}^(α)(x)

    let mut l_nminus_1 = F::one(); // L₀^(α)(x)
    let mut l_n = F::one() + alpha - x; // L₁^(α)(x)

    for k in 1..n {
        let k_f = F::from(k).expect("Failed to convert to float");
        let k_plus_1 = k_f + F::one();
        let two_k_plus_1 = k_f + k_f + F::one();

        let l_n_plus_1 = ((two_k_plus_1 + alpha - x) * l_n - (k_f + alpha) * l_nminus_1) / k_plus_1;
        l_nminus_1 = l_n;
        l_n = l_n_plus_1;
    }

    l_n
}

/// Computes the value of the Hermite polynomial H_n(x) of degree n.
///
/// Hermite polynomials H_n(x) are solutions to the differential equation:
/// d²y/dx² - 2x dy/dx + 2ny = 0
///
/// They are orthogonal with respect to the weight function w(x) = e^(-x²) on (-∞, ∞).
///
/// # Arguments
///
/// * `n` - Degree of the Hermite polynomial (non-negative integer)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of H_n(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::hermite;
///
/// // H₀(x) = 1
/// assert!((hermite(0, 0.5f64) - 1.0).abs() < 1e-10);
///
/// // H₁(x) = 2x
/// assert!((hermite(1, 0.5f64) - 1.0).abs() < 1e-10);
///
/// // H₂(x) = 4x² - 2 = 4(0.5)² - 2 = 1 - 2 = -1
/// assert!((hermite(2, 0.5f64) - (-1.0)).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn hermite<F: Float + FromPrimitive + Debug>(n: usize, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        return x + x; // 2x
    }

    // Use recurrence relation:
    // H_{n+1}(x) = 2x H_n(x) - 2n H_{n-1}(x)

    let mut h_nminus_1 = F::one(); // H₀(x)
    let mut h_n = x + x; // H₁(x)

    for k in 1..n {
        let k_f = F::from(k).expect("Failed to convert to float");
        let k_times_2 = k_f + k_f;

        // Recurrence: H_{n+1}(x) = 2x H_n(x) - 2n H_{n-1}(x)
        // Fixed operator precedence: (x + x) * h_n = 2x * h_n
        let h_n_plus_1 = (x + x) * h_n - k_times_2 * h_nminus_1;
        h_nminus_1 = h_n;
        h_n = h_n_plus_1;
    }

    h_n
}

/// Computes the value of the Hermite function (probabilists' Hermite polynomial) He_n(x).
///
/// Probabilists' Hermite polynomials He_n(x) differ from the physicists' version H_n(x)
/// and are related by He_n(x) = 2^(-n/2) H_n(x/√2).
///
/// These polynomials are orthogonal with respect to the weight function w(x) = e^(-x²/2).
///
/// # Arguments
///
/// * `n` - Degree of the polynomial (non-negative integer)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of He_n(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::hermite_prob;
///
/// // He₀(x) = 1
/// assert!((hermite_prob(0, 0.5f64) - 1.0).abs() < 1e-10);
///
/// // He₁(x) = x
/// assert!((hermite_prob(1, 0.5f64) - 0.5).abs() < 1e-10);
///
/// // He₂(x) = x² - 1
/// assert!((hermite_prob(2, 0.5f64) - (-0.75)).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn hermite_prob<F: Float + FromPrimitive + Debug>(n: usize, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        return x;
    }

    // Use recurrence relation:
    // He_{n+1}(x) = x He_n(x) - n He_{n-1}(x)

    let mut he_nminus_1 = F::one(); // He₀(x)
    let mut he_n = x; // He₁(x)

    for k in 1..n {
        let k_f = F::from(k).expect("Failed to convert to float");

        let he_n_plus_1 = x * he_n - k_f * he_nminus_1;
        he_nminus_1 = he_n;
        he_n = he_n_plus_1;
    }

    he_n
}

/// Computes the value of the Chebyshev polynomial of the first kind T_n(x) of degree n.
///
/// Chebyshev polynomials of the first kind T_n(x) are solutions to the differential equation:
/// (1-x²) d²y/dx² - x dy/dx + n²y = 0
///
/// They are orthogonal with respect to the weight function w(x) = 1/√(1-x²) on [-1, 1].
///
/// # Arguments
///
/// * `n` - Degree of the polynomial (non-negative integer)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of T_n(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::chebyshev;
///
/// // T₀(x) = 1
/// assert!((chebyshev(0, 0.5f64, true) - 1.0).abs() < 1e-10);
///
/// // T₁(x) = x
/// assert!((chebyshev(1, 0.5f64, true) - 0.5).abs() < 1e-10);
///
/// // T₂(x) = 2x² - 1
/// assert!((chebyshev(2, 0.5f64, true) - (-0.5)).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn chebyshev<F: Float + FromPrimitive + Debug>(n: usize, x: F, firstkind: bool) -> F {
    if firstkind {
        // Chebyshev polynomials of the first _kind T_n(x)

        // Special cases
        if n == 0 {
            return F::one();
        }

        if n == 1 {
            return x;
        }

        // For |x| <= 1, use the trigonometric definition
        if x <= F::one() && x >= -F::one() {
            let n_f = F::from(n).expect("Failed to convert to float");
            return (n_f * x.acos()).cos();
        }

        // For |x| > 1, use the hyperbolic definition
        let n_f = F::from(n).expect("Failed to convert to float");
        if x > F::one() {
            (n_f * x.acosh()).cosh()
        } else {
            // For x < -1
            if n.is_multiple_of(2) {
                // Even n: T_n(-x) = T_n(x)
                (n_f * (-x).acosh()).cosh()
            } else {
                // Odd n: T_n(-x) = -T_n(x)
                -(n_f * (-x).acosh()).cosh()
            }
        }
    } else {
        // Chebyshev polynomials of the second _kind U_n(x)

        // Special cases
        if n == 0 {
            return F::one();
        }

        if n == 1 {
            return x + x; // 2x
        }

        // Use recurrence relation:
        // U_{n+1}(x) = 2x U_n(x) - U_{n-1}(x)

        let mut u_nminus_1 = F::one(); // U₀(x)
        let mut u_n = x + x; // U₁(x)

        for _ in 1..n {
            let u_n_plus_1 = (x + x) * u_n - u_nminus_1;
            u_nminus_1 = u_n;
            u_n = u_n_plus_1;
        }

        u_n
    }
}

/// Computes the value of the Gegenbauer (advancedspherical) polynomial C_n^(λ)(x).
///
/// Gegenbauer polynomials C_n^(λ)(x) are solutions to the differential equation:
/// (1-x²) d²y/dx² - (2λ+1)x dy/dx + n(n+2λ)y = 0
///
/// They are orthogonal with respect to the weight function w(x) = (1-x²)^(λ-1/2) on [-1, 1].
///
/// # Arguments
///
/// * `n` - Degree of the polynomial (non-negative integer)
/// * `lambda` - Parameter (typically > -0.5). For λ = 0, where every C_n^(λ) with n > 0 vanishes,
///   the limit of C_n^(λ)(x)/λ is returned, which is (2/n) T_n(x)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of C_n^(λ)(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::{gegenbauer, chebyshev};
///
/// // C₂⁽¹⁾(x) = U₂(x) = 4x² - 1, the Chebyshev polynomial of the second kind
/// let x = 0.7f64;
/// let c_2_1 = gegenbauer(2, 1.0f64, x);
/// assert!((c_2_1 - 0.96).abs() < 1e-14);
/// assert!((c_2_1 - chebyshev(2, x, false)).abs() < 1e-14);
/// ```
#[allow(dead_code)]
pub fn gegenbauer<F: Float + FromPrimitive + Debug>(n: usize, lambda: F, x: F) -> F {
    if n == 0 {
        return F::one();
    }

    let two = const_f64::<F>(2.0);
    if lambda == F::zero() {
        return two * chebyshev(n, x, true) / F::from(n).expect("Failed to convert to float");
    }

    // (k+1) C_{k+1}^(λ)(x) = 2(k+λ) x C_k^(λ)(x) - (k+2λ-1) C_{k-1}^(λ)(x)
    let mut previous = F::one(); // C₀^(λ)(x)
    let mut current = two * lambda * x; // C₁^(λ)(x)
    for k in 1..n {
        let k = F::from(k).expect("Failed to convert to float");
        let next = (two * (k + lambda) * x * current - (k + two * lambda - F::one()) * previous)
            / (k + F::one());
        previous = current;
        current = next;
    }

    current
}

/// Computes the value of the Jacobi polynomial P_n^(α,β)(x).
///
/// Jacobi polynomials P_n^(α,β)(x) are solutions to the differential equation:
/// (1-x²) d²y/dx² + [β-α-(α+β+2)x] dy/dx + n(n+α+β+1)y = 0
///
/// They are orthogonal with respect to the weight w(x) = (1-x)^α (1+x)^β on [-1, 1].
///
/// # Arguments
///
/// * `n` - Degree of the polynomial (non-negative integer)
/// * `alpha` - First parameter (> -1)
/// * `beta` - Second parameter (> -1)
/// * `x` - Point at which to evaluate the polynomial
///
/// # Returns
///
/// * Value of P_n^(α,β)(x)
///
/// # Examples
///
/// ```
/// use scirs2_special::{jacobi, legendre};
///
/// // For α = β = 0, Jacobi polynomials become Legendre polynomials
/// let x = 0.5f64;
/// assert!((jacobi(2, 0.0f64, 0.0f64, x) - legendre(2, x)).abs() < 1e-10);
/// ```
#[allow(dead_code)]
pub fn jacobi<F: Float + FromPrimitive + Debug>(n: usize, alpha: F, beta: F, x: F) -> F {
    // Special cases
    if n == 0 {
        return F::one();
    }

    if n == 1 {
        // First order Jacobi polynomial: P_1^(α,β)(x) = (α+1) + ((α+β+2)/2) * (x-1)
        return (alpha + F::one())
            + ((alpha + beta + const_f64::<F>(2.0)) * (x - F::one())) / const_f64::<F>(2.0);
    }

    // α = β = 0: Legendre polynomials
    if alpha == F::zero() && beta == F::zero() {
        return legendre(n, x);
    }

    // Three-term recurrence relation (DLMF 18.9.1 and 18.9.2), with s = 2k + α + β:
    // 2k (k+α+β) (s-2) P_k = (s-1) [s (s-2) x + α² - β²] P_{k-1} - 2 (k+α-1) (k+β-1) s P_{k-2}
    let one = F::one();
    let two = const_f64::<F>(2.0);
    let mut previous = one; // P₀^(α,β)(x)
    let mut current = alpha + one + (alpha + beta + two) * (x - one) / two; // P₁^(α,β)(x)
    for k in 2..=n {
        let k = F::from(k).expect("Failed to convert to float");
        let s = k + k + alpha + beta;
        let middle = (s - one) * (s * (s - two) * x + (alpha - beta) * (alpha + beta));
        let last = two * (k + alpha - one) * (k + beta - one) * s;
        let next =
            (middle * current - last * previous) / (two * k * (k + alpha + beta) * (s - two));
        previous = current;
        current = next;
    }

    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_legendre() {
        // Test first few Legendre polynomials
        // P₀(x) = 1
        assert_relative_eq!(legendre(0, 0.5), 1.0, epsilon = 1e-10);

        // P₁(x) = x
        assert_relative_eq!(legendre(1, 0.5), 0.5, epsilon = 1e-10);

        // P₂(x) = (3x² - 1)/2
        assert_relative_eq!(
            legendre(2, 0.5),
            (3.0 * 0.5 * 0.5 - 1.0) / 2.0,
            epsilon = 1e-10
        );

        // P₃(x) = (5x³ - 3x)/2
        assert_relative_eq!(
            legendre(3, 0.5),
            (5.0 * 0.5 * 0.5 * 0.5 - 3.0 * 0.5) / 2.0,
            epsilon = 1e-10
        );

        // P₄(x) = (35x⁴ - 30x² + 3)/8
        let p4 = (35.0 * 0.5 * 0.5 * 0.5 * 0.5 - 30.0 * 0.5 * 0.5 + 3.0) / 8.0;
        assert_relative_eq!(legendre(4, 0.5), p4, epsilon = 1e-10);
    }

    #[test]
    fn test_legendre_assoc() {
        // Test special cases
        // P₀⁰(x) = 1
        assert_relative_eq!(legendre_assoc(0, 0, 0.5), 1.0, epsilon = 1e-10);

        // P₁⁰(x) = x
        assert_relative_eq!(legendre_assoc(1, 0, 0.5), 0.5, epsilon = 1e-10);

        // P₁¹(x) = -√(1-x²)
        assert_relative_eq!(
            legendre_assoc(1, 1, 0.5),
            -(1.0 - 0.5 * 0.5).sqrt(),
            epsilon = 1e-10
        );

        // P₂¹(x) = -3x√(1-x²)
        assert_relative_eq!(
            legendre_assoc(2, 1, 0.5),
            -3.0 * 0.5 * (1.0 - 0.5 * 0.5).sqrt(),
            epsilon = 1e-10
        );

        // P₂²(x) = 3(1-x²)
        assert_relative_eq!(
            legendre_assoc(2, 2, 0.5),
            3.0 * (1.0 - 0.5 * 0.5),
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_laguerre() {
        // Test first few Laguerre polynomials
        // L₀(x) = 1
        assert_relative_eq!(laguerre(0, 0.5), 1.0, epsilon = 1e-10);

        // L₁(x) = 1 - x
        assert_relative_eq!(laguerre(1, 0.5), 0.5, epsilon = 1e-10);

        // L₂(x) = 1 - 2x + x²/2
        assert_relative_eq!(
            laguerre(2, 0.5),
            1.0 - 2.0 * 0.5 + 0.5 * 0.5 / 2.0,
            epsilon = 1e-10
        );

        // L₃(x) = 1 - 3x + 3x²/2 - x³/6
        let l3 = 1.0 - 3.0 * 0.5 + 3.0 * 0.5 * 0.5 / 2.0 - 0.5 * 0.5 * 0.5 / 6.0;
        assert_relative_eq!(laguerre(3, 0.5), l3, epsilon = 1e-10);
    }

    #[test]
    fn test_laguerre_generalized() {
        // Test special cases
        // L₀⁽⁰⁾(x) = L₀(x) = 1
        assert_relative_eq!(
            laguerre_generalized(0, 0.0, 0.5),
            laguerre(0, 0.5),
            epsilon = 1e-10
        );

        // L₁⁽⁰⁾(x) = L₁(x) = 1 - x
        assert_relative_eq!(
            laguerre_generalized(1, 0.0, 0.5),
            laguerre(1, 0.5),
            epsilon = 1e-10
        );

        // L₁⁽¹⁾(x) = 2 - x
        assert_relative_eq!(
            laguerre_generalized(1, 1.0, 0.5),
            2.0 - 0.5,
            epsilon = 1e-10
        );

        // L₂⁽¹⁾(x) = 3 - 3x + x²/2
        let l2_1 = 3.0 - 3.0 * 0.5 + 0.5 * 0.5 / 2.0;
        assert_relative_eq!(laguerre_generalized(2, 1.0, 0.5), l2_1, epsilon = 1e-10);
    }

    #[test]
    fn test_hermite() {
        // Test first few Hermite polynomials
        // H₀(x) = 1
        assert_relative_eq!(hermite(0, 0.5), 1.0, epsilon = 1e-10);

        // H₁(x) = 2x
        assert_relative_eq!(hermite(1, 0.5), 1.0, epsilon = 1e-10);

        // H₂(x) = 4x² - 2 = 4(0.5)² - 2 = 1 - 2 = -1
        assert_relative_eq!(hermite(2, 0.5), -1.0, epsilon = 1e-10);

        // H₃(x) = 8x³ - 12x
        assert_relative_eq!(
            hermite(3, 0.5),
            8.0 * 0.5 * 0.5 * 0.5 - 12.0 * 0.5,
            epsilon = 1e-10
        );

        // H₄(x) = 16x⁴ - 48x² + 12
        let h4 = 16.0 * 0.5 * 0.5 * 0.5 * 0.5 - 48.0 * 0.5 * 0.5 + 12.0;
        assert_relative_eq!(hermite(4, 0.5), h4, epsilon = 1e-10);
    }

    #[test]
    fn test_hermite_prob() {
        // Test first few probabilist's Hermite polynomials
        // He₀(x) = 1
        assert_relative_eq!(hermite_prob(0, 0.5), 1.0, epsilon = 1e-10);

        // He₁(x) = x
        assert_relative_eq!(hermite_prob(1, 0.5), 0.5, epsilon = 1e-10);

        // He₂(x) = x² - 1
        assert_relative_eq!(hermite_prob(2, 0.5), 0.5 * 0.5 - 1.0, epsilon = 1e-10);

        // He₃(x) = x³ - 3x
        assert_relative_eq!(
            hermite_prob(3, 0.5),
            0.5 * 0.5 * 0.5 - 3.0 * 0.5,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_chebyshev() {
        // Test first few Chebyshev polynomials of the first kind
        // T₀(x) = 1
        assert_relative_eq!(chebyshev(0, 0.5, true), 1.0, epsilon = 1e-10);

        // T₁(x) = x
        assert_relative_eq!(chebyshev(1, 0.5, true), 0.5, epsilon = 1e-10);

        // T₂(x) = 2x² - 1
        assert_relative_eq!(
            chebyshev(2, 0.5, true),
            2.0 * 0.5 * 0.5 - 1.0,
            epsilon = 1e-10
        );

        // T₃(x) = 4x³ - 3x
        assert_relative_eq!(
            chebyshev(3, 0.5, true),
            4.0 * 0.5 * 0.5 * 0.5 - 3.0 * 0.5,
            epsilon = 1e-10
        );

        // Test first few Chebyshev polynomials of the second kind
        // U₀(x) = 1
        assert_relative_eq!(chebyshev(0, 0.5, false), 1.0, epsilon = 1e-10);

        // U₁(x) = 2x
        assert_relative_eq!(chebyshev(1, 0.5, false), 1.0, epsilon = 1e-10);

        // U₂(x) = 4x² - 1
        assert_relative_eq!(
            chebyshev(2, 0.5, false),
            4.0 * 0.5 * 0.5 - 1.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_gegenbauer() {
        // Test special cases
        // C₀⁽λ⁾(x) = 1
        assert_relative_eq!(gegenbauer(0, 1.0, 0.5), 1.0, epsilon = 1e-10);

        // C₁⁽λ⁾(x) = 2λx
        assert_relative_eq!(gegenbauer(1, 1.0, 0.5), 1.0, epsilon = 1e-10);

        // C₂⁽¹⁾(x) = U₂(x) = 4x² - 1, zero at x = 1/2
        assert_relative_eq!(gegenbauer(2, 1.0, 0.5), 0.0, epsilon = 1e-14);

        // For λ = 1/2, Gegenbauer polynomials are the Legendre polynomials
        assert_relative_eq!(gegenbauer(2, 0.5, 0.5), legendre(2, 0.5), epsilon = 1e-14);
    }

    #[test]
    fn test_jacobi() {
        // Test special cases
        // For α = β = 0, Jacobi polynomials become Legendre polynomials
        assert_relative_eq!(jacobi(2, 0.0, 0.0, 0.5), legendre(2, 0.5), epsilon = 1e-10);

        // For α = β = -1/2, Jacobi polynomials are related to Chebyshev polynomials
        // P₂⁽⁻¹/²,⁻¹/²⁾(x) = P₂⁽⁻¹/²,⁻¹/²⁾(1) T₂(x) = 3/8 T₂(x)
        assert_relative_eq!(
            jacobi(2, -0.5, -0.5, 0.5),
            0.375 * chebyshev(2, 0.5, true),
            epsilon = 1e-14
        );

        // For α = β, Jacobi polynomials become Gegenbauer polynomials
        // P₂⁽¹,¹⁾(x) = (2)₂/(3)₂ C₂⁽³/²⁾(x)
        let factor = (2.0 * 3.0) / (3.0 * 4.0);
        assert_relative_eq!(
            jacobi(2, 1.0, 1.0, 0.5),
            factor * gegenbauer(2, 1.5, 0.5),
            epsilon = 1e-8
        );
    }
}
