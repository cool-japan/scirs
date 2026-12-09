//! Utility functions for gamma function computation

use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::digamma::digamma;

/// Polygamma function - the nth derivative of the digamma function.
///
/// This function computes the polygamma function ψ^(n)(x), which is defined as:
///
/// ```text
/// ψ^(n)(x) = d^(n+1)/dx^(n+1) ln Γ(x) = d^n/dx^n ψ(x)
/// ```
///
/// where ψ(x) = digamma(x) is the digamma function (ψ^(0)(x)).
///
/// **Mathematical Properties**:
///
/// 1. **Special cases**:
///    - ψ^(0)(x) = digamma(x)
///    - ψ^(1)(x) = trigamma(x) = Σ[k=0..∞] 1/(x+k)²
///    - ψ^(2)(x) = tetragamma(x) = -2 Σ[k=0..∞] 1/(x+k)³
///
/// 2. **Hurwitz zeta form** (used for the evaluation, n ≥ 1):
///    ψ^(n)(x) = (-1)^(n+1) n! ζ(n+1, x)
///
/// 3. **Recurrence relation**: ψ^(n)(x+1) = ψ^(n)(x) + (-1)^n n!/x^(n+1)
///
/// 4. **Asymptotic behavior**: For large x, ψ^(n)(x) ~ (-1)^(n+1) (n-1)!/x^n
///
/// **Physical Applications**:
/// - Statistical mechanics (correlation functions)
/// - Quantum field theory (loop calculations)
/// - Number theory (special values of zeta functions)
///
/// # Arguments
///
/// * `n` - Order of the derivative (non-negative integer)
/// * `x` - Input value (any real x that is not a pole)
///
/// # Returns
///
/// * ψ^(n)(x) Polygamma function value.  For n ≥ 1 the poles x = 0, -1,
///   -2, ... give ±∞ (the sign of (-1)^(n+1)), as in SciPy.  NaN for NaN.
///
/// # Accuracy
///
/// For 1 ≤ n ≤ 170 the result is (-1)^(n+1) n! ζ(n+1, x) with the crate's
/// double-precision Hurwitz zeta: relative error ≤ 1e-13 for x > 0 (tested
/// against mpmath).  For non-integer x < 0 and n ≤ 170 the reflection
/// formula ψ^(n)(x) = (-1)^n ψ^(n)(1-x) - π^(n+1) (d^n/du^n cot u)(πx) is
/// used (tested at relative error ≤ 1e-13; close to the real zeros of the
/// even-order functions on the negative axis the two terms cancel and only
/// an absolute accuracy of about 1e-16 · |ψ^(n)(1-x)| remains).  Where n!
/// or ζ(n+1, x) leave the double range (n > 170, or x^(-n-1) < 1e-260) the
/// value is assembled from the scaled Hurwitz kernel R = ζ(n+1, x) x^n
/// (x ≥ 1) as n! x^(-n) R with the exponent ln n! − n ln x + ln R in
/// double-double arithmetic: relative error ≤ 1e-13 wherever the result is
/// representable, for x up to f64::MAX and n up to several hundred (tested
/// against mpmath up to n = 500, x = 1.7e308), in bounded time.
/// For n > 170 and x < 0 the true value exceeds the double range (±∞ is
/// returned) except at half-integers for even n.
///
/// # Examples
///
/// ```
/// use scirs2_special::gamma::polygamma;
///
/// // ψ^(0)(1) = digamma(1) = -γ ≈ -0.5772156649
/// let psi0_1 = polygamma(0, 1.0f64);
/// assert!((psi0_1 + 0.5772156649015329).abs() < 1e-15);
///
/// // ψ^(1)(1) = trigamma(1) = π²/6 = 1.6449340668482264...
/// let psi1_1 = polygamma(1, 1.0f64);
/// assert!((psi1_1 - 1.6449340668482264).abs() < 4e-16);
///
/// // ψ^(1)(1000) = 1.0005001666666333...e-3 (asymptotically 1/x + 1/(2x²))
/// let psi1_big = polygamma(1, 1000.0f64);
/// assert!((psi1_big - 1.0005001666666333e-3).abs() < 1e-15 * psi1_big);
/// ```
pub fn polygamma<
    F: Float
        + FromPrimitive
        + std::fmt::Debug
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign,
>(
    n: u32,
    x: F,
) -> F {
    if x.is_nan() {
        return F::nan();
    }
    if n == 0 {
        return digamma(x);
    }
    let x64 = match x.to_f64() {
        Some(v) => v,
        None => return F::nan(),
    };
    F::from_f64(polygamma_f64(n, x64)).unwrap_or_else(F::nan)
}

/// ψ^(n)(x) for n ≥ 1 in double precision.
fn polygamma_f64(n: u32, x: f64) -> f64 {
    let s = f64::from(n) + 1.0;
    // (-1)^(n+1)
    let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    if x < 0.0 && x != x.floor() && n <= 170 {
        // reflection: ψ^(n)(x) = (−1)^n ψ^(n)(1 − x) − π^(n+1) P_n(cot πx),
        // with d^n/du^n cot u = P_n(cot u); avoids the cancellation of the
        // shift ζ(s, x) = Σ (x+k)^(−s) + ζ(s, x+m) between the poles
        // (catastrophic for large n, e.g. ψ^(150)(−1.5))
        let reflected = polygamma_f64(n, 1.0 - x);
        let parity = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let c = super::real_kernels::cotpi(x);
        let pi_pow = std::f64::consts::PI.powi(n as i32 + 1)
            * (1.0 + (f64::from(n) + 1.0) * 3.898_171_832_519_37e-17);
        // P_n = n! Q_n; the product only overflows where ψ^(n)(x) does
        return parity * reflected - pi_pow * (factorial_f(n) * cot_derivative_poly_scaled(n, c));
    }
    if x < 0.0 && n > 170 {
        if x == x.floor() {
            return sign * f64::INFINITY;
        }
        // |x + k| < 1 for some k, so |ψ^(n)(x)| ≥ n! > f64::MAX unless the
        // two nearest pole terms cancel (x half-integer, n even), where the
        // reflection formula reduces to ψ^(n)(x) = ψ^(n)(1 − x) (cot πx = 0)
        let d = x - x.round();
        if d.abs() == 0.5 && n.is_multiple_of(2) {
            return polygamma_f64(n, 1.0 - x);
        }
        // dominant term (−1)^(n+1) n! / d^(n+1)
        let d_sign = if d < 0.0 && n.is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        return sign * d_sign * f64::INFINITY;
    }
    let scaled = x > 0.0 && x.is_finite() && (n > 170 || s * x.ln() > 600.0);
    if !scaled {
        return match crate::zeta::hurwitz_f64(s, x) {
            Ok(z) => sign * factorial_f(n) * z,
            Err(_) => f64::NAN,
        };
    }
    // n! ζ(n+1, x) through the scaled Hurwitz kernel: ζ(s, x) = x^(1−s) R
    // (x ≥ 1) or x^(−s) R (x < 1), R of moderate size; the factor
    // n! x^(−n) (resp. x^(−n−1)) is applied with a double-double exponent,
    // so nothing under- or overflows unless the result does.
    let r = crate::zeta::hurwitz_em_scaled(s, f64::from(n), x, false);
    let p = if x >= 1.0 { f64::from(n) } else { s };
    sign * super::real_kernels::factorial_pow_scaled(n, x, p, r)
}

/// Q_n(c) = P_n(c)/n!, where d^n/du^n cot u = P_n(cot u): Q_0(c) = c,
/// Q_{k+1}(c) = −(1 + c²) Q_k'(c)/(k + 1).  The scaling keeps the
/// coefficients below ~(4/π)^n.  P_n has only powers of the parity of
/// n + 1, all with the same sign, so the evaluation does not cancel.
fn cot_derivative_poly_scaled(n: u32, c: f64) -> f64 {
    // coefficients of c^0 .. c^(k+1)
    let mut coeffs = vec![0.0_f64, 1.0];
    for k in 0..n {
        let deg = coeffs.len() - 1;
        let mut next = vec![0.0_f64; deg + 2];
        let inv = 1.0 / (f64::from(k) + 1.0);
        for (j, &a) in coeffs.iter().enumerate().skip(1) {
            // a c^j → derivative j a c^(j−1); times −(1 + c²)/(k+1)
            let d = j as f64 * a * inv;
            next[j - 1] -= d;
            next[j + 1] -= d;
        }
        coeffs = next;
    }
    coeffs.iter().rev().fold(0.0, |acc, &a| acc * c + a)
}

/// Helper function to compute factorial as f64
#[allow(dead_code)]
fn factorial_f(n: u32) -> f64 {
    match n {
        0 | 1 => 1.0,
        2 => 2.0,
        3 => 6.0,
        4 => 24.0,
        5 => 120.0,
        6 => 720.0,
        7 => 5040.0,
        8 => 40320.0,
        9 => 362880.0,
        10 => 3628800.0,
        _ => {
            // For larger n, compute iteratively
            let mut result = 1.0f64;
            for i in 1..=n {
                result *= i as f64;
            }
            result
        }
    }
}
