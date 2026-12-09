//! Complex number support for gamma functions

use super::beta::beta;
use super::core::{gamma, gammaln};
use super::digamma::digamma;

use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

/// B_2k / (2k (2k − 1)), k = 1..8: Stirling series of log Γ.
const STIRLING_SERIES: [f64; 8] = [
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360_360.0,
    1.0 / 156.0,
    -3617.0 / 122_400.0,
];

/// B_2k / (2k), k = 1..8: asymptotic series of ψ.
const DIGAMMA_ASYMPTOTIC: [f64; 8] = [
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32760.0,
    1.0 / 12.0,
    -3617.0 / 8160.0,
];

/// |z| from which Stirling's series (8 terms, first omitted term < 2e-18) is
/// used for log Γ.
const STIRLING_RADIUS: f64 = 10.0;
/// Re z from which the asymptotic series (8 terms) is used for ψ.
const DIGAMMA_ASYMPTOTIC_RE: f64 = 10.0;

/// Is z a pole of Γ (0, −1, −2, ... on the real axis)?
fn is_pole(z: Complex64) -> bool {
    z.im == 0.0 && z.re <= 0.0 && z.re == z.re.floor()
}

/// Complex gamma function
///
/// Implements the complex gamma function Γ(z) for z ∈ ℂ.  On the real axis
/// the real kernel of [`crate::gamma()`] is used; elsewhere Γ(z) =
/// exp(loggamma(z)) with [`loggamma_complex`], so large arguments such as
/// Γ(150.3 + i) ≈ 1.7e261 do not overflow in intermediate steps.
///
/// # Arguments
///
/// * `z` - Complex input value
///
/// # Returns
///
/// * Complex gamma function value Γ(z)
///
/// # Examples
///
/// ```
/// use scirs2_special::gamma_complex;
/// use scirs2_core::numeric::Complex64;
///
/// let z = Complex64::new(1.0, 0.0);
/// let result = gamma_complex(z);
/// assert!((result.re - 1.0).abs() < 1e-10);
/// assert!(result.im.abs() < 1e-10);
/// ```
pub fn gamma_complex(z: Complex64) -> Complex64 {
    if z.re.is_nan() || z.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if is_pole(z) {
        return Complex64::new(f64::INFINITY, f64::NAN);
    }
    if z.im == 0.0 {
        return Complex64::new(gamma(z.re), 0.0);
    }
    loggamma_complex(z).exp()
}

/// Complex log gamma function with careful branch cut handling
///
/// Implements the principal branch of log Γ(z) (as SciPy `loggamma` and
/// mpmath `loggamma`): analytic on ℂ minus the non-positive real axis, with
/// Im log Γ(x + 0i) = −π⌈−x⌉ for negative non-integer x (the limit from the
/// upper half plane).
///
/// Algorithm: Stirling's series (8 terms) for |z| ≥ 10 after the upward
/// recurrence log Γ(z) = log Γ(z + n) − Σ log(z + k) for Re z ≥ 1/2; for
/// Re z < 1/2 the reflection formula log Γ(z) = ln π − L(z) − log Γ(1 − z)
/// with the branch-continuous L(z) = −iπz + ln(i/2) + log(1 − e^{2πiz})
/// (Im z ≥ 0; conjugate symmetry below the axis), the exponential evaluated
/// with an exactly reduced real part.  On the real axis the real part is the
/// real `gammaln`.
///
/// # Arguments
///
/// * `z` - Complex input value
///
/// # Returns
///
/// * Complex log gamma function value log(Γ(z))
///
/// # Examples
///
/// ```
/// use scirs2_special::loggamma_complex;
/// use scirs2_core::numeric::Complex64;
///
/// let z = Complex64::new(2.0, 0.0);
/// let result = loggamma_complex(z);
/// assert!((result.re - 0.0).abs() < 1e-10); // log(Γ(2)) = log(1) = 0
/// assert!(result.im.abs() < 1e-10);
/// ```
pub fn loggamma_complex(z: Complex64) -> Complex64 {
    if z.re.is_nan() || z.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if is_pole(z) {
        return Complex64::new(f64::INFINITY, 0.0);
    }
    if z.im == 0.0 {
        // principal branch on the real axis (limit from above)
        let im = if z.re > 0.0 {
            0.0
        } else {
            -PI * (-z.re).ceil()
        };
        return Complex64::new(gammaln(z.re), im);
    }
    if z.im < 0.0 {
        return loggamma_upper(z.conj()).conj();
    }
    loggamma_upper(z)
}

/// Principal log Γ(z) for Im z > 0.
fn loggamma_upper(z: Complex64) -> Complex64 {
    if z.re < 0.5 {
        // log Γ(z) = ln π − L(z) − log Γ(1 − z), 1 − z in the lower half
        // plane with Re > 1/2 (no further reflection)
        let w = Complex64::new(1.0, 0.0) - z;
        let lg_w = loggamma_right(w.conj()).conj();
        return Complex64::new(PI.ln(), 0.0) - log_sin_pi_upper(z) - lg_w;
    }
    loggamma_right(z)
}

/// Principal log Γ(z) for Re z ≥ 1/2: upward recurrence, then Stirling.
fn loggamma_right(z: Complex64) -> Complex64 {
    // log Π (z + k) with Re(z + k) > 0: the principal logs add up to the
    // principal branch; the moduli are multiplied (one rounding per factor,
    // one logarithm) and the arguments summed
    let mut modulus = 1.0;
    let mut arg = 0.0;
    let mut w = z;
    while w.norm() < STIRLING_RADIUS {
        modulus *= w.norm();
        arg += w.im.atan2(w.re);
        w += Complex64::new(1.0, 0.0);
    }
    loggamma_stirling(w) - Complex64::new(modulus.ln(), arg)
}

/// Stirling's series for log Γ(z), |z| ≥ 10, Re z > 0.
fn loggamma_stirling(z: Complex64) -> Complex64 {
    let inv = Complex64::new(1.0, 0.0) / z;
    let inv2 = inv * inv;
    let mut acc = Complex64::new(0.0, 0.0);
    for &c in STIRLING_SERIES.iter().rev() {
        acc = acc * inv2 + Complex64::new(c, 0.0);
    }
    let half_ln_2pi = 0.918_938_533_204_672_8;
    (z - Complex64::new(0.5, 0.0)) * z.ln() - z + Complex64::new(half_ln_2pi, 0.0) + acc * inv
}

/// e^{2πi z} − 1 for Im z ≥ 0, with the real part of z reduced exactly
/// (period 1) and the cancellation near the integers avoided.
fn expm1_2pi_i(z: Complex64) -> Complex64 {
    let r = z.re - z.re.round(); // exact, in [−1/2, 1/2]
    let a = -2.0 * PI * z.im; // real part of u = 2πi(r + i y)
    let b = 2.0 * PI * r; // imaginary part of u
    let half = (0.5 * b).sin();
    let re = a.exp_m1() * b.cos() - 2.0 * half * half;
    let im = a.exp() * b.sin();
    Complex64::new(re, im)
}

/// A branch of log sin(πz) that is analytic on Im z ≥ 0 (z not an integer):
/// L(z) = −iπz + ln(i/2) + log(1 − e^{2πiz}).
fn log_sin_pi_upper(z: Complex64) -> Complex64 {
    let q = -expm1_2pi_i(z); // 1 − e^{2πiz}, Re q ≥ 0
    Complex64::new(PI * z.im - std::f64::consts::LN_2, -PI * z.re + 0.5 * PI) + q.ln()
}

/// cot(πz) for Im z ≥ 0 (z not an integer): i (e^{2πiz} + 1)/(e^{2πiz} − 1).
fn cot_pi_upper(z: Complex64) -> Complex64 {
    let em1 = expm1_2pi_i(z);
    let num = em1 + Complex64::new(2.0, 0.0);
    Complex64::new(0.0, 1.0) * num / em1
}

/// Complex digamma (psi) function
///
/// Implements the complex digamma function ψ(z) = d/dz log(Γ(z)) for z ∈ ℂ.
///
/// # Arguments
///
/// * `z` - Complex input value
///
/// # Returns
///
/// * Complex digamma function value ψ(z)
///
/// # Examples
///
/// ```
/// use scirs2_special::digamma_complex;
/// use scirs2_core::numeric::Complex64;
///
/// let z = Complex64::new(1.0, 0.0);
/// let result = digamma_complex(z);
/// // ψ(1) = -γ (Euler-Mascheroni constant)
/// assert!((result.re + 0.5772156649015329).abs() < 1e-10);
/// assert!(result.im.abs() < 1e-10);
/// ```
pub fn digamma_complex(z: Complex64) -> Complex64 {
    if z.re.is_nan() || z.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    // On the real axis use the real digamma (including its pole conventions)
    if z.im == 0.0 {
        return Complex64::new(digamma(z.re), 0.0);
    }
    if z.im < 0.0 {
        return digamma_upper(z.conj()).conj();
    }
    digamma_upper(z)
}

/// ψ(z) for Im z > 0.
fn digamma_upper(z: Complex64) -> Complex64 {
    if z.re < 0.5 {
        // ψ(z) = ψ(1 − z) − π cot(πz)
        let w = Complex64::new(1.0, 0.0) - z;
        let psi_w = digamma_right(w.conj()).conj();
        return psi_w - cot_pi_upper(z) * PI;
    }
    digamma_right(z)
}

/// ψ(z) for Re z ≥ 1/2: upward recurrence, then the asymptotic series.
fn digamma_right(z: Complex64) -> Complex64 {
    let mut shift = Complex64::new(0.0, 0.0);
    let mut w = z;
    while w.re < DIGAMMA_ASYMPTOTIC_RE {
        shift += Complex64::new(1.0, 0.0) / w;
        w += Complex64::new(1.0, 0.0);
    }
    let inv = Complex64::new(1.0, 0.0) / w;
    let inv2 = inv * inv;
    let mut acc = Complex64::new(0.0, 0.0);
    for &c in DIGAMMA_ASYMPTOTIC.iter().rev() {
        acc = acc * inv2 + Complex64::new(c, 0.0);
    }
    w.ln() - inv * 0.5 - acc * inv2 - shift
}

/// Complex beta function
///
/// Implements the complex beta function B(a,b) = Γ(a)Γ(b)/Γ(a+b) for a,b ∈ ℂ.
///
/// # Arguments
///
/// * `a` - First complex parameter
/// * `b` - Second complex parameter
///
/// # Returns
///
/// * Complex beta function value B(a,b)
///
/// # Examples
///
/// ```
/// use scirs2_special::beta_complex;
/// use scirs2_core::numeric::Complex64;
///
/// let a = Complex64::new(2.0, 0.0);
/// let b = Complex64::new(3.0, 0.0);
/// let result = beta_complex(a, b);
/// assert!((result.re - 1.0/12.0).abs() < 1e-10);
/// assert!(result.im.abs() < 1e-10);
/// ```
pub fn beta_complex(a: Complex64, b: Complex64) -> Complex64 {
    // For real values, use the real beta function for accuracy
    if a.im == 0.0 && b.im == 0.0 && a.re > 0.0 && b.re > 0.0 {
        let real_result = beta(a.re, b.re);
        return Complex64::new(real_result, 0.0);
    }

    // Use the logarithmic form for better numerical stability
    let log_beta = loggamma_complex(a) + loggamma_complex(b) - loggamma_complex(a + b);
    log_beta.exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_complex_gamma_real_values() {
        // Test real values match real gamma function
        let test_values = [1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 1.5, 2.5];

        for &x in &test_values {
            let z = Complex64::new(x, 0.0);
            let complex_result = gamma_complex(z);
            let real_result = gamma(x);

            assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
            assert!(complex_result.im.abs() < 1e-12);
        }
    }

    #[test]
    fn test_complex_gamma_properties() {
        // Test recurrence relation: Γ(z+1) = z * Γ(z)
        let test_values = [
            Complex64::new(1.5, 0.5),
            Complex64::new(2.0, 1.0),
            Complex64::new(0.5, -0.5),
        ];

        for &z in &test_values {
            let gamma_z = gamma_complex(z);
            let gamma_z_plus_1 = gamma_complex(z + Complex64::new(1.0, 0.0));
            let expected = z * gamma_z;

            assert_relative_eq!(gamma_z_plus_1.re, expected.re, epsilon = 1e-10);
            assert_relative_eq!(gamma_z_plus_1.im, expected.im, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_complex_loggamma_real_values() {
        // Test real values match real loggamma function
        let test_values = [1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 1.5, 2.5];

        for &x in &test_values {
            let z = Complex64::new(x, 0.0);
            let complex_result = loggamma_complex(z);
            let real_result = gammaln(x);

            assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
            assert!(complex_result.im.abs() < 1e-12);
        }
    }

    #[test]
    fn test_complex_digamma_real_values() {
        // Test real values match real digamma function
        let test_values = [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5];

        for &x in &test_values {
            let z = Complex64::new(x, 0.0);
            let complex_result = digamma_complex(z);
            let real_result = digamma(x);

            assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-8);
            assert!(complex_result.im.abs() < 1e-10);
        }
    }

    #[test]
    fn test_complex_beta_real_values() {
        // Test real values match real beta function
        let test_pairs = [(1.0, 1.0), (2.0, 3.0), (0.5, 0.5), (1.5, 2.5)];

        for &(a, b) in &test_pairs {
            let za = Complex64::new(a, 0.0);
            let zb = Complex64::new(b, 0.0);
            let complex_result = beta_complex(za, zb);
            let real_result = beta(a, b);

            assert_relative_eq!(complex_result.re, real_result, epsilon = 1e-10);
            assert!(complex_result.im.abs() < 1e-12);
        }
    }
}
