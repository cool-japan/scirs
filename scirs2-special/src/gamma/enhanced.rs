//! Enhanced gamma function variants with error reporting
//!
//! These functions return `SpecialResult` and report the poles of Γ as
//! domain errors.  All values are computed by the same double-precision
//! kernels as [`crate::gamma()`], [`crate::gammaln`] and friends (see the
//! private `real_kernels` module for the algorithms and their measured
//! accuracy); there is no separate, less accurate code path here.

use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::real_kernels::{
    from_f64, gamma_f64, gamma_ratio_large, gammasgn_f64, lgamma_f64, rgamma_f64, to_f64,
};

/// Converts `x` to `f64`, failing for types that cannot be represented.
fn arg_f64<F: Float>(x: F, name: &str) -> SpecialResult<f64> {
    x.to_f64()
        .ok_or_else(|| SpecialError::ValueError(format!("Failed to convert {name} to f64")))
}

/// Is `x` a pole of Γ (0, −1, −2, ...)?
#[inline]
fn is_pole(x: f64) -> bool {
    x <= 0.0 && x == x.floor()
}

/// Gamma function Γ(x) with the poles reported as errors.
///
/// # Arguments
/// * `x` - Input value
///
/// # Returns
/// * `Ok(Γ(x))` (same value as [`crate::gamma()`]; `+∞` where Γ overflows,
///   `Γ(+0) = +∞`, `Γ(−0) = −∞`, NaN for NaN)
/// * `Err(DomainError)` at the negative integers
///
/// # Examples
/// ```
/// use scirs2_special::gamma::gamma_enhanced;
/// assert!((gamma_enhanced(5.0f64).expect("finite") - 24.0).abs() < 1e-14);
/// assert!(gamma_enhanced(-2.0f64).is_err());
/// ```
pub fn gamma_enhanced<F>(x: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let x = arg_f64(x, "x")?;
    if x < 0.0 && is_pole(x) {
        return Err(SpecialError::DomainError(format!(
            "Gamma function has a pole at x = {x}"
        )));
    }
    Ok(from_f64(gamma_f64(x)))
}

/// Log-gamma function ln Γ(x) for positive x.
///
/// # Returns
/// * `Ok(ln Γ(x))` for x > 0 (same value as [`crate::gammaln`]; NaN for NaN)
/// * `Err(DomainError)` for x ≤ 0 (use [`crate::gammaln`] or
///   [`lgamma_with_sign`] for negative arguments)
pub fn gammaln_enhanced<F>(x: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let x = arg_f64(x, "x")?;
    if x <= 0.0 {
        return Err(SpecialError::DomainError(
            "log-gamma requires positive argument".to_string(),
        ));
    }
    Ok(from_f64(lgamma_f64(x)))
}

/// Reciprocal gamma function 1/Γ(x).
///
/// The reciprocal gamma function is entire: it is exactly 0 at the poles of
/// Γ (0, −1, −2, ...; `−0` gives `−0`), tends to 0 for large x without
/// spurious underflow (subnormal results such as 1/Γ(172) ≈ 8.1e-310 are
/// returned, rounded once), returns 0 at ±∞ and NaN for NaN (SciPy 1.17
/// conventions).  Relative error below 4e-15 wherever the result is a normal
/// double (measured against mpmath).
///
/// # Examples
/// ```
/// use scirs2_special::gamma::rgamma;
/// assert_eq!(rgamma(-3.0f64).expect("entire"), 0.0);
/// assert!((rgamma(5.0f64).expect("entire") - 1.0 / 24.0).abs() < 1e-17);
/// ```
pub fn rgamma<F>(x: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let x = arg_f64(x, "x")?;
    Ok(from_f64(rgamma_f64(x)))
}

/// Logarithm of the absolute value of the gamma function together with its sign.
///
/// # Returns
/// * `Ok((ln|Γ(x)|, sign Γ(x)))` with sign ±1 (`+1` at `+0`, `−1` at `−0`)
/// * `Err(DomainError)` at the negative integers
pub fn lgamma_with_sign<F>(x: F) -> SpecialResult<(F, F)>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let x = arg_f64(x, "x")?;
    if x < 0.0 && is_pole(x) {
        return Err(SpecialError::DomainError(format!(
            "log-gamma undefined at pole x = {x}"
        )));
    }
    let sign = if x.is_nan() {
        f64::NAN
    } else {
        gammasgn_f64(x)
    };
    Ok((from_f64(lgamma_f64(x)), from_f64(sign)))
}

/// Gamma ratio Γ(a)/Γ(b).
///
/// Computed as a quotient of gamma values when both are finite normal
/// doubles, through Stirling's form with a double-double exponent when
/// a, b ≥ 10 (so e.g. Γ(1000.5)/Γ(1000) = 31.6267... is obtained without
/// overflow and without the |ln ratio|·ε error of exp(ln Γ(a) − ln Γ(b))),
/// splitting at 10 when only one positive argument is ≥ 10, and through
/// log-gamma values (relative error ~|ln ratio|·ε) only when a negative
/// argument makes a gamma value overflow.
///
/// # Returns
/// * `Ok(Γ(a)/Γ(b))`; 0 if b is a pole and a is not; `+∞`/`−∞` if a is a
///   pole and b is not
/// * `Err(DomainError)` if both are poles
pub fn gamma_ratio<F>(a: F, b: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let a = arg_f64(a, "a")?;
    let b = arg_f64(b, "b")?;
    if a.is_nan() || b.is_nan() {
        return Ok(F::nan());
    }

    // a − b a small non-negative or non-positive integer: finite product
    let diff = a - b;
    if diff.abs() < 10.0 && diff == diff.floor() {
        let n = diff.abs() as i32;
        let (start, invert) = if diff >= 0.0 { (b, false) } else { (a, true) };
        let mut prod = 1.0;
        for i in 0..n {
            prod *= start + f64::from(i);
        }
        return Ok(from_f64(if invert { 1.0 / prod } else { prod }));
    }

    match (is_pole(a), is_pole(b)) {
        (true, true) => {
            return Err(SpecialError::DomainError(format!(
                "Gamma ratio undefined: both a = {a} and b = {b} are poles"
            )))
        }
        (false, true) => return Ok(F::zero()),
        (true, false) => {
            return Ok(if gammasgn_f64(b) > 0.0 {
                F::infinity()
            } else {
                F::neg_infinity()
            })
        }
        (false, false) => {}
    }

    let ga = gamma_f64(a);
    let gb = gamma_f64(b);
    if ga.is_finite()
        && gb.is_finite()
        && ga.abs() >= f64::MIN_POSITIVE
        && gb.abs() >= f64::MIN_POSITIVE
    {
        return Ok(from_f64(ga / gb));
    }
    if a >= 10.0 && b >= 10.0 {
        return Ok(from_f64(gamma_ratio_large(a, b)));
    }
    // one argument in (0, 10): split at 10, Γ(10) = 9! = 362880
    if a >= 10.0 && b > 0.0 {
        return Ok(from_f64(gamma_ratio_large(a, 10.0) * (362_880.0 / gb)));
    }
    if b >= 10.0 && a > 0.0 {
        return Ok(from_f64((ga / 362_880.0) * gamma_ratio_large(10.0, b)));
    }
    let sign = gammasgn_f64(a) * gammasgn_f64(b);
    Ok(from_f64(sign * (lgamma_f64(a) - lgamma_f64(b)).exp()))
}

/// Pochhammer symbol (rising factorial) (a)_n = a (a+1) ... (a+n−1) = Γ(a+n)/Γ(a).
///
/// Direct product for integer 0 ≤ n ≤ 20, otherwise [`gamma_ratio`].
pub fn pochhammer_enhanced<F>(a: F, n: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + std::ops::AddAssign,
{
    let n_f64 = to_f64(n);

    // For integer n, use direct computation if small
    if n_f64.fract() == 0.0 && (0.0..=20.0).contains(&n_f64) {
        let n_int = n_f64 as usize;
        let mut result = F::one();
        for i in 0..n_int {
            result = result * (a + from_f64::<F>(i as f64));
        }
        return Ok(result);
    }

    // For general case, use gamma ratio
    gamma_ratio(a + n, a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_gamma_enhanced_integers() {
        // Gamma(n) = (n-1)! for positive integers
        assert_relative_eq!(
            gamma_enhanced(1.0).expect("test should succeed"),
            1.0,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gamma_enhanced(2.0).expect("test should succeed"),
            1.0,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gamma_enhanced(5.0).expect("test should succeed"),
            24.0,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gamma_enhanced(6.0).expect("test should succeed"),
            120.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_gamma_enhanced_half_integers() {
        // Gamma(0.5) = sqrt(pi)
        let sqrt_pi = std::f64::consts::PI.sqrt();
        assert_relative_eq!(
            gamma_enhanced(0.5).expect("test should succeed"),
            sqrt_pi,
            epsilon = 1e-10
        );

        // Gamma(1.5) = sqrt(pi)/2
        assert_relative_eq!(
            gamma_enhanced(1.5).expect("test should succeed"),
            sqrt_pi / 2.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_gamma_enhanced_negative() {
        // Gamma(-0.5) = -2*sqrt(pi)
        let result = gamma_enhanced(-0.5).expect("test should succeed");
        assert_relative_eq!(result, -2.0 * std::f64::consts::PI.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_gamma_at_pole() {
        // Should return error at negative integers
        assert!(gamma_enhanced(-1.0_f64).is_err());
        assert!(gamma_enhanced(-2.0_f64).is_err());
    }

    #[test]
    fn test_gamma_near_pole() {
        // Test values very close to poles
        let x = -1.0 + 1e-10_f64;
        let result = gamma_enhanced(x);
        assert!(result.is_ok());
        assert!(result.expect("test should succeed").is_finite());
    }

    #[test]
    fn test_gammaln_enhanced() {
        // ln(Gamma(5)) = ln(24)
        assert_relative_eq!(
            gammaln_enhanced(5.0).expect("test should succeed"),
            24.0_f64.ln(),
            epsilon = 1e-10
        );

        // ln(Gamma(0.5)) = ln(sqrt(pi))
        assert_relative_eq!(
            gammaln_enhanced(0.5).expect("test should succeed"),
            std::f64::consts::PI.sqrt().ln(),
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_rgamma() {
        // 1/Gamma(5) = 1/24
        assert_relative_eq!(
            rgamma(5.0).expect("test should succeed"),
            1.0 / 24.0,
            epsilon = 1e-10
        );

        // At poles, 1/Gamma = 0
        assert_relative_eq!(
            rgamma(-1.0).expect("test should succeed"),
            0.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_gamma_ratio() {
        // Gamma(5)/Gamma(3) = 4! / 2! = 12
        assert_relative_eq!(
            gamma_ratio(5.0, 3.0).expect("test should succeed"),
            12.0,
            epsilon = 1e-10
        );

        // Gamma(3)/Gamma(5) = 2! / 4! = 1/12
        assert_relative_eq!(
            gamma_ratio(3.0, 5.0).expect("test should succeed"),
            1.0 / 12.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_pochhammer_enhanced() {
        // (1)_4 = 1*2*3*4 = 24
        assert_relative_eq!(
            pochhammer_enhanced(1.0, 4.0).expect("test should succeed"),
            24.0,
            epsilon = 1e-10
        );

        // (3)_2 = 3*4 = 12
        assert_relative_eq!(
            pochhammer_enhanced(3.0, 2.0).expect("test should succeed"),
            12.0,
            epsilon = 1e-10
        );
    }
}
