//! Digamma function (Psi function) implementations

use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::validation::check_finite;
use std::fmt::{Debug, Display};

use super::real_kernels::{digamma_f64, from_f64, to_f64};

/// Digamma function (Psi function) with comprehensive mathematical foundation and enhanced numerical stability.
///
/// ## Mathematical Theory
///
/// The **digamma function** ψ(z), also denoted as Ψ(z) or ψ₀(z), is the logarithmic derivative
/// of the gamma function and the first member of the **polygamma function** family. It plays a
/// fundamental role in analytic number theory, mathematical physics, and special function theory.
///
/// ### Primary Definition
///
/// **Logarithmic Derivative**:
/// ```text
/// ψ(z) = d/dz ln Γ(z) = Γ'(z)/Γ(z)
/// ```
///
/// ## Algorithm and accuracy
///
/// Computed in double precision and rounded to `F`: a 42-term Taylor series
/// about the positive root x₀ = 1.46163214496836234... (x₀ stored as hi + lo,
/// so ψ keeps its relative accuracy even at the root) on [1, 2], the
/// recurrence ψ(x + 1) = ψ(x) + 1/x to reach [1, 2], the asymptotic series
/// ln x − 1/(2x) − Σ B₂ₖ/(2k x²ᵏ) for x ≥ 10, and the reflection formula
/// ψ(x) = ψ(1 − x) − π cot(πx) with an exactly reduced cotangent for x < 0.
/// Measured against mpmath: relative error below 1e-15 for x > 0; for x < 0
/// the two reflection terms are subtracted, so next to the negative zeros of
/// ψ only an absolute accuracy of about 1e-16 · |π cot πx| is meaningful.
///
/// # Arguments
///
/// * `x` - Input value of type F (generic floating-point type)
///
/// # Returns
///
/// * Value of ψ(x) as type F
/// * `−∞` at `x = +0`, `+∞` at `x = −0` and at the negative integers
///   (documented convention of this crate; SciPy returns NaN there)
/// * `+∞` at `+∞`; NaN at `−∞` and for NaN
///
/// # Examples
///
/// ```
/// use scirs2_special::digamma;
///
/// // Standard cases
/// assert!((digamma(1.0f64) + 0.5772156649015329).abs() < 1e-15);  // -γ (Euler-Mascheroni)
/// assert!((digamma(2.0f64) - (1.0 - 0.5772156649015329)).abs() < 1e-15);  // 1 - γ
/// // relative accuracy at the root x₀ = 1.4616321449683622 (the double)
/// let r = digamma(1.461_632_144_968_362_2f64);
/// assert!((r + 9.241_265_521_729_427e-17).abs() < 1e-31);
/// ```
pub fn digamma<
    F: Float
        + FromPrimitive
        + Debug
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign,
>(
    x: F,
) -> F {
    from_f64(digamma_f64(to_f64(x)))
}

/// Digamma function with full error handling and validation.
///
/// This is the safe version of the digamma function that returns a Result type
/// with comprehensive error handling and validation.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `Ok(digamma(x))` if computation is successful
/// * `Err(SpecialError)` if there's a domain error or computation failure
///
/// # Examples
///
/// ```
/// use scirs2_special::digamma_safe;
///
/// // Valid input
/// let result = digamma_safe(5.0);
/// assert!(result.is_ok());
///
/// // Domain error at negative integer
/// let result = digamma_safe(-1.0);
/// assert!(result.is_err());
/// ```
pub fn digamma_safe<F>(x: F) -> SpecialResult<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign,
{
    // Validate input
    check_finite(x, "x value")?;

    // Poles: zero and the negative integers (exactly)
    if x <= F::zero() && x == x.floor() {
        return Err(SpecialError::DomainError(format!(
            "Digamma function has a pole at x = {x}"
        )));
    }

    // Use the existing digamma implementation
    let result = digamma(x);

    // Validate output
    if result.is_nan() && !x.is_nan() {
        return Err(SpecialError::ComputationError(format!(
            "Digamma function computation failed for x = {x}"
        )));
    }

    Ok(result)
}
