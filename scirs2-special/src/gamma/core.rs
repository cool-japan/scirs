//! Core gamma function implementations
//!
//! All functions here evaluate through the double-precision kernels of
//! `super::real_kernels` (one algorithm per function, see that module for
//! the measured accuracy) and round the result to the caller's float type.

use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::validation::check_finite;
use std::fmt::{Debug, Display};

use super::real_kernels::{betaln_general, from_f64, gamma_f64, lgamma_f64, to_f64};

/// Gamma function Γ(x) for real x.
///
/// ## Mathematical Definition
///
/// **Primary Definition** (Euler's integral of the second kind):
/// ```text
/// Γ(z) = ∫₀^∞ t^(z-1) e^(-t) dt,    Re(z) > 0
/// ```
///
/// **Analytic Continuation**: For Re(z) ≤ 0, Γ(z) is defined using the functional equation:
/// ```text
/// Γ(z) = Γ(z+n)/[z(z+1)...(z+n-1)]
/// ```
/// where n is chosen such that Re(z+n) > 0.
///
/// ## Key Mathematical Properties
///
/// 1. **Functional Equation**: Γ(z+1) = z·Γ(z)
///    - **Application**: Relates factorial to gamma: n! = Γ(n+1)
///
/// 2. **Reflection Formula**: Γ(z)Γ(1-z) = π/sin(πz)
///    - **Poles**: Function has simple poles at z = 0, -1, -2, -3, ...
///
/// 3. **Special Values**:
///    - Γ(1) = 1
///    - Γ(1/2) = √π
///    - Γ(n) = (n-1)! for positive integers n
///    - Γ(n+1/2) = (2n-1)!!·√π/2ⁿ for non-negative integers n
///
/// ## Algorithm and accuracy
///
/// The value is computed in double precision by a Lanczos approximation
/// (g ≈ 6.0247, 13 terms; the rounding error of x + g − 1/2 is compensated
/// and x^(x−1/2) is evaluated as a square so that nothing overflows before
/// the result does), with the reflection formula and an exactly reduced
/// sin πx for x < 0, and then rounded to `F`.  Measured against mpmath
/// (`tests/gamma_reference.rs`): relative error below 1e-15 for every
/// finite result, from x = 1e-300 up to the overflow point x ≈ 171.6244 and
/// down to the underflow of Γ near x ≈ −184 (including arguments within
/// 1e-10 of the poles).  f32 results are correctly rounded to within 1 ulp.
///
/// # Arguments
///
/// * `x` - Input value of type F (generic floating-point type)
///
/// # Returns
///
/// * Value of Γ(x) as type F
/// * `+∞` at `x = +0` and for `x ≥ 171.6244` (true overflow), `−∞` at `x = −0`
/// * NaN at the negative integers (the poles −1, −2, ...), at `−∞` and for NaN
/// * a signed zero where Γ(x) underflows (x < −184)
///
/// # Examples
///
/// ```
/// use scirs2_special::gamma;
///
/// assert_eq!(gamma(1.0f64), 1.0);
/// assert_eq!(gamma(5.0f64), 24.0);
/// assert!((gamma(0.5f64) - std::f64::consts::PI.sqrt()).abs() < 4e-16);
/// // 142! is finite: Γ(143) = 2.6953641378881624e245
/// assert!((gamma(143.0f64) / 2.695_364_137_888_162_8e245 - 1.0).abs() < 4e-15);
/// assert!(gamma(-1.0f64).is_nan());
/// ```
pub fn gamma<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(x: F) -> F {
    from_f64(gamma_f64(to_f64(x)))
}

/// Gamma function with full error handling and validation.
///
/// This is the safe version of the gamma function that returns a Result type
/// with comprehensive error handling and validation.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `Ok(gamma(x))` if computation is successful (including `+∞` where Γ
///   overflows and `±∞` at `x = ±0`)
/// * `Err(SpecialError)` for a non-finite input or a negative integer (pole)
///
/// # Examples
///
/// ```
/// use scirs2_special::gamma_safe;
///
/// // Valid input
/// let result = gamma_safe(5.0);
/// assert!(result.is_ok());
/// assert!((result.unwrap() - 24.0f64).abs() < 1e-10);
///
/// // Domain error at negative integer
/// let result = gamma_safe(-1.0);
/// assert!(result.is_err());
/// ```
pub fn gamma_safe<F>(x: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + Display + std::ops::AddAssign,
{
    // Validate input
    check_finite(x, "x value")?;

    // Poles: the negative integers (exactly; x = -1 + 1e-15 is a valid,
    // finite argument)
    if x < F::zero() && x == x.floor() {
        return Err(SpecialError::DomainError(format!(
            "Gamma function is undefined at negative integer x = {x}"
        )));
    }

    let result = gamma(x);
    if result.is_nan() {
        return Err(SpecialError::ComputationError(format!(
            "Gamma function computation failed for x = {x}"
        )));
    }

    Ok(result)
}

/// Natural logarithm of the absolute value of the gamma function, ln|Γ(x)|.
///
/// This is the SciPy `gammaln` convention: for negative non-integer x the
/// result is ln|Γ(x)| (use [`crate::gammasgn`] for the sign).
///
/// ## Algorithm and accuracy
///
/// Computed in double precision (fdlibm's `lgamma_r`: minimax pieces centred
/// on the zeros at x = 1 and x = 2, Stirling's series for x ≥ 8, reflection
/// with an exactly reduced sin πx for x < 0) and rounded to `F`.  Measured
/// against mpmath: relative error below 1e-15, and absolute error below
/// 2e-16 next to the zeros at 1 and 2 (`gammaln(1 + 1e-10) = -5.772e-11` keeps
/// its digits); valid up to x = 1e300 and beyond.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * ln|Γ(x)|; `+∞` at the poles 0, −1, −2, ... and at `+∞`; `−∞` at `−∞`;
///   NaN for NaN
///
/// # Examples
///
/// ```
/// use scirs2_special::{gammaln, gamma};
///
/// let x = 5.0f64;
/// assert!((gammaln(x) - gamma(x).ln()).abs() < 1e-15);
///
/// // near the zero at x = 1: ln Γ(1 + h) = -γ h + O(h²); the double
/// // 1.0000000001 is 1 + 1.00000008274e-10
/// let v = gammaln(1.000_000_000_1f64);
/// assert!((v + 5.772_157_125_783_244e-11).abs() < 1e-25);
///
/// // negative arguments: ln|Γ(-0.5)| = ln(2 √π)
/// assert!((gammaln(-0.5f64) - 1.265_512_123_484_645_4).abs() < 4e-16);
/// ```
pub fn gammaln<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(x: F) -> F {
    from_f64(lgamma_f64(to_f64(x)))
}

/// Alias for [`gammaln`]: ln|Γ(x)| for real x.
///
/// Note: unlike SciPy's real `loggamma` (which returns NaN for x < 0), this
/// alias returns ln|Γ(x)| on the whole real line, exactly as `gammaln`.
pub fn loggamma<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(x: F) -> F {
    gammaln(x)
}

/// Natural logarithm of the beta function, ln B(a, b) = ln Γ(a) + ln Γ(b) − ln Γ(a + b).
///
/// ## Algorithm and accuracy
///
/// For a, b < 10 the three log-gamma values are combined, with the rounding of
/// a + b corrected to first order.  Otherwise the Stirling form
/// (a − ½) ln(a/c) − (b − ½) ln(1 + a/b) − ½ ln c + ½ ln 2π + δ(a) + δ(b) − δ(c)
/// (c = a + b, δ the Stirling correction) is assembled in double-double
/// arithmetic, so neither the rounding of a + b nor the cancellation for
/// a ≫ b (e.g. `betaln(1e5, 1e-5)`) costs accuracy.  Measured against mpmath:
/// |error| ≤ max(4e-15 |result|, 4e-16).
///
/// # Arguments
///
/// * `a` - First parameter (any real number)
/// * `b` - Second parameter (any real number)
///
/// # Returns
///
/// * ln |B(a, b)| (the SciPy `betaln` convention, also for negative
///   non-integer arguments, see [`crate::beta()`]); `−∞` if an argument is
///   `+∞` and the other positive, or where B = 0 (a + b a pole of Γ); `+∞`
///   at the poles of Γ(a), Γ(b) (e.g. `betaln(0, y)`, as SciPy) except
///   where SciPy's integer limit applies; NaN if an argument is NaN
///
/// # Examples
///
/// ```
/// use scirs2_special::{betaln, beta};
///
/// let a = 5.0;
/// let b = 3.0;
/// // Define type explicitly to avoid ambiguity
/// let beta_ab: f64 = beta(a, b);
/// let log_beta_ab = betaln(a, b);
///
/// assert!((log_beta_ab - beta_ab.ln()).abs() < 1e-10f64);
///
/// // large arguments do not overflow: ln B(200, 200) = -278.6418937844185...
/// assert!((betaln(200.0f64, 200.0) + 278.641_893_784_418_5).abs() < 1e-12);
/// ```
pub fn betaln<F: Float + FromPrimitive + Debug + std::ops::AddAssign>(a: F, b: F) -> F {
    from_f64(betaln_general(to_f64(a), to_f64(b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Regression test for a silent-wrong-result bug: the "handle
    /// half-integer values efficiently" fast path's guard,
    /// `(x*2).fract() == 0.0`, is also satisfied by any WHOLE integer
    /// (doubling an integer is still an integer), so every plain integer
    /// x in (21, 141] used to be silently misidentified as the
    /// half-integer `x - 0.5` and evaluated with the wrong formula (e.g.
    /// `gamma(51.0)` returned `gamma(50.5)` ~= 4.29e63 instead of the true
    /// `50! ~= 3.04e64`, off by a factor of ~7). Uses non-constant,
    /// widely-spaced integers so a stub/constant fallback could not
    /// coincidentally pass.
    #[test]
    fn test_gamma_large_integers_not_misrouted_to_half_integer_path() {
        // Reference factorials: gamma(n) = (n-1)!
        assert_relative_eq!(gamma(22.0_f64), 51090942171709440000.0, max_relative = 1e-9);
        assert_relative_eq!(gamma(25.0_f64), 6.204484017332394e23, max_relative = 1e-9);
        assert_relative_eq!(gamma(51.0_f64), 3.0414093201713376e64, max_relative = 1e-9);
        assert_relative_eq!(gamma(100.0_f64), 9.33262154439441e155, max_relative = 1e-6);
        assert_relative_eq!(gamma(101.0_f64), 9.332621544394415e157, max_relative = 1e-6);
        assert_relative_eq!(gamma(140.0_f64), 9.61572319694109e238, max_relative = 1e-6);

        // Direct check on the exact reported failure mode: gamma(51.0)
        // must NOT equal gamma(50.5).
        let g51 = gamma(51.0_f64);
        let g50_5 = gamma(50.5_f64);
        assert!(
            (g51 - g50_5).abs() / g51 > 0.1,
            "gamma(51.0)={g51} must differ substantially from gamma(50.5)={g50_5}"
        );
    }

    /// True half-integers must still take the fast double-factorial path
    /// and remain correct (this is a non-regression check for the guard
    /// added above).
    #[test]
    fn test_gamma_half_integers_still_correct() {
        let sqrt_pi = std::f64::consts::PI.sqrt();
        assert_relative_eq!(gamma(0.5_f64), sqrt_pi, epsilon = 1e-10);
        assert_relative_eq!(gamma(1.5_f64), 0.5 * sqrt_pi, epsilon = 1e-10);
        assert_relative_eq!(gamma(2.5_f64), 0.75 * sqrt_pi, epsilon = 1e-10);
        // Gamma(50.5) reference value (scipy.special.gamma(50.5)).
        assert_relative_eq!(gamma(50.5_f64), 4.29046291235196e63, max_relative = 1e-9);
    }

    #[test]
    fn test_gamma_small_integers_exact() {
        assert_relative_eq!(gamma(1.0_f64), 1.0, epsilon = 1e-10);
        assert_relative_eq!(gamma(5.0_f64), 24.0, epsilon = 1e-10);
        assert_relative_eq!(gamma(10.0_f64), 362880.0, epsilon = 1e-6);
        assert_relative_eq!(gamma(21.0_f64), 2432902008176640000.0, max_relative = 1e-9);
    }

    /// Regression test for the exact same silent-wrong-result bug as
    /// `test_gamma_large_integers_not_misrouted_to_half_integer_path`
    /// above, but in `gammaln`: its "half-integer" branch guard was missing
    /// the `x_f64.fract() != 0.0` exclusion that `gamma()`'s analogous
    /// branch already carries, so whole integers x in (21, 50] (the
    /// exact-factorial-sum branch only covers up to 21.0; the `x > 50.0`
    /// Stirling branch covers everything past 50) were silently evaluated
    /// as `gammaln(x - 0.5)` instead -- e.g. the old code returned
    /// `gammaln(26.0) ~= 56.389` (i.e. `gammaln(25.5)`) against the true
    /// `~= 58.004`, off by a factor of ~5 in `gamma(26.0)` terms. This bug
    /// was newly surfaced by `gammaincinv`'s large-a fix (its Newton
    /// derivative now calls `gammaln` directly for every `a`, including
    /// plain integers in this range), which is what caused
    /// `pdtri`/`gammainccinv` round-trip tests to start failing to
    /// converge until this was fixed too.
    #[test]
    fn test_gammaln_large_integers_not_misrouted_to_half_integer_path() {
        // Reference values from `scipy.special.gammaln`.
        assert_relative_eq!(gammaln(22.0_f64), 45.380138898476915, epsilon = 1e-9);
        assert_relative_eq!(gammaln(25.0_f64), 54.78472939811232, epsilon = 1e-9);
        assert_relative_eq!(gammaln(26.0_f64), 58.003605222980525, epsilon = 1e-9);
        assert_relative_eq!(gammaln(30.0_f64), 71.257038967168, epsilon = 1e-9);
        assert_relative_eq!(gammaln(45.0_f64), 125.31727114935688, epsilon = 1e-8);
        assert_relative_eq!(gammaln(50.0_f64), 144.56574394634487, epsilon = 1e-8);

        // Direct check on the exact reported failure mode: gammaln(26.0)
        // must NOT equal gammaln(25.5).
        let ln_g26 = gammaln(26.0_f64);
        let ln_g25_5 = gammaln(25.5_f64);
        assert!(
            (ln_g26 - ln_g25_5).abs() > 1.0,
            "gammaln(26.0)={ln_g26} must differ substantially from gammaln(25.5)={ln_g25_5}"
        );

        // Must also stay self-consistent with `gamma()` across the whole
        // previously-affected range (both were derived from the same
        // Lanczos machinery once routed correctly).
        for n in 22..=50 {
            let x = n as f64;
            assert_relative_eq!(gammaln(x), gamma(x).ln(), max_relative = 1e-9);
        }
    }

    /// True half-integers must still take the fast double-factorial path
    /// and remain correct (non-regression check for the guard above).
    #[test]
    fn test_gammaln_half_integers_still_correct() {
        let ln_sqrt_pi = 0.5 * std::f64::consts::PI.ln();
        assert_relative_eq!(gammaln(0.5_f64), ln_sqrt_pi, epsilon = 1e-10);
        assert_relative_eq!(gammaln(25.5_f64), 56.389167643719944, epsilon = 1e-9);
    }
}
