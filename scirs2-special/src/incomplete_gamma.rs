//! Incomplete gamma and related functions
//!
//! This module provides incomplete gamma functions and their regularized forms,
//! matching SciPy's special module functionality.
//!
//! The regularized functions P and Q and their inverses are thin generic
//! wrappers over the one double-precision kernel of the workspace,
//! `scirs2_core::numeric::gammainc` (the Gamma and chi-square distributions of
//! `scirs2-stats` use the same one); the unregularized functions scale them by
//! Γ(a).

use crate::error::{SpecialError, SpecialResult};
use crate::gamma::gamma;
use crate::gamma::real_kernels::{from_f64, gamma_f64, gammasgn_f64, stirling_delta, to_f64};
use crate::validation::{check_finite, check_positive};
use scirs2_core::numeric::gammainc as kernel;

/// `ln(f64::MAX)`.
const LN_DBL_MAX: f64 = 709.782_712_893_384;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, MulAssign, SubAssign};

/// `Γ(a)` in `f64` (`+inf` from a ≈ 171.62).
#[inline]
fn gamma_of(a: f64) -> f64 {
    gamma_f64(a)
}

/// The unregularized function `tail · Γ(a)` for a regularized `tail` that is
/// a normal double: the plain product while `Γ(a)` is representable, and
/// `exp(ln tail + ln Γ(a))` beyond (which overflows only if the result does).
fn times_gamma(tail: f64, a: f64) -> f64 {
    let gamma_a = gamma_of(a);
    if gamma_a.is_finite() {
        tail * gamma_a
    } else {
        (tail.ln() + libm::lgamma(a)).exp()
    }
}

/// `γ(a, x) = x^a e^(-x) Σ_{n≥0} x^n / (a (a+1) … (a+n))`, assembled from
/// logarithms. Used only where `P(a, x)` underflows although `γ(a, x)` does
/// not (`x` far below `a`, `Γ(a)` huge), so the series converges in a few
/// terms.
fn lower_from_series(a: f64, x: f64) -> SpecialResult<f64> {
    // γ(a, x) >= x^a e^(-x) / a: beyond the double range the series (slow
    // when x is close to a) need not be summed.
    if a * x.ln() - x - a.ln() > LN_DBL_MAX {
        return Ok(f64::INFINITY);
    }
    let mut term = 1.0 / a;
    let mut sum = term;
    let mut denominator = a;
    for _ in 0..10_000 {
        denominator += 1.0;
        term *= x / denominator;
        sum += term;
        if term <= sum * f64::EPSILON * 0.25 {
            return Ok((a * x.ln() - x + sum.ln()).exp());
        }
    }
    Err(SpecialError::ConvergenceError(
        "gammainc_lower: series did not converge".to_string(),
    ))
}

/// `Γ(a, x) = x^a e^(-x) / (x + 1 - a - 1(1 - a) / (x + 3 - a - …))`
/// (Legendre's continued fraction, modified Lentz), assembled from
/// logarithms. Used only where `Q(a, x)` underflows although `Γ(a, x)` does
/// not (`x` far above `a`, `Γ(a)` huge), so the fraction converges in a few
/// terms.
fn upper_from_continued_fraction(a: f64, x: f64) -> SpecialResult<f64> {
    const TINY: f64 = 1e-300;
    // Γ(a, x) >= x^(a-1) e^(-x) for a >= 1: beyond the double range the
    // fraction (slow when x is close to a) need not be evaluated.
    if a >= 1.0 && (a - 1.0) * x.ln() - x > LN_DBL_MAX {
        return Ok(f64::INFINITY);
    }
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut i = 1.0_f64;
    for _ in 0..10_000 {
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= f64::EPSILON * 0.5 {
            return Ok((a * x.ln() - x + h.ln()).exp());
        }
        i += 1.0;
    }
    Err(SpecialError::ConvergenceError(
        "gammainc_upper: continued fraction did not converge".to_string(),
    ))
}

/// `(P(a, x), Q(a, x))` from the shared kernel, with a kernel NaN (an
/// iteration that did not converge) turned into an error.
fn regularized_pair(a: f64, x: f64, name: &str) -> SpecialResult<(f64, f64)> {
    let (p, q) = kernel::regularized_gamma(a, x);
    if p.is_nan() || q.is_nan() {
        return Err(SpecialError::ConvergenceError(format!(
            "{name}: the incomplete gamma kernel did not converge for a = {a}, x = {x}"
        )));
    }
    Ok((p, q))
}

/// Lower incomplete gamma function
///
/// Computes the lower incomplete gamma function:
/// γ(a, x) = ∫₀ˣ t^(a-1) e^(-t) dt = P(a, x) · Γ(a)
///
/// Evaluated as `P(a, x) · Γ(a)` on the shared double-precision kernel
/// (`scirs2_core::numeric::gammainc`); where `Γ(a)` overflows a double, or
/// `P` underflows, the result is assembled from logarithms, so it is finite
/// whenever γ(a, x) itself is representable.
///
/// # Arguments
/// * `a` - Shape parameter (must be positive)
/// * `x` - Upper limit of integration (`x ≤ 0` gives 0)
///
/// # Returns
/// The value of the lower incomplete gamma function
///
/// # Examples
/// ```
/// use scirs2_special::incomplete_gamma::gammainc_lower;
///
/// let result = gammainc_lower(2.0, 1.0).expect("Operation failed");
/// assert!((result - 0.2642411176571153f64).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn gammainc_lower<T>(a: T, x: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign,
{
    check_positive(a, "a")?;
    check_finite(x, "x value")?;

    if x <= T::zero() {
        return Ok(T::zero());
    }
    let (a64, x64) = (to_f64(a), to_f64(x));
    let (p, _q) = regularized_pair(a64, x64, "gammainc_lower")?;
    let value = if p >= f64::MIN_POSITIVE {
        times_gamma(p, a64)
    } else {
        // P underflowed: γ(a, x) may still be an ordinary number.
        lower_from_series(a64, x64)?
    };
    Ok(from_f64(value))
}

/// Upper incomplete gamma function
///
/// Computes the upper incomplete gamma function:
/// Γ(a, x) = ∫ₓ^∞ t^(a-1) e^(-t) dt = Q(a, x) · Γ(a)
///
/// Evaluated as `Q(a, x) · Γ(a)` on the shared double-precision kernel, with
/// `Q` computed directly in the upper tail (never as `1 − P`); where `Γ(a)`
/// overflows a double, or `Q` underflows, the result is assembled from
/// logarithms, so it is finite whenever Γ(a, x) itself is representable.
///
/// # Arguments
/// * `a` - Shape parameter (must be positive)
/// * `x` - Lower limit of integration (`x ≤ 0` gives Γ(a))
///
/// # Returns
/// The value of the upper incomplete gamma function
///
/// # Examples
/// ```
/// use scirs2_special::incomplete_gamma::gammainc_upper;
///
/// // Γ(1, x) = e^(-x)
/// let result: f64 = gammainc_upper(1.0, 30.0).expect("Operation failed");
/// assert!((result / (-30.0f64).exp() - 1.0).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn gammainc_upper<T>(a: T, x: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign,
{
    check_positive(a, "a")?;
    check_finite(x, "x value")?;

    if x <= T::zero() {
        return Ok(gamma(a));
    }
    let (a64, x64) = (to_f64(a), to_f64(x));
    let (_p, q) = regularized_pair(a64, x64, "gammainc_upper")?;
    let value = if q >= f64::MIN_POSITIVE {
        times_gamma(q, a64)
    } else {
        // Q underflowed: Γ(a, x) may still be an ordinary number.
        upper_from_continued_fraction(a64, x64)?
    };
    Ok(from_f64(value))
}

/// Regularized lower incomplete gamma function
///
/// Computes P(a, x) = γ(a, x) / Γ(a), the distribution function of the
/// Gamma(a, 1) distribution.
///
/// One double-precision kernel for every shape
/// (`scirs2_core::numeric::gammainc`): power series below the mean, Legendre's
/// continued fraction above it, a direct series for the upper tail of small
/// shapes and Temme's uniform expansion for large ones. Relative error a few
/// 1e-14 against mpmath for shapes from 1e-300 to 1e15, also where P is tiny.
///
/// # Arguments
/// * `a` - Shape parameter (must be positive)
/// * `x` - Upper limit (`x ≤ 0` gives 0)
///
/// # Returns
/// The regularized lower incomplete gamma function
///
/// # Examples
/// ```
/// use scirs2_special::incomplete_gamma::gammainc;
///
/// // scipy.special.gammainc(139, 278) = 1 − 9.98e-21, i.e. 1.0 in double precision
/// let p: f64 = gammainc(139.0, 278.0).expect("Operation failed");
/// assert_eq!(p, 1.0);
/// // P(1, x) = 1 − e^(-x)
/// let p: f64 = gammainc(1.0, 2.0).expect("Operation failed");
/// assert!((p - (1.0 - (-2.0f64).exp())).abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn gammainc<T>(a: T, x: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign,
{
    check_positive(a, "a")?;
    check_finite(x, "x value")?;

    if x <= T::zero() {
        return Ok(T::zero());
    }
    let (p, _q) = regularized_pair(to_f64(a), to_f64(x), "gammainc")?;
    Ok(from_f64(p))
}

/// Regularized upper incomplete gamma function
///
/// Computes Q(a, x) = Γ(a, x) / Γ(a) = 1 − P(a, x), the survival function of
/// the Gamma(a, 1) distribution.
///
/// Q is computed directly wherever it is the smaller of the two, so the
/// upper tail keeps full relative accuracy down to the underflow threshold
/// instead of collapsing to 0 as `1 − P` does (same kernel as [`gammainc`]).
///
/// # Arguments
/// * `a` - Shape parameter (must be positive)
/// * `x` - Lower limit (`x ≤ 0` gives 1)
///
/// # Returns
/// The regularized upper incomplete gamma function
///
/// # Examples
/// ```
/// use scirs2_special::incomplete_gamma::gammaincc;
///
/// // scipy.special.gammaincc(139, 278) = 9.983895650948882e-21
/// let q: f64 = gammaincc(139.0, 278.0).expect("Operation failed");
/// assert!((q / 9.983895650948882e-21 - 1.0).abs() < 1e-12);
/// ```
#[allow(dead_code)]
pub fn gammaincc<T>(a: T, x: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign,
{
    check_positive(a, "a")?;
    check_finite(x, "x value")?;

    if x <= T::zero() {
        return Ok(T::one());
    }
    let (_p, q) = regularized_pair(to_f64(a), to_f64(x), "gammaincc")?;
    Ok(from_f64(q))
}

/// Inverse of regularized lower incomplete gamma function
///
/// Find x such that P(a, x) = p.
///
/// A safeguarded Newton iteration on the logarithm of the tail probability
/// (`scirs2_core::numeric::gammainc::standard_quantile`): relative error a few
/// 1e-15 in `x` for `p` from 1e-300 upwards. `p = 0` gives 0 and `p = 1`
/// gives `inf`. For `p` close to 1 use [`gammainccinv`] with the upper-tail
/// probability, which `1 − p` cannot represent.
#[allow(dead_code)]
pub fn gammaincinv<T>(a: T, p: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign + SubAssign,
{
    check_positive(a, "a")?;
    crate::validation::check_probability(p, "p")?;

    if p == T::zero() {
        return Ok(T::zero());
    }
    if p == T::one() {
        return Ok(T::infinity());
    }
    let x = kernel::gammaincinv(to_f64(a), to_f64(p));
    if x.is_nan() {
        return Err(SpecialError::ConvergenceError(
            "gammaincinv: the quantile iteration did not converge".to_string(),
        ));
    }
    Ok(from_f64(x))
}

/// Inverse of regularized upper incomplete gamma function
///
/// Find x such that Q(a, x) = q.
///
/// Solved on `q` itself — `1 − q` is never formed — so upper-tail
/// probabilities down to 1e-300 are inverted with full relative accuracy
/// (`gammainccinv(1, 1e-300)` is 690.78, not `inf`). `q = 1` gives 0 and
/// `q = 0` gives `inf`.
#[allow(dead_code)]
pub fn gammainccinv<T>(a: T, q: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign + SubAssign,
{
    check_positive(a, "a")?;
    crate::validation::check_probability(q, "q")?;

    if q == T::one() {
        return Ok(T::zero());
    }
    if q == T::zero() {
        return Ok(T::infinity());
    }
    let x = kernel::gammainccinv(to_f64(a), to_f64(q));
    if x.is_nan() {
        return Err(SpecialError::ConvergenceError(
            "gammainccinv: the quantile iteration did not converge".to_string(),
        ));
    }
    Ok(from_f64(x))
}

/// Gamma star function (used in some asymptotic expansions)
///
/// gammastar(x) = Γ(x) / (sqrt(2π) * x^(x-1/2) * e^(-x))
///
/// For x ≥ 10 it is exp(δ(x)) with δ the Stirling correction
/// Σ B₂ₖ/(2k(2k−1)x²ᵏ⁻¹) (8 terms, absolute error of δ below 1e-18); below 10
/// the defining quotient is evaluated directly.
///
/// # Examples
/// ```
/// use scirs2_special::gammastar;
/// // Γ*(10) = 1.008365359132400...
/// let v: f64 = gammastar(10.0).expect("positive");
/// assert!((v - 1.008_365_359_132_400_4).abs() < 4e-16);
/// ```
pub fn gammastar<T>(x: T) -> SpecialResult<T>
where
    T: Float + FromPrimitive + Debug + Display + AddAssign + MulAssign,
{
    check_positive(x, "x")?;
    let xf = to_f64(x);
    if xf >= 10.0 {
        return Ok(from_f64(stirling_delta(xf).exp()));
    }
    let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
    let value = gamma_f64(xf) / (sqrt_2pi * xf.powf(xf - 0.5) * (-xf).exp());
    Ok(from_f64(value))
}

/// Sign of the gamma function
///
/// Returns 1.0 if gamma(x) > 0, -1.0 if gamma(x) < 0.  Conventions (SciPy
/// 1.17): `+1` at `+0` and `+∞`, `−1` at `−0`, NaN at the negative integers,
/// at `−∞` and for NaN.
///
/// # Examples
/// ```
/// use scirs2_special::gammasgn;
/// assert_eq!(gammasgn(2.5f64), 1.0);
/// assert_eq!(gammasgn(-0.5f64), -1.0);
/// assert_eq!(gammasgn(-1.5f64), 1.0);
/// assert!(gammasgn(-2.0f64).is_nan());
/// ```
pub fn gammasgn<T>(x: T) -> T
where
    T: Float + FromPrimitive,
{
    from_f64(gammasgn_f64(to_f64(x)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_gammainc_lower() {
        // Test values verified against SciPy (non-regularized incomplete gamma)
        assert_relative_eq!(
            gammainc_lower(1.0, 1.0).expect("Operation failed"),
            0.6321205588285577, // γ(1,1) = P(1,1) * Γ(1) = 0.6321205588285577 * 1
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gammainc_lower(2.0, 1.0).expect("Operation failed"),
            0.264241117657115, // γ(2,1) = P(2,1) * Γ(2) = 0.2642411176571153 * 1
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gammainc_lower(3.0, 2.0).expect("Operation failed"),
            0.646647167633873, // γ(3,2) = P(3,2) * Γ(3) = 0.32332358381693654 * 2
            epsilon = 1e-10
        );

        // Edge cases
        assert_eq!(gammainc_lower(1.0, 0.0).expect("Operation failed"), 0.0);
    }

    #[test]
    fn test_gammainc() {
        // Regularized lower incomplete gamma
        assert_relative_eq!(
            gammainc(1.0, 1.0).expect("Operation failed"),
            0.6321205588285577,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            gammainc(2.0, 2.0).expect("Operation failed"),
            0.5939941502901619,
            epsilon = 1e-10
        );

        // P(a,0) = 0, P(a,∞) = 1
        assert_eq!(gammainc(1.0, 0.0).expect("Operation failed"), 0.0);
    }

    #[test]
    fn test_gammaincc() {
        // Q(a,x) = 1 - P(a,x)
        let a = 2.0;
        let x = 1.5;
        let p = gammainc(a, x).expect("Operation failed");
        let q = gammaincc(a, x).expect("Operation failed");
        assert_relative_eq!(p + q, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_gammaincinv() {
        // Test round trip: gammaincinv(a, gammainc(a, x)) ≈ x
        let a = 2.5;
        let x = 3.0;
        let p = gammainc(a, x).expect("Operation failed");
        let x_recovered = gammaincinv(a, p).expect("Operation failed");
        assert_relative_eq!(x_recovered, x, epsilon = 1e-8);
    }

    #[test]
    fn test_gammasgn() {
        assert_eq!(gammasgn(1.0), 1.0);
        assert_eq!(gammasgn(2.5), 1.0);
        assert_eq!(gammasgn(-0.5), -1.0);
        assert_eq!(gammasgn(-1.5), 1.0);
        assert_eq!(gammasgn(-2.5), -1.0);
    }

    /// Relative-tolerance comparison, robust down to the astronomically tiny
    /// magnitudes exercised by the deep-tail large-`a` cases below (where
    /// `approx`'s absolute epsilon would trivially "pass" against 0).
    fn rel_close(actual: f64, expected: f64, tol: f64) -> bool {
        (actual - expected).abs() <= tol * expected.abs().max(f64::MIN_POSITIVE)
    }

    #[test]
    fn test_gammainc_gammaincc_large_a_matches_reference() {
        // Previously, a > 140 routed through `compute_log_gammainc`, which
        // used the *upper* incomplete gamma's large-x asymptotic tail series
        // to approximate the *lower* regularized function -- valid only for
        // x >> a, so it silently produced values outside [0, 1] whenever x
        // was comparable to a (the common case). E.g. the old code returned
        // `gammainc(150.0, 150.0) ~= 73.4` against the true `~= 0.511`.
        // Reference values from `scipy.special.gammainc`/`gammaincc`.
        let cases: &[(f64, f64, f64, f64, f64)] = &[
            // (a, x, P_true, Q_true, tol)
            (150.0, 150.0, 0.5108582297493597, 0.4891417702506403, 1e-9),
            (141.0, 141.0, 0.5111994345210251, 0.4888005654789749, 1e-9),
            (
                150.0,
                100.0,
                1.8842104660386837e-06,
                0.999998115789534,
                1e-8,
            ),
            (
                1000.0,
                900.0,
                0.0005499022657117819,
                0.9994500977342882,
                1e-8,
            ),
            // Deep tails: this is exactly the regime the old series
            // couldn't reach at all (it wasn't even bounded in [0, 1]).
            (150.0, 1000.0, 1.0, 1.565659386727711e-248, 1e-6),
            (150.0, 50.0, 3.530612225414933e-30, 1.0, 1e-6),
            (200.0, 50.0, 2.0247590148475566e-57, 1.0, 1e-4),
        ];

        for &(a, x, p_true, q_true, tol) in cases {
            let p = gammainc(a, x).expect("gammainc should succeed for a > 140");
            let q = gammaincc(a, x).expect("gammaincc should succeed for a > 140");

            assert!(
                rel_close(p, p_true, tol),
                "gammainc({a}, {x}) = {p:e}, expected {p_true:e}"
            );
            assert!(
                rel_close(q, q_true, tol),
                "gammaincc({a}, {x}) = {q:e}, expected {q_true:e}"
            );
            // P and Q must still be complementary regardless of which one
            // was computed directly vs. by subtraction.
            assert!(
                (p + q - 1.0).abs() < 1e-9,
                "P + Q != 1 for a={a}, x={x}: P={p}, Q={q}"
            );
            // Both must stay within the valid probability range (the
            // pre-fix bug's most obvious symptom was violating this).
            assert!((0.0..=1.0).contains(&p), "P out of [0,1]: {p}");
            assert!((0.0..=1.0).contains(&q), "Q out of [0,1]: {q}");
        }
    }

    #[test]
    fn test_gammaincinv_large_a_matches_reference() {
        // Previously, Newton's derivative `x.powf(a-1) * (-x).exp() / gamma(a)`
        // overflowed to `inf` for a > 140 whenever x was comparable to a
        // (e.g. `150.0_f64.powf(149.0)` alone is already `inf`), making
        // `dx = f / df` collapse to 0 and Newton "converge" instantly at the
        // wrong initial guess. Reference `x` values solved independently via
        // `mpmath.findroot` on `mpmath.gammainc(a, 0, x, regularized=True)`.
        let cases: &[(f64, f64, f64)] = &[
            (150.0, 0.3, 143.34387895250237),
            (200.0, 0.7, 207.16763215577143),
            (1000.0, 0.5, 999.6666864269652),
            (300.0, 0.01, 261.18256324043705),
            (150.0, 0.999, 190.71262426020576),
        ];

        for &(a, p, x_ref) in cases {
            let x = gammaincinv(a, p).expect("gammaincinv should succeed for a > 140");
            assert!(
                rel_close(x, x_ref, 1e-6),
                "gammaincinv({a}, {p}) = {x}, expected {x_ref}"
            );
            // Round trip: feeding the recovered x back through gammainc
            // must reproduce p (this is what would have failed outright
            // under the old overflow-to-NaN/instant-false-convergence bug).
            let p_recovered = gammainc(a, x).expect("gammainc should succeed for a > 140");
            assert!(
                rel_close(p_recovered, p, 1e-6),
                "gammainc({a}, {x}) round-trip = {p_recovered}, expected {p}"
            );
        }
    }
}
