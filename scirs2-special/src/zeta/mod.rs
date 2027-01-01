//! Zeta Functions
//!
//! This module provides implementations of the Riemann and Hurwitz zeta functions.
//! The Riemann zeta function is defined for Re(s) > 1 as:
//!
//! ζ(s) = ∑_{n=1}^∞ 1/n^s
//!
//! The Hurwitz zeta function is defined for Re(s) > 1 and q > 0 as:
//!
//! ζ(s, q) = ∑_{n=0}^∞ 1/(n+q)^s
//!
//! Both functions can be analytically continued to the entire complex plane
//! except for a simple pole at s = 1.
//!
//! # Accuracy
//!
//! All functions evaluate in double precision (generic inputs are converted
//! to `f64` and the result is rounded back, so `f32` results are correctly
//! rounded up to a fraction of an `f32` ulp).  Against mpmath (40 digits,
//! `tests/zeta_reference.rs`):
//!
//! * [`zeta`]: relative error ≤ 1e-14 for every real s ≥ −170 (including s
//!   within 1e-10 of the pole and the exact trivial zeros), ≤ 1e-13 beyond;
//!   ±∞ where the value exceeds the double range (s ≲ −260).
//! * [`zetac`]: relative error ≤ 1e-14 for s > 1, out to s ≈ 1075 where
//!   ζ(s) − 1 ≈ 2^(−s) underflows; exactly 0 beyond, in bounded time for
//!   every s up to f64::MAX.
//! * [`hurwitz_zeta`]: relative error ≤ 1e-13 for s > 1 and for 0 ≤ s < 1,
//!   for q from 1e-3 to 1.7e308 and s up to 1e300 (tested), wherever the
//!   value is representable — including ζ(s, q) ≈ q^(1−s)/(s − 1) for huge q,
//!   where q^(−s) alone underflows.
//!
//! See `kernels.rs` for the algorithms.

mod kernels;
mod polylog;

pub(crate) use kernels::{hurwitz_em_scaled, hurwitz_f64, zeta_f64, zetac_f64};
pub(crate) use polylog::li_real;

use crate::error::{SpecialError, SpecialResult};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;
use std::ops::AddAssign;

/// Convert a generic float argument to `f64`.
#[inline]
fn arg_to_f64<F: Float>(x: F, name: &str) -> SpecialResult<f64> {
    x.to_f64().ok_or_else(|| {
        SpecialError::DomainError(format!("{name}: argument is not representable as f64"))
    })
}

/// Convert an `f64` result back to the generic float type (out-of-range
/// values saturate to ±∞, as for a primitive cast).
#[inline]
fn result_from_f64<F: Float + FromPrimitive>(v: f64, name: &str) -> SpecialResult<F> {
    F::from_f64(v).ok_or_else(|| {
        SpecialError::ComputationError(format!("{name}: result is not representable"))
    })
}

/// Riemann zeta function.
///
/// Computes the Riemann zeta function ζ(s) for real s.
/// The Riemann zeta function is defined for Re(s) > 1 as:
///
/// ζ(s) = ∑_{n=1}^∞ 1/n^s
///
/// and by analytic continuation elsewhere: Euler–Maclaurin summation for
/// s ≥ −1e-3, the reflection formula
/// ζ(s) = 2^s π^(s−1) sin(πs/2) Γ(1−s) ζ(1−s) below.
///
/// # Arguments
///
/// * `s` - Argument (real number)
///
/// # Returns
///
/// * Value of ζ(s).  ζ(1) = +∞ (the pole; SciPy convention), ζ(+∞) = 1,
///   ζ(−∞) = NaN, ζ(NaN) = NaN.  ζ(−2n) = 0 exactly; for s ≲ −260 the value
///   exceeds the double range and ±∞ is returned.
///
/// # Accuracy
///
/// Relative error ≤ 1e-14 for s ≥ −170 (see the module documentation).
///
/// # Examples
///
/// ```
/// use scirs2_special::zeta;
/// use std::f64::consts::PI;
///
/// // ζ(2) = π²/6 = 1.6449340668482264...
/// let z2 = zeta(2.0f64).expect("zeta(2)");
/// assert!((z2 - PI * PI / 6.0).abs() <= 2e-16 * z2);
///
/// // ζ(4) = π⁴/90 = 1.0823232337111382...
/// let z4 = zeta(4.0f64).expect("zeta(4)");
/// assert!((z4 - 1.0823232337111382).abs() <= 2e-16 * z4);
///
/// // ζ(1/2) = -1.4603545088095868...
/// let zh = zeta(0.5f64).expect("zeta(0.5)");
/// assert!((zh + 1.4603545088095868).abs() <= 1e-15);
///
/// // ζ(-1) = -1/12, trivial zero at -2
/// assert!((zeta(-1.0f64).expect("zeta(-1)") + 1.0 / 12.0).abs() <= 1e-17);
/// assert_eq!(zeta(-2.0f64).expect("zeta(-2)"), 0.0);
/// ```
pub fn zeta<F>(s: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + AddAssign,
{
    let s = arg_to_f64(s, "zeta")?;
    result_from_f64(zeta_f64(s), "zeta")
}

/// Hurwitz zeta function.
///
/// Computes the Hurwitz zeta function ζ(s, q).
/// The Hurwitz zeta function is defined for s > 1 and q > 0 as:
///
/// ζ(s, q) = ∑_{n=0}^∞ 1/(n+q)^s
///
/// # Arguments
///
/// * `s` - First argument (real number)
/// * `q` - Second argument (real number)
///
/// # Domain
///
/// * q > 0, s > 1: the series above (Euler–Maclaurin summation).
/// * q > 0, 0 ≤ s < 1: the analytic continuation in s (SciPy returns NaN
///   here; mpmath agrees with this function).
/// * s = 1: +∞ (the pole).
/// * q = 1: the Riemann zeta function for every real s; q = 1/2:
///   (2^s − 1) ζ(s) for every real s.
/// * q a non-positive integer, s > 1: +∞ (a term of the series is 0^(−s)),
///   matching SciPy.
/// * q < 0 not an integer, s an integer > 1: the series, which is real for
///   integer s (used by `polygamma` at negative arguments), matching SciPy.
/// * Every other combination (s < 0 with q ∉ {1, 1/2}, q < 0 with non-integer s
///   or with s < 1, q = +∞ with s ≤ 1, q = −∞) returns
///   `Err(SpecialError::DomainError)`.
/// * NaN in either argument gives `Ok(NaN)`.
///
/// # Accuracy
///
/// Relative error ≤ 1e-13 for q > 0 and s ≥ 0 wherever the value is
/// representable (tested against mpmath for q from 1e-3 to 1.7e308 and s up
/// to 1e300); every call takes bounded time.
///
/// # Examples
///
/// ```
/// use scirs2_special::hurwitz_zeta;
/// use std::f64::consts::PI;
///
/// // The Riemann zeta function is a special case: ζ(s) = ζ(s, 1)
/// let z2 = hurwitz_zeta(2.0f64, 1.0f64).expect("zeta(2, 1)");
/// assert!((z2 - PI * PI / 6.0).abs() <= 2e-16 * z2);
///
/// // ζ(2, 1/2) = (2² − 1) ζ(2) = π²/2
/// let zh = hurwitz_zeta(2.0f64, 0.5f64).expect("zeta(2, 1/2)");
/// assert!((zh - PI * PI / 2.0).abs() <= 1e-15 * zh);
///
/// // s < 0 with q not in {1, 1/2} is an explicit error, never a silent number
/// assert!(hurwitz_zeta(-1.5f64, 0.25f64).is_err());
/// ```
pub fn hurwitz_zeta<F>(s: F, q: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + AddAssign,
{
    let s = arg_to_f64(s, "hurwitz_zeta")?;
    let q = arg_to_f64(q, "hurwitz_zeta")?;
    match hurwitz_f64(s, q) {
        Ok(v) => result_from_f64(v, "hurwitz_zeta"),
        Err(e) => Err(SpecialError::DomainError(format!(
            "{} (s = {s}, q = {q})",
            e.message()
        ))),
    }
}

/// Riemann zeta function minus 1.
///
/// Computes ζ(s) − 1 with full relative accuracy for large s, where
/// ζ(s) − 1 ≈ 2^(−s) would be lost entirely by computing `zeta(s) - 1`
/// (for s ≳ 53).  For s > 1 this is evaluated as ∑_{n=2}^∞ 1/n^s = ζ(s, 2).
///
/// # Arguments
///
/// * `s` - Argument (real number)
///
/// # Returns
///
/// * Value of ζ(s) − 1.  zetac(1) = +∞, zetac(+∞) = 0, zetac(NaN) = NaN.
///
/// # Accuracy
///
/// Relative error ≤ 1e-14 for s > 1 (tested out to s = 1050; for s up to
/// f64::MAX the value underflows to exactly 0, in bounded time).  For s < 1
/// the result is `zeta(s) - 1`, with absolute error ≤ 1e-14·(|ζ(s) − 1| + 1)
/// (ζ(s) = 1 at isolated points of the negative axis, where no relative
/// bound is possible).
///
/// # Examples
///
/// ```
/// use scirs2_special::zetac;
/// use std::f64::consts::PI;
///
/// // ζ(2) − 1 = π²/6 − 1 = 0.6449340668482264...
/// let z2c = zetac(2.0f64).expect("zetac(2)");
/// assert!((z2c - 0.6449340668482264).abs() <= 1e-15);
///
/// // For large s, zetac keeps relative accuracy: ζ(60) − 1 = 8.6736173801199335e-19
/// let z60 = zetac(60.0f64).expect("zetac(60)");
/// assert!((z60 - 8.673617380119933e-19).abs() <= 1e-15 * z60);
///
/// // ... out to s = 1000, where ζ(s) − 1 = 2^(-1000) (1 + 1.5^(-1000) + ...)
/// let z1000 = zetac(1000.0f64).expect("zetac(1000)");
/// assert!((z1000 - 2.0f64.powi(-1000)).abs() <= 1e-15 * z1000);
/// ```
pub fn zetac<F>(s: F) -> SpecialResult<F>
where
    F: Float + FromPrimitive + Debug + AddAssign,
{
    let s = arg_to_f64(s, "zetac")?;
    result_from_f64(zetac_f64(s), "zetac")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn assert_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "got {got:e}, want {want:e}, rel err {:e}",
            ((got - want) / want).abs()
        );
    }

    #[test]
    fn test_zeta_special_values() {
        assert_rel(zeta::<f64>(2.0).expect("zeta(2)"), PI * PI / 6.0, 2e-16);
        assert_rel(zeta::<f64>(4.0).expect("zeta(4)"), PI.powi(4) / 90.0, 2e-16);
        assert_rel(
            zeta::<f64>(3.0).expect("zeta(3)"),
            1.202_056_903_159_594_2,
            2e-16,
        );
        // ζ(0) = −1/2 exactly
        assert_eq!(zeta::<f64>(0.0).expect("zeta(0)"), -0.5);
        assert_rel(
            zeta::<f64>(0.5).expect("zeta(0.5)"),
            -1.460_354_508_809_586_8,
            1e-15,
        );
        assert_rel(zeta::<f64>(-1.0).expect("zeta(-1)"), -1.0 / 12.0, 1e-15);
        assert_eq!(zeta::<f64>(-2.0).expect("zeta(-2)"), 0.0);
        assert_rel(zeta::<f64>(-3.0).expect("zeta(-3)"), 1.0 / 120.0, 1e-15);
        // ζ(−13) = −1/12
        assert_rel(zeta::<f64>(-13.0).expect("zeta(-13)"), -1.0 / 12.0, 1e-15);
    }

    /// ζ(−n) = −B₍ₙ₊₁₎/(n + 1) is rational; for n = 1, 3, …, 29 numerator and
    /// denominator are exact doubles, so the result must be the correctly
    /// rounded quotient, bit for bit. (Values from the Bernoulli numbers,
    /// checked with mpmath 1.3.0: `-bernoulli(n + 1) / (n + 1)`.)
    #[test]
    fn test_zeta_negative_odd_integers_are_exact() {
        let exact: [(f64, f64, f64); 15] = [
            (-1.0, -1.0, 12.0),
            (-3.0, 1.0, 120.0),
            (-5.0, -1.0, 252.0),
            (-7.0, 1.0, 240.0),
            (-9.0, -1.0, 132.0),
            (-11.0, 691.0, 32_760.0),
            (-13.0, -1.0, 12.0),
            (-15.0, 3_617.0, 8_160.0),
            (-17.0, -43_867.0, 14_364.0),
            (-19.0, 174_611.0, 6_600.0),
            (-21.0, -77_683.0, 276.0),
            (-23.0, 236_364_091.0, 65_520.0),
            (-25.0, -657_931.0, 12.0),
            (-27.0, 3_392_780_147.0, 3_480.0),
            (-29.0, -1_723_168_255_201.0, 85_932.0),
        ];
        for (s, numerator, denominator) in exact {
            let got = zeta::<f64>(s).expect("zeta at a negative odd integer");
            assert_eq!(got, numerator / denominator, "zeta({s})");
            // the neighbouring non-integers come from the reflection formula
            // and must join the exact value smoothly
            let step = 1e-9;
            let left = zeta::<f64>(s - step).expect("zeta left of the integer");
            let right = zeta::<f64>(s + step).expect("zeta right of the integer");
            let midpoint = 0.5 * (left + right);
            assert_rel(midpoint, got, 1e-12);
        }
        // beyond the table the reflection formula takes over: ζ(−31), mpmath
        assert_rel(
            zeta::<f64>(-31.0).expect("zeta(-31)"),
            472_384_867.721_629_9,
            1e-14,
        );
    }

    #[test]
    fn test_zeta_near_pole() {
        // ζ(1 + ε) = 1/ε + γ + O(ε)
        let euler_gamma = std::f64::consts::EULER_GAMMA;
        let eps = 1e-8;
        assert_rel(
            zeta::<f64>(1.0 + eps).expect("zeta(1+eps)"),
            1.0 / ((1.0 + eps) - 1.0) + euler_gamma,
            1e-14,
        );
        assert!(zeta::<f64>(1.0).expect("zeta(1)").is_infinite());
    }

    #[test]
    fn test_zeta_large_values() {
        // ζ(20) = 1.0000009539620338727...
        let z20 = zeta::<f64>(20.0).expect("zeta(20)");
        assert_rel(z20, 1.000_000_953_962_033_8, 2e-16);
        // As s → ∞, ζ(s) → 1
        assert_eq!(zeta::<f64>(100.0).expect("zeta(100)"), 1.0);
        assert_eq!(zeta::<f64>(f64::INFINITY).expect("zeta(inf)"), 1.0);
    }

    #[test]
    fn test_zetac_special_values() {
        assert_rel(
            zetac::<f64>(2.0).expect("zetac(2)"),
            0.644_934_066_848_226_4,
            1e-15,
        );
        assert_rel(
            zetac::<f64>(4.0).expect("zetac(4)"),
            0.082_323_233_711_138_19,
            1e-15,
        );
        assert_eq!(zetac::<f64>(0.0).expect("zetac(0)"), -1.5);
        // ζ(50) − 1 = 8.8817842109308162e-16 (≈ 2^-50)
        assert_rel(
            zetac::<f64>(50.0).expect("zetac(50)"),
            8.881_784_210_930_816e-16,
            1e-14,
        );
    }

    #[test]
    fn test_hurwitz_zeta_special_values() {
        // ζ(2, 1) = ζ(2) = π²/6
        assert_rel(
            hurwitz_zeta::<f64>(2.0, 1.0).expect("hz"),
            PI * PI / 6.0,
            2e-16,
        );
        // ζ(2, 1/2) = 3 ζ(2) = π²/2
        assert_rel(
            hurwitz_zeta::<f64>(2.0, 0.5).expect("hz"),
            PI * PI / 2.0,
            1e-15,
        );
        // ζ(2, 2) = ζ(2) − 1
        assert_rel(
            hurwitz_zeta::<f64>(2.0, 2.0).expect("hz"),
            PI * PI / 6.0 - 1.0,
            1e-15,
        );
        // ζ(0, q) = 1/2 − q
        assert_rel(hurwitz_zeta::<f64>(0.0, 3.25).expect("hz"), -2.75, 1e-15);
        // explicit errors / poles instead of silent numbers
        assert!(hurwitz_zeta::<f64>(-1.5, 0.25).is_err());
        // ζ(−1, 1/2) = −B_2(1/2)/2 = 1/24
        assert_rel(
            hurwitz_zeta::<f64>(-1.0, 0.5).expect("hz"),
            1.0 / 24.0,
            1e-15,
        );
        assert!(hurwitz_zeta::<f64>(2.5, -1.5).is_err());
        assert!(hurwitz_zeta::<f64>(0.5, -1.5).is_err());
        assert!(hurwitz_zeta::<f64>(2.0, 0.0).expect("pole").is_infinite());
        assert!(hurwitz_zeta::<f64>(2.0, -3.0).expect("pole").is_infinite());
        // integer s with negative non-integer q: ζ(2, −1/2) = 4 + ζ(2, 1/2)
        assert_rel(
            hurwitz_zeta::<f64>(2.0, -0.5).expect("hz"),
            4.0 + PI * PI / 2.0,
            1e-15,
        );
    }

    #[test]
    fn test_hurwitz_zeta_consistency() {
        let s = 3.5;
        let hz_s_1 = hurwitz_zeta::<f64>(s, 1.0).expect("hz");
        let z_s = zeta::<f64>(s).expect("zeta");
        assert_rel(hz_s_1, z_s, 2e-16);
        // ζ(s, 2) = ζ(s) − 1
        let hz_s_2 = hurwitz_zeta::<f64>(s, 2.0).expect("hz");
        let zc_s = zetac::<f64>(s).expect("zetac");
        assert_rel(hz_s_2, zc_s, 1e-15);
    }

    #[test]
    fn test_zetac_consistency() {
        let s = 3.5;
        let zc_s = zetac::<f64>(s).expect("zetac");
        let z_s = zeta::<f64>(s).expect("zeta");
        assert_rel(zc_s, z_s - 1.0, 1e-15);
        // for large s, zetac keeps relative accuracy where zeta − 1 is 0
        let zc_large = zetac::<f64>(60.0).expect("zetac(60)");
        assert_rel(zc_large, 8.673_617_380_119_933e-19, 1e-15);
    }

    #[test]
    fn test_f32_inputs() {
        let z2 = zeta::<f32>(2.0).expect("zeta f32");
        assert_eq!(z2, (PI * PI / 6.0) as f32);
        let zc = zetac::<f32>(30.0).expect("zetac f32");
        assert_eq!(zc, 9.313_274_324_196_682e-10_f64 as f32);
    }
}
