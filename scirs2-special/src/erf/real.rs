//! Double-precision kernels for the real error-function family.
//!
//! All public generic functions in [`crate::erf`] route through these `f64`
//! kernels (an `f32` argument is widened exactly, evaluated in `f64` and
//! rounded once, which gives correctly-rounded-or-faithful `f32` results).
//!
//! | kernel        | method                                                              |
//! |---------------|---------------------------------------------------------------------|
//! | `erf`, `erfc` | `libm::erf` / `libm::erfc` (FreeBSD / Sun fdlibm, < 1 ulp)           |
//! | `erfcx`       | `erfc(x)·exp(x²)` with x² split exactly (hi + lo) for x < 12,       |
//! |               | asymptotic series for x ≥ 12, reflection `2·exp(x²) - erfcx(-x)`     |
//! | `dawsn`       | all-positive Maclaurin series of `exp(x²)·D(x)` times `exp(-x²)`     |
//! |               | (same rounded x² in both factors so their rounding cancels) for      |
//! |               | |x| < 6.5, asymptotic series beyond                                  |
//! | `erfi`        | series for |x| < 1, `(2/√π)·exp(x²)·D(x)` beyond                     |
//! | `erfinv`, `erfcinv`, `ndtri` | `scirs2_core::numeric::erf::{erfinv, erfcinv, norm_ppf}` |
//! | `ndtr`        | `scirs2_core::numeric::erf::norm_cdf` (rounding of x/√2 corrected)  |
//! | `log_ndtr`    | `ln_1p(-norm_sf(x))` (x > 0), `ln norm_cdf(x)` (-20 ≤ x ≤ 0),         |
//! |               | `ln erfcx(-x/√2) - ln 2 - x²/2` with x²/2 split exactly (x < -20)    |
//!
//! Every kernel is also correct at the ends of the double range: no `x·x`
//! overflow turns into a wrong-signed infinity or NaN for |x| > 1.34e154.

use std::f64::consts::{FRAC_2_SQRT_PI, LN_2};

/// 1/√π.
const FRAC_1_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// √π.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Below this the series for `dawsn` is used, above it the asymptotic series.
const DAWSN_SERIES_MAX: f64 = 6.5;

/// Above this `erfcx` uses its asymptotic series instead of `erfc·exp(x²)`.
const ERFCX_ASYMPTOTIC_MIN: f64 = 12.0;

/// x² as an unevaluated sum `hi + lo` with `hi = fl(x²)` (exact via FMA).
#[inline]
fn square_split(x: f64) -> (f64, f64) {
    let hi = x * x;
    let lo = x.mul_add(x, -hi);
    (hi, lo)
}

/// `exp(x²)` without the `x²·eps` error of `exp(fl(x²))`; +∞ once x² is
/// beyond the exp range (also for |x| > 1.34e154, where fl(x²) = +∞ and the
/// FMA low part would be −∞).
#[inline]
pub(crate) fn exp_x2(x: f64) -> f64 {
    let (hi, lo) = square_split(x);
    if hi > 1500.0 || hi.is_nan() {
        return if x.is_nan() { f64::NAN } else { f64::INFINITY };
    }
    hi.exp() * (1.0 + lo)
}

/// `exp(-x²)` without the `x²·eps` error of `exp(-fl(x²))`; 0 once x² is
/// beyond the exp range.
#[inline]
pub(crate) fn exp_neg_x2(x: f64) -> f64 {
    let (hi, lo) = square_split(x);
    if hi > 1500.0 || hi.is_nan() {
        return if x.is_nan() { f64::NAN } else { 0.0 };
    }
    (-hi).exp() * (1.0 - lo)
}

/// Error function.
#[inline]
pub(crate) fn erf_f64(x: f64) -> f64 {
    libm::erf(x)
}

/// Complementary error function.
#[inline]
pub(crate) fn erfc_f64(x: f64) -> f64 {
    libm::erfc(x)
}

/// Scaled complementary error function `erfcx(x) = exp(x²)·erfc(x)`.
pub(crate) fn erfcx_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if x == f64::NEG_INFINITY {
            return f64::INFINITY;
        }
        // erfcx(x) = 2·exp(x²) - erfcx(-x); erfcx(-x) <= 1 <= exp(x²), so the
        // subtraction loses at most one bit.
        return 2.0 * exp_x2(x) - erfcx_f64(-x);
    }
    if x < ERFCX_ASYMPTOTIC_MIN {
        return erfc_f64(x) * exp_x2(x);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    // erfcx(x) ~ 1/(x√π) · Σ_{n≥0} (-1)ⁿ (2n-1)!! / (2x²)ⁿ.  For x ≥ 12 the
    // terms decrease until n ≈ x² ≥ 144, far past double precision.
    // (1/√π)/x: one rounding, and no overflow of x√π near f64::MAX (the
    // result is then subnormal, e.g. erfcx(1.7e308) = 3.3e-309).
    let inv = FRAC_1_SQRT_PI / x;
    if x > 1e8 {
        return inv;
    }
    let w = 1.0 / (2.0 * x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..60 {
        term *= -f64::from(2 * n - 1) * w;
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    inv * sum
}

/// `Σ_{n≥0} s^n / (n! (2n+1))` for `s = x²` (≥ 0), the all-positive series of
/// `(√π/2)·erfi(x)/x = exp(x²)·D(x)/x`.
fn positive_series(s: f64) -> f64 {
    let mut term = 1.0; // sⁿ / n!
    let mut sum = 1.0;
    let mut n = 1u32;
    loop {
        term *= s / f64::from(n);
        let contrib = term / f64::from(2 * n + 1);
        sum += contrib;
        if contrib <= 1e-17 * sum || n > 400 {
            break;
        }
        n += 1;
    }
    sum
}

/// Dawson's integral `D(x) = exp(-x²) ∫₀ˣ exp(t²) dt` for `x ≥ 0`.
fn dawsn_pos(x: f64) -> f64 {
    if x < DAWSN_SERIES_MAX {
        // Use the *same* rounded s in both factors: the result is then
        // D(√s)·(x/√s), and D is insensitive to that relative perturbation,
        // whereas exp(-s) and the series individually have relative
        // sensitivity s to the rounding of s.
        let s = x * x;
        return x * ((-s).exp() * positive_series(s));
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    // D(x) ~ 1/(2x) · Σ_{n≥0} (2n-1)!! / (2x²)ⁿ, smallest term ~ exp(-x²).
    let half_inv = 0.5 / x;
    if x > 1e8 {
        return half_inv;
    }
    let w = 1.0 / (2.0 * x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..80 {
        let next = term * f64::from(2 * n - 1) * w;
        if next >= term {
            break;
        }
        term = next;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    half_inv * sum
}

/// Dawson's integral.
pub(crate) fn dawsn_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let d = dawsn_pos(x.abs());
    if x < 0.0 {
        -d
    } else {
        d
    }
}

/// Imaginary error function `erfi(x) = -i·erf(ix) = (2/√π) ∫₀ˣ exp(t²) dt`.
pub(crate) fn erfi_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let a = x.abs();
    let r = if a < 1.0 {
        FRAC_2_SQRT_PI * a * positive_series(a * a)
    } else if a > 40.0 {
        // erfi(x) ≈ exp(x²)/(x√π) overflows from |x| ≈ 26.7 on; above 40 the
        // split below would also meet fl(x²) = +∞ for |x| > 1.34e154
        f64::INFINITY
    } else {
        let d = dawsn_pos(a);
        let (hi, lo) = square_split(a);
        if hi < 700.0 {
            FRAC_2_SQRT_PI * d * (hi.exp() * (1.0 + lo))
        } else {
            // exp(x²) alone may overflow although erfi(x) ≈ exp(x²)/(x√π)
            // is still finite: apply exp(hi/2) twice around the small factor
            // (hi/2 is exact, so no argument rounding is introduced).
            let half = (0.5 * hi).exp();
            ((half * (FRAC_2_SQRT_PI * d)) * half) * (1.0 + lo)
        }
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// Inverse error function: `scirs2_core::numeric::erf::erfinv` (Wichura
/// AS241 start + one Newton step; ≤ 2.2e-16 relative vs mpmath).  The crate
/// used to carry its own Newton kernel; on a 6,800-point grid (|p| from
/// 1e-300 to 1 − 1e-16) both stay below 4e-16 for every normal p (subnormal
/// p only keep the subnormal precision), so the core kernel is the single
/// implementation.
#[inline]
pub(crate) fn erfinv_f64(p: f64) -> f64 {
    scirs2_core::numeric::erf::erfinv(p)
}

/// Inverse complementary error function:
/// `scirs2_core::numeric::erf::erfcinv` (measured 2.2e-16 relative over
/// q from 5e-324 to 2 − 1e-16; the former local kernel reached 3.1e-16).
#[inline]
pub(crate) fn erfcinv_f64(q: f64) -> f64 {
    scirs2_core::numeric::erf::erfcinv(q)
}

/// `ln Φ(x)` where `Φ` is the standard normal CDF.
///
/// * x > 0: `ln_1p(-Q(x))` with the upper tail `Q = norm_sf(x)` (relatively
///   accurate, so the result keeps its digits down to −Q ≈ −1e-308);
/// * −20 ≤ x ≤ 0: `ln Φ(x)` with `Φ = norm_cdf(x)` (|ln Φ| ≥ ln 2, so the
///   few-ulp relative error of Φ becomes a smaller relative error of ln Φ);
/// * x < −20: `ln erfcx(t) − ln 2 − x²/2` with t = −x/√2 and x²/2 split
///   exactly as hi + lo (erfcx is insensitive to the rounding of t); −∞ once
///   x²/2 overflows (|x| > 1.9e154).
pub(crate) fn log_ndtr_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 {
        return (-ndtr_upper(x)).ln_1p();
    }
    if x >= -20.0 {
        return ndtr_f64(x).ln();
    }
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let h = 0.5 * x; // exact
    let hi = h * x;
    if hi.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let lo = h.mul_add(x, -hi);
    erfcx_f64(-x * std::f64::consts::FRAC_1_SQRT_2).ln() - LN_2 - lo - hi
}

/// Standard normal CDF `Φ(x)`: `scirs2_core::numeric::erf::norm_cdf`
/// (`erfc(-x/√2)/2` with the rounding of `x/√2` corrected, a few ulp
/// relative in both tails).
#[inline]
pub(crate) fn ndtr_f64(x: f64) -> f64 {
    scirs2_core::numeric::erf::norm_cdf(x)
}

/// Upper tail `Q(x) = 1 − Φ(x)` (`scirs2_core::numeric::erf::norm_sf`).
#[inline]
fn ndtr_upper(x: f64) -> f64 {
    scirs2_core::numeric::erf::norm_sf(x)
}

/// Standard normal quantile `Φ⁻¹(p)`: `scirs2_core::numeric::erf::norm_ppf`
/// (measured 2.6e-16 relative over p from 5e-324 to 1 − 1e-16; the former
/// `−√2·erfcinv(2p)` reached 3.5e-16).
#[inline]
pub(crate) fn ndtri_f64(p: f64) -> f64 {
    scirs2_core::numeric::erf::norm_ppf(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_x2_split_is_consistent() {
        for &x in &[0.0, 0.5, 3.0, 10.0, 26.0] {
            let rel = (exp_x2(x) * exp_neg_x2(x) - 1.0).abs();
            assert!(rel < 4.0 * f64::EPSILON, "x={x} rel={rel:e}");
        }
    }

    #[test]
    fn inverse_round_trips() {
        for &p in &[1e-300, 1e-8, 0.25, 0.5, 0.75, 0.999_999, 1.0 - 1e-15] {
            let x = erfinv_f64(p);
            let back = erf_f64(x);
            assert!(
                (back - p).abs() <= 2.0 * f64::EPSILON * p,
                "p={p} back={back}"
            );
        }
        for &q in &[5e-324, 1e-300, 1e-20, 0.3, 1.0, 1.7, 2.0 - 1e-15] {
            let x = erfcinv_f64(q);
            let back = erfc_f64(x);
            assert!(
                (back - q).abs() <= 1e-14 * q + 1e-323,
                "q={q} x={x} back={back}"
            );
        }
    }
}
