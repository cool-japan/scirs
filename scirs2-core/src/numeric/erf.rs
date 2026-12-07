//! Accurate scalar error functions, their inverses, and standard-normal
//! distribution helpers.
//!
//! This is the single in-crate home for `erf`, `erfc`, their inverses
//! `erfinv` / `erfcinv`, and the standard normal CDF / survival function / PDF
//! / quantile / inverse survival function.  Every other module of
//! `scirs2-core` that needs one of these scalars calls into here, and
//! downstream SciRS2 crates that cannot depend on `scirs2-special` (or that
//! only need the scalar kernels) should do the same instead of carrying
//! private approximations such as Abramowitz & Stegun 7.1.26 (absolute error
//! ~1.5e-7, and *no* relative accuracy at all in the tails), Acklam's inverse
//! normal (relative error ~1.2e-9) or the A&S 26.2.23 / "2.515517" formula
//! (absolute error 4.5e-4).
//!
//! # Accuracy
//!
//! | function | method | accuracy (f64) |
//! |---|---|---|
//! | [`erf`], [`erfc`] | `libm::erf` / `libm::erfc` (fdlibm) | < 1 ulp |
//! | [`norm_cdf`], [`norm_sf`] | `0.5 * erfc(-+x/sqrt 2)` with the rounding error of `x/sqrt 2` corrected to first order | a few ulp relative, in **both** tails, down to the subnormal range |
//! | [`norm_pdf`] | `exp(-x^2/2)/sqrt(2 pi)` with `x^2` split exactly via FMA | a few ulp relative |
//! | [`mills_ratio`] | `norm_sf / norm_pdf` below 6, Laplace's continued fraction above | a few ulp relative |
//! | [`erfinv`], [`erfcinv`] | Wichura AS241 start + one Newton step on `erf(w) - y` (centre, `y` exact double-double) or on `ln erfcx(w) - w^2 - ln e` (tails, `e` exact) | <= 2.2e-16 relative vs mpmath, `|y|` / `x` from 1e-300 (and subnormals) to within 1 ulp of the poles |
//! | [`norm_ppf`], [`norm_isf`] | `+-sqrt(2) * erf(c)inv` on exactly formed `2p - 1` / `2p` / `2(1 - p)`; `norm_isf(p) = -norm_ppf(p)` | <= 2.6e-16 relative vs mpmath, `p` from 5e-324 to `1 - 2^-53`, including `p = 1/2 +- 2^-k` |
//!
//! `norm_cdf(x)` is deliberately **not** computed as `0.5 * (1 + erf(x/sqrt 2))`:
//! that formula cancels catastrophically for `x <~ -5` (it returns exactly `0`
//! from `x ~ -8.3` on, while the true value is ~5e-17).  Likewise `norm_sf`
//! keeps full relative accuracy for large positive `x`.
//!
//! On the inverse side the same rule holds: `norm_ppf(p)` is **not**
//! `sqrt(2) * erfinv(2p - 1)` (which loses everything below `p ~ 1e-16`), and
//! `erfcinv(x)` is **not** `erfinv(1 - x)`.  For an upper-tail probability
//! `p` use `norm_isf(p)`, never `norm_ppf(1 - p)` (`1 - 1e-20` rounds to `1`).
//!
//! The `_f32` twins use `libm::erff` / `libm::erfcf` for `erf` / `erfc`; all
//! other `_f32` twins evaluate in `f64` and round once.  The `_generic`
//! variants accept any [`num_traits::Float`] type, evaluate in `f64` and
//! convert back (returning NaN if a conversion is impossible); they exist so
//! that generic code bounded only by `Float` can migrate without new trait
//! bounds.
//!
//! Further special functions of the family (`erfcx`, `erfi`, Dawson's
//! integral, complex arguments, `log_ndtr`) live in `scirs2-special`.
//!
//! # Examples
//!
//! ```
//! use scirs2_core::numeric::erf::{erf, erfc, norm_cdf, norm_pdf, norm_sf};
//!
//! assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-16);
//! assert!((erfc(5.0) - 1.537_459_794_428_034_8e-12).abs() < 1e-27);
//! // Lower tail keeps relative accuracy (the naive 1+erf form returns 0 here).
//! let p = norm_cdf(-10.0);
//! assert!((p - 7.619_853_024_160_527e-24).abs() < 1e-38);
//! assert_eq!(norm_sf(-10.0), norm_cdf(10.0));
//! assert!((norm_pdf(0.0) - 0.398_942_280_401_432_7).abs() < 1e-16);
//! ```
//!
//! Inverses:
//!
//! ```
//! use scirs2_core::numeric::erf::{erfcinv, erfinv, norm_isf, norm_ppf};
//!
//! assert!((norm_ppf(0.975) - 1.959_963_984_540_053_9).abs() < 4e-16);
//! // Upper tail: 5.9978 sigma for p = 1e-9, without forming 1 - p.
//! assert!((norm_isf(1e-9) - 5.997_807_015_007_686).abs() < 1e-14);
//! assert!((erfinv(0.5) - 0.476_936_276_204_469_9).abs() < 1e-16);
//! assert!((erfcinv(1e-20) - 6.601_580_622_355_143).abs() < 1e-14);
//! ```

use num_traits::Float;

/// `1/sqrt(2)` rounded to binary64 (high part of a double-double).
const FRAC_1_SQRT_2_HI: f64 = core::f64::consts::FRAC_1_SQRT_2;
/// `1/sqrt(2) - FRAC_1_SQRT_2_HI` (low part; mpmath, 50 digits).
const FRAC_1_SQRT_2_LO: f64 = -4.833_646_656_726_456_5e-17;
/// `1/sqrt(2 pi)` rounded to binary64.
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

// ---------------------------------------------------------------------------
// f64
// ---------------------------------------------------------------------------

/// Error function `erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt` (< 1 ulp).
///
/// `erf(+-0) = +-0`, `erf(+-inf) = +-1`, `erf(NaN) = NaN`.
#[inline]
pub fn erf(x: f64) -> f64 {
    libm::erf(x)
}

/// Complementary error function `erfc(x) = 1 - erf(x)` (< 1 ulp, relative).
///
/// Accurate for large positive `x` (no cancellation); underflows to
/// subnormals near `x ~ 26.6` and to `0` beyond `x ~ 27.3`.
/// `erfc(+inf) = 0`, `erfc(-inf) = 2`, `erfc(NaN) = NaN`.
#[inline]
pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}

/// `0.5 * erfc(t / sqrt 2)`, with the rounding error of `t / sqrt 2` corrected.
///
/// `z = fl(t / sqrt 2)` differs from the exact quotient by `d`, computed exactly
/// with an FMA plus the low part of `1/sqrt 2`.  Since
/// `erfc(z + d) ~= erfc(z) - d * 2/sqrt(pi) * exp(-z^2)`, applying that term
/// removes the `~2 z^2 * eps` relative error the plain formula would have in
/// the tail (up to ~1.5e-13 near `t = 37`).
#[inline]
fn half_erfc_scaled(t: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 0.0 } else { 1.0 };
    }
    let z = t * FRAC_1_SQRT_2_HI;
    let d = libm::fma(t, FRAC_1_SQRT_2_HI, -z) + t * FRAC_1_SQRT_2_LO;
    let correction = d * core::f64::consts::FRAC_2_SQRT_PI * libm::exp(-z * z);
    0.5 * (libm::erfc(z) - correction)
}

/// Standard normal cumulative distribution function `Phi(x) = P(Z <= x)`.
///
/// Computed as `0.5 * erfc(-x / sqrt 2)`, so the lower tail keeps full
/// relative accuracy (e.g. `norm_cdf(-30) ~= 4.906e-198`).
/// `norm_cdf(-inf) = 0`, `norm_cdf(+inf) = 1`, `norm_cdf(NaN) = NaN`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    half_erfc_scaled(-x)
}

/// Standard normal survival function `1 - Phi(x) = P(Z > x)`.
///
/// Computed as `0.5 * erfc(x / sqrt 2)`, so the upper tail keeps full
/// relative accuracy.  `norm_sf(x) == norm_cdf(-x)` exactly.
/// `norm_sf(-inf) = 1`, `norm_sf(+inf) = 0`, `norm_sf(NaN) = NaN`.
#[inline]
pub fn norm_sf(x: f64) -> f64 {
    half_erfc_scaled(x)
}

/// Standard normal probability density `phi(x) = exp(-x^2/2) / sqrt(2 pi)`.
///
/// `x^2` is split exactly (`x*x = h + l` via FMA) so that the exponent's
/// rounding error does not grow with `x^2`.
/// `norm_pdf(+-inf) = 0`, `norm_pdf(NaN) = NaN`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let h = x * x;
    // exp(-h/2) underflows to zero for h/2 > ~745.2 (also covers |x| = inf).
    if h > 1500.0 {
        return 0.0;
    }
    let l = libm::fma(x, x, -h);
    libm::exp(-0.5 * h) * (1.0 - 0.5 * l) * FRAC_1_SQRT_2PI
}

/// Mills ratio `R(t) = (1 - Phi(t)) / phi(t)` — the upper tail scaled by the
/// density, `sqrt(pi/2) * erfcx(t / sqrt 2)`.
///
/// Finite and accurate to a few ulp for every `t` where the value is
/// representable: for `t < 6` it is the ratio of the tail-accurate
/// [`norm_sf`] and [`norm_pdf`]; beyond, where both underflow long before
/// their ratio does, Laplace's continued fraction
/// `R(t) = 1 / (t + 1 / (t + 2 / (t + 3 / (t + ...))))`, evaluated backwards
/// from depth 50 (truncation error ~1e-30 at `t = 6`, smaller beyond).
/// `R(+inf) = 0`, `R(t) -> +inf` as `t -> -inf`, `R(NaN) = NaN`.
pub fn mills_ratio(t: f64) -> f64 {
    /// Below this the ratio of the two kernels is used; above it the
    /// continued fraction.
    const CONTINUED_FRACTION_MIN: f64 = 6.0;
    if t.is_nan() {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if t < CONTINUED_FRACTION_MIN {
        return norm_sf(t) / norm_pdf(t);
    }
    let mut tail = t;
    let mut k = 50.0_f64;
    while k >= 1.0 {
        tail = t + k / tail;
        k -= 1.0;
    }
    1.0 / tail
}

// ---------------------------------------------------------------------------
// f32
// ---------------------------------------------------------------------------

/// [`erf`] for `f32` (`libm::erff`, < 1 ulp).
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    libm::erff(x)
}

/// [`erfc`] for `f32` (`libm::erfcf`, within 2 ulp).
#[inline]
pub fn erfc_f32(x: f32) -> f32 {
    libm::erfcf(x)
}

/// [`norm_cdf`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn norm_cdf_f32(x: f32) -> f32 {
    norm_cdf(f64::from(x)) as f32
}

/// [`norm_sf`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn norm_sf_f32(x: f32) -> f32 {
    norm_sf(f64::from(x)) as f32
}

/// [`norm_pdf`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn norm_pdf_f32(x: f32) -> f32 {
    norm_pdf(f64::from(x)) as f32
}

// ---------------------------------------------------------------------------
// Generic over num_traits::Float
// ---------------------------------------------------------------------------

#[inline]
fn via_f64<F: Float>(x: F, f: fn(f64) -> f64) -> F {
    match x.to_f64() {
        Some(v) => F::from(f(v)).unwrap_or_else(F::nan),
        None => F::nan(),
    }
}

/// [`erf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn erf_generic<F: Float>(x: F) -> F {
    via_f64(x, erf)
}

/// [`erfc`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn erfc_generic<F: Float>(x: F) -> F {
    via_f64(x, erfc)
}

/// [`norm_cdf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn norm_cdf_generic<F: Float>(x: F) -> F {
    via_f64(x, norm_cdf)
}

/// [`norm_sf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn norm_sf_generic<F: Float>(x: F) -> F {
    via_f64(x, norm_sf)
}

/// [`norm_pdf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn norm_pdf_generic<F: Float>(x: F) -> F {
    via_f64(x, norm_pdf)
}

mod inverse;
pub use inverse::{
    erfcinv, erfcinv_f32, erfcinv_generic, erfinv, erfinv_f32, erfinv_generic, norm_isf,
    norm_isf_f32, norm_isf_generic, norm_ppf, norm_ppf_f32, norm_ppf_generic,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mills_ratio_matches_reference() {
        // mpmath, 50 digits: (1 - ncdf(t)) / npdf(t)
        let cases = [
            (0.0, 1.253_314_137_315_500_3),
            (1.0, 0.655_679_542_418_798_4),
            (5.999, 0.162_403_398_918_817_5),
            (6.0, 0.162_377_660_896_867_45),
            (10.0, 0.099_028_596_471_731_93),
            (38.0, 0.026_297_602_974_252_963),
        ];
        for (t, want) in cases {
            let got = mills_ratio(t);
            assert!(
                ((got - want) / want).abs() < 4e-16,
                "R({t}) = {got}, want {want}"
            );
        }
        // mpmath: R(-3) = 225.33489622034912058
        assert!((mills_ratio(-3.0) / 225.334_896_220_349_12 - 1.0).abs() < 4e-16);
        assert_eq!(mills_ratio(f64::INFINITY), 0.0);
        assert_eq!(mills_ratio(f64::NEG_INFINITY), f64::INFINITY);
        assert!(mills_ratio(f64::NAN).is_nan());
    }

    #[test]
    fn special_values() {
        assert_eq!(erf(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(erf(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
        assert!(erf(f64::NAN).is_nan());
        assert_eq!(erfc(f64::INFINITY), 0.0);
        assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
        assert_eq!(norm_cdf(0.0), 0.5);
        assert_eq!(norm_cdf(-0.0), 0.5);
        assert_eq!(norm_cdf(f64::INFINITY), 1.0);
        assert_eq!(norm_cdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(norm_sf(f64::INFINITY), 0.0);
        assert_eq!(norm_sf(f64::NEG_INFINITY), 1.0);
        assert!(norm_cdf(f64::NAN).is_nan());
        assert!(norm_sf(f64::NAN).is_nan());
        assert_eq!(norm_pdf(f64::INFINITY), 0.0);
        assert_eq!(norm_pdf(f64::NEG_INFINITY), 0.0);
        assert!(norm_pdf(f64::NAN).is_nan());
        assert_eq!(norm_pdf(f64::MAX), 0.0);
        assert_eq!(norm_cdf(f64::MAX), 1.0);
        assert_eq!(norm_cdf(-f64::MAX), 0.0);
    }

    #[test]
    fn symmetry_is_exact() {
        for i in -400..=400 {
            let x = f64::from(i) * 0.1;
            assert_eq!(norm_sf(x).to_bits(), norm_cdf(-x).to_bits());
            assert_eq!(norm_pdf(x).to_bits(), norm_pdf(-x).to_bits());
        }
    }

    #[test]
    fn generic_matches_concrete() {
        assert_eq!(erf_generic(0.5_f64), erf(0.5));
        assert_eq!(norm_cdf_generic(-3.0_f32), norm_cdf_f32(-3.0));
        assert!(erfc_generic(f32::NAN).is_nan());
        assert_eq!(norm_pdf_generic(1.5_f64), norm_pdf(1.5));
        assert_eq!(norm_sf_generic(2.0_f64), norm_sf(2.0));
        assert_eq!(erf_f32(-0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(erfc_f32(f32::NEG_INFINITY), 2.0);
        assert_eq!(norm_sf_f32(f32::INFINITY), 0.0);
        assert_eq!(norm_pdf_f32(0.0), FRAC_1_SQRT_2PI as f32);
    }
}
