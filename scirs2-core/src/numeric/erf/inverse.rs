//! Inverse error functions and the standard-normal quantile.
//!
//! Re-exported from [`crate::numeric::erf`]; see the accuracy table there.
//!
//! # Method
//!
//! Every function is reduced to one of two exactly-posed sub-problems, chosen
//! so that the quantity that matters is never formed by a cancelling
//! subtraction:
//!
//! * **centre** -- solve `erf(w) = y` for `|y| <= 0.85`, where `y` is held as
//!   an exact double-double (`y = 2p - 1` for [`norm_ppf`], `y = 1 - x` for
//!   [`erfcinv`]).  The starting value is the central rational of Wichura's
//!   AS241 (PPND16, relative error ~1e-16) evaluated at `q = y/2`; one Newton
//!   step on `erf(w) - y` (residual formed against the exact double-double,
//!   using the < 1 ulp `libm::erf`) then removes the rounding error of the
//!   rational.  For `|y| < 2^-30` the Maclaurin term `w = y sqrt(pi)/2` is
//!   already exact to double precision and is used directly.
//! * **tail** -- solve `erfc(w) = e` for `0 < e < 0.15`, where `e` is exact
//!   (`2p`, `2(1 - p)`, `1 - |y|`, `x` or `2 - x`, all of which are computed
//!   without rounding).  The starting value is AS241's tail rational at
//!   `r = sqrt(-ln(e/2))`; one Newton step on `ln erfc(w) - ln e`, written as
//!   `ln erfcx(w) - w^2 - ln e` with `w^2` split exactly, follows.  `erfcx`
//!   never underflows, so this stays accurate for subnormal `e`.
//!
//! The standard-normal results are `sqrt(2) w`, multiplied with a
//! double-double `sqrt(2)`.

use super::{erf, erfc, via_f64};
use num_traits::Float;

/// `sqrt(2)` rounded to binary64 (high part of a double-double).
const SQRT_2_HI: f64 = core::f64::consts::SQRT_2;
/// `sqrt(2) - SQRT_2_HI` (mpmath, 50 digits).
const SQRT_2_LO: f64 = -9.667_293_313_452_913e-17;
/// `1/sqrt(2)` (starting values only).
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
/// `sqrt(pi)/2` rounded to binary64 (high part of a double-double).
const HALF_SQRT_PI_HI: f64 = 0.886_226_925_452_758;
/// `sqrt(pi)/2 - HALF_SQRT_PI_HI` (mpmath, 50 digits).
const HALF_SQRT_PI_LO: f64 = -3.833_293_249_912_899_3e-17;
/// `sqrt(pi)`.
const SQRT_PI: f64 = 1.772_453_850_905_516;
/// Below this `|y|`, `erfinv(y) = y sqrt(pi)/2 (1 + pi y^2/12 + ...)` equals
/// its first term to within 3e-19 relative.
const ERFINV_TINY: f64 = 9.313_225_746_154_785e-10; // 2^-30
/// Centre / tail switch in the erf variable (`|q| = |p - 1/2| = 0.425`, AS241).
const CENTRAL_MAX: f64 = 0.85;
/// The same switch in the erfc variable (`e = 1 - 0.85`).
const TAIL_MAX: f64 = 0.15;
/// Above this `erfcx` uses its asymptotic series instead of `erfc * exp(x^2)`.
const ERFCX_ASYMPTOTIC_MIN: f64 = 12.0;

// ---------------------------------------------------------------------------
// Wichura, "Algorithm AS 241: The percentage points of the normal
// distribution", Applied Statistics 37 (1988) 477-484, PPND16.
// Coefficients are listed from the constant term upwards.
// ---------------------------------------------------------------------------

#[allow(clippy::excessive_precision)]
const AS241_A: [f64; 8] = [
    3.387_132_872_796_366_608_0e0,
    1.331_416_678_917_843_774_5e2,
    1.971_590_950_306_551_442_7e3,
    1.373_169_376_550_946_112_5e4,
    4.592_195_393_154_987_145_7e4,
    6.726_577_092_700_870_085_3e4,
    3.343_057_558_358_812_810_5e4,
    2.509_080_928_730_122_672_7e3,
];
#[allow(clippy::excessive_precision)]
const AS241_B: [f64; 8] = [
    1.0,
    4.231_333_070_160_091_125_2e1,
    6.871_870_074_920_579_083_0e2,
    5.394_196_021_424_751_107_7e3,
    2.121_379_430_158_659_586_7e4,
    3.930_789_580_009_271_061_0e4,
    2.872_908_573_572_194_267_4e4,
    5.226_495_278_852_854_561_0e3,
];
#[allow(clippy::excessive_precision)]
const AS241_C: [f64; 8] = [
    1.423_437_110_749_683_577_34e0,
    4.630_337_846_156_545_295_90e0,
    5.769_497_221_460_691_405_50e0,
    3.647_848_324_763_204_605_04e0,
    1.270_458_252_452_368_382_58e0,
    2.417_807_251_774_506_117_70e-1,
    2.272_384_498_926_918_458_33e-2,
    7.745_450_142_783_414_076_40e-4,
];
#[allow(clippy::excessive_precision)]
const AS241_D: [f64; 8] = [
    1.0,
    2.053_191_626_637_758_821_87e0,
    1.676_384_830_183_803_849_40e0,
    6.897_673_349_851_000_045_50e-1,
    1.481_039_764_274_800_745_90e-1,
    1.519_866_656_361_645_719_66e-2,
    5.475_938_084_995_344_946_00e-4,
    1.050_750_071_644_416_843_24e-9,
];
#[allow(clippy::excessive_precision)]
const AS241_E: [f64; 8] = [
    6.657_904_643_501_103_777_20e0,
    5.463_784_911_164_114_369_90e0,
    1.784_826_539_917_291_335_80e0,
    2.965_605_718_285_048_912_30e-1,
    2.653_218_952_657_612_309_30e-2,
    1.242_660_947_388_078_438_60e-3,
    2.711_555_568_743_487_578_15e-5,
    2.010_334_399_292_288_132_65e-7,
];
#[allow(clippy::excessive_precision)]
const AS241_F: [f64; 8] = [
    1.0,
    5.998_322_065_558_879_376_90e-1,
    1.369_298_809_227_358_053_10e-1,
    1.487_536_129_085_061_485_25e-2,
    7.868_691_311_456_132_591_00e-4,
    1.846_318_317_510_054_681_80e-5,
    1.421_511_758_316_445_888_70e-7,
    2.044_263_103_389_939_785_64e-15,
];

/// Horner evaluation of `c[0] + c[1] x + ... + c[7] x^7`.
#[inline]
fn poly8(c: &[f64; 8], x: f64) -> f64 {
    let mut acc = c[7];
    for &ci in c[..7].iter().rev() {
        acc = acc * x + ci;
    }
    acc
}

/// AS241 central branch: `Phi^{-1}(1/2 + q)` for `|q| <= 0.425`.
#[inline]
fn as241_central(q: f64) -> f64 {
    let r = 0.180_625 - q * q;
    q * poly8(&AS241_A, r) / poly8(&AS241_B, r)
}

/// AS241 tail branches: `Phi^{-1}(1 - t) > 0` given `r = sqrt(-ln t)`, `r >= 1.6`.
#[inline]
fn as241_tail(r: f64) -> f64 {
    if r <= 5.0 {
        let s = r - 1.6;
        poly8(&AS241_C, s) / poly8(&AS241_D, s)
    } else {
        let s = r - 5.0;
        poly8(&AS241_E, s) / poly8(&AS241_F, s)
    }
}

// ---------------------------------------------------------------------------
// Exact helpers
// ---------------------------------------------------------------------------

/// `a - b` as an unevaluated sum `hi + lo` (exact; Knuth's TwoSum).
#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let hi = a - b;
    let bb = hi - a;
    let lo = (a - (hi - bb)) - (b + bb);
    (hi, lo)
}

/// `x^2` as `hi + lo` with `hi = fl(x^2)` (exact via FMA).
#[inline]
fn square_split(x: f64) -> (f64, f64) {
    let hi = x * x;
    (hi, libm::fma(x, x, -hi))
}

/// `exp(-x^2)` without the `x^2 eps` error of `exp(-fl(x^2))`.
#[inline]
fn exp_neg_x2(x: f64) -> f64 {
    let (hi, lo) = square_split(x);
    libm::exp(-hi) * (1.0 - lo)
}

/// `sqrt(2) * w` with a double-double `sqrt(2)` (one rounding).
#[inline]
fn mul_sqrt_2(w: f64) -> f64 {
    libm::fma(w, SQRT_2_HI, w * SQRT_2_LO)
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) erfc(x)` for
/// `x >= 0.5` (a few ulp relative; never underflows).
fn erfcx_pos(x: f64) -> f64 {
    if x < ERFCX_ASYMPTOTIC_MIN {
        let (hi, lo) = square_split(x);
        return erfc(x) * (libm::exp(hi) * (1.0 + lo));
    }
    // erfcx(x) ~ 1/(x sqrt pi) * sum_{n>=0} (-1)^n (2n-1)!! / (2x^2)^n.  For
    // x >= 12 the terms keep decreasing until n ~ x^2 >= 144, far past double
    // precision.
    let inv = 1.0 / (x * SQRT_PI);
    if x > 1e8 {
        return inv;
    }
    let w = 1.0 / (2.0 * x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..60_i32 {
        term *= -f64::from(2 * n - 1) * w;
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    inv * sum
}

// ---------------------------------------------------------------------------
// The two kernels
// ---------------------------------------------------------------------------

/// Solve `erf(w) = y_hi + y_lo` for `|y_hi + y_lo| <= 0.85`
/// (`y_lo` at most half an ulp of `y_hi`).
fn erfinv_central(y_hi: f64, y_lo: f64) -> f64 {
    if y_hi.abs() < ERFINV_TINY {
        // erfinv(y) = (sqrt(pi)/2) y (1 + O(y^2)); keeps the sign of a zero.
        return libm::fma(
            y_hi,
            HALF_SQRT_PI_HI,
            y_hi * HALF_SQRT_PI_LO + y_lo * HALF_SQRT_PI_HI,
        );
    }
    let w = as241_central(0.5 * y_hi) * FRAC_1_SQRT_2;
    // Newton on erf(w) - y.  erf(w) and y agree to ~1e-16 relative, so the
    // subtraction is exact; the step only removes the rounding error of the
    // rational (the quadratic term is ~1e-32).
    let residual = (erf(w) - y_hi) - y_lo;
    w - residual / (core::f64::consts::FRAC_2_SQRT_PI * exp_neg_x2(w))
}

/// Solve `erfc(w) = e` for `0 < e < 0.15` (result `w > 1`).
fn erfcinv_tail(e: f64) -> f64 {
    let ln_e = libm::log(e);
    // r = sqrt(-ln t) with t = e/2; ln t formed as ln e - ln 2 so that a
    // subnormal e does not lose its last bit to the halving.
    let r = libm::sqrt(core::f64::consts::LN_2 - ln_e);
    let w = as241_tail(r) * FRAC_1_SQRT_2;
    // Newton on h(w) = ln erfc(w) - ln e = ln erfcx(w) - w^2 - ln e;
    // h'(w) = -(2/sqrt pi) / erfcx(w).
    let ecx = erfcx_pos(w);
    let (hi, lo) = square_split(w);
    let h = ((-ln_e - hi) - lo) + libm::log(ecx);
    w + h * (0.5 * SQRT_PI) * ecx
}

// ---------------------------------------------------------------------------
// f64
// ---------------------------------------------------------------------------

/// Inverse error function: the `x` with `erf(x) = y`, for `y` in `[-1, 1]`.
///
/// Relative error below 1e-15 over the whole domain, including tiny `|y|`
/// (where `erfinv(y) ~= y sqrt(pi)/2`) and `|y|` within a few ulp of 1 (where
/// `1 - |y|` is formed exactly).
///
/// `erfinv(+-0) = +-0`, `erfinv(+-1) = +-inf`, `|y| > 1` or NaN gives NaN.
///
/// # Examples
///
/// ```
/// use scirs2_core::numeric::erf::{erf, erfinv};
///
/// assert!((erfinv(0.5) - 0.476_936_276_204_469_9).abs() < 1e-16);
/// // 1 - 2^-52: the tail is exact, no `1 - y` cancellation.
/// let x = erfinv(1.0 - f64::EPSILON);
/// assert!((x - 5.805_018_683_193_453).abs() < 1e-15 * x);
/// assert!((erfinv(1e-300) - 8.862_269_254_527_58e-301).abs() < 1e-315);
/// assert_eq!(erfinv(1.0), f64::INFINITY);
/// assert!(erfinv(1.5).is_nan());
/// assert!((erf(erfinv(-0.3)) + 0.3).abs() < 1e-16);
/// ```
pub fn erfinv(y: f64) -> f64 {
    let a = y.abs();
    if a.is_nan() || a > 1.0 {
        return f64::NAN;
    }
    if a == 1.0 {
        return f64::INFINITY.copysign(y);
    }
    if a == 0.0 {
        return y; // keeps the sign of zero
    }
    if a <= CENTRAL_MAX {
        erfinv_central(y, 0.0)
    } else {
        // 1 - a is exact for a in [1/2, 1] (Sterbenz).
        erfcinv_tail(1.0 - a).copysign(y)
    }
}

/// Inverse complementary error function: the `x` with `erfc(x) = x_in`, for
/// `x_in` in `[0, 2]`.
///
/// Relative error below 1e-15 for `x` from the subnormal range up to
/// `2 - 2^-52`.  Around `x = 1`, where the result crosses zero, `1 - x` is
/// carried as an exact double-double, so the result stays *relatively*
/// accurate there too (only `erfcinv(1) = 0` itself is exact zero).
///
/// `erfcinv(0) = +inf`, `erfcinv(1) = 0`, `erfcinv(2) = -inf`; outside
/// `[0, 2]` or NaN gives NaN.
///
/// # Examples
///
/// ```
/// use scirs2_core::numeric::erf::{erfc, erfcinv};
///
/// assert!((erfcinv(1e-20) - 6.601_580_622_355_143).abs() < 1e-15 * 6.6);
/// assert!((erfcinv(0.5) - 0.476_936_276_204_469_9).abs() < 1e-16);
/// assert!((erfcinv(1.5) + 0.476_936_276_204_469_9).abs() < 1e-16);
/// assert_eq!(erfcinv(1.0), 0.0);
/// assert_eq!(erfcinv(0.0), f64::INFINITY);
/// assert!(erfcinv(-0.1).is_nan());
/// // Round trip (erfc has relative condition number 2x^2 ~= 1373 here).
/// let x = erfcinv(1e-300);
/// assert!(((erfc(x) - 1e-300) / 1e-300).abs() < 1e-12);
/// ```
pub fn erfcinv(x: f64) -> f64 {
    if x.is_nan() || !(0.0..=2.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x == 2.0 {
        return f64::NEG_INFINITY;
    }
    if x < TAIL_MAX {
        erfcinv_tail(x)
    } else if x > 2.0 - TAIL_MAX {
        // 2 - x is exact for x in [1, 2] (Sterbenz).
        -erfcinv_tail(2.0 - x)
    } else {
        let (y_hi, y_lo) = two_diff(1.0, x);
        if y_hi == 0.0 {
            return 0.0;
        }
        erfinv_central(y_hi, y_lo)
    }
}

/// Standard normal quantile (percent-point function) `Phi^{-1}(p)`, the
/// inverse of [`norm_cdf`](super::norm_cdf); SciPy's `ndtri` / `norm.ppf`.
///
/// Relative error below 1e-15 for every `p` from the subnormal range up to
/// `1 - 2^-53`, including `p = 1/2 +- tiny` (where `p - 1/2` is formed
/// exactly and the result keeps full relative accuracy).  For upper-tail
/// probabilities use [`norm_isf`], which never forms `1 - p`.
///
/// `norm_ppf(0) = -inf`, `norm_ppf(1/2) = 0`, `norm_ppf(1) = +inf`; outside
/// `[0, 1]` or NaN gives NaN.
///
/// # Examples
///
/// ```
/// use scirs2_core::numeric::erf::{norm_cdf, norm_ppf};
///
/// // (the doubles nearest 0.975 and 0.025 are not exactly symmetric)
/// assert!((norm_ppf(0.975) - 1.959_963_984_540_053_9).abs() < 4e-16);
/// assert!((norm_ppf(0.025) + 1.959_963_984_540_054_2).abs() < 4e-16);
/// assert!((norm_ppf(1e-300) + 37.047_096_299_361_2).abs() < 1e-13);
/// // Near 1/2 the relative accuracy is kept: p = 0.5 + 2^-53.
/// let x = norm_ppf(0.5 + f64::EPSILON / 2.0);
/// assert!((x - 2.782_916_424_671_767e-16).abs() < 1e-15 * x);
/// assert_eq!(norm_ppf(0.5), 0.0);
/// assert_eq!(norm_ppf(0.0), f64::NEG_INFINITY);
/// assert!(norm_ppf(1.5).is_nan());
/// assert!((norm_cdf(norm_ppf(0.3)) - 0.3).abs() < 1e-16);
/// ```
pub fn norm_ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p < 0.5 * TAIL_MAX {
        // 2p is exact (also for subnormal p).
        -mul_sqrt_2(erfcinv_tail(2.0 * p))
    } else if p > 1.0 - 0.5 * TAIL_MAX {
        // 1 - p is exact for p in [1/2, 1].
        mul_sqrt_2(erfcinv_tail(2.0 * (1.0 - p)))
    } else {
        let (q_hi, q_lo) = two_diff(p, 0.5);
        if q_hi == 0.0 {
            return 0.0;
        }
        // y = 2p - 1 = 2q, doubled exactly.
        mul_sqrt_2(erfinv_central(2.0 * q_hi, 2.0 * q_lo))
    }
}

/// Standard normal inverse survival function `Phi^{-1}(1 - p)`, the inverse
/// of [`norm_sf`](super::norm_sf); SciPy's `norm.isf`.
///
/// Computed as `-norm_ppf(p)` (exact by symmetry), so `1 - p` is never formed
/// and upper-tail probabilities such as `1e-20` keep full relative accuracy
/// (`norm_ppf(1.0 - 1e-20)` is just `norm_ppf(1.0) = inf`).
///
/// `norm_isf(0) = +inf`, `norm_isf(1/2) = 0`, `norm_isf(1) = -inf`; outside
/// `[0, 1]` or NaN gives NaN.
///
/// # Examples
///
/// ```
/// use scirs2_core::numeric::erf::{norm_isf, norm_sf};
///
/// assert!((norm_isf(0.025) - 1.959_963_984_540_054_2).abs() < 4e-16);
/// assert!((norm_isf(1e-20) - 9.262_340_089_798_408).abs() < 1e-14);
/// // Round trip: norm_sf has relative condition number x^2 ~= 86 here, so
/// // half an ulp in the quantile alone moves the probability by ~1e-14.
/// assert!(((norm_sf(norm_isf(1e-20)) - 1e-20) / 1e-20).abs() < 1e-13);
/// assert_eq!(norm_isf(0.0), f64::INFINITY);
/// assert_eq!(norm_isf(1.0), f64::NEG_INFINITY);
/// ```
pub fn norm_isf(p: f64) -> f64 {
    let x = norm_ppf(p);
    if x == 0.0 {
        // norm_isf(1/2) = +0 (as SciPy), not -0.
        0.0
    } else {
        -x
    }
}

// ---------------------------------------------------------------------------
// f32
// ---------------------------------------------------------------------------

/// [`erfinv`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn erfinv_f32(y: f32) -> f32 {
    erfinv(f64::from(y)) as f32
}

/// [`erfcinv`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn erfcinv_f32(x: f32) -> f32 {
    erfcinv(f64::from(x)) as f32
}

/// [`norm_ppf`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn norm_ppf_f32(p: f32) -> f32 {
    norm_ppf(f64::from(p)) as f32
}

/// [`norm_isf`] for `f32` (evaluated in `f64`, rounded once).
#[inline]
pub fn norm_isf_f32(p: f32) -> f32 {
    norm_isf(f64::from(p)) as f32
}

// ---------------------------------------------------------------------------
// Generic over num_traits::Float
// ---------------------------------------------------------------------------

/// [`erfinv`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn erfinv_generic<F: Float>(y: F) -> F {
    via_f64(y, erfinv)
}

/// [`erfcinv`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn erfcinv_generic<F: Float>(x: F) -> F {
    via_f64(x, erfcinv)
}

/// [`norm_ppf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn norm_ppf_generic<F: Float>(p: F) -> F {
    via_f64(p, norm_ppf)
}

/// [`norm_isf`] for any [`Float`] type (evaluated in `f64`).
#[inline]
pub fn norm_isf_generic<F: Float>(p: F) -> F {
    via_f64(p, norm_isf)
}
