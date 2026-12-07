//! Double-precision kernels for the real zeta family.
//!
//! Every public zeta-type function of the crate (generic `zeta`, `zetac`,
//! `hurwitz_zeta`, the `f64` wrappers in `zeta_ext`, `polygamma`, the
//! polylogarithm / Lerch special cases) funnels into the `f64` routines in
//! this file, so there is exactly one implementation to keep accurate.
//!
//! Algorithms
//! ----------
//! * Hurwitz zeta ζ(s, q), q > 0, s ≥ 0 (s ≠ 1): Euler–Maclaurin summation
//!   (the classical Cephes `zeta(x, q)` scheme).  The first terms
//!   (q + k)^(-s), k = 0..N, are summed directly with N ≥ 9 and
//!   q + N ≥ (|s| + 24)/π (so the Bernoulli tail converges geometrically
//!   for every s), then the integral, the boundary term and up to 15
//!   Bernoulli corrections B_2j/(2j)! · s(s+1)…(s+2j−2) · w^(−s−2j+1) are
//!   added.  The expansion is the analytic continuation, so the same code is
//!   valid for 0 ≤ s < 1.  For s > 1 the direct sum stops early as soon as
//!   the remaining tail is below one ulp, which keeps the large-s case exact
//!   and bounds the work (at most `MAX_DIRECT` terms, in practice ≤ ~40, for
//!   every s up to f64::MAX).  All terms are computed relative to the scale
//!   factor q^(1−s) (q ≥ 1) or q^(−s) (q < 1), which is applied once at the
//!   end, so ζ(s, q) is relatively accurate wherever it is representable
//!   (e.g. ζ(1.1, 1e295) = 3.16e-29 although q^(−s) underflows), and the
//!   scaled sum itself is what `polygamma` uses for huge x and n.
//!   The caller passes s − 1 separately so that the pole term w^(1−s)/(s−1)
//!   is computed with the exactly known s − 1 even when s itself had to be
//!   rounded (reflection formula, s close to 1).
//! * ζ(s), s < 0: the reflection formula in its symmetric form
//!   ζ(s) = sin(πs/2) · ζ(1−s) · [Γ(t/2) π^(−t/2)] · [Γ((t+1)/2) π^(−(t+1)/2)],
//!   t = 1 − s (the duplication formula has been applied to Γ(1−s), so no
//!   intermediate overflows before the result itself does, s ≈ −260).
//!   sin(πs/2) uses an exact reduction of s modulo 4, the rounding of the
//!   gamma arguments is compensated to first order, and π^y is corrected for
//!   the 1.2e-16 representation error of π (which would otherwise cost
//!   |y| · 3.9e-17 relative, i.e. 7e-15 at s = −170).
//! * ζ(s) − 1 for s > 1 is evaluated as ζ(s, 2) (no cancellation against 1),
//!   so it keeps full relative accuracy until 2^(−s) underflows.

use std::f64::consts::PI;

/// (2j)! / B_2j for j = 1 ..= 15 (Euler–Maclaurin denominators).
const EM_DENOM: [f64; 15] = [
    12.0,
    -720.0,
    30240.0,
    -1209600.0,
    47900160.0,
    -1.892_437_580_318_379_2e9,
    7.47242496e10,
    -2.950_130_727_918_164_2e12,
    1.164_678_281_435_006_7e14,
    -4.597_978_722_407_472_6e15,
    1.815_210_540_194_354_7e17,
    -7.166_165_256_175_667e18,
    2.829_088_772_530_430e20,
    -1.116_879_492_500_044_6e22,
    4.409_263_514_185_467e23,
];

/// B_2k / (2k (2k − 1)) for k = 1 ..= 8 (Stirling series of ln Γ).
const STIRLING: [f64; 8] = [
    0.083_333_333_333_333_33,
    -0.002_777_777_777_777_778,
    0.000_793_650_793_650_793_7,
    -0.000_595_238_095_238_095_2,
    0.000_841_750_841_750_841_8,
    -0.001_917_526_917_526_917_5,
    0.006_410_256_410_256_410_5,
    -0.029_550_653_594_771_24,
];

/// (π − fl(π)) / fl(π): relative representation error of `PI`.
const PI_REL_LO: f64 = 3.898_171_832_519_37e-17;
/// ln π.
const LN_PI: f64 = 1.144_729_885_849_400_2;
/// √(2π).
const SQRT_2PI: f64 = 2.506_628_274_631_000_5;

/// Below this (negative) s, ζ(s) is computed by reflection; between it and
/// 1 the Euler–Maclaurin continuation is used directly (cancellation in the
/// direct sum is negligible for |s| this small).
const REFLECTION_THRESHOLD: f64 = -1e-3;

/// Largest number of direct terms the negative-q recurrence of ζ(s, q) may
/// use before the argument is rejected.
pub(crate) const MAX_SHIFT: f64 = 1e7;

/// Error-free transformation a + b = hi + lo (Knuth's TwoSum).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let bb = hi - a;
    let lo = (a - (hi - bb)) + (b - bb);
    (hi, lo)
}

/// sin(πx) with exact argument reduction (relative accuracy near every zero).
pub(crate) fn sinpi(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    // r in (-2, 2), exact
    let mut r = x % 2.0;
    // r in [-1, 1], exact (Sterbenz)
    if r > 1.0 {
        r -= 2.0;
    } else if r < -1.0 {
        r += 2.0;
    }
    let sign = if r < 0.0 { -1.0 } else { 1.0 };
    let mut a = r.abs();
    if a > 0.5 {
        // sin(π a) = sin(π (1 − a)), 1 − a exact for a in [0.5, 1]
        a = 1.0 - a;
    }
    if a > 0.25 {
        sign * (PI * (0.5 - a)).cos()
    } else {
        sign * (PI * a).sin()
    }
}

/// π^y with the representation error of `PI` compensated.
#[inline]
fn pi_pow(y: f64) -> f64 {
    PI.powf(y) * (1.0 + y * PI_REL_LO)
}

/// Rough ψ(a) for a ≥ 1/2, only used for first-order rounding corrections
/// (a relative accuracy of a few percent is plenty).
#[inline]
fn psi_rough(a: f64) -> f64 {
    a.ln() - 0.5 / a - 1.0 / (12.0 * a * a)
}

/// Γ(a) · π^(−a) for a ≥ 1/2, accurate to a few ulp and free of
/// intermediate overflow up to a ≈ 300 (the product overflows only where the
/// result does).
fn gamma_pi_scaled(a: f64) -> f64 {
    if a < 20.0 {
        // the crate's gamma is accurate to < 1e-15 on [0.5, 20]
        return crate::gamma::gamma(a) * pi_pow(-a);
    }
    let inv = 1.0 / a;
    let inv2 = inv * inv;
    let mut series = 0.0;
    let mut pow = inv;
    for c in STIRLING {
        series += c * pow;
        pow *= inv2;
    }
    // x^(x − 1/2) e^(−x) π^(−x) = h², split so that nothing overflows early
    let h = a.powf(0.5 * a - 0.25) * (-0.5 * a).exp() * pi_pow(-0.5 * a);
    SQRT_2PI * h * h * series.exp()
}

/// Hard cap on the number of direct terms of the Euler–Maclaurin sum.  The
/// loop normally stops long before: after 9 terms once q + N ≥ (|s| + 24)/π,
/// or as soon as the remaining tail is below a quarter ulp, which for
/// q < (|s| + 24)/π happens within ~40 terms whatever s is (the terms decay
/// like (1 + k/q)^(−s)).  The cap only guarantees bounded time.
const MAX_DIRECT: f64 = 256.0;

/// q^e · v without a spurious underflow / overflow of q^e alone: if q^e is
/// not a normal double, (q^(e/2) · v) · q^(e/2) is used instead (e/2 is
/// exact), so the product is only lost where it really leaves the range.
#[inline]
fn mul_pow(q: f64, e: f64, v: f64) -> f64 {
    let p = q.powf(e);
    if p.is_normal() || v == 0.0 || v.is_nan() {
        return p * v;
    }
    let h = q.powf(0.5 * e);
    (h * v) * h
}

/// Euler–Maclaurin evaluation of the Hurwitz zeta function ζ(s, q).
///
/// Requirements (checked by the callers): q > 0 finite, s finite, s ≠ 1,
/// s > −1 (the expansion is the analytic continuation, but the direct sum
/// cancels badly for very negative s).  `sm1` must be s − 1, computed as
/// exactly as the caller can.
pub(crate) fn hurwitz_em(s: f64, sm1: f64, q: f64) -> f64 {
    let first = q.powf(-s);
    if (1e-290..=1e290).contains(&first) {
        // nothing can leave the double range: sum the terms themselves
        // ((q + k)^(−s) by `powf`, exact for the integer q of ζ and ζ − 1)
        return em_core(s, sm1, q, EmMode::Plain(first), false);
    }
    let r = hurwitz_em_scaled(s, sm1, q, false);
    if q >= 1.0 {
        mul_pow(q, -sm1, r)
    } else {
        mul_pow(q, -s, r)
    }
}

/// ζ(s) − 1/(s − 1), the regular part of ζ at the pole, without cancellation
/// for s close to 1 (`sm1` = s − 1 exactly; sm1 = 0 gives Euler's γ).
pub(crate) fn zeta_minus_pole(s: f64, sm1: f64) -> f64 {
    if sm1.abs() >= 0.25 {
        return zeta_f64(s) - 1.0 / sm1;
    }
    em_core(s, sm1, 1.0, EmMode::Plain(1.0), true)
}

/// How `em_core` represents the terms.
#[derive(Clone, Copy)]
enum EmMode {
    /// the terms (q + k)^(−s) themselves; the payload is q^(−s)
    Plain(f64),
    /// relative to q^(1−s) (q ≥ 1)
    OverQ,
    /// relative to q^(−s) (q < 1)
    OverQs,
}

/// The scaled Euler–Maclaurin sum R(s, q):
///
/// * q ≥ 1: R = ζ(s, q) · q^(s−1), so ζ(s, q) = q^(1−s) · R;
/// * q < 1: R = ζ(s, q) · q^s ≥ 1, so ζ(s, q) = q^(−s) · R.
///
/// Every term is computed relative to the scale factor, as
/// (1 + k/q)^(−s) = exp(−s ln1p(k/q)) (no power of a rounded q + k), so
/// nothing underflows or overflows before the scale factor is applied:
/// R stays between about 1/|s − 1| and N + 1/|s − 1| (q ≥ 1) or 1 and
/// N + 1/|s − 1| (q < 1).  The pole term w^(1−s)/(s−1), w = q + N, becomes
/// exp(−(s−1) ln1p(N/q))/(s−1) (q ≥ 1) with the exactly known `sm1`.
///
/// The direct sum stops after 9 terms once q + N ≥ (|s| + 24)/π (the
/// Bernoulli tail then converges geometrically for every s), or earlier for
/// s > 1 as soon as the remaining tail ≈ term · (q+k)/(s − 1) is below a
/// quarter ulp of the sum (the sum includes the first term, 1 or 1/q, so
/// the test cannot degenerate to 0 < 0), and never runs past `MAX_DIRECT`.
///
/// (`hurwitz_em` itself sums the unscaled terms whenever q^(−s) is far
/// from both ends of the double range, which is the classical algorithm.)
pub(crate) fn hurwitz_em_scaled(s: f64, sm1: f64, q: f64, remove_pole: bool) -> f64 {
    let mode = if q >= 1.0 {
        EmMode::OverQ
    } else {
        EmMode::OverQs
    };
    em_core(s, sm1, q, mode, remove_pole)
}

/// The Euler–Maclaurin sum in the representation `mode` (see
/// [`hurwitz_em_scaled`]); `remove_pole` (q = 1, `Plain` only) replaces the
/// pole term by (w^(1−s) − 1)/(s − 1), i.e. returns ζ(s) − 1/(s − 1).
fn em_core(s: f64, sm1: f64, q: f64, mode: EmMode, remove_pole: bool) -> f64 {
    let term = |k: f64| -> f64 {
        match mode {
            EmMode::Plain(_) => (q + k).powf(-s),
            EmMode::OverQ => (-s * (k / q).ln_1p()).exp() / q,
            EmMode::OverQs => (-s * (k / q).ln_1p()).exp(),
        }
    };
    let a_min = 9.0_f64.max((s.abs() + 24.0) / PI);
    let mut b = match mode {
        EmMode::Plain(first) => first,
        EmMode::OverQ => 1.0 / q,
        EmMode::OverQs => 1.0,
    };
    let mut sum = b;
    let mut k = 0.0_f64;
    while (k < 9.0 || q + k < a_min) && k < MAX_DIRECT {
        k += 1.0;
        b = term(k);
        sum += b;
        // the remainder after q + k is about ∫ x^(−s) dx = b (q + k)/(s − 1)
        if !remove_pole && s > 1.0 && b * (q + k) / sm1 <= 0.25 * f64::EPSILON * sum {
            return sum;
        }
    }
    let w = q + k;
    if remove_pole {
        // w^(1−s)/(s−1) − 1/(s−1) = expm1(−(s−1) ln w)/(s−1)  (q = 1)
        let lw = w.ln();
        sum += if sm1 == 0.0 {
            -lw
        } else {
            (-sm1 * lw).exp_m1() / sm1
        };
    } else if let EmMode::OverQ = mode {
        // w^(1−s)/(s−1) / q^(1−s), with the exactly known s − 1
        sum += (-sm1 * (k / q).ln_1p()).exp() / sm1;
    } else {
        // w^(1−s)/(s−1) = b w/(s−1) (b w ≤ w is small: q < 1, or Plain)
        sum += b * w / sm1;
    }
    sum -= 0.5 * b;
    // fac = s(s+1)…(s+m−1) / w^m, kept apart from b so that nothing
    // underflows early
    let mut fac = 1.0;
    let mut j = 0.0;
    for d in EM_DENOM {
        fac *= (s + j) / w;
        let t = b * fac / d;
        sum += t;
        if t.abs() <= 0.25 * f64::EPSILON * sum.abs() {
            break;
        }
        j += 1.0;
        fac *= (s + j) / w;
        j += 1.0;
    }
    sum
}

/// Riemann zeta function ζ(s) for real s (f64).
///
/// ζ(1) = +∞ (SciPy convention), ζ(+∞) = 1, ζ(−∞) = NaN.
pub(crate) fn zeta_f64(s: f64) -> f64 {
    if s.is_nan() {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s == f64::INFINITY {
        return 1.0;
    }
    if s == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if s >= REFLECTION_THRESHOLD {
        return hurwitz_em(s, s - 1.0, 1.0);
    }
    zeta_reflection(s)
}

/// ζ(−n) = −B₍ₙ₊₁₎/(n + 1) for n = 1, 3, …, 29, as (numerator, denominator)
/// in lowest terms. Both are exact in `f64`, so their quotient is the
/// correctly rounded value — the reflection formula below is good to a few
/// ulp, which is not enough to return ζ(−1) = −1/12 itself.
const ZETA_NEGATIVE_ODD: [(f64, f64); 15] = [
    (-1.0, 12.0),
    (1.0, 120.0),
    (-1.0, 252.0),
    (1.0, 240.0),
    (-1.0, 132.0),
    (691.0, 32_760.0),
    (-1.0, 12.0),
    (3_617.0, 8_160.0),
    (-43_867.0, 14_364.0),
    (174_611.0, 6_600.0),
    (-77_683.0, 276.0),
    (236_364_091.0, 65_520.0),
    (-657_931.0, 12.0),
    (3_392_780_147.0, 3_480.0),
    (-1_723_168_255_201.0, 85_932.0),
];

/// ζ(s) for s < 0 by the (symmetric) reflection formula.
fn zeta_reflection(s: f64) -> f64 {
    // trivial zeros (also covers every |s| >= 2^53, which are all even)
    if s % 2.0 == 0.0 {
        return 0.0;
    }
    // negative odd integers down to −29: the exact rational value
    if s >= -29.0 && s.fract() == 0.0 {
        let n = -s; // 1, 3, …, 29
        if let Some(&(numerator, denominator)) = ZETA_NEGATIVE_ODD.get(((n - 1.0) * 0.5) as usize) {
            return numerator / denominator;
        }
    }
    let half = 0.5 * s;
    let sin_v = sinpi(half);
    // ζ(1 − s): 1 − s may round, but its pole term uses the exact −s
    let z_t = hurwitz_em(1.0 - s, -s, 1.0);
    // gamma arguments t/2 = 1/2 − s/2 and (t+1)/2 = 1 − s/2, kept as hi + lo
    let (a1, a1_lo) = two_sum(0.5, -half);
    let (a2, a2_lo) = two_sum(1.0, -half);
    let g1 = gamma_pi_scaled(a1);
    let g2 = gamma_pi_scaled(a2);
    // d/da ln(Γ(a) π^(−a)) = ψ(a) − ln π
    let corr = 1.0 + a1_lo * (psi_rough(a1) - LN_PI) + a2_lo * (psi_rough(a2) - LN_PI);
    (g1 * sin_v) * (g2 * z_t) * corr
}

/// ζ(s) − 1 for real s (f64), relatively accurate for large s.
pub(crate) fn zetac_f64(s: f64) -> f64 {
    if s.is_nan() {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s == f64::INFINITY {
        return 0.0;
    }
    if s > 1.0 {
        // Σ_{n ≥ 2} n^(−s) = ζ(s, 2): all terms positive, no cancellation
        return hurwitz_em(s, s - 1.0, 2.0);
    }
    zeta_f64(s) - 1.0
}

/// Why a Hurwitz zeta argument pair was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HurwitzDomain {
    /// s < 0 with q ∉ {1, 1/2} (no accurate algorithm implemented).
    NegativeS,
    /// q < 0 with s not an integer > 1 ((q+k)^(−s) is not real).
    NegativeQ,
    /// q < 0 so large in magnitude that the recurrence would be too long.
    ShiftTooLarge,
    /// q = ±∞ with s ≤ 1, or q = −∞.
    InfiniteQ,
}

impl HurwitzDomain {
    pub(crate) fn message(self) -> &'static str {
        match self {
            HurwitzDomain::NegativeS => {
                "hurwitz_zeta: s < 0 is only implemented for q = 1 and q = 1/2"
            }
            HurwitzDomain::NegativeQ => {
                "hurwitz_zeta: q < 0 requires s to be an integer greater than 1"
            }
            HurwitzDomain::ShiftTooLarge => "hurwitz_zeta: |q| too large for q < 0",
            HurwitzDomain::InfiniteQ => "hurwitz_zeta: q = +inf requires s > 1",
        }
    }
}

/// Hurwitz zeta function ζ(s, q) for real s, q (f64).
///
/// Supported: q > 0 with s ≥ 0 (s = 1 gives +∞); q = 1 and q = 1/2 with any
/// s (Riemann zeta, (2^s − 1) ζ(s)); q a non-positive integer with s > 1 (+∞, the pole of the term
/// (q+k)^(−s) = 0^(−s)); q < 0 non-integer with integer s > 1 (via
/// ζ(s, q) = Σ_{k<m} (q+k)^(−s) + ζ(s, q+m)).  Everything else is a domain
/// error.  NaN inputs give NaN.
pub(crate) fn hurwitz_f64(s: f64, q: f64) -> Result<f64, HurwitzDomain> {
    if s.is_nan() || q.is_nan() {
        return Ok(f64::NAN);
    }
    if s == 1.0 {
        return Ok(f64::INFINITY);
    }
    if q == 1.0 {
        return Ok(zeta_f64(s));
    }
    if q == 0.5 {
        // ζ(s, 1/2) = (2^s − 1) ζ(s) for every s; expm1 keeps the zero at
        // s = 0, and for s ≥ 1 the exact power 2^s avoids the s·ln 2·ε error
        // of exp(s ln 2) (7e-14 at s = 1000)
        let factor = if s >= 1.0 {
            2.0_f64.powf(s) - 1.0
        } else {
            (s * std::f64::consts::LN_2).exp_m1()
        };
        return Ok(factor * zeta_f64(s));
    }
    if q.is_infinite() {
        return if q > 0.0 && s > 1.0 {
            Ok(0.0)
        } else {
            Err(HurwitzDomain::InfiniteQ)
        };
    }
    if q > 0.0 {
        if s == f64::INFINITY {
            return Ok(if q > 1.0 { 0.0 } else { f64::INFINITY });
        }
        if s < 0.0 {
            return Err(HurwitzDomain::NegativeS);
        }
        return Ok(hurwitz_em(s, s - 1.0, q));
    }
    // q <= 0
    if s < 1.0 {
        return Err(if s < 0.0 {
            HurwitzDomain::NegativeS
        } else {
            HurwitzDomain::NegativeQ
        });
    }
    if q == q.floor() {
        return Ok(f64::INFINITY);
    }
    if s.is_infinite() || s != s.floor() {
        return Err(HurwitzDomain::NegativeQ);
    }
    let m = (-q).ceil();
    if m > MAX_SHIFT {
        return Err(HurwitzDomain::ShiftTooLarge);
    }
    // q + k for k < m is exact (Sterbenz) whenever it matters, i.e. near 0.
    // (Close to the real zeros of ζ(s, q) in q the two parts cancel; the
    // polygamma function uses its reflection formula there instead.)
    let mut finite = 0.0;
    let mut k = 0.0;
    while k < m {
        finite += (q + k).powf(-s);
        k += 1.0;
    }
    let qm = q + m;
    Ok(finite + hurwitz_em(s, s - 1.0, qm))
}
