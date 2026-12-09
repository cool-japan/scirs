//! Double-precision kernels shared by the real gamma family.
//!
//! Every public real gamma-type function of this crate (`gamma`, `gammaln`,
//! `rgamma`, `gammasgn`, `digamma`, `beta`, `betaln`, ...) evaluates through
//! the `f64` kernels of this module and rounds the result to the caller's
//! float type, so there is exactly one algorithm per function:
//!
//! * Γ(x)       : `libm::tgamma` (musl/Boost Lanczos approximation with
//!   g = 6.0247 and N = 12, the rounding error of `x + g − 1/2` compensated,
//!   `x^(x−1/2)` split as `pow(y, (x−1/2)/2)²` so nothing overflows early,
//!   reflection with an exactly reduced sin πx).  Measured against mpmath
//!   (`tests/gamma_reference.rs`): relative error ≤ 8.4e-16 on 1443 points
//!   over (−190, 172), including x = 142 ... 171.6 where the previous kernel
//!   overflowed.
//! * log|Γ(x)|  : `libm::lgamma_r` (fdlibm `e_lgamma_r.c`: minimax pieces
//!   centred on the zeros at 1 and 2, Stirling for x ≥ 8, reflection with an
//!   exactly reduced sin πx).  Measured: relative error ≤ 6.5e-16 and
//!   absolute error ≤ 1.9e-16 next to the zeros.
//! * ψ(x)       : Taylor series about the positive root x₀ = 1.46163... (x₀
//!   kept as hi + lo, so the result is relatively accurate even at the root),
//!   recurrence into [1, 2], Stirling-type asymptotic series for x ≥ 10, and
//!   ψ(x) = ψ(1 − x) − π cot(πx) with an exactly reduced cot for x < 0.
//! * B(a, b), ln B(a, b) : Γ quotients with a first-order correction for the
//!   rounding of a + b when both arguments are below 10; otherwise the
//!   Stirling form whose exponent is assembled in double-double arithmetic,
//!   so neither the rounding of a + b nor the size of the exponent costs
//!   accuracy.

/// π as a double.
const PI: f64 = std::f64::consts::PI;
/// ln 2 split as hi + lo.
const LN2_HI: f64 = std::f64::consts::LN_2;
const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;
/// ½ ln(2π) split as hi + lo.
const HALF_LN_2PI_HI: f64 = 0.918_938_533_204_672_8;
const HALF_LN_2PI_LO: f64 = -3.878_294_158_067_241_4e-17;
/// 2/3 split as hi + lo.
const TWO_THIRDS_HI: f64 = 0.666_666_666_666_666_6;
const TWO_THIRDS_LO: f64 = 3.700_743_415_417_188e-17;

/// Positive root of ψ, x₀ = 1.4616321449683623412626595423257213..., as hi + lo.
const DIGAMMA_ROOT_HI: f64 = 1.461_632_144_968_362_2;
const DIGAMMA_ROOT_LO: f64 = 9.549_995_429_965_697e-17;

/// Taylor coefficients of ψ about its root x₀:
/// ψ(x₀ + h) = Σ_{k ≥ 1} c_k h^k with c_k = (−1)^(k+1) ζ(k + 1, x₀)
/// (mpmath, 60 digits).  The radius of convergence is x₀ (the pole at 0); on
/// x ∈ [1, 2] the ratio |h|/x₀ ≤ 0.369, so 42 terms reach 1e-18.
const DIGAMMA_ROOT_SERIES: [f64; 42] = [
    0.967_672_245_447_621_2,
    -0.442_763_168_983_592_1,
    0.258_499_760_955_651,
    -0.163_942_705_442_406_52,
    0.107_824_050_691_262_37,
    -0.072_199_561_256_454_71,
    0.048_804_288_164_143_11,
    -0.033_161_126_474_847_36,
    0.022_597_648_232_218_104,
    -0.015_424_765_904_948_96,
    0.010_538_791_616_612_175,
    -0.007_204_534_386_356_869,
    0.004_926_781_395_729_853,
    -0.003_369_801_655_439_328,
    0.002_305_126_326_734_928,
    -0.001_576_936_771_430_197_2,
    0.001_078_825_201_916_296_7,
    -0.000_738_070_938_996_005_2,
    0.000_504_953_265_834_602,
    -0.000_345_468_025_106_307_7,
    0.000_236_356_015_640_270_53,
    -0.000_161_706_220_919_748_03,
    0.000_110_633_727_687_474_1,
    -7.569_179_582_195_066e-5,
    5.178_575_795_222_081e-5,
    -3.543_007_094_765_960_4e-5,
    2.424_006_611_860_132e-5,
    -1.658_424_227_185_413_5e-5,
    1.134_638_458_466_385e-5,
    -7.762_817_668_462_094e-6,
    5.311_060_920_889_863_6e-6,
    -3.633_650_789_801_045_6e-6,
    2.486_022_733_129_538e-6,
    -1.700_853_885_433_260_7e-6,
    1.163_667_536_354_884_3e-6,
    -7.961_425_431_241_97e-7,
    5.446_941_930_669_446e-7,
    -3.726_616_128_343_822_7e-7,
    2.549_626_552_021_554e-7,
    -1.744_369_511_772_774_5e-7,
    1.193_439_482_983_024_4e-7,
    -8.165_115_189_488_409e-8,
];

/// B_2k / (2k) for k = 1..8 (asymptotic series of ψ).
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

/// B_2k / (2k (2k − 1)) for k = 1..8 (Stirling series of ln Γ).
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

// ---------------------------------------------------------------------------
// Conversions between the caller's float type and f64
// ---------------------------------------------------------------------------

/// `x` as an `f64` (NaN if the type cannot be represented, which does not
/// happen for f32 / f64).
#[inline]
pub(crate) fn to_f64<F: scirs2_core::numeric::Float>(x: F) -> f64 {
    x.to_f64().unwrap_or(f64::NAN)
}

/// `v` rounded to `F`, saturating to ±∞ / ±0 instead of failing when `v` is
/// outside the range of `F`.
#[inline]
pub(crate) fn from_f64<F: scirs2_core::numeric::Float + scirs2_core::numeric::FromPrimitive>(
    v: f64,
) -> F {
    match F::from_f64(v) {
        Some(r) => r,
        None => {
            if v.is_nan() {
                F::nan()
            } else if v.abs() < 1.0 {
                if v.is_sign_negative() {
                    -F::zero()
                } else {
                    F::zero()
                }
            } else if v > 0.0 {
                F::infinity()
            } else {
                F::neg_infinity()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Elementary helpers
// ---------------------------------------------------------------------------

/// sin(πx) with exact argument reduction (correct sign, exactly 0 at the
/// integers, no loss of accuracy for large |x|).
pub(crate) fn sinpi(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    // r = x − 2 round(x/2) in [−1, 1]: exact (x/2 and its rounding are exact)
    let mut r = x - 2.0 * (0.5 * x).round();
    let sign = if r < 0.0 { -1.0 } else { 1.0 };
    r = r.abs();
    if r > 0.5 {
        // sin(π r) = sin(π (1 − r)), 1 − r exact for r in [0.5, 1]
        r = 1.0 - r;
    }
    if r == 0.0 {
        return 0.0;
    }
    if r > 0.25 {
        sign * (PI * (0.5 - r)).cos()
    } else {
        sign * (PI * r).sin()
    }
}

/// cot(πx) for non-integer x with exact argument reduction.
pub(crate) fn cotpi(x: f64) -> f64 {
    // r = x − round(x) in [−1/2, 1/2] is exact (unlike x − floor(x), which
    // rounds for tiny negative x); cot is odd and has period 1
    let r0 = x - x.round();
    let sign = if r0 < 0.0 { -1.0 } else { 1.0 };
    let r = r0.abs();
    if r <= 0.25 {
        sign * (PI * r).cos() / (PI * r).sin()
    } else {
        // cot(π r) = tan(π (1/2 − r)), 1/2 − r exact
        sign * (PI * (0.5 - r)).tan()
    }
}

/// Is `x` a non-positive integer (a pole of Γ)?
#[inline]
fn is_nonpositive_integer(x: f64) -> bool {
    x <= 0.0 && x == x.floor()
}

// ---------------------------------------------------------------------------
// Γ, ln|Γ|, 1/Γ, sign Γ
// ---------------------------------------------------------------------------

/// Γ(x) in double precision.
///
/// Conventions (SciPy 1.17): Γ(+0) = +∞, Γ(−0) = −∞, NaN at the negative
/// integers, Γ(+∞) = +∞, Γ(−∞) = NaN, NaN propagates; +∞ for x ≥ 171.6244
/// (the true overflow point), signed zero once Γ underflows (x < −184).
#[inline]
pub(crate) fn gamma_f64(x: f64) -> f64 {
    libm::tgamma(x)
}

/// ln|Γ(x)| in double precision (the SciPy `gammaln` convention).
///
/// +∞ at the poles 0, −1, −2, ... and at +∞; −∞ at −∞ (|Γ| → 0 along the
/// negative axis); NaN propagates.
#[inline]
pub(crate) fn lgamma_f64(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    libm::lgamma_r(x).0
}

/// sign Γ(x): +1 for x > 0 and +0, −1 for −0, (−1)^⌈−x⌉ for negative
/// non-integers, NaN at the negative integers, −∞ and NaN (SciPy 1.17).
pub(crate) fn gammasgn_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 {
        return 1.0;
    }
    if x == 0.0 {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if x == x.floor() {
        return f64::NAN;
    }
    // Γ < 0 on (−2k−1, −2k), Γ > 0 on (−2k−2, −2k−1); floor(x) is exact and
    // |x| < 2^52 here (every larger double is an integer)
    let fl = x.floor();
    if (0.5 * fl).floor() * 2.0 == fl {
        1.0
    } else {
        -1.0
    }
}

/// 1/Γ(x) in double precision.  Entire: exactly 0 at the poles (−0 for −0),
/// 0 at ±∞, NaN for NaN; no spurious overflow or underflow.
pub(crate) fn rgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return x; // keeps the sign of zero, like SciPy
    }
    if is_nonpositive_integer(x) {
        return 0.0;
    }
    if x.abs() < 1e-17 {
        // 1/Γ(x) = x + γ x² + O(x³)
        return x;
    }
    if x > 0.0 {
        if x < 171.0 {
            return 1.0 / gamma_f64(x);
        }
        if x >= 190.0 {
            return 0.0; // 1/Γ(190) ≈ 3e-347
        }
        // 1/Γ(x) = [1/Γ(x − m)] / Π_{j=1..m} (x − j), one final division so
        // the subnormal result is rounded once; x − j is exact
        let m = (x - 170.0).ceil();
        let mut prod = 1.0;
        let mut j = 1.0;
        while j <= m {
            prod *= x - j;
            j += 1.0;
        }
        return (1.0 / gamma_f64(x - m)) / prod;
    }
    // x < 0, not an integer
    if x > -170.0 {
        return 1.0 / gamma_f64(x);
    }
    // 1/Γ(x) = sin(πx) Γ(1 − x) / π with 1 − x ≥ 171 (exact); Γ(1 − x) is
    // assembled as Γ(y − m) Π (y − j) with a single final multiplication, so
    // the result overflows only when it really does
    let s = sinpi(x);
    if x < -190.0 {
        // |sin πx| ≥ 2^-45 π here and Γ(191) ≈ 1e353: always overflows
        return if s < 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let y = 1.0 - x;
    let m = (y - 170.0).ceil();
    let mut prod = 1.0;
    let mut j = 1.0;
    while j <= m {
        prod *= y - j;
        j += 1.0;
    }
    (s / PI * gamma_f64(y - m)) * prod
}

// ---------------------------------------------------------------------------
// ψ
// ---------------------------------------------------------------------------

/// ψ(x) on [1, 2] by the Taylor series about the root x₀.
fn digamma_1_2(x: f64) -> f64 {
    // x − x₀_hi is exact (Sterbenz), the lo part restores x₀ to 2^-106
    let h = (x - DIGAMMA_ROOT_HI) - DIGAMMA_ROOT_LO;
    let mut acc = 0.0;
    for &c in DIGAMMA_ROOT_SERIES.iter().rev() {
        acc = acc * h + c;
    }
    acc * h
}

/// ψ(x) for x ≥ 10 by the asymptotic series.
fn digamma_asymptotic(x: f64) -> f64 {
    let inv2 = 1.0 / (x * x);
    let mut acc = 0.0;
    for &c in DIGAMMA_ASYMPTOTIC.iter().rev() {
        acc = acc * inv2 + c;
    }
    x.ln() - 0.5 / x - acc * inv2
}

/// ψ(x) for x > 0.
fn digamma_positive(x: f64) -> f64 {
    if x >= 10.0 {
        return digamma_asymptotic(x);
    }
    if x < 1.0 {
        // ψ(x) = ψ(x + 1) − 1/x (no cancellation: ψ(x + 1) ≥ −γ, −1/x < −1)
        return digamma_1_2(x + 1.0) - 1.0 / x;
    }
    // ψ(x) = ψ(x − n) + Σ_{j=1..n} 1/(x − j); every x − j is exact
    let mut y = x;
    let mut sum = 0.0;
    while y > 2.0 {
        y -= 1.0;
        sum += 1.0 / y;
    }
    digamma_1_2(y) + sum
}

/// ψ(x) in double precision.
///
/// Conventions: ψ(+0) = −∞, ψ(−0) = +∞, ψ(+∞) = +∞, ψ(−∞) = NaN, NaN
/// propagates; at the negative integers the documented value is +∞.
pub(crate) fn digamma_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x > 0.0 {
        return digamma_positive(x);
    }
    if x == x.floor() {
        return f64::INFINITY;
    }
    // reflection ψ(x) = ψ(1 − x) − π cot(πx)
    digamma_positive(1.0 - x) - PI * cotpi(x)
}

// ---------------------------------------------------------------------------
// Double-double helpers (for the exponents of B(a, b) and Γ(a)/Γ(b))
// ---------------------------------------------------------------------------

/// Unevaluated sum hi + lo with |lo| ≤ ulp(hi)/2.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    Dd { hi: s, lo: e }
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd {
        hi: s,
        lo: b - (s - a),
    }
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    Dd {
        hi: p,
        lo: a.mul_add(b, -p),
    }
}

impl Dd {
    #[inline]
    fn from_f64(x: f64) -> Dd {
        Dd { hi: x, lo: 0.0 }
    }

    #[inline]
    fn add(self, o: Dd) -> Dd {
        let s = two_sum(self.hi, o.hi);
        let t = two_sum(self.lo, o.lo);
        let r = quick_two_sum(s.hi, s.lo + t.hi);
        quick_two_sum(r.hi, r.lo + t.lo)
    }

    #[inline]
    fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    #[inline]
    fn sub(self, o: Dd) -> Dd {
        self.add(o.neg())
    }

    #[inline]
    fn mul(self, o: Dd) -> Dd {
        let p = two_prod(self.hi, o.hi);
        quick_two_sum(p.hi, p.lo + (self.hi * o.lo + self.lo * o.hi))
    }

    #[inline]
    fn mul_f64(self, b: f64) -> Dd {
        let p = two_prod(self.hi, b);
        quick_two_sum(p.hi, p.lo + self.lo * b)
    }

    #[inline]
    fn div(self, o: Dd) -> Dd {
        let q1 = self.hi / o.hi;
        let r = self.sub(o.mul_f64(q1));
        let q2 = r.hi / o.hi;
        let r = r.sub(o.mul_f64(q2));
        let q3 = r.hi / o.hi;
        let q = quick_two_sum(q1, q2);
        q.add(Dd::from_f64(q3))
    }

    #[inline]
    pub(crate) fn value(self) -> f64 {
        self.hi + self.lo
    }
}

/// x · 2^k for |k| ≤ 2100, exact whenever the result is normal.
fn scale_pow2(mut x: f64, mut k: i32) -> f64 {
    while k > 1000 {
        x *= f64::from_bits(((1023 + 1000) as u64) << 52);
        k -= 1000;
    }
    while k < -1000 {
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        k += 1000;
    }
    x * f64::from_bits(((1023 + k) as u64) << 52)
}

/// 2 atanh(s) = ln((1 + s)/(1 − s)) for |s| ≤ 0.1716, s given in
/// double-double; absolute error ≲ 1e-20 |s|.
fn ln_atanh_series(s: Dd) -> Dd {
    let s2 = s.mul(s);
    // 2 atanh(s) = 2 s + s³ (2/3 + 2 s²/5 + 2 s⁴/7 + ...); the 2/3 is kept in
    // double-double, the rest (≤ 0.012) is plain f64
    let mut rest = 0.0;
    let mut k = 25.0;
    while k >= 5.0 {
        rest = rest * s2.hi + 2.0 / k;
        k -= 2.0;
    }
    rest *= s2.hi;
    let t = Dd {
        hi: TWO_THIRDS_HI,
        lo: TWO_THIRDS_LO,
    }
    .add(Dd::from_f64(rest));
    let tail = s2.mul(s).mul(t);
    Dd {
        hi: 2.0 * s.hi,
        lo: 2.0 * s.lo,
    }
    .add(tail)
}

/// ln(x) for x > 0 (normal, finite) given in double-double; absolute error
/// ≲ 1e-19 + 1e-31 |ln x|.
fn ln_dd(x: Dd) -> Dd {
    // x = 2^k m with m in [1/√2, √2)
    let mut k = x.hi.log2().round() as i32;
    let mut m_hi = scale_pow2(x.hi, -k);
    if m_hi >= std::f64::consts::SQRT_2 {
        k += 1;
        m_hi = scale_pow2(x.hi, -k);
    } else if m_hi < std::f64::consts::FRAC_1_SQRT_2 {
        k -= 1;
        m_hi = scale_pow2(x.hi, -k);
    }
    let m_lo = scale_pow2(x.lo, -k);
    // s = (m − 1)/(m + 1); m_hi − 1 is exact (Sterbenz)
    let num = Dd {
        hi: m_hi - 1.0,
        lo: 0.0,
    }
    .add(Dd::from_f64(m_lo));
    let den = two_sum(m_hi, 1.0).add(Dd::from_f64(m_lo));
    let ln_m = ln_atanh_series(num.div(den));
    let kf = f64::from(k);
    two_prod(kf, LN2_HI)
        .add(Dd::from_f64(kf * LN2_LO))
        .add(ln_m)
}

/// ln(1 + u) for u ≥ 0 given in double-double; relative error ≲ 1e-19.
fn ln1p_dd(u: Dd) -> Dd {
    if u.hi <= 0.4 {
        // ln(1 + u) = 2 atanh(u / (2 + u)), u/(2 + u) ≤ 1/6
        let den = two_sum(2.0, u.hi).add(Dd::from_f64(u.lo));
        ln_atanh_series(u.div(den))
    } else {
        ln_dd(two_sum(1.0, u.hi).add(Dd::from_f64(u.lo)))
    }
}

/// Stirling correction δ(x) = ln Γ(x) − [(x − ½) ln x − x + ½ ln 2π] for
/// x ≥ 10 (absolute error < 1e-18).
pub(crate) fn stirling_delta(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let mut acc = 0.0;
    for &c in STIRLING_SERIES.iter().rev() {
        acc = acc * inv2 + c;
    }
    acc * inv
}

/// exp(e) for e given in double-double.
#[inline]
fn exp_dd(e: Dd) -> f64 {
    e.hi.exp() * (1.0 + e.lo)
}

// ---------------------------------------------------------------------------
// B(a, b) and ln B(a, b)
// ---------------------------------------------------------------------------

/// Which formula `beta_parts` used.
enum BetaParts {
    /// Both arguments below 10: B = Γ(b) · Γ(a) / Γ(c), with the rounding of
    /// c = a + b corrected to first order (`corr` = c_lo ψ(c_hi)).
    Small {
        a: f64,
        b: f64,
        c_hi: f64,
        corr: f64,
    },
    /// a < 10 ≤ b: ln B = ln Γ(a) + d, d in double-double.
    Mixed { a: f64, d: Dd },
    /// Both ≥ 10: ln B = e, e in double-double.
    Large { e: Dd },
}

/// Classifies (a, b) (both positive and finite, a ≤ b) and builds the
/// pieces of B(a, b).
fn beta_parts(a: f64, b: f64) -> BetaParts {
    let c = two_sum(a, b);
    if b < 10.0 {
        // (c.lo = 0 whenever c is tiny, so ψ(c) = −∞ is never multiplied)
        let corr = if c.lo == 0.0 {
            0.0
        } else {
            c.lo * digamma_f64(c.hi)
        };
        return BetaParts::Small {
            a,
            b,
            c_hi: c.hi,
            corr,
        };
    }
    // ln Γ(b) − ln Γ(c) = −(b − ½) ln(1 + a/b) − a ln c + a + δ(b) − δ(c)
    let ratio = Dd::from_f64(a).div(Dd::from_f64(b));
    let l1p = ln1p_dd(ratio);
    let ln_c = ln_dd(c);
    let b_half = two_sum(b, -0.5);
    // δ(c_hi + c_lo) ≈ δ(c_hi) + c_lo δ'(c_hi)
    let delta_c = stirling_delta(c.hi) + c.lo * stirling_delta_deriv(c.hi);
    let corr = stirling_delta(b) - delta_c;
    if a < 10.0 {
        let d = b_half
            .mul(l1p)
            .neg()
            .sub(ln_c.mul_f64(a))
            .add(Dd::from_f64(a))
            .add(Dd::from_f64(corr));
        return BetaParts::Mixed { a, d };
    }
    // ln B = (a − ½) ln(a/c) − (b − ½) ln(1 + a/b) − ½ ln c + ½ ln 2π
    //        + δ(a) + δ(b) − δ(c)
    let a_over_c = Dd::from_f64(a).div(c);
    let ln_a_over_c = ln_dd(a_over_c);
    let a_half = two_sum(a, -0.5);
    let e = a_half
        .mul(ln_a_over_c)
        .sub(b_half.mul(l1p))
        .sub(ln_c.mul_f64(0.5))
        .add(Dd {
            hi: HALF_LN_2PI_HI,
            lo: HALF_LN_2PI_LO,
        })
        .add(Dd::from_f64(stirling_delta(a) + corr));
    BetaParts::Large { e }
}

/// δ'(x) ≈ −1/(12 x²): derivative of the Stirling correction, used for the
/// first-order correction of δ(c_hi + c_lo) (c_lo δ' is below 1e-17 anyway).
#[inline]
fn stirling_delta_deriv(x: f64) -> f64 {
    -1.0 / (12.0 * x * x)
}

/// (min, max) of the two arguments.
#[inline]
fn ordered(a: f64, b: f64) -> (f64, f64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// B(a, b) for a, b > 0 in double precision (no intermediate overflow;
/// overflow / underflow only where the true value does).
pub(crate) fn beta_positive(a: f64, b: f64) -> f64 {
    let (a, b) = ordered(a, b);
    if b == f64::INFINITY {
        return 0.0;
    }
    match beta_parts(a, b) {
        BetaParts::Small { a, b, c_hi, corr } => {
            // a ≤ b < 10: Γ(b)/Γ(c) ≤ 1-ish, Γ(a) carries the 1/a growth
            let ga = gamma_f64(a);
            if ga.is_infinite() {
                // a < 5.6e-309, so Γ(a) = 1/a to double precision
                if gamma_f64(b).is_infinite() {
                    // both tiny: B = (a + b)/(ab) = 1/a + 1/b (≥ f64::MAX)
                    return 1.0 / a + 1.0 / b;
                }
                return ((gamma_f64(b) / gamma_f64(c_hi)) / a) / (1.0 + corr);
            }
            let gc = gamma_f64(c_hi);
            (ga * (gamma_f64(b) / gc)) / (1.0 + corr)
        }
        BetaParts::Mixed { a, d } => gamma_f64(a) * exp_dd(d),
        BetaParts::Large { e } => exp_dd(e),
    }
}

/// [1/B(a, b)] / divisor for a, b > 0 and divisor ≥ 1, with the division
/// folded into the double-double exponent, so neither a subnormal B nor an
/// overflowing 1/B appears when the result is finite (used by the binomial
/// coefficient C(n, k) = [1/B(n − k + 1, k + 1)] / (n + 1)).
pub(crate) fn recip_beta_scaled(a: f64, b: f64, divisor: f64) -> f64 {
    let (a, b) = ordered(a, b);
    if b == f64::INFINITY {
        return f64::INFINITY;
    }
    match beta_parts(a, b) {
        BetaParts::Small { .. } => (1.0 / beta_positive(a, b)) / divisor,
        BetaParts::Mixed { a, d } => {
            rgamma_f64(a) * exp_dd(d.neg().sub(ln_dd(Dd::from_f64(divisor))))
        }
        BetaParts::Large { e } => exp_dd(e.neg().sub(ln_dd(Dd::from_f64(divisor)))),
    }
}

/// ln B(a, b) for a, b > 0 in double precision.
pub(crate) fn betaln_positive(a: f64, b: f64) -> f64 {
    let (a, b) = ordered(a, b);
    if b == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    match beta_parts(a, b) {
        BetaParts::Small { a, b, c_hi, corr } => {
            lgamma_f64(a) + lgamma_f64(b) - lgamma_f64(c_hi) - corr
        }
        BetaParts::Mixed { a, d } => Dd::from_f64(lgamma_f64(a)).add(d).value(),
        BetaParts::Large { e } => e.value(),
    }
}

// ---------------------------------------------------------------------------
// B(a, b) on the whole real line
// ---------------------------------------------------------------------------

/// cos(πx) (exactly reduced; only used for first-order corrections).
#[inline]
fn cospi(x: f64) -> f64 {
    let r = x - 2.0 * (0.5 * x).round(); // [−1, 1], exact
    sinpi(0.5 - r.abs())
}

/// First-order factor B(x_hi + x_lo, y_hi + y_lo) / B(x_hi, y_hi)
/// = 1 + x_lo (ψ(x) − ψ(x + y)) + y_lo (ψ(y) − ψ(x + y)).
fn beta_rounding_factor(x: f64, x_lo: f64, y: f64, y_lo: f64) -> f64 {
    let mut f = 1.0;
    if x_lo != 0.0 || y_lo != 0.0 {
        let psi_xy = digamma_f64(x + y);
        if x_lo != 0.0 {
            f += x_lo * (digamma_f64(x) - psi_xy);
        }
        if y_lo != 0.0 {
            f += y_lo * (digamma_f64(y) - psi_xy);
        }
    }
    if f.is_finite() {
        f
    } else {
        1.0
    }
}

/// B(a, b) for non-integer a < 0 (a ≤ b, b not a non-positive integer),
/// a + b not a pole, reduced by the reflection formula to a beta function of
/// positive arguments: `value = pref · B̂ / corr` with B̂ = B(x, y)
/// (`invert = false`) or [1/B(x, y)]/divisor (`invert = true`), x, y > 0.
struct Reflected {
    /// signed prefactor, as numerator factors over denominator factors
    num: [f64; 2],
    den: [f64; 3],
    x: f64,
    y: f64,
    divisor: f64,
    invert: bool,
    /// B̂(true arguments) = B̂(rounded arguments) · corr
    corr: f64,
}

impl Reflected {
    fn new(a: f64, b: f64) -> Self {
        let c = two_sum(a, b);
        let x = two_sum(1.0, -a);
        if b > 0.0 && c.hi > 0.0 {
            // B(a, b) = π / (sin(πa) · b · B(1 − a, a + b))
            let corr = beta_rounding_factor(x.hi, x.lo, c.hi, c.lo);
            let (divisor, den_b) = if b >= 1.0 { (b, 1.0) } else { (1.0, b) };
            return Reflected {
                num: [PI, 1.0],
                den: [sinpi(a), den_b, 1.0],
                x: x.hi,
                y: c.hi,
                divisor,
                invert: true,
                corr: 1.0 / corr,
            };
        }
        // sin(π(a + b)) with the rounding of a + b corrected to first order
        // (exact 0 only at a true pole of Γ(a + b), handled by the caller)
        let s_c = sinpi(c.hi) + PI * c.lo * cospi(c.hi);
        let w = two_sum(1.0, -c.hi);
        let w_lo = w.lo - c.lo;
        if b > 0.0 {
            // a + b < 0: B(a, b) = sin(π(a + b))/sin(πa) · B(b, 1 − a − b)
            let corr = beta_rounding_factor(b, 0.0, w.hi, w_lo);
            return Reflected {
                num: [s_c, 1.0],
                den: [sinpi(a), 1.0, 1.0],
                x: b,
                y: w.hi,
                divisor: 1.0,
                invert: false,
                corr,
            };
        }
        // both negative: B(a, b) = π sin(π(a+b)) / (sin πa sin πb)
        //                          / [(1 − a − b) B(1 − a, 1 − b)]
        let y = two_sum(1.0, -b);
        let corr = beta_rounding_factor(x.hi, x.lo, y.hi, y.lo) * (1.0 + w_lo / w.hi);
        Reflected {
            num: [PI, s_c],
            den: [sinpi(a), sinpi(b), 1.0],
            x: x.hi,
            y: y.hi,
            divisor: w.hi,
            invert: true,
            corr: 1.0 / corr,
        }
    }

    fn sign(&self) -> f64 {
        let mut s = 1.0;
        for v in self.num.iter().chain(self.den.iter()) {
            if *v < 0.0 {
                s = -s;
            }
        }
        s
    }

    fn ln_abs(&self) -> f64 {
        let mut l = 0.0;
        for v in self.num {
            l += v.abs().ln();
        }
        for v in self.den {
            l -= v.abs().ln();
        }
        let inner = if self.invert {
            -betaln_positive(self.x, self.y) - self.divisor.ln()
        } else {
            betaln_positive(self.x, self.y)
        };
        l + inner + self.corr.ln()
    }

    fn value(&self) -> f64 {
        let inner = if self.invert {
            recip_beta_scaled(self.x, self.y, self.divisor)
        } else {
            beta_positive(self.x, self.y)
        };
        let pref = (self.num[0] / self.den[0]) * (self.num[1] / self.den[1]) / self.den[2];
        let v = pref * (inner * self.corr);
        if v.is_finite() && v != 0.0 {
            return v;
        }
        // an intermediate left the range: go through ln|B|
        let l = self.ln_abs();
        self.sign() * l.exp()
    }
}

/// Is `x` a non-positive integer (the poles of Γ, also ±∞ excluded)?
#[inline]
fn is_pole(x: f64) -> bool {
    x.is_finite() && is_nonpositive_integer(x)
}

/// Cephes / SciPy convention at a pole n = 0, −1, −2, ... of Γ(a) with the
/// other argument m: (−1)^m B(1 − n − m, m) if m is an integer with
/// 1 − n − m > 0 (the limit along the integers), +∞ otherwise.  Returns the
/// sign and the positive pair (or `None` for an infinite value).
fn beta_at_pole(n: f64, m: f64) -> (f64, Option<(f64, f64)>) {
    if m.is_finite() && m == m.floor() && 1.0 - n - m > 0.0 {
        let sign = if (0.5 * m).floor() * 2.0 == m {
            1.0
        } else {
            -1.0
        };
        if m > 0.0 {
            return (sign, Some((1.0 - n - m, m)));
        }
        return (sign, None);
    }
    (1.0, None)
}

/// Shared classification of B(a, b) for real a, b.
enum BetaCase {
    Nan,
    /// ±∞
    Infinite(f64),
    /// ±0 (a + b at a pole of Γ)
    Zero(f64),
    /// sign · B(x, y), x, y > 0
    Positive(f64, f64, f64),
    Reflected(Reflected),
}

fn classify_beta(a: f64, b: f64) -> BetaCase {
    if a.is_nan() || b.is_nan() {
        return BetaCase::Nan;
    }
    if is_pole(a) || is_pole(b) {
        let (n, m) = if is_pole(a) { (a, b) } else { (b, a) };
        return match beta_at_pole(n, m) {
            (sign, Some((x, y))) => BetaCase::Positive(sign, x, y),
            (sign, None) => BetaCase::Infinite(sign * f64::INFINITY),
        };
    }
    if a > 0.0 && b > 0.0 {
        return BetaCase::Positive(1.0, a, b);
    }
    if a.is_infinite() || b.is_infinite() {
        // B(a, ±∞) with a < 0 (or a = −∞) has no limit
        return BetaCase::Nan;
    }
    let (a, b) = ordered(a, b);
    let c = two_sum(a, b);
    if c.lo == 0.0 && is_pole(c.hi) {
        // 1/Γ(a + b) = 0
        return BetaCase::Zero(gammasgn_f64(a) * gammasgn_f64(b));
    }
    BetaCase::Reflected(Reflected::new(a, b))
}

/// B(a, b) = Γ(a)Γ(b)/Γ(a + b) for all real a, b (SciPy conventions):
/// negative non-integer arguments by the reflection formula (reduced to a
/// beta function of positive arguments, with the rounding of 1 − a, a + b,
/// … corrected to first order); 0 where a + b is a pole of Γ; at a pole
/// n = 0, −1, … of Γ(a) (checked first) or Γ(b): (−1)^m B(1 − n − m, m) if
/// the other argument m is an integer with 1 − n − m > 0, else +∞
/// (−∞ for the sign (−1)^m when m ≤ 0); NaN for NaN and for an infinite
/// argument paired with a non-positive one.
pub(crate) fn beta_general(a: f64, b: f64) -> f64 {
    match classify_beta(a, b) {
        BetaCase::Nan => f64::NAN,
        BetaCase::Infinite(v) => v,
        BetaCase::Zero(sign) => sign * 0.0,
        BetaCase::Positive(sign, x, y) => sign * beta_positive(x, y),
        BetaCase::Reflected(r) => r.value(),
    }
}

/// ln|B(a, b)| for all real a, b, with the conventions of [`beta_general`]
/// (+∞ at the poles, −∞ where B = 0, as SciPy's `betaln`).
pub(crate) fn betaln_general(a: f64, b: f64) -> f64 {
    match classify_beta(a, b) {
        BetaCase::Nan => f64::NAN,
        BetaCase::Infinite(_) => f64::INFINITY,
        BetaCase::Zero(_) => f64::NEG_INFINITY,
        BetaCase::Positive(_, x, y) => betaln_positive(x, y),
        BetaCase::Reflected(r) => r.ln_abs(),
    }
}

// ---------------------------------------------------------------------------
// n! · x^(−p) · r (polygamma for huge arguments)
// ---------------------------------------------------------------------------

/// ln n! in double-double: the exact product for n ≤ 170 (n! < f64::MAX),
/// the Stirling form (m − ½) ln m − m + ½ ln 2π + δ(m), m = n + 1, beyond.
fn ln_factorial_dd(n: u32) -> Dd {
    if n <= 170 {
        let mut p = Dd::from_f64(1.0);
        for i in 2..=n {
            p = p.mul_f64(f64::from(i));
        }
        return ln_dd(p);
    }
    let m = f64::from(n) + 1.0;
    two_sum(m, -0.5)
        .mul(ln_dd(Dd::from_f64(m)))
        .sub(Dd::from_f64(m))
        .add(Dd {
            hi: HALF_LN_2PI_HI,
            lo: HALF_LN_2PI_LO,
        })
        .add(Dd::from_f64(stirling_delta(m)))
}

/// n! · x^(−p) · r for x > 0, r > 0 (finite), with the exponent
/// ln n! − p ln x + ln r assembled in double-double, so the result is
/// relatively accurate (a few ulp) wherever it is representable, however
/// large n! or x^p are.
pub(crate) fn factorial_pow_scaled(n: u32, x: f64, p: f64, r: f64) -> f64 {
    let e = ln_factorial_dd(n)
        .sub(ln_dd(Dd::from_f64(x)).mul_f64(p))
        .add(Dd::from_f64(r.ln()));
    exp_dd(e)
}

// ---------------------------------------------------------------------------
// Γ(a)/Γ(b)
// ---------------------------------------------------------------------------

/// Γ(a)/Γ(b) for a, b ≥ 10 through the Stirling form with a double-double
/// exponent: ln Γ(a) − ln Γ(b) = (a − ½) ln(a/b) + (a − b)(ln b − 1) +
/// δ(a) − δ(b).  (`ln_dd` is relatively accurate for a/b near 1, so the
/// a ≈ b case does not cancel.)
pub(crate) fn gamma_ratio_large(a: f64, b: f64) -> f64 {
    let d = two_sum(a, -b); // a − b, exact as hi + lo
    let ln_a_over_b = ln_dd(Dd::from_f64(a).div(Dd::from_f64(b)));
    let ln_b = ln_dd(Dd::from_f64(b));
    let a_half = two_sum(a, -0.5);
    // (a − ½) ln a − (b − ½) ln b − a + b
    //   = (a − ½) ln(a/b) + (a − b) ln b − (a − b)
    let e = a_half
        .mul(ln_a_over_b)
        .add(d.mul(ln_b))
        .sub(d)
        .add(Dd::from_f64(stirling_delta(a) - stirling_delta(b)));
    exp_dd(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_dd_matches_ln() {
        for &x in &[1e-300, 0.3, 1.0, 1.5, 2.0, 10.0, 1234.5, 1e300] {
            let v = ln_dd(Dd::from_f64(x)).value();
            assert!((v - x.ln()).abs() <= 2e-16 * x.ln().abs().max(1.0), "{x}");
        }
        // ln(1 + 2^-60) needs the lo part
        let v = ln1p_dd(Dd::from_f64(2f64.powi(-60))).value();
        assert_eq!(v, 2f64.powi(-60));
    }

    #[test]
    fn sinpi_exact_reduction() {
        assert_eq!(sinpi(1e300), 0.0);
        assert_eq!(sinpi(-3.0), 0.0);
        assert_eq!(sinpi(0.5), 1.0);
        assert_eq!(sinpi(-0.5), -1.0);
        assert_eq!(sinpi(2.5), 1.0);
        assert_eq!(sinpi(-170.5), -1.0);
        assert!((sinpi(1e10 + 0.25) - std::f64::consts::FRAC_1_SQRT_2).abs() < 2e-16);
    }

    #[test]
    fn gammasgn_parity() {
        assert_eq!(gammasgn_f64(-0.5), -1.0);
        assert_eq!(gammasgn_f64(-1.5), 1.0);
        assert_eq!(gammasgn_f64(-2.5), -1.0);
        assert_eq!(gammasgn_f64(-200.5), -1.0);
        assert_eq!(gammasgn_f64(-201.5), 1.0);
    }
}
