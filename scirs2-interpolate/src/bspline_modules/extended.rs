//! Floating-point numbers with an extended exponent.
//!
//! The B-spline code uses them where an intermediate quantity can leave the range of the
//! floating-point type although the result does not: knot differences of nodes near
//! `+-f64::MAX`, ratios of subnormal knot gaps, coefficients of derivative / antiderivative
//! splines of data near `f64::MAX`.  A value is `m * 2^e` with `|m|` in `[1/2, 1)` (or
//! `m = 0`) and an `i64` exponent, so that no operation overflows or underflows; the
//! mantissa operations round exactly like the same operations on plain floating-point
//! numbers do whenever those stay in the normal range, so results that are representable
//! are bit-identical to the plain computation there.

use scirs2_core::numeric::Float;

use crate::advanced::barycentric::{frexp, ldexp};

/// Exponent used for zero (smaller than every exponent of a non-zero value, and far enough
/// from `i64::MIN` that sums of a few exponents cannot overflow).
const ZERO_EXP: i64 = i64::MIN / 8;

/// `m * 2^e` with `|m|` in `[1/2, 1)`, or zero (`m = 0`).  Non-finite mantissas propagate
/// (NaN / infinite inputs).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ext<T> {
    m: T,
    e: i64,
}

/// `2^k * v` for an `i64` exponent (saturating far outside the range of `T`).
fn ldexp_i64<T: Float>(v: T, k: i64) -> T {
    ldexp(v, k.clamp(-1_000_000, 1_000_000) as i32)
}

impl<T: Float> Ext<T> {
    /// Zero.
    pub(crate) fn zero() -> Self {
        Self {
            m: T::zero(),
            e: ZERO_EXP,
        }
    }

    /// The value of a floating-point number (exact).
    pub(crate) fn from_float(v: T) -> Self {
        if v == T::zero() {
            return Self::zero();
        }
        let (m, e) = frexp(v);
        Self { m, e: i64::from(e) }
    }

    /// `m * 2^e` normalised.
    fn normalised(m: T, e: i64) -> Self {
        if m == T::zero() {
            return Self::zero();
        }
        if !m.is_finite() {
            return Self { m, e };
        }
        let (mm, ee) = frexp(m);
        Self {
            m: mm,
            e: e + i64::from(ee),
        }
    }

    /// `a - b` of two floating-point numbers, rounded once, without overflow.
    pub(crate) fn difference(a: T, b: T) -> Self {
        let d = a - b;
        if d.is_finite() || !a.is_finite() || !b.is_finite() {
            return Self::from_float(d);
        }
        // |a - b| > max: both are large, so their halves are exact and the halved
        // difference rounds exactly like the full one
        let two = T::one() + T::one();
        let mut r = Self::from_float(a / two - b / two);
        if r.m != T::zero() {
            r.e += 1;
        }
        r
    }

    /// Whether the value is zero.
    pub(crate) fn is_zero(&self) -> bool {
        self.m == T::zero()
    }

    /// `-self`.
    pub(crate) fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }

    /// `self + other`, rounded once.
    pub(crate) fn add(self, other: Self) -> Self {
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let e = self.e.max(other.e);
        let s = ldexp_i64(self.m, self.e - e) + ldexp_i64(other.m, other.e - e);
        Self::normalised(s, e)
    }

    /// `self - other`, rounded once.
    pub(crate) fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    /// `self * other`, rounded once.
    pub(crate) fn mul(self, other: Self) -> Self {
        if self.is_zero() || other.is_zero() {
            if self.m.is_finite() && other.m.is_finite() {
                return Self::zero();
            }
            return Self {
                m: self.m * other.m,
                e: 0,
            };
        }
        Self::normalised(self.m * other.m, self.e + other.e)
    }

    /// `self / other`, rounded once (a zero divisor gives a non-finite mantissa).
    pub(crate) fn div(self, other: Self) -> Self {
        if other.is_zero() {
            return Self {
                m: self.m / other.m,
                e: 0,
            };
        }
        if self.is_zero() {
            return Self::zero();
        }
        Self::normalised(self.m / other.m, self.e - other.e)
    }

    /// `self * v` for a floating-point number `v`.
    pub(crate) fn scale(self, v: T) -> Self {
        self.mul(Self::from_float(v))
    }

    /// The nearest floating-point number (`+-inf` above the range, correctly rounded
    /// subnormal or zero below it; NaN propagates).
    pub(crate) fn to_float(self) -> T {
        if self.is_zero() {
            return T::zero();
        }
        if !self.m.is_finite() {
            return self.m;
        }
        ldexp_i64(self.m, self.e)
    }
}

/// Plain floating-point operations that record whether the matching [`Ext`] operation would
/// have produced the same bits.
///
/// An [`Ext`] operation rounds its exact result once to the precision of `T`; the plain
/// operation rounds it once to the nearest number of `T`.  The two agree whenever the plain
/// result is finite and not affected by gradual underflow:
///
/// * `a + b`, `a - b`: always when the result is finite (a sum of two numbers of `T` that lies
///   in the subnormal range is exact, in both arithmetics);
/// * `a * b`, `a / b`: when the result is finite and normal, or zero because an operand
///   (the dividend) is zero; a product or quotient that underflows into the subnormal range or
///   to zero is rounded differently.
///
/// The only other difference is the sign of zero ([`Ext`] has no signed zero): a signed zero
/// can change the sign of a zero result but never a non-zero one (`v + (+-0) = v`, products and
/// quotients of a zero are zeros, and the code compares zeros only with `==`), so the callers
/// canonicalise their final results with [`PlainGuard::out`].  A computation run through the
/// guard therefore yields bit for bit what the same computation in [`Ext`] followed by
/// [`Ext::to_float`] yields as long as [`PlainGuard::ok`] stays `true`; the callers use the
/// plain result then and repeat the computation in [`Ext`] otherwise.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlainGuard {
    /// `false` as soon as one result might differ from the [`Ext`] result
    pub(crate) ok: bool,
}

impl PlainGuard {
    pub(crate) fn new() -> Self {
        Self { ok: true }
    }

    /// `v` with a zero made `+0`, as [`Ext::to_float`] returns it.
    #[inline]
    pub(crate) fn out<T: Float>(v: T) -> T {
        v + T::zero()
    }

    #[inline]
    pub(crate) fn add<T: Float>(&mut self, a: T, b: T) -> T {
        let r = a + b;
        // written so that NaN fails the test
        self.ok &= r.abs() <= T::max_value();
        r
    }

    #[inline]
    pub(crate) fn sub<T: Float>(&mut self, a: T, b: T) -> T {
        let r = a - b;
        self.ok &= r.abs() <= T::max_value();
        r
    }

    #[inline]
    pub(crate) fn mul<T: Float>(&mut self, a: T, b: T) -> T {
        let r = a * b;
        let m = r.abs();
        // Written so that NaN fails the test.  The smallest normal number itself is not
        // accepted: an exact product just below it (within half a quantum) is rounded up to it
        // here, while the extended exponent keeps the value below.
        let normal = m > T::min_positive_value() && m <= T::max_value();
        self.ok &= normal || (r == T::zero() && (a == T::zero() || b == T::zero()));
        r
    }

    #[inline]
    pub(crate) fn div<T: Float>(&mut self, a: T, b: T) -> T {
        let r = a / b;
        let m = r.abs();
        // (the smallest normal number is not accepted, as in `mul`)
        let normal = m > T::min_positive_value() && m <= T::max_value();
        self.ok &= normal || (r == T::zero() && a == T::zero() && b != T::zero());
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_matches_plain_floating_point_in_the_normal_range() {
        let values = [3.0f64, -1.25, 0.1, 7.5e-3, -2.0e5, 1.0 / 3.0];
        for &a in &values {
            for &b in &values {
                let (ea, eb) = (Ext::from_float(a), Ext::from_float(b));
                assert_eq!(ea.add(eb).to_float().to_bits(), (a + b).to_bits());
                assert_eq!(ea.sub(eb).to_float().to_bits(), (a - b).to_bits());
                assert_eq!(ea.mul(eb).to_float().to_bits(), (a * b).to_bits());
                assert_eq!(ea.div(eb).to_float().to_bits(), (a / b).to_bits());
                assert_eq!(
                    Ext::difference(a, b).to_float().to_bits(),
                    (a - b).to_bits()
                );
            }
        }
    }

    #[test]
    fn no_intermediate_overflow_or_underflow() {
        // (1.7e308 - (-1.7e308)) / (2 * 1.7e308) = 1 although the difference overflows
        let d = Ext::difference(1.7e308f64, -1.7e308);
        let span = Ext::from_float(1.7e308f64).scale(2.0);
        assert_eq!(d.div(span).to_float(), 1.0);
        assert!(d.to_float().is_infinite());
        // subnormal gaps: (3 * 2^-1074) / (2^-1074) = 3, 1 / 2^-1074 overflows
        let g = Ext::difference(4.0 * f64::from_bits(1), f64::from_bits(1));
        assert_eq!(g.div(Ext::from_float(f64::from_bits(1))).to_float(), 3.0);
        assert!(Ext::from_float(1.0f64).div(g).to_float().is_infinite());
        // 1e300 * 1e300 / 1e300 = 1e300
        let big = Ext::from_float(1e300f64);
        let r = big.mul(big).div(big).to_float();
        assert!((r - 1e300).abs() <= 1e284);
    }
}
