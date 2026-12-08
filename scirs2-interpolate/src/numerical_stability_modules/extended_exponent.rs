//! Extended-exponent arithmetic and scaled cubic Hermite pieces for the 1-D interpolants.
//!
//! # Why
//!
//! The knot derivative `d = dy / dx` of a piecewise cubic can lie far outside the range of the
//! floating-point type although every value of the interpolant is an ordinary number
//! (`x = [0, 1e200]`, `y = [0, 1e-200]`: the slope is `1e-400`; the interpolant is the chord).
//! Stored as a plain float such a slope becomes `0` or `inf` and the interpolant changes shape
//! or disappears.  The same happens to intermediate quantities of the derivative rules (a
//! secant, a difference `y1 - y0` of two ordinates of opposite sign near the largest number)
//! and of the evaluation (`h * d`, `3 (y1 - y0)`).
//!
//! # What
//!
//! * [`Xf`] is a number `m * 2^e` with a floating-point mantissa `|m|` in `[1, 2)` and an
//!   `i64` exponent.  Its `+ - * /` round the mantissa exactly as the plain operation would
//!   and can neither overflow nor underflow, so a formula evaluated in `Xf` yields the result
//!   of the same formula in plain arithmetic whenever that one stays in range, and the
//!   correctly scaled result otherwise.
//! * [`Scalar`] is the small set of operations a derivative rule or a piece formula needs; it
//!   is implemented by the plain float types and by [`Xf`], so every rule is written once.
//! * [`knot_slopes`] runs a [`SlopeRule`] in a *frame* (gaps divided by the power of two
//!   that brings the largest gap into `[1, 2)`, ordinate differences likewise): on plain
//!   numbers when all gaps and all non-zero differences lie within a factor `2^-WINDOW` of
//!   the largest one and no derivative comes out more than `2^-791` (`f64`) below the unit of
//!   the frame (a component of a spline that has decayed over hundreds of knots of constant
//!   data), and on [`Xf`] otherwise.  Both paths perform the same operations on the same
//!   mantissas, so they agree bit for bit where both apply.
//! * [`HermitePieces`] stores, per interval, the scaled end slopes `h d_i`, `h d_{i+1}`
//!   (the units of `y`) divided by the power of two `2^k` that brings the largest of
//!   `|y_i|, |y_{i+1}|, |h d_i|, |h d_{i+1}|` into `[1, 2)`, and that power.  A piece is
//!   evaluated on these normalised numbers and the result is multiplied by `2^k` (and
//!   divided by the gap for derivatives, multiplied by it for integrals) with one rounding.
//!   Whenever a plain operation could over- or underflow (a result below `2^-1012` on the
//!   normalised numbers, a gap or an offset far from one, a segment that does not fit one
//!   power of two) the same formula is evaluated in [`Xf`].
//!
//! # Guarantees
//!
//! For finite input, with `u = (x - x_i) / h_i`:
//!
//! * no intermediate over- or underflow can change a result: the value returned is the
//!   formula's value with the rounding errors it has for ordinary data, converted to the
//!   floating-point type once.  It is infinite exactly when the rounded result exceeds the
//!   largest number (the callers report that as `InterpolateError::Overflow`) and a subnormal
//!   number or zero when it lies below the normal range;
//! * multiplying all abscissae by `2^a` and all ordinates by `2^b` multiplies every result by
//!   the corresponding power of two exactly (bit for bit) as long as the scaled inputs are
//!   exact and the result is a normal number: the frame of a derivative rule and the
//!   normalised numbers a piece is evaluated on do not depend on `a` and `b`, and the
//!   shortcuts that do depend on the absolute size of the data (plain numbers for a rule,
//!   division by the gap itself, plain summation of an integral) are taken only where no
//!   operation can over- or underflow, where they perform the same operations on the same
//!   mantissas (unit-tested bit for bit against the extended path).
//!
//! # Limits
//!
//! * A segment whose four numbers span more than `2^966` (`f64`; `2^99` for `f32`) or exceed
//!   the largest number, a query closer than `2^-1022 h` to the left knot, and a result below
//!   `2^-1012` of the segment's magnitude are evaluated in [`Xf`] (correct, several times
//!   slower).
//! * The accuracy is the one of the formulas: an error of a few `eps` times the sum of the
//!   absolute values of the terms (`|y_i|`, `|y_{i+1}|`, `|h d_i|`, `|h d_{i+1}|` weighted by
//!   the basis polynomials taken monomial by monomial), not of the result.
//! * In particular the second derivative of a piece, `((6 - 12 u) (y_{i+1} - y_i) +
//!   (6 u - 4) h d_i + (6 u - 2) h d_{i+1}) / h^2`, and its third derivative,
//!   `6 (h d_i + h d_{i+1} - 2 (y_{i+1} - y_i)) / h^3`, are differences that cancel where
//!   the piece is nearly a straight line on its own scale, typically on an interval that is
//!   much shorter than its neighbours: the error, a few
//!   `eps (|y_{i+1} - y_i| + |h d_i| + |h d_{i+1}|) / h^2`, can then exceed the result.  For
//!   the interpolants that are *defined* by their knot derivatives (PCHIP, Akima, the
//!   monotone rules) this is the quantity asked for.  The C2 cubic spline does not use
//!   these two formulas: it takes its second and third derivative from the second
//!   derivatives at the knots, which have a linear system of their own
//!   (`spline_modules::systems`, `spline_modules::moments`).
//! * The knot derivatives are as accurate as their rule: the local rules are sums of a few
//!   terms formed from neighbouring secants; for the spline systems see
//!   `spline_modules::systems`.
//! * A NaN argument is not an input of this module: the callers reject it
//!   ([`reject_nan`]).

use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::numeric::Float;
use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

// ------------------------------------------------------------------------------------------
// binary exponents
// ------------------------------------------------------------------------------------------

/// `e` with `|v|` in `[2^(e-1), 2^e)`; 0 for zero and for non-finite `v`.
#[inline]
pub(crate) fn exponent_of<F: Float>(v: F) -> i32 {
    // `f32` and `f64` convert to `f64` exactly, and the bits of that give the exponent
    // without a function call (this runs in the evaluation paths)
    if let Some(d) = v.to_f64() {
        if d.is_finite() && d != 0.0 {
            let bits = d.to_bits();
            let raw = ((bits >> 52) & 0x7ff) as i32;
            if raw != 0 {
                return raw - 1022;
            }
            let mantissa = bits & 0x000f_ffff_ffff_ffff;
            return 64 - mantissa.leading_zeros() as i32 - 1074;
        }
    }
    // zero, non-finite numbers, and types wider than `f64`
    if v == F::zero() || !v.is_finite() {
        return 0;
    }
    let (mantissa, exponent, _) = v.integer_decode();
    i32::from(exponent) + 64 - mantissa.leading_zeros() as i32
}

/// Exponent (in the sense of [`exponent_of`]) of the largest finite number: 1024 for `f64`.
#[inline]
pub(crate) fn max_exponent<F: Float>() -> i32 {
    exponent_of(F::max_value())
}

/// Exponent of the smallest positive normal number: -1021 for `f64`.
#[inline]
pub(crate) fn min_exponent<F: Float>() -> i32 {
    exponent_of(F::min_positive_value())
}

/// Number of mantissa digits: 53 for `f64`.
#[inline]
pub(crate) fn digits<F: Float>() -> i32 {
    2 - exponent_of(F::epsilon())
}

/// `2^k`, exact, for every `k` for which it is a normal number of `F` (and of `f64`, through
/// which it is built); `None` otherwise.
#[inline]
pub(crate) fn pow2<F: Float>(k: i32) -> Option<F> {
    let lo = (min_exponent::<F>() - 1).max(-1022);
    let hi = (max_exponent::<F>() - 1).min(1023);
    if k < lo || k > hi {
        return None;
    }
    F::from(f64::from_bits(((k + 1023) as u64) << 52))
}

/// `(m, e)` with `v = m * 2^e` and `|m|` in `[1, 2)`, exactly, for finite non-zero `v`
/// (subnormal numbers included); `(v, 0)` for zero and non-finite `v`.
#[inline]
pub(crate) fn normalize<F: Float>(v: F) -> (F, i32) {
    if v == F::zero() || !v.is_finite() {
        return (v, 0);
    }
    let e = exponent_of(v) - 1;
    if let Some(p) = pow2::<F>(-e) {
        // exact: the product is in [1, 2)
        return (v * p, e);
    }
    // the largest and the subnormal numbers: two exact steps
    let half = -e / 2;
    match (pow2::<F>(half), pow2::<F>(-e - half)) {
        (Some(p), Some(q)) => (v * p * q, e),
        _ => (F::nan(), 0),
    }
}

/// `v * 2^k` with a single rounding: exact when the result is a normal number, the correctly
/// rounded subnormal number or zero below, infinite above the largest number.
#[inline]
pub(crate) fn ldexp<F: Float>(v: F, k: i64) -> F {
    if k == 0 || v == F::zero() || !v.is_finite() {
        return v;
    }
    if k >= -1022 && k <= 1023 {
        if let Some(p) = pow2::<F>(k as i32) {
            // one multiplication by an exact power of two is correctly rounded
            return v * p;
        }
    }
    ldexp_general(v, k)
}

#[cold]
#[inline(never)]
fn ldexp_general<F: Float>(v: F, k: i64) -> F {
    let (m, e) = normalize(v);
    let t = i64::from(e) + k;
    let top = i64::from(max_exponent::<F>()) - 1;
    let bottom = i64::from(min_exponent::<F>()) - 1;
    if t > top {
        return if v > F::zero() {
            F::infinity()
        } else {
            F::neg_infinity()
        };
    }
    if t >= bottom {
        return match pow2::<F>(t as i32) {
            Some(p) => m * p,
            None => F::nan(),
        };
    }
    if t < bottom - i64::from(digits::<F>()) - 2 {
        return if v > F::zero() { F::zero() } else { -F::zero() };
    }
    // subnormal result: m * 2^bottom is exact, the second factor is a normal power of two,
    // so the only rounding is the last multiplication
    match (pow2::<F>(bottom as i32), pow2::<F>((t - bottom) as i32)) {
        (Some(p), Some(q)) => (m * p) * q,
        _ => F::nan(),
    }
}

/// Dynamic range `2^WINDOW` (gaps, non-zero ordinate differences) up to which the slope rules
/// run on plain numbers: 169 binades for `f64`, 20 for `f32`.  Within it no product or
/// quotient of the rules leaves the normal range (the smallest is about `2^-(3 W + 2 p + 8)`,
/// `p` the mantissa digits).
#[inline]
pub(crate) fn window<F: Float>() -> i32 {
    (max_exponent::<F>() - min_exponent::<F>() - 12) / 12
}

/// Smallest magnitude, in the units of the frame, of a non-zero knot derivative that the plain
/// path of [`knot_slopes`] returns: `2^(WINDOW + digits + 8)` times the smallest normal number
/// (`2^-791` for `f64`, `2^-73` for `f32`).
///
/// The local rules produce nothing that small (see [`window`]).  A component of the solution
/// of a spline system, however, decays geometrically away from the data that excite it (by
/// `2 - sqrt(3)` per knot on a uniform grid, by no more than about `2^-(WINDOW + 3)` per knot
/// within the window) and reaches the bottom of the range after some hundred knots of
/// constant data (after 66 knots in `f32`); there the recurrences on plain numbers would
/// round to subnormal numbers and then to zero.  A derivative above this floor was formed
/// from normal numbers with all their digits (its neighbour times a ratio of gaps); a
/// smaller one sends the whole computation to the extended path.
#[inline]
fn slope_floor<F: Float>() -> F {
    match pow2::<F>(min_exponent::<F>() + window::<F>() + digits::<F>() + 8) {
        Some(p) => p,
        None => F::min_positive_value(),
    }
}

/// A result of a piece formula on normalised numbers (the largest input is below 2) is used as
/// it is when it is at least this large (`2^10` times the smallest normal number): the
/// underflow of an intermediate product (an error of half the smallest subnormal number, not
/// amplified because the products of a factor of magnitude one or more with the normalised
/// numbers cannot underflow) changes it by less than `eps / 100`.  Smaller results are
/// recomputed in [`Xf`].
#[inline]
pub(crate) fn floor_value<F: Float>() -> F {
    F::min_positive_value() * F::from(1024.0).unwrap_or_else(F::one)
}

/// `2^q` with `q` a fifth of the exponent range below one (`2^204` for `f64`, `2^25` for
/// `f32`): quantities between `2^-q` and `2^q` can be divided by one another three times, or
/// multiplied four times, without leaving the normal range.
#[inline]
pub(crate) fn moderate<F: Float>() -> F {
    match pow2::<F>(-min_exponent::<F>() / 5) {
        Some(p) => p,
        None => F::one(),
    }
}

// ------------------------------------------------------------------------------------------
// Xf
// ------------------------------------------------------------------------------------------

/// `m * 2^e`: a floating-point mantissa with `|m|` in `[1, 2)` (or `m = 0`, `e = 0`) and an
/// integer exponent.  See the module documentation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Xf<F> {
    m: F,
    e: i64,
}

impl<F: Float> Xf<F> {
    /// Zero.
    #[inline]
    pub(crate) fn zero() -> Self {
        Self { m: F::zero(), e: 0 }
    }

    /// `self == 0`.
    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.m == F::zero()
    }

    /// The number `v`.
    #[inline]
    pub(crate) fn new(v: F) -> Self {
        let (m, e) = normalize(v);
        Self { m, e: i64::from(e) }
    }

    /// `m * 2^e` for any finite `m`.
    #[inline]
    pub(crate) fn from_parts(m: F, e: i64) -> Self {
        let (mm, de) = normalize(m);
        if mm == F::zero() {
            return Self { m: mm, e: 0 };
        }
        Self {
            m: mm,
            e: e + i64::from(de),
        }
    }

    /// The nearest number of `F`: infinite above the range, subnormal or zero below it.
    #[inline]
    pub(crate) fn to_f(self) -> F {
        ldexp(self.m, self.e)
    }

    /// `self * 2^k`.
    #[inline]
    pub(crate) fn shift(self, k: i64) -> Self {
        if self.m == F::zero() {
            self
        } else {
            Self {
                m: self.m,
                e: self.e + k,
            }
        }
    }

    /// `e` with `|self|` in `[2^(e-1), 2^e)` (0 for zero).
    #[inline]
    pub(crate) fn exponent(self) -> i64 {
        if self.m == F::zero() {
            0
        } else {
            self.e + 1
        }
    }

    /// The mantissa scaled to the exponent `e`: `self / 2^e` as a plain number (callers make
    /// sure that it is neither huge nor inexact).
    #[inline]
    pub(crate) fn scaled_to(self, e: i64) -> F {
        ldexp(self.m, self.e - e)
    }
}

impl<F: Float> PartialEq for Xf<F> {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl<F: Float> PartialOrd for Xf<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.m.is_nan() || other.m.is_nan() {
            return None;
        }
        let zero = F::zero();
        let sign = |v: F| -> i8 {
            if v > zero {
                1
            } else if v < zero {
                -1
            } else {
                0
            }
        };
        let (sa, sb) = (sign(self.m), sign(other.m));
        if sa != sb {
            return Some(sa.cmp(&sb));
        }
        if sa == 0 {
            return Some(Ordering::Equal);
        }
        // same non-zero sign: larger exponent means larger magnitude
        let magnitude = match self.e.cmp(&other.e) {
            Ordering::Equal => self.m.abs().partial_cmp(&other.m.abs())?,
            unequal => unequal,
        };
        Some(if sa > 0 {
            magnitude
        } else {
            magnitude.reverse()
        })
    }
}

impl<F: Float> Neg for Xf<F> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }
}

impl<F: Float> Mul for Xf<F> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let m = self.m * rhs.m;
        if m == F::zero() {
            return Self { m, e: 0 };
        }
        let e = self.e + rhs.e;
        let two = F::one() + F::one();
        // |m| in [1, 4)
        if m.abs() >= two {
            Self {
                m: m / two,
                e: e + 1,
            }
        } else {
            Self { m, e }
        }
    }
}

impl<F: Float> Div for Xf<F> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let m = self.m / rhs.m;
        if m == F::zero() || !m.is_finite() {
            // 0 / x, or a division by zero (NaN / infinity: the callers test `finite`)
            return Self { m, e: 0 };
        }
        let e = self.e - rhs.e;
        // |m| in (1/2, 2)
        if m.abs() < F::one() {
            Self { m: m + m, e: e - 1 }
        } else {
            Self { m, e }
        }
    }
}

impl<F: Float> Add for Xf<F> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        if rhs.m == F::zero() {
            return self;
        }
        if self.m == F::zero() {
            return rhs;
        }
        let (hi, lo) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let gap = hi.e - lo.e;
        // below 2^-(p + 2) of the larger term the smaller one cannot change the rounded sum
        if gap > i64::from(digits::<F>()) + 2 {
            return hi;
        }
        let aligned = match pow2::<F>(-(gap as i32)) {
            Some(p) => lo.m * p,
            None => return hi,
        };
        Self::from_parts(hi.m + aligned, hi.e)
    }
}

impl<F: Float> Sub for Xf<F> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

// ------------------------------------------------------------------------------------------
// Scalar
// ------------------------------------------------------------------------------------------

/// The arithmetic a derivative rule or a piece formula needs, implemented by the plain float
/// types and by [`Xf`].
pub(crate) trait Scalar:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The floating-point type behind the scalar.
    type Real: Float;
    /// A small integer (`int(0)`, `int(1)` are zero and one).
    fn int(k: i32) -> Self;
    /// A constant of the underlying float type (a pure number, e.g. `1e-9`).
    fn real(v: Self::Real) -> Self;
    /// Absolute value.
    fn magnitude(self) -> Self;
    /// `false` for NaN and infinities.
    fn finite(self) -> bool;
    /// `self == 0`.
    #[inline]
    fn vanishes(self) -> bool {
        self == Self::int(0)
    }
    /// `self > 0`.
    #[inline]
    fn positive(self) -> bool {
        self > Self::int(0)
    }
    /// `self < 0`.
    #[inline]
    fn negative(self) -> bool {
        self < Self::int(0)
    }
    /// The smaller of two numbers (`self` on a tie or an unordered pair).
    #[inline]
    fn min_of(self, other: Self) -> Self {
        if other < self {
            other
        } else {
            self
        }
    }
    /// The larger of two numbers (`self` on a tie or an unordered pair).
    #[inline]
    fn max_of(self, other: Self) -> Self {
        if other > self {
            other
        } else {
            self
        }
    }
}

impl<F: Float> Scalar for F {
    type Real = F;
    #[inline]
    fn int(k: i32) -> Self {
        F::from(k).unwrap_or_else(F::nan)
    }
    #[inline]
    fn real(v: F) -> Self {
        v
    }
    #[inline]
    fn magnitude(self) -> Self {
        self.abs()
    }
    #[inline]
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl<F: Float> Scalar for Xf<F> {
    type Real = F;
    #[inline]
    fn int(k: i32) -> Self {
        Self::new(F::from(k).unwrap_or_else(F::nan))
    }
    #[inline]
    fn real(v: F) -> Self {
        Self::new(v)
    }
    #[inline]
    fn magnitude(self) -> Self {
        Self {
            m: self.m.abs(),
            e: self.e,
        }
    }
    #[inline]
    fn finite(self) -> bool {
        self.m.is_finite()
    }
}

/// `true` when `a` and `b` are both positive, both negative or both exactly zero (the equality
/// of `numpy.sign`).
#[inline]
pub(crate) fn same_sign<S: Scalar>(a: S, b: S) -> bool {
    (a.positive() && b.positive())
        || (a.negative() && b.negative())
        || (a.vanishes() && b.vanishes())
}

/// `true` when `a` and `b` are both strictly positive or both strictly negative.
#[inline]
pub(crate) fn strictly_same_sign<S: Scalar>(a: S, b: S) -> bool {
    (a.positive() && b.positive()) || (a.negative() && b.negative())
}

/// `true` when `a` and `b` are non-zero with opposite signs.
#[inline]
pub(crate) fn opposite_sign<S: Scalar>(a: S, b: S) -> bool {
    (a.positive() && b.negative()) || (a.negative() && b.positive())
}

/// `sign(v)` as a scalar: 1, -1 or 0.
#[inline]
pub(crate) fn signum<S: Scalar>(v: S) -> S {
    if v.positive() {
        S::int(1)
    } else if v.negative() {
        -S::int(1)
    } else {
        S::int(0)
    }
}

// ------------------------------------------------------------------------------------------
// knot slopes
// ------------------------------------------------------------------------------------------

/// A quantity of the units `x^px y^py` that a rule needs besides the gaps and the ordinate
/// differences (an end slope: `px = -1, py = 1`; an end second derivative: `px = -2, py = 1`;
/// a length: `px = 1, py = 0`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Extra<F> {
    pub(crate) value: Xf<F>,
    pub(crate) px: i32,
    pub(crate) py: i32,
}

/// A rule that turns the knot gaps `h_i = x_{i+1} - x_i` and the ordinate differences
/// `dy_i = y_{i+1} - y_i` into the knot derivatives `d_i` (units `y / x`).  It must be
/// homogeneous: scaling `h` by `s` and `dy` by `t` (and the extras according to their units)
/// scales the result by `t / s`.
pub(crate) trait SlopeRule<F: Float> {
    /// Further inputs of the rule, see [`Extra`].
    fn extras(&self, _x: &[F]) -> Vec<Extra<F>> {
        Vec::new()
    }

    /// The knot derivatives (`h.len() + 1` numbers).
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        extras: &[S],
    ) -> InterpolateResult<Vec<S>>;
}

/// `b - a` without overflow.
#[inline]
pub(crate) fn difference<F: Float>(a: F, b: F) -> Xf<F> {
    let d = b - a;
    if d.is_finite() {
        Xf::new(d)
    } else {
        // only the largest numbers get here: halving them is exact
        let two = F::one() + F::one();
        Xf::new(b / two - a / two).shift(1)
    }
}

/// The knot derivatives returned by [`knot_slopes`].
#[derive(Debug, Clone)]
pub(crate) struct KnotSlopes<F> {
    repr: SlopeRepr<F>,
}

#[derive(Debug, Clone)]
enum SlopeRepr<F> {
    /// The result of the plain path: `d_i = s[i] 2^unit` (`unit = ey - ex` for a derivative,
    /// `ey - 2 ex` for a second derivative), together with the gaps `h_i = h[i] 2^ex` of the
    /// frame (the largest `h[i]` lies in `[1, 2)`).
    Frame {
        h: Vec<F>,
        s: Vec<F>,
        ex: i64,
        ey: i64,
        unit: i64,
    },
    /// One extended number per knot.
    Extended(Vec<Xf<F>>),
}

impl<F: Float> KnotSlopes<F> {
    /// Knot derivatives given one by one.
    pub(crate) fn from_vec(slopes: Vec<Xf<F>>) -> Self {
        Self {
            repr: SlopeRepr::Extended(slopes),
        }
    }

    /// Number of knots.
    pub(crate) fn len(&self) -> usize {
        match &self.repr {
            SlopeRepr::Frame { s, .. } => s.len(),
            SlopeRepr::Extended(s) => s.len(),
        }
    }

    /// The derivative at knot `i`.
    pub(crate) fn get(&self, i: usize) -> Xf<F> {
        match &self.repr {
            SlopeRepr::Frame { s, unit, .. } => Xf::from_parts(s[i], *unit),
            SlopeRepr::Extended(s) => s[i],
        }
    }

    /// The values of the plain path: `(s, h, unit, ex)` with the knot value `s[i] 2^unit` and
    /// the gap `h[i] 2^ex`; `None` when the values are held as extended numbers.
    #[inline]
    pub(crate) fn frame(&self) -> Option<(&[F], &[F], i64, i64)> {
        match &self.repr {
            SlopeRepr::Frame { h, s, unit, ex, .. } => Some((s, h, *unit, *ex)),
            SlopeRepr::Extended(_) => None,
        }
    }

    /// All derivatives as extended numbers.
    pub(crate) fn to_vec(&self) -> Vec<Xf<F>> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }
}

/// The gaps and ordinate differences of `(x, y)` in the frame of the plain path:
/// `(h / 2^ex, dy / 2^ey, ex, ey)` with the largest gap and the largest `|dy|` in `[1, 2)`.
/// `None` when the data call for extended arithmetic (or are invalid): a gap that is not a
/// positive finite number, a difference that is not finite, a dynamic range above
/// `2^WINDOW`, or a frame whose power of two is not a normal number.
fn plain_frame<F: Float>(x: &[F], y: &[F]) -> Option<(Vec<F>, Vec<F>, i64, i64)> {
    // the smallest and the largest gap / non-zero difference decide (their exponents are the
    // extreme ones)
    let mut h = Vec::with_capacity(x.len() - 1);
    let (mut h_min, mut h_max) = (F::infinity(), F::zero());
    for w in x.windows(2) {
        let gap = w[1] - w[0];
        if gap.is_nan() || gap <= F::zero() || !gap.is_finite() {
            return None;
        }
        if gap < h_min {
            h_min = gap;
        }
        if gap > h_max {
            h_max = gap;
        }
        h.push(gap);
    }
    let mut dy = Vec::with_capacity(y.len() - 1);
    let (mut d_min, mut d_max) = (F::infinity(), F::zero());
    for w in y.windows(2) {
        let diff = w[1] - w[0];
        if !diff.is_finite() {
            return None;
        }
        let size = diff.abs();
        if size != F::zero() && size < d_min {
            d_min = size;
        }
        if size > d_max {
            d_max = size;
        }
        dy.push(diff);
    }
    let (h_lo, h_hi) = (exponent_of(h_min), exponent_of(h_max));
    let (d_lo, d_hi) = if d_max == F::zero() {
        // every difference is zero
        (1, 1)
    } else {
        (exponent_of(d_min), exponent_of(d_max))
    };
    let w = window::<F>();
    if h_hi - h_lo > w || d_hi - d_lo > w {
        return None;
    }
    let (ex, ey) = (h_hi - 1, d_hi - 1);
    let (px, py) = (pow2::<F>(-ex)?, pow2::<F>(-ey)?);
    // exact: every scaled number is zero or at least 2^-WINDOW
    for gap in h.iter_mut() {
        *gap = *gap * px;
    }
    for diff in dy.iter_mut() {
        *diff = *diff * py;
    }
    Some((h, dy, i64::from(ex), i64::from(ey)))
}

/// Knot derivatives of the data `(x, y)` (`x` strictly increasing, both finite, at least two
/// points) by `rule`.
///
/// The rule runs in the *frame* of the data: gaps divided by the power of two that puts the
/// largest one into `[1, 2)`, ordinate differences likewise, extras according to their units.
/// It runs on plain numbers when all gaps and all non-zero differences lie within
/// `2^-WINDOW` of the largest (and the extras within `2^±WINDOW` of one) and no derivative
/// comes out below [`slope_floor`], and on [`Xf`] otherwise; both paths execute the same
/// operations on the same mantissas and therefore give the same result, bit for bit, where
/// both apply.
pub(crate) fn knot_slopes<F: Float, R: SlopeRule<F>>(
    x: &[F],
    y: &[F],
    rule: &R,
) -> InterpolateResult<KnotSlopes<F>> {
    knot_values(x, y, rule, 1)
}

/// [`knot_slopes`] for a rule whose results have the units `y / x^x_power` (1: derivatives,
/// 2: second derivatives at the knots).
pub(crate) fn knot_values<F: Float, R: SlopeRule<F>>(
    x: &[F],
    y: &[F],
    rule: &R,
    x_power: i64,
) -> InterpolateResult<KnotSlopes<F>> {
    let n = x.len();
    if n < 2 || y.len() != n {
        return Err(InterpolateError::invalid_input(
            "knot slopes need at least two points and as many ordinates as abscissae".to_string(),
        ));
    }
    let extras = rule.extras(x);
    if extras.iter().any(|t| !t.value.finite()) {
        return Err(InterpolateError::invalid_input(
            "end-condition values must be finite".to_string(),
        ));
    }
    let w = i64::from(window::<F>());
    let frame_of = |t: &Extra<F>, ex: i64, ey: i64| {
        t.value
            .shift(-(i64::from(t.px) * ex + i64::from(t.py) * ey))
    };

    // ---- plain numbers
    if let Some((h, dy, ex, ey)) = plain_frame(x, y) {
        let narrow = extras.iter().all(|t| {
            let f = frame_of(t, ex, ey);
            f.is_zero() || (f.exponent() >= -w && f.exponent() <= w)
        });
        if narrow {
            let xp: Vec<F> = extras.iter().map(|t| frame_of(t, ex, ey).to_f()).collect();
            if let Ok(s) = rule.slopes::<F>(&h, &dy, &xp) {
                let floor = slope_floor::<F>();
                // (a NaN fails both comparisons)
                let sound = |v: &F| *v == F::zero() || (v.abs() >= floor && v.is_finite());
                if s.len() == n && s.iter().all(sound) {
                    return Ok(KnotSlopes {
                        repr: SlopeRepr::Frame {
                            h,
                            s,
                            ex,
                            ey,
                            unit: ey - x_power * ex,
                        },
                    });
                }
            }
        }
    }

    // ---- extended numbers, in the same frame
    let frame = extended_frame(x, y, &extras)?;
    let s = rule.slopes::<Xf<F>>(&frame.h, &frame.dy, &frame.extras)?;
    let (ex, ey) = (frame.ex, frame.ey);
    if s.len() != n || s.iter().any(|v| !v.finite()) {
        return Err(InterpolateError::ComputationError(
            "knot derivatives are not finite numbers (singular system of the derivative rule)"
                .to_string(),
        ));
    }
    Ok(KnotSlopes::from_vec(
        s.into_iter().map(|v| v.shift(ey - x_power * ex)).collect(),
    ))
}

/// Gaps, ordinate differences and extras as extended numbers in the frame of the data, and
/// the binary exponents of the frame.
struct ExtendedFrame<F> {
    h: Vec<Xf<F>>,
    dy: Vec<Xf<F>>,
    extras: Vec<Xf<F>>,
    ex: i64,
    ey: i64,
}

/// The [`ExtendedFrame`] of the data.  Errors for abscissae that are not finite and strictly
/// increasing and for ordinates that are not finite.
fn extended_frame<F: Float>(
    x: &[F],
    y: &[F],
    extras: &[Extra<F>],
) -> InterpolateResult<ExtendedFrame<F>> {
    let h: Vec<Xf<F>> = x.windows(2).map(|w| difference(w[0], w[1])).collect();
    let dy: Vec<Xf<F>> = y.windows(2).map(|w| difference(w[0], w[1])).collect();
    if h.iter().any(|g| !g.finite() || !g.positive()) {
        return Err(InterpolateError::invalid_input(
            "x values must be finite and strictly increasing".to_string(),
        ));
    }
    if dy.iter().any(|d| !d.finite()) {
        return Err(InterpolateError::invalid_input(
            "y values must be finite".to_string(),
        ));
    }
    let top = |v: &[Xf<F>]| -> i64 {
        v.iter()
            .filter(|t| !t.is_zero())
            .map(|t| t.exponent())
            .max()
            .unwrap_or(1)
    };
    let (ex, ey) = (top(&h) - 1, top(&dy) - 1);
    let h = h.into_iter().map(|g| g.shift(-ex)).collect();
    let dy = dy.into_iter().map(|d| d.shift(-ey)).collect();
    let extras = extras
        .iter()
        .map(|t| {
            t.value
                .shift(-(i64::from(t.px) * ex + i64::from(t.py) * ey))
        })
        .collect();
    Ok(ExtendedFrame {
        h,
        dy,
        extras,
        ex,
        ey,
    })
}

/// The knot derivatives by `rule` in extended-exponent arithmetic whatever the data: what
/// [`knot_slopes`] must reproduce bit for bit when it takes the plain path (unit tests).
#[cfg(test)]
pub(crate) fn knot_slopes_extended<F: Float, R: SlopeRule<F>>(
    x: &[F],
    y: &[F],
    rule: &R,
) -> InterpolateResult<Vec<Xf<F>>> {
    let frame = extended_frame(x, y, &rule.extras(x))?;
    let s = rule.slopes::<Xf<F>>(&frame.h, &frame.dy, &frame.extras)?;
    Ok(s.into_iter()
        .map(|v| v.shift(frame.ey - frame.ex))
        .collect())
}

/// Asserts that the plain and the extended path of [`knot_slopes`] give the same knot
/// derivatives, bit for bit, on the ordinary data sets used by the unit tests of the rules
/// (several shapes and spacings; a flat stretch, a kink, equal slopes).
#[cfg(test)]
pub(crate) fn assert_paths_agree<R: SlopeRule<f64>>(rule: &R, min_points: usize, periodic: bool) {
    let sets: [(&[f64], &[f64]); 6] = [
        (&[0.0, 1.0], &[0.5, 2.25]),
        (&[0.0, 0.4, 1.1], &[1.0, -0.3, 0.7]),
        (&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 4.0, 9.0]),
        (
            &[-1.0, -0.3, 0.1, 0.25, 1.7, 2.0],
            &[0.3, 0.3, 1.9, -2.2, -2.2, 0.01],
        ),
        (
            &[0.0, 0.1, 0.5, 0.55, 1.5, 2.5, 2.6, 4.0],
            &[0.0, 0.1, 0.5, 0.55, 1.0, 0.0, -0.1, -1.5],
        ),
        (
            &[10.0, 10.5, 12.0, 12.125, 15.0, 19.0, 19.5],
            &[1e3, 1.5e3, 1.4e3, -2e2, 7.0, 7.5, 8e3],
        ),
    ];
    let mut compared = 0;
    for (xs, ys) in sets {
        if xs.len() < min_points {
            continue;
        }
        let mut ys = ys.to_vec();
        if periodic {
            let first = ys[0];
            if let Some(last) = ys.last_mut() {
                *last = first;
            }
        }
        let plain = knot_slopes(xs, &ys, rule).expect("plain path");
        assert!(
            matches!(plain.repr, SlopeRepr::Frame { .. }),
            "ordinary data must take the plain path"
        );
        let plain = plain.to_vec();
        let extended = knot_slopes_extended(xs, &ys, rule).expect("extended path");
        assert_eq!(plain.len(), extended.len());
        for (k, (p, e)) in plain.iter().zip(&extended).enumerate() {
            assert_eq!(
                p.to_f().to_bits(),
                e.to_f().to_bits(),
                "knot {k} of {xs:?}: {:e} (plain) vs {:e} (extended)",
                p.to_f(),
                e.to_f()
            );
            compared += 1;
        }
    }
    assert!(compared >= 20, "only {compared} knot derivatives compared");
}

// ------------------------------------------------------------------------------------------
// piece formulas
// ------------------------------------------------------------------------------------------

/// Cubic Hermite polynomial `h00 y0 + h10 a + h01 y1 + h11 b` at `t` (`a = h d0`,
/// `b = h d1`), the arrangement used by PCHIP, Akima and the monotone interpolants.
#[inline]
pub(crate) fn basis_value<S: Scalar>(y0: S, a: S, y1: S, b: S, t: S) -> S {
    let two = S::int(2);
    let three = S::int(3);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = two * t3 - three * t2 + S::int(1);
    let h10 = t3 - two * t2 + t;
    let h01 = three * t2 - two * t3;
    let h11 = t3 - t2;
    h00 * y0 + h10 * a + h01 * y1 + h11 * b
}

/// Coefficients `q2`, `q3` of the power form `y0 + u (a + u (q2 + u q3))` of the piece.
#[inline]
pub(crate) fn power_form<S: Scalar>(y0: S, a: S, y1: S, b: S) -> (S, S) {
    let two = S::int(2);
    let three = S::int(3);
    let d = y1 - y0;
    (three * d - two * a - b, a + b - two * d)
}

/// `y0 + u (a + u (q2 + u q3))`, the arrangement used by the cubic spline.
#[inline]
pub(crate) fn power_value<S: Scalar>(y0: S, a: S, q2: S, q3: S, u: S) -> S {
    y0 + u * (a + u * (q2 + u * q3))
}

/// `h^order d^order/dx^order` of the piece at `u` (`order` in 1..=3; zero above).
#[inline]
pub(crate) fn power_derivative<S: Scalar>(a: S, q2: S, q3: S, u: S, order: usize) -> S {
    let two = S::int(2);
    let three = S::int(3);
    let six = S::int(6);
    match order {
        1 => a + u * (two * q2 + three * q3 * u),
        2 => two * q2 + six * q3 * u,
        3 => six * q3,
        _ => S::int(0),
    }
}

/// `int_{x_i}^{x_i + dx} S`, `u = dx / h`.
#[inline]
pub(crate) fn power_primitive<S: Scalar>(y0: S, a: S, q2: S, q3: S, dx: S, u: S) -> S {
    let two = S::int(2);
    let three = S::int(3);
    let four = S::int(4);
    y0 * dx + dx * u * (a / two + u * (q2 / three + u * q3 / four))
}

// ------------------------------------------------------------------------------------------
// HermitePieces
// ------------------------------------------------------------------------------------------

/// Which arrangement of the cubic a family evaluates (kept per family so that results for
/// ordinary data are the ones the family always produced).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// `h00 y0 + h10 a + h01 y1 + h11 b`
    Basis,
    /// `y0 + u (a + u (q2 + u q3))`
    Power,
}

/// The scaled end slopes of every interval of a piecewise cubic Hermite interpolant, see the
/// module documentation.  The knots and ordinates stay with the owner and are passed to every
/// call (as a [`Segment`]).
#[derive(Debug, Clone)]
pub(crate) struct HermitePieces<F> {
    /// Per segment `[h d_i / 2^k, h d_{i+1} / 2^k, 2^-k, 2^k]`, where `2^k` is the power of
    /// two that puts the largest of `|y_i|, |y_{i+1}|, |h d_i|, |h d_{i+1}|` into `[1, 2)`.
    /// `[0, 0, NaN, NaN]` for a segment whose numbers do not fit one such power (it is kept
    /// in `wide`): the NaN makes every result of the plain formulas NaN, which sends the
    /// evaluation to the extended path without a separate test.
    plain: Vec<[F; 4]>,
    /// exact end slopes `[h d_i, h d_{i+1}]` of the segments not held in `plain`, ordered by
    /// segment
    wide: Vec<(usize, [Xf<F>; 2])>,
    /// the knot derivatives at the two ends of the data (for the linear continuation)
    ends: [Xf<F>; 2],
}

impl<F: Float> HermitePieces<F> {
    /// Pieces of the interpolant through `(x_i, y_i)` with the knot derivatives `slopes`.
    pub(crate) fn new(x: &[F], y: &[F], slopes: &KnotSlopes<F>) -> Self {
        let n = x.len();
        let segments = n.saturating_sub(1);
        let mut plain = Vec::with_capacity(segments);
        let mut wide = Vec::new();
        let ends = if n >= 2 && slopes.len() == n {
            [slopes.get(0), slopes.get(n - 1)]
        } else {
            [Xf::zero(), Xf::zero()]
        };
        if segments == 0 {
            return Self { plain, wide, ends };
        }
        // binary exponent of a number that is `v * 2^shift` (`ABSENT` for zero)
        let exponent = |v: F, shift: i64| {
            if v == F::zero() {
                ABSENT
            } else {
                i64::from(exponent_of(v)) + shift
            }
        };
        let mut e_left = exponent(y[0], 0);
        match &slopes.repr {
            SlopeRepr::Frame { h, s, ey, .. } if h.len() == segments && s.len() == n => {
                // plain products in the frame: the true scaled slopes are `af 2^ey`, `bf 2^ey`
                let ey = *ey;
                for i in 0..segments {
                    let e_right = exponent(y[i + 1], 0);
                    let (af, bf) = (h[i] * s[i], h[i] * s[i + 1]);
                    match Self::record([e_left, e_right, exponent(af, ey), exponent(bf, ey)]) {
                        Record::Zero => plain.push([F::zero(), F::zero(), F::one(), F::one()]),
                        Record::Plain { k, inv, scale } => {
                            plain.push([ldexp(af, ey - k), ldexp(bf, ey - k), inv, scale]);
                        }
                        Record::Wide => {
                            plain.push([F::zero(), F::zero(), F::nan(), F::nan()]);
                            wide.push((i, [Xf::from_parts(af, ey), Xf::from_parts(bf, ey)]));
                        }
                    }
                    e_left = e_right;
                }
            }
            _ => {
                let exponent_x = |v: Xf<F>| if v.is_zero() { ABSENT } else { v.exponent() };
                for i in 0..segments {
                    let e_right = exponent(y[i + 1], 0);
                    let gap = difference(x[i], x[i + 1]);
                    let (a, b) = (gap * slopes.get(i), gap * slopes.get(i + 1));
                    match Self::record([e_left, e_right, exponent_x(a), exponent_x(b)]) {
                        Record::Zero => plain.push([F::zero(), F::zero(), F::one(), F::one()]),
                        Record::Plain { k, inv, scale } => {
                            plain.push([a.scaled_to(k), b.scaled_to(k), inv, scale]);
                        }
                        Record::Wide => {
                            plain.push([F::zero(), F::zero(), F::nan(), F::nan()]);
                            wide.push((i, [a, b]));
                        }
                    }
                    e_left = e_right;
                }
            }
        }
        Self { plain, wide, ends }
    }

    /// How a segment whose four numbers have the given binary exponents ([`ABSENT`]: zero) is
    /// stored.
    #[inline]
    fn record(exponents: [i64; 4]) -> Record<F> {
        let [e0, e1, e2, e3] = exponents;
        let top = e0.max(e1).max(e2).max(e3);
        if top == ABSENT {
            return Record::Zero;
        }
        let present = |e: i64| if e == ABSENT { i64::MAX } else { e };
        let low = present(e0)
            .min(present(e1))
            .min(present(e2))
            .min(present(e3));
        // the power of two that puts the largest number into [1, 2); a normalised number
        // must keep all its digits, i.e. stay `digits + 2` binades above the smallest normal
        // number
        let k = top - 1;
        let span = i64::from(-min_exponent::<F>() - digits::<F>() - 2);
        if top - low > span || k < -1022 || k > 1023 {
            return Record::Wide;
        }
        let Some(scale) = pow2::<F>(k as i32) else {
            return Record::Wide;
        };
        // 2^-k is a subnormal (but exact) number for the largest k
        let inv = match pow2::<F>(-(k as i32)) {
            Some(p) => p,
            None => ldexp(F::one(), -k),
        };
        if inv == F::zero() || !inv.is_finite() {
            return Record::Wide;
        }
        Record::Plain { k, inv, scale }
    }

    /// Number of segments.
    pub(crate) fn len(&self) -> usize {
        self.plain.len()
    }

    /// The knot derivative at the first (`right = false`) or the last knot.
    pub(crate) fn end_slope(&self, right: bool) -> Xf<F> {
        self.ends[usize::from(right)]
    }

    /// The exact numbers `(y0, a, y1, b)` of a segment.
    pub(crate) fn exact(&self, seg: &Segment<F>) -> [Xf<F>; 4] {
        let i = seg.index;
        let p = &self.plain[i];
        let [a, b] = if p[2].is_nan() {
            self.wide
                .binary_search_by(|probe| probe.0.cmp(&i))
                .map(|k| self.wide[k].1)
                .unwrap_or([Xf::zero(), Xf::zero()])
        } else {
            let k = i64::from(exponent_of(p[3])) - 1;
            [Xf::from_parts(p[0], k), Xf::from_parts(p[1], k)]
        };
        [Xf::new(seg.yl), a, Xf::new(seg.yr), b]
    }

    /// Exact coefficients `[y0, a, q2, q3]` of the power form `y0 + u (a + u (q2 + u q3))`.
    pub(crate) fn power_coefficients(&self, seg: &Segment<F>) -> [Xf<F>; 4] {
        let p = &self.plain[seg.index];
        if !p[2].is_nan() {
            let (y0, y1) = (seg.yl * p[2], seg.yr * p[2]);
            let (q2, q3) = power_form(y0, p[0], y1, p[1]);
            let k = i64::from(exponent_of(p[3])) - 1;
            return [
                Xf::new(seg.yl),
                Xf::from_parts(p[0], k),
                Xf::from_parts(q2, k),
                Xf::from_parts(q3, k),
            ];
        }
        let c = self.exact(seg);
        let (q2, q3) = power_form(c[0], c[1], c[2], c[3]);
        [c[0], c[1], q2, q3]
    }

    /// `true` when the segment is identically zero (all four numbers).
    #[inline]
    fn is_zero(&self, seg: &Segment<F>) -> bool {
        let p = &self.plain[seg.index];
        seg.yl == F::zero()
            && seg.yr == F::zero()
            && p[0] == F::zero()
            && p[1] == F::zero()
            && !p[2].is_nan()
    }

    /// Value of the piece at `at`, which may lie outside the segment (continuation of the
    /// cubic).  Infinite when the result is out of range.
    #[inline]
    pub(crate) fn value(&self, form: Form, seg: &Segment<F>, at: Point<F>) -> F {
        let dx = at.offset(seg.xl);
        let u = dx / (seg.xr - seg.xl);
        let p = &self.plain[seg.index];
        let (y0, y1) = (seg.yl * p[2], seg.yr * p[2]);
        let s = match form {
            Form::Basis => basis_value(y0, p[0], y1, p[1], u),
            Form::Power => {
                let (q2, q3) = power_form(y0, p[0], y1, p[1]);
                power_value(y0, p[0], q2, q3, u)
            }
        };
        // (a NaN, from a segment kept in `wide` or from an overflowing coordinate, fails
        // both comparisons)
        let size = s.abs();
        if size >= floor_value::<F>()
            && size <= F::max_value()
            && (u.abs() >= F::min_positive_value() || dx == F::zero())
        {
            // one multiplication by an exact power of two: correctly rounded
            return s * p[3];
        }
        self.value_extended(form, seg, at)
    }

    #[cold]
    #[inline(never)]
    fn value_extended(&self, form: Form, seg: &Segment<F>, at: Point<F>) -> F {
        if self.is_zero(seg) {
            return F::zero();
        }
        let c = self.exact(seg);
        let u = at.exact_offset(seg.xl) / difference(seg.xl, seg.xr);
        let s = match form {
            Form::Basis => basis_value(c[0], c[1], c[2], c[3], u),
            Form::Power => {
                let (q2, q3) = power_form(c[0], c[1], c[2], c[3]);
                power_value(c[0], c[1], q2, q3, u)
            }
        };
        s.to_f()
    }

    /// `order`-th derivative (1..=3, zero above) of the piece at `at`.  Infinite when the
    /// result is out of range.
    #[inline]
    pub(crate) fn derivative(&self, seg: &Segment<F>, at: Point<F>, order: usize) -> F {
        if order == 0 || order > 3 {
            return F::zero();
        }
        let dx = at.offset(seg.xl);
        let h = seg.xr - seg.xl;
        let u = dx / h;
        let p = &self.plain[seg.index];
        let (y0, y1) = (seg.yl * p[2], seg.yr * p[2]);
        let (q2, q3) = power_form(y0, p[0], y1, p[1]);
        if p[0] == F::zero() && q2 == F::zero() && q3 == F::zero() {
            // a constant piece
            return F::zero();
        }
        let s = power_derivative(p[0], q2, q3, u, order);
        let size = s.abs();
        if size <= F::max_value() && (u.abs() >= F::min_positive_value() || dx == F::zero()) {
            let q = moderate::<F>();
            if size * q >= F::one() && size <= q && h * q >= F::one() && h <= q {
                // everything of moderate size: divide by the gap itself
                let mut r = s;
                for _ in 0..order {
                    r = r / h;
                }
                return r * p[3];
            }
            if size >= floor_value::<F>() && h.is_finite() {
                let (hm, he) = normalize(h);
                let mut r = s;
                for _ in 0..order {
                    r = r / hm;
                }
                let k = i64::from(exponent_of(p[3])) - 1;
                return ldexp(r, k - order as i64 * i64::from(he));
            }
        }
        self.derivative_extended(seg, at, order)
    }

    #[cold]
    #[inline(never)]
    fn derivative_extended(&self, seg: &Segment<F>, at: Point<F>, order: usize) -> F {
        let c = self.exact(seg);
        let (q2, q3) = power_form(c[0], c[1], c[2], c[3]);
        let h = difference(seg.xl, seg.xr);
        let u = at.exact_offset(seg.xl) / h;
        let mut r = power_derivative(c[1], q2, q3, u, order);
        for _ in 0..order {
            r = r / h;
        }
        r.to_f()
    }

    /// `int_{xl}^{x} S` of the piece as a plain number, when every quantity involved is of
    /// moderate size (then no operation over- or underflows and the result is what the
    /// extended computation gives); `None` otherwise.
    #[inline]
    fn primitive_plain(&self, seg: &Segment<F>, x: F) -> Option<F> {
        let dx = x - seg.xl;
        if dx == F::zero() || self.is_zero(seg) {
            return Some(F::zero());
        }
        let q = moderate::<F>();
        let u = dx / (seg.xr - seg.xl);
        let p = &self.plain[seg.index];
        let (y0, y1) = (seg.yl * p[2], seg.yr * p[2]);
        let (q2, q3) = power_form(y0, p[0], y1, p[1]);
        let s = power_primitive(y0, p[0], q2, q3, dx, u);
        let (size, width) = (s.abs(), dx.abs());
        // dx, the primitive on the normalised numbers and the result all between 2^-q and
        // 2^q (the result up to 2^3q); a NaN fails the comparisons
        if width * q >= F::one()
            && width <= q
            && size * q * q >= F::one()
            && u.abs() >= F::min_positive_value()
        {
            let v = s * p[3];
            let bound = q * q * q;
            if v.abs() * bound >= F::one() && v.abs() <= bound {
                return Some(v);
            }
        }
        None
    }

    /// `int_{xl}^{at} S` of the piece, as an extended number.
    #[inline]
    pub(crate) fn primitive(&self, seg: &Segment<F>, at: Point<F>) -> Xf<F> {
        let dx = at.offset(seg.xl);
        if dx == F::zero() {
            return Xf::zero();
        }
        let u = dx / (seg.xr - seg.xl);
        let p = &self.plain[seg.index];
        let (y0, y1) = (seg.yl * p[2], seg.yr * p[2]);
        let (q2, q3) = power_form(y0, p[0], y1, p[1]);
        let (dm, de) = normalize(dx);
        let s = power_primitive(y0, p[0], q2, q3, dm, u);
        let size = s.abs();
        if size >= floor_value::<F>()
            && size <= F::max_value()
            && u.abs() >= F::min_positive_value()
        {
            let k = i64::from(exponent_of(p[3])) - 1;
            return Xf::from_parts(s, k + i64::from(de));
        }
        self.primitive_extended(seg, at)
    }

    #[cold]
    #[inline(never)]
    fn primitive_extended(&self, seg: &Segment<F>, at: Point<F>) -> Xf<F> {
        if self.is_zero(seg) {
            return Xf::zero();
        }
        let c = self.exact(seg);
        let (q2, q3) = power_form(c[0], c[1], c[2], c[3]);
        let dx = at.exact_offset(seg.xl);
        let u = dx / difference(seg.xl, seg.xr);
        power_primitive(c[0], c[1], q2, q3, dx, u)
    }

    /// `int_a^b` of the interpolant whose segment `i` is `segment(i)` (`a <= b`; `ia <= ib`
    /// are the segments that hold `a` and `b`).  The pieces are added from left to right;
    /// the sum is formed in extended arithmetic unless every piece and every partial sum is
    /// of moderate size, so a partial sum cannot overflow, and the result converts to an
    /// infinite number exactly when the sum itself is out of range.
    pub(crate) fn integral(
        &self,
        segment: impl Fn(usize) -> Segment<F>,
        ia: usize,
        ib: usize,
        a: F,
        b: F,
    ) -> Xf<F> {
        if a == b {
            return Xf::zero();
        }
        // ---- plain numbers
        let piece = |i: usize, s0: F, s1: F| -> Option<F> {
            let seg = segment(i);
            let upper = self.primitive_plain(&seg, s1)?;
            if s0 == seg.xl {
                Some(upper)
            } else {
                Some(upper - self.primitive_plain(&seg, s0)?)
            }
        };
        let plain = || -> Option<F> {
            if ia == ib {
                return piece(ia, a, b);
            }
            let bound = moderate::<F>();
            let bound = bound * bound * bound;
            let mut total = piece(ia, a, segment(ia).xr)?;
            for i in ia + 1..ib {
                let seg = segment(i);
                total = total + piece(i, seg.xl, seg.xr)?;
                if total.abs() > bound {
                    return None;
                }
            }
            let total = total + piece(ib, segment(ib).xl, b)?;
            (total.abs() <= bound).then_some(total)
        };
        if let Some(total) = plain() {
            return Xf::new(total);
        }
        // ---- extended numbers
        let piece = |i: usize, s0: F, s1: F| -> Xf<F> {
            let seg = segment(i);
            let upper = self.primitive(&seg, Point::At(s1));
            if s0 == seg.xl {
                upper
            } else {
                upper - self.primitive(&seg, Point::At(s0))
            }
        };
        if ia == ib {
            return piece(ia, a, b);
        }
        let mut total = piece(ia, a, segment(ia).xr);
        for i in ia + 1..ib {
            let seg = segment(i);
            total = total + piece(i, seg.xl, seg.xr);
        }
        total + piece(ib, segment(ib).xl, b)
    }
}

/// The "binary exponent" of zero in [`HermitePieces::record`] (below every real exponent).
const ABSENT: i64 = i64::MIN;

/// The abscissae and ordinates as slices (the views of the constructors are contiguous; a
/// copy is made if one is not).
pub(crate) fn with_slices<F: Float, R>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    f: impl FnOnce(&[F], &[F]) -> R,
) -> R {
    match (x.as_slice(), y.as_slice()) {
        (Some(xs), Some(ys)) => f(xs, ys),
        _ => {
            let xs: Vec<F> = x.iter().copied().collect();
            let ys: Vec<F> = y.iter().copied().collect();
            f(&xs, &ys)
        }
    }
}

/// How [`HermitePieces`] stores a segment.
enum Record<F> {
    /// All four numbers are zero.
    Zero,
    /// The numbers divided by `scale = 2^k` are exact; `inv = 2^-k`.
    Plain { k: i64, inv: F, scale: F },
    /// The numbers do not fit one power of two, or that power is not a number of `F`.
    Wide,
}

/// One interval of a piecewise cubic: its index, knots and ordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment<F> {
    pub(crate) index: usize,
    pub(crate) xl: F,
    pub(crate) xr: F,
    pub(crate) yl: F,
    pub(crate) yr: F,
}

/// Where a piece is evaluated: at an abscissa, or at an offset from the left knot of the
/// segment.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Point<F> {
    /// The abscissa `x`.
    At(F),
    /// The offset `x - x_i`.
    Offset(F),
}

impl<F: Float> Point<F> {
    /// `x - xl` in plain arithmetic (infinite if it overflows).
    #[inline]
    pub(crate) fn offset(self, xl: F) -> F {
        match self {
            Point::At(x) => x - xl,
            Point::Offset(d) => d,
        }
    }

    /// `x - xl` without overflow.
    #[inline]
    pub(crate) fn exact_offset(self, xl: F) -> Xf<F> {
        match self {
            Point::At(x) => difference(xl, x),
            Point::Offset(d) => Xf::new(d),
        }
    }
}

/// `y + d (x - x0)`: the tangent at an end knot (linear continuation), without intermediate
/// over- or underflow.
pub(crate) fn tangent_value<F: Float>(y: F, d: Xf<F>, x0: F, x: F) -> F {
    (Xf::new(y) + d * difference(x0, x)).to_f()
}

/// A NaN argument (`what` names it: "query point", "integration bound") is not a point of
/// the real line: every evaluation, derivative and integral of the 1-D interpolants answers
/// it with [`InterpolateError::InvalidInput`], never with a NaN, an overflow or an
/// out-of-bounds error.  Infinite arguments are ordinary out-of-range points.
#[inline]
pub(crate) fn reject_nan<F: Float>(v: F, what: &str) -> InterpolateResult<()> {
    if v.is_nan() {
        return Err(nan_argument(what));
    }
    Ok(())
}

/// The tolerance of a root or extremum search: an error if it is NaN or infinite (an
/// infinite tolerance accepts the first point it looks at as a root).
pub(crate) fn require_tolerance<F: Float>(tolerance: F) -> InterpolateResult<()> {
    reject_nan(tolerance, "tolerance")?;
    if tolerance.is_infinite() {
        return Err(InterpolateError::invalid_input(
            "the tolerance is infinite".to_string(),
        ));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn nan_argument(what: &str) -> InterpolateError {
    InterpolateError::invalid_input(format!("the {what} is NaN"))
}

/// `v` if finite, else the error for a result outside the floating-point range.
#[inline]
pub(crate) fn in_range<F: Float>(v: F, what: &str) -> InterpolateResult<F> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(InterpolateError::overflow(format!(
            "{what} is not representable in the floating-point type"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(v: f64) -> Xf<f64> {
        Xf::new(v)
    }

    #[test]
    fn exponents_and_powers_of_two() {
        assert_eq!(exponent_of(1.0f64), 1);
        assert_eq!(exponent_of(0.75f64), 0);
        assert_eq!(exponent_of(f64::MAX), 1024);
        assert_eq!(exponent_of(f64::MIN_POSITIVE), -1021);
        assert_eq!(exponent_of(5e-324f64), -1073);
        assert_eq!(max_exponent::<f32>(), 128);
        assert_eq!(min_exponent::<f32>(), -125);
        assert_eq!(digits::<f64>(), 53);
        assert_eq!(digits::<f32>(), 24);
        assert_eq!(pow2::<f64>(-1022), Some(f64::MIN_POSITIVE));
        assert_eq!(pow2::<f64>(1023), Some(2f64.powi(1023)));
        assert_eq!(pow2::<f64>(1024), None);
        assert_eq!(pow2::<f64>(-1023), None);
        assert_eq!(pow2::<f32>(127), Some(2f32.powi(127)));
        assert_eq!(pow2::<f32>(128), None);
        assert_eq!(pow2::<f32>(-126), Some(f32::MIN_POSITIVE));
        assert_eq!(pow2::<f32>(-127), None);
        assert_eq!(window::<f64>(), 169);
        assert_eq!(window::<f32>(), 20);
    }

    #[test]
    fn normalize_is_exact_over_the_whole_range() {
        for v in [
            1.0,
            -1.5,
            3.0e300,
            f64::MAX,
            -f64::MAX,
            f64::MIN_POSITIVE,
            5e-324,
            -1.2e-310,
            0.1,
        ] {
            let (m, e) = normalize(v);
            assert!((1.0..2.0).contains(&m.abs()), "{v:e}: mantissa {m}");
            assert_eq!(ldexp(m, i64::from(e)).to_bits(), v.to_bits(), "{v:e}");
        }
        assert_eq!(normalize(0.0f64), (0.0, 0));
        let (m, e) = normalize(1.0e-40f32);
        assert!((1.0..2.0).contains(&m));
        assert_eq!(ldexp(m, i64::from(e)), 1.0e-40f32);
    }

    #[test]
    fn ldexp_rounds_once() {
        // exact in the normal range, infinite above it
        assert_eq!(ldexp(1.5f64, 1023), 1.5 * 2f64.powi(1023));
        assert_eq!(ldexp(1.5f64, 1024), f64::INFINITY);
        assert_eq!(ldexp(-1.0f64, 4000), f64::NEG_INFINITY);
        assert_eq!(ldexp(0.75f64, 1024), 1.5 * 2f64.powi(1023));
        // a tie in the subnormal range: (1 + 2^-52) * 2^-1075 lies just above half the
        // smallest number and must round up; rounding twice (first to 2^-1022 precision of an
        // intermediate) would give zero
        let v = 1.0 + f64::EPSILON;
        assert_eq!(ldexp(v, -1075), 5e-324);
        assert_eq!(ldexp(1.0f64, -1075), 0.0);
        assert_eq!(ldexp(1.0f64, -1074), 5e-324);
        assert_eq!(ldexp(-1.0f64, -3000), 0.0);
        assert!(ldexp(-1.0f64, -3000).is_sign_negative());
        // 3 * 2^-1075 = 1.5 quanta: rounds to even (2 quanta)
        assert_eq!(ldexp(3.0f64, -1075), 1e-323);
        // subnormal operand scaled up
        assert_eq!(ldexp(5e-324f64, 1074), 1.0);
        assert_eq!(ldexp(5e-324f64, 2097), 2f64.powi(1023));
        assert_eq!(ldexp(1.0f32, -149), f32::from_bits(1));
        assert_eq!(ldexp(1.0f32, 128), f32::INFINITY);
    }

    /// `Xf` reproduces plain arithmetic bit for bit wherever the plain operation stays in
    /// range, for a deterministic set of operands spanning magnitudes and signs.
    #[test]
    fn xf_arithmetic_matches_plain_arithmetic() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut sample = |spread: i32| -> f64 {
            let mant = 1.0 + (next() >> 11) as f64 / (1u64 << 53) as f64;
            let e = (next() % (2 * spread as u64 + 1)) as i32 - spread;
            let s = if next() % 2 == 0 { 1.0 } else { -1.0 };
            s * mant * 2f64.powi(e)
        };
        let mut checked = 0;
        for spread in [0, 1, 3, 30, 60, 200] {
            for _ in 0..400 {
                let (a, b) = (sample(spread), sample(spread));
                for (name, plain, ext) in [
                    ("add", a + b, (x(a) + x(b)).to_f()),
                    ("sub", a - b, (x(a) - x(b)).to_f()),
                    ("mul", a * b, (x(a) * x(b)).to_f()),
                    ("div", a / b, (x(a) / x(b)).to_f()),
                ] {
                    assert_eq!(plain.to_bits(), ext.to_bits(), "{name}({a:e}, {b:e})");
                    checked += 1;
                }
                assert_eq!(a.partial_cmp(&b), x(a).partial_cmp(&x(b)));
            }
        }
        assert_eq!(checked, 6 * 400 * 4);
        // cancellation to zero and to the last digit
        assert!((x(1.5) - x(1.5)).is_zero());
        assert_eq!((x(1.0 + f64::EPSILON) - x(1.0)).to_f(), f64::EPSILON);
        assert_eq!((x(0.0) + x(-2.5)).to_f(), -2.5);
    }

    #[test]
    fn xf_does_not_overflow_or_underflow() {
        let big = x(1e300);
        let p = big * big * big; // 1e900
        assert!(p.finite());
        assert_eq!(p.to_f(), f64::INFINITY);
        let back = (p / big / big).to_f();
        assert!(
            (back - 1e300).abs() <= 4.0 * f64::EPSILON * 1e300,
            "{back:e}"
        );
        let tiny = x(1e-300);
        let q = tiny * tiny; // 1e-600
        assert!(!q.is_zero());
        assert_eq!(q.to_f(), 0.0);
        let up = (q / tiny).to_f();
        assert!((up - 1e-300).abs() <= 4.0 * f64::EPSILON * 1e-300, "{up:e}");
        // sums of terms too far apart keep the larger term
        assert_eq!((p + x(1.0)).partial_cmp(&p), Some(Ordering::Equal));
        // differences of the largest numbers
        let d = difference(-f64::MAX, f64::MAX);
        assert!(d.finite());
        assert_eq!(d.shift(-1).to_f(), f64::MAX);
        assert_eq!(difference(1.0, 3.5).to_f(), 2.5);
        // ordering across exponents and signs
        assert!(x(-1e300) < x(-1e-300));
        assert!(q < tiny && -q > -tiny);
        assert!(x(0.0) > -q);
    }

    fn segment(xs: &[f64], ys: &[f64], i: usize) -> Segment<f64> {
        Segment {
            index: i,
            xl: xs[i],
            xr: xs[i + 1],
            yl: ys[i],
            yr: ys[i + 1],
        }
    }

    /// The chord of two points whose slope (1e-400) is below the range is carried exactly.
    #[test]
    fn two_point_chord_with_an_unrepresentable_slope() {
        let (xs, ys) = ([0.0, 1e200], [0.0, 1e-200]);
        let slope = difference(ys[0], ys[1]) / difference(xs[0], xs[1]);
        assert_eq!(slope.to_f(), 0.0, "the slope 1e-400 is below the range");
        let pieces = HermitePieces::new(&xs, &ys, &KnotSlopes::from_vec(vec![slope, slope]));
        let seg = segment(&xs, &ys, 0);
        for form in [Form::Basis, Form::Power] {
            let v = pieces.value(form, &seg, Point::At(2.5e199));
            assert!(
                (v - 2.5e-201).abs() <= 16.0 * f64::EPSILON * 2.5e-201,
                "{form:?}: {v:e}"
            );
        }
        assert_eq!(pieces.derivative(&seg, Point::At(2.5e199), 1), 0.0);
        let area = pieces
            .integral(|i| segment(&xs, &ys, i), 0, 0, xs[0], xs[1])
            .to_f();
        assert!((area - 0.5).abs() <= 16.0 * f64::EPSILON, "{area}");
    }

    /// The fast path (normalised plain numbers) and the extended path agree to the last bit
    /// on ordinary data, for an abscissa and for the same point given as an offset.
    #[test]
    fn fast_and_extended_paths_agree_on_ordinary_data() {
        let xs = [0.0, 0.5, 1.75, 2.0];
        let ys = [1.0, -0.25, 3.5, 3.0];
        let slopes = KnotSlopes::from_vec(vec![x(0.7), x(-1.3), x(2.2), x(0.4)]);
        let pieces = HermitePieces::new(&xs, &ys, &slopes);
        assert_eq!(pieces.len(), 3);
        // (a zero matches a zero of either sign)
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0);
        for i in 0..3 {
            let seg = segment(&xs, &ys, i);
            for k in 0..=16 {
                let q = xs[i] + (xs[i + 1] - xs[i]) * f64::from(k) / 16.0;
                for at in [Point::At(q), Point::Offset(q - xs[i])] {
                    for form in [Form::Basis, Form::Power] {
                        let fast = pieces.value(form, &seg, at);
                        let slow = pieces.value_extended(form, &seg, at);
                        assert!(
                            same(fast, slow),
                            "value {form:?} {i} {q}: {fast:e} {slow:e}"
                        );
                    }
                    for order in 1..=3 {
                        let fast = pieces.derivative(&seg, at, order);
                        let slow = pieces.derivative_extended(&seg, at, order);
                        assert!(same(fast, slow), "d{order} {i} {q}: {fast:e} {slow:e}");
                    }
                    let fast = pieces.primitive(&seg, at).to_f();
                    let slow = pieces.primitive_extended(&seg, at).to_f();
                    assert!(same(fast, slow), "primitive {i} {q}: {fast:e} {slow:e}");
                }
                // the plain primitive (used by `integral`) and the integral from the first knot
                let plain = pieces.primitive_plain(&seg, q).expect("moderate sizes");
                let slow = pieces.primitive_extended(&seg, Point::At(q)).to_f();
                assert!(
                    same(plain, slow),
                    "plain primitive {i} {q}: {plain:e} {slow:e}"
                );
                let total = pieces
                    .integral(|j| segment(&xs, &ys, j), 0, i, xs[0], q)
                    .to_f();
                let mut sum = x(0.0);
                for j in 0..i {
                    let full = segment(&xs, &ys, j);
                    sum = sum + pieces.primitive_extended(&full, Point::At(full.xr));
                }
                sum = sum + pieces.primitive_extended(&seg, Point::At(q));
                assert!(same(total, sum.to_f()), "integral {i} {q}");
            }
        }
    }

    /// A segment whose numbers span more than one exponent can hold (y from 1e-300 to 1e300)
    /// keeps its small numbers: next to the left knot the value is the left ordinate, not 0.
    #[test]
    fn wide_segment_keeps_its_small_numbers() {
        let xs = [-1.0, 0.0, 1.0];
        let ys = [1e-300, 2e-300, 1e300];
        let slopes = KnotSlopes::from_vec(vec![x(1e-300), x(3e-300), x(2e300)]);
        let pieces = HermitePieces::new(&xs, &ys, &slopes);
        let seg = segment(&xs, &ys, 1);
        for form in [Form::Basis, Form::Power] {
            let v = pieces.value(form, &seg, Point::At(1e-305));
            assert!(
                (v - 2e-300).abs() <= 1e-9 * 2e-300,
                "{form:?}: {v:e} instead of about 2e-300"
            );
            // far enough from the knot the large ordinate dominates
            let w = pieces.value(form, &seg, Point::At(0.5));
            assert!((w - 2.5e299).abs() <= 1e-12 * 2.5e299, "{form:?}: {w:e}");
        }
    }
}
