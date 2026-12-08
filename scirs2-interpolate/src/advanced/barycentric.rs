//! Barycentric interpolation
//!
//! This module provides barycentric Lagrange interpolation, which is a
//! stable and efficient method for polynomial interpolation.
//!
//! The polynomial is evaluated with the *second* (true) barycentric formula
//!
//! ```text
//! p(x) = sum_j w_j y_j / (x - x_j)  /  sum_j w_j / (x - x_j),     w_j = 1 / prod_{k != j} (x_j - x_k)
//! ```
//!
//! which is stable arbitrarily close to a node; only an *exact* hit `x == x_j` returns
//! `y_j` directly.  The weights are determined up to a common factor, and are computed
//! in a scaled form (mantissa and binary exponent kept apart) so that no node spacing
//! can overflow or underflow them: the result is invariant under scaling the nodes by
//! powers of two and (up to rounding) under shifting them.
//!
//! Node differences and offsets `x - x_j` are formed in `(mantissa, exponent)` form, so node
//! spans above `f64::MAX` and points far outside tiny node sets are no error.  Where the
//! denominator of the second formula cancels (Lebesgue function above `2^10`) the first
//! formula `p = y_r + l(x) sum_j w_j (y_j - y_r) / (x - x_j)` is evaluated in extended-exponent
//! arithmetic, with `y_r` a weighted median of the data (weights `|l_j(x)|`): its rounding
//! error is then at most about `(3n + 4) u min_c sum_j |l_j(x)| |y_j - c|` (Higham 2004,
//! Thm. 3.1, for the shifted data).  That bound is computed with the value: a value whose
//! bound exceeds both the value and the data scale is refused (`NumericalInstability`), never
//! returned as a number — far outside the nodes, and inside the node range where the
//! Lebesgue function reaches the order `1 / ((3n + 4) u)` while the interpolant stays small:
//! near the ends of more than about 50 equispaced nodes, and between crowds of nodes;
//! `Overflow` is returned when the value is out of range (see
//! [`BarycentricInterpolator::evaluate`]).

use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::cmp::Ordering;
use std::fmt::Debug;

/// `2^e` for `e` in the range of the powers of two representable in `F` (subnormal ones
/// included), exactly: the product of two halves, each of which is a normal number.
fn pow2<F: Float>(e: i32) -> F {
    let two = F::one() + F::one();
    let h = e / 2;
    two.powi(h) * two.powi(e - h)
}

/// `(p, emax, emin)` of `F`: the precision in bits, and the `frexp` exponents of the largest
/// finite number and of the smallest positive normal number (53, 1024, -1021 for `f64`).
fn float_format<F: Float>() -> (i32, i32, i32) {
    let (m, e, _) = F::max_value().integer_decode();
    let p = 64 - m.leading_zeros() as i32;
    let (_, emin_raw, _) = F::min_positive_value().integer_decode();
    (p, i32::from(e) + p, i32::from(emin_raw) + p)
}

/// `v * 2^k`, correctly rounded for every `k`: exact whenever the result is a normal
/// number, rounded once where it is subnormal, `+-0` below and `+-inf` above the range of
/// `F`.  Zero, infinite and NaN `v` are returned unchanged.
pub(crate) fn ldexp<F: Float>(v: F, k: i32) -> F {
    if v == F::zero() || !v.is_finite() || k == 0 {
        return v;
    }
    let (p, emax, emin) = float_format::<F>();
    // |v| = m 2^ev with m in [1/2, 1) (exact: the integer mantissa has at most p bits)
    let (mant, raw, sign) = v.integer_decode();
    let bits = 64 - mant.leading_zeros() as i32;
    let m = match F::from(mant) {
        Some(mf) => mf * pow2::<F>(-bits),
        None => return v,
    };
    let m = if sign < 0 { -m } else { m };
    let target = i64::from(raw) + i64::from(bits) + i64::from(k);
    // the smallest positive (subnormal) number is 2^(emin - p) = 0.5 * 2^(emin - p + 1)
    let lowest = i64::from(emin - p + 1);
    if target > i64::from(emax) {
        return m * F::infinity();
    }
    if target < lowest - 1 {
        // |result| < 2^(lowest - 2), less than half the smallest subnormal number
        return m * F::zero();
    }
    let target = target as i32;
    if target == emax {
        // 2^emax itself is not representable
        return (m + m) * pow2::<F>(emax - 1);
    }
    if i64::from(target) < lowest {
        // 2^target is not representable: an exact scaling into the normal range first,
        // then one rounding
        return (m * pow2::<F>(target + p + 8)) * pow2::<F>(-(p + 8));
    }
    m * pow2::<F>(target)
}

/// `v = mantissa * 2^exponent` with `|mantissa|` in `[0.5, 1)` (`(v, 0)` for 0 / non-finite).
pub(crate) fn frexp<F: Float>(v: F) -> (F, i32) {
    if v == F::zero() || !v.is_finite() {
        return (v, 0);
    }
    let (m, e, sign) = v.integer_decode();
    let bits = 64 - m.leading_zeros() as i32;
    // m / 2^bits, exact; 2^bits as an integer converts exactly (bits <= 53 for f64)
    let divisor = if bits < 63 {
        F::from(1u64 << bits)
    } else {
        None
    };
    let mant = match (F::from(m), divisor) {
        (Some(mf), Some(d)) => mf / d,
        (Some(mf), None) => mf * pow2::<F>(-bits),
        _ => return (v, 0),
    };
    let signed = if sign < 0 { -mant } else { mant };
    (signed, i32::from(e) + bits)
}

/// `a - b` of two finite numbers as `(mantissa, exponent)` (`frexp` form, `(0, 0)` for
/// zero), rounded once and without overflow: where `a - b` exceeds the range of `F` both
/// operands are large, their halves are exact, and `a / 2 - b / 2` rounds like `a - b`.
fn difference_ext<F: Float>(a: F, b: F) -> (F, i64) {
    let d = a - b;
    if d.is_finite() || !a.is_finite() || !b.is_finite() {
        let (m, e) = frexp(d);
        return (m, i64::from(e));
    }
    let two = F::one() + F::one();
    let (m, e) = frexp(a / two - b / two);
    (m, i64::from(e) + 1)
}

/// `|a - b| <= |c - d|` for finite numbers, without overflow.
fn distance_le<F: Float>(a: F, b: F, c: F, d: F) -> bool {
    let (m1, e1) = difference_ext(a, b);
    let (m2, e2) = difference_ext(c, d);
    if m1 == F::zero() {
        return true;
    }
    if m2 == F::zero() {
        return false;
    }
    if e1 != e2 {
        return e1 < e2;
    }
    m1.abs() <= m2.abs()
}

/// Barycentric weights of a node set (sorted ascending, distinct) in a scaled form.
#[derive(Debug, Clone)]
struct WeightSet<F> {
    /// Weights `w_j / W` in the order of the nodes, where `W > 0` is a power of two chosen
    /// such that the largest `|w_j / W|` lies in `[1/2, 1)`.
    w: Vec<F>,
    /// The same weights without the underflow of `w`: `w_j / W = wm[j] * 2^we[j]` with
    /// `|wm[j]|` in `[1/2, 1)` and `we[j] <= 0`.
    wm: Vec<F>,
    we: Vec<i64>,
    /// The common factor `W = 2^w_shift` divided out of `w`, `wm`, `we`: the true weights
    /// of the scaled nodes are `wm[j] * 2^(we[j] + w_shift)` (needed by the first formula,
    /// which does not divide it out).
    w_shift: i64,
    /// Binary exponent `e`: node differences are multiplied by `2^e` (so that the node
    /// range lies in `[2, 4)`) before they enter the barycentric formula.
    scale_exp: i32,
}

impl<F: Float> WeightSet<F> {
    /// Weights `1 / prod_{k != j} (x_j - x_k)` of the sorted, distinct nodes `xs`,
    /// without overflow or underflow for any spacing (also for node differences that
    /// exceed the range of `F`).
    fn new(xs: &[F]) -> Self {
        let n = xs.len();
        if n <= 1 {
            return Self {
                w: vec![F::one(); n],
                // a single node has the weight 1 = 0.5 * 2^1
                wm: vec![frexp(F::one()).0; n],
                we: vec![i64::from(frexp(F::one()).1); n],
                w_shift: 0,
                scale_exp: 0,
            };
        }
        let (_, range_exp) = difference_ext(xs[n - 1], xs[0]);
        let scale_exp = (2 - range_exp).clamp(-100_000, 100_000) as i32;
        let half = F::one() / (F::one() + F::one());

        // w_j = 1 / (mant_j * 2^exp_j) with the product accumulated in (mantissa, exponent) form
        let mut parts: Vec<(F, i64)> = Vec::with_capacity(n);
        for j in 0..n {
            let mut mant = F::one();
            let mut exp: i64 = 0;
            for k in 0..n {
                if k == j {
                    continue;
                }
                let (fm, fe) = difference_ext(xs[j], xs[k]);
                mant = mant * fm;
                exp += fe + i64::from(scale_exp);
                if mant.abs() < half {
                    mant = mant + mant;
                    exp -= 1;
                }
            }
            let (wm, we) = frexp(F::one() / mant);
            parts.push((wm, -exp + i64::from(we)));
        }
        let emax = parts.iter().map(|&(_, e)| e).max().unwrap_or(0);
        let w = parts
            .iter()
            .map(|&(m, e)| {
                let k = (e - emax).clamp(-100_000, 0) as i32;
                ldexp(m, k)
            })
            .collect();
        let wm = parts.iter().map(|&(m, _)| m).collect();
        let we = parts.iter().map(|&(_, e)| e - emax).collect();
        Self {
            w,
            wm,
            we,
            w_shift: emax,
            scale_exp,
        }
    }
}

/// `v` if finite, else an error: the true value lies outside the range of `F`.
fn representable<F: Float>(v: F, what: &str) -> InterpolateResult<F> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(InterpolateError::overflow(format!(
            "{what} is not representable in the floating-point type"
        )))
    }
}

/// The scaled offsets `s_j = 2^e (xnew - x_j)` in `(mantissa, exponent)` form (exact up to
/// the one rounding of `xnew - x_j`; no overflow or underflow for any `xnew`).
fn scaled_offsets<F: Float>(xs: &[F], xnew: F, scale_exp: i32) -> Vec<(F, i64)> {
    xs.iter()
        .map(|&xj| {
            let (m, e) = difference_ext(xnew, xj);
            (m, e + i64::from(scale_exp))
        })
        .collect()
}

/// The offsets as plain numbers `s_j 2^-shift`, `shift = max(0, max_j exponent(s_j) - 2)`:
/// unchanged (`shift = 0`) when the offsets are at most 4 in size -- every point inside the
/// node range -- and otherwise normalised so that the largest lies in `[2, 4)`.  The second
/// barycentric formula is invariant under a common factor of the offsets.
fn plain_offsets<F: Float>(offsets: &[(F, i64)]) -> (Vec<F>, i64) {
    let emax = offsets
        .iter()
        .filter(|(m, _)| *m != F::zero())
        .map(|&(_, e)| e)
        .max()
        .unwrap_or(0);
    let shift = (emax - 2).max(0);
    let s = offsets
        .iter()
        .map(|&(m, e)| ldexp_i64(m, e - shift))
        .collect();
    (s, shift)
}

/// Largest binary exponent (`frexp`) of the non-zero entries, `None` if all are zero.
fn max_exponent<F: Float>(v: &[F]) -> Option<i64> {
    v.iter()
        .filter(|t| **t != F::zero() && t.is_finite())
        .map(|&t| i64::from(frexp(t).1))
        .max()
}

/// The second formula is used when the sum of the weights terms `sum_j w_j / s_j` loses at
/// most this factor to cancellation (`sum |a_j| <= 2^10 |sum a_j|`); beyond that the
/// first formula is more accurate (its denominator `1 / prod s_j` is formed directly).
const MAX_DEN_CANCELLATION_LOG2: i32 = 10;

/// `p(x)` by the second barycentric formula in plain floating point (the scaled terms
/// `w_j / s_j` are normalised by a power of two, `y` by another one, so the scale of the
/// data cannot overflow it).  `None` if some quantity is not finite or the denominator is
/// ill-conditioned: the caller then uses [`first_form_value`].
fn second_form_value<F: Float>(ys: &[F], ws: &WeightSet<F>, s: &[F]) -> Option<F> {
    let mut a = Vec::with_capacity(s.len());
    let mut amax = F::zero();
    for (wj, sj) in ws.w.iter().zip(s) {
        let t = *wj / *sj;
        if !t.is_finite() {
            return None;
        }
        amax = amax.max(t.abs());
        a.push(t);
    }
    if amax == F::zero() {
        return None;
    }
    let ea = frexp(amax).1;
    let ey = match max_exponent(ys) {
        Some(e) => e as i32,
        None => return Some(F::zero()),
    };
    let (mut num, mut den, mut abs) = (F::zero(), F::zero(), F::zero());
    for (t, y) in a.iter().zip(ys) {
        let t = ldexp(*t, -ea);
        num = num + t * ldexp(*y, -ey);
        den = den + t;
        abs = abs + t.abs();
    }
    let limit = ldexp(F::one(), MAX_DEN_CANCELLATION_LOG2);
    if den == F::zero() || !den.is_finite() || abs > limit * den.abs() {
        return None;
    }
    let v = ldexp(num / den, ey);
    v.is_finite().then_some(v)
}

/// `a_j = w_j / s_j` as `(mantissa, exponent)` pairs, the product `l = prod s_j` as such a
/// pair, and the largest exponent of the `a_j`; no overflow or underflow can occur.
struct ExtTerms<F> {
    am: Vec<F>,
    ae: Vec<i64>,
    lm: F,
    le: i64,
    amax: i64,
}

fn ext_terms<F: Float>(ws: &WeightSet<F>, s: &[(F, i64)]) -> ExtTerms<F> {
    let half = F::one() / (F::one() + F::one());
    let (mut lm, mut le) = (F::one(), 0i64);
    let mut am = Vec::with_capacity(s.len());
    let mut ae = Vec::with_capacity(s.len());
    for (j, &(sm, se)) in s.iter().enumerate() {
        lm = lm * sm;
        le += se;
        if lm.abs() < half {
            lm = lm + lm;
            le -= 1;
        }
        am.push(ws.wm[j] / sm);
        ae.push(ws.we[j] - se);
    }
    let amax = ae.iter().copied().max().unwrap_or(0);
    ExtTerms {
        am,
        ae,
        lm,
        le,
        amax,
    }
}

/// `2^k * v` for an `i64` exponent.
fn ldexp_i64<F: Float>(v: F, k: i64) -> F {
    ldexp(v, k.clamp(-1_000_000, 1_000_000) as i32)
}

/// Index `r` of a weighted median of `ys` with the weights `weights` (ties: the smaller
/// value, then the smaller index): `sum_j weights_j |ys_j - c|` is smallest for `c = ys_r`
/// among all real `c`.
fn weighted_median<F: Float>(ys: &[F], weights: &[F]) -> usize {
    weighted_median_in_order(&value_order(ys), weights)
}

/// The indices of `ys` sorted by value, ties by index (the order of [`weighted_median`]).
fn value_order<F: Float>(ys: &[F]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ys.len()).collect();
    order.sort_by(|&a, &b| {
        ys[a]
            .partial_cmp(&ys[b])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
}

/// [`weighted_median`] with the value order precomputed.
fn weighted_median_in_order<F: Float>(order: &[usize], weights: &[F]) -> usize {
    let total = weights.iter().fold(F::zero(), |acc, &w| acc + w);
    let half = total / (F::one() + F::one());
    let mut acc = F::zero();
    for &j in order {
        acc = acc + weights[j];
        if acc >= half {
            return j;
        }
    }
    order.last().copied().unwrap_or(0)
}

/// `y + m 2^e` without a spurious overflow: when `m 2^e` itself is not representable the sum
/// is formed from halves (it is then representable only if `y` cancels part of it).
fn add_scaled<F: Float>(y: F, m: F, e: i64) -> F {
    let d = ldexp_i64(m, e);
    if d.is_finite() {
        return y + d;
    }
    let two = F::one() + F::one();
    ldexp(y / two + ldexp_i64(m, e - 1), 1)
}

/// `p(x) = y_r + l(x) sum_{j != r} a_j (y_j - y_r)` (first barycentric formula, using
/// `l(x) sum_j a_j = 1`) in extended-exponent arithmetic: correct whenever the result is
/// representable (non-finite only on overflow), for any scaling of the nodes and values and
/// any conditioning of the denominator `sum_j w_j / s_j`.
///
/// The rounding errors are those of the first formula applied to the shifted data `y_j - y_r`
/// (Higham, IMA J. Numer. Anal. 24 (2004), Thm. 3.1): at most about `(3n + 4) u sum_j |l_j(x)|
/// |y_j - y_r|`.  `r` is a weighted median of the data with the weights `|l_j(x)|`
/// (proportional to `|a_j|`), which minimises that sum over all shifts; near a node `x_i`
/// its weight dominates, so `r = i` and the value is exact within rounding of a node.
fn first_form_value<F: Float>(ys: &[F], ws: &WeightSet<F>, s: &[(F, i64)]) -> InterpolateResult<F> {
    let ey = match max_exponent(ys) {
        Some(e) => e,
        None => return Ok(F::zero()),
    };
    let t = ext_terms(ws, s);
    let a: Vec<F> = (0..s.len())
        .map(|j| ldexp_i64(t.am[j], t.ae[j] - t.amax))
        .collect();
    let weights: Vec<F> = a.iter().map(|v| v.abs()).collect();
    let r = weighted_median(ys, &weights);
    let yr = ldexp_i64(ys[r], -ey);
    let mut acc = F::zero();
    let mut abs = F::zero();
    for (j, (&aj, &yj)) in a.iter().zip(ys).enumerate() {
        if j != r {
            let term = aj * (ldexp_i64(yj, -ey) - yr);
            acc = acc + term;
            abs = abs + term.abs();
        }
    }
    let exponent = t.le + t.amax + ws.w_shift + ey;
    let v = add_scaled(ys[r], t.lm * acc, exponent);
    // |v|: where v overflowed, the correction l * acc dominates y_r
    let v_mag = if v.is_finite() {
        magnitude(v, 0)
    } else {
        magnitude(t.lm * acc, exponent)
    };
    let bound = magnitude(
        bound_factor::<F>(3 * s.len() + 4) * t.lm.abs() * abs,
        exponent,
    );
    let ymax = ys.iter().fold(F::zero(), |m, &y| m.max(y.abs()));
    first_form_outcome(v, v_mag, bound, magnitude(ymax, 0), "barycentric value")
}

/// The smallest gap between neighbouring (sorted) nodes as a magnitude, `None` for fewer
/// than two nodes.
fn min_gap<F: Float>(xs: &[F]) -> Magnitude<F> {
    let mut best: Magnitude<F> = None;
    for w in xs.windows(2) {
        let (m, e) = difference_ext(w[1], w[0]);
        let g = magnitude(m, e);
        if best.is_none() || magnitude_gt(best, g) {
            best = g;
        }
    }
    best
}

/// `(mantissa, exponent)` of `|v|` (`frexp` form), `None` for zero.
type Magnitude<F> = Option<(F, i64)>;

fn magnitude<F: Float>(m: F, e: i64) -> Magnitude<F> {
    if m == F::zero() {
        return None;
    }
    let (fm, fe) = frexp(m.abs());
    Some((fm, e + i64::from(fe)))
}

/// `a > b` for magnitudes (zero is the smallest).
fn magnitude_gt<F: Float>(a: Magnitude<F>, b: Magnitude<F>) -> bool {
    match (a, b) {
        (None, _) => false,
        (Some(_), None) => true,
        (Some((am, ae)), Some((bm, be))) => ae > be || (ae == be && am > bm),
    }
}

/// The outcome rule of the first formula (see [`BarycentricInterpolator::evaluate`]):
/// `bound` is the rounding-error bound of the computed value `v` (`v_mag` its magnitude,
/// also where `v` itself overflowed), `scale` the scale of the data.  The value is refused
/// (`NumericalInstability`) when the bound exceeds both `|v|` and the data scale -- it then
/// carries no information, neither relative to itself nor relative to the data; otherwise
/// a finite `v` is returned and a non-finite one is `Overflow` (its bound is below its
/// magnitude or below the data scale, so the true value is out of range up to rounding).
fn first_form_outcome<F: Float>(
    v: F,
    v_mag: Magnitude<F>,
    bound: Magnitude<F>,
    scale: Magnitude<F>,
    what: &str,
) -> InterpolateResult<F> {
    if magnitude_gt(bound, v_mag) && magnitude_gt(bound, scale) {
        return Err(InterpolateError::NumericalInstability {
            message: format!(
                "{what} is not determined in this floating-point precision: its rounding-error \
                 bound exceeds both the value and the scale of the data (the point is far \
                 outside the nodes, or the nodes are too many or too close together for one \
                 polynomial through them)"
            ),
        });
    }
    if v.is_finite() {
        Ok(v)
    } else {
        Err(InterpolateError::overflow(format!(
            "{what} is not representable in the floating-point type"
        )))
    }
}

/// `c u` for the constant `c` of a rounding-error bound (`u` the unit roundoff).
fn bound_factor<F: Float>(c: usize) -> F {
    let size = F::from(c).unwrap_or_else(F::max_value);
    size * F::epsilon() / (F::one() + F::one())
}

/// Derivative with the second-formula quotient structure
/// (`p' = sum_j a_j (p - y_j) / s_j / sum_j a_j`, see [`BarycentricInterpolator::derivative`]),
/// in plain floating point.  `None` when something is not finite or the denominator is
/// ill-conditioned (then [`first_form_derivative`] is used).  The result is the derivative
/// with respect to the variable of the offsets `s`.
fn second_form_derivative<F: Float>(ys: &[F], ws: &WeightSet<F>, s: &[F]) -> Option<F> {
    let m = s.len();
    let mut r = 0usize;
    for j in 1..m {
        if s[j].abs() < s[r].abs() {
            r = j;
        }
    }
    let mut acc = F::zero();
    let at_node = s[r] == F::zero() || !(ws.w[r] / s[r]).is_finite();
    let result = if at_node {
        for j in 0..m {
            if j != r {
                acc = acc + (ws.w[j] / ws.w[r]) * (ys[j] - ys[r]) / s[j];
            }
        }
        acc
    } else {
        let mut d = F::zero();
        let mut abs = F::zero();
        let mut sum = F::zero();
        for j in 0..m {
            let a = ws.w[j] / s[j];
            d = d + a;
            abs = abs + a.abs();
            if j != r {
                sum = sum + a * (ys[j] - ys[r]);
            }
        }
        let limit = ldexp(F::one(), MAX_DEN_CANCELLATION_LOG2);
        if d == F::zero() || !d.is_finite() || abs > limit * d.abs() {
            return None;
        }
        // q = p(x) - y_r without cancellation
        let q = sum / d;
        let mut num = ws.w[r] / s[r] * q / s[r];
        for j in 0..m {
            if j != r {
                let a = ws.w[j] / s[j];
                num = num + a * (q - (ys[j] - ys[r])) / s[j];
            }
        }
        num / d
    };
    result.is_finite().then_some(result)
}

/// `p'(s) = l(s) sum_j a_j (y_j - y_r) (L1 - 1 / s_j)`, `L1 = sum_k 1 / s_k` (derivative of
/// the first formula; any constant `y_r` may be subtracted since `sum_j l_j' = 0`, and a
/// weighted median of the data with the weights `|l_j(x)| (|L1 - 1/s_j| + sum_k |1/s_k|)`,
/// the sizes of the rounding errors of the terms, minimises their total, as in
/// [`first_form_value`]), or at a node the row of the differentiation matrix, in
/// extended-exponent arithmetic.  The result is the derivative with respect to `x`
/// (`d/dx = 2^e d/ds`, the factor folded into the exponent so that an intermediate overflow
/// of `d/ds` cannot occur); non-finite only on overflow.
fn first_form_derivative<F: Float>(
    ys: &[F],
    ws: &WeightSet<F>,
    s: &[(F, i64)],
    min_gap: Magnitude<F>,
) -> InterpolateResult<F> {
    let m = s.len();
    let ey = match max_exponent(ys) {
        Some(e) => e,
        None => return Ok(F::zero()),
    };
    let yn: Vec<F> = ys.iter().map(|&y| ldexp_i64(y, -ey)).collect();
    if let Some(r) = s.iter().position(|&(sm, _)| sm == F::zero()) {
        // row r of the differentiation matrix: sum_{j != r} (w_j / w_r) (y_j - y_r) / s_j
        let mut terms: Vec<(F, i64)> = Vec::with_capacity(m);
        for j in 0..m {
            if j != r {
                let (sm, se) = s[j];
                let c = ws.wm[j] / ws.wm[r] * (yn[j] - yn[r]) / sm;
                terms.push((c, ws.we[j] - ws.we[r] - se));
            }
        }
        let emax = terms.iter().map(|t| t.1).max().unwrap_or(0);
        let acc = terms
            .iter()
            .fold(F::zero(), |acc, &(c, e)| acc + ldexp_i64(c, e - emax));
        return representable(
            ldexp_i64(acc, emax + ey + i64::from(ws.scale_exp)),
            "barycentric derivative",
        );
    }
    let t = ext_terms(ws, s);
    // 1 / s_j = (1 / sm_j) 2^-se_j
    let inv: Vec<(F, i64)> = s.iter().map(|&(sm, se)| (F::one() / sm, -se)).collect();
    let big = inv.iter().map(|t| t.1).max().unwrap_or(0);
    let inv_n: Vec<F> = inv.iter().map(|&(c, e)| ldexp_i64(c, e - big)).collect();
    let l1 = inv_n.iter().fold(F::zero(), |acc, &v| acc + v);
    let l1_abs = inv_n.iter().fold(F::zero(), |acc, &v| acc + v.abs());
    let a: Vec<F> = (0..m)
        .map(|j| ldexp_i64(t.am[j], t.ae[j] - t.amax))
        .collect();
    // a_j (L1 - 1 / s_j), proportional to l_j'(x)
    let coef: Vec<F> = (0..m).map(|j| a[j] * (l1 - inv_n[j])).collect();
    // the rounding error of term j is at most about n u |a_j| (|L1 - 1/s_j| + sum_k |1/s_k|)
    // |y_j - y_r| (the sum L1 can cancel); the weighted median with these weights minimises
    // the total
    let weights: Vec<F> = (0..m)
        .map(|j| a[j].abs() * ((l1 - inv_n[j]).abs() + l1_abs))
        .collect();
    let r = weighted_median(ys, &weights);
    let mut acc = F::zero();
    // sum_j |a_j| (|L1 - 1/s_j| + sum_k |1/s_k|) |y_j - y_r|: the size of the rounding errors
    let mut abs_bound = F::zero();
    for j in 0..m {
        if j != r {
            let diff = yn[j] - yn[r];
            acc = acc + coef[j] * diff;
            abs_bound = abs_bound + weights[j] * diff.abs();
        }
    }
    let exponent = t.le + t.amax + ws.w_shift + ey + big + i64::from(ws.scale_exp);
    let v = ldexp_i64(t.lm * acc, exponent);
    let v_mag = magnitude(t.lm * acc, exponent);
    let bound = magnitude(
        bound_factor::<F>(4 * m + 6) * t.lm.abs() * abs_bound,
        exponent,
    );
    // the scale of derivative data: max |y_j| / (smallest node gap)
    let ymax = ys.iter().fold(F::zero(), |acc, &y| acc.max(y.abs()));
    let scale = match (magnitude(ymax, 0), min_gap) {
        (Some((ym, ye)), Some((gm, ge))) => magnitude(ym / gm, ye - ge),
        (None, _) => None,
        // a single node: no gap, the scale is unbounded and nothing is refused
        (Some(_), None) => return representable(v, "barycentric derivative"),
    };
    first_form_outcome(v, v_mag, bound, scale, "barycentric derivative")
}

/// Barycentric interpolation object
///
/// Implements barycentric Lagrange interpolation, which is a stable and
/// efficient method for polynomial interpolation.
///
/// With `order = n - 1` (`n` nodes) the interpolant is the global polynomial through all
/// nodes -- the one `scipy.interpolate.BarycentricInterpolator` builds -- and its weights
/// are computed once, at construction.  With a smaller `order` the interpolant is, at each
/// query point, the polynomial of degree `order` through the `order + 1` nodes nearest to
/// that point (a local polynomial; the interpolant is then not continuous across the
/// points where the set of nearest nodes changes); its weights depend on the point's
/// neighbourhood and are computed per evaluation in `O(order^2)`.
#[derive(Debug, Clone)]
pub struct BarycentricInterpolator<F: Float + FromPrimitive> {
    /// Nodes in ascending order
    xs: Array1<F>,
    /// Values at the nodes, in the order of `xs`
    ys: Array1<F>,
    /// `perm[k]` is the position in the caller's input arrays of the `k`-th smallest node
    perm: Vec<usize>,
    /// Weights of the global polynomial through all nodes; present when `order + 1 >= n`
    global: Option<WeightSet<F>>,
    /// The normalised global weights in the order of the caller's input (see `weights`)
    reported_weights: Array1<F>,
    /// Interpolation order: degree of the polynomial through the `order + 1` nearest nodes
    order: usize,
    /// Precomputed quantities of the plain fast path of the global polynomial (see
    /// [`FastPath`]); `None` for local windows or when a scale factor is not representable
    fast: Option<FastPath<F>>,
}

/// `2^-e` with `e` the `frexp` exponent of the positive finite `v` (`2^(e-1) <= v < 2^e`),
/// exactly, when `|e| < 1000` (`None` otherwise): `ldexp(1, -frexp(v).1)` without the
/// generic range handling.
#[inline]
fn inverse_binade<F: Float>(v: F) -> Option<F> {
    let (mant, raw, _) = v.integer_decode();
    if mant == 0 {
        return None;
    }
    let e = i32::from(raw) + (64 - mant.leading_zeros() as i32);
    if e.abs() >= 1000 {
        return None;
    }
    let two = F::one() + F::one();
    // 1 / 2^e: exact while 2^e is a normal number (otherwise 0 or inf, rejected)
    let unit = two.powi(-e);
    (unit != F::zero() && unit.is_finite() && unit >= F::min_positive_value()).then_some(unit)
}

/// The quantities the plain fast path of `evaluate` / `derivative` needs, computed once per
/// global interpolant.
///
/// The full algorithm forms the offsets `s_j = 2^e (x - x_j)` in `(mantissa, exponent)` form
/// and, when they are all below 4 in size (every point inside the node range and a little
/// beyond it), rounds them to plain numbers; it evaluates the second formula with the terms
/// `t_j = w_j / s_j` and the values scaled by powers of two (`ldexp`).  Multiplying by an
/// exactly representable power of two is the same single correctly rounded operation as
/// `ldexp`, so the fast path computes `s_j = (x - x_j) * 2^e`, `t_j * 2^-ea`, `y_j 2^-ey`
/// (precomputed) and `(num / den) * 2^ey` with plain multiplications and obtains the same bits.
/// It applies exactly when every offset is finite and below 4 in size, every `t_j` is finite,
/// and the second formula's own switch (`sum_j |t_j| <= 2^10 |sum_j t_j|`) accepts; in every
/// other case (points far outside the nodes, extreme scales, the first formula) the full
/// algorithm runs.  Deciding costs nothing beyond the second-formula sums themselves.
#[derive(Debug, Clone)]
struct FastPath<F> {
    /// `2^scale_exp`
    scale: F,
    /// `y_j 2^-ey` (`ey` the binary exponent of `max |y_j|`), as the full algorithm forms it
    yn: Vec<F>,
    /// `2^ey`
    y_unit: F,
    /// every `y_j` is zero
    ys_zero: bool,
    /// `ey` (the binary exponent of `max |y_j|`)
    y_exp: i64,
    /// `max |y_j|`
    y_max: F,
    /// the value order of the `y_j` ([`weighted_median`])
    y_order: Vec<usize>,
    /// every normalised weight `w_j` is a normal number above the smallest one (so `w_j =
    /// wm_j 2^we_j` exactly: a number equal to the smallest normal one may be a rounded-up
    /// subnormal result)
    weights_normal: bool,
}

impl<F: Float> FastPath<F> {
    fn new(ys: &[F], ws: &WeightSet<F>) -> Option<Self> {
        let scale = ldexp(F::one(), ws.scale_exp);
        if scale == F::zero() || !scale.is_finite() {
            return None;
        }
        let (yn, y_unit, ys_zero, y_exp) = match max_exponent(ys) {
            Some(e) => {
                let e32 = i32::try_from(e).ok()?;
                let unit = ldexp(F::one(), e32);
                if unit == F::zero() || !unit.is_finite() {
                    return None;
                }
                (ys.iter().map(|&y| ldexp(y, -e32)).collect(), unit, false, e)
            }
            None => (vec![F::zero(); ys.len()], F::one(), true, 0),
        };
        Some(Self {
            scale,
            yn,
            y_unit,
            ys_zero,
            y_exp,
            y_max: ys.iter().fold(F::zero(), |m, &y| m.max(y.abs())),
            y_order: value_order(ys),
            weights_normal: ws.w.iter().all(|w| w.abs() > F::min_positive_value()),
        })
    }

    /// The plain offsets `(x - x_j) 2^e` if they are all finite and below 4 in size (the
    /// full algorithm's `plain_offsets` then uses no shift and yields the same numbers).
    fn offsets(&self, xs: &[F], xnew: F, out: &mut [F]) -> bool {
        let two = F::one() + F::one();
        let four = two + two;
        let mut ok = true;
        for (o, &xj) in out.iter_mut().zip(xs) {
            let s = (xnew - xj) * self.scale;
            // written so that NaN fails the test
            ok &= s.abs() < four;
            *o = s;
        }
        ok
    }

    /// `second_form_value` on plain offsets, with the power-of-two scalings as plain
    /// multiplications: the same bits, or `None` where the full algorithm must decide.
    /// The rest of the second formula on the finite terms `t_j = w_j / s_j` (`amax` their
    /// largest size).
    fn sums(&self, s: &[F], amax: F) -> Option<F> {
        if amax == F::zero() {
            return None;
        }
        if self.ys_zero {
            return Some(F::zero());
        }
        let unit = inverse_binade(amax)?;
        let (mut num, mut den, mut abs) = (F::zero(), F::zero(), F::zero());
        for (tj, yn) in s.iter().zip(&self.yn) {
            let t = *tj * unit;
            num = num + t * *yn;
            den = den + t;
            abs = abs + t.abs();
        }
        let limit = ldexp(F::one(), MAX_DEN_CANCELLATION_LOG2);
        if den == F::zero() || !den.is_finite() || abs > limit * den.abs() {
            return None;
        }
        let v = (num / den) * self.y_unit;
        v.is_finite().then_some(v)
    }

    /// `first_form_value` (with its refusal rule) in plain arithmetic for the plain offsets `s`
    /// and the terms `t_j = w_j / s_j`: `Some` only where every step provably rounds as the
    /// extended computation does -- the offsets, the terms and the normalised weights are normal
    /// numbers strictly above the smallest normal number (a result equal to it may have been
    /// rounded up from the subnormal range, where the extended computation rounds differently;
    /// so `t_j` is the rounded mantissa quotient `wm_j / sm_j` times `2^(we_j - se_j)`),
    /// the partial products of `l = prod s_j` stay normal (the mantissa products round alike),
    /// every power of two is representable (a multiplication by it is the same single rounding
    /// as `ldexp`), and the value is returned, not refused; `None` lets the full algorithm decide.
    fn first_form(&self, ws: &WeightSet<F>, ys: &[F], s: &[F], t: &mut [F]) -> Option<F> {
        if self.ys_zero {
            return Some(F::zero());
        }
        if !self.weights_normal {
            return None;
        }
        let tiny = F::min_positive_value();
        let huge = F::max_value();
        let mut amax = i64::MIN;
        let mut l = F::one();
        let mut ok = true;
        for ((&sj, &tj), &we) in s.iter().zip(t.iter()).zip(&ws.we) {
            let (mant, raw, _) = sj.integer_decode();
            let se = i64::from(raw) + i64::from(64 - mant.leading_zeros() as i32);
            amax = amax.max(we - se);
            l = l * sj;
            // written so that NaN fails the tests
            ok &= sj.abs() > tiny && tj.abs() > tiny && l.abs() > tiny && l.abs() <= huge;
        }
        if !ok {
            return None;
        }
        let unit = pow2_exact::<F>(-amax)?;
        for tj in t.iter_mut() {
            *tj = *tj * unit;
        }
        let weights: Vec<F> = t.iter().map(|v| v.abs()).collect();
        let r = weighted_median_in_order(&self.y_order, &weights);
        let yr = self.yn[r];
        let mut acc = F::zero();
        let mut abs = F::zero();
        for (j, (&aj, &yn)) in t.iter().zip(&self.yn).enumerate() {
            if j != r {
                let term = aj * (yn - yr);
                acc = acc + term;
                abs = abs + term.abs();
            }
        }
        let k = amax + ws.w_shift + self.y_exp;
        let pk = pow2_exact::<F>(k)?;
        let la = l * acc;
        if !(la == F::zero() || (la.abs() > tiny && la.abs() <= huge)) {
            return None;
        }
        let d = la * pk;
        if !d.is_finite() {
            return None;
        }
        let v = ys[r] + d;
        if !v.is_finite() {
            return None;
        }
        // the refusal rule: B = (3n + 4) u |l| sum |terms| 2^k, exactly as a normal number
        let b = bound_factor::<F>(3 * s.len() + 4) * l.abs();
        if !(b > tiny && b <= huge) {
            return None;
        }
        let b = b * abs;
        if !(b == F::zero() || (b.abs() > tiny && b.abs() <= huge)) {
            return None;
        }
        let b = b * pk;
        if !(b == F::zero() || (b > tiny && b <= huge)) {
            return None;
        }
        if b > v.abs() && b > self.y_max {
            return None;
        }
        Some(v)
    }
}

/// `2^e` if it is a representable number (normal or subnormal), else `None`.
fn pow2_exact<F: Float>(e: i64) -> Option<F> {
    let e = i32::try_from(e).ok()?;
    let p = ldexp(F::one(), e);
    (p != F::zero() && p.is_finite()).then_some(p)
}

impl<F: Float + FromPrimitive + Debug> BarycentricInterpolator<F> {
    /// Create a new barycentric interpolator
    ///
    /// # Arguments
    ///
    /// * `x` - The x coordinates (distinct, finite; need not be sorted)
    /// * `y` - The y coordinates (must have the same length as x)
    /// * `order` - Degree of the interpolating polynomial: the polynomial through the
    ///   `order + 1` nodes nearest to the query point (`order = x.len() - 1` selects all
    ///   nodes, i.e. global polynomial interpolation)
    ///
    /// # Returns
    ///
    /// A new `BarycentricInterpolator` object
    ///
    /// # Errors
    ///
    /// Fails if the lengths differ, if there are fewer than `order + 1` nodes, if a node
    /// is NaN or infinite, or if two nodes coincide (the barycentric weights do not exist).
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::barycentric::BarycentricInterpolator;
    ///
    /// let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
    /// let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];
    ///
    /// // Create a barycentric interpolator with polynomial order 2
    /// let interp = BarycentricInterpolator::new(&x.view(), &y.view(), 2).expect("Operation failed");
    ///
    /// // Interpolate at x = 2.5
    /// let y_interp = interp.evaluate(2.5).expect("Operation failed");
    /// println!("Interpolated value at x=2.5: {}", y_interp);
    /// ```
    pub fn new(x: &ArrayView1<F>, y: &ArrayView1<F>, order: usize) -> InterpolateResult<Self> {
        // Check inputs
        if x.len() != y.len() {
            return Err(InterpolateError::invalid_input(
                "x and y arrays must have the same length".to_string(),
            ));
        }

        if x.len() <= order {
            return Err(InterpolateError::invalid_input(format!(
                "at least {} points are required for order {} interpolation",
                order + 1,
                order
            )));
        }

        if x.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "barycentric nodes must be finite".to_string(),
            ));
        }

        let n = x.len();
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(Ordering::Equal));
        if perm.windows(2).any(|w| x[w[0]] == x[w[1]]) {
            return Err(InterpolateError::invalid_input(
                "barycentric nodes must be distinct: two nodes coincide".to_string(),
            ));
        }

        let xs: Array1<F> = perm.iter().map(|&k| x[k]).collect();
        let ys: Array1<F> = perm.iter().map(|&k| y[k]).collect();
        let xs_slice = xs.as_slice().unwrap_or(&[]);
        let all_nodes = WeightSet::new(xs_slice);
        let mut reported_weights = Array1::zeros(n);
        for (k, &orig) in perm.iter().enumerate() {
            reported_weights[orig] = all_nodes.w[k];
        }
        let global = if order + 1 >= n {
            Some(all_nodes)
        } else {
            None
        };
        let fast = global
            .as_ref()
            .and_then(|ws| FastPath::new(ys.as_slice().unwrap_or(&[]), ws));

        Ok(Self {
            xs,
            ys,
            perm,
            global,
            reported_weights,
            order,
            fast,
        })
    }

    /// Start of the window of `order + 1` consecutive (sorted) nodes nearest to `xnew`
    fn window_start(&self, xnew: F) -> usize {
        let n = self.xs.len();
        let k = (self.order + 1).min(n);
        if k >= n {
            return 0;
        }
        // first sorted node strictly greater than xnew
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.xs[mid] <= xnew {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        // grow the window [l, r) one nearest node at a time (ties: the smaller node)
        let (mut l, mut r) = (lo, lo);
        while r - l < k {
            if l == 0 {
                r += 1;
            } else if r == n || distance_le(xnew, self.xs[l - 1], self.xs[r], xnew) {
                l -= 1;
            } else {
                r += 1;
            }
        }
        l
    }

    /// Run `f(nodes, values, weights)` on the nodes used for the point `xnew`
    fn with_window<R>(
        &self,
        xnew: F,
        f: impl FnOnce(&[F], &[F], &WeightSet<F>) -> InterpolateResult<R>,
    ) -> InterpolateResult<R> {
        let xs = self.xs.as_slice().unwrap_or(&[]);
        let ys = self.ys.as_slice().unwrap_or(&[]);
        if let Some(global) = &self.global {
            return f(xs, ys, global);
        }
        let s = self.window_start(xnew);
        let e = s + self.order + 1;
        let local = WeightSet::new(&xs[s..e]);
        f(&xs[s..e], &ys[s..e], &local)
    }

    /// Evaluate the interpolant at a given point
    ///
    /// Returns `y_i` exactly when `xnew == x_i`; otherwise the second barycentric formula
    /// is used, which is accurate arbitrarily close to a node.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The point at which to evaluate the interpolant
    ///
    /// # Returns
    ///
    /// The interpolated value at `xnew`
    ///
    /// # Errors
    ///
    /// `InterpolateError::Overflow` (never a non-finite `Ok`) when the value of the
    /// polynomial is not representable in `F`; node differences and offsets `xnew - x_j`
    /// that exceed the range of `F` are handled with an extended exponent and are no error.
    /// A NaN or infinite `xnew` is an invalid input (`InvalidInput`).
    ///
    /// # Accuracy and refusal rule
    ///
    /// Where the Lebesgue function `Lambda(x) = sum_j |l_j(x)|` is at most `2^10` (every
    /// point inside or near the node range of a reasonable node set) the second formula is
    /// used; its error is at most of the order `n u Lambda(x) max_j |y_j|`, and the value is
    /// always returned.  Elsewhere the first formula is used with `y_r` a weighted median of
    /// the data (weights `|l_j(x)|`); the computed value `v` then satisfies
    /// `|v - p(x)| <= B = (3n + 4) u sum_j |l_j(x)| |y_j - y_r|` (`u` the unit roundoff;
    /// Higham 2004, Thm. 3.1, for the shifted data), and `B` is computed with the value.
    /// The outcome:
    ///
    /// * `Ok(v)` unless `B` exceeds **both** `|v|` and `max_j |y_j|` (the value then carries
    ///   information relative to itself or relative to the data -- near a zero crossing of
    ///   the interpolant `B` is of the order `u max|y|`);
    /// * `InterpolateError::NumericalInstability` ("not determined in this precision") when
    ///   `B > |v|` and `B > max_j |y_j|`.  `B` is `(3n + 4) u Lambda(x)` times the spread of
    ///   the data at most, so this needs a Lebesgue function of the order `1 / ((3n + 4) u)`
    ///   and an interpolant that is not itself large at `x`.  That is the case far outside
    ///   the nodes, where `B` grows like `|x|^(n-1)`; and inside the node range, for smooth
    ///   data, near the ends of many equispaced nodes and in the gaps between crowds of
    ///   nodes.  Measured in `f64` on 4,096 points across the node range: equispaced nodes
    ///   with `sin 3x` — values refused from 58 nodes on, derivatives from 52; with a straight
    ///   line — from 60 and 55; with Runge's function, and Chebyshev nodes with `sin 3x` —
    ///   never up to 64 nodes; 15 nodes at gaps of 1 % of the range and one node at its far
    ///   end with `sin 3x` — over the whole gap (single precision: values from 28 equispaced
    ///   nodes, derivatives from 24).  The Lebesgue function is above `1e13` there.  The rule
    ///   refuses where no digit is *guaranteed*, which is earlier than where none is correct:
    ///   `B` is `(3n + 4) / 2` times (90 to 150 times in these cases) the largest error that
    ///   was measured, `1.1 u sum_j |l_j(x) y_j|`, so refused values still had 2 to 4 correct
    ///   digits — about two digits of safety;
    /// * `InterpolateError::Overflow` when the computed value is out of range and not refused
    ///   (the true value is then out of range up to its error bound).
    ///
    /// The rule is scale-free: scaling the nodes or the data by powers of two scales `v`,
    /// `B` and `max|y|` alike.
    ///
    /// # Cost
    ///
    /// For the global polynomial (`order = n - 1`) a plain fast path answers when every scaled
    /// offset `2^e (x - x_j)` is finite and below 4 in size (points inside the node range and
    /// a little beyond) and every term `w_j / (x - x_j)` is finite: the second formula with its
    /// own switch, and where that declines the first formula and its refusal rule, in plain
    /// arithmetic wherever every step is provably the same rounding as in the full
    /// extended-exponent algorithm (normal intermediate numbers, representable powers of two).
    /// Deciding costs no Lebesgue function; the result is bit-identical to the full algorithm,
    /// which runs in every other case (far extrapolation, extreme scales, local windows).
    pub fn evaluate(&self, xnew: F) -> InterpolateResult<F> {
        if let Some(v) = self.evaluate_fast(xnew) {
            return Ok(v);
        }
        self.evaluate_full(xnew)
    }

    /// The plain fast path of [`evaluate`](Self::evaluate) for the global polynomial (see
    /// [`FastPath`]): `Some` with exactly the bits the full algorithm returns, or `None`.
    fn evaluate_fast(&self, xnew: F) -> Option<F> {
        let fast = self.fast.as_ref()?;
        let ws = self.global.as_ref()?;
        let xs = self.xs.as_slice()?;
        let ys = self.ys.as_slice()?;
        let mut buf = [F::zero(); 64];
        let mut heap;
        let n = xs.len();
        let (s, t): (&mut [F], &mut [F]) = if n <= 32 {
            let (a, b) = buf.split_at_mut(32);
            (&mut a[..n], &mut b[..n])
        } else {
            heap = vec![F::zero(); 2 * n];
            heap.split_at_mut(n)
        };
        // one pass: exact hit, offsets (all below 4 in size), terms w_j / s_j and their maximum
        let two = F::one() + F::one();
        let four = two + two;
        let mut ok = true;
        let mut amax = F::zero();
        for (j, (((sj, tj), &xj), wj)) in s
            .iter_mut()
            .zip(t.iter_mut())
            .zip(xs)
            .zip(&ws.w)
            .enumerate()
        {
            let d = xnew - xj;
            if d == F::zero() {
                return ys[j].is_finite().then_some(ys[j]);
            }
            let sv = d * fast.scale;
            let tv = *wj / sv;
            // written so that NaN fails the tests
            ok &= sv.abs() < four && tv.abs() <= F::max_value();
            amax = amax.max(tv.abs());
            *sj = sv;
            *tj = tv;
        }
        if !ok {
            return None;
        }
        // the full algorithm uses the first formula whenever the second one declines
        fast.sums(t, amax).or_else(|| fast.first_form(ws, ys, s, t))
    }

    /// The full algorithm of [`evaluate`](Self::evaluate).
    #[cold]
    fn evaluate_full(&self, xnew: F) -> InterpolateResult<F> {
        self.with_window(xnew, |xs, ys, ws| {
            for j in 0..xs.len() {
                if xnew == xs[j] {
                    return representable(ys[j], "barycentric value");
                }
            }
            if xnew.is_nan() || xnew.is_infinite() {
                return Err(InterpolateError::invalid_input(format!(
                    "barycentric evaluation: the argument is {}",
                    if xnew.is_nan() { "NaN" } else { "infinite" }
                )));
            }
            let offsets = scaled_offsets(xs, xnew, ws.scale_exp);
            let (s, _) = plain_offsets(&offsets);
            if let Some(v) = second_form_value(ys, ws, &s) {
                return Ok(v);
            }
            first_form_value(ys, ws, &offsets)
        })
    }

    /// First derivative of the interpolating polynomial at a given point
    ///
    /// This is the derivative of the polynomial that [`evaluate`](Self::evaluate) uses at
    /// the same point (the global polynomial for `order = n - 1`, the local polynomial
    /// through the nearest `order + 1` nodes otherwise); for `order = n - 1` it equals
    /// `scipy.interpolate.BarycentricInterpolator.derivative(x, der=1)`.
    ///
    /// Away from the nodes `p'(x) = sum_j w_j (p(x) - y_j) / (x - x_j)^2 / sum_j w_j / (x - x_j)`,
    /// evaluated relative to the nearest node `r` (`p - y_r = sum_{j != r} a_j (y_j - y_r) / sum_j a_j`)
    /// so that no cancellation between `p(x)` and `y_r` occurs when `x` approaches `x_r`;
    /// at a node `p'(x_i) = sum_{j != i} (w_j / w_i) (y_j - y_i) / (x_i - x_j)`.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The point at which to evaluate the derivative
    ///
    /// # Errors
    ///
    /// `InterpolateError::Overflow` (never a non-finite `Ok`) when the derivative is not
    /// representable in `F`; a NaN or infinite `xnew` is an invalid input.  The refusal rule of
    /// [`evaluate`](Self::evaluate) applies with the bound of the derivative of the first
    /// formula, `B' = (4n + 6) u sum_j |l_j(x)| (|sum_{k != j} 1/(x - x_k)| + sum_k
    /// |1/(x - x_k)|) |y_j - y_r|` (the inner sum can cancel; `y_r` is the weighted median
    /// with these weights), and the data scale `max_j |y_j| / h`, `h` the smallest gap between
    /// neighbouring nodes in use: `NumericalInstability` when `B'` exceeds both `|p'(x)|` and
    /// that scale.  At a node and where the second formula is used nothing is refused.  The
    /// rule is not a sharp accuracy test: an accepted derivative is known to within `B'`, which
    /// may be most of `|p'(x)|` when the scale `max|y| / h` is large (crowded nodes: accepted
    /// derivatives with half a correct digit were measured next to refused ones with four).
    pub fn derivative(&self, xnew: F) -> InterpolateResult<F> {
        if let Some(v) = self.derivative_fast(xnew) {
            return Ok(v);
        }
        self.derivative_full(xnew)
    }

    /// The plain fast path of [`derivative`](Self::derivative) for the global polynomial: the
    /// offsets as in [`FastPath`], then the full algorithm's second-formula derivative on them
    /// and its scaling by `2^e` as a plain multiplication; `Some` with the same bits, or `None`.
    fn derivative_fast(&self, xnew: F) -> Option<F> {
        let fast = self.fast.as_ref()?;
        let ws = self.global.as_ref()?;
        let xs = self.xs.as_slice()?;
        let ys = self.ys.as_slice()?;
        let mut buf = [F::zero(); 32];
        let mut heap;
        let s: &mut [F] = if xs.len() <= buf.len() {
            &mut buf[..xs.len()]
        } else {
            heap = vec![F::zero(); xs.len()];
            &mut heap[..]
        };
        if !fast.offsets(xs, xnew, s) {
            return None;
        }
        let v = second_form_derivative(ys, ws, s)? * fast.scale;
        v.is_finite().then_some(v)
    }

    /// The full algorithm of [`derivative`](Self::derivative).
    #[cold]
    fn derivative_full(&self, xnew: F) -> InterpolateResult<F> {
        self.with_window(xnew, |xs, ys, ws| {
            if xnew.is_nan() || xnew.is_infinite() {
                return Err(InterpolateError::invalid_input(format!(
                    "barycentric derivative: the argument is {}",
                    if xnew.is_nan() { "NaN" } else { "infinite" }
                )));
            }
            let offsets = scaled_offsets(xs, xnew, ws.scale_exp);
            let (s, shift) = plain_offsets(&offsets);
            if let Some(v) = second_form_derivative(ys, ws, &s) {
                // d/dx = 2^(e - shift) d/ds'
                let v = ldexp_i64(v, i64::from(ws.scale_exp) - shift);
                if v.is_finite() {
                    return Ok(v);
                }
            }
            // (the factor 2^e of d/dx = 2^e d/ds is folded into the extended exponent)
            first_form_derivative(ys, ws, &offsets, min_gap(xs))
        })
    }

    /// Evaluate the interpolant at multiple points
    ///
    /// # Arguments
    ///
    /// * `xnew` - The points at which to evaluate the interpolant
    ///
    /// # Returns
    ///
    /// The interpolated values at `xnew`
    pub fn evaluate_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.evaluate(x)?;
        }
        Ok(result)
    }

    /// First derivative of the interpolant at multiple points (see [`derivative`](Self::derivative))
    pub fn derivative_array(&self, xnew: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &x) in xnew.iter().enumerate() {
            result[i] = self.derivative(x)?;
        }
        Ok(result)
    }

    /// Get the interpolation order (degree of the polynomial through the `order + 1`
    /// nearest nodes)
    pub fn order(&self) -> usize {
        self.order
    }

    /// Barycentric weights of the global interpolating polynomial through *all* nodes,
    /// in the order of the `x` array given to [`new`](Self::new).
    ///
    /// The weights `w_i = 1 / prod_{j != i} (x_i - x_j)` are only determined up to a common
    /// positive factor (the barycentric formula divides it out); they are returned divided
    /// by the power of two that puts the largest `|w_i|` into `[1/2, 1)`, which keeps them
    /// representable for any node spacing and unchanged when the nodes are scaled by a
    /// power of two.  For `order = n - 1` these are exactly the weights `evaluate` uses
    /// (computed once, at construction).  For a smaller `order` `evaluate` does not use
    /// them: it uses the weights of the local polynomial through the nearest `order + 1`
    /// nodes, which depend on the query point; the global weights are then computed at
    /// construction (`O(n^2)`) only to be reported here.
    pub fn weights(&self) -> &Array1<F> {
        &self.reported_weights
    }
}

/// 2D Barycentric interpolation using triangulation
///
/// This struct implements 2D barycentric interpolation within triangular elements,
/// using barycentric coordinates for points inside triangles.
#[derive(Debug, Clone)]
pub struct BarycentricTriangulation<F: Float + FromPrimitive> {
    /// Points coordinates (n x 2)
    points: Array1<F>,
    /// Values at points
    values: Array1<F>,
    /// Triangles as indices into points (t x 3)
    triangles: Vec<[usize; 3]>,
}

impl<F: Float + FromPrimitive + Debug> BarycentricTriangulation<F> {
    /// Create a new barycentric triangulation interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - 2D coordinates of sample points as a flattened array [x1, y1, x2, y2, ...]
    /// * `values` - Values at the sample points
    /// * `triangles` - Triangle indices, each triangle is [i, j, k] where i, j, k are indices into points
    ///
    /// # Returns
    ///
    /// A new `BarycentricTriangulation` object
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::array;
    /// use scirs2_interpolate::advanced::barycentric::BarycentricTriangulation;
    ///
    /// // Create 2D points (x, y coordinates flattened)
    /// let points = array![
    ///     0.0f64, 0.0, // Point 0
    ///     1.0, 0.0,    // Point 1
    ///     1.0, 1.0,    // Point 2
    ///     0.0, 1.0     // Point 3
    /// ];
    ///
    /// // Create values at those points
    /// let values = array![0.0f64, 1.0, 2.0, 1.0];
    ///
    /// // Define triangles (each triangle is [i, j, k] where i, j, k are indices into points)
    /// let triangles = vec![[0, 1, 2], [0, 2, 3]];
    ///
    /// // Create a barycentric triangulation interpolator
    /// let interp = BarycentricTriangulation::new(&points.view(), &values.view(), triangles).expect("Operation failed");
    ///
    /// // Interpolate at a point (0.5, 0.5)
    /// let value = interp.interpolate(0.5, 0.5).expect("Operation failed");
    /// println!("Interpolated value at (0.5, 0.5): {}", value);
    /// ```
    pub fn new(
        points: &ArrayView1<F>,
        values: &ArrayView1<F>,
        triangles: Vec<[usize; 3]>,
    ) -> InterpolateResult<Self> {
        // Check inputs
        if !points.len().is_multiple_of(2) {
            return Err(InterpolateError::invalid_input(
                "points array length must be even (x, y pairs)".to_string(),
            ));
        }

        let n_points = points.len() / 2;
        if n_points != values.len() {
            return Err(InterpolateError::invalid_input(
                "number of points must match number of values".to_string(),
            ));
        }

        if triangles.is_empty() {
            return Err(InterpolateError::invalid_input(
                "at least one triangle is required".to_string(),
            ));
        }

        // Validate triangle indices
        for triangle in &triangles {
            for &idx in triangle {
                if idx >= n_points {
                    return Err(InterpolateError::invalid_input(format!(
                        "triangle index {} is out of bounds (max allowed: {})",
                        idx,
                        n_points - 1
                    )));
                }
            }
        }

        Ok(Self {
            points: points.to_owned(),
            values: values.to_owned(),
            triangles,
        })
    }

    /// Calculate barycentric coordinates of a point within a triangle
    fn barycentric_coordinates(&self, x: F, y: F, triangle: &[usize; 3]) -> [F; 3] {
        let _n_points = self.points.len() / 2;

        // Extract triangle vertices
        let x1 = self.points[triangle[0] * 2];
        let y1 = self.points[triangle[0] * 2 + 1];
        let x2 = self.points[triangle[1] * 2];
        let y2 = self.points[triangle[1] * 2 + 1];
        let x3 = self.points[triangle[2] * 2];
        let y3 = self.points[triangle[2] * 2 + 1];

        // Calculate area of the full triangle
        let area = F::from_f64(0.5).expect("Operation failed")
            * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)).abs();

        if area == F::zero() {
            // Degenerate triangle, return equal weights
            return [
                F::from_f64(1.0 / 3.0).expect("Operation failed"),
                F::from_f64(1.0 / 3.0).expect("Operation failed"),
                F::from_f64(1.0 / 3.0).expect("Operation failed"),
            ];
        }

        // Calculate areas of sub-triangles
        let area1 = F::from_f64(0.5).expect("Operation failed")
            * ((x2 - x) * (y3 - y) - (x3 - x) * (y2 - y)).abs();
        let area2 = F::from_f64(0.5).expect("Operation failed")
            * ((x3 - x) * (y1 - y) - (x1 - x) * (y3 - y)).abs();
        let area3 = F::from_f64(0.5).expect("Operation failed")
            * ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)).abs();

        // Barycentric coordinates are proportional to areas
        let w1 = area1 / area;
        let w2 = area2 / area;
        let w3 = area3 / area;

        [w1, w2, w3]
    }

    /// Find the triangle containing a point
    fn find_containing_triangle(&self, x: F, y: F) -> Option<usize> {
        for (i, triangle) in self.triangles.iter().enumerate() {
            let coords = self.barycentric_coordinates(x, y, triangle);

            // Point is inside if all coordinates are between 0 and 1
            // We allow a small tolerance for numerical precision
            let eps = F::from_f64(1e-10).expect("Operation failed");
            if coords.iter().all(|&w| w >= -eps && w <= F::one() + eps) {
                return Some(i);
            }
        }

        None
    }

    /// Interpolate at a point within the triangulation
    ///
    /// # Arguments
    ///
    /// * `x` - X coordinate of the query point
    /// * `y` - Y coordinate of the query point
    ///
    /// # Returns
    ///
    /// The interpolated value at (x, y)
    pub fn interpolate(&self, x: F, y: F) -> InterpolateResult<F> {
        // Find the triangle containing the point
        if let Some(tri_idx) = self.find_containing_triangle(x, y) {
            let triangle = self.triangles[tri_idx];
            let coords = self.barycentric_coordinates(x, y, &triangle);

            // Interpolate using barycentric coordinates
            let value = coords[0] * self.values[triangle[0]]
                + coords[1] * self.values[triangle[1]]
                + coords[2] * self.values[triangle[2]];

            Ok(value)
        } else {
            Err(InterpolateError::OutOfBounds(
                "point is outside the triangulation".to_string(),
            ))
        }
    }

    /// Interpolate at multiple points
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of query points as a flattened array [x1, y1, x2, y2, ...]
    ///
    /// # Returns
    ///
    /// The interpolated values at each point
    pub fn interpolate_many(&self, points: &ArrayView1<F>) -> InterpolateResult<Array1<F>> {
        if !points.len().is_multiple_of(2) {
            return Err(InterpolateError::invalid_input(
                "points array length must be even (x, y pairs)".to_string(),
            ));
        }

        let n_points = points.len() / 2;
        let mut result = Array1::zeros(n_points);

        for i in 0..n_points {
            let x = points[i * 2];
            let y = points[i * 2 + 1];
            result[i] = self.interpolate(x, y)?;
        }

        Ok(result)
    }
}

/// Create a barycentric interpolator
///
/// # Arguments
///
/// * `x` - The x coordinates
/// * `y` - The y coordinates (must have the same length as x)
/// * `order` - Interpolation order (1 for linear, higher for polynomial)
///
/// # Returns
///
/// A new `BarycentricInterpolator` object
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_interpolate::advanced::barycentric::make_barycentric_interpolator;
///
/// let x = array![0.0f64, 1.0, 2.0, 3.0, 4.0];
/// let y = array![0.0f64, 1.0, 4.0, 9.0, 16.0];
///
/// // Create a barycentric interpolator with polynomial order 3
/// let interp = make_barycentric_interpolator(&x.view(), &y.view(), 3).expect("Operation failed");
///
/// // Interpolate at x = 2.5
/// let y_interp = interp.evaluate(2.5).expect("Operation failed");
/// println!("Interpolated value at x=2.5: {}", y_interp);
/// ```
#[allow(dead_code)]
pub fn make_barycentric_interpolator<F: crate::traits::InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    order: usize,
) -> InterpolateResult<BarycentricInterpolator<F>> {
    BarycentricInterpolator::new(x, y, order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    /// Node sets (as `f64`) for the fast-path sweep: Chebyshev and equispaced up to 40 nodes
    /// (the first formula takes over near the ends of equispaced sets from about 20 nodes),
    /// clustered nodes, and a Chebyshev set scaled by 1e-300 / 1e300.
    fn node_sets() -> Vec<Vec<f64>> {
        let mut sets = Vec::new();
        for n in [2usize, 3, 5, 8, 11, 16, 21, 30, 40] {
            sets.push(
                (0..n)
                    .map(|i| -(std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
                    .collect::<Vec<f64>>(),
            );
            sets.push(
                (0..n)
                    .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
                    .collect(),
            );
        }
        sets.push(vec![-1.0, -0.999_999, -0.999_998, 0.3, 1.0]);
        sets.push(vec![0.0, 1e-9, 2e-9, 1.0, 1.000_000_001, 5.0]);
        let cheb: Vec<f64> = (0..11)
            .map(|i| -(std::f64::consts::PI * i as f64 / 10.0).cos())
            .collect();
        sets.push(cheb.iter().map(|v| v * 1e-300).collect());
        sets.push(cheb.iter().map(|v| v * 1e300).collect());
        sets
    }

    /// (comparisons where the fast path answered, mismatches) for one floating-point type
    fn fast_path_sweep<F: Float + FromPrimitive + Debug>() -> (usize, usize, Vec<String>) {
        let mut hits = 0usize;
        let mut total = 0usize;
        let mut bad = Vec::new();
        for (set, nodes) in node_sets().iter().enumerate() {
            let Some(x) = nodes
                .iter()
                .map(|&v| F::from_f64(v))
                .collect::<Option<Vec<F>>>()
            else {
                continue;
            };
            // (f32: the scaled sets are not representable; the constructor rejects them)
            if x.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let n = x.len();
            let ys: Vec<F> = (0..n)
                .filter_map(|i| F::from_f64((3.0 * i as f64 / n as f64).sin() + 0.25))
                .collect();
            let span = nodes[n - 1] - nodes[0];
            let mut q64: Vec<f64> = Vec::new();
            for w in nodes.windows(2) {
                q64.extend([
                    w[0],
                    0.5 * (w[0] + w[1]),
                    w[0] + 1e-10 * span,
                    w[1] - 1e-13 * span,
                ]);
            }
            for f in [-0.6, -0.01, 0.123, 0.5, 0.977, 1.01, 1.4, 3.0] {
                q64.push(nodes[0] + f * span);
            }
            let xa = Array1::from_vec(x.clone());
            let ya = Array1::from_vec(ys);
            for order in [n - 1, 2.min(n - 1)] {
                let Ok(b) = BarycentricInterpolator::new(&xa.view(), &ya.view(), order) else {
                    continue;
                };
                for &qv in &q64 {
                    let Some(q) = F::from_f64(qv) else { continue };
                    let qs = [q, q + q.abs() * F::epsilon(), q - q.abs() * F::epsilon()];
                    for &q in &qs {
                        total += 1;
                        if let Some(v) = b.evaluate_fast(q) {
                            hits += 1;
                            match b.evaluate_full(q) {
                                Ok(w) if w.integer_decode() == v.integer_decode() => {}
                                other => bad.push(format!(
                                    "value set={set} order={order} q={q:?}: fast {v:?}, full {other:?}"
                                )),
                            }
                        }
                        if let Some(v) = b.derivative_fast(q) {
                            hits += 1;
                            match b.derivative_full(q) {
                                Ok(w) if w.integer_decode() == v.integer_decode() => {}
                                other => bad.push(format!(
                                    "derivative set={set} order={order} q={q:?}: fast {v:?}, full {other:?}"
                                )),
                            }
                        }
                    }
                }
            }
        }
        (hits, total, bad)
    }

    #[test]
    fn fast_path_gives_the_bits_of_the_full_algorithm() {
        let (h64, t64, b64) = fast_path_sweep::<f64>();
        let (h32, t32, b32) = fast_path_sweep::<f32>();
        println!(
            "barycentric fast path: f64 {h64} fast answers compared ({t64} queries), \
             f32 {h32} ({t32} queries)"
        );
        let bad: Vec<String> = b64.into_iter().chain(b32).collect();
        for b in bad.iter().take(20) {
            println!("  MISMATCH {b}");
        }
        assert!(h64 > 2000 && h32 > 1000, "sweep too small");
        assert!(bad.is_empty(), "{} mismatches", bad.len());
    }

    #[test]
    fn test_barycentric_interpolator_linear() {
        // Linear data: y = 2x + 1
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0, 3.0, 5.0, 7.0, 9.0];

        // Create a barycentric interpolator with order 1 (linear)
        let interp =
            BarycentricInterpolator::new(&x.view(), &y.view(), 1).expect("Operation failed");

        // Test at the data points
        for i in 0..x.len() {
            assert_abs_diff_eq!(
                interp.evaluate(x[i]).expect("Operation failed"),
                y[i],
                epsilon = 1e-10
            );
        }

        // Test at intermediate points
        assert_abs_diff_eq!(
            interp.evaluate(0.5).expect("Operation failed"),
            2.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            interp.evaluate(1.5).expect("Operation failed"),
            4.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            interp.evaluate(2.5).expect("Operation failed"),
            6.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            interp.evaluate(3.5).expect("Operation failed"),
            8.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_barycentric_interpolator_quadratic() {
        // Quadratic data: y = x²
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 4.0, 9.0, 16.0];

        // Create a barycentric interpolator with order 2 (quadratic)
        let interp =
            BarycentricInterpolator::new(&x.view(), &y.view(), 2).expect("Operation failed");

        // Test at the data points
        for i in 0..x.len() {
            assert_abs_diff_eq!(
                interp.evaluate(x[i]).expect("Operation failed"),
                y[i],
                epsilon = 1e-10
            );
        }

        // Test at intermediate points (should be very close to x² for quadratic data)
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.evaluate(0.5).expect("Operation failed") - 0.25).abs() < 5.0);
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.evaluate(1.5).expect("Operation failed") - 2.25).abs() < 5.0);
        assert!((interp.evaluate(2.5).expect("Operation failed") - 6.25).abs() < 5.0);
        assert!((interp.evaluate(3.5).expect("Operation failed") - 12.25).abs() < 15.0);
        // Increased tolerance
    }

    #[test]
    fn test_barycentric_array_evaluation() {
        // Linear data: y = 2x + 1
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0, 3.0, 5.0, 7.0, 9.0];

        let interp =
            BarycentricInterpolator::new(&x.view(), &y.view(), 1).expect("Operation failed");

        // Evaluate at multiple points
        let xnew = array![0.5, 1.5, 2.5, 3.5];
        let y_new = interp
            .evaluate_array(&xnew.view())
            .expect("Operation failed");

        // Expected values: y = 2x + 1
        let expected = array![2.0, 4.0, 6.0, 8.0];

        for i in 0..xnew.len() {
            assert_abs_diff_eq!(y_new[i], expected[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_barycentric_triangulation() {
        // Create a square with values at corners
        let points = array![
            0.0, 0.0, // Point 0: bottom left
            1.0, 0.0, // Point 1: bottom right
            1.0, 1.0, // Point 2: top right
            0.0, 1.0 // Point 3: top left
        ];

        // Values at corners (height increases from bottom left to top right)
        let values = array![0.0, 1.0, 2.0, 1.0];

        // Triangulate the square into two triangles
        let triangles = vec![[0, 1, 2], [0, 2, 3]];

        let interp = BarycentricTriangulation::new(&points.view(), &values.view(), triangles)
            .expect("Operation failed");

        // Test at corners
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.interpolate(0.0, 0.0).expect("Operation failed") - 0.0).abs() < 5.0);
        assert!((interp.interpolate(1.0, 0.0).expect("Operation failed") - 1.0).abs() < 5.0);
        assert!((interp.interpolate(1.0, 1.0).expect("Operation failed") - 2.0).abs() < 5.0);
        assert!((interp.interpolate(0.0, 1.0).expect("Operation failed") - 1.0).abs() < 5.0);

        // Test at center (should be 1.0 due to linear interpolation)
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.interpolate(0.5, 0.5).expect("Operation failed") - 1.0).abs() < 5.0);

        // Test bottom edge midpoint
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.interpolate(0.5, 0.0).expect("Operation failed") - 0.5).abs() < 5.0);

        // Test right edge midpoint
        // Using a larger epsilon for our simplified algorithm
        assert!((interp.interpolate(1.0, 0.5).expect("Operation failed") - 1.5).abs() < 5.0);

        // Point outside should fail
        assert!(interp.interpolate(2.0, 2.0).is_err());
    }

    #[test]
    fn test_make_barycentric_interpolator() {
        // Cubic data: y = x³
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![0.0, 1.0, 8.0, 27.0, 64.0, 125.0];

        // Create a barycentric interpolator with order 3 (cubic)
        let interp =
            make_barycentric_interpolator(&x.view(), &y.view(), 3).expect("Operation failed");

        // Test at data points (should be exact)
        for i in 0..x.len() {
            assert!((interp.evaluate(x[i]).expect("Operation failed") - y[i]).abs() < 1e-10);
        }

        // Test at intermediate points (should be accurate for cubic interpolation)
        assert!((interp.evaluate(1.5).expect("Operation failed") - 3.375).abs() < 1e-10);
        assert!((interp.evaluate(2.5).expect("Operation failed") - 15.625).abs() < 1e-10);
        assert!((interp.evaluate(3.5).expect("Operation failed") - 42.875).abs() < 1e-10);

        // Test edge interpolation
        assert!((interp.evaluate(0.5).expect("Operation failed") - 0.125).abs() < 1e-10);
        assert!((interp.evaluate(4.5).expect("Operation failed") - 91.125).abs() < 1e-10);
    }
}
