//! Real roots of a polynomial given by its coefficients in a *scaled* variable.
//!
//! The polynomial `p(u) = a[0] + a[1] u + ... + a[d] u^d` is searched for real roots in a
//! closed interval `[lo, hi]`.  The method never forms a power of a knot span and never
//! compares a coefficient with an absolute tolerance, so the result is independent of the units
//! of `x` and `y`:
//!
//! 1. the real roots of `p'` in `[lo, hi]` split the interval into pieces on which `p` is
//!    monotone (recursively, down to degree 1);
//! 2. every piece whose end values have opposite signs holds exactly one root, found by
//!    bisection down to adjacent floating-point numbers; an end point where `p` is exactly
//!    zero is a root.
//!
//! A double root that is not exactly representable (the discriminant is rounded to a tiny
//! negative number) is not reported, as it is not a sign change of the computed polynomial.

use crate::traits::InterpolationFloat;

/// Horner evaluation of `a[0] + a[1] u + ...`.
pub(crate) fn horner<F: InterpolationFloat>(a: &[F], u: F) -> F {
    let mut value = F::zero();
    for &c in a.iter().rev() {
        value = value * u + c;
    }
    value
}

/// Number of leading coefficients that matter (trailing exact zeros removed).
fn trimmed_len<F: InterpolationFloat>(a: &[F]) -> usize {
    let mut len = a.len();
    while len > 0 && a[len - 1] == F::zero() {
        len -= 1;
    }
    len
}

/// Bound of the rounding error of `horner(a, u)`: a few units of `eps` times the sum of the
/// absolute values of the terms.
fn rounding_bound<F: InterpolationFloat>(a: &[F], u: F) -> F {
    let mut sum = F::zero();
    for &c in a.iter().rev() {
        sum = sum * u.abs() + c.abs();
    }
    let n = F::from_usize(a.len() + 2).unwrap_or_else(F::one);
    n * F::epsilon() * sum
}

/// Bound `B` such that every real root of `a` satisfies `|u| <= B` (Cauchy), capped to a
/// finite value.
pub(crate) fn root_bound<F: InterpolationFloat>(a: &[F]) -> F {
    let len = trimmed_len(a);
    if len < 2 {
        return F::one();
    }
    let lead = a[len - 1].abs();
    let mut ratio = F::zero();
    for &c in &a[..len - 1] {
        let r = c.abs() / lead;
        if r > ratio {
            ratio = r;
        }
    }
    let bound = F::one() + ratio;
    let cap = F::max_value() / (F::one() + F::one() + F::one() + F::one());
    if bound.is_finite() && bound < cap {
        bound
    } else {
        cap
    }
}

/// Bisection for a sign change of `a` on `[lo, hi]`, `p(lo)` and `p(hi)` of opposite signs.
fn bisect<F: InterpolationFloat>(a: &[F], mut lo: F, mut hi: F, mut f_lo: F) -> F {
    let two = F::one() + F::one();
    // 2100 halvings reach adjacent doubles from a width of 1e308 down to the subnormals
    for _ in 0..2200 {
        let mid = lo / two + hi / two;
        if mid <= lo || mid >= hi {
            break;
        }
        let f_mid = horner(a, mid);
        if f_mid == F::zero() {
            return mid;
        }
        if (f_mid < F::zero()) == (f_lo < F::zero()) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    // the endpoint with the smaller residual
    if horner(a, lo).abs() <= horner(a, hi).abs() {
        lo
    } else {
        hi
    }
}

/// All real roots of `a` in `[lo, hi]` in increasing order (`lo <= hi`, both finite).
///
/// The zero polynomial and non-zero constants have no isolated roots: an empty vector is
/// returned (the caller decides what an identically zero polynomial means).
pub(crate) fn real_roots_in<F: InterpolationFloat>(a: &[F], lo: F, hi: F) -> Vec<F> {
    let len = trimmed_len(a);
    // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if len < 2 || !(lo <= hi) {
        return Vec::new();
    }
    if len == 2 {
        // a0 + a1 u
        let root = -a[0] / a[1];
        return if root >= lo && root <= hi {
            vec![root]
        } else {
            Vec::new()
        };
    }
    // critical points: roots of the derivative
    let mut derivative = Vec::with_capacity(len - 1);
    for (j, &c) in a.iter().enumerate().take(len).skip(1) {
        let factor = F::from_usize(j).unwrap_or_else(F::one);
        derivative.push(c * factor);
    }
    let critical = real_roots_in(&derivative, lo, hi);
    let mut nodes = Vec::with_capacity(critical.len() + 2);
    nodes.push(lo);
    for c in critical {
        if c > *nodes.last().unwrap_or(&lo) && c < hi {
            nodes.push(c);
        }
    }
    if hi > lo {
        nodes.push(hi);
    }

    let mut roots: Vec<F> = Vec::new();
    // A value that does not exceed the rounding error of the evaluation is a zero of the
    // computed polynomial: a root sitting on an end point (typical for a spline through the
    // target value) is then not lost to the sign of a 1e-16 residual.
    let values: Vec<F> = nodes
        .iter()
        .map(|&u| {
            let v = horner(a, u);
            if v.abs() <= rounding_bound(a, u) {
                F::zero()
            } else {
                v
            }
        })
        .collect();
    for w in 0..nodes.len() {
        if values[w] == F::zero() {
            roots.push(nodes[w]);
            continue;
        }
        if w + 1 < nodes.len() {
            let next = values[w + 1];
            if next != F::zero() && (next < F::zero()) != (values[w] < F::zero()) {
                roots.push(bisect(a, nodes[w], nodes[w + 1], values[w]));
            }
        }
    }
    roots
}

/// Real roots of `a` in `[lo, hi]` where either end may be unbounded (`None`): the open end is
/// replaced by a bound that contains every real root of the polynomial.
pub(crate) fn real_roots_between<F: InterpolationFloat>(
    a: &[F],
    lo: Option<F>,
    hi: Option<F>,
) -> Vec<F> {
    let bound = root_bound(a);
    let lo = lo.map_or(-bound, |l| l.max(-bound));
    let hi = hi.map_or(bound, |h| h.min(bound));
    real_roots_in(a, lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_simple_roots_are_found_in_order() {
        // (u - 0.1)(u - 0.5)(u - 0.9) = -0.045 + 0.59 u - 1.5 u^2 + u^3
        let a = [-0.045_f64, 0.59, -1.5, 1.0];
        let r = real_roots_in(&a, 0.0, 1.0);
        assert_eq!(r.len(), 3, "{r:?}");
        for (got, want) in r.iter().zip([0.1, 0.5, 0.9]) {
            assert!((got - want).abs() < 1e-14, "{got} vs {want}");
        }
    }

    #[test]
    fn roots_on_the_end_points_and_exact_double_roots_are_kept() {
        // u (u - 1) = -u + u^2: both end points
        let r = real_roots_in(&[0.0_f64, -1.0, 1.0], 0.0, 1.0);
        assert_eq!(r, vec![0.0, 1.0]);
        // (u - 0.5)^2 = 0.25 - u + u^2 is exactly zero at its vertex
        let r = real_roots_in(&[0.25_f64, -1.0, 1.0], 0.0, 1.0);
        assert_eq!(r, vec![0.5]);
        // no root: u^2 + 1
        assert!(real_roots_in(&[1.0_f64, 0.0, 1.0], -10.0, 10.0).is_empty());
    }

    #[test]
    fn constants_and_the_zero_polynomial_have_no_isolated_root() {
        assert!(real_roots_in(&[3.0_f64], 0.0, 1.0).is_empty());
        assert!(real_roots_in(&[0.0_f64, 0.0, 0.0], 0.0, 1.0).is_empty());
    }

    #[test]
    fn roots_are_independent_of_the_scale_of_the_coefficients() {
        for scale in [1e-300_f64, 1e-12, 1.0, 1e12, 1e300] {
            let a = [-0.045 * scale, 0.59 * scale, -1.5 * scale, scale];
            assert_eq!(real_roots_in(&a, 0.0, 1.0).len(), 3, "scale {scale:e}");
        }
    }

    #[test]
    fn unbounded_search_finds_every_real_root() {
        // (u + 3)(u - 7) = -21 - 4 u + u^2
        let r = real_roots_between(&[-21.0_f64, -4.0, 1.0], None, None);
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(
            (r[0] + 3.0).abs() < 1e-13 && (r[1] - 7.0).abs() < 1e-13,
            "{r:?}"
        );
        // only above 0
        let r = real_roots_between(&[-21.0_f64, -4.0, 1.0], Some(0.0), None);
        assert_eq!(r.len(), 1);
    }
}
