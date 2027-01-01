//! Numerical building blocks shared by the distributions of this module.
//!
//! * log-gamma and the quantities derived from it, in one place instead of a
//!   private approximation per distribution;
//! * saddle-point forms of the Poisson, gamma and beta densities, which stay
//!   accurate for large parameters where a plain sum of log-gammas cancels
//!   (C. Loader, "Fast and Accurate Computation of Binomial Probabilities", 2000);
//! * the incomplete beta function with both `x` and `1 - x` as input;
//! * adaptive quadrature of `w(s) exp(g(s))` for an exponent `g` with one peak.

use super::normal_tail::{GL_NODES, GL_WEIGHTS};
use scirs2_core::numeric::{Float, NumCast};
use std::f64::consts::PI;

/// `ln(sqrt(2 pi))`
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// `ln |Gamma(x)|`
pub(crate) fn ln_gamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// [`ln_gamma`] for the generic float types; `NaN` if `x` has no `f64` value.
pub(crate) fn ln_gamma_generic<F: Float>(x: F) -> F {
    <f64 as NumCast>::from(x)
        .and_then(|value| F::from(ln_gamma(value)))
        .unwrap_or_else(F::nan)
}

/// Remainder of Stirling's formula, `ln Gamma(a + 1) - ln(sqrt(2 pi a) (a / e)^a)`, for `a > 0`.
pub(crate) fn stirling_remainder(a: f64) -> f64 {
    if a < 1.0 {
        return ln_gamma(a + 1.0) - (a + 0.5) * a.ln() + a - LN_SQRT_2PI;
    }
    // Shifting the argument up costs one small, well conditioned term per step; the
    // asymptotic series (DLMF 5.11.1) is exact to double precision from 15 on.
    let mut shifted = a;
    let mut correction = 0.0;
    while shifted < 15.0 {
        correction += (shifted + 0.5) * (1.0 / shifted).ln_1p() - 1.0;
        shifted += 1.0;
    }
    let r = 1.0 / shifted;
    let r2 = r * r;
    let series = r
        * (1.0 / 12.0
            - r2 * (1.0 / 360.0
                - r2 * (1.0 / 1260.0
                    - r2 * (1.0 / 1680.0 - r2 * (1.0 / 1188.0 - r2 * 691.0 / 360_360.0)))));
    correction + series
}

/// Deviance term `a ln(a / m) + m - a >= 0`, without cancellation for `a` close to `m`.
pub(crate) fn deviance(a: f64, m: f64) -> f64 {
    if a == 0.0 {
        return m;
    }
    if m == 0.0 {
        return f64::INFINITY;
    }
    let diff = a - m;
    let sum = a + m;
    if diff.abs() < 0.1 * sum {
        // a/m = (1+v)/(1-v), so ln(a/m) = 2 (v + v^3/3 + v^5/5 + ...)
        let v = diff / sum;
        let v2 = v * v;
        let mut total = diff * v;
        let mut power = 2.0 * a * v;
        let mut odd = 1.0;
        loop {
            power *= v2;
            odd += 2.0;
            let next = total + power / odd;
            if next == total || !next.is_finite() {
                return next;
            }
            total = next;
        }
    }
    a * (a / m).ln() - diff
}

/// `ln(y^a e^{-y} / Gamma(a + 1))` for real `a >= 0`, `y >= 0`: the Poisson log-mass at `a`
/// for the mean `y`, and up to the factor `a / y` the log-density of a gamma variable.
pub(crate) fn ln_poisson_kernel(a: f64, y: f64) -> f64 {
    if a == 0.0 {
        return -y;
    }
    if y == 0.0 || y == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    -stirling_remainder(a) - deviance(a, y) - 0.5 * (2.0 * PI * a).ln()
}

/// `ln(Gamma(a + b) / Gamma(a))` for `a > 0`, `b >= 0`, accurate for `a >> b`.
pub(crate) fn ln_gamma_ratio(a: f64, b: f64) -> f64 {
    if a < 10.0 {
        return ln_gamma(a + b) - ln_gamma(a);
    }
    (a - 0.5) * (b / a).ln_1p() + b * (a + b).ln() - b + stirling_remainder(a + b)
        - stirling_remainder(a)
}

/// `x^a y^b / B(a, b)` with `y = 1 - x` given separately.
fn beta_kernel(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let n = a + b;
    let ln_shape = stirling_remainder(n)
        - stirling_remainder(a)
        - stirling_remainder(b)
        - deviance(a, n * x)
        - deviance(b, n * y);
    // sqrt(ab / (2 pi n)), written so that no product leaves the range
    (a / n * b / (2.0 * PI)).sqrt() * ln_shape.exp()
}

/// The regularized incomplete beta function by the even part of the continued fraction
/// DLMF 8.17.22; for `x` below the mean `a / (a + b)`.
fn beta_fraction(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let n = a + b;
    // Partial numerators c_{2m} and -c_{2m+1} (x included) of DLMF 8.17.22 ...
    let even = |m: f64| m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
    let odd = |m: f64| (a + m) * (n + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
    // ... and 1 - odd(m), from whichever of x and 1 - x is small
    let one_minus_odd = |m: f64| {
        if x <= 0.5 {
            1.0 - odd(m)
        } else {
            (a * (2.0 * m + 1.0 - b) + m * (3.0 * m + 2.0 - b) + (a + m) * (n + m) * y)
                / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        }
    };

    const TINY: f64 = 1e-300;
    let guard = |value: f64| if value.abs() < TINY { TINY } else { value };

    // Lentz's algorithm for b_0 + a_1/(b_1 + a_2/(b_2 + ...))
    let mut value = guard(one_minus_odd(0.0));
    let mut c = value;
    let mut d = 0.0;
    for step in 1..100_000 {
        let m = step as f64;
        let numerator = odd(m - 1.0) * even(m);
        let denominator = one_minus_odd(m) + even(m);
        d = 1.0 / guard(denominator + numerator * d);
        c = guard(denominator + numerator / c);
        let factor = c * d;
        value *= factor;
        if (factor - 1.0).abs() <= 2.0 * f64::EPSILON {
            break;
        }
    }
    beta_kernel(a, b, x, y) / (a * value)
}

/// The regularized incomplete beta functions `(I_x(a, b), I_{1-x}(b, a))`, given `x` and
/// `y = 1 - x`; the smaller one has full relative accuracy.
pub(crate) fn inc_beta(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if y <= 0.0 {
        return (1.0, 0.0);
    }
    if x <= a / (a + b) {
        let lower = beta_fraction(a, b, x, y).min(1.0);
        (lower, 1.0 - lower)
    } else {
        let upper = beta_fraction(b, a, y, x).min(1.0);
        (1.0 - upper, upper)
    }
}

/// The value `exp(ln_scale) * value` of an integral that may under- or overflow by itself.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaledIntegral {
    pub(crate) ln_scale: f64,
    pub(crate) value: f64,
}

impl ScaledIntegral {
    pub(crate) fn ln(self) -> f64 {
        self.ln_scale + self.value.ln()
    }

    /// `self / other`
    pub(crate) fn ratio(self, other: Self) -> f64 {
        (self.ln_scale - other.ln_scale).exp() * (self.value / other.value)
    }
}

/// Exponents this far below the peak do not contribute in double precision.
const NEGLIGIBLE: f64 = -50.0;

/// `integral_lo^hi weight(s) exp(exponent(s)) ds` for an exponent that rises up to `peak` and
/// falls after it; `peak` may lie outside `[lo, hi]`, and the bounds may be infinite.
pub(crate) fn integrate_peaked<G, W>(
    exponent: G,
    weight: W,
    lo: f64,
    hi: f64,
    peak: f64,
) -> ScaledIntegral
where
    G: Fn(f64) -> f64,
    W: Fn(f64) -> f64,
{
    let top = peak.max(lo).min(hi);
    let ln_scale = exponent(top);
    if !(lo < hi) || !ln_scale.is_finite() {
        return ScaledIntegral {
            ln_scale: 0.0,
            value: 0.0,
        };
    }
    // `side` is -1 or 1; distances from the peak are used so that narrow sides stay exact
    let mut value = 0.0;
    for (side, length) in [(-1.0, top - lo), (1.0, hi - top)] {
        if length > 0.0 {
            let drop = |r: f64| exponent(top + side * r) - ln_scale;
            let reach = effective_length(&drop, length);
            value += adaptive(&|r: f64| weight(top + side * r) * drop(r).exp(), reach);
        }
    }
    ScaledIntegral { ln_scale, value }
}

/// The part of `[0, length]` in which the falling function `drop` is not negligible
fn effective_length(drop: &dyn Fn(f64) -> f64, length: f64) -> f64 {
    if length.is_finite() && drop(length) >= NEGLIGIBLE {
        return length;
    }
    let mut outside = if length.is_finite() { length } else { 1.0 };
    let mut inside = 0.0;
    while drop(outside) >= NEGLIGIBLE {
        inside = outside;
        outside *= 2.0;
        if outside.is_infinite() {
            return inside;
        }
    }
    // The end only has to be right to a few percent, on a logarithmic scale if it is far below
    for _ in 0..1100 {
        if outside - inside <= 0.05 * outside {
            break;
        }
        let middle = 0.5 * (inside + outside);
        if drop(middle) >= NEGLIGIBLE {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    outside
}

/// 20-point Gauss-Legendre values of the integrals of `f` and `|f|` over `[a, b]`
fn gauss_legendre(f: &dyn Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let half = 0.5 * (b - a);
    let centre = a + half;
    let (mut sum, mut sum_abs) = (0.0, 0.0);
    for (node, weight) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
        let (left, right) = (f(centre - half * node), f(centre + half * node));
        sum += weight * (left + right);
        sum_abs += weight * (left.abs() + right.abs());
    }
    (half * sum, half * sum_abs)
}

/// Far more than a smooth function needs; rounding errors of the integrand must not be resolved
const MAX_BISECTIONS: u32 = 400;

/// `integral_0^length f` by bisection until halving an interval no longer changes its value
///
/// The variation near 0 may be confined to a length of order 1, which the rule would not notice
/// on a much longer interval. The initial intervals therefore grow geometrically from there.
fn adaptive(f: &dyn Fn(f64) -> f64, length: f64) -> f64 {
    let mut scale = 0.0_f64;
    let mut total = 0.0;
    let mut pending = Vec::new();
    let mut end = length;
    while end > 0.0 {
        let start = if end > 2.0 { 0.5 * end } else { 0.0 };
        let (value, magnitude) = gauss_legendre(f, start, end);
        scale += magnitude;
        pending.push((start, end, value, 0_u32));
        end = start;
    }
    let mut steps = 0;
    while let Some((a, b, coarse, depth)) = pending.pop() {
        steps += 1;
        let middle = 0.5 * (a + b);
        let (left, left_abs) = gauss_legendre(f, a, middle);
        let (right, right_abs) = gauss_legendre(f, middle, b);
        // A coarse rule can miss a peak, so the scale may grow
        scale = scale.max(left_abs + right_abs);
        let fine = left + right;
        // For a smooth function, halving divides the error of the rule by about 2^40, so that
        // `fine` is exact to rounding long before the two values agree to rounding
        if (fine - coarse).abs() <= 1e-12 * scale || depth >= 60 || steps > MAX_BISECTIONS {
            total += fine;
        } else {
            pending.push((middle, b, right, depth + 1));
            pending.push((a, middle, left, depth + 1));
        }
    }
    total
}

/// Terms of a discrete entropy that are added one by one on either side of the mode
const DIRECT_TERMS: usize = 20_000;

/// Entropy `-sum p(k) ln p(k)` over the integers `0..=last` of a unimodal distribution.
///
/// `ln_pmf` must also make sense between the integers: where the distribution is so wide that
/// many terms are left, each of them is the integral over the unit interval around it to within
/// rounding, and the integral over all of them replaces the sum. The result then has a relative
/// accuracy of about 1e-11, because the distance from the mode is rounded in `k`.
pub(crate) fn discrete_entropy<G: Fn(f64) -> f64>(ln_pmf: G, mode: f64, last: f64) -> f64 {
    let mode = mode.max(0.0).min(last);
    let mut sum = 0.0;
    // Adds up to `count` terms; returns where to go on, if there are terms left that matter
    let mut add = |start: f64, direction: f64, count: usize| -> Option<f64> {
        let mut k = start;
        for _ in 0..count {
            if !(k >= 0.0 && k <= last) {
                return None;
            }
            let ln_p = ln_pmf(k);
            if ln_p > f64::NEG_INFINITY {
                let term = -ln_p * ln_p.exp();
                sum += term;
                if ln_p < -1.0 && term <= 1e-18 * sum {
                    return None;
                }
            } else {
                return None;
            }
            k += direction;
        }
        (k >= 0.0 && k <= last).then_some(k)
    };
    let above = add(mode, 1.0, DIRECT_TERMS);
    let below = add(mode - 1.0, -1.0, DIRECT_TERMS);
    // The mass function can be steep at 0, so its first terms are not left to the integral
    if let Some(k) = below {
        add(0.0, 1.0, DIRECT_TERMS.min(k as usize + 1));
    }

    let integral = |from: f64, to: f64| {
        let part = integrate_peaked(&ln_pmf, |k| -ln_pmf(k), from, to, mode);
        part.ln_scale.exp() * part.value
    };
    if let Some(k) = above {
        sum += integral(k - 0.5, last);
    }
    if let Some(k) = below {
        sum += integral(DIRECT_TERMS as f64 - 0.5, k + 0.5);
    }
    sum
}

/// `exp(x) E1(x)` with the exponential integral E1, for x > 0
pub(crate) fn scaled_exp_integral(x: f64) -> f64 {
    if x < 1.0 {
        // DLMF 6.6.2
        const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
        let (mut power, mut sum) = (1.0, -EULER_GAMMA - x.ln());
        for k in 1..40 {
            let k = k as f64;
            power *= -x / k;
            sum -= power / k;
        }
        return sum * x.exp();
    }
    // Continued fraction (DLMF 6.9.1, contracted) from the back; its error falls like
    // exp(-4 sqrt(n x))
    let mut tail = 0.0;
    for n in (1..=120).rev() {
        let n = n as f64;
        tail = n * n / (x + 2.0 * n + 1.0 - tail);
    }
    1.0 / (x + 1.0 - tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) {
        assert!(
            ((got - want) / want).abs() <= tol,
            "got {got:e}, want {want:e}"
        );
    }

    // All reference values: mpmath with 40 digits at the f64 arguments.

    #[test]
    fn stirling_remainder_matches_mpmath() {
        for (a, want) in [
            (0.01, 1.4340079537031842),
            (0.5, 0.15342640972002735),
            (1.0, 0.081061466795327258),
            (3.7, 0.022468770580143146),
            (14.0, 0.0059513701127588477),
            (100.0, 0.00083333055563491468),
            (1e9, 8.3333333333333333e-11),
        ] {
            assert!((stirling_remainder(a) - want).abs() < 2e-15, "a = {a}");
        }
    }

    #[test]
    fn deviance_does_not_cancel() {
        close(deviance(100.0, 100.001), 4.9999666669644127e-9, 1e-11);
        close(deviance(5.0, 5.5), 0.0234491009783757, 1e-14);
        close(deviance(3.0, 300.0), 283.18448944203573, 1e-14);
        close(deviance(1e9, 1.00003e9), 0.44999100020249514, 1e-14);
        assert_eq!(deviance(0.0, 2.5), 2.5);
        assert_eq!(deviance(2.0, 0.0), f64::INFINITY);
    }

    #[test]
    fn ln_gamma_ratio_matches_mpmath() {
        close(ln_gamma_ratio(0.3, 0.7), -1.0957979948180755, 1e-14);
        close(ln_gamma_ratio(50.0, 0.5), 1.9535115443757412, 1e-14);
        close(ln_gamma_ratio(5e9, 0.5), 11.166351874665256, 1e-14);
        close(ln_gamma_ratio(1e6, 3e5), 4185726.5800148691, 1e-14);
    }

    #[test]
    fn inc_beta_matches_mpmath() {
        for (a, b, x, lower, upper) in [
            (0.5, 0.5, 1e-16, 6.3661977236758135e-9, 0.99999999363380228),
            (2.5, 0.5, 0.2, 0.0065662718275630071, 0.99343372817243699),
            (0.005, 0.5, 0.001, 0.95941943322199561, 0.040580566778004385),
            (50.0, 60.0, 0.45, 0.46423529143060363, 0.53576470856939637),
            (0.5, 200.0, 0.001, 0.47275589297476465, 0.52724410702523535),
            (
                300.0,
                4.0,
                0.999,
                0.99972865183662988,
                0.00027134816337011812,
            ),
            (0.5, 0.005, 0.9, 0.017981312655692408, 0.98201868734430759),
        ] {
            let (p, q) = inc_beta(a, b, x, 1.0 - x);
            close(p, lower, 5e-13);
            close(q, upper, 5e-13);
        }
        assert_eq!(inc_beta(2.0, 3.0, 0.0, 1.0), (0.0, 1.0));
        assert_eq!(inc_beta(2.0, 3.0, 1.0, 0.0), (1.0, 0.0));
    }

    #[test]
    fn integrate_peaked_handles_infinite_and_narrow_ranges() {
        let root_2pi = (2.0 * PI).sqrt();
        let normal = |s: f64| -0.5 * s * s;
        let whole = integrate_peaked(normal, |_| 1.0, f64::NEG_INFINITY, f64::INFINITY, 0.0);
        close(whole.ln().exp(), root_2pi, 1e-14);
        let second = integrate_peaked(normal, |s| s * s, f64::NEG_INFINITY, f64::INFINITY, 0.0);
        close(second.ratio(whole), 1.0, 1e-14);
        // The tail from 40 on underflows, its logarithm does not (mpmath)
        let tail = integrate_peaked(normal, |_| 1.0, 40.0, f64::INFINITY, 0.0);
        close(tail.ln(), -803.68950348054912, 1e-15);
        let narrow = integrate_peaked(normal, |_| 1.0, 1.0, 1.0 + 1e-9, 0.0);
        close(
            narrow.ln().exp(),
            ((1.0 + 1e-9) - 1.0) * (-0.5_f64).exp(),
            1e-9,
        );
        let empty = integrate_peaked(normal, |_| 1.0, 1.0, 1.0, 0.0);
        assert_eq!(empty.value, 0.0);
    }

    /// References: mpmath
    #[test]
    fn scaled_exp_integral_references() {
        for (x, want) in [
            (1e-10, 22.448635267383787),
            (0.3, 1.2225356050805856),
            (0.999, 0.59675131336868582),
            (1.0, 0.59634736232319407),
            (2.0, 0.36132861688822258),
            (15.0, 0.062720279107409242),
            (1000000.0, 9.9999900000199999e-7),
        ] {
            close(scaled_exp_integral(x), want, 1e-14);
        }
    }
}
