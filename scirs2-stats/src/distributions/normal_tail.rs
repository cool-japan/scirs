//! Standard-normal tail kernels of the truncated normal distribution.
//!
//! * Double-double helpers ([`two_sum`], [`two_prod`], [`exp_neg_dd`]) used to
//!   carry exponents such as `x^2 / 2` with their rounding error, so a tail
//!   value `exp(-E)` keeps full relative accuracy even when `E ~ 700`.
//! * the Mills ratio `R(t) = (1 - Phi(t)) / phi(t)` comes from
//!   `scirs2_core::numeric::erf::mills_ratio`.
//! * [`TruncStdNormal`] — the standard normal truncated to `[alpha, beta]`,
//!   with every mass held relative to the density at a reference point
//!   (`alpha` when the interval lies in a tail, 0 when it straddles 0), so
//!   intervals such as (38, 39) — whose mass `~1e-316` underflows as a
//!   plain difference — or of width 1e-10 keep full relative accuracy in
//!   `pdf`, `cdf`, `sf` and both quantiles.

use scirs2_core::numeric::erf::{mills_ratio, norm_isf, norm_pdf, norm_ppf, norm_sf};
use std::f64::consts::FRAC_1_SQRT_2;

/// `sqrt(pi / 2)`.
const SQRT_PI_2: f64 = 1.253_314_137_315_500_3;
/// `1 / sqrt(2 pi)`.
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Error-free sum: `a + b = s + e` exactly.
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Error-free product: `a * b = p + e` exactly (FMA).
#[inline]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, libm::fma(a, b, -p))
}

/// `exp(-(hi + lo))` for a double-double exponent with `|lo| << 1`.
#[inline]
pub(crate) fn exp_neg_dd(hi: f64, lo: f64) -> f64 {
    if hi.is_infinite() {
        return if hi > 0.0 { 0.0 } else { f64::INFINITY };
    }
    libm::exp(-hi) * (1.0 - lo)
}

/// 20-point Gauss–Legendre nodes on (0, 1) (positive half) and weights.
pub(super) const GL_NODES: [f64; 10] = [
    0.993_128_599_185_094_9,
    0.963_971_927_277_913_8,
    0.912_234_428_251_326,
    0.839_116_971_822_218_8,
    0.746_331_906_460_150_8,
    0.636_053_680_726_515,
    0.510_867_001_950_827_1,
    0.373_706_088_715_419_55,
    0.227_785_851_141_645_07,
    0.076_526_521_133_497_34,
];
pub(super) const GL_WEIGHTS: [f64; 10] = [
    0.017_614_007_139_152_118,
    0.040_601_429_800_386_94,
    0.062_672_048_334_109_07,
    0.083_276_741_576_704_75,
    0.101_930_119_817_240_44,
    0.118_194_531_961_518_41,
    0.131_688_638_449_176_64,
    0.142_096_109_318_382_04,
    0.149_172_986_472_603_74,
    0.152_753_387_130_725_84,
];

/// `integral_0^w exp(-t s - s^2 / 2) ds` for `t >= 0` and a width where the
/// integrand decays by at most a factor ~2 (20-point Gauss–Legendre: the
/// integrand is entire and nearly linear there, error far below 1e-17).
fn narrow_integral(t: f64, w: f64) -> f64 {
    let half = 0.5 * w;
    let mut sum = 0.0;
    for (node, weight) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
        for s in [half * (1.0 - node), half * (1.0 + node)] {
            sum += weight * libm::exp(-s * (t + 0.5 * s));
        }
    }
    half * sum
}

/// Which formulation the interval uses.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Placement {
    /// `0 <= alpha < beta` in the working frame: masses relative to
    /// `phi(alpha)`.
    Tail,
    /// `alpha < 0 < beta`: masses relative to `phi(0)`.
    Straddle,
}

/// A point of the working frame: the standardized value and its distances
/// to the two bounds, each computed as accurately as the caller can.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Point {
    /// Standardized value `t`.
    pub(crate) t: f64,
    /// `t - alpha` (`inf` for an infinite lower bound).
    pub(crate) d_lo: f64,
    /// `beta - t` (`inf` for an infinite upper bound).
    pub(crate) d_hi: f64,
    /// Low-order part of `t` (`t + t_err` is the value to double-double
    /// accuracy); 0 when `t` is exact.
    pub(crate) t_err: f64,
    /// Low-order part of `d_lo`.
    pub(crate) d_lo_err: f64,
}

impl Point {
    /// A point whose coordinates are exact doubles.
    pub(crate) fn new(t: f64, d_lo: f64, d_hi: f64) -> Self {
        Self {
            t,
            d_lo,
            d_hi,
            t_err: 0.0,
            d_lo_err: 0.0,
        }
    }
}

/// `(s + e) / divisor` as a double-double `(hi, lo)`.
pub(crate) fn div_dd(s: f64, e: f64, divisor: f64) -> (f64, f64) {
    let hi = s / divisor;
    if !hi.is_finite() {
        return (hi, 0.0);
    }
    let remainder = libm::fma(-hi, divisor, s) + e;
    (hi, remainder / divisor)
}

/// Standard normal truncated to `[alpha, beta]`.
///
/// Intervals with `beta <= 0` are handled by reflection (`t -> -t`), so the
/// working frame always has `alpha >= 0` (a tail interval) or
/// `alpha < 0 < beta` (straddling).  All masses are scaled by the density at
/// the reference point (`alpha`, resp. 0), exponents are carried in
/// double-double, narrow sub-intervals (where `Phi(t2) - Phi(t1)` would
/// cancel) are integrated directly, and the straddling case uses `erf`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TruncStdNormal {
    /// Lower bound in the working frame.
    a: f64,
    /// Low-order part of `a` (the rounding of the standardized bound).
    a_err: f64,
    /// Upper bound in the working frame.
    b: f64,
    /// `b - a`, computed by the caller from the original bounds.
    width: f64,
    mirrored: bool,
    placement: Placement,
    /// Scaled mass of `[a, b]`.
    total: f64,
}

impl TruncStdNormal {
    /// `alpha < beta` standardized bounds with the low-order parts of their
    /// rounding (`alpha_err`, `beta_err`; 0 if exact) and
    /// `width = beta - alpha` computed as accurately as possible (e.g.
    /// `(upper - lower) / sigma`). Returns `None` when the scaled mass is zero
    /// or not finite.
    pub(crate) fn new(
        alpha: f64,
        alpha_err: f64,
        beta: f64,
        beta_err: f64,
        width: f64,
    ) -> Option<Self> {
        if alpha.is_nan() || beta.is_nan() || width.is_nan() || alpha >= beta || width <= 0.0 {
            return None;
        }
        let mirrored = beta <= 0.0;
        let (a, b, a_err) = if mirrored {
            (-beta, -alpha, -beta_err)
        } else {
            (alpha, beta, alpha_err)
        };
        let a_err = if a.is_finite() { a_err } else { 0.0 };
        let placement = if a >= 0.0 {
            Placement::Tail
        } else {
            Placement::Straddle
        };
        let mut kernel = Self {
            a,
            a_err,
            b,
            width,
            mirrored,
            placement,
            total: 1.0,
        };
        let total = kernel.mass_hi(kernel.lower_point());
        if !(total > 0.0) || !total.is_finite() {
            return None;
        }
        kernel.total = total;
        Some(kernel)
    }

    /// Whether the working frame is the reflection of the caller's.
    pub(crate) fn mirrored(&self) -> bool {
        self.mirrored
    }

    /// Scaled mass of the whole interval.
    pub(crate) fn total(&self) -> f64 {
        self.total
    }

    /// Exponent `E(t)` with `phi(t) = phi(reference) exp(-E)`, double-double.
    fn exponent(&self, point: Point) -> (f64, f64) {
        match self.placement {
            Placement::Tail => {
                // E = d (2a + d) / 2 with d = t - a; first-order terms
                // for the low parts of d and a.
                let d = point.d_lo;
                if d.is_infinite() {
                    return (f64::INFINITY, 0.0);
                }
                let (sum, sum_err) = two_sum(2.0 * self.a, d);
                let (prod, prod_err) = two_prod(d, sum);
                let lo =
                    prod_err + d * sum_err + 2.0 * (point.d_lo_err * (self.a + d) + d * self.a_err);
                let (hi, lo) = two_sum(prod, lo);
                (0.5 * hi, 0.5 * lo)
            }
            Placement::Straddle => {
                let t = point.t;
                if t.is_infinite() {
                    return (f64::INFINITY, 0.0);
                }
                let (hi, lo) = two_prod(t, t);
                (0.5 * hi, 0.5 * lo + t * point.t_err)
            }
        }
    }

    /// Scaled density `phi(t) / phi(reference)`.
    pub(crate) fn density(&self, point: Point) -> f64 {
        let (hi, lo) = self.exponent(point);
        exp_neg_dd(hi, lo)
    }

    /// Logarithm of the scaled density.
    pub(crate) fn ln_density(&self, point: Point) -> f64 {
        let (hi, lo) = self.exponent(point);
        -(hi + lo)
    }

    /// Scaled mass between two points `p1.t < p2.t` of width `w`.
    fn mass_between(&self, p1: Point, p2: Point, w: f64) -> f64 {
        if w <= 0.0 {
            return 0.0;
        }
        if self.placement == Placement::Straddle {
            if p1.t <= 0.0 && p2.t >= 0.0 {
                // sqrt(2 pi) (Phi(t2) - Phi(t1)) = sqrt(pi/2) (erf + erf),
                // a sum of two non-negative terms.
                let right = libm::erf(p2.t * FRAC_1_SQRT_2);
                let left = libm::erf(-p1.t * FRAC_1_SQRT_2);
                return SQRT_PI_2 * (right + left);
            }
            if p2.t <= 0.0 {
                // Reflect: the exponent t^2 / 2 is symmetric.
                let q1 = Point {
                    t: -p2.t,
                    d_lo: p2.d_hi,
                    d_hi: p2.d_lo,
                    t_err: -p2.t_err,
                    d_lo_err: 0.0,
                };
                let q2 = Point {
                    t: -p1.t,
                    d_lo: p1.d_hi,
                    d_hi: p1.d_lo,
                    t_err: -p1.t_err,
                    d_lo_err: 0.0,
                };
                return self.mass_between(q1, q2, w);
            }
        }
        // 0 <= t1 < t2: difference of scaled upper tails, or a direct
        // integral where that difference would cancel.
        let e1 = self.exponent(p1);
        let decay1 = exp_neg_dd(e1.0, e1.1);
        if decay1 == 0.0 {
            return 0.0;
        }
        let s1 = mills_ratio(p1.t) * decay1;
        let s2 = if p2.t.is_infinite() {
            0.0
        } else {
            let e2 = self.exponent(p2);
            mills_ratio(p2.t) * exp_neg_dd(e2.0, e2.1)
        };
        if s2 <= 0.5 * s1 {
            s1 - s2
        } else {
            decay1 * narrow_integral(p1.t, w)
        }
    }

    fn lower_point(&self) -> Point {
        Point {
            t: self.a,
            d_lo: 0.0,
            d_hi: self.width,
            t_err: self.a_err,
            d_lo_err: 0.0,
        }
    }

    fn upper_point(&self) -> Point {
        Point::new(self.b, self.width, 0.0)
    }

    /// Scaled mass of `[a, t]`.
    pub(crate) fn mass_lo(&self, point: Point) -> f64 {
        self.mass_between(self.lower_point(), point, point.d_lo)
    }

    /// Scaled mass of `[t, b]`.
    pub(crate) fn mass_hi(&self, point: Point) -> f64 {
        self.mass_between(point, self.upper_point(), point.d_hi)
    }

    /// Working-frame point for an iterate `t` of the quantile solver.
    fn point_at(&self, t: f64) -> Point {
        let d_lo = if self.a.is_finite() {
            t - self.a
        } else {
            f64::INFINITY
        };
        let d_hi = if self.b.is_infinite() {
            f64::INFINITY
        } else if self.a.is_finite() {
            // Keeps a + d_lo + d_hi = a + width, the interval the masses use.
            self.width - d_lo
        } else {
            self.b - t
        };
        Point::new(t, d_lo, d_hi.max(0.0))
    }

    /// Starting value for the quantile solver.
    fn initial_guess(&self, target: f64, upper: bool) -> f64 {
        match self.placement {
            Placement::Tail => {
                // S(t) = R(t) exp(-E(t)) = s with R(t) ~ R(a):
                // t = sqrt(a^2 + 2 ln(R(a) / s)); refined once with R(t).
                let r_a = mills_ratio(self.a);
                let s = if upper {
                    let top = self.upper_point();
                    let s_b = if self.b.is_infinite() {
                        0.0
                    } else {
                        mills_ratio(self.b) * self.density(top)
                    };
                    s_b + target
                } else {
                    r_a - target
                };
                if !(s > 0.0) {
                    return f64::NAN;
                }
                let mut t = (self.a * self.a + 2.0 * (r_a / s).ln().max(0.0)).sqrt();
                let r_t = mills_ratio(t);
                if r_t > 0.0 {
                    t = (self.a * self.a + 2.0 * (r_t / s).ln().max(0.0)).sqrt();
                }
                // The scaled density is at most 1 on [a, b] and at least its
                // value at b, so the root is at least a + target (lower
                // solve) or b - target / density(b) (upper solve); for small
                // targets that linear bound is the far better start.
                let linear = if upper {
                    let density_b = self.density(self.upper_point());
                    if self.b.is_finite() && density_b > 0.0 {
                        self.b - target / density_b
                    } else {
                        f64::NAN
                    }
                } else {
                    self.a + target
                };
                if linear > self.a && (linear < t || !(t > self.a)) {
                    linear
                } else {
                    t
                }
            }
            Placement::Straddle => {
                // Unscaled probabilities are representable here.
                if upper {
                    let tail_b = if self.b.is_infinite() {
                        0.0
                    } else {
                        norm_sf(self.b)
                    };
                    norm_isf(tail_b + target * FRAC_1_SQRT_2PI)
                } else {
                    let tail_a = if self.a.is_infinite() {
                        0.0
                    } else {
                        norm_sf(-self.a)
                    };
                    norm_ppf(tail_a + target * FRAC_1_SQRT_2PI)
                }
            }
        }
    }

    /// Working-frame `t` with `mass_lo(t) = target` (`upper = false`) or
    /// `mass_hi(t) = target` (`upper = true`), `0 < target < total`.
    ///
    /// Newton on the logarithm of the selected mass (log-concave in `t`, so
    /// after at most one overshoot the iterates approach monotonically),
    /// inside a bracket that every evaluation tightens, with bisection
    /// whenever a step leaves the bracket or stops shrinking. Returns NaN only
    /// if the iteration fails to converge in 400 steps.
    pub(crate) fn solve(&self, target: f64, upper: bool) -> f64 {
        if target.is_nan() {
            return f64::NAN;
        }
        if target <= 0.0 {
            return if upper { self.b } else { self.a };
        }
        if target >= self.total {
            return if upper { self.a } else { self.b };
        }
        if self.placement == Placement::Straddle {
            // The median of an interval symmetric about 0 is exactly 0.
            let zero = self.point_at(0.0);
            let at_zero = if upper {
                self.mass_hi(zero)
            } else {
                self.mass_lo(zero)
            };
            if at_zero == target {
                return 0.0;
            }
        }
        let ln_target = target.ln();
        let mut lo = self.a;
        let mut hi = self.b;
        let tolerance = 2.0 * f64::EPSILON;
        let guess = self.initial_guess(target, upper);
        let mut t = if guess > lo && guess < hi {
            guess
        } else {
            bisect(lo, hi, if guess.is_nan() { 0.0 } else { guess })
        };
        let mut previous_step = f64::INFINITY;
        for _ in 0..400 {
            let point = self.point_at(t);
            let mass = if upper {
                self.mass_hi(point)
            } else {
                self.mass_lo(point)
            };
            // Residual increasing in t.
            // ln(mass / target) from the ratio (see the Gamma quantile): a
            // difference of two large logarithms would lose the last digits.
            let residual = if mass > 0.0 {
                let ratio = mass / target;
                let ln_ratio = if ratio > 0.0 && ratio.is_finite() {
                    ratio.ln()
                } else {
                    mass.ln() - ln_target
                };
                if upper {
                    -ln_ratio
                } else {
                    ln_ratio
                }
            } else if upper {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            if residual == 0.0 {
                return t;
            }
            if residual < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            let mut candidate = f64::NAN;
            if residual.is_finite() {
                let density = self.density(point);
                if density > 0.0 {
                    let step = residual * mass / density;
                    if step.abs() <= tolerance * t.abs() {
                        return (t - step).clamp(lo, hi);
                    }
                    if step.abs() < 0.5 * previous_step {
                        candidate = t - step;
                    }
                    previous_step = step.abs();
                }
            }
            if !(candidate > lo && candidate < hi) {
                candidate = bisect(lo, hi, t);
                previous_step = f64::INFINITY;
            }
            if lo.is_finite() && hi.is_finite() {
                let middle = bisect(lo, hi, t);
                // Converged, or no double left strictly inside the bracket
                // (subnormal roots, where a relative width is unreachable).
                if hi - lo <= tolerance * lo.abs().max(hi.abs()) || middle == lo || middle == hi {
                    return candidate;
                }
            }
            if candidate == t {
                return t;
            }
            t = candidate;
        }
        f64::NAN
    }
}

/// Bisection point of `[lo, hi]`: geometric when both ends have the same
/// sign and differ by more than a factor 2 (a step of 1/1024 towards 0 when
/// one end is 0), so roots near 0 such as 1e-300 are reached in a bounded
/// number of steps; for a half-infinite bracket a step of `max(1, |t|)`
/// away from `t` into the open side.
fn bisect(lo: f64, hi: f64, t: f64) -> f64 {
    if lo.is_finite() && hi.is_finite() {
        if lo == 0.0 && hi > 0.0 {
            return hi / 1024.0;
        }
        if hi == 0.0 && lo < 0.0 {
            return lo / 1024.0;
        }
        if lo > 0.0 && hi > 2.0 * lo {
            return (lo * hi).sqrt();
        }
        if hi < 0.0 && lo < 2.0 * hi {
            return -(lo * hi).sqrt();
        }
    }
    if hi.is_infinite() && lo.is_infinite() {
        0.0
    } else if hi.is_infinite() {
        let base = if t > lo { t } else { lo };
        base + base.abs().max(1.0)
    } else if lo.is_infinite() {
        let base = if t < hi { t } else { hi };
        base - base.abs().max(1.0)
    } else {
        lo + 0.5 * (hi - lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_integral_matches_closed_form() {
        // t = 0: integral of exp(-s^2/2) over [0, 1] = sqrt(pi/2) erf(1/sqrt 2).
        let want = SQRT_PI_2 * libm::erf(FRAC_1_SQRT_2);
        assert!(((narrow_integral(0.0, 1.0) - want) / want).abs() < 2e-16);
    }
}
