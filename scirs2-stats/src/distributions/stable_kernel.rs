//! Density and distribution function of the standard α-stable laws.
//!
//! The integral representations of Zolotarev and Nolan (1997, "Numerical calculation of stable
//! densities and distribution functions") have the form `∫ g e^(-g) dθ` and `∫ e^(-g) dθ` over a
//! finite interval of angles, with a function g that grows from 0 (or from a positive minimum,
//! for a light tail) to infinity. Three properties make them usable for all arguments:
//!
//! * The angle is described by its distances `b` and `c` from the two ends. In the variable
//!   `v = ln(b / c)` the ends, which hold the heavy tails, are resolved down to underflow.
//! * For α near 1, `ln g` is a difference divided by `|1 - α|`, and g passes 1 in a width
//!   proportional to that. With the angles used here, the difference is a single ratio of sines
//!   that is known to full relative accuracy, also between neighbouring points.
//! * The integral of `e^(-g)` or of `1 - e^(-g)` is taken, whichever is smaller, which gives
//!   either tail without cancellation.

use super::special::{integrate_peaked, ln_gamma};
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, LN_2, PI};

/// Limit for `|ln(b / c)|`: beyond it the smaller distance or its reciprocal is not representable
const V_LIMIT: f64 = 707.0;

/// If `ln g` is larger than this everywhere, `g e^(-g) / z` underflows for all z
const EXTINCT: f64 = 7.5;

/// The masses below and above a point, and the density there
#[derive(Debug, Clone, Copy)]
pub(super) struct StablePoint {
    pub(super) below: f64,
    pub(super) above: f64,
    pub(super) density: f64,
}

/// The function g without its dependence on the argument of the distribution
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// α ≠ 1, for the positive half line
    ///
    /// With `chi = slope b` and `delta = offset + epsilon b`,
    /// `ln g = ∓ln(z^α cos αθ₀) / epsilon - ln(sin(chi + delta) / sin chi) / epsilon
    ///  + ln(sin delta / sin(chi + delta))`, or with `sin chi` in the last denominator if α < 1.
    Power {
        above_one: bool,
        alpha: f64,
        /// `|α - 1|`
        epsilon: f64,
        offset: f64,
        /// `ln cos(α θ₀)`
        ln_cos: f64,
    },
    /// α = 1 with 0 < β <= 1, for the whole line
    One { beta: f64 },
}

/// A point of the range of integration
#[derive(Debug, Clone, Copy)]
struct Angle {
    v: f64,
    b: f64,
    c: f64,
}

/// One of the integral representations
#[derive(Debug, Clone, Copy)]
struct Wedge {
    shape: Shape,
    /// Length of the range of angles, `b + c`
    total: f64,
}

/// `tan(π α / 2)` up to its sign, accurate also near its pole at α = 1
fn abs_tan(alpha: f64) -> f64 {
    let epsilon = (alpha - 1.0).abs();
    if epsilon < 0.5 {
        (FRAC_PI_2 * epsilon).tan().recip()
    } else {
        // The smaller distance to a zero of the tangent, 0 or 2
        (FRAC_PI_2 * (1.0 - epsilon)).tan()
    }
}

/// `β tan(π α / 2)`, where the density of a law with α > 1 has its bulk, and 0 for α = 1
pub(super) fn shift(alpha: f64, beta: f64) -> f64 {
    if alpha == 1.0 {
        0.0
    } else if alpha > 1.0 {
        -beta * abs_tan(alpha)
    } else {
        beta * abs_tan(alpha)
    }
}

/// `1 / (1 + e^(-v))`
fn logistic(v: f64) -> f64 {
    if v < 0.0 {
        let e = v.exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + (-v).exp())
    }
}

/// `ln(1 - e^(-e^l))`
fn ln_complement(l: f64) -> f64 {
    if l < -40.0 {
        l
    } else {
        (-(-l.exp()).exp_m1()).ln()
    }
}

/// The angles of a triangle, which keep each sine and cotangent accurate near π: the supplement
/// of an angle is the sum of the other two
#[derive(Debug, Clone, Copy)]
struct Triangle {
    chi: f64,
    delta: f64,
    rest: f64,
}

fn sin_with_supplement(angle: f64, supplement: f64) -> f64 {
    angle.min(supplement).sin()
}

impl Triangle {
    fn sin_chi(self) -> f64 {
        sin_with_supplement(self.chi, self.delta + self.rest)
    }

    fn sin_delta(self) -> f64 {
        sin_with_supplement(self.delta, self.chi + self.rest)
    }

    fn sin_rest(self) -> f64 {
        sin_with_supplement(self.rest, self.chi + self.delta)
    }

    fn cot_chi(self) -> f64 {
        self.chi.cos() / self.sin_chi()
    }

    fn cot_rest(self) -> f64 {
        self.rest.cos() / self.sin_rest()
    }
}

impl Wedge {
    /// The representation for the positive half line (α ≠ 1), `None` if it has no mass
    fn positive(alpha: f64, beta: f64) -> Option<Self> {
        let t = abs_tan(alpha);
        let epsilon = (alpha - 1.0).abs();
        // atan(t) + atan(β t) and atan(t) - atan(β t), each without cancellation
        let sum = ((1.0 + beta) * t).atan2(1.0 - beta * t * t);
        let difference = ((1.0 - beta) * t).atan2(1.0 + beta * t * t);
        let (total, offset) = if alpha > 1.0 {
            ((PI * epsilon + difference) / alpha, sum)
        } else {
            (sum / alpha, difference / alpha)
        };
        let shape = Shape::Power {
            above_one: alpha > 1.0,
            alpha,
            epsilon,
            offset,
            ln_cos: -(1.0_f64.hypot(beta * t)).ln(),
        };
        (total > 0.0).then_some(Self { shape, total })
    }

    fn one(beta: f64) -> Self {
        Self {
            shape: Shape::One { beta },
            total: PI,
        }
    }

    fn angle(&self, v: f64) -> Angle {
        Angle {
            v,
            b: self.total * logistic(v),
            c: self.total * logistic(-v),
        }
    }

    /// The part of `ln g` that depends on the argument `z` only
    fn argument_term(&self, z: f64) -> f64 {
        match self.shape {
            Shape::Power {
                above_one,
                alpha,
                epsilon,
                ln_cos,
                ..
            } => {
                let term = (alpha * z.ln() + ln_cos) / epsilon;
                if above_one {
                    term
                } else {
                    -term
                }
            }
            Shape::One { beta } => -FRAC_PI_2 * z / beta,
        }
    }

    /// The part of `ln g` that depends on the angle only
    fn angle_term(&self, p: Angle) -> f64 {
        match self.shape {
            Shape::Power {
                above_one,
                alpha,
                epsilon,
                offset,
                ..
            } => {
                let t = triangle(above_one, alpha, epsilon, offset, p.b, p.c);
                let (sin_chi, sin_rest) = (t.sin_chi(), t.sin_rest());
                let excess = t.sin_delta() * t.cot_chi() - 2.0 * (0.5 * t.delta).sin().powi(2);
                let ln_ratio = if excess.abs() < 0.5 {
                    excess.ln_1p()
                } else {
                    sin_rest.ln() - sin_chi.ln()
                };
                let last = if above_one { sin_rest } else { sin_chi };
                -ln_ratio / epsilon + t.sin_delta().ln() - last.ln()
            }
            Shape::One { beta } => {
                let m = FRAC_PI_2 * (1.0 - beta) + beta * p.b;
                let sin = p.b.min(p.c).sin();
                FRAC_2_PI.ln() + m.ln() - sin.ln() - m / beta * p.b.cos() / sin
            }
        }
    }

    /// The angle at `from.v + s` and the change of `ln g` and of `ln(b c)` from `from`
    fn step(&self, from: Angle, s: f64) -> (f64, f64) {
        let to = self.angle(from.v + s);
        if s.abs() > 1.0 {
            let ln_weight = (to.b / from.b).ln() + (to.c / from.c).ln();
            return (self.angle_term(to) - self.angle_term(from), ln_weight);
        }
        // b and c relative to their old values, without rounding `from.v + s`
        let ln_b = -(logistic(-from.v) * (-s).exp_m1()).ln_1p();
        let ln_c = -(logistic(from.v) * s.exp_m1()).ln_1p();
        let change = from.b * ln_b.exp_m1();
        let (b, c) = (from.b * ln_b.exp(), from.c * ln_c.exp());
        let growth = match self.shape {
            Shape::Power {
                above_one,
                alpha,
                epsilon,
                offset,
                ..
            } => {
                let old = triangle(above_one, alpha, epsilon, offset, from.b, from.c);
                let new = triangle(above_one, alpha, epsilon, offset, b, c);
                let chi_change = if above_one { change } else { alpha * change };
                let relative = if old.rest > old.delta {
                    // Change of sin(chi + delta) / sin(chi) = cos(delta) + sin(delta) cot(chi),
                    // which is close to 1 for a small delta
                    let half = (0.5 * epsilon * change).sin();
                    let middle = 0.5 * (old.delta + new.delta);
                    let difference = 2.0 * half * (middle.cos() * new.cot_chi() - middle.sin())
                        - old.sin_delta() * chi_change.sin() / (old.sin_chi() * new.sin_chi());
                    difference * old.sin_chi() / old.sin_rest()
                } else {
                    // The change of the small angle dominates
                    let rest_change = if above_one { -alpha * change } else { -change };
                    let rest = relative_sine_change(rest_change, old.cot_rest());
                    let chi = relative_sine_change(chi_change, old.cot_chi());
                    (rest - chi) / (1.0 + chi)
                };
                if relative.abs() < 0.5 {
                    let last = if above_one {
                        new.sin_rest() / old.sin_rest()
                    } else {
                        new.sin_chi() / old.sin_chi()
                    };
                    -relative.ln_1p() / epsilon + (new.sin_delta() / old.sin_delta()).ln()
                        - last.ln()
                } else {
                    self.angle_term(to) - self.angle_term(from)
                }
            }
            Shape::One { beta } => {
                let m0 = FRAC_PI_2 * (1.0 - beta) + beta * from.b;
                let (sin0, sin1) = (from.b.min(from.c).sin(), b.min(c).sin());
                let m_cot = beta * change * b.cos() / sin1 - m0 * change.sin() / (sin0 * sin1);
                (beta * change / m0).ln_1p() - (sin1 / sin0).ln() - m_cot / beta
            }
        };
        (growth, ln_b + ln_c)
    }

    /// `(∫ e^(-g) dθ, ∫ (1 - e^(-g)) dθ, ln ∫ g e^(-g) dθ)`
    fn integrals(&self, z: f64) -> (f64, f64, f64) {
        let constant = self.argument_term(z);
        let ln_g = |v: f64| constant + self.angle_term(self.angle(v));

        // ln g increases with v
        if ln_g(-V_LIMIT) > EXTINCT {
            return (0.0, self.total, f64::NEG_INFINITY);
        }
        let (reference, ln_g0) = if ln_g(-V_LIMIT) < 0.0 {
            let (mut low, mut high) = (-V_LIMIT, V_LIMIT);
            loop {
                let middle = 0.5 * (low + high);
                if !(middle > low && middle < high) {
                    break;
                }
                if ln_g(middle) < 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            // What is left of ln g is the effect of rounding in z
            (self.angle(high), 0.0)
        } else {
            // g > 1 everywhere: start where the integrand is largest
            let exponent = |v: f64| {
                let p = self.angle(v);
                -ln_g(v).exp() + p.b.ln() + p.c.ln()
            };
            let (mut low, mut high) = (-V_LIMIT, V_LIMIT);
            while high - low > 1e-3 {
                let (left, right) = (low + 0.45 * (high - low), low + 0.55 * (high - low));
                if exponent(left) >= exponent(right) {
                    high = right;
                } else {
                    low = left;
                }
            }
            let v = 0.5 * (low + high);
            (self.angle(v), ln_g(v))
        };

        let weight = (reference.b / self.total) * reference.c;
        let integral = |exponent: &dyn Fn(f64) -> f64, lo: f64, hi: f64| {
            let integrand = |s: f64| {
                let (growth, ln_weight) = self.step(reference, s);
                let value = exponent(ln_g0 + growth) + ln_weight;
                if value.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    value
                }
            };
            let result = integrate_peaked(integrand, |_| 1.0, lo, hi, 0.0);
            if result.value > 0.0 {
                result.ln() + weight.ln()
            } else {
                f64::NEG_INFINITY
            }
        };
        let (first, last) = (-V_LIMIT - reference.v, V_LIMIT - reference.v);

        let ln_moment = integral(&|l| l - l.exp(), first, last);
        let (low, high) = if ln_g0 > 0.0 {
            let low = integral(&|l| -l.exp(), first, last).exp();
            (low, self.total - low)
        } else {
            // e^(-g) is a smoothed step at the reference, possibly a very steep one, and only the
            // differences from the step are integrated. The larger one is at most c / e.
            let before = integral(&|l| ln_complement(l), first, 0.0).exp();
            let after = integral(&|l| -l.exp(), 0.0, last).exp();
            let difference = after - before;
            (reference.b + difference, reference.c - difference)
        };
        (low, high, ln_moment)
    }
}

/// `sin(y + change) / sin(y) - 1`
fn relative_sine_change(change: f64, cot: f64) -> f64 {
    change.sin() * cot - 2.0 * (0.5 * change).sin().powi(2)
}

/// The angles at which the sines in `ln g` are taken for α ≠ 1, see [`Shape::Power`]
fn triangle(above_one: bool, alpha: f64, epsilon: f64, offset: f64, b: f64, c: f64) -> Triangle {
    let delta = offset + epsilon * b;
    let (chi, rest) = if above_one {
        (b, alpha * c)
    } else {
        (alpha * b, c)
    };
    Triangle { chi, delta, rest }
}

/// The masses around `z > 0` on the positive half line, and the density: `(P(0 < Z < z),
/// P(Z > z), f(z))` for α ≠ 1
fn positive_side(alpha: f64, beta: f64, z: f64) -> (f64, f64, f64) {
    let Some(wedge) = Wedge::positive(alpha, beta) else {
        return (0.0, 0.0, 0.0);
    };
    let (low, high, ln_moment) = wedge.integrals(z);
    let (inside, tail) = if alpha > 1.0 {
        (high, low)
    } else {
        (low, high)
    };
    let ln_factor = (alpha / (PI * (alpha - 1.0).abs())).ln() - z.ln();
    (inside / PI, tail / PI, (ln_factor + ln_moment).exp())
}

/// Masses and density of the standard law with the characteristic function
/// `exp(-|t|^α (1 - iβ sign(t) tan(πα/2)))`, or `exp(-|t| (1 + iβ sign(t) (2/π) ln|t|))` for α = 1
pub(super) fn standard_stable(alpha: f64, beta: f64, z: f64) -> StablePoint {
    if z.is_nan() {
        return StablePoint {
            below: z,
            above: z,
            density: z,
        };
    }
    let point = |below: f64, above: f64, density: f64| StablePoint {
        below,
        above,
        density,
    };
    if z.is_infinite() {
        let below = if z > 0.0 { 1.0 } else { 0.0 };
        return point(below, 1.0 - below, 0.0);
    }
    if alpha == 2.0 {
        let x = z / std::f64::consts::SQRT_2;
        let norm_cdf = scirs2_core::numeric::erf::norm_cdf;
        let density = (-0.25 * z * z).exp() / (2.0 * PI.sqrt());
        return point(norm_cdf(x), norm_cdf(-x), density);
    }
    if alpha == 1.0 {
        // The effect of a smaller |β| is below rounding for all finite z
        if beta.abs() < 1e-20 {
            let tail = |x: f64| {
                if x > 1.0 {
                    x.recip().atan() / PI
                } else {
                    0.5 - x.atan() / PI
                }
            };
            let density = if z.abs() > 1e100 {
                (z.recip() / PI) * z.recip()
            } else {
                1.0 / (PI * (1.0 + z * z))
            };
            return point(tail(-z), tail(z), density);
        }
        // The law of -Z has the skewness -β
        let wedge = Wedge::one(beta.abs());
        let (low, high, ln_moment) = wedge.integrals(z * beta.signum());
        let density = (ln_moment - LN_2 - beta.abs().ln()).exp();
        let (low, high) = (low / PI, high / PI);
        return if beta > 0.0 {
            point(low, high, density)
        } else {
            point(high, low, density)
        };
    }

    let mass = |beta: f64| Wedge::positive(alpha, beta).map_or(0.0, |wedge| wedge.total / PI);
    // For α > 1/2 the density varies over lengths of order 0.1 or more
    if z == 0.0 || (alpha > 0.5 && z.abs() < 1e-30) {
        return point(mass(-beta), mass(beta), density_at_zero(alpha, beta));
    }
    let side = beta * z.signum();
    let (inside, tail, density) = positive_side(alpha, side, z.abs());
    let rest = mass(-side) + inside;
    if z > 0.0 {
        point(rest, tail, density)
    } else {
        point(tail, rest, density)
    }
}

/// `Γ(1 + 1/α) cos(θ₀) cos(α θ₀)^(1/α) / π` (Nolan 1997, theorem 1)
fn density_at_zero(alpha: f64, beta: f64) -> f64 {
    let Some(wedge) = Wedge::positive(alpha, beta) else {
        return 0.0;
    };
    let Shape::Power {
        above_one,
        offset,
        ln_cos,
        ..
    } = wedge.shape
    else {
        return f64::NAN;
    };
    // θ₀ = total - π/2, and for α < 1 the offset is π - total
    let cos = if above_one { wedge.total } else { offset }.sin();
    (ln_gamma(1.0 + 1.0 / alpha) + ln_cos / alpha).exp() * cos / PI
}

/// The `z` with `P(Z <= z) = p` and `P(Z > z) = q` for `p + q = 1`, both positive
pub(super) fn standard_quantile(alpha: f64, beta: f64, p: f64, q: f64) -> f64 {
    let (tail, sign) = if p < q { (p, -1.0) } else { (q, 1.0) };
    if alpha == 2.0 {
        return -sign * std::f64::consts::SQRT_2 * scirs2_core::numeric::erf::norm_ppf(tail);
    }
    if alpha == 1.0 && beta.abs() < 1e-20 {
        return sign * (PI * tail).tan().recip();
    }

    // The masses are compared on the side of the smaller tail
    let lower = p <= q;
    let ln_target = if lower { p.ln() } else { q.ln() };
    // (excess of ln P(Z <= z) or of -ln P(Z > z), its derivative in z)
    let excess = |z: f64| {
        let point = standard_stable(alpha, beta, z);
        let (mass, error) = if lower {
            (point.below, point.below.ln() - ln_target)
        } else {
            (point.above, ln_target - point.above.ln())
        };
        // Far in a tail |z|^(-α) the density underflows long before the mass
        let derivative = if point.density < 1e-290 && mass > 1e50 * point.density {
            alpha / z.abs()
        } else {
            point.density / mass
        };
        (error, derivative)
    };

    // For α ≠ 1 the laws have a scale around 0, where a one-sided law ends, so that the
    // logarithm of |z| is the natural variable; α = 1 has no such point.
    let (to_z, slope, start): (Box<dyn Fn(f64) -> f64>, Box<dyn Fn(f64) -> f64>, f64) =
        if alpha == 1.0 {
            (Box::new(f64::sinh), Box::new(f64::cosh), 0.0)
        } else {
            let negative = Wedge::positive(alpha, -beta).map_or(0.0, |wedge| wedge.total / PI);
            let sign = if p <= negative { -1.0 } else { 1.0 };
            let positive = Wedge::positive(alpha, beta).map_or(0.0, |wedge| wedge.total / PI);
            let (mass, at_zero) = if lower { (p, negative) } else { (q, positive) };
            if (mass - at_zero).abs() <= 2.0 * f64::EPSILON * at_zero {
                return 0.0;
            }
            (
                Box::new(move |y: f64| sign * (sign * y).exp()),
                Box::new(move |y: f64| (sign * y).exp()),
                sign * shift(alpha, beta).abs().max(1.0).ln(),
            )
        };

    let mut y = start;
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut reach = 1.0;
    for _ in 0..200 {
        let z = to_z(y);
        let (error, derivative) = excess(z);
        // Newton's method squares the error, and a step in z does not suffer from the rounding of y
        let step = error / derivative;
        if error.abs() <= 1e-10 || step.abs() <= 4.0 * f64::EPSILON * z.abs() {
            return if step.is_finite() { z - step } else { z };
        }
        if error > 0.0 {
            high = y;
        } else {
            low = y;
        }
        let mut next = y - step / slope(y);
        if low.is_finite() && high.is_finite() {
            if !(next > low && next < high) {
                next = 0.5 * (low + high);
            }
        } else {
            // No bracket yet: limited steps, which grow
            let limit = if error > 0.0 { y - reach } else { y + reach };
            next = if error > 0.0 {
                next.max(limit)
            } else {
                next.min(limit)
            };
            if next.is_nan() || next == y {
                next = limit;
            }
            reach *= 2.0;
        }
        if next == y {
            break;
        }
        y = next;
    }
    let z = to_z(y);
    // The search ends at the largest number if the quantile is beyond it
    if z.abs() > 1.79769e308 {
        z * 2.0
    } else {
        z
    }
}

/// A standard variable from a uniform `u` in (0, 1) and a standard exponential variable
///
/// For a uniform angle, g has the standard exponential distribution given the angle (Chambers,
/// Mallows & Stuck 1976), so that the equation for g can be solved for the argument.
pub(super) fn standard_sample(alpha: f64, beta: f64, u: f64, exponential: f64) -> f64 {
    if alpha == 2.0 {
        return 2.0 * exponential.sqrt() * (PI * (u - 0.5)).sin();
    }
    if alpha == 1.0 {
        let theta = PI * (u - 0.5);
        let m = FRAC_PI_2 + beta * theta;
        let skew = if beta == 0.0 {
            0.0
        } else {
            beta * (FRAC_2_PI * m / (exponential * theta.cos())).ln()
        };
        return FRAC_2_PI * (m * theta.tan() + skew);
    }
    let negative = Wedge::positive(alpha, -beta);
    let negative_mass = negative.map_or(0.0, |wedge| wedge.total / PI);
    let (wedge, position, sign) = if u < negative_mass {
        (negative, u, -1.0)
    } else {
        (Wedge::positive(alpha, beta), u - negative_mass, 1.0)
    };
    let Some(wedge) = wedge else {
        return 0.0;
    };
    // The distance from either end is uniform
    let b = (PI * position).clamp(f64::MIN_POSITIVE, wedge.total * (1.0 - f64::EPSILON));
    let angle = Angle {
        v: 0.0,
        b,
        c: wedge.total - b,
    };
    let scaled = (exponential.ln() - wedge.angle_term(angle)) * (alpha - 1.0);
    let ln_cos = match wedge.shape {
        Shape::Power { ln_cos, .. } => ln_cos,
        Shape::One { .. } => 0.0,
    };
    sign * ((scaled - ln_cos) / alpha).exp()
}
