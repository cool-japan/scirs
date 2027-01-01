//! Parabolic cylinder functions
//!
//! Real solutions of `y'' = (x²/4 + a) y` (`D_v = U(-v-1/2, ·)` and
//! `V_v = V(-v-1/2, ·)`) and of `y'' = (a - x²/4) y` (`W(a, ·)`), in the
//! notation of DLMF chapter 12.
//!
//! # Method
//!
//! The functions and their first derivatives are known in closed form at the
//! origin (DLMF 12.2.6-9, 12.14.2-3).  From there the differential equation is
//! integrated with Taylor steps of adaptive order, whose coefficients follow
//! from a four-term recurrence.  Each solution is followed only in a direction
//! in which it does not decay relative to the other solution:
//!
//! * `V(a, x)`, `x ≥ 0`, outwards from the origin;
//! * `U(a, x)`, `x ≥ 0`, inwards from a point where an arbitrary start has
//!   forgotten its growing part, scaled with the closed form at the origin;
//! * `W(a, x)`, `x > 0`, `a > 1/2`, inwards from the asymptotic expansion
//!   beyond the turning point; every other case of `W` outwards.
//!
//! Negative arguments of `U` and `V` use the connection formulas
//! (DLMF 12.2.15-16), and large arguments the asymptotic expansions
//! (DLMF 12.9.1-2, 12.14.17-20) wherever they reach rounding level.

use crate::error::{SpecialError, SpecialResult};
use crate::gamma::real_kernels::{gammasgn_f64, lgamma_f64, rgamma_f64, sinpi};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_PI_4, LN_2, PI};

/// Phase or decay (in units of one radian or one factor e) covered by a Taylor step.
const STEP_PHASE: f64 = 0.8;

/// Largest number of Taylor steps that is attempted (roughly one second of work).
const MAX_STEPS: f64 = 4.0e6;

/// Decay after which the growing part of an arbitrary start is below rounding.
const FORGET: f64 = 20.0;

/// Smallest argument for which the asymptotic expansions are tried.
const ASYMPTOTIC_MIN: f64 = 12.0;

/// A solution and its derivative, both multiplied by `exp(ln_scale)`.
#[derive(Clone, Copy, Debug)]
struct Scaled {
    y: f64,
    dy: f64,
    ln_scale: f64,
}

impl Scaled {
    const ZERO: Self = Self {
        y: 0.0,
        dy: 0.0,
        ln_scale: 0.0,
    };

    fn times(self, sign: f64, ln_factor: f64) -> Self {
        Self {
            y: self.y * sign,
            dy: self.dy * sign,
            ln_scale: self.ln_scale + ln_factor,
        }
    }

    /// Reflection `x → -x` of the argument.
    fn mirrored(self) -> Self {
        Self {
            dy: -self.dy,
            ..self
        }
    }

    fn plus(self, other: Self) -> Self {
        let zero = |s: &Self| s.y == 0.0 && s.dy == 0.0;
        if zero(&self) {
            return other;
        }
        if zero(&other) {
            return self;
        }
        let ln_scale = self.ln_scale.max(other.ln_scale);
        let (p, q) = (
            (self.ln_scale - ln_scale).exp(),
            (other.ln_scale - ln_scale).exp(),
        );
        Self {
            y: self.y * p + other.y * q,
            dy: self.dy * p + other.dy * q,
            ln_scale,
        }
    }

    fn unscaled(self) -> (f64, f64) {
        // Two half factors keep representable results finite when exp(ln_scale) is not
        let half = (0.5 * self.ln_scale).exp();
        let apply = |t: f64| if t == 0.0 { 0.0 } else { t * half * half };
        (apply(self.y), apply(self.dy))
    }
}

/// `y'' = (sign·x²/4 + a) y`
#[derive(Clone, Copy)]
struct Weber {
    sign: f64,
    a: f64,
}

impl Weber {
    fn coefficient(&self, x: f64) -> f64 {
        self.sign * 0.25 * x * x + self.a
    }

    /// Advance `(y, y')` from `x` to `x + h` with the Taylor series about `x`.
    fn step(&self, x: f64, h: f64, y: f64, dy: f64) -> (f64, f64) {
        // Terms t_n = c_n hⁿ, (n+1)(n+2) t_{n+2} = q0 t_n + q1 t_{n-1} + q2 t_{n-2}
        let q0 = self.coefficient(x) * h * h;
        let q1 = self.sign * 0.5 * x * h * h * h;
        let q2 = self.sign * 0.25 * h * h * h * h;
        let (mut t3, mut t2, mut t1, mut t0) = (0.0, 0.0, y, dy * h);
        let mut sum = t1 + t0;
        let mut dsum = t0;
        let scale = y.abs() + (dy * h).abs();
        let mut quiet = 0;
        for n in 0..200u32 {
            let k = f64::from(n);
            let next = (q0 * t1 + q1 * t2 + q2 * t3) / ((k + 1.0) * (k + 2.0));
            sum += next;
            dsum += (k + 2.0) * next;
            t3 = t2;
            t2 = t1;
            t1 = t0;
            t0 = next;
            quiet = if (k + 2.0) * next.abs() <= 1e-18 * scale {
                quiet + 1
            } else {
                0
            };
            if quiet == 4 {
                break;
            }
        }
        (sum, dsum / h)
    }

    /// Follow a solution from `from` to `to`.
    fn integrate(&self, from: f64, to: f64, start: Scaled) -> SpecialResult<Scaled> {
        let mut x = from;
        let mut s = start;
        let direction = if to >= from { 1.0 } else { -1.0 };
        let mut steps = 0.0;
        while x != to {
            steps += 1.0;
            if steps > MAX_STEPS {
                return Err(too_large());
            }
            // |q| ≤ rate² holds on the whole step because h ≤ 1
            let reach = x.abs() + 1.0;
            let rate = (0.25 * reach * reach).max(self.a.abs()).max(1.0);
            let bound = (self.coefficient(x).abs() + reach).min(2.0 * rate).max(1.0);
            let h_max = STEP_PHASE / bound.sqrt();
            let remaining = (to - x).abs();
            let (h, end) = if remaining <= h_max {
                (to - x, to)
            } else {
                let end = x + direction * h_max;
                (end - x, end)
            };
            let (y, dy) = self.step(x, h, s.y, s.dy);
            s.y = y;
            s.dy = dy;
            x = end;
            let size = y.abs().max(dy.abs());
            if !(1e-60..=1e60).contains(&size) && size > 0.0 && size.is_finite() {
                s.y /= size;
                s.dy /= size;
                s.ln_scale += size.ln();
            }
        }
        Ok(s)
    }
}

fn too_large() -> SpecialError {
    SpecialError::ComputationError(
        "parabolic cylinder function: order and argument are both too large".to_string(),
    )
}

/// `sin(πt)` and `cos(πt)` without the rounding error of `πt`.
fn sin_cos_pi(t: f64) -> (f64, f64) {
    (sinpi(t), if t.abs() < 1e15 { sinpi(t + 0.5) } else { 1.0 })
}

/// `1/Γ(t)` as sign (zero at the poles) and logarithm of the magnitude.
fn reciprocal_gamma(t: f64) -> (f64, f64) {
    if t <= 0.0 && t == t.floor() {
        return (0.0, 0.0);
    }
    let r = rgamma_f64(t);
    if r.is_normal() {
        (r.signum(), r.abs().ln())
    } else {
        (gammasgn_f64(t), -lgamma_f64(t))
    }
}

/// `U(a, x)` at the origin (DLMF 12.2.6-7).
fn u_at_zero(a: f64) -> Scaled {
    let (s0, l0) = reciprocal_gamma(0.75 + 0.5 * a);
    let (s1, l1) = reciprocal_gamma(0.25 + 0.5 * a);
    let half_ln_pi = 0.5 * PI.ln();
    initial(
        (s0, l0 + half_ln_pi - (0.5 * a + 0.25) * LN_2),
        (-s1, l1 + half_ln_pi - (0.5 * a - 0.25) * LN_2),
    )
}

/// `V(a, x)` at the origin (DLMF 12.2.8-9).
fn v_at_zero(a: f64) -> Scaled {
    let (s0, l0) = reciprocal_gamma(0.75 - 0.5 * a);
    let (s1, l1) = reciprocal_gamma(0.25 - 0.5 * a);
    // (3/4 - a/2) and (1/4 - a/2) in units of π; exact zeros where 1/Γ has them
    let sin0 = sin_cos_pi(0.75 - 0.5 * a).0;
    let sin1 = sin_cos_pi(0.25 - 0.5 * a).0;
    let part = |sine: f64, sign: f64, ln: f64| {
        if sine == 0.0 {
            (0.0, 0.0)
        } else {
            (sign * sine.signum(), ln + sine.abs().ln())
        }
    };
    let (p0, m0) = part(sin0, s0, l0);
    let (p1, m1) = part(sin1, s1, l1);
    initial(
        (p0, m0 + (0.5 * a + 0.25) * LN_2),
        (p1, m1 + (0.5 * a + 0.75) * LN_2),
    )
}

/// Build a scaled pair from (sign, logarithm) of the value and of the derivative.
fn initial(y: (f64, f64), dy: (f64, f64)) -> Scaled {
    let ln_scale = match (y.0 == 0.0, dy.0 == 0.0) {
        (true, true) => return Scaled::ZERO,
        (true, false) => dy.1,
        (false, true) => y.1,
        (false, false) => y.1.max(dy.1),
    };
    let part = |(sign, ln): (f64, f64)| {
        if sign == 0.0 {
            0.0
        } else {
            sign * (ln - ln_scale).exp()
        }
    };
    Scaled {
        y: part(y),
        dy: part(dy),
        ln_scale,
    }
}

/// Sum `S = Σ t_s` and `x S'` for terms with `t_s ∝ x^{-2s}`, where
/// `t_{s+1}/t_s = factor · (c + 2s)(c + 2s + 1) / ((s + 1) 2x²)`.
///
/// `None` if the terms do not reach rounding level.
fn asymptotic_sum(c: Complex64, factor: Complex64, x: f64) -> Option<(Complex64, Complex64)> {
    let step = factor / (2.0 * x * x);
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    let mut dsum = Complex64::new(0.0, 0.0);
    for s in 0..400u32 {
        let k = f64::from(s);
        let ratio = step * (c + 2.0 * k) * (c + 2.0 * k + 1.0) / (k + 1.0);
        // Terms may not grow first: that would cancel digits
        if ratio.norm() > 1.0 {
            return None;
        }
        term *= ratio;
        sum += term;
        dsum -= term * (2.0 * (k + 1.0));
        if term.norm() * (k + 2.0) <= 1e-17 * sum.norm() {
            return Some((sum, dsum));
        }
    }
    None
}

/// `U(a, x)` for `x ≥ 0`.
fn u_positive(a: f64, x: f64) -> SpecialResult<Scaled> {
    if x == 0.0 {
        return Ok(u_at_zero(a));
    }
    if x >= ASYMPTOTIC_MIN {
        // DLMF 12.9.1
        let sum = asymptotic_sum(Complex64::new(a + 0.5, 0.0), Complex64::new(-1.0, 0.0), x);
        if let Some((s, xds)) = sum {
            let (s, ds) = (s.re, xds.re / x);
            return Ok(Scaled {
                y: s,
                dy: (-0.5 * x - (a + 0.5) / x) * s + ds,
                ln_scale: -0.25 * x * x - (a + 0.5) * x.ln(),
            });
        }
    }

    let ode = Weber { sign: 1.0, a };
    // Beyond the turning point and x, far enough out to forget the start values
    let mut start = x.max(2.0 * (-a).max(0.0).sqrt()) + 0.5;
    let mut decay = 0.0;
    while decay < FORGET {
        let rate = ode.coefficient(start).max(0.0).sqrt();
        decay += 0.25 * rate;
        start += 0.25;
    }
    let slope = -ode.coefficient(start).max(0.0).sqrt();
    let outer = Scaled {
        y: 1.0,
        dy: slope,
        ln_scale: 0.0,
    };
    let at_x = ode.integrate(start, x, outer)?;
    let at_zero = ode.integrate(x, 0.0, at_x)?;
    let exact = u_at_zero(a);
    // Project the unnormalised solution on the exact one; the weight makes value and
    // derivative comparable in size
    let w = 1.0 / a.abs().max(0.25);
    let ratio = (at_zero.y * exact.y + w * at_zero.dy * exact.dy)
        / (at_zero.y * at_zero.y + w * at_zero.dy * at_zero.dy);
    Ok(at_x.times(ratio, exact.ln_scale - at_zero.ln_scale))
}

/// `V(a, x)` for `x ≥ 0`.
fn v_positive(a: f64, x: f64) -> SpecialResult<Scaled> {
    if x >= ASYMPTOTIC_MIN {
        // DLMF 12.9.2
        let sum = asymptotic_sum(Complex64::new(0.5 - a, 0.0), Complex64::new(1.0, 0.0), x);
        if let Some((s, xds)) = sum {
            let (s, ds) = (s.re, xds.re / x);
            return Ok(Scaled {
                y: s,
                dy: (0.5 * x + (a - 0.5) / x) * s + ds,
                ln_scale: 0.25 * x * x + (a - 0.5) * x.ln() + 0.5 * (2.0 / PI).ln(),
            });
        }
    }
    Weber { sign: 1.0, a }.integrate(0.0, x, v_at_zero(a))
}

/// `U(a, x)` for every real `x`.
fn u_real(a: f64, x: f64) -> SpecialResult<Scaled> {
    if x >= 0.0 {
        return u_positive(a, x);
    }
    // U(a,-t) = -sin(πa) U(a,t) + π/Γ(1/2+a) V(a,t)   (DLMF 12.2.15)
    let t = -x;
    let sine = sin_cos_pi(a).0;
    let (sign, ln) = reciprocal_gamma(0.5 + a);
    let mut result = Scaled::ZERO;
    if sine != 0.0 {
        result = u_positive(a, t)?.times(-sine, 0.0);
    }
    if sign != 0.0 {
        result = result.plus(v_positive(a, t)?.times(sign, ln + PI.ln()));
    }
    Ok(result.mirrored())
}

/// `V(a, x)` for every real `x`.
fn v_real(a: f64, x: f64) -> SpecialResult<Scaled> {
    if x >= 0.0 {
        return v_positive(a, x);
    }
    // V(a,-t) = sin(πa) V(a,t) + cos(πa)/Γ(1/2-a) U(a,t), from DLMF 12.2.15-16 and the
    // reflection formula of Γ
    let t = -x;
    let (sine, cosine) = sin_cos_pi(a);
    let (sign, ln) = reciprocal_gamma(0.5 - a);
    let mut result = Scaled::ZERO;
    if sine != 0.0 {
        result = v_positive(a, t)?.times(sine, 0.0);
    }
    if cosine * sign != 0.0 {
        result = result.plus(u_positive(a, t)?.times(cosine * sign, ln));
    }
    Ok(result.mirrored())
}

fn check_arguments(name: &str, order: f64, x: f64) -> SpecialResult<()> {
    if order.is_nan() || x.is_nan() {
        return Err(SpecialError::DomainError(format!("NaN input to {name}")));
    }
    if order.is_infinite() || x.is_infinite() {
        return Err(SpecialError::DomainError(format!(
            "{name} needs a finite order and argument"
        )));
    }
    Ok(())
}

/// Parabolic cylinder function D_v(x) and its derivative.
///
/// The parabolic cylinder function D_v(x) = U(-v-1/2, x) is the solution of
/// d²y/dx² + (v + 1/2 - x²/4)y = 0 that decays for x → ∞.
///
/// # Arguments
///
/// * `v` - Order parameter
/// * `x` - Real argument
///
/// # Returns
///
/// * A tuple containing (D_v(x), D_v'(x))
///
/// # Errors
///
/// `DomainError` for NaN or infinite input; `ComputationError` if order and
/// argument are so large that the integration would not finish in reasonable time.
///
/// # Examples
///
/// ```
/// use scirs2_special::pbdv;
///
/// let (d, dp) = pbdv(1.0, 0.5).unwrap();
/// // D_1(x) = x exp(-x²/4)
/// assert!((d - 0.5 * (-0.0625_f64).exp()).abs() < 1e-15);
/// assert!((dp - 0.875 * (-0.0625_f64).exp()).abs() < 1e-15);
/// ```
pub fn pbdv(v: f64, x: f64) -> SpecialResult<(f64, f64)> {
    check_arguments("pbdv", v, x)?;
    Ok(u_real(-v - 0.5, x)?.unscaled())
}

/// Parabolic cylinder function V_v(x) and its derivative.
///
/// V_v(x) = V(-v-1/2, x) is the second solution of
/// d²y/dx² + (v + 1/2 - x²/4)y = 0; it grows like exp(x²/4) for x → ∞
/// (DLMF 12.2.20, same convention as SciPy's `pbvv`).
///
/// # Arguments
///
/// * `v` - Order parameter
/// * `x` - Real argument
///
/// # Returns
///
/// * A tuple containing (V_v(x), V_v'(x))
///
/// # Examples
///
/// ```
/// use scirs2_special::pbvv;
///
/// let (v, vp) = pbvv(1.7, 1.0).unwrap();
/// assert!((v + 0.560_975_532_230_422_1).abs() < 1e-14);
/// assert!((vp - 0.281_883_689_345_255_7).abs() < 1e-14);
/// ```
pub fn pbvv(v: f64, x: f64) -> SpecialResult<(f64, f64)> {
    check_arguments("pbvv", v, x)?;
    Ok(v_real(-v - 0.5, x)?.unscaled())
}

/// Compute a sequence of parabolic cylinder functions D_v(x) for v = 0, 1, ..., vmax.
///
/// # Arguments
///
/// * `vmax` - Maximum order (non-negative integer)
/// * `x` - Real argument
///
/// # Returns
///
/// * A tuple of two vectors containing (D_0(x)...D_vmax(x), D_0'(x)...D_vmax'(x))
///
/// # Examples
///
/// ```
/// use scirs2_special::pbdv_seq;
///
/// let (d_values, dp_values) = pbdv_seq(3, 0.5).unwrap();
/// println!("D_0(0.5) = {}, D_1(0.5) = {}, D_2(0.5) = {}, D_3(0.5) = {}",
///         d_values[0], d_values[1], d_values[2], d_values[3]);
/// ```
pub fn pbdv_seq(vmax: usize, x: f64) -> SpecialResult<(Vec<f64>, Vec<f64>)> {
    // The recurrence in v loses all digits for x² > 4v, so every order stands alone
    let pairs = (0..=vmax)
        .map(|v| pbdv(v as f64, x))
        .collect::<SpecialResult<Vec<_>>>()?;
    Ok(pairs.into_iter().unzip())
}

/// Compute a sequence of parabolic cylinder functions V_v(x) for v = 0, 1, ..., vmax.
///
/// # Arguments
///
/// * `vmax` - Maximum order (non-negative integer)
/// * `x` - Real argument
///
/// # Returns
///
/// * A tuple of two vectors containing (V_0(x)...V_vmax(x), V_0'(x)...V_vmax'(x))
///
/// # Examples
///
/// ```
/// use scirs2_special::pbvv_seq;
///
/// let (v_values, vp_values) = pbvv_seq(3, 0.5).unwrap();
/// println!("V_0(0.5) = {}, V_1(0.5) = {}, V_2(0.5) = {}, V_3(0.5) = {}",
///         v_values[0], v_values[1], v_values[2], v_values[3]);
/// ```
pub fn pbvv_seq(vmax: usize, x: f64) -> SpecialResult<(Vec<f64>, Vec<f64>)> {
    let pairs = (0..=vmax)
        .map(|v| pbvv(v as f64, x))
        .collect::<SpecialResult<Vec<_>>>()?;
    Ok(pairs.into_iter().unzip())
}

/// `ln Γ(re + i·im)` for `re > 0`, continuous in `im`.
fn ln_gamma_right(re: f64, im: f64) -> Complex64 {
    /// B_{2k} / (2k (2k-1)), k = 1, 2, ... (DLMF 5.11.1)
    const STIRLING: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
    ];
    let mut z = Complex64::new(re, im);
    let mut shift = Complex64::new(0.0, 0.0);
    while z.re < 12.0 {
        shift += z.ln();
        z.re += 1.0;
    }
    let inverse = z.inv();
    let square = inverse * inverse;
    let mut tail = Complex64::new(0.0, 0.0);
    for &c in STIRLING.iter().rev() {
        tail = tail * square + c;
    }
    (z - 0.5) * z.ln() - z + 0.5 * (2.0 * PI).ln() + tail * inverse - shift
}

/// The complex solution `E(a,x) = k^{-1/2} W(a,x) + i k^{1/2} W(a,-x)` for large `x > 0`
/// (DLMF 12.14.17-20), or `None` if its expansion does not reach rounding level.
fn e_asymptotic(a: f64, x: f64) -> Option<(Complex64, Complex64)> {
    let (s, xds) = asymptotic_sum(Complex64::new(0.5, a), Complex64::new(0.0, -1.0), x)?;
    let phase = 0.25 * x * x - a * x.ln() + 0.5 * ln_gamma_right(0.5, a).im + FRAC_PI_4;
    let wave = Complex64::from_polar((2.0 / x).sqrt(), phase);
    let slope = Complex64::new(-0.5 / x, 0.5 * x - a / x);
    Some((wave * s, wave * (slope * s + xds / x)))
}

/// `ln k`, `k = sqrt(1 + e^{2πa}) - e^{πa} = exp(-asinh e^{πa})` (DLMF 12.14.7).
fn ln_k(a: f64) -> f64 {
    if a > 100.0 {
        -(PI * a + LN_2)
    } else {
        -(PI * a).exp().asinh()
    }
}

/// Parabolic cylinder function W(a,x) and its derivative.
///
/// W(a,x) is the standard real solution of
/// d²W/dx² + (x²/4 - a)W = 0 (DLMF 12.14, same function as SciPy's `pbwa`).
///
/// # Arguments
///
/// * `a` - Parameter
/// * `x` - Real argument
///
/// # Returns
///
/// * A tuple containing (W(a,x), W'(a,x))
///
/// # Examples
///
/// ```
/// use scirs2_special::pbwa;
///
/// let (w, _) = pbwa(0.0, 0.0).unwrap();
/// // W(0,0) = 2^(-3/4) |Γ(1/4)/Γ(3/4)|^(1/2)
/// assert!((w - 1.022_765_672_113_168_7).abs() < 1e-14);
/// ```
pub fn pbwa(a: f64, x: f64) -> SpecialResult<(f64, f64)> {
    check_arguments("pbwa", a, x)?;
    let t = x.abs();
    let half_ln_k = 0.5 * ln_k(a);
    let select = |(e, de): (Complex64, Complex64)| {
        if x >= 0.0 {
            Scaled {
                y: e.re,
                dy: de.re,
                ln_scale: half_ln_k,
            }
        } else {
            Scaled {
                y: e.im,
                dy: -de.im,
                ln_scale: -half_ln_k,
            }
        }
    };
    if t >= ASYMPTOTIC_MIN {
        if let Some(pair) = e_asymptotic(a, t) {
            return Ok(select(pair).unscaled());
        }
    }

    let ode = Weber { sign: -1.0, a };
    if a > 0.5 && x > 0.0 {
        // W(a,x) decays from the origin to the turning point 2√a, so it is followed inwards
        let mut start = t.max(ASYMPTOTIC_MIN).max(3.0 * a.sqrt());
        loop {
            if let Some(pair) = e_asymptotic(a, start) {
                return Ok(ode.integrate(start, x, select(pair))?.unscaled());
            }
            start *= 1.1;
            if 0.25 * start * start > MAX_STEPS {
                return Err(too_large());
            }
        }
    }
    // DLMF 12.14.2-3
    let ln_ratio = ln_gamma_right(0.25, 0.5 * a).re - ln_gamma_right(0.75, 0.5 * a).re;
    let origin = initial(
        (1.0, 0.5 * ln_ratio - 0.75 * LN_2),
        (-1.0, -0.5 * ln_ratio - 0.25 * LN_2),
    );
    Ok(ode.integrate(0.0, x, origin)?.unscaled())
}

#[cfg(test)]
mod erf_based_order_tests {
    use super::pbdv;

    /// D_{-1} and D_{-2} (built on erfc / erfcx) against mpmath `pcfd` and its
    /// numerical derivative (25 digits).
    #[test]
    fn pbdv_negative_one_and_two_match_mpmath() {
        let cases: [(f64, f64, f64, f64, f64); 8] = [
            (
                -1.0,
                -1.5,
                4.105_366_735_275_280_6,
                -3.648_807_876_187_383_5,
                1e-14,
            ),
            (
                -1.0,
                0.5,
                0.823_268_218_178_030_05,
                -0.733_596_008_268_968_27,
                1e-14,
            ),
            (
                -1.0,
                2.0,
                0.155_013_076_597_330_83,
                -0.212_866_364_574_111_5,
                1e-14,
            ),
            (
                -1.0,
                10.0,
                1.375_303_588_825_587e-12,
                -7.011_425_920_836_085_6e-12,
                1e-13,
            ),
            (
                -2.0,
                -1.5,
                6.727_832_927_643_844,
                -9.151_241_431_008_163,
                1e-14,
            ),
            (
                -2.0,
                0.5,
                0.527_778_953_724_460_76,
                -0.691_323_479_746_914_9,
                1e-14,
            ),
            (
                -2.0,
                2.0,
                0.057_853_287_976_780_669,
                -0.097_159_788_620_550_158,
                1e-13,
            ),
            // D_{-2}(10) = D_0 - 10·D_{-1} cancels ~2 digits
            (
                -2.0,
                10.0,
                1.349_079_767_081_506_6e-13,
                -7.007_637_052_848_337e-13,
                1e-11,
            ),
        ];
        for &(v, x, d_ref, dp_ref, tol) in &cases {
            let (d, dp) = pbdv(v, x).expect("pbdv must succeed");
            assert!(
                ((d - d_ref) / d_ref).abs() < tol,
                "D_{v}({x}) = {d:e}, want {d_ref:e}"
            );
            assert!(
                ((dp - dp_ref) / dp_ref).abs() < tol,
                "D_{v}'({x}) = {dp:e}, want {dp_ref:e}"
            );
        }
    }
}
