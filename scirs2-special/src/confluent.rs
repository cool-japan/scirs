//! Double-precision kernels of the confluent hypergeometric functions `M(a, b, x)` = ₁F₁,
//! `U(a, b, x)` and of ₀F₁.

use crate::bessel::kernel::jv;
use crate::bessel::modified::kernel::i_scaled;
use crate::error::{SpecialError, SpecialResult};
use crate::gamma::real_kernels::{gammasgn_f64, lgamma_f64, rgamma_f64, sinpi};

/// `m · exp(e)`
#[derive(Clone, Copy, Debug)]
struct Scaled {
    m: f64,
    e: f64,
}

impl Scaled {
    fn new(m: f64, e: f64) -> Self {
        Scaled { m, e }
    }

    fn value(self) -> f64 {
        if self.m == 0.0 {
            return 0.0;
        }
        let half = (0.5 * self.e).exp();
        self.m * half * half
    }

    fn plus(self, other: Self) -> Self {
        let e = self.e.max(other.e);
        Scaled::new(
            self.m * (self.e - e).exp() + other.m * (other.e - e).exp(),
            e,
        )
    }
}

fn is_pole(b: f64) -> bool {
    b <= 0.0 && b == b.floor()
}

const BIG: f64 = 1e200;

/// Largest ratio of a term to the sum that is accepted as harmless.
const MILD: f64 = 30.0;

/// `M(a, b, x)` by its series, with `x M'(a, b, x)` in the same scale.  `None` if it cancels.
fn m_series(a: f64, b: f64, x: f64) -> Option<(f64, Scaled)> {
    let (mut term, mut sum, mut slope, mut largest) = (1.0, 1.0, 0.0, 1.0_f64);
    let mut e = 0.0;
    // From here on neither factor changes its sign
    let settled = (-a).max(-b).max(0.0);
    for k in 0..200_000 {
        let k = f64::from(k);
        let ratio = (a + k) * x / ((b + k) * (k + 1.0));
        term *= ratio;
        sum += term;
        slope += (k + 1.0) * term;
        largest = largest.max(term.abs());
        if term == 0.0
            || (k > settled && ratio.abs() < 0.9 && term.abs() * (k + 1.0) < 1e-18 * largest)
        {
            return (largest < MILD * f64::abs(sum)).then_some((slope, Scaled::new(sum, e)));
        }
        if largest > BIG {
            term /= BIG;
            sum /= BIG;
            slope /= BIG;
            largest /= BIG;
            e += BIG.ln();
        }
    }
    None
}

/// Polynomial case `a = −n` by the recurrence in `a` (DLMF 13.3.1), which is stable like the
/// one of the Laguerre polynomials.
fn m_polynomial(n: f64, b: f64, x: f64) -> Scaled {
    let (mut lower, mut upper) = (1.0, 1.0 - x / b);
    let mut e = 0.0;
    let mut k = 1.0;
    while k < n {
        (lower, upper) = (upper, ((b + 2.0 * k - x) * upper - k * lower) / (b + k));
        if upper.abs() > BIG {
            lower /= BIG;
            upper /= BIG;
            e += BIG.ln();
        }
        k += 1.0;
    }
    Scaled::new(upper, e)
}

/// `Σ (p)_s (q)_s / s! y^s`, a divergent series for small `y`; `None` if its terms do not fall
/// below the rounding error.
fn asymptotic_sum(p: f64, q: f64, y: f64) -> Option<f64> {
    let (mut term, mut sum, mut largest) = (1.0, 1.0, 1.0_f64);
    for s in 0..500 {
        let s = f64::from(s);
        let next = term * (p + s) * (q + s) / (s + 1.0) * y;
        if next.abs() >= f64::abs(term) && next.abs() < 1.0 && s > p.abs().max(q.abs()) {
            return None;
        }
        term = next;
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() < 1e-17 * f64::abs(sum) {
            return (largest < MILD * sum.abs()).then_some(sum);
        }
    }
    None
}

/// DLMF 13.7.2 for large positive `x`; the recessive part has the coefficient `cos πa` on the
/// positive axis.
fn m_asymptotic(a: f64, b: f64, x: f64) -> Option<Scaled> {
    let growing = asymptotic_sum(b - a, 1.0 - a, 1.0 / x)?;
    let (log_gamma, log_x) = (lgamma_f64(b), x.ln());
    let sign = gammasgn_f64(b);
    let first = if is_pole(a) {
        Scaled::new(0.0, 0.0)
    } else {
        Scaled::new(
            sign * gammasgn_f64(a) * growing,
            log_gamma - lgamma_f64(a) + x + (a - b) * log_x,
        )
    };
    if is_pole(b - a) {
        return Some(first);
    }
    let exponent = log_gamma - lgamma_f64(b - a) - a * log_x;
    if first.m != 0.0 && exponent < first.e - 45.0 {
        return Some(first);
    }
    let falling = asymptotic_sum(a, a - b + 1.0, -1.0 / x)?;
    Some(first.plus(Scaled::new(
        sign * gammasgn_f64(b - a) * sinpi(a + 0.5) * falling,
        exponent,
    )))
}

/// Integrates Kummer's equation `x w'' + (b − x) w' − a w = 0` by Taylor steps from the
/// neighbourhood of the origin.  For `x > 0` and `a ≠ 0, −1, …` the function is not recessive,
/// so that this direction is stable.
fn m_differential_equation(a: f64, b: f64, x: f64) -> Option<Scaled> {
    let mut z = 0.5 * x;
    let (slope, start) = loop {
        if let Some(found) = m_series(a, b, z) {
            break found;
        }
        z *= 0.5;
        if z < 1e-12 * x {
            return None;
        }
    };
    taylor_steps(a, b, (z, x), Scaled::new(start.m, start.e), slope / z)
}

/// Continues a solution of Kummer's equation between two points on the positive axis.  The
/// derivative is given in the scale of `start`.
fn taylor_steps(
    a: f64,
    b: f64,
    (mut z, x): (f64, f64),
    start: Scaled,
    mut dw: f64,
) -> Option<Scaled> {
    let (mut w, mut e) = (start.m, start.e);
    for _ in 0..200_000 {
        if z == x {
            return Some(Scaled::new(w, e));
        }
        // Local wave number from w = e^{z/2} z^{-b/2} v: v'' = (1/4 + (a − b/2)/z + …) v
        let rate = 0.5 + ((a - 0.5 * b).abs() / z).sqrt() + 0.5 * b.abs() / z;
        let step = (0.3 * z).min(2.0 / rate);
        let next = if (x - z).abs() <= step {
            x
        } else {
            z + step.copysign(x - z)
        };
        let h = next - z;
        // c_k h^k
        let (mut c0, mut c1) = (w, dw * h);
        let (mut value, mut derivative) = (c0 + c1, c1);
        for k in 0..200 {
            let k = f64::from(k);
            let c2 =
                h * (h * (k + a) * c0 - (k + 1.0) * (k + b - z) * c1) / (z * (k + 1.0) * (k + 2.0));
            value += c2;
            derivative += (k + 2.0) * c2;
            (c0, c1) = (c1, c2);
            if (c0.abs() + c1.abs()) * (k + 2.0) < 1e-18 * (value.abs() + derivative.abs()) {
                break;
            }
        }
        (w, dw, z) = (value, derivative / h, next);
        let size = w.abs().max(dw.abs());
        if size > BIG {
            w /= BIG;
            dw /= BIG;
            e += BIG.ln();
        }
    }
    None
}

fn no_convergence(name: &str) -> SpecialError {
    SpecialError::ConvergenceError(format!("{name}: no method applies to these arguments"))
}

/// `M(a, b, x) = ₁F₁(a; b; x)`, `b` not a pole.
pub(crate) fn hyp1f1(a: f64, b: f64, x: f64) -> SpecialResult<f64> {
    hyp1f1_times_exp(a, b, x, 0.0)
}

/// `e^c M(a, b, x)`, where only the product has to be representable.
pub(crate) fn hyp1f1_times_exp(a: f64, b: f64, x: f64, c: f64) -> SpecialResult<f64> {
    if a == 0.0 {
        return Ok(c.exp());
    }
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return Ok(f64::NAN);
    }
    if x == 0.0 {
        return Ok(c.exp());
    }
    if a == b {
        return Ok((x + c).exp());
    }
    if x.is_infinite() || a.is_infinite() || b.is_infinite() {
        return infinite_argument(a, b, x);
    }
    if let Some((_, value)) = m_series(a, b, x) {
        return Ok(Scaled::new(value.m, value.e + c).value());
    }
    if is_pole(a) {
        let value = m_polynomial(-a, b, x);
        return Ok(Scaled::new(value.m, value.e + c).value());
    }
    // Kummer's transformation e^x M(b − a, b, −x)
    let (a, positive, shift) = if x > 0.0 { (a, x, 0.0) } else { (b - a, -x, x) };
    let scaled = if a == 0.0 {
        Scaled::new(1.0, 0.0)
    } else if let Some((_, value)) = m_series(a, b, positive) {
        value
    } else if is_pole(a) {
        m_polynomial(-a, b, positive)
    } else {
        m_asymptotic(a, b, positive)
            .or_else(|| m_differential_equation(a, b, positive))
            .ok_or_else(|| no_convergence("hyp1f1"))?
    };
    Ok(Scaled::new(scaled.m, scaled.e + shift + c).value())
}

/// Limits for `x → ±∞` from DLMF 13.7.2.
fn infinite_argument(a: f64, b: f64, x: f64) -> SpecialResult<f64> {
    if a.is_infinite() || b.is_infinite() {
        return Err(SpecialError::DomainError(
            "hyp1f1: parameters must be finite".to_string(),
        ));
    }
    // Γ(b)/Γ(a) e^x x^{a−b} or Γ(b)/Γ(b − a) |x|^{-a}
    Ok(if x > 0.0 && !is_pole(a) {
        f64::INFINITY.copysign(gammasgn_f64(b) * gammasgn_f64(a))
    } else if x > 0.0 {
        // Leading term (a)_n / (b)_n x^n / n! with n = −a
        let even = a % 2.0 == 0.0;
        let sign = gammasgn_f64(b) * gammasgn_f64(b - a) * if even { 1.0 } else { -1.0 };
        f64::INFINITY.copysign(sign)
    } else if a > 0.0 || is_pole(b - a) {
        0.0
    } else {
        f64::INFINITY.copysign(gammasgn_f64(b) * gammasgn_f64(b - a))
    })
}

/// `U(a, b, x)` for `a > 0` and `x > 0` from the integral
/// `1/Γ(a) ∫₀^∞ e^{-xt} t^{a-1} (1+t)^{b-a-1} dt` (DLMF 13.4.4), whose integrand is positive.
fn u_integral(a: f64, b: f64, x: f64) -> Option<Scaled> {
    // ln of the integrand in t = exp(s − e^{-s}).  The second exponential cuts off the tail
    // t^a, which is long for small a.
    let log_integrand = |s: f64| {
        let cut = (-s).exp();
        let u = s - cut;
        let t = u.exp();
        a * u + (b - a - 1.0) * t.ln_1p() - x * t + cut.ln_1p()
    };
    // The maximum in ln t is the only positive root of x t² + (x + 1 − b) t − a
    let half = 0.5 * (b - 1.0 - x);
    let root = half.hypot((a * x).sqrt());
    let peak_t = if half > 0.0 {
        (half + root) / x
    } else {
        a / (root - half)
    };
    // Solve s − e^{-s} = ln t
    let target = peak_t.ln();
    let mut center = target.max(-(1.0 + target.abs()).ln());
    for _ in 0..50 {
        let cut = (-center).exp();
        center -= (center - cut - target) / (1.0 + cut);
    }
    let top = log_integrand(center);
    if !top.is_finite() {
        return None;
    }
    let sum = |h: f64, first: f64, stride: f64| {
        let mut total = 0.0;
        for direction in [1.0, -1.0] {
            let mut k = first;
            let mut previous = f64::NEG_INFINITY;
            loop {
                let log = log_integrand(center + direction * k * h) - top;
                if log < previous && log < -45.0 {
                    break;
                }
                total += log.exp();
                previous = log;
                k += stride;
                if k > 1e6 {
                    return f64::NAN;
                }
            }
        }
        total
    };
    let mut h = 0.25_f64.min(1.0 / (1.0 + a.max(b.abs())).sqrt());
    let mut total = 1.0 + sum(h, 1.0, 1.0);
    for _ in 0..8 {
        let previous = total * h;
        h *= 0.5;
        total += sum(h, 1.0, 2.0);
        if (total * h - previous).abs() <= 1e-14 * total * h {
            return Some(Scaled::new(total * h, top - lgamma_f64(a)));
        }
    }
    None
}

/// `U(−n, b, x)` as an explicit sum (DLMF 13.2.7).  `None` if it cancels or overflows.
fn u_polynomial(n: f64, b: f64, x: f64) -> Option<f64> {
    if n > 100.0 {
        return None;
    }
    // From the leading power xⁿ downwards
    let (mut factor, mut power_sum, mut largest) = (1.0, 0.0, 0.0_f64);
    let mut s = n;
    loop {
        let term = factor * x.powf(s);
        power_sum += term;
        largest = largest.max(f64::abs(term));
        if s == 0.0 {
            break;
        }
        // C(n, s−1)/C(n, s) = s/(n−s+1)
        factor *= -s / (n - s + 1.0) * (b + s - 1.0);
        s -= 1.0;
    }
    (power_sum.is_finite() && largest < MILD * f64::abs(power_sum)).then_some(power_sum)
}

/// `U(a, b, x)` for `a ≤ 0` by the recurrence DLMF 13.3.7.  U is the recessive solution for
/// `a → +∞`, so that the direction of decreasing a is stable.
fn u_recurrence(a: f64, b: f64, x: f64) -> Option<Scaled> {
    let (mut here, mut e, mut above, mut k) = if a == a.floor() {
        (1.0, 0.0, 0.0, 0.0)
    } else {
        let first = a - a.floor();
        let (u, v) = (u_integral(first, b, x)?, u_integral(first + 1.0, b, x)?);
        (u.m, u.e, v.m * (v.e - u.e).exp(), first)
    };
    let steps = (k - a).round();
    let mut done = 0.0;
    while done < steps {
        let below = (x + 2.0 * k - b) * here - k * (k - b + 1.0) * above;
        (above, here) = (here, below);
        if here.abs() > BIG {
            above /= BIG;
            here /= BIG;
            e += BIG.ln();
        }
        done += 1.0;
        k -= 1.0;
    }
    Some(Scaled::new(here, e))
}

fn u_scaled(a: f64, b: f64, x: f64) -> Option<Scaled> {
    if a > 0.0 {
        return u_integral(a, b, x);
    }
    if a == a.floor() {
        return match u_polynomial(-a, b, x) {
            Some(value) => Some(Scaled::new(value, 0.0)),
            None => u_recurrence(a, b, x),
        };
    }
    if b < 1.0 {
        // DLMF 13.2.40
        let u = u_scaled(a - b + 1.0, 2.0 - b, x)?;
        return Some(Scaled::new(u.m, u.e + (1.0 - b) * x.ln()));
    }
    let safe = 0.5 * b.max(2.0);
    if x >= safe {
        return u_recurrence(a, b, x);
    }
    // For small x the recurrence loses digits.  Here U grows towards the origin like x^{1−b},
    // so that the differential equation can be followed downwards.  U' = −a U(a+1, b+1, x)
    let start = u_recurrence(a, b, safe)?;
    let next = if a + 1.0 > 0.0 {
        u_integral(a + 1.0, b + 1.0, safe)?
    } else {
        u_recurrence(a + 1.0, b + 1.0, safe)?
    };
    let slope = -a * next.m * (next.e - start.e).exp();
    taylor_steps(a, b, (safe, x), start, slope)
}

/// `e^c U(a, b, x)` for finite `x > 0`, where only the product has to be representable.
pub(crate) fn hyperu_times_exp(a: f64, b: f64, x: f64, c: f64) -> SpecialResult<f64> {
    u_scaled(a, b, x)
        .map(|u| Scaled::new(u.m, u.e + c).value())
        .ok_or_else(|| no_convergence("hyperu"))
}

/// `U(a, b, x)` for `x ≥ 0`.
pub(crate) fn hyperu(a: f64, b: f64, x: f64) -> SpecialResult<f64> {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return Ok(f64::NAN);
    }
    if a.is_infinite() || b.is_infinite() {
        return Err(SpecialError::DomainError(
            "hyperu: parameters must be finite".to_string(),
        ));
    }
    if a == 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        return Ok(if a > 0.0 { 0.0 } else { f64::INFINITY });
    }
    if x == 0.0 {
        // DLMF 13.2.14-22
        if is_pole(a) {
            let n = -a;
            let mut product = 1.0;
            let mut k = 0.0;
            while k < n && product != 0.0 && f64::is_finite(product) {
                product *= -(b + k);
                k += 1.0;
            }
            return Ok(product);
        }
        return Ok(if b < 1.0 {
            let (top, bottom) = (1.0 - b, a - b + 1.0);
            if is_pole(bottom) {
                0.0
            } else {
                (lgamma_f64(top) - lgamma_f64(bottom)).exp() * gammasgn_f64(bottom)
            }
        } else {
            f64::INFINITY.copysign(gammasgn_f64(a))
        });
    }
    hyperu_times_exp(a, b, x, 0.0)
}

/// `₀F₁(; b; x)`, `b` not a pole.
pub(crate) fn hyp0f1(b: f64, x: f64) -> f64 {
    if b.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    let size = x.abs();
    if size < 1e4 {
        let (mut term, mut sum, mut largest) = (1.0, 1.0, 1.0_f64);
        for k in 0..2000 {
            let k = f64::from(k);
            let ratio = x / ((b + k) * (k + 1.0));
            term *= ratio;
            sum += term;
            largest = largest.max(term.abs());
            if k > -b && ratio.abs() < 0.9 && term.abs() < 1e-18 * largest {
                if largest < MILD * f64::abs(sum) && sum.is_finite() {
                    return sum;
                }
                break;
            }
        }
    }
    // DLMF 10.2.2, 10.25.2: Γ(b) |x|^{(1-b)/2} times I or J of order b − 1 at 2√|x|
    let argument = 2.0 * size.sqrt();
    if argument.is_infinite() {
        return f64::NAN;
    }
    let exponent = lgamma_f64(b) + 0.5 * (1.0 - b) * size.ln();
    let sign = gammasgn_f64(b);
    if x > 0.0 {
        sign * i_scaled(b - 1.0, argument).value(argument + exponent)
    } else {
        Scaled::new(sign * jv(b - 1.0, argument), exponent).value()
    }
}

/// `M(a, b, x) / Γ(b)`, which is entire in `b`.
pub(crate) fn hyp1f1_regularized(a: f64, b: f64, x: f64) -> SpecialResult<f64> {
    if !is_pole(b) {
        let scale = rgamma_f64(b);
        let value = hyp1f1(a, b, x)?;
        return Ok(value * scale);
    }
    // DLMF 13.2.5: (a)_{n+1} / (n+1)! x^{n+1} M(a + n + 1, n + 2, x) with n = −b
    let mut factor = 1.0;
    let mut k = 0.0;
    while k <= -b {
        factor *= (a + k) * x / (k + 1.0);
        k += 1.0;
    }
    if factor == 0.0 {
        return Ok(0.0);
    }
    Ok(factor * hyp1f1(a - b + 1.0, 2.0 - b, x)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: SpecialResult<f64>, want: f64) {
        let got = got.expect("defined");
        assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
    }

    #[test]
    fn tricomi_function_at_the_origin() {
        // DLMF 13.2.16-22: Γ(1 − b)/Γ(a − b + 1) for b < 1
        close(hyperu(1.5, -0.5, 0.0), 0.443_113_462_726_379);
        // (−1)ⁿ (b)_n
        close(hyperu(-3.0, -1.5, 0.0), -0.375);
        assert_eq!(hyperu(-3.0, -1.0, 0.0).expect("limit"), 0.0);
        assert_eq!(hyperu(0.5, 1.0, 0.0).expect("limit"), f64::INFINITY);
        assert_eq!(hyperu(-0.5, 2.0, 0.0).expect("limit"), f64::NEG_INFINITY);
    }

    #[test]
    fn limits_and_invalid_arguments() {
        assert_eq!(hyp1f1(0.0, 2.0, 1e300).expect("one"), 1.0);
        assert_eq!(hyp1f1(0.5, 2.0, f64::NEG_INFINITY).expect("limit"), 0.0);
        assert_eq!(hyp1f1(0.5, 2.0, 1e4).expect("overflow"), f64::INFINITY);
        // x³ has the coefficient (−3)₃/((2)₃ 3!) < 0
        assert_eq!(
            hyp1f1(-3.0, 2.0, f64::INFINITY).expect("limit"),
            f64::NEG_INFINITY
        );
        assert!(hyp1f1(0.5, f64::NAN, 1.0).expect("propagates").is_nan());
        assert!(hyperu(0.5, 1.0, f64::NAN).expect("propagates").is_nan());
        assert!(hyp0f1(1.0, f64::NAN).is_nan());
    }
}
