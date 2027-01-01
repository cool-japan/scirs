//! Double-precision kernels behind the real-argument Bessel functions `J` and `Y`.
//!
//! The public, generic entry points in [`super::first_kind`] and
//! [`super::second_kind`] convert their argument to `f64`, evaluate one of the
//! kernels below and convert the result back.
//!
//! # Integer orders
//!
//! `J₀`, `J₁`, `Jₙ`, `Y₀`, `Y₁` and `Yₙ` are evaluated by the Pure-Rust `libm`
//! crate, a port of the FreeBSD/musl routines: rational approximations on
//! `[0, 2]`, the asymptotic `P`/`Q` forms beyond, a stable forward recurrence
//! for `n ≤ x` and a continued fraction with backward recurrence for `n > x`.
//!
//! # Non-integer orders
//!
//! `J_ν(x)` uses three methods that are each numerically stable on their own
//! region:
//!
//! 1. **Power series** where its terms decrease from the start
//!    (`x²/4 ≤ ν + 1`, or `x ≤ 2` for negative orders), so that no
//!    cancellation occurs.
//! 2. **Hankel's asymptotic expansion** where its terms decrease from the
//!    start (`ν² ≤ 2x`) *and* reach rounding level before the series starts to
//!    diverge.
//! 3. **Miller's backward recurrence** everywhere else, normalised with the
//!    Neumann series `(x/2)^μ = Σ (μ+2k) Γ(μ+k)/k! · J_{μ+2k}(x)` on the
//!    fractional part `μ` of the order. Negative orders continue the same
//!    recurrence below `μ`, which is the stable direction there.

use crate::gamma::real_kernels::sinpi;
use scirs2_core::numeric::Float;
use std::f64::consts::{E, FRAC_PI_2, PI};

/// Orders up to this magnitude use `Γ(ν+1)` directly in the series prefactor;
/// larger ones switch to the logarithm of the gamma function.
const DIRECT_GAMMA_LIMIT: f64 = 160.0;

/// Safety bound on the number of power-series terms.
const SERIES_MAX_TERMS: u32 = 2000;

/// Safety bound on the number of Hankel-series terms.
const HANKEL_MAX_TERMS: u32 = 5000;

/// Relative size at which a Hankel term is considered negligible.
const HANKEL_TOLERANCE: f64 = 2.5e-17;

/// Largest intermediate term tolerated by the relaxed Hankel summation (it
/// bounds the cancellation error at about `1e-9`).
const HANKEL_RELAXED_LIMIT: f64 = 1.0e7;

/// Exponent by which `J` must have decayed at the starting order of Miller's
/// recurrence (`e⁻⁴⁰ ≈ 4e-18`).
const MILLER_DECAY: f64 = 40.0;

/// Upper bound on the recurrence length (about 0.1 s of work).
const MILLER_MAX_STEPS: f64 = 33_554_432.0;

/// Start value and rescaling threshold of the unnormalised recurrence.
const MILLER_TINY: f64 = 1.0e-250;
const MILLER_BIG: f64 = 1.0e250;

/// Exponent beyond which `e^{-t}` underflows and `e^{t}` overflows in `f64`.
const EXPONENT_LIMIT: f64 = 760.0;

/// Converts a generic float to `f64` (NaN when the conversion is impossible).
#[inline]
pub(crate) fn to_f64<F: Float>(x: F) -> f64 {
    x.to_f64().unwrap_or(f64::NAN)
}

/// Converts an `f64` result back to the caller's float type.
#[inline]
pub(crate) fn from_f64<F: Float>(value: f64) -> F {
    F::from(value).unwrap_or_else(F::nan)
}

/// `J₀(x)`.
#[inline]
pub(crate) fn j0(x: f64) -> f64 {
    libm::j0(x)
}

/// `J₁(x)`.
#[inline]
pub(crate) fn j1(x: f64) -> f64 {
    libm::j1(x)
}

/// `Jₙ(x)` for any integer order and real argument.
#[inline]
pub(crate) fn jn(n: i32, x: f64) -> f64 {
    libm::jn(n, x)
}

/// `Y₀(x)`; NaN outside `x > 0`.
#[inline]
pub(crate) fn y0(x: f64) -> f64 {
    if x > 0.0 {
        libm::y0(x)
    } else {
        f64::NAN
    }
}

/// `Y₁(x)`; NaN outside `x > 0`.
#[inline]
pub(crate) fn y1(x: f64) -> f64 {
    if x > 0.0 {
        libm::y1(x)
    } else {
        f64::NAN
    }
}

/// `Yₙ(x)` for any integer order; NaN outside `x > 0`.
#[inline]
pub(crate) fn yn(n: i32, x: f64) -> f64 {
    if x > 0.0 {
        libm::yn(n, x)
    } else {
        f64::NAN
    }
}

/// `Y_μ(x)` and `Y_{μ+1}(x)` for `|μ| ≤ 1/2` and `0 < x < ∞`.
///
/// `H⁽¹⁾_ν(x) = (2/πi) e^{-iνπ/2} ∫₀^∞ e^{ix cosh t} cosh(νt) dt` (DLMF 10.9.10), taken along
/// the path of steepest descent `cosh t = 1 + i sinh u tanh u`, which is `t = u + i gd(u)`.
/// The integrand is even and analytic in `u`, and the trapezoidal rule converges
/// exponentially for every x.
fn y_pair(mu: f64, x: f64) -> (f64, f64) {
    use scirs2_core::numeric::Complex64;
    let h = (0.5 / x.sqrt()).min(0.12);
    let mut sums = [Complex64::new(0.0, 0.0); 2];
    for k in 0..200_000 {
        let u = f64::from(k) * h;
        let decay = x * u.sinh() * u.tanh();
        if decay > 750.0 {
            break;
        }
        let t = Complex64::new(u, u.sinh().atan());
        let factor =
            Complex64::new(1.0, 1.0 / u.cosh()) * ((-decay).exp() * if k == 0 { 0.5 } else { 1.0 });
        let previous = sums[1].norm();
        let terms = [(t * mu).cosh() * factor, (t * (mu + 1.0)).cosh() * factor];
        sums[0] += terms[0];
        sums[1] += terms[1];
        if decay > 1.0 && terms[0].norm() + terms[1].norm() < 1e-18 * previous.min(sums[0].norm()) {
            break;
        }
    }
    let value = |nu: f64, sum: Complex64| {
        let turn = Complex64::new(0.0, x).exp()
            * Complex64::new(0.0, -FRAC_PI_2 * nu).exp()
            * Complex64::new(0.0, -2.0 * h / PI);
        (turn * sum).im
    };
    (value(mu, sums[0]), value(mu + 1.0, sums[1]))
}

/// `Y_ν(x)` for real order and `x ≥ 0`; NaN for `x < 0`, where it is complex.
pub(crate) fn yv(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() || x < 0.0 {
        return f64::NAN;
    }
    if nu == nu.trunc() && nu.abs() <= f64::from(i32::MAX) {
        return yn(nu as i32, x);
    }
    if x.is_infinite() {
        return 0.0;
    }
    if nu < -0.5 {
        // Y_{-ν} = sin(νπ) J_ν + cos(νπ) Y_ν (DLMF 10.4.6)
        let (sine, cosine) = (sinpi(-nu), sinpi(0.5 - nu));
        let first = if cosine == 0.0 {
            0.0
        } else {
            cosine * yv(-nu, x)
        };
        return first + sine * jv(-nu, x);
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    // Upward recurrence is stable for Y
    let steps = nu.round().max(0.0);
    let mu = nu - steps;
    let (mut lower, mut upper) = y_pair(mu, x);
    let mut k = 0.0;
    while k < steps {
        k += 1.0;
        (lower, upper) = (upper, 2.0 * (mu + k) / x * upper - lower);
        if !lower.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    lower
}

/// `J_ν(x)` for real order and real argument.
///
/// For a negative argument and a non-integer order the function is complex;
/// its real part `cos(πν) · J_ν(|x|)` is returned.
pub(crate) fn jv(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return f64::NAN;
    }
    if nu == nu.trunc() && nu.abs() <= f64::from(i32::MAX) {
        return libm::jn(nu as i32, x);
    }

    let magnitude = x.abs();
    let value = if magnitude == 0.0 {
        if nu > 0.0 {
            0.0
        } else {
            // (x/2)^ν / Γ(ν+1) diverges with the sign of 1/Γ(ν+1).
            sin_pi(-nu).signum() * f64::INFINITY
        }
    } else if magnitude.is_infinite() {
        0.0
    } else {
        jv_positive(nu, magnitude)
    };

    if x < 0.0 {
        value * cos_pi(nu)
    } else {
        value
    }
}

/// `sin(πt)` with the argument reduced before the multiplication by π.
fn sin_pi(t: f64) -> f64 {
    (PI * (t % 2.0)).sin()
}

/// `cos(πt)` with the argument reduced before the multiplication by π.
fn cos_pi(t: f64) -> f64 {
    (PI * (t % 2.0)).cos()
}

/// Exponent `t` of the bound `|J_ν(x)| ≤ (x/2)^ν / Γ(ν+1) ≤ e^{-t}` for
/// `ν > 0`; the same quantity measures the growth of `|J_{-ν}(x)|`.
fn order_exponent(order: f64, x: f64) -> f64 {
    let ratio = 2.0 * order / (E * x);
    if ratio > 1.0 {
        order * ratio.ln()
    } else {
        0.0
    }
}

/// `J_ν(x)` for finite `x > 0` and a non-integer (or out-of-`i32`) order.
fn jv_positive(nu: f64, x: f64) -> f64 {
    let series_region = if nu >= 0.0 {
        0.25 * x * x <= nu + 1.0
    } else {
        x <= 2.0
    };
    if series_region {
        return jv_series(nu, x);
    }

    // Far inside the evanescent region the result under- or overflows.
    if nu.abs() > x && order_exponent(nu.abs(), x) > EXPONENT_LIMIT {
        return if nu > 0.0 {
            0.0
        } else {
            sin_pi(-nu).signum() * f64::INFINITY
        };
    }

    if nu * nu <= 2.0 * x {
        if let Some(value) = jv_hankel(nu, x, true) {
            return value;
        }
    }
    if let Some(value) = jv_miller(nu, x) {
        return value;
    }
    // Argument too large for the recurrence: best effort, NaN if the
    // asymptotic series cannot deliver any reliable digit.
    jv_hankel(nu, x, false).unwrap_or(f64::NAN)
}

/// Power series `J_ν(x) = (x/2)^ν / Γ(ν+1) · Σ (-x²/4)^k / (k! (ν+1)_k)`.
fn jv_series(nu: f64, x: f64) -> f64 {
    let half = 0.5 * x;
    let prefactor = if nu.abs() <= DIRECT_GAMMA_LIMIT {
        half.powf(nu) / libm::tgamma(nu + 1.0)
    } else {
        let (log_gamma, sign) = libm::lgamma_r(nu + 1.0);
        f64::from(sign) * (nu * half.ln() - log_gamma).exp()
    };
    if prefactor == 0.0 || !prefactor.is_finite() {
        return prefactor;
    }

    // For a negative order the terms can still grow while k < -ν (the factor
    // ν + k passes through its smallest magnitude there).
    let guard = if nu < 0.0 { 1.0 - nu } else { 0.0 };
    let z = -half * half;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..=SERIES_MAX_TERMS {
        let kf = f64::from(k);
        term *= z / (kf * (nu + kf));
        sum += term;
        if kf > guard && term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    prefactor * sum
}

/// Hankel's asymptotic expansion
/// `J_ν(x) = √(2/(πx)) · (P cos χ − Q sin χ)`, `χ = x − (ν/2 + 1/4)π`.
///
/// In strict mode the result is returned only if the terms decrease
/// monotonically down to rounding level. The relaxed mode tolerates an
/// initial hump of the terms and accepts a reduced accuracy.
fn jv_hankel(nu: f64, x: f64, strict: bool) -> Option<f64> {
    let mu = 4.0 * nu * nu;
    let scale = 1.0 / (8.0 * x);
    let mut p = 1.0_f64;
    let mut q = 0.0_f64;
    let mut term = 1.0_f64;
    let mut previous = 1.0_f64;
    let mut largest = 1.0_f64;
    let mut converged = false;

    for k in 1..=HANKEL_MAX_TERMS {
        let odd = f64::from(2 * k - 1);
        term *= (mu - odd * odd) * scale / f64::from(k);
        let size = term.abs();
        if size > previous && (strict || odd * odd > mu) {
            // The asymptotic series has started to diverge.
            break;
        }
        largest = largest.max(size);
        if largest > HANKEL_RELAXED_LIMIT {
            break;
        }
        match k % 4 {
            1 => q += term,
            2 => p -= term,
            3 => q -= term,
            _ => p += term,
        }
        if size <= HANKEL_TOLERANCE * p.abs().max(q.abs()) {
            converged = true;
            break;
        }
        previous = size;
    }
    if !converged {
        return None;
    }

    // cos χ and sin χ from sin x, cos x and the reduced phase shift, so that
    // no accuracy is lost in x − (ν/2 + 1/4)π for large x.
    let shift = 0.5 * nu + 0.25;
    let (sin_shift, cos_shift) = (sin_pi(shift), cos_pi(shift));
    let (sin_x, cos_x) = x.sin_cos();
    let cos_chi = cos_x * cos_shift + sin_x * sin_shift;
    let sin_chi = sin_x * cos_shift - cos_x * sin_shift;
    Some((2.0 / (PI * x)).sqrt() * (p * cos_chi - q * sin_chi))
}

/// Order at which Miller's recurrence may start so that `J` has decayed by
/// `e^{-MILLER_DECAY}` relative to `order`, using Debye's exponent
/// `n·acosh(n/x) − √(n² − x²)` for `n > x`.
fn miller_start(order: f64, x: f64) -> f64 {
    let decay = |n: f64| {
        if n > x {
            n * (n / x).acosh() - (n * n - x * x).sqrt()
        } else {
            0.0
        }
    };
    let needed = decay(order) + MILLER_DECAY;
    let mut n = order.max(x) + 4.0;
    let mut step = 4.0;
    while decay(n) < needed {
        n += step;
        step *= 1.4;
    }
    2.0 * (0.5 * n).ceil()
}

/// Ratio `c_j / c_{j-1}` of the Neumann coefficients
/// `c_j = (μ + 2j) Γ(μ + j) / j!`.
fn neumann_ratio(mu: f64, j: f64) -> f64 {
    if j <= 1.0 {
        mu + 2.0
    } else {
        (mu + 2.0 * j) / (mu + 2.0 * j - 2.0) * (mu + j - 1.0) / j
    }
}

/// Miller's backward recurrence for a non-integer order and `x > 2`.
///
/// Returns `None` if the recurrence would be too long.
fn jv_miller(nu: f64, x: f64) -> Option<f64> {
    let base = nu.floor();
    let mu = nu - base;
    // Index (order μ + top) of the wanted value for a positive order.
    let top = base.max(0.0);
    // Steps below order μ needed for a negative order.
    let below = (-base).max(0.0);

    let start = miller_start(mu + top, x);
    if start + below > MILLER_MAX_STEPS {
        return None;
    }
    let start_index = start as u32;
    let top_index = top as u32;

    // f_k ∝ J_{μ+k}(x), generated downwards from f_{start+1} = 0.
    let mut upper = 0.0_f64;
    let mut current = MILLER_TINY;
    // d = c_j / c_{start/2} for the current even index k = 2j.
    let mut weight = 1.0_f64;
    let mut sum = weight * current;
    let mut wanted = 0.0_f64;

    for k in (0..start_index).rev() {
        let order = mu + f64::from(k + 1);
        let next = 2.0 * order / x * current - upper;
        upper = current;
        current = next;
        if k % 2 == 0 {
            weight /= neumann_ratio(mu, f64::from(k / 2 + 1));
            sum += weight * current;
        }
        if k == top_index {
            wanted = current;
        }
        if current.abs() > MILLER_BIG {
            current *= MILLER_TINY;
            upper *= MILLER_TINY;
            sum *= MILLER_TINY;
            wanted *= MILLER_TINY;
        }
    }

    // Σ c_j f_{2j} = (c_0 / weight) · sum must equal (x/2)^μ, c_0 = Γ(μ+1).
    let normalisation = (0.5 * x).powf(mu) * weight / (libm::tgamma(mu + 1.0) * sum);
    if below == 0.0 {
        return Some(wanted * normalisation);
    }

    // Negative order: continue the recurrence below μ.
    let mut higher = upper * normalisation;
    let mut value = current * normalisation;
    let mut order = mu;
    let steps = below as u32;
    for _ in 0..steps {
        let lower = 2.0 * order / x * value - higher;
        higher = value;
        value = lower;
        order -= 1.0;
        if !value.is_finite() {
            break;
        }
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative error with an absolute floor for values near zero.
    fn error(got: f64, want: f64) -> f64 {
        (got - want).abs() / want.abs().max(1e-3)
    }

    #[test]
    fn series_hankel_and_miller_agree_on_overlaps() {
        // The three methods are independent; where two of them are usable
        // they must agree to rounding level.
        for &(nu, x) in &[
            (0.3, 40.0),
            (1.5, 60.0),
            (2.5, 35.0),
            (-0.7, 50.0),
            (4.25, 90.0),
        ] {
            let hankel = jv_hankel(nu, x, true);
            let miller = jv_miller(nu, x);
            match (hankel, miller) {
                (Some(a), Some(b)) => {
                    assert!(error(a, b) < 5e-14, "ν={nu} x={x}: {a} vs {b}")
                }
                other => panic!("ν={nu} x={x}: missing value {other:?}"),
            }
        }
        for &(nu, x) in &[(8.5, 6.0), (20.25, 9.0), (3.5, 4.0)] {
            let series = jv_series(nu, x);
            let miller = jv_miller(nu, x);
            match miller {
                Some(b) => assert!(
                    (series - b).abs() <= 2e-14 * series.abs(),
                    "ν={nu} x={x}: {series} vs {b}"
                ),
                None => panic!("ν={nu} x={x}: recurrence unavailable"),
            }
        }
    }

    #[test]
    fn half_integer_orders_match_closed_forms() {
        for &x in &[0.3_f64, 1.7, 4.0, 9.5, 23.0, 77.0, 640.0] {
            let amplitude = (2.0 / (PI * x)).sqrt();
            let exact = [
                (0.5, amplitude * x.sin()),
                (-0.5, amplitude * x.cos()),
                (1.5, amplitude * (x.sin() / x - x.cos())),
                (-1.5, -amplitude * (x.cos() / x + x.sin())),
            ];
            for (nu, want) in exact {
                let got = jv(nu, x);
                assert!(
                    (got - want).abs() <= 4e-15 * amplitude.max(want.abs()),
                    "ν={nu} x={x}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn recurrence_relation_holds_across_regions() {
        // J_{ν-1}(x) + J_{ν+1}(x) = (2ν/x) J_ν(x)
        for &nu in &[0.37, 2.6, 7.75, 31.2, -4.4] {
            for &x in &[0.8, 3.0, 11.0, 26.0, 48.0, 300.0] {
                let left = jv(nu - 1.0, x) + jv(nu + 1.0, x);
                let right = 2.0 * nu / x * jv(nu, x);
                let scale = jv(nu - 1.0, x)
                    .abs()
                    .max(jv(nu + 1.0, x).abs())
                    .max(right.abs());
                assert!(
                    (left - right).abs() <= 2e-12 * scale,
                    "ν={nu} x={x}: {left} vs {right}"
                );
            }
        }
    }

    #[test]
    fn limits_and_special_arguments() {
        assert_eq!(jv(0.5, 0.0), 0.0);
        assert_eq!(jv(-0.5, 0.0), f64::INFINITY);
        assert_eq!(jv(-1.5, 0.0), f64::NEG_INFINITY);
        assert_eq!(jv(2.5, f64::INFINITY), 0.0);
        assert!(jv(f64::NAN, 1.0).is_nan());
        assert!(jv(0.5, f64::NAN).is_nan());
        assert_eq!(jv(1000.5, 100.0), 0.0);
        assert!(y0(0.0).is_nan());
        assert!(y1(-1.0).is_nan());
        assert!(yn(3, 0.0).is_nan());
    }
}
