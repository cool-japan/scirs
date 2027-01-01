//! Real polylogarithm Li_s(x) for real order s and real −1 ≤ x ≤ 1.
//!
//! Shared by `logint::polylog` and the real-axis case of
//! `polylogarithm::polylogarithm`.
//!
//! Algorithms
//! ----------
//! * s ≤ −6, e^s < −x < 1: Li_s(x) = 2 Γ(1 − s) Re Σ_{j≥0} (ℓ − iπ(2j+1))^(s−1),
//!   ℓ = −ln|x| (the Hurwitz-type expansion about the poles of the
//!   Bose–Einstein form; no cancellation).
//! * Other non-positive integer s = −n: Li_{−n}(x) = x A_n(x) / (1 − x)^{n+1}
//!   with the Eulerian polynomial A_n (all terms positive for x > 0; for
//!   x < 0 only used for n < 6, where the alternation is harmless).
//! * s = 1: −ln(1 − x).
//! * x = −1: −η(s) (Dirichlet eta), x = 1: ζ(s) (s > 1).
//! * s = 2, x < −1: Li₂(x) = −π²/6 − ln²(−x)/2 − Li₂(1/x).
//! * −1 < x < 0, s ≥ 0: Li_s(x) = −Σ_{k≥0} (−1)^k |x|^{k+1}/(k+1)^s is an
//!   alternating series of a completely monotone sequence, summed with the
//!   Cohen–Villegas–Zagier acceleration (error ≈ 5.8^(−n) of the first term,
//!   all weights positive, so no cancellation).
//! * |x| ≤ 1/2, or s > 8: the defining series Σ x^k / k^s.
//! * −1 < x < −1/2, s < 0: the expansion about x = −1 in μ = ln(−x),
//!   Li_s(−e^μ) = −Σ_{k≥0} η(s−k) μ^k / k!   (entire in s, |μ| < π).
//! * 1/2 < x < 1: the expansion about x = 1 in μ = ln x,
//!   Li_s(e^μ) = Γ(1−s) (−μ)^(s−1) + Σ_{k≥0} ζ(s−k) μ^k / k!   (|μ| < 2π),
//!   using the crate's ζ on the whole real line.  For s within 0.05 of a
//!   positive integer n the two singular pieces Γ(1−s)(−μ)^(s−1) and
//!   ζ(s−n+1) μ^(n−1)/(n−1)! are combined analytically (the limit is the
//!   classical μ^(n−1)/(n−1)! (H_{n−1} − ln(−μ)) term), so there is no
//!   cancellation as s approaches an integer.

use super::kernels::{hurwitz_em, sinpi, zeta_f64, zeta_minus_pole};
use std::f64::consts::PI;

/// Euler's constant γ.
const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

/// Li_s(x) for real s and real x in [−1, 1].
///
/// Errors (as static messages) for x > 1 (complex result), x < −1 with
/// s ≠ 2 (not implemented), x = 1 with s ≤ 1 (divergent), s = −∞.
pub(crate) fn li_real(s: f64, x: f64) -> Result<f64, &'static str> {
    if s.is_nan() || x.is_nan() {
        return Ok(f64::NAN);
    }
    if x > 1.0 {
        return Err("polylog: x > 1 gives a complex value");
    }
    if x < -1.0 {
        if s == 2.0 && x.is_finite() {
            // Li₂(x) = −π²/6 − ln²(−x)/2 − Li₂(1/x), with −1 < 1/x < 0
            let l = (-x).ln();
            return Ok(-PI * PI / 6.0 - 0.5 * l * l - alternating(2.0, -1.0 / x));
        }
        if s == 2.0 && x == f64::NEG_INFINITY {
            return Ok(f64::NEG_INFINITY);
        }
        return Err("polylog: x < -1 is only implemented for s = 2 (real polylogarithm)");
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if s == f64::NEG_INFINITY {
        return Err("polylog: s = -inf");
    }
    if s == f64::INFINITY {
        // Li_∞(x) = x
        return Ok(x);
    }
    if x == 1.0 {
        return if s > 1.0 {
            Ok(zeta_f64(s))
        } else {
            Err("polylog: Li_s(1) diverges for s <= 1")
        };
    }
    if s <= NEGATIVE_ORDER_SUM && x < 0.0 && x > -1.0 && -(-x).ln() < -s {
        // (for |x| ≤ e^s the terms k^(−s) |x|^k of the defining series
        // decrease from k = 1 on, and the series below is used instead)
        return Ok(negative_order_sum(s, x));
    }
    if s <= 0.0 && s == s.floor() {
        if x == -1.0 {
            return Ok(-eta(s));
        }
        return Ok(eulerian(-s, x));
    }
    if s == 1.0 {
        return Ok(-(-x).ln_1p());
    }
    if x == -1.0 {
        return Ok(-eta(s));
    }
    if x < 0.0 && s >= 0.0 {
        return Ok(alternating(s, -x));
    }
    if x.abs() <= 0.5 || s > 8.0 {
        return Ok(direct(s, x));
    }
    if x < 0.0 {
        // s < 0 non-integer, −1 < x < −1/2
        return Ok(about_minus_one(s, x));
    }
    Ok(about_one(s, x))
}

/// At and below this order, Li_s(x) for −1 < x < 0 is computed by
/// [`negative_order_sum`] (the Eulerian polynomial and the series about
/// x = −1 both cancel catastrophically there: 2.4e-8 relative error for
/// Li_{−50}(−0.9) with the Eulerian polynomial).
const NEGATIVE_ORDER_SUM: f64 = -6.0;

/// Li_s(x) for s ≤ −6 and −1 < x < 0 with ln(1/|x|) < −s by
/// Li_s(e^μ) = Γ(1 − s) Σ_{k∈ℤ} (2πik − μ)^(s−1) (valid for Re s < 0) with
/// μ = ln|x| + iπ: the terms k and 1 − k are conjugate, so
/// Li_s(x) = 2 Γ(1 − s) Re Σ_{j≥0} z_j^(s−1), z_j = ℓ − iπ(2j + 1),
/// ℓ = −ln|x| > 0.  For s ≤ −6 the terms decay at least like (2j + 1)^(−7)
/// (≤ ~140 terms, a handful for large |s|) and carry the oscillation of
/// Li_s exactly, so nothing cancels beyond the conditioning of the function
/// itself.  Γ(1 − s)|z_0|^(s−1) is applied as one factor (through logs when
/// Γ(1 − s) alone overflows, s < −170, where the accuracy degrades to about
/// |ln Γ(1 − s)| ε).
fn negative_order_sum(s: f64, x: f64) -> f64 {
    let ell = -(-x).ln();
    let e = s - 1.0;
    let r0 = ell.hypot(PI);
    let mut sum = 0.0;
    let mut j = 0.0_f64;
    while j < 2000.0 {
        let im = -PI * (2.0 * j + 1.0);
        let r = ell.hypot(im);
        let theta = im.atan2(ell);
        let t = (r / r0).powf(e) * (e * theta).cos();
        sum += t;
        if j >= 1.0 && (r / r0).powf(e) <= 0.125 * f64::EPSILON * sum.abs() {
            break;
        }
        j += 1.0;
    }
    let g = crate::gamma::gamma(1.0 - s);
    let p = r0.powf(e);
    let pref = if g.is_finite() && p.is_normal() {
        g * p
    } else {
        (crate::gamma::gammaln(1.0 - s) + e * r0.ln()).exp()
    };
    2.0 * pref * sum
}

/// Dirichlet eta η(s) = (1 − 2^(1−s)) ζ(s).
fn eta(s: f64) -> f64 {
    if s == 1.0 {
        return std::f64::consts::LN_2;
    }
    let z = zeta_f64(s);
    if z == 0.0 {
        return 0.0;
    }
    -((1.0 - s) * std::f64::consts::LN_2).exp_m1() * z
}

/// Li_{−n}(x) = x A_n(x) / (1 − x)^(n+1), A_n the Eulerian polynomial.
fn eulerian(n: f64, x: f64) -> f64 {
    let n_us = n as usize;
    if n_us == 0 {
        return x / (1.0 - x);
    }
    // Eulerian numbers A(n, m), m = 0..n-1, by the standard recurrence
    let mut row = vec![1.0_f64];
    for k in 2..=n_us {
        let mut next = vec![0.0_f64; k];
        for (m, slot) in next.iter_mut().enumerate() {
            let left = if m < row.len() { row[m] } else { 0.0 };
            let right = if m >= 1 && m - 1 < row.len() {
                row[m - 1]
            } else {
                0.0
            };
            *slot = (m as f64 + 1.0) * left + (k as f64 - m as f64) * right;
        }
        row = next;
    }
    let mut poly = 0.0;
    for c in row.iter().rev() {
        poly = poly * x + c;
    }
    x * poly / (1.0 - x).powi(n_us as i32 + 1)
}

/// Li_s(−y) for 0 < y < 1 and s ≥ 0 (Cohen–Villegas–Zagier, Algorithm 1).
fn alternating(s: f64, y: f64) -> f64 {
    const N: i32 = 34;
    let mut d = (3.0 + 8.0_f64.sqrt()).powi(N);
    d = 0.5 * (d + 1.0 / d);
    let n = f64::from(N);
    let mut b = -1.0;
    let mut c = -d;
    let mut sum = 0.0;
    let mut y_pow = y;
    for k in 0..N {
        let kf = f64::from(k);
        c = b - c;
        // a_k = y^(k+1) / (k+1)^s
        sum += c * y_pow * (kf + 1.0).powf(-s);
        b = (kf + n) * (kf - n) * b / ((kf + 0.5) * (kf + 1.0));
        y_pow *= y;
    }
    // Σ (−1)^k a_k = sum / d, and Li_s(−y) = −Σ (−1)^k a_k
    -sum / d
}

/// Σ_{k≥1} x^k / k^s, for |x| ≤ 1/2 or s > 8.
fn direct(s: f64, x: f64) -> f64 {
    let mut sum = 0.0;
    let mut x_pow = 1.0;
    let mut k = 1.0_f64;
    let mut prev_abs = f64::INFINITY;
    while k < 1e6 {
        x_pow *= x;
        let term = x_pow * k.powf(-s);
        sum += term;
        let t_abs = term.abs();
        // stop once the terms decrease and the (geometric / integral) tail
        // bound is below one ulp
        let tail = t_abs * (x.abs() / (1.0 - x.abs()).max(1e-300)).min(k / (s - 1.0).max(1e-300));
        if t_abs <= prev_abs && tail <= 0.25 * f64::EPSILON * sum.abs() {
            break;
        }
        if x_pow == 0.0 {
            break;
        }
        prev_abs = t_abs;
        k += 1.0;
    }
    sum
}

/// Li_s(x) for −1 < x < −1/2 (used for non-integer s < 0):
/// Li_s(−e^μ) = −Σ_{k≥0} η(s−k) μ^k / k!.
fn about_minus_one(s: f64, x: f64) -> f64 {
    let mu = (-x).ln();
    let mut sum = 0.0;
    let mut mu_pow = 1.0; // μ^k / k!
    let mut k = 0.0;
    let mut small_run = 0;
    while k < 400.0 {
        let term = eta(s - k) * mu_pow;
        sum += term;
        if k > 2.0 && term.abs() <= 0.125 * f64::EPSILON * sum.abs() {
            small_run += 1;
            if small_run >= 2 {
                break;
            }
        } else {
            small_run = 0;
        }
        k += 1.0;
        mu_pow *= mu / k;
    }
    -sum
}

/// Li_s(x) for 1/2 < x < 1, s ≤ 8, s not a non-positive integer, s ≠ 1.
fn about_one(s: f64, x: f64) -> f64 {
    let mu = x.ln();
    let nearest = s.round();
    let delta = s - nearest;
    let int_like = nearest >= 1.0 && delta.abs() < 0.05;
    // index of the ζ term that carries the pole (ζ(s − k) with s − k ≈ 1)
    let k_pole = nearest - 1.0;

    let mut sum = 0.0;
    let mut mu_pow = 1.0; // μ^k / k!
    let mut k = 0.0;
    let mut small_run = 0;
    while k < 400.0 {
        if !(int_like && k == k_pole) {
            let term = zeta_f64(s - k) * mu_pow;
            sum += term;
            if k > s.max(0.0) + 2.0 && term.abs() <= 0.125 * f64::EPSILON * sum.abs() {
                small_run += 1;
                // ζ(s − k) can vanish at trivial zeros: require two in a row
                if small_run >= 2 {
                    break;
                }
            } else {
                small_run = 0;
            }
        }
        k += 1.0;
        mu_pow *= mu / k;
    }

    let singular = if int_like {
        singular_near_integer(nearest, delta, mu)
    } else {
        gamma_one_minus(s) * (-mu).powf(s - 1.0)
    };
    sum + singular
}

/// Γ(1 − s) for non-integer s (accurate reflection for s > 1).
fn gamma_one_minus(s: f64) -> f64 {
    if s < 1.0 {
        crate::gamma::gamma(1.0 - s)
    } else {
        // Γ(1 − s) Γ(s) = π / sin(π s)
        PI / (sinpi(s) * crate::gamma::gamma(s))
    }
}

/// Γ(1−s)(−μ)^(s−1) + ζ(s−n+1) μ^(n−1)/(n−1)! for s = n + δ, n ≥ 1
/// integer, |δ| < 0.05, combined without cancellation:
/// μ^(n−1) [ (ζ(1+δ) − 1/δ)/(n−1)! − expm1(ln F)/((n−1)! δ) ] with
/// ln F = ln(πδ/sin πδ) + δ ln(−μ) − (ln Γ(n+δ) − ln Γ(n)).
fn singular_near_integer(n: f64, delta: f64, mu: f64) -> f64 {
    let n_us = n as usize;
    let mut fact = 1.0; // (n−1)!
    let mut harmonic = 0.0; // H_{n−1}
    for j in 1..n_us {
        fact *= j as f64;
        harmonic += 1.0 / j as f64;
    }
    let l = (-mu).ln();
    let mu_pow = mu.powi(n_us as i32 - 1);
    if delta == 0.0 {
        return mu_pow * (harmonic - l) / fact;
    }
    // ln(πδ / sin πδ) = Σ_{k≥1} ζ(2k) δ^(2k) / k
    let d2 = delta * delta;
    let mut ln_sinc = 0.0;
    let mut d_pow = 1.0;
    for k in 1..=20 {
        d_pow *= d2;
        let term = zeta_f64(2.0 * k as f64) * d_pow / k as f64;
        ln_sinc += term;
        if term <= 0.125 * f64::EPSILON * ln_sinc {
            break;
        }
    }
    // ln Γ(n+δ) − ln Γ(n) = ψ(n) δ + Σ_{k≥2} (−1)^k ζ(k, n) δ^k / k
    let mut ln_gamma_ratio = (harmonic - EULER_GAMMA) * delta;
    let mut d_pow = -delta; // (−δ)^k
    for k in 2..=40 {
        d_pow *= -delta;
        let kf = k as f64;
        let zk = if n_us == 1 {
            zeta_f64(kf)
        } else {
            hurwitz_em(kf, kf - 1.0, n)
        };
        let term = zk * d_pow / kf;
        ln_gamma_ratio += term;
        if term.abs() <= 0.125 * f64::EPSILON * ln_gamma_ratio.abs() {
            break;
        }
    }
    let ln_f = ln_sinc + delta * l - ln_gamma_ratio;
    let zmp = zeta_minus_pole(1.0 + delta, delta);
    mu_pow * (zmp - ln_f.exp_m1() / delta) / fact
}
