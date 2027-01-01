//! Double-precision kernel behind the Airy functions of real and complex argument.
//!
//! With `ζ = ⅔ z^{3/2}`,
//!
//! ```text
//! Ai(z) = exp(-ζ)/π ∫₀^∞ exp(-√z t²) cos(t³/3) dt,   |arg z| < π     (DLMF 9.5.8)
//! ```
//!
//! is the integral along the path of steepest descent.  The trapezoidal rule
//! converges exponentially fast for it, and as long as `|arg z| ≤ 2π/3` its
//! terms hardly cancel.  All other values, those of `Bi` included, follow from
//! rotations of the argument by `2π/3` (DLMF 9.2.10-14); Maclaurin series
//! serve small arguments.

use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_6, PI};

/// Ai(0) = 3^(-2/3)/Γ(2/3)
const AI_0: f64 = 0.355_028_053_887_817_24;
/// -Ai'(0) = 3^(-1/3)/Γ(1/3)
const MINUS_AIP_0: f64 = 0.258_819_403_792_806_8;
/// √3
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Real arguments with a magnitude up to this use the Maclaurin series where it does not cancel.
const SERIES_LIMIT: f64 = 2.0;

/// Ai, Ai', Bi and Bi' of a real argument.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Airy {
    pub ai: f64,
    pub aip: f64,
    pub bi: f64,
    pub bip: f64,
}

/// `exp(ζ) (Ai(z), Ai'(z))` as a function of `√z`, for `|√z| ≥ 1`, `|arg √z| ≤ π/3`.
fn ai_scaled(root: Complex64) -> (Complex64, Complex64) {
    let h = (0.3 / root.norm().sqrt()).min(0.11);
    let mut sum = Complex64::new(0.5, 0.0);
    let mut second = Complex64::new(0.0, 0.0);
    let mut j = 1.0;
    loop {
        let t = j * h;
        let t2 = t * t;
        if root.re * t2 > 42.0 {
            break;
        }
        let value = (-root * t2).exp() * (t2 * t / 3.0).cos();
        sum += value;
        second += value * t2;
        j += 1.0;
    }
    let ai = sum * (h / PI);
    // Differentiating exp(-ζ) contributes -√z, the integrand -t²/(2√z)
    (ai, -root * ai - second * (h / PI) / (2.0 * root))
}

/// The Maclaurin solutions `f, g` with `f(0) = g'(0) = 1`, `f'(0) = g(0) = 0`, and `f', g'`
/// (DLMF 9.4.1-4).
fn maclaurin(z: Complex64) -> [Complex64; 4] {
    let cube = z * z * z;
    let one = Complex64::new(1.0, 0.0);
    let (mut tf, mut tg) = (one, z);
    let (mut f, mut g) = (tf, tg);
    // z f' and z g'
    let (mut df, mut dg) = (Complex64::new(0.0, 0.0), z);
    let mut n = 0.0;
    for _ in 0..200 {
        n += 3.0;
        tf *= cube / (n * (n - 1.0));
        tg *= cube / (n * (n + 1.0));
        f += tf;
        g += tg;
        df += tf * n;
        dg += tg * (n + 1.0);
        if (tf.norm() + tg.norm()) * n <= 1e-18 * (f.norm() + g.norm()) {
            break;
        }
    }
    if z.norm() == 0.0 {
        return [one, z, z, one];
    }
    [f, g, df / z, dg / z]
}

/// Ai, Ai' and the factor `exp(-ζ)` that belongs to them for real `x ≥ 0`, and Bi, Bi' with
/// the factor `exp(ζ)`.
pub(crate) fn airy_scaled_nonnegative(x: f64) -> (Airy, f64) {
    let zeta = 2.0 / 3.0 * x * x.sqrt();
    let (ai, aip) = if x < 1.0 {
        let s = airy_series(x);
        let grow = zeta.exp();
        (s.ai * grow, s.aip * grow)
    } else {
        let (a, d) = ai_scaled(Complex64::new(x.sqrt(), 0.0));
        (a.re, d.re)
    };
    let (bi, bip) = if x <= 9.0 {
        let s = airy_series(x);
        let decay = (-zeta).exp();
        (s.bi * decay, s.bip * decay)
    } else {
        // Bi(x) = 2 Re(e^{iπ/6} Ai(x e^{2πi/3}))
        let (a, d) = ai_scaled(Complex64::from_polar(x.sqrt(), FRAC_PI_3));
        (
            2.0 * (Complex64::from_polar(1.0, FRAC_PI_6) * a).re,
            2.0 * (Complex64::from_polar(1.0, 5.0 * FRAC_PI_6) * d).re,
        )
    };
    (Airy { ai, aip, bi, bip }, zeta)
}

fn airy_series(x: f64) -> Airy {
    let [f, g, df, dg] = maclaurin(Complex64::new(x, 0.0)).map(|v| v.re);
    Airy {
        ai: AI_0 * f - MINUS_AIP_0 * g,
        aip: AI_0 * df - MINUS_AIP_0 * dg,
        bi: SQRT_3 * (AI_0 * f + MINUS_AIP_0 * g),
        bip: SQRT_3 * (AI_0 * df + MINUS_AIP_0 * dg),
    }
}

/// Ai, Ai', Bi and Bi' for real `x`.
pub(crate) fn airy(x: f64) -> Airy {
    if x.is_nan() {
        return Airy {
            ai: x,
            aip: x,
            bi: x,
            bip: x,
        };
    }
    if (-SERIES_LIMIT..1.0).contains(&x) {
        return airy_series(x);
    }
    if x > 0.0 {
        if x == f64::INFINITY {
            return Airy {
                ai: 0.0,
                aip: 0.0,
                bi: x,
                bip: x,
            };
        }
        let (s, zeta) = airy_scaled_nonnegative(x);
        // Two half factors: the products stay finite as long as the results are
        let (decay, grow) = ((-0.5 * zeta).exp(), (0.5 * zeta).exp());
        return Airy {
            ai: s.ai * decay * decay,
            aip: s.aip * decay * decay,
            bi: s.bi * grow * grow,
            bip: s.bip * grow * grow,
        };
    }
    let t = -x;
    if t == f64::INFINITY {
        return Airy {
            ai: 0.0,
            aip: f64::NAN,
            bi: 0.0,
            bip: f64::NAN,
        };
    }
    // Ai(-t) = 2 Re(e^{-iπ/3} Ai(t e^{-iπ/3})), Bi(-t) = 2 Re(e^{iπ/6} Ai(t e^{-iπ/3}))
    let root = t.sqrt();
    let xi = 2.0 / 3.0 * t * root;
    let (a, d) = ai_scaled(Complex64::from_polar(root, -FRAC_PI_6));
    let wave = Complex64::from_polar(1.0, xi);
    let (a, d) = (a * wave, d * wave);
    let turn = |angle: f64, v: Complex64| 2.0 * (Complex64::from_polar(1.0, angle) * v).re;
    Airy {
        ai: turn(-FRAC_PI_3, a),
        aip: turn(FRAC_PI_3, d),
        bi: turn(FRAC_PI_6, a),
        bip: turn(5.0 * FRAC_PI_6, d),
    }
}

/// `(Ai(z), Ai'(z))` for complex `z`.
pub(crate) fn ai_pair(z: Complex64) -> (Complex64, Complex64) {
    let angle = z.arg().abs();
    let decays = angle < FRAC_PI_2;
    if z.norm() < if decays { 1.0 } else { 4.0 } {
        let [f, g, df, dg] = maclaurin(z);
        return (f * AI_0 - g * MINUS_AIP_0, df * AI_0 - dg * MINUS_AIP_0);
    }
    if angle <= 2.0 * FRAC_PI_3 + 1e-12 {
        let root = z.sqrt();
        let (a, d) = ai_scaled(root);
        let factor = (z * root * (-2.0 / 3.0)).exp();
        return (a * factor, d * factor);
    }
    // DLMF 9.2.14: Ai(z) = -(ω Ai(ωz) + ω² Ai(ω²z)), ω = e^{2πi/3}
    let w = Complex64::from_polar(1.0, 2.0 * FRAC_PI_3);
    let (a1, d1) = ai_pair(z * w);
    let (a2, d2) = ai_pair(z * w.conj());
    (-(w * a1 + w.conj() * a2), -(w.conj() * d1 + w * d2))
}

/// `(Bi(z), Bi'(z))` for complex `z`.
pub(crate) fn bi_pair(z: Complex64) -> (Complex64, Complex64) {
    if z.norm() < 4.0 {
        let [f, g, df, dg] = maclaurin(z);
        return (
            (f * AI_0 + g * MINUS_AIP_0) * SQRT_3,
            (df * AI_0 + dg * MINUS_AIP_0) * SQRT_3,
        );
    }
    // DLMF 9.2.10
    let w = Complex64::from_polar(1.0, 2.0 * FRAC_PI_3);
    let (a1, d1) = ai_pair(z * w);
    let (a2, d2) = ai_pair(z * w.conj());
    let p = Complex64::from_polar(1.0, FRAC_PI_6);
    let q = Complex64::from_polar(1.0, 5.0 * FRAC_PI_6);
    (p * a1 + p.conj() * a2, q * d1 + q.conj() * d2)
}

/// `(∫₀^x Ai, ∫₀^x Bi)` for real `x`.
pub(crate) fn integrals(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    if x.is_infinite() {
        return if x > 0.0 {
            (1.0 / 3.0, x)
        } else {
            (-2.0 / 3.0, 0.0)
        };
    }
    if x.abs() >= 12.0 {
        // y = y''/t and repeated integration by parts give, for J_n = ∫ y t^{-n},
        // J_n = y' t^{-n-1} + (n+1) y t^{-n-2} + (n+1)(n+2) J_{n+3}
        let w = airy(x);
        let tail = |y: f64, dy: f64| {
            if dy.is_infinite() {
                return dy;
            }
            let (mut factor, mut n, mut sum) = (1.0, 0.0, 0.0);
            for _ in 0..12 {
                sum += factor * (dy / x + (n + 1.0) * y / (x * x));
                factor *= (n + 1.0) * (n + 2.0) / (x * x * x);
                n += 3.0;
            }
            sum
        };
        // ∫₀^∞ Ai = 1/3, ∫_{-∞}^0 Ai = 2/3, ∫_{-∞}^0 Bi = 0 (DLMF 9.10.11-12)
        let limit = if x > 0.0 { 1.0 / 3.0 } else { -2.0 / 3.0 };
        return (limit + tail(w.ai, w.aip), tail(w.bi, w.bip));
    }
    // Integrate the Taylor series about the middle of short panels
    let panels = x.abs().ceil().max(1.0);
    let width = x / panels;
    let half = 0.5 * width;
    let (mut ia, mut ib) = (0.0, 0.0);
    let mut j = 0.0;
    while j < panels {
        let mid = (j + 0.5) * width;
        let w = airy(mid);
        let panel = |y: f64, dy: f64| {
            // t_n = c_n half^n, (n+1)(n+2) t_{n+2} = half²(mid t_n + half t_{n-1})
            let (mut before, mut even, mut odd) = (0.0, y, dy * half);
            let mut sum = even;
            let mut n = 0.0;
            while n < 40.0 {
                let next = half * half * (mid * even + half * before) / ((n + 1.0) * (n + 2.0));
                let after = half * half * (mid * odd + half * even) / ((n + 2.0) * (n + 3.0));
                sum += next / (n + 3.0);
                before = odd;
                even = next;
                odd = after;
                n += 2.0;
            }
            2.0 * half * sum
        };
        ia += panel(w.ai, w.aip);
        ib += panel(w.bi, w.bip);
        j += 1.0;
    }
    (ia, ib)
}

/// `k`-th negative zero of Ai (`first = 4k - 1`) or Bi (`first = 4k - 3`).
pub(crate) fn zero(second_kind: bool, k: usize) -> f64 {
    let index = 4.0 * k as f64 - if second_kind { 3.0 } else { 1.0 };
    let t = 3.0 * PI * index / 8.0;
    // DLMF 9.9.6, 9.9.10, 9.9.18
    let inverse = 1.0 / (t * t);
    let mut x = -t.powf(2.0 / 3.0)
        * (1.0 + inverse * (5.0 / 48.0 - inverse * (5.0 / 36.0 - inverse * 77125.0 / 82944.0)));
    if second_kind && k == 1 {
        x = -1.17;
    }
    for _ in 0..8 {
        let w = airy(x);
        let step = if second_kind {
            w.bi / w.bip
        } else {
            w.ai / w.aip
        };
        x -= step;
        if step.abs() <= 1e-15 * x.abs() {
            break;
        }
    }
    x
}
