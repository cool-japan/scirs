//! Double-precision kernels behind the modified Bessel functions `I` and `K`.
//!
//! * `K_ν(x)` is the trapezoidal sum of `½∫ exp(-x cosh t + νt) dt`
//!   (DLMF 10.32.9) over the real line, centred at the maximum of the
//!   integrand.  All terms are positive and the sum converges exponentially
//!   fast in the step (Trefethen & Weideman, SIAM Review 56, 2014), so that
//!   the relative error stays at rounding level for every order.
//! * `I_ν(x)`, `ν ≥ 0`, is its power series for small arguments.  For the
//!   others it follows from `K_ν`, `K_{ν+1}` and the ratio
//!   `I_{ν+1}/I_ν` (backward recurrence) through the Wronskian
//!   (DLMF 10.28.2); no subtraction occurs.
//! * `I₀, I₁, K₀, K₁` of a complex argument with `|arg z| ≤ π/4` serve the
//!   Kelvin functions.

use crate::gamma::real_kernels::{gammasgn_f64, lgamma_f64, rgamma_f64, sinpi};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_2_PI, PI};

/// Terms of the trapezoidal sums below this fraction of the largest are dropped.
const NEGLIGIBLE_LN: f64 = 40.0;

/// Longest backward recurrence for `I_{ν+1}/I_ν`.
const MAX_RECURRENCE: f64 = 5.0e7;

/// `m · exp(e)`; keeps values whose magnitude is outside the range of `f64`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scaled {
    pub m: f64,
    pub e: f64,
}

impl Scaled {
    fn new(m: f64, e: f64) -> Self {
        Self { m, e }
    }

    /// `m · exp(e + shift)`
    pub(crate) fn value(self, shift: f64) -> f64 {
        if self.m == 0.0 {
            return 0.0;
        }
        let half = (0.5 * (self.e + shift)).exp();
        self.m * half * half
    }

    fn plus(self, other: Self) -> Self {
        let e = self.e.max(other.e);
        Self::new(self.value(-e) + other.value(-e), e)
    }

    fn times(self, factor: f64) -> Self {
        Self::new(self.m * factor, self.e)
    }
}

/// `e^x K_ν(x)` for `x > 0`.
pub(crate) fn k_scaled(order: f64, x: f64) -> Scaled {
    let nu = order.abs();
    // The exponent x(1 - cosh t) + νt is largest at sinh t = ν/x
    let peak = (nu / x).asinh();
    let width = x.hypot(nu);
    let top = nu * peak - nu * nu / (width + x);
    let h = (0.7 / width.sqrt()).min(0.2);
    // Exponent relative to the maximum, written without cancellation:
    // -2 sinh²(s/2)·width + ν(s - sinh s), s = t - peak
    let relative = |s: f64| {
        let half = (0.5 * s).sinh();
        let odd = if s.abs() < 0.3 {
            let s2 = s * s;
            -s * s2 / 6.0
                * (1.0 + s2 / 20.0 * (1.0 + s2 / 42.0 * (1.0 + s2 / 72.0 * (1.0 + s2 / 110.0))))
        } else {
            s - s.sinh()
        };
        -2.0 * half * half * width + nu * odd
    };
    let mut sum = 1.0;
    for side in [-1.0, 1.0] {
        let mut j = 1.0;
        loop {
            let g = relative(side * j * h);
            if g < -NEGLIGIBLE_LN {
                break;
            }
            sum += g.exp();
            j += 1.0;
        }
    }
    Scaled::new(0.5 * h * sum, top)
}

/// Power series of `I_ν(x)` for `x > 0`; `ν` is not a negative integer.
fn i_series(nu: f64, x: f64) -> Scaled {
    let q = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 0.0;
    loop {
        k += 1.0;
        term *= q / (k * (k + nu));
        sum += term;
        if term.abs() <= 1e-17 * f64::abs(sum) && k + nu > 0.0 {
            break;
        }
    }
    if nu.abs() < 20.0 {
        let direct = (0.5 * x).powf(nu) * rgamma_f64(nu + 1.0);
        if direct.is_normal() && direct.abs() < 1e200 {
            return Scaled::new(sum * direct, 0.0);
        }
    }
    Scaled::new(
        sum * gammasgn_f64(nu + 1.0),
        nu * (0.5 * x).ln() - lgamma_f64(nu + 1.0),
    )
}

/// `e^{-x} I_ν(x)` for `x > 0`, `ν ≥ 0`.
fn i_scaled_nonnegative(nu: f64, x: f64) -> Scaled {
    if x <= 12.0 || 0.25 * x * x <= nu + 1.0 {
        let s = i_series(nu, x);
        return Scaled::new(s.m, s.e - x);
    }
    if 4.0 * nu * nu <= 8.0 * x && x > 25.0 {
        // DLMF 10.40.1; the terms fall from the start because 4ν² ≤ 8x
        let mu = 4.0 * nu * nu;
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut k = 0.0;
        while f64::abs(term) > 1e-17 && k < 60.0 {
            k += 1.0;
            let odd = 2.0 * k - 1.0;
            term *= -(mu - odd * odd) / (8.0 * k * x);
            sum += term;
        }
        return Scaled::new(sum / (2.0 * PI * x).sqrt(), 0.0);
    }
    // Contamination of the backward recurrence decays like exp(-(N²-ν²)/x) as long as N ≲ x
    let start = (nu * nu + 45.0 * x).sqrt() + 20.0;
    let steps = (start - nu).ceil().min(MAX_RECURRENCE);
    let mut ratio = 0.0;
    let mut j = steps;
    while j >= 1.0 {
        ratio = 1.0 / (2.0 * (nu + j) / x + ratio);
        j -= 1.0;
    }
    let denominator = k_scaled(nu + 1.0, x).plus(k_scaled(nu, x).times(ratio));
    Scaled::new(1.0 / (x * denominator.m), -denominator.e)
}

/// `e^{-x} I_ν(x)` for `x > 0` and every real order.
pub(crate) fn i_scaled(nu: f64, x: f64) -> Scaled {
    if nu >= 0.0 || nu == nu.floor() {
        return i_scaled_nonnegative(nu.abs(), x);
    }
    if x <= 2.0 {
        let s = i_series(nu, x);
        return Scaled::new(s.m, s.e - x);
    }
    // DLMF 10.27.2
    let k = k_scaled(nu, x);
    i_scaled_nonnegative(-nu, x).plus(Scaled::new(k.m, k.e - 2.0 * x).times(-FRAC_2_PI * sinpi(nu)))
}

/// `exp(-|x|·scaled) I_ν(x)` for real order and argument (NaN where it is complex).
pub(crate) fn i_real(nu: f64, x: f64, scaled: bool) -> f64 {
    if nu.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let whole = nu == nu.floor();
    if x == 0.0 {
        return if nu == 0.0 {
            1.0
        } else if nu > 0.0 || whole {
            0.0
        } else {
            f64::INFINITY * gammasgn_f64(nu + 1.0)
        };
    }
    if x < 0.0 {
        if !whole {
            return f64::NAN;
        }
        let odd = nu.abs() % 2.0 == 1.0;
        let mirrored = i_real(nu, -x, scaled);
        return if odd { -mirrored } else { mirrored };
    }
    if nu.is_infinite() {
        return if nu > 0.0 { 0.0 } else { f64::NAN };
    }
    if x.is_infinite() {
        return if scaled { 0.0 } else { f64::INFINITY };
    }
    i_scaled(nu, x).value(if scaled { 0.0 } else { x })
}

/// `exp(x·scaled) K_ν(x)` for real order and argument (NaN where it is complex).
pub(crate) fn k_real(nu: f64, x: f64, scaled: bool) -> f64 {
    if nu.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || nu.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    k_scaled(nu, x).value(if scaled { 0.0 } else { -x })
}

/// `e^{-z}(I₀(z), I₁(z))` for `|arg z| ≤ π/4`, `|z| ≥ 2`.
pub(crate) fn i01_complex_scaled(z: Complex64) -> (Complex64, Complex64) {
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    if z.norm() > 40.0 {
        // DLMF 10.40.1; the companion series is smaller by exp(-2 Re z)
        let expand = |mu: f64| {
            let (mut term, mut sum, mut k) = (one, one, 0.0);
            while term.norm() > 1e-17 && k < 60.0 {
                k += 1.0;
                let odd = 2.0 * k - 1.0;
                term *= -(mu - odd * odd) / (8.0 * k) / z;
                sum += term;
            }
            sum / (z * 2.0 * PI).sqrt()
        };
        return (expand(0.0), expand(4.0));
    }
    // Periodic trapezoidal rule on (1/π)∫₀^π exp(z cos θ) cos(nθ) dθ; its error is I_N(z)
    let n = (1.5 * z.norm()).ceil() + 40.0;
    let (mut s0, mut s1) = (zero, zero);
    let mut j = 0.0;
    while j <= n {
        let theta = PI * j / n;
        let half = (0.5 * theta).sin();
        let weight = if j == 0.0 || j == n { 0.5 } else { 1.0 };
        let value = (-z * 2.0 * half * half).exp() * weight;
        s0 += value;
        s1 += value * theta.cos();
        j += 1.0;
    }
    (s0 / n, s1 / n)
}

/// `e^{z}(K₀(z), K₁(z))` for `|arg z| ≤ π/4`, `|z| ≥ 2`.
pub(crate) fn k01_complex_scaled(z: Complex64) -> (Complex64, Complex64) {
    let h = (0.45 / z.norm().sqrt()).min(0.1);
    let mut s0 = Complex64::new(0.5, 0.0);
    let mut s1 = s0;
    let mut j = 1.0;
    loop {
        let t = j * h;
        let half = (0.5 * t).sinh();
        let g = z * (-2.0 * half * half);
        if g.re + t < -NEGLIGIBLE_LN {
            break;
        }
        let value = g.exp();
        s0 += value;
        s1 += value * t.cosh();
        j += 1.0;
    }
    (s0 * h, s1 * h)
}
