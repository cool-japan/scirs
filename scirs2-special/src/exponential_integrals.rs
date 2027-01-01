//! Kernels of the exponential, sine and cosine integrals
//!
//! Every function here is accurate to a few units of the last place, relative to the largest term
//! of its definition; next to a zero of the function the error is absolute. The domain is checked
//! by the callers.

use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_PI_2, PI};

const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

/// `exp(x) / x` without an overflow before the quotient itself overflows
fn exp_over(x: f64) -> f64 {
    let half = (0.5 * x).exp();
    half / x * half
}

/// `sum_{k = 1..} x^k / (k k!)`, taking every `step`-th term from `first` on
fn entire_part(x: f64, first: u32, step: u32) -> f64 {
    let mut power = 1.0; // x^k / k!
    let mut sum = 0.0;
    let mut k = 0;
    loop {
        k += 1;
        power *= x / f64::from(k);
        if k >= first && (k - first).is_multiple_of(step) {
            let term = power / f64::from(k);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() || k > 2000 {
                return sum;
            }
        }
    }
}

/// `E_1(x)` for x > 0
pub(crate) fn e1(x: f64) -> f64 {
    en(1, x)
}

/// `E_n(x) = int_1^inf exp(-x t) / t^n dt` for n >= 1 and x > 0, or x = 0 and n > 1
pub(crate) fn en(n: u32, x: f64) -> f64 {
    let order = f64::from(n);
    if x == 0.0 {
        return 1.0 / (order - 1.0);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x > 1.0 {
        // Continued fraction (DLMF 8.19.17 in its even form) by Lentz's method
        let mut b = x + order;
        let mut c = f64::MAX;
        let mut d = 1.0 / b;
        let mut fraction = d;
        for i in 1..1000 {
            let i = f64::from(i);
            let a = -i * (order - 1.0 + i);
            b += 2.0;
            d = 1.0 / (a * d + b);
            c = b + a / c;
            let change = c * d;
            fraction *= change;
            if (change - 1.0).abs() < 1e-16 {
                break;
            }
        }
        return fraction * (-x).exp();
    }
    // Power series (DLMF 8.19.8)
    let mut sum = if n == 1 {
        -x.ln() - EULER_GAMMA
    } else {
        1.0 / (order - 1.0)
    };
    let mut power = 1.0; // (-x)^i / i!
    for i in 1..200_u32 {
        power *= -x / f64::from(i);
        let term = if i + 1 == n {
            let harmonic: f64 = (1..n).map(|k| 1.0 / f64::from(k)).sum();
            power * (-x.ln() - EULER_GAMMA + harmonic)
        } else {
            -power / (f64::from(i) - (order - 1.0))
        };
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    sum
}

/// `Ei(x)`, the principal value, for x != 0
pub(crate) fn ei(x: f64) -> f64 {
    if x < 0.0 {
        -e1(-x)
    } else if x <= 40.0 {
        EULER_GAMMA + x.ln() + entire_part(x, 1, 1)
    } else if x == f64::INFINITY {
        x
    } else {
        exp_over(x) * asymptotic_factor(Complex64::new(x, 0.0)).re
    }
}

/// `sum k! / z^k`, for |z| >= 40, where the smallest term is below the rounding error
fn asymptotic_factor(z: Complex64) -> Complex64 {
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    for k in 1..40 {
        term = term * f64::from(k) / z;
        sum += term;
        if term.norm() < 1e-17 {
            break;
        }
    }
    sum
}

/// `Ei(z)` for z off the real axis with |Im z| <= pi, as it is for a logarithm
pub(crate) fn ei_strip(z: Complex64) -> Complex64 {
    let size = z.norm();
    if z.re > 40.0 {
        let half = (z * 0.5).exp();
        half / z * half * asymptotic_factor(z)
    } else if z.re > 0.0 || size <= 5.0 {
        let mut power = Complex64::new(1.0, 0.0);
        let mut sum = Complex64::new(0.0, 0.0);
        for k in 1..300 {
            let k = f64::from(k);
            power = power * z / k;
            let term = power / k;
            sum += term;
            if term.norm() < 1e-17 * sum.norm() {
                break;
            }
        }
        z.ln() + EULER_GAMMA + sum
    } else {
        let turn = if z.im >= 0.0 { PI } else { -PI };
        Complex64::new(0.0, turn) - e1_fraction(-z)
    }
}

/// `E_1(z)` by its continued fraction, for z away from the negative real axis
fn e1_fraction(z: Complex64) -> Complex64 {
    let one = Complex64::new(1.0, 0.0);
    let mut b = z + 1.0;
    let mut c = Complex64::new(1e300, 0.0);
    let mut d = one / b;
    let mut fraction = d;
    for i in 1..1000 {
        let i = f64::from(i);
        let a = -i * i;
        b += 2.0;
        d = one / (d * a + b);
        c = b + Complex64::new(a, 0.0) / c;
        let change = c * d;
        fraction *= change;
        if (change - one).norm() < 1e-16 {
            break;
        }
    }
    fraction * (-z).exp()
}

/// `(Si(x), Ci(x))` for x > 0
pub(crate) fn sine_cosine_integrals(x: f64) -> (f64, f64) {
    if x == f64::INFINITY {
        return (FRAC_PI_2, 0.0);
    }
    if x > 2.0 {
        // E_1(ix) = -Ci(x) + i (Si(x) - pi/2)
        let value = e1_fraction(Complex64::new(0.0, x));
        return (FRAC_PI_2 + value.im, -value.re);
    }
    let mut power = 1.0; // x^k / k!
    let (mut sine, mut cosine) = (0.0, 0.0);
    for k in 1..40_u32 {
        power *= x / f64::from(k);
        let term = power / f64::from(k);
        match k % 4 {
            1 => sine += term,
            2 => cosine -= term,
            3 => sine -= term,
            _ => cosine += term,
        }
        if term < 1e-18 {
            break;
        }
    }
    (sine, EULER_GAMMA + x.ln() + cosine)
}

/// `Shi(x)` for x > 0
pub(crate) fn shi(x: f64) -> f64 {
    if x <= 20.0 {
        entire_part(x, 1, 2)
    } else {
        0.5 * ei(x) + 0.5 * e1(x)
    }
}

/// `Chi(x)` for x > 0
pub(crate) fn chi(x: f64) -> f64 {
    if x <= 20.0 {
        EULER_GAMMA + x.ln() + entire_part(x, 2, 2)
    } else {
        0.5 * ei(x) - 0.5 * e1(x)
    }
}
