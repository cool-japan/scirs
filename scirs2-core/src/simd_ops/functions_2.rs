//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

/// Lanczos approximation for gamma function (f32)
#[allow(dead_code)]
pub(super) fn lanczos_gamma_f32(z: f32) -> f32 {
    const G: f32 = 7.0;
    const SQRT_2PI: f32 = 2.5066282746310002;
    const LANCZOS_COEFFS: [f32; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let pi = std::f32::consts::PI;
        let sinpix = (pi * z).sin();
        if sinpix.abs() < 1e-10 {
            return f32::INFINITY;
        }
        return pi / (sinpix * lanczos_gamma_f32(1.0 - z));
    }
    let z_shifted = z - 1.0;
    let mut acc = LANCZOS_COEFFS[0];
    for (i, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        acc += coeff / (z_shifted + i as f32);
    }
    let t = z_shifted + G + 0.5;
    SQRT_2PI * acc * t.powf(z_shifted + 0.5) * (-t).exp()
}
/// Lanczos approximation for gamma function (f64)
#[allow(dead_code)]
pub(super) fn lanczos_gamma_f64(z: f64) -> f64 {
    const G: f64 = 7.0;
    const SQRT_2PI: f64 = 2.5066282746310002;
    const LANCZOS_COEFFS: [f64; 9] = [
        0.999999999999809932,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        let sinpix = (pi * z).sin();
        if sinpix.abs() < 1e-14 {
            return f64::INFINITY;
        }
        return pi / (sinpix * lanczos_gamma_f64(1.0 - z));
    }
    let z_shifted = z - 1.0;
    let mut acc = LANCZOS_COEFFS[0];
    for (i, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        acc += coeff / (z_shifted + i as f64);
    }
    let t = z_shifted + G + 0.5;
    SQRT_2PI * acc * t.powf(z_shifted + 0.5) * (-t).exp()
}
/// Digamma function (psi) - logarithmic derivative of gamma function (f32)
/// ψ(x) = d/dx ln(Γ(x)) = Γ'(x) / Γ(x)
#[allow(dead_code)]
pub(super) fn digamma_f32(mut x: f32) -> f32 {
    let pi = std::f32::consts::PI;
    if x.is_nan() {
        return f32::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { f32::INFINITY } else { f32::NAN };
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f32::NAN;
        }
        return digamma_f32(1.0 - x) - pi / (pi * x).tan();
    }
    let mut result = 0.0;
    while x < 6.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    result += x.ln() - 0.5 / x;
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    result -= 1.0 / (12.0 * x2);
    result += 1.0 / (120.0 * x4);
    result -= 1.0 / (252.0 * x6);
    result
}
/// Digamma function (psi) - logarithmic derivative of gamma function (f64)
/// ψ(x) = d/dx ln(Γ(x)) = Γ'(x) / Γ(x)
#[allow(dead_code)]
pub(super) fn digamma_f64(mut x: f64) -> f64 {
    let pi = std::f64::consts::PI;
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { f64::INFINITY } else { f64::NAN };
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        return digamma_f64(1.0 - x) - pi / (pi * x).tan();
    }
    let mut result = 0.0;
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    result += x.ln() - 0.5 / x;
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    let x8 = x4 * x4;
    let x10 = x8 * x2;
    let x12 = x8 * x4;
    result -= 1.0 / (12.0 * x2);
    result += 1.0 / (120.0 * x4);
    result -= 1.0 / (252.0 * x6);
    result += 1.0 / (240.0 * x8);
    result -= 5.0 / (660.0 * x10);
    result += 691.0 / (32760.0 * x12);
    result
}
/// Trigamma function ψ'(x) = d²/dx² ln(Γ(x)) for f32
///
/// Uses:
/// 1. Reflection formula for x < 0.5: ψ'(1-x) + ψ'(x) = π²/sin²(πx)
/// 2. Recurrence relation for small x: ψ'(x+1) = ψ'(x) - 1/x²
/// 3. Asymptotic expansion for large x
pub(super) fn trigamma_f32(mut x: f32) -> f32 {
    let pi = std::f32::consts::PI;
    if x.is_nan() {
        return f32::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 0.0 } else { f32::NAN };
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f32::NAN;
        }
        let sin_pix = (pi * x).sin();
        return (pi * pi) / (sin_pix * sin_pix) - trigamma_f32(1.0 - x);
    }
    let mut result = 0.0;
    while x < 6.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let x2 = x * x;
    let x3 = x2 * x;
    let x5 = x3 * x2;
    let x7 = x5 * x2;
    result += 1.0 / x;
    result += 1.0 / (2.0 * x2);
    result += 1.0 / (6.0 * x3);
    result -= 1.0 / (30.0 * x5);
    result += 1.0 / (42.0 * x7);
    result
}
/// Trigamma function ψ'(x) = d²/dx² ln(Γ(x)) for f64
///
/// Uses:
/// 1. Reflection formula for x < 0.5: ψ'(1-x) + ψ'(x) = π²/sin²(πx)
/// 2. Recurrence relation for small x: ψ'(x+1) = ψ'(x) - 1/x²
/// 3. Asymptotic expansion for large x (more terms for f64 precision)
pub(super) fn trigamma_f64(mut x: f64) -> f64 {
    let pi = std::f64::consts::PI;
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        let sin_pix = (pi * x).sin();
        return (pi * pi) / (sin_pix * sin_pix) - trigamma_f64(1.0 - x);
    }
    let mut result = 0.0;
    while x < 8.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let x2 = x * x;
    let x3 = x2 * x;
    let x5 = x3 * x2;
    let x7 = x5 * x2;
    let x9 = x7 * x2;
    let x11 = x9 * x2;
    result += 1.0 / x;
    result += 1.0 / (2.0 * x2);
    result += 1.0 / (6.0 * x3);
    result -= 1.0 / (30.0 * x5);
    result += 1.0 / (42.0 * x7);
    result -= 1.0 / (30.0 * x9);
    result += 5.0 / (66.0 * x11);
    result
}
/// Log-gamma function ln(Γ(x)) for f32
///
/// More numerically stable than gamma(x).ln() since it avoids overflow.
/// Uses Lanczos approximation: ln(Γ(z)) = ln(√(2π)) + (z-0.5)*ln(t) - t + ln(sum)
/// where t = z + g - 0.5
pub(super) fn ln_gamma_f32(z: f32) -> f32 {
    const G: f32 = 7.0;
    const LN_SQRT_2PI: f32 = 0.9189385332046727;
    const LANCZOS_COEFFS: [f32; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z.is_nan() {
        return f32::NAN;
    }
    if z.is_infinite() {
        return if z > 0.0 { f32::INFINITY } else { f32::NAN };
    }
    if z <= 0.0 && z == z.floor() {
        return f32::INFINITY;
    }
    if z < 0.5 {
        let pi = std::f32::consts::PI;
        let sinpiz = (pi * z).sin().abs();
        if sinpiz < 1e-10 {
            return f32::INFINITY;
        }
        return pi.ln() - sinpiz.ln() - ln_gamma_f32(1.0 - z);
    }
    let z_shifted = z - 1.0;
    let mut sum = LANCZOS_COEFFS[0];
    for (i, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        sum += coeff / (z_shifted + i as f32);
    }
    let t = z_shifted + G + 0.5;
    LN_SQRT_2PI + (z_shifted + 0.5) * t.ln() - t + sum.ln()
}
/// Log-gamma function ln(Γ(x)) for f64
///
/// More numerically stable than gamma(x).ln() since it avoids overflow.
/// Uses Lanczos approximation with higher precision coefficients.
pub(super) fn ln_gamma_f64(z: f64) -> f64 {
    const G: f64 = 7.0;
    const LN_SQRT_2PI: f64 = 0.9189385332046727;
    const LANCZOS_COEFFS: [f64; 9] = [
        0.999999999999809932,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z.is_nan() {
        return f64::NAN;
    }
    if z.is_infinite() {
        return if z > 0.0 { f64::INFINITY } else { f64::NAN };
    }
    if z <= 0.0 && z == z.floor() {
        return f64::INFINITY;
    }
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        let sinpiz = (pi * z).sin().abs();
        if sinpiz < 1e-14 {
            return f64::INFINITY;
        }
        return pi.ln() - sinpiz.ln() - ln_gamma_f64(1.0 - z);
    }
    let z_shifted = z - 1.0;
    let mut sum = LANCZOS_COEFFS[0];
    for (i, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        sum += coeff / (z_shifted + i as f64);
    }
    let t = z_shifted + G + 0.5;
    LN_SQRT_2PI + (z_shifted + 0.5) * t.ln() - t + sum.ln()
}
/// Error function erf(x) for f32
///
/// Delegates to [`crate::numeric::erf::erf_f32`] (`libm::erff`, < 1 ulp).
#[inline]
pub(super) fn erf_f32(x: f32) -> f32 {
    crate::numeric::erf::erf_f32(x)
}
/// Error function erf(x) for f64
///
/// Delegates to [`crate::numeric::erf::erf`] (`libm::erf`, < 1 ulp).
#[inline]
pub(super) fn erf_f64(x: f64) -> f64 {
    crate::numeric::erf::erf(x)
}
/// Complementary error function erfc(x) = 1 - erf(x) for f32
///
/// Delegates to [`crate::numeric::erf::erfc_f32`] (`libm::erfcf`, < 1 ulp relative).
#[inline]
pub(super) fn erfc_f32(x: f32) -> f32 {
    crate::numeric::erf::erfc_f32(x)
}
/// Complementary error function erfc(x) = 1 - erf(x) for f64
///
/// Delegates to [`crate::numeric::erf::erfc`] (`libm::erfc`, < 1 ulp relative).
#[inline]
pub(super) fn erfc_f64(x: f64) -> f64 {
    crate::numeric::erf::erfc(x)
}
/// Inverse error function erfinv(y) for f32
///
/// Delegates to [`crate::numeric::erf::erfinv_f32`] (evaluated in `f64`,
/// rounded once).  Domain: [-1, 1], returns x such that erf(x) = y.
#[inline]
pub(super) fn erfinv_f32(y: f32) -> f32 {
    crate::numeric::erf::erfinv_f32(y)
}
