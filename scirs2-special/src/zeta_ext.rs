//! Extended Zeta and L-Functions
//!
//! This module provides additional Riemann zeta, Dirichlet eta, Lerch transcendent,
//! and polygamma-related functions. The implementations use analytically continued
//! forms valid across the complex and real domains.

use crate::error::{SpecialError, SpecialResult};
use crate::zeta::{hurwitz_f64, zeta_f64};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

/// Riemann zeta function for real argument (f64 specialisation).
///
/// Computes ζ(s) for real s ≠ 1.  This is a convenience wrapper that returns
/// `f64` directly (no generic type parameter) and shares the double-precision
/// kernel of [`crate::zeta()`]: Euler–Maclaurin summation for s ≥ −1e-3, the
/// reflection formula below, exact values at the negative even integers
/// (trivial zeros).  Relative error ≤ 1e-14 for s ≥ −170.
///
/// # Arguments
///
/// * `s` - Real argument (s ≠ 1)
///
/// # Returns
///
/// * `Ok(f64)` – value of ζ(s) (`+inf` at the pole s = 1, NaN for NaN)
///
/// # Examples
///
/// ```
/// use scirs2_special::riemann_zeta;
/// use std::f64::consts::PI;
///
/// // ζ(2) = π²/6
/// let z2 = riemann_zeta(2.0).expect("riemann_zeta(2)");
/// assert!((z2 - PI * PI / 6.0).abs() < 4e-16);
///
/// // ζ(-1) = -1/12
/// let z_neg1 = riemann_zeta(-1.0).expect("riemann_zeta(-1)");
/// assert!((z_neg1 - (-1.0 / 12.0)).abs() < 1e-17);
/// ```
pub fn riemann_zeta(s: f64) -> SpecialResult<f64> {
    if s.is_nan() {
        // NaN in, NaN out (as `zeta`, `zetac` and SciPy)
        return Ok(f64::NAN);
    }
    Ok(zeta_f64(s))
}

/// Riemann zeta function for complex argument using Euler-Maclaurin.
///
/// Takes a complex number `s = (re, im)` and returns `(re, im)` of ζ(s).
/// Uses the Euler-Maclaurin formula (N ≥ (|s| + 30)/π direct terms plus up
/// to 15 Bernoulli corrections) for Re(s) > 0.  For Re(s) ≤ 0 the functional
/// equation is applied first.  Error ≤ 1e-13 · max(|ζ(s)|, 1) on the tested
/// grid (|Im s| ≤ 30, including the first non-trivial zero; mpmath
/// reference).
///
/// # Arguments
///
/// * `s` – Complex argument as `(real_part, imag_part)`
///
/// # Returns
///
/// * `Ok((f64, f64))` – Real and imaginary parts of ζ(s)
/// * `Err` – if inputs are non-finite
///
/// # Examples
///
/// ```
/// use scirs2_special::riemann_zeta_complex;
/// use std::f64::consts::PI;
///
/// // ζ(2+0i) = π²/6
/// let (re, im) = riemann_zeta_complex((2.0, 0.0)).expect("zeta(2+0i)");
/// assert!((re - PI * PI / 6.0).abs() < 4e-16);
/// assert!(im.abs() < 1e-10);
///
/// // ζ(2+3i) = 0.7980219851462757... − 0.1137443080529385...i (mpmath)
/// let (re, im) = riemann_zeta_complex((2.0, 3.0)).expect("zeta(2+3i)");
/// assert!((re - 0.7980219851462757).abs() < 1e-14);
/// assert!((im + 0.1137443080529385).abs() < 1e-14);
/// ```
pub fn riemann_zeta_complex(s: (f64, f64)) -> SpecialResult<(f64, f64)> {
    let (sigma, t) = s;
    if !sigma.is_finite() || !t.is_finite() {
        return Err(SpecialError::DomainError(
            "riemann_zeta_complex: non-finite argument".to_string(),
        ));
    }
    // Handle pure-real case exactly
    if t == 0.0 {
        let re = riemann_zeta(sigma)?;
        return Ok((re, 0.0));
    }
    // For Re(s) > 0, use direct Euler-Maclaurin on the complex series
    if sigma > 0.0 {
        zeta_complex_em(sigma, t)
    } else {
        // Functional equation for complex s:
        // ζ(s) = 2^s π^{s-1} sin(πs/2) Γ(1-s) ζ(1-s)
        let (re1, im1) = zeta_complex_em(1.0 - sigma, -t)?;
        // Compute the prefactor 2^s * π^{s-1} * sin(πs/2) * Γ(1-s) in complex arithmetic
        let prefactor = zeta_functional_prefactor(sigma, t, re1, im1)?;
        Ok(prefactor)
    }
}

/// (2j)! / B_2j for j = 1 ..= 15 (Euler–Maclaurin denominators).
const EM_DENOM: [f64; 15] = [
    12.0,
    -720.0,
    30240.0,
    -1209600.0,
    47900160.0,
    -1.892_437_580_318_379_2e9,
    7.47242496e10,
    -2.950_130_727_918_164_2e12,
    1.164_678_281_435_006_7e14,
    -4.597_978_722_407_472_6e15,
    1.815_210_540_194_354_7e17,
    -7.166_165_256_175_667e18,
    2.829_088_772_530_430e20,
    -1.116_879_492_500_044_6e22,
    4.409_263_514_185_467e23,
];

/// Euler-Maclaurin for complex ζ with Re(s) > 0 (s ≠ 1).
///
/// ζ(s) = Σ_{k=1}^{N} k^(−s) + N^(1−s)/(s−1) − N^(−s)/2
///        + Σ_j B_2j/(2j)! · s(s+1)…(s+2j−2) · N^(−s−2j+1),
/// with N ≥ (|s| + 30)/π so that the Bernoulli tail converges geometrically.
fn zeta_complex_em(sigma: f64, t: f64) -> SpecialResult<(f64, f64)> {
    let s = Complex64::new(sigma, t);
    let sm1 = Complex64::new(sigma - 1.0, t);
    if sm1.norm() < 1e-300 {
        return Ok((f64::INFINITY, 0.0));
    }
    let n_terms = ((s.norm() + 30.0) / PI).ceil().max(10.0);
    if !n_terms.is_finite() || n_terms > 1e7 {
        return Err(SpecialError::DomainError(
            "riemann_zeta_complex: |s| too large".to_string(),
        ));
    }
    let n = n_terms as usize;
    let mut sum = Complex64::new(0.0, 0.0);
    let mut b = Complex64::new(1.0, 0.0);
    for k in 1..=n {
        // k^(−s) = exp(−s ln k)
        b = (-s * (k as f64).ln()).exp();
        sum += b;
    }
    let w = n as f64;
    sum += b * w / sm1;
    sum -= b * 0.5;
    let mut rising = Complex64::new(1.0, 0.0);
    let mut k = 0.0;
    let mut wb = b;
    for d in EM_DENOM {
        rising *= s + k;
        wb /= w;
        let term = rising * wb / d;
        sum += term;
        if term.norm() <= 0.25 * f64::EPSILON * sum.norm() {
            break;
        }
        k += 1.0;
        rising *= s + k;
        wb /= w;
        k += 1.0;
    }
    Ok((sum.re, sum.im))
}

/// Apply functional equation prefactor for ζ(s) with Re(s) < 0.
fn zeta_functional_prefactor(
    sigma: f64,
    t: f64,
    zeta_1ms_re: f64,
    zeta_1ms_im: f64,
) -> SpecialResult<(f64, f64)> {
    // 2^s = exp(s * ln2) = exp((σ+it) ln2)
    let ln2 = std::f64::consts::LN_2;
    let two_s_mag = (sigma * ln2).exp();
    let two_s_re = two_s_mag * (t * ln2).cos();
    let two_s_im = two_s_mag * (t * ln2).sin();

    // π^{s-1} = exp((s-1) ln π)
    let ln_pi = PI.ln();
    let pi_s1_mag = ((sigma - 1.0) * ln_pi).exp();
    let pi_s1_re = pi_s1_mag * (t * ln_pi).cos();
    let pi_s1_im = pi_s1_mag * (t * ln_pi).sin();

    // 2^s * π^{s-1}
    let a_re = two_s_re * pi_s1_re - two_s_im * pi_s1_im;
    let a_im = two_s_re * pi_s1_im + two_s_im * pi_s1_re;

    // sin(πs/2) = sin(π(σ+it)/2) = sin(πσ/2)cosh(πt/2) + i cos(πσ/2)sinh(πt/2)
    let hs = PI * sigma / 2.0;
    let ht = PI * t / 2.0;
    let sin_re = hs.sin() * ht.cosh();
    let sin_im = hs.cos() * ht.sinh();

    let b_re = a_re * sin_re - a_im * sin_im;
    let b_im = a_re * sin_im + a_im * sin_re;

    // Γ(1-s) for real 1-sigma only (using the real gamma as approximation since t=0 handled above)
    // For t ≠ 0, use Stirling approximation for |Γ(1-σ-it)|
    let gamma_val = complex_gamma(1.0 - sigma, -t);

    let c_re = b_re * gamma_val.0 - b_im * gamma_val.1;
    let c_im = b_re * gamma_val.1 + b_im * gamma_val.0;

    let result_re = c_re * zeta_1ms_re - c_im * zeta_1ms_im;
    let result_im = c_re * zeta_1ms_im + c_im * zeta_1ms_re;

    Ok((result_re, result_im))
}

/// Complex gamma function Γ(x + iy) using Lanczos approximation.
fn complex_gamma(x: f64, y: f64) -> (f64, f64) {
    // Lanczos parameters (g=7)
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_10,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_07,
        -176.615_029_162_140_60,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_312_5e-7,
    ];
    if x < 0.5 {
        // Reflection: Γ(z)Γ(1-z) = π/sin(πz)
        let (g1_re, g1_im) = complex_gamma(1.0 - x, -y);
        // sin(πz) = sin(πx)cosh(πy) + i cos(πx)sinh(πy)
        let sin_re = (PI * x).sin() * (PI * y).cosh();
        let sin_im = (PI * x).cos() * (PI * y).sinh();
        let denom = sin_re * sin_re + sin_im * sin_im;
        if denom < 1e-300 {
            return (f64::INFINITY, 0.0);
        }
        // π / sin(πz)
        let inv_re = PI * sin_re / denom;
        let inv_im = -PI * sin_im / denom;
        // / Γ(1-z)
        let d2 = g1_re * g1_re + g1_im * g1_im;
        if d2 < 1e-300 {
            return (f64::INFINITY, 0.0);
        }
        let inv_g_re = g1_re / d2;
        let inv_g_im = -g1_im / d2;
        let re = inv_re * inv_g_re - inv_im * inv_g_im;
        let im = inv_re * inv_g_im + inv_im * inv_g_re;
        return (re, im);
    }
    // z' = z - 1
    let zr = x - 1.0;
    let zi = y;
    // Accumulate series
    let mut sum_re = C[0];
    let mut sum_im = 0.0_f64;
    for k in 1..9 {
        // z' + k = (zr + k, zi)
        let d = (zr + k as f64) * (zr + k as f64) + zi * zi;
        if d < 1e-300 {
            return (f64::INFINITY, 0.0);
        }
        sum_re += C[k] * (zr + k as f64) / d;
        sum_im -= C[k] * zi / d;
    }
    // t = z' + g + 0.5 = (zr + g + 0.5, zi)
    let tr = zr + G + 0.5;
    let ti = zi;
    // (t)^{z'+0.5} = exp((z'+0.5)*ln(t))
    let ln_t_mag = (tr * tr + ti * ti).sqrt().ln();
    let ln_t_arg = ti.atan2(tr);
    let pw_exp = (zr + 0.5) * ln_t_mag - zi * ln_t_arg;
    let pw_arg = (zr + 0.5) * ln_t_arg + zi * ln_t_mag;
    let t_pow_re = pw_exp.exp() * pw_arg.cos();
    let t_pow_im = pw_exp.exp() * pw_arg.sin();
    // exp(-t)
    let exp_t = (-tr).exp();
    let exp_t_re = exp_t * (-ti).cos();
    let exp_t_im = exp_t * (-ti).sin();
    // sqrt(2π) ≈ 2.506628274631
    let sqrt2pi = (2.0 * PI).sqrt();
    // Combine: sqrt(2π) * (sum) * t_pow * exp(-t)
    let te_re = t_pow_re * exp_t_re - t_pow_im * exp_t_im;
    let te_im = t_pow_re * exp_t_im + t_pow_im * exp_t_re;
    let result_re = sqrt2pi * (sum_re * te_re - sum_im * te_im);
    let result_im = sqrt2pi * (sum_re * te_im + sum_im * te_re);
    (result_re, result_im)
}

/// Dirichlet eta function η(s) = (1 - 2^{1-s}) ζ(s).
///
/// Also known as the alternating zeta function:
/// η(s) = ∑_{n=1}^∞ (-1)^{n-1} / n^s = 1 - 1/2^s + 1/3^s - …
///
/// Unlike ζ(s) the eta function is entire (no pole at s=1), where η(1) = ln 2.
///
/// # Arguments
///
/// * `s` – Real argument
///
/// # Returns
///
/// * `Ok(f64)` – value of η(s) (NaN for NaN)
///
/// # Examples
///
/// ```
/// use scirs2_special::dirichlet_eta;
/// use std::f64::consts::LN_2;
///
/// // η(1) = ln 2
/// let eta1 = dirichlet_eta(1.0).expect("eta(1)");
/// assert!((eta1 - LN_2).abs() < 1e-10);
///
/// // η(0) = 1/2
/// let eta0 = dirichlet_eta(0.0).expect("eta(0)");
/// assert!((eta0 - 0.5).abs() < 1e-10);
/// ```
pub fn dirichlet_eta(s: f64) -> SpecialResult<f64> {
    if s.is_nan() {
        // NaN in, NaN out (as `zeta`, `zetac` and SciPy)
        return Ok(f64::NAN);
    }
    // η(1) = ln 2 (removable singularity of (1 − 2^{1−s}) ζ(s))
    if s == 1.0 {
        return Ok(std::f64::consts::LN_2);
    }
    // η(0) = 1/2
    if s == 0.0 {
        return Ok(0.5);
    }
    if s == f64::INFINITY {
        return Ok(1.0);
    }
    // η(s) = (1 − 2^{1−s}) ζ(s).  The factor is −expm1((1 − s) ln 2), which
    // is relatively accurate next to s = 1, where it vanishes like
    // (s − 1) ln 2 and cancels the pole of ζ(s); both factors are relatively
    // accurate, hence so is the product.
    let z = zeta_f64(s);
    if z == 0.0 {
        // trivial zeros of ζ are zeros of η (and avoid 0 · ∞ for s ≪ 0)
        return Ok(0.0);
    }
    let factor = -((1.0 - s) * std::f64::consts::LN_2).exp_m1();
    Ok(factor * z)
}

/// Accelerated alternating series for η(s) with s > 0 using
/// Borwein's algorithm.
///
/// η(s) = ∑_{k=0}^∞ (-1)^k / (k+1)^s
///
/// This is kept for potential direct use but `dirichlet_eta` now uses
/// the relation η(s) = (1 - 2^{1-s}) ζ(s) which is simpler and more accurate.
#[allow(dead_code)]
fn eta_alternating(s: f64) -> SpecialResult<f64> {
    // The Dirichlet eta is Φ(-1, s, 1) = ∑ (-1)^k / (k+1)^s
    // which is lerch_phi_alternating with a=1 but offset by 1 in index.
    // η(s) = ∑_{n=1}^∞ (-1)^{n-1} / n^s = ∑_{k=0}^∞ (-1)^k / (k+1)^s
    lerch_phi_alternating(s, 1.0)
}

/// Lerch transcendent Φ(z, s, a).
///
/// Defined as:
/// Φ(z, s, a) = ∑_{n=0}^∞ z^n / (n + a)^s
///
/// This generalises the Hurwitz zeta (z=1) and the polylogarithm (a=1).
///
/// # Evaluation
///
/// * z = 1: the Hurwitz zeta function ζ(s, a) (same domain rules as
///   [`crate::hurwitz_zeta`]).
/// * a = 1: Li_s(z)/z with the crate's real polylogarithm (any |z| ≤ 1).
/// * z = −1: Borwein's acceleration of the alternating series (s > 0;
///   for s ≤ 0 only a = 1, i.e. the Dirichlet eta function, is implemented).
/// * otherwise |z| < 1: the defining series, summed until the geometric tail
///   bound is below one ulp.  For |z| so close to 1 that this needs more than
///   2·10⁶ terms (|z| ≳ 1 − 2e-5) an error is returned rather than a
///   truncated sum.
///
/// Relative error ≤ 1e-13 on the tested grid (mpmath reference).
///
/// # Arguments
///
/// * `z` – Base (real), |z| ≤ 1
/// * `s` – Exponent parameter (real)
/// * `a` – Shift parameter (real, a > 0)
///
/// # Returns
///
/// * `Ok(f64)` – value of Φ(z, s, a) (NaN if an argument is NaN)
/// * `Err` – if arguments are out of domain
///
/// # Examples
///
/// ```
/// use scirs2_special::lerch_phi;
/// use std::f64::consts::PI;
///
/// // Φ(1, 2, 1) = ζ(2) = π²/6
/// let phi = lerch_phi(1.0, 2.0, 1.0).expect("Phi(1,2,1)");
/// assert!((phi - PI * PI / 6.0).abs() < 4e-16);
///
/// // Φ(-1, 1, 1) = ln 2 (Dirichlet eta at s=1)
/// let phi2 = lerch_phi(-1.0, 1.0, 1.0).expect("Phi(-1,1,1)");
/// assert!((phi2 - std::f64::consts::LN_2).abs() < 2e-16);
///
/// // Φ(1, 2, 1/2) = ζ(2, 1/2) = π²/2
/// let phi3 = lerch_phi(1.0, 2.0, 0.5).expect("Phi(1,2,1/2)");
/// assert!((phi3 - PI * PI / 2.0).abs() < 4e-15);
/// ```
pub fn lerch_phi(z: f64, s: f64, a: f64) -> SpecialResult<f64> {
    if z.is_nan() || s.is_nan() || a.is_nan() {
        // NaN in, NaN out (as the rest of the zeta family and SciPy)
        return Ok(f64::NAN);
    }
    if a <= 0.0 {
        return Err(SpecialError::DomainError(
            "lerch_phi: a must be positive".to_string(),
        ));
    }
    if z == 1.0 {
        // Reduces to Hurwitz zeta: Φ(1, s, a) = ζ(s, a)
        return hurwitz_f64(s, a).map_err(|e| SpecialError::DomainError(e.message().to_string()));
    }
    if z.abs() > 1.0 {
        return Err(SpecialError::DomainError(
            "lerch_phi: |z| must be <= 1".to_string(),
        ));
    }
    // a = 1: Φ(z, s, 1) = Li_s(z)/z, accurate for every |z| <= 1
    if a == 1.0 && z != 0.0 {
        return crate::zeta::li_real(s, z)
            .map(|li| li / z)
            .map_err(|msg| SpecialError::DomainError(msg.to_string()));
    }
    // For z = -1, use Borwein's acceleration of the alternating series
    // Φ(-1, s, a) = ∑_{n=0}^∞ (-1)^n / (n+a)^s, valid (and accurate to
    // ~1e-15) for s > 0, where (n+a)^{-s} is completely monotone.  For a = 1
    // this is the Dirichlet eta function, which is available for every s.
    if z == -1.0 {
        if a == 1.0 {
            return dirichlet_eta(s);
        }
        if s <= 0.0 {
            return Err(SpecialError::DomainError(
                "lerch_phi: z = -1 with s <= 0 is only implemented for a = 1".to_string(),
            ));
        }
        return lerch_phi_alternating(s, a);
    }
    // Direct summation for |z| < 1, until the geometric bound of the
    // remaining tail, |term| · |z| / (1 − |z|), is below the tolerance.
    const MAX_DIRECT_TERMS: usize = 2_000_000;
    let tail_factor = z.abs() / (1.0 - z.abs());
    let mut sum = 0.0_f64;
    let mut z_pow = 1.0_f64; // z^n
    for n in 0..MAX_DIRECT_TERMS {
        let term = z_pow / (n as f64 + a).powf(s);
        sum += term;
        z_pow *= z;
        if z_pow == 0.0 {
            return Ok(sum);
        }
        // for s < 0 the terms grow polynomially before they decay; only stop
        // once the geometric factor dominates
        let n_f = n as f64 + a;
        let shrinking = s >= 0.0 || (n_f + 1.0) * z.abs().ln().abs() > -s;
        if shrinking && term.abs() * tail_factor <= 0.25 * f64::EPSILON * sum.abs() {
            return Ok(sum);
        }
    }
    Err(SpecialError::ConvergenceError(format!(
        "lerch_phi: series did not converge for z = {z} (|z| too close to 1)"
    )))
}

/// Euler acceleration for alternating Lerch Φ(-1, s, a) = ∑_{n=0}^∞ (-1)^n / (n+a)^s.
///
/// Uses P. Borwein's algorithm (2000) based on Chebyshev-like weights
/// for robust convergence of alternating series.
fn lerch_phi_alternating(s: f64, a: f64) -> SpecialResult<f64> {
    // Borwein's algorithm for alternating series acceleration.
    // Reference: Peter Borwein, "An Efficient Algorithm for the Riemann Zeta Function", 2000.
    //
    // For the series S = ∑_{k=0}^∞ (-1)^k * b_k where b_k = 1/(k+a)^s:
    //
    // 1. Compute partial sums of binomial coefficients:
    //    d_k = ∑_{j=0}^{k} C(n, j)  for k = 0, ..., n
    //    where d_n = 2^n.
    //
    // 2. S ≈ (-1/d_n) * ∑_{k=0}^{n} (-1)^k * (d_k - d_n) * b_k
    //
    // This converges as O(((sqrt(2)-1)/(sqrt(2)+1))^n) ~ O(0.172^n).

    let n: usize = 50; // 50 terms gives ~30 digits of accuracy

    // Step 1: compute d_k = ∑_{j=0}^{k} C(n, j) for k = 0..n
    // We build this incrementally: d_0 = C(n,0) = 1,
    // d_{k+1} = d_k + C(n, k+1), with C(n, k+1) = C(n, k) * (n-k) / (k+1).
    let mut d_vals = Vec::with_capacity(n + 1);
    let mut binom = 1.0_f64; // C(n, 0) = 1
    d_vals.push(binom); // d_0 = 1
    for k in 0..n {
        binom *= (n - k) as f64 / (k + 1) as f64;
        let d_prev = d_vals[k];
        d_vals.push(d_prev + binom);
    }
    let d_n = d_vals[n]; // = 2^n

    // Step 2: compute the accelerated sum
    let mut sum = 0.0_f64;
    for k in 0..=n {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let weight = d_vals[k] - d_n; // always non-positive
        let b_k = 1.0 / (k as f64 + a).powf(s);
        sum += sign * weight * b_k;
    }

    Ok(-sum / d_n)
}

// Private helper: wraps gamma::polygamma for use in this module's tests.
#[allow(dead_code)]
fn polygamma_local(n: u32, x: f64) -> f64 {
    crate::gamma::polygamma(n, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::{LN_2, PI};

    #[test]
    fn test_riemann_zeta_known_values() {
        // ζ(2) = π²/6
        let z2 = riemann_zeta(2.0).expect("zeta(2)");
        assert_relative_eq!(z2, PI * PI / 6.0, epsilon = 1e-8);

        // ζ(4) = π⁴/90
        let z4 = riemann_zeta(4.0).expect("zeta(4)");
        assert_relative_eq!(z4, PI.powi(4) / 90.0, epsilon = 1e-8);

        // ζ(3) ≈ 1.2020569 (Apéry's constant)
        let z3 = riemann_zeta(3.0).expect("zeta(3)");
        assert_relative_eq!(z3, 1.2020569031595942_f64, epsilon = 1e-8);
    }

    #[test]
    fn test_riemann_zeta_negative() {
        // ζ(-1) = -1/12
        let z_neg1 = riemann_zeta(-1.0).expect("zeta(-1)");
        assert_relative_eq!(z_neg1, -1.0 / 12.0, epsilon = 1e-7);

        // ζ(-3) = 1/120
        let z_neg3 = riemann_zeta(-3.0).expect("zeta(-3)");
        assert_relative_eq!(z_neg3, 1.0 / 120.0, epsilon = 1e-7);

        // Trivial zeros: ζ(-2) = ζ(-4) = 0
        let z_neg2 = riemann_zeta(-2.0).expect("zeta(-2)");
        assert_relative_eq!(z_neg2, 0.0, epsilon = 1e-15);
        let z_neg4 = riemann_zeta(-4.0).expect("zeta(-4)");
        assert_relative_eq!(z_neg4, 0.0, epsilon = 1e-15);
    }

    #[test]
    fn test_riemann_zeta_pole() {
        let z1 = riemann_zeta(1.0).expect("zeta(1) pole");
        assert!(z1.is_infinite());
    }

    #[test]
    fn test_riemann_zeta_large_s() {
        // ζ(s) → 1 as s → ∞
        let z50 = riemann_zeta(50.0).expect("zeta(50)");
        assert!((z50 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_riemann_zeta_complex_real_axis() {
        // Should match real version on the real axis
        let (re, im) = riemann_zeta_complex((2.0, 0.0)).expect("zeta_complex(2)");
        assert_relative_eq!(re, PI * PI / 6.0, epsilon = 1e-6);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_riemann_zeta_complex_nontrivial() {
        // ζ(2+3i) should be finite and well-defined
        let (re, im) = riemann_zeta_complex((2.0, 3.0)).expect("zeta_complex(2+3i)");
        assert!(re.is_finite());
        assert!(im.is_finite());
    }

    #[test]
    fn test_dirichlet_eta_special_values() {
        // η(1) = ln 2
        let eta1 = dirichlet_eta(1.0).expect("eta(1)");
        assert_relative_eq!(eta1, LN_2, epsilon = 1e-10);

        // η(0) = 1/2
        let eta0 = dirichlet_eta(0.0).expect("eta(0)");
        assert_relative_eq!(eta0, 0.5, epsilon = 1e-10);

        // η(2) = π²/12
        let eta2 = dirichlet_eta(2.0).expect("eta(2)");
        assert_relative_eq!(eta2, PI * PI / 12.0, epsilon = 1e-8);
    }

    #[test]
    fn test_dirichlet_eta_relation_to_zeta() {
        // η(s) = (1 - 2^{1-s}) ζ(s)
        for s in [2.0_f64, 3.0, 4.0, 5.0] {
            let eta_val = dirichlet_eta(s).expect("eta");
            let zeta_val = riemann_zeta(s).expect("zeta");
            let expected = (1.0 - 2.0_f64.powf(1.0 - s)) * zeta_val;
            let diff = (eta_val - expected).abs();
            assert!(
                diff < 1e-8,
                "eta({s}) = {eta_val}, expected {expected}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_lerch_phi_reduces_to_zeta() {
        // Φ(1, s, 1) = ζ(s)
        let phi = lerch_phi(1.0, 2.0, 1.0).expect("Phi(1,2,1)");
        assert_relative_eq!(phi, PI * PI / 6.0, epsilon = 1e-6);
    }

    #[test]
    fn test_lerch_phi_reduces_to_eta() {
        // Φ(-1, 1, 1) = ln 2
        let phi = lerch_phi(-1.0, 1.0, 1.0).expect("Phi(-1,1,1)");
        assert_relative_eq!(phi, LN_2, epsilon = 1e-8);
    }

    #[test]
    fn test_lerch_phi_geometric() {
        // Φ(z, 0, a) = ∑_{n=0}^∞ z^n = 1/(1-z) for |z| < 1
        let z = 0.5_f64;
        let phi = lerch_phi(z, 0.0, 1.0).expect("Phi(0.5,0,1)");
        assert_relative_eq!(phi, 1.0 / (1.0 - z), epsilon = 1e-6);
    }

    #[test]
    fn test_polygamma_wrapper() {
        // ψ^{(0)}(1) = -γ
        let euler_gamma = std::f64::consts::EULER_GAMMA;
        let psi0 = polygamma_local(0, 1.0_f64);
        assert_relative_eq!(psi0, -euler_gamma, epsilon = 1e-8);

        // ψ^{(1)}(1) = π²/6
        let psi1 = polygamma_local(1, 1.0_f64);
        assert_relative_eq!(psi1, PI * PI / 6.0, epsilon = 1e-8);
    }
}
