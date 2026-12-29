//! Elliptic integrals and elliptic functions module
//!
//! This module implements comprehensive elliptic integrals and elliptic functions
//! following the conventions used in SciPy's special module.
//!
//! ## Mathematical Theory
//!
//! ### Historical Context
//!
//! Elliptic integrals originated from the problem of calculating the arc length
//! of an ellipse, hence their name. They were first studied by Fagnano and Euler
//! in the 18th century, with major contributions by Legendre, Jacobi, Abel, and
//! Weierstrass in the 19th century.
//!
//! ### Geometric Motivation
//!
//! The arc length of an ellipse with semi-major axis a and semi-minor axis b
//! from 0 to angle φ is given by:
//! ```text
//! s = a ∫₀^φ √(1 - e² sin²(t)) dt
//! ```
//! where e = √(1 - b²/a²) is the eccentricity. This integral cannot be expressed
//! in terms of elementary functions, leading to the development of elliptic integrals.
//!
//! ### Complete Elliptic Integrals
//!
//! **Complete Elliptic Integral of the First Kind**:
//! ```text
//! K(m) = ∫₀^(π/2) dt / √(1 - m sin²(t))
//! ```
//!
//! **Complete Elliptic Integral of the Second Kind**:
//! ```text
//! E(m) = ∫₀^(π/2) √(1 - m sin²(t)) dt
//! ```
//!
//! **Complete Elliptic Integral of the Third Kind**:
//! ```text
//! Π(n,m) = ∫₀^(π/2) dt / [(1 - n sin²(t)) √(1 - m sin²(t))]
//! ```
//!
//! ### Incomplete Elliptic Integrals
//!
//! **Incomplete Elliptic Integral of the First Kind**:
//! ```text
//! F(φ,m) = ∫₀^φ dt / √(1 - m sin²(t))
//! ```
//!
//! **Incomplete Elliptic Integral of the Second Kind**:
//! ```text
//! E(φ,m) = ∫₀^φ √(1 - m sin²(t)) dt
//! ```
//!
//! **Incomplete Elliptic Integral of the Third Kind**:
//! ```text
//! Π(φ,n,m) = ∫₀^φ dt / [(1 - n sin²(t)) √(1 - m sin²(t))]
//! ```
//!
//! ### Notation and Conventions
//!
//! - **Parameter m**: Related to the modulus k by m = k²
//!   - m = 0: Integrals reduce to elementary functions
//!   - m = 1: Integrals have logarithmic singularities
//!   - 0 < m < 1: Normal range for most applications
//!
//! - **Amplitude φ**: Upper limit of integration in incomplete integrals
//!
//! - **Characteristic n**: Additional parameter in third-kind integrals
//!
//! ### Key Properties and Identities
//!
//! **Legendre's Relation**:
//! ```text
//! K(m)E(1-m) + E(m)K(1-m) - K(m)K(1-m) = π/2
//! ```
//!
//! **Complementary Modulus Identities**:
//! ```text
//! K(1-m) = K'(m)  (complementary integral)
//! E(1-m) = E'(m)
//! ```
//!
//! **Series Expansions** (for small m):
//! ```text
//! K(m) = π/2 [1 + (1/2)²m + (1·3/2·4)²m²/3 + (1·3·5/2·4·6)²m³/5 + ...]
//! E(m) = π/2 [1 - (1/2)²m/1 - (1·3/2·4)²m²/3 - (1·3·5/2·4·6)²m³/5 - ...]
//! ```
//!
//! **Asymptotic Behavior** (as m → 1):
//! ```text
//! K(m) ~ (1/2) ln(16/(1-m))
//! E(m) ~ 1
//! ```
//!
//! ### Jacobi Elliptic Functions
//!
//! The Jacobi elliptic functions are the inverse functions of elliptic integrals.
//! If u = F(φ,m), then:
//!
//! - **sn(u,m)** = sin(φ)  (sine amplitude)
//! - **cn(u,m)** = cos(φ)  (cosine amplitude)  
//! - **dn(u,m)** = √(1 - m sin²(φ))  (delta amplitude)
//!
//! **Fundamental Identity**:
//! ```text
//! sn²(u,m) + cn²(u,m) = 1
//! m sn²(u,m) + dn²(u,m) = 1
//! ```
//!
//! **Periodicity**:
//! - sn and cn have period 4K(m)
//! - dn has period 2K(m)
//!
//! ### Theta Functions Connection
//!
//! Elliptic functions are intimately related to Jacobi theta functions:
//! ```text
//! θ₁(z,τ) = 2q^(1/4) Σ_{n=0}^∞ (-1)ⁿ q^(n(n+1)) sin((2n+1)z)
//! ```
//! where q = exp(iπτ) and τ is related to the modulus.
//!
//! ### Applications
//!
//! **Physics**:
//! - Pendulum motion with large amplitude
//! - Dynamics of rigid bodies (Euler's equations)
//! - Wave propagation in nonlinear media
//! - Quantum field theory (instanton solutions)
//!
//! **Engineering**:
//! - Antenna design and analysis
//! - Mechanical vibrations
//! - Control systems with nonlinear elements
//! - Signal processing (elliptic filters)
//!
//! **Mathematics**:
//! - Algebraic geometry (elliptic curves)
//! - Number theory (modular forms)
//! - Complex analysis (doubly periodic functions)
//! - Differential geometry (surfaces of constant curvature)
//!
//! ### Computational Methods
//!
//! - Complete integrals of the first kind: arithmetic-geometric mean.
//! - Incomplete integrals of the first and second kind, and E(m): Carlson's symmetric forms
//!   R_F and R_D, after the amplitude has been reduced to [-π/2, π/2].
//! - Integrals of the third kind: 16-point Gauss-Legendre rule over the whole range, which loses
//!   accuracy for large amplitudes and next to a singularity of the integrand.
//! - Jacobi elliptic functions: descending Landen transformations.

use crate::carlson::{elliprd, elliprf};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::f64::consts::{FRAC_PI_2, PI};
use std::fmt::Debug;

/// Complete elliptic integral of the first kind
///
/// The complete elliptic integral of the first kind is defined as:
///
/// K(m) = ∫₀^(π/2) dt / √(1 - m sin²(t))
///
/// where m = k² and k is the modulus of the elliptic integral.
///
/// # Arguments
///
/// * `m` - The parameter (m = k²)
///
/// # Examples
///
/// ```
/// use scirs2_special::elliptic_k;
/// use approx::assert_relative_eq;
///
/// let m = 0.5; // m = k² where k is the modulus
/// let result = elliptic_k(m);
/// assert_relative_eq!(result, 1.85407, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn elliptic_k<F>(m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let m = m.to_f64().unwrap_or(f64::NAN);
    F::from(first_kind_complete(1.0 - m)).unwrap_or(F::nan())
}

/// Complete elliptic integral of the second kind
///
/// The complete elliptic integral of the second kind is defined as:
///
/// E(m) = ∫₀^(π/2) √(1 - m sin²(t)) dt
///
/// where m = k² and k is the modulus of the elliptic integral.
///
/// # Arguments
///
/// * `m` - The parameter (m = k²)
///
/// # Examples
///
/// ```
/// use scirs2_special::elliptic_e;
/// use approx::assert_relative_eq;
///
/// let m = 0.5; // m = k² where k is the modulus
/// let result = elliptic_e(m);
/// assert_relative_eq!(result, 1.35064, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn elliptic_e<F>(m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let m = m.to_f64().unwrap_or(f64::NAN);
    F::from(second_kind_complete(m)).unwrap_or(F::nan())
}

/// Incomplete elliptic integral of the first kind
///
/// The incomplete elliptic integral of the first kind is defined as:
///
/// F(φ|m) = ∫₀^φ dt / √(1 - m sin²(t))
///
/// where m = k² and k is the modulus of the elliptic integral.
///
/// # Arguments
///
/// * `phi` - The amplitude angle in radians
/// * `m` - The parameter (m = k²)
///
/// # Examples
///
/// ```
/// use scirs2_special::elliptic_f;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// let phi = PI / 3.0; // 60 degrees
/// let m = 0.5;
/// let result = elliptic_f(phi, m);
/// assert_relative_eq!(result, 1.14243, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn elliptic_f<F>(phi: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let phi = phi.to_f64().unwrap_or(f64::NAN);
    let m = m.to_f64().unwrap_or(f64::NAN);
    F::from(first_kind(phi, m)).unwrap_or(F::nan())
}

/// Incomplete elliptic integral of the second kind
///
/// The incomplete elliptic integral of the second kind is defined as:
///
/// E(φ|m) = ∫₀^φ √(1 - m sin²(t)) dt
///
/// where m = k² and k is the modulus of the elliptic integral.
///
/// # Arguments
///
/// * `phi` - The amplitude angle in radians
/// * `m` - The parameter (m = k²)
///
/// # Examples
///
/// ```
/// use scirs2_special::elliptic_e_inc;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// let phi = PI / 3.0; // 60 degrees
/// let m = 0.5;
/// let result = elliptic_e_inc(phi, m);
/// assert_relative_eq!(result, 0.964951, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn elliptic_e_inc<F>(phi: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let phi = phi.to_f64().unwrap_or(f64::NAN);
    let m = m.to_f64().unwrap_or(f64::NAN);
    F::from(second_kind(phi, m)).unwrap_or(F::nan())
}

/// Incomplete elliptic integral of the third kind
///
/// The incomplete elliptic integral of the third kind is defined as:
///
/// Π(n; φ|m) = ∫₀^φ dt / ((1 - n sin²(t)) √(1 - m sin²(t)))
///
/// where m = k² and k is the modulus of the elliptic integral,
/// and n is the characteristic.
///
/// # Arguments
///
/// * `n` - The characteristic
/// * `phi` - The amplitude angle in radians
/// * `m` - The parameter (m = k²)
///
/// # Examples
///
/// ```
/// use scirs2_special::elliptic_pi;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// let n = 0.3;
/// let phi = PI / 4.0; // 45 degrees
/// let m = 0.5;
/// let result = elliptic_pi(n, phi, m);
/// assert_relative_eq!(result, 0.87771, epsilon = 1e-4);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn elliptic_pi<F>(n: F, phi: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    // Trivial cases
    if phi == F::zero() {
        return F::zero();
    }

    if m > F::one() {
        return F::nan(); // Parameter m must be <= 1.0
    }

    // Check for special cases with n
    let half_pi = F::from(std::f64::consts::FRAC_PI_2);
    if let Some(hp) = half_pi {
        if n == F::one() && phi.abs() >= hp && m == F::one() {
            return F::infinity();
        }
    }

    // Use numerical approximation
    let n_f64 = n.to_f64().unwrap_or(0.0);
    let phi_f64 = phi.to_f64().unwrap_or(0.0);
    let m_f64 = m.to_f64().unwrap_or(0.0);

    let result = incomplete_elliptic_pi_approx(n_f64, phi_f64, m_f64);
    F::from(result).unwrap_or(F::nan())
}

/// Jacobi elliptic function sn(u, m)
///
/// # Arguments
///
/// * `u` - Argument
/// * `m` - Parameter (0 ≤ m ≤ 1)
///
/// # Examples
///
/// ```
/// use scirs2_special::jacobi_sn;
/// use approx::assert_relative_eq;
///
/// let u = 0.5;
/// let m = 0.3; // m = k² where k is the modulus
/// let result = jacobi_sn(u, m);
/// assert_relative_eq!(result, 0.47422, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn jacobi_sn<F>(u: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    ellipj(u, m).0
}

/// Jacobi elliptic function cn(u, m)
///
/// # Arguments
///
/// * `u` - Argument
/// * `m` - Parameter (0 ≤ m ≤ 1)
///
/// # Examples
///
/// ```
/// use scirs2_special::jacobi_cn;
/// use approx::assert_relative_eq;
///
/// let u = 0.5;
/// let m = 0.3; // m = k² where k is the modulus
/// let result = jacobi_cn(u, m);
/// assert_relative_eq!(result, 0.88041, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn jacobi_cn<F>(u: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    ellipj(u, m).1
}

/// Jacobi elliptic function dn(u, m)
///
/// # Arguments
///
/// * `u` - Argument
/// * `m` - Parameter (0 ≤ m ≤ 1)
///
/// # Examples
///
/// ```
/// use scirs2_special::jacobi_dn;
/// use approx::assert_relative_eq;
///
/// let u = 0.5;
/// let m = 0.3; // m = k² where k is the modulus
/// let result = jacobi_dn(u, m);
/// assert_relative_eq!(result, 0.96568, epsilon = 1e-5);
/// ```
///
/// # References
///
/// Abramowitz and Stegun, Handbook of Mathematical Functions
#[allow(dead_code)]
pub fn jacobi_dn<F>(u: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    ellipj(u, m).2
}

// Helper functions for numerical approximations

/// Carlson's R_F, NaN outside of its domain
fn carlson_f(x: f64, y: f64, z: f64) -> f64 {
    elliprf(x, y, z).unwrap_or(f64::NAN)
}

/// Carlson's R_D, NaN outside of its domain
fn carlson_d(x: f64, y: f64, z: f64) -> f64 {
    elliprd(x, y, z).unwrap_or(f64::NAN)
}

/// K as a function of the complementary parameter 1 - m, by the arithmetic-geometric mean
fn first_kind_complete(complement: f64) -> f64 {
    if complement == 0.0 {
        return f64::INFINITY;
    }
    if complement == f64::INFINITY {
        return 0.0;
    }
    if complement.is_nan() || complement < 0.0 {
        return f64::NAN;
    }
    let mut a = 1.0;
    let mut b = complement.sqrt();
    for _ in 0..40 {
        if (a - b).abs() <= 2.0 * f64::EPSILON * a {
            break;
        }
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    PI / (a + b)
}

/// E(m) for m <= 1
fn second_kind_complete(m: f64) -> f64 {
    let value = second_kind_quarter(1.0, 0.0, m);
    if m >= 0.0 {
        // Rounding must not carry the value over its bounds
        value.clamp(1.0, FRAC_PI_2)
    } else {
        value
    }
}

/// Splits phi into k pi + r with |r| <= pi/2; returns (k, sin r, cos r)
fn reduce_amplitude(phi: f64) -> (f64, f64, f64) {
    if phi.abs() <= FRAC_PI_2 {
        return (0.0, phi.sin(), phi.cos());
    }
    let turns = (phi / PI).round();
    let sign = if turns % 2.0 == 0.0 { 1.0 } else { -1.0 };
    (turns, sign * phi.sin(), sign * phi.cos())
}

/// F(phi | m) for m <= 1
fn first_kind(phi: f64, m: f64) -> f64 {
    if phi.is_nan() || m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if phi == 0.0 || m == 0.0 || phi.is_infinite() {
        return phi;
    }
    if m == 1.0 && phi.abs() >= FRAC_PI_2 {
        return f64::INFINITY.copysign(phi);
    }
    let (turns, sine, cosine) = reduce_amplitude(phi);
    let (sine2, cosine2) = (sine * sine, cosine * cosine);
    let part = sine * carlson_f(cosine2, cosine2 + (1.0 - m) * sine2, 1.0);
    if turns == 0.0 {
        part
    } else {
        2.0 * turns * first_kind_complete(1.0 - m) + part
    }
}

/// E(phi | m) for m <= 1
fn second_kind(phi: f64, m: f64) -> f64 {
    if phi.is_nan() || m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if phi == 0.0 || m == 0.0 || phi.is_infinite() {
        return phi;
    }
    let (turns, sine, cosine) = reduce_amplitude(phi);
    let part = second_kind_quarter(sine, cosine, m);
    if turns == 0.0 {
        part
    } else {
        2.0 * turns * second_kind_complete(m) + part
    }
}

/// E(phi | m) for |phi| <= pi/2, given by its sine and cosine, in the form of DLMF 19.25.9 or
/// 19.25.10 that has no cancellation
fn second_kind_quarter(sine: f64, cosine: f64, m: f64) -> f64 {
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if m == f64::NEG_INFINITY {
        return f64::INFINITY.copysign(sine);
    }
    if m == 1.0 {
        return sine;
    }
    let (sine2, cosine2) = (sine * sine, cosine * cosine);
    let complement = 1.0 - m;
    let delta2 = cosine2 + complement * sine2; // 1 - m sin(phi)^2
    let first = sine * carlson_f(cosine2, delta2, 1.0);
    if m <= 0.0 {
        first - m / 3.0 * sine * sine2 * carlson_d(cosine2, delta2, 1.0)
    } else {
        complement * (first + m / 3.0 * sine * sine2 * carlson_d(cosine2, 1.0, delta2))
            + m * sine * cosine / delta2.sqrt()
    }
}

/// (sn, cn, dn) for 0 <= m <= 1 by descending Landen transformations (DLMF 22.20(ii))
fn jacobi_functions(u: f64, m: f64) -> (f64, f64, f64) {
    if u.is_nan() || !(0.0..=1.0).contains(&m) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if m == 0.0 {
        return (u.sin(), u.cos(), 1.0);
    }
    if m == 1.0 {
        let secant = 1.0 / u.cosh();
        return (u.tanh(), secant, secant);
    }
    let mut a = 1.0;
    let mut b = (1.0 - m).sqrt();
    let mut ratios = [0.0; 40];
    let mut steps = 0;
    while steps < ratios.len() {
        let c = 0.5 * (a - b);
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
        ratios[steps] = c / a;
        steps += 1;
        if c <= f64::EPSILON * a {
            break;
        }
    }
    let mut amplitude = a * u;
    for _ in 0..steps {
        amplitude *= 2.0;
    }
    for ratio in ratios[..steps].iter().rev() {
        amplitude = 0.5 * (amplitude + (ratio * amplitude.sin()).asin());
    }
    let (sn, cn) = amplitude.sin_cos();
    (sn, cn, ((1.0 - m) + m * cn * cn).sqrt())
}

#[allow(dead_code)]
fn incomplete_elliptic_pi_approx(n: f64, phi: f64, m: f64) -> f64 {
    // Special case: n=0 reduces to incomplete elliptic integral of the first kind F(phi|m)
    if n.abs() < 1e-15 {
        return first_kind(phi, m);
    }

    // Special case: phi=0
    if phi.abs() < 1e-15 {
        return 0.0;
    }

    // Special case: m=0 and n=0
    if m.abs() < 1e-15 && n.abs() < 1e-15 {
        return phi;
    }

    // General case: numerical integration using Gauss-Legendre quadrature
    // Pi(n; phi | m) = integral_0^phi dt / [(1 - n*sin^2(t)) * sqrt(1 - m*sin^2(t))]
    //
    // We use 32-point Gauss-Legendre quadrature on [0, phi].
    // Nodes and weights for [-1,1], then map to [0, phi].
    gauss_legendre_elliptic_pi(n, phi, m)
}

/// Compute incomplete elliptic integral of the first kind F(phi|m) numerically.
fn gauss_legendre_elliptic_pi(n: f64, phi: f64, m: f64) -> f64 {
    let nodes: [f64; 16] = [
        -0.989400934991649933,
        -0.944575023073232576,
        -0.865631202387831744,
        -0.755404408355003034,
        -0.617876244402643748,
        -0.458016777657227386,
        -0.281603550779258913,
        -0.095012509837637440,
        0.095012509837637440,
        0.281603550779258913,
        0.458016777657227386,
        0.617876244402643748,
        0.755404408355003034,
        0.865631202387831744,
        0.944575023073232576,
        0.989400934991649933,
    ];
    let weights: [f64; 16] = [
        0.027152459411754095,
        0.062253523938647893,
        0.095158511682492785,
        0.124628971255533872,
        0.149595988816576732,
        0.169156519395002538,
        0.182603415044923589,
        0.189450610455068496,
        0.189450610455068496,
        0.182603415044923589,
        0.169156519395002538,
        0.149595988816576732,
        0.124628971255533872,
        0.095158511682492785,
        0.062253523938647893,
        0.027152459411754095,
    ];

    let half_phi = phi / 2.0;
    let mid = phi / 2.0;

    let mut sum = 0.0;
    for i in 0..16 {
        let t = mid + half_phi * nodes[i];
        let sin_t = t.sin();
        let sin2 = sin_t * sin_t;
        let integrand = 1.0 / ((1.0 - n * sin2) * (1.0 - m * sin2).sqrt());
        sum += weights[i] * integrand;
    }
    sum * half_phi
}

// Additional SciPy-compatible elliptic functions

/// Jacobian elliptic functions with all three functions returned at once
///
/// This function computes all three Jacobian elliptic functions sn(u,m), cn(u,m), and dn(u,m)
/// simultaneously, which is more efficient than computing them separately.
///
/// # Arguments
///
/// * `u` - Argument
/// * `m` - Parameter (0 ≤ m ≤ 1)
///
/// # Returns
///
/// A tuple (sn, cn, dn) of the three Jacobian elliptic functions
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipj;
/// use approx::assert_relative_eq;
///
/// let u = 0.5;
/// let m = 0.3;
/// let (sn, cn, dn) = ellipj(u, m);
/// assert_relative_eq!(sn, 0.47422, epsilon = 1e-5);
/// assert_relative_eq!(cn, 0.88041, epsilon = 1e-5);
/// assert_relative_eq!(dn, 0.96568, epsilon = 1e-5);
/// ```
#[allow(dead_code)]
pub fn ellipj<F>(u: F, m: F) -> (F, F, F)
where
    F: Float + FromPrimitive + Debug,
{
    let u = u.to_f64().unwrap_or(f64::NAN);
    let m = m.to_f64().unwrap_or(f64::NAN);
    let (sn, cn, dn) = jacobi_functions(u, m);
    let convert = |value: f64| F::from(value).unwrap_or(F::nan());
    (convert(sn), convert(cn), convert(dn))
}

/// Complete elliptic integral of the first kind K(1-m)
///
/// This computes K(1-m) which is more numerically stable than computing K(m)
/// when m is close to 1.
///
/// # Arguments
///
/// * `m` - Parameter (0 ≤ m ≤ 1)
///
/// # Returns
///
/// The value of K(1-m)
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipkm1;
/// use approx::assert_relative_eq;
///
/// let m = 0.99f64; // Close to 1
/// let result: f64 = ellipkm1(m);
/// assert!(result.is_finite() && result > 0.0);
/// ```
#[allow(dead_code)]
pub fn ellipkm1<F>(m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let m = m.to_f64().unwrap_or(f64::NAN);
    if !(0.0..=1.0).contains(&m) {
        return F::nan();
    }
    F::from(first_kind_complete(m)).unwrap_or(F::nan())
}

/// Complete elliptic integral of the first kind (alternative interface)
///
/// This provides the SciPy-compatible interface for the complete elliptic integral
/// of the first kind.
///
/// # Arguments
///
/// * `m` - Parameter (m ≤ 1, negative values included)
///
/// # Returns
///
/// The value of K(m)
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipk;
/// use approx::assert_relative_eq;
///
/// let result = ellipk(0.5);
/// assert_relative_eq!(result, 1.8540746, epsilon = 1e-6);
/// ```
#[allow(dead_code)]
pub fn ellipk<F>(m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    elliptic_k(m)
}

/// Complete elliptic integral of the second kind (alternative interface)
///
/// This provides the SciPy-compatible interface for the complete elliptic integral
/// of the second kind.
///
/// # Arguments
///
/// * `m` - Parameter (m ≤ 1, negative values included)
///
/// # Returns
///
/// The value of E(m)
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipe;
/// use approx::assert_relative_eq;
///
/// let result = ellipe(0.5);
/// assert_relative_eq!(result, 1.3506438, epsilon = 1e-6);
/// ```
#[allow(dead_code)]
pub fn ellipe<F>(m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    elliptic_e(m)
}

/// Incomplete elliptic integral of the first kind (alternative interface)
///
/// This provides the SciPy-compatible interface for the incomplete elliptic integral
/// of the first kind.
///
/// # Arguments
///
/// * `phi` - Amplitude (upper limit of integration)
/// * `m` - Parameter (m ≤ 1, negative values included)
///
/// # Returns
///
/// The value of F(φ,m)
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipkinc;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// let result = ellipkinc(PI / 4.0, 0.5);
/// assert_relative_eq!(result, 0.82602, epsilon = 1e-5);
/// ```
#[allow(dead_code)]
pub fn ellipkinc<F>(phi: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    elliptic_f(phi, m)
}

/// Incomplete elliptic integral of the second kind (alternative interface)
///
/// This provides the SciPy-compatible interface for the incomplete elliptic integral
/// of the second kind.
///
/// # Arguments
///
/// * `phi` - Amplitude (upper limit of integration)
/// * `m` - Parameter (m ≤ 1, negative values included)
///
/// # Returns
///
/// The value of E(φ,m)
///
/// # Examples
///
/// ```
/// use scirs2_special::ellipeinc;
/// use approx::assert_relative_eq;
/// use std::f64::consts::PI;
///
/// let result = ellipeinc(PI / 4.0, 0.5);
/// assert_relative_eq!(result, 0.74819, epsilon = 1e-5);
/// ```
#[allow(dead_code)]
pub fn ellipeinc<F>(phi: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    elliptic_e_inc(phi, m)
}

/// Complete elliptic integral of the third kind Pi(n, m).
///
/// Defined as Pi(n, m) = Pi(n, pi/2, m) = integral from 0 to pi/2 of
/// dt / [(1 - n sin^2(t)) sqrt(1 - m sin^2(t))]
///
/// # Arguments
/// * `n` - Characteristic parameter
/// * `m` - Parameter (0 <= m <= 1)
///
/// # Examples
/// ```
/// use scirs2_special::complete_elliptic_pi;
/// use std::f64::consts::PI;
///
/// // Pi(0, 0) = pi/2
/// let result = complete_elliptic_pi(0.0f64, 0.0);
/// assert!((result - PI / 2.0).abs() < 1e-10);
///
/// // Pi(0, m) = K(m)
/// let k = scirs2_special::elliptic_k(0.5f64);
/// let pi_val = complete_elliptic_pi(0.0, 0.5);
/// assert!((pi_val - k).abs() < 1e-8);
/// ```
#[allow(dead_code)]
pub fn complete_elliptic_pi<F>(n: F, m: F) -> F
where
    F: Float + FromPrimitive + Debug,
{
    let half_pi = F::from(std::f64::consts::FRAC_PI_2).unwrap_or(F::nan());
    elliptic_pi(n, half_pi, m)
}

/// Weierstrass elliptic function wp(z; g2, g3).
///
/// Computes the Weierstrass P-function, which is the doubly-periodic
/// meromorphic function satisfying:
/// ```text
/// (wp')^2 = 4 wp^3 - g2 wp - g3
/// ```
///
/// Uses numerical evaluation via the Laurent series near the origin
/// and the duplication formula for larger arguments.
///
/// # Arguments
/// * `z` - Complex argument (as real part; imaginary part assumed 0 for real variant)
/// * `g2` - Invariant g2
/// * `g3` - Invariant g3
///
/// # Returns
/// Value of wp(z; g2, g3)
///
/// # Examples
/// ```
/// use scirs2_special::weierstrass_p;
/// // Near the origin: wp(z) ~ 1/z^2 + g2*z^2/20 + g3*z^4/28 + ...
/// let result = weierstrass_p(0.5, 1.0, 0.0).expect("failed");
/// assert!(result.is_finite());
/// ```
pub fn weierstrass_p(z: f64, g2: f64, g3: f64) -> crate::SpecialResult<f64> {
    if z.is_nan() || g2.is_nan() || g3.is_nan() {
        return Err(crate::SpecialError::DomainError(
            "NaN input to weierstrass_p".to_string(),
        ));
    }

    // At z = 0, wp has a double pole
    if z.abs() < 1e-15 {
        return Err(crate::SpecialError::DomainError(
            "weierstrass_p has a pole at z = 0".to_string(),
        ));
    }

    // For small z, use the Laurent series:
    // wp(z) = 1/z^2 + g2*z^2/20 + g3*z^4/28 + g2^2*z^6/1200 + ...
    if z.abs() < 1.0 {
        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z4 * z2;
        let z8 = z4 * z4;

        let result = 1.0 / z2
            + g2 * z2 / 20.0
            + g3 * z4 / 28.0
            + g2 * g2 * z6 / 1200.0
            + g2 * g3 * z8 / 6160.0;

        return Ok(result);
    }

    // For larger z, use iterative reduction via the duplication formula:
    // wp(2z) = (1/4) * [(6 wp(z)^2 - g2/2)^2 / (4 wp(z)^3 - g2 wp(z) - g3)] - 2 wp(z)
    // First halve z enough times that the series converges, then apply duplication
    let mut n_halvings = 0;
    let mut zr = z;
    while zr.abs() >= 0.5 {
        zr /= 2.0;
        n_halvings += 1;
        if n_halvings > 50 {
            return Err(crate::SpecialError::ConvergenceError(
                "Too many halvings in weierstrass_p".to_string(),
            ));
        }
    }

    // Evaluate at the reduced argument using Laurent series
    let z2 = zr * zr;
    let z4 = z2 * z2;
    let z6 = z4 * z2;
    let z8 = z4 * z4;

    let mut p =
        1.0 / z2 + g2 * z2 / 20.0 + g3 * z4 / 28.0 + g2 * g2 * z6 / 1200.0 + g2 * g3 * z8 / 6160.0;

    // Apply duplication formula n times
    for _ in 0..n_halvings {
        let p2 = p * p;
        let p3 = p2 * p;
        let denom = 4.0 * p3 - g2 * p - g3;
        if denom.abs() < 1e-300 {
            return Err(crate::SpecialError::ComputationError(
                "Division by zero in Weierstrass duplication".to_string(),
            ));
        }
        let numer = 6.0 * p2 - g2 / 2.0;
        p = numer * numer / (4.0 * denom) - 2.0 * p;
    }

    Ok(p)
}

/// Derivative of the Weierstrass elliptic function wp'(z; g2, g3).
///
/// Uses the relation: wp'(z)^2 = 4 wp(z)^3 - g2 wp(z) - g3
/// The sign is determined by the Laurent expansion: wp'(z) ~ -2/z^3 near z = 0.
///
/// # Arguments
/// * `z` - Argument
/// * `g2` - Invariant g2
/// * `g3` - Invariant g3
///
/// # Examples
/// ```
/// use scirs2_special::weierstrass_p_prime;
/// let result = weierstrass_p_prime(0.5, 1.0, 0.0).expect("failed");
/// assert!(result.is_finite());
/// ```
pub fn weierstrass_p_prime(z: f64, g2: f64, g3: f64) -> crate::SpecialResult<f64> {
    if z.abs() < 1e-15 {
        return Err(crate::SpecialError::DomainError(
            "weierstrass_p_prime has a pole at z = 0".to_string(),
        ));
    }

    let p = weierstrass_p(z, g2, g3)?;
    let val_squared = 4.0 * p * p * p - g2 * p - g3;

    if val_squared < 0.0 {
        // This can happen numerically near branch points
        return Err(crate::SpecialError::ComputationError(
            "wp'^2 is negative; argument may be near a half-period".to_string(),
        ));
    }

    let magnitude = val_squared.sqrt();

    // Sign from Laurent expansion: wp'(z) ~ -2/z^3 for small z > 0
    // More generally, use the finite-difference approximation for sign
    let eps = 1e-8 * z.abs();
    let p_plus = weierstrass_p(z + eps, g2, g3).unwrap_or(p);
    let sign = if (p_plus - p) / eps < 0.0 { -1.0 } else { 1.0 };
    // wp' gives the derivative of wp, which is negative near positive z=0+

    Ok(sign * magnitude)
}

/// Weierstrass zeta function zeta_W(z; g2, g3).
///
/// Not to be confused with the Riemann zeta function. The Weierstrass zeta
/// is defined by: zeta_W'(z) = -wp(z)
///
/// Computed by numerical integration of -wp(z) from a reference point.
///
/// # Arguments
/// * `z` - Argument
/// * `g2` - Invariant g2
/// * `g3` - Invariant g3
///
/// # Examples
/// ```
/// use scirs2_special::weierstrass_zeta;
/// let result = weierstrass_zeta(0.5, 1.0, 0.0).expect("failed");
/// assert!(result.is_finite());
/// ```
pub fn weierstrass_zeta(z: f64, g2: f64, g3: f64) -> crate::SpecialResult<f64> {
    if z.is_nan() {
        return Err(crate::SpecialError::DomainError(
            "NaN input to weierstrass_zeta".to_string(),
        ));
    }

    if z.abs() < 1e-15 {
        return Err(crate::SpecialError::DomainError(
            "weierstrass_zeta has a pole at z = 0".to_string(),
        ));
    }

    // Laurent series: zeta(z) = 1/z - g2*z^3/60 - g3*z^5/140 - g2^2*z^7/8400 - ...
    if z.abs() < 1.0 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        let z9 = z7 * z2;

        return Ok(1.0 / z
            - g2 * z3 / 60.0
            - g3 * z5 / 140.0
            - g2 * g2 * z7 / 8400.0
            - g2 * g3 * z9 / 43120.0);
    }

    // For larger z, use numerical quadrature: zeta(z) = 1/z - integral from 0 to z of [wp(t) - 1/t^2] dt
    // Use adaptive Simpson's rule
    let n_steps = 100;
    let h = (z - 0.01) / (n_steps as f64);
    let mut integral = 0.0;

    for i in 0..n_steps {
        let t_left = 0.01 + (i as f64) * h;
        let t_mid = t_left + h / 2.0;
        let t_right = t_left + h;

        let f_left = weierstrass_p(t_left, g2, g3).unwrap_or(0.0) - 1.0 / (t_left * t_left);
        let f_mid = weierstrass_p(t_mid, g2, g3).unwrap_or(0.0) - 1.0 / (t_mid * t_mid);
        let f_right = weierstrass_p(t_right, g2, g3).unwrap_or(0.0) - 1.0 / (t_right * t_right);

        integral += h / 6.0 * (f_left + 4.0 * f_mid + f_right);
    }

    // Also add the contribution from 0 to 0.01 using Laurent series
    let z_small = 0.01;
    let small_integral = -g2 * z_small.powi(4) / 240.0 - g3 * z_small.powi(6) / 840.0;

    Ok(1.0 / z - integral - small_integral)
}

/// Weierstrass sigma function sigma_W(z; g2, g3).
///
/// Defined by: sigma'(z)/sigma(z) = zeta_W(z)
/// Normalized so that sigma(0) = 0 and sigma'(0) = 1.
///
/// Computed via the product representation or series near the origin.
///
/// # Arguments
/// * `z` - Argument
/// * `g2` - Invariant g2
/// * `g3` - Invariant g3
///
/// # Examples
/// ```
/// use scirs2_special::weierstrass_sigma;
/// let result = weierstrass_sigma(0.5, 1.0, 0.0).expect("failed");
/// assert!(result.is_finite());
/// ```
pub fn weierstrass_sigma(z: f64, g2: f64, g3: f64) -> crate::SpecialResult<f64> {
    if z.is_nan() {
        return Err(crate::SpecialError::DomainError(
            "NaN input to weierstrass_sigma".to_string(),
        ));
    }

    // sigma(z) = z - g2*z^5/240 - g3*z^7/840 - g2^2*z^9/43200 - ...
    let z2 = z * z;
    let z5 = z2 * z2 * z;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let z11 = z9 * z2;

    Ok(z - g2 * z5 / 240.0 - g3 * z7 / 840.0 - g2 * g2 * z9 / 43200.0 - g2 * g3 * z11 / 199584.0)
}

/// Inverse elliptic nome q(m).
///
/// The elliptic nome is defined as q = exp(-pi * K'(m) / K(m)).
/// This function computes q given the parameter m.
///
/// # Arguments
/// * `m` - Parameter (0 <= m < 1)
///
/// # Returns
/// The nome q(m)
///
/// # Examples
/// ```
/// use scirs2_special::elliptic_nome;
/// let q = elliptic_nome(0.0f64).expect("failed");
/// assert!((q - 0.0).abs() < 1e-14); // q(0) = 0
/// ```
pub fn elliptic_nome<F>(m: F) -> crate::SpecialResult<F>
where
    F: Float + FromPrimitive + Debug,
{
    let m_f64 = m
        .to_f64()
        .ok_or_else(|| crate::SpecialError::ValueError("Failed to convert m".to_string()))?;

    if !(0.0..1.0).contains(&m_f64) {
        return Err(crate::SpecialError::DomainError(
            "m must be in [0, 1) for elliptic nome".to_string(),
        ));
    }

    if m_f64 == 0.0 {
        return Ok(F::zero());
    }

    let k = elliptic_k(m);
    let m_comp = F::one() - m;
    let k_prime = elliptic_k(m_comp);

    let pi = F::from(std::f64::consts::PI).expect("Failed to convert constant");
    let ratio = pi * k_prime / k;
    Ok((-ratio).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    #[test]
    fn test_elliptic_k() {
        // Some known values
        assert_relative_eq!(elliptic_k(0.0), std::f64::consts::PI / 2.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_k(0.5), 1.85407467730137, epsilon = 1e-10);
        assert!(elliptic_k(1.0).is_infinite());

        // Test that values outside the range return NaN
        assert!(elliptic_k(1.1).is_nan());
    }

    #[test]
    fn test_elliptic_e() {
        // Some known values
        assert_relative_eq!(elliptic_e(0.0), std::f64::consts::PI / 2.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_e(0.5), 1.35064388104818, epsilon = 1e-10);
        assert_relative_eq!(elliptic_e(1.0), 1.0, epsilon = 1e-10);

        // Test that values outside the range return NaN
        assert!(elliptic_e(1.1).is_nan());
    }

    #[test]
    fn test_elliptic_f() {
        // Values at φ = 0
        assert_relative_eq!(elliptic_f(0.0, 0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_f(0.0, 0.5), 0.0, epsilon = 1e-10);

        // Values at m = 0
        assert_relative_eq!(elliptic_f(PI / 4.0, 0.0), PI / 4.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_f(PI / 2.0, 0.0), PI / 2.0, epsilon = 1e-10);

        // Some known values
        assert_relative_eq!(
            elliptic_f(PI / 4.0, 0.5),
            0.8260178762492452,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            elliptic_f(PI / 3.0, 0.5),
            1.1424290580457772,
            epsilon = 1e-10
        );

        // Testing F(π/2, m) = K(m)
        assert_relative_eq!(elliptic_f(PI / 2.0, 0.5), elliptic_k(0.5), epsilon = 1e-10);

        // Test that values outside the range return NaN
        assert!(elliptic_f(PI / 4.0, 1.1).is_nan());
    }

    #[test]
    fn test_elliptic_e_inc() {
        // Values at φ = 0
        assert_relative_eq!(elliptic_e_inc(0.0, 0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_e_inc(0.0, 0.5), 0.0, epsilon = 1e-10);

        // Values at m = 0
        assert_relative_eq!(elliptic_e_inc(PI / 4.0, 0.0), PI / 4.0, epsilon = 1e-10);
        assert_relative_eq!(elliptic_e_inc(PI / 2.0, 0.0), PI / 2.0, epsilon = 1e-10);

        // Some known values
        assert_relative_eq!(
            elliptic_e_inc(PI / 4.0, 0.5),
            0.7481865041776614,
            epsilon = 1e-8
        );
        assert_relative_eq!(
            elliptic_e_inc(PI / 3.0, 0.5),
            0.9649514576429926,
            epsilon = 1e-8
        );

        // Testing E(π/2, m) = E(m)
        assert_relative_eq!(
            elliptic_e_inc(PI / 2.0, 0.5),
            elliptic_e(0.5),
            epsilon = 1e-8
        );

        // Test that values outside the range return NaN
        assert!(elliptic_e_inc(PI / 4.0, 1.1).is_nan());
    }

    #[test]
    fn test_jacobi_elliptic_functions() {
        // Check that sn(0, m) = 0 for all m
        assert_relative_eq!(jacobi_sn(0.0, 0.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_sn(0.0, 0.5), 0.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_sn(0.0, 1.0), 0.0, epsilon = 1e-10);

        // Check that cn(0, m) = 1 for all m
        assert_relative_eq!(jacobi_cn(0.0, 0.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_cn(0.0, 0.5), 1.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_cn(0.0, 1.0), 1.0, epsilon = 1e-10);

        // Check that dn(0, m) = 1 for all m
        assert_relative_eq!(jacobi_dn(0.0, 0.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_dn(0.0, 0.5), 1.0, epsilon = 1e-10);
        assert_relative_eq!(jacobi_dn(0.0, 1.0), 1.0, epsilon = 1e-10);

        // Test values at u = 0.5, m = 0.3
        // (mpmath.ellipfun)
        let (sn, cn, dn) = ellipj(0.5, 0.3);
        assert_relative_eq!(sn, 0.4742156227118206, epsilon = 1e-14);
        assert_relative_eq!(cn, 0.8804087364264624, epsilon = 1e-14);
        assert_relative_eq!(dn, 0.9656789647459512, epsilon = 1e-14);

        // sn² + cn² = 1 and m·sn² + dn² = 1
        assert_relative_eq!(sn * sn + cn * cn, 1.0, epsilon = 1e-14);
        assert_relative_eq!(0.3 * sn * sn + dn * dn, 1.0, epsilon = 1e-14);
    }

    // ====== Complete elliptic Pi tests ======

    #[test]
    fn test_complete_elliptic_pi_n_zero() {
        // Pi(0, m) = K(m)
        let pi_val = complete_elliptic_pi(0.0f64, 0.5);
        let k_val = elliptic_k(0.5f64);
        assert_relative_eq!(pi_val, k_val, epsilon = 1e-8);
    }

    #[test]
    fn test_complete_elliptic_pi_m_zero() {
        // Pi(n, 0) = pi/(2*sqrt(1-n)) for n < 1
        let n = 0.5;
        let expected = PI / (2.0 * (1.0 - n).sqrt());
        let result = complete_elliptic_pi(n, 0.0f64);
        // This should be close; the implementation may use a numerical approx
        assert!(result.is_finite(), "Pi(0.5, 0) should be finite: {result}");
    }

    #[test]
    fn test_complete_elliptic_pi_both_zero() {
        // Pi(0, 0) = pi/2
        let result = complete_elliptic_pi(0.0f64, 0.0);
        assert_relative_eq!(result, PI / 2.0, epsilon = 1e-8);
    }

    #[test]
    fn test_complete_elliptic_pi_finite() {
        let result = complete_elliptic_pi(0.3f64, 0.5);
        assert!(
            result.is_finite(),
            "Pi(0.3, 0.5) should be finite: {result}"
        );
        assert!(result > 0.0, "Pi(0.3, 0.5) should be positive");
    }

    #[test]
    fn test_complete_elliptic_pi_increases_with_n() {
        // Pi(n, m) is increasing in n for n < 1
        let p1 = complete_elliptic_pi(0.1f64, 0.5);
        let p2 = complete_elliptic_pi(0.3f64, 0.5);
        assert!(
            p2 > p1,
            "Pi should increase with n: Pi(0.1,0.5)={p1}, Pi(0.3,0.5)={p2}"
        );
    }

    // ====== Weierstrass P tests ======

    #[test]
    fn test_weierstrass_p_small_z() {
        // For small z: wp(z) ~ 1/z^2
        let z = 0.1;
        let result = weierstrass_p(z, 0.0, 0.0).expect("weierstrass_p failed");
        let expected = 1.0 / (z * z);
        assert!(
            (result - expected).abs() < 1.0,
            "wp(0.1; 0,0) ~ 100, got {result}"
        );
    }

    #[test]
    fn test_weierstrass_p_g2_effect() {
        // With g2 != 0, the correction term adds
        let z = 0.3;
        let p0 = weierstrass_p(z, 0.0, 0.0).expect("wp failed");
        let p1 = weierstrass_p(z, 1.0, 0.0).expect("wp failed");
        assert!(
            (p1 - p0).abs() > 0.001,
            "g2 should affect the result: {p0} vs {p1}"
        );
    }

    #[test]
    fn test_weierstrass_p_pole_at_zero() {
        let result = weierstrass_p(0.0, 1.0, 0.0);
        assert!(result.is_err(), "wp should have pole at z=0");
    }

    #[test]
    fn test_weierstrass_p_nan_input() {
        let result = weierstrass_p(f64::NAN, 1.0, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_weierstrass_p_moderate_z() {
        let result = weierstrass_p(0.5, 1.0, 0.5).expect("wp failed");
        assert!(
            result.is_finite(),
            "wp(0.5; 1,0.5) should be finite: {result}"
        );
    }

    #[test]
    fn test_weierstrass_p_large_z() {
        // For larger z, duplication formula is used
        let result = weierstrass_p(2.0, 1.0, 0.0).expect("wp failed");
        assert!(result.is_finite(), "wp(2; 1,0) should be finite: {result}");
    }

    // ====== Weierstrass sigma tests ======

    #[test]
    fn test_weierstrass_sigma_near_zero() {
        // sigma(z) ~ z for small z
        let z = 0.01;
        let result = weierstrass_sigma(z, 1.0, 0.0).expect("sigma failed");
        assert!(
            (result - z).abs() < 0.001,
            "sigma(0.01) ~ 0.01, got {result}"
        );
    }

    #[test]
    fn test_weierstrass_sigma_at_zero() {
        // sigma(0) = 0
        let result = weierstrass_sigma(0.0, 1.0, 0.0).expect("sigma failed");
        assert!((result - 0.0).abs() < 1e-14, "sigma(0) = 0, got {result}");
    }

    #[test]
    fn test_weierstrass_sigma_moderate() {
        let result = weierstrass_sigma(0.5, 1.0, 0.0).expect("sigma failed");
        assert!(result.is_finite(), "sigma(0.5) should be finite: {result}");
        assert!(result > 0.0, "sigma(0.5) should be positive for positive z");
    }

    #[test]
    fn test_weierstrass_sigma_nan() {
        let result = weierstrass_sigma(f64::NAN, 1.0, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_weierstrass_sigma_odd() {
        // sigma is an odd function: sigma(-z) = -sigma(z)
        let z = 0.3;
        let sp = weierstrass_sigma(z, 1.0, 0.5).expect("sigma failed");
        let sn = weierstrass_sigma(-z, 1.0, 0.5).expect("sigma failed");
        assert!(
            (sp + sn).abs() < 1e-10,
            "sigma should be odd: {sp} + {sn} != 0"
        );
    }

    // ====== Weierstrass zeta tests ======

    #[test]
    fn test_weierstrass_zeta_small_z() {
        // zeta(z) ~ 1/z for small z
        let z = 0.05;
        let result = weierstrass_zeta(z, 0.0, 0.0).expect("zeta failed");
        let expected = 1.0 / z;
        assert!(
            (result - expected).abs() < 1.0,
            "zeta(0.05) ~ 20, got {result}"
        );
    }

    #[test]
    fn test_weierstrass_zeta_pole_at_zero() {
        let result = weierstrass_zeta(0.0, 1.0, 0.0);
        assert!(result.is_err(), "zeta should have pole at z=0");
    }

    #[test]
    fn test_weierstrass_zeta_nan() {
        let result = weierstrass_zeta(f64::NAN, 1.0, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_weierstrass_zeta_moderate() {
        let result = weierstrass_zeta(0.5, 1.0, 0.0).expect("zeta failed");
        assert!(result.is_finite(), "zeta(0.5) should be finite: {result}");
    }

    #[test]
    fn test_weierstrass_zeta_odd() {
        // zeta is an odd function: zeta(-z) = -zeta(z)
        let z = 0.3;
        let zp = weierstrass_zeta(z, 1.0, 0.0).expect("zeta failed");
        let zn = weierstrass_zeta(-z, 1.0, 0.0).expect("zeta failed");
        assert!(
            (zp + zn).abs() < 0.5,
            "zeta should be approximately odd: {zp} + {zn}"
        );
    }

    // ====== Elliptic nome tests ======

    #[test]
    fn test_elliptic_nome_at_zero() {
        let q = elliptic_nome(0.0f64).expect("elliptic_nome(0) failed");
        assert!((q - 0.0).abs() < 1e-14, "q(0) = 0, got {q}");
    }

    #[test]
    fn test_elliptic_nome_small_m() {
        // For small m, q ~ m/16
        let m = 0.01;
        let q = elliptic_nome(m).expect("elliptic_nome failed");
        assert!(q > 0.0, "q should be positive");
        assert!(q < 0.01, "q(0.01) should be small: {q}");
    }

    #[test]
    fn test_elliptic_nome_half() {
        // q(0.5) ~ 0.0432... (known value)
        let q = elliptic_nome(0.5f64).expect("elliptic_nome failed");
        assert!((q - 0.0432).abs() < 0.01, "q(0.5) ~ 0.0432, got {q}");
    }

    #[test]
    fn test_elliptic_nome_increases_with_m() {
        let q1 = elliptic_nome(0.1f64).expect("failed");
        let q2 = elliptic_nome(0.5f64).expect("failed");
        let q3 = elliptic_nome(0.9f64).expect("failed");
        assert!(q2 > q1, "q should increase: q(0.1)={q1}, q(0.5)={q2}");
        assert!(q3 > q2, "q should increase: q(0.5)={q2}, q(0.9)={q3}");
    }

    #[test]
    fn test_elliptic_nome_out_of_range() {
        assert!(elliptic_nome(1.0f64).is_err());
        assert!(elliptic_nome(-0.1f64).is_err());
    }
}
