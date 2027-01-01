//! Ellipsoidal harmonics functions
//!
//! This module implements the ellipsoidal harmonic functions of potential
//! theory.  They are solutions to Laplace's equation in ellipsoidal
//! coordinates, used in geodesy, geophysics and electrostatics.
//!
//! ## Conventions
//!
//! All functions follow `scipy.special`: h² and k² are the squared semi-focal
//! distances with `0 < h² < k²`, the degree is `n ≥ 0` and the order is
//! `p = 1, …, 2n + 1`.  The functions are normalised so that `E(s) ~ sⁿ` for
//! large `s`.  The orders run through the four Lamé classes K, L, M, N.
//!
//! ## Method
//!
//! A Lamé function of the first kind is a product of `s`, `√|s² − h²|`,
//! `√|s² − k²|` and a polynomial in `s²`.  By the theorem of Heine and
//! Stieltjes the zeros of that polynomial are the equilibrium positions of
//! unit charges between fixed charges at 0, h² and k²; there is exactly one
//! equilibrium for each distribution of the zeros over the two intervals
//! (Whittaker & Watson, §23.46).  The energy is convex, so that Newton's
//! method with step control always finds it.
//!
//! ## References
//!
//! - Hobson, E.W. "The Theory of Spherical and Ellipsoidal Harmonics" (1931)
//! - Whittaker, E.T. & Watson, G.N. "A Course of Modern Analysis", chapter 23
//! - Bardhan, J.P. & Knepley, M.G. "Computational science and re-discovery:
//!   open-source implementation of ellipsoidal harmonics for problems in
//!   potential theory", Comput. Sci. Discov. 5 (2012)

use crate::{SpecialError, SpecialResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_PI_2, PI};

/// A Lamé function of the first kind in units of k: `h² → h²/k²`, `k² → 1`.
struct Lame {
    degree: usize,
    /// Exponents of `s`, `√|s² − h²|`, `√|s² − k²|`: 0 or 1
    powers: [usize; 3],
    /// Zeros of the polynomial factor in `s²`
    zeros: Vec<f64>,
}

fn check_order(n: usize, p: usize) -> SpecialResult<()> {
    if p == 0 || p > 2 * n + 1 {
        return Err(SpecialError::ValueError(format!(
            "Order p must be between 1 and 2n + 1 = {}, got {p}",
            2 * n + 1
        )));
    }
    Ok(())
}

fn check_axes(h2: f64, k2: f64) -> SpecialResult<()> {
    if !(h2 > 0.0 && h2 < k2 && k2.is_finite()) {
        return Err(SpecialError::ValueError(format!(
            "Parameters must satisfy 0 < h² < k², got h² = {h2}, k² = {k2}"
        )));
    }
    Ok(())
}

/// Gradient and Hessian of the energy of the charges; the gradient is Stieltjes' system
/// `Σ 1/(θᵢ − θₗ) + ½ Σ γⱼ/(θᵢ − aⱼ) = 0`.
macro_rules! stieltjes_system {
    ($name:ident, $float:ty, $zero:expr) => {
        fn $name(
            zeros: &[$float],
            fixed: &[$float; 3],
            weights: &[f64; 3],
        ) -> (Vec<$float>, Vec<Vec<$float>>) {
            let size = zeros.len();
            let mut gradient = vec![$zero; size];
            let mut hessian = vec![vec![$zero; size]; size];
            for i in 0..size {
                for l in 0..size {
                    if l != i {
                        let inverse = 1.0 / (zeros[i] - zeros[l]);
                        gradient[i] += inverse;
                        hessian[i][i] += inverse * inverse;
                        hessian[i][l] = -inverse * inverse;
                    }
                }
                for (a, w) in fixed.iter().zip(weights) {
                    let inverse = 1.0 / (zeros[i] - a);
                    gradient[i] += *w * inverse;
                    hessian[i][i] += *w * inverse * inverse;
                }
            }
            (gradient, hessian)
        }
    };
}
stieltjes_system!(stieltjes, f64, 0.0);
stieltjes_system!(complex_stieltjes, Complex64, Complex64::new(0.0, 0.0));

/// Gaussian elimination; the matrices are diagonally dominant.
macro_rules! eliminate {
    ($matrix:expr, $rhs:expr) => {{
        let (matrix, rhs) = (&mut $matrix, &mut $rhs);
        let size = rhs.len();
        for i in 0..size {
            let pivot = matrix[i].clone();
            for r in i + 1..size {
                let factor = matrix[r][i] / pivot[i];
                for c in i..size {
                    matrix[r][c] -= factor * pivot[c];
                }
                let change = factor * rhs[i];
                rhs[r] -= change;
            }
        }
        for i in (0..size).rev() {
            for c in i + 1..size {
                let change = matrix[i][c] * rhs[c];
                rhs[i] -= change;
            }
            rhs[i] = rhs[i] / matrix[i][i];
        }
    }};
}

impl Lame {
    /// The function with `0 < ratio = h²/k² < 1`.
    fn new(ratio: f64, degree: usize, p: usize) -> SpecialResult<Self> {
        let r = degree / 2;
        let odd = degree % 2;
        // (number of functions, powers of the three factors)
        let classes = [
            (r + 1, [odd, 0, 0]),
            (degree - r, [1 - odd, 1, 0]),
            (degree - r, [1 - odd, 0, 1]),
            (r, [odd, 1, 1]),
        ];
        let mut index = p - 1;
        let mut found = None;
        for (count, powers) in classes {
            if index < count {
                found = Some((count - 1, powers));
                break;
            }
            index -= count;
        }
        let Some((size, powers)) = found else {
            return Err(SpecialError::ValueError(
                "ellipsoidal order out of range".to_string(),
            ));
        };
        // Zeros below and above h²
        let below = index;
        let weights = powers.map(|e| 0.25 + 0.5 * e as f64);
        let fixed = [0.0, ratio, 1.0];
        let spread = |low: f64, high: f64, count: usize| {
            (1..=count).map(move |j| {
                let angle = FRAC_PI_2 * j as f64 / (count as f64 + 1.0);
                low + (high - low) * angle.sin().powi(2)
            })
        };
        let mut zeros: Vec<f64> = spread(0.0, ratio, below)
            .chain(spread(ratio, 1.0, size - below))
            .collect();
        let inside = |zeros: &[f64]| {
            let ends = |i: usize| {
                let low = if i < below { 0.0 } else { ratio };
                let high = if i < below { ratio } else { 1.0 };
                let low = if i == 0 || i == below {
                    low
                } else {
                    zeros[i - 1]
                };
                let high = if i + 1 == below || i + 1 == size {
                    high
                } else {
                    zeros[i + 1]
                };
                (low, high)
            };
            (0..size).all(|i| {
                let (low, high) = ends(i);
                zeros[i] > low && zeros[i] < high
            })
        };
        for _ in 0..500 {
            let (mut step, mut hessian) = stieltjes(&zeros, &fixed, &weights);
            let gradient = step.clone();
            eliminate!(hessian, step);
            // Newton decrement: the energy is self-concordant
            let decrement = gradient
                .iter()
                .zip(&step)
                .map(|(g, s)| g * s)
                .sum::<f64>()
                .max(0.0)
                .sqrt();
            let mut factor = if decrement > 0.25 {
                1.0 / (1.0 + 2.0 * decrement)
            } else {
                1.0
            };
            let next = loop {
                let next: Vec<f64> = zeros
                    .iter()
                    .zip(&step)
                    .map(|(z, s)| z + factor * s)
                    .collect();
                if inside(&next) {
                    break next;
                }
                factor *= 0.5;
                if factor < 1e-12 {
                    break zeros.clone();
                }
            };
            let done = zeros
                .iter()
                .zip(&next)
                .all(|(a, b)| (a - b).abs() <= 4e-16 * a.abs());
            zeros = next;
            if done || decrement < 1e-15 {
                return Ok(Lame {
                    degree,
                    powers,
                    zeros,
                });
            }
        }
        if zeros.is_empty() {
            return Ok(Lame {
                degree,
                powers,
                zeros,
            });
        }
        let (gradient, hessian) = stieltjes(&zeros, &fixed, &weights);
        // Rounding may keep the last digit moving
        if gradient
            .iter()
            .enumerate()
            .all(|(i, g)| g.abs() <= 1e-12 * hessian[i][i].sqrt())
        {
            return Ok(Lame {
                degree,
                powers,
                zeros,
            });
        }
        Err(SpecialError::ConvergenceError(
            "ellipsoidal harmonic: the zeros were not found".to_string(),
        ))
    }

    /// `E(s)` in units of k
    fn value(&self, ratio: f64, s: f64) -> f64 {
        let square = s * s;
        let mut value: f64 = self.zeros.iter().map(|z| square - z).product();
        if self.powers[0] == 1 {
            value *= s;
        }
        let root = ratio.sqrt();
        if self.powers[1] == 1 {
            value *= ((s - root) * (s + root)).abs().sqrt();
        }
        if self.powers[2] == 1 {
            value *= ((s - 1.0) * (s + 1.0)).abs().sqrt();
        }
        value
    }

    /// `E(s)²` for given `s²`, `|s² − h²|` and `|s² − k²|` in units of k
    fn square(&self, s2: f64, from_h: f64, from_k: f64) -> f64 {
        let polynomial: f64 = self.zeros.iter().map(|z| s2 - z).product();
        let mut value = polynomial * polynomial;
        for (power, factor) in self.powers.iter().zip([s2, from_h, from_k]) {
            if *power == 1 {
                value *= factor;
            }
        }
        value
    }
}

/// Ellipsoidal harmonic functions of the first kind E_n^p(s), Lamé functions
///
/// Equals `scipy.special.ellip_harm(h2, k2, n, p, s)`.
///
/// # Arguments
///
/// * `h2` - Parameter h², `0 < h² < k²`
/// * `k2` - Parameter k²
/// * `n` - Degree (n ≥ 0)
/// * `p` - Order (1 ≤ p ≤ 2n + 1)
/// * `s` - Coordinate
///
/// # Returns
///
/// The value of the ellipsoidal harmonic.  The square roots in it are taken of
/// absolute values, so that the function is real in all three ranges
/// `|s| < h`, `h < |s| < k` and `|s| > k`.
///
/// # Errors
///
/// Parameters outside of the ranges above are rejected.
///
/// # Examples
///
/// ```
/// use scirs2_special::ellip_harm;
///
/// // scipy.special.ellip_harm(5, 8, 1, 1, 2.5) = 2.5
/// let w = ellip_harm(5.0, 8.0, 1, 1, 2.5).expect("valid arguments");
/// assert!((w - 2.5).abs() < 1e-14);
///
/// // The order runs from 1 to 2n + 1
/// assert!(ellip_harm(5.0, 8.0, 1, 4, 2.5).is_err());
/// ```
pub fn ellip_harm(h2: f64, k2: f64, n: usize, p: usize, s: f64) -> SpecialResult<f64> {
    check_axes(h2, k2)?;
    check_order(n, p)?;
    let ratio = h2 / k2;
    let k = k2.sqrt();
    Ok(Lame::new(ratio, n, p)?.value(ratio, s / k) * k.powi(n as i32))
}

/// Ellipsoidal harmonic functions of the second kind F_n^p(s)
///
/// Computes `F(s) = (2n + 1) E(s) ∫ₛ^∞ dt / (E(t)² √((t² − k²)(t² − h²)))`, which
/// decays like `s^{-n-1}`.  Equals `scipy.special.ellip_harm_2(h2, k2, n, p, s)`.
///
/// # Arguments
///
/// * `h2` - Parameter h², `0 < h² < k²`
/// * `k2` - Parameter k²
/// * `n` - Degree (n ≥ 0)
/// * `p` - Order (1 ≤ p ≤ 2n + 1)
/// * `s` - Coordinate, `s > k`
///
/// # Errors
///
/// Parameters outside of the ranges above are rejected.
///
/// # Examples
///
/// ```
/// use scirs2_special::ellip_harm_2;
///
/// // scipy.special.ellip_harm_2(5, 8, 2, 1, 10) = 0.00108056853382
/// let w = ellip_harm_2(5.0, 8.0, 2, 1, 10.0).expect("valid arguments");
/// assert!((w - 0.00108056853382).abs() < 1e-12);
/// ```
pub fn ellip_harm_2(h2: f64, k2: f64, n: usize, p: usize, s: f64) -> SpecialResult<f64> {
    check_axes(h2, k2)?;
    check_order(n, p)?;
    if s.is_nan() {
        return Ok(f64::NAN);
    }
    let k = k2.sqrt();
    if s <= k {
        return Err(SpecialError::DomainError(format!(
            "ellip_harm_2: s must be greater than k = {k}, got {s}"
        )));
    }
    if s.is_infinite() {
        return Ok(0.0);
    }
    let ratio = h2 / k2;
    let lame = Lame::new(ratio, n, p)?;
    // With t = s/w the integral runs over 0 < w < 1, and E(t) = tⁿ Ẽ(w) with Ẽ(0) = 1
    let inverse_square = k2 / (s * s);
    // 1 − c w²/s² from 1 − w, also where s is close to k
    let gap_k = (s - k) * (s + k) / (s * s);
    let gap_h = 1.0 - ratio * inverse_square;
    let integrand = |w: f64, complement: f64| {
        let above = complement * (1.0 + w);
        let from_k = gap_k + inverse_square * above;
        let from_h = gap_h + ratio * inverse_square * above;
        let mut denominator: f64 = lame
            .zeros
            .iter()
            .map(|z| 1.0 - z * inverse_square * w * w)
            .product();
        denominator *= denominator;
        if lame.powers[1] == 1 {
            denominator *= from_h;
        }
        if lame.powers[2] == 1 {
            denominator *= from_k;
        }
        w.powi(2 * n as i32) / (denominator * (from_h * from_k).sqrt())
    };
    let integral = tanh_sinh(integrand).ok_or_else(|| {
        SpecialError::ConvergenceError("ellip_harm_2: the integral did not converge".to_string())
    })?;
    let mut outer: f64 = lame
        .zeros
        .iter()
        .map(|z| 1.0 - z * inverse_square)
        .product();
    if lame.powers[1] == 1 {
        outer *= gap_h.sqrt();
    }
    if lame.powers[2] == 1 {
        outer *= gap_k.sqrt();
    }
    Ok((2 * n + 1) as f64 * outer * integral * s.powi(-(n as i32) - 1))
}

/// Double exponential quadrature over (0, 1); the integrand receives `w` and `1 − w`.
fn tanh_sinh(f: impl Fn(f64, f64) -> f64) -> Option<f64> {
    let term = |t: f64| {
        let u = PI * t.sinh();
        let (w, complement) = (1.0 / (1.0 + (-u).exp()), 1.0 / (1.0 + u.exp()));
        let weight = PI * t.cosh() * w * complement;
        if weight < 1e-300 {
            0.0
        } else {
            f(w, complement) * weight
        }
    };
    const RANGE: f64 = 5.0;
    let mut h = 0.5;
    let sum = |h: f64, first: f64, stride: f64| {
        let mut total = 0.0;
        let mut t = first;
        while t <= RANGE {
            total += term(t) + term(-t);
            t += stride * h;
        }
        total
    };
    let mut total = term(0.0) + sum(h, h, 1.0);
    for _ in 0..9 {
        let previous = total * h;
        h *= 0.5;
        total += sum(h, h, 2.0);
        if (total * h - previous).abs() <= 1e-14 * (total * h).abs() {
            return Some(total * h);
        }
    }
    None
}

/// Ellipsoidal harmonic normalization constants γ_n^p
///
/// Computes
/// `γ = 8 ∫₀ʰ dx ∫ₕᵏ dy (y² − x²) (E(x) E(y))² / √((k² − y²)(y² − h²)(h² − x²)(k² − x²))`,
/// the squared norm of a surface ellipsoidal harmonic.  Equals
/// `scipy.special.ellip_normal(h2, k2, n, p)`.
///
/// # Arguments
///
/// * `h2` - Parameter h², `0 < h² < k²`
/// * `k2` - Parameter k²
/// * `n` - Degree (n ≥ 0)
/// * `p` - Order (1 ≤ p ≤ 2n + 1)
///
/// # Errors
///
/// Parameters outside of the ranges above are rejected.
///
/// # Examples
///
/// ```
/// use scirs2_special::ellip_normal;
///
/// // scipy.special.ellip_normal(5, 8, 3, 7) = 1723.38796997
/// let w = ellip_normal(5.0, 8.0, 3, 7).expect("valid arguments");
/// assert!((w - 1723.38796997).abs() < 1e-7);
/// ```
pub fn ellip_normal(h2: f64, k2: f64, n: usize, p: usize) -> SpecialResult<f64> {
    check_axes(h2, k2)?;
    check_order(n, p)?;
    let ratio = h2 / k2;
    let lame = Lame::new(ratio, n, p)?;
    let width = (k2 - h2) / k2;
    // y² − x² = (y² − h²) + (h² − x²) splits the double integral into products of integrals
    // over smooth functions of period π: x² = h² sin²φ and y² = h² + (k² − h²) sin²φ
    let inner = |sin2: f64, cos2: f64| {
        let (x2, from_h) = (ratio * sin2, ratio * cos2);
        let from_k = width + from_h;
        let e = lame.square(x2, from_h, from_k) / from_k.sqrt();
        (e, e * from_h)
    };
    let outer = |sin2: f64, cos2: f64| {
        let (from_h, from_k) = (width * sin2, width * cos2);
        let y2 = ratio + from_h;
        let e = lame.square(y2, from_h, from_k) / y2.sqrt();
        (e, e * from_h)
    };
    let failure = || SpecialError::ConvergenceError("ellip_normal: no convergence".to_string());
    let (x0, x1) = periodic_integrals(inner).ok_or_else(failure)?;
    let (y0, y1) = periodic_integrals(outer).ok_or_else(failure)?;
    Ok(8.0 * (y1 * x0 + y0 * x1) * k2.powi(2 * n as i32))
}

/// Trapezoidal rule on (0, π/2) for even functions of period π, given as functions of sin² and
/// cos².
fn periodic_integrals(f: impl Fn(f64, f64) -> (f64, f64)) -> Option<(f64, f64)> {
    let mut count = 8_usize;
    let ends = (f(0.0, 1.0), f(1.0, 0.0));
    let mut total = (0.5 * (ends.0 .0 + ends.1 .0), 0.5 * (ends.0 .1 + ends.1 .1));
    let mut add = |count: usize, stride: usize| {
        let mut j = 1;
        while j < count {
            let (s, c) = (FRAC_PI_2 * j as f64 / count as f64).sin_cos();
            let value = f(s * s, c * c);
            total.0 += value.0;
            total.1 += value.1;
            j += stride;
        }
        let h = FRAC_PI_2 / count as f64;
        (total.0 * h, total.1 * h)
    };
    let mut previous = add(count, 1);
    while count < 1 << 22 {
        count *= 2;
        let current = add(count, 2);
        if (current.0 - previous.0).abs() <= 1e-14 * current.0.abs()
            && (current.1 - previous.1).abs() <= 1e-14 * current.1.abs()
        {
            return Some(current);
        }
        previous = current;
    }
    None
}

/// Array version of ellipsoidal harmonics
///
/// Computes [`ellip_harm`] for an array of coordinate values.
///
/// # Arguments
///
/// * `h2` - Parameter h², `0 < h² < k²`
/// * `k2` - Parameter k²
/// * `n` - Degree (n ≥ 0)
/// * `p` - Order (1 ≤ p ≤ 2n + 1)
/// * `s_array` - Array of coordinate values
///
/// # Returns
///
/// Array of ellipsoidal harmonic values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_special::ellip_harm_array;
///
/// let s_values = Array1::linspace(1.0, 3.0, 10);
/// let result = ellip_harm_array(0.05, 0.1, 2, 1, &s_values.view()).expect("valid arguments");
/// assert_eq!(result.len(), 10);
/// ```
pub fn ellip_harm_array(
    h2: f64,
    k2: f64,
    n: usize,
    p: usize,
    s_array: &ArrayView1<f64>,
) -> SpecialResult<Array1<f64>> {
    check_axes(h2, k2)?;
    check_order(n, p)?;
    let (ratio, k) = (h2 / k2, k2.sqrt());
    let lame = Lame::new(ratio, n, p)?;
    let scale = k.powi(n as i32);
    Ok(s_array.mapv(|s| lame.value(ratio, s / k) * scale))
}

/// Normalisation factors of an expansion in ellipsoidal harmonics
///
/// The coefficient of `E_n^p(x) E_n^p(y)` in the expansion of a function `f` on
/// an ellipsoid is `1/γ_n^p` times the integral of `f E_n^p(x) E_n^p(y)` with
/// the weight given at [`ellip_normal`].  This function returns the factors
/// `1/γ_n^p`.
///
/// # Arguments
///
/// * `h2` - Parameter h², `0 < h² < k²`
/// * `k2` - Parameter k²
/// * `max_degree` - Largest degree n
/// * `max_order` - Largest order p, at most `2 * max_degree + 1`
///
/// # Returns
///
/// Array of shape `(max_degree + 1, max_order + 1)` with `1/γ_n^p` at `[n, p]`.
/// Orders start at 1; the column `p = 0` and the entries with `p > 2n + 1` are 0.
///
/// # Examples
///
/// ```
/// use scirs2_special::{ellip_harm_coefficients, ellip_normal};
///
/// let factors = ellip_harm_coefficients(0.05, 0.1, 5, 3).expect("valid arguments");
/// assert_eq!(factors.dim(), (6, 4));
/// let norm = ellip_normal(0.05, 0.1, 2, 3).expect("valid arguments");
/// assert!((factors[[2, 3]] * norm - 1.0).abs() < 1e-14);
/// ```
pub fn ellip_harm_coefficients(
    h2: f64,
    k2: f64,
    max_degree: usize,
    max_order: usize,
) -> SpecialResult<Array2<f64>> {
    check_axes(h2, k2)?;
    if max_order > 2 * max_degree + 1 {
        return Err(SpecialError::ValueError(
            "Maximum order cannot exceed 2 * max_degree + 1".to_string(),
        ));
    }
    let mut factors = Array2::zeros((max_degree + 1, max_order + 1));
    for n in 0..=max_degree {
        for p in 1..=max_order.min(2 * n + 1) {
            factors[[n, p]] = ellip_normal(h2, k2, n, p)?.recip();
        }
    }
    Ok(factors)
}

/// Complex ellipsoidal harmonics
///
/// Analytic continuation of [`ellip_harm`] from real `s > k` and real h², k² to
/// complex values.  The branch cuts of the square roots are the segments from
/// −h to h and from −k to k.
///
/// # Arguments
///
/// * `h2` - Parameter h², with `0 < Re h² < Re k²`
/// * `k2` - Parameter k²
/// * `n` - Degree (n ≥ 0)
/// * `p` - Order (1 ≤ p ≤ 2n + 1)
/// * `z` - Complex coordinate
///
/// # Returns
///
/// Complex value of the ellipsoidal harmonic
///
/// # Examples
///
/// ```
/// use scirs2_core::numeric::Complex64;
/// use scirs2_special::{ellip_harm, ellip_harm_complex};
///
/// let real = |x| Complex64::new(x, 0.0);
/// let w = ellip_harm_complex(real(5.0), real(8.0), 3, 2, real(4.0)).expect("valid arguments");
/// let expected = ellip_harm(5.0, 8.0, 3, 2, 4.0).expect("valid arguments");
/// assert!((w - expected).norm() < 1e-12 * expected.abs());
/// ```
pub fn ellip_harm_complex(
    h2: Complex64,
    k2: Complex64,
    n: usize,
    p: usize,
    z: Complex64,
) -> SpecialResult<Complex64> {
    check_axes(h2.re, k2.re)?;
    check_order(n, p)?;
    let real = Lame::new(h2.re / k2.re, n, p)?;
    let weights = real.powers.map(|e| 0.25 + 0.5 * e as f64);
    let mut zeros: Vec<Complex64> = real
        .zeros
        .iter()
        .map(|t| Complex64::new(t * k2.re, 0.0))
        .collect();
    // Newton's method along the straight line from the real parameters
    let failure = || {
        SpecialError::ConvergenceError("ellip_harm_complex: the zeros were not found".to_string())
    };
    let steps = if h2.im == 0.0 && k2.im == 0.0 {
        1
    } else {
        8 + (16.0 * (h2.im.abs() + k2.im.abs()) / h2.re.min(k2.re - h2.re)).min(1e4) as usize
    };
    for step in 1..=steps {
        let share = step as f64 / steps as f64;
        let fixed = [
            Complex64::new(0.0, 0.0),
            Complex64::new(h2.re, share * h2.im),
            Complex64::new(k2.re, share * k2.im),
        ];
        let mut converged = zeros.is_empty();
        for _ in 0..50 {
            if converged {
                break;
            }
            let (mut change, mut hessian) = complex_stieltjes(&zeros, &fixed, &weights);
            eliminate!(hessian, change);
            converged = true;
            for (zero, c) in zeros.iter_mut().zip(&change) {
                *zero += c;
                converged &= c.norm() <= 1e-14 * zero.norm();
            }
        }
        if !converged {
            return Err(failure());
        }
    }
    let square = z * z;
    let mut value = zeros.iter().fold(Complex64::new(1.0, 0.0), |product, t| {
        product * (square - t)
    });
    if real.powers[0] == 1 {
        value *= z;
    }
    for (power, a) in real.powers[1..].iter().zip([h2, k2]) {
        if *power == 1 {
            // z √(1 − a/z²) instead of √(z² − a) gives the cut between the two branch points
            value *= if z.norm() == 0.0 {
                (-a).sqrt()
            } else {
                z * (Complex64::new(1.0, 0.0) - a / square).sqrt()
            };
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn degree_two_has_closed_forms() {
        let (h2, k2) = (5.0_f64, 8.0_f64);
        // Zeros of 3θ² − 2(h² + k²)θ + h²k²
        let root = ((h2 + k2).powi(2) - 3.0 * h2 * k2).sqrt();
        for s in [0.0_f64, 1.3, 2.6, 2.828, 4.0, 1e3] {
            let expected = [
                s * s - (h2 + k2 + root) / 3.0,
                s * s - (h2 + k2 - root) / 3.0,
                s * (s * s - h2).abs().sqrt(),
                s * (s * s - k2).abs().sqrt(),
                ((s * s - h2) * (s * s - k2)).abs().sqrt(),
            ];
            for (i, want) in expected.into_iter().enumerate() {
                let got = ellip_harm(h2, k2, 2, i + 1, s).expect("value");
                assert!(
                    (got - want).abs() < 1e-13 * (s * s + k2),
                    "p={} s={s}",
                    i + 1
                );
            }
        }
    }

    #[test]
    fn arguments_outside_of_the_domain_are_rejected() {
        assert!(ellip_harm(-0.1, 0.05, 2, 1, 1.5).is_err());
        assert!(ellip_harm(0.1, -0.05, 2, 1, 1.5).is_err());
        assert!(ellip_harm(0.1, 0.05, 2, 1, 1.5).is_err(), "h² > k²");
        assert!(ellip_harm(0.0, 0.0, 2, 1, 1.5).is_err());
        assert!(
            ellip_harm(0.05, 0.1, 2, 0, 1.5).is_err(),
            "orders start at 1"
        );
        assert!(ellip_harm(0.05, 0.1, 2, 5, 1.5).is_ok());
        assert!(ellip_harm(0.05, 0.1, 2, 6, 1.5).is_err());
        assert!(ellip_harm_2(0.05, 0.1, 2, 1, 0.3).is_err(), "s < k");
        assert!(ellip_normal(0.1, 0.05, 2, 1).is_err());
        assert!(ellip_harm_coefficients(0.05, 0.1, 2, 6).is_err());
    }

    #[test]
    fn parity_in_the_coordinate() {
        // Both halves of the axis: E(−s) = ±E(s)
        for p in 1..=7 {
            let a = ellip_harm(0.4, 1.1, 3, p, 2.0).expect("value");
            let b = ellip_harm(0.4, 1.1, 3, p, -2.0).expect("value");
            assert_eq!(a.abs(), b.abs());
        }
    }

    #[test]
    fn nearly_spherical_limit() {
        // E(s) → sⁿ as h and k go to 0, and F(s) → s^{-n-1}
        for n in 0..6 {
            for p in 1..=2 * n + 1 {
                let e = ellip_harm(1e-12, 2e-12, n, p, 1.3).expect("value");
                assert_relative_eq!(e, 1.3_f64.powi(n as i32), max_relative = 1e-10);
                let f = ellip_harm_2(1e-12, 2e-12, n, p, 1.3).expect("value");
                assert_relative_eq!(f, 1.3_f64.powi(-(n as i32) - 1), max_relative = 1e-10);
            }
        }
    }

    #[test]
    fn extreme_axes_and_high_degree() {
        for (h2, k2) in [(1e-9, 1.0), (0.999_999, 1.0), (1.0, 1e12)] {
            for p in [1, 20, 41, 60, 81] {
                assert!(ellip_harm(h2, k2, 40, p, 0.3).expect("value").is_finite());
            }
        }
    }

    #[test]
    fn complex_parameters_match_the_closed_form() {
        let (h2, k2) = (Complex64::new(0.5, 0.4), Complex64::new(1.2, -0.3));
        let z = Complex64::new(1.5, 0.7);
        let sum = h2 + k2;
        let root = (sum * sum - h2 * k2 * 3.0).sqrt();
        for (p, want) in [
            (1, z * z - (sum + root) / 3.0),
            (2, z * z - (sum - root) / 3.0),
            (3, z * (z * z - h2).sqrt()),
            (4, z * (z * z - k2).sqrt()),
        ] {
            let got = ellip_harm_complex(h2, k2, 2, p, z).expect("value");
            assert!((got - want).norm() < 1e-13, "p={p}: {got} {want}");
        }
    }

    #[test]
    fn array_version_matches_the_scalar_one() {
        let s_values = Array1::linspace(0.0, 3.0, 10);
        let result = ellip_harm_array(0.05, 0.1, 4, 7, &s_values.view()).expect("values");
        for (r, &s) in result.iter().zip(&s_values) {
            assert_eq!(*r, ellip_harm(0.05, 0.1, 4, 7, s).expect("value"));
        }
    }
}
