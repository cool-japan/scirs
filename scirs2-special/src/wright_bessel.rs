//! Wright Bessel functions
//!
//! This module provides implementations of the Wright Bessel functions,
//! which are generalizations of Bessel functions.
//!
//! ## Functions
//!
//! * `wright_bessel(rho, beta, z)` - The Wright Bessel function J_{rho, beta}(z)
//! * `wright_bessel_zeros(rho, beta, n)` - The first n zeros of the Wright Bessel function
//!
//! ## Sign of the argument
//!
//! Wright's function is Φ(ρ, β; w) = Σ wᵏ / (k! Γ(ρk + β)).  The functions
//! here follow the convention of the Bessel functions, J_{ρ,β}(z) = Φ(ρ, β; −z).
//! `scipy.special.wright_bessel(a, b, x)` is Φ(a, b; x) = `wright_bessel(a, b, -x)`.
//!
//! ## Method
//!
//! The defining series where it does not cancel, otherwise Schläfli's integral
//! Φ = (1/2πi) ∫ s^{-β} exp(s + w s^{-ρ}) ds along the path of steepest descent
//! (Wright 1935), on which the trapezoidal rule converges exponentially.
//!
//! ## References
//!
//! 1. Wright, E. M. (1935). "The asymptotic expansion of the generalized Bessel function."
//!    Proceedings of the London Mathematical Society, 38(1), 257-270.
//! 2. Wong, R., & Zhao, Y. Q. (1999). "Exponential asymptotics of the Wright Bessel functions."
//!    Journal of Mathematical Analysis and Applications, 235(1), 285-298.

use crate::error::{SpecialError, SpecialResult};
use crate::gamma::real_kernels::{gammasgn_f64, lgamma_f64, rgamma_f64};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

/// A number `mantissa * exp(exponent)`.
#[derive(Clone, Copy)]
struct Scaled {
    mantissa: Complex64,
    exponent: f64,
}

impl Scaled {
    fn real(self) -> f64 {
        if self.mantissa.re == 0.0 {
            return 0.0;
        }
        // In two halves, so that only the result can overflow
        let half = (0.5 * self.exponent).exp();
        self.mantissa.re * half * half
    }

    fn complex(self) -> Complex64 {
        let half = (0.5 * self.exponent).exp();
        self.mantissa * half * half
    }
}

fn no_convergence() -> SpecialError {
    SpecialError::ConvergenceError(
        "Wright Bessel function: the contour integral did not converge".to_string(),
    )
}

/// Series for a real parameter and argument.  `None` if more than two digits cancel.
fn series(rho: f64, beta: f64, w: f64) -> Option<Scaled> {
    const MAX_TERMS: usize = 3000;
    let magnitude = w.abs();
    let log_w = magnitude.ln();
    let log_term = |k: f64| k * log_w - lgamma_f64(k + 1.0) - lgamma_f64(rho * k + beta);
    // The logarithm of the terms is concave as soon as ρk + β > 1, and the ratio of two
    // neighbours is about |w| / (k (ρk + β)^ρ)
    let ratio = |k: f64| magnitude / (k * (rho * k + beta).max(1.0).powf(rho));
    let mut peak = 0.0;
    while ratio(peak + 1.0) > 1.0 {
        peak += 1.0;
        if peak > 0.5 * MAX_TERMS as f64 {
            return None;
        }
    }
    let reference = if rho * peak + beta > 0.0 {
        log_term(peak)
    } else {
        0.0
    };
    // Products lose less than logarithms; they are safe while nothing over- or underflows
    let direct = magnitude < 300.0;
    let exponent = if direct { 0.0 } else { reference };
    let (mut sum, mut largest, mut power) = (0.0, 0.0_f64, 1.0);
    for k in 0..MAX_TERMS {
        let kf = k as f64;
        let argument = rho * kf + beta;
        if k > 0 {
            power *= w / kf;
        }
        let term = if direct && argument < 170.0 {
            power * rgamma_f64(argument)
        } else if argument <= 0.0 && argument == argument.floor() {
            0.0
        } else {
            let sign = if w < 0.0 && k % 2 == 1 { -1.0 } else { 1.0 };
            sign * gammasgn_f64(argument) * (log_term(kf) - exponent).exp()
        };
        sum += term;
        largest = largest.max(term.abs());
        // The terms with ρk + β ≤ 0 may vanish by themselves
        if kf > peak && argument > 1.0 && term.abs() <= 1e-18 * largest {
            return (sum.is_finite() && largest < 100.0 * f64::abs(sum)).then_some(Scaled {
                mantissa: Complex64::new(sum, 0.0),
                exponent,
            });
        }
    }
    None
}

/// The exponent `g(ℓ) = e^ℓ + w e^{-ρℓ} − bℓ` with `ℓ = ln s`, which keeps track of the
/// branch, along its path of steepest descent `g = g_saddle − τ²` from a saddle point.
struct Descent {
    rho: f64,
    /// `ln |w| + i arg w`; the argument may lie outside of (−π, π]
    log_w: Complex64,
    b: f64,
    saddle: Complex64,
    g_saddle: Complex64,
}

impl Descent {
    fn new(rho: f64, log_w: Complex64, b: f64, saddle: Complex64) -> Self {
        let mut path = Descent {
            rho,
            log_w,
            b,
            saddle,
            g_saddle: Complex64::new(0.0, 0.0),
        };
        let (s, t) = path.parts(saddle);
        path.g_saddle = s + t - saddle * b;
        path
    }

    /// The saddle point `s^{1+ρ} = ρw` for `b = 0`.
    fn at_origin_of_b(rho: f64, log_w: Complex64) -> Self {
        Self::new(rho, log_w, 0.0, (log_w + rho.ln()) / (1.0 + rho))
    }

    /// The parts `e^ℓ` and `w e^{-ρℓ}`.
    fn parts(&self, log: Complex64) -> (Complex64, Complex64) {
        (log.exp(), (self.log_w - log * self.rho).exp())
    }

    fn slope(&self, log: Complex64, tau: f64) -> Complex64 {
        let (s, t) = self.parts(log);
        Complex64::new(-2.0 * tau, 0.0) / (s - t * self.rho - self.b)
    }

    /// dℓ/dτ at the saddle, upwards.
    fn start(&self) -> Complex64 {
        let (s, t) = self.parts(self.saddle);
        let root = (Complex64::new(-2.0, 0.0) / (s + t * (self.rho * self.rho))).sqrt();
        if root.im < 0.0 {
            -root
        } else {
            root
        }
    }

    /// Moves `ℓ` from `tau` to `tau + h`.
    fn advance(&self, log: Complex64, tau: f64, h: f64) -> Option<Complex64> {
        let step = 0.5 * h;
        let (mut log, mut tau) = (log, tau);
        for _ in 0..2 {
            let mut next = if tau == 0.0 {
                log + self.start() * step
            } else {
                let half = log + self.slope(log, tau) * (0.5 * step);
                log + self.slope(half, tau + 0.5 * step) * step
            };
            tau += step;
            let mut converged = false;
            for _ in 0..30 {
                let (s, t) = self.parts(next);
                // Near the saddle the rounding error of this difference is harmless, because
                // the integrand is stationary there
                let defect = self.g_saddle - tau * tau - (s + t - next * self.b);
                let change = defect / (s - t * self.rho - self.b);
                next += change;
                if !next.is_finite() || change.norm() > 1.0 {
                    return None;
                }
                if change.norm() < 1e-11 {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return None;
            }
            log = next;
        }
        Some(log)
    }

    /// `∫ exp(g − g_saddle − cℓ) dℓ` with step `h` over `τ > 0` and, if `both`, over `τ < 0`.
    /// The flag tells whether the branch `τ < 0` ends at the origin of the `s` plane.
    fn integrate(&self, c: Complex64, h: f64, both: bool) -> Option<(Complex64, Complex64, bool)> {
        let amplitude = |log: Complex64| (-c * (log - self.saddle)).exp();
        let center = self.start() * (0.5 * h);
        let mut parts = [center, center];
        let mut to_origin = false;
        for (direction, part) in parts.iter_mut().enumerate() {
            if direction == 1 && !both {
                break;
            }
            let h = if direction == 0 { h } else { -h };
            let (mut log, mut tau) = (self.saddle, 0.0);
            let mut largest = part.norm();
            for _ in 0..4000 {
                log = self.advance(log, tau, h)?;
                tau += h;
                let term = amplitude(log) * self.slope(log, tau) * ((-tau * tau).exp() * h.abs());
                *part += term;
                largest = largest.max(term.norm());
                if tau * tau > 30.0 && term.norm() < 1e-17 * largest {
                    break;
                }
            }
            if direction == 1 {
                to_origin = log.re < self.saddle.re;
            }
        }
        Some((parts[0], parts[1], to_origin))
    }
}

/// Halves the step until two trapezoidal sums agree.
fn refine(evaluate: impl Fn(f64) -> Option<Complex64>, scale: f64) -> SpecialResult<Complex64> {
    let mut h = 0.5;
    let mut previous = evaluate(h);
    for _ in 0..7 {
        h *= 0.5;
        let current = evaluate(h);
        if let (Some(a), Some(b)) = (previous, current) {
            if (a - b).norm() <= 1e-12 * scale.max(b.norm()) {
                return Ok(b);
            }
        }
        previous = current;
    }
    Err(no_convergence())
}

/// The contour integral for real parameters and `w ≠ 0`.
///
/// For negative β the saddle points can meet on the negative axis, too.  Then a smaller part
/// of the power of `s` shapes the path.
fn real_contour(rho: f64, beta: f64, w: f64) -> SpecialResult<Scaled> {
    real_contour_shaped(rho, beta, w, 1.0)
        .or_else(|_| real_contour_shaped(rho, beta, w, 0.7))
        .or_else(|_| real_contour_shaped(rho, beta, w, 0.4))
}

fn real_contour_shaped(rho: f64, beta: f64, w: f64, share: f64) -> SpecialResult<Scaled> {
    let power = beta - 1.0;
    let log_w = Complex64::new(w.abs().ln(), if w < 0.0 { PI } else { 0.0 });
    // Saddle points solve s − ρ w s^{-ρ} = b.  For w < 0 and b > 0 there is a pair on the
    // positive axis as long as ρ|w| is below the maximum of s^ρ (b − s).
    let bound = |b: f64| ((rho * b / (1.0 + rho)).ln() * rho).exp() * b / (1.0 + rho);
    let coupling = rho * w.abs();
    let on_axis = w > 0.0 || (power > 0.0 && coupling < 0.6 * bound(power));
    // The two saddle points must not come close to each other.  Where they would, part of the
    // power of s is left in the amplitude.
    let b = if w < 0.0 && !on_axis && power > 0.0 {
        power.min((coupling / 1.6 / bound(1.0)).powf(1.0 / (1.0 + rho)))
    } else if power < 0.0 {
        share * power
    } else {
        power
    };
    let path = if on_axis {
        // ln s − ln(b + ρ w s^{-ρ}) = 0 is monotonic to the right of the other saddle point
        let residual = |log: f64| log.exp() - rho * w * (-rho * log).exp() - b;
        let mut low = if w < 0.0 {
            (rho * b / (1.0 + rho)).ln()
        } else {
            -700.0
        };
        let mut high = (b.max(0.0) + (coupling.ln() / (1.0 + rho)).exp()).ln() + 1.0;
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if residual(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        Descent::new(rho, log_w, b, Complex64::new(high, 0.0))
    } else {
        let mut path = Descent::at_origin_of_b(rho, log_w);
        const STEPS: usize = 32;
        for k in 1..=STEPS {
            path.b = b * k as f64 / STEPS as f64;
            for _ in 0..20 {
                let (s, t) = path.parts(path.saddle);
                let change = (s - t * rho - path.b) / (s + t * (rho * rho));
                path.saddle -= change;
                if change.norm() < 1e-15 {
                    break;
                }
            }
        }
        if !path.saddle.is_finite() || path.saddle.im <= 0.0 {
            return Err(no_convergence());
        }
        Descent::new(rho, log_w, b, path.saddle)
    };
    let rest = Complex64::new(power - b, 0.0);
    // The path is symmetric.  It consists of two halves that meet at a saddle point on the
    // axis, or of two branches, each through one saddle point, that meet at the origin.
    let at_saddle = path.g_saddle - rest * path.saddle;
    let turn = Complex64::new(0.0, at_saddle.im).exp() / Complex64::new(0.0, PI);
    let value = refine(
        |h| {
            let (outer, inner, _) = path.integrate(rest, h, !on_axis)?;
            let half = if on_axis { outer } else { outer + inner };
            Some(Complex64::new((half * turn).re, 0.0))
        },
        path.start().norm() / PI.sqrt(),
    )?;
    Ok(Scaled {
        mantissa: value,
        exponent: at_saddle.re,
    })
}

/// The contour integral for complex parameters and `w ≠ 0`.
fn complex_contour(rho: f64, beta: Complex64, w: Complex64) -> SpecialResult<Complex64> {
    if w.im < 0.0 {
        return Ok(complex_contour(rho, beta.conj(), w.conj())?.conj());
    }
    let (log_norm, phase) = (w.norm().ln(), w.im.atan2(w.re));
    let upper = Descent::at_origin_of_b(rho, Complex64::new(log_norm, phase));
    // The saddle point next to the negative axis from below, mirrored
    let lower = Descent::at_origin_of_b(rho, Complex64::new(log_norm, 2.0 * PI - phase));
    let power = beta - 1.0;
    let at_saddle = upper.g_saddle - power * upper.saddle;
    let at_lower = lower.g_saddle - power.conj() * lower.saddle;
    let value = refine(
        |h| {
            let (outer, inner, to_origin) = upper.integrate(power, h, true)?;
            let mut sum = outer + inner;
            if to_origin {
                let (outer, inner, lower_to_origin) = lower.integrate(power.conj(), h, true)?;
                if !lower_to_origin {
                    return None;
                }
                sum -= (outer + inner).conj() * (at_lower.conj() - at_saddle).exp();
            }
            Some(sum / Complex64::new(0.0, 2.0 * PI))
        },
        upper.start().norm() / PI.sqrt(),
    )?;
    Ok(Scaled {
        mantissa: value * Complex64::new(0.0, at_saddle.im).exp(),
        exponent: at_saddle.re,
    }
    .complex())
}

fn check_rho(rho: f64) -> SpecialResult<()> {
    if rho <= 0.0 || rho.is_infinite() {
        return Err(SpecialError::DomainError(
            "Parameter rho must be positive and finite".to_string(),
        ));
    }
    Ok(())
}

/// Φ(ρ, β; w) for finite real arguments.
fn phi(rho: f64, beta: f64, w: f64) -> SpecialResult<Scaled> {
    if w == 0.0 {
        return Ok(Scaled {
            mantissa: Complex64::new(rgamma_f64(beta), 0.0),
            exponent: 0.0,
        });
    }
    match series(rho, beta, w) {
        Some(value) => Ok(value),
        None => real_contour(rho, beta, w),
    }
}

/// Computes the Wright Bessel function J_{rho, beta}(z)
///
/// The Wright Bessel function is defined by the series:
///
/// J_{rho, beta}(z) = sum_{k=0}^{infty} ((-z)^k) / (k! * Gamma(rho*k + beta))
///
/// where rho > 0 and beta is a real parameter.  Note the sign of z:
/// `scipy.special.wright_bessel(a, b, x)` equals `wright_bessel(a, b, -x)`.
///
/// For rho = 1 and beta = 1, this reduces to the ordinary Bessel function J_0(2*sqrt(z)).
///
/// # Arguments
///
/// * `rho` - Parameter rho (must be positive)
/// * `beta` - Parameter beta
/// * `z` - Real argument z
///
/// # Returns
///
/// * `SpecialResult<f64>` - The Wright Bessel function value
///
/// # Examples
///
/// ```
/// use scirs2_special::wright_bessel;
///
/// // Wright Bessel function with rho=1, beta=1 at z=1
/// // This equals J_0(2) where J_0 is the ordinary Bessel function
/// let result = wright_bessel(1.0, 1.0, 1.0).expect("Operation failed");
/// assert!((result - 0.22389077914123567).abs() < 1e-14);
/// ```
pub fn wright_bessel(rho: f64, beta: f64, z: f64) -> SpecialResult<f64> {
    check_rho(rho)?;
    if z.is_nan() || beta.is_nan() || rho.is_nan() {
        return Ok(f64::NAN);
    }
    if beta.is_infinite() {
        return Ok(if beta > 0.0 { 0.0 } else { f64::NAN });
    }
    if z.is_infinite() {
        // For z → +∞ the function oscillates with the envelope
        // z^{(1/2-β)/(1+ρ)} exp(cos(π/(1+ρ)) (1+1/ρ) (ρz)^{1/(1+ρ)})
        return Ok(if z < 0.0 {
            f64::INFINITY
        } else if rho < 1.0 || (rho == 1.0 && beta > 0.5) {
            0.0
        } else {
            f64::NAN
        });
    }
    Ok(phi(rho, beta, -z)?.real())
}

/// Computes the Wright Bessel function for complex arguments J_{rho, beta}(z)
///
/// # Arguments
///
/// * `rho` - Parameter rho (must be positive)
/// * `beta` - Parameter beta (complex)
/// * `z` - Argument z (complex)
///
/// # Returns
///
/// * `SpecialResult<Complex64>` - The Wright Bessel function value
pub fn wright_bessel_complex(rho: f64, beta: Complex64, z: Complex64) -> SpecialResult<Complex64> {
    check_rho(rho)?;
    if z.is_nan() || beta.is_nan() || rho.is_nan() {
        return Ok(Complex64::new(f64::NAN, f64::NAN));
    }
    if z.im == 0.0 && beta.im == 0.0 {
        return Ok(Complex64::new(wright_bessel(rho, beta.re, z.re)?, 0.0));
    }
    if !z.is_finite() || !beta.is_finite() {
        return Ok(Complex64::new(f64::NAN, f64::NAN));
    }
    match complex_series(rho, beta, -z) {
        Some(value) => Ok(value),
        None => complex_contour(rho, beta, -z),
    }
}

/// `1/Γ(x)`, entire, by Stirling's series after an upward shift.
fn complex_rgamma(x: Complex64) -> Complex64 {
    // B_{2k} / (2k (2k-1))
    const STIRLING: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360360.0,
        1.0 / 156.0,
        -3617.0 / 122400.0,
    ];
    let mut shifted = x;
    let mut product = Complex64::new(1.0, 0.0);
    while shifted.re < 12.0 {
        product *= shifted;
        shifted += 1.0;
    }
    let inverse = shifted.inv();
    let square = inverse * inverse;
    let tail = STIRLING
        .iter()
        .rev()
        .fold(Complex64::new(0.0, 0.0), |acc, c| acc * square + *c)
        * inverse;
    let log_gamma = (shifted - 0.5) * shifted.ln() - shifted + 0.5 * (2.0 * PI).ln() + tail;
    product * (-log_gamma).exp()
}

/// Series for complex parameters.  `None` if more than two digits cancel or a term is out of
/// range.
fn complex_series(rho: f64, beta: Complex64, w: Complex64) -> Option<Complex64> {
    if w.norm() > 300.0 {
        return None;
    }
    let mut power = Complex64::new(1.0, 0.0);
    let mut sum = Complex64::new(0.0, 0.0);
    let mut largest = 0.0_f64;
    for k in 0..2000 {
        let kf = k as f64;
        if k > 0 {
            power = power * w / kf;
        }
        let argument = beta + rho * kf;
        let term = power * complex_rgamma(argument);
        if !term.is_finite() {
            return None;
        }
        sum += term;
        largest = largest.max(term.norm());
        let ratio = w.norm() / ((kf + 1.0) * argument.re.max(1.0).powf(rho));
        if argument.re > 1.0 && ratio < 0.5 && term.norm() <= 1e-18 * largest {
            return (largest < 100.0 * sum.norm() || largest == 0.0).then_some(sum);
        }
    }
    None
}

/// Computes the first n positive zeros of the Wright Bessel function J_{rho, beta}(z)
///
/// # Arguments
///
/// * `rho` - Parameter rho (must be positive)
/// * `beta` - Parameter beta
/// * `n` - Number of zeros to compute (≥ 1)
///
/// # Returns
///
/// * `SpecialResult<Vec<f64>>` - The zeros of the Wright Bessel function
///
/// # Examples
///
/// ```
/// use scirs2_special::wright_bessel_zeros;
///
/// // J_0(2 sqrt(z)) vanishes at (j_{0,k}/2)²
/// let zeros = wright_bessel_zeros(1.0, 1.0, 2).expect("Operation failed");
/// assert!((zeros[0] - 1.4457964907366958).abs() < 1e-12);
/// assert!((zeros[1] - 7.617815585915522).abs() < 1e-11);
/// ```
pub fn wright_bessel_zeros(rho: f64, beta: f64, n: usize) -> SpecialResult<Vec<f64>> {
    check_rho(rho)?;
    if !rho.is_finite() || !beta.is_finite() {
        return Err(SpecialError::DomainError(
            "Parameters must be finite".to_string(),
        ));
    }
    if n == 0 {
        return Err(SpecialError::DomainError(
            "Number of zeros must be at least 1".to_string(),
        ));
    }
    // For large z the phase is sin(π/(1+ρ)) (1+1/ρ) (ρz)^{1/(1+ρ)}; scan it in eighths of π
    let rate = (PI / (1.0 + rho)).sin() * (1.0 + 1.0 / rho);
    let node = |j: usize| (j as f64 * PI / (8.0 * rate)).powf(1.0 + rho) / rho;
    let sign = |z: f64| -> SpecialResult<f64> { Ok(phi(rho, beta, -z)?.mantissa.re) };
    let mut zeros = Vec::with_capacity(n);
    let mut left = 1e-3 * node(1);
    let mut f_left = sign(left)?;
    // The phase has a constant part that grows with |β|
    let limit = 8 * (2 * n + 2 * beta.abs().ceil() as usize + 20);
    for j in 1..=limit {
        let right = node(j);
        let f_right = sign(right)?;
        if f_right == 0.0 {
            zeros.push(right);
        } else if f_left * f_right < 0.0 {
            let (mut a, mut b) = (left, right);
            loop {
                let c = 0.5 * (a + b);
                if c <= a || c >= b {
                    break;
                }
                let f = sign(c)?;
                if f * f_left > 0.0 {
                    a = c;
                } else {
                    b = c;
                }
            }
            zeros.push(0.5 * (a + b));
        }
        if zeros.len() == n {
            return Ok(zeros);
        }
        left = right;
        f_left = f_right;
    }
    Err(SpecialError::ComputationError(format!(
        "Could only find {} out of {} requested zeros",
        zeros.len(),
        n
    )))
}

/// Computes the derivative of the Wright Bessel function J_{rho, beta}(z) with respect to z
///
/// Differentiating the series term by term gives d/dz J_{rho, beta}(z) = -J_{rho, beta+rho}(z).
pub fn wright_bessel_derivative(rho: f64, beta: f64, z: f64) -> SpecialResult<f64> {
    Ok(-wright_bessel(rho, beta + rho, z)?)
}

/// Logarithm of Wright's generalized Bessel function
///
/// Computes ln Φ(ρ, β; x) = ln Σ xᵏ / (k! Γ(ρk + β)), also where Φ itself
/// overflows.  Like `scipy.special.log_wright_bessel`, and unlike
/// [`wright_bessel`], this function takes the argument with a positive sign:
/// `log_wright_bessel(a, b, x) = ln(wright_bessel(a, b, -x))`.
///
/// The result is NaN where Φ is negative.
///
/// # Errors
///
/// `rho` must lie in (0, 1].
pub fn log_wright_bessel(rho: f64, beta: f64, x: f64) -> SpecialResult<f64> {
    if rho <= 0.0 || rho > 1.0 {
        return Err(SpecialError::DomainError(
            "log_wright_bessel: rho must be in (0, 1]".to_string(),
        ));
    }
    if x.is_nan() || beta.is_nan() || rho.is_nan() {
        return Ok(f64::NAN);
    }
    if x.is_infinite() || beta.is_infinite() {
        return Ok(wright_bessel(rho, beta, -x)?.ln());
    }
    if x == 0.0 {
        return Ok(if gammasgn_f64(beta) < 0.0 {
            f64::NAN
        } else {
            -lgamma_f64(beta)
        });
    }
    let value = phi(rho, beta, x)?;
    Ok(value.mantissa.re.ln() + value.exponent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_wright_bessel_special_cases() {
        // For z=0, beta=1, the result should be 1/Gamma(1) = 1
        let result = wright_bessel(1.0, 1.0, 0.0).expect("Operation failed");
        assert_relative_eq!(result, 1.0, epsilon = 1e-10);

        // For z=0, beta=2, the result should be 1/Gamma(2) = 1/1 = 1
        let result = wright_bessel(1.0, 2.0, 0.0).expect("Operation failed");
        assert_relative_eq!(result, 1.0, epsilon = 1e-10);

        // For z=0, beta=3, the result should be 1/Gamma(3) = 1/2! = 0.5
        let result = wright_bessel(1.0, 3.0, 0.0).expect("Operation failed");
        assert_relative_eq!(result, 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_wright_bessel_invalid_parameters() {
        // Test with invalid rho
        assert!(wright_bessel(0.0, 1.0, 1.0).is_err());
        assert!(wright_bessel(-1.0, 1.0, 1.0).is_err());

        // Test with NaN parameters
        assert!(wright_bessel(1.0, 1.0, f64::NAN)
            .expect("Operation failed")
            .is_nan());
        assert!(wright_bessel(1.0, f64::NAN, 1.0)
            .expect("Operation failed")
            .is_nan());
        assert!(wright_bessel(f64::NAN, 1.0, 1.0)
            .expect("Operation failed")
            .is_nan());
    }

    #[test]
    fn test_wright_bessel_complex_special_cases() {
        use scirs2_core::numeric::Complex64;

        // For z=0, beta=1, the result should be 1/Gamma(1) = 1
        let result = wright_bessel_complex(1.0, Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0))
            .expect("Operation failed");
        assert_relative_eq!(result.re, 1.0, epsilon = 1e-10);
        assert_relative_eq!(result.im, 0.0, epsilon = 1e-10);

        // For z=0, beta=2, the result should be 1/Gamma(2) = 1
        let result = wright_bessel_complex(1.0, Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0))
            .expect("Operation failed");
        assert_relative_eq!(result.re, 1.0, epsilon = 1e-10);
        assert_relative_eq!(result.im, 0.0, epsilon = 1e-10);

        // Test with complex beta and z=0
        let result = wright_bessel_complex(1.0, Complex64::new(1.0, 0.5), Complex64::new(0.0, 0.0))
            .expect("Operation failed");
        assert!(result.re.is_finite());
        assert!(result.im.is_finite());
    }

    #[test]
    fn test_wright_bessel_complex_invalid_parameters() {
        use scirs2_core::numeric::Complex64;

        // Test with invalid rho
        assert!(
            wright_bessel_complex(0.0, Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)).is_err()
        );
        assert!(
            wright_bessel_complex(-1.0, Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0))
                .is_err()
        );

        // Test with NaN parameters
        let result =
            wright_bessel_complex(1.0, Complex64::new(1.0, 0.0), Complex64::new(f64::NAN, 0.0))
                .expect("Operation failed");
        assert!(result.re.is_nan());
        assert!(result.im.is_nan());
    }

    #[test]
    fn test_wright_bessel_zeros_basic() {
        // (j_{0,k}/2)², SciPy jn_zeros(0, k)
        let zeros = wright_bessel_zeros(1.0, 1.0, 3).expect("zeros");
        for (got, j) in zeros
            .iter()
            .zip([2.404825557695773, 5.520078110286311, 8.653727912911013])
        {
            assert_relative_eq!(*got, j * j / 4.0, max_relative = 1e-13);
        }
    }

    #[test]
    fn test_wright_bessel_zeros_invalid_parameters() {
        // Test with invalid rho
        assert!(wright_bessel_zeros(0.0, 1.0, 1).is_err());
        assert!(wright_bessel_zeros(-1.0, 1.0, 1).is_err());

        // Test with invalid n
        assert!(wright_bessel_zeros(1.0, 1.0, 0).is_err());
    }

    #[test]
    fn complex_arguments_and_logarithm() {
        // mpmath, defining series
        let cases = [
            (
                0.5,
                (-0.8668459845756242, 2.9741083063320115),
                (-219.34992220403464, 58.038685398328205),
                (-1.6771459681244896e+31, -8.366867367321501e+30),
            ),
            (
                2.0,
                (-1.067364471363658, 0.0),
                (-50.903506538333765, 24.490264142416418),
                (640.6404835395881, -2801.3431292933947),
            ),
            (
                2.0,
                (2.54754738138878, -2.641902533624725),
                (0.2361524194127035, 0.5826611232483627),
                (-2.2377556665305964, 2.035510279217965),
            ),
            (
                4.0,
                (2.4816010790467367, -0.42171307214382736),
                (-0.010611200627284989, -0.26438972045908193),
                (0.7608421022769135, 0.2326782009879135),
            ),
            (
                4.0,
                (5.432902932907748, 0.5370282558460677),
                (27.439918346273025, 11.786257513836372),
                (0.01409608815206601, -0.01638050181130479),
            ),
            (
                2.0,
                (-2.753473098539082, 1.394062895271957),
                (23.112018398454886, -19.3500025274671),
                (2687.919981082588, -1186.016320772505),
            ),
            (
                1.0,
                (3.49532803947233, -1.4428551108659244),
                (0.020410639979556458, 0.022903147268011372),
                (-0.026109010768105186, 0.4198795839427804),
            ),
            (
                1.0,
                (-0.41032131013432194, 0.23202424330799776),
                (13.725852230324914, 2.4417126512127942),
                (-1.78208493198015, 0.2103267065716679),
            ),
        ];
        for (rho, beta, z, want) in cases {
            let got = wright_bessel_complex(
                rho,
                Complex64::new(beta.0, beta.1),
                Complex64::new(z.0, z.1),
            )
            .expect("value");
            let want = Complex64::new(want.0, want.1);
            assert!((got - want).norm() < 1e-11 * want.norm(), "{got} {want}");
        }
        for (rho, beta, x, want) in [
            (
                1.0,
                1.9282097805130816,
                1021.9582258939037,
                57.71745734827671,
            ),
            (
                0.1,
                21.823691484683543,
                355.69051485351406,
                205.96076860813884,
            ),
            (
                0.1,
                -29.15673975653423,
                1538.2812609632292,
                1200.8396075332055,
            ),
            (
                0.3,
                -11.668135079956908,
                89.38984058676462,
                78.43641312205007,
            ),
            (
                0.1,
                -13.843867848349397,
                705.3629656838956,
                579.3309796867318,
            ),
        ] {
            assert_relative_eq!(
                log_wright_bessel(rho, beta, x).expect("value"),
                want,
                max_relative = 1e-13
            );
        }
    }

    #[test]
    fn derivative_and_zeros() {
        // d/dz J_0(2√z) = −J_1(2√z)/√z
        assert_relative_eq!(
            wright_bessel_derivative(1.0, 1.0, 1.0).expect("value"),
            -0.576_724_807_756_873_4,
            max_relative = 1e-13
        );
        assert_relative_eq!(
            wright_bessel_derivative(0.5, 2.5, 0.0).expect("value"),
            -0.5,
            max_relative = 1e-14
        );
        let zeros = wright_bessel_zeros(0.5, 1.0, 6).expect("zeros");
        assert!(zeros.windows(2).all(|w| w[0] < w[1]));
        for z in zeros {
            let (left, right) = (
                wright_bessel(0.5, 1.0, z * (1.0 - 1e-9)).expect("value"),
                wright_bessel(0.5, 1.0, z * (1.0 + 1e-9)).expect("value"),
            );
            assert!(left * right < 0.0, "{z}");
        }
    }
}
