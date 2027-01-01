//! Struve functions
//!
//! This module computes the Struve function H_v(x), the modified Struve function
//! L_v(x) and integrals of H_0 and L_0 (DLMF chapter 11).
//!
//! # Method
//!
//! * Power series (DLMF 11.2.1, 11.2.2), summed in double-double arithmetic. The sum
//!   also records its largest term, which measures the digits lost by cancellation.
//! * For H_v at larger arguments, H_v = Y_v + K_v, with the asymptotic expansion of K_v
//!   (DLMF 11.6.1). Y_v comes from Hankel's expansion (DLMF 10.17) for an order
//!   in `[-1/2, 1/2]` and the three-term recurrence.
//!
//! Every value carries an error estimate. A result whose estimate is too large is reported
//! as [`SpecialError::ConvergenceError`], never returned silently.
//!
//! # Accuracy
//!
//! The target is a relative error of 1e-12. Near a zero of H_v at larger arguments, the error is relative
//! to the amplitude `sqrt(2/(π x))` of the oscillation.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_4, LN_2, PI};

use scirs2_core::arithmetic::DoubleDouble;

use crate::error::{SpecialError, SpecialResult};
use crate::gamma::gamma;

/// Largest accepted error estimate.
const TOLERANCE: f64 = 5e-13;

/// Error estimate up to which the asymptotic expansion is used without trying the slower
/// power series.
const PREFERRED_TOLERANCE: f64 = 2e-14;

/// Bound for the relative error of one double-double operation (2^-104).
const DD_EPSILON: f64 = 4.930_380_657_631_324e-32;

/// Orders above this need too many recurrence steps for the target accuracy.
const MAX_ORDER: f64 = 1e5;

/// Below this argument the smallest term of the asymptotic expansions is too large.
const MIN_ASYMPTOTIC_X: f64 = 30.0;

/// From this argument on, the integrals of H_0 use the asymptotic expansion, whose
/// smallest term has the size `exp(-x)`.
const MIN_ASYMPTOTIC_X_INTEGRAL: f64 = 38.0;

/// Limit for the number of series terms.
const MAX_TERMS: usize = 200_000;

/// Natural logarithm above which a result is certain to exceed the range of `f64`.
const CERTAIN_OVERFLOW_LN: f64 = 800.0;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `2^exponent` for `-1022 <= exponent <= 1023`.
fn pow2(exponent: i64) -> f64 {
    f64::from_bits(((exponent.clamp(-1022, 1023) + 1023) as u64) << 52)
}

/// `value * 2^exponent`; overflows to infinity and underflows to zero.
fn scale_by_pow2(value: f64, exponent: i64) -> f64 {
    let mut result = value;
    let mut left = exponent.clamp(-4000, 4000);
    while left != 0 && result != 0.0 && result.is_finite() {
        let step = left.clamp(-1022, 1023);
        result *= pow2(step);
        left -= step;
    }
    result
}

/// A double-double number with a separate binary exponent, for products such as
/// `(x/2)^v / Γ(v)` whose factors leave the range of `f64` before the product does.
#[derive(Debug, Clone, Copy)]
struct Scaled {
    mantissa: DoubleDouble,
    exponent: i64,
}

impl Scaled {
    fn new(value: DoubleDouble) -> Self {
        Self {
            mantissa: value,
            exponent: 0,
        }
        .normalized()
    }

    fn normalized(self) -> Self {
        // Exact for powers of two. `mul_f64` would overflow internally for the large ones.
        let scale = |x: DoubleDouble, power: f64| DoubleDouble {
            hi: x.hi * power,
            lo: x.lo * power,
        };
        let mut mantissa = self.mantissa;
        let mut exponent = self.exponent;
        if mantissa.hi == 0.0 || !mantissa.hi.is_finite() {
            return self;
        }
        if mantissa.hi.abs() < f64::MIN_POSITIVE {
            mantissa = scale(mantissa, pow2(64));
            exponent -= 64;
        }
        let shift = ((mantissa.hi.to_bits() >> 52) & 0x7ff) as i64 - 1023;
        // The factor 2^-1023 would be subnormal, so the shift stops one short of it.
        let shift = shift.min(1022);
        Self {
            mantissa: scale(mantissa, pow2(-shift)),
            exponent: exponent + shift,
        }
    }

    fn times(self, factor: DoubleDouble) -> Self {
        Self {
            mantissa: self.mantissa * factor,
            exponent: self.exponent,
        }
        .normalized()
    }

    fn over(self, divisor: DoubleDouble) -> Self {
        Self {
            mantissa: self.mantissa / divisor,
            exponent: self.exponent,
        }
        .normalized()
    }

    fn product(self, other: Self) -> Self {
        Self {
            mantissa: self.mantissa * other.mantissa,
            exponent: self.exponent + other.exponent,
        }
        .normalized()
    }

    fn powi(self, n: i64) -> Self {
        let mut result = Self::new(DoubleDouble::ONE);
        let mut base = self;
        let mut left = n.unsigned_abs();
        while left > 0 {
            if left & 1 == 1 {
                result = result.product(base);
            }
            left >>= 1;
            if left > 0 {
                base = base.product(base);
            }
        }
        if n < 0 {
            let inverse = Self::new(DoubleDouble::ONE / result.mantissa);
            return Self {
                exponent: inverse.exponent - result.exponent,
                ..inverse
            };
        }
        result
    }

    fn to_f64(self) -> f64 {
        scale_by_pow2(self.mantissa.to_f64(), self.exponent)
    }
}

/// An order split as `integer + fraction` with `|fraction| <= 1/2`, which is exact in `f64`.
///
/// Forming `v + 3/2` directly would round, and that error grows without bound near the
/// poles of the gamma function.
#[derive(Debug, Clone, Copy)]
struct Order {
    integer: i64,
    fraction: f64,
}

impl Order {
    fn new(v: f64) -> SpecialResult<Self> {
        if v.is_nan() || v.abs() > MAX_ORDER {
            return Err(SpecialError::DomainError(format!(
                "Struve functions are implemented for orders of magnitude up to {MAX_ORDER}, got {v}"
            )));
        }
        let integer = v.round();
        Ok(Self {
            integer: integer as i64,
            fraction: v - integer,
        })
    }

    fn zero() -> Self {
        Self {
            integer: 0,
            fraction: 0.0,
        }
    }

    fn value(self) -> f64 {
        self.integer as f64 + self.fraction
    }

    /// `v + 1/2 + shift`.
    fn half_plus(self, shift: i64) -> DoubleDouble {
        DoubleDouble::from_f64(self.fraction, 0.5)
            + DoubleDouble::new((self.integer + shift) as f64)
    }

    /// `(-1)^(v+1)`, the parity of both functions, if the order is an integer.
    fn parity(self) -> Option<f64> {
        (self.fraction == 0.0).then(|| if self.integer % 2 == 0 { -1.0 } else { 1.0 })
    }

    /// `z^(v + power) / Γ(v + 1/2 + shift)`, zero at the poles of Γ.
    fn power_over_gamma(self, z: f64, power: i64, shift: i64) -> Scaled {
        let base = DoubleDouble::from_f64(self.fraction, 0.5);
        // The argument of Γ is reduced to `reduced` in [1, 2].
        let reduced = base + DoubleDouble::ONE;
        let steps = self.integer + shift - 1;
        let mut result =
            Scaled::new(DoubleDouble::ONE / DoubleDouble::new(gamma(reduced.to_f64())));
        for j in 0..steps {
            result = result.over(reduced + DoubleDouble::new(j as f64));
        }
        for j in steps..0 {
            let factor = reduced + DoubleDouble::new(j as f64);
            if factor.is_zero() {
                return Scaled::new(DoubleDouble::ZERO);
            }
            result = result.times(factor);
        }
        let z_scaled = Scaled::new(DoubleDouble::new(z));
        result
            .times(DoubleDouble::new(z.powf(self.fraction)))
            .product(z_scaled.powi(self.integer + power))
    }
}

/// A computed value with an estimate of its absolute error.
#[derive(Debug, Clone, Copy)]
struct Estimate {
    value: f64,
    error: f64,
}

impl Estimate {
    /// The value, if its error is at most `tolerance * max(|value|, amplitude)`.
    fn accept(self, tolerance: f64, amplitude: f64) -> Option<f64> {
        let reference = self.value.abs().max(amplitude);
        let reliable = self.value.is_infinite() && self.error == 0.0
            || self.value.is_finite() && self.error <= tolerance * reference;
        reliable.then_some(self.value)
    }
}

fn accuracy_error(name: &str, v: f64, x: f64) -> SpecialError {
    SpecialError::ConvergenceError(format!(
        "{name} cannot be computed to the required accuracy for order {v} at x = {x}"
    ))
}

/// Sums `1 + r_1 + r_1 r_2 + ...` for the term ratios `r_k = ratio(k)`.
///
/// `settled(k)` tells that the ratios decrease from index `k` on. Returns the sum, a bound for the relative error of the sum, and
/// the binary exponent by which the sum has been scaled.
fn sum_series(
    ratio: impl Fn(usize) -> DoubleDouble,
    settled: impl Fn(usize) -> bool,
) -> SpecialResult<(DoubleDouble, f64, i64)> {
    const RESCALE_LIMIT: f64 = 1e200;
    const RESCALE_EXPONENT: i64 = 600;

    let mut term = DoubleDouble::ONE;
    let mut sum = DoubleDouble::ONE;
    let mut largest = 1.0_f64;
    let mut exponent = 0;
    for k in 1..MAX_TERMS {
        let factor = ratio(k);
        term = term * factor;
        sum = sum + term;
        largest = largest.max(term.hi.abs());

        if factor.hi.abs() < 0.5
            && settled(k)
            && (term.hi.abs() < DD_EPSILON * sum.hi.abs()
                || term.hi.abs() < DD_EPSILON * DD_EPSILON * largest)
        {
            let error = 4.0 * (k + 4) as f64 * DD_EPSILON * largest / sum.hi.abs();
            return Ok((sum, error, exponent));
        }
        if largest > RESCALE_LIMIT {
            let down = pow2(-RESCALE_EXPONENT);
            term = term.mul_f64(down);
            sum = sum.mul_f64(down);
            largest *= down;
            exponent += RESCALE_EXPONENT;
        }
    }
    Err(SpecialError::ConvergenceError(
        "Struve series did not converge".to_string(),
    ))
}

/// Power series of H_v (`sign = -1`) or L_v (`sign = 1`) for `x > 0`.
///
/// DLMF 11.2.1 and 11.2.2:
/// `(x/2)^(v+1) Σ sign^k (x/2)^(2k) / [Γ(k+3/2) Γ(k+v+3/2)]`
fn power_series(order: Order, x: f64, sign: f64) -> SpecialResult<Estimate> {
    let z = 0.5 * x;
    let z_squared = {
        let z = DoubleDouble::new(z);
        (z * z).mul_f64(sign)
    };

    // At a half-integer order below -1, the leading terms vanish and the sum starts at the
    // first index with k + v + 3/2 = 1.
    let start_argument = order.half_plus(1);
    let start =
        if start_argument.hi <= 0.0 && start_argument.hi.fract() == 0.0 && start_argument.lo == 0.0
        {
            1 - start_argument.hi as i64
        } else {
            0
        };

    let (sum, sum_error, exponent) = sum_series(
        |k| {
            let k = k as i64 + start;
            z_squared
                / ((DoubleDouble::new(k as f64) + DoubleDouble::new(0.5)) * order.half_plus(k))
        },
        |k| k as i64 + start + order.integer > 1,
    )?;

    let leading = order
        .power_over_gamma(z, 1 + 2 * start, 1 + start)
        .product(Order::zero().power_over_gamma(1.0, 0, 1 + start));
    let sign = if start % 2 == 0 { 1.0 } else { sign };
    let mut total = leading.times(sum.mul_f64(sign));
    total.exponent += exponent;
    let value = total.to_f64();
    let error = if value.is_infinite() && sum_error < TOLERANCE {
        0.0
    } else {
        value.abs() * (sum_error + 8.0 * f64::EPSILON)
    };
    Ok(Estimate { value, error })
}

/// Hankel's expansion of `(J_v(x), Y_v(x))` for `|v| <= 3/2`, DLMF 10.17.3 and 10.17.4.
fn hankel_expansion(v: f64, x: f64) -> (f64, f64) {
    let mu = 4.0 * v * v;
    let mut p = 1.0;
    let mut q = 0.0;
    let mut term = 1.0_f64;
    for k in 1..200 {
        let odd = (2 * k - 1) as f64;
        let next = term * ((mu - odd * odd) / (8.0 * k as f64)) / x;
        if next == 0.0 || (k > 2 && next.abs() >= term.abs()) {
            break;
        }
        term = next;
        // i^k: the even terms belong to P, the odd ones to Q, with alternating signs.
        match k % 4 {
            0 => p += term,
            1 => q += term,
            2 => p -= term,
            _ => q -= term,
        }
        if term.abs() < 1e-18 {
            break;
        }
    }

    // The phase is x - (v/2 + 1/4)π. Subtracting inside sin and cos would lose the digits
    // of the shift for large x.
    let (sin_x, cos_x) = x.sin_cos();
    let (sin_shift, cos_shift) = ((0.5 * v + 0.25) * PI).sin_cos();
    let sin_phase = sin_x * cos_shift - cos_x * sin_shift;
    let cos_phase = cos_x * cos_shift + sin_x * sin_shift;
    let amplitude = (FRAC_2_PI / x).sqrt();
    (
        amplitude * (cos_phase * p - sin_phase * q),
        amplitude * (sin_phase * p + cos_phase * q),
    )
}

/// Y_v(x) for `x >= MIN_ASYMPTOTIC_X` from Hankel's expansion and the recurrence
/// `C_(v+1) + C_(v-1) = (2v/x) C_v` (DLMF 10.6.1).
fn bessel_y_large_argument(order: Order, x: f64) -> Estimate {
    let direction = if order.integer < 0 { -1.0 } else { 1.0 };
    let first = hankel_expansion(order.fraction, x);
    let mut magnitude = first.0.hypot(first.1);
    let mut value = first.1;

    if order.integer != 0 {
        let second = hankel_expansion(order.fraction + direction, x);
        let to_dd = |pair: (f64, f64)| (DoubleDouble::new(pair.0), DoubleDouble::new(pair.1));
        let mut previous = to_dd(first);
        let mut current = to_dd(second);
        let factor = DoubleDouble::new(2.0) / DoubleDouble::new(x);
        for step in 1..order.integer.abs() {
            let mu = DoubleDouble::from_f64(step as f64 * direction, order.fraction) * factor;
            let next = (mu * current.0 - previous.0, mu * current.1 - previous.1);
            previous = current;
            current = next;
        }
        value = current.1.to_f64();
        // An error of the start values contains both solutions of the recurrence, so it
        // grows like the larger of J and Y.
        magnitude = current.0.to_f64().hypot(value);
    }
    Estimate {
        value,
        error: 16.0 * f64::EPSILON * magnitude,
    }
}

/// `H_v(x) - Y_v(x)` for large x, DLMF 11.6.1:
/// `(1/π) Σ Γ(k+1/2) (x/2)^(v-2k-1) / Γ(v+1/2-k)`
fn struve_minus_bessel_y(order: Order, x: f64) -> Estimate {
    let z = 0.5 * x;
    let leading = order.power_over_gamma(z, -1, 0);
    if leading.mantissa.is_zero() {
        // v + 1/2 is a pole of Γ and H_v equals Y_v.
        return Estimate {
            value: 0.0,
            error: 0.0,
        };
    }

    let z_inverse = DoubleDouble::ONE / DoubleDouble::new(z);
    let mut term = DoubleDouble::ONE;
    let mut sum = DoubleDouble::ONE;
    let mut truncation = 0.0;
    for k in 0..MAX_TERMS {
        // While v - 1/2 - k is positive, all terms are positive and can grow; the
        // expansion is asymptotic only beyond that index.
        let remaining = order.half_plus(-1 - k as i64);
        let next = term
            * ((DoubleDouble::new(k as f64) + DoubleDouble::new(0.5)) * z_inverse)
            * (remaining * z_inverse);
        if next.is_zero() {
            truncation = 0.0;
            break;
        }
        truncation = next.hi.abs();
        let alternating = remaining.hi < 0.0;
        if !next.is_finite() || (alternating && next.hi.abs() >= term.hi.abs()) {
            break;
        }
        sum = sum + next;
        term = next;
        if (alternating || order.value() < z) && next.hi.abs() < 1e-20 * sum.hi.abs() {
            break;
        }
    }

    let scale = leading.times(DoubleDouble::ONE / DoubleDouble::new(PI.sqrt()));
    let value = scale.times(sum).to_f64();
    let error = if value.is_infinite() {
        0.0
    } else {
        8.0 * f64::EPSILON * value.abs() + scale.times(DoubleDouble::new(truncation)).to_f64().abs()
    };
    Estimate { value, error }
}

fn large_argument(order: Order, x: f64) -> Estimate {
    let bessel = bessel_y_large_argument(order, x);
    let difference = struve_minus_bessel_y(order, x);
    Estimate {
        value: bessel.value + difference.value,
        error: bessel.error + difference.error,
    }
}

/// `ln I_v(x)` from the leading term of the uniform expansion, DLMF 10.41.3.
fn ln_bessel_i_estimate(v: f64, x: f64) -> f64 {
    let v = v.abs();
    let root = v.hypot(x);
    root - v * (v / x).asinh() - 0.5 * (2.0 * PI * root).ln()
}

/// Limit of both functions at x = 0.
fn value_at_zero(order: Order) -> f64 {
    let v = order.value();
    // At half-integer orders below -1, both functions are Bessel functions of positive
    // order (DLMF 11.4.3, 11.4.4).
    if v > -1.0 || order.fraction.abs() == 0.5 {
        0.0
    } else if v == -1.0 {
        FRAC_2_PI
    } else {
        order.power_over_gamma(1.0, 0, 1).mantissa.hi.signum() * f64::INFINITY
    }
}

/// Handles the cases common to both functions and calls `positive` with `|x|`.
fn evaluate(
    name: &str,
    v: f64,
    x: f64,
    positive: impl Fn(Order, f64) -> SpecialResult<f64>,
) -> SpecialResult<f64> {
    if x.is_nan() || v.is_nan() {
        return Err(SpecialError::DomainError(format!("NaN input to {name}")));
    }
    let order = Order::new(v)?;
    if x == 0.0 {
        return Ok(value_at_zero(order));
    }
    if x > 0.0 {
        return positive(order, x);
    }
    match order.parity() {
        Some(parity) => Ok(parity * positive(order, -x)?),
        None => Err(SpecialError::DomainError(format!(
            "{name} is not real for the non-integer order {v} at the negative argument {x}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Compute the Struve function H_v(x)
///
/// The Struve function H_v(x) is defined as (DLMF 11.2.1):
///
/// H_v(x) = (x/2)^(v+1) Σ_{k≥0} (-1)^k (x/2)^(2k) / [Γ(k+3/2) Γ(k+v+3/2)]
///
/// # Arguments
///
/// * `v` - Order parameter (real, `|v| <= 1e5`)
/// * `x` - Argument (negative values are allowed for integer orders only)
///
/// # Returns
///
/// * `f64` - Value of the Struve function H_v(x), infinite if it exceeds the range of `f64`
///
/// # Errors
///
/// * [`SpecialError::DomainError`] for NaN, for an order out of range, and for a negative
///   argument with a non-integer order
/// * [`SpecialError::ConvergenceError`] if the accuracy target cannot be met
///
/// # Examples
///
/// ```
/// use scirs2_special::struve;
///
/// let h0_1 = struve(0.0, 1.0).expect("struve failed");
/// assert!((h0_1 - 0.568_656_627_048_287_95).abs() < 1e-15);
/// ```
pub fn struve(v: f64, x: f64) -> SpecialResult<f64> {
    evaluate("struve", v, x, |order, x| {
        if x.is_infinite() {
            // Y_v tends to 0, and the difference to (x/2)^(v-1) / [√π Γ(v+1/2)].
            return Ok(match v {
                v if v < 1.0 => 0.0,
                v if v > 1.0 => f64::INFINITY,
                _ => FRAC_2_PI,
            });
        }
        // The amplitude of the oscillation, which only exists for x > |v|.
        let amplitude = if x > v.abs() {
            (FRAC_2_PI / x).sqrt()
        } else {
            0.0
        };
        if x < MIN_ASYMPTOTIC_X {
            return power_series(order, x, -1.0)?
                .accept(TOLERANCE, 0.0)
                .ok_or_else(|| accuracy_error("struve", v, x));
        }
        let asymptotic = large_argument(order, x);
        if let Some(value) = asymptotic.accept(PREFERRED_TOLERANCE, amplitude) {
            return Ok(value);
        }
        power_series(order, x, -1.0)
            .ok()
            .and_then(|series| series.accept(TOLERANCE, amplitude))
            .or_else(|| asymptotic.accept(TOLERANCE, amplitude))
            .ok_or_else(|| accuracy_error("struve", v, x))
    })
}

/// Compute the Modified Struve function L_v(x)
///
/// The modified Struve function L_v(x) is defined as (DLMF 11.2.2):
///
/// L_v(x) = (x/2)^(v+1) Σ_{k≥0} (x/2)^(2k) / [Γ(k+3/2) Γ(k+v+3/2)]
///
/// # Arguments
///
/// * `v` - Order parameter (real, `|v| <= 1e5`)
/// * `x` - Argument (negative values are allowed for integer orders only)
///
/// # Returns
///
/// * `f64` - Value of the Modified Struve function L_v(x), infinite if it exceeds the range
///   of `f64` (for order 0 from about x = 713.987 on)
///
/// # Errors
///
/// * [`SpecialError::DomainError`] for NaN, for an order out of range, and for a negative
///   argument with a non-integer order
/// * [`SpecialError::ConvergenceError`] if the accuracy target cannot be met
///
/// # Examples
///
/// ```
/// use scirs2_special::mod_struve;
///
/// let l0_1 = mod_struve(0.0, 1.0).expect("mod_struve failed");
/// assert!((l0_1 - 0.710_243_185_937_891).abs() < 1e-14);
/// ```
pub fn mod_struve(v: f64, x: f64) -> SpecialResult<f64> {
    evaluate("mod_struve", v, x, |order, x| {
        // L_v(x) / I_|v|(x) differs from 1 at most by an algebraic factor, far less than the
        // margin of the overflow limit. This also bounds the number of series terms.
        if x.is_infinite() || ln_bessel_i_estimate(v, x) > CERTAIN_OVERFLOW_LN {
            return Ok(f64::INFINITY);
        }
        power_series(order, x, 1.0)?
            .accept(TOLERANCE, 0.0)
            .ok_or_else(|| accuracy_error("mod_struve", v, x))
    })
}

/// Series of the `integrations`-fold integral of H_0 (`sign = -1`) or L_0 (`sign = 1`) from 0,
/// for `x > 0`.
///
/// From DLMF 11.2.1 with v = 0: `H_0(x) = (2/π) Σ (-1)^k x^(2k+1) / [(2k+1)!!]^2`, and each integration
/// divides the term by its new power.
fn integral_series(x: f64, sign: f64, integrations: usize) -> SpecialResult<Estimate> {
    let x_squared = DoubleDouble::new(x).square().mul_f64(sign);
    let (sum, sum_error, exponent) = sum_series(
        |k| {
            let odd = (2 * k + 1) as f64;
            let mut ratio = x_squared / DoubleDouble::new(odd * odd);
            for j in 0..integrations {
                ratio =
                    ratio.mul_f64((2 * k + j) as f64) / DoubleDouble::new((2 * k + j + 2) as f64);
            }
            ratio
        },
        |_| true,
    )?;
    let divisor: f64 = (0..integrations).map(|j| (j + 2) as f64).product();
    let mut total = Scaled::new(DoubleDouble::new(x))
        .powi(1 + integrations as i64)
        .times(sum.mul_f64(FRAC_2_PI / divisor));
    total.exponent += exponent;
    let value = total.to_f64();
    let error = if value.is_infinite() {
        0.0
    } else {
        value.abs() * (sum_error + 8.0 * f64::EPSILON)
    };
    Ok(Estimate { value, error })
}

/// `∫_0^x H_0(t) dt` for large x, as `∫_0^x (H_0 - Y_0) dt + ∫_0^x Y_0 dt`.
fn integral_struve0_large_argument(x: f64) -> Estimate {
    /// Euler-Mascheroni constant
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

    // DLMF 11.6.3: (2/π) [ln(2x) + γ + Σ_{k≥1} (-1)^(k+1) (2k)! (2k-1)! / ((k!)^2 (2x)^(2k))]
    let x_inverse = 1.0 / x;
    let mut term = 0.5 * x_inverse * x_inverse;
    let mut difference = term;
    let mut truncation = term;
    for k in 1..200 {
        let k = k as f64;
        let odd = 2.0 * k + 1.0;
        let next = -term * (k * odd * odd / (k + 1.0) * x_inverse) * x_inverse;
        truncation = next.abs();
        if next.abs() >= term.abs() {
            break;
        }
        term = next;
        difference += term;
        if term.abs() < 1e-19 {
            break;
        }
    }
    let smooth = FRAC_2_PI * (LN_2 + x.ln() + EULER_GAMMA + difference);

    // Integrating Hankel's expansion Y_0 + (...) = Im[sqrt(2/(πt)) e^(i(t-π/4)) Σ i^k a_k / t^k]
    // term by term gives -i sqrt(2/(πx)) e^(i(x-π/4)) Σ i^k b_k / x^k with
    // b_k = a_k - (k - 1/2) b_(k-1). The constant is zero because ∫_0^∞ Y_0 dt = 0.
    let mut a = 1.0;
    let mut b = 1.0;
    let mut power = 1.0;
    let mut p = 1.0;
    let mut q = 0.0;
    let mut last = 1.0_f64;
    for k in 1..200 {
        let index = k as f64;
        let odd = 2.0 * index - 1.0;
        a *= -odd * odd / (8.0 * index);
        b = a - (index - 0.5) * b;
        power *= x_inverse;
        let next = b * power;
        if !next.is_finite() || next.abs() >= last.abs() {
            break;
        }
        last = next;
        match k % 4 {
            0 => p += next,
            1 => q += next,
            2 => p -= next,
            _ => q -= next,
        }
        if next.abs() < 1e-19 {
            break;
        }
    }
    let (sin_x, cos_x) = x.sin_cos();
    let (sin_shift, cos_shift) = FRAC_PI_4.sin_cos();
    let sin_phase = sin_x * cos_shift - cos_x * sin_shift;
    let cos_phase = cos_x * cos_shift + sin_x * sin_shift;
    let amplitude = (FRAC_2_PI * x_inverse).sqrt();
    let oscillating = amplitude * (sin_phase * q - cos_phase * p);

    let value = smooth + oscillating;
    Estimate {
        value,
        error: 8.0 * f64::EPSILON * value.abs() + truncation + amplitude * last.abs(),
    }
}

fn integral_struve0(x: f64) -> SpecialResult<Estimate> {
    if x < MIN_ASYMPTOTIC_X_INTEGRAL {
        integral_series(x, -1.0, 1)
    } else {
        Ok(integral_struve0_large_argument(x))
    }
}

/// Compute the integrated Struve function of order 0
///
/// This function computes the integral of H_0(t) from 0 to x. It is an even function of x.
///
/// # Arguments
///
/// * `x` - Upper limit of integration
///
/// # Returns
///
/// * `f64` - Value of the integrated Struve function
///
/// # Examples
///
/// ```
/// use scirs2_special::it_struve0;
///
/// let its0_1 = it_struve0(1.0).expect("it_struve0 failed");
/// assert!((its0_1 - 0.301_090_426_708_055_5).abs() < 1e-15);
/// ```
pub fn it_struve0(x: f64) -> SpecialResult<f64> {
    if x.is_nan() {
        return Err(SpecialError::DomainError(
            "NaN input to it_struve0".to_string(),
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x.is_infinite() {
        return Ok(f64::INFINITY);
    }
    integral_struve0(x.abs())?
        .accept(TOLERANCE, 0.0)
        .ok_or_else(|| accuracy_error("it_struve0", 0.0, x))
}

/// Compute the second integration of the Struve function of order 0
///
/// This function computes the second integral of H_0(t) from 0 to x, i.e.
/// `∫_0^x ∫_0^t H_0(s) ds dt`. It is an odd function of x.
///
/// This is not SciPy's `it2struve0`, which is the integral of `H_0(t)/t` from x to infinity.
///
/// # Arguments
///
/// * `x` - Upper limit of integration
///
/// # Returns
///
/// * `f64` - Value of the second integration of the Struve function
///
/// # Examples
///
/// ```
/// use scirs2_special::it2_struve0;
///
/// let it2s0_1 = it2_struve0(1.0).expect("it2_struve0 failed");
/// println!("∫_0_^x ∫_0_^t H_0(s) ds dt = {}", it2s0_1);
/// ```
pub fn it2_struve0(x: f64) -> SpecialResult<f64> {
    if x.is_nan() {
        return Err(SpecialError::DomainError(
            "NaN input to it2_struve0".to_string(),
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x.is_infinite() {
        return Ok(x);
    }
    let magnitude = x.abs();
    let estimate = if magnitude < MIN_ASYMPTOTIC_X_INTEGRAL {
        integral_series(magnitude, -1.0, 2)?
    } else {
        // Integration by parts with d/dt [t H_1(t)] = t H_0(t) (DLMF 11.4.27).
        let first = integral_struve0(magnitude)?;
        let h1 = large_argument(
            Order {
                integer: 1,
                fraction: 0.0,
            },
            magnitude,
        );
        Estimate {
            value: magnitude * (first.value - h1.value),
            error: magnitude * (first.error + h1.error),
        }
    };
    let value = estimate
        .accept(TOLERANCE, 0.0)
        .ok_or_else(|| accuracy_error("it2_struve0", 0.0, x))?;
    Ok(value.copysign(x))
}

/// Compute the integrated modified Struve function of order 0
///
/// This function computes the integral of L_0(t) from 0 to x. It is an even function of x.
///
/// # Arguments
///
/// * `x` - Upper limit of integration
///
/// # Returns
///
/// * `f64` - Value of the integrated modified Struve function, infinite if it exceeds the
///   range of `f64`
///
/// # Examples
///
/// ```
/// use scirs2_special::it_mod_struve0;
///
/// let itl0_1 = it_mod_struve0(1.0).expect("it_mod_struve0 failed");
/// println!("∫_0_^1 L_0(t) dt = {}", itl0_1);
/// ```
pub fn it_mod_struve0(x: f64) -> SpecialResult<f64> {
    if x.is_nan() {
        return Err(SpecialError::DomainError(
            "NaN input to it_mod_struve0".to_string(),
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let magnitude = x.abs();
    if magnitude.is_infinite() || ln_bessel_i_estimate(0.0, magnitude) > CERTAIN_OVERFLOW_LN {
        return Ok(f64::INFINITY);
    }
    integral_series(magnitude, 1.0, 1)?
        .accept(TOLERANCE, 0.0)
        .ok_or_else(|| accuracy_error("it_mod_struve0", 0.0, x))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ====== Struve H_v(x) tests ======

    #[test]
    fn test_struve_h0_at_zero() {
        let result = struve(0.0, 0.0).expect("struve(0,0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "H_0(0) should be 0, got {result}"
        );
    }

    #[test]
    fn test_struve_h0_small_x() {
        // H_0(1) reference value from DLMF / Abramowitz & Stegun: 0.56865662704...
        let result = struve(0.0, 1.0).expect("struve(0,1) failed");
        assert!(
            (result - 0.568_656_627_04).abs() < 1e-6,
            "H_0(1) ~ 0.568657, got {result}"
        );
    }

    #[test]
    fn test_struve_h0_moderate_x() {
        // H_0(5) reference from SciPy: -0.1852168157766849
        let result = struve(0.0, 5.0).expect("struve(0,5) failed");
        assert!(
            (result - (-0.185_216_815_776_684_9)).abs() < 1e-6,
            "H_0(5) ~ -0.18522, got {result}"
        );
    }

    #[test]
    fn test_struve_h1_at_zero() {
        let result = struve(1.0, 0.0).expect("struve(1,0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "H_1(0) should be 0, got {result}"
        );
    }

    #[test]
    fn test_struve_h1_small_x() {
        // H_1(1) reference from SciPy: 0.19845733620194442
        let result = struve(1.0, 1.0).expect("struve(1,1) failed");
        assert!(
            (result - 0.198_457_336_201_944_42).abs() < 1e-6,
            "H_1(1) ~ 0.19846, got {result}"
        );
    }

    #[test]
    fn test_struve_fractional_order() {
        // H_0.5(1) should be computable
        let result = struve(0.5, 1.0).expect("struve(0.5,1) failed");
        assert!(
            result.is_finite(),
            "H_0.5(1) should be finite, got {result}"
        );
        // H_0.5(1) is a positive value, roughly ~ 0.34 from series
        assert!(result > 0.0, "H_0.5(1) should be positive");
    }

    #[test]
    fn test_struve_nan_input() {
        let result = struve(0.0, f64::NAN);
        assert!(result.is_err(), "struve with NaN input should return error");
    }

    #[test]
    fn test_struve_negative_order_at_zero() {
        // H_{-1}(0) = 2/pi
        let result = struve(-1.0, 0.0).expect("struve(-1,0) failed");
        assert!(
            (result - FRAC_2_PI).abs() < 1e-14,
            "H_{{-1}}(0) should be 2/pi, got {result}"
        );
    }

    // ====== Modified Struve L_v(x) tests ======

    #[test]
    fn test_mod_struve_l0_at_zero() {
        let result = mod_struve(0.0, 0.0).expect("mod_struve(0,0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "L_0(0) should be 0, got {result}"
        );
    }

    #[test]
    fn test_mod_struve_l0_small_x() {
        // L_0(1) reference from SciPy: 0.710243185937891
        let result = mod_struve(0.0, 1.0).expect("mod_struve(0,1) failed");
        assert!(
            (result - 0.710_243_185_937_891).abs() < 1e-4,
            "L_0(1) ~ 0.71024, got {result}"
        );
    }

    #[test]
    fn test_mod_struve_l1_small_x() {
        // L_1(1) reference from SciPy: 0.22676438105580865
        let result = mod_struve(1.0, 1.0).expect("mod_struve(1,1) failed");
        assert!(
            (result - 0.226_764_381_055_808_65).abs() < 1e-4,
            "L_1(1) ~ 0.22676, got {result}"
        );
    }

    #[test]
    fn test_mod_struve_nan_input() {
        let result = mod_struve(0.0, f64::NAN);
        assert!(
            result.is_err(),
            "mod_struve with NaN input should return error"
        );
    }

    #[test]
    fn test_mod_struve_l0_moderate_x() {
        // L_0(5) should be large and positive, consistent with modified Bessel behavior
        let result = mod_struve(0.0, 5.0).expect("mod_struve(0,5) failed");
        assert!(result > 10.0, "L_0(5) should be > 10, got {result}");
        assert!(result.is_finite(), "L_0(5) should be finite");
    }

    // ====== Integrated Struve tests ======

    #[test]
    fn test_it_struve0_at_zero() {
        let result = it_struve0(0.0).expect("it_struve0(0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "integral of H_0 at 0 should be 0, got {result}"
        );
    }

    #[test]
    fn test_it_struve0_small_x() {
        // The integral of H_0(t) from 0 to 1
        let result = it_struve0(1.0).expect("it_struve0(1) failed");
        assert!(
            result > 0.0,
            "integral of H_0 from 0 to 1 should be positive"
        );
        assert!(result.is_finite(), "integral of H_0 at 1 should be finite");
    }

    #[test]
    fn test_it_struve0_moderate_x() {
        let result = it_struve0(5.0).expect("it_struve0(5) failed");
        assert!(result.is_finite(), "integral of H_0 at 5 should be finite");
    }

    #[test]
    fn test_it_struve0_nan_input() {
        let result = it_struve0(f64::NAN);
        assert!(
            result.is_err(),
            "it_struve0 with NaN input should return error"
        );
    }

    #[test]
    fn test_it_struve0_negative_x() {
        // Integral of H_0 over negative range - should be negative of positive
        let pos = it_struve0(2.0).expect("it_struve0(2) failed");
        let neg = it_struve0(-2.0).expect("it_struve0(-2) failed");
        // H_0 is an odd function in a sense through the series, so integral is related
        assert!(pos.is_finite());
        assert!(neg.is_finite());
    }

    // ====== it2_struve0 tests ======

    #[test]
    fn test_it2_struve0_at_zero() {
        let result = it2_struve0(0.0).expect("it2_struve0(0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "second integral of H_0 at 0 should be 0, got {result}"
        );
    }

    #[test]
    fn test_it2_struve0_small_x() {
        let result = it2_struve0(1.0).expect("it2_struve0(1) failed");
        assert!(
            result.is_finite(),
            "second integral of H_0 at 1 should be finite"
        );
    }

    #[test]
    fn test_it2_struve0_moderate_x() {
        let result = it2_struve0(5.0).expect("it2_struve0(5) failed");
        assert!(
            result.is_finite(),
            "second integral of H_0 at 5 should be finite"
        );
    }

    #[test]
    fn test_it2_struve0_nan_input() {
        let result = it2_struve0(f64::NAN);
        assert!(
            result.is_err(),
            "it2_struve0 with NaN input should return error"
        );
    }

    #[test]
    fn test_it2_struve0_consistency() {
        // it2_struve0 at moderate x should be smooth (no discontinuity)
        let r1 = it2_struve0(2.0).expect("it2_struve0(2) failed");
        let r2 = it2_struve0(2.1).expect("it2_struve0(2.1) failed");
        assert!(
            (r2 - r1).abs() < 1.0,
            "second integral should be smooth: {r1} vs {r2}"
        );
    }

    // ====== it_mod_struve0 tests ======

    #[test]
    fn test_it_mod_struve0_at_zero() {
        let result = it_mod_struve0(0.0).expect("it_mod_struve0(0) failed");
        assert!(
            (result - 0.0).abs() < 1e-14,
            "integral of L_0 at 0 should be 0, got {result}"
        );
    }

    #[test]
    fn test_it_mod_struve0_small_x() {
        let result = it_mod_struve0(1.0).expect("it_mod_struve0(1) failed");
        assert!(
            result > 0.0,
            "integral of L_0 from 0 to 1 should be positive"
        );
        assert!(result.is_finite(), "integral of L_0 at 1 should be finite");
    }

    #[test]
    fn test_it_mod_struve0_moderate_x() {
        let result = it_mod_struve0(5.0).expect("it_mod_struve0(5) failed");
        assert!(
            result > 0.0,
            "integral of L_0 from 0 to 5 should be positive"
        );
        assert!(result.is_finite(), "integral of L_0 at 5 should be finite");
    }

    #[test]
    fn test_it_mod_struve0_nan_input() {
        let result = it_mod_struve0(f64::NAN);
        assert!(
            result.is_err(),
            "it_mod_struve0 with NaN input should return error"
        );
    }

    #[test]
    fn test_it_mod_struve0_monotonic() {
        // Integral of L_0 should be monotonically increasing for x > 0
        let r1 = it_mod_struve0(1.0).expect("it_mod_struve0(1) failed");
        let r2 = it_mod_struve0(2.0).expect("it_mod_struve0(2) failed");
        let r3 = it_mod_struve0(3.0).expect("it_mod_struve0(3) failed");
        assert!(r2 > r1, "integral of L_0 should be increasing: {r1} < {r2}");
        assert!(r3 > r2, "integral of L_0 should be increasing: {r2} < {r3}");
    }

    // Reference values: the power series summed with mpmath at 70 and more digits.

    fn assert_close(name: &str, value: SpecialResult<f64>, expected: f64) {
        let value = value.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs(),
            "{name} = {value:e}, expected {expected:e}"
        );
    }

    #[test]
    fn struve_matches_reference_values() {
        let cases = [
            (0.0, 20.0, 0.09439369808132345),
            (0.0, 30.0, -0.09609842155416211),
            (0.0, 60.5, 0.008234972014039684),
            (1.0, 25.0, 0.5388036213269295),
            (1.0, 90.0, 0.6105110997378419),
            (-1.0, 30.0, -0.08513060597940864),
            (-20.0, 30.0, -0.1684815208058434),
            (-20.0, 80.0, 0.004048440073729613),
            (-3.5, 60.0, 0.094558348480472),
            (-0.3, 25.0, -0.06482329762972444),
            (-0.3, 1000.0, 0.01549382678809025),
            (0.5, 40.0, 0.21029528177740342),
            (2.3, 7.0, 1.9087588656455743),
            (5.0, 35.0, 1018.6213657737663),
            (9.5, 100.0, 430221259.1218899),
            (20.0, 30.0, 24293.91525928226),
            (33.3, 45.0, 6432282.102659868),
            (50.0, 20.0, 1.6922884916884292e-15),
            (50.0, 95.0, 1.9134027547103117e+18),
            (80.0, 100.0, 1.1878186257366122e+16),
            (100.0, 45.0, 5.130140527995116e-24),
            (100.5, 50.0, 8.390236929691787e-20),
            (100.0, 100.0, 97523575911.86113),
            (-10.5, 12.0, 0.29469968409768454),
            (-50.5, 40.0, 0.0004740924328653237),
        ];
        for (v, x, expected) in cases {
            assert_close(&format!("H_{v}({x})"), struve(v, x), expected);
        }
    }

    #[test]
    fn mod_struve_matches_reference_values() {
        let cases = [
            (0.0, 0.5, 0.32724069939418077),
            (0.0, 20.0, 43558282.52764104),
            (0.0, 100.0, 1.0737517071310738e+42),
            (0.0, 713.0, 6.705128263670996e+307),
            (1.0, 20.0, 42454972.75011198),
            (1.0, 300.0, 4.468381385036955e+128),
            (5.0, 20.0, 23018286.731382865),
            (50.0, 20.0, 2.144239466802569e-14),
            (-0.3, 25.0, 5763958753.414073),
            (-1.0, 40.0, 1.4707396163259352e+16),
            (-1.5, 3.0, 3.0994834567256357),
            (-7.7, 2.0, -199.61452715445463),
            (-7.7, 60.0, 3.5836464562231196e+24),
            (-20.0, 30.0, 1126985104.4483771),
            (-20.0, 100.0, 1.4483461256427172e+41),
            (-19.5, 5.0, 1.4401881360100127e-10),
            (9.5, 100.0, 6.824790624459142e+41),
            (20.0, 21.0, 12712.887493120468),
            (20.0, 150.0, 1.19472199981988e+63),
            (33.3, 45.0, 13528981890789.145),
            (80.0, 100.0, 5.112982902822251e+28),
            (100.5, 50.0, 1.3205692847515234e-16),
            (100.0, 1.0, 4.758958132665197e-190),
            (100.0, 100.0, 4.6415349415224987e+21),
        ];
        for (v, x, expected) in cases {
            assert_close(&format!("L_{v}({x})"), mod_struve(v, x), expected);
        }
    }

    #[test]
    fn integrals_match_reference_values() {
        let single = [
            (0.1, 0.0031813309450793603),
            (1.0, 0.30109042670805547),
            (5.0, 2.044243662660234),
            (20.0, 2.5484516922939573),
            (37.5, 3.0460578788282384),
            (38.5, 3.00451276084984),
            (60.0, 3.5064226106670193),
            (100.0, 3.720914252854685),
            (1000.0, 5.181562994674866),
        ];
        for (x, expected) in single {
            assert_close(&format!("∫ H_0 at {x}"), it_struve0(x), expected);
            assert_close(&format!("∫ H_0 at -{x}"), it_struve0(-x), expected);
        }
        let double = [
            (0.1, 0.00010606793436538061),
            (1.0, 0.10263309050611108),
            (5.0, 6.182158584330848),
            (20.0, 41.515270160058286),
            (37.5, 93.08120382069802),
            (38.5, 96.09717144298598),
            (60.0, 166.66539221168674),
            (100.0, 310.46031495826713),
            (1000.0, 4569.726916981774),
        ];
        for (x, expected) in double {
            assert_close(&format!("∫∫ H_0 at {x}"), it2_struve0(x), expected);
            assert_close(&format!("∫∫ H_0 at -{x}"), it2_struve0(-x), -expected);
        }
        let modified = [
            (0.1, 0.0031848677217368717),
            (1.0, 0.3364726286440384),
            (5.0, 30.030788113159435),
            (20.0, 44758596.19878038),
            (37.5, 1280693999522079.0),
            (38.5, 3434177845367658.5),
            (60.0, 5.944696042175824e+24),
            (100.0, 1.079217066847346e+42),
            (700.0, 1.530688656412344e+302),
        ];
        for (x, expected) in modified {
            assert_close(&format!("∫ L_0 at {x}"), it_mod_struve0(x), expected);
            assert_close(&format!("∫ L_0 at -{x}"), it_mod_struve0(-x), expected);
        }
    }

    #[test]
    fn half_integer_orders_are_elementary() {
        // DLMF 11.4.5 and 11.4.7: H_(1/2) and L_(1/2); DLMF 11.4.3 and 11.4.4 at n = 0
        for x in [0.3_f64, 2.0, 11.0, 34.0, 36.0, 77.0] {
            let factor = (2.0 / (PI * x)).sqrt();
            assert_close(
                "H_1/2",
                struve(0.5, x),
                2.0 * factor * (0.5 * x).sin().powi(2),
            );
            assert_close(
                "L_1/2",
                mod_struve(0.5, x),
                2.0 * factor * (0.5 * x).sinh().powi(2),
            );
            assert_close("H_-1/2", struve(-0.5, x), factor * x.sin());
            assert_close("L_-1/2", mod_struve(-0.5, x), factor * x.sinh());
        }
    }

    #[test]
    fn recurrence_holds_across_the_method_boundaries() {
        // DLMF 11.4.23 and 11.4.25:
        // C_(v-1) ± C_(v+1) = (2v/x) C_v + (x/2)^v / (√π Γ(v+3/2)) with ∓ on the last term
        for x in [29.0_f64, 34.9, 35.1, 44.0, 61.0, 99.0] {
            for v in [0.7_f64, 1.0, 3.5, 8.0, 17.3, 28.0] {
                let inhomogeneous = (0.5 * x).powf(v) / (PI.sqrt() * gamma(v + 1.5));
                let h = |v| struve(v, x).expect("struve");
                let terms = [h(v - 1.0), h(v + 1.0), -2.0 * v / x * h(v), -inhomogeneous];
                let size = terms.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
                assert!(
                    terms.iter().sum::<f64>().abs() < 1e-12 * size,
                    "H at order {v}, x = {x}"
                );
                let l = |v| mod_struve(v, x).expect("mod_struve");
                let terms = [l(v - 1.0), -l(v + 1.0), -2.0 * v / x * l(v), -inhomogeneous];
                let size = terms.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
                assert!(
                    terms.iter().sum::<f64>().abs() < 1e-12 * size,
                    "L at order {v}, x = {x}"
                );
            }
        }
    }

    #[test]
    fn whole_grid_is_computed() {
        // Every point has to give a value (no error and no NaN), and L_v grows with x for v >= -1.
        for v in -20..=100 {
            for order in [f64::from(v), f64::from(v) + 0.37] {
                let mut previous = 0.0;
                for i in 1..=50 {
                    let x = 2.0 * f64::from(i);
                    let h = struve(order, x).unwrap_or_else(|e| panic!("{e}"));
                    assert!(h.is_finite(), "H_{order}({x}) = {h}");
                    let l = mod_struve(order, x).unwrap_or_else(|e| panic!("{e}"));
                    assert!(l.is_finite(), "L_{order}({x}) = {l}");
                    if order >= -1.0 {
                        assert!(l > previous, "L_{order}({x}) = {l} after {previous}");
                        previous = l;
                    }
                }
            }
        }
    }

    #[test]
    fn mod_struve_overflows_to_infinity() {
        assert!(mod_struve(0.0, 713.9).expect("finite").is_finite());
        for (v, x) in [
            (0.0, 714.0),
            (-0.3, 720.0),
            (-20.0, 1e4),
            (100.5, 1e300),
            (5.0, f64::INFINITY),
        ] {
            assert_eq!(mod_struve(v, x).expect("overflow"), f64::INFINITY);
        }
        assert_eq!(mod_struve(0.0, -714.0).expect("odd"), f64::NEG_INFINITY);
        assert_eq!(it_mod_struve0(800.0).expect("overflow"), f64::INFINITY);
    }

    #[test]
    fn limits_and_parity() {
        assert_eq!(struve(0.0, f64::INFINITY).expect("limit"), 0.0);
        assert_eq!(struve(1.0, f64::INFINITY).expect("limit"), FRAC_2_PI);
        assert_eq!(struve(2.0, f64::INFINITY).expect("limit"), f64::INFINITY);
        // H_(-3/2) = -J_(3/2) vanishes at 0; the sign of the pole is that of 1/Γ(v + 3/2).
        for f in [struve, mod_struve] {
            assert_eq!(f(-1.5, 0.0).expect("zero"), 0.0);
            assert_eq!(f(-1.2, 0.0).expect("pole"), f64::INFINITY);
            assert_eq!(f(-2.0, 0.0).expect("pole"), f64::NEG_INFINITY);
            for x in [3.0, 40.0] {
                let value = |v, x| f(v, x).expect("value");
                assert_eq!(value(0.0, -x), -value(0.0, x));
                assert_eq!(value(1.0, -x), value(1.0, x));
                assert_eq!(value(-3.0, -x), value(-3.0, x));
            }
            assert!(f(0.5, -1.0).is_err());
            assert!(f(1e6, 1.0).is_err());
        }
    }
}
