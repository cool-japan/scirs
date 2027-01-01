//! Double-precision kernel of the regularised incomplete beta function: both tails, and the
//! inverses with respect to each argument.

use super::real_kernels::{betaln_positive, recip_beta_scaled, stirling_delta};
use crate::error::{SpecialError, SpecialResult};

/// `ln(1 + s) − s` without cancellation for small `s`.
fn ln1p_minus(s: f64) -> f64 {
    if !(-0.4..0.6).contains(&s) {
        return s.ln_1p() - s;
    }
    // ln(1+s) = 2 artanh(r) with r = s/(2+s), and 2r − s = −rs
    let r = s / (2.0 + s);
    let square = r * r;
    let (mut power, mut sum, mut k) = (2.0 * r * square, 0.0, 3.0);
    loop {
        let term: f64 = power / k;
        sum += term;
        if term.abs() <= 1e-18 * f64::abs(sum) || term == 0.0 {
            return sum - r * s;
        }
        power *= square;
        k += 2.0;
    }
}

/// `x^a y^b / (a B(a, b))` for `x + y = 1`.
fn prefactor(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a.min(b) >= 10.0 {
        // Relative to the maximum at x = a/(a+b), where the large logarithms cancel
        let total = a + b;
        let shift = x * b - y * a;
        let exponent = a * ln1p_minus(shift / a)
            + b * ln1p_minus(-shift / b)
            + (stirling_delta(total) - stirling_delta(a) - stirling_delta(b));
        return (b / (std::f64::consts::TAU * a * total)).sqrt() * exponent.exp();
    }
    // ln y from the smaller of the two
    let (ln_x, ln_y) = if x < 0.5 {
        (x.ln(), (-x).ln_1p())
    } else {
        ((-y).ln_1p(), y.ln())
    };
    let (px, py) = ((a * ln_x).exp(), (b * ln_y).exp());
    let direct = (px * py) * recip_beta_scaled(a, b, 1.0) / a;
    if direct.is_finite() && px * py > 1e-290 {
        direct
    } else {
        (a * ln_x + b * ln_y - betaln_positive(a, b) - a.ln()).exp()
    }
}

/// Continued fraction DLMF 8.17.22 by the modified Lentz method.
fn fraction(a: f64, b: f64, x: f64) -> Option<f64> {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    // About √max(a, b) terms are needed, and more close to the singularity at x = 1
    let limit = 200 + (20.0 * (a.max(b) + 4.0 / (1.0 - x)).sqrt()).min(1e7) as usize;
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0));
    let mut value = d;
    for m in 1..limit {
        let m = m as f64;
        let m2 = 2.0 * m;
        let even = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2));
        d = 1.0 / guard(1.0 + even * d);
        c = guard(1.0 + even / c);
        value *= d * c;
        let odd = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0));
        d = 1.0 / guard(1.0 + odd * d);
        c = guard(1.0 + odd / c);
        let change = d * c;
        value *= change;
        if (change - 1.0).abs() < 4e-16 {
            return Some(value);
        }
    }
    None
}

/// `(I_x(a, b), 1 − I_x(a, b))` for `a, b > 0` and `y = 1 − x`, each tail with its own
/// relative accuracy.
pub(crate) fn tails(a: f64, b: f64, x: f64, y: f64) -> SpecialResult<(f64, f64)> {
    if x <= 0.0 {
        return Ok((0.0, 1.0));
    }
    if y <= 0.0 {
        return Ok((1.0, 0.0));
    }
    let one_tail = |a: f64, b: f64, x: f64, y: f64| -> SpecialResult<f64> {
        let factor = prefactor(a, b, x, y);
        if factor == 0.0 {
            return Ok(0.0);
        }
        fraction(a, b, x).map(|f| factor * f).ok_or_else(|| {
            SpecialError::ConvergenceError(format!(
                "incomplete beta function: no convergence for a={a}, b={b}, x={x}"
            ))
        })
    };
    if x <= (a + 1.0) / (a + b + 2.0) {
        let p = one_tail(a, b, x, y)?.min(1.0);
        // For small a the complement is small although x is below the mean
        let q = if p > 0.9 && y < 0.999 {
            one_tail(b, a, y, x)?
        } else {
            1.0 - p
        };
        Ok((p, q))
    } else {
        let q = one_tail(b, a, y, x)?.min(1.0);
        let p = if q > 0.9 && x < 0.999 {
            one_tail(a, b, x, y)?
        } else {
            1.0 - q
        };
        Ok((p, q))
    }
}

/// Solves for the `t` where the pair of tails equals `(p, 1 − p)`; `rising` tells whether the
/// first tail grows with `t`.  The search starts at `start` and stays within `bounds`; `None`
/// if there is no solution in them.
pub(crate) fn solve(
    tails: impl Fn(f64) -> SpecialResult<(f64, f64)>,
    p: f64,
    rising: bool,
    start: f64,
    bounds: (f64, f64),
) -> SpecialResult<Option<f64>> {
    let q = 1.0 - p;
    // Logarithm of the smaller tail, which is nearly linear far away from the centre
    let defect = |t: f64| -> SpecialResult<f64> {
        let (lower, upper) = tails(t)?;
        let value = if p <= 0.5 {
            lower.max(1e-320).ln() - p.ln()
        } else {
            q.ln() - upper.max(1e-320).ln()
        };
        Ok(if rising { value } else { -value })
    };
    let (mut low, mut high) = (start, start);
    let (mut f_low, mut f_high) = (defect(start)?, 0.0);
    f_high += f_low;
    let mut step = 0.5;
    while f_low > 0.0 {
        if low <= bounds.0 {
            return Ok(None);
        }
        (high, f_high) = (low, f_low);
        low = (low - step).max(bounds.0);
        f_low = defect(low)?;
        step *= 2.0;
    }
    while f_high < 0.0 {
        if high >= bounds.1 {
            return Ok(None);
        }
        (low, f_low) = (high, f_high);
        high = (high + step).min(bounds.1);
        f_high = defect(high)?;
        step *= 2.0;
    }
    // Ridders' method
    for _ in 0..200 {
        if f_low == 0.0 {
            return Ok(Some(low));
        }
        if f_high == 0.0 {
            return Ok(Some(high));
        }
        let middle = 0.5 * (low + high);
        if high - low <= 2e-16 * middle.abs().max(0.1) {
            return Ok(Some(middle));
        }
        let f_middle = defect(middle)?;
        let root = (f_middle * f_middle - f_low * f_high).sqrt();
        let next = if root > 0.0 {
            (middle - (middle - low) * f_middle / root).clamp(low, high)
        } else {
            middle
        };
        let previous = high - low;
        let f_next = defect(next)?;
        for (t, f) in [(middle, f_middle), (next, f_next)] {
            if f <= 0.0 && t > low {
                (low, f_low) = (t, f);
            }
            if f >= 0.0 && t < high {
                (high, f_high) = (t, f);
            }
        }
        if high - low >= previous {
            return Ok(Some(next));
        }
    }
    Ok(Some(0.5 * (low + high)))
}

/// `(x, 1 − x)` with `I_x(a, b) = p`.
pub(crate) fn inverse_x(p: f64, a: f64, b: f64) -> SpecialResult<(f64, f64)> {
    if p <= 0.0 {
        return Ok((0.0, 1.0));
    }
    if p >= 1.0 {
        return Ok((1.0, 0.0));
    }
    // t = ln(x / (1 − x)).  In t both ends of the interval are resolved.
    let split = |t: f64| (1.0 / (1.0 + (-t).exp()), 1.0 / (1.0 + t.exp()));
    let start = (a / b).ln().clamp(-700.0, 700.0);
    let found = solve(
        |t| {
            let (x, y) = split(t);
            tails(a, b, x, y)
        },
        p,
        true,
        start,
        (-745.0, 745.0),
    )?;
    Ok(match found {
        Some(t) => split(t),
        // The solution is closer to an end than the smallest floating-point number
        None if tails(a, b, 0.5, 0.5)?.0 > p => (0.0, 1.0),
        None => (1.0, 0.0),
    })
}

/// `a` with `I_x(a, b) = p`, for `0 < p < 1` and `0 < x < 1`; `None` outside of
/// `1e-300 … 1e300`.
pub(crate) fn inverse_a(p: f64, b: f64, x: f64, y: f64) -> SpecialResult<Option<f64>> {
    // The function falls from 1 to 0 as a grows
    let start = (b * x / y).ln().clamp(-20.0, 20.0);
    Ok(solve(
        |t| tails(t.exp(), b, x, y),
        p,
        false,
        start,
        (-690.0, 690.0),
    )?
    .map(f64::exp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_tails_match_mpmath() {
        let cases = [
            (0.3, 0.2, 0.01, 0.10825981584964676, 0.8917401841503533),
            (0.3, 0.2, 0.999, 0.8378921304158607, 0.16210786958413925),
            (1.0, 1.0, 0.25, 0.25, 0.75),
            (2.0, 5.0, 1e-12, 1.4999999999959998e-23, 1.0),
            (2.0, 5.0, 0.9, 0.999945, 5.499999999999994e-05),
            (12.0, 30.0, 0.1, 0.0004897230897851346, 0.9995102769102149),
            (12.0, 30.0, 0.9, 1.0, 1.0319624955678587e-21),
            (5e-05, 3.0, 0.2, 0.9999755276358452, 2.4472364154777397e-05),
            (3.0, 0.0001, 0.5, 6.815397952808884e-06, 0.9999931846020472),
            (1000.0, 1200.0, 0.3, 9.712904734094682e-53, 1.0),
            (1000.0, 1200.0, 0.45, 0.3346623426715413, 0.6653376573284587),
            (
                50000.0,
                40000.0,
                0.56,
                0.996372102904679,
                0.003627897095320949,
            ),
            (9.5, 2000.0, 0.01, 0.9969998206854278, 0.003000179314572231),
            (150.0, 0.5, 0.999, 0.5841017285690577, 0.41589827143094227),
            (70.0, 33.0, 0.68, 0.4932590235031003, 0.5067409764968998),
        ];
        for (a, b, x, p, q) in cases {
            let got = tails(a, b, x, 1.0 - x).expect("value");
            assert!((got.0 - p).abs() < 1e-12 * p, "{a} {b} {x}: {got:?} {p:e}");
            assert!((got.1 - q).abs() < 1e-12 * q, "{a} {b} {x}: {got:?} {q:e}");
        }
    }

    #[test]
    fn inverses_return_to_the_argument() {
        for p in [1e-12, 0.03, 0.5, 0.97, 1.0 - 1e-9] {
            for (a, b) in [(0.3, 0.4), (2.0, 7.5), (40.0, 3.0), (900.0, 1100.0)] {
                let (x, y) = inverse_x(p, a, b).expect("x");
                let (lower, upper) = tails(a, b, x, y).expect("tails");
                assert!((lower - p).abs() < 1e-11 * p, "{p} {a} {b}");
                assert!((upper - (1.0 - p)).abs() < 1e-11 * (1.0 - p), "{p} {a} {b}");
                let back = inverse_a(p, b, x, y).expect("a").expect("in range");
                assert!((back - a).abs() < 1e-9 * a, "{p} {a} {b}: {back}");
            }
        }
    }
}
