//! Closed forms of the acquisition functions.
//!
//! All four are functions of the posterior mean `mu`, the posterior standard
//! deviation `sigma` and the incumbent `f_best`; see
//! [`AcquisitionFunction::value`].  The normal cdf and pdf come from
//! `scirs2_core::numeric::erf` (`norm_cdf`, `norm_sf`, `norm_pdf`); only the
//! combination `phi(z) + z Phi(z)` of expected improvement, which cancels
//! catastrophically for `z << 0` when written that way, is evaluated
//! differently (see [`improvement_tail`]).

use super::types::AcquisitionFunction;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::numeric::erf::{norm_cdf, norm_pdf, norm_sf};

/// Below this `x` the direct form `phi(x) - x (1 - Phi(x))` of
/// [`improvement_tail`] loses at most about one digit; from here on the
/// continued fraction is used.
const TAIL_CONTINUED_FRACTION_MIN: f64 = 2.0;
/// Depth of the continued fraction; at `x = 2`, where it is the shallowest
/// converged, the truncation error is about `5e-23` (checked against mpmath).
const TAIL_CONTINUED_FRACTION_DEPTH: usize = 200;

/// `h(-x) = phi(x) - x (1 - Phi(x)) = phi(-x) + (-x) Phi(-x)` for `x >= 0`:
/// the expected improvement of a point `x` standard deviations *worse* than
/// the incumbent, in units of `sigma`.
///
/// For large `x` the two terms of the difference agree to `~2 ln(x)` digits
/// less than the result, so the difference is never formed there.  With the
/// Mills ratio `R(x) = (1 - Phi(x)) / phi(x) = 1 / (x + t(x))`, where
/// `t(x) = 1 / (x + 2 / (x + 3 / (x + ...)))` (Laplace's continued fraction),
/// one has `1 - x R(x) = t(x) R(x)`, hence `h(-x) = phi(x) t(x) / (x + t(x))`,
/// a quotient of positive numbers.
fn improvement_tail(x: f64) -> f64 {
    if x.is_infinite() {
        return 0.0;
    }
    if x < TAIL_CONTINUED_FRACTION_MIN {
        // x >= 0 here (the caller passes |z|); phi(x) >= x (1 - Phi(x)) always
        return (norm_pdf(x) - x * norm_sf(x)).max(0.0);
    }
    let mut tail = x;
    let mut k = TAIL_CONTINUED_FRACTION_DEPTH as f64;
    while k >= 2.0 {
        tail = x + k / tail;
        k -= 1.0;
    }
    let t = 1.0 / tail;
    norm_pdf(x) * t / (x + t)
}

/// Expected improvement `E[max(f_best - Y, 0)]`, `Y ~ N(mu, sigma^2)`, with
/// `d = f_best - mu` and `z = d / sigma`:
/// `sigma (z Phi(z) + phi(z))`, evaluated without cancellation.
fn expected_improvement(d: f64, sigma: f64) -> f64 {
    if sigma == 0.0 {
        return d.max(0.0);
    }
    let z = d / sigma;
    if z > 0.0 {
        // sigma h(z) = sigma (z + h(-z)) = d + sigma h(-z): two positive terms
        d + sigma * improvement_tail(z)
    } else {
        sigma * improvement_tail(-z)
    }
}

impl AcquisitionFunction {
    /// Evaluate the acquisition function for a Gaussian predictive
    /// distribution with mean `mean` and standard deviation `std_dev`.
    ///
    /// With `d = f_best - mean` and `z = d / std_dev`:
    ///
    /// | variant | value | convention |
    /// |---|---|---|
    /// | `EI` | `std_dev (z Phi(z) + phi(z))` | minimisation: improvement over `f_best`; maximise |
    /// | `PI` | `Phi(z)` | minimisation: P(value < `f_best`); maximise |
    /// | `UCB(kappa)` | `mean + kappa std_dev` | **maximisation**: maximise |
    /// | `LCB(kappa)` | `mean - kappa std_dev` | minimisation: minimise |
    ///
    /// For `std_dev = 0` the limits are used: `EI = max(d, 0)`, `PI` is 1, 0
    /// or (for `d = 0`) 1/2 according to the sign of `d`, and `UCB = LCB =
    /// mean`; `f_best` is ignored by UCB and LCB.  EI is evaluated without
    /// cancellation for very negative `z` (far tails) and stays finite when
    /// `d / std_dev` overflows.
    ///
    /// # Errors
    ///
    /// `mean` or `f_best` is not finite, `std_dev` is negative or not finite,
    /// or `kappa` is not finite.
    pub fn value(&self, mean: f64, std_dev: f64, f_best: f64) -> InterpolateResult<f64> {
        if !mean.is_finite() || !f_best.is_finite() {
            return Err(InterpolateError::invalid_input(
                "the predictive mean and f_best must be finite",
            ));
        }
        if !std_dev.is_finite() || std_dev < 0.0 {
            return Err(InterpolateError::invalid_input(
                "the predictive standard deviation must be finite and non-negative",
            ));
        }
        let d = f_best - mean;
        #[allow(unreachable_patterns)]
        match *self {
            AcquisitionFunction::EI => Ok(expected_improvement(d, std_dev)),
            AcquisitionFunction::PI => Ok(if std_dev == 0.0 {
                if d > 0.0 {
                    1.0
                } else if d < 0.0 {
                    0.0
                } else {
                    0.5
                }
            } else {
                norm_cdf(d / std_dev)
            }),
            AcquisitionFunction::UCB(kappa) => {
                check_kappa(kappa)?;
                Ok(mean + kappa * std_dev)
            }
            AcquisitionFunction::LCB(kappa) => {
                check_kappa(kappa)?;
                Ok(mean - kappa * std_dev)
            }
            _ => Err(InterpolateError::NotImplemented(
                "unknown acquisition function variant".into(),
            )),
        }
    }
}

fn check_kappa(kappa: f64) -> InterpolateResult<()> {
    if kappa.is_finite() {
        Ok(())
    } else {
        Err(InterpolateError::invalid_input(
            "the exploration weight kappa must be finite",
        ))
    }
}
