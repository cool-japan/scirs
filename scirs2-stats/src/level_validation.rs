//! Crate-private validation of confidence levels, significance levels and
//! probabilities that are turned into a standard normal quantile.
//!
//! The normal quantile kernels (`scirs2_core::numeric::erf::norm_ppf`,
//! `norm_isf`, ...) are exact: they return `±inf` at the endpoints and NaN
//! outside `[0, 1]`. A user-supplied level must therefore be checked before
//! it reaches them, instead of being clamped into range (which silently
//! answers a different question) or propagated as NaN / infinite bounds.

use crate::error::{StatsError, StatsResult};
use scirs2_core::numeric::Float;
use std::fmt::Display;

/// `true` when `value` lies in the open interval `(0, 1)`. NaN is rejected.
#[inline]
pub(crate) fn is_open_unit<F: Float>(value: F) -> bool {
    value > F::zero() && value < F::one()
}

/// Validate a confidence level, significance level (alpha) or tail
/// probability that is converted into a normal quantile: it must satisfy
/// `0 < value < 1`; NaN is invalid.
///
/// A level of exactly 1 (or an alpha of exactly 0) is rejected because the
/// corresponding two-sided normal interval has infinite width.
///
/// Returns `value` unchanged on success, and
/// [`StatsError::InvalidArgument`] naming `name` and `value` otherwise.
pub(crate) fn check_open_unit<F: Float + Display>(name: &str, value: F) -> StatsResult<F> {
    if is_open_unit(value) {
        Ok(value)
    } else {
        Err(StatsError::InvalidArgument(format!(
            "{name} must satisfy 0 < {name} < 1, got {value}"
        )))
    }
}

/// Validate a probability that may legitimately sit on either endpoint
/// (a quantile probability, where `q = 0` and `q = 1` map to the support
/// bounds): it must satisfy `0 <= value <= 1`; NaN is invalid.
pub(crate) fn check_closed_unit<F: Float + Display>(name: &str, value: F) -> StatsResult<F> {
    if value >= F::zero() && value <= F::one() {
        Ok(value)
    } else {
        Err(StatsError::InvalidArgument(format!(
            "{name} must satisfy 0 <= {name} <= 1, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_unit_accepts_interior_and_rejects_everything_else() {
        for v in [1e-300, 0.05, 0.5, 0.95, 1.0 - f64::EPSILON] {
            assert_eq!(check_open_unit("level", v).ok(), Some(v));
        }
        for v in [
            0.0,
            1.0,
            -0.1,
            1.5,
            95.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let err = check_open_unit("level", v);
            assert!(err.is_err(), "{v} accepted");
            if let Err(StatsError::InvalidArgument(msg)) = err {
                assert!(msg.contains("level"), "{msg}");
            } else {
                panic!("wrong error variant for {v}");
            }
        }
        assert!(check_open_unit("alpha", 0.05f32).is_ok());
        assert!(check_open_unit("alpha", f32::NAN).is_err());
    }

    #[test]
    fn closed_unit_accepts_endpoints() {
        for v in [0.0, 0.5, 1.0] {
            assert_eq!(check_closed_unit("q", v).ok(), Some(v));
        }
        for v in [-1e-12, 1.0 + 1e-12, f64::NAN] {
            assert!(check_closed_unit("q", v).is_err());
        }
    }
}
