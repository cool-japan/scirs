//! Black-Scholes model implementations

use crate::error::IntegrateResult;
use crate::specialized::finance::types::{FinancialOption, OptionType};

/// Calculate the cumulative normal distribution
///
/// Delegates to [`scirs2_core::numeric::erf::norm_cdf`], which does not cancel
/// in the lower tail (unlike `0.5 * (1 + erf(x / sqrt 2))`).
pub fn normal_cdf(x: f64) -> f64 {
    scirs2_core::numeric::erf::norm_cdf(x)
}

/// Black-Scholes formula for European options
pub fn black_scholes_price(
    spot: f64,
    strike: f64,
    rate: f64,
    dividend: f64,
    volatility: f64,
    time: f64,
    option_type: OptionType,
) -> f64 {
    let d1 = ((spot / strike).ln() + (rate - dividend + 0.5 * volatility * volatility) * time)
        / (volatility * time.sqrt());
    let d2 = d1 - volatility * time.sqrt();

    match option_type {
        OptionType::Call => {
            spot * (-(dividend * time)).exp() * normal_cdf(d1)
                - strike * (-(rate * time)).exp() * normal_cdf(d2)
        }
        OptionType::Put => {
            strike * (-(rate * time)).exp() * normal_cdf(-d2)
                - spot * (-(dividend * time)).exp() * normal_cdf(-d1)
        }
    }
}
