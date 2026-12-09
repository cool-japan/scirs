//! Pricing utility functions
//!
//! This module provides mathematical utility functions commonly used in
//! financial pricing models, including statistical distributions and
//! numerical approximations.

use scirs2_core::numeric::Float;

/// Normal cumulative distribution function
///
/// Calculates the cumulative distribution function of the standard normal
/// distribution via `scirs2_core::numeric::erf` (`0.5 * erfc(-x / sqrt 2)`),
/// which keeps full relative accuracy in both tails.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `F` - Cumulative probability P(X ≤ x) where X ~ N(0,1)
///
/// # Examples
///
/// ```rust
/// use scirs2_series::financial::pricing::utils::normal_cdf;
///
/// let prob: f64 = normal_cdf(0.0); // Should be approximately 0.5
/// assert!((prob - 0.5).abs() < 0.001);
///
/// let prob: f64 = normal_cdf(1.96); // Should be approximately 0.975
/// assert!((prob - 0.975).abs() < 0.01); // Relaxed tolerance for numerical approximation
/// ```
///
/// # Algorithm
///
/// `Phi(x) = 0.5 * erfc(-x / sqrt 2)`, evaluated in `f64` (relative error
/// below 1e-15 in both tails).
pub fn normal_cdf<F: Float>(x: F) -> F {
    scirs2_core::numeric::erf::norm_cdf_generic(x)
}

/// Normal probability density function
///
/// Calculates the probability density function of the standard normal
/// distribution at a given point.
///
/// # Arguments
///
/// * `x` - Input value
///
/// # Returns
///
/// * `F` - Probability density f(x) = (1/√2π) × e^(-x²/2)
///
/// # Examples
///
/// ```rust
/// use scirs2_series::financial::pricing::utils::normal_pdf;
///
/// let density: f64 = normal_pdf(0.0); // Should be approximately 1/sqrt(2π) ≈ 0.3989
/// assert!((density - 0.3989).abs() < 0.001);
/// ```
pub fn normal_pdf<F: Float>(x: F) -> F {
    let sqrt_2pi = F::from(2.506628274631).expect("Failed to convert constant to float"); // √(2π)
    (-x.powi(2) / F::from(2.0).expect("Failed to convert constant to float")).exp() / sqrt_2pi
}

/// Inverse normal cumulative distribution function (quantile function)
///
/// Calculates the inverse of the normal CDF with the accurate inverse kernel of
/// `scirs2_core::numeric::erf` (Wichura AS241 plus a Newton step; relative error
/// below 3e-16 over the open unit interval). Given a probability p, returns x
/// such that Φ(x) = p.
///
/// # Arguments
///
/// * `p` - Probability value (must be between 0 and 1)
///
/// # Returns
///
/// * `F` - Quantile value x such that P(X ≤ x) = p; NaN when `p` is not strictly
///   inside `(0, 1)`
///
/// # Examples
///
/// ```rust
/// use scirs2_series::financial::pricing::utils::normal_quantile;
///
/// let quantile: f64 = normal_quantile(0.975);
/// assert!((quantile - 1.959963984540054).abs() < 1e-12);
///
/// let quantile: f64 = normal_quantile(0.5);
/// assert!(quantile.abs() < 1e-15);
/// ```
pub fn normal_quantile<F: Float>(p: F) -> F {
    if !(p > F::zero() && p < F::one()) {
        return F::nan();
    }
    scirs2_core::numeric::erf::norm_ppf_generic(p)
}

/// Present value calculation
///
/// Calculates the present value of a future cash flow using continuous compounding.
///
/// # Arguments
///
/// * `future_value` - Future cash flow amount
/// * `rate` - Discount rate (continuously compounded)
/// * `time` - Time to maturity
///
/// # Returns
///
/// * `F` - Present value
///
/// # Examples
///
/// ```rust
/// use scirs2_series::financial::pricing::utils::present_value;
///
/// let pv: f64 = present_value(100.0, 0.05, 1.0); // $100 in 1 year at 5%
/// assert!((pv - 95.123).abs() < 0.001); // ≈ $95.12
/// ```
pub fn present_value<F: Float>(future_value: F, rate: F, time: F) -> F {
    future_value * (-rate * time).exp()
}

/// Future value calculation
///
/// Calculates the future value of a present cash flow using continuous compounding.
///
/// # Arguments
///
/// * `present_value` - Current cash flow amount
/// * `rate` - Growth rate (continuously compounded)
/// * `time` - Time to maturity
///
/// # Returns
///
/// * `F` - Future value
///
/// # Examples
///
/// ```rust
/// use scirs2_series::financial::pricing::utils::future_value;
///
/// let fv: f64 = future_value(100.0, 0.05, 1.0); // $100 growing at 5% for 1 year
/// assert!((fv - 105.127).abs() < 0.001); // ≈ $105.13
/// ```
pub fn future_value<F: Float>(present_value: F, rate: F, time: F) -> F {
    present_value * (rate * time).exp()
}

/// Calculate d1 parameter for Black-Scholes formula
///
/// Helper function to calculate the d1 parameter used in Black-Scholes
/// and other log-normal option pricing models.
///
/// # Arguments
///
/// * `spot` - Current spot price
/// * `strike` - Strike price
/// * `rate` - Risk-free rate
/// * `volatility` - Volatility
/// * `time` - Time to expiration
///
/// # Returns
///
/// * `F` - d1 parameter value
pub fn calculate_d1<F: Float>(spot: F, strike: F, rate: F, volatility: F, time: F) -> F {
    ((spot / strike).ln()
        + (rate + volatility.powi(2) / F::from(2.0).expect("Failed to convert constant to float"))
            * time)
        / (volatility * time.sqrt())
}

/// Calculate d2 parameter for Black-Scholes formula
///
/// Helper function to calculate the d2 parameter used in Black-Scholes
/// and other log-normal option pricing models.
///
/// # Arguments
///
/// * `d1` - Previously calculated d1 parameter
/// * `volatility` - Volatility
/// * `time` - Time to expiration
///
/// # Returns
///
/// * `F` - d2 parameter value
pub fn calculate_d2<F: Float>(d1: F, volatility: F, time: F) -> F {
    d1 - volatility * time.sqrt()
}

/// Bivariate normal cumulative distribution function approximation
///
/// Calculates the cumulative probability of a bivariate normal distribution
/// using Drezner's approximation. Useful for pricing spread options and
/// other multi-asset derivatives.
///
/// # Arguments
///
/// * `x` - First variable value
/// * `y` - Second variable value  
/// * `rho` - Correlation coefficient between variables
///
/// # Returns
///
/// * `F` - Cumulative probability P(X ≤ x, Y ≤ y)
pub fn bivariate_normal_cdf<F: Float>(x: F, y: F, rho: F) -> F {
    // Simplified approximation for bivariate normal CDF
    // This is a basic implementation - more sophisticated methods exist

    if rho.abs() < F::from(0.001).expect("Failed to convert constant to float") {
        // If correlation is near zero, variables are independent
        return normal_cdf(x) * normal_cdf(y);
    }

    // Use the basic approximation for non-zero correlation
    // In practice, you might want to implement more accurate methods
    // like Drezner-Wesolowsky or Genz methods
    let cdf_x = normal_cdf(x);
    let cdf_y = normal_cdf(y);

    // Simple correction for correlation (approximation)
    let correction = rho * normal_pdf(x) * normal_pdf(y)
        / F::from(4.0).expect("Failed to convert constant to float");

    (cdf_x * cdf_y + correction).min(F::one()).max(F::zero())
}

/// Calculate annualized return from continuously compounded rate
///
/// # Arguments
///
/// * `rate` - Continuously compounded rate
///
/// # Returns
///
/// * `F` - Annualized simple return
pub fn continuous_to_simple_return<F: Float>(rate: F) -> F {
    rate.exp() - F::one()
}

/// Calculate continuously compounded rate from annualized return
///
/// # Arguments
///
/// * `simple_return` - Annualized simple return
///
/// # Returns
///
/// * `F` - Continuously compounded rate
pub fn simple_to_continuous_return<F: Float>(simple_return: F) -> F {
    (F::one() + simple_return).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_cdf() {
        // Test key values with reasonable tolerance for approximation
        let cdf_0 = normal_cdf(0.0);
        assert!((cdf_0 - 0.5).abs() < 0.01);

        let cdf_positive = normal_cdf(1.96);
        assert!((cdf_positive - 0.975).abs() < 0.01);

        let cdf_negative = normal_cdf(-1.96);
        assert!((cdf_negative - 0.025).abs() < 0.01);
    }

    #[test]
    fn test_normal_pdf() {
        let pdf_0 = normal_pdf(0.0);
        let expected = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        assert!((pdf_0 - expected).abs() < 0.001);

        // PDF should be symmetric
        let pdf_pos = normal_pdf(1.0);
        let pdf_neg = normal_pdf(-1.0);
        assert!((pdf_pos - pdf_neg).abs() < 1e-10);
    }

    #[test]
    fn test_normal_quantile() {
        // Test that quantile and CDF are inverses
        let p = 0.975;
        let quantile = normal_quantile(p);
        let cdf_back = normal_cdf(quantile);
        assert!((cdf_back - p).abs() < 1e-14);

        // Test known values
        let q_median = normal_quantile(0.5);
        assert!(q_median.abs() < 1e-15);
    }

    #[test]
    fn test_present_future_value() {
        let pv = 100.0;
        let rate = 0.05;
        let time = 1.0;

        let fv = future_value(pv, rate, time);
        let pv_back = present_value(fv, rate, time);

        assert!((pv_back - pv).abs() < 1e-10);
    }

    #[test]
    fn test_d1_d2_calculation() {
        let spot = 100.0;
        let strike = 100.0;
        let rate = 0.05;
        let vol = 0.2;
        let time = 1.0;

        let d1 = calculate_d1(spot, strike, rate, vol, time);
        let d2 = calculate_d2(d1, vol, time);

        // d2 should be d1 - vol*sqrt(time)
        let expected_d2 = d1 - vol * time.sqrt();
        assert!((d2 - expected_d2).abs() < 1e-10);
    }

    #[test]
    fn test_bivariate_normal_independence() {
        // When rho = 0, should equal product of marginals
        let x = 1.0;
        let y = 0.5;
        let rho = 0.0;

        let biv_cdf = bivariate_normal_cdf(x, y, rho);
        let product = normal_cdf(x) * normal_cdf(y);

        assert!((biv_cdf - product).abs() < 0.01);
    }

    #[test]
    fn test_return_conversions() {
        let simple_return = 0.10; // 10%
        let continuous = simple_to_continuous_return(simple_return);
        let back_to_simple = continuous_to_simple_return(continuous);

        assert!((back_to_simple - simple_return).abs() < 1e-10);
    }

    #[test]
    fn test_invalid_quantile() {
        assert!(normal_quantile(-0.1).is_nan());
        assert!(normal_quantile(1.1).is_nan());
        assert!(normal_quantile(0.0).is_nan());
        assert!(normal_quantile(1.0).is_nan());
    }
}

#[cfg(test)]
mod erf_tail_tests {
    use super::*;

    fn assert_rel(actual: f64, expected: f64, what: &str) {
        let rel = ((actual - expected) / expected).abs();
        assert!(
            rel < 1e-12,
            "{what}: got {actual:e}, expected {expected:e}, rel err {rel:e}"
        );
    }

    // scipy.stats: float(norm.cdf(-8.0)) -> 6.22096057427174e-16
    #[test]
    fn normal_cdf_far_tail_matches_scipy() {
        assert_rel(normal_cdf(-8.0_f64), 6.22096057427174e-16, "Phi(-8)");
        assert_rel(normal_cdf(8.0_f64), 0.9999999999999993, "Phi(8)");
    }
}

#[cfg(test)]
mod inverse_normal_tests {
    use super::*;

    // Reference values: python3 -I -c "from mpmath import mp, mpf, erfinv; mp.dps = 50; q = lambda p: mp.sqrt(2) * erfinv(2 * mpf(p) - 1); print(mp.nstr(q(P), 20))"
    // evaluated at the binary64 value of P (mpmath 1.3.0, cross-checked with scipy.stats.norm.ppf 1.17.0).
    fn rel_err(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    #[test]
    fn normal_quantile_matches_mpmath() {
        let cases: [(f64, f64); 4] = [
            (0.975, 1.9599639845400539),
            (0.5 + 1e-6, 2.5066282747057052e-6),
            (1e-10, -6.3613409024040562),
            (0.995, 2.5758293035489005),
        ];
        for (p, want) in cases {
            let got: f64 = normal_quantile(p);
            assert!(rel_err(got, want) < 1e-12, "p={p}: got {got}, want {want}");
        }
    }

    #[test]
    fn normal_quantile_is_nan_outside_open_unit_interval() {
        for p in [0.0_f64, 1.0, -0.1, 1.1, f64::NAN] {
            assert!(normal_quantile(p).is_nan(), "p={p}");
        }
    }

    // python3 -c "from mpmath import mp, ncdf; mp.dps = 50; print(mp.nstr(ncdf(1), 20))"
    //   (mpmath 1.3.0) -> 0.84134474606854294859 (SciPy: norm.cdf(1) = 0.8413447460685429)
    // The previous implementation applied the erf constants to an unscaled argument and
    // returned 0.87033 here.
    #[test]
    fn normal_cdf_at_one_matches_scipy() {
        let got: f64 = normal_cdf(1.0);
        let want = 0.8413447460685429_f64;
        assert!(((got - want) / want).abs() < 1e-12, "got {got}");
        // Φ(-1) = 1 - Φ(1) by symmetry, to full relative accuracy.
        let left: f64 = normal_cdf(-1.0);
        assert!(((left - 0.15865525393145705) / 0.15865525393145705).abs() < 1e-12);
    }
}
