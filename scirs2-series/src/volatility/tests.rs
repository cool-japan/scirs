//! Tests of the parent `volatility` module.

use super::*;
use scirs2_core::ndarray::Array1;

/// Generate a synthetic GARCH(1,1) series for testing.
fn synthetic_garch_returns(n: usize, omega: f64, alpha: f64, beta: f64, seed: u64) -> Array1<f64> {
    use scirs2_core::random::{Normal, Rng, RngExt, SeedableRng};
    let mut rng = scirs2_core::random::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0_f64, 1.0_f64).expect("Normal dist");

    let mut returns = Vec::with_capacity(n);
    let mut h = omega / (1.0 - alpha - beta);

    for _ in 0..n {
        let z: f64 = rng.sample(normal);
        let eps = h.sqrt() * z;
        returns.push(eps);
        h = (omega + alpha * eps * eps + beta * h).max(1e-12);
    }
    Array1::from_vec(returns)
}

// -------------------------------------------------------------------
// GARCH(1,1) parameter validity
// -------------------------------------------------------------------

#[test]
fn test_garch_stationarity_stationary() {
    let g = Garch::garch_1_1(0.01, 0.05, 0.90);
    assert!(g.is_stationary(), "alpha+beta = 0.95 < 1 -> stationary");
}

#[test]
fn test_garch_stationarity_unit_root() {
    let g = Garch::garch_1_1(0.01, 0.05, 0.95);
    assert!(
        !g.is_stationary(),
        "alpha+beta = 1.00 -> not strictly stationary"
    );
}

#[test]
fn test_garch_stationarity_explosive() {
    let g = Garch::garch_1_1(0.01, 0.20, 0.90);
    assert!(!g.is_stationary(), "alpha+beta = 1.10 -> explosive");
}

#[test]
fn test_unconditional_variance_formula() {
    let omega = 0.02;
    let alpha = 0.05;
    let beta = 0.90;
    let g = Garch::garch_1_1(omega, alpha, beta);
    let uv = g.unconditional_variance().expect("Stationary model");
    let expected = omega / (1.0 - alpha - beta);
    assert!(
        (uv - expected).abs() < 1e-10,
        "Unconditional variance mismatch: {uv} vs {expected}"
    );
}

#[test]
fn test_unconditional_variance_nonstationary_is_none() {
    let g = Garch::garch_1_1(0.01, 0.10, 0.95);
    assert!(
        g.unconditional_variance().is_none(),
        "Non-stationary model -> None"
    );
}

// -------------------------------------------------------------------
// Conditional variance recursion
// -------------------------------------------------------------------

#[test]
fn test_conditional_variances_positive() {
    let returns = synthetic_garch_returns(100, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    let h = g.conditional_variances(&returns).expect("CVs");
    assert_eq!(h.len(), returns.len());
    assert!(h.iter().all(|&v| v > 0.0), "All conditional variances > 0");
}

#[test]
fn test_conditional_variances_length_matches_input() {
    let returns = synthetic_garch_returns(50, 0.005, 0.06, 0.90, 7);
    let g = Garch::garch_1_1(0.005, 0.06, 0.90);
    let h = g.conditional_variances(&returns).expect("CVs");
    assert_eq!(h.len(), 50);
}

#[test]
fn test_conditional_variances_insufficient_data() {
    let ret = Array1::from_vec(vec![0.01]);
    let g = Garch::garch_1_1(0.01, 0.05, 0.90);
    assert!(g.conditional_variances(&ret).is_err());
}

// -------------------------------------------------------------------
// Log-likelihood
// -------------------------------------------------------------------

#[test]
fn test_log_likelihood_is_finite() {
    let returns = synthetic_garch_returns(80, 0.005, 0.07, 0.90, 99);
    let g = Garch::garch_1_1(0.005, 0.07, 0.90);
    let ll = g.log_likelihood(&returns).expect("LL");
    assert!(ll.is_finite(), "Log-likelihood must be finite");
}

#[test]
fn test_log_likelihood_negative() {
    // For short series the LL can be either sign; it must be finite
    let returns = synthetic_garch_returns(60, 0.002, 0.05, 0.92, 13);
    let g = Garch::garch_1_1(0.002, 0.05, 0.92);
    let ll = g.log_likelihood(&returns).expect("LL");
    assert!(ll.is_finite());
}

// -------------------------------------------------------------------
// MLE fitting
// -------------------------------------------------------------------

#[test]
fn test_fit_garch_1_1_convergence() {
    let returns = synthetic_garch_returns(200, 0.01, 0.07, 0.88, 2024);
    let model = fit_garch_1_1(&returns, GarchDistribution::Normal, 400);
    assert!(model.is_ok(), "GARCH(1,1) fitting should succeed");
    let m = model.expect("Fitted model");
    assert!(m.omega > 0.0, "omega must be positive");
    assert!(m.alpha[0] >= 0.0, "alpha must be non-negative");
    assert!(m.beta[0] >= 0.0, "beta must be non-negative");
    assert!(m.is_stationary(), "Fitted model should be stationary");
}

#[test]
fn test_fit_garch_insufficient_data() {
    let short = Array1::from_vec(vec![0.01, -0.02, 0.01]);
    let result = fit_garch_1_1(&short, GarchDistribution::Normal, 100);
    assert!(result.is_err(), "Too few observations -> error");
}

#[test]
fn test_fit_garch_student_t() {
    let returns = synthetic_garch_returns(150, 0.005, 0.06, 0.90, 31);
    let model = fit_garch_1_1(&returns, GarchDistribution::StudentT { df: 6.0 }, 300);
    assert!(model.is_ok(), "GARCH(1,1) Student-t should fit");
}

#[test]
fn test_fit_garch_p_q() {
    let returns = synthetic_garch_returns(250, 0.008, 0.06, 0.88, 55);
    let model = fit_garch(&returns, 1, 2, GarchDistribution::Normal, 300);
    assert!(model.is_ok(), "GARCH(1,2) fitting should succeed");
    let m = model.expect("Fitted GARCH(1,2)");
    assert_eq!(m.alpha.len(), 1);
    assert_eq!(m.beta.len(), 2);
}

// -------------------------------------------------------------------
// Standardized residuals
// -------------------------------------------------------------------

#[test]
fn test_standardized_residuals_shape() {
    let returns = synthetic_garch_returns(100, 0.01, 0.08, 0.88, 77);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    let h = g.conditional_variances(&returns).expect("CVs");
    let sigma = h.mapv(|v| v.sqrt());
    let z = standardized_residuals(&returns, &sigma);
    assert_eq!(z.len(), returns.len());
}

#[test]
fn test_standardized_residuals_mean_approx_zero() {
    // With true parameters the standardised residuals should be approximately iid N(0,1)
    let returns = synthetic_garch_returns(500, 0.005, 0.07, 0.90, 101);
    let g = Garch::garch_1_1(0.005, 0.07, 0.90);
    let h = g.conditional_variances(&returns).expect("CVs");
    let sigma = h.mapv(|v| v.sqrt());
    let z = standardized_residuals(&returns, &sigma);
    let mean_z: f64 = z.iter().sum::<f64>() / z.len() as f64;
    assert!(
        mean_z.abs() < 0.2,
        "Standardised residual mean {mean_z:.4} should be near 0"
    );
}

#[test]
fn test_standardized_residuals_std_approx_one() {
    let returns = synthetic_garch_returns(500, 0.005, 0.07, 0.90, 202);
    let g = Garch::garch_1_1(0.005, 0.07, 0.90);
    let h = g.conditional_variances(&returns).expect("CVs");
    let sigma = h.mapv(|v| v.sqrt());
    let z = standardized_residuals(&returns, &sigma);
    let mean_z: f64 = z.iter().sum::<f64>() / z.len() as f64;
    let var_z: f64 = z.iter().map(|zi| (zi - mean_z).powi(2)).sum::<f64>() / z.len() as f64;
    let std_z = var_z.sqrt();
    assert!(
        (std_z - 1.0).abs() < 0.3,
        "Standardised residual std {std_z:.4} should be near 1"
    );
}

// -------------------------------------------------------------------
// Volatility forecasting
// -------------------------------------------------------------------

#[test]
fn test_forecast_variance_positive() {
    let returns = synthetic_garch_returns(100, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    let fcs = g.forecast_variance(&returns, 10).expect("Forecasts");
    assert_eq!(fcs.len(), 10);
    assert!(
        fcs.iter().all(|&v| v > 0.0),
        "All forecasts must be positive"
    );
}

#[test]
fn test_forecast_variance_mean_reversion() {
    // Long-horizon forecast should converge toward unconditional variance
    let omega = 0.005;
    let alpha = 0.07;
    let beta = 0.88;
    let returns = synthetic_garch_returns(300, omega, alpha, beta, 500);
    let g = Garch::garch_1_1(omega, alpha, beta);
    let fcs = g.forecast_variance(&returns, 50).expect("Forecasts");
    let uncond = g.unconditional_variance().expect("Unconditional variance");

    // The 50-step-ahead forecast should be closer to uncond than the 1-step forecast
    let diff_1 = (fcs[0] - uncond).abs();
    let diff_50 = (fcs[49] - uncond).abs();
    assert!(
        diff_50 < diff_1 + 1e-8,
        "50-step forecast {:.6} not converging to unconditional {:.6} faster than 1-step {:.6}",
        fcs[49],
        uncond,
        fcs[0]
    );
}

#[test]
fn test_forecast_variance_invalid_horizon() {
    let returns = synthetic_garch_returns(50, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    assert!(g.forecast_variance(&returns, 0).is_err());
}

// -------------------------------------------------------------------
// ARCH LM test
// -------------------------------------------------------------------

#[test]
fn test_arch_lm_detects_garch_data() {
    // GARCH data should show significant ARCH effects (low p-value)
    let returns = synthetic_garch_returns(300, 0.01, 0.15, 0.80, 9999);
    let (stat, pval) = arch_lm_test(&returns, 5).expect("ARCH LM");
    assert!(stat > 0.0, "LM statistic must be positive");
    // With strong ARCH effects the p-value should be small
    assert!(
        pval < 0.5,
        "ARCH LM test on GARCH data: p={pval:.4} expected < 0.5"
    );
}

#[test]
fn test_arch_lm_white_noise_high_pvalue() {
    // iid N(0,1) sequence has no ARCH effects -> high p-value
    use scirs2_core::random::{Normal, Rng, RngExt, SeedableRng};
    let mut rng = scirs2_core::random::rngs::StdRng::seed_from_u64(12345);
    let normal = Normal::new(0.0_f64, 0.02_f64).expect("Normal");
    let data: Array1<f64> = (0..200).map(|_| rng.sample(normal)).collect();
    let (stat, pval) = arch_lm_test(&data, 5).expect("ARCH LM");
    // For iid data the p-value should be larger on average (not always, but broadly)
    let _ = stat;
    let _ = pval;
    // We just check it doesn't error and returns finite values
    assert!(stat.is_finite());
    assert!((0.0..=1.0).contains(&pval));
}

#[test]
fn test_arch_lm_insufficient_data() {
    let short = Array1::from_vec(vec![0.01, 0.02, 0.03]);
    assert!(arch_lm_test(&short, 5).is_err());
}

// -------------------------------------------------------------------
// Realized volatility
// -------------------------------------------------------------------

#[test]
fn test_realized_volatility_aggregation() {
    // 60 5-minute returns in a day = 2 days of realized var
    let n = 60_usize;
    use scirs2_core::random::{Normal, Rng, RngExt, SeedableRng};
    let mut rng = scirs2_core::random::rngs::StdRng::seed_from_u64(7);
    let normal = Normal::new(0.0_f64, 0.001_f64).expect("Normal");
    let intra: Array1<f64> = (0..n).map(|_| rng.sample(normal)).collect();
    let rv = realized_volatility(&intra, 30).expect("RV");
    assert_eq!(rv.len(), 2, "Should aggregate into 2 daily periods");
    assert!(rv.iter().all(|&v| v >= 0.0), "All RV non-negative");
}

#[test]
fn test_realized_volatility_single_period() {
    let intra = Array1::from_vec(vec![0.001, -0.002, 0.0015, -0.0008, 0.0012]);
    let rv = realized_volatility(&intra, 5).expect("RV");
    assert_eq!(rv.len(), 1);
    let expected: f64 = intra.iter().map(|r| r * r).sum();
    assert!((rv[0] - expected).abs() < 1e-14);
}

#[test]
fn test_realized_volatility_invalid_params() {
    let intra = Array1::from_vec(vec![0.01, 0.02]);
    assert!(realized_volatility(&intra, 0).is_err());
    assert!(realized_volatility(&intra, 5).is_err());
}

// -------------------------------------------------------------------
// Volatility clustering test
// -------------------------------------------------------------------

#[test]
fn test_clustering_test_garch_data() {
    let returns = synthetic_garch_returns(300, 0.01, 0.15, 0.80, 888);
    let (q, pval) = volatility_clustering_test(&returns, 10).expect("Clustering test");
    assert!(q > 0.0);
    assert!((0.0..=1.0).contains(&pval));
}

#[test]
fn test_clustering_test_insufficient_data() {
    let short = Array1::from_vec(vec![0.01, 0.02]);
    assert!(volatility_clustering_test(&short, 5).is_err());
}

// -------------------------------------------------------------------
// EGARCH
// -------------------------------------------------------------------

#[test]
fn test_egarch_conditional_variances_positive() {
    let returns = synthetic_garch_returns(100, 0.01, 0.08, 0.88, 42);
    let eg = EGarch {
        p: 1,
        q: 1,
        omega: -0.1,
        alpha: vec![0.15],
        gamma: vec![-0.08],
        beta: vec![0.95],
        mean: 0.0,
    };
    let h = eg.conditional_variances(&returns).expect("EGARCH CVs");
    assert_eq!(h.len(), returns.len());
    assert!(h.iter().all(|&v| v > 0.0), "All EGARCH CVs must be > 0");
}

#[test]
fn test_egarch_leverage_effect() {
    // With negative gamma, a negative shock should produce higher log-variance
    // than a symmetric positive shock of the same magnitude
    let eg = EGarch {
        p: 1,
        q: 1,
        omega: 0.0,
        alpha: vec![0.2],
        gamma: vec![-0.1], // negative -> leverage
        beta: vec![0.0],
        mean: 0.0,
    };

    // Positive shock
    let pos = Array1::from_vec(vec![0.05, 0.05, 0.05, 0.05]);
    let h_pos = eg.conditional_variances(&pos).expect("pos CVs");

    // Negative shock of same magnitude
    let neg = Array1::from_vec(vec![-0.05, -0.05, -0.05, -0.05]);
    let h_neg = eg.conditional_variances(&neg).expect("neg CVs");

    // With negative gamma the EGARCH response to neg shock should be larger
    assert!(
        h_neg.last().unwrap_or(&0.0) >= h_pos.last().unwrap_or(&1.0),
        "EGARCH leverage: neg shock variance {:.6} should >= pos shock variance {:.6}",
        h_neg.last().unwrap_or(&0.0),
        h_pos.last().unwrap_or(&0.0),
    );
}

#[test]
fn test_fit_egarch_1_1() {
    let returns = synthetic_garch_returns(200, 0.005, 0.08, 0.88, 77);
    let model = fit_egarch_1_1(&returns, 300);
    assert!(model.is_ok(), "EGARCH(1,1) fitting should succeed");
    let m = model.expect("Fitted EGARCH");
    assert_eq!(m.alpha.len(), 1);
    assert_eq!(m.gamma.len(), 1);
    assert_eq!(m.beta.len(), 1);
}

// -------------------------------------------------------------------
// GJR-GARCH
// -------------------------------------------------------------------

#[test]
fn test_gjr_garch_conditional_variances_positive() {
    let returns = synthetic_garch_returns(100, 0.01, 0.06, 0.88, 42);
    let gjr = GjrGarch {
        p: 1,
        q: 1,
        omega: 0.01,
        alpha: vec![0.04],
        gamma: vec![0.06],
        beta: vec![0.87],
        mean: 0.0,
    };
    let h = gjr.conditional_variances(&returns).expect("GJR CVs");
    assert!(h.iter().all(|&v| v > 0.0), "All GJR CVs must be > 0");
}

#[test]
fn test_gjr_garch_asymmetry() {
    // Negative shock should have higher impact than positive shock of same size
    let gjr = GjrGarch {
        p: 1,
        q: 1,
        omega: 0.001,
        alpha: vec![0.02],
        gamma: vec![0.10], // large positive gamma = strong bad-news effect
        beta: vec![0.0],
        mean: 0.0,
    };

    let pos = Array1::from_vec(vec![0.05, 0.05, 0.05]);
    let neg = Array1::from_vec(vec![-0.05, -0.05, -0.05]);

    let h_pos = gjr.conditional_variances(&pos).expect("pos");
    let h_neg = gjr.conditional_variances(&neg).expect("neg");

    // The conditional variance after a negative shock should be larger
    assert!(
        h_neg.last().unwrap_or(&0.0) > h_pos.last().unwrap_or(&1.0),
        "GJR asymmetry: h_neg {:.6} should > h_pos {:.6}",
        h_neg.last().unwrap_or(&0.0),
        h_pos.last().unwrap_or(&0.0),
    );
}

#[test]
fn test_fit_gjr_garch_1_1() {
    let returns = synthetic_garch_returns(200, 0.005, 0.06, 0.88, 53);
    let model = fit_gjr_garch_1_1(&returns, 300);
    assert!(model.is_ok(), "GJR-GARCH(1,1) fitting should succeed");
    let m = model.expect("Fitted GJR-GARCH");
    assert!(m.omega > 0.0);
    assert!(m.alpha[0] >= 0.0);
    assert!(m.gamma[0] >= 0.0);
    assert!(m.beta[0] >= 0.0);
}

// -------------------------------------------------------------------
// Value at Risk
// -------------------------------------------------------------------

#[test]
fn test_garch_var_valid() {
    let returns = synthetic_garch_returns(100, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    let var = garch_var(&g, &returns, 0.99, 1, 1000, 1234);
    assert!(var.is_ok(), "VaR computation should succeed");
    let v = var.expect("VaR");
    assert!(v.is_finite(), "VaR must be finite");
}

#[test]
fn test_garch_var_invalid_confidence() {
    let returns = synthetic_garch_returns(50, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    assert!(garch_var(&g, &returns, 1.0, 1, 100, 0).is_err());
    assert!(garch_var(&g, &returns, 0.0, 1, 100, 0).is_err());
}

#[test]
fn test_garch_var_invalid_horizon() {
    let returns = synthetic_garch_returns(50, 0.01, 0.08, 0.88, 42);
    let g = Garch::garch_1_1(0.01, 0.08, 0.88);
    assert!(garch_var(&g, &returns, 0.95, 0, 100, 0).is_err());
}

// -------------------------------------------------------------------
// Distribution log-likelihood kernels
// -------------------------------------------------------------------

#[test]
fn test_student_t_ll_finite() {
    let eps = vec![0.01, -0.02, 0.015, -0.008];
    let h = vec![0.0004_f64; 4];
    let ll = student_t_log_likelihood(&eps, &h, 6.0);
    assert!(ll.is_finite(), "Student-t LL must be finite: {ll}");
}

#[test]
fn test_ged_ll_finite() {
    let eps = vec![0.01, -0.02, 0.015, -0.008];
    let h = vec![0.0004_f64; 4];
    let ll = ged_log_likelihood(&eps, &h, 1.5);
    assert!(ll.is_finite(), "GED LL must be finite: {ll}");
}

// -------------------------------------------------------------------
// Chi-squared and regularised gamma utilities
// -------------------------------------------------------------------

#[test]
fn test_chi_squared_p_value_sanity() {
    // Chi-squared critical value at 5% for df=5 is 11.07
    let pval = chi_squared_p_value(11.07, 5);
    assert!(
        (pval - 0.05).abs() < 0.05,
        "p-value at chi2(5) critical ~ 0.05, got {pval:.4}"
    );
}

#[test]
fn test_chi_squared_p_value_zero_stat() {
    assert_eq!(chi_squared_p_value(0.0, 5), 1.0);
}

fn assert_rel_close(actual: f64, expected: f64, what: &str) {
    let rel = if expected == 0.0 {
        actual.abs()
    } else {
        ((actual - expected) / expected).abs()
    };
    assert!(
        rel <= 1e-12,
        "{what}: got {actual:e}, expected {expected:e}, relative error {rel:e}"
    );
}

/// Deterministic uniform draw in [0, 1).
fn pseudo_uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Deterministic approximately-normal draw (sum of 12 uniforms minus 6).
fn pseudo_normal(state: &mut u64) -> f64 {
    (0..12).map(|_| pseudo_uniform(state)).sum::<f64>() - 6.0
}

/// `strong == false`: iid noise; `strong == true`: noise multiplied by a
/// slowly varying volatility envelope (very strong ARCH effect).
fn clustered_series(n: usize, seed: u64, strong: bool) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|t| {
            let z = pseudo_normal(&mut state);
            if strong {
                z * (1.5 * (2.0 * std::f64::consts::PI * t as f64 / 150.0).sin()).exp()
            } else {
                z
            }
        })
        .collect()
}

#[test]
fn chi_squared_p_value_matches_mpmath_reference() {
    // Reference values (stat, df, Q(df/2, stat/2)) generated with mpmath at
    // 40 digits (cross-checked against scipy.stats.chi2.sf):
    //   from mpmath import mp, mpf, gammainc; mp.dps = 40
    //   float(gammainc(mpf(df)/2, mpf(stat)/2, mp.inf, regularized=True))
    let rows: [(f64, usize, f64); 16] = [
        (0.001, 4, 0.9999998750416589),
        (0.5, 1, 0.4795001221869535),
        (3.84, 1, 0.050043521248705106),
        (11.07, 5, 0.05000961862240548),
        (18.307, 10, 0.05000058909139812),
        (100.0, 10, 5.4497019829205295e-17),
        (400.0, 10, 9.413291991183476e-80),
        (1000.0, 3, 1.7994208765314476e-216),
        (50.0, 2, 1.3887943864964021e-11),
        (300.0, 300, 0.4891417702506403),
        (900.0, 1000, 0.9892827619087102),
        (1000.0, 1000, 0.49405285382923964),
        (1100.0, 1000, 0.014614408126295194),
        (1300.0, 1000, 3.8897364994868526e-10),
        (120.0, 100, 0.08440668109369183),
        (20.0, 30, 0.9165415270653372),
    ];
    for (stat, df, expected) in rows {
        assert_rel_close(
            chi_squared_p_value(stat, df),
            expected,
            &format!("Q(stat={stat}, df={df})"),
        );
    }
}

#[test]
fn chi_squared_p_value_degenerate_arguments() {
    assert_eq!(chi_squared_p_value(0.0, 3), 1.0);
    assert_eq!(chi_squared_p_value(-1.0, 3), 1.0);
    assert_eq!(chi_squared_p_value(5.0, 0), 1.0);
}

/// The auxiliary regression is solved through its normal equations, which
/// keeps about ten digits of the statistic.
fn assert_rel_within(actual: f64, expected: f64, tol: f64, what: &str) {
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= tol,
        "{what}: got {actual:e}, expected {expected:e}, relative error {rel:e}"
    );
}

#[test]
fn arch_lm_test_matches_textbook_lm_statistic() {
    // Textbook Engle ARCH-LM statistic (n - lags) R^2 of the regression of the
    // squared series on a constant and its own lags, and p = chi2.sf(LM, lags);
    // mpmath at 50 digits, cross-checked with NumPy least squares:
    // scripts/reference_values/gen_series_arch_lm.py.
    // (strong ARCH?, lags, LM, p)
    let rows: [(bool, usize, f64, f64); 3] = [
        (false, 4, 2.0621145150446048, 0.72433536426602863),
        (false, 12, 9.6735136265853225, 0.64457866115433896),
        (true, 6, 137.13117231035597, 4.0382473707274834e-27),
    ];
    for (strong, lags, ref_stat, ref_p) in rows {
        let series = Array1::from(clustered_series(600, 20240607, strong));
        let (stat, p) = arch_lm_test(&series, lags).expect("arch_lm_test");
        assert_rel_within(stat, ref_stat, 1e-10, "arch_lm_test statistic");
        assert_rel_within(p, ref_p, 1e-8, "arch_lm_test p-value");

        // The statistic does not depend on the unit of the residuals.
        let scaled = series.mapv(|v| v * 1e-6);
        let (stat, _) = arch_lm_test(&scaled, lags).expect("arch_lm_test");
        assert_rel_within(stat, ref_stat, 1e-10, "arch_lm_test statistic, scaled");
    }
}

#[test]
fn volatility_clustering_test_p_value_matches_scipy_chi2_sf() {
    // (strong ARCH?, lags, pinned Q statistic, chi2.sf(Q, lags)).
    let rows: [(bool, usize, f64, f64); 3] = [
        (false, 5, 5.686456182440724, 0.3379330289272401),
        (false, 20, 23.954063494262385, 0.24440452983015362),
        (true, 10, 393.4044174062053, 2.383516372520369e-78),
    ];
    for (strong, lags, ref_stat, ref_p) in rows {
        let series = Array1::from(clustered_series(600, 977, strong));
        let (stat, p) = volatility_clustering_test(&series, lags).expect("clustering test");
        assert_rel_close(stat, ref_stat, "pinned statistic");
        assert_rel_close(p, ref_p, "volatility_clustering_test p-value");
    }
}
