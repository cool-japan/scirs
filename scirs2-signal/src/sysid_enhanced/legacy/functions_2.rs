//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use crate::error::{SignalError, SignalResult};
use crate::lti::{StateSpace, TransferFunction};
use scirs2_core::ndarray::{Array1, Array2, Axis};
use scirs2_core::numeric::erf::norm_sf;
use scirs2_core::numeric::Complex64;
use scirs2_core::random::prelude::*;
use scirs2_linalg::eig;

use super::functions::{
    identify_armax, identify_arx, identify_bj, identify_narx, identify_oe, identify_state_space,
};
use super::functions_3::{simulate_state_space, transfer_function_to_state_space};
use super::types::{
    EnhancedSysIdConfig, ModelStructure, NonlinearFunction, ResidualAnalysis, SystemModel,
};

/// Cross-validate model performance
#[allow(dead_code)]
pub(super) fn cross_validate_model(
    _model: &SystemModel,
    input: &Array1<f64>,
    output: &Array1<f64>,
    k_folds: usize,
    config: &EnhancedSysIdConfig,
) -> SignalResult<f64> {
    let n = output.len();
    let fold_size = n / k_folds;
    let mut cv_scores = Vec::with_capacity(k_folds);
    for fold in 0..k_folds {
        let test_start = fold * fold_size;
        let test_end = if fold == k_folds - 1 {
            n
        } else {
            (fold + 1) * fold_size
        };
        let mut train_input = Vec::new();
        let mut train_output = Vec::new();
        for i in 0..n {
            if i < test_start || i >= test_end {
                train_input.push(input[i]);
                train_output.push(output[i]);
            }
        }
        let train_input_arr = Array1::from_vec(train_input);
        let train_output_arr = Array1::from_vec(train_output);
        let cv_model = match config.model_structure {
            ModelStructure::ARX => identify_arx(&train_input_arr, &train_output_arr, config)?,
            ModelStructure::ARMAX => identify_armax(&train_input_arr, &train_output_arr, config)?,
            ModelStructure::OE => identify_oe(&train_input_arr, &train_output_arr, config)?,
            ModelStructure::BJ => identify_bj(&train_input_arr, &train_output_arr, config)?,
            ModelStructure::StateSpace => {
                identify_state_space(&train_input_arr, &train_output_arr, config)?
            }
            ModelStructure::NARX => identify_narx(&train_input_arr, &train_output_arr, config)?,
        };
        let test_input = input
            .slice(scirs2_core::ndarray::s![test_start..test_end])
            .to_owned();
        let test_output = output
            .slice(scirs2_core::ndarray::s![test_start..test_end])
            .to_owned();
        let y_pred = simulate_model(&cv_model.0, &test_input)?;
        let y_mean = test_output.mean().expect("Operation failed");
        let ss_tot = test_output
            .iter()
            .map(|&y| (y - y_mean).powi(2))
            .sum::<f64>();
        let ss_res = test_output
            .iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_pred)| (y - y_pred).powi(2))
            .sum::<f64>();
        let score = 100.0 * (1.0 - ss_res / ss_tot).max(0.0);
        cv_scores.push(score);
    }
    Ok(cv_scores.iter().sum::<f64>() / k_folds as f64)
}
/// Enhanced residual analysis with statistical tests
#[allow(dead_code)]
pub(super) fn enhanced_residual_analysis(
    residuals: &Array1<f64>,
    input: &Array1<f64>,
) -> SignalResult<ResidualAnalysis> {
    let max_lag = 20.min(residuals.len() / 4);
    let mut autocorrelation = Array1::zeros(max_lag);
    let r_mean = residuals.mean().expect("Operation failed");
    let r_var =
        residuals.iter().map(|&r| (r - r_mean).powi(2)).sum::<f64>() / residuals.len() as f64;
    // r_k = c_k / c_0 with c_k = (1 / n) sum (x_t - m)(x_{t-k} - m): the sample
    // size divides every lag, as the Ljung-Box statistic assumes.
    let n_residuals = residuals.len();
    for lag in 0..max_lag {
        let mut sum = 0.0;
        for i in lag..n_residuals {
            sum += (residuals[i] - r_mean) * (residuals[i - lag] - r_mean);
        }
        autocorrelation[lag] = if r_var > 0.0 {
            sum / (n_residuals as f64 * r_var)
        } else {
            0.0
        };
    }
    let mut cross_correlation = Array1::zeros(max_lag);
    let i_mean = input.mean().expect("Operation failed");
    let i_var = input.iter().map(|&i| (i - i_mean).powi(2)).sum::<f64>() / input.len() as f64;
    for lag in 0..max_lag {
        let mut sum = 0.0;
        let mut count = 0;
        for i in lag..residuals.len().min(input.len()) {
            sum += (residuals[i] - r_mean) * (input[i - lag] - i_mean);
            count += 1;
        }
        cross_correlation[lag] = if count > 0 {
            sum / (count as f64 * (r_var * i_var).sqrt())
        } else {
            0.0
        };
    }
    let whiteness_pvalue = ljung_box_test(&autocorrelation, n_residuals);
    let independence_pvalue = cross_correlation_test(&cross_correlation);
    let normality_pvalue = jarque_bera_test(residuals);
    Ok(ResidualAnalysis {
        autocorrelation,
        cross_correlation,
        whiteness_pvalue,
        independence_pvalue,
        normality_pvalue,
    })
}
/// Ljung-Box test for whiteness
///
/// `autocorr[k]` is the lag-`k` sample autocorrelation of a series of
/// `n_samples` observations. Lags `1 .. min(autocorr.len(), 10) - 1` enter
/// `Q = n (n + 2) sum r_k^2 / (n - k)`, which is compared with the chi-square
/// distribution with as many degrees of freedom as there are lags. Without a
/// usable lag (fewer than two autocorrelations, or a series no longer than the
/// largest lag) the p-value is 1.
#[allow(dead_code)]
fn ljung_box_test(autocorr: &Array1<f64>, n_samples: usize) -> f64 {
    let h = autocorr.len().min(10);
    if h < 2 || n_samples < h {
        return 1.0;
    }
    let n = n_samples as f64;
    let mut lb_stat = 0.0;
    for k in 1..h {
        let rho_k = autocorr[k];
        lb_stat += rho_k * rho_k / (n - k as f64);
    }
    lb_stat *= n * (n + 2.0);
    chi_square_pvalue(lb_stat, h - 1)
}
/// Cross-correlation independence test
#[allow(dead_code)]
fn cross_correlation_test(crosscorr: &Array1<f64>) -> f64 {
    let max_corr = crosscorr.iter().map(|&x: &f64| x.abs()).fold(0.0, f64::max);
    let n = crosscorr.len() as f64;
    let test_stat = max_corr * n.sqrt();
    2.0 * norm_sf(test_stat)
}
/// Jarque-Bera test for normality
#[allow(dead_code)]
pub fn jarque_bera_test(data: &Array1<f64>) -> f64 {
    let n = data.len() as f64;
    let mean = data.mean().expect("Operation failed");
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &x in data.iter() {
        let diff = x - mean;
        let diff2 = diff * diff;
        m2 += diff2;
        m3 += diff2 * diff;
        m4 += diff2 * diff2;
    }
    m2 /= n;
    m3 /= n;
    m4 /= n;
    let skewness = m3 / m2.powf(1.5);
    let kurtosis = m4 / (m2 * m2) - 3.0;
    let jb_stat = n / 6.0 * (skewness * skewness + kurtosis * kurtosis / 4.0);
    chi_square_pvalue(jb_stat, 2)
}
/// Exact chi-square upper-tail p-value (`x < 0` and `df == 0` give 1)
#[allow(dead_code)]
fn chi_square_pvalue(x: f64, df: usize) -> f64 {
    if x < 0.0 || df == 0 {
        return 1.0;
    }
    scirs2_core::numeric::gammainc::chi2_sf(x, df as f64)
}
/// Compute stability margin for different model types
#[allow(dead_code)]
pub(super) fn compute_stability_margin(model: &SystemModel) -> SignalResult<f64> {
    match model {
        SystemModel::ARX { a, .. } => {
            let roots = compute_polynomial_roots(a)?;
            let min_margin = roots
                .iter()
                .map(|r| r.norm())
                .fold(f64::NEG_INFINITY, f64::max);
            // Stability margin is 1 - max_eigenvalue_magnitude
            Ok((1.0 - min_margin).max(0.0))
        }
        SystemModel::StateSpace(ss) => {
            // Build the state matrix as Array2 from the Vec<f64>
            let n = ss.n_states;
            if n == 0 {
                return Ok(1.0);
            }
            let a_mat = Array2::from_shape_vec((n, n), ss.a.clone())
                .map_err(|e| SignalError::ComputationError(format!("Matrix shape error: {}", e)))?;
            let (eigenvalues, _) = eig(&a_mat.view(), None).map_err(|e| {
                SignalError::ComputationError(format!("Eigenvalue computation failed: {}", e))
            })?;
            let max_magnitude = eigenvalues
                .iter()
                .map(|&lambda| (lambda.re * lambda.re + lambda.im * lambda.im).sqrt())
                .fold(f64::NEG_INFINITY, f64::max);
            Ok((1.0 - max_magnitude).max(0.0))
        }
        _ => Ok(0.5),
    }
}
/// Compute polynomial roots (simplified for stability analysis)
#[allow(dead_code)]
fn compute_polynomial_roots(coeffs: &Array1<f64>) -> SignalResult<Vec<Complex64>> {
    let n = coeffs.len() - 1;
    if n == 0 {
        return Ok(vec![]);
    }
    let mut companion = Array2::zeros((n, n));
    let leading_coeff = coeffs[0];
    for i in 0..n {
        companion[[0, i]] = -coeffs[i + 1] / leading_coeff;
    }
    for i in 1..n {
        companion[[i, i - 1]] = 1.0;
    }
    match eig(&companion.view(), None) {
        Ok((eigenvals, _)) => Ok(eigenvals
            .iter()
            .map(|&c| Complex64::new(c.re, c.im))
            .collect()),
        Err(_) => {
            let sum_abs_coeffs: f64 = coeffs.iter().skip(1).map(|&c: &f64| c.abs()).sum();
            let leading_abs = coeffs[0].abs();
            if sum_abs_coeffs < leading_abs {
                Ok(vec![Complex64::new(0.5, 0.0)])
            } else {
                Ok(vec![Complex64::new(1.1, 0.0)])
            }
        }
    }
}
/// Simulate model response
#[allow(dead_code)]
pub(super) fn simulate_model(
    model: &SystemModel,
    input: &Array1<f64>,
) -> SignalResult<Array1<f64>> {
    match model {
        SystemModel::ARX { a, b, delay } => {
            let n = input.len();
            let mut output = Array1::zeros(n);
            for t in (*delay + b.len()).max(a.len())..n {
                for i in 0..a.len() {
                    output[t] -= a[i] * output[t - i - 1];
                }
                for i in 0..b.len() {
                    if t >= *delay + i {
                        output[t] += b[i] * input[t - delay - i];
                    }
                }
            }
            Ok(output)
        }
        SystemModel::ARMAX { a, b, c, delay } => {
            let n = input.len();
            let mut output = Array1::zeros(n);
            let mut noise = Array1::zeros(n);
            let mut rng = scirs2_core::random::rng();
            for i in 0..n {
                noise[i] = rng.random_range(-1.0..1.0) * 0.1;
            }
            for t in (*delay + b.len().max(c.len())).max(a.len())..n {
                for i in 0..a.len() {
                    output[t] -= a[i] * output[t - i - 1];
                }
                for i in 0..b.len() {
                    if t >= *delay + i {
                        output[t] += b[i] * input[t - delay - i];
                    }
                }
                for i in 0..c.len() {
                    if t >= i {
                        output[t] += c[i] * noise[t - i];
                    }
                }
            }
            Ok(output)
        }
        SystemModel::OE { b, f, delay } => {
            let n = input.len();
            let mut output = Array1::zeros(n);
            let mut filtered_input = Array1::zeros(n);
            for t in (*delay + b.len()).max(f.len())..n {
                for i in 0..b.len() {
                    if t >= *delay + i {
                        filtered_input[t] += b[i] * input[t - delay - i];
                    }
                }
                for i in 0..f.len() {
                    if i > 0 && t >= i {
                        filtered_input[t] -= f[i] * filtered_input[t - i];
                    }
                }
                output[t] = filtered_input[t];
            }
            Ok(output)
        }
        SystemModel::BJ { b, c, d, f, delay } => {
            let n = input.len();
            let mut output = Array1::<f64>::zeros(n);
            let mut filtered_input = Array1::<f64>::zeros(n);
            let mut noise = Array1::<f64>::zeros(n);
            let mut filtered_noise = Array1::<f64>::zeros(n);
            let mut rng = scirs2_core::random::rng();
            for i in 0..n {
                noise[i] = rng.random_range(-1.0..1.0) * 0.1;
            }
            for t in (*delay + b.len()).max(f.len()).max(c.len()).max(d.len())..n {
                for i in 0..b.len() {
                    if t >= *delay + i {
                        filtered_input[t] += b[i] * input[t - delay - i];
                    }
                }
                for i in 1..f.len() {
                    if t >= i {
                        filtered_input[t] -= f[i] * filtered_input[t - i];
                    }
                }
                for i in 0..c.len() {
                    if t >= i {
                        filtered_noise[t] += c[i] * noise[t - i];
                    }
                }
                for i in 1..d.len() {
                    if t >= i {
                        filtered_noise[t] -= d[i] * filtered_noise[t - i];
                    }
                }
                output[t] = filtered_input[t] + filtered_noise[t];
            }
            Ok(output)
        }
        SystemModel::HammersteinWiener {
            linear,
            input_nonlinearity,
            output_nonlinearity,
        } => {
            let n = input.len();
            let mut nonlinear_input = Array1::zeros(n);
            for i in 0..n {
                nonlinear_input[i] = apply_nonlinear_function(input[i], input_nonlinearity)?;
            }
            let linear_output = simulate_model(linear, &nonlinear_input)?;
            let mut output = Array1::zeros(n);
            for i in 0..n {
                output[i] = apply_nonlinear_function(linear_output[i], output_nonlinearity)?;
            }
            Ok(output)
        }
        SystemModel::TransferFunction(tf) => {
            let ss = transfer_function_to_state_space(tf)?;
            simulate_state_space(&ss, input)
        }
        SystemModel::StateSpace(ss) => simulate_state_space(ss, input),
    }
}
/// Apply nonlinear function
#[allow(dead_code)]
fn apply_nonlinear_function(input: f64, func: &NonlinearFunction) -> SignalResult<f64> {
    match func {
        NonlinearFunction::Polynomial(coeffs) => {
            let mut result = 0.0;
            for (i, &coeff) in coeffs.iter().enumerate() {
                result += coeff * input.powi(i as i32);
            }
            Ok(result)
        }
        NonlinearFunction::PiecewiseLinear {
            breakpoints,
            slopes,
        } => {
            if breakpoints.len() != slopes.len() + 1 {
                return Err(SignalError::ValueError(
                    "Breakpoints and slopes length mismatch".to_string(),
                ));
            }
            for i in 0..breakpoints.len() - 1 {
                if input >= breakpoints[i] && input < breakpoints[i + 1] {
                    let x0 = breakpoints[i];
                    let y0 = if i == 0 {
                        0.0
                    } else {
                        let mut y = 0.0;
                        for j in 0..i {
                            y += slopes[j] * (breakpoints[j + 1] - breakpoints[j]);
                        }
                        y
                    };
                    return Ok(y0 + slopes[i] * (input - x0));
                }
            }
            if input < breakpoints[0] {
                Ok(slopes[0] * (input - breakpoints[0]))
            } else {
                let last_idx = slopes.len() - 1;
                let last_break = breakpoints[last_idx];
                Ok(slopes[last_idx] * (input - last_break))
            }
        }
        NonlinearFunction::Sigmoid { scale, offset } => {
            Ok(1.0 / (1.0 + (-scale * (input - offset)).exp()))
        }
        NonlinearFunction::DeadZone { threshold } => {
            if input.abs() <= *threshold {
                Ok(0.0)
            } else if input > *threshold {
                Ok(input - threshold)
            } else {
                Ok(input + threshold)
            }
        }
        NonlinearFunction::Saturation { lower, upper } => Ok(input.max(*lower).min(*upper)),
        NonlinearFunction::Custom(name) => match name.as_str() {
            "tanh" => Ok(input.tanh()),
            "relu" => Ok(input.max(0.0)),
            "leaky_relu" => Ok(if input > 0.0 { input } else { 0.01 * input }),
            "identity" => Ok(input),
            _ => Err(SignalError::NotImplemented(format!(
                "Custom function '{}' not implemented",
                name
            ))),
        },
    }
}

#[cfg(test)]
mod chi_square_tests {
    use super::*;

    // References generated with Python (mpmath 1.3.0), mp.dps = 40:
    //   sf = lambda x, df: gammainc(mpf(df)/2, mpf(x)/2, mp.inf, regularized=True)  # == chi2.sf
    //   JB: series(n, mult) = [((i*7919 + i*i*104729*mult) % 10007)/10007.0 - 0.5 for i in range(n)]
    //       stat = n/6*(sk^2 + ku^2/4) with divisor-n central moments, p = sf(stat, 2)
    fn assert_rel_close(actual: f64, expected: f64, what: &str) {
        let rel = ((actual - expected) / expected).abs();
        assert!(
            rel <= 1e-12,
            "{what}: actual {actual:e}, expected {expected:e}, rel err {rel:e}"
        );
    }

    #[test]
    fn legacy_chi_square_pvalue_matches_mpmath() {
        // (x, df, expected = chi2.sf(x, df))
        let cases: [(f64, usize, f64); 8] = [
            (64.0, 1, 1.2441921148543568247e-15),
            (3.0, 2, 0.22313016014842982893),
            (5.0, 5, 0.41588018699550792028),
            (100.0, 5, 5.2851483609432400564e-20),
            (20.0, 20, 0.45792971447185220831),
            (150.0, 20, 6.2856816739333810015e-22),
            (300.0, 300, 0.48914177025064031513),
            (900.0, 300, 3.0852110460656567693e-61),
        ];
        for (x, df, expected) in cases {
            assert_rel_close(
                chi_square_pvalue(x, df),
                expected,
                &format!("legacy chi_square_pvalue({x}, {df})"),
            );
        }
    }

    #[test]
    fn legacy_residual_whiteness_matches_textbook_ljung_box() {
        // Textbook Ljung-Box statistic of series(n, mult) (see the JB formula above
        // for the series), mpmath at 40 digits, cross-checked with NumPy:
        //   rho_k = sum_{t=k}^{n-1} (x_t - m)(x_{t-k} - m) / sum_t (x_t - m)^2
        //   max_lag = min(20, n / 4), lags k = 1 .. min(max_lag, 10) - 1 (df lags)
        //   Q = n (n + 2) sum_k rho_k^2 / (n - k),  p = chi2.sf(Q, df)
        // (mult, n, p, rho_1)
        let cases: [(u64, usize, f64, f64); 4] = [
            (1, 100, 0.43417405352011273, -0.029739466499584857),
            (3, 150, 0.65733917465808281, 0.022478721178077663),
            (1, 36, 0.6194382836127213, 0.08767953645653226),
            (3, 1200, 0.10204764466086137, 0.016249018961972848),
        ];
        for (mult, n, expected_p, expected_rho1) in cases {
            let residuals =
                Array1::from_iter((0..n as u64).map(|i| {
                    ((i * 7919 + i * i * 104_729 * mult) % 10_007) as f64 / 10_007.0 - 0.5
                }));
            let input = Array1::from_iter((0..n).map(|i| (i as f64 * 0.37).sin()));
            let analysis = enhanced_residual_analysis(&residuals, &input)
                .expect("residual analysis of a finite series");
            let rel = ((analysis.whiteness_pvalue - expected_p) / expected_p).abs();
            assert!(
                rel <= 1e-11,
                "legacy whiteness mult={mult} n={n}: actual {:e}, expected {expected_p:e}",
                analysis.whiteness_pvalue
            );
            assert_rel_close(analysis.autocorrelation[0], 1.0, "legacy acf[0]");
            assert_rel_close(analysis.autocorrelation[1], expected_rho1, "legacy acf[1]");
        }
    }

    #[test]
    fn legacy_jarque_bera_test_matches_mpmath() {
        for (mult, expected) in [
            (1u64, 0.00077215991413059019826), // stat 14.332637773468742
            (3u64, 0.0018523545960018674051),  // stat 12.582595389123677
        ] {
            let data =
                Array1::from_iter((0..200u64).map(|i| {
                    ((i * 7919 + i * i * 104_729 * mult) % 10_007) as f64 / 10_007.0 - 0.5
                }));
            assert_rel_close(
                jarque_bera_test(&data),
                expected,
                &format!("legacy JB {mult}"),
            );
        }
    }
}
