//! Statistical tests and validation functions for system identification
//!
//! This module provides comprehensive statistical analysis tools for validating
//! system identification results, including residual analysis, normality tests,
//! and model diagnostics.

use super::types::*;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::ArrayStatCompat;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::erf::norm_sf;
use scirs2_core::numeric::gammainc::chi2_sf;
use scirs2_core::numeric::Complex64;
use scirs2_linalg::eig as linalg_eig;

/// Jarque-Bera test for normality of residuals
///
/// Tests the null hypothesis that the data comes from a normal distribution
/// by examining skewness and kurtosis of the sample.
///
/// # Arguments
///
/// * `data` - Data array to test for normality
///
/// # Returns
///
/// * P-value for the normality test (higher values indicate more normal data)
///
/// # Examples
///
/// ```rust
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::sysid_enhanced::statistics::jarque_bera_test;
///
/// // Test normally distributed data
/// let normal_data = Array1::from_vec(vec![0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1]);
/// let p_value = jarque_bera_test(&normal_data);
/// println!("Normality p-value: {:.4}", p_value);
/// ```
pub fn jarque_bera_test(data: &Array1<f64>) -> f64 {
    let n = data.len() as f64;
    let mean = data.mean_or(0.0);

    // Compute central moments
    let mut m2 = 0.0; // Second moment (variance)
    let mut m3 = 0.0; // Third moment (for skewness)
    let mut m4 = 0.0; // Fourth moment (for kurtosis)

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

    // Avoid division by zero
    if m2 < 1e-15 {
        return 1.0; // Perfect normality for constant data
    }

    // Compute skewness and excess kurtosis
    let skewness = m3 / m2.powf(1.5);
    let excess_kurtosis = m4 / (m2 * m2) - 3.0;

    // Jarque-Bera test statistic
    let jb_statistic = n / 6.0 * (skewness * skewness + excess_kurtosis * excess_kurtosis / 4.0);

    // Convert to p-value using chi-square distribution with 2 degrees of freedom
    chi_square_pvalue(jb_statistic, 2)
}

/// Ljung-Box test for autocorrelation in residuals
///
/// Tests the null hypothesis that residuals are independently distributed
/// (no autocorrelation) using a portmanteau test.
///
/// # Arguments
///
/// * `residuals` - Array of residual values
/// * `h` - Number of lags to test
///
/// # Returns
///
/// * P-value for independence test (higher values indicate independence)
pub fn ljung_box_test(residuals: &Array1<f64>, h: usize) -> f64 {
    let n = residuals.len();
    if n < h + 1 || h == 0 {
        return 1.0;
    }

    // Compute sample autocorrelations
    let mean = residuals.mean_or(0.0);
    let variance = residuals.var(0.0);

    if variance < 1e-15 {
        return 1.0; // No variance means perfect autocorrelation structure
    }

    // Sample autocorrelations r_k = c_k / c_0 with the lag-k autocovariance
    // c_k = (1 / n) sum (x_t - m)(x_{t+k} - m): the divisor is the sample size
    // for every lag, as the statistic below assumes.
    let mut autocorrelations = Vec::with_capacity(h);

    for lag in 1..=h {
        let mut numerator = 0.0;

        for i in 0..(n - lag) {
            numerator += (residuals[i] - mean) * (residuals[i + lag] - mean);
        }

        let autocorr = numerator / (n as f64 * variance);
        autocorrelations.push(autocorr);
    }

    // Ljung-Box statistic
    let mut lb_statistic = 0.0;
    for (k, &rho_k) in autocorrelations.iter().enumerate() {
        let k_plus_1 = (k + 1) as f64;
        lb_statistic += rho_k * rho_k / (n as f64 - k_plus_1);
    }
    lb_statistic *= n as f64 * (n as f64 + 2.0);

    // Convert to p-value using chi-square approximation
    chi_square_pvalue(lb_statistic, h)
}

/// Cross-correlation test between residuals and input
///
/// Tests whether residuals are correlated with the input signal,
/// which would indicate model inadequacy.
///
/// # Arguments
///
/// * `residuals` - Array of residual values
/// * `input` - Array of input values
/// * `max_lag` - Maximum lag to test
///
/// # Returns
///
/// * P-value for independence test
pub fn cross_correlation_test(residuals: &Array1<f64>, input: &Array1<f64>, max_lag: usize) -> f64 {
    let n = residuals.len().min(input.len());
    if n < max_lag + 1 || max_lag == 0 {
        return 1.0;
    }

    let residuals_mean = residuals.mean_or(0.0);
    let input_mean = input.mean_or(0.0);
    let residuals_var = residuals.var(0.0);
    let input_var = input.var(0.0);

    if residuals_var < 1e-15 || input_var < 1e-15 {
        return 1.0;
    }

    let mut max_cross_corr: f64 = 0.0;

    // Compute cross-correlations at different lags
    for lag in 0..=max_lag {
        let mut numerator = 0.0;
        let count = n - lag;

        for i in 0..count {
            numerator += (residuals[i] - residuals_mean) * (input[i + lag] - input_mean);
        }

        let cross_corr = numerator / (count as f64 * (residuals_var * input_var).sqrt());
        max_cross_corr = max_cross_corr.max(cross_corr.abs());
    }

    // Approximate test using normal distribution
    let test_statistic = max_cross_corr * (n as f64).sqrt();

    // Two-sided test
    2.0 * norm_sf(test_statistic)
}

/// Comprehensive residual analysis
///
/// Performs multiple statistical tests on model residuals to assess
/// model adequacy and identify potential issues.
///
/// # Arguments
///
/// * `residuals` - Array of residual values from model validation
/// * `input` - Input data used for model identification
/// * `max_lag` - Maximum lag for autocorrelation tests
///
/// # Returns
///
/// * Complete residual analysis results
pub fn analyze_residuals(
    residuals: &Array1<f64>,
    input: &Array1<f64>,
    max_lag: usize,
) -> SignalResult<ResidualAnalysis> {
    // Compute autocorrelation function
    let autocorrelation = compute_autocorrelation(residuals, max_lag);

    // Compute cross-correlation with input
    let cross_correlation = compute_cross_correlation(residuals, input, max_lag);

    // Statistical tests
    let whiteness_pvalue = ljung_box_test(residuals, max_lag);
    let independence_pvalue = cross_correlation_test(residuals, input, max_lag);
    let normality_pvalue = jarque_bera_test(residuals);

    Ok(ResidualAnalysis {
        autocorrelation,
        cross_correlation,
        whiteness_pvalue,
        independence_pvalue,
        normality_pvalue,
    })
}

/// Compute autocorrelation function
fn compute_autocorrelation(data: &Array1<f64>, max_lag: usize) -> Array1<f64> {
    let n = data.len();
    let mean = data.mean_or(0.0);
    let variance = data.var(0.0);

    let mut autocorr = Array1::zeros(max_lag + 1);

    if variance < 1e-15 {
        autocorr[0] = 1.0;
        return autocorr;
    }

    // r_k = c_k / c_0 with c_k = (1 / n) sum (x_t - m)(x_{t+k} - m): the sample
    // size divides every lag (the estimator the Ljung-Box statistic is built on,
    // and the one that keeps the sequence positive semi-definite).
    for lag in 0..=max_lag.min(n - 1) {
        let mut sum = 0.0;

        for i in 0..(n - lag) {
            sum += (data[i] - mean) * (data[i + lag] - mean);
        }

        autocorr[lag] = sum / (n as f64 * variance);
    }

    autocorr
}

/// Compute cross-correlation function
fn compute_cross_correlation(
    data1: &Array1<f64>,
    data2: &Array1<f64>,
    max_lag: usize,
) -> Array1<f64> {
    let n = data1.len().min(data2.len());
    let mean1 = data1.mean_or(0.0);
    let mean2 = data2.mean_or(0.0);
    let var1 = data1.var(0.0);
    let var2 = data2.var(0.0);

    let mut cross_corr = Array1::zeros(max_lag + 1);

    if var1 < 1e-15 || var2 < 1e-15 {
        return cross_corr;
    }

    let normalization = (var1 * var2).sqrt();

    for lag in 0..=max_lag.min(n - 1) {
        let mut sum = 0.0;
        let count = n - lag;

        for i in 0..count {
            sum += (data1[i] - mean1) * (data2[i + lag] - mean2);
        }

        cross_corr[lag] = sum / (count as f64 * normalization);
    }

    cross_corr
}

/// Compute stability margin for different model types
pub fn compute_stability_margin(model: &SystemModel) -> SignalResult<f64> {
    match model {
        SystemModel::ARX { a, .. } => {
            // Check if AR polynomial roots are inside unit circle
            let roots = compute_polynomial_roots(a)?;
            let min_margin = roots
                .iter()
                .map(|r| 1.0 - r.norm())
                .fold(f64::INFINITY, f64::min);
            Ok(min_margin.max(0.0))
        }
        SystemModel::ARMAX { a, .. } => {
            // Check AR polynomial stability
            let roots = compute_polynomial_roots(a)?;
            let min_margin = roots
                .iter()
                .map(|r| 1.0 - r.norm())
                .fold(f64::INFINITY, f64::min);
            Ok(min_margin.max(0.0))
        }
        SystemModel::StateSpace(ss) => {
            // Genuine spectral-radius-based margin: build the state matrix A
            // and compute its eigenvalues directly (mirroring the approach
            // already used for the ARX/ARMAX cases above, and the sibling
            // implementation in `legacy/functions_2.rs`), rather than a
            // hardcoded "default stable" constant that cannot distinguish a
            // marginally-stable system from a strongly-damped one.
            let n = ss.n_states;
            if n == 0 {
                return Ok(1.0);
            }
            let a_matrix = Array2::from_shape_vec((n, n), ss.a.clone()).map_err(|e| {
                SignalError::ComputationError(format!("Invalid A matrix shape: {e}"))
            })?;
            let (eigenvalues, _) = linalg_eig(&a_matrix.view(), None).map_err(|e| {
                SignalError::ComputationError(format!("Eigenvalue computation failed: {e}"))
            })?;
            let max_magnitude = eigenvalues
                .iter()
                .map(|lambda| lambda.norm())
                .fold(f64::NEG_INFINITY, f64::max);
            Ok((1.0 - max_magnitude).max(0.0))
        }
        _ => Ok(0.5), // Default margin for other models
    }
}

/// Exact chi-square upper-tail p-value `P(X > x)` for `df` degrees of freedom.
///
/// Uses the regularized upper incomplete gamma function. `x < 0` gives 1; a
/// degenerate `df == 0` (nothing to test) also gives 1.
fn chi_square_pvalue(x: f64, df: usize) -> f64 {
    if x < 0.0 || df == 0 {
        return 1.0;
    }
    chi2_sf(x, df as f64)
}

/// Compute polynomial roots using companion matrix method
fn compute_polynomial_roots(coeffs: &Array1<f64>) -> SignalResult<Vec<Complex64>> {
    let n = coeffs.len().saturating_sub(1);

    if n == 0 {
        return Ok(vec![]);
    }

    if coeffs[0].abs() < 1e-15 {
        return Err(SignalError::ComputationError(
            "Leading coefficient is too small".to_string(),
        ));
    }

    // For simple cases, provide analytical solutions
    match n {
        1 => {
            // Linear: ax + b = 0 => x = -b/a
            let root = Complex64::new(-coeffs[1] / coeffs[0], 0.0);
            Ok(vec![root])
        }
        2 => {
            // Quadratic: ax² + bx + c = 0
            let a = coeffs[0];
            let b = coeffs[1];
            let c = coeffs[2];

            let discriminant = b * b - 4.0 * a * c;

            if discriminant >= 0.0 {
                let sqrt_d = discriminant.sqrt();
                let root1 = Complex64::new((-b + sqrt_d) / (2.0 * a), 0.0);
                let root2 = Complex64::new((-b - sqrt_d) / (2.0 * a), 0.0);
                Ok(vec![root1, root2])
            } else {
                let sqrt_d = (-discriminant).sqrt();
                let real_part = -b / (2.0 * a);
                let imag_part = sqrt_d / (2.0 * a);
                let root1 = Complex64::new(real_part, imag_part);
                let root2 = Complex64::new(real_part, -imag_part);
                Ok(vec![root1, root2])
            }
        }
        _ => {
            // For higher-order polynomials, find the genuine roots as the
            // eigenvalues of the monic polynomial's companion matrix
            // (Frobenius form), rather than fabricating a hardcoded
            // "likely stable"/"potentially unstable" placeholder root from
            // a coarse coefficient-sum heuristic.
            let mut companion = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                companion[[0, i]] = -coeffs[i + 1] / coeffs[0];
            }
            for i in 1..n {
                companion[[i, i - 1]] = 1.0;
            }

            let (eigenvalues, _) = linalg_eig(&companion.view(), None).map_err(|e| {
                SignalError::ComputationError(format!("Polynomial root computation failed: {e}"))
            })?;

            Ok(eigenvalues
                .iter()
                .map(|z| Complex64::new(z.re, z.im))
                .collect())
        }
    }
}

/// Information criteria for model selection
pub fn compute_information_criteria(
    residuals: &Array1<f64>,
    n_params: usize,
) -> SignalResult<(f64, f64, f64)> {
    let n = residuals.len() as f64;
    let k = n_params as f64;

    if n <= k {
        return Err(SignalError::ValueError(
            "More parameters than data points".to_string(),
        ));
    }

    // Residual sum of squares and noise variance estimate
    let rss = residuals.iter().map(|&r| r * r).sum::<f64>();
    let sigma2 = rss / n;

    if sigma2 <= 0.0 {
        return Err(SignalError::ValueError(
            "Invalid residual variance".to_string(),
        ));
    }

    // Akaike Information Criterion
    let aic = n * sigma2.ln() + 2.0 * k;

    // Bayesian Information Criterion
    let bic = n * sigma2.ln() + k * n.ln();

    // Final Prediction Error
    let fpe = sigma2 * (n + k) / (n - k);

    Ok((aic, bic, fpe))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lti::StateSpace;

    /// Chi-square(1) upper tail: `P(X > 64) = 2 * (1 - Phi(8))`.
    ///
    /// Reference (mpmath 1.3.0): `2 * mpmath.ncdf(-8)` = 1.2441921148543568e-15.
    /// The old `1 - (A&S 7.1.26 based Phi)` form returned a value off by orders of
    /// magnitude (or exactly 0) here.
    #[test]
    fn chi_square_pvalue_one_dof_far_tail_matches_mpmath() {
        let got = chi_square_pvalue(64.0, 1);
        let want = 1.244_192_114_854_356_8e-15_f64;
        assert!(
            ((got - want) / want).abs() < 1e-12,
            "got {got:e}, want {want:e}"
        );
    }

    // ---- Exact chi-square p-value reference tests ------------------------
    //
    // References generated with Python (mpmath 1.3.0, NumPy 2.4.2):
    //   from mpmath import mp, mpf, gammainc; mp.dps = 40
    //   sf = lambda x, df: gammainc(mpf(df)/2, mpf(x)/2, mp.inf, regularized=True)  # == chi2.sf
    //   series(n, mult) = [((i*7919 + i*i*104729*mult) % 10007)/10007.0 - 0.5 for i in range(n)]
    //   JB: m2, m3, m4 central moments (divisor n), sk = m3/m2^1.5, ku = m4/m2^2 - 3,
    //       stat = n/6*(sk^2 + ku^2/4), p = sf(stat, 2)
    //   LB (as implemented): rho_k = sum_{i<n-k}(r_i-m)(r_{i+k}-m) / ((n-k)*var0),
    //       stat = n(n+2) * sum_k rho_k^2/(n-k), p = sf(stat, h)

    fn assert_rel_close(actual: f64, expected: f64, tol: f64, what: &str) {
        let rel = ((actual - expected) / expected).abs();
        assert!(
            rel <= tol,
            "{what}: actual {actual:e}, expected {expected:e}, rel err {rel:e}"
        );
    }

    fn reference_series(n: usize, mult: u64) -> Array1<f64> {
        Array1::from_iter(
            (0..n as u64)
                .map(|i| ((i * 7919 + i * i * 104_729 * mult) % 10_007) as f64 / 10_007.0 - 0.5),
        )
    }

    #[test]
    fn chi_square_pvalue_matches_mpmath_for_many_dof() {
        // (x, df, expected = chi2.sf(x, df))
        let cases: [(f64, usize, f64); 18] = [
            (0.5, 1, 0.47950012218695346232),
            (64.0, 1, 1.2441921148543568247e-15),
            (1.0, 1, 0.31731050786291410283),
            (0.0, 1, 1.0),
            (3.0, 2, 0.22313016014842982893),
            (20.0, 2, 0.000045399929762484851536),
            (200.0, 2, 3.720075976020835963e-44),
            (5.0, 5, 0.41588018699550792028),
            (30.0, 5, 0.000014748581038443052281),
            (100.0, 5, 5.2851483609432400564e-20),
            (20.0, 20, 0.45792971447185220831),
            (60.0, 20, 7.1217508628155770916e-6),
            (150.0, 20, 6.2856816739333810015e-22),
            (300.0, 300, 0.48914177025064031513),
            (480.0, 300, 1.7939932064258480416e-10),
            (250.0, 300, 0.98380295020764499878),
            (900.0, 300, 3.0852110460656567693e-61),
            (0.5, 20, 0.99999999999979057515),
        ];
        for (x, df, expected) in cases {
            let got = chi_square_pvalue(x, df);
            assert_rel_close(
                got,
                expected,
                1e-12,
                &format!("chi_square_pvalue({x}, {df})"),
            );
        }
        // Conventions: negative statistic and zero dof give 1.
        assert_eq!(chi_square_pvalue(-1.0, 5), 1.0);
        assert_eq!(chi_square_pvalue(3.0, 0), 1.0);
    }

    #[test]
    fn jarque_bera_test_pvalue_matches_mpmath() {
        // (mult, n, expected statistic, expected p)
        let cases: [(u64, usize, f64, f64); 2] = [
            (1, 200, 14.332637773468742, 0.00077215991413059019826),
            (3, 200, 12.582595389123677, 0.0018523545960018674051),
        ];
        for (mult, n, _stat, expected) in cases {
            let p = jarque_bera_test(&reference_series(n, mult));
            assert_rel_close(
                p,
                expected,
                1e-12,
                &format!("jarque_bera mult={mult} n={n}"),
            );
        }
    }

    #[test]
    fn ljung_box_test_pvalue_matches_mpmath() {
        // Textbook Ljung-Box statistic of `reference_series(n, mult)`, evaluated in
        // mpmath at 40 digits and cross-checked with NumPy (`np.correlate`):
        //   rho_k = sum_{t=k}^{n-1} (x_t - m)(x_{t-k} - m) / sum_t (x_t - m)^2
        //   Q = n (n + 2) sum_{k=1}^{h} rho_k^2 / (n - k),  p = chi2.sf(Q, h)
        // (mult, n, h, Q, p)
        let cases: [(u64, usize, usize, f64, f64); 4] = [
            (1, 100, 5, 4.4622481824536845, 0.48495033629626735),
            (3, 150, 20, 16.509385635318507, 0.68456270815747871),
            (1, 1200, 300, 383.70947829122492, 0.00076312072297986422),
            (3, 60, 3, 4.2060920250117065, 0.2400526653544325),
        ];
        for (mult, n, h, _stat, expected) in cases {
            let p = ljung_box_test(&reference_series(n, mult), h);
            // d ln p / d ln Q is about 60 in the n = 1200 row, so rounding in Q
            // (1e-14) shows up as 1e-12 in p.
            assert_rel_close(
                p,
                expected,
                1e-11,
                &format!("ljung_box mult={mult} n={n} h={h}"),
            );
        }
    }

    #[test]
    fn autocorrelation_uses_the_sample_size_as_divisor() {
        // acf[k] = sum_{t=k}^{n-1} (x_t - m)(x_{t-k} - m) / sum_t (x_t - m)^2 of
        // `reference_series(100, 1)` (mpmath, 40 digits).
        let acf = compute_autocorrelation(&reference_series(100, 1), 3);
        let want = [
            1.0,
            -0.029739466499584857,
            -0.12840134092382426,
            -0.041191039756579488,
        ];
        for (k, &w) in want.iter().enumerate() {
            assert_rel_close(acf[k], w, 1e-12, &format!("acf[{k}]"));
        }
    }

    #[test]
    fn test_jarque_bera_normal_data() {
        // Approximately normal data should have high p-value
        let data = Array1::from_vec(vec![0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1]);
        let p_value = jarque_bera_test(&data);

        assert!(p_value >= 0.0 && p_value <= 1.0);
        // For small sample, can't make strong assertions about p-value
    }

    #[test]
    fn test_ljung_box_independent_data() {
        let residuals = Array1::from_vec(vec![0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1]);
        let p_value = ljung_box_test(&residuals, 2);

        assert!(p_value >= 0.0 && p_value <= 1.0);
    }

    #[test]
    fn test_cross_correlation_test() {
        let residuals = Array1::from_vec(vec![0.1, -0.2, 0.3, -0.1]);
        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);

        let p_value = cross_correlation_test(&residuals, &input, 1);
        assert!(p_value >= 0.0 && p_value <= 1.0);
    }

    #[test]
    fn test_polynomial_roots_linear() {
        let coeffs = Array1::from_vec(vec![1.0, -2.0]); // x - 2 = 0
        let roots = compute_polynomial_roots(&coeffs).expect("Operation failed");

        assert_eq!(roots.len(), 1);
        assert!((roots[0].re - 2.0).abs() < 1e-10);
        assert!(roots[0].im.abs() < 1e-10);
    }

    #[test]
    fn test_polynomial_roots_quadratic() {
        let coeffs = Array1::from_vec(vec![1.0, -3.0, 2.0]); // x² - 3x + 2 = 0
        let roots = compute_polynomial_roots(&coeffs).expect("Operation failed");

        assert_eq!(roots.len(), 2);
        // Roots should be 1 and 2
        let root_values: Vec<f64> = roots.iter().map(|r| r.re).collect();
        assert!(root_values.contains(&1.0) || (root_values[0] - 1.0).abs() < 1e-10);
        assert!(root_values.contains(&2.0) || (root_values[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_polynomial_roots_cubic_matches_known_distinct_roots() {
        // (x - 0.5)(x - 0.6)(x - 0.7) = x^3 - 1.8x^2 + 1.07x - 0.21: three
        // distinct, well-separated real roots. The old fabricated fallback
        // (for degree > 2) ignored the coefficients entirely and returned a
        // single hardcoded root at magnitude 0.5 or 1.1 depending on a
        // coarse sum-of-|coeffs| threshold; a genuine companion-matrix
        // eigendecomposition must instead recover all 3 real roots exactly.
        let coeffs = Array1::from_vec(vec![1.0, -1.8, 1.07, -0.21]);
        let roots = compute_polynomial_roots(&coeffs).expect("Operation failed");

        assert_eq!(roots.len(), 3);
        let mut real_parts: Vec<f64> = roots.iter().map(|r| r.re).collect();
        real_parts.sort_by(|a, b| a.partial_cmp(b).expect("comparable f64 root"));
        for (got, expected) in real_parts.iter().zip([0.5, 0.6, 0.7]) {
            assert!(
                (got - expected).abs() < 1e-6,
                "expected root near {expected}, got {got}"
            );
        }
        for root in &roots {
            assert!(root.im.abs() < 1e-6, "expected a real root, got {root:?}");
        }
    }

    #[test]
    fn test_stability_margin_arx_reacts_to_pole_location() {
        // Two ARX models whose AR polynomials have distinct real roots at
        // different magnitudes ({0.5,0.6,0.7} vs {0.1,0.2,0.3}); a genuine
        // spectral-radius margin must differ between them (and from the old
        // hardcoded 0.5/0.0 stand-ins), tracking `1 - max|root|` in both
        // cases.
        let near_unstable = SystemModel::ARX {
            a: Array1::from_vec(vec![1.0, -1.8, 1.07, -0.21]), // roots at 0.5, 0.6, 0.7
            b: Array1::from_vec(vec![1.0]),
            delay: 0,
        };
        let very_stable = SystemModel::ARX {
            a: Array1::from_vec(vec![1.0, -0.6, 0.11, -0.006]), // roots at 0.1, 0.2, 0.3
            b: Array1::from_vec(vec![1.0]),
            delay: 0,
        };

        let margin_near = compute_stability_margin(&near_unstable).expect("Operation failed");
        let margin_stable = compute_stability_margin(&very_stable).expect("Operation failed");

        assert!(
            (margin_near - 0.3).abs() < 1e-6,
            "expected margin ~0.3 for max root 0.7, got {margin_near}"
        );
        assert!(
            (margin_stable - 0.7).abs() < 1e-6,
            "expected margin ~0.7 for max root 0.3, got {margin_stable}"
        );
        assert!(margin_stable > margin_near);
    }

    #[test]
    fn test_stability_margin_state_space_reacts_to_eigenvalues() {
        // Two diagonal state-space systems with distinct, known eigenvalue
        // magnitudes (0.9 and 0.2); the old implementation always returned
        // a hardcoded 0.5 regardless of the A matrix.
        let weakly_damped = StateSpace::new(
            vec![0.9, 0.0, 0.0, 0.9],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0],
            None,
        )
        .expect("Operation failed");
        let strongly_damped = StateSpace::new(
            vec![0.2, 0.0, 0.0, 0.2],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0],
            None,
        )
        .expect("Operation failed");

        let margin_weak = compute_stability_margin(&SystemModel::StateSpace(weakly_damped))
            .expect("Operation failed");
        let margin_strong = compute_stability_margin(&SystemModel::StateSpace(strongly_damped))
            .expect("Operation failed");

        assert!(
            (margin_weak - 0.1).abs() < 1e-6,
            "expected margin ~0.1 for eigenvalue 0.9, got {margin_weak}"
        );
        assert!(
            (margin_strong - 0.8).abs() < 1e-6,
            "expected margin ~0.8 for eigenvalue 0.2, got {margin_strong}"
        );
        assert!(margin_strong > margin_weak);
        // Neither should equal the old hardcoded 0.5 default.
        assert!((margin_weak - 0.5).abs() > 1e-3);
        assert!((margin_strong - 0.5).abs() > 1e-3);
    }

    #[test]
    fn test_information_criteria() {
        // Use n=10 so that ln(n) > 2, ensuring BIC penalises complexity more than AIC (BIC > AIC)
        let residuals = Array1::from_vec(vec![
            0.1, -0.2, 0.3, -0.1, 0.0, 0.05, -0.15, 0.2, -0.05, 0.1,
        ]);
        let (aic, bic, fpe) =
            compute_information_criteria(&residuals, 2).expect("Operation failed");

        assert!(aic.is_finite());
        assert!(bic.is_finite());
        assert!(fpe > 0.0);
        assert!(bic > aic); // BIC penalizes complexity more than AIC (requires n > e^2 ≈ 7.4)
    }
}
