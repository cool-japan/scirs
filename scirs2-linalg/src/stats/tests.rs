//! Statistical tests for matrices
//!
//! This module provides statistical hypothesis tests that operate on matrices,
//! including tests for equality of covariance matrices, sphericity tests,
//! and multivariate normality tests.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use scirs2_core::numeric::erf::norm_sf;
use scirs2_core::numeric::gammainc::chi2_sf;
use scirs2_core::numeric::{Float, One, Zero};

use crate::basic::{det, inv};
use crate::eigen::eigh;
use crate::error::{LinalgError, LinalgResult};
use crate::stats::covariance::covariancematrix;

/// Result of a statistical test
#[derive(Debug, Clone)]
pub struct TestResult<F: Float> {
    /// Test statistic value
    pub statistic: F,
    /// P-value of the test
    pub p_value: F,
    /// Critical value at specified significance level
    pub critical_value: Option<F>,
    /// Whether to reject the null hypothesis
    pub reject_null: bool,
    /// Degrees of freedom
    pub degrees_of_freedom: Option<usize>,
}

impl<F: Float> TestResult<F> {
    /// Create a new test result
    pub fn new(
        statistic: F,
        p_value: F,
        critical_value: Option<F>,
        significance_level: F,
        degrees_of_freedom: Option<usize>,
    ) -> Self {
        let reject_null = p_value < significance_level;
        Self {
            statistic,
            p_value,
            critical_value,
            reject_null,
            degrees_of_freedom,
        }
    }
}

/// Box's M test for equality of covariance matrices
///
/// Tests the null hypothesis that k groups have equal covariance matrices.
///
/// # Arguments
///
/// * `groups` - Vector of data matrices, each representing a group
/// * `significance_level` - Significance level for the test (e.g., 0.05)
///
/// # Returns
///
/// * Test result with chi-square statistic and p-value
#[allow(dead_code)]
pub fn box_m_test<F>(
    _groups: &[ArrayView2<F>],
    significance_level: F,
) -> LinalgResult<TestResult<F>>
where
    F: Float
        + Zero
        + One
        + Copy
        + std::fmt::Debug
        + scirs2_core::ndarray::ScalarOperand
        + scirs2_core::numeric::FromPrimitive
        + scirs2_core::numeric::NumAssign
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    if _groups.len() < 2 {
        return Err(LinalgError::InvalidInputError(
            "Need at least 2 _groups for Box's M test".to_string(),
        ));
    }

    let k = _groups.len();
    let p = _groups[0].ncols();

    // Check that all _groups have the same number of variables
    for (i, group) in _groups.iter().enumerate() {
        if group.ncols() != p {
            return Err(LinalgError::ShapeError(format!(
                "All _groups must have the same number of variables. Group 0 has {}, group {} has {}",
                p, i, group.ncols()
            )));
        }
    }

    // Compute sample sizes and covariance matrices for each group
    let mut samplesizes = Vec::with_capacity(k);
    let mut group_covs = Vec::with_capacity(k);
    let mut log_dets = Vec::with_capacity(k);

    for group in _groups {
        let n_i = group.nrows();
        if n_i <= p {
            return Err(LinalgError::InvalidInputError(format!(
                "Each group must have more samples than variables: {n_i} <= {p}"
            )));
        }

        samplesizes.push(n_i);
        let mut cov_i = covariancematrix(group, Some(1))?;

        // Add small regularization to diagonal for numerical stability
        let reg_factor = F::from(1e-10).expect("Failed to convert constant to float");
        for j in 0..cov_i.nrows() {
            cov_i[[j, j]] += reg_factor;
        }

        let det_i = det(&cov_i.view(), None)?;

        // Check for positive determinant before taking log
        if det_i <= F::zero() {
            return Err(LinalgError::InvalidInputError(format!(
                "Covariance matrix for group {} has non-positive determinant: {:?}. Consider increasing sample size or regularization.",
                _groups.iter().position(|g| std::ptr::eq(g.as_ptr(), group.as_ptr())).unwrap_or(0),
                det_i
            )));
        }

        let log_det_i = det_i.ln();
        group_covs.push(cov_i);
        log_dets.push(log_det_i);
    }

    // Compute pooled covariance matrix
    let total_dof: usize = samplesizes.iter().map(|&n| n - 1).sum();
    let mut pooled_cov = Array2::zeros((p, p));

    for (i, cov_i) in group_covs.iter().enumerate() {
        let weight = F::from(samplesizes[i] - 1).expect("Failed to convert to float")
            / F::from(total_dof).expect("Failed to convert to float");
        pooled_cov += &(cov_i * weight);
    }

    // Add regularization to pooled covariance matrix
    let reg_factor = F::from(1e-10).expect("Failed to convert constant to float");
    for i in 0..pooled_cov.nrows() {
        pooled_cov[[i, i]] += reg_factor;
    }

    let det_pooled = det::<F>(&pooled_cov.view(), None)?;

    // Check for positive determinant before taking log
    if det_pooled <= F::zero() {
        return Err(LinalgError::InvalidInputError(format!(
            "Pooled covariance matrix has non-positive determinant: {det_pooled:?}. Consider increasing sample sizes or regularization."
        )));
    }

    let log_det_pooled = det_pooled.ln();

    // Compute Box's M statistic
    let mut m_statistic = F::from(total_dof).expect("Failed to convert to float") * log_det_pooled;

    for (i, &log_det_i) in log_dets.iter().enumerate() {
        m_statistic -= F::from(samplesizes[i] - 1).expect("Failed to convert to float") * log_det_i;
    }

    // Convert to chi-square statistic using Box's correction
    let c1 = compute_box_correction_c1(&samplesizes, p)?;
    let chi_square_stat = m_statistic * (F::one() - c1);

    // Check for finite statistic
    if !chi_square_stat.is_finite() {
        return Err(LinalgError::InvalidInputError(
            "Box's M statistic is not finite. This may indicate numerical instability due to ill-conditioned covariance matrices.".to_string(),
        ));
    }

    // Degrees of freedom for chi-square distribution
    let df = (k - 1) * p * (p + 1) / 2;

    // Approximate p-value using chi-square distribution (simplified)
    let p_value = chi_square_survival_function(chi_square_stat, df)?;

    Ok(TestResult::new(
        chi_square_stat,
        p_value,
        None,
        significance_level,
        Some(df),
    ))
}

/// Mauchly's test of sphericity
///
/// Tests whether the covariance matrix has a spherical structure (all eigenvalues equal).
///
/// # Arguments
///
/// * `data` - Data matrix with samples as rows
/// * `significance_level` - Significance level for the test
///
/// # Returns
///
/// * Test result with W statistic and p-value
#[allow(dead_code)]
pub fn mauchly_sphericity_test<F>(
    data: &ArrayView2<F>,
    significance_level: F,
) -> LinalgResult<TestResult<F>>
where
    F: Float
        + Zero
        + One
        + Copy
        + std::fmt::Debug
        + scirs2_core::ndarray::ScalarOperand
        + scirs2_core::numeric::FromPrimitive
        + scirs2_core::numeric::NumAssign
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    let n = data.nrows();
    let p = data.ncols();

    if n <= p {
        return Err(LinalgError::InvalidInputError(format!(
            "Need more samples than variables: {n} <= {p}"
        )));
    }

    // Compute sample covariance matrix
    let cov = covariancematrix(data, Some(1))?;

    // Compute eigenvalues
    let (eigenvals, _) = eigh(&cov.view(), None)?;

    // Mauchly's W statistic
    let geometric_mean = eigenvals
        .iter()
        .fold(F::one(), |acc, &val| acc * val)
        .powf(F::one() / F::from(p).expect("Failed to convert to float"));
    let arithmetic_mean = eigenvals.sum() / F::from(p).expect("Failed to convert to float");

    let w_statistic =
        (geometric_mean / arithmetic_mean).powf(F::from(p).expect("Failed to convert to float"));

    // Convert to chi-square using Mauchly's transformation
    let n_f = F::from(n - 1).expect("Failed to convert to float");
    let _f = F::from(p * (p + 1) / 2 - 1).expect("Test: operation failed");
    let chi_square_stat = -(n_f
        - F::from(2 * p * p + p + 2).expect("Failed to convert to float")
            / F::from(6 * p).expect("Failed to convert to float"))
        * w_statistic.ln();

    let df = p * (p + 1) / 2 - 1;
    let p_value = chi_square_survival_function(chi_square_stat, df)?;

    Ok(TestResult::new(
        w_statistic,
        p_value,
        None,
        significance_level,
        Some(df),
    ))
}

/// Mardia's test for multivariate normality
///
/// Tests whether data follows a multivariate normal distribution using
/// measures of multivariate skewness and kurtosis.
///
/// # Arguments
///
/// * `data` - Data matrix with samples as rows
/// * `significance_level` - Significance level for the test
///
/// # Returns
///
/// * Test result containing both skewness and kurtosis components
#[allow(dead_code)]
pub fn mardia_normality_test<F>(
    data: &ArrayView2<F>,
    significance_level: F,
) -> LinalgResult<(TestResult<F>, TestResult<F>)>
where
    F: Float
        + Zero
        + One
        + Copy
        + std::fmt::Debug
        + scirs2_core::ndarray::ScalarOperand
        + scirs2_core::numeric::FromPrimitive
        + scirs2_core::numeric::NumAssign
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    let n = data.nrows();
    let p = data.ncols();

    if n <= p {
        return Err(LinalgError::InvalidInputError(format!(
            "Need more samples than variables: {n} <= {p}"
        )));
    }

    // Compute sample mean and covariance with regularization
    let mean = data.mean_axis(Axis(0)).expect("Test: operation failed");
    let mut cov = covariancematrix(data, Some(1))?;

    // Add small regularization to diagonal for numerical stability
    let reg_factor = F::from(1e-10).expect("Failed to convert constant to float");
    for i in 0..cov.nrows() {
        cov[[i, i]] += reg_factor;
    }

    let cov_inv = inv(&cov.view(), None)?;

    // Compute Mahalanobis distances
    let mut distances = Array1::zeros(n);
    for i in 0..n {
        let row = data.row(i);
        let centered = &row - &mean;
        let distance = centered.dot(&cov_inv).dot(&centered);
        distances[i] = distance;
    }

    // Mardia's skewness statistic
    let mut skewness_sum = F::zero();
    for i in 0..n {
        for j in 0..n {
            let row_i = data.row(i);
            let row_j = data.row(j);
            let centered_i = &row_i - &mean;
            let centered_j = &row_j - &mean;

            let temp_i = centered_i.dot(&cov_inv);
            let _temp_j = centered_j.dot(&cov_inv);

            let cross_term = temp_i.dot(&centered_j);
            skewness_sum += cross_term.powi(3);
        }
    }

    let skewness_stat = skewness_sum / (F::from(n).expect("Failed to convert to float").powi(2));

    // Mardia's kurtosis statistic
    let kurtosis_sum = distances.iter().fold(F::zero(), |acc, &d| acc + d.powi(2));
    let kurtosis_stat = kurtosis_sum / F::from(n).expect("Failed to convert to float");

    // Convert to test statistics
    let skewness_chi2 = F::from(n).expect("Failed to convert to float") * skewness_stat
        / F::from(6.0).expect("Failed to convert constant to float");
    let kurtosis_z = (kurtosis_stat - F::from(p * (p + 2)).expect("Test: operation failed"))
        / (F::from(8 * p * (p + 2)).expect("Test: operation failed")
            / F::from(n).expect("Failed to convert to float"))
        .sqrt();

    // Degrees of freedom and p-values
    let skewness_df = p * (p + 1) * (p + 2) / 6;
    let skewness_p_value = chi_square_survival_function(skewness_chi2, skewness_df)?;

    // For kurtosis, use standard normal approximation
    let kurtosis_z_f64 = kurtosis_z.abs().to_f64().ok_or_else(|| {
        LinalgError::InvalidInputError("Failed to convert kurtosis z-score to f64".to_string())
    })?;
    let kurtosis_p_value = F::from(2.0 * norm_sf(kurtosis_z_f64)).ok_or_else(|| {
        LinalgError::InvalidInputError("Failed to convert kurtosis p-value from f64".to_string())
    })?;

    let skewness_result = TestResult::new(
        skewness_chi2,
        skewness_p_value,
        None,
        significance_level,
        Some(skewness_df),
    );

    let kurtosis_result =
        TestResult::new(kurtosis_z, kurtosis_p_value, None, significance_level, None);

    Ok((skewness_result, kurtosis_result))
}

/// Hotelling's T² test for a mean vector
///
/// Tests whether the sample mean equals a specified value.
///
/// # Arguments
///
/// * `data` - Data matrix with samples as rows
/// * `mu0` - Hypothesized mean vector (if None, tests against zero vector)
/// * `significance_level` - Significance level for the test
///
/// # Returns
///
/// * Test result with T² statistic and F-distributed p-value
#[allow(dead_code)]
pub fn hotelling_t2_test<F>(
    data: &ArrayView2<F>,
    mu0: Option<&ArrayView1<F>>,
    significance_level: F,
) -> LinalgResult<TestResult<F>>
where
    F: Float
        + Zero
        + One
        + Copy
        + std::fmt::Debug
        + scirs2_core::ndarray::ScalarOperand
        + scirs2_core::numeric::FromPrimitive
        + scirs2_core::numeric::NumAssign
        + std::iter::Sum
        + Send
        + Sync
        + 'static,
{
    let n = data.nrows();
    let p = data.ncols();

    if n <= p {
        return Err(LinalgError::InvalidInputError(format!(
            "Need more samples than variables: {n} <= {p}"
        )));
    }

    // Compute sample mean
    let sample_mean = data.mean_axis(Axis(0)).expect("Test: operation failed");

    // Use zero vector if no hypothesized mean is provided
    let hypothesized_mean = match mu0 {
        Some(mu) => {
            if mu.len() != p {
                return Err(LinalgError::ShapeError(format!(
                    "Hypothesized mean must have {} elements, got {}",
                    p,
                    mu.len()
                )));
            }
            mu.to_owned()
        }
        None => Array1::zeros(p),
    };

    // Compute difference
    let diff = &sample_mean - &hypothesized_mean;

    // Compute sample covariance matrix with regularization for numerical stability
    let mut cov = covariancematrix(data, Some(1))?;

    // Add small regularization to diagonal for numerical stability
    let reg_factor = F::from(1e-10).expect("Failed to convert constant to float");
    for i in 0..cov.nrows() {
        cov[[i, i]] += reg_factor;
    }

    let cov_inv = inv(&cov.view(), None)?;

    // Compute Hotelling's T² statistic
    let t2_stat = F::from(n).expect("Failed to convert to float") * diff.dot(&cov_inv).dot(&diff);

    // Convert to F-statistic
    let f_stat = t2_stat * F::from(n - p).expect("Failed to convert to float")
        / (F::from(n - 1).expect("Failed to convert to float")
            * F::from(p).expect("Failed to convert to float"));

    // Degrees of freedom for F-distribution
    let df1 = p;
    let df2 = n - p;

    // Approximate p-value using F-distribution (simplified)
    let p_value = f_survival_function(f_stat, df1, df2)?;

    Ok(TestResult::new(
        t2_stat,
        p_value,
        None,
        significance_level,
        Some(df1),
    ))
}

// Helper functions for computing distribution functions (simplified implementations)

#[allow(dead_code)]
fn compute_box_correction_c1<F>(_samplesizes: &[usize], p: usize) -> LinalgResult<F>
where
    F: Float + Zero + One + Copy + scirs2_core::numeric::FromPrimitive,
{
    let k = _samplesizes.len();
    let mut sum_inv = F::zero();

    for &n_i in _samplesizes {
        sum_inv = sum_inv + F::one() / F::from(n_i - 1).expect("Failed to convert to float");
    }

    let total_dof: usize = _samplesizes.iter().map(|&n| n - 1).sum();
    let inv_total = F::one() / F::from(total_dof).expect("Failed to convert to float");

    let numerator = F::from(2 * p * p + 3 * p - 1).expect("Failed to convert to float");
    let denominator = F::from(6).expect("Failed to convert constant to float")
        * F::from(p + 1).expect("Failed to convert to float")
        * F::from(k - 1).expect("Failed to convert to float");
    let c1 = (numerator / denominator) * (sum_inv - inv_total);

    Ok(c1)
}

/// Exact chi-square survival function `P(X > x)` through the regularized upper
/// incomplete gamma function. `x <= 0` gives 1; `df == 0` (a degenerate test with
/// nothing to test) gives 1 as well.
#[allow(dead_code)]
fn chi_square_survival_function<F>(x: F, df: usize) -> LinalgResult<F>
where
    F: Float + Zero + One + Copy + scirs2_core::numeric::FromPrimitive,
{
    if x <= F::zero() || df == 0 {
        return Ok(F::one());
    }

    let x_f64 = x.to_f64().ok_or_else(|| {
        LinalgError::InvalidInputError("Failed to convert chi-square statistic to f64".to_string())
    })?;
    let sf = chi2_sf(x_f64, df as f64);
    F::from(sf).ok_or_else(|| {
        LinalgError::InvalidInputError("Failed to convert chi-square p-value from f64".to_string())
    })
}

#[allow(dead_code)]
fn f_survival_function<F>(x: F, _df1: usize, df2: usize) -> LinalgResult<F>
where
    F: Float + Zero + One + Copy + scirs2_core::numeric::FromPrimitive,
{
    // Simplified approximation for F survival function
    if x <= F::zero() {
        return Ok(F::one());
    }

    // Very rough approximation
    let approx = F::one() / (F::one() + x);
    Ok(approx)
}

#[cfg(test)]
use scirs2_core::ndarray::array;

#[test]
#[allow(dead_code)]
fn test_hotelling_t2_test() {
    // Test data with some variation to avoid singular covariance matrix
    let data = array![
        [1.0, 2.1],
        [2.1, 2.9],
        [2.9, 4.1],
        [4.1, 4.8],
        [4.8, 6.2],
        [0.5, 1.8],
        [3.2, 3.7]
    ];

    let result = hotelling_t2_test(&data.view(), None, 0.05).expect("Test: operation failed");

    // Should produce finite statistics
    assert!(result.statistic.is_finite());
    assert!(result.p_value.is_finite());
    assert!(result.p_value >= 0.0 && result.p_value <= 1.0);
}

#[test]
#[allow(dead_code)]
fn test_mauchly_sphericity_test() {
    // Test with identity-like covariance (should not reject sphericity)
    let data = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0]
    ];

    match mauchly_sphericity_test(&data.view(), 0.05) {
        Ok(result) => {
            assert!(result.statistic.is_finite());
            assert!(result.p_value.is_finite());
            assert!(result.p_value >= 0.0 && result.p_value <= 1.0);
        }
        Err(LinalgError::NotImplementedError(_)) => {
            // Symmetric eigenvalue decomposition not implemented for this size
            // This is acceptable for this test
        }
        Err(e) => panic!("Unexpected error: {:?}", e),
    }
}

#[test]
#[allow(dead_code)]
fn test_mardia_normality_test() {
    // Simple test data
    let data = array![
        [0.0, 0.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [0.5, -0.5],
        [-0.5, 0.5]
    ];

    let (skewness_result, kurtosis_result) =
        mardia_normality_test(&data.view(), 0.05).expect("Test: operation failed");

    assert!(skewness_result.statistic.is_finite());
    assert!(skewness_result.p_value.is_finite());
    assert!(kurtosis_result.statistic.is_finite());
    assert!(kurtosis_result.p_value.is_finite());
}

#[test]
#[allow(dead_code)]
fn test_box_m_test() {
    // Create two groups with more samples and variation to avoid singular matrices
    let group1 = array![
        [1.0, 0.1],
        [2.1, 1.2],
        [2.8, 1.9],
        [4.1, 3.2],
        [1.5, 0.8],
        [3.2, 2.1]
    ];

    let group2 = array![
        [0.2, 1.1],
        [1.1, 2.2],
        [1.9, 2.8],
        [3.2, 4.1],
        [0.8, 1.9],
        [2.5, 3.3]
    ];

    let groups = vec![group1.view(), group2.view()];
    let result = box_m_test(&groups, 0.05).expect("Test: operation failed");

    assert!(result.statistic.is_finite());
    assert!(result.p_value.is_finite());
    assert!(result.p_value >= 0.0 && result.p_value <= 1.0);
}

// ---------------------------------------------------------------------------
// Exact reference tests for the chi-square / normal p-values.
//
// Reference generator (Python 3, NumPy 2.4.2, SciPy 1.17.0, mpmath 1.3.0):
//   from mpmath import mp, mpf, gammainc, erfc, sqrt; mp.dps = 40
//   sf_chi2 = lambda x, df: gammainc(mpf(df)/2, mpf(x)/2, mp.inf, regularized=True)  # == chi2.sf
//   sf_norm = lambda z: erfc(mpf(z)/sqrt(2))/2                                       # == norm.sf
//   data = np.round(np.random.default_rng(seed).normal(size=(n, p)) [* scale], 3)
//   cov  = np.cov(x, rowvar=False, ddof=1) + 1e-10 * np.eye(p)   # same regularisation as the code
//   Box M:    M = tot*ln|Sp| - sum((n_i-1)*ln|S_i|), c1 = (2p^2+3p-1)/(6(p+1)(k-1))*(sum 1/(n_i-1) - 1/tot),
//             stat = M*(1-c1), df = (k-1)p(p+1)/2, p = sf_chi2(stat, df)
//   Mauchly:  W = (prod(ev)^(1/p) / mean(ev))^p, chi2 = -((n-1) - (2p^2+p+2)/(6p)) ln W,
//             df = p(p+1)/2 - 1, p = sf_chi2(chi2, df)
//   Mardia:   G = Z S^-1 Z', b1 = sum(G^3)/n^2, b2 = sum(diag(G)^2)/n, chi2 = n*b1/6,
//             df = p(p+1)(p+2)/6, z = (b2 - p(p+2))/sqrt(8p(p+2)/n); p_skew = sf_chi2(chi2, df),
//             p_kurt = 2*sf_norm(|z|)
// (the scripts are kept next to the sweep report; the printed digits are pasted below)
#[cfg(test)]
fn assert_rel_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= tol,
        "{what}: actual {actual:e}, expected {expected:e}, rel err {rel:e}"
    );
}
#[cfg(test)]
fn box_existing_g0() -> Array2<f64> {
    array![
        [1.0, 0.1],
        [2.1, 1.2],
        [2.8, 1.9],
        [4.1, 3.2],
        [1.5, 0.8],
        [3.2, 2.1]
    ]
}
#[cfg(test)]
fn box_existing_g1() -> Array2<f64> {
    array![
        [0.2, 1.1],
        [1.1, 2.2],
        [1.9, 2.8],
        [3.2, 4.1],
        [0.8, 1.9],
        [2.5, 3.3]
    ]
}
#[cfg(test)]
fn box_three_groups_p3_g0() -> Array2<f64> {
    array![
        [0.034, 1.36, 1.225],
        [-0.51, -0.298, -0.527],
        [0.57, -0.056, 0.747],
        [-1.847, 1.567, -0.096],
        [0.68, -0.137, -0.379],
        [0.463, 0.825, -0.203],
        [-0.153, 0.686, -0.87],
        [-1.514, 0.395, -0.671],
        [-1.92, -0.814, -0.468],
        [-1.193, -1.492, 0.037],
        [0.897, -0.233, -0.744],
        [0.385, 0.717, -0.3],
        [0.545, 1.043, -0.207],
        [-0.814, 0.348, 0.248],
        [1.099, -1.285, -0.662]
    ]
}
#[cfg(test)]
fn box_three_groups_p3_g1() -> Array2<f64> {
    array![
        [-0.007, 2.092, 0.371],
        [0.724, 3.238, -0.603],
        [-0.627, -2.642, -0.054],
        [0.999, -0.044, 0.248],
        [-1.911, 0.294, -0.454],
        [1.775, 1.774, 0.474],
        [-0.058, 1.226, 0.329],
        [-0.344, -0.994, -0.058],
        [-0.605, -1.188, -0.142],
        [-0.728, 1.532, -0.798],
        [0.824, -1.252, -0.273],
        [-1.351, -0.288, -0.124]
    ]
}
#[cfg(test)]
fn box_three_groups_p3_g2() -> Array2<f64> {
    array![
        [2.74, -3.078, 0.958],
        [0.105, 1.318, 0.386],
        [2.74, 0.032, -0.516],
        [0.87, 0.432, -0.357],
        [-0.37, 0.719, 0.704],
        [-0.741, -0.368, -1.807],
        [2.518, -0.224, 1.337],
        [0.626, 1.944, 1.537],
        [0.477, 1.481, -0.95],
        [1.888, -1.48, 0.343],
        [1.598, 0.224, -0.367],
        [-1.209, -0.343, 1.051],
        [1.336, -0.262, -1.246],
        [1.011, -1.45, -0.531]
    ]
}
#[cfg(test)]
fn box_four_groups_p5_g0() -> Array2<f64> {
    array![
        [0.359, 1.511, -1.786, 1.687, -0.047],
        [-0.8, -0.803, -1.083, -0.224, 0.834],
        [0.584, 0.638, -1.695, -1.571, 1.554],
        [0.969, 2.183, 1.21, -1.024, 1.285],
        [0.628, 0.215, -0.82, 0.003, -0.147],
        [0.893, 0.124, 1.585, -0.774, 0.471],
        [0.499, -0.864, -1.181, 1.014, 0.517],
        [-0.163, 0.394, -0.675, 0.238, -0.605],
        [0.189, 0.986, -0.34, 0.85, -1.034],
        [-0.288, -1.365, -0.101, 0.079, -0.197],
        [-0.268, 1.34, 1.424, -1.216, 1.174],
        [-1.723, -0.734, -0.173, 0.111, -1.047]
    ]
}
#[cfg(test)]
fn box_four_groups_p5_g1() -> Array2<f64> {
    array![
        [-1.398, -2.408, -1.302, -0.623, 4.341],
        [-1.601, 1.888, 1.262, -0.355, -2.103],
        [0.472, 2.43, 2.156, 0.892, 4.782],
        [-0.45, -1.748, -1.72, -1.154, -1.089],
        [0.193, -2.626, 0.816, -0.103, -1.926],
        [-0.765, 4.042, 0.169, -0.898, -2.862],
        [1.838, -1.156, 1.189, 1.423, -6.972],
        [1.351, -0.416, -1.084, -0.544, 1.683],
        [0.374, 0.852, -0.725, 1.279, 4.506],
        [1.834, 2.0, 1.894, 2.094, 2.112],
        [0.881, 1.164, 0.551, 0.863, -5.127],
        [-0.324, 0.976, -2.107, -1.442, 4.752],
        [-1.059, -0.928, 0.375, -0.476, -2.583]
    ]
}
#[cfg(test)]
fn box_four_groups_p5_g2() -> Array2<f64> {
    array![
        [0.553, 0.218, -0.058, -2.319, 0.431],
        [-2.126, 0.91, 0.606, 0.83, 0.828],
        [0.299, -0.535, -0.307, 1.508, -0.582],
        [-0.228, -0.725, -0.517, -0.307, 0.257],
        [-0.294, -0.355, -0.617, 0.09, -1.344],
        [0.052, 1.31, -0.767, -0.045, 2.817],
        [-0.993, -1.621, -0.427, 1.807, 2.035],
        [-1.216, 0.57, 0.005, -0.588, -1.946],
        [1.025, -0.861, 0.299, 0.082, 1.87],
        [1.176, -1.155, -0.262, 1.037, -1.333],
        [-0.392, 0.228, -1.616, -1.235, -1.704],
        [0.287, -0.562, 0.929, 0.114, 0.572],
        [-0.084, 0.752, -0.103, -0.982, 1.183],
        [0.98, 2.267, -0.142, -0.58, -1.447]
    ]
}
#[cfg(test)]
fn box_four_groups_p5_g3() -> Array2<f64> {
    array![
        [2.702, 0.343, -1.163, -0.094, -0.339],
        [-0.456, 0.597, -1.279, 0.484, -1.128],
        [-0.376, 0.887, 0.664, -0.346, 1.769],
        [0.732, -0.954, 0.043, -0.416, 0.434],
        [-2.684, 0.48, -1.771, 0.548, 0.272],
        [2.714, -0.71, -2.094, -0.685, -0.243],
        [3.928, 0.572, 1.312, -0.439, -0.532],
        [-0.666, 1.169, -0.565, -0.146, 1.621],
        [-1.746, -0.033, -1.344, -0.118, 0.829],
        [2.386, -1.392, -2.525, 0.27, 1.667],
        [-1.402, 0.265, 0.027, -1.078, -2.67],
        [-0.134, 0.486, -1.517, -0.164, -0.793]
    ]
}
#[test]
#[allow(clippy::excessive_precision)]
fn test_box_m_test_pvalue_matches_scipy_chi2_sf() {
    // (groups, expected statistic, df, expected p)
    #[allow(clippy::type_complexity)]
    let cases: Vec<(Vec<Array2<f64>>, f64, usize, f64)> = vec![
        (
            vec![box_existing_g0(), box_existing_g1()],
            0.020225851259836246,
            3,
            0.99923959432207657459,
        ),
        (
            vec![
                box_three_groups_p3_g0(),
                box_three_groups_p3_g1(),
                box_three_groups_p3_g2(),
            ],
            20.54598920249049,
            12,
            0.05743727946450550159,
        ),
        (
            vec![
                box_four_groups_p5_g0(),
                box_four_groups_p5_g1(),
                box_four_groups_p5_g2(),
                box_four_groups_p5_g3(),
            ],
            99.82086861672899,
            45,
            4.9276561266274567652e-6,
        ),
    ];
    for (idx, (groups, stat_expected, df_expected, p_expected)) in cases.iter().enumerate() {
        let views: Vec<_> = groups.iter().map(|g| g.view()).collect();
        let result = box_m_test(&views, 0.05).expect("box_m_test failed");
        assert_eq!(result.degrees_of_freedom, Some(*df_expected));
        assert_rel_close(
            result.statistic,
            *stat_expected,
            1e-9,
            &format!("box statistic {idx}"),
        );
        assert_rel_close(result.p_value, *p_expected, 1e-12, &format!("box p {idx}"));
    }
}
#[cfg(test)]
fn mauchly_p3() -> Array2<f64> {
    array![
        [-0.395, 0.264, 0.607],
        [-0.972, 0.768, 0.255],
        [0.783, 0.272, 1.162],
        [-0.938, 1.776, 1.202],
        [-0.6, 0.66, 0.445],
        [-1.746, 0.595, -0.585],
        [-0.25, -0.602, -0.428],
        [0.072, 0.097, -1.559],
        [-0.269, -1.345, -1.271],
        [-0.347, 0.855, 0.631],
        [-0.605, -0.71, -0.827],
        [0.143, 0.937, 0.018],
        [0.693, 0.315, 1.504],
        [-2.007, -2.131, -0.198],
        [0.637, -0.411, 0.426],
        [-1.174, -1.259, -0.717],
        [0.841, 0.696, -0.713],
        [0.181, -0.648, 0.02],
        [-1.114, -0.047, -0.736],
        [-0.044, -0.652, -0.822]
    ]
}
#[cfg(test)]
fn mauchly_p4_aniso() -> Array2<f64> {
    array![
        [0.909, 2.253, -0.01, 1.306],
        [-0.651, -5.487, 0.672, 0.954],
        [-2.066, -3.177, -0.248, 0.684],
        [1.327, 0.924, -0.173, 0.934],
        [-0.222, 0.549, -0.266, -2.414],
        [1.283, -0.96, 0.047, -1.202],
        [-0.545, -1.062, 0.263, 2.438],
        [0.543, -1.662, 1.118, 1.678],
        [0.943, -1.641, -0.097, 1.218],
        [-1.739, -2.325, 0.16, 4.844],
        [0.424, -3.111, -0.487, 1.958],
        [-0.812, -1.035, 0.786, 0.12],
        [-0.357, -2.349, 0.529, 2.638],
        [-0.675, -4.245, -0.048, 2.752],
        [0.456, -3.642, 0.134, 1.536],
        [-0.031, 0.498, 0.0, -1.008],
        [-0.663, -4.107, -0.479, -3.476],
        [0.436, 1.431, 0.02, 0.848],
        [0.043, -2.337, 0.068, -0.696],
        [-0.234, -6.354, -0.227, 0.77],
        [-0.389, -2.676, -0.668, -1.438],
        [1.371, -2.001, 0.404, -1.044],
        [1.015, -1.728, 0.138, 1.224],
        [0.582, -2.916, -0.147, -1.786],
        [-0.153, -1.029, -0.107, 1.194],
        [-1.058, -2.433, -0.238, -0.506],
        [-0.813, 1.503, -0.438, 3.526],
        [0.047, 3.528, -0.432, -0.62],
        [0.139, 5.343, 0.051, 3.022],
        [-0.681, 4.605, -0.258, -3.492]
    ]
}
#[cfg(test)]
fn mauchly_p8() -> Array2<f64> {
    array![
        [0.398, -0.563, 0.589, 0.042, -1.571, 1.002, -0.098, 0.62],
        [1.837, 0.268, -1.074, -0.681, 1.017, -1.457, 0.264, 0.375],
        [-1.15, 0.169, 0.556, -0.773, -0.48, 0.544, -1.299, -0.88],
        [0.954, 0.086, -1.416, 0.011, 1.941, -1.513, 0.816, 0.759],
        [-0.177, 0.605, -0.674, 1.545, 1.72, -0.88, -0.214, 0.132],
        [-0.625, 0.353, -1.038, 0.577, -0.301, -0.049, 0.471, 0.926],
        [-0.984, 0.789, 0.879, -0.115, 1.538, -0.765, -0.545, 0.382],
        [-0.68, 1.393, 0.198, 1.72, -1.054, -0.949, 1.336, -1.048],
        [1.076, -0.807, 0.265, 1.166, -0.059, -1.147, -0.487, 1.139],
        [0.195, 0.709, 0.088, 0.289, -0.187, -1.013, 0.547, 0.186],
        [-1.978, 0.01, 0.976, 1.936, -1.351, 0.117, 0.561, 0.761],
        [-0.694, 0.515, -0.414, -0.042, -0.53, 0.311, -0.386, 0.306],
        [-0.081, 0.92, 1.686, -0.075, -0.73, -0.227, -0.53, -1.656],
        [0.028, -0.488, 0.905, -0.125, 0.93, 0.771, -0.495, -0.326],
        [-0.523, -0.452, 0.822, -0.518, -0.42, -0.806, 1.398, -0.363],
        [-0.158, -0.87, 0.223, -0.793, -0.679, -2.05, -1.658, 0.17],
        [0.74, -1.683, 0.142, 0.165, 3.022, -1.014, -0.692, -1.073],
        [0.799, 1.021, -0.294, 1.492, 2.079, -0.488, 0.529, -0.214],
        [-0.654, -0.482, -0.254, -1.302, -0.101, 0.784, -0.955, -0.535],
        [-0.921, 0.368, -0.114, 0.92, -0.324, -1.477, 0.556, -0.307],
        [1.134, 0.709, -2.635, -1.981, 0.022, -0.761, -2.251, -0.544],
        [1.28, 0.626, -0.895, 0.277, 1.005, -0.194, 1.764, -0.718],
        [2.096, 1.526, 0.512, 0.218, 0.026, -0.941, 0.974, 1.267],
        [0.778, 0.276, 0.101, -0.937, -0.661, -1.451, 0.478, -0.907],
        [0.833, -0.668, 1.416, 1.563, 1.528, 1.138, -0.31, -0.319],
        [-0.742, 0.324, 1.671, -1.095, 2.418, -0.574, -1.174, 0.334],
        [1.071, -0.364, -1.027, 1.748, -1.106, 0.989, 0.146, -0.379],
        [0.042, -1.093, -1.118, 0.301, -1.044, -0.776, 1.444, 1.793],
        [1.103, 0.891, -0.257, 0.086, -0.743, -2.813, 0.191, 0.217],
        [0.982, -1.204, 1.142, -0.546, -1.246, -0.267, 0.919, -0.022],
        [0.43, -0.893, 0.465, 0.971, -0.897, 0.407, -1.357, 0.215],
        [-1.509, 0.391, -0.02, -1.135, 0.347, -0.998, 0.072, -0.925],
        [0.524, -0.571, 1.421, 0.444, 0.528, -1.338, -2.091, -0.803],
        [1.804, -0.944, 1.218, 1.253, -0.586, -0.213, 1.305, -0.258],
        [-0.408, -0.577, 0.071, -0.111, 1.233, 0.236, 1.179, -0.107],
        [2.502, -0.116, -0.145, -0.796, -1.686, -0.864, 0.214, -0.988],
        [0.83, -1.623, -1.667, 0.307, 0.384, -1.124, 1.083, 1.386],
        [0.366, -1.276, 1.249, -0.279, -0.168, 0.49, -0.686, 1.515],
        [-0.611, 1.072, 0.78, 1.776, 0.515, 0.873, -0.375, -0.216],
        [-0.586, 0.773, -0.625, 1.53, -0.082, -1.151, -0.632, 1.189],
        [-0.446, 0.624, -1.531, 0.488, 0.812, 0.55, 0.83, -0.928],
        [-1.59, -1.247, 0.894, 0.461, 0.862, -0.491, 0.868, -1.463],
        [0.48, -0.957, -0.351, 0.731, 0.951, -0.074, -0.267, 1.43],
        [1.121, -0.579, 0.385, -0.111, 1.061, 0.556, 0.535, 0.201],
        [-0.424, 1.201, 0.521, -2.182, -0.262, 0.379, -0.619, -0.8],
        [-0.516, 0.46, -0.833, 0.476, 1.459, 1.053, 1.09, -0.097],
        [1.289, 0.135, 0.991, -1.008, 1.354, -0.464, 0.144, 1.159],
        [0.111, -0.358, -0.053, 1.192, 1.206, 0.763, -0.523, -0.304],
        [0.749, 0.835, -0.615, -0.603, 0.78, 1.171, 0.17, -1.093],
        [1.663, 0.123, 0.544, -2.054, -0.643, -0.119, 0.373, -0.823],
        [-1.473, -1.588, -0.344, 0.32, 0.274, -1.69, -0.687, -0.087],
        [0.991, 0.555, 0.257, -1.663, 1.073, -0.093, 0.208, -0.671],
        [-0.209, -0.344, -0.412, -0.884, 0.656, 0.882, -0.542, -0.832],
        [-0.822, -0.312, 1.393, -0.146, 1.79, -1.259, -1.087, -0.786],
        [-0.862, 0.309, 1.704, -0.735, 0.328, 1.3, 2.36, 0.201],
        [0.967, 1.306, 0.097, 0.562, -0.343, -0.868, -0.578, 1.145],
        [1.331, 0.257, -1.193, 1.228, 0.014, 1.494, 0.118, -1.116],
        [-0.259, -0.636, 1.59, -2.217, -0.559, -0.285, -1.99, 0.446],
        [0.633, 0.864, 0.848, -0.069, 0.956, -0.412, 0.058, 0.245],
        [0.1, 0.534, -0.619, -0.094, -0.552, 0.094, 0.335, -0.714]
    ]
}
#[cfg(test)]
fn mauchly_p8_aniso() -> Array2<f64> {
    array![
        [-0.04, -5.032, 0.772, 0.964, 0.644, -1.04, 0.035, 0.337],
        [0.195, -2.436, 0.184, 0.98, -0.118, -3.595, -0.527, -1.008],
        [0.277, -1.404, 0.261, -1.776, 0.726, 0.135, -0.341, 1.045],
        [0.151, 3.16, 0.327, 0.988, -0.487, 0.93, 0.602, -0.623],
        [0.546, -0.784, -0.145, -1.124, -1.081, -1.325, 0.227, -1.977],
        [-0.4, 0.828, -0.119, 1.474, -0.811, 3.5, 0.475, 0.374],
        [-0.751, 6.944, -0.08, 0.976, -0.988, -3.61, 0.218, -1.401],
        [0.418, 6.836, -0.429, -0.626, 0.813, -1.885, 0.472, 0.139],
        [-1.698, -10.4, -0.087, 1.736, -0.881, 5.9, -0.975, 0.6],
        [-0.233, -0.64, -0.119, -1.406, -0.134, -5.73, 0.522, -1.208],
        [0.552, -4.384, -0.408, 1.174, 0.32, 0.19, 1.042, -0.779],
        [0.912, 1.244, 0.509, -2.168, -0.376, -2.68, -0.535, -1.519],
        [-0.253, -1.212, -0.281, -0.518, -1.734, 6.925, 0.287, 0.175],
        [0.688, -1.476, -0.203, -1.154, -0.776, -2.365, 0.617, -0.509],
        [1.358, 1.576, 0.561, -1.078, -0.731, -3.21, -1.309, 0.727],
        [0.437, 0.428, 0.025, 1.848, -0.901, 1.69, 0.212, 0.775],
        [1.462, 1.876, -0.232, 1.07, -0.255, 0.39, -0.605, -0.276],
        [-0.046, -1.132, 0.153, 3.666, -0.024, -4.365, -0.167, 1.136],
        [0.1, 4.056, 0.065, 2.012, -0.391, 6.62, 0.156, 0.624],
        [1.422, -8.576, 0.425, 4.88, -0.18, -2.56, -0.094, 0.703],
        [-0.086, -4.76, -0.299, -3.346, -0.721, -4.88, -1.012, 0.299],
        [-0.162, 1.912, -0.65, 1.654, 1.454, -2.745, -0.911, -2.113],
        [0.825, -0.912, 0.083, -0.626, -1.809, -3.415, -0.132, -1.012],
        [0.128, -3.576, 0.229, -4.31, 0.278, -0.705, 0.458, 1.211],
        [0.481, 0.624, -0.212, 1.946, -0.008, 1.64, -0.094, 0.115],
        [-0.714, 10.1, 0.047, -0.854, -0.455, 1.655, -0.28, 0.738],
        [0.035, 1.104, 0.333, 0.644, 0.408, 2.765, 0.831, -0.086],
        [1.228, 2.996, 0.149, -2.428, 0.188, -6.925, -0.359, -0.285],
        [-0.503, -5.4, 0.27, -0.476, 1.315, -0.095, -1.099, 1.395],
        [0.933, 6.592, -0.105, -4.206, 0.1, -5.62, -0.561, -1.144],
        [-1.263, 3.852, -0.352, -4.69, 1.706, -4.375, -0.742, 0.782],
        [0.169, -6.948, 0.266, 1.518, 0.305, -9.49, -0.062, -1.975],
        [0.103, 2.02, 0.235, -1.914, 1.324, -1.255, -0.232, -0.841],
        [0.385, 2.06, -0.039, -1.63, 1.263, 1.05, 0.476, 0.533],
        [0.081, -2.876, -0.188, -0.798, -2.569, -3.55, 0.511, 0.039],
        [-1.476, 1.476, -0.14, 1.996, -0.279, -4.57, 0.052, -0.354],
        [0.567, -2.644, 0.359, -0.654, -1.312, -3.285, -0.275, 0.847],
        [0.396, -0.304, 0.249, 0.714, 0.919, -1.955, 0.871, -1.943],
        [-1.335, 0.072, 0.236, 2.882, 0.238, 0.43, 0.233, 0.243],
        [-0.012, -4.864, -0.244, -0.056, -1.477, -0.355, 0.583, -0.363],
        [-1.052, -5.852, -0.242, 0.116, 0.819, -0.72, 0.238, 0.488],
        [-0.286, -3.092, 0.404, 1.134, 1.328, -2.61, -0.234, 0.175],
        [-0.46, -4.856, -0.232, -2.622, -0.327, -10.32, 0.257, 0.616],
        [-1.99, -2.104, -0.022, -2.588, -0.112, 1.695, -0.401, 0.747],
        [0.048, -5.152, -0.291, 2.368, 1.319, 0.985, 0.767, -1.363],
        [1.622, 6.688, -0.098, -0.3, -1.089, 14.14, -0.002, -0.3],
        [-0.801, -2.292, -0.175, 1.958, 0.602, -4.03, 0.1, -0.795],
        [0.135, -11.12, 0.524, 0.628, -0.893, 4.755, 0.055, -0.327],
        [1.739, 1.272, 0.222, 2.654, 0.436, -0.045, -0.088, -1.056],
        [0.789, -7.16, 0.222, 2.14, 0.682, 0.045, -0.498, 0.429],
        [1.286, 2.52, 0.267, -1.364, -0.582, 2.715, -1.21, -0.686],
        [-1.533, -6.736, 0.178, 1.824, 0.168, -1.545, -0.648, -0.027],
        [-0.719, 3.404, -0.444, -1.184, 1.432, -5.37, 0.336, -0.429],
        [-3.184, 0.392, 0.008, -2.682, 0.284, 5.82, -0.11, 0.412],
        [-0.916, 5.58, -0.028, 0.198, -1.22, -2.885, 0.67, 0.371],
        [-0.887, -7.252, -0.619, 1.208, -1.007, -1.29, 0.997, -1.316],
        [-0.774, 4.256, 0.04, 2.148, 1.049, -3.145, -0.268, 0.826],
        [0.177, -0.832, 0.286, 0.876, -2.022, 10.045, 0.775, -0.877],
        [0.964, -2.48, -0.735, 0.346, 0.819, 6.905, -0.67, 0.818],
        [-0.236, 1.444, -0.049, 0.14, -1.469, 4.07, -0.291, 0.452],
        [-0.603, 2.604, 0.233, -0.098, -0.881, -2.955, 0.119, 1.08],
        [0.19, 0.34, 0.223, -3.868, -0.384, 3.5, 0.17, 0.249],
        [0.821, -6.164, 0.124, 0.278, -2.822, 3.895, -0.727, -0.15],
        [0.423, -1.928, -0.1, -0.518, -0.944, -1.96, -1.058, 0.785],
        [-1.015, -4.128, 0.057, -0.594, -1.223, -4.91, 0.696, -0.19],
        [-1.062, -1.6, 0.037, -0.788, 0.479, -1.91, 1.047, 2.025],
        [-0.197, -7.688, -0.591, -2.04, 1.636, 0.255, 0.5, 1.065],
        [0.357, 2.428, 0.623, -1.802, 0.652, 5.815, 0.778, 0.509],
        [-0.278, 5.024, 0.352, -4.132, -2.23, -0.34, 0.928, -1.205],
        [0.481, 1.292, 0.265, -1.874, -1.216, -9.83, -0.23, -0.124],
        [-0.704, 1.612, 0.006, 1.214, -0.83, -2.01, -0.011, -1.14],
        [-2.212, 1.884, -0.071, 3.414, 0.047, -6.215, 0.73, 0.741],
        [-0.298, 5.42, 0.152, 0.604, -0.482, -8.36, 0.355, -0.026],
        [0.873, 0.36, 0.336, 1.202, 0.502, 1.185, 0.079, -1.083],
        [-2.339, -2.204, -0.223, 0.568, -0.664, 8.04, 0.235, -0.817],
        [-0.442, -2.904, 0.114, 1.238, 1.699, -11.08, -0.11, -0.263],
        [-1.278, -1.76, 0.017, 1.502, -0.677, 0.425, 1.056, -0.289],
        [0.516, 0.868, 0.473, -4.754, -1.221, -8.14, -0.096, 0.013],
        [0.989, 2.168, -0.437, 0.168, 0.428, -3.715, 0.521, 0.262],
        [1.566, -3.6, 0.301, 0.442, 0.941, 2.14, -0.082, -0.593]
    ]
}
#[test]
#[allow(clippy::excessive_precision)]
fn test_mauchly_sphericity_pvalue_matches_scipy_chi2_sf() {
    // (data, expected W, expected chi2 statistic, df, expected p)
    #[allow(clippy::type_complexity)]
    let cases: Vec<(Array2<f64>, f64, f64, usize, f64)> = vec![
        (
            mauchly_p3(),
            0.6970117425359861,
            6.396889651886818,
            5,
            0.26949188837193485482,
        ),
        (
            mauchly_p4_aniso(),
            0.029833342693252125,
            96.29085990158367,
            9,
            8.8319032008140083282e-17,
        ),
        (
            mauchly_p8(),
            0.6514837323029894,
            24.049722587189066,
            35,
            0.91853309780096474092,
        ),
        (
            mauchly_p8_aniso(),
            1.975144339095519e-05,
            824.6076184495697,
            35,
            1.4957455519185595798e-150,
        ),
    ];
    for (idx, (x, w_expected, _chi2, df_expected, p_expected)) in cases.iter().enumerate() {
        let result = mauchly_sphericity_test(&x.view(), 0.05).expect("mauchly failed");
        assert_eq!(result.degrees_of_freedom, Some(*df_expected));
        assert_rel_close(
            result.statistic,
            *w_expected,
            1e-9,
            &format!("mauchly W {idx}"),
        );
        assert_rel_close(
            result.p_value,
            *p_expected,
            1e-12,
            &format!("mauchly p {idx}"),
        );
    }
}
#[cfg(test)]
fn mardia_p2() -> Array2<f64> {
    array![
        [-1.232, 0.267],
        [-0.007, 0.502],
        [-1.327, 1.108],
        [0.094, -1.171],
        [-1.358, -1.307],
        [-0.718, 1.186],
        [0.895, -0.544],
        [-0.547, 1.93],
        [0.903, -0.803],
        [-0.15, -0.43],
        [0.152, 0.879],
        [-0.275, 0.369],
        [0.568, 0.784],
        [-0.63, -0.222],
        [1.972, -0.186],
        [0.03, 0.441],
        [-0.577, -0.39],
        [1.678, 1.296],
        [-1.103, 0.065],
        [-1.289, -1.532],
        [0.003, 1.525],
        [-0.082, 1.47],
        [-1.057, 0.136],
        [0.081, 0.086],
        [0.993, 0.573],
        [-0.549, -1.351],
        [-0.554, -0.021],
        [-0.551, -1.525],
        [-1.764, 0.811],
        [0.256, -0.586]
    ]
}
#[cfg(test)]
fn mardia_p4() -> Array2<f64> {
    array![
        [0.305, -1.04, 0.75, 0.941],
        [-1.951, -1.302, 0.128, -0.316],
        [-0.017, -0.853, 0.879, 0.778],
        [0.066, 1.127, 0.468, -0.859],
        [0.369, -0.959, 0.878, -0.05],
        [-0.185, -0.681, 1.223, -0.155],
        [-0.428, -0.352, 0.532, 0.365],
        [0.413, 0.431, 2.142, -0.406],
        [-0.512, -0.814, 0.616, 1.129],
        [-0.114, -0.84, -0.824, 0.651],
        [0.743, 0.543, -0.666, 0.232],
        [0.117, 0.219, 0.871, 0.224],
        [0.679, 0.068, 0.289, 0.631],
        [-1.457, -0.32, -0.47, -0.639],
        [-0.275, 1.495, -0.866, 0.968],
        [-1.683, -0.335, 0.163, 0.586],
        [0.711, 0.793, -0.349, -0.462],
        [0.858, -0.191, -1.276, -1.133],
        [-0.919, 0.497, 0.142, 0.69],
        [-0.427, 0.159, 0.626, -0.309],
        [0.457, -0.662, -0.363, -0.382],
        [-1.196, 0.487, -0.469, 0.012],
        [0.481, 0.447, 0.665, -0.098],
        [-0.423, -0.08, -1.687, -1.447],
        [-1.323, -0.997, 0.4, -0.905],
        [-0.378, 1.299, -0.356, 0.738],
        [-0.934, -0.205, -0.95, -0.339],
        [0.84, -1.727, 0.434, 0.238],
        [-0.594, -1.446, 0.072, -0.529],
        [0.233, 0.022, 1.602, -0.239],
        [-1.023, 0.179, 0.22, 1.359],
        [0.835, 0.357, 1.463, -1.189],
        [-0.64, -0.927, -0.39, -1.377],
        [0.635, -0.222, -1.471, -1.016],
        [0.314, 0.838, 1.997, 2.914],
        [0.414, -0.99, -2.132, 0.268],
        [-0.813, -0.415, -0.612, -0.141],
        [1.066, 0.157, -0.159, -1.036],
        [-1.675, -0.486, -0.054, 1.768],
        [0.13, 0.983, -0.499, -1.185]
    ]
}
#[cfg(test)]
fn mardia_p6() -> Array2<f64> {
    array![
        [0.244, 0.678, -0.586, -0.909, -1.992, 0.972],
        [0.017, 0.206, -0.784, 1.226, 0.943, -0.122],
        [-0.556, -0.357, -0.799, 0.027, -0.616, 0.586],
        [-0.359, -0.354, 1.537, -0.726, -1.568, 0.366],
        [-2.078, 0.264, 0.982, 0.07, 0.009, -2.051],
        [0.555, 0.396, -1.172, 1.913, -1.224, -1.679],
        [-1.811, 0.026, 0.338, 0.441, -0.337, -0.813],
        [0.843, -0.898, -1.21, 1.401, 0.178, 0.471],
        [0.626, -0.572, -0.533, 0.641, -0.617, 0.336],
        [-0.089, -1.194, 0.966, -1.289, 0.233, 0.067],
        [1.267, -1.12, -0.543, -0.1, 0.181, 0.868],
        [0.311, 0.025, 1.028, 2.096, -1.356, -0.006],
        [0.76, 0.086, 1.435, -0.334, -1.014, 0.871],
        [-2.773, -0.476, 2.366, 0.026, 0.358, -0.952],
        [-0.023, -0.142, 1.858, -1.01, -2.762, 0.407],
        [1.55, -0.689, -1.824, -1.073, 0.434, -0.562],
        [0.042, -2.358, -0.52, 0.788, -0.265, -1.024],
        [1.052, 0.987, -0.465, -0.742, 1.278, -0.55],
        [-0.163, 1.801, 0.187, -0.495, -1.976, 0.035],
        [-0.087, -0.624, 0.926, -1.291, -1.583, -0.788],
        [-0.054, -1.53, -1.209, -0.878, -0.091, -0.77],
        [0.906, -2.288, 0.321, -0.683, 0.373, 1.883],
        [-0.163, 0.103, 0.742, -1.421, 0.568, 0.722],
        [-0.229, 0.561, 0.037, -0.855, -1.406, 0.89],
        [1.69, -0.877, 0.278, -1.303, -0.559, -0.584],
        [-1.227, -0.161, 0.906, 0.476, -0.601, 1.34],
        [0.137, 1.722, -1.386, 2.94, -0.254, -1.259],
        [-1.142, 0.858, 0.831, 0.738, 0.535, -1.2],
        [-0.216, -2.385, -0.946, 0.6, -1.947, 2.308],
        [1.201, -1.209, 0.663, 0.496, -0.198, 0.531],
        [-0.324, -0.075, 0.495, 0.43, 0.291, 0.313],
        [0.938, 0.763, -1.206, -0.774, 1.448, 1.551],
        [0.548, -0.282, 0.815, 0.678, -1.55, 0.066],
        [-1.402, -0.46, 0.032, 1.72, -2.116, -0.356],
        [0.682, 0.667, 0.851, -0.994, -0.129, -0.463],
        [1.31, -0.138, 0.018, 0.191, -1.309, 0.518],
        [-1.105, 0.183, -0.725, 1.198, 0.038, 1.931],
        [-2.234, 1.372, 0.86, 0.293, 2.207, -1.428],
        [0.213, 1.247, 0.607, -0.379, 0.648, -0.415],
        [-0.341, -0.662, 1.054, 0.312, 2.516, 0.847],
        [-1.483, 0.803, -1.089, -0.276, 0.141, -1.09],
        [-0.505, -0.674, 0.141, -0.074, -0.104, 1.706],
        [0.542, 0.433, 1.097, 1.862, 1.398, -1.055],
        [0.528, 0.774, 0.964, -0.141, 0.072, -0.886],
        [-0.369, -1.166, 1.274, -0.519, -0.933, 0.295],
        [0.107, -0.686, 0.377, -0.626, 0.51, -0.027],
        [0.217, -0.381, -0.669, 0.255, -1.571, 1.385],
        [-0.456, 2.077, 0.672, -0.093, -0.603, 0.519],
        [0.463, 0.431, 0.84, 0.121, 1.145, -0.767],
        [-0.203, 0.62, -0.78, 0.043, 1.535, 0.106],
        [-0.47, 1.129, -1.136, -0.332, 1.066, -0.77],
        [0.258, -0.07, 1.567, -1.422, -0.541, -0.325],
        [0.374, 0.552, 0.423, 1.419, 0.672, -1.281],
        [-1.445, -0.537, -0.526, -0.437, 1.049, -0.631],
        [1.109, 1.149, 0.031, -0.521, 1.288, -0.846],
        [0.479, 0.273, 1.297, 0.359, 0.021, 1.055],
        [-0.38, 0.562, 0.133, 0.035, -1.482, -0.004],
        [-1.011, 0.53, 2.37, -0.226, 0.916, 1.009],
        [-1.152, 0.708, -0.315, -0.44, 0.82, -0.556],
        [-0.509, 0.758, 1.29, 0.067, 0.667, -1.418]
    ]
}
#[cfg(test)]
fn mardia_t2_p3() -> Array2<f64> {
    array![
        [2.076, 0.315, 2.749],
        [-0.743, -0.389, 0.251],
        [0.314, 0.125, 0.202],
        [1.822, -2.679, 0.826],
        [0.674, -0.27, -0.103],
        [0.168, -0.7, 1.277],
        [1.037, 1.185, -1.549],
        [0.038, -3.676, -0.684],
        [1.045, -0.14, 0.43],
        [-2.238, -0.499, 0.597],
        [-2.684, 0.063, 0.311],
        [-2.499, -0.329, -1.429],
        [0.437, 1.051, -1.139],
        [-0.847, -1.912, 0.812],
        [0.794, -3.028, 1.289],
        [1.591, 4.831, -0.79],
        [-1.51, -0.054, 0.326],
        [-3.196, -3.919, 7.561],
        [0.925, -0.4, 0.712],
        [2.565, 2.68, -3.044],
        [-1.144, 0.102, 0.938],
        [0.979, -0.008, 0.023],
        [0.299, -0.249, 1.071],
        [1.054, -0.125, -0.586],
        [1.299, 0.762, -1.942],
        [-2.264, -0.08, -0.143],
        [0.868, 0.173, 0.384],
        [-0.3, -0.364, 0.5],
        [-0.28, -0.022, 0.665],
        [3.153, -1.038, 0.926],
        [0.375, 0.494, -0.955],
        [-4.892, 3.042, -0.097],
        [-1.117, -1.806, 1.571],
        [-0.939, -1.274, -1.385],
        [0.03, 0.49, -0.079],
        [-0.003, 1.055, -4.462],
        [-0.613, 0.734, -0.839],
        [0.4, 0.496, 0.874],
        [-1.842, -3.191, -0.67],
        [1.141, -3.92, 0.334],
        [-0.698, 2.542, 1.302],
        [-2.573, 2.74, -2.629],
        [1.356, 0.463, 0.451],
        [-1.103, 4.898, 0.603],
        [-0.848, 9.79, -0.377],
        [-0.022, -3.052, 1.02],
        [0.803, 0.037, -1.255],
        [0.125, -2.088, -3.448],
        [2.424, -1.316, 0.937],
        [0.749, 0.201, 0.375]
    ]
}
#[test]
#[allow(clippy::excessive_precision)]
fn test_mardia_pvalues_match_scipy() {
    // (data, expected skewness chi2, df, expected skewness p, expected kurtosis z, expected kurtosis p)
    #[allow(clippy::type_complexity)]
    let cases: Vec<(Array2<f64>, f64, usize, f64, f64, f64)> = vec![
        (
            mardia_p2(),
            1.8346960500492104,
            4,
            0.76612875895396027075,
            -1.1455637087725101,
            0.25197572062965371098,
        ),
        (
            mardia_p4(),
            17.13811691154744,
            20,
            0.64398777826847657322,
            -1.2433153141498325,
            0.21375166312057000864,
        ),
        (
            mardia_p6(),
            47.586895353381465,
            56,
            0.78077179420591702124,
            -1.4311413444349788,
            0.15238971008111368521,
        ),
        (
            mardia_t2_p3(),
            39.70049473529525,
            10,
            0.00001913074901740184268,
            6.726568251805732,
            1.7371118658149404819e-11,
        ),
    ];
    for (idx, (x, chi_expected, df_expected, p_skew, z_expected, p_kurt)) in
        cases.iter().enumerate()
    {
        let (skew, kurt) = mardia_normality_test(&x.view(), 0.05).expect("mardia failed");
        assert_eq!(skew.degrees_of_freedom, Some(*df_expected));
        assert_rel_close(
            skew.statistic,
            *chi_expected,
            1e-9,
            &format!("mardia chi2 {idx}"),
        );
        assert_rel_close(
            skew.p_value,
            *p_skew,
            1e-12,
            &format!("mardia skew p {idx}"),
        );
        assert_rel_close(
            kurt.statistic,
            *z_expected,
            1e-9,
            &format!("mardia z {idx}"),
        );
        assert_rel_close(
            kurt.p_value,
            *p_kurt,
            1e-12,
            &format!("mardia kurtosis p {idx}"),
        );
    }
}
