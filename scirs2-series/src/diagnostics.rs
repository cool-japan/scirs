//! Model diagnostics and validation tools for time series models
//!
//! Implements various diagnostic tests and residual analysis

use scirs2_core::ndarray::ArrayStatCompat;
use scirs2_core::ndarray::{Array1, ArrayBase, Data, Ix1, ScalarOperand};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};

use crate::error::{Result, TimeSeriesError};
use crate::utils::{autocorrelation, partial_autocorrelation};
use statrs::statistics::Statistics;

/// Residual diagnostics for time series models
#[derive(Debug, Clone)]
pub struct ResidualDiagnostics<F> {
    /// Residuals
    pub residuals: Array1<F>,
    /// Standardized residuals
    pub standardized_residuals: Array1<F>,
    /// Mean of residuals
    pub mean: F,
    /// Standard deviation of residuals
    pub std_dev: F,
    /// Skewness
    pub skewness: F,
    /// Kurtosis
    pub kurtosis: F,
    /// Ljung-Box test results
    pub ljung_box: LjungBoxTest<F>,
    /// Jarque-Bera test for normality
    pub jarque_bera: JarqueBeraTest<F>,
    /// ACF of residuals
    pub acf: Array1<F>,
    /// PACF of residuals
    pub pacf: Array1<F>,
}

/// Ljung-Box test for autocorrelation
#[derive(Debug, Clone)]
pub struct LjungBoxTest<F> {
    /// Test statistic
    pub statistic: F,
    /// P-value
    pub p_value: F,
    /// Degrees of freedom
    pub df: usize,
    /// Number of lags tested
    pub lags: usize,
    /// Whether residuals are white noise
    pub is_white_noise: bool,
}

/// Jarque-Bera test for normality
#[derive(Debug, Clone)]
pub struct JarqueBeraTest<F> {
    /// Test statistic
    pub statistic: F,
    /// P-value
    pub p_value: F,
    /// Whether residuals are normal
    pub is_normal: bool,
}

/// ARCH test for heteroskedasticity
#[derive(Debug, Clone)]
pub struct ArchTest<F> {
    /// Test statistic
    pub statistic: F,
    /// P-value
    pub p_value: F,
    /// Number of lags
    pub lags: usize,
    /// Whether there is ARCH effect
    pub has_arch_effect: bool,
}

/// Model validation results
#[derive(Debug, Clone)]
pub struct ModelValidation<F> {
    /// In-sample fit statistics
    pub in_sample: FitStatistics<F>,
    /// Out-of-sample statistics (if available)
    pub out_of_sample: Option<FitStatistics<F>>,
    /// Cross-validation results
    pub cross_validation: Option<CrossValidationResults<F>>,
}

/// Fit statistics
#[derive(Debug, Clone)]
pub struct FitStatistics<F> {
    /// Mean Absolute Error
    pub mae: F,
    /// Mean Squared Error
    pub mse: F,
    /// Root Mean Squared Error
    pub rmse: F,
    /// Mean Absolute Percentage Error
    pub mape: Option<F>,
    /// Symmetric Mean Absolute Percentage Error
    pub smape: Option<F>,
    /// R-squared
    pub r2: F,
    /// Adjusted R-squared
    pub adj_r2: F,
}

/// Cross-validation results
#[derive(Debug, Clone)]
pub struct CrossValidationResults<F> {
    /// Average MAE across folds
    pub avg_mae: F,
    /// Average RMSE across folds
    pub avg_rmse: F,
    /// Average MAPE across folds
    pub avg_mape: Option<F>,
    /// MAE for each fold
    pub fold_mae: Vec<F>,
    /// RMSE for each fold
    pub fold_rmse: Vec<F>,
}

/// Perform residual diagnostics
#[allow(dead_code)]
pub fn residual_diagnostics<S, F>(
    residuals: &ArrayBase<S, Ix1>,
    max_lag: Option<usize>,
    alpha: F,
) -> Result<ResidualDiagnostics<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Debug + Display + ScalarOperand,
{
    scirs2_core::validation::checkarray_finite(residuals, "residuals")?;

    if residuals.len() < 4 {
        return Err(TimeSeriesError::InvalidInput(
            "Need at least 4 residuals for diagnostics".to_string(),
        ));
    }

    // Basic statistics
    let mean = residuals.mean_or(F::zero());
    let variance = residuals
        .mapv(|x| (x - mean) * (x - mean))
        .mean()
        .unwrap_or(F::zero());
    let std_dev = scirs2_core::numeric::Float::sqrt(variance);

    // Standardized residuals
    let standardized_residuals = if std_dev > F::zero() {
        residuals.mapv(|x| (x - mean) / std_dev)
    } else {
        residuals.to_owned()
    };

    // Skewness and kurtosis
    let (skewness, kurtosis) = calculate_moments(&standardized_residuals)?;

    // ACF and PACF
    let lag_max = max_lag.unwrap_or((residuals.len() as f64).sqrt() as usize);
    let acf = autocorrelation(&residuals.to_owned(), Some(lag_max))?;
    let pacf = partial_autocorrelation(&residuals.to_owned(), Some(lag_max))?;

    // Ljung-Box test
    let ljung_box = ljung_box_test(residuals, lag_max, alpha)?;

    // Jarque-Bera test
    let jarque_bera = jarque_bera_test(&standardized_residuals, alpha)?;

    Ok(ResidualDiagnostics {
        residuals: residuals.to_owned(),
        standardized_residuals,
        mean,
        std_dev,
        skewness,
        kurtosis,
        ljung_box,
        jarque_bera,
        acf,
        pacf,
    })
}

/// Calculate skewness and kurtosis
#[allow(dead_code)]
fn calculate_moments<S, F>(data: &ArrayBase<S, Ix1>) -> Result<(F, F)>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Display,
{
    let n = F::from(data.len()).expect("Operation failed");
    let mean = data.mean_or(F::zero());

    let mut m2 = F::zero();
    let mut m3 = F::zero();
    let mut m4 = F::zero();

    for &x in data.iter() {
        let diff = x - mean;
        let diff2 = diff * diff;
        m2 = m2 + diff2;
        m3 = m3 + diff2 * diff;
        m4 = m4 + diff2 * diff2;
    }

    m2 = m2 / n;
    m3 = m3 / n;
    m4 = m4 / n;

    let skewness = m3 / m2.powf(F::from(1.5).expect("Failed to convert constant to float"));
    let kurtosis = m4 / (m2 * m2) - F::from(3.0).expect("Failed to convert constant to float"); // Excess kurtosis

    Ok((skewness, kurtosis))
}

/// Ljung-Box test for autocorrelation
#[allow(dead_code)]
pub fn ljung_box_test<S, F>(
    residuals: &ArrayBase<S, Ix1>,
    lags: usize,
    alpha: F,
) -> Result<LjungBoxTest<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Debug + Display + ScalarOperand,
{
    scirs2_core::validation::checkarray_finite(residuals, "residuals")?;

    let n = residuals.len();
    if lags >= n {
        return Err(TimeSeriesError::InvalidInput(
            "Number of lags exceeds residual length".to_string(),
        ));
    }

    // Calculate autocorrelations
    let acf = autocorrelation(&residuals.to_owned(), Some(lags))?;

    // Ljung-Box statistic
    let mut statistic = F::zero();
    for k in 1..=lags {
        let rk = acf[k];
        statistic = statistic + rk * rk / F::from(n - k).expect("Failed to convert to float");
    }
    statistic = F::from(n * (n + 2)).expect("Operation failed") * statistic;

    // Calculate p-value using chi-squared distribution
    let df = lags;
    let p_value = chi_squared_pvalue(statistic, df)?;

    let is_white_noise = p_value > alpha;

    Ok(LjungBoxTest {
        statistic,
        p_value,
        df,
        lags,
        is_white_noise,
    })
}

/// Jarque-Bera test for normality
#[allow(dead_code)]
pub fn jarque_bera_test<S, F>(residuals: &ArrayBase<S, Ix1>, alpha: F) -> Result<JarqueBeraTest<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Display,
{
    let n = F::from(residuals.len()).expect("Operation failed");
    let (skewness, kurtosis) = calculate_moments(residuals)?;

    // Jarque-Bera statistic
    let statistic = n / F::from(6.0).expect("Failed to convert constant to float")
        * (skewness * skewness
            + kurtosis * kurtosis / F::from(4.0).expect("Failed to convert constant to float"));

    // P-value using chi-squared distribution with 2 df
    let p_value = chi_squared_pvalue(statistic, 2)?;

    let is_normal = p_value > alpha;

    Ok(JarqueBeraTest {
        statistic,
        p_value,
        is_normal,
    })
}

/// ARCH test for heteroskedasticity
#[allow(dead_code)]
pub fn arch_test<S, F>(residuals: &ArrayBase<S, Ix1>, lags: usize, alpha: F) -> Result<ArchTest<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Debug + Display + ScalarOperand,
{
    scirs2_core::validation::checkarray_finite(residuals, "residuals")?;

    let n = residuals.len();
    if lags >= n {
        return Err(TimeSeriesError::InvalidInput(
            "Number of lags exceeds residual length".to_string(),
        ));
    }

    // LM = (n - lags) R² of the regression of the squared residuals on a
    // constant and their own lags (Engle's test); one implementation serves
    // the whole crate.
    let statistic = if lags == 0 {
        F::zero()
    } else {
        if n < lags + 2 {
            return Err(TimeSeriesError::InvalidInput(
                "ARCH test needs at least lags + 2 residuals".to_string(),
            ));
        }
        let values = residuals
            .iter()
            .map(|v| v.to_f64())
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| {
                TimeSeriesError::ComputationError(
                    "residuals are not representable as f64".to_string(),
                )
            })?;
        let lm = crate::volatility::arch_lm_statistic(&values, lags).ok_or_else(|| {
            TimeSeriesError::ComputationError("Failed to perform ARCH test regression".to_string())
        })?;
        F::from(lm).ok_or_else(|| {
            TimeSeriesError::ComputationError("ARCH statistic is not representable".to_string())
        })?
    };

    // P-value using chi-squared distribution
    let p_value = chi_squared_pvalue(statistic, lags)?;

    let has_arch_effect = p_value < alpha;

    Ok(ArchTest {
        statistic,
        p_value,
        lags,
        has_arch_effect,
    })
}

/// Calculate fit statistics
#[allow(dead_code)]
pub fn calculate_fit_statistics<S, F>(
    actual: &ArrayBase<S, Ix1>,
    predicted: &ArrayBase<S, Ix1>,
    n_params: Option<usize>,
) -> Result<FitStatistics<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Display,
{
    scirs2_core::validation::checkarray_finite(actual, "actual")?;
    scirs2_core::validation::checkarray_finite(predicted, "predicted")?;

    if actual.len() != predicted.len() {
        return Err(TimeSeriesError::InvalidInput(
            "Actual and predicted arrays must have same length".to_string(),
        ));
    }

    let n = actual.len();
    if n == 0 {
        return Err(TimeSeriesError::InvalidInput(
            "Empty arrays provided".to_string(),
        ));
    }

    // Calculate errors
    let errors = actual - predicted;
    let squared_errors = errors.mapv(|e| e * e);

    // Basic metrics
    let mae = errors.mapv(|e| e.abs()).mean().expect("Operation failed");
    let mse = squared_errors.mean().expect("Operation failed");
    let rmse = mse.sqrt();

    // MAPE and SMAPE (if no zeros in actual)
    let has_zeros = actual.iter().any(|&x| x == F::zero());
    let (mape, smape) = if !has_zeros {
        let mape = errors
            .iter()
            .zip(actual.iter())
            .map(|(e, a)| (*e / *a).abs())
            .fold(F::zero(), |acc, x| acc + x)
            / F::from(n).expect("Failed to convert to float");

        let smape = errors
            .iter()
            .zip(actual.iter())
            .zip(predicted.iter())
            .map(|((e, a), p)| {
                F::from(2.0).expect("Failed to convert constant to float") * e.abs()
                    / (a.abs() + p.abs())
            })
            .fold(F::zero(), |acc, x| acc + x)
            / F::from(n).expect("Failed to convert to float");

        (Some(mape), Some(smape))
    } else {
        (None, None)
    };

    // R-squared
    let y_mean = actual.mean().expect("Operation failed");
    let ss_tot = actual.mapv(|y| (y - y_mean) * (y - y_mean)).sum();
    let ss_res = squared_errors.sum();
    let r2 = if ss_tot > F::zero() {
        F::one() - ss_res / ss_tot
    } else {
        F::one()
    };

    // Adjusted R-squared
    let adj_r2 = if let Some(p) = n_params {
        let n_f = F::from(n).expect("Failed to convert to float");
        let p_f = F::from(p).expect("Failed to convert to float");
        F::one() - (F::one() - r2) * (n_f - F::one()) / (n_f - p_f - F::one())
    } else {
        r2
    };

    Ok(FitStatistics {
        mae,
        mse,
        rmse,
        mape,
        smape,
        r2,
        adj_r2,
    })
}

/// Perform time series cross-validation
#[allow(dead_code)]
pub fn time_series_cv<S, F, Model, Fit, Predict>(
    data: &ArrayBase<S, Ix1>,
    n_folds: usize,
    min_train_size: usize,
    forecast_horizon: usize,
    model: Model,
    fit: Fit,
    predict: Predict,
) -> Result<CrossValidationResults<F>>
where
    S: Data<Elem = F>,
    F: Float + FromPrimitive + Debug + Display,
    Model: Clone,
    Fit: Fn(&mut Model, &Array1<F>) -> Result<()>,
    Predict: Fn(&Model, usize, &Array1<F>) -> Result<Array1<F>>,
{
    scirs2_core::validation::checkarray_finite(data, "data")?;

    let n = data.len();
    if n < min_train_size + forecast_horizon {
        return Err(TimeSeriesError::InvalidInput(
            "Insufficient data for cross-validation".to_string(),
        ));
    }

    let fold_size = (n - min_train_size - forecast_horizon) / n_folds;
    if fold_size == 0 {
        return Err(TimeSeriesError::InvalidInput(
            "Too many _folds for available data".to_string(),
        ));
    }

    let mut fold_mae = Vec::new();
    let mut fold_rmse = Vec::new();
    let mut fold_mape = Vec::new();

    for fold in 0..n_folds {
        let train_end = min_train_size + fold * fold_size;
        let test_end = train_end + forecast_horizon;

        if test_end > n {
            break;
        }

        // Split data
        let train_data = data.slice(scirs2_core::ndarray::s![..train_end]).to_owned();
        let test_data = data
            .slice(scirs2_core::ndarray::s![train_end..test_end])
            .to_owned();

        // Fit model
        let mut fold_model = model.clone();
        fit(&mut fold_model, &train_data)?;

        // Make predictions
        let predictions = predict(&fold_model, forecast_horizon, &train_data)?;

        // Calculate metrics
        let stats = calculate_fit_statistics(&test_data, &predictions, None)?;
        fold_mae.push(stats.mae);
        fold_rmse.push(stats.rmse);
        if let Some(mape) = stats.mape {
            fold_mape.push(mape);
        }
    }

    // Calculate averages
    let avg_mae = fold_mae.iter().fold(F::zero(), |acc, x| acc + *x)
        / F::from(fold_mae.len()).expect("Operation failed");
    let avg_rmse = fold_rmse.iter().fold(F::zero(), |acc, x| acc + *x)
        / F::from(fold_rmse.len()).expect("Operation failed");
    let avg_mape = if !fold_mape.is_empty() {
        Some(
            fold_mape.iter().fold(F::zero(), |acc, x| acc + *x)
                / F::from(fold_mape.len()).expect("Operation failed"),
        )
    } else {
        None
    };

    Ok(CrossValidationResults {
        avg_mae,
        avg_rmse,
        avg_mape,
        fold_mae,
        fold_rmse,
    })
}

/// Chi-squared survival function `P(X > statistic)` for `df` degrees of freedom.
///
/// Exact (to near machine precision, including far tails) via the workspace
/// regularised incomplete gamma kernel. `statistic <= 0` or `df == 0` give
/// `1.0`.
#[allow(dead_code)]
fn chi_squared_pvalue<F>(statistic: F, df: usize) -> Result<F>
where
    F: Float + FromPrimitive + Display,
{
    let stat = statistic.to_f64().ok_or_else(|| {
        TimeSeriesError::ComputationError("chi-squared statistic is not representable".to_string())
    })?;
    let p = if stat <= 0.0 || df == 0 {
        1.0
    } else {
        scirs2_core::numeric::gammainc::chi2_sf(stat, df as f64)
    };
    F::from(p).ok_or_else(|| {
        TimeSeriesError::ComputationError("chi-squared p-value is not representable".to_string())
    })
}

/// Simple matrix solve using Gaussian elimination
#[allow(dead_code)]
fn matrix_solve<F>(a: &scirs2_core::ndarray::Array2<F>, b: &Array1<F>) -> Result<Array1<F>>
where
    F: Float + FromPrimitive + ScalarOperand,
{
    let n = a.shape()[0];
    if n != a.shape()[1] || n != b.len() {
        return Err(TimeSeriesError::InvalidInput(
            "Matrix dimensions mismatch".to_string(),
        ));
    }

    // Create augmented matrix [A | b]
    let mut aug = a.clone();
    let mut rhs = b.clone();

    // Forward elimination
    for i in 0..n {
        // Find pivot
        let mut max_row = i;
        for k in (i + 1)..n {
            if aug[[k, i]].abs() > aug[[max_row, i]].abs() {
                max_row = k;
            }
        }

        // Swap rows
        if max_row != i {
            for j in 0..n {
                let temp = aug[[i, j]];
                aug[[i, j]] = aug[[max_row, j]];
                aug[[max_row, j]] = temp;
            }
            let temp = rhs[i];
            rhs[i] = rhs[max_row];
            rhs[max_row] = temp;
        }

        // Check for singular matrix
        if aug[[i, i]].abs() < F::from(1e-10).expect("Failed to convert constant to float") {
            return Err(TimeSeriesError::ComputationError(
                "Matrix is singular".to_string(),
            ));
        }

        // Eliminate column
        for k in (i + 1)..n {
            let factor = aug[[k, i]] / aug[[i, i]];
            for j in i..n {
                aug[[k, j]] = aug[[k, j]] - factor * aug[[i, j]];
            }
            rhs[k] = rhs[k] - factor * rhs[i];
        }
    }

    // Back substitution
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum = sum - aug[[i, j]] * x[j];
        }
        x[i] = sum / aug[[i, i]];
    }

    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_residual_diagnostics() {
        let residuals = array![0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, -0.2];
        let result = residual_diagnostics(&residuals, None, 0.05);
        assert!(result.is_ok());

        let diag = result.expect("Operation failed");
        assert!(diag.mean.abs() < 0.1);
        assert!(diag.std_dev > 0.0);
    }

    #[test]
    fn test_ljung_box() {
        let residuals = array![0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, -0.2];
        let result = ljung_box_test(&residuals, 3, 0.05);
        assert!(result.is_ok());
    }

    #[test]
    fn test_fit_statistics() {
        let actual = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let predicted = array![1.1, 2.1, 2.9, 3.9, 5.1];

        let result = calculate_fit_statistics(&actual, &predicted, Some(2));
        assert!(result.is_ok());

        let stats = result.expect("Operation failed");
        assert!(stats.mae > 0.0);
        assert!(stats.rmse > 0.0);
        assert!(stats.r2 > 0.9);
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

    #[test]
    fn chi_squared_pvalue_matches_mpmath_reference() {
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
            let p = chi_squared_pvalue(stat, df).expect("p-value");
            assert_rel_close(p, expected, &format!("Q(stat={stat}, df={df})"));
        }
    }

    #[test]
    fn chi_squared_pvalue_degenerate_arguments() {
        assert_eq!(chi_squared_pvalue(0.0_f64, 3).expect("p-value"), 1.0);
        assert_eq!(chi_squared_pvalue(-2.0_f64, 3).expect("p-value"), 1.0);
        assert_eq!(chi_squared_pvalue(1.5_f64, 0).expect("p-value"), 1.0);
    }

    #[test]
    fn ljung_box_test_p_value_matches_scipy_chi2_sf() {
        // (autocorrelated?, lags, pinned statistic, chi2.sf(statistic, lags)).
        // The reference is the mpmath/SciPy survival function of the statistic
        // returned by `ljung_box_test` itself.
        let rows: [(bool, usize, f64, f64); 4] = [
            (false, 3, 2.9670949601030503, 0.39672635952380514),
            (false, 12, 8.569572534950458, 0.7391882399911586),
            (false, 40, 36.34251799582663, 0.6356622883628265),
            (true, 10, 231.9716987691239, 3.3151277695293047e-44),
        ];
        for (autocorrelated, lags, ref_stat, ref_p) in rows {
            let mut state = 4242_u64;
            let mut prev = 0.0_f64;
            let series: Vec<f64> = (0..300)
                .map(|_| {
                    let z = pseudo_normal(&mut state);
                    prev = if autocorrelated { 0.7 * prev + z } else { z };
                    prev
                })
                .collect();
            let result = ljung_box_test(&Array1::from(series), lags, 0.05).expect("ljung_box_test");
            assert_rel_close(result.statistic, ref_stat, "pinned statistic");
            assert_rel_close(result.p_value, ref_p, "ljung_box_test p-value");
        }
    }

    #[test]
    fn jarque_bera_test_p_value_matches_scipy_chi2_sf() {
        // (skewed?, n, pinned statistic, chi2.sf(statistic, 2)).
        let rows: [(bool, usize, f64, f64); 3] = [
            (false, 200, 0.3370635626074986, 0.8449044108285139),
            (true, 60, 104.67829357832483, 1.859505049140025e-23),
            (true, 150, 166.9741384944495, 5.5211114715122945e-37),
        ];
        for (skewed, n, ref_stat, ref_p) in rows {
            let mut state = 31337_u64;
            let series: Vec<f64> = (0..n)
                .map(|_| {
                    if skewed {
                        -(1.0 - pseudo_uniform(&mut state)).ln()
                    } else {
                        pseudo_normal(&mut state)
                    }
                })
                .collect();
            let result = jarque_bera_test(&Array1::from(series), 0.05).expect("jarque_bera_test");
            assert_rel_close(result.statistic, ref_stat, "pinned statistic");
            assert_rel_close(result.p_value, ref_p, "jarque_bera_test p-value");
        }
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
    fn arch_test_matches_textbook_lm_statistic() {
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
            let mut state = 20240607_u64;
            let series: Vec<f64> = (0..600)
                .map(|t| {
                    let z = pseudo_normal(&mut state);
                    if strong {
                        z * (1.5 * (2.0 * std::f64::consts::PI * t as f64 / 150.0).sin()).exp()
                    } else {
                        z
                    }
                })
                .collect();
            let result = arch_test(&Array1::from(series.clone()), lags, 0.05).expect("arch_test");
            assert_rel_within(result.statistic, ref_stat, 1e-10, "arch_test statistic");
            assert_rel_within(result.p_value, ref_p, 1e-8, "arch_test p-value");
            assert_eq!(result.has_arch_effect, strong);

            // The statistic does not depend on the unit of the residuals.
            let scaled: Vec<f64> = series.iter().map(|v| v * 1e-6).collect();
            let result = arch_test(&Array1::from(scaled), lags, 0.05).expect("arch_test");
            assert_rel_within(
                result.statistic,
                ref_stat,
                1e-10,
                "arch_test statistic, scaled",
            );
        }
    }
}
