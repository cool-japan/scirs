//! Masked array statistics
//!
//! This module provides statistical functions that work with masked arrays,
//! following SciPy's `stats.mstats` module.

use crate::error::{StatsError, StatsResult};
use crate::rank_tests::{average_ranks, kendall::PairCounts};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// Masked array structure
///
/// Represents an array with associated mask indicating which values are valid/invalid.
#[derive(Debug, Clone)]
pub struct MaskedArray<T> {
    /// The data array
    pub data: Array1<T>,
    /// The mask array (true = valid, false = masked/invalid)
    pub mask: Array1<bool>,
}

impl<T: Copy> MaskedArray<T> {
    /// Create a new masked array
    pub fn new(data: Array1<T>, mask: Array1<bool>) -> StatsResult<Self> {
        if data.len() != mask.len() {
            return Err(StatsError::DimensionMismatch(
                "Data and mask arrays must have the same length".to_string(),
            ));
        }

        Ok(Self { data, mask })
    }

    /// Create a masked array with all values unmasked (valid)
    pub fn fromdata(data: Array1<T>) -> Self {
        let mask = Array1::from_elem(data.len(), true);
        Self { data, mask }
    }

    /// Get the valid (unmasked) values
    pub fn valid_values(&self) -> Vec<T> {
        self.data
            .iter()
            .zip(self.mask.iter())
            .filter_map(|(&value, &is_valid)| if is_valid { Some(value) } else { None })
            .collect()
    }

    /// Count the number of valid values
    pub fn count_valid(&self) -> usize {
        self.mask.iter().filter(|&&is_valid| is_valid).count()
    }

    /// Check if the array has any valid values
    pub fn has_valid_values(&self) -> bool {
        self.count_valid() > 0
    }
}

/// Masked 2D array structure
#[derive(Debug, Clone)]
pub struct MaskedArray2<T> {
    /// The data array
    pub data: Array2<T>,
    /// The mask array (true = valid, false = masked/invalid)
    pub mask: Array2<bool>,
}

impl<T: Copy> MaskedArray2<T> {
    /// Create a new masked 2D array
    pub fn new(data: Array2<T>, mask: Array2<bool>) -> StatsResult<Self> {
        if data.shape() != mask.shape() {
            return Err(StatsError::DimensionMismatch(
                "Data and mask arrays must have the same shape".to_string(),
            ));
        }

        Ok(Self { data, mask })
    }

    /// Create a masked array with all values unmasked (valid)
    pub fn fromdata(data: Array2<T>) -> Self {
        let mask = Array2::from_elem(data.dim(), true);
        Self { data, mask }
    }
}

/// A [`MaskedArray`] is one-dimensional, so 0 is its only axis.
fn check_axis(axis: Option<usize>) -> StatsResult<()> {
    match axis {
        None | Some(0) => Ok(()),
        Some(axis) => Err(StatsError::InvalidArgument(format!(
            "axis {axis} is out of bounds for a one-dimensional masked array"
        ))),
    }
}

/// Valid values in ascending order, or `None` if one of them is NaN.
fn sorted_valid<T: Copy + Into<f64>>(maskedarray: &MaskedArray<T>) -> Option<Vec<f64>> {
    let mut values = valid_f64(maskedarray);
    if values.iter().any(|v| v.is_nan()) {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values)
}

fn valid_f64<T: Copy + Into<f64>>(maskedarray: &MaskedArray<T>) -> Vec<f64> {
    maskedarray
        .valid_values()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Deviations from the mean, divided by the largest of them so that their powers
/// neither under- nor overflow; `None` if all values are equal.
fn scaled_deviations(values: &[f64]) -> Option<Vec<f64>> {
    let first = *values.first()?;
    if values.iter().all(|&v| v == first) {
        return None;
    }
    let magnitude = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mean = values.iter().map(|v| v / magnitude).sum::<f64>() / values.len() as f64;
    let deviations: Vec<f64> = values.iter().map(|v| v / magnitude - mean).collect();
    let scale = deviations.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    Some(deviations.into_iter().map(|d| d / scale).collect())
}

/// Correlation coefficient of two samples; 0 if one of them is constant.
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let (Some(dx), Some(dy)) = (scaled_deviations(x), scaled_deviations(y)) else {
        return 0.0;
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let r = dot(&dx, &dy) / (dot(&dx, &dx).sqrt() * dot(&dy, &dy).sqrt());
    r.clamp(-1.0, 1.0)
}

/// `m_p / m_2^(p/2)` with the central moments `m_p = mean((x - mean)^p)`;
/// `None` if all values are equal.
fn standardized_moment(values: &[f64], power: i32) -> Option<f64> {
    let d = scaled_deviations(values)?;
    let n = d.len() as f64;
    let moment = |p: i32| d.iter().map(|v| v.powi(p)).sum::<f64>() / n;
    Some(moment(power) / moment(2).sqrt().powi(power))
}

/// Compute the mean of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `axis` - Axis along which to compute the mean (`None` or `Some(0)`; the array is one-dimensional)
///
/// # Returns
/// * Mean of valid values
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_stats::mstats::{MaskedArray, masked_mean};
///
/// let data = array![1.0, 2.0, 3.0, 4.0, 5.0];
/// let mask = array![true, true, false, true, true]; // 3.0 is masked
/// let masked_arr = MaskedArray::new(data, mask).expect("Operation failed");
///
/// let mean = masked_mean(&masked_arr, None).expect("Operation failed");
/// assert!((mean - 3.0).abs() < 1e-10); // Mean of [1, 2, 4, 5] = 3.0
/// ```
#[allow(dead_code)]
pub fn masked_mean<T>(maskedarray: &MaskedArray<T>, axis: Option<usize>) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    check_axis(axis)?;
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let valid_values = maskedarray.valid_values();
    let sum: f64 = valid_values.iter().map(|&x| x.into()).sum();
    Ok(sum / valid_values.len() as f64)
}

/// Compute the variance of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `ddof` - Delta degrees of freedom (0 for population variance, 1 for sample variance)
/// * `axis` - Axis along which to compute the variance (`None` or `Some(0)`; the array is one-dimensional)
///
/// # Returns
/// * Variance of valid values
#[allow(dead_code)]
pub fn masked_var<T>(
    maskedarray: &MaskedArray<T>,
    ddof: usize,
    axis: Option<usize>,
) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    check_axis(axis)?;
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let valid_values = maskedarray.valid_values();
    let n = valid_values.len();

    if n <= ddof {
        return Err(StatsError::InvalidArgument(
            "Number of valid values must be greater than ddof".to_string(),
        ));
    }

    let mean = masked_mean(maskedarray, axis)?;
    let sum_squared_diff: f64 = valid_values
        .iter()
        .map(|&x| {
            let diff = x.into() - mean;
            diff * diff
        })
        .sum();

    Ok(sum_squared_diff / (n - ddof) as f64)
}

/// Compute the standard deviation of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `ddof` - Delta degrees of freedom (0 for population std, 1 for sample std)
/// * `axis` - Axis along which to compute the std (`None` or `Some(0)`; the array is one-dimensional)
///
/// # Returns
/// * Standard deviation of valid values
#[allow(dead_code)]
pub fn masked_std<T>(
    maskedarray: &MaskedArray<T>,
    ddof: usize,
    axis: Option<usize>,
) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    let variance = masked_var(maskedarray, ddof, axis)?;
    Ok(variance.sqrt())
}

/// Compute the median of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
///
/// # Returns
/// * Median of valid values
#[allow(dead_code)]
pub fn masked_median<T>(maskedarray: &MaskedArray<T>) -> StatsResult<f64>
where
    T: Copy + Into<f64> + PartialOrd,
{
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let Some(valid_values) = sorted_valid(maskedarray) else {
        return Ok(f64::NAN);
    };

    let n = valid_values.len();
    let median = if n % 2 == 1 {
        valid_values[n / 2]
    } else {
        let mid1 = valid_values[n / 2 - 1];
        let mid2 = valid_values[n / 2];
        (mid1 + mid2) / 2.0
    };

    Ok(median)
}

/// Compute quantiles of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `q` - Quantiles to compute (0.0 to 1.0)
///
/// # Returns
/// * Array of quantiles
#[allow(dead_code)]
pub fn masked_quantile<T>(
    maskedarray: &MaskedArray<T>,
    q: ArrayView1<f64>,
) -> StatsResult<Array1<f64>>
where
    T: Copy + Into<f64> + PartialOrd,
{
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    for &quantile in q.iter() {
        if !(0.0..=1.0).contains(&quantile) {
            return Err(StatsError::InvalidArgument(
                "Quantiles must be between 0 and 1".to_string(),
            ));
        }
    }

    let Some(valid_values) = sorted_valid(maskedarray) else {
        return Ok(Array1::from_elem(q.len(), f64::NAN));
    };

    let n = valid_values.len() as f64;
    let mut quantiles = Array1::zeros(q.len());

    for (i, &quantile) in q.iter().enumerate() {
        let index = quantile * (n - 1.0);
        let lower = index.floor() as usize;
        let upper = index.ceil() as usize;
        let fraction = index - lower as f64;

        if lower == upper {
            quantiles[i] = valid_values[lower];
        } else {
            let lower_val = valid_values[lower];
            let upper_val = valid_values[upper];
            quantiles[i] = lower_val + fraction * (upper_val - lower_val);
        }
    }

    Ok(quantiles)
}

/// Values of the positions that are valid in both arrays
fn valid_pairs<T: Copy + Into<f64>>(
    x: &MaskedArray<T>,
    y: &MaskedArray<T>,
) -> (Vec<f64>, Vec<f64>) {
    let values = x.data.iter().zip(&y.data);
    let valid = x.mask.iter().zip(&y.mask);
    values
        .zip(valid)
        .filter(|(_, (&x_valid, &y_valid))| x_valid && y_valid)
        .map(|((&x, &y), _)| (x.into(), y.into()))
        .unzip()
}

/// Compute the correlation coefficient between two masked arrays
///
/// Only positions that are valid in both arrays are used.
///
/// # Arguments
/// * `x` - First masked array
/// * `y` - Second masked array
/// * `method` - Correlation method: "pearson", "spearman" (average ranks for
///   ties), or "kendall" (tau-b)
///
/// # Returns
/// * Correlation coefficient, 0 if one of the variables is constant
#[allow(dead_code)]
pub fn masked_corrcoef<T>(x: &MaskedArray<T>, y: &MaskedArray<T>, method: &str) -> StatsResult<f64>
where
    T: Copy + Into<f64> + PartialOrd,
{
    if x.data.len() != y.data.len() {
        return Err(StatsError::DimensionMismatch(
            "Arrays must have the same length".to_string(),
        ));
    }

    let (x_values, y_values) = valid_pairs(x, y);
    if x_values.is_empty() {
        return Err(StatsError::InvalidArgument(
            "No valid pairs found".to_string(),
        ));
    }
    let undefined = x_values.iter().chain(&y_values).any(|v| v.is_nan());

    match method {
        "pearson" | "spearman" | "kendall" if undefined => Ok(f64::NAN),
        "pearson" => Ok(pearson(&x_values, &y_values)),
        // Ranks are assigned after the pairwise deletion; equal values share
        // their average rank.
        "spearman" => Ok(pearson(
            &average_ranks(&x_values).0,
            &average_ranks(&y_values).0,
        )),
        "kendall" => Ok(PairCounts::new(&x_values, &y_values).tau_b().unwrap_or(0.0)),
        _ => Err(StatsError::InvalidArgument(
            "Method must be one of 'pearson', 'spearman', or 'kendall'".to_string(),
        )),
    }
}

/// Compute the covariance between two masked arrays
///
/// # Arguments
/// * `x` - First masked array
/// * `y` - Second masked array
/// * `ddof` - Delta degrees of freedom
///
/// # Returns
/// * Covariance
#[allow(dead_code)]
pub fn masked_cov<T>(x: &MaskedArray<T>, y: &MaskedArray<T>, ddof: usize) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    if x.data.len() != y.data.len() {
        return Err(StatsError::DimensionMismatch(
            "Arrays must have the same length".to_string(),
        ));
    }

    let (x_values, y_values) = valid_pairs(x, y);
    if x_values.len() <= ddof {
        return Err(StatsError::InvalidArgument(
            "Number of valid pairs must be greater than ddof".to_string(),
        ));
    }

    let n = x_values.len() as f64;

    let x_mean: f64 = x_values.iter().sum::<f64>() / n;
    let y_mean: f64 = y_values.iter().sum::<f64>() / n;

    let covariance: f64 = x_values
        .iter()
        .zip(y_values.iter())
        .map(|(&x_val, &y_val)| (x_val - x_mean) * (y_val - y_mean))
        .sum::<f64>()
        / (n - ddof as f64);

    Ok(covariance)
}

/// Compute masked skewness
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `bias` - If true, the biased estimator from the central moments; if false,
///   the bias-corrected one
///
/// # Returns
/// * Skewness of valid values
#[allow(dead_code)]
pub fn masked_skew<T>(maskedarray: &MaskedArray<T>, bias: bool) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let valid_values = valid_f64(maskedarray);
    let n = valid_values.len() as f64;

    if n < 3.0 {
        return Err(StatsError::InvalidArgument(
            "Skewness requires at least 3 valid values".to_string(),
        ));
    }

    let Some(m3) = standardized_moment(&valid_values, 3) else {
        return Ok(0.0);
    };

    if bias {
        Ok(m3)
    } else {
        // Bias-corrected skewness
        let correction = ((n * (n - 1.0)).sqrt()) / (n - 2.0);
        Ok(correction * m3)
    }
}

/// Compute masked kurtosis
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `fisher` - If true, return Fisher's kurtosis (excess kurtosis)
/// * `bias` - If true, the biased estimator from the central moments; if false,
///   the bias-corrected one
///
/// # Returns
/// * Kurtosis of valid values
#[allow(dead_code)]
pub fn masked_kurtosis<T>(
    maskedarray: &MaskedArray<T>,
    fisher: bool,
    bias: bool,
) -> StatsResult<f64>
where
    T: Copy + Into<f64>,
{
    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let valid_values = valid_f64(maskedarray);
    let n = valid_values.len() as f64;

    if n < 4.0 {
        return Err(StatsError::InvalidArgument(
            "Kurtosis requires at least 4 valid values".to_string(),
        ));
    }

    let m4 = standardized_moment(&valid_values, 4)
        .ok_or_else(|| StatsError::InvalidArgument("Standard deviation is zero".to_string()))?;

    let kurtosis = if bias {
        m4
    } else {
        // Unbiased cumulant ratio k4 / k2^2 (Joanes & Gill 1998, G2), plus 3
        let excess = (n + 1.0) * (m4 - 3.0) + 6.0;
        (n - 1.0) / ((n - 2.0) * (n - 3.0)) * excess + 3.0
    };

    if fisher {
        Ok(kurtosis - 3.0) // Excess kurtosis
    } else {
        Ok(kurtosis)
    }
}

/// Compute trimmed mean of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `proportiontocut` - Fraction of values to trim from each end (0.0 to 0.5)
///
/// # Returns
/// * Trimmed mean of valid values
#[allow(dead_code)]
pub fn masked_tmean<T>(maskedarray: &MaskedArray<T>, proportiontocut: f64) -> StatsResult<f64>
where
    T: Copy + Into<f64> + PartialOrd,
{
    if !(0.0..0.5).contains(&proportiontocut) {
        return Err(StatsError::InvalidArgument(
            "proportiontocut must be between 0 and 0.5".to_string(),
        ));
    }

    if !maskedarray.has_valid_values() {
        return Err(StatsError::InvalidArgument(
            "Array has no valid values".to_string(),
        ));
    }

    let Some(valid_values) = sorted_valid(maskedarray) else {
        return Ok(f64::NAN);
    };

    let n = valid_values.len();
    let ncut = (n as f64 * proportiontocut).floor() as usize;

    if n <= 2 * ncut {
        return Err(StatsError::InvalidArgument(
            "Too many values would be trimmed".to_string(),
        ));
    }

    let trimmed_values = &valid_values[ncut..(n - ncut)];
    let sum: f64 = trimmed_values.iter().sum();

    Ok(sum / trimmed_values.len() as f64)
}
