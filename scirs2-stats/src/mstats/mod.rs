//! Masked array statistics
//!
//! This module provides statistical functions that work with masked arrays,
//! following SciPy's `stats.mstats` module. Here a `true` mask entry marks a valid
//! observation. NumPy masked arrays use the opposite convention for their mask.

use crate::error::{StatsError, StatsResult};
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

/// Compute the mean of a masked array
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `axis` - Use `None` or `Some(0)` for this one-dimensional array.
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
    if !matches!(axis, None | Some(0)) {
        return Err(StatsError::InvalidArgument(
            "Only axis 0 is valid for a one-dimensional masked array".to_string(),
        ));
    }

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
/// * `axis` - Use `None` or `Some(0)` for this one-dimensional array.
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
/// * `axis` - Use `None` or `Some(0)` for this one-dimensional array.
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

    let mut valid_values = maskedarray.valid_values();
    valid_values.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let n = valid_values.len();
    let median = if n % 2 == 1 {
        valid_values[n / 2].into()
    } else {
        let mid1 = valid_values[n / 2 - 1].into();
        let mid2 = valid_values[n / 2].into();
        (mid1 + mid2) / 2.0
    };

    Ok(median)
}

/// Compute quantiles of a masked array by linear interpolation between
/// consecutive valid order statistics (Hyndman-Fan type 7).
///
/// # Arguments
/// * `maskedarray` - The masked array
/// * `q` - Array of probabilities in the closed interval [0, 1]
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

    let mut valid_values = maskedarray.valid_values();
    valid_values.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let n = valid_values.len() as f64;
    let mut quantiles = Array1::zeros(q.len());

    for (i, &quantile) in q.iter().enumerate() {
        let index = quantile * (n - 1.0);
        let lower = index.floor() as usize;
        let upper = index.ceil() as usize;
        let fraction = index - lower as f64;

        if lower == upper {
            quantiles[i] = valid_values[lower].into();
        } else {
            let lower_val = valid_values[lower].into();
            let upper_val = valid_values[upper].into();
            quantiles[i] = lower_val + fraction * (upper_val - lower_val);
        }
    }

    Ok(quantiles)
}

/// Compute the correlation coefficient between two masked arrays.
///
/// Only pairs valid in both inputs contribute. Spearman uses average ranks
/// for ties and Kendall uses the tie-adjusted tau-b coefficient.
///
/// # Arguments
/// * `x` - First masked array
/// * `y` - Second masked array
/// * `method` - Correlation method ("pearson", "spearman", or "kendall")
///
/// # Returns
/// * Correlation coefficient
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

    // Combine masks (both values must be valid)
    let combined_mask: Array1<bool> = x
        .mask
        .iter()
        .zip(y.mask.iter())
        .map(|(&x_valid, &y_valid)| x_valid && y_valid)
        .collect();

    let valid_pairs: Vec<(T, T)> = x
        .data
        .iter()
        .zip(y.data.iter())
        .zip(combined_mask.iter())
        .filter_map(
            |((&x_val, &y_val), &is_valid)| {
                if is_valid {
                    Some((x_val, y_val))
                } else {
                    None
                }
            },
        )
        .collect();

    if valid_pairs.is_empty() {
        return Err(StatsError::InvalidArgument(
            "No valid pairs found".to_string(),
        ));
    }

    let n = valid_pairs.len() as f64;

    match method {
        "pearson" => {
            let x_values: Vec<f64> = valid_pairs.iter().map(|(x, _)| (*x).into()).collect();
            let y_values: Vec<f64> = valid_pairs.iter().map(|(_, y)| (*y).into()).collect();

            let x_mean: f64 = x_values.iter().sum::<f64>() / n;
            let y_mean: f64 = y_values.iter().sum::<f64>() / n;

            let mut numerator = 0.0;
            let mut x_var = 0.0;
            let mut y_var = 0.0;

            for (&x_val, &y_val) in x_values.iter().zip(y_values.iter()) {
                let x_diff = x_val - x_mean;
                let y_diff = y_val - y_mean;
                numerator += x_diff * y_diff;
                x_var += x_diff * x_diff;
                y_var += y_diff * y_diff;
            }

            if x_var == 0.0 || y_var == 0.0 {
                return Ok(0.0);
            }

            // Keep the product of the two sums of squares from overflowing
            // or underflowing when both variables use large or small units.
            Ok((numerator / x_var.sqrt() / y_var.sqrt()).clamp(-1.0, 1.0))
        }
        "spearman" | "kendall" => {
            // Rank after applying the common mask, using the same tie
            // handling as the unmasked correlation functions.
            let xs = Array1::from_iter(valid_pairs.iter().map(|&(x, _)| x.into()));
            let ys = Array1::from_iter(valid_pairs.iter().map(|&(_, y)| y.into()));
            if method == "spearman" {
                crate::spearman_r(&xs, &ys)
            } else {
                crate::kendall_tau(&xs, &ys, "b")
            }
        }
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

    // Combine masks (both values must be valid)
    let combined_mask: Array1<bool> = x
        .mask
        .iter()
        .zip(y.mask.iter())
        .map(|(&x_valid, &y_valid)| x_valid && y_valid)
        .collect();

    let valid_pairs: Vec<(T, T)> = x
        .data
        .iter()
        .zip(y.data.iter())
        .zip(combined_mask.iter())
        .filter_map(
            |((&x_val, &y_val), &is_valid)| {
                if is_valid {
                    Some((x_val, y_val))
                } else {
                    None
                }
            },
        )
        .collect();

    if valid_pairs.len() <= ddof {
        return Err(StatsError::InvalidArgument(
            "Number of valid pairs must be greater than ddof".to_string(),
        ));
    }

    let n = valid_pairs.len() as f64;
    let x_values: Vec<f64> = valid_pairs.iter().map(|(x, _)| (*x).into()).collect();
    let y_values: Vec<f64> = valid_pairs.iter().map(|(_, y)| (*y).into()).collect();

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
/// * `bias` - If false, use bias-corrected formula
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

    let valid_values = maskedarray.valid_values();
    let n = valid_values.len() as f64;

    if n < 3.0 {
        return Err(StatsError::InvalidArgument(
            "Skewness requires at least 3 valid values".to_string(),
        ));
    }

    let mean = masked_mean(maskedarray, None)?;
    // Standardize with the population second moment. The finite-sample
    // correction is applied separately when bias is false.
    let std_dev = masked_std(maskedarray, 0, None)?;

    if std_dev == 0.0 {
        return Ok(0.0);
    }

    let m3: f64 = valid_values
        .iter()
        .map(|&x| {
            let z = (x.into() - mean) / std_dev;
            z.powi(3)
        })
        .sum::<f64>()
        / n;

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
/// * `bias` - If false, use bias-corrected formula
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

    let valid_values = maskedarray.valid_values();
    let n = valid_values.len() as f64;

    if n < 4.0 {
        return Err(StatsError::InvalidArgument(
            "Kurtosis requires at least 4 valid values".to_string(),
        ));
    }

    let mean = masked_mean(maskedarray, None)?;
    // Standardize with the population second moment. The finite-sample
    // correction is applied separately when bias is false.
    let std_dev = masked_std(maskedarray, 0, None)?;

    if std_dev == 0.0 {
        return Err(StatsError::InvalidArgument(
            "Standard deviation is zero".to_string(),
        ));
    }

    let m4: f64 = valid_values
        .iter()
        .map(|&x| {
            let z = (x.into() - mean) / std_dev;
            z.powi(4)
        })
        .sum::<f64>()
        / n;

    let kurtosis = if bias {
        m4
    } else {
        // Bias-corrected kurtosis
        let term1 = (n - 1.0) / ((n - 2.0) * (n - 3.0));
        let term2 = (n + 1.0) * m4 - 3.0 * (n - 1.0);
        term1 * term2 + 3.0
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
/// * `proportiontocut` - Fraction to trim from each end, at least 0 and strictly below 0.5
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

    let mut valid_values = maskedarray.valid_values();
    valid_values.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let n = valid_values.len();
    let ncut = (n as f64 * proportiontocut).floor() as usize;

    if n <= 2 * ncut {
        return Err(StatsError::InvalidArgument(
            "Too many values would be trimmed".to_string(),
        ));
    }

    let trimmed_values = &valid_values[ncut..(n - ncut)];
    let sum: f64 = trimmed_values.iter().map(|&x| x.into()).sum();

    Ok(sum / trimmed_values.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn masked_moments_use_population_variance() -> StatsResult<()> {
        // The valid sample [0, 0, 0, 1] has variance 3/16.
        let x = MaskedArray::new(
            array![0.0, 0.0, 50.0, 0.0, 1.0],
            array![true, true, false, true, true],
        )?;
        assert_relative_eq!(
            masked_skew(&x, true)?,
            2.0 / 3.0_f64.sqrt(),
            epsilon = 1e-12
        );
        assert_relative_eq!(masked_skew(&x, false)?, 2.0, epsilon = 1e-12);
        for (bias, pearson) in [(true, 7.0 / 3.0), (false, 7.0)] {
            assert_relative_eq!(masked_kurtosis(&x, false, bias)?, pearson, epsilon = 1e-12);
            assert_relative_eq!(
                masked_kurtosis(&x, true, bias)?,
                pearson - 3.0,
                epsilon = 1e-12
            );
        }
        Ok(())
    }

    #[test]
    fn masked_ranks_respect_ties_after_pairwise_deletion() -> StatsResult<()> {
        // After masking, x = [1, 1, 3, 4] and y = [1, 2, 2, 3].
        let x = MaskedArray::new(
            array![1.0, 1.0, 11.0, 3.0, 4.0, 50.0],
            array![true, true, false, true, true, true],
        )?;
        let y = MaskedArray::new(
            array![1.0, 2.0, 10.0, 2.0, 3.0, 11.0],
            array![true, true, true, true, true, false],
        )?;
        assert_relative_eq!(
            masked_corrcoef(&x, &y, "spearman")?,
            5.0 / 6.0,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            masked_corrcoef(&x, &y, "kendall")?,
            4.0 / 5.0,
            epsilon = 1e-12
        );
        assert_relative_eq!(masked_corrcoef(&x, &x, "kendall")?, 1.0, epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn masked_pearson_is_invariant_to_units() -> StatsResult<()> {
        for scale in [1e-100_f64, 1e100] {
            let x = MaskedArray::fromdata(array![1.0, 2.0, 3.0] * scale);
            let y = MaskedArray::fromdata(array![3.0, 2.0, 1.0] * scale);
            assert_relative_eq!(masked_corrcoef(&x, &y, "pearson")?, -1.0, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn masked_reductions_check_axis_and_valid_count() -> StatsResult<()> {
        let x = MaskedArray::new(array![1.0, 8.0, 3.0], array![true, false, true])?;
        assert_eq!(masked_mean(&x, Some(0))?, 2.0);
        assert_eq!(masked_var(&x, 1, None)?, 2.0);
        assert!(masked_var(&x, 2, None).is_err());
        assert!(masked_mean(&x, Some(1)).is_err());
        assert!(masked_var(&x, 0, Some(1)).is_err());
        assert!(masked_std(&x, 0, Some(1)).is_err());
        Ok(())
    }
}
