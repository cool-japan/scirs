//! Parallel statistical filtering operations
//!
//! This module provides parallel implementations of statistical filters
//! including median, rank-order, and bilateral filters for noise reduction
//! and edge-preserving smoothing.

use crate::blocks::{map_blocks, sorted_windows, Edge};
use crate::error::{SignalError, SignalResult};

/// Parallel median filtering for noise reduction
///
/// Applies a median filter in parallel chunks for efficient noise reduction
/// while preserving edges. Particularly effective for impulse noise.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `kernel_size` - Size of median filter kernel (must be odd)
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Median filtered signal; at the ends, the signal is continued by its reflection
///   (`c b a | a b c`), as by [`median_filter_1d`](crate::median::median_filter_1d) and
///   `scipy.ndimage.median_filter`
pub fn parallel_median_filter(
    signal: &[f64],
    kernel_size: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if kernel_size.is_multiple_of(2) {
        return Err(SignalError::ValueError(
            "Kernel size must be odd".to_string(),
        ));
    }

    sorted_windows(signal, kernel_size, Edge::Reflect, chunk_size, |window| {
        window[kernel_size / 2]
    })
}

/// Parallel rank-order filtering
///
/// Applies rank-order filtering in parallel, where the output is the
/// k-th order statistic within a sliding window.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of the sliding window
/// * `rank` - Rank to extract (0 = minimum, window_size-1 = maximum)
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Rank-order filtered signal; at the ends, the signal is continued by its reflection
///   (`c b a | a b c`)
pub fn parallel_rank_order_filter(
    signal: &[f64],
    window_size: usize,
    rank: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if rank >= window_size {
        return Err(SignalError::ValueError(
            "Rank must be less than window size".to_string(),
        ));
    }

    sorted_windows(signal, window_size, Edge::Reflect, chunk_size, |window| {
        window[rank]
    })
}

/// Parallel bilateral filtering for edge-preserving smoothing
///
/// Applies bilateral filtering in parallel, which preserves edges while
/// smoothing noise by considering both spatial and intensity differences.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of the spatial window
/// * `sigma_spatial` - Standard deviation for spatial Gaussian kernel
/// * `sigma_intensity` - Standard deviation for intensity Gaussian kernel
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Bilateral filtered signal; at the ends, the window holds only samples of the signal
pub fn parallel_bilateral_filter(
    signal: &[f64],
    window_size: usize,
    sigma_spatial: f64,
    sigma_intensity: f64,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if window_size == 0 || !(sigma_spatial > 0.0) || !(sigma_intensity > 0.0) {
        return Err(SignalError::ValueError(
            "Window size and standard deviations must be positive".to_string(),
        ));
    }

    let half_window = window_size / 2;
    map_blocks(signal.len(), chunk_size, |part| {
        Ok(part
            .map(|i| {
                let start = i.saturating_sub(half_window);
                let end = (i + window_size - half_window).min(signal.len());
                let (mut sum, mut weights) = (0.0, 0.0);
                for (k, value) in signal[start..end].iter().enumerate() {
                    let distance = (start + k).abs_diff(i) as f64 / sigma_spatial;
                    let difference = (value - signal[i]) / sigma_intensity;
                    let weight = (-0.5 * (distance.powi(2) + difference.powi(2))).exp();
                    sum += weight * value;
                    weights += weight;
                }
                // The sample itself has the weight 1
                sum / weights
            })
            .collect())
    })
}

/// Parallel percentile filtering
///
/// Applies percentile filtering in parallel, extracting the specified
/// percentile value within a sliding window.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of the sliding window
/// * `percentile` - Percentile to extract (0.0 to 100.0)
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Percentile filtered signal, the sample with the rank nearest to the percentile; at the ends, the
///   signal is continued by its reflection (`c b a | a b c`)
pub fn parallel_percentile_filter(
    signal: &[f64],
    window_size: usize,
    percentile: f64,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if !(0.0..=100.0).contains(&percentile) {
        return Err(SignalError::ValueError(
            "Percentile must be between 0.0 and 100.0".to_string(),
        ));
    }

    if window_size == 0 {
        return Err(SignalError::ValueError(
            "Window size must be positive".to_string(),
        ));
    }
    let rank = (percentile / 100.0 * (window_size - 1) as f64).round() as usize;
    sorted_windows(signal, window_size, Edge::Reflect, chunk_size, |window| {
        window[rank]
    })
}

/// Parallel trimmed mean filtering
///
/// Applies trimmed mean filtering in parallel, computing the mean
/// after removing the highest and lowest values from each window.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `window_size` - Size of the sliding window
/// * `trim_fraction` - Fraction of values to trim from each end (0.0 to 0.5)
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Trimmed mean filtered signal; at the ends, the signal is continued by its last value, as by
///   [`alpha_trimmed_filter`](crate::median::alpha_trimmed_filter)
pub fn parallel_trimmed_mean_filter(
    signal: &[f64],
    window_size: usize,
    trim_fraction: f64,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if !(0.0..=0.5).contains(&trim_fraction) {
        return Err(SignalError::ValueError(
            "Trim fraction must be between 0.0 and 0.5".to_string(),
        ));
    }

    let trimmed = (trim_fraction * window_size as f64).floor() as usize;
    sorted_windows(signal, window_size, Edge::Nearest, chunk_size, |window| {
        let kept = &window[trimmed..window_size - trimmed];
        if kept.is_empty() {
            // Half of an even number of samples from each end: what remains is the median
            0.5 * (window[window_size / 2 - 1] + window[window_size / 2])
        } else {
            kept.iter().sum::<f64>() / kept.len() as f64
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_parallel_median_filter() {
        let signal = vec![1.0, 2.0, 3.0, 100.0, 5.0, 6.0, 7.0]; // Contains impulse noise
        let result = parallel_median_filter(&signal, 3, None).expect("Operation failed");

        assert_eq!(result.len(), signal.len());
        // Median filter should reduce the impulse noise
        assert!(result[3] < 50.0); // Should be much less than the original 100.0
    }

    #[test]
    fn test_parallel_rank_order_filter() {
        let signal: Vec<f64> = (0..50)
            .map(|i| (2.0 * PI * i as f64 / 10.0).sin())
            .collect();

        // Test minimum filter (rank = 0)
        let min_result = parallel_rank_order_filter(&signal, 5, 0, None).expect("Operation failed");
        assert_eq!(min_result.len(), signal.len());

        // Test maximum filter (rank = window_size - 1)
        let max_result = parallel_rank_order_filter(&signal, 5, 4, None).expect("Operation failed");
        assert_eq!(max_result.len(), signal.len());
    }

    #[test]
    fn test_parallel_bilateral_filter() {
        let signal: Vec<f64> = (0..100)
            .map(|i| (2.0 * PI * i as f64 / 10.0).sin() + 0.1 * (i as f64 * 0.5).sin()) // Signal with noise
            .collect();

        let result =
            parallel_bilateral_filter(&signal, 5, 1.0, 0.1, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len());
    }

    #[test]
    fn test_parallel_percentile_filter() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];

        // Test 50th percentile (median)
        let result = parallel_percentile_filter(&signal, 5, 50.0, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len());

        // Test 90th percentile
        let result = parallel_percentile_filter(&signal, 5, 90.0, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len());

        // Test error condition
        let result = parallel_percentile_filter(&signal, 5, 150.0, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_parallel_trimmed_mean_filter() {
        let signal = vec![1.0, 2.0, 100.0, 4.0, 5.0, 6.0, 200.0, 8.0, 9.0, 10.0]; // With outliers

        let result = parallel_trimmed_mean_filter(&signal, 5, 0.2, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len());

        // Test error condition
        let result = parallel_trimmed_mean_filter(&signal, 5, 0.7, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_statistical_filter_error_conditions() {
        let signal = vec![1.0, 2.0, 3.0];

        // Even kernel size for median filter
        let result = parallel_median_filter(&signal, 4, None);
        assert!(result.is_err());

        // Invalid rank for rank-order filter
        let result = parallel_rank_order_filter(&signal, 3, 3, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_edge_cases() {
        // Empty signal
        let empty_signal: Vec<f64> = vec![];
        let result = parallel_median_filter(&empty_signal, 3, None);
        if let Ok(filtered) = result {
            assert_eq!(filtered.len(), 0);
        }

        // Single element signal
        let single_signal = vec![5.0];
        let result = parallel_median_filter(&single_signal, 1, None).expect("Operation failed");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], 5.0);
    }
}
