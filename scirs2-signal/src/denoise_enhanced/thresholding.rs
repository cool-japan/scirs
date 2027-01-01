//! Thresholding methods and threshold computation algorithms
//!
//! This module provides various thresholding methods (soft, hard, SCAD, etc.)
//! and threshold selection algorithms (SURE, Bayes, minimax, etc.).

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::erf::norm_ppf;

/// Soft thresholding function
pub fn soft_threshold(coeffs: &Array1<f64>, threshold: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;

    for val in thresholded.iter_mut() {
        if val.abs() > threshold {
            *val = val.signum() * (val.abs() - threshold);
            retained_count += 1;
        } else {
            *val = 0.0;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// Hard thresholding function
pub fn hard_threshold(coeffs: &Array1<f64>, threshold: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;

    for val in thresholded.iter_mut() {
        if val.abs() > threshold {
            retained_count += 1;
        } else {
            *val = 0.0;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// Garotte thresholding function
pub fn garotte_threshold(coeffs: &Array1<f64>, threshold: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;
    let threshold_sq = threshold * threshold;

    for val in thresholded.iter_mut() {
        if val.abs() > threshold {
            let val_sq = (*val) * (*val);
            *val *= 1.0 - threshold_sq / val_sq.max(f64::EPSILON);
            retained_count += 1;
        } else {
            *val = 0.0;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// SCAD (Smoothly Clipped Absolute Deviation) thresholding
pub fn scad_threshold(coeffs: &Array1<f64>, threshold: f64, a: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;

    for val in thresholded.iter_mut() {
        let abs_val = val.abs();
        if abs_val <= threshold {
            *val = 0.0;
        } else if abs_val <= 2.0 * threshold {
            // Soft-threshold region
            *val = val.signum() * (abs_val - threshold);
            retained_count += 1;
        } else if abs_val <= a * threshold {
            // SCAD middle region
            let numerator = (a - 1.0) * *val - val.signum() * a * threshold;
            *val = numerator / (a - 2.0);
            retained_count += 1;
        } else {
            // Keep original value
            retained_count += 1;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// Firm thresholding function
pub fn firm_threshold(coeffs: &Array1<f64>, threshold: f64, alpha: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;
    let alpha_threshold = alpha * threshold;

    for val in thresholded.iter_mut() {
        let abs_val = val.abs();
        if abs_val > alpha_threshold {
            retained_count += 1; // Keep original value
        } else if abs_val > threshold {
            *val = val.signum() * alpha * (abs_val - threshold) / (alpha - 1.0);
            retained_count += 1;
        } else {
            *val = 0.0;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// Hyperbolic thresholding function
pub fn hyperbolic_threshold(coeffs: &Array1<f64>, threshold: f64) -> (Array1<f64>, f64) {
    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;

    for val in thresholded.iter_mut() {
        let abs_val = val.abs();
        if abs_val > 1e-12 {
            if abs_val > threshold {
                *val = val.signum() * ((abs_val - threshold) * (abs_val + threshold)).sqrt();
                retained_count += 1;
            } else {
                *val = 0.0;
            }
        } else {
            *val = 0.0;
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    (thresholded, retention_rate)
}

/// Block thresholding function
pub fn block_threshold(
    coeffs: &Array1<f64>,
    threshold: f64,
    block_size: usize,
) -> SignalResult<(Array1<f64>, f64)> {
    if block_size == 0 {
        return Err(SignalError::ValueError(
            "Block size must be greater than 0".to_string(),
        ));
    }

    let mut thresholded = coeffs.clone();
    let mut retained_count = 0;
    let n = coeffs.len();

    for i in (0..n).step_by(block_size) {
        let end = (i + block_size).min(n);
        let block = &coeffs.slice(scirs2_core::ndarray::s![i..end]);

        // Compute block energy
        let block_energy: f64 = block.iter().map(|&x| x * x).sum();
        let block_norm = block_energy.sqrt();

        if block_norm > threshold {
            // Keep block with soft thresholding scaling
            let scale_factor = (block_norm - threshold) / block_norm;
            for j in i..end {
                thresholded[j] *= scale_factor;
                retained_count += 1;
            }
        } else {
            // Zero out entire block
            for j in i..end {
                thresholded[j] = 0.0;
            }
        }
    }

    let retention_rate = retained_count as f64 / coeffs.len() as f64;
    Ok((thresholded, retention_rate))
}

/// Compute SURE threshold
pub fn compute_sure_threshold(coeffs: &Array1<f64>, noise_sigma: f64) -> SignalResult<f64> {
    let n = coeffs.len();
    if n == 0 {
        return Err(SignalError::ValueError(
            "Empty coefficients array".to_string(),
        ));
    }

    // Sort coefficients by absolute value
    let mut sorted_coeffs: Vec<f64> = coeffs.iter().map(|&x| x.abs()).collect();
    sorted_coeffs.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

    let mut best_threshold = noise_sigma * (2.0 * (n as f64).ln()).sqrt();
    let mut best_risk = f64::INFINITY;

    // Evaluate SURE risk for different thresholds
    for &candidate_threshold in &sorted_coeffs {
        if candidate_threshold > 0.0 {
            let risk = sure_risk(coeffs, candidate_threshold, noise_sigma);
            if risk < best_risk {
                best_risk = risk;
                best_threshold = candidate_threshold;
            }
        }
    }

    Ok(best_threshold)
}

/// Compute Bayes threshold
pub fn compute_bayes_threshold(coeffs: &Array1<f64>, noise_sigma: f64) -> f64 {
    let signal_variance = coeffs.var(0.0);
    let noise_variance = noise_sigma * noise_sigma;

    if signal_variance > noise_variance {
        noise_variance / (signal_variance - noise_variance).sqrt()
    } else {
        noise_sigma * (2.0 * (coeffs.len() as f64).ln()).sqrt()
    }
}

/// Compute minimax threshold
pub fn compute_minimax_threshold(n: f64, noise_sigma: f64) -> f64 {
    // Approximation of Donoho and Johnstone (Biometrika 81, 425, 1994)
    noise_sigma * (0.3936 + 0.1829 * n.log2())
}

/// Compute FDR (False Discovery Rate) threshold
pub fn compute_fdr_threshold(coeffs: &Array1<f64>, noise_sigma: f64, q: f64) -> SignalResult<f64> {
    if q <= 0.0 || q >= 1.0 {
        return Err(SignalError::ValueError(
            "FDR parameter q must be between 0 and 1".to_string(),
        ));
    }

    let n = coeffs.len();
    let mut abs_coeffs: Vec<f64> = coeffs.iter().map(|&x| x.abs()).collect();
    abs_coeffs.sort_by(|a, b| b.partial_cmp(a).expect("Operation failed")); // Sort in descending order

    // Abramovich and Benjamini (Comput. Stat. Data Anal. 22, 351, 1996): the largest k whose coefficient
    // exceeds the quantile for the two-sided level q k / n gives the threshold
    let quantile = |k: usize| -norm_ppf(0.5 * q * k as f64 / n as f64);
    let last = (1..=n)
        .rev()
        .find(|&k| abs_coeffs[k - 1] >= noise_sigma * quantile(k));
    Ok(noise_sigma * quantile(last.unwrap_or(1)))
}

/// Compute cross-validation threshold of coefficients most of which are noise
///
/// Minimum of the generalized cross-validation for soft thresholds `t`,
/// `mean((w - w_t)^2) / (share of the coefficients that become 0)^2` (Jansen, Malfait and Bultheel, Signal Process. 56,
/// 33, 1997), which does not need the noise level. Less than 10 coefficients do not suffice: they
/// get the universal threshold. At least a quarter of the coefficients becomes 0, because the ratio of two small
/// numbers is not reliable.
pub fn compute_cv_threshold(coeffs: &Array1<f64>, noise_sigma: f64) -> SignalResult<f64> {
    let n = coeffs.len();
    if n < 10 {
        return Ok(noise_sigma * (2.0 * (n as f64).ln()).sqrt());
    }

    let mut sizes: Vec<f64> = coeffs.iter().map(|x| x.abs()).collect();
    sizes.sort_by(f64::total_cmp);
    let mut best = (f64::INFINITY, 0.0);
    let mut squares = 0.0;
    for (i, &size) in sizes.iter().enumerate() {
        squares += size * size;
        // The largest of equal coefficients counts them all
        if size == 0.0 || 4 * (i + 1) < n || sizes.get(i + 1) == Some(&size) {
            continue;
        }
        let zeros = (i + 1) as f64;
        let score = (squares + (n as f64 - zeros) * size * size) / (zeros * zeros);
        if score < best.0 {
            best = (score, size);
        }
    }
    Ok(best.1)
}

/// Compute SURE risk for given threshold
fn sure_risk(coeffs: &Array1<f64>, threshold: f64, noise_sigma: f64) -> f64 {
    let n = coeffs.len() as f64;
    let sigma_sq = noise_sigma * noise_sigma;

    // Count coefficients exceeding threshold
    let exceeded_count = coeffs.iter().filter(|&&x| x.abs() > threshold).count() as f64;

    // SURE formula: n*sigma^2 - 2*sigma^2*#{|w_i| <= t} + sum(min(w_i^2, t^2))
    let mut sum_min = 0.0;
    for &coeff in coeffs.iter() {
        sum_min += (coeff * coeff).min(threshold * threshold);
    }

    n * sigma_sq - 2.0 * sigma_sq * (n - exceeded_count) + sum_min
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soft_threshold() {
        let coeffs = Array1::from_vec(vec![1.0, 0.5, -0.8, 0.2, -1.5]);
        let threshold = 0.6;
        let (thresholded, retention_rate) = soft_threshold(&coeffs, threshold);

        assert!((thresholded[0] - 0.4).abs() < 1e-10); // 1.0 - 0.6
        assert!((thresholded[1] - 0.0).abs() < 1e-10); // |0.5| <= 0.6
        assert!((thresholded[2] - (-0.2)).abs() < 1e-10); // -0.8 + 0.6
        assert!((thresholded[3] - 0.0).abs() < 1e-10); // |0.2| <= 0.6
        assert!((thresholded[4] - (-0.9)).abs() < 1e-10); // -1.5 + 0.6
        assert!((retention_rate - 0.6).abs() < 1e-10); // 3 out of 5 coefficients retained
    }

    #[test]
    fn test_hard_threshold() {
        let coeffs = Array1::from_vec(vec![1.0, 0.5, -0.8, 0.2, -1.5]);
        let threshold = 0.6;
        let (thresholded, retention_rate) = hard_threshold(&coeffs, threshold);

        assert_eq!(thresholded[0], 1.0); // |1.0| > 0.6
        assert_eq!(thresholded[1], 0.0); // |0.5| <= 0.6
        assert_eq!(thresholded[2], -0.8); // |-0.8| > 0.6
        assert_eq!(thresholded[3], 0.0); // |0.2| <= 0.6
        assert_eq!(thresholded[4], -1.5); // |-1.5| > 0.6
        assert_eq!(retention_rate, 0.6); // 3 out of 5 coefficients retained
    }

    #[test]
    fn test_block_threshold() {
        let coeffs = Array1::from_vec(vec![1.0, 0.5, 0.8, 0.2]);
        let threshold = 0.5;
        let block_size = 2;
        let result = block_threshold(&coeffs, threshold, block_size);
        assert!(result.is_ok());
        let (thresholded, retention_rate) = result.expect("Operation failed");
        assert_eq!(thresholded.len(), coeffs.len());
        assert!(retention_rate >= 0.0 && retention_rate <= 1.0);
    }

    #[test]
    fn test_threshold_computation() {
        let coeffs = Array1::from_vec(vec![0.1, 0.5, 0.8, 0.2, 1.2, 0.3]);
        let noise_sigma = 0.1;

        // Test SURE threshold
        let sure_thresh = compute_sure_threshold(&coeffs, noise_sigma);
        assert!(sure_thresh.is_ok());
        assert!(sure_thresh.expect("Operation failed") > 0.0);

        // Test Bayes threshold
        let bayes_thresh = compute_bayes_threshold(&coeffs, noise_sigma);
        assert!(bayes_thresh > 0.0);

        // Test minimax threshold
        let minimax_thresh = compute_minimax_threshold(coeffs.len() as f64, noise_sigma);
        assert!(minimax_thresh > 0.0);

        // Test FDR threshold
        let fdr_thresh = compute_fdr_threshold(&coeffs, noise_sigma, 0.1);
        assert!(fdr_thresh.is_ok());
        assert!(fdr_thresh.expect("Operation failed") > 0.0);

        // Test CV threshold
        let cv_thresh = compute_cv_threshold(&coeffs, noise_sigma);
        assert!(cv_thresh.is_ok());
        assert!(cv_thresh.expect("Operation failed") > 0.0);
    }

    #[test]
    fn test_error_conditions() {
        let coeffs = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        // Test block threshold with zero block size
        let result = block_threshold(&coeffs, 0.5, 0);
        assert!(result.is_err());

        // Test FDR with invalid q
        let result = compute_fdr_threshold(&coeffs, 0.1, 1.5);
        assert!(result.is_err());

        let result = compute_fdr_threshold(&coeffs, 0.1, -0.1);
        assert!(result.is_err());
    }

    /// Reference values from the definitions in NumPy and SciPy
    #[test]
    fn values_of_the_rules() {
        let coeffs: Array1<f64> = crate::prediction_error::tests::noise(200, 3)
            .into_iter()
            .enumerate()
            .map(|(i, x)| if i % 20 == 0 { 2.0 + x } else { x })
            .collect();
        let cv = compute_cv_threshold(&coeffs, 0.3).expect("threshold");
        assert!((cv - 0.49698064276070497).abs() < 1e-12, "{cv}");
        let fdr = compute_fdr_threshold(&coeffs, 0.3, 0.1).expect("threshold");
        assert!((fdr - 0.8421101305031412).abs() < 1e-12, "{fdr}");
        let (x, _) = hyperbolic_threshold(&Array1::from(vec![5.0, -5.0, 2.0]), 3.0);
        assert_eq!(x.to_vec(), [4.0, -4.0, 0.0]);
    }
}
