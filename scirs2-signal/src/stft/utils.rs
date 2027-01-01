//! Utility functions for STFT operations
//!
//! This module provides helper functions for dual window calculation,
//! COLA condition checking, and other STFT-related utilities.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array1;

/// Calculate the closest STFT dual window
///
/// The dual window next to `desired_dual` (default: ones) or, if `scaled`, next to a multiple of it
///
/// # Arguments
///
/// * `win` - Analysis window
/// * `hop` - Hop size
/// * `desired_dual` - Desired dual window (optional)
/// * `scaled` - Whether to apply scaling
///
/// # Returns
///
/// * Tuple of (dual window, scaling factor)
#[allow(dead_code)]
pub fn closest_stft_dual_window(
    win: &[f64],
    hop: usize,
    desired_dual: Option<&[f64]>,
    scaled: bool,
) -> SignalResult<(Vec<f64>, f64)> {
    // Validate inputs
    if win.is_empty() {
        return Err(SignalError::ValueError(
            "Window cannot be empty".to_string(),
        ));
    }

    let desired = if let Some(d) = desired_dual {
        if d.len() != win.len() {
            return Err(SignalError::ValueError(
                "Desired dual window must have the same length as window".to_string(),
            ));
        }
        Array1::from_vec(d.to_vec())
    } else {
        // Default to rectangular window
        Array1::ones(win.len())
    };

    if hop < 1 || hop > win.len() {
        return Err(SignalError::ValueError(format!(
            "Hop size must be between 1 and {}, got {}",
            win.len(),
            hop
        )));
    }

    // Calculate the canonical dual window
    let w_d = calc_dual_window_internal(win, hop)?;

    // Calculate correlations
    let win_array = Array1::from_vec(win.to_vec());
    let wdd = &win_array * &desired;

    let mut q_d = wdd.clone();
    for k in (hop..win.len()).step_by(hop) {
        for i in k..win.len() {
            q_d[i] += wdd[i - k];
        }
        for i in 0..(win.len() - k) {
            q_d[i] += wdd[i + k];
        }
    }

    q_d = &w_d * &q_d;

    if !scaled {
        let result = &w_d + &desired - &q_d;
        return Ok((result.to_vec(), 1.0));
    }

    // The duals are `w_d` and the vectors that have no component along `q_d` and its like: the distance of
    // `w_d + alpha (desired - q_d)` from `alpha desired` is the one of `w_d` from `alpha q_d`
    let numerator = w_d.dot(&q_d);
    let denominator = q_d.dot(&q_d);

    if !(denominator > f64::EPSILON * desired.dot(&desired)) {
        return Err(SignalError::ValueError(
            "Unable to calculate scaled closest dual window due to numerically unstable scaling factor!".to_string(),
        ));
    }

    let alpha = numerator / denominator;
    let result = &w_d + (alpha * (&desired - &q_d));

    Ok((result.to_vec(), alpha))
}

/// Create a STFT window that satisfies the COLA condition
///
/// # Arguments
///
/// * `m` - Window length
/// * `hop` - Hop size
///
/// # Returns
///
/// * COLA window
#[allow(dead_code)]
pub fn create_cola_window(m: usize, hop: usize) -> SignalResult<Vec<f64>> {
    // Create initial rectangular window
    let rect_win = vec![1.0; m];

    // Find closest STFT dual window
    let (cola_win, _) = closest_stft_dual_window(&rect_win, hop, None, true)?;

    Ok(cola_win)
}

/// Sums of the products of two windows over the samples that are multiples of `hop` apart; they meet in the overlap-add.
/// A sum of 0 is an error.
pub(super) fn shifted_sums(a: &[f64], b: &[f64], hop: usize) -> SignalResult<Vec<f64>> {
    if hop == 0 {
        return Err(SignalError::ValueError(
            "Hop size must be greater than 0".to_string(),
        ));
    }
    let mut sums = vec![0.0; hop];
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        sums[i % hop] += a * b;
    }
    let largest = sums.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if sums.iter().any(|sum| !(sum.abs() > 1e-14 * largest)) {
        return Err(SignalError::ValueError(
            "The window has no dual for this hop: some samples have no weight in any frame"
                .to_string(),
        ));
    }
    Ok(sums)
}

/// Internal function to calculate canonical dual window
pub(super) fn calc_dual_window_internal(win: &[f64], hop: usize) -> SignalResult<Array1<f64>> {
    let sums = shifted_sums(win, win, hop)?;
    Ok((0..win.len()).map(|i| win[i] / sums[i % hop]).collect())
}

/// Check if a window satisfies the COLA (Constant OverLap Add) condition
///
/// # Arguments
///
/// * `win` - Window function
/// * `hop` - Hop size
/// * `tolerance` - Numerical tolerance for checking
///
/// # Returns
///
/// * True if COLA condition is satisfied
#[allow(dead_code)]
pub fn check_cola_condition(win: &[f64], hop: usize, tolerance: f64) -> bool {
    if hop == 0 || win.is_empty() {
        return false;
    }
    let mut sums = vec![0.0; hop];
    for (i, w) in win.iter().enumerate() {
        sums[i % hop] += w;
    }
    let mean = sums.iter().sum::<f64>() / hop as f64;
    sums.iter().all(|sum| (sum - mean).abs() <= tolerance)
}

/// Calculate window normalization factor for different scaling modes
///
/// # Arguments
///
/// * `win` - Window function
/// * `scaling` - Scaling mode
///
/// # Returns
///
/// * Normalization factor
#[allow(dead_code)]
pub fn calculate_window_normalization(win: &[f64], scaling: &str) -> f64 {
    match scaling.to_lowercase().as_str() {
        "magnitude" => {
            let sum_sq = win.iter().map(|&w| w * w).sum::<f64>();
            if sum_sq > 0.0 {
                1.0 / sum_sq.sqrt()
            } else {
                1.0
            }
        }
        "psd" => {
            let sum_sq = win.iter().map(|&w| w * w).sum::<f64>();
            if sum_sq > 0.0 {
                1.0 / sum_sq
            } else {
                1.0
            }
        }
        "energy" => {
            let sum = win.iter().sum::<f64>();
            if sum > 0.0 {
                1.0 / sum
            } else {
                1.0
            }
        }
        _ => 1.0, // No scaling
    }
}

/// Estimate optimal hop size for a given window
///
/// # Arguments
///
/// * `win` - Window function
/// * `overlap_ratio` - Desired overlap ratio (0.0 to 1.0)
///
/// # Returns
///
/// * Optimal hop size
#[allow(dead_code)]
pub fn estimate_optimal_hop_size(win: &[f64], overlap_ratio: f64) -> usize {
    let overlap_ratio = overlap_ratio.clamp(0.0, 0.99);
    let hop = (win.len() as f64 * (1.0 - overlap_ratio)).round() as usize;
    hop.max(1)
}

/// Calculate effective window length (accounting for zero padding)
///
/// # Arguments
///
/// * `win` - Window function
/// * `threshold` - Threshold for considering values significant
///
/// # Returns
///
/// * Effective window length
#[allow(dead_code)]
pub fn effective_window_length(win: &[f64], threshold: f64) -> usize {
    let max_val = win.iter().cloned().fold(0.0f64, f64::max);
    let effective_threshold = max_val * threshold;

    let mut start = 0;
    let mut end = win.len();

    // Find first significant value
    for (i, &val) in win.iter().enumerate() {
        if val.abs() >= effective_threshold {
            start = i;
            break;
        }
    }

    // Find last significant value
    for (i, &val) in win.iter().enumerate().rev() {
        if val.abs() >= effective_threshold {
            end = i + 1;
            break;
        }
    }

    end.saturating_sub(start)
}

#[cfg(test)]
mod closest_dual_tests {
    use super::*;

    /// SciPy: `closest_STFT_dual_window`
    #[test]
    fn closest_dual_windows() {
        let win: Vec<f64> = (0..8).map(|i| 0.3 + (i * i % 5) as f64).collect();
        let desired: Vec<f64> = (0..8).map(|i| 1.0 + 0.2 * i as f64).collect();
        for (given, scaled, factor, expected) in [
            (
                false,
                false,
                1.0,
                [
                    0.927479033053774,
                    0.6492912665752172,
                    0.16684607104413351,
                    -0.03946719289590517,
                    0.6492912665752172,
                    0.9418729817007536,
                    0.6857424765663543,
                    -0.1600365797896659,
                ],
            ),
            (
                false,
                true,
                0.16970538861589657,
                [
                    0.16968671383295936,
                    0.15954273036785852,
                    0.22047112667712188,
                    0.16943771672713012,
                    0.15954273036785852,
                    0.17324718429458671,
                    0.16962446455650207,
                    0.13609044210315535,
                ],
            ),
            (
                true,
                false,
                1.0,
                [
                    0.866206216082881,
                    0.414174668495656,
                    0.09935414424111944,
                    -0.31771090281203707,
                    1.014174668495656,
                    1.9092572658772873,
                    1.6202269363591517,
                    -0.1992684042066748,
                ],
            ),
            (
                true,
                true,
                0.0905933269900327,
                [
                    0.0919319011935858,
                    0.09157855650611219,
                    0.21946630654286653,
                    0.16413555343498024,
                    0.1459345527001318,
                    0.18764960621891336,
                    0.20510580759346875,
                    0.16075185070508907,
                ],
            ),
        ] {
            let desired = given.then_some(&desired[..]);
            let (found, alpha) = closest_stft_dual_window(&win, 3, desired, scaled).expect("dual");
            assert!((alpha - factor).abs() < 1e-12);
            for (a, b) in found.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{a} {b}");
            }
        }
    }

    #[test]
    fn cola_with_any_hop() {
        // For the hop 3 the sums are 5, 6 and 5
        let win = [0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
        assert!(check_cola_condition(&win, 4, 1e-12));
        assert!(check_cola_condition(&win, 2, 1e-12));
        assert!(!check_cola_condition(&win, 3, 0.1));
        assert!(!check_cola_condition(&[1.0; 8], 3, 0.1));
        assert!(check_cola_condition(&[1.0; 9], 3, 1e-12));
        assert!(!check_cola_condition(&[1.0; 2], 3, 0.1));
        assert!(closest_stft_dual_window(&[0.0, 1.0, 1.0, 1.0], 4, None, false).is_err());
    }
}
