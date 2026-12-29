use scirs2_core::ndarray::s;
// Savitzky-Golay filtering
//
// This module provides functions for Savitzky-Golay filtering, which is
// used for smoothing data and computing derivatives.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

#[allow(unused_imports)]
/// Compute the coefficients for a 1-D Savitzky-Golay FIR filter.
///
/// # Arguments
///
/// * `window_length` - The length of the filter window (i.e., the number of coefficients).
///   Must be an odd positive integer >= `polyorder + 1`.
/// * `polyorder` - The order of the polynomial used to fit the samples.
///   Must be less than `window_length`.
/// * `deriv` - The order of the derivative to compute. Default is 0, which means to filter
///   the data without differentiating.
/// * `delta` - The spacing of the samples to which the filter will be applied.
///   Default is 1.0. This is only used if deriv > 0.
/// * `pos` - If not None, it specifies evaluation position within the window.
///   Default is the middle of the window.
/// * `use_conv` - If true, the coefficients are ordered to be used in a convolution.
///   If false, the order is reversed, so the filter is applied by dotting the coefficients
///   with the data set. Default is true.
///
/// # Returns
///
/// * The filter coefficients as an array of length `window_length`.
///
/// # Examples
///
/// ```
/// use scirs2_signal::savgol_coeffs;
///
/// // Create filter coefficients for a 5-point window, quadratic polynomial
/// let coeffs = savgol_coeffs(5, 2, None, None, None, None).expect("Operation failed");
/// ```
///
/// # References
///
/// A. Savitzky, M. J. E. Golay, "Smoothing and Differentiation of Data by
/// Simplified Least Squares Procedures." Analytical Chemistry, 1964, 36 (8),
/// pp 1627-1639.
#[allow(dead_code)]
pub fn savgol_coeffs(
    window_length: usize,
    polyorder: usize,
    deriv: Option<usize>,
    delta: Option<f64>,
    pos: Option<f64>,
    use_conv: Option<bool>,
) -> SignalResult<Array1<f64>> {
    // Validate parameters
    if polyorder >= window_length {
        return Err(SignalError::ValueError(
            "polyorder must be less than window_length".to_string(),
        ));
    }

    if window_length % 2 == 0 {
        return Err(SignalError::ValueError(
            "window_length must be odd".to_string(),
        ));
    }

    // Default parameters
    let deriv_val = deriv.unwrap_or(0);
    let delta_val = delta.unwrap_or(1.0);
    let use_conv_val = use_conv.unwrap_or(true);

    // Calculate position if not specified
    let halflen = window_length / 2;
    let pos_val = pos.unwrap_or(halflen as f64);

    if !(0.0 <= pos_val && pos_val < window_length as f64) {
        return Err(SignalError::ValueError(
            "pos must be nonnegative and less than window_length".to_string(),
        ));
    }

    // If the derivative order is greater than the polynomial order, return zeros
    if deriv_val > polyorder {
        return Ok(Array1::zeros(window_length));
    }

    let coeffs = fit_weights(window_length, polyorder, deriv_val, delta_val, pos_val);
    Ok(if use_conv_val {
        coeffs.slice(s![..;-1]).to_owned()
    } else {
        coeffs
    })
}

/// Weights of the samples in a window for the derivative at `pos` of the polynomial that fits them
/// best
///
/// For the matrix `V` of the powers of the scaled positions, `V = Q R` and the derivatives `d` of
/// the powers at `pos`, the weights are `Q R^-T d`.
fn fit_weights(
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    pos: f64,
) -> Array1<f64> {
    let scale = (window_length as f64 / 2.0).max(1.0);
    let x = Array1::from_shape_fn(window_length, |i| (i as f64 - pos) / scale);
    // Only the power `deriv` has a derivative of this order that is not zero at x = 0
    let wanted = (1..=deriv).fold(1.0, |f, k| f * k as f64 / (scale * delta));

    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(polyorder + 1);
    let mut solution: Vec<f64> = Vec::with_capacity(polyorder + 1);
    let mut weights = Array1::zeros(window_length);
    for power in 0..=polyorder {
        let mut column = x.mapv(|x| x.powi(power as i32));
        let mut rest = if power == deriv { wanted } else { 0.0 };
        // The second pass removes what rounding leaves of the first
        for _ in 0..2 {
            for (q, y) in basis.iter().zip(&solution) {
                let r = q.dot(&column);
                column.scaled_add(-r, q);
                rest -= r * y;
            }
        }
        let norm = column.dot(&column).sqrt();
        column /= norm;
        weights.scaled_add(rest / norm, &column);
        basis.push(column);
        solution.push(rest / norm);
    }
    weights
}

/// Apply a Savitzky-Golay filter to an array.
///
/// This is a 1-D filter that smooths data (or computes derivatives) by fitting
/// a polynomial to segments of the data and then evaluating the polynomial at
/// the center (or another position) of the window.
///
/// # Arguments
///
/// * `x` - The input signal
/// * `window_length` - The length of the filter window (i.e., the number of coefficients).
///   Must be a positive odd integer >= `polyorder + 2`.
/// * `polyorder` - The order of the polynomial used to fit the samples.
///   Must be less than `window_length`.
/// * `deriv` - The order of the derivative to compute. Default is 0, which means to filter
///   the data without differentiating.
/// * `delta` - The spacing of the samples to which the filter will be applied.
///   Default is 1.0. This is only used if deriv > 0.
/// * `mode` - Determines how the edges of the signal are handled. Options are:
///    - "interp": Use polynomial interpolation at the edges (default)
///    - "mirror": Reflect the signal at the edges
///    - "constant": Pad with a constant value
///    - "nearest": Pad with the nearest value
///    - "wrap": Wrap around the signal at the edges
/// * `cval` - Value to use for constant padding when mode="constant". Default is 0.0.
///
/// # Returns
///
/// * The filtered data with the same shape as the input.
///
/// # Examples
///
/// ```
/// use scirs2_signal::savgol_filter;
///
/// // Generate a noisy signal
/// let x: Vec<f64> = (0..100).map(|i| i as f64 / 10.0 + (i as f64 / 5.0).sin()).collect();
///
/// // Apply a Savitzky-Golay filter
/// let smoothed = savgol_filter(&x, 11, 2, None, None, None, None).expect("Operation failed");
/// ```
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn savgol_filter<T>(
    x: &[T],
    window_length: usize,
    polyorder: usize,
    deriv: Option<usize>,
    delta: Option<f64>,
    mode: Option<&str>,
    cval: Option<f64>,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    // Validate parameters
    if x.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if window_length % 2 == 0 {
        return Err(SignalError::ValueError(
            "window_length must be odd".to_string(),
        ));
    }

    if polyorder >= window_length {
        return Err(SignalError::ValueError(
            "polyorder must be less than window_length".to_string(),
        ));
    }

    // Default parameters
    let deriv_val = deriv.unwrap_or(0);
    let delta_val = delta.unwrap_or(1.0);
    let mode_val = mode.unwrap_or("interp");
    let cval_val = cval.unwrap_or(0.0);

    // Convert input to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;

    // Handle different modes
    match mode_val {
        "interp" => {
            // Check if window_length is valid for interp mode
            if window_length > x.len() {
                return Err(SignalError::ValueError(
                    "If mode is 'interp', window_length must be less than or equal to the size of x".to_string(),
                ));
            }

            // Get filter coefficients
            let coeffs = savgol_coeffs(
                window_length,
                polyorder,
                Some(deriv_val),
                Some(delta_val),
                None,
                Some(true),
            )?;

            let halflen = window_length / 2;
            let n = x.len();
            let mut output = vec![0.0f64; n];

            // Convolution in the interior
            for i in halflen..n - halflen {
                output[i] = (0..window_length)
                    .map(|j| coeffs[j] * x_f64[i + halflen - j])
                    .sum();
            }

            // At the edges, the polynomial of the first and of the last window
            if deriv_val <= polyorder {
                for i in 0..halflen {
                    let pos = i as f64;
                    let left = fit_weights(window_length, polyorder, deriv_val, delta_val, pos);
                    output[i] = left.iter().zip(&x_f64).map(|(w, x)| w * x).sum();
                    let pos = (window_length - 1 - i) as f64;
                    let right = fit_weights(window_length, polyorder, deriv_val, delta_val, pos);
                    output[n - 1 - i] = right
                        .iter()
                        .zip(&x_f64[n - window_length..])
                        .map(|(w, x)| w * x)
                        .sum();
                }
            }

            Ok(output)
        }
        "mirror" | "constant" | "nearest" | "wrap" => {
            // Get filter coefficients
            let coeffs = savgol_coeffs(
                window_length,
                polyorder,
                Some(deriv_val),
                Some(delta_val),
                None,
                Some(true),
            )?;

            let halflen = (window_length / 2) as isize;
            let n = x_f64.len() as isize;
            let sample = |i: isize| -> f64 {
                if (0..n).contains(&i) {
                    return x_f64[i as usize];
                }
                let inside = match mode_val {
                    "constant" => return cval_val,
                    "nearest" => i.clamp(0, n - 1),
                    "wrap" => i.rem_euclid(n),
                    // Reflection at the first and at the last sample
                    _ => {
                        let period = (2 * (n - 1)).max(1);
                        let i = i.rem_euclid(period);
                        i.min(period - i)
                    }
                };
                x_f64[inside.min(n - 1) as usize]
            };
            let y = (0..n)
                .map(|i| {
                    (0..window_length as isize)
                        .map(|j| coeffs[j as usize] * sample(i + halflen - j))
                        .sum()
                })
                .collect();

            Ok(y)
        }
        _ => Err(SignalError::ValueError(format!(
            "mode must be 'mirror', 'constant', 'nearest', 'wrap', or 'interp', got '{}'",
            mode_val
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    #[test]
    fn test_savgol_coeffs_basic() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Test with window_length = 5, polyorder = 2
        let coeffs = savgol_coeffs(5, 2, None, None, None, None).expect("Operation failed");
        let expected = [-0.08571429, 0.34285714, 0.48571429, 0.34285714, -0.08571429];

        assert_eq!(coeffs.len(), 5);
        for (a, b) in coeffs.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_savgol_coeffs_deriv() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Test with derivative = 1
        let coeffs = savgol_coeffs(5, 2, Some(1), None, None, None).expect("Operation failed");
        let expected = [0.2, 0.1, 0.0, -0.1, -0.2];

        assert_eq!(coeffs.len(), 5);
        for (a, b) in coeffs.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_savgol_filter_smooth() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a signal with a known shape
        let t: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
        let mut x: Vec<f64> = t.iter().map(|&t| t.sin()).collect();

        // Add fixed-pattern noise instead of random noise for reproducible tests
        x.iter_mut().enumerate().for_each(|(i, val)| {
            *val += 0.1 * (i as f64 / 5.0).sin();
        });

        // Apply Savitzky-Golay filter
        let smoothed = savgol_filter(&x, 11, 2, None, None, None, None).expect("Operation failed");

        // Check length
        assert_eq!(smoothed.len(), x.len());

        // Check that the filter coeficients are applied correctly
        // The coefficients are:
        // [-0.084, 0.021, 0.103, 0.161, 0.196, 0.207, 0.196, 0.161, 0.103, 0.021, -0.084]
        // We'll manually verify a few points in the middle of the signal
        let mid = 50;
        let window_size = 11;
        let half_win = window_size / 2;
        let expected_mid = -0.084 * x[mid - half_win]
            + 0.021 * x[mid - half_win + 1]
            + 0.103 * x[mid - half_win + 2]
            + 0.161 * x[mid - half_win + 3]
            + 0.196 * x[mid - half_win + 4]
            + 0.207 * x[mid]
            + 0.196 * x[mid + 1]
            + 0.161 * x[mid + 2]
            + 0.103 * x[mid + 3]
            + 0.021 * x[mid + 4]
            - 0.084 * x[mid + 5];
        assert_relative_eq!(smoothed[mid], expected_mid, epsilon = 1e-3);
    }

    // This helper function is kept for potential future use
    #[allow(dead_code)]
    fn variance(x: &[f64]) -> f64 {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        var
    }

    #[test]
    fn test_savgol_filter_modes() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple signal
        let x: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

        // Test different modes
        let interp =
            savgol_filter(&x, 5, 2, None, None, Some("interp"), None).expect("Operation failed");
        let mirror =
            savgol_filter(&x, 5, 2, None, None, Some("mirror"), None).expect("Operation failed");
        let constant =
            savgol_filter(&x, 5, 2, None, None, Some("constant"), None).expect("Operation failed");
        let nearest =
            savgol_filter(&x, 5, 2, None, None, Some("nearest"), None).expect("Operation failed");
        let wrap =
            savgol_filter(&x, 5, 2, None, None, Some("wrap"), None).expect("Operation failed");

        // Ensure all results have the same length as the input
        assert_eq!(interp.len(), x.len());
        assert_eq!(mirror.len(), x.len());
        assert_eq!(constant.len(), x.len());
        assert_eq!(nearest.len(), x.len());
        assert_eq!(wrap.len(), x.len());

        // Test against known values for middle points (should be the same for all modes)
        // Middle points have a full window
        for i in 2..7 {
            assert_relative_eq!(interp[i], mirror[i], epsilon = 1e-6);
            assert_relative_eq!(interp[i], constant[i], epsilon = 1e-6);
            assert_relative_eq!(interp[i], nearest[i], epsilon = 1e-6);
            assert_relative_eq!(interp[i], wrap[i], epsilon = 1e-6);
        }
    }
}
