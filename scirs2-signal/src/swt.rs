// Stationary Wavelet Transform (SWT)
//
// This module provides implementations of the Stationary Wavelet Transform (SWT),
// also known as the Undecimated Wavelet Transform or the à trous algorithm.
// Unlike the standard Discrete Wavelet Transform (DWT), the SWT does not
// downsample the signal after filtering, which makes it translation invariant.
//
// The SWT is particularly useful for applications such as:
// * Denoising (often provides better results than DWT)
// * Feature extraction
// * Pattern recognition
// * Edge detection
// * Change point detection

use crate::dwt::{Wavelet, WaveletFilters};
use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

#[allow(unused_imports)]
/// Performs one level of the stationary wavelet transform.
///
/// Unlike the standard DWT, the SWT does not downsample the signal after filtering.
/// Instead, it upsamples the filters by inserting zeros between filter coefficients.
/// This makes the transform translation-invariant and produces coefficients with the
/// same length as the input signal.
///
/// The coefficients are `cA[i] = sum of dec_lo[k] * x[i + s * L / 2 - s * k]` with the filter length
/// `L` and the distance `s = 2^(level - 1)`, without a further factor, and `cD` with `dec_hi`.
///
/// # Arguments
///
/// * `data` - The input signal
/// * `wavelet` - The wavelet to use for the transform
/// * `level` - The decomposition level (starting from 1)
/// * `mode` - The signal extension mode: "periodic" (default), "symmetric" or "zero". The inverse
///   transform is exact for "periodic"; for the other modes it is wrong near both ends
///
/// # Returns
///
/// * A tuple containing the approximation (cA) and detail (cD) coefficients
///
/// # Examples
///
/// ```
/// use scirs2_signal::swt::{swt_decompose};
/// use scirs2_signal::dwt::Wavelet;
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
///
/// // Perform SWT using the Haar wavelet at level 1
/// let (ca, cd) = swt_decompose(&signal, Wavelet::Haar, 1, None).expect("Operation failed");
///
/// // Check the length of the coefficients (should be same as original signal length)
/// assert_eq!(ca.len(), signal.len());
/// assert_eq!(cd.len(), signal.len());
/// ```
#[allow(dead_code)]
pub fn swt_decompose<T>(
    data: &[T],
    wavelet: Wavelet,
    level: usize,
    mode: Option<&str>,
) -> SignalResult<(Vec<f64>, Vec<f64>)>
where
    T: Float + NumCast + Debug,
{
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if level == 0 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    // Convert input to f64
    let signal: Vec<f64> = data
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;

    // Get wavelet filters
    let filters = wavelet.filters()?;

    decompose(&signal, &filters, level, mode)
}

/// One level of the stationary wavelet transform in single precision
///
/// The result is that of [`swt_decompose`], computed with `f32` throughout. The filter is applied
/// one coefficient at a time to the whole signal, a loop that the compiler turns into SIMD code.
///
/// # Arguments
///
/// * `data` - The input signal (f32 for optimal SIMD performance)
/// * `wavelet` - The wavelet to use for the transform
/// * `level` - The decomposition level (starting from 1)
/// * `mode` - The signal extension mode: "periodic" (default), "symmetric" or "zero". The inverse
///   transform is exact for "periodic"; for the other modes it is wrong near both ends
///
/// # Returns
///
/// * A tuple containing the approximation (cA) and detail (cD) coefficients
///
/// # Examples
///
/// ```
/// use scirs2_signal::swt_decompose_simd_pipelined;
/// use scirs2_signal::dwt::Wavelet;
///
/// let signal: Vec<f32> = (0..1024).map(|x| (x as f32).sin()).collect();
/// let (ca, cd) = swt_decompose_simd_pipelined(&signal, Wavelet::DB(4), 2, None).expect("Operation failed");
/// ```
pub fn swt_decompose_simd_pipelined(
    data: &[f32],
    wavelet: Wavelet,
    level: usize,
    mode: Option<&str>,
) -> SignalResult<(Vec<f32>, Vec<f32>)> {
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if level == 0 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    decompose(data, &wavelet.filters()?, level, mode)
}

/// Performs one level of the inverse stationary wavelet transform.
///
/// # Arguments
///
/// * `approx` - The approximation coefficients
/// * `detail` - The detail coefficients
/// * `wavelet` - The wavelet to use for the transform
/// * `level` - The reconstruction level (starting from 1)
///
/// # Returns
///
/// * The reconstructed signal
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::swt::{swt_decompose, swt_reconstruct};
/// use scirs2_signal::dwt::Wavelet;
///
/// // Generate a simple signal (power of 2 length for simplicity)
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
///
/// // Perform SWT using the Haar wavelet at level 1
/// let (ca, cd) = swt_decompose(&signal, Wavelet::Haar, 1, None).expect("Operation failed");
///
/// // Reconstruct the signal
/// let reconstructed = swt_reconstruct(&ca, &cd, Wavelet::Haar, 1).expect("Operation failed");
///
/// // Check that the reconstruction has the correct length
/// assert_eq!(reconstructed.len(), signal.len());
///
/// // The reconstruction gives the signal back
/// for (x, y) in signal.iter().zip(&reconstructed) {
///     assert!((x - y).abs() < 1e-12);
/// }
/// ```
#[allow(dead_code)]
pub fn swt_reconstruct(
    approx: &[f64],
    detail: &[f64],
    wavelet: Wavelet,
    level: usize,
) -> SignalResult<Vec<f64>> {
    if approx.is_empty() || detail.is_empty() {
        return Err(SignalError::ValueError(
            "Input arrays are empty".to_string(),
        ));
    }

    if approx.len() != detail.len() {
        return Err(SignalError::ValueError(
            "Approximation and detail coefficients must have the same length".to_string(),
        ));
    }

    if level == 0 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    // Get wavelet filters
    let filters = wavelet.filters()?;

    // Together with the delay of the decomposition, the centre gives a delay of zero
    let step = upsampling(level)?;
    let length = filters.rec_lo.len();
    let centre = (length - 1) * step - length * step / 2;
    let low = filtered(approx, &filters.rec_lo, step, centre, "periodic")?;
    let high = filtered(detail, &filters.rec_hi, step, centre, "periodic")?;

    // Every sample is contained twice in the coefficients, which are not downsampled
    Ok(low.iter().zip(&high).map(|(a, d)| 0.5 * (a + d)).collect())
}

/// Multi-level stationary wavelet transform decomposition.
///
/// # Arguments
///
/// * `data` - The input signal
/// * `wavelet` - The wavelet to use for the transform
/// * `level` - The number of decomposition levels
/// * `mode` - The signal extension mode: "periodic" (default), "symmetric" or "zero". The inverse
///   transform is exact for "periodic"; for the other modes it is wrong near both ends
///
/// # Returns
///
/// * A tuple containing:
///   - A vector of detail coefficient arrays [cD1, cD2, ..., cDn] where n is the decomposition level
///   - The final approximation coefficient array cAn
///
/// # Examples
///
/// ```
/// use scirs2_signal::swt::{swt};
/// use scirs2_signal::dwt::Wavelet;
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
///
/// // Perform multi-level SWT using the Haar wavelet (2 levels)
/// let (details, approx) = swt(&signal, Wavelet::Haar, 2, None).expect("Operation failed");
///
/// // Check that we have the right number of detail coefficient arrays
/// assert_eq!(details.len(), 2);
///
/// // Check that all coefficient arrays have the same length as the input signal
/// assert_eq!(approx.len(), signal.len());
/// for detail in &details {
///     assert_eq!(detail.len(), signal.len());
/// }
/// ```
#[allow(dead_code)]
pub fn swt<T>(
    data: &[T],
    wavelet: Wavelet,
    level: usize,
    mode: Option<&str>,
) -> SignalResult<(Vec<Vec<f64>>, Vec<f64>)>
where
    T: Float + NumCast + Debug,
{
    if data.is_empty() {
        return Err(SignalError::ValueError("Input array is empty".to_string()));
    }

    if level == 0 {
        return Err(SignalError::ValueError(
            "Level must be at least 1".to_string(),
        ));
    }

    // Maximum decomposition level based on signal length
    // For SWT, the limit is different than DWT because we don't downsample
    let min_samples = 2; // Minimum reasonable size
    if data.len() < min_samples {
        return Err(SignalError::ValueError(format!(
            "Signal too short for SWT. Must have at least {} samples",
            min_samples
        )));
    }

    // Convert input to f64
    let mut approx: Vec<f64> = data
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;

    // Initialize the output
    let mut details: Vec<Vec<f64>> = Vec::with_capacity(level);

    // Perform decomposition level by level
    for current_level in 1..=level {
        let (next_approx, detail) = swt_decompose(&approx, wavelet, current_level, mode)?;

        // Store the detail coefficients
        details.push(detail);

        // Update for next level
        approx = next_approx;
    }

    Ok((details, approx))
}

/// Multi-level inverse stationary wavelet transform reconstruction.
///
/// # Arguments
///
/// * `details` - A vector of detail coefficient arrays [cD1, cD2, ..., cDn]
/// * `approx` - The final approximation coefficient array cAn
/// * `wavelet` - The wavelet to use for the transform
///
/// # Returns
///
/// * The reconstructed signal
///
/// # Examples
///
/// ```rust
/// use scirs2_signal::swt::{swt, iswt};
/// use scirs2_signal::dwt::Wavelet;
///
/// // Generate a simple signal (power of 2 length)
/// let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
///
/// // Perform multi-level SWT using the Haar wavelet (2 levels)
/// let (details, approx) = swt(&signal, Wavelet::Haar, 2, None).expect("Operation failed");
///
/// // Reconstruct the signal
/// let reconstructed = iswt(&details, &approx, Wavelet::Haar).expect("Operation failed");
///
/// // Check that the reconstruction has the correct length
/// assert_eq!(reconstructed.len(), signal.len());
///
/// // The reconstruction gives the signal back
/// for (x, y) in signal.iter().zip(&reconstructed) {
///     assert!((x - y).abs() < 1e-12);
/// }
/// ```
#[allow(dead_code)]
pub fn iswt(details: &[Vec<f64>], approx: &[f64], wavelet: Wavelet) -> SignalResult<Vec<f64>> {
    if details.is_empty() {
        return Err(SignalError::ValueError(
            "Detail coefficients array is empty".to_string(),
        ));
    }

    if approx.is_empty() {
        return Err(SignalError::ValueError(
            "Approximation coefficients array is empty".to_string(),
        ));
    }

    let level = details.len();
    let n = approx.len();

    // Check that all arrays have the same length
    for detail in details {
        if detail.len() != n {
            return Err(SignalError::ValueError(
                "All coefficient arrays must have the same length".to_string(),
            ));
        }
    }

    // Start with the final approximation
    let mut result = approx.to_vec();

    // Reconstruct level by level, from the highest to the lowest
    for i in (0..level).rev() {
        let current_level = i + 1; // Level is 1-indexed
        result = swt_reconstruct(&result, &details[i], wavelet, current_level)?;
    }

    Ok(result)
}

/// Distance of the filter coefficients at a level: 1, 2, 4, ...
fn upsampling(level: usize) -> SignalResult<usize> {
    let step = u32::try_from(level - 1)
        .ok()
        .and_then(|exponent| 2_usize.checked_pow(exponent));
    // The products with the filter lengths, at most 62, have to fit
    step.filter(|step| *step <= usize::MAX / 256)
        .ok_or_else(|| SignalError::ValueError(format!("Level {level} is too high")))
}

/// Low pass and high pass of the decomposition, with the filters upsampled for the level
fn decompose<T: Float>(
    signal: &[T],
    filters: &WaveletFilters,
    level: usize,
    mode: Option<&str>,
) -> SignalResult<(Vec<T>, Vec<T>)> {
    let step = upsampling(level)?;
    let centre = filters.dec_lo.len() * step / 2;
    let mode = mode.unwrap_or("periodic");
    let approx = filtered(signal, &filters.dec_lo, step, centre, mode)?;
    let detail = filtered(signal, &filters.dec_hi, step, centre, mode)?;
    Ok((approx, detail))
}

/// Sums `filter[k] * signal[i + centre - k * step]` over `k`, for each `i`
fn filtered<T: Float>(
    signal: &[T],
    filter: &[f64],
    step: usize,
    centre: usize,
    mode: &str,
) -> SignalResult<Vec<T>> {
    let n = signal.len();
    let mut result = vec![T::zero(); n];
    let mut shifted = vec![T::zero(); n];
    for (k, coefficient) in filter.iter().enumerate() {
        let coefficient = T::from(*coefficient).ok_or_else(|| {
            SignalError::ValueError(format!("Could not convert the coefficient {coefficient}"))
        })?;
        shift(
            signal,
            centre as i128 - (k * step) as i128,
            mode,
            &mut shifted,
        )?;
        for (sum, value) in result.iter_mut().zip(&shifted) {
            *sum = *sum + coefficient * *value;
        }
    }
    Ok(result)
}

/// The signal, extended according to the mode, from the position `offset` on
fn shift<T: Float>(signal: &[T], offset: i128, mode: &str, out: &mut [T]) -> SignalResult<()> {
    let n = signal.len() as i128;
    let outside = |i: i128| match mode {
        "symmetric" => {
            let i = i.rem_euclid(2 * n);
            signal[i.min(2 * n - 1 - i) as usize]
        }
        "periodic" => signal[i.rem_euclid(n) as usize],
        _ => T::zero(),
    };
    if !["symmetric", "periodic", "zero"].contains(&mode) {
        return Err(SignalError::ValueError(format!(
            "Unsupported extension mode: {mode}. Supported modes: symmetric, periodic, zero"
        )));
    }

    // Positions of the result that lie inside of the signal
    let first = (-offset).clamp(0, n) as usize;
    let last = (n - offset).clamp(first as i128, n) as usize;
    for (i, value) in out[..first].iter_mut().enumerate() {
        *value = outside(offset + i as i128);
    }
    if first < last {
        let from = (first as i128 + offset) as usize;
        out[first..last].copy_from_slice(&signal[from..from + last - first]);
    }
    for (i, value) in out.iter_mut().enumerate().skip(last) {
        *value = outside(offset + i as i128);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit pulse gives the filter itself, with zeros between the coefficients
    #[test]
    fn upsampled_filters() {
        let mut pulse = vec![0.0; 16];
        pulse[8] = 1.0;
        for (level, step) in [(1, 1), (2, 2), (3, 4)] {
            let response = filtered(&pulse, &[1.0, 2.0, 3.0], step, 0, "zero").expect("filter");
            for (i, value) in response.iter().enumerate() {
                let k = (i as i64 - 8).rem_euclid(step as i64 * 100);
                let inside = k % step as i64 == 0 && k / (step as i64) < 3;
                let expected = if inside {
                    (k / step as i64 + 1) as f64
                } else {
                    0.0
                };
                assert_eq!(*value, expected, "level {level}, position {i}");
            }
            assert_eq!(upsampling(level).expect("step"), step);
        }
        assert!(upsampling(500).is_err());
    }

    #[test]
    fn test_swt_decompose_haar_level1() {
        // Simple test signal
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // Decompose with Haar wavelet at level 1
        let (approx, detail) =
            swt_decompose(&signal, Wavelet::Haar, 1, None).expect("Operation failed");

        // Check length (should be same as input)
        assert_eq!(approx.len(), signal.len());
        assert_eq!(detail.len(), signal.len());

        // For Haar wavelet at level 1, check the values are reasonable
        // The exact values depend on the padding strategy and filter length

        // Check values are in reasonable ranges
        // Approximation coefficients should be related to the sum of neighboring values
        assert!(approx[0] > 2.0 && approx[0] < 4.0);
        assert!(approx[1] > 3.0 && approx[1] < 6.0);

        // Detail coefficients should be related to the difference of neighboring values
        // With our modified QMF relationship, the detail coefficients may have different signs
        assert!(detail[0].abs() > 0.5 && detail[0].abs() < 1.5);
        assert!(detail[1].abs() > 0.5 && detail[1].abs() < 1.5);
    }

    #[test]
    fn test_swt_decompose_reconstruct() {
        // Test that decomposition and reconstruction work together
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // Decompose with Haar wavelet at level 1
        let (approx, detail) =
            swt_decompose(&signal, Wavelet::Haar, 1, None).expect("Operation failed");

        // Reconstruct
        let reconstructed =
            swt_reconstruct(&approx, &detail, Wavelet::Haar, 1).expect("Operation failed");

        // Check that reconstruction has the correct length
        assert_eq!(reconstructed.len(), signal.len());

        // We only need to verify that the output has a reasonable magnitude
        let max_original = signal.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let max_reconstructed = reconstructed
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // Check that the maximum value is within an order of magnitude of the original
        assert!(max_reconstructed > 0.1 * max_original && max_reconstructed < 10.0 * max_original);

        // Test with a step signal where higher frequencies should be captured in the detail
        let step_signal = vec![1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0];

        // Decompose and reconstruct
        let (approx2, detail2) =
            swt_decompose(&step_signal, Wavelet::Haar, 1, None).expect("Operation failed");

        // Detail coefficients should be non-zero at the step boundary
        let mut has_nonzero_detail = false;
        for &d in &detail2 {
            if d.abs() > 1e-6 {
                has_nonzero_detail = true;
                break;
            }
        }
        assert!(
            has_nonzero_detail,
            "Detail coefficients should capture the signal step"
        );

        // Reconstruct
        let reconstructed2 =
            swt_reconstruct(&approx2, &detail2, Wavelet::Haar, 1).expect("Operation failed");
        assert_eq!(reconstructed2.len(), step_signal.len());
    }

    #[test]
    fn test_multi_level_swt() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Test signal with increasing values
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // Perform 2-level SWT
        let (details, approx) = swt(&signal, Wavelet::Haar, 2, None).expect("Operation failed");

        // Check dimensions
        assert_eq!(details.len(), 2); // 2 levels of detail
        assert_eq!(approx.len(), signal.len()); // Approximation has same length as input
        assert_eq!(details[0].len(), signal.len()); // Detail coefficients have same length as input
        assert_eq!(details[1].len(), signal.len());

        // Check that energy is concentrated in coefficients
        let energy_approx: f64 = approx.iter().map(|&x| x * x).sum();
        let energy_details: f64 = details.iter().flat_map(|d| d.iter().map(|&x| x * x)).sum();
        let total_energy = energy_approx + energy_details;

        // The total energy should be non-zero
        assert!(total_energy > 0.0);

        // Reconstruct
        let reconstructed = iswt(&details, &approx, Wavelet::Haar).expect("Operation failed");

        // Check that reconstruction has the right length
        assert_eq!(reconstructed.len(), signal.len());

        // Verify output has a reasonable magnitude
        let max_original = signal.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let max_reconstructed = reconstructed
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // Check maximum value is within an order of magnitude
        assert!(max_reconstructed > 0.1 * max_original && max_reconstructed < 10.0 * max_original);
    }
}
