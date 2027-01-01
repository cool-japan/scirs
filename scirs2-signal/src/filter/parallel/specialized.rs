//! Parallel specialized filtering operations
//!
//! This module provides parallel implementations of specialized filters
//! including CIC filters, minimum phase conversion, group delay calculation,
//! and matched filtering.

use crate::blocks::{convolution_at, convolve_range, map_blocks};
use crate::error::{SignalError, SignalResult};
use crate::filter::application::group_delay;

/// Parallel cascaded integrator-comb (CIC) filter
///
/// Implements a CIC filter with parallel processing for efficient
/// decimation filtering. CIC filters are particularly useful for
/// high decimation ratios in digital down-conversion. The combs delay by one output sample.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `decimation_factor` - Decimation factor
/// * `num_stages` - Number of integrator-comb stages
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * CIC filtered and decimated signal; as usual for this filter, its gain is
///   `decimation_factor` to the power of `num_stages`
pub fn parallel_cic_filter(
    signal: &[f64],
    decimation_factor: usize,
    num_stages: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if decimation_factor == 0 || num_stages == 0 {
        return Err(SignalError::ValueError(
            "Decimation factor and number of stages must be positive".to_string(),
        ));
    }

    // N integrators, the decimation by R and N combs with a delay of one output sample are the filter
    // (1 + z^-1 + ... + z^-(R - 1))^N and the decimation. This form has no sums that grow with the
    // length of the signal.
    let boxcar = vec![1.0; decimation_factor];
    let mut coefficients = vec![1.0];
    for _ in 0..num_stages {
        coefficients = convolve_range(
            &coefficients,
            &boxcar,
            0..coefficients.len() + decimation_factor - 1,
            None,
        )?;
    }
    map_blocks(
        signal.len().div_ceil(decimation_factor),
        chunk_size,
        |part| {
            Ok(part
                .map(|i| convolution_at(signal, &coefficients, i * decimation_factor))
                .collect())
        },
    )
}

/// Parallel implementation of minimum phase conversion
///
/// This is [`minimum_phase`](crate::filter::application::minimum_phase): the roots of one polynomial
/// are not computed in parallel, and `_chunk_size` is not used.
pub fn parallel_minimum_phase(
    b: &[f64],
    discrete_time: bool,
    _chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    crate::filter::application::minimum_phase(b, discrete_time)
}

/// Parallel implementation of group delay calculation
///
/// Computes the group delay of a filter at specified frequencies using
/// parallel processing for improved performance.
pub fn parallel_group_delay(
    b: &[f64],
    a: &[f64],
    w: &[f64],
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if b.is_empty() || a.is_empty() {
        return Err(SignalError::ValueError(
            "Filter coefficients cannot be empty".to_string(),
        ));
    }

    map_blocks(w.len(), chunk_size, |part| group_delay(b, a, &w[part]))
}

/// Parallel matched filter implementation
///
/// Creates a matched filter for the given template with parallel processing
/// for correlation computation.
///
/// Output `i` is the scalar product of the template with the signal from sample `i` on, divided by the
/// norm of the template if `normalize` is set.
pub fn parallel_matched_filter(
    template: &[f64],
    signal: &[f64],
    normalize: bool,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if template.is_empty() || signal.is_empty() {
        return Err(SignalError::ValueError(
            "Template and signal cannot be empty".to_string(),
        ));
    }

    let template_len = template.len();
    let signal_len = signal.len();

    if signal_len < template_len {
        return Err(SignalError::ValueError(
            "Signal must be longer than template".to_string(),
        ));
    }

    let energy: f64 = template.iter().map(|x| x * x).sum();
    let scale = if !normalize {
        1.0
    } else if energy > 0.0 {
        energy.sqrt().recip()
    } else {
        return Err(SignalError::ValueError(
            "A template of zeros cannot be normalized".to_string(),
        ));
    };
    map_blocks(signal_len - template_len + 1, chunk_size, |part| {
        Ok(part
            .map(|i| {
                let products = template.iter().zip(&signal[i..]).map(|(t, x)| t * x);
                products.sum::<f64>() * scale
            })
            .collect())
    })
}

/// Parallel Wiener filter implementation
///
/// Implements Wiener filtering for noise reduction using parallel processing.
/// Wiener filter minimizes mean square error between desired and actual output.
///
/// The two powers are all that is known here: signal and noise are taken as white. The samples beside
/// the current one then hold no information about it, and the best filter of every length is the
/// factor `signal_power / (signal_power + noise_power)`. For a signal with correlated samples use
/// [`crate::wiener`].
///
/// # Arguments
///
/// * `signal` - Input noisy signal
/// * `noise_power` - Estimated noise power
/// * `signal_power` - Estimated signal power
/// * `filter_length` - Length of the Wiener filter; all its coefficients but the first are 0
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Wiener filtered signal
pub fn parallel_wiener_filter(
    signal: &[f64],
    noise_power: f64,
    signal_power: f64,
    filter_length: usize,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if signal.is_empty() || filter_length == 0 {
        return Err(SignalError::ValueError(
            "Signal and filter length must be non-zero".to_string(),
        ));
    }

    if noise_power <= 0.0 || signal_power <= 0.0 {
        return Err(SignalError::ValueError(
            "Noise and signal power must be positive".to_string(),
        ));
    }

    let gain = signal_power / (signal_power + noise_power);
    map_blocks(signal.len(), chunk_size, |part| {
        Ok(signal[part].iter().map(|x| gain * x).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_parallel_cic_filter() {
        let signal: Vec<f64> = (0..1000)
            .map(|i| (2.0 * PI * i as f64 / 50.0).sin())
            .collect();

        let result = parallel_cic_filter(&signal, 4, 3, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len() / 4); // Should be decimated by factor of 4
    }

    #[test]
    fn test_parallel_minimum_phase() {
        let coefficients = vec![1.0, 0.5, 0.25, 0.125];
        let result = parallel_minimum_phase(&coefficients, true, None).expect("Operation failed");
        assert_eq!(result.len(), coefficients.len());
    }

    #[test]
    fn test_parallel_group_delay() {
        let b = vec![1.0, 0.5];
        let a = vec![1.0, -0.25];
        let frequencies: Vec<f64> = (0..10).map(|i| PI * i as f64 / 10.0).collect();

        let result = parallel_group_delay(&b, &a, &frequencies, None).expect("Operation failed");
        assert_eq!(result.len(), frequencies.len());
    }

    #[test]
    fn test_parallel_matched_filter() {
        let template = vec![1.0, 0.5, 0.25];
        let signal: Vec<f64> = (0..100)
            .map(|i| (2.0 * PI * i as f64 / 20.0).sin())
            .collect();

        let result =
            parallel_matched_filter(&template, &signal, true, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len() - template.len() + 1);
    }

    #[test]
    fn test_parallel_wiener_filter() {
        let signal: Vec<f64> = (0..200)
            .map(|i| {
                (2.0 * PI * i as f64 / 30.0).sin() + 0.1 * scirs2_core::random::random::<f64>()
            })
            .collect();

        let result = parallel_wiener_filter(&signal, 0.01, 1.0, 5, None).expect("Operation failed");
        assert_eq!(result.len(), signal.len());
    }

    #[test]
    fn test_specialized_filter_error_conditions() {
        // CIC filter with zero decimation factor
        let signal = vec![1.0, 2.0, 3.0];
        let result = parallel_cic_filter(&signal, 0, 2, None);
        assert!(result.is_err());

        // Empty coefficients for minimum phase
        let result = parallel_minimum_phase(&[], true, None);
        assert!(result.is_err());

        // Empty filter coefficients for group delay
        let frequencies = vec![0.1, 0.2, 0.3];
        let result = parallel_group_delay(&[], &[1.0], &frequencies, None);
        assert!(result.is_err());

        // Signal shorter than template for matched filter
        let template = vec![1.0, 2.0, 3.0, 4.0];
        let signal = vec![1.0, 2.0];
        let result = parallel_matched_filter(&template, &signal, false, None);
        assert!(result.is_err());

        // Negative power for Wiener filter
        let signal = vec![1.0, 2.0, 3.0];
        let result = parallel_wiener_filter(&signal, -1.0, 1.0, 3, None);
        assert!(result.is_err());
    }
}
