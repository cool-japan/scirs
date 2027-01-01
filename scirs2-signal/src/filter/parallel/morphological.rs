//! Parallel morphological filtering operations
//!
//! This module provides parallel implementations of morphological operations
//! including erosion, dilation, opening, and closing for shape-based filtering.

use super::types::MorphologicalOperation;
use crate::blocks::map_blocks;
use crate::error::{SignalError, SignalResult};

/// Parallel morphological filtering operations
///
/// Applies morphological operations (erosion, dilation, opening, closing)
/// in parallel for efficient shape-based filtering. The structuring element is flat: its positive
/// values mark the samples that belong to it. Samples beyond the ends of the signal are left out.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `structuring_element` - Structuring element for morphological operation
/// * `operation` - Type of morphological operation
/// * `chunk_size` - Size of chunks for parallel processing
///
/// # Returns
///
/// * Morphologically filtered signal
pub fn parallel_morphological_filter(
    signal: &[f64],
    structuring_element: &[f64],
    operation: MorphologicalOperation,
    chunk_size: Option<usize>,
) -> SignalResult<Vec<f64>> {
    let size = structuring_element.len();
    if !structuring_element.iter().any(|value| *value > 0.0) {
        return Err(SignalError::ValueError(
            "The structuring element needs a positive value".to_string(),
        ));
    }

    let apply = |x: &[f64], at: fn(&[f64], usize, &[f64], usize) -> f64| {
        map_blocks(x.len(), chunk_size, |part| {
            Ok(part.map(|i| at(x, i, structuring_element, size)).collect())
        })
    };
    match operation {
        MorphologicalOperation::Erosion => apply(signal, apply_erosion),
        MorphologicalOperation::Dilation => apply(signal, apply_dilation),
        MorphologicalOperation::Opening => apply(&apply(signal, apply_erosion)?, apply_dilation),
        MorphologicalOperation::Closing => apply(&apply(signal, apply_dilation)?, apply_erosion),
    }
}

/// Apply erosion operation at a specific index
pub(crate) fn apply_erosion(signal: &[f64], idx: usize, se: &[f64], selen: usize) -> f64 {
    let half_se = selen / 2;
    let mut min_val = f64::INFINITY;

    for (k, &se_val) in se.iter().enumerate() {
        if se_val > 0.0 {
            let sig_idx = idx + k;
            if sig_idx >= half_se && sig_idx - half_se < signal.len() {
                min_val = min_val.min(signal[sig_idx - half_se]);
            }
        }
    }

    if min_val == f64::INFINITY {
        0.0
    } else {
        min_val
    }
}

/// Apply dilation operation at a specific index
///
/// The structuring element is reflected: sample `j` of the signal counts for `idx` if `idx` lies in
/// the window that [`apply_erosion`] uses for `j`. Only so are openings and closings idempotent for
/// structuring elements that are not symmetric.
pub(crate) fn apply_dilation(signal: &[f64], idx: usize, se: &[f64], selen: usize) -> f64 {
    let half_se = selen / 2;
    let largest = se
        .iter()
        .enumerate()
        .filter(|(_, value)| **value > 0.0)
        .filter_map(|(k, _)| signal.get((idx + half_se).checked_sub(k)?))
        .fold(f64::NEG_INFINITY, |max, value| max.max(*value));

    if largest == f64::NEG_INFINITY {
        0.0
    } else {
        largest
    }
}

/// Parallel gray-scale morphological reconstruction
///
/// Performs morphological reconstruction using parallel processing.
/// Useful for advanced morphological operations like filling holes.
///
/// # Arguments
///
/// * `marker` - Marker image/signal
/// * `mask` - Mask image/signal (constraint)
/// * `structuring_element` - Structuring element
/// * `operation` - Either dilation or erosion based reconstruction
/// * `max_iterations` - Maximum number of iterations
///
/// # Returns
///
/// * Reconstructed signal
pub fn parallel_morphological_reconstruction(
    marker: &[f64],
    mask: &[f64],
    structuring_element: &[f64],
    operation: MorphologicalOperation,
    max_iterations: usize,
) -> SignalResult<Vec<f64>> {
    if marker.len() != mask.len() {
        return Err(SignalError::ValueError(
            "Marker and mask must have the same length".to_string(),
        ));
    }

    // The marker grows (or shrinks) by the elementary operation; an opening or a closing would not
    // spread it at all
    let operation = match operation {
        MorphologicalOperation::Dilation | MorphologicalOperation::Closing => {
            MorphologicalOperation::Dilation
        }
        MorphologicalOperation::Erosion | MorphologicalOperation::Opening => {
            MorphologicalOperation::Erosion
        }
    };
    let mut current = marker.to_vec();
    let mut previous;

    for _iteration in 0..max_iterations {
        previous = current.clone();

        // Apply morphological operation
        current = parallel_morphological_filter(&current, structuring_element, operation, None)?;

        // Apply constraint (point-wise min/max with mask)
        match operation {
            MorphologicalOperation::Dilation | MorphologicalOperation::Closing => {
                // For dilation-based reconstruction, take minimum with mask
                for (i, &mask_val) in mask.iter().enumerate() {
                    current[i] = current[i].min(mask_val);
                }
            }
            MorphologicalOperation::Erosion | MorphologicalOperation::Opening => {
                // For erosion-based reconstruction, take maximum with mask
                for (i, &mask_val) in mask.iter().enumerate() {
                    current[i] = current[i].max(mask_val);
                }
            }
        }

        // Check for convergence
        let mut converged = true;
        for (curr, prev) in current.iter().zip(previous.iter()) {
            if (curr - prev).abs() > 1e-10 {
                converged = false;
                break;
            }
        }

        if converged {
            break;
        }
    }

    Ok(current)
}

/// Parallel top-hat transform
///
/// Computes white and black top-hat transforms using parallel processing.
/// Useful for extracting bright and dark features respectively.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `structuring_element` - Structuring element
/// * `top_hat_type` - "white" for white top-hat, "black" for black top-hat
///
/// # Returns
///
/// * Top-hat transformed signal
pub fn parallel_top_hat_transform(
    signal: &[f64],
    structuring_element: &[f64],
    top_hat_type: &str,
) -> SignalResult<Vec<f64>> {
    match top_hat_type {
        "white" => {
            // White top-hat = original - opening
            let opened = parallel_morphological_filter(
                signal,
                structuring_element,
                MorphologicalOperation::Opening,
                None,
            )?;

            let result: Vec<f64> = signal
                .iter()
                .zip(opened.iter())
                .map(|(&orig, &open)| orig - open)
                .collect();

            Ok(result)
        }
        "black" => {
            // Black top-hat = closing - original
            let closed = parallel_morphological_filter(
                signal,
                structuring_element,
                MorphologicalOperation::Closing,
                None,
            )?;

            let result: Vec<f64> = closed
                .iter()
                .zip(signal.iter())
                .map(|(&close, &orig)| close - orig)
                .collect();

            Ok(result)
        }
        _ => Err(SignalError::ValueError(format!(
            "Unknown top-hat type: {}. Use 'white' or 'black'",
            top_hat_type
        ))),
    }
}

/// Parallel morphological gradient
///
/// Computes morphological gradient using parallel processing.
/// Gradient = dilation - erosion
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `structuring_element` - Structuring element
///
/// # Returns
///
/// * Morphological gradient signal
pub fn parallel_morphological_gradient(
    signal: &[f64],
    structuring_element: &[f64],
) -> SignalResult<Vec<f64>> {
    let filter =
        |operation| parallel_morphological_filter(signal, structuring_element, operation, None);
    let dilated = filter(MorphologicalOperation::Dilation)?;
    let eroded = filter(MorphologicalOperation::Erosion)?;

    // Compute gradient = dilation - erosion
    let gradient: Vec<f64> = dilated
        .iter()
        .zip(eroded.iter())
        .map(|(&d, &e)| d - e)
        .collect();

    Ok(gradient)
}

/// Create standard structuring elements
///
/// Generates common structuring elements for morphological operations.
///
/// # Arguments
///
/// * `shape` - Shape of structuring element ("line", "disk", "rectangle")
/// * `size` - Size parameter (length for line, radius for disk, etc.)
///
/// # Returns
///
/// * Structuring element as vector
pub fn create_structuring_element(shape: &str, size: usize) -> SignalResult<Vec<f64>> {
    match shape {
        "line" => {
            // Line structuring element
            Ok(vec![1.0; size])
        }
        "disk" => {
            // Approximation of disk structuring element for 1D
            // Use a symmetric pattern that approximates circular shape
            if size == 0 {
                return Err(SignalError::ValueError(
                    "Size must be greater than 0".to_string(),
                ));
            }

            let radius = size as f64;
            let length = 2 * size + 1;
            let mut element = vec![0.0; length];
            let center = size;

            for i in 0..length {
                let distance = (i as f64 - center as f64).abs();
                if distance <= radius {
                    element[i] = 1.0;
                }
            }

            Ok(element)
        }
        "rectangle" => {
            // Rectangle structuring element (same as line for 1D)
            Ok(vec![1.0; size])
        }
        _ => Err(SignalError::ValueError(format!(
            "Unknown structuring element shape: {}",
            shape
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_morphological_filter() {
        let signal = vec![0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0];
        let structuring_element = vec![1.0, 1.0, 1.0];

        let result = parallel_morphological_filter(
            &signal,
            &structuring_element,
            MorphologicalOperation::Erosion,
            None,
        );

        assert!(result.is_ok());
        let filtered = result.expect("Operation failed");
        assert_eq!(filtered.len(), signal.len());
    }

    #[test]
    fn test_morphological_operations() {
        let signal = vec![1.0, 3.0, 2.0, 4.0, 1.0];
        let se = vec![1.0, 1.0, 1.0];

        // Test erosion
        let eroded =
            parallel_morphological_filter(&signal, &se, MorphologicalOperation::Erosion, None)
                .expect("Operation failed");
        assert_eq!(eroded.len(), signal.len());

        // Test dilation
        let dilated =
            parallel_morphological_filter(&signal, &se, MorphologicalOperation::Dilation, None)
                .expect("Operation failed");
        assert_eq!(dilated.len(), signal.len());

        // Test opening
        let opened =
            parallel_morphological_filter(&signal, &se, MorphologicalOperation::Opening, None)
                .expect("Operation failed");
        assert_eq!(opened.len(), signal.len());

        // Test closing
        let closed =
            parallel_morphological_filter(&signal, &se, MorphologicalOperation::Closing, None)
                .expect("Operation failed");
        assert_eq!(closed.len(), signal.len());
    }

    #[test]
    fn test_parallel_top_hat_transform() {
        let signal = vec![0.0, 1.0, 5.0, 1.0, 0.0, 3.0, 0.0];
        let se = vec![1.0, 1.0, 1.0];

        // Test white top-hat
        let white_top_hat =
            parallel_top_hat_transform(&signal, &se, "white").expect("Operation failed");
        assert_eq!(white_top_hat.len(), signal.len());

        // Test black top-hat
        let black_top_hat =
            parallel_top_hat_transform(&signal, &se, "black").expect("Operation failed");
        assert_eq!(black_top_hat.len(), signal.len());

        // Test invalid type
        let result = parallel_top_hat_transform(&signal, &se, "invalid");
        assert!(result.is_err());
    }

    #[test]
    fn test_parallel_morphological_gradient() {
        let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0];
        let se = vec![1.0, 1.0, 1.0];

        let gradient = parallel_morphological_gradient(&signal, &se).expect("Operation failed");
        assert_eq!(gradient.len(), signal.len());

        // Gradient should be non-negative
        for &val in &gradient {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_create_structuring_element() {
        // Test line element
        let line = create_structuring_element("line", 5).expect("Operation failed");
        assert_eq!(line.len(), 5);
        assert!(line.iter().all(|&x| x == 1.0));

        // Test disk element
        let disk = create_structuring_element("disk", 3).expect("Operation failed");
        assert_eq!(disk.len(), 7); // 2*3 + 1

        // Test invalid shape
        let result = create_structuring_element("invalid", 3);
        assert!(result.is_err());
    }

    #[test]
    fn test_parallel_morphological_reconstruction() {
        let marker = vec![0.5, 1.0, 0.5, 2.0, 0.5];
        let mask = vec![1.0, 2.0, 1.0, 3.0, 1.0];
        let se = vec![1.0, 1.0, 1.0];

        let reconstructed = parallel_morphological_reconstruction(
            &marker,
            &mask,
            &se,
            MorphologicalOperation::Dilation,
            10,
        )
        .expect("Operation failed");

        assert_eq!(reconstructed.len(), marker.len());

        // Check that result is constrained by mask
        for (i, &val) in reconstructed.iter().enumerate() {
            assert!(val <= mask[i]);
        }
    }

    #[test]
    fn test_apply_erosion_dilation() {
        let signal = vec![1.0, 3.0, 2.0, 4.0, 1.0];
        let se = vec![1.0, 1.0, 1.0];

        let eroded = apply_erosion(&signal, 2, &se, 3);
        let dilated = apply_dilation(&signal, 2, &se, 3);

        assert!(eroded <= signal[2]); // Erosion should not increase values
        assert!(dilated >= signal[2]); // Dilation should not decrease values
    }
}
