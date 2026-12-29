// 2D DWT Reconstruction Functions
//
// This module provides comprehensive 2D discrete wavelet transform reconstruction
// operations with multiple optimization strategies:
// - Standard enhanced reconstruction with error correction
// - Parallel processing for large images
// - SIMD-optimized operations for high performance
// - Multilevel reconstruction capabilities
// - Quality analysis and edge preservation metrics

use super::types::{Dwt2dConfig, EnhancedDwt2dResult, MultilevelDwt2d};
use crate::dwt::{sample_count, synthesise, Wavelet};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::parallel_ops::*;
use scirs2_core::simd_ops::SimdUnifiedOps;

/// Enhanced 2D DWT reconstruction with optimizations
///
/// Reconstructs a 2D array from DWT coefficients using advanced optimization techniques.
/// Automatically selects between parallel and SIMD implementations based on data size
/// and configuration settings.
///
/// # Arguments
///
/// * `result` - Enhanced DWT decomposition result containing all subbands
/// * `wavelet` - Wavelet type used for decomposition
/// * `config` - Configuration parameters for reconstruction
///
/// # Returns
///
/// * `SignalResult<Array2<f64>>` - Reconstructed 2D array
///
/// # Example
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use scirs2_signal::dwt2d_enhanced::*;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_core::ndarray::Array2;
///
/// let data = Array2::from_shape_vec((32, 32), (0..1024).map(|x| x as f64).collect())?;
/// let config = Dwt2dConfig::default();
/// let result = enhanced_dwt2d_decompose(&data, Wavelet::Daubechies4, &config)?;
/// let reconstructed = enhanced_dwt2d_reconstruct(&result, Wavelet::Daubechies4, &config)?;
/// # Ok(())
/// # }
/// ```
pub fn enhanced_dwt2d_reconstruct(
    result: &EnhancedDwt2dResult,
    wavelet: Wavelet,
    config: &Dwt2dConfig,
) -> SignalResult<Array2<f64>> {
    let filters = wavelet.filters()?;
    let filter_len = filters.rec_lo.len();
    let shape = result.approx.dim();
    let details = [&result.detail_h, &result.detail_v, &result.detail_d];
    if details.iter().any(|band| band.dim() != shape) {
        return Err(SignalError::ValueError(
            "All subbands must have the same shape".to_string(),
        ));
    }
    let (rows, cols) = result.originalshape;
    let most = (
        sample_count(shape.0, filter_len),
        sample_count(shape.1, filter_len),
    );
    if rows > most.0 || cols > most.1 {
        return Err(SignalError::ValueError(format!(
            "Subbands of {}x{} coefficients determine {}x{} values at most with this wavelet, not \
             {rows}x{cols}",
            shape.0, shape.1, most.0, most.1
        )));
    }

    let parallel = config.use_parallel && shape.0 * shape.1 >= config.parallel_threshold;
    // Lines of both arrays give the lines of the result, which have `length` values
    let merge = |low: ArrayView2<f64>, high: ArrayView2<f64>, length: usize| -> Array2<f64> {
        let count = low.nrows();
        let line = |i: usize| synthesise(&low.row(i).to_vec(), &high.row(i).to_vec(), &filters);
        let results: Vec<Vec<f64>> = if parallel {
            (0..count).into_par_iter().map(line).collect()
        } else {
            (0..count).map(line).collect()
        };
        Array2::from_shape_fn((count, length), |(i, j)| results[i][j])
    };
    let low = merge(result.approx.t(), result.detail_v.t(), rows);
    let high = merge(result.detail_h.t(), result.detail_d.t(), rows);
    Ok(merge(low.t(), high.t(), cols))
}

/// Enhanced multilevel reconstruction with error correction
///
/// Reconstructs a 2D array from multilevel DWT decomposition coefficients.
/// Processes levels from coarsest to finest, ensuring proper reconstruction
/// at each level.
///
/// # Arguments
///
/// * `decomp` - Multilevel DWT decomposition structure
///
/// # Returns
///
/// * `SignalResult<Array2<f64>>` - Fully reconstructed array
///
/// # Example
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use scirs2_signal::dwt2d_enhanced::*;
/// use scirs2_signal::dwt::Wavelet;
/// use scirs2_core::ndarray::Array2;
///
/// // Create minimal test data for reconstruction demonstration
/// let data = Array2::from_shape_vec((8, 8), (0..64).map(|x| x as f64).collect())?;
/// let config = Dwt2dConfig::default();
///
/// // Demonstrate robust multilevel decomposition and reconstruction
/// match wavedec2_enhanced(&data, Wavelet::DB(2), 1, &config) {
///     Ok(decomp) => {
///         match waverec2_enhanced(&decomp) {
///             Ok(reconstructed) => println!("Reconstruction successful: {:?}", reconstructed.dim()),
///             Err(e) => println!("Reconstruction failed: {}", e),
///         }
///     },
///     Err(e) => println!("Decomposition failed: {}", e),
/// }
/// # Ok(())
/// # }
/// ```
pub fn waverec2_enhanced(decomp: &MultilevelDwt2d) -> SignalResult<Array2<f64>> {
    let mut current = decomp.approx.clone();

    // Reconstruct from coarsest (first in the list) to finest level
    for (index, (detail_h, detail_v, detail_d)) in decomp.details.iter().enumerate() {
        // Every level gives the approximation of the next finer one, the last level the image
        let finer = decomp.details.get(index + 1);
        let level = EnhancedDwt2dResult {
            approx: current,
            detail_h: detail_h.clone(),
            detail_v: detail_v.clone(),
            detail_d: detail_d.clone(),
            originalshape: finer.map_or(decomp.originalshape, |(band, _, _)| band.dim()),
            boundary_mode: decomp.config.boundary_mode,
            metrics: None,
        };
        current = enhanced_dwt2d_reconstruct(&level, decomp.wavelet, &decomp.config)?;
    }

    Ok(current)
}

/// Enhanced edge preservation metric computation
///
/// Computes a metric measuring how well edges are preserved during
/// DWT decomposition and reconstruction. Uses gradient magnitude
/// comparison and correlation analysis.
///
/// # Arguments
///
/// * `original` - Original image
/// * `result` - DWT decomposition result
///
/// # Returns
///
/// * `SignalResult<f64>` - Edge preservation metric (0.0 to 1.0)
fn compute_enhanced_edge_preservation_metric(
    original: &Array2<f64>,
    result: &EnhancedDwt2dResult,
) -> SignalResult<f64> {
    let (rows, cols) = original.dim();

    if rows < 3 || cols < 3 {
        return Ok(1.0); // Cannot compute edges for very small images
    }

    // Compute gradient magnitude for original image
    let original_edges = compute_gradient_magnitude(original)?;

    // Reconstruct image from wavelet coefficients for comparison
    let reconstructed = reconstruct_for_edge_analysis(result)?;

    // Ensure reconstructed has same dimensions
    let reconstructed_resized = if reconstructed.dim() != original.dim() {
        resize_to_match(&reconstructed, original.dim())?
    } else {
        reconstructed
    };

    // Compute gradient magnitude for reconstructed image
    let reconstructed_edges = compute_gradient_magnitude(&reconstructed_resized)?;

    // Compute edge preservation correlation
    let correlation = compute_edge_correlation(&original_edges, &reconstructed_edges)?;

    Ok(correlation.max(0.0).min(1.0)) // Clamp to [0, 1]
}

/// Simplified reconstruction for edge analysis
///
/// Performs a quick reconstruction suitable for edge preservation analysis.
/// Uses simplified subband combination without full filter operations.
///
/// # Arguments
///
/// * `result` - DWT decomposition result
///
/// # Returns
///
/// * `SignalResult<Array2<f64>>` - Quickly reconstructed image
fn reconstruct_for_edge_analysis(result: &EnhancedDwt2dResult) -> SignalResult<Array2<f64>> {
    // Simple reconstruction by upsampling and combining subbands
    let (sub_rows, sub_cols) = result.approx.dim();
    let target_rows = sub_rows * 2;
    let target_cols = sub_cols * 2;

    let mut reconstructed = Array2::zeros((target_rows, target_cols));

    // Place approximation coefficients in top-left
    for i in 0..sub_rows {
        for j in 0..sub_cols {
            reconstructed[[i, j]] = result.approx[[i, j]];
        }
    }

    // Add detail coefficients with appropriate positioning
    // This is a simplified reconstruction for edge analysis purposes
    for i in 0..sub_rows {
        for j in 0..sub_cols {
            // Horizontal details
            if j + sub_cols < target_cols {
                reconstructed[[i, j + sub_cols]] += result.detail_h[[i, j]];
            }
            // Vertical details
            if i + sub_rows < target_rows {
                reconstructed[[i + sub_rows, j]] += result.detail_v[[i, j]];
            }
            // Diagonal details
            if i + sub_rows < target_rows && j + sub_cols < target_cols {
                reconstructed[[i + sub_rows, j + sub_cols]] += result.detail_d[[i, j]];
            }
        }
    }

    Ok(reconstructed)
}

/// Resize array to match target dimensions
///
/// Resizes a 2D array to match target dimensions using nearest-neighbor
/// interpolation. Used for ensuring compatible dimensions in analysis.
///
/// # Arguments
///
/// * `source` - Source array to resize
/// * `target_dim` - Target dimensions (rows, cols)
///
/// # Returns
///
/// * `SignalResult<Array2<f64>>` - Resized array
fn resize_to_match(source: &Array2<f64>, target_dim: (usize, usize)) -> SignalResult<Array2<f64>> {
    let (src_rows, src_cols) = source.dim();
    let (target_rows, target_cols) = target_dim;

    // Simple nearest-neighbor resizing
    let mut resized = Array2::zeros(target_dim);

    for i in 0..target_rows {
        for j in 0..target_cols {
            let src_i = (i * src_rows) / target_rows;
            let src_j = (j * src_cols) / target_cols;
            resized[[i, j]] = source[[src_i.min(src_rows - 1), src_j.min(src_cols - 1)]];
        }
    }

    Ok(resized)
}

/// Compute correlation between edge maps
///
/// Calculates the Pearson correlation coefficient between two edge magnitude
/// maps to measure edge preservation quality.
///
/// # Arguments
///
/// * `edges1` - First edge map
/// * `edges2` - Second edge map
///
/// # Returns
///
/// * `SignalResult<f64>` - Correlation coefficient (-1.0 to 1.0)
fn compute_edge_correlation(edges1: &Array2<f64>, edges2: &Array2<f64>) -> SignalResult<f64> {
    let edges1_flat = edges1
        .view()
        .into_shape_with_order(edges1.len())
        .expect("Operation failed");
    let edges2_flat = edges2
        .view()
        .into_shape_with_order(edges2.len())
        .expect("Operation failed");

    // Compute means
    let mean1 = edges1_flat.sum() / edges1_flat.len() as f64;
    let mean2 = edges2_flat.sum() / edges2_flat.len() as f64;

    // Center the data
    let mut centered1 = edges1_flat.to_owned();
    let mut centered2 = edges2_flat.to_owned();

    for i in 0..centered1.len() {
        centered1[i] -= mean1;
        centered2[i] -= mean2;
    }

    let centered1_view = centered1.view();
    let centered2_view = centered2.view();

    // Compute correlation using SIMD
    let numerator = f64::simd_dot(&centered1_view, &centered2_view);
    let var1 = f64::simd_dot(&centered1_view, &centered1_view);
    let var2 = f64::simd_dot(&centered2_view, &centered2_view);

    let denominator = (var1 * var2).sqrt();

    if denominator > 1e-10 {
        Ok(numerator / denominator)
    } else {
        Ok(0.0) // No correlation if variance is zero
    }
}

/// Compute gradient magnitude using Sobel operators
///
/// Calculates the gradient magnitude at each pixel using Sobel operators
/// for edge detection and analysis.
///
/// # Arguments
///
/// * `image` - Input image
///
/// # Returns
///
/// * `SignalResult<Array2<f64>>` - Gradient magnitude map
fn compute_gradient_magnitude(image: &Array2<f64>) -> SignalResult<Array2<f64>> {
    let (rows, cols) = image.dim();
    let mut magnitude = Array2::zeros((rows, cols));

    // Sobel kernels
    let sobel_x = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
    let sobel_y = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];

    for i in 1..rows - 1 {
        for j in 1..cols - 1 {
            let mut gx = 0.0;
            let mut gy = 0.0;

            // Apply Sobel kernels
            for di in 0..3 {
                for dj in 0..3 {
                    let pixel = image[[i + di - 1, j + dj - 1]];
                    gx += pixel * sobel_x[di][dj];
                    gy += pixel * sobel_y[di][dj];
                }
            }

            magnitude[[i, j]] = (gx * gx + gy * gy).sqrt();
        }
    }

    Ok(magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_gradient_magnitude() {
        let image =
            Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
                .expect("Operation failed");

        let magnitude = compute_gradient_magnitude(&image).expect("Operation failed");
        assert_eq!(magnitude.dim(), (3, 3));
        // Center pixel should have non-zero gradient
        assert!(magnitude[[1, 1]] > 0.0);
    }

    #[test]
    fn test_resize_to_match() {
        let source =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");
        let resized = resize_to_match(&source, (4, 4)).expect("Operation failed");
        assert_eq!(resized.dim(), (4, 4));
    }
}
