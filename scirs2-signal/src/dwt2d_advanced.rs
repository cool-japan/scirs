//! Advanced 2D Discrete Wavelet Transform Module
//!
//! This module provides enhanced 2D DWT capabilities with:
//!
//! - Advanced edge handling modes
//! - Perfect reconstruction guarantees
//! - Multi-level decomposition and reconstruction
//! - Energy-preserving transforms
//! - Quality metrics and validation
//!
//! ## Example
//!
//! ```rust
//! use scirs2_signal::dwt2d_advanced::{dwt2d_decompose, dwt2d_reconstruct, EdgeMode2D};
//! use scirs2_signal::dwt::Wavelet;
//! use scirs2_core::ndarray::Array2;
//!
//! // Create test image
//! let image = Array2::from_shape_fn((64, 64), |(i, j)| (i * j) as f64 / 64.0);
//!
//! // Decompose with gradient-preserving edge handling
//! let result = dwt2d_decompose(&image, Wavelet::DB(4), EdgeMode2D::GradientPreserving);
//! match result {
//!     Ok(coeffs) => println!("LL shape: {:?}", coeffs.ll.dim()),
//!     Err(e) => eprintln!("Decomposition failed: {}", e),
//! }
//! ```

use crate::dwt::{analyse, coefficient_count, sample_count, synthesise, Wavelet, WaveletFilters};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array2;

// =============================================================================
// Types and Enums
// =============================================================================

/// Edge handling mode for 2D wavelet transforms
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EdgeMode2D {
    /// Symmetric reflection (half-sample)
    Symmetric,
    /// Symmetric reflection (whole-sample)
    Reflect,
    /// Periodic/circular extension
    Periodic,
    /// Zero padding
    Zero,
    /// Replicate edge values
    Replicate,
    /// Anti-symmetric extension
    AntiSymmetric,
    /// Gradient-preserving extrapolation
    GradientPreserving,
    /// Smooth polynomial extrapolation
    SmoothPoly,
}

/// Result of single-level 2D DWT decomposition
#[derive(Debug, Clone)]
pub struct Dwt2DCoeffs {
    /// Low-Low (approximation) coefficients
    pub ll: Array2<f64>,
    /// Low-High (horizontal detail) coefficients
    pub lh: Array2<f64>,
    /// High-Low (vertical detail) coefficients
    pub hl: Array2<f64>,
    /// High-High (diagonal detail) coefficients
    pub hh: Array2<f64>,
    /// Wavelet used for decomposition
    pub wavelet: Wavelet,
    /// Edge mode used
    pub edge_mode: EdgeMode2D,
    /// Original image dimensions
    pub original_shape: (usize, usize),
}

impl Dwt2DCoeffs {
    /// Get total energy of all coefficients
    pub fn total_energy(&self) -> f64 {
        let ll_energy: f64 = self.ll.iter().map(|&x| x * x).sum();
        let lh_energy: f64 = self.lh.iter().map(|&x| x * x).sum();
        let hl_energy: f64 = self.hl.iter().map(|&x| x * x).sum();
        let hh_energy: f64 = self.hh.iter().map(|&x| x * x).sum();
        ll_energy + lh_energy + hl_energy + hh_energy
    }

    /// Get approximation energy ratio
    pub fn approximation_ratio(&self) -> f64 {
        let ll_energy: f64 = self.ll.iter().map(|&x| x * x).sum();
        let total = self.total_energy();
        if total > 1e-12 {
            ll_energy / total
        } else {
            1.0
        }
    }
}

/// Multi-level 2D DWT result
#[derive(Debug, Clone)]
pub struct MultilevelDwt2D {
    /// Approximation coefficients at the coarsest level
    pub approx: Array2<f64>,
    /// Detail coefficients at each level (LH, HL, HH) from coarsest to finest
    pub details: Vec<(Array2<f64>, Array2<f64>, Array2<f64>)>,
    /// Wavelet used
    pub wavelet: Wavelet,
    /// Edge mode used
    pub edge_mode: EdgeMode2D,
    /// Original shape
    pub original_shape: (usize, usize),
    /// Number of decomposition levels
    pub levels: usize,
}

impl MultilevelDwt2D {
    /// Get all coefficient shapes for debugging/validation
    pub fn get_shapes(&self) -> Vec<(usize, usize)> {
        let mut shapes = vec![self.approx.dim()];
        for (lh, _, _) in &self.details {
            shapes.push(lh.dim());
        }
        shapes
    }
}

// =============================================================================
// Edge Extension Functions
// =============================================================================

/// Extend a 1D signal for filtering
fn extend_1d(signal: &[f64], filter_len: usize, mode: EdgeMode2D) -> Vec<f64> {
    let n = signal.len();
    let pad = filter_len - 1;
    let mut extended = vec![0.0; n + 2 * pad];

    // Copy original signal
    extended[pad..pad + n].copy_from_slice(signal);

    match mode {
        EdgeMode2D::Symmetric => {
            // Half-sample symmetric
            for i in 0..pad {
                let k = i % (2 * n);
                let k = k.min(2 * n - 1 - k);
                extended[pad - 1 - i] = signal[k];
                extended[pad + n + i] = signal[n - 1 - k];
            }
        }
        EdgeMode2D::Reflect => {
            // Whole-sample symmetric (excludes boundary sample)
            let period = (2 * n - 2).max(1);
            for i in 0..pad {
                let k = (i + 1) % period;
                let k = k.min(period - k).min(n - 1);
                extended[pad - 1 - i] = signal[k];
                extended[pad + n + i] = signal[n - 1 - k];
            }
        }
        EdgeMode2D::Periodic => {
            for i in 0..pad {
                extended[pad - 1 - i] = signal[n - 1 - i % n];
                extended[pad + n + i] = signal[i % n];
            }
        }
        EdgeMode2D::Zero => {
            // Already initialized to zero
        }
        EdgeMode2D::Replicate => {
            for i in 0..pad {
                extended[i] = signal[0];
                extended[pad + n + i] = signal[n - 1];
            }
        }
        EdgeMode2D::AntiSymmetric => {
            for i in 0..pad {
                let idx = i.min(n - 1);
                extended[pad - 1 - i] = 2.0 * signal[0] - signal[idx];
                // Safe saturating subtraction to avoid usize underflow
                let back_idx = n.saturating_sub(1).saturating_sub(i);
                extended[pad + n + i] = 2.0 * signal[n - 1] - signal[back_idx];
            }
        }
        EdgeMode2D::GradientPreserving => {
            if n >= 2 {
                let left_grad = signal[0] - signal[1];
                let right_grad = signal[n - 1] - signal[n - 2];
                for i in 0..pad {
                    extended[pad - 1 - i] = signal[0] + left_grad * (i + 1) as f64;
                    extended[pad + n + i] = signal[n - 1] + right_grad * (i + 1) as f64;
                }
            } else {
                // Fallback to replicate
                for i in 0..pad {
                    extended[i] = signal[0];
                    extended[pad + n + i] = signal[n - 1];
                }
            }
        }
        EdgeMode2D::SmoothPoly => {
            // Quadratic extrapolation using first/last 3 points
            if n >= 3 {
                // Left side polynomial fit
                let a0 = signal[0];
                let a1 = signal[1];
                let a2 = signal[2];
                // Lagrange interpolation for extrapolation
                for i in 0..pad {
                    let t = -(i as f64 + 1.0);
                    extended[pad - 1 - i] = a0 * (t - 1.0) * (t - 2.0) / 2.0 - a1 * t * (t - 2.0)
                        + a2 * t * (t - 1.0) / 2.0;
                }

                // Right side polynomial fit
                let b0 = signal[n - 3];
                let b1 = signal[n - 2];
                let b2 = signal[n - 1];
                for i in 0..pad {
                    let t = (n as f64 - 3.0) + 3.0 + i as f64;
                    let t_norm = t - (n as f64 - 3.0);
                    extended[pad + n + i] = b0 * (t_norm - 1.0) * (t_norm - 2.0) / 2.0
                        - b1 * t_norm * (t_norm - 2.0)
                        + b2 * t_norm * (t_norm - 1.0) / 2.0;
                }
            } else {
                // Fallback to symmetric
                for i in 0..pad {
                    extended[pad - 1 - i] = signal[i.min(n - 1)];
                    extended[pad + n + i] = signal[(n - 1).saturating_sub(i)];
                }
            }
        }
    }

    extended
}

// =============================================================================
// Core 2D DWT Functions
// =============================================================================

/// Perform single-level 2D DWT decomposition
///
/// Decomposes a 2D array into four subbands: LL (approximation),
/// LH (horizontal detail), HL (vertical detail), and HH (diagonal detail).
///
/// # Arguments
/// * `data` - Input 2D array
/// * `wavelet` - Wavelet to use
/// * `mode` - Edge handling mode
///
/// # Returns
/// * Dwt2DCoeffs containing the four subbands, each with `(n + filter length - 1) / 2` coefficients
///   along an axis of `n` values; with fewer ones the edges could not be reconstructed
pub fn dwt2d_decompose(
    data: &Array2<f64>,
    wavelet: Wavelet,
    mode: EdgeMode2D,
) -> SignalResult<Dwt2DCoeffs> {
    let (rows, cols) = data.dim();
    if rows < 2 || cols < 2 {
        return Err(SignalError::ValueError(
            "Input array must be at least 2x2".to_string(),
        ));
    }

    let filters = wavelet.filters()?;
    let filter_len = filters.dec_lo.len();
    let out_rows = coefficient_count(rows, filter_len);
    let out_cols = coefficient_count(cols, filter_len);

    // Step 1: Filter rows
    let mut row_lo = Array2::zeros((rows, out_cols));
    let mut row_hi = Array2::zeros((rows, out_cols));

    for i in 0..rows {
        let row: Vec<f64> = data.row(i).to_vec();
        let (lo, hi) = convolve_and_downsample(&row, &filters, mode);

        for (j, (&l, &h)) in lo.iter().zip(hi.iter()).enumerate() {
            if j < out_cols {
                row_lo[[i, j]] = l;
                row_hi[[i, j]] = h;
            }
        }
    }

    // Step 2: Filter columns
    let mut ll = Array2::zeros((out_rows, out_cols));
    let mut lh = Array2::zeros((out_rows, out_cols));
    let mut hl = Array2::zeros((out_rows, out_cols));
    let mut hh = Array2::zeros((out_rows, out_cols));

    for j in 0..out_cols {
        let col_lo: Vec<f64> = row_lo.column(j).to_vec();
        let col_hi: Vec<f64> = row_hi.column(j).to_vec();

        let (ll_col, lh_col) = convolve_and_downsample(&col_lo, &filters, mode);
        let (hl_col, hh_col) = convolve_and_downsample(&col_hi, &filters, mode);

        for (i, ((&l1, &l2), (&h1, &h2))) in ll_col
            .iter()
            .zip(lh_col.iter())
            .zip(hl_col.iter().zip(hh_col.iter()))
            .enumerate()
        {
            if i < out_rows {
                ll[[i, j]] = l1;
                lh[[i, j]] = l2;
                hl[[i, j]] = h1;
                hh[[i, j]] = h2;
            }
        }
    }

    Ok(Dwt2DCoeffs {
        ll,
        lh,
        hl,
        hh,
        wavelet,
        edge_mode: mode,
        original_shape: (rows, cols),
    })
}

/// Reconstruct 2D signal from DWT coefficients
///
/// Performs inverse 2D DWT to reconstruct the original signal.
///
/// # Arguments
/// * `coeffs` - Dwt2DCoeffs from decomposition
///
/// # Returns
/// * Reconstructed 2D array
pub fn dwt2d_reconstruct(coeffs: &Dwt2DCoeffs) -> SignalResult<Array2<f64>> {
    let filters = coeffs.wavelet.filters()?;
    let filter_len = filters.rec_lo.len();

    let shape = coeffs.ll.dim();
    let (approx_rows, approx_cols) = shape;
    if [&coeffs.lh, &coeffs.hl, &coeffs.hh]
        .iter()
        .any(|band| band.dim() != shape)
    {
        return Err(SignalError::ValueError(
            "All subbands must have the same shape".to_string(),
        ));
    }
    let (out_rows, out_cols) = coeffs.original_shape;
    let (most_rows, most_cols) = (
        sample_count(approx_rows, filter_len),
        sample_count(approx_cols, filter_len),
    );
    if out_rows > most_rows || out_cols > most_cols {
        return Err(SignalError::ValueError(format!(
            "Subbands of {approx_rows}x{approx_cols} coefficients determine {most_rows}x{most_cols} \
             values at most with this wavelet, not {out_rows}x{out_cols}"
        )));
    }

    // Step 1: Upsample and filter columns
    let mut row_lo = Array2::zeros((out_rows, approx_cols));
    let mut row_hi = Array2::zeros((out_rows, approx_cols));

    for j in 0..approx_cols {
        let ll_col: Vec<f64> = coeffs.ll.column(j).to_vec();
        let lh_col: Vec<f64> = coeffs.lh.column(j).to_vec();
        let hl_col: Vec<f64> = coeffs.hl.column(j).to_vec();
        let hh_col: Vec<f64> = coeffs.hh.column(j).to_vec();

        let rec_lo = synthesise(&ll_col, &lh_col, &filters);
        let rec_hi = synthesise(&hl_col, &hh_col, &filters);

        for i in 0..out_rows.min(rec_lo.len()) {
            row_lo[[i, j]] = rec_lo[i];
            row_hi[[i, j]] = rec_hi[i];
        }
    }

    // Step 2: Upsample and filter rows
    let mut result = Array2::zeros((out_rows, out_cols));

    for i in 0..out_rows {
        let lo_row: Vec<f64> = row_lo.row(i).to_vec();
        let hi_row: Vec<f64> = row_hi.row(i).to_vec();

        let rec_row = synthesise(&lo_row, &hi_row, &filters);

        for j in 0..out_cols.min(rec_row.len()) {
            result[[i, j]] = rec_row[j];
        }
    }

    Ok(result)
}

/// Perform multi-level 2D DWT decomposition
///
/// # Arguments
/// * `data` - Input 2D array
/// * `wavelet` - Wavelet to use
/// * `levels` - Number of decomposition levels
/// * `mode` - Edge handling mode
///
/// # Returns
/// * MultilevelDwt2D containing all decomposition levels
pub fn wavedec2(
    data: &Array2<f64>,
    wavelet: Wavelet,
    levels: usize,
    mode: EdgeMode2D,
) -> SignalResult<MultilevelDwt2D> {
    let (rows, cols) = data.dim();

    // Calculate maximum possible levels
    let max_levels = (rows.min(cols) as f64).log2().floor() as usize;
    let actual_levels = levels.min(max_levels);

    if actual_levels == 0 {
        return Err(SignalError::ValueError(
            "Input too small for decomposition".to_string(),
        ));
    }

    let mut details = Vec::with_capacity(actual_levels);
    let mut current = data.clone();

    for _ in 0..actual_levels {
        if current.nrows() < 2 || current.ncols() < 2 {
            break;
        }

        let coeffs = dwt2d_decompose(&current, wavelet, mode)?;
        details.push((coeffs.lh, coeffs.hl, coeffs.hh));
        current = coeffs.ll;
    }

    // Reverse details so they go from coarsest to finest
    details.reverse();

    let levels = details.len();
    Ok(MultilevelDwt2D {
        approx: current,
        details,
        wavelet,
        edge_mode: mode,
        original_shape: (rows, cols),
        levels,
    })
}

/// Reconstruct from multi-level 2D DWT coefficients
///
/// # Arguments
/// * `decomp` - MultilevelDwt2D from wavedec2
///
/// # Returns
/// * Reconstructed 2D array
pub fn waverec2(decomp: &MultilevelDwt2D) -> SignalResult<Array2<f64>> {
    let mut current = decomp.approx.clone();

    // Process from coarsest (first in list) to finest (last in list)
    for (index, (lh, hl, hh)) in decomp.details.iter().enumerate() {
        // Every level gives the approximation of the next finer one, the last level the image
        let finer = decomp.details.get(index + 1);
        let coeffs = Dwt2DCoeffs {
            ll: current,
            lh: lh.clone(),
            hl: hl.clone(),
            hh: hh.clone(),
            wavelet: decomp.wavelet,
            edge_mode: decomp.edge_mode,
            original_shape: finer.map_or(decomp.original_shape, |(lh, _, _)| lh.dim()),
        };

        current = dwt2d_reconstruct(&coeffs)?;
    }

    Ok(current)
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Convolve with low and high pass filters and downsample by 2
fn convolve_and_downsample(
    signal: &[f64],
    filters: &WaveletFilters,
    mode: EdgeMode2D,
) -> (Vec<f64>, Vec<f64>) {
    analyse(&extend_1d(signal, filters.dec_lo.len(), mode), filters)
}

// =============================================================================
// Denoising with 2D DWT
// =============================================================================

/// 2D wavelet denoising with adaptive threshold
///
/// # Arguments
/// * `data` - Input noisy 2D array
/// * `wavelet` - Wavelet to use
/// * `levels` - Number of decomposition levels
/// * `mode` - Edge handling mode
/// * `threshold_multiplier` - Multiplier for threshold (default 1.0)
///
/// # Returns
/// * Denoised 2D array
pub fn denoise_2d(
    data: &Array2<f64>,
    wavelet: Wavelet,
    levels: usize,
    mode: EdgeMode2D,
    threshold_multiplier: f64,
) -> SignalResult<Array2<f64>> {
    // Decompose
    let mut decomp = wavedec2(data, wavelet, levels, mode)?;

    // Estimate noise from finest level HH coefficients
    let sigma = if !decomp.details.is_empty() {
        let (_, _, ref hh) = decomp.details[decomp.details.len() - 1];
        estimate_noise_2d_internal(hh)
    } else {
        1.0
    };

    // Apply thresholding to detail coefficients
    for (i, (lh, hl, hh)) in decomp.details.iter_mut().enumerate() {
        let level_scale = 2.0_f64.powi(i as i32);
        let threshold =
            sigma * threshold_multiplier * (2.0 * (lh.len() as f64).ln()).sqrt() / level_scale;

        apply_soft_threshold_2d(lh, threshold);
        apply_soft_threshold_2d(hl, threshold);
        apply_soft_threshold_2d(hh, threshold);
    }

    // Reconstruct
    waverec2(&decomp)
}

fn estimate_noise_2d_internal(coeffs: &Array2<f64>) -> f64 {
    let mut abs_vals: Vec<f64> = coeffs.iter().map(|&x| x.abs()).collect();
    abs_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = abs_vals.len();
    if n == 0 {
        return 1.0;
    }

    let median = if n % 2 == 0 {
        (abs_vals[n / 2 - 1] + abs_vals[n / 2]) / 2.0
    } else {
        abs_vals[n / 2]
    };

    // MAD to sigma conversion
    median / 0.6745
}

fn apply_soft_threshold_2d(coeffs: &mut Array2<f64>, threshold: f64) {
    for val in coeffs.iter_mut() {
        if val.abs() <= threshold {
            *val = 0.0;
        } else {
            *val = val.signum() * (val.abs() - threshold);
        }
    }
}

// =============================================================================
// Quality Metrics
// =============================================================================

/// Compute energy preservation ratio
pub fn energy_preservation_ratio(original: &Array2<f64>, reconstructed: &Array2<f64>) -> f64 {
    let orig_energy: f64 = original.iter().map(|&x| x * x).sum();
    let recon_energy: f64 = reconstructed.iter().map(|&x| x * x).sum();

    if orig_energy < 1e-12 {
        1.0
    } else {
        recon_energy / orig_energy
    }
}

/// Compute reconstruction error (RMSE)
pub fn reconstruction_rmse(original: &Array2<f64>, reconstructed: &Array2<f64>) -> f64 {
    if original.dim() != reconstructed.dim() {
        return f64::INFINITY;
    }

    let mse: f64 = original
        .iter()
        .zip(reconstructed.iter())
        .map(|(&o, &r)| (o - r).powi(2))
        .sum::<f64>()
        / original.len() as f64;

    mse.sqrt()
}

/// Compute PSNR between original and reconstructed
pub fn psnr_2d(original: &Array2<f64>, reconstructed: &Array2<f64>) -> f64 {
    let rmse = reconstruction_rmse(original, reconstructed);
    if rmse < 1e-12 {
        return f64::INFINITY;
    }

    let max_val = original
        .iter()
        .map(|&x| x.abs())
        .fold(0.0_f64, |a, b| a.max(b));

    20.0 * (max_val / rmse).log10()
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_image(rows: usize, cols: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, cols), |(i, j)| {
            (i as f64 * 0.1).sin() * (j as f64 * 0.1).cos()
        })
    }

    #[test]
    fn test_dwt2d_decompose() {
        let image = create_test_image(16, 16);
        let result = dwt2d_decompose(&image, Wavelet::Haar, EdgeMode2D::Symmetric);

        assert!(result.is_ok());
        let coeffs = result.expect("Decomposition should succeed");

        assert_eq!(coeffs.ll.dim(), (8, 8));
        assert_eq!(coeffs.lh.dim(), (8, 8));
        assert_eq!(coeffs.hl.dim(), (8, 8));
        assert_eq!(coeffs.hh.dim(), (8, 8));
    }

    #[test]
    fn test_dwt2d_reconstruct() {
        let image = create_test_image(16, 16);
        let coeffs = dwt2d_decompose(&image, Wavelet::Haar, EdgeMode2D::Symmetric)
            .expect("Decomposition should succeed");

        let reconstructed = dwt2d_reconstruct(&coeffs).expect("Reconstruction should succeed");

        assert_eq!(reconstructed.dim(), image.dim());

        // Check energy preservation
        let ratio = energy_preservation_ratio(&image, &reconstructed);
        assert!((ratio - 1.0).abs() < 1e-12, "Energy ratio: {}", ratio);
    }

    #[test]
    fn test_wavedec2_waverec2() {
        let image = create_test_image(32, 32);
        let decomp = wavedec2(&image, Wavelet::DB(4), 3, EdgeMode2D::Symmetric)
            .expect("Decomposition should succeed");

        assert!(decomp.levels <= 3);
        assert!(!decomp.details.is_empty());

        let reconstructed = waverec2(&decomp).expect("Reconstruction should succeed");

        let rmse = reconstruction_rmse(&image, &reconstructed);
        assert!(rmse < 1e-10, "RMSE too high: {}", rmse);
    }

    #[test]
    fn test_edge_modes() {
        let image = create_test_image(16, 16);

        for mode in [
            EdgeMode2D::Symmetric,
            EdgeMode2D::Periodic,
            EdgeMode2D::Zero,
            EdgeMode2D::Replicate,
            EdgeMode2D::GradientPreserving,
        ] {
            let result = dwt2d_decompose(&image, Wavelet::Haar, mode);
            assert!(result.is_ok(), "Failed for mode: {:?}", mode);
        }
    }

    #[test]
    fn test_denoise_2d() {
        let clean = create_test_image(32, 32);

        // Add noise
        use scirs2_core::random::{Rng, RngExt, SeedableRng, StdRng};
        let mut rng = StdRng::seed_from_u64(42);
        let noisy = Array2::from_shape_fn(clean.dim(), |(i, j)| {
            clean[[i, j]] + 0.1 * (rng.random::<f64>() * 2.0 - 1.0)
        });

        let denoised = denoise_2d(&noisy, Wavelet::DB(4), 2, EdgeMode2D::Symmetric, 1.0)
            .expect("Denoising should succeed");

        assert_eq!(denoised.dim(), clean.dim());
    }

    #[test]
    fn test_psnr_2d() {
        let image = create_test_image(16, 16);
        let psnr = psnr_2d(&image, &image);
        assert!(psnr.is_infinite()); // Perfect match
    }

    #[test]
    fn test_energy_preservation() {
        let image = create_test_image(32, 32);
        let coeffs = dwt2d_decompose(&image, Wavelet::Haar, EdgeMode2D::Symmetric)
            .expect("Decomposition should succeed");

        let orig_energy: f64 = image.iter().map(|&x| x * x).sum();
        let coeff_energy = coeffs.total_energy();

        // Energy should be approximately preserved (within 20%)
        let ratio = coeff_energy / orig_energy;
        assert!(ratio > 0.8 && ratio < 1.2, "Energy ratio: {}", ratio);
    }
}
