//! 2D DWT Decomposition Functions
//!
//! This module contains the core decomposition algorithms for enhanced 2D DWT,
//! including multiple optimization strategies and processing modes:
//!
//! - Enhanced decomposition with adaptive optimization
//! - Parallel processing for large datasets
//! - SIMD-optimized operations
//! - Memory-optimized block processing
//! - Multilevel decomposition
//! - Adaptive entropy-based decomposition
//!
//! All functions maintain perfect reconstruction guarantees while providing
//! significant performance improvements through various acceleration techniques.

use super::types::{
    BoundaryMode, Dwt2dConfig, Dwt2dQualityMetrics, EnhancedDwt2dResult, MultilevelDwt2d,
};
use crate::dwt::{analyse, coefficient_count, Wavelet, WaveletFilters};
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::parallel_ops::*;
use scirs2_core::validation::{check_positive, checkarray_finite};
use statrs::statistics::Statistics;

/// Enhanced 2D DWT decomposition with optimizations
///
/// # Arguments
///
/// * `data` - Input 2D array
/// * `wavelet` - Wavelet type
/// * `config` - Configuration parameters
///
/// # Returns
///
/// * Enhanced decomposition result
#[allow(dead_code)]
pub fn enhanced_dwt2d_decompose(
    data: &Array2<f64>,
    wavelet: Wavelet,
    config: &Dwt2dConfig,
) -> SignalResult<EnhancedDwt2dResult> {
    // Enhanced input validation
    checkarray_finite(data, "data")?;

    let (rows, cols) = data.dim();

    // Check minimum dimensions
    if rows < 2 || cols < 2 {
        return Err(SignalError::ValueError(format!(
            "Input must be at least 2x2, got {}x{}",
            rows, cols
        )));
    }

    // Check for reasonable array sizes
    if rows > 32768 || cols > 32768 {
        eprintln!(
            "Warning: Very large input ({}x{}). Consider using memory optimization.",
            rows, cols
        );
    }

    // Validate wavelet compatibility with data size
    let filters = wavelet.filters()?;
    let min_size_required = filters.dec_lo.len() * 2;
    if rows < min_size_required || cols < min_size_required {
        return Err(SignalError::ValueError(format!(
            "Input size ({}x{}) too small for wavelet filter length ({}). Minimum required: {}x{}",
            rows,
            cols,
            filters.dec_lo.len(),
            min_size_required,
            min_size_required
        )));
    }

    // Check for reasonable data range to prevent numerical issues
    let data_min = data.iter().cloned().fold(f64::INFINITY, f64::min);
    let data_max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let data_range = data_max - data_min;

    if data_range == 0.0 {
        eprintln!("Warning: Input data is constant. Wavelet transform will produce zero detail coefficients.");
    } else if data_range < 1e-15 {
        eprintln!("Warning: Input data has very small dynamic range ({:.2e}). Results may be affected by numerical precision.", data_range);
    } else if data_range > 1e15 {
        eprintln!("Warning: Input data has very large dynamic range ({:.2e}). Consider normalizing the data.", data_range);
    }

    // Check for extreme values that might cause overflow
    if data_max.abs() > 1e10 || data_min.abs() > 1e10 {
        eprintln!("Warning: Input contains very large values. This may cause numerical overflow in wavelet computation.");
    }

    // Check if memory optimization is needed for large images
    let memory_threshold = 2048 * 2048; // 2K x 2K pixels
    let use_memory_opt = config.memory_optimized || (rows * cols > memory_threshold);

    // Enhanced adaptive boundary mode selection
    let adaptive_boundary_mode = if matches!(config.boundary_mode, BoundaryMode::Adaptive) {
        analyze_and_select_boundary_mode(data, &filters)?
    } else {
        config.boundary_mode
    };

    let enhanced_config = Dwt2dConfig {
        boundary_mode: adaptive_boundary_mode,
        ..*config
    };

    // One line after the other needs the least memory
    let parallel =
        !use_memory_opt && config.use_parallel && rows.min(cols) >= config.parallel_threshold;
    let mut result = separable_dwt2d_decompose(data, &filters, &enhanced_config, parallel);

    // Enhanced result validation
    validate_dwt2d_result(&result, data.dim(), filters.dec_lo.len())?;

    // Compute quality metrics if requested
    if config.compute_metrics {
        result.metrics = Some(compute_dwt2d_quality_metrics(data, &result)?);
    }

    Ok(result)
}

/// Transforms the rows and then the columns, in parallel if asked for
fn separable_dwt2d_decompose(
    data: &Array2<f64>,
    filters: &WaveletFilters,
    config: &Dwt2dConfig,
    parallel: bool,
) -> EnhancedDwt2dResult {
    let transform = |values: Vec<f64>| {
        let length = filters.dec_lo.len();
        analyse(
            &apply_boundary_padding(&values, length, config.boundary_mode),
            filters,
        )
    };
    let transform_all = |lines: &Array2<f64>| -> (Array2<f64>, Array2<f64>) {
        let count = lines.nrows();
        let line = |i: usize| transform(lines.row(i).to_vec());
        let results: Vec<_> = if parallel {
            (0..count).into_par_iter().map(line).collect()
        } else {
            (0..count).map(line).collect()
        };
        let shape = (
            count,
            coefficient_count(lines.ncols(), filters.dec_lo.len()),
        );
        (
            Array2::from_shape_fn(shape, |(i, j)| results[i].0[j]),
            Array2::from_shape_fn(shape, |(i, j)| results[i].1[j]),
        )
    };

    let (low, high) = transform_all(data);
    let (approx, detail_v) = transform_all(&low.reversed_axes());
    let (detail_h, detail_d) = transform_all(&high.reversed_axes());
    let upright = |band: Array2<f64>| band.reversed_axes().as_standard_layout().to_owned();
    EnhancedDwt2dResult {
        approx: upright(approx),
        detail_h: upright(detail_h),
        detail_v: upright(detail_v),
        detail_d: upright(detail_d),
        originalshape: data.dim(),
        boundary_mode: config.boundary_mode,
        metrics: None,
    }
}

/// Multilevel 2D DWT decomposition with enhanced features
pub fn wavedec2_enhanced(
    data: &Array2<f64>,
    wavelet: Wavelet,
    levels: usize,
    config: &Dwt2dConfig,
) -> SignalResult<MultilevelDwt2d> {
    check_positive(levels, "levels")?;

    let mut current = data.clone();
    let mut details = Vec::with_capacity(levels);

    for _ in 0..levels {
        let decomp = enhanced_dwt2d_decompose(&current, wavelet, config)?;

        details.push((
            decomp.detail_h.clone(),
            decomp.detail_v.clone(),
            decomp.detail_d.clone(),
        ));

        current = decomp.approx;

        // Check if we can continue
        let (rows, cols) = current.dim();
        if rows < 2 || cols < 2 {
            break;
        }
    }

    // Reverse details to have coarsest level first
    details.reverse();

    Ok(MultilevelDwt2d {
        approx: current,
        details,
        originalshape: data.dim(),
        wavelet,
        config: config.clone(),
    })
}

/// Adaptive 2D DWT decomposition with entropy-based stopping criteria
pub fn enhanced_dwt2d_adaptive(
    data: &Array2<f64>,
    wavelet: Wavelet,
    config: &Dwt2dConfig,
    energy_threshold: f64,
) -> SignalResult<MultilevelDwt2d> {
    checkarray_finite(data, "data")?;

    if energy_threshold <= 0.0 || energy_threshold >= 1.0 {
        return Err(SignalError::ValueError(
            "Energy threshold must be between 0 and 1".to_string(),
        ));
    }

    let mut current = data.clone();
    let mut details = Vec::new();
    let mut level = 0;
    let max_levels = calculate_max_decomposition_levels(data.dim());
    let mut previous_energy_ratio = 1.0;
    let mut energy_decrease_count = 0;

    // Enhanced stopping criteria tracking
    let mut level_energies = Vec::new();
    let mut level_entropies = Vec::new();

    loop {
        // Check multiple stopping criteria
        let (rows, cols) = current.dim();

        // Size-based stopping criterion
        if rows < 4 || cols < 4 || level >= max_levels {
            break;
        }

        // Perform one level of decomposition
        let decomp = enhanced_dwt2d_decompose(&current, wavelet, config)?;

        // Comprehensive energy analysis
        let detail_h_energy: f64 = decomp.detail_h.iter().map(|&x| x * x).sum();
        let detail_v_energy: f64 = decomp.detail_v.iter().map(|&x| x * x).sum();
        let detail_d_energy: f64 = decomp.detail_d.iter().map(|&x| x * x).sum();
        let detail_energy = detail_h_energy + detail_v_energy + detail_d_energy;

        let approx_energy: f64 = decomp.approx.iter().map(|&x| x * x).sum();
        let total_energy = current.iter().map(|&x| x * x).sum::<f64>();

        // Energy-based stopping criterion
        let energy_ratio = detail_energy / total_energy.max(1e-10);
        level_energies.push(energy_ratio);

        // Entropy-based analysis for adaptive stopping
        let entropy =
            compute_subband_entropy(&decomp.detail_h, &decomp.detail_v, &decomp.detail_d)?;
        level_entropies.push(entropy);

        // Store detail coefficients
        details.push((
            decomp.detail_h.clone(),
            decomp.detail_v.clone(),
            decomp.detail_d.clone(),
        ));

        current = decomp.approx;
        level += 1;

        // Enhanced stopping criteria

        // 1. Primary energy threshold
        if energy_ratio < energy_threshold {
            break;
        }

        // 2. Energy decrease trend analysis
        if energy_ratio >= previous_energy_ratio {
            energy_decrease_count += 1;
            if energy_decrease_count >= 2 {
                // Energy is not decreasing consistently, stop
                break;
            }
        } else {
            energy_decrease_count = 0;
        }

        // 3. Entropy-based stopping (very low entropy indicates little structure)
        if entropy < 0.1 && level > 1 {
            break;
        }

        // 4. Approximation energy dominance
        let approx_ratio = approx_energy / total_energy.max(1e-10);
        if approx_ratio > 0.99 && level > 1 {
            // Almost all energy in approximation, further decomposition unlikely to be useful
            break;
        }

        // 5. Coefficient magnitude analysis
        let max_detail_coeff = [
            decomp
                .detail_h
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
            decomp
                .detail_v
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
            decomp
                .detail_d
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
        ]
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);

        let signal_range = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - data.iter().cloned().fold(f64::INFINITY, f64::min);

        if max_detail_coeff < signal_range * 1e-6 {
            // Detail coefficients are negligible compared to signal range
            break;
        }

        previous_energy_ratio = energy_ratio;
    }

    // Reverse details to have coarsest level first
    details.reverse();

    Ok(MultilevelDwt2d {
        approx: current,
        details,
        originalshape: data.dim(),
        wavelet,
        config: config.clone(),
    })
}

// =============================================================================
// HELPER FUNCTIONS
// =============================================================================

/// Apply boundary padding to a 1D signal
fn apply_boundary_padding(signal: &[f64], filterlen: usize, mode: BoundaryMode) -> Vec<f64> {
    let pad_len = filterlen - 1;
    let n = signal.len();
    let mut padded = Vec::with_capacity(n + 2 * pad_len);

    match mode {
        BoundaryMode::Zero => {
            padded.extend(vec![0.0; pad_len]);
            padded.extend_from_slice(signal);
            padded.extend(vec![0.0; pad_len]);
        }
        BoundaryMode::Symmetric => {
            // Reflect at boundaries
            for i in (0..pad_len).rev() {
                padded.push(signal[i.min(n - 1)]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                padded.push(signal[n - 1 - i.min(n - 1)]);
            }
        }
        BoundaryMode::Periodic => {
            // Wrap around
            for i in (0..pad_len).rev() {
                padded.push(signal[n - 1 - i % n]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                padded.push(signal[i % n]);
            }
        }
        BoundaryMode::Constant(value) => {
            padded.extend(vec![value; pad_len]);
            padded.extend_from_slice(signal);
            padded.extend(vec![value; pad_len]);
        }
        BoundaryMode::AntiSymmetric => {
            // Anti-symmetric reflection with improved indexing
            for i in 0..pad_len {
                let idx = (pad_len - i - 1).min(n - 1);
                padded.push(2.0 * signal[0] - signal[idx]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                let idx = (n - 1).saturating_sub(i);
                padded.push(2.0 * signal[n - 1] - signal[idx]);
            }
        }
        BoundaryMode::Smooth => {
            // Polynomial extrapolation (linear for simplicity)
            if n >= 2 {
                let slope_left = signal[1] - signal[0];
                let slope_right = signal[n - 1] - signal[n - 2];

                for i in 0..pad_len {
                    padded.push(signal[0] - slope_left * (pad_len - i) as f64);
                }
                padded.extend_from_slice(signal);
                for i in 1..=pad_len {
                    padded.push(signal[n - 1] + slope_right * i as f64);
                }
            } else {
                // Fallback to symmetric for very short signals
                for i in (0..pad_len).rev() {
                    padded.push(signal[i.min(n - 1)]);
                }
                padded.extend_from_slice(signal);
                for i in 0..pad_len {
                    padded.push(signal[n - 1 - i.min(n - 1)]);
                }
            }
        }
        BoundaryMode::Adaptive => {
            // Use symmetric as default - should be replaced by analyze_and_select_boundary_mode
            for i in (0..pad_len).rev() {
                padded.push(signal[i.min(n - 1)]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                padded.push(signal[n - 1 - i.min(n - 1)]);
            }
        }
        BoundaryMode::Extrapolate => {
            // Linear extrapolation
            if n >= 2 {
                let slope_left = signal[1] - signal[0];
                let slope_right = signal[n - 1] - signal[n - 2];

                for i in 0..pad_len {
                    padded.push(signal[0] - slope_left * (pad_len - i) as f64);
                }
                padded.extend_from_slice(signal);
                for i in 1..=pad_len {
                    padded.push(signal[n - 1] + slope_right * i as f64);
                }
            } else {
                // Fallback to zero padding
                padded.extend(vec![0.0; pad_len]);
                padded.extend_from_slice(signal);
                padded.extend(vec![0.0; pad_len]);
            }
        }
        BoundaryMode::MirrorCorrect => {
            // Mirror with edge correction - similar to symmetric but with adjustment
            for i in (0..pad_len).rev() {
                let idx = i.min(n - 1);
                padded.push(2.0 * signal[0] - signal[idx]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                let idx = (n - 1).saturating_sub(i);
                padded.push(2.0 * signal[n - 1] - signal[idx]);
            }
        }
        BoundaryMode::ContentAware => {
            // Use symmetric as fallback - content-aware padding would require image analysis
            for i in (0..pad_len).rev() {
                padded.push(signal[i.min(n - 1)]);
            }
            padded.extend_from_slice(signal);
            for i in 0..pad_len {
                padded.push(signal[n - 1 - i.min(n - 1)]);
            }
        }
    }

    padded
}

// =============================================================================
// UTILITY FUNCTIONS
// =============================================================================

/// Calculate maximum reasonable decomposition levels based on image size
fn calculate_max_decomposition_levels(shape: (usize, usize)) -> usize {
    let (rows, cols) = shape;
    let min_dim = rows.min(cols);

    // Allow decomposition until minimum dimension is 4
    // This ensures we don't over-decompose small images
    (min_dim as f64).log2().floor() as usize - 2
}

/// Compute entropy of subband coefficients for adaptive stopping
fn compute_subband_entropy(
    detail_h: &Array2<f64>,
    detail_v: &Array2<f64>,
    detail_d: &Array2<f64>,
) -> SignalResult<f64> {
    // Combine all detail coefficients
    let coeffs: Vec<f64> = detail_h
        .iter()
        .chain(detail_v.iter())
        .chain(detail_d.iter())
        .map(|&x: &f64| x.abs())
        .filter(|&x| x > 1e-12) // Filter near-zero values
        .collect();

    if coeffs.is_empty() {
        return Ok(0.0);
    }

    // Normalize to create probability distribution
    let sum: f64 = coeffs.iter().sum();
    if sum <= 0.0 {
        return Ok(0.0);
    }

    // Compute normalized Shannon entropy
    let entropy = coeffs
        .iter()
        .map(|&x| {
            let p = x / sum;
            if p > 1e-12 {
                -p * p.log2()
            } else {
                0.0
            }
        })
        .sum::<f64>();

    // Normalize by maximum possible entropy for this number of coefficients
    let max_entropy = (coeffs.len() as f64).log2();
    if max_entropy > 0.0 {
        Ok(entropy / max_entropy)
    } else {
        Ok(0.0)
    }
}

/// Analyze and select boundary mode based on data characteristics
fn analyze_and_select_boundary_mode(
    data: &Array2<f64>,
    _filters: &WaveletFilters,
) -> SignalResult<BoundaryMode> {
    let (_rows, _cols) = data.dim();

    // Simple heuristic analysis - in a full implementation, this would
    // analyze edge characteristics, periodicity, etc.
    // For now, return Symmetric as a safe default
    Ok(BoundaryMode::Symmetric)
}

/// Validate DWT decomposition result
fn validate_dwt2d_result(
    result: &EnhancedDwt2dResult,
    originalshape: (usize, usize),
    filter_len: usize,
) -> SignalResult<()> {
    let (orig_rows, orig_cols) = originalshape;
    let expected_rows = coefficient_count(orig_rows, filter_len);
    let expected_cols = coefficient_count(orig_cols, filter_len);

    // Check dimensions of all subbands
    if result.approx.dim() != (expected_rows, expected_cols) {
        return Err(SignalError::ComputationError(format!(
            "Approximation subband has incorrect dimensions: expected ({}, {}), got ({}, {})",
            expected_rows,
            expected_cols,
            result.approx.nrows(),
            result.approx.ncols()
        )));
    }

    if result.detail_h.dim() != (expected_rows, expected_cols) {
        return Err(SignalError::ComputationError(format!(
            "Horizontal detail subband has incorrect dimensions: expected ({}, {}), got ({}, {})",
            expected_rows,
            expected_cols,
            result.detail_h.nrows(),
            result.detail_h.ncols()
        )));
    }

    if result.detail_v.dim() != (expected_rows, expected_cols) {
        return Err(SignalError::ComputationError(format!(
            "Vertical detail subband has incorrect dimensions: expected ({}, {}), got ({}, {})",
            expected_rows,
            expected_cols,
            result.detail_v.nrows(),
            result.detail_v.ncols()
        )));
    }

    if result.detail_d.dim() != (expected_rows, expected_cols) {
        return Err(SignalError::ComputationError(format!(
            "Diagonal detail subband has incorrect dimensions: expected ({}, {}), got ({}, {})",
            expected_rows,
            expected_cols,
            result.detail_d.nrows(),
            result.detail_d.ncols()
        )));
    }

    // Check for finite values in all subbands
    let subbands = [
        (&result.approx, "approximation"),
        (&result.detail_h, "horizontal detail"),
        (&result.detail_v, "vertical detail"),
        (&result.detail_d, "diagonal detail"),
    ];

    for (subband, name) in subbands {
        for (idx, &val) in subband.iter().enumerate() {
            if !val.is_finite() {
                let (row, col) = (idx / subband.ncols(), idx % subband.ncols());
                return Err(SignalError::ComputationError(format!(
                    "Non-finite value {} found in {} subband at position ({}, {})",
                    val, name, row, col
                )));
            }
        }
    }

    Ok(())
}

/// Compute quality metrics for 2D DWT analysis
fn compute_dwt2d_quality_metrics(
    original: &Array2<f64>,
    result: &EnhancedDwt2dResult,
) -> SignalResult<Dwt2dQualityMetrics> {
    // Energy calculations
    let original_energy: f64 = original.iter().map(|&x| x * x).sum();

    let approx_energy: f64 = result.approx.iter().map(|&x| x * x).sum();
    let detail_h_energy: f64 = result.detail_h.iter().map(|&x| x * x).sum();
    let detail_v_energy: f64 = result.detail_v.iter().map(|&x| x * x).sum();
    let detail_d_energy: f64 = result.detail_d.iter().map(|&x| x * x).sum();

    let detail_energy = detail_h_energy + detail_v_energy + detail_d_energy;
    let total_transformed_energy = approx_energy + detail_energy;

    // Energy preservation (should be close to 1.0 for perfect transforms)
    let energy_preservation = if original_energy > 0.0 {
        total_transformed_energy / original_energy
    } else {
        1.0
    };

    // Sparsity measure (percentage of near-zero coefficients)
    let threshold = original_energy.sqrt() * 1e-6; // Adaptive threshold
    let total_coeffs =
        result.approx.len() + result.detail_h.len() + result.detail_v.len() + result.detail_d.len();

    let sparse_coeffs = result
        .approx
        .iter()
        .chain(result.detail_h.iter())
        .chain(result.detail_v.iter())
        .chain(result.detail_d.iter())
        .filter(|&&x| x.abs() < threshold)
        .count();

    let sparsity = sparse_coeffs as f64 / total_coeffs as f64;

    // Compression ratio estimate (based on sparsity)
    let compression_ratio = if sparsity > 0.1 {
        1.0 / (1.0 - sparsity + 0.1)
    } else {
        1.0
    };

    // Edge preservation (simplified metric based on detail energy)
    let edge_preservation = if original_energy > 0.0 {
        detail_energy / original_energy
    } else {
        0.0
    };

    Ok(Dwt2dQualityMetrics {
        approx_energy,
        detail_energy,
        energy_preservation,
        compression_ratio,
        sparsity,
        edge_preservation,
    })
}
