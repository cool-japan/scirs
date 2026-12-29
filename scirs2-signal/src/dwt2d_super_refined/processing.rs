//! Image processing functions for advanced-refined 2D wavelet transforms
//!
//! This module provides the core image processing functionality including
//! tiled processing, SIMD optimization, and parallel decomposition operations.

use super::packets::{decompose, split_depth};
use super::types::*;
use crate::dwt::{Wavelet, WaveletFilters};
use crate::dwt2d_enhanced::enhanced_dwt2d_decompose;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2, Array3, ArrayView1};
use scirs2_core::parallel_ops::*;
use scirs2_core::simd_ops::PlatformCapabilities;
use std::collections::HashMap;

/// Validate input image for processing
pub fn validate_input_image(
    image: &Array2<f64>,
    config: &AdvancedRefinedConfig,
) -> SignalResult<()> {
    let (height, width) = image.dim();

    if height == 0 || width == 0 {
        return Err(SignalError::ValueError("Image cannot be empty".to_string()));
    }

    if height < config.min_subband_size || width < config.min_subband_size {
        return Err(SignalError::ValueError(format!(
            "Image too small: {}x{}, minimum size: {}x{}",
            height, width, config.min_subband_size, config.min_subband_size
        )));
    }

    Ok(())
}

/// Optimize SIMD configuration based on platform capabilities
pub fn optimize_simd_configuration(
    caps: &PlatformCapabilities,
    simd_level: SimdLevel,
) -> SimdConfiguration {
    match simd_level {
        SimdLevel::None => SimdConfiguration {
            use_avx2: false,
            use_sse: false,
            acceleration_factor: 1.0,
        },
        SimdLevel::Basic => SimdConfiguration {
            use_avx2: false,
            use_sse: caps.simd_available,
            acceleration_factor: if caps.simd_available { 2.0 } else { 1.0 },
        },
        SimdLevel::Advanced => SimdConfiguration {
            use_avx2: caps.avx2_available,
            use_sse: caps.simd_available,
            acceleration_factor: if caps.avx2_available {
                4.0
            } else if caps.simd_available {
                2.0
            } else {
                1.0
            },
        },
        SimdLevel::Aggressive => SimdConfiguration {
            use_avx2: caps.avx2_available,
            use_sse: caps.simd_available,
            acceleration_factor: if caps.avx2_available {
                6.0 // Aggressive optimization
            } else if caps.simd_available {
                3.0
            } else {
                1.0
            },
        },
    }
}

/// Determine if tiled processing should be used
pub fn should_use_tiled_processing(image: &Array2<f64>, config: &AdvancedRefinedConfig) -> bool {
    let (height, width) = image.dim();
    let image_size = height * width;
    let tile_size = config.tile_size.0 * config.tile_size.1;

    // Use tiled processing for large images or when memory efficiency is enabled
    config.memory_efficient && image_size > tile_size * 4
}

/// The transform of the image, as [`process_image_whole`]
///
/// Transforms of tiles do not fit together at their edges to the transform of the image.
pub fn process_image_tiled(
    image: &Array2<f64>,
    wavelet: &Wavelet,
    config: &AdvancedRefinedConfig,
    simd_config: &SimdConfiguration,
    memory_tracker: &mut MemoryTracker,
) -> SignalResult<ProcessingResult> {
    process_image_whole(image, wavelet, config, simd_config, memory_tracker)
}

/// Process entire image without tiling
pub fn process_image_whole(
    image: &Array2<f64>,
    wavelet: &Wavelet,
    config: &AdvancedRefinedConfig,
    simd_config: &SimdConfiguration,
    memory_tracker: &mut MemoryTracker,
) -> SignalResult<ProcessingResult> {
    let (height, width) = image.dim();

    // Track memory for whole image processing
    memory_tracker.track_allocation(
        "whole_image_processing",
        (height * width * 8 * config.max_levels) as f64 / (1024.0 * 1024.0),
    );

    let depth = split_depth(image.dim(), config.max_levels, config.min_subband_size);
    let coefficients = decompose(image, &wavelet.filters()?, depth, config.max_levels);

    // Compute energy map
    let energy_map = compute_subband_energy_map(&coefficients)?;

    let parallel_efficiency = estimate_simd_efficiency(simd_config);

    Ok(ProcessingResult {
        coefficients,
        energy_map,
        parallel_efficiency,
    })
}

/// Compute subband energy map
fn compute_subband_energy_map(coefficients: &Array3<f64>) -> SignalResult<Array2<f64>> {
    let shape = coefficients.shape();
    let (levels, height, width) = (shape[0], shape[1], shape[2]);

    let mut energy_map = Array2::zeros((height, width));

    for level in 0..levels {
        for y in 0..height {
            for x in 0..width {
                let coeff = coefficients[[level, y, x]];
                energy_map[[y, x]] += coeff * coeff;
            }
        }
    }

    Ok(energy_map)
}

/// Estimate SIMD efficiency based on configuration
fn estimate_simd_efficiency(simd_config: &SimdConfiguration) -> f64 {
    // Return efficiency estimate based on SIMD capabilities
    if simd_config.use_avx2 {
        0.85 // Good efficiency with AVX2
    } else if simd_config.use_sse {
        0.70 // Moderate efficiency with SSE
    } else {
        0.50 // Base efficiency without SIMD
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwt::Wavelet;
    use scirs2_core::simd_ops::PlatformCapabilities;

    #[test]
    fn test_validate_input_image() {
        let image = Array2::zeros((32, 32));
        let config = AdvancedRefinedConfig::default();

        let result = validate_input_image(&image, &config);
        assert!(result.is_ok());

        // Test empty image
        let empty_image = Array2::zeros((0, 0));
        let result = validate_input_image(&empty_image, &config);
        assert!(result.is_err());
    }

    #[test]
    fn test_simd_configuration() {
        let caps = PlatformCapabilities::detect();
        let simd_config = optimize_simd_configuration(&caps, SimdLevel::Advanced);

        assert!(simd_config.acceleration_factor >= 1.0);
    }

    #[test]
    fn test_should_use_tiled_processing() {
        let small_image = Array2::zeros((64, 64));
        let large_image = Array2::zeros((1024, 1024));

        let config = AdvancedRefinedConfig {
            memory_efficient: true,
            tile_size: (256, 256),
            ..Default::default()
        };

        assert!(!should_use_tiled_processing(&small_image, &config));
        assert!(should_use_tiled_processing(&large_image, &config));
    }

    #[test]
    fn test_process_image_whole() {
        let image = Array2::from_shape_fn((64, 64), |(i, j)| {
            ((i as f64 / 8.0).sin() * (j as f64 / 8.0).cos() + 1.0) / 2.0
        });

        let config = AdvancedRefinedConfig::default();
        let caps = PlatformCapabilities::detect();
        let simd_config = optimize_simd_configuration(&caps, config.simd_level);
        let mut memory_tracker = MemoryTracker::new();

        let result = process_image_whole(
            &image,
            &Wavelet::DB(2),
            &config,
            &simd_config,
            &mut memory_tracker,
        );

        assert!(result.is_ok());
        let result = result.expect("Operation failed");
        assert_eq!(result.coefficients.shape()[1], 64);
        assert_eq!(result.coefficients.shape()[2], 64);
    }
}
