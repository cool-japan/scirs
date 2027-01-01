//! Perfect Reconstruction Filter Banks and Multirate Processing
//!
//! This module provides comprehensive multirate signal processing capabilities including:
//! - Perfect reconstruction (PR) filter banks
//! - Polyphase decomposition and implementation
//! - Noble identities for efficient multirate structures
//! - Arbitrary rate conversion systems
//! - Advanced multirate algorithms (farrow interpolation, variable fractional delay)
//! - Sample rate conversion with aliasing control
//! - Multirate noise shaping and quantization
//!
//! ## Perfect Reconstruction Filter Banks
//!
//! Perfect reconstruction filter banks allow lossless decomposition and reconstruction
//! of signals, which is essential for applications like audio compression, image processing,
//! and feature extraction.
//!
//! ## Polyphase Implementation
//!
//! Polyphase structures provide computationally efficient implementations of multirate
//! systems by operating at the lowest possible sampling rate.

use crate::error::{SignalError, SignalResult};
use crate::perfect_reconstruction::{
    analyse_periodic, biorthogonal, cosine_modulated, distortions, fourier, linear_phase,
    stopband_attenuation, synthesise_periodic,
};
use scirs2_core::ndarray::{Array1, Array2, Array3};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

/// Configuration for perfect reconstruction filter banks
#[derive(Debug, Clone)]
pub struct PerfectReconstructionConfig {
    /// Number of channels in the filter bank
    pub num_channels: usize,
    /// Filter length for each channel
    pub filter_length: usize,
    /// Decimation factor (typically equal to num_channels for critical sampling)
    pub decimation_factor: usize,
    /// Reconstruction delay (in samples)
    pub reconstruction_delay: usize,
    /// Tolerance for perfect reconstruction verification
    pub pr_tolerance: f64,
}

impl Default for PerfectReconstructionConfig {
    fn default() -> Self {
        Self {
            num_channels: 4,
            filter_length: 32,
            decimation_factor: 4,
            reconstruction_delay: 0,
            pr_tolerance: 1e-12,
        }
    }
}

/// Perfect reconstruction filter bank using polyphase decomposition
#[derive(Debug, Clone)]
pub struct PerfectReconstructionFilterBank {
    /// Analysis polyphase matrix
    pub analysis_polyphase: Array3<f64>,
    /// Synthesis polyphase matrix
    pub synthesis_polyphase: Array3<f64>,
    /// Configuration
    pub config: PerfectReconstructionConfig,
    /// Filter bank coefficients
    pub analysis_filters: Array2<f64>,
    pub synthesis_filters: Array2<f64>,
}

impl PerfectReconstructionFilterBank {
    /// Create a new perfect reconstruction filter bank
    ///
    /// # Arguments
    ///
    /// * `config` - Filter bank configuration
    /// * `design_method` - Method for filter design
    ///
    /// # Returns
    ///
    /// * Perfect reconstruction filter bank
    pub fn new(
        config: PerfectReconstructionConfig,
        design_method: PrFilterDesign,
    ) -> SignalResult<Self> {
        if config.num_channels < 2 {
            return Err(SignalError::ValueError(
                "Number of channels must be at least 2".to_string(),
            ));
        }

        if config.filter_length % config.num_channels != 0 {
            return Err(SignalError::ValueError(
                "Filter length must be divisible by number of channels".to_string(),
            ));
        }

        let decimation = config.decimation_factor;
        if decimation == 0 || config.num_channels % decimation != 0 {
            return Err(SignalError::ValueError(
                "Number of channels must be a multiple of the decimation factor".to_string(),
            ));
        }

        let (analysis_filters, mut synthesis_filters) =
            Self::design_pr_filters(&config, design_method)?;
        // With a smaller decimation, the subbands hold several complete critically sampled versions
        synthesis_filters *= decimation as f64 / config.num_channels as f64;

        // Create polyphase decomposition
        let analysis_polyphase = Self::create_polyphase_matrix(&analysis_filters, &config)?;
        let synthesis_polyphase = Self::create_polyphase_matrix(&synthesis_filters, &config)?;

        Ok(Self {
            analysis_polyphase,
            synthesis_polyphase,
            config,
            analysis_filters,
            synthesis_filters,
        })
    }

    /// Design perfect reconstruction filters
    fn design_pr_filters(
        config: &PerfectReconstructionConfig,
        design_method: PrFilterDesign,
    ) -> SignalResult<(Array2<f64>, Array2<f64>)> {
        let (length, channels) = (config.filter_length, config.num_channels);
        let window = |beta| crate::window::families::exponential::kaiser(length, beta, true);
        // More overlapping blocks allow lower side lobes
        let overlap = length as f64 / (2 * channels) as f64;
        match design_method {
            PrFilterDesign::Orthogonal => {
                cosine_modulated(&window(3.0 * overlap)?, channels).map(|(filters, _)| filters)
            }
            PrFilterDesign::Biorthogonal => biorthogonal(&window(2.0)?, channels),
            PrFilterDesign::LinearPhase => linear_phase(length, channels),
            PrFilterDesign::ModulatedDft => fourier(length, channels),
            PrFilterDesign::CustomPrototype(prototype) => {
                if prototype.len() != length {
                    return Err(SignalError::ValueError(
                        "Prototype length must match filter length".to_string(),
                    ));
                }
                cosine_modulated(&prototype.to_vec(), channels).map(|(filters, _)| filters)
            }
        }
    }

    /// Create polyphase decomposition matrix
    fn create_polyphase_matrix(
        filters: &Array2<f64>,
        config: &PerfectReconstructionConfig,
    ) -> SignalResult<Array3<f64>> {
        let num_ch = config.num_channels;
        let filter_len = config.filter_length;
        let polyphase_length = filter_len / num_ch;

        let mut polyphase_matrix = Array3::zeros((num_ch, num_ch, polyphase_length));

        for k in 0..num_ch {
            for m in 0..num_ch {
                for n in 0..polyphase_length {
                    let filter_index = n * num_ch + m;
                    if filter_index < filter_len {
                        polyphase_matrix[[k, m, n]] = filters[[k, filter_index]];
                    }
                }
            }
        }

        Ok(polyphase_matrix)
    }

    /// Perform analysis (decomposition)
    ///
    /// The signal is continued periodically, after zeros up to a multiple of the decimation factor. So no
    /// information is lost at the ends, with no more subband values than samples.
    ///
    /// # Arguments
    ///
    /// * `input` - Input signal
    ///
    /// # Returns
    ///
    /// * Subband signals for each channel
    pub fn analysis(&self, input: &Array1<f64>) -> SignalResult<Vec<Array1<f64>>> {
        let decimation = self.config.decimation_factor;
        let mut period = input.to_vec();
        period.resize(input.len().next_multiple_of(decimation), 0.0);
        let subbands = analyse_periodic(&self.analysis_filters, &period, decimation);
        Ok(subbands.into_iter().map(Array1::from).collect())
    }

    /// Perform synthesis (reconstruction)
    ///
    /// # Arguments
    ///
    /// * `subbands` - Subband signals from analysis
    ///
    /// # Returns
    ///
    /// * Reconstructed signal, delayed (periodically) by `reconstruction_delay` of the configuration
    pub fn synthesis(&self, subbands: &[Array1<f64>]) -> SignalResult<Array1<f64>> {
        let num_ch = self.config.num_channels;
        if subbands.len() != num_ch {
            return Err(SignalError::ValueError(format!(
                "Expected {} subbands, got {}",
                num_ch,
                subbands.len()
            )));
        }
        if subbands.iter().any(|band| band.len() != subbands[0].len()) {
            return Err(SignalError::DimensionMismatch(
                "The subbands must have the same length".to_string(),
            ));
        }
        let subbands: Vec<_> = subbands.iter().map(|band| band.view()).collect();
        let decimation = self.config.decimation_factor;
        let mut output = synthesise_periodic(&self.synthesis_filters, &subbands, decimation);
        let delay = self.config.reconstruction_delay % output.len().max(1);
        output.rotate_right(delay);
        Ok(Array1::from(output))
    }

    /// Verify perfect reconstruction property
    ///
    /// # Arguments
    ///
    /// * `test_signal` - Test signal for verification
    ///
    /// # Returns
    ///
    /// * Reconstruction error and whether it's within tolerance
    pub fn verify_perfect_reconstruction(
        &self,
        test_signal: &Array1<f64>,
    ) -> SignalResult<(f64, bool)> {
        // Perform analysis followed by synthesis
        let subbands = self.analysis(test_signal)?;
        let reconstructed = self.synthesis(&subbands)?;

        // Calculate reconstruction error
        let (n, period) = (test_signal.len(), reconstructed.len());
        if n == 0 {
            return Ok((0.0, true));
        }
        let error: f64 = (0..period)
            .map(|i| {
                let expected = test_signal.get(i).copied().unwrap_or(0.0);
                let position = (i + self.config.reconstruction_delay) % period;
                (reconstructed[position] - expected).powi(2)
            })
            .sum();
        let error = error.sqrt() / n as f64;

        let is_perfect = error < self.config.pr_tolerance;

        Ok((error, is_perfect))
    }

    /// Analyze filter bank properties
    ///
    /// # Returns
    ///
    /// * Comprehensive analysis of filter bank properties
    pub fn analyze_properties(&self) -> SignalResult<FilterBankProperties> {
        let mut properties = FilterBankProperties::default();

        // Verify perfect reconstruction with impulse
        let impulse = Array1::from_vec(vec![1.0]);
        let (pr_error, pr_satisfied) = self.verify_perfect_reconstruction(&impulse)?;
        properties.perfect_reconstruction_error = pr_error;
        properties.perfect_reconstruction_satisfied = pr_satisfied;

        // Compute frequency responses
        let num_freqs = 512;
        let freqs = Array1::linspace(0.0, PI, num_freqs);
        properties.frequency_responses = self.compute_frequency_responses(&freqs)?;

        let found = distortions(
            &self.analysis_filters,
            &self.synthesis_filters,
            self.config.decimation_factor,
        );
        properties.aliasing_level = found.aliasing;
        properties.imaging_level = found.imaging;
        properties.stopband_attenuation = stopband_attenuation(&self.analysis_filters);
        properties.passband_ripple = self.compute_passband_ripple(&properties.frequency_responses);

        Ok(properties)
    }

    /// Compute frequency responses of all filters
    fn compute_frequency_responses(&self, freqs: &Array1<f64>) -> SignalResult<Array2<Complex64>> {
        let num_ch = self.config.num_channels;
        let num_freqs = freqs.len();
        let mut responses = Array2::zeros((num_ch, num_freqs));

        for k in 0..num_ch {
            let filter = self.analysis_filters.row(k);
            for (i, &freq) in freqs.iter().enumerate() {
                let mut response = Complex64::new(0.0, 0.0);
                for (n, &coeff) in filter.iter().enumerate() {
                    let phase = Complex64::new(0.0, -freq * n as f64);
                    response += coeff * phase.exp();
                }
                responses[[k, i]] = response;
            }
        }

        Ok(responses)
    }

    /// Largest variation of the gain of a channel within a quarter of its width around its maximum
    fn compute_passband_ripple(&self, responses: &Array2<Complex64>) -> f64 {
        let width = responses.ncols() / (4 * self.config.num_channels);
        let ripple = |channel: scirs2_core::ndarray::ArrayView1<Complex64>| {
            let gains: Vec<f64> = channel.iter().map(|value| value.norm()).collect();
            let peak = (0..gains.len())
                .max_by(|&i, &j| gains[i].total_cmp(&gains[j]))
                .unwrap_or(0);
            let passband = &gains[peak.saturating_sub(width)..(peak + width + 1).min(gains.len())];
            gains[peak] - passband.iter().copied().fold(f64::INFINITY, f64::min)
        };
        responses.outer_iter().map(ripple).fold(0.0, f64::max)
    }
}

/// Filter design methods for perfect reconstruction
#[derive(Debug, Clone)]
pub enum PrFilterDesign {
    /// Cosine-modulated paraunitary bank with a prototype near a Kaiser window
    Orthogonal,
    /// Windowed cosines and their duals
    Biorthogonal,
    /// Lapped orthogonal transform; filters with linear phase
    LinearPhase,
    /// Real and imaginary parts of the discrete Fourier transform of blocks
    ModulatedDft,
    /// Cosine-modulated paraunitary bank with the possible prototype that is nearest to this one
    CustomPrototype(Array1<f64>),
}

/// Filter bank properties analysis result
#[derive(Debug, Clone, Default)]
pub struct FilterBankProperties {
    /// Perfect reconstruction error
    pub perfect_reconstruction_error: f64,
    /// Whether perfect reconstruction is satisfied within tolerance
    pub perfect_reconstruction_satisfied: bool,
    /// Frequency responses of all filters
    pub frequency_responses: Array2<Complex64>,
    /// Largest gain from other frequencies to one frequency, which the channels do not cancel
    pub aliasing_level: f64,
    /// Largest gain from another frequency in a single channel
    pub imaging_level: f64,
    /// Minimum stopband attenuation (dB)
    pub stopband_attenuation: f64,
    /// Largest variation of the gain of a channel near its maximum
    pub passband_ripple: f64,
}

/// Multirate converter for arbitrary rate conversion
#[derive(Debug, Clone)]
pub struct MultirateConverter {
    /// Upsampling factor
    pub upsampling_factor: usize,
    /// Downsampling factor
    pub downsampling_factor: usize,
    /// Anti-aliasing filter
    pub antialiasing_filter: Array1<f64>,
    /// Interpolation filter
    pub interpolation_filter: Array1<f64>,
    /// Internal state for stateful operation (currently unused but reserved for future use)
    #[allow(dead_code)]
    state: Vec<f64>,
}

impl MultirateConverter {
    /// Create new multirate converter
    ///
    /// # Arguments
    ///
    /// * `upsampling_factor` - Integer upsampling factor
    /// * `downsampling_factor` - Integer downsampling factor
    /// * `filter_length` - Length of conversion filters
    ///
    /// # Returns
    ///
    /// * Multirate converter instance
    pub fn new(
        upsampling_factor: usize,
        downsampling_factor: usize,
        filter_length: usize,
    ) -> SignalResult<Self> {
        if filter_length < 2 {
            return Err(SignalError::ValueError(
                "The filter needs at least 2 coefficients".to_string(),
            ));
        }
        if upsampling_factor == 0 || downsampling_factor == 0 {
            return Err(SignalError::ValueError(
                "Conversion factors must be positive".to_string(),
            ));
        }

        // Design anti-aliasing filter
        let nyquist_freq = PI / (upsampling_factor.max(downsampling_factor) as f64);
        let antialiasing_filter = Self::design_antialiasing_filter(filter_length, nyquist_freq)?;

        // Design interpolation filter (typically the same for symmetric conversion)
        let interpolation_filter = antialiasing_filter.clone();

        Ok(Self {
            upsampling_factor,
            downsampling_factor,
            antialiasing_filter,
            interpolation_filter,
            state: vec![0.0; filter_length],
        })
    }

    /// Design anti-aliasing filter
    fn design_antialiasing_filter(filter_len: usize, cutoff: f64) -> SignalResult<Array1<f64>> {
        let mut filter = Array1::zeros(filter_len);
        let center = (filter_len - 1) as f64 / 2.0;

        for n in 0..filter_len {
            let t = n as f64 - center;
            let sinc_val = if t == 0.0 {
                cutoff / PI
            } else {
                (cutoff * t).sin() / (PI * t)
            };

            // Apply window (Blackman)
            let window_val = 0.42 - 0.5 * (2.0 * PI * n as f64 / (filter_len - 1) as f64).cos()
                + 0.08 * (4.0 * PI * n as f64 / (filter_len - 1) as f64).cos();

            filter[n] = sinc_val * window_val;
        }

        // Normalize
        let sum = filter.sum();
        if sum > 0.0 {
            filter /= sum;
        }

        Ok(filter)
    }

    /// Convert signal to new sampling rate
    ///
    /// # Arguments
    ///
    /// * `input` - Input signal
    ///
    /// # Returns
    ///
    /// * Rate-converted signal
    pub fn convert(&mut self, input: &Array1<f64>) -> SignalResult<Array1<f64>> {
        // Step 1: Upsample by upsampling_factor
        let upsampled = self.upsample(input, self.upsampling_factor)?;

        // Step 2: Apply anti-aliasing filter
        let filtered = self.apply_filter(&upsampled, &self.interpolation_filter)?;

        // Step 3: Downsample by downsampling_factor
        let output = self.downsample(&filtered, self.downsampling_factor)?;

        Ok(output)
    }

    /// Upsample signal by integer factor
    fn upsample(&self, input: &Array1<f64>, factor: usize) -> SignalResult<Array1<f64>> {
        let output_len = input.len() * factor;
        let mut output = Array1::zeros(output_len);

        for (i, &val) in input.iter().enumerate() {
            output[i * factor] = val * factor as f64; // Apply gain compensation
        }

        Ok(output)
    }

    /// Downsample signal by integer factor
    fn downsample(&self, input: &Array1<f64>, factor: usize) -> SignalResult<Array1<f64>> {
        let output_len = input.len().div_ceil(factor);
        let mut output = Array1::zeros(output_len);

        for i in 0..output_len {
            let input_idx = i * factor;
            if input_idx < input.len() {
                output[i] = input[input_idx];
            }
        }

        Ok(output)
    }

    /// Apply filter to signal
    fn apply_filter(&self, input: &Array1<f64>, filter: &Array1<f64>) -> SignalResult<Array1<f64>> {
        let input_len = input.len();
        let filter_len = filter.len();
        let output_len = input_len + filter_len - 1;

        let mut output = Array1::zeros(output_len);

        for i in 0..input_len {
            for j in 0..filter_len {
                if i + j < output_len {
                    output[i + j] += input[i] * filter[j];
                }
            }
        }

        Ok(output)
    }

    /// Get overall conversion ratio
    pub fn conversion_ratio(&self) -> f64 {
        self.upsampling_factor as f64 / self.downsampling_factor as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pr_filter_bank_creation() {
        let config = PerfectReconstructionConfig::default();
        let filter_bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::Orthogonal)
            .expect("filter bank creation should succeed");

        assert_eq!(filter_bank.config.num_channels, 4);
        assert_eq!(filter_bank.analysis_filters.nrows(), 4);
        assert_eq!(filter_bank.synthesis_filters.nrows(), 4);
    }

    #[test]
    fn test_pr_filter_bank_analysis_synthesis() {
        let config = PerfectReconstructionConfig {
            num_channels: 2,
            filter_length: 8,
            decimation_factor: 2,
            ..Default::default()
        };

        let filter_bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::Orthogonal)
            .expect("filter bank creation should succeed");

        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // Analysis
        let subbands = filter_bank
            .analysis(&input)
            .expect("analysis should succeed");
        assert_eq!(subbands.len(), 2);

        // Synthesis
        let reconstructed = filter_bank
            .synthesis(&subbands)
            .expect("synthesis should succeed");
        assert!(!reconstructed.is_empty());
    }

    #[test]
    fn test_perfect_reconstruction_verification() {
        let config = PerfectReconstructionConfig {
            num_channels: 2,
            filter_length: 8,
            decimation_factor: 2,
            pr_tolerance: 1e-6, // More relaxed tolerance
            ..Default::default()
        };

        let filter_bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::Orthogonal)
            .expect("filter bank creation should succeed");

        // Test with impulse signal
        let impulse = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let (error, is_perfect) = filter_bank
            .verify_perfect_reconstruction(&impulse)
            .expect("verification should succeed");

        assert!(error < 1e-14, "reconstruction error too large: {error}");
        assert!(is_perfect);
    }

    #[test]
    fn test_biorthogonal_filter_design() {
        let config = PerfectReconstructionConfig {
            num_channels: 4,
            filter_length: 16,
            decimation_factor: 4,
            ..Default::default()
        };

        let filter_bank =
            PerfectReconstructionFilterBank::new(config, PrFilterDesign::Biorthogonal)
                .expect("filter bank creation should succeed");

        let input = Array1::linspace(0.0, 1.0, 32);
        let subbands = filter_bank
            .analysis(&input)
            .expect("analysis should succeed");
        let reconstructed = filter_bank
            .synthesis(&subbands)
            .expect("synthesis should succeed");

        assert!(!reconstructed.is_empty());
        assert_eq!(subbands.len(), 4);
    }

    #[test]
    fn test_linear_phase_filter_design() {
        let config = PerfectReconstructionConfig {
            num_channels: 2,
            filter_length: 12,
            decimation_factor: 2,
            ..Default::default()
        };

        let filter_bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::LinearPhase)
            .expect("filter bank creation should succeed");

        // Verify that the linear phase prototype has symmetric properties
        // Note: The actual filters may not be perfectly symmetric due to modulation
        assert_eq!(filter_bank.analysis_filters.nrows(), 2);
        assert_eq!(filter_bank.analysis_filters.ncols(), 12);

        // Check that we can successfully create and use the filter bank
        assert!(!filter_bank.analysis_filters.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_multirate_converter() {
        let mut converter =
            MultirateConverter::new(3, 2, 32).expect("converter creation should succeed"); // Smaller filter
        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let output = converter
            .convert(&input)
            .expect("conversion should succeed");

        // Output length should be related to input length times conversion ratio
        // But exact length depends on filtering and boundary conditions
        assert!(!output.is_empty());

        assert_eq!(converter.conversion_ratio(), 1.5);
    }

    #[test]
    fn test_filter_bank_properties_analysis() {
        let config = PerfectReconstructionConfig {
            num_channels: 2,
            filter_length: 8,
            decimation_factor: 2,
            ..Default::default()
        };

        let filter_bank = PerfectReconstructionFilterBank::new(config, PrFilterDesign::Orthogonal)
            .expect("filter bank creation should succeed");

        let properties = filter_bank
            .analyze_properties()
            .expect("property analysis should succeed");

        // Check that analysis provides reasonable values
        assert!(properties.aliasing_level >= 0.0);
        assert!(properties.imaging_level >= 0.0);
        assert!(properties.stopband_attenuation > 0.0);
        assert!(properties.passband_ripple >= 0.0);
    }

    #[test]
    fn test_custom_prototype_design() {
        let prototype = Array1::from_vec(vec![0.1, 0.2, 0.4, 0.2]);
        let config = PerfectReconstructionConfig {
            num_channels: 2,
            filter_length: 4,
            decimation_factor: 2,
            ..Default::default()
        };

        let filter_bank = PerfectReconstructionFilterBank::new(
            config,
            PrFilterDesign::CustomPrototype(prototype),
        )
        .expect("filter bank creation should succeed");

        let input = Array1::from_vec(vec![1.0, -1.0, 1.0, -1.0]);
        let subbands = filter_bank
            .analysis(&input)
            .expect("analysis should succeed");
        let reconstructed = filter_bank
            .synthesis(&subbands)
            .expect("synthesis should succeed");

        assert!(!reconstructed.is_empty());
        assert_eq!(subbands.len(), 2);
    }

    #[test]
    fn test_polyphase_decomposition() {
        let config = PerfectReconstructionConfig {
            num_channels: 4,
            filter_length: 16,
            decimation_factor: 4,
            ..Default::default()
        };

        let filter_bank =
            PerfectReconstructionFilterBank::new(config, PrFilterDesign::ModulatedDft)
                .expect("filter bank creation should succeed");

        // Check polyphase matrix dimensions
        assert_eq!(filter_bank.analysis_polyphase.shape(), &[4, 4, 4]);
        assert_eq!(filter_bank.synthesis_polyphase.shape(), &[4, 4, 4]);

        let input = Array1::linspace(0.0, 15.0, 16);
        let subbands = filter_bank
            .analysis(&input)
            .expect("analysis should succeed");
        assert_eq!(subbands.len(), 4);

        // Each subband should be decimated
        for subband in &subbands {
            assert_eq!(subband.len(), 4); // 16 / 4 = 4
        }
    }
}
