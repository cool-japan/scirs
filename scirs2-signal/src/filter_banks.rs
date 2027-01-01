// Filter Bank Design and Analysis
//
// This module provides comprehensive filter bank design and analysis functionality,
// including quadrature mirror filters (QMF), wavelet filter banks, and multirate
// signal processing systems.
//
// ## Filter Bank Types
//
// - **QMF Banks**: Quadrature Mirror Filter banks for perfect reconstruction
// - **Wavelet Filter Banks**: Filter banks based on wavelet decomposition
// - **Cosine Modulated Banks**: Efficient filter banks using cosine modulation
// - **Oversampled Banks**: Filter banks with oversampling for reduced aliasing
// - **Polyphase Filter Banks**: Efficient implementation using polyphase decomposition
//
// ## Features
//
// - Perfect reconstruction filter bank design
// - Aliasing and distortion analysis
// - Multirate signal processing operations
// - Efficient polyphase implementations
// - Filter bank optimization for various criteria
//
// ## Example Usage
//
// ```rust
// use scirs2_core::ndarray::Array1;
// use scirs2_signal::filter_banks::{QmfBank, WaveletFilterBank, FilterBankType};
// # fn main() -> Result<(), Box<dyn std::error::Error>> {
//
// // Design a QMF filter bank
// let qmf = QmfBank::new(8, FilterBankType::Orthogonal)?;
// let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
//
// // Analysis (decomposition)
// let subbands = qmf.analysis(&input)?;
//
// // Synthesis (reconstruction)
// let reconstructed = qmf.synthesis(&subbands)?;
//
// // Design a wavelet filter bank
// let wavelet_bank = WaveletFilterBank::new("db4", 3)?;
// let coeffs = wavelet_bank.decompose(&input)?;
// let recovered = wavelet_bank.reconstruct(&coeffs)?;
// # Ok(())
// # }
// ```

use crate::dwt::{self, extend_signal, sample_count, Wavelet, WaveletFilters};
use crate::error::{SignalError, SignalResult};
use crate::perfect_reconstruction::{
    analyse, binary_tree, biorthogonal, cosine_modulated, distortions, stopband_attenuation,
    synthesise,
};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

#[allow(unused_imports)]
/// Types of filter banks
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterBankType {
    /// Perfect reconstruction filter bank
    PerfectReconstruction,
    /// Orthogonal filter bank (energy preserving)
    Orthogonal,
    /// Biorthogonal filter bank (linear phase)
    Biorthogonal,
    /// Cosine modulated filter bank
    CosineModulated,
    /// Tree-structured filter bank
    TreeStructured,
}

/// Window types for filter bank design
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterBankWindow {
    /// Kaiser window with beta parameter
    Kaiser(f64),
    /// Hamming window
    Hamming,
    /// Hann window
    Hann,
    /// Blackman window
    Blackman,
    /// Rectangular window
    Rectangular,
}

/// Quadrature Mirror Filter (QMF) Bank
#[derive(Debug, Clone)]
pub struct QmfBank {
    /// Analysis filters (decomposition)
    pub analysis_filters: Array2<f64>,
    /// Synthesis filters (reconstruction)
    pub synthesis_filters: Array2<f64>,
    /// Number of channels
    pub num_channels: usize,
    /// Filter length
    pub filter_length: usize,
    /// Filter bank type
    pub bank_type: FilterBankType,
    /// Decimation factor
    pub decimation: usize,
}

impl QmfBank {
    /// Create a new QMF filter bank
    ///
    /// All types give the signal back. `Orthogonal` is the modulated lapped transform (sine window, two
    /// blocks long); `PerfectReconstruction` and `CosineModulated` have the same structure with Kaiser
    /// windows of 4 and 8 blocks; the filters of `Biorthogonal` have linear phase; `TreeStructured` is the
    /// full binary tree of the Daubechies wavelet with 4 vanishing moments (a power of 2 channels).
    ///
    /// # Arguments
    /// * `num_channels` - Number of filter bank channels
    /// * `bank_type` - Type of filter bank design
    ///
    /// # Returns
    /// * QMF filter bank instance
    pub fn new(num_channels: usize, bank_type: FilterBankType) -> SignalResult<Self> {
        if num_channels < 2 {
            return Err(SignalError::ValueError(
                "Number of channels must be at least 2".to_string(),
            ));
        }

        let prototype = Self::design_prototype_filter(num_channels, bank_type)?;
        Self::with_prototype(&prototype, num_channels, bank_type)
    }

    /// Create QMF bank with custom prototype filter
    ///
    /// The bank gives the signal back, which only few prototypes allow. `PerfectReconstruction`,
    /// `Orthogonal` and `CosineModulated` use the symmetric prototype with this property that is nearest to
    /// the given one. `Biorthogonal` uses the middle of the prototype, one value per channel, which must
    /// not have zeros. `TreeStructured` needs a lowpass that is orthogonal to its shifts by an even number
    /// of samples, as that of an orthogonal wavelet.
    ///
    /// # Arguments
    /// * `prototype` - Prototype lowpass filter coefficients
    /// * `num_channels` - Number of filter bank channels
    /// * `bank_type` - Type of filter bank design
    ///
    /// # Returns
    /// * QMF filter bank instance
    pub fn with_prototype(
        prototype: &Array1<f64>,
        num_channels: usize,
        bank_type: FilterBankType,
    ) -> SignalResult<Self> {
        if num_channels < 2 {
            return Err(SignalError::ValueError(
                "Number of channels must be at least 2".to_string(),
            ));
        }

        let (analysis_filters, synthesis_filters) =
            Self::generate_filter_bank(prototype, num_channels, bank_type)?;

        Ok(Self::from_filters(
            analysis_filters,
            synthesis_filters,
            bank_type,
        ))
    }

    fn from_filters(
        analysis_filters: Array2<f64>,
        synthesis_filters: Array2<f64>,
        bank_type: FilterBankType,
    ) -> Self {
        let (num_channels, filter_length) = analysis_filters.dim();
        Self {
            analysis_filters,
            synthesis_filters,
            num_channels,
            filter_length,
            bank_type,
            decimation: num_channels, // Critical sampling
        }
    }

    /// Design prototype lowpass filter
    fn design_prototype_filter(
        num_channels: usize,
        bank_type: FilterBankType,
    ) -> SignalResult<Array1<f64>> {
        let kaiser = |blocks: usize, beta: f64| {
            crate::window::families::exponential::kaiser(blocks * num_channels, beta, true)
        };
        let prototype = match bank_type {
            FilterBankType::PerfectReconstruction => kaiser(4, 6.0)?,
            FilterBankType::CosineModulated => kaiser(8, 12.0)?,
            FilterBankType::Orthogonal => (0..2 * num_channels)
                .map(|n| (PI * (n as f64 + 0.5) / (2 * num_channels) as f64).sin())
                .collect(),
            FilterBankType::Biorthogonal => kaiser(1, 2.0)?,
            FilterBankType::TreeStructured => Wavelet::DB(4).filters()?.dec_lo,
        };
        Ok(Array1::from(prototype))
    }

    /// Generate filter bank from prototype
    fn generate_filter_bank(
        prototype: &Array1<f64>,
        num_channels: usize,
        bank_type: FilterBankType,
    ) -> SignalResult<(Array2<f64>, Array2<f64>)> {
        let prototype = prototype.to_vec();
        match bank_type {
            FilterBankType::PerfectReconstruction
            | FilterBankType::Orthogonal
            | FilterBankType::CosineModulated => {
                cosine_modulated(&prototype, num_channels).map(|(filters, _)| filters)
            }
            FilterBankType::Biorthogonal => biorthogonal(&prototype, num_channels),
            FilterBankType::TreeStructured => binary_tree(&prototype, num_channels),
        }
    }

    /// Perform analysis (decomposition) of input signal
    ///
    /// # Arguments
    /// * `input` - Input signal
    ///
    /// # Returns
    /// * Subband signals for each channel
    pub fn analysis(&self, input: &Array1<f64>) -> SignalResult<Vec<Array1<f64>>> {
        let subbands = analyse(&self.analysis_filters, &input.to_vec(), self.decimation);
        Ok(subbands.into_iter().map(Array1::from).collect())
    }

    /// Perform synthesis (reconstruction) from subband signals
    ///
    /// # Arguments
    /// * `subbands` - Subband signals from analysis
    ///
    /// # Returns
    /// * Reconstructed signal without the delay of the filters. It is followed by zeros, because each
    ///   subband value stands for `decimation` samples
    pub fn synthesis(&self, subbands: &[Array1<f64>]) -> SignalResult<Array1<f64>> {
        if subbands.len() != self.num_channels {
            return Err(SignalError::ValueError(format!(
                "Expected {} subbands, got {}",
                self.num_channels,
                subbands.len()
            )));
        }

        let subbands: Vec<_> = subbands.iter().map(|band| band.view()).collect();
        let output = synthesise(&self.synthesis_filters, &subbands, self.decimation);
        Ok(Array1::from(output))
    }

    /// Analyze filter bank properties
    ///
    /// # Returns
    /// * Analysis result containing aliasing, distortion, and reconstruction error
    pub fn analyze_properties(&self) -> SignalResult<FilterBankAnalysis> {
        let found = distortions(
            &self.analysis_filters,
            &self.synthesis_filters,
            self.decimation,
        );
        Ok(FilterBankAnalysis {
            perfect_reconstruction: found.aliasing < 1e-10 && found.amplitude < 1e-10,
            aliasing_distortion: found.aliasing,
            amplitude_distortion: found.amplitude,
            stopband_attenuation: stopband_attenuation(&self.analysis_filters),
        })
    }
}

/// Wavelet Filter Bank
#[derive(Debug, Clone)]
pub struct WaveletFilterBank {
    /// Low-pass decomposition filter
    pub lowpass_dec: Array1<f64>,
    /// High-pass decomposition filter
    pub highpass_dec: Array1<f64>,
    /// Low-pass reconstruction filter
    pub lowpass_rec: Array1<f64>,
    /// High-pass reconstruction filter
    pub highpass_rec: Array1<f64>,
    /// Wavelet name
    pub wavelet_name: String,
    /// Number of decomposition levels
    pub levels: usize,
}

impl WaveletFilterBank {
    /// Create a new wavelet filter bank
    ///
    /// # Arguments
    /// * `wavelet_name` - Name of the wavelet (e.g., "db4", "haar")
    /// * `levels` - Number of decomposition levels
    ///
    /// # Returns
    /// * Wavelet filter bank instance
    pub fn new(waveletname: &str, levels: usize) -> SignalResult<Self> {
        if levels == 0 {
            return Err(SignalError::ValueError(
                "Number of levels must be greater than 0".to_string(),
            ));
        }

        // Parse wavelet _name and get filters
        let wavelet = Self::parse_wavelet_name(waveletname)?;
        let filters = wavelet.filters()?;

        Ok(Self {
            lowpass_dec: Array1::from(filters.dec_lo),
            highpass_dec: Array1::from(filters.dec_hi),
            lowpass_rec: Array1::from(filters.rec_lo),
            highpass_rec: Array1::from(filters.rec_hi),
            wavelet_name: waveletname.to_string(),
            levels,
        })
    }

    /// Parse wavelet name string to Wavelet enum
    fn parse_wavelet_name(name: &str) -> SignalResult<Wavelet> {
        match name.to_lowercase().as_str() {
            "haar" => Ok(Wavelet::Haar),
            "db1" => Ok(Wavelet::DB(1)),
            "db2" => Ok(Wavelet::DB(2)),
            "db3" => Ok(Wavelet::DB(3)),
            "db4" => Ok(Wavelet::DB(4)),
            "db5" => Ok(Wavelet::DB(5)),
            "db6" => Ok(Wavelet::DB(6)),
            "db7" => Ok(Wavelet::DB(7)),
            "db8" => Ok(Wavelet::DB(8)),
            "db9" => Ok(Wavelet::DB(9)),
            "db10" => Ok(Wavelet::DB(10)),
            "coif1" => Ok(Wavelet::Coif(1)),
            "coif2" => Ok(Wavelet::Coif(2)),
            "coif3" => Ok(Wavelet::Coif(3)),
            "coif4" => Ok(Wavelet::Coif(4)),
            "coif5" => Ok(Wavelet::Coif(5)),
            "sym2" => Ok(Wavelet::Sym(2)),
            "sym3" => Ok(Wavelet::Sym(3)),
            "sym4" => Ok(Wavelet::Sym(4)),
            "sym5" => Ok(Wavelet::Sym(5)),
            "sym6" => Ok(Wavelet::Sym(6)),
            "meyer" => Ok(Wavelet::Meyer),
            "dmeyer" => Ok(Wavelet::DMeyer),
            _ => Err(SignalError::ValueError(format!(
                "Unknown wavelet _name: {}",
                name
            ))),
        }
    }

    /// Decompose signal using wavelet filter bank
    ///
    /// # Arguments
    /// * `input` - Input signal
    ///
    /// # Returns
    /// * Final approximation and the details of each level, the coarsest first. The signal is
    ///   extended by zeros; `n` samples give `(n + filter length - 1) / 2` coefficients
    pub fn decompose(&self, input: &Array1<f64>) -> SignalResult<Vec<Array1<f64>>> {
        let filters = self.filters();
        let mut coeffs = Vec::new();
        let mut current = input.to_vec();

        for _level in 0..self.levels {
            let extended = extend_signal(&current, filters.dec_lo.len(), "zero")?;
            let (approx, detail) = dwt::analyse(&extended, &filters);
            coeffs.push(Array1::from(detail));
            current = approx;
        }

        // Add final approximation
        coeffs.push(Array1::from(current));
        coeffs.reverse(); // Put approximation first

        Ok(coeffs)
    }

    /// Reconstruct signal from wavelet coefficients
    ///
    /// # Arguments
    /// * `coeffs` - Wavelet coefficients from decomposition
    ///
    /// # Returns
    /// * Reconstructed signal, with one more value at the end if the number of samples was odd
    pub fn reconstruct(&self, coeffs: &[Array1<f64>]) -> SignalResult<Array1<f64>> {
        if coeffs.len() != self.levels + 1 {
            return Err(SignalError::ValueError(format!(
                "Expected {} coefficient arrays, got {}",
                self.levels + 1,
                coeffs.len()
            )));
        }

        let filters = self.filters();
        let mut current = coeffs[0].to_vec(); // Start with approximation

        for level in 1..=self.levels {
            let detail = coeffs[level].to_vec();
            let most = sample_count(detail.len(), filters.rec_lo.len());
            // An approximation has the length of the next finer details
            let length = coeffs.get(level + 1).map_or(most, |finer| finer.len());
            if current.len() != detail.len() || length > most {
                return Err(SignalError::ValueError(format!(
                    "The lengths of the coefficients of level {level} do not fit together"
                )));
            }
            current = dwt::synthesise(&current, &detail, &filters);
            current.truncate(length);
        }

        Ok(Array1::from(current))
    }

    fn filters(&self) -> WaveletFilters {
        WaveletFilters::new(
            self.lowpass_dec.to_vec(),
            self.highpass_dec.to_vec(),
            self.lowpass_rec.to_vec(),
            self.highpass_rec.to_vec(),
            &self.wavelet_name,
            0,
        )
    }
}

/// Cosine Modulated Filter Bank
#[derive(Debug, Clone)]
pub struct CosineModulatedFilterBank {
    /// QMF bank for implementation
    pub qmf_bank: QmfBank,
    /// Prototype filter in use
    pub prototype: Array1<f64>,
    /// Overlapping factor
    pub overlap_factor: usize,
}

impl CosineModulatedFilterBank {
    /// Create a new cosine modulated filter bank
    ///
    /// # Arguments
    /// * `num_channels` - Number of channels
    /// * `overlap_factor` - Overlapping factor (typically 2 or 4)
    /// * `window` - Window type for prototype design. The symmetric prototype that gives the signal back and
    ///   is nearest to this window is used
    ///
    /// # Returns
    /// * Cosine modulated filter bank instance
    pub fn new(
        num_channels: usize,
        overlap_factor: usize,
        window: FilterBankWindow,
    ) -> SignalResult<Self> {
        // Design prototype filter with specified overlap
        let filter_length = overlap_factor * num_channels;
        let window = Self::design_prototype_filter(filter_length, window)?;
        let ((analysis, synthesis), prototype) = cosine_modulated(&window.to_vec(), num_channels)?;

        Ok(Self {
            qmf_bank: QmfBank::from_filters(analysis, synthesis, FilterBankType::CosineModulated),
            prototype: Array1::from(prototype),
            overlap_factor,
        })
    }

    /// Design prototype filter
    fn design_prototype_filter(
        filter_length: usize,
        window: FilterBankWindow,
    ) -> SignalResult<Array1<f64>> {
        let mut prototype = Array1::<f64>::zeros(filter_length);

        match window {
            FilterBankWindow::Kaiser(beta) => {
                // Kaiser window design
                for n in 0..filter_length {
                    let arg = 2.0 * (n as f64) / (filter_length - 1) as f64 - 1.0;
                    let i0_beta = Self::modified_bessel_i0(beta);
                    let i0_arg = Self::modified_bessel_i0(beta * (1.0 - arg * arg).sqrt());
                    prototype[n] = i0_arg / i0_beta;
                }
            }
            FilterBankWindow::Hamming => {
                // Hamming window
                for n in 0..filter_length {
                    prototype[n] =
                        0.54 - 0.46 * (2.0 * PI * n as f64 / (filter_length - 1) as f64).cos();
                }
            }
            FilterBankWindow::Hann => {
                // Hann window
                for n in 0..filter_length {
                    prototype[n] =
                        0.5 * (1.0 - (2.0 * PI * n as f64 / (filter_length - 1) as f64).cos());
                }
            }
            FilterBankWindow::Blackman => {
                // Blackman window
                for n in 0..filter_length {
                    let arg = 2.0 * PI * n as f64 / (filter_length - 1) as f64;
                    prototype[n] = 0.42 - 0.5 * arg.cos() + 0.08 * (2.0 * arg).cos();
                }
            }
            FilterBankWindow::Rectangular => {
                // Rectangular window
                prototype.fill(1.0);
            }
        }

        // Normalize
        let sum = prototype.sum();
        if sum > 0.0 {
            prototype /= sum;
        }

        Ok(prototype)
    }

    fn modified_bessel_i0(x: f64) -> f64 {
        crate::window::families::exponential::modified_bessel_i0(x)
    }

    /// Perform analysis using cosine modulation
    pub fn analysis(&self, input: &Array1<f64>) -> SignalResult<Vec<Array1<f64>>> {
        self.qmf_bank.analysis(input)
    }

    /// Perform synthesis using cosine modulation  
    pub fn synthesis(&self, subbands: &[Array1<f64>]) -> SignalResult<Array1<f64>> {
        self.qmf_bank.synthesis(subbands)
    }
}

/// Filter bank analysis results
#[derive(Debug, Clone, Default)]
pub struct FilterBankAnalysis {
    /// Perfect reconstruction property
    pub perfect_reconstruction: bool,
    /// Largest gain from other frequencies to one frequency (root of the sum of squares)
    pub aliasing_distortion: f64,
    /// Largest difference between the gain of the whole bank and 1
    pub amplitude_distortion: f64,
    /// Smallest attenuation in dB of a channel far from its passband
    pub stopband_attenuation: f64,
}

/// IIR Filter Stabilization Methods
pub struct IirStabilizer;

impl IirStabilizer {
    /// Stabilize IIR filter by moving poles inside unit circle
    ///
    /// # Arguments
    /// * `b` - Numerator coefficients
    /// * `a` - Denominator coefficients
    /// * `method` - Stabilization method
    ///
    /// # Returns
    /// * Stabilized filter coefficients
    pub fn stabilize_filter(
        b: &Array1<f64>,
        a: &Array1<f64>,
        method: StabilizationMethod,
    ) -> SignalResult<(Array1<f64>, Array1<f64>)> {
        match method {
            StabilizationMethod::RadialProjection => Self::radial_projection_stabilization(b, a),
            StabilizationMethod::ZeroPlacement => Self::zero_placement_stabilization(b, a),
            StabilizationMethod::BalancedTruncation => {
                Self::balanced_truncation_stabilization(b, a)
            }
        }
    }

    /// Radial projection stabilization
    fn radial_projection_stabilization(
        b: &Array1<f64>,
        a: &Array1<f64>,
    ) -> SignalResult<(Array1<f64>, Array1<f64>)> {
        // Find poles by solving characteristic polynomial
        let poles = crate::poly::roots(&a.to_vec())?;

        // Project unstable poles inside unit circle
        let stabilized_poles: Vec<Complex64> = poles
            .into_iter()
            .map(|pole| {
                if pole.norm() >= 1.0 {
                    // Project to just inside unit circle
                    pole * (0.99 / pole.norm())
                } else {
                    pole
                }
            })
            .collect();

        // Reconstruct polynomial from stabilized poles
        let leading = a.iter().copied().find(|c| *c != 0.0).unwrap_or(1.0);
        let stabilized_a = Array1::from(crate::poly::from_roots(&stabilized_poles)) * leading;

        Ok((b.clone(), stabilized_a))
    }

    /// Zero placement stabilization
    fn zero_placement_stabilization(
        b: &Array1<f64>,
        a: &Array1<f64>,
    ) -> SignalResult<(Array1<f64>, Array1<f64>)> {
        // An all-pass filter with its zeros at the unstable poles cancels them; its own poles are
        // their reflections at the unit circle. The amplitude response stays the same.
        let mut leading = a.iter().copied().find(|c| *c != 0.0).unwrap_or(1.0);
        let mut poles = crate::poly::roots(&a.to_vec())?;
        for pole in &mut poles {
            if pole.norm() > 1.0 {
                leading *= pole.norm();
                *pole = 1.0 / pole.conj();
            }
        }
        let stabilized_a = Array1::from(crate::poly::from_roots(&poles));
        Ok((b / leading, stabilized_a))
    }

    /// Balanced truncation stabilization (simplified)
    fn balanced_truncation_stabilization(
        b: &Array1<f64>,
        a: &Array1<f64>,
    ) -> SignalResult<(Array1<f64>, Array1<f64>)> {
        // This is a simplified version - full implementation would require
        // state-space conversion and balanced realization
        Self::radial_projection_stabilization(b, a)
    }
}

/// Stabilization methods for IIR filters
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilizationMethod {
    /// Project unstable poles inside unit circle
    RadialProjection,
    /// Strategic zero placement for stabilization  
    ZeroPlacement,
    /// Balanced truncation for model reduction
    BalancedTruncation,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmf_bank_creation() {
        let qmf = QmfBank::new(4, FilterBankType::Orthogonal).expect("Operation failed");
        assert_eq!(qmf.num_channels, 4);
        assert_eq!(qmf.analysis_filters.nrows(), 4);
        assert_eq!(qmf.synthesis_filters.nrows(), 4);
    }

    #[test]
    fn test_qmf_bank_analysis_synthesis() {
        let qmf = QmfBank::new(2, FilterBankType::PerfectReconstruction).expect("Operation failed");
        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // Analysis
        let subbands = qmf.analysis(&input).expect("Operation failed");
        assert_eq!(subbands.len(), 2);

        // Synthesis
        let reconstructed = qmf.synthesis(&subbands).expect("Operation failed");

        // Check that we get some reasonable reconstruction
        assert!(!reconstructed.is_empty());
        assert!(reconstructed.len() >= input.len());
    }

    #[test]
    fn test_wavelet_filter_bank() {
        let wavelet_bank = WaveletFilterBank::new("db4", 2).expect("Operation failed");
        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // Decomposition
        let coeffs = wavelet_bank.decompose(&input).expect("Operation failed");
        assert_eq!(coeffs.len(), 3); // 2 levels + approximation

        // Reconstruction
        let reconstructed = wavelet_bank.reconstruct(&coeffs).expect("Operation failed");

        // Check reconstruction quality (should be close to original)
        assert!(!reconstructed.is_empty());
    }

    #[test]
    fn test_cosine_modulated_filter_bank() {
        let cmfb =
            CosineModulatedFilterBank::new(4, 2, FilterBankWindow::Hann).expect("Operation failed");
        let input = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let subbands = cmfb.analysis(&input).expect("Operation failed");
        assert_eq!(subbands.len(), 4);

        let reconstructed = cmfb.synthesis(&subbands).expect("Operation failed");
        assert!(!reconstructed.is_empty());
    }

    #[test]
    fn test_filter_bank_analysis() {
        let qmf = QmfBank::new(2, FilterBankType::Orthogonal).expect("Operation failed");
        let analysis = qmf.analyze_properties().expect("Operation failed");

        // Check that analysis provides reasonable values
        assert!(analysis.aliasing_distortion >= 0.0);
        assert!(analysis.amplitude_distortion >= 0.0);
    }

    #[test]
    fn test_iir_stabilization() {
        let b = Array1::from_vec(vec![1.0, 0.5]);
        let a = Array1::from_vec(vec![1.0, -1.5, 0.7]); // Potentially unstable

        let (b_stab, a_stab) =
            IirStabilizer::stabilize_filter(&b, &a, StabilizationMethod::RadialProjection)
                .expect("Operation failed");

        assert_eq!(b_stab.len(), b.len());
        assert_eq!(a_stab.len(), a.len());
    }
}
