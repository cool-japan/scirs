//! Advanced Quasi-Monte Carlo sequences and stratified sampling
//!
//! This module extends the basic QMC functionality with advanced low-discrepancy
//! sequences, sophisticated stratified sampling methods, and enhanced integration techniques.

use crate::error::{StatsError, StatsResult as Result};
use crate::error_handling_v2::ErrorCode;
use crate::unified_error_handling::global_error_handler;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::random::digital_net::DigitalNet;
use scirs2_core::random::qmc::{digits_in_base, FaureGenerator, HaltonGenerator, QmcError};
use scirs2_core::random::radical_inverse::RadicalInverse;
use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
use scirs2_core::validation::*;
use std::collections::HashSet;

/// Advanced QMC sequence types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QMCSequenceType {
    /// Sobol sequence (binary digital net)
    Sobol,
    /// Halton sequence (radical inverse)
    Halton,
    /// Niederreiter sequence (generalized digital net)
    Niederreiter,
    /// Faure sequence (simplex-based)
    Faure,
    /// Generalized Halton sequence (improved uniformity)
    GeneralizedHalton,
    /// Latin Hypercube with enhanced uniformity
    OptimalLHS,
}

/// Stratified sampling configuration
#[derive(Debug, Clone)]
pub struct StratifiedSamplingConfig {
    /// Number of strata per dimension
    pub strata_per_dimension: usize,
    /// Sampling method within each stratum
    pub intra_stratum_method: IntraStratumMethod,
    /// Whether to use proportional allocation. The strata have equal volumes, so
    /// that the proportional and the equal allocation are the same.
    pub proportional_allocation: bool,
    /// Minimum samples per stratum. Without effect: every stratum gets
    /// `n / strata` samples, and randomly drawn strata get one more.
    pub min_samples_per_stratum: usize,
    /// Reserved for an adaptive refinement, which needs the function that is
    /// integrated; [`StratifiedSampler::generate`] does not refine
    pub adaptive_refinement: bool,
    /// Reserved for the adaptive refinement
    pub refinement_threshold: f64,
}

/// Methods for sampling within strata
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IntraStratumMethod {
    /// Random sampling within stratum
    Random,
    /// Centroid of the stratum
    Centroid,
    /// Randomised QMC sequence within stratum
    QMC(QMCSequenceType),
    /// Antithetic sampling: every second point of a stratum is the mirror image
    /// of the one before it
    Antithetic,
}

impl Default for StratifiedSamplingConfig {
    fn default() -> Self {
        Self {
            strata_per_dimension: 4,
            intra_stratum_method: IntraStratumMethod::Random,
            proportional_allocation: false,
            min_samples_per_stratum: 1,
            adaptive_refinement: false,
            refinement_threshold: 0.01,
        }
    }
}

/// Advanced QMC sequence generator
///
/// * `Sobol`: Sobol' sequence in the order of the Gray code; with `scramble`, a
///   random linear scramble and a random digital shift.
/// * `Niederreiter`: Niederreiter sequence in base 2; scrambled like `Sobol`.
/// * `Halton`: Halton sequence; with `scramble`, an independent random
///   permutation for each digit.
/// * `GeneralizedHalton`: Halton sequence whose digits are multiplied by a fixed
///   factor per base, which breaks the correlation between coordinates with
///   large bases; scrambled like `Halton`.
/// * `Faure`: Faure sequence in the smallest prime base that is not less than the
///   dimension; with `scramble`, a random digital shift.
/// * `OptimalLHS`: Latin hypercube sample with one point in each of the `n`
///   intervals of each coordinate, improved by exchanges that make its centred
///   discrepancy smaller. It is always random. A sample belongs to one number of
///   points, so that [`AdvancedQMCGenerator::next_point`] is an error for it.
pub struct AdvancedQMCGenerator {
    dimension: usize,
    current_index: usize,
    generator_state: QMCGeneratorState,
}

/// Internal state for different QMC generators
enum QMCGeneratorState {
    Net(DigitalNet),
    Halton(RadicalInverse),
    Faure(FaureGenerator, Vec<Vec<u32>>),
    OptimalLHS(Box<StdRng>),
}

impl AdvancedQMCGenerator {
    /// Create a new advanced QMC generator
    pub fn new(
        sequence_type: QMCSequenceType,
        dimension: usize,
        scramble: bool,
        seed: Option<u64>,
    ) -> Result<Self> {
        let handler = global_error_handler();

        if dimension == 0 {
            return Err(handler
                .create_validation_error(
                    ErrorCode::E1001,
                    "AdvancedQMCGenerator::new",
                    "dimension",
                    dimension,
                    "Dimension must be positive",
                )
                .error);
        }

        let max_dim = match sequence_type {
            QMCSequenceType::Sobol => 21201, // Practical limit for Sobol
            QMCSequenceType::Halton => 1000,
            QMCSequenceType::Niederreiter => 100,
            QMCSequenceType::Faure => 50,
            QMCSequenceType::GeneralizedHalton => 500,
            QMCSequenceType::OptimalLHS => 1000,
        };

        if dimension > max_dim {
            return Err(handler
                .create_validation_error(
                    ErrorCode::E1001,
                    "AdvancedQMCGenerator::new",
                    "dimension",
                    format!("{} (max: {})", dimension, max_dim),
                    format!(
                        "{:?} sequence supports up to {} dimensions",
                        sequence_type, max_dim
                    ),
                )
                .error);
        }

        let mut rng = generator_from_seed(seed);
        let net = |net: std::result::Result<DigitalNet, QmcError>, rng: &mut StdRng| {
            let mut net = net.map_err(|e| StatsError::InvalidArgument(e.to_string()))?;
            if scramble {
                net.scramble(rng);
            }
            Ok::<_, StatsError>(QMCGeneratorState::Net(net))
        };
        let primes = || HaltonGenerator::generate_primes(dimension);
        let generator_state = match sequence_type {
            QMCSequenceType::Sobol => net(DigitalNet::sobol(dimension), &mut rng)?,
            QMCSequenceType::Niederreiter => {
                net(DigitalNet::niederreiter(dimension, true), &mut rng)?
            }
            QMCSequenceType::Halton | QMCSequenceType::GeneralizedHalton if scramble => {
                QMCGeneratorState::Halton(RadicalInverse::scrambled(primes(), &mut rng))
            }
            QMCSequenceType::Halton => QMCGeneratorState::Halton(RadicalInverse::plain(primes())),
            QMCSequenceType::GeneralizedHalton => {
                QMCGeneratorState::Halton(RadicalInverse::multiplied(primes()))
            }
            QMCSequenceType::Faure => {
                let faure = FaureGenerator::dimension(dimension)
                    .map_err(|e| StatsError::InvalidArgument(e.to_string()))?;
                let shift = if scramble {
                    let digits = (53.0 / f64::from(faure.base()).log2()).ceil() as usize;
                    (0..dimension)
                        .map(|_| {
                            (0..digits)
                                .map(|_| rng.random_range(0..faure.base()))
                                .collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                QMCGeneratorState::Faure(faure, shift)
            }
            QMCSequenceType::OptimalLHS => QMCGeneratorState::OptimalLHS(Box::new(rng)),
        };

        Ok(Self {
            dimension,
            current_index: 0,
            generator_state,
        })
    }

    /// Generate n samples from the sequence
    pub fn generate(&mut self, n: usize) -> Result<Array2<f64>> {
        check_positive(n, "n")?;

        if let QMCGeneratorState::OptimalLHS(rng) = &mut self.generator_state {
            return Ok(optimized_latin_hypercube(n, self.dimension, rng));
        }

        let mut samples = Array2::zeros((n, self.dimension));
        for mut row in samples.rows_mut() {
            row.assign(&self.next_point()?);
        }
        Ok(samples)
    }

    /// Get the next point in the sequence
    ///
    /// # Errors
    ///
    /// For `OptimalLHS`, which has no sequence of points: use
    /// [`AdvancedQMCGenerator::generate`].
    pub fn next_point(&mut self) -> Result<Array1<f64>> {
        let index = self.current_index as u64;
        let point = match &self.generator_state {
            QMCGeneratorState::Net(net) => Array1::from_vec(net.gray_point(index)),
            QMCGeneratorState::Halton(digits) => Array1::from_vec(digits.point(index)),
            QMCGeneratorState::Faure(faure, shift) if shift.is_empty() => {
                Array1::from_vec(faure.point_at(index))
            }
            QMCGeneratorState::Faure(faure, shift) => {
                let base = faure.base();
                faure
                    .digits_at(index)
                    .iter_mut()
                    .zip(shift)
                    .map(|(digits, shift)| {
                        digits.resize(digits.len().max(shift.len()), 0);
                        for (digit, add) in digits.iter_mut().zip(shift) {
                            *digit = (*digit + add) % base;
                        }
                        digits_in_base(digits, base)
                    })
                    .collect()
            }
            QMCGeneratorState::OptimalLHS(_) => {
                return Err(StatsError::InvalidArgument(
                    "a Latin hypercube sample has no next point: its intervals depend on the \
                     number of points; use generate(n)"
                        .to_string(),
                ))
            }
        };
        self.current_index += 1;
        Ok(point)
    }
}

fn generator_from_seed(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_rng(&mut scirs2_core::random::thread_rng()),
    }
}

/// Latin hypercube sample, improved by random exchanges
///
/// An exchange of one coordinate between two points keeps the Latin hypercube.
/// It is kept if the centred discrepancy (Hickernell 1998) becomes smaller. The
/// number of attempts is limited to about `5 10^6 / (n d)`.
fn optimized_latin_hypercube(n: usize, d: usize, rng: &mut StdRng) -> Array2<f64> {
    let mut sample = Array2::zeros((n, d));
    for mut column in sample.columns_mut() {
        let mut intervals: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            intervals.swap(i, rng.random_range(0..=i));
        }
        for (value, interval) in column.iter_mut().zip(intervals) {
            let value_in_interval = (interval as f64 + rng.random::<f64>()) / n as f64;
            // Rounding may reach the end of the interval.
            *value = value_in_interval.min(1.0 - f64::EPSILON / 2.0);
        }
    }
    if n < 2 || d < 2 {
        return sample;
    }

    // Terms of the squared centred discrepancy that contain the points i or j
    let terms = |sample: &Array2<f64>, i: usize, j: usize| {
        let count = n as f64;
        let mut sum = 0.0;
        for p in [i, j] {
            let mut single = 1.0;
            for &x in sample.row(p) {
                let a = (x - 0.5).abs();
                single *= 1.0 + 0.5 * a - 0.5 * a * a;
            }
            sum -= 2.0 / count * single;
            for q in 0..n {
                if p == j && q == i {
                    continue;
                }
                let mut pair = 1.0;
                for (&x, &y) in sample.row(p).iter().zip(sample.row(q)) {
                    pair *= 1.0 + 0.5 * ((x - 0.5).abs() + (y - 0.5).abs() - (x - y).abs());
                }
                sum += if p == q { pair } else { 2.0 * pair } / (count * count);
            }
        }
        sum
    };
    let attempts = (5_000_000 / (n * d)).min(50 * n * d);
    for _ in 0..attempts {
        let (i, k) = (rng.random_range(0..n), rng.random_range(0..d));
        let j = (i + rng.random_range(1..n)) % n;
        let before = terms(&sample, i, j);
        sample.swap([i, k], [j, k]);
        if terms(&sample, i, j) >= before {
            sample.swap([i, k], [j, k]);
        }
    }
    sample
}

/// Stratified sampling implementation
pub struct StratifiedSampler {
    config: StratifiedSamplingConfig,
    dimension: usize,
}

impl StratifiedSampler {
    /// Create a new stratified sampler
    pub fn new(dimension: usize, config: StratifiedSamplingConfig) -> Result<Self> {
        let handler = global_error_handler();

        if dimension == 0 {
            return Err(handler
                .create_validation_error(
                    ErrorCode::E1001,
                    "StratifiedSampler::new",
                    "_dimension",
                    dimension,
                    "Dimension must be positive",
                )
                .error);
        }

        Ok(Self { config, dimension })
    }

    /// Generate stratified samples
    pub fn generate(&mut self, nsamples_: usize, seed: Option<u64>) -> Result<Array2<f64>> {
        let handler = global_error_handler();

        if nsamples_ == 0 {
            return Err(handler
                .create_validation_error(
                    ErrorCode::E1001,
                    "StratifiedSampler::generate",
                    "n_samples",
                    nsamples_,
                    "Number of samples must be positive",
                )
                .error);
        }

        let per_dimension = self.config.strata_per_dimension;
        let total_strata = u32::try_from(self.dimension)
            .ok()
            .and_then(|d| per_dimension.checked_pow(d))
            .filter(|&total| total > 0)
            .ok_or_else(|| {
                StatsError::InvalidArgument(format!(
                    "{per_dimension} strata in each of {} dimensions cannot be numbered",
                    self.dimension
                ))
            })?;

        // Determine samples per stratum
        let base_samples_per_stratum = nsamples_ / total_strata;
        let remainder = nsamples_ % total_strata;

        let mut samples = Array2::zeros((nsamples_, self.dimension));
        let mut sample_idx = 0;
        let mut rng = generator_from_seed(seed);

        if base_samples_per_stratum > 0 {
            for stratum in 0..total_strata {
                self.fill_stratum(
                    stratum,
                    base_samples_per_stratum,
                    &mut samples,
                    &mut sample_idx,
                    &mut rng,
                )?;
            }
        }

        // The remaining samples go to different strata that are drawn at random:
        // the first strata would favour one corner of the cube.
        let mut drawn = HashSet::with_capacity(remainder);
        for last in total_strata - remainder..total_strata {
            let candidate = rng.random_range(0..=last);
            let stratum = if drawn.insert(candidate) {
                candidate
            } else {
                drawn.insert(last);
                last
            };
            self.fill_stratum(stratum, 1, &mut samples, &mut sample_idx, &mut rng)?;
        }

        Ok(samples)
    }

    /// Put `count` points into one stratum
    fn fill_stratum(
        &self,
        stratum: usize,
        count: usize,
        samples: &mut Array2<f64>,
        next: &mut usize,
        rng: &mut StdRng,
    ) -> Result<()> {
        let width = 1.0 / self.config.strata_per_dimension as f64;
        let stratum_indices = self.linear_to_multi_index(stratum);
        let inside = self.points_in_unit_cube(count, rng)?;
        for point in inside.rows() {
            for (dim, (&u, &index)) in point.iter().zip(&stratum_indices).enumerate() {
                samples[[*next, dim]] = ((index as f64 + u) * width).min(1.0);
            }
            *next += 1;
        }
        Ok(())
    }

    /// Convert linear stratum index to multi-dimensional indices
    fn linear_to_multi_index(&self, linearidx: usize) -> Vec<usize> {
        let mut indices = Vec::with_capacity(self.dimension);
        let mut remaining = linearidx;

        for _ in 0..self.dimension {
            indices.push(remaining % self.config.strata_per_dimension);
            remaining /= self.config.strata_per_dimension;
        }

        indices
    }

    /// Points for one stratum, scaled to the unit cube
    fn points_in_unit_cube(&self, count: usize, rng: &mut StdRng) -> Result<Array2<f64>> {
        let shape = (count, self.dimension);
        Ok(match self.config.intra_stratum_method {
            IntraStratumMethod::Random => Array2::from_shape_fn(shape, |_| rng.random::<f64>()),
            IntraStratumMethod::Centroid => Array2::from_elem(shape, 0.5),
            IntraStratumMethod::QMC(sequence_type) => {
                let seed = Some(rng.random::<u64>());
                AdvancedQMCGenerator::new(sequence_type, self.dimension, true, seed)?
                    .generate(count)?
            }
            IntraStratumMethod::Antithetic => {
                let mut points = Array2::from_shape_fn(shape, |_| rng.random::<f64>());
                for i in (1..count).step_by(2) {
                    for d in 0..self.dimension {
                        points[[i, d]] = 1.0 - points[[i - 1, d]];
                    }
                }
                points
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_advanced_qmc_sobol() {
        let mut generator = AdvancedQMCGenerator::new(QMCSequenceType::Sobol, 2, false, Some(42))
            .expect("Operation failed");

        let samples = generator.generate(100).expect("Operation failed");
        assert_eq!(samples.dim(), (100, 2));

        // Check all samples are in [0,1]^2
        for sample in samples.rows() {
            for &val in sample.iter() {
                assert!(val >= 0.0 && val <= 1.0);
            }
        }
    }

    #[test]
    fn test_stratified_sampler() {
        let config = StratifiedSamplingConfig {
            strata_per_dimension: 3,
            intra_stratum_method: IntraStratumMethod::Random,
            ..Default::default()
        };

        let mut sampler = StratifiedSampler::new(2, config).expect("Operation failed");
        let samples = sampler.generate(50, Some(42)).expect("Operation failed");

        assert_eq!(samples.dim(), (50, 2));

        // Check all samples are in [0,1]^2
        for sample in samples.rows() {
            for &val in sample.iter() {
                assert!(val >= 0.0 && val <= 1.0);
            }
        }
    }

    #[test]
    fn test_niederreiter_sequence() {
        let mut generator =
            AdvancedQMCGenerator::new(QMCSequenceType::Niederreiter, 3, false, Some(42))
                .expect("Operation failed");

        let samples = generator.generate(50).expect("Operation failed");
        assert_eq!(samples.dim(), (50, 3));

        // Basic uniformity check
        for j in 0..3 {
            let column_mean = samples.column(j).sum() / 50.0;
            assert!((column_mean - 0.5).abs() < 0.2); // Reasonable uniformity
        }
    }
}
