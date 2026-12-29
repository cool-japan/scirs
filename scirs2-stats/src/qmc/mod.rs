//! Quasi-Monte Carlo
//!
//! This module provides functions for quasi-Monte Carlo integration,
//! following SciPy's `stats.qmc` module, with advanced sequences and
//! stratified sampling methods.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::random::digital_net::{digits_to_unit, DigitalNet};
use scirs2_core::random::discrepancy;
use scirs2_core::random::qmc::HaltonGenerator;
use scirs2_core::random::radical_inverse::RadicalInverse;
use scirs2_core::random::{rngs::StdRng, RngExt, SeedableRng};
use scirs2_core::validation::*;

/// Generate Sobol sequence
///
/// The Sobol sequence is a low-discrepancy sequence that fills space more uniformly
/// than random sampling for multi-dimensional integration and optimization.
///
/// # Arguments
/// * `n` - Number of samples to generate
/// * `d` - Dimension of each sample
/// * `scramble` - Whether to apply scrambling for better uniformity
/// * `seed` - Random seed for scrambling (if None, uses system time)
///
/// # Returns
/// * `Array2<f64>` - Matrix of shape (n, d) with samples in [0, 1]^d
#[allow(dead_code)]
pub fn sobol(n: usize, d: usize, scramble: bool, seed: Option<u64>) -> StatsResult<Array2<f64>> {
    check_positive(n, "n")?;
    check_positive(d, "d")?;

    if d > 32 {
        return Err(StatsError::InvalidArgument(
            "Dimension cannot exceed 32 for Sobol sequence".to_string(),
        ));
    }

    let mut sequence = SobolSequence::new(d, scramble, seed)?;
    sequence.generate(n)
}

/// Generate Halton sequence
///
/// The Halton sequence is a deterministic low-discrepancy sequence based on
/// prime number bases, providing good uniformity for moderate dimensions.
///
/// # Arguments
/// * `n` - Number of samples to generate
/// * `d` - Dimension of each sample
/// * `scramble` - Whether to apply scrambling
/// * `seed` - Random seed for scrambling (if None, uses system time)
///
/// # Returns
/// * `Array2<f64>` - Matrix of shape (n, d) with samples in [0, 1]^d
#[allow(dead_code)]
pub fn halton(n: usize, d: usize, scramble: bool, seed: Option<u64>) -> StatsResult<Array2<f64>> {
    check_positive(n, "n")?;
    check_positive(d, "d")?;

    if d > 100 {
        return Err(StatsError::InvalidArgument(
            "Dimension cannot exceed 100 for Halton sequence".to_string(),
        ));
    }

    let mut sequence = HaltonSequence::new(d, scramble, seed)?;
    sequence.generate(n)
}

/// Latin hypercube sampling
///
/// Generates samples that are evenly distributed across each dimension,
/// ensuring good coverage of the sample space.
///
/// # Arguments
/// * `n` - Number of samples to generate
/// * `d` - Dimension of each sample
/// * `seed` - Random seed (if None, uses system time)
///
/// # Returns
/// * `Array2<f64>` - Matrix of shape (n, d) with samples in [0, 1]^d
#[allow(dead_code)]
pub fn latin_hypercube(n: usize, d: usize, seed: Option<u64>) -> StatsResult<Array2<f64>> {
    check_positive(n, "n")?;
    check_positive(d, "d")?;

    let mut rng = seeded_generator(seed);

    let mut samples = Array2::zeros((n, d));

    for dim in 0..d {
        // Create stratified intervals
        let mut intervals: Vec<usize> = (0..n).collect();

        // Shuffle intervals
        for i in (1..n).rev() {
            let j = rng.random_range(0..=i);
            intervals.swap(i, j);
        }

        // Generate samples within each interval
        for (i, &interval) in intervals.iter().enumerate() {
            let u: f64 = rng.random();
            samples[[i, dim]] = (interval as f64 + u) / n as f64;
        }
    }

    Ok(samples)
}

/// Sobol sequence generator
///
/// The points come in the natural order, and the first one of the plain sequence
/// is the origin. Every block of `2^m` points is a digital net; take a power of
/// two as the number of points to make use of it.
pub struct SobolSequence {
    net: DigitalNet,
    current_index: usize,
}

impl SobolSequence {
    /// Create a new Sobol sequence generator
    ///
    /// With `scramble`, the generating matrices are multiplied by random lower
    /// triangular matrices and a random digital shift is added. The scrambled
    /// points are uniformly distributed and form the same kind of net.
    pub fn new(dimension: usize, scramble: bool, seed: Option<u64>) -> StatsResult<Self> {
        if dimension == 0 || dimension > 32 {
            return Err(StatsError::InvalidArgument(
                "Dimension must be between 1 and 32".to_string(),
            ));
        }

        let mut net =
            DigitalNet::sobol(dimension).map_err(|e| StatsError::InvalidArgument(e.to_string()))?;
        if scramble {
            net.scramble(&mut seeded_generator(seed));
        }

        Ok(Self {
            net,
            current_index: 0,
        })
    }

    /// Generate n samples from the Sobol sequence
    pub fn generate(&mut self, n: usize) -> StatsResult<Array2<f64>> {
        let first = self.current_index as u64;
        let samples = Array2::from_shape_fn((n, self.net.dimension()), |(i, d)| {
            digits_to_unit(self.net.digits(first + i as u64, d))
        });
        self.current_index += n;
        Ok(samples)
    }

    /// The same as [`SobolSequence::generate`]
    pub fn generate_simd_ultra(&mut self, n: usize) -> StatsResult<Array2<f64>> {
        self.generate(n)
    }

    /// Get the next point in the sequence
    pub fn next_point(&mut self) -> StatsResult<Array1<f64>> {
        let point = Array1::from_vec(self.net.point(self.current_index as u64));
        self.current_index += 1;
        Ok(point)
    }
}

/// Random generator from the seed, or from the system time without one
fn seeded_generator(seed: Option<u64>) -> StdRng {
    use std::time::{SystemTime, UNIX_EPOCH};
    StdRng::seed_from_u64(seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    }))
}

/// Halton sequence generator
pub struct HaltonSequence {
    current_index: usize,
    digits: RadicalInverse,
}

impl HaltonSequence {
    /// Create a new Halton sequence generator
    ///
    /// With `scramble`, each digit of each coordinate has its own random
    /// permutation. This includes the leading zeros of the index, so that the
    /// scrambled points are uniformly distributed.
    pub fn new(dimension: usize, scramble: bool, seed: Option<u64>) -> StatsResult<Self> {
        if dimension == 0 {
            return Err(StatsError::InvalidArgument(
                "Dimension must be at least 1".to_string(),
            ));
        }

        let bases = HaltonGenerator::generate_primes(dimension);
        let digits = if scramble {
            RadicalInverse::scrambled(bases, &mut seeded_generator(seed))
        } else {
            RadicalInverse::plain(bases)
        };
        Ok(Self {
            current_index: 0,
            digits,
        })
    }

    /// Generate n samples from the Halton sequence
    pub fn generate(&mut self, n: usize) -> StatsResult<Array2<f64>> {
        let first = self.current_index;
        let samples = Array2::from_shape_fn((n, self.digits.dimension()), |(i, d)| {
            self.digits.value((first + i) as u64, d)
        });
        self.current_index += n;
        Ok(samples)
    }

    /// The same as [`HaltonSequence::generate`]
    pub fn generate_halton_simd_ultra(&mut self, n: usize) -> StatsResult<Array2<f64>> {
        self.generate(n)
    }

    /// Get the next point in the sequence
    pub fn next_point(&mut self) -> StatsResult<Array1<f64>> {
        let point = Array1::from_vec(self.digits.point(self.current_index as u64));
        self.current_index += 1;
        Ok(point)
    }
}

/// Star discrepancy of a set of points in the unit cube
///
/// The largest difference, over all boxes `[0, x)`, between the share of the
/// points in the box and its volume. The value is exact as long as about `n^d`
/// steps are fewer than 200 million; for larger sets it is a lower bound from an
/// ascent that starts at 64 points of the set (see
/// [`scirs2_core::random::discrepancy::star_discrepancy`], which also tells which
/// of the two it is).
#[allow(dead_code)]
pub fn star_discrepancy(samples: &ArrayView1<Array1<f64>>) -> StatsResult<f64> {
    if samples.is_empty() {
        return Err(StatsError::InvalidArgument(
            "samples array cannot be empty".to_string(),
        ));
    }

    let d = samples[0].len();
    if let Some(other) = samples.iter().find(|sample| sample.len() != d) {
        return Err(StatsError::DimensionMismatch(format!(
            "samples have {d} and {} coordinates",
            other.len()
        )));
    }
    if samples
        .iter()
        .any(|sample| sample.iter().any(|x| !(0.0..=1.0).contains(x)))
    {
        return Err(StatsError::InvalidArgument(
            "samples must be in the unit cube".to_string(),
        ));
    }
    let points = Array2::from_shape_fn((samples.len(), d), |(i, j)| samples[i][j]);
    Ok(discrepancy::star_discrepancy(&points.view()).0)
}

/// Advanced QMC sequences and stratified sampling
pub mod advanced;
pub mod enhanced_sequences;
pub use advanced::*;
pub use enhanced_sequences::*;
