//! Quasi-Monte Carlo integration
//!
//! This module provides Quasi-Monte Carlo integration methods for numerical integration
//! of multidimensional functions.
//!
//! QMC integration uses low-discrepancy sequences to generate evaluation points,
//! offering better convergence rates than traditional Monte Carlo methods for many
//! integration problems, especially in higher dimensions.
//!
//! The module includes several low-discrepancy sequence generators:
//! - **Sobol sequences**: Well-distributed points with good coverage
//! - **Halton sequences**: Based on van der Corput sequences with different prime bases
//! - **Faure sequences**: Based on the powers of the Pascal matrix in a prime base
//!
//! All of them are randomised by their seed, so that [`qmc_quad`] can estimate the
//! error from independent repetitions.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::random::digital_net::{digits_to_unit, DigitalNet};
use scirs2_core::random::qmc::{digits_in_base, FaureGenerator, HaltonGenerator};
use scirs2_core::random::radical_inverse::RadicalInverse;
use scirs2_core::random::{random, rngs::StdRng, RngExt, SeedableRng};
use std::fmt;

use crate::error::{IntegrateError, IntegrateResult};

/// Result type for QMC integration
#[derive(Clone, Debug)]
pub struct QMCQuadResult<T> {
    /// The estimate of the integral
    pub integral: T,
    /// The error estimate
    pub standard_error: T,
}

impl<T: fmt::Display> fmt::Display for QMCQuadResult<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "QMCQuadResult(integral={}, standard_error={})",
            self.integral, self.standard_error
        )
    }
}

/// Trait for quasi-random number generators
pub trait QRNGEngine: Send + Sync {
    /// Generate n points in d dimensions in the unit hypercube `[0,1]^d`
    fn random(&mut self, n: usize) -> Array2<f64>;

    /// Dimensionality of the generator
    fn dim(&self) -> usize;

    /// Create a new instance from a seed
    fn new_from_seed(&self, seed: u64) -> Box<dyn QRNGEngine>;
}

/// Simple pseudorandom number generator for benchmarking
pub struct RandomGenerator {
    dim: usize,
    rng: StdRng,
}

impl RandomGenerator {
    /// Create a new generator; without a seed, a random one is drawn
    pub fn new(dim: usize, seed: Option<u64>) -> Self {
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(random::<u64>));
        Self {
            dim,
            rng: StdRng::seed_from_u64(rng.random()),
        }
    }
}

impl QRNGEngine for RandomGenerator {
    fn random(&mut self, n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, self.dim), |_| self.rng.random::<f64>())
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn new_from_seed(&self, seed: u64) -> Box<dyn QRNGEngine> {
        Box::new(Self::new(self.dim, Some(seed)))
    }
}

/// Scrambled Sobol sequence generator
///
/// The seed selects a random linear scramble and a random digital shift: each
/// point is uniformly distributed, sequences with different seeds are
/// independent, and every block of `2^m` points is a digital net. Take a power of
/// two as the number of points.
pub struct Sobol {
    dim: usize,
    net: DigitalNet,
    curr_index: u64,
}

impl Sobol {
    /// Create a new generator; without a seed, a random one is drawn
    ///
    /// # Panics
    ///
    /// If `dim` is larger than 21,201.
    pub fn new(dim: usize, seed: Option<u64>) -> Self {
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(random::<u64>));
        // The empty net has no points to compute.
        let mut net = if dim == 0 {
            DigitalNet::from_columns(Vec::new())
        } else {
            match DigitalNet::sobol(dim) {
                Ok(net) => net,
                Err(error) => panic!("{error}"),
            }
        };
        net.scramble(&mut rng);
        Self {
            dim,
            net,
            curr_index: 0,
        }
    }
}

impl QRNGEngine for Sobol {
    fn random(&mut self, n: usize) -> Array2<f64> {
        let first = self.curr_index;
        self.curr_index += n as u64;
        Array2::from_shape_fn((n, self.dim), |(i, d)| {
            digits_to_unit(self.net.digits(first + i as u64, d))
        })
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn new_from_seed(&self, seed: u64) -> Box<dyn QRNGEngine> {
        Box::new(Self::new(self.dim, Some(seed)))
    }
}

/// Scrambled Halton sequence generator
///
/// The seed selects one random permutation for each digit of each coordinate:
/// each point is uniformly distributed, and sequences with different seeds are
/// independent. The bases are the first `dim` primes.
pub struct Halton {
    dim: usize,
    digits: RadicalInverse,
    curr_index: u64,
}

impl Halton {
    /// Create a new generator; without a seed, a random one is drawn
    pub fn new(dim: usize, seed: Option<u64>) -> Self {
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(random::<u64>));
        let bases = HaltonGenerator::generate_primes(dim);
        Self {
            dim,
            digits: RadicalInverse::scrambled(bases, &mut rng),
            curr_index: 0,
        }
    }
}

impl QRNGEngine for Halton {
    fn random(&mut self, n: usize) -> Array2<f64> {
        let first = self.curr_index;
        self.curr_index += n as u64;
        Array2::from_shape_fn((n, self.dim), |(i, d)| {
            self.digits.value(first + i as u64, d)
        })
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn new_from_seed(&self, seed: u64) -> Box<dyn QRNGEngine> {
        Box::new(Self::new(self.dim, Some(seed)))
    }
}

/// Faure sequence generator with a random digital shift
///
/// The base is the smallest prime that is not less than `dim`. The seed selects
/// the shift: each point is uniformly distributed, and every block of `base^m`
/// points is a net.
pub struct Faure {
    dim: usize,
    sequence: Option<FaureGenerator>,
    shift: Vec<Vec<u32>>,
    curr_index: u64,
}

impl Faure {
    /// Create a new generator; without a seed, a random one is drawn
    pub fn new(dim: usize, seed: Option<u64>) -> Self {
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(random::<u64>));
        // Only the dimension 0 has no Faure sequence.
        let sequence = FaureGenerator::dimension(dim).ok();
        let base = sequence.as_ref().map_or(2, FaureGenerator::base);
        let digits = (53.0 / f64::from(base).log2()).ceil() as usize;
        let shift = (0..dim)
            .map(|_| (0..digits).map(|_| rng.random_range(0..base)).collect())
            .collect();
        Self {
            dim,
            sequence,
            shift,
            curr_index: 0,
        }
    }
}

impl QRNGEngine for Faure {
    fn random(&mut self, n: usize) -> Array2<f64> {
        let mut result = Array2::zeros((n, self.dim));
        let Some(sequence) = &self.sequence else {
            return result;
        };
        let base = sequence.base();
        for mut row in result.rows_mut() {
            let digits = sequence.digits_at(self.curr_index);
            self.curr_index += 1;
            for ((value, mut digits), shift) in row.iter_mut().zip(digits).zip(&self.shift) {
                digits.resize(digits.len().max(shift.len()), 0);
                for (digit, add) in digits.iter_mut().zip(shift) {
                    *digit = (*digit + add) % base;
                }
                *value = digits_in_base(&digits, base);
            }
        }
        result
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn new_from_seed(&self, seed: u64) -> Box<dyn QRNGEngine> {
        Box::new(Self::new(self.dim, Some(seed)))
    }
}

/// Scale samples from unit hypercube to the integration range [a, b]
#[allow(dead_code)]
pub fn scale<T: Float + FromPrimitive>(
    sample: &Array2<T>,
    a: &Array1<T>,
    b: &Array1<T>,
) -> Array2<T> {
    let mut scaled = Array2::<T>::zeros(sample.raw_dim());
    let dim = sample.shape()[1];

    for i in 0..sample.shape()[0] {
        for j in 0..dim {
            scaled[[i, j]] = a[j] + (b[j] - a[j]) * sample[[i, j]];
        }
    }

    scaled
}

/// Compute an integral in N dimensions using Quasi-Monte Carlo quadrature.
///
/// # Parameters
///
/// * `func` - Function to integrate that takes a point in n-dimensional space and
///   returns a scalar value.
/// * `a` - Lower integration bounds, array of length equal to number of dimensions.
/// * `b` - Upper integration bounds, array of length equal to number of dimensions.
/// * `n_estimates` - Number of statistically independent samples to use (default: 8).
/// * `n_points` - Number of QMC points per sample (default: 1024).
/// * `qrng` - QRNGEngine to use for sampling points. If None, a Halton sequence is used.
/// * `log` - If true, treat func as returning the log of the integrand and return log
///   of the result and of the standard error. The limits must then not be reversed.
///
/// # Returns
///
/// * `QMCQuadResult` containing the integral estimate and standard error.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, ArrayView1};
/// use scirs2_integrate::qmc::{qmc_quad, Halton};
///
/// let f = |x: ArrayView1<f64>| x[0].powi(2) * x[1].exp();
/// let a = Array1::from_vec(vec![0.0, 0.0]);
/// let b = Array1::from_vec(vec![1.0, 1.0]);
///
/// let qrng = Halton::new(2, Some(42));
/// let result = qmc_quad(f, &a, &b, None, None, Some(Box::new(qrng)), false).expect("Operation failed");
/// println!("Integral: {}, Error: {}", result.integral, result.standard_error);
/// ```
#[allow(dead_code)]
pub fn qmc_quad<F>(
    func: F,
    a: &Array1<f64>,
    b: &Array1<f64>,
    n_estimates: Option<usize>,
    n_points: Option<usize>,
    qrng: Option<Box<dyn QRNGEngine>>,
    log: bool,
) -> IntegrateResult<QMCQuadResult<f64>>
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    let n_estimates = n_estimates.unwrap_or(8);
    let n_points = n_points.unwrap_or(1024);

    // Input validation
    if a.len() != b.len() {
        return Err(IntegrateError::ValueError(
            "Dimension mismatch: 'a' and 'b' must have the same length".to_string(),
        ));
    }

    let dim = a.len();

    // Initialize QRNG if not provided
    let mut qrng = qrng.unwrap_or_else(|| Box::new(Halton::new(dim, None)));

    if qrng.dim() != dim {
        return Err(IntegrateError::ValueError(format!(
            "QRNG dimension ({}) does not match integration dimension ({})",
            qrng.dim(),
            dim
        )));
    }

    // Check if a = b for any dimension, return 0 if so
    for i in 0..dim {
        if a[i] == b[i] {
            return Ok(QMCQuadResult {
                integral: if log { f64::NEG_INFINITY } else { 0.0 },
                standard_error: if log { f64::NEG_INFINITY } else { 0.0 },
            });
        }
    }

    // Swap limits if a > b and record the sign change
    let mut a_mod = a.clone();
    let mut b_mod = b.clone();
    let mut sign = 1.0;

    for i in 0..dim {
        if a[i] > b[i] {
            a_mod[i] = b[i];
            b_mod[i] = a[i];
            sign *= -1.0;
        }
    }

    if log && sign < 0.0 {
        return Err(IntegrateError::ValueError(
            "the limits are reversed in an odd number of coordinates: the integral is negative \
             and has no logarithm"
                .to_string(),
        ));
    }

    // Volume of the hypercube
    let volume = (0..dim).map(|i| b_mod[i] - a_mod[i]).product::<f64>();

    // Independent estimates, each with a new scrambling
    let mut estimates = Vec::with_capacity(n_estimates);
    for i in 0..n_estimates {
        estimates.push(single_estimate(
            &func, &a_mod, &b_mod, n_points, &mut *qrng, log, volume,
        ));
        qrng = qrng.new_from_seed(i as u64 + 1);
    }

    compute_qmc_result(estimates, log, sign)
}

/// Parallel Quasi-Monte Carlo integration with workers parameter
///
/// This function provides the same functionality as `qmc_quad` but with
/// explicit control over the number of worker threads for parallel evaluation.
///
/// # Arguments
///
/// * `func` - The function to integrate
/// * `a` - Lower bounds of integration for each dimension
/// * `b` - Upper bounds of integration for each dimension
/// * `n_estimates` - Number of independent estimates to compute (default: 8)
/// * `n_points` - Number of sample points per estimate (default: 1024)
/// * `qrng` - QRNGEngine to use for sampling points. If None, a Halton sequence is used.
/// * `log` - If true, treat func as returning the log of the integrand and return log
///   of the result and of the standard error. The limits must then not be reversed.
/// * `workers` - Number of worker threads to use. If None, uses all available cores.
///
/// # Returns
///
/// * `QMCQuadResult` containing the integral estimate and standard error.
///
/// # Examples
///
/// ```
/// use scirs2_integrate::qmc::{qmc_quad_parallel, Halton};
/// use scirs2_core::ndarray::{Array1, ArrayView1};
///
/// let f = |x: ArrayView1<f64>| x[0].powi(2) * x[1].exp();
/// let a = Array1::from_vec(vec![0.0, 0.0]);
/// let b = Array1::from_vec(vec![1.0, 1.0]);
///
/// let qrng = Halton::new(2, Some(42));
/// let result = qmc_quad_parallel(
///     f, &a, &b, None, None, Some(Box::new(qrng)), false, Some(4)
/// ).expect("Operation failed");
/// println!("Integral: {}, Error: {}", result.integral, result.standard_error);
/// ```
#[allow(dead_code)]
pub fn qmc_quad_parallel<F>(
    func: F,
    a: &Array1<f64>,
    b: &Array1<f64>,
    n_estimates: Option<usize>,
    n_points: Option<usize>,
    qrng: Option<Box<dyn QRNGEngine>>,
    log: bool,
    workers: Option<usize>,
) -> IntegrateResult<QMCQuadResult<f64>>
where
    F: Fn(ArrayView1<f64>) -> f64 + Send + Sync,
{
    let n_estimates = n_estimates.unwrap_or(8);
    let n_points = n_points.unwrap_or(1024);

    // Input validation
    if a.len() != b.len() {
        return Err(IntegrateError::ValueError(
            "Dimension mismatch: 'a' and 'b' must have the same length".to_string(),
        ));
    }

    let dim = a.len();

    // Initialize QRNG if not provided
    let qrng = qrng.unwrap_or_else(|| Box::new(Halton::new(dim, None)));

    if qrng.dim() != dim {
        return Err(IntegrateError::ValueError(format!(
            "QRNG dimension ({}) does not match integration dimension ({})",
            qrng.dim(),
            dim
        )));
    }

    // Check if a = b for any dimension, return 0 if so
    for i in 0..dim {
        if a[i] == b[i] {
            return Ok(QMCQuadResult {
                integral: if log { f64::NEG_INFINITY } else { 0.0 },
                standard_error: if log { f64::NEG_INFINITY } else { 0.0 },
            });
        }
    }

    // Swap limits if a > b and record the sign change
    let mut a_mod = a.clone();
    let mut b_mod = b.clone();
    let mut sign = 1.0;

    for i in 0..dim {
        if a[i] > b[i] {
            a_mod[i] = b[i];
            b_mod[i] = a[i];
            sign *= -1.0;
        }
    }

    if log && sign < 0.0 {
        return Err(IntegrateError::ValueError(
            "the limits are reversed in an odd number of coordinates: the integral is negative \
             and has no logarithm"
                .to_string(),
        ));
    }

    // Calculate domain volume
    let mut volume = 1.0;
    for i in 0..dim {
        volume *= b_mod[i] - a_mod[i];
    }

    // Configure parallel execution based on workers parameter
    #[cfg(feature = "parallel")]
    {
        if let Some(num_workers) = workers {
            // Set thread pool size
            use scirs2_core::parallel_ops::ThreadPoolBuilder;
            let pool = ThreadPoolBuilder::new()
                .num_threads(num_workers)
                .build()
                .map_err(|_| {
                    IntegrateError::ValueError("Failed to create thread pool".to_string())
                })?;

            pool.install(|| {
                parallel_qmc_integration_impl(
                    func,
                    &a_mod,
                    &b_mod,
                    n_estimates,
                    n_points,
                    &*qrng,
                    log,
                    volume,
                    sign,
                )
            })
        } else {
            // Use default parallel execution
            parallel_qmc_integration_impl(
                func,
                &a_mod,
                &b_mod,
                n_estimates,
                n_points,
                &*qrng,
                log,
                volume,
                sign,
            )
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        // If parallel feature is not enabled, fall back to sequential execution
        let _ = workers; // Silence unused variable warning
        sequential_qmc_integration(
            func,
            &a_mod,
            &b_mod,
            n_estimates,
            n_points,
            qrng,
            log,
            volume,
            sign,
        )
    }
}

#[cfg(feature = "parallel")]
#[allow(dead_code)]
fn parallel_qmc_integration_impl<F>(
    func: F,
    a: &Array1<f64>,
    b: &Array1<f64>,
    n_estimates: usize,
    n_points: usize,
    qrng: &dyn QRNGEngine,
    log: bool,
    volume: f64,
    sign: f64,
) -> IntegrateResult<QMCQuadResult<f64>>
where
    F: Fn(ArrayView1<f64>) -> f64 + Send + Sync,
{
    use scirs2_core::parallel_ops::*;

    // Generate _estimates in parallel
    let _estimates: Vec<f64> = (0..n_estimates)
        .into_par_iter()
        .map(|_| {
            // Each thread gets its own QRNG instance with different seed
            let mut local_qrng = qrng.new_from_seed(scirs2_core::random::random());
            single_estimate(&func, a, b, n_points, &mut *local_qrng, log, volume)
        })
        .collect();

    compute_qmc_result(_estimates, log, sign)
}

#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
fn sequential_qmc_integration<F>(
    func: F,
    a: &Array1<f64>,
    b: &Array1<f64>,
    n_estimates: usize,
    n_points: usize,
    mut qrng: Box<dyn QRNGEngine>,
    log: bool,
    volume: f64,
    sign: f64,
) -> IntegrateResult<QMCQuadResult<f64>>
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    let mut estimates = Vec::with_capacity(n_estimates);
    for _ in 0..n_estimates {
        estimates.push(single_estimate(
            &func, a, b, n_points, &mut *qrng, log, volume,
        ));
        qrng = qrng.new_from_seed(random::<u64>());
    }

    compute_qmc_result(estimates, log, sign)
}

/// Estimate of the integral (or of its logarithm) from one block of points
fn single_estimate<F>(
    func: &F,
    a: &Array1<f64>,
    b: &Array1<f64>,
    n_points: usize,
    qrng: &mut dyn QRNGEngine,
    log: bool,
    volume: f64,
) -> f64
where
    F: Fn(ArrayView1<f64>) -> f64,
{
    let points = scale(&qrng.random(n_points), a, b);
    let values: Vec<f64> = points.rows().into_iter().map(func).collect();
    let n = n_points as f64;
    if !log {
        return values.iter().sum::<f64>() / n * volume;
    }
    let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if largest == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = values.iter().map(|value| (value - largest).exp()).sum();
    largest + (sum / n).ln() + volume.ln()
}

#[allow(dead_code)]
fn compute_qmc_result(
    estimates: Vec<f64>,
    log: bool,
    sign: f64,
) -> IntegrateResult<QMCQuadResult<f64>> {
    if estimates.is_empty() {
        return Err(IntegrateError::ValueError(
            "at least one estimate is necessary".to_string(),
        ));
    }
    // In the logarithmic case the estimates are taken relative to the largest
    // one, so that no exponential is too large or too small.
    let largest = estimates.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if log && largest == f64::NEG_INFINITY {
        return Ok(QMCQuadResult {
            integral: f64::NEG_INFINITY,
            standard_error: f64::NEG_INFINITY,
        });
    }
    let values: Vec<f64> = if log {
        estimates.iter().map(|x| (x - largest).exp()).collect()
    } else {
        estimates
    };
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let error = if values.len() > 1 {
        let squares: f64 = values.iter().map(|x| (x - mean).powi(2)).sum();
        (squares / (n - 1.0) / n).sqrt()
    } else {
        0.0
    };
    Ok(if log {
        QMCQuadResult {
            integral: largest + mean.ln(),
            standard_error: largest + error.ln(),
        }
    } else {
        QMCQuadResult {
            integral: sign * mean,
            standard_error: error,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{qmc_quad, qmc_quad_parallel, Faure};
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{s, Array1, ArrayView1};

    #[test]
    fn test_qmc_integral_1d() {
        // Test integral of x^2 from 0 to 1 (should be 1/3)
        let f = |x: ArrayView1<f64>| x[0].powi(2);
        let a = Array1::from_vec(vec![0.0]);
        let b = Array1::from_vec(vec![1.0]);

        let result =
            qmc_quad(f, &a, &b, Some(8), Some(1000), None, false).expect("Operation failed");

        assert_abs_diff_eq!(result.integral, 1.0 / 3.0, epsilon = 0.01);
    }

    #[test]
    fn test_qmc_integral_2d() {
        // Test integral of x*y from 0 to 1, 0 to 1 (should be 1/4)
        let f = |x: ArrayView1<f64>| x[0] * x[1];
        let a = Array1::from_vec(vec![0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 1.0]);

        let result =
            qmc_quad(f, &a, &b, Some(8), Some(1000), None, false).expect("Operation failed");

        assert_abs_diff_eq!(result.integral, 0.25, epsilon = 0.01);
    }

    #[test]
    fn test_infinite_limits() {
        // Test integral of e^(-x^2) from -∞ to ∞ (should be sqrt(π) ≈ 1.77)
        let f = |x: ArrayView1<f64>| (-x[0].powi(2)).exp();
        let a = Array1::from_vec(vec![-5.0]); // approximating infinity with a large value
        let b = Array1::from_vec(vec![5.0]);

        let result =
            qmc_quad(f, &a, &b, Some(8), Some(1000), None, false).expect("Operation failed");

        assert_abs_diff_eq!(result.integral, std::f64::consts::PI.sqrt(), epsilon = 0.05);
    }

    #[test]
    fn test_faure_sequence() {
        // Test basic Faure sequence properties
        let mut faure = Faure::new(2, Some(42));

        // Generate some points
        let points = faure.random(10);

        // Check dimensions
        assert_eq!(points.shape()[0], 10);
        assert_eq!(points.shape()[1], 2);

        // Check that all points are in [0, 1)
        for i in 0..10 {
            for j in 0..2 {
                assert!(points[[i, j]] >= 0.0 && points[[i, j]] < 1.0);
            }
        }

        // Test reproducibility with same seed
        let mut faure2 = Faure::new(2, Some(42));
        let points2 = faure2.random(5);
        let points_first_5 = points.slice(s![0..5, ..]);

        for i in 0..5 {
            for j in 0..2 {
                assert_abs_diff_eq!(points_first_5[[i, j]], points2[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_faure_integration() {
        // Test integral using Faure sequence
        let f = |x: ArrayView1<f64>| x[0] * x[1];
        let a = Array1::from_vec(vec![0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 1.0]);

        let faure = Faure::new(2, Some(42));
        let result = qmc_quad(f, &a, &b, Some(8), Some(1000), Some(Box::new(faure)), false)
            .expect("Operation failed");

        // Expected result is 1/4 = 0.25
        assert_abs_diff_eq!(result.integral, 0.25, epsilon = 1e-3);
    }

    #[test]
    fn test_qmc_quad_parallel_workers() {
        // Test QMC integration with workers parameter
        let f = |x: ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let a = Array1::from_vec(vec![0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 1.0]);

        // Test with 2 workers
        let result = qmc_quad_parallel(f, &a, &b, Some(8), Some(1000), None, false, Some(2))
            .expect("Operation failed");

        // Expected integral of x^2 + y^2 over [0,1]×[0,1] is 2/3
        assert_abs_diff_eq!(result.integral, 2.0 / 3.0, epsilon = 0.1);
        assert!(result.standard_error >= 0.0);
    }
}
