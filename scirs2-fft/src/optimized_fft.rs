//! FFT with statistics about the running time
//!
//! [`OptimizedFFT`] calls the FFT of this crate, and records the time of every
//! transform. The optimization level is a label in the metrics; the values do not
//! depend on it.

use crate::error::{FFTError, FFTResult};
use crate::fft::{fft, ifft};
use scirs2_core::ndarray::{Array, ArrayBase, Data};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// FFT optimization level
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptimizationLevel {
    /// Default optimization (similar to rustfft)
    Default,
    /// Maximum runtime performance
    Maximum,
    /// Performance-focused optimizations
    Performance,
    /// Size-specific optimizations
    SizeSpecific,
    /// SIMD-optimized
    Simd,
    /// Cache-efficient
    CacheEfficient,
    /// Basic optimizations (good starting point)
    Basic,
    /// Balanced optimizations (good for most cases)
    Balanced,
    /// Auto-select optimizations based on input size and hardware
    Auto,
    /// TLB-optimized SIMD with memory access pattern optimization
    TlbOptimized,
    /// Ultra-optimized SIMD with cache-line awareness and TLB optimization
    UltraOptimized,
}

/// Performance metrics collected during FFT computations
#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    /// Kind of algorithm for the size and the optimization level
    pub algorithm: String,

    /// Input size
    pub size: usize,

    /// Time taken for computation
    pub duration: Duration,

    /// Estimated MFlops
    pub mflops: f64,

    /// Optimization level used
    pub optimization_level: OptimizationLevel,
}

/// Configuration for optimized FFT
#[derive(Debug, Clone)]
pub struct OptimizedConfig {
    /// Optimization level
    pub optimization_level: OptimizationLevel,
    /// Number of threads to use
    pub threads: Option<usize>,
    /// Whether to use SIMD operations
    pub use_simd: bool,
    /// Whether to use vectorized complex arithmetic
    pub vectorized: bool,
    /// Whether to collect performance metrics
    pub collect_metrics: bool,
    /// Largest size of a transform; larger ones return an error. No limit by default.
    pub max_fft_size: usize,
    /// Whether to enable in-place computation where possible
    pub enable_inplace: bool,
    /// Whether to use multithreading
    pub enable_multithreading: bool,
    /// Cache line size in bytes
    pub cache_line_size: usize,
    /// L1 cache size in bytes
    pub l1_cache_size: usize,
    /// L2 cache size in bytes
    pub l2_cache_size: usize,
}

impl Default for OptimizedConfig {
    fn default() -> Self {
        Self {
            optimization_level: OptimizationLevel::Default,
            threads: None,
            use_simd: true,
            vectorized: true,
            collect_metrics: false,
            max_fft_size: usize::MAX,
            enable_inplace: true,
            enable_multithreading: true,
            cache_line_size: 64,       // Common cache line size
            l1_cache_size: 32 * 1024,  // 32KB L1 cache
            l2_cache_size: 256 * 1024, // 256KB L2 cache
        }
    }
}

/// Optimized FFT implementation with OxiFFT-level performance
pub struct OptimizedFFT {
    /// Configuration
    config: OptimizedConfig,
    /// Performance statistics
    stats: PerformanceStats,
    /// Whether to collect performance statistics
    collect_stats: bool,
    /// Performance metrics database
    metrics: Arc<Mutex<HashMap<(usize, OptimizationLevel), PerformanceMetrics>>>,
}

/// Performance statistics for FFT operations
#[derive(Debug, Default, Clone)]
pub struct PerformanceStats {
    /// Number of FFT operations performed
    pub operation_count: usize,
    /// Total execution time in nanoseconds
    pub total_time_ns: u64,
    /// Maximum execution time in nanoseconds
    pub max_time_ns: u64,
    /// Minimum execution time in nanoseconds
    pub min_time_ns: u64,
    /// Total FLOPS (floating point operations)
    pub total_flops: u64,
}

impl PerformanceStats {
    /// Get the average execution time in nanoseconds
    pub fn avg_time_ns(&self) -> u64 {
        if self.operation_count == 0 {
            0
        } else {
            self.total_time_ns / self.operation_count as u64
        }
    }

    /// Get the average FLOPS
    pub fn avg_flops(&self) -> f64 {
        if self.total_time_ns == 0 {
            0.0
        } else {
            self.total_flops as f64 / (self.total_time_ns as f64 / 1_000_000_000.0)
        }
    }

    /// Reset statistics
    pub fn reset(&mut self) {
        *self = PerformanceStats::default();
    }
}

impl OptimizedFFT {
    /// Create a new optimized FFT instance
    pub fn new(config: OptimizedConfig) -> Self {
        Self {
            config,
            stats: PerformanceStats::default(),
            collect_stats: false,
            metrics: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Enable or disable performance statistics collection
    pub fn set_collect_stats(&mut self, enable: bool) {
        self.collect_stats = enable;
    }

    /// Get performance statistics
    pub fn get_stats(&self) -> &PerformanceStats {
        &self.stats
    }

    /// Reset performance statistics
    pub fn reset_stats(&mut self) {
        self.stats.reset();
    }

    /// Get performance metrics for a specific size and optimization level
    pub fn get_metrics(&self, size: usize, level: OptimizationLevel) -> Option<PerformanceMetrics> {
        if let Ok(db) = self.metrics.lock() {
            db.get(&(size, level)).cloned()
        } else {
            None
        }
    }

    /// Get all collected performance metrics
    pub fn get_all_metrics(&self) -> Vec<PerformanceMetrics> {
        if let Ok(db) = self.metrics.lock() {
            db.values().cloned().collect()
        } else {
            Vec::new()
        }
    }

    /// Compute the FFT of `n` values, after cutting or padding the input with zeros
    ///
    /// The length of the input is the default for `n`.
    ///
    /// # Errors
    ///
    /// Returns an error if the size is zero or larger than `max_fft_size`.
    pub fn fft<T>(&mut self, input: &[T], n: Option<usize>) -> FFTResult<Vec<Complex64>>
    where
        T: NumCast + Copy + Debug,
    {
        let size = self.checked_size(input.len(), n)?;
        let mut data = input
            .iter()
            .take(size)
            .map(|&val| {
                NumCast::from(val)
                    .map(|v| Complex64::new(v, 0.0))
                    .ok_or_else(|| {
                        FFTError::ValueError(format!("Could not convert {val:?} to f64"))
                    })
            })
            .collect::<FFTResult<Vec<_>>>()?;
        data.resize(size, Complex64::new(0.0, 0.0));
        self.measured(&data, |data| fft(data, None))
    }

    /// Compute the inverse FFT, with the same meaning of `n` as in [`Self::fft`]
    ///
    /// # Errors
    ///
    /// Returns an error if the size is zero or larger than `max_fft_size`.
    pub fn ifft(&mut self, input: &[Complex64], n: Option<usize>) -> FFTResult<Vec<Complex64>> {
        let size = self.checked_size(input.len(), n)?;
        let mut data: Vec<Complex64> = input.iter().take(size).copied().collect();
        data.resize(size, Complex64::new(0.0, 0.0));
        self.measured(&data, |data| ifft(data, None))
    }

    fn checked_size(&self, len: usize, n: Option<usize>) -> FFTResult<usize> {
        let size = n.unwrap_or(len);
        if size == 0 {
            return Err(FFTError::ValueError("The size must not be 0".to_string()));
        }
        if size > self.config.max_fft_size {
            return Err(FFTError::ValueError(format!(
                "The size {size} is larger than max_fft_size = {}",
                self.config.max_fft_size
            )));
        }
        Ok(size)
    }

    /// Run a transform and record its time
    fn measured(
        &mut self,
        data: &[Complex64],
        transform: impl Fn(&[Complex64]) -> FFTResult<Vec<Complex64>>,
    ) -> FFTResult<Vec<Complex64>> {
        let size = data.len();
        let start = Instant::now();
        let result = transform(data)?;
        let duration = start.elapsed();
        let operations = operation_count(size);

        if self.collect_stats {
            let elapsed_ns = duration.as_nanos() as u64;
            self.stats.min_time_ns = if self.stats.operation_count == 0 {
                elapsed_ns
            } else {
                self.stats.min_time_ns.min(elapsed_ns)
            };
            self.stats.operation_count += 1;
            self.stats.total_time_ns += elapsed_ns;
            self.stats.max_time_ns = self.stats.max_time_ns.max(elapsed_ns);
            self.stats.total_flops += operations as u64;
        }
        if self.config.collect_metrics {
            let metrics = self.metrics_for(size, duration);
            if let Ok(mut db) = self.metrics.lock() {
                db.insert((size, self.config.optimization_level), metrics);
            }
        }
        Ok(result)
    }

    fn metrics_for(&self, size: usize, duration: Duration) -> PerformanceMetrics {
        PerformanceMetrics {
            algorithm: self.select_algorithm(size),
            size,
            duration,
            mflops: operation_count(size) / duration.as_secs_f64() / 1e6,
            optimization_level: self.config.optimization_level,
        }
    }

    /// Select the best algorithm based on input size and optimization level
    fn select_algorithm(&self, size: usize) -> String {
        match self.config.optimization_level {
            OptimizationLevel::Default | OptimizationLevel::Basic => {
                // For basic level, use simpler algorithms
                if size.is_power_of_two() {
                    "radix2".to_string()
                } else {
                    "default".to_string()
                }
            }
            OptimizationLevel::Balanced => {
                // For balanced level, choose a reasonable algorithm
                if size.is_power_of_two() {
                    "radix2".to_string()
                } else if size <= 1024 {
                    "bluestein".to_string()
                } else {
                    "default".to_string()
                }
            }
            OptimizationLevel::Maximum | OptimizationLevel::Performance => {
                // For performance level, use more sophisticated algorithms
                if size.is_power_of_two() {
                    "radix2".to_string()
                } else if size % 2 != 0 && size % 3 != 0 && size % 5 != 0 {
                    "bluestein".to_string()
                } else {
                    "prime_factor".to_string()
                }
            }
            OptimizationLevel::Auto => {
                // For auto level, try to determine the best algorithm
                // This would normally check CPU features and more sophisticated factors

                // Simplified version for demonstration
                if size.is_power_of_two() {
                    "radix2".to_string()
                } else if size <= 1024 {
                    "bluestein".to_string()
                } else if size % 2 == 0 || size % 3 == 0 || size % 5 == 0 {
                    "prime_factor".to_string()
                } else {
                    "bluestein".to_string()
                }
            }
            OptimizationLevel::SizeSpecific => {
                // Size-specific algorithms
                if size.is_power_of_two() {
                    "radix2".to_string()
                } else if size <= 16 {
                    "small_size".to_string()
                } else {
                    "default".to_string()
                }
            }
            OptimizationLevel::Simd => {
                // SIMD-optimized algorithms
                "simd".to_string()
            }
            OptimizationLevel::CacheEfficient => {
                // Cache-efficient algorithms
                "cache_efficient".to_string()
            }
            OptimizationLevel::TlbOptimized => {
                // TLB-optimized SIMD algorithms
                if size.is_power_of_two() {
                    "radix2_tlb".to_string()
                } else {
                    "default".to_string()
                }
            }
            OptimizationLevel::UltraOptimized => {
                // Ultra-optimized SIMD with cache-line awareness
                if size.is_power_of_two() {
                    "radix2_ultra".to_string()
                } else {
                    "default".to_string()
                }
            }
        }
    }

    /// Benchmark different FFT sizes to find optimal algorithms
    pub fn benchmark_sizes(
        &mut self,
        min_size: usize,
        max_size: usize,
        step: usize,
    ) -> FFTResult<HashMap<usize, PerformanceMetrics>> {
        if min_size == 0 || step == 0 {
            return Err(FFTError::ValueError(
                "min_size and step must not be 0".to_string(),
            ));
        }
        let mut results = HashMap::new();

        // Enable metrics collection during benchmark
        let original_collect = self.config.collect_metrics;
        self.config.collect_metrics = true;

        // Ensure we don't exceed the maximum _size limit
        let actual_max = max_size.min(self.config.max_fft_size);

        for size in (min_size..=actual_max).step_by(step) {
            // Generate test data
            let data: Vec<f64> = (0..size).map(|i| (i as f64).sin()).collect();

            let data: Vec<Complex64> = data.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            let start = Instant::now();
            let _ = self.measured(&data, |data| fft(data, None))?;
            let metrics = self.metrics_for(size, start.elapsed());

            results.insert(size, metrics);
        }

        // Restore original metrics collection setting
        self.config.collect_metrics = original_collect;

        Ok(results)
    }

    /// Perform 2D FFT with optimizations
    pub fn fft2<S>(
        &mut self,
        input: &ArrayBase<S, scirs2_core::ndarray::Ix2>,
    ) -> FFTResult<Array<Complex64, scirs2_core::ndarray::Ix2>>
    where
        S: Data,
        S::Elem: NumCast + Copy + Debug,
    {
        let (rows, cols) = input.dim();
        self.checked_size(rows, None)?;
        self.checked_size(cols, None)?;
        let mut output = Array::zeros((rows, cols));
        for (i, row) in input.rows().into_iter().enumerate() {
            let transformed = self.fft(&row.to_vec(), None)?;
            output.row_mut(i).assign(&Array::from_vec(transformed));
        }
        for mut column in output.columns_mut() {
            let transformed = self.measured(&column.to_vec(), |data| fft(data, None))?;
            column.assign(&Array::from_vec(transformed));
        }
        Ok(output)
    }

    /// Suggest the optimal FFT size near the requested size
    pub fn suggest_optimal_size(&self, requestedsize: usize) -> usize {
        // Find the next power of two
        let next_pow2 = requestedsize.next_power_of_two();

        // For optimal FFT performance, powers of 2 are generally best
        // But for this simplified implementation, we'll also consider other factors

        // If requested _size is already a power of 2, use it
        if requestedsize.is_power_of_two() {
            return requestedsize;
        }

        // If we're close to a power of 2, use that
        if next_pow2 < requestedsize * 2 {
            return next_pow2;
        }

        // Otherwise, try to find a _size with small prime factors
        let mut best_size = requestedsize;
        let mut best_score = usize::MAX;

        // Check sizes in the range [requested_size, next_pow2]
        for size in requestedsize..=next_pow2 {
            // Compute a "complexity score" based on prime factorization
            let score = self.complexity_score(size);

            if score < best_score {
                best_score = score;
                best_size = size;
            }
        }

        best_size
    }

    /// Compute a "complexity score" for FFT of a given size
    /// Lower scores are better for FFT performance
    fn complexity_score(&self, n: usize) -> usize {
        if n.is_power_of_two() {
            // Powers of 2 are best
            return 0;
        }

        // Simple prime factorization for scoring
        let mut factors = 0;
        let mut remaining = n;
        let mut i = 2;

        while i * i <= remaining {
            while remaining % i == 0 {
                factors += 1;
                remaining /= i;
            }
            i += 1;
        }

        if remaining > 1 {
            factors += 1;
        }

        // Compute score: higher factors count means more complex FFT
        factors * 100 + n.count_ones() as usize * 10
    }
}

/// Usual estimate for the floating point operations of a complex FFT
fn operation_count(size: usize) -> f64 {
    5.0 * size as f64 * (size as f64).log2()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_optimized_fft_simple() {
        let config = OptimizedConfig::default();
        let mut fft = OptimizedFFT::new(config);

        // Simple test case: [1, 0, 0, 0] -> [1, 1, 1, 1]
        let input = vec![1.0, 0.0, 0.0, 0.0];
        let output = fft.fft(&input, None).expect("Operation failed");

        assert_eq!(output.len(), 4);
        for val in &output {
            assert_relative_eq!(val.re, 1.0, epsilon = 1e-10);
            assert_relative_eq!(val.im, 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_stats_collection() {
        let config = OptimizedConfig::default();
        let mut fft = OptimizedFFT::new(config);
        fft.set_collect_stats(true);

        // Run a few FFTs
        let input = vec![1.0, 2.0, 3.0, 4.0];
        for _ in 0..5 {
            let _ = fft.fft(&input, None).expect("Operation failed");
        }

        let stats = fft.get_stats();
        assert_eq!(stats.operation_count, 5);
        assert!(stats.total_time_ns > 0);
        assert!(stats.avg_time_ns() > 0);
    }

    #[test]
    fn test_suggest_optimal_size() {
        let config = OptimizedConfig::default();
        let fft = OptimizedFFT::new(config);

        // Powers of 2 should remain unchanged
        assert_eq!(fft.suggest_optimal_size(64), 64);

        // Other sizes should be optimized
        let size_100 = fft.suggest_optimal_size(100);
        assert!(size_100 >= 100); // Should be at least the requested size
    }

    #[test]
    fn test_different_optimization_levels() {
        let input = vec![1.0, 2.0, 3.0, 4.0];

        let levels = [
            OptimizationLevel::Default,
            OptimizationLevel::Maximum,
            OptimizationLevel::SizeSpecific,
            OptimizationLevel::Simd,
            OptimizationLevel::CacheEfficient,
            OptimizationLevel::Basic,
            OptimizationLevel::Balanced,
            OptimizationLevel::Auto,
        ];

        for level in &levels {
            let config = OptimizedConfig {
                optimization_level: *level,
                ..OptimizedConfig::default()
            };

            let mut fft = OptimizedFFT::new(config);
            let result = fft.fft(&input, None);
            assert!(
                result.is_ok(),
                "FFT failed with optimization level {:?}",
                level
            );
        }
    }

    /// Compare with the definition, for sizes beyond the former limits of 1024 and 512
    #[test]
    fn test_large_sizes() {
        let n = 3000;
        let input: Vec<f64> = (0..n).map(|i| ((i * i) as f64 * 0.01).sin()).collect();
        let mut transform = OptimizedFFT::new(OptimizedConfig::default());
        let output = transform.fft(&input, None).expect("Operation failed");
        assert_eq!(output.len(), n);
        for k in [0, 1, 1234, 2999] {
            let sum: Complex64 = (0..n)
                .map(|j| {
                    let angle = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                    Complex64::from_polar(input[j], angle)
                })
                .sum();
            assert!((output[k] - sum).norm() < 1e-9, "{k}");
        }
        let back = transform.ifft(&output, None).expect("Operation failed");
        for (a, b) in back.iter().zip(&input) {
            assert!((a - b).norm() < 1e-12);
        }
        let padded = transform.ifft(&output[..3], Some(8)).expect("padded");
        assert_eq!(padded.len(), 8);

        let mut limited = OptimizedFFT::new(OptimizedConfig {
            max_fft_size: 1024,
            ..OptimizedConfig::default()
        });
        assert!(limited.fft(&input, None).is_err());
        assert!(limited.fft(&input, Some(1024)).is_ok());
    }

    #[test]
    fn test_fft2() {
        let input = Array::from_shape_fn((600, 7), |(i, j)| ((i * 3 + j * j) as f64).sin());
        let mut transform = OptimizedFFT::new(OptimizedConfig::default());
        let output = transform.fft2(&input.view()).expect("Operation failed");
        let expected = crate::fft::fft2(&input, None, None, None).expect("Operation failed");
        assert_eq!(output.dim(), (600, 7));
        for (a, b) in output.iter().zip(&expected) {
            assert!((a - b).norm() < 1e-10);
        }
    }
}
