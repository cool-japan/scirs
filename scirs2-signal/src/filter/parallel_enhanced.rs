// Zero-phase filtering with a configurable size of the parallel blocks

use crate::error::{SignalError, SignalResult};
use crate::filter::application::{zero_phase, Continuation};
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::parallel_ops::num_threads;
use scirs2_core::validation::check_positive;
use std::fmt::Debug;

#[allow(unused_imports)]
/// Enhanced parallel filtering configuration
#[derive(Debug, Clone)]
pub struct ParallelFilterConfig {
    /// Chunk size for parallel processing (None for adaptive)
    pub chunk_size: Option<usize>,
    /// Number of threads to use (None for auto-detection)
    pub num_threads: Option<usize>,
    /// Not used: the memory needed is a few times that of the signal in any case
    pub memory_optimized: bool,
    /// Not used
    pub use_simd: bool,
    /// Not used
    pub adaptive_load_balancing: bool,
    /// Not used, see `memory_optimized`
    pub memory_limit_mb: Option<usize>,
}

impl Default for ParallelFilterConfig {
    fn default() -> Self {
        Self {
            chunk_size: None,
            num_threads: None,
            memory_optimized: true,
            use_simd: true,
            adaptive_load_balancing: true,
            memory_limit_mb: Some(1024), // 1GB default limit
        }
    }
}

/// Zero-phase filter with a configurable size of the parallel blocks
///
/// The result is that of [`filtfilt`](crate::filter::application::filtfilt) for every configuration.
/// The samples are computed in parallel blocks if the filter has no feedback; a recursive filter runs
/// over the whole signal, because each of its outputs depends on all outputs before it.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients  
/// * `x` - Input signal
/// * `config` - Parallel filtering configuration
///
/// # Returns
///
/// * Zero-phase filtered signal
#[allow(dead_code)]
pub fn enhanced_parallel_filtfilt<T>(
    b: &[f64],
    a: &[f64],
    x: &[T],
    config: &ParallelFilterConfig,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug + Send + Sync + 'static,
{
    check_positive(x.len(), "signal length")?;

    if a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "First denominator coefficient cannot be zero".to_string(),
        ));
    }

    let signal_len = x.len();

    let x: Vec<f64> = x
        .iter()
        .map(|&value| {
            NumCast::from(value).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {value:?} to f64"))
            })
        })
        .collect::<SignalResult<_>>()?;
    let num_threads = config.num_threads.unwrap_or_else(num_threads);
    let block = config.chunk_size.unwrap_or_else(|| {
        calculate_adaptive_chunk_size(signal_len, num_threads.max(1), b.len(), a.len())
    });
    zero_phase(b, a, &x, Continuation::Odd, Some(block))
}

/// Calculate adaptive chunk size based on signal and filter characteristics
#[allow(dead_code)]
fn calculate_adaptive_chunk_size(
    signal_len: usize,
    num_threads: usize,
    nb: usize,
    na: usize,
) -> usize {
    let filter_complexity = nb + na;
    let base_chunk_size = signal_len / num_threads;

    // Adjust based on filter complexity
    let adjusted_size = if filter_complexity > 50 {
        base_chunk_size / 2
    } else if filter_complexity < 10 {
        base_chunk_size * 2
    } else {
        base_chunk_size
    };

    adjusted_size.max(1000).min(50000) // Reasonable bounds
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::numeric::Complex64;
    use std::f64::consts::PI;

    #[test]
    fn test_enhanced_parallel_filtfilt_basic() {
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.3];
        let x = (0..1000)
            .map(|i| (2.0 * PI * i as f64 / 100.0).sin())
            .collect::<Vec<_>>();

        let config = ParallelFilterConfig::default();
        let result = enhanced_parallel_filtfilt(&b, &a, &x, &config).expect("Operation failed");

        assert_eq!(result.len(), x.len());
        assert!(result.iter().all(|&val: &f64| val.is_finite()));
    }

    #[test]
    fn test_memory_optimized_processing() {
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.3];
        let x = (0..200_000)
            .map(|i| (2.0 * PI * i as f64 / 1000.0).sin())
            .collect::<Vec<_>>();

        let config = ParallelFilterConfig {
            memory_optimized: true,
            memory_limit_mb: Some(10), // Force memory optimization
            ..Default::default()
        };

        let result = enhanced_parallel_filtfilt(&b, &a, &x, &config).expect("Operation failed");
        assert_eq!(result.len(), x.len());
    }

    #[test]
    fn test_adaptive_chunk_sizing() {
        let signal_len = 10000;
        let num_threads = 4;
        let nb = 5;
        let na = 5;

        let chunk_size = calculate_adaptive_chunk_size(signal_len, num_threads, nb, na);
        assert!(chunk_size >= 1000);
        assert!(chunk_size <= 50000);
    }
}
