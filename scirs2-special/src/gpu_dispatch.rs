//! GPU auto-dispatch for batch evaluation of special functions.
//! Falls back to CPU when GPU is unavailable or array is small.
//!
//! The dispatch logic is intentionally simple: a minimum array size threshold
//! controls whether to attempt GPU execution. When `allow_gpu` is false (the
//! default), all evaluation is performed on CPU regardless of array size. The
//! shaders compute in single precision, so that a GPU gives about six digits.
//!
//! # Example
//!
//! ```rust
//! use scirs2_special::gpu_dispatch::{GpuDispatchConfig, batch_gamma, batch_erf};
//!
//! let xs = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0];
//! let config = GpuDispatchConfig::default();
//! let results = batch_gamma(&xs, &config);
//! // Γ(1)=1, Γ(2)=1, Γ(3)=2, Γ(4)=6, Γ(5)=24
//! assert!((results[4] - 24.0).abs() < 1e-10);
//! ```

/// Configuration for GPU dispatch.
#[derive(Debug, Clone)]
pub struct GpuDispatchConfig {
    /// Minimum array size to trigger GPU execution.
    pub min_gpu_size: usize,
    /// Use GPU if available, in single precision; always use CPU if false.
    pub allow_gpu: bool,
}

impl Default for GpuDispatchConfig {
    fn default() -> Self {
        Self {
            min_gpu_size: 1024,
            allow_gpu: false,
        }
    }
}

impl GpuDispatchConfig {
    /// Create a config that always uses CPU regardless of array size.
    pub fn cpu_only() -> Self {
        Self {
            min_gpu_size: usize::MAX,
            allow_gpu: false,
        }
    }

    /// Create a config that allows GPU dispatch at the given threshold.
    pub fn gpu_at(min_size: usize) -> Self {
        Self {
            min_gpu_size: min_size,
            allow_gpu: true,
        }
    }
}

/// Result of dispatch decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchTarget {
    Cpu,
    Gpu,
}

/// Decide whether to dispatch to GPU based on array size.
///
/// Returns `DispatchTarget::Gpu` only when `config.allow_gpu` is true
/// and `n >= config.min_gpu_size`.
pub fn select_dispatch(n: usize, config: &GpuDispatchConfig) -> DispatchTarget {
    if config.allow_gpu && n >= config.min_gpu_size {
        DispatchTarget::Gpu
    } else {
        DispatchTarget::Cpu
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CPU implementations delegate to the existing crate functions
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn gamma_cpu(x: f64) -> f64 {
    crate::gamma::gamma(x)
}

#[inline]
fn erf_cpu(x: f64) -> f64 {
    crate::erf::erf(x)
}

#[inline]
fn bessel_j0_cpu(x: f64) -> f64 {
    crate::bessel::j0(x)
}

#[inline]
fn lgamma_cpu(x: f64) -> f64 {
    crate::gamma::gammaln(x)
}

#[inline]
fn erfc_cpu(x: f64) -> f64 {
    crate::erf::erfc(x)
}

#[inline]
fn erfinv_cpu(x: f64) -> f64 {
    crate::erf::erfinv(x)
}

// ─────────────────────────────────────────────────────────────────────────────
// Public batch APIs
// ─────────────────────────────────────────────────────────────────────────────

/// Batch evaluate gamma function with auto-dispatch.
///
/// When `config.allow_gpu` is false (the default), all computation is on CPU.
/// When `allow_gpu` is true and the array exceeds `min_gpu_size`, the GPU
/// path is attempted via the WGSL WebGPU backend
/// ([`crate::gpu_kernels::wgsl::gamma_batch_wgpu`]) and, if that returns
/// `GpuNotAvailable`, via the CUDA backend
/// ([`crate::gpu_kernels::cuda::gamma_batch_cuda`]).  If neither backend is
/// available the function falls back to the CPU path silently.
pub fn batch_gamma(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| gamma_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            // Try WGSL (WebGPU) first, then CUDA, then fall back to CPU.
            if let Ok(result) = crate::gpu_kernels::wgsl::gamma_batch_wgpu(xs) {
                return result;
            }
            if let Ok(result) = crate::gpu_kernels::cuda::gamma_batch_cuda(xs) {
                return result;
            }
            xs.iter().map(|&x| gamma_cpu(x)).collect()
        }
    }
}

/// Batch evaluate erf function with auto-dispatch.
///
/// GPU path attempts WGSL then CUDA before falling back to CPU.
pub fn batch_erf(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| erf_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            if let Ok(result) = crate::gpu_kernels::wgsl::erf_batch_wgpu(xs) {
                return result;
            }
            if let Ok(result) = crate::gpu_kernels::cuda::erf_batch_cuda(xs) {
                return result;
            }
            xs.iter().map(|&x| erf_cpu(x)).collect()
        }
    }
}

/// Batch evaluate Bessel J₀ with auto-dispatch.
///
/// GPU path attempts WGSL then CUDA before falling back to CPU.
pub fn batch_bessel_j0(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| bessel_j0_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            if let Ok(result) = crate::gpu_kernels::wgsl::bessel_j0_batch_wgpu(xs) {
                return result;
            }
            if let Ok(result) = crate::gpu_kernels::cuda::bessel_j0_batch_cuda(xs) {
                return result;
            }
            xs.iter().map(|&x| bessel_j0_cpu(x)).collect()
        }
    }
}

/// Batch evaluate log-gamma with auto-dispatch.
///
/// GPU path attempts WGSL WebGPU backend ([`crate::gpu_kernels::wgsl::lgamma_batch_wgpu`])
/// before falling back to the scalar CPU path.  CUDA is not yet available for lgamma.
pub fn batch_lgamma(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| lgamma_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            if let Ok(result) = crate::gpu_kernels::wgsl::lgamma_batch_wgpu(xs) {
                return result;
            }
            xs.iter().map(|&x| lgamma_cpu(x)).collect()
        }
    }
}

/// Batch evaluate erfc function with auto-dispatch.
///
/// Computes `erfc(x) = 1 - erf(x)` for each element.  GPU path attempts the
/// WGSL WebGPU backend ([`crate::gpu_kernels::wgsl::erfc_batch_wgpu`]) before
/// falling back to the scalar CPU path using [`crate::erf::erfc`].
pub fn batch_erfc(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| erfc_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            if let Ok(result) = crate::gpu_kernels::wgsl::erfc_batch_wgpu(xs) {
                return result;
            }
            xs.iter().map(|&x| erfc_cpu(x)).collect()
        }
    }
}

/// Batch evaluate the inverse error function with auto-dispatch.
///
/// Computes `erfinv(p)` such that `erf(erfinv(p)) == p` for |p| < 1.
/// GPU path attempts the WGSL WebGPU backend
/// ([`crate::gpu_kernels::wgsl::erfinv_batch_wgpu`]) before falling back to
/// the scalar CPU path using [`crate::erf::erfinv`].
pub fn batch_erfinv(xs: &[f64], config: &GpuDispatchConfig) -> Vec<f64> {
    match select_dispatch(xs.len(), config) {
        DispatchTarget::Cpu => xs.iter().map(|&x| erfinv_cpu(x)).collect(),
        DispatchTarget::Gpu => {
            if let Ok(result) = crate::gpu_kernels::wgsl::erfinv_batch_wgpu(xs) {
                return result;
            }
            xs.iter().map(|&x| erfinv_cpu(x)).collect()
        }
    }
}

/// Batch evaluate with a custom function and auto-dispatch.
///
/// The function `f` is always called on CPU; the `config` controls whether
/// a GPU-accelerated path would be preferred for built-in functions.  This
/// generic variant always runs on CPU because user functions cannot be
/// dispatched to GPU without additional codegen infrastructure.
pub fn batch_eval<F>(xs: &[f64], f: F, config: &GpuDispatchConfig) -> Vec<f64>
where
    F: Fn(f64) -> f64,
{
    // User-provided functions always run on CPU; dispatch info is recorded but unused.
    let _target = select_dispatch(xs.len(), config);
    xs.iter().map(|&x| f(x)).collect()
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_gamma_cpu() {
        let xs = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let config = GpuDispatchConfig::default();
        let results = batch_gamma(&xs, &config);
        // Γ(n) = (n-1)!
        let expected = [1.0, 1.0, 2.0, 6.0, 24.0];
        assert_eq!(results.len(), expected.len());
        for (r, e) in results.iter().zip(expected.iter()) {
            assert!(
                (r - e).abs() < 1e-10,
                "batch_gamma mismatch: got {r}, expected {e}"
            );
        }
    }

    #[test]
    fn test_dispatch_small_array() {
        // Array size 10 with default config (allow_gpu=false) → always CPU
        let config = GpuDispatchConfig::default();
        assert_eq!(select_dispatch(10, &config), DispatchTarget::Cpu);
    }

    #[test]
    fn test_dispatch_large_array_cpu() {
        // allow_gpu=false, size 10000 → still CPU
        let config = GpuDispatchConfig {
            min_gpu_size: 1024,
            allow_gpu: false,
        };
        assert_eq!(select_dispatch(10_000, &config), DispatchTarget::Cpu);
    }

    #[test]
    fn test_dispatch_large_array_gpu_enabled() {
        // allow_gpu=true, size 10000 → GPU (when threshold is 1024)
        let config = GpuDispatchConfig {
            min_gpu_size: 1024,
            allow_gpu: true,
        };
        assert_eq!(select_dispatch(10_000, &config), DispatchTarget::Gpu);
    }

    #[test]
    fn test_dispatch_exactly_at_threshold() {
        let config = GpuDispatchConfig {
            min_gpu_size: 1024,
            allow_gpu: true,
        };
        assert_eq!(select_dispatch(1024, &config), DispatchTarget::Gpu);
        assert_eq!(select_dispatch(1023, &config), DispatchTarget::Cpu);
    }

    #[test]
    fn test_batch_erf() {
        let xs = vec![0.0_f64, 1.0, -1.0, 2.0];
        let config = GpuDispatchConfig::default();
        let results = batch_erf(&xs, &config);
        assert_eq!(results.len(), 4);
        // erf(0) = 0
        assert!(results[0].abs() < 1e-15);
        // erf(1) ≈ 0.8427007929497148
        // (the crate erf is accurate to < 1 ulp)
        assert!(
            (results[1] - 0.842_700_792_949_714_9).abs() < 1e-15,
            "erf(1.0) got {:.10}, expected ~0.842700793",
            results[1]
        );
        // erf is odd
        assert!(
            (results[2] + results[1]).abs() < 1e-12,
            "erf should be odd: erf(-1)+erf(1)={}",
            results[2] + results[1]
        );
        // erf(2) ≈ 0.9953222650189527
        assert!(
            (results[3] - 0.995_322_265_018_952_7).abs() < 1e-15,
            "erf(2.0) got {:.10}, expected ~0.995322265",
            results[3]
        );
    }

    #[test]
    fn test_batch_eval_custom() {
        // Custom f(x) = x^2
        let xs: Vec<f64> = (1..=5).map(|i| i as f64).collect();
        let config = GpuDispatchConfig::default();
        let results = batch_eval(&xs, |x| x * x, &config);
        let expected: Vec<f64> = xs.iter().map(|&x| x * x).collect();
        assert_eq!(results, expected);
    }

    #[test]
    fn test_batch_bessel_j0() {
        let xs = vec![0.0_f64, 1.0, 2.0];
        let config = GpuDispatchConfig::default();
        let results = batch_bessel_j0(&xs, &config);
        assert_eq!(results.len(), 3);
        // J₀(0) = 1
        assert!((results[0] - 1.0).abs() < 1e-12);
        // J₀(1) ≈ 0.7651976866
        assert!((results[1] - 0.765_197_686_6).abs() < 1e-8);
    }

    #[test]
    fn test_batch_gamma_empty() {
        let xs: Vec<f64> = vec![];
        let config = GpuDispatchConfig::default();
        let results = batch_gamma(&xs, &config);
        assert!(results.is_empty());
    }

    #[test]
    fn test_batch_erfc() {
        let xs = vec![0.0_f64, 1.0, -1.0];
        let config = GpuDispatchConfig::default();
        let results = batch_erfc(&xs, &config);
        assert_eq!(results.len(), 3);
        // erfc(0) = 1
        assert!((results[0] - 1.0).abs() < 1e-14);
        // erfc(1) ≈ 0.15729920705028516
        // (the crate erfc is accurate to ~1 ulp relative)
        assert!(
            (results[1] - 0.157_299_207_050_285_13).abs() < 1e-16,
            "erfc(1.0) got {:.12}, expected ~0.15729920705",
            results[1]
        );
        // erfc(-1) = 2 - erfc(1) ≈ 1.84270079295
        assert!(
            (results[2] - 1.842_700_792_949_714_9).abs() < 1e-15,
            "erfc(-1.0) got {:.12}, expected ~1.842700793",
            results[2]
        );
    }

    #[test]
    fn test_batch_erfinv() {
        let xs = vec![0.0_f64, 0.5, -0.5];
        let config = GpuDispatchConfig::default();
        let results = batch_erfinv(&xs, &config);
        assert_eq!(results.len(), 3);
        // erfinv(0) = 0
        assert!(results[0].abs() < 1e-14);
        // erfinv(0.5) ≈ 0.47693627620448
        assert!(
            (results[1] - 0.476_936_276_204_469_9).abs() < 1e-15,
            "erfinv(0.5) got {:.12}, expected ~0.4769362762",
            results[1]
        );
        // erfinv is odd
        assert!(
            (results[2] + results[1]).abs() < 1e-12,
            "erfinv should be odd: erfinv(-0.5)+erfinv(0.5)={}",
            results[2] + results[1]
        );
    }
}
