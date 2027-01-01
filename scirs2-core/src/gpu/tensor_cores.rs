//! Tensor core acceleration support for modern GPUs
//!
//! This module provides support for hardware-accelerated tensor operations using
//! specialized tensor processing units available on modern GPUs (NVIDIA Tensor Cores,
//! AMD Matrix Cores, etc.).

use crate::gpu::{GpuBackend, GpuBuffer, GpuError};
use std::fmt;
use thiserror::Error;

/// Supported tensor data types for hardware acceleration
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TensorDataType {
    /// 16-bit floating point (half precision)
    Float16,
    /// Brain floating point 16-bit
    BFloat16,
    /// 32-bit floating point (single precision)
    Float32,
    /// 64-bit floating point (double precision)
    Float64,
    /// 8-bit signed integer
    Int8,
    /// 4-bit integer (packed)
    Int4,
    /// 1-bit binary
    Binary,
    /// Mixed precision (accumulation in higher precision)
    Mixed(Box<TensorDataType>, Box<TensorDataType>), // (input, accumulator)
}

impl fmt::Display for TensorDataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorDataType::Float16 => write!(f, "f16"),
            TensorDataType::BFloat16 => write!(f, "bf16"),
            TensorDataType::Float32 => write!(f, "f32"),
            TensorDataType::Float64 => write!(f, "f64"),
            TensorDataType::Int8 => write!(f, "i8"),
            TensorDataType::Int4 => write!(f, "i4"),
            TensorDataType::Binary => write!(f, "binary"),
            TensorDataType::Mixed(input, accum) => write!(f, "mixed({input}, {accum})"),
        }
    }
}

/// Tensor core operation types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorCoreOp {
    /// Matrix multiplication (GEMM)
    MatrixMultiply,
    /// Convolution operation
    Convolution,
    /// Attention mechanism (scaled dot-product attention)
    Attention,
    /// Sparse matrix operations
    SparseOps,
    /// Element-wise operations
    Elementwise,
    /// Custom tensor operation
    Custom(&'static str),
}

/// Tensor core capabilities for different GPU architectures
#[derive(Debug, Clone, Default)]
pub struct TensorCoreCapabilities {
    /// Whether tensor cores are available
    pub available: bool,
    /// Supported data types
    pub supported_types: Vec<TensorDataType>,
    /// Supported operations
    pub supported_ops: Vec<TensorCoreOp>,
    /// Matrix dimensions supported (M, N, K)
    pub supported_dimensions: Vec<(usize, usize, usize)>,
    /// Peak throughput in TOPS (Tera-Operations Per Second)
    pub peak_tops: Option<f64>,
    /// Memory bandwidth in GB/s
    pub memorybandwidth_gbps: Option<f64>,
    /// Architecture-specific features
    pub arch_features: Vec<String>,
}

/// Tensor core configuration for optimized operations
#[derive(Debug, Clone)]
pub struct TensorCoreConfig {
    /// Preferred data type for computations
    pub datatype: TensorDataType,
    /// Use mixed precision if available
    pub use_mixed_precision: bool,
    /// Enable automatic type conversion
    pub auto_convert: bool,
    /// Tile size for operations
    pub tile_size: (usize, usize),
    /// Use sparse operations if beneficial
    pub use_sparse: bool,
    /// Architecture-specific optimizations
    pub arch_optimizations: Vec<String>,
}

impl Default for TensorCoreConfig {
    fn default() -> Self {
        Self {
            datatype: TensorDataType::Float16,
            use_mixed_precision: true,
            auto_convert: true,
            tile_size: (16, 16),
            use_sparse: false,
            arch_optimizations: Vec::new(),
        }
    }
}

/// Error types for tensor core operations
#[derive(Error, Debug)]
pub enum TensorCoreError {
    /// Tensor cores not available on this device
    #[error("Tensor cores not available on this device")]
    NotAvailable,

    /// Unsupported data type for tensor core operations
    #[error("Unsupported data type: {0}")]
    UnsupportedDataType(TensorDataType),

    /// Unsupported operation
    #[error("Unsupported operation: {0:?}")]
    UnsupportedOperation(TensorCoreOp),

    /// Invalid matrix dimensions
    #[error("Invalid matrix dimensions: {m}x{n}x{k}")]
    InvalidDimensions { m: usize, n: usize, k: usize },

    /// Memory alignment error
    #[error("Memory alignment error: {0}")]
    MemoryAlignment(String),

    /// Performance hint
    #[error("Performance warning: {0}")]
    PerformanceWarning(String),

    /// Underlying GPU error
    #[error("GPU error: {0}")]
    GpuError(#[from] GpuError),
}

/// Tensor core manager for handling hardware acceleration
#[derive(Debug)]
pub struct TensorCoreManager {
    backend: GpuBackend,
    capabilities: TensorCoreCapabilities,
    config: TensorCoreConfig,
}

impl TensorCoreManager {
    /// Create a new tensor core manager for the given backend
    pub fn new(backend: GpuBackend) -> Result<Self, TensorCoreError> {
        if !backend.is_available() {
            return Err(TensorCoreError::NotAvailable);
        }
        let capabilities = Self::detect_capabilities(backend)?;

        if !capabilities.available {
            return Err(TensorCoreError::NotAvailable);
        }

        let config = Self::optimal_config(&capabilities);

        Ok(Self {
            backend,
            capabilities,
            config,
        })
    }

    /// Get tensor core capabilities for the current device
    pub const fn capabilities(&self) -> &TensorCoreCapabilities {
        &self.capabilities
    }

    /// Get current configuration
    pub const fn config(&self) -> &TensorCoreConfig {
        &self.config
    }

    /// Update tensor core configuration
    pub fn set_config(&mut self, config: TensorCoreConfig) -> Result<(), TensorCoreError> {
        // Validate configuration against capabilities
        if !self.capabilities.supported_types.contains(&config.datatype) {
            return Err(TensorCoreError::UnsupportedDataType(config.datatype));
        }

        self.config = config;
        Ok(())
    }

    /// Check if an operation is supported with current configuration
    pub fn is_operation_supported(&self, op: TensorCoreOp) -> bool {
        self.capabilities.supported_ops.contains(&op)
    }

    /// Check if dimensions are optimal for tensor core operations
    pub fn are_dimensions_optimal(&self, m: usize, n: usize, k: usize) -> bool {
        // Check if dimensions are multiples of tensor core tile sizes
        match self.backend {
            GpuBackend::Cuda => {
                // NVIDIA tensor cores typically work best with multiples of 16
                m % 16 == 0 && n % 16 == 0 && k % 16 == 0
            }
            GpuBackend::Rocm => {
                // AMD matrix cores typically work best with multiples of 32
                m % 32 == 0 && n % 32 == 0 && k % 32 == 0
            }
            _ => false,
        }
    }

    /// Get performance hints for given dimensions
    pub fn get_performance_hints(&self, m: usize, n: usize, k: usize) -> Vec<String> {
        let mut hints = Vec::new();

        if !self.are_dimensions_optimal(m, n, k) {
            hints.push(format!(
                "Consider padding dimensions to multiples of {} for optimal performance",
                match self.backend {
                    GpuBackend::Cuda => 16,
                    GpuBackend::Rocm => 16,
                    GpuBackend::Wgpu => 16,
                    GpuBackend::Metal => 16,
                    GpuBackend::OpenCL => 16,
                    GpuBackend::Cpu => 1,
                }
            ));
        }

        if self.config.use_mixed_precision && self.config.datatype == TensorDataType::Float32 {
            hints.push(
                "Consider using Float16 or BFloat16 for better tensor core utilization".to_string(),
            );
        }

        if m * n * k < 1024 * 1024 {
            hints.push("Small matrices may not fully utilize tensor cores".to_string());
        }

        hints
    }

    /// Suggest optimal data type for given operation
    pub fn suggest_optimal_type(&self, op: TensorCoreOp) -> Option<TensorDataType> {
        match op {
            TensorCoreOp::MatrixMultiply => {
                if self
                    .capabilities
                    .supported_types
                    .contains(&TensorDataType::BFloat16)
                {
                    Some(TensorDataType::BFloat16)
                } else if self
                    .capabilities
                    .supported_types
                    .contains(&TensorDataType::Float16)
                {
                    Some(TensorDataType::Float16)
                } else {
                    Some(TensorDataType::Float32)
                }
            }
            TensorCoreOp::Convolution => {
                if self
                    .capabilities
                    .supported_types
                    .contains(&TensorDataType::Int8)
                {
                    Some(TensorDataType::Int8)
                } else if self
                    .capabilities
                    .supported_types
                    .contains(&TensorDataType::Float16)
                {
                    Some(TensorDataType::Float16)
                } else {
                    Some(TensorDataType::Float32)
                }
            }
            TensorCoreOp::Attention => {
                // Attention typically benefits from higher precision
                if self
                    .capabilities
                    .supported_types
                    .contains(&TensorDataType::BFloat16)
                {
                    Some(TensorDataType::BFloat16)
                } else {
                    Some(TensorDataType::Float32)
                }
            }
            _ => self.capabilities.supported_types.first().cloned(),
        }
    }

    /// Detect tensor core capabilities for the given backend
    fn detect_capabilities(backend: GpuBackend) -> Result<TensorCoreCapabilities, TensorCoreError> {
        match backend {
            GpuBackend::Cuda => Ok(Self::nvidia_tensor_capabilities()),
            GpuBackend::Rocm => Ok(Self::amdmatrix_capabilities()),
            GpuBackend::Metal => Ok(Self::apple_neural_capabilities()),
            GpuBackend::Cpu => Ok(TensorCoreCapabilities {
                available: true, // Enable for CPU testing
                supported_types: vec![TensorDataType::Float32],
                supported_ops: vec![TensorCoreOp::MatrixMultiply],
                supported_dimensions: vec![(16, 16, 16)],
                peak_tops: None,
                memorybandwidth_gbps: None,
                arch_features: vec!["cpu".to_string()],
            }),
            _ => Ok(TensorCoreCapabilities::default()),
        }
    }

    /// NVIDIA Tensor Core capabilities (Volta, Turing, Ampere, Hopper)
    fn nvidia_tensor_capabilities() -> TensorCoreCapabilities {
        TensorCoreCapabilities {
            available: true,
            supported_types: vec![
                TensorDataType::Float16,
                TensorDataType::BFloat16,
                TensorDataType::Float32,
                TensorDataType::Int8,
                TensorDataType::Int4,
                TensorDataType::Binary,
                TensorDataType::Mixed(
                    Box::new(TensorDataType::Float16),
                    Box::new(TensorDataType::Float32),
                ),
            ],
            supported_ops: vec![
                TensorCoreOp::MatrixMultiply,
                TensorCoreOp::Convolution,
                TensorCoreOp::Attention,
                TensorCoreOp::SparseOps,
            ],
            supported_dimensions: vec![
                (16, 16, 16), // Basic tensor core size
                (32, 8, 16),  // Alternative configurations
                (8, 32, 16),
            ],
            peak_tops: None,
            memorybandwidth_gbps: None,
            arch_features: vec![
                "Sparsity 2:4".to_string(),
                "Multi-precision".to_string(),
                "Transformer Engine".to_string(),
            ],
        }
    }

    /// AMD Matrix Core capabilities (CDNA, RDNA)
    fn amdmatrix_capabilities() -> TensorCoreCapabilities {
        TensorCoreCapabilities {
            available: true,
            supported_types: vec![
                TensorDataType::Float16,
                TensorDataType::BFloat16,
                TensorDataType::Float32,
                TensorDataType::Int8,
                TensorDataType::Mixed(
                    Box::new(TensorDataType::Float16),
                    Box::new(TensorDataType::Float32),
                ),
            ],
            supported_ops: vec![TensorCoreOp::MatrixMultiply, TensorCoreOp::Convolution],
            supported_dimensions: vec![
                (32, 32, 8), // MFMA instruction size
                (16, 16, 16),
            ],
            peak_tops: None,
            memorybandwidth_gbps: None,
            arch_features: vec!["MFMA instructions".to_string(), "Matrix cores".to_string()],
        }
    }

    /// Apple Neural Engine capabilities
    fn apple_neural_capabilities() -> TensorCoreCapabilities {
        TensorCoreCapabilities {
            available: true,
            supported_types: vec![
                TensorDataType::Float16,
                TensorDataType::Float32,
                TensorDataType::Int8,
            ],
            supported_ops: vec![
                TensorCoreOp::MatrixMultiply,
                TensorCoreOp::Convolution,
                TensorCoreOp::Attention,
            ],
            supported_dimensions: vec![(16, 16, 16)],
            peak_tops: None,
            memorybandwidth_gbps: None,
            arch_features: vec!["Neural Engine".to_string(), "Unified memory".to_string()],
        }
    }

    /// Determine optimal configuration based on capabilities
    fn optimal_config(capabilities: &TensorCoreCapabilities) -> TensorCoreConfig {
        let datatype = if capabilities
            .supported_types
            .contains(&TensorDataType::BFloat16)
        {
            TensorDataType::BFloat16
        } else if capabilities
            .supported_types
            .contains(&TensorDataType::Float16)
        {
            TensorDataType::Float16
        } else {
            TensorDataType::Float32
        };

        let tile_size = capabilities
            .supported_dimensions
            .first()
            .map(|(m, n, k)| (*m, *n))
            .unwrap_or((16, 16));

        TensorCoreConfig {
            datatype,
            use_mixed_precision: capabilities
                .supported_types
                .iter()
                .any(|t| matches!(t, TensorDataType::Mixed(_, _))),
            auto_convert: true,
            tile_size,
            use_sparse: capabilities
                .arch_features
                .iter()
                .any(|f| f.contains("Sparsity")),
            arch_optimizations: capabilities.arch_features.clone(),
        }
    }
}

/// Tensor core operation descriptor
#[derive(Debug, Clone)]
pub struct TensorOperation {
    /// Type of operation
    pub op_type: TensorCoreOp,
    /// Input data type
    pub input_type: TensorDataType,
    /// Output data type
    pub output_type: TensorDataType,
    /// Matrix dimensions (M, N, K)
    pub dimensions: (usize, usize, usize),
    /// Whether to use mixed precision
    pub mixed_precision: bool,
    /// Sparsity pattern if applicable
    pub sparsity: Option<SparsePattern>,
}

impl Default for TensorOperation {
    fn default() -> Self {
        Self {
            op_type: TensorCoreOp::MatrixMultiply,
            input_type: TensorDataType::Float32,
            output_type: TensorDataType::Float32,
            dimensions: (1, 1, 1),
            mixed_precision: false,
            sparsity: None,
        }
    }
}

/// Sparsity patterns for sparse tensor operations
#[derive(Debug, Clone)]
pub enum SparsePattern {
    /// 2:4 structured sparsity (2 out of every 4 elements are zero)
    Structured2_4,
    /// Random sparsity with given ratio
    Random(f32),
    /// Block sparsity
    Block {
        block_size: (usize, usize),
        sparsity: f32,
    },
    /// Custom sparsity pattern
    Custom(String),
}

/// Matrix product `C = A B` of row-major buffers, with `A` of `m x k` and `B` of `k x n`
///
/// The product is computed on the CPU, whatever the backend of the manager is: there are no
/// kernels for tensor cores. The entries must be `f32` or `f64`; the data type and the other
/// settings of the manager have no effect on them.
///
/// # Errors
///
/// For buffers that are too small, and for other types of entries.
pub fn tensor_core_gemm<T>(
    manager: &TensorCoreManager,
    a: &GpuBuffer<T>,
    b: &GpuBuffer<T>,
    c: &mut GpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), TensorCoreError>
where
    T: crate::gpu::GpuDataType,
{
    if !manager.is_operation_supported(TensorCoreOp::MatrixMultiply) {
        return Err(TensorCoreError::UnsupportedOperation(
            TensorCoreOp::MatrixMultiply,
        ));
    }
    let fits = |buffer: &GpuBuffer<T>, rows: usize, columns: usize| {
        rows.checked_mul(columns)
            .is_some_and(|size| size <= buffer.len())
    };
    if !(fits(a, m, k) && fits(b, k, n) && fits(c, m, n)) {
        return Err(TensorCoreError::InvalidDimensions { m, n, k });
    }
    let (a, b, mut product) = (a.to_vec(), b.to_vec(), c.to_vec());
    if !(multiply::<T, f32>(&a, &b, &mut product, (m, n, k))
        || multiply::<T, f64>(&a, &b, &mut product, (m, n, k)))
    {
        return Err(TensorCoreError::GpuError(GpuError::InvalidParameter(
            format!(
                "matrices of {}: only f32 and f64 are available",
                std::any::type_name::<T>()
            ),
        )));
    }
    c.copy_from_host(&product)?;
    Ok(())
}

/// Product of matrices of `F`, or `false` if `T` is another type
fn multiply<T, F>(a: &Vec<T>, b: &Vec<T>, c: &mut Vec<T>, (m, n, k): (usize, usize, usize)) -> bool
where
    T: 'static,
    F: Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = F> + 'static,
{
    use std::any::Any;
    let (Some(a), Some(b), Some(c)) = (
        (a as &dyn Any).downcast_ref::<Vec<F>>(),
        (b as &dyn Any).downcast_ref::<Vec<F>>(),
        (c as &mut dyn Any).downcast_mut::<Vec<F>>(),
    ) else {
        return false;
    };
    c[..m * n].fill(F::default());
    for i in 0..m {
        for l in 0..k {
            let factor = a[i * k + l];
            for j in 0..n {
                c[i * n + j] += factor * b[l * n + j];
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_datatype_display() {
        assert_eq!(TensorDataType::Float16.to_string(), "f16");
        assert_eq!(TensorDataType::BFloat16.to_string(), "bf16");
        assert_eq!(TensorDataType::Int8.to_string(), "i8");
    }

    #[test]
    fn test_nvidia_capabilities() {
        let caps = TensorCoreManager::nvidia_tensor_capabilities();
        assert!(caps.available);
        assert!(caps.supported_types.contains(&TensorDataType::Float16));
        assert!(caps.supported_ops.contains(&TensorCoreOp::MatrixMultiply));
    }

    #[test]
    fn test_amd_capabilities() {
        let caps = TensorCoreManager::amdmatrix_capabilities();
        assert!(caps.available);
        assert!(caps.supported_types.contains(&TensorDataType::BFloat16));
        assert!(caps.supported_ops.contains(&TensorCoreOp::MatrixMultiply));
    }

    #[test]
    fn test_optimal_config() {
        let caps = TensorCoreManager::nvidia_tensor_capabilities();
        let config = TensorCoreManager::optimal_config(&caps);
        assert_eq!(config.datatype, TensorDataType::BFloat16);
        assert!(config.use_mixed_precision);
    }

    #[test]
    fn test_dimension_optimization() {
        // This would require a real GPU context, so we'll test the logic only
        let caps = TensorCoreManager::nvidia_tensor_capabilities();
        let config = TensorCoreManager::optimal_config(&caps);

        // Test that we can create a config
        assert!(config.auto_convert);
        assert_eq!(config.tile_size, (16, 16));
    }

    #[test]
    fn products_are_computed() {
        let manager = TensorCoreManager::new(GpuBackend::Cpu).expect("manager");
        let context = crate::gpu::GpuContext::new(GpuBackend::Cpu).expect("context");
        let a = context.create_buffer_from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = context.create_buffer_from_slice(&[1.0f64, -1.0, 0.5, 2.0, 0.0, 3.0]);
        // One entry more than the product has
        let mut c = context.create_buffer_from_slice(&[7.0f64; 5]);
        tensor_core_gemm(&manager, &a, &b, &mut c, 2, 2, 3).expect("product");
        assert_eq!(c.to_vec(), [2.0, 12.0, 6.5, 24.0, 7.0]);
        assert!(tensor_core_gemm(&manager, &a, &b, &mut c, 3, 2, 3).is_err());

        let bytes = context.create_buffer_from_slice(&[1u8; 4]);
        let mut result = context.create_buffer_from_slice(&[9u8; 4]);
        assert!(tensor_core_gemm(&manager, &bytes, &bytes, &mut result, 2, 2, 2).is_err());
        assert_eq!(result.to_vec(), [9; 4]);
    }

    #[test]
    fn absent_hardware_is_not_available() {
        for backend in [GpuBackend::Cuda, GpuBackend::Rocm] {
            assert!(matches!(
                TensorCoreManager::new(backend),
                Err(TensorCoreError::NotAvailable)
            ));
        }
    }
}
