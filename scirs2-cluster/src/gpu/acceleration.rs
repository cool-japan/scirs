//! Configuration of device computations, device selection, and K-means with this interface
//!
//! No device runtime is part of this crate. [`GpuKMeans`] computes on the CPU and reports that,
//! the memory managers only keep books, and [`detect_tensor_core_capabilities`] finds nothing.

use crate::error::{ClusteringError, Result};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use scirs2_core::random::RngExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use super::core::{DeviceSelection, GpuBackend, GpuConfig, GpuDevice};
use super::memory::{GpuMemoryBlock, GpuMemoryManager};

// ============================================================================
// Advanced Memory Management
// ============================================================================

/// Advanced memory management strategy for GPU operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdvancedMemoryStrategy {
    /// Conservative: Minimize GPU memory usage, more host-device transfers
    Conservative,
    /// Aggressive: Maximize GPU memory usage for speed
    Aggressive,
    /// Adaptive: Dynamically adjust based on available memory and workload
    Adaptive,
    /// Streaming: Process data in chunks for datasets larger than GPU memory
    Streaming {
        /// Chunk size in bytes
        chunk_size: usize,
    },
    /// Unified: Use unified memory where available (CUDA managed memory)
    Unified,
    /// Pool: Use memory pool for fast allocations/deallocations
    Pool {
        /// Pool size in bytes
        pool_size: usize,
    },
}

impl Default for AdvancedMemoryStrategy {
    fn default() -> Self {
        AdvancedMemoryStrategy::Adaptive
    }
}

impl fmt::Display for AdvancedMemoryStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdvancedMemoryStrategy::Conservative => write!(f, "Conservative"),
            AdvancedMemoryStrategy::Aggressive => write!(f, "Aggressive"),
            AdvancedMemoryStrategy::Adaptive => write!(f, "Adaptive"),
            AdvancedMemoryStrategy::Streaming { chunk_size } => {
                write!(f, "Streaming({}MB)", chunk_size / (1024 * 1024))
            }
            AdvancedMemoryStrategy::Unified => write!(f, "Unified"),
            AdvancedMemoryStrategy::Pool { pool_size } => {
                write!(f, "Pool({}MB)", pool_size / (1024 * 1024))
            }
        }
    }
}

/// Book-keeping of device memory with a limit and several strategies
///
/// Like [`GpuMemoryManager`], it reserves no memory.
#[derive(Debug)]
pub struct AdvancedGpuMemoryManager {
    /// Base memory manager
    base_manager: GpuMemoryManager,
    /// Current memory strategy
    strategy: AdvancedMemoryStrategy,
    /// Available GPU memory in bytes
    available_memory: usize,
    /// Memory allocation history for adaptive strategy
    allocation_history: Vec<AllocationRecord>,
    /// Memory pressure threshold (0.0 to 1.0)
    pressure_threshold: f64,
    /// Enable memory defragmentation
    enable_defrag: bool,
    /// Memory usage statistics
    usage_stats: MemoryUsageStats,
}

/// Record of memory allocation for adaptive management
#[derive(Debug, Clone)]
pub struct AllocationRecord {
    /// Size of allocation
    pub size: usize,
    /// Timestamp
    pub timestamp: Instant,
    /// Duration of use
    pub duration: Option<Duration>,
    /// Was allocation successful
    pub success: bool,
}

/// Memory usage statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryUsageStats {
    /// Total allocations
    pub total_allocations: usize,
    /// Successful allocations
    pub successful_allocations: usize,
    /// Failed allocations (out of memory)
    pub failed_allocations: usize,
    /// Total bytes allocated over time
    pub total_bytes_allocated: usize,
    /// Current bytes in use
    pub current_bytes_in_use: usize,
    /// Peak bytes in use
    pub peak_bytes_in_use: usize,
    /// Average allocation size
    pub avg_allocation_size: f64,
    /// Memory efficiency (successful/total)
    pub efficiency: f64,
}

impl AdvancedGpuMemoryManager {
    /// Create a new advanced memory manager
    pub fn new(strategy: AdvancedMemoryStrategy, available_memory: usize) -> Self {
        let alignment = 256; // 256-byte alignment for GPU
        let max_pool_size = match strategy {
            AdvancedMemoryStrategy::Pool { pool_size } => pool_size / (1024 * 1024),
            _ => 100, // Default pool size
        };

        Self {
            base_manager: GpuMemoryManager::new(alignment, max_pool_size),
            strategy,
            available_memory,
            allocation_history: Vec::new(),
            pressure_threshold: 0.85,
            enable_defrag: true,
            usage_stats: MemoryUsageStats::default(),
        }
    }

    /// Allocate memory with strategy-aware logic
    ///
    /// An error if the blocks in use and in the pools would exceed the available memory. The size
    /// of the block is a multiple of 256 bytes. With [`AdvancedMemoryStrategy::Streaming`] it is at
    /// most that of a chunk, even if more is requested.
    pub fn allocate(&mut self, size: usize) -> Result<GpuMemoryBlock> {
        self.usage_stats.total_allocations += 1;

        // Check memory pressure
        let memory_pressure = self.calculate_memory_pressure();

        // Handle based on strategy
        let result = match self.strategy {
            AdvancedMemoryStrategy::Conservative => self.allocate_conservative(size),
            AdvancedMemoryStrategy::Aggressive => self.allocate_aggressive(size),
            AdvancedMemoryStrategy::Adaptive => self.allocate_adaptive(size, memory_pressure),
            AdvancedMemoryStrategy::Streaming { chunk_size } => {
                self.allocate_streaming(size, chunk_size)
            }
            AdvancedMemoryStrategy::Unified => self.allocate_unified(size),
            AdvancedMemoryStrategy::Pool { .. } => self.allocate_conservative(size),
        };

        // Record allocation
        let success = result.is_ok();
        self.allocation_history.push(AllocationRecord {
            size,
            timestamp: Instant::now(),
            duration: None,
            success,
        });

        if let Ok(block) = &result {
            self.usage_stats.successful_allocations += 1;
            self.usage_stats.total_bytes_allocated += block.size;
            self.usage_stats.current_bytes_in_use += block.size;
            self.usage_stats.peak_bytes_in_use = self
                .usage_stats
                .peak_bytes_in_use
                .max(self.usage_stats.current_bytes_in_use);
        } else {
            self.usage_stats.failed_allocations += 1;
        }

        self.update_efficiency();
        result
    }

    /// Deallocate memory
    pub fn deallocate(&mut self, block: GpuMemoryBlock) -> Result<()> {
        let size = block.size;
        self.base_manager.deallocate(block)?;
        self.usage_stats.current_bytes_in_use =
            self.usage_stats.current_bytes_in_use.saturating_sub(size);
        Ok(())
    }

    /// Give the memory of the pools back if the limit is reached
    fn allocate_conservative(&mut self, size: usize) -> Result<GpuMemoryBlock> {
        if self.base_manager.current_usage().saturating_add(size) > self.available_memory {
            self.compact_memory()?;
        }
        self.allocate_aggressive(size)
    }

    /// Keep the memory of the pools
    fn allocate_aggressive(&mut self, size: usize) -> Result<GpuMemoryBlock> {
        let block = self.base_manager.allocate(size)?;
        if self.base_manager.current_usage() > self.available_memory {
            let size = block.size;
            self.base_manager.deallocate(block)?;
            self.compact_memory()?;
            return Err(ClusteringError::ComputationError(format!(
                "out of memory: {size} bytes do not fit into the {} available bytes",
                self.available_memory
            )));
        }
        Ok(block)
    }

    /// Adaptive allocation strategy
    fn allocate_adaptive(&mut self, size: usize, memory_pressure: f64) -> Result<GpuMemoryBlock> {
        if memory_pressure > self.pressure_threshold {
            // High pressure: use conservative approach
            self.allocate_conservative(size)
        } else {
            // Low pressure: use aggressive approach
            self.allocate_aggressive(size)
        }
    }

    /// Streaming allocation for large datasets
    fn allocate_streaming(&mut self, size: usize, chunk_size: usize) -> Result<GpuMemoryBlock> {
        self.allocate_conservative(size.min(chunk_size))
    }

    /// Unified memory has the same books
    fn allocate_unified(&mut self, size: usize) -> Result<GpuMemoryBlock> {
        self.allocate_conservative(size)
    }

    /// Calculate current memory pressure (0.0 to 1.0)
    fn calculate_memory_pressure(&self) -> f64 {
        if self.available_memory == 0 {
            return 1.0;
        }
        self.usage_stats.current_bytes_in_use as f64 / self.available_memory as f64
    }

    /// Compact memory by freeing unused allocations
    fn compact_memory(&mut self) -> Result<()> {
        self.base_manager.clear_pools()
    }

    /// Update efficiency statistics
    fn update_efficiency(&mut self) {
        if self.usage_stats.total_allocations > 0 {
            self.usage_stats.efficiency = self.usage_stats.successful_allocations as f64
                / self.usage_stats.total_allocations as f64;
            self.usage_stats.avg_allocation_size = self.usage_stats.total_bytes_allocated as f64
                / self.usage_stats.successful_allocations.max(1) as f64;
        }
    }

    /// Get memory statistics
    pub fn get_stats(&self) -> &MemoryUsageStats {
        &self.usage_stats
    }

    /// Get current memory strategy
    pub fn strategy(&self) -> AdvancedMemoryStrategy {
        self.strategy
    }

    /// Set memory strategy
    pub fn set_strategy(&mut self, strategy: AdvancedMemoryStrategy) {
        self.strategy = strategy;
    }

    /// Get memory pressure threshold
    pub fn pressure_threshold(&self) -> f64 {
        self.pressure_threshold
    }

    /// Set memory pressure threshold
    pub fn set_pressure_threshold(&mut self, threshold: f64) {
        self.pressure_threshold = threshold.clamp(0.0, 1.0);
    }

    /// Check if defragmentation is enabled
    pub fn is_defrag_enabled(&self) -> bool {
        self.enable_defrag
    }

    /// Enable or disable defragmentation
    pub fn set_defrag_enabled(&mut self, enabled: bool) {
        self.enable_defrag = enabled;
    }
}

// ============================================================================
// Tensor Core and Mixed Precision Support
// ============================================================================

/// Precision mode for GPU computations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionMode {
    /// Full precision (f64)
    Full,
    /// Single precision (f32)
    Single,
    /// Half precision (f16)
    Half,
    /// Mixed precision (f16 compute, f32 accumulator)
    Mixed,
    /// Brain floating point (bf16)
    BFloat16,
    /// Tensor float 32 (TF32) for NVIDIA Ampere+
    TensorFloat32,
    /// Automatic selection based on hardware
    Auto,
}

impl Default for PrecisionMode {
    fn default() -> Self {
        PrecisionMode::Auto
    }
}

impl fmt::Display for PrecisionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrecisionMode::Full => write!(f, "Full (f64)"),
            PrecisionMode::Single => write!(f, "Single (f32)"),
            PrecisionMode::Half => write!(f, "Half (f16)"),
            PrecisionMode::Mixed => write!(f, "Mixed (f16/f32)"),
            PrecisionMode::BFloat16 => write!(f, "BFloat16"),
            PrecisionMode::TensorFloat32 => write!(f, "TF32"),
            PrecisionMode::Auto => write!(f, "Auto"),
        }
    }
}

/// Tensor core configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorCoreConfig {
    /// Enable tensor cores if available
    pub enabled: bool,
    /// Precision mode
    pub precision: PrecisionMode,
    /// Tile size for tensor core operations (M, N, K)
    pub tile_size: (usize, usize, usize),
    /// Use structured sparsity if available (NVIDIA Ampere+)
    pub use_sparsity: bool,
    /// Sparsity ratio (e.g., 0.5 for 2:4 sparsity)
    pub sparsity_ratio: f64,
    /// Enable automatic precision scaling
    pub auto_scale: bool,
    /// Loss scaling factor for mixed precision training
    pub loss_scale: f64,
}

impl Default for TensorCoreConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            precision: PrecisionMode::Auto,
            tile_size: (16, 16, 16),
            use_sparsity: false,
            sparsity_ratio: 0.5,
            auto_scale: true,
            loss_scale: 1.0,
        }
    }
}

/// Tensor core capabilities detection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorCoreCapabilities {
    /// Tensor cores available
    pub available: bool,
    /// Supported precision modes
    pub supported_precisions: Vec<PrecisionMode>,
    /// Supported tile sizes
    pub supported_tile_sizes: Vec<(usize, usize, usize)>,
    /// Supports structured sparsity
    pub supports_sparsity: bool,
    /// Peak TOPS (Tera Operations Per Second)
    pub peak_tops: Option<f64>,
    /// Architecture name
    pub architecture: String,
}

impl Default for TensorCoreCapabilities {
    fn default() -> Self {
        Self {
            available: false,
            supported_precisions: vec![PrecisionMode::Single],
            supported_tile_sizes: vec![(16, 16, 16)],
            supports_sparsity: false,
            peak_tops: None,
            architecture: "Unknown".to_string(),
        }
    }
}

/// Tensor core capabilities of a device: always the default, "not available"
///
/// A [`GpuDevice`] does not say which chip it is, and no device runtime is part of this crate that
/// could be asked.
pub fn detect_tensor_core_capabilities(_device: &GpuDevice) -> TensorCoreCapabilities {
    TensorCoreCapabilities::default()
}

// ============================================================================
// Device Selection Strategies
// ============================================================================

/// Advanced device selection strategy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AdvancedDeviceSelection {
    /// Use the first available device
    First,
    /// Use the device with most available memory
    MostMemory,
    /// Use the device with highest compute capability
    HighestCompute,
    /// Use a specific device by ID
    Specific(u32),
    /// Automatic selection based on workload
    Auto,
    /// Use fastest device for current workload (benchmarked)
    Fastest,
    /// Use device with best power efficiency
    MostEfficient,
    /// Round-robin across available devices
    RoundRobin,
    /// Load-balanced across devices based on utilization
    LoadBalanced,
    /// Multi-GPU: use all available GPUs
    MultiGpu {
        /// Maximum number of GPUs to use
        max_gpus: usize,
    },
}

impl Default for AdvancedDeviceSelection {
    fn default() -> Self {
        AdvancedDeviceSelection::Auto
    }
}

impl From<AdvancedDeviceSelection> for DeviceSelection {
    fn from(adv: AdvancedDeviceSelection) -> Self {
        match adv {
            AdvancedDeviceSelection::First => DeviceSelection::First,
            AdvancedDeviceSelection::MostMemory => DeviceSelection::MostMemory,
            AdvancedDeviceSelection::HighestCompute => DeviceSelection::HighestCompute,
            AdvancedDeviceSelection::Specific(id) => DeviceSelection::Specific(id),
            AdvancedDeviceSelection::Auto => DeviceSelection::Auto,
            AdvancedDeviceSelection::Fastest => DeviceSelection::Fastest,
            _ => DeviceSelection::Auto, // Default for advanced strategies
        }
    }
}

/// Device selector for multi-GPU operations
#[derive(Debug)]
pub struct DeviceSelector {
    /// Available devices
    devices: Vec<GpuDevice>,
    /// Selection strategy
    strategy: AdvancedDeviceSelection,
    /// Device utilization tracking
    utilization: HashMap<u32, f64>,
    /// Round-robin counter
    round_robin_idx: usize,
    /// Device benchmark results
    benchmarks: HashMap<u32, DeviceBenchmark>,
}

/// Device benchmark result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceBenchmark {
    /// Device ID
    pub device_id: u32,
    /// Distance computation throughput (GFLOPS)
    pub distance_throughput: f64,
    /// K-means iteration time (ms)
    pub kmeans_time_ms: f64,
    /// Memory bandwidth (GB/s)
    pub memory_bandwidth: f64,
    /// Power consumption (W)
    pub power_consumption: Option<f64>,
    /// Benchmark timestamp
    pub timestamp: std::time::SystemTime,
}

impl DeviceSelector {
    /// Create a new device selector
    pub fn new(strategy: AdvancedDeviceSelection) -> Self {
        Self {
            devices: Vec::new(),
            strategy,
            utilization: HashMap::new(),
            round_robin_idx: 0,
            benchmarks: HashMap::new(),
        }
    }

    /// Add a device to the selector
    pub fn add_device(&mut self, device: GpuDevice) {
        self.utilization.insert(device.device_id, 0.0);
        self.devices.push(device);
    }

    /// Select the best device based on current strategy
    pub fn select_device(&mut self) -> Option<&GpuDevice> {
        if self.devices.is_empty() {
            return None;
        }

        match &self.strategy {
            AdvancedDeviceSelection::First => self.devices.first(),
            AdvancedDeviceSelection::MostMemory => {
                self.devices.iter().max_by_key(|d| d.available_memory)
            }
            AdvancedDeviceSelection::HighestCompute => {
                self.devices.iter().max_by_key(|d| d.compute_units)
            }
            AdvancedDeviceSelection::Specific(id) => {
                self.devices.iter().find(|d| d.device_id == *id)
            }
            AdvancedDeviceSelection::Auto => {
                // Score-based selection
                self.devices.iter().max_by(|a, b| {
                    a.get_device_score()
                        .partial_cmp(&b.get_device_score())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            }
            AdvancedDeviceSelection::Fastest => self
                .best_benchmarked(|benchmark| Some(-benchmark.kmeans_time_ms))
                .or(self.devices.first()),
            AdvancedDeviceSelection::MostEfficient => self
                .best_benchmarked(|benchmark| {
                    benchmark
                        .power_consumption
                        .map(|power| benchmark.distance_throughput / power)
                })
                .or(self.devices.first()),
            AdvancedDeviceSelection::RoundRobin => {
                let idx = self.round_robin_idx % self.devices.len();
                self.round_robin_idx += 1;
                self.devices.get(idx)
            }
            AdvancedDeviceSelection::LoadBalanced => {
                let load = |device: &GpuDevice| {
                    self.utilization
                        .get(&device.device_id)
                        .copied()
                        .unwrap_or(0.0)
                };
                self.devices
                    .iter()
                    .min_by(|a, b| load(a).total_cmp(&load(b)))
            }
            AdvancedDeviceSelection::MultiGpu { max_gpus } => {
                // For multi-GPU, return the first device (caller handles multi-GPU logic)
                self.devices.iter().take(*max_gpus).next()
            }
        }
    }

    /// The device with the highest score among those that have a benchmark with one
    fn best_benchmarked(
        &self,
        score: impl Fn(&DeviceBenchmark) -> Option<f64>,
    ) -> Option<&GpuDevice> {
        self.devices
            .iter()
            .filter_map(|device| {
                let value = score(self.benchmarks.get(&device.device_id)?)?;
                (!value.is_nan()).then_some((device, value))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(device, _)| device)
    }

    /// Update device utilization
    pub fn update_utilization(&mut self, device_id: u32, utilization: f64) {
        self.utilization
            .insert(device_id, utilization.clamp(0.0, 1.0));
    }

    /// Add benchmark result
    pub fn add_benchmark(&mut self, benchmark: DeviceBenchmark) {
        self.benchmarks.insert(benchmark.device_id, benchmark);
    }

    /// Get all devices
    pub fn devices(&self) -> &[GpuDevice] {
        &self.devices
    }

    /// Get current strategy
    pub fn strategy(&self) -> &AdvancedDeviceSelection {
        &self.strategy
    }

    /// Set selection strategy
    pub fn set_strategy(&mut self, strategy: AdvancedDeviceSelection) {
        self.strategy = strategy;
    }
}

// ============================================================================
// GPU Acceleration Configuration
// ============================================================================

/// Comprehensive GPU acceleration configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAccelerationConfig {
    /// Enable GPU acceleration
    pub enabled: bool,
    /// Preferred backend
    pub backend: GpuBackend,
    /// Device selection strategy
    pub device_selection: AdvancedDeviceSelection,
    /// Memory management strategy
    pub memory_strategy: AdvancedMemoryStrategy,
    /// Tensor core configuration
    pub tensor_cores: TensorCoreConfig,
    /// Enable automatic CPU fallback
    pub auto_fallback: bool,
    /// Minimum problem size for GPU acceleration
    pub min_problem_size: usize,
    /// Tile size for blocked algorithms
    pub tile_size: usize,
    /// Enable asynchronous execution
    pub async_execution: bool,
    /// Number of CUDA streams / OpenCL queues
    pub num_streams: usize,
    /// Enable profiling
    pub enable_profiling: bool,
    /// Custom kernel optimizations
    pub kernel_optimizations: KernelOptimizations,
}

impl Default for GpuAccelerationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: GpuBackend::CpuFallback,
            device_selection: AdvancedDeviceSelection::Auto,
            memory_strategy: AdvancedMemoryStrategy::Adaptive,
            tensor_cores: TensorCoreConfig::default(),
            auto_fallback: true,
            min_problem_size: 1000,
            tile_size: 256,
            async_execution: true,
            num_streams: 4,
            enable_profiling: false,
            kernel_optimizations: KernelOptimizations::default(),
        }
    }
}

impl GpuAccelerationConfig {
    /// Create CUDA configuration
    pub fn cuda() -> Self {
        Self {
            backend: GpuBackend::Cuda,
            tensor_cores: TensorCoreConfig {
                enabled: true,
                precision: PrecisionMode::Mixed,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Create OpenCL configuration
    pub fn opencl() -> Self {
        Self {
            backend: GpuBackend::OpenCl,
            tensor_cores: TensorCoreConfig {
                enabled: false,
                precision: PrecisionMode::Single,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Create ROCm configuration
    pub fn rocm() -> Self {
        Self {
            backend: GpuBackend::Rocm,
            tensor_cores: TensorCoreConfig {
                enabled: true,
                precision: PrecisionMode::Mixed,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Create Metal configuration
    pub fn metal() -> Self {
        Self {
            backend: GpuBackend::Metal,
            tensor_cores: TensorCoreConfig {
                enabled: true,
                precision: PrecisionMode::Half,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Create CPU fallback configuration
    pub fn cpu() -> Self {
        Self {
            enabled: false,
            backend: GpuBackend::CpuFallback,
            ..Default::default()
        }
    }

    /// Convert to basic GpuConfig
    pub fn to_basic_config(&self) -> GpuConfig {
        GpuConfig {
            preferred_backend: self.backend,
            device_selection: self.device_selection.clone().into(),
            auto_fallback: self.auto_fallback,
            memory_pool_size: match self.memory_strategy {
                AdvancedMemoryStrategy::Pool { pool_size } => Some(pool_size),
                _ => None,
            },
            optimize_memory: true,
            backend_options: HashMap::new(),
        }
    }
}

/// Kernel optimization settings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelOptimizations {
    /// Use loop unrolling
    pub loop_unrolling: bool,
    /// Use shared memory tiling
    pub shared_memory_tiling: bool,
    /// Use register blocking
    pub register_blocking: bool,
    /// Use vectorized loads (e.g., float4)
    pub vectorized_loads: bool,
    /// Use texture memory for read-only data
    pub texture_memory: bool,
    /// Use constant memory for frequently accessed constants
    pub constant_memory: bool,
    /// Occupancy optimization level (0-3)
    pub occupancy_level: u8,
}

impl Default for KernelOptimizations {
    fn default() -> Self {
        Self {
            loop_unrolling: true,
            shared_memory_tiling: true,
            register_blocking: true,
            vectorized_loads: true,
            texture_memory: false,
            constant_memory: true,
            occupancy_level: 2,
        }
    }
}

// ============================================================================
// GPU Accelerated K-Means
// ============================================================================

/// K-means clustering (Lloyd's algorithm with K-means++ seeds), computed on the CPU
#[derive(Debug)]
pub struct GpuKMeans<F: Float> {
    /// Configuration
    config: GpuAccelerationConfig,
    /// Memory manager
    memory_manager: AdvancedGpuMemoryManager,
    /// Tensor core capabilities
    tensor_caps: TensorCoreCapabilities,
    /// Profiling data
    profiling_data: Vec<ProfilingRecord>,
    /// Phantom data for type
    _phantom: std::marker::PhantomData<F>,
}

/// Profiling record of one operation
#[derive(Debug, Clone)]
pub struct ProfilingRecord {
    /// Operation name
    pub operation: String,
    /// Duration in microseconds
    pub duration_us: u64,
    /// Memory transferred (bytes)
    pub memory_transferred: usize,
    /// Compute operations performed
    pub compute_ops: usize,
    /// Timestamp
    pub timestamp: Instant,
}

/// K-means result
#[derive(Debug, Clone)]
pub struct GpuKMeansResult<F: Float> {
    /// Final centroids
    pub centroids: Array2<F>,
    /// Cluster assignments for each point
    pub labels: Array1<usize>,
    /// Inertia (sum of squared distances to centroids)
    pub inertia: F,
    /// Number of iterations
    pub n_iterations: usize,
    /// Whether converged
    pub converged: bool,
    /// Computation metrics
    pub metrics: KMeansMetrics,
}

/// K-means computation metrics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KMeansMetrics {
    /// Total computation time (ms)
    pub total_time_ms: f64,
    /// Time for distance computation (ms): that of the label assignment, which computes them
    pub distance_time_ms: f64,
    /// Time for centroid update (ms)
    pub centroid_update_time_ms: f64,
    /// Time for label assignment (ms)
    pub label_assignment_time_ms: f64,
    /// Data transfer time (ms), zero because nothing is transferred to a device
    pub transfer_time_ms: f64,
    /// Used GPU acceleration
    pub used_gpu: bool,
    /// Backend used
    pub backend: String,
    /// Memory of centroids, labels and distances (bytes)
    pub memory_used: usize,
    /// Throughput (samples/second)
    pub throughput: f64,
}

impl<F: Float + FromPrimitive + Send + Sync + 'static> GpuKMeans<F> {
    /// Create a K-means computation
    ///
    /// An error if the configuration asks for a device and does not allow the CPU instead of it.
    pub fn new(config: GpuAccelerationConfig) -> Result<Self> {
        if config.enabled && config.backend != GpuBackend::CpuFallback && !config.auto_fallback {
            return Err(ClusteringError::ComputationError(format!(
                "no {} device: scirs2-cluster contains no device runtime",
                config.backend
            )));
        }
        let memory_manager = AdvancedGpuMemoryManager::new(config.memory_strategy, 0);
        Ok(Self {
            config,
            memory_manager,
            tensor_caps: TensorCoreCapabilities::default(),
            profiling_data: Vec::new(),
            _phantom: std::marker::PhantomData,
        })
    }

    /// Fit K-means to data
    ///
    /// The iteration ends when no centroid moves farther than `tol`. The labels are those of the
    /// returned centroids, and the inertia is the sum of the squared distances to them.
    pub fn fit(
        &mut self,
        data: ArrayView2<F>,
        k: usize,
        max_iter: usize,
        tol: F,
    ) -> Result<GpuKMeansResult<F>> {
        let start_time = Instant::now();
        let (n_samples, n_features) = data.dim();
        if k == 0 || k > n_samples {
            return Err(ClusteringError::InvalidInput(format!(
                "k must be between 1 and n_samples ({n_samples}), got {k}"
            )));
        }
        if max_iter == 0 {
            return Err(ClusteringError::InvalidInput(
                "max_iter must be positive".to_string(),
            ));
        }
        if tol.is_nan() || tol < F::zero() {
            return Err(ClusteringError::InvalidInput(
                "tol must not be negative".to_string(),
            ));
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(ClusteringError::InvalidInput(
                "the data contain values which are not finite".to_string(),
            ));
        }

        let operations = n_samples * n_features;
        let mut centroids = self.initialize_centroids(data, k);
        let mut converged = false;
        let mut n_iterations = 0;
        let mut label_time = Duration::ZERO;
        let mut centroid_time = Duration::ZERO;
        while !converged && n_iterations < max_iter {
            n_iterations += 1;
            let start = Instant::now();
            let (mut labels, mut distances) = self.assign_labels(data, centroids.view());
            label_time += self.record("assign_labels", start, operations * k);

            let start = Instant::now();
            let new_centroids = self.update_centroids(data, &mut labels, &mut distances, k);
            centroid_time += self.record("update_centroids", start, operations);

            converged = self.centroid_shift(centroids.view(), new_centroids.view()) <= tol;
            centroids = new_centroids;
        }
        let start = Instant::now();
        let (labels, distances) = self.assign_labels(data, centroids.view());
        label_time += self.record("assign_labels", start, operations * k);
        let inertia = distances.iter().fold(F::zero(), |sum, &x| sum + x);

        let total_time = start_time.elapsed();
        let milliseconds = |time: Duration| time.as_secs_f64() * 1000.0;
        let metrics = KMeansMetrics {
            total_time_ms: milliseconds(total_time),
            distance_time_ms: milliseconds(label_time),
            centroid_update_time_ms: milliseconds(centroid_time),
            label_assignment_time_ms: milliseconds(label_time),
            transfer_time_ms: 0.0,
            used_gpu: false,
            backend: "CPU".to_string(),
            memory_used: (centroids.len() + distances.len()) * std::mem::size_of::<F>()
                + labels.len() * std::mem::size_of::<usize>(),
            throughput: n_samples as f64 / total_time.as_secs_f64(),
        };
        Ok(GpuKMeansResult {
            centroids,
            labels,
            inertia,
            n_iterations,
            converged,
            metrics,
        })
    }

    /// The time since `start`, which is also kept if profiling is enabled
    fn record(&mut self, operation: &str, start: Instant, compute_ops: usize) -> Duration {
        let duration = start.elapsed();
        if self.config.enable_profiling {
            self.profiling_data.push(ProfilingRecord {
                operation: operation.to_string(),
                duration_us: u64::try_from(duration.as_micros()).unwrap_or(u64::MAX),
                memory_transferred: 0,
                compute_ops,
                timestamp: start,
            });
        }
        duration
    }

    /// K-means++: each further centroid is a sample, drawn with a probability proportional to the
    /// squared distance to the centroids so far (Arthur and Vassilvitskii, 2007)
    fn initialize_centroids(&self, data: ArrayView2<F>, k: usize) -> Array2<F> {
        let n_samples = data.nrows();
        let mut centroids = Array2::zeros((k, data.ncols()));
        let mut rng = scirs2_core::random::rng();
        let mut next = RngExt::random_range(&mut rng, 0..n_samples);
        let mut distances = Array1::from_elem(n_samples, F::infinity());
        for i in 0..k {
            centroids.row_mut(i).assign(&data.row(next));
            for (distance, sample) in distances.iter_mut().zip(data.rows()) {
                *distance = distance.min(squared_distance(sample, centroids.row(i)));
            }
            let sum = distances.iter().fold(F::zero(), |sum, &x| sum + x);
            if sum <= F::zero() {
                // Every sample is a centroid already.
                next = RngExt::random_range(&mut rng, 0..n_samples);
                continue;
            }
            let uniform: f64 = RngExt::random_range(&mut rng, 0.0..1.0);
            let threshold = F::from(uniform).unwrap_or_else(F::zero) * sum;
            let mut cumulative = F::zero();
            for (index, &distance) in distances.iter().enumerate() {
                if distance > F::zero() {
                    next = index;
                    cumulative = cumulative + distance;
                    if cumulative > threshold {
                        break;
                    }
                }
            }
        }
        centroids
    }

    /// The nearest centroid of each sample, and the squared distance to it
    fn assign_labels(
        &self,
        data: ArrayView2<F>,
        centroids: ArrayView2<F>,
    ) -> (Array1<usize>, Array1<F>) {
        let mut labels = Array1::zeros(data.nrows());
        let mut distances = Array1::from_elem(data.nrows(), F::infinity());
        for (i, sample) in data.rows().into_iter().enumerate() {
            for (j, centroid) in centroids.rows().into_iter().enumerate() {
                let distance = squared_distance(sample, centroid);
                if distance < distances[i] {
                    distances[i] = distance;
                    labels[i] = j;
                }
            }
        }
        (labels, distances)
    }

    /// The means of the clusters
    ///
    /// An empty cluster has no mean. It gets the sample that is farthest from its centroid, which
    /// lowers the inertia.
    fn update_centroids(
        &self,
        data: ArrayView2<F>,
        labels: &mut Array1<usize>,
        distances: &mut Array1<F>,
        k: usize,
    ) -> Array2<F> {
        let mut counts = vec![0usize; k];
        for &label in labels.iter() {
            counts[label] += 1;
        }
        for cluster in 0..k {
            if counts[cluster] > 0 {
                continue;
            }
            let mut farthest: Option<usize> = None;
            for i in 0..labels.len() {
                if counts[labels[i]] > 1 && farthest.is_none_or(|f| distances[i] > distances[f]) {
                    farthest = Some(i);
                }
            }
            if let Some(i) = farthest {
                counts[labels[i]] -= 1;
                counts[cluster] = 1;
                labels[i] = cluster;
                distances[i] = F::zero();
            }
        }

        let mut centroids = Array2::zeros((k, data.ncols()));
        for (sample, &label) in data.rows().into_iter().zip(labels.iter()) {
            for (sum, &x) in centroids.row_mut(label).iter_mut().zip(sample) {
                *sum = *sum + x;
            }
        }
        for (mut centroid, &count) in centroids.rows_mut().into_iter().zip(&counts) {
            let count = F::from(count).unwrap_or_else(F::one);
            centroid.mapv_inplace(|sum| sum / count);
        }
        centroids
    }

    /// The largest distance between an old and a new centroid
    fn centroid_shift(&self, old: ArrayView2<F>, new: ArrayView2<F>) -> F {
        old.rows()
            .into_iter()
            .zip(new.rows())
            .map(|(a, b)| squared_distance(a, b).sqrt())
            .fold(F::zero(), F::max)
    }

    /// Get configuration
    pub fn config(&self) -> &GpuAccelerationConfig {
        &self.config
    }

    /// Check if GPU is available: never, since no device runtime is part of this crate
    pub fn is_gpu_available(&self) -> bool {
        false
    }

    /// Get tensor core capabilities
    pub fn tensor_core_capabilities(&self) -> &TensorCoreCapabilities {
        &self.tensor_caps
    }

    /// Statistics of device memory: all zero, since none is used
    pub fn memory_stats(&self) -> &MemoryUsageStats {
        self.memory_manager.get_stats()
    }

    /// The operations so far, if `enable_profiling` is set
    pub fn profiling_data(&self) -> &[ProfilingRecord] {
        &self.profiling_data
    }
}

fn squared_distance<F: Float>(a: ArrayView1<F>, b: ArrayView1<F>) -> F {
    a.iter()
        .zip(b.iter())
        .fold(F::zero(), |sum, (&x, &y)| sum + (x - y) * (x - y))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_advanced_memory_strategy_display() {
        assert_eq!(
            AdvancedMemoryStrategy::Conservative.to_string(),
            "Conservative"
        );
        assert_eq!(
            AdvancedMemoryStrategy::Streaming {
                chunk_size: 1024 * 1024
            }
            .to_string(),
            "Streaming(1MB)"
        );
    }

    #[test]
    fn test_advanced_memory_manager_creation() {
        let manager = AdvancedGpuMemoryManager::new(
            AdvancedMemoryStrategy::Adaptive,
            4 * 1024 * 1024 * 1024, // 4GB
        );
        assert_eq!(manager.strategy(), AdvancedMemoryStrategy::Adaptive);
    }

    #[test]
    fn test_advanced_memory_allocation() {
        let mut manager = AdvancedGpuMemoryManager::new(
            AdvancedMemoryStrategy::Conservative,
            1024 * 1024 * 1024, // 1GB
        );

        let result = manager.allocate(1024);
        assert!(result.is_ok());

        let stats = manager.get_stats();
        assert_eq!(stats.total_allocations, 1);
        assert_eq!(stats.successful_allocations, 1);
    }

    #[test]
    fn test_precision_mode_display() {
        assert_eq!(PrecisionMode::Mixed.to_string(), "Mixed (f16/f32)");
        assert_eq!(PrecisionMode::TensorFloat32.to_string(), "TF32");
    }

    #[test]
    fn test_tensor_core_config_default() {
        let config = TensorCoreConfig::default();
        assert!(config.enabled);
        assert_eq!(config.precision, PrecisionMode::Auto);
        assert!(config.auto_scale);
    }

    #[test]
    fn test_device_selector_creation() {
        let selector = DeviceSelector::new(AdvancedDeviceSelection::Auto);
        assert!(selector.devices().is_empty());
    }

    #[test]
    fn test_device_selector_add_device() {
        let mut selector = DeviceSelector::new(AdvancedDeviceSelection::MostMemory);

        let device = GpuDevice::new(
            0,
            "Test GPU".to_string(),
            8_000_000_000,
            6_000_000_000,
            "1.0".to_string(),
            1024,
            GpuBackend::Cuda,
            true,
        );

        selector.add_device(device);
        assert_eq!(selector.devices().len(), 1);
    }

    #[test]
    fn test_gpu_acceleration_config_default() {
        let config = GpuAccelerationConfig::default();
        assert!(config.enabled);
        assert!(config.auto_fallback);
    }

    #[test]
    fn test_gpu_acceleration_config_cuda() {
        let config = GpuAccelerationConfig::cuda();
        assert_eq!(config.backend, GpuBackend::Cuda);
        assert!(config.tensor_cores.enabled);
    }

    #[test]
    fn test_gpu_kmeans_creation() {
        let config = GpuAccelerationConfig::cpu();
        let kmeans = GpuKMeans::<f64>::new(config);
        assert!(kmeans.is_ok());
    }

    #[test]
    fn test_gpu_kmeans_fit_cpu_fallback() {
        let config = GpuAccelerationConfig::cpu();
        let mut kmeans = GpuKMeans::<f64>::new(config).expect("Failed to create GpuKMeans");

        // Create test data with two clear clusters
        let data = Array2::from_shape_vec(
            (6, 2),
            vec![1.0, 2.0, 1.2, 1.8, 0.8, 1.9, 4.0, 5.0, 4.2, 4.8, 3.9, 5.1],
        )
        .expect("Failed to create test data");

        let result = kmeans.fit(data.view(), 2, 100, 1e-4);
        assert!(result.is_ok());

        let result = result.expect("Failed to fit");
        assert_eq!(result.centroids.nrows(), 2);
        assert_eq!(result.labels.len(), 6);
        assert!(!result.metrics.used_gpu);
        // 0.1 within the first cluster and 0.28/3 within the second
        assert!((result.inertia - 0.58 / 3.0).abs() < 1e-14);
        assert_eq!(result.labels[0], result.labels[2]);
        assert_ne!(result.labels[0], result.labels[3]);
    }

    #[test]
    fn labels_and_inertia_belong_to_the_centroids() {
        let data = Array2::from_shape_fn((60, 2), |(i, j)| {
            ((i * 37 + j * 11 + i * i * 5) % 101) as f64
        });
        let mut kmeans = GpuKMeans::new(GpuAccelerationConfig {
            enable_profiling: true,
            ..GpuAccelerationConfig::cuda()
        })
        .expect("falls back");
        assert!(!kmeans.is_gpu_available());
        // One iteration, so that the centroids have just moved.
        let result = kmeans.fit(data.view(), 7, 1, 0.0).expect("fit");
        assert!(!result.metrics.used_gpu);
        assert_eq!(result.metrics.backend, "CPU");
        assert_eq!(kmeans.profiling_data().len(), 3);
        let mut inertia = 0.0;
        for (sample, &label) in data.rows().into_iter().zip(&result.labels) {
            let distances: Vec<f64> = result
                .centroids
                .rows()
                .into_iter()
                .map(|centroid| squared_distance(sample, centroid))
                .collect();
            assert!(distances.iter().all(|&d| d >= distances[label]));
            inertia += distances[label];
        }
        assert!((result.inertia - inertia).abs() < 1e-9 * inertia);
    }

    #[test]
    fn an_empty_cluster_gets_the_farthest_sample() {
        let kmeans = GpuKMeans::<f64>::new(GpuAccelerationConfig::cpu()).expect("created");
        let data = Array2::from_shape_vec((4, 1), vec![10.0, 11.0, 12.0, 19.0]).expect("shape");
        let mut labels = Array1::zeros(4);
        let mut distances = Array1::from_vec(vec![9.0, 4.0, 1.0, 36.0]);
        // The mean of no samples was the origin.
        let centroids = kmeans.update_centroids(data.view(), &mut labels, &mut distances, 2);
        assert_eq!(centroids[[0, 0]], 11.0);
        assert_eq!(centroids[[1, 0]], 19.0);
    }

    #[test]
    fn kmeans_refuses_what_it_cannot_do() {
        let config = GpuAccelerationConfig {
            auto_fallback: false,
            ..GpuAccelerationConfig::cuda()
        };
        assert!(GpuKMeans::<f64>::new(config).is_err());
        let mut kmeans = GpuKMeans::<f64>::new(GpuAccelerationConfig::cpu()).expect("created");
        let mut data = Array2::from_shape_fn((4, 1), |(i, _)| i as f64);
        assert!(kmeans.fit(data.view(), 5, 10, 0.0).is_err());
        assert!(kmeans.fit(data.view(), 2, 0, 0.0).is_err());
        assert!(kmeans.fit(data.view(), 2, 10, f64::NAN).is_err());
        data[[1, 0]] = f64::NAN;
        assert!(kmeans.fit(data.view(), 2, 10, 0.0).is_err());
        let same = Array2::from_elem((4, 1), 3.0);
        let result = kmeans.fit(same.view(), 2, 10, 0.0).expect("fit");
        assert_eq!(result.inertia, 0.0);
        assert!(result.centroids.iter().all(|&x| x == 3.0));
    }

    #[test]
    fn the_available_memory_is_a_limit() {
        for strategy in [
            AdvancedMemoryStrategy::Conservative,
            AdvancedMemoryStrategy::Aggressive,
            AdvancedMemoryStrategy::Adaptive,
            AdvancedMemoryStrategy::Unified,
            AdvancedMemoryStrategy::Pool { pool_size: 1 << 20 },
        ] {
            let mut manager = AdvancedGpuMemoryManager::new(strategy, 1024);
            let first = manager.allocate(500).expect("fits");
            let second = manager.allocate(512).expect("fits");
            assert!(manager.allocate(1).is_err(), "{strategy}");
            let stats = manager.get_stats();
            assert_eq!((stats.failed_allocations, stats.efficiency), (1, 2.0 / 3.0));
            assert_eq!(stats.current_bytes_in_use, 1024);
            manager.deallocate(first).expect("returned");
            manager.deallocate(second).expect("returned");
            assert_eq!(manager.get_stats().current_bytes_in_use, 0);
        }
        let mut manager = AdvancedGpuMemoryManager::new(
            AdvancedMemoryStrategy::Streaming { chunk_size: 256 },
            512,
        );
        let block = manager.allocate(10_000).expect("a chunk");
        assert_eq!(block.size, 256);
        assert_eq!(manager.get_stats().current_bytes_in_use, 256);
    }

    #[test]
    fn measurements_of_other_devices_do_not_matter() {
        let device = |id| {
            GpuDevice::new(
                id,
                format!("{id}"),
                0,
                0,
                String::new(),
                1,
                GpuBackend::Cuda,
                true,
            )
        };
        let benchmark = |id, time, power| DeviceBenchmark {
            device_id: id,
            distance_throughput: 100.0,
            kmeans_time_ms: time,
            memory_bandwidth: 0.0,
            power_consumption: power,
            timestamp: std::time::SystemTime::now(),
        };
        let mut selector = DeviceSelector::new(AdvancedDeviceSelection::Fastest);
        for id in 0..3 {
            selector.add_device(device(id));
        }
        selector.add_benchmark(benchmark(1, 3.0, None));
        selector.add_benchmark(benchmark(2, 2.0, None));
        selector.add_benchmark(benchmark(7, 1.0, None));
        let mut chosen = |strategy, selector: &mut DeviceSelector| {
            selector.set_strategy(strategy);
            selector.select_device().map(|device| device.device_id)
        };
        assert_eq!(
            chosen(AdvancedDeviceSelection::Fastest, &mut selector),
            Some(2)
        );
        // Nobody measured the power.
        assert_eq!(
            chosen(AdvancedDeviceSelection::MostEfficient, &mut selector),
            Some(0)
        );
        selector.add_benchmark(benchmark(1, 3.0, Some(50.0)));
        assert_eq!(
            chosen(AdvancedDeviceSelection::MostEfficient, &mut selector),
            Some(1)
        );
        selector.update_utilization(0, 0.5);
        selector.update_utilization(1, 0.25);
        selector.update_utilization(2, 0.5);
        selector.update_utilization(7, 0.0);
        assert_eq!(
            chosen(AdvancedDeviceSelection::LoadBalanced, &mut selector),
            Some(1)
        );
    }

    #[test]
    fn test_gpu_kmeans_convergence() {
        let config = GpuAccelerationConfig::cpu();
        let mut kmeans = GpuKMeans::<f64>::new(config).expect("Failed to create GpuKMeans");

        // Well-separated clusters should converge quickly
        let data = Array2::from_shape_vec(
            (8, 2),
            vec![
                0.0, 0.0, 0.1, 0.1, 0.0, 0.1, 0.1, 0.0, 10.0, 10.0, 10.1, 10.1, 10.0, 10.1, 10.1,
                10.0,
            ],
        )
        .expect("Failed to create test data");

        let result = kmeans.fit(data.view(), 2, 100, 1e-6);
        assert!(result.is_ok());

        let result = result.expect("Failed to fit");
        assert!(result.converged);
        assert!(result.n_iterations < 50);
    }

    #[test]
    fn test_memory_usage_stats() {
        let mut manager =
            AdvancedGpuMemoryManager::new(AdvancedMemoryStrategy::Aggressive, 1024 * 1024 * 1024);

        // Multiple allocations
        for _ in 0..5 {
            let _ = manager.allocate(1024);
        }

        let stats = manager.get_stats();
        assert_eq!(stats.total_allocations, 5);
        assert!(stats.efficiency > 0.0);
    }

    #[test]
    fn test_kernel_optimizations_default() {
        let opts = KernelOptimizations::default();
        assert!(opts.loop_unrolling);
        assert!(opts.shared_memory_tiling);
        assert_eq!(opts.occupancy_level, 2);
    }

    #[test]
    fn test_detect_tensor_core_capabilities() {
        let cuda_device = GpuDevice::new(
            0,
            "CUDA Device".to_string(),
            8_000_000_000,
            6_000_000_000,
            "8.0".to_string(),
            1024,
            GpuBackend::Cuda,
            true,
        );

        let caps = detect_tensor_core_capabilities(&cuda_device);
        assert!(!caps.available);
        assert!(caps.peak_tops.is_none());
    }

    #[test]
    fn test_profiling_record_creation() {
        let record = ProfilingRecord {
            operation: "distance_compute".to_string(),
            duration_us: 1000,
            memory_transferred: 1024 * 1024,
            compute_ops: 1000000,
            timestamp: Instant::now(),
        };

        assert_eq!(record.operation, "distance_compute");
        assert_eq!(record.duration_us, 1000);
    }
}
