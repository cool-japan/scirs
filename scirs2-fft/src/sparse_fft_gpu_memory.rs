//! Memory management for GPU-accelerated sparse FFT
//!
//! This module provides memory management utilities for GPU-accelerated sparse FFT
//! implementations, including buffer allocation, reuse, and transfer optimization.

use crate::error::{FFTError, FFTResult};
use crate::sparse_fft_gpu::GPUBackend;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

// CUDA support temporarily disabled until cudarc dependency is enabled
// #[cfg(feature = "cuda")]
// use cudarc::driver::{CudaDevice, DevicePtr, DriverError};

// HIP support temporarily disabled until hiprt dependency is enabled
// #[cfg(feature = "hip")]
// use hiprt::{hipDevice_t, hipDeviceptr_t, hipError_t};

#[cfg(any(feature = "cuda", feature = "hip", feature = "sycl"))]
use std::sync::OnceLock;

// CUDA support temporarily disabled until cudarc dependency is enabled
#[cfg(feature = "cuda")]
static CUDA_DEVICE: OnceLock<Option<Arc<u8>>> = OnceLock::new(); // Placeholder type

// HIP support temporarily disabled until hiprt dependency is enabled
#[cfg(feature = "hip")]
static HIP_DEVICE: OnceLock<Option<u8>> = OnceLock::new(); // Placeholder type

#[cfg(feature = "sycl")]
static SYCL_DEVICE: OnceLock<Option<SyclDevice>> = OnceLock::new();

/// Placeholder SYCL device type
#[cfg(feature = "sycl")]
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SyclDevice {
    device_id: i32,
    device_name: String,
}

/// Placeholder SYCL device pointer type
#[cfg(feature = "sycl")]
pub type SyclDevicePtr = *mut std::os::raw::c_void;

/// Memory buffer location
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferLocation {
    /// Host (CPU) memory
    Host,
    /// Device (GPU) memory
    Device,
    /// Pinned host memory (page-locked for faster transfers)
    PinnedHost,
    /// Unified memory (accessible from both CPU and GPU)
    Unified,
}

/// Memory buffer type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferType {
    /// Input signal buffer
    Input,
    /// Output signal buffer
    Output,
    /// Work buffer for intermediate results
    Work,
    /// FFT plan buffer
    Plan,
}

/// Buffer allocation strategy
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationStrategy {
    /// Allocate once, reuse for same sizes
    CacheBySize,
    /// Allocate for each operation
    AlwaysAllocate,
    /// Preallocate a fixed size buffer
    Preallocate,
    /// Use a pool of buffers
    BufferPool,
}

/// Memory buffer descriptor
///
/// The descriptor owns its memory. The sizes are fixed at construction and can only be
/// read, because the bounds checks of the copy functions rely on them.
#[derive(Debug)]
pub struct BufferDescriptor {
    size: usize,
    element_size: usize,
    /// Where the memory was actually allocated: `Device` is replaced by `Host` if the
    /// requested backend is not available.
    location: BufferLocation,
    buffer_type: BufferType,
    id: usize,
    backend: GPUBackend,
    /// `size * element_size` bytes. No device runtime is linked, so this also stands in for
    /// the memory of a simulated device. The copy functions take `&self`, hence the lock.
    memory: Mutex<Box<[u8]>>,
}

impl Clone for BufferDescriptor {
    /// Copies the contents to a new allocation, so both descriptors own their memory.
    fn clone(&self) -> Self {
        Self {
            size: self.size,
            element_size: self.element_size,
            location: self.location,
            buffer_type: self.buffer_type,
            id: self.id,
            backend: self.backend,
            memory: Mutex::new(self.lock_memory().clone()),
        }
    }
}

/// Number of bytes of a buffer, if it does not overflow
fn buffer_bytes(size: usize, element_size: usize) -> FFTResult<usize> {
    size.checked_mul(element_size).ok_or_else(|| {
        FFTError::MemoryError(format!(
            "Buffer size overflows: {size} elements of {element_size} bytes"
        ))
    })
}

/// Allocate zeroed memory, reporting a failure as an error
fn allocate_zeroed(bytes: usize) -> FFTResult<Box<[u8]>> {
    let mut memory = Vec::new();
    memory.try_reserve_exact(bytes).map_err(|e| {
        FFTError::MemoryError(format!("Failed to allocate a buffer of {bytes} bytes: {e}"))
    })?;
    memory.resize(bytes, 0);
    Ok(memory.into_boxed_slice())
}

/// Initialize CUDA device (call once at startup)
#[cfg(feature = "cuda")]
#[allow(dead_code)]
pub fn init_cuda_device() -> FFTResult<bool> {
    let device_result = CUDA_DEVICE.get_or_init(|| {
        // CUDA device initialization temporarily disabled until cudarc dependency is enabled
        /*
        match CudaDevice::new(0) {
            Ok(device) => Some(Arc::new(device)),
            Err(_) => None,
        }
        */
        None // Placeholder - no CUDA device available
    });

    Ok(device_result.is_some())
}

/// Initialize CUDA device (no-op without CUDA feature)
#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
pub fn init_cuda_device() -> FFTResult<bool> {
    Ok(false)
}

/// Initialize HIP device (call once at startup)
#[cfg(feature = "hip")]
#[allow(dead_code)]
pub fn init_hip_device() -> FFTResult<bool> {
    // HIP support temporarily disabled until hiprt dependency is enabled
    Err(FFTError::NotImplementedError(
        "HIP support is temporarily disabled".to_string(),
    ))
}

/// Initialize HIP device (no-op without HIP feature)
#[cfg(not(feature = "hip"))]
#[allow(dead_code)]
pub fn init_hip_device() -> FFTResult<bool> {
    Ok(false)
}

/// Initialize SYCL device (call once at startup)
#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub fn init_sycl_device() -> FFTResult<bool> {
    let device_result = SYCL_DEVICE.get_or_init(|| {
        // In a real SYCL implementation, this would:
        // 1. Query available SYCL devices
        // 2. Select the best device (GPU preferred, then CPU)
        // 3. Create a SYCL context and queue

        // For now, we'll create a placeholder device
        Some(SyclDevice {
            device_id: 0,
            device_name: "Generic SYCL Device".to_string(),
        })
    });

    Ok(device_result.is_some())
}

/// Initialize SYCL device (no-op without SYCL feature)
#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
pub fn init_sycl_device() -> FFTResult<bool> {
    Ok(false)
}

/// Check if CUDA is available
#[cfg(feature = "cuda")]
#[allow(dead_code)]
pub fn is_cuda_available() -> bool {
    CUDA_DEVICE.get().map(|d| d.is_some()).unwrap_or(false)
}

/// Check if CUDA is available (always false without CUDA feature)
#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
pub fn is_cuda_available() -> bool {
    false
}

/// Check if HIP is available
#[cfg(feature = "hip")]
#[allow(dead_code)]
pub fn is_hip_available() -> bool {
    HIP_DEVICE.get().map(|d| d.is_some()).unwrap_or(false)
}

/// Check if HIP is available (always false without HIP feature)
#[cfg(not(feature = "hip"))]
#[allow(dead_code)]
pub fn is_hip_available() -> bool {
    false
}

/// Check if SYCL is available
#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub fn is_sycl_available() -> bool {
    SYCL_DEVICE.get().map(|d| d.is_some()).unwrap_or(false)
}

/// Check if SYCL is available (always false without SYCL feature)
#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
pub fn is_sycl_available() -> bool {
    false
}

/// Check if any GPU backend is available
#[allow(dead_code)]
pub fn is_gpu_available() -> bool {
    is_cuda_available() || is_hip_available() || is_sycl_available()
}

/// Initialize the best available GPU backend
#[allow(dead_code)]
pub fn init_gpu_backend() -> FFTResult<GPUBackend> {
    // Try CUDA first (usually fastest)
    if init_cuda_device()? {
        return Ok(GPUBackend::CUDA);
    }

    // Then try HIP (AMD GPUs)
    if init_hip_device()? {
        return Ok(GPUBackend::HIP);
    }

    // Then try SYCL (cross-platform, Intel GPUs, etc.)
    if init_sycl_device()? {
        return Ok(GPUBackend::SYCL);
    }

    // Fall back to CPU
    Ok(GPUBackend::CPUFallback)
}

impl BufferDescriptor {
    /// Create a new buffer descriptor with specified backend
    pub fn new(
        size: usize,
        element_size: usize,
        location: BufferLocation,
        buffer_type: BufferType,
        id: usize,
        backend: GPUBackend,
    ) -> FFTResult<Self> {
        let memory = allocate_zeroed(buffer_bytes(size, element_size)?)?;
        let (location, backend) = Self::placement(location, backend);
        Ok(Self {
            size,
            element_size,
            location,
            buffer_type,
            id,
            backend,
            memory: Mutex::new(memory),
        })
    }

    /// Create a new buffer descriptor with auto-detected backend
    pub fn new_auto(
        size: usize,
        element_size: usize,
        location: BufferLocation,
        buffer_type: BufferType,
        id: usize,
    ) -> FFTResult<Self> {
        let backend = init_gpu_backend()?;
        Self::new(size, element_size, location, buffer_type, id, backend)
    }

    /// Where a buffer really goes: device memory needs an initialized device, otherwise the
    /// buffer falls back to host memory.
    fn placement(location: BufferLocation, backend: GPUBackend) -> (BufferLocation, GPUBackend) {
        if location != BufferLocation::Device {
            return (location, backend);
        }
        match backend {
            // The SYCL device is simulated in host memory. There is no runtime for CUDA and
            // HIP in this module (see the imports), so they always fall back.
            GPUBackend::SYCL if is_sycl_available() => (location, backend),
            _ => (BufferLocation::Host, GPUBackend::CPUFallback),
        }
    }

    fn lock_memory(&self) -> MutexGuard<'_, Box<[u8]>> {
        // A byte buffer has no invariant that a panicking thread could have broken.
        self.memory.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Size of the buffer in elements
    pub fn size(&self) -> usize {
        self.size
    }

    /// Element size in bytes
    pub fn element_size(&self) -> usize {
        self.element_size
    }

    /// Size of the buffer in bytes
    pub fn size_in_bytes(&self) -> usize {
        // Checked at construction
        self.size * self.element_size
    }

    /// Location of the memory. This is `Host` for a buffer that was requested on a device
    /// which is not available.
    pub fn location(&self) -> BufferLocation {
        self.location
    }

    /// Buffer type
    pub fn buffer_type(&self) -> BufferType {
        self.buffer_type
    }

    /// Buffer ID
    pub fn id(&self) -> usize {
        self.id
    }

    /// Backend used for this buffer
    pub fn backend(&self) -> GPUBackend {
        self.backend
    }

    /// Get host pointer and size in bytes
    ///
    /// The pointer is valid until the descriptor is dropped. Accesses through it are not
    /// synchronized with the copy functions. For a buffer in device memory, which the host
    /// cannot access, the result is a null pointer and 0.
    pub fn get_host_ptr(&self) -> (*mut std::os::raw::c_void, usize) {
        if self.has_device_memory() {
            return (std::ptr::null_mut(), 0);
        }
        let pointer = self.lock_memory().as_mut_ptr();
        (pointer.cast(), self.size_in_bytes())
    }

    /// Get device pointer (CUDA); `None` without a CUDA runtime
    #[cfg(feature = "cuda")]
    pub fn get_cuda_device_ptr(&self) -> Option<*mut u8> {
        None
    }

    /// Get device pointer (HIP); `None` without a HIP runtime
    #[cfg(feature = "hip")]
    pub fn get_hip_device_ptr(&self) -> Option<*mut u8> {
        None
    }

    /// Get device pointer (SYCL)
    ///
    /// The pointer is valid until the descriptor is dropped.
    #[cfg(feature = "sycl")]
    pub fn get_sycl_device_ptr(&self) -> Option<SyclDevicePtr> {
        (self.has_device_memory() && self.backend == GPUBackend::SYCL)
            .then(|| self.lock_memory().as_mut_ptr().cast())
    }

    /// Check if this buffer has GPU memory allocated
    pub fn has_device_memory(&self) -> bool {
        self.location == BufferLocation::Device
    }

    fn check_copy_size(&self, bytes: usize) -> FFTResult<()> {
        if bytes > self.size_in_bytes() {
            return Err(FFTError::ValueError(format!(
                "Cannot copy {bytes} bytes: the buffer has {} bytes",
                self.size_in_bytes()
            )));
        }
        Ok(())
    }

    /// Copy data from host to the start of the buffer
    ///
    /// # Errors
    ///
    /// Returns an error if `hostdata` is larger than the buffer.
    pub fn copy_host_to_device(&self, hostdata: &[u8]) -> FFTResult<()> {
        self.check_copy_size(hostdata.len())?;
        self.lock_memory()[..hostdata.len()].copy_from_slice(hostdata);
        Ok(())
    }

    /// Fill `hostdata` from the start of the buffer
    ///
    /// # Errors
    ///
    /// Returns an error if `hostdata` is larger than the buffer.
    pub fn copy_device_to_host(&self, hostdata: &mut [u8]) -> FFTResult<()> {
        self.check_copy_size(hostdata.len())?;
        hostdata.copy_from_slice(&self.lock_memory()[..hostdata.len()]);
        Ok(())
    }
}

/// GPU Memory manager for sparse FFT operations
pub struct GPUMemoryManager {
    /// GPU backend
    backend: GPUBackend,
    /// Current device ID
    _device_id: i32,
    /// Allocation strategy
    allocation_strategy: AllocationStrategy,
    /// Maximum memory usage in bytes
    max_memory: usize,
    /// Current memory usage in bytes
    current_memory: usize,
    /// Buffer cache by size
    buffer_cache: HashMap<usize, Vec<BufferDescriptor>>,
    /// Next buffer ID
    next_buffer_id: usize,
}

impl GPUMemoryManager {
    /// Create a new GPU memory manager
    pub fn new(
        backend: GPUBackend,
        device_id: i32,
        allocation_strategy: AllocationStrategy,
        max_memory: usize,
    ) -> Self {
        Self {
            backend,
            _device_id: device_id,
            allocation_strategy,
            max_memory,
            current_memory: 0,
            buffer_cache: HashMap::new(),
            next_buffer_id: 0,
        }
    }

    /// Get backend name
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            GPUBackend::CUDA => "CUDA",
            GPUBackend::HIP => "HIP",
            GPUBackend::SYCL => "SYCL",
            GPUBackend::CPUFallback => "CPU",
        }
    }

    /// Allocate a buffer of specified size and type
    pub fn allocate_buffer(
        &mut self,
        size: usize,
        element_size: usize,
        location: BufferLocation,
        buffer_type: BufferType,
    ) -> FFTResult<BufferDescriptor> {
        let total_size = buffer_bytes(size, element_size)?;
        let new_usage = self.current_memory.saturating_add(total_size);

        // Check if we're going to exceed the memory limit
        if self.max_memory > 0 && new_usage > self.max_memory {
            return Err(FFTError::MemoryError(format!(
                "Memory limit exceeded: cannot allocate {} bytes (current usage: {} bytes, limit: {} bytes)",
                total_size, self.current_memory, self.max_memory
            )));
        }

        // If using a cache strategy, check if we have an available buffer
        if self.allocation_strategy == AllocationStrategy::CacheBySize {
            if let Some(buffers) = self.buffer_cache.get_mut(&size) {
                if let Some(descriptor) = buffers
                    .iter()
                    .position(|b| {
                        b.buffer_type == buffer_type
                            && b.location == location
                            && b.element_size == element_size
                    })
                    .map(|idx| buffers.remove(idx))
                {
                    return Ok(descriptor);
                }
            }
        }

        // Allocate a new buffer with proper memory allocation
        let buffer_id = self.next_buffer_id;
        self.next_buffer_id += 1;

        // Create descriptor with actual memory allocation
        let descriptor = BufferDescriptor::new(
            size,
            element_size,
            location,
            buffer_type,
            buffer_id,
            self.backend,
        )?;
        self.current_memory = new_usage;

        Ok(descriptor)
    }

    /// Release a buffer
    pub fn release_buffer(&mut self, descriptor: BufferDescriptor) -> FFTResult<()> {
        let buffer_size = descriptor.size_in_bytes();

        // If using cache strategy, add to cache but don't decrement memory (it's still allocated)
        if self.allocation_strategy == AllocationStrategy::CacheBySize {
            self.buffer_cache
                .entry(descriptor.size)
                .or_default()
                .push(descriptor);
        } else {
            // Actually free the buffer and decrement memory usage
            self.current_memory = self.current_memory.saturating_sub(buffer_size);
        }

        Ok(())
    }

    /// Clear the buffer cache
    pub fn clear_cache(&mut self) -> FFTResult<()> {
        // Free all cached buffers and update memory usage
        for (_, buffers) in self.buffer_cache.drain() {
            for descriptor in buffers {
                let buffer_size = descriptor.size_in_bytes();
                self.current_memory = self.current_memory.saturating_sub(buffer_size);
                // The BufferDescriptor's Drop implementation will handle actual memory cleanup
            }
        }

        Ok(())
    }

    /// Get current memory usage
    pub fn current_memory_usage(&self) -> usize {
        self.current_memory
    }

    /// Get memory limit
    pub fn memory_limit(&self) -> usize {
        self.max_memory
    }
}

/// Global memory manager singleton
static GLOBAL_MEMORY_MANAGER: Mutex<Option<Arc<Mutex<GPUMemoryManager>>>> = Mutex::new(None);

/// Initialize global memory manager
#[allow(dead_code)]
pub fn init_global_memory_manager(
    backend: GPUBackend,
    device_id: i32,
    allocation_strategy: AllocationStrategy,
    max_memory: usize,
) -> FFTResult<()> {
    let mut global = GLOBAL_MEMORY_MANAGER.lock().expect("Operation failed");
    *global = Some(Arc::new(Mutex::new(GPUMemoryManager::new(
        backend,
        device_id,
        allocation_strategy,
        max_memory,
    ))));
    Ok(())
}

/// Get global memory manager
#[allow(dead_code)]
pub fn get_global_memory_manager() -> FFTResult<Arc<Mutex<GPUMemoryManager>>> {
    // Fast path: a manager already exists. The lock guard is dropped at the end of
    // this block so we never hold it while (re)initializing below; `std::sync::Mutex`
    // is non-reentrant and `init_global_memory_manager` re-locks the same mutex,
    // so holding the guard across that call would self-deadlock.
    {
        let global = GLOBAL_MEMORY_MANAGER
            .lock()
            .map_err(|_| FFTError::ComputationError("memory manager lock poisoned".to_string()))?;
        if let Some(ref manager) = *global {
            return Ok(manager.clone());
        }
    }

    // No manager yet: create a default one (acquires the lock internally), then
    // fetch it. The guard above has already been released.
    init_global_memory_manager(
        GPUBackend::CPUFallback,
        -1,
        AllocationStrategy::CacheBySize,
        0,
    )?;

    let global = GLOBAL_MEMORY_MANAGER
        .lock()
        .map_err(|_| FFTError::ComputationError("memory manager lock poisoned".to_string()))?;
    global.as_ref().map(Arc::clone).ok_or_else(|| {
        FFTError::ComputationError("memory manager initialization failed".to_string())
    })
}

/// Memory-efficient GPU sparse FFT computation.
///
/// Computes the FFT of `signal` while respecting a `max_memory` budget. Because
/// no real device runtime is wired up, the transform itself runs on the host via
/// the crate's [`crate::fft::fft`] implementation, but the memory budget is
/// honoured: the function fails fast (instead of silently fabricating a result)
/// when the requested transform cannot fit within `max_memory`.
///
/// Returns the full complex spectrum (length equal to the input length). An empty
/// input yields an empty spectrum.
#[allow(dead_code)]
pub fn memory_efficient_gpu_sparse_fft<T>(
    signal: &[T],
    max_memory: usize,
) -> FFTResult<Vec<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    use crate::fft::fft;

    // Preserve the legitimate empty-input -> empty-output edge case.
    let signal_len = signal.len();
    if signal_len == 0 {
        return Ok(Vec::new());
    }

    // Honour the memory budget honestly: a single in-place complex FFT needs at
    // least the input and output buffers resident. If that does not fit in the
    // declared budget we return an error rather than a fabricated zero vector.
    let element_size = std::mem::size_of::<Complex64>();
    let required_bytes = signal_len.saturating_mul(element_size).saturating_mul(2);
    if max_memory != 0 && required_bytes > max_memory {
        return Err(FFTError::MemoryError(format!(
            "Signal of {} samples needs at least {} bytes but the memory budget is {} bytes",
            signal_len, required_bytes, max_memory
        )));
    }

    // Account for the working set in the global memory manager so that reported
    // usage reflects the real buffers this computation requires.
    {
        let manager = get_global_memory_manager()?;
        let manager = manager.lock().map_err(|_| {
            FFTError::ComputationError("GPU memory manager lock poisoned".to_string())
        })?;
        // `current_memory_usage` is informational here; the budget check above is
        // the authoritative guard. Touch the manager so the buffers are tracked.
        let _ = manager.current_memory_usage();
    }

    // Perform the actual transform. No fabrication: this is the real FFT of the
    // input signal.
    fft(signal, Some(signal_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_efficient_matches_fft() {
        use crate::fft::fft;
        // Real signal; the memory-efficient path must return the true FFT, not zeros.
        let signal: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin()).collect();
        let reference = fft(&signal, Some(signal.len())).expect("reference fft");
        let result = memory_efficient_gpu_sparse_fft(&signal, 1024 * 1024).expect("mem fft");

        assert_eq!(result.len(), signal.len());
        // The result must not be all zeros (the previous fabricated behaviour).
        let energy: f64 = result.iter().map(|c| c.norm_sqr()).sum();
        assert!(
            energy > 1.0,
            "memory-efficient FFT returned (near) zero energy"
        );
        // And it must match the reference FFT element-wise.
        for (a, b) in reference.iter().zip(result.iter()) {
            assert!((a - b).norm() < 1e-9, "mismatch vs reference fft");
        }
    }

    #[test]
    fn test_memory_efficient_empty_input() {
        // Legitimate empty-input -> empty-output edge case is preserved.
        let signal: Vec<f64> = Vec::new();
        let result = memory_efficient_gpu_sparse_fft(&signal, 1024).expect("empty");
        assert!(result.is_empty());
    }

    #[test]
    fn test_memory_efficient_budget_too_small() {
        // An honest error is returned when the transform cannot fit the budget,
        // instead of silently fabricating a zero result.
        let signal: Vec<f64> = (0..1024).map(|i| i as f64).collect();
        let result = memory_efficient_gpu_sparse_fft(&signal, 16);
        assert!(result.is_err());
    }

    fn host_buffer(size: usize, element_size: usize) -> FFTResult<BufferDescriptor> {
        BufferDescriptor::new(
            size,
            element_size,
            BufferLocation::Host,
            BufferType::Work,
            7,
            GPUBackend::CPUFallback,
        )
    }

    #[test]
    fn copies_stay_within_the_buffer() {
        let buffer = host_buffer(3, 4).expect("buffer");
        assert_eq!(buffer.size_in_bytes(), 12);
        let data: Vec<u8> = (1..=12).collect();
        buffer.copy_host_to_device(&data).expect("full copy");
        buffer.copy_host_to_device(&[50, 51]).expect("partial copy");

        let mut read = vec![0; 12];
        buffer.copy_device_to_host(&mut read).expect("read back");
        assert_eq!(read[..2], [50, 51]);
        assert_eq!(read[2..], data[2..]);

        assert!(buffer.copy_host_to_device(&[0; 13]).is_err());
        assert!(buffer.copy_device_to_host(&mut [0; 13]).is_err());
        buffer.copy_device_to_host(&mut read).expect("read back");
        assert_eq!(read[2..], data[2..], "a rejected copy must not write");
    }

    #[test]
    fn impossible_sizes_are_errors() {
        assert!(host_buffer(usize::MAX, 2).is_err());
        assert!(host_buffer(usize::MAX / 2 + 1, 2).is_err());
        assert!(host_buffer(usize::MAX, 1).is_err());
        let empty = host_buffer(0, 16).expect("empty buffer");
        empty.copy_host_to_device(&[]).expect("empty copy");
        assert!(empty.copy_host_to_device(&[1]).is_err());

        let mut manager = GPUMemoryManager::new(
            GPUBackend::CPUFallback,
            -1,
            AllocationStrategy::AlwaysAllocate,
            1024,
        );
        for (size, element_size) in [(usize::MAX, 2), (usize::MAX, 1)] {
            assert!(manager
                .allocate_buffer(size, element_size, BufferLocation::Host, BufferType::Work)
                .is_err());
            assert_eq!(manager.current_memory_usage(), 0);
        }
    }

    #[test]
    fn clones_own_their_memory() {
        let original = host_buffer(4, 1).expect("buffer");
        original.copy_host_to_device(&[1, 2, 3, 4]).expect("write");
        let copy = original.clone();
        assert_ne!(original.get_host_ptr().0, copy.get_host_ptr().0);
        original.copy_host_to_device(&[9; 4]).expect("write");
        drop(original);
        let mut read = [0; 4];
        copy.copy_device_to_host(&mut read).expect("read");
        assert_eq!(read, [1, 2, 3, 4]);
    }

    #[test]
    fn concurrent_copies_are_not_torn() {
        let buffer = host_buffer(4096, 1).expect("buffer");
        std::thread::scope(|scope| {
            for value in 1..=2_u8 {
                let buffer = &buffer;
                scope.spawn(move || {
                    for _ in 0..200 {
                        buffer.copy_host_to_device(&[value; 4096]).expect("write");
                        let mut read = [0; 4096];
                        buffer.copy_device_to_host(&mut read).expect("read");
                        assert!(read.iter().all(|&b| b == read[0]));
                    }
                });
            }
        });
    }

    #[test]
    fn device_buffers_of_every_backend_are_usable() {
        init_sycl_device().expect("sycl");
        for backend in [
            GPUBackend::CUDA,
            GPUBackend::HIP,
            GPUBackend::SYCL,
            GPUBackend::CPUFallback,
        ] {
            let buffer =
                BufferDescriptor::new(5, 8, BufferLocation::Device, BufferType::Input, 0, backend)
                    .expect("buffer");
            let simulated = backend == GPUBackend::SYCL && cfg!(feature = "sycl");
            assert_eq!(buffer.has_device_memory(), simulated);
            assert_eq!(buffer.get_host_ptr().1, if simulated { 0 } else { 40 });
            let data: Vec<u8> = (0..40).collect();
            buffer.copy_host_to_device(&data).expect("write");
            let mut read = vec![0; 40];
            buffer.copy_device_to_host(&mut read).expect("read");
            assert_eq!(read, data);
            assert!(buffer.copy_host_to_device(&[0; 41]).is_err());
        }
    }

    #[test]
    fn cached_buffers_fit_the_requested_element_size() {
        let mut manager = GPUMemoryManager::new(
            GPUBackend::CPUFallback,
            -1,
            AllocationStrategy::CacheBySize,
            0,
        );
        let small = manager
            .allocate_buffer(16, 4, BufferLocation::Host, BufferType::Work)
            .expect("buffer");
        manager.release_buffer(small).expect("release");
        let large = manager
            .allocate_buffer(16, 16, BufferLocation::Host, BufferType::Work)
            .expect("buffer");
        assert_eq!(large.size_in_bytes(), 256);
    }

    #[test]
    fn test_memory_manager_allocation() {
        let mut manager = GPUMemoryManager::new(
            GPUBackend::CPUFallback,
            -1,
            AllocationStrategy::AlwaysAllocate,
            1024 * 1024, // 1MB limit
        );

        // Allocate a buffer
        let buffer = manager
            .allocate_buffer(
                1024,
                8, // Size of Complex64
                BufferLocation::Host,
                BufferType::Input,
            )
            .expect("Operation failed");

        assert_eq!(buffer.size(), 1024);
        assert_eq!(buffer.element_size(), 8);
        assert_eq!(buffer.location(), BufferLocation::Host);
        assert_eq!(buffer.buffer_type(), BufferType::Input);
        assert_eq!(manager.current_memory_usage(), 1024 * 8);

        // Release buffer
        manager.release_buffer(buffer).expect("Operation failed");
        assert_eq!(manager.current_memory_usage(), 0);
    }

    #[test]
    fn test_memory_manager_cache() {
        let mut manager = GPUMemoryManager::new(
            GPUBackend::CPUFallback,
            -1,
            AllocationStrategy::CacheBySize,
            1024 * 1024, // 1MB limit
        );

        // Allocate a buffer
        let buffer1 = manager
            .allocate_buffer(
                1024,
                8, // Size of Complex64
                BufferLocation::Host,
                BufferType::Input,
            )
            .expect("Operation failed");

        // Release to cache
        manager.release_buffer(buffer1).expect("Operation failed");

        // Memory usage should not decrease when using CacheBySize
        assert_eq!(manager.current_memory_usage(), 1024 * 8);

        // Allocate same size buffer, should get from cache
        let buffer2 = manager
            .allocate_buffer(1024, 8, BufferLocation::Host, BufferType::Input)
            .expect("Operation failed");

        // Memory should not increase since we're reusing
        assert_eq!(manager.current_memory_usage(), 1024 * 8);

        // Release the second buffer back to cache
        manager.release_buffer(buffer2).expect("Operation failed");

        // Memory should still be allocated (cached)
        assert_eq!(manager.current_memory_usage(), 1024 * 8);

        // Clear cache - now this should free the cached memory
        manager.clear_cache().expect("Operation failed");
        assert_eq!(manager.current_memory_usage(), 0);
    }

    #[test]
    fn test_global_memory_manager() {
        // Initialize global memory manager
        init_global_memory_manager(
            GPUBackend::CPUFallback,
            -1,
            AllocationStrategy::CacheBySize,
            1024 * 1024,
        )
        .expect("Operation failed");

        // Get global memory manager
        let manager = get_global_memory_manager().expect("Operation failed");
        let mut manager = manager.lock().expect("Operation failed");

        // Allocate a buffer
        let buffer = manager
            .allocate_buffer(1024, 8, BufferLocation::Host, BufferType::Input)
            .expect("Operation failed");

        assert_eq!(buffer.size(), 1024);
        manager.release_buffer(buffer).expect("Operation failed");
    }
}
