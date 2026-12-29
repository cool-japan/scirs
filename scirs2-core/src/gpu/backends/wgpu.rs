//! WebGPU backend implementation for GPU operations
//!
//! This module provides WebGPU-specific implementations for cross-platform GPU operations.

use std::collections::HashMap;
#[cfg(feature = "wgpu")]
// wgpu 26 removed earlier Poll enum; Device::poll exists but Maintain enum not re-exported here; we avoid explicit polling for now.
use std::sync::{Arc, Mutex};

use crate::gpu::{
    F32Operation, GpuBufferImpl, GpuCompilerImpl, GpuContextImpl, GpuError, GpuKernelImpl,
};

#[cfg(feature = "wgpu")]
#[allow(unused_imports)]
use wgpu::{
    util::DeviceExt, Backends, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, ComputePipeline, Device, DeviceDescriptor,
    Features, Instance, InstanceDescriptor, Limits, PowerPreference, Queue, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StorageTextureAccess, TextureFormat,
    TextureSampleType, TextureViewDimension,
};

// Fallback types for when WebGPU is not available
#[cfg(not(feature = "wgpu"))]
type WgpuDevice = *mut std::ffi::c_void;
#[cfg(not(feature = "wgpu"))]
type WgpuQueue = *mut std::ffi::c_void;
#[cfg(not(feature = "wgpu"))]
type WgpuBuffer = *mut std::ffi::c_void;
#[cfg(not(feature = "wgpu"))]
type WgpuComputePipeline = *mut std::ffi::c_void;

/// A compiled WebGPU compute pipeline, containing all state needed to dispatch a compute shader.
///
/// Created by [`try_compile_wgsl`]. On hosts without a GPU adapter this is never constructed
/// and that function returns an error instead.
#[cfg(feature = "wgpu")]
pub struct WgpuComputePipeline {
    /// The underlying wgpu compute pipeline.
    pub pipeline: ComputePipeline,
    /// The bind group layout derived from WGSL source inspection.
    pub bind_group_layout: BindGroupLayout,
    /// Workgroup size extracted from the `@workgroup_size(...)` attribute; defaults to `[64, 1, 1]`.
    pub workgroup_size: [u32; 3],
}

#[cfg(feature = "wgpu")]
// SAFETY: wgpu's `ComputePipeline` and `BindGroupLayout` are `Send + Sync` on all native backends.
unsafe impl Send for WgpuComputePipeline {}
#[cfg(feature = "wgpu")]
unsafe impl Sync for WgpuComputePipeline {}

/// Attempt to compile `source` as a WGSL compute shader and return a [`WgpuComputePipeline`].
///
/// # Errors
/// - Returns an error if no wgpu adapter is available on the host (e.g. headless CI without GPU).
/// - Returns an error if `source` contains invalid WGSL (wgpu panics on truly invalid WGSL;
///   syntactically valid but semantically broken shaders will fail at pipeline creation).
///
/// # Example
/// ```rust,no_run
/// # #[cfg(feature = "wgpu")]
/// # {
/// use scirs2_core::gpu::backends::try_compile_wgsl;
/// let pipeline = try_compile_wgsl(r#"
///     @group(0) @binding(0) var<storage, read_write> out: array<f32>;
///     @compute @workgroup_size(64)
///     fn main(@builtin(global_invocation_id) gid: vec3<u32>) { out[gid.x] = f32(gid.x); }
/// "#).expect("shader compiled");
/// let _ = pipeline;
/// # }
/// ```
#[cfg(feature = "wgpu")]
pub fn try_compile_wgsl(source: &str) -> Result<WgpuComputePipeline, GpuError> {
    let ctx = WebGPUContext::new()?;
    ctx.compile_to_pipeline(source)
}

/// Run a vector-add compute shader end-to-end on the GPU.
///
/// Uploads `a` and `b` to device buffers, dispatches the WGSL kernel, then reads back the result.
/// Returns `Ok(result_vec)` on success. Returns `Err` if no adapter is available.
#[cfg(feature = "wgpu")]
pub fn run_vector_add_wgsl(a: &[f32], b: &[f32]) -> Result<Vec<f32>, GpuError> {
    let ctx = WebGPUContext::new()?;
    ctx.run_vector_add(a, b)
}

// WebGPU shader source templates — used by the kernel registry in kernels/mod.rs
// for the GEMM BLAS kernel (exposed here as a named constant for external use).

/// WGSL source for the GEMM kernel (tiled 8×8 matrix multiply).
///
/// Computes C = alpha * A * B + beta * C where A is M×K, B is K×N, C is M×N.
///
/// Buffers: 0 → matrix_a (read), 1 → matrix_b (read), 2 → matrix_c (read_write)
/// Uniforms: M, N, K, alpha, beta
pub const GEMM_SHADER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> matrix_a: array<f32>;
@group(0) @binding(1) var<storage, read> matrix_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> matrix_c: array<f32>;

struct GemmUniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
};

@group(0) @binding(3) var<uniform> uniforms: GemmUniforms;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    let col = global_id.y;

    if row >= uniforms.M || col >= uniforms.N { return; }

    var sum = 0.0f;
    for (var k = 0u; k < uniforms.K; k++) {
        sum += matrix_a[row * uniforms.K + k] * matrix_b[k * uniforms.N + col];
    }

    let idx = row * uniforms.N + col;
    matrix_c[idx] = uniforms.alpha * sum + uniforms.beta * matrix_c[idx];
}
"#;

/// WGSL source for the `vector_add` kernel: `result = a + b`, elementwise.
///
/// Buffers: 0 → `a` (read), 1 → `b` (read), 2 → `result` (read_write).
/// This is the one kernel [`WebGPUCompiler::compile_typed`] can compile for
/// real by name (`f32` in, `f32` out); anything else must go through
/// [`GpuCompiler::compile`](crate::gpu::GpuCompiler::compile) with real WGSL
/// source, or [`GpuContext::get_kernel`](crate::gpu::GpuContext::get_kernel)
/// for registry-backed named kernels.
const VECTOR_ADD_SHADER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       a      : array<f32>;
@group(0) @binding(1) var<storage, read>       b      : array<f32>;
@group(0) @binding(2) var<storage, read_write> result : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < arrayLength(&result) {
        result[idx] = a[idx] + b[idx];
    }
}
"#;

/// WebGPU context wrapper
pub struct WebGPUContext {
    #[cfg(feature = "wgpu")]
    device: Arc<Device>,
    #[cfg(feature = "wgpu")]
    queue: Arc<Queue>,
    #[cfg(not(feature = "wgpu"))]
    device: Arc<WgpuDevice>,
    #[cfg(not(feature = "wgpu"))]
    queue: Arc<WgpuQueue>,
    /// Pipelines of the operations of `GpuContext`, by their source
    #[cfg(feature = "wgpu")]
    pipelines: Arc<Mutex<HashMap<String, ComputePipeline>>>,
    /// First error of a dispatch, which has no result of its own; `gpu_sync` returns it
    first_error: Arc<Mutex<Option<GpuError>>>,
    memory_pool: Arc<Mutex<WebGPUMemoryPool>>,
}

// WebGPU handles are safe to send between threads when properly synchronized
unsafe impl Send for WebGPUContext {}
unsafe impl Sync for WebGPUContext {}

impl WebGPUContext {
    /// Create a new WebGPU context
    pub fn new() -> Result<Self, GpuError> {
        #[cfg(feature = "wgpu")]
        {
            // Real WebGPU implementation.
            //
            // Restrict to `Backends::PRIMARY` (Vulkan/Metal/DX12/BrowserWebGpu) rather than
            // `Backends::all()`. The secondary GL/GLES backend can appear "compatible" on hosts
            // with a broken or missing Vulkan loader (falling back to a surfaceless EGL context),
            // but that GL context is frequently too limited for wgpu's mandatory internal
            // indirect-dispatch validation pipeline (missing compute/storage-buffer features),
            // so the device comes back already lost. Restricting to PRIMARY makes adapter
            // discovery fail cleanly instead of handing back a device that dies on first use.
            let instance_desc = InstanceDescriptor {
                backends: Backends::PRIMARY,
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: Default::default(),
                backend_options: Default::default(),
                display: None,
            };
            let instance = Instance::new(instance_desc);

            let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .map_err(|e| GpuError::Other(format!("Failed to find WebGPU adapter: {e}")))?;

            let device_descriptor = DeviceDescriptor {
                label: Some("SciRS2 WebGPU Device"),
                required_features: Features::empty(),
                required_limits: Limits::default(),
                // Newer wgpu versions removed/changed some fields (e.g. trace Option). Use defaults for the rest.
                ..Default::default()
            };

            let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor))
                .map_err(|e| GpuError::Other(format!("{e}")))?;

            Ok(Self {
                device: Arc::new(device),
                queue: Arc::new(queue),
                pipelines: Arc::new(Mutex::new(HashMap::new())),
                first_error: Arc::new(Mutex::new(None)),
                memory_pool: Arc::new(Mutex::new(WebGPUMemoryPool::new(1024 * 1024 * 1024))), // 1GB pool
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            // The real `wgpu` crate is not compiled into this build: there is no
            // adapter/device to create, so honestly report that rather than
            // fabricating a context backed by placeholder pointer values (which
            // would make every buffer/kernel operation on it a silent no-op).
            Err(GpuError::BackendNotAvailable(
                "WebGPU support was not compiled into this build (the `wgpu` Cargo feature is \
                 disabled); enable it to use the WebGPU backend"
                    .to_string(),
            ))
        }
    }

    /// Check if WebGPU is available and working
    pub fn is_available() -> bool {
        Self::adapter_name().is_some()
    }

    /// Name of the adapter that [`WebGPUContext::new`] would use, if there is one
    pub fn adapter_name() -> Option<String> {
        #[cfg(feature = "wgpu")]
        {
            // See the comment in `new()` for why this is restricted to `Backends::PRIMARY`.
            let instance = Instance::new(InstanceDescriptor {
                backends: Backends::PRIMARY,
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: Default::default(),
                backend_options: Default::default(),
                display: None,
            });
            let options = RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            };
            let adapter = pollster::block_on(instance.request_adapter(&options)).ok()?;
            Some(adapter.get_info().name)
        }
        #[cfg(not(feature = "wgpu"))]
        {
            None
        }
    }

    /// Runs `work` and returns the first validation error of the device, if there is one.
    /// Without this wgpu ends the program at such an error.
    #[cfg(feature = "wgpu")]
    pub(super) fn checked<T>(&self, what: &str, work: impl FnOnce() -> T) -> Result<T, GpuError> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = work();
        let validation = pollster::block_on(validation.pop());
        let memory = pollster::block_on(memory.pop());
        match (validation, memory) {
            (None, None) => Ok(value),
            (_, Some(e)) => Err(GpuError::OutOfMemory(format!("WebGPU {what}: {e}"))),
            (Some(e), None) => Err(GpuError::KernelExecutionError(format!(
                "WebGPU {what}: {e}"
            ))),
        }
    }

    /// Pipeline of a shader with one entry point and a layout that follows from its bindings
    #[cfg(feature = "wgpu")]
    pub(super) fn cached_pipeline(&self, source: &str) -> Result<ComputePipeline, GpuError> {
        let poisoned = |_| GpuError::Other("the lock of the pipelines is poisoned".to_string());
        if let Some(pipeline) = self.pipelines.lock().map_err(poisoned)?.get(source) {
            return Ok(pipeline.clone());
        }
        let pipeline = self.checked("shader", || {
            let module = self.device.create_shader_module(ShaderModuleDescriptor {
                label: Some("scirs2-operation"),
                source: ShaderSource::Wgsl(source.into()),
            });
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("scirs2-operation"),
                    layout: None,
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    cache: None,
                })
        })?;
        let mut pipelines = self.pipelines.lock().map_err(poisoned)?;
        pipelines.insert(source.to_string(), pipeline.clone());
        Ok(pipeline)
    }

    /// A buffer of zeros
    #[cfg(feature = "wgpu")]
    pub(super) fn new_buffer(&self, size: usize) -> WebGPUBuffer {
        // copies need multiples of 4 bytes, and bindings must not be empty
        let capacity = size.next_multiple_of(4).max(4);
        let recycled = self
            .memory_pool
            .lock()
            .ok()
            .and_then(|mut p| p.allocate(capacity));
        let buffer = match recycled {
            Some(buffer) => {
                let mut encoder = self.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&buffer, 0, None);
                self.queue.submit([encoder.finish()]);
                buffer
            }
            None => self.device.create_buffer(&BufferDescriptor {
                label: Some("SciRS2 Buffer"),
                size: capacity as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        WebGPUBuffer {
            device_buffer: std::mem::ManuallyDrop::new(buffer),
            queue: Arc::clone(&self.queue),
            device: Arc::clone(&self.device),
            size,
            memory_pool: Arc::clone(&self.memory_pool),
        }
    }

    /// Compile a shader from WGSL source
    #[cfg(feature = "wgpu")]
    fn compile_shader_internal(&self, source: &str, name: &str) -> Result<WebGPUShader, GpuError> {
        let mut compiled = None;
        let checked = self.checked("shader", || {
            compiled = Some(self.compile_unchecked(source, name));
        });
        match (compiled, checked) {
            (Some(Err(error)), _) => Err(error),
            (Some(Ok(shader)), Ok(())) => Ok(shader),
            (_, Err(error)) => Err(GpuError::KernelCompilationError(error.to_string())),
            (None, Ok(())) => Err(GpuError::KernelCompilationError(name.to_string())),
        }
    }

    #[cfg(feature = "wgpu")]
    fn compile_unchecked(&self, source: &str, name: &str) -> Result<WebGPUShader, GpuError> {
        {
            // Real WebGPU implementation
            let shader_module = self.device.create_shader_module(ShaderModuleDescriptor {
                label: Some(name),
                source: ShaderSource::Wgsl(source.into()),
            });

            // The error of the device itself does not say what is wrong.
            let info = pollster::block_on(shader_module.get_compilation_info());
            let is_error = |m: &&wgpu::CompilationMessage| {
                m.message_type == wgpu::CompilationMessageType::Error
            };
            if let Some(error) = info.messages.iter().find(is_error) {
                let line = error.location.map_or(0, |l| l.line_number);
                return Err(GpuError::KernelCompilationError(format!(
                    "{name}, line {line}: {}",
                    error.message
                )));
            }

            let entry_point = match Self::entry_points(source)[..] {
                [] => "main",
                [name] => name,
                // Running only the first of several passes would give a wrong result.
                ref several => {
                    return Err(GpuError::KernelCompilationError(format!(
                        "{name} has {} entry points ({}), and a kernel runs one; compile them \
                         one by one",
                        several.len(),
                        several.join(", ")
                    )))
                }
            };

            // Create bind group layout + reflection infos
            let (bind_group_layout, binding_infos) =
                self.create_bind_group_layout_from_source(source, name)?;

            // Create pipeline layout with our bind group layout
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(&format!("{}_layout", name)),
                        bind_group_layouts: &[Some(&bind_group_layout)],
                        // wgpu 28+: immediate_size replaces push_constant_ranges
                        ..Default::default()
                    });

            let compute_pipeline =
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&format!("{}_pipeline", name)),
                        layout: Some(&pipeline_layout),
                        module: &shader_module,
                        entry_point: Some(entry_point),
                        compilation_options: Default::default(),
                        cache: None,
                    });

            Ok(WebGPUShader {
                pipeline: compute_pipeline,
                bind_group_layout,
                binding_infos,
            })
        }
    }

    /// Create bind group layout from WGSL source analysis
    #[cfg(feature = "wgpu")]
    fn create_bind_group_layout_from_source(
        &self,
        source: &str,
        name: &str,
    ) -> Result<(BindGroupLayout, Vec<BindingInfo>), GpuError> {
        #[derive(Default)]
        struct PendingAttr {
            group: Option<u32>,
            binding: Option<u32>,
        }
        let mut pending = PendingAttr::default();
        let mut entries: Vec<BindGroupLayoutEntry> = Vec::new();
        let mut infos: Vec<BindingInfo> = Vec::new();

        fn strip_comment(line: &str) -> &str {
            line.split_once("//").map(|(a, _)| a).unwrap_or(line)
        }

        for raw_line in source.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if let Some(i) = line.find("@group(") {
                if let Some(end) = line[i + 7..].find(')') {
                    if let Ok(g) = line[i + 7..i + 7 + end].parse::<u32>() {
                        pending.group = Some(g);
                    }
                }
            }
            if let Some(i) = line.find("@binding(") {
                if let Some(end) = line[i + 9..].find(')') {
                    if let Ok(b) = line[i + 9..i + 9 + end].parse::<u32>() {
                        pending.binding = Some(b);
                    }
                }
            }

            if line.contains("var<") {
                // variable declaration
                if pending.group.unwrap_or(0) == 0 {
                    // only group 0 for now
                    let binding_num = pending.binding.unwrap_or_else(|| entries.len() as u32);
                    let name = extract_var_name(line).unwrap_or("");
                    let storage = line.contains("var<storage");
                    let uniform = line.contains("var<uniform");
                    let read_only = storage
                        && (line.contains(", read>")
                            || line.contains("var<storage, read>")
                            || line.contains("var<storage, read,"));
                    if storage {
                        entries.push(BindGroupLayoutEntry {
                            binding: binding_num,
                            visibility: ShaderStages::COMPUTE,
                            ty: BindingType::Buffer {
                                ty: BufferBindingType::Storage { read_only },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        });
                        infos.push(BindingInfo {
                            binding: binding_num,
                            name: name.to_string(),
                            kind: if read_only {
                                BindingKind::StorageRead
                            } else {
                                BindingKind::StorageRw
                            },
                        });
                    } else if uniform {
                        entries.push(BindGroupLayoutEntry {
                            binding: binding_num,
                            visibility: ShaderStages::COMPUTE,
                            ty: BindingType::Buffer {
                                ty: BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        });
                        infos.push(BindingInfo {
                            binding: binding_num,
                            name: name.to_string(),
                            kind: BindingKind::Uniform(uniform_fields(source, line, name)),
                        });
                    }
                }
                pending = PendingAttr::default();
            }
        }

        if entries.is_empty() {
            entries.push(BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            infos.push(BindingInfo {
                binding: 0,
                name: "_unnamed".into(),
                kind: BindingKind::StorageRw,
            });
        }

        // Deduplicate by binding number
        let mut seen = std::collections::HashSet::new();
        let mut dedup_entries = Vec::new();
        let mut dedup_infos = Vec::new();
        for (e, info) in entries.into_iter().zip(infos) {
            if seen.insert(e.binding) {
                dedup_entries.push(e);
                dedup_infos.push(info);
            }
        }

        let bind_group_layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(&format!("{}_bind_group_layout", name)),
                entries: &dedup_entries,
            });
        Ok((bind_group_layout, dedup_infos))
    }

    /// Return a reference to the underlying `wgpu::Device`.
    #[cfg(feature = "wgpu")]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Return a reference to the underlying `wgpu::Queue`.
    #[cfg(feature = "wgpu")]
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Allocate device memory
    #[cfg(feature = "wgpu")]
    pub fn allocate_device_memory(&self, size: usize) -> Result<Buffer, GpuError> {
        self.checked("allocation", || {
            self.device.create_buffer(&BufferDescriptor {
                label: Some("SciRS2 Buffer"),
                size: size as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
    }

    // Fallback methods for when WebGPU (the `wgpu` feature) is not compiled in.
    //
    // `WebGPUContext::new()` always fails with `BackendNotAvailable` in this
    // configuration (no adapter/device can exist), so `compile_shader_internal`
    // below can never actually be reached through a live context — but it must
    // still type-check for this cfg, and must not silently fabricate a
    // "successful" compile if it ever were reached (e.g. via a future code
    // path that bypasses `new()`).
    #[cfg(not(feature = "wgpu"))]
    fn compile_wgsl_source(_source: &str, _name: &str) -> Result<WgpuComputePipeline, GpuError> {
        Err(GpuError::BackendNotAvailable(
            "WebGPU support was not compiled into this build (the `wgpu` Cargo feature is \
             disabled); no shader can be compiled"
                .to_string(),
        ))
    }

    /// Compile WGSL source into a [`WgpuComputePipeline`] (real-wgpu path only).
    ///
    /// This exposes the same compilation path as [`try_compile_wgsl`] but operates
    /// on an already-created context so the adapter/device creation overhead is
    /// incurred only once.
    #[cfg(feature = "wgpu")]
    pub fn compile_to_pipeline(&self, source: &str) -> Result<WgpuComputePipeline, GpuError> {
        let shader = self.compile_shader_internal(source, "scirs2-pipeline")?;
        Ok(WgpuComputePipeline {
            pipeline: shader.pipeline,
            bind_group_layout: shader.bind_group_layout,
            workgroup_size: extract_workgroup_size(source),
        })
    }

    /// Run a vector-add end-to-end: upload `a` and `b`, dispatch, read back `result`.
    #[cfg(feature = "wgpu")]
    pub fn run_vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, GpuError> {
        use wgpu::{util::DeviceExt as _, BufferUsages};

        let n = a.len();
        if n != b.len() {
            return Err(GpuError::InvalidParameter(
                "vectors must have equal length".into(),
            ));
        }

        // Compile shader
        let shader_module = self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("vector-add"),
            source: ShaderSource::Wgsl(VECTOR_ADD_SHADER_WGSL.into()),
        });

        // Build bind group layout explicitly (3 storage bindings)
        let bgl = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("vector-add-bgl"),
                entries: &[
                    // binding 0: a (read-only storage)
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 1: b (read-only storage)
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 2: result (read-write storage)
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vector-add-layout"),
                bind_group_layouts: &[Some(&bgl)],
                ..Default::default()
            });

        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vector-add-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Upload input buffers
        let a_bytes: Vec<u8> = a.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|f| f.to_le_bytes()).collect();
        let result_size = std::mem::size_of_val(a) as u64;

        let buf_a = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vector-add-a"),
                contents: &a_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            });
        let buf_b = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vector-add-b"),
                contents: &b_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            });
        let buf_result = self.device.create_buffer(&BufferDescriptor {
            label: Some("vector-add-result"),
            size: result_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Bind group
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("vector-add-bg"),
            layout: &bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: buf_a.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: buf_b.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: buf_result.as_entire_binding(),
                },
            ],
        });

        // Encode and dispatch
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vector-add-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vector-add-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            let workgroups = (n as u32 + 63) / 64;
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        // Readback via staging buffer
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vector-add-staging"),
            size: result_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&buf_result, 0, &staging, 0, result_size);
        self.queue.submit(Some(encoder.finish()));

        // Poll until GPU work completes (required on native backends before map_async fires)
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Other(format!("GPU poll error: {e:?}")))?;

        let slice = staging.slice(0..result_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });

        // Poll again to drive the map callback to completion
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Other(format!("GPU poll error during map: {e:?}")))?;

        rx.recv()
            .map_err(|_| GpuError::Other("Channel closed during map_async".into()))?
            .map_err(|e| GpuError::Other(format!("map_async failed: {e:?}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| GpuError::Other(format!("get_mapped_range failed: {e:?}")))?;
        let result: Vec<f32> = mapped
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        drop(mapped);
        staging.unmap();

        Ok(result)
    }

    /// Names of the functions with `@compute` in WGSL source code
    fn entry_points(source: &str) -> Vec<&str> {
        source
            .split("@compute")
            .skip(1)
            .filter_map(|rest| {
                let name = rest.split_once("fn ")?.1;
                Some(name.split_once('(')?.0.trim())
            })
            .collect()
    }
}

#[cfg(feature = "wgpu")]
impl GpuContextImpl for WebGPUContext {
    fn create_buffer(&self, size: usize) -> Arc<dyn GpuBufferImpl> {
        match self.checked("allocation", || self.new_buffer(size)) {
            Ok(buffer) => Arc::new(buffer),
            Err(e) => {
                // This function cannot return the error. The buffer keeps its data on the host;
                // a kernel or an operation that gets it returns or records an error.
                eprintln!(
                    "Warning: {e}; the buffer stays on the host and cannot be used by kernels"
                );
                record(&self.first_error, e);
                Arc::new(HostBuffer {
                    data: Mutex::new(vec![0u8; size]),
                })
            }
        }
    }

    fn create_compiler(&self) -> Arc<dyn GpuCompilerImpl> {
        Arc::new(WebGPUCompiler {
            context: Arc::new(WebGPUContext {
                memory_pool: Arc::clone(&self.memory_pool),
                pipelines: Arc::clone(&self.pipelines),
                first_error: Arc::clone(&self.first_error),
                device: Arc::clone(&self.device),
                queue: Arc::clone(&self.queue),
            }),
        })
    }

    /// Waits for the submitted work and returns the first error of a dispatch since the last call.
    fn gpu_sync(&self) -> Result<(), GpuError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::KernelExecutionError(format!("WebGPU wait: {e}")))?;
        match self.first_error.lock().ok().and_then(|mut e| e.take()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn compute_f32(
        &self,
        operation: &F32Operation,
        inputs: &[&Arc<dyn GpuBufferImpl>],
    ) -> Option<Result<Arc<dyn GpuBufferImpl>, GpuError>> {
        let buffers: Result<Vec<&Buffer>, GpuError> =
            inputs.iter().map(|b| device_buffer(b)).collect();
        Some(buffers.and_then(|b| super::wgpu_ops::run(self, operation, &b)))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Keeps the first error
fn record(slot: &Mutex<Option<GpuError>>, error: GpuError) {
    if let Ok(mut first) = slot.lock() {
        first.get_or_insert(error);
    }
}

/// The device buffer behind a buffer of this backend
#[cfg(feature = "wgpu")]
pub(super) fn device_buffer(buffer: &Arc<dyn GpuBufferImpl>) -> Result<&Buffer, GpuError> {
    buffer
        .as_any()
        .downcast_ref::<WebGPUBuffer>()
        .map(WebGPUBuffer::buffer)
        .ok_or_else(|| GpuError::InvalidParameter("the buffer is not on the WebGPU device".into()))
}

/// A compiled shader and what its source says about its bindings
#[cfg(feature = "wgpu")]
struct WebGPUShader {
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    binding_infos: Vec<BindingInfo>,
}

/// WebGPU compiler implementation
struct WebGPUCompiler {
    context: Arc<WebGPUContext>,
}

#[cfg(feature = "wgpu")]
impl WebGPUCompiler {
    fn kernel(&self, source: &str, name: &str) -> Result<Arc<dyn GpuKernelImpl>, GpuError> {
        Ok(Arc::new(WebGPUKernelHandle {
            shader: self.context.compile_shader_internal(source, name)?,
            params: Mutex::new(HashMap::new()),
            context: Arc::clone(&self.context),
        }))
    }
}

#[cfg(feature = "wgpu")]
impl GpuCompilerImpl for WebGPUCompiler {
    fn compile(&self, source: &str) -> Result<Arc<dyn GpuKernelImpl>, GpuError> {
        self.kernel(source, "shader")
    }

    fn compile_typed(
        &self,
        name: &str,
        input_type: std::any::TypeId,
        output_type: std::any::TypeId,
    ) -> Result<Arc<dyn GpuKernelImpl>, GpuError> {
        // Unlike `compile(source)`, this path is given only a *name* and a
        // pair of types, not real shader source — it has no registry
        // access to resolve arbitrary names (see `GpuContext::get_kernel`
        // for that). The one case this can genuinely compile for real is
        // the well-known `vector_add` kernel over `f32`; anything else
        // honestly fails instead of handing back a handle that silently
        // no-ops on every dispatch.
        let is_f32 = input_type == std::any::TypeId::of::<f32>()
            && output_type == std::any::TypeId::of::<f32>();
        if name != "vector_add" || !is_f32 {
            return Err(GpuError::KernelCompilationError(format!(
                "compile_typed has no built-in WGSL source for kernel '{name}' with the \
                 requested types; only a real f32 'vector_add' kernel is available this way. \
                 Use GpuCompiler::compile with real WGSL source, or GpuContext::get_kernel for \
                 registry-backed named kernels, for anything else."
            )));
        }

        self.kernel(VECTOR_ADD_SHADER_WGSL, name)
    }
}

/// WebGPU kernel handle for execution
#[cfg(feature = "wgpu")]
struct WebGPUKernelHandle {
    shader: WebGPUShader,
    params: Mutex<HashMap<String, KernelParam>>,
    context: Arc<WebGPUContext>,
}

enum KernelParam {
    Buffer(Arc<dyn GpuBufferImpl>),
    U32(u32),
    I32(i32),
    F32(f32),
    F64(f64),
}

impl KernelParam {
    /// The four bytes of a scalar as the type `ty` of WGSL, or `None` if the value does not fit
    fn bytes(&self, ty: &str) -> Option<[u8; 4]> {
        let integer = match self {
            KernelParam::U32(x) => Some(i64::from(*x)),
            KernelParam::I32(x) => Some(i64::from(*x)),
            _ => None,
        };
        match (ty, self) {
            ("f32", KernelParam::F32(x)) => Some(x.to_le_bytes()),
            ("f32", KernelParam::F64(x)) => Some((*x as f32).to_le_bytes()),
            ("u32", _) => Some(u32::try_from(integer?).ok()?.to_le_bytes()),
            ("i32", _) => Some(i32::try_from(integer?).ok()?.to_le_bytes()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum BindingKind {
    StorageRw,
    StorageRead,
    /// Names and types of the scalars in the uniform buffer, in the order of the source
    Uniform(Vec<(String, String)>),
}

/// Names and types of the fields of the uniform variable declared in `line`
fn uniform_fields(source: &str, line: &str, name: &str) -> Vec<(String, String)> {
    let Some(ty) = line
        .split_once("var<uniform>")
        .and_then(|(_, rest)| rest.split_once(':'))
        .map(|(_, ty)| ty.trim().trim_end_matches(';').trim())
    else {
        return Vec::new();
    };
    let declaration = source.split("struct ").skip(1).find_map(|text| {
        let (head, rest) = text.split_once('{')?;
        (head.trim() == ty).then(|| rest.split('}').next().unwrap_or(""))
    });
    let Some(body) = declaration else {
        return vec![(name.to_string(), ty.to_string())];
    };
    body.lines()
        .map(|l| l.split_once("//").map_or(l, |(code, _)| code))
        .flat_map(|l| l.split(','))
        .filter_map(|field| field.split_once(':'))
        .map(|(field, ty)| (field.trim().to_string(), ty.trim().to_string()))
        .collect()
}

#[derive(Clone, Debug)]
struct BindingInfo {
    binding: u32,
    name: String,
    kind: BindingKind,
}

/// Extract the `@workgroup_size(x [, y [, z]])` values from WGSL source.
/// Returns `[64, 1, 1]` as a sensible default if the attribute is not present or unparseable.
fn extract_workgroup_size(source: &str) -> [u32; 3] {
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(start) = trimmed.find("@workgroup_size(") {
            let after = &trimmed[start + "@workgroup_size(".len()..];
            if let Some(end) = after.find(')') {
                let inner = &after[..end];
                let parts: Vec<u32> = inner
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .collect();
                return match parts.as_slice() {
                    [x] => [*x, 1, 1],
                    [x, y] => [*x, *y, 1],
                    [x, y, z, ..] => [*x, *y, *z],
                    _ => [64, 1, 1],
                };
            }
        }
    }
    [64, 1, 1]
}

fn extract_var_name(line: &str) -> Option<&str> {
    if let Some(var_start) = line.find("var<") {
        let after_var = &line[var_start..];
        if let Some(close) = after_var.find('>') {
            let after = &after_var[close + 1..];
            let after = after.trim_start();
            if let Some(colon) = after.find(':') {
                let name_part = after[..colon].trim();
                if !name_part.is_empty() {
                    return Some(name_part);
                }
            }
        }
    }
    None
}

impl GpuKernelImpl for WebGPUKernelHandle {
    fn set_buffer(&self, name: &str, buffer: &Arc<dyn GpuBufferImpl>) {
        if let Ok(mut params) = self.params.lock() {
            params.insert(name.to_string(), KernelParam::Buffer(Arc::clone(buffer)));
        }
    }

    fn set_u32(&self, name: &str, value: u32) {
        if let Ok(mut params) = self.params.lock() {
            params.insert(name.to_string(), KernelParam::U32(value));
        }
    }

    fn set_i32(&self, name: &str, value: i32) {
        if let Ok(mut params) = self.params.lock() {
            params.insert(name.to_string(), KernelParam::I32(value));
        }
    }

    fn set_f32(&self, name: &str, value: f32) {
        if let Ok(mut params) = self.params.lock() {
            params.insert(name.to_string(), KernelParam::F32(value));
        }
    }

    fn set_f64(&self, name: &str, value: f64) {
        if let Ok(mut params) = self.params.lock() {
            params.insert(name.to_string(), KernelParam::F64(value));
        }
    }

    /// Encodes and submits the kernel. An error (a missing parameter, a buffer that is too large)
    /// is recorded, and `GpuContext::gpu_sync` returns it.
    fn dispatch(&self, workgroups: [u32; 3]) {
        let result = self.params.lock().map_err(|_| {
            GpuError::Other("the lock of the kernel parameters is poisoned".to_string())
        });
        let result = result.and_then(|params| {
            self.context
                .checked("dispatch", || -> Result<(), GpuError> {
                    let device = self.context.device();
                    let bind_group = self.create_bind_group_from_params(&params)?;
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.shader.pipeline);
                        pass.set_bind_group(0, &bind_group, &[]);
                        pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
                    }
                    self.context.queue().submit([encoder.finish()]);
                    Ok(())
                })?
        });
        if let Err(e) = result {
            record(&self.context.first_error, e);
        }
    }
}

/// WebGPU buffer implementation
#[cfg(feature = "wgpu")]
pub(super) struct WebGPUBuffer {
    device_buffer: std::mem::ManuallyDrop<Buffer>,
    queue: Arc<Queue>,
    device: Arc<Device>,
    /// Size in bytes that was asked for; the device buffer is a multiple of 4 bytes long
    size: usize,
    memory_pool: Arc<Mutex<WebGPUMemoryPool>>,
}

#[cfg(feature = "wgpu")]
impl WebGPUBuffer {
    pub(super) fn buffer(&self) -> &Buffer {
        &self.device_buffer
    }
}

#[cfg(feature = "wgpu")]
impl GpuBufferImpl for WebGPUBuffer {
    fn size(&self) -> usize {
        self.size
    }

    unsafe fn copy_from_host(&self, data: *const u8, size: usize) {
        if size > self.size {
            eprintln!(
                "Warning: Data size {} exceeds buffer size {}",
                size, self.size
            );
            return;
        }
        if size == 0 {
            return;
        }
        // SAFETY: the caller guarantees `size` readable bytes
        let bytes = std::slice::from_raw_parts(data, size);
        if size % 4 == 0 {
            self.queue.write_buffer(self.buffer(), 0, bytes);
        } else {
            let mut padded = bytes.to_vec();
            padded.resize(size.next_multiple_of(4), 0);
            self.queue.write_buffer(self.buffer(), 0, &padded);
        }
    }

    unsafe fn copy_to_host(&self, data: *mut u8, size: usize) {
        if size > self.size {
            eprintln!(
                "Warning: Data size {} exceeds buffer size {}",
                size, self.size
            );
            return;
        }
        if size == 0 {
            return;
        }
        let length = size.next_multiple_of(4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scirs2-readback"),
            size: length,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(self.buffer(), 0, &staging, 0, length);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // Waits for the copy and drives the callback of the mapping
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if !matches!(rx.recv(), Ok(Ok(()))) {
            eprintln!("Warning: map_async failed for readback");
            return;
        }
        match slice.get_mapped_range() {
            Ok(mapped) => {
                // SAFETY: the caller guarantees `size` writable bytes
                std::slice::from_raw_parts_mut(data, size).copy_from_slice(&mapped[..size]);
                drop(mapped);
                staging.unmap();
            }
            Err(e) => eprintln!("Warning: get_mapped_range failed for readback: {e:?}"),
        }
    }

    fn device_ptr(&self) -> u64 {
        // WebGPU does not expose device pointers; the address of the handle tells buffers apart
        self.buffer() as *const Buffer as u64
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(feature = "wgpu")]
impl WebGPUKernelHandle {
    fn create_bind_group_from_params(
        &self,
        params: &HashMap<String, KernelParam>,
    ) -> Result<wgpu::BindGroup, GpuError> {
        use wgpu::util::DeviceExt;
        let missing = |name: &str| {
            GpuError::InvalidParameter(format!("Missing or unsuitable kernel parameter '{name}'"))
        };
        let device = self.context.device();
        let mut uniforms: Vec<(u32, Buffer)> = Vec::new();
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::new();
        for info in &self.shader.binding_infos {
            match &info.kind {
                BindingKind::StorageRw | BindingKind::StorageRead => {
                    let Some(KernelParam::Buffer(buffer)) = params.get(&info.name) else {
                        return Err(missing(&info.name));
                    };
                    entries.push(wgpu::BindGroupEntry {
                        binding: info.binding,
                        resource: device_buffer(buffer)?.as_entire_binding(),
                    });
                }
                BindingKind::Uniform(fields) => {
                    // scalars of four bytes follow each other without gaps
                    let mut bytes = Vec::with_capacity(4 * fields.len());
                    for (field, ty) in fields {
                        let value = params
                            .get(field)
                            .or_else(|| params.get(&format!("{}.{field}", info.name)))
                            .and_then(|p| p.bytes(ty));
                        bytes.extend(value.ok_or_else(|| missing(field))?);
                    }
                    bytes.resize(bytes.len().next_multiple_of(16).max(16), 0);
                    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("scirs2-uniforms"),
                        contents: &bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    uniforms.push((info.binding, buffer));
                }
            }
        }
        entries.extend(
            uniforms
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scirs2-bind-group"),
            layout: &self.shader.bind_group_layout,
            entries: &entries,
        }))
    }
}

#[cfg(feature = "wgpu")]
impl Drop for WebGPUBuffer {
    fn drop(&mut self) {
        // SAFETY: nothing uses the field after this
        let buffer = unsafe { std::mem::ManuallyDrop::take(&mut self.device_buffer) };
        if let Ok(mut pool) = self.memory_pool.lock() {
            pool.deallocate(buffer);
        }
    }
}

/// Stands in for a device buffer that could not be allocated
struct HostBuffer {
    data: Mutex<Vec<u8>>,
}

impl GpuBufferImpl for HostBuffer {
    fn size(&self) -> usize {
        self.data.lock().map_or(0, |d| d.len())
    }

    unsafe fn copy_from_host(&self, data: *const u8, size: usize) {
        if let Ok(mut own) = self.data.lock() {
            let n = size.min(own.len());
            // SAFETY: the caller guarantees `size` readable bytes
            own[..n].copy_from_slice(std::slice::from_raw_parts(data, n));
        }
    }

    unsafe fn copy_to_host(&self, data: *mut u8, size: usize) {
        if let Ok(own) = self.data.lock() {
            let n = size.min(own.len());
            // SAFETY: the caller guarantees `size` writable bytes
            std::slice::from_raw_parts_mut(data, n).copy_from_slice(&own[..n]);
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Buffers that can be used again, by their size
#[cfg(feature = "wgpu")]
struct WebGPUMemoryPool {
    available_buffers: HashMap<usize, Vec<Buffer>>,
    /// Largest number of bytes that the pool keeps
    total_size: usize,
    /// Number of bytes in the pool
    held_size: usize,
}

#[cfg(feature = "wgpu")]
impl WebGPUMemoryPool {
    fn new(total_size: usize) -> Self {
        Self {
            available_buffers: HashMap::new(),
            total_size,
            held_size: 0,
        }
    }

    fn allocate(&mut self, size: usize) -> Option<Buffer> {
        let buffer = self.available_buffers.get_mut(&size)?.pop()?;
        self.held_size -= size;
        Some(buffer)
    }

    fn deallocate(&mut self, buffer: Buffer) {
        let size = buffer.size() as usize;
        if self.held_size + size <= self.total_size {
            self.held_size += size;
            self.available_buffers.entry(size).or_default().push(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "wgpu")]
    use std::any::TypeId;

    /// Without the real `wgpu` crate compiled in, there is no adapter or
    /// device to create: constructing a context must fail honestly rather
    /// than fabricating placeholder pointer handles (the previous
    /// behavior, under which every subsequent buffer/kernel operation
    /// silently did nothing).
    #[cfg(not(feature = "wgpu"))]
    #[test]
    fn context_new_fails_honestly_without_wgpu_feature() {
        let result = WebGPUContext::new();
        assert!(
            result.is_err(),
            "WebGPUContext::new() must fail without the `wgpu` feature, not fabricate a context"
        );
    }

    /// A kernel name this backend cannot generate real WGSL source for
    /// must fail loudly rather than silently succeeding with a handle that
    /// no-ops on every dispatch (the previous `compile_typed` behavior).
    #[cfg(feature = "wgpu")]
    #[test]
    fn compile_typed_rejects_unknown_kernel_name() {
        if !WebGPUContext::is_available() {
            eprintln!("skipping: no WebGPU adapter available in this environment");
            return;
        }
        let context = WebGPUContext::new().expect("adapter reported available");
        let compiler = context.create_compiler();

        let result = compiler.compile_typed(
            "totally_unknown_kernel",
            TypeId::of::<f32>(),
            TypeId::of::<f32>(),
        );
        assert!(
            result.is_err(),
            "an unrecognized kernel name must return an error, not a fabricated handle"
        );
    }

    /// Regression test: `compile_typed("vector_add", f32, f32)` must
    /// actually run real WGSL on the GPU and produce the correct sum, not
    /// silently no-op (previously the returned handle referenced a shader
    /// name that was never inserted into `compiled_shaders`, so dispatch
    /// found nothing and `result` stayed whatever it was initialized to).
    #[cfg(feature = "wgpu")]
    #[test]
    fn compile_typed_vector_add_computes_real_result_when_gpu_available() {
        if !WebGPUContext::is_available() {
            eprintln!("skipping: no WebGPU adapter available in this environment");
            return;
        }

        let context = WebGPUContext::new().expect("adapter reported available");
        let compiler = context.create_compiler();

        let a_data = [1.0f32, 2.0, 3.0, 4.0];
        let b_data = [10.0f32, 20.0, 30.0, 40.0];
        let byte_len = std::mem::size_of_val(&a_data);

        let a_raw = context.create_buffer(byte_len);
        let b_raw = context.create_buffer(byte_len);
        let result_raw = context.create_buffer(byte_len);

        let a = crate::gpu::GpuBuffer::<f32>::new(Arc::clone(&a_raw), a_data.len());
        let b = crate::gpu::GpuBuffer::<f32>::new(Arc::clone(&b_raw), b_data.len());
        let result = crate::gpu::GpuBuffer::<f32>::new(Arc::clone(&result_raw), a_data.len());
        a.copy_from_host(&a_data).expect("upload a");
        b.copy_from_host(&b_data).expect("upload b");

        let kernel = compiler
            .compile_typed("vector_add", TypeId::of::<f32>(), TypeId::of::<f32>())
            .expect("real vector_add should compile with a live adapter");
        kernel.set_buffer("a", &a_raw);
        kernel.set_buffer("b", &b_raw);
        kernel.set_buffer("result", &result_raw);
        kernel.dispatch([1, 1, 1]);

        let computed = result.to_vec();
        assert_eq!(
            computed,
            vec![11.0, 22.0, 33.0, 44.0],
            "vector_add must actually compute a + b on the GPU, not leave the output untouched"
        );
    }
}
