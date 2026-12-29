//! The operations of [`GpuContext`](crate::gpu::GpuContext) as WGSL compute shaders.
//!
//! WebGPU has no `f64`, therefore everything here is for `f32`. Every operation builds its
//! shader from one of the templates below; the shaders are compiled once per context.

use super::wgpu::WebGPUContext;
use crate::gpu::{F32Operation, Fold, GpuBufferImpl, GpuError, Transpose};
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages};

/// Work group size of all shaders here
const GROUP: usize = 64;
/// Largest number of work groups in one dimension that every device supports
const MAX_GROUPS: usize = 65_535;
/// Number of elements that one invocation of a global reduction folds
const CHUNK: usize = 256;

/// Declarations around `body`, which computes the element `i` of the output `y`
fn shader(inputs: usize, body: &str) -> String {
    let mut source = String::new();
    for (k, name) in ["a", "b"].iter().enumerate().take(inputs) {
        source += &format!("@group(0) @binding({k}) var<storage, read> {name}: array<f32>;\n");
    }
    source += &format!(
        "@group(0) @binding({inputs}) var<storage, read_write> y: array<f32>;
struct Parameters {{ n: u32, p: u32, q: u32, r: u32 }}
@group(0) @binding({}) var<uniform> c: Parameters;
@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * {}u + id.x;
    if (i >= c.n) {{ return; }}
    {body}
}}
",
        inputs + 1,
        MAX_GROUPS * GROUP
    );
    source
}

/// `(start value, statement that folds x into s)`
fn fold(kind: Fold) -> (&'static str, &'static str) {
    match kind {
        Fold::Sum => ("0.0", "s = s + x;"),
        Fold::Max => ("bitcast<f32>(c.r)", "s = max(s, x);"),
        Fold::Min => ("bitcast<f32>(c.r)", "s = min(s, x);"),
    }
}

/// The start value of a fold, for the parameter `r` (WGSL has no literal for infinities)
fn start_bits(kind: Fold) -> u32 {
    match kind {
        Fold::Sum => 0,
        Fold::Max => f32::NEG_INFINITY.to_bits(),
        Fold::Min => f32::INFINITY.to_bits(),
    }
}

fn as_u32(x: usize) -> Result<u32, GpuError> {
    u32::try_from(x).map_err(|_| {
        GpuError::InvalidParameter(format!("{x} elements are more than WebGPU can index"))
    })
}

/// Runs `operation` on the device and returns the buffer with the result.
pub(super) fn run(
    context: &WebGPUContext,
    operation: &F32Operation,
    inputs: &[&Buffer],
) -> Result<Arc<dyn GpuBufferImpl>, GpuError> {
    let elementwise = |body: &str, n: usize, p: u32| {
        execute(
            context,
            &shader(inputs.len(), body),
            inputs,
            [as_u32(n)?, p, 0, 0],
            n,
        )
    };
    match *operation {
        F32Operation::Gemm { m, k, n, transpose } => {
            let element = match transpose {
                Transpose::None => "a[row * c.p + l] * b[l * c.q + col]",
                Transpose::A => "a[l * c.r + row] * b[l * c.q + col]",
                Transpose::B => "a[row * c.p + l] * b[col * c.p + l]",
            };
            let body = format!(
                "let row = i / c.q; let col = i % c.q;
    var s = 0.0;
    for (var l = 0u; l < c.p; l = l + 1u) {{ s = s + {element}; }}
    y[i] = s;"
            );
            let parameters = [as_u32(m * n)?, as_u32(k)?, as_u32(n)?, as_u32(m)?];
            execute(context, &shader(2, &body), inputs, parameters, m * n)
        }
        F32Operation::Relu { n } => elementwise("y[i] = max(a[i], 0.0);", n, 0),
        F32Operation::ReluBackward { n } => {
            elementwise("y[i] = select(0.0, a[i], b[i] > 0.0);", n, 0)
        }
        F32Operation::Sigmoid { n } => {
            elementwise("y[i] = 1.0 / (1.0 + exp(clamp(-a[i], -88.0, 88.0)));", n, 0)
        }
        F32Operation::SigmoidBackward { n } => elementwise(
            "let s = 1.0 / (1.0 + exp(clamp(-b[i], -88.0, 88.0)));
    y[i] = a[i] * s * (1.0 - s);",
            n,
            0,
        ),
        F32Operation::Tanh { n } => elementwise("y[i] = tanh(clamp(a[i], -20.0, 20.0));", n, 0),
        F32Operation::TanhBackward { n } => elementwise(
            "let t = tanh(clamp(b[i], -20.0, 20.0));
    y[i] = a[i] * (1.0 - t * t);",
            n,
            0,
        ),
        F32Operation::Scale { n, factor } => {
            elementwise("y[i] = a[i] * bitcast<f32>(c.p);", n, factor.to_bits())
        }
        F32Operation::Reduce { n, kind } => {
            let (start, step) = fold(kind);
            let source = shader(
                1,
                &format!(
                    "var s: f32 = {start};
    let end = min((i + 1u) * {CHUNK}u, c.p);
    for (var l = i * {CHUNK}u; l < end; l = l + 1u) {{ let x = a[l]; {step} }}
    y[i] = s;"
                ),
            );
            // Folds chunks until one value is left: short loops for the device, and rounding
            // errors that grow with the logarithm of the length only.
            let mut length = n;
            let mut result: Option<Arc<dyn GpuBufferImpl>> = None;
            loop {
                let chunks = length.div_ceil(CHUNK);
                let parameters = [as_u32(chunks)?, as_u32(length)?, 0, start_bits(kind)];
                let next = match &result {
                    None => execute(context, &source, inputs, parameters, chunks)?,
                    Some(previous) => {
                        let buffer = super::wgpu::device_buffer(previous)?;
                        execute(context, &source, &[buffer], parameters, chunks)?
                    }
                };
                if chunks == 1 {
                    return Ok(next);
                }
                length = chunks;
                result = Some(next);
            }
        }
        F32Operation::ReduceAxis {
            outer,
            length,
            inner,
            kind,
        } => {
            let (start, step) = fold(kind);
            let body = format!(
                "let first = (i / c.q) * c.p * c.q + i % c.q;
    var s: f32 = {start};
    for (var l = 0u; l < c.p; l = l + 1u) {{ let x = a[first + l * c.q]; {step} }}
    y[i] = s;"
            );
            let n = outer * inner;
            let parameters = [
                as_u32(n)?,
                as_u32(length)?,
                as_u32(inner)?,
                start_bits(kind),
            ];
            execute(context, &shader(1, &body), inputs, parameters, n)
        }
    }
}

/// Runs a shader with the bindings of [`shader`] and waits for its validation, not for its end.
fn execute(
    context: &WebGPUContext,
    source: &str,
    inputs: &[&Buffer],
    parameters: [u32; 4],
    length: usize,
) -> Result<Arc<dyn GpuBufferImpl>, GpuError> {
    use wgpu::util::DeviceExt;
    let device = context.device();
    let pipeline = context.cached_pipeline(source)?;
    context.checked("operation", || {
        let output = context.new_buffer(length * std::mem::size_of::<f32>());
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scirs2-parameters"),
            contents: &parameters
                .iter()
                .flat_map(|p| p.to_le_bytes())
                .collect::<Vec<u8>>(),
            usage: BufferUsages::UNIFORM,
        });
        let target = output.buffer();
        let bindings: Vec<wgpu::BindGroupEntry<'_>> = inputs
            .iter()
            .copied()
            .chain([target, &uniform])
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scirs2-operation"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            let groups = length.div_ceil(GROUP);
            pass.dispatch_workgroups(
                groups.min(MAX_GROUPS) as u32,
                groups.div_ceil(MAX_GROUPS) as u32,
                1,
            );
        }
        context.queue().submit([encoder.finish()]);
        Arc::new(output) as Arc<dyn GpuBufferImpl>
    })
}
