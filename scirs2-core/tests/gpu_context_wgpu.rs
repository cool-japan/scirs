//! `gpu::GpuContext` with the WebGPU backend. An integration test on purpose: the code used to
//! behave differently under `cfg(test)`, so that unit tests did not see what users got.
#![cfg(feature = "gpu")]

use scirs2_core::gpu::{GpuBackend, GpuContext, GpuError};

/// Without a request for a GPU nothing runs on one; the value is documented at its definition.
#[test]
fn default_backend_is_the_cpu() {
    assert_eq!(GpuBackend::default(), GpuBackend::Cpu);
    assert_eq!(
        GpuContext::new(GpuBackend::default())
            .expect("context")
            .backend_name(),
        "CPU"
    );
}

#[cfg(feature = "wgpu")]
mod webgpu {
    use super::*;
    use scirs2_core::gpu::backends::detect_gpu_backends;

    /// The context exists wherever an adapter exists, which `is_available` asks for.
    fn context() -> Option<GpuContext> {
        if GpuBackend::Wgpu.is_available() {
            Some(GpuContext::new(GpuBackend::Wgpu).expect("there is an adapter"))
        } else {
            println!("no WebGPU adapter: skipped");
            None
        }
    }

    #[test]
    fn detection_lists_the_adapter() {
        if context().is_some() {
            let found = detect_gpu_backends();
            assert!(
                found.devices.iter().any(|d| d.backend == GpuBackend::Wgpu),
                "{found:?}"
            );
        }
    }

    #[test]
    fn a_kernel_computes() {
        let Some(c) = context() else { return };
        let n = 1000;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 100.0).collect();
        let source = "
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&x)) { y[id.x] = 3.0 * x[id.x] + 1.0; }
}
";
        let (a, b) = (c.create_buffer_from_slice(&x), c.create_buffer::<f32>(n));
        c.execute(|compiler| {
            let kernel = compiler.compile(source).expect("shader");
            kernel.set_buffer("x", &a);
            kernel.set_buffer("y", &b);
            kernel.dispatch([(n as u32).div_ceil(64), 1, 1]);
        });
        c.gpu_sync().expect("wait");
        for (got, x) in b.to_vec().iter().zip(&x) {
            assert_eq!(*got, 3.0 * x + 1.0);
        }
    }

    const SCALE: &str = "
struct Parameters { factor: f32, n: u32, offset: f32 }
@group(0) @binding(0) var<uniform> c: Parameters;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < c.n) { y[id.x] = c.factor * y[id.x] + c.offset; }
}
";

    /// Parameters go where their names say, and a second kernel does not replace the first one.
    #[test]
    fn parameters_and_two_kernels() {
        let Some(c) = context() else { return };
        let y = c.create_buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]);
        c.execute(|compiler| {
            let first = compiler.compile(SCALE).expect("shader");
            let second = compiler
                .compile(&SCALE.replace("+ c.offset", "- c.offset"))
                .expect("shader");
            for kernel in [&first, &second] {
                kernel.set_buffer("y", &y);
                kernel.set_f32("offset", 1.0);
                kernel.set_u32("n", 3);
                kernel.set_f32("factor", 10.0);
            }
            first.dispatch([4, 1, 1]);
            second.dispatch([4, 1, 1]);
        });
        c.gpu_sync().expect("dispatch");
        assert_eq!(y.to_vec(), [109.0, 209.0, 309.0, 4.0]);
    }

    #[test]
    fn errors_are_reported() {
        let Some(c) = context() else { return };
        let bad = c.execute(|compiler| compiler.compile("this is no shader").map(|_| ()));
        assert!(
            matches!(bad, Err(GpuError::KernelCompilationError(_))),
            "{bad:?}"
        );
        c.execute(|compiler| {
            let kernel = compiler.compile(SCALE).expect("shader");
            kernel.set_f32("factor", 2.0);
            kernel.dispatch([1, 1, 1]);
        });
        let missing = c.gpu_sync();
        assert!(
            matches!(missing, Err(GpuError::InvalidParameter(_))),
            "{missing:?}"
        );
        c.gpu_sync().expect("the error is returned once");
        // what is not implemented says so
        let x = c.create_buffer_from_slice(&[1.0_f32, 2.0]);
        assert!(matches!(
            c.gelu(&x),
            Err(GpuError::BackendNotSupported(GpuBackend::Wgpu))
        ));
        let x = c.create_buffer_from_slice(&[1.0_f64, 2.0]);
        assert!(matches!(c.relu(&x), Err(GpuError::UnsupportedDataType(_))));
        assert!(c.launch_kernel("gemm", (1, 1, 1), (1, 1, 1), &[]).is_err());
        assert!(c.execute_kernel(SCALE, &[], (1, 1, 1), &[], &[]).is_err());
    }

    /// Buffers whose size is not a multiple of four bytes, and buffers that are used again
    #[test]
    fn buffers_of_any_size() {
        let Some(c) = context() else { return };
        for n in [1, 3, 5, 4096] {
            let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
            assert_eq!(c.create_buffer_from_slice(&data).to_vec(), data);
            assert_eq!(
                c.create_buffer::<u8>(n).to_vec(),
                vec![0; n],
                "a new buffer is empty"
            );
        }
    }

    fn values(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.7).sin() * 3.0)
            .collect()
    }

    fn assert_close(name: &str, got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len(), "{name}");
        for (i, (x, y)) in got.iter().zip(expected).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                "{name}[{i}]: {x} instead of {y}"
            );
        }
    }

    /// The operations against the CPU context, whose results the test computes on the host again
    /// for the product of matrices
    #[test]
    fn operations_like_the_cpu() {
        let Some(c) = context() else { return };
        let cpu = GpuContext::new(GpuBackend::Cpu).expect("CPU");
        let (m, k, n) = (37, 21, 50);
        let (a, b) = (values(m * k, 0.3), values(k * n, 5.0));
        let mut product = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                product[i * n + j] = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
            }
        }
        let transposed = |x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| x[(i % rows) * cols + i / rows])
                .collect()
        };
        let upload = |x: &[f32]| c.create_buffer_from_slice(x);
        let (ga, gb) = (upload(&a), upload(&b));
        assert_close(
            "gemm",
            &c.gemm(&ga, &gb, m, k, n).expect("gemm").to_vec(),
            &product,
        );
        let bt = upload(&transposed(&b, k, n));
        let x = c
            .gemm_transpose_b(&ga, &bt, m, k, n)
            .expect("gemm_transpose_b");
        assert_close("gemm_transpose_b", &x.to_vec(), &product);
        let at = upload(&transposed(&a, m, k));
        let x = c
            .gemm_transpose_a(&at, &gb, m, k, n)
            .expect("gemm_transpose_a");
        assert_close("gemm_transpose_a", &x.to_vec(), &product);
        assert!(c.gemm(&ga, &gb, m, k, n + 1).is_err(), "sizes are checked");

        for length in [1, 255, 257, 70_000] {
            let (x, g) = (values(length, 1.5), values(length, 9.0));
            let (dx, dg) = (upload(&x), upload(&g));
            let (hx, hg) = (
                cpu.create_buffer_from_slice(&x),
                cpu.create_buffer_from_slice(&g),
            );
            macro_rules! compare {
                ($name:ident, $($device:expr),* ; $($host:expr),*) => {
                    let got = c.$name($($device),*).expect(stringify!($name)).to_vec();
                    let expected = cpu.$name($($host),*).expect(stringify!($name)).to_vec();
                    assert_close(stringify!($name), &got, &expected);
                };
            }
            compare!(relu, &dx; &hx);
            compare!(sigmoid, &dx; &hx);
            compare!(tanh, &dx; &hx);
            compare!(relu_backward, &dg, &dx; &hg, &hx);
            compare!(sigmoid_backward, &dg, &dx; &hg, &hx);
            compare!(tanh_backward, &dg, &dx; &hg, &hx);
            compare!(scale, &dx, 1.25; &hx, 1.25);
            compare!(max_all, &dx; &hx);
            compare!(min_all, &dx; &hx);
            let sum: f64 = x.iter().map(|v| f64::from(*v)).sum();
            let got = c.sum_all(&dx).expect("sum").to_vec()[0];
            assert!(
                (f64::from(got) - sum).abs() < 1e-6 * length as f64 + 1e-5,
                "{got} {sum}"
            );
            let got = c.mean_all(&dx).expect("mean").to_vec()[0];
            assert!((f64::from(got) - sum / length as f64).abs() < 1e-6);
        }
        let shape = [4, 5, 6];
        let x = values(120, 2.0);
        let (dx, hx) = (upload(&x), cpu.create_buffer_from_slice(&x));
        for axis in 0..3 {
            for (name, got, expected) in [
                (
                    "sum",
                    c.sum_axis(&dx, &shape, axis),
                    cpu.sum_axis(&hx, &shape, axis),
                ),
                (
                    "mean",
                    c.mean_axis(&dx, &shape, axis),
                    cpu.mean_axis(&hx, &shape, axis),
                ),
                (
                    "max",
                    c.max_axis(&dx, &shape, axis),
                    cpu.max_axis(&hx, &shape, axis),
                ),
                (
                    "min",
                    c.min_axis(&dx, &shape, axis),
                    cpu.min_axis(&hx, &shape, axis),
                ),
            ] {
                assert_close(
                    name,
                    &got.expect(name).to_vec(),
                    &expected.expect(name).to_vec(),
                );
            }
        }
        assert!(c.sum_axis(&dx, &shape, 3).is_err());
    }
}
