//! The kernels of the registry against the CPU, on every GPU backend of this machine.
#![cfg(feature = "gpu")]

use scirs2_core::gpu::kernels::{DataType, KernelParams};
use scirs2_core::gpu::{GpuBackend, GpuContext, GpuError, GpuKernelHandle};

/// Kernels without a source for Metal and OpenCL
const NOT_FOR_METAL: [&str; 23] = [
    "elementwise_sub",
    "elementwise_pow",
    "elementwise_sqrt",
    "elementwise_exp",
    "elementwise_log",
    "memcpy",
    "fill",
    "reduce_sum",
    "reduce_max",
    "avg_pool2d",
    "conv2d",
    "fft_1d_forward",
    "sgd_optimizer",
    "adam_optimizer",
    "rmsprop_optimizer",
    "adagrad_optimizer",
    "lamb_optimizer",
    "rk4_stage1",
    "rk4_stage2",
    "rk4_stage3",
    "rk4_stage4",
    "rk4_combine",
    "error_estimate",
];

/// A context for every backend that is compiled in and finds a device
fn contexts() -> Vec<GpuContext> {
    let backends = [GpuBackend::Wgpu, GpuBackend::Metal, GpuBackend::OpenCL];
    let found = backends.into_iter().filter(|b| b.is_available());
    let contexts: Vec<_> = found
        .map(|b| GpuContext::new(b).expect("there is a device"))
        .collect();
    println!("{} GPU backends", contexts.len());
    contexts
}

fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + seed) * 0.7).sin() * 3.0)
        .collect()
}

fn assert_close(name: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{name}");
    for (i, (x, y)) in got.iter().zip(expected).enumerate() {
        let error = (x - y).abs();
        assert!(
            error <= 1e-5 * (1.0 + y.abs()),
            "{name}[{i}]: {x} instead of {y}"
        );
    }
}

/// The kernel, or `None` if it is one of those that the backend does not have
fn kernel(c: &GpuContext, name: &str) -> Option<GpuKernelHandle> {
    let missing = match c.backend() {
        GpuBackend::Metal => NOT_FOR_METAL.contains(&name),
        // The complex kernel alone has a source for Metal and none for OpenCL
        GpuBackend::OpenCL => NOT_FOR_METAL.contains(&name) || name == "complex_matmul",
        _ => false,
    };
    match c.get_kernel(name) {
        Err(GpuError::BackendNotImplemented(_)) if missing => None,
        Ok(_) if missing => panic!("{name} is not on the list any more"),
        other => Some(other.unwrap_or_else(|e| panic!("{} {name}: {e}", c.backend()))),
    }
}

/// Runs a kernel of the registry; the last array is the one to read back.
fn run(
    c: &GpuContext,
    name: &str,
    arrays: &[(&str, &[f32])],
    integers: &[(&str, usize)],
    floats: &[(&str, f32)],
    groups: [usize; 3],
) -> Option<Vec<f32>> {
    Some(launch(
        c,
        &kernel(c, name)?,
        arrays,
        integers,
        floats,
        groups,
    ))
}

fn launch(
    c: &GpuContext,
    kernel: &GpuKernelHandle,
    arrays: &[(&str, &[f32])],
    integers: &[(&str, usize)],
    floats: &[(&str, f32)],
    groups: [usize; 3],
) -> Vec<f32> {
    let buffers: Vec<_> = arrays
        .iter()
        .map(|(_, a)| c.create_buffer_from_slice(a))
        .collect();
    for ((parameter, _), buffer) in arrays.iter().zip(&buffers) {
        kernel.set_buffer(parameter, buffer);
    }
    for (parameter, value) in integers {
        kernel.set_u32(parameter, *value as u32);
    }
    for (parameter, value) in floats {
        kernel.set_f32(parameter, *value);
    }
    kernel.dispatch(groups.map(|g| g as u32));
    c.gpu_sync().expect("wait");
    buffers.last().expect("arrays").to_vec()
}

const N: usize = 1000;

#[test]
fn registered_kernels_for_each_element() {
    for c in contexts() {
        let (a, b) = (values(N, 0.3), values(N, 1.7));
        let positive: Vec<f32> = a.iter().map(|x| x.abs() + 0.1).collect();
        let zeros = vec![0.0_f32; N];
        let groups = [N.div_ceil(256), 1, 1];
        type Two = fn(f32, f32) -> f32;
        let two: [(&str, &[f32], Two); 5] = [
            ("elementwise_add", &a, |x, y| x + y),
            ("elementwise_sub", &a, |x, y| x - y),
            ("elementwise_mul", &a, |x, y| x * y),
            ("elementwise_div", &a, |x, y| x / y),
            ("elementwise_pow", &positive, f32::powf),
        ];
        for (name, x, f) in two {
            let arrays = [("a", x), ("b", &b[..]), ("result", &zeros[..])];
            let Some(got) = run(&c, name, &arrays, &[("n", N)], &[], groups) else {
                continue;
            };
            let expected: Vec<f32> = x.iter().zip(&b).map(|(x, y)| f(*x, *y)).collect();
            assert_close(name, &got, &expected);
        }
        type One = fn(f32) -> f32;
        let one: [(&str, &str, &[f32], One); 6] = [
            ("elementwise_sqrt", "result", &positive, f32::sqrt),
            ("elementwise_exp", "result", &a, f32::exp),
            ("elementwise_log", "result", &positive, f32::ln),
            ("relu", "output", &a, |x| x.max(0.0)),
            ("sigmoid", "output", &a, |x| 1.0 / (1.0 + (-x).exp())),
            ("tanh", "output", &a, f32::tanh),
        ];
        for (name, out, x, f) in one {
            let arrays = [("input", x), (out, &zeros[..])];
            let Some(got) = run(&c, name, &arrays, &[("n", N)], &[], groups) else {
                continue;
            };
            assert_close(name, &got, &x.iter().map(|x| f(*x)).collect::<Vec<_>>());
        }
        let Some(got) = run(
            &c,
            "axpy",
            &[("x", &a), ("y", &b)],
            &[("n", N)],
            &[("alpha", 1.5)],
            groups,
        ) else {
            continue;
        };
        assert_close(
            "axpy",
            &got,
            &a.iter()
                .zip(&b)
                .map(|(x, y)| 1.5 * x + y)
                .collect::<Vec<_>>(),
        );
        let half = N / 2;
        let arrays = [("a", &a[..]), ("b", &b[..]), ("result", &zeros[..])];
        let Some(got) = run(
            &c,
            "complex_multiply",
            &arrays,
            &[("n", half)],
            &[],
            [2, 1, 1],
        ) else {
            continue;
        };
        let product = |i: usize| {
            let (x, y, u, v) = (a[2 * i], a[2 * i + 1], b[2 * i], b[2 * i + 1]);
            [x * u - y * v, x * v + y * u]
        };
        assert_close(
            "complex",
            &got,
            &(0..half).flat_map(product).collect::<Vec<_>>(),
        );

        let Some(got) = run(
            &c,
            "memcpy",
            &[("src", &a), ("dst", &zeros)],
            &[("n", N)],
            &[],
            groups,
        ) else {
            continue;
        };
        assert_close("memcpy", &got, &a);
        let Some(got) = run(
            &c,
            "fill",
            &[("dst", &zeros)],
            &[("n", N)],
            &[("value", 2.5)],
            groups,
        ) else {
            continue;
        };
        assert_eq!(got, vec![2.5; N]);
    }
}

/// A group of the reductions takes 512 or 256 elements and writes one partial result.
#[test]
fn registered_reductions() {
    for c in contexts() {
        type Fold = fn(&[f32]) -> f32;
        let sum: Fold = |x| x.iter().sum();
        let max: Fold = |x| x.iter().copied().fold(f32::MIN, f32::max);
        let cases: [(&str, usize, Fold); 6] = [
            ("sum_reduce", 512, sum),
            ("reduce_sum", 256, sum),
            ("max_reduce", 512, max),
            ("reduce_max", 256, max),
            ("min_reduce", 512, |x| {
                x.iter().copied().fold(f32::MAX, f32::min)
            }),
            ("norm_l2", 512, |x| x.iter().map(|x| x * x).sum()),
        ];
        for n in [1, 255, 256, 700, 5000] {
            // no zeros, which would hide what is wrong with minima and maxima
            for x in [values(n, 0.9), vec![-2.0; n], vec![3.0; n]] {
                for (name, size, f) in cases {
                    let groups = n.div_ceil(size);
                    let arrays = [("input", &x[..]), ("output", &vec![0.0; groups][..])];
                    let Some(got) = run(&c, name, &arrays, &[("n", n)], &[], [groups, 1, 1]) else {
                        continue;
                    };
                    let expected: Vec<f32> = x.chunks(size).map(f).collect();
                    for (g, e) in got.iter().zip(&expected) {
                        assert!(
                            (g - e).abs() <= 1e-4 * (1.0 + e.abs()),
                            "{name} {n}: {g} {e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn registered_products_and_windows() {
    for c in contexts() {
        let (m, n, k) = (20, 33, 18);
        let (a, b, y) = (values(m * k, 0.1), values(k * n, 0.2), values(m * n, 0.4));
        let sizes = [("m", m), ("n", n), ("k", k)];
        let factors = [("alpha", 1.5), ("beta", 0.5)];
        let arrays = [("a", &a[..]), ("b", &b[..]), ("c", &y[..])];
        let Some(got) = run(
            &c,
            "gemm",
            &arrays,
            &sizes,
            &factors,
            [n.div_ceil(16), m.div_ceil(16), 1],
        ) else {
            continue;
        };
        let mut expected = Vec::new();
        for i in 0..m * n {
            let dot: f32 = (0..k).map(|l| a[i / n * k + l] * b[l * n + i % n]).sum();
            expected.push(1.5 * dot + 0.5 * y[i]);
        }
        assert_close("gemm", &got, &expected);

        let arrays = [("matrix", &a[..]), ("vector", &b[..k]), ("result", &y[..m])];
        let Some(got) = run(
            &c,
            "gemv",
            &arrays,
            &[("M", m), ("N", k)],
            &factors,
            [1, 1, 1],
        ) else {
            continue;
        };
        let row = |i: usize| -> f32 { (0..k).map(|l| a[i * k + l] * b[l]).sum() };
        let expected: Vec<f32> = (0..m).map(|i| 1.5 * row(i) + 0.5 * y[i]).collect();
        assert_close("gemv", &got, &expected);

        // stride 2, padding 1, a kernel of 3
        let x = values(41, 0.6);
        let w = [0.5, -1.0, 2.0];
        let arrays = [
            ("input", &x[..]),
            ("kernel_data", &w[..]),
            ("output", &[0.0; 21][..]),
        ];
        let sizes = [
            ("input_length", 41),
            ("kernel_length", 3),
            ("output_length", 21),
            ("stride", 2),
            ("padding", 1),
        ];
        let Some(got) = run(&c, "conv1d", &arrays, &sizes, &[], [1, 1, 1]) else {
            continue;
        };
        let at = |i: usize| {
            if i == 0 {
                0.0
            } else {
                x.get(i - 1).copied().unwrap_or(0.0)
            }
        };
        let expected: Vec<f32> = (0..21)
            .map(|i| (0..3).map(|j| w[j] * at(2 * i + j)).sum())
            .collect();
        assert_close("conv1d", &got, &expected);

        // two images with three channels of 9 x 7
        let (h, l) = (9, 7);
        let x = values(2 * 3 * h * l, 0.8);
        let pixel = |b: usize, ch: usize, i: usize, j: usize| x[((b * 3 + ch) * h + i) * l + j];
        let (oh, ol) = (4, 3);
        let shared = [
            ("batch_size", 2),
            ("input_height", h),
            ("input_width", l),
            ("output_height", oh),
            ("output_width", ol),
            ("stride_y", 2),
            ("stride_x", 2),
        ];
        let groups = [1, (3 * ol).div_ceil(16), 2];
        let zeros = vec![0.0; 2 * 3 * oh * ol];
        type Fold = fn(&[f32]) -> f32;
        let pools: [(&str, Fold); 2] = [
            ("max_pool2d", |x| x.iter().copied().fold(f32::MIN, f32::max)),
            ("avg_pool2d", |x| x.iter().sum::<f32>() / x.len() as f32),
        ];
        for (name, f) in pools {
            let sizes = [
                &shared[..],
                &[("channels", 3), ("pool_height", 2), ("pool_width", 3)],
            ];
            let arrays = [("input", &x[..]), ("output", &zeros[..])];
            let Some(got) = run(&c, name, &arrays, &sizes.concat(), &[], groups) else {
                continue;
            };
            let mut expected = Vec::new();
            for o in 0..zeros.len() {
                let (ch, i, j) = (o / (oh * ol), o / ol % oh, o % ol);
                let window: Vec<f32> = (0..6)
                    .map(|p| pixel(ch / 3, ch % 3, 2 * i + p / 3, 2 * j + p % 3))
                    .collect();
                expected.push(f(&window));
            }
            assert_close(name, &got, &expected);
        }

        let w = values(2 * 3 * 3 * 3, 0.5);
        let sizes = [
            &shared[..],
            &[
                ("in_channels", 3),
                ("out_channels", 2),
                ("kernel_height", 3),
                ("kernel_width", 3),
            ],
            &[("padding_y", 0), ("padding_x", 0)],
        ];
        let zeros = vec![0.0; 2 * 2 * oh * ol];
        let arrays = [
            ("input", &x[..]),
            ("kernel_data", &w[..]),
            ("output", &zeros[..]),
        ];
        let Some(got) = run(&c, "conv2d", &arrays, &sizes.concat(), &[], groups) else {
            continue;
        };
        let mut expected = Vec::new();
        for o in 0..zeros.len() {
            let (b, q, i, j) = (o / (2 * oh * ol), o / (oh * ol) % 2, o / ol % oh, o % ol);
            let term = |p: usize| {
                let (ch, u, v) = (p / 9, p / 3 % 3, p % 3);
                pixel(b, ch, 2 * i + u, 2 * j + v) * w[q * 27 + p]
            };
            expected.push((0..27).map(term).sum());
        }
        assert_close("conv2d", &got, &expected);
    }
}

#[test]
fn registered_optimizers_and_integrators() {
    for c in contexts() {
        if kernel(&c, "sgd_optimizer").is_none() {
            continue; // none of them exists for this backend, see NOT_FOR_METAL
        }
        let (p, g) = (values(N, 0.3), values(N, 1.1));
        let (m, v) = (values(N, 0.7), vec![0.2_f32; N]);
        let groups = [N.div_ceil(256), 1, 1];
        // the parameters come last, so that they are read back
        let step = |name: &str, state: &[(&str, &[f32])], floats: &[(&str, f32)]| {
            let arrays = [&[("grads", &g[..])], state, &[("params", &p[..])]].concat();
            run(&c, name, &arrays, &[("n", N)], floats, groups).expect("a kernel")
        };
        let check = |name: &str, got: &[f32], f: &dyn Fn(usize) -> f32| {
            assert_close(name, got, &(0..N).map(f).collect::<Vec<_>>());
        };
        let got = step(
            "sgd_optimizer",
            &[("momentum_buf", &m)],
            &[("lr", 0.1), ("momentum_factor", 0.9)],
        );
        check("sgd", &got, &|i| p[i] - 0.1 * (0.9 * m[i] + g[i]));
        let floats = [
            ("lr", 0.1),
            ("beta1", 0.9),
            ("beta2", 0.99),
            ("eps", 1e-3),
            ("weight_decay", 0.0),
            ("bias_correction1", 0.19),
            ("bias_correction2", 0.0199),
        ];
        let got = step("adam_optimizer", &[("m", &m), ("v", &v)], &floats);
        check("adam", &got, &|i| {
            let first = (0.9 * m[i] + 0.1 * g[i]) / 0.19;
            let second = (0.99 * v[i] + 0.01 * g[i] * g[i]) / 0.0199;
            p[i] - 0.1 * first / (second.sqrt() + 1e-3)
        });
        let floats = [("lr", 0.1), ("decay", 0.9), ("epsilon", 1e-3)];
        let got = step("rmsprop_optimizer", &[("cache", &v)], &floats);
        check("rmsprop", &got, &|i| {
            p[i] - 0.1 * g[i] / ((0.9 * v[i] + 0.1 * g[i] * g[i]).sqrt() + 1e-3)
        });
        let got = step(
            "adagrad_optimizer",
            &[("cache", &v)],
            &[("lr", 0.1), ("epsilon", 1e-3)],
        );
        check("adagrad", &got, &|i| {
            p[i] - 0.1 * g[i] / ((v[i] + g[i] * g[i]).sqrt() + 1e-3)
        });
        let floats = [
            ("lr", 0.1),
            ("weight_decay", 0.01),
            ("param_norm", 3.0),
            ("grad_norm", 2.0),
        ];
        let got = step("lamb_optimizer", &[], &floats);
        check("lamb", &got, &|i| p[i] - 0.1 * 1.5 * (g[i] + 0.01 * p[i]));

        // the test equation dy/dt = -y
        let zeros = vec![0.0; N];
        let mut k: Vec<Vec<f32>> = Vec::new();
        for (stage, factor) in [0.0, 0.5, 0.5, 1.0].into_iter().enumerate() {
            let previous = if stage == 0 { &zeros } else { &k[stage - 1] };
            let names = ["k1", "k2", "k3", "k4"];
            let mut arrays = vec![("y", &p[..])];
            if stage > 0 {
                arrays.push((names[stage - 1], &previous[..]));
            }
            arrays.push((names[stage], &zeros[..]));
            let name = format!("rk4_stage{}", stage + 1);
            let Some(got) = run(
                &c,
                &name,
                &arrays,
                &[("n", N)],
                &[("t", 0.0), ("h", 0.1)],
                groups,
            ) else {
                continue;
            };
            check(&name, &got, &|i| -0.1 * (p[i] + factor * previous[i]));
            k.push(got);
        }
        let arrays = [
            ("y", &p[..]),
            ("k1", &k[0]),
            ("k2", &k[1]),
            ("k3", &k[2]),
            ("k4", &k[3]),
        ];
        let arrays = [&arrays[..], &[("y_new", &zeros[..])]].concat();
        let Some(got) = run(&c, "rk4_combine", &arrays, &[("n", N)], &[], groups) else {
            continue;
        };
        check("rk4", &got, &|i| p[i] * 0.904_837_5);
        let arrays = [("y1", &p[..]), ("y2", &g[..]), ("err", &zeros[..])];
        let Some(got) = run(
            &c,
            "error_estimate",
            &arrays,
            &[("n", N)],
            &[("rtol", 0.1), ("atol", 0.2)],
            groups,
        ) else {
            continue;
        };
        check("error", &got, &|i| {
            (p[i] - g[i]).abs() / (0.2 + 0.1 * p[i].abs().max(g[i].abs()))
        });
    }
}

/// The variants that a program gets through `get_specialized_kernel`
#[test]
fn specialized_kernels() {
    let parameters = || KernelParams::new(DataType::Float32);
    for c in contexts() {
        let x = values(700, 0.9);
        type Fold = fn(&[f32]) -> f32;
        let norms: [(&str, Fold); 3] = [
            ("l1", |x| x.iter().map(|x| x.abs()).sum()),
            ("l2", |x| x.iter().map(|x| x * x).sum()),
            ("inf", |x| x.iter().map(|x| x.abs()).fold(0.0, f32::max)),
        ];
        for (name, f) in norms {
            let chosen = parameters().with_string_param("norm_type", name);
            let kernel = c
                .get_specialized_kernel("norm_l2", &chosen)
                .expect("a norm");
            let arrays = [("input", &x[..]), ("output", &[0.0; 2][..])];
            let got = launch(&c, &kernel, &arrays, &[("n", 700)], &[], [2, 1, 1]);
            for (g, e) in got.iter().zip(x.chunks(512).map(f)) {
                assert!(
                    (g - e).abs() <= 1e-4 * e,
                    "{} norm {name}: {g} {e}",
                    c.backend()
                );
            }
        }
        // the factor is part of the kernel and need not be set again
        let chosen = parameters().with_numeric_param("alpha", 1.5);
        let kernel = c.get_specialized_kernel("axpy", &chosen).expect("axpy");
        let y = values(700, 0.2);
        let arrays = [("x", &x[..]), ("y", &y[..])];
        let got = launch(
            &c,
            &kernel,
            &arrays,
            &[("n", 700)],
            &[("alpha", 7.0)],
            [3, 1, 1],
        );
        assert_close(
            "axpy",
            &got,
            &x.iter()
                .zip(&y)
                .map(|(x, y)| 1.5 * x + y)
                .collect::<Vec<_>>(),
        );
    }
}

/// Two kernels for complex numbers have a source for Metal only.
#[test]
fn complex_kernels_for_metal() {
    for c in contexts() {
        if c.backend() != GpuBackend::Metal {
            continue;
        }
        let a = values(N, 0.3);
        let arrays = [("input", &a[..]), ("output", &vec![0.0; N][..])];
        let got = run(
            &c,
            "complex_conjugate",
            &arrays,
            &[("n", N / 2)],
            &[],
            [2, 1, 1],
        );
        let expected: Vec<f32> = a
            .iter()
            .enumerate()
            .map(|(i, x)| if i % 2 == 0 { *x } else { -x })
            .collect();
        assert_close("conjugate", &got.expect("a kernel"), &expected);

        let (m, n, k) = (20, 33, 18);
        let (a, b) = (values(2 * m * k, 0.1), values(2 * k * n, 0.2));
        let zeros = vec![0.0; 2 * m * n];
        let arrays = [("A", &a[..]), ("B", &b[..]), ("C", &zeros[..])];
        let sizes = [("M", m), ("N", n), ("K", k)];
        let groups = [n.div_ceil(16), m.div_ceil(16), 1];
        let got = run(&c, "complex_matmul", &arrays, &sizes, &[], groups).expect("a kernel");
        let mut expected = zeros.clone();
        for i in 0..m * n * k {
            let (row, col, l) = (i / (n * k), i / k % n, i % k);
            let (u, v) = (2 * (row * k + l), 2 * (l * n + col));
            let out = 2 * (row * n + col);
            expected[out] += a[u] * b[v] - a[u + 1] * b[v + 1];
            expected[out + 1] += a[u] * b[v + 1] + a[u + 1] * b[v];
        }
        assert_close("complex product", &got, &expected);
    }
}

/// Kernels without an implementation for a backend, or with several passes, are errors.
#[test]
fn registered_kernels_that_cannot_run() {
    for c in contexts() {
        let missing: &[&str] = match c.backend() {
            GpuBackend::Metal => &NOT_FOR_METAL,
            _ => &["fft_1d_forward", "complex_conjugate", "complex_matmul"],
        };
        for name in missing {
            let error = c.get_kernel(name).err();
            let expected = matches!(error, Some(GpuError::BackendNotImplemented(_)));
            assert!(expected, "{} {name}: {error:?}", c.backend());
        }
        for name in ["softmax", "mean_reduce", "std_dev_reduce"] {
            let error = c
                .get_kernel(name)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default();
            assert!(
                error.contains("entry points"),
                "{} {name}: {error}",
                c.backend()
            );
        }
    }
}
