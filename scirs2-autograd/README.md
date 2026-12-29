# scirs2-autograd

[![crates.io](https://img.shields.io/crates/v/scirs2-autograd.svg)](https://crates.io/crates/scirs2-autograd)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-autograd)](https://docs.rs/scirs2-autograd)
[![Version](https://img.shields.io/badge/version-0.6.8-green)]()
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

Automatic differentiation engine for Rust, part of the [SciRS2](https://github.com/cool-japan/scirs) scientific computing ecosystem.

## Overview

`scirs2-autograd` provides automatic differentiation with lazy tensor evaluation, enabling efficient gradient computation for scientific computing and machine learning. It supports reverse-mode AD (backpropagation), forward-mode AD (JVP), higher-order derivatives, gradient checkpointing, and a rich set of differentiable mathematical operations.

**0.6.8:** about 200 gradients were compared with finite differences and PyTorch. Many were zero or wrong without an error; they are right now, or evaluating them is an error that says why. Gradients that are not implemented: `q` and `t` of `schur`, `r` of `qr` with pivoting, `s` of the randomized SVD, `trigamma`. `conv2d_transpose` agrees with PyTorch; with 0.6.7 and older the gradient of its filter could read past the end of a buffer for a batch of images whose height is above their width. Known issue: the layers and most matrix operations in `integration` have no effect; use `tensor_ops`. See CHANGELOG.md `[0.6.8]`.

**Fixed in 0.6.5 — the headline fix of this release:** the live backward-pass dispatcher (`gradient.rs`, previously a ~670-line if/else chain keyed on `Op::name()` strings) covered only 58 of 281 differentiable op implementations; anything it didn't recognize silently fell through to an identity gradient, with no error or warning. Dispatch now consults each op's own `Op::grad()` implementation for anything the override table doesn't special-case, fixing roughly 223 wrong-or-absent gradients — including every elementary math function (`sqrt`/`exp`/`ln`/trig/hyperbolic-trig/`log2`/`log10`/`abs`) and activation (`softplus`/`elu`/`swish`/`gelu`/`mish`). Also fixed: `reduce_sum`/`transpose`/`gather` were only correct under an all-ones cotangent, `reduce_mean` lost its `1/N` factor, `sigmoid_cross_entropy` and `BatchMatMul` were misidentified by fragile substring matching (`contains("Sigmoid")`, `ends_with("MatMul")`), `concat`/`einsum`/`tensordot` panicked during backprop, and `SymmetricEigenOp` now genuinely diagonalizes via cyclic Jacobi (`tensor_ops::matrix_calculus::symmetric_eigen`) instead of separate per-size special cases. The public custom-gradient API (`custom_op`, `scale_gradient`, `selective_stop_gradient`, `detach` in `custom_gradient.rs`) was a complete no-op regardless of the user's backward closure — now genuinely functional. See [CHANGELOG.md](../CHANGELOG.md) `[0.6.5]` for full detail.

## Features

### Core Differentiation
- Reverse-mode AD (VJP / backpropagation) via tape-based gradient accumulation
- Forward-mode AD (JVP / Jacobian-vector products)
- Higher-order derivatives: Hessian, Hessian-vector products
- Dynamic computation graphs (eager-friendly construction)
- Lazy evaluation: build the graph, evaluate only when needed

### Gradient Utilities
- Finite difference numerical differentiation
- Gradient checking / verification utilities

### Memory and Performance
- Gradient checkpointing (recompute-based)
- Adaptive checkpointing based on tensor size threshold
- Checkpoint groups for multi-output operations
- Memory pooling and in-place operation support
- SIMD-accelerated element-wise operations
- Parallel processing with work-stealing thread pool

### Functional Transforms
- `grad` - gradient of a scalar output w.r.t. inputs
- `jacobian` - full Jacobian matrix computation
- `hessian` - second-order partial derivatives
- `vmap`-like vectorized map over batch dimensions
- Functional API for composable transforms

### Implicit Differentiation
- Differentiation through the implicit function theorem

### Lazy Evaluation and JIT
- Computation graph construction without immediate execution
- Graph-level optimizations: constant folding, CSE, loop fusion
- JIT-like fusion of element-wise operations

### Optimizers (with State Management)
- SGD (with momentum)
- AdaGrad
- Adam, AdamW
- Learning rate schedulers: step, exponential, cosine annealing
- Gradient clipping (norm-based and value-based)
- Namespace-based variable management for multi-model setups

### Differentiable Mathematical Operations
- Arithmetic: add, sub, mul, div, pow with broadcasting
- Linear algebra: matmul, batch matmul, matrix inverse, determinant
- Decompositions with gradients: QR, SVD, Cholesky, LU
- Matrix functions: exp, log, sqrt, power, matrix exponential
- Matrix norms: Frobenius, spectral, nuclear
- Reductions: sum, mean, max, min, variance
- Activation functions: ReLU, Sigmoid, Tanh, Softmax, GELU, Swish, Mish
- Loss functions: MSE, cross-entropy, sparse categorical cross-entropy
- Convolution: Conv2D, transposed convolution, max pooling
- Tensor manipulation: reshape, slice, concat, pad, advanced indexing

### Debugging and Visualization
- Computation graph visualization (DOT / Graphviz output)
- Gradient tape inspection
- NaN/Inf detection hooks
- Step-by-step execution tracing

### Distributed Gradient Computation
- Gradient aggregation across workers
- All-reduce primitives for distributed training

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
scirs2-autograd = "0.6.8"
```

For OxiBLAS-accelerated matrix operations (recommended):

```toml
[dependencies]
scirs2-autograd = { version = "0.6.8", features = ["blas"] }
```

### Basic Differentiation

```rust
use scirs2_autograd as ag;
use ag::tensor_ops as T;

ag::run(|ctx: &mut ag::Context<f64>| {
    let x = ctx.placeholder("x", &[]);
    let y = ctx.placeholder("y", &[]);

    // z = 2x^2 + 3y + 1
    let z = 2.0 * x * x + 3.0 * y + 1.0;

    // dz/dy = 3 (constant)
    let dz_dy = &T::grad(&[z], &[y])[0];
    println!("dz/dy = {:?}", dz_dy.eval(ctx)); // => 3.0

    // dz/dx at x=2 => 4*2 = 8
    let dz_dx = &T::grad(&[z], &[x])[0];
    let x_val = scirs2_core::ndarray::arr0(2.0_f64);
    let result = ctx.evaluator()
        .push(dz_dx)
        .feed(x, x_val.view().into_dyn())
        .run()[0].clone();
    println!("dz/dx at x=2: {:?}", result); // => 8.0

    // Second-order: d^2z/dx^2 = 4
    let d2z_dx2 = &T::grad(&[dz_dx], &[x])[0];
    println!("d2z/dx2 = {:?}", d2z_dx2.eval(ctx)); // => 4.0
});
```

### Neural Network Training

```rust
use scirs2_autograd as ag;
use ag::ndarray_ext::{self, ArrayRng};
use ag::optimizers::adam::Adam;
use ag::prelude::*;
use ag::tensor_ops::*;

let mut env = ag::VariableEnvironment::new();
let mut rng = ArrayRng::<f32>::default();
env.name("w1").set(rng.glorot_uniform(&[4, 16]));
env.name("b1").set(ndarray_ext::zeros(&[1, 16]));
env.name("w2").set(rng.glorot_uniform(&[16, 2]));
env.name("b2").set(ndarray_ext::zeros(&[1, 2]));
let var_ids = env.default_namespace().current_var_ids();
let adam = Adam::default("adam", var_ids, &mut env);

let x_batch = rng.standard_normal(&[8, 4]);
let y_batch = ndarray_ext::zeros::<f32>(&[8, 1]); // class 0 for all samples
for _epoch in 0..5 {
    env.run(|ctx| {
        let x = ctx.placeholder("x", &[-1, 4]);
        let y = ctx.placeholder("y", &[-1, 1]);
        let (w1, b1) = (ctx.variable("w1"), ctx.variable("b1"));
        let (w2, b2) = (ctx.variable("w2"), ctx.variable("b2"));

        let hidden = relu(matmul(x, w1) + b1);
        let logits = matmul(hidden, w2) + b2;
        let loss = reduce_mean(sparse_softmax_cross_entropy(logits, y), &[0], false);

        let params = &[w1, b1, w2, b2];
        let grads = &grad(&[loss], params);
        let feeder = ag::Feeder::new()
            .push(x, x_batch.view())
            .push(y, y_batch.view());
        adam.update(params, grads, ctx, feeder);
    });
}
```

### Gradient Checkpointing

```rust
use scirs2_autograd as ag;
use ag::tensor_ops as T;

ag::run(|ctx: &mut ag::Context<f32>| {
    let input = T::ones(&[128, 128], ctx);
    let w = T::ones(&[128, 128], ctx);

    // Mark an intermediate tensor for recomputation in the backward pass
    let hidden = T::checkpoint(&T::matmul(input, w));

    // Adaptive: only tensors larger than 1 MB
    let large = T::adaptive_checkpoint(&T::matmul(hidden, w), 1_000_000);
    println!("{:?}", T::sum_all(large).eval(ctx));
});
```

### JVP and VJP

```rust
use scirs2_autograd::forward_mode::{jvp, DualNumber};
use scirs2_core::ndarray::array;

// Jacobian-vector product with one forward pass: f(x) = [sin(x0), x0 x1] at (0, 1), direction (1, 0)
let f = |x: &[DualNumber<f64>]| vec![x[0].sin(), x[0] * x[1]];
let product = jvp(f, &array![0.0, 1.0], &array![1.0, 0.0]);
assert_eq!(product, array![1.0, 1.0]);

// The vector-Jacobian product (reverse mode) of a graph is `higher_order::vjp`
```

## Feature Flags

| Flag | Description |
|------|-------------|
| `blas` | OxiBLAS-accelerated matrix operations (pure Rust BLAS) |
| `simd` | SIMD-accelerated element-wise operations |
| `gpu` | GPU acceleration support (delegates to `scirs2-core/gpu`) |
| `symbolic` | `scirs2-symbolic` EML tape backend (`symbolic_backend::EmlOp`, `tape::eml_tape`) — a `Tensor` constructed from a `LoweredOp` flows gradients through the EML symbolic kernel by provenance dispatch instead of the float tape |

## Related Crates

- [`scirs2-neural`](../scirs2-neural) - Neural network building blocks
- [`scirs2-optimize`](../scirs2-optimize) - Optimization algorithms
- [SciRS2 project](https://github.com/cool-japan/scirs)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
