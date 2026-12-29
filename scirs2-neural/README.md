# scirs2-neural

[![crates.io](https://img.shields.io/crates/v/scirs2-neural.svg)](https://crates.io/crates/scirs2-neural)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-neural)](https://docs.rs/scirs2-neural)
[![Status](https://img.shields.io/badge/status-stable-brightgreen.svg)](TODO.md)

A neural network library for Rust, part of the [SciRS2](https://github.com/cool-japan/scirs) scientific computing ecosystem.

**0.6.8:** softmax for a batch: `Softmax` and the activation "softmax" of `Dense` normalized over the wrong elements. Results and training of every model with a softmax layer change, unless its batch had one row. Initial weights, `Conv2D`, `Dense`, attention, graph and residual layers were wrong in parts of their values or gradients; 33 stacks of layers are tested against finite differences now. `Sequential::fit` and `distillation::distill` train. Known issue: `gpu::NeuralOps::softmax_forward` for three and more dimensions. See CHANGELOG.md `[0.6.8]`.

**0.6.7:** `linalg::batch_matmul` returned wrong results above the block size of `scirs2-core`, and `linalg::batch_matmul_backward` a wrong gradient for the first factor from 64 elements on (`f32` and `f64`). See CHANGELOG.md `[0.6.7]`.

**0.6.6:** `GELU::new()`, documented as the exact GELU, used a tanh form with a wrong sqrt(pi/2) factor (GELU(1) = 0.932, true 0.8413) and is now exact; the 4.1 MB `src/layers/test_neural_network_demo` executable is excluded from the crates.io package. See CHANGELOG.md `[0.6.6]`.

## Overview

`scirs2-neural` provides neural network building blocks, training utilities, and advanced capabilities including Spiking Neural Networks, Graph Neural Networks, Reinforcement Learning, and generative models. The library is designed for research and for applications in Rust.

**Status (0.6.8):** Stable. `Lstm` (`layers/recurrent/lstm.rs`), the `Transformer` encoder/decoder stack (`transformer/`), and the `BatchNorm`/`LayerNorm` (`layers/normalization.rs`) plus `RMSNorm`/`GroupNorm`/`InstanceNorm`/`WeightNorm` (`layers/norm_variants.rs`) layers gained real `backward()` implementations computing genuine parameter/input gradients in 0.6.5 — these paths previously returned a zero or input-shaped placeholder gradient, so gradient descent silently failed to learn through them even though forward inference was already correct. Last full suite verification: `cargo test -p scirs2-neural` passed 1960 tests with default features and 2009 with `--all-features` (2026-12-28, 0 failed; 186 documentation examples pass — see [TODO.md](TODO.md)); 0 `todo!()`/`unimplemented!()` stubs remain in `src/`. A small number of peripheral export/packaging formats intentionally return "not yet implemented" errors rather than panicking — see [TODO.md](TODO.md) for details.

## Features

### Core Layers
- `Dense` with configurable activations, `Embedding`, `PositionalEmbedding`, `PatchEmbedding`
- `Conv2D`, `MaxPool2D`, `AvgPool2D`, `GlobalAvgPool2D`
- `LSTM`, `RNN` and thread-safe recurrent layers, LSTM and GRU cells, bidirectional wrapper
- `BatchNorm`, `LayerNorm`, `LayerNorm2D`, `GroupNorm`, `InstanceNorm`, `RMSNorm`, `WeightNorm`
- `Dropout`, L1 and L2 activity regularization

### Attention
- Multi-head, self- and cross-attention, causal masks
- Grouped-query and multi-query attention with key-value caches
- Flash attention (tiled), sparse and sliding-window patterns
- Rotary position embeddings (RoPE), ALiBi

### Architectures
- `Sequential` models, transformer encoder and decoder
- BERT, GPT, ViT, CLIP (image and text encoder), ConvNeXt, ResNet, VGG, EfficientNet, MobileNet, MLP-Mixer, Mamba, Seq2Seq
- Capsule networks with dynamic routing
- Graph layers: GCN, GAT, GIN, GraphSAGE; DiffPool and global pooling
- Spiking neurons (leaky integrate-and-fire), spike-timing dependent plasticity, population coding
- Generative models: DDPM, flow matching, score matching, VQ-VAE

### Training
- `Sequential::fit` and `train_batch`, validation split, shuffling, callbacks (early stopping, model checkpoints, learning rate schedules)
- Knowledge distillation (response, feature and attention based)
- Gradient clipping, accumulation and checkpointing
- Quantization (int4, int8, GPTQ, quantization-aware training)
- Reinforcement learning: PPO, DQN, SAC, actor-critic, uniform and prioritized replay buffers

### Activation Functions
- ReLU, GELU, Swish/SiLU, Mish, Sigmoid, Tanh, Softmax

### Loss Functions
- MSE, MAE, Huber, cross-entropy, focal, contrastive and triplet loss

### Optimizers
- SGD, momentum SGD, Adam, AdamW, RAdam, AdaGrad, RMSprop
- Learning rate schedules: step decay, cosine annealing and others

### Serialization and Deployment
- Saving and loading of models and weights
- Real host-target code generation: compiles packaged models to native binaries / C-shared-libraries via `cargo build --release`

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
scirs2-neural = "0.6.8"
```

With optional features:

```toml
[dependencies]
scirs2-neural = { version = "0.6.8", features = ["gpu"] }
```

### Building a Sequential MLP

```rust
use scirs2_neural::prelude::*;
use scirs2_core::random::rng;

// `Result` is the one of the prelude, with the error type `NeuralError`
fn main() -> Result<()> {
    let mut rng = rng();

    let mut model = Sequential::<f32>::new();
    model.add(Dense::new(784, 256, Some("relu"), &mut rng)?);
    model.add(Dense::new(256, 128, Some("relu"), &mut rng)?);
    model.add(Dense::new(128, 10, None, &mut rng)?);

    println!("Model: {} layers", model.len());
    Ok(())
}
```

### Using Transformer Attention

```rust
use scirs2_neural::layers::{AttentionConfig, MultiHeadAttention};
use scirs2_core::random::rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = rng();
    // 8 heads, 64-dim model (head_dim = d_model / num_heads = 8)
    let config = AttentionConfig {
        num_heads: 8,
        head_dim: 8,
        dropout_prob: 0.0,
        causal: false,
        scale: None,
    };
    let attn = MultiHeadAttention::<f32>::new(64, config, &mut rng)?;
    Ok(())
}
```

### Knowledge Distillation

```rust
use scirs2_neural::distillation::{DistillationMethod, DistillationTrainer};
use scirs2_core::ndarray::array;
use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut trainer = DistillationTrainer::<f64>::new(DistillationMethod::ResponseBased {
        temperature: 4.0,
        alpha: 0.7, // weight for soft-target (teacher) loss
        beta: 0.3,  // weight for true-label loss
    });
    let student_logits = array![[2.0_f64, 1.0, 0.5], [0.1, 3.0, 1.2]].into_dyn();
    let teacher_logits = array![[1.8_f64, 1.1, 0.6], [0.0, 2.8, 1.0]].into_dyn();
    let true_labels = array![[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0]].into_dyn(); // one-hot
    // The response-based loss reads the entry "output"
    let loss = trainer.compute_distillation_loss(
        &HashMap::from([("output".to_string(), teacher_logits)]),
        &HashMap::from([("output".to_string(), student_logits)]),
        Some(&true_labels),
    )?;
    println!("distillation loss: {loss}");
    Ok(())
}
```

### Graph Neural Network

```rust
use scirs2_neural::gnn::{GATLayer, GCNLayer};
use scirs2_neural::gnn::gcn::Activation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gcn = GCNLayer::new(32, 64, Activation::ReLU);
    let gat = GATLayer::new(64, 32, 4); // 4 attention heads
    Ok(())
}
```

## Examples

See `examples/image_classification.rs` for a complete image classification pipeline with convolutional networks.

## Feature Flags

| Flag | Description |
|------|-------------|
| `gpu` | GPU device detection and acceleration via `scirs2-core::gpu` |
| `metrics_integration` | `ScirsMetricsCallback` adapter for computing training/eval metrics via `scirs2-metrics` |
| `symbolic` | Symbolic weight initialization, formula extraction, and closed-form RoPE attention via `scirs2-symbolic` |
| `legacy_serialization` | Legacy model save/load format and runtime-binary packaging path |

Rayon-based parallelism and SIMD-accelerated ops are always enabled via the `scirs2-core` dependency (not separate toggles on this crate).

## Related Crates

- [`scirs2-autograd`](../scirs2-autograd) - Automatic differentiation engine
- [`scirs2-linalg`](../scirs2-linalg) - Linear algebra primitives
- [`scirs2-optimize`](../scirs2-optimize) - Optimization algorithms
- [SciRS2 project](https://github.com/cool-japan/scirs)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
