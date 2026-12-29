//! Pre-defined neural network architectures
//!
//! This module provides implementations of popular neural network architectures
//! for computer vision, natural language processing, and other domains.

pub mod bert;
pub mod clip;
pub mod convnext;
pub mod efficientnet;
pub mod fusion;
pub mod gpt;
pub mod mamba;
pub mod mlp_mixer;
pub mod mobilenet;
pub mod resnet;
pub mod seq2seq;
pub mod vgg;
pub mod vit;
pub use bert::{BertConfig, BertModel};
pub use clip::{CLIPConfig, CLIPTextConfig, CLIPTextEncoder, CLIPVisionEncoder, CLIP};
pub use convnext::{
    ConvNeXt, ConvNeXtBlock, ConvNeXtConfig, ConvNeXtDownsample, ConvNeXtStage, ConvNeXtVariant,
};
pub use efficientnet::{EfficientNet, EfficientNetConfig, EfficientNetStage, MBConvConfig};
pub use fusion::{
    BilinearFusion, CrossModalAttention, FeatureAlignment, FeatureFusion, FeatureFusionConfig,
    FiLMModule, FusionMethod,
};
pub use gpt::{GPTConfig, GPTModel};
pub use mamba::{Mamba, MambaBlock, MambaConfig, S4Layer, SelectiveSSM};
pub use mlp_mixer::{MLPMixer, MLPMixerConfig, MixerBlock, MixerMLP};
pub use mobilenet::{MobileNet, MobileNetConfig, MobileNetVersion};
pub use resnet::{ResNet, ResNetBlock, ResNetConfig, ResNetLayer};
pub use seq2seq::{
    Attention, AttentionType, RNNCellType, Seq2Seq, Seq2SeqConfig, Seq2SeqDecoder, Seq2SeqEncoder,
};
pub use vgg::{VGGConfig, VGGVariant, VGG};
pub use vit::{ViTConfig, VisionTransformer};

/// Error of the backward pass of a model that has none yet
///
/// Passing the gradient through unchanged would train the model with wrong numbers.
pub(crate) fn no_gradient<T>(model: &str) -> crate::error::Result<T> {
    Err(crate::error::NeuralError::NotImplementedError(format!(
        "{model} has no backward pass yet: it can compute outputs, but it cannot be trained"
    )))
}

/// Compares the gradient of `sum(output * g)` with respect to the input with finite differences.
#[cfg(test)]
pub(crate) fn check_input_gradient(layer: &dyn crate::layers::Layer<f64>, shape: &[usize]) {
    use scirs2_core::ndarray::{Array, IxDyn};
    let wave = |shape: &[usize], mut x: f64| {
        Array::from_shape_simple_fn(IxDyn(shape), || {
            x += 1.0;
            (x * x * 0.37 + x).sin()
        })
    };
    let x = wave(shape, 0.3);
    let g = wave(layer.forward(&x).expect("output").shape(), 7.0);
    let found = layer.backward(&x, &g).expect("gradient");
    let h = 1e-5;
    for (k, found) in found.iter().enumerate() {
        let loss = |d: f64| {
            let mut x = x.clone();
            *x.iter_mut().nth(k).expect("element") += d;
            (layer.forward(&x).expect("output") * &g).sum()
        };
        let slope = (loss(h) - loss(-h)) / (2.0 * h);
        assert!(
            (slope - found).abs() < 1e-7,
            "element {k}: {found} instead of {slope}"
        );
    }
}
