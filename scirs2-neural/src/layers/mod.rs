//! Neural network layers implementation
//!
//! This module provides implementations of various neural network layers
//! such as dense (fully connected), attention, convolution, pooling, etc.
//! Layers are the fundamental building blocks of neural networks.

use crate::error::Result;
use scirs2_core::ndarray::{Array, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::Debug;

/// Base trait for neural network layers
///
/// This trait defines the core interface that all neural network layers must implement.
/// It supports forward propagation, backpropagation, parameter management, and
/// training/evaluation mode switching.
pub trait Layer<F: Float + Debug + ScalarOperand + NumAssign>: Send + Sync {
    /// Forward pass of the layer
    ///
    /// Computes the output of the layer given an input tensor.
    fn forward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>>;

    /// Backward pass of the layer to compute gradients
    ///
    /// Computes gradients with respect to the layer's input, which is needed
    /// for backpropagation.
    fn backward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
        grad_output: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>>;

    /// Update the layer parameters with the given learning rate
    fn update(&mut self, learningrate: F) -> Result<()>;

    /// Get the layer as a dyn Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Get the layer as a mutable dyn Any for downcasting
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    /// Get the parameters of the layer
    fn params(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>> {
        Vec::new()
    }

    /// Get the gradients of the layer parameters, in the order of [`Layer::params`]
    ///
    /// They belong to the last call of [`Layer::backward`]. A layer that returns fewer gradients
    /// than parameters is trained through [`Layer::update`] alone.
    fn gradients(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>> {
        Vec::new()
    }

    /// Set the gradients of the layer parameters
    fn set_gradients(
        &mut self,
        _gradients: &[Array<F, scirs2_core::ndarray::IxDyn>],
    ) -> Result<()> {
        Ok(())
    }

    /// Set the parameters of the layer
    fn set_params(&mut self, _params: &[Array<F, scirs2_core::ndarray::IxDyn>]) -> Result<()> {
        Ok(())
    }

    /// Set the layer to training mode (true) or evaluation mode (false)
    fn set_training(&mut self, _training: bool) {
        // Default implementation: do nothing
    }

    /// Get the current training mode
    fn is_training(&self) -> bool {
        true // Default implementation: always in training mode
    }

    /// Get the type of the layer (e.g., "Dense", "Conv2D")
    fn layer_type(&self) -> &str {
        "Unknown"
    }

    /// Get the number of trainable parameters in this layer
    fn parameter_count(&self) -> usize {
        0
    }

    /// Get a detailed description of this layer
    fn layer_description(&self) -> String {
        format!("type:{}", self.layer_type())
    }

    /// Get the input shape if known
    fn inputshape(&self) -> Option<Vec<usize>> {
        None
    }

    /// Get the output shape if known  
    fn outputshape(&self) -> Option<Vec<usize>> {
        None
    }

    /// Get the name of the layer if set
    fn name(&self) -> Option<&str> {
        None
    }
}

/// Trait for layers with parameters (weights, biases)
pub trait ParamLayer<F: Float + Debug + ScalarOperand + NumAssign>: Layer<F> {
    /// Get the parameters of the layer as a vector of arrays
    fn get_parameters(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>>;

    /// Get the gradients of the parameters
    fn get_gradients(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>>;

    /// Set the parameters
    fn set_parameters(&mut self, params: Vec<Array<F, scirs2_core::ndarray::IxDyn>>) -> Result<()>;
}

/// Information about a layer for visualization purposes
#[derive(Debug, Clone)]
pub struct LayerInfo {
    /// Index of the layer in the sequence
    pub index: usize,
    /// Name of the layer
    pub name: String,
    /// Type of the layer
    pub layer_type: String,
    /// Number of parameters in the layer
    pub parameter_count: usize,
    /// Input shape of the layer
    pub inputshape: Option<Vec<usize>>,
    /// Output shape of the layer
    pub outputshape: Option<Vec<usize>>,
}

/// Sequential container for neural network layers
///
/// A Sequential model is a linear stack of layers where data flows through
/// each layer in order.
pub struct Sequential<F: Float + Debug + ScalarOperand + NumAssign> {
    layers: Vec<Box<dyn Layer<F> + Send + Sync>>,
    training: bool,
    /// Output of every layer of the last forward pass, so that `backward` can
    /// hand each layer the input it actually saw
    layer_outputs: std::sync::RwLock<Vec<Array<F, scirs2_core::ndarray::IxDyn>>>,
    /// Number of layers of the original, if this is a clone
    missing_layers: usize,
}

impl<F: Float + Debug + ScalarOperand + NumAssign> std::fmt::Debug for Sequential<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sequential")
            .field("num_layers", &self.layers.len())
            .field("training", &self.training)
            .finish()
    }
}

/// The clone has no layers, because trait objects cannot be copied, but the same training
/// flag. Until layers are added, its forward and backward passes are errors.
impl<F: Float + Debug + ScalarOperand + NumAssign + 'static> Clone for Sequential<F> {
    fn clone(&self) -> Self {
        Self {
            layers: Vec::new(),
            training: self.training,
            missing_layers: self.missing_layers.max(self.layers.len()),
            layer_outputs: std::sync::RwLock::new(Vec::new()),
        }
    }
}

impl<F: Float + Debug + ScalarOperand + NumAssign> Default for Sequential<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float + Debug + ScalarOperand + NumAssign> Sequential<F> {
    fn check_layers(&self) -> Result<()> {
        if self.layers.is_empty() && self.missing_layers > 0 {
            return Err(crate::error::NeuralError::InferenceError(format!(
                "This Sequential is a clone, which has none of the {} layers of the original",
                self.missing_layers
            )));
        }
        Ok(())
    }

    /// Create a new Sequential container
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            training: true,
            missing_layers: 0,
            layer_outputs: std::sync::RwLock::new(Vec::new()),
        }
    }

    /// Add a layer to the container
    pub fn add<L: Layer<F> + Send + Sync + 'static>(&mut self, layer: L) {
        self.layers.push(Box::new(layer));
    }

    /// Get the number of layers
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Check if there are no layers
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Get total parameter count across all layers
    pub fn total_parameters(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.parameter_count())
            .sum()
    }

    /// Get layer information for visualization purposes
    pub fn layer_info(&self) -> Vec<LayerInfo> {
        self.layers
            .iter()
            .enumerate()
            .map(|(i, layer)| LayerInfo {
                index: i,
                name: layer.name().unwrap_or(&format!("Layer_{i}")).to_string(),
                layer_type: layer.layer_type().to_string(),
                parameter_count: layer.parameter_count(),
                inputshape: layer.inputshape(),
                outputshape: layer.outputshape(),
            })
            .collect()
    }
}

impl<F: Float + Debug + ScalarOperand + NumAssign + Send + Sync> Layer<F> for Sequential<F> {
    fn forward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        self.check_layers()?;
        let mut outputs = Vec::with_capacity(self.layers.len());
        let mut output = input.clone();
        for layer in &self.layers {
            output = layer.forward(&output)?;
            outputs.push(output.clone());
        }
        if let Ok(mut cache) = self.layer_outputs.write() {
            *cache = outputs;
        }
        Ok(output)
    }

    /// Propagate the gradient through the stack in reverse, giving every layer
    /// the input it received during the forward pass.
    fn backward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
        grad_output: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        self.check_layers()?;
        if self.layers.is_empty() {
            // An empty container is the identity, so is its gradient.
            return Ok(grad_output.clone());
        }
        let outputs = self
            .layer_outputs
            .read()
            .map_err(|_| {
                crate::error::NeuralError::InferenceError(
                    "Failed to acquire read lock on layer outputs".to_string(),
                )
            })?
            .clone();
        if outputs.len() != self.layers.len() {
            return Err(crate::error::NeuralError::InferenceError(format!(
                "Cached {} layer outputs for {} layers. Call forward() first.",
                outputs.len(),
                self.layers.len()
            )));
        }

        let mut grad = grad_output.clone();
        for (idx, layer) in self.layers.iter().enumerate().rev() {
            let layer_input = if idx == 0 { input } else { &outputs[idx - 1] };
            grad = layer.backward(layer_input, &grad)?;
        }
        Ok(grad)
    }

    fn update(&mut self, learningrate: F) -> Result<()> {
        for layer in &mut self.layers {
            layer.update(learningrate)?;
        }
        Ok(())
    }

    fn params(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.params());
        }
        params
    }

    fn gradients(&self) -> Vec<Array<F, scirs2_core::ndarray::IxDyn>> {
        let mut grads = Vec::new();
        for layer in &self.layers {
            grads.extend(layer.gradients());
        }
        grads
    }

    fn set_params(&mut self, params: &[Array<F, scirs2_core::ndarray::IxDyn>]) -> Result<()> {
        set_params_of(self.layers.iter_mut().map(|l| l.as_mut() as _), params)
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        for layer in &mut self.layers {
            layer.set_training(training);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn layer_type(&self) -> &str {
        "Sequential"
    }

    fn parameter_count(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.parameter_count())
            .sum()
    }
}

/// Lock whose clone holds a copy of the value
///
/// A clone of a layer has its own parameters, gradients and caches: training the one
/// does not change the other.
#[derive(Debug, Default)]
pub(crate) struct OwnLock<T>(std::sync::RwLock<T>);

impl<T> OwnLock<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(std::sync::RwLock::new(value))
    }
}

impl<T: Clone> Clone for OwnLock<T> {
    fn clone(&self) -> Self {
        let value = self.0.read().unwrap_or_else(|e| e.into_inner());
        Self::new(value.clone())
    }
}

impl<T> std::ops::Deref for OwnLock<T> {
    type Target = std::sync::RwLock<T>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Replaces the parameters of a layer, or its first ones when fewer are given
///
/// Another shape or too many parameters are an error, and nothing changes then.
pub(crate) fn replace_params<F: Float + Debug + ScalarOperand + NumAssign>(
    own: &mut [&mut Array<F, scirs2_core::ndarray::IxDyn>],
    params: &[Array<F, scirs2_core::ndarray::IxDyn>],
) -> Result<()> {
    if params.len() > own.len() || (params.is_empty() && !own.is_empty()) {
        return Err(crate::error::NeuralError::InvalidArchitecture(format!(
            "Expected {} parameters, got {}",
            own.len(),
            params.len()
        )));
    }
    for (i, (old, new)) in own.iter().zip(params).enumerate() {
        if old.shape() != new.shape() {
            return Err(crate::error::NeuralError::InvalidArchitecture(format!(
                "Parameter {i} has the shape {:?} instead of {:?}",
                new.shape(),
                old.shape()
            )));
        }
    }
    for (old, new) in own.iter_mut().zip(params) {
        **old = new.clone();
    }
    Ok(())
}

/// Hand parameters to the parts of a layer, in the order in which [`Layer::params`] of the whole
/// puts those of the parts one after the other
pub(crate) fn set_params_of<'a, F: Float + Debug + ScalarOperand + NumAssign + 'a>(
    parts: impl IntoIterator<Item = &'a mut dyn Layer<F>>,
    params: &[Array<F, scirs2_core::ndarray::IxDyn>],
) -> Result<()> {
    let mut parts: Vec<_> = parts.into_iter().map(|p| (p.params().len(), p)).collect();
    let expected: usize = parts.iter().map(|(count, _)| count).sum();
    if params.len() != expected {
        return Err(crate::error::NeuralError::InvalidArchitecture(format!(
            "Expected {expected} parameters, got {}",
            params.len()
        )));
    }
    let mut rest = params;
    for (count, part) in &mut parts {
        let (own, others) = rest.split_at(*count);
        if !own.is_empty() {
            part.set_params(own)?;
        }
        rest = others;
    }
    Ok(())
}

/// Configuration enum for different types of layers
#[derive(Debug, Clone)]
pub enum LayerConfig {
    /// Dense (fully connected) layer
    Dense {
        input_size: usize,
        output_size: usize,
        activation: Option<String>,
    },
    /// 2D Convolutional layer
    Conv2D {
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
    },
    /// Dropout layer
    Dropout { rate: f64 },
}

// Fixed modules
pub mod conv;
pub mod dense;
pub mod dropout;
pub mod graph_conv;
pub mod layer_norm_2d;
pub mod norm_variants;
pub mod normalization;
pub mod patch_embed;
pub mod recurrent;

// Additional layer modules
mod attention;
mod embedding;
mod flash_attention;
mod flash_attention_v2;
mod grouped_query_attention;
mod multi_query_attention;
mod regularization;
pub mod rnn_thread_safe;

// Re-export all modules
pub use attention::{AttentionConfig, AttentionMask, MultiHeadAttention, SelfAttention};
pub use conv::{AvgPool2D, Conv2D, GlobalAvgPool2D, MaxPool2D};
pub use dense::Dense;
pub use dropout::Dropout;
pub use embedding::{Embedding, EmbeddingConfig, PositionalEmbedding};
pub use flash_attention::{flash_attention_compute, FlashAttention, FlashAttentionConfig};
pub use flash_attention_v2::{
    flash_attention_v2_compute, FlashAttentionV2, FlashAttentionV2Config,
};
pub use graph_conv::{
    GraphActivation, GraphAttentionLayer, GraphConvLayer, GraphSageLayer, SageAggregator,
};
pub use grouped_query_attention::{
    GqaKvCache, GroupedQueryAttention, GroupedQueryAttentionConfig, RotaryPositionEmbedding,
};
pub use layer_norm_2d::LayerNorm2D;
pub use multi_query_attention::{KvCache, MultiQueryAttention, MultiQueryAttentionConfig};
pub use norm_variants::{GroupNorm, InstanceNorm, RMSNorm, WeightNorm};
pub use normalization::{BatchNorm, LayerNorm};
pub use patch_embed::PatchEmbedding;
pub use recurrent::rnn::{RNNConfig, RecurrentActivation as RecurrentActivationRNN};
pub use recurrent::{LSTM, RNN};
pub use regularization::{
    ActivityRegularization, L1ActivityRegularization, L2ActivityRegularization,
};
pub use rnn_thread_safe::{
    RecurrentActivation as ThreadSafeRecurrentActivation, ThreadSafeBidirectional, ThreadSafeRNN,
};
