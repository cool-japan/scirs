//! Integration utilities for scirs2-neural module
//!
//! This module provides seamless integration between scirs2-autograd and scirs2-neural,
//! including layer definitions, network building utilities, and gradient flow management.

use super::{core::SciRS2Data, known_shape, IntegrationError, SciRS2Integration};
use crate::graph::Graph;
use crate::tensor::Tensor;
use crate::tensor_ops as T;
use crate::Float;
use std::collections::HashMap;

/// Neural network layer representation for autograd integration
#[derive(Debug, Clone)]
pub struct AutogradLayer<'a, F: Float> {
    /// Layer type identifier
    pub layer_type: LayerType,
    /// Layer parameters (weights, biases, etc.)
    pub parameters: HashMap<String, Tensor<'a, F>>,
    /// Layer configuration
    pub config: LayerConfig,
    /// Layer state for stateful layers
    pub state: Option<LayerState<'a, F>>,
}

impl<'a, F: Float> AutogradLayer<'a, F> {
    /// Create a new autograd layer
    pub fn new(layer_type: LayerType, config: LayerConfig) -> Self {
        Self {
            layer_type,
            parameters: HashMap::new(),
            config,
            state: None,
        }
    }

    /// Add a parameter to the layer
    pub fn add_parameter(mut self, name: String, tensor: Tensor<'a, F>) -> Self {
        self.parameters.insert(name, tensor);
        self
    }

    /// Get parameter by name
    pub fn get_parameter(&self, name: &str) -> Option<&Tensor<'a, F>> {
        self.parameters.get(name)
    }

    /// Get mutable parameter by name
    pub fn get_parameter_mut(&mut self, name: &str) -> Option<&mut Tensor<'a, F>> {
        self.parameters.get_mut(name)
    }

    /// Forward pass through the layer
    ///
    /// The input has to belong to the graph of the parameters; the result is a node of this graph.
    ///
    /// | Layer | Input | Parameters |
    /// |---|---|---|
    /// | `Linear` | `(.., in)` | `weight` `(out, in)`, `bias` `(out)` |
    /// | `Conv2D` | `(batch, in, h, w)` | `weight` `(out, in, kh, kw)`, `bias` `(out)`; `stride` and `padding` in `extra_params` |
    /// | `BatchNorm` | `(batch, channels, ..)` | `weight` and `bias` `(channels)`, both optional; `momentum` (0.1) and `eps` (1e-5) in `extra_params` |
    /// | `Dropout` | any | none; what is kept is divided by `1 - dropout_rate` |
    /// | `Softmax` | any | none; `axis` (-1) in `extra_params` |
    /// | `LSTM` | `(batch, time, in)` or, for one step, `(batch, in)` | `weight_ih` `(4 h, in)`, `weight_hh` `(4 h, h)`, `bias` `(4 h)`, each with the input, forget, cell and output gate in this order |
    /// | `Attention` | `(batch, time, d)` | `query`, `key`, `value` and `output` `(out, in)`, each the identity if it is missing; `num_heads` (1) in `extra_params` |
    ///
    /// The weights of `Linear`, `Conv2D` and `LSTM` that are missing are created here if the
    /// configuration gives their size (Glorot's uniform distribution; zeros for the bias).
    /// `BatchNorm` and `LSTM` keep their running statistics and their last state in
    /// [`Self::state`]; the next call goes on from there until `state` is set to `None`.
    pub fn forward(&mut self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        if let Some(name) = self.parameters.iter().find_map(|(name, tensor)| {
            (!std::ptr::eq(tensor.graph(), input.graph())).then_some(name)
        }) {
            return Err(IntegrationError::TensorConversion(format!(
                "the input and the parameter '{name}' belong to different graphs"
            )));
        }
        match self.layer_type {
            LayerType::Linear => self.forward_linear(input),
            LayerType::Conv2D => self.forward_conv2d(input),
            LayerType::BatchNorm => self.forward_batch_norm(input),
            LayerType::Dropout => self.forward_dropout(input),
            LayerType::ReLU => Ok(shaped(T::relu(input), known_shape(input))),
            LayerType::Softmax => {
                let axis = self.extra("axis", -1_isize)?;
                Ok(shaped(T::softmax(input, axis), known_shape(input)))
            }
            LayerType::LSTM => self.forward_lstm(input),
            LayerType::Attention => self.forward_attention(input),
            LayerType::Custom(ref name) => Err(IntegrationError::ModuleCompatibility(format!(
                "there is no implementation of the custom layer '{name}'; build it from the \
                 functions in tensor_ops"
            ))),
        }
    }

    /// Check the configuration for an input of the given shape
    ///
    /// Tensors live in a graph, which is not known here; [`Self::forward`] creates the weights.
    pub fn initialize_parameters(&mut self, inputshape: &[usize]) -> Result<(), IntegrationError> {
        self.output_shape(inputshape).map(|_| ())
    }

    /// Number of elements of all parameters whose shape is known
    pub fn parameter_count(&self) -> usize {
        self.parameters
            .values()
            .filter_map(known_shape)
            .map(|shape| shape.iter().product::<usize>())
            .sum()
    }

    /// The shape of the result for an input of the given shape, which may leave out the batch
    fn output_shape(&self, input: &[usize]) -> Result<Vec<usize>, IntegrationError> {
        let invalid = |what: &str| {
            Err(IntegrationError::TensorConversion(format!(
                "{:?} layer: {what}, got the shape {input:?}",
                self.layer_type
            )))
        };
        let mut shape = input.to_vec();
        match self.layer_type {
            LayerType::Linear | LayerType::LSTM => {
                let Some(last) = shape.last_mut() else {
                    return invalid("the input needs at least one axis");
                };
                *last = self.units()?;
            }
            LayerType::Conv2D => {
                let rank = shape.len();
                if rank < 3 {
                    return invalid("the input needs the axes (channels, height, width)");
                }
                let (stride, pad) = (self.extra("stride", 1)?, self.extra("padding", 0)?);
                let (out, kernel) = self.filters()?;
                shape[rank - 3] = out;
                for (axis, k) in [(rank - 2, kernel.0), (rank - 1, kernel.1)] {
                    let room = (shape[axis] + 2 * pad).checked_sub(k);
                    match room.and_then(|room| room.checked_div(stride)) {
                        Some(steps) if k > 0 => shape[axis] = steps + 1,
                        _ => return invalid("the kernel does not fit into the input"),
                    }
                }
            }
            LayerType::Attention => {
                if let (Some(last), Some(width)) = (shape.last_mut(), self.attention_width()) {
                    *last = width;
                }
            }
            _ => {}
        }
        Ok(shape)
    }

    /// Size of the output of an attention layer if a projection determines it
    fn attention_width(&self) -> Option<usize> {
        let projection = self
            .get_parameter("output")
            .or(self.get_parameter("value"))?;
        known_shape(projection)?.first().copied()
    }

    fn missing(&self, what: &str) -> IntegrationError {
        IntegrationError::ModuleCompatibility(format!("{:?} layer: {what}", self.layer_type))
    }

    /// Number of outputs, from the weights or the configuration
    fn units(&self) -> Result<usize, IntegrationError> {
        let (name, per_unit) = match self.layer_type {
            LayerType::LSTM => ("weight_ih", 4),
            _ => ("weight", 1),
        };
        self.get_parameter(name)
            .and_then(known_shape)
            .and_then(|shape| Some(shape.first()? / per_unit))
            .or(self.config.units)
            .filter(|&units| units > 0)
            .ok_or_else(|| {
                self.missing(&format!(
                    "the parameter '{name}' or a positive number of `units` is required"
                ))
            })
    }

    /// Number and size of the filters, from the weights or the configuration
    fn filters(&self) -> Result<(usize, (usize, usize)), IntegrationError> {
        if let Some(shape) = self.get_parameter("weight").and_then(known_shape) {
            if let [out, _, height, width] = shape[..] {
                return Ok((out, (height, width)));
            }
        }
        match (self.config.filters, self.config.kernel_size) {
            (Some(out), Some(kernel)) if out > 0 => Ok((out, kernel)),
            _ => {
                Err(self
                    .missing("the parameter 'weight' or `filters` and `kernel_size` are required"))
            }
        }
    }

    /// A value of `extra_params`, or the default if it is not there
    fn extra<V: std::str::FromStr>(&self, key: &str, default: V) -> Result<V, IntegrationError> {
        match self.config.extra_params.get(key) {
            None => Ok(default),
            Some(text) => text
                .trim()
                .parse()
                .map_err(|_| self.missing(&format!("cannot read '{text}' as {key}"))),
        }
    }

    fn input_shape(&self, input: &Tensor<'a, F>) -> Result<Vec<usize>, IntegrationError> {
        known_shape(input).ok_or_else(|| {
            self.missing(
                "the shape of the input has to be known before the evaluation; pass the input \
                 through `tensor_ops::convert_to_tensor` or the layers of this module",
            )
        })
    }

    /// Create a weight that is missing with Glorot's uniform distribution
    fn create_weight(&mut self, name: &str, shape: &[usize], input: &Tensor<'a, F>) {
        if self.parameters.contains_key(name) {
            return;
        }
        let receptive: usize = shape[2..].iter().product();
        let limit = (6.0 / ((shape[0] + shape[1]) * receptive) as f64).sqrt();
        let values = crate::ndarray_ext::ArrayRng::<F>::default().uniform(shape, -limit, limit);
        self.parameters
            .insert(name.to_string(), parameter(values, input.graph()));
        if self.config.use_bias && !self.parameters.contains_key("bias") {
            let zeros = crate::NdArray::zeros(vec![shape[0]]);
            self.parameters
                .insert("bias".to_string(), parameter(zeros, input.graph()));
        }
    }

    // Forward pass implementations
    fn forward_linear(&mut self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        let units = self.units()?;
        let shape = known_shape(input);
        if !self.parameters.contains_key("weight") {
            let shape = self.input_shape(input)?;
            let inputs = *shape
                .last()
                .ok_or_else(|| self.missing("the input needs at least one axis"))?;
            self.create_weight("weight", &[units, inputs], input);
        }
        let output = self.project(*input, "weight", Some("bias"))?;
        Ok(shaped(
            output,
            shape.and_then(|shape| self.output_shape(&shape).ok()),
        ))
    }

    /// `x Wᵀ + b` for the last axis of `x`; `x` itself if there is no such weight
    fn project(
        &self,
        x: Tensor<'a, F>,
        weight: &str,
        bias: Option<&str>,
    ) -> Result<Tensor<'a, F>, IntegrationError> {
        let Some(weight) = self.get_parameter(weight) else {
            return Ok(x);
        };
        if let (Some(w), Some(input)) = (known_shape(weight), known_shape(&x)) {
            if w.len() != 2 || input.last() != Some(&w[1]) {
                return Err(self.missing(&format!(
                    "a weight of the shape {w:?} does not fit an input of the shape {input:?}"
                )));
            }
        }
        let product = T::tensordot(x, weight, &[-1_isize], &[1_isize]);
        Ok(match bias.and_then(|name| self.get_parameter(name)) {
            Some(bias) => product + *bias,
            None => product,
        })
    }

    fn forward_conv2d(&mut self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        let stride: usize = self.extra("stride", 1)?;
        let pad: usize = self.extra("padding", 0)?;
        if stride == 0 {
            return Err(self.missing("the stride must be positive"));
        }
        let shape = known_shape(input);
        if let Some(shape) = shape.as_ref().filter(|shape| shape.len() != 4) {
            return Err(self.missing(&format!(
                "the input needs the axes (batch, channels, height, width), got {shape:?}"
            )));
        }
        if !self.parameters.contains_key("weight") {
            let channels = self.input_shape(input)?[1];
            let (out, (height, width)) = self.filters()?;
            self.create_weight("weight", &[out, channels, height, width], input);
        }
        let weight = self.parameters["weight"];
        let shape = match shape {
            Some(shape) => Some(self.output_shape(&shape)?),
            None => None,
        };
        let mut output = T::conv2d(input, weight, pad, stride);
        if let Some(bias) = self.get_parameter("bias") {
            output = output + T::reshape(bias, &[1_isize, -1, 1, 1]);
        }
        Ok(shaped(output, shape))
    }

    /// Ioffe and Szegedy 2015: in training with the mean and the variance of the batch, otherwise
    /// with the running ones
    fn forward_batch_norm(
        &mut self,
        input: &Tensor<'a, F>,
    ) -> Result<Tensor<'a, F>, IntegrationError> {
        let shape = self.input_shape(input)?;
        if shape.len() < 2 {
            return Err(self.missing("the input needs the axes (batch, channels, ..)"));
        }
        let eps = self.extra("eps", 1e-5)?;
        let momentum = self.extra("momentum", 0.1)?;
        let scalar = |x: f64| T::scalar(F::from(x).unwrap_or_else(F::nan), input.graph());
        let mut aligned = vec![1_isize; shape.len()];
        aligned[1] = -1;
        let aligned = index_tensor(&aligned, input.graph());

        let (mean, variance) = if self.config.training {
            let axes: Vec<isize> = (0..shape.len() as isize).filter(|&a| a != 1).collect();
            let axes = index_tensor(&axes, input.graph());
            let count: usize = shape.iter().product::<usize>() / shape[1].max(1);
            if count < 2 {
                return Err(self.missing("training needs more than one value per channel"));
            }
            let mean = T::reduce_mean(input, &axes, true);
            let variance = T::reduce_mean(T::square(*input - mean), &axes, true);
            let unbiased = variance * scalar(count as f64 / (count - 1) as f64);
            let old = self.running_statistics();
            let state = self.state.get_or_insert_with(LayerState::empty);
            for (name, value, start) in
                [("running_mean", mean, 0.0), ("running_var", unbiased, 1.0)]
            {
                let value = T::stop_gradient(T::reshape(value, &[-1_isize]));
                let before = old
                    .as_ref()
                    .map(|(m, v)| if name == "running_mean" { *m } else { *v })
                    .unwrap_or_else(|| scalar(start));
                let new = before * scalar(1.0 - momentum) + value * scalar(momentum);
                state
                    .extra_state
                    .insert(name.to_string(), shaped(new, Some(vec![shape[1]])));
            }
            (mean, variance)
        } else {
            let (mean, variance) = self.running_statistics().ok_or_else(|| {
                self.missing(
                    "outside of training the parameters 'running_mean' and 'running_var' or a \
                     forward pass in training are required",
                )
            })?;
            (T::reshape(mean, &aligned), T::reshape(variance, &aligned))
        };
        let mut output = (*input - mean) / T::sqrt(variance + scalar(eps));
        if let Some(scale) = self.get_parameter("weight") {
            output = output * T::reshape(scale, &aligned);
        }
        if let Some(shift) = self.get_parameter("bias") {
            output = output + T::reshape(shift, &aligned);
        }
        Ok(shaped(output, Some(shape)))
    }

    fn running_statistics(&self) -> Option<(Tensor<'a, F>, Tensor<'a, F>)> {
        let find = |name: &str| {
            self.state
                .as_ref()
                .and_then(|state| state.extra_state.get(name))
                .or(self.get_parameter(name))
                .copied()
        };
        Some((find("running_mean")?, find("running_var")?))
    }

    fn forward_dropout(&self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        let rate = self
            .config
            .dropout_rate
            .ok_or_else(|| self.missing("`dropout_rate` is required"))?;
        if !(0.0..=1.0).contains(&rate) {
            return Err(self.missing(&format!("the rate must be between 0 and 1, got {rate}")));
        }
        if !self.config.training || rate == 0.0 {
            return Ok(*input);
        }
        // Nothing is left for the rate 1, and nothing to scale.
        let scale = if rate < 1.0 { 1.0 / (1.0 - rate) } else { 1.0 };
        let convert = |x: f64| F::from(x).unwrap_or_else(F::nan);
        let kept = T::dropout(input, convert(rate), true);
        let output = kept * T::scalar(convert(scale), input.graph());
        Ok(shaped(output, known_shape(input)))
    }

    /// Hochreiter and Schmidhuber 1997 with the forget gate of Gers, Schmidhuber and Cummins 2000
    fn forward_lstm(&mut self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        let shape = self.input_shape(input)?;
        let (batch, steps, inputs) = match shape[..] {
            [batch, inputs] => (batch, None, inputs),
            [batch, steps, inputs] if steps > 0 => (batch, Some(steps), inputs),
            _ => {
                return Err(self.missing(&format!(
                    "the input needs the axes (batch, time, features), got {shape:?}"
                )))
            }
        };
        let units = self.units()?;
        self.create_weight("weight_ih", &[4 * units, inputs], input);
        self.create_weight("weight_hh", &[4 * units, units], input);

        let graph = input.graph();
        let state = self.state.take().unwrap_or_else(LayerState::empty);
        let zeros = || {
            let zeros = crate::NdArray::zeros(vec![batch, units]);
            shaped(T::convert_to_tensor(zeros, graph), Some(vec![batch, units]))
        };
        let mut hidden = state.hidden_state.unwrap_or_else(zeros);
        let mut cell = state.cell_state.unwrap_or_else(zeros);
        for (name, tensor) in [("hidden", &hidden), ("cell", &cell)] {
            if known_shape(tensor).is_some_and(|found| found != [batch, units]) {
                return Err(self.missing(&format!(
                    "the {name} state of the last call has another shape than ({batch}, {units}); \
                     set `state` to None for a new sequence"
                )));
            }
        }
        let width = units as isize;
        let mut outputs = Vec::with_capacity(steps.unwrap_or(1));
        for step in 0..steps.unwrap_or(1) as isize {
            let x = match steps {
                Some(_) => {
                    let part = T::slice(input, [0, step, 0], [-1, step + 1, -1]);
                    let part = T::reshape(part, &[batch as isize, inputs as isize]);
                    shaped(part, Some(vec![batch, inputs]))
                }
                None => *input,
            };
            let gates = self.project(x, "weight_ih", Some("bias"))?
                + self.project(hidden, "weight_hh", None)?;
            let gate = |i: isize| T::slice(gates, [0, i * width], [-1, (i + 1) * width]);
            let (keep, add) = (T::sigmoid(gate(1)), T::sigmoid(gate(0)));
            cell = keep * cell + add * T::tanh(gate(2));
            hidden = T::sigmoid(gate(3)) * T::tanh(cell);
            cell = shaped(cell, Some(vec![batch, units]));
            hidden = shaped(hidden, Some(vec![batch, units]));
            outputs.push(T::reshape(hidden, &[batch as isize, 1, width]));
        }
        self.state = Some(LayerState {
            hidden_state: Some(hidden),
            cell_state: Some(cell),
            ..state
        });
        Ok(match steps {
            Some(steps) => shaped(T::concat(&outputs, 1), Some(vec![batch, steps, units])),
            None => hidden,
        })
    }

    /// Scaled dot-product self-attention, Vaswani et al. 2017
    fn forward_attention(
        &mut self,
        input: &Tensor<'a, F>,
    ) -> Result<Tensor<'a, F>, IntegrationError> {
        let shape = self.input_shape(input)?;
        let &[batch, steps, features] = &shape[..] else {
            return Err(self.missing(&format!(
                "the input needs the axes (batch, time, features), got {shape:?}"
            )));
        };
        let heads: usize = self.extra("num_heads", 1)?;
        let mut parts = Vec::with_capacity(3);
        for name in ["query", "key", "value"] {
            let width = match self.get_parameter(name) {
                None => features,
                Some(weight) => known_shape(weight)
                    .and_then(|shape| shape.first().copied())
                    .ok_or_else(|| {
                        self.missing(&format!("the shape of '{name}' has to be known"))
                    })?,
            };
            if heads == 0 || width % heads != 0 {
                return Err(self.missing(&format!(
                    "{width} features of '{name}' cannot be divided among {heads} heads"
                )));
            }
            let size = width / heads;
            let split = T::reshape(
                self.project(*input, name, None)?,
                &[
                    batch as isize,
                    steps as isize,
                    heads as isize,
                    size as isize,
                ],
            );
            let by_head = T::reshape(
                T::transpose(split, &[0_isize, 2, 1, 3]),
                &[(batch * heads) as isize, steps as isize, size as isize],
            );
            parts.push((by_head, size));
        }
        let [(query, size), (key, key_size), (value, value_size)] = parts[..] else {
            return Err(self.missing("query, key and value are required"));
        };
        if size != key_size {
            return Err(self.missing("'query' and 'key' need the same number of outputs"));
        }
        let scale = F::from(1.0 / (size as f64).sqrt()).unwrap_or_else(F::nan);
        let scores = T::batch_matmul(query, T::transpose(key, &[0_isize, 2, 1]))
            * T::scalar(scale, input.graph());
        let weights = T::softmax(scores, -1);
        let mixed = T::reshape(
            T::batch_matmul(weights, value),
            &[
                batch as isize,
                heads as isize,
                steps as isize,
                value_size as isize,
            ],
        );
        let joined = T::reshape(
            T::transpose(mixed, &[0_isize, 2, 1, 3]),
            &[
                batch as isize,
                steps as isize,
                (heads * value_size) as isize,
            ],
        );
        let joined = shaped(joined, Some(vec![batch, steps, heads * value_size]));
        let output = self.project(joined, "output", None)?;
        let by_head = vec![batch, heads, steps, steps];
        let axes: Vec<isize> = by_head.iter().map(|&x| x as isize).collect();
        let axes = index_tensor(&axes, input.graph());
        self.state
            .get_or_insert_with(LayerState::empty)
            .attention_weights = Some(shaped(T::reshape(weights, &axes), Some(by_head)));
        let shape = self.output_shape(&shape)?;
        Ok(shaped(output, Some(shape)))
    }
}

/// A tensor with gradients and a shape that is known before the evaluation
pub(super) fn parameter<'g, F: Float>(
    values: crate::NdArray<F>,
    graph: &'g Graph<F>,
) -> Tensor<'g, F> {
    let shape: Vec<isize> = values.shape().iter().map(|&x| x as isize).collect();
    Tensor::builder(graph)
        .set_knownshape(&shape)
        .build(T::const_gen_ops::ConvertToTensor { arr: values })
}

/// Axes or sizes as a tensor, for the functions that take a list of any length
fn index_tensor<'g, F: Float>(values: &[isize], graph: &'g Graph<F>) -> Tensor<'g, F> {
    let values: crate::ndarray::Array1<F> = values
        .iter()
        .map(|&x| F::from(x).unwrap_or_else(F::nan))
        .collect();
    T::convert_to_tensor(values, graph)
}

/// The same tensor with the shape that it will have, so that the next layer knows it
fn shaped<'g, F: Float>(tensor: Tensor<'g, F>, shape: Option<Vec<usize>>) -> Tensor<'g, F> {
    let Some(shape) = shape else {
        return tensor;
    };
    let known: Vec<isize> = shape.iter().map(|&x| x as isize).collect();
    Tensor::builder(tensor.graph())
        .append_input(tensor, false)
        .set_knownshape(&known)
        .build(KnownShapeOp { shape })
}

struct KnownShapeOp {
    shape: Vec<usize>,
}

impl<F: Float> crate::op::Op<F> for KnownShapeOp {
    fn name(&self) -> &'static str {
        "KnownShape"
    }

    fn compute(&self, ctx: &mut crate::op::ComputeContext<F>) -> Result<(), crate::op::OpError> {
        let input = ctx.input(0);
        if input.shape() != self.shape {
            return Err(crate::op::OpError::IncompatibleShape(format!(
                "expected the shape {:?}, got {:?}",
                self.shape,
                input.shape()
            )));
        }
        ctx.append_output(input.to_owned());
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<F>) {
        let gradient = *ctx.output_grad();
        ctx.append_input_grad(0, Some(gradient));
    }
}

/// Layer types supported by the integration
#[derive(Debug, Clone, PartialEq)]
pub enum LayerType {
    Linear,
    Conv2D,
    BatchNorm,
    Dropout,
    ReLU,
    Softmax,
    LSTM,
    Attention,
    Custom(String),
}

impl LayerType {
    fn label(&self) -> String {
        match self {
            LayerType::Custom(name) => format!("Custom:{name}"),
            other => format!("{other:?}"),
        }
    }

    fn from_label(label: &str) -> Self {
        [
            LayerType::Linear,
            LayerType::Conv2D,
            LayerType::BatchNorm,
            LayerType::Dropout,
            LayerType::ReLU,
            LayerType::Softmax,
            LayerType::LSTM,
            LayerType::Attention,
        ]
        .into_iter()
        .find(|layer| layer.label() == label)
        .unwrap_or_else(|| {
            LayerType::Custom(label.strip_prefix("Custom:").unwrap_or(label).to_string())
        })
    }
}

/// Layer configuration parameters
#[derive(Debug, Clone)]
pub struct LayerConfig {
    /// Training mode flag
    pub training: bool,
    /// Number of units/neurons
    pub units: Option<usize>,
    /// Number of filters (for conv layers)
    pub filters: Option<usize>,
    /// Kernel size (for conv layers)
    pub kernel_size: Option<(usize, usize)>,
    /// Use bias flag
    pub use_bias: bool,
    /// Dropout rate
    pub dropout_rate: Option<f64>,
    /// Additional parameters
    pub extra_params: HashMap<String, String>,
}

impl Default for LayerConfig {
    fn default() -> Self {
        Self {
            training: true,
            units: None,
            filters: None,
            kernel_size: None,
            use_bias: true,
            dropout_rate: None,
            extra_params: HashMap::new(),
        }
    }
}

/// Layer state for stateful layers (LSTM, etc.)
#[derive(Debug, Clone)]
pub struct LayerState<'a, F: Float> {
    /// Hidden state
    pub hidden_state: Option<Tensor<'a, F>>,
    /// Cell state (for LSTM)
    pub cell_state: Option<Tensor<'a, F>>,
    /// Attention weights
    pub attention_weights: Option<Tensor<'a, F>>,
    /// Additional state information
    pub extra_state: HashMap<String, Tensor<'a, F>>,
}

impl<F: Float> LayerState<'_, F> {
    fn empty() -> Self {
        Self {
            hidden_state: None,
            cell_state: None,
            attention_weights: None,
            extra_state: HashMap::new(),
        }
    }
}

/// Neural network builder for autograd integration
pub struct AutogradNetworkBuilder<'a, F: Float> {
    /// Network layers
    layers: Vec<AutogradLayer<'a, F>>,
    /// Network configuration
    #[allow(dead_code)]
    config: NetworkConfig,
    /// Current input shape
    currentshape: Option<Vec<usize>>,
}

impl<'a, F: Float> AutogradNetworkBuilder<'a, F> {
    /// Create a new network builder
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            config: NetworkConfig::default(),
            currentshape: None,
        }
    }

    /// Set input shape
    pub fn inputshape(mut self, shape: Vec<usize>) -> Self {
        self.currentshape = Some(shape);
        self
    }

    /// Add a layer to the network
    pub fn add_layer(mut self, layer: AutogradLayer<'a, F>) -> Result<Self, IntegrationError> {
        if let Some(ref shape) = self.currentshape {
            self.currentshape = Some(layer.output_shape(shape)?);
        }

        self.layers.push(layer);
        Ok(self)
    }

    /// Add a linear layer
    pub fn linear(self, units: usize) -> Result<Self, IntegrationError> {
        let config = LayerConfig {
            units: Some(units),
            ..Default::default()
        };
        let layer = AutogradLayer::new(LayerType::Linear, config);
        self.add_layer(layer)
    }

    /// Add a ReLU activation layer
    pub fn relu(self) -> Result<Self, IntegrationError> {
        let layer = AutogradLayer::new(LayerType::ReLU, LayerConfig::default());
        self.add_layer(layer)
    }

    /// Add a dropout layer
    pub fn dropout(self, rate: f64) -> Result<Self, IntegrationError> {
        let config = LayerConfig {
            dropout_rate: Some(rate),
            ..Default::default()
        };
        let layer = AutogradLayer::new(LayerType::Dropout, config);
        self.add_layer(layer)
    }

    /// Build the network
    pub fn build(self) -> AutogradNetwork<'a, F> {
        AutogradNetwork {
            layers: self.layers,
            config: self.config,
        }
    }
}

impl<F: Float> Default for AutogradNetworkBuilder<'_, F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Complete neural network for autograd integration
pub struct AutogradNetwork<'a, F: Float> {
    /// Network layers
    layers: Vec<AutogradLayer<'a, F>>,
    /// Network configuration
    #[allow(dead_code)]
    config: NetworkConfig,
}

impl<'a, F: Float> AutogradNetwork<'a, F> {
    /// Forward pass through the entire network
    pub fn forward(&mut self, input: &Tensor<'a, F>) -> Result<Tensor<'a, F>, IntegrationError> {
        let mut current_input = *input;

        for layer in &mut self.layers {
            current_input = layer.forward(&current_input)?;
        }

        Ok(current_input)
    }

    /// Get all trainable parameters
    pub fn parameters(&self) -> Vec<&Tensor<'a, F>> {
        self.layers
            .iter()
            .flat_map(|layer| layer.parameters.values())
            .collect()
    }

    /// Get mutable trainable parameters
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor<'a, F>> {
        self.layers
            .iter_mut()
            .flat_map(|layer| layer.parameters.values_mut())
            .collect()
    }

    /// Set training mode
    pub fn train(&mut self, training: bool) {
        for layer in &mut self.layers {
            layer.config.training = training;
        }
    }

    /// Forget the state that `LSTM` and `BatchNorm` layers keep from one call to the next
    pub fn reset_state(&mut self) {
        for layer in &mut self.layers {
            layer.state = None;
        }
    }

    /// Get parameter count
    pub fn parameter_count(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.parameter_count())
            .sum()
    }

    /// Convert to SciRS2Data format
    pub fn to_scirs2_data(&self) -> SciRS2Data<'a, F> {
        let mut data = SciRS2Data::new();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for (param_name, tensor) in &layer.parameters {
                let key = format!("layer_{layer_idx}_{param_name}");
                data = data.add_tensor(key, *tensor);
            }
            for (field, value) in layer.describe() {
                data = data.add_metadata(format!("layer_{layer_idx}.{field}"), value);
            }
        }

        // Add metadata
        data = data.add_metadata("module_name".to_string(), "scirs2-neural".to_string());
        data = data.add_metadata("network_type".to_string(), "autograd_network".to_string());
        data = data.add_metadata("layer_count".to_string(), self.layers.len().to_string());

        data
    }

    /// Create from the result of [`Self::to_scirs2_data`]
    ///
    /// The state of the layers is not a part of the data.
    pub fn from_scirs2_data(data: &SciRS2Data<'a, F>) -> Result<Self, IntegrationError> {
        let count: usize = data
            .get_metadata("layer_count")
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| {
                IntegrationError::TensorConversion(
                    "the data does not describe a network: 'layer_count' is missing".to_string(),
                )
            })?;
        let layers = (0..count)
            .map(|index| AutogradLayer::restore(data, index))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            layers,
            config: NetworkConfig::default(),
        })
    }
}

impl<'a, F: Float> AutogradLayer<'a, F> {
    /// Type and configuration as text
    fn describe(&self) -> Vec<(String, String)> {
        let config = &self.config;
        let mut fields = vec![
            ("type".to_string(), self.layer_type.label()),
            ("training".to_string(), config.training.to_string()),
            ("use_bias".to_string(), config.use_bias.to_string()),
        ];
        let optional = [
            ("units", config.units.map(|x| x.to_string())),
            ("filters", config.filters.map(|x| x.to_string())),
            ("kernel_height", config.kernel_size.map(|x| x.0.to_string())),
            ("kernel_width", config.kernel_size.map(|x| x.1.to_string())),
            ("dropout_rate", config.dropout_rate.map(|x| x.to_string())),
        ];
        fields.extend(
            optional
                .into_iter()
                .filter_map(|(name, value)| Some((name.to_string(), value?))),
        );
        fields.extend(
            config
                .extra_params
                .iter()
                .map(|(name, value)| (format!("extra.{name}"), value.clone())),
        );
        fields
    }

    fn restore(data: &SciRS2Data<'a, F>, index: usize) -> Result<Self, IntegrationError> {
        let prefix = format!("layer_{index}.");
        let field = |name: &str| data.get_metadata(&format!("{prefix}{name}"));
        let invalid = |name: &str| {
            IntegrationError::TensorConversion(format!(
                "layer {index}: '{name}' is missing or cannot be read"
            ))
        };
        let size = |name: &str| match field(name) {
            None => Ok(None),
            Some(text) => text.parse().map(Some).map_err(|_| invalid(name)),
        };
        let flag = |name: &str| {
            field(name)
                .and_then(|text| text.parse().ok())
                .ok_or_else(|| invalid(name))
        };
        let layer_type = field("type")
            .map(|label| LayerType::from_label(label))
            .ok_or_else(|| invalid("type"))?;
        let extra = format!("{prefix}extra.");
        let config = LayerConfig {
            training: flag("training")?,
            units: size("units")?,
            filters: size("filters")?,
            kernel_size: size("kernel_height")?.zip(size("kernel_width")?),
            use_bias: flag("use_bias")?,
            dropout_rate: match field("dropout_rate") {
                None => None,
                Some(text) => Some(text.parse().map_err(|_| invalid("dropout_rate"))?),
            },
            extra_params: data
                .metadata
                .iter()
                .filter_map(|(key, value)| {
                    Some((key.strip_prefix(&extra)?.to_string(), value.clone()))
                })
                .collect(),
        };
        let parameters = data
            .tensors
            .iter()
            .filter_map(|(key, tensor)| {
                let name = key.strip_prefix(&format!("layer_{index}_"))?;
                Some((name.to_string(), *tensor))
            })
            .collect();
        Ok(Self {
            layer_type,
            parameters,
            config,
            state: None,
        })
    }
}

/// Network configuration
#[derive(Debug, Clone)]
pub struct NetworkConfig {
    /// Network name
    pub name: String,
    /// Loss function type
    pub loss_function: String,
    /// Optimizer configuration
    pub optimizer: String,
    /// Training parameters
    pub training_config: TrainingConfig,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            name: "autograd_network".to_string(),
            loss_function: "mse".to_string(),
            optimizer: "adam".to_string(),
            training_config: TrainingConfig::default(),
        }
    }
}

/// Training configuration
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Learning rate
    pub learning_rate: f64,
    /// Batch size
    pub batch_size: usize,
    /// Number of epochs
    pub epochs: usize,
    /// Validation split
    pub validation_split: f64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            batch_size: 32,
            epochs: 100,
            validation_split: 0.2,
        }
    }
}

/// Implement SciRS2Integration for AutogradNetwork
impl<F: Float> SciRS2Integration for AutogradNetwork<'_, F> {
    fn module_name() -> &'static str {
        "scirs2-neural"
    }

    fn module_version() -> &'static str {
        "0.1.0"
    }

    fn check_compatibility() -> Result<(), IntegrationError> {
        match super::check_compatibility("scirs2-autograd", "scirs2-neural")? {
            true => Ok(()),
            false => Err(IntegrationError::ModuleCompatibility(
                "Version mismatch".to_string(),
            )),
        }
    }
}

/// Utility functions for neural integration
/// Create a simple neural network for autograd
#[allow(dead_code)]
pub fn create_simple_network<'a, F: Float>(
    inputshape: Vec<usize>,
    hidden_units: &[usize],
    output_units: usize,
) -> Result<AutogradNetwork<'a, F>, IntegrationError> {
    let mut builder = AutogradNetworkBuilder::new().inputshape(inputshape);

    for &_units in hidden_units {
        builder = builder.linear(_units)?.relu()?;
    }

    builder = builder.linear(output_units)?;

    Ok(builder.build())
}

/// Convert neural network to computation graph
#[allow(dead_code)]
pub fn network_to_graph<F: Float>(
    _network: &AutogradNetwork<'_, F>,
) -> Result<Graph<F>, IntegrationError> {
    // Create computation graph from _network
    // Graph creation is handled by the run function, not directly accessible
    // In practice, would build graph from _network layers
    Err(IntegrationError::ModuleCompatibility(
        "Direct graph creation not supported. Use run() function instead.".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_creation() {
        let config = LayerConfig {
            units: Some(64),
            ..Default::default()
        };
        let layer = AutogradLayer::<f32>::new(LayerType::Linear, config);

        assert_eq!(layer.layer_type, LayerType::Linear);
        assert_eq!(layer.config.units.expect("Operation failed"), 64);
        assert!(layer.config.use_bias);
    }

    #[test]
    fn test_network_builder() {
        let network = AutogradNetworkBuilder::<f32>::new()
            .inputshape(vec![10])
            .linear(64)
            .expect("Operation failed")
            .relu()
            .expect("Operation failed")
            .linear(32)
            .expect("Operation failed")
            .dropout(0.5)
            .expect("Operation failed")
            .linear(1)
            .expect("Operation failed")
            .build();

        assert_eq!(network.layers.len(), 5);
    }

    #[test]
    fn test_parameter_initialization() {
        let mut layer = AutogradLayer::<f32>::new(
            LayerType::Linear,
            LayerConfig {
                units: Some(10),
                ..Default::default()
            },
        );

        layer.initialize_parameters(&[5]).expect("Operation failed");

        // Skip tensor-based assertions due to autograd's lazy evaluation
        assert_eq!(layer.layer_type, LayerType::Linear);
    }

    #[test]
    fn test_simple_network_creation() {
        let network =
            create_simple_network::<f32>(vec![784], &[128, 64], 10).expect("Operation failed");

        assert_eq!(network.layers.len(), 5); // 2 linear + 2 relu + 1 output linear
    }

    #[test]
    fn test_scirs2_integration() {
        let network = create_simple_network::<f32>(vec![10], &[5], 1).expect("Operation failed");

        // Test conversion to SciRS2Data
        let data = network.to_scirs2_data();
        assert!(data.get_metadata("module_name").is_some());
        assert_eq!(
            data.get_metadata("module_name").expect("Operation failed"),
            "scirs2-neural"
        );

        // Skip tensor conversion tests due to autograd's lazy evaluation
        assert_eq!(network.layers.len(), 3);
    }

    #[test]
    fn test_layer_state() {
        let state = LayerState::<f32> {
            hidden_state: None,
            cell_state: None,
            attention_weights: None,
            extra_state: HashMap::new(),
        };

        assert!(state.hidden_state.is_none());
        assert!(state.cell_state.is_none());
    }
}
