//! Integration utilities for scirs2-optim module
//!
//! This module provides seamless integration between scirs2-autograd and scirs2-optim,
//! including optimizer interfaces, parameter management, and learning rate scheduling.

use super::{core::SciRS2Data, IntegrationError, SciRS2Integration};
use crate::tensor::Tensor;
use crate::Float;
use std::collections::HashMap;

/// Optimizer interface for autograd integration
pub trait AutogradOptimizer<F: Float> {
    /// Optimizer name
    fn name(&self) -> &str;

    /// Initialize optimizer with parameters
    fn initialize(&mut self, parameters: &[&Tensor<F>]) -> Result<(), IntegrationError>;

    /// Perform optimization step
    ///
    /// Every parameter is replaced by a new tensor of its graph with the new values. The
    /// gradients must have a value without a context, that is, not depend on variables or
    /// placeholders.
    fn step(
        &mut self,
        parameters: &mut [&mut Tensor<F>],
        gradients: &[&Tensor<F>],
    ) -> Result<(), IntegrationError>;

    /// Zero gradients
    fn zero_grad(&mut self);

    /// Get learning rate
    fn learning_rate(&self) -> f64;

    /// Set learning rate
    fn set_learning_rate(&mut self, lr: f64);

    /// Get optimizer state: the numbers of steps and the configuration, without the moments
    fn state(&self) -> OptimizerState<'_, F>;

    /// Set optimizer state; the moments start again from zero
    fn set_state(&mut self, state: OptimizerState<'_, F>);

    /// Get parameter groups
    fn parameter_groups(&self) -> &[ParameterGroup<F>];

    /// Add parameter group
    fn add_parameter_group(&mut self, group: ParameterGroup<F>);
}

/// Optimizer state for serialization and checkpointing
#[derive(Debug, Clone)]
pub struct OptimizerState<'a, F: Float> {
    /// Step count
    pub step_count: usize,
    /// Per-parameter state
    pub param_state: HashMap<String, ParameterState<'a, F>>,
    /// Global optimizer state
    pub global_state: HashMap<String, StateValue>,
    /// Configuration
    pub config: OptimizerConfig,
}

impl<'a, F: Float> OptimizerState<'a, F> {
    /// Create new optimizer state
    pub fn new() -> Self {
        Self {
            step_count: 0,
            param_state: HashMap::new(),
            global_state: HashMap::new(),
            config: OptimizerConfig::default(),
        }
    }

    /// Get parameter state
    pub fn get_param_state(&self, param_id: &str) -> Option<&ParameterState<'a, F>> {
        self.param_state.get(param_id)
    }

    /// Set parameter state
    pub fn set_param_state(&mut self, param_id: String, state: ParameterState<'a, F>) {
        self.param_state.insert(param_id, state);
    }

    /// Increment step count
    pub fn increment_step(&mut self) {
        self.step_count += 1;
    }
}

impl<F: Float> Default for OptimizerState<'_, F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-parameter state for optimizers
#[derive(Debug, Clone)]
pub struct ParameterState<'a, F: Float> {
    /// Momentum buffer
    pub momentum: Option<Tensor<'a, F>>,
    /// Squared gradient buffer (for Adam, RMSprop)
    pub exp_avg_sq: Option<Tensor<'a, F>>,
    /// Exponential moving average (for Adam)
    pub exp_avg: Option<Tensor<'a, F>>,
    /// Maximum squared gradient (for Adamax)
    pub exp_inf: Option<Tensor<'a, F>>,
    /// Step count for this parameter
    pub step: usize,
    /// Additional state
    pub extra_state: HashMap<String, Tensor<'a, F>>,
}

impl<F: Float> ParameterState<'_, F> {
    /// Create new parameter state
    pub fn new() -> Self {
        Self {
            momentum: None,
            exp_avg_sq: None,
            exp_avg: None,
            exp_inf: None,
            step: 0,
            extra_state: HashMap::new(),
        }
    }

    // Note: Buffer initialization skipped due to autograd's lazy evaluation
    // Buffers would be initialized when first needed during optimization
}

impl<F: Float> Default for ParameterState<'_, F> {
    fn default() -> Self {
        Self::new()
    }
}

/// State value types for optimizer configuration
#[derive(Debug, Clone)]
pub enum StateValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    String(String),
    FloatArray(Vec<f64>),
}

impl StateValue {
    /// Get as float
    pub fn as_float(&self) -> Option<f64> {
        match self {
            StateValue::Float(val) => Some(*val),
            StateValue::Int(val) => Some(*val as f64),
            _ => None,
        }
    }

    /// Get as integer
    pub fn as_int(&self) -> Option<i64> {
        match self {
            StateValue::Int(val) => Some(*val),
            StateValue::Float(val) => Some(*val as i64),
            _ => None,
        }
    }
}

/// Parameter group for different optimization settings
#[derive(Debug)]
pub struct ParameterGroup<F: Float> {
    /// Parameters in this group
    pub parameters: Vec<String>, // Parameter IDs
    /// Learning rate for this group
    pub learning_rate: f64,
    /// Weight decay
    pub weight_decay: f64,
    /// Group-specific configuration
    pub config: HashMap<String, StateValue>,
    /// Group name
    pub name: String,
    /// Phantom data to use type parameter
    _phantom: std::marker::PhantomData<F>,
}

impl<F: Float> ParameterGroup<F> {
    /// Create new parameter group
    pub fn new(_name: String, learning_rate: f64) -> Self {
        Self {
            parameters: Vec::new(),
            learning_rate,
            weight_decay: 0.0,
            config: HashMap::new(),
            name: _name,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Add parameter to group
    pub fn add_parameter(mut self, param_id: String) -> Self {
        self.parameters.push(param_id);
        self
    }

    /// Set weight decay
    pub fn weight_decay(mut self, decay: f64) -> Self {
        self.weight_decay = decay;
        self
    }

    /// Add configuration
    pub fn config(mut self, key: String, value: StateValue) -> Self {
        self.config.insert(key, value);
        self
    }
}

/// Optimizer configuration
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    /// Base learning rate
    pub learning_rate: f64,
    /// Weight decay
    pub weight_decay: f64,
    /// Momentum factor
    pub momentum: f64,
    /// Beta1 for Adam
    pub beta1: f64,
    /// Beta2 for Adam
    pub beta2: f64,
    /// Epsilon for numerical stability
    pub eps: f64,
    /// Amsgrad flag
    pub amsgrad: bool,
    /// Additional configuration
    pub extra_config: HashMap<String, StateValue>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            weight_decay: 0.0,
            momentum: 0.9,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            amsgrad: false,
            extra_config: HashMap::new(),
        }
    }
}

/// SGD optimizer implementation
pub struct SGDOptimizer<'a, F: Float> {
    /// Optimizer configuration
    _config: OptimizerConfig,
    /// Optimizer state
    state: OptimizerState<'a, F>,
    /// Parameter groups
    parameter_groups: Vec<ParameterGroup<F>>,
    buffers: Vec<Buffers<F>>,
}

impl<F: Float> SGDOptimizer<'_, F> {
    /// Create new SGD optimizer
    pub fn new(learning_rate: f64, momentum: f64) -> Self {
        let config = OptimizerConfig {
            learning_rate,
            momentum,
            ..Default::default()
        };

        Self {
            _config: config,
            state: OptimizerState::new(),
            parameter_groups: Vec::new(),
            buffers: Vec::new(),
        }
    }

    /// Create with weight decay
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self._config.weight_decay = weight_decay;
        self
    }
}

impl<F: Float> AutogradOptimizer<F> for SGDOptimizer<'_, F> {
    fn name(&self) -> &str {
        "SGD"
    }

    fn initialize(&mut self, parameters: &[&Tensor<F>]) -> Result<(), IntegrationError> {
        for (i, param) in parameters.iter().enumerate() {
            let param_id = format!("param_{i}");
            let param_state = ParameterState::new();
            // Skip shape-based initialization to avoid lazy evaluation issues
            self.state.set_param_state(param_id, param_state);
        }
        self.buffers.clear();
        Ok(())
    }

    fn step(
        &mut self,
        parameters: &mut [&mut Tensor<F>],
        gradients: &[&Tensor<F>],
    ) -> Result<(), IntegrationError> {
        sgd_step(&self._config, &mut self.buffers, parameters, gradients)?;
        self.state.increment_step();
        for index in 0..parameters.len() {
            self.state
                .param_state
                .entry(format!("param_{index}"))
                .or_default()
                .step += 1;
        }
        Ok(())
    }

    fn zero_grad(&mut self) {
        // The gradients are tensors of the caller; the optimizer keeps none of them.
    }

    fn learning_rate(&self) -> f64 {
        self._config.learning_rate
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self._config.learning_rate = lr;
    }

    fn state(&self) -> OptimizerState<'_, F> {
        self.state.clone()
    }

    fn set_state(&mut self, state: OptimizerState<'_, F>) {
        // Convert the incoming state to the correct lifetime
        let converted_state = OptimizerState {
            step_count: state.step_count,
            param_state: HashMap::new(), // Skip parameter state due to lifetime complexity
            global_state: state.global_state,
            config: state.config,
        };
        self.state = converted_state;
        self.buffers.clear();
    }

    fn parameter_groups(&self) -> &[ParameterGroup<F>] {
        &self.parameter_groups
    }

    fn add_parameter_group(&mut self, group: ParameterGroup<F>) {
        self.parameter_groups.push(group);
    }
}

/// Adam optimizer implementation
pub struct AdamOptimizer<'a, F: Float> {
    /// Optimizer configuration
    config: OptimizerConfig,
    /// Optimizer state
    state: OptimizerState<'a, F>,
    /// Parameter groups
    parameter_groups: Vec<ParameterGroup<F>>,
    buffers: Vec<Buffers<F>>,
}

impl<F: Float> AdamOptimizer<'_, F> {
    /// Create new Adam optimizer
    pub fn new(learning_rate: f64, beta1: f64, beta2: f64, eps: f64) -> Self {
        let config = OptimizerConfig {
            learning_rate,
            beta1,
            beta2,
            eps,
            ..Default::default()
        };

        Self {
            config,
            state: OptimizerState::new(),
            parameter_groups: Vec::new(),
            buffers: Vec::new(),
        }
    }

    /// Create with default Adam parameters
    pub fn default_adam(learning_rate: f64) -> Self {
        Self::new(learning_rate, 0.9, 0.999, 1e-8)
    }
}

impl<F: Float> AutogradOptimizer<F> for AdamOptimizer<'_, F> {
    fn name(&self) -> &str {
        "Adam"
    }

    fn initialize(&mut self, parameters: &[&Tensor<F>]) -> Result<(), IntegrationError> {
        for (i, param) in parameters.iter().enumerate() {
            let param_id = format!("param_{i}");
            let param_state = ParameterState::new();
            // Skip shape-based initialization to avoid lazy evaluation issues
            self.state.set_param_state(param_id, param_state);
        }
        self.buffers.clear();
        Ok(())
    }

    fn step(
        &mut self,
        parameters: &mut [&mut Tensor<F>],
        gradients: &[&Tensor<F>],
    ) -> Result<(), IntegrationError> {
        adam_step(&self.config, &mut self.buffers, parameters, gradients)?;
        self.state.increment_step();
        for index in 0..parameters.len() {
            self.state
                .param_state
                .entry(format!("param_{index}"))
                .or_default()
                .step += 1;
        }
        Ok(())
    }

    fn zero_grad(&mut self) {
        // The gradients are tensors of the caller; the optimizer keeps none of them.
    }

    fn learning_rate(&self) -> f64 {
        self.config.learning_rate
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.config.learning_rate = lr;
    }

    fn state(&self) -> OptimizerState<'_, F> {
        self.state.clone()
    }

    fn set_state(&mut self, state: OptimizerState<'_, F>) {
        // Convert the incoming state to the correct lifetime
        let converted_state = OptimizerState {
            step_count: state.step_count,
            param_state: HashMap::new(), // Skip parameter state due to lifetime complexity
            global_state: state.global_state,
            config: state.config,
        };
        self.state = converted_state;
        self.buffers.clear();
    }

    fn parameter_groups(&self) -> &[ParameterGroup<F>] {
        &self.parameter_groups
    }

    fn add_parameter_group(&mut self, group: ParameterGroup<F>) {
        self.parameter_groups.push(group);
    }
}

/// What an optimizer remembers about a parameter from one step to the next
///
/// These are values and not tensors, because a tensor would tie the optimizer to one graph.
#[derive(Debug, Clone)]
struct Buffers<F: Float> {
    /// Momentum, or for Adam the mean of the gradient
    first: Option<crate::NdArray<F>>,
    /// Mean of the squared gradient
    second: Option<crate::NdArray<F>>,
    /// Largest mean of the squared gradient so far (AMSGrad)
    largest: Option<crate::NdArray<F>>,
    step: i32,
}

impl<F: Float> Default for Buffers<F> {
    fn default() -> Self {
        Self {
            first: None,
            second: None,
            largest: None,
            step: 0,
        }
    }
}

fn real<F: Float>(value: f64) -> F {
    F::from(value).unwrap_or_else(F::nan)
}

/// The values of a parameter and its gradient, which have to be known without a context
fn values<F: Float>(
    parameter: &Tensor<F>,
    gradient: &Tensor<F>,
    index: usize,
) -> Result<(crate::NdArray<F>, crate::NdArray<F>), IntegrationError> {
    let value = |tensor: &Tensor<F>, what: &str| {
        tensor.eval(tensor.graph()).map_err(|error| {
            IntegrationError::TensorConversion(format!(
                "the {what} {index} has no value ({error:?}); variables and placeholders cannot \
                 be used here"
            ))
        })
    };
    let (parameter, gradient) = (value(parameter, "parameter")?, value(gradient, "gradient")?);
    if parameter.shape() != gradient.shape() {
        return Err(IntegrationError::TensorConversion(format!(
            "parameter {index} has the shape {:?}, its gradient {:?}",
            parameter.shape(),
            gradient.shape()
        )));
    }
    Ok((parameter, gradient))
}

/// Replace every parameter by a new one in the same graph. `update` changes the values of the
/// parameter; it gets the gradient with the weight decay added to it. Nothing is changed if one of
/// the parameters or gradients is not valid.
fn update_all<F: Float>(
    config: &OptimizerConfig,
    buffers: &mut Vec<Buffers<F>>,
    parameters: &mut [&mut Tensor<F>],
    gradients: &[&Tensor<F>],
    update: impl Fn(&mut Buffers<F>, &mut crate::NdArray<F>, &crate::NdArray<F>),
) -> Result<(), IntegrationError> {
    if parameters.len() != gradients.len() {
        return Err(IntegrationError::ModuleCompatibility(
            "Parameter and gradient count mismatch".to_string(),
        ));
    }
    let decay: F = real(config.weight_decay);
    let mut pairs = Vec::with_capacity(parameters.len());
    for (index, (parameter, gradient)) in parameters.iter().zip(gradients).enumerate() {
        let (value, mut gradient) = values(parameter, gradient, index)?;
        if config.weight_decay != 0.0 {
            gradient.zip_mut_with(&value, |g, &p| *g += decay * p);
        }
        let kept = buffers.get(index).and_then(|buffer| buffer.first.as_ref());
        if kept.is_some_and(|kept| kept.shape() != value.shape()) {
            return Err(IntegrationError::TensorConversion(format!(
                "parameter {index} has another shape than in the step before"
            )));
        }
        pairs.push((value, gradient));
    }
    buffers.resize_with(buffers.len().max(parameters.len()), Buffers::default);
    for ((parameter, buffer), (mut value, gradient)) in
        parameters.iter_mut().zip(buffers).zip(pairs)
    {
        update(buffer, &mut value, &gradient);
        let graph = parameter.graph();
        **parameter = super::neural::parameter(value, graph);
    }
    Ok(())
}

/// `v = momentum * v + g`, `p = p - lr * v`
fn sgd_step<F: Float>(
    config: &OptimizerConfig,
    buffers: &mut Vec<Buffers<F>>,
    parameters: &mut [&mut Tensor<F>],
    gradients: &[&Tensor<F>],
) -> Result<(), IntegrationError> {
    let (lr, momentum): (F, F) = (real(config.learning_rate), real(config.momentum));
    update_all(config, buffers, parameters, gradients, |buffer, p, g| {
        let velocity = match buffer.first.take() {
            Some(mut velocity) => {
                velocity.zip_mut_with(g, |v, &g| *v = momentum * *v + g);
                velocity
            }
            None => g.clone(),
        };
        p.zip_mut_with(&velocity, |p, &v| *p -= lr * v);
        buffer.first = Some(velocity);
    })
}

/// Kingma and Ba 2015, algorithm 1; with `amsgrad` Reddi, Kale and Kumar 2018
fn adam_step<F: Float>(
    config: &OptimizerConfig,
    buffers: &mut Vec<Buffers<F>>,
    parameters: &mut [&mut Tensor<F>],
    gradients: &[&Tensor<F>],
) -> Result<(), IntegrationError> {
    let (beta1, beta2): (F, F) = (real(config.beta1), real(config.beta2));
    let eps: F = real(config.eps);
    update_all(config, buffers, parameters, gradients, |buffer, p, g| {
        buffer.step = buffer.step.saturating_add(1);
        let zeros = || crate::NdArray::zeros(g.raw_dim());
        let mut mean = buffer.first.take().unwrap_or_else(zeros);
        let mut square = buffer.second.take().unwrap_or_else(zeros);
        mean.zip_mut_with(g, |m, &g| *m = beta1 * *m + (F::one() - beta1) * g);
        square.zip_mut_with(g, |v, &g| *v = beta2 * *v + (F::one() - beta2) * g * g);
        let rate: F = real(config.learning_rate / (1.0 - config.beta1.powi(buffer.step)));
        let correction: F = real(1.0 - config.beta2.powi(buffer.step));
        if config.amsgrad {
            let mut largest = buffer.largest.take().unwrap_or_else(zeros);
            largest.zip_mut_with(&square, |a, &b| *a = a.max(b));
            buffer.largest = Some(largest);
        }
        let scale = buffer.largest.as_ref().unwrap_or(&square);
        for ((p, &m), &v) in p.iter_mut().zip(&mean).zip(scale) {
            *p -= rate * m / ((v / correction).sqrt() + eps);
        }
        buffer.first = Some(mean);
        buffer.second = Some(square);
    })
}

/// Learning rate scheduler for autograd optimizers
pub trait LearningRateScheduler<F: Float> {
    /// Get current learning rate
    fn get_lr(&self) -> f64;

    /// Step the scheduler
    fn step(&mut self, optimizer: &mut dyn AutogradOptimizer<F>);

    /// Step with metric (for ReduceLROnPlateau)
    fn step_with_metric(&mut self, optimizer: &mut dyn AutogradOptimizer<F>, metric: f64);
}

/// Step learning rate scheduler
pub struct StepLRScheduler {
    initial_lr: f64,
    step_size: usize,
    gamma: f64,
    current_step: usize,
}

impl StepLRScheduler {
    /// Create new step scheduler
    pub fn new(initial_lr: f64, step_size: usize, gamma: f64) -> Self {
        Self {
            initial_lr,
            step_size,
            gamma,
            current_step: 0,
        }
    }
}

impl<F: Float> LearningRateScheduler<F> for StepLRScheduler {
    fn get_lr(&self) -> f64 {
        let decay_factor = (self.current_step / self.step_size) as f64;
        self.initial_lr * self.gamma.powf(decay_factor)
    }

    fn step(&mut self, optimizer: &mut dyn AutogradOptimizer<F>) {
        self.current_step += 1;
        let new_lr = <Self as LearningRateScheduler<F>>::get_lr(self);
        optimizer.set_learning_rate(new_lr);
    }

    fn step_with_metric(&mut self, optimizer: &mut dyn AutogradOptimizer<F>, metric: f64) {
        self.step(optimizer);
    }
}

/// Cosine annealing scheduler
pub struct CosineAnnealingLRScheduler {
    initial_lr: f64,
    min_lr: f64,
    t_max: usize,
    current_step: usize,
}

impl CosineAnnealingLRScheduler {
    /// Create new cosine annealing scheduler
    pub fn new(initial_lr: f64, t_max: usize, min_lr: f64) -> Self {
        Self {
            initial_lr,
            min_lr,
            t_max,
            current_step: 0,
        }
    }
}

impl<F: Float> LearningRateScheduler<F> for CosineAnnealingLRScheduler {
    fn get_lr(&self) -> f64 {
        let progress = (self.current_step as f64) / (self.t_max as f64);
        let cosine_factor = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.initial_lr - self.min_lr) * cosine_factor
    }

    fn step(&mut self, optimizer: &mut dyn AutogradOptimizer<F>) {
        self.current_step += 1;
        let new_lr = <Self as LearningRateScheduler<F>>::get_lr(self);
        optimizer.set_learning_rate(new_lr);
    }

    fn step_with_metric(&mut self, optimizer: &mut dyn AutogradOptimizer<F>, metric: f64) {
        self.step(optimizer);
    }
}

/// Optimizer factory for creating optimizers
pub struct OptimizerFactory;

impl OptimizerFactory {
    /// Create SGD optimizer
    pub fn sgd<'a, F: Float>(
        learning_rate: f64,
        momentum: f64,
    ) -> Box<dyn AutogradOptimizer<F> + 'a> {
        Box::new(SGDOptimizer::new(learning_rate, momentum))
    }

    /// Create Adam optimizer
    pub fn adam<'a, F: Float>(learningrate: f64) -> Box<dyn AutogradOptimizer<F> + 'a> {
        Box::new(AdamOptimizer::default_adam(learningrate))
    }

    /// Create custom Adam optimizer
    pub fn adam_custom<'a, F: Float>(
        learning_rate: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
    ) -> Box<dyn AutogradOptimizer<F> + 'a> {
        Box::new(AdamOptimizer::new(learning_rate, beta1, beta2, eps))
    }
}

/// Implement SciRS2Integration for optimizer state
impl<F: Float> SciRS2Integration for OptimizerState<'_, F> {
    fn module_name() -> &'static str {
        "scirs2-optim"
    }

    fn module_version() -> &'static str {
        "0.1.0"
    }

    fn check_compatibility() -> Result<(), IntegrationError> {
        match super::check_compatibility("scirs2-autograd", "scirs2-optim")? {
            true => Ok(()),
            false => Err(IntegrationError::ModuleCompatibility(
                "Version mismatch".to_string(),
            )),
        }
    }
}

/// Convert optimizer state to SciRS2Data
#[allow(dead_code)]
pub fn optimizer_to_scirs2_data<'a, F: Float>(
    optimizer: &dyn AutogradOptimizer<F>,
) -> SciRS2Data<'a, F> {
    let mut data = SciRS2Data::new();

    let state = optimizer.state();

    // Add optimizer metadata
    data = data.add_metadata("module_name".to_string(), "scirs2-optim".to_string());
    data = data.add_metadata("optimizer_name".to_string(), optimizer.name().to_string());
    data = data.add_metadata("step_count".to_string(), state.step_count.to_string());
    data = data.add_metadata(
        "learning_rate".to_string(),
        optimizer.learning_rate().to_string(),
    );

    // Add state information as metadata instead of tensor
    data = data.add_metadata("step_count_value".to_string(), state.step_count.to_string());

    data
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::tensor::Tensor;

    #[test]
    fn test_optimizer_state() {
        let mut state = OptimizerState::<f32>::new();

        let param_state = ParameterState::new();
        state.set_param_state("param_0".to_string(), param_state);

        assert_eq!(state.step_count, 0);
        assert!(state.get_param_state("param_0").is_some());

        state.increment_step();
        assert_eq!(state.step_count, 1);
    }

    #[test]
    fn test_parameter_group() {
        let group = ParameterGroup::<f32>::new("default".to_string(), 0.01)
            .add_parameter("param_0".to_string())
            .weight_decay(1e-4)
            .config("momentum".to_string(), StateValue::Float(0.9));

        assert_eq!(group.learning_rate, 0.01);
        assert_eq!(group.weight_decay, 1e-4);
        assert_eq!(group.parameters.len(), 1);
        assert!(group.config.contains_key("momentum"));
    }

    #[test]
    fn test_sgd_optimizer() {
        let optimizer = SGDOptimizer::<f32>::new(0.01, 0.9);

        assert_eq!(optimizer.name(), "SGD");
        assert_eq!(optimizer.learning_rate(), 0.01);

        // Skip tensor-based tests due to autograd's lazy evaluation
        assert_eq!(optimizer.state().param_state.len(), 0);
    }

    #[test]
    fn test_adam_optimizer() {
        let optimizer = AdamOptimizer::<f32>::default_adam(0.001);

        assert_eq!(optimizer.name(), "Adam");
        assert_eq!(optimizer.learning_rate(), 0.001);

        // Skip tensor-based tests due to autograd's lazy evaluation
        assert_eq!(optimizer.state().param_state.len(), 0);
    }

    #[test]
    fn test_learning_rate_scheduler() {
        let mut scheduler = StepLRScheduler::new(0.1, 5, 0.5);
        let mut optimizer = SGDOptimizer::<f64>::new(0.1, 0.0);

        assert_eq!(
            <StepLRScheduler as LearningRateScheduler<f64>>::get_lr(&scheduler),
            0.1f64
        );

        // Step 5 times
        for _ in 0..5 {
            scheduler.step(&mut optimizer);
        }

        // Learning rate should be reduced
        assert!(<StepLRScheduler as LearningRateScheduler<f64>>::get_lr(&scheduler) < 0.1);
    }

    #[test]
    fn test_cosine_annealing_scheduler() {
        let mut scheduler = CosineAnnealingLRScheduler::new(0.1, 10, 0.0);
        let mut optimizer = SGDOptimizer::<f64>::new(0.1, 0.0);

        let initial_lr: f64 =
            <CosineAnnealingLRScheduler as LearningRateScheduler<f64>>::get_lr(&scheduler);

        // Step halfway
        for _ in 0..5 {
            scheduler.step(&mut optimizer);
        }

        let halfway_lr =
            <CosineAnnealingLRScheduler as LearningRateScheduler<f64>>::get_lr(&scheduler);
        assert!(halfway_lr < initial_lr);
    }

    #[test]
    fn test_optimizer_factory() {
        // SGD factory: verify name and learning rate are correctly wired
        let sgd: Box<dyn AutogradOptimizer<f32>> = OptimizerFactory::sgd(0.01, 0.9);
        assert_eq!(sgd.name(), "SGD");
        assert!((sgd.learning_rate() - 0.01).abs() < 1e-10);
        assert_eq!(sgd.state().param_state.len(), 0);

        // Adam factory: verify name and learning rate
        let adam: Box<dyn AutogradOptimizer<f64>> = OptimizerFactory::adam(0.001);
        assert_eq!(adam.name(), "Adam");
        assert!((adam.learning_rate() - 0.001).abs() < 1e-13);
        assert_eq!(adam.state().param_state.len(), 0);

        // Adam custom factory: verify custom hyperparameters are reflected
        let adam_custom: Box<dyn AutogradOptimizer<f64>> =
            OptimizerFactory::adam_custom(0.005, 0.9, 0.999, 1e-8);
        assert_eq!(adam_custom.name(), "Adam");
        assert!((adam_custom.learning_rate() - 0.005).abs() < 1e-13);
        assert_eq!(adam_custom.state().param_state.len(), 0);
    }

    #[test]
    fn test_scirs2_integration() {
        let state = OptimizerState::<f32>::new();

        // Test basic state properties
        assert_eq!(state.step_count, 0);
        assert!(state.param_state.is_empty());
    }
}
