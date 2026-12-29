//! Sequential model implementation
//!
//! This module provides a sequential model implementation that chains
//! layers together in a linear sequence.

use crate::error::{NeuralError, Result};
use crate::layers::Layer;
use crate::losses::Loss;
use crate::models::{History, Model, TrainingConfig};
use crate::optimizers::Optimizer;
use scirs2_core::ndarray::{Array, Axis, IxDyn, ScalarOperand, Slice};
use scirs2_core::numeric::{Float, FromPrimitive, NumAssign};
use scirs2_core::random::rngs::StdRng;
use scirs2_core::random::seq::SliceRandom;
use scirs2_core::random::SeedableRng;
use std::fmt::{Debug, Display};

/// A sequential model that chains layers together in a linear sequence
pub struct Sequential<F: Float + Debug + ScalarOperand + NumAssign + 'static> {
    layers: Vec<Box<dyn Layer<F> + Send + Sync>>,
    layer_outputs: Vec<Array<F, scirs2_core::ndarray::IxDyn>>,
    input: Option<Array<F, scirs2_core::ndarray::IxDyn>>,
    history: History<F>,
}
impl<F: Float + Debug + ScalarOperand + FromPrimitive + Display + NumAssign + 'static> Default
    for Sequential<F>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float + Debug + ScalarOperand + FromPrimitive + Display + NumAssign + 'static> Clone
    for Sequential<F>
{
    fn clone(&self) -> Self {
        // Note: We can't clone the layer trait objects directly
        // This creates a new empty model - the Clone trait is mainly for testing
        Sequential {
            layers: Vec::new(), // Cannot clone trait objects
            layer_outputs: Vec::new(),
            input: None,
            history: History::default(),
        }
    }
}

impl<F: Float + Debug + ScalarOperand + FromPrimitive + Display + NumAssign + 'static>
    Sequential<F>
{
    /// Create a new empty sequential model
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            layer_outputs: Vec::new(),
            input: None,
            history: History::default(),
        }
    }

    /// Create a new sequential model from existing layers
    pub fn from_layers(layers: Vec<Box<dyn Layer<F> + Send + Sync>>) -> Self {
        Self {
            layers,
            layer_outputs: Vec::new(),
            input: None,
            history: History::default(),
        }
    }

    /// Add a layer to the model
    pub fn add_layer<L: Layer<F> + 'static + Send + Sync>(&mut self, layer: L) -> &mut Self {
        self.layers.push(Box::new(layer));
        self
    }

    /// Get the number of layers in the model
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Get the layers in the model
    pub fn layers(&self) -> &[Box<dyn Layer<F> + Send + Sync>] {
        &self.layers
    }

    /// Get a mutable reference to the layers in the model
    pub fn layers_mut(&mut self) -> &mut Vec<Box<dyn Layer<F> + Send + Sync>> {
        &mut self.layers
    }

    /// Get the training history
    pub fn training_history(&self) -> &History<F> {
        &self.history
    }

    /// Get a mutable reference to the training history
    pub fn training_history_mut(&mut self) -> &mut History<F> {
        &mut self.history
    }
    /// Predict on batched input data
    pub fn predict_batched(
        &self,
        inputs: &Array<F, scirs2_core::ndarray::IxDyn>,
        batch_size: usize,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        let inputshape = inputs.shape();
        let num_samples = inputshape.first().copied().unwrap_or(0);
        if batch_size == 0 || num_samples == 0 {
            return Err(NeuralError::InvalidArgument(format!(
                "Batches of {batch_size} rows from {num_samples} rows"
            )));
        }
        let mut outputs = Vec::new();
        for i in (0..num_samples).step_by(batch_size) {
            let end_idx = std::cmp::min(i + batch_size, num_samples);
            let batch = inputs
                .slice_axis(Axis(0), Slice::from(i..end_idx))
                .to_owned();
            let batch_output = self.forward(&batch)?;
            outputs.push(batch_output);
        }

        // Concatenate all batch outputs
        if outputs.len() == 1 {
            Ok(outputs.into_iter().next().expect("Operation failed"))
        } else {
            // For multiple batches, concatenate along the first axis
            let mut concatenated = outputs[0].clone();
            for output in outputs.into_iter().skip(1) {
                concatenated = scirs2_core::ndarray::concatenate![
                    scirs2_core::ndarray::Axis(0),
                    concatenated,
                    output
                ];
            }
            Ok(concatenated)
        }
    }

    /// Fit the model to training data
    ///
    /// Every epoch goes once through the training rows in batches of `config.batch_size` (the
    /// last batch may be smaller) with one step of `optimizer` for each. The learning rate is
    /// the optimizer's own; `config.learning_rate` is not used.
    ///
    /// `config.validation_split` takes the last rows of the data, which do not train. With
    /// `config.shuffle` the order of the training rows changes from epoch to epoch, in the same
    /// way in every run.
    ///
    /// The history gets, for every epoch, the mean over the training rows of the loss with which
    /// they trained, and the loss of the validation rows after the epoch. Without validation
    /// rows `val_loss` stays as it is.
    ///
    /// # Errors
    ///
    /// `InvalidArgument` for data without training rows, for different numbers of rows in
    /// `x_train` and `y_train`, a batch size of zero, and a validation split outside of
    /// `0.0..1.0` or so small that it takes no row; and the errors of [`Model::train_batch`].
    pub fn fit(
        &mut self,
        x_train: &Array<F, IxDyn>,
        y_train: &Array<F, IxDyn>,
        config: &TrainingConfig,
        loss_fn: &dyn Loss<F>,
        optimizer: &mut dyn Optimizer<F>,
    ) -> Result<()> {
        let invalid = |message: String| Err(NeuralError::InvalidArgument(message));
        let rows = |a: &Array<F, IxDyn>| a.shape().first().copied().unwrap_or(0);
        let num_samples = rows(x_train);
        if rows(y_train) != num_samples {
            let targets = rows(y_train);
            return invalid(format!(
                "{num_samples} rows of data and {targets} of targets"
            ));
        }
        if config.batch_size == 0 {
            return invalid("The batch size is zero".to_string());
        }
        let split = config.validation_split;
        if !(0.0..1.0).contains(&split) {
            return invalid(format!("The validation split {split} is not in 0.0..1.0"));
        }
        // the small number is for products like 0.1 * 10.0 that come out a little below
        let num_train = ((1.0 - split) * num_samples as f64 + 1e-9) as usize;
        if num_train == 0 {
            return invalid(format!("No rows to train with among {num_samples}"));
        }
        if split > 0.0 && num_train == num_samples {
            return invalid(format!(
                "The validation split {split} of {num_samples} rows is empty"
            ));
        }
        let validation = (num_train < num_samples).then(|| {
            let part = Slice::from(num_train..);
            [x_train, y_train].map(|a| a.slice_axis(Axis(0), part).to_owned())
        });

        let modes: Vec<bool> = self.layers.iter().map(|l| l.is_training()).collect();
        let result = self.fit_epochs(
            [x_train, y_train],
            num_train,
            validation.as_ref(),
            config,
            loss_fn,
            optimizer,
        );
        for (layer, mode) in self.layers.iter_mut().zip(modes) {
            layer.set_training(mode);
        }
        result
    }

    fn set_training(&mut self, training: bool) {
        for layer in &mut self.layers {
            layer.set_training(training);
        }
    }

    fn fit_epochs(
        &mut self,
        [x, y]: [&Array<F, IxDyn>; 2],
        num_train: usize,
        validation: Option<&[Array<F, IxDyn>; 2]>,
        config: &TrainingConfig,
        loss_fn: &dyn Loss<F>,
        optimizer: &mut dyn Optimizer<F>,
    ) -> Result<()> {
        let float = |n: usize| {
            F::from_usize(n).ok_or_else(|| NeuralError::ComputationError(format!("{n} as a float")))
        };
        let mut order: Vec<usize> = (0..num_train).collect();
        for epoch in 0..config.epochs {
            if config.shuffle {
                // a further call of `fit` goes on with other orders
                let mut rng = StdRng::seed_from_u64(self.history.train_loss.len() as u64);
                order.shuffle(&mut rng);
            }
            self.set_training(true);
            let mut sum = F::zero();
            for batch in order.chunks(config.batch_size) {
                let (batch_x, batch_y) = (x.select(Axis(0), batch), y.select(Axis(0), batch));
                let loss = self.train_batch(&batch_x, &batch_y, loss_fn, optimizer)?;
                sum += loss * float(batch.len())?;
            }
            let train_loss = sum / float(num_train)?;
            self.history.train_loss.push(train_loss);
            if let Some([x_val, y_val]) = validation {
                self.set_training(false);
                let val_loss = self.evaluate(x_val, y_val, loss_fn)?;
                self.history.val_loss.push(val_loss);
            }

            if config.verbose > 0 {
                let validation = match (validation, self.history.val_loss.last()) {
                    (Some(_), Some(loss)) => format!(" - val_loss: {loss:.4}"),
                    _ => String::new(),
                };
                println!(
                    "Epoch {}/{} - loss: {train_loss:.4}{validation}",
                    epoch + 1,
                    config.epochs
                );
            }
        }
        Ok(())
    }

    /// One step of the optimizer with the gradients of the last backward pass
    ///
    /// `reached` tells for every layer whether a gradient other than zero arrived at its output.
    fn step(&mut self, reached: &[bool], optimizer: &mut dyn Optimizer<F>) -> Result<()> {
        // Nothing changes before all gradients are known.
        let mut plans = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter_mut().enumerate() {
            plans.push(plan(layer.as_mut(), reached[index]).map_err(|reason| {
                let name = layer.layer_type();
                NeuralError::TrainingError(format!("Layer {index} ({name}) {reason}"))
            })?);
        }

        let mut params = Vec::new();
        let mut gradients = Vec::new();
        for (old, new) in plans.iter().flatten() {
            params.extend(old.iter().cloned());
            gradients.extend(new.iter().cloned());
        }
        if !params.is_empty() {
            optimizer.update(&mut params, &gradients)?;
        }

        let mut rest = &params[..];
        for (layer, plan) in self.layers.iter_mut().zip(&plans) {
            match plan {
                Some((old, _)) => {
                    let (own, others) = rest.split_at(old.len());
                    rest = others;
                    // Some layers add up gradients until `update`; a rate of zero clears them.
                    layer.update(F::zero())?;
                    layer.set_params(own)?;
                }
                None => layer.update(optimizer.get_learning_rate())?,
            }
        }
        Ok(())
    }
}

/// Parameters of a layer and their gradients
type Parameters<F> = (Vec<Array<F, IxDyn>>, Vec<Array<F, IxDyn>>);

fn same<F: Float>(a: &[Array<F, IxDyn>], b: &[Array<F, IxDyn>]) -> bool {
    let equal = |(x, y): (&F, &F)| x == y || (x.is_nan() && y.is_nan());
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.shape() == b.shape() && a.iter().zip(b).all(equal))
}

/// How a layer takes part in a step: with its parameters and gradients for the optimizer, or, as
/// `None`, through its own `update`. The error is the end of the sentence "Layer ...".
fn plan<F: Float + Debug + ScalarOperand + NumAssign>(
    layer: &mut dyn Layer<F>,
    reached: bool,
) -> std::result::Result<Option<Parameters<F>>, String> {
    let params = layer.params();
    if params.is_empty() {
        return match layer.parameter_count() {
            0 => Ok(None),
            n => Err(format!(
                "has {n} parameters and does not give access to them, so it cannot be trained here"
            )),
        };
    }
    // Does the layer take new parameters? The default of the trait ignores them.
    let moved: Vec<_> = params.iter().map(|p| p.mapv(|x| x + F::one())).collect();
    let settable = layer.set_params(&moved).is_ok() && same(&layer.params(), &moved);
    if settable {
        layer.set_params(&params).map_err(|e| e.to_string())?;
    } else if !same(&layer.params(), &params) {
        // a container with layers of both kinds
        layer.set_params(&params).map_err(|e| e.to_string())?;
    }

    let gradients = layer.gradients();
    let complete = gradients.len() == params.len()
        && gradients
            .iter()
            .zip(&params)
            .all(|(g, p)| g.shape() == p.shape());
    if settable && complete {
        return Ok(Some((params, gradients)));
    }
    if !settable {
        return Ok(None);
    }
    // A step of gradient descent with the rate one from zero shows the gradient.
    let zeros: Vec<_> = params.iter().map(|p| Array::zeros(p.raw_dim())).collect();
    layer.set_params(&zeros).map_err(|e| e.to_string())?;
    let updated = layer.update(F::one());
    let gradients: Vec<_> = layer.params().iter().map(|p| p.mapv(|x| -x)).collect();
    layer.set_params(&params).map_err(|e| e.to_string())?;
    updated.map_err(|e| e.to_string())?;
    if reached && gradients.iter().flatten().all(|g| g.is_zero()) {
        return Err("has parameters, but neither gradients nor an `update` that uses them".into());
    }
    Ok(Some((params, gradients)))
}

impl<F: Float + Debug + ScalarOperand + FromPrimitive + Display + NumAssign + 'static> Model<F>
    for Sequential<F>
{
    fn forward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        let mut current_output = input.clone();
        for layer in &self.layers {
            current_output = layer.forward(&current_output)?;
        }
        Ok(current_output)
    }
    fn backward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
        grad_output: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        if self.layer_outputs.is_empty() {
            return Err(NeuralError::InferenceError(
                "No forward pass performed before backward pass".to_string(),
            ));
        }
        let mut grad_input = grad_output.clone();
        // Iterate through layers in reverse
        for (i, layer) in self.layers.iter().enumerate().rev() {
            // Get input for this layer (either from previous layer or the original input)
            let layer_input = if i > 0 {
                &self.layer_outputs[i - 1]
            } else if let Some(saved_input) = &self.input {
                saved_input
            } else {
                // Fallback to the provided input if nothing is saved
                input
            };
            grad_input = layer.backward(layer_input, &grad_input)?;
        }
        Ok(grad_input)
    }
    fn update(&mut self, learningrate: F) -> Result<()> {
        for layer in &mut self.layers {
            layer.update(learningrate)?;
        }
        Ok(())
    }
    /// Forward pass, backward pass and one step of the optimizer; returns the loss before the step
    ///
    /// The optimizer gets the parameters of all layers that report them ([`Layer::params`]) and
    /// accept new ones ([`Layer::set_params`]). A layer that does not is trained by its own
    /// [`Layer::update`], which is gradient descent, with the learning rate of the optimizer.
    ///
    /// # Errors
    ///
    /// `TrainingError`, before any parameter changes, for a layer that says that it has
    /// parameters but offers no way to train them.
    fn train_batch(
        &mut self,
        inputs: &Array<F, scirs2_core::ndarray::IxDyn>,
        targets: &Array<F, scirs2_core::ndarray::IxDyn>,
        loss_fn: &dyn Loss<F>,
        optimizer: &mut dyn Optimizer<F>,
    ) -> Result<F> {
        // Forward pass
        let mut layer_outputs = Vec::with_capacity(self.layers.len());
        let mut current_output = inputs.clone();
        for layer in &self.layers {
            current_output = layer.forward(&current_output)?;
            layer_outputs.push(current_output.clone());
        }
        // Save outputs for backward pass
        self.input = Some(inputs.clone());
        self.layer_outputs = layer_outputs;
        // Compute loss
        let predictions = self
            .layer_outputs
            .last()
            .ok_or_else(|| NeuralError::InferenceError("No layers in model".to_string()))?;
        let loss = loss_fn.forward(predictions, targets)?;
        // Backward pass to compute gradients
        let loss_grad = loss_fn.backward(predictions, targets)?;
        let mut grad_input = loss_grad;
        // whether a gradient other than zero arrived at the output of a layer
        let mut output_gradients = vec![false; self.layers.len()];
        for (i, layer) in self.layers.iter().enumerate().rev() {
            output_gradients[i] = grad_input.iter().any(|g| !g.is_zero());
            let layer_input = if i > 0 {
                &self.layer_outputs[i - 1]
            } else {
                inputs
            };
            grad_input = layer.backward(layer_input, &grad_input)?;
        }
        self.step(&output_gradients, optimizer)?;
        Ok(loss)
    }
    fn predict(
        &self,
        inputs: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        self.forward(inputs)
    }

    fn evaluate(
        &self,
        inputs: &Array<F, scirs2_core::ndarray::IxDyn>,
        targets: &Array<F, scirs2_core::ndarray::IxDyn>,
        loss_fn: &dyn Loss<F>,
    ) -> Result<F> {
        let predictions = self.forward(inputs)?;
        loss_fn.forward(&predictions, targets)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Dense;
    use crate::losses::MeanSquaredError;
    use crate::models::TrainingConfig;
    use crate::optimizers::SGD;
    use scirs2_core::ndarray::Array2;
    use scirs2_core::random::rngs::SmallRng;
    use scirs2_core::random::SeedableRng;

    #[test]
    fn test_sequential_training() {
        let mut rng = SmallRng::seed_from_u64(42);
        let mut model = Sequential::<f64>::new();
        // Add layers
        model.add_layer(Dense::new(4, 8, None, &mut rng).expect("Operation failed"));
        model.add_layer(Dense::new(8, 4, None, &mut rng).expect("Operation failed"));
        model.add_layer(Dense::new(4, 1, None, &mut rng).expect("Operation failed"));
        // Create dummy data
        let train_x = Array2::<f64>::from_elem((100, 4), 0.5).into_dyn();
        let train_y = Array2::<f64>::from_elem((100, 1), 1.0).into_dyn();
        // Training configuration
        let config = TrainingConfig {
            batch_size: 10,
            epochs: 5,
            validation_split: 0.2,
            verbose: 0,
            ..Default::default()
        };
        let loss_fn = MeanSquaredError::new();
        let mut optimizer = SGD::new(0.01);
        // Train the model
        model
            .fit(&train_x, &train_y, &config, &loss_fn, &mut optimizer)
            .expect("Operation failed");
        // Check that training history was recorded
        assert!(!model.training_history().train_loss.is_empty());
        assert!(!model.training_history().val_loss.is_empty());
    }

    #[test]
    fn test_sequential_prediction() {
        let mut rng = SmallRng::seed_from_u64(42);
        let mut model = Sequential::<f64>::new();
        model.add_layer(Dense::new(3, 5, None, &mut rng).expect("Operation failed"));
        model.add_layer(Dense::new(5, 2, None, &mut rng).expect("Operation failed"));
        let input = Array2::<f64>::from_elem((2, 3), 0.5).into_dyn();
        let output = model.predict(&input).expect("Operation failed");
        assert_eq!(output.shape(), &[2, 2]);
    }

    #[test]
    fn test_batched_prediction() {
        let mut rng = SmallRng::seed_from_u64(42);
        let mut model = Sequential::<f64>::new();
        model.add_layer(Dense::new(3, 5, None, &mut rng).expect("Operation failed"));
        model.add_layer(Dense::new(5, 2, None, &mut rng).expect("Operation failed"));
        let input = Array2::<f64>::from_elem((25, 3), 0.5).into_dyn();
        let output = model.predict_batched(&input, 10).expect("Operation failed");
        assert_eq!(output.shape(), &[25, 2]);
    }
}
