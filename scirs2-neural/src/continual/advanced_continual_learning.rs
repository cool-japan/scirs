//! Advanced Continual Learning Techniques
//!
//! - Progressive Neural Networks (Rusu et al., 2016): a new column of layers for every task
//! - PackNet (Mallya and Lazebnik, 2018): a part of the weights for every task
//! - Learning without Forgetting (Li and Hoiem, 2017): the old network teaches the new one
//!
//! All of them train classifiers with mini-batches and Adam.

use crate::continual::shared_backbone::{MultiTaskArchitecture, TaskType};
use crate::continual::stack::{self, Stepper, Tensors};
use crate::error::{NeuralError, Result};
use crate::layers::{Dense, Layer};
use scirs2_core::ndarray::prelude::*;
use scirs2_core::ndarray::{concatenate, ArrayView1};
use scirs2_core::random::rng;
use std::collections::HashMap;
use std::sync::Arc;

/// Rate of Adam where the configuration has none
const LEARNING_RATE: f32 = 1e-3;
/// Hidden layers of the head of a task
const HEAD_LAYERS: [usize; 2] = [64, 32];

fn no_epochs() -> NeuralError {
    NeuralError::InvalidArgument("Training needs at least one epoch".to_string())
}

/// Progressive Neural Networks for continual learning
///
/// Every task has a column of layers. The input of each layer but the first is the output of
/// the layer before it, and linear functions of the outputs of the same layer in the columns of
/// the earlier tasks. Training a task leaves the earlier columns as they are, so nothing is
/// forgotten.
pub struct ProgressiveNeuralNetwork {
    /// Columns (one per task)
    pub columns: Vec<TaskColumn>,
    /// Lateral connections between columns (indexed by task, prev_column, source layer)
    lateral_connections: Vec<Vec<Vec<LateralConnection>>>,
    /// Current task being trained
    current_task: usize,
    /// Configuration
    config: ProgressiveConfig,
    /// Input dimension
    input_dim: usize,
}

/// Configuration for Progressive Neural Networks
#[derive(Debug, Clone)]
pub struct ProgressiveConfig {
    /// Base network architecture (layers per column)
    pub base_layers: Vec<usize>,
    /// Number of values that a layer gets from each earlier column
    pub lateral_connections_per_layer: usize,
    /// Learning rate for new columns
    pub column_learning_rate: f32,
    /// Learning rate for lateral connections
    pub lateral_learning_rate: f32,
    /// Freeze previous columns; `false` is not supported from the second task on
    pub freeze_previous_columns: bool,
}

impl Default for ProgressiveConfig {
    fn default() -> Self {
        Self {
            base_layers: vec![128, 64, 32],
            lateral_connections_per_layer: 16,
            column_learning_rate: 1e-3,
            lateral_learning_rate: 1e-4,
            freeze_previous_columns: true,
        }
    }
}

/// A single column in Progressive Neural Network
pub struct TaskColumn {
    /// Task ID
    task_id: usize,
    /// Layers in this column
    layers: Vec<Box<dyn Layer<f32> + Send + Sync>>,
    /// Output dimension
    output_dim: usize,
    /// Whether this column is frozen
    frozen: bool,
}

impl TaskColumn {
    /// Create a new task column
    pub fn new(
        task_id: usize,
        input_dim: usize,
        layer_sizes: &[usize],
        output_dim: usize,
    ) -> Result<Self> {
        Self::with_laterals(task_id, input_dim, layer_sizes, output_dim, 0)
    }

    /// A column whose layers after the first have `lateral_dim` more inputs
    fn with_laterals(
        task_id: usize,
        input_dim: usize,
        layer_sizes: &[usize],
        output_dim: usize,
        lateral_dim: usize,
    ) -> Result<Self> {
        let mut layers: Vec<Box<dyn Layer<f32> + Send + Sync>> = Vec::new();
        let mut current_dim = input_dim;
        for &layer_size in layer_sizes {
            let layer = Dense::new(current_dim, layer_size, Some("relu"), &mut rng())?;
            layers.push(Box::new(layer));
            current_dim = layer_size + lateral_dim;
        }
        // Output layer
        let output_layer = Dense::new(current_dim, output_dim, Some("softmax"), &mut rng())?;
        layers.push(Box::new(output_layer));
        Ok(Self {
            task_id,
            layers,
            output_dim,
            frozen: false,
        })
    }

    /// Forward pass through column
    ///
    /// Layer `i` gets the columns of `lateral_inputs[i]`, if there are any, after its other
    /// inputs. Returns the output and the outputs of all layers.
    pub fn forward(
        &self,
        input: &ArrayView2<f32>,
        lateral_inputs: &[Array2<f32>],
    ) -> Result<(Array2<f32>, Vec<Array2<f32>>)> {
        let mut current_output = input.to_owned();
        let mut layer_outputs = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            // Add lateral connections if available
            if i < lateral_inputs.len() && !lateral_inputs[i].is_empty() {
                let combined = self.combine_with_lateral(&current_output, &lateral_inputs[i])?;
                current_output = layer
                    .forward(&combined.into_dyn())?
                    .into_dimensionality()
                    .map_err(|e| NeuralError::ShapeMismatch(format!("{:?}", e)))?;
            } else {
                current_output = layer
                    .forward(&current_output.into_dyn())?
                    .into_dimensionality()
                    .map_err(|e| NeuralError::ShapeMismatch(format!("{:?}", e)))?;
            }
            layer_outputs.push(current_output.clone());
        }
        Ok((current_output, layer_outputs))
    }

    /// Combine current activation with lateral input
    fn combine_with_lateral(
        &self,
        current: &Array2<f32>,
        lateral: &Array2<f32>,
    ) -> Result<Array2<f32>> {
        if current.shape()[0] != lateral.shape()[0] {
            return Err(NeuralError::ShapeMismatch(
                "Batch size mismatch in lateral connection".to_string(),
            ));
        }
        let combined_dim = current.shape()[1] + lateral.shape()[1];
        let mut combined = Array2::zeros((current.shape()[0], combined_dim));
        combined
            .slice_mut(s![.., ..current.shape()[1]])
            .assign(current);
        combined
            .slice_mut(s![.., current.shape()[1]..])
            .assign(lateral);
        Ok(combined)
    }

    /// Freeze the column
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Check if column is frozen
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Get output dimension
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }
}

/// Lateral connection between columns: a trained linear function of the output of a layer
pub struct LateralConnection {
    /// Source column index
    #[allow(dead_code)]
    source_column: usize,
    /// Source layer index
    #[allow(dead_code)]
    source_layer: usize,
    /// Target layer index
    target_layer: usize,
    adapter: Dense<f32>,
}

impl LateralConnection {
    /// Create a new lateral connection
    pub fn new(
        source_column: usize,
        source_layer: usize,
        target_layer: usize,
        source_dim: usize,
        target_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            source_column,
            source_layer,
            target_layer,
            adapter: Dense::new(source_dim, target_dim, None, &mut rng())?,
        })
    }

    /// Apply lateral connection
    pub fn apply(&self, source_activation: &Array2<f32>) -> Result<Array2<f32>> {
        self.adapter
            .forward(&source_activation.clone().into_dyn())?
            .into_dimensionality()
            .map_err(|e| NeuralError::ShapeMismatch(format!("Lateral connection error: {e:?}")))
    }
}

impl ProgressiveNeuralNetwork {
    /// Create a new Progressive Neural Network
    pub fn new(input_dim: usize, config: ProgressiveConfig) -> Self {
        Self {
            columns: Vec::new(),
            lateral_connections: Vec::new(),
            current_task: 0,
            input_dim,
            config,
        }
    }

    /// Add a new task column
    pub fn add_task(&mut self, output_dim: usize) -> Result<()> {
        if !self.config.freeze_previous_columns && !self.columns.is_empty() {
            return Err(NeuralError::NotImplementedError(
                "Training the columns of earlier tasks again would change their results: \
                 freeze_previous_columns must be true"
                    .to_string(),
            ));
        }
        let new_column = TaskColumn::with_laterals(
            self.current_task,
            self.input_dim,
            &self.config.base_layers,
            output_dim,
            self.config.lateral_connections_per_layer * self.columns.len(),
        )?;

        // Freeze previous columns if configured
        for column in &mut self.columns {
            column.freeze();
        }

        // Create lateral connections from all previous columns
        let mut task_lateral_connections = Vec::new();
        for prev_col_idx in 0..self.columns.len() {
            let mut column_connections = Vec::new();
            for layer_idx in 0..self.config.base_layers.len() {
                let connection = LateralConnection::new(
                    prev_col_idx,
                    layer_idx,
                    layer_idx + 1,
                    self.config.base_layers[layer_idx],
                    self.config.lateral_connections_per_layer,
                )?;
                column_connections.push(connection);
            }
            task_lateral_connections.push(column_connections);
        }
        self.lateral_connections.push(task_lateral_connections);
        self.columns.push(new_column);
        self.current_task += 1;
        Ok(())
    }

    /// Forward pass for a specific task
    pub fn forward_task(&self, input: &ArrayView2<f32>, task_id: usize) -> Result<Array2<f32>> {
        if task_id >= self.columns.len() {
            return Err(NeuralError::InvalidArgument(format!(
                "Task {} not found",
                task_id
            )));
        }

        // Earlier columns also need the ones before them.
        let mut outputs: Vec<Vec<Array2<f32>>> = Vec::with_capacity(task_id + 1);
        for (column, connections) in self.columns[..=task_id]
            .iter()
            .zip(&self.lateral_connections)
        {
            let laterals = self.lateral_inputs(connections, &outputs, input.nrows())?;
            outputs.push(column.forward(input, &laterals)?.1);
        }
        outputs
            .pop()
            .and_then(|mut layers| layers.pop())
            .ok_or_else(|| NeuralError::InferenceError("The column has no layers".to_string()))
    }

    /// Lateral inputs of every layer of a column from the outputs of the earlier columns
    fn lateral_inputs(
        &self,
        connections: &[Vec<LateralConnection>],
        outputs: &[Vec<Array2<f32>>],
        samples: usize,
    ) -> Result<Vec<Array2<f32>>> {
        let mut laterals = vec![Array2::zeros((samples, 0)); self.config.base_layers.len() + 1];
        for (column, outputs) in connections.iter().zip(outputs) {
            for (connection, output) in column.iter().zip(outputs) {
                let target = &mut laterals[connection.target_layer];
                let values = connection.apply(output)?;
                *target = concatenate![Axis(1), *target, values];
            }
        }
        Ok(laterals)
    }

    /// Train on current task
    ///
    /// Trains the column and the lateral connections of the last added task. Returns the mean
    /// loss `-log p(label)` of the last epoch.
    ///
    /// # Errors
    ///
    /// For no task, no epochs, data and labels of different length, and labels without a class.
    pub fn train_current_task(
        &mut self,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
        epochs: usize,
    ) -> Result<f32> {
        if self.columns.is_empty() {
            return Err(NeuralError::InvalidArgument(
                "There is no task yet".to_string(),
            ));
        }
        stack::check_labels(data.nrows(), labels)?;
        let task = self.columns.len() - 1;
        // The outputs of the frozen columns do not change.
        let mut frozen: Vec<Vec<Array2<f32>>> = Vec::with_capacity(task);
        for (column, connections) in self.columns[..task].iter().zip(&self.lateral_connections) {
            let laterals = self.lateral_inputs(connections, &frozen, data.nrows())?;
            frozen.push(column.forward(data, &laterals)?.1);
        }

        let mut own = stack::parameters(&self.columns[task].layers);
        let mut lateral = self.lateral_parameters(task);
        let mut own_stepper = Stepper::adam(self.config.column_learning_rate, &own);
        let mut lateral_stepper = Stepper::adam(self.config.lateral_learning_rate, &lateral);
        let mut rng = stack::seeded(task as u64);
        let mut mean_loss = Err(no_epochs());
        for _epoch in 0..epochs {
            let mut total = 0.0;
            for batch in stack::batches(data.nrows(), &mut rng) {
                let x = data.select(Axis(0), &batch);
                let y = labels.select(Axis(0), &batch);
                let sources: Vec<Vec<Array2<f32>>> = frozen
                    .iter()
                    .map(|layers| layers.iter().map(|o| o.select(Axis(0), &batch)).collect())
                    .collect();
                let (loss, gradients, lateral_gradients) =
                    self.gradients(task, &x.view(), &y.view(), &sources)?;
                own_stepper.step(&mut own, &gradients);
                lateral_stepper.step(&mut lateral, &lateral_gradients);
                stack::set_parameters(&mut self.columns[task].layers, &own)?;
                self.set_lateral_parameters(task, &lateral)?;
                total += loss * batch.len() as f32;
            }
            mean_loss = Ok(total / data.nrows() as f32);
        }
        mean_loss
    }

    fn lateral_parameters(&self, task: usize) -> Tensors {
        self.lateral_connections[task]
            .iter()
            .flatten()
            .flat_map(|connection| connection.adapter.params())
            .collect()
    }

    fn set_lateral_parameters(&mut self, task: usize, mut params: &[ArrayD<f32>]) -> Result<()> {
        for connection in self.lateral_connections[task].iter_mut().flatten() {
            let (own, rest) = params.split_at(connection.adapter.params().len());
            connection.adapter.set_params(own)?;
            params = rest;
        }
        Ok(())
    }

    /// Loss of a task and its gradients for the column and the lateral connections
    fn gradients(
        &self,
        task: usize,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
        sources: &[Vec<Array2<f32>>],
    ) -> Result<(f32, Tensors, Tensors)> {
        let connections = &self.lateral_connections[task];
        let column = &self.columns[task];
        let laterals = self.lateral_inputs(connections, sources, data.nrows())?;
        let (output, outputs) = column.forward(data, &laterals)?;
        let (loss, mut grad) = stack::cross_entropy(&output.into_dyn(), labels)?;

        let width = self.config.lateral_connections_per_layer;
        let mut gradients: Vec<Tensors> = Vec::new();
        for (i, layer) in column.layers.iter().enumerate().rev() {
            // A dense layer uses the input of its last forward pass.
            let input = data.to_owned().into_dyn();
            let grad_input = layer.backward(&input, &grad)?;
            gradients.push(layer.gradients());
            if i > 0 {
                let grad_input = grad_input
                    .into_dimensionality::<Ix2>()
                    .map_err(|e| NeuralError::ShapeMismatch(format!("{e:?}")))?;
                let own = outputs[i - 1].ncols();
                for (k, connections) in connections.iter().enumerate() {
                    let start = own + k * width;
                    let part = grad_input.slice(s![.., start..start + width]).to_owned();
                    connections[i - 1]
                        .adapter
                        .backward(&sources[k][i - 1].clone().into_dyn(), &part.into_dyn())?;
                }
                grad = grad_input.slice(s![.., ..own]).to_owned().into_dyn();
            }
        }
        let lateral = connections
            .iter()
            .flatten()
            .flat_map(|connection| connection.adapter.gradients())
            .collect();
        Ok((
            loss,
            gradients.into_iter().rev().flatten().collect(),
            lateral,
        ))
    }

    /// Evaluate on all previous tasks
    pub fn evaluate_all_tasks(
        &self,
        task_data: &[(ArrayView2<f32>, ArrayView1<usize>)],
    ) -> Result<Vec<f32>> {
        let mut accuracies = Vec::new();
        for (task_id, (data, labels)) in task_data.iter().enumerate() {
            if task_id < self.columns.len() {
                let output = self.forward_task(data, task_id)?;
                let accuracy = stack::accuracy(&output.into_dyn(), labels)?;
                accuracies.push(accuracy);
            }
        }
        Ok(accuracies)
    }
}

/// PackNet: Pruning-based continual learning
///
/// Every task gets a part of the weights of the common layers, and its own head. A task is
/// trained with all weights that no earlier task owns, while those of the earlier tasks take
/// part without changing. Then the smallest of its weights are set to zero, which leaves them
/// to later tasks, and the others are trained again. A task is evaluated with the weights that
/// existed after its training, so nothing is forgotten. The biases of the common layers belong
/// to the first task.
pub struct PackNet {
    /// Base network architecture
    network: MultiTaskArchitecture,
    /// Pruning masks for each task
    pub task_masks: HashMap<usize, TaskMask>,
    /// Current task
    pub current_task: usize,
    config: PackNetConfig,
    /// Names of the trained tasks
    names: Vec<String>,
}

/// PackNet configuration
#[derive(Debug, Clone)]
pub struct PackNetConfig {
    /// Part of the weights trained for a task that are pruned again
    pub pruning_ratio: f32,
    /// Number of steps in which this part is pruned, with fine-tuning after each
    pub pruning_iterations: usize,
    /// Fine-tuning epochs after pruning; also the epochs before it
    pub fine_tune_epochs: usize,
    /// Weights with a smaller magnitude are pruned in any case
    pub magnitude_threshold: f32,
}

impl Default for PackNetConfig {
    fn default() -> Self {
        Self {
            pruning_ratio: 0.5,
            pruning_iterations: 3,
            fine_tune_epochs: 10,
            magnitude_threshold: 1e-3,
        }
    }
}

/// Pruning mask for a task
pub struct TaskMask {
    /// Weights of each layer that the task uses: its own and those of the earlier tasks
    pub layer_masks: Vec<Array2<bool>>,
    /// Part of the weights of each layer that the mask keeps, or, in
    /// [`PackNet::task_masks`], that no task owns yet
    pub available_capacity: Vec<f32>,
}

impl TaskMask {
    /// Create a new task mask
    pub fn new(_task_id: usize, layer_shapes: &[(usize, usize)]) -> Self {
        let layer_masks = layer_shapes
            .iter()
            .map(|(rows, cols)| Array2::from_elem((*rows, *cols), true))
            .collect();
        let available_capacity = vec![1.0; layer_shapes.len()];
        Self {
            layer_masks,
            available_capacity,
        }
    }

    /// Apply mask to parameters
    pub fn apply_mask(&self, parameters: &mut [Array2<f32>]) -> Result<()> {
        if parameters.len() != self.layer_masks.len() {
            return Err(NeuralError::InvalidArgument(
                "Parameter count mismatch".to_string(),
            ));
        }
        for (param, mask) in parameters.iter_mut().zip(&self.layer_masks) {
            if param.shape() != mask.shape() {
                return Err(NeuralError::ShapeMismatch(
                    "Shape mismatch in mask application".to_string(),
                ));
            }
            for ((i, j), &mask_val) in mask.indexed_iter() {
                if !mask_val {
                    param[[i, j]] = 0.0;
                }
            }
        }
        Ok(())
    }

    /// Prune the given part of the weights that the mask still has, the smallest first
    pub fn update_mask(&mut self, parameters: &[Array2<f32>], pruning_ratio: f32) -> Result<()> {
        for (layer_idx, (param, mask)) in parameters
            .iter()
            .zip(self.layer_masks.iter_mut())
            .enumerate()
        {
            let available_elements = mask.iter().filter(|&&x| x).count();
            let elements_to_prune = (available_elements as f32 * pruning_ratio) as usize;
            if elements_to_prune == 0 {
                continue;
            }
            let mut available_params: Vec<(f32, (usize, usize))> = mask
                .indexed_iter()
                .filter(|(_, &mask_val)| mask_val)
                .map(|((i, j), _)| (param[[i, j]].abs(), (i, j)))
                .collect();
            available_params
                .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, (i, j)) in available_params.iter().take(elements_to_prune) {
                mask[[*i, *j]] = false;
            }
            let total_elements = mask.len();
            let remaining_elements = mask.iter().filter(|&&x| x).count();
            self.available_capacity[layer_idx] = remaining_elements as f32 / total_elements as f32;
        }
        Ok(())
    }
}

/// The matrices of a list of weights and biases
fn weights_of(params: &[ArrayD<f32>]) -> Vec<Array2<f32>> {
    params
        .iter()
        .filter_map(|p| p.clone().into_dimensionality::<Ix2>().ok())
        .collect()
}

impl PackNet {
    /// Create a new PackNet
    pub fn new(input_dim: usize, backbone_layers: &[usize], config: PackNetConfig) -> Result<Self> {
        let network = MultiTaskArchitecture::new(input_dim, backbone_layers, &[])?;
        Ok(Self {
            network,
            task_masks: HashMap::new(),
            current_task: 0,
            config,
            names: Vec::new(),
        })
    }

    /// Weights that no task owns yet
    fn free_weights(&self) -> Vec<Array2<bool>> {
        let weights = weights_of(&self.network.backbone_parameters());
        match self
            .current_task
            .checked_sub(1)
            .and_then(|last| self.task_masks.get(&last))
        {
            Some(mask) => mask
                .layer_masks
                .iter()
                .map(|m| m.mapv(|owned| !owned))
                .collect(),
            None => weights
                .iter()
                .map(|w| Array2::from_elem(w.raw_dim(), true))
                .collect(),
        }
    }

    /// Train on a new task
    ///
    /// Returns the mean loss `-log p(label)` of the last epoch.
    ///
    /// # Errors
    ///
    /// For a name that exists already, tasks that are no classification, data and labels of
    /// different length, labels without a class, a pruning ratio outside of `0..1`, no epochs,
    /// and when the earlier tasks left no weights.
    pub fn train_task(
        &mut self,
        task_name: String,
        output_dim: usize,
        task_type: TaskType,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        stack::check_labels(data.nrows(), labels)?;
        let ratio = self.config.pruning_ratio;
        if !(0.0..1.0).contains(&ratio) {
            return Err(NeuralError::InvalidArgument(format!(
                "The pruning ratio must be at least 0 and less than 1, not {ratio}"
            )));
        }
        if self.config.fine_tune_epochs == 0 {
            return Err(no_epochs());
        }
        let free = self.free_weights();
        if !free.iter().flatten().any(|&free| free) {
            return Err(NeuralError::InvalidArgument(
                "The earlier tasks own all weights".to_string(),
            ));
        }
        self.network
            .add_classifier(&task_name, &HEAD_LAYERS, output_dim, task_type)?;
        self.names.push(task_name.clone());

        let mut own = TaskMask {
            available_capacity: vec![1.0; free.len()],
            layer_masks: free,
        };
        let result = self.train_and_prune(&task_name, &mut own, data, labels);
        // Without training, the task and its name do not exist.
        let loss = match result {
            Ok(loss) => loss,
            Err(error) => {
                self.names.pop();
                self.network.remove_task(&task_name);
                return Err(error);
            }
        };

        let free = self.free_weights();
        let mut mask = own;
        for (k, free) in free.iter().enumerate() {
            mask.layer_masks[k].zip_mut_with(free, |used, free| *used |= !free);
            let left = mask.layer_masks[k].iter().filter(|&&used| !used).count();
            mask.available_capacity[k] = left as f32 / free.len() as f32;
        }
        self.task_masks.insert(self.current_task, mask);
        self.current_task += 1;
        Ok(loss)
    }

    /// Training, and pruning in equal steps with fine-tuning; `own` is then what is kept
    fn train_and_prune(
        &mut self,
        task_name: &str,
        own: &mut TaskMask,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        let mut loss = self.train_phase(task_name, own, data, labels)?;
        let steps = self.config.pruning_iterations;
        let kept = (1.0 - self.config.pruning_ratio).powf(1.0 / steps.max(1) as f32);
        for _ in 0..steps {
            let before: Vec<Array2<bool>> = own.layer_masks.clone();
            let mut params = self.network.backbone_parameters();
            let weights = weights_of(&params);
            own.update_mask(&weights, 1.0 - kept)?;
            for (mask, weights) in own.layer_masks.iter_mut().zip(&weights) {
                let threshold = self.config.magnitude_threshold;
                mask.zip_mut_with(weights, |keep, w| *keep &= w.abs() >= threshold);
            }
            for ((weights, before), after) in params
                .iter_mut()
                .filter(|p| p.ndim() == 2)
                .zip(&before)
                .zip(&own.layer_masks)
            {
                for ((w, before), after) in weights.iter_mut().zip(before).zip(after) {
                    if *before && !after {
                        *w = 0.0;
                    }
                }
            }
            self.network.backbone_mut().set_parameters(&params)?;
            loss = self.train_phase(task_name, own, data, labels)?;
        }
        Ok(loss)
    }

    /// Train the head and the weights in the mask
    fn train_phase(
        &mut self,
        task_name: &str,
        own: &TaskMask,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        let mut common = self.network.backbone_parameters();
        let mut head = self.network.head(task_name)?.parameters();
        let mut common_stepper = Stepper::adam(LEARNING_RATE, &common);
        let mut head_stepper = Stepper::adam(LEARNING_RATE, &head);
        let mut rng = stack::seeded(self.current_task as u64);
        let mut mean_loss = Err(no_epochs());
        for _epoch in 0..self.config.fine_tune_epochs {
            let mut total = 0.0;
            for batch in stack::batches(data.nrows(), &mut rng) {
                let y = labels.select(Axis(0), &batch);
                let input = data.select(Axis(0), &batch).into_dyn();
                let features = stack::forward(self.network.backbone().layers(), input)?;
                let layers = self.network.head(task_name)?.layers();
                let trace = stack::forward(layers, features.output.clone())?;
                let (loss, grad) = stack::cross_entropy(&trace.output, &y.view())?;
                let (head_gradients, grad) = stack::backward(layers, &trace, grad)?;
                let (mut gradients, _) =
                    stack::backward(self.network.backbone().layers(), &features, grad)?;

                let mut masks = own.layer_masks.iter();
                for gradient in &mut gradients {
                    if gradient.ndim() == 2 {
                        if let Some(mask) = masks.next() {
                            for (g, &own) in gradient.iter_mut().zip(mask) {
                                if !own {
                                    *g = 0.0;
                                }
                            }
                        }
                    } else if self.current_task > 0 {
                        gradient.fill(0.0);
                    }
                }
                common_stepper.step(&mut common, &gradients);
                head_stepper.step(&mut head, &head_gradients);
                self.network.backbone_mut().set_parameters(&common)?;
                stack::set_parameters(self.network.head_mut(task_name)?.layers_mut(), &head)?;
                total += loss * batch.len() as f32;
            }
            mean_loss = Ok(total / data.nrows() as f32);
        }
        mean_loss
    }

    /// Probabilities `[samples, classes]` of a trained task, with the weights of its mask
    pub fn predict(&self, task_name: &str, data: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let mask = self
            .names
            .iter()
            .position(|name| name == task_name)
            .and_then(|id| self.task_masks.get(&id))
            .ok_or_else(|| NeuralError::InvalidArgument(format!("Task '{task_name}' not found")))?;
        let params = self.network.backbone_parameters();
        let mut weights = weights_of(&params);
        mask.apply_mask(&mut weights)?;
        let mut features = data.to_owned();
        for (weights, bias) in weights.iter().zip(params.iter().filter(|p| p.ndim() == 1)) {
            if features.ncols() != weights.nrows() {
                return Err(NeuralError::ShapeMismatch(format!(
                    "{} features for a layer with {} inputs",
                    features.ncols(),
                    weights.nrows()
                )));
            }
            features = (features.dot(weights) + bias)
                .into_dimensionality::<Ix2>()
                .map_err(|e| NeuralError::ShapeMismatch(format!("{e:?}")))?;
            features.mapv_inplace(|v| v.max(0.0));
        }
        self.network.head(task_name)?.forward(&features.view())
    }

    /// Accuracy on all tasks
    pub fn evaluate_all_tasks(
        &self,
        task_data: &HashMap<String, (Array2<f32>, Array1<usize>)>,
    ) -> Result<HashMap<String, f32>> {
        let mut results = HashMap::new();
        for (task_name, (data, labels)) in task_data {
            let output = self.predict(task_name, &data.view())?;
            let accuracy = stack::accuracy(&output.into_dyn(), &labels.view())?;
            results.insert(task_name.clone(), accuracy);
        }
        Ok(results)
    }

    /// Get network utilization statistics
    pub fn get_utilization_stats(&self) -> HashMap<String, f32> {
        let mut stats = HashMap::new();
        for (task_id, mask) in &self.task_masks {
            let avg_capacity = if mask.available_capacity.is_empty() {
                0.0
            } else {
                mask.available_capacity.iter().sum::<f32>() / mask.available_capacity.len() as f32
            };
            stats.insert(format!("task_{}", task_id), avg_capacity);
        }
        let total_capacity = if stats.is_empty() {
            0.0
        } else {
            stats.values().sum::<f32>() / stats.len() as f32
        };
        stats.insert("average_capacity".to_string(), total_capacity);
        stats.insert("num_tasks".to_string(), self.task_masks.len() as f32);
        stats
    }

    /// Get detailed task information
    pub fn get_task_info(&self) -> Vec<(usize, f32)> {
        self.task_masks
            .iter()
            .map(|(task_id, mask)| {
                let avg_capacity = if mask.available_capacity.is_empty() {
                    0.0
                } else {
                    mask.available_capacity.iter().sum::<f32>()
                        / mask.available_capacity.len() as f32
                };
                (*task_id, avg_capacity)
            })
            .collect()
    }
}

/// Learning without Forgetting (LwF) implementation
///
/// Every task has a head on the common layers. While the network learns a new task, the outputs
/// of the old heads on the new data should stay those of the network before.
pub struct LearningWithoutForgetting {
    /// Current model
    model: MultiTaskArchitecture,
    /// The model before each task but the first; the last one is the teacher
    pub teacher_models: Vec<Arc<MultiTaskArchitecture>>,
    config: LwFConfig,
    /// Current task ID
    pub current_task: usize,
}

/// LwF configuration
#[derive(Debug, Clone)]
pub struct LwFConfig {
    /// Distillation temperature
    pub temperature: f32,
    /// Distillation loss weight
    pub distillation_weight: f32,
    /// Task loss weight
    pub task_weight: f32,
    /// Number of epochs for a task
    pub distillation_epochs: usize,
}

impl Default for LwFConfig {
    fn default() -> Self {
        Self {
            temperature: 4.0,
            distillation_weight: 1.0,
            task_weight: 1.0,
            distillation_epochs: 50,
        }
    }
}

impl LearningWithoutForgetting {
    /// Create a new LwF instance
    pub fn new(input_dim: usize, backbone_layers: &[usize], config: LwFConfig) -> Result<Self> {
        let model = MultiTaskArchitecture::new(input_dim, backbone_layers, &[])?;
        Ok(Self {
            model,
            teacher_models: Vec::new(),
            config,
            current_task: 0,
        })
    }

    /// Learn a new task with knowledge distillation
    ///
    /// Returns the mean loss of the last epoch, with the distillation loss of the earlier tasks.
    ///
    /// # Errors
    ///
    /// For a name that exists already, tasks that are no classification, data and labels of
    /// different length, labels without a class, and no epochs.
    pub fn learn_task(
        &mut self,
        task_name: String,
        output_dim: usize,
        task_type: TaskType,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        stack::check_labels(data.nrows(), labels)?;
        if self.config.distillation_epochs == 0 {
            return Err(no_epochs());
        }
        let teacher = self.model.duplicate()?;
        let old: Vec<String> = teacher.task_names();
        let features = teacher.backbone().forward(data)?;
        let mut targets = Vec::with_capacity(old.len());
        for name in &old {
            targets.push(teacher.head(name)?.forward(&features.view())?);
        }
        let mut student = teacher.duplicate()?;
        student.add_classifier(&task_name, &HEAD_LAYERS, output_dim, task_type)?;
        // The new head comes first.
        let names: Vec<&String> = std::iter::once(&task_name).chain(&old).collect();
        let loss = self.train(&mut student, &names, &targets, data, labels)?;
        if self.current_task > 0 {
            self.teacher_models.push(Arc::new(teacher));
        }
        self.model = student;
        self.current_task += 1;
        Ok(loss)
    }

    /// Train all parameters of the student; the result is the mean loss of the last epoch
    fn train(
        &self,
        student: &mut MultiTaskArchitecture,
        names: &[&String],
        targets: &[Array2<f32>],
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        let mut params = student.backbone_parameters();
        let mut counts = vec![params.len()];
        for name in names {
            let head = student.head(name)?.parameters();
            counts.push(head.len());
            params.extend(head);
        }
        let mut stepper = Stepper::adam(LEARNING_RATE, &params);
        let mut rng = stack::seeded(self.current_task as u64);
        let mut mean_loss = Err(no_epochs());
        for _epoch in 0..self.config.distillation_epochs {
            let mut total = 0.0;
            for batch in stack::batches(data.nrows(), &mut rng) {
                let (loss, gradients) =
                    self.gradients(student, names, targets, data, labels, &batch)?;
                stepper.step(&mut params, &gradients);
                let (own, mut rest) = params.split_at(counts[0]);
                student.backbone_mut().set_parameters(own)?;
                for (name, &count) in names.iter().zip(&counts[1..]) {
                    let (own, others) = rest.split_at(count);
                    stack::set_parameters(student.head_mut(name)?.layers_mut(), own)?;
                    rest = others;
                }
                total += loss * batch.len() as f32;
            }
            mean_loss = Ok(total / data.nrows() as f32);
        }
        mean_loss
    }

    /// Weighted sum of the losses of a batch and its gradients for the common layers and all
    /// heads
    fn gradients(
        &self,
        student: &MultiTaskArchitecture,
        names: &[&String],
        targets: &[Array2<f32>],
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
        batch: &[usize],
    ) -> Result<(f32, Tensors)> {
        let input = data.select(Axis(0), batch).into_dyn();
        let features = stack::forward(student.backbone().layers(), input)?;
        let mut grad_features = ArrayD::zeros(features.output.raw_dim());
        let mut heads = Tensors::new();
        let mut total = 0.0;
        for (i, name) in names.iter().enumerate() {
            let layers = student.head(name)?.layers();
            let trace = stack::forward(layers, features.output.clone())?;
            let (weight, (loss, grad)) = if i == 0 {
                let y = labels.select(Axis(0), batch);
                let loss = stack::cross_entropy(&trace.output, &y.view())?;
                (self.config.task_weight, loss)
            } else {
                let target = targets[i - 1].select(Axis(0), batch);
                let temperature = self.config.temperature;
                let loss = stack::distillation(&trace.output, &target.view(), temperature)?;
                (self.config.distillation_weight, loss)
            };
            let (gradients, grad) = stack::backward(layers, &trace, grad * weight)?;
            heads.extend(gradients);
            grad_features += &grad;
            total += weight * loss;
        }
        let (mut gradients, _) =
            stack::backward(student.backbone().layers(), &features, grad_features)?;
        gradients.extend(heads);
        Ok((total, gradients))
    }

    /// Probabilities `[samples, classes]` of a task
    pub fn evaluate_task(&self, task_name: &str, data: &ArrayView2<f32>) -> Result<Array2<f32>> {
        self.model.forward_task(data, task_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_progressive_neural_network_creation() {
        let config = ProgressiveConfig::default();
        let pnn = ProgressiveNeuralNetwork::new(10, config);
        assert_eq!(pnn.columns.len(), 0);
    }

    #[test]
    fn test_progressive_add_task() {
        let config = ProgressiveConfig {
            base_layers: vec![16, 8],
            ..Default::default()
        };
        let mut pnn = ProgressiveNeuralNetwork::new(10, config);
        pnn.add_task(5).expect("add_task failed");
        assert_eq!(pnn.columns.len(), 1);
        pnn.add_task(3).expect("add_task failed");
        assert_eq!(pnn.columns.len(), 2);
    }

    #[test]
    fn test_pack_net_creation() {
        let config = PackNetConfig::default();
        let packnet = PackNet::new(10, &[16, 8], config).expect("PackNet::new failed");
        assert_eq!(packnet.current_task, 0);
        assert!(packnet.task_masks.is_empty());
    }

    #[test]
    fn test_learning_without_forgetting_creation() {
        let config = LwFConfig::default();
        let lwf = LearningWithoutForgetting::new(10, &[16, 8], config)
            .expect("LearningWithoutForgetting::new failed");
        assert_eq!(lwf.current_task, 0);
        assert!(lwf.teacher_models.is_empty());
    }

    #[test]
    fn test_task_mask() {
        let layer_shapes = vec![(10, 5), (5, 3)];
        let mut mask = TaskMask::new(0, &layer_shapes);
        assert_eq!(mask.layer_masks.len(), 2);
        assert_eq!(mask.available_capacity.len(), 2);
        assert!(mask
            .available_capacity
            .iter()
            .all(|&x| (x - 1.0).abs() < 1e-6));

        let mut params = vec![
            Array2::from_elem((10, 5), 1.0_f32),
            Array2::from_elem((5, 3), 1.0_f32),
        ];
        mask.apply_mask(&mut params).expect("apply_mask failed");
        assert!(params[0].iter().all(|&x| (x - 1.0).abs() < 1e-6));
    }

    /// Two different classifications of the same kind of points
    fn tasks() -> [(Array2<f32>, Array1<usize>); 2] {
        [0, 1].map(|task| {
            let x = Array2::from_shape_fn((64, 2), |(i, j)| {
                let t = i as f32 * 0.71 + task as f32;
                if j == 0 {
                    t.sin()
                } else {
                    (1.7 * t).cos()
                }
            });
            let y = x
                .outer_iter()
                .map(|r| {
                    usize::from(if task == 0 {
                        r[0] > 0.0
                    } else {
                        r[0] + r[1] < 0.2
                    })
                })
                .collect();
            (x, y)
        })
    }

    const CLASSES: TaskType = TaskType::Classification { num_classes: 2 };

    #[test]
    fn progressive_columns_learn_and_never_forget() {
        let config = ProgressiveConfig {
            base_layers: vec![16, 8],
            lateral_connections_per_layer: 4,
            column_learning_rate: 0.01,
            lateral_learning_rate: 0.01,
            freeze_previous_columns: true,
        };
        let mut network = ProgressiveNeuralNetwork::new(2, config);
        let [first, second] = tasks();
        assert!(network
            .train_current_task(&first.0.view(), &first.1.view(), 1)
            .is_err());
        network.add_task(2).expect("task");
        let loss = network
            .train_current_task(&first.0.view(), &first.1.view(), 60)
            .expect("trained");
        assert!(loss < 0.2, "{loss}");
        let before = network.forward_task(&first.0.view(), 0).expect("output");
        for _ in 0..2 {
            network.add_task(2).expect("task");
            let loss = network
                .train_current_task(&second.0.view(), &second.1.view(), 60)
                .expect("trained");
            assert!(loss < 0.2, "{loss}");
        }
        assert_eq!(
            before,
            network.forward_task(&first.0.view(), 0).expect("output")
        );
        let accuracies = network
            .evaluate_all_tasks(&[
                (first.0.view(), first.1.view()),
                (second.0.view(), second.1.view()),
                (second.0.view(), second.1.view()),
            ])
            .expect("accuracies");
        assert!(accuracies.iter().all(|&a| a > 0.9), "{accuracies:?}");
        assert!(network
            .train_current_task(&first.0.view(), &first.1.view(), 0)
            .is_err());
    }

    #[test]
    fn lateral_gradients_are_derivatives() {
        let config = ProgressiveConfig {
            base_layers: vec![5, 4],
            lateral_connections_per_layer: 3,
            ..Default::default()
        };
        let mut network = ProgressiveNeuralNetwork::new(2, config);
        for _ in 0..3 {
            network.add_task(2).expect("task");
        }
        let (x, y) = &tasks()[0];
        let x = x.slice(s![..6, ..]);
        let y = y.slice(s![..6]);
        let mut sources = Vec::new();
        for task in 0..2 {
            let laterals = network
                .lateral_inputs(&network.lateral_connections[task], &sources, 6)
                .expect("laterals");
            sources.push(
                network.columns[task]
                    .forward(&x, &laterals)
                    .expect("outputs")
                    .1,
            );
        }
        let (_, _, gradient) = network.gradients(2, &x, &y, &sources).expect("gradients");
        let params = network.lateral_parameters(2);
        assert_eq!(params.len(), gradient.len());
        let mut compared = 0.0f32;
        for (k, tensor) in params.iter().enumerate() {
            let mut loss = |h: f32| {
                let mut p = params.clone();
                // Along the gradient, so that rounding errors matter less
                p[k].scaled_add(h, &gradient[k]);
                network.set_lateral_parameters(2, &p).expect("set");
                let output = network.forward_task(&x, 2).expect("output");
                stack::cross_entropy(&output.into_dyn(), &y)
                    .expect("loss")
                    .0
            };
            let square: f32 = gradient[k].iter().map(|g| g * g).sum();
            if square > 1e-6 {
                let h = 1e-2 / square.sqrt();
                let numeric = (loss(h) - loss(-h)) / (2.0 * h);
                assert!(
                    (numeric - square).abs() < 0.05 * square + 1e-4,
                    "{numeric} {square}"
                );
                compared += tensor.len() as f32;
            }
        }
        assert!(compared > 10.0);
    }

    #[test]
    fn packed_tasks_share_the_weights() {
        let config = PackNetConfig {
            fine_tune_epochs: 60,
            pruning_iterations: 2,
            ..Default::default()
        };
        let mut net = PackNet::new(2, &[16, 8], config).expect("PackNet");
        let [first, second] = tasks();
        for (name, (x, y)) in [("a", &first), ("b", &second)] {
            let loss = net
                .train_task(name.to_string(), 2, CLASSES, &x.view(), &y.view())
                .expect("trained");
            assert!(loss < 0.3, "{loss}");
            if name == "a" {
                let free = &net.task_masks[&0].available_capacity;
                assert!(free.iter().all(|f| (f - 0.5).abs() < 0.05), "{free:?}");
            }
        }
        let output = net.predict("a", &first.0.view()).expect("output");
        let mut third = PackNet::new(2, &[16, 8], net.config.clone()).expect("PackNet");
        std::mem::swap(&mut third, &mut net);
        let (x, y) = &second;
        third
            .train_task("c".to_string(), 2, CLASSES, &x.view(), &y.view())
            .expect("trained");
        // Later tasks leave the results of the earlier ones exactly as they were.
        assert_eq!(output, third.predict("a", &first.0.view()).expect("output"));
        let data = HashMap::from([("a".to_string(), first), ("b".to_string(), second.clone())]);
        let accuracies = third.evaluate_all_tasks(&data).expect("accuracies");
        assert!(accuracies.values().all(|&a| a > 0.9), "{accuracies:?}");
        let (used_a, used_c) = (&third.task_masks[&0], &third.task_masks[&2]);
        for (a, c) in used_a.layer_masks.iter().zip(&used_c.layer_masks) {
            assert!(a.iter().zip(c).all(|(&a, &c)| !a || c));
        }

        let (x, y) = &second;
        for (name, kind) in [
            ("a", CLASSES),
            ("d", TaskType::Regression { output_dim: 2 }),
        ] {
            let result = third.train_task(name.to_string(), 2, kind, &x.view(), &y.view());
            assert!(result.is_err());
        }
        let result = third.train_task("d".to_string(), 1, CLASSES, &x.view(), &y.view());
        assert!(result.is_err() && third.predict("d", &x.view()).is_err());
        assert!(third
            .train_task("d".to_string(), 2, CLASSES, &x.view(), &y.view())
            .is_ok());
    }

    #[test]
    fn distillation_remembers_the_first_task() {
        let [first, second] = tasks();
        // Both tasks have other inputs, so that the new data say little about the old task.
        let second = (second.0 * 0.5 + 1.0, second.1);
        let change = |weight: f32| {
            let config = LwFConfig {
                distillation_weight: weight,
                distillation_epochs: 150,
                ..Default::default()
            };
            let mut lwf = LearningWithoutForgetting::new(2, &[16], config).expect("LwF");
            for (name, (x, y)) in [("a", &first), ("b", &second)] {
                let loss = lwf
                    .learn_task(name.to_string(), 2, CLASSES, &x.view(), &y.view())
                    .expect("learned");
                assert!(loss.is_finite());
                let output = lwf.evaluate_task(name, &x.view()).expect("output");
                let accuracy = stack::accuracy(&output.into_dyn(), &y.view()).expect("accuracy");
                assert!(accuracy > 0.85, "{name} {accuracy}");
            }
            assert_eq!((lwf.current_task, lwf.teacher_models.len()), (2, 1));
            // How far the old head has moved on the new data
            let (x, _) = &second;
            let new = lwf.evaluate_task("a", &x.view()).expect("output");
            let old = lwf.teacher_models[0]
                .forward_task(&x.view(), "a")
                .expect("output");
            (new - old).mapv(f32::abs).sum()
        };
        // The start is random: compare means, not single networks.
        let mean = |weight: f32| (0..6).map(|_| change(weight)).sum::<f32>() / 6.0;
        let (with, without) = (mean(5.0), mean(0.0));
        assert!(with < 0.5 * without, "{with} {without}");
    }
}
