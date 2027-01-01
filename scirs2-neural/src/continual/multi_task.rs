//! Training on several tasks at the same time

use super::stack::{self, Stepper, Tensors};
use super::{MultiTaskConfig, MultiTaskTrainingResult, SharedBackbone, TaskSpecificHead, TaskType};
use crate::error::{NeuralError, Result};
use scirs2_core::ndarray::prelude::*;
use scirs2_core::ndarray::ArrayView1;
use scirs2_core::random::rngs::StdRng;
use std::collections::HashMap;

const LEARNING_RATE: f32 = 1e-3;
/// Classes of every task if nothing else is said
const DEFAULT_CLASSES: usize = 10;
/// Temperature of dynamic weight averaging, the value of the paper
const AVERAGING_TEMPERATURE: f32 = 2.0;

/// Multi-task learner: classifiers with common first layers
///
/// Every step takes a mini-batch of each task and minimizes the weighted sum of the losses
/// `-log p(label)` with Adam. The weights are, in this order of preference,
///
/// - the `task_weights` of the configuration,
/// - `exp(-s)` with learned `s`, where the loss gets the additional term `s/2` (uncertainty
///   weighting; Kendall, Gal and Cipolla, 2018),
/// - by the change of the losses in the last two epochs (dynamic weight averaging; Liu, Johns
///   and Davison, 2019),
/// - 1.
///
/// With `gradient_normalization`, the gradients of the tasks for the common layers are scaled to
/// their mean length, so that no task dominates there.
pub struct MultiTaskLearner {
    config: MultiTaskConfig,
    shared_backbone: SharedBackbone,
    task_heads: HashMap<String, TaskSpecificHead>,
    /// Logarithms `s` of the variances for the uncertainty weighting, in the order of the names
    log_variances: Array1<f32>,
    /// Mean losses of the last two epochs, the latest first
    last_losses: Option<(Vec<f32>, Vec<f32>)>,
    rng: StdRng,
}

impl MultiTaskLearner {
    /// Create a new multi-task learner with ten classes for every task
    pub fn new(config: MultiTaskConfig, input_dim: usize) -> Result<Self> {
        Self::with_classes(config, input_dim, &HashMap::new())
    }

    /// Create a new multi-task learner
    ///
    /// Tasks that are missing in `num_classes` have ten classes.
    pub fn with_classes(
        config: MultiTaskConfig,
        input_dim: usize,
        num_classes: &HashMap<String, usize>,
    ) -> Result<Self> {
        if let Some(weights) = &config.task_weights {
            if weights.len() != config.task_names.len() {
                return Err(NeuralError::InvalidArgument(format!(
                    "{} task weights for {} tasks",
                    weights.len(),
                    config.task_names.len()
                )));
            }
        }
        let shared_backbone = SharedBackbone::new(input_dim, &config.shared_layers)?;
        let mut task_heads = HashMap::new();
        for task_name in &config.task_names {
            let task_layers = config
                .task_specific_layers
                .get(task_name)
                .cloned()
                .unwrap_or_else(|| vec![128, 64]);
            let num_classes = *num_classes.get(task_name).unwrap_or(&DEFAULT_CLASSES);
            let head = TaskSpecificHead::new(
                task_name.clone(),
                shared_backbone.output_dim(),
                &task_layers,
                num_classes,
                TaskType::Classification { num_classes },
            )?;
            if task_heads.insert(task_name.clone(), head).is_some() {
                return Err(NeuralError::InvalidArgument(format!(
                    "Two tasks have the name {task_name}"
                )));
            }
        }
        Ok(Self {
            log_variances: Array1::zeros(config.task_names.len()),
            config,
            shared_backbone,
            task_heads,
            last_losses: None,
            rng: stack::seeded(0),
        })
    }

    /// Train on multiple tasks
    ///
    /// The result has the mean loss of every epoch and the accuracy on the given data after
    /// the training.
    ///
    /// # Errors
    ///
    /// For no epochs, no tasks, names without a task, data and labels of different length, and
    /// labels without a class.
    pub fn train(
        &mut self,
        task_data: &HashMap<String, (ArrayView2<f32>, ArrayView1<usize>)>,
        epochs: usize,
    ) -> Result<MultiTaskTrainingResult> {
        if epochs == 0 || task_data.is_empty() {
            return Err(NeuralError::InvalidArgument(
                "Training needs at least one epoch and one task".to_string(),
            ));
        }
        for (name, (data, labels)) in task_data {
            self.head(name)?;
            stack::check_labels(data.nrows(), labels)?;
        }
        // Indices of the trained tasks in the order of the configuration
        let names = self.config.task_names.clone();
        let tasks: Vec<usize> = (0..names.len())
            .filter(|&t| task_data.contains_key(&names[t]))
            .collect();

        let mut params = self.parameters(&names, &tasks);
        let mut stepper = Stepper::adam(LEARNING_RATE, &params);
        let mut task_losses: HashMap<String, Vec<f32>> = HashMap::new();
        for _epoch in 0..epochs {
            let weights = self.weights();
            let mut plans = Vec::with_capacity(tasks.len());
            for &t in &tasks {
                plans.push(stack::batches(
                    task_data[&names[t]].0.nrows(),
                    &mut self.rng,
                ));
            }
            let steps = plans.iter().map(Vec::len).max().unwrap_or(0);
            let mut sums = vec![(0.0f32, 0usize); tasks.len()];
            for step in 0..steps {
                let mut common: Vec<Tensors> = Vec::new();
                let mut gradients: Tensors = Vec::new();
                let mut variance_gradient = Array1::<f32>::zeros(names.len());
                for (k, &t) in tasks.iter().enumerate() {
                    let batch = &plans[k][step % plans[k].len()];
                    let (data, labels) = &task_data[&names[t]];
                    let (loss, backbone, head) = self.task_gradients(
                        &names[t],
                        data.select(Axis(0), batch),
                        &labels.select(Axis(0), batch).view(),
                    )?;
                    sums[k].0 += loss * batch.len() as f32;
                    sums[k].1 += batch.len();
                    let weight = if self.learns_weights() {
                        let weight = (-self.log_variances[t]).exp();
                        variance_gradient[t] = 0.5 - weight * loss;
                        weight
                    } else {
                        weights[t]
                    };
                    common.push(backbone.into_iter().map(|g| g * weight).collect());
                    gradients.extend(head.into_iter().map(|g| g * weight));
                }
                if self.config.gradient_normalization {
                    normalize(&mut common);
                }
                let mut shared = common.swap_remove(0);
                for other in &common {
                    stack::add_scaled(&mut shared, 1.0, other);
                }
                shared.extend(gradients);
                shared.push(variance_gradient.into_dyn());
                stepper.step(&mut params, &shared);
                self.set_parameters(&names, &tasks, &params)?;
            }
            let losses: Vec<f32> = sums.iter().map(|(sum, n)| sum / *n as f32).collect();
            let mut all = vec![f32::NAN; names.len()];
            for (&t, &loss) in tasks.iter().zip(&losses) {
                task_losses.entry(names[t].clone()).or_default().push(loss);
                all[t] = loss;
            }
            let before = self.last_losses.take().map(|(latest, _)| latest);
            self.last_losses = Some((all.clone(), before.unwrap_or(all)));
        }

        let mut task_accuracies = HashMap::new();
        for (task_name, (data, labels)) in task_data {
            let accuracy = self.evaluate_task(task_name, data, labels)?;
            task_accuracies.insert(task_name.clone(), accuracy);
        }
        Ok(MultiTaskTrainingResult {
            task_losses,
            task_accuracies,
            task_weights: names.into_iter().zip(self.weights()).collect(),
        })
    }

    /// Probabilities `[samples, classes]` of a task
    pub fn predict(&self, task_name: &str, data: &ArrayView2<f32>) -> Result<Array2<f32>> {
        let features = self.shared_backbone.forward(data)?;
        self.head(task_name)?.forward(&features.view())
    }

    fn head(&self, task_name: &str) -> Result<&TaskSpecificHead> {
        self.task_heads
            .get(task_name)
            .ok_or_else(|| NeuralError::InvalidArgument(format!("Task {task_name} not found")))
    }

    fn learns_weights(&self) -> bool {
        self.config.uncertainty_weighting && self.config.task_weights.is_none()
    }

    /// Loss of a batch and the gradients of the common layers and of the head
    fn task_gradients(
        &self,
        task_name: &str,
        data: Array2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<(f32, Tensors, Tensors)> {
        let head = self.head(task_name)?.layers();
        let common = stack::forward(self.shared_backbone.layers(), data.into_dyn())?;
        let trace = stack::forward(head, common.output.clone())?;
        let (loss, grad) = stack::cross_entropy(&trace.output, labels)?;
        let (head_gradients, grad) = stack::backward(head, &trace, grad)?;
        let (gradients, _) = stack::backward(self.shared_backbone.layers(), &common, grad)?;
        Ok((loss, gradients, head_gradients))
    }

    /// Common layers, the heads of the tasks and the logarithms of the variances
    fn parameters(&self, names: &[String], tasks: &[usize]) -> Tensors {
        let mut params = self.shared_backbone.parameters();
        for &t in tasks {
            if let Some(head) = self.task_heads.get(&names[t]) {
                params.extend(head.parameters());
            }
        }
        params.push(self.log_variances.clone().into_dyn());
        params
    }

    fn set_parameters(
        &mut self,
        names: &[String],
        tasks: &[usize],
        params: &[ArrayD<f32>],
    ) -> Result<()> {
        let (own, mut rest) = params.split_at(self.shared_backbone.parameters().len());
        stack::set_parameters(self.shared_backbone.layers_mut(), own)?;
        for &t in tasks {
            if let Some(head) = self.task_heads.get_mut(&names[t]) {
                let (own, others) = rest.split_at(head.parameters().len());
                stack::set_parameters(head.layers_mut(), own)?;
                rest = others;
            }
        }
        if let Some(variances) = rest.first() {
            self.log_variances = variances.iter().copied().collect();
        }
        Ok(())
    }

    /// Weights of all tasks in the order of the configuration
    fn weights(&self) -> Vec<f32> {
        let count = self.config.task_names.len();
        if let Some(weights) = &self.config.task_weights {
            return weights.clone();
        }
        if self.config.uncertainty_weighting {
            return self.log_variances.iter().map(|s| (-s).exp()).collect();
        }
        match &self.last_losses {
            Some((latest, before)) if self.config.dynamic_weight_averaging => {
                let speed: Vec<f32> = latest
                    .iter()
                    .zip(before)
                    .map(|(new, old)| {
                        let ratio = new / old;
                        let ratio = if ratio.is_finite() { ratio } else { 1.0 };
                        (ratio / AVERAGING_TEMPERATURE).exp()
                    })
                    .collect();
                let sum: f32 = speed.iter().sum();
                speed.iter().map(|s| s * count as f32 / sum).collect()
            }
            _ => vec![1.0; count],
        }
    }

    /// Evaluate a specific task
    fn evaluate_task(
        &self,
        task_name: &str,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<f32> {
        stack::accuracy(&self.predict(task_name, data)?.into_dyn(), labels)
    }
}

/// Scale all gradients to their mean length
fn normalize(gradients: &mut [Tensors]) {
    let norms: Vec<f64> = gradients.iter().map(|g| stack::dot(g, g).sqrt()).collect();
    let mean = norms.iter().sum::<f64>() / norms.len() as f64;
    for (gradient, norm) in gradients.iter_mut().zip(norms) {
        if norm > 0.0 {
            for tensor in gradient {
                *tensor *= (mean / norm) as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> (Array2<f32>, Array1<usize>, Array1<usize>) {
        let x = Array2::from_shape_fn((90, 2), |(i, j)| {
            let t = i as f32 * 0.7;
            if j == 0 {
                t.sin()
            } else {
                (1.7 * t).cos()
            }
        });
        let first = x.outer_iter().map(|r| usize::from(r[0] > 0.0)).collect();
        let second = x
            .outer_iter()
            .map(|r| usize::from(r[0] + r[1] > 0.3) + usize::from(r[0] + r[1] > -0.5))
            .collect();
        (x, first, second)
    }

    fn config() -> MultiTaskConfig {
        MultiTaskConfig {
            shared_layers: vec![32],
            task_specific_layers: HashMap::from([
                ("task1".to_string(), vec![16]),
                ("task2".to_string(), vec![16]),
            ]),
            ..Default::default()
        }
    }

    #[test]
    fn all_weightings_learn_all_tasks() {
        let (x, first, second) = data();
        let tasks = HashMap::from([
            ("task1".to_string(), (x.view(), first.view())),
            ("task2".to_string(), (x.view(), second.view())),
        ]);
        let classes = HashMap::from([("task1".to_string(), 2), ("task2".to_string(), 3)]);
        let variants = [
            config(),
            MultiTaskConfig {
                uncertainty_weighting: true,
                ..config()
            },
            MultiTaskConfig {
                dynamic_weight_averaging: true,
                gradient_normalization: false,
                ..config()
            },
            MultiTaskConfig {
                task_weights: Some(vec![1.0, 2.0]),
                ..config()
            },
        ];
        for (k, config) in variants.into_iter().enumerate() {
            let mut learner = MultiTaskLearner::with_classes(config, 2, &classes).expect("learner");
            let result = learner.train(&tasks, 150).expect("trained");
            for (name, losses) in &result.task_losses {
                assert_eq!(losses.len(), 150);
                assert!(losses[149] < 0.5 * losses[0], "{k} {name} {losses:?}");
                assert!(result.task_accuracies[name] > 0.85, "{k} {result:?}");
            }
            let weights = (result.task_weights["task1"], result.task_weights["task2"]);
            match k {
                0 => assert_eq!(weights, (1.0, 1.0)),
                // The optimal weight is 1 / (2 loss), which is larger than one here.
                1 => assert!(weights.0 > 1.05 && weights.1 > 1.0, "{weights:?}"),
                2 => assert!((weights.0 + weights.1 - 2.0).abs() < 1e-5),
                _ => assert_eq!(weights, (1.0, 2.0)),
            }
        }
    }

    #[test]
    fn a_task_alone_leaves_the_other_head() {
        let (x, first, _) = data();
        let mut learner = MultiTaskLearner::new(config(), 2).expect("learner");
        let before = learner.task_heads["task2"].parameters();
        let tasks = HashMap::from([("task1".to_string(), (x.view(), first.view()))]);
        learner.train(&tasks, 2).expect("trained");
        assert_eq!(before, learner.task_heads["task2"].parameters());

        let tasks = HashMap::from([("unknown".to_string(), (x.view(), first.view()))]);
        assert!(learner.train(&tasks, 2).is_err());
        let wrong = Array1::from_elem(x.nrows(), 10);
        let tasks = HashMap::from([("task1".to_string(), (x.view(), wrong.view()))]);
        assert!(learner.train(&tasks, 2).is_err());
    }

    #[test]
    fn normalized_gradients_have_the_mean_length() {
        let mut gradients = vec![
            vec![array![3.0f32, 4.0].into_dyn()],
            vec![array![0.0f32, 1.0].into_dyn()],
        ];
        normalize(&mut gradients);
        assert!((gradients[0][0][[0]] - 1.8).abs() < 1e-6);
        assert!((gradients[1][0][[1]] - 3.0).abs() < 1e-6);
    }
}
