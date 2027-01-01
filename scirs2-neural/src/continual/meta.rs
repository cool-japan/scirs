//! Model-agnostic meta-learning

use super::elastic_weight_consolidation::as_matrix;
use super::stack::{self, Tensors};
use super::{AdaptationStep, MetaBatch, MetaLearningConfig, MetaTrainingResult, TaskAdaptation};
use crate::error::{NeuralError, Result};
use crate::models::sequential::Sequential;
use scirs2_core::ndarray::prelude::*;

/// Factor between the rates of two inner steps with `adaptive_lr`
const RATE_DECAY: f32 = 0.99;

/// Meta-learning of parameters that adapt to a new task in a few steps (MAML; Finn, Abbeel and
/// Levine, 2017)
///
/// For every task, `inner_steps` steps of gradient descent on the support set start at the meta
/// parameters `θ`; then gradient descent on the mean loss of the adapted parameters on the query
/// sets changes `θ`. With `second_order`, the gradient goes through the inner steps; the products
/// with second derivatives that this needs are central differences of gradients. Otherwise the
/// gradient at the adapted parameters is used (first-order MAML).
///
/// The model must be a classifier that ends with softmax.
pub struct MetaContinualLearner {
    /// Meta-model parameters
    meta_model: Sequential<f32>,
    /// Task-specific adaptations
    task_adaptations: Vec<TaskAdaptation>,
    /// Meta-learning configuration
    config: MetaLearningConfig,
    /// Rate of the inner steps
    inner_lr: f32,
    /// Rate of the steps of the meta parameters
    outer_lr: f32,
}

struct Adapted {
    /// Parameters before every step
    path: Vec<Tensors>,
    params: Tensors,
    steps: Vec<AdaptationStep>,
}

impl MetaContinualLearner {
    /// Create a new meta-continual learner
    pub fn new(
        meta_model: Sequential<f32>,
        config: MetaLearningConfig,
        inner_lr: f32,
        outer_lr: f32,
    ) -> Self {
        Self {
            meta_model,
            task_adaptations: Vec::new(),
            config,
            inner_lr,
            outer_lr,
        }
    }

    /// The model with the meta parameters
    pub fn model(&self) -> &Sequential<f32> {
        &self.meta_model
    }

    /// Adaptations of all meta-training steps so far
    pub fn task_adaptations(&self) -> &[TaskAdaptation] {
        &self.task_adaptations
    }

    /// Meta-train on a batch of tasks: one step of the meta parameters
    ///
    /// The losses in the result are those of the adapted parameters on the query sets, before
    /// the step. `adaptation_quality` says by how much the adaptation made them smaller, on
    /// average.
    ///
    /// # Errors
    ///
    /// For no tasks, lists of different length, empty sets, labels without a class, and models
    /// that cannot be trained.
    pub fn meta_train(&mut self, meta_batch: MetaBatch) -> Result<MetaTrainingResult> {
        let count = meta_batch.task_ids.len();
        if count == 0
            || meta_batch.support_sets.len() != count
            || meta_batch.query_sets.len() != count
        {
            return Err(NeuralError::InvalidArgument(format!(
                "{count} tasks with {} support sets and {} query sets",
                meta_batch.support_sets.len(),
                meta_batch.query_sets.len()
            )));
        }
        let meta = stack::parameters(self.meta_model.layers());
        let result = self.meta_gradient(&meta_batch, &meta);
        // The model always gets its own parameters back.
        stack::set_parameters(self.meta_model.layers_mut(), &meta)?;
        let (gradient, adaptations, task_losses, gain) = result?;

        let mut meta = meta;
        stack::add_scaled(&mut meta, -self.outer_lr / count as f32, &gradient);
        stack::set_parameters(self.meta_model.layers_mut(), &meta)?;
        self.task_adaptations.extend(adaptations);
        Ok(MetaTrainingResult {
            meta_loss: task_losses.iter().sum::<f32>() / count as f32,
            task_losses,
            adaptation_quality: gain / count as f32,
        })
    }

    /// Sum of the gradients of the query losses, the adaptations, the query losses and the sum
    /// of what the adaptation gained
    fn meta_gradient(
        &mut self,
        batch: &MetaBatch,
        meta: &Tensors,
    ) -> Result<(Tensors, Vec<TaskAdaptation>, Vec<f32>, f32)> {
        let mut sum: Tensors = meta.iter().map(|p| ArrayD::zeros(p.raw_dim())).collect();
        let mut adaptations = Vec::new();
        let mut losses = Vec::new();
        let mut gain = 0.0;
        for (i, &task_id) in batch.task_ids.iter().enumerate() {
            let (support, query) = (&batch.support_sets[i], &batch.query_sets[i]);
            let (before, _) = self.loss_and_gradient(meta, query)?;
            let adapted = self.adapt(meta, support)?;
            let (loss, mut gradient) = self.loss_and_gradient(&adapted.params, query)?;
            if self.config.second_order {
                // d(θ - r ∇L(θ))/dθ = 1 - r H, which is symmetric
                for (k, params) in adapted.path.iter().enumerate().rev() {
                    let product = self.hessian_product(params, support, &gradient)?;
                    stack::add_scaled(&mut gradient, -self.rate(k), &product);
                }
            }
            stack::add_scaled(&mut sum, 1.0, &gradient);
            losses.push(loss);
            gain += before - loss;
            adaptations.push(self.record(task_id, adapted));
        }
        Ok((sum, adaptations, losses, gain))
    }

    /// Rate of an inner step
    fn rate(&self, step: usize) -> f32 {
        if self.config.adaptive_lr {
            self.inner_lr * RATE_DECAY.powi(step as i32)
        } else {
            self.inner_lr
        }
    }

    fn record(&self, task_id: usize, adapted: Adapted) -> TaskAdaptation {
        TaskAdaptation {
            task_id,
            adapted_params: adapted.params.into_iter().map(as_matrix).collect(),
            adaptation_steps: adapted.steps,
            task_lr: self.rate(self.config.inner_steps.saturating_sub(1)),
        }
    }

    fn loss_and_gradient(
        &mut self,
        params: &Tensors,
        (data, labels): &(Array2<f32>, Array1<usize>),
    ) -> Result<(f32, Tensors)> {
        stack::check_labels(data.nrows(), &labels.view())?;
        stack::set_parameters(self.meta_model.layers_mut(), params)?;
        let layers = self.meta_model.layers();
        let trace = stack::forward(layers, data.clone().into_dyn())?;
        let (loss, grad) = stack::cross_entropy(&trace.output, &labels.view())?;
        Ok((loss, stack::backward(layers, &trace, grad)?.0))
    }

    /// Steps on the support set
    fn adapt(&mut self, meta: &Tensors, support: &(Array2<f32>, Array1<usize>)) -> Result<Adapted> {
        if support.0.nrows() > 0 {
            let sample = support.0.slice(s![..1, ..]).to_owned().into_dyn();
            stack::check_trainable(self.meta_model.layers(), sample)?;
        }
        let mut params = meta.clone();
        let mut path = Vec::with_capacity(self.config.inner_steps);
        let mut steps: Vec<AdaptationStep> = Vec::with_capacity(self.config.inner_steps);
        for step in 0..self.config.inner_steps {
            let (loss, gradient) = self.loss_and_gradient(&params, support)?;
            if let Some(last) = steps.last_mut() {
                last.loss_after = loss;
            }
            path.push(params.clone());
            stack::add_scaled(&mut params, -self.rate(step), &gradient);
            steps.push(AdaptationStep {
                step,
                loss_before: loss,
                loss_after: loss,
                gradient_norm: stack::dot(&gradient, &gradient).sqrt() as f32,
            });
        }
        let (loss, _) = self.loss_and_gradient(&params, support)?;
        if let Some(last) = steps.last_mut() {
            last.loss_after = loss;
        }
        Ok(Adapted {
            path,
            params,
            steps,
        })
    }

    /// Product of the second derivatives of the loss with a vector
    fn hessian_product(
        &mut self,
        params: &Tensors,
        set: &(Array2<f32>, Array1<usize>),
        vector: &Tensors,
    ) -> Result<Tensors> {
        let norm = stack::dot(vector, vector).sqrt() as f32;
        if norm == 0.0 {
            return Ok(vector.clone());
        }
        // Balances the error of the difference, of second order, and of single precision
        let h = 1e-2 / norm;
        let mut shifted = params.clone();
        stack::add_scaled(&mut shifted, h, vector);
        let (_, mut product) = self.loss_and_gradient(&shifted, set)?;
        stack::add_scaled(&mut shifted, -2.0 * h, vector);
        let (_, other) = self.loss_and_gradient(&shifted, set)?;
        stack::add_scaled(&mut product, -1.0, &other);
        for tensor in &mut product {
            *tensor /= 2.0 * h;
        }
        Ok(product)
    }

    /// Few-shot adaptation to a new task
    ///
    /// Uses the first `num_shots` samples. The meta parameters do not change; the result has the
    /// adapted ones, for [`predict_adapted`](Self::predict_adapted).
    ///
    /// # Errors
    ///
    /// For no samples, fewer samples than `num_shots`, labels without a class, and models that
    /// cannot be trained.
    pub fn few_shot_adapt(
        &mut self,
        task_data: &Array2<f32>,
        task_labels: &Array1<usize>,
        num_shots: usize,
    ) -> Result<TaskAdaptation> {
        stack::check_labels(task_data.nrows(), &task_labels.view())?;
        if num_shots == 0 || num_shots > task_data.nrows() {
            return Err(NeuralError::InvalidArgument(format!(
                "{num_shots} shots of {} samples",
                task_data.nrows()
            )));
        }
        let support = (
            task_data.slice(s![..num_shots, ..]).to_owned(),
            task_labels.slice(s![..num_shots]).to_owned(),
        );
        let meta = stack::parameters(self.meta_model.layers());
        let adapted = self.adapt(&meta, &support);
        stack::set_parameters(self.meta_model.layers_mut(), &meta)?;
        Ok(self.record(self.task_adaptations.len(), adapted?))
    }

    /// Output of the model with adapted parameters
    pub fn predict_adapted(
        &mut self,
        adaptation: &TaskAdaptation,
        data: &ArrayView2<f32>,
    ) -> Result<ArrayD<f32>> {
        let meta = stack::parameters(self.meta_model.layers());
        if meta.len() != adaptation.adapted_params.len() {
            return Err(NeuralError::ShapeMismatch(
                "The adaptation belongs to another model".to_string(),
            ));
        }
        let params = meta
            .iter()
            .zip(&adaptation.adapted_params)
            .map(|(p, a)| ArrayD::from_shape_vec(p.raw_dim(), a.iter().copied().collect()))
            .collect::<std::result::Result<Tensors, _>>()
            .map_err(|e| NeuralError::ShapeMismatch(e.to_string()))?;
        stack::set_parameters(self.meta_model.layers_mut(), &params)?;
        let output = stack::forward(self.meta_model.layers(), data.to_owned().into_dyn());
        stack::set_parameters(self.meta_model.layers_mut(), &meta)?;
        Ok(output?.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two classes on both sides of a line through zero in the given direction
    fn set(angle: f32, n: usize, offset: f32) -> (Array2<f32>, Array1<usize>) {
        let x = Array2::from_shape_fn((n, 2), |(i, j)| {
            let t = i as f32 * 2.4 + offset;
            if j == 0 {
                t.cos()
            } else {
                t.sin()
            }
        });
        let y = x
            .outer_iter()
            .map(|r| usize::from(r[0] * angle.cos() + r[1] * angle.sin() > 0.0))
            .collect();
        (x, y)
    }

    fn batch() -> MetaBatch {
        let angles = [0.0f32, 0.4, 0.8];
        MetaBatch {
            support_sets: angles.iter().map(|&a| set(a, 8, 0.1)).collect(),
            query_sets: angles.iter().map(|&a| set(a, 12, 0.9)).collect(),
            task_ids: vec![0, 1, 2],
        }
    }

    fn learner(second_order: bool) -> MetaContinualLearner {
        let config = MetaLearningConfig {
            inner_steps: 3,
            second_order,
            ..Default::default()
        };
        let model = Sequential::from_layers(stack::tests::classifier(&[2, 3, 2], 2));
        MetaContinualLearner::new(model, config, 0.5, 0.5)
    }

    #[test]
    fn the_meta_gradient_is_the_derivative_of_the_query_loss() {
        let mut learner = learner(true);
        let meta = stack::parameters(learner.meta_model.layers());
        let batch = batch();
        let (gradient, _, _, _) = learner.meta_gradient(&batch, &meta).expect("gradient");
        let mut largest = 0.0f32;
        for (k, tensor) in meta.iter().enumerate() {
            for index in 0..tensor.len() {
                let mut loss = |h: f32| {
                    let mut p = meta.clone();
                    if let Some(v) = p[k].iter_mut().nth(index) {
                        *v += h;
                    }
                    let (_, _, losses, _) = learner.meta_gradient(&batch, &p).expect("loss");
                    losses.iter().sum::<f32>()
                };
                let numeric = (loss(1e-2) - loss(-1e-2)) / 2e-2;
                let exact = *gradient[k].iter().nth(index).expect("entry");
                largest = largest.max(exact.abs());
                assert!((numeric - exact).abs() < 3e-3, "{numeric} {exact}");
            }
        }
        assert!(largest > 0.05);
    }

    #[test]
    fn meta_training_makes_adaptation_better() {
        for second_order in [true, false] {
            let mut learner = learner(second_order);
            let first = learner.meta_train(batch()).expect("trained");
            let mut last = first.meta_loss;
            for _ in 0..60 {
                last = learner.meta_train(batch()).expect("trained").meta_loss;
            }
            assert!(last < 0.6 * first.meta_loss, "{last} {}", first.meta_loss);
            assert!(first.adaptation_quality > 0.0);
            let record = &learner.task_adaptations()[0];
            assert_eq!(record.adaptation_steps.len(), 3);
            assert!(record
                .adaptation_steps
                .iter()
                .all(|s| s.loss_after < s.loss_before));

            let (x, y) = set(0.6, 20, 0.3);
            let before = stack::parameters(learner.model().layers());
            let adaptation = learner.few_shot_adapt(&x, &y, 10).expect("adapted");
            assert_eq!(before, stack::parameters(learner.model().layers()));
            let output = learner
                .predict_adapted(&adaptation, &x.view())
                .expect("output");
            assert!(stack::accuracy(&output, &y.view()).expect("accuracy") >= 0.85);
            assert!(learner.few_shot_adapt(&x, &y, 21).is_err());
        }
    }
}
