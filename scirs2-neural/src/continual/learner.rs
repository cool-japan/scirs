//! Training on one task after the other

use super::elastic_weight_consolidation::{EWCConfig, EWC};
use super::stack::{self, Stepper, Tensors};
use super::{ContinualConfig, ContinualStrategy, TaskTrainingResult};
use crate::error::{NeuralError, Result};
use crate::models::sequential::Sequential;
use scirs2_core::ndarray::prelude::*;
use scirs2_core::ndarray::{concatenate, ArrayView1};
use scirs2_core::random::rngs::StdRng;
use scirs2_core::random::seq::SliceRandom;
use std::collections::BTreeMap;

/// Rate of Adam, which trains all strategies without gradient projection
const ADAM_RATE: f32 = 1e-3;
/// Rate of gradient descent, which trains GEM and A-GEM: a step of Adam could again have the
/// component that the projection removed
const DESCENT_RATE: f32 = 1e-2;
/// Samples of the memory for the gradients of GEM and A-GEM
const REFERENCE_SAMPLES: usize = 256;

/// Continual learning framework
///
/// The model is a classifier that ends with softmax. Every strategy trains it with mini-batches
/// of 32 samples to small `-log p(label)`, and adds its own protection of the earlier tasks:
///
/// - [`EWC`](ContinualStrategy::EWC): the quadratic penalty of Kirkpatrick et al. (2017)
/// - [`Replay`](ContinualStrategy::Replay): as many stored samples of earlier tasks join every
///   mini-batch
/// - [`GEM`](ContinualStrategy::GEM): the step is projected so that the loss on the memory of
///   no earlier task grows to first order (Lopez-Paz and Ranzato, 2017)
/// - [`AGEM`](ContinualStrategy::AGEM): the same for the mean loss on all earlier tasks
///   (Chaudhry et al., 2019)
/// - [`LWF`](ContinualStrategy::LWF): the model before the task is the teacher of the model on
///   the samples of the new task (Li and Hoiem, 2017)
///
/// The other strategies need a model that grows or a generator, which a single
/// [`Sequential`] is not, and [`new`](Self::new) refuses them.
pub struct ContinualLearner {
    config: ContinualConfig,
    base_model: Sequential<f32>,
    memory_bank: MemoryBank,
    ewc: EWC,
    /// Best accuracy on the stored samples of every task so far
    best_accuracies: BTreeMap<usize, f32>,
    current_task: usize,
    rng: StdRng,
}

impl ContinualLearner {
    /// Create a new continual learner
    ///
    /// # Errors
    ///
    /// For the strategies `Progressive`, `PackNet`, `GenerativeReplay` and
    /// `DynamicArchitecture`, and for `enable_meta_learning`.
    pub fn new(config: ContinualConfig, base_model: Sequential<f32>) -> Result<Self> {
        let other_type = match config.strategy {
            ContinualStrategy::EWC
            | ContinualStrategy::Replay
            | ContinualStrategy::GEM
            | ContinualStrategy::AGEM
            | ContinualStrategy::LWF => None,
            ContinualStrategy::Progressive => Some("use ProgressiveNeuralNetwork"),
            ContinualStrategy::PackNet => Some("use PackNet"),
            ContinualStrategy::GenerativeReplay => Some("there is no generator of samples"),
            ContinualStrategy::DynamicArchitecture => Some("the model cannot grow"),
        };
        if let Some(reason) = other_type {
            return Err(NeuralError::NotImplementedError(format!(
                "ContinualLearner has no strategy {:?}: {reason}",
                config.strategy
            )));
        }
        if config.enable_meta_learning {
            return Err(NeuralError::NotImplementedError(
                "ContinualLearner does no meta-learning: use MetaContinualLearner".to_string(),
            ));
        }
        let ewc = EWC::new(EWCConfig {
            lambda: config.regularization_strength,
            ..Default::default()
        });
        Ok(Self {
            memory_bank: MemoryBank::new(config.memory_size),
            config,
            base_model,
            ewc,
            best_accuracies: BTreeMap::new(),
            current_task: 0,
            rng: stack::seeded(0),
        })
    }

    /// The model in its present state
    pub fn model(&self) -> &Sequential<f32> {
        &self.base_model
    }

    /// Train on a new task
    ///
    /// The result has the mean loss of the last epoch, including the penalty of the strategy,
    /// the best accuracy on the validation data after any epoch, and the forgetting measure of
    /// Chaudhry et al. (2018): how much the accuracy on the stored samples of the earlier tasks
    /// is below its best value so far, on average.
    ///
    /// # Errors
    ///
    /// For no epochs, no data, data and labels of different length, labels without a class, a
    /// model whose outputs are no probabilities or whose layers do not report their parameters
    /// and gradients, and a task without a rate in `task_learning_rates`.
    pub fn train_task(
        &mut self,
        task_id: usize,
        train_data: &ArrayView2<f32>,
        train_labels: &ArrayView1<usize>,
        val_data: &ArrayView2<f32>,
        val_labels: &ArrayView1<usize>,
        epochs: usize,
    ) -> Result<TaskTrainingResult> {
        if epochs == 0 {
            return Err(NeuralError::InvalidArgument(
                "Training needs at least one epoch".to_string(),
            ));
        }
        stack::check_labels(train_data.nrows(), train_labels)?;
        stack::check_labels(val_data.nrows(), val_labels)?;
        let sample = train_data.slice(s![..1, ..]).to_owned().into_dyn();
        stack::check_trainable(self.base_model.layers(), sample)?;
        let rate = match &self.config.task_learning_rates {
            None => None,
            Some(rates) => Some(*rates.get(task_id).ok_or_else(|| {
                NeuralError::InvalidArgument(format!(
                    "Task {task_id} has no entry in task_learning_rates"
                ))
            })?),
        };

        self.current_task = task_id;
        let mut stepper = match self.config.strategy {
            ContinualStrategy::GEM | ContinualStrategy::AGEM => {
                Stepper::descent(rate.unwrap_or(DESCENT_RATE))
            }
            _ => Stepper::adam(
                rate.unwrap_or(ADAM_RATE),
                &stack::parameters(self.base_model.layers()),
            ),
        };
        let teacher = if self.config.strategy == ContinualStrategy::LWF && self.has_past() {
            let output =
                stack::forward(self.base_model.layers(), train_data.to_owned().into_dyn())?.output;
            Some(stack::probabilities(&output)?.to_owned())
        } else {
            None
        };

        let mut final_loss = 0.0;
        let mut best_accuracy: f32 = 0.0;
        for _epoch in 0..epochs {
            self.set_training(true);
            let loss = self.train_epoch(train_data, train_labels, teacher.as_ref(), &mut stepper);
            self.set_training(false);
            final_loss = loss?;
            best_accuracy = best_accuracy.max(self.evaluate(val_data, val_labels)?);
        }

        if self.config.strategy == ContinualStrategy::EWC {
            self.ewc
                .update_fisher_information(&self.base_model, train_data, train_labels)?;
        }
        let forgetting_measure = self.measure_forgetting()?;
        self.memory_bank
            .add_task_data(task_id, train_data, train_labels)?;
        self.remember_accuracy(task_id)?;
        Ok(TaskTrainingResult {
            task_id,
            final_loss,
            best_accuracy,
            forgetting_measure,
        })
    }

    fn set_training(&mut self, training: bool) {
        for layer in self.base_model.layers_mut() {
            layer.set_training(training);
        }
    }

    /// Whether there are samples of other tasks
    fn has_past(&self) -> bool {
        self.memory_bank.others(self.current_task).next().is_some()
    }

    /// One pass over the samples in random order; the result is the mean loss
    fn train_epoch(
        &mut self,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
        teacher: Option<&Array2<f32>>,
        stepper: &mut Stepper,
    ) -> Result<f32> {
        let mut total = 0.0;
        for batch in stack::batches(data.nrows(), &mut self.rng) {
            let mut x = data.select(Axis(0), &batch);
            let mut y = labels.select(Axis(0), &batch);
            if self.config.strategy == ContinualStrategy::Replay {
                if let Some((old_x, old_y)) =
                    self.memory_bank
                        .sample(self.current_task, batch.len(), &mut self.rng)?
                {
                    x = concatenate![Axis(0), x, old_x];
                    y = concatenate![Axis(0), y, old_y];
                }
            }
            let trace = stack::forward(self.base_model.layers(), x.into_dyn())?;
            let (mut loss, mut grad_output) = stack::cross_entropy(&trace.output, &y.view())?;
            if let Some(teacher) = teacher {
                let weight = self.config.regularization_strength;
                let (term, grad) = stack::distillation(
                    &trace.output,
                    &teacher.select(Axis(0), &batch).view(),
                    self.config.distillation_temperature,
                )?;
                loss += weight * term;
                grad_output.scaled_add(weight, &grad);
            }
            let (mut gradients, _) =
                stack::backward(self.base_model.layers(), &trace, grad_output)?;
            let mut params = stack::parameters(self.base_model.layers());
            match self.config.strategy {
                ContinualStrategy::EWC => {
                    let current = EWC::model_parameters(&self.base_model);
                    loss += self.ewc.compute_loss(&current)?;
                    for (g, penalty) in gradients
                        .iter_mut()
                        .zip(self.ewc.compute_gradient(&current)?)
                    {
                        for (g, p) in g.iter_mut().zip(penalty) {
                            *g += p;
                        }
                    }
                }
                ContinualStrategy::GEM => {
                    let references = self.reference_gradients()?;
                    project(&mut gradients, &references);
                }
                ContinualStrategy::AGEM => {
                    let sample = self.memory_bank.sample(
                        self.current_task,
                        REFERENCE_SAMPLES,
                        &mut self.rng,
                    )?;
                    if let Some((x, y)) = sample {
                        let reference = self.gradients(x, &y.view())?;
                        project(&mut gradients, &[reference]);
                    }
                }
                _ => {}
            }
            stepper.step(&mut params, &gradients);
            stack::set_parameters(self.base_model.layers_mut(), &params)?;
            total += loss * batch.len() as f32;
        }
        Ok(total / data.nrows() as f32)
    }

    fn gradients(&self, x: Array2<f32>, y: &ArrayView1<usize>) -> Result<Tensors> {
        let layers = self.base_model.layers();
        let trace = stack::forward(layers, x.into_dyn())?;
        let (_, grad) = stack::cross_entropy(&trace.output, y)?;
        Ok(stack::backward(layers, &trace, grad)?.0)
    }

    /// Gradients of the losses on the stored samples of every earlier task
    fn reference_gradients(&mut self) -> Result<Vec<Tensors>> {
        let tasks: Vec<usize> = self.memory_bank.others(self.current_task).collect();
        let mut references = Vec::with_capacity(tasks.len());
        for task in tasks {
            let chosen = self
                .memory_bank
                .of_task(task, REFERENCE_SAMPLES, &mut self.rng);
            if let Some((x, y)) = chosen {
                references.push(self.gradients(x, &y.view())?);
            }
        }
        Ok(references)
    }

    /// Accuracy on the given data
    fn evaluate(&self, data: &ArrayView2<f32>, labels: &ArrayView1<usize>) -> Result<f32> {
        let output = stack::forward(self.base_model.layers(), data.to_owned().into_dyn())?.output;
        stack::accuracy(&output, labels)
    }

    fn remember_accuracy(&mut self, task: usize) -> Result<f32> {
        let Some(memory) = self.memory_bank.task_memories.get(&task) else {
            return Ok(0.0);
        };
        let accuracy = self.evaluate(&memory.data.view(), &memory.labels.view())?;
        let best = self.best_accuracies.entry(task).or_insert(accuracy);
        let lost = *best - accuracy;
        *best = best.max(accuracy);
        Ok(lost)
    }

    /// Measure forgetting on previous tasks
    fn measure_forgetting(&mut self) -> Result<f32> {
        let tasks: Vec<usize> = self.memory_bank.others(self.current_task).collect();
        let mut sum = 0.0;
        for &task in &tasks {
            sum += self.remember_accuracy(task)?;
        }
        Ok(sum / tasks.len().max(1) as f32)
    }

    /// Get performance on all tasks
    pub fn evaluate_all_tasks(
        &self,
        task_data: &[(Array2<f32>, Array1<usize>)],
    ) -> Result<Vec<f32>> {
        task_data
            .iter()
            .map(|(data, labels)| self.evaluate(&data.view(), &labels.view()))
            .collect()
    }
}

/// The closest gradient that has no negative product with any of the references
///
/// The closest one is `g + Σ v_k r_k` with the `v ≥ 0` that minimize
/// `½ |g + Σ v_k r_k|²` (equation 11 of Lopez-Paz and Ranzato). Each `v_k` in turn has a
/// closed form, and repeating this converges, as the problem is convex.
fn project(gradient: &mut Tensors, references: &[Tensors]) {
    let products: Vec<Vec<f64>> = references
        .iter()
        .map(|a| references.iter().map(|b| stack::dot(a, b)).collect())
        .collect();
    let own: Vec<f64> = references.iter().map(|r| stack::dot(r, gradient)).collect();
    if own.iter().all(|&p| p >= 0.0) {
        return;
    }
    let mut v = vec![0.0f64; references.len()];
    for _ in 0..1000 {
        let mut change = 0.0f64;
        for k in 0..v.len() {
            if products[k][k] > 0.0 {
                let slope: f64 =
                    own[k] + products[k].iter().zip(&v).map(|(p, v)| p * v).sum::<f64>();
                let new = (v[k] - slope / products[k][k]).max(0.0);
                change = change.max((new - v[k]).abs() / (1.0 + new));
                v[k] = new;
            }
        }
        if change < 1e-9 {
            break;
        }
    }
    for (v, reference) in v.iter().zip(references) {
        stack::add_scaled(gradient, *v as f32, reference);
    }
}

/// Memory bank for storing task data
///
/// All tasks have the same share of the capacity.
pub(super) struct MemoryBank {
    capacity: usize,
    pub(super) task_memories: BTreeMap<usize, TaskMemory>,
}

pub(super) struct TaskMemory {
    pub(super) data: Array2<f32>,
    pub(super) labels: Array1<usize>,
}

impl TaskMemory {
    fn select(&self, rows: &[usize]) -> (Array2<f32>, Array1<usize>) {
        (
            self.data.select(Axis(0), rows),
            self.labels.select(Axis(0), rows),
        )
    }

    /// At most `count` samples at regular distances, as sorted data would otherwise lose classes
    fn thin(&mut self, count: usize) {
        let total = self.labels.len();
        if total > count {
            let rows: Vec<usize> = (0..count).map(|i| i * total / count).collect();
            (self.data, self.labels) = self.select(&rows);
        }
    }
}

impl MemoryBank {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            task_memories: BTreeMap::new(),
        }
    }

    pub(super) fn add_task_data(
        &mut self,
        task_id: usize,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<()> {
        stack::check_labels(data.nrows(), labels)?;
        self.task_memories.insert(
            task_id,
            TaskMemory {
                data: data.to_owned(),
                labels: labels.to_owned(),
            },
        );
        let share = self.capacity / self.task_memories.len();
        for memory in self.task_memories.values_mut() {
            memory.thin(share);
        }
        Ok(())
    }

    /// Tasks other than the given one with stored samples
    fn others(&self, current: usize) -> impl Iterator<Item = usize> + '_ {
        self.task_memories
            .iter()
            .filter(move |(&id, memory)| id != current && !memory.labels.is_empty())
            .map(|(&id, _)| id)
    }

    fn of_task(
        &self,
        task: usize,
        count: usize,
        rng: &mut StdRng,
    ) -> Option<(Array2<f32>, Array1<usize>)> {
        let memory = self.task_memories.get(&task)?;
        let mut rows: Vec<usize> = (0..memory.labels.len()).collect();
        rows.shuffle(rng);
        rows.truncate(count);
        Some(memory.select(&rows))
    }

    /// Random samples of all tasks but the current one
    pub(super) fn sample(
        &self,
        current: usize,
        count: usize,
        rng: &mut StdRng,
    ) -> Result<Option<(Array2<f32>, Array1<usize>)>> {
        let mut all: Vec<(usize, usize)> = self
            .others(current)
            .flat_map(|task| {
                let stored = self.task_memories[&task].labels.len();
                (0..stored).map(move |row| (task, row))
            })
            .collect();
        all.shuffle(rng);
        all.truncate(count);
        let Some(&(task, _)) = all.first() else {
            return Ok(None);
        };
        let mut data = Array2::zeros((all.len(), self.task_memories[&task].data.ncols()));
        let mut labels = Array1::zeros(all.len());
        for (i, (task, row)) in all.iter().enumerate() {
            let memory = &self.task_memories[task];
            if memory.data.ncols() != data.ncols() {
                return Err(NeuralError::ShapeMismatch(
                    "The tasks have different numbers of features".to_string(),
                ));
            }
            data.row_mut(i).assign(&memory.data.row(*row));
            labels[i] = memory.labels[*row];
        }
        Ok(Some((data, labels)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::random::{Distribution, Normal};

    /// Four clusters in the plane: task 0 is left/right of the lower half plane, task 1 the
    /// other way round in the upper half plane, so a network needs both inputs for both tasks
    fn task(id: usize) -> (Array2<f32>, Array1<usize>) {
        let mut rng = stack::seeded(7 + id as u64);
        let noise = Normal::new(0.0f32, 0.3).expect("normal");
        let n = 120;
        let labels = Array1::from_shape_fn(n, |i| i % 2);
        let data = Array2::from_shape_fn((n, 2), |(i, j)| {
            let center = match (id, j) {
                (_, 1) => id as f32 * 3.0 - 1.5,
                (0, _) => labels[i] as f32 * 2.0 - 1.0,
                _ => 1.0 - labels[i] as f32 * 2.0,
            };
            center + noise.sample(&mut rng)
        });
        (data, labels)
    }

    fn run(
        strategy: ContinualStrategy,
        strength: f32,
        rate: f32,
    ) -> (Vec<f32>, Vec<TaskTrainingResult>) {
        let model = Sequential::from_layers(stack::tests::classifier(&[2, 16, 2], 5));
        let config = ContinualConfig {
            strategy,
            regularization_strength: strength,
            task_learning_rates: Some(vec![rate; 2]),
            ..Default::default()
        };
        let mut learner = ContinualLearner::new(config, model).expect("learner");
        let tasks = [task(0), task(1)];
        let results = tasks
            .iter()
            .enumerate()
            .map(|(id, (x, y))| {
                learner
                    .train_task(id, &x.view(), &y.view(), &x.view(), &y.view(), 40)
                    .expect("trained")
            })
            .collect();
        (
            learner.evaluate_all_tasks(&tasks).expect("accuracies"),
            results,
        )
    }

    #[test]
    fn training_learns_and_the_strategies_remember() {
        // Without protection the second task overwrites the first one.
        let (plain, results) = run(ContinualStrategy::EWC, 0.0, 0.02);
        assert!(
            results[0].best_accuracy > 0.98 && plain[1] > 0.98,
            "{results:?}"
        );
        assert!(plain[0] < 0.75, "{plain:?}");
        assert!(
            (results[1].forgetting_measure - (results[0].best_accuracy - plain[0])).abs() < 0.03
        );
        assert_eq!(results[0].forgetting_measure, 0.0);

        // The tasks contradict each other, so a strong penalty keeps the first one.
        let (kept, results) = run(ContinualStrategy::EWC, 3e4, 0.02);
        assert!(
            kept[0] > 0.98 && results[1].forgetting_measure < 0.02,
            "{kept:?}"
        );
        assert!(results[1].final_loss > 1.0);

        for (strategy, strength, rate) in [
            (ContinualStrategy::Replay, 0.0, 0.02),
            (ContinualStrategy::GEM, 0.0, 0.3),
            (ContinualStrategy::AGEM, 0.0, 0.3),
        ] {
            let (accuracies, results) = run(strategy.clone(), strength, rate);
            assert!(results[0].final_loss < 0.1, "{strategy:?} {results:?}");
            assert!(
                accuracies[0] > plain[0] + 0.15 && accuracies[1] > 0.9,
                "{strategy:?} {accuracies:?}"
            );
        }
    }

    #[test]
    fn distillation_keeps_outputs() {
        let (plain, _) = run(ContinualStrategy::LWF, 0.0, 0.02);
        let (kept, _) = run(ContinualStrategy::LWF, 20.0, 0.02);
        assert!(kept[0] > plain[0], "{kept:?} {plain:?}");
    }

    #[test]
    fn projection_has_no_negative_product() {
        let vector = |v: [f32; 3]| vec![Array1::from(v.to_vec()).into_dyn()];
        let mut g = vector([1.0, -2.0, 0.5]);
        // The plane x[1] >= 0 only
        project(&mut g, &[vector([0.0, 3.0, 0.0])]);
        assert!(g[0]
            .iter()
            .zip([1.0, 0.0, 0.5])
            .all(|(a, b)| (a - b).abs() < 1e-6));
        // Minimum of |x - g|² with both constraints: x = (0.8, -0.4, 0.5), by hand
        let mut g = vector([0.0, -2.0, 0.5]);
        let references = [vector([1.0, 2.0, 0.0]), vector([0.0, -1.0, 0.0])];
        project(&mut g, &references);
        assert!(g[0]
            .iter()
            .zip([0.8, -0.4, 0.5])
            .all(|(a, b)| (a - b).abs() < 1e-6));
        let mut g = vector([1.0, 2.0, 3.0]);
        project(&mut g, &[vector([1.0, 1.0, 1.0])]);
        assert_eq!(g, vector([1.0, 2.0, 3.0]));
    }

    #[test]
    fn what_cannot_be_trained_is_refused() {
        for strategy in [
            ContinualStrategy::Progressive,
            ContinualStrategy::PackNet,
            ContinualStrategy::GenerativeReplay,
            ContinualStrategy::DynamicArchitecture,
        ] {
            let config = ContinualConfig {
                strategy,
                ..Default::default()
            };
            assert!(ContinualLearner::new(config, Sequential::new()).is_err());
        }
        let mut learner =
            ContinualLearner::new(ContinualConfig::default(), Sequential::new()).expect("learner");
        let (x, y) = task(0);
        let result = learner.train_task(0, &x.view(), &y.view(), &x.view(), &y.view(), 1);
        assert!(result.is_err());
    }

    #[test]
    fn the_memory_keeps_its_capacity() {
        let mut bank = MemoryBank::new(100);
        for id in 0..3 {
            let data = Array2::from_elem((80, 4), id as f32);
            let labels = Array1::from_shape_fn(80, |i| i / 40);
            bank.add_task_data(id, &data.view(), &labels.view())
                .expect("stored");
        }
        let sizes: Vec<_> = bank
            .task_memories
            .values()
            .map(|m| m.labels.len())
            .collect();
        assert_eq!(sizes, [33, 33, 33]);
        assert!(bank.task_memories[&0].labels.iter().any(|&l| l == 1));
        let mut rng = stack::seeded(1);
        let (x, _) = bank
            .sample(2, 1000, &mut rng)
            .expect("sample")
            .expect("samples");
        assert_eq!(x.nrows(), 66);
        assert!(x.iter().all(|&v| v < 1.5));
    }
}
