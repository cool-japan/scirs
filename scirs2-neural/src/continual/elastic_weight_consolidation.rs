//! Elastic Weight Consolidation (EWC)
//!
//! EWC protects what a network learned on earlier tasks: while it learns a new task, changes of
//! a parameter cost more the more the earlier tasks depend on it. With the optimal parameters
//! `θ*_t` of the earlier tasks and their Fisher information `F_t`, the loss of the new task gets
//! the additional term
//!
//! ```text
//! λ/2 · Σ_t γ^(T-t) · (θ - θ*_t)ᵀ F_t (θ - θ*_t)
//! ```
//!
//! where `T` counts the tasks so far and `γ` is the decay factor. Online EWC keeps one Fisher
//! information `F ← γF + F_t` and the latest optimum only.
//!
//! The Fisher information is the mean over the samples of `Σ_c p_c g_c g_cᵀ`, where `p_c` is the
//! probability that the model gives to class `c`, and `g_c` the gradient of `log p_c` at the
//! optimum. The sum over the classes is exact, so nothing depends on sampled labels.
//!
//! # References
//!
//! - Kirkpatrick et al. (2017), "Overcoming catastrophic forgetting in neural networks"
//! - Schwarz et al. (2018), "Progress & Compress" (online EWC)

use super::stack;
use crate::error::{NeuralError, Result};
use crate::models::sequential::Sequential;
use scirs2_core::ndarray::prelude::*;
use scirs2_core::ndarray::ArrayView1;

/// Classes with a smaller probability do not matter for the Fisher information
const SMALLEST_PROBABILITY: f32 = 1e-7;

/// EWC configuration
#[derive(Debug, Clone)]
pub struct EWCConfig {
    /// Regularization strength (lambda)
    pub lambda: f32,
    /// Largest number of samples for the estimate of the Fisher information; of more data,
    /// samples at regular distances are used
    pub num_samples: usize,
    /// Use the diagonal of the Fisher information only; otherwise the full matrix of every
    /// parameter tensor is stored, which has the square of the number of its entries
    pub diagonal_fisher: bool,
    /// Decay factor for old tasks; 1 gives all tasks the same weight
    pub decay_factor: f32,
    /// Online EWC: one accumulated Fisher information and the latest optimum for all tasks
    pub online: bool,
}

impl Default for EWCConfig {
    fn default() -> Self {
        Self {
            lambda: 1000.0,
            num_samples: 200,
            diagonal_fisher: true,
            decay_factor: 1.0,
            online: false,
        }
    }
}

/// Elastic Weight Consolidation
///
/// Parameter lists have one matrix per tensor of the model, as [`EWC::model_parameters`] gives
/// them.
pub struct EWC {
    config: EWCConfig,
    /// What the penalty refers to: one entry per task, or a single one for online EWC
    anchors: Vec<Anchor>,
    /// Current task index
    pub current_task: usize,
}

/// Fisher information of every parameter tensor
#[derive(Clone)]
pub(crate) enum FisherMatrix {
    Diagonal(Vec<Array1<f32>>),
    Full(Vec<Array2<f32>>),
}

#[derive(Clone)]
struct Anchor {
    task_id: usize,
    parameters: Vec<Array2<f32>>,
    fisher: FisherMatrix,
}

/// The tensor as a matrix: the first axis and all others; a vector is a row
pub(crate) fn as_matrix(tensor: ArrayD<f32>) -> Array2<f32> {
    let (rows, cols) = match tensor.shape() {
        [] => (1, 1),
        [n] => (1, *n),
        [n, rest @ ..] => (*n, rest.iter().product()),
    };
    let values: Vec<f32> = tensor.iter().copied().collect();
    // The numbers of entries agree.
    Array2::from_shape_vec((rows, cols), values).unwrap_or_else(|_| Array2::zeros((rows, cols)))
}

fn flat(matrix: &Array2<f32>) -> Array1<f32> {
    matrix.iter().copied().collect()
}

impl EWC {
    /// Create a new EWC instance
    pub fn new(config: EWCConfig) -> Self {
        Self {
            config,
            anchors: Vec::new(),
            current_task: 0,
        }
    }

    /// Parameters of the model in the form that the other methods use
    ///
    /// A tensor with more than two axes becomes a matrix of its first axis and all others, a
    /// vector becomes a row.
    pub fn model_parameters(model: &Sequential<f32>) -> Vec<Array2<f32>> {
        stack::parameters(model.layers())
            .into_iter()
            .map(as_matrix)
            .collect()
    }

    /// Weight of a task in the penalty
    fn weight(&self, anchor: &Anchor) -> f32 {
        let age = self.current_task - anchor.task_id;
        self.config.lambda * self.config.decay_factor.powi(age as i32)
    }

    /// `F (θ - θ*)` and `θ - θ*` for every tensor
    fn pulls(
        anchor: &Anchor,
        current_params: &[Array2<f32>],
    ) -> Result<Vec<(Array1<f32>, Array1<f32>)>> {
        let shapes = |p: &[Array2<f32>]| p.iter().map(|p| p.dim()).collect::<Vec<_>>();
        if shapes(current_params) != shapes(&anchor.parameters) {
            return Err(NeuralError::ShapeMismatch(format!(
                "Parameters with the shapes {:?} for a model with {:?}",
                shapes(current_params),
                shapes(&anchor.parameters)
            )));
        }
        Ok(current_params
            .iter()
            .zip(&anchor.parameters)
            .enumerate()
            .map(|(i, (current, optimal))| {
                let diff = flat(&(current - optimal));
                let pull = match &anchor.fisher {
                    FisherMatrix::Diagonal(diagonal) => &diagonal[i] * &diff,
                    FisherMatrix::Full(full) => full[i].dot(&diff),
                };
                (pull, diff)
            })
            .collect())
    }

    /// Compute EWC loss for current parameters
    ///
    /// # Errors
    ///
    /// `ShapeMismatch` if the parameters do not have the shapes of the consolidated model.
    pub fn compute_loss(&self, current_params: &[Array2<f32>]) -> Result<f32> {
        let mut total_loss = 0.0;
        for anchor in &self.anchors {
            let squares: f32 = Self::pulls(anchor, current_params)?
                .iter()
                .map(|(pull, diff)| pull.dot(diff))
                .sum();
            total_loss += self.weight(anchor) * squares / 2.0;
        }
        Ok(total_loss)
    }

    /// Gradient of [`compute_loss`](Self::compute_loss) with respect to the parameters, to be
    /// added to the gradient of the loss of the new task
    ///
    /// # Errors
    ///
    /// `ShapeMismatch` if the parameters do not have the shapes of the consolidated model.
    pub fn compute_gradient(&self, current_params: &[Array2<f32>]) -> Result<Vec<Array2<f32>>> {
        let mut gradient: Vec<Array2<f32>> = current_params
            .iter()
            .map(|p| Array2::zeros(p.raw_dim()))
            .collect();
        for anchor in &self.anchors {
            let weight = self.weight(anchor);
            for (g, (pull, _)) in gradient
                .iter_mut()
                .zip(Self::pulls(anchor, current_params)?)
            {
                for (g, p) in g.iter_mut().zip(pull) {
                    *g += weight * p;
                }
            }
        }
        Ok(gradient)
    }

    /// Update Fisher information after training on a task
    ///
    /// The labels do not influence the Fisher information, which refers to the probabilities of
    /// the model; they are only checked. The model must end with softmax. Layers that behave differently while they are trained
    /// (dropout, batch normalization) should be in evaluation mode.
    ///
    /// # Errors
    ///
    /// For data and labels of different length, outputs that are no probabilities, labels
    /// without a class, layers that do not report their parameters and gradients, and
    /// parameters that have other shapes than those of the earlier tasks.
    pub fn update_fisher_information(
        &mut self,
        model: &Sequential<f32>,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<()> {
        let total = data.nrows();
        stack::check_labels(total, labels)?;
        let num_samples = self.config.num_samples.min(total);
        if num_samples == 0 {
            return Err(NeuralError::InvalidArgument(
                "The Fisher information needs at least one sample".to_string(),
            ));
        }
        let layers = model.layers();
        let row = |i: usize| data.slice(s![i..i + 1, ..]).to_owned().into_dyn();
        stack::check_trainable(layers, row(0))?;
        let parameters = Self::model_parameters(model);
        if let Some(last) = self.anchors.last() {
            Self::pulls(last, &parameters)?;
        }

        let mut fisher = if self.config.diagonal_fisher {
            FisherMatrix::Diagonal(parameters.iter().map(|p| Array1::zeros(p.len())).collect())
        } else {
            let square = |p: &Array2<f32>| Array2::zeros((p.len(), p.len()));
            FisherMatrix::Full(parameters.iter().map(square).collect())
        };
        for k in 0..num_samples {
            let index = k * total / num_samples;
            let trace = stack::forward(layers, row(index))?;
            let p = stack::probabilities(&trace.output)?;
            if labels[index] >= p.ncols() {
                return Err(NeuralError::InvalidArgument(format!(
                    "Label {} for a model with {} classes",
                    labels[index],
                    p.ncols()
                )));
            }
            for (class, &p) in p
                .iter()
                .enumerate()
                .filter(|(_, &p)| p > SMALLEST_PROBABILITY)
            {
                let class = Array1::from_elem(1, class);
                let (_, grad) = stack::cross_entropy(&trace.output, &class.view())?;
                let (gradients, _) = stack::backward(layers, &trace, grad)?;
                // With the factor √p the squares have the factor p.
                let gradients: Vec<_> = gradients
                    .into_iter()
                    .map(|g| as_matrix(g * p.sqrt()))
                    .collect();
                self.accumulate_fisher(&mut fisher, &gradients)?;
            }
        }
        fisher.scale(1.0 / num_samples as f32);

        if self.config.online {
            if let Some(last) = self.anchors.pop() {
                let mut old = last.fisher;
                old.scale(self.config.decay_factor);
                fisher.add(&old);
            }
        }
        self.anchors.push(Anchor {
            task_id: self.current_task,
            parameters,
            fisher,
        });
        self.current_task += 1;
        Ok(())
    }

    /// Accumulate Fisher information from gradients
    pub(crate) fn accumulate_fisher(
        &self,
        fisher: &mut FisherMatrix,
        gradients: &[Array2<f32>],
    ) -> Result<()> {
        let sizes: Vec<usize> = match fisher {
            FisherMatrix::Diagonal(diagonal) => diagonal.iter().map(|d| d.len()).collect(),
            FisherMatrix::Full(full) => full.iter().map(|f| f.nrows()).collect(),
        };
        if !sizes.iter().copied().eq(gradients.iter().map(|g| g.len())) {
            return Err(NeuralError::ShapeMismatch(
                "The gradients do not have the sizes of the parameters".to_string(),
            ));
        }
        for (i, gradient) in gradients.iter().enumerate() {
            let g = flat(gradient);
            match fisher {
                FisherMatrix::Diagonal(diagonal) => {
                    diagonal[i].zip_mut_with(&g, |d, &g| *d += g * g);
                }
                FisherMatrix::Full(full) => {
                    for (mut row, &a) in full[i].outer_iter_mut().zip(&g) {
                        row.scaled_add(a, &g);
                    }
                }
            }
        }
        Ok(())
    }

    /// Get importance scores for parameters
    ///
    /// These are the diagonals of the Fisher information of all tensors, first of the earliest
    /// task; online EWC has them once for all tasks.
    pub fn get_parameter_importance(&self) -> Result<Vec<Array1<f32>>> {
        Ok(self
            .anchors
            .iter()
            .flat_map(|anchor| match &anchor.fisher {
                FisherMatrix::Diagonal(diagonal) => diagonal.clone(),
                FisherMatrix::Full(full) => full.iter().map(|f| f.diag().to_owned()).collect(),
            })
            .collect())
    }

    /// Reset for new task sequence
    pub fn reset(&mut self) {
        self.anchors.clear();
        self.current_task = 0;
    }
}

impl FisherMatrix {
    fn scale(&mut self, factor: f32) {
        match self {
            Self::Diagonal(diagonal) => diagonal.iter_mut().for_each(|d| *d *= factor),
            Self::Full(full) => full.iter_mut().for_each(|f| *f *= factor),
        }
    }

    fn add(&mut self, other: &Self) {
        match (self, other) {
            (Self::Diagonal(a), Self::Diagonal(b)) => {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            (Self::Full(a), Self::Full(b)) => a.iter_mut().zip(b).for_each(|(a, b)| *a += b),
            // The configuration of one EWC never changes.
            _ => {}
        }
    }
}

/// EWC regularizer for integration with training loops
pub struct EWCRegularizer {
    ewc: EWC,
    enabled: bool,
}

impl EWCRegularizer {
    /// Create a new EWC regularizer
    pub fn new(config: EWCConfig) -> Self {
        Self {
            ewc: EWC::new(config),
            enabled: true,
        }
    }

    /// Enable/disable regularization
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Get regularization loss
    pub fn get_loss(&self, current_params: &[Array2<f32>]) -> Result<f32> {
        if self.enabled {
            self.ewc.compute_loss(current_params)
        } else {
            Ok(0.0)
        }
    }

    /// Gradient of the regularization loss, zero when disabled
    pub fn get_gradient(&self, current_params: &[Array2<f32>]) -> Result<Vec<Array2<f32>>> {
        if self.enabled {
            self.ewc.compute_gradient(current_params)
        } else {
            Ok(current_params
                .iter()
                .map(|p| Array2::zeros(p.raw_dim()))
                .collect())
        }
    }

    /// Update after task completion
    pub fn task_finished(
        &mut self,
        model: &Sequential<f32>,
        data: &ArrayView2<f32>,
        labels: &ArrayView1<usize>,
    ) -> Result<()> {
        self.ewc.update_fisher_information(model, data, labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ewc_config_default() {
        let config = EWCConfig::default();
        assert_eq!(config.lambda, 1000.0);
        assert!(config.diagonal_fisher);
    }

    #[test]
    fn test_ewc_initialization() {
        let config = EWCConfig::default();
        let ewc = EWC::new(config);
        assert_eq!(ewc.current_task, 0);
        assert!(ewc.anchors.is_empty());
    }

    #[test]
    fn test_fisher_matrix_accumulation() {
        let config = EWCConfig::default();
        let ewc = EWC::new(config);
        let grad = vec![Array2::from_elem((3, 3), 0.1)];
        let mut fisher = FisherMatrix::Diagonal(vec![Array1::zeros(9)]);
        for _ in 0..2 {
            ewc.accumulate_fisher(&mut fisher, &grad)
                .expect("accumulate_fisher failed");
        }
        let FisherMatrix::Diagonal(diagonal) = fisher else {
            unreachable!("The kind of the matrix never changes")
        };
        assert!(diagonal[0].iter().all(|&x| (x - 0.02).abs() < 1e-8));
    }

    #[test]
    fn test_ewc_regularizer() {
        let config = EWCConfig::default();
        let mut regularizer = EWCRegularizer::new(config);
        regularizer.set_enabled(false);
        let params = vec![Array2::from_elem((5, 5), 1.0)];
        let loss = regularizer.get_loss(&params).expect("get_loss failed");
        assert_eq!(loss, 0.0);
        regularizer.set_enabled(true);
        let loss2 = regularizer.get_loss(&params).expect("get_loss failed");
        assert_eq!(loss2, 0.0); // No previous tasks yet
    }

    /// Logistic regression: the gradients of `log p(label)` are `(onehot - p) xᵀ`
    fn logistic() -> (Sequential<f32>, Array2<f32>, Array1<usize>) {
        let layers = stack::tests::classifier(&[2, 2], 3);
        let mut model = Sequential::from_layers(layers);
        stack::set_parameters(
            model.layers_mut(),
            &[
                array![[0.5f32, -0.5], [0.25, 0.75]].into_dyn(),
                array![0.1f32, -0.2].into_dyn(),
            ],
        )
        .expect("set");
        (
            model,
            array![[1.0f32, 2.0], [-1.0, 0.5], [0.0, 1.5]],
            array![0usize, 1, 1],
        )
    }

    /// Gradients of `log p_c` times `√p_c` for all samples and classes
    fn scaled_gradients(x: &Array2<f32>) -> Vec<[f32; 6]> {
        let w = [[0.5f32, -0.5], [0.25, 0.75]];
        x.outer_iter()
            .flat_map(|x| {
                let z = [0, 1].map(|j| x[0] * w[0][j] + x[1] * w[1][j] + [0.1, -0.2][j]);
                let p1 = 1.0 / (1.0 + (z[0] - z[1]).exp());
                let p = [1.0 - p1, p1];
                [0, 1].map(|class| {
                    let d =
                        [0, 1].map(|j| (f32::from(u8::from(j == class)) - p[j]) * p[class].sqrt());
                    [
                        x[0] * d[0],
                        x[0] * d[1],
                        x[1] * d[0],
                        x[1] * d[1],
                        d[0],
                        d[1],
                    ]
                })
            })
            .collect()
    }

    #[test]
    fn fisher_information_is_the_mean_of_squared_gradients() {
        let (model, x, labels) = logistic();
        let gradients = scaled_gradients(&x);
        let mut ewc = EWC::new(EWCConfig {
            lambda: 3.0,
            ..Default::default()
        });
        ewc.update_fisher_information(&model, &x.view(), &labels.view())
            .expect("fisher");
        let importance = ewc.get_parameter_importance().expect("importance");
        let found: Vec<f32> = importance.iter().flatten().copied().collect();
        for (i, f) in found.iter().enumerate() {
            let expected = gradients.iter().map(|g| g[i] * g[i]).sum::<f32>() / 3.0;
            assert!((f - expected).abs() < 1e-6, "{i}: {f} {expected}");
        }

        let at_optimum = EWC::model_parameters(&model);
        assert_eq!(ewc.compute_loss(&at_optimum).expect("loss"), 0.0);
        let moved: Vec<_> = at_optimum.iter().map(|p| p + 0.5).collect();
        let expected = 3.0 / 2.0 * 0.25 * found.iter().sum::<f32>();
        assert!((ewc.compute_loss(&moved).expect("loss") - expected).abs() < 1e-5);
        let gradient = ewc.compute_gradient(&moved).expect("gradient");
        for (g, f) in gradient.iter().flatten().zip(&found) {
            assert!((g - 3.0 * 0.5 * f).abs() < 1e-5);
        }
        assert!(ewc.compute_loss(&moved[..1]).is_err());

        // The full matrix has the same diagonal and the products next to it.
        let mut full = EWC::new(EWCConfig {
            lambda: 3.0,
            diagonal_fisher: false,
            ..Default::default()
        });
        full.update_fisher_information(&model, &x.view(), &labels.view())
            .expect("fisher");
        let squares: f32 = gradients
            .iter()
            .map(|g| g[..4].iter().sum::<f32>().powi(2) + g[4..].iter().sum::<f32>().powi(2))
            .sum();
        let loss = full.compute_loss(&moved).expect("loss");
        assert!((loss - 3.0 / 2.0 * 0.25 * squares / 3.0).abs() < 1e-5);
    }

    #[test]
    fn online_and_separate_penalties() {
        let (model, x, labels) = logistic();
        let (mut later, _, _) = logistic();
        let shifted: Vec<_> = stack::parameters(later.layers())
            .iter()
            .map(|p| p + 0.1)
            .collect();
        stack::set_parameters(later.layers_mut(), &shifted).expect("set");
        let penalty = |online: bool| {
            let mut ewc = EWC::new(EWCConfig {
                lambda: 2.0,
                decay_factor: 0.5,
                online,
                ..Default::default()
            });
            for model in [&model, &later] {
                ewc.update_fisher_information(model, &x.view(), &labels.view())
                    .expect("fisher");
            }
            let probe: Vec<_> = EWC::model_parameters(&model)
                .iter()
                .map(|p| p + 0.3)
                .collect();
            (
                ewc.get_parameter_importance().expect("importance").len(),
                ewc.compute_loss(&probe).expect("loss"),
            )
        };
        // The shift of both logits by the same amount leaves the probabilities alone.
        let f: f32 = scaled_gradients(&x)
            .iter()
            .flatten()
            .map(|g| g * g / 3.0)
            .sum();
        let (tensors, loss) = penalty(false);
        assert_eq!(tensors, 4);
        assert!((loss - f * (0.25 * 0.09 + 0.5 * 0.04)).abs() < 1e-5);
        let (tensors, loss) = penalty(true);
        assert_eq!(tensors, 2);
        assert!((loss - 0.5 * f * 1.5 * 0.04).abs() < 1e-5);
    }
}
