//! Continual and Multi-task Learning Module
//!
//! This module provides frameworks for training neural networks on multiple tasks
//! either simultaneously (multi-task learning) or sequentially (continual learning)
//! while avoiding catastrophic forgetting.

pub mod advanced_continual_learning;
pub mod elastic_weight_consolidation;
mod learner;
mod meta;
mod multi_task;
pub mod shared_backbone;
pub(crate) mod stack;

pub use advanced_continual_learning::{
    LateralConnection, LearningWithoutForgetting, LwFConfig, PackNet, PackNetConfig,
    ProgressiveConfig, ProgressiveNeuralNetwork, TaskColumn, TaskMask,
};
pub(crate) use elastic_weight_consolidation::as_matrix;
pub use elastic_weight_consolidation::{EWCConfig, EWC};
pub use learner::ContinualLearner;
pub use meta::MetaContinualLearner;
pub use multi_task::MultiTaskLearner;
pub use shared_backbone::{MultiTaskArchitecture, SharedBackbone, TaskSpecificHead, TaskType};

use scirs2_core::ndarray::prelude::*;
use std::collections::HashMap;

/// Configuration for continual learning
#[derive(Debug, Clone)]
pub struct ContinualConfig {
    /// Strategy for continual learning
    pub strategy: ContinualStrategy,
    /// Memory size for replay methods
    pub memory_size: usize,
    /// Regularization strength: λ of EWC, the weight of the distillation loss for LWF
    pub regularization_strength: f32,
    /// Number of tasks
    pub num_tasks: usize,
    /// Task-specific learning rates; `None` stands for 0.01 with gradient descent (GEM and
    /// A-GEM) and 0.001 with Adam (the others)
    pub task_learning_rates: Option<Vec<f32>>,
    /// Enable meta-learning
    pub enable_meta_learning: bool,
    /// Temperature for knowledge distillation
    pub distillation_temperature: f32,
}

impl Default for ContinualConfig {
    fn default() -> Self {
        Self {
            strategy: ContinualStrategy::EWC,
            memory_size: 5000,
            regularization_strength: 1000.0,
            num_tasks: 5,
            task_learning_rates: None,
            enable_meta_learning: false,
            distillation_temperature: 3.0,
        }
    }
}

/// Continual learning strategies
#[derive(Debug, Clone, PartialEq)]
pub enum ContinualStrategy {
    /// Elastic Weight Consolidation
    EWC,
    /// Progressive Neural Networks
    Progressive,
    /// Experience Replay
    Replay,
    /// Generative Replay
    GenerativeReplay,
    /// Gradient Episodic Memory
    GEM,
    /// Average Gradient Episodic Memory
    AGEM,
    /// Learning without Forgetting
    LWF,
    /// PackNet
    PackNet,
    /// Dynamic Architecture
    DynamicArchitecture,
}

/// Multi-task learning configuration
#[derive(Debug, Clone)]
pub struct MultiTaskConfig {
    /// Task names
    pub task_names: Vec<String>,
    /// Task weights for loss balancing
    pub task_weights: Option<Vec<f32>>,
    /// Shared layers configuration
    pub shared_layers: Vec<usize>,
    /// Task-specific layers configuration
    pub task_specific_layers: HashMap<String, Vec<usize>>,
    /// Gradient normalization
    pub gradient_normalization: bool,
    /// Dynamic weight averaging
    pub dynamic_weight_averaging: bool,
    /// Uncertainty weighting
    pub uncertainty_weighting: bool,
}

impl Default for MultiTaskConfig {
    fn default() -> Self {
        Self {
            task_names: vec!["task1".to_string(), "task2".to_string()],
            task_weights: None,
            shared_layers: vec![512, 256],
            task_specific_layers: HashMap::new(),
            gradient_normalization: true,
            dynamic_weight_averaging: false,
            uncertainty_weighting: false,
        }
    }
}

/// Result of training on a task
#[derive(Debug)]
pub struct TaskTrainingResult {
    pub task_id: usize,
    /// Mean loss of the last epoch
    pub final_loss: f32,
    /// Best accuracy on the validation data after an epoch
    pub best_accuracy: f32,
    /// Mean drop of the accuracy on earlier tasks below its best value
    pub forgetting_measure: f32,
}

/// Multi-task training result
#[derive(Debug)]
pub struct MultiTaskTrainingResult {
    pub task_losses: HashMap<String, Vec<f32>>,
    pub task_accuracies: HashMap<String, f32>,
    pub task_weights: HashMap<String, f32>,
}

/// Meta-learning configuration
#[derive(Debug, Clone)]
pub struct MetaLearningConfig {
    /// Number of inner gradient steps
    pub inner_steps: usize,
    /// Number of tasks per meta-batch; like the sizes below, a proposal for whoever makes the
    /// [`MetaBatch`], which may have others
    pub tasks_per_batch: usize,
    /// Support set size per task
    pub support_size: usize,
    /// Query set size per task
    pub query_size: usize,
    /// Enable second-order gradients
    pub second_order: bool,
    /// Adaptation learning rate schedule
    pub adaptive_lr: bool,
}

impl Default for MetaLearningConfig {
    fn default() -> Self {
        Self {
            inner_steps: 5,
            tasks_per_batch: 4,
            support_size: 10,
            query_size: 15,
            second_order: true,
            adaptive_lr: true,
        }
    }
}

/// Task adaptation record
#[derive(Debug)]
pub struct TaskAdaptation {
    /// Task identifier
    pub task_id: usize,
    /// Adapted parameters
    pub adapted_params: Vec<Array2<f32>>,
    /// Adaptation history
    pub adaptation_steps: Vec<AdaptationStep>,
    /// Task-specific learning rate
    pub task_lr: f32,
}

/// Single adaptation step record
#[derive(Debug)]
pub struct AdaptationStep {
    pub step: usize,
    pub loss_before: f32,
    pub loss_after: f32,
    pub gradient_norm: f32,
}

/// Meta-batch containing support and query sets
pub struct MetaBatch {
    pub support_sets: Vec<(Array2<f32>, Array1<usize>)>,
    pub query_sets: Vec<(Array2<f32>, Array1<usize>)>,
    pub task_ids: Vec<usize>,
}

/// Meta-training result
#[derive(Debug)]
pub struct MetaTrainingResult {
    pub meta_loss: f32,
    pub task_losses: Vec<f32>,
    pub adaptation_quality: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_continual_config_default() {
        let config = ContinualConfig::default();
        assert_eq!(config.strategy, ContinualStrategy::EWC);
        assert_eq!(config.memory_size, 5000);
    }

    #[test]
    fn test_multi_task_config_default() {
        let config = MultiTaskConfig::default();
        assert_eq!(config.task_names.len(), 2);
        assert!(config.gradient_normalization);
    }

    #[test]
    fn test_task_training_result() {
        let result = TaskTrainingResult {
            task_id: 0,
            final_loss: 0.5,
            best_accuracy: 0.85,
            forgetting_measure: 0.02,
        };
        assert_eq!(result.task_id, 0);
        assert!(result.best_accuracy > 0.0);
    }
}
