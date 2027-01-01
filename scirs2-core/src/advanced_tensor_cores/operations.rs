//! Tensor operations, performance prediction, and adaptive scheduling
//!
//! This module contains components for predicting tensor operation performance,
//! adaptive scheduling, resource allocation, and load balancing across devices.

use super::*;
use crate::error::{CoreError, CoreResult, ErrorContext};

#[cfg(feature = "gpu")]
use std::collections::HashMap;
#[cfg(feature = "gpu")]
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use crate::gpu::{
    auto_tuning::{KernelParameters, PerformanceMetrics, TuningResult},
    tensor_cores::{TensorCoreConfig, TensorOperation},
    GpuBackend,
};

#[cfg(all(feature = "serde", feature = "gpu"))]
#[cfg(feature = "serialization")]
use serde::{Deserialize, Serialize};

/// Performance predictor for optimization guidance
#[allow(dead_code)]
#[derive(Debug)]
pub struct PerformancePredictor {
    /// Prediction models
    prediction_models: HashMap<String, PredictionModel>,
    /// Historical data
    historical_data: Vec<super::PerformanceDataPoint>,
    /// Prediction accuracy
    prediction_accuracy: HashMap<String, f64>,
    /// Model selection criteria
    model_selection: ModelSelectionCriteria,
}

/// Prediction model for performance estimation
#[allow(dead_code)]
#[derive(Debug)]
pub struct PredictionModel {
    /// Model type
    model_type: PredictionModelType,
    /// Model parameters
    parameters: Vec<f64>,
    /// Feature importance
    feature_importance: HashMap<String, f64>,
    /// Prediction confidence
    confidence_intervals: ConfidenceIntervals,
}

/// Types of prediction models
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum PredictionModelType {
    LinearRegression,
    PolynomialRegression,
    RandomForestRegressor,
    GradientBoosting,
    NeuralNetworkRegressor,
    SupportVectorRegression,
    GaussianProcessRegression,
}

/// Confidence intervals for predictions
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ConfidenceIntervals {
    /// Lower bound
    pub lower_bound: f64,
    /// Upper bound
    pub upper_bound: f64,
    /// Confidence level
    pub confidence_level: f64,
}

/// Model selection criteria
#[allow(dead_code)]
#[derive(Debug)]
pub struct ModelSelectionCriteria {
    /// Cross-validation folds
    pub cv_folds: usize,
    /// Scoring metrics
    pub scoring_metrics: Vec<ScoringMetric>,
    /// Model complexity penalty
    pub complexity_penalty: f64,
    /// Selection strategy
    pub selection_strategy: SelectionStrategy,
}

/// Scoring metrics for model evaluation
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum ScoringMetric {
    MeanSquaredError,
    MeanAbsoluteError,
    RSquared,
    AdjustedRSquared,
    CrossValidationScore,
    InformationCriteria,
}

/// Model selection strategies
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum SelectionStrategy {
    BestScore,
    EnsembleAveraging,
    BayesianModelAveraging,
    StackedGeneralization,
}

/// Performance prediction result
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct PerformancePrediction {
    /// Predicted execution time
    pub predicted_execution_time: Duration,
    /// Predicted throughput
    pub predicted_throughput: f64,
    /// Predicted memory usage
    pub predicted_memory_usage: f64,
    /// Predicted power consumption
    pub predicted_power_consumption: f64,
    /// Confidence interval
    pub confidence_interval: (f64, f64),
    /// Prediction accuracy
    pub prediction_accuracy: f64,
}

/// Adaptive scheduler for intelligent workload management
#[allow(dead_code)]
#[derive(Debug)]
pub struct AdaptiveScheduler {
    /// Scheduling strategies
    scheduling_strategies: HashMap<String, SchedulingStrategy>,
    /// Resource allocation
    #[allow(dead_code)]
    resource_allocator: ResourceAllocator,
    /// Load balancer
    #[allow(dead_code)]
    load_balancer: LoadBalancer,
    /// Priority manager
    #[allow(dead_code)]
    priority_manager: PriorityManager,
    /// Scheduling history
    #[allow(dead_code)]
    scheduling_history: Vec<SchedulingDecision>,
}

/// Scheduling strategy
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SchedulingStrategy {
    /// Strategy name
    pub name: String,
    /// Algorithm type
    pub algorithm: SchedulingAlgorithm,
    /// Parameters
    pub parameters: HashMap<String, f64>,
    /// Effectiveness score
    pub effectiveness: f64,
    /// Resource requirements
    pub resource_requirements: ResourceRequirements,
}

/// Scheduling algorithms
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum SchedulingAlgorithm {
    FirstComeFirstServe,
    ShortestJobFirst,
    PriorityBased,
    RoundRobin,
    MultilevelFeedback,
    DeadlineMonotonic,
    EarliestDeadlineFirst,
    ProportionalShare,
}

/// Resource requirements specification
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ResourceRequirements {
    /// Compute requirements
    pub compute_units: usize,
    /// Memory requirements
    pub memory_gb: f64,
    /// Bandwidth requirements
    pub bandwidth_gbps: f64,
    /// Energy requirements
    pub energy_budget_joules: f64,
    /// Latency requirements
    pub max_latency_ms: f64,
}

/// Resource allocator for efficient resource management
#[allow(dead_code)]
#[derive(Debug)]
pub struct ResourceAllocator {
    /// Available resources
    #[allow(dead_code)]
    available_resources: HashMap<GpuBackend, AvailableResources>,
    /// Allocation strategies
    #[allow(dead_code)]
    allocation_strategies: Vec<AllocationStrategy>,
    /// Resource utilization
    #[allow(dead_code)]
    resource_utilization: ResourceUtilization,
    /// Allocation history
    #[allow(dead_code)]
    allocation_history: Vec<AllocationDecision>,
}

/// Available resources on a device
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AvailableResources {
    /// Available compute units
    pub compute_units: usize,
    /// Available memory
    pub memory_gb: f64,
    /// Available bandwidth
    pub bandwidth_gbps: f64,
    /// Power budget
    pub power_budget_watts: f64,
    /// Thermal headroom
    pub thermal_headroom_celsius: f64,
}

/// Resource allocation strategies
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum AllocationStrategy {
    BestFit,
    FirstFit,
    WorstFit,
    NextFit,
    BuddySystem,
    SlabAllocation,
}

/// Resource utilization tracking
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct ResourceUtilization {
    /// Compute utilization
    pub compute_utilization: HashMap<GpuBackend, f64>,
    /// Memory utilization
    pub memory_utilization: HashMap<GpuBackend, f64>,
    /// Bandwidth utilization
    pub bandwidth_utilization: HashMap<GpuBackend, f64>,
    /// Power utilization
    pub power_utilization: HashMap<GpuBackend, f64>,
}

/// Resource allocation decision
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AllocationDecision {
    /// Request ID
    pub request_id: String,
    /// Allocated device
    pub device: GpuBackend,
    /// Allocated resources
    pub allocated_resources: AllocatedResources,
    /// Allocation time
    pub allocation_time: Instant,
    /// Expected duration
    pub expected_duration: Duration,
}

/// Allocated resources
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AllocatedResources {
    /// Compute units allocated
    pub compute_units: usize,
    /// Memory allocated
    pub memory_gb: f64,
    /// Bandwidth allocated
    pub bandwidth_gbps: f64,
    /// Power allocated
    pub power_watts: f64,
}

/// Load balancer for multi-device coordination
#[allow(dead_code)]
#[derive(Debug)]
pub struct LoadBalancer {
    /// Load balancing algorithm
    #[allow(dead_code)]
    algorithm: LoadBalancingAlgorithm,
    /// Device loads
    #[allow(dead_code)]
    device_loads: HashMap<GpuBackend, DeviceLoad>,
    /// Balancing history
    #[allow(dead_code)]
    balancing_history: Vec<BalancingDecision>,
    /// Performance metrics
    #[allow(dead_code)]
    balancing_metrics: BalancingMetrics,
}

/// Load balancing algorithms
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum LoadBalancingAlgorithm {
    RoundRobin,
    LeastConnections,
    WeightedRoundRobin,
    ResourceBased,
    ResponseTimeBased,
    AdaptiveWeighted,
}

/// Device load information
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DeviceLoad {
    /// Current workload
    pub current_workload: f64,
    /// Queue length
    pub queue_length: usize,
    /// Response time
    pub response_time: Duration,
    /// Utilization metrics
    pub utilization: ResourceUtilization,
}

/// Load balancing decision
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BalancingDecision {
    /// Source device
    pub source_device: GpuBackend,
    /// Target device
    pub target_device: GpuBackend,
    /// Workload transferred
    pub workload_size: f64,
    /// Decision time
    pub decision_time: Instant,
    /// Reason for balancing
    pub reason: String,
}

/// Load balancing performance metrics
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BalancingMetrics {
    /// Load variance across devices
    pub load_variance: f64,
    /// Average response time
    pub avg_response_time: Duration,
    /// Throughput
    pub throughput: f64,
    /// Balancing efficiency
    pub balancing_efficiency: f64,
}

/// Priority manager for task prioritization
#[allow(dead_code)]
#[derive(Debug)]
pub struct PriorityManager {
    /// Priority algorithms
    #[allow(dead_code)]
    priority_algorithms: Vec<PriorityAlgorithm>,
    /// Task priorities
    #[allow(dead_code)]
    task_priorities: HashMap<String, TaskPriority>,
    /// Priority adjustments
    #[allow(dead_code)]
    priority_adjustments: Vec<PriorityAdjustment>,
    /// Fairness metrics
    #[allow(dead_code)]
    fairness_metrics: FairnessMetrics,
}

/// Priority assignment algorithms
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum PriorityAlgorithm {
    FixedPriority,
    DynamicPriority,
    AgeBasedPriority,
    DeadlineBasedPriority,
    ResourceBasedPriority,
    MLBasedPriority,
}

/// Task priority information
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TaskPriority {
    /// Base priority
    pub base_priority: u8,
    /// Dynamic adjustment
    pub dynamic_adjustment: i8,
    /// Priority reason
    pub reason: String,
    /// Last adjustment time
    pub last_adjustment: Instant,
}

/// Priority adjustment record
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct PriorityAdjustment {
    /// Task ID
    pub task_id: String,
    /// Old priority
    pub old_priority: u8,
    /// New priority
    pub new_priority: u8,
    /// Adjustment reason
    pub reason: String,
    /// Adjustment time
    pub timestamp: Instant,
}

/// Fairness metrics for priority management
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct FairnessMetrics {
    /// Gini coefficient
    pub gini_coefficient: f64,
    /// Jain's fairness index
    pub jains_index: f64,
    /// Average waiting time
    pub avg_waiting_time: Duration,
    /// Starvation incidents
    pub starvation_count: usize,
}

/// Scheduling decision record
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SchedulingDecision {
    /// Task ID
    pub task_id: String,
    /// Scheduled device
    pub device: GpuBackend,
    /// Scheduling time
    pub schedule_time: Instant,
    /// Expected completion time
    pub expected_completion: Instant,
    /// Actual completion time
    pub actual_completion: Option<Instant>,
    /// Performance achieved
    pub performance: Option<PerformanceMetrics>,
}

/// Optimized tensor operation result
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct OptimizedTensorOperation {
    /// Original operation
    pub original_operation: TensorOperation,
    /// Optimized tensor core configuration
    pub optimized_config: TensorCoreConfig,
    /// Optimized kernel parameters
    pub kernel_params: KernelParameters,
    /// Predicted performance
    pub predicted_performance: PerformanceMetrics,
    /// Optimization strategy used
    pub optimization_strategy: String,
    /// Confidence score (0.0 to 1.0)
    pub confidence_score: f64,
}

// Implementation blocks

impl PerformancePredictor {
    pub fn new() -> CoreResult<Self> {
        Ok(Self {
            prediction_models: HashMap::new(),
            historical_data: Vec::new(),
            prediction_accuracy: HashMap::new(),
            model_selection: ModelSelectionCriteria {
                cv_folds: 5,
                scoring_metrics: vec![ScoringMetric::MeanSquaredError],
                complexity_penalty: 0.01,
                selection_strategy: SelectionStrategy::BestScore,
            },
        })
    }

    /// Not available: no model is trained
    ///
    /// # Errors
    ///
    /// Always `NotImplementedError`. Measure with
    /// [`AutoTuner::tune`](crate::gpu::auto_tuning::AutoTuner::tune) instead.
    pub fn predict_performance(
        &self,
        _kernel_params: &KernelParameters,
    ) -> CoreResult<PerformancePrediction> {
        Err(CoreError::NotImplementedError(ErrorContext::new(
            "There is no trained model of the performance",
        )))
    }

    pub fn add_historical_data(&mut self, data: super::PerformanceDataPoint) {
        self.historical_data.push(data);

        // Limit historical data size to prevent memory bloat
        if self.historical_data.len() > 10000 {
            self.historical_data.remove(0);
        }
    }

    /// Update prediction accuracy based on actual results
    pub fn update_accuracy(
        &mut self,
        model_name: &str,
        actual_performance: &PerformanceMetrics,
        predicted: &PerformancePrediction,
    ) {
        let actual_throughput = actual_performance.throughput;
        let predicted_throughput = predicted.predicted_throughput;

        let accuracy =
            1.0 - (actual_throughput - predicted_throughput).abs() / actual_throughput.max(1.0);

        // Update running average of accuracy
        let current_accuracy = self.prediction_accuracy.get(model_name).unwrap_or(&0.5);
        let new_accuracy = (current_accuracy + accuracy) / 2.0;
        self.prediction_accuracy
            .insert(model_name.to_string(), new_accuracy);
    }
}

impl AdaptiveScheduler {
    pub fn new() -> CoreResult<Self> {
        Ok(Self {
            scheduling_strategies: HashMap::new(),
            resource_allocator: ResourceAllocator::new()?,
            load_balancer: LoadBalancer::new()?,
            priority_manager: PriorityManager::new()?,
            scheduling_history: Vec::new(),
        })
    }

    /// Has no effect: operations are scheduled without regard to tuning results
    pub fn update_scheduling_policy(
        &mut self,
        _backend: GpuBackend,
        _kernel: &str,
        _result: &TuningResult,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Schedule a tensor operation on the best available device
    /// Schedule an operation on the preferred backend that is available
    ///
    /// The time of an operation is not known, so that `expected_completion` is the time of the
    /// decision.
    pub fn schedule_operation(
        &mut self,
        _operation: &TensorOperation,
    ) -> CoreResult<SchedulingDecision> {
        let now = Instant::now();
        let decision = SchedulingDecision {
            task_id: format!("task_{}", self.scheduling_history.len()),
            device: GpuBackend::preferred(),
            schedule_time: now,
            expected_completion: now,
            actual_completion: None,
            performance: None,
        };

        self.scheduling_history.push(decision.clone());
        Ok(decision)
    }
}

impl ResourceAllocator {
    pub fn new() -> CoreResult<Self> {
        Ok(Self {
            available_resources: HashMap::new(),
            allocation_strategies: vec![AllocationStrategy::BestFit],
            resource_utilization: ResourceUtilization {
                compute_utilization: HashMap::new(),
                memory_utilization: HashMap::new(),
                bandwidth_utilization: HashMap::new(),
                power_utilization: HashMap::new(),
            },
            allocation_history: Vec::new(),
        })
    }

    /// Allocate resources for a specific request
    /// Not available: the resources of the devices are not known
    ///
    /// # Errors
    ///
    /// Always `NotImplementedError`.
    pub fn allocate_resources(
        &mut self,
        _request_id: String,
        _requirements: &ResourceRequirements,
    ) -> CoreResult<AllocationDecision> {
        Err(CoreError::NotImplementedError(ErrorContext::new(
            "The resources of the devices are not known",
        )))
    }

    pub fn update_utilization(&mut self, _device: GpuBackend, utilization: ResourceUtilization) {
        self.resource_utilization = utilization;
    }
}

impl LoadBalancer {
    pub fn new() -> CoreResult<Self> {
        Ok(Self {
            algorithm: LoadBalancingAlgorithm::AdaptiveWeighted,
            device_loads: HashMap::new(),
            balancing_history: Vec::new(),
            balancing_metrics: BalancingMetrics {
                load_variance: 0.0,
                avg_response_time: Duration::ZERO,
                throughput: 0.0,
                balancing_efficiency: 0.0,
            },
        })
    }

    /// Update device load information
    pub fn update_device_load(&mut self, device: GpuBackend, load: DeviceLoad) {
        self.device_loads.insert(device, load);
        let n = self.device_loads.len() as f64;
        let loads = self.device_loads.values();
        let mean = loads.clone().map(|l| l.current_workload).sum::<f64>() / n;
        self.balancing_metrics.load_variance = loads
            .clone()
            .map(|l| (l.current_workload - mean).powi(2))
            .sum::<f64>()
            / n;
        self.balancing_metrics.avg_response_time =
            loads.map(|l| l.response_time).sum::<Duration>() / n as u32;
    }

    /// Make load balancing decision
    /// Move load from the device with the largest workload to that with the smallest one
    ///
    /// Returns `None` if the variance of the workloads, as given to
    /// [`update_device_load`](Self::update_device_load), is at most 0.2. `workload_size` is half
    /// of the difference, which makes the two equal.
    pub fn balance_load(&mut self) -> CoreResult<Option<BalancingDecision>> {
        if self.balancing_metrics.load_variance.is_nan()
            || self.balancing_metrics.load_variance <= 0.2
        {
            return Ok(None);
        }
        let workload =
            |(device, load): (&GpuBackend, &DeviceLoad)| (*device, load.current_workload);
        let loads = self.device_loads.iter().map(workload);
        let by_load = |a: &(GpuBackend, f64), b: &(GpuBackend, f64)| a.1.total_cmp(&b.1);
        let (Some((source, most)), Some((target, least))) =
            (loads.clone().max_by(by_load), loads.min_by(by_load))
        else {
            return Ok(None);
        };
        let decision = BalancingDecision {
            source_device: source,
            target_device: target,
            workload_size: 0.5 * (most - least),
            decision_time: Instant::now(),
            reason: "Load imbalance detected".to_string(),
        };
        self.balancing_history.push(decision.clone());
        Ok(Some(decision))
    }
}

impl PriorityManager {
    pub fn new() -> CoreResult<Self> {
        Ok(Self {
            priority_algorithms: vec![PriorityAlgorithm::MLBasedPriority],
            task_priorities: HashMap::new(),
            priority_adjustments: Vec::new(),
            fairness_metrics: FairnessMetrics {
                gini_coefficient: 0.0,
                jains_index: 1.0,
                avg_waiting_time: Duration::ZERO,
                starvation_count: 0,
            },
        })
    }

    /// Assign priority to a task
    pub fn assign_priority(
        &mut self,
        task_id: String,
        base_priority: u8,
    ) -> CoreResult<TaskPriority> {
        let priority = TaskPriority {
            base_priority,
            dynamic_adjustment: 0,
            reason: "Initial assignment".to_string(),
            last_adjustment: Instant::now(),
        };

        self.task_priorities.insert(task_id, priority.clone());
        Ok(priority)
    }

    /// Adjust task priority based on conditions
    pub fn adjust_priority(
        &mut self,
        task_id: &str,
        adjustment: i8,
        reason: String,
    ) -> CoreResult<()> {
        if let Some(priority) = self.task_priorities.get_mut(task_id) {
            let old_priority = priority.base_priority;
            priority.dynamic_adjustment = adjustment;
            priority.reason = reason.clone();
            priority.last_adjustment = Instant::now();

            let adjustment_record = PriorityAdjustment {
                task_id: task_id.to_string(),
                old_priority,
                new_priority: (old_priority as i16 + adjustment as i16).clamp(0, 255) as u8,
                reason,
                timestamp: Instant::now(),
            };

            self.priority_adjustments.push(adjustment_record);
        }

        Ok(())
    }
}

impl Default for ConfidenceIntervals {
    fn default() -> Self {
        Self {
            lower_bound: 0.0,
            upper_bound: 1.0,
            confidence_level: 0.95,
        }
    }
}

impl Default for ResourceRequirements {
    fn default() -> Self {
        Self {
            compute_units: 1,
            memory_gb: 1.0,
            bandwidth_gbps: 10.0,
            energy_budget_joules: 100.0,
            max_latency_ms: 100.0,
        }
    }
}
