//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, NumCast, One, Zero};
use scirs2_core::random::digital_net::{digits_to_unit, DigitalNet};
use scirs2_core::{parallel_ops::*, simd_ops::SimdUnifiedOps, validation::*};
use std::collections::HashMap;
use std::marker::PhantomData;

use super::algorithms;
use super::functions::const_f64;

/// Quantum amplitude estimation configuration
#[derive(Debug, Clone)]
pub struct QuantumAmplitudeEstimationConfig<F> {
    /// Number of evaluation qubits
    pub evaluation_qubits: usize,
    /// Target accuracy
    pub target_accuracy: F,
    /// Maximum iterations
    pub max_iterations: usize,
    /// Use modified QAE algorithms
    pub use_mlae: bool,
    pub use_iqae: bool,
}
/// Quantum variational parameters
#[derive(Debug, Clone)]
pub struct QuantumVariationalParams<F> {
    pub means: Array2<F>,
    pub log_vars: Array2<F>,
}
/// Quantum SVM results
#[derive(Debug, Clone)]
pub struct QSVMResults<F> {
    /// Support vectors
    pub support_vectors: Array2<F>,
    /// Support vector labels
    pub support_vector_labels: Array1<i32>,
    /// Decision function values
    pub decision_function: Array1<F>,
    /// Classification accuracy
    pub accuracy: F,
    /// Margin width
    pub margin_width: F,
}
/// VQE ansatz types
#[derive(Debug, Clone)]
pub enum VQEAnsatz {
    /// Hardware efficient ansatz
    HardwareEfficient { layers: usize },
    /// Unitary coupled cluster ansatz
    UCC { excitation_type: ExcitationType },
    /// Low-depth circuit ansatz
    LowDepth { max_depth: usize },
    /// Custom ansatz
    Custom { circuit_description: String },
}
/// Results from quantum ensemble learning
#[derive(Debug, Clone)]
pub struct QuantumEnsembleResult<F> {
    pub predictions: Array1<F>,
    pub uncertainties: Array1<F>,
    pub model_weights: Array1<F>,
    pub ensemble_accuracy: F,
    pub quantum_diversity: F,
}
/// Data encoding methods for quantum circuits
#[derive(Debug, Clone, Copy)]
pub enum DataEncodingMethod {
    /// Amplitude encoding
    AmplitudeEncoding,
    /// Angle encoding
    AngleEncoding,
    /// Basis encoding
    BasisEncoding,
    /// Displacement encoding
    DisplacementEncoding,
}
/// Clustering quality metrics
#[derive(Debug, Clone)]
pub struct ClusteringQualityMetrics<F> {
    /// Silhouette score
    pub silhouette_score: F,
    /// Calinski-Harabasz index
    pub calinski_harabasz_index: F,
    /// Davies-Bouldin index
    pub davies_bouldin_index: F,
    /// Quantum coherence measure
    pub quantum_coherence: F,
}
/// Quantum feature encoding methods
#[derive(Debug, Clone, Copy)]
pub enum QuantumFeatureEncoding {
    AngleEncoding,
    AmplitudeEncoding,
    BasisEncoding,
    DisplacementEncoding,
}
/// Quantum clustering algorithms
#[derive(Debug, Clone, Copy)]
pub enum QuantumClusteringAlgorithm {
    /// Quantum k-means
    QuantumKMeans,
    /// Quantum divisive clustering
    QuantumDivisive,
    /// Quantum spectral clustering
    QuantumSpectral,
    /// Adiabatic quantum clustering
    AdiabaticClustering,
}
/// Types of quantum kernels
#[derive(Debug, Clone, Copy)]
pub enum QuantumKernelType {
    /// Quantum state fidelity kernel
    FidelityKernel,
    /// Projected quantum kernel
    ProjectedKernel,
    /// Quantum feature kernel
    QuantumFeatureKernel,
    /// Swap test kernel
    SwapTestKernel,
}
/// Excitation types for UCC ansatz
#[derive(Debug, Clone, Copy)]
pub enum ExcitationType {
    Singles,
    Doubles,
    SinglesDoubles,
    GeneralizedUCC,
}
/// Performance metrics for quantum algorithms
#[derive(Debug, Clone)]
pub struct QuantumPerformanceMetrics {
    /// Circuit execution times
    pub circuit_times: HashMap<String, f64>,
    /// Memory usage for quantum simulation
    pub quantum_memory_usage: usize,
    /// Gate count statistics
    pub gate_counts: HashMap<String, usize>,
    /// Fidelity measures
    pub fidelities: HashMap<String, f64>,
    /// Quantum advantage metrics
    pub quantum_advantage: QuantumAdvantageMetrics,
}
/// Quantum model representation
#[derive(Debug, Clone)]
pub struct QuantumModel<F> {
    pub circuit_params: Array1<F>,
    pub feature_encoding: QuantumFeatureEncoding,
    pub measurement_basis: QuantumMeasurementBasis,
    pub training_fidelity: F,
}
/// Quantum neural network configuration
#[derive(Debug, Clone)]
pub struct QuantumNeuralNetworkConfig<F> {
    /// Architecture of quantum layers
    pub quantum_layers: Vec<QuantumLayerConfig>,
    /// Data encoding method
    pub data_encoding: DataEncodingMethod,
    /// Measurement strategy
    pub measurement_strategy: MeasurementStrategy,
    /// Classical post-processing layers
    pub classical_layers: Vec<usize>,
    /// Training parameters
    pub training_config: QuantumTrainingConfig<F>,
}
/// Parameter configuration for quantum layers
#[derive(Debug, Clone)]
pub struct ParameterConfig {
    /// Number of parameters
    pub num_parameters: usize,
    /// Initialization strategy
    pub initialization: ParameterInitialization,
    /// Parameter bounds
    pub bounds: Option<(f64, f64)>,
}
/// Results from quantum variational inference
#[derive(Debug, Clone)]
pub struct QuantumVariationalResult<F> {
    pub latent_variables: Array2<F>,
    pub variational_params: QuantumVariationalParams<F>,
    pub final_elbo: F,
    pub converged: bool,
    pub num_iterations: usize,
}
/// Quantum PCA configuration
#[derive(Debug, Clone)]
pub struct QuantumPCAConfig<F> {
    /// Number of principal components to estimate
    pub num_components: usize,
    /// Quantum matrix exponentiation precision
    pub matrix_exp_precision: F,
    /// Use variational quantum PCA
    pub use_variational: bool,
    /// Block encoding parameters
    pub block_encoding: BlockEncodingConfig<F>,
}
/// Tensor network results
#[derive(Debug, Clone)]
pub struct TensorNetworkResults<F> {
    /// Compressed representation
    pub compressed_tensors: Vec<Array3<F>>,
    /// Compression ratio achieved
    pub compression_ratio: F,
    /// Reconstruction fidelity
    pub reconstruction_fidelity: F,
    /// Bond dimensions used
    pub bond_dimensions: Array1<usize>,
}
/// Block encoding configuration
#[derive(Debug, Clone)]
pub struct BlockEncodingConfig<F> {
    /// Encoding precision
    pub precision: F,
    /// Subnormalization factor
    pub alpha: F,
    /// Number of ancilla qubits
    pub ancilla_qubits: usize,
}
/// Configuration for quantum-inspired statistical methods
#[derive(Debug, Clone)]
pub struct QuantumConfig<F> {
    /// Number of qubits for quantum simulation
    pub num_qubits: usize,
    /// Quantum circuit depth
    pub circuit_depth: usize,
    /// Quantum amplitude estimation settings
    pub qae_config: QuantumAmplitudeEstimationConfig<F>,
    /// Quantum PCA settings
    pub qpca_config: QuantumPCAConfig<F>,
    /// Quantum SVM settings
    pub qsvm_config: QuantumSVMConfig<F>,
    /// Quantum clustering settings
    pub qclustering_config: QuantumClusteringConfig<F>,
    /// Variational quantum eigensolver settings
    pub vqe_config: VQEConfig<F>,
    /// Tensor network settings
    pub tensor_network_config: TensorNetworkConfig<F>,
    /// Quantum neural network settings
    pub qnn_config: QuantumNeuralNetworkConfig<F>,
    /// Noise model for realistic quantum simulation
    pub noise_model: NoiseModel<F>,
}
/// Classical optimizers for VQE
#[derive(Debug, Clone, Copy)]
pub enum ClassicalOptimizer {
    COBYLA,
    SPSA,
    AdamOptimizer,
    LBFGSOptimizer,
    GradientDescent,
    EvolutionaryOptimizer,
}
/// Types of quantum layers
#[derive(Debug, Clone)]
pub enum QuantumLayerType {
    /// Parameterized rotation layer
    RotationLayer { axes: Vec<RotationAxis> },
    /// Entangling layer
    EntanglingLayer { entanglement: EntanglementType },
    /// Measurement layer
    MeasurementLayer { basis: MeasurementBasis },
    /// Custom layer
    CustomLayer { description: String },
}
/// Quantum cache for performance optimization
struct QuantumCache<F> {
    /// Cached quantum states
    quantum_states: HashMap<String, Array2<F>>,
    /// Cached circuit compilations
    compiled_circuits: HashMap<String, Vec<u8>>,
    /// Cached kernel matrices
    kernel_matrices: HashMap<String, Array2<F>>,
}
/// Noise model for quantum simulation
#[derive(Debug, Clone)]
pub struct NoiseModel<F> {
    /// Gate error rates
    pub gate_errors: HashMap<String, F>,
    /// Decoherence times
    pub decoherence_times: DecoherenceConfig<F>,
    /// Readout errors
    pub readout_errors: F,
    /// Enable/disable noise simulation
    pub enable_noise: bool,
}
/// Measurement strategies for quantum neural networks
#[derive(Debug, Clone)]
pub enum MeasurementStrategy {
    /// Expectation values of Pauli operators
    PauliExpectation { operators: Vec<String> },
    /// Computational basis measurement
    ComputationalBasis,
    /// Custom measurement
    Custom { description: String },
}
/// Quantum amplitude estimation results
#[derive(Debug, Clone)]
pub struct QAEResults<F> {
    /// Estimated amplitude
    pub amplitude: F,
    /// Confidence interval
    pub confidence_interval: (F, F),
    /// Number of oracle calls
    pub oracle_calls: usize,
    /// Accuracy achieved
    pub accuracy: F,
}
/// Quantum measurement basis
#[derive(Debug, Clone, Copy)]
pub enum QuantumMeasurementBasis {
    Computational,
    Pauli,
    Bell,
    Custom,
}
/// Entanglement patterns for quantum circuits
#[derive(Debug, Clone, Copy)]
pub enum EntanglementType {
    Linear,
    Circular,
    Full,
    Pairwise,
    Custom,
}
/// Quantum clustering results
#[derive(Debug, Clone)]
pub struct QClusteringResults<F> {
    /// Cluster assignments
    pub cluster_labels: Array1<usize>,
    /// Cluster centers
    pub cluster_centers: Array2<F>,
    /// Cluster quality metrics
    pub quality_metrics: ClusteringQualityMetrics<F>,
    /// Quantum energy of final state
    pub final_energy: F,
}
/// Rotation axes for parameterized gates
#[derive(Debug, Clone, Copy)]
pub enum RotationAxis {
    X,
    Y,
    Z,
    Arbitrary(f64, f64, f64),
}
/// Variational quantum eigensolver configuration
#[derive(Debug, Clone)]
pub struct VQEConfig<F> {
    /// Ansatz type for variational circuit
    pub ansatz_type: VQEAnsatz,
    /// Optimizer for classical optimization loop
    pub optimizer: ClassicalOptimizer,
    /// Convergence tolerance
    pub tolerance: F,
    /// Maximum optimization iterations
    pub max_iterations: usize,
    /// Number of measurement shots
    pub measurement_shots: usize,
}
/// Tensor network configuration
#[derive(Debug, Clone)]
pub struct TensorNetworkConfig<F> {
    /// Tensor network type
    pub network_type: TensorNetworkType,
    /// Maximum bond dimension
    pub max_bond_dim: usize,
    /// Truncation threshold
    pub truncation_threshold: F,
    /// Use GPU acceleration for tensor operations
    pub use_gpu: bool,
    /// Contraction strategy
    pub contraction_strategy: ContractionStrategy,
}
/// Tensor network types
#[derive(Debug, Clone, Copy)]
pub enum TensorNetworkType {
    /// Matrix Product State
    MPS,
    /// Matrix Product Operator
    MPO,
    /// Tree Tensor Network
    TTN,
    /// Projected Entangled Pair State
    PEPS,
    /// Multi-scale Entanglement Renormalization Ansatz
    MERA,
}
/// Quantum feature map types
#[derive(Debug, Clone)]
pub enum QuantumFeatureMap {
    /// Z-feature map
    ZFeatureMap { repetitions: usize },
    /// ZZ-feature map
    ZZFeatureMap {
        repetitions: usize,
        entanglement: EntanglementType,
    },
    /// Pauli feature map
    PauliFeatureMap { pauli_strings: Vec<String> },
    /// Custom feature map
    Custom { circuit_description: String },
}
/// Quantum training configuration
#[derive(Debug, Clone)]
pub struct QuantumTrainingConfig<F> {
    /// Learning rate
    pub learning_rate: F,
    /// Number of epochs
    pub epochs: usize,
    /// Batch size
    pub batchsize: usize,
    /// Parameter shift rule for gradients
    pub use_parameter_shift: bool,
    /// Regularization strength
    pub regularization: F,
}
/// VQE results
#[derive(Debug, Clone)]
pub struct VQEResults<F> {
    /// Minimum eigenvalue found
    pub min_eigenvalue: F,
    /// Optimal parameters
    pub optimal_parameters: Array1<F>,
    /// Convergence history
    pub convergence_history: Array1<F>,
    /// Number of iterations
    pub iterations: usize,
    /// Final gradient norm
    pub gradient_norm: F,
}
/// Parameter initialization strategies
#[derive(Debug, Clone, Copy)]
pub enum ParameterInitialization {
    Random,
    Zeros,
    Xavier,
    He,
    Custom(f64),
}
/// Annealing schedule types
#[derive(Debug, Clone)]
pub enum AnnealingSchedule<F> {
    Linear { duration: F },
    Exponential { decay_rate: F },
    Polynomial { power: F },
    Custom { schedule_points: Vec<(F, F)> },
}
/// Quantum SVM configuration
#[derive(Debug, Clone)]
pub struct QuantumSVMConfig<F> {
    /// Quantum kernel type
    pub kernel_type: QuantumKernelType,
    /// Feature map configuration
    pub feature_map: QuantumFeatureMap,
    /// Regularization parameter
    pub c_parameter: F,
    /// Use variational quantum classification
    pub use_vqc: bool,
    /// Number of ansatz layers
    pub ansatz_layers: usize,
}
/// Quantum clustering configuration
#[derive(Debug, Clone)]
pub struct QuantumClusteringConfig<F> {
    /// Clustering algorithm type
    pub algorithm: QuantumClusteringAlgorithm,
    /// Number of clusters
    pub num_clusters: usize,
    /// Quantum annealing parameters
    pub annealing_config: QuantumAnnealingConfig<F>,
    /// Use quantum approximate optimization algorithm
    pub use_qaoa: bool,
}
/// Results from quantum-inspired analysis
#[derive(Debug, Clone)]
pub struct QuantumResults<F> {
    /// Quantum amplitude estimation results
    pub qae_results: Option<QAEResults<F>>,
    /// Quantum PCA results
    pub qpca_results: Option<QPCAResults<F>>,
    /// Quantum SVM results
    pub qsvm_results: Option<QSVMResults<F>>,
    /// Quantum clustering results
    pub qclustering_results: Option<QClusteringResults<F>>,
    /// VQE results
    pub vqe_results: Option<VQEResults<F>>,
    /// Tensor network results
    pub tensor_results: Option<TensorNetworkResults<F>>,
    /// Quantum neural network results
    pub qnn_results: Option<QNNResults<F>>,
    /// Performance metrics
    pub performance: QuantumPerformanceMetrics,
}
/// Quantum PCA results
#[derive(Debug, Clone)]
pub struct QPCAResults<F> {
    /// Estimated eigenvalues
    pub eigenvalues: Array1<F>,
    /// Estimated eigenvectors
    pub eigenvectors: Array2<F>,
    /// Explained variance ratio
    pub explained_variance_ratio: Array1<F>,
    /// Reconstruction error
    pub reconstruction_error: F,
}
/// Statistical methods named after quantum algorithms, computed on the CPU
///
/// Nothing here runs on, or is faster than with, quantum hardware. Each method says what it
/// computes: a classical method for the same problem, or the state vector of a small circuit.
/// The settings of [`QuantumConfig`] about hardware, such as shots, ancilla qubits and noise, have
/// no effect.
pub struct AdvancedQuantumAnalyzer<F> {
    /// Quantum-inspired configuration
    pub(super) config: QuantumConfig<F>,
    /// Quantum state cache
    cache: QuantumCache<F>,
    /// Performance metrics
    performance: QuantumPerformanceMetrics,
    _phantom: PhantomData<F>,
}
impl<F> AdvancedQuantumAnalyzer<F>
where
    F: Float
        + NumCast
        + SimdUnifiedOps
        + One
        + Zero
        + PartialOrd
        + Copy
        + Send
        + Sync
        + std::fmt::Display
        + std::iter::Sum<F>,
{
    /// Create new quantum-inspired statistical analyzer
    pub fn new(config: QuantumConfig<F>) -> Self {
        let cache = QuantumCache {
            quantum_states: HashMap::new(),
            compiled_circuits: HashMap::new(),
            kernel_matrices: HashMap::new(),
        };
        let performance = QuantumPerformanceMetrics {
            circuit_times: HashMap::new(),
            quantum_memory_usage: 0,
            gate_counts: HashMap::new(),
            fidelities: HashMap::new(),
            quantum_advantage: QuantumAdvantageMetrics {
                speedup_factor: 1.0,
                memory_advantage: 1.0,
                quality_improvement: 1.0,
                resource_efficiency: 1.0,
            },
        };
        Self {
            config,
            cache,
            performance: QuantumPerformanceMetrics {
                circuit_times: HashMap::new(),
                quantum_memory_usage: 0,
                gate_counts: HashMap::new(),
                fidelities: HashMap::new(),
                quantum_advantage: QuantumAdvantageMetrics {
                    speedup_factor: 1.0,
                    memory_advantage: 1.0,
                    quality_improvement: 1.0,
                    resource_efficiency: 1.0,
                },
            },
            _phantom: PhantomData,
        }
    }
    /// The analyses that need no labels, as far as the configuration asks for them
    ///
    /// `qsvm_results` and `qnn_results` are always `None`: a classifier needs labels, see
    /// [`quantum_ensemble_learning`](Self::quantum_ensemble_learning). The others are
    ///
    /// - `qae_results`: the mean of the entries, scaled to the range from 0 to 1, which is what
    ///   amplitude estimation finds, here from all entries. `confidence_interval` has the level
    ///   95 %, `accuracy` is half of its width, and `oracle_calls` the number of entries.
    /// - `qpca_results`: the principal components by the covariance matrix.
    ///   `reconstruction_error` is the mean square of what they leave.
    /// - `qclustering_results`: k-means with ten starts, and indices computed from the clusters.
    ///   `final_energy` is the sum of the squared distances to the centers, and the coherence
    ///   zero, as there is no quantum state.
    /// - `vqe_results`: the smallest eigenvalue of the covariance matrix by a variational
    ///   eigensolver with the state vector of a circuit of `RY` and controlled `Z` gates. Each
    ///   sweep minimizes over one angle after the other, whatever `optimizer` is. As in every
    ///   variational method, the result can be above the eigenvalue.
    /// - `tensor_results`: the matrix product state of the entries in row-major order, padded
    ///   with zeros to a power of two. `compression_ratio` is the number of its parameters by the
    ///   number of entries, and can be above 1.
    ///
    /// # Errors
    ///
    /// For fewer than two samples, entries that are not finite, more features than `num_qubits`
    /// qubits have states, more clusters than samples, other algorithms than `QuantumKMeans`, and
    /// other networks than `MPS`.
    pub fn analyze_quantum(&mut self, data: &ArrayView2<F>) -> StatsResult<QuantumResults<F>> {
        checkarray_finite(data, "data")?;
        let (n_samples_, n_features) = data.dim();
        if n_samples_ < 2 {
            return Err(StatsError::InvalidArgument(
                "Need at least 2 samples for quantum analysis".to_string(),
            ));
        }
        if u32::try_from(self.config.num_qubits)
            .ok()
            .and_then(|qubits| 1usize.checked_shl(qubits))
            .is_some_and(|states| n_features > states)
        {
            return Err(StatsError::InvalidArgument(format!(
                "{n_features} features need more than {} qubits",
                self.config.num_qubits
            )));
        }
        let start_time = std::time::Instant::now();
        let qae_results = if self.config.qae_config.evaluation_qubits > 0 {
            Some(self.quantum_amplitude_estimation(data)?)
        } else {
            None
        };
        let qpca_results = if self.config.qpca_config.num_components > 0 {
            Some(self.quantum_pca(data)?)
        } else {
            None
        };
        let qclustering_results = if self.config.qclustering_config.num_clusters > 0 {
            Some(self.quantum_clustering(data)?)
        } else {
            None
        };
        let vqe_results = if matches!(
            self.config.vqe_config.ansatz_type,
            VQEAnsatz::HardwareEfficient { .. }
        ) {
            Some(self.variational_quantum_eigensolver(data)?)
        } else {
            None
        };
        let tensor_results = if self.config.tensor_network_config.max_bond_dim > 0 {
            Some(self.tensor_network_analysis(data)?)
        } else {
            None
        };
        let elapsed = start_time.elapsed();
        self.performance
            .circuit_times
            .insert("total_analysis".to_string(), elapsed.as_secs_f64());
        Ok(QuantumResults {
            qae_results,
            qpca_results,
            qsvm_results: None,
            qclustering_results,
            vqe_results,
            tensor_results,
            qnn_results: None,
            performance: self.performance.clone(),
        })
    }
    /// Mean of the entries, scaled to the range from 0 to 1
    pub(super) fn quantum_amplitude_estimation(
        &mut self,
        data: &ArrayView2<F>,
    ) -> StatsResult<QAEResults<F>> {
        let data = to_f64(data);
        let low = data.iter().copied().fold(f64::INFINITY, f64::min);
        let high = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = if high > low { high - low } else { 1.0 };
        let (mean, error, n) = algorithms::mean_and_error(data.iter().map(|v| (v - low) / range));
        // 97.5 % quantile of the normal distribution
        let accuracy = 1.959963984540054 * error;
        Ok(QAEResults {
            amplitude: const_f64(mean),
            confidence_interval: (const_f64(mean - accuracy), const_f64(mean + accuracy)),
            oracle_calls: n,
            accuracy: const_f64(accuracy),
        })
    }
    /// Principal component analysis
    pub(super) fn quantum_pca(&mut self, data: &ArrayView2<F>) -> StatsResult<QPCAResults<F>> {
        let count = self.config.qpca_config.num_components.min(data.ncols());
        let found = algorithms::principal_components(&to_f64(data), count)?;
        Ok(QPCAResults {
            eigenvalues: found.variances.mapv(const_f64),
            eigenvectors: found.vectors.mapv(const_f64),
            explained_variance_ratio: found.ratios.mapv(const_f64),
            reconstruction_error: const_f64(found.residual),
        })
    }
    /// k-means clustering
    fn quantum_clustering(&mut self, data: &ArrayView2<F>) -> StatsResult<QClusteringResults<F>> {
        let config = &self.config.qclustering_config;
        if !matches!(config.algorithm, QuantumClusteringAlgorithm::QuantumKMeans) {
            return Err(StatsError::NotImplementedError(format!(
                "{:?}: only QuantumKMeans is available",
                config.algorithm
            )));
        }
        let data = to_f64(data);
        let clusters = algorithms::k_means(&data, config.num_clusters, 10)?;
        let (silhouette, calinski, davies) = algorithms::cluster_quality(&data, &clusters);
        Ok(QClusteringResults {
            quality_metrics: ClusteringQualityMetrics {
                silhouette_score: const_f64(silhouette),
                calinski_harabasz_index: const_f64(calinski),
                davies_bouldin_index: const_f64(davies),
                quantum_coherence: F::zero(),
            },
            final_energy: const_f64(clusters.energy),
            cluster_labels: clusters.labels,
            cluster_centers: clusters.centers.mapv(const_f64),
        })
    }
    /// Variational eigensolver for the smallest eigenvalue of the covariance matrix
    fn variational_quantum_eigensolver(
        &mut self,
        data: &ArrayView2<F>,
    ) -> StatsResult<VQEResults<F>> {
        let config = &self.config.vqe_config;
        let VQEAnsatz::HardwareEfficient { layers } = config.ansatz_type else {
            return Err(StatsError::NotImplementedError(
                "Only the HardwareEfficient ansatz is available".to_string(),
            ));
        };
        let found = algorithms::variational_eigensolver(
            &algorithms::covariance(&to_f64(data)),
            layers,
            config.max_iterations,
            config.tolerance.to_f64().unwrap_or(0.0),
        );
        Ok(VQEResults {
            min_eigenvalue: const_f64(found.energy),
            optimal_parameters: found.angles.iter().map(|&a| const_f64(a)).collect(),
            iterations: found.history.len(),
            convergence_history: found.history.iter().map(|&e| const_f64(e)).collect(),
            gradient_norm: const_f64(found.gradient_norm),
        })
    }
    /// Matrix product state of the data
    fn tensor_network_analysis(
        &mut self,
        data: &ArrayView2<F>,
    ) -> StatsResult<TensorNetworkResults<F>> {
        let config = &self.config.tensor_network_config;
        if !matches!(config.network_type, TensorNetworkType::MPS) {
            return Err(StatsError::NotImplementedError(format!(
                "{:?}: only MPS is available",
                config.network_type
            )));
        }
        let values: Vec<f64> = to_f64(data).iter().copied().collect();
        let train = algorithms::tensor_train(
            &values,
            config.max_bond_dim,
            config.truncation_threshold.to_f64().unwrap_or(0.0),
        )?;
        let stored: usize = train.tensors.iter().map(|t| t.len()).sum();
        Ok(TensorNetworkResults {
            compression_ratio: const_f64(stored as f64 / values.len() as f64),
            reconstruction_fidelity: const_f64(train.fidelity),
            bond_dimensions: train.tensors.iter().map(|t| t.dim().1).collect(),
            compressed_tensors: train.tensors.iter().map(|t| t.mapv(const_f64)).collect(),
        })
    }
    /// Evaluate a kernel between two data points
    ///
    /// - `FidelityKernel`: the fidelity `(x·y)² / (|x|² |y|²)` of the states whose amplitudes are
    ///   the vectors, and 0 for a vector of zeros
    /// - `SwapTestKernel`: the probability `(1 + fidelity) / 2` of the result 0 of the swap test
    ///   of these states
    /// - `ProjectedKernel`: `exp(-|x - y|²)`
    /// - `QuantumFeatureKernel`: `exp(x·y / n)` for vectors of the length `n`
    pub fn quantum_kernel(
        &self,
        x1: &ArrayView1<F>,
        x2: &ArrayView1<F>,
        kernel_type: QuantumKernelType,
    ) -> StatsResult<F> {
        checkarray_finite(&x1.to_owned().view(), "x1")?;
        checkarray_finite(&x2.to_owned().view(), "x2")?;
        if x1.len() != x2.len() {
            return Err(StatsError::DimensionMismatch(
                "Input vectors must have same dimension".to_string(),
            ));
        }
        match kernel_type {
            QuantumKernelType::FidelityKernel => {
                let dot_product = F::simd_dot(x1, x2);
                let norm1 = F::simd_norm(x1);
                let norm2 = F::simd_norm(x2);
                if norm1 == F::zero() || norm2 == F::zero() {
                    Ok(F::zero())
                } else {
                    let normalized_dot = dot_product / (norm1 * norm2);
                    Ok(normalized_dot * normalized_dot)
                }
            }
            QuantumKernelType::ProjectedKernel => {
                let diff_norm = F::simd_norm(&(x1.to_owned() - x2.to_owned()).view());
                Ok((-diff_norm * diff_norm).exp())
            }
            QuantumKernelType::QuantumFeatureKernel => {
                let feature_overlap = F::simd_dot(x1, x2);
                Ok((feature_overlap
                    / F::from(x1.len()).expect("Failed to convert length to float"))
                .exp())
            }
            QuantumKernelType::SwapTestKernel => {
                let fidelity = self.quantum_kernel(x1, x2, QuantumKernelType::FidelityKernel)?;
                Ok((F::one() + fidelity) / const_f64::<F>(2.0))
            }
        }
    }
    /// Minimize a function by simulated annealing
    ///
    /// This is the classical method, with normally distributed steps. The configuration is
    /// `qclustering_config.annealing_config`: `num_runs` is the number of sweeps over the
    /// coordinates, and the temperature falls from the second value of `temperature_range` to the
    /// first one as `annealing_schedule` says. For `t` from 0 to 1, and `T₀` and `T₁` at the
    /// start and the end, that is `T₀ + (T₁ - T₀) t` for `Linear` with any duration,
    /// `T₁ + (T₀ - T₁) exp(-rate t)`, `T₁ + (T₀ - T₁) (1 - t)^power`, or the interpolation of the
    /// points `(t, T)`. Returns the best state that was seen.
    ///
    /// # Errors
    ///
    /// For an initial state that is not finite, temperatures that are not positive, and if
    /// `use_simulated_fallback` is false, as there is no quantum annealer.
    pub fn quantum_annealing(
        &mut self,
        objective_function: &dyn Fn(&ArrayView1<F>) -> F,
        initial_state: &ArrayView1<F>,
    ) -> StatsResult<Array1<F>> {
        checkarray_finite(&initial_state.to_owned().view(), "initial_state")?;
        let config = &self.config.qclustering_config.annealing_config;
        if !config.use_simulated_fallback {
            return Err(StatsError::NotImplementedError(
                "There is no quantum annealer: allow simulated annealing by use_simulated_fallback"
                    .to_string(),
            ));
        }
        let float = |v: F| v.to_f64().unwrap_or(f64::NAN);
        let range = (
            float(config.temperature_range.0),
            float(config.temperature_range.1),
        );
        let schedule = match &config.annealing_schedule {
            AnnealingSchedule::Linear { duration } => AnnealingSchedule::Linear {
                duration: float(*duration),
            },
            AnnealingSchedule::Exponential { decay_rate } => AnnealingSchedule::Exponential {
                decay_rate: float(*decay_rate),
            },
            AnnealingSchedule::Polynomial { power } => AnnealingSchedule::Polynomial {
                power: float(*power),
            },
            AnnealingSchedule::Custom { schedule_points } => AnnealingSchedule::Custom {
                schedule_points: schedule_points
                    .iter()
                    .map(|&(t, temperature)| (float(t), float(temperature)))
                    .collect(),
            },
        };
        let mut temperatures = vec![range.0, range.1];
        if let AnnealingSchedule::Custom { schedule_points } = &schedule {
            temperatures.extend(schedule_points.iter().map(|(_, temperature)| temperature));
        }
        if temperatures.iter().any(|t| t.is_nan() || *t <= 0.0) {
            return Err(StatsError::InvalidArgument(
                "The temperatures must be positive".to_string(),
            ));
        }
        let best = algorithms::simulated_annealing(
            |state| float(objective_function(&state.mapv(const_f64::<F>).view())),
            initial_state.mapv(float),
            config.num_runs,
            &schedule,
            range,
        )?;
        Ok(best.mapv(const_f64))
    }
}
/// Advanced-advanced quantum-inspired methods extension
impl<F> AdvancedQuantumAnalyzer<F>
where
    F: Float
        + NumCast
        + SimdUnifiedOps
        + One
        + Zero
        + PartialOrd
        + Copy
        + Send
        + Sync
        + std::fmt::Display
        + std::iter::Sum<F>
        + scirs2_core::ndarray::ScalarOperand,
{
    /// Integral over a box from randomised quasi-Monte Carlo points
    ///
    /// This is a classical computation: the mean of the function at the points of a
    /// randomly scrambled Sobol' sequence. `variance` is the sample variance of the
    /// function over the box, `convergence_rate` is `1 / sqrt(n)`, and
    /// `quantum_speedup` is the ratio `sqrt(n)` of the error orders `1 / sqrt(n)` of
    /// plain Monte Carlo and `1 / n` of amplitude estimation, not a measured time.
    pub fn quantum_monte_carlo_integration(
        &mut self,
        function: impl Fn(&[F]) -> F + Sync,
        bounds: &[(F, F)],
        num_samples: usize,
    ) -> StatsResult<QuantumMonteCarloResult<F>> {
        if num_samples < 2 {
            return Err(StatsError::InvalidArgument(
                "at least two samples are necessary".to_string(),
            ));
        }
        let _samples = self.generate_quantum_samples(bounds, num_samples)?;
        let values: Vec<F> = _samples
            .outer_iter()
            .into_par_iter()
            .map(|sample| function(&sample.to_vec()))
            .collect();
        let integral_estimate = self.compute_quantum_integral(&values, bounds)?;
        let mean = values.iter().copied().sum::<F>()
            / F::from(num_samples).expect("Failed to convert length to float");
        let variance = self.compute_quantum_variance(&values, mean)?;
        let quantum_speedup =
            F::from((num_samples as f64).sqrt()).expect("Failed to convert to float");
        Ok(QuantumMonteCarloResult {
            integral_estimate,
            variance,
            num_samples,
            quantum_speedup,
            convergence_rate: F::from(1.0 / (num_samples as f64).sqrt())
                .expect("Failed to convert convergence rate to float"),
        })
    }
    /// Randomly scrambled Sobol' points in the box
    fn generate_quantum_samples(
        &self,
        bounds: &[(F, F)],
        num_samples: usize,
    ) -> StatsResult<Array2<F>> {
        let mut net = DigitalNet::sobol(bounds.len())
            .map_err(|e| StatsError::InvalidArgument(e.to_string()))?;
        net.scramble(&mut scirs2_core::random::thread_rng());
        Ok(Array2::from_shape_fn(
            (num_samples, bounds.len()),
            |(i, j)| {
                let (lower, upper) = bounds[j];
                let u = digits_to_unit(net.digits(i as u64, j));
                lower + (upper - lower) * F::from(u).expect("Failed to convert to float")
            },
        ))
    }
    /// Compute quantum-enhanced integral estimate
    fn compute_quantum_integral(&self, values: &[F], bounds: &[(F, F)]) -> StatsResult<F> {
        let volume = bounds
            .iter()
            .map(|(lower, upper)| *upper - *lower)
            .fold(F::one(), |acc, x| acc * x);
        let mean_value = values.iter().copied().sum::<F>()
            / F::from(values.len()).expect("Failed to convert length to float");
        Ok(volume * mean_value)
    }
    /// Sample variance of the values
    fn compute_quantum_variance(&self, values: &[F], mean: F) -> StatsResult<F> {
        let n = F::from(values.len()).expect("Failed to convert length to float");
        Ok(values.iter().map(|&x| (x - mean) * (x - mean)).sum::<F>() / (n - F::one()))
    }
    /// Mean-field variational inference for a linear model with latent variables
    ///
    /// The model is `x = m + Wᵀ z + ε` with standard normal latent variables `z` and loadings
    /// `W`, the mean `m` of the samples, and noise whose variance maximizes the bound; for its
    /// principal subspace see Bishop, "Variational principal components" (1999). The result has
    /// the posterior means of `z` for every sample, the means and the logarithms of the variances
    /// of `W` with one row for each latent variable, and the evidence lower bound. Iterations end
    /// after `vqe_config.max_iterations`, or when the bound grows by less than
    /// `vqe_config.tolerance` times itself.
    ///
    /// # Errors
    ///
    /// For data that are constant or not finite, and for no latent variables.
    pub fn quantum_variational_inference(
        &mut self,
        data: &ArrayView2<F>,
        num_latent_variables: usize,
    ) -> StatsResult<QuantumVariationalResult<F>> {
        checkarray_finite(data, "data")?;
        let config = &self.config.vqe_config;
        let found = algorithms::variational_factors(
            &to_f64(data),
            num_latent_variables,
            config.max_iterations,
            config.tolerance.to_f64().unwrap_or(0.0),
        )?;
        Ok(QuantumVariationalResult {
            latent_variables: found.latent.mapv(const_f64),
            variational_params: QuantumVariationalParams {
                means: found.means.mapv(const_f64),
                log_vars: found.variances.mapv(|v| const_f64(v.ln())),
            },
            final_elbo: const_f64(found.bounds.last().copied().unwrap_or(f64::NEG_INFINITY)),
            converged: found.converged,
            num_iterations: found.bounds.len(),
        })
    }
    /// Train an ensemble of classifiers for the labels 0 and 1
    ///
    /// Each model is the circuit that turns one qubit for each feature `x` by `RY(x θ + φ)` and
    /// takes the mean of `⟨Z⟩`, which is computed by its formula `mean(cos(x θ + φ))`. The models
    /// start at random parameters and are trained with all samples for the squared error; a
    /// prediction above 0.5 stands for the label 1. `circuit_params` has all `θ`, then all `φ`.
    ///
    /// The weight of a model and its `training_fidelity` are its accuracy, the weights with the
    /// sum 1. `predictions` are the weighted means, `uncertainties` the standard deviations
    /// between the models, `ensemble_accuracy` is the accuracy of the predictions for the
    /// training data, and `quantum_diversity` the mean share of samples to which two models give
    /// different labels.
    ///
    /// # Errors
    ///
    /// For no models or samples, data that are not finite, and labels other than 0 and 1.
    pub fn quantum_ensemble_learning(
        &mut self,
        data: &ArrayView2<F>,
        labels: &ArrayView1<F>,
        num_quantum_models: usize,
    ) -> StatsResult<QuantumEnsembleResult<F>> {
        checkarray_finite(data, "data")?;
        let n = data.nrows();
        if labels.len() != n {
            return Err(StatsError::DimensionMismatch(format!(
                "{} labels for {n} samples",
                labels.len()
            )));
        }
        if data.is_empty() || num_quantum_models == 0 {
            return Err(StatsError::InvalidArgument(
                "An ensemble needs samples, features and models".to_string(),
            ));
        }
        if labels.iter().any(|&l| l != F::zero() && l != F::one()) {
            return Err(StatsError::InvalidArgument(
                "The labels must be 0 or 1".to_string(),
            ));
        }
        let samples = to_f64(data);
        let targets = labels.mapv(|l| if l == F::zero() { 0.0 } else { 1.0 });
        let accuracy = |predictions: &ArrayView1<f64>| {
            let right = predictions.iter().zip(&targets);
            right.filter(|(p, t)| (**p > 0.5) == (**t > 0.5)).count() as f64 / n as f64
        };
        let mut random = scirs2_core::random::thread_rng();
        let mut outputs = Array2::<f64>::zeros((num_quantum_models, n));
        let mut weights = Array1::<f64>::zeros(num_quantum_models);
        for (mut output, weight) in outputs.outer_iter_mut().zip(&mut weights) {
            let mut params: Vec<f64> = (0..2 * samples.ncols())
                .map(|_| random.random_range(-1.5..1.5))
                .collect();
            algorithms::train_rotation_model(
                samples.view(),
                targets.view(),
                &mut params,
                300,
                0.05,
            );
            for (value, sample) in output.iter_mut().zip(samples.outer_iter()) {
                *value = algorithms::rotation_model(sample, &params);
            }
            *weight = accuracy(&output.view());
        }
        let total = weights.sum();
        if total > 0.0 {
            weights /= total;
        } else {
            weights.fill(1.0 / num_quantum_models as f64);
        }
        let predictions = weights.dot(&outputs);
        let mut different = 0usize;
        for a in 0..num_quantum_models {
            for b in 0..a {
                let pairs = outputs.row(a).into_iter().zip(outputs.row(b));
                different += pairs.filter(|(x, y)| (**x > 0.5) != (**y > 0.5)).count();
            }
        }
        let pairs = (num_quantum_models * (num_quantum_models - 1) / 2).max(1) * n;
        Ok(QuantumEnsembleResult {
            uncertainties: outputs
                .std_axis(scirs2_core::ndarray::Axis(0), 0.0)
                .mapv(const_f64),
            ensemble_accuracy: const_f64(accuracy(&predictions.view())),
            predictions: predictions.mapv(const_f64),
            model_weights: weights.mapv(const_f64),
            quantum_diversity: const_f64(different as f64 / pairs as f64),
        })
    }
    /// Get performance metrics
    pub fn get_performance_metrics(&self) -> &QuantumPerformanceMetrics {
        &self.performance
    }
    /// Update quantum configuration
    pub fn update_config(&mut self, config: QuantumConfig<F>) {
        self.config = config;
    }
}
impl<F: Float + NumCast + std::fmt::Display> AdvancedQuantumAnalyzer<F> {
    /// Not available: there is no quantum channel
    ///
    /// # Errors
    ///
    /// Always `NotImplementedError`. Without noise, teleportation does not change the data.
    pub fn quantum_teleportation_transfer(
        &mut self,
        _sourcedata: &ArrayView2<F>,
        _target_encoding: QuantumFeatureEncoding,
    ) -> StatsResult<Array2<F>> {
        Err(StatsError::NotImplementedError(
            "Quantum teleportation needs quantum hardware".to_string(),
        ))
    }
    /// Entanglement entropy of every pair of features, in nats
    ///
    /// For the features `a` and `b`, this is the entropy of entanglement of the state with the
    /// amplitudes `x_ij / |x|` of the matrix `x` with the columns `a` and `b`, between the sample
    /// and the qubit for the feature. It is 0 for features that are multiples of each other, also
    /// on the diagonal, and has its largest value `ln 2` for orthogonal ones of the same length.
    ///
    /// # Errors
    ///
    /// For data that are not finite.
    pub fn quantum_entanglement_correlation(
        &mut self,
        data: &ArrayView2<F>,
    ) -> StatsResult<Array2<F>> {
        checkarray_finite(data, "data")?;
        let data = to_f64(data);
        let d = data.ncols();
        Ok(Array2::from_shape_fn((d, d), |(i, j)| {
            let (i, j) = (i.min(j), i.max(j));
            if i == j {
                F::zero()
            } else {
                const_f64(algorithms::entanglement_entropy(
                    data.column(i),
                    data.column(j),
                ))
            }
        }))
    }
    /// Not available: the errors of values do not follow from syndromes of an unknown code
    ///
    /// # Errors
    ///
    /// Always `NotImplementedError`.
    pub fn quantum_error_correction(
        &mut self,
        _noisy_results: &ArrayView1<F>,
        _syndrome_measurements: &ArrayView1<F>,
    ) -> StatsResult<Array1<F>> {
        Err(StatsError::NotImplementedError(
            "Error correction needs the code to which the syndromes belong".to_string(),
        ))
    }
}
fn to_f64<F: Float>(data: &ArrayView2<F>) -> Array2<f64> {
    data.mapv(|v| v.to_f64().unwrap_or(f64::NAN))
}
/// Quantum layer configuration
#[derive(Debug, Clone)]
pub struct QuantumLayerConfig {
    /// Layer type
    pub layer_type: QuantumLayerType,
    /// Number of qubits in layer
    pub num_qubits: usize,
    /// Parameterization
    pub parameters: ParameterConfig,
}
/// Decoherence configuration
#[derive(Debug, Clone)]
pub struct DecoherenceConfig<F> {
    /// T1 relaxation time
    pub t1: F,
    /// T2 dephasing time
    pub t2: F,
    /// T2* inhomogeneous dephasing
    pub t2_star: F,
}
/// Quantum annealing configuration
#[derive(Debug, Clone)]
pub struct QuantumAnnealingConfig<F> {
    /// Annealing schedule
    pub annealing_schedule: AnnealingSchedule<F>,
    /// Number of annealing runs
    pub num_runs: usize,
    /// Temperature range
    pub temperature_range: (F, F),
    /// Use simulated annealing fallback
    pub use_simulated_fallback: bool,
}
/// Tensor contraction strategies
#[derive(Debug, Clone, Copy)]
pub enum ContractionStrategy {
    Optimal,
    Greedy,
    DynamicProgramming,
    BranchAndBound,
    Heuristic,
}
/// Measurement bases
#[derive(Debug, Clone, Copy)]
pub enum MeasurementBasis {
    Computational,
    Hadamard,
    Pauli(char),
    Custom,
}
/// Quantum neural network results
#[derive(Debug, Clone)]
pub struct QNNResults<F> {
    /// Trained model parameters
    pub model_parameters: Array1<F>,
    /// Training loss history
    pub loss_history: Array1<F>,
    /// Validation accuracy
    pub validation_accuracy: F,
    /// Quantum circuit depth
    pub circuit_depth: usize,
}
/// Quantum advantage metrics: always 1, as everything runs on the CPU
#[derive(Debug, Clone)]
pub struct QuantumAdvantageMetrics {
    /// Speedup over classical methods
    pub speedup_factor: f64,
    /// Memory advantage
    pub memory_advantage: f64,
    /// Quality improvement
    pub quality_improvement: f64,
    /// Resource efficiency
    pub resource_efficiency: f64,
}
/// Results from quantum Monte Carlo integration
#[derive(Debug, Clone)]
pub struct QuantumMonteCarloResult<F> {
    pub integral_estimate: F,
    pub variance: F,
    pub num_samples: usize,
    pub quantum_speedup: F,
    pub convergence_rate: F,
}
