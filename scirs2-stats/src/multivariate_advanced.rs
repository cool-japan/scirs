//! Configuration and result types of a combined multivariate analysis
//!
//! The analysis itself is not implemented: [`AdvancedMultivariateAnalysis::fit`] returns an error that
//! names the implementations that exist.

use crate::error::{StatsError, StatsResult};
use scirs2_core::ndarray::{Array1, Array2, Array3, ArrayView2};
use scirs2_core::numeric::{Float, NumCast, One, Zero};
use scirs2_core::simd_ops::SimdUnifiedOps;
use std::collections::HashMap;

/// What [`AdvancedMultivariateAnalysis::fit`] answers
const NOT_IMPLEMENTED: &str = "AdvancedMultivariateAnalysis computes nothing. Use what exists: \
     scirs2_transform::{PCA, NMF, UMAP, DiffusionMaps}; scirs2_signal::bss::ica; \
     scirs2_stats::multivariate::CanonicalCorrelationAnalysis; \
     scirs2_linalg::tensor_ops::{cp_als, tucker_hosvd} and scirs2_linalg::tensor_train; scirs2_cluster";

/// A combined multivariate analysis that is **not implemented**
///
/// [`fit`](Self::fit) always returns [`StatsError::NotImplementedError`]. Up to version 0.6.6 it
/// returned `Ok` with fixed values that had nothing to do with the data: the identity matrix as the
/// principal components, zeros as the t-SNE and UMAP embeddings, a cross-validation score of 0.85 and
/// a significance of 0.01 for every method. Results of those versions have to be computed again.
///
/// These implementations exist:
///
/// | Method | Implementation |
/// |---|---|
/// | PCA, NMF, UMAP, diffusion maps | `PCA`, `NMF`, `UMAP`, `DiffusionMaps` in the crate `scirs2-transform` |
/// | ICA | `bss::ica` in the crate `scirs2-signal` |
/// | Canonical correlation of two views | [`multivariate::CanonicalCorrelationAnalysis`](crate::multivariate::CanonicalCorrelationAnalysis) |
/// | CP and Tucker decomposition, tensor train | `tensor_ops::cp_als`, `tensor_ops::tucker_hosvd`, `tensor_train::tt_decomposition` in the crate `scirs2-linalg` |
/// | Clustering | the crate `scirs2-cluster` |
pub struct AdvancedMultivariateAnalysis<F> {
    /// Analysis configuration
    config: AdvancedMultivariateConfig<F>,
}

/// Configuration for advanced multivariate analysis
#[derive(Debug, Clone)]
pub struct AdvancedMultivariateConfig<F> {
    /// Dimensionality reduction methods to use
    pub methods: Vec<DimensionalityReductionMethod<F>>,
    /// Manifold learning configuration
    pub manifold_config: ManifoldConfig<F>,
    /// Tensor analysis configuration
    pub tensor_config: TensorConfig<F>,
    /// Clustering configuration
    pub clustering_config: ClusteringConfig<F>,
    /// Multi-view learning configuration
    pub multiview_config: MultiViewConfig<F>,
    /// Optimization settings
    pub optimization: OptimizationConfig,
    /// Validation settings
    pub validation: ValidationConfig<F>,
}

/// Advanced dimensionality reduction methods
#[derive(Debug, Clone)]
pub enum DimensionalityReductionMethod<F> {
    /// Enhanced PCA with advanced features
    AdvancedPCA {
        algorithm: PCAVariant,
        n_components: usize,
        regularization: Option<F>,
    },
    /// Independent Component Analysis
    ICA {
        _algorithm: ICAAlgorithm,
        n_components: usize,
        _max_iter: usize,
        tolerance: F,
    },
    /// Non-negative Matrix Factorization
    NMF {
        n_components: usize,
        regularization: F,
        max_iter: usize,
    },
    /// t-SNE for non-linear dimensionality reduction
    TSNE {
        n_components: usize,
        perplexity: F,
        early_exaggeration: F,
        learning_rate: F,
        max_iter: usize,
    },
    /// UMAP for scalable non-linear reduction
    UMAP {
        n_components: usize,
        n_neighbors: usize,
        min_dist: F,
        spread: F,
    },
    /// Diffusion Maps
    DiffusionMaps {
        n_components: usize,
        sigma: F,
        alpha: F,
    },
    /// Autoencoders for deep dimensionality reduction
    Autoencoder {
        layers: Vec<usize>,
        activation: ActivationFunction,
        regularization: F,
    },
    /// Variational Autoencoders
    VariationalAutoencoder {
        latent_dim: usize,
        encoder_layers: Vec<usize>,
        decoder_layers: Vec<usize>,
    },
}

/// PCA variants
#[derive(Debug, Clone, Copy)]
pub enum PCAVariant {
    Standard,
    Robust,
    Sparse,
    Kernel,
    Probabilistic,
    Bayesian,
}

/// ICA algorithms
#[derive(Debug, Clone, Copy)]
pub enum ICAAlgorithm {
    FastICA,
    InfoMax,
    JADE,
    ExtendedInfoMax,
}

/// Activation functions for neural networks
#[derive(Debug, Clone, Copy)]
pub enum ActivationFunction {
    ReLU,
    Sigmoid,
    Tanh,
    LeakyReLU,
    ELU,
    Swish,
}

/// Manifold learning configuration
#[derive(Debug, Clone)]
pub struct ManifoldConfig<F> {
    /// Intrinsic dimensionality estimation
    pub estimate_intrinsic_dim: bool,
    /// Neighborhood size for local methods
    pub neighborhoodsize: usize,
    /// Distance metric
    pub distance_metric: DistanceMetric,
    /// Manifold regularization parameter
    pub regularization: F,
    /// Enable adaptive neighborhoods
    pub adaptive_neighborhoods: bool,
}

/// Distance metrics for manifold learning
#[derive(Debug, Clone, Copy)]
pub enum DistanceMetric {
    Euclidean,
    Manhattan,
    Cosine,
    Correlation,
    Geodesic,
    DiffusionDistance,
}

/// Tensor analysis configuration
#[derive(Debug, Clone)]
pub struct TensorConfig<F> {
    /// Tensor decomposition methods
    pub decomposition_methods: Vec<TensorDecomposition<F>>,
    /// Tensor rank estimation
    pub estimate_rank: bool,
    /// Maximum tensor rank to consider
    pub max_rank: usize,
    /// Convergence tolerance
    pub tolerance: F,
    /// Maximum iterations
    pub max_iter: usize,
}

/// Tensor decomposition methods
#[derive(Debug, Clone)]
pub enum TensorDecomposition<F> {
    /// Canonical Polyadic (CP) decomposition
    CP {
        rank: usize,
        regularization: Option<F>,
    },
    /// Tucker decomposition
    Tucker { core_dims: Vec<usize> },
    /// Tensor PCA
    TensorPCA { n_components: usize },
    /// Higher-order SVD
    HOSVD { truncation_dims: Vec<usize> },
    /// Tensor Train decomposition
    TensorTrain { max_rank: usize },
}

/// Advanced clustering configuration
#[derive(Debug, Clone)]
pub struct ClusteringConfig<F> {
    /// Clustering algorithms to use
    pub algorithms: Vec<ClusteringAlgorithm<F>>,
    /// Number of clusters (None for automatic)
    pub n_clusters: Option<usize>,
    /// Cluster validation metrics
    pub validation_metrics: Vec<ClusterValidationMetric>,
    /// Density estimation
    pub density_estimation: bool,
}

/// Advanced clustering algorithms
#[derive(Debug, Clone)]
pub enum ClusteringAlgorithm<F> {
    /// Density-based clustering with automatic parameter selection
    AdaptiveDBSCAN { min_samples_: usize, xi: F },
    /// Hierarchical clustering with advanced linkage
    EnhancedHierarchical {
        linkage: LinkageCriterion,
        distance_threshold: Option<F>,
    },
    /// Spectral clustering with multiple kernels
    SpectralClustering {
        n_clusters: usize,
        kernel: KernelType<F>,
        gamma: F,
    },
    /// Gaussian Mixture Models with model selection
    GaussianMixture {
        n_components: usize,
        covariance_type: CovarianceType,
        regularization: F,
    },
    /// Mean shift clustering
    MeanShift { bandwidth: Option<F>, quantile: F },
    /// Affinity Propagation
    AffinityPropagation { damping: F, preference: Option<F> },
}

/// Linkage criteria for hierarchical clustering
#[derive(Debug, Clone, Copy)]
pub enum LinkageCriterion {
    Ward,
    Complete,
    Average,
    Single,
    WeightedAverage,
}

/// Kernel types for spectral methods
#[derive(Debug, Clone)]
pub enum KernelType<F> {
    RBF { gamma: F },
    Linear,
    Polynomial { degree: usize, gamma: F },
    Sigmoid { gamma: F, coef0: F },
    Precomputed,
}

/// Covariance types for mixture models
#[derive(Debug, Clone, Copy)]
pub enum CovarianceType {
    Full,
    Tied,
    Diag,
    Spherical,
}

/// Cluster validation metrics
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClusterValidationMetric {
    SilhouetteScore,
    CalinskiHarabasz,
    DaviesBouldin,
    AdjustedRandIndex,
    NormalizedMutualInfo,
    VMeasure,
}

/// Multi-view learning configuration
#[derive(Debug, Clone)]
pub struct MultiViewConfig<F> {
    /// Multi-view methods to apply
    pub methods: Vec<MultiViewMethod<F>>,
    /// View fusion strategy
    pub fusion_strategy: ViewFusionStrategy,
    /// Regularization parameters
    pub regularization: HashMap<String, F>,
}

/// Multi-view learning methods
#[derive(Debug, Clone)]
pub enum MultiViewMethod<F> {
    /// Canonical Correlation Analysis extensions
    MultiViewCCA {
        n_components: usize,
        regularization: F,
    },
    /// Multi-view PCA
    MultiViewPCA {
        n_components: usize,
        view_weights: Option<Array1<F>>,
    },
    /// Co-training approach
    CoTraining {
        base_learner: String,
        confidence_threshold: F,
    },
    /// Multi-view spectral clustering
    MultiViewSpectral {
        n_clusters: usize,
        view_weights: Option<Array1<F>>,
    },
}

/// View fusion strategies
#[derive(Debug, Clone, Copy)]
pub enum ViewFusionStrategy {
    Early,
    Late,
    Intermediate,
    Adaptive,
}

/// Optimization configuration
#[derive(Debug, Clone)]
pub struct OptimizationConfig {
    /// Use SIMD optimizations
    pub use_simd: bool,
    /// Use parallel processing
    pub use_parallel: bool,
    /// GPU acceleration
    pub use_gpu: bool,
    /// Memory usage strategy
    pub memory_strategy: MemoryStrategy,
    /// Numerical precision
    pub precision: f64,
}

/// Memory usage strategies
#[derive(Debug, Clone, Copy)]
pub enum MemoryStrategy {
    Conservative,
    Balanced,
    Aggressive,
    Streaming,
}

/// Validation configuration
#[derive(Debug, Clone)]
pub struct ValidationConfig<F> {
    /// Cross-validation folds
    pub cv_folds: usize,
    /// Validation metrics to compute
    pub metrics: Vec<ValidationMetric>,
    /// Bootstrap resampling
    pub bootstrap_samples: Option<usize>,
    /// Stability analysis
    pub stability_analysis: bool,
    /// Significance level for tests
    pub alpha: F,
}

/// Validation metrics
#[derive(Debug, Clone, Copy)]
pub enum ValidationMetric {
    ReconstructionError,
    ExplainedVariance,
    Stability,
    Trustworthiness,
    Continuity,
    NeighborhoodPreservation,
}

/// Multivariate model container
#[derive(Debug, Clone)]
pub enum MultivariateModel<F> {
    PCA(PCAModel<F>),
    ICA(ICAModel<F>),
    TSNE(TSNEModel<F>),
    UMAP(UMAPModel<F>),
    Tensor(TensorModel<F>),
    Manifold(ManifoldModel<F>),
    Clustering(ClusteringModel<F>),
    MultiView(MultiViewModel<F>),
}

/// PCA model results
#[derive(Debug, Clone)]
pub struct PCAModel<F> {
    pub components: Array2<F>,
    pub explained_variance: Array1<F>,
    pub explained_variance_ratio: Array1<F>,
    pub singular_values: Array1<F>,
    pub mean: Array1<F>,
    pub noise_variance: Option<F>,
}

/// ICA model results
#[derive(Debug, Clone)]
pub struct ICAModel<F> {
    pub components: Array2<F>,
    pub mixing_matrix: Array2<F>,
    pub sources: Array2<F>,
    pub mean: Array1<F>,
    pub convergence_info: ConvergenceInfo<F>,
}

/// t-SNE model results
#[derive(Debug, Clone)]
pub struct TSNEModel<F> {
    pub embedding: Array2<F>,
    pub kl_divergence: F,
    pub iterations: usize,
    pub perplexity: F,
}

/// UMAP model results
#[derive(Debug, Clone)]
pub struct UMAPModel<F> {
    pub embedding: Array2<F>,
    pub graph: SparseGraph<F>,
    pub params: UMAPParams<F>,
}

/// Sparse graph representation
#[derive(Debug, Clone)]
pub struct SparseGraph<F> {
    pub indices: Array2<usize>,
    pub weights: Array1<F>,
    pub n_vertices: usize,
}

/// UMAP parameters
#[derive(Debug, Clone)]
pub struct UMAPParams<F> {
    pub n_neighbors: usize,
    pub min_dist: F,
    pub spread: F,
    pub local_connectivity: F,
}

/// Tensor model results
#[derive(Debug, Clone)]
pub struct TensorModel<F> {
    pub decomposition_type: String,
    pub factors: Vec<Array2<F>>,
    pub core_tensor: Option<Array3<F>>,
    pub reconstruction_error: F,
    pub explained_variance: F,
}

/// Manifold model results
#[derive(Debug, Clone)]
pub struct ManifoldModel<F> {
    pub embedding: Array2<F>,
    pub intrinsic_dimension: Option<usize>,
    pub neighborhood_graph: SparseGraph<F>,
    pub geodesic_distances: Option<Array2<F>>,
}

/// Clustering model results
#[derive(Debug, Clone)]
pub struct ClusteringModel<F> {
    pub labels: Array1<usize>,
    pub cluster_centers: Option<Array2<F>>,
    pub probabilities: Option<Array2<F>>,
    pub inertia: Option<F>,
    pub validation_scores: HashMap<ClusterValidationMetric, F>,
}

/// Multi-view model results
#[derive(Debug, Clone)]
pub struct MultiViewModel<F> {
    pub view_embeddings: Vec<Array2<F>>,
    pub shared_embedding: Array2<F>,
    pub view_weights: Array1<F>,
    pub correlation_scores: Array1<F>,
}

/// Convergence information
#[derive(Debug, Clone)]
pub struct ConvergenceInfo<F> {
    pub converged: bool,
    pub iterations: usize,
    pub final_error: F,
    pub error_history: Vec<F>,
}

/// Performance metrics
#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    pub computation_time: f64,
    pub memory_usage: usize,
    pub convergence_rate: f64,
    pub stability_score: f64,
}

/// Advanced-advanced analysis results
#[derive(Debug, Clone)]
pub struct AdvancedMultivariateResults<F> {
    /// Results from each method
    pub method_results: HashMap<String, MultivariateModel<F>>,
    /// Comparative analysis
    pub comparison: MethodComparison<F>,
    /// Validation results
    pub validation: ValidationResults<F>,
    /// Performance metrics
    pub performance: PerformanceMetrics,
    /// Recommendations
    pub recommendations: Vec<String>,
}

/// Method comparison results
#[derive(Debug, Clone)]
pub struct MethodComparison<F> {
    pub ranking: Vec<String>,
    pub scores: HashMap<String, F>,
    pub trade_offs: HashMap<String, TradeOffAnalysis<F>>,
}

/// Trade-off analysis
#[derive(Debug, Clone)]
pub struct TradeOffAnalysis<F> {
    pub accuracy: F,
    pub interpretability: F,
    pub computational_cost: F,
    pub scalability: F,
    pub robustness: F,
}

/// Validation results
#[derive(Debug, Clone)]
pub struct ValidationResults<F> {
    pub cross_validation_scores: HashMap<String, Array1<F>>,
    pub bootstrap_confidence_intervals: HashMap<String, (F, F)>,
    pub stability_scores: HashMap<String, F>,
    pub significance_tests: HashMap<String, F>,
}

impl<F> AdvancedMultivariateAnalysis<F>
where
    F: Float
        + NumCast
        + SimdUnifiedOps
        + Zero
        + One
        + PartialOrd
        + Copy
        + Send
        + Sync
        + std::fmt::Display
        + scirs2_core::ndarray::ScalarOperand,
{
    /// Keep a configuration. [`fit`](Self::fit) cannot carry it out.
    pub fn new(config: AdvancedMultivariateConfig<F>) -> Self {
        Self { config }
    }

    /// Not implemented: returns [`StatsError::NotImplementedError`] for every configuration and all data,
    /// with the names of the implementations that exist
    pub fn fit(&mut self, _data: &ArrayView2<F>) -> StatsResult<AdvancedMultivariateResults<F>> {
        Err(StatsError::not_implemented(NOT_IMPLEMENTED))
    }
}

impl<F> Default for AdvancedMultivariateConfig<F>
where
    F: Float + NumCast + Copy + std::fmt::Display,
{
    fn default() -> Self {
        Self {
            methods: vec![DimensionalityReductionMethod::AdvancedPCA {
                algorithm: PCAVariant::Standard,
                n_components: 2,
                regularization: None,
            }],
            manifold_config: ManifoldConfig {
                estimate_intrinsic_dim: true,
                neighborhoodsize: 10,
                distance_metric: DistanceMetric::Euclidean,
                regularization: F::from(0.01).expect("Failed to convert constant to float"),
                adaptive_neighborhoods: false,
            },
            tensor_config: TensorConfig {
                decomposition_methods: vec![],
                estimate_rank: true,
                max_rank: 10,
                tolerance: F::from(1e-6).expect("Failed to convert constant to float"),
                max_iter: 1000,
            },
            clustering_config: ClusteringConfig {
                algorithms: vec![],
                n_clusters: None,
                validation_metrics: vec![ClusterValidationMetric::SilhouetteScore],
                density_estimation: false,
            },
            multiview_config: MultiViewConfig {
                methods: vec![],
                fusion_strategy: ViewFusionStrategy::Late,
                regularization: HashMap::new(),
            },
            optimization: OptimizationConfig {
                use_simd: true,
                use_parallel: true,
                use_gpu: false,
                memory_strategy: MemoryStrategy::Balanced,
                precision: 1e-6,
            },
            validation: ValidationConfig {
                cv_folds: 5,
                metrics: vec![ValidationMetric::ReconstructionError],
                bootstrap_samples: Some(1000),
                stability_analysis: true,
                alpha: F::from(0.05).expect("Failed to convert constant to float"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    /// No numbers for data that nobody has looked at: every configuration is refused, and the message
    /// names an implementation for it
    #[test]
    fn test_fit_is_an_error_that_names_the_implementations() {
        let data = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.5]];
        let umap = DimensionalityReductionMethod::UMAP {
            n_components: 2,
            n_neighbors: 2,
            min_dist: 0.1,
            spread: 1.0,
        };
        let ica = DimensionalityReductionMethod::ICA {
            _algorithm: ICAAlgorithm::FastICA,
            n_components: 2,
            _max_iter: 100,
            tolerance: 1e-6,
        };
        let standard = AdvancedMultivariateConfig::default().methods;
        for (methods, name) in [
            (standard, "scirs2_transform::{PCA,"),
            (vec![umap], "UMAP"),
            (vec![ica], "scirs2_signal::bss::ica"),
            (vec![], "scirs2_cluster"),
        ] {
            let config = AdvancedMultivariateConfig {
                methods,
                ..Default::default()
            };
            match AdvancedMultivariateAnalysis::new(config).fit(&data.view()) {
                Err(StatsError::NotImplementedError(message)) => {
                    assert!(message.contains(name), "{name} is missing in: {message}")
                }
                other => panic!("an error was expected, got {other:?}"),
            }
        }
    }
}
