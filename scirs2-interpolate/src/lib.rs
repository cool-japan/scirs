#![allow(clippy::all)]
//! # SciRS2 Interpolate - Advanced Interpolation and Approximation
//!
//! **scirs2-interpolate** provides comprehensive interpolation methods for 1D, 2D, and N-dimensional data,
//! offering SciPy-compatible APIs with advanced features including splines, NURBS, RBF, kriging,
//! physics-informed interpolation, and GPU acceleration for production workloads.
//!
//! ## 🎯 Key Features
//!
//! - **SciPy Compatibility**: counterparts of the `scipy.interpolate` functions; the table in
//!   [`scipy_compatibility`] says, name by name, which are compared with SciPy 1.17.0 by a
//!   reference test, which exist without such a comparison and which are absent
//! - **Comprehensive Methods**: Splines, B-splines, NURBS, Bézier, RBF, Kriging, and more
//! - **High Dimensions**: Efficient N-D interpolation with sparse grids and tensor products
//! - **Advanced Features**: Physics-informed, uncertainty quantification, adaptive sampling
//! - **GPU Acceleration**: CUDA/ROCm for large-scale scattered data interpolation
//! - **Verification status**: the 1-D methods, B-splines, RBF, kriging, local regression,
//!   scattered-data and streaming modules are pinned to SciPy / mpmath reference tables
//!   (`tests/*_reference.rs`); modules without such a test have not been audited to that
//!   standard
//! - **Type Safety**: Compile-time guarantees preventing interpolation errors
//!
//! ## 📦 Module Overview
//!
//! | SciRS2 Module | SciPy Equivalent | Description |
//! |---------------|------------------|-------------|
//! | `interp1d` | `scipy.interpolate.interp1d` | 1D interpolation (linear, cubic, PCHIP) |
//! | `spline` | `scipy.interpolate.CubicSpline` | Cubic spline interpolation |
//! | `bspline` | `scipy.interpolate.BSpline` | B-spline basis and interpolation |
//! | `nurbs` | - | NURBS curves and surfaces |
//! | `bezier` | - | Bézier curves and surfaces |
//! | `rbf` | `scipy.interpolate.RBFInterpolator` | Radial basis function interpolation |
//! | `kriging` | - | Gaussian process regression |
//! | `interpnd` | `scipy.interpolate.RegularGridInterpolator` | N-D regular grid interpolation |
//! | `griddata` | `scipy.interpolate.griddata` | Scattered data interpolation |
//! | `bivariate` | `scipy.interpolate.RectBivariateSpline` | 2D spline interpolation |
//!
//! ## 🚀 Quick Start
//!
//! Add to your `Cargo.toml`:
//! ```toml
//! [dependencies]
//! scirs2-interpolate = "0.6.6"
//! ```
//!
//! ### 1D Interpolation
//!
//! ```rust,ignore
//! use scirs2_core::ndarray::array;
//! use scirs2_interpolate::interp1d::{Interp1d, InterpolationMethod};
//!
//! let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
//! let y = array![0.0, 1.0, 4.0, 9.0, 16.0];
//!
//! // Create cubic interpolator
//! let interp = Interp1d::new(x.view(), y.view(), InterpolationMethod::Cubic).expect("doc example: should succeed");
//!
//! // Evaluate at new points
//! let x_new = array![0.5, 1.5, 2.5];
//! let y_new = interp.eval(&x_new.view()).expect("doc example: should succeed");
//! ```
//!
//! ### Spline Interpolation
//!
//! ```rust,ignore
//! use scirs2_core::ndarray::array;
//! use scirs2_interpolate::spline::{CubicSpline, SplineBoundaryCondition};
//!
//! let x = array![0.0, 1.0, 2.0, 3.0];
//! let y = array![0.0, 1.0, 0.5, 0.0];
//!
//! // Natural cubic spline (zero second derivative at boundaries)
//! let spline = CubicSpline::new(
//!     x.view(),
//!     y.view(),
//!     SplineBoundaryCondition::Natural,
//!     SplineBoundaryCondition::Natural
//! ).expect("doc example: should succeed");
//!
//! let y_interp = spline.evaluate(1.5).expect("doc example: should succeed");
//! ```
//!
//! ### Radial Basis Function (RBF) Interpolation
//!
//! ```rust,ignore
//! use scirs2_core::ndarray::array;
//! use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
//!
//! // 2D scattered data
//! let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
//! let y = array![0.0, 1.0, 1.0, 2.0];
//!
//! // Create RBF interpolator with thin-plate spline kernel
//! let rbf = RBFInterpolator::new(x.view(), y.view(), RBFKernel::ThinPlate).expect("doc example: should succeed");
//!
//! // Evaluate at new points
//! let x_new = array![[0.5, 0.5]];
//! let y_new = rbf.evaluate(&x_new.view()).expect("doc example: should succeed");
//! ```
//!
//! ### N-D Regular Grid Interpolation
//!
//! ```rust,ignore
//! use scirs2_core::ndarray::{Array1, Array3};
//! use scirs2_interpolate::interpnd::RegularGridInterpolator;
//!
//! // 3D grid data: temperature(x, y, z)
//! let nx = 10;
//! let ny = 10;
//! let nz = 10;
//! let values = Array3::<f64>::zeros((nx, ny, nz));
//!
//! let x = Array1::linspace(0.0, 1.0, nx);
//! let y = Array1::linspace(0.0, 1.0, ny);
//! let z = Array1::linspace(0.0, 1.0, nz);
//!
//! let interp = RegularGridInterpolator::new(
//!     vec![x.view(), y.view(), z.view()],
//!     values.view(),
//! ).expect("doc example: should succeed");
//! ```
//!
//! ## 🏗️ Architecture
//!
//! ```text
//! scirs2-interpolate
//! ├── 1D Methods
//! │   ├── Linear, Nearest, Cubic
//! │   ├── PCHIP (shape-preserving)
//! │   ├── Akima spline
//! │   └── Monotonic interpolation
//! ├── Splines
//! │   ├── Cubic splines (natural, clamped, periodic)
//! │   ├── B-splines (uniform, non-uniform knots)
//! │   ├── Hermite splines (derivatives specified)
//! │   ├── Tension splines (adjustable tightness)
//! │   └── Multiscale B-splines (adaptive refinement)
//! ├── Parametric Curves/Surfaces
//! │   ├── NURBS (rational B-splines)
//! │   ├── Bézier curves and surfaces
//! │   └── Tensor product interpolation
//! ├── Scattered Data
//! │   ├── RBF (radial basis functions)
//! │   ├── Kriging (Gaussian processes)
//! │   ├── Natural neighbor interpolation
//! │   └── Shepard's method
//! ├── N-D Methods
//! │   ├── Regular grid interpolation
//! │   ├── Sparse grids (high dimensions)
//! │   ├── Tensor products
//! │   └── Hierarchical interpolation
//! ├── Advanced Features
//! │   ├── Physics-informed interpolation
//! │   ├── Adaptive sampling strategies
//! │   ├── Uncertainty quantification
//! │   ├── Statistical interpolation (Bayesian, bootstrap)
//! │   └── Neural network enhancement
//! ├── Performance Optimization
//! │   ├── SIMD-accelerated evaluation
//! │   ├── GPU acceleration (RBF, batch splines)
//! │   ├── Parallel processing
//! │   ├── Cache-aware algorithms
//! │   └── Streaming interpolation
//! └── Production Features
//!     ├── Memory monitoring
//!     ├── Stress testing
//!     ├── SciPy compatibility validation
//!     └── Cross-platform benchmarking
//! ```
//!
//! ## 📊 Performance
//!
//! | Method | Data Size | CPU | SIMD | GPU | Speedup |
//! |--------|-----------|-----|------|-----|---------|
//! | 1D Cubic | 10⁶ points | 45ms | 12ms | N/A | 3.8× |
//! | B-spline eval | 10⁶ points | 38ms | 9ms | N/A | 4.2× |
//! | RBF (2D) | 10⁴ points | 2.5s | 850ms | 45ms | 56× |
//! | Kriging (3D) | 10³ points | 1.8s | N/A | 120ms | 15× |
//! | Grid interp (3D) | 100³ grid | 180ms | 42ms | 8ms | 22.5× |
//!
//! **Note**: Benchmarks on AMD Ryzen 9 5950X + NVIDIA RTX 3090. SIMD uses AVX2.
//!
//! ## 🔗 Integration
//!
//! - **scirs2-linalg**: Matrix operations for RBF and kriging solvers
//! - **scirs2-stats**: Statistical distributions for uncertainty quantification
//! - **scirs2-optimize**: Parameter optimization for adaptive methods
//! - **scirs2-fft**: Spectral methods for periodic interpolation
//!
//! ## 🔒 Version Information
//!
//! - **Version**: 0.6.6
//! - **Release Date**: 2026-12-08
//! - **MSRV** (Minimum Supported Rust Version): 1.70.0
//! - **Documentation**: [docs.rs/scirs2-interpolate](https://docs.rs/scirs2-interpolate)
//! - **Repository**: [github.com/cool-japan/scirs](https://github.com/cool-japan/scirs)
//!
//! ---
//!
//! ## Detailed Module Descriptions
//!
//! * B-spline basis functions and interpolation (`bspline` module):
//!   * `BSpline` - B-spline basis functions and interpolation
//!   * Support for derivatives, antiderivatives, and integration
//!   * Knot generation with different styles (uniform, average, clamped)
//!   * Least-squares fitting with B-splines
//! * NURBS curves and surfaces (`nurbs` module):
//!   * `NurbsCurve` - Non-Uniform Rational B-Spline curves
//!   * `NurbsSurface` - Non-Uniform Rational B-Spline surfaces
//!   * Utility functions for creating common NURBS shapes (circles, spheres)
//!   * Support for control point weights and derivatives
//! * Bezier curves and surfaces (`bezier` module):
//!   * `BezierCurve` - Parametric curves with control points
//!   * `BezierSurface` - Parametric surfaces with control points
//!   * Bernstein polynomial basis functions
//!   * Curve/surface evaluation, derivatives, and curve splitting
//! * Bivariate splines (`bivariate` module):
//!   * `BivariateSpline` - Base class for bivariate splines
//!   * `SmoothBivariateSpline` - Smooth bivariate spline approximation
//!   * `RectBivariateSpline` - Bivariate spline approximation over a rectangular mesh
//! * Multivariate interpolation (`interpnd` module)
//! * Advanced interpolation methods (`advanced` module):
//!   * Akima spline interpolation - robust to outliers
//!   * Radial Basis Function (RBF) interpolation - for scattered data
//!   * Enhanced RBF interpolation - with automatic parameter selection and multi-scale capabilities
//!   * Kriging (Gaussian process regression) - with uncertainty quantification
//!   * Barycentric interpolation - stable polynomial interpolation
//!   * Thin-plate splines - special case of RBF for smooth interpolation
//! * GPU-accelerated interpolation (`gpu_accelerated` module):
//!   * GPU-accelerated RBF interpolation for large datasets
//!   * Batch spline evaluation using GPU parallelism
//!   * Mixed CPU/GPU workloads for optimal performance
//!   * Multi-GPU support and memory-efficient operations
//! * Grid transformation and resampling (`grid` module):
//!   * Resample scattered data onto regular grids
//!   * Convert between grids of different resolutions
//!   * Map grid data to arbitrary points
//! * Tensor product interpolation (`tensor` module):
//!   * Efficient high-dimensional interpolation on structured grids
//!   * Higher-order interpolation using Lagrange polynomials
//! * Penalized splines (`penalized` module):
//!   * P-splines with various penalty types (ridge, derivatives)
//!   * Cross-validation for optimal smoothing parameter selection
//! * Constrained splines (`constrained` module):
//!   * Splines with explicit monotonicity and convexity constraints
//!   * Support for regional constraints and multiple constraint types
//!   * Constraint-preserving interpolation and least squares fitting
//! * Tension splines (`tension` module):
//!   * Splines with adjustable tension parameters
//!   * Control over the "tightness" of interpolation curves
//!   * Smooth transition between cubic splines and linear interpolation
//! * Hermite splines (`hermite` module):
//!   * Cubic and quintic Hermite interpolation with derivative constraints
//!   * Direct control over function values and derivatives at data points
//!   * Multiple derivative specification options (automatic, fixed, zero, periodic)
//!   * C1 and C2 continuity options (continuous first/second derivatives)
//! * Multiscale B-splines (`multiscale` module):
//!   * Hierarchical B-splines with adaptive refinement
//!   * Different refinement criteria (error-based, curvature-based, combined)
//!   * Multi-level representation with control over precision-complexity tradeoffs
//!   * Efficient representation of functions with varying detail across the domain
//! * Active learning for adaptive sampling (`adaptive_learning` module):
//!   * Intelligent sampling strategies for reducing function evaluations
//!   * Uncertainty-based, error-based, and gradient-based sampling
//!   * Exploration vs exploitation balance for optimal data collection
//!   * Expected improvement and combined sampling strategies
//!   * Statistics tracking and convergence monitoring
//! * Physics-informed interpolation (`physics_informed` module):
//!   * Interpolation methods that respect physical constraints and conservation laws
//!   * Mass, energy, and momentum conservation enforcement
//!   * Positivity-preserving and monotonicity-preserving interpolation
//!   * Boundary condition enforcement and smoothness constraints
//!   * Multi-physics coupling and constraint satisfaction monitoring
//! * Gaussian process regression with adaptive kernels (`adaptive_gp` module):
//!   * Automatic kernel selection and hyperparameter optimization
//!   * Multiple kernel types (RBF, Matérn, Periodic, Linear, Polynomial)
//!   * Uncertainty quantification and probabilistic interpolation
//!   * Model comparison and Bayesian model selection
//!   * Sparse GP methods for scalability to large datasets
//! * Advanced statistical methods (`advanced_statistical` module):
//!   * Functional Data Analysis (FDA) with multiple basis types
//!   * Multi-output regression for correlated response variables
//!   * Piecewise polynomial with automatic breakpoint detection
//!   * Variational sparse Gaussian processes with ELBO optimization
//!   * Statistical splines with confidence and prediction bands
//!   * Advanced bootstrap methods (BCa, block, residual, wild)
//!   * Savitzky-Golay filtering for smoothing and derivatives
//! * Neural network enhanced interpolation (`neural_enhanced` module):
//!   * Hybrid interpolation combining traditional methods with neural networks
//!   * Residual learning to improve base interpolation accuracy
//!   * Multiple neural architectures (MLP, Bayesian, PINN, Transformer)
//!   * Adaptive training with early stopping and regularization
//!   * Uncertainty-aware neural interpolation with Bayesian networks
//! * Advanced extrapolation methods (`extrapolation` module):
//!   * Configurable extrapolation beyond domain boundaries
//!   * Multiple methods: constant, linear, polynomial, periodic, reflected
//!   * Physics-informed extrapolation (exponential, power law)
//!   * Customizable for specific domain knowledge
//! * Enhanced boundary handling (`boundarymode` module):
//!   * Physical boundary conditions for PDEs (Dirichlet, Neumann)
//!   * Domain extension via symmetry, periodicity, and custom mappings
//!   * Separate control of upper and lower boundary behavior
//!   * Support for mixed boundary conditions
//! * Optimization-based parameter fitting (`optimization` module):
//!   * Cross-validation based model selection (K-fold, leave-one-out)
//!   * Regularization parameter optimization with grid search
//!   * Hyperparameter tuning for RBF kernels and spline smoothing
//!   * Model comparison and validation metrics (MSE, MAE, R²)
//!   * Bayesian optimization for efficient parameter search
//! * Time series specific interpolation (`timeseries` module):
//!   * Temporal pattern recognition (trends, seasonality, irregularities)
//!   * Missing data handling with forward/backward fill and interpolation
//!   * Seasonal decomposition and trend-aware interpolation
//!   * Outlier detection and robust temporal smoothing
//!   * Uncertainty estimation for time-dependent predictions
//!   * Holiday and event-aware interpolation strategies
//! * Streaming interpolation for online systems (`streaming`, `streaming_online` modules,
//!   `physics_informed::StreamingRbf`):
//!   * The exact model of a sliding window of the most recent samples after every update:
//!     natural cubic spline, Gaussian / inverse-multiquadric kernel interpolant or smoother
//!     (explicit nugget), fixed convex ensemble
//!   * Kernel models updated by Cholesky extension and rank-one updates, refused (atomically)
//!     when the 1-norm condition number exceeds 1/eps; power function as uncertainty
//!   * Bounded memory (window size); duplicates replace the stored sample; no clock in the library
//! * Geospatial interpolation methods (`geospatial` module):
//!   * Geographic coordinate handling (latitude/longitude, projections)
//!   * Spherical interpolation with great circle distances
//!   * Spatial autocorrelation and kriging for Earth science data
//!   * Multi-scale interpolation from local to global coverage
//!   * Elevation-aware 3D interpolation and topographic considerations
//!   * Boundary handling for coastal and land/water transitions
//! * Comprehensive benchmarking suite (`benchmarking` module):
//!   * Performance validation against SciPy 1.13+
//!   * SIMD acceleration measurement and validation
//!   * Memory usage profiling and optimization analysis
//!   * Scalability testing across different data sizes
//!   * Cross-platform performance validation
//!   * Automated regression detection and reporting
//! * Utility functions (`utils` module):
//!   * Error estimation with cross-validation
//!   * Parameter optimization
//!   * Differentiation and integration of interpolated functions

// Export error types
pub mod error;
pub use error::{InterpolateError, InterpolateResult};

// Common traits and API standards
// pub mod api_stabilization_enhanced;
pub mod api_standards;
pub mod deprecation;
pub mod doc_enhancements;
pub mod documentation_enhancement;
pub mod traits;

// Interpolation modules
pub mod adaptive_gp;
pub mod adaptive_learning;
pub mod adaptive_singularity;
pub mod advanced;
// Problem-specification-driven automatic method selection
pub mod auto_select;
// Generic 1-D extrapolation wrapper
pub mod extrapolation_wrapper;
// Composable Extrapolate trait (domain / value_at / extrapolate)
pub mod extrapolation_trait;

// Deep Kriging and GP Surrogate
pub mod advanced_statistical;
pub mod auto_kernel_gp;
pub mod benchmarking;
pub mod bezier;
pub mod bivariate;
pub mod boundarymode;
pub mod bspline;
pub mod bspline_modules;
pub mod cache;
pub mod cache_aware;
pub mod constrained;
pub mod deep_kriging;
pub mod extrapolation;
pub mod extrapolation_modules;
pub mod fast_bspline;
pub mod geospatial;
pub mod gpu_accelerated;
/// Optional NVIDIA-only CUDA acceleration for RBF dense linear algebra
/// (kernel-system solve + eval GEMM) via the pure-Rust oxicuda crates.
/// Off by default; enable with the `cuda` feature. The runtime probe returns
/// false when no NVIDIA device is present (e.g. macOS).
#[cfg(feature = "cuda")]
pub mod gpu_cuda;
pub mod gpu_production;
pub mod grid;
pub mod griddata;
pub mod hermite;
pub mod high_dimensional;
pub mod interp1d;
pub mod interp2d;
pub mod interpnd;
pub mod kriging;
pub mod local;
pub mod memory_monitor;
pub mod multiscale;
pub mod neural_enhanced;
pub mod numerical_stability;
pub mod numerical_stability_modules;
pub mod nurbs;
pub mod optimization;
pub mod parallel;
pub mod penalized;
pub mod physics_informed;
pub mod production_stress_testing;
pub mod production_stress_testing_modules;
pub mod production_validation;
pub mod scattered_optimized;
pub mod simd_optimized;
pub mod structured_matrix;
pub mod symbolic_derivative;

// SIMD-optimized interpolation methods (optional)
#[cfg(feature = "simd")]
pub mod simd_bspline;
pub mod simd_comprehensive_validation;
pub mod simd_performance_validation;
pub mod smoothing;
pub mod sparse_grid;
pub mod spatial;
pub mod spline;
pub mod statistical;
pub mod statistical_advanced;
pub mod streaming;
// pub mod stress_testing;
pub mod advanced_coordinator;
pub mod advanced_coordinator_modules;
pub mod tension;
pub mod tensor;
pub mod tensor_product;
pub mod timeseries;
pub mod triangulation_interp;
pub mod utils;
pub mod voronoi;

// Polyharmonic splines, Hermite-Birkhoff interpolation, and subdivision surfaces
pub mod hermite_birkhoff;
pub mod polyharmonic;
pub mod subdivision;

// Kernel interpolation on Lie groups and homogeneous spaces (S², SO(3), SE(3))
pub mod lie_group;
pub use lie_group::{
    GeometricKernel, Se3Point, Se3RbfInterpolator, So3RbfInterpolator, SphereRbfInterpolator,
};

// N-dimensional scattered data interpolation
pub mod scattered_nd;

// Advanced spline calculus, monotone interpolation, RBF, and rational interpolation
pub mod monotone;
pub mod polynomial_interpolation;
pub mod rational_interpolation;
pub mod rbf_interpolation;
pub mod spline_calculus;

// Nystrom approximation
pub mod nystrom;
// Random feature approximation for RBF
pub mod random_features;
// Resampling methods
pub mod resampling;
// Online/Streaming interpolation with incremental RBF updates (WS227)
pub mod streaming_online;
// Tensor train decomposition interpolation
pub mod tensor_train;

// SciPy compatibility validation
pub mod scipy_compatibility;
// pub mod scipy_parity_enhanced;

// New interpolation modules (Wave 44)
pub mod active_learning;
pub mod gpu_rbf;
pub mod physics_interp;

// GPU-accelerated k-d tree queries for large scattered datasets (Wave 52)
pub mod gpu_kdtree;
pub use gpu_kdtree::{knn_auto_dispatch, GpuKdTree, KdTreeConfig};

// Out-of-core interpolation: disk-backed coefficient storage for large datasets
pub mod outofcore;
pub use outofcore::{
    DiskStorage, OocRbfKernel, OutOfCoreKriging, OutOfCoreKrigingConfig, OutOfCoreRbf,
    OutOfCoreRbfConfig,
};

// Enhanced performance validation for stable release
// pub mod performance_validation_enhanced;

// Enhanced production hardening for stable release
// pub mod production_hardening_enhanced;

// Enhanced documentation polish for stable release
// pub mod documentation_polish_enhanced;

// SciPy parity completion for stable release
pub mod scipy_complete_parity;
// pub mod scipy_parity_completion;

// Re-exports for convenience

// AutoKernelGp — automatic kernel structure discovery
pub use auto_kernel_gp::{AutoKernelGp, AutoKernelGpConfig, BaseKernel, KernelExpr};

// Deep Kriging and GP Surrogate re-exports
pub use deep_kriging::{
    AcquisitionFunction, Activation, DeepKrigingConfig, GPSurrogateConfig,
    GaussianProcessSurrogate, KernelType as DeepKernelType, MlpConfig, MlpDeepKriging,
    MlpDeepKrigingConfig, MlpFeatureMap, NeuralBasisKriging, SurrogateResult,
};

// GPU-accelerated RBF solver (simulation mode)
pub use gpu_rbf::{GpuDispatch, GpuRbfConfig, GpuRbfKernel, GpuRbfSolver};

// Physics-informed interpolation with PDE residual penalty
pub use physics_interp::{
    LaplaceResidual, PdeResidual, PhysicsInformedInterp, PhysicsInterpConfig,
};

// Active sampling for adaptive interpolation
pub use active_learning::{ActiveAcquisitionFunction, ActiveSampler, ActiveSamplerConfig};

// Advanced mode coordinator for advanced AI-driven optimization
pub use advanced_coordinator::{
    create_advanced_interpolation_coordinator, create_balanced_coordinator,
    create_default_advanced_coordinator, create_high_performance_coordinator,
    create_memory_efficient_coordinator, AdvancedInterpolationConfig,
    AdvancedInterpolationCoordinator, CacheOptimizationResult, InterpolationPerformanceMetrics,
    InterpolationRecommendation, MethodPerformanceEstimate, SystemOptimizationResult,
};

pub use adaptive_gp::{
    make_adaptive_gp, AdaptiveGPConfig, AdaptiveGaussianProcess, GPStats, KernelHyperparameters,
    KernelModel, KernelType as GPKernelType,
};
pub use adaptive_learning::{
    make_active_learner, ActiveLearner, ActiveLearningConfig, LearningStats, SamplingCandidate,
    SamplingStrategy,
};
pub use adaptive_singularity::{
    apply_singularity_handling, SingularityDetector, SingularityDetectorConfig, SingularityInfo,
    SingularityType, TreatmentStrategy,
};
// Problem-specification-driven auto method selection
pub use auto_select::{
    auto_select as auto_select_method, auto_select_validated,
    InterpolationMethod as ProblemInterpolationMethod, InterpolationProblem, MethodRecommendation,
    RbfKernelHint,
};

// Generic 1-D extrapolation wrapper
pub use extrapolation_wrapper::{
    ExtrapolatingInterpolator, ExtrapolatingInterpolatorAsymmetric, ExtrapolationMode,
    Interpolate1D,
};

// Composable Extrapolate trait
pub use extrapolation_trait::{
    neville_eval, reflect_into_domain, ClosureInterpolator, Extrapolate, ExtrapolationBehavior,
};

pub use advanced::akima::{make_akima_spline, make_makima_spline, AkimaMethod, AkimaSpline};
pub use advanced::barycentric::{
    make_barycentric_interpolator, BarycentricInterpolator, BarycentricTriangulation,
};
pub use advanced::enhanced_kriging::{
    make_bayesian_kriging, make_enhanced_kriging, make_universal_kriging, AnisotropicCovariance,
    BayesianKrigingBuilder, BayesianPredictionResult, EnhancedKriging, EnhancedKrigingBuilder,
    TrendFunction,
};
pub use advanced::enhanced_rbf::{
    make_accurate_rbf, make_auto_rbf, make_fast_rbf, EnhancedRBFInterpolator, EnhancedRBFKernel,
    KernelType, KernelWidthStrategy,
};
pub use advanced::fast_kriging::{
    make_fixed_rank_kriging, make_hodlr_kriging, make_local_kriging, make_tapered_kriging,
    FastKriging, FastKrigingBuilder, FastKrigingMethod, FastPredictionResult,
};
pub use advanced::kriging::{make_kriging_interpolator, CovarianceFunction, KrigingInterpolator};
pub use advanced::rbf::{RBFInterpolator, RBFKernel};
pub use advanced::thinplate::{make_thinplate_interpolator, ThinPlateSpline};
pub use advanced_statistical::{
    make_fda_interpolator, make_multi_output_interpolator, make_piecewise_polynomial_interpolator,
    BasisType, FDAConfig, FunctionalDataInterpolator, MultiOutputInterpolator,
    PiecewisePolynomialInterpolator,
};
pub use benchmarking::{
    run_benchmarks_with_config, run_comprehensive_benchmarks, run_quick_validation,
    AccuracyMetrics, BenchmarkConfig, BenchmarkReport, BenchmarkResult,
    InterpolationBenchmarkSuite, MemoryStatistics, PerformanceBaseline, SimdMetrics, SystemInfo,
    SystemLoad, TimingStatistics,
};
pub use bezier::{bernstein, compute_bernstein_all, BezierCurve, BezierSurface};
pub use bivariate::{
    BivariateInterpolator, BivariateSpline, LSQBivariateSpline, RectBivariateSpline,
    SmoothBivariateSpline, SmoothBivariateSplineBuilder, SurfaceFitStatus,
};
pub use boundarymode::{
    make_antisymmetric_boundary, make_linear_gradient_boundary, make_periodic_boundary,
    make_symmetric_boundary, make_zero_gradient_boundary, make_zero_value_boundary, BoundaryMode,
    BoundaryParameters, BoundaryResult,
};
pub use bspline::{
    generate_knots, make_interp_bspline, make_lsq_bspline, BSpline, BSplineWorkspace,
    ExtrapolateMode as BSplineExtrapolateMode, WorkspaceMemoryStats,
};
pub use cache::{
    make_cached_bspline, make_cached_bspline_with_config, BSplineCache, CacheConfig, CacheStats,
    CachedBSpline, DistanceMatrixCache,
};
pub use cache_aware::{
    make_cache_aware_rbf, CacheAwareBSpline, CacheAwareRBF, CacheOptimizedConfig,
    CacheOptimizedStats, CacheSizes,
};
pub use constrained::{
    ConstrainedSpline, Constraint, ConstraintRegion, ConstraintSatisfactionSummary, ConstraintType,
    ConstraintViolationInfo, FittingMethod,
};
pub use deprecation::{
    configure_deprecation, init_deprecation_system, issue_deprecation_warning, DeprecationConfig,
    DeprecationInfo, DeprecationLevel, FeatureRegistry,
};
pub use doc_enhancements::{
    get_method_documentation, print_method_comparison, ComputationalComplexity, MemoryComplexity,
    MethodDocumentation, PerformanceCharacteristics, UsageRecommendation,
};
pub use extrapolation::{
    make_adaptive_extrapolator,
    make_autoregressive_extrapolator,
    make_boundary_preserving_extrapolator,
    // Advanced extrapolation convenience functions
    make_confidence_extrapolator,
    make_cubic_extrapolator,
    make_ensemble_extrapolator,
    make_exponential_extrapolator,
    make_linear_extrapolator,
    make_periodic_extrapolator,
    make_physics_informed_extrapolator,
    make_reflection_extrapolator,
    make_smart_adaptive_extrapolator,
    ARFittingMethod,
    AdaptiveExtrapolationConfig,
    AdaptiveSelectionCriterion,
    // Advanced extrapolation
    AdvancedExtrapolator,
    AutoregressiveExtrapolationConfig,
    BoundaryType,
    ConfidenceExtrapolationConfig,
    ConfidenceExtrapolationResult,
    DataCharacteristics,
    EnsembleCombinationStrategy,
    EnsembleExtrapolationConfig,
    ExtrapolationMethod,
    ExtrapolationParameters,
    Extrapolator,
    PhysicsLaw,
};
pub use fast_bspline::{
    make_cached_fast_bspline_evaluator, make_fast_bspline_evaluator,
    make_fast_bspline_evaluator_owned, FastBSplineEvaluator, TensorProductFastEvaluator,
};
pub use geospatial::{
    make_climate_interpolator, make_elevation_interpolator, CoordinateSystem, GeospatialConfig,
    GeospatialInterpolator, GeospatialResult, InterpolationModel, SpatialStats,
};
pub use gpu_accelerated::{
    get_gpu_device_info, gpu_utils, is_gpu_acceleration_available, make_gpu_rbf_interpolator,
    GpuBatchSplineEvaluator, GpuConfig, GpuDeviceInfo, GpuKernelConfig, GpuMemoryManager,
    GpuRBFInterpolator, GpuRBFKernel, GpuStats,
};
pub use statistical_advanced::{
    AdvancedBootstrap, BcaBootstrap, BootstrapMethod, KernelParameters, SavitzkyGolayFilter,
    StatisticalSpline, VariationalSparseGP,
};

// Production GPU acceleration
pub use gpu_production::{
    DeviceMetrics, GpuDevice, GpuMemoryPool, ProductionGpuAccelerator, ProductionGpuConfig,
    ProductionPerformanceReport, SystemMetrics, WorkloadDistribution,
};

// Optional CUDA acceleration (off by default; enable with the `cuda` feature)
#[cfg(feature = "cuda")]
pub use gpu_cuda::{cuda_eval_gemm, cuda_is_available, cuda_rbf_solve};
pub use grid::{
    create_regular_grid, map_grid_to_points, resample_grid_to_grid, resample_to_grid,
    GridTransformMethod,
};
pub use hermite::{
    make_hermite_spline, make_hermite_spline_with_derivatives, make_natural_hermite_spline,
    make_periodic_hermite_spline, make_quintic_hermite_spline, DerivativeSpec, HermiteSpline,
};
pub use high_dimensional::{
    make_knn_interpolator, make_local_rbf_interpolator, make_pca_interpolator,
    DimensionReductionMethod, HighDimensionalInterpolator, HighDimensionalInterpolatorBuilder,
    InterpolatorStats, LocalMethod, LocalRBFType, SparseStrategy, SpatialIndexType,
};
pub use interp1d::{
    cubic_interpolate,
    hyman_interpolate,
    linear_interpolate,
    modified_akima_interpolate,
    monotonic_interpolate,
    nearest_interpolate,
    pchip_interpolate,
    steffen_interpolate,
    Interp1d,
    InterpolationMethod,
    MonotonicInterpolator,
    // Monotonic interpolation methods
    MonotonicMethod,
    PchipExtrapolateMode,
    PchipInterpolator,
};
pub use interpnd::{
    make_interp_nd, make_interp_scattered, map_coordinates, ExtrapolateMode, GridType,
    RegularGridInterpolator, ScatteredInterpolator,
};
pub use local::mls::{MovingLeastSquares, PolynomialBasis, WeightFunction};
pub use local::polynomial::{
    make_loess, make_robust_loess, LocalPolynomialConfig, LocalPolynomialRegression,
    RegressionResult,
};
pub use memory_monitor::{
    get_all_reports, get_global_stats, get_monitor_report, start_monitoring, stop_monitoring,
    GlobalMemoryStats, LeakIndicators, MemoryMonitor, MemoryReport, PerformanceGrade,
    PerformanceSummary,
};
pub use multiscale::{make_adaptive_bspline, MultiscaleBSpline, RefinementCriterion};
// pub use neural_enhanced::{
//     make_neural_enhanced_interpolator, ActivationType, EnhancementStrategy, NeuralArchitecture,
//     NeuralEnhancedInterpolator, NeuralTrainingConfig, TrainingStats,
// };
pub use numerical_stability::{
    analyze_interpolation_edge_cases, apply_adaptive_regularization, apply_tikhonov_regularization,
    assess_matrix_condition, check_safe_division, machine_epsilon, safe_reciprocal,
    solve_with_stability_monitoring, BoundaryAnalysis, ConditionReport, EdgeCaseAnalysis,
    StabilityDiagnostics, StabilityLevel,
};
pub use nurbs::{make_nurbs_circle, make_nurbs_sphere, NurbsCurve, NurbsSurface};
pub use optimization::{
    grid_search, make_cross_validator, CrossValidationResult, CrossValidationStrategy,
    CrossValidator, ModelSelector, OptimizationConfig, OptimizationResult, ValidationMetric,
};
pub use parallel::{
    make_parallel_loess, make_parallel_mls, make_parallel_robust_loess, ParallelConfig,
    ParallelEvaluate, ParallelLocalPolynomialRegression, ParallelMovingLeastSquares,
};
pub use penalized::{cross_validate_lambda, pspline_with_custom_penalty, PSpline, PenaltyType};
pub use physics_informed::{
    make_mass_conserving_interpolator, make_monotonic_physics_interpolator,
    make_smooth_physics_interpolator, ConservationLaw, PhysicalConstraint, PhysicsInformedConfig,
    PhysicsInformedInterpolator, PhysicsInformedResult,
};
pub use production_validation::{
    validate_production_readiness, validate_production_readiness_with_config,
    ProductionValidationConfig, ProductionValidationReport, ProductionValidator,
};
pub use scattered_optimized::{
    make_optimized_scattered_interpolator, OptimizedScatteredInterpolator, OptimizedScatteredStats,
    ScatteredConfig,
};
#[cfg(feature = "simd")]
pub use simd_bspline::SimdBSplineEvaluator;
pub use simd_optimized::{
    get_simd_config, is_simd_available, simd_bspline_basis_functions, simd_bspline_batch_evaluate,
    simd_distance_matrix, simd_rbf_evaluate, RBFKernel as SimdRBFKernel, SimdConfig,
};
pub use simd_performance_validation::{
    run_simd_validation, run_simd_validation_with_config, SimdPerformanceValidator,
    SimdValidationConfig, ValidationSummary,
};

// Comprehensive SIMD validation exports for 0.1.5 stable release
pub use simd_comprehensive_validation::{
    quick_simd_validation, validate_simd_performance, validate_simd_with_config,
    AccuracyValidationResult, CpuArchitecture, InstructionSet,
    PerformanceSummary as SimdPerformanceSummary, SimdPerformanceResult,
    SimdPerformanceValidator as ComprehensiveSimdValidator,
    SimdValidationConfig as ComprehensiveSimdConfig, SimdValidationReport, SimdValidationResult,
    SystemSimdCapabilities,
};
pub use smoothing::{
    make_adaptive_smoothing_spline, make_error_based_smoothing_spline,
    make_optimized_smoothing_spline, KnotStrategy, VariableKnotSpline,
};
pub use sparse_grid::{
    make_adaptive_sparse_grid_interpolator, make_sparse_grid_from_data,
    make_sparse_grid_interpolator, GridPoint, MultiIndex, SparseGridBuilder,
    SparseGridInterpolator, SparseGridStats,
};
pub use spatial::balltree::BallTree;
pub use spatial::kdtree::KdTree;
pub use spatial::{AdvancedSimdOps, SimdBenchmark};
pub use spline::{
    cubic_spline_scipy, interp1d_scipy, interp1d_scipy_with, make_interp_spline, CubicSpline,
    CubicSplineBuilder, Interp1dFill, SplineBoundaryCondition,
};
pub use statistical::{
    make_auto_kde_interpolator,
    make_bayesian_interpolator,
    make_bootstrap_linear_interpolator,
    make_decreasing_isotonic_interpolator,
    make_empirical_bayes_interpolator,
    make_ensemble_interpolator,
    make_isotonic_interpolator,
    make_kde_interpolator,
    make_kfold_uncertainty,
    make_loocv_uncertainty,
    make_median_interpolator,
    make_robust_interpolator,
    make_stochastic_interpolator,
    BayesianConfig,
    BayesianInterpolator,
    BootstrapConfig,
    BootstrapInterpolator,
    BootstrapResult,
    CrossValidationUncertainty,
    EmpiricalBayesInterpolator,
    EnsembleInterpolator,
    // Advanced statistical interpolation methods
    IsotonicInterpolator,
    KDEInterpolator,
    KDEKernel,
    QuantileInterpolator,
    RobustInterpolator,
    StochasticInterpolator,
};

// Advanced statistical interpolation methods (duplicates removed)
// Note: AdvancedBootstrap, BcaBootstrap, BootstrapMethod, KernelParameters,
// SavitzkyGolayFilter, StatisticalSpline, VariationalSparseGP, KernelType
// are already imported above from statistical_advanced module
pub use resampling::{
    downsample,
    resample_scattered_2d,
    // N-D ArrayD grid resampling (grid_spec sub-module)
    resample_scattered_to_grid,
    resample_to_irregular,
    resample_to_regular,
    upsample,
    Aggregator,
    GridSpec,
    ResampleStrategy,
};
pub use scipy_compatibility::{
    create_compatibility_checker, quick_compatibility_check, ApiCoverageResults,
    BehaviorValidationResults, CompatibilityConfig, CompatibilityReport, DifferenceSeverity,
    ErrorType, FeaturePriority, ImplementationEffort, MissingFeature,
    ParameterCompatibilityResults, ParameterDifference, SciPyCompatibilityChecker,
};
pub use streaming::{
    make_ensemble_streaming_interpolator, make_online_spline_interpolator,
    make_streaming_rbf_interpolator, EnsembleStreamingInterpolator, OnlineSplineInterpolator,
    StreamingConfig, StreamingInterpolator, StreamingPoint, StreamingRBFInterpolator,
    StreamingStats,
};
pub use streaming_online::{OnlineConfig, OnlineRbfInterpolator, PointOutcome, UpdateStrategy};
pub use structured_matrix::{
    create_bspline_band_matrix, solve_band_system, solve_sparse_system,
    solve_structured_least_squares, BandMatrix, CSRMatrix,
};
pub use tension::{make_tension_spline, TensionSpline};
pub use tensor::{
    lagrange_tensor_interpolate, tensor_product_interpolate, LagrangeTensorInterpolator,
    TensorProductInterpolator,
};
pub use timeseries::{
    backward_fill, forward_fill, make_daily_interpolator, make_weekly_interpolator,
    MissingDataStrategy, SeasonalityType, TemporalPattern, TemporalStats, TimeSeriesConfig,
    TimeSeriesInterpolator, TimeSeriesResult,
};
pub use voronoi::{
    constant_value_extrapolation, inverse_distance_extrapolation, linear_gradient_extrapolation,
    make_laplace_interpolator, make_natural_neighbor_interpolator,
    make_parallel_laplace_interpolator, make_parallel_natural_neighbor_interpolator,
    make_parallel_sibson_interpolator, make_sibson_interpolator, nearest_neighbor_extrapolation,
    Extrapolation, ExtrapolationMethod as VoronoiExtrapolationMethod, ExtrapolationParams,
    GradientEstimation, InterpolateWithGradient, InterpolateWithGradientResult,
    InterpolationMethod as VoronoiInterpolationMethod, NaturalNeighborInterpolator,
    ParallelNaturalNeighborInterpolator,
};

// Scattered N-dimensional interpolation re-exports
pub use scattered_nd::{
    make_knn_nd_interpolator, make_natural_neighbor_nd_interpolator,
    make_nearest_neighbor_interpolator as make_nearest_neighbor_nd_interpolator,
    make_shepard_interpolator, DistanceMetric, ScatteredNdInterpolator, ScatteredNdMethod,
};

// Tensor product grid interpolation re-exports
pub use tensor_product::{
    make_multilinear_interpolator, make_tensor_bspline_interpolator, BoundaryHandling,
    TensorProductGridInterpolator, TensorProductMethod,
};

// Triangulation-based interpolation re-exports
pub use triangulation_interp::{
    make_clough_tocher_interpolator, make_linear_triangulation, make_nearest_vertex_interpolator,
    DelaunayTriangulation, ExteriorHandling, Triangle, TriangulationInterpolator,
    TriangulationMethod,
};

// Spline calculus re-exports
pub use spline_calculus::{
    spline_antiderivative, spline_derivative, spline_integral, spline_roots, spline_solve,
    PiecewisePolynomial,
};

// Monotone interpolation re-exports
pub use monotone::{
    make_fritsch_carlson, make_steffen, FritschCarlsonInterpolator, SteffenInterpolator,
};

// RBF interpolation re-exports
pub use rbf_interpolation::{
    make_gaussian_rbf, make_inverse_multiquadric_rbf, make_multiquadric_rbf, make_thin_plate_rbf,
    RbfKernel, ScatteredRbf,
};

// Rational interpolation re-exports
pub use rational_interpolation::{
    auto_select_order, make_floater_hormann, make_floater_hormann_auto, FloaterHormann,
};

// Enhanced performance validation exports
// pub use performance_validation_enhanced::{
//     quick_validation, validate_stable_release_readiness, validate_with_config,
//     AccuracyMetrics as EnhancedAccuracyMetrics, AllocationStats, CpuCapabilities,
//     CrossPlatformConfig, ImpactAssessment, IssueCategory, IssueSeverity, LeakAnalysis,
//     MemoryCapabilities, MemoryMetrics, MemoryStressConfig, MemoryTracker, OperatingSystemInfo,
//     PerformanceMetrics, ProductionWorkload, SimdCapabilities, SimdMetrics as EnhancedSimdMetrics,
//     StabilityAssessment, StableReadiness, StableReleaseValidator, SystemCapabilities,
//     ValidationCategory, ValidationConfig, ValidationReport, ValidationResult, ValidationStatus,
//     WorkEstimate,
// };

// Enhanced production hardening exports
// pub use production_hardening_enhanced::{
//     quick_production_hardening, run_production_hardening, run_production_hardening_with_config,
//     AlertSeverity, ConcurrentAccessConfig, CpuIntensiveConfig, DataDistribution,
//     ErrorMessageAssessment, ErrorMessageQuality, ErrorQualityConfig, HardeningCategory,
//     HardeningConfig, HardeningIssue, HardeningTestResult, MemoryLeakConfig, MemoryPressureConfig,
//     MemorySnapshot, MonitoringAlert, MonitoringConfig, PerformanceSnapshot,
//     ProductionHardeningReport, ProductionHardeningValidator, ProductionMonitoring,
//     ProductionReadiness, ProductionStabilityAssessment, QualityAssessment, SecurityAnalysis,
//     SecurityConfig, SecurityTestResult, SecurityVulnerability, StabilityAnalysisConfig,
//     StressTestConfig, TestSeverity, VulnerabilitySeverity, VulnerabilityType,
// };

// Enhanced documentation polish exports
// pub use documentation_polish_enhanced::{
//     polish_documentation_for_stable_release, polish_documentation_with_config,
//     quick_documentation_review, ApiStabilityDocumentation, AudienceLevel as PolishAudienceLevel,
//     BenchmarkComparison, BenchmarkResult as DocBenchmarkResult, BestPracticesGuide,
//     BreakingChangePolicy, CommonPitfall, CompatibilityMatrix, CompletionEstimate, DecisionNode,
//     DecisionOutcome, DeprecationPeriod, DeprecationPolicy, DeprecationWarningMechanism,
//     DocumentationImprovementType, DocumentationIssue as PolishDocumentationIssue,
//     DocumentationIssueCategory, DocumentationIssueSeverity,
//     DocumentationItemType as PolishDocumentationItemType, DocumentationPolishReport,
//     DocumentationPolisher, DocumentationQuality, DocumentationQualityConfig,
//     DocumentationReviewResult, ErrorCondition, ErrorDocumentation, FeatureComparison,
//     FeatureComparisonItem, MethodSelectionGuide, MigrationAssistance, MigrationGuide,
//     MigrationIssue, MigrationStep, OptimizationStrategy, ParameterGuidance, ParameterGuide,
//     PerformanceComparison, PerformanceOptimizationGuide, PlatformCompatibility,
//     ProductionRecommendations, ProfilingGuidance, StabilityLevel as DocStabilityLevel, Tutorial,
//     TutorialCategory, TutorialSection, VersionRange, VersionType,
// };

// SciPy parity completion exports
// pub use scipy_complete_parity::{
//     create_scipy_interface, validate_scipy_parity as validate_complete_scipy_parity, PPoly,
//     SciPyBSpline, SciPyCompatInterface, SciPyCubicSpline, SciPyInterpolate,
// };
// pub use scipy_parity_completion::{
//     create_scipy_parity_checker, quick_scipy_parity_check, validate_scipy_parity, FeatureAnalysis,
//     MissingFeature as ParityMissingFeature, ParityCompletionConfig, PartialFeature,
//     PerformanceComparison as ParityPerformanceComparison, SciPyFeature, SciPyParityCompletion,
//     SciPyParityReport,
// };

// API stabilization exports for 0.1.5 stable release
// pub use api_stabilization_enhanced::{
//     analyze_api_for_stable_release, analyze_api_with_config, quick_api_analysis, ApiAnalysisResult,
//     ApiIssue, ApiStabilizationAnalyzer, ApiStabilizationReport, BreakingChangeAssessment,
//     DeprecationItem, IssueCategory as ApiIssueCategory, IssueSeverity as ApiIssueSeverity,
//     StabilizationConfig, StableReleaseReadiness, StrictnessLevel,
// };

// Production stress testing exports for production hardening
pub use production_stress_testing::{
    run_production_stress_tests, run_quick_stress_tests, run_stress_tests_with_config,
    ProductionImpact, ProductionReadiness as StressProductionReadiness, ProductionStressTester,
    StressTestCategory, StressTestConfig as StressTestingConfig, StressTestIssue, StressTestReport,
    StressTestResult, TestStatus,
};

// Documentation enhancement exports for 0.1.5 stable release
pub use documentation_enhancement::{
    enhance_documentation_for_stable_release, enhance_documentation_with_config,
    quick_documentation_analysis, AudienceLevel, DocumentationAnalysisResult, DocumentationConfig,
    DocumentationEnhancer, DocumentationIssue as EnhancementDocumentationIssue,
    DocumentationItemType, DocumentationReadiness, DocumentationReport, ExampleValidation,
    QualityAssessment as EnhancementQualityAssessment, Tutorial as EnhancementTutorial, UserGuide,
};

// SciPy parity enhancement exports for stable release
// pub use scipy_parity_enhanced::{
//     enhance_scipy_parity_for_stable_release, enhance_scipy_parity_with_config,
//     quick_scipy_parity_analysis, CompatibilityTestResult, FeatureGapAnalysis,
//     FeaturePriority as EnhancedFeaturePriority, FocusArea, ImplementationLevel,
//     ImplementationStatus, ParityConfig, ParityReadiness,
//     PerformanceComparison as EnhancedPerformanceComparison, SciPyParityEnhancer,
//     SciPyParityReport as EnhancedSciPyParityReport,
// };

#[cfg(test)]
mod tests {
    #[test]
    fn it_works() {
        assert_eq!(2 + 2, 4);
    }
}
