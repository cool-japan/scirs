//! Advanced interpolation methods for specialized use cases.
//!
//! This module provides sophisticated interpolation algorithms that go beyond basic
//! linear and polynomial methods. These methods are designed for specific types of
//! interpolation problems and data characteristics.
//!
//! ## Available Methods
//!
//! ### Scattered Data Interpolation
//! - **`RBFInterpolator`** - Radial Basis Function interpolation for irregular data
//! - **`EnhancedRBFInterpolator`** - RBF with automatic parameter selection
//! - **`ThinPlateSpline`** - Smooth interpolation minimizing bending energy
//!
//! ### Uncertainty Quantification
//! - **`KrigingInterpolator`** - Gaussian process regression with error estimates
//! - **`EnhancedKriging`** - Advanced kriging with directional correlations
//! - **`FastKriging`** - Approximate kriging for large datasets (local neighbourhoods,
//!   fixed-rank FITC model, tapered covariance, hierarchical low-rank factorization)
//!
//! ### Robust Methods
//! - **`AkimaSpline`** - Robust spline interpolation with outlier resistance
//! - **`BarycentricInterpolator`** - Numerically stable polynomial interpolation
//!
//! ## Choosing the Right Method
//!
//! ### For Scattered 2D/3D Data
//! ```rust
//! use scirs2_interpolate::advanced::rbf::{RBFInterpolator, RBFKernel};
//! // Use RBF with Gaussian kernel for smooth functions
//! // Use Thin Plate Spline for natural-looking surfaces
//! ```
//!
//! ### When You Need Uncertainty Estimates
//! ```rust
//! use scirs2_interpolate::advanced::kriging::KrigingInterpolator;
//! // Kriging provides both interpolated values and confidence intervals
//! ```
//!
//! ### For Noisy or Outlier-Prone Data
//! ```rust
//! use scirs2_interpolate::advanced::akima::AkimaSpline;
//! // Akima splines are less sensitive to outliers than cubic splines
//! ```
//!
//! ## Performance Considerations
//!
//! | Method | Construction Time | Evaluation Time | Memory Usage | Best For |
//! |--------|------------------|-----------------|--------------|----------|
//! | RBF | O(n³) | O(n) | O(n²) | Small to medium datasets |
//! | Kriging | O(n³) | O(n) | O(n²) | When uncertainty is needed |
//! | Fast Kriging, local (`k` neighbours) | O(n log n) | O(k³) | O(n) | Many points, few predictions |
//! | Fast Kriging, fixed rank `r` (FITC) | O(n r²) | O(r²) | O(n r), then O(r²) | Smooth fields, many predictions |
//! | Fast Kriging, tapering (`m` points in range) | sparse Cholesky: O(n m²) in 1-D, about O((n m)^1.5) in 2-D, O(n² m) in 3-D | sparse triangular solve, at most the size of the factor | size of the factor | Short correlation range |
//! | Fast Kriging, HODLR (block rank `r`, `L = log₂(n / leaf)` levels) | compression at most O(n² r) while the blocks have at most 2²⁰ entries, O(n r² L) for larger ones; factorization O(n r² L²) | O(n r L) | O(n r L) | Nearly exact kriging when the block ranks are small (1-D data, smooth covariances) |
//! | Thin Plate | O(n³) | O(n) | O(n²) | Smooth natural surfaces |
//! | Akima | O(n) | O(log n) | O(n) | 1D robust interpolation |
//!
//! The costs of the fast kriging methods, and what each of them approximates, are
//! derived in the documentation of [`fast_kriging`].

pub mod akima;
pub mod barycentric;
pub mod enhanced_kriging;
pub mod enhanced_rbf;
// Approximate kriging for large datasets: local kriging, the FITC fixed-rank
// model, covariance tapering with a sparse Cholesky factorization and a HODLR
// factorization (implemented in `fast_kriging_reexports.rs` and the files of
// `fast_kriging_reexports/`; the directory `fast_kriging/` is not compiled).
pub mod fast_kriging_reexports;
// The name the module is used under
pub use fast_kriging_reexports as fast_kriging;
pub mod kriging;
pub mod rbf;
pub mod thinplate;
