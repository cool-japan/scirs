#![allow(clippy::too_many_arguments)]
#![allow(dead_code)]

use crate::advanced::rbf::{RBFInterpolator, RBFKernel};
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::AugmentedSystem;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Sub};

/// Helper to convert f64 constants to generic Float type
#[inline(always)]
fn const_f64<F: Float + FromPrimitive>(value: f64) -> F {
    F::from(value).expect("Failed to convert constant to target float type")
}

/// Additional radial basis function kernels for specialized applications
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnhancedRBFKernel {
    /// Matern kernel with parameter ν=1/2: exp(-r/ε)
    Matern12,
    /// Matern kernel with parameter ν=3/2: exp(-√3·r/ε)·(1+√3·r/ε)
    Matern32,
    /// Matern kernel with parameter ν=5/2: exp(-√5·r/ε)·(1+√5·r/ε+5r²/(3ε²))
    Matern52,
    /// Wendland kernel with compact support: (1-r/ε)⁴·(1+4r/ε) for r < ε, 0 otherwise
    Wendland,
    /// Gaussian with locally adapted width: the width at centre `j` is `epsilon * rho_j / mean(rho)`,
    /// `rho_j` being the distance from `x_j` to its nearest neighbour (narrow in dense regions,
    /// wide in sparse ones; the system matrix is then not symmetric)
    AdaptiveGaussian,
    /// Polyharmonic spline kernel r^k (k=1,3,5,...)
    Polyharmonic(usize),
    /// Beckert-Wendland kernel with compact support and flexible smoothness
    BeckertWendland(f64),
}

impl EnhancedRBFKernel {
    /// The sign `s` (`-1.0` or `+1.0`) with which `lambda` enters the diagonal of the system,
    /// `K + s lambda I`.  The Matern, Wendland, Beckert-Wendland and adaptive Gaussian kernels
    /// are positive definite (`+1`); `Polyharmonic(k)` follows
    /// [`crate::polyharmonic::smoothing_sign`]: `-1` for `k mod 4` in `{0, 1}`, `+1` otherwise.
    pub fn smoothing_sign(self) -> f64 {
        match self {
            EnhancedRBFKernel::Polyharmonic(k) => crate::polyharmonic::smoothing_sign(k),
            _ => 1.0,
        }
    }
}

/// Strategy for selecting kernel width parameters
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelWidthStrategy {
    /// Use a fixed value for the width parameter
    Fixed,
    /// Calculate width based on mean distance between points
    MeanDistance,
    /// Calculate width based on the maximum distance to nearest neighbor for each point
    MaxNearestNeighbor,
    /// Use k-fold cross-validation to find optimal width
    CrossValidation(usize),
    /// Use generalized cross-validation to find optimal width
    GeneralizedCV,
    /// Use leave-one-out cross-validation to find optimal width
    LeaveOneOut,
}

/// Enhanced RBF interpolator with advanced capabilities:
/// - Multiple kernel options with specialized functionality
/// - Automatic parameter selection
/// - Support for anisotropic distance metrics
/// - Multi-scale RBF approach for complex surfaces
/// - Regularization options for improved stability
#[derive(Debug, Clone)]
pub struct EnhancedRBFInterpolator<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    /// Coordinates of sample points
    points: Array2<F>,
    /// Values at the sample points
    values: Array1<F>,
    /// RBF coefficients for the interpolation
    coefficients: Array1<F>,
    /// Standard or enhanced kernel function to use
    kernel: KernelType<F>,
    /// Width parameter for the kernel (epsilon)
    epsilon: F,
    /// Strategy for selecting the width parameter
    width_strategy: KernelWidthStrategy,
    /// Scale factor for each dimension (for anisotropic interpolation)
    scale_factors: Array1<F>,
    /// Regularization parameter
    lambda: F,
    /// Whether the interpolator uses a polynomial trend
    use_polynomial: bool,
    /// Whether to use the multi-scale approach
    use_multiscale: bool,
    /// Scale parameters for multi-scale approach
    scale_parameters: Option<Array1<F>>,
    /// Relative kernel width of every centre (all ones except for the adaptive Gaussian)
    width_ratios: Array1<F>,
    /// Marker for generic type
    _phantom: PhantomData<F>,
}

/// Union type for standard and enhanced kernel functions
#[derive(Debug, Clone, Copy)]
pub enum KernelType<
    F: Float
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
> {
    /// Standard RBF kernel
    Standard(RBFKernel),
    /// Enhanced RBF kernel
    Enhanced(EnhancedRBFKernel),
    /// A numeric kernel ID without a function behind it.  There is no kernel registry, so
    /// building an interpolator with this variant is an **error**; use
    /// [`KernelType::CustomFn`] to supply your own kernel.
    Custom(usize, PhantomData<F>),
    /// A user-supplied radial kernel `phi(r, epsilon)`, with `r` the (scaled) distance and
    /// `epsilon` the width parameter.  It must be symmetric positive definite (or conditionally
    /// positive definite together with a polynomial trend) for the system to be solvable.
    CustomFn(fn(F, F) -> F),
}

impl<
        F: Float
            + Debug
            + Display
            + Sub<Output = F>
            + Div<Output = F>
            + Mul<Output = F>
            + Add<Output = F>
            + std::ops::AddAssign
            + std::ops::SubAssign
            + std::ops::MulAssign
            + std::ops::DivAssign
            + std::ops::RemAssign,
    > KernelType<F>
{
    /// The sign `s` (`-1.0` or `+1.0`) with which `lambda` enters the diagonal of the system,
    /// `K + s lambda I`: [`RBFKernel::smoothing_sign`] for the standard kernels,
    /// [`EnhancedRBFKernel::smoothing_sign`] for the enhanced ones.  A user-supplied
    /// [`KernelType::CustomFn`] has no knowable sign: it gets `+1`, so the function must be
    /// the *conditionally positive definite* orientation of the kernel (`c^T K c > 0` on the
    /// complement of the polynomials), i.e. SciPy's sign convention; a kernel that is
    /// conditionally negative definite as written must be negated by the caller.
    pub fn smoothing_sign(&self) -> f64 {
        match self {
            KernelType::Standard(k) => k.smoothing_sign(),
            KernelType::Enhanced(k) => k.smoothing_sign(),
            KernelType::Custom(_, _) | KernelType::CustomFn(_) => 1.0,
        }
    }
}

/// Builder for EnhancedRBFInterpolator
///
/// # Defaults
///
/// | setting | default |
/// |---|---|
/// | kernel | Gaussian |
/// | `epsilon` | `1` (fixed width strategy) |
/// | `lambda` (regularization added, with the sign `s` of the kernel, to the diagonal of the kernel matrix) | **`1e-10`** |
/// | polynomial trend | off |
/// | multi-scale | off |
///
/// # The diagonal term and its sign
///
/// The system solved is `[[sum_s K_s + s_k lambda I, P], [P^T, 0]] [c; d] = [y; 0]` with
/// `s_k = `[`KernelType::smoothing_sign`]: `-1` for the linear, multiquadric and quintic
/// kernels and `Polyharmonic(k)` with `k mod 4` in `{0, 1}` (kernels whose negative is
/// conditionally positive definite, SciPy's `-r`, `-sqrt(r^2 + 1)`, `-r^5`), `+1` for all
/// others (Gaussian, inverse multiquadric, thin plate spline, cubic, Matern, Wendland,
/// Beckert-Wendland, adaptive Gaussian, `Polyharmonic(k)` with `k mod 4` in `{2, 3}`, and any
/// [`KernelType::CustomFn`], which must therefore be the conditionally positive definite
/// orientation).  With the sign, `lambda > 0` is a genuine smoothing for every kernel when the
/// polynomial trend is at least as large as the order of conditional positive definiteness
/// minus one (the affine trend: enough for linear, multiquadric, thin plate, cubic,
/// `Polyharmonic(1..=3)`; **not** enough for quintic and `Polyharmonic(4)`, `Polyharmonic(5)`,
/// which need degree 2).  Without a trend, or with a too small one, `lambda` is a ridge, not a
/// smoothing spline: the conditionally positive definite kernel matrix has a few non-positive
/// eigenvalues on the complement of the trend and the system is singular where `lambda`
/// equals the magnitude of one of them (a numerically singular system is an error).  Equal
/// to SciPy's `RBFInterpolator` with the mapped kernel, `degree = 1` (or `-1`),
/// `smoothing = lambda` (`epsilon = 1/eps`, `smoothing = lambda/eps` for the multiquadric,
/// `lambda * eps` for the inverse multiquadric).
///
/// **Behaviour change:** earlier releases added `+lambda I` for all kernels, which is
/// anti-smoothing for linear, multiquadric, quintic and `Polyharmonic(1, 4, 5, ...)`.  The
/// default `lambda = 1e-10` changes sign for these kernels accordingly (a relative effect of
/// the order `1e-10`).
///
/// The default `lambda = 1e-10` is a tiny ridge that is present unless you call
/// [`with_lambda`](Self::with_lambda); `with_lambda(0.0)` removes it and the system is then
/// solved exactly as given (the interpolant reproduces the data to the accuracy the
/// conditioning allows, and a numerically singular system is an error).
///
/// # Multi-scale interpolants
///
/// With [`with_multiscale(true)`](Self::with_multiscale) the interpolant is
/// `f(x) = sum_s sum_i c_{s,i} phi(|x - x_i|; epsilon_s) + p(x)` with one weight per centre
/// and per scale.  Only `n` data conditions are available for these `n * n_scales` unknowns,
/// so the solution that is returned is the minimum-norm one in the sense of the sum of the
/// kernel spaces: it minimizes `sum_s c_s^T K_s c_s` subject to interpolating the data, which
/// gives the same weights in every scale, `c_{s,i} = c_i`, with `c` the solution of
/// `(sum_s K_s + lambda I) c = y` (plus the polynomial rows).  With `lambda = 0` the data are
/// reproduced.
#[derive(Debug, Clone)]
pub struct EnhancedRBFBuilder<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    kernel: KernelType<F>,
    epsilon: F,
    width_strategy: KernelWidthStrategy,
    scale_factors: Option<Array1<F>>,
    lambda: F,
    use_polynomial: bool,
    use_multiscale: bool,
    scale_parameters: Option<Array1<F>>,
    _phantom: PhantomData<F>,
}

impl<F> Default for EnhancedRBFBuilder<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<F> EnhancedRBFBuilder<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    /// Create a new builder for EnhancedRBFInterpolator
    ///
    /// The defaults are listed in the [`EnhancedRBFBuilder`] documentation; note that
    /// `lambda` defaults to `1e-10`, not to zero.
    pub fn new() -> Self {
        Self {
            kernel: KernelType::Standard(RBFKernel::Gaussian),
            epsilon: F::from_f64(1.0).expect("Operation failed"),
            width_strategy: KernelWidthStrategy::Fixed,
            scale_factors: None,
            lambda: F::from_f64(1e-10).expect("Operation failed"),
            use_polynomial: false,
            use_multiscale: false,
            scale_parameters: None,
            _phantom: PhantomData,
        }
    }

    /// Set the kernel function
    pub fn with_kernel(mut self, kernel: KernelType<F>) -> Self {
        self.kernel = kernel;
        self
    }

    /// Set the standard RBF kernel
    pub fn with_standard_kernel(mut self, kernel: RBFKernel) -> Self {
        self.kernel = KernelType::Standard(kernel);
        self
    }

    /// Set the enhanced RBF kernel
    pub fn with_enhanced_kernel(mut self, kernel: EnhancedRBFKernel) -> Self {
        self.kernel = KernelType::Enhanced(kernel);
        self
    }

    /// Set a fixed width parameter (epsilon)
    pub fn with_epsilon(mut self, epsilon: F) -> Self {
        if epsilon <= F::zero() {
            panic!("epsilon must be positive");
        }
        self.epsilon = epsilon;
        self.width_strategy = KernelWidthStrategy::Fixed;
        self
    }

    /// Set the strategy for selecting the width parameter
    pub fn with_width_strategy(mut self, strategy: KernelWidthStrategy) -> Self {
        self.width_strategy = strategy;
        self
    }

    /// Set anisotropic scale factors for each dimension
    pub fn with_scale_factors(mut self, scalefactors: Array1<F>) -> Self {
        // Ensure all scale _factors are positive
        if scalefactors.iter().any(|&s| s <= F::zero()) {
            panic!("scale _factors must be positive");
        }
        self.scale_factors = Some(scalefactors);
        self
    }

    /// Set the regularization parameter `lambda >= 0`, added to the diagonal of the kernel
    /// matrix as `s lambda` with the sign `s = `[`KernelType::smoothing_sign`] of the kernel
    /// (see the builder documentation: `-1` for linear, multiquadric, quintic and
    /// `Polyharmonic(1, 4, 5, ...)`, `+1` otherwise).  The default is `1e-10`; `0.0` is
    /// honoured exactly (no regularization at all).
    pub fn with_lambda(mut self, lambda: F) -> Self {
        if lambda < F::zero() {
            panic!("lambda must be non-negative");
        }
        self.lambda = lambda;
        self
    }

    /// Enable or disable using a polynomial trend
    pub fn with_polynomial(mut self, usepolynomial: bool) -> Self {
        self.use_polynomial = usepolynomial;
        self
    }

    /// Enable or disable the multi-scale approach
    pub fn with_multiscale(mut self, usemultiscale: bool) -> Self {
        self.use_multiscale = usemultiscale;
        self
    }

    /// Set scale parameters for multi-scale approach
    pub fn with_scale_parameters(mut self, scaleparameters: Array1<F>) -> Self {
        if scaleparameters.iter().any(|&s| s <= F::zero()) {
            panic!("scale _parameters must be positive");
        }
        self.scale_parameters = Some(scaleparameters);
        self
    }

    /// Get the width strategy
    pub fn width_strategy(&self) -> KernelWidthStrategy {
        self.width_strategy
    }

    /// Get the lambda regularization parameter (`1e-10` unless set with `with_lambda`)
    pub fn lambda(&self) -> F {
        self.lambda
    }

    /// Build the EnhancedRBFInterpolator
    ///
    /// # Errors
    ///
    /// Mismatched dimensions, a [`KernelType::Custom`] kernel (an ID without a function),
    /// `GeneralizedCV` with `lambda = 0`, and numerically singular systems.
    ///
    /// # Conditioning
    ///
    /// A system whose estimated 1-norm condition number exceeds `1/ε` (`ε` the machine epsilon of
    /// the scalar type, `rcond < ε`) is refused with
    /// [`InterpolateError::NumericalInstability`](crate::error::InterpolateError): no digit of the
    /// solution is determined in that precision.  Use a smaller shape parameter, an explicit
    /// smoothing / nugget / regularization term, or remove nearly coincident points.  The
    /// condition number ([`LuFactorization::factor_checked`](crate::numerical_stability_modules::dense::LuFactorization::factor_checked),
    /// from the LU factors) is the 1-norm condition number itself for systems of at most 128
    /// unknowns and a lower bound of it above (see
    /// [`norm_estimate`](crate::numerical_stability_modules::norm_estimate), which states how
    /// far below the lower bound has been seen to fall); no safety factor is applied, so a
    /// system of more than 128 unknowns beyond `1/ε` can still be accepted; for an accepted fit the error of the surface at `x` is of the order
    /// `Λ(x) κ ε max|y|` (`Λ(x) = ‖A⁻¹ k(x)‖₁`).
    pub fn build(
        self,
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
    ) -> InterpolateResult<EnhancedRBFInterpolator<F>> {
        if let KernelType::Custom(id, _) = self.kernel {
            return Err(InterpolateError::NotImplemented(format!(
                "KernelType::Custom({id}) is only a numeric ID: there is no kernel registry to \
                 look the function up in. Supply the function itself with KernelType::CustomFn, \
                 or use a Standard/Enhanced kernel"
            )));
        }
        // Validate inputs
        if points.shape()[0] != values.len() {
            return Err(InterpolateError::DimensionMismatch(
                "number of points must match number of values".to_string(),
            ));
        }

        let n_points = points.shape()[0];
        let n_dims = points.shape()[1];

        // Set up scale factors
        let scale_factors = match self.scale_factors {
            Some(factors) => {
                if factors.len() != n_dims {
                    return Err(InterpolateError::DimensionMismatch(
                        "number of scale factors must match dimension of points".to_string(),
                    ));
                }
                factors
            }
            None => Array1::from_elem(n_dims, F::one()),
        };

        // Determine epsilon based on the strategy
        let epsilon = match self.width_strategy {
            KernelWidthStrategy::Fixed => self.epsilon,
            KernelWidthStrategy::MeanDistance => {
                // Calculate mean distance between all pairs of points
                let mut total_dist = F::zero();
                let mut pair_count = 0;

                for i in 0..n_points {
                    for j in i + 1..n_points {
                        let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                        let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                        total_dist += Self::scaled_distance(&point_i, &point_j, &scale_factors);
                        pair_count += 1;
                    }
                }

                if pair_count == 0 {
                    // Handle case with only one point or no points
                    self.epsilon
                } else {
                    total_dist / F::from_usize(pair_count).expect("Operation failed")
                }
            }
            KernelWidthStrategy::MaxNearestNeighbor => {
                // Find maximum distance to nearest neighbor for each point
                let mut max_min_dist = F::zero();

                for i in 0..n_points {
                    let mut min_dist = F::infinity();
                    for j in 0..n_points {
                        if i != j {
                            let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                            let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                            let dist = Self::scaled_distance(&point_i, &point_j, &scale_factors);
                            if dist < min_dist {
                                min_dist = dist;
                            }
                        }
                    }
                    if min_dist > max_min_dist {
                        max_min_dist = min_dist;
                    }
                }

                max_min_dist
            }
            KernelWidthStrategy::CrossValidation(k) => {
                // K-fold cross-validation to find optimal epsilon
                Self::optimize_epsilon_cv(
                    points,
                    values,
                    k,
                    &scale_factors,
                    self.kernel,
                    self.lambda,
                    self.use_polynomial,
                )?
            }
            KernelWidthStrategy::GeneralizedCV => {
                // Generalized cross-validation
                Self::optimize_epsilon_gcv(
                    points,
                    values,
                    &scale_factors,
                    self.kernel,
                    self.lambda,
                    self.use_polynomial,
                )?
            }
            KernelWidthStrategy::LeaveOneOut => {
                // Leave-one-out cross-validation
                Self::optimize_epsilon_loo(
                    points,
                    values,
                    &scale_factors,
                    self.kernel,
                    self.lambda,
                    self.use_polynomial,
                )?
            }
        };

        // For multi-scale, set up scale parameters
        let scale_parameters = if self.use_multiscale {
            match self.scale_parameters {
                Some(params) => params,
                None => {
                    // Default: geometric sequence of scales
                    let n_scales = 3; // Default number of scales
                    let min_scale = epsilon * F::from_f64(0.1).expect("Test/example failed");
                    let max_scale = epsilon * F::from_f64(10.0).expect("Test/example failed");
                    let ratio = (max_scale / min_scale)
                        .powf(F::one() / F::from_usize(n_scales - 1).expect("Operation failed"));

                    let mut scales = Array1::zeros(n_scales);
                    let mut current_scale = min_scale;
                    for i in 0..n_scales {
                        scales[i] = current_scale;
                        current_scale *= ratio;
                    }
                    scales
                }
            }
        } else {
            // Create a default single-scale parameter when not using multiscale
            let mut default_scale = Array1::zeros(1);
            default_scale[0] = epsilon;
            default_scale
        };

        // Build the interpolation system and solve for coefficients
        let (coefficients, width_ratios) = if self.use_multiscale {
            // Multi-scale approach: sum of the kernels of all scales (see the builder docs)
            Self::compute_multiscale_coefficients(
                points,
                values,
                &scale_parameters,
                &scale_factors,
                self.kernel,
                self.lambda,
                self.use_polynomial,
            )?
        } else {
            // Single-scale approach
            Self::fit_single_scale(
                points,
                values,
                epsilon,
                &scale_factors,
                self.kernel,
                self.lambda,
                self.use_polynomial,
            )?
        };

        Ok(EnhancedRBFInterpolator {
            points: points.to_owned(),
            values: values.to_owned(),
            coefficients,
            kernel: self.kernel,
            epsilon,
            width_strategy: self.width_strategy,
            scale_factors,
            lambda: self.lambda,
            use_polynomial: self.use_polynomial,
            use_multiscale: self.use_multiscale,
            scale_parameters: Some(scale_parameters),
            width_ratios,
            _phantom: PhantomData,
        })
    }

    /// Relative kernel width of every centre.
    ///
    /// All ones for every kernel except [`EnhancedRBFKernel::AdaptiveGaussian`], whose width at
    /// centre `j` is `epsilon * rho_j / mean(rho)` with `rho_j` the (scaled) distance from
    /// `x_j` to its nearest neighbour: narrow where the data are dense, wide where they are
    /// sparse, with `epsilon` the overall scale.
    fn width_ratios(
        points: &ArrayView2<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
    ) -> InterpolateResult<Array1<F>> {
        let n_points = points.shape()[0];
        let mut ratios = Array1::from_elem(n_points, F::one());
        let adaptive = matches!(
            kernel,
            KernelType::Enhanced(EnhancedRBFKernel::AdaptiveGaussian)
        );
        if !adaptive || n_points < 2 {
            return Ok(ratios);
        }
        let mut rho = Array1::<F>::zeros(n_points);
        for i in 0..n_points {
            let mut nearest = F::infinity();
            for j in 0..n_points {
                if i != j {
                    let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                    let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                    let dist = Self::scaled_distance(&point_i, &point_j, scale_factors);
                    if dist < nearest {
                        nearest = dist;
                    }
                }
            }
            // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(nearest > F::zero()) {
                return Err(InterpolateError::invalid_input(format!(
                    "the adaptive Gaussian kernel needs distinct points: point {i} has a \
                     coincident neighbour"
                )));
            }
            rho[i] = nearest;
        }
        let mean = rho.iter().fold(F::zero(), |s, v| s + *v)
            / F::from_usize(n_points).unwrap_or_else(F::one);
        for i in 0..n_points {
            ratios[i] = rho[i] / mean;
        }
        Ok(ratios)
    }

    /// Kernel matrix `K_ij = phi(r_ij; epsilon * ratio_j)`.
    fn kernel_matrix(
        points: &ArrayView2<F>,
        epsilon: F,
        ratios: &Array1<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
    ) -> Array2<F> {
        let n_points = points.shape()[0];
        let mut a_matrix = Array2::<F>::zeros((n_points, n_points));
        for i in 0..n_points {
            for j in 0..n_points {
                let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                let r = Self::scaled_distance(&point_i, &point_j, scale_factors);
                a_matrix[[i, j]] = Self::evaluate_kernel(r, epsilon * ratios[j], kernel);
            }
        }
        a_matrix
    }

    /// Polynomial (affine) block `[1, x_1, ..., x_d]` (`n x (d + 1)`, or `n x 0`).
    fn polynomial_matrix(points: &ArrayView2<F>, use_polynomial: bool) -> Array2<F> {
        let n_points = points.shape()[0];
        let n_dims = points.shape()[1];
        let n_poly = if use_polynomial { n_dims + 1 } else { 0 };
        let mut p = Array2::<F>::zeros((n_points, n_poly));
        if use_polynomial {
            for i in 0..n_points {
                p[[i, 0]] = F::one();
                for j in 0..n_dims {
                    p[[i, 1 + j]] = points[[i, j]];
                }
            }
        }
        p
    }

    /// The linear system of the interpolant `sum_s sum_i c_i phi(r; epsilon_s * ratio_i) + p(x)`
    /// with the weights `c_i` shared by all scales:
    ///
    /// ```text
    /// [ sum_s K_s + s lambda I   P ] [ c ]   [ y ]
    /// [          P^T           0 ] [ d ] = [ 0 ]
    /// ```
    ///
    /// (`P` only with a polynomial trend; `scale_parameters` has one entry for the single-scale
    /// interpolator.)  See [`EnhancedRBFBuilder::with_multiscale`] for the multi-scale
    /// definition.
    fn assemble_system(
        points: &ArrayView2<F>,
        scale_parameters: &Array1<F>,
        ratios: &Array1<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<AugmentedSystem<F>> {
        let n_points = points.shape()[0];
        let mut k = Array2::<F>::zeros((n_points, n_points));
        for &epsilon in scale_parameters.iter() {
            let k_scale = Self::kernel_matrix(points, epsilon, ratios, scale_factors, kernel);
            k = k + k_scale;
        }
        if lambda > F::zero() {
            // signed: K + s lambda I, s = -1 for the kernels whose negative is conditionally
            // positive definite (see `KernelType::smoothing_sign`)
            let signed = if kernel.smoothing_sign() < 0.0 {
                F::zero() - lambda
            } else {
                lambda
            };
            for i in 0..n_points {
                k[[i, i]] += signed;
            }
        }
        let p = Self::polynomial_matrix(points, use_polynomial);
        AugmentedSystem::assemble(&k.view(), &p.view())
    }

    /// Coefficient vector of the single-scale interpolant: `[c (n), d (d + 1 with polynomial)]`,
    /// and the width ratios used.
    fn fit_single_scale(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        epsilon: F,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<(Array1<F>, Array1<F>)> {
        let ratios = Self::width_ratios(points, scale_factors, kernel)?;
        let scales = Array1::from_elem(1, epsilon);
        let system = Self::assemble_system(
            points,
            &scales,
            &ratios,
            scale_factors,
            kernel,
            lambda,
            use_polynomial,
        )?;
        let (c, d) = system.solve(values).map_err(Self::describe_solve_error)?;
        let mut coefficients = Array1::<F>::zeros(c.len() + d.len());
        for (i, v) in c.iter().chain(d.iter()).enumerate() {
            coefficients[i] = *v;
        }
        Ok((coefficients, ratios))
    }

    /// Compute RBF coefficients for single-scale interpolation
    fn compute_coefficients(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        epsilon: F,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<Array1<F>> {
        Self::fit_single_scale(
            points,
            values,
            epsilon,
            scale_factors,
            kernel,
            lambda,
            use_polynomial,
        )
        .map(|(coefficients, _)| coefficients)
    }

    /// Compute RBF coefficients for multi-scale interpolation
    ///
    /// The returned vector has the layout the evaluator reads: `n_scales` blocks of `n`
    /// weights (block `s` belongs to the width `scale_parameters[s]`), then the polynomial
    /// coefficients.  The system has `n_scales * n` unknowns but only `n` data conditions; the
    /// solution returned is the **minimum-norm interpolant in the native norm of the sum of
    /// the kernel spaces**: it minimizes `sum_s c_s^T K_s c_s` (the squared RKHS norms of the
    /// per-scale parts) subject to the data conditions, which gives identical weights
    /// `c_{s,i} = c_i` in every scale, with `c` the solution of the `n x n` system
    /// `(sum_s K_s + lambda I) c = y` (plus the polynomial rows).  With `lambda = 0` the data
    /// are reproduced exactly.
    fn compute_multiscale_coefficients(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        scale_parameters: &Array1<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<(Array1<F>, Array1<F>)> {
        let n_points = points.shape()[0];
        let n_scales = scale_parameters.len();
        let ratios = Self::width_ratios(points, scale_factors, kernel)?;
        let system = Self::assemble_system(
            points,
            scale_parameters,
            &ratios,
            scale_factors,
            kernel,
            lambda,
            use_polynomial,
        )?;
        let (c, d) = system.solve(values).map_err(Self::describe_solve_error)?;
        let mut coefficients = Array1::<F>::zeros(n_points * n_scales + d.len());
        for s in 0..n_scales {
            for i in 0..n_points {
                coefficients[s * n_points + i] = c[i];
            }
        }
        for (j, v) in d.iter().enumerate() {
            coefficients[n_points * n_scales + j] = *v;
        }
        Ok((coefficients, ratios))
    }

    fn describe_solve_error(error: InterpolateError) -> InterpolateError {
        match error {
            InterpolateError::NumericalInstability { message } => {
                InterpolateError::NumericalInstability {
                    message: format!("enhanced RBF system cannot be solved: {message}"),
                }
            }
            other => other,
        }
    }

    /// Calculate the Euclidean distance between two points with anisotropic scaling
    fn scaled_distance(p1: &ArrayView1<F>, p2: &ArrayView1<F>, scalefactors: &Array1<F>) -> F {
        let mut sum_sq = F::zero();
        for ((&x1, &x2), &scale) in p1.iter().zip(p2.iter()).zip(scalefactors.iter()) {
            let diff = (x1 - x2) / scale;
            sum_sq += diff * diff;
        }
        sum_sq.sqrt()
    }

    /// Candidate widths: multiples of the mean pairwise distance.
    fn candidate_epsilons(points: &ArrayView2<F>, scale_factors: &Array1<F>) -> Vec<F> {
        let mean_dist = Self::calculate_mean_distance(points, scale_factors);
        [0.1, 0.5, 1.0, 2.0, 5.0]
            .iter()
            .map(|f| mean_dist * const_f64::<F>(*f))
            .collect()
    }

    /// The candidate with the smallest finite score; an error if no candidate gives a
    /// solvable system.
    fn best_candidate(
        candidates: &[F],
        mut score: impl FnMut(F) -> InterpolateResult<F>,
        what: &str,
    ) -> InterpolateResult<F> {
        let mut best: Option<(F, F)> = None;
        let mut last_error: Option<InterpolateError> = None;
        for &epsilon in candidates {
            match score(epsilon) {
                Ok(value) if value.is_finite() => {
                    if best.is_none_or(|(_, b)| value < b) {
                        best = Some((epsilon, value));
                    }
                }
                Ok(_) => {}
                Err(e) => last_error = Some(e),
            }
        }
        match best {
            Some((epsilon, _)) => Ok(epsilon),
            None => Err(InterpolateError::ComputationError(format!(
                "{what}: none of the candidate widths gives a solvable system{}",
                last_error.map_or(String::new(), |e| format!(" (last error: {e})"))
            ))),
        }
    }

    /// Prediction at `query` of a single-scale fit (`coefficients` as returned by
    /// [`fit_single_scale`](Self::fit_single_scale)).
    fn predict_single_scale(
        train_points: &ArrayView2<F>,
        coefficients: &Array1<F>,
        ratios: &Array1<F>,
        query: &ArrayView1<F>,
        epsilon: F,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        use_polynomial: bool,
    ) -> F {
        let n_train = train_points.shape()[0];
        let n_dims = train_points.shape()[1];
        let mut value = F::zero();
        for j in 0..n_train {
            let center = train_points.slice(scirs2_core::ndarray::s![j, ..]);
            let r = Self::scaled_distance(query, &center, scale_factors);
            value += coefficients[j] * Self::evaluate_kernel(r, epsilon * ratios[j], kernel);
        }
        if use_polynomial {
            value += coefficients[n_train];
            for d in 0..n_dims {
                value += coefficients[n_train + 1 + d] * query[d];
            }
        }
        value
    }

    /// Optimize epsilon using k-fold cross-validation (the system is refitted on every
    /// training set; the score is the summed squared validation error)
    fn optimize_epsilon_cv(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        k_folds: usize,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<F> {
        let n_points = points.shape()[0];
        if k_folds < 2 || k_folds > n_points {
            return Err(InterpolateError::invalid_input(format!(
                "k-fold cross-validation needs 2 <= k <= number of points ({n_points}), got {k_folds}"
            )));
        }
        let candidates = Self::candidate_epsilons(points, scale_factors);
        let fold_size = n_points / k_folds;
        Self::best_candidate(
            &candidates,
            |epsilon| {
                let mut total_error = F::zero();
                for fold in 0..k_folds {
                    let start_idx = fold * fold_size;
                    let end_idx = if fold == k_folds - 1 {
                        n_points
                    } else {
                        (fold + 1) * fold_size
                    };
                    let val_indices: Vec<usize> = (start_idx..end_idx).collect();
                    let train_indices: Vec<usize> = (0..n_points)
                        .filter(|i| *i < start_idx || *i >= end_idx)
                        .collect();
                    let train_points = Self::extract_points_subset(points, &train_indices);
                    let train_values = Self::extract_values_subset(values, &train_indices);
                    let (coefficients, ratios) = Self::fit_single_scale(
                        &train_points.view(),
                        &train_values.view(),
                        epsilon,
                        scale_factors,
                        kernel,
                        lambda,
                        use_polynomial,
                    )?;
                    for &val_idx in &val_indices {
                        let query = points.slice(scirs2_core::ndarray::s![val_idx, ..]);
                        let predicted = Self::predict_single_scale(
                            &train_points.view(),
                            &coefficients,
                            &ratios,
                            &query,
                            epsilon,
                            scale_factors,
                            kernel,
                            use_polynomial,
                        );
                        let error = predicted - values[val_idx];
                        total_error += error * error;
                    }
                }
                Ok(total_error)
            },
            "k-fold cross-validation",
        )
    }

    /// Optimize epsilon by generalized cross-validation: minimizes
    /// `n ||(I - H) y||² / tr(I - H)²` over the candidate widths, where `H` is the hat matrix of
    /// the regularized interpolant (see [`AugmentedSystem::gcv_score`]).  Requires
    /// `lambda > 0` (with `lambda = 0` the interpolant has `H = I` and the score is `0/0`).
    fn optimize_epsilon_gcv(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<F> {
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(lambda > F::zero()) {
            return Err(InterpolateError::invalid_input(
                "KernelWidthStrategy::GeneralizedCV needs a positive regularization (call \
                 with_lambda(l) with l > 0): an interpolant (lambda = 0) has hat matrix I and \
                 the GCV score is 0/0"
                    .to_string(),
            ));
        }
        let ratios = Self::width_ratios(points, scale_factors, kernel)?;
        let candidates = Self::candidate_epsilons(points, scale_factors);
        Self::best_candidate(
            &candidates,
            |epsilon| {
                let scales = Array1::from_elem(1, epsilon);
                let system = Self::assemble_system(
                    points,
                    &scales,
                    &ratios,
                    scale_factors,
                    kernel,
                    lambda,
                    use_polynomial,
                )?;
                system.gcv_score(values, lambda)
            },
            "generalized cross-validation",
        )
    }

    /// Optimize epsilon using leave-one-out cross-validation: minimizes the sum of the squared
    /// leave-one-out residuals, which are computed in closed form from the solved system,
    /// `e_i = c_i / (A^-1)_ii` (see [`AugmentedSystem::leave_one_out_residuals`]).
    fn optimize_epsilon_loo(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        scale_factors: &Array1<F>,
        kernel: KernelType<F>,
        lambda: F,
        use_polynomial: bool,
    ) -> InterpolateResult<F> {
        let ratios = Self::width_ratios(points, scale_factors, kernel)?;
        let candidates = Self::candidate_epsilons(points, scale_factors);
        Self::best_candidate(
            &candidates,
            |epsilon| {
                let scales = Array1::from_elem(1, epsilon);
                let system = Self::assemble_system(
                    points,
                    &scales,
                    &ratios,
                    scale_factors,
                    kernel,
                    lambda,
                    use_polynomial,
                )?;
                let residuals = system.leave_one_out_residuals(values)?;
                Ok(residuals.iter().fold(F::zero(), |s, e| s + *e * *e))
            },
            "leave-one-out cross-validation",
        )
    }

    /// Helper function to calculate mean distance between all pairs of points
    fn calculate_mean_distance(points: &ArrayView2<F>, scalefactors: &Array1<F>) -> F {
        let n_points = points.shape()[0];
        let mut total_dist = F::zero();
        let mut pair_count = 0;

        for i in 0..n_points {
            for j in i + 1..n_points {
                let point_i = points.slice(scirs2_core::ndarray::s![i, ..]);
                let point_j = points.slice(scirs2_core::ndarray::s![j, ..]);
                total_dist += Self::scaled_distance(&point_i, &point_j, scalefactors);
                pair_count += 1;
            }
        }

        if pair_count == 0 {
            F::one()
        } else {
            total_dist / F::from_usize(pair_count).expect("Operation failed")
        }
    }

    /// Helper function to extract a subset of points
    fn extract_points_subset(points: &ArrayView2<F>, indices: &[usize]) -> Array2<F> {
        let n_dims = points.shape()[1];
        let mut subset = Array2::zeros((indices.len(), n_dims));

        for (i, &idx) in indices.iter().enumerate() {
            for j in 0..n_dims {
                subset[[i, j]] = points[[idx, j]];
            }
        }

        subset
    }

    /// Helper function to extract a subset of values
    fn extract_values_subset(values: &ArrayView1<F>, indices: &[usize]) -> Array1<F> {
        let mut subset = Array1::zeros(indices.len());

        for (i, &idx) in indices.iter().enumerate() {
            subset[i] = values[idx];
        }

        subset
    }

    /// Evaluate the RBF kernel function (standard or enhanced)
    fn evaluate_kernel(r: F, epsilon: F, kernel: KernelType<F>) -> F {
        match kernel {
            KernelType::Standard(k) => Self::evaluate_standard_kernel(r, epsilon, k),
            KernelType::Enhanced(k) => Self::evaluate_enhanced_kernel(r, epsilon, k),
            KernelType::CustomFn(function) => function(r, epsilon),
            // `build` rejects `Custom` kernels, so no interpolator holds one; NaN (never a
            // plausible kernel value) makes any misuse loud instead of substituting a kernel.
            KernelType::Custom(_, _) => F::nan(),
        }
    }

    /// Evaluate a standard RBF kernel
    fn evaluate_standard_kernel(r: F, epsilon: F, kernel: RBFKernel) -> F {
        let eps2 = epsilon * epsilon;
        let r2 = r * r;

        match kernel {
            RBFKernel::Gaussian => (-r2 / eps2).exp(),
            RBFKernel::Multiquadric => (r2 + eps2).sqrt(),
            RBFKernel::InverseMultiquadric => F::one() / (r2 + eps2).sqrt(),
            RBFKernel::ThinPlateSpline => {
                if r == F::zero() {
                    return F::zero();
                }
                r2 * r.ln()
            }
            RBFKernel::Linear => r,
            RBFKernel::Cubic => r * r * r,
            RBFKernel::Quintic => r * r * r * r * r,
        }
    }

    /// Evaluate an enhanced RBF kernel
    fn evaluate_enhanced_kernel(r: F, epsilon: F, kernel: EnhancedRBFKernel) -> F {
        match kernel {
            EnhancedRBFKernel::Matern12 => {
                // Matern with ν=1/2: exp(-r/ε)
                (-r / epsilon).exp()
            }
            EnhancedRBFKernel::Matern32 => {
                // Matern with ν=3/2: exp(-√3·r/ε)·(1+√3·r/ε)
                let sqrt3 = F::from_f64(3.0).expect("Operation failed").sqrt();
                let arg = sqrt3 * r / epsilon;
                (-arg).exp() * (F::one() + arg)
            }
            EnhancedRBFKernel::Matern52 => {
                // Matern with ν=5/2: exp(-√5·r/ε)·(1+√5·r/ε+5r²/(3ε²))
                let sqrt5 = F::from_f64(5.0).expect("Operation failed").sqrt();
                let arg = sqrt5 * r / epsilon;
                let term1 = F::one() + arg;
                let term2 = arg * arg / F::from_f64(3.0).expect("Test/example failed");
                (-arg).exp() * (term1 + term2)
            }
            EnhancedRBFKernel::Wendland => {
                // Wendland kernel with compact support: (1-r/ε)⁴·(1+4r/ε) for r < ε, 0 otherwise
                if r >= epsilon {
                    return F::zero();
                }
                let q = F::one() - r / epsilon;
                let q4 = q * q * q * q;
                let term = F::one() + F::from_f64(4.0).expect("Operation failed") * r / epsilon;
                q4 * term
            }
            EnhancedRBFKernel::AdaptiveGaussian => {
                // Gaussian exp(-r^2/w^2); `epsilon` here is the local width w of the centre
                // (the overall epsilon times that centre's width ratio, see `width_ratios`).
                (-r * r / (epsilon * epsilon)).exp()
            }
            EnhancedRBFKernel::Polyharmonic(k) => {
                // Polyharmonic spline r^k
                // For even k, we use r^k·log(r)
                // For odd k, we use r^k
                let k_float = F::from_usize(k).expect("Test/example failed");

                if r == F::zero() {
                    return F::zero();
                }

                if k % 2 == 0 {
                    r.powf(k_float) * r.ln()
                } else {
                    r.powf(k_float)
                }
            }
            EnhancedRBFKernel::BeckertWendland(alpha) => {
                // Beckert-Wendland kernel with compact support and adjustable smoothness
                // (1-r/ε)^α for r < ε, 0 otherwise
                if r >= epsilon {
                    return F::zero();
                }
                let alpha = F::from_f64(alpha).expect("Test/example failed");
                (F::one() - r / epsilon).powf(alpha)
            }
        }
    }
}

impl<F> EnhancedRBFInterpolator<F>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    /// Create a builder for the enhanced RBF interpolator
    pub fn builder() -> EnhancedRBFBuilder<F> {
        EnhancedRBFBuilder::new()
    }

    /// Get the width strategy
    pub fn width_strategy(&self) -> KernelWidthStrategy {
        self.width_strategy
    }

    /// Get the lambda regularization parameter
    pub fn lambda(&self) -> F {
        self.lambda
    }

    /// Interpolate at new points
    pub fn interpolate(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Array1<F>> {
        // Check dimensions
        if querypoints.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::DimensionMismatch(
                "query _points must have the same dimension as sample _points".to_string(),
            ));
        }

        let n_query = querypoints.shape()[0];
        let n_points = self.points.shape()[0];
        let n_dims = self.points.shape()[1];
        let mut result = Array1::zeros(n_query);

        if self.use_multiscale {
            // Multi-scale evaluation
            let n_scales = self
                .scale_parameters
                .as_ref()
                .expect("Operation failed")
                .len();

            for q in 0..n_query {
                let query_point = querypoints.slice(scirs2_core::ndarray::s![q, ..]);
                let mut value = F::zero();

                // Evaluate contribution from each scale
                for scale_idx in 0..n_scales {
                    let epsilon =
                        self.scale_parameters.as_ref().expect("Operation failed")[scale_idx];

                    for i in 0..n_points {
                        let sample_point = self.points.slice(scirs2_core::ndarray::s![i, ..]);
                        let r = EnhancedRBFBuilder::<F>::scaled_distance(
                            &query_point,
                            &sample_point,
                            &self.scale_factors,
                        );
                        let rbf_value = EnhancedRBFBuilder::<F>::evaluate_kernel(
                            r,
                            epsilon * self.width_ratios[i],
                            self.kernel,
                        );
                        let coef_idx = scale_idx * n_points + i;
                        value += self.coefficients[coef_idx] * rbf_value;
                    }
                }

                // Add polynomial contribution if used
                if self.use_polynomial {
                    let poly_start = n_points * n_scales;
                    // Constant term
                    value += self.coefficients[poly_start];
                    // Linear terms
                    for j in 0..n_dims {
                        value += self.coefficients[poly_start + 1 + j] * query_point[j];
                    }
                }

                result[q] = value;
            }
        } else {
            // Single-scale evaluation
            for q in 0..n_query {
                let query_point = querypoints.slice(scirs2_core::ndarray::s![q, ..]);
                let mut value = F::zero();

                // Evaluate RBF contribution
                for i in 0..n_points {
                    let sample_point = self.points.slice(scirs2_core::ndarray::s![i, ..]);
                    let r = EnhancedRBFBuilder::<F>::scaled_distance(
                        &query_point,
                        &sample_point,
                        &self.scale_factors,
                    );
                    let rbf_value = EnhancedRBFBuilder::<F>::evaluate_kernel(
                        r,
                        self.epsilon * self.width_ratios[i],
                        self.kernel,
                    );
                    value += self.coefficients[i] * rbf_value;
                }

                // Add polynomial contribution if used
                if self.use_polynomial {
                    // Constant term
                    value += self.coefficients[n_points];
                    // Linear terms
                    for j in 0..n_dims {
                        value += self.coefficients[n_points + 1 + j] * query_point[j];
                    }
                }

                result[q] = value;
            }
        }

        Ok(result)
    }

    /// Calculate interpolation error at sample points
    pub fn calculate_error(&self) -> InterpolateResult<(F, F, F)> {
        // Evaluate at sample points
        let predicted = self.interpolate(&self.points.view())?;

        // Calculate various error metrics
        let mut max_error = F::zero();
        let mut sum_sq_error = F::zero();
        let mut sum_abs_error = F::zero();

        for i in 0..self.values.len() {
            let error = (predicted[i] - self.values[i]).abs();
            if error > max_error {
                max_error = error;
            }
            sum_sq_error += error * error;
            sum_abs_error += error;
        }

        let mean_sq_error =
            sum_sq_error / F::from_usize(self.values.len()).expect("Test/example failed");
        let mean_abs_error =
            sum_abs_error / F::from_usize(self.values.len()).expect("Test/example failed");

        Ok((mean_sq_error, mean_abs_error, max_error))
    }

    /// The linear system that this interpolator solved (kernel matrix with the regularization
    /// on the diagonal, polynomial block; for the multi-scale interpolator the sum over scales).
    fn system(&self) -> InterpolateResult<AugmentedSystem<F>> {
        let single;
        let scales = match (&self.scale_parameters, self.use_multiscale) {
            (Some(scales), true) => scales,
            _ => {
                single = Array1::from_elem(1, self.epsilon);
                &single
            }
        };
        EnhancedRBFBuilder::<F>::assemble_system(
            &self.points.view(),
            scales,
            &self.width_ratios,
            &self.scale_factors,
            self.kernel,
            self.lambda,
            self.use_polynomial,
        )
    }

    /// Leave-one-out residuals `e_i = y_i - f_(-i)(x_i)`, where `f_(-i)` is the interpolant of
    /// the same kind (kernel, widths, lambda, polynomial trend) fitted to the data without
    /// point `i`.
    ///
    /// Computed in closed form from the solved system, `e_i = c_i / (A^-1)_ii` (Rippa 1999,
    /// valid with the polynomial rows as well), at the cost of one matrix inverse instead of
    /// `n` refits.
    pub fn leave_one_out_residuals(&self) -> InterpolateResult<Array1<F>> {
        self.system()?.leave_one_out_residuals(&self.values.view())
    }

    /// Leave-one-out cross-validation error: the mean of the squared leave-one-out residuals,
    /// `(1/n) sum_i e_i²` (see [`leave_one_out_residuals`](Self::leave_one_out_residuals)).
    pub fn leave_one_out_cv(&self) -> InterpolateResult<F> {
        let residuals = self.leave_one_out_residuals()?;
        let n = F::from_usize(residuals.len()).ok_or_else(|| {
            InterpolateError::ComputationError("cannot convert the data count".to_string())
        })?;
        Ok(residuals.iter().fold(F::zero(), |s, e| s + *e * *e) / n)
    }

    /// Generalized cross-validation score `n ||(I - H) y||² / tr(I - H)²`, with `H` the hat
    /// matrix of this (regularized) interpolant.  Needs `lambda > 0`: for an interpolant the
    /// hat matrix is `I` and the score is `0/0`, which is reported as an error.
    pub fn gcv_score(&self) -> InterpolateResult<F> {
        self.system()?.gcv_score(&self.values.view(), self.lambda)
    }

    /// Estimate of the 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` of the system `A` this
    /// interpolator solved (kernel matrix with the signed diagonal term, polynomial block with
    /// power-of-two scaled columns; for the multi-scale interpolator the sum over scales),
    /// from the LU factors: the exact value up to 128 unknowns, a lower bound above
    /// ([`norm_estimate`](crate::numerical_stability_modules::norm_estimate)).
    /// The system is reassembled and factored for the call.  Crate-internal: the public
    /// API of this type has no condition report.
    pub(crate) fn condition_number(&self) -> InterpolateResult<F> {
        self.system()?.condition_number_estimate()
    }

    /// Get the epsilon parameter
    pub fn epsilon(&self) -> F {
        self.epsilon
    }

    /// Get the RBF coefficients
    pub fn coefficients(&self) -> &Array1<F> {
        &self.coefficients
    }

    /// Get the kernel type
    pub fn kernel(&self) -> &KernelType<F> {
        &self.kernel
    }

    /// Get a description of this interpolator
    pub fn description(&self) -> String {
        let kernel_str = match self.kernel {
            KernelType::Standard(RBFKernel::Gaussian) => "Gaussian".to_string(),
            KernelType::Standard(RBFKernel::Multiquadric) => "Multiquadric".to_string(),
            KernelType::Standard(RBFKernel::InverseMultiquadric) => {
                "Inverse Multiquadric".to_string()
            }
            KernelType::Standard(RBFKernel::ThinPlateSpline) => "Thin Plate Spline".to_string(),
            KernelType::Standard(RBFKernel::Linear) => "Linear".to_string(),
            KernelType::Standard(RBFKernel::Cubic) => "Cubic".to_string(),
            KernelType::Standard(RBFKernel::Quintic) => "Quintic".to_string(),
            KernelType::Enhanced(EnhancedRBFKernel::Matern12) => "Matern (ν=1/2)".to_string(),
            KernelType::Enhanced(EnhancedRBFKernel::Matern32) => "Matern (ν=3/2)".to_string(),
            KernelType::Enhanced(EnhancedRBFKernel::Matern52) => "Matern (ν=5/2)".to_string(),
            KernelType::Enhanced(EnhancedRBFKernel::Wendland) => "Wendland".to_string(),
            KernelType::Enhanced(EnhancedRBFKernel::AdaptiveGaussian) => {
                "Adaptive Gaussian".to_string()
            }
            KernelType::Enhanced(EnhancedRBFKernel::Polyharmonic(k)) => {
                format!("Polyharmonic (k={k})")
            }
            KernelType::Enhanced(EnhancedRBFKernel::BeckertWendland(a)) => {
                format!("Beckert-Wendland (α={a})")
            }
            KernelType::Custom(_custom_func, _) => "Custom (unsupported ID)".to_string(),
            KernelType::CustomFn(_) => "Custom function".to_string(),
        };

        let scale_str = if self.use_multiscale {
            "Multi-scale"
        } else {
            "Single-scale"
        };

        let poly_str = if self.use_polynomial {
            "with polynomial trend"
        } else {
            "without polynomial trend"
        };

        format!(
            "{} RBF Interpolator with {} kernel, {} {}",
            scale_str, kernel_str, self.epsilon, poly_str
        )
    }
}

/// Creates an enhanced RBF interpolator with automatically selected parameters.
///
/// This function attempts to select optimal parameters for the RBF interpolation
/// based on the characteristics of the data.
///
/// # Arguments
///
/// * `points` - Coordinates of sample points
/// * `values` - Values at the sample points
///
/// # Returns
///
/// An enhanced RBF interpolator with automatically selected parameters
#[allow(dead_code)]
pub fn make_auto_rbf<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
) -> InterpolateResult<EnhancedRBFInterpolator<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    // Simple logic for automatic parameter selection based on data characteristics
    let n_points = points.shape()[0];
    let n_dims = points.shape()[1];

    // Choose kernel based on dimensionality
    let kernel = if n_dims <= 3 {
        // Lower dimensions: use Gaussian for smooth interpolation
        KernelType::Standard(RBFKernel::Gaussian)
    } else if n_dims <= 5 {
        // Medium dimensions: use Wendland for efficiency
        KernelType::Enhanced(EnhancedRBFKernel::Wendland)
    } else {
        // Higher dimensions: use Matern for controlled smoothness
        KernelType::Enhanced(EnhancedRBFKernel::Matern32)
    };

    // Choose width strategy based on number of points
    let width_strategy = if n_points < 50 {
        KernelWidthStrategy::MeanDistance
    } else {
        KernelWidthStrategy::MaxNearestNeighbor
    };

    // Choose whether to use polynomial trend
    let use_polynomial = n_points > n_dims + 1 && n_points > 10;

    // Choose whether to use multi-scale approach
    let use_multiscale = n_points > 100;

    // Build the interpolator
    EnhancedRBFInterpolator::builder()
        .with_kernel(kernel)
        .with_width_strategy(width_strategy)
        .with_polynomial(use_polynomial)
        .with_multiscale(use_multiscale)
        .build(points, values)
}

/// Creates an enhanced RBF interpolator optimized for accuracy.
///
/// This function configures the RBF interpolator with parameters
/// that prioritize accuracy over computational efficiency.
///
/// # Arguments
///
/// * `points` - Coordinates of sample points
/// * `values` - Values at the sample points
///
/// # Returns
///
/// An enhanced RBF interpolator optimized for accuracy
#[allow(dead_code)]
pub fn make_accurate_rbf<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
) -> InterpolateResult<EnhancedRBFInterpolator<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    EnhancedRBFInterpolator::builder()
        .with_enhanced_kernel(EnhancedRBFKernel::Matern52)
        .with_width_strategy(KernelWidthStrategy::LeaveOneOut)
        .with_lambda(F::from_f64(1e-12).expect("Operation failed"))
        .with_polynomial(true)
        .with_multiscale(true)
        .build(points, values)
}

/// Creates an enhanced RBF interpolator optimized for efficiency.
///
/// This function configures the RBF interpolator with parameters
/// that prioritize computational efficiency over accuracy.
///
/// # Arguments
///
/// * `points` - Coordinates of sample points
/// * `values` - Values at the sample points
///
/// # Returns
///
/// An enhanced RBF interpolator optimized for efficiency
#[allow(dead_code)]
pub fn make_fast_rbf<F>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
) -> InterpolateResult<EnhancedRBFInterpolator<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign,
{
    EnhancedRBFInterpolator::builder()
        .with_enhanced_kernel(EnhancedRBFKernel::Wendland)
        .with_width_strategy(KernelWidthStrategy::MeanDistance)
        .with_lambda(F::from_f64(1e-8).expect("Operation failed"))
        .with_polynomial(false)
        .with_multiscale(false)
        .build(points, values)
}

/// Convert a standard RBF interpolator to an enhanced one.
///
/// This function allows upgrading an existing RBF interpolator
/// to an enhanced one with additional capabilities.  The enhanced interpolator is built from
/// the data of `rbf` (its points and values) with the same kernel, the same `epsilon` and the
/// same diagonal regularization, so it solves the same system and reproduces the same
/// interpolant.  An unfitted interpolator is an error.
///
/// # Arguments
///
/// * `rbf` - Existing standard RBF interpolator
///
/// # Returns
///
/// An enhanced RBF interpolator with equivalent functionality
#[allow(dead_code)]
pub fn enhance_rbf<F>(rbf: &RBFInterpolator<F>) -> InterpolateResult<EnhancedRBFInterpolator<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + Sub<Output = F>
        + Div<Output = F>
        + Mul<Output = F>
        + Add<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + std::ops::RemAssign
        + std::fmt::LowerExp
        + Send
        + Sync
        + 'static,
{
    // The standard interpolator keeps its data; rebuild the same system in the enhanced one
    // (same kernel, same epsilon, same diagonal regularization, no polynomial trend).
    if rbf.points().nrows() == 0 {
        return Err(InterpolateError::InvalidState(
            "enhance_rbf needs a fitted interpolator (call fit() first)".to_string(),
        ));
    }
    EnhancedRBFInterpolator::builder()
        .with_standard_kernel(rbf.kernel())
        .with_epsilon(rbf.epsilon())
        .with_lambda(rbf.regularization())
        .build(&rbf.points().view(), &rbf.values().view())
}

#[cfg(test)]
mod tests;
