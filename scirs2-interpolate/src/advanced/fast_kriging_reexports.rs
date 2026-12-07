//! Approximate kriging for large data sets
//!
//! Exact kriging factors the `n × n` covariance matrix (`O(n³)`) and needs
//! `O(n²)` operations per predicted variance.  [`FastKriging`] offers four
//! approximations of the same model that scale further.
//!
//! # Model
//!
//! The model is the one of
//! [`KrigingInterpolator`](crate::advanced::kriging::KrigingInterpolator) and
//! [`EnhancedKriging`](crate::advanced::enhanced_kriging::EnhancedKriging):
//!
//! ```text
//! y_i = φ(x_i)ᵀ β + f(x_i) + e_i
//! ```
//!
//! with the polynomial trend functions `φ` of a [`TrendFunction`] (a
//! constant trend is ordinary kriging), a zero-mean Gaussian process `f`
//! with covariance `C(x, x') = σ² ρ(d)`, `d² = Σ_k ((x_k − x'_k) / ℓ_k)²`
//! (one length scale per coordinate; `ρ` one of the correlation functions
//! of [`CovarianceFunction`]), and independent noise `e_i` of variance
//! `nugget`.
//!
//! Every method replaces the covariance matrix `K = C(X, X) + nugget I`, the
//! cross-covariances `k* = C(x*, X)` and the prior variance `k** = σ²` by
//! structured ones, `K̃`, `k̃*`, `k̃**`, and then solves the universal-kriging
//! equations for them:
//!
//! ```text
//! β          = (Fᵀ K̃⁻¹ F)⁻¹ Fᵀ K̃⁻¹ y
//! prediction = φ*ᵀ β + k̃*ᵀ K̃⁻¹ (y − F β)
//! variance   = k̃** − k̃*ᵀ K̃⁻¹ k̃* + uᵀ (Fᵀ K̃⁻¹ F)⁻¹ u,     u = φ* − Fᵀ K̃⁻¹ k̃*
//! ```
//!
//! — the mean and the variance of the noise-free field `φᵀ β + f` at `x*`,
//! including the uncertainty of the estimated trend (add `nugget` for the
//! variance of a new observation).  Each method factors its `K̃` into a
//! whitening `Ω` (`ΩᵀΩ = K̃⁻¹`); the trend is then estimated by a QR
//! factorization of `Ω F` in coordinates normalized to the bounding box of
//! the points, and the variance is a sum and difference of squared norms.
//! The solve is exact for `K̃` up to rounding; the only approximation is the
//! replacement of `K` by `K̃`.
//!
//! # Methods
//!
//! `n` sample points, `d` coordinates, `p` trend functions.
//!
//! ## [`FastKrigingMethod::Local`]
//!
//! For every query the exact model of its `k = max_neighbors` nearest sample
//! points (nearest in the distance `d` of the covariance, equal distances by
//! index), found with a k-d tree.  With `max_neighbors >= n` this is exact
//! kriging, fitted once.
//!
//! *Cost*: fit `O(n log n)`; a prediction `O(k³ + k² p)` plus the neighbour
//! search (`O(log n + k)` for points that fill their bounding box).  With
//! `max_neighbors >= n`: fit `O(n³)`, a prediction `O(n²)`.  Neighbouring
//! queries use different neighbourhoods, so the predicted surface is not
//! continuous.
//!
//! ## [`FastKrigingMethod::FixedRank`]`(r)`
//!
//! The FITC (fully independent training conditional) approximation with `r`
//! inducing points `X_I` taken from the sample points: with `Q(a, b) = C(a,
//! X_I) C(X_I, X_I)⁻¹ C(X_I, b)`,
//!
//! ```text
//! K̃ = Q(X, X) + diag(C(X, X) − Q(X, X)) + nugget I,     k̃* = Q(X, x*),     k̃** = σ²
//! ```
//!
//! (FITC rather than DTC, which drops the diagonal correction and
//! underestimates the variance away from the inducing points.)  The inducing
//! points are given by [`FastKrigingBuilder::inducing_points`] or selected
//! by farthest-point sampling: the first is the sample point nearest to the
//! arithmetic mean of the sample points, every further one the sample point
//! farthest (in `d`) from those selected so far, equal distances by index.
//! With `r >= n` every sample point is an inducing point and the model is
//! exact kriging.
//!
//! The diagonal part of `K̃` is the nugget at an inducing point — zero
//! without a nugget — so it is never inverted: the inducing block is
//! eliminated by a Cholesky step and the remaining "diagonal plus rank `r`"
//! Schur complement is inverted through the Woodbury identity in square-root
//! form (thin QR, Cholesky of `r × r` matrices, no explicit inverse, no
//! jitter).  A sample point that is a copy of an inducing point is an error
//! when the nugget is zero (`K̃` is singular); so is a covariance matrix of
//! the inducing points that is not positive definite to working precision
//! (inducing points too close for the length scales).  Without a nugget the
//! inducing points are observed exactly, and the prediction of the residual
//! field is determined by them alone.
//!
//! *Cost*: fit `O(n r² + n r p)` (`O(n r)` for the selection), memory `O(n
//! r)` during the fit and `O(r²)` afterwards; a prediction `O(r² + r p)`.
//!
//! ## [`FastKrigingMethod::Tapering`]`(range)`
//!
//! Kriging with the tapered covariance `C(x, x') ψ(|x − x'| / range)`, where
//! `|·|` is the Euclidean distance of the unscaled coordinates (`range` is
//! in their units) and `ψ(t) = (1 − t)₊^(l + 1) ((l + 1) t + 1)`, `l =
//! max(3, ⌊d / 2⌋ + 2)`, the Wendland function of smoothness C² that is
//! positive definite in `d` dimensions (`(1 − t)⁴ (4 t + 1)` for `d <= 3`):
//! a valid covariance whose matrix is sparse.  The system is solved globally by a sparse
//! Cholesky factorization with a nested-dissection ordering — not by local
//! solves — so the result is kriging with the tapered covariance to
//! rounding.
//!
//! *Cost*: with `m` the average number of sample points within `range` of a
//! point: assembly `O(n (log n + m))`; the factorization depends on the fill
//! of the nested dissection, for points that fill a box about `O(n m²)` in
//! one dimension, `O((n m)^(3/2))` in two (fill `O(n m log n)`) and `O(n²
//! m)` in three; a prediction costs a radius search and a sparse triangular
//! solve restricted to the elimination-tree paths above the neighbours of
//! the query — at worst the size of the factor.  A range that covers the
//! data makes the matrix dense: `O(n³)`.
//!
//! ## [`FastKrigingMethod::HODLR`]`(leaf_size)`
//!
//! A hierarchical off-diagonal low-rank factorization of `K` itself: the
//! points are bisected recursively (along the coordinate of largest extent
//! in units of its length scale, at the median) down to leaves of at most
//! `leaf_size` points, every off-diagonal block is compressed to a low-rank
//! product with relative accuracy [`FastKrigingBuilder::hodlr_tolerance`],
//! and the compressed matrix `K̃` is factored symmetrically, `K̃ = W Wᵀ`,
//! through the Woodbury identity in square-root form at every level.  When
//! every block meets its bound, `|K − K̃|_F <= tol · |K|_F`, and to first
//! order predictions (relative to the data) and variances (relative to
//! `σ²`) differ from exact kriging by at most a small multiple of
//!
//! ```text
//! cond(K) · tol · |K|_F / |K|_2
//! ```
//!
//! Rows and columns of a block whose entries are provably negligible (their
//! points are too far from the cut for the correlation function) are left
//! out; what remains of a block is compressed with a computed residual,
//! which guarantees the bound, when it has at most 2²⁰ entries (always when
//! `n <= 2048`).  Larger blocks are compressed by adaptive cross
//! approximation with rook pivoting without being formed, and there the
//! bound is enforced on a sample of rows and columns only (see the source
//! of the `hodlr` submodule for the procedure).  A compression error that makes `K̃` indefinite (`tol ·
//! |K|_F` not small against the nugget) is detected and reported.  With
//! `leaf_size >= n` the method is the dense Cholesky solve.
//!
//! *Cost*: with `r` the largest rank of a block and `L = log₂(n /
//! leaf_size)` levels: compression at most `O(n²)` covariance evaluations
//! and `O(n² r)` operations while all blocks have at most 2²⁰ significant
//! entries (less for a covariance of short range), `O(n r² L)` for the
//! larger ones; factorization `O(n r² L²)`; memory `O(n r L)`; a prediction
//! `O(n r L)` (the cross-covariance vector is dense).  `r` is
//! bounded for points on a line; for points that fill a `d`-dimensional
//! region it grows with the number of points next to a cut, roughly like
//! `n^(1 − 1/d)` for a fixed tolerance and length scale.
//!
//! # Errors instead of fallbacks
//!
//! A factorization that fails — coincident points without a nugget, a
//! matrix that is not positive definite to working precision, a trend that
//! is not identified by the points of a model — is reported as an error
//! that says what to change (nugget, length scales, tolerance, trend,
//! neighbours).  Nothing is regularized silently and no result is replaced
//! by a default.

mod common;
mod fixed_rank;
mod hodlr;
mod kdtree;
mod local;
mod taper;

use crate::advanced::enhanced_kriging::{EnhancedKrigingFloat, TrendFunction};
use crate::advanced::kriging::CovarianceFunction;
use crate::error::{InterpolateError, InterpolateResult};
use common::{CovarianceModel, DenseModel, PointSet, Trend};
use fixed_rank::FixedRankModel;
use hodlr::HodlrModel;
use local::LocalKriging;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::Float;
use std::cmp::Ordering;
use taper::TaperModel;

/// Default number of neighbours of local kriging
const DEFAULT_MAX_NEIGHBORS: usize = 50;

/// Fast kriging approximation methods for large datasets (see the [module
/// documentation](self) for the models and their costs)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FastKrigingMethod {
    /// Local kriging: for every query the exact model of its
    /// `max_neighbors` nearest sample points
    Local,

    /// Fixed-rank kriging: the FITC model with the given number of inducing
    /// points taken from the sample points
    FixedRank(usize),

    /// Kriging with the covariance tapered to zero at the given distance (in
    /// the units of the coordinates), solved by a sparse Cholesky
    /// factorization
    Tapering(f64),

    /// Hierarchical off-diagonal low-rank factorization of the covariance
    /// matrix with leaves of at most the given number of points
    HODLR(usize),
}

/// Result type for FastKriging predictions
#[derive(Debug, Clone)]
pub struct FastPredictionResult<F: Float> {
    /// Predicted values of the noise-free field
    pub value: Array1<F>,

    /// Prediction variances of the noise-free field under the approximate
    /// model, including the uncertainty of the estimated trend
    pub variance: Array1<F>,

    /// Method used for computation
    pub method: FastKrigingMethod,

    /// Computation time in milliseconds.  Always `None`: the crate is also
    /// built for targets without a clock (`wasm32-unknown-unknown`), so no
    /// time is measured; the field is kept for compatibility.
    pub computation_time_ms: Option<f64>,
}

/// The fitted structure of a method
#[derive(Debug, Clone)]
enum Engine<F> {
    /// Exact model of all sample points (local kriging with at least as
    /// many neighbours as points)
    Exact(Box<DenseModel<F>>),
    Local(Box<LocalKriging<F>>),
    FixedRank(Box<FixedRankModel<F>>),
    Tapering(Box<TaperModel<F>>),
    Hodlr(Box<HodlrModel<F>>),
}

/// Approximate kriging for large data sets; see the [module
/// documentation](self) for the model, the four methods and their costs.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::TrendFunction;
/// use scirs2_interpolate::advanced::fast_kriging::{FastKrigingBuilder, FastKrigingMethod};
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// // z = 1 + 2 x − y on a 6 × 6 grid
/// let points = Array2::from_shape_fn((36, 2), |(i, k)| {
///     (if k == 0 { i % 6 } else { i / 6 }) as f64 / 5.0
/// });
/// let values = Array1::from_shape_fn(36, |i| {
///     1.0 + 2.0 * points[[i, 0]] - points[[i, 1]]
/// });
///
/// let kriging = FastKrigingBuilder::<f64>::new()
///     .points(points)
///     .values(values)
///     .covariance_function(CovarianceFunction::Matern32)
///     .length_scale(0.5)
///     .nugget(0.0)
///     .trend_function(TrendFunction::Linear)
///     .approximation_method(FastKrigingMethod::Local)
///     .max_neighbors(9)
///     .build()
///     .expect("valid model");
///
/// // a plane is reproduced by universal kriging with a linear trend
/// let query = Array2::from_shape_vec((1, 2), vec![0.33, 0.71]).expect("1 x 2 query");
/// let prediction = kriging.predict(&query.view()).expect("prediction");
/// assert!((prediction.value[0] - (1.0 + 2.0 * 0.33 - 0.71)).abs() < 1e-10);
/// assert!(prediction.variance[0] > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct FastKriging<F: EnhancedKrigingFloat> {
    /// Sample points
    points: PointSet<F>,

    /// Sample values
    values: Vec<F>,

    /// Covariance model
    cov: CovarianceModel<F>,

    /// Trend of the model
    trend_fn: TrendFunction,

    /// Approximation method in use
    approx_method: FastKrigingMethod,

    /// Fitted structure of the method
    engine: Engine<F>,

    /// Trend coefficients of the monomials of the original coordinates
    /// (`None` for local kriging with fewer neighbours than points, where
    /// every query has its own)
    trend_coeffs: Option<Array1<F>>,
}

/// Builder for constructing FastKriging models
///
/// Defaults: Matérn 5/2 covariance, `σ² = 1`, length scale 1, nugget `1e-6`,
/// constant trend, [`FastKrigingMethod::Local`] with 50 neighbours.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::fast_kriging::{FastKrigingBuilder, FastKrigingMethod};
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let points = Array2::from_shape_fn((40, 1), |(i, _)| i as f64 / 39.0);
/// let values = Array1::from_shape_fn(40, |i| (6.0 * i as f64 / 39.0).sin());
///
/// // FITC with the inducing points given explicitly
/// let kriging = FastKrigingBuilder::<f64>::new()
///     .points(points)
///     .values(values)
///     .covariance_function(CovarianceFunction::Matern52)
///     .length_scale(0.2)
///     .nugget(1e-4)
///     .approximation_method(FastKrigingMethod::FixedRank(8))
///     .inducing_points(vec![0, 5, 11, 16, 22, 27, 33, 39])
///     .build()
///     .expect("valid model");
/// assert_eq!(kriging.inducing_indices(), Some(&[0, 5, 11, 16, 22, 27, 33, 39][..]));
///
/// let query = Array2::from_shape_vec((1, 1), vec![0.5]).expect("1 x 1 query");
/// let prediction = kriging.predict(&query.view()).expect("prediction");
/// assert!((prediction.value[0] - 3.0_f64.sin()).abs() < 0.05);
/// ```
#[derive(Debug, Clone)]
pub struct FastKrigingBuilder<F: EnhancedKrigingFloat> {
    points: Option<Array2<F>>,
    values: Option<Array1<F>>,
    cov_fn: CovarianceFunction,
    length_scales: Option<Array1<F>>,
    length_scale: F,
    sigma_sq: F,
    nugget: F,
    alpha: F,
    trend_fn: TrendFunction,
    approx_method: FastKrigingMethod,
    max_neighbors: usize,
    inducing_points: Option<Vec<usize>>,
    hodlr_tolerance: Option<F>,
}

impl<F: EnhancedKrigingFloat> Default for FastKrigingBuilder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: EnhancedKrigingFloat> FastKrigingBuilder<F> {
    /// Create a new builder with the defaults listed on the type
    pub fn new() -> Self {
        Self {
            points: None,
            values: None,
            cov_fn: CovarianceFunction::Matern52,
            length_scales: None,
            length_scale: F::one(),
            sigma_sq: F::one(),
            nugget: F::from_f64(1e-6).unwrap_or_else(F::epsilon),
            alpha: F::one(),
            trend_fn: TrendFunction::Constant,
            approx_method: FastKrigingMethod::Local,
            max_neighbors: DEFAULT_MAX_NEIGHBORS,
            inducing_points: None,
            hodlr_tolerance: None,
        }
    }

    /// Set the sample points, one per row
    pub fn points(mut self, points: Array2<F>) -> Self {
        self.points = Some(points);
        self
    }

    /// Set the sample values
    pub fn values(mut self, values: Array1<F>) -> Self {
        self.values = Some(values);
        self
    }

    /// Set the covariance function
    pub fn covariance_function(mut self, covfn: CovarianceFunction) -> Self {
        self.cov_fn = covfn;
        self
    }

    /// Set one length scale per coordinate (or a single value for all
    /// coordinates); replaces an earlier [`length_scale`](Self::length_scale)
    pub fn length_scales(mut self, lengthscales: Array1<F>) -> Self {
        self.length_scales = Some(lengthscales);
        self
    }

    /// Set the same length scale for every coordinate; replaces earlier
    /// [`length_scales`](Self::length_scales)
    pub fn length_scale(mut self, lengthscale: F) -> Self {
        self.length_scale = lengthscale;
        self.length_scales = None;
        self
    }

    /// Set the signal variance `σ²`
    pub fn sigma_sq(mut self, sigmasq: F) -> Self {
        self.sigma_sq = sigmasq;
        self
    }

    /// Set the nugget: the noise variance of the observations (0
    /// interpolates the data)
    pub fn nugget(mut self, nugget: F) -> Self {
        self.nugget = nugget;
        self
    }

    /// Set the shape parameter `α` of the rational quadratic covariance
    /// (default 1; unused by the other covariance functions)
    pub fn alpha(mut self, alpha: F) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the trend (default: constant, i.e. ordinary kriging)
    pub fn trend_function(mut self, trendfn: TrendFunction) -> Self {
        self.trend_fn = trendfn;
        self
    }

    /// Set the approximation method
    pub fn approximation_method(mut self, method: FastKrigingMethod) -> Self {
        self.approx_method = method;
        self
    }

    /// Set the number of nearest sample points that
    /// [`FastKrigingMethod::Local`] builds each local model on (default 50;
    /// unused by the other methods)
    pub fn max_neighbors(mut self, maxneighbors: usize) -> Self {
        self.max_neighbors = maxneighbors;
        self
    }

    /// Kept for compatibility only: the value has no effect.  A local model
    /// is built on exactly the `max_neighbors` nearest sample points,
    /// whatever their distance.
    pub fn radius_multiplier(self, multiplier: F) -> Self {
        let _ = multiplier;
        self
    }

    /// Give the inducing points of [`FastKrigingMethod::FixedRank`]`(r)`
    /// explicitly, as `r` distinct indices of sample points (instead of the
    /// farthest-point selection).  An error for the other methods.
    pub fn inducing_points(mut self, indices: Vec<usize>) -> Self {
        self.inducing_points = Some(indices);
        self
    }

    /// Set the relative tolerance (in the Frobenius norm) to which
    /// [`FastKrigingMethod::HODLR`] compresses the off-diagonal blocks of
    /// the covariance matrix.  Default: `1e-12`, or `100 ε` where that is
    /// larger (single precision).  It must be well below `nugget / |K|_F`
    /// for the compressed matrix to stay positive definite.  Unused by the
    /// other methods.
    pub fn hodlr_tolerance(mut self, tolerance: F) -> Self {
        self.hodlr_tolerance = Some(tolerance);
        self
    }

    /// Validate the parameters and fit the model
    pub fn build(self) -> InterpolateResult<FastKriging<F>> {
        FastKriging::from_builder(self)
    }
}

/// The first pair of coincident sample points, if any
fn coincident_pair<F: EnhancedKrigingFloat>(points: &PointSet<F>) -> Option<(usize, usize)> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        points
            .point(a)
            .iter()
            .zip(points.point(b).iter())
            .map(|(x, y)| x.partial_cmp(y).unwrap_or(Ordering::Equal))
            .find(|ordering| *ordering != Ordering::Equal)
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
        .windows(2)
        .find(|pair| points.point(pair[0]) == points.point(pair[1]))
        .map(|pair| (pair[0].min(pair[1]), pair[0].max(pair[1])))
}

fn positive_and_finite<F: EnhancedKrigingFloat>(value: F) -> bool {
    value.is_finite() && value > F::zero()
}

impl<F: EnhancedKrigingFloat> FastKriging<F> {
    /// Create a new builder
    pub fn builder() -> FastKrigingBuilder<F> {
        FastKrigingBuilder::new()
    }

    /// Validate the parameters of a builder and fit the model
    fn from_builder(builder: FastKrigingBuilder<F>) -> InterpolateResult<FastKriging<F>> {
        let points_array = builder.points.ok_or(InterpolateError::MissingPoints)?;
        let values_array = builder.values.ok_or(InterpolateError::MissingValues)?;
        let (n, dim) = points_array.dim();
        if n != values_array.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "{n} points but {} values",
                values_array.len()
            )));
        }
        if n == 0 || dim == 0 {
            return Err(InterpolateError::InvalidValue(
                "Points array cannot be empty".to_string(),
            ));
        }
        if points_array.iter().any(|v| !v.is_finite())
            || values_array.iter().any(|v| !v.is_finite())
        {
            return Err(InterpolateError::invalid_input(
                "points and values must be finite".to_string(),
            ));
        }
        if !positive_and_finite(builder.sigma_sq) {
            return Err(InterpolateError::invalid_input(format!(
                "sigma_sq = {} must be positive and finite",
                builder.sigma_sq
            )));
        }
        if !builder.nugget.is_finite() || builder.nugget < F::zero() {
            return Err(InterpolateError::invalid_input(format!(
                "nugget = {} must be non-negative and finite",
                builder.nugget
            )));
        }
        if !positive_and_finite(builder.alpha) {
            return Err(InterpolateError::invalid_input(format!(
                "alpha = {} must be positive and finite",
                builder.alpha
            )));
        }
        let length_scales: Vec<F> = match &builder.length_scales {
            None => vec![builder.length_scale; dim],
            Some(scales) if scales.len() == 1 => vec![scales[0]; dim],
            Some(scales) if scales.len() == dim => scales.iter().copied().collect(),
            Some(scales) => {
                return Err(InterpolateError::invalid_input(format!(
                    "length_scales has {} entries for {dim}-dimensional points (give one per \
                     dimension, or a single value)",
                    scales.len()
                )));
            }
        };
        if length_scales.iter().any(|&l| !positive_and_finite(l)) {
            return Err(InterpolateError::invalid_input(
                "length scales must be positive and finite".to_string(),
            ));
        }
        let cov = CovarianceModel {
            cov_fn: builder.cov_fn,
            sigma_sq: builder.sigma_sq,
            nugget: builder.nugget,
            alpha: builder.alpha,
            inverse_scales: length_scales.iter().map(|&l| F::one() / l).collect(),
        };
        if cov.inverse_scales.iter().any(|&w| !positive_and_finite(w)) {
            return Err(InterpolateError::invalid_input(
                "a length scale is too large or too small to be inverted".to_string(),
            ));
        }
        if builder.inducing_points.is_some()
            && !matches!(builder.approx_method, FastKrigingMethod::FixedRank(_))
        {
            return Err(InterpolateError::invalid_input(
                "inducing points were given, but the method is not FixedRank".to_string(),
            ));
        }

        let points = PointSet::from_array(&points_array);
        let values: Vec<F> = values_array.iter().copied().collect();
        if cov.nugget == F::zero() {
            if let Some((first, second)) = coincident_pair(&points) {
                return Err(InterpolateError::ComputationError(format!(
                    "sample points {first} and {second} coincide and the nugget is zero: the \
                     kriging system is singular; use a positive nugget or remove the duplicate"
                )));
            }
        }
        let trend = Trend::new(builder.trend_fn, &points_array)?;
        let functions = trend.len();
        let too_few = |available: usize, what: &str| {
            InterpolateError::invalid_input(format!(
                "the trend has {functions} functions but there are only {available} {what}: use \
                 a simpler trend or more {what}"
            ))
        };
        if n < functions {
            return Err(too_few(n, "sample points"));
        }

        let mut trend_coeffs = None;
        let engine = match builder.approx_method {
            FastKrigingMethod::Local => {
                if builder.max_neighbors == 0 {
                    return Err(InterpolateError::invalid_input(
                        "max_neighbors must be at least 1".to_string(),
                    ));
                }
                if builder.max_neighbors >= n {
                    let model = DenseModel::new(&cov, builder.trend_fn, &points_array, &values)?;
                    trend_coeffs = Some(model.trend_coefficients()?);
                    Engine::Exact(Box::new(model))
                } else {
                    if builder.max_neighbors < functions {
                        return Err(too_few(builder.max_neighbors, "neighbours"));
                    }
                    Engine::Local(Box::new(LocalKriging::new(
                        &cov,
                        &points,
                        builder.max_neighbors,
                    )))
                }
            }
            FastKrigingMethod::FixedRank(rank) => {
                if rank == 0 {
                    return Err(InterpolateError::invalid_input(
                        "FixedRank needs at least one inducing point".to_string(),
                    ));
                }
                let inducing = match builder.inducing_points {
                    Some(indices) => {
                        if indices.len() != rank {
                            return Err(InterpolateError::invalid_input(format!(
                                "FixedRank({rank}) but {} inducing points were given",
                                indices.len()
                            )));
                        }
                        let mut seen = vec![false; n];
                        for &index in &indices {
                            if index >= n {
                                return Err(InterpolateError::invalid_input(format!(
                                    "inducing point {index} is not one of the {n} sample points"
                                )));
                            }
                            if seen[index] {
                                return Err(InterpolateError::invalid_input(format!(
                                    "inducing point {index} is given twice"
                                )));
                            }
                            seen[index] = true;
                        }
                        indices
                    }
                    None if rank >= n => (0..n).collect(),
                    None => fixed_rank::farthest_points(&cov, &points, rank)?,
                };
                let model = FixedRankModel::new(&cov, trend, &points, &values, inducing)?;
                trend_coeffs = Some(model.trend_coefficients()?);
                Engine::FixedRank(Box::new(model))
            }
            FastKrigingMethod::Tapering(range) => {
                let range = F::from_f64(range)
                    .filter(|r| positive_and_finite(*r))
                    .ok_or_else(|| {
                        InterpolateError::invalid_input(format!(
                            "the taper range {range} must be positive and finite"
                        ))
                    })?;
                let model = TaperModel::new(&cov, trend, &points, &values, range)?;
                trend_coeffs = Some(model.trend_coefficients()?);
                Engine::Tapering(Box::new(model))
            }
            FastKrigingMethod::HODLR(leaf_size) => {
                if leaf_size == 0 {
                    return Err(InterpolateError::invalid_input(
                        "the HODLR leaf size must be at least 1".to_string(),
                    ));
                }
                let hundred = F::from_f64(100.0).unwrap_or_else(F::one);
                let default_tolerance = F::from_f64(1e-12)
                    .unwrap_or_else(F::epsilon)
                    .max(hundred * F::epsilon());
                let tolerance = builder.hodlr_tolerance.unwrap_or(default_tolerance);
                if !positive_and_finite(tolerance) || tolerance >= F::one() {
                    return Err(InterpolateError::invalid_input(format!(
                        "the HODLR tolerance {tolerance} must be positive and below 1"
                    )));
                }
                let model = HodlrModel::new(&cov, trend, &points, &values, leaf_size, tolerance)?;
                trend_coeffs = Some(model.trend_coefficients()?);
                Engine::Hodlr(Box::new(model))
            }
        };

        Ok(FastKriging {
            points,
            values,
            cov,
            trend_fn: builder.trend_fn,
            approx_method: builder.approx_method,
            engine,
            trend_coeffs,
        })
    }

    /// Return number of training points
    pub fn n_points(&self) -> usize {
        self.points.len()
    }

    /// Return spatial dimensionality
    pub fn n_dims(&self) -> usize {
        self.points.dim
    }

    /// Return approximation method
    pub fn approximation_method(&self) -> FastKrigingMethod {
        self.approx_method
    }

    /// Indices (among the sample points) of the inducing points of
    /// [`FastKrigingMethod::FixedRank`], in the order they were given or
    /// selected; `None` for the other methods
    pub fn inducing_indices(&self) -> Option<&[usize]> {
        match &self.engine {
            Engine::FixedRank(model) => Some(model.inducing()),
            _ => None,
        }
    }

    /// The estimated trend coefficients: the coefficients of the trend
    /// monomials of the original coordinates, in the order documented on
    /// [`TrendFunction`].  `None` for local kriging with fewer neighbours
    /// than sample points, where every query has its own estimate.
    pub fn trend_coefficients(&self) -> Option<&Array1<F>> {
        self.trend_coeffs.as_ref()
    }

    /// Largest rank of an off-diagonal block of the factorization of
    /// [`FastKrigingMethod::HODLR`]; `None` for the other methods
    pub fn hodlr_max_rank(&self) -> Option<usize> {
        match &self.engine {
            Engine::Hodlr(model) => Some(model.max_rank()),
            _ => None,
        }
    }

    /// For [`FastKrigingMethod::Tapering`]: the number of pairs of distinct
    /// sample points coupled by the tapered covariance and the number of
    /// stored entries of the sparse Cholesky factor (what its cost depends
    /// on); `None` for the other methods
    pub fn taper_fill(&self) -> Option<(usize, usize)> {
        match &self.engine {
            Engine::Tapering(model) => Some((model.pairs(), model.factor_nonzeros())),
            _ => None,
        }
    }

    /// Predict the noise-free field at `query_points` under the approximate
    /// model.
    ///
    /// # Arguments
    ///
    /// * `query_points` – shape `(q, d)`, where `d` matches the sample
    ///   points
    ///
    /// # Returns
    ///
    /// The predicted values and their variances (see the [module
    /// documentation](self)); `computation_time_ms` is always `None`.
    ///
    /// # Errors
    ///
    /// A query of the wrong dimension or with a non-finite coordinate, and —
    /// for local kriging — a neighbourhood whose covariance matrix is not
    /// positive definite to working precision or on which the trend is not
    /// identified.
    pub fn predict(
        &self,
        query_points: &ArrayView2<F>,
    ) -> InterpolateResult<FastPredictionResult<F>> {
        if query_points.ncols() != self.points.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Query dimensionality {} does not match training dimensionality {}",
                query_points.ncols(),
                self.points.dim
            )));
        }
        let n_query = query_points.nrows();
        let mut value = Array1::zeros(n_query);
        let mut variance = Array1::zeros(n_query);
        let mut query = vec![F::zero(); self.points.dim];
        let mut taper_work = match &self.engine {
            Engine::Tapering(model) => Some(model.workspace()),
            _ => None,
        };
        for (index, row) in query_points.rows().into_iter().enumerate() {
            for (target, &coordinate) in query.iter_mut().zip(row.iter()) {
                *target = coordinate;
            }
            if query.iter().any(|v| !v.is_finite()) {
                return Err(InterpolateError::invalid_input(format!(
                    "query point {index} has a non-finite coordinate"
                )));
            }
            let (mean, var) = match &self.engine {
                Engine::Exact(model) => model.predict(&self.cov, &query),
                Engine::Local(model) => model
                    .predict(&self.cov, self.trend_fn, &self.points, &self.values, &query)
                    .map_err(|e| {
                        InterpolateError::ComputationError(format!("query point {index}: {e}"))
                    })?,
                Engine::FixedRank(model) => model.predict(&self.cov, &query),
                Engine::Tapering(model) => match taper_work.as_mut() {
                    Some(work) => model.predict(&self.cov, &self.points, &query, work),
                    None => {
                        return Err(InterpolateError::InvalidState(
                            "tapered kriging without its workspace".to_string(),
                        ))
                    }
                },
                Engine::Hodlr(model) => model.predict(&self.cov, &self.points, &query),
            };
            value[index] = mean;
            variance[index] = var;
        }
        Ok(FastPredictionResult {
            value,
            variance,
            method: self.approx_method,
            computation_time_ms: None,
        })
    }
}

/// Creates a FastKriging model using local kriging: for every query the
/// exact ordinary-kriging model of its `max_neighbors` nearest sample
/// points (`σ² = 1`, nugget `1e-6`, constant trend; use
/// [`FastKrigingBuilder`] for other settings).
///
/// # Arguments
///
/// * `points` – sample points (n × d)
/// * `values` – observed values at the sample points (n)
/// * `cov_fn` – covariance function
/// * `scale`  – length scale of every coordinate
/// * `max_neighbors` – number of neighbours per query point
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::fast_kriging::make_local_kriging;
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let points = Array2::<f64>::from_shape_vec(
///     (5, 2), vec![0.0,0.0, 1.0,0.0, 0.0,1.0, 1.0,1.0, 0.5,0.5])
///     .expect("shape");
/// let values = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 1.0]);
///
/// let kriging = make_local_kriging(
///     &points.view(), &values.view(), CovarianceFunction::Matern52, 1.0_f64, 3
/// ).expect("build");
///
/// // at a sample point the prediction is the datum (up to the nugget)
/// let query = Array2::from_shape_vec((1, 2), vec![0.5, 0.5]).expect("shape");
/// let pred = kriging.predict(&query.view()).expect("predict");
/// assert!((pred.value[0] - 1.0).abs() < 1e-5);
/// assert!(pred.variance[0] < 1e-5);
/// ```
pub fn make_local_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    cov_fn: CovarianceFunction,
    scale: F,
    max_neighbors: usize,
) -> InterpolateResult<FastKriging<F>> {
    FastKrigingBuilder::new()
        .points(points.to_owned())
        .values(values.to_owned())
        .covariance_function(cov_fn)
        .length_scale(scale)
        .approximation_method(FastKrigingMethod::Local)
        .max_neighbors(max_neighbors)
        .build()
}

/// Creates a FastKriging model using fixed-rank kriging: the FITC model
/// with `rank` inducing points selected among the sample points by
/// farthest-point sampling (`σ² = 1`, nugget `1e-6`, constant trend; use
/// [`FastKrigingBuilder`] for other settings and for explicit inducing
/// points).  Fitting costs `O(n · rank²)`, a prediction `O(rank²)`.
///
/// # Arguments
///
/// * `points` – sample points (n × d)
/// * `values` – observed values (n)
/// * `rank`   – number of inducing points
/// * `cov_fn` – covariance function
/// * `scale`  – length scale of every coordinate
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::fast_kriging::make_fixed_rank_kriging;
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let n = 20usize;
/// let points = Array2::<f64>::from_shape_fn((n, 2), |(i,j)| {
///     if j == 0 { i as f64 / n as f64 } else { (i as f64 / n as f64).sin() }
/// });
/// let values = Array1::<f64>::from_iter((0..n).map(|i| (i as f64 / n as f64).powi(2)));
///
/// let kriging = make_fixed_rank_kriging(
///     &points.view(), &values.view(), 5, CovarianceFunction::SquaredExponential, 0.5_f64,
/// ).expect("build");
/// assert_eq!(kriging.inducing_indices().map(<[usize]>::len), Some(5));
///
/// // five inducing points give a coarse picture of the data (0.25 at this sample point) …
/// let q = Array2::from_shape_vec((1, 2), vec![0.5, 0.5_f64.sin()]).expect("shape");
/// let pred = kriging.predict(&q.view()).expect("predict");
/// assert!((pred.value[0] - 0.25).abs() < 0.05);
///
/// // … and with every sample point as an inducing point the model is exact kriging,
/// // which reproduces the datum up to the nugget
/// let full = make_fixed_rank_kriging(
///     &points.view(), &values.view(), n, CovarianceFunction::SquaredExponential, 0.5_f64,
/// ).expect("build");
/// let pred = full.predict(&q.view()).expect("predict");
/// assert!((pred.value[0] - 0.25).abs() < 1e-4);
/// ```
pub fn make_fixed_rank_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    rank: usize,
    cov_fn: CovarianceFunction,
    scale: F,
) -> InterpolateResult<FastKriging<F>> {
    FastKrigingBuilder::new()
        .points(points.to_owned())
        .values(values.to_owned())
        .covariance_function(cov_fn)
        .length_scale(scale)
        .approximation_method(FastKrigingMethod::FixedRank(rank))
        .build()
}

/// Creates a FastKriging model with covariance tapering: kriging with the
/// covariance multiplied by a Wendland function that vanishes at the
/// distance `taper_range`, solved globally with a sparse Cholesky
/// factorization (`σ² = 1`, nugget `1e-6`, constant trend; use
/// [`FastKrigingBuilder`] for other settings).
///
/// # Arguments
///
/// * `points`      – sample points (n × d)
/// * `values`      – observed values (n)
/// * `taper_range` – distance (in the units of the coordinates) beyond
///   which the covariance is zero
/// * `cov_fn`      – base covariance function (multiplied by the taper)
/// * `scale`       – length scale of every coordinate
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::fast_kriging::make_tapered_kriging;
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let points = Array2::<f64>::from_shape_vec(
///     (6, 1), vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
///     .expect("shape");
/// let values = Array1::from_vec(vec![0.0, 0.04, 0.16, 0.36, 0.64, 1.0]);
///
/// let kriging = make_tapered_kriging(
///     &points.view(), &values.view(), 0.5_f64, CovarianceFunction::Exponential, 0.3_f64,
/// ).expect("build");
/// // each point is coupled to its two nearest neighbours on either side
/// assert_eq!(kriging.taper_fill().map(|(pairs, _)| pairs), Some(9));
///
/// let q = Array2::from_shape_vec((1, 1), vec![0.5_f64]).expect("shape");
/// let pred = kriging.predict(&q.view()).expect("predict");
/// assert!(pred.value[0] > 0.16 && pred.value[0] < 0.36);
/// ```
pub fn make_tapered_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    taper_range: F,
    cov_fn: CovarianceFunction,
    scale: F,
) -> InterpolateResult<FastKriging<F>> {
    let range_f64 = taper_range.to_f64().ok_or_else(|| {
        InterpolateError::InvalidValue("Cannot convert taper_range to f64".to_string())
    })?;
    FastKrigingBuilder::new()
        .points(points.to_owned())
        .values(values.to_owned())
        .covariance_function(cov_fn)
        .length_scale(scale)
        .approximation_method(FastKrigingMethod::Tapering(range_f64))
        .build()
}

/// Creates a FastKriging model with a hierarchical off-diagonal low-rank
/// factorization of the covariance matrix with leaves of at most
/// `leaf_size` points and the default compression tolerance (`σ² = 1`,
/// nugget `1e-6`, constant trend; use [`FastKrigingBuilder`] for other
/// settings).
///
/// # Arguments
///
/// * `points`    – sample points (n × d)
/// * `values`    – observed values (n)
/// * `leaf_size` – maximum number of points per leaf block
/// * `cov_fn`    – covariance function
/// * `scale`     – length scale of every coordinate
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{Array1, Array2};
/// use scirs2_interpolate::advanced::fast_kriging::{make_hodlr_kriging, make_local_kriging};
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let n = 30usize;
/// let points = Array2::<f64>::from_shape_fn((n, 2), |(i,j)| {
///     (i as f64 / n as f64) + j as f64 * 0.1
/// });
/// let values = Array1::<f64>::from_iter((0..n).map(|i| i as f64 / n as f64));
///
/// let kriging = make_hodlr_kriging(
///     &points.view(), &values.view(), 8, CovarianceFunction::Matern32, 0.5_f64,
/// ).expect("build");
///
/// // the factorization reproduces exact kriging to its tolerance
/// let exact = make_local_kriging(
///     &points.view(), &values.view(), CovarianceFunction::Matern32, 0.5_f64, n,
/// ).expect("build");
/// let q = Array2::from_shape_vec((1, 2), vec![0.5_f64, 0.55]).expect("shape");
/// let pred = kriging.predict(&q.view()).expect("predict");
/// let want = exact.predict(&q.view()).expect("predict");
/// assert!((pred.value[0] - want.value[0]).abs() < 1e-6);
/// assert!((pred.variance[0] - want.variance[0]).abs() < 1e-6);
/// ```
pub fn make_hodlr_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    leaf_size: usize,
    cov_fn: CovarianceFunction,
    scale: F,
) -> InterpolateResult<FastKriging<F>> {
    FastKrigingBuilder::new()
        .points(points.to_owned())
        .values(values.to_owned())
        .covariance_function(cov_fn)
        .length_scale(scale)
        .approximation_method(FastKrigingMethod::HODLR(leaf_size))
        .build()
}

/// Suggests an approximation method from the number of sample points alone.
///
/// The parameters of the suggestion are generic: in particular the taper
/// range `3.0` is in the units of the coordinates and should be replaced by
/// a range suited to the data (a few length scales).
///
/// # Examples
///
/// ```
/// use scirs2_interpolate::advanced::fast_kriging::{
///     select_approximation_method, FastKrigingMethod,
/// };
///
/// assert_eq!(select_approximation_method(100), FastKrigingMethod::Local);
/// assert_eq!(select_approximation_method(10_000), FastKrigingMethod::Tapering(3.0));
/// ```
pub fn select_approximation_method(n_points: usize) -> FastKrigingMethod {
    if n_points < 500 {
        FastKrigingMethod::Local
    } else if n_points < 5_000 {
        FastKrigingMethod::FixedRank(50)
    } else if n_points < 50_000 {
        FastKrigingMethod::Tapering(3.0)
    } else {
        FastKrigingMethod::HODLR(64)
    }
}

#[cfg(test)]
#[path = "fast_kriging_reexports_tests.rs"]
mod tests;
