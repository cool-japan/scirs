//! Universal kriging with anisotropic covariances and Bayesian prediction
//!
//! [`EnhancedKriging`] is Gaussian-process regression with a polynomial trend
//! (universal kriging; a constant trend is ordinary kriging).  The data are
//! modelled as
//!
//! ```text
//! y_i = φ(x_i)ᵀ β + f(x_i) + e_i
//! ```
//!
//! with trend functions `φ` ([`TrendFunction`]), a zero-mean Gaussian process
//! `f` with covariance `σ² ρ(d(x, x'))` ([`AnisotropicCovariance`]) and
//! independent noise `e_i` of variance `nugget`.
//!
//! # Covariance
//!
//! The distance is anisotropic: `d(x, x') = |S Qᵀ (x − x')|`, where the
//! columns of the rotation `Q` are the principal axes and `S = diag(1 /
//! length_scale)` holds the range along each of them.  `Q` is the product of
//! one plane rotation per pair of coordinates, `Q = G₍₀,₁₎(a₁) G₍₀,₂₎(a₂) ⋯
//! G₍d−2,d−1₎(a_m)` in lexicographic order of the pairs, `G₍i,j₎(a)` rotating
//! by the angle `a` from axis `i` towards axis `j`; in two dimensions the
//! single angle is the direction of the first principal axis, measured
//! counter-clockwise from the first coordinate axis.  Without angles the
//! principal axes are the coordinate axes.  The correlation functions `ρ` are
//! those of [`CovarianceFunction`], evaluated at the scaled distance `d`.
//!
//! # Prediction
//!
//! With `K = C(X, X) + nugget I`, the trend matrix `F`, `A = Fᵀ K⁻¹ F` and
//! `k* = C(x*, X)`:
//!
//! * `β = A⁻¹ Fᵀ K⁻¹ y` (generalized least squares),
//! * the prediction is `φ*ᵀ β + k*ᵀ K⁻¹ (y − F β)`,
//! * the covariance of the predictions at `x_a` and `x_b` is `C(x_a, x_b) −
//!   k_aᵀ K⁻¹ k_b + u_aᵀ A⁻¹ u_b` with `u = φ* − Fᵀ K⁻¹ k*`.
//!
//! These are the mean and covariance of the noise-free field `φᵀ β + f`,
//! including the uncertainty of the estimated trend; add `nugget` to a
//! variance for the variance of a new observation.  With `nugget = 0` the
//! predictor interpolates the data.  `K` is factored once (Cholesky,
//! `O(n³)`) and the trend is solved by a QR factorization of the whitened
//! trend matrix in coordinates normalized to the bounding box of the data,
//! so coordinates far from the origin do not degrade it.
//!
//! A proper prior on the trend coefficients ([`KrigingPriors`]) replaces `A`
//! by `A + Λ` (`Λ` the prior precision) and shrinks `β` towards the prior
//! mean; fixed coefficients give simple kriging.
//!
//! # Bayesian use
//!
//! [`EnhancedKriging::predict_bayesian`] returns Gaussian quantiles and
//! (seeded, reproducible) samples of the posterior of the field, and the log
//! marginal likelihood of the data.  With
//! [`EnhancedKrigingBuilder::optimize_parameters`] or a
//! [`BayesianKrigingBuilder`] the overall length scale, `σ²` and the nugget
//! are set to their maximum-a-posteriori values under the given priors (the
//! maximum of the marginal likelihood when no prior is given).  Predictions
//! are then made at those values: the uncertainty of the covariance
//! parameters themselves is not propagated.

mod builder;
pub(crate) mod model;
mod optimize;
pub(crate) mod trend;

#[cfg(test)]
mod tests;

pub use builder::{BayesianKrigingBuilder, EnhancedKrigingBuilder};

use crate::advanced::kriging::{CovarianceFunction, PredictionResult};
use crate::error::{InterpolateError, InterpolateResult};
use model::{Fit, ModelSpec, QueryTerms, TrendPrior};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::erf::norm_ppf;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, DivAssign, MulAssign, RemAssign, SubAssign};
use trend::TrendBasis;

/// Scalar types the enhanced kriging models work with.
///
/// Implemented for every type that satisfies the bounds (`f32` and `f64`).
pub trait EnhancedKrigingFloat:
    Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + MulAssign + DivAssign + RemAssign
{
}

impl<T> EnhancedKrigingFloat for T where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
{
}

/// Prediction with the Gaussian posterior of the field at the query points
#[derive(Debug, Clone)]
pub struct BayesianPredictionResult<F: Float> {
    /// Posterior mean at the query points
    pub mean: Array1<F>,

    /// Posterior variance of the noise-free field at the query points
    pub variance: Array1<F>,

    /// Samples of the posterior, one row per sample and one column per query
    /// point (`None` when no sample was requested)
    pub posterior_samples: Option<Array2<F>>,

    /// Posterior quantiles at the requested levels (`None` when no level was
    /// given)
    pub quantiles: Option<Vec<(F, Array1<F>)>>,

    /// Log marginal likelihood of the data under the fitted model
    pub log_marginal_likelihood: F,
}

/// An anisotropic covariance model (see the [module documentation](self))
#[derive(Debug, Clone)]
pub struct AnisotropicCovariance<F: EnhancedKrigingFloat> {
    /// Correlation function
    pub cov_fn: CovarianceFunction,

    /// Range along each principal axis (one per dimension, or a single value
    /// for an isotropic covariance)
    pub length_scales: Array1<F>,

    /// Signal variance `σ²`
    pub sigma_sq: F,

    /// Rotation angles of the principal axes, one per pair of coordinates in
    /// lexicographic order (`None`: the coordinate axes)
    pub angles: Option<Array1<F>>,

    /// Noise variance of the observations
    pub nugget: F,

    /// Shape parameter `α` of the rational quadratic covariance (unused by
    /// the other covariance functions)
    pub extra_params: F,
}

impl<F: EnhancedKrigingFloat> AnisotropicCovariance<F> {
    /// Create an anisotropic covariance specification (`extra_params = 1`)
    pub fn new(
        cov_fn: CovarianceFunction,
        length_scales: Vec<F>,
        sigma_sq: F,
        nugget: F,
        angles: Option<Vec<F>>,
    ) -> Self {
        Self {
            cov_fn,
            length_scales: Array1::from_vec(length_scales),
            sigma_sq,
            angles: angles.map(Array1::from_vec),
            nugget,
            extra_params: F::one(),
        }
    }
}

/// Polynomial trend of a universal kriging model.
///
/// The trend functions are monomials of the coordinates, in this order:
///
/// * `Constant` — `1`
/// * `Linear` — `1, x₁, …, x_d`
/// * `Quadratic` — `1, x₁, …, x_d`, then `x_i x_j` for `i ≤ j`, row by row
/// * `Custom(n)` — every monomial of total degree at most `n`, the exponent
///   vectors in ascending lexicographic order with the first coordinate
///   slowest (in two dimensions and for `n = 2`: `1, y, y², x, x y, x²`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrendFunction {
    /// Constant mean (ordinary kriging)
    Constant,

    /// Polynomial of degree one
    Linear,

    /// Polynomial of degree two
    Quadratic,

    /// Polynomial of the given total degree
    Custom(usize),
}

/// Prior distribution of a model parameter
#[derive(Debug, Clone)]
pub enum ParameterPrior<F: EnhancedKrigingFloat> {
    /// Uniform on `[low, high]`
    Uniform(F, F),

    /// Normal with the given mean and standard deviation (restricted to
    /// positive values for a covariance parameter)
    Normal(F, F),

    /// Gamma with the given shape and scale
    Gamma(F, F),

    /// Inverse gamma with the given shape and scale
    InverseGamma(F, F),

    /// Known value
    Fixed(F),
}

/// Priors of a kriging model.
///
/// The priors of `σ²`, the length scale and the nugget are used when the
/// covariance parameters are estimated
/// ([`EnhancedKrigingBuilder::optimize_parameters`],
/// [`BayesianKrigingBuilder`]); the length-scale prior is on the geometric
/// mean of the length scales, whose ratios are kept.
///
/// The prior of the trend coefficients (of the monomials of the original
/// coordinates, the same prior for each) always applies: `Uniform` is the
/// flat, non-informative prior of universal kriging — its bounds are not
/// used —, `Normal(mean, std)` is a proper Gaussian prior and `Fixed(value)`
/// makes every coefficient known (simple kriging).  `Gamma` and
/// `InverseGamma` are rejected for trend coefficients.
#[derive(Debug, Clone)]
pub struct KrigingPriors<F: EnhancedKrigingFloat> {
    /// Prior of the signal variance `σ²`
    pub sigma_sq_prior: ParameterPrior<F>,

    /// Prior of the (geometric-mean) length scale
    pub length_scale_prior: ParameterPrior<F>,

    /// Prior of the nugget
    pub nugget_prior: ParameterPrior<F>,

    /// Prior of the trend coefficients
    pub trend_coeffs_prior: ParameterPrior<F>,
}

/// Universal kriging (Gaussian-process regression with a polynomial trend)
/// with an anisotropic covariance; see the [module documentation](self) for
/// the model and the formulas.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::{EnhancedKriging, TrendFunction};
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// // z = 1 + 2 x - y plus a small bump, on six points
/// let points = Array2::from_shape_vec(
///     (6, 2),
///     vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.2, 0.3, 0.8],
/// )
/// .expect("6 x 2 points");
/// let values = array![1.0_f64, 3.0, 0.0, 2.0, 1.9, 0.75];
///
/// let model = EnhancedKriging::builder()
///     .points(points.clone())
///     .values(values.clone())
///     .cov_fn(CovarianceFunction::Matern32)
///     .length_scales(array![0.6, 0.3])
///     .angles(array![0.5])
///     .sigma_sq(0.2)
///     .nugget(0.0)
///     .trend_fn(TrendFunction::Linear)
///     .build()
///     .expect("valid model");
///
/// // without a nugget the predictor interpolates the data
/// let at_samples = model.predict(&points.view()).expect("prediction");
/// for i in 0..6 {
///     assert!((at_samples.value[i] - values[i]).abs() < 1e-10);
///     assert!(at_samples.variance[i] < 1e-10);
/// }
/// // far from the data the prediction is the fitted plane
/// let beta = model.trend_coeffs().expect("trend coefficients");
/// let far = array![[40.0, -25.0]];
/// let plane = beta[0] + 40.0 * beta[1] - 25.0 * beta[2];
/// let prediction = model.predict(&far.view()).expect("prediction");
/// assert!((prediction.value[0] - plane).abs() < 1e-9);
/// ```
#[derive(Debug, Clone)]
pub struct EnhancedKriging<F: EnhancedKrigingFloat> {
    /// Sample points
    points: Array2<F>,

    /// Sample values
    values: Array1<F>,

    /// Covariance model (with the estimated parameters when they were
    /// optimized)
    anisotropic_cov: AnisotropicCovariance<F>,

    /// Trend of the model
    trend_fn: TrendFunction,

    /// Trend basis and the normalization of its coordinates
    basis: TrendBasis<F>,

    /// Prior of the trend coefficients
    trend_prior: TrendPrior<F>,

    /// Factorizations, trend coefficients and weights
    fit: Fit<F>,

    /// Trend functions at the sample points
    basis_functions: Array2<F>,

    /// Priors the model was built with
    priors: Option<KrigingPriors<F>>,

    /// Default number of posterior samples
    n_samples: usize,

    /// Whether posterior samples are drawn jointly over the query points
    compute_full_covariance: bool,

    /// Always true: the computation is exact
    use_exact_computation: bool,

    /// Seed of the posterior samples
    seed: u64,
}

/// One step of the SplitMix64 generator
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A standard normal variate by inversion of a uniform on (0, 1)
fn standard_normal<F: EnhancedKrigingFloat>(state: &mut u64) -> F {
    // 53 random bits, centred in their cell: never 0 or 1
    let uniform = ((splitmix64(state) >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
    F::from_f64(norm_ppf(uniform)).unwrap_or_else(F::zero)
}

/// A factor `B` with `B Bᵀ = a` for a symmetric positive semi-definite
/// matrix (Cholesky with complete pivoting, stopped at the numerical rank);
/// one column per retained pivot
fn semidefinite_factor<F: EnhancedKrigingFloat>(a: &Array2<F>) -> Vec<Vec<F>> {
    let q = a.nrows();
    let mut diagonal: Vec<F> = (0..q).map(|i| a[[i, i]]).collect();
    let largest = diagonal.iter().fold(F::zero(), |m, &d| m.max(d));
    let threshold = largest * F::epsilon() * F::from_usize(q.max(1)).unwrap_or_else(F::one);
    let mut columns: Vec<Vec<F>> = Vec::new();
    for _ in 0..q {
        let mut pivot = 0;
        for i in 1..q {
            if diagonal[i] > diagonal[pivot] {
                pivot = i;
            }
        }
        let remaining = diagonal[pivot];
        if remaining.is_nan() || remaining <= threshold {
            break;
        }
        let root = remaining.sqrt();
        let mut column = vec![F::zero(); q];
        for (i, entry) in column.iter_mut().enumerate() {
            let mut value = a[[i, pivot]];
            for previous in &columns {
                value -= previous[i] * previous[pivot];
            }
            *entry = value / root;
        }
        for (d, &c) in diagonal.iter_mut().zip(column.iter()) {
            *d -= c * c;
        }
        diagonal[pivot] = F::zero();
        columns.push(column);
    }
    columns
}

impl<F: EnhancedKrigingFloat> EnhancedKriging<F> {
    /// Create a builder for the enhanced kriging model
    pub fn builder() -> EnhancedKrigingBuilder<F> {
        EnhancedKrigingBuilder::new()
    }

    fn spec(&self) -> ModelSpec<'_, F> {
        ModelSpec {
            points: &self.points,
            values: &self.values,
            cov_fn: self.anisotropic_cov.cov_fn,
            alpha: self.anisotropic_cov.extra_params,
            basis: &self.basis,
            trend_prior: self.trend_prior,
        }
    }

    fn check_queries(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<()> {
        if querypoints.ncols() != self.points.ncols() {
            return Err(InterpolateError::invalid_input(
                "query points must have the same dimension as sample points".to_string(),
            ));
        }
        Ok(())
    }

    fn query_terms(&self, querypoints: &ArrayView2<F>) -> Vec<QueryTerms<F>> {
        let spec = self.spec();
        querypoints
            .rows()
            .into_iter()
            .map(|x| self.fit.query(&spec, &x))
            .collect()
    }

    /// Posterior variance of one query point (clamped at zero: the exact
    /// value is non-negative, rounding can leave a tiny negative number at a
    /// sample point)
    fn variance_of(&self, x: &ArrayView1<F>, terms: &QueryTerms<F>) -> F {
        let prior = self.fit.prior_covariance(&self.spec(), x, x);
        self.fit
            .posterior_covariance(prior, terms, terms)
            .max(F::zero())
    }

    /// Predict the noise-free field at new points.
    ///
    /// # Arguments
    ///
    /// * `querypoints` - Points at which to predict, shape `(n_query, n_dims)`
    ///
    /// # Returns
    ///
    /// The predicted values and their variances, including the uncertainty
    /// of the estimated trend (add the nugget for the variance of a new
    /// observation).
    pub fn predict(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<PredictionResult<F>> {
        self.check_queries(querypoints)?;
        let terms = self.query_terms(querypoints);
        let value = Array1::from_iter(terms.iter().map(|t| t.mean));
        let variance = Array1::from_iter(
            querypoints
                .rows()
                .into_iter()
                .zip(terms.iter())
                .map(|(x, t)| self.variance_of(&x, t)),
        );
        Ok(PredictionResult { value, variance })
    }

    /// Predict at new points with the full posterior covariance matrix of
    /// the noise-free field between them.
    pub fn predict_with_covariance(
        &self,
        querypoints: &ArrayView2<F>,
    ) -> InterpolateResult<(Array1<F>, Array2<F>)> {
        self.check_queries(querypoints)?;
        let spec = self.spec();
        let terms = self.query_terms(querypoints);
        let n_query = terms.len();
        let mean = Array1::from_iter(terms.iter().map(|t| t.mean));
        let mut covariance = Array2::zeros((n_query, n_query));
        for i in 0..n_query {
            for j in 0..=i {
                let prior =
                    self.fit
                        .prior_covariance(&spec, &querypoints.row(i), &querypoints.row(j));
                let mut value = self.fit.posterior_covariance(prior, &terms[i], &terms[j]);
                if i == j {
                    value = value.max(F::zero());
                }
                covariance[[i, j]] = value;
                covariance[[j, i]] = value;
            }
        }
        Ok((mean, covariance))
    }

    /// Predict with the Gaussian posterior of the field: quantiles and
    /// samples.
    ///
    /// The quantile at level `p` of a query point is `mean + √variance ·
    /// Φ⁻¹(p)`.  The samples are reproducible: they are generated from the
    /// seed of the model ([`EnhancedKrigingBuilder::seed`]).  With
    /// [`EnhancedKrigingBuilder::compute_full_covariance`] each sample is a
    /// joint draw of the field at all query points (correlated across
    /// them); otherwise every query point is sampled independently from its
    /// own marginal distribution.
    ///
    /// # Arguments
    ///
    /// * `querypoints` - Points at which to predict
    /// * `quantile_levels` - Probabilities in (0, 1), e.g. `[0.05, 0.95]`
    /// * `n_samples` - Number of posterior samples to generate
    ///
    /// # Errors
    ///
    /// A quantile level outside (0, 1) is an error.
    pub fn predict_bayesian(
        &self,
        querypoints: &ArrayView2<F>,
        quantile_levels: &[F],
        n_samples: usize,
    ) -> InterpolateResult<BayesianPredictionResult<F>> {
        self.check_queries(querypoints)?;
        let mut normal_quantiles = Vec::with_capacity(quantile_levels.len());
        for &level in quantile_levels {
            let probability = level.to_f64().unwrap_or(f64::NAN);
            if probability.is_nan() || probability <= 0.0 || probability >= 1.0 {
                return Err(InterpolateError::invalid_input(format!(
                    "quantile level {level} is not a probability in (0, 1)"
                )));
            }
            let z = F::from_f64(norm_ppf(probability)).ok_or_else(|| {
                InterpolateError::ComputationError("normal quantile not representable".to_string())
            })?;
            normal_quantiles.push((level, z));
        }

        let (mean, covariance) = if self.compute_full_covariance && n_samples > 0 {
            self.predict_with_covariance(querypoints)?
        } else {
            let prediction = self.predict(querypoints)?;
            (prediction.value, Array2::from_diag(&prediction.variance))
        };
        let n_query = mean.len();
        let variance = covariance.diag().to_owned();
        let std_dev = variance.mapv(|v| v.sqrt());

        let quantiles = if normal_quantiles.is_empty() {
            None
        } else {
            Some(
                normal_quantiles
                    .iter()
                    .map(|&(level, z)| {
                        (
                            level,
                            Array1::from_shape_fn(n_query, |i| mean[i] + std_dev[i] * z),
                        )
                    })
                    .collect(),
            )
        };

        let posterior_samples = if n_samples == 0 {
            None
        } else {
            let mut state = self.seed;
            let mut samples = Array2::zeros((n_samples, n_query));
            if self.compute_full_covariance {
                let factor = semidefinite_factor(&covariance);
                for s in 0..n_samples {
                    for i in 0..n_query {
                        samples[[s, i]] = mean[i];
                    }
                    for column in &factor {
                        let z: F = standard_normal(&mut state);
                        for i in 0..n_query {
                            samples[[s, i]] += column[i] * z;
                        }
                    }
                }
            } else {
                for s in 0..n_samples {
                    for i in 0..n_query {
                        let z: F = standard_normal(&mut state);
                        samples[[s, i]] = mean[i] + std_dev[i] * z;
                    }
                }
            }
            Some(samples)
        };

        Ok(BayesianPredictionResult {
            mean,
            variance,
            posterior_samples,
            quantiles,
            log_marginal_likelihood: self.fit.log_marginal_likelihood,
        })
    }

    /// Log marginal likelihood of the data for the covariance parameters of
    /// the model.
    ///
    /// With the flat trend prior this is the restricted likelihood — the
    /// trend coefficients (of the monomials of the original coordinates)
    /// integrated out: `−rᵀK⁻¹r/2 − ln|K|/2 − ln|FᵀK⁻¹F|/2 − (n − p)
    /// ln(2π)/2` with `r = y − Fβ`.  With a normal trend prior it is the
    /// density of the data under the Gaussian process with the trend
    /// integrated out, and with fixed trend coefficients the density of the
    /// residuals under the covariance model.
    pub fn log_marginal_likelihood(&self) -> F {
        self.fit.log_marginal_likelihood
    }

    /// Get the sample points
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Get the sample values
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// Get the covariance model (with the estimated parameters when they
    /// were optimized)
    pub fn anisotropic_cov(&self) -> &AnisotropicCovariance<F> {
        &self.anisotropic_cov
    }

    /// Get the trend of the model
    pub fn trend_function(&self) -> TrendFunction {
        self.trend_fn
    }

    /// Get the covariance matrix `K = C(X, X) + nugget I`
    pub fn cov_matrix(&self) -> &Array2<F> {
        &self.fit.cov_matrix
    }

    /// Get the lower Cholesky factor of the covariance matrix
    pub fn cholesky_factor(&self) -> Option<&Array2<F>> {
        Some(&self.fit.cholesky)
    }

    /// Get the kriging weights `K⁻¹ (y − F β)`
    pub fn weights(&self) -> &Array1<F> {
        &self.fit.weights
    }

    /// Get the trend coefficients: the coefficients of the trend monomials
    /// of the original coordinates, in the order documented on
    /// [`TrendFunction`]
    pub fn trend_coeffs(&self) -> Option<&Array1<F>> {
        Some(&self.fit.beta_raw)
    }

    /// Get the priors the model was built with
    pub fn priors(&self) -> Option<&KrigingPriors<F>> {
        self.priors.as_ref()
    }

    /// Get the default number of posterior samples
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Get the trend functions evaluated at the sample points (one row per
    /// point, one column per trend monomial)
    pub fn basis_functions(&self) -> Option<&Array2<F>> {
        Some(&self.basis_functions)
    }

    /// Whether posterior samples are drawn jointly over the query points
    pub fn compute_full_covariance(&self) -> bool {
        self.compute_full_covariance
    }

    /// Always true: the computation is exact
    pub fn use_exact_computation(&self) -> bool {
        self.use_exact_computation
    }
}

/// Create an ordinary kriging model (constant trend) with an isotropic
/// covariance and the default nugget of the builder (`1e-10`).
///
/// # Arguments
///
/// * `points` - Sample points with shape `(n_points, n_dims)`
/// * `values` - Sample values
/// * `cov_fn` - Covariance function
/// * `length_scale` - Length scale of the covariance function
/// * `sigma_sq` - Signal variance
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::make_enhanced_kriging;
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let points =
///     Array2::from_shape_vec((4, 2), vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
///         .expect("4 x 2 points");
/// let values = array![1.0_f64, 2.0, 3.0, 4.0];
///
/// let kriging = make_enhanced_kriging(
///     &points.view(),
///     &values.view(),
///     CovarianceFunction::Matern52,
///     1.0, // length scale
///     1.0, // signal variance
/// )
/// .expect("valid model");
///
/// // by symmetry the centre of the square gets the mean of the data
/// let centre = kriging.predict(&array![[0.5, 0.5]].view()).expect("prediction");
/// assert!((centre.value[0] - 2.5).abs() < 1e-9);
/// assert!(centre.variance[0] > 0.0);
/// ```
pub fn make_enhanced_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    cov_fn: CovarianceFunction,
    length_scale: F,
    sigma_sq: F,
) -> InterpolateResult<EnhancedKriging<F>> {
    EnhancedKriging::builder()
        .points(points.to_owned())
        .values(values.to_owned())
        .cov_fn(cov_fn)
        .length_scales(Array1::from_elem(points.ncols(), length_scale))
        .sigma_sq(sigma_sq)
        .build()
}

/// Create a universal kriging model: a polynomial trend plus a correlated
/// residual, for data with a drift.
///
/// # Arguments
///
/// * `points` - Sample points with shape `(n_points, n_dims)`
/// * `values` - Sample values
/// * `cov_fn` - Covariance function of the residual
/// * `length_scale` - Length scale of the covariance function
/// * `sigma_sq` - Signal variance
/// * `trend_fn` - Trend (constant, linear, quadratic or of a given degree)
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::{make_universal_kriging, TrendFunction};
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// // z = x + y with small deviations
/// let points = Array2::from_shape_vec(
///     (6, 2),
///     vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0],
/// )
/// .expect("6 x 2 points");
/// let values = array![0.1_f64, 1.05, 0.95, 2.1, 1.9, 2.05];
///
/// let kriging = make_universal_kriging(
///     &points.view(),
///     &values.view(),
///     CovarianceFunction::Exponential,
///     0.5, // length scale
///     0.1, // signal variance
///     TrendFunction::Linear,
/// )
/// .expect("valid model");
///
/// // the estimated trend is close to the plane z = x + y
/// let beta = kriging.trend_coeffs().expect("trend coefficients");
/// assert!(beta[0].abs() < 0.2);
/// assert!((beta[1] - 1.0).abs() < 0.2 && (beta[2] - 1.0).abs() < 0.2);
/// // and far from the data the prediction follows it
/// let far = kriging.predict(&array![[10.0, 10.0]].view()).expect("prediction");
/// assert!((far.value[0] - (beta[0] + 10.0 * beta[1] + 10.0 * beta[2])).abs() < 1e-9);
/// ```
pub fn make_universal_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    cov_fn: CovarianceFunction,
    length_scale: F,
    sigma_sq: F,
    trend_fn: TrendFunction,
) -> InterpolateResult<EnhancedKriging<F>> {
    EnhancedKriging::builder()
        .points(points.to_owned())
        .values(values.to_owned())
        .cov_fn(cov_fn)
        .length_scales(Array1::from_elem(points.ncols(), length_scale))
        .sigma_sq(sigma_sq)
        .trend_fn(trend_fn)
        .build()
}

/// Create a kriging model whose covariance parameters are estimated from
/// the data under prior distributions (maximum a posteriori), with a
/// constant trend.
///
/// # Arguments
///
/// * `points` - Sample points with shape `(n_points, n_dims)`
/// * `values` - Sample values
/// * `cov_fn` - Covariance function
/// * `priors` - Priors of the length scale, `σ²`, the nugget and the trend
///   coefficient (see [`KrigingPriors`])
/// * `n_samples` - Default number of posterior samples of the model
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::{
///     make_bayesian_kriging, KrigingPriors, ParameterPrior,
/// };
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// // noisy observations of f(x) = x
/// let points = Array2::from_shape_vec((8, 1), vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
///     .expect("8 x 1 points");
/// let values = array![0.1, 0.6, 0.9, 1.4, 1.8, 2.3, 2.9, 3.6];
///
/// let priors = KrigingPriors {
///     length_scale_prior: ParameterPrior::Uniform(0.1, 5.0),
///     sigma_sq_prior: ParameterPrior::Uniform(0.01, 10.0),
///     nugget_prior: ParameterPrior::Uniform(0.001, 0.1),
///     trend_coeffs_prior: ParameterPrior::Uniform(-10.0, 10.0),
/// };
/// let kriging = make_bayesian_kriging(
///     &points.view(),
///     &values.view(),
///     CovarianceFunction::Matern52,
///     priors,
///     200,
/// )
/// .expect("valid model");
///
/// // the estimated parameters lie in the support of their priors
/// let cov = kriging.anisotropic_cov();
/// assert!(cov.length_scales[0] >= 0.1 && cov.length_scales[0] <= 5.0);
/// assert!(cov.nugget >= 0.001 && cov.nugget <= 0.1);
///
/// // 90 % interval of the field at x = 1.25
/// let result = kriging
///     .predict_bayesian(&array![[1.25]].view(), &[0.05, 0.95], kriging.n_samples())
///     .expect("prediction");
/// let quantiles = result.quantiles.expect("two levels were requested");
/// assert!(quantiles[0].1[0] < result.mean[0] && result.mean[0] < quantiles[1].1[0]);
/// assert_eq!(result.posterior_samples.expect("samples").nrows(), 200);
/// ```
pub fn make_bayesian_kriging<F: EnhancedKrigingFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    cov_fn: CovarianceFunction,
    priors: KrigingPriors<F>,
    n_samples: usize,
) -> InterpolateResult<EnhancedKriging<F>> {
    BayesianKrigingBuilder::new()
        .points(points.to_owned())
        .values(values.to_owned())
        .cov_fn(cov_fn)
        .with_priors(priors)
        .with_n_samples(n_samples)
        .build()
}
