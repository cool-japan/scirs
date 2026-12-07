//! Builders of the enhanced kriging models.

use super::model::{Metric, ModelSpec, TrendPrior};
use super::optimize::{maximize_posterior, validate_prior, DataScales, Hyper, HyperPriors};
use super::trend::TrendBasis;
use super::{
    AnisotropicCovariance, EnhancedKriging, EnhancedKrigingFloat, KrigingPriors, ParameterPrior,
    TrendFunction,
};
use crate::advanced::kriging::CovarianceFunction;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, Array2};

fn constant<F: EnhancedKrigingFloat>(value: f64) -> F {
    F::from_f64(value).unwrap_or_else(F::one)
}

/// Builder of an [`EnhancedKriging`] model.
///
/// Defaults: squared-exponential covariance, unit length scales, `σ² = 1`,
/// nugget `1e-10`, no rotation, constant trend, parameters used as given
/// (not optimized), independent posterior samples with seed 0.
#[derive(Debug, Clone)]
pub struct EnhancedKrigingBuilder<F: EnhancedKrigingFloat> {
    /// Sample points
    points: Option<Array2<F>>,

    /// Sample values
    values: Option<Array1<F>>,

    /// Covariance function
    cov_fn: CovarianceFunction,

    /// Range along each principal axis
    length_scales: Option<Array1<F>>,

    /// Signal variance
    sigma_sq: F,

    /// Rotation angles of the principal axes
    angles: Option<Array1<F>>,

    /// Noise variance of the observations
    nugget: F,

    /// Shape parameter of the rational quadratic covariance
    extra_params: F,

    /// Trend of the model
    trend_fn: TrendFunction,

    /// Complete covariance specification (replaces the individual settings)
    anisotropic_cov: Option<AnisotropicCovariance<F>>,

    /// Priors of the covariance parameters and of the trend coefficients
    priors: Option<KrigingPriors<F>>,

    /// Default number of posterior samples
    n_samples: usize,

    /// Whether posterior samples are drawn jointly over the query points
    compute_full_covariance: bool,

    /// Whether to use exact computation (the only mode there is)
    use_exact_computation: bool,

    /// Whether to estimate the covariance parameters
    optimize_parameters: bool,

    /// Seed of the posterior samples
    seed: u64,
}

impl<F: EnhancedKrigingFloat> Default for EnhancedKrigingBuilder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: EnhancedKrigingFloat> EnhancedKrigingBuilder<F> {
    /// Create a new builder with the default settings
    pub fn new() -> Self {
        Self {
            points: None,
            values: None,
            cov_fn: CovarianceFunction::SquaredExponential,
            length_scales: None,
            sigma_sq: F::one(),
            angles: None,
            nugget: constant(1e-10),
            extra_params: F::one(),
            trend_fn: TrendFunction::Constant,
            anisotropic_cov: None,
            priors: None,
            n_samples: 0,
            compute_full_covariance: false,
            use_exact_computation: true,
            optimize_parameters: false,
            seed: 0,
        }
    }

    /// Set the sample points, shape `(n_points, n_dims)`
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
    pub fn cov_fn(mut self, covfn: CovarianceFunction) -> Self {
        self.cov_fn = covfn;
        self
    }

    /// Set the range along each principal axis (one value per dimension, or
    /// a single value for an isotropic covariance)
    pub fn length_scales(mut self, lengthscales: Array1<F>) -> Self {
        self.length_scales = Some(lengthscales);
        self
    }

    /// Set the signal variance `σ²`
    pub fn sigma_sq(mut self, sigmasq: F) -> Self {
        self.sigma_sq = sigmasq;
        self
    }

    /// Set the rotation angles of the principal axes: one angle per pair of
    /// coordinates in lexicographic order (one angle in two dimensions,
    /// three in three)
    pub fn angles(mut self, angles: Array1<F>) -> Self {
        self.angles = Some(angles);
        self
    }

    /// Set the nugget (noise variance of the observations; 0 interpolates)
    pub fn nugget(mut self, nugget: F) -> Self {
        self.nugget = nugget;
        self
    }

    /// Set the shape parameter `α` of the rational quadratic covariance
    pub fn extra_params(mut self, extraparams: F) -> Self {
        self.extra_params = extraparams;
        self
    }

    /// Set the trend of the model (default: constant)
    pub fn trend_fn(mut self, trend_fn: TrendFunction) -> Self {
        self.trend_fn = trend_fn;
        self
    }

    /// Set the complete covariance specification; it replaces the
    /// covariance function, length scales, `σ²`, angles, nugget and extra
    /// parameter of the builder
    pub fn anisotropic_cov(mut self, anisotropiccov: AnisotropicCovariance<F>) -> Self {
        self.anisotropic_cov = Some(anisotropiccov);
        self
    }

    /// Set the priors.  The trend-coefficient prior always applies; the
    /// priors of the covariance parameters are used when the parameters are
    /// optimized (see [`KrigingPriors`])
    pub fn priors(mut self, priors: KrigingPriors<F>) -> Self {
        self.priors = Some(priors);
        self
    }

    /// Set the default number of posterior samples of the model
    pub fn n_samples(mut self, nsamples: usize) -> Self {
        self.n_samples = nsamples;
        self
    }

    /// Draw posterior samples jointly over the query points (from the full
    /// posterior covariance) instead of independently per point
    pub fn compute_full_covariance(mut self, compute_fullcovariance: bool) -> Self {
        self.compute_full_covariance = compute_fullcovariance;
        self
    }

    /// Exact computation is the only mode of this model: `false` makes
    /// [`build`](Self::build) return an error (`FastKriging` provides the
    /// approximations)
    pub fn use_exact_computation(mut self, use_exactcomputation: bool) -> Self {
        self.use_exact_computation = use_exactcomputation;
        self
    }

    /// Estimate the overall length scale, `σ²` and the nugget: the maximum
    /// a posteriori under the priors, or the maximum of the marginal
    /// likelihood over a data-driven search box when no prior is set.  The
    /// values set on the builder are the starting point, and the ratios
    /// between the length scales are kept.
    pub fn optimize_parameters(mut self, optimizeparameters: bool) -> Self {
        self.optimize_parameters = optimizeparameters;
        self
    }

    /// Set the seed of the posterior samples (default 0)
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit the model.
    ///
    /// # Errors
    ///
    /// Missing or inconsistent input, non-finite data, invalid parameters or
    /// priors, a covariance matrix that is not positive definite to working
    /// precision (coincident points without a nugget), and trend functions
    /// that are linearly dependent at the sample points.
    pub fn build(self) -> InterpolateResult<EnhancedKriging<F>> {
        let points = self
            .points
            .ok_or_else(|| InterpolateError::invalid_input("points must be set".to_string()))?;
        let values = self
            .values
            .ok_or_else(|| InterpolateError::invalid_input("values must be set".to_string()))?;

        let (n_points, n_dims) = points.dim();
        if n_points != values.len() {
            return Err(InterpolateError::invalid_input(
                "number of points must match number of values".to_string(),
            ));
        }
        if n_points < 2 {
            return Err(InterpolateError::invalid_input(
                "at least 2 points are required for Kriging interpolation".to_string(),
            ));
        }
        if n_dims == 0 {
            return Err(InterpolateError::invalid_input(
                "points must have at least one coordinate".to_string(),
            ));
        }
        if points.iter().any(|v| !v.is_finite()) || values.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "points and values must be finite".to_string(),
            ));
        }
        if !self.use_exact_computation {
            return Err(InterpolateError::invalid_input(
                "EnhancedKriging only computes exactly; use FastKriging for an approximation"
                    .to_string(),
            ));
        }

        let mut cov = match self.anisotropic_cov {
            Some(cov) => cov,
            None => AnisotropicCovariance {
                cov_fn: self.cov_fn,
                length_scales: self
                    .length_scales
                    .unwrap_or_else(|| Array1::from_elem(n_dims, F::one())),
                sigma_sq: self.sigma_sq,
                angles: self.angles,
                nugget: self.nugget,
                extra_params: self.extra_params,
            },
        };
        if cov.sigma_sq.is_nan() || cov.sigma_sq <= F::zero() || cov.sigma_sq.is_infinite() {
            return Err(InterpolateError::invalid_input(
                "sigma_sq must be positive and finite".to_string(),
            ));
        }
        if cov.nugget.is_nan() || cov.nugget < F::zero() || cov.nugget.is_infinite() {
            return Err(InterpolateError::invalid_input(
                "nugget must be non-negative and finite".to_string(),
            ));
        }
        if cov.cov_fn == CovarianceFunction::RationalQuadratic
            && (cov.extra_params.is_nan()
                || cov.extra_params <= F::zero()
                || cov.extra_params.is_infinite())
        {
            return Err(InterpolateError::invalid_input(
                "the shape parameter of the rational quadratic covariance (extra_params) must be \
                 positive and finite"
                    .to_string(),
            ));
        }
        // validates the length scales and the angles
        Metric::new(n_dims, &cov.length_scales, cov.angles.as_ref())?;

        let trend_prior = match self.priors.as_ref().map(|p| &p.trend_coeffs_prior) {
            None | Some(ParameterPrior::Uniform(_, _)) => TrendPrior::Flat,
            Some(&ParameterPrior::Normal(mean, std)) => {
                if !mean.is_finite() || std.is_nan() || std <= F::zero() || std.is_infinite() {
                    return Err(InterpolateError::invalid_input(
                        "a normal prior of the trend coefficients needs a finite mean and a \
                         positive, finite standard deviation"
                            .to_string(),
                    ));
                }
                TrendPrior::Normal { mean, std }
            }
            Some(&ParameterPrior::Fixed(value)) => {
                if !value.is_finite() {
                    return Err(InterpolateError::invalid_input(
                        "fixed trend coefficients must be finite".to_string(),
                    ));
                }
                TrendPrior::Fixed(value)
            }
            Some(ParameterPrior::Gamma(_, _)) | Some(ParameterPrior::InverseGamma(_, _)) => {
                return Err(InterpolateError::invalid_input(
                    "gamma and inverse-gamma priors are not supported for trend coefficients \
                     (use Uniform for a flat prior, Normal or Fixed)"
                        .to_string(),
                ));
            }
        };

        let basis = TrendBasis::new(self.trend_fn, &points)?;
        let spec = ModelSpec {
            points: &points,
            values: &values,
            cov_fn: cov.cov_fn,
            alpha: cov.extra_params,
            basis: &basis,
            trend_prior,
        };

        if self.optimize_parameters {
            // the anisotropy ratios are kept; their geometric mean is estimated
            let scales = if cov.length_scales.len() == 1 {
                Array1::from_elem(n_dims, cov.length_scales[0])
            } else {
                cov.length_scales.clone()
            };
            let count = F::from_usize(n_dims).unwrap_or_else(F::one);
            let geometric_mean =
                (scales.iter().fold(F::zero(), |acc, &l| acc + l.ln()) / count).exp();
            let ratios = scales.mapv(|l| l / geometric_mean);
            let unit_metric = Metric::new(n_dims, &ratios, cov.angles.as_ref())?;
            let mut diameter = F::zero();
            for i in 0..n_points {
                for j in 0..i {
                    diameter = diameter.max(unit_metric.distance(&points.row(i), &points.row(j)));
                }
            }
            if diameter.is_nan() || diameter <= F::zero() {
                return Err(InterpolateError::invalid_input(
                    "all sample points coincide: the covariance parameters cannot be estimated"
                        .to_string(),
                ));
            }
            let n = F::from_usize(n_points).unwrap_or_else(F::one);
            let mean = values.iter().fold(F::zero(), |acc, &v| acc + v) / n;
            let spread = values
                .iter()
                .fold(F::zero(), |acc, &v| acc + (v - mean) * (v - mean))
                / (n - F::one());
            let variance = if spread.is_finite() && spread > F::zero() {
                spread
            } else {
                F::one()
            };
            let data = DataScales { diameter, variance };

            let hyper_priors = match &self.priors {
                Some(priors) => HyperPriors {
                    length_scale: priors.length_scale_prior.clone(),
                    sigma_sq: priors.sigma_sq_prior.clone(),
                    nugget: priors.nugget_prior.clone(),
                },
                // no prior: the marginal likelihood over the default search box
                None => HyperPriors {
                    length_scale: ParameterPrior::Uniform(
                        diameter * constant(1e-3),
                        diameter * constant(1e2),
                    ),
                    sigma_sq: ParameterPrior::Uniform(
                        variance * constant(1e-6),
                        variance * constant(1e4),
                    ),
                    nugget: ParameterPrior::Uniform(
                        variance * constant(1e-12),
                        variance * constant(1e2),
                    ),
                },
            };
            let start = Hyper {
                length_scale: geometric_mean,
                sigma_sq: cov.sigma_sq,
                nugget: cov.nugget,
            };
            let angles = cov.angles.clone();
            let best = maximize_posterior(&hyper_priors, start, data, |hyper| {
                let metric = Metric::new(
                    n_dims,
                    &ratios.mapv(|r| r * hyper.length_scale),
                    angles.as_ref(),
                )
                .ok()?;
                spec.fit(metric, hyper.sigma_sq, hyper.nugget)
                    .ok()
                    .map(|fit| fit.log_marginal_likelihood)
            })?;
            cov.length_scales = ratios.mapv(|r| r * best.length_scale);
            cov.sigma_sq = best.sigma_sq;
            cov.nugget = best.nugget;
        } else if let Some(priors) = &self.priors {
            // not used here, but a malformed prior is still a mistake
            validate_prior(&priors.length_scale_prior, "the length scale", false)?;
            validate_prior(&priors.sigma_sq_prior, "sigma_sq", false)?;
            validate_prior(&priors.nugget_prior, "the nugget", true)?;
        }

        let metric = Metric::new(n_dims, &cov.length_scales, cov.angles.as_ref())?;
        let fit = spec.fit(metric, cov.sigma_sq, cov.nugget)?;
        let basis_functions = basis.raw_matrix(&points);

        Ok(EnhancedKriging {
            points,
            values,
            anisotropic_cov: cov,
            trend_fn: self.trend_fn,
            basis,
            trend_prior,
            fit,
            basis_functions,
            priors: self.priors,
            n_samples: self.n_samples,
            compute_full_covariance: self.compute_full_covariance,
            use_exact_computation: true,
            seed: self.seed,
        })
    }
}

/// Builder of a kriging model whose covariance parameters are estimated
/// under priors (maximum a posteriori).
///
/// A parameter with a prior is estimated; a parameter without one keeps the
/// value set on the builder.  Without any prior, all three parameters
/// (length scale, `σ²`, nugget) are set by maximizing the marginal
/// likelihood over a data-driven search box.  The estimation can be switched
/// off with [`with_optimization`](Self::with_optimization).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::enhanced_kriging::BayesianKrigingBuilder;
/// use scirs2_interpolate::advanced::kriging::CovarianceFunction;
///
/// let points = Array2::from_shape_vec((7, 1), vec![0.0, 0.4, 1.0, 1.7, 2.2, 3.1, 4.0])
///     .expect("7 x 1 points");
/// let values = array![0.0, 0.39, 0.84, 0.99, 0.81, 0.04, -0.76];
///
/// let model = BayesianKrigingBuilder::new()
///     .points(points)
///     .values(values)
///     .cov_fn(CovarianceFunction::Matern52)
///     .nugget(1e-6)
///     .with_length_scale_prior(0.2, 5.0)
///     .with_variance_prior(0.01, 10.0)
///     .build()
///     .expect("valid model");
///
/// let cov = model.anisotropic_cov();
/// assert!(cov.length_scales[0] > 0.2 && cov.length_scales[0] < 5.0);
/// assert_eq!(cov.nugget, 1e-6); // no prior: kept
/// ```
#[derive(Debug, Clone)]
pub struct BayesianKrigingBuilder<F: EnhancedKrigingFloat> {
    /// Base kriging builder
    kriging_builder: EnhancedKrigingBuilder<F>,

    /// Bounds of a uniform prior of the length scale
    length_scale_prior: Option<(F, F)>,

    /// Bounds of a uniform prior of the signal variance
    variance_prior: Option<(F, F)>,

    /// Bounds of a uniform prior of the nugget
    nugget_prior: Option<(F, F)>,

    /// General priors (the bounds above take precedence)
    priors: Option<KrigingPriors<F>>,

    /// Default number of posterior samples of the model
    n_samples: usize,

    /// Whether to estimate the covariance parameters
    optimize_parameters: bool,
}

impl<F: EnhancedKrigingFloat> Default for BayesianKrigingBuilder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: EnhancedKrigingFloat> BayesianKrigingBuilder<F> {
    /// Create a new builder: 1000 posterior samples, parameters estimated
    pub fn new() -> Self {
        Self {
            kriging_builder: EnhancedKrigingBuilder::new(),
            length_scale_prior: None,
            variance_prior: None,
            nugget_prior: None,
            priors: None,
            n_samples: 1000,
            optimize_parameters: true,
        }
    }

    /// Set the sample points, shape `(n_points, n_dims)`
    pub fn points(mut self, points: Array2<F>) -> Self {
        self.kriging_builder = self.kriging_builder.points(points);
        self
    }

    /// Set the sample values
    pub fn values(mut self, values: Array1<F>) -> Self {
        self.kriging_builder = self.kriging_builder.values(values);
        self
    }

    /// Set the covariance function
    pub fn cov_fn(mut self, cov_fn: CovarianceFunction) -> Self {
        self.kriging_builder = self.kriging_builder.cov_fn(cov_fn);
        self
    }

    /// Set the trend of the model (default: constant)
    pub fn trend_fn(mut self, trend_fn: TrendFunction) -> Self {
        self.kriging_builder = self.kriging_builder.trend_fn(trend_fn);
        self
    }

    /// Set the length scales: the starting point of the estimation, and the
    /// anisotropy ratios it keeps
    pub fn length_scales(mut self, length_scales: Array1<F>) -> Self {
        self.kriging_builder = self.kriging_builder.length_scales(length_scales);
        self
    }

    /// Set the rotation angles of the principal axes (see
    /// [`EnhancedKrigingBuilder::angles`])
    pub fn angles(mut self, angles: Array1<F>) -> Self {
        self.kriging_builder = self.kriging_builder.angles(angles);
        self
    }

    /// Set the signal variance (kept when it has no prior)
    pub fn sigma_sq(mut self, sigma_sq: F) -> Self {
        self.kriging_builder = self.kriging_builder.sigma_sq(sigma_sq);
        self
    }

    /// Set the nugget (kept when it has no prior)
    pub fn nugget(mut self, nugget: F) -> Self {
        self.kriging_builder = self.kriging_builder.nugget(nugget);
        self
    }

    /// Set the shape parameter `α` of the rational quadratic covariance
    pub fn extra_params(mut self, extra_params: F) -> Self {
        self.kriging_builder = self.kriging_builder.extra_params(extra_params);
        self
    }

    /// Draw posterior samples jointly over the query points
    pub fn compute_full_covariance(mut self, compute_full_covariance: bool) -> Self {
        self.kriging_builder = self
            .kriging_builder
            .compute_full_covariance(compute_full_covariance);
        self
    }

    /// Set the seed of the posterior samples
    pub fn seed(mut self, seed: u64) -> Self {
        self.kriging_builder = self.kriging_builder.seed(seed);
        self
    }

    /// Uniform prior of the (geometric-mean) length scale on `[min, max]`
    pub fn with_length_scale_prior(mut self, min: F, max: F) -> Self {
        self.length_scale_prior = Some((min, max));
        self
    }

    /// Uniform prior of the signal variance `σ²` on `[min, max]`
    pub fn with_variance_prior(mut self, min: F, max: F) -> Self {
        self.variance_prior = Some((min, max));
        self
    }

    /// Uniform prior of the nugget on `[min, max]`
    pub fn with_nugget_prior(mut self, min: F, max: F) -> Self {
        self.nugget_prior = Some((min, max));
        self
    }

    /// General priors of the three covariance parameters and of the trend
    /// coefficients; a uniform prior set with one of the `with_*_prior`
    /// methods takes precedence over the corresponding entry
    pub fn with_priors(mut self, priors: KrigingPriors<F>) -> Self {
        self.priors = Some(priors);
        self
    }

    /// Set the default number of posterior samples of the model
    pub fn with_n_samples(mut self, n_samples: usize) -> Self {
        self.n_samples = n_samples;
        self
    }

    /// Switch the estimation of the covariance parameters on or off
    pub fn with_optimization(mut self, optimize: bool) -> Self {
        self.optimize_parameters = optimize;
        self
    }

    /// Fit the model: estimate the covariance parameters (unless switched
    /// off), then build the kriging model at those values.
    pub fn build(self) -> InterpolateResult<EnhancedKriging<F>> {
        let any_prior = self.priors.is_some()
            || self.length_scale_prior.is_some()
            || self.variance_prior.is_some()
            || self.nugget_prior.is_some();
        let mut builder = self
            .kriging_builder
            .n_samples(self.n_samples)
            .optimize_parameters(self.optimize_parameters);
        if any_prior {
            // a parameter without a prior keeps its value
            let uniform = |bounds: Option<(F, F)>| {
                bounds.map(|(low, high)| ParameterPrior::Uniform(low, high))
            };
            let base = self.priors;
            let (cov_sigma_sq, cov_nugget, cov_length) = match &builder.anisotropic_cov {
                Some(cov) => (cov.sigma_sq, cov.nugget, cov.length_scales.clone()),
                None => (
                    builder.sigma_sq,
                    builder.nugget,
                    builder
                        .length_scales
                        .clone()
                        .unwrap_or_else(|| Array1::from_elem(1, F::one())),
                ),
            };
            let count = F::from_usize(cov_length.len().max(1)).unwrap_or_else(F::one);
            let geometric_mean =
                (cov_length.iter().fold(F::zero(), |acc, &l| acc + l.ln()) / count).exp();
            let priors = KrigingPriors {
                length_scale_prior: uniform(self.length_scale_prior)
                    .or_else(|| base.as_ref().map(|p| p.length_scale_prior.clone()))
                    .unwrap_or(ParameterPrior::Fixed(geometric_mean)),
                sigma_sq_prior: uniform(self.variance_prior)
                    .or_else(|| base.as_ref().map(|p| p.sigma_sq_prior.clone()))
                    .unwrap_or(ParameterPrior::Fixed(cov_sigma_sq)),
                nugget_prior: uniform(self.nugget_prior)
                    .or_else(|| base.as_ref().map(|p| p.nugget_prior.clone()))
                    .unwrap_or(ParameterPrior::Fixed(cov_nugget)),
                trend_coeffs_prior: base
                    .map(|p| p.trend_coeffs_prior)
                    .unwrap_or(ParameterPrior::Uniform(F::neg_infinity(), F::infinity())),
            };
            builder = builder.priors(priors);
        }
        builder.build()
    }

    /// Get the bounds of the uniform length-scale prior
    pub fn length_scale_prior(&self) -> Option<&(F, F)> {
        self.length_scale_prior.as_ref()
    }

    /// Get the bounds of the uniform variance prior
    pub fn variance_prior(&self) -> Option<&(F, F)> {
        self.variance_prior.as_ref()
    }

    /// Get the bounds of the uniform nugget prior
    pub fn nugget_prior(&self) -> Option<&(F, F)> {
        self.nugget_prior.as_ref()
    }

    /// Get the default number of posterior samples
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Check if the estimation of the covariance parameters is enabled
    pub fn optimize_parameters(&self) -> bool {
        self.optimize_parameters
    }
}
