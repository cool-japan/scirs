//! Kriging interpolation
//!
//! Ordinary kriging: Gaussian-process regression with an unknown constant
//! mean.  The data are modelled as `y_i = f(x_i) + e_i` with
//! `Cov(f(x), f(x')) = C(|x - x'|)` and independent noise `e_i` of variance
//! `nugget`.  With `K = C(X, X) + nugget I`, `k* = C(x*, X)`, `w = K⁻¹ 1` and
//! `s = 1ᵀ w`:
//!
//! * the mean is the generalized-least-squares estimate `μ = wᵀ y / s`;
//! * the prediction is `f(x*) = μ + k*ᵀ K⁻¹ (y - μ 1)`;
//! * the variance is `σ² - k*ᵀ K⁻¹ k* + (1 - wᵀ k*)² / s`, the variance of
//!   the noise-free field at `x*` including the uncertainty of the mean.
//!
//! With `nugget = 0` the predictor interpolates the data and the variance at
//! a data point is zero; with a positive nugget it smooths.  `K` is factored
//! once (Cholesky, `O(n³)`); each prediction costs `O(n²)`.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::norm_estimate::{
    one_norm_condition_scaled, smallest_pivot_index, ScaledNorm,
};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};

/// Prediction result from Kriging interpolation
#[derive(Debug, Clone)]
pub struct PredictionResult<F: Float + FromPrimitive + Display> {
    /// Predicted values
    pub value: Array1<F>,
    /// Prediction variance (uncertainty)
    pub variance: Array1<F>,
}

/// Covariance function types for Kriging
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CovarianceFunction {
    /// Squared exponential (Gaussian) covariance: σ² exp(-r²/l²)
    SquaredExponential,
    /// Exponential covariance: σ² exp(-r/l)
    Exponential,
    /// Matérn 3/2 covariance: σ² (1 + √3r/l) exp(-√3r/l)
    Matern32,
    /// Matérn 5/2 covariance: σ² (1 + √5r/l + 5r²/(3l²)) exp(-√5r/l)
    Matern52,
    /// Rational quadratic covariance: σ² (1 + r²/(2αl²))^(-α)
    RationalQuadratic,
}

/// Kriging interpolator for multi-dimensional data
///
/// Implements ordinary Kriging (Gaussian process regression with an unknown
/// constant mean); see the [module documentation](self) for the formulas.
#[derive(Debug, Clone)]
pub struct KrigingInterpolator<F: Float + FromPrimitive + Display> {
    /// Points coordinates
    points: Array2<F>,
    /// Values at points
    values: Array1<F>,
    /// Covariance function type
    cov_fn: CovarianceFunction,
    /// Signal variance parameter (σ²)
    sigma_sq: F,
    /// Length scale parameter (l)
    length_scale: F,
    /// Nugget parameter (noise variance, added to the diagonal of the covariance matrix)
    nugget: F,
    /// Additional alpha parameter for rational quadratic covariance
    alpha: F,
    /// Lower Cholesky factor `L` of `K = C(X, X) + nugget I`
    cholesky: Array2<F>,
    /// `K⁻¹ (y - μ 1)`
    weights: Array1<F>,
    /// `K⁻¹ 1`
    kinv_ones: Array1<F>,
    /// `1ᵀ K⁻¹ 1`
    ones_kinv_ones: F,
    /// Generalized-least-squares estimate of the constant mean
    mean: F,

    /// Estimate of the 1-norm condition number of `K`
    condition_number: F,
}

/// Lower-triangular Cholesky factor of a symmetric matrix, or `None` when a
/// pivot is not positive beyond its own rounding error (the matrix is not
/// positive definite to working precision) or not finite.
pub(crate) fn cholesky_lower<F: Float + FromPrimitive>(a: &Array2<F>) -> Option<Array2<F>> {
    let n = a.nrows();
    let mut l = Array2::<F>::zeros((n, n));
    for j in 0..n {
        let diagonal = a[[j, j]];
        let mut pivot = diagonal;
        for k in 0..j {
            pivot = pivot - l[[j, k]] * l[[j, k]];
        }
        // Each of the j + 1 terms of the pivot is bounded by the diagonal
        // entry, so a pivot below this bound is rounding noise.
        let noise = diagonal * F::epsilon() * F::from_usize(j + 2)?;
        if !pivot.is_finite() || pivot <= noise {
            return None;
        }
        let root = pivot.sqrt();
        l[[j, j]] = root;
        for i in (j + 1)..n {
            let mut sum = a[[i, j]];
            for k in 0..j {
                sum = sum - l[[i, k]] * l[[j, k]];
            }
            l[[i, j]] = sum / root;
        }
    }
    Some(l)
}

/// Solves `L v = b` for a lower-triangular `L`.
pub(crate) fn solve_lower<F: Float>(l: &Array2<F>, b: &Array1<F>) -> Array1<F> {
    let n = b.len();
    let mut v = Array1::<F>::zeros(n);
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum = sum - l[[i, k]] * v[k];
        }
        v[i] = sum / l[[i, i]];
    }
    v
}

/// Solves `Lᵀ x = v` for a lower-triangular `L`.
pub(crate) fn solve_lower_transposed<F: Float>(l: &Array2<F>, v: &Array1<F>) -> Array1<F> {
    let n = v.len();
    let mut x = Array1::<F>::zeros(n);
    for i in (0..n).rev() {
        let mut sum = v[i];
        for k in (i + 1)..n {
            sum = sum - l[[k, i]] * x[k];
        }
        x[i] = sum / l[[i, i]];
    }
    x
}

/// Solves `L Lᵀ x = b`.
fn cholesky_solve<F: Float>(l: &Array2<F>, b: &Array1<F>) -> Array1<F> {
    solve_lower_transposed(l, &solve_lower(l, b))
}

fn sum_of<F: Float>(v: &Array1<F>) -> F {
    v.iter().fold(F::zero(), |acc, &x| acc + x)
}

fn dot<F: Float>(a: &Array1<F>, b: &Array1<F>) -> F {
    a.iter()
        .zip(b.iter())
        .fold(F::zero(), |acc, (&x, &y)| acc + x * y)
}

/// Correlation `C(r) / σ²` of a covariance function at the scaled distance
/// `t = r / length_scale` (`alpha` is the shape parameter of the rational
/// quadratic covariance, unused by the others)
pub(crate) fn correlation<F: Float + FromPrimitive>(
    t: F,
    covfn: CovarianceFunction,
    alpha: F,
) -> F {
    let constant = |value: f64| F::from_f64(value).unwrap_or_else(F::one);
    match covfn {
        // exp(-t²)
        CovarianceFunction::SquaredExponential => (-t * t).exp(),
        // exp(-t)
        CovarianceFunction::Exponential => (-t).exp(),
        // (1 + √3 t) exp(-√3 t)
        CovarianceFunction::Matern32 => {
            let u = constant(3.0).sqrt() * t;
            (F::one() + u) * (-u).exp()
        }
        // (1 + √5 t + 5 t² / 3) exp(-√5 t)
        CovarianceFunction::Matern52 => {
            let u = constant(5.0).sqrt() * t;
            (F::one() + u + constant(5.0) * t * t / constant(3.0)) * (-u).exp()
        }
        // (1 + t² / (2 α))^(-α)
        CovarianceFunction::RationalQuadratic => {
            (F::one() + t * t / (constant(2.0) * alpha)).powf(-alpha)
        }
    }
}

/// Largest estimated 1-norm condition number at which a solve is accepted.
///
/// Beyond `1/ε` the rounding errors of the factorization are as large as the
/// solution itself — no digit of it is determined — so such a system is
/// reported as numerically singular (the LAPACK convention `rcond < ε`).
/// Cholesky and LU pivots do not reveal this on their own: a matrix can keep
/// pivots of ordinary size at a condition number of 1e18.
pub(crate) fn condition_limit<F: Float>() -> F {
    F::one() / F::epsilon()
}

/// The 1-norm condition number `|A|₁ |A⁻¹|₁` of the symmetric positive
/// definite `a` with lower Cholesky factor `l`, by the crate's shared routine
/// ([`one_norm_condition_scaled`]): `|A|₁` exactly; `|A⁻¹|₁` from every column of
/// the inverse up to 128 points (the exact value), above that a lower bound —
/// Hager's iteration from the uniform vector, from Higham's graded
/// alternating vector, from the column the smallest diagonal entry of `L`
/// points at and from an approximate dominant singular vector.  The product
/// is formed for the matrix scaled by a power of two, so the variance scale
/// of the model has no influence.
///
/// The extra starts matter for covariance matrices: two nearly coincident
/// points make `K⁻¹ ≈ c (e_i − e_j)(e_i − e_j)ᵀ`, a direction the uniform
/// vector is orthogonal to.
pub(crate) fn spd_condition_estimate<F: Float + FromPrimitive>(a: &Array2<F>, l: &Array2<F>) -> F {
    let n = l.nrows();
    // in units of a power of two: the column sums of a covariance matrix whose variance is
    // near the largest number of the type overflow
    let one_norm = ScaledNorm::of_matrix(a.nrows(), a.ncols(), |i, j| a[[i, j]]);
    let seed = smallest_pivot_index((0..n).map(|k| l[[k, k]]));
    // K is symmetric: K⁻ᵀ = K⁻¹, one kind of solve serves both steps
    let solve = |x: &[F]| Ok(cholesky_solve(l, &Array1::from(x.to_vec())).to_vec());
    one_norm_condition_scaled(n, one_norm, solve, solve, seed.as_slice())
        // the solves cannot fail; NaN is refused by `check_conditioning` like a singular system
        .unwrap_or_else(|_| F::nan())
}

/// `Err` when `condition` exceeds [`condition_limit`] (or is NaN): the
/// system called `what` is numerically singular; `advice` says what to change.
pub(crate) fn check_conditioning<F: Float>(
    condition: F,
    what: &str,
    advice: &str,
) -> InterpolateResult<()> {
    let limit = condition_limit::<F>();
    if condition.is_nan() || condition > limit {
        return Err(InterpolateError::NumericalInstability {
            message: format!(
                "{what} is numerically singular: its estimated condition number {:.3e} exceeds \
                 1/ε = {:.3e}, so no digit of the solution is determined in this precision; \
                 {advice}",
                condition.to_f64().unwrap_or(f64::NAN),
                limit.to_f64().unwrap_or(f64::NAN),
            ),
        });
    }
    Ok(())
}

impl<F: Float + FromPrimitive + Debug + std::fmt::Display> KrigingInterpolator<F> {
    /// Create a new Kriging interpolator
    ///
    /// # Arguments
    ///
    /// * `points` - Coordinates of sample points
    /// * `values` - Values at the sample points
    /// * `cov_fn` - Covariance function to use
    /// * `sigma_sq` - Signal variance parameter (σ²)
    /// * `length_scale` - Length scale parameter (l)
    /// * `nugget` - Noise variance of the observations (0 interpolates the data exactly)
    /// * `alpha` - Additional parameter for rational quadratic covariance (only used if cov_fn is RationalQuadratic)
    ///
    /// # Returns
    ///
    /// A new `KrigingInterpolator` object
    ///
    /// # Errors
    ///
    /// Besides invalid arguments, [`InterpolateError::NumericalInstability`] is
    /// returned when the covariance matrix is numerically singular: it is not
    /// positive definite to working precision (coincident points with
    /// `nugget = 0`), or its condition number
    /// ([`condition_number`](Self::condition_number)) exceeds `1/ε` — points
    /// close together relative to `length_scale`, which the squared exponential
    /// covariance reaches soonest.  Beyond that limit no digit of the weights
    /// is determined, and the predictor would be a wrong surface rather than
    /// an inaccurate one.  A larger `nugget` or a smaller `length_scale`
    /// removes the problem.  Up to 128 data points the condition number is
    /// the exact one; above that it is a lower bound of the true one (on
    /// symmetric positive definite matrices constructed against the search it
    /// fell to between 0.21 and 0.07 of it), so a model of more than 128
    /// points beyond the limit can still be accepted.  An accepted model
    /// loses about `log10(condition_number)` of its 16 digits.
    ///
    /// # Examples
    ///
    /// ```
    /// use scirs2_core::ndarray::{array, Array2};
    /// use scirs2_interpolate::advanced::kriging::{KrigingInterpolator, CovarianceFunction};
    ///
    /// // Create 2D points
    /// let points = Array2::from_shape_vec((5, 2), vec![
    ///     0.0f64, 0.0,
    ///     1.0, 0.0,
    ///     0.0, 1.0,
    ///     1.0, 1.0,
    ///     0.5, 0.5
    /// ]).expect("Operation failed");
    ///
    /// // Create values at those points (z = x² + y²)
    /// let values = array![0.0f64, 1.0, 1.0, 2.0, 0.5];
    ///
    /// // Create a Kriging interpolator with squared exponential covariance
    /// let interp = KrigingInterpolator::new(
    ///     &points.view(),
    ///     &values.view(),
    ///     CovarianceFunction::SquaredExponential,
    ///     1.0,  // sigma_sq
    ///     0.5,  // length_scale
    ///     1e-10, // nugget
    ///     1.0   // alpha (not used for SquaredExponential)
    /// ).expect("Operation failed");
    ///
    /// // Interpolate at a new point
    /// let test_point = Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Operation failed");
    /// let result = interp.predict(&test_point.view()).expect("Operation failed");
    /// println!("Interpolated value at (0.25, 0.25): {}", result.value[0]);
    /// println!("Prediction variance: {}", result.variance[0]);
    /// ```
    pub fn new(
        points: &ArrayView2<F>,
        values: &ArrayView1<F>,
        cov_fn: CovarianceFunction,
        sigma_sq: F,
        length_scale: F,
        nugget: F,
        alpha: F,
    ) -> InterpolateResult<Self> {
        // Check inputs
        if points.shape()[0] != values.len() {
            return Err(InterpolateError::invalid_input(
                "number of points must match number of values".to_string(),
            ));
        }

        if points.shape()[0] < 2 {
            return Err(InterpolateError::invalid_input(
                "at least 2 points are required for Kriging interpolation".to_string(),
            ));
        }

        if sigma_sq <= F::zero() {
            return Err(InterpolateError::invalid_parameter_with_suggestion(
                "sigma_sq",
                sigma_sq,
                "Kriging interpolation",
                "must be positive (signal variance: try sample variance of your data or 1.0 as default)"
            ));
        }

        if length_scale <= F::zero() {
            return Err(InterpolateError::invalid_parameter_with_suggestion(
                "length_scale",
                length_scale,
                "Kriging interpolation",
                "must be positive (correlation length: try mean distance between points or use cross-validation)"
            ));
        }

        if nugget < F::zero() {
            return Err(InterpolateError::invalid_input(
                "nugget must be non-negative".to_string(),
            ));
        }

        if cov_fn == CovarianceFunction::RationalQuadratic && alpha <= F::zero() {
            return Err(InterpolateError::invalid_parameter_with_suggestion(
                "alpha",
                alpha,
                "rational quadratic Kriging",
                "must be positive (shape parameter: typical values 0.5-2.0, try 1.0 as default)",
            ));
        }

        if points.iter().any(|v| !v.is_finite()) || values.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "points and values must be finite".to_string(),
            ));
        }
        if !sigma_sq.is_finite()
            || !length_scale.is_finite()
            || !nugget.is_finite()
            || !alpha.is_finite()
        {
            return Err(InterpolateError::invalid_input(
                "sigma_sq, length_scale, nugget and alpha must be finite".to_string(),
            ));
        }

        // K = C(X, X) + nugget I
        let n_points = points.shape()[0];
        let mut cov_matrix = Array2::zeros((n_points, n_points));
        for i in 0..n_points {
            cov_matrix[[i, i]] = sigma_sq + nugget;
            for j in 0..i {
                let dist = Self::distance(
                    &points.slice(scirs2_core::ndarray::s![i, ..]),
                    &points.slice(scirs2_core::ndarray::s![j, ..]),
                );
                let cov = Self::covariance(dist, sigma_sq, length_scale, cov_fn, alpha);
                cov_matrix[[i, j]] = cov;
                cov_matrix[[j, i]] = cov;
            }
        }

        let cholesky =
            cholesky_lower(&cov_matrix).ok_or_else(|| InterpolateError::NumericalInstability {
                message: "Kriging covariance matrix is not positive definite to working precision \
                          (coincident or nearly coincident points): increase nugget or decrease \
                          length_scale"
                    .to_string(),
            })?;

        // cond₁(K) = |K|₁ |K⁻¹|₁, the second factor estimated from the factorization.
        // A positive definite factorization can still hide a matrix that is singular
        // to working precision; the estimate decides.
        let condition_number = spd_condition_estimate(&cov_matrix, &cholesky);
        check_conditioning(
            condition_number,
            "Kriging covariance matrix",
            "increase nugget or decrease length_scale (the squared exponential covariance \
             reaches this soonest), or remove nearly coincident points",
        )?;

        // w = K⁻¹ 1 and s = 1ᵀ w (positive, K being positive definite)
        let ones = Array1::from_elem(n_points, F::one());
        let kinv_ones = cholesky_solve(&cholesky, &ones);
        let ones_kinv_ones = sum_of(&kinv_ones);
        if !ones_kinv_ones.is_finite() || ones_kinv_ones <= F::zero() {
            return Err(InterpolateError::NumericalInstability {
                message: "Kriging system is numerically singular: increase nugget or decrease \
                          length_scale"
                    .to_string(),
            });
        }

        // μ = 1ᵀ K⁻¹ y / s, evaluated around the arithmetic mean of the data
        // so that a large common offset does not cancel in the weights.
        let n_as_float = F::from_usize(n_points).ok_or_else(|| {
            InterpolateError::ComputationError("number of points is not representable".to_string())
        })?;
        let centre = sum_of(&values.to_owned()) / n_as_float;
        let centred = values.mapv(|v| v - centre);
        let shift = sum_of(&cholesky_solve(&cholesky, &centred)) / ones_kinv_ones;
        let mean = centre + shift;
        let residual = centred.mapv(|v| v - shift);
        let weights = cholesky_solve(&cholesky, &residual);

        Ok(Self {
            points: points.to_owned(),
            values: values.to_owned(),
            cov_fn,
            sigma_sq,
            length_scale,
            nugget,
            alpha,
            cholesky,
            weights,
            kinv_ones,
            ones_kinv_ones,
            mean,
            condition_number,
        })
    }

    /// Calculate the Euclidean distance between two points
    fn distance(p1: &ArrayView1<F>, p2: &ArrayView1<F>) -> F {
        let mut sum_sq = F::zero();
        for (&x1, &x2) in p1.iter().zip(p2.iter()) {
            let diff = x1 - x2;
            sum_sq = sum_sq + diff * diff;
        }
        sum_sq.sqrt()
    }

    /// Evaluate the covariance function
    fn covariance(r: F, sigma_sq: F, length_scale: F, covfn: CovarianceFunction, alpha: F) -> F {
        sigma_sq * correlation(r / length_scale, covfn, alpha)
    }

    /// Predict at new points with uncertainty quantification
    ///
    /// # Arguments
    ///
    /// * `querypoints` - Points at which to predict
    ///
    /// # Returns
    ///
    /// The predicted values of the noise-free field and their variances
    /// (`σ² - k*ᵀ K⁻¹ k* + (1 - 1ᵀ K⁻¹ k*)² / (1ᵀ K⁻¹ 1)`).  Far from the data
    /// the prediction tends to the estimated mean and the variance to
    /// `σ² + 1 / (1ᵀ K⁻¹ 1)`.
    pub fn predict(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<PredictionResult<F>> {
        // Check dimensions
        if querypoints.shape()[1] != self.points.shape()[1] {
            return Err(InterpolateError::invalid_input(
                "query points must have the same dimension as sample points".to_string(),
            ));
        }

        let n_query = querypoints.shape()[0];
        let n_points = self.points.shape()[0];

        let mut values = Array1::zeros(n_query);
        let mut variances = Array1::zeros(n_query);
        let mut k_star = Array1::zeros(n_points);

        for i in 0..n_query {
            let query_point = querypoints.slice(scirs2_core::ndarray::s![i, ..]);

            // Covariances between the query point and the sample points
            for j in 0..n_points {
                let sample_point = self.points.slice(scirs2_core::ndarray::s![j, ..]);
                let dist = Self::distance(&query_point, &sample_point);
                k_star[j] = Self::covariance(
                    dist,
                    self.sigma_sq,
                    self.length_scale,
                    self.cov_fn,
                    self.alpha,
                );
            }

            values[i] = self.mean + dot(&k_star, &self.weights);

            // k*ᵀ K⁻¹ k* = |L⁻¹ k*|²
            let half_solve = solve_lower(&self.cholesky, &k_star);
            let explained = dot(&half_solve, &half_solve);
            let mean_term = F::one() - dot(&self.kinv_ones, &k_star);
            let variance = self.sigma_sq - explained + mean_term * mean_term / self.ones_kinv_ones;

            // The exact value is non-negative; rounding can leave a tiny
            // negative number at (or next to) a sample point.
            variances[i] = if variance < F::zero() {
                F::zero()
            } else {
                variance
            };
        }

        Ok(PredictionResult {
            value: values,
            variance: variances,
        })
    }

    /// Generalized-least-squares estimate of the constant mean
    /// (`1ᵀ K⁻¹ y / 1ᵀ K⁻¹ 1`), the value the prediction tends to far from the data
    pub fn mean(&self) -> F {
        self.mean
    }

    /// Estimate of the 1-norm condition number `|K|₁ |K⁻¹|₁` of the covariance
    /// matrix `K = C(X, X) + nugget I` that the model solves with.
    ///
    /// `|K|₁` is exact; `|K⁻¹|₁` comes from the Cholesky factor at construction:
    /// every column of `K⁻¹` for at most 128 points (the exact value, to the
    /// rounding of the solves), and above that a lower bound found by Hager's
    /// iteration from four starting vectors (see
    /// [`norm_estimate`](crate::numerical_stability_modules::norm_estimate)).
    /// `tests/kriging_reference.rs` compares it with a 50-digit computation on
    /// 17 reference models and on 33 models with two nearly coincident points.
    ///
    /// The rounding error of a prediction is proportional to it: with
    /// `nugget = 0` the predictor reproduces the data to about
    /// `n · condition_number · ε` relative to their size, so a model that
    /// was accepted with a condition number of 1e10 interpolates to six
    /// digits, not to sixteen.
    pub fn condition_number(&self) -> F {
        self.condition_number
    }

    /// Get the sample points
    pub fn points(&self) -> &Array2<F> {
        &self.points
    }

    /// Get the sample values
    pub fn values(&self) -> &Array1<F> {
        &self.values
    }

    /// Get the covariance function type
    pub fn covariance_function(&self) -> CovarianceFunction {
        self.cov_fn
    }

    /// Get the signal variance parameter (σ²)
    pub fn sigma_sq(&self) -> F {
        self.sigma_sq
    }

    /// Get the length scale parameter
    pub fn length_scale(&self) -> F {
        self.length_scale
    }

    /// Get the nugget parameter (noise variance)
    pub fn nugget(&self) -> F {
        self.nugget
    }

    /// Get the alpha parameter (for rational quadratic covariance)
    pub fn alpha(&self) -> F {
        self.alpha
    }
}

/// Create a Kriging interpolator with a specific covariance function
///
/// # Arguments
///
/// * `points` - Coordinates of sample points
/// * `values` - Values at the sample points
/// * `cov_fn` - Covariance function to use
/// * `sigma_sq` - Signal variance parameter (σ²)
/// * `length_scale` - Length scale parameter (l)
/// * `nugget` - Noise variance of the observations (0 interpolates the data exactly)
/// * `alpha` - Additional parameter for rational quadratic covariance (only used if cov_fn is RationalQuadratic)
///
/// # Returns
///
/// A new `KrigingInterpolator` object
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array2};
/// use scirs2_interpolate::advanced::kriging::{make_kriging_interpolator, CovarianceFunction};
///
/// // Create 2D points
/// let points = Array2::from_shape_vec((5, 2), vec![
///     0.0f64, 0.0,
///     1.0, 0.0,
///     0.0, 1.0,
///     1.0, 1.0,
///     0.5, 0.5
/// ]).expect("Operation failed");
///
/// // Create values at those points (z = x² + y²)
/// let values = array![0.0f64, 1.0, 1.0, 2.0, 0.5];
///
/// // Create a Kriging interpolator with Matérn 3/2 covariance
/// let interp = make_kriging_interpolator(
///     &points.view(),
///     &values.view(),
///     CovarianceFunction::Matern32,
///     1.0,  // sigma_sq
///     0.5,  // length_scale
///     1e-10, // nugget
///     1.0   // alpha (not used for Matern32)
/// ).expect("Operation failed");
///
/// // Interpolate at a new point
/// let test_point = Array2::from_shape_vec((1, 2), vec![0.25, 0.25]).expect("Operation failed");
/// let result = interp.predict(&test_point.view()).expect("Operation failed");
/// println!("Interpolated value at (0.25, 0.25): {}", result.value[0]);
/// println!("Prediction variance: {}", result.variance[0]);
/// ```
#[allow(dead_code)]
pub fn make_kriging_interpolator<F: crate::traits::InterpolationFloat>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    cov_fn: CovarianceFunction,
    sigma_sq: F,
    length_scale: F,
    nugget: F,
    alpha: F,
) -> InterpolateResult<KrigingInterpolator<F>> {
    KrigingInterpolator::new(
        points,
        values,
        cov_fn,
        sigma_sq,
        length_scale,
        nugget,
        alpha,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    // テスト用アサーション
    use scirs2_core::ndarray::array;

    // The constants below are rows of `tests/data/kriging_reference.json`
    // (cases `unit_square_paraboloid`, `parabola_1d` and `unit_square_plane`),
    // generated by `scripts/reference_values/gen_interpolate_kriging.py`
    // (mpmath, 60 digits, two formulations of the kriging system).

    #[test]
    fn test_kriging_interpolator_exact() {
        // z = x² + y² on the corners and the centre of the unit square
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("5 x 2 points");
        let values = array![0.0, 1.0, 1.0, 2.0, 0.5];

        let nugget = 1e-10;
        let interp = KrigingInterpolator::new(
            &points.view(),
            &values.view(),
            CovarianceFunction::SquaredExponential,
            1.0,
            0.5,
            nugget,
            1.0,
        )
        .expect("positive definite covariance matrix");
        assert!((interp.mean() - 9.3733055743828886e-1).abs() < 1e-13);

        // With a nugget of 1e-10 the predictor passes within about 1e-10 of
        // the data, and the variance left at a sample is the nugget.
        let at_samples = interp.predict(&points.view()).expect("prediction");
        for i in 0..values.len() {
            assert!(
                (at_samples.value[i] - values[i]).abs() < 2e-10,
                "sample {i}: {}",
                at_samples.value[i]
            );
            assert!(
                (at_samples.variance[i] - nugget).abs() < 1e-13,
                "sample {i}: variance {}",
                at_samples.variance[i]
            );
        }

        let queries = Array2::from_shape_vec((3, 2), vec![0.25, 0.25, 0.5, 0.0, 2.0, 2.0])
            .expect("3 x 2 queries");
        let want_values = [
            1.3379372241528867e-1,
            4.8473870946312918e-1,
            9.3770854307166944e-1,
        ];
        let want_variances = [
            3.4815158170232965e-1,
            6.6037923820395400e-1,
            1.2435645885836384,
        ];
        let result = interp.predict(&queries.view()).expect("prediction");
        for i in 0..3 {
            assert!(
                (result.value[i] - want_values[i]).abs() < 1e-13,
                "query {i}: value {}",
                result.value[i]
            );
            assert!(
                (result.variance[i] - want_variances[i]).abs() < 1e-13,
                "query {i}: variance {}",
                result.variance[i]
            );
        }
    }

    #[test]
    fn test_kriging_interpolator_prediction() {
        // y = x² at 0, 1, 2, 3, 4
        let points =
            Array2::from_shape_vec((5, 1), vec![0.0, 1.0, 2.0, 3.0, 4.0]).expect("5 x 1 points");
        let values = array![0.0, 1.0, 4.0, 9.0, 16.0];

        let interp = KrigingInterpolator::new(
            &points.view(),
            &values.view(),
            CovarianceFunction::Matern52,
            1.0,
            1.0,
            1e-10,
            1.0,
        )
        .expect("positive definite covariance matrix");
        assert!((interp.mean() - 6.6026708981776983).abs() < 1e-12);

        // The kriging predictor of this model is not the parabola: between
        // the samples it is pulled towards the mean, and far away it is the
        // mean.
        let queries =
            Array2::from_shape_vec((5, 1), vec![0.5, 1.5, 3.5, 6.0, 100.0]).expect("5 x 1 queries");
        let want_values = [
            3.5522776391291666e-2,
            2.4313239044525353,
            1.3182470236816659e+1,
            8.0335465977911901,
            6.6026708981776983,
        ];
        let want_variances = [
            9.0148582935847142e-2,
            8.2243388626212573e-2,
            9.0148582935847142e-2,
            1.2772394543763970,
            1.3850078858386871,
        ];
        let result = interp.predict(&queries.view()).expect("prediction");
        for i in 0..want_values.len() {
            assert!(
                (result.value[i] - want_values[i]).abs() < 1e-12,
                "query {i}: value {}",
                result.value[i]
            );
            assert!(
                (result.variance[i] - want_variances[i]).abs() < 1e-13,
                "query {i}: variance {}",
                result.variance[i]
            );
        }
    }

    /// The kriging weights sum to one, so constant data are reproduced
    /// everywhere — at the samples, between them and far away.
    #[test]
    fn constant_data_give_the_constant() {
        let points = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 1.0, 0.1, 0.2, 0.9, 0.8, 0.7, 0.4, 0.3, 0.6, 0.95],
        )
        .expect("6 x 2 points");
        let values = Array1::from_elem(6, 7.25);
        let queries = Array2::from_shape_vec((4, 2), vec![0.5, 0.5, 0.0, 0.0, 3.0, -2.0, 1e5, 1e5])
            .expect("4 x 2 queries");
        for cov_fn in [
            CovarianceFunction::SquaredExponential,
            CovarianceFunction::Exponential,
            CovarianceFunction::Matern32,
            CovarianceFunction::Matern52,
            CovarianceFunction::RationalQuadratic,
        ] {
            for nugget in [0.0, 0.05] {
                let interp = KrigingInterpolator::new(
                    &points.view(),
                    &values.view(),
                    cov_fn,
                    2.0,
                    0.4,
                    nugget,
                    1.5,
                )
                .expect("positive definite covariance matrix");
                assert!((interp.mean() - 7.25).abs() < 1e-13, "{cov_fn:?}");
                let result = interp.predict(&queries.view()).expect("prediction");
                for i in 0..4 {
                    assert!(
                        (result.value[i] - 7.25).abs() < 1e-13,
                        "{cov_fn:?} nugget {nugget} query {i}: {}",
                        result.value[i]
                    );
                }
            }
        }
    }

    /// The predictor is linear in the data and the variance does not depend
    /// on them.
    #[test]
    fn prediction_is_linear_in_the_data() {
        let points =
            Array2::from_shape_vec((5, 1), vec![0.0, 0.3, 0.45, 0.8, 1.0]).expect("5 x 1 points");
        let first = array![1.0, -2.0, 0.5, 3.0, 0.25];
        let second = array![0.5, 0.75, -1.5, 2.0, 4.0];
        let combined = &first * 2.0 - &second * 3.0;
        let queries =
            Array2::from_shape_vec((4, 1), vec![-0.5, 0.1, 0.6, 1.7]).expect("4 x 1 queries");
        let fit = |values: &Array1<f64>| {
            KrigingInterpolator::new(
                &points.view(),
                &values.view(),
                CovarianceFunction::Matern32,
                1.3,
                0.35,
                0.02,
                1.0,
            )
            .expect("positive definite covariance matrix")
            .predict(&queries.view())
            .expect("prediction")
        };
        let (p1, p2, p3) = (fit(&first), fit(&second), fit(&combined));
        for i in 0..4 {
            let want = 2.0 * p1.value[i] - 3.0 * p2.value[i];
            assert!((p3.value[i] - want).abs() < 1e-13, "query {i}");
            assert_eq!(p1.variance[i], p2.variance[i]);
            assert_eq!(p1.variance[i], p3.variance[i]);
        }
    }

    #[test]
    fn invalid_input_is_rejected() {
        let points = Array2::from_shape_vec((3, 1), vec![0.0, 1.0, 2.0]).expect("3 x 1 points");
        let values = array![1.0, 2.0, 3.0];
        let build = |sigma_sq: f64, length_scale: f64, nugget: f64, alpha: f64| {
            KrigingInterpolator::new(
                &points.view(),
                &values.view(),
                CovarianceFunction::RationalQuadratic,
                sigma_sq,
                length_scale,
                nugget,
                alpha,
            )
        };
        assert!(build(1.0, 1.0, 0.0, 1.0).is_ok());
        assert!(build(0.0, 1.0, 0.0, 1.0).is_err());
        assert!(build(1.0, 0.0, 0.0, 1.0).is_err());
        assert!(build(1.0, 1.0, -1e-3, 1.0).is_err());
        assert!(build(1.0, 1.0, 0.0, 0.0).is_err());
        assert!(build(f64::NAN, 1.0, 0.0, 1.0).is_err());
        assert!(build(1.0, f64::INFINITY, 0.0, 1.0).is_err());
        assert!(build(1.0, 1.0, f64::NAN, 1.0).is_err());

        let with_nan = array![1.0, f64::NAN, 3.0];
        assert!(KrigingInterpolator::new(
            &points.view(),
            &with_nan.view(),
            CovarianceFunction::Exponential,
            1.0,
            1.0,
            0.0,
            1.0,
        )
        .is_err());

        let short = array![1.0, 2.0];
        assert!(KrigingInterpolator::new(
            &points.view(),
            &short.view(),
            CovarianceFunction::Exponential,
            1.0,
            1.0,
            0.0,
            1.0,
        )
        .is_err());

        let interp = build(1.0, 1.0, 0.0, 1.0).expect("valid model");
        let wrong_dimension = Array2::<f64>::zeros((1, 2));
        assert!(interp.predict(&wrong_dimension.view()).is_err());
    }

    #[test]
    fn single_precision_interpolates() {
        let points =
            Array2::from_shape_vec((4, 1), vec![0.0_f32, 1.0, 2.5, 4.0]).expect("4 x 1 points");
        let values = array![1.0_f32, 3.0, 2.0, 5.0];
        let interp = KrigingInterpolator::new(
            &points.view(),
            &values.view(),
            CovarianceFunction::Exponential,
            1.0,
            1.5,
            0.0,
            1.0,
        )
        .expect("positive definite covariance matrix");
        let result = interp.predict(&points.view()).expect("prediction");
        for i in 0..4 {
            assert!((result.value[i] - values[i]).abs() < 1e-5);
            assert!(result.variance[i] < 1e-5);
        }
    }

    #[test]
    fn test_covariance_functions() {
        // Test that all covariance functions produce reasonable values
        let sigma_sq = 2.0;
        let length_scale = 0.5;
        let alpha = 1.0;

        // At r = 0, all functions should return sigma_sq
        assert_eq!(
            KrigingInterpolator::<f64>::covariance(
                0.0,
                sigma_sq,
                length_scale,
                CovarianceFunction::SquaredExponential,
                alpha
            ),
            sigma_sq
        );
        assert_eq!(
            KrigingInterpolator::<f64>::covariance(
                0.0,
                sigma_sq,
                length_scale,
                CovarianceFunction::Exponential,
                alpha
            ),
            sigma_sq
        );
        assert_eq!(
            KrigingInterpolator::<f64>::covariance(
                0.0,
                sigma_sq,
                length_scale,
                CovarianceFunction::Matern32,
                alpha
            ),
            sigma_sq
        );
        assert_eq!(
            KrigingInterpolator::<f64>::covariance(
                0.0,
                sigma_sq,
                length_scale,
                CovarianceFunction::Matern52,
                alpha
            ),
            sigma_sq
        );
        assert_eq!(
            KrigingInterpolator::<f64>::covariance(
                0.0,
                sigma_sq,
                length_scale,
                CovarianceFunction::RationalQuadratic,
                alpha
            ),
            sigma_sq
        );

        // At r = length_scale, all functions should decay
        let se_cov = KrigingInterpolator::<f64>::covariance(
            length_scale,
            sigma_sq,
            length_scale,
            CovarianceFunction::SquaredExponential,
            alpha,
        );
        assert!(se_cov < sigma_sq);
        assert!(se_cov > 0.0);

        // Exponential decays faster than squared exponential for r < length_scale.
        //
        // This was previously checked AT r == length_scale, where
        // `assert!(exp_cov < se_cov)` can never hold: both formulas evaluate
        // to exactly the same value there. With scaled_dist = r/l = 1:
        //   SquaredExponential(l) = sigma_sq * exp(-1^2) = sigma_sq * exp(-1)
        //   Exponential(l)        = sigma_sq * exp(-1)   = sigma_sq * exp(-1)
        // i.e. r == length_scale is exactly the crossover point, not a place
        // where one decays "faster" than the other. For scaled_dist x < 1,
        // x^2 < x, so exp(-x^2) > exp(-x), i.e. SquaredExponential > Exponential
        // strictly -- so the comparison is only meaningful for r < length_scale
        // (for r > length_scale the ordering flips the other way, since the
        // quadratic exponent then dominates and SquaredExponential decays
        // faster instead).
        let r_near = length_scale / 2.0;
        let exp_cov_near = KrigingInterpolator::<f64>::covariance(
            r_near,
            sigma_sq,
            length_scale,
            CovarianceFunction::Exponential,
            alpha,
        );
        let se_cov_near = KrigingInterpolator::<f64>::covariance(
            r_near,
            sigma_sq,
            length_scale,
            CovarianceFunction::SquaredExponential,
            alpha,
        );
        assert!(
            exp_cov_near < se_cov_near,
            "Exponential cov {exp_cov_near} should be < SquaredExponential cov {se_cov_near} for r={r_near} < length_scale={length_scale}"
        );
    }

    #[test]
    fn test_make_kriging_interpolator() {
        // z = x + y on the corners of the unit square
        let points = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("4 x 2 points");
        let values = array![0.0, 1.0, 1.0, 2.0];

        let interp = make_kriging_interpolator(
            &points.view(),
            &values.view(),
            CovarianceFunction::SquaredExponential,
            1.0,
            0.5,
            1e-10,
            1.0,
        )
        .expect("positive definite covariance matrix");

        // By symmetry the centre of the square gets the mean of the data, 1;
        // (0.5, 0) lies on an edge whose ends carry 0 and 1.
        let queries = Array2::from_shape_vec((3, 2), vec![0.5, 0.5, 0.5, 0.0, 1.5, 1.5])
            .expect("3 x 2 queries");
        let want_values = [1.0, 6.3873731573434254e-1, 1.1353806831528326];
        let want_variances = [
            9.8857111865311733e-1,
            7.5415735137139900e-1,
            1.1776227534934397,
        ];
        let result = interp.predict(&queries.view()).expect("prediction");
        for i in 0..3 {
            assert!(
                (result.value[i] - want_values[i]).abs() < 1e-13,
                "query {i}: value {}",
                result.value[i]
            );
            assert!(
                (result.variance[i] - want_variances[i]).abs() < 1e-13,
                "query {i}: variance {}",
                result.variance[i]
            );
        }
    }
}
