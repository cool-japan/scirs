//! The universal-kriging computations: anisotropic metric, covariance
//! assembly, the generalized-least-squares fit and the pieces a prediction
//! needs.

use super::trend::TrendBasis;
use super::EnhancedKrigingFloat;
use crate::advanced::kriging::{
    check_conditioning, cholesky_lower, correlation, solve_lower, solve_lower_transposed,
    spd_condition_estimate, CovarianceFunction,
};
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// Prior of the trend coefficients (of the monomials of the original
/// coordinates)
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum TrendPrior<F> {
    /// Improper flat prior: classical universal kriging
    Flat,
    /// Independent `N(mean, std²)` on every coefficient
    Normal { mean: F, std: F },
    /// Every coefficient known and equal to the value: simple kriging
    Fixed(F),
}

/// Anisotropic distance `d(a, b) = |S Qᵀ (a − b)|` with `Q` a rotation and
/// `S = diag(1 / length_scale)`
#[derive(Debug, Clone)]
pub(super) struct Metric<F> {
    /// `S Qᵀ`: row `k` is the `k`-th principal axis divided by its range
    transform: Array2<F>,
}

impl<F: EnhancedKrigingFloat> Metric<F> {
    /// Metric with the given ranges along the principal axes.
    ///
    /// The principal axes are the columns of `Q = G₍₀,₁₎ G₍₀,₂₎ ⋯
    /// G₍d−2,d−1₎`, one plane rotation per pair of coordinates in
    /// lexicographic order (`G₍i,j₎(a)` rotates by the angle `a` from axis
    /// `i` towards axis `j`); without angles they are the coordinate axes.
    pub(super) fn new(
        n_dims: usize,
        length_scales: &Array1<F>,
        angles: Option<&Array1<F>>,
    ) -> InterpolateResult<Self> {
        if length_scales.len() != n_dims && length_scales.len() != 1 {
            return Err(InterpolateError::invalid_input(format!(
                "length_scales has {} entries for {n_dims}-dimensional points (give one per \
                 dimension, or a single value for an isotropic covariance)",
                length_scales.len()
            )));
        }
        if length_scales
            .iter()
            .any(|&l| l.is_nan() || l <= F::zero() || l.is_infinite())
        {
            return Err(InterpolateError::invalid_input(
                "length scales must be positive and finite".to_string(),
            ));
        }
        let mut q = Array2::<F>::eye(n_dims);
        if let Some(angles) = angles {
            let n_planes = n_dims * (n_dims.max(1) - 1) / 2;
            if angles.len() != n_planes {
                return Err(InterpolateError::invalid_input(format!(
                    "{} rotation angles given; {n_dims}-dimensional points need {n_planes} (one \
                     per pair of coordinates)",
                    angles.len()
                )));
            }
            if angles.iter().any(|a| !a.is_finite()) {
                return Err(InterpolateError::invalid_input(
                    "rotation angles must be finite".to_string(),
                ));
            }
            let mut next = 0;
            for i in 0..n_dims {
                for j in (i + 1)..n_dims {
                    let (sin, cos) = angles[next].sin_cos();
                    next += 1;
                    // Q <- Q G: only columns i and j change
                    for row in 0..n_dims {
                        let (qi, qj) = (q[[row, i]], q[[row, j]]);
                        q[[row, i]] = cos * qi + sin * qj;
                        q[[row, j]] = cos * qj - sin * qi;
                    }
                }
            }
        }
        let mut transform = Array2::zeros((n_dims, n_dims));
        for k in 0..n_dims {
            let range = if length_scales.len() == 1 {
                length_scales[0]
            } else {
                length_scales[k]
            };
            for i in 0..n_dims {
                transform[[k, i]] = q[[i, k]] / range;
            }
        }
        Ok(Self { transform })
    }

    /// Scaled distance between two points
    pub(super) fn distance(&self, a: &ArrayView1<F>, b: &ArrayView1<F>) -> F {
        let n_dims = self.transform.nrows();
        let mut total = F::zero();
        for k in 0..n_dims {
            let mut u = F::zero();
            for i in 0..n_dims {
                u += self.transform[[k, i]] * (a[i] - b[i]);
            }
            total += u * u;
        }
        total.sqrt()
    }
}

/// Upper-triangular solve `R x = b`
pub(crate) fn solve_upper<F: EnhancedKrigingFloat>(r: &Array2<F>, b: &Array1<F>) -> Array1<F> {
    let p = r.nrows();
    let mut x = b.clone();
    for i in (0..p).rev() {
        let mut sum = x[i];
        for j in (i + 1)..p {
            sum -= r[[i, j]] * x[j];
        }
        x[i] = sum / r[[i, i]];
    }
    x
}

/// Lower-triangular solve `Rᵀ x = b` with `R` upper triangular
pub(crate) fn solve_upper_transposed<F: EnhancedKrigingFloat>(
    r: &Array2<F>,
    b: &Array1<F>,
) -> Array1<F> {
    let p = r.nrows();
    let mut x = b.clone();
    for i in 0..p {
        let mut sum = x[i];
        for j in 0..i {
            sum -= r[[j, i]] * x[j];
        }
        x[i] = sum / r[[i, i]];
    }
    x
}

/// Householder QR of an `m × p` matrix (`m ≥ p`) applied to a right-hand
/// side: returns the upper-triangular `R` and `Qᵀ b`.  `None` when a column
/// is numerically dependent on the previous ones.
pub(crate) fn householder_least_squares<F: EnhancedKrigingFloat>(
    mut a: Array2<F>,
    mut b: Array1<F>,
) -> Option<(Array2<F>, Array1<F>)> {
    let (m, p) = a.dim();
    let mut largest = F::zero();
    for k in 0..p {
        let mut norm = F::zero();
        for i in k..m {
            norm += a[[i, k]] * a[[i, k]];
        }
        let norm = norm.sqrt();
        largest = largest.max(norm);
        // a column within rounding of the span of the previous ones leaves a
        // residual of a few eps times its norm
        let threshold =
            F::epsilon() * F::from_usize(64 * m.max(p)).unwrap_or_else(F::one) * largest;
        if norm.is_nan() || norm <= threshold {
            return None;
        }
        let alpha = if a[[k, k]] > F::zero() { -norm } else { norm };
        // v = x - alpha e_k, stored in place of the column below the diagonal
        let v0 = a[[k, k]] - alpha;
        let v_norm_sq = norm * norm - alpha * a[[k, k]]; // |v|² / 2
        a[[k, k]] = alpha;
        // apply H = I - v vᵀ / (|v|² / 2) to the remaining columns and to b
        for j in (k + 1)..p {
            let mut dot = v0 * a[[k, j]];
            for i in (k + 1)..m {
                dot += a[[i, k]] * a[[i, j]];
            }
            let scale = dot / v_norm_sq;
            a[[k, j]] -= scale * v0;
            for i in (k + 1)..m {
                let vi = a[[i, k]];
                a[[i, j]] -= scale * vi;
            }
        }
        let mut dot = v0 * b[k];
        for i in (k + 1)..m {
            dot += a[[i, k]] * b[i];
        }
        let scale = dot / v_norm_sq;
        b[k] -= scale * v0;
        for i in (k + 1)..m {
            b[i] -= scale * a[[i, k]];
        }
    }
    let mut r = Array2::zeros((p, p));
    for i in 0..p {
        for j in i..p {
            r[[i, j]] = a[[i, j]];
        }
    }
    Some((r, b))
}

/// What the model is fitted to
pub(super) struct ModelSpec<'a, F> {
    pub(super) points: &'a Array2<F>,
    pub(super) values: &'a Array1<F>,
    pub(super) cov_fn: CovarianceFunction,
    /// Shape parameter of the rational quadratic covariance
    pub(super) alpha: F,
    pub(super) basis: &'a TrendBasis<F>,
    pub(super) trend_prior: TrendPrior<F>,
}

/// A fitted universal-kriging model
#[derive(Debug, Clone)]
pub(super) struct Fit<F> {
    pub(super) metric: Metric<F>,
    pub(super) sigma_sq: F,
    /// `K = C(X, X) + nugget I`
    pub(super) cov_matrix: Array2<F>,
    /// Lower Cholesky factor of `K`
    pub(super) cholesky: Array2<F>,
    /// `L⁻¹ F` for the normalized trend matrix (empty for a fixed trend)
    whitened_trend: Array2<F>,
    /// `R` with `RᵀR = Fᵀ K⁻¹ F + prior precision` (empty for a fixed trend)
    r_factor: Array2<F>,
    /// Trend coefficients in the normalized basis (empty for a fixed trend)
    beta_normalized: Array1<F>,
    /// Trend coefficients of the monomials of the original coordinates
    pub(super) beta_raw: Array1<F>,
    /// `K⁻¹ (y − trend)`
    pub(super) weights: Array1<F>,
    pub(super) log_marginal_likelihood: F,
    /// Value of every trend coefficient when the trend is fixed
    fixed_trend: Option<F>,
}

impl<F: EnhancedKrigingFloat> ModelSpec<'_, F> {
    /// Covariance between two points for the given metric
    fn covariance(
        &self,
        metric: &Metric<F>,
        sigma_sq: F,
        a: &ArrayView1<F>,
        b: &ArrayView1<F>,
    ) -> F {
        sigma_sq * correlation(metric.distance(a, b), self.cov_fn, self.alpha)
    }

    /// Fit the model for the given covariance parameters
    pub(super) fn fit(
        &self,
        metric: Metric<F>,
        sigma_sq: F,
        nugget: F,
    ) -> InterpolateResult<Fit<F>> {
        let n = self.points.nrows();
        let p = self.basis.len();
        let half = F::one() / (F::one() + F::one());
        let ln_two_pi = F::from_f64((2.0 * std::f64::consts::PI).ln())
            .ok_or_else(|| InterpolateError::ComputationError("ln(2π) not representable".into()))?;
        let as_float = |count: usize| F::from_usize(count).unwrap_or_else(F::zero);

        let mut cov_matrix = Array2::zeros((n, n));
        for i in 0..n {
            cov_matrix[[i, i]] = sigma_sq + nugget;
            for j in 0..i {
                let c =
                    self.covariance(&metric, sigma_sq, &self.points.row(i), &self.points.row(j));
                cov_matrix[[i, j]] = c;
                cov_matrix[[j, i]] = c;
            }
        }
        let cholesky =
            cholesky_lower(&cov_matrix).ok_or_else(|| InterpolateError::NumericalInstability {
                message: "kriging covariance matrix is not positive definite to working \
                          precision (coincident or nearly coincident points): increase the \
                          nugget or decrease the length scales"
                    .to_string(),
            })?;
        check_conditioning(
            spd_condition_estimate(&cov_matrix, &cholesky),
            "kriging covariance matrix",
            "increase the nugget or decrease the length scales, or remove nearly coincident \
             points",
        )?;
        let log_det_half = cholesky
            .diag()
            .iter()
            .fold(F::zero(), |acc, &d| acc + d.ln());

        if let TrendPrior::Fixed(value) = self.trend_prior {
            let raw = self.basis.raw_matrix(self.points);
            let residual = Array1::from_shape_fn(n, |i| {
                self.values[i] - value * raw.row(i).iter().fold(F::zero(), |acc, &v| acc + v)
            });
            let whitened = solve_lower(&cholesky, &residual);
            let quadratic = whitened.iter().fold(F::zero(), |acc, &v| acc + v * v);
            let weights = solve_lower_transposed(&cholesky, &whitened);
            let log_marginal_likelihood =
                -half * quadratic - log_det_half - half * as_float(n) * ln_two_pi;
            return Ok(Fit {
                metric,
                sigma_sq,
                cov_matrix,
                cholesky,
                whitened_trend: Array2::zeros((0, 0)),
                r_factor: Array2::zeros((0, 0)),
                beta_normalized: Array1::zeros(0),
                beta_raw: Array1::from_elem(p, value),
                weights,
                log_marginal_likelihood,
                fixed_trend: Some(value),
            });
        }

        // W = L⁻¹ F (normalized basis) and z = L⁻¹ y
        let trend_matrix = self.basis.normalized_matrix(self.points);
        let mut whitened_trend = Array2::zeros((n, p));
        for j in 0..p {
            let column = solve_lower(&cholesky, &trend_matrix.column(j).to_owned());
            for i in 0..n {
                whitened_trend[[i, j]] = column[i];
            }
        }
        let whitened_values = solve_lower(&cholesky, self.values);

        let rank_deficient = || InterpolateError::NumericalInstability {
            message: "the trend functions are linearly dependent at the sample points (too few \
                      points for the trend, or points on a line / plane): use a simpler trend"
                .to_string(),
        };
        let to_raw = self.basis.to_raw_matrix()?;
        let (r_factor, rotated, prior_rows, log_prior_scale) = match self.trend_prior {
            TrendPrior::Normal { mean, std } => {
                // minimise |W b − z|² + |T b − mean|² / std²
                let mut stacked = Array2::zeros((n + p, p));
                let mut rhs = Array1::zeros(n + p);
                for i in 0..n {
                    rhs[i] = whitened_values[i];
                    for j in 0..p {
                        stacked[[i, j]] = whitened_trend[[i, j]];
                    }
                }
                for i in 0..p {
                    rhs[n + i] = mean / std;
                    for j in 0..p {
                        stacked[[n + i, j]] = to_raw[[i, j]] / std;
                    }
                }
                let (r, rotated) =
                    householder_least_squares(stacked, rhs).ok_or_else(rank_deficient)?;
                (r, rotated, p, as_float(p) * std.ln())
            }
            _ => {
                if n < p {
                    return Err(InterpolateError::invalid_input(format!(
                        "the trend has {p} functions but there are only {n} sample points"
                    )));
                }
                let (r, rotated) =
                    householder_least_squares(whitened_trend.clone(), whitened_values.clone())
                        .ok_or_else(rank_deficient)?;
                (r, rotated, 0, F::zero())
            }
        };
        let beta_normalized = solve_upper(
            &r_factor,
            &rotated.slice(scirs2_core::ndarray::s![..p]).to_owned(),
        );
        let residual_sq = rotated
            .iter()
            .skip(p)
            .fold(F::zero(), |acc, &v| acc + v * v);
        let log_det_r = r_factor
            .diag()
            .iter()
            .fold(F::zero(), |acc, &d| acc + d.abs().ln());
        // ½ ln|Fᵀ K⁻¹ F + Λ| in the basis of the original monomials
        let log_det_gram_half = log_det_r - self.basis.log_abs_det_to_raw();
        let degrees = if prior_rows == 0 { n - p } else { n };
        let log_marginal_likelihood = -half * residual_sq
            - log_det_half
            - log_det_gram_half
            - log_prior_scale
            - half * as_float(degrees) * ln_two_pi;

        let whitened_residual = Array1::from_shape_fn(n, |i| {
            let mut fitted = F::zero();
            for j in 0..p {
                fitted += whitened_trend[[i, j]] * beta_normalized[j];
            }
            whitened_values[i] - fitted
        });
        let weights = solve_lower_transposed(&cholesky, &whitened_residual);
        let beta_raw = Array1::from_shape_fn(p, |i| {
            let mut sum = F::zero();
            for j in 0..p {
                sum += to_raw[[i, j]] * beta_normalized[j];
            }
            sum
        });

        Ok(Fit {
            metric,
            sigma_sq,
            cov_matrix,
            cholesky,
            whitened_trend,
            r_factor,
            beta_normalized,
            beta_raw,
            weights,
            log_marginal_likelihood,
            fixed_trend: None,
        })
    }
}

/// The quantities of one query point that the mean, the variance and the
/// covariance with other query points are assembled from
pub(super) struct QueryTerms<F> {
    /// Predicted value of the noise-free field
    pub(super) mean: F,
    /// `L⁻¹ k*`
    whitened_cross: Array1<F>,
    /// `R⁻ᵀ (φ* − Fᵀ K⁻¹ k*)` (empty for a fixed trend)
    trend_term: Array1<F>,
}

impl<F: EnhancedKrigingFloat> Fit<F> {
    /// Prior covariance of the field between two points
    pub(super) fn prior_covariance(
        &self,
        spec: &ModelSpec<'_, F>,
        a: &ArrayView1<F>,
        b: &ArrayView1<F>,
    ) -> F {
        spec.covariance(&self.metric, self.sigma_sq, a, b)
    }

    /// Mean and the vectors the posterior covariance is built from
    pub(super) fn query(&self, spec: &ModelSpec<'_, F>, x: &ArrayView1<F>) -> QueryTerms<F> {
        let n = spec.points.nrows();
        let cross = Array1::from_shape_fn(n, |i| {
            spec.covariance(&self.metric, self.sigma_sq, x, &spec.points.row(i))
        });
        let mut mean = cross
            .iter()
            .zip(self.weights.iter())
            .fold(F::zero(), |acc, (&k, &w)| acc + k * w);
        let whitened_cross = solve_lower(&self.cholesky, &cross);

        let trend_term = match self.fixed_trend {
            Some(value) => {
                mean += value * spec.basis.raw(x).iter().fold(F::zero(), |acc, &v| acc + v);
                Array1::zeros(0)
            }
            None => {
                let phi = spec.basis.normalized(x);
                let p = phi.len();
                let mut u = Array1::zeros(p);
                for j in 0..p {
                    mean += phi[j] * self.beta_normalized[j];
                    let mut projected = F::zero();
                    for i in 0..n {
                        projected += self.whitened_trend[[i, j]] * whitened_cross[i];
                    }
                    u[j] = phi[j] - projected;
                }
                solve_upper_transposed(&self.r_factor, &u)
            }
        };
        QueryTerms {
            mean,
            whitened_cross,
            trend_term,
        }
    }

    /// Posterior covariance of the noise-free field between two query
    /// points, given their prior covariance
    pub(super) fn posterior_covariance(&self, prior: F, a: &QueryTerms<F>, b: &QueryTerms<F>) -> F {
        let explained = a
            .whitened_cross
            .iter()
            .zip(b.whitened_cross.iter())
            .fold(F::zero(), |acc, (&u, &v)| acc + u * v);
        let trend = a
            .trend_term
            .iter()
            .zip(b.trend_term.iter())
            .fold(F::zero(), |acc, (&u, &v)| acc + u * v);
        prior - explained + trend
    }
}
