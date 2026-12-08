//! Pieces shared by the approximate kriging methods: the covariance model,
//! small dense kernels on flat storage, the generalized-least-squares fit of
//! the trend in whitened coordinates and the exact (dense) model.
//!
//! Every method provides a *whitening* `Ω` of its covariance matrix `K̃`
//! (`ΩᵀΩ = K̃⁻¹`).  With `Ω` applied to the data and to the trend matrix the
//! universal-kriging equations become an ordinary least-squares problem,
//! solved by a Householder QR factorization, and every quadratic form of
//! `K̃⁻¹` becomes a sum of squares (no cancellation).

use crate::advanced::enhanced_kriging::model::{
    householder_least_squares, solve_upper, solve_upper_transposed,
};
use crate::advanced::enhanced_kriging::trend::TrendBasis;
use crate::advanced::enhanced_kriging::{EnhancedKrigingFloat, TrendFunction};
use crate::advanced::kriging::{
    cholesky_lower, condition_limit, correlation, spd_condition_estimate, CovarianceFunction,
};
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// The covariance model `σ² ρ(d)` with `d² = Σ ((a_k − b_k) / ℓ_k)²`
#[derive(Debug, Clone)]
pub(super) struct CovarianceModel<F> {
    /// Correlation function `ρ`
    pub(super) cov_fn: CovarianceFunction,
    /// Signal variance `σ²`
    pub(super) sigma_sq: F,
    /// Noise variance of the observations
    pub(super) nugget: F,
    /// Shape parameter of the rational quadratic correlation
    pub(super) alpha: F,
    /// `1 / ℓ_k` for every coordinate
    pub(super) inverse_scales: Vec<F>,
}

impl<F: EnhancedKrigingFloat> CovarianceModel<F> {
    /// Squared scaled distance between two points
    pub(super) fn distance_sq(&self, a: &[F], b: &[F]) -> F {
        let mut total = F::zero();
        for k in 0..self.inverse_scales.len() {
            let u = (a[k] - b[k]) * self.inverse_scales[k];
            total += u * u;
        }
        total
    }

    /// Covariance of the field at the scaled distance `d` (without nugget)
    pub(super) fn at_distance(&self, d: F) -> F {
        self.sigma_sq * correlation(d, self.cov_fn, self.alpha)
    }

    /// Covariance of the field between two points (without nugget)
    pub(super) fn between(&self, a: &[F], b: &[F]) -> F {
        self.at_distance(self.distance_sq(a, b).sqrt())
    }
}

/// Sample points in row-major flat storage
#[derive(Debug, Clone)]
pub(super) struct PointSet<F> {
    /// Number of coordinates
    pub(super) dim: usize,
    /// `n × dim` coordinates, one point after the other
    pub(super) coords: Vec<F>,
}

impl<F: EnhancedKrigingFloat> PointSet<F> {
    /// The points of an array, one per row
    pub(super) fn from_array(points: &Array2<F>) -> Self {
        Self {
            dim: points.ncols(),
            coords: points.iter().copied().collect(),
        }
    }

    /// Number of points
    pub(super) fn len(&self) -> usize {
        self.coords.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Coordinates of point `i`
    pub(super) fn point(&self, i: usize) -> &[F] {
        &self.coords[i * self.dim..(i + 1) * self.dim]
    }

    /// The listed points as an array, one per row
    pub(super) fn select(&self, indices: &[usize]) -> Array2<F> {
        let mut out = Array2::zeros((indices.len(), self.dim));
        for (row, &index) in indices.iter().enumerate() {
            for (k, &value) in self.point(index).iter().enumerate() {
                out[[row, k]] = value;
            }
        }
        out
    }
}

/// Prefix an error with where it happened, keeping a singular system
/// recognizable as [`InterpolateError::NumericalInstability`].
pub(super) fn with_context(error: InterpolateError, context: String) -> InterpolateError {
    match error {
        InterpolateError::NumericalInstability { message } => {
            InterpolateError::NumericalInstability {
                message: format!("{context}: {message}"),
            }
        }
        other => InterpolateError::ComputationError(format!("{context}: {other}")),
    }
}

/// `Σ a_i b_i`
pub(super) fn dot<F: EnhancedKrigingFloat>(a: &[F], b: &[F]) -> F {
    let mut total = F::zero();
    for i in 0..a.len().min(b.len()) {
        total += a[i] * b[i];
    }
    total
}

/// `y ← y − alpha x`
pub(super) fn subtract_scaled<F: EnhancedKrigingFloat>(y: &mut [F], alpha: F, x: &[F]) {
    for i in 0..y.len().min(x.len()) {
        y[i] -= alpha * x[i];
    }
}

/// A lower-triangular Cholesky factor in row-major flat storage
#[derive(Debug, Clone)]
pub(super) struct LowerFactor<F> {
    n: usize,
    /// `n × n`, row after row (the strict upper triangle is zero)
    data: Vec<F>,
}

impl<F: EnhancedKrigingFloat> LowerFactor<F> {
    /// Cholesky factor of a symmetric matrix; `None` when the matrix is
    /// numerically singular: not positive definite to working precision, or
    /// with an estimated 1-norm condition number above `1/ε` (pivots alone do
    /// not reveal that; see [`crate::advanced::kriging::condition_limit`])
    pub(super) fn cholesky(a: &Array2<F>) -> Option<Self> {
        let factor = cholesky_lower(a)?;
        let condition = spd_condition_estimate(a, &factor);
        if condition.is_nan() || condition > condition_limit::<F>() {
            return None;
        }
        Some(Self {
            n: factor.nrows(),
            data: factor.iter().copied().collect(),
        })
    }

    /// The factor of the empty matrix
    pub(super) fn empty() -> Self {
        Self {
            n: 0,
            data: Vec::new(),
        }
    }

    /// Row `i` of the factor up to and including the diagonal
    pub(super) fn row(&self, i: usize) -> &[F] {
        &self.data[i * self.n..i * self.n + i + 1]
    }

    /// Solves `L v = b` in place
    pub(super) fn forward(&self, x: &mut [F]) {
        for i in 0..self.n {
            let row = self.row(i);
            let sum = x[i] - dot(&row[..i], &x[..i]);
            x[i] = sum / row[i];
        }
    }
}

/// Householder QR factorization `A = Q R` of an `m × n` matrix given by its
/// columns: returns the `k = min(m, n)` orthonormal columns of `Q` and `R`
/// (`k × n`, row-major).  Columns that are zero after the previous
/// reflections give a zero row of `R` and an arbitrary orthonormal column.
pub(super) fn thin_qr<F: EnhancedKrigingFloat>(
    mut columns: Vec<Vec<F>>,
    m: usize,
) -> (Vec<Vec<F>>, Vec<F>) {
    let n = columns.len();
    let k = m.min(n);
    // reflector `j` is `I − v vᵀ / scale_j` with `v` stored in rows `j..m`
    let mut reflectors: Vec<Vec<F>> = Vec::with_capacity(k);
    let mut scales: Vec<F> = Vec::with_capacity(k);
    let mut r = vec![F::zero(); k * n];
    for j in 0..k {
        let (done, rest) = columns.split_at_mut(j + 1);
        let column = &mut done[j];
        let norm = dot(&column[j..], &column[j..]).sqrt();
        let mut v = vec![F::zero(); m - j];
        let mut scale = F::zero();
        if norm > F::zero() && norm.is_finite() {
            let alpha = if column[j] > F::zero() { -norm } else { norm };
            v.copy_from_slice(&column[j..]);
            v[0] -= alpha;
            // |v|² / 2 = norm² − alpha · x_j
            scale = norm * norm - alpha * column[j];
            r[j * n + j] = alpha;
            for other in rest.iter_mut() {
                let factor = dot(&v, &other[j..]) / scale;
                subtract_scaled(&mut other[j..], factor, &v);
            }
        }
        for (i, value) in column.iter().take(j).enumerate() {
            r[i * n + j] = *value;
        }
        reflectors.push(v);
        scales.push(scale);
    }
    for (j, column) in columns.iter().enumerate().skip(k) {
        for (i, value) in column.iter().take(k).enumerate() {
            r[i * n + j] = *value;
        }
    }
    // Q = H_0 H_1 ⋯ H_{k−1} applied to the first k columns of the identity
    let mut q: Vec<Vec<F>> = (0..k)
        .map(|j| {
            let mut e = vec![F::zero(); m];
            e[j] = F::one();
            e
        })
        .collect();
    for j in (0..k).rev() {
        if scales[j] > F::zero() {
            for column in q.iter_mut().skip(j) {
                let factor = dot(&reflectors[j], &column[j..]) / scales[j];
                subtract_scaled(&mut column[j..], factor, &reflectors[j]);
            }
        }
    }
    (q, r)
}

/// The trend of a model, estimated by generalized least squares in whitened
/// coordinates, with what a prediction needs.
///
/// For a whitening `Ω` (`ΩᵀΩ = K̃⁻¹`), `W = Ω F` and `z = Ω y`: `β` minimizes
/// `|W β − z|`, `R` is the triangular factor of `W` (`RᵀR = Fᵀ K̃⁻¹ F`).  A
/// query with whitened cross-covariance `c = Ω k̃*` has
///
/// * prediction `φ*ᵀ β + cᵀ (z − W β)`,
/// * variance `k̃** − |c|² + |R⁻ᵀ (φ* − Wᵀ c)|²`.
///
/// When the whitened cross-covariances of all queries lie in a subspace with
/// an orthonormal basis `B`, the rows stored are those of `Bᵀ W` and `Bᵀ (z
/// − W β)` and `c` is given in the coordinates of `B`.
#[derive(Debug, Clone)]
pub(super) struct TrendFit<F> {
    /// Number of trend functions
    p: usize,
    /// `R` with `RᵀR = Fᵀ K̃⁻¹ F`
    r_factor: Array2<F>,
    /// Trend coefficients of the monomials of the normalized coordinates
    beta: Vec<F>,
    /// `W` (or `Bᵀ W`), `m × p` row after row
    trend: Vec<F>,
    /// `z − W β` (or `Bᵀ (z − W β)`)
    residual: Vec<F>,
}

impl<F: EnhancedKrigingFloat> TrendFit<F> {
    /// Fit from the whitened trend matrix (`n × p`, row after row) and the
    /// whitened values.
    pub(super) fn new(whitened_trend: Vec<F>, whitened_values: Vec<F>) -> InterpolateResult<Self> {
        let n = whitened_values.len();
        let p = whitened_trend.len().checked_div(n).unwrap_or(0);
        if p == 0 || n < p {
            return Err(InterpolateError::invalid_input(format!(
                "the trend has {} functions but the model has only {n} sample points: use a \
                 simpler trend or more points (neighbours)",
                p.max(1)
            )));
        }
        let matrix = Array2::from_shape_vec((n, p), whitened_trend.clone())
            .map_err(|e| InterpolateError::ComputationError(format!("trend matrix: {e}")))?;
        let (r_factor, rotated) = householder_least_squares(
            matrix,
            Array1::from(whitened_values.clone()),
        )
        .ok_or_else(|| InterpolateError::NumericalInstability {
            message: "the trend functions are linearly dependent at the sample points of the \
                         model (too few points for the trend, or points on a line / plane): use \
                         a simpler trend or more points (neighbours)"
                .to_string(),
        })?;
        let beta: Vec<F> = solve_upper(
            &r_factor,
            &rotated.slice(scirs2_core::ndarray::s![..p]).to_owned(),
        )
        .iter()
        .copied()
        .collect();
        let residual = whitened_values
            .iter()
            .zip(whitened_trend.chunks_exact(p))
            .map(|(&value, row)| value - dot(row, &beta))
            .collect();
        Ok(Self {
            p,
            r_factor,
            beta,
            trend: whitened_trend,
            residual,
        })
    }

    /// The whitened residual `z − W β`
    pub(super) fn residual(&self) -> &[F] {
        &self.residual
    }

    /// The whitened trend matrix `W`, row after row
    pub(super) fn trend(&self) -> &[F] {
        &self.trend
    }

    /// Number of trend functions
    pub(super) fn functions(&self) -> usize {
        self.p
    }

    /// Trend coefficients of the monomials of the normalized coordinates
    pub(super) fn beta(&self) -> &[F] {
        &self.beta
    }

    /// Replaces the stored whitened trend and residual by their coordinates
    /// in an orthonormal basis of the subspace of the whitened
    /// cross-covariances.
    pub(super) fn with_projection(mut self, trend: Vec<F>, residual: Vec<F>) -> Self {
        self.trend = trend;
        self.residual = residual;
        self
    }

    /// Prediction and variance from the trend functions `phi` at the query,
    /// the terms `Σ c_i (z − W β)_i`, `|c|²` and `Wᵀ c` of its whitened
    /// cross-covariance and the prior variance.
    fn assemble(&self, phi: &[F], explained: F, energy: F, projected: &[F], prior: F) -> (F, F) {
        let mean = dot(phi, &self.beta) + explained;
        let u = Array1::from_shape_fn(self.p, |j| phi[j] - projected[j]);
        let t = solve_upper_transposed(&self.r_factor, &u);
        let trend_term = t.iter().fold(F::zero(), |acc, &v| acc + v * v);
        // The exact value is non-negative; rounding can leave a tiny
        // negative number at (or next to) a sample point.
        let variance = (prior - energy + trend_term).max(F::zero());
        (mean, variance)
    }

    /// Prediction and variance for the whitened cross-covariance `c`
    pub(super) fn predict(&self, c: &[F], phi: &[F], prior: F) -> (F, F) {
        let mut projected = vec![F::zero(); self.p];
        for (row, &ci) in self.trend.chunks_exact(self.p).zip(c.iter()) {
            for j in 0..self.p {
                projected[j] += row[j] * ci;
            }
        }
        self.assemble(phi, dot(c, &self.residual), dot(c, c), &projected, prior)
    }

    /// As [`TrendFit::predict`] for a whitened cross-covariance that is zero
    /// outside `support` (`c` is the full-length vector).
    pub(super) fn predict_sparse(&self, support: &[usize], c: &[F], phi: &[F], prior: F) -> (F, F) {
        let mut projected = vec![F::zero(); self.p];
        let mut explained = F::zero();
        let mut energy = F::zero();
        for &i in support {
            let ci = c[i];
            explained += ci * self.residual[i];
            energy += ci * ci;
            let row = &self.trend[i * self.p..(i + 1) * self.p];
            for j in 0..self.p {
                projected[j] += row[j] * ci;
            }
        }
        self.assemble(phi, explained, energy, &projected, prior)
    }
}

/// The trend basis of a model and its evaluation
#[derive(Debug, Clone)]
pub(super) struct Trend<F> {
    basis: TrendBasis<F>,
}

impl<F: EnhancedKrigingFloat> Trend<F> {
    /// Basis of `trend` in coordinates normalized to the bounding box of
    /// `points`
    pub(super) fn new(trend: TrendFunction, points: &Array2<F>) -> InterpolateResult<Self> {
        Ok(Self {
            basis: TrendBasis::new(trend, points)?,
        })
    }

    /// Number of trend functions
    pub(super) fn len(&self) -> usize {
        self.basis.len()
    }

    /// The trend functions (monomials of the normalized coordinates) at `x`
    pub(super) fn at(&self, x: &[F]) -> Vec<F> {
        self.basis.normalized(&ArrayView1::from(x))
    }

    /// Coefficients of the monomials of the original coordinates for the
    /// coefficients `beta` of the normalized ones
    pub(super) fn raw_coefficients(&self, beta: &[F]) -> InterpolateResult<Array1<F>> {
        let to_raw = self.basis.to_raw_matrix()?;
        Ok(Array1::from_iter(to_raw.rows().into_iter().map(|row| {
            row.iter()
                .zip(beta.iter())
                .fold(F::zero(), |acc, (&t, &b)| acc + t * b)
        })))
    }
}

/// Advice appended to every "not positive definite" error
pub(super) const NOT_POSITIVE_DEFINITE_ADVICE: &str =
    "increase the nugget or decrease the length scales";

/// The exact kriging model of a set of points: Cholesky factor of `K = C(X,
/// X) + nugget I` and the trend fit.  Fitting costs `O(m³)`, a prediction
/// `O(m²)`.
#[derive(Debug, Clone)]
pub(super) struct DenseModel<F> {
    points: PointSet<F>,
    factor: LowerFactor<F>,
    trend: Trend<F>,
    fit: TrendFit<F>,
}

impl<F: EnhancedKrigingFloat> DenseModel<F> {
    /// Fits the exact model to `points` (one per row) and `values`.
    pub(super) fn new(
        cov: &CovarianceModel<F>,
        trend_fn: TrendFunction,
        points: &Array2<F>,
        values: &[F],
    ) -> InterpolateResult<Self> {
        let set = PointSet::from_array(points);
        let m = set.len();
        let mut matrix = Array2::zeros((m, m));
        for i in 0..m {
            matrix[[i, i]] = cov.sigma_sq + cov.nugget;
            for j in 0..i {
                let c = cov.between(set.point(i), set.point(j));
                matrix[[i, j]] = c;
                matrix[[j, i]] = c;
            }
        }
        let factor = LowerFactor::cholesky(&matrix).ok_or_else(|| {
            InterpolateError::NumericalInstability {
                message: format!(
                    "the kriging covariance matrix of {m} points is not positive definite to \
                 working precision (coincident or nearly coincident points): \
                 {NOT_POSITIVE_DEFINITE_ADVICE}"
                ),
            }
        })?;
        let trend = Trend::new(trend_fn, points)?;
        let p = trend.len();
        let mut whitened_trend = vec![F::zero(); m * p];
        let mut column = vec![F::zero(); m];
        let rows: Vec<Vec<F>> = (0..m).map(|i| trend.at(set.point(i))).collect();
        for j in 0..p {
            for (entry, row) in column.iter_mut().zip(rows.iter()) {
                *entry = row[j];
            }
            factor.forward(&mut column);
            for (i, &value) in column.iter().enumerate() {
                whitened_trend[i * p + j] = value;
            }
        }
        let mut whitened_values = values.to_vec();
        factor.forward(&mut whitened_values);
        let fit = TrendFit::new(whitened_trend, whitened_values)?;
        Ok(Self {
            points: set,
            factor,
            trend,
            fit,
        })
    }

    /// Prediction and variance of the noise-free field at `query`
    pub(super) fn predict(&self, cov: &CovarianceModel<F>, query: &[F]) -> (F, F) {
        let m = self.points.len();
        let mut cross: Vec<F> = (0..m)
            .map(|i| cov.between(query, self.points.point(i)))
            .collect();
        self.factor.forward(&mut cross);
        self.fit
            .predict(&cross, &self.trend.at(query), cov.sigma_sq)
    }

    /// Trend coefficients of the monomials of the original coordinates
    pub(super) fn trend_coefficients(&self) -> InterpolateResult<Array1<F>> {
        self.trend.raw_coefficients(self.fit.beta())
    }
}
