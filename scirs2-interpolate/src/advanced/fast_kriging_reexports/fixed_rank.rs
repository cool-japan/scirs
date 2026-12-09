//! Fixed-rank kriging: the FITC (fully independent training conditional)
//! Gaussian-process approximation with inducing points taken from the
//! sample points.
//!
//! With the inducing points `X_I` (`r` of the `n` sample points), `K_II =
//! C(X_I, X_I)` and `Q(a, b) = C(a, X_I) K_II⁻¹ C(X_I, b)` the model is
//!
//! ```text
//! K̃   = Q(X, X) + diag(C(X, X) − Q(X, X)) + nugget I
//! k̃*  = Q(X, x*)          k̃** = σ²
//! ```
//!
//! a low-rank matrix plus a diagonal one.  At an inducing point `Q = C`, so
//! the diagonal part is the nugget there, and zero without a nugget: the
//! usual Woodbury formula, which inverts the diagonal part, does not apply.
//! The factorization used here never inverts it.  With the inducing points
//! ordered first and the other points `R` after them,
//!
//! ```text
//! K̃ = [ K_II + nugget I     K_IR          ]
//!     [ K_RI                U Uᵀ + D      ]      U = K_RI L⁻ᵀ, K_II = L Lᵀ,
//!                                                 D = diag(σ² − |u_j|²) + nugget I
//! ```
//!
//! and one block step of a Cholesky factorization on the inducing block
//! (`K_II + nugget I = L_ν L_νᵀ`, `X = K_RI L_ν⁻ᵀ`) leaves the Schur
//! complement
//!
//! ```text
//! D + U Uᵀ − X Xᵀ = D + Y Yᵀ,      Y = √nugget · U C⁻ᵀ,   C Cᵀ = nugget I + Lᵀ L
//! ```
//!
//! a positive diagonal matrix plus a matrix of rank at most `r` (`Y = 0`
//! without a nugget).  Its inverse is applied through the Woodbury identity
//! in square-root form: with the thin QR factorization `D^(−1/2) Y = Q R`
//! and the Cholesky factor `T` of the `r × r` matrix `I + R Rᵀ`,
//!
//! ```text
//! D + Y Yᵀ = D^(1/2) S Sᵀ D^(1/2),     S = I + Q (T − I) Qᵀ,   S⁻¹ = I + Q (T⁻¹ − I) Qᵀ
//! ```
//!
//! so `Ω b = [ L_ν⁻¹ b_I ;  S⁻¹ D^(−1/2) (b_R − X L_ν⁻¹ b_I) ]` whitens `K̃`
//! (`ΩᵀΩ = K̃⁻¹`) with triangular solves and orthogonal projections only —
//! no explicit inverse, no jitter.  `D_j > 0` for every sample point that is
//! not (numerically) a copy of an inducing point; such a copy is an error
//! when the nugget is zero, since `K̃` is then singular.
//!
//! The whitened cross-covariance of a query is `[ L_ν⁻¹ k_I* ;  Q T⁻¹ R w* ]`
//! with `w* = √nugget · C⁻¹ L⁻¹ k_I*`: it lives in an `r + rank(Q)`
//! dimensional subspace, so after the fit (`O(n r²)`) a prediction costs
//! `O(r²)`.
//!
//! Without a nugget the inducing points are observed without noise and the
//! second part vanishes: the prediction of the residual field is then
//! determined by the inducing points alone, and the other observations enter
//! through the estimate of the trend only.

use super::common::{
    dot, subtract_scaled, thin_qr, CovarianceModel, LowerFactor, PointSet, Trend, TrendFit,
    NOT_POSITIVE_DEFINITE_ADVICE,
};
use crate::advanced::enhanced_kriging::EnhancedKrigingFloat;
use crate::error::{InterpolateError, InterpolateResult};
use scirs2_core::ndarray::{Array1, Array2};

/// Farthest-point sampling of `count` sample points in the metric of the
/// covariance.
///
/// The first point is the sample point nearest to the arithmetic mean of
/// the sample points; every further one is the sample point farthest from
/// the points selected so far.  Equal distances are resolved by the smaller
/// index.  `O(n · count)`.
pub(super) fn farthest_points<F: EnhancedKrigingFloat>(
    cov: &CovarianceModel<F>,
    points: &PointSet<F>,
    count: usize,
) -> InterpolateResult<Vec<usize>> {
    let n = points.len();
    let n_as_float = F::from_usize(n).ok_or_else(|| {
        InterpolateError::ComputationError("number of points is not representable".to_string())
    })?;
    let mut centre = vec![F::zero(); points.dim];
    for i in 0..n {
        let point = points.point(i);
        for k in 0..points.dim {
            centre[k] += point[k] / n_as_float;
        }
    }
    let mut first = 0;
    let mut smallest = F::infinity();
    for i in 0..n {
        let d = cov.distance_sq(points.point(i), &centre);
        if d < smallest {
            smallest = d;
            first = i;
        }
    }
    let mut chosen = Vec::with_capacity(count);
    chosen.push(first);
    let mut nearest: Vec<F> = (0..n)
        .map(|i| cov.distance_sq(points.point(i), points.point(first)))
        .collect();
    while chosen.len() < count {
        let mut next = 0;
        let mut farthest = F::neg_infinity();
        for (i, &d) in nearest.iter().enumerate() {
            if d > farthest {
                farthest = d;
                next = i;
            }
        }
        if farthest <= F::zero() {
            return Err(InterpolateError::invalid_input(format!(
                "{count} inducing points were requested but there are only {} distinct sample \
                 points: use a smaller rank",
                chosen.len()
            )));
        }
        chosen.push(next);
        for (i, d) in nearest.iter_mut().enumerate() {
            let candidate = cov.distance_sq(points.point(i), points.point(next));
            if candidate < *d {
                *d = candidate;
            }
        }
    }
    Ok(chosen)
}

/// What the prediction needs of the rank-`r` part of the Schur complement
/// (present when there are sample points besides the inducing ones and the
/// nugget is positive)
#[derive(Debug, Clone)]
struct Correction<F> {
    /// `L` with `K_II = L Lᵀ`
    factor: LowerFactor<F>,
    /// `C` with `C Cᵀ = nugget I + Lᵀ L`
    capacitance: LowerFactor<F>,
    /// `√nugget`
    sqrt_nugget: F,
    /// `R` of `D^(−1/2) Y = Q R`, one row of length `r` after the other
    r_factor: Vec<F>,
    /// `T` with `T Tᵀ = I + R Rᵀ`
    middle: LowerFactor<F>,
}

/// The fitted FITC model
#[derive(Debug, Clone)]
pub(super) struct FixedRankModel<F> {
    /// Indices of the inducing points among the sample points
    inducing: Vec<usize>,
    /// Their coordinates
    inducing_points: PointSet<F>,
    /// `L_ν` with `K_II + nugget I = L_ν L_νᵀ`
    factor_nugget: LowerFactor<F>,
    correction: Option<Correction<F>>,
    trend: Trend<F>,
    /// Trend fit, projected on the subspace of the whitened
    /// cross-covariances
    fit: TrendFit<F>,
}

fn not_positive_definite(what: &str, advice: &str) -> InterpolateError {
    InterpolateError::NumericalInstability {
        message: format!(
            "fixed-rank kriging: {what} is not positive definite to working precision: {advice}"
        ),
    }
}

impl<F: EnhancedKrigingFloat> FixedRankModel<F> {
    /// Fits the FITC model with the given inducing points (distinct indices
    /// of sample points).  `O(n r²)`.
    pub(super) fn new(
        cov: &CovarianceModel<F>,
        trend: Trend<F>,
        points: &PointSet<F>,
        values: &[F],
        inducing: Vec<usize>,
    ) -> InterpolateResult<Self> {
        let n = points.len();
        let r = inducing.len();
        let mut is_inducing = vec![false; n];
        for &i in &inducing {
            is_inducing[i] = true;
        }
        let rest: Vec<usize> = (0..n).filter(|&i| !is_inducing[i]).collect();
        let q = rest.len();
        let inducing_points = PointSet {
            dim: points.dim,
            coords: inducing
                .iter()
                .flat_map(|&i| points.point(i).iter().copied())
                .collect(),
        };

        let mut k_ii = Array2::zeros((r, r));
        for a in 0..r {
            k_ii[[a, a]] = cov.sigma_sq;
            for b in 0..a {
                let c = cov.between(inducing_points.point(a), inducing_points.point(b));
                k_ii[[a, b]] = c;
                k_ii[[b, a]] = c;
            }
        }
        let mut with_nugget = k_ii.clone();
        for a in 0..r {
            with_nugget[[a, a]] += cov.nugget;
        }
        let factor_nugget = LowerFactor::cholesky(&with_nugget).ok_or_else(|| {
            not_positive_definite(
                "the covariance matrix of the inducing points",
                NOT_POSITIVE_DEFINITE_ADVICE,
            )
        })?;

        // rows of X = K_RI L_ν⁻ᵀ, 1 / √D_j and the pieces of the correction
        let mut x_rows = vec![F::zero(); q * r];
        let mut inverse_sqrt_d = vec![F::zero(); q];
        let mut q_columns: Vec<Vec<F>> = Vec::new();
        let mut correction = None;
        if q > 0 {
            let inducing_advice = "choose other or fewer inducing points, or decrease the length \
                                   scales (the nugget does not enter this matrix)";
            let factor = LowerFactor::cholesky(&k_ii).ok_or_else(|| {
                not_positive_definite(
                    "the noise-free covariance matrix of the inducing points (coincident or \
                     nearly coincident inducing points)",
                    inducing_advice,
                )
            })?;
            let with_correction = cov.nugget > F::zero();
            let sqrt_nugget = cov.nugget.sqrt();
            let capacitance = if with_correction {
                // nugget I + Lᵀ L
                let mut gram = Array2::zeros((r, r));
                for i in 0..r {
                    let row = factor.row(i);
                    for a in 0..=i {
                        for b in 0..=a {
                            gram[[a, b]] += row[a] * row[b];
                        }
                    }
                }
                for a in 0..r {
                    gram[[a, a]] += cov.nugget;
                    for b in 0..a {
                        gram[[b, a]] = gram[[a, b]];
                    }
                }
                Some(LowerFactor::cholesky(&gram).ok_or_else(|| {
                    not_positive_definite(
                        "the covariance matrix of the inducing points",
                        inducing_advice,
                    )
                })?)
            } else {
                None
            };
            let mut scaled_columns = if with_correction {
                vec![vec![F::zero(); q]; r]
            } else {
                Vec::new()
            };
            // a residual variance below this bound is rounding noise
            let noise = cov.sigma_sq
                * F::epsilon()
                * F::from_usize(r + 2).ok_or_else(|| {
                    InterpolateError::ComputationError("rank is not representable".to_string())
                })?;
            for (row, &j) in rest.iter().enumerate() {
                let mut u: Vec<F> = (0..r)
                    .map(|a| cov.between(points.point(j), inducing_points.point(a)))
                    .collect();
                let x = &mut x_rows[row * r..(row + 1) * r];
                x.copy_from_slice(&u);
                factor_nugget.forward(x);
                factor.forward(&mut u);
                let mut residual_variance = cov.sigma_sq - dot(&u, &u);
                if residual_variance.is_nan() || residual_variance <= noise {
                    if !with_correction {
                        return Err(InterpolateError::NumericalInstability {
                            message: format!(
                                "fixed-rank kriging: sample point {j} coincides with an inducing \
                             point (or is determined by the inducing points to working \
                             precision) and the nugget is zero, so the fixed-rank covariance \
                             matrix is singular: use a positive nugget, or inducing points \
                             that are farther apart relative to the length scales"
                            ),
                        });
                    }
                    residual_variance = residual_variance.max(F::zero());
                }
                let scale = F::one() / (residual_variance + cov.nugget).sqrt();
                inverse_sqrt_d[row] = scale;
                if let Some(capacitance) = &capacitance {
                    capacitance.forward(&mut u);
                    for a in 0..r {
                        scaled_columns[a][row] = sqrt_nugget * u[a] * scale;
                    }
                }
            }
            if let Some(capacitance) = capacitance {
                let (q_factor, r_factor) = thin_qr(scaled_columns, q);
                let k = q_factor.len();
                let mut middle = Array2::zeros((k, k));
                for a in 0..k {
                    for b in 0..=a {
                        let value =
                            dot(&r_factor[a * r..(a + 1) * r], &r_factor[b * r..(b + 1) * r]);
                        middle[[a, b]] = value;
                        middle[[b, a]] = value;
                    }
                    middle[[a, a]] += F::one();
                }
                let middle = LowerFactor::cholesky(&middle).ok_or_else(|| {
                    not_positive_definite(
                        "the capacitance matrix of the low-rank part",
                        NOT_POSITIVE_DEFINITE_ADVICE,
                    )
                })?;
                q_columns = q_factor;
                correction = Some(Correction {
                    factor,
                    capacitance,
                    sqrt_nugget,
                    r_factor,
                    middle,
                });
            }
        }

        // Ω b for b in sample order; the result is ordered [inducing; rest]
        let whiten = |b: &[F]| -> Vec<F> {
            let mut head: Vec<F> = inducing.iter().map(|&i| b[i]).collect();
            factor_nugget.forward(&mut head);
            let mut tail: Vec<F> = rest
                .iter()
                .enumerate()
                .map(|(row, &j)| {
                    (b[j] - dot(&x_rows[row * r..(row + 1) * r], &head)) * inverse_sqrt_d[row]
                })
                .collect();
            if let Some(correction) = &correction {
                let coefficients: Vec<F> = q_columns.iter().map(|c| dot(c, &tail)).collect();
                let mut solved = coefficients.clone();
                correction.middle.forward(&mut solved);
                for (t, column) in q_columns.iter().enumerate() {
                    subtract_scaled(&mut tail, coefficients[t] - solved[t], column);
                }
            }
            head.extend(tail);
            head
        };

        let p = trend.len();
        let rows: Vec<Vec<F>> = (0..n).map(|i| trend.at(points.point(i))).collect();
        let mut whitened_trend = vec![F::zero(); n * p];
        for j in 0..p {
            let column: Vec<F> = rows.iter().map(|row| row[j]).collect();
            for (i, value) in whiten(&column).into_iter().enumerate() {
                whitened_trend[i * p + j] = value;
            }
        }
        let fit = TrendFit::new(whitened_trend, whiten(values))?;

        // coordinates in the basis [e_1 … e_r, Q] of the subspace that the
        // whitened cross-covariances live in
        let m = r + q_columns.len();
        let project = |v: &[F]| -> Vec<F> {
            let mut out = v[..r].to_vec();
            out.extend(q_columns.iter().map(|c| dot(c, &v[r..])));
            out
        };
        let residual = project(fit.residual());
        let mut projected_trend = vec![F::zero(); m * p];
        for j in 0..p {
            let column: Vec<F> = fit.trend().chunks_exact(p).map(|row| row[j]).collect();
            for (i, value) in project(&column).into_iter().enumerate() {
                projected_trend[i * p + j] = value;
            }
        }
        let fit = fit.with_projection(projected_trend, residual);

        Ok(Self {
            inducing,
            inducing_points,
            factor_nugget,
            correction,
            trend,
            fit,
        })
    }

    /// Indices of the inducing points among the sample points
    pub(super) fn inducing(&self) -> &[usize] {
        &self.inducing
    }

    /// Prediction and variance of the noise-free field at `query` (`O(r²)`)
    pub(super) fn predict(&self, cov: &CovarianceModel<F>, query: &[F]) -> (F, F) {
        let r = self.inducing.len();
        let cross: Vec<F> = (0..r)
            .map(|a| cov.between(query, self.inducing_points.point(a)))
            .collect();
        let mut whitened = cross.clone();
        self.factor_nugget.forward(&mut whitened);
        if let Some(correction) = &self.correction {
            let mut w = cross;
            correction.factor.forward(&mut w);
            correction.capacitance.forward(&mut w);
            let mut tail: Vec<F> = correction
                .r_factor
                .chunks_exact(r)
                .map(|row| correction.sqrt_nugget * dot(row, &w))
                .collect();
            correction.middle.forward(&mut tail);
            whitened.extend(tail);
        }
        self.fit
            .predict(&whitened, &self.trend.at(query), cov.sigma_sq)
    }

    /// Trend coefficients of the monomials of the original coordinates
    pub(super) fn trend_coefficients(&self) -> InterpolateResult<Array1<F>> {
        self.trend.raw_coefficients(self.fit.beta())
    }
}
