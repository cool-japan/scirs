//! Kriging / Gaussian Process Interpolation
//!
//! This module provides **ordinary kriging** (OK) with pluggable variogram
//! models.  Kriging is a best linear unbiased estimator (BLUE) for spatial
//! data; it not only predicts values at unsampled locations but also delivers
//! an associated prediction variance.
//!
//! ## Variogram models
//!
//! | Type | Description |
//! |------|-------------|
//! | `SphericalVariogram`    | Linear near origin, plateau at `range` |
//! | `ExponentialVariogram`  | Exponential approach to sill |
//! | `GaussianVariogram`     | Smooth Gaussian approach to sill |
//! | `PowerVariogram`        | Unbounded power-law (fractal) model |
//!
//! ## Conventions
//!
//! The nugget is treated the way classical geostatistics does: as micro-scale
//! variability of the process itself (`γ(0) = 0`, `γ(0⁺) = nugget`).
//! Consequently
//!
//! * the predictor honours the data: at a sample location it returns the
//!   observed value with variance 0, also when the nugget is positive (the
//!   prediction surface is discontinuous there);
//! * the variance returned elsewhere is that of the process value at the
//!   new location, nugget included.
//!
//! [`crate::advanced::kriging::KrigingInterpolator`] uses the other common
//! convention — the nugget as measurement noise, a predictor that smooths
//! through the data, and the variance of the noise-free field.  Away from
//! the sample locations the two predictions coincide and the variances
//! differ by exactly the nugget.
//!
//! ## Usage
//!
//! ```
//! use scirs2_interpolate::kriging::{OrdinaryKriging, SphericalVariogram};
//!
//! let points = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
//! let values = vec![0.0, 1.0, 0.5, 0.8];
//! let vgm = SphericalVariogram { nugget: 0.0, sill: 1.0, range: 5.0 };
//! let ok = OrdinaryKriging::fit(points, values, Box::new(vgm)).expect("valid model");
//!
//! // the data are reproduced, with no uncertainty
//! let (estimate, variance) = ok.predict(&[1.0]).expect("prediction");
//! assert!((estimate - 1.0).abs() < 1e-12 && variance < 1e-12);
//! // between two samples the estimate lies between them, with some uncertainty
//! let (estimate, variance) = ok.predict(&[1.5]).expect("prediction");
//! assert!(estimate > 0.5 && estimate < 1.0 && variance > 0.0);
//! ```
//!
//! ## References
//!
//! - Cressie, N. (1993). *Statistics for Spatial Data* (revised ed.). Wiley.
//! - Journel, A. G. & Huijbregts, C. J. (1978). *Mining Geostatistics*.
//!   Academic Press.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::norm_estimate::{one_norm_condition, smallest_pivot_index};

// ---------------------------------------------------------------------------
// Variogram trait and concrete models
// ---------------------------------------------------------------------------

/// Isotropic variogram model γ(h): characterises spatial variance as a
/// function of separation distance `h ≥ 0`.
pub trait Variogram: Send + Sync {
    /// Semi-variance at lag `h`.
    fn gamma(&self, h: f64) -> f64;

    /// Whether the variogram is bounded (has a finite sill).
    ///
    /// Bounded models (spherical, exponential, Gaussian) approach a finite
    /// sill and can use the covariance formulation `C = c0 − γ`.
    /// Unbounded models (power/fractal) require the direct γ-formulation.
    fn is_bounded(&self) -> bool {
        true
    }

    /// Total sill of a bounded variogram: the limit of `γ(h)` for large `h`,
    /// which is the variance of the process.  The default evaluates
    /// `γ(1e12)`; the models of this module return it exactly.
    fn sill(&self) -> f64 {
        self.gamma(1e12)
    }

    /// Clone into a boxed trait object.
    fn clone_box(&self) -> Box<dyn Variogram>;
}

/// Spherical variogram.
///
/// γ(h) = nugget + sill · \[3h/(2r) − h³/(2r³)\]  for h ≤ r  
/// γ(h) = nugget + sill                              for h > r
#[derive(Debug, Clone, Copy)]
pub struct SphericalVariogram {
    /// Micro-scale variance (discontinuity at origin).
    pub nugget: f64,
    /// Sill: variance at large distances.
    pub sill: f64,
    /// Range: distance at which the sill is (practically) reached.
    pub range: f64,
}

impl Variogram for SphericalVariogram {
    fn gamma(&self, h: f64) -> f64 {
        if h <= 0.0 {
            return 0.0;
        }
        if h >= self.range {
            return self.nugget + self.sill;
        }
        let u = h / self.range;
        self.nugget + self.sill * (1.5 * u - 0.5 * u * u * u)
    }

    fn sill(&self) -> f64 {
        self.nugget + self.sill
    }

    fn clone_box(&self) -> Box<dyn Variogram> {
        Box::new(*self)
    }
}

/// Exponential variogram.
///
/// γ(h) = nugget + sill · (1 − exp(−3h/r))
#[derive(Debug, Clone, Copy)]
pub struct ExponentialVariogram {
    pub nugget: f64,
    pub sill: f64,
    pub range: f64,
}

impl Variogram for ExponentialVariogram {
    fn gamma(&self, h: f64) -> f64 {
        if h <= 0.0 {
            return 0.0;
        }
        self.nugget + self.sill * (1.0 - (-3.0 * h / self.range).exp())
    }

    fn sill(&self) -> f64 {
        self.nugget + self.sill
    }

    fn clone_box(&self) -> Box<dyn Variogram> {
        Box::new(*self)
    }
}

/// Gaussian variogram.
///
/// γ(h) = nugget + sill · (1 − exp(−3h²/r²))
#[derive(Debug, Clone, Copy)]
pub struct GaussianVariogram {
    pub nugget: f64,
    pub sill: f64,
    pub range: f64,
}

impl Variogram for GaussianVariogram {
    fn gamma(&self, h: f64) -> f64 {
        if h <= 0.0 {
            return 0.0;
        }
        let u = h / self.range;
        self.nugget + self.sill * (1.0 - (-3.0 * u * u).exp())
    }

    fn sill(&self) -> f64 {
        self.nugget + self.sill
    }

    fn clone_box(&self) -> Box<dyn Variogram> {
        Box::new(*self)
    }
}

/// Power (fractal) variogram — unbounded.
///
/// γ(h) = nugget + slope · h^power  (power ∈ (0, 2))
#[derive(Debug, Clone, Copy)]
pub struct PowerVariogram {
    pub nugget: f64,
    pub slope: f64,
    pub power: f64,
}

impl Variogram for PowerVariogram {
    fn gamma(&self, h: f64) -> f64 {
        if h <= 0.0 {
            return 0.0;
        }
        self.nugget + self.slope * h.powf(self.power)
    }

    fn is_bounded(&self) -> bool {
        false
    }

    fn clone_box(&self) -> Box<dyn Variogram> {
        Box::new(*self)
    }
}

// ---------------------------------------------------------------------------
// LU factorisation (in-place Doolittle decomposition)
// ---------------------------------------------------------------------------

/// Doolittle LU factorisation with partial pivoting.
///
/// Returns (L·U matrix packed together, pivot indices).
fn lu_factor(mut a: Vec<f64>, n: usize) -> InterpolateResult<(Vec<f64>, Vec<usize>)> {
    let mut piv: Vec<usize> = (0..n).collect();
    // a pivot is zero when it is at rounding level relative to the matrix
    let largest = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let threshold = largest * f64::EPSILON * n as f64;
    for k in 0..n {
        // Find pivot
        let mut max_val = a[k * n + k].abs();
        let mut max_row = k;
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_val.is_nan() || max_val <= threshold {
            return Err(InterpolateError::NumericalInstability {
                message: "Singular kriging matrix; add nugget > 0 or check data".into(),
            });
        }
        // Swap rows k and max_row
        if max_row != k {
            piv.swap(k, max_row);
            for j in 0..n {
                a.swap(k * n + j, max_row * n + j);
            }
        }
        // Elimination
        for i in (k + 1)..n {
            a[i * n + k] /= a[k * n + k];
            for j in (k + 1)..n {
                let tmp = a[i * n + k] * a[k * n + j];
                a[i * n + j] -= tmp;
            }
        }
    }
    Ok((a, piv))
}

/// Solve LU·x = b (in-place substitution).
fn lu_solve(lu: &[f64], piv: &[usize], b: &[f64], n: usize) -> Vec<f64> {
    // Apply row permutation
    let mut x: Vec<f64> = (0..n).map(|i| b[piv[i]]).collect();
    // Forward substitution (L·y = b)
    for i in 0..n {
        for j in 0..i {
            x[i] -= lu[i * n + j] * x[j];
        }
    }
    // Backward substitution (U·x = y)
    for i in (0..n).rev() {
        for j in (i + 1)..n {
            x[i] -= lu[i * n + j] * x[j];
        }
        x[i] /= lu[i * n + i];
    }
    x
}

/// The 1-norm condition number `|A|₁ |A⁻¹|₁` of the SYMMETRIC matrix whose
/// 1-norm and LU factorization are given (`A⁻ᵀ = A⁻¹`, so one kind of solve
/// serves both steps of Hager's iteration), by the crate's shared routine:
/// every column of the inverse up to 128 unknowns (the exact value), above
/// that a lower bound from Hager's iteration started at four vectors
/// (`numerical_stability_modules::norm_estimate`); formed for the matrix
/// scaled by a power of two, so the scale of the data has no influence.
fn one_norm_condition_of(one_norm: f64, lu: &[f64], piv: &[usize], n: usize) -> f64 {
    let seed = smallest_pivot_index((0..n).map(|k| lu[k * n + k]));
    let solve = |x: &[f64]| Ok(lu_solve(lu, piv, x, n));
    one_norm_condition(n, one_norm, solve, solve, seed.as_slice())
        // the solves cannot fail; NaN is refused by the caller like a singular system
        .unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// Ordinary Kriging
// ---------------------------------------------------------------------------

/// Ordinary Kriging interpolant.
///
/// The kriging system of size (n+1)×(n+1) is:
///
/// ```text
/// [ C   1 ] [ w  ]   [ c₀ ]
/// [ 1ᵀ  0 ] [ μ  ] = [ 1  ]
/// ```
///
/// where `C[i,j] = cov(i,j) = (nugget+sill) - γ(||xᵢ−xⱼ||)` and
/// `c₀[i] = (nugget+sill) - γ(||x−xᵢ||)` for the prediction point `x`.
/// The nugget + sill value is the *a priori* variance (covariance at h=0⁺).
pub struct OrdinaryKriging {
    /// Data locations.
    pub points: Vec<Vec<f64>>,
    /// Observed values.
    pub values: Vec<f64>,
    /// Variogram model.
    variogram: Box<dyn Variogram>,
    /// LU factorisation of the kriging matrix (packed, row-major, size (n+1)²).
    lu_mat: Vec<f64>,
    /// Pivot vector for LU.
    lu_piv: Vec<usize>,
    /// Sill + nugget = C(0) — used when computing prediction variance.
    c0: f64,
    /// Number of data points.
    n: usize,
    /// Whether the variogram is bounded (covariance formulation) or not (γ formulation).
    bounded: bool,
    /// Largest entry of the covariance (or variogram) block; the system is
    /// solved for the block divided by it, so that the result does not depend
    /// on the unit of the values.
    scale: f64,
}

impl Clone for OrdinaryKriging {
    fn clone(&self) -> Self {
        Self {
            points: self.points.clone(),
            values: self.values.clone(),
            variogram: self.variogram.clone_box(),
            lu_mat: self.lu_mat.clone(),
            lu_piv: self.lu_piv.clone(),
            c0: self.c0,
            n: self.n,
            bounded: self.bounded,
            scale: self.scale,
        }
    }
}

impl std::fmt::Debug for OrdinaryKriging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrdinaryKriging")
            .field("n", &self.n)
            .finish()
    }
}

impl OrdinaryKriging {
    /// Fit the ordinary kriging interpolant to scattered data.
    ///
    /// # Arguments
    ///
    /// * `points`    – Data sites (n × d).
    /// * `values`    – Observed values at each site.
    /// * `variogram` – Variogram model implementing [`Variogram`].
    ///
    /// # Errors
    ///
    /// Returns [`InterpolateError::NumericalInstability`] if the kriging matrix
    /// is numerically singular: a pivot at rounding level (coincident points),
    /// or an estimated 1-norm condition number above `1/ε` (a range that is
    /// long compared with the spacing of the points — the Gaussian variogram
    /// reaches that soonest).  A shorter range or a positive nugget (which
    /// enters the diagonal of the covariance matrix) improves the conditioning.
    pub fn fit(
        points: Vec<Vec<f64>>,
        values: Vec<f64>,
        variogram: Box<dyn Variogram>,
    ) -> InterpolateResult<OrdinaryKriging> {
        let n = points.len();
        if n == 0 {
            return Err(InterpolateError::InvalidInput {
                message: "no data points".into(),
            });
        }
        if values.len() != n {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("{}", n),
                actual: format!("{}", values.len()),
                object: "values".into(),
            });
        }

        let dim = points[0].len();
        if dim == 0 || points.iter().any(|p| p.len() != dim) {
            return Err(InterpolateError::InvalidInput {
                message: "every data point needs the same, non-zero number of coordinates".into(),
            });
        }
        if points.iter().flatten().any(|v| !v.is_finite()) || values.iter().any(|v| !v.is_finite())
        {
            return Err(InterpolateError::InvalidInput {
                message: "points and values must be finite".into(),
            });
        }

        let bounded = variogram.is_bounded();

        // For bounded variograms: covariance formulation C[i,j] = c0 − γ(h)
        // For unbounded variograms: direct γ-formulation   Γ[i,j] = γ(h)
        let c0 = if bounded {
            variogram.sill()
        } else {
            0.0 // not used in γ-formulation
        };

        // Build (n+1)×(n+1) kriging matrix
        let m = n + 1;
        let mut mat = vec![0.0_f64; m * m];
        for i in 0..n {
            for j in 0..n {
                let h = euclidean_dist(&points[i], &points[j]);
                let gamma = variogram.gamma(h);
                mat[i * m + j] = if bounded { c0 - gamma } else { gamma };
            }
            // Lagrange multiplier row/col
            mat[i * m + n] = 1.0;
            mat[n * m + i] = 1.0;
        }
        // Bottom-right: 0
        mat[n * m + n] = 0.0;

        // Equilibrate: the block of covariances can be many orders of
        // magnitude away from the ones of the constraint row and column.
        let mut scale = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                scale = scale.max(mat[i * m + j].abs());
            }
        }
        if scale.is_nan() || scale <= 0.0 || scale.is_infinite() {
            return Err(InterpolateError::ComputationError(
                "the variogram gives no finite, non-zero covariance between the data points".into(),
            ));
        }
        for i in 0..n {
            for j in 0..n {
                mat[i * m + j] /= scale;
            }
        }

        // |A|₁ of the equilibrated matrix (symmetric: columns = rows)
        let one_norm = (0..m)
            .map(|j| (0..m).map(|i| mat[i * m + j].abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);

        let (lu_mat, lu_piv) = lu_factor(mat, m)?;

        // Pivots of ordinary size do not rule out a matrix that is singular to
        // working precision; the condition estimate decides (`rcond < ε`).
        let condition = one_norm_condition_of(one_norm, &lu_mat, &lu_piv, m);
        if condition.is_nan() || condition > 1.0 / f64::EPSILON {
            return Err(InterpolateError::NumericalInstability {
                message: format!(
                    "kriging matrix is numerically singular: its estimated condition number \
                     {condition:.3e} exceeds 1/ε = {:.3e}, so no digit of the weights is \
                     determined; use a shorter range or a positive nugget, or remove nearly \
                     coincident points",
                    1.0 / f64::EPSILON
                ),
            });
        }

        Ok(OrdinaryKriging {
            points,
            values,
            variogram,
            lu_mat,
            lu_piv,
            c0,
            n,
            bounded,
            scale,
        })
    }

    /// Predict at a new point `x`.
    ///
    /// Returns `(estimate, variance)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension of `x` does not match the training data.
    pub fn predict(&self, x: &[f64]) -> InterpolateResult<(f64, f64)> {
        if !self.points.is_empty() && x.len() != self.points[0].len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected dim {}, got {}",
                self.points[0].len(),
                x.len()
            )));
        }

        let m = self.n + 1;
        let mut rhs = vec![0.0_f64; m];
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for i in 0..self.n {
            let h = euclidean_dist(x, &self.points[i]);
            let gamma = self.variogram.gamma(h);
            rhs[i] = (if self.bounded { self.c0 - gamma } else { gamma }) / self.scale;
        }
        rhs[self.n] = 1.0;

        // Solve kriging system
        let sol = lu_solve(&self.lu_mat, &self.lu_piv, &rhs, m);

        // Estimate: Σ wᵢ · zᵢ
        let estimate: f64 = (0..self.n).map(|i| sol[i] * self.values[i]).sum();

        // Kriging variance
        let rhs_dot_w: f64 = (0..self.n).map(|i| rhs[i] * sol[i]).sum();
        // the system was solved for the block divided by `scale`
        let variance = if self.bounded {
            // σ² = c0 − cᵀw − μ
            (self.c0 - self.scale * (rhs_dot_w + sol[self.n])).max(0.0)
        } else {
            // γ-formulation: σ² = γᵀw + μ
            (self.scale * (rhs_dot_w + sol[self.n])).max(0.0)
        };

        Ok((estimate, variance))
    }

    /// The inverse `B` of the (scaled) kriging matrix, row-major `(n+1)²`,
    /// and `a = B [z; 0]`.
    fn inverse_system(&self) -> (Vec<f64>, Vec<f64>) {
        let m = self.n + 1;
        let mut inverse = vec![0.0_f64; m * m];
        let mut unit = vec![0.0_f64; m];
        for j in 0..m {
            unit[j] = 1.0;
            let column = lu_solve(&self.lu_mat, &self.lu_piv, &unit, m);
            unit[j] = 0.0;
            for i in 0..m {
                inverse[i * m + j] = column[i];
            }
        }
        let mut rhs = self.values.clone();
        rhs.push(0.0);
        let weights = lu_solve(&self.lu_mat, &self.lu_piv, &rhs, m);
        (inverse, weights)
    }

    /// Leave-one-out cross-validation.
    ///
    /// For every data point: the prediction and the kriging variance that
    /// the model gives at that location when it is fitted to the other
    /// points (with the same variogram).  They come from one factorization:
    /// with `B` the inverse of the kriging matrix and `a = B [z; 0]`, the
    /// leave-one-out residual of point `i` is `a_i / B_ii` and its kriging
    /// variance `1 / B_ii` (Dubrule, 1983).
    ///
    /// Returns one `(prediction, variance)` pair per data point.
    ///
    /// # Errors
    ///
    /// Fewer than two data points.
    pub fn leave_one_out(&self) -> InterpolateResult<Vec<(f64, f64)>> {
        if self.n < 2 {
            return Err(InterpolateError::InvalidInput {
                message: "leave-one-out cross-validation needs at least two data points".into(),
            });
        }
        let m = self.n + 1;
        let (inverse, weights) = self.inverse_system();
        // the block of the γ-formulation is the negative of a covariance block
        let sign = if self.bounded { 1.0 } else { -1.0 };
        Ok((0..self.n)
            .map(|i| {
                let diagonal = inverse[i * m + i];
                let residual = weights[i] / diagonal;
                let variance = (sign * self.scale / diagonal).max(0.0);
                (self.values[i] - residual, variance)
            })
            .collect())
    }

    /// Mean squared leave-one-out residual, and its derivative with respect
    /// to the entries of the covariance block of the kriging matrix.
    ///
    /// Block entry `(j, k)` is `sill − γ(h_jk)` for a bounded variogram and
    /// `γ(h_jk)` for an unbounded one.  Entry `(j, k)` of the returned
    /// row-major `n × n` matrix `G` is the derivative with respect to block
    /// entry `(j, k)` alone: a (symmetric) change `δ` of the block changes
    /// the loss by `Σ_jk G_jk δ_jk` to first order.
    ///
    /// With `B` the inverse of the kriging matrix `A`, `a = B [z; 0]`,
    /// residuals `e_i = a_i / B_ii` and `u_i = e_i / B_ii`:
    /// `∂L/∂A_jk = (2 / n) (−(B u)_j a_k + Σ_i u_i e_i B_ij B_ik)`.
    pub(crate) fn leave_one_out_loss_gradient(&self) -> InterpolateResult<(f64, Vec<f64>)> {
        if self.n < 2 {
            return Err(InterpolateError::InvalidInput {
                message: "leave-one-out cross-validation needs at least two data points".into(),
            });
        }
        let n = self.n;
        let m = n + 1;
        let (inverse, weights) = self.inverse_system();
        let residuals: Vec<f64> = (0..n).map(|i| weights[i] / inverse[i * m + i]).collect();
        let loss = residuals.iter().map(|e| e * e).sum::<f64>() / n as f64;

        let u: Vec<f64> = (0..n).map(|i| residuals[i] / inverse[i * m + i]).collect();
        // (B u)_j over the first n components of u (the last one is zero)
        let b_u: Vec<f64> = (0..n)
            .map(|j| (0..n).map(|i| inverse[j * m + i] * u[i]).sum())
            .collect();
        let mut gradient = vec![0.0_f64; n * n];
        for j in 0..n {
            for k in 0..n {
                let mut quadratic = 0.0;
                for i in 0..n {
                    quadratic += u[i] * residuals[i] * inverse[i * m + j] * inverse[i * m + k];
                }
                // the matrix holds the block divided by `scale`
                gradient[j * n + k] =
                    2.0 / n as f64 * (quadratic - b_u[j] * weights[k]) / self.scale;
            }
        }
        Ok((loss, gradient))
    }
}

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn scattered_2d() -> (Vec<Vec<f64>>, Vec<f64>) {
        let points: Vec<Vec<f64>> = vec![
            vec![0.05, 0.10],
            vec![0.90, 0.15],
            vec![0.20, 0.85],
            vec![0.75, 0.80],
            vec![0.45, 0.40],
            vec![0.30, 0.55],
            vec![0.65, 0.25],
        ];
        let values = vec![0.3, 1.1, -0.4, 2.0, 0.9, 0.1, 1.4];
        (points, values)
    }

    /// Leave-one-out results from one factorization equal the ones of n
    /// models fitted to n − 1 points each.
    #[test]
    fn test_leave_one_out_matches_refitting() {
        let (points, values) = scattered_2d();
        let variograms: Vec<Box<dyn Variogram>> = vec![
            Box::new(ExponentialVariogram {
                nugget: 0.0,
                sill: 1.5,
                range: 1.2,
            }),
            Box::new(SphericalVariogram {
                nugget: 0.1,
                sill: 0.8,
                range: 0.9,
            }),
            Box::new(GaussianVariogram {
                nugget: 0.05,
                sill: 1.0,
                range: 0.7,
            }),
            Box::new(PowerVariogram {
                nugget: 0.0,
                slope: 2.0,
                power: 1.3,
            }),
        ];
        for variogram in variograms {
            let full = OrdinaryKriging::fit(points.clone(), values.clone(), variogram.clone_box())
                .expect("fit");
            let fast = full.leave_one_out().expect("leave-one-out");
            assert_eq!(fast.len(), points.len());
            for i in 0..points.len() {
                let mut rest_points = points.clone();
                let mut rest_values = values.clone();
                rest_points.remove(i);
                rest_values.remove(i);
                let (want_estimate, want_variance) =
                    OrdinaryKriging::fit(rest_points, rest_values, variogram.clone_box())
                        .expect("fit without one point")
                        .predict(&points[i])
                        .expect("prediction");
                assert!(
                    (fast[i].0 - want_estimate).abs() < 1e-11,
                    "point {i}: {} vs {want_estimate}",
                    fast[i].0
                );
                assert!(
                    (fast[i].1 - want_variance).abs() < 1e-11,
                    "point {i}: variance {} vs {want_variance}",
                    fast[i].1
                );
            }
        }
        let single = OrdinaryKriging::fit(
            vec![vec![0.0]],
            vec![1.0],
            Box::new(ExponentialVariogram {
                nugget: 0.0,
                sill: 1.0,
                range: 1.0,
            }),
        )
        .expect("fit");
        assert!(single.leave_one_out().is_err());
    }

    /// The derivative of the leave-one-out loss with respect to the
    /// covariance block reproduces the derivative with respect to the range
    /// of the variogram (central differences).
    #[test]
    fn test_leave_one_out_loss_gradient() {
        let (points, values) = scattered_2d();
        let model = |range: f64| {
            OrdinaryKriging::fit(
                points.clone(),
                values.clone(),
                Box::new(ExponentialVariogram {
                    nugget: 0.02,
                    sill: 1.5,
                    range,
                }),
            )
            .expect("fit")
        };
        let range = 1.1;
        let (loss, gradient) = model(range)
            .leave_one_out_loss_gradient()
            .expect("loss and gradient");
        let direct: f64 = model(range)
            .leave_one_out()
            .expect("leave-one-out")
            .iter()
            .zip(values.iter())
            .map(|(&(estimate, _), &z)| (z - estimate) * (z - estimate))
            .sum::<f64>()
            / values.len() as f64;
        assert!((loss - direct).abs() < 1e-13);

        // block_jk = sill − γ(h; range), γ = nugget + sill (1 − exp(−3 h / range)):
        // d block / d range = sill exp(−3 h / range) 3 h / range²
        let n = points.len();
        let mut analytic = 0.0;
        for j in 0..n {
            for k in 0..n {
                if j != k {
                    let h = euclidean_dist(&points[j], &points[k]);
                    let d_block = 1.5 * (-3.0 * h / range).exp() * 3.0 * h / (range * range);
                    analytic += gradient[j * n + k] * d_block;
                }
            }
        }
        let step = 1e-5;
        let numeric = (model(range + step)
            .leave_one_out_loss_gradient()
            .expect("loss")
            .0
            - model(range - step)
                .leave_one_out_loss_gradient()
                .expect("loss")
                .0)
            / (2.0 * step);
        assert!(
            (analytic - numeric).abs() < 1e-8 * numeric.abs().max(1.0),
            "analytic {analytic} vs numeric {numeric}"
        );
        assert!(
            numeric.abs() > 1e-4,
            "the test must not be vacuous: {numeric}"
        );
    }

    fn make_1d_data() -> (Vec<Vec<f64>>, Vec<f64>) {
        let xs = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let pts: Vec<Vec<f64>> = xs.iter().map(|&x| vec![x]).collect();
        let vals: Vec<f64> = xs.iter().map(|&x| x * x).collect(); // f(x)=x²
        (pts, vals)
    }

    #[test]
    fn test_spherical_kriging_interpolates_data() {
        let (pts, vals) = make_1d_data();
        let vgm = SphericalVariogram {
            nugget: 0.0,
            sill: 20.0,
            range: 10.0,
        };
        let ok =
            OrdinaryKriging::fit(pts.clone(), vals.clone(), Box::new(vgm)).expect("fit failed");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (est, _var) = ok.predict(p).expect("predict failed");
            assert!(
                (est - v).abs() < 1e-6,
                "spherical: at {:?} expected {} got {}",
                p,
                v,
                est
            );
        }
    }

    #[test]
    fn test_exponential_kriging_interpolates_data() {
        let (pts, vals) = make_1d_data();
        let vgm = ExponentialVariogram {
            nugget: 0.0,
            sill: 20.0,
            range: 10.0,
        };
        let ok =
            OrdinaryKriging::fit(pts.clone(), vals.clone(), Box::new(vgm)).expect("fit failed");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (est, _) = ok.predict(p).expect("predict");
            assert!((est - v).abs() < 1e-6, "exp: {:?} {} {}", p, v, est);
        }
    }

    #[test]
    fn test_gaussian_kriging_interpolates_data() {
        let (pts, vals) = make_1d_data();
        let vgm = GaussianVariogram {
            nugget: 0.0,
            sill: 20.0,
            range: 10.0,
        };
        let ok =
            OrdinaryKriging::fit(pts.clone(), vals.clone(), Box::new(vgm)).expect("fit failed");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (est, _) = ok.predict(p).expect("predict");
            assert!((est - v).abs() < 1e-6, "gauss: {:?} {} {}", p, v, est);
        }
    }

    #[test]
    fn test_power_variogram() {
        let (pts, vals) = make_1d_data();
        let vgm = PowerVariogram {
            nugget: 0.0,
            slope: 1.0,
            power: 1.5,
        };
        let ok =
            OrdinaryKriging::fit(pts.clone(), vals.clone(), Box::new(vgm)).expect("fit failed");

        for (p, &v) in pts.iter().zip(vals.iter()) {
            let (est, _) = ok.predict(p).expect("predict");
            assert!((est - v).abs() < 1e-4, "power: {:?} {} {}", p, v, est);
        }
    }

    #[test]
    fn test_variance_is_nonnegative() {
        let (pts, vals) = make_1d_data();
        let vgm = SphericalVariogram {
            nugget: 0.01,
            sill: 20.0,
            range: 10.0,
        };
        let ok = OrdinaryKriging::fit(pts, vals, Box::new(vgm)).expect("fit failed");
        let test_pts = vec![vec![0.5_f64], vec![1.5], vec![2.5]];
        for p in &test_pts {
            let (_est, var) = ok.predict(p).expect("predict");
            assert!(var >= 0.0, "variance negative at {:?}: {}", p, var);
        }
    }

    #[test]
    fn test_variogram_gamma_at_zero() {
        let svgm = SphericalVariogram {
            nugget: 0.1,
            sill: 1.0,
            range: 2.0,
        };
        assert_eq!(svgm.gamma(0.0), 0.0);
        let evgm = ExponentialVariogram {
            nugget: 0.1,
            sill: 1.0,
            range: 2.0,
        };
        assert_eq!(evgm.gamma(0.0), 0.0);
        let gvgm = GaussianVariogram {
            nugget: 0.1,
            sill: 1.0,
            range: 2.0,
        };
        assert_eq!(gvgm.gamma(0.0), 0.0);
        let pvgm = PowerVariogram {
            nugget: 0.1,
            slope: 1.0,
            power: 1.5,
        };
        assert_eq!(pvgm.gamma(0.0), 0.0);
    }

    #[test]
    fn test_spherical_reaches_sill() {
        let vgm = SphericalVariogram {
            nugget: 0.0,
            sill: 5.0,
            range: 2.0,
        };
        let v = vgm.gamma(100.0);
        assert!((v - 5.0).abs() < 1e-10, "should reach sill: {}", v);
    }

    #[test]
    fn test_error_on_empty() {
        let vgm = SphericalVariogram {
            nugget: 0.0,
            sill: 1.0,
            range: 1.0,
        };
        let r = OrdinaryKriging::fit(vec![], vec![], Box::new(vgm));
        assert!(r.is_err());
    }

    #[test]
    fn test_error_on_dim_mismatch_predict() {
        let pts = vec![vec![0.0_f64, 0.0], vec![1.0, 1.0]];
        let vals = vec![0.0_f64, 1.0];
        let vgm = GaussianVariogram {
            nugget: 0.0,
            sill: 1.0,
            range: 5.0,
        };
        let ok = OrdinaryKriging::fit(pts, vals, Box::new(vgm)).expect("fit");
        let r = ok.predict(&[0.5]); // wrong dim
        assert!(r.is_err());
    }
}
