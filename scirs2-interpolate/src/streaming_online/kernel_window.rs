//! The one model behind every streaming RBF type of this crate: a kernel interpolant (or
//! smoother) on a window of the most recent points, kept up to date by Cholesky updates.
//!
//! # Model
//!
//! The window holds the last `capacity` accepted points `x_1 … x_n` (oldest first) with values
//! `y_i`.  The model is
//!
//! ```text
//! s(x) = Σ_i α_i k(x, x_i),     (K + D) α = y,     K_ij = k(x_i, x_j),
//! D = diag(λ γ^(−age_i))        (age 0 = newest point)
//! ```
//!
//! with a positive definite radial kernel `k` normalised to `k(x, x) = 1`, the nugget `λ ≥ 0`
//! (`λ = 0`: interpolation) and the forget factor `0 < γ ≤ 1` (`γ = 1`: every point carries the
//! same nugget).  For `λ > 0` this is kernel ridge regression with observation weights
//! `γ^age`: it minimises `Σ_i γ^(age_i) (y_i − s(x_i))² + λ ‖s‖²` over the native space of `k`.
//! In Gaussian-process terms `s` is the posterior mean of a zero-mean process with covariance
//! `σ² k` observed with independent noise of variance `σ² λ γ^(−age_i)`, and
//!
//! ```text
//! P(x)² = k(x, x) − k(x)ᵀ (K + D)⁻¹ k(x)
//! ```
//!
//! (the power function) is the posterior variance of `f(x)` divided by `σ²`: dimensionless,
//! between 0 and 1.  For `λ = 0` it bounds the error for every `f` of the native space,
//! `|f(x) − s(x)| ≤ P(x) ‖f‖`.
//!
//! # Updates
//!
//! * **append** – the Cholesky factor `L` of `A = K + D` is extended by one row
//!   (`w = L⁻¹ k`, `d² = a_nn − ‖w‖²`): the same operations, in the same order, as a
//!   row-oriented factorization of the whole matrix, so an append-only stream gives the
//!   factor of the batch factorization bit for bit;
//! * **remove** (the oldest point when the window is full, or the point a duplicate replaces) –
//!   deleting row and column `k` leaves the trailing block `L₃₃ L₃₃ᵀ + l₃₂ l₃₂ᵀ`, a rank-one
//!   *update* (never a downdate), computed with plane rotations (backward stable, `O(n²)`);
//! * after `n` such updates the factor is recomputed from scratch, so every factor carries the
//!   rounding of at most `n` updates on top of one factorization: the backward error stays
//!   below `c (n + 1)(n + 2) ε (1 + λ_max)` entrywise however long the stream runs;
//! * with `γ < 1` every diagonal entry changes at every step, and the factor is recomputed from
//!   scratch at every update (`O(n³)`); likewise when the owner asks for full recomputation.
//!
//! # Condition rule and failure semantics
//!
//! After every change the 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` is computed with the crate's
//! shared routine ([`norm_estimate`](crate::numerical_stability_modules::norm_estimate): exact up
//! to 128 points – `n` triangular solve pairs, `O(n³)` – a lower bound above) and an update
//! whose system exceeds `1/ε` is refused with [`InterpolateError::NumericalInstability`], as is
//! one whose factorization meets a pivot at rounding level (`d² ≤ n ε a_nn`).  Refusal is
//! atomic: the window, the factor and the coefficients stay exactly as they were.
//!
//! # Duplicates
//!
//! A new sample whose coordinates are equal (`==`) to those of a stored one replaces it and
//! becomes the newest point; nearly coincident points are kept, and the condition rule decides
//! whether the system they create can be solved.  A nugget helps in proportion to its size:
//! two coincident points leave a condition number of about `2 / λ`, so the pair is accepted
//! for `λ` well above `ε` and refused for a `λ` of the order `n ε` or below.

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::{check_condition, f64_of};
use crate::numerical_stability_modules::norm_estimate::{
    one_norm_condition_scaled, smallest_pivot_index, ScaledNorm,
};
use crate::numerical_stability_modules::types::machine_epsilon;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

/// What an accepted update did to the window.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointOutcome {
    /// The point was appended; the window had room.
    Added,
    /// The point was appended and the oldest point was removed to keep the window size.
    AddedEvictingOldest,
    /// A stored point with equal coordinates was removed and the new sample appended as the
    /// newest point (the window size is unchanged).
    ReplacedDuplicate,
}

/// Positive definite radial kernels, all normalised to `k(x, x) = 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RadialKernel<F> {
    /// `exp(−Σ ((a_d − b_d) / w)²)`
    GaussianWidth(F),
    /// `exp(−Σ ((a_d − b_d) / σ)² / 2)`
    GaussianSigma(F),
    /// `1 / sqrt(1 + Σ (ε (a_d − b_d))²)`
    InverseMultiquadric(F),
}

impl<F: Float> RadialKernel<F> {
    fn parameter(&self) -> F {
        match *self {
            Self::GaussianWidth(p) | Self::GaussianSigma(p) | Self::InverseMultiquadric(p) => p,
        }
    }

    fn eval(&self, a: &[F], b: &[F]) -> F {
        match *self {
            Self::GaussianWidth(w) => {
                let s = a.iter().zip(b).fold(F::zero(), |s, (&ai, &bi)| {
                    let t = (ai - bi) / w;
                    s + t * t
                });
                (-s).exp()
            }
            Self::GaussianSigma(sigma) => {
                let s = a.iter().zip(b).fold(F::zero(), |s, (&ai, &bi)| {
                    let t = (ai - bi) / sigma;
                    s + t * t
                });
                let two = F::one() + F::one();
                (-(s / two)).exp()
            }
            Self::InverseMultiquadric(eps) => {
                let s = a.iter().zip(b).fold(F::zero(), |s, (&ai, &bi)| {
                    let t = eps * (ai - bi);
                    s + t * t
                });
                F::one() / (F::one() + s).sqrt()
            }
        }
    }
}

/// Kernel interpolant / smoother on a sliding window (see the module documentation).
#[derive(Debug, Clone)]
pub(crate) struct KernelWindow<F> {
    kernel: RadialKernel<F>,
    dim: usize,
    capacity: usize,
    nugget: F,
    forget: F,
    always_refactor: bool,
    /// `n × dim`, oldest point first
    points: Vec<F>,
    values: Vec<F>,
    /// `A = K + D`, `n × n` row-major
    matrix: Vec<F>,
    /// lower Cholesky factor of `A`, `n × n` row-major
    factor: Vec<F>,
    coefficients: Vec<F>,
    condition: F,
    updates_since_factorization: usize,
    factorizations: usize,
    rank_one_updates: usize,
}

fn invalid(message: String) -> InterpolateError {
    InterpolateError::InvalidInput { message }
}

impl<F: Float + FromPrimitive + Debug> KernelWindow<F> {
    /// An empty window.  Errors for a kernel parameter that is not finite and positive, `dim`
    /// or `capacity` zero, a nugget that is negative or not finite, a forget factor outside
    /// `(0, 1]`, or a forget factor below 1 with a zero nugget (forgetting acts through the
    /// nugget only: with `λ = 0` the model interpolates every point of the window).
    pub(crate) fn new(
        kernel: RadialKernel<F>,
        dim: usize,
        capacity: usize,
        nugget: F,
        forget: F,
        always_refactor: bool,
    ) -> InterpolateResult<Self> {
        let p = kernel.parameter();
        if !(p.is_finite() && p > F::zero()) {
            return Err(invalid(format!(
                "the kernel parameter must be finite and positive, got {}",
                f64_of(p)
            )));
        }
        if dim == 0 {
            return Err(invalid(
                "the dimension of the points must be at least 1".into(),
            ));
        }
        if capacity == 0 {
            return Err(invalid("the window must hold at least one point".into()));
        }
        if !(nugget.is_finite() && nugget >= F::zero()) {
            return Err(invalid(format!(
                "the nugget must be finite and non-negative, got {}",
                f64_of(nugget)
            )));
        }
        if !(forget > F::zero() && forget <= F::one()) {
            return Err(invalid(format!(
                "the forget factor must lie in (0, 1], got {}",
                f64_of(forget)
            )));
        }
        if forget < F::one() && nugget == F::zero() {
            return Err(invalid(
                "a forget factor below 1 needs a positive nugget: it scales the nugget of older \
                 points (with nugget 0 the model interpolates every point of the window)"
                    .into(),
            ));
        }
        Ok(Self {
            kernel,
            dim,
            capacity,
            nugget,
            forget,
            always_refactor,
            points: Vec::new(),
            values: Vec::new(),
            matrix: Vec::new(),
            factor: Vec::new(),
            coefficients: Vec::new(),
            condition: F::zero(),
            updates_since_factorization: 0,
            factorizations: 0,
            rank_one_updates: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn nugget(&self) -> F {
        self.nugget
    }

    /// Coordinates of the window, `len() × dim` row-major, oldest point first.
    pub(crate) fn points(&self) -> &[F] {
        &self.points
    }

    pub(crate) fn point(&self, i: usize) -> &[F] {
        &self.points[i * self.dim..(i + 1) * self.dim]
    }

    pub(crate) fn values(&self) -> &[F] {
        &self.values
    }

    pub(crate) fn coefficients(&self) -> &[F] {
        &self.coefficients
    }

    /// `‖A‖₁ ‖A⁻¹‖₁` of the current system (0 for an empty window).
    pub(crate) fn condition(&self) -> F {
        self.condition
    }

    /// Number of factorizations from scratch since construction / [`clear`](Self::clear).
    pub(crate) fn factorizations(&self) -> usize {
        self.factorizations
    }

    /// Number of rank-one factor updates (removals) since construction / `clear`.
    pub(crate) fn rank_one_updates(&self) -> usize {
        self.rank_one_updates
    }

    pub(crate) fn clear(&mut self) {
        self.points.clear();
        self.values.clear();
        self.matrix.clear();
        self.factor.clear();
        self.coefficients.clear();
        self.condition = F::zero();
        self.updates_since_factorization = 0;
        self.factorizations = 0;
        self.rank_one_updates = 0;
    }

    fn check_point(&self, x: &[F], y: F) -> InterpolateResult<()> {
        if x.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "the point has {} coordinates, the window holds points of dimension {}",
                x.len(),
                self.dim
            )));
        }
        if x.iter().any(|v| !v.is_finite()) || !y.is_finite() {
            return Err(invalid(
                "the point has a NaN or infinite coordinate or value".into(),
            ));
        }
        Ok(())
    }

    /// Add one sample (atomic: on error nothing changes).
    pub(crate) fn push(&mut self, x: &[F], y: F) -> InterpolateResult<PointOutcome> {
        self.check_point(x, y)?;
        let mut next = self.clone();
        let duplicate = (0..next.len()).find(|&i| next.point(i) == x);
        let outcome = if let Some(i) = duplicate {
            next.remove_at(i)?;
            PointOutcome::ReplacedDuplicate
        } else if next.len() >= next.capacity {
            next.remove_at(0)?;
            PointOutcome::AddedEvictingOldest
        } else {
            PointOutcome::Added
        };
        next.append(x, y)?;
        next.finish()?;
        *self = next;
        Ok(outcome)
    }

    /// Re-fit the window from scratch with the given samples (atomic).
    pub(crate) fn rebuild(&mut self, points: &[F], values: &[F]) -> InterpolateResult<()> {
        if points.len() != values.len() * self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "{} coordinates for {} values of dimension {}",
                points.len(),
                values.len(),
                self.dim
            )));
        }
        let mut next = self.clone();
        next.points = points.to_vec();
        next.values = values.to_vec();
        next.refactor()?;
        next.finish()?;
        *self = next;
        Ok(())
    }

    /// Remove the `count` oldest points (atomic).
    pub(crate) fn remove_oldest(&mut self, count: usize) -> InterpolateResult<()> {
        let count = count.min(self.len());
        if count == 0 {
            return Ok(());
        }
        let mut next = self.clone();
        for _ in 0..count {
            next.remove_at(0)?;
        }
        next.finish()?;
        *self = next;
        Ok(())
    }

    /// Change the window size, removing the oldest points that no longer fit (atomic).
    pub(crate) fn set_capacity(&mut self, capacity: usize) -> InterpolateResult<()> {
        if capacity == 0 {
            return Err(invalid("the window must hold at least one point".into()));
        }
        let excess = self.len().saturating_sub(capacity);
        let mut next = self.clone();
        next.capacity = capacity;
        if excess > 0 {
            for _ in 0..excess {
                next.remove_at(0)?;
            }
            next.finish()?;
        }
        *self = next;
        Ok(())
    }

    // -- factorization ---------------------------------------------------------------------

    /// Diagonal term `λ γ^(−age)` of the point at position `i` of a window of `n` points.
    fn diagonal_term(&self, i: usize, n: usize) -> F {
        if self.forget == F::one() || self.nugget == F::zero() {
            return self.nugget;
        }
        let age = F::from_usize(n - 1 - i).unwrap_or_else(F::infinity);
        self.nugget / self.forget.powf(age)
    }

    fn not_positive_definite(row: usize, n: usize, d2: F, threshold: F) -> InterpolateError {
        InterpolateError::NumericalInstability {
            message: format!(
                "the kernel system is not positive definite to working precision: pivot {row} of \
                 {n} is d^2 = {:.3e}, not larger than n*eps*a_nn = {:.3e} (coincident or nearly \
                 coincident points, or a kernel too wide for the spacing of the data). Use a \
                 smaller kernel width, a positive nugget, or remove nearly coincident points",
                f64_of(d2),
                f64_of(threshold)
            ),
        }
    }

    /// Row `i` of the Cholesky factor from row `i` of `A` and rows `0..i` of `L` (`L` is
    /// `n × n` row-major and rows `0..i` are final).
    fn factor_row(
        a_row: &[F],
        factor: &mut [F],
        i: usize,
        n: usize,
        eps: F,
    ) -> InterpolateResult<()> {
        for j in 0..i {
            let mut s = a_row[j];
            for p in 0..j {
                s = s - factor[i * n + p] * factor[j * n + p];
            }
            factor[i * n + j] = s / factor[j * n + j];
        }
        let mut d2 = a_row[i];
        for p in 0..i {
            d2 = d2 - factor[i * n + p] * factor[i * n + p];
        }
        let threshold = F::from_usize(i + 1).unwrap_or_else(F::one) * eps * a_row[i].abs();
        // written so that NaN is refused as well
        if !(d2 > threshold) {
            return Err(Self::not_positive_definite(i, n, d2, threshold));
        }
        factor[i * n + i] = d2.sqrt();
        Ok(())
    }

    fn build_matrix(&mut self) {
        let n = self.len();
        let mut matrix = vec![F::zero(); n * n];
        for i in 0..n {
            for j in 0..i {
                let v = self.kernel.eval(self.point(i), self.point(j));
                matrix[i * n + j] = v;
                matrix[j * n + i] = v;
            }
            matrix[i * n + i] =
                self.kernel.eval(self.point(i), self.point(i)) + self.diagonal_term(i, n);
        }
        self.matrix = matrix;
    }

    /// Factorize `A` from scratch (row by row, the arithmetic of [`append`](Self::append)).
    fn refactor(&mut self) -> InterpolateResult<()> {
        self.build_matrix();
        let n = self.len();
        let eps = machine_epsilon::<F>();
        let mut factor = vec![F::zero(); n * n];
        for i in 0..n {
            Self::factor_row(&self.matrix[i * n..(i + 1) * n], &mut factor, i, n, eps)?;
        }
        self.factor = factor;
        self.updates_since_factorization = 0;
        self.factorizations += 1;
        Ok(())
    }

    fn append(&mut self, x: &[F], y: F) -> InterpolateResult<()> {
        self.points.extend_from_slice(x);
        self.values.push(y);
        if self.always_refactor || self.forget < F::one() {
            return self.refactor();
        }
        let n = self.len();
        let old = n - 1;
        let mut matrix = vec![F::zero(); n * n];
        let mut factor = vec![F::zero(); n * n];
        for i in 0..old {
            matrix[i * n..i * n + old].copy_from_slice(&self.matrix[i * old..(i + 1) * old]);
            factor[i * n..i * n + old].copy_from_slice(&self.factor[i * old..(i + 1) * old]);
        }
        for j in 0..old {
            let v = self.kernel.eval(x, self.point(j));
            matrix[old * n + j] = v;
            matrix[j * n + old] = v;
        }
        matrix[old * n + old] = self.kernel.eval(x, x) + self.diagonal_term(old, n);
        let row: Vec<F> = matrix[old * n..n * n].to_vec();
        Self::factor_row(&row, &mut factor, old, n, machine_epsilon::<F>())?;
        self.matrix = matrix;
        self.factor = factor;
        Ok(())
    }

    /// Delete point `k`: `L₁₁` and `L₃₁` are kept, the trailing block becomes the factor of
    /// `L₃₃ L₃₃ᵀ + l₃₂ l₃₂ᵀ` (rank-one update by plane rotations).
    fn remove_at(&mut self, k: usize) -> InterpolateResult<()> {
        let n = self.len();
        if k >= n {
            return Err(InterpolateError::IndexError(format!(
                "point {k} of a window of {n}"
            )));
        }
        let dim = self.dim;
        self.points.drain(k * dim..(k + 1) * dim);
        self.values.remove(k);
        let m = n - 1;
        if m == 0 {
            self.matrix.clear();
            self.factor.clear();
            self.updates_since_factorization = 0;
            return Ok(());
        }
        if self.always_refactor || self.forget < F::one() {
            return self.refactor();
        }
        let keep = |i: usize| if i < k { i } else { i + 1 };
        let mut matrix = vec![F::zero(); m * m];
        let mut factor = vec![F::zero(); m * m];
        for i in 0..m {
            for j in 0..m {
                matrix[i * m + j] = self.matrix[keep(i) * n + keep(j)];
            }
            for j in 0..=i {
                factor[i * m + j] = self.factor[keep(i) * n + keep(j)];
            }
        }
        // rank-one update of the trailing block (rows / columns k..m of the new factor): the
        // plane rotation with (c, s) = (l_pp, v_p) / r, r = hypot(l_pp, v_p), applied to the
        // pair (column p of the factor, v).  Both c and s are at most one in magnitude, so the
        // rounding errors are those of an orthogonal transformation.  (The textbook variant
        // with c = r / l_pp and s = v_p / l_pp is the same in exact arithmetic and divides
        // by the pivot: after an accepted pair of nearly coincident points, whose pivot is
        // tiny, it cancelled and left a factor that was wrong by ε / l_pp.)
        let mut v: Vec<F> = (k..m).map(|i| self.factor[(i + 1) * n + k]).collect();
        for p in 0..v.len() {
            let row = k + p;
            let lpp = factor[row * m + row];
            let r = lpp.hypot(v[p]);
            if r <= F::zero() {
                // l_pp = v_p = 0: nothing to rotate (the pivot test refuses such a factor)
                continue;
            }
            let c = lpp / r;
            let s = v[p] / r;
            factor[row * m + row] = r;
            for i in (p + 1)..v.len() {
                let idx = (k + i) * m + row;
                let old = factor[idx];
                factor[idx] = c * old + s * v[i];
                v[i] = c * v[i] - s * old;
            }
        }
        self.matrix = matrix;
        self.factor = factor;
        self.rank_one_updates += 1;
        self.updates_since_factorization += 1;
        if self.updates_since_factorization > m {
            self.refactor()?;
        }
        Ok(())
    }

    fn forward(&self, b: &[F]) -> Vec<F> {
        let n = self.len();
        let mut y = vec![F::zero(); n];
        for i in 0..n {
            let mut s = b[i];
            for (l, yj) in self.factor[i * n..i * n + i].iter().zip(&y) {
                s = s - *l * *yj;
            }
            y[i] = s / self.factor[i * n + i];
        }
        y
    }

    fn solve(&self, b: &[F]) -> Vec<F> {
        let n = self.len();
        let mut x = self.forward(b);
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in (i + 1)..n {
                s = s - self.factor[j * n + i] * x[j];
            }
            x[i] = s / self.factor[i * n + i];
        }
        x
    }

    /// Coefficients and the condition rule for the current factor.
    fn finish(&mut self) -> InterpolateResult<()> {
        let n = self.len();
        if n == 0 {
            self.coefficients.clear();
            self.condition = F::zero();
            return Ok(());
        }
        let norm1 = ScaledNorm::of_matrix(n, n, |i, j| self.matrix[i * n + j]);
        let seed = smallest_pivot_index((0..n).map(|k| self.factor[k * n + k]));
        // A is symmetric: A⁻ᵀ = A⁻¹, one kind of solve serves both steps
        let solve = |b: &[F]| Ok(self.solve(b));
        let condition = one_norm_condition_scaled(n, norm1, solve, solve, seed.as_slice())?;
        check_condition(condition)?;
        let coefficients = self.solve(&self.values);
        if coefficients.iter().any(|c| !c.is_finite()) {
            return Err(InterpolateError::NumericalInstability {
                message: "the kernel system produced non-finite coefficients".into(),
            });
        }
        self.coefficients = coefficients;
        self.condition = condition;
        Ok(())
    }

    // -- evaluation ------------------------------------------------------------------------

    fn check_query(&self, x: &[F]) -> InterpolateResult<()> {
        if self.len() == 0 {
            return Err(InterpolateError::InsufficientData(
                "the window holds no points yet".into(),
            ));
        }
        if x.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "the query has {} coordinates, the model has dimension {}",
                x.len(),
                self.dim
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("the query has a NaN or infinite coordinate".into()));
        }
        Ok(())
    }

    /// `s(x) = Σ α_i k(x, x_i)`.
    pub(crate) fn predict(&self, x: &[F]) -> InterpolateResult<F> {
        self.check_query(x)?;
        Ok((0..self.len()).fold(F::zero(), |s, i| {
            s + self.coefficients[i] * self.kernel.eval(x, self.point(i))
        }))
    }

    /// The power function `P(x) = sqrt(k(x,x) − ‖L⁻¹ k(x)‖²)`.  The exact radicand is
    /// non-negative; rounding can leave a tiny negative number at (or next to) a data point,
    /// which is reported as `P = 0` (as kriging does with its variance).
    pub(crate) fn power_function(&self, x: &[F]) -> InterpolateResult<F> {
        self.check_query(x)?;
        let k: Vec<F> = (0..self.len())
            .map(|i| self.kernel.eval(x, self.point(i)))
            .collect();
        let v = self.forward(&k);
        let explained = v.iter().fold(F::zero(), |s, &vi| s + vi * vi);
        let p2 = self.kernel.eval(x, x) - explained;
        Ok(if p2 > F::zero() { p2.sqrt() } else { F::zero() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_stability_modules::dense::{cholesky_factor, cholesky_solve};
    use scirs2_core::ndarray::Array2;

    fn window(capacity: usize, nugget: f64, refactor: bool) -> KernelWindow<f64> {
        KernelWindow::new(
            RadialKernel::GaussianWidth(0.9),
            1,
            capacity,
            nugget,
            1.0,
            refactor,
        )
        .expect("valid window")
    }

    /// The batch reference: `dense::cholesky_factor` of the assembled matrix.
    fn batch_coefficients(w: &KernelWindow<f64>) -> Vec<f64> {
        let n = w.len();
        let a = Array2::from_shape_fn((n, n), |(i, j)| {
            RadialKernel::GaussianWidth(0.9).eval(w.point(i), w.point(j))
                + if i == j { w.nugget() } else { 0.0 }
        });
        let l = cholesky_factor(&a.view()).expect("positive definite");
        let y = scirs2_core::ndarray::Array1::from(w.values().to_vec());
        cholesky_solve(&l.view(), &y.view()).to_vec()
    }

    #[test]
    fn append_only_factor_is_the_batch_factor_bit_for_bit() {
        let mut inc = window(50, 0.0, false);
        let mut full = window(50, 0.0, true);
        for i in 0..12 {
            let x = [0.61 * i as f64];
            inc.push(&x, (0.3 * i as f64).sin()).expect("push");
            full.push(&x, (0.3 * i as f64).sin()).expect("push");
            assert_eq!(inc.factor, full.factor, "step {i}");
            assert_eq!(inc.coefficients, full.coefficients, "step {i}");
        }
        let batch = batch_coefficients(&inc);
        for (a, b) in inc.coefficients().iter().zip(&batch) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn sliding_window_matches_refactorization_after_every_step() {
        let mut inc = window(7, 0.0, false);
        let mut full = window(7, 0.0, true);
        for i in 0..60 {
            let x = [0.43 * i as f64 + 0.05 * ((i * 7) % 5) as f64];
            let y = (0.7 * x[0]).cos() + 0.1 * x[0];
            let a = inc.push(&x, y).expect("push");
            let b = full.push(&x, y).expect("push");
            assert_eq!(a, b);
            let n = inc.len() as f64;
            let alpha_l1: f64 = full.coefficients().iter().map(|c| c.abs()).sum();
            let bound = 8.0 * (n + 1.0) * (n + 2.0) * f64::EPSILON * full.condition() * alpha_l1;
            for q in [x[0] - 0.2, x[0] - 1.1, x[0] + 0.3] {
                let d = (inc.predict(&[q]).expect("p") - full.predict(&[q]).expect("p")).abs();
                assert!(d <= bound, "step {i} q={q}: {d:e} > {bound:e}");
            }
        }
        // the periodic refactorization kept the number of stacked updates bounded
        assert!(inc.factorizations() >= 60 / 8);
        assert!(inc.rank_one_updates() > 40);
    }

    /// `max_ij |(L Lᵀ)_ij − A_ij|` in units of `(n+1)(n+2) ε (1 + λ)`: the backward error the
    /// module documentation states for factors carrying at most `n` rank-one updates.
    fn backward_error_ratio(w: &KernelWindow<f64>) -> f64 {
        let n = w.len();
        let mut worst = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let llt: f64 = (0..n)
                    .map(|p| w.factor[i * n + p] * w.factor[j * n + p])
                    .sum();
                worst = worst.max((llt - w.matrix[i * n + j]).abs());
            }
        }
        let n = n as f64;
        worst / ((n + 1.0) * (n + 2.0) * f64::EPSILON * (1.0 + w.nugget()))
    }

    #[test]
    fn rank_one_updates_keep_the_stated_backward_error_on_long_streams() {
        let mut worst = 0.0f64;
        for &(capacity, nugget) in &[(7usize, 0.0), (12, 0.0), (12, 1e-2)] {
            let mut w = window(capacity, nugget, false);
            for i in 0..400usize {
                // every 5th sample repeats an abscissa still in the window: removal from the middle
                let j = if i % 5 == 4 { i - 2 } else { i };
                let x = [0.41 * j as f64 + 0.03 * ((j * 7) % 4) as f64];
                w.push(&x, (0.8 * x[0]).sin() + 0.01 * i as f64)
                    .expect("well-conditioned stream");
                let r = backward_error_ratio(&w);
                worst = worst.max(r);
                assert!(
                    r <= 4.0,
                    "capacity {capacity} step {i}: |LL^T - A| ratio {r}"
                );
            }
            assert!(w.rank_one_updates() > 300);
        }
        println!("worst |LL^T - A| / ((n+1)(n+2) eps (1+lambda)) = {worst:.3e}");
    }

    #[test]
    fn duplicate_replaces_and_refusal_is_atomic() {
        let mut w = window(5, 0.0, false);
        w.push(&[0.0], 1.0).expect("push");
        w.push(&[1.0], 2.0).expect("push");
        assert_eq!(
            w.push(&[0.0], 5.0).expect("push"),
            PointOutcome::ReplacedDuplicate
        );
        assert_eq!(w.points(), &[1.0, 0.0]);
        assert_eq!(w.values(), &[2.0, 5.0]);
        let before = (
            w.points().to_vec(),
            w.coefficients().to_vec(),
            w.condition(),
        );
        let err = w.push(&[1.0 + 2f64.powi(-32)], 3.0).expect_err("refused");
        assert!(matches!(err, InterpolateError::NumericalInstability { .. }));
        assert_eq!(
            before,
            (
                w.points().to_vec(),
                w.coefficients().to_vec(),
                w.condition()
            )
        );
        assert_eq!(w.push(&[2.0], 0.5).expect("push"), PointOutcome::Added);
    }

    #[test]
    fn invalid_parameters_are_errors() {
        let k = RadialKernel::GaussianWidth(1.0);
        assert!(
            KernelWindow::new(RadialKernel::GaussianWidth(0.0), 1, 3, 0.0, 1.0, false).is_err()
        );
        assert!(
            KernelWindow::new(RadialKernel::GaussianWidth(f64::NAN), 1, 3, 0.0, 1.0, false)
                .is_err()
        );
        assert!(KernelWindow::new(k, 0, 3, 0.0, 1.0, false).is_err());
        assert!(KernelWindow::new(k, 1, 0, 0.0, 1.0, false).is_err());
        assert!(KernelWindow::new(k, 1, 3, -1.0, 1.0, false).is_err());
        assert!(KernelWindow::new(k, 1, 3, 0.1, 1.5, false).is_err());
        assert!(KernelWindow::new(k, 1, 3, 0.0, 0.9, false).is_err());
        assert!(KernelWindow::new(k, 1, 3, 0.1, 0.9, false).is_ok());
    }
}
