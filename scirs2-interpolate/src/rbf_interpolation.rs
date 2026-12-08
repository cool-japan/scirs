//! Radial Basis Function (RBF) interpolation for N-dimensional scattered data
//!
//! This module provides a clean, self-contained RBF interpolation framework
//! supporting multiple kernel functions:
//!
//! - **Thin plate spline** (`r^2 * ln(r)` in every dimension)
//! - **Multiquadric** (`sqrt(r^2 + eps^2)`)
//! - **Inverse multiquadric** (`1 / sqrt(r^2 + eps^2)`)
//! - **Gaussian** (`exp(-r^2 / eps^2)`)
//!
//! All kernels support N-dimensional input via row-major point matrices.
//!
//! The interpolant has the form
//!
//! ```text
//! s(x) = sum_i  w_i * phi(||x - x_i||) + polynomial_terms(x)
//! ```
//!
//! where the optional polynomial augmentation improves conditioning for
//! thin-plate and multiquadric kernels.
//!
//! # Smoothing (nugget) and the sign of the diagonal term
//!
//! [`ScatteredRbf::new_with_nugget`] solves `[[K + s nugget I, P], [P^T, 0]] [c; d] = [y; 0]`
//! with `s = -1` for the multiquadric and `s = +1` for the thin plate spline, the inverse
//! multiquadric and the Gaussian ([`RbfKernel::smoothing_sign`]).  A positive nugget smooths
//! only if `K + s nugget I` is, on the subspace orthogonal to the polynomials, a *positive*
//! definite matrix shifted upward; `sqrt(r^2 + eps^2)` is conditionally *negative* definite
//! (SciPy defines `multiquadric = -sqrt(r^2 + 1)`), so its nugget enters negated.  For the
//! multiquadric the fit equals SciPy's `RBFInterpolator(kernel="multiquadric", epsilon=1/eps,
//! degree=1, smoothing=nugget/eps)`; the thin plate spline (`+r^2 ln r`) equals SciPy's
//! `thin_plate_spline` with `smoothing=nugget`, the Gaussian `exp(-r^2/eps^2)` equals
//! `gaussian` with `epsilon=1/eps`, `smoothing=nugget`, the inverse multiquadric
//! `1/sqrt(r^2+eps^2)` equals `inverse_multiquadric` with `epsilon=1/eps`, `smoothing=nugget*eps`.
//!
//! # Key differences from `advanced::rbf`
//!
//! This module:
//! - Provides a simpler, focused API (`ScatteredRbf`)
//! - Includes an optional polynomial augmentation for conditionally positive
//!   definite kernels (thin plate, multiquadric)
//! - Has a cleaner builder interface and explicit epsilon auto-selection
//! - Provides per-kernel convenience constructors

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::AugmentedSystem;
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2};

// ---------------------------------------------------------------------------
// Kernel enum
// ---------------------------------------------------------------------------

/// Radial basis function kernel type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RbfKernel {
    /// Thin plate spline: `r^2 * ln(r)`, used in every dimension.
    /// Conditionally positive definite of order 2 (as written; nugget sign `+1`).
    ThinPlateSpline,
    /// Multiquadric: `sqrt(r^2 + eps^2)`.
    /// Its NEGATIVE is conditionally positive definite of order 1 (SciPy's `-sqrt(r^2 + 1)`);
    /// the nugget therefore enters the system with the sign `-1`.
    Multiquadric,
    /// Inverse multiquadric: `1 / sqrt(r^2 + eps^2)`.
    /// Strictly positive definite.
    InverseMultiquadric,
    /// Gaussian: `exp(-r^2 / eps^2)`.
    /// Strictly positive definite.
    Gaussian,
}

impl RbfKernel {
    /// The sign `s` (`-1.0` or `+1.0`) with which the nugget enters the diagonal,
    /// `K + s nugget I`: `-1` for the multiquadric (whose negative is the conditionally
    /// positive definite kernel), `+1` for the thin plate spline (`+r^2 ln r`), the inverse
    /// multiquadric and the Gaussian.
    pub fn smoothing_sign(self) -> f64 {
        match self {
            RbfKernel::Multiquadric => -1.0,
            RbfKernel::ThinPlateSpline | RbfKernel::InverseMultiquadric | RbfKernel::Gaussian => {
                1.0
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ScatteredRbf
// ---------------------------------------------------------------------------

/// N-dimensional RBF interpolator for scattered data.
///
/// Given `n` data sites in `d` dimensions and `n` function values, this
/// struct solves for weights `w` (and optional polynomial coefficients)
/// such that the interpolant exactly passes through all data points.
///
/// # Type parameter
///
/// `F`: a floating-point type implementing `InterpolationFloat`.
#[derive(Debug, Clone)]
pub struct ScatteredRbf<F: InterpolationFloat> {
    /// Data sites, shape `(n, d)`.
    centers: Array2<F>,
    /// RBF weights, length `n` (or `n + polynomial_terms` if augmented).
    weights: Array1<F>,
    /// The kernel used.
    kernel: RbfKernel,
    /// Shape parameter (epsilon).
    epsilon: F,
    /// Number of polynomial augmentation terms (0 = none).
    poly_terms: usize,
    /// Spatial dimension.
    dim: usize,
    /// Estimate of the 1-norm condition number of the factored (scaled) system.
    condition: F,
}

impl<F: InterpolationFloat> ScatteredRbf<F> {
    /// Create a new RBF interpolator.
    ///
    /// # Arguments
    ///
    /// * `points`  - Data sites, shape `(n, d)` where `n >= 1`.
    /// * `values`  - Function values, length `n`.
    /// * `kernel`  - Kernel type.
    /// * `epsilon` - Shape parameter. Pass `None` for automatic selection.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are inconsistent or the linear system
    /// cannot be solved.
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
    pub fn new(
        points: &Array2<F>,
        values: &Array1<F>,
        kernel: RbfKernel,
        epsilon: Option<F>,
    ) -> InterpolateResult<Self> {
        Self::fit(points, values, kernel, epsilon, F::zero())
    }

    /// Create a new smoothing RBF interpolator with a diagonal term (nugget).
    ///
    /// Solves the system
    ///
    /// ```text
    /// [ K + s * nugget * I    P ] [c]   [y]
    /// [        P^T            0 ] [d] = [0]
    /// ```
    ///
    /// with `K_ij = phi(|x_i - x_j|)`, `P = [1, x]` for the thin plate spline and the
    /// multiquadric (none for the inverse multiquadric and the Gaussian) and the sign
    /// `s = `[`kernel.smoothing_sign()`](RbfKernel::smoothing_sign): `s = -1` for the
    /// **multiquadric**, `s = +1` for the others.  The multiquadric `sqrt(r^2 + eps^2)` is
    /// conditionally *negative* definite, so adding `+nugget I` to its matrix would be
    /// anti-smoothing (the misfit grows, the condition number rises towards a singular
    /// system); with the sign the nugget is a genuine smoothing parameter for every kernel:
    /// the data misfit is `0` at `nugget = 0`, increases with `nugget`, the condition number
    /// of the system falls, and for `nugget -> infinity` the fit tends to the least-squares
    /// affine function (no polynomial term: to zero).  A positive nugget makes the model a
    /// *smoothing* interpolant: it need not pass through each training point.
    ///
    /// Equivalent SciPy call (`eps` = the `epsilon` used): multiquadric
    /// `RBFInterpolator(kernel="multiquadric", epsilon=1/eps, degree=1, smoothing=nugget/eps)`,
    /// thin plate spline `smoothing=nugget`, Gaussian `epsilon=1/eps, smoothing=nugget`, inverse
    /// multiquadric `epsilon=1/eps, smoothing=nugget*eps`.
    ///
    /// **Behaviour change.** Releases before this fix added `+nugget I` for the multiquadric as
    /// well, which equals SciPy with the *negative* smoothing `-nugget/eps`; results obtained
    /// with a positive nugget and the multiquadric kernel were wrong (the other kernels are
    /// unchanged).
    ///
    /// Passing `nugget = 0.0` is equivalent to calling [`Self::new`].
    ///
    /// # Arguments
    ///
    /// * `points`  - Data sites, shape `(n, d)`.
    /// * `values`  - Function values, length `n`.
    /// * `kernel`  - Kernel type.
    /// * `epsilon` - Shape parameter.  Pass `None` for automatic selection.
    /// * `nugget`  - Diagonal regularisation strength ≥ 0.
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
    pub fn new_with_nugget(
        points: &Array2<F>,
        values: &Array1<F>,
        kernel: RbfKernel,
        epsilon: Option<F>,
        nugget: F,
    ) -> InterpolateResult<Self> {
        Self::fit(points, values, kernel, epsilon, nugget)
    }

    /// Shared construction: assemble `[[K + s nugget I, P], [P^T, 0]]` (with `P = [1, x]` for
    /// the thin plate spline and multiquadric kernels, none otherwise) and solve it directly
    /// (LU with partial pivoting, after an exact power-of-two scaling of the polynomial
    /// columns that makes the singularity test independent of the coordinate units).  A
    /// numerically singular system is an error; no pivot is ever modified.
    fn fit(
        points: &Array2<F>,
        values: &Array1<F>,
        kernel: RbfKernel,
        epsilon: Option<F>,
        nugget: F,
    ) -> InterpolateResult<Self> {
        let n = points.nrows();
        let d = points.ncols();

        if values.len() != n {
            return Err(InterpolateError::invalid_input(format!(
                "points has {} rows but values has {} elements",
                n,
                values.len()
            )));
        }
        if n == 0 {
            return Err(InterpolateError::empty_data("RBF interpolation"));
        }
        if !(nugget >= F::zero() && nugget.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "nugget must be finite and non-negative".to_string(),
            ));
        }
        if points.iter().chain(values.iter()).any(|v| !v.is_finite()) {
            return Err(InterpolateError::invalid_input(
                "points and values must be finite".to_string(),
            ));
        }

        // Auto-select epsilon if not given
        let eps = match epsilon {
            Some(e) => e,
            None => auto_epsilon(points)?,
        };

        // Decide polynomial augmentation
        let poly_terms = match kernel {
            RbfKernel::ThinPlateSpline | RbfKernel::Multiquadric => {
                // Augment with constant + linear terms => 1 + d terms
                1 + d
            }
            _ => 0,
        };

        // Kernel block: phi(||x_i - x_j||) + s * nugget * delta_{ij}
        let signed_nugget = if kernel.smoothing_sign() < 0.0 {
            F::zero() - nugget
        } else {
            nugget
        };
        let mut kernel_block = Array2::<F>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let r = euclidean_dist(points, i, points, j)?;
                kernel_block[[i, j]] = eval_kernel(kernel, r, eps)?;
            }
            kernel_block[[i, i]] += signed_nugget;
        }

        // Polynomial block [1, x_1, ..., x_d]
        let mut poly_block = Array2::<F>::zeros((n, poly_terms));
        if poly_terms > 0 {
            for i in 0..n {
                poly_block[[i, 0]] = F::one();
                for k in 0..d {
                    poly_block[[i, 1 + k]] = points[[i, k]];
                }
            }
        }

        let system = AugmentedSystem::assemble(&kernel_block.view(), &poly_block.view())?;
        let (kernel_weights, poly_weights, condition) = system
            .solve_with_condition(&values.view())
            .map_err(|e| match e {
                InterpolateError::NumericalInstability { message } => {
                    InterpolateError::NumericalInstability {
                        message: format!("RBF interpolation system cannot be solved: {message}"),
                    }
                }
                other => other,
            })?;

        let mut weights = Array1::<F>::zeros(n + poly_terms);
        for (i, w) in kernel_weights.iter().chain(poly_weights.iter()).enumerate() {
            weights[i] = *w;
        }

        Ok(Self {
            centers: points.clone(),
            weights,
            kernel,
            epsilon: eps,
            poly_terms,
            dim: d,
            condition,
        })
    }

    /// Evaluate the interpolant at a single query point.
    ///
    /// # Arguments
    ///
    /// * `point` - Query point, must have length `d`.
    pub fn evaluate(&self, point: &[F]) -> InterpolateResult<F> {
        if point.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected {} dims, got {}",
                self.dim,
                point.len()
            )));
        }

        let n = self.centers.nrows();
        let mut val = F::zero();

        // RBF kernel sum
        for i in 0..n {
            let r = euclidean_dist_to_point(&self.centers, i, point);
            let phi = eval_kernel(self.kernel, r, self.epsilon)?;
            val += self.weights[i] * phi;
        }

        // Polynomial terms
        if self.poly_terms > 0 {
            val += self.weights[n]; // constant
                                    // indexes several arrays in step; an iterator would not be clearer
            #[allow(clippy::needless_range_loop)]
            for k in 0..self.dim {
                val += self.weights[n + 1 + k] * point[k];
            }
        }

        Ok(val)
    }

    /// Evaluate the interpolant at multiple query points.
    ///
    /// # Arguments
    ///
    /// * `query` - Query points, shape `(m, d)`.
    pub fn evaluate_points(&self, query: &Array2<F>) -> InterpolateResult<Array1<F>> {
        if query.ncols() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "expected {} dims, got {}",
                self.dim,
                query.ncols()
            )));
        }
        let m = query.nrows();
        let mut result = Array1::<F>::zeros(m);
        for i in 0..m {
            let pt: Vec<F> = (0..self.dim).map(|k| query[[i, k]]).collect();
            result[i] = self.evaluate(&pt)?;
        }
        Ok(result)
    }

    /// Return the kernel used.
    pub fn kernel(&self) -> RbfKernel {
        self.kernel
    }

    /// Return the shape parameter.
    pub fn epsilon(&self) -> F {
        self.epsilon
    }

    /// Return the weights.
    pub fn weights(&self) -> &Array1<F> {
        &self.weights
    }

    /// Return the data centers.
    pub fn centers(&self) -> &Array2<F> {
        &self.centers
    }

    /// Estimate of the 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` of the system `A` that was
    /// factored at construction.
    ///
    /// `A` is the complete saddle-point matrix as it is solved: the kernel block with the
    /// signed nugget on its diagonal and the polynomial block included (none for the inverse
    /// multiquadric and the Gaussian).  It is the **scaled** system
    /// `[[K + s nugget I, P D], [D P^T, 0]]`, with the polynomial columns multiplied by the
    /// powers of two `D_jj` that bring their largest entry to the size of `max|K|`.  The
    /// scaling is exact (powers of two) and changes only the unknowns, never the fit; the
    /// scaled matrix is the relevant one for the data residual because it is the matrix the
    /// LU factorization, its pivot test and the iterative refinement operate on: the rounding
    /// error of the computed weights, and with it the misfit `max_i |f(x_i) - y_i|` of an
    /// interpolant (`nugget = 0`), is bounded by a modest multiple of
    /// `condition_number() * f64::EPSILON` times the size of the data.  The condition number
    /// of the unscaled system would depend on the units of the coordinates and bound
    /// nothing.  (For a smoothing fit, `nugget > 0`, the misfit is `nugget * |c_i|` by
    /// design.)
    ///
    /// The value is computed once, at construction, from the LU factors that solve the system
    /// (`‖A‖₁` exactly; `‖A⁻¹‖₁` exactly up to 128 unknowns and as a lower bound above, see
    /// [`norm_estimate`](crate::numerical_stability_modules::norm_estimate)).  It is therefore
    /// not above the exact 1-norm condition number of the factored system by more than the
    /// rounding of the solves, a relative `O(κ ε)` (the reference tests check it against a
    /// 60-digit computation).  It is the same kind of quantity as
    /// the `condition_number` of the report of
    /// [`RBFInterpolator`](crate::advanced::rbf::RBFInterpolator), which describes the smaller
    /// system without polynomial block.
    pub fn condition_number(&self) -> F {
        self.condition
    }
}

// ---------------------------------------------------------------------------
// Kernel evaluation
// ---------------------------------------------------------------------------

fn eval_kernel<F: InterpolationFloat>(kernel: RbfKernel, r: F, eps: F) -> InterpolateResult<F> {
    match kernel {
        RbfKernel::ThinPlateSpline => {
            // phi(0) = 0; also 0 when r^2 underflows (r^2 ln r is zero to working precision)
            let r2 = r * r;
            if r == F::zero() || r2 == F::zero() {
                Ok(F::zero())
            } else {
                Ok(r2 * r.ln())
            }
        }
        RbfKernel::Multiquadric => Ok((r * r + eps * eps).sqrt()),
        RbfKernel::InverseMultiquadric => {
            let denom = (r * r + eps * eps).sqrt();
            if denom < F::epsilon() {
                return Err(InterpolateError::NumericalError(
                    "inverse multiquadric denominator near zero".to_string(),
                ));
            }
            Ok(F::one() / denom)
        }
        RbfKernel::Gaussian => {
            if eps.abs() < F::epsilon() {
                return Err(InterpolateError::invalid_input(
                    "Gaussian kernel requires eps > 0".to_string(),
                ));
            }
            Ok((-r * r / (eps * eps)).exp())
        }
    }
}

// ---------------------------------------------------------------------------
// Distance helpers
// ---------------------------------------------------------------------------

fn euclidean_dist<F: InterpolationFloat>(
    a: &Array2<F>,
    i: usize,
    b: &Array2<F>,
    j: usize,
) -> InterpolateResult<F> {
    let d = a.ncols();
    if b.ncols() != d {
        return Err(InterpolateError::DimensionMismatch(
            "point dimensions differ".to_string(),
        ));
    }
    let mut sq = F::zero();
    for k in 0..d {
        let diff = a[[i, k]] - b[[j, k]];
        sq += diff * diff;
    }
    Ok(sq.sqrt())
}

fn euclidean_dist_to_point<F: InterpolationFloat>(a: &Array2<F>, i: usize, pt: &[F]) -> F {
    let d = a.ncols();
    let mut sq = F::zero();
    for k in 0..d {
        let diff = a[[i, k]] - pt[k];
        sq += diff * diff;
    }
    sq.sqrt()
}

// ---------------------------------------------------------------------------
// Auto epsilon
// ---------------------------------------------------------------------------

fn auto_epsilon<F: InterpolationFloat>(points: &Array2<F>) -> InterpolateResult<F> {
    let n = points.nrows();
    if n <= 1 {
        return Ok(F::one());
    }
    // Use the average nearest-neighbor distance
    let d = points.ncols();
    let mut sum_nn = F::zero();
    for i in 0..n {
        let mut min_d = F::infinity();
        for j in 0..n {
            if i == j {
                continue;
            }
            let mut sq = F::zero();
            for k in 0..d {
                let diff = points[[i, k]] - points[[j, k]];
                sq += diff * diff;
            }
            let dist = sq.sqrt();
            if dist < min_d {
                min_d = dist;
            }
        }
        sum_nn += min_d;
    }
    let avg_nn = sum_nn
        / F::from_usize(n)
            .ok_or_else(|| InterpolateError::ComputationError("float conversion".to_string()))?;
    // Use average nearest-neighbor distance as epsilon
    if avg_nn < F::epsilon() {
        Ok(F::one())
    } else {
        Ok(avg_nn)
    }
}

// ---------------------------------------------------------------------------
// Convenience constructors
// ---------------------------------------------------------------------------

/// Create a thin-plate spline RBF interpolator.
pub fn make_thin_plate_rbf<F: InterpolationFloat>(
    points: &Array2<F>,
    values: &Array1<F>,
) -> InterpolateResult<ScatteredRbf<F>> {
    ScatteredRbf::new(points, values, RbfKernel::ThinPlateSpline, None)
}

/// Create a multiquadric RBF interpolator.
pub fn make_multiquadric_rbf<F: InterpolationFloat>(
    points: &Array2<F>,
    values: &Array1<F>,
    epsilon: Option<F>,
) -> InterpolateResult<ScatteredRbf<F>> {
    ScatteredRbf::new(points, values, RbfKernel::Multiquadric, epsilon)
}

/// Create an inverse multiquadric RBF interpolator.
pub fn make_inverse_multiquadric_rbf<F: InterpolationFloat>(
    points: &Array2<F>,
    values: &Array1<F>,
    epsilon: Option<F>,
) -> InterpolateResult<ScatteredRbf<F>> {
    ScatteredRbf::new(points, values, RbfKernel::InverseMultiquadric, epsilon)
}

/// Create a Gaussian RBF interpolator.
pub fn make_gaussian_rbf<F: InterpolationFloat>(
    points: &Array2<F>,
    values: &Array1<F>,
    epsilon: Option<F>,
) -> InterpolateResult<ScatteredRbf<F>> {
    ScatteredRbf::new(points, values, RbfKernel::Gaussian, epsilon)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{array, Array2};

    fn make_2d_test_points() -> (Array2<f64>, Array1<f64>) {
        // z = x + y
        let points = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        )
        .expect("shape");
        let values = array![0.0, 1.0, 1.0, 2.0, 1.0];
        (points, values)
    }

    fn make_1d_test_points() -> (Array2<f64>, Array1<f64>) {
        // f(x) = x^2
        let points = Array2::from_shape_vec((5, 1), vec![0.0, 1.0, 2.0, 3.0, 4.0]).expect("shape");
        let values = array![0.0, 1.0, 4.0, 9.0, 16.0];
        (points, values)
    }

    // ===== Thin plate spline tests =====

    #[test]
    fn test_tps_interpolates_data() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_thin_plate_rbf(&pts, &vals).expect("construction");
        for i in 0..pts.nrows() {
            let pt = vec![pts[[i, 0]], pts[[i, 1]]];
            let v = rbf.evaluate(&pt).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_tps_evaluates_between_points() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_thin_plate_rbf(&pts, &vals).expect("construction");
        // f(0.25, 0.25) should be approximately 0.5
        let v = rbf.evaluate(&[0.25, 0.25]).expect("eval");
        assert!(v.is_finite());
        assert!((v - 0.5).abs() < 1.0); // Rough check
    }

    #[test]
    fn test_tps_1d() {
        let (pts, vals) = make_1d_test_points();
        let rbf = make_thin_plate_rbf(&pts, &vals).expect("construction");
        for i in 0..pts.nrows() {
            let v = rbf.evaluate(&[pts[[i, 0]]]).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-4);
        }
    }

    #[test]
    fn test_tps_dimension_mismatch() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_thin_plate_rbf(&pts, &vals).expect("construction");
        assert!(rbf.evaluate(&[1.0]).is_err()); // Wrong dimension
    }

    #[test]
    fn test_tps_evaluate_points_batch() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_thin_plate_rbf(&pts, &vals).expect("construction");
        let query = Array2::from_shape_vec((2, 2), vec![0.5, 0.5, 0.0, 0.0]).expect("shape");
        let result = rbf.evaluate_points(&query).expect("eval");
        assert_eq!(result.len(), 2);
        assert_abs_diff_eq!(result[1], 0.0, epsilon = 1e-4);
    }

    // ===== Multiquadric tests =====

    #[test]
    fn test_mq_interpolates_data() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_multiquadric_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let pt = vec![pts[[i, 0]], pts[[i, 1]]];
            let v = rbf.evaluate(&pt).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-4);
        }
    }

    #[test]
    fn test_mq_custom_epsilon() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_multiquadric_rbf(&pts, &vals, Some(0.5)).expect("construction");
        let v = rbf.evaluate(&[0.5, 0.5]).expect("eval");
        assert!(v.is_finite());
    }

    #[test]
    fn test_mq_1d() {
        let (pts, vals) = make_1d_test_points();
        let rbf = make_multiquadric_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let v = rbf.evaluate(&[pts[[i, 0]]]).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-3);
        }
    }

    #[test]
    fn test_mq_3d_data() {
        // 3D: f(x,y,z) = x + y + z
        let points = Array2::from_shape_vec(
            (4, 3),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .expect("shape");
        let values = array![0.0, 1.0, 1.0, 1.0];
        let rbf = make_multiquadric_rbf(&points, &values, None).expect("construction");
        let v = rbf.evaluate(&[0.0, 0.0, 0.0]).expect("eval");
        assert_abs_diff_eq!(v, 0.0, epsilon = 1e-3);
    }

    #[test]
    fn test_mq_empty_data() {
        let points = Array2::<f64>::zeros((0, 2));
        let values = Array1::<f64>::zeros(0);
        assert!(make_multiquadric_rbf(&points, &values, None).is_err());
    }

    // ===== Inverse multiquadric tests =====

    #[test]
    fn test_imq_interpolates_data() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_inverse_multiquadric_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let pt = vec![pts[[i, 0]], pts[[i, 1]]];
            let v = rbf.evaluate(&pt).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-4);
        }
    }

    #[test]
    fn test_imq_finite_output() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_inverse_multiquadric_rbf(&pts, &vals, Some(1.0)).expect("construction");
        let v = rbf.evaluate(&[0.3, 0.7]).expect("eval");
        assert!(v.is_finite());
    }

    #[test]
    fn test_imq_1d() {
        let (pts, vals) = make_1d_test_points();
        let rbf = make_inverse_multiquadric_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let v = rbf.evaluate(&[pts[[i, 0]]]).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-3);
        }
    }

    #[test]
    fn test_imq_kernel_type() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_inverse_multiquadric_rbf(&pts, &vals, None).expect("construction");
        assert_eq!(rbf.kernel(), RbfKernel::InverseMultiquadric);
    }

    #[test]
    fn test_imq_weights_length() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_inverse_multiquadric_rbf(&pts, &vals, None).expect("construction");
        // No polynomial augmentation for IMQ
        assert_eq!(rbf.weights().len(), pts.nrows());
    }

    // ===== Gaussian tests =====

    #[test]
    fn test_gaussian_interpolates_data() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_gaussian_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let pt = vec![pts[[i, 0]], pts[[i, 1]]];
            let v = rbf.evaluate(&pt).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-4);
        }
    }

    #[test]
    fn test_gaussian_smooth() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_gaussian_rbf(&pts, &vals, Some(1.0)).expect("construction");
        // Evaluate near center
        let v = rbf.evaluate(&[0.5, 0.5]).expect("eval");
        assert!(v.is_finite());
    }

    #[test]
    fn test_gaussian_1d() {
        let (pts, vals) = make_1d_test_points();
        let rbf = make_gaussian_rbf(&pts, &vals, None).expect("construction");
        for i in 0..pts.nrows() {
            let v = rbf.evaluate(&[pts[[i, 0]]]).expect("eval");
            assert_abs_diff_eq!(v, vals[i], epsilon = 1e-3);
        }
    }

    #[test]
    fn test_gaussian_dimension_check() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_gaussian_rbf(&pts, &vals, None).expect("construction");
        assert!(rbf.evaluate(&[1.0, 2.0, 3.0]).is_err()); // Wrong dim
    }

    #[test]
    fn test_gaussian_epsilon() {
        let (pts, vals) = make_2d_test_points();
        let rbf = make_gaussian_rbf(&pts, &vals, Some(2.0)).expect("construction");
        assert_abs_diff_eq!(rbf.epsilon(), 2.0, epsilon = 1e-12);
    }

    // ===== General tests =====

    #[test]
    fn test_values_length_mismatch() {
        let points =
            Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).expect("shape");
        let values = array![0.0, 1.0]; // Wrong length
        assert!(ScatteredRbf::new(&points, &values, RbfKernel::Gaussian, Some(1.0)).is_err());
    }

    #[test]
    fn test_auto_epsilon_consistent() {
        let (pts, _) = make_2d_test_points();
        let eps = auto_epsilon(&pts).expect("auto");
        assert!(eps > 0.0);
        assert!(eps.is_finite());
    }

    #[test]
    fn test_5d_scatter() {
        // 5-dimensional: f = sum of coordinates
        let n = 8;
        let d = 5;
        let mut data = Vec::with_capacity(n * d);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let mut s = 0.0_f64;
            for k in 0..d {
                let v = (i * d + k) as f64 * 0.1;
                data.push(v);
                s += v;
            }
            vals.push(s);
        }
        let points = Array2::from_shape_vec((n, d), data).expect("shape");
        let values = Array1::from_vec(vals.clone());
        let rbf = make_gaussian_rbf(&points, &values, Some(1.0)).expect("construction");
        // Check at data points
        for i in 0..n {
            let pt: Vec<f64> = (0..d).map(|k| points[[i, k]]).collect();
            let v = rbf.evaluate(&pt).expect("eval");
            assert_abs_diff_eq!(v, values[i], epsilon = 1e-2);
        }
    }

    #[test]
    fn test_duplicate_points_are_an_error_not_a_pivot_nudge() {
        // two identical sites: the old solver added 1e-10 to the pivot and returned weights
        let points = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 1.0, 2.0]).expect("shape");
        let values = array![0.0, 1.0, 1.0, 4.0];
        for kernel in [
            RbfKernel::Gaussian,
            RbfKernel::InverseMultiquadric,
            RbfKernel::Multiquadric,
            RbfKernel::ThinPlateSpline,
        ] {
            let err = ScatteredRbf::new(&points, &values, kernel, Some(1.0))
                .err()
                .map(|e| format!("{e}"))
                .unwrap_or_default();
            assert!(err.contains("singular"), "{kernel:?}: {err}");
        }
    }

    #[test]
    fn test_small_coordinates_work_for_polynomial_augmented_kernels() {
        // thin plate spline at 1e-9 scale: only the units change
        let scale = 1e-9;
        let (points, values) = make_2d_test_points();
        let tiny = points.mapv(|v| v * scale);
        let a = ScatteredRbf::new(&points, &values, RbfKernel::ThinPlateSpline, None).expect("a");
        let b = ScatteredRbf::new(&tiny, &values, RbfKernel::ThinPlateSpline, None).expect("b");
        let ya = a.evaluate(&[0.3, 0.6]).expect("eval");
        let yb = b.evaluate(&[0.3 * scale, 0.6 * scale]).expect("eval");
        assert!((ya - yb).abs() < 1e-9, "{ya} vs {yb}");
    }
}
