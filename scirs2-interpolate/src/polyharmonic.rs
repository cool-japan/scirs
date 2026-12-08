//! Polyharmonic Spline Interpolation
//!
//! Polyharmonic splines are a generalization of thin-plate splines to arbitrary
//! orders and dimensions. They use radial basis functions of the form:
//!
//! - `phi(r) = r^k` for odd `k`
//! - `phi(r) = r^k log(r)` for even `k`
//!
//! The interpolant is:
//!
//! ```text
//! f(x) = sum_i w_i phi(||x - x_i||) + polynomial terms
//! ```
//!
//! The weights and polynomial coefficients are found by solving the augmented
//! linear system:
//!
//! ```text
//! [Phi + s*lambda*I   P ] [w]   [y]
//! [P^T                0 ] [c] = [0]
//! ```
//!
//! where `lambda` is the `smoothing` argument and `s = `[`smoothing_sign`]`(order)` is `-1` for
//! the orders 1, 4, 5, 8, 9, ... (`order mod 4` in `{0, 1}`) and `+1` for 2, 3, 6, 7, ....
//!
//! ## The sign of the smoothing term
//!
//! Smoothing adds to the diagonal of a matrix that must be conditionally POSITIVE definite on
//! the subspace orthogonal to the polynomials of degree `< order`.  The kernels written above
//! are not all of that sign: the conditionally positive definite ones are `(-1)^ceil(k/2) r^k`
//! for odd `k` and `(-1)^(k/2 + 1) r^k log r` for even `k` (SciPy's `linear = -r`,
//! `quintic = -r^5` but `cubic = +r^3`, `thin_plate_spline = +r^2 log r`).  For `k` with
//! `k mod 4` in `{0, 1}` the kernel as written is conditionally NEGATIVE definite, and
//! `Phi + lambda*I` would be anti-smoothing; the diagonal term therefore enters as
//! `s*lambda` with `s = -1`.  The fit of orders 1, 2, 3, 5 equals SciPy's
//! `RBFInterpolator(kernel="linear" / "thin_plate_spline" / "cubic" / "quintic",
//! degree=order-1, smoothing=lambda)` (orders 4 and above 5 have no SciPy kernel).  Releases
//! before this correction added `+lambda*I` also for the orders 1, 4, 5 (8, ...), which is
//! SciPy with the negative smoothing `-lambda` and gave wrong results for `lambda > 0`.
//!
//! ## Normalization and scale invariance
//!
//! The system is assembled and solved in **normalized coordinates**
//! `x_hat = (x - center) / scale`, with `center` the midpoint of the bounding box and `scale`
//! the extent of the data rounded to a power of two (so the normalization is exact in floating
//! point).  The fitted function is the same as in the original coordinates (the smoothing
//! parameter is divided by `scale^order` accordingly, and for even orders the `ln(scale)`
//! term of the kernel is a polynomial that the polynomial part absorbs), but the singularity
//! test of the solver is then independent of the units of the data: scaling the coordinates
//! and the values by powers of two scales the results exactly.
//!
//! The accessors [`PolyharmonicSpline::weights`] and [`PolyharmonicSpline::poly_coefficients`]
//! nevertheless return the quantities of the **original coordinates**, obtained from the
//! normalized solution by an exact change of basis, such that
//!
//! ```text
//! s(x) = sum_i w_i phi(|x - x_i|) + sum_j p_j m_j(x)
//! ```
//!
//! with `x`, `x_i` in the caller's coordinates, `phi` as above and `m_j` the monomials of total
//! degree `<= order - 1` in the order of [`PolyharmonicSpline::poly_exponents`].  With
//! `sigma = scale`, `k = order`: `w_i = w_hat_i / sigma^k`; for even `k` the identity
//! `phi(sigma r) = sigma^k phi(r) + sigma^k ln(sigma) r^k` adds the term
//! `-ln(sigma) sum_i w_i |x - x_i|^k` which, by the side conditions `sum_i w_i q(x_i) = 0`
//! (`deg q < k`), is a polynomial of degree `< k` and is moved into the polynomial part, which
//! is then re-expanded from `(x - center) / sigma` to the original monomials.
//!
//! ## Special Cases
//!
//! - **Order 1**: `phi(r) = r` (piecewise linear, no smoothness)
//! - **Order 2**: `phi(r) = r^2 log(r)` (thin-plate spline in 2D)
//! - **Order 3**: `phi(r) = r^3` (cubic polyharmonic)
//! - **Order 4**: `phi(r) = r^4 log(r)` (biharmonic)

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::AugmentedSystem;
use scirs2_core::ndarray::{Array1, Array2};

/// The sign `s` (`-1.0` or `+1.0`) with which the smoothing parameter enters the diagonal of the
/// polyharmonic system, `Phi + s*lambda*I`, for the kernel of the given order.
///
/// The conditionally positive definite polyharmonic kernels are `(-1)^ceil(k/2) r^k` (odd `k`)
/// and `(-1)^(k/2 + 1) r^k log r` (even `k`); the kernels of this module are written without
/// that sign, so `s` is the sign that turns `s*phi` into the conditionally positive definite
/// one: `-1` for `order mod 4` in `{0, 1}` (1, 4, 5, 8, 9, ...), `+1` for `order mod 4` in
/// `{2, 3}` (2, 3, 6, 7, ...).
pub fn smoothing_sign(order: usize) -> f64 {
    if order % 4 <= 1 {
        -1.0
    } else {
        1.0
    }
}

/// Evaluate the polyharmonic kernel function `phi(r)` for a given order.
///
/// - For odd `k`: `phi(r) = r^k`
/// - For even `k`: `phi(r) = r^k * log(r)` (with `phi(0) = 0` by continuity)
#[inline]
fn phi(r: f64, order: usize) -> f64 {
    if r == 0.0 {
        return 0.0;
    }
    let rk = r.powi(order as i32);
    if order.is_multiple_of(2) {
        rk * r.ln()
    } else {
        rk
    }
}

/// Compute Euclidean distance between two points stored as slices.
#[inline]
fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut sq = 0.0;
    for (ai, bi) in a.iter().zip(b.iter()) {
        let d = ai - bi;
        sq += d * d;
    }
    sq.sqrt()
}

/// A polyharmonic spline interpolator for arbitrary-dimension data.
///
/// Given `n` data points in `d` dimensions with scalar values, the
/// polyharmonic spline builds an interpolant (or smoothing approximation)
/// using radial basis functions augmented with a polynomial of degree `<= order - 1`.
///
/// # Examples
///
/// ```rust
/// use scirs2_interpolate::polyharmonic::PolyharmonicSpline;
///
/// // 2D scattered data
/// let points = vec![
///     vec![0.0, 0.0],
///     vec![1.0, 0.0],
///     vec![0.0, 1.0],
///     vec![1.0, 1.0],
/// ];
/// let values = vec![0.0, 1.0, 1.0, 2.0];
///
/// let spline = PolyharmonicSpline::fit(&points, &values, 2, 0.0)
///     .expect("should fit successfully");
///
/// // Evaluate at a query point
/// let result = spline.evaluate(&[0.5, 0.5]).expect("should evaluate");
/// assert!((result - 1.0).abs() < 1e-8);
/// ```
pub struct PolyharmonicSpline {
    /// Data points (n x d) in normalized coordinates, stored row-major.
    points: Vec<Vec<f64>>,
    /// Center of the normalization (midpoint of the bounding box, original coordinates).
    center: Vec<f64>,
    /// Scale of the normalization (a power of two, original units).
    scale: f64,
    /// Dimension of the data.
    dim: usize,
    /// Order of the polyharmonic kernel.
    order: usize,
    /// Data points in the caller's coordinates.
    original_points: Vec<Vec<f64>>,
    /// RBF weights (length n) of the normalized system.
    weights_hat: Vec<f64>,
    /// Polynomial coefficients of the normalized system (monomials of the normalized coordinates).
    poly_hat: Vec<f64>,
    /// RBF weights in the caller's coordinates.
    weights: Vec<f64>,
    /// Polynomial coefficients in the caller's coordinates. Length = number of polynomial terms.
    poly_coeffs: Vec<f64>,
    /// Estimate of the 1-norm condition number of the factored (normalized, scaled) system.
    condition: f64,
}

/// Compute the number of polynomial basis terms for a polynomial of
/// degree `<= deg` in `d` dimensions (i.e., `C(d + deg, deg)`).
fn poly_term_count(dim: usize, deg: usize) -> usize {
    // C(dim + deg, deg) = (dim+deg)! / (dim! * deg!)
    let mut num = 1usize;
    let mut den = 1usize;
    for i in 1..=deg {
        num *= dim + i;
        den *= i;
    }
    num / den
}

/// Evaluate the polynomial basis at a point `x` for total degree `<= deg`.
/// Returns a vector of length `poly_term_count(dim, deg)`.
fn poly_basis(x: &[f64], deg: usize) -> Vec<f64> {
    let dim = x.len();
    let count = poly_term_count(dim, deg);
    let mut basis = Vec::with_capacity(count);

    // We enumerate monomials in graded lexicographic order.
    // For simplicity we use a recursive approach via multi-indices.
    let mut multi_index = vec![0usize; dim];
    loop {
        let total_deg: usize = multi_index.iter().sum();
        if total_deg <= deg {
            let mut val = 1.0;
            for (i, &exp) in multi_index.iter().enumerate() {
                val *= x[i].powi(exp as i32);
            }
            basis.push(val);
        }

        // Increment multi-index (enumerate all with total degree <= deg)
        if !increment_multi_index(&mut multi_index, deg) {
            break;
        }
    }

    basis
}

/// Increment a multi-index in graded lexicographic order, returning false
/// when all indices have been enumerated.
fn increment_multi_index(idx: &mut [usize], max_total: usize) -> bool {
    let d = idx.len();
    if d == 0 {
        return false;
    }

    // Try to increment the last component
    let last = d - 1;
    idx[last] += 1;
    if idx.iter().sum::<usize>() <= max_total {
        return true;
    }

    // Carry: find rightmost non-zero position that can be shifted
    idx[last] = 0;
    for i in (0..last).rev() {
        idx[i] += 1;
        if idx.iter().sum::<usize>() <= max_total {
            return true;
        }
        idx[i] = 0;
    }
    false
}

/// Exponent vectors of the monomials of total degree `<= deg`, in the order of [`poly_basis`].
fn poly_exponents(dim: usize, deg: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut multi_index = vec![0usize; dim];
    loop {
        if multi_index.iter().sum::<usize>() <= deg {
            out.push(multi_index.clone());
        }
        if !increment_multi_index(&mut multi_index, deg) {
            break;
        }
    }
    out
}

type Poly = std::collections::BTreeMap<Vec<usize>, f64>;

fn poly_mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (ea, ca) in a {
        for (eb, cb) in b {
            let e: Vec<usize> = ea.iter().zip(eb.iter()).map(|(x, y)| x + y).collect();
            *out.entry(e).or_insert(0.0) += ca * cb;
        }
    }
    out
}

/// The polynomial `x_d + offset` (times `factor`) in `dim` variables.
fn linear_poly(dim: usize, d: usize, factor: f64, offset: f64) -> Poly {
    let mut p = Poly::new();
    let mut e = vec![0usize; dim];
    e[d] = 1;
    p.insert(e, factor);
    p.insert(vec![0usize; dim], offset);
    p
}

/// Change of basis from the normalized solution (`x_hat = (x - center) / sigma`) to the
/// caller's coordinates; see the module documentation for the formulas.
fn to_original_basis(
    points: &[Vec<f64>],
    center: &[f64],
    sigma: f64,
    order: usize,
    weights_hat: &[f64],
    poly_hat: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let dim = center.len();
    let k = order;
    let weights: Vec<f64> = weights_hat
        .iter()
        .map(|w| w / sigma.powi(k as i32))
        .collect();
    let exps = poly_exponents(dim, k - 1);
    let one = {
        let mut p = Poly::new();
        p.insert(vec![0usize; dim], 1.0);
        p
    };
    let mut total = Poly::new();

    // sum_j p_hat_j prod_d ((x_d - c_d) / sigma)^e_d
    let factors: Vec<Poly> = (0..dim)
        .map(|d| linear_poly(dim, d, 1.0 / sigma, -center[d] / sigma))
        .collect();
    for (j, e) in exps.iter().enumerate() {
        let mut term = one.clone();
        for d in 0..dim {
            for _ in 0..e[d] {
                term = poly_mul(&term, &factors[d]);
            }
        }
        for (ex, c) in term {
            *total.entry(ex).or_insert(0.0) += poly_hat[j] * c;
        }
    }

    // even order: -ln(sigma) sum_i w_i |x - x_i|^k (a polynomial of degree < k)
    if k.is_multiple_of(2) && sigma != 1.0 {
        let half = k / 2;
        let ln_sigma = sigma.ln();
        for (i, xi) in points.iter().enumerate() {
            let mut r2 = Poly::new();
            // indexes several arrays in step; an iterator would not be clearer
            #[allow(clippy::needless_range_loop)]
            for d in 0..dim {
                let lin = linear_poly(dim, d, 1.0, -xi[d]);
                for (ex, c) in poly_mul(&lin, &lin) {
                    *r2.entry(ex).or_insert(0.0) += c;
                }
            }
            let mut power = one.clone();
            for _ in 0..half {
                power = poly_mul(&power, &r2);
            }
            for (ex, c) in power {
                if ex.iter().sum::<usize>() < k {
                    *total.entry(ex).or_insert(0.0) -= ln_sigma * weights[i] * c;
                }
            }
        }
    }

    let poly: Vec<f64> = exps
        .iter()
        .map(|e| total.get(e).copied().unwrap_or(0.0))
        .collect();
    (weights, poly)
}

/// Midpoint of the bounding box and the extent rounded to a power of two (1 for a single
/// point or coincident points).
fn normalization(points: &[Vec<f64>], dim: usize) -> (Vec<f64>, f64) {
    let mut center = vec![0.0; dim];
    let mut extent = 0.0_f64;
    for (k, c) in center.iter_mut().enumerate() {
        let lo = points.iter().fold(f64::INFINITY, |m, p| m.min(p[k]));
        let hi = points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p[k]));
        *c = (lo + hi) / 2.0;
        extent = extent.max(hi - lo);
    }
    let scale = if extent > 0.0 && extent.is_finite() {
        2.0_f64.powi(extent.log2().round() as i32)
    } else {
        1.0
    };
    (center, scale)
}

impl PolyharmonicSpline {
    /// Fit a polyharmonic spline to scattered data.
    ///
    /// # Arguments
    ///
    /// * `points` - Data point coordinates, `n` points each of dimension `d`.
    /// * `values` - Function values at the data points (length `n`).
    /// * `order` - Order of the polyharmonic kernel (`>= 1`).
    ///   - `order = 1`: `phi(r) = r`
    ///   - `order = 2`: `phi(r) = r^2 log(r)` (thin-plate spline)
    ///   - `order = 3`: `phi(r) = r^3`
    /// * `smoothing` - Smoothing parameter `lambda >= 0`. When `0`, exact interpolation is
    ///   performed. Larger values produce smoother results.  The system solved is
    ///   `[[Phi + s*lambda*I, P], [P^T, 0]] [w; c] = [y; 0]` with the sign
    ///   `s = `[`smoothing_sign`]`(order)`: `-1` for the orders 1, 4, 5, 8, 9, ..., `+1` for
    ///   2, 3, 6, 7, ... (see the module documentation).  The data misfit increases with
    ///   `lambda`, the condition number of the system falls, and for `lambda -> infinity` the
    ///   fit tends to the least-squares polynomial of degree `order - 1`.  `lambda` has the
    ///   units of `phi`, i.e. of `length^order`: it is divided by `scale^order` internally
    ///   (see the module documentation on normalization).  Orders 1, 2, 3, 5 equal SciPy's
    ///   `RBFInterpolator` with kernel `linear`, `thin_plate_spline`, `cubic`, `quintic`,
    ///   `degree=order - 1`, `smoothing=lambda`.
    ///
    ///   **Behaviour change:** for the orders 1, 4, 5 (and 8, 9, ...) earlier releases added
    ///   `+lambda*I`, which is anti-smoothing for these kernels; the orders 2, 3, 6, 7 are
    ///   unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `points` is empty
    /// - `points` and `values` have different lengths
    /// - The linear system is numerically singular (duplicate points, too few or too
    ///   degenerate points for the polynomial part): reported as an error, never regularized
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
    pub fn fit(
        points: &[Vec<f64>],
        values: &[f64],
        order: usize,
        smoothing: f64,
    ) -> InterpolateResult<Self> {
        let n = points.len();
        if n == 0 {
            return Err(InterpolateError::InsufficientData(
                "at least one data point is required for polyharmonic spline".to_string(),
            ));
        }
        if n != values.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "points count ({}) must match values count ({})",
                n,
                values.len()
            )));
        }
        if order == 0 {
            return Err(InterpolateError::InvalidValue(
                "order must be >= 1 for polyharmonic spline".to_string(),
            ));
        }

        let dim = points[0].len();
        if dim == 0 {
            return Err(InterpolateError::InvalidValue(
                "point dimension must be >= 1".to_string(),
            ));
        }
        for (i, pt) in points.iter().enumerate() {
            if pt.len() != dim {
                return Err(InterpolateError::DimensionMismatch(format!(
                    "point {} has dimension {} but expected {}",
                    i,
                    pt.len(),
                    dim
                )));
            }
        }

        if !smoothing.is_finite() || smoothing < 0.0 {
            return Err(InterpolateError::InvalidValue(
                "smoothing must be finite and non-negative".to_string(),
            ));
        }
        if points
            .iter()
            .flatten()
            .chain(values.iter())
            .any(|v| !v.is_finite())
        {
            return Err(InterpolateError::InvalidValue(
                "points and values must be finite".to_string(),
            ));
        }

        // Normalized coordinates (exact: midpoint shift and a power-of-two scale)
        let (center, scale) = normalization(points, dim);
        let normalized: Vec<Vec<f64>> = points
            .iter()
            .map(|p| {
                p.iter()
                    .zip(center.iter())
                    .map(|(x, c)| (x - c) / scale)
                    .collect()
            })
            .collect();
        // (K + s_k lambda I) c + P d = y  <=>  (K_hat + s_k lambda / scale^order I) c_hat + P_hat d_hat = y
        let smoothing_hat = smoothing / scale.powi(order as i32);

        // Polynomial degree is order - 1
        let poly_deg = order - 1;
        let m = poly_term_count(dim, poly_deg);

        // Kernel block (n x n) with the regularization on the diagonal
        let mut kernel_block = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let r = euclidean_distance(&normalized[i], &normalized[j]);
                kernel_block[[i, j]] = phi(r, order);
            }
            if smoothing_hat > 0.0 {
                kernel_block[[i, i]] += smoothing_sign(order) * smoothing_hat;
            }
        }

        // Polynomial block (n x m)
        let mut poly_block = Array2::<f64>::zeros((n, m));
        for i in 0..n {
            let basis = poly_basis(&normalized[i], poly_deg);
            for (j, &b) in basis.iter().enumerate() {
                poly_block[[i, j]] = b;
            }
        }

        // Direct solve of [[K + sI, P], [P^T, 0]] [w; c] = [y; 0]; a numerically singular system
        // (duplicate points, too few points for the polynomial, ...) is an error.
        let system = AugmentedSystem::assemble(&kernel_block.view(), &poly_block.view())?;
        let rhs = Array1::from_vec(values.to_vec());
        let (weights, poly_coeffs, condition) =
            system
                .solve_with_condition(&rhs.view())
                .map_err(|e| match e {
                    InterpolateError::NumericalInstability { message } => {
                        InterpolateError::NumericalInstability {
                            message: format!(
                                "polyharmonic spline system cannot be solved: {message}"
                            ),
                        }
                    }
                    other => other,
                })?;

        let weights_hat = weights.to_vec();
        let poly_hat = poly_coeffs.to_vec();
        let (weights_orig, poly_orig) =
            to_original_basis(points, &center, scale, order, &weights_hat, &poly_hat);

        Ok(PolyharmonicSpline {
            points: normalized,
            original_points: points.to_vec(),
            weights_hat,
            poly_hat,
            center,
            scale,
            dim,
            order,
            weights: weights_orig,
            poly_coeffs: poly_orig,
            condition,
        })
    }

    /// Estimate of the 1-norm condition number `‖A‖₁ ‖A⁻¹‖₁` of the system that was factored
    /// at construction (the normalized-coordinate saddle-point system with its power-of-two
    /// scaled polynomial columns, regularization included): the exact value up to 128
    /// unknowns, a lower bound above
    /// ([`norm_estimate`](crate::numerical_stability_modules::norm_estimate)).
    pub fn condition_number(&self) -> f64 {
        self.condition
    }

    /// Create a thin-plate spline interpolator (order = 2).
    ///
    /// This is a convenience method equivalent to `fit(points, values, 2, smoothing)`.
    pub fn thin_plate_spline(
        points: &[Vec<f64>],
        values: &[f64],
        smoothing: f64,
    ) -> InterpolateResult<Self> {
        Self::fit(points, values, 2, smoothing)
    }

    /// Evaluate the polyharmonic spline at a single query point.
    ///
    /// # Errors
    ///
    /// Returns an error if the query point dimension does not match the
    /// data point dimension.
    pub fn evaluate(&self, query: &[f64]) -> InterpolateResult<f64> {
        if query.len() != self.dim {
            return Err(InterpolateError::DimensionMismatch(format!(
                "query dimension ({}) must match data dimension ({})",
                query.len(),
                self.dim
            )));
        }

        let mut result = 0.0;
        let q_hat: Vec<f64> = query
            .iter()
            .zip(self.center.iter())
            .map(|(x, c)| (x - c) / self.scale)
            .collect();
        let query = q_hat.as_slice();

        // RBF contribution
        for (i, pt) in self.points.iter().enumerate() {
            let r = euclidean_distance(query, pt);
            result += self.weights_hat[i] * phi(r, self.order);
        }

        // Polynomial contribution
        let poly_deg = self.order - 1;
        let basis = poly_basis(query, poly_deg);
        for (j, &b) in basis.iter().enumerate() {
            result += self.poly_hat[j] * b;
        }

        Ok(result)
    }

    /// Evaluate the polyharmonic spline at multiple query points.
    ///
    /// Returns a vector of interpolated values, one per query point.
    pub fn evaluate_batch(&self, queries: &[Vec<f64>]) -> InterpolateResult<Vec<f64>> {
        let mut results = Vec::with_capacity(queries.len());
        for q in queries {
            results.push(self.evaluate(q)?);
        }
        Ok(results)
    }

    /// Return the order of the polyharmonic kernel.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Exponent vectors of the monomials `m_j(x) = prod_d x_d^e_d` that the coefficients of
    /// [`poly_coefficients`](Self::poly_coefficients) refer to, in that order.
    pub fn poly_exponents(&self) -> Vec<Vec<usize>> {
        poly_exponents(self.dim, self.order - 1)
    }

    /// Return the dimension of the data points.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return the number of data points.
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Return the RBF weights `w_i` of `s(x) = sum_i w_i phi(|x - x_i|) + sum_j p_j m_j(x)` in
    /// the caller's coordinates (see the module documentation).
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Return the polynomial coefficients `p_j` of the monomials `m_j` (original coordinates,
    /// order of [`poly_exponents`](Self::poly_exponents)); see the module documentation.
    pub fn poly_coefficients(&self) -> &[f64] {
        &self.poly_coeffs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tps_interpolates_exactly() {
        // 2D thin-plate spline should interpolate exactly (smoothing = 0)
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![0.5, 0.5],
        ];
        let values = vec![0.0, 1.0, 2.0, 3.0, 1.5];

        let spline = PolyharmonicSpline::thin_plate_spline(&points, &values, 0.0)
            .expect("test: fit should succeed");

        for (pt, &expected) in points.iter().zip(values.iter()) {
            let val = spline.evaluate(pt).expect("test: evaluate should succeed");
            assert!(
                (val - expected).abs() < 1e-8,
                "TPS should interpolate exactly: expected {}, got {} at {:?}",
                expected,
                val,
                pt
            );
        }
    }

    #[test]
    fn test_tps_smooth_between_points() {
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
        ];
        let values = vec![0.0, 1.0, 1.0, 2.0];

        let spline = PolyharmonicSpline::thin_plate_spline(&points, &values, 0.0)
            .expect("test: fit should succeed");

        // Evaluate at center: for additive data f(x,y) = x + y, should be ~1.0
        let center_val = spline
            .evaluate(&[0.5, 0.5])
            .expect("test: evaluate should succeed");
        assert!(
            (center_val - 1.0).abs() < 1e-6,
            "TPS at center should be ~1.0, got {}",
            center_val
        );
    }

    #[test]
    fn test_regularization_produces_smoother_surface() {
        let points = vec![vec![0.0], vec![0.25], vec![0.5], vec![0.75], vec![1.0]];
        // Add some noise to a linear function
        let values_noisy = vec![0.0, 0.3, 0.45, 0.8, 1.0];

        let spline_exact = PolyharmonicSpline::fit(&points, &values_noisy, 2, 0.0)
            .expect("test: fit should succeed");
        let spline_smooth = PolyharmonicSpline::fit(&points, &values_noisy, 2, 1.0)
            .expect("test: fit should succeed");

        // The smoothed spline should deviate from the exact interpolant
        // at data points (it doesn't interpolate exactly)
        let mut exact_residual = 0.0;
        let mut smooth_residual = 0.0;
        for (pt, &v) in points.iter().zip(values_noisy.iter()) {
            let e = (spline_exact
                .evaluate(pt)
                .expect("test: evaluate should succeed")
                - v)
                .abs();
            let s = (spline_smooth
                .evaluate(pt)
                .expect("test: evaluate should succeed")
                - v)
                .abs();
            exact_residual += e;
            smooth_residual += s;
        }

        // Exact interpolant should have near-zero residual
        assert!(
            exact_residual < 1e-8,
            "exact spline should interpolate exactly"
        );
        // Smooth interpolant should have nonzero residual (smoother)
        assert!(
            smooth_residual > 1e-6,
            "smoothed spline should not interpolate exactly"
        );
    }

    #[test]
    fn test_different_orders_produce_different_results() {
        // Use 1D data to avoid high polynomial term counts.
        // Order k in 1D has poly_deg = k-1, giving k polynomial terms.
        let points: Vec<Vec<f64>> = vec![
            vec![0.0],
            vec![0.2],
            vec![0.4],
            vec![0.6],
            vec![0.8],
            vec![1.0],
        ];
        let values = vec![0.0, 0.3, 0.5, 0.45, 0.8, 1.0];

        let spline_o1 = PolyharmonicSpline::fit(&points, &values, 1, 0.0)
            .expect("test: fit order 1 should succeed");
        let spline_o2 = PolyharmonicSpline::fit(&points, &values, 2, 0.0)
            .expect("test: fit order 2 should succeed");
        let spline_o3 = PolyharmonicSpline::fit(&points, &values, 3, 0.0)
            .expect("test: fit order 3 should succeed");

        let test_pt = vec![0.35];
        let v1 = spline_o1
            .evaluate(&test_pt)
            .expect("test: evaluate should succeed");
        let v2 = spline_o2
            .evaluate(&test_pt)
            .expect("test: evaluate should succeed");
        let v3 = spline_o3
            .evaluate(&test_pt)
            .expect("test: evaluate should succeed");

        // At least two of the three should differ noticeably
        let diff_12 = (v1 - v2).abs();
        let diff_13 = (v1 - v3).abs();
        let diff_23 = (v2 - v3).abs();
        let max_diff = diff_12.max(diff_13).max(diff_23);
        assert!(
            max_diff > 1e-6,
            "different orders should produce different results: v1={}, v2={}, v3={}",
            v1,
            v2,
            v3
        );
    }

    #[test]
    fn test_1d_polyharmonic() {
        // 1D case: should interpolate a simple function
        let points: Vec<Vec<f64>> = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
        let values: Vec<f64> = points.iter().map(|p| p[0] * p[0]).collect();

        let spline =
            PolyharmonicSpline::fit(&points, &values, 3, 0.0).expect("test: fit should succeed");

        // Should interpolate exactly at data points
        for (pt, &expected) in points.iter().zip(values.iter()) {
            let val = spline.evaluate(pt).expect("test: evaluate should succeed");
            assert!(
                (val - expected).abs() < 1e-6,
                "1D polyharmonic should interpolate x^2 exactly at data points"
            );
        }
    }

    #[test]
    fn test_3d_polyharmonic() {
        // 3D case
        let points = vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ];
        // f(x,y,z) = x + y + z
        let values: Vec<f64> = points.iter().map(|p| p[0] + p[1] + p[2]).collect();

        let spline =
            PolyharmonicSpline::fit(&points, &values, 1, 0.0).expect("test: fit should succeed");

        for (pt, &expected) in points.iter().zip(values.iter()) {
            let val = spline.evaluate(pt).expect("test: evaluate should succeed");
            assert!(
                (val - expected).abs() < 1e-6,
                "3D polyharmonic should interpolate linear function exactly"
            );
        }
    }

    #[test]
    fn test_batch_evaluation() {
        let points = vec![vec![0.0], vec![1.0], vec![2.0]];
        let values = vec![0.0, 1.0, 4.0];

        let spline =
            PolyharmonicSpline::fit(&points, &values, 2, 0.0).expect("test: fit should succeed");

        let queries = vec![vec![0.0], vec![1.0], vec![2.0]];
        let results = spline
            .evaluate_batch(&queries)
            .expect("test: batch evaluate should succeed");

        for (res, &expected) in results.iter().zip(values.iter()) {
            assert!(
                (res - expected).abs() < 1e-8,
                "batch evaluation should match single evaluation"
            );
        }
    }

    #[test]
    fn test_error_on_empty_data() {
        let points: Vec<Vec<f64>> = vec![];
        let values: Vec<f64> = vec![];
        let result = PolyharmonicSpline::fit(&points, &values, 2, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_error_on_dimension_mismatch() {
        // Need enough points for order 2 in 2D (poly_deg=1 => 3 poly terms,
        // so system size = n + 3, need n >= 3 for non-singularity)
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
        ];
        let values = vec![0.0, 1.0, 1.0, 2.0];

        let spline =
            PolyharmonicSpline::fit(&points, &values, 2, 0.0).expect("test: fit should succeed");

        // Query with wrong dimension
        let result = spline.evaluate(&[0.5]);
        assert!(result.is_err());
    }

    fn scatter_2d() -> (Vec<Vec<f64>>, Vec<f64>) {
        // 16 well-spread points (enough for the 10 cubic monomials of order 4)
        let points: Vec<Vec<f64>> = (0..16)
            .map(|i| {
                let t = i as f64;
                vec![
                    (0.1 + 0.618_033_988_749_894_8 * t).fract(),
                    (0.3 + 0.414_213_562_373_095_1 * t).fract(),
                ]
            })
            .collect();
        let values: Vec<f64> = points
            .iter()
            .map(|p| 1.0 + p[0] * p[0] - 0.5 * p[0] * p[1] + (2.0_f64 * p[1]).sin())
            .collect();
        (points, values)
    }

    #[test]
    fn test_power_of_two_scaling_gives_exactly_scaled_results() {
        // Scaling the coordinates and the values by powers of two (2^-40, 2^40) must scale the
        // interpolant exactly: the system is solved in normalized coordinates, so the pivot test
        // and the arithmetic do not depend on the units (the old absolute 1e-15 pivot test
        // rejected or distorted such data).
        let (points, values) = scatter_2d();
        let queries = vec![vec![0.4, 0.4], vec![0.1, 0.9], vec![1.3, -0.2]];
        for order in 1..=4 {
            for smoothing in [0.0, 0.1] {
                let base =
                    PolyharmonicSpline::fit(&points, &values, order, smoothing).expect("base fit");
                let base_out = base.evaluate_batch(&queries).expect("base evaluation");
                for (coord_exp, value_exp) in [(-40, -40), (40, 40), (-40, 40), (40, -40)] {
                    let cs = 2.0_f64.powi(coord_exp);
                    let vs = 2.0_f64.powi(value_exp);
                    let scaled_points: Vec<Vec<f64>> = points
                        .iter()
                        .map(|p| p.iter().map(|x| x * cs).collect())
                        .collect();
                    let scaled_values: Vec<f64> = values.iter().map(|v| v * vs).collect();
                    // the smoothing scales like the kernel: s' = s * cs^order
                    let scaled_smoothing = smoothing * cs.powi(order as i32);
                    let scaled = PolyharmonicSpline::fit(
                        &scaled_points,
                        &scaled_values,
                        order,
                        scaled_smoothing,
                    )
                    .unwrap_or_else(|e| panic!("order {order} scale 2^{coord_exp}: {e}"));
                    let scaled_queries: Vec<Vec<f64>> = queries
                        .iter()
                        .map(|p| p.iter().map(|x| x * cs).collect())
                        .collect();
                    let out = scaled.evaluate_batch(&scaled_queries).expect("evaluation");
                    for (o, b) in out.iter().zip(base_out.iter()) {
                        assert_eq!(
                            *o,
                            *b * vs,
                            "order {order} smoothing {smoothing} coordinates 2^{coord_exp} \
                             values 2^{value_exp}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_singular_systems_are_errors() {
        // duplicate point
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        ];
        let values = vec![0.0, 1.0, 1.0, 0.0];
        assert!(PolyharmonicSpline::fit(&points, &values, 2, 0.0).is_err());
        // all points on a line: the affine polynomial block is rank deficient in 2-D
        let line = vec![
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![2.0, 2.0],
            vec![3.0, 3.0],
        ];
        let err = PolyharmonicSpline::fit(&line, &[0.0, 1.0, 2.0, 3.0], 2, 0.0)
            .err()
            .map(|e| format!("{e}"))
            .unwrap_or_default();
        assert!(err.contains("singular"), "unexpected message: {err}");
    }

    /// Rebuild `s(x)` from `weights()`, `poly_coefficients()`, `poly_exponents()` alone.
    fn rebuild(spline: &PolyharmonicSpline, pts: &[Vec<f64>], order: usize, x: &[f64]) -> f64 {
        let mut value = 0.0;
        for (w, p) in spline.weights().iter().zip(pts.iter()) {
            let r = euclidean_distance(x, p);
            let kernel = if r == 0.0 {
                0.0
            } else if order % 2 == 1 {
                r.powi(order as i32)
            } else {
                r.powi(order as i32) * r.ln()
            };
            value += w * kernel;
        }
        for (c, e) in spline
            .poly_coefficients()
            .iter()
            .zip(spline.poly_exponents())
        {
            let mut m = 1.0;
            for (xd, ed) in x.iter().zip(e.iter()) {
                m *= xd.powi(*ed as i32);
            }
            value += c * m;
        }
        value
    }

    #[test]
    fn test_accessors_describe_the_spline_in_original_coordinates() {
        let (base_points, base_values) = scatter_2d();
        let q = vec![0.37, 0.52];
        for order in 1..=4 {
            for (coord_exp, shift) in [(0, 0.0), (-40, 3.0), (40, 3.0), (0, 20.0)] {
                let cs = 2.0_f64.powi(coord_exp);
                // data shifted away from the origin (by `shift` extents) and scaled
                let pts: Vec<Vec<f64>> = base_points
                    .iter()
                    .map(|p| p.iter().map(|x| (x + shift) * cs).collect())
                    .collect();
                let vals: Vec<f64> = base_values
                    .iter()
                    .map(|v| v * 2.0_f64.powi(coord_exp))
                    .collect();
                let spline = PolyharmonicSpline::fit(&pts, &vals, order, 0.0).expect("fit");
                let x: Vec<f64> = q.iter().map(|v| (v + shift) * cs).collect();
                let direct = spline.evaluate(&x).expect("evaluate");
                let rebuilt = rebuild(&spline, &pts, order, &x);
                let scale = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                assert!(
                    (direct - rebuilt).abs() <= 1e-10 * scale,
                    "order {order} scale 2^{coord_exp} shift {shift}: {direct} vs {rebuilt}"
                );
            }
        }
    }
}
