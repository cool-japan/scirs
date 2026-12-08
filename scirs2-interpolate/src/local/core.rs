//! The one implementation of the local weighted polynomial fit.
//!
//! Moving least squares ([`MovingLeastSquares`](super::mls::MovingLeastSquares)), local polynomial
//! regression ([`LocalPolynomialRegression`](super::polynomial::LocalPolynomialRegression)) and
//! their parallel forms in [`crate::parallel`] all call the functions of this module, so a given
//! configuration gives bit-identical values whichever model computes it.
//!
//! # Definition
//!
//! At a query point `q` with bandwidth `h`, `d_i = |x_i - q|` (Euclidean) and `r_i = d_i / h`:
//!
//! * **neighbourhood**: the `max_points` nearest points (`max_points = 0` is an error), or, without
//!   `max_points`, every point of the support of the weight: `d_i <= h` for the compactly
//!   supported weights (`WendlandC2`, `CubicSpline`), all points for `Gaussian` and
//!   `InverseDistance`.  Points are ordered by `(distance, index)`;
//! * **weights** `w_i = w(r_i)` of [`local_weight`]; a point of weight `0` carries no information
//!   and is dropped; a negative, NaN or infinite weight is an error;
//! * **basis** in the scaled local coordinates `u = (x - q) / h`:
//!   `[1]`, `[1, u_j]`, `[1, u_j, u_j u_k (j <= k)]`;
//! * **fit** `c = argmin_c sum_i w_i (p(u_i)^T c - f_i)^2` by Householder QR of the row-scaled
//!   design matrix `sqrt(w_i) p(u_i)` (no normal equations); the value at the query point is
//!   `c_0`.
//!
//! Only `r_i` and `u_i` enter, so scaling the coordinates and the bandwidth by one factor (for
//! example `2^-30` or `2^30`) gives the identical value.  The rank decision of the QR is relative
//! to the norm of each column, so it does not depend on the units either.  A rank deficient local
//! system (fewer points of positive weight than coefficients, collinear neighbours, ...) is an
//! error: no mean, zero or regularised value is substituted, and no diagonal term is added.

use scirs2_core::ndarray::{ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use super::mls::{PolynomialBasis, WeightFunction};
use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::norm_estimate::power_of_two_at_most;

/// A constant of the weight formulas in the float type `F` (exact for `f32` and `f64`).
fn weight_constant<F: Float + FromPrimitive>(value: f64) -> F {
    F::from_f64(value).unwrap_or_else(F::nan)
}

/// The documented weight of the *scaled* distance `r = d / h` (`d` the distance to the query
/// point, `h` the bandwidth), see [`WeightFunction`]:
///
/// * `Gaussian`: `exp(-r^2)`,
/// * `WendlandC2`: `(1 - r)^4 (4 r + 1)` for `r < 1`, `0` otherwise,
/// * `InverseDistance`: `1 / (epsilon + r^2)`; `epsilon` is the *dimensionless* parameter of the
///   model (default `1e-10`), so the weight does not depend on the unit of the coordinates,
/// * `CubicSpline`: the cubic B-spline kernel with support radius `h`: `2/3 - 4 r^2 + 4 r^3`
///   for `r <= 1/2`, `4 (1 - r)^3 / 3` for `1/2 < r < 1`, `0` otherwise (continuous, positive
///   inside the support, `w(0) = 2/3`, `w(1/2) = 1/6`; its translates by `h/2` sum to one).
///
/// Every weight is a function of `r` (and the dimensionless `epsilon`) alone.
pub(crate) fn local_weight<F: Float + FromPrimitive>(
    r: F,
    weight_fn: WeightFunction,
    epsilon: F,
) -> F {
    match weight_fn {
        WeightFunction::Gaussian => (-r * r).exp(),
        WeightFunction::WendlandC2 => {
            if r < F::one() {
                let t = F::one() - r;
                t.powi(4) * (weight_constant::<F>(4.0) * r + F::one())
            } else {
                F::zero()
            }
        }
        WeightFunction::InverseDistance => F::one() / (epsilon + r * r),
        WeightFunction::CubicSpline => {
            if r <= weight_constant::<F>(0.5) {
                let r2 = r * r;
                let r3 = r2 * r;
                weight_constant::<F>(2.0 / 3.0) - weight_constant::<F>(4.0) * r2
                    + weight_constant::<F>(4.0) * r3
            } else if r < F::one() {
                let t = F::one() - r;
                weight_constant::<F>(4.0 / 3.0) * t.powi(3)
            } else {
                F::zero()
            }
        }
    }
}

/// Number of coefficients of the local polynomial of `basis` in `n_dims` dimensions.
pub(crate) fn basis_len(basis: PolynomialBasis, n_dims: usize) -> usize {
    match basis {
        PolynomialBasis::Constant => 1,
        PolynomialBasis::Linear => n_dims + 1,
        PolynomialBasis::Quadratic => ((n_dims + 1) * (n_dims + 2)) / 2,
    }
}

/// Validates the data and the bandwidth of a local regression model.
pub(crate) fn validate_problem<F: Float>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    bandwidth: F,
    what: &str,
) -> InterpolateResult<()> {
    if points.nrows() != values.len() {
        return Err(InterpolateError::DimensionMismatch(
            "Number of points must match number of values".to_string(),
        ));
    }
    if points.nrows() < 2 {
        return Err(InterpolateError::InvalidValue(format!(
            "At least 2 points are required for {what}"
        )));
    }
    if points.ncols() == 0 {
        return Err(InterpolateError::InvalidValue(
            "Points must have at least one coordinate".to_string(),
        ));
    }
    if !(bandwidth.is_finite() && bandwidth > F::zero()) {
        return Err(InterpolateError::InvalidValue(
            "Bandwidth parameter must be positive and finite".to_string(),
        ));
    }
    if points.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidValue(
            "Point coordinates must be finite (NaN or infinity found)".to_string(),
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidValue(
            "Values must be finite (NaN or infinity found)".to_string(),
        ));
    }
    Ok(())
}

/// Validates a query point: dimension and finiteness.
pub(crate) fn check_query<F: Float>(query: &[F], n_dims: usize) -> InterpolateResult<()> {
    if query.len() != n_dims {
        return Err(InterpolateError::DimensionMismatch(
            "Query point dimension must match training points".to_string(),
        ));
    }
    if query.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::InvalidValue(
            "Query coordinates must be finite (NaN or infinity found)".to_string(),
        ));
    }
    Ok(())
}

/// The error for `max_points = 0`.
pub(crate) fn zero_max_points_error() -> InterpolateError {
    InterpolateError::InvalidParameter {
        parameter: "max_points".to_string(),
        expected: "at least 1".to_string(),
        actual: "0".to_string(),
        context: "local polynomial fit".to_string(),
    }
}

/// The neighbourhood of a query point (see the module documentation) by exhaustive search:
/// `(index, distance)` ordered by `(distance, index)`, identical, bit for bit (the distance is
/// `sqrt(sum_k (x_k - q_k)^2)` in coordinate order), to the answer of the k-d tree used by the
/// parallel models.  `exclude` removes one data point (leave-one-out).
pub(crate) fn neighbours<F: Float>(
    points: &ArrayView2<F>,
    query: &[F],
    max_points: Option<usize>,
    weight_fn: WeightFunction,
    bandwidth: F,
    exclude: Option<usize>,
) -> InterpolateResult<Vec<(usize, F)>> {
    check_query(query, points.ncols())?;
    if max_points == Some(0) {
        return Err(zero_max_points_error());
    }
    let mut found: Vec<(usize, F)> = Vec::with_capacity(points.nrows());
    for i in 0..points.nrows() {
        if Some(i) == exclude {
            continue;
        }
        let row = points.row(i);
        let mut acc = F::zero();
        for (k, q) in query.iter().enumerate() {
            let diff = row[k] - *q;
            acc = acc + diff * diff;
        }
        found.push((i, acc.sqrt()));
    }
    found.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    match max_points {
        Some(m) => found.truncate(m),
        None => {
            if matches!(
                weight_fn,
                WeightFunction::WendlandC2 | WeightFunction::CubicSpline
            ) {
                found.retain(|&(_, d)| d <= bandwidth);
            }
        }
    }
    Ok(found)
}

/// A local weighted polynomial fit (see the module documentation).
#[derive(Debug, Clone)]
pub(crate) struct LocalFit<F> {
    n_dims: usize,
    basis: PolynomialBasis,
    bandwidth: F,
    /// number of points of positive weight
    m: usize,
    /// number of coefficients
    p: usize,
    /// design rows `p(u_i)` (row-major `m x p`)
    design: Vec<F>,
    /// normalised values `g_i = f_i / unit - pivot` (see [`local_fit`])
    f: Vec<F>,
    /// weights `w_i > 0`
    w: Vec<F>,
    /// upper triangular factor of the row-scaled design matrix (row-major `p x p`)
    r: Vec<F>,
    /// coefficients of the fit to the normalised values, in the scaled coordinates
    /// `u = (x - q) / h`
    coefficients: Vec<F>,
    /// the power of two the values are divided by
    unit: F,
    /// the value (divided by `unit`) that is subtracted from all of them
    pivot: F,
}

/// Regression diagnostics of a [`LocalFit`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Diagnostics<F> {
    /// standard error of the fitted value (NaN when it is not estimable)
    pub std_error: F,
    /// trace of the local hat matrix
    pub effective_df: F,
    /// weighted `R^2` (NaN when the weighted values do not vary)
    pub r_squared: F,
}

impl<F: Float + FromPrimitive + Debug> LocalFit<F> {
    /// A quantity of the normalised fit in the units of the data.
    ///
    /// # Errors
    ///
    /// `Overflow` when it exceeds the range of the type (NaN, "not estimable", is passed on).
    fn in_data_units(&self, normalised: F, what: &str) -> InterpolateResult<F> {
        let v = normalised * self.unit;
        if v.is_infinite() {
            Err(InterpolateError::overflow(format!(
                "{what} of the local fit is not representable in the floating-point type"
            )))
        } else {
            Ok(v)
        }
    }

    /// The fitted value at the query point (`c_0`).
    ///
    /// # Errors
    ///
    /// `Overflow` when the value exceeds the range of the type.
    pub(crate) fn value(&self) -> InterpolateResult<F> {
        self.in_data_units(self.pivot + self.coefficients[0], "the value")
    }

    /// The coefficients in the units of the data, as monomial coefficients of `t = x - q`: the
    /// constant `c_0`, the linear terms `c_j / h`, the quadratic terms `c_jk / h^2`.
    ///
    /// A linear or quadratic coefficient that exceeds the range of the type is `±∞`: a slope
    /// can be beyond the range while the fitted value and its standard error are ordinary
    /// numbers (values from `-3e38` to `3e38` over a unit interval in single precision), and
    /// the fit is not refused for a by-product.  The constant is the fitted value, whose
    /// overflow [`value`](Self::value) reports as an error.
    pub(crate) fn coefficients(&self) -> Vec<F> {
        let linear_end = 1 + if self.basis == PolynomialBasis::Constant {
            0
        } else {
            self.n_dims
        };
        self.coefficients
            .iter()
            .enumerate()
            .map(|(k, &c)| {
                if k == 0 {
                    (self.pivot + c) * self.unit
                } else if k < linear_end {
                    c / self.bandwidth * self.unit
                } else {
                    c / self.bandwidth / self.bandwidth * self.unit
                }
            })
            .collect()
    }

    /// Back substitution `R g = y`.
    fn solve_r(&self, y: &[F]) -> Vec<F> {
        let p = self.p;
        let mut g = vec![F::zero(); p];
        for j in (0..p).rev() {
            let mut s = y[j];
            // indexes several arrays in step; an iterator would not be clearer
            #[allow(clippy::needless_range_loop)]
            for k in (j + 1)..p {
                s = s - self.r[j * p + k] * g[k];
            }
            g[j] = s / self.r[j * p + j];
        }
        g
    }

    /// Design row `d_i`.
    fn row(&self, i: usize) -> &[F] {
        &self.design[i * self.p..(i + 1) * self.p]
    }

    /// The fit without point `i`: `(q_i, r_i)` with `q_i = w_i d_i' N_(-i)^-1 d_i`
    /// (`N_(-i) = N - w_i d_i d_i'`) and the leave-one-out residual `r_i = f_i - d_i' c_(-i)`.
    /// `None` when the remaining points do not determine the polynomial (the leverage of the
    /// point is one).
    ///
    /// By the Sherman-Morrison formula `1 - h_i = 1 / (1 + q_i)` and `e_i = r_i (1 - h_i)`:
    /// this is how the quantities of a point of large leverage are obtained without the
    /// cancellation in `1 - h_i` and in `f_i - d_i' c`.
    fn without(&self, i: usize) -> Option<(F, F)> {
        let (m, p) = (self.m, self.p);
        if m <= p {
            return None;
        }
        let mut a = Vec::with_capacity((m - 1) * p);
        let mut b = Vec::with_capacity(m - 1);
        for k in (0..m).filter(|&k| k != i) {
            let sw = self.w[k].sqrt();
            a.extend(self.row(k).iter().map(|&v| sw * v));
            b.push(sw * self.f[k]);
        }
        let (r, c) = householder_least_squares(&mut a, &mut b, m - 1, p).ok()?;
        let d = self.row(i);
        let sw = self.w[i].sqrt();
        let scaled: Vec<F> = d.iter().map(|&v| sw * v).collect();
        let z = forward_substitution(&r, p, &scaled);
        let q = z.iter().fold(F::zero(), |acc, &v| acc + v * v);
        let fitted = d
            .iter()
            .zip(c.iter())
            .fold(F::zero(), |acc, (&dk, &ck)| acc + dk * ck);
        let loo = self.f[i] - fitted;
        if q.is_finite() && loo.is_finite() {
            Some((q, loo))
        } else {
            None
        }
    }

    /// The standard error, effective degrees of freedom and `R^2` of the fit.
    ///
    /// With `m` points of positive weight, `p` coefficients, the design rows `d_i`, the
    /// residuals `e_i = f_i - d_i' c`, `N = X'WX = R'R`, `g = N^-1 e_0`, the leverages
    /// `h_i = w_i d_i' N^-1 d_i` and the weights of the smoother `l_i = w_i (g . d_i)` (the
    /// fitted value is `sum_i l_i f_i`):
    ///
    /// * `effective_df = sum_i h_i` (the trace of the local hat matrix, `p` for a full rank
    ///   fit);
    /// * `std_error = sqrt(s2 * sum_i l_i^2)` with `s2 = sum_i w_i e_i^2 / sum_i w_i (1 - h_i)`:
    ///   the standard error of a local polynomial fit to data with independent errors of one
    ///   variance, which `s2` estimates without bias when the local polynomial model holds
    ///   (the kernel weights are *not* treated as inverse variances).  With all weights equal
    ///   this is the textbook `sqrt(ssr / (m - p) * (N^-1)_00)`;
    /// * with `robust`, the HC3 sandwich estimator `sqrt(sum_i (l_i e_i / (1 - h_i))^2)`, which
    ///   does not assume one variance (`e_i / (1 - h_i)` is the leave-one-out residual);
    /// * both are NaN when `m = p` (no residual degrees of freedom), the robust one also when a
    ///   leverage is one (a point the fit cannot do without), the first one also when
    ///   `sum_i w_i (1 - h_i)` is not positive;
    /// * `r_squared = 1 - ssr / sst`, `ssr = sum w_i e_i^2`, `sst = sum w_i (f_i - fbar_w)^2`
    ///   around the weighted mean.  It is NaN when the values do not vary beyond their own
    ///   rounding: when `sst <= (4 eps)^2 sum w_i f_i^2`, i.e. when the weighted root mean
    ///   square deviation is below four rounding errors of the size of the values.  The
    ///   residuals carry the rounding error of the values, so just above that threshold
    ///   `r_squared` is good to a few percent only; its error falls like
    ///   `(eps |f| / deviation)^2`.
    ///
    /// For a point with `h_i > 1/2` the quantities `1 - h_i` and `e_i` are taken from the fit
    /// without that point ([`without`](Self::without)), so that a leverage close to one (an
    /// inverse-distance weight with the query on a data point) costs no digits.
    ///
    /// Everything is computed from the fit to the normalised values (see [`local_fit`]): the
    /// values divided by a power of two near their largest magnitude, minus one of them.  So
    /// neither the unit of the data (values around `1e-170` or `1e300`, `1e-20` or `1e37` in
    /// single precision) nor a large common offset costs the result: scaling the values by a
    /// power of two scales `std_error` exactly and leaves `r_squared` unchanged, and data
    /// that are whole numbers on top of an offset of `1e15` have the standard error of the
    /// same data without the offset.
    ///
    /// # Errors
    ///
    /// `Overflow` when the standard error exceeds the range of the type.
    pub(crate) fn diagnostics(&self, robust: bool) -> InterpolateResult<Diagnostics<F>> {
        let (m, p) = (self.m, self.p);
        let half = F::one() / (F::one() + F::one());
        let mut e0 = vec![F::zero(); p];
        e0[0] = F::one();
        let g = self.solve_r(&forward_substitution(&self.r, p, &e0));

        let mut ssr = F::zero();
        let mut wsum = F::zero();
        // sums of the normalised values and of (f_i / unit)^2
        let mut wg = F::zero();
        let mut wff = F::zero();
        let mut edf = F::zero();
        // sum_i w_i (1 - h_i), sum_i l_i^2, sum_i (l_i e_i / (1 - h_i))^2
        let mut residual_weight = F::zero();
        let mut smoother_sq = F::zero();
        let mut sandwich = F::zero();
        let mut sandwich_defined = true;
        // work space of the forward substitutions (one per neighbour: no allocation in the loop)
        let mut scaled = vec![F::zero(); p];
        let mut z = vec![F::zero(); p];
        for i in 0..m {
            let d = self.row(i);
            let (wi, fi) = (self.w[i], self.f[i]);
            let sw = wi.sqrt();
            for (s, &v) in scaled.iter_mut().zip(d.iter()) {
                *s = sw * v;
            }
            forward_substitution_into(&self.r, p, &scaled, &mut z);
            let h = z.iter().fold(F::zero(), |acc, &v| acc + v * v);
            edf = edf + h;
            let gd = d
                .iter()
                .zip(g.iter())
                .fold(F::zero(), |acc, (&dk, &gk)| acc + dk * gk);
            let l = wi * gd;
            smoother_sq = smoother_sq + l * l;

            let direct_residual = || {
                let fitted = d
                    .iter()
                    .zip(self.coefficients.iter())
                    .fold(F::zero(), |acc, (&dk, &ck)| acc + dk * ck);
                fi - fitted
            };
            // residual, 1 - h_i, leave-one-out residual
            let (e, one_minus_h, loo) = if h <= half {
                let e = direct_residual();
                (e, F::one() - h, Some(e / (F::one() - h)))
            } else {
                match self.without(i) {
                    Some((q, loo)) => {
                        let one_minus_h = F::one() / (F::one() + q);
                        (loo * one_minus_h, one_minus_h, Some(loo))
                    }
                    None => (direct_residual(), F::zero(), None),
                }
            };
            ssr = ssr + wi * e * e;
            residual_weight = residual_weight + wi * one_minus_h;
            match loo {
                Some(r) => {
                    let term = l * r;
                    sandwich = sandwich + term * term;
                }
                None => sandwich_defined = false,
            }
            wsum = wsum + wi;
            wg = wg + wi * fi;
            let scaled = fi + self.pivot;
            wff = wff + wi * scaled * scaled;
        }

        let gbar = wg / wsum;
        let mut sst = F::zero();
        for (&g, &wi) in self.f.iter().zip(self.w.iter()) {
            let dev = g - gbar;
            sst = sst + wi * dev * dev;
        }
        let four_eps = (F::one() + F::one() + F::one() + F::one()) * F::epsilon();
        let r_squared = if sst > four_eps * four_eps * wff {
            F::one() - ssr / sst
        } else {
            F::nan()
        };

        let std_error = if m <= p {
            F::nan()
        } else if robust {
            if sandwich_defined {
                sandwich.sqrt()
            } else {
                F::nan()
            }
        } else if residual_weight > F::zero() {
            (ssr / residual_weight * smoother_sq).sqrt()
        } else {
            F::nan()
        };
        Ok(Diagnostics {
            std_error: self.in_data_units(std_error, "the standard error")?,
            effective_df: edf,
            r_squared,
        })
    }
}

/// Forward substitution `R^T z = v` for the upper triangular `R` (row-major `p x p`).
fn forward_substitution<F: Float>(r: &[F], p: usize, v: &[F]) -> Vec<F> {
    let mut z = vec![F::zero(); p];
    forward_substitution_into(r, p, v, &mut z);
    z
}

/// [`forward_substitution`] into the work space `z` (length `p`).
fn forward_substitution_into<F: Float>(r: &[F], p: usize, v: &[F], z: &mut [F]) {
    for j in 0..p {
        let mut s = v[j];
        // indexes several arrays in step; an iterator would not be clearer
        #[allow(clippy::needless_range_loop)]
        for k in 0..j {
            s = s - r[k * p + j] * z[k];
        }
        z[j] = s / r[j * p + j];
    }
}

/// Fits the local polynomial to `neighbours` (the result of [`neighbours`] or of the k-d tree
/// search with the same rule); see the module documentation.
///
/// The polynomial is fitted to the normalised values `g_i = f_i / unit - pivot`: `unit` is the
/// largest power of two that does not exceed the largest `|f_i|` of the neighbourhood, and
/// `pivot` the value (divided by `unit`) of the neighbour of the largest weight.  The basis
/// contains the constant, so the fit to `a f + b` is `a` times the fit to `f` plus `b`: the
/// fitted value is `(pivot + c_0) unit` and the residuals are those of the normalised fit times
/// `unit`.  Dividing by a power of two is exact, so values near the ends of the range of the
/// type (whose squares do not exist) are fitted like any others; subtracting the pivot is
/// exact for values within a factor two of it, so the fit of data with a large common offset
/// sees the differences and not the offset.
///
/// # Errors
///
/// `ComputationError` when the weighted design matrix is rank deficient (too few neighbours
/// with a positive weight for the basis, collinear neighbours) or a weight is negative or not
/// finite; the failure is reported, no value is substituted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn local_fit<F: Float + FromPrimitive + Debug>(
    neighbours: &[(usize, F)],
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    query: &[F],
    bandwidth: F,
    weight_fn: WeightFunction,
    epsilon: F,
    basis: PolynomialBasis,
) -> InterpolateResult<LocalFit<F>> {
    let n_dims = query.len();
    let p = basis_len(basis, n_dims);
    let mut design: Vec<F> = Vec::with_capacity(neighbours.len() * p);
    let mut f: Vec<F> = Vec::with_capacity(neighbours.len());
    let mut w: Vec<F> = Vec::with_capacity(neighbours.len());
    for &(idx, dist) in neighbours {
        let weight = local_weight(dist / bandwidth, weight_fn, epsilon);
        if weight.is_nan() || weight < F::zero() || !weight.is_finite() {
            return Err(InterpolateError::ComputationError(format!(
                "local fit: the weight {weight:?} of neighbour {idx} is negative or not finite"
            )));
        }
        if weight == F::zero() {
            continue;
        }
        let x = points.row(idx);
        let u: Vec<F> = (0..n_dims).map(|j| (x[j] - query[j]) / bandwidth).collect();
        design.push(F::one());
        if basis != PolynomialBasis::Constant {
            design.extend_from_slice(&u);
        }
        if basis == PolynomialBasis::Quadratic {
            for j in 0..n_dims {
                for k in j..n_dims {
                    design.push(u[j] * u[k]);
                }
            }
        }
        f.push(values[idx]);
        w.push(weight);
    }
    let m = w.len();
    // normalised values: divided by a power of two, minus the value of the largest weight
    let largest = f.iter().fold(F::zero(), |acc, &v| acc.max(v.abs()));
    let unit = if largest > F::zero() && largest.is_finite() {
        power_of_two_at_most(largest)
    } else {
        F::one()
    };
    let mut heaviest = 0;
    for i in 1..m {
        if w[i] > w[heaviest] {
            heaviest = i;
        }
    }
    let pivot = f.get(heaviest).map_or_else(F::zero, |&v| v / unit);
    for v in f.iter_mut() {
        *v = *v / unit - pivot;
    }
    // row-scaled system sqrt(w) [design | g]
    let mut a = vec![F::zero(); m * p];
    let mut b = vec![F::zero(); m];
    for i in 0..m {
        let sw = w[i].sqrt();
        for k in 0..p {
            a[i * p + k] = sw * design[i * p + k];
        }
        b[i] = sw * f[i];
    }
    let (r, coefficients) = householder_least_squares(&mut a, &mut b, m, p)?;
    Ok(LocalFit {
        n_dims,
        basis,
        bandwidth,
        m,
        p,
        design,
        f,
        w,
        r,
        coefficients,
        unit,
        pivot,
    })
}

/// Value at `query` of the weighted least-squares polynomial fitted to `neighbours`
/// (see [`local_fit`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn local_polynomial_value<F: Float + FromPrimitive + Debug>(
    neighbours: &[(usize, F)],
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    query: &[F],
    bandwidth: F,
    weight_fn: WeightFunction,
    epsilon: F,
    basis: PolynomialBasis,
) -> InterpolateResult<F> {
    local_fit(
        neighbours, points, values, query, bandwidth, weight_fn, epsilon, basis,
    )
    .and_then(|fit| fit.value())
}

/// Mean squared leave-one-out error of the local fit over all data points: for every `i` the fit
/// of the same configuration to all points but `i`, evaluated at `x_i`.
///
/// # Errors
///
/// A leave-one-out fit that fails, and `Overflow` when the mean square exceeds the range of
/// the type (values above the square root of its largest number).
#[allow(clippy::too_many_arguments)]
pub(crate) fn leave_one_out_score<F: Float + FromPrimitive + Debug>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    bandwidth: F,
    weight_fn: WeightFunction,
    epsilon: F,
    basis: PolynomialBasis,
    max_points: Option<usize>,
) -> InterpolateResult<F> {
    let (score, unit) = leave_one_out_score_scaled(
        points, values, bandwidth, weight_fn, epsilon, basis, max_points,
    )?;
    let in_data_units = score * unit * unit;
    if in_data_units.is_infinite() {
        return Err(InterpolateError::overflow(
            "the leave-one-out score (a mean square of the values) is not representable in the \
             floating-point type",
        ));
    }
    Ok(in_data_units)
}

/// [`leave_one_out_score`] as `(score, unit)`: the mean squared leave-one-out error of the
/// values divided by `unit`, the largest power of two that does not exceed the largest
/// `|f_i|`.  The score in the units of the data is `score · unit²`; the scaled one exists for
/// values of any size and is what bandwidths are compared by.
#[allow(clippy::too_many_arguments)]
pub(crate) fn leave_one_out_score_scaled<F: Float + FromPrimitive + Debug>(
    points: &ArrayView2<F>,
    values: &ArrayView1<F>,
    bandwidth: F,
    weight_fn: WeightFunction,
    epsilon: F,
    basis: PolynomialBasis,
    max_points: Option<usize>,
) -> InterpolateResult<(F, F)> {
    let n = points.nrows();
    let largest = values.iter().fold(F::zero(), |acc, &v| acc.max(v.abs()));
    let unit = if largest > F::zero() && largest.is_finite() {
        power_of_two_at_most(largest)
    } else {
        F::one()
    };
    let mut total = F::zero();
    for i in 0..n {
        let query: Vec<F> = points.row(i).to_vec();
        let found = neighbours(points, &query, max_points, weight_fn, bandwidth, Some(i))?;
        let value = local_polynomial_value(
            &found, points, values, &query, bandwidth, weight_fn, epsilon, basis,
        )
        .map_err(|e| match e {
            InterpolateError::Overflow { .. } => e,
            other => InterpolateError::ComputationError(format!(
                "leave-one-out fit without point {i} (bandwidth {bandwidth:?}): {other}"
            )),
        })?;
        let err = value / unit - values[i] / unit;
        total = total + err * err;
    }
    Ok((total / F::from(n).unwrap_or_else(F::nan), unit))
}

/// Householder QR least squares of the row-major `m x p` system `a c = b`; returns the upper
/// triangular factor `R` (row-major `p x p`) and the coefficients `c`.  `a` and `b` are
/// overwritten.
fn householder_least_squares<F: Float>(
    a: &mut [F],
    b: &mut [F],
    m: usize,
    p: usize,
) -> InterpolateResult<(Vec<F>, Vec<F>)> {
    let rank_error = |detail: String| {
        InterpolateError::ComputationError(format!(
            "local fit: the weighted design matrix is rank deficient ({detail}); {m} neighbours \
             of positive weight, {p} coefficients"
        ))
    };
    if m < p {
        return Err(rank_error("fewer neighbours than coefficients".to_string()));
    }
    // a column is rank deficient when its remaining norm is below m * eps times its norm
    // before the elimination
    let mut original_norm = vec![F::zero(); p];
    for (j, norm) in original_norm.iter_mut().enumerate() {
        let mut s = F::zero();
        for i in 0..m {
            s = s + a[i * p + j] * a[i * p + j];
        }
        *norm = s.sqrt();
    }
    let size = F::from(m).unwrap_or_else(F::one);
    for j in 0..p {
        let mut s = F::zero();
        for i in j..m {
            s = s + a[i * p + j] * a[i * p + j];
        }
        let norm = s.sqrt();
        let tol = size * F::epsilon() * original_norm[j];
        if norm.is_nan() || norm <= tol {
            return Err(rank_error(format!("column {j} is numerically dependent")));
        }
        let x0 = a[j * p + j];
        let alpha = if x0 >= F::zero() { -norm } else { norm };
        // v = x - alpha e_0, stored in column j below and on the diagonal
        let v0 = x0 - alpha;
        let mut vnorm2 = v0 * v0;
        for i in (j + 1)..m {
            vnorm2 = vnorm2 + a[i * p + j] * a[i * p + j];
        }
        if vnorm2 > F::zero() {
            let two = F::one() + F::one();
            let coeff = |dot: F| two * dot / vnorm2;
            // apply H = I - 2 v v^T / (v^T v) to the remaining columns and to b
            for c in (j + 1)..p {
                let mut dot = v0 * a[j * p + c];
                for i in (j + 1)..m {
                    dot = dot + a[i * p + j] * a[i * p + c];
                }
                let f = coeff(dot);
                a[j * p + c] = a[j * p + c] - f * v0;
                for i in (j + 1)..m {
                    a[i * p + c] = a[i * p + c] - f * a[i * p + j];
                }
            }
            let mut dot = v0 * b[j];
            for i in (j + 1)..m {
                dot = dot + a[i * p + j] * b[i];
            }
            let f = coeff(dot);
            b[j] = b[j] - f * v0;
            for i in (j + 1)..m {
                b[i] = b[i] - f * a[i * p + j];
            }
        }
        a[j * p + j] = alpha;
        for i in (j + 1)..m {
            a[i * p + j] = F::zero();
        }
    }
    // R is the leading p x p block; back substitution R c = (Q^T b)[..p]
    let mut r = vec![F::zero(); p * p];
    for j in 0..p {
        for k in j..p {
            r[j * p + k] = a[j * p + k];
        }
    }
    let mut c = vec![F::zero(); p];
    for j in (0..p).rev() {
        let mut s = b[j];
        for k in (j + 1)..p {
            s = s - r[j * p + k] * c[k];
        }
        c[j] = s / r[j * p + j];
    }
    Ok((r, c))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [WeightFunction; 4] = [
        WeightFunction::Gaussian,
        WeightFunction::WendlandC2,
        WeightFunction::InverseDistance,
        WeightFunction::CubicSpline,
    ];

    #[test]
    fn cubic_spline_is_the_cubic_b_spline_kernel() {
        let w = |r: f64| local_weight(r, WeightFunction::CubicSpline, 1e-10);
        assert_eq!(w(0.0), 2.0 / 3.0);
        assert!((w(0.5) - 1.0 / 6.0).abs() < 1e-16);
        assert_eq!(w(1.0), 0.0);
        assert_eq!(w(1.5), 0.0);
        // continuity at r = 1/2 (the two branches meet) and positivity inside the support
        let below = local_weight(0.5_f64, WeightFunction::CubicSpline, 0.0);
        let above = local_weight(0.5_f64 + 1e-15, WeightFunction::CubicSpline, 0.0);
        assert!((below - above).abs() < 1e-14);
        for k in 0..1000 {
            let r = f64::from(k) / 1000.0;
            assert!(w(r) > 0.0, "w({r}) = {}", w(r));
        }
        // the translates of the B-spline by h/2 sum to one (partition of unity)
        for k in 0..50 {
            let s = f64::from(k) / 100.0;
            let total: f64 = (-2..=2).map(|j| w((s + f64::from(j) / 2.0).abs())).sum();
            assert!((total - 1.0).abs() < 1e-15, "s = {s}: {total}");
        }
    }

    #[test]
    fn weights_depend_on_the_scaled_distance_only_and_are_non_negative() {
        for kind in KINDS {
            for k in 0..400 {
                let r = f64::from(k) / 200.0;
                let w = local_weight(r, kind, 1e-10);
                assert!(w >= 0.0 && w.is_finite(), "{kind:?} r = {r}: {w}");
            }
        }
    }

    #[test]
    fn rank_deficient_systems_are_errors() {
        // three collinear points in 2-D cannot determine a plane
        let points =
            ArrayView2::from_shape((3, 2), &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0]).expect("shape");
        let values = ArrayView1::from(&[0.0, 1.0, 2.0]);
        let found = neighbours(
            &points,
            &[0.5, 0.5],
            None,
            WeightFunction::Gaussian,
            1.0,
            None,
        )
        .expect("neighbours");
        let result = local_polynomial_value(
            &found,
            &points,
            &values,
            &[0.5, 0.5],
            1.0,
            WeightFunction::Gaussian,
            1e-10,
            PolynomialBasis::Linear,
        );
        assert!(result.is_err(), "collinear points: {result:?}");
    }
}
