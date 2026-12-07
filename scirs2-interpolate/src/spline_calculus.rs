//! Spline calculus: derivatives, integrals, antiderivatives, and root-finding
//!
//! This module provides advanced calculus operations on cubic splines:
//!
//! - **`spline_derivative`**: Compute the n-th derivative of a cubic spline, returning
//!   a new piecewise polynomial representation.
//! - **`spline_integral`**: Compute the definite integral of a spline over [a, b].
//! - **`spline_antiderivative`**: Return a new piecewise polynomial representing the
//!   antiderivative (indefinite integral) of the spline.
//! - **`spline_roots`**: Find all real roots (zero-crossings) of a cubic spline by
//!   solving the polynomial on each piece.
//!
//! All functions use `Result` types and avoid `unwrap()`.
//!
//! # Scale independence
//!
//! A [`PiecewisePolynomial`] is evaluated, differentiated, integrated and searched for roots in
//! the *scaled* variable `u = (x - x_i) / h_i` of each piece (`h_i` the piece width): the
//! scaled coefficients `a_ij = c_ij h_i^j` carry the units of `y` only, no power of `h_i` is
//! ever formed, and the `k`-th derivative divides by `h_i` one factor at a time.  Spans from
//! 1e-150 to 1e150 therefore work whenever the result itself is representable (a result that
//! over- or underflows is reported as an error or as an honest zero).  The absolute power-basis
//! coefficients [`PiecewisePolynomial::coeffs`] are kept for inspection only and may under- or
//! overflow for such spans.

pub(crate) mod roots;

use crate::error::{InterpolateError, InterpolateResult};
use crate::spline::CubicSpline;
use crate::traits::{ExtremaType, InterpolationFloat, Interpolator, SplineInterpolator};
use roots::real_roots_in;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2};

fn convert<F: InterpolationFloat>(value: usize) -> InterpolateResult<F> {
    F::from_usize(value).ok_or_else(|| {
        InterpolateError::ComputationError("Failed to convert an integer to float".to_string())
    })
}

/// A finite input must not produce a non-finite result: that would mean the true value is
/// outside the floating-point range.
fn representable<F: InterpolationFloat>(value: F, what: &str) -> InterpolateResult<F> {
    if value.is_finite() || value.is_nan() {
        Ok(value)
    } else {
        Err(InterpolateError::ComputationError(format!(
            "{what} is not representable in the floating-point type (overflow)"
        )))
    }
}

// ---------------------------------------------------------------------------
// Piecewise polynomial representation returned by derivative / antiderivative
// ---------------------------------------------------------------------------

/// A piecewise polynomial resulting from spline calculus operations.
///
/// Each segment `i` is defined on `[breakpoints[i], breakpoints[i+1])` as:
///
/// ```text
/// p_i(x) = coeffs[[i, 0]] + coeffs[[i, 1]] * (x - breakpoints[i])
///        + coeffs[[i, 2]] * (x - breakpoints[i])^2
///        + ... + coeffs[[i, k-1]] * (x - breakpoints[i])^(k-1)
/// ```
///
/// where `k` is the number of coefficient columns (degree + 1).  (This is the ascending order
/// per row, the transpose of the `c[k, m]` layout of `scipy.interpolate.PPoly`, which lists the
/// highest power first.)  Outside `[breakpoints[0], breakpoints[n]]` the evaluation methods
/// return an error (SciPy's `PPoly` extrapolates).
#[derive(Debug, Clone)]
pub struct PiecewisePolynomial<F: InterpolationFloat> {
    /// Breakpoints (sorted, length = n_segments + 1)
    breakpoints: Array1<F>,
    /// Coefficients matrix: shape (n_segments, degree+1).
    /// Row `i`, column `j` holds the coefficient for `(x - breakpoints[i])^j`.
    /// May under- or overflow when the pieces are extremely long or short; every computation
    /// uses `scaled` instead.
    coeffs: Array2<F>,
    /// Scaled coefficients `a_ij = c_ij h_i^j` of `p_i = sum_j a_ij u^j`, `u = (x - x_i) / h_i`.
    scaled: Array2<F>,
}

impl<F: InterpolationFloat> PiecewisePolynomial<F> {
    /// Construct a `PiecewisePolynomial` directly from breakpoints and coefficients.
    ///
    /// # Arguments
    ///
    /// * `breakpoints` – sorted vector of `n_segments + 1` breakpoints.
    /// * `coeffs`      – coefficient matrix of shape `(n_segments, degree+1)`.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are inconsistent or the breakpoints are not sorted.
    pub fn new(breakpoints: Array1<F>, coeffs: Array2<F>) -> InterpolateResult<Self> {
        if breakpoints.len() < 2 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial requires at least 2 breakpoints".to_string(),
            ));
        }
        let n_seg = breakpoints.len() - 1;
        if coeffs.nrows() != n_seg {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("({n_seg}, k)"),
                actual: format!("({}, {})", coeffs.nrows(), coeffs.ncols()),
                object: "PiecewisePolynomial coefficients".to_string(),
            });
        }
        if coeffs.ncols() == 0 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial requires at least one coefficient per piece".to_string(),
            ));
        }
        if breakpoints.windows(2).into_iter().any(|w| !(w[0] <= w[1])) {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial breakpoints must be sorted in ascending order".to_string(),
            ));
        }
        let mut scaled = Array2::<F>::zeros(coeffs.raw_dim());
        for seg in 0..n_seg {
            let h = breakpoints[seg + 1] - breakpoints[seg];
            for j in 0..coeffs.ncols() {
                // one factor at a time: c * h^j could overflow while c * h * h ... does not
                let mut value = coeffs[[seg, j]];
                for _ in 0..j {
                    value *= h;
                }
                scaled[[seg, j]] = value;
            }
        }
        Ok(Self {
            breakpoints,
            coeffs,
            scaled,
        })
    }

    /// Build from the scaled coefficients `a_ij` of `p_i = sum_j a_ij u^j`,
    /// `u = (x - x_i) / h_i`; the power-basis coefficients are derived from them.
    fn from_scaled(breakpoints: Array1<F>, scaled: Array2<F>) -> Self {
        let mut coeffs = Array2::<F>::zeros(scaled.raw_dim());
        for seg in 0..scaled.nrows() {
            let h = breakpoints[seg + 1] - breakpoints[seg];
            for j in 0..scaled.ncols() {
                let mut value = scaled[[seg, j]];
                if h > F::zero() {
                    for _ in 0..j {
                        value /= h;
                    }
                }
                coeffs[[seg, j]] = value;
            }
        }
        Self {
            breakpoints,
            coeffs,
            scaled,
        }
    }

    /// Width of piece `seg`.
    fn width(&self, seg: usize) -> F {
        self.breakpoints[seg + 1] - self.breakpoints[seg]
    }

    /// Scaled coordinate of `x` in piece `seg`.
    fn local(&self, seg: usize, x: F) -> F {
        let h = self.width(seg);
        if h > F::zero() {
            (x - self.breakpoints[seg]) / h
        } else {
            F::zero()
        }
    }

    /// The scaled coefficients of piece `seg`.
    fn scaled_row(&self, seg: usize) -> Vec<F> {
        (0..self.scaled.ncols())
            .map(|j| self.scaled[[seg, j]])
            .collect()
    }

    /// Evaluate the piece `seg` (scaled coefficients, Horner) at the scaled coordinate `u`.
    fn horner_at(&self, seg: usize, u: F) -> F {
        let mut value = F::zero();
        for j in (0..self.scaled.ncols()).rev() {
            value = value * u + self.scaled[[seg, j]];
        }
        value
    }

    /// Evaluate the polynomial at a single point.
    pub fn evaluate(&self, x: F) -> InterpolateResult<F> {
        let seg = self.find_segment(x)?;
        let value = self.horner_at(seg, self.local(seg, x));
        if x.is_finite() {
            representable(value, "piecewise polynomial value")
        } else {
            Ok(value)
        }
    }

    /// Evaluate at multiple points.
    pub fn evaluate_array(&self, xs: &[F]) -> InterpolateResult<Vec<F>> {
        xs.iter().map(|&x| self.evaluate(x)).collect()
    }

    /// Return the breakpoints.
    pub fn breakpoints(&self) -> &Array1<F> {
        &self.breakpoints
    }

    /// Return the (absolute) power-basis coefficient matrix, one row per piece.
    ///
    /// For breakpoint spacings far from 1 (around 1e±100) an entry may over- or underflow;
    /// the polynomial itself is still evaluated correctly.
    pub fn coeffs(&self) -> &Array2<F> {
        &self.coeffs
    }

    /// Number of polynomial segments.
    pub fn n_segments(&self) -> usize {
        self.breakpoints.len() - 1
    }

    /// Polynomial degree of each segment (degree = ncols - 1).
    pub fn degree(&self) -> usize {
        if self.coeffs.ncols() == 0 {
            return 0;
        }
        self.coeffs.ncols() - 1
    }

    /// Find the segment index for a given x value.
    fn find_segment(&self, x: F) -> InterpolateResult<usize> {
        let n = self.breakpoints.len();
        if n < 2 {
            return Err(InterpolateError::InvalidState(
                "PiecewisePolynomial has no segments".to_string(),
            ));
        }
        // Allow evaluation at the very last breakpoint by mapping it to the last segment.
        if x == self.breakpoints[n - 1] {
            return Ok(n - 2);
        }
        if x < self.breakpoints[0] || x > self.breakpoints[n - 1] {
            return Err(InterpolateError::OutOfBounds(format!(
                "x = {} is outside [{}, {}]",
                x,
                self.breakpoints[0],
                self.breakpoints[n - 1]
            )));
        }
        // Binary search
        let mut lo: usize = 0;
        let mut hi: usize = n - 2;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if x < self.breakpoints[mid + 1] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Ok(lo)
    }

    /// Evaluate the `order`-th derivative at a single point (`order = 0` is the value).
    ///
    /// At an interior breakpoint the piece to the right of the breakpoint is used.
    pub fn derivative_n(&self, x: F, order: usize) -> InterpolateResult<F> {
        let seg = self.find_segment(x)?;
        let ncols = self.scaled.ncols();
        if order >= ncols {
            return Ok(F::zero());
        }
        let u = self.local(seg, x);
        // Horner on the differentiated scaled coefficients: d^k/du^k u^j = j!/(j-k)! u^(j-k)
        let mut val = F::zero();
        for j in (order..ncols).rev() {
            let mut factor = F::one();
            for f in (j - order + 1)..=j {
                factor *= convert::<F>(f)?;
            }
            val = val * u + factor * self.scaled[[seg, j]];
        }
        // d^k/dx^k = h^-k d^k/du^k, one division at a time
        let h = self.width(seg);
        for _ in 0..order {
            val /= h;
        }
        if x.is_finite() {
            representable(val, "piecewise polynomial derivative")
        } else {
            Ok(val)
        }
    }

    /// Definite integral over `[a, b]` (reversed limits give the negated integral).
    ///
    /// # Errors
    ///
    /// Returns `OutOfBounds` if either limit lies outside the breakpoint range.
    pub fn integrate(&self, a: F, b: F) -> InterpolateResult<F> {
        if a == b {
            return Ok(F::zero());
        }
        if a > b {
            return Ok(-self.integrate(b, a)?);
        }
        let seg_a = self.find_segment(a)?;
        let seg_b = self.find_segment(b)?;
        let mut total = F::zero();
        for seg in seg_a..=seg_b {
            let lo = if seg == seg_a {
                self.local(seg, a)
            } else {
                F::zero()
            };
            let hi = if seg == seg_b {
                self.local(seg, b)
            } else {
                F::one()
            };
            total += self.segment_primitive(seg, hi)? - self.segment_primitive(seg, lo)?;
        }
        representable(total, "piecewise polynomial integral")
    }

    /// `d^order/du^order` of the piece polynomials as new scaled coefficients (no division by
    /// the width): column `j` is `a_{j+order} (j+order)!/j!`.  `None` if `order` exceeds the
    /// degree (the zero polynomial).
    fn u_derivative(&self, order: usize) -> InterpolateResult<Option<Array2<F>>> {
        let ncols = self.scaled.ncols();
        if order >= ncols {
            return Ok(None);
        }
        let new_cols = ncols - order;
        let mut out = Array2::<F>::zeros((self.n_segments(), new_cols));
        for seg in 0..self.n_segments() {
            for j in 0..new_cols {
                let mut factor = F::one();
                for f in (j + 1)..=(j + order) {
                    factor *= convert::<F>(f)?;
                }
                out[[seg, j]] = self.scaled[[seg, j + order]] * factor;
            }
        }
        Ok(Some(out))
    }

    /// The `order`-th derivative as a new piecewise polynomial of degree `degree - order`
    /// (the zero polynomial, one column, once `order` exceeds the degree).
    ///
    /// The derivative of a piece of width `h` divides the scaled coefficients by `h` once per
    /// order; a coefficient that overflows is an error.
    pub fn differentiate(&self, order: usize) -> InterpolateResult<PiecewisePolynomial<F>> {
        if order == 0 {
            return Ok(self.clone());
        }
        let Some(mut scaled) = self.u_derivative(order)? else {
            return Ok(Self::from_scaled(
                self.breakpoints.clone(),
                Array2::zeros((self.n_segments(), 1)),
            ));
        };
        for seg in 0..self.n_segments() {
            let h = self.width(seg);
            for j in 0..scaled.ncols() {
                let mut value = scaled[[seg, j]];
                if h > F::zero() {
                    for _ in 0..order {
                        value /= h;
                    }
                } else {
                    value = F::zero();
                }
                scaled[[seg, j]] = representable(value, "derivative coefficient")?;
            }
        }
        Ok(Self::from_scaled(self.breakpoints.clone(), scaled))
    }

    /// All real zeros of the `order`-th derivative in `[lo, hi]`, sorted, with zeros closer
    /// than `max(tolerance, 8 eps |x|)` merged.  Pieces on which the derivative vanishes
    /// identically contribute no (isolated) zero.
    fn zeros_of_order(
        &self,
        lo: F,
        hi: F,
        tolerance: F,
        order: usize,
    ) -> InterpolateResult<Vec<F>> {
        let Some(poly) = self.u_derivative(order)? else {
            return Ok(Vec::new());
        };
        let mut zeros: Vec<(F, F)> = Vec::new();
        for seg in 0..self.n_segments() {
            let left = self.breakpoints[seg];
            let right = self.breakpoints[seg + 1];
            let h = right - left;
            let s_lo = left.max(lo);
            let s_hi = right.min(hi);
            if !(h > F::zero()) || s_lo > s_hi {
                continue;
            }
            let row: Vec<F> = (0..poly.ncols()).map(|j| poly[[seg, j]]).collect();
            let u_lo = ((s_lo - left) / h).max(F::zero());
            let u_hi = ((s_hi - left) / h).min(F::one());
            for u in real_roots_in(&row, u_lo, u_hi) {
                let x = (left + u * h).max(s_lo).min(s_hi);
                zeros.push((x, h));
            }
        }
        zeros.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
        // Two roots closer than 4096 eps (about 1e-12) of the width of their pieces are one
        // root seen from both sides of a breakpoint (or indistinguishable in floating point).
        let merge = convert::<F>(4096)? * F::epsilon();
        let mut merged: Vec<(F, F)> = Vec::with_capacity(zeros.len());
        for (z, h) in zeros {
            if let Some(&(last, last_h)) = merged.last() {
                let tol = tolerance.max(merge * h.max(last_h));
                if (z - last).abs() <= tol {
                    continue;
                }
            }
            merged.push((z, h));
        }
        Ok(merged.into_iter().map(|(z, _)| z).collect())
    }

    /// Primitive of the piece `seg`, zero at its left breakpoint, at the scaled coordinate
    /// `u`: `h * u * sum_j a_j u^j / (j + 1)`.
    fn segment_primitive(&self, seg: usize, u: F) -> InterpolateResult<F> {
        let ncols = self.scaled.ncols();
        let mut val = F::zero();
        for j in (0..ncols).rev() {
            val = val * u + self.scaled[[seg, j]] / convert::<F>(j + 1)?;
        }
        Ok(val * u * self.width(seg))
    }

    /// Antiderivative as a new piecewise polynomial of one degree higher, equal to
    /// zero at the first breakpoint and continuous across all breakpoints.
    pub fn antiderivative(&self) -> InterpolateResult<PiecewisePolynomial<F>> {
        let n_seg = self.n_segments();
        let ncols = self.scaled.ncols();
        let mut scaled = Array2::<F>::zeros((n_seg, ncols + 1));
        let mut accumulated = F::zero();
        for seg in 0..n_seg {
            let h = self.width(seg);
            scaled[[seg, 0]] = accumulated;
            for j in 0..ncols {
                scaled[[seg, j + 1]] = self.scaled[[seg, j]] / convert::<F>(j + 1)? * h;
            }
            accumulated += self.segment_primitive(seg, F::one())?;
            representable(accumulated, "antiderivative")?;
        }
        Ok(Self::from_scaled(self.breakpoints.clone(), scaled))
    }

    /// The polynomial with `y` subtracted (`p - y`).
    fn shifted(&self, y: F) -> PiecewisePolynomial<F> {
        let mut scaled = self.scaled.clone();
        let mut coeffs = self.coeffs.clone();
        for seg in 0..self.n_segments() {
            scaled[[seg, 0]] -= y;
            coeffs[[seg, 0]] -= y;
        }
        PiecewisePolynomial {
            breakpoints: self.breakpoints.clone(),
            coeffs,
            scaled,
        }
    }

    /// Real roots of `p - y` inside the breakpoint range, sorted (the exact roots of every
    /// piece, merged where a root sits on a breakpoint).  A piece on which `p - y` vanishes
    /// identically contributes no isolated root.
    fn solve_inside(&self, y: F, tolerance: F) -> InterpolateResult<Vec<F>> {
        let n = self.breakpoints.len();
        self.shifted(y)
            .zeros_of_order(self.breakpoints[0], self.breakpoints[n - 1], tolerance, 0)
    }
}

impl<F: InterpolationFloat> Interpolator<F> for PiecewisePolynomial<F> {
    fn evaluate(&self, querypoints: &ArrayView2<F>) -> InterpolateResult<Vec<F>> {
        if querypoints.ncols() != 1 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial only supports 1D interpolation",
            ));
        }
        querypoints
            .outer_iter()
            .map(|row| PiecewisePolynomial::evaluate(self, row[0]))
            .collect()
    }

    fn dimension(&self) -> usize {
        1
    }

    fn len(&self) -> usize {
        self.breakpoints.len()
    }
}

impl<F: InterpolationFloat> SplineInterpolator<F> for PiecewisePolynomial<F> {
    fn derivative(&self, querypoints: &ArrayView2<F>, order: usize) -> InterpolateResult<Vec<F>> {
        if querypoints.ncols() != 1 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial only supports 1D interpolation",
            ));
        }
        querypoints
            .outer_iter()
            .map(|row| self.derivative_n(row[0], order))
            .collect()
    }

    fn integrate(&self, bounds: &[(F, F)]) -> InterpolateResult<Vec<F>> {
        bounds
            .iter()
            .map(|&(a, b)| PiecewisePolynomial::integrate(self, a, b))
            .collect()
    }

    fn antiderivative(&self) -> InterpolateResult<Box<dyn SplineInterpolator<F>>> {
        Ok(Box::new(PiecewisePolynomial::antiderivative(self)?))
    }

    fn find_roots(&self, bounds: &[(F, F)], tolerance: F) -> InterpolateResult<Vec<F>> {
        let lo_dom = self.breakpoints[0];
        let hi_dom = self.breakpoints[self.breakpoints.len() - 1];
        let mut roots = Vec::new();
        for &(a, b) in bounds {
            let lo = a.max(lo_dom);
            let hi = b.min(hi_dom);
            if lo >= hi {
                continue;
            }
            roots.extend(self.zeros_of_order(lo, hi, tolerance, 0)?);
        }
        roots.sort_by(|p, q| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal));
        roots.dedup_by(|p, q| (*p - *q).abs() < tolerance);
        Ok(roots)
    }

    fn find_extrema(
        &self,
        bounds: &[(F, F)],
        tolerance: F,
    ) -> InterpolateResult<Vec<(F, F, ExtremaType)>> {
        let lo_dom = self.breakpoints[0];
        let hi_dom = self.breakpoints[self.breakpoints.len() - 1];
        let mut extrema = Vec::new();
        for &(a, b) in bounds {
            let lo = a.max(lo_dom);
            let hi = b.min(hi_dom);
            if lo >= hi {
                continue;
            }
            let critical = self.zeros_of_order(lo, hi, tolerance, 1)?;
            for xc in critical {
                let value = PiecewisePolynomial::evaluate(self, xc)?;
                let d2 = self.derivative_n(xc, 2)?;
                let kind = if d2 > F::zero() {
                    ExtremaType::Minimum
                } else if d2 < F::zero() {
                    ExtremaType::Maximum
                } else {
                    ExtremaType::InflectionPoint
                };
                extrema.push((xc, value, kind));
            }
        }
        extrema.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
        extrema.dedup_by(|p, q| (p.0 - q.0).abs() < tolerance);
        Ok(extrema)
    }
}

// ---------------------------------------------------------------------------
// CubicSpline -> PiecewisePolynomial (scaled Hermite form)
// ---------------------------------------------------------------------------

/// The spline as a [`PiecewisePolynomial`] with the scaled coefficients of its Hermite form
/// `[y_i, h s_i, q2, q3]` (see `spline_modules::algorithms::HermitePiece`), exact for any knot
/// spacing.
fn cubic_spline_to_pp<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
) -> PiecewisePolynomial<F> {
    let n_seg = spline.x().len() - 1;
    let mut scaled = Array2::<F>::zeros((n_seg, 4));
    for seg in 0..n_seg {
        let piece = spline.hermite_piece(seg);
        scaled[[seg, 0]] = piece.y0;
        scaled[[seg, 1]] = piece.hs0;
        scaled[[seg, 2]] = piece.q2;
        scaled[[seg, 3]] = piece.q3;
    }
    PiecewisePolynomial::from_scaled(spline.x().clone(), scaled)
}

// ---------------------------------------------------------------------------
// spline_derivative
// ---------------------------------------------------------------------------

/// Compute the n-th derivative of a cubic spline, returning a `PiecewisePolynomial`.
///
/// On each segment the spline is `a + b*(x-x_i) + c*(x-x_i)^2 + d*(x-x_i)^3`
/// (see [`CubicSpline::coeffs`]); the first derivative is `b + 2c*(x-x_i) + 3d*(x-x_i)^2`,
/// etc.  The computation runs on the scaled Hermite form of the pieces, so it is correct for
/// any knot spacing for which the result is representable.
///
/// For `order >= 4`, the result is the zero polynomial on each segment.
///
/// # Arguments
///
/// * `spline` - The cubic spline to differentiate.
/// * `order`  - Derivative order (1, 2, 3, ...).
///
/// # Returns
///
/// A `PiecewisePolynomial` representing the derivative.
pub fn spline_derivative<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
    order: usize,
) -> InterpolateResult<PiecewisePolynomial<F>> {
    cubic_spline_to_pp(spline).differentiate(order)
}

// ---------------------------------------------------------------------------
// spline_integral
// ---------------------------------------------------------------------------

/// Compute the definite integral of a cubic spline over `[a, b]`.
///
/// This is a convenience wrapper that delegates to the existing
/// `CubicSpline::integrate` method, but also supports the case where
/// `a > b` (returns the negated integral).
///
/// # Arguments
///
/// * `spline` - The cubic spline to integrate.
/// * `a`      - Lower integration bound.
/// * `b`      - Upper integration bound.
///
/// # Returns
///
/// The value of the definite integral.
pub fn spline_integral<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
    a: F,
    b: F,
) -> InterpolateResult<F> {
    spline.integrate(a, b)
}

// ---------------------------------------------------------------------------
// spline_antiderivative
// ---------------------------------------------------------------------------

/// Construct the antiderivative (indefinite integral) of a cubic spline,
/// returned as a `PiecewisePolynomial` of degree 4 (quartic).
///
/// The integration constant is chosen so that the antiderivative evaluates
/// to zero at the left-most breakpoint (and it is continuous, like SciPy's
/// `CubicSpline.antiderivative()`).
///
/// For each segment with coefficients `[a, b, c, d]` the antiderivative is:
///
/// ```text
/// A(x) = C_i + a*(x-x_i) + b/2*(x-x_i)^2 + c/3*(x-x_i)^3 + d/4*(x-x_i)^4
/// ```
///
/// where `C_i` is the accumulated integral from `x_0` up to `x_i`.
///
/// # Arguments
///
/// * `spline` - The cubic spline to antidifferentiate.
///
/// # Returns
///
/// A `PiecewisePolynomial` of degree 4 representing the antiderivative.
pub fn spline_antiderivative<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
) -> InterpolateResult<PiecewisePolynomial<F>> {
    cubic_spline_to_pp(spline).antiderivative()
}

// ---------------------------------------------------------------------------
// spline_roots
// ---------------------------------------------------------------------------

/// Find all real roots (zero-crossings) of a cubic spline within its domain.
///
/// On each segment the spline is a cubic polynomial in the scaled variable
/// `u = (x - x_i) / h_i`; its real roots in `[0, 1]` are found exactly (critical points of the
/// cubic, then bisection of each monotone stretch), independently of the units of `x` and `y`.
/// A root that sits on a data point is reported once.  A segment on which the spline is
/// identically zero has no isolated root and contributes none.
///
/// # Arguments
///
/// * `spline` - The cubic spline whose roots to find.
///
/// # Returns
///
/// A sorted `Vec<F>` of root locations within the spline domain.
pub fn spline_roots<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
) -> InterpolateResult<Vec<F>> {
    spline_solve(spline, F::zero())
}

/// Find roots of `y_target` instead of zero.
///
/// Returns x values where `spline(x) = y_target`, see [`spline_roots`].
pub fn spline_solve<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
    y_target: F,
) -> InterpolateResult<Vec<F>> {
    // no absolute merge tolerance: the roots are merged relative to the piece widths
    cubic_spline_to_pp(spline).solve_inside(y_target, F::zero())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    // -- spline_derivative tests --

    #[test]
    fn test_derivative_order_1_quadratic_data() {
        // y = x^2 on [0,3]: derivative ~ 2x
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let deriv = spline_derivative(&spline, 1).expect("spline_derivative failed");
        // At x = 1.0 derivative of x^2 is 2.0
        let val = deriv.evaluate(1.0).expect("evaluate failed");
        assert_abs_diff_eq!(val, 2.0, epsilon = 0.5);
    }

    #[test]
    fn test_derivative_order_2_quadratic_data() {
        // y = x^2, second derivative ~ 2
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let deriv2 = spline_derivative(&spline, 2).expect("spline_derivative(2) failed");
        let val = deriv2.evaluate(1.5).expect("evaluate failed");
        assert_abs_diff_eq!(val, 2.0, epsilon = 1.0);
    }

    #[test]
    fn test_derivative_order_3() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let deriv3 = spline_derivative(&spline, 3).expect("spline_derivative(3) failed");
        // Third derivative of a cubic spline is piecewise constant (6*d)
        let val: f64 = deriv3.evaluate(0.5).expect("evaluate failed");
        // Just check it's finite
        assert!(val.is_finite());
    }

    #[test]
    fn test_derivative_order_4_is_zero() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let deriv4 = spline_derivative(&spline, 4).expect("spline_derivative(4) failed");
        let val = deriv4.evaluate(1.5).expect("evaluate failed");
        assert_abs_diff_eq!(val, 0.0, epsilon = 1e-14);
    }

    #[test]
    fn test_derivative_order_0_returns_original() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let pp = spline_derivative(&spline, 0).expect("spline_derivative(0) failed");
        let val = pp.evaluate(1.5).expect("evaluate failed");
        let expected = spline.evaluate(1.5).expect("evaluate failed");
        assert_abs_diff_eq!(val, expected, epsilon = 1e-12);
    }

    #[test]
    fn test_derivative_consistency_with_spline() {
        // Compare PiecewisePolynomial derivative with CubicSpline::derivative_n
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![1.0, 0.5, 2.0, 1.5, 3.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let deriv_pp = spline_derivative(&spline, 1).expect("spline_derivative failed");

        for &xi in &[0.5, 1.5, 2.5, 3.5] {
            let pp_val = deriv_pp.evaluate(xi).expect("evaluate failed");
            let sp_val = spline.derivative_n(xi, 1).expect("derivative_n failed");
            assert_abs_diff_eq!(pp_val, sp_val, epsilon = 1e-10);
        }
    }

    // -- spline_integral tests --

    #[test]
    fn test_integral_constant_function() {
        // y = 2 on [0,3], integral = 2 * 3 = 6
        // Use points that approximate y=2
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![2.0, 2.0, 2.0, 2.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let integral = spline_integral(&spline, 0.0, 3.0).expect("spline_integral failed");
        assert_abs_diff_eq!(integral, 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_integral_zero_width() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let integral = spline_integral(&spline, 1.5, 1.5).expect("spline_integral failed");
        assert_abs_diff_eq!(integral, 0.0, epsilon = 1e-14);
    }

    #[test]
    fn test_integral_reversed_bounds() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let i1 = spline_integral(&spline, 0.0, 3.0).expect("spline_integral failed");
        let i2 = spline_integral(&spline, 3.0, 0.0).expect("spline_integral failed");
        assert_abs_diff_eq!(i1, -i2, epsilon = 1e-12);
    }

    #[test]
    fn test_integral_linear_function() {
        // y = x on [0,3], integral = 4.5
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 2.0, 3.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let integral = spline_integral(&spline, 0.0, 3.0).expect("spline_integral failed");
        assert_abs_diff_eq!(integral, 4.5, epsilon = 0.1);
    }

    #[test]
    fn test_integral_partial_domain() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![1.0, 1.0, 1.0, 1.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let integral = spline_integral(&spline, 0.5, 2.5).expect("spline_integral failed");
        assert_abs_diff_eq!(integral, 2.0, epsilon = 1e-10);
    }

    // -- spline_antiderivative tests --

    #[test]
    fn test_antiderivative_at_left_is_zero() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let anti = spline_antiderivative(&spline).expect("spline_antiderivative failed");
        let val = anti.evaluate(0.0).expect("evaluate failed");
        assert_abs_diff_eq!(val, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_antiderivative_matches_integral() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let anti = spline_antiderivative(&spline).expect("spline_antiderivative failed");

        // The antiderivative at x=3 should equal integrate(0, 3)
        let anti_val = anti.evaluate(3.0).expect("evaluate failed");
        let int_val = spline_integral(&spline, 0.0, 3.0).expect("spline_integral failed");
        assert_abs_diff_eq!(anti_val, int_val, epsilon = 1e-10);
    }

    #[test]
    fn test_antiderivative_at_interior_point() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![1.0, 2.0, 3.0, 4.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let anti = spline_antiderivative(&spline).expect("spline_antiderivative failed");

        // A(2.0) should equal integrate(0, 2)
        let anti_val = anti.evaluate(2.0).expect("evaluate failed");
        let int_val = spline_integral(&spline, 0.0, 2.0).expect("spline_integral failed");
        assert_abs_diff_eq!(anti_val, int_val, epsilon = 1e-10);
    }

    #[test]
    fn test_antiderivative_constant_function() {
        // Antiderivative of y=2 from 0..3 is 2*x
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![2.0, 2.0, 2.0, 2.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let anti = spline_antiderivative(&spline).expect("spline_antiderivative failed");
        let val = anti.evaluate(2.0).expect("evaluate failed");
        assert_abs_diff_eq!(val, 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_antiderivative_degree() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let anti = spline_antiderivative(&spline).expect("spline_antiderivative failed");
        assert_eq!(anti.degree(), 4);
    }

    // -- spline_roots tests --

    #[test]
    fn test_roots_linear_crossing() {
        // y crosses zero between x=1 and x=2 (1 -> -1)
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![2.0, 1.0, -1.0, -2.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let roots = spline_roots(&spline).expect("spline_roots failed");
        assert!(!roots.is_empty(), "Expected at least one root");
        // The root should be near x = 1.5
        let closest = roots.iter().min_by(|a, b| {
            ((**a) - 1.5_f64)
                .abs()
                .partial_cmp(&((**b) - 1.5_f64).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        assert!(closest.is_some());
        assert_abs_diff_eq!(*closest.expect("no root"), 1.5, epsilon = 0.3);
    }

    #[test]
    fn test_roots_no_crossing() {
        // All positive values
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![1.0, 2.0, 3.0, 4.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let roots = spline_roots(&spline).expect("spline_roots failed");
        assert!(
            roots.is_empty(),
            "Expected no roots for all-positive function"
        );
    }

    #[test]
    fn test_roots_at_data_point() {
        // y = 0 at x = 2
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![1.0, 0.5, 0.0, -0.5];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let roots = spline_roots(&spline).expect("spline_roots failed");
        assert!(!roots.is_empty(), "Expected root near x=2");
        let has_root_near_2 = roots.iter().any(|&r: &f64| (r - 2.0).abs() < 0.1);
        assert!(has_root_near_2, "Expected root near x=2, got {:?}", roots);
    }

    #[test]
    fn test_roots_multiple() {
        // Sine-like: has multiple zero crossings
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = array![0.0, 0.84, 0.91, 0.14, -0.76, -0.96, -0.28];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let roots = spline_roots(&spline).expect("spline_roots failed");
        // Expect at least 2 roots (near 0 and near pi, and near 2*pi perhaps)
        assert!(
            roots.len() >= 2,
            "Expected at least 2 roots, got {}",
            roots.len()
        );
    }

    #[test]
    fn test_roots_returns_sorted() {
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = array![0.0, 0.84, 0.91, 0.14, -0.76, -0.96, -0.28];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let roots = spline_roots(&spline).expect("spline_roots failed");
        for i in 1..roots.len() {
            assert!(roots[i] >= roots[i - 1], "Roots must be sorted");
        }
    }

    // -- spline_solve tests --

    #[test]
    fn test_solve_for_known_value() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let solutions = spline_solve(&spline, 1.0).expect("spline_solve failed");
        // x=1 should be a solution
        assert!(!solutions.is_empty());
        let has_near_1 = solutions.iter().any(|&s: &f64| (s - 1.0).abs() < 0.1);
        assert!(
            has_near_1,
            "Expected solution near x=1, got {:?}",
            solutions
        );
    }

    #[test]
    fn test_piecewise_polynomial_evaluate_array() {
        let x = array![0.0_f64, 1.0, 2.0, 3.0];
        let y = array![0.0_f64, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let pp = spline_derivative(&spline, 0).expect("spline_derivative(0) failed");
        let vals = pp
            .evaluate_array(&[0.5_f64, 1.5, 2.5])
            .expect("evaluate_array failed");
        assert_eq!(vals.len(), 3);
        for v in &vals {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_piecewise_polynomial_out_of_bounds() {
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        let spline =
            CubicSpline::new(&x.view(), &y.view()).expect("CubicSpline construction failed");
        let pp = spline_derivative(&spline, 0).expect("spline_derivative(0) failed");
        assert!(pp.evaluate(-1.0).is_err());
        assert!(pp.evaluate(4.0).is_err());
    }
}
