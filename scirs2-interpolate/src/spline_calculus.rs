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
//! scaled coefficients `a_ij = c_ij h_i^j` carry the units of the polynomial's values only, no
//! power of `h_i` is ever formed, and the `k`-th derivative divides by `h_i` one factor at a
//! time.
//!
//! The scaled coefficients themselves are kept in extended-exponent form (a floating-point
//! mantissa and an integer exponent, see `numerical_stability_modules::extended_exponent`),
//! because they can lie outside the floating-point range although the values do not: the
//! derivative of an interpolant with knots `1e-200` apart and data of size one has values of
//! size `1e200` and second-derivative coefficients of size `1e400`.  Each piece is evaluated
//! on its coefficients divided by one power of two and the result is multiplied back in a
//! single correctly rounded step.  Consequently
//!
//! * no method of a [`PiecewisePolynomial`] fails because an intermediate quantity leaves
//!   the range: a value, derivative or integral is returned whenever it is representable
//!   (a subnormal number or zero when it lies below the normal range) and is
//!   `InterpolateError::Overflow` when it exceeds the range; a finite argument never yields
//!   `Ok(NaN)` or `Ok(inf)`;
//! * [`PiecewisePolynomial::differentiate`], [`PiecewisePolynomial::antiderivative`] and the
//!   conversions from the interpolants always succeed, whatever the size of their
//!   coefficients;
//! * the integrals of the pieces are added in extended-exponent arithmetic: a partial sum
//!   cannot overflow, only the integral itself can;
//! * multiplying the breakpoints and the values by powers of two scales every result by the
//!   corresponding power of two exactly, as long as the inputs and the result are normal
//!   numbers.
//!
//! The absolute power-basis coefficients [`PiecewisePolynomial::coeffs`] are kept for
//! inspection only and may under- or overflow; nothing is computed from them.

pub(crate) mod roots;

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{
    difference, digits, exponent_of, floor_value, in_range, ldexp, min_exponent, moderate,
    normalize, pow2, reject_nan, require_tolerance, Scalar, Xf,
};
use crate::spline::CubicSpline;
use crate::traits::{ExtremaType, InterpolationFloat, Interpolator, SplineInterpolator};
use roots::real_roots_in;
use scirs2_core::ndarray::{Array1, Array2, ArrayView2};

fn convert<F: InterpolationFloat>(value: usize) -> InterpolateResult<F> {
    F::from_usize(value).ok_or_else(|| {
        InterpolateError::ComputationError("Failed to convert an integer to float".to_string())
    })
}

/// A small integer as a float (NaN if the type cannot hold it, which no float type does).
#[inline]
fn small<F: InterpolationFloat>(value: usize) -> F {
    F::from_usize(value).unwrap_or_else(F::nan)
}

/// `j! / (j - order)!` as a float: the factor of `u^(j - order)` in the `order`-th derivative
/// of `u^j` (1 for `order = 0`).
#[inline]
fn falling_factorial<F: InterpolationFloat>(j: usize, order: usize) -> F {
    let mut factor = F::one();
    for f in (j - order + 1)..=j {
        factor *= small::<F>(f);
    }
    factor
}

/// Horner evaluation of `sum_j w(j) c_j u^(j - first)` over the coefficients `c_j`,
/// `j = first, first + 1, ...` given by `row`; `weigh(j, c_j)` applies the weight.
#[inline]
fn horner_with<S: Scalar>(
    row: impl DoubleEndedIterator<Item = S> + ExactSizeIterator,
    first: usize,
    u: S,
    weigh: impl Fn(usize, S) -> S,
) -> S {
    let mut value = S::int(0);
    let mut j = first + row.len();
    for c in row.rev() {
        j -= 1;
        value = value * u + weigh(j, c);
    }
    value
}

/// Largest number of coefficients per piece for which the plain shortcuts of the derivative
/// and of the integral are used (see [`PiecewisePolynomial::derivative_n`]).
const PLAIN_COLUMNS: usize = 12;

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
///
/// See the [module documentation](self) for the behaviour at the ends of the floating-point
/// range.
#[derive(Debug, Clone)]
pub struct PiecewisePolynomial<F: InterpolationFloat> {
    /// Breakpoints (sorted, length = n_segments + 1)
    breakpoints: Array1<F>,
    /// Coefficients matrix: shape (n_segments, degree+1).
    /// Row `i`, column `j` holds the coefficient for `(x - breakpoints[i])^j`.
    /// May under- or overflow when the pieces are extremely long or short; nothing is
    /// computed from it.
    coeffs: Array2<F>,
    /// Scaled coefficients `a_ij = c_ij h_i^j` of `p_i = sum_j a_ij u^j`, `u = (x - x_i) / h_i`,
    /// divided by `scales[i]` (all zero for a piece whose scale is NaN).
    scaled: Array2<F>,
    /// Per piece the power of two `2^k` that puts the largest `|a_ij|` into `[1, 2)` (1 for a
    /// piece that is identically zero), or NaN for a piece whose coefficients do not fit one
    /// such power: that piece is evaluated from the exact coefficients.
    scales: Vec<F>,
    /// The exact scaled coefficients `a_ij`, row by row.
    exact: Vec<Xf<F>>,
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
        let ncols = coeffs.ncols();
        let power: Vec<Xf<F>> = coeffs.iter().map(|&c| Xf::new(c)).collect();
        Self::from_power_basis(breakpoints, power, coeffs.nrows(), ncols)
    }

    /// Construct from power-basis coefficients `c_ij` (row by row, `ncols` per piece) that
    /// may lie outside the floating-point range.
    pub(crate) fn from_power_basis(
        breakpoints: Array1<F>,
        power: Vec<Xf<F>>,
        nrows: usize,
        ncols: usize,
    ) -> InterpolateResult<Self> {
        if breakpoints.len() < 2 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial requires at least 2 breakpoints".to_string(),
            ));
        }
        let n_seg = breakpoints.len() - 1;
        if nrows != n_seg || power.len() != nrows * ncols {
            return Err(InterpolateError::ShapeMismatch {
                expected: format!("({n_seg}, k)"),
                actual: format!("({nrows}, {ncols})"),
                object: "PiecewisePolynomial coefficients".to_string(),
            });
        }
        if ncols == 0 {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial requires at least one coefficient per piece".to_string(),
            ));
        }
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if breakpoints.windows(2).into_iter().any(|w| !(w[0] <= w[1])) {
            return Err(InterpolateError::invalid_input(
                "PiecewisePolynomial breakpoints must be sorted in ascending order".to_string(),
            ));
        }
        // the power-basis coefficients as given (out-of-range ones as +-inf / 0)
        let mut coeffs = Array2::<F>::zeros((n_seg, ncols));
        for (target, value) in coeffs.iter_mut().zip(&power) {
            *target = value.to_f();
        }
        let mut exact = power;
        for seg in 0..n_seg {
            let h = difference(breakpoints[seg], breakpoints[seg + 1]);
            for j in 0..ncols {
                // one factor at a time
                let mut value = exact[seg * ncols + j];
                for _ in 0..j {
                    value = value * h;
                }
                exact[seg * ncols + j] = value;
            }
        }
        Ok(Self::assemble(breakpoints, exact, ncols, Some(coeffs)))
    }

    /// Build from the exact scaled coefficients `a_ij` of `p_i = sum_j a_ij u^j`,
    /// `u = (x - x_i) / h_i` (row by row); the power-basis coefficients are derived from them.
    pub(crate) fn from_scaled(breakpoints: Array1<F>, exact: Vec<Xf<F>>, ncols: usize) -> Self {
        Self::assemble(breakpoints, exact, ncols, None)
    }

    /// See [`from_scaled`](Self::from_scaled); `coeffs` are the power-basis coefficients when
    /// the caller has them (they are derived from the scaled ones otherwise).
    fn assemble(
        breakpoints: Array1<F>,
        exact: Vec<Xf<F>>,
        ncols: usize,
        coeffs: Option<Array2<F>>,
    ) -> Self {
        let n_seg = breakpoints.len() - 1;
        let derive = coeffs.is_none();
        let mut coeffs = coeffs.unwrap_or_else(|| Array2::<F>::zeros((n_seg, ncols)));
        let mut scaled = Array2::<F>::zeros((n_seg, ncols));
        let mut scales = Vec::with_capacity(n_seg);
        // a normalised coefficient must keep all its digits
        let span = i64::from(-min_exponent::<F>() - digits::<F>() - 2);
        for seg in 0..n_seg {
            let row = &exact[seg * ncols..(seg + 1) * ncols];
            if derive {
                let h = difference(breakpoints[seg], breakpoints[seg + 1]);
                for (j, &a) in row.iter().enumerate() {
                    let mut value = a;
                    if h.positive() {
                        for _ in 0..j {
                            value = value / h;
                        }
                    }
                    coeffs[[seg, j]] = value.to_f();
                }
            }
            let present = row.iter().filter(|a| !a.is_zero()).map(|a| a.exponent());
            let (Some(top), Some(low)) = (present.clone().max(), present.min()) else {
                // identically zero
                scales.push(F::one());
                continue;
            };
            // the power of two that puts the largest coefficient into [1, 2)
            let k = top - 1;
            let scale = if top - low <= span && (-1022..=1023).contains(&k) {
                pow2::<F>(k as i32)
            } else {
                None
            };
            match scale {
                Some(power) => {
                    for (j, &a) in row.iter().enumerate() {
                        scaled[[seg, j]] = a.scaled_to(k);
                    }
                    scales.push(power);
                }
                None => scales.push(F::nan()),
            }
        }
        Self {
            breakpoints,
            coeffs,
            scaled,
            scales,
            exact,
        }
    }

    /// Number of coefficients per piece.
    #[inline]
    fn ncols(&self) -> usize {
        self.scaled.ncols()
    }

    /// The exact scaled coefficients of piece `seg`.
    #[inline]
    fn exact_row(&self, seg: usize) -> &[Xf<F>] {
        let k = self.ncols();
        &self.exact[seg * k..(seg + 1) * k]
    }

    /// Width of piece `seg` (plain; infinite if it exceeds the largest number).
    fn width(&self, seg: usize) -> F {
        self.breakpoints[seg + 1] - self.breakpoints[seg]
    }

    /// Width of piece `seg`, exactly.
    fn exact_width(&self, seg: usize) -> Xf<F> {
        difference(self.breakpoints[seg], self.breakpoints[seg + 1])
    }

    /// Scaled coordinate of `x` in piece `seg` (zero in a piece of zero width).
    fn local(&self, seg: usize, x: F) -> F {
        let h = self.width(seg);
        if h > F::zero() {
            (x - self.breakpoints[seg]) / h
        } else {
            F::zero()
        }
    }

    /// Scaled coordinate of `x` in piece `seg`, exactly.
    fn exact_local(&self, seg: usize, x: F) -> Xf<F> {
        let h = self.exact_width(seg);
        if h.positive() {
            difference(self.breakpoints[seg], x) / h
        } else {
            Xf::zero()
        }
    }

    /// `true` when the plain coordinate `u` of a point at the offset `dx` can be used as it
    /// is: finite and not rounded in the subnormal range.
    #[inline]
    fn plain_coordinate(u: F, dx: F) -> bool {
        u.is_finite() && (u.abs() >= F::min_positive_value() || dx == F::zero())
    }

    /// `d^order/du^order` of piece `seg` at `x` (`order = 0`: the value) computed on the
    /// normalised coefficients: `s` with the result `s * scales[seg]`, or `None` when the
    /// piece, the coordinate or the size of the result calls for extended arithmetic.
    #[inline]
    fn plain_u_derivative(&self, seg: usize, x: F, order: usize) -> Option<F> {
        let dx = x - self.breakpoints[seg];
        let u = self.local(seg, x);
        let ncols = self.ncols();
        let mut s = F::zero();
        if order == 0 {
            for j in (0..ncols).rev() {
                s = s * u + self.scaled[[seg, j]];
            }
        } else {
            for j in (order..ncols).rev() {
                s = s * u + falling_factorial::<F>(j, order) * self.scaled[[seg, j]];
            }
        }
        // (the coefficients of a piece without a common power are all zero here, and an
        // overflowing coordinate gives NaN: both fail the comparisons)
        let size = s.abs();
        if size >= floor_value::<F>()
            && size <= F::max_value()
            && (u.abs() >= F::min_positive_value() || dx == F::zero())
        {
            Some(s)
        } else {
            None
        }
    }

    /// `d^order/du^order` of piece `seg` at `x` in extended arithmetic (wide pieces, tiny or
    /// huge results, subnormal coordinates).
    #[cold]
    #[inline(never)]
    fn exact_u_derivative(&self, seg: usize, x: F, order: usize) -> Xf<F> {
        let row = &self.exact_row(seg)[order..];
        if row.iter().all(|a| a.is_zero()) {
            return Xf::zero();
        }
        let u = self.exact_local(seg, x);
        horner_with(row.iter().copied(), order, u, |j, c| {
            Xf::new(falling_factorial::<F>(j, order)) * c
        })
    }

    /// Evaluate the polynomial at a single point.
    ///
    /// # Errors
    ///
    /// `OutOfBounds` outside the breakpoint range; `InvalidInput` for a NaN argument;
    /// `Overflow` if the value exceeds the floating-point range.
    pub fn evaluate(&self, x: F) -> InterpolateResult<F> {
        let seg = self.find_segment(x)?;
        // the common case first: Horner on the normalised coefficients, one multiplication by
        // the power of two of the piece
        let dx = x - self.breakpoints[seg];
        let h = self.width(seg);
        let u = if h > F::zero() { dx / h } else { F::zero() };
        let mut s = F::zero();
        for j in (0..self.ncols()).rev() {
            s = s * u + self.scaled[[seg, j]];
        }
        // (inside the breakpoint range u lies in [0, 1] and the normalised coefficients are
        // below 2, so the sum cannot overflow; a NaN fails the comparison)
        if s.abs() >= floor_value::<F>() && (u >= F::min_positive_value() || dx == F::zero()) {
            return in_range(s * self.scales[seg], "piecewise polynomial value");
        }
        self.derivative_in(seg, x, 0)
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
    /// For breakpoint spacings far from 1 (around 1e±100), or values at the ends of the
    /// floating-point range, an entry may over- or underflow (`±inf` / `0`); the polynomial
    /// itself is still evaluated correctly (nothing is computed from this matrix).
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

    /// Find the segment index for a given x value (a NaN is an invalid input).
    fn find_segment(&self, x: F) -> InterpolateResult<usize> {
        let n = self.breakpoints.len();
        if n < 2 {
            reject_nan(x, "query point")?;
            return Err(InterpolateError::InvalidState(
                "PiecewisePolynomial has no segments".to_string(),
            ));
        }
        // Allow evaluation at the very last breakpoint by mapping it to the last segment.
        if x == self.breakpoints[n - 1] {
            return Ok(n - 2);
        }
        let inside = x >= self.breakpoints[0] && x <= self.breakpoints[n - 1];
        if !inside {
            reject_nan(x, "query point")?;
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
    /// At an interior breakpoint the piece to the right of the breakpoint is used.  On a
    /// piece of zero width (two equal breakpoints) every derivative is zero, as in
    /// [`differentiate`](Self::differentiate).
    ///
    /// # Errors
    ///
    /// `OutOfBounds` outside the breakpoint range; `InvalidInput` for a NaN argument;
    /// `Overflow` if the result exceeds the floating-point range.
    pub fn derivative_n(&self, x: F, order: usize) -> InterpolateResult<F> {
        let seg = self.find_segment(x)?;
        self.derivative_in(seg, x, order)
    }

    /// `order`-th derivative of piece `seg` at `x`, see [`derivative_n`](Self::derivative_n).
    fn derivative_in(&self, seg: usize, x: F, order: usize) -> InterpolateResult<F> {
        if order >= self.ncols() {
            return Ok(F::zero());
        }
        if x.is_nan() {
            return Ok(x);
        }
        let what = if order == 0 {
            "piecewise polynomial value"
        } else {
            "piecewise polynomial derivative"
        };
        let h = self.width(seg);
        if order > 0 && h <= F::zero() {
            // a piece of zero width
            return Ok(F::zero());
        }
        if let Some(s) = self.plain_u_derivative(seg, x, order) {
            let scale = self.scales[seg];
            if order == 0 {
                // one multiplication by an exact power of two: correctly rounded
                return in_range(s * scale, what);
            }
            // d^k/dx^k = h^-k d^k/du^k, one division at a time
            let q = moderate::<F>();
            if self.ncols() <= PLAIN_COLUMNS
                && s.abs() * q >= F::one()
                && s.abs() <= q
                && h * q >= F::one()
                && h <= q
            {
                // everything of moderate size: divide by the width itself
                let mut r = s;
                for _ in 0..order {
                    r = r / h;
                }
                return in_range(r * scale, what);
            }
            if h.is_finite() {
                let (hm, he) = normalize(h);
                let mut r = s;
                for _ in 0..order {
                    r = r / hm;
                }
                let k = i64::from(exponent_of(scale)) - 1;
                return in_range(ldexp(r, k - order as i64 * i64::from(he)), what);
            }
        }
        let h = self.exact_width(seg);
        let mut r = self.exact_u_derivative(seg, x, order);
        for _ in 0..order {
            r = r / h;
        }
        in_range(r.to_f(), what)
    }

    /// Primitive of piece `seg`, zero at its left breakpoint, at `x`:
    /// `h u sum_j a_j u^j / (j + 1)`, as a plain number when every quantity involved is of
    /// moderate size (no operation can then over- or underflow in a way that touches the
    /// result, which is what the extended computation gives); `None` otherwise.
    #[inline]
    fn segment_primitive_plain(&self, seg: usize, x: F) -> Option<F> {
        let dx = x - self.breakpoints[seg];
        if dx == F::zero() {
            return Some(F::zero());
        }
        let ncols = self.ncols();
        let h = self.width(seg);
        let u = self.local(seg, x);
        let q = moderate::<F>();
        let mut val = F::zero();
        for j in (0..ncols).rev() {
            val = val * u + self.scaled[[seg, j]] / small::<F>(j + 1);
        }
        // the sum on the normalised coefficients, the coordinate and the width between 2^-q
        // and 2^q, the result between 2^-3q and 2^3q (a NaN fails the comparisons)
        let size = val.abs();
        if size == F::zero() && self.exact_row(seg).iter().all(|a| a.is_zero()) {
            // an identically zero piece
            return Some(F::zero());
        }
        if size * q >= F::one() && size <= q && u * q >= F::one() && h * q >= F::one() && h <= q {
            let v = val * u * h * self.scales[seg];
            let bound = q * q * q;
            if v.abs() * bound >= F::one() && v.abs() <= bound {
                return Some(v);
            }
        }
        None
    }

    /// Primitive of piece `seg`, zero at its left breakpoint, at `x`, as an extended number.
    fn segment_primitive(&self, seg: usize, x: F) -> Xf<F> {
        let ncols = self.ncols();
        let dx = x - self.breakpoints[seg];
        if dx == F::zero() {
            return Xf::zero();
        }
        let h = self.width(seg);
        let u = self.local(seg, x);
        let scale = self.scales[seg];
        if h.is_finite() && Self::plain_coordinate(u, dx) {
            let mut val = F::zero();
            for j in (0..ncols).rev() {
                val = val * u + self.scaled[[seg, j]] / small::<F>(j + 1);
            }
            let (hm, he) = normalize(h);
            let s = val * u * hm;
            if s.abs() >= floor_value::<F>() && s.is_finite() && !scale.is_nan() {
                let k = i64::from(exponent_of(scale)) - 1;
                return Xf::from_parts(s, k + i64::from(he));
            }
        }
        self.segment_primitive_extended(seg, x)
    }

    /// Primitive of piece `seg` at `x` in extended arithmetic.
    #[cold]
    #[inline(never)]
    fn segment_primitive_extended(&self, seg: usize, x: F) -> Xf<F> {
        let u = self.exact_local(seg, x);
        let val = horner_with(self.exact_row(seg).iter().copied(), 0, u, |j, c| {
            c / Xf::new(small::<F>(j + 1))
        });
        val * u * self.exact_width(seg)
    }

    /// `int_a^b` for `a <= b` inside the breakpoint range, as an extended number.  The
    /// pieces are added from left to right, in extended arithmetic unless every piece and
    /// every partial sum is of moderate size: a partial sum cannot overflow.
    fn integral(&self, a: F, b: F) -> InterpolateResult<Xf<F>> {
        let seg_a = self.find_segment(a)?;
        let seg_b = self.find_segment(b)?;
        let limits = |seg: usize| {
            let lo = if seg == seg_a {
                a
            } else {
                self.breakpoints[seg]
            };
            let hi = if seg == seg_b {
                b
            } else {
                self.breakpoints[seg + 1]
            };
            (lo, hi)
        };
        // ---- plain numbers
        let plain = || -> Option<F> {
            if self.ncols() > PLAIN_COLUMNS {
                return None;
            }
            let bound = moderate::<F>();
            let bound = bound * bound * bound;
            let mut total = F::zero();
            for seg in seg_a..=seg_b {
                let (lo, hi) = limits(seg);
                total = total
                    + (self.segment_primitive_plain(seg, hi)?
                        - self.segment_primitive_plain(seg, lo)?);
                if total.abs() > bound {
                    return None;
                }
            }
            Some(total)
        };
        if let Some(total) = plain() {
            return Ok(Xf::new(total));
        }
        // ---- extended numbers
        let mut total = Xf::zero();
        for seg in seg_a..=seg_b {
            let (lo, hi) = limits(seg);
            total = total + (self.segment_primitive(seg, hi) - self.segment_primitive(seg, lo));
        }
        Ok(total)
    }

    /// Definite integral over `[a, b]` (reversed limits give the negated integral).
    ///
    /// The integrals of the pieces are added in extended-exponent arithmetic: the result is
    /// returned whenever the integral itself is representable.
    ///
    /// # Errors
    ///
    /// Returns `OutOfBounds` if either limit lies outside the breakpoint range,
    /// `InvalidInput` if a limit is NaN, and `Overflow` if the integral exceeds the
    /// floating-point range.
    pub fn integrate(&self, a: F, b: F) -> InterpolateResult<F> {
        reject_nan(a, "integration bound")?;
        reject_nan(b, "integration bound")?;
        if a == b {
            return Ok(F::zero());
        }
        if a > b {
            return Ok(-self.integrate(b, a)?);
        }
        in_range(self.integral(a, b)?.to_f(), "piecewise polynomial integral")
    }

    /// `d^order/du^order` of the piece polynomials as exact scaled coefficients (no division
    /// by the width): column `j` is `a_{j+order} (j+order)!/j!`.  `None` if `order` exceeds
    /// the degree (the zero polynomial).
    fn u_derivative(&self, order: usize) -> InterpolateResult<Option<(Vec<Xf<F>>, usize)>> {
        let ncols = self.ncols();
        if order >= ncols {
            return Ok(None);
        }
        let new_cols = ncols - order;
        let mut out = Vec::with_capacity(self.n_segments() * new_cols);
        for seg in 0..self.n_segments() {
            let row = self.exact_row(seg);
            for j in 0..new_cols {
                let factor = falling_factorial::<F>(j + order, order);
                out.push(row[j + order] * Xf::new(factor));
            }
        }
        Ok(Some((out, new_cols)))
    }

    /// The `order`-th derivative as a new piecewise polynomial of degree `degree - order`
    /// (the zero polynomial, one column, once `order` exceeds the degree).
    ///
    /// The derivative of a piece of width `h` divides the scaled coefficients by `h` once per
    /// order.  The coefficients are kept in extended-exponent form, so this never fails for
    /// a valid polynomial; a derivative *value* that exceeds the floating-point range is
    /// reported when it is evaluated.  A piece of zero width has the zero derivative.
    pub fn differentiate(&self, order: usize) -> InterpolateResult<PiecewisePolynomial<F>> {
        if order == 0 {
            return Ok(self.clone());
        }
        let Some((mut exact, ncols)) = self.u_derivative(order)? else {
            return Ok(Self::from_scaled(
                self.breakpoints.clone(),
                vec![Xf::zero(); self.n_segments()],
                1,
            ));
        };
        for seg in 0..self.n_segments() {
            let h = self.exact_width(seg);
            for value in exact[seg * ncols..(seg + 1) * ncols].iter_mut() {
                if h.positive() {
                    for _ in 0..order {
                        *value = *value / h;
                    }
                } else {
                    *value = Xf::zero();
                }
            }
        }
        Ok(Self::from_scaled(self.breakpoints.clone(), exact, ncols))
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
        let Some((poly, ncols)) = self.u_derivative(order)? else {
            return Ok(Vec::new());
        };
        let mut zeros: Vec<(F, F)> = Vec::new();
        for seg in 0..self.n_segments() {
            let left = self.breakpoints[seg];
            let right = self.breakpoints[seg + 1];
            let h = right - left;
            let s_lo = left.max(lo);
            let s_hi = right.min(hi);
            // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(h > F::zero()) || s_lo > s_hi {
                continue;
            }
            // the roots do not depend on a common factor of the coefficients: divide by the
            // power of two of the largest one
            let exact_row = &poly[seg * ncols..(seg + 1) * ncols];
            let Some(e) = exact_row
                .iter()
                .filter(|a| !a.is_zero())
                .map(|a| a.exponent())
                .max()
            else {
                continue;
            };
            let row: Vec<F> = exact_row.iter().map(|a| a.scaled_to(e)).collect();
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

    /// Antiderivative as a new piecewise polynomial of one degree higher, equal to
    /// zero at the first breakpoint and continuous across all breakpoints.
    ///
    /// The coefficients (among them the integral accumulated up to each breakpoint) are kept
    /// in extended-exponent form, so this never fails for a valid polynomial; a value of the
    /// antiderivative that exceeds the floating-point range is reported when it is
    /// evaluated.
    pub fn antiderivative(&self) -> InterpolateResult<PiecewisePolynomial<F>> {
        let n_seg = self.n_segments();
        let ncols = self.ncols();
        let mut exact = Vec::with_capacity(n_seg * (ncols + 1));
        let mut accumulated = Xf::zero();
        for seg in 0..n_seg {
            let h = self.exact_width(seg);
            exact.push(accumulated);
            for (j, &a) in self.exact_row(seg).iter().enumerate() {
                exact.push(a / Xf::new(small::<F>(j + 1)) * h);
            }
            accumulated = accumulated + self.segment_primitive(seg, self.breakpoints[seg + 1]);
        }
        Ok(Self::from_scaled(
            self.breakpoints.clone(),
            exact,
            ncols + 1,
        ))
    }

    /// The polynomial with `y` subtracted (`p - y`).
    fn shifted(&self, y: F) -> PiecewisePolynomial<F> {
        let ncols = self.ncols();
        let mut exact = self.exact.clone();
        let shift = Xf::new(y);
        for seg in 0..self.n_segments() {
            exact[seg * ncols] = exact[seg * ncols] - shift;
        }
        Self::from_scaled(self.breakpoints.clone(), exact, ncols)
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
        require_tolerance(tolerance)?;
        for &(a, b) in bounds {
            reject_nan(a, "bound of a search interval")?;
            reject_nan(b, "bound of a search interval")?;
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
        require_tolerance(tolerance)?;
        for &(a, b) in bounds {
            reject_nan(a, "bound of a search interval")?;
            reject_nan(b, "bound of a search interval")?;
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

/// A piecewise cubic as a [`PiecewisePolynomial`] from the exact scaled coefficients
/// `[y_i, h s_i, q2, q3]` of its pieces (the power form in `u` of the cubic Hermite
/// polynomial, see `numerical_stability_modules::extended_exponent::HermitePieces`): no
/// power of a knot spacing and no slope `dy / dx` is formed, so the conversion is exact for
/// any knot spacing and any magnitude of the data.
pub(crate) fn piecewise_cubic_from_scaled<F: InterpolationFloat>(
    breakpoints: Array1<F>,
    rows: &[[Xf<F>; 4]],
) -> PiecewisePolynomial<F> {
    let exact: Vec<Xf<F>> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    PiecewisePolynomial::from_scaled(breakpoints, exact, 4)
}

/// The spline as a [`PiecewisePolynomial`], see [`piecewise_cubic_from_scaled`].
///
/// The quadratic and the cubic coefficient of a piece are taken from the second derivatives
/// of the spline at the knots, `q2 = h^2 M_i / 2`, `q3 = h^2 (M_{i+1} - M_i) / 6` (their own
/// linear system, see `spline_modules::systems`), not from the differences
/// `3 (y_{i+1} - y_i) - 2 h s_i - h s_{i+1}` and `h s_i + h s_{i+1} - 2 (y_{i+1} - y_i)` of
/// the Hermite form, which cancel on an interval that is short compared with its
/// neighbours.  Derivatives of the polynomial are therefore as accurate as
/// [`CubicSpline::derivative_n`].
fn cubic_spline_to_pp<F: InterpolationFloat + ToString>(
    spline: &CubicSpline<F>,
) -> PiecewisePolynomial<F> {
    let n_seg = spline.x().len() - 1;
    let moments = spline.moments();
    let two = Xf::<F>::int(2);
    let six = Xf::<F>::int(6);
    let rows: Vec<[Xf<F>; 4]> = (0..n_seg)
        .map(|seg| {
            let segment = spline.segment(seg);
            let mut row = spline.pieces().power_coefficients(&segment);
            if let Some(m) = moments {
                let h = difference(segment.xl, segment.xr);
                let (m0, m1) = (m.get(seg), m.get(seg + 1));
                row[2] = h * h * m0 / two;
                let source = spline.third_derivative_piece(seg);
                row[3] = if source == seg {
                    h * h * (m1 - m0) / six
                } else {
                    // an end piece of a not-a-knot spline: the third derivative of the
                    // piece next to it
                    let other = spline.segment(source);
                    let jump = m.get(source + 1) - m.get(source);
                    h * h * h * (jump / difference(other.xl, other.xr)) / six
                };
            }
            row
        })
        .collect();
    piecewise_cubic_from_scaled(spline.x().clone(), &rows)
}

// ---------------------------------------------------------------------------
// spline_derivative
// ---------------------------------------------------------------------------

/// Compute the n-th derivative of a cubic spline, returning a `PiecewisePolynomial`.
///
/// On each segment the spline is `a + b*(x-x_i) + c*(x-x_i)^2 + d*(x-x_i)^3`
/// (see [`CubicSpline::coeffs`]); the first derivative is `b + 2c*(x-x_i) + 3d*(x-x_i)^2`,
/// etc.  The computation runs on scaled coefficients in extended-exponent form: it always
/// succeeds, and the values of the result are correct whenever they are representable (see
/// the [module documentation](self)).  The quadratic and the cubic coefficient of every
/// piece come from the second derivatives of the spline at the knots, so the derivatives
/// are as accurate as [`CubicSpline::derivative_n`], also on an interval that is short
/// compared with its neighbours.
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

    /// The shortcuts on plain numbers (value, derivatives divided by the width itself,
    /// integral summed as plain numbers) give what the extended computation gives, bit for
    /// bit, on ordinary data; and a piecewise polynomial whose coefficients are far outside
    /// the floating-point range is still evaluated where its values are representable.
    #[test]
    fn plain_shortcuts_agree_with_the_extended_computation() {
        let x = array![0.0_f64, 0.5, 1.75, 2.0, 3.5];
        let y = array![1.0_f64, -0.25, 3.5, 3.0, 0.5];
        let spline = CubicSpline::new_not_a_knot(&x.view(), &y.view()).expect("spline");
        let pp = cubic_spline_to_pp(&spline);
        let anti = pp.antiderivative().expect("antiderivative");
        let slope = pp.differentiate(1).expect("derivative");
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0);
        let mut compared = 0;
        for poly in [&pp, &anti, &slope] {
            for seg in 0..poly.n_segments() {
                let (left, right) = (x[seg], x[seg + 1]);
                for k in 0..=8 {
                    let q = left + (right - left) * f64::from(k) / 8.0;
                    if q == right && seg + 1 < poly.n_segments() {
                        continue; // belongs to the next piece
                    }
                    for order in 0..=3 {
                        let fast = poly.derivative_n(q, order).expect("fast");
                        let width = poly.exact_width(seg);
                        let mut slow = poly.exact_u_derivative(seg, q, order);
                        for _ in 0..order {
                            slow = slow / width;
                        }
                        assert!(
                            same(fast, slow.to_f()),
                            "order {order} at {q}: {fast:e} vs {:e}",
                            slow.to_f()
                        );
                        compared += 1;
                    }
                    let fast = poly.integrate(x[0], q).expect("integral");
                    let mut slow = Xf::zero();
                    for piece in 0..=seg {
                        let upper = if piece == seg { q } else { x[piece + 1] };
                        slow = slow + poly.segment_primitive_extended(piece, upper);
                    }
                    assert!(
                        same(fast, slow.to_f()),
                        "integral to {q}: {fast:e} vs {:e}",
                        slow.to_f()
                    );
                    compared += 1;
                }
            }
        }
        assert!(compared > 400, "{compared}");

        // knots 1e-200 apart, data of size one: the second derivative has coefficients of
        // size 1e400, and values of that size
        let xs = x.mapv(|v| v * 1e-200);
        let tiny = CubicSpline::new_not_a_knot(&xs.view(), &y.view()).expect("spline");
        let d2 = spline_derivative(&tiny, 2).expect("the derivative is built in a scaled form");
        assert!(d2.coeffs().iter().any(|c| c.is_infinite()));
        assert!(matches!(
            d2.evaluate(1e-200),
            Err(InterpolateError::Overflow { .. })
        ));
        let d1 = spline_derivative(&tiny, 1).expect("first derivative");
        let want = spline_derivative(&spline, 1)
            .expect("first derivative")
            .evaluate(1.0)
            .expect("value");
        let got = d1.evaluate(1e-200).expect("value");
        assert!(
            (got - want * 1e200).abs() <= 1e-13 * (want * 1e200).abs(),
            "{got:e} vs {:e}",
            want * 1e200
        );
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
