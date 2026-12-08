//! Cubic and quintic Hermite splines.
//!
//! [`HermiteSpline`] is a piecewise polynomial that matches the function values and the first
//! derivatives (cubic, `scipy.interpolate.CubicHermiteSpline`) or the first and second
//! derivatives (quintic, `scipy.interpolate.BPoly.from_derivatives(x, [[y, y', y''], ..])`) at the
//! knots.
//!
//! # Representation
//!
//! Every piece is stored in the scaled local variable `t = (x - x_i) / h_i` (`h_i = x_{i+1} - x_i`),
//! with coefficients that carry the units of `y` (`a_0 = y_i`, `a_1 = h_i y'_i`, `a_2 = h_i^2 y''_i / 2`,
//! ...).  A derivative of order `k` is the scaled derivative divided by `h_i^k`, an integral is the
//! scaled integral times `h_i`.  The result is therefore accurate for knot spans anywhere in the
//! floating point range (1e-150 as well as 1e150), and it is invariant under scaling `x` and `y` by
//! powers of two.  A result that overflows the floating point range is reported as an error, a result
//! that underflows is the (honest) zero.
//!
//! # Evaluation conventions (those of SciPy's `PPoly`)
//!
//! * The pieces are half-open `[x_i, x_{i+1})` except the last one, which is closed: at a knot the
//!   piece to the right is used (so `derivative(2, x_i)` is the second derivative of the right
//!   piece), at the right end point the last piece.
//! * Outside the knot range the behaviour is selected by the [`ExtrapolateMode`]:
//!   `Extrapolate` continues the end pieces (SciPy `extrapolate=True`), `Nan` returns NaN (SciPy
//!   `extrapolate=False`), `Error` returns an error, `Nearest` evaluates the constant extension of the
//!   end values (value `y_0` / `y_{n-1}`, derivatives of order >= 1 are 0, the integral of the constant
//!   extension).  [`HermiteSpline::with_periodic_extension`] switches to SciPy's
//!   `extrapolate='periodic'` (out-of-range arguments are wrapped into `[x_0, x_{n-1}]`).
//! * A NaN argument gives NaN.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::Float;

use crate::error::{InterpolateError, InterpolateResult};
use crate::ExtrapolateMode;

/// Hermite spline interpolation with derivative constraints.
///
/// Hermite splines allow direct control over function values and derivatives
/// at each data point. This makes them useful for applications where specific
/// derivative conditions need to be enforced, such as ensuring continuity of
/// acceleration in physics simulations or creating smooth animations.
///
/// The Hermite spline implementation supports:
/// - Cubic Hermite interpolation (piecewise cubic polynomials, values and first derivatives)
/// - Quintic Hermite interpolation (values, first and second derivatives; `C^2` for consistent data)
/// - Customizable derivative constraints at each data point
/// - Various extrapolation modes (see the [module documentation](self))
///
/// # SciPy correspondence
///
/// `HermiteSpline::new(x, y, Some(dydx), DerivativeSpec::Direct, mode)` is
/// `scipy.interpolate.CubicHermiteSpline(x, y, dydx, extrapolate=...)`, `new_quintic` is
/// `scipy.interpolate.BPoly.from_derivatives(x, [[y, y', y''], ..])`; `derivative(nu, x)` is
/// `s(x, nu)`, `integrate(a, b)` is `s.integrate(a, b)`, `antiderivative(x)` is
/// `s.antiderivative()(x) - s.antiderivative()(x[0])`.
#[derive(Debug, Clone)]
pub struct HermiteSpline<T: Float> {
    x: Array1<T>,
    y: Array1<T>,
    derivatives: Array1<T>,
    second_derivatives: Option<Array1<T>>,
    /// Per interval the coefficients `a_0 .. a_order` of the piece in `t = (x - x_i) / h_i`.
    coeffs: Array2<T>,
    /// Interval widths `h_i`.
    widths: Array1<T>,
    order: usize,
    extrapolate: ExtrapolateMode,
    periodic: bool,
}

/// Derivative specification options for Hermite splines
///
/// The estimation rules are the ones of `numpy.gradient(y, x, edge_order=1)`: at an interior knot
/// the derivative of the parabola through the knot and its two neighbours,
/// `(h_left * m_right + h_right * m_left) / (h_left + h_right)` with the slopes `m` of the adjacent
/// intervals, at the end points the slope of the adjacent interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DerivativeSpec<T: Float> {
    /// Use the provided derivative values directly
    Direct,
    /// Automatically calculate the derivatives as `numpy.gradient(y, x, edge_order=1)` does
    Estimated,
    /// The estimated derivatives, with the derivative at one knot replaced
    /// (index of point, derivative value)
    Fixed(usize, T),
    /// The estimated derivatives, with zero derivatives at both end points
    ZeroAtEndpoints,
    /// The estimated derivatives, with the derivative at the last knot set to the derivative at
    /// the first knot (the one-sided estimate there) so that a periodic continuation is `C^1`.
    /// The end values must agree: `|y_0 - y_{n-1}| <= 1e-5 max|y|`.
    Periodic,
}

fn cst<T: Float>(v: f64) -> T {
    T::from(v).unwrap_or_else(T::nan)
}

/// `j (j-1) ... (j-k+1)` (the factor of the k-th derivative of `t^j`), `k <= j`.
fn falling<T: Float>(j: usize, k: usize) -> T {
    let mut f = T::one();
    for m in 0..k {
        f = f * cst::<T>((j - m) as f64);
    }
    f
}

/// Where an argument is evaluated.
enum Loc<T> {
    /// The polynomial piece `piece` at the argument.
    Piece(usize, T),
    /// The constant extension of the left (`false`) or right (`true`) end value.
    Edge(bool),
    /// NaN.
    Nan,
}

impl<T: Float + std::fmt::Display> HermiteSpline<T> {
    fn validate_nodes(x: &ArrayView1<T>, y: &ArrayView1<T>) -> InterpolateResult<()> {
        if x.len() != y.len() {
            return Err(InterpolateError::DimensionMismatch(format!(
                "Input arrays must have the same length, got {} and {}",
                x.len(),
                y.len()
            )));
        }
        if x.len() < 2 {
            return Err(InterpolateError::InvalidValue(
                "At least two data points are required".to_string(),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::InvalidValue(
                "x and y values must be finite".to_string(),
            ));
        }
        for i in 1..x.len() {
            // spelled out so that no comparison involves a NaN (excluded above)
            if x[i] <= x[i - 1] || !(x[i] - x[i - 1]).is_finite() {
                return Err(InterpolateError::InvalidValue(
                    "x values must be strictly increasing (with finite spacing)".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Creates a new cubic Hermite spline interpolator.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinates of the data points, must be finite and strictly increasing
    /// * `y` - The y-coordinates of the data points
    /// * `derivatives` - Derivative values at each data point; required for
    ///   [`DerivativeSpec::Direct`] and rejected for every other specification (which compute
    ///   the derivatives themselves)
    /// * `deriv_spec` - Specification for how to handle derivatives
    /// * `extrapolate` - How to handle points outside the domain of the data
    ///
    /// # Returns
    ///
    /// A `HermiteSpline` object which can be used to interpolate values at arbitrary points.
    ///
    /// # Errors
    ///
    /// Fails for fewer than two points, mismatching lengths, non-finite or non-increasing `x`,
    /// non-finite data, a missing / superfluous derivative array, a `Fixed` index out of range,
    /// periodic data whose end values differ by more than `1e-5 max|y|`, and when a scaled
    /// coefficient (`derivative * knot spacing`) overflows.
    pub fn new(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        derivatives: Option<&ArrayView1<T>>,
        deriv_spec: DerivativeSpec<T>,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        Self::validate_nodes(x, y)?;

        if derivatives.is_some() && deriv_spec != DerivativeSpec::Direct {
            return Err(InterpolateError::InvalidValue(
                "derivative values were supplied but the derivative specification computes the \
                 derivatives itself; use DerivativeSpec::Direct to use them"
                    .to_string(),
            ));
        }

        let derived_values = match (derivatives, deriv_spec) {
            (Some(derivs), DerivativeSpec::Direct) => {
                if derivs.len() != x.len() {
                    return Err(InterpolateError::DimensionMismatch(format!(
                        "Derivative array must have the same length as x and y, got {} and {}",
                        derivs.len(),
                        x.len()
                    )));
                }
                if derivs.iter().any(|v| !v.is_finite()) {
                    return Err(InterpolateError::InvalidValue(
                        "derivative values must be finite".to_string(),
                    ));
                }
                derivs.to_owned()
            }
            (None, DerivativeSpec::Direct) => {
                return Err(InterpolateError::InvalidValue(
                    "Derivative array must be provided when DerivativeSpec::Direct is used"
                        .to_string(),
                ));
            }
            (_, DerivativeSpec::Estimated) => Self::estimate_derivatives(x, y)?,
            (_, DerivativeSpec::Fixed(idx, val)) => {
                if idx >= x.len() {
                    return Err(InterpolateError::InvalidValue(format!(
                        "Fixed derivative index {} is out of bounds for array of length {}",
                        idx,
                        x.len()
                    )));
                }
                if !val.is_finite() {
                    return Err(InterpolateError::InvalidValue(
                        "the fixed derivative value must be finite".to_string(),
                    ));
                }
                let mut derivs = Self::estimate_derivatives(x, y)?;
                derivs[idx] = val;
                derivs
            }
            (_, DerivativeSpec::ZeroAtEndpoints) => {
                let mut derivs = Self::estimate_derivatives(x, y)?;
                let last_idx = derivs.len() - 1;
                derivs[0] = T::zero();
                derivs[last_idx] = T::zero();
                derivs
            }
            (_, DerivativeSpec::Periodic) => {
                let last = y.len() - 1;
                let ymax = y.iter().fold(T::zero(), |m, v| m.max(v.abs()));
                // scale-free acceptance: the end values agree to 1e-5 of the data magnitude
                if (y[0] - y[last]).abs() > cst::<T>(1e-5) * ymax {
                    return Err(InterpolateError::InvalidValue(
                        "For periodic derivatives, the y values at the end points must agree \
                         (|y_first - y_last| <= 1e-5 max|y|)"
                            .to_string(),
                    ));
                }
                let mut derivs = Self::estimate_derivatives(x, y)?;
                let first_deriv = derivs[0];
                derivs[last] = first_deriv;
                derivs
            }
        };

        let x_owned = x.to_owned();
        let y_owned = y.to_owned();
        let (coeffs, widths) = Self::compute_cubic(&x_owned, &y_owned, &derived_values)?;

        Ok(Self {
            x: x_owned,
            y: y_owned,
            derivatives: derived_values,
            second_derivatives: None,
            coeffs,
            widths,
            order: 3,
            extrapolate,
            periodic: false,
        })
    }

    /// Creates a new Hermite spline of higher order (quintic).
    ///
    /// On every interval the unique polynomial of degree 5 that matches the value, the first and
    /// the second derivative at both end points
    /// (`scipy.interpolate.BPoly.from_derivatives(x, [[y, y', y''], ..])`).  The spline is `C^2`
    /// when the supplied second derivatives are the second derivatives of the same smooth function.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinates of the data points, must be finite and strictly increasing
    /// * `y` - The y-coordinates of the data points
    /// * `first_derivs` - First derivatives at each data point
    /// * `second_derivs` - Second derivatives at each data point
    /// * `extrapolate` - How to handle points outside the domain of the data
    ///
    /// # Returns
    ///
    /// A `HermiteSpline` object which can be used to interpolate values at arbitrary points.
    pub fn new_quintic(
        x: &ArrayView1<T>,
        y: &ArrayView1<T>,
        first_derivs: &ArrayView1<T>,
        second_derivs: &ArrayView1<T>,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        if x.len() != y.len() || x.len() != first_derivs.len() || x.len() != second_derivs.len() {
            return Err(InterpolateError::DimensionMismatch(
                "All input arrays must have the same length".to_string(),
            ));
        }
        Self::validate_nodes(x, y)?;
        if first_derivs.iter().any(|v| !v.is_finite())
            || second_derivs.iter().any(|v| !v.is_finite())
        {
            return Err(InterpolateError::InvalidValue(
                "derivative values must be finite".to_string(),
            ));
        }

        let x_owned = x.to_owned();
        let y_owned = y.to_owned();
        let first_owned = first_derivs.to_owned();
        let second_owned = second_derivs.to_owned();
        let (coeffs, widths) =
            Self::compute_quintic(&x_owned, &y_owned, &first_owned, &second_owned)?;

        Ok(Self {
            x: x_owned,
            y: y_owned,
            derivatives: first_owned,
            second_derivatives: Some(second_owned),
            coeffs,
            widths,
            order: 5,
            extrapolate,
            periodic: false,
        })
    }

    /// Switch to periodic extension (SciPy `extrapolate='periodic'`): an argument outside
    /// `[x_0, x_{n-1}]` is mapped to `x_0 + (x - x_0) mod (x_{n-1} - x_0)`, derivatives are
    /// those of the wrapped argument, and integrals run over whole periods plus a remainder.
    /// Arguments inside the knot range are evaluated directly.  This overrides the
    /// [`ExtrapolateMode`] for out-of-range arguments.
    pub fn with_periodic_extension(mut self) -> Self {
        self.periodic = true;
        self
    }

    /// Estimate derivatives at the knots: `numpy.gradient(y, x, edge_order=1)`.
    ///
    /// Interior knots use the three-point formula (derivative of the parabola through the knot and
    /// its neighbours) written as a convex combination of the two adjacent slopes, the end
    /// points the slope of the adjacent interval.
    fn estimate_derivatives(x: &ArrayView1<T>, y: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        let n = x.len();
        if n < 2 {
            return Err(InterpolateError::InvalidValue(
                "At least two data points are required to estimate derivatives".to_string(),
            ));
        }
        let slope = |i: usize| (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        let mut derivs = Array1::zeros(n);
        for i in 1..n - 1 {
            let h1 = x[i] - x[i - 1];
            let h2 = x[i + 1] - x[i];
            let total = h1 + h2;
            derivs[i] = slope(i - 1) * (h2 / total) + slope(i) * (h1 / total);
        }
        derivs[0] = slope(0);
        derivs[n - 1] = slope(n - 2);
        if derivs.iter().any(|v| !v.is_finite()) {
            return Err(InterpolateError::ComputationError(
                "estimated derivative overflows the floating point range".to_string(),
            ));
        }
        Ok(derivs)
    }

    fn overflow_error(piece: usize) -> InterpolateError {
        InterpolateError::ComputationError(format!(
            "the scaled Hermite coefficients of interval {piece} overflow the floating point range"
        ))
    }

    /// Cubic pieces in the scaled variable `t`:
    /// `p(t) = y_0 + t (s_0 + t (c_2 + t c_3))` with `s_k = h m_k`,
    /// `c_2 = 3 (y_1 - y_0) - 2 s_0 - s_1`, `c_3 = -2 (y_1 - y_0) + s_0 + s_1`.
    fn compute_cubic(
        x: &Array1<T>,
        y: &Array1<T>,
        derivatives: &Array1<T>,
    ) -> InterpolateResult<(Array2<T>, Array1<T>)> {
        let nm1 = x.len() - 1;
        let mut coeffs = Array2::zeros((nm1, 4));
        let mut widths = Array1::zeros(nm1);
        let two = cst::<T>(2.0);
        let three = cst::<T>(3.0);
        for i in 0..nm1 {
            let h = x[i + 1] - x[i];
            widths[i] = h;
            let delta = y[i + 1] - y[i];
            let s0 = derivatives[i] * h;
            let s1 = derivatives[i + 1] * h;
            let row = [
                y[i],
                s0,
                three * delta - two * s0 - s1,
                s0 + s1 - two * delta,
            ];
            if row.iter().any(|v| !v.is_finite()) {
                return Err(Self::overflow_error(i));
            }
            for (j, &v) in row.iter().enumerate() {
                coeffs[[i, j]] = v;
            }
        }
        Ok((coeffs, widths))
    }

    /// Quintic pieces in the scaled variable `t`: `a_0 = y_0`, `a_1 = h m_0`, `a_2 = h^2 q_0 / 2`
    /// (`m`, `q` the first and second derivatives) and, with
    /// `D = y_1 - y_0 - a_1 - a_2`, `D_1 = h m_1 - a_1 - 2 a_2`, `D_2 = h^2 q_1 - 2 a_2`:
    /// `a_3 = 10 D - 4 D_1 + D_2 / 2`, `a_4 = -15 D + 7 D_1 - D_2`, `a_5 = 6 D - 3 D_1 + D_2 / 2`.
    fn compute_quintic(
        x: &Array1<T>,
        y: &Array1<T>,
        first: &Array1<T>,
        second: &Array1<T>,
    ) -> InterpolateResult<(Array2<T>, Array1<T>)> {
        let nm1 = x.len() - 1;
        let mut coeffs = Array2::zeros((nm1, 6));
        let mut widths = Array1::zeros(nm1);
        let half = cst::<T>(0.5);
        for i in 0..nm1 {
            let h = x[i + 1] - x[i];
            widths[i] = h;
            let a1 = first[i] * h;
            let a2 = (second[i] * h) * h * half;
            let b1 = first[i + 1] * h;
            let q1 = (second[i + 1] * h) * h;
            let big_d = ((y[i + 1] - y[i]) - a1) - a2;
            let d1 = (b1 - a1) - (a2 + a2);
            let d2 = q1 - (a2 + a2);
            let ten = cst::<T>(10.0);
            let row = [
                y[i],
                a1,
                a2,
                ten * big_d - cst::<T>(4.0) * d1 + half * d2,
                cst::<T>(7.0) * d1 - cst::<T>(15.0) * big_d - d2,
                cst::<T>(6.0) * big_d - cst::<T>(3.0) * d1 + half * d2,
            ];
            if row.iter().any(|v| !v.is_finite()) {
                return Err(Self::overflow_error(i));
            }
            for (j, &v) in row.iter().enumerate() {
                coeffs[[i, j]] = v;
            }
        }
        Ok((coeffs, widths))
    }

    /// Largest piece index `i` in `0..n-1` with `x_i <= xval` (0 if `xval < x_0`).
    fn find_piece(&self, xval: T) -> usize {
        let n = self.x.len();
        let mut lo = 0usize;
        let mut hi = n - 1; // invariant: x[lo] <= xval (or lo = 0), x[hi] > xval or hi = n - 1
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.x[mid] <= xval {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn wrap(&self, xval: T) -> T {
        let x0 = self.x[0];
        let xn = self.x[self.x.len() - 1];
        let period = xn - x0;
        let mut r = (xval - x0) % period;
        if r < T::zero() {
            r = r + period;
        }
        let wrapped = x0 + r;
        if wrapped > xn {
            xn
        } else {
            wrapped
        }
    }

    fn locate(&self, xval: T) -> InterpolateResult<Loc<T>> {
        let n = self.x.len();
        if xval.is_nan() {
            return Ok(Loc::Nan);
        }
        let x0 = self.x[0];
        let xn = self.x[n - 1];
        if xval >= x0 && xval <= xn {
            return Ok(Loc::Piece(self.find_piece(xval), xval));
        }
        if self.periodic {
            if !xval.is_finite() {
                return Ok(Loc::Nan);
            }
            let w = self.wrap(xval);
            return Ok(Loc::Piece(self.find_piece(w), w));
        }
        match self.extrapolate {
            ExtrapolateMode::Extrapolate => {
                let idx = if xval < x0 { 0 } else { n - 2 };
                Ok(Loc::Piece(idx, xval))
            }
            ExtrapolateMode::Nearest => Ok(Loc::Edge(xval > xn)),
            ExtrapolateMode::Error => Err(InterpolateError::OutOfBounds(format!(
                "x value {xval} is outside the interpolation range [{x0}, {xn}]"
            ))),
            ExtrapolateMode::Nan => Ok(Loc::Nan),
        }
    }

    /// `k`-th derivative of piece `idx` at `xval`.
    fn piece_derivative(&self, idx: usize, xval: T, k: usize) -> InterpolateResult<T> {
        let degree = self.order;
        if k > degree {
            return Ok(T::zero());
        }
        let h = self.widths[idx];
        let t = (xval - self.x[idx]) / h;
        // Horner on the k-th derivative of the scaled polynomial
        let mut acc = T::zero();
        for j in (k..=degree).rev() {
            acc = acc * t + self.coeffs[[idx, j]] * falling::<T>(j, k);
        }
        for _ in 0..k {
            acc = acc / h;
        }
        if acc.is_finite() || !xval.is_finite() {
            Ok(acc)
        } else {
            Err(InterpolateError::ComputationError(format!(
                "the derivative of order {k} at x = {xval} is outside the floating point range"
            )))
        }
    }

    fn derivative_single(&self, k: usize, xval: T) -> InterpolateResult<T> {
        match self.locate(xval)? {
            Loc::Nan => Ok(T::nan()),
            Loc::Edge(right) => {
                if k == 0 {
                    Ok(if right {
                        self.y[self.y.len() - 1]
                    } else {
                        self.y[0]
                    })
                } else {
                    Ok(T::zero())
                }
            }
            Loc::Piece(idx, xv) => self.piece_derivative(idx, xv, k),
        }
    }

    /// Evaluate the Hermite spline at the given points.
    ///
    /// # Arguments
    ///
    /// * `xnew` - The points at which to evaluate the spline
    ///
    /// # Returns
    ///
    /// A `Result` containing the interpolated values at the given points.
    pub fn evaluate(&self, xnew: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &xi) in xnew.iter().enumerate() {
            result[i] = self.evaluate_single(xi)?;
        }
        Ok(result)
    }

    /// Evaluate the Hermite spline at a single point.
    fn evaluate_single(&self, xval: T) -> InterpolateResult<T> {
        self.derivative_single(0, xval)
    }

    /// Calculate the derivative of the given order of the Hermite spline at the given points.
    ///
    /// Derivatives are piecewise (the piece to the right of a knot, the last piece at the right
    /// end point); an order above the degree gives 0.
    ///
    /// # Arguments
    ///
    /// * `deriv_order` - The order of the derivative (1 for first derivative, 2 for second, etc.)
    /// * `xnew` - The points at which to evaluate the derivative
    ///
    /// # Returns
    ///
    /// A `Result` containing the derivative values at the given points; an error where the
    /// derivative overflows the floating point range.
    pub fn derivative(
        &self,
        deriv_order: usize,
        xnew: &ArrayView1<T>,
    ) -> InterpolateResult<Array1<T>> {
        let mut result = Array1::zeros(xnew.len());
        for (i, &xi) in xnew.iter().enumerate() {
            result[i] = self.derivative_single(deriv_order, xi)?;
        }
        Ok(result)
    }

    /// Get the first derivative values at the data points.
    pub fn get_derivatives(&self) -> &Array1<T> {
        &self.derivatives
    }

    /// Get the second derivative values at the data points (quintic splines only).
    pub fn get_second_derivatives(&self) -> Option<&Array1<T>> {
        self.second_derivatives.as_ref()
    }

    /// Get the order of the Hermite spline (3 for cubic, 5 for quintic).
    pub fn get_order(&self) -> usize {
        self.order
    }

    /// `int_{ca}^{cb}` of piece `idx` (the piece polynomial is extended beyond its interval).
    ///
    /// In the scaled variable `int = (cb - ca) sum_j a_j g_j / (j + 1)` with
    /// `g_j = sum_{m=0}^{j} t_b^m t_a^{j-m}` (no cancellation between `t_b^{j+1}` and `t_a^{j+1}`).
    fn piece_integral(&self, idx: usize, ca: T, cb: T) -> T {
        let h = self.widths[idx];
        let ta = (ca - self.x[idx]) / h;
        let tb = (cb - self.x[idx]) / h;
        let mut g = T::one();
        let mut tb_pow = T::one();
        let mut total = self.coeffs[[idx, 0]];
        for j in 1..=self.order {
            tb_pow = tb_pow * tb;
            g = g * ta + tb_pow;
            total = total + self.coeffs[[idx, j]] * g / cst::<T>((j + 1) as f64);
        }
        (cb - ca) * total
    }

    /// Integral over `[lo, hi]` (`lo <= hi`) of the extension that continues the end pieces.
    fn integrate_extended(&self, lo: T, hi: T) -> T {
        let n = self.x.len();
        let x0 = self.x[0];
        let xn = self.x[n - 1];
        let first = if lo <= x0 { 0 } else { self.find_piece(lo) };
        let last = if hi >= xn { n - 2 } else { self.find_piece(hi) };
        let mut total = T::zero();
        for i in first..=last {
            let ca = if i == first { lo } else { self.x[i] };
            let cb = if i == last { hi } else { self.x[i + 1] };
            total = total + self.piece_integral(i, ca, cb);
        }
        total
    }

    fn integrate_periodic(&self, lo: T, hi: T) -> T {
        let n = self.x.len();
        let x0 = self.x[0];
        let xn = self.x[n - 1];
        let period = xn - x0;
        let interval = hi - lo;
        let n_periods = (interval / period).floor();
        let left = interval - n_periods * period;
        let mut total = T::zero();
        if n_periods > T::zero() {
            total = n_periods * self.integrate_extended(x0, xn);
        }
        let mut a = (lo - x0) % period;
        if a < T::zero() {
            a = a + period;
        }
        let a = x0 + a;
        let b = a + left;
        if b <= xn {
            total = total + self.integrate_extended(a, b);
        } else {
            total = total + self.integrate_extended(a, xn);
            total = total + self.integrate_extended(x0, x0 + (left + a - xn));
        }
        total
    }

    /// Compute the definite integral of the Hermite spline over an interval.
    ///
    /// Outside the knot range the mode applies: `Extrapolate` integrates the continued end
    /// pieces, `Nan` returns NaN (SciPy `extrapolate=False`), `Error` fails, `Nearest` integrates
    /// the constant extension of the end values, a periodic extension integrates whole periods plus
    /// a remainder (SciPy `extrapolate='periodic'`).  `integrate(b, a) = -integrate(a, b)`.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower bound of the interval
    /// * `b` - Upper bound of the interval
    ///
    /// # Returns
    ///
    /// The definite integral of the Hermite spline over [a, b]
    pub fn integrate(&self, a: T, b: T) -> InterpolateResult<T> {
        if a.is_nan() || b.is_nan() {
            return Ok(T::nan());
        }
        let (lo, hi, negate) = if b < a { (b, a, true) } else { (a, b, false) };
        let n = self.x.len();
        let x0 = self.x[0];
        let xn = self.x[n - 1];
        let sign = |v: T| if negate { -v } else { v };

        if self.periodic {
            if !lo.is_finite() || !hi.is_finite() {
                return Ok(T::nan());
            }
            return Ok(sign(self.integrate_periodic(lo, hi)));
        }
        if lo < x0 || hi > xn {
            match self.extrapolate {
                ExtrapolateMode::Extrapolate => {}
                ExtrapolateMode::Nan => return Ok(T::nan()),
                ExtrapolateMode::Error => {
                    return Err(InterpolateError::OutOfBounds(format!(
                        "Integration bounds [{lo}, {hi}] are outside the interpolation range [{x0}, {xn}]"
                    )));
                }
                ExtrapolateMode::Nearest => {
                    let mut total = T::zero();
                    if lo < x0 {
                        total = total + (hi.min(x0) - lo) * self.y[0];
                    }
                    if hi > xn {
                        total = total + (hi - lo.max(xn)) * self.y[n - 1];
                    }
                    let ia = lo.max(x0);
                    let ib = hi.min(xn);
                    if ia < ib {
                        total = total + self.integrate_extended(ia, ib);
                    }
                    return Ok(sign(total));
                }
            }
        }
        let total = self.integrate_extended(lo, hi);
        if total.is_finite() || !lo.is_finite() || !hi.is_finite() {
            Ok(sign(total))
        } else {
            Err(InterpolateError::ComputationError(
                "the integral is outside the floating point range".to_string(),
            ))
        }
    }

    /// The antiderivative `A(x) = int_{x_0}^{x} s(u) du` (the one with `A(x_0) = 0`, continuous and
    /// continuously differentiable) at the given points, with the extrapolation behaviour of
    /// [`integrate`](Self::integrate).
    ///
    /// # Arguments
    ///
    /// * `xnew` - The points at which to evaluate the antiderivative
    pub fn antiderivative(&self, xnew: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        let x0 = self.x[0];
        let mut out = Array1::zeros(xnew.len());
        for (i, &v) in xnew.iter().enumerate() {
            out[i] = self.integrate(x0, v)?;
        }
        Ok(out)
    }
}

/// Creates a cubic Hermite spline with automatically calculated derivatives
/// (`numpy.gradient(y, x, edge_order=1)`, see [`DerivativeSpec::Estimated`]).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the Hermite spline interpolator.
#[allow(dead_code)]
pub fn make_hermite_spline<T: Float + std::fmt::Display>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<HermiteSpline<T>> {
    HermiteSpline::new(x, y, None, DerivativeSpec::Estimated, extrapolate)
}

/// Creates a cubic Hermite spline with explicitly provided derivatives
/// (`scipy.interpolate.CubicHermiteSpline`).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points
/// * `derivatives` - The derivative values at each data point
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the Hermite spline interpolator.
#[allow(dead_code)]
pub fn make_hermite_spline_with_derivatives<T: Float + std::fmt::Display>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    derivatives: &ArrayView1<T>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<HermiteSpline<T>> {
    HermiteSpline::new(x, y, Some(derivatives), DerivativeSpec::Direct, extrapolate)
}

/// Creates a cubic Hermite spline with zero derivatives at endpoints
/// (estimated derivatives in the interior, see [`DerivativeSpec::ZeroAtEndpoints`]).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the Hermite spline interpolator.
#[allow(dead_code)]
pub fn make_natural_hermite_spline<T: Float + std::fmt::Display>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<HermiteSpline<T>> {
    HermiteSpline::new(x, y, None, DerivativeSpec::ZeroAtEndpoints, extrapolate)
}

/// Creates a cubic Hermite spline whose end derivatives agree
/// (see [`DerivativeSpec::Periodic`]).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points (first and last must agree to `1e-5 max|y|`)
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the Hermite spline interpolator.
#[allow(dead_code)]
pub fn make_periodic_hermite_spline<T: Float + std::fmt::Display>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<HermiteSpline<T>> {
    HermiteSpline::new(x, y, None, DerivativeSpec::Periodic, extrapolate)
}

/// Creates a quintic Hermite spline with explicitly provided first and second derivatives
/// (`scipy.interpolate.BPoly.from_derivatives(x, [[y, y', y''], ..])`).
///
/// # Arguments
///
/// * `x` - The x-coordinates of the data points
/// * `y` - The y-coordinates of the data points
/// * `first_derivs` - The first derivative values at each data point
/// * `second_derivs` - The second derivative values at each data point
/// * `extrapolate` - How to handle points outside the domain of the data
///
/// # Returns
///
/// A `Result` containing the Hermite spline interpolator.
#[allow(dead_code)]
pub fn make_quintic_hermite_spline<T: Float + std::fmt::Display>(
    x: &ArrayView1<T>,
    y: &ArrayView1<T>,
    first_derivs: &ArrayView1<T>,
    second_derivs: &ArrayView1<T>,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<HermiteSpline<T>> {
    HermiteSpline::new_quintic(x, y, first_derivs, second_derivs, extrapolate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::Array;

    #[test]
    fn test_hermite_spline_creation() {
        let x = Array::linspace(0.0, 10.0, 11);
        let y = x.mapv(|v| v.powi(2));

        // Create with estimated derivatives
        let spline = make_hermite_spline(&x.view(), &y.view(), ExtrapolateMode::Error)
            .expect("Operation failed");

        // Check that derivatives were computed
        assert_eq!(spline.get_derivatives().len(), x.len());
        assert_eq!(spline.get_order(), 3); // Should be cubic
    }

    #[test]
    fn test_hermite_spline_with_derivatives() {
        let x = Array::linspace(0.0, 10.0, 11);
        let y = x.mapv(|v| v.powi(2));

        // For y = x^2, the derivative is 2*x
        let derivatives = x.mapv(|v| v * 2.0);

        // Create with explicit derivatives
        let spline = make_hermite_spline_with_derivatives(
            &x.view(),
            &y.view(),
            &derivatives.view(),
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        // Test interpolation at data points
        for i in 0..x.len() {
            let eval = spline.evaluate_single(x[i]).expect("Operation failed");
            assert_abs_diff_eq!(eval, y[i], epsilon = 1e-6);
        }

        // Test interpolation between data points
        let xnew = Array::linspace(0.5, 9.5, 10);
        let y_exact = xnew.mapv(|v| v.powi(2));

        let y_interp = spline.evaluate(&xnew.view()).expect("Operation failed");

        // Since we provided exact derivatives, the interpolation should be very accurate
        for i in 0..y_interp.len() {
            assert_abs_diff_eq!(y_interp[i], y_exact[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_natural_hermite_spline() {
        let x = Array::linspace(0.0, 10.0, 11);
        let y = x.mapv(|v| v.powi(2));

        // Create with zero endpoint derivatives
        let spline = make_natural_hermite_spline(&x.view(), &y.view(), ExtrapolateMode::Error)
            .expect("Operation failed");

        // Check that the derivatives at endpoints are zero
        let derivs = spline.get_derivatives();
        assert_abs_diff_eq!(derivs[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(derivs[derivs.len() - 1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_hermite_spline_derivatives() {
        let x = Array::linspace(0.0, 10.0, 11);
        let y = x.mapv(|v| v.powi(2));

        // For y = x^2, the derivative is 2*x
        let derivatives = x.mapv(|v| v * 2.0);

        let spline = make_hermite_spline_with_derivatives(
            &x.view(),
            &y.view(),
            &derivatives.view(),
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        // Test first derivatives
        let x_test = Array::from_vec(vec![2.5, 5.0, 7.5]);
        let deriv1 = spline
            .derivative(1, &x_test.view())
            .expect("Operation failed");

        // Expected derivatives: 2*x
        let expected_deriv1 = x_test.mapv(|v| 2.0 * v);

        for i in 0..deriv1.len() {
            assert_abs_diff_eq!(deriv1[i], expected_deriv1[i], epsilon = 1e-6);
        }

        // Test second derivatives (should be 2 for y = x^2)
        let deriv2 = spline
            .derivative(2, &x_test.view())
            .expect("Operation failed");

        for i in 0..deriv2.len() {
            assert_abs_diff_eq!(deriv2[i], 2.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_periodic_hermite_spline() {
        // Create a sine wave from 0 to 2π (periodic function)
        let x = Array::linspace(0.0, 2.0 * std::f64::consts::PI, 11);
        let y = x.mapv(|v| v.sin());

        // Create periodic Hermite spline
        let spline =
            make_periodic_hermite_spline(&x.view(), &y.view(), ExtrapolateMode::Extrapolate)
                .expect("Operation failed");

        // Check that derivatives at endpoints match (since it's periodic)
        let derivs = spline.get_derivatives();
        // The derivatives should match for a periodic spline
        assert_abs_diff_eq!(derivs[0], derivs[derivs.len() - 1], epsilon = 1e-6);

        // Test interpolation at data points - should match exactly
        for i in 0..x.len() {
            let eval = spline.evaluate_single(x[i]).expect("Operation failed");
            assert_abs_diff_eq!(eval, y[i], epsilon = 1e-6);
        }

        // Test interpolation inside the domain
        let x_test = Array::from_vec(vec![std::f64::consts::PI / 2.0, std::f64::consts::PI]);
        let y_test = spline.evaluate(&x_test.view()).expect("Operation failed");

        // sin(π/2) = 1.0, sin(π) = 0.0
        // Hermite splines with 11 points give good but not perfect accuracy
        assert_abs_diff_eq!(y_test[0], 1.0, epsilon = 5e-3);
        assert_abs_diff_eq!(y_test[1], 0.0, epsilon = 5e-3);
    }

    #[test]
    fn test_quintic_hermite_spline() {
        let x = Array::linspace(0.0, 10.0, 11);
        let y = x.mapv(|v| v.powi(2));

        // For y = x^2, the first derivative is 2*x and second derivative is 2
        let first_derivs = x.mapv(|v| v * 2.0);
        let second_derivs = Array::from_elem(x.len(), 2.0);

        // Create quintic Hermite spline
        let spline = make_quintic_hermite_spline(
            &x.view(),
            &y.view(),
            &first_derivs.view(),
            &second_derivs.view(),
            ExtrapolateMode::Error,
        )
        .expect("Operation failed");

        assert_eq!(spline.get_order(), 5); // Should be quintic

        // Test interpolation at data points
        for i in 0..x.len() {
            let eval = spline.evaluate_single(x[i]).expect("Operation failed");
            assert_abs_diff_eq!(eval, y[i], epsilon = 1e-6);
        }

        // Test interpolation between data points
        let xnew = Array::linspace(0.5, 9.5, 10);
        let y_exact = xnew.mapv(|v| v.powi(2));

        let y_interp = spline.evaluate(&xnew.view()).expect("Operation failed");

        // Since we provided exact derivatives, the interpolation should be very accurate
        for i in 0..y_interp.len() {
            assert_abs_diff_eq!(y_interp[i], y_exact[i], epsilon = 1e-6);
        }
    }
}
