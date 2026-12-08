//! `PPoly`: piecewise polynomials with the semantics of `scipy.interpolate.PPoly`.
//!
//! Coefficient layout (SciPy's): `c[[r, i]]` is the coefficient of `(x - x_i)^(k-1-r)` on the
//! interval `[x_i, x_{i+1})`, i.e. the *highest power comes first* (`c` has shape `(k, m)` for
//! `m` pieces of degree `k - 1`).  Breakpoints may repeat (zero-length pieces).
//!
//! Evaluation inside `[x_0, x_m]` uses, at a breakpoint, the piece to the right of it (the
//! last piece at `x_m`).  Outside, the extrapolation mode decides, exactly as SciPy's
//! `extrapolate` argument: [`ExtrapolateMode::Extrapolate`] (`True`) continues the first / last
//! polynomial, [`ExtrapolateMode::Nan`] (`False`) gives NaN, [`ExtrapolateMode::Periodic`]
//! wraps the argument into `[x_0, x_m)`, and [`ExtrapolateMode::Error`] (no SciPy
//! counterpart) returns an out-of-domain error.

use crate::bspline::{BSpline, ExtrapolateMode};
use crate::error::{InterpolateError, InterpolateResult};
use crate::extrapolation::ExtrapolationMethod;
use crate::spline_calculus::roots::real_roots_between;
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// Enhanced PPoly implementation for SciPy compatibility
///
/// This is `scipy.interpolate.PPoly` for a single (one-dimensional) polynomial: evaluation with
/// derivatives, [`derivative`](Self::derivative), [`antiderivative`](Self::antiderivative),
/// [`integrate`](Self::integrate), [`solve`](Self::solve) / [`roots`](Self::roots) and
/// [`from_spline`](Self::from_spline).  See the module documentation for the coefficient layout.
#[derive(Debug, Clone)]
pub struct PPoly<T: InterpolationFloat> {
    /// Polynomial coefficients for each piece
    /// Shape: (k, m) where k is degree+1, m is number of pieces; highest power first.
    coefficients: Array2<T>,
    /// Breakpoints defining the pieces
    /// Length: m+1
    breakpoints: Array1<T>,
    /// Extrapolation mode
    extrapolate: ExtrapolateMode,
}

fn convert<T: InterpolationFloat>(value: usize) -> InterpolateResult<T> {
    T::from_usize(value).ok_or_else(|| {
        InterpolateError::ComputationError("Failed to convert an integer to float".to_string())
    })
}

/// `n (n+1) ... (n+nu-1)`, SciPy's `poch(n, nu)`.
fn rising<T: InterpolationFloat>(n: usize, nu: usize) -> InterpolateResult<T> {
    let mut value = T::one();
    for i in 0..nu {
        value *= convert::<T>(n + i)?;
    }
    Ok(value)
}

/// Largest `i <= m - 1` with `x_i <= xv` (the piece to the right of a breakpoint; the first
/// piece for `xv < x_0`).  `x` holds the `m + 1` breakpoints.
pub(crate) fn find_interval<T: InterpolationFloat>(x: &Array1<T>, xv: T) -> usize {
    let m = x.len() - 1;
    let mut lo = 0usize;
    let mut hi = m;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if xv < x[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// Wrap `xv` into `[x_0, x_m)` (SciPy's `x_0 + (xv - x_0) mod (x_m - x_0)`).
pub(crate) fn wrap_periodic<T: InterpolationFloat>(x: &Array1<T>, xv: T) -> T {
    let x0 = x[0];
    let period = x[x.len() - 1] - x0;
    let shifted = xv - x0;
    let mut r = shifted - (shifted / period).floor() * period;
    if r >= period || r < T::zero() {
        r = T::zero();
    }
    x0 + r
}

/// `int_a^b` of the pieces, continuing the first / last piece outside the range (`a <= b`);
/// `primitive(i, dx)` is the primitive of piece `i` (zero at its left end) at the offset `dx`.
fn integrate_continued<T: InterpolationFloat>(
    x: &Array1<T>,
    a: T,
    b: T,
    primitive: &dyn Fn(usize, T) -> InterpolateResult<T>,
) -> InterpolateResult<T> {
    let ia = find_interval(x, a);
    let ib = find_interval(x, b);
    if ia == ib {
        return Ok(primitive(ia, b - x[ia])? - primitive(ia, a - x[ia])?);
    }
    let mut total = primitive(ia, x[ia + 1] - x[ia])? - primitive(ia, a - x[ia])?;
    for i in (ia + 1)..ib {
        total += primitive(i, x[i + 1] - x[i])?;
    }
    total += primitive(ib, b - x[ib])?;
    Ok(total)
}

/// `scipy.interpolate.PPoly.integrate(a, b, extrapolate)` for pieces with breakpoints `x` and
/// piece primitives `primitive`: reversed limits negate, `Extrapolate` continues the end
/// pieces, `Nan` gives NaN outside `[x_0, x_m]`, `Periodic` integrates the periodic
/// continuation, `Error` fails outside.
pub(crate) fn integrate_pieces<T: InterpolationFloat>(
    x: &Array1<T>,
    mode: ExtrapolateMode,
    a: T,
    b: T,
    primitive: &dyn Fn(usize, T) -> InterpolateResult<T>,
) -> InterpolateResult<T> {
    if a.is_nan() || b.is_nan() {
        return Ok(T::nan());
    }
    let (sign, lo, hi) = if b < a {
        (-T::one(), b, a)
    } else {
        (T::one(), a, b)
    };
    let (x0, xn) = (x[0], x[x.len() - 1]);
    let outside = lo < x0 || hi > xn;
    let value = match mode {
        ExtrapolateMode::Extrapolate => integrate_continued(x, lo, hi, primitive)?,
        ExtrapolateMode::Nan => {
            if outside {
                return Ok(T::nan());
            }
            integrate_continued(x, lo, hi, primitive)?
        }
        ExtrapolateMode::Error => {
            if outside {
                return Err(InterpolateError::OutOfBounds(format!(
                    "integration limits [{lo:?}, {hi:?}] leave the interpolation range \
                     [{x0:?}, {xn:?}]"
                )));
            }
            integrate_continued(x, lo, hi, primitive)?
        }
        ExtrapolateMode::Periodic => {
            let period = xn - x0;
            let length = hi - lo;
            let n_periods = (length / period).floor();
            let remainder = length - n_periods * period;
            let whole = integrate_continued(x, x0, xn, primitive)?;
            let start = wrap_periodic(x, lo);
            let end = start + remainder;
            let mut total = n_periods * whole;
            if end <= xn {
                total += integrate_continued(x, start, end, primitive)?;
            } else {
                total += integrate_continued(x, start, xn, primitive)?;
                total += integrate_continued(x, x0, x0 + (end - xn), primitive)?;
            }
            total
        }
    };
    Ok(sign * value)
}

/// One piece of a root search: the scaled coefficients `a_j = c_j h^j` (ascending powers of
/// `u = dx / h`) of `piece - y`, and whether `piece - y` is identically zero.
pub(crate) struct PieceRoots<T> {
    pub(crate) scaled: Vec<T>,
    pub(crate) identically_zero: bool,
}

/// The root search of `scipy.interpolate.PPoly.solve`: see [`PPoly::solve`].  `piece(i)`
/// describes `piece_i - y`; `jump(i)` (for `i >= 1`) returns the values of `piece_{i-1} - y`
/// at the end of piece `i - 1` and of `piece_i - y` at its start, when sign changes across
/// breakpoints are to be reported.
pub(crate) fn solve_pieces<T: InterpolationFloat>(
    x: &Array1<T>,
    extrapolate: bool,
    piece: &dyn Fn(usize) -> InterpolateResult<PieceRoots<T>>,
    jump: Option<&dyn Fn(usize) -> InterpolateResult<(T, T)>>,
) -> InterpolateResult<Vec<T>> {
    let m = x.len() - 1;
    let merge = convert::<T>(4096)? * T::epsilon();
    let mut roots: Vec<T> = Vec::new();
    // the last finite root and the width of its piece
    let mut last: Option<(T, T)> = None;
    let push = |roots: &mut Vec<T>, last: &mut Option<(T, T)>, r: T, h: T| {
        if let Some((l, lh)) = *last {
            if (r - l).abs() <= merge * h.max(lh) {
                return;
            }
        }
        roots.push(r);
        *last = Some((r, h));
    };
    for i in 0..m {
        let left = x[i];
        let h = x[i + 1] - left;
        if let (Some(jump), true) = (jump, i > 0) {
            let (before, after) = jump(i)?;
            if (before < T::zero() && after > T::zero())
                || (before > T::zero() && after < T::zero())
            {
                push(&mut roots, &mut last, left, h.max(left - x[i - 1]));
            }
        }
        let description = piece(i)?;
        if description.identically_zero {
            roots.push(left);
            roots.push(T::nan());
            last = None;
            continue;
        }
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(h > T::zero()) {
            continue;
        }
        let lo = if i == 0 && extrapolate {
            None
        } else {
            Some(T::zero())
        };
        let hi = if i == m - 1 && extrapolate {
            None
        } else {
            Some(T::one())
        };
        for u in real_roots_between(&description.scaled, lo, hi) {
            push(&mut roots, &mut last, left + u * h, h);
        }
    }
    Ok(roots)
}

impl<T: InterpolationFloat> PPoly<T> {
    /// Create a new PPoly from coefficients (`c[k, m]`, highest power first) and breakpoints.
    ///
    /// `extrapolate` maps SciPy's `extrapolate=True` to `None` (the default, the first / last
    /// polynomial is continued) or `Some(ExtrapolationMethod::Linear)` (the previous default of
    /// this constructor, which also continued the polynomial), `extrapolate='periodic'` to
    /// `Some(ExtrapolationMethod::Periodic)` and "no extrapolation" to
    /// `Some(ExtrapolationMethod::Error)` (an error outside the range; SciPy's
    /// `extrapolate=False` returns NaN, see [`PPoly::with_extrapolate`]).  Other methods are not
    /// piecewise-polynomial extrapolations and are rejected.
    pub fn new(
        coefficients: Array2<T>,
        breakpoints: Array1<T>,
        extrapolate: Option<ExtrapolationMethod>,
    ) -> InterpolateResult<Self> {
        let mode = match extrapolate {
            None | Some(ExtrapolationMethod::Linear) => ExtrapolateMode::Extrapolate,
            Some(ExtrapolationMethod::Error) => ExtrapolateMode::Error,
            Some(ExtrapolationMethod::Periodic) => ExtrapolateMode::Periodic,
            Some(other) => {
                return Err(InterpolateError::invalid_input(format!(
                    "PPoly extrapolation {other:?} is not supported: use None (continue the \
                     end polynomials), Periodic or Error, or PPoly::with_extrapolate"
                )));
            }
        };
        Self::with_extrapolate(coefficients, breakpoints, mode)
    }

    /// Create a PPoly with an explicit extrapolation mode (SciPy's `extrapolate = True`,
    /// `False`, `'periodic'` are `Extrapolate`, `Nan`, `Periodic`).
    ///
    /// # Errors
    ///
    /// Fewer than two breakpoints, a coefficient array without rows, `m + 1 != breakpoints`,
    /// unsorted (or NaN) breakpoints, or a periodic mode on a zero-width range.
    pub fn with_extrapolate(
        coefficients: Array2<T>,
        breakpoints: Array1<T>,
        extrapolate: ExtrapolateMode,
    ) -> InterpolateResult<Self> {
        if breakpoints.len() < 2 {
            return Err(InterpolateError::invalid_input(
                "at least 2 breakpoints are needed".to_string(),
            ));
        }
        if coefficients.nrows() == 0 {
            return Err(InterpolateError::invalid_input(
                "the coefficient array needs at least one row".to_string(),
            ));
        }
        if coefficients.ncols() != breakpoints.len() - 1 {
            return Err(InterpolateError::invalid_input(
                "Number of coefficient columns must equal number of intervals",
            ));
        }
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if breakpoints.windows(2).into_iter().any(|w| !(w[0] <= w[1])) {
            return Err(InterpolateError::invalid_input(
                "breakpoints must be sorted in ascending order".to_string(),
            ));
        }
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if extrapolate == ExtrapolateMode::Periodic
            && !(breakpoints[breakpoints.len() - 1] > breakpoints[0])
        {
            return Err(InterpolateError::invalid_input(
                "periodic extrapolation needs breakpoints spanning a positive range".to_string(),
            ));
        }
        Ok(Self {
            coefficients,
            breakpoints,
            extrapolate,
        })
    }

    /// The coefficient array `c[k, m]` (highest power first).
    pub fn coefficients(&self) -> &Array2<T> {
        &self.coefficients
    }

    /// The breakpoints `x` (length `m + 1`).
    pub fn breakpoints(&self) -> &Array1<T> {
        &self.breakpoints
    }

    /// The extrapolation mode.
    pub fn extrapolate_mode(&self) -> ExtrapolateMode {
        self.extrapolate
    }

    /// Polynomial degree of the pieces (`k - 1`).
    pub fn degree(&self) -> usize {
        self.coefficients.nrows() - 1
    }

    fn n_pieces(&self) -> usize {
        self.coefficients.ncols()
    }

    /// Piece used at `x` (see [`find_interval`]).
    fn interval(&self, x: T) -> usize {
        find_interval(&self.breakpoints, x)
    }

    /// The value (or `nu`-th derivative) of piece `i` at the offset `dx` from its left end.
    fn piece_value(&self, i: usize, dx: T, nu: usize) -> InterpolateResult<T> {
        let k = self.coefficients.nrows();
        if nu >= k {
            return Ok(T::zero());
        }
        let mut value = T::zero();
        for r in 0..(k - nu) {
            // coefficient of dx^p, p = k - 1 - r, differentiated nu times
            let p = k - 1 - r;
            let mut factor = T::one();
            for f in (p - nu + 1)..=p {
                factor *= convert::<T>(f)?;
            }
            value = value * dx + self.coefficients[[r, i]] * factor;
        }
        Ok(value)
    }

    /// Evaluate the `nu`-th derivative at `x` with the extrapolation mode `mode`
    /// (`None`: the mode of this object).
    pub fn evaluate_nu(
        &self,
        x: T,
        nu: usize,
        mode: Option<ExtrapolateMode>,
    ) -> InterpolateResult<T> {
        let mode = mode.unwrap_or(self.extrapolate);
        if x.is_nan() {
            return Ok(T::nan());
        }
        let (x0, xn) = (
            self.breakpoints[0],
            self.breakpoints[self.breakpoints.len() - 1],
        );
        let outside = x < x0 || x > xn;
        let x_eval = match mode {
            ExtrapolateMode::Periodic => wrap_periodic(&self.breakpoints, x),
            ExtrapolateMode::Extrapolate => x,
            ExtrapolateMode::Nan => {
                if outside {
                    return Ok(T::nan());
                }
                x
            }
            ExtrapolateMode::Error => {
                if outside {
                    return Err(InterpolateError::OutOfBounds(format!(
                        "x = {x:?} is outside the interpolation range [{:?}, {:?}]",
                        x0, xn
                    )));
                }
                x
            }
        };
        let i = self.interval(x_eval);
        self.piece_value(i, x_eval - self.breakpoints[i], nu)
    }

    /// Evaluate the piecewise polynomial at given points (SciPy's `pp(x)`).
    pub fn __call__(&self, x: &ArrayView1<T>) -> InterpolateResult<Array1<T>> {
        self.call_nu(x, 0, None)
    }

    /// SciPy's `pp(x, nu, extrapolate)`: the `nu`-th derivative at the points `x`.
    pub fn call_nu(
        &self,
        x: &ArrayView1<T>,
        nu: usize,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<Array1<T>> {
        let mut result = Array1::zeros(x.len());
        for (i, &xi) in x.iter().enumerate() {
            result[i] = self.evaluate_nu(xi, nu, extrapolate)?;
        }
        Ok(result)
    }

    /// Compute derivative of the piecewise polynomial (SciPy's `derivative(nu)`): the pieces
    /// drop their `nu` lowest powers and the rest is multiplied by the falling factorials;
    /// `nu >= k` gives the zero polynomial (one row).  The extrapolation mode is kept.
    pub fn derivative(&self, nu: usize) -> InterpolateResult<PPoly<T>> {
        if nu == 0 {
            return Ok(self.clone());
        }
        let k = self.coefficients.nrows();
        let m = self.n_pieces();
        if nu >= k {
            return Self::with_extrapolate(
                Array2::zeros((1, m)),
                self.breakpoints.clone(),
                self.extrapolate,
            );
        }
        let rows = k - nu;
        let mut c = Array2::<T>::zeros((rows, m));
        for r in 0..rows {
            let factor = rising::<T>(rows - r, nu)?;
            for i in 0..m {
                c[[r, i]] = self.coefficients[[r, i]] * factor;
            }
        }
        Self::with_extrapolate(c, self.breakpoints.clone(), self.extrapolate)
    }

    /// Compute antiderivative of the piecewise polynomial (SciPy's `antiderivative(nu)`): the
    /// `nu`-fold antiderivative that is zero at the first breakpoint, continuous across the
    /// breakpoints together with its first `nu - 1` derivatives.  A periodic PPoly yields a
    /// non-extrapolating one (NaN outside), as the antiderivative of a periodic function is not
    /// periodic.
    pub fn antiderivative(&self, nu: usize) -> InterpolateResult<PPoly<T>> {
        if nu == 0 {
            return Ok(self.clone());
        }
        let k = self.coefficients.nrows();
        let m = self.n_pieces();
        let rows = k + nu;
        let mut c = Array2::<T>::zeros((rows, m));
        for r in 0..k {
            let divisor = rising::<T>(k - r, nu)?;
            for i in 0..m {
                c[[r, i]] = self.coefficients[[r, i]] / divisor;
            }
        }
        let mode = if self.extrapolate == ExtrapolateMode::Periodic {
            ExtrapolateMode::Nan
        } else {
            self.extrapolate
        };
        let mut result = Self {
            coefficients: c,
            breakpoints: self.breakpoints.clone(),
            extrapolate: mode,
        };
        // fix the continuity of the added degrees of freedom: the d-th Taylor coefficient of
        // piece i at x_i is the d-th derivative of piece i - 1 at x_i, divided by d!
        for i in 1..m {
            let dx = result.breakpoints[i] - result.breakpoints[i - 1];
            let mut factorial = T::one();
            for d in 0..nu {
                if d > 0 {
                    factorial *= convert::<T>(d)?;
                }
                let value = result.piece_value(i - 1, dx, d)?;
                result.coefficients[[rows - 1 - d, i]] = value / factorial;
            }
        }
        Ok(result)
    }

    /// The primitive of piece `i` (zero at its left end) at the offset `dx`.
    fn primitive(&self, i: usize, dx: T) -> InterpolateResult<T> {
        let k = self.coefficients.nrows();
        let mut value = T::zero();
        for r in 0..k {
            let p = k - 1 - r;
            value = value * dx + self.coefficients[[r, i]] / convert::<T>(p + 1)?;
        }
        Ok(value * dx)
    }

    /// Integrate the piecewise polynomial over given bounds (`pp.integrate(a, b)`) with the
    /// extrapolation mode of this object, see [`integrate_with`](Self::integrate_with).
    pub fn integrate(&self, a: T, b: T) -> InterpolateResult<T> {
        self.integrate_with(a, b, None)
    }

    /// SciPy's `pp.integrate(a, b, extrapolate)`: reversed limits give the negated integral;
    /// outside `[x_0, x_m]` the end polynomials are continued (`Extrapolate`), the result is
    /// NaN (`Nan`), the periodic continuation is integrated (`Periodic`), or an error is
    /// returned (`Error`).
    pub fn integrate_with(
        &self,
        a: T,
        b: T,
        extrapolate: Option<ExtrapolateMode>,
    ) -> InterpolateResult<T> {
        let mode = extrapolate.unwrap_or(self.extrapolate);
        integrate_pieces(&self.breakpoints, mode, a, b, &|i, dx| {
            self.primitive(i, dx)
        })
    }

    /// Find real roots of `pp(x) = y` (SciPy's `solve(y, discontinuity, extrapolate)`).
    ///
    /// Every piece contributes its real roots in `[x_i, x_{i+1}]` (the first / last piece
    /// extends to minus / plus infinity when `extrapolate` is true; `None` takes it from this
    /// object, where only `Extrapolate` extrapolates and `Periodic` counts as `false`).  A root
    /// on a breakpoint is reported once.  With `discontinuity` a sign change of `pp - y` across
    /// a breakpoint is reported as a root at the breakpoint.  A piece on which `pp - y`
    /// vanishes identically contributes its left end point followed by a NaN, as in SciPy.  The
    /// roots are returned in the order of the pieces.
    pub fn solve(
        &self,
        y: T,
        discontinuity: bool,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<Vec<T>> {
        let extrapolate = extrapolate.unwrap_or(self.extrapolate == ExtrapolateMode::Extrapolate);
        let k = self.coefficients.nrows();
        let piece = |i: usize| -> InterpolateResult<PieceRoots<T>> {
            let h = self.breakpoints[i + 1] - self.breakpoints[i];
            // the polynomial minus y, ascending powers of dx
            let mut asc: Vec<T> = (0..k).map(|j| self.coefficients[[k - 1 - j, i]]).collect();
            asc[0] -= y;
            let identically_zero = asc.iter().all(|&v| v == T::zero());
            // scaled variable u = dx / h: a_j = asc_j h^j
            for (j, a) in asc.iter_mut().enumerate() {
                for _ in 0..j {
                    *a *= h;
                }
            }
            Ok(PieceRoots {
                scaled: asc,
                identically_zero,
            })
        };
        let jump = |i: usize| -> InterpolateResult<(T, T)> {
            let prev_h = self.breakpoints[i] - self.breakpoints[i - 1];
            let before = self.piece_value(i - 1, prev_h, 0)? - y;
            let after = self.coefficients[[k - 1, i]] - y;
            Ok((before, after))
        };
        let jump_fn: Option<&dyn Fn(usize) -> InterpolateResult<(T, T)>> =
            if discontinuity { Some(&jump) } else { None };
        solve_pieces(&self.breakpoints, extrapolate, &piece, jump_fn)
    }

    /// Find real roots of the piecewise polynomial (`solve(0, discontinuity, extrapolate)`).
    pub fn roots(
        &self,
        discontinuity: bool,
        extrapolate: Option<bool>,
    ) -> InterpolateResult<Vec<T>> {
        self.solve(T::zero(), discontinuity, extrapolate)
    }

    /// Construct the piecewise polynomial of a B-spline (`PPoly.from_spline`): breakpoints are
    /// all knots, `c[k - m, i] = S^(m)(t_i) / m!` (the derivatives of the piece to the right of
    /// `t_i`, `m = 0..k`), and the extrapolation mode is the spline's.  Pieces between equal
    /// knots have zero length.
    pub fn from_spline(spline: &BSpline<T>) -> InterpolateResult<PPoly<T>> {
        let t = spline.knot_vector();
        let k = spline.degree();
        let m = t.len() - 1;
        // evaluate the continuation of the end pieces at every knot, whatever the mode
        let open = BSpline::new(
            &t.view(),
            &spline.coefficients().view(),
            k,
            ExtrapolateMode::Extrapolate,
        )?;
        let mut c = Array2::<T>::zeros((k + 1, m));
        let mut factorial = T::one();
        for order in 0..=k {
            if order > 0 {
                factorial *= convert::<T>(order)?;
            }
            let derived = open.derivative_bspline(order)?;
            for i in 0..m {
                c[[k - order, i]] = derived.evaluate(t[i])? / factorial;
            }
        }
        Self::with_extrapolate(c, t.clone(), spline.extrapolate_mode())
    }
}
