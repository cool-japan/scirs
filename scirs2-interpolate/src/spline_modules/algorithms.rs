//! Core cubic spline interpolation algorithms
//!
//! This module contains the computational functions for cubic spline interpolation
//! with the different boundary conditions.  The formulation follows SciPy's
//! `scipy.interpolate.CubicSpline` exactly: the unknowns are the first derivatives
//! (slopes) `s_i = S'(x_i)` at the knots, which satisfy, for every interior knot,
//!
//! ```text
//! h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1}
//!     = 3 (h_i m_{i-1} + h_{i-1} m_i),      h_i = x_{i+1} - x_i,  m_i = (y_{i+1} - y_i) / h_i
//! ```
//!
//! plus one equation per end that encodes the boundary condition:
//!
//! - **Natural**: `S''(x_0) = S''(x_n) = 0`
//! - **Not-a-knot**: `S'''` continuous at `x_1` and `x_{n-1}`
//! - **Clamped**: `S'(x_0)`, `S'(x_n)` given
//! - **Second derivative**: `S''(x_0)`, `S''(x_n)` given
//! - **Parabolic runout**: the first and last pieces are quadratics (`S''' = 0` there,
//!   equivalently `S''(x_0) = S''(x_1)` and `S''(x_{n-1}) = S''(x_n)`)
//! - **Periodic**: `S`, `S'`, `S''` agree at `x_0` and `x_n` (requires `y_0 = y_n`);
//!   the resulting cyclic tridiagonal system is solved exactly by condensation
//!   (two tridiagonal solves plus a scalar correction), as in SciPy.
//!
//! Small sizes follow SciPy as well: with two points, not-a-knot and periodic use the
//! chord slope at both ends (a straight line, or a constant for periodic data); with
//! three points, not-a-knot yields the parabola through the three points and periodic
//! uses SciPy's closed-form slope.
//!
//! The non-periodic system is solved by Gaussian elimination with partial pivoting on
//! the tridiagonal band (the not-a-knot end rows are not diagonally dominant).
//!
//! The resulting coefficients define cubic polynomials of the form:
//! ```text
//! y(x) = a + b(x-xᵢ) + c(x-xᵢ)² + d(x-xᵢ)³
//! ```

use super::types::SplineBoundaryCondition;
use crate::error::{InterpolateError, InterpolateResult};
use crate::traits::InterpolationFloat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// End condition of the slope system (one per end of the spline).
#[derive(Debug, Clone, Copy, PartialEq)]
enum EndCondition<F> {
    /// `S'` prescribed at the end.
    FirstDerivative(F),
    /// `S''` prescribed at the end.
    SecondDerivative(F),
    /// `S'''` continuous across the first / last interior knot.
    NotAKnot,
    /// End piece is a quadratic (`S''' = 0` on the end interval).
    ParabolicRunout,
}

fn constant<F: InterpolationFloat>(v: f64) -> InterpolateResult<F> {
    F::from_f64(v).ok_or_else(|| {
        InterpolateError::ComputationError(format!("Failed to convert constant {v} to float type"))
    })
}

/// Validate the knot vector and return the interval widths and secant slopes.
fn widths_and_slopes<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    min_points: usize,
    what: &str,
) -> InterpolateResult<(Array1<F>, Array1<F>)> {
    let n = x.len();
    if y.len() != n {
        return Err(InterpolateError::invalid_input(
            "x and y arrays must have the same length".to_string(),
        ));
    }
    if n < min_points {
        return Err(InterpolateError::insufficient_points(min_points, n, what));
    }
    let mut h = Array1::<F>::zeros(n - 1);
    let mut m = Array1::<F>::zeros(n - 1);
    for i in 0..n - 1 {
        let hi = x[i + 1] - x[i];
        if hi.is_zero() || hi.is_nan() {
            return Err(InterpolateError::ComputationError(format!(
                "Zero interval length in {what} computation"
            )));
        }
        h[i] = hi;
        m[i] = (y[i + 1] - y[i]) / hi;
    }
    Ok((h, m))
}

/// Solve a tridiagonal system by Gaussian elimination with partial pivoting
/// (the algorithm of LAPACK `?gtsv`).
///
/// `sub[i]` is the entry `(i+1, i)`, `diag[i]` the entry `(i, i)` and `sup[i]` the
/// entry `(i, i+1)`.  All inputs are consumed.
fn solve_tridiagonal_pivoted<F: InterpolationFloat>(
    mut sub: Vec<F>,
    mut diag: Vec<F>,
    mut sup: Vec<F>,
    mut rhs: Vec<F>,
) -> InterpolateResult<Vec<F>> {
    let m = diag.len();
    if m == 0 {
        return Ok(rhs);
    }
    if sub.len() + 1 != m || sup.len() + 1 != m || rhs.len() != m {
        return Err(InterpolateError::ComputationError(
            "Inconsistent tridiagonal system dimensions".to_string(),
        ));
    }
    let singular = || {
        InterpolateError::ComputationError(
            "Singular tridiagonal system in cubic spline construction".to_string(),
        )
    };
    // Second super-diagonal created by row interchanges.
    let mut sup2 = vec![F::zero(); m.saturating_sub(2)];

    for i in 0..m.saturating_sub(1) {
        if diag[i].abs() >= sub[i].abs() {
            // No row interchange.
            if diag[i].is_zero() {
                return Err(singular());
            }
            let fact = sub[i] / diag[i];
            diag[i + 1] -= fact * sup[i];
            rhs[i + 1] = rhs[i + 1] - fact * rhs[i];
            sub[i] = F::zero();
        } else {
            // Interchange rows i and i+1.
            let fact = diag[i] / sub[i];
            diag[i] = sub[i];
            let temp = diag[i + 1];
            diag[i + 1] = sup[i] - fact * temp;
            if i + 2 < m {
                sup2[i] = sup[i + 1];
                sup[i + 1] = -fact * sup2[i];
            }
            sup[i] = temp;
            let rhs_i = rhs[i];
            rhs[i] = rhs[i + 1];
            rhs[i + 1] = rhs_i - fact * rhs[i + 1];
        }
    }
    if diag[m - 1].is_zero() {
        return Err(singular());
    }

    // Back substitution with the (up to) two super-diagonals.
    rhs[m - 1] = rhs[m - 1] / diag[m - 1];
    if m > 1 {
        rhs[m - 2] = (rhs[m - 2] - sup[m - 2] * rhs[m - 1]) / diag[m - 2];
    }
    for i in (0..m.saturating_sub(2)).rev() {
        rhs[i] = (rhs[i] - sup[i] * rhs[i + 1] - sup2[i] * rhs[i + 2]) / diag[i];
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(singular());
    }
    Ok(rhs)
}

/// Knot slopes for a non-periodic spline with the given end conditions.
fn solve_slopes<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    h: &Array1<F>,
    m: &Array1<F>,
    start: EndCondition<F>,
    end: EndCondition<F>,
) -> InterpolateResult<Array1<F>> {
    let n = x.len();
    let two = constant::<F>(2.0)?;
    let three = constant::<F>(3.0)?;
    let half = constant::<F>(0.5)?;

    let (mut start, mut end) = (start, end);
    if n == 2 {
        // A single interval: not-a-knot is a convention, use the chord slope.
        if start == EndCondition::NotAKnot {
            start = EndCondition::FirstDerivative(m[0]);
        }
        if end == EndCondition::NotAKnot {
            end = EndCondition::FirstDerivative(m[0]);
        }
    }
    if n == 3 && start == EndCondition::NotAKnot && end == EndCondition::NotAKnot {
        // Both not-a-knot conditions coincide; SciPy builds the parabola through the
        // three points, which is exactly the parabolic-runout system for n = 3.
        start = EndCondition::ParabolicRunout;
        end = EndCondition::ParabolicRunout;
    }

    let mut sub = vec![F::zero(); n - 1];
    let mut diag = vec![F::zero(); n];
    let mut sup = vec![F::zero(); n - 1];
    let mut rhs = vec![F::zero(); n];

    for i in 1..n - 1 {
        sub[i - 1] = h[i];
        diag[i] = two * (h[i - 1] + h[i]);
        sup[i] = h[i - 1];
        rhs[i] = three * (h[i] * m[i - 1] + h[i - 1] * m[i]);
    }

    match start {
        EndCondition::NotAKnot => {
            let d = x[2] - x[0];
            diag[0] = h[1];
            sup[0] = d;
            rhs[0] = ((h[0] + two * d) * h[1] * m[0] + h[0] * h[0] * m[1]) / d;
        }
        EndCondition::FirstDerivative(v) => {
            diag[0] = F::one();
            sup[0] = F::zero();
            rhs[0] = v;
        }
        EndCondition::SecondDerivative(v) => {
            diag[0] = two * h[0];
            sup[0] = h[0];
            rhs[0] = -half * v * h[0] * h[0] + three * (y[1] - y[0]);
        }
        EndCondition::ParabolicRunout => {
            diag[0] = F::one();
            sup[0] = F::one();
            rhs[0] = two * m[0];
        }
    }

    let last = n - 1;
    match end {
        EndCondition::NotAKnot => {
            let d = x[last] - x[last - 2];
            diag[last] = h[last - 2];
            sub[last - 1] = d;
            rhs[last] = (h[last - 1] * h[last - 1] * m[last - 2]
                + (two * d + h[last - 1]) * h[last - 2] * m[last - 1])
                / d;
        }
        EndCondition::FirstDerivative(v) => {
            diag[last] = F::one();
            sub[last - 1] = F::zero();
            rhs[last] = v;
        }
        EndCondition::SecondDerivative(v) => {
            diag[last] = two * h[last - 1];
            sub[last - 1] = h[last - 1];
            rhs[last] = half * v * h[last - 1] * h[last - 1] + three * (y[last] - y[last - 1]);
        }
        EndCondition::ParabolicRunout => {
            diag[last] = F::one();
            sub[last - 1] = F::one();
            rhs[last] = two * m[last - 1];
        }
    }

    Ok(Array1::from_vec(solve_tridiagonal_pivoted(
        sub, diag, sup, rhs,
    )?))
}

/// Knot slopes for a periodic spline (`y[0] == y[n-1]` is checked by the caller).
fn solve_periodic_slopes<F: InterpolationFloat>(
    h: &Array1<F>,
    m: &Array1<F>,
) -> InterpolateResult<Array1<F>> {
    let n = h.len() + 1;
    let two = constant::<F>(2.0)?;
    let three = constant::<F>(3.0)?;

    if n == 2 {
        // y[0] == y[1]: the spline is the constant; slope is the (zero) chord slope.
        return Ok(Array1::from_elem(2, m[0]));
    }
    if n == 3 {
        // Two intervals: S' is the same at all three knots (SciPy's closed form).
        let mut num = F::zero();
        let mut den = F::zero();
        for i in 0..2 {
            num += m[i] / h[i];
            den += F::one() / h[i];
        }
        return Ok(Array1::from_elem(3, num / den));
    }

    // Unknowns s_0 .. s_{n-2} (s_{n-1} = s_0).  The (n-1)x(n-1) cyclic system is
    //   row i: h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1} = 3 (h_i m_{i-1} + h_{i-1} m_i)
    // with indices taken cyclically (h_{-1} = h_{n-2}, s_{-1} = s_{n-2}, s_{n-1} = s_0).
    // Condensation: solve the leading (n-2)x(n-2) tridiagonal block for two right-hand
    // sides, then recover s_{n-2} from the last row.
    let k = n - 1; // size of the cyclic system
    let hl = h[n - 2]; // h_{-1}
    let ml = m[n - 2]; // m_{-1}
    let mut full_rhs = vec![F::zero(); k];
    full_rhs[0] = three * (h[0] * ml + hl * m[0]);
    for (i, r) in full_rhs.iter_mut().enumerate().take(k).skip(1) {
        *r = three * (h[i] * m[i - 1] + h[i - 1] * m[i]);
    }

    let c = k - 1; // size of the condensed block
    let mut diag = vec![F::zero(); c];
    let mut sub = vec![F::zero(); c - 1];
    let mut sup = vec![F::zero(); c - 1];
    diag[0] = two * (hl + h[0]);
    if c > 1 {
        sup[0] = hl;
    }
    for i in 1..c {
        sub[i - 1] = h[i];
        diag[i] = two * (h[i - 1] + h[i]);
        if i + 1 < c {
            sup[i] = h[i - 1];
        }
    }

    let a_0_last = h[0]; // coefficient of s_{n-2} in row 0
    let a_cm1_last = h[n - 4]; // coefficient of s_{n-2} in row n-3: h_{n-4}
    let a_last_0 = h[n - 3]; // coefficient of s_0 (= s_{n-1}) in row n-2: h_{n-3}
    let a_last_prev = h[n - 2]; // coefficient of s_{n-3} in row n-2: h_{n-2}
    let a_last_last = two * (h[n - 3] + h[n - 2]);

    let b1: Vec<F> = full_rhs[..c].to_vec();
    let mut b2 = vec![F::zero(); c];
    b2[0] = -a_0_last;
    b2[c - 1] -= a_cm1_last;

    let s1 = solve_tridiagonal_pivoted(sub.clone(), diag.clone(), sup.clone(), b1)?;
    let s2 = solve_tridiagonal_pivoted(sub, diag, sup, b2)?;

    let denom = a_last_last + a_last_0 * s2[0] + a_last_prev * s2[c - 1];
    if denom.is_zero() {
        return Err(InterpolateError::ComputationError(
            "Singular periodic spline system".to_string(),
        ));
    }
    let s_last = (full_rhs[k - 1] - a_last_0 * s1[0] - a_last_prev * s1[c - 1]) / denom;

    let mut s = Array1::<F>::zeros(n);
    for i in 0..c {
        s[i] = s1[i] + s_last * s2[i];
    }
    s[n - 2] = s_last;
    s[n - 1] = s[0];
    Ok(s)
}

/// Power-basis coefficients `[a, b, c, d]` of each piece from the knot slopes
/// (cubic Hermite form, identical to SciPy's `CubicHermiteSpline`).
///
/// Entries that overflow (or underflow) the floating-point range are stored as they
/// come out (`±inf` / `0`); see [`coefficients_from_slopes`] for the strict variant.
/// Evaluation never goes through these coefficients when the knots span an extreme
/// range, it uses the scaled Hermite form of [`HermitePiece`] instead.
pub(crate) fn power_basis_coefficients<F: InterpolationFloat>(
    y: &ArrayView1<F>,
    h: &Array1<F>,
    m: &Array1<F>,
    s: &Array1<F>,
) -> InterpolateResult<Array2<F>> {
    let two = constant::<F>(2.0)?;
    let n_segments = h.len();
    let mut coeffs = Array2::<F>::zeros((n_segments, 4));
    for i in 0..n_segments {
        let t = (s[i] + s[i + 1] - two * m[i]) / h[i];
        coeffs[[i, 0]] = y[i];
        coeffs[[i, 1]] = s[i];
        coeffs[[i, 2]] = (m[i] - s[i]) / h[i] - t;
        coeffs[[i, 3]] = t / h[i];
    }
    Ok(coeffs)
}

/// Strict variant of [`power_basis_coefficients`]: an error if any coefficient is not
/// finite.
fn coefficients_from_slopes<F: InterpolationFloat>(
    y: &ArrayView1<F>,
    h: &Array1<F>,
    m: &Array1<F>,
    s: &Array1<F>,
) -> InterpolateResult<Array2<F>> {
    let coeffs = power_basis_coefficients(y, h, m, s)?;
    if coeffs.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::ComputationError(
            "Non-finite cubic spline coefficients".to_string(),
        ));
    }
    Ok(coeffs)
}

/// Interval widths, secant slopes and knot slopes of the spline with boundary
/// condition `bc`.  Errors if the knot slopes (the only unknowns of the construction)
/// are not finite.
pub(crate) fn knot_slopes<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    bc: SplineBoundaryCondition<F>,
) -> InterpolateResult<(Array1<F>, Array1<F>, Array1<F>)> {
    let (min_points, what, start, end) = match bc {
        SplineBoundaryCondition::Natural => (
            2,
            "natural cubic spline",
            EndCondition::SecondDerivative(F::zero()),
            EndCondition::SecondDerivative(F::zero()),
        ),
        SplineBoundaryCondition::NotAKnot => (
            2,
            "not-a-knot cubic spline",
            EndCondition::NotAKnot,
            EndCondition::NotAKnot,
        ),
        SplineBoundaryCondition::Clamped(left, right) => (
            2,
            "clamped cubic spline",
            EndCondition::FirstDerivative(left),
            EndCondition::FirstDerivative(right),
        ),
        SplineBoundaryCondition::SecondDerivative(left, right) => (
            2,
            "second derivative cubic spline",
            EndCondition::SecondDerivative(left),
            EndCondition::SecondDerivative(right),
        ),
        SplineBoundaryCondition::ParabolicRunout => (
            3,
            "parabolic runout cubic spline",
            EndCondition::ParabolicRunout,
            EndCondition::ParabolicRunout,
        ),
        SplineBoundaryCondition::Periodic => {
            let (h, m) = widths_and_slopes(x, y, 2, "periodic cubic spline")?;
            let s = solve_periodic_slopes(&h, &m)?;
            return finite_slopes(h, m, s);
        }
    };
    let (h, m) = widths_and_slopes(x, y, min_points, what)?;
    let s = solve_slopes(x, y, &h, &m, start, end)?;
    finite_slopes(h, m, s)
}

fn finite_slopes<F: InterpolationFloat>(
    h: Array1<F>,
    m: Array1<F>,
    s: Array1<F>,
) -> InterpolateResult<(Array1<F>, Array1<F>, Array1<F>)> {
    if s.iter().any(|v| !v.is_finite()) || m.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::ComputationError(
            "Non-finite cubic spline slopes (the data range overflows the floating-point type)"
                .to_string(),
        ));
    }
    Ok((h, m, s))
}

/// One piece of a cubic spline in scaled cubic Hermite form.
///
/// With `u = (x - x_i) / h` in `[0, 1]`, `D = y_{i+1} - y_i` and the scaled end slopes
/// `h s_i`, `h s_{i+1}`,
///
/// ```text
/// S(x) = y_i + u (h s_i + u (q2 + u q3)),   q3 = h s_i + h s_{i+1} - 2 D,
///                                            q2 = 3 D - 2 h s_i - h s_{i+1}
/// ```
///
/// Every quantity has the units of `y` and no power of `h` is formed, so the piece is
/// evaluated correctly for knot spacings anywhere in the floating-point range (the
/// power basis needs `h^-3`, which under- or overflows for `h ~ 1e±100`).  The
/// `k`-th derivative divides by `h` `k` times, one division at a time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HermitePiece<F> {
    pub(crate) y0: F,
    pub(crate) h: F,
    pub(crate) hs0: F,
    pub(crate) q2: F,
    pub(crate) q3: F,
}

impl<F: InterpolationFloat> HermitePiece<F> {
    pub(crate) fn new(y0: F, y1: F, h: F, s0: F, s1: F) -> Self {
        let two = F::one() + F::one();
        let three = two + F::one();
        let d = y1 - y0;
        let hs0 = h * s0;
        let hs1 = h * s1;
        Self {
            y0,
            h,
            hs0,
            q2: three * d - two * hs0 - hs1,
            q3: hs0 + hs1 - two * d,
        }
    }

    /// Value at the offset `dx = x - x_i` from the left knot.
    pub(crate) fn value(&self, dx: F) -> F {
        let u = dx / self.h;
        self.y0 + u * (self.hs0 + u * (self.q2 + u * self.q3))
    }

    /// `order`-th derivative (`order` in 1..=3) at the offset `dx` from the left knot.
    pub(crate) fn derivative(&self, dx: F, order: usize) -> F {
        let two = F::one() + F::one();
        let three = two + F::one();
        let six = three + three;
        let u = dx / self.h;
        match order {
            1 => (self.hs0 + u * (two * self.q2 + three * self.q3 * u)) / self.h,
            2 => (two * self.q2 + six * self.q3 * u) / self.h / self.h,
            3 => six * self.q3 / self.h / self.h / self.h,
            _ => F::zero(),
        }
    }

    /// `int_0^dx S` for the offset `dx` from the left knot.
    pub(crate) fn primitive(&self, dx: F) -> F {
        let two = F::one() + F::one();
        let three = two + F::one();
        let four = two + two;
        let u = dx / self.h;
        self.y0 * dx + dx * u * (self.hs0 / two + u * (self.q2 / three + u * self.q3 / four))
    }
}

fn compute_with_ends<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    start: EndCondition<F>,
    end: EndCondition<F>,
    min_points: usize,
    what: &str,
) -> InterpolateResult<Array2<F>> {
    let (h, m) = widths_and_slopes(x, y, min_points, what)?;
    let s = solve_slopes(x, y, &h, &m, start, end)?;
    coefficients_from_slopes(y, &h, &m, &s)
}

/// Compute the coefficients for a natural cubic spline
///
/// Natural boundary conditions: second derivative is zero at the endpoints.
/// This minimizes the total curvature of the spline and is often the default choice
/// when no specific endpoint behavior is required.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
/// Each row contains [a, b, c, d] for the polynomial: a + b(x-xᵢ) + c(x-xᵢ)² + d(x-xᵢ)³
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length (duplicate x values)
/// - Float conversion failures
pub fn compute_natural_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        EndCondition::SecondDerivative(F::zero()),
        EndCondition::SecondDerivative(F::zero()),
        2,
        "natural cubic spline",
    )
}

/// Compute the coefficients for a not-a-knot cubic spline
///
/// Not-a-knot boundary conditions: third derivative is continuous across the
/// first and last interior knots, i.e. the first two and the last two pieces are
/// the same cubic.  With three points the result is the interpolating parabola and
/// with two points the straight line, matching SciPy.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_not_a_knot_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        EndCondition::NotAKnot,
        EndCondition::NotAKnot,
        2,
        "not-a-knot cubic spline",
    )
}

/// Compute the coefficients for a clamped cubic spline
///
/// Clamped boundary conditions: first derivative specified at endpoints.
/// This provides exact control over endpoint slopes and is most accurate
/// when derivative information is known.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
/// * `left_deriv` - First derivative at the left endpoint
/// * `right_deriv` - First derivative at the right endpoint
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_clamped_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    left_deriv: F,
    right_deriv: F,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        EndCondition::FirstDerivative(left_deriv),
        EndCondition::FirstDerivative(right_deriv),
        2,
        "clamped cubic spline",
    )
}

/// Compute the coefficients for a periodic cubic spline
///
/// Periodic boundary conditions: the value, first and second derivative agree at
/// both ends, `S(x₀) = S(xₙ)`, `S'(x₀) = S'(xₙ)`, `S''(x₀) = S''(xₙ)`.  The cyclic
/// tridiagonal system is solved exactly (condensation to a tridiagonal block plus a
/// scalar correction).  The caller is responsible for checking `y[0] == y[n-1]`;
/// this function uses `y[n-1]` as given for the last piece.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_periodic_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    let (h, m) = widths_and_slopes(x, y, 2, "periodic cubic spline")?;
    let s = solve_periodic_slopes(&h, &m)?;
    coefficients_from_slopes(y, &h, &m, &s)
}

/// Compute the coefficients for a cubic spline with specified second derivatives
///
/// Second derivative boundary conditions: second derivative is specified at endpoints.
/// This provides direct control over the curvature at the boundaries.
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 2 points)
/// * `y` - The y coordinates (must have the same length as x)
/// * `left_d2` - Second derivative at the left endpoint
/// * `right_d2` - Second derivative at the right endpoint
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 2 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_second_derivative_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
    left_d2: F,
    right_d2: F,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        EndCondition::SecondDerivative(left_d2),
        EndCondition::SecondDerivative(right_d2),
        2,
        "second derivative cubic spline",
    )
}

/// Compute the coefficients for a parabolic runout cubic spline
///
/// Parabolic runout boundary conditions: the first and the last piece are
/// quadratics, i.e. the third derivative vanishes on the end intervals
/// (`S''(x₀) = S''(x₁)` and `S''(xₙ₋₁) = S''(xₙ)`).
///
/// # Arguments
///
/// * `x` - The x coordinates (must be sorted in ascending order, at least 3 points;
///   with two points both end conditions are the same equation)
/// * `y` - The y coordinates (must have the same length as x)
///
/// # Returns
///
/// A 2D array of shape (n-1, 4) containing the polynomial coefficients for each segment.
///
/// # Errors
///
/// Returns an error if:
/// - Fewer than 3 points or mismatched lengths
/// - Any interval has zero length
/// - Float conversion failures
pub fn compute_parabolic_runout_cubic_spline<F: InterpolationFloat>(
    x: &ArrayView1<F>,
    y: &ArrayView1<F>,
) -> InterpolateResult<Array2<F>> {
    compute_with_ends(
        x,
        y,
        EndCondition::ParabolicRunout,
        EndCondition::ParabolicRunout,
        3,
        "parabolic runout cubic spline",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn pivoted_tridiagonal_solves_non_dominant_system() {
        // [[1, 4, 0], [3, 1, 2], [0, 5, 1]] x = [9, 11, 13] -> x = [1, 2, 3]
        let s: Vec<f64> = solve_tridiagonal_pivoted(
            vec![3.0, 5.0],
            vec![1.0, 1.0, 1.0],
            vec![4.0, 2.0],
            vec![9.0, 11.0, 13.0],
        )
        .expect("solve");
        for (got, want) in s.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-14, "{got} vs {want}");
        }
    }

    #[test]
    fn periodic_slopes_match_at_both_ends() {
        let x = array![0.0_f64, 0.4, 1.1, 1.5, 2.3, 3.0];
        let y = array![0.5_f64, -0.2, 0.9, 1.4, -0.7, 0.5];
        let c: Array2<f64> = compute_periodic_cubic_spline(&x.view(), &y.view()).expect("periodic");
        let last = c.nrows() - 1;
        let h: f64 = x[5] - x[4];
        let d1_end: f64 = c[[last, 1]] + 2.0 * c[[last, 2]] * h + 3.0 * c[[last, 3]] * h * h;
        let d2_end: f64 = 2.0 * c[[last, 2]] + 6.0 * c[[last, 3]] * h;
        assert!(
            (d1_end - c[[0, 1]]).abs() < 1e-13,
            "{d1_end} vs {}",
            c[[0, 1]]
        );
        assert!(
            (d2_end - 2.0 * c[[0, 2]]).abs() < 1e-12,
            "{d2_end} vs {}",
            2.0 * c[[0, 2]]
        );
    }
}
