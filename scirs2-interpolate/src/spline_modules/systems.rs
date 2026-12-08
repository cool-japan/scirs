//! The linear systems of the C2 cubic spline: first and second derivatives at the knots.
//!
//! With `h_i = x_{i+1} - x_i` and the secants `m_i = (y_{i+1} - y_i) / h_i`, the knot slopes
//! `s_i = S'(x_i)` and the knot second derivatives ("moments") `M_i = S''(x_i)` satisfy, at
//! every interior knot,
//!
//! ```text
//! h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1} = 3 (h_i m_{i-1} + h_{i-1} m_i)
//! h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1} = 6 (m_i - m_{i-1})
//! ```
//!
//! plus one equation per end.  Both systems are solved here, each for its own unknowns: the
//! slopes define the pieces (values, first derivatives, integrals), the moments give the
//! second and third derivative.  Neither can be had from the other without cancellation:
//! on an interval that is short compared with its neighbours `M_i = 2 (3 m_i - 2 s_i -
//! s_{i+1}) / h_i` loses all digits although `M_i` is well determined by the data.
//!
//! # Elimination
//!
//! Every row above is diagonally dominant, and so are the end rows:
//!
//! * a prescribed slope or second derivative, and the quadratic end piece (`s_0 + s_1 = 2
//!   m_0`, `M_0 = M_1`), directly;
//! * not-a-knot after the end unknown has been eliminated by hand: the row of the first
//!   interior knot becomes
//!   `(h_0 + h_1) s_1 + h_0 s_2 = (h_1^2 m_0 + h_0 (2 h_0 + 3 h_1) m_1) / (h_0 + h_1)`,
//!   respectively `(h_0 + 2 h_1) M_1 + (h_1 - h_0) M_2 = 6 h_1 (m_1 - m_0) / (h_0 + h_1)`,
//!   and the end unknown follows from the cubic through the first three points
//!   (`M_0 = 6 (m_1 - m_0) / (h_0 + h_1) - M_1 - M_2`; for `s_0` see
//!   [`not_a_knot_end_slope`]).  With four points the two reduced rows are a 2 x 2 system
//!   whose determinant is proportional to the middle gap; the spline is then the cubic through
//!   the four points and its knot values are written down in closed form
//!   ([`four_point_slopes`], [`four_point_moments`]).
//!
//! The systems are therefore solved by Gaussian elimination *without* row interchanges
//! (periodic: with the last unknown as a border).  For a diagonally dominant tridiagonal
//! matrix this is backward stable entry by entry (`|L| |U| <= 3 |A|`, Higham, *Accuracy and
//! Stability of Numerical Algorithms*, 2nd ed., Theorem 9.13), no pivot can vanish (each is
//! at least as large as the off-diagonal entry of its row), and the result does not depend
//! on the scaling of the rows.  Partial pivoting, used before, compares entries of rows that
//! carry different powers of the gaps; on graded knots it interchanged rows and then
//! recovered a small slope as the difference of two large ones (errors of `eps` times the
//! *largest* secant of the data, and an exactly zero pivot for some four-point data).
//!
//! # Accuracy
//!
//! The computed knot values are those of data whose gaps and ordinate differences are
//! changed by a few units in the last place each: the error of a knot value is a small
//! multiple of `eps` times its sensitivity to such changes.  That sensitivity is part of the
//! problem (the end slope of a not-a-knot spline whose first gap is `10^6` times the next two
//! gaps changes by `10^6` relative changes of the neighbouring secants).

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::extended_exponent::{
    difference, Extra, Scalar, SlopeRule, Xf,
};
use crate::traits::InterpolationFloat;

/// End condition of a spline system (one per end of the spline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum EndCondition<F> {
    /// `S'` prescribed at the end.
    FirstDerivative(F),
    /// `S''` prescribed at the end.
    SecondDerivative(F),
    /// `S'''` continuous across the first / last interior knot.
    NotAKnot,
    /// End piece is a quadratic (`S''' = 0` on the end interval).
    ParabolicRunout,
}

/// The kind of an end condition without its value (the value travels through the frame of
/// the rule, see [`SplineSystem`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndKind {
    FirstDerivative,
    SecondDerivative,
    NotAKnot,
    ParabolicRunout,
}

impl<F> EndCondition<F> {
    fn kind(&self) -> EndKind {
        match self {
            EndCondition::FirstDerivative(_) => EndKind::FirstDerivative,
            EndCondition::SecondDerivative(_) => EndKind::SecondDerivative,
            EndCondition::NotAKnot => EndKind::NotAKnot,
            EndCondition::ParabolicRunout => EndKind::ParabolicRunout,
        }
    }
}

/// The unknowns a system is solved for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unknown {
    /// First derivatives `S'(x_i)`.
    Slopes,
    /// Second derivatives `S''(x_i)`.
    Moments,
}

/// A pivot that is exactly zero.  It cannot occur for strictly increasing knots (see the
/// module documentation); the callers turn it into an error that names the knot spacing.
fn zero_pivot() -> InterpolateError {
    InterpolateError::NumericalInstability {
        message: "a pivot of the cubic spline system vanished".to_string(),
    }
}

/// Solve a tridiagonal system by Gaussian elimination without row interchanges.
///
/// `sub[i]` is the entry `(i+1, i)`, `diag[i]` the entry `(i, i)` and `sup[i]` the entry
/// `(i, i+1)`.  Meant for diagonally dominant matrices (see the module documentation).
fn solve_tridiagonal<S: Scalar>(
    sub: &[S],
    mut diag: Vec<S>,
    sup: &[S],
    mut rhs: Vec<S>,
) -> InterpolateResult<Vec<S>> {
    let m = diag.len();
    if m == 0 {
        return Ok(rhs);
    }
    if sub.len() + 1 != m || sup.len() + 1 != m || rhs.len() != m {
        return Err(InterpolateError::ComputationError(
            "Inconsistent tridiagonal system dimensions".to_string(),
        ));
    }
    for i in 0..m - 1 {
        if diag[i].vanishes() {
            return Err(zero_pivot());
        }
        let fact = sub[i] / diag[i];
        diag[i + 1] = diag[i + 1] - fact * sup[i];
        rhs[i + 1] = rhs[i + 1] - fact * rhs[i];
    }
    if diag[m - 1].vanishes() {
        return Err(zero_pivot());
    }
    rhs[m - 1] = rhs[m - 1] / diag[m - 1];
    for i in (0..m - 1).rev() {
        rhs[i] = (rhs[i] - sup[i] * rhs[i + 1]) / diag[i];
    }
    Ok(rhs)
}

/// Solve a cyclic tridiagonal system of at least three unknowns by Gaussian elimination
/// without row interchanges, the last unknown being the border: row `i` is
/// `lower[i] x_{i-1} + diag[i] x_i + upper[i] x_{i+1} = rhs[i]` with cyclic indices.
///
/// The unknowns are recovered by back substitution from the eliminated rows (no solution
/// of a smaller system is corrected afterwards, so no large intermediate values cancel).
fn solve_cyclic<S: Scalar>(
    lower: &[S],
    diag: &[S],
    upper: &[S],
    rhs: &[S],
) -> InterpolateResult<Vec<S>> {
    let k = diag.len();
    if k < 3 || lower.len() != k || upper.len() != k || rhs.len() != k {
        return Err(InterpolateError::ComputationError(
            "Inconsistent cyclic tridiagonal system dimensions".to_string(),
        ));
    }
    let zero = S::int(0);
    let c = k - 1;
    let mut d: Vec<S> = diag[..c].to_vec();
    let mut r: Vec<S> = rhs[..c].to_vec();
    // the column of the last unknown within the leading rows
    let mut f = vec![zero; c];
    f[0] = lower[0];
    f[c - 1] = f[c - 1] + upper[c - 1];
    // the last row: its entry in the column being eliminated, its diagonal, its right side
    let mut g = upper[k - 1];
    let mut dl = diag[k - 1];
    let mut rl = rhs[k - 1];
    for i in 0..c {
        if d[i].vanishes() {
            return Err(zero_pivot());
        }
        if i + 1 < c {
            let fact = lower[i + 1] / d[i];
            d[i + 1] = d[i + 1] - fact * upper[i];
            r[i + 1] = r[i + 1] - fact * r[i];
            f[i + 1] = f[i + 1] - fact * f[i];
        }
        let fact = g / d[i];
        rl = rl - fact * r[i];
        dl = dl - fact * f[i];
        g = if i + 1 < c { -(fact * upper[i]) } else { zero };
        if i + 2 == c {
            // the original entry of the last row in the column of the unknown before it
            g = g + lower[k - 1];
        }
    }
    if dl.vanishes() {
        return Err(zero_pivot());
    }
    let last = rl / dl;
    let mut x = vec![zero; k];
    x[k - 1] = last;
    x[c - 1] = (r[c - 1] - f[c - 1] * last) / d[c - 1];
    for i in (0..c - 1).rev() {
        x[i] = (r[i] - upper[i] * x[i + 1] - f[i] * last) / d[i];
    }
    Ok(x)
}

/// Knot slopes of the cubic through four points (the not-a-knot spline of four points) as
/// combinations of the three secants whose coefficients are formed from sums, products and
/// quotients of gaps only: `d01 = h_0 + h_1`, `d12 = h_1 + h_2`.
fn four_point_slopes<S: Scalar>(h: &[S], m: &[S], d01: S, d12: S) -> Vec<S> {
    let one = S::int(1);
    let (h0, h1, h2) = (h[0], h[1], h[2]);
    let (m0, m1, m2) = (m[0], m[1], m[2]);
    let span = d01 + h2;
    let sum = d01 + d12;
    // at x_0 and, mirrored, at x_3
    let a0 = one + h0 / d01 + h0 / span;
    let a1 = h0 / d01 + h0 * sum / (d12 * span);
    let a2 = h0 * d01 / (d12 * span);
    let b0 = one + h2 / d12 + h2 / span;
    let b1 = h2 / d12 + h2 * sum / (d01 * span);
    let b2 = h2 * d12 / (d01 * span);
    // at x_1 and, mirrored, at x_2
    let c0 = h1 * d12 / (d01 * span);
    let c1 = h0 / d01 + h0 * h1 * sum / (d12 * d01 * span);
    let c2 = h0 * h1 / (d12 * span);
    let e0 = h1 * d01 / (d12 * span);
    let e1 = h2 / d12 + h2 * h1 * sum / (d01 * d12 * span);
    let e2 = h2 * h1 / (d01 * span);
    vec![
        a0 * m0 - a1 * m1 + a2 * m2,
        c0 * m0 + c1 * m1 - c2 * m2,
        e0 * m2 + e1 * m1 - e2 * m0,
        b0 * m2 - b1 * m1 + b2 * m0,
    ]
}

/// Knot second derivatives of the cubic through four points: `p''` is linear and takes the
/// values `2 D_0`, `2 D_1` (the second divided differences of the first and of the last
/// three points) at the centroids of those points, which lie `(x_3 - x_0) / 3` apart.
fn four_point_moments<S: Scalar>(h: &[S], m: &[S], d01: S, d12: S) -> Vec<S> {
    let two = S::int(2);
    let (h0, h1, h2) = (h[0], h[1], h[2]);
    let dd0 = (m[1] - m[0]) / d01;
    let dd1 = (m[2] - m[1]) / d12;
    let span = d01 + h2;
    vec![
        two * (dd0 * (span + h0 + d01) - dd1 * (h0 + d01)) / span,
        two * (dd0 * (h1 + d12) + dd1 * (h0 - h1)) / span,
        two * (dd0 * (h2 - h1) + dd1 * (d01 + h1)) / span,
        two * (dd1 * (span + d12 + h2) - dd0 * (d12 + h2)) / span,
    ]
}

/// The slope `s_0` at the end of a not-a-knot spline, whose first two pieces are one cubic
/// `p` on `[x_0, x_2]`, from the slopes at the knots next to it.
///
/// `p` passes through the first three points, which leaves one condition to be taken from
/// the solved system.  Two choices, with `D = (m_1 - m_0) / (h_0 + h_1)`:
///
/// * the slope at `x_2`: `s_0 = m_0 - 2 h_0 D + h_0 (s_2 - m_1) / h_1`.  The difference
///   `s_2 - m_1` is `O(h_1)`, so this form loses a factor `h_0 / h_1` when the second gap is
///   short;
/// * the second derivative at `x_2`, taken from the piece on the right of `x_2`,
///   `M = 2 (3 m_2 - 2 s_2 - s_3) / h_2`:
///   `s_0 = m_0 - h_0 D (2 h_0 + 3 h_1) / (h_0 + 2 h_1) + h_0 M (h_0 + h_1) / (2 (h_0 + 2 h_1))`,
///   which loses a factor `h_0 / h_2` instead.
///
/// The form with the smaller error scale is used.  What remains, a factor
/// `h_0 / max(h_1, h_2)`, is the sensitivity of `s_0` itself: the end of a cubic that is
/// pinned down by points clustered far away.
///
/// `right` holds `(h_2, m_2, s_3)` when the spline has a third interval.  The slope at the
/// other end follows from the mirrored data (all slopes and secants negated).
fn not_a_knot_end_slope<S: Scalar>(
    h0: S,
    h1: S,
    d: S,
    m0: S,
    m1: S,
    s2: S,
    right: Option<(S, S, S)>,
) -> S {
    let two = S::int(2);
    let three = S::int(3);
    let dd = (m1 - m0) / d;
    if let Some((h2, m2, s3)) = right {
        let w = h0 + two * h1;
        // error scales of the two forms, common factor h_0 left out
        let by_slope = (s2.magnitude() + m1.magnitude()) / h1;
        let by_curvature =
            (three * m2.magnitude() + two * s2.magnitude() + s3.magnitude()) * (d / w) / h2;
        if by_curvature < by_slope {
            let curvature = two * (three * m2 - two * s2 - s3) / h2;
            return m0 - h0 * dd * (two * h0 + three * h1) / w + h0 * curvature * d / (two * w);
        }
    }
    m0 - two * h0 * dd + h0 * ((s2 - m1) / h1)
}

/// The slope or the moment system of a non-periodic spline as a [`SlopeRule`].  Its extras
/// are, in this order: the span `x_2 - x_0` of the first two intervals, the span
/// `x_{n-1} - x_{n-3}` of the last two (both from the coordinates, used by the not-a-knot
/// rows), and the values of the start and of the end condition (a slope or a second
/// derivative; zero when the condition has no value).
pub(crate) struct SplineSystem<F> {
    pub(crate) start: EndCondition<F>,
    pub(crate) end: EndCondition<F>,
    pub(crate) unknown: Unknown,
}

impl<F: InterpolationFloat> SplineSystem<F> {
    fn value_extra(condition: &EndCondition<F>) -> Extra<F> {
        match condition {
            EndCondition::FirstDerivative(v) => Extra {
                value: Xf::new(*v),
                px: -1,
                py: 1,
            },
            EndCondition::SecondDerivative(v) => Extra {
                value: Xf::new(*v),
                px: -2,
                py: 1,
            },
            _ => Extra {
                value: Xf::zero(),
                px: 0,
                py: 0,
            },
        }
    }

    /// The end conditions as (kind, value in the units of the frame) after the conventions
    /// for two and three points.
    fn ends<S: Scalar<Real = F>>(
        &self,
        n: usize,
        m: &[S],
        extras: &[S],
    ) -> ((EndKind, S), (EndKind, S)) {
        let mut start = (self.start.kind(), extras[2]);
        let mut end = (self.end.kind(), extras[3]);
        if n == 2 {
            // A single interval: not-a-knot is a convention, use the chord slope.
            if start.0 == EndKind::NotAKnot {
                start = (EndKind::FirstDerivative, m[0]);
            }
            if end.0 == EndKind::NotAKnot {
                end = (EndKind::FirstDerivative, m[0]);
            }
        }
        if n == 3 && start.0 == EndKind::NotAKnot && end.0 == EndKind::NotAKnot {
            // Both not-a-knot conditions coincide; SciPy builds the parabola through the
            // three points, which is exactly the parabolic-runout system for n = 3.
            start.0 = EndKind::ParabolicRunout;
            end.0 = EndKind::ParabolicRunout;
        }
        (start, end)
    }

    fn knot_slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let one = S::int(1);
        let two = S::int(2);
        let three = S::int(3);
        let half = one / two;
        let m: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let (d_first, d_last) = (extras[0], extras[1]);
        let (start, end) = self.ends(n, &m, extras);
        let nak_start = start.0 == EndKind::NotAKnot;
        let nak_end = end.0 == EndKind::NotAKnot;
        if n == 4 && nak_start && nak_end {
            return Ok(four_point_slopes(h, &m, d_first, d_last));
        }

        // unknowns s_lo ..= s_hi (a not-a-knot end unknown is eliminated by hand)
        let lo = usize::from(nak_start);
        let hi = if nak_end { n - 2 } else { n - 1 };
        let k = hi + 1 - lo;
        let mut sub = vec![zero; k - 1];
        let mut diag = vec![zero; k];
        let mut sup = vec![zero; k - 1];
        let mut rhs = vec![zero; k];
        for i in lo.max(1)..=hi.min(n - 2) {
            let r = i - lo;
            if r > 0 {
                sub[r - 1] = h[i];
            }
            diag[r] = two * (h[i - 1] + h[i]);
            if r + 1 < k {
                sup[r] = h[i - 1];
            }
            rhs[r] = three * (h[i] * m[i - 1] + h[i - 1] * m[i]);
        }

        match start {
            (EndKind::NotAKnot, _) => {
                diag[0] = d_first;
                sup[0] = h[0];
                rhs[0] = (h[1] * h[1] * m[0] + h[0] * (two * h[0] + three * h[1]) * m[1]) / d_first;
            }
            (EndKind::FirstDerivative, v) => {
                diag[0] = one;
                sup[0] = zero;
                rhs[0] = v;
            }
            (EndKind::SecondDerivative, v) => {
                diag[0] = two * h[0];
                sup[0] = h[0];
                rhs[0] = -half * v * h[0] * h[0] + three * dy[0];
            }
            (EndKind::ParabolicRunout, _) => {
                diag[0] = one;
                sup[0] = one;
                rhs[0] = two * m[0];
            }
        }

        let last = n - 1;
        match end {
            (EndKind::NotAKnot, _) => {
                let (g0, g1) = (h[last - 1], h[last - 2]);
                diag[k - 1] = d_last;
                sub[k - 2] = g0;
                rhs[k - 1] =
                    (g1 * g1 * m[last - 1] + g0 * (two * g0 + three * g1) * m[last - 2]) / d_last;
            }
            (EndKind::FirstDerivative, v) => {
                diag[k - 1] = one;
                sub[k - 2] = zero;
                rhs[k - 1] = v;
            }
            (EndKind::SecondDerivative, v) => {
                diag[k - 1] = two * h[last - 1];
                sub[k - 2] = h[last - 1];
                rhs[k - 1] = half * v * h[last - 1] * h[last - 1] + three * dy[last - 1];
            }
            (EndKind::ParabolicRunout, _) => {
                diag[k - 1] = one;
                sub[k - 2] = one;
                rhs[k - 1] = two * m[last - 1];
            }
        }

        let solved = solve_tridiagonal(&sub, diag, &sup, rhs)?;
        let mut s = vec![zero; n];
        s[lo..=hi].copy_from_slice(&solved);
        if nak_start {
            let right = (n >= 4).then(|| (h[2], m[2], s[3]));
            s[0] = not_a_knot_end_slope(h[0], h[1], d_first, m[0], m[1], s[2], right);
        }
        if nak_end {
            let right = (n >= 4).then(|| (h[last - 3], -m[last - 3], -s[last - 3]));
            s[last] = -not_a_knot_end_slope(
                h[last - 1],
                h[last - 2],
                d_last,
                -m[last - 1],
                -m[last - 2],
                -s[last - 2],
                right,
            );
        }
        Ok(s)
    }

    fn knot_moments<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let one = S::int(1);
        let two = S::int(2);
        let six = S::int(6);
        let m: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let (d_first, d_last) = (extras[0], extras[1]);
        let (start, end) = self.ends(n, &m, extras);
        let nak_start = start.0 == EndKind::NotAKnot;
        let nak_end = end.0 == EndKind::NotAKnot;
        if n == 4 && nak_start && nak_end {
            return Ok(four_point_moments(h, &m, d_first, d_last));
        }

        let lo = usize::from(nak_start);
        let hi = if nak_end { n - 2 } else { n - 1 };
        let k = hi + 1 - lo;
        let mut sub = vec![zero; k - 1];
        let mut diag = vec![zero; k];
        let mut sup = vec![zero; k - 1];
        let mut rhs = vec![zero; k];
        for i in lo.max(1)..=hi.min(n - 2) {
            let r = i - lo;
            if r > 0 {
                sub[r - 1] = h[i - 1];
            }
            diag[r] = two * (h[i - 1] + h[i]);
            if r + 1 < k {
                sup[r] = h[i];
            }
            rhs[r] = six * (m[i] - m[i - 1]);
        }

        match start {
            (EndKind::NotAKnot, _) => {
                diag[0] = h[0] + two * h[1];
                sup[0] = h[1] - h[0];
                rhs[0] = six * h[1] * ((m[1] - m[0]) / d_first);
            }
            (EndKind::FirstDerivative, v) => {
                diag[0] = two * h[0];
                sup[0] = h[0];
                rhs[0] = six * (m[0] - v);
            }
            (EndKind::SecondDerivative, v) => {
                diag[0] = one;
                sup[0] = zero;
                rhs[0] = v;
            }
            (EndKind::ParabolicRunout, _) => {
                diag[0] = one;
                sup[0] = -one;
                rhs[0] = zero;
            }
        }

        let last = n - 1;
        match end {
            (EndKind::NotAKnot, _) => {
                let (g0, g1) = (h[last - 1], h[last - 2]);
                diag[k - 1] = g0 + two * g1;
                sub[k - 2] = g1 - g0;
                rhs[k - 1] = six * g1 * ((m[last - 1] - m[last - 2]) / d_last);
            }
            (EndKind::FirstDerivative, v) => {
                diag[k - 1] = two * h[last - 1];
                sub[k - 2] = h[last - 1];
                rhs[k - 1] = six * (v - m[last - 1]);
            }
            (EndKind::SecondDerivative, v) => {
                diag[k - 1] = one;
                sub[k - 2] = zero;
                rhs[k - 1] = v;
            }
            (EndKind::ParabolicRunout, _) => {
                diag[k - 1] = one;
                sub[k - 2] = -one;
                rhs[k - 1] = zero;
            }
        }

        let solved = solve_tridiagonal(&sub, diag, &sup, rhs)?;
        let mut moments = vec![zero; n];
        moments[lo..=hi].copy_from_slice(&solved);
        // p'' of the cubic through three points is linear with the mean value 2 D at their
        // centroid: M_0 + M_1 + M_2 = 6 D
        if nak_start {
            moments[0] = six * ((m[1] - m[0]) / d_first) - moments[1] - moments[2];
        }
        if nak_end {
            moments[last] = six * ((m[last - 1] - m[last - 2]) / d_last)
                - moments[last - 1]
                - moments[last - 2];
        }
        Ok(moments)
    }
}

impl<F: InterpolationFloat> SlopeRule<F> for SplineSystem<F> {
    fn extras(&self, x: &[F]) -> Vec<Extra<F>> {
        let n = x.len();
        let length = |a: F, b: F| Extra {
            value: difference(a, b),
            px: 1,
            py: 0,
        };
        vec![
            length(x[0], x[2.min(n - 1)]),
            length(x[n.saturating_sub(3)], x[n - 1]),
            Self::value_extra(&self.start),
            Self::value_extra(&self.end),
        ]
    }

    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        match self.unknown {
            Unknown::Slopes => self.knot_slopes(h, dy, extras),
            Unknown::Moments => self.knot_moments(h, dy, extras),
        }
    }
}

/// The slope or the moment system of a periodic spline (`y[0] == y[n-1]` is checked by the
/// caller) as a [`SlopeRule`]; the value at the last knot repeats the first.
pub(crate) struct PeriodicSystem {
    pub(crate) unknown: Unknown,
}

impl<F: InterpolationFloat> SlopeRule<F> for PeriodicSystem {
    fn slopes<S: Scalar<Real = F>>(
        &self,
        h: &[S],
        dy: &[S],
        _extras: &[S],
    ) -> InterpolateResult<Vec<S>> {
        let n = h.len() + 1;
        let zero = S::int(0);
        let one = S::int(1);
        let two = S::int(2);
        let three = S::int(3);
        let six = S::int(6);
        let m: Vec<S> = h.iter().zip(dy).map(|(&gap, &diff)| diff / gap).collect();
        let moments = self.unknown == Unknown::Moments;

        if n == 2 {
            // y[0] == y[1]: the spline is the constant; its slope is the (zero) chord slope.
            return Ok(if moments {
                vec![zero, zero]
            } else {
                vec![m[0], m[0]]
            });
        }
        if n == 3 {
            if moments {
                // two unknowns: 2 M_0 + M_1 = 6 E = -(M_0 + 2 M_1)
                let e = six * ((m[0] - m[1]) / (h[0] + h[1]));
                return Ok(vec![e, -e, e]);
            }
            // Two intervals: S' is the same at all three knots (SciPy's closed form).
            let mut num = zero;
            let mut den = zero;
            for i in 0..2 {
                num = num + m[i] / h[i];
                den = den + one / h[i];
            }
            return Ok(vec![num / den; 3]);
        }

        // Unknowns 0 .. n-2 (the value at x_{n-1} is the one at x_0), indices cyclic.
        //
        // The elimination closes the cycle between its last two unknowns: there, and only
        // there, a product of entries from around the cycle is added to an entry of the
        // matrix.  That product is at most as large as the weakest coupling of the cycle
        // (two neighbouring moments are coupled by the gap between them, two neighbouring
        // slopes, after the rows are divided by their two gaps, by its reciprocal), so the
        // unknowns are numbered such that the strongest coupling is the one that closes the
        // cycle -- the largest gap for the moments, the smallest for the slopes -- and the
        // sum does not swamp a small entry.
        let k = n - 1;
        let mut pick = 0;
        for i in 1..k {
            let stronger = if moments {
                h[i] > h[pick]
            } else {
                h[i] < h[pick]
            };
            if stronger {
                pick = i;
            }
        }
        // unknown t of the elimination is the knot (t + shift) mod k, and the gap `pick`
        // lies between the unknowns k-2 and k-1
        let shift = (pick + 2) % k;
        let mut lower = vec![zero; k];
        let mut diag = vec![zero; k];
        let mut upper = vec![zero; k];
        let mut rhs = vec![zero; k];
        for t in 0..k {
            let i = (t + shift) % k;
            let p = if i == 0 { k - 1 } else { i - 1 };
            diag[t] = two * (h[p] + h[i]);
            if moments {
                lower[t] = h[p];
                upper[t] = h[i];
                rhs[t] = six * (m[i] - m[p]);
            } else {
                lower[t] = h[i];
                upper[t] = h[p];
                rhs[t] = three * (h[i] * m[p] + h[p] * m[i]);
            }
        }
        let solved = solve_cyclic(&lower, &diag, &upper, &rhs)?;
        let mut values = vec![zero; n];
        for (t, &v) in solved.iter().enumerate() {
            values[(t + shift) % k] = v;
        }
        values[n - 1] = values[0];
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_stability_modules::extended_exponent::assert_paths_agree;

    #[test]
    fn tridiagonal_elimination_solves_a_dominant_system() {
        // [[4, 1, 0], [1, 4, 1], [0, 1, 4]] x = [6, 12, 14] -> x = [1, 2, 3]
        let x: Vec<f64> = solve_tridiagonal(
            &[1.0, 1.0],
            vec![4.0, 4.0, 4.0],
            &[1.0, 1.0],
            vec![6.0, 12.0, 14.0],
        )
        .expect("solve");
        for (got, want) in x.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-15, "{got} vs {want}");
        }
    }

    #[test]
    fn cyclic_elimination_solves_a_dominant_system() {
        // rows l x_{i-1} + d x_i + u x_{i+1}, cyclic, with x = [1, -2, 3, 0.5, -1]
        let x = [1.0_f64, -2.0, 3.0, 0.5, -1.0];
        let lower = [1.0_f64, 0.5, 2.0, 1.0, 0.25];
        let diag = [4.0_f64, 5.0, 6.0, 3.0, 4.0];
        let upper = [2.0_f64, 1.5, 1.0, 0.5, 3.0];
        let k = x.len();
        let rhs: Vec<f64> = (0..k)
            .map(|i| lower[i] * x[(i + k - 1) % k] + diag[i] * x[i] + upper[i] * x[(i + 1) % k])
            .collect();
        for size in [3, 4, 5] {
            // the leading `size` unknowns as a cyclic system of their own
            let xs = &x[..size];
            let rhs: Vec<f64> = (0..size)
                .map(|i| {
                    lower[i] * xs[(i + size - 1) % size]
                        + diag[i] * xs[i]
                        + upper[i] * xs[(i + 1) % size]
                })
                .collect();
            let got =
                solve_cyclic(&lower[..size], &diag[..size], &upper[..size], &rhs).expect("solve");
            for (g, w) in got.iter().zip(xs) {
                assert!((g - w).abs() < 1e-14, "size {size}: {g} vs {w}");
            }
        }
        let got = solve_cyclic(&lower, &diag, &upper, &rhs).expect("solve");
        for (g, w) in got.iter().zip(x) {
            assert!((g - w).abs() < 1e-14, "{g} vs {w}");
        }
    }

    /// Every system gives the same knot values, bit for bit, on plain numbers and in
    /// extended-exponent arithmetic.
    #[test]
    fn systems_are_the_same_in_plain_and_extended_arithmetic() {
        let ends: [(EndCondition<f64>, EndCondition<f64>, usize); 6] = [
            (
                EndCondition::SecondDerivative(0.0),
                EndCondition::SecondDerivative(0.0),
                2,
            ),
            (EndCondition::NotAKnot, EndCondition::NotAKnot, 2),
            (
                EndCondition::FirstDerivative(0.7),
                EndCondition::FirstDerivative(-1.3),
                2,
            ),
            (
                EndCondition::SecondDerivative(2.5),
                EndCondition::SecondDerivative(-0.8),
                2,
            ),
            (
                EndCondition::ParabolicRunout,
                EndCondition::ParabolicRunout,
                3,
            ),
            (
                EndCondition::NotAKnot,
                EndCondition::FirstDerivative(0.25),
                2,
            ),
        ];
        for unknown in [Unknown::Slopes, Unknown::Moments] {
            for (start, end, min_points) in ends {
                assert_paths_agree(
                    &SplineSystem {
                        start,
                        end,
                        unknown,
                    },
                    min_points,
                    false,
                );
            }
            assert_paths_agree(&PeriodicSystem { unknown }, 2, true);
        }
    }

    /// The cubic `x^3` is its own not-a-knot spline: slopes `3 x^2` and second derivatives
    /// `6 x` at the knots, for four points (closed form) and for more (reduced system), also
    /// on unequal gaps.
    #[test]
    fn not_a_knot_reproduces_a_cubic() {
        let rule = |unknown| SplineSystem::<f64> {
            start: EndCondition::NotAKnot,
            end: EndCondition::NotAKnot,
            unknown,
        };
        for x in [
            vec![0.0_f64, 1.0, 2.0, 3.0],
            vec![-1.0_f64, 0.5, 0.75, 3.0],
            vec![-2.0_f64, -1.0, 0.0, 0.5, 2.0],
            vec![-2.0_f64, -1.5, 0.0, 0.25, 1.0, 1.5, 4.0],
        ] {
            let n = x.len();
            let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
            let dy: Vec<f64> = x.windows(2).map(|w| w[1].powi(3) - w[0].powi(3)).collect();
            let extras = [x[2] - x[0], x[n - 1] - x[n - 3], 0.0, 0.0];
            let s = rule(Unknown::Slopes)
                .slopes::<f64>(&h, &dy, &extras)
                .expect("slopes");
            let mom = rule(Unknown::Moments)
                .slopes::<f64>(&h, &dy, &extras)
                .expect("moments");
            for i in 0..n {
                assert!(
                    (s[i] - 3.0 * x[i] * x[i]).abs() < 1e-12,
                    "slope {i} of {x:?}: {}",
                    s[i]
                );
                assert!(
                    (mom[i] - 6.0 * x[i]).abs() < 1e-12,
                    "moment {i} of {x:?}: {}",
                    mom[i]
                );
            }
        }
    }
}
