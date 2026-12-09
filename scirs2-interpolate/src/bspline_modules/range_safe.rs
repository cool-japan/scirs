//! Local B-spline evaluation with an extended exponent: de Boor's algorithm, derivatives and
//! definite integrals computed from the few coefficients that are non-zero at the point,
//! without intermediate overflow or underflow.
//!
//! The plain computations (`BSpline::derivative_bspline`, `BSpline::antiderivative`) build
//! the derivative / antiderivative spline on the whole knot vector; a coefficient of it can
//! overflow (a subnormal knot gap somewhere, data near `f64::MAX`, the cumulative integral
//! over the whole base interval) although the derivative at the point or the integral over
//! `[a, b]` is representable.  The functions here form only what the result depends on, in
//! [`Ext`] arithmetic, and round once at the end.  Every [`Ext`] operation rounds like the
//! corresponding floating-point operation as long as that stays in the normal range, so the
//! results coincide bit for bit with the plain algorithms there.

use scirs2_core::ndarray::{s, ArrayView1};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, RemAssign, Sub, SubAssign};

use crate::error::{InterpolateError, InterpolateResult};

use super::core::{basis_values, find_interval, find_interval_with, finite_value, BSpline};
use super::extended::{Ext, PlainGuard};

/// de Boor's algorithm for the degree-`k` piece through the coefficients `coeffs[0..=k]` (the
/// coefficients `idx ..= idx + k` of the spline) on the knots `t`, at `x`: the same steps as
/// `BSpline::evaluate` takes, in extended arithmetic.
pub(crate) fn de_boor_window<T: Float>(
    t: &ArrayView1<T>,
    k: usize,
    idx: usize,
    mut coeffs: Vec<Ext<T>>,
    x: T,
) -> Ext<T> {
    for r in 1..=k {
        for j in (r..=k).rev() {
            let left_idx = idx + j;
            let right_idx = idx + j + k + 1 - r;
            if left_idx >= t.len() || right_idx >= t.len() {
                continue;
            }
            let (left, right) = (t[left_idx], t[right_idx]);
            if right == left {
                continue;
            }
            // both weights from direct differences (`1 - alpha` would carry an absolute error
            // of `u` into a weight close to zero)
            let width = Ext::difference(right, left);
            let alpha = Ext::difference(x, left).div(width);
            let beta = Ext::difference(right, x).div(width);
            coeffs[j] = coeffs[j - 1].mul(beta).add(coeffs[j].mul(alpha));
        }
    }
    coeffs[k]
}

/// [`de_boor_window`] in plain arithmetic through a [`PlainGuard`]: the same steps and, while
/// the guard stays `ok`, the same bits (the weights `alpha` and `beta` of the plain path
/// are the floating-point numbers the extended path rounds to, see [`PlainGuard`]).
pub(crate) fn de_boor_window_plain<T: Float>(
    g: &mut PlainGuard,
    t: &ArrayView1<T>,
    k: usize,
    idx: usize,
    coeffs: &mut [T],
    x: T,
) -> T {
    for r in 1..=k {
        for j in (r..=k).rev() {
            let left_idx = idx + j;
            let right_idx = idx + j + k + 1 - r;
            if left_idx >= t.len() || right_idx >= t.len() {
                continue;
            }
            let (left, right) = (t[left_idx], t[right_idx]);
            if right == left {
                continue;
            }
            let width = g.sub(right, left);
            let offset = g.sub(x, left);
            let alpha = g.div(offset, width);
            let rest = g.sub(right, x);
            let beta = g.div(rest, width);
            let a = g.mul(coeffs[j - 1], beta);
            let b = g.mul(coeffs[j], alpha);
            coeffs[j] = g.add(a, b);
        }
    }
    coeffs[k]
}

/// The parts of an integral that reaches from outside into the base interval (see
/// [`BSpline::outside_split`]).
struct OutsideSplit<T> {
    left: Option<(usize, T, T)>,
    right: Option<(usize, T, T)>,
    inner_lo: T,
    inner_hi: T,
}

/// `d` as a floating-point number (a degree or a small integer).
fn degree_as<T: Float>(d: usize) -> InterpolateResult<T> {
    T::from(d).ok_or_else(|| {
        InterpolateError::ComputationError(
            "failed to convert a B-spline degree to a floating point number".to_string(),
        )
    })
}

impl<T> BSpline<T>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign,
{
    /// The value on the knot interval `interval` at `x` (degree >= 1), computed with an
    /// extended exponent: used when the plain de Boor recursion overflows in an intermediate
    /// step (coefficients near `f64::MAX`, extrapolation far outside the base interval).
    pub(crate) fn de_boor_extended(&self, interval: usize, x: T) -> Ext<T> {
        let k = self.k;
        let n = self.c.len();
        let mut idx = interval.saturating_sub(k);
        if idx > n - k - 1 {
            idx = n - k - 1;
        }
        let coeffs = (0..=k)
            .map(|i| {
                if idx + i < n {
                    Ext::from_float(self.c[idx + i])
                } else {
                    Ext::zero()
                }
            })
            .collect();
        de_boor_window(&self.t.view(), k, idx, coeffs, x)
    }

    /// The `nu`-th derivative (`1 <= nu`) at the already resolved argument `x`: the value of
    /// the derivative B-spline of [`BSpline::derivative_bspline`] at `x`, formed from the
    /// `k + 1` coefficients that are non-zero there, so that a coefficient of the derivative
    /// spline that overflows elsewhere does not matter.  An error only when the derivative at
    /// `x` itself is not representable.
    pub(crate) fn derivative_local(&self, x: T, nu: usize) -> InterpolateResult<T> {
        self.derivative_local_with(x, nu, true)
    }

    /// [`BSpline::derivative_local`]; `allow_plain = false` forces the extended computation
    /// (for the bit-identity tests of the two paths).
    pub(crate) fn derivative_local_with(
        &self,
        x: T,
        nu: usize,
        allow_plain: bool,
    ) -> InterpolateResult<T> {
        let k = self.k;
        let n = self.c.len();
        if nu > k {
            return Ok(T::zero());
        }
        let kd = k - nu;
        let len = self.t.len();
        // the derivative spline: knots t[nu .. len - nu], degree kd, n - nu coefficients
        let td = self.t.slice(s![nu..len - nu]);
        let nd = n - nu;
        let interval = find_interval(&td, kd, x);
        let (idx, count) = if kd == 0 {
            (interval, 1usize)
        } else {
            let mut idx = interval.saturating_sub(kd);
            if idx > nd - kd - 1 {
                idx = nd - kd - 1;
            }
            (idx, kd + 1)
        };
        if allow_plain {
            if let Some(v) = self.derivative_local_plain(&td, x, nu, idx, count)? {
                return Ok(v);
            }
        }
        // derivative coefficients idx .. idx + count from c[idx .. idx + count + nu]:
        // level r has the coefficients (k - r + 1) (d[i+1] - d[i]) / (t[i+k+1] - t[i+r])
        let mut window: Vec<Ext<T>> = (0..count + nu)
            .map(|m| {
                if idx + m < n {
                    Ext::from_float(self.c[idx + m])
                } else {
                    Ext::zero()
                }
            })
            .collect();
        for r in 1..=nu {
            let factor = T::from_usize(k - r + 1).ok_or_else(|| {
                InterpolateError::ComputationError(
                    "failed to convert B-spline degree to a floating point number".to_string(),
                )
            })?;
            let factor = Ext::from_float(factor);
            let next = (0..window.len() - 1)
                .map(|m| {
                    let i = idx + m;
                    let (hi, lo) = (self.t[i + k + 1], self.t[i + r]);
                    if hi > lo {
                        window[m + 1]
                            .sub(window[m])
                            .mul(factor)
                            .div(Ext::difference(hi, lo))
                    } else {
                        Ext::zero()
                    }
                })
                .collect();
            window = next;
        }
        let value = if kd == 0 {
            window[0]
        } else {
            de_boor_window(&td, kd, idx, window, x)
        };
        finite_value(value.to_float()).map_err(|_| {
            InterpolateError::overflow(format!(
                "B-spline derivative of order {nu} is not representable in the floating-point type"
            ))
        })
    }

    /// The fast path of [`BSpline::derivative_local`]: the same operations in plain
    /// arithmetic through a [`PlainGuard`].  `Some(value)` (bit-identical to the extended
    /// computation) when the guard stayed `ok` and the value is finite, `None` otherwise.
    fn derivative_local_plain(
        &self,
        td: &ArrayView1<T>,
        x: T,
        nu: usize,
        idx: usize,
        count: usize,
    ) -> InterpolateResult<Option<T>> {
        let k = self.k;
        let n = self.c.len();
        let kd = k - nu;
        let mut g = PlainGuard::new();
        // at most k + 1 coefficients: a fixed buffer avoids an allocation per call
        let mut buf = [T::zero(); 8];
        let mut heap;
        let window: &mut [T] = if count + nu <= buf.len() {
            &mut buf[..count + nu]
        } else {
            heap = vec![T::zero(); count + nu];
            &mut heap[..]
        };
        for (m, slot) in window.iter_mut().enumerate() {
            if idx + m < n {
                *slot = self.c[idx + m];
            }
        }
        let mut len = window.len();
        for r in 1..=nu {
            let factor = T::from_usize(k - r + 1).ok_or_else(|| {
                InterpolateError::ComputationError(
                    "failed to convert B-spline degree to a floating point number".to_string(),
                )
            })?;
            for m in 0..len - 1 {
                let i = idx + m;
                let (hi, lo) = (self.t[i + k + 1], self.t[i + r]);
                window[m] = if hi > lo {
                    let d = g.sub(window[m + 1], window[m]);
                    let d = g.mul(d, factor);
                    let dt = g.sub(hi, lo);
                    g.div(d, dt)
                } else {
                    T::zero()
                };
            }
            len -= 1;
        }
        let value = if kd == 0 {
            window[0]
        } else {
            de_boor_window_plain(&mut g, td, kd, idx, &mut window[..len], x)
        };
        Ok((g.ok && value.is_finite()).then_some(PlainGuard::out(value)))
    }

    /// `integral_a^{a + delta}` of the polynomial piece of the knot interval `s` (`delta >= 0`;
    /// `a` need not lie in the interval: the piece is continued), from its Taylor expansion
    /// at `a`: `sum_j S^(j)(a) delta^(j+1) / (j+1)!`, evaluated by Horner's rule.  The
    /// derivatives come from the piece's `k + 1` coefficients by repeated differencing (the
    /// coefficients of the derivative splines) and de Boor's algorithm on each level, all
    /// local: no antiderivative value, so nothing cancels however short `delta` is.  Plain
    /// arithmetic through the guard.
    fn piece_integral_plain(
        &self,
        g: &mut PlainGuard,
        s: usize,
        a: T,
        delta: T,
    ) -> InterpolateResult<T> {
        let k = self.k;
        let n = self.c.len();
        let len = self.t.len();
        let idx = s.saturating_sub(k).min(n - k - 1);
        let mut w = [T::zero(); 8];
        let mut heap_w;
        let w: &mut [T] = if k < 8 {
            &mut w[..k + 1]
        } else {
            heap_w = vec![T::zero(); k + 1];
            &mut heap_w[..]
        };
        for (m, slot) in w.iter_mut().enumerate() {
            *slot = self.c[idx + m];
        }
        let mut values = [T::zero(); 8];
        let mut heap_v;
        let values: &mut [T] = if k < 8 {
            &mut values[..k + 1]
        } else {
            heap_v = vec![T::zero(); k + 1];
            &mut heap_v[..]
        };
        let mut scratch = [T::zero(); 8];
        let mut heap_s;
        let scratch: &mut [T] = if k < 8 {
            &mut scratch[..k + 1]
        } else {
            heap_s = vec![T::zero(); k + 1];
            &mut heap_s[..]
        };
        for j in 0..=k {
            let kd = k - j;
            values[j] = if kd == 0 {
                w[0]
            } else {
                scratch[..=kd].copy_from_slice(&w[..=kd]);
                let td = self.t.slice(s![j..len - j]);
                de_boor_window_plain(g, &td, kd, idx, &mut scratch[..=kd], a)
            };
            if kd > 0 {
                let factor = degree_as::<T>(kd)?;
                for m in 0..kd {
                    let i = idx + m;
                    let (hi, lo) = (self.t[i + k + 1], self.t[i + j + 1]);
                    w[m] = if hi > lo {
                        let d = g.sub(w[m + 1], w[m]);
                        let d = g.mul(d, factor);
                        let dt = g.sub(hi, lo);
                        g.div(d, dt)
                    } else {
                        T::zero()
                    };
                }
            }
        }
        let mut h = values[k];
        for j in (0..k).rev() {
            let q = g.mul(h, delta);
            let q = g.div(q, degree_as::<T>(j + 2)?);
            h = g.add(values[j], q);
        }
        Ok(g.mul(h, delta))
    }

    /// [`BSpline::piece_integral_plain`] in [`Ext`] arithmetic (the same operations).
    fn piece_integral_ext(&self, s: usize, a: T, delta: Ext<T>) -> InterpolateResult<Ext<T>> {
        let k = self.k;
        let n = self.c.len();
        let len = self.t.len();
        let idx = s.saturating_sub(k).min(n - k - 1);
        let mut w: Vec<Ext<T>> = (0..=k).map(|m| Ext::from_float(self.c[idx + m])).collect();
        let mut values = Vec::with_capacity(k + 1);
        for j in 0..=k {
            let kd = k - j;
            values.push(if kd == 0 {
                w[0]
            } else {
                let td = self.t.slice(s![j..len - j]);
                de_boor_window(&td, kd, idx, w[..=kd].to_vec(), a)
            });
            if kd > 0 {
                let factor = Ext::from_float(degree_as::<T>(kd)?);
                for m in 0..kd {
                    let i = idx + m;
                    let (hi, lo) = (self.t[i + k + 1], self.t[i + j + 1]);
                    w[m] = if hi > lo {
                        w[m + 1].sub(w[m]).mul(factor).div(Ext::difference(hi, lo))
                    } else {
                        Ext::zero()
                    };
                }
            }
        }
        let mut h = values[k];
        for j in (0..k).rev() {
            let q = h.mul(delta).div(Ext::from_float(degree_as::<T>(j + 2)?));
            h = values[j].add(q);
        }
        Ok(h.mul(delta))
    }

    /// [`find_interval`] on the antiderivative knots `[t[0], t[0], .., t[len-1], t[len-1]]`
    /// (degree `k + 1`), read from `t` without forming them.
    fn antiderivative_interval(&self, x: T) -> usize {
        let len = self.t.len();
        find_interval_with(len + 2, self.k + 1, x, |i| {
            self.t[i.saturating_sub(1).min(len - 1)]
        })
    }

    /// The values at `x` of the `k + 2` basis functions `N_{span-k-1} .. N_span` of degree
    /// `k + 1` on the antiderivative knots (`span` from [`BSpline::antiderivative_interval`]).
    /// The recurrence reads only `2 (k + 1)` knots around the interval, which are copied (no
    /// antiderivative knot vector is formed).
    fn antiderivative_basis_at(&self, x: T, span: usize) -> Vec<T> {
        let ka = self.k + 1;
        let len = self.t.len();
        // local[q] = anti_t[span - ka + 1 + q], anti_t[i] = t[clamp(i - 1)]
        let mut local = [T::zero(); 16];
        let mut heap;
        let local: &mut [T] = if ka <= 8 {
            &mut local[..2 * ka]
        } else {
            heap = vec![T::zero(); 2 * ka];
            &mut heap[..]
        };
        for (q, slot) in local.iter_mut().enumerate() {
            let i = (span + 1 + q) as isize - ka as isize;
            let j = (i - 1).clamp(0, len as isize - 1) as usize;
            *slot = self.t[j];
        }
        let view = ArrayView1::from(&local[..]);
        basis_values(&view, ka, ka - 1, x)
    }

    /// `integral_from^to S` by `sum_m c_m e_m (G_m(to) - G_m(from))` (the factor `1 / (k + 1)`
    /// of `e_m = (t_{m+k+1} - t_m) / (k + 1)` applied once to the sum), where `e_m G_m(x) =
    /// integral_{-inf}^x B_m` and `G_m = sum_{j > m} N_j` with `N_j` the basis of degree `k + 1`
    /// on the antiderivative knots (which sums to one).  When no `B_m` straddles both ends
    /// (`spans` from [`BSpline::spread`]), each difference is a sum of non-negative terms: `1`
    /// for a support between the ends, `sum_{j <= m} N_j(from)` for one that straddles `from`,
    /// `sum_{j > m} N_j(to)` for one that straddles `to`; so the result is accurate to a few `u`
    /// of `integral_from^to sum_m |c_m| B_m`, without cancellation.
    fn spread_integral_plain(
        &self,
        g: &mut PlainGuard,
        from: T,
        to: T,
        spans: (usize, usize),
    ) -> InterpolateResult<T> {
        let k = self.k;
        let ka = k + 1;
        let n = self.c.len();
        let (lo_a, hi_a) = (spans.0 - ka, spans.0);
        let (lo_b, hi_b) = (spans.1 - ka, spans.1);
        let na = self.antiderivative_basis_at(from, spans.0);
        let nb = self.antiderivative_basis_at(to, spans.1);
        let mut total = T::zero();
        let mut partial = T::zero();
        for m in lo_a..hi_b.min(n) {
            let width = g.sub(self.t[m + k + 1], self.t[m]);
            let term = g.mul(self.c[m], width);
            let term = if m < hi_a {
                partial = g.add(partial, na[m - lo_a]);
                g.mul(term, partial)
            } else if m < lo_b {
                term
            } else {
                let mut tail = T::zero();
                for j in (m + 1)..=hi_b {
                    tail = g.add(tail, nb[j - lo_b]);
                }
                g.mul(term, tail)
            };
            total = g.add(total, term);
        }
        Ok(g.div(total, degree_as::<T>(ka)?))
    }

    /// [`BSpline::spread_integral_plain`] in [`Ext`] arithmetic (the same operations).
    fn spread_integral_ext(
        &self,
        from: T,
        to: T,
        spans: (usize, usize),
    ) -> InterpolateResult<Ext<T>> {
        let k = self.k;
        let ka = k + 1;
        let n = self.c.len();
        let (lo_a, hi_a) = (spans.0 - ka, spans.0);
        let (lo_b, hi_b) = (spans.1 - ka, spans.1);
        let na = self.antiderivative_basis_at(from, spans.0);
        let nb = self.antiderivative_basis_at(to, spans.1);
        let mut total = Ext::zero();
        let mut partial = Ext::zero();
        for m in lo_a..hi_b.min(n) {
            let width = Ext::difference(self.t[m + k + 1], self.t[m]);
            let term = Ext::from_float(self.c[m]).mul(width);
            let term = if m < hi_a {
                partial = partial.add(Ext::from_float(na[m - lo_a]));
                term.mul(partial)
            } else if m < lo_b {
                term
            } else {
                let mut tail = Ext::zero();
                for j in (m + 1)..=hi_b {
                    tail = tail.add(Ext::from_float(nb[j - lo_b]));
                }
                term.mul(tail)
            };
            total = total.add(term);
        }
        Ok(total.div(Ext::from_float(degree_as::<T>(ka)?)))
    }

    /// The antiderivative intervals of `from` and `to` when no basis function straddles both
    /// (the ends are at least `k + 1` knot intervals apart), `None` otherwise.
    fn spread(&self, from: T, to: T) -> Option<(usize, usize)> {
        let ka = self.k + 1;
        let span_a = self.antiderivative_interval(from);
        let span_b = self.antiderivative_interval(to);
        (span_b >= ka && span_a <= span_b - ka).then_some((span_a, span_b))
    }

    /// `integral_from^to S` (`from <= to`) for the polynomial pieces continued outside the base
    /// interval (`Extrapolate` semantics), accurate however short `to - from` is:
    ///
    /// * ends at least `k + 1` knot intervals apart: [`BSpline::spread_integral_plain`] (no
    ///   cancellation);
    /// * otherwise piece by piece (at most `k + 1` knot intervals): each partial or whole knot
    ///   interval by the Taylor expansion of its piece at its left end
    ///   ([`BSpline::piece_integral_plain`]).
    ///
    /// `Some` with the bits of the extended computation of [`BSpline::integral_between`] when
    /// the guard holds, `None` otherwise.
    pub(crate) fn integral_between_plain(&self, from: T, to: T) -> InterpolateResult<Option<T>> {
        let mut g = PlainGuard::new();
        let v = match self.outside_split(from, to) {
            None => self.inside_integral_plain(&mut g, from, to)?,
            Some(split) => {
                let mut total = T::zero();
                if let Some((s, p, q)) = split.left {
                    // integral_from^t_min = -integral_t_min^from of the continued first piece
                    let d = g.sub(q, p);
                    let v = self.piece_integral_plain(&mut g, s, p, d)?;
                    total = g.sub(total, v);
                }
                if split.inner_hi > split.inner_lo {
                    let v = self.inside_integral_plain(&mut g, split.inner_lo, split.inner_hi)?;
                    total = g.add(total, v);
                }
                if let Some((s, p, q)) = split.right {
                    let d = g.sub(q, p);
                    let v = self.piece_integral_plain(&mut g, s, p, d)?;
                    total = g.add(total, v);
                }
                total
            }
        };
        Ok(g.ok.then_some(PlainGuard::out(v)))
    }

    /// The split of `[from, to]` (`from <= to`) at the ends of the base interval when it reaches
    /// from outside into (or across) it: outside the base interval the antiderivative basis of
    /// [`BSpline::spread_integral_plain`] has both signs and grows like `(distance / end
    /// interval)^(k + 1)`, so the parts outside are integrated from the Taylor expansion of the
    /// continued end piece at the end knot (`left` / `right`: piece, expansion point (the end
    /// knot), outer end), the part inside by the inside formulas.  `None` when `[from, to]` lies inside or
    /// on one side outside (one piece: the Taylor expansion at `from`).
    fn outside_split(&self, from: T, to: T) -> Option<OutsideSplit<T>> {
        let k = self.k;
        let n = self.c.len();
        let (t_min, t_max) = (self.t[k], self.t[n]);
        let crosses_min = from < t_min && to > t_min;
        let crosses_max = from < t_max && to > t_max;
        if !crosses_min && !crosses_max {
            return None;
        }
        let left = (from < t_min).then(|| (self.interval_of(t_min), t_min, from));
        let right = (to > t_max).then(|| (self.interval_of(t_max), t_max, to));
        Some(OutsideSplit {
            left,
            right,
            inner_lo: if from < t_min { t_min } else { from },
            inner_hi: if to > t_max { t_max } else { to },
        })
    }

    /// `integral_from^to S` for `from <= to` not reaching from outside into the base interval:
    /// the spread formula when the ends are at least `k + 1` knot intervals apart, else the
    /// Taylor expansions piece by piece.
    fn inside_integral_plain(&self, g: &mut PlainGuard, from: T, to: T) -> InterpolateResult<T> {
        if let Some(spans) = self.spread(from, to) {
            return self.spread_integral_plain(g, from, to, spans);
        }
        let sf = self.interval_of(from);
        let st = self.interval_of(to);
        let mut total = T::zero();
        let mut start = from;
        for s in sf..=st {
            let end = if s == st { to } else { self.t[s + 1] };
            if end > start {
                let d = g.sub(end, start);
                let v = self.piece_integral_plain(g, s, start, d)?;
                total = g.add(total, v);
            }
            if s < st {
                start = self.t[s + 1];
            }
        }
        Ok(total)
    }

    /// [`BSpline::inside_integral_plain`] in [`Ext`] arithmetic.
    fn inside_integral_ext(&self, from: T, to: T) -> InterpolateResult<Ext<T>> {
        if let Some(spans) = self.spread(from, to) {
            return self.spread_integral_ext(from, to, spans);
        }
        let sf = self.interval_of(from);
        let st = self.interval_of(to);
        let mut total = Ext::zero();
        let mut start = from;
        for s in sf..=st {
            let end = if s == st { to } else { self.t[s + 1] };
            if end > start {
                let v = self.piece_integral_ext(s, start, Ext::difference(end, start))?;
                total = total.add(v);
            }
            if s < st {
                start = self.t[s + 1];
            }
        }
        Ok(total)
    }

    /// [`BSpline::integral_between_plain`] with the extended computation as fallback
    /// (`allow_plain = false`: the extended computation only, for the bit-identity tests).
    pub(crate) fn integral_between(
        &self,
        from: T,
        to: T,
        allow_plain: bool,
    ) -> InterpolateResult<Ext<T>> {
        if allow_plain {
            if let Some(v) = self.integral_between_plain(from, to)? {
                return Ok(Ext::from_float(v));
            }
        }
        match self.outside_split(from, to) {
            None => self.inside_integral_ext(from, to),
            Some(split) => {
                let mut total = Ext::zero();
                if let Some((s, p, q)) = split.left {
                    let v = self.piece_integral_ext(s, p, Ext::difference(q, p))?;
                    total = total.sub(v);
                }
                if split.inner_hi > split.inner_lo {
                    total = total.add(self.inside_integral_ext(split.inner_lo, split.inner_hi)?);
                }
                if let Some((s, p, q)) = split.right {
                    let v = self.piece_integral_ext(s, p, Ext::difference(q, p))?;
                    total = total.add(v);
                }
                Ok(total)
            }
        }
    }
}
