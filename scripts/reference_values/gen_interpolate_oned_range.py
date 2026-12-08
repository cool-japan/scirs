#!/usr/bin/env python3
"""Reference values for the piecewise-linear / piecewise-cubic 1-D interpolants at the edges of
the floating-point range (`Interp1d`, `PchipInterpolator`, `AkimaSpline`, `CubicSpline` with
every boundary condition, `MonotonicInterpolator`, and the `PiecewisePolynomial`s made from them).

Every method is implemented here from its mathematical definition in mpmath 1.3.0 with a working
precision of 4096 bits (sums of doubles of any two magnitudes are then exact and quotients carry
more than 1200 digits), so slopes such as 1e364 or 1e-500, which no double can hold, are ordinary
numbers.  SciPy 1.17.0 is used as a black box only: `selfcheck()` compares the mpmath
implementations with `PchipInterpolator`, `Akima1DInterpolator` (akima / makima) and `CubicSpline`
(natural, not-a-knot, clamped, second derivatives, periodic) on ordinary input (1e-12 relative),
and `spline_conditions()` asserts that every cubic spline produced here satisfies its defining
conditions (C2 at the interior knots and the end conditions).

Definitions (h_i = x_{i+1} - x_i, m_i = (y_{i+1} - y_i) / h_i, d_i the knot derivative; a piece is
the cubic Hermite polynomial through (x_i, y_i, d_i), (x_{i+1}, y_{i+1}, d_{i+1})):

* linear      y_i + t (y_{i+1} - y_i), t = (q - x_i) / h_i; outside the data the end piece.
* nearest     the nearer knot, the left one on a tie.
* catmull     `Interp1d` with `InterpolationMethod::Cubic`: the uniform Catmull-Rom segment
              0.5 (2 p1 + (p2 - p0) t + (2 p0 - 5 p1 + 4 p2 - p3) t^2 + (3 p1 - p0 - 3 p2 + p3) t^3)
              on the ordinates (p0, p1, p2, p3) = (y_{i-1}, y_i, y_{i+1}, y_{i+2}), with p0 = y_0 on
              the first and p3 = y_{n-1} on the last interval; t = (q - x_i) / h_i.
* pchip       Fritsch-Butland weighted harmonic mean, Moler's three-point end formula
              (`scipy.interpolate.PchipInterpolator`).  `pchip_linear`: outside the data the
              tangent at the end knot; `pchip_poly` / `mono_*`: the end cubic continued.
* akima / makima   `scipy.interpolate.Akima1DInterpolator` incl. its fallback where the weights are
              at most 1e-9 of the largest weight sum; two points give the chord.
* natural, not-a-knot, clamped (clamped0: zero end slopes), second, parabolic, periodic   the C2
              cubic spline with S'' = 0, S''' continuous at x_1 / x_{n-2}, S' given, S'' given,
              S''' = 0 on the end intervals, S / S' / S'' periodic.  Two points: the chord for
              not-a-knot, the constant for periodic; three points with not-a-knot: the parabola.
* hyman       knot derivatives of the natural spline, limited: 0 where the two secants do not
              share a strict sign, at most 3 min(|m_{i-1}|, |m_i|) otherwise; at an end 0 if the
              derivative opposes the end secant, 3 m if it exceeds 3 |m|.
* steffen     (sign m_{i-1} + sign m_i) min(|m_{i-1}|, |m_i|, |p_i| / 2),
              p_i = (h_i m_{i-1} + h_{i-1} m_i) / (h_{i-1} + h_i); the end secants at the ends.
* modakima    the rule documented at `MonotonicMethod::ModifiedAkima`.

Quantities: `value`, `d1`, `d2`, `d3` (at a knot the piece to its right, at the last knot the
last piece) and `integral` (from x_0 to the query).

Every reference number comes with a tolerance `tol = 16 eps B` (eps = 2^-52), where `B` is the
a-priori rounding-error scale of the formula: the sum of the absolute values of its terms (basis
polynomials taken monomial by monomial) plus the sensitivity of the knot derivatives to one
relative rounding per operation.  16 eps = 32 unit roundoffs covers the at most ~30 rounded
operations that touch a term; the Rust tests print the worst error / tol measured.  Nothing is
fitted to the output.

Four tables are written (read by `scirs2-interpolate/tests/oned_range_regression_reference.rs` and
`scirs2-interpolate/tests/oned_range_scaling_reference.rs`):

* `oned_range_regression_reference.json`: the reproducers of the verification pass of
  2026-12-08, one named case each, results as numbers or "overflow" (|result| not representable).
* `oned_range_scaling_reference.json` (linear, nearest, Catmull-Rom, PCHIP, Akima, the monotone
  methods) and `oned_range_scaling_cubic_reference.json` (the cubic spline, seven end
  conditions): base problems on dyadic data in an ordinary range.  The Rust test scales x by 2^a
  and y by 2^b over the whole exponent range; the expected result is the number stored here times
  an exact power of two.

* `oned_range_graded_reference.json`: cubic splines on graded knots (gaps that differ by up to
  120 orders of magnitude), every end condition, in double (`cases`) and in single precision
  (`single`): the data sets of the second verification pass of 2026-12-08 and data sets from a
  fixed linear congruential generator (seeds in the source).  Value, three derivatives and the
  integral at every knot and at the midpoint of every interval.  The tolerance is not the one
  above but the one that follows from the way the crate computes the knot slopes and the knot
  second derivatives (two diagonally dominant systems, elimination without interchanges), see
  the section "graded knots" below: `16 eps` (terms of the evaluation formula in absolute value
  + `|A^-1| (3 |A| |v| + |b|)` of the knot values used).

Inputs are written as the `repr` of a double (strings), results with 17 significant digits (or
"overflow": the correctly rounded double is infinite; "edge": the result is within `tol` of the
overflow threshold, where either answer is accepted), tolerances with 3 digits (rounded up; "inf"
when the tolerance itself is not a double).  No random numbers except the generated data sets of
the graded table.

    python3 scripts/reference_values/gen_interpolate_oned_range.py
"""

import json
import os
import sys

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

mp.prec = 4096
FMAX = mpf(sys.float_info.max)
# a real number rounds to a finite double iff its magnitude is below FMAX + ulp(FMAX) / 2
ROUND_LIMIT = FMAX + mpf(2) ** 970
ZERO = mpf(0)


def rp(v):
    return repr(float(v))


TOL_FACTOR = 16 * mpf(2) ** (-52)


def store(v, bound):
    """17 significant digits; "overflow" when the correctly rounded double is infinite; "edge"
    when the overflow threshold is within the tolerance of the result."""
    if abs(abs(v) - ROUND_LIMIT) <= TOL_FACTOR * bound * mpf("1.001"):
        return "edge"
    if abs(v) >= ROUND_LIMIT:
        return "overflow"
    return "%.17g" % float(v)


def store_tol(bound):
    """16 eps * bound with 3 significant digits, rounded up; "inf" when it is not a double."""
    v = TOL_FACTOR * bound * mpf("1.001")
    if v >= FMAX:
        return "inf"
    return "%.3e" % float(v)


def sign(v):
    return (v > 0) - (v < 0)


def secants(x, y):
    return [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]


def gaps(x):
    return [x[i + 1] - x[i] for i in range(len(x) - 1)]


# --------------------------------------------------------------------------- knot derivatives
# every function returns (d, kappa): the knot derivatives and their sensitivity (the sum of the
# absolute values of the terms that form them; an error of a few eps * kappa is what one
# relative rounding per operation produces)


def pchip_slopes(x, y):
    n = len(x)
    h, m = gaps(x), secants(x, y)
    if n == 2:
        return [m[0], m[0]], [abs(m[0]), abs(m[0])]
    d = [ZERO] * n
    k = [ZERO] * n
    for i in range(1, n - 1):
        if sign(m[i - 1]) * sign(m[i]) > 0:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i])
            k[i] = abs(d[i])

    def edge(h0, h1, m0, m1):
        dd = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        kk = ((2 * h0 + h1) * abs(m0) + h0 * abs(m1)) / (h0 + h1)
        if sign(dd) != sign(m0):
            return ZERO, kk
        if sign(m0) != sign(m1) and abs(dd) > 3 * abs(m0):
            return 3 * m0, kk
        return dd, kk

    d[0], k[0] = edge(h[0], h[1], m[0], m[1])
    d[n - 1], k[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3])
    return d, k


def akima_slopes(x, y, method):
    n = len(x)
    sec = secants(x, y)
    if n == 2:
        return [sec[0], sec[0]], [abs(sec[0]), abs(sec[0])]
    m = [ZERO] * (n + 3)
    ma = [ZERO] * (n + 3)
    for i, v in enumerate(sec):
        m[i + 2] = v
        ma[i + 2] = abs(v)
    m[1] = 2 * m[2] - m[3]
    ma[1] = 2 * ma[2] + ma[3]
    m[0] = 2 * m[1] - m[2]
    ma[0] = 2 * ma[1] + ma[2]
    m[n + 1] = 2 * m[n] - m[n - 1]
    ma[n + 1] = 2 * ma[n] + ma[n - 1]
    m[n + 2] = 2 * m[n + 1] - m[n]
    ma[n + 2] = 2 * ma[n + 1] + ma[n]
    scale = mpf(1) if method == "akima" else mpf(3) / 2

    def weight(j):
        w = abs(m[j + 1] - m[j])
        if method == "makima":
            w += abs(m[j + 1] + m[j]) / 2
        return w, scale * (ma[j + 1] + ma[j])

    f1, f2, e1, e2 = [], [], [], []
    for i in range(n):
        a, ea = weight(i + 2)
        b, eb = weight(i)
        f1.append(a)
        e1.append(ea)
        f2.append(b)
        e2.append(eb)
    mmax = max(a + b for a, b in zip(f1, f2))
    threshold = mpf("1e-9") * mmax
    d, k = [], []
    for i in range(n):
        f12 = f1[i] + f2[i]
        if f12 != 0 and threshold != 0:
            # the branch must not depend on rounding
            assert f12 > 2 * threshold or f12 < threshold / 2, ("akima weights at the 1e-9 threshold", i)
        if f12 > threshold:
            r = f2[i] / f12
            d.append(m[i + 1] + r * (m[i + 2] - m[i + 1]))
            dr = (e2[i] * f1[i] + e1[i] * f2[i]) / f12 ** 2
            k.append(ma[i + 1] + r * (ma[i + 2] + ma[i + 1]) + abs(m[i + 2] - m[i + 1]) * dr)
        else:
            d.append((m[i + 3] + m[i]) / 2)
            k.append((ma[i + 3] + ma[i]) / 2 + ma[i + 1] + ma[i + 2])
    return d, k


def solve_dense(a, b):
    """Gaussian elimination with partial pivoting; returns (solution, inverse)."""
    n = len(a)
    aug = [list(a[i]) + [b[i]] + [mpf(1) if i == j else ZERO for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(aug[r][c]))
        assert aug[p][c] != 0, "singular spline system"
        aug[c], aug[p] = aug[p], aug[c]
        piv = aug[c][c]
        aug[c] = [v / piv for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [vr - f * vc for vr, vc in zip(aug[r], aug[c])]
    sol = [aug[i][n] for i in range(n)]
    inv = [aug[i][n + 1:] for i in range(n)]
    return sol, inv


def cubic_slopes(x, y, bc, params=None):
    """Knot derivatives of the C2 cubic spline with end condition `bc`, and their sensitivity
    |A^-1| (|A| |s| + |b|) (the terms of the right-hand side taken in absolute value)."""
    n = len(x)
    hmax = max(gaps(x))
    # units in which the largest gap is 1 (the system is homogeneous: s scales like y / x)
    h = [g / hmax for g in gaps(x)]
    m = [v * hmax for v in secants(x, y)]
    if bc == "periodic":
        assert y[0] == y[n - 1]
        if n == 2:
            return [ZERO, ZERO], [ZERO, ZERO]
        k = n - 1
        a = [[ZERO] * k for _ in range(k)]
        b = [ZERO] * k
        ba = [ZERO] * k
        for i in range(k):
            hl, hr = h[(i - 1) % k], h[i]
            ml, mr = m[(i - 1) % k], m[i]
            a[i][(i - 1) % k] += hr
            a[i][i] += 2 * (hl + hr)
            a[i][(i + 1) % k] += hl
            b[i] = 3 * (hr * ml + hl * mr)
            ba[i] = 3 * (hr * abs(ml) + hl * abs(mr))
        s, inv = solve_dense(a, b)
        kap = sensitivity(a, inv, s, ba, cyclic=True)
        s = s + [s[0]]
        kap = kap + [kap[0]]
        return [v / hmax for v in s], [v / hmax for v in kap]
    if bc == "not-a-knot" and n == 2:
        return [m[0] / hmax, m[0] / hmax], [abs(m[0]) / hmax, abs(m[0]) / hmax]
    if bc == "not-a-knot" and n == 3:
        bc = "parabolic"  # both conditions coincide: the parabola through the three points
    a = [[ZERO] * n for _ in range(n)]
    b = [ZERO] * n
    ba = [ZERO] * n
    for i in range(1, n - 1):
        a[i][i - 1] = h[i]
        a[i][i] = 2 * (h[i - 1] + h[i])
        a[i][i + 1] = h[i - 1]
        b[i] = 3 * (h[i] * m[i - 1] + h[i - 1] * m[i])
        ba[i] = 3 * (h[i] * abs(m[i - 1]) + h[i - 1] * abs(m[i]))
    last = n - 1
    if bc == "natural" or bc == "second":
        v0, v1 = (ZERO, ZERO) if bc == "natural" else (params[0] * hmax ** 2, params[1] * hmax ** 2)
        a[0][0], a[0][1] = 2 * h[0], h[0]
        b[0] = 3 * (y[1] - y[0]) - v0 * h[0] ** 2 / 2
        ba[0] = 3 * abs(y[1] - y[0]) + abs(v0) * h[0] ** 2 / 2
        a[last][last - 1], a[last][last] = h[last - 1], 2 * h[last - 1]
        b[last] = 3 * (y[last] - y[last - 1]) + v1 * h[last - 1] ** 2 / 2
        ba[last] = 3 * abs(y[last] - y[last - 1]) + abs(v1) * h[last - 1] ** 2 / 2
    elif bc == "clamped":
        a[0][0] = mpf(1)
        b[0] = params[0] * hmax
        ba[0] = abs(b[0])
        a[last][last] = mpf(1)
        b[last] = params[1] * hmax
        ba[last] = abs(b[last])
    elif bc == "parabolic":
        a[0][0], a[0][1] = mpf(1), mpf(1)
        b[0] = 2 * m[0]
        ba[0] = 2 * abs(m[0])
        a[last][last - 1], a[last][last] = mpf(1), mpf(1)
        b[last] = 2 * m[last - 1]
        ba[last] = 2 * abs(m[last - 1])
    elif bc == "not-a-knot":
        d = h[0] + h[1]
        a[0][0], a[0][1] = h[1], d
        b[0] = ((h[0] + 2 * d) * h[1] * m[0] + h[0] ** 2 * m[1]) / d
        ba[0] = ((h[0] + 2 * d) * h[1] * abs(m[0]) + h[0] ** 2 * abs(m[1])) / d
        d = h[last - 1] + h[last - 2]
        a[last][last - 1], a[last][last] = d, h[last - 2]
        b[last] = (h[last - 1] ** 2 * m[last - 2] + (2 * d + h[last - 1]) * h[last - 2] * m[last - 1]) / d
        ba[last] = (h[last - 1] ** 2 * abs(m[last - 2]) + (2 * d + h[last - 1]) * h[last - 2] * abs(m[last - 1])) / d
    else:
        raise ValueError(bc)
    s, inv = solve_dense(a, b)
    kap = sensitivity(a, inv, s, ba)
    return [v / hmax for v in s], [v / hmax for v in kap]


def sensitivity(a, inv, s, ba, cyclic=False):
    """First-order forward error scale of Gaussian elimination with partial pivoting on the
    (cyclic) tridiagonal system `a s = b`: |A^-1| (E |s| + |b|).  The backward error E of a row
    is bounded normwise, because pivoting mixes neighbouring rows: the largest entry of the
    matrix times the unknowns within two positions of the row."""
    n = len(s)
    amax = max(abs(v) for row in a for v in row)
    t = []
    for i in range(n):
        if cyclic:
            band = {(i + k) % n for k in range(-2, 3)}
        else:
            band = {j for j in range(i - 2, i + 3) if 0 <= j < n}
        t.append(amax * sum(abs(s[j]) for j in band) + ba[i])
    return [sum(abs(inv[i][j]) * t[j] for j in range(n)) for i in range(n)]


def hyman_slopes(x, y):
    n = len(x)
    d, k = cubic_slopes(x, y, "natural")
    m = secants(x, y)
    d, k = list(d), list(k)
    for i in range(n):
        if 0 < i < n - 1:
            left, right = m[i - 1], m[i]
            k[i] += 3 * max(abs(left), abs(right))
            if sign(left) * sign(right) <= 0:
                d[i] = ZERO
            else:
                cap = 3 * min(abs(left), abs(right))
                if abs(d[i]) > cap:
                    d[i] = cap * sign(d[i])
        else:
            s = m[0] if i == 0 else m[n - 2]
            k[i] += 3 * abs(s)
            if sign(s) * sign(d[i]) < 0:
                d[i] = ZERO
            elif abs(d[i]) > 3 * abs(s):
                d[i] = 3 * s
    return d, k


def steffen_slopes(x, y):
    n = len(x)
    h, m = gaps(x), secants(x, y)
    d = [ZERO] * n
    k = [ZERO] * n
    d[0], d[n - 1] = m[0], m[n - 2]
    k[0], k[n - 1] = abs(m[0]), abs(m[n - 2])
    for i in range(1, n - 1):
        p = (h[i] * m[i - 1] + h[i - 1] * m[i]) / (h[i - 1] + h[i])
        k[i] = abs(m[i - 1]) + abs(m[i])
        if sign(m[i - 1]) * sign(m[i]) > 0:
            d[i] = (sign(m[i - 1]) + sign(m[i])) * min(abs(m[i - 1]), abs(m[i]), abs(p) / 2)
    return d, k


def modakima_slopes(x, y):
    n = len(x)
    m = secants(x, y)
    if n == 2:
        return [m[0], m[0]], [abs(m[0]), abs(m[0])]
    if n == 3:
        mid = (m[0] + m[1]) / 2 if sign(m[0]) * sign(m[1]) > 0 else ZERO
        return [m[0], mid, m[1]], [abs(m[0]), abs(m[0]) + abs(m[1]), abs(m[1])]
    d = [ZERO] * n
    k = [ZERO] * n
    for i in range(1, n - 1):
        s1 = m[i - 2] if i > 1 else 2 * m[0] - m[1]
        s1a = abs(m[i - 2]) if i > 1 else 2 * abs(m[0]) + abs(m[1])
        s2, s3 = m[i - 1], m[i]
        s4 = m[i + 1] if i < n - 2 else 2 * m[n - 2] - m[n - 3]
        s4a = abs(m[i + 1]) if i < n - 2 else 2 * abs(m[n - 2]) + abs(m[n - 3])
        w1, w2 = abs(s3 - s2), abs(s1 - s4)
        v = (s2 + s3) / 2 if w1 + w2 == 0 else s2 + (w1 / (w1 + w2)) * (s3 - s2)
        k[i] = s1a + 3 * abs(s2) + 3 * abs(s3) + s4a
        if sign(s2) * sign(s3) <= 0:
            v = ZERO
        else:
            cap = 3 * min(abs(s2), abs(s3))
            if abs(v) > cap:
                v = cap * sign(v)
        d[i] = v

    def end(s1, s2):
        kk = 3 * abs(s1) + 2 * abs(s2)
        if sign(s1) * sign(s2) <= 0:
            return ZERO, kk
        v = 2 * (s1 / (s1 + s2)) * s2
        if abs(v) > 3 * abs(s1):
            v = 3 * abs(s1) * sign(v)
        return v, kk

    d[0], k[0] = end(m[0], m[1])
    d[n - 1], k[n - 1] = end(m[n - 2], m[n - 3])
    return d, k


# --------------------------------------------------------------------------- Hermite pieces


def locate(x, q):
    n = len(x)
    if q <= x[0]:
        return 0
    for i in range(n - 1):
        if x[i] <= q < x[i + 1]:
            return i
    return n - 2


class Hermite:
    """Piecewise cubic Hermite interpolant with knot derivatives d (sensitivity kappa)."""

    def __init__(self, x, y, d, kappa):
        self.x, self.y, self.d, self.k = x, y, d, kappa

    def piece(self, i, q):
        x, y, d, k = self.x, self.y, self.d, self.k
        h = x[i + 1] - x[i]
        u = (q - x[i]) / h
        y0, y1 = y[i], y[i + 1]
        a, b = h * d[i], h * d[i + 1]
        dy = y1 - y0
        q2 = 3 * dy - 2 * a - b
        q3 = a + b - 2 * dy
        q2a = 3 * abs(dy) + 2 * abs(a) + abs(b)
        q3a = abs(a) + abs(b) + 2 * abs(dy)
        k0, k1 = h * k[i], h * k[i + 1]
        au = abs(u)
        out = {}
        out["value"] = (
            y0 + u * (a + u * (q2 + u * q3)),
            (1 + 3 * au ** 2 + 2 * au ** 3) * abs(y0) + (au + 2 * au ** 2 + au ** 3) * abs(a)
            + (3 * au ** 2 + 2 * au ** 3) * abs(y1) + (au ** 2 + au ** 3) * abs(b)
            + (au + 2 * au ** 2 + au ** 3) * k0 + (au ** 2 + au ** 3) * k1,
        )
        out["d1"] = (
            (a + u * (2 * q2 + 3 * q3 * u)) / h,
            (abs(a) + au * (2 * q2a + 3 * q3a * au) + (1 + 4 * au + 3 * au ** 2) * k0 + (2 * au + 3 * au ** 2) * k1) / h,
        )
        out["d2"] = (
            (2 * q2 + 6 * q3 * u) / h ** 2,
            (2 * q2a + 6 * q3a * au + (4 + 6 * au) * k0 + (2 + 6 * au) * k1) / h ** 2,
        )
        out["d3"] = (6 * q3 / h ** 3, (6 * q3a + 6 * k0 + 6 * k1) / h ** 3)
        # primitive from the left knot to q
        out["primitive"] = (
            h * u * (y0 + u * (a / 2 + u * (q2 / 3 + u * q3 / 4))),
            h * au * (abs(y0) + au * (abs(a) / 2 + au * (q2a / 3 + au * q3a / 4))
                      + au * (k0 / 2 + au * (2 * k0 / 3 + k1 / 3 + au * (k0 + k1) / 4))),
        )
        return out

    def quantity(self, name, q, piece_index=None):
        i = locate(self.x, q) if piece_index is None else piece_index
        if name == "integral":
            total, bound = ZERO, ZERO
            for j in range(i):
                v, b = self.piece(j, self.x[j + 1])["primitive"]
                total += v
                bound += b
            v, b = self.piece(i, q)["primitive"]
            return total + v, bound + b
        return self.piece(i, q)[name]


def linear_value(x, y, q):
    i = locate(x, q)
    t = (q - x[i]) / (x[i + 1] - x[i])
    return y[i] + t * (y[i + 1] - y[i]), abs(y[i]) + abs(t) * (abs(y[i]) + abs(y[i + 1]))


def nearest_value(x, y, q):
    i = locate(x, q)
    if abs(q - x[i]) <= abs(q - x[i + 1]):
        return y[i], abs(y[i])
    return y[i + 1], abs(y[i + 1])


def catmull_value(x, y, q):
    n = len(x)
    i = locate(x, q)
    if q == x[n - 1]:
        return y[n - 1], abs(y[n - 1])
    p0 = y[i - 1] if i > 0 else y[0]
    p1, p2 = y[i], y[i + 1]
    p3 = y[i + 2] if i < n - 2 else y[n - 1]
    t = (q - x[i]) / (x[i + 1] - x[i])
    v = (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3) / 2
    a0, a1, a2, a3 = abs(p0), abs(p1), abs(p2), abs(p3)
    b = (2 * a1 + (a2 + a0) * t + (2 * a0 + 5 * a1 + 4 * a2 + a3) * t ** 2 + (3 * a1 + a0 + 3 * a2 + a3) * t ** 3) / 2
    return v, b


HERMITE_METHODS = {
    "pchip": lambda x, y, p: pchip_slopes(x, y),
    "akima": lambda x, y, p: akima_slopes(x, y, "akima"),
    "makima": lambda x, y, p: akima_slopes(x, y, "makima"),
    "natural": lambda x, y, p: cubic_slopes(x, y, "natural"),
    "not-a-knot": lambda x, y, p: cubic_slopes(x, y, "not-a-knot"),
    "clamped": lambda x, y, p: cubic_slopes(x, y, "clamped", p),
    "clamped0": lambda x, y, p: cubic_slopes(x, y, "clamped", (ZERO, ZERO)),
    "second": lambda x, y, p: cubic_slopes(x, y, "second", p),
    "parabolic": lambda x, y, p: cubic_slopes(x, y, "parabolic"),
    "periodic": lambda x, y, p: cubic_slopes(x, y, "periodic"),
    "mono_pchip": lambda x, y, p: pchip_slopes(x, y),
    "hyman": lambda x, y, p: hyman_slopes(x, y),
    "steffen": lambda x, y, p: steffen_slopes(x, y),
    "modakima": lambda x, y, p: modakima_slopes(x, y),
}
CUBIC_SPLINES = ("natural", "not-a-knot", "clamped", "clamped0", "second", "parabolic", "periodic")


_BUILT = {}


def build(method, x, y, params):
    key = (method, tuple(x), tuple(y), tuple(params) if params is not None else None)
    if key not in _BUILT:
        d, k = HERMITE_METHODS[method](x, y, params)
        _BUILT[key] = Hermite(x, y, d, k)
    return _BUILT[key]


def spline_conditions(method, herm, params):
    """Defining conditions of the cubic spline: C2 at the interior knots plus the end conditions.
    Everything is compared relative to the sum of the absolute values of the terms involved."""
    x, n = herm.x, len(herm.x)
    rel = mpf(2) ** (-3000)

    def same(p, q, extra=ZERO):
        assert abs(p[0] - q[0]) <= rel * (p[1] + q[1] + extra), (method, float(p[0]), float(q[0]))

    for i in range(1, n - 1):
        same(herm.piece(i - 1, x[i])["d2"], herm.piece(i, x[i])["d2"])
        same(herm.piece(i - 1, x[i])["d1"], herm.piece(i, x[i])["d1"])
    first = herm.piece(0, x[0])
    last = herm.piece(n - 2, x[n - 1])
    zero = (ZERO, ZERO)
    if method == "natural":
        same(first["d2"], zero)
        same(last["d2"], zero)
    elif method == "second":
        same(first["d2"], (params[0], abs(params[0])))
        same(last["d2"], (params[1], abs(params[1])))
    elif method == "clamped":
        same(first["d1"], (params[0], abs(params[0])))
        same(last["d1"], (params[1], abs(params[1])))
    elif method == "clamped0":
        same(first["d1"], zero)
        same(last["d1"], zero)
    elif method == "parabolic":
        same(first["d3"], zero)
        same(last["d3"], zero)
    elif method == "not-a-knot" and n >= 4:
        for i in (1, n - 2):
            same(herm.piece(i - 1, x[i])["d3"], herm.piece(i, x[i])["d3"])
    elif method == "not-a-knot" and n == 3:
        same(herm.piece(0, x[1])["d3"], herm.piece(1, x[1])["d3"])
    elif method == "not-a-knot" and n == 2:
        same(first["d2"], zero)
        same(first["d3"], zero)
    elif method == "periodic":
        same(first["d1"], last["d1"])
        same(first["d2"], last["d2"])


def reference(method, x, y, params, quantity, q):
    """(value, bound) of `quantity` at `q` for `method`; q may lie outside the data range for
    the extrapolating variants."""
    if method in ("linear", "linear_extrapolate"):
        return linear_value(x, y, q)
    if method == "nearest":
        return nearest_value(x, y, q)
    if method == "catmull":
        return catmull_value(x, y, q)
    n = len(x)
    if method == "pchip_linear":
        herm = build("pchip", x, y, params)
        if q < x[0] or q > x[n - 1]:
            e = 0 if q < x[0] else n - 1
            dx = q - x[e]
            return y[e] + herm.d[e] * dx, abs(y[e]) + (abs(herm.d[e]) + herm.k[e]) * abs(dx)
        return herm.quantity(quantity, q)
    base = {"pchip_poly": "pchip"}.get(method, method)
    herm = build(base, x, y, params)
    return herm.quantity(quantity, q)


# --------------------------------------------------------------------------- self checks


def selfcheck():
    x = np.array([0.0, 0.11, 0.3, 0.42, 0.61, 0.7, 0.93, 1.0])
    y = np.cos(2.0 * x) + 0.3 * x
    yp = y.copy()
    yp[-1] = yp[0]
    xm = [mpf(float(v)) for v in x]
    q = np.linspace(0.0, 1.0, 41)
    worst = 0.0
    params = (mpf(0.7), mpf(-1.3))
    second = (mpf(2.5), mpf(-0.8))
    table = [
        ("pchip", PchipInterpolator(x, y), y, None),
        ("akima", Akima1DInterpolator(x, y, method="akima"), y, None),
        ("makima", Akima1DInterpolator(x, y, method="makima"), y, None),
        ("natural", CubicSpline(x, y, bc_type="natural"), y, None),
        ("not-a-knot", CubicSpline(x, y, bc_type="not-a-knot"), y, None),
        ("clamped", CubicSpline(x, y, bc_type=((1, 0.7), (1, -1.3))), y, params),
        ("second", CubicSpline(x, y, bc_type=((2, 2.5), (2, -0.8))), y, second),
        ("periodic", CubicSpline(x, yp, bc_type="periodic"), yp, None),
    ]
    for name, sci, yy, par in table:
        ym = [mpf(float(v)) for v in yy]
        herm = build(name, xm, ym, par)
        if name in CUBIC_SPLINES:
            spline_conditions(name, herm, par)
        for qi in q:
            qm = mpf(float(qi))
            for nu, quantity in ((0, "value"), (1, "d1"), (2, "d2")):
                want = float(sci(qi, nu)) if nu else float(sci(qi))
                got = float(herm.quantity(quantity, qm)[0])
                if nu == 2 and name in ("pchip", "akima", "makima") and qi in x:
                    continue  # the second derivative jumps at the knots
                worst = max(worst, abs(got - want) / max(1.0, abs(want)))
            a = float(sci.integrate(float(x[0]), float(qi)))
            worst = max(worst, abs(float(herm.quantity("integral", qm)[0]) - a))
    # two and three points
    for name, bc in (("natural", "natural"), ("not-a-knot", "not-a-knot")):
        for pts in (2, 3):
            xs, ys = x[:pts], y[:pts]
            herm = build(name, [mpf(float(v)) for v in xs], [mpf(float(v)) for v in ys], None)
            sci = CubicSpline(xs, ys, bc_type=bc)
            for qi in np.linspace(xs[0], xs[-1], 9):
                worst = max(worst, abs(float(herm.quantity("value", mpf(float(qi)))[0]) - float(sci(qi))))
    # parabolic runout: the spline conditions are its definition
    herm = build("parabolic", xm, [mpf(float(v)) for v in y], None)
    spline_conditions("parabolic", herm, None)
    assert worst < 1e-12, worst
    return worst


# --------------------------------------------------------------------------- tables

QUANTITIES = {
    "linear": ("value",),
    "linear_extrapolate": ("value",),
    "nearest": ("value",),
    "catmull": ("value",),
    "pchip": ("value", "d1", "d2", "integral"),
    "pchip_linear": ("value",),
    "pchip_poly": ("value",),
    "akima": ("value", "d1", "d2", "integral"),
    "makima": ("value", "d1", "d2", "integral"),
    "natural": ("value", "d1", "d2", "d3", "integral"),
    "not-a-knot": ("value", "d1", "d2", "d3", "integral"),
    "clamped": ("value", "d1", "d2", "d3", "integral"),
    "clamped0": ("value", "d1", "d2", "d3", "integral"),
    "second": ("value", "d1", "d2", "d3", "integral"),
    "parabolic": ("value", "d1", "d2", "d3", "integral"),
    "periodic": ("value", "d1", "d2", "d3", "integral"),
    "mono_pchip": ("value",),
    "hyman": ("value",),
    "steffen": ("value",),
    "modakima": ("value",),
}
EXTRAPOLATING = ("linear_extrapolate", "pchip_linear", "pchip_poly", "mono_pchip", "hyman", "steffen", "modakima")


def to_mp(values):
    return [mpf(float(v)) for v in values]


def regression_cases():
    """The reproducers of the verification pass (VERIFIER_1D.md, 2026-12-08), by finding."""
    cases = []

    def add(name, finding, method, x, y, checks, params=None):
        xm, ym = to_mp(x), to_mp(y)
        pm = to_mp(params) if params is not None else None
        if method in CUBIC_SPLINES:
            spline_conditions(method, build(method, xm, ym, pm), pm)
        rows = []
        for quantity, q in checks:
            v, b = reference(method, xm, ym, pm, quantity, mpf(float(q)))
            rows.append({"quantity": quantity, "q": rp(q), "expect": store(v, b), "tol": store_tol(b)})
        case = {"name": name, "finding": finding, "method": method, "x": [rp(v) for v in x],
                "y": [rp(v) for v in y], "checks": rows}
        if params is not None:
            case["params"] = [rp(v) for v in params]
        cases.append(case)

    def values(qs):
        return [("value", q) for q in qs]

    def inner(x, fractions=(0.25, 0.5, 0.75)):
        out = list(x)
        for i in range(len(x) - 1):
            for f in fractions:
                v = x[i] + f * (x[i + 1] - x[i])
                if x[i] < v < x[i + 1]:
                    out.append(v)
        return out

    # ---- B1: Interp1d
    add("B1 linear, t = 0.5 at |y| = 1e300", "B1", "linear", [0.0, 1e10], [1e300, 3e300], values([5e9, 1e9, 0.0, 1e10]))
    x5 = [0.0, 1e10, 2e10, 3e10, 4e10]
    y5 = [1e300, 3e300, 2e300, 5e300, 4e300]
    add("B1 linear, five points at |y| ~ 1e300", "B1", "linear", x5, y5, values(inner(x5)))
    add("B1 linear, gap and data of 1e-170", "B1", "linear", [0.0, 1e-170], [0.0, 1e-170], values([5e-171, 2.5e-171, 1e-170]))
    xs = [0.0, 1e-170, 2e-170, 3e-170, 4e-170]
    add("B1 linear, y = x on [0, 4e-170]", "B1", "linear", xs, xs, values(inner(xs)))
    add("B1 linear, |y| = 1e308 constant", "B1", "linear", [0.0, 1.0], [1e308, 1e308], values([0.5, 0.25]))
    add("B1 linear, y of both signs at 1.7e308", "B1", "linear", [0.0, 1.0], [-1.7e308, 1.7e308], values([0.0, 0.25, 0.5, 0.75, 1.0]))
    add("B1 linear, span above the largest double", "B1", "linear", [-1.7e308, 1.7e308], [0.0, 1.0], values([0.0, -1e308, 1e308, 1.0]))
    for gap in (1e-10, 1e-15, 2.2e-16, 1e-17, 1e-100, 1e-300, 5e-324):
        xg = [0.0, gap, 2.0 * gap]
        add("B1 linear, gaps of %g" % gap, "B1", "linear", xg, [0.0, 1.0, 2.0], values(inner(xg, (0.5,))))
    add("B1 catmull, five points at |y| ~ 1e300", "B1", "catmull", x5, y5, values(inner(x5)))
    add("B1 catmull, y = x on [0, 4e-170]", "B1", "catmull", xs, xs, values(inner(xs)))
    ytop = [1.5e308, -1.6e308, 1.7e308, -1.2e308, 1.1e308]
    add("B1 catmull, alternating data at the top of the range", "B1", "catmull", x5, ytop, values(inner(x5)))
    add("B1 nearest, five points at |y| ~ 1e300", "B1", "nearest", x5, y5, values(inner(x5)))
    add("B1 linear extrapolation, tiny range", "B1", "linear_extrapolate", [0.0, 1e-300], [0.0, 1e-300], values([1e10, -1.0, 1e-290, 2e-300]))
    add("B1 linear extrapolation, result leaves the range", "B1", "linear_extrapolate", [0.0, 1.0], [1e300, 3e300], values([2.0, 1e8, 1e9, -1e8, -1e9]))
    add("B1 linear extrapolation, opposite signs near the top", "B1", "linear_extrapolate", [0.0, 1.0], [-1.7e308, 1.7e308], values([1.01, 1.02, 1.1, -0.01, -0.03]))

    # ---- B2: PCHIP derivative / integral through `Differentiable` -> `PiecewisePolynomial`
    def calculus(x):
        out = []
        for quantity in ("value", "d1", "d2", "integral"):
            out += [(quantity, q) for q in inner(x)]
        return out

    add("B2 pchip, gaps 1e-110", "B2", "pchip", [0.0, 1e-110, 2e-110], [0.0, 1.0, 3.0], calculus([0.0, 1e-110, 2e-110]))
    add("B2 pchip, gaps 1e-100", "B2", "pchip", [0.0, 1e-100, 2e-100], [0.0, 1.0, 3.0], calculus([0.0, 1e-100, 2e-100]))
    add("B2 pchip, gaps 1e110", "B2", "pchip", [0.0, 1e110, 2e110], [0.0, 1.0, 3.0], calculus([0.0, 1e110, 2e110]))
    xb = [2.1968215047299282e-243, 2.636185805675914e-243, 3.514914407567885e-243]
    yb = [-3.9980903478341486e-271, -3.6791102451258634e-271, 4.486799338747185e-272]
    add("B2 pchip, x ~ 1e-243 and y ~ 1e-271", "B2", "pchip", xb, yb, calculus(xb))
    xc = [1.688849860263936e16, 2.026619832316723e16, 2.7021597764222976e16]
    add("B2 pchip, x ~ 1e16 and y ~ 1e-271", "B2", "pchip", xc, yb, calculus(xc))
    xd = [1e-303, 2e-303, 3e-303]
    add("B2 pchip, x ~ 1e-303 and y ~ 1e-271", "B2", "pchip", xd, [1e-271, 2e-271, 4e-271], calculus(xd))
    xe = [0.0, 1e16, 3e16]
    add("B2 pchip, x ~ 1e16 and y ~ 1e-271 (second)", "B2", "pchip", xe, [1e-271, 2e-271, 4e-271], calculus(xe))

    # ---- B3: knot slopes outside the floating-point range
    x2, y2 = [0.0, 1e200], [0.0, 1e-200]
    q2 = [2.5e199, 5e199, 7.5e199, 1e199]
    for method in ("natural", "not-a-knot", "parabolic", "pchip", "akima", "makima", "mono_pchip", "hyman", "steffen", "modakima", "linear"):
        if method == "parabolic":
            continue  # needs three points
        add("B3 two points, slope 1e-400: %s" % method, "B3", method, x2, y2, values(q2))
    add("B3 two points, slope 1e-400: clamped to zero end slopes", "B3", "clamped", x2, y2, values(q2), params=[0.0, 0.0])
    x3 = [5.172161658661781e88, 5.0528040819234323e89]
    y3 = [5.431107799226926e-272, 2.272572738734053e-271]
    q3 = [1.6511131448804917e89, 2.785010123894805e89]
    for method in ("natural", "not-a-knot", "pchip", "akima", "makima", "steffen", "hyman", "modakima", "mono_pchip"):
        checks = values(q3)
        if method in ("natural", "not-a-knot", "akima", "makima", "pchip"):
            checks = checks + [("d1", q) for q in q3] + [("integral", q) for q in q3]
        add("B3 normal inputs, slope 4e-361: %s" % method, "B3", method, x3, y3, checks)
    x3p = [5.172161658661781e88, 2.5e89, 5.0528040819234323e89]
    y3p = [5.431107799226926e-272, 2.272572738734053e-271, 5.431107799226926e-272]
    add("B3 normal inputs, slopes 1e-360: periodic", "B3", "periodic", x3p, y3p, values(inner(x3p)) + [("d1", q) for q in inner(x3p)])
    add("B3 three points, slopes 1e-360: parabolic", "B3", "parabolic", x3p, [5.431107799226926e-272, 2.272572738734053e-271, 9.1e-271], values(inner(x3p)))
    xt = [3.828059683264922e16, 2.2743178118221005e17, 3.141260740090921e17, 3.276368728912036e17, 4.255901647865119e17, 8.80453727150932e17]
    yt = [-4.368490230593874e307, -3.9507036671089126e307, -2.9728652708542615e307, 1.4534960681051357e307, 2.102579551045932e307, 3.9371780139604003e307]
    add("B3 pchip at the top of the range", "B3", "pchip", xt, yt, values([2.7077892759565107e17] + inner(xt)) + [("d1", q) for q in inner(xt)] + [("integral", q) for q in xt])
    add("B3 mono_pchip at the top of the range", "B3", "mono_pchip", xt, yt, values([2.7077892759565107e17] + inner(xt)))
    xm8 = [0.0283203125, 0.029296875, 0.517578125, 0.5185546875, 1.0068359375, 1.5927734375, 2.0810546875, 2.0830078125]
    ym8 = [-3.2337920485856707e304, 9.062085230204257e303, -2.7400902722441012e303, -4.367556980081659e304, 1.547711517865751e304, -3.269573529857872e304, -1.0882080269734603e304, -3.167327123086396e304]
    for method in ("makima", "akima"):
        add("B3 %s at the top of the range" % method, "B3", method, xm8, ym8,
            values([0.02880859375] + inner(xm8)) + [("d1", q) for q in [0.0283203125] + inner(xm8)]
            + [("d2", q) for q in inner(xm8)] + [("integral", q) for q in xm8])

    # ---- cubic-spline constructors
    xp = [3.554421984533744e-303, 3.645561009778199e-303, 5.832897615645118e-302, 5.842011518169563e-302]
    yp = [2.6360302548880068e60, -1.7286089952304967e59, -3.7000173889825395e60, 2.6360302548880068e60]
    add("constructor: periodic, slopes ~ 1e364", "cubic constructors", "periodic", xp, yp,
        values(inner(xp)) + [("d1", q) for q in inner(xp, (0.5,))] + [("integral", q) for q in xp])
    yq = [1.8430912401350266e307, -1.208629563647894e306, -2.587022521966737e307, -3.3150826183088044e307]
    for method in ("natural", "not-a-knot", "parabolic"):
        add("constructor: %s, gaps 1e-303 and |y| ~ 1e307" % method, "cubic constructors", method, xp, yq,
            values(inner(xp)) + [("d1", q) for q in inner(xp, (0.5,))])
    xn = [0.0, 1.0]
    yn = [2.601041069074555e307, -4.262866269640488e307]
    for method in ("natural", "not-a-knot"):
        add("constructor: %s, two points at |y| ~ 4e307" % method, "cubic constructors", method, xn, yn,
            values([0.0, 0.125, 0.5, 0.875, 1.0]) + [("d1", 0.5), ("d2", 0.5), ("integral", 1.0), ("integral", 0.5)])
    add("constructor: clamped, two points at |y| ~ 4e307", "cubic constructors", "clamped", xn, yn,
        values([0.0, 0.125, 0.5, 0.875, 1.0]) + [("d1", 0.5), ("d1", 0.0), ("integral", 1.0)], params=[-6e307, -7e307])
    xa = [0.0, 1.0, 16.0, 16.25]
    for method in ("natural", "not-a-knot", "parabolic", "akima", "makima", "pchip", "hyman", "steffen", "modakima"):
        checks = values(inner(xa))
        if method in ("natural", "not-a-knot", "parabolic", "akima", "makima"):
            checks += [("d1", q) for q in inner(xa)] + [("integral", q) for q in xa]
        add("at a data point with |y| ~ 1e307: %s" % method, "overflow for representable results", method, xa, yq, checks)
    xa60 = [v * 2.0 ** 60 for v in xa]
    for method in ("natural", "not-a-knot", "akima", "makima"):
        add("x * 2^60, |y| ~ 1e307: %s" % method, "overflow for representable results", method, xa60, yq,
            values(inner(xa60)) + [("d1", q) for q in inner(xa60)] + [("d2", q) for q in inner(xa60)] + [("integral", q) for q in xa60])
    add("pchip, four points at |y| ~ 4e307", "overflow for representable results", "pchip", [0.0, 1.0, 2.0, 3.0],
        [-2.369276971865987e307, -2.369276971865987e307, 4.2766715865354757e307, -3.0893264698607297e307],
        values(inner([0.0, 1.0, 2.0, 3.0])) + [("d1", q) for q in inner([0.0, 1.0, 2.0, 3.0])] + [("integral", q) for q in [0.0, 1.0, 2.0, 3.0]])
    x6 = [2.3643898043695104e16, 2.589569785738035e16, 3.2651097298436096e16, 4.053239664633446e16, 4.616189618054758e16, 4.841369599423283e16]
    y6 = [-3.1116513516914556e307, -3.1116513516914556e307, 1.4909495799607245e307, -1.5180941075065742e307, 3.1320764487616403e307, 1.5372687540321724e307]
    for method in ("natural", "not-a-knot", "akima", "makima", "pchip"):
        add("derivative with |y| ~ 3e307, gaps ~ 1e16: %s" % method, "overflow for representable results", method, x6, y6,
            values(inner(x6, (0.5,))) + [("d1", q) for q in inner(x6, (0.5,))] + [("d2", q) for q in inner(x6, (0.5,))] + [("integral", q) for q in x6])
    x12 = [4.022342378982779e154, 1.7161994150326524e156, 3.727370604524042e156, 5.068151397518302e156, 5.074855301483273e156, 5.078207253465759e156, 5.081559205448244e156, 6.422339998442504e156, 6.42569195042499e156, 6.429043902407475e156, 6.432395854389961e156, 6.4357478063724466e156]
    y12 = [9.050748214994942e150, 2.102569448854478e150, 7.018986266758732e150, 6.063887297789554e150, 6.219209896910526e150, -3.418882820832169e150, -1.1271753682099859e151, -9.466983436202775e149, 3.5530462082790994e150, -1.2719221075921976e150, 1.2908221098403757e151, -4.3561659708246935e150]
    for method in ("natural", "akima", "pchip"):
        add("integral whose partial sums leave the range: %s" % method, "integral partial sums", method, x12, y12,
            [("integral", q) for q in x12] + values(inner(x12, (0.5,))))

    # ---- extrapolation of the piecewise cubics
    xe4 = [0.0, 1.0, 2.0, 3.0]
    ye4 = [1e300, 3e300, 4e300, 9e300]
    far = [-1e-3, -1.0, -1e2, -1e7, -1e8, 3.5, 5.0, 1e3, 1e7, 1e9]
    add("pchip, linear continuation up to the edge of the range", "extrapolation", "pchip_linear", xe4, ye4, values(far))
    add("pchip, cubic continuation up to the edge of the range", "extrapolation", "pchip_poly", xe4, ye4, values(far))
    for method in ("mono_pchip", "hyman", "steffen", "modakima"):
        add("%s, cubic continuation up to the edge of the range" % method, "extrapolation", method, xe4, ye4, values(far))
    xe3 = [0.0, 1e-200, 3e-200]
    ye3 = [1e-250, 2e-250, 2.5e-250]
    add("pchip, linear continuation with slopes ~ 1e-50 on gaps 1e-200", "extrapolation", "pchip_linear", xe3, ye3, values([-1e-200, -1.0, 1e10, 1e250, 1e300, 4e-200]))
    add("pchip, cubic continuation with gaps 1e-200", "extrapolation", "pchip_poly", xe3, ye3, values([-1e-200, -1e-198, 4e-200, 1e-190, 1e-120, 1e-100]))
    return cases


def dy(k, scale):
    """Dyadic number k / 2^scale."""
    return float(k) / float(2 ** scale)


def scaling_problems():
    """Base problems: abscissae on the grid 2^-10, ordinates on the grid 2^-20 (so that every
    power-of-two scaling is exact until the subnormal range is reached)."""
    p = []

    def add(name, x, y, clamp=(0.75, -1.25), second=(1.5, -0.5)):
        assert all(a < b for a, b in zip(x, x[1:])), name
        assert all(float(v * 1024).is_integer() for v in x), name
        assert all(float(v * 2 ** 20).is_integer() and abs(v) < 8 for v in y), name
        p.append({"name": name, "x": x, "y": y, "clamp": clamp, "second": second})

    add("two points, increasing", [0.25, 1.5], [0.4375, 1.921875])
    add("two points, decreasing, from x = 0", [0.0, 2.0], [2.5, -0.75])
    add("three points, monotone", [0.0, 0.5, 2.0], [-1.0, 0.25, 0.375])
    add("three points, peak", [0.125, 1.0, 1.25], [0.5, 2.75, -1.5])
    add("three points, flat start", [-1.0, 0.0, 3.0], [1.5, 1.5, -0.25])
    add("four points, uniform, oscillating", [0.0, 1.0, 2.0, 3.0], [0.0, 1.5, -0.5, 2.25])
    add("five points, monotone, non-uniform", [0.0, 0.125, 1.125, 1.25, 4.0], [-2.0, -1.75, 0.5, 0.515625, 3.0])
    add("six points, flat segments with zeros", [0.5, 0.75, 1.75, 2.0, 3.5, 3.625], [0.0, 0.0, 0.0, 1.0, 1.0, 2.0])
    add("six points, oscillating", [-2.0, -1.5, -0.25, 0.0, 1.75, 2.0], [1.0, -2.25, 3.0, -0.5, 0.125, -3.5])
    add("eight points, gap ratios 2^11", [0.0, dy(1, 10), 2.0, 2.0 + dy(2, 10), 3.0, 3.0 + dy(1, 10), 6.0, 6.0 + dy(4, 10)],
        [0.5, 0.75, -1.0, -1.25, 2.0, 2.125, 3.5, 1.0])
    add("eight points, clustered at 2^-10", [dy(k, 10) for k in (64, 65, 67, 68, 71, 72, 74, 75)],
        [0.25, 0.3125, 0.5, 0.4375, 1.0, 1.5, 1.25, 2.0])
    add("seven points, Runge-like bump", [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        [dy(4645, 20), dy(10382, 20), dy(40330, 20), 1.0, dy(40330, 20), dy(10382, 20), dy(4645, 20)])
    add("eight points, step", [0.0, 1.0, 1.5, 2.5, 3.0, 4.0, 4.25, 5.0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    add("six points, two straight lines meeting at a kink", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.5, 1.0, 1.5, 0.5, -0.5])
    add("twelve points, mixed", [0.0, 0.5, 0.625, 1.5, 2.0, 2.0625, 3.0, 3.5, 5.0, 5.125, 6.0, 7.5],
        [1.0, 1.25, -0.5, -0.625, 2.0, 2.0, 0.75, -3.0, -3.5, 1.5, 1.5078125, 0.25])
    add("five points, data from 2^-20 to 3.5", [1.0, 1.5, 2.5, 2.75, 4.0], [dy(1, 20), -3.0, dy(4, 20), 3.5, -dy(2, 20)])
    add("nine points, convex monotone", [0.0, 0.25, 0.5, 1.0, 1.25, 2.0, 2.5, 2.75, 3.0],
        [0.0, 0.03125, 0.125, 0.5, 0.78125, 2.0, 3.125, 3.78125, 4.5])
    add("four points, negative abscissae, decreasing", [-7.5, -4.0, -3.875, -1.0], [3.0, 1.0, 0.984375, -2.5])
    # ordinates up to 7.75: at y * 2^1021 the differences y_{i+1} - y_i exceed the largest double
    add("two points, ordinates -7.5 and 7.75", [0.5, 1.0], [-7.5, 7.75])
    add("five points, alternating ordinates up to 7.75", [0.0, 1.0, 1.5, 3.5, 4.0], [7.5, -7.25, 6.5, -7.75, 7.0])
    return p


def scaling_queries(x):
    """All knots, one interior dyadic point per interval (all three for two / three points),
    and for the extrapolating variants two points outside."""
    n = len(x)
    q = list(x)
    fr = (0.5, 0.25, 0.75)
    for i in range(n - 1):
        fs = fr if n <= 3 else (fr[i % 3],)
        for f in fs:
            q.append(x[i] + f * (x[i + 1] - x[i]))
    span = x[n - 1] - x[0]
    outside = [x[0] - span / 4, x[n - 1] + span / 8, x[n - 1] + 3 * span]
    return q, outside


def scaling_table(cubic):
    """Base problems with the reference numbers of the cubic-spline methods (`cubic`) or of all
    the other methods."""
    problems = []
    for prob in scaling_problems():
        x, y = prob["x"], prob["y"]
        n = len(x)
        xm = to_mp(x)
        inside, outside = scaling_queries(x)
        methods = []
        for method, quantities in QUANTITIES.items():
            if (method in CUBIC_SPLINES) != cubic:
                continue
            if method == "catmull" and n < 4:
                continue
            if method == "parabolic" and n < 3:
                continue
            yy = list(y)
            params = None
            if method == "periodic":
                yy[n - 1] = yy[0]
            if method == "clamped":
                params = list(prob["clamp"])
            if method == "second":
                params = list(prob["second"])
            ym = to_mp(yy)
            pm = to_mp(params) if params is not None else None
            if method in CUBIC_SPLINES:
                spline_conditions(method, build(method, xm, ym, pm), pm)
            if method in ("linear_extrapolate", "pchip_linear", "pchip_poly"):
                # inside the data these are `linear` and `pchip`
                queries = list(outside)
            else:
                queries = list(inside) + (list(outside) if method in EXTRAPOLATING else [])
            entry = {"method": method, "query": [rp(v) for v in queries]}
            if method == "periodic":
                entry["y"] = [rp(v) for v in yy]
            if params is not None:
                entry["params"] = [rp(v) for v in params]
            for quantity in quantities:
                vals, bounds = [], []
                for qv in queries:
                    if quantity == "d3" and qv == x[n - 1]:
                        # the last knot belongs to the first piece of a periodic spline and to the
                        # last piece of every other one: not compared
                        vals.append("skip")
                        bounds.append("0")
                        continue
                    v, b = reference(method, xm, ym, pm, quantity, mpf(float(qv)))
                    vals.append(store(v, b))
                    bounds.append(store_tol(b))
                entry[quantity] = vals
                entry[quantity + "_tol"] = bounds
            methods.append(entry)
        problems.append({"name": prob["name"], "x": [rp(v) for v in x], "y": [rp(v) for v in y], "methods": methods})
    return problems


# --------------------------------------------------------------------------- graded knots
# Cubic splines on graded knots (gaps that differ by many orders of magnitude) with the
# tolerances that follow from the way the knot values are computed.
#
# The crate solves two linear systems, each for its own unknowns: the knot slopes s_i (they
# define the pieces: values, first derivatives, integrals) and the knot second derivatives
# M_i (second and third derivative).  Both are tridiagonal (cyclic for the periodic spline)
# and diagonally dominant -- the not-a-knot end unknown is eliminated by hand, four points
# with not-a-knot ends are the cubic through the points in closed form -- and are solved by
# Gaussian elimination without interchanges.  For such a system A v = b the computed solution
# solves a system whose entries are changed by a few units in the last place each (Higham,
# Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 9.13: |L||U| <= 3|A|), so
#
#     |error of v_i| <= c eps kappa_i,      kappa = |A^-1| (3 |A| |v| + |b|),
#
# with |b| the terms of the right-hand side in absolute value.  The same systems are set up
# here in 4096-bit arithmetic; kappa is the sensitivity of a knot value, and the tolerance of a
# result is 16 eps (terms of the evaluation formula in absolute value + the kappa of the knot
# values it uses, with their weights).  Nothing in it refers to the largest secant or the
# largest gap of the data set: only the couplings |A^-1|, which decay away from a knot, carry
# the influence of the neighbours.

FMAX32 = mpf(2) ** 128 - mpf(2) ** 104
# number of generated data sets and the seeds of their generator
GRADED_DOUBLE_SETS, GRADED_DOUBLE_SEED = 20, 20261208
GRADED_SINGLE_SETS, GRADED_SINGLE_SEED = 12, 20261209
GRADED_QUANTITIES = ("value", "d1", "d2", "d3", "integral")
GRADED_BCS = ("natural", "not-a-knot", "clamped", "second", "parabolic", "periodic")


def elimination_bound(a, inv, v, ba, scale=None):
    """|A^-1| (3 |A| |v| + |b|).  `scale[(i, j)]` replaces |a_ij| for an entry that is a
    difference of gaps (its rounding error is relative to their sum, not to the difference)."""
    n = len(v)
    scale = scale or {}
    t = [3 * sum(scale.get((i, j), abs(a[i][j])) * abs(v[j]) for j in range(n)) + ba[i] for i in range(n)]
    return [sum(abs(inv[i][j]) * t[j] for j in range(n)) for i in range(n)]


def graded_knot_values(h, dy, bc, params, moments):
    """(v, kappa): the knot slopes (`moments` false) or the knot second derivatives of the C2
    cubic spline with end condition `bc`, from the systems described above."""
    n = len(h) + 1
    m = [dy[i] / h[i] for i in range(n - 1)]
    am = [abs(v) for v in m]
    if bc == "periodic":
        if n == 2:
            return [ZERO, ZERO], [am[0], am[0]]
        if n == 3:
            if moments:
                e = 6 * (m[0] - m[1]) / (h[0] + h[1])
                k = 6 * (am[0] + am[1]) / (h[0] + h[1])
                return [e, -e, e], [k, k, k]
            den = 1 / h[0] + 1 / h[1]
            s = (m[0] / h[0] + m[1] / h[1]) / den
            k = (am[0] / h[0] + am[1] / h[1]) / den
            return [s] * 3, [k] * 3
        k = n - 1
        a = [[ZERO] * k for _ in range(k)]
        b = [ZERO] * k
        ba = [ZERO] * k
        for i in range(k):
            p = (i - 1) % k
            a[i][i] += 2 * (h[p] + h[i])
            if moments:
                a[i][p] += h[p]
                a[i][(i + 1) % k] += h[i]
                b[i] = 6 * (m[i] - m[p])
                ba[i] = 6 * (am[i] + am[p])
            else:
                a[i][p] += h[i]
                a[i][(i + 1) % k] += h[p]
                b[i] = 3 * (h[i] * m[p] + h[p] * m[i])
                ba[i] = 3 * (h[i] * am[p] + h[p] * am[i])
        v, inv = solve_dense(a, b)
        kap = elimination_bound(a, inv, v, ba)
        return v + [v[0]], kap + [kap[0]]
    kind = {"natural": "second", "second": "second", "clamped": "first", "parabolic": "parabolic",
            "not-a-knot": "nak"}[bc]
    v0, v1 = params if bc in ("clamped", "second") else (ZERO, ZERO)
    if kind == "nak" and n == 2:
        kind, v0, v1 = "first", m[0], m[0]
    if kind == "nak" and n == 3:
        kind = "parabolic"
    if kind == "nak" and n == 4:
        h0, h1, h2 = h
        d01, d12 = h0 + h1, h1 + h2
        span = d01 + h2
        if moments:
            dd0, dd1 = (m[1] - m[0]) / d01, (m[2] - m[1]) / d12
            da0, da1 = (am[1] + am[0]) / d01, (am[2] + am[1]) / d12
            w = [(span + h0 + d01, -(h0 + d01)), (h1 + d12, h0 - h1), (h2 - h1, d01 + h1), (-(d12 + h2), span + d12 + h2)]
            # absolute scales of the weights (a difference of gaps is rounded relative to their sum)
            wa = [(span + h0 + d01, h0 + d01), (h1 + d12, h0 + h1), (h2 + h1, d01 + h1), (d12 + h2, span + d12 + h2)]
            return ([2 * (dd0 * p + dd1 * q) / span for p, q in w],
                    [2 * (da0 * p + da1 * q) / span for p, q in wa])
        total = d01 + d12
        a0 = 1 + h0 / d01 + h0 / span
        a1 = h0 / d01 + h0 * total / (d12 * span)
        a2 = h0 * d01 / (d12 * span)
        b0 = 1 + h2 / d12 + h2 / span
        b1 = h2 / d12 + h2 * total / (d01 * span)
        b2 = h2 * d12 / (d01 * span)
        c0 = h1 * d12 / (d01 * span)
        c1 = h0 / d01 + h0 * h1 * total / (d12 * d01 * span)
        c2 = h0 * h1 / (d12 * span)
        e0 = h1 * d01 / (d12 * span)
        e1 = h2 / d12 + h2 * h1 * total / (d01 * d12 * span)
        e2 = h2 * h1 / (d01 * span)
        return ([a0 * m[0] - a1 * m[1] + a2 * m[2], c0 * m[0] + c1 * m[1] - c2 * m[2],
                 e0 * m[2] + e1 * m[1] - e2 * m[0], b0 * m[2] - b1 * m[1] + b2 * m[0]],
                [a0 * am[0] + a1 * am[1] + a2 * am[2], c0 * am[0] + c1 * am[1] + c2 * am[2],
                 e0 * am[2] + e1 * am[1] + e2 * am[0], b0 * am[2] + b1 * am[1] + b2 * am[0]])
    nak = kind == "nak"
    lo, hi = (1, n - 2) if nak else (0, n - 1)
    k = hi - lo + 1
    a = [[ZERO] * k for _ in range(k)]
    b = [ZERO] * k
    ba = [ZERO] * k
    scale = {}
    last = n - 1
    for i in range(max(lo, 1), min(hi, n - 2) + 1):
        r = i - lo
        a[r][r] = 2 * (h[i - 1] + h[i])
        if moments:
            if r > 0:
                a[r][r - 1] = h[i - 1]
            if r + 1 < k:
                a[r][r + 1] = h[i]
            b[r] = 6 * (m[i] - m[i - 1])
            ba[r] = 6 * (am[i] + am[i - 1])
        else:
            if r > 0:
                a[r][r - 1] = h[i]
            if r + 1 < k:
                a[r][r + 1] = h[i - 1]
            b[r] = 3 * (h[i] * m[i - 1] + h[i - 1] * m[i])
            ba[r] = 3 * (h[i] * am[i - 1] + h[i - 1] * am[i])
    d0, d1 = h[0] + h[1 % (n - 1)], h[last - 1] + h[(last - 2) % (n - 1)]
    g0, g1 = h[last - 1], h[(last - 2) % (n - 1)]
    if moments:
        if kind == "nak":
            a[0][0], a[0][1] = h[0] + 2 * h[1], h[1] - h[0]
            scale[(0, 1)] = h[1] + h[0]
            b[0], ba[0] = 6 * h[1] * (m[1] - m[0]) / d0, 6 * h[1] * (am[1] + am[0]) / d0
            a[k - 1][k - 1], a[k - 1][k - 2] = g0 + 2 * g1, g1 - g0
            scale[(k - 1, k - 2)] = g1 + g0
            b[k - 1] = 6 * g1 * (m[last - 1] - m[last - 2]) / d1
            ba[k - 1] = 6 * g1 * (am[last - 1] + am[last - 2]) / d1
        elif kind == "first":
            a[0][0], a[0][1] = 2 * h[0], h[0]
            b[0], ba[0] = 6 * (m[0] - v0), 6 * (am[0] + abs(v0))
            a[k - 1][k - 1], a[k - 1][k - 2] = 2 * g0, g0
            b[k - 1], ba[k - 1] = 6 * (v1 - m[last - 1]), 6 * (abs(v1) + am[last - 1])
        elif kind == "second":
            a[0][0], a[0][1] = mpf(1), ZERO
            b[0], ba[0] = v0, abs(v0)
            a[k - 1][k - 1], a[k - 1][k - 2] = mpf(1), ZERO
            b[k - 1], ba[k - 1] = v1, abs(v1)
        else:
            a[0][0], a[0][1] = mpf(1), mpf(-1)
            a[k - 1][k - 1], a[k - 1][k - 2] = mpf(1), mpf(-1)
    else:
        if kind == "nak":
            a[0][0], a[0][1] = d0, h[0]
            b[0] = (h[1] ** 2 * m[0] + h[0] * (2 * h[0] + 3 * h[1]) * m[1]) / d0
            ba[0] = (h[1] ** 2 * am[0] + h[0] * (2 * h[0] + 3 * h[1]) * am[1]) / d0
            a[k - 1][k - 1], a[k - 1][k - 2] = d1, g0
            b[k - 1] = (g1 ** 2 * m[last - 1] + g0 * (2 * g0 + 3 * g1) * m[last - 2]) / d1
            ba[k - 1] = (g1 ** 2 * am[last - 1] + g0 * (2 * g0 + 3 * g1) * am[last - 2]) / d1
        elif kind == "first":
            a[0][0], a[0][1] = mpf(1), ZERO
            b[0], ba[0] = v0, abs(v0)
            a[k - 1][k - 1], a[k - 1][k - 2] = mpf(1), ZERO
            b[k - 1], ba[k - 1] = v1, abs(v1)
        elif kind == "second":
            a[0][0], a[0][1] = 2 * h[0], h[0]
            b[0] = 3 * dy[0] - v0 * h[0] ** 2 / 2
            ba[0] = 3 * abs(dy[0]) + abs(v0) * h[0] ** 2 / 2
            a[k - 1][k - 1], a[k - 1][k - 2] = 2 * g0, g0
            b[k - 1] = 3 * dy[last - 1] + v1 * g0 ** 2 / 2
            ba[k - 1] = 3 * abs(dy[last - 1]) + abs(v1) * g0 ** 2 / 2
        else:
            a[0][0], a[0][1] = mpf(1), mpf(1)
            b[0], ba[0] = 2 * m[0], 2 * am[0]
            a[k - 1][k - 1], a[k - 1][k - 2] = mpf(1), mpf(1)
            b[k - 1], ba[k - 1] = 2 * m[last - 1], 2 * am[last - 1]
    solved, inv = solve_dense(a, b)
    bound = elimination_bound(a, inv, solved, ba, scale)
    v = [ZERO] * n
    kap = [ZERO] * n
    v[lo:hi + 1] = solved
    kap[lo:hi + 1] = bound
    if nak:
        # the end unknowns, as the crate recovers them (the form with the smaller error scale)
        def end(hh, mm, mma, vv, kk):
            """hh = (h0, h1, h2 or None), secants and knot values counted from the end."""
            h0, h1, h2 = hh
            d = h0 + h1
            dd, dda = (mm[1] - mm[0]) / d, (mma[1] + mma[0]) / d
            if moments:
                return 6 * dd - vv[1] - vv[2], 6 * dda + abs(vv[1]) + kk[1] + abs(vv[2]) + kk[2]
            exact = mm[0] - 2 * h0 * dd + h0 * (vv[2] - mm[1]) / h1
            by_slope = mma[0] + 2 * h0 * dda + h0 * (abs(vv[2]) + kk[2] + mma[1]) / h1
            if h2 is None:
                return exact, by_slope
            w = h0 + 2 * h1
            curvature = 2 * (3 * mma[2] + 2 * (abs(vv[2]) + kk[2]) + abs(vv[3]) + kk[3]) / h2
            by_curvature = mma[0] + h0 * dda * (2 * h0 + 3 * h1) / w + h0 * curvature * d / (2 * w)
            # the choice the crate makes (error scales of the two forms without their kappa)
            scale_slope = (abs(vv[2]) + mma[1]) / h1
            scale_curvature = (3 * mma[2] + 2 * abs(vv[2]) + abs(vv[3])) * (d / w) / h2
            return exact, (by_curvature if scale_curvature < scale_slope else by_slope)

        h2 = h[2] if n >= 4 else None
        v[0], kap[0] = end((h[0], h[1], h2), m, am, v, kap)
        hr = h[last - 3] if n >= 4 else None
        rev = [-t for t in reversed(m)]
        rv = [-t for t in reversed(v)] if not moments else list(reversed(v))
        e, kb = end((h[last - 1], h[last - 2], hr), rev, list(reversed(am)), rv, list(reversed(kap)))
        v[last], kap[last] = (e if moments else -e), kb
    return v, kap


class GradedSpline:
    """The spline of one data set and end condition: quantities and their error scales."""

    def __init__(self, x, y, bc, params):
        self.x, self.y, self.bc = x, y, bc
        n = len(x)
        self.h = [x[i + 1] - x[i] for i in range(n - 1)]
        dy = [y[i + 1] - y[i] for i in range(n - 1)]
        self.s, self.ks = graded_knot_values(self.h, dy, bc, params, False)
        self.mom, self.km = graded_knot_values(self.h, dy, bc, params, True)
        # the two systems describe the same spline
        for i in range(n - 1):
            h = self.h[i]
            a, b = h * self.s[i], h * self.s[i + 1]
            scale = abs(dy[i]) + abs(a) + abs(b) + abs(h * h * self.mom[i]) + mpf(10) ** (-3000)
            assert abs(2 * (3 * dy[i] - 2 * a - b) - h * h * self.mom[i]) <= mpf(10) ** (-600) * scale, (bc, i)
            assert abs(2 * (2 * b + a - 3 * dy[i]) - h * h * self.mom[i + 1]) <= mpf(10) ** (-600) * scale, (bc, i)

    def third_piece(self, i):
        """The piece whose knot second derivatives give the third derivative of piece i: at the
        ends of a not-a-knot spline the longest of the pieces that are one cubic."""
        pieces = len(self.h)
        if self.bc != "not-a-knot" or pieces < 3:
            return i
        if pieces == 3:
            group = (0, 1, 2)
        elif i <= 1:
            group = (0, 1)
        elif i + 2 >= pieces:
            group = (pieces - 2, pieces - 1)
        else:
            return i
        best = group[0]
        for j in group[1:]:
            if self.h[j] > self.h[best]:
                best = j
        return best

    def piece(self, i, dx):
        """{quantity: (value, bound)} at x_i + dx; "primitive" is the integral over [x_i, x_i + dx]."""
        h, y0, y1 = self.h[i], self.y[i], self.y[i + 1]
        u = dx / h
        au = abs(u)
        a, b = h * self.s[i], h * self.s[i + 1]
        ka, kb = h * self.ks[i], h * self.ks[i + 1]
        d = y1 - y0
        q2, q3 = 3 * d - 2 * a - b, a + b - 2 * d
        # Hermite form: the coefficients from the ordinates and the scaled slopes
        q2a = 3 * abs(d) + 2 * (abs(a) + ka) + abs(b) + kb
        q3a = abs(a) + ka + abs(b) + kb + 2 * abs(d)
        # the same coefficients from the knot second derivatives
        m0, m1 = self.mom[i], self.mom[i + 1]
        p2a = h * h * (abs(m0) + self.km[i]) / 2
        j = self.third_piece(i)
        jump = abs(self.mom[j + 1]) + abs(self.mom[j]) + self.km[j + 1] + self.km[j]
        p3a = h ** 3 * jump / (6 * self.h[j])
        c2, c3 = max(q2a, p2a), max(q3a, p3a)
        lead = abs(a) + ka
        out = {}
        out["value"] = (y0 + u * (a + u * (q2 + u * q3)), abs(y0) + au * (lead + au * (c2 + au * c3)))
        out["d1"] = ((a + u * (2 * q2 + 3 * u * q3)) / h, (lead + au * (2 * c2 + 3 * au * c3)) / h)
        out["d2"] = (m0 + u * (m1 - m0),
                     abs(m0) + self.km[i] + au * (abs(m0) + self.km[i] + abs(m1) + self.km[i + 1]))
        out["d3"] = ((self.mom[j + 1] - self.mom[j]) / self.h[j], jump / self.h[j])
        out["primitive"] = (dx * (y0 + u * (a / 2 + u * (q2 / 3 + u * q3 / 4))),
                            abs(dx) * (abs(y0) + au * (lead / 2 + au * (c2 / 3 + au * c3 / 4))))
        return out

    def quantity(self, name, i, dx):
        if name == "integral":
            total, bound = ZERO, ZERO
            for k in range(i):
                v, b = self.piece(k, self.h[k])["primitive"]
                total += v
                bound += b
            v, b = self.piece(i, dx)["primitive"]
            return total + v, bound + b
        return self.piece(i, dx)[name]


class Lcg:
    """Knuth's 64-bit linear congruential generator (MMIX), top 53 bits."""

    def __init__(self, seed):
        self.s = seed & ((1 << 64) - 1)

    def next(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self.s >> 11) / float(1 << 53)

    def uniform(self, a, b):
        return a + (b - a) * self.next()

    def choice(self, seq):
        return seq[int(self.next() * len(seq)) % len(seq)]


def to_single(v):
    with np.errstate(over="ignore"):
        return float(np.float32(v))


def graded_sets(single, count, seed):
    """`count` data sets with 3 .. 9 knots whose gaps are 10^u, u uniform in [-D, D] with D
    from (3, 10, 30, 60) (single precision: (3, 8, 16)), placed around a knot at 0 so that the
    small gaps survive the rounding of the abscissae; ordinates of seven kinds."""
    import math

    rng = Lcg(seed)
    rnd = to_single if single else float
    decades = (3, 8, 16) if single else (3, 10, 30, 60)
    out = []
    while len(out) < count:
        n = 3 + int(rng.next() * 7)
        dec = rng.choice(decades)
        g = [mpf(10) ** mpf(rng.uniform(-dec, dec)) for _ in range(n - 1)]
        k = int(rng.next() * n)
        xs = [ZERO] * n
        for i in range(k + 1, n):
            xs[i] = xs[i - 1] + g[i - 1]
        for i in range(k - 1, -1, -1):
            xs[i] = xs[i + 1] - g[i]
        x = [rnd(float(v)) for v in xs]
        if any(not math.isfinite(v) for v in x) or any(x[i + 1] <= x[i] for i in range(n - 1)):
            continue
        fam = rng.choice(("unit", "unit", "smooth", "wild", "constant", "line", "bump"))
        if fam == "unit":
            y = [rng.uniform(-2, 2) for _ in range(n)]
        elif fam == "smooth":
            w = 10 ** rng.uniform(-3, 3)
            y = [math.atan(w * v) + 0.3 * math.tanh(v) for v in x]
        elif fam == "wild":
            e = 6 if single else rng.choice((6, 20, 60))
            y = [(1 if rng.next() < 0.5 else -1) * 10 ** rng.uniform(-e, e) for _ in range(n)]
        elif fam == "constant":
            y = [rng.uniform(-3, 3)] * n
        elif fam == "line":
            a, b = rng.uniform(-2, 2), rng.uniform(-2, 2)
            y = [a + b * v for v in x]
        else:
            y = [0.0] * n
            y[int(rng.next() * n)] = rng.uniform(0.5, 2)
        y = [rnd(v) for v in y]
        if any(not math.isfinite(v) for v in y):
            continue
        if rng.next() < 0.5:
            y[-1] = y[0]
        clamp = (rnd(rng.uniform(-2, 2)), rnd(rng.uniform(-2, 2)))
        second = (rnd(rng.uniform(-2, 2)), rnd(rng.uniform(-2, 2)))
        out.append(("%s data, gaps over 10^+-%d, %d knots (set %d)" % (fam, dec, n, len(out)), x, y, clamp, second))
    return out


# the data sets of the second verification pass (2026-12-08): a constructor error, lost
# digits and a wrong second derivative on graded knots
GRADED_FOUND = [
    ("not-a-knot failed: constant, gaps 3e49 / 1.9e9 / 2e57", False,
     [-3.0564567600800164e49, 4.725877879559249e-16, 1912952170.9187741, 2.0701139059718546e57],
     [1.3457085909679345e72] * 4),
    ("not-a-knot failed: gaps 1.5e3 / 1.4e-26 / 2e35", False,
     [-1520.6017320091628, -1.4704949806829012e-26, -7.780264457268134e-28, 1.990411849947123e35],
     [2.538695022544966e-19, 9.617280945903454e18, 4.2723351084047093e-26, 7.407867399262158e-12]),
    ("not-a-knot failed: constant, single precision", True,
     [-8421524.0, 4.3576036e-9, 9.572663e-8, 127193440000.0], [151814.63] * 4),
    ("not-a-knot lost 6 digits: x = -1000, 0, 0.001, 1.001", False,
     [-1000.0, 0.0, 0.001, 1.001], [5.0, -0.7, 1.9, 0.4]),
    ("not-a-knot lost 13 digits: gap ratio 3e11", False,
     [-4398581.296260155, -1.4434387889485998e-5, 3.370447391099547e-8, 16.174316058005004],
     [37264604.71467716, -0.0014070438109568472, -5.617402916627345e-9, -0.001430787629272838]),
    ("not-a-knot off by a factor 360: single precision", True,
     [-11.111693, 1.0739777e-5, 0.00021158392, 791039.06], [362.67596, 23801744.0, 8642264.0, -0.2635126]),
    ("natural 34 % off: gap ratio 1.8e15, ordinates over 32 decades", False,
     [7.029523780032378e-12, 0.08216224835437981, 144485891625961.03],
     [-6.992237538096422e-14, -4.3852578949367126e-18, 2.0336670118991255e18]),
    ("periodic second derivative 0 at the last knot: first gap 1.07e-50", False,
     [0.0, 1.0691058840368783e-50, 1.0, 2.5, 4.0], [0.3, -0.7, 1.9, 0.4, 0.3]),
    ("periodic second derivative 0 at the last knot: first gap 2.7e-51", False,
     [0.0, 2.6727647100921956e-51, 1.0, 2.5, 4.0], [0.3, -0.7, 1.9, 0.4, 0.3]),
    ("periodic second derivative 1.3 % off at the last knot: single precision, first gap 7.6e-6", True,
     [0.0, 7.6293945e-6, 1.0, 2.5, 4.0], [0.3, -0.7, 1.9, 0.4, 0.3]),
    ("periodic second derivative 5.8 % off at the last knot: single precision, first gap 1.9e-6", True,
     [0.0, 1.9073486e-6, 1.0, 2.5, 4.0], [0.3, -0.7, 1.9, 0.4, 0.3]),
    ("periodic second derivative reported as Overflow at the last knot: single precision", True,
     [0.0, 1.2e-38, 1.0, 2.0, 7.5e37, 1.5e38], [1.0, 2.0, 0.5, 3.0, -1.0, 1.0]),
]


def graded_table(single, count, seed):
    """The cases of one precision: every data set with every end condition it admits; queries
    at every knot and at the midpoint of every interval."""
    eps = mpf(2) ** (-23 if single else -52)
    fmax = FMAX32 if single else FMAX
    limit = fmax + (mpf(2) ** 103 if single else mpf(2) ** 970)
    rnd = to_single if single else float
    sets = [(name, [rnd(v) for v in x], [rnd(v) for v in y], (rnd(0.75), rnd(-1.25)), (rnd(1.5), rnd(-0.5)))
            for name, s, x, y in GRADED_FOUND if s == single]
    sets += graded_sets(single, count, seed)
    cases = []
    for name, x, y, clamp, second in sets:
        xm, ym = to_mp(x), to_mp(y)
        n = len(x)
        for bc in GRADED_BCS:
            if bc == "periodic" and y[0] != y[-1]:
                continue
            params = {"clamped": clamp, "second": second}.get(bc)
            pm = to_mp(params) if params is not None else (ZERO, ZERO)
            spline = GradedSpline(xm, ym, bc, pm)
            points = []
            for i in range(n - 1):
                points.append((i, x[i]))
                if single:
                    with np.errstate(over="ignore"):
                        lo, hi = np.float32(x[i]), np.float32(x[i + 1])
                        mid = float(lo + np.float32(0.5) * (hi - lo))
                else:
                    with np.errstate(over="ignore"):
                        mid = float(np.float64(x[i]) + 0.5 * (np.float64(x[i + 1]) - np.float64(x[i])))
                if x[i] < mid < x[i + 1]:
                    points.append((i, mid))
            points.append((n - 2, x[n - 1]))
            case = {"name": "%s: %s" % (name, bc), "method": bc, "x": [rp(v) for v in x],
                    "y": [rp(v) for v in y], "q": [rp(q) for _, q in points]}
            for quantity in GRADED_QUANTITIES:
                column = []
                for i, q in points:
                    end = i == n - 2 and q == x[n - 1]
                    if quantity == "d3" and end and bc == "periodic":
                        column.append(None)  # the last knot of a periodic spline belongs to its first piece
                        continue
                    v, bound = spline.quantity(quantity, i, mpf(q) - xm[i])
                    tol = 16 * eps * bound * mpf("1.001")
                    if abs(abs(v) - limit) <= tol:
                        # the overflow threshold lies within the tolerance: `Overflow`, or a
                        # finite number of at least this magnitude
                        floor = max(ZERO, abs(v) - tol)
                        column.append(["edge", repr(float(min(floor, fmax)))])
                        continue
                    expect = "overflow" if abs(v) >= limit else repr(float(v))
                    column.append([expect, "inf" if tol >= FMAX else "%.2e" % float(tol)])
                case[quantity] = column
            if params is not None:
                case["params"] = [rp(v) for v in params]
            cases.append(case)
    return cases


def graded_count(cases):
    return sum(1 for c in cases for k in GRADED_QUANTITIES for e in c[k] if e is not None)


def write(path, doc):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    return os.path.getsize(path)


def main():
    worst = selfcheck()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    data = os.path.join(root, "scirs2-interpolate", "tests", "data")
    meta = {
        "generator": "scripts/reference_values/gen_interpolate_oned_range.py",
        "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
        "mp_prec_bits": mp.prec, "selfcheck_worst_vs_scipy": worst,
    }
    cases = regression_cases()
    size_r = write(os.path.join(data, "oned_range_regression_reference.json"), {"meta": meta, "cases": cases})
    local = scaling_table(False)
    size_s = write(os.path.join(data, "oned_range_scaling_reference.json"), {"meta": meta, "problems": local})
    cubic = scaling_table(True)
    size_c = write(os.path.join(data, "oned_range_scaling_cubic_reference.json"), {"meta": meta, "problems": cubic})
    graded = graded_table(False, GRADED_DOUBLE_SETS, GRADED_DOUBLE_SEED)
    single = graded_table(True, GRADED_SINGLE_SETS, GRADED_SINGLE_SEED)
    size_g = write(os.path.join(data, "oned_range_graded_reference.json"),
                   {"meta": meta, "cases": graded, "single": single})
    checks = sum(len(c["checks"]) for c in cases)
    overflow = sum(1 for c in cases for r in c["checks"] if r["expect"] == "overflow")

    def count(problems):
        return sum(len(m[k]) for p in problems for m in p["methods"] for k in m if k in ("value", "d1", "d2", "d3", "integral"))

    print("wrote oned_range_regression_reference.json: %d cases, %d checks (%d overflow), %d bytes; "
          "oned_range_scaling_reference.json: %d base problems, %d reference numbers, %d bytes; "
          "oned_range_scaling_cubic_reference.json: %d reference numbers, %d bytes; "
          "mpmath-vs-SciPy selfcheck worst %.2e" % (len(cases), checks, overflow, size_r, len(local), count(local), size_s,
                                                    count(cubic), size_c, worst))
    print("wrote oned_range_graded_reference.json: %d double-precision cases (%d checks), %d single-precision cases "
          "(%d checks), %d bytes" % (len(graded), graded_count(graded), len(single), graded_count(single), size_g))


if __name__ == "__main__":
    main()
