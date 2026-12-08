#!/usr/bin/env python3
"""Reference values for B-splines at the edges of the double range
(`scirs2_interpolate::bspline`: `make_interp_bspline`, `make_lsq_bspline`, `BSpline::evaluate`,
`BSpline::derivative`, `BSpline::integrate`).

Review findings pinned here (final verification pass, 2026-12-08):
  * `BSpline::integrate(a, a)` returned `Overflow` ("antiderivative: a coefficient is not
    representable") where the answer is 0, and an integral over [a, b] failed whenever the
    antiderivative over the whole base interval overflowed;
  * the interpolating constructors returned `NumericalInstability` ("banded system is
    singular: zero pivot") for subnormal knot gaps and for |y| ~ 3e307.

Every reference number is the exact value (mpmath 1.3.0, 200 significant digits) of the
mathematically defined quantity for the double-precision inputs, rounded once to a double:

  * the not-a-knot interpolating spline of degree k (SciPy's `make_interp_spline(x, y, k)`
    with its default boundary conditions; de Boor, A Practical Guide to Splines, XIII(12)):
    knots [x_0] * (k + 1) + interior + [x_{n-1}] * (k + 1), interior = the data points
    x_{(k+1)/2} .. x_{n-1-(k+1)/2} (odd k) or the midpoints (x_i + x_{i+1}) * 0.5 computed in
    double precision (even k; exact for every case below except the named subnormal one,
    where the double rounding of the midpoint is part of the definition of the knot vector,
    as in SciPy), coefficients = exact solution of the collocation system;
  * values / derivatives: the polynomial piece of the knot interval chosen by SciPy's
    `find_interval` convention (the piece to the right of a knot, the last piece at and
    beyond the right end, the first piece to the left), evaluated exactly;
  * definite integrals: exact integral of that piecewise polynomial (the antiderivative
    B-spline of SciPy's `BSpline.antiderivative` evaluated exactly), the first / last piece
    continued outside the base interval (`extrapolate=True`).

A reference is the string "overflow" where the exact value has magnitude >= 2^1024 (1 - 2^-54)
(it does not round to a finite double); the Rust call must then return
`InterpolateError::Overflow`.  For a constructor the class is "overflow" when an exact
coefficient overflows.  "borderline" marks quantities within a relative 1e-6 of that
threshold (either outcome is accepted there).

Sections
  "interp"     base problems B1 (x = 0, 2, 6, 8, 14, 16, 22, 24, 30; y = 3, -1, 4, 1, -5, 9, 2,
               -6, 5) and B2 (x = 0, 2, 4, 10, 12, 40, 42, 44, 60; y = 8, -8, 8, ...), degree
               k = 1 .. 5, x scaled by 2^a, a in {-1074, -1000, 0, 1000, 1016}, y scaled by
               2^b, b in {-1060, 0, 1018, 1020} (inputs are small even integers times a
               power of two, so the Rust test forms them exactly with `ldexp`; a = -1074 makes
               every knot gap subnormal).  Queries (also formed exactly): the data points, the
               interval midpoints, x_0 - 2 * 2^a and x_{n-1} + 2 * 2^a.  Stored: constructor
               class, value, first derivative and derivative of order min(k, 2) per query,
               the log2 of the scales used by the tolerances (max |c| and max |d_nu| over the
               exact derivative coefficients), and a flag "normal" (every input, every exact
               coefficient of the spline and of its derivatives used, and every exact result
               is zero or a normal double with a margin of 2^8): there the Rust results must
               be the results of the unscaled problem (a = b = 0) times 2^(b - nu a), bit for bit.
  "integral"   the same base problems for k = 1 .. 5 at (a, b) in {(0, 0), (60, 1020),
               (-1000, 1020), (-1074, 0), (1000, -1000)}; intervals [x_0, x_0], [x_{n-1}, x_{n-1}],
               [x_0, x_{n-1}], [x_{n-1} - 1/2, x_{n-1}] (units 2^a), the same reversed,
               [x_4, x_4 + 1], [x_0 - 2, x_0 + 1], [x_{n-1} - 1, x_{n-1} + 2].  "iscale_log2":
               log2 of sum |c_m| (t_{m+k+1} - t_m) / (k + 1) over the coefficients whose support
               meets the knot intervals of both end points, times (1 + d / h)^(k + 1) for an
               end point at distance d outside the base interval (h = width of the end interval):
               the size of the local antiderivative sums the integral is computed from.
  "named"      the reproducers of the review (inputs exactly as reported) and a spline whose
               derivative B-spline overflows on one knot interval although the derivative
               elsewhere is ordinary (x = 0, 2^-1070, 1, 2, 3, 4).
  "degree0"    t = [0, 1, 2, 3], c = [1, 2, 3], k = 0: integrate(0, 3), (0.5, 2.5), (3, 3.6),
               (2.5, 3.6) (extrapolate: the last coefficient continues to the right).

Writes ``scirs2-interpolate/tests/data/bspline_range_edge_reference.json`` (read by
``scirs2-interpolate/tests/bspline_range_edge_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_bspline_range_edge.py
"""

import json
import math
import os

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf

mp.dps = 200
OVERFLOW = mpf(2) ** 1024 * (1 - mpf(2) ** -54)
MIN_NORMAL = mpf(2) ** -1022
MARGIN = mpf(2) ** 8

BASES = {
    "B1": ([0, 2, 6, 8, 14, 16, 22, 24, 30], [3, -1, 4, 1, -5, 9, 2, -6, 5]),
    "B2": ([0, 2, 4, 10, 12, 40, 42, 44, 60], [8, -8, 8, -8, 8, -8, 8, -8, 8]),
}
INTERP_A = (-1074, -1000, 0, 1000, 1016)
INTERP_B = (-1060, 0, 1018, 1020)
INTEGRAL_AB = ((0, 0), (60, 1020), (-1000, 1020), (-1074, 0), (1000, -1000))


def rp(v):
    return repr(float(v))


def classify(v):
    """repr of the correctly rounded double, or "overflow"."""
    if abs(v) >= OVERFLOW:
        return "overflow"
    return repr(float(v))


def borderline(v):
    return abs(abs(v) - OVERFLOW) <= mpf("1e-6") * OVERFLOW


def log2_of(v):
    if v == 0:
        return "-inf"
    return "%.6f" % float(mpmath.log(abs(v), 2))


def find_interval(t, k, x):
    """SciPy's interval convention (mirrors the crate's documented `find_interval`)."""
    n = len(t) - k - 1
    if n <= k + 1:
        return k
    span = k
    for i in range(k + 1, n):
        if t[i] <= x:
            span = i
    if k > 0 and t[span] == t[span + 1]:
        if span + 1 == n:
            while span > k and t[span] == t[span + 1]:
                span -= 1
        else:
            while span + 1 < n and t[span] == t[span + 1]:
                span += 1
    return span


def basis(t, k, span, x):
    """values of B_{span-k..span, k} (polynomial piece of interval `span`) at x, exactly"""
    t = [mpf(v) for v in t]
    x = mpf(x)
    vals = [mpf(1)]
    for j in range(1, k + 1):
        new = [mpf(0)] * (j + 1)
        # Cox-de Boor triangle (Piegl & Tiller A2.2) in exact arithmetic
        left = [None] + [x - t[span + 1 - q] for q in range(1, j + 1)]
        right = [None] + [t[span + q] - x for q in range(1, j + 1)]
        saved = mpf(0)
        for r in range(j):
            den = right[r + 1] + left[j - r]
            ratio = vals[r] / den if den != 0 else mpf(0)
            new[r] = saved + right[r + 1] * ratio
            saved = left[j - r] * ratio
        new[j] = saved
        vals = new
    return vals


def spline_eval(t, c, k, x):
    if k == 0:
        span = find_interval(t, 0, x)
        return mpf(c[span]) if span < len(c) else mpf(0)
    span = find_interval(t, k, x)
    b = basis(t, k, span, x)
    return sum(mpf(c[span - k + j]) * b[j] for j in range(k + 1))


def derivative_coeffs(t, c, k):
    """knots and coefficients of the derivative B-spline (SciPy's BSpline.derivative)"""
    t = list(t)
    c = [mpf(v) for v in c]
    if k == 0:
        n = len(c)
        return t[: n + 1], [mpf(0)] * n, 0
    out = []
    for i in range(len(c) - 1):
        dt = mpf(t[i + k + 1]) - mpf(t[i + 1])
        out.append(k * (c[i + 1] - c[i]) / dt if dt > 0 else mpf(0))
    return t[1:-1], out, k - 1


def antiderivative(t, c, k):
    t = list(t)
    c = [mpf(v) for v in c]
    acc = mpf(0)
    out = [mpf(0)]
    for i in range(len(c)):
        acc += c[i] * (mpf(t[i + k + 1]) - mpf(t[i])) / (k + 1)
        out.append(acc)
    return [t[0]] + t + [t[-1]], out, k + 1


def not_a_knot(x, k):
    n = len(x)
    if k % 2 == 1:
        cand, skip = list(x), (k + 1) // 2
    else:
        cand, skip = [(x[i] + x[i + 1]) * 0.5 for i in range(n - 1)], k // 2
    interior = cand[skip: len(cand) - skip]
    t = [x[0]] * (k + 1) + interior + [x[-1]] * (k + 1)
    assert len(t) == n + k + 1
    return t


def interp_coeffs(x, y, k):
    n = len(x)
    if k <= 1:
        t = [x[0]] + list(x) + [x[-1]] if k == 1 else list(x) + [x[-1]]
        return t, [mpf(v) for v in y]
    t = not_a_knot(x, k)
    a = mp.matrix(n, n)
    for i in range(n):
        span = find_interval(t, k, x[i])
        b = basis(t, k, span, x[i])
        for j in range(k + 1):
            a[i, span - k + j] = b[j]
    sol = mp.lu_solve(a, mp.matrix([mpf(v) for v in y]))
    return t, [sol[i] for i in range(n)]


def scaled(vals, e):
    return [math.ldexp(float(v), e) for v in vals]


def queries_base(xb):
    q = list(xb)
    q += [(xb[i] + xb[i + 1]) // 2 for i in range(len(xb) - 1)]
    q += [xb[0] - 2, xb[-1] + 2]
    return q


def is_normal_margin(v):
    v = abs(mpf(v))
    return v == 0 or (MIN_NORMAL * MARGIN <= v <= OVERFLOW / MARGIN)


def interp_case(name, a, b, k):
    xb, yb = BASES[name]
    x = scaled(xb, a)
    y = scaled(yb, b)
    qs = scaled(queries_base(xb), a)
    t, c = interp_coeffs(x, y, k)
    cmax = max(abs(v) for v in c)
    ctor = "overflow" if cmax >= OVERFLOW else "ok"
    border = borderline(cmax)
    rec = {"base": name, "a": a, "b": b, "k": k, "ctor": ctor, "c_log2": log2_of(cmax)}
    normal = all(is_normal_margin(v) for v in x + y) and all(
        is_normal_margin(x[i + 1] - x[i]) for i in range(len(x) - 1)) and all(is_normal_margin(v) for v in c)
    values, d1, d2 = [], [], []
    nu_hi = min(k, 2)
    t1, c1, k1 = derivative_coeffs(t, c, k)
    t2, c2, k2 = derivative_coeffs(t1, c1, k1) if nu_hi == 2 else (None, None, None)
    rec["d1_log2"] = log2_of(max(abs(v) for v in c1))
    rec["d2_log2"] = log2_of(max(abs(v) for v in c2)) if nu_hi == 2 else rec["d1_log2"]
    normal = normal and all(is_normal_margin(v) for v in c1)
    if nu_hi == 2:
        normal = normal and all(is_normal_margin(v) for v in c2)
    for q in qs:
        v = spline_eval(t, c, k, q)
        v1 = spline_eval(t1, c1, k1, q)
        v2 = spline_eval(t2, c2, k2, q) if nu_hi == 2 else v1
        border = border or borderline(v) or borderline(v1) or borderline(v2)
        normal = normal and is_normal_margin(v) and is_normal_margin(v1) and is_normal_margin(v2)
        values.append(classify(v))
        d1.append(classify(v1))
        d2.append(classify(v2))
    rec.update({"value": values, "d1": d1, "d2": d2, "nu_hi": nu_hi, "normal": normal,
                "borderline": border})
    return rec


def integral_ref(t, c, k, lo, hi):
    ta, ca, ka = antiderivative(t, c, k)
    return spline_eval(ta, ca, ka, hi) - spline_eval(ta, ca, ka, lo)


def integral_scale(t, c, k, lo, hi):
    n = len(c)
    s_lo = find_interval(t, k, lo)
    s_hi = find_interval(t, k, hi)
    m_lo = max(0, min(s_lo, s_hi) - k - 1)
    m_hi = min(n - 1, max(s_lo, s_hi) + 1)
    total = mpf(0)
    for m in range(m_lo, m_hi + 1):
        total += abs(mpf(c[m])) * (mpf(t[m + k + 1]) - mpf(t[m])) / (k + 1)
    tmin, tmax = mpf(t[k]), mpf(t[n])
    h_lo = mpf(t[k + 1]) - tmin
    h_hi = tmax - mpf(t[n - 1])
    for p in (lo, hi):
        p = mpf(p)
        if p < tmin:
            total *= (1 + (tmin - p) / h_lo) ** (k + 1)
        elif p > tmax:
            total *= (1 + (p - tmax) / h_hi) ** (k + 1)
    return total


def integral_case(name, a, b, k):
    xb, yb = BASES[name]
    x = scaled(xb, a)
    y = scaled(yb, b)
    t, c = interp_coeffs(x, y, k)
    cmax = max(abs(v) for v in c)
    if cmax >= OVERFLOW:
        return None
    nb = len(xb)
    pairs = [
        (xb[0], xb[0]), (xb[-1], xb[-1]), (xb[0], xb[-1]), (xb[-1] - 0.5, xb[-1]),
        (xb[-1], xb[-1] - 0.5), (xb[-1], xb[0]), (xb[4], xb[4] + 1), (xb[0] - 2, xb[0] + 1),
        (xb[-1] - 1, xb[-1] + 2),
    ]
    assert nb > 4
    rows = []
    for pa, pb in pairs:
        lo_s, hi_s = math.ldexp(pa, a), math.ldexp(pb, a)
        lo, hi = min(lo_s, hi_s), max(lo_s, hi_s)
        exact = integral_ref(t, c, k, lo, hi)
        if lo_s > hi_s:
            exact = -exact
        inside = x[0] <= lo and hi <= x[-1]
        rows.append({
            "a": rp(lo_s), "b": rp(hi_s), "want": classify(exact),
            "iscale_log2": log2_of(integral_scale(t, c, k, lo, hi)) if lo != hi else "-inf",
            "inside": inside, "borderline": borderline(exact),
        })
    return {"base": name, "a": a, "b": b, "k": k, "rows": rows}


def named_cases():
    out = []

    def add(label, x, y, k, value_q=(), deriv_q=(), integrals=()):
        t, c = interp_coeffs(x, y, k)
        cmax = max(abs(v) for v in c)
        rec = {"name": label, "x": [rp(v) for v in x], "y": [rp(v) for v in y], "k": k,
               "ctor": "overflow" if cmax >= OVERFLOW else "ok", "c_log2": log2_of(cmax),
               "values": [], "derivatives": [], "integrals": []}
        if cmax < OVERFLOW:
            t1, c1, k1 = derivative_coeffs(t, c, k)
            for q in value_q:
                rec["values"].append([rp(q), classify(spline_eval(t, c, k, q))])
            for q in deriv_q:
                v1 = spline_eval(t1, c1, k1, q)
                # local scale: the derivative coefficients that are non-zero at q
                span = find_interval(t1, k1, q) if k1 > 0 else find_interval(t1, 0, q)
                local = [abs(c1[j]) for j in range(max(0, span - k1), min(len(c1), span + 1))]
                rec["derivatives"].append([rp(q), classify(v1), log2_of(max(local))])
            for lo, hi in integrals:
                l2, h2 = min(lo, hi), max(lo, hi)
                exact = integral_ref(t, c, k, l2, h2)
                if lo > hi:
                    exact = -exact
                scale = integral_scale(t, c, k, l2, h2) if l2 != h2 else mpf(0)
                rec["integrals"].append([rp(lo), rp(hi), classify(exact), log2_of(scale)])
        out.append(rec)

    # integrate(a, a) on the verifier's sweep points (antiderivative over the base interval overflows)
    xs = [2.9273397577908224e16, 2.859785763380265e17]
    ys = [5.157985272928966e306, 2.1582883550421533e307]
    add("review: integrate(x0, x0), k=1, y ~ 2e307", xs, ys, 1, value_q=xs, deriv_q=xs,
        integrals=[(xs[0], xs[0]), (xs[1], xs[1]), (xs[1] * 0.999, xs[1]), (xs[0], xs[0] * 1.001)])
    xs = [1.688849860263936e16, 2.026619832316723e16, 2.7021597764222976e16]
    ys = [-3.797032188700687e307, -3.494093132259771e307, 4.261164713972276e306]
    add("review: integrate(x0, x0), k=2, y ~ 4e307", xs, ys, 2, value_q=xs, deriv_q=xs,
        integrals=[(xs[0], xs[0]), (xs[0], xs[0] * 1.0001), (xs[2] * 0.9999, xs[2])])
    xs = [4.391009636686234e16, 4.503599627370496e16, 7.205759403792794e17, 7.21701840286122e17]
    ys = [1.7998937891943619e304, -1.1803023082498964e303, -2.5263891816081416e304, -3.237385369442192e304]
    add("review: integrate(x0, x0), k=3, y ~ 3e304, x ~ 7e17", xs, ys, 3, value_q=xs,
        integrals=[(xs[0], xs[0]), (xs[3], xs[3]), (xs[2], xs[3])])
    # constructors with subnormal knot gaps (review: "banded system is singular: zero pivot")
    xs = [7.4e-323, 9e-323, 1.2e-322]
    ys = [-3.3794708251953125, -3.1098461151123047, 0.3792562484741211]
    add("review: subnormal gaps, k=2", xs, ys, 2, value_q=xs + [8e-323, 1e-322], deriv_q=[8e-323])
    xs = [1.93e-322, 2e-322, 3.16e-321, 3.167e-321]
    ys = [1.4257905234693e-310, -9.34979528256e-312, -2.00128572883437e-310, -2.56450319917763e-310]
    add("review: subnormal gaps and data, k=3", xs, ys, 3, value_q=xs + [1e-321], deriv_q=[1e-321])
    xs = [9.4e-323, 7.7e-322, 1.44e-321, 3.96e-321, 5.04e-321]
    ys = [-5.866549244979791e60, -2.763006705421991e60, 1.2687423308140833e60, 4.012369097626284e60,
          6.120791787704983e60]
    add("review: subnormal gaps, y ~ 6e60, k=4", xs, ys, 4, value_q=xs + [3e-321], deriv_q=[3e-321])
    xs = [1.04e-322, 1.14e-322, 1.43e-322, 1.8e-322, 2.03e-322, 2.1e-322]
    ys = [-2.7694616317749023, -2.7694616317749023, 1.3269891738891602, -1.3511486053466797,
          2.7876405715942383, 1.3682146072387695]
    add("review: subnormal gaps, k=5", xs, ys, 5, value_q=xs + [1.6e-322], deriv_q=[1.6e-322])
    # |y| ~ 3e307 (review: "zero pivot")
    xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [3e307, -3e307, 2.5e307, -2e307, 3.1e307, 1e307]
    add("review: |y| ~ 3e307, k=3", xs, ys, 3, value_q=xs + [0.5, 4.5],
        deriv_q=[0.5, 2.5], integrals=[(0.0, 0.0), (0.0, 1.0), (4.0, 5.0), (5.0, 0.0)])
    xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ys = [1.7e308, -1.7e308, 1.7e308, -1.7e308, 1.7e308, -1.7e308, 1.7e308]
    add("alternating +-1.7e308, k=3 (coefficients overflow)", xs, ys, 3)
    # derivative B-spline overflows on [0, 2^-1070]; elsewhere the derivative is ordinary
    xs = [0.0, math.ldexp(1.0, -1070), 1.0, 2.0, 3.0, 4.0]
    ys = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    add("local derivative, k=1", xs, ys, 1, value_q=[0.5, 2.5, math.ldexp(1.0, -1071)],
        deriv_q=[0.5, 2.5, 3.5, math.ldexp(1.0, -1071)],
        integrals=[(1.0, 4.0), (0.0, 4.0), (2.5, 2.5)])
    return out


def degree0():
    t = [0.0, 1.0, 2.0, 3.0]
    c = [1.0, 2.0, 3.0]

    def exact(a, b):
        # the piecewise constant function `evaluate` returns: c[i] on [t_i, t_{i+1}), c[-1] from t[-1] on
        def f_int(lo, hi):
            total = mpf(0)
            cuts = [mpf(-10)] + [mpf(v) for v in t] + [mpf(10)]
            vals = [c[0], c[0], c[1], c[2], c[2]]
            for i in range(len(cuts) - 1):
                l2 = max(mpf(lo), cuts[i])
                h2 = min(mpf(hi), cuts[i + 1])
                if h2 > l2:
                    total += (h2 - l2) * vals[i]
            return total
        return f_int(a, b)

    rows = []
    for a, b in ((0.0, 3.0), (0.5, 2.5), (3.0, 3.6), (2.5, 3.6)):
        rows.append([rp(a), rp(b), classify(exact(a, b))])
    return {"t": [rp(v) for v in t], "c": [rp(v) for v in c], "rows": rows}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "bspline_range_edge_reference.json")
    interp = []
    for name in BASES:
        for k in range(1, 6):
            for a in INTERP_A:
                for b in INTERP_B:
                    interp.append(interp_case(name, a, b, k))
    integral = []
    for name in BASES:
        for k in range(1, 6):
            for a, b in INTEGRAL_AB:
                case = integral_case(name, a, b, k)
                if case is not None:
                    integral.append(case)
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_bspline_range_edge.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "note": "exact values (mpmath, 200 digits) rounded once; 'overflow' = |v| >= 2^1024 (1 - 2^-54)",
        },
        "bases": {k: {"x": [rp(v) for v in v_[0]], "y": [rp(v) for v in v_[1]],
                      "q": [rp(v) for v in queries_base(v_[0])]} for k, v_ in BASES.items()},
        "interp": interp,
        "integral": integral,
        "named": named_cases(),
        "degree0": degree0(),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    n_over = sum(r["ctor"] == "overflow" for r in interp)
    n_q = sum(len(r["value"]) for r in interp)
    print("wrote %s: %d interpolation cases (%d constructor overflow, %d normal), %d queries, "
          "%d integral cases, %d named, %d bytes" % (
              os.path.relpath(out_path, root), len(interp), n_over, sum(r["normal"] for r in interp),
              n_q, len(integral), len(doc["named"]), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
