#!/usr/bin/env python3
"""Reference values for the SciPy-compatibility layer of scirs2-interpolate.

SciPy 1.17.0 / NumPy 2.4.2 / mpmath 1.3.0.

Four tables are written under ``scirs2-interpolate/tests/data/`` (inputs: repr of doubles as
strings; results: 17 significant digits as strings, ``nan`` / ``inf`` spelled out).

``scipy_parity_reference.json`` (tests ``scipy_parity_reference.rs`` and
``scipy_parity_registry_reference.rs``)

  "ppoly"        scipy.interpolate.PPoly(c, x, extrapolate): evaluation with derivative order
                 nu = 0..k for extrapolate = True / False / 'periodic', ``derivative(nu)`` and
                 ``antiderivative(nu)`` (coefficients and values), ``integrate(a, b)`` for the
                 three extrapolation modes, ``solve(y, discontinuity, extrapolate)`` (roots) and
                 PPoly.from_spline(BSpline).
  "compat"       facts the ``scipy_compatibility`` / ``scipy_complete_parity`` registries claim:
                 which scipy.interpolate names exist, the signatures of CubicSpline / PPoly /
                 BSpline / interp1d, behaviour of the removed ``interp2d``.

``scipy_parity_calculus_reference.json`` (test ``scipy_parity_calculus_reference.rs``)

  "calculus"     "cubic": the free functions of ``spline_calculus`` (spline_derivative,
                 spline_antiderivative, spline_integral, spline_roots, spline_solve) against
                 CubicSpline.derivative / antiderivative / integrate / solve; "ppoly":
                 ``PiecewisePolynomial`` against PPoly of degree 0..5 (including find_roots /
                 find_extrema); "extreme": the same quantities on knot spans of 1e-150 .. 1e150
                 against mpmath (80 digits).

``scipy_parity_wrappers_reference.json`` (test ``scipy_parity_wrappers_reference.rs``)

  "bspline"      scipy.interpolate.BSpline(t, c, k, extrapolate): values, derivative(nu) /
                 antiderivative(nu) as splines, integrate(a, b) for extrapolate = True / False /
                 'periodic'.
  "cubic"        scipy.interpolate.CubicSpline(x, y, bc_type, extrapolate): values and derivatives
                 0..4 inside and outside the data range for the extrapolation modes, integrate,
                 antiderivative values, solve (including the double root at a zero-slope end).

``scipy_parity_interp1d_reference.json`` (test ``scipy_parity_interp1d_reference.rs``)

  "interp1d"     scipy.interpolate.interp1d for kind = linear, nearest, nearest-up, zero, slinear,
                 quadratic, cubic, previous, next with bounds_error / fill_value variants (query
                 points: every knot, every interval midpoint, SciPy's own ``nearest`` tie points
                 and their floating-point neighbours, four points outside), and unsorted input.

Tolerance scales are emitted next to the reference numbers as plain data (``scale`` arrays); the
constants that multiply them live in the Rust test files.  Deterministic: no random numbers, no
timestamps, no arguments.  (The periodic make_interp_spline reference lives in
gen_interpolate_bspline.py.)

    python3 scripts/reference_values/gen_interpolate_scipy_parity.py
"""

import inspect
import json
import math
import os

import mpmath
import numpy as np
import scipy
import scipy.interpolate as si
from scipy.interpolate import BSpline, CubicSpline, PPoly, interp1d, make_interp_spline

A, B = -1.25, 2.75
TINY = 1e-300


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


def fl(vs):
    return [fm(v) for v in vs]


def rl(vs):
    return [rp(v) for v in vs]


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def make_x(kind, n):
    if kind == "uniform":
        x = np.linspace(A, B, n)
    elif kind == "halton":
        x = np.array(sorted(A + (B - A) * halton(i + 1, 2) for i in range(n)))
    elif kind == "geometric":
        r = 1.15
        x = np.array([A + (B - A) * (r ** i - 1.0) / (r ** (n - 1) - 1.0) for i in range(n)])
    else:
        raise ValueError(kind)
    assert np.all(np.diff(x) > 0)
    return x


def make_y(kind, x):
    if kind == "smooth":
        return np.sin(1.3 * x) + 0.2 * np.exp(0.4 * x)
    if kind == "jump":
        return np.sin(x) + 2.0 * (x > 0.5)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------
# PPoly helpers (mirror SciPy's interval search to build the rounding-error scales)
# ----------------------------------------------------------------------------------------------

def pp_map(x, xv, mode):
    """The abscissa SciPy evaluates at (None: NaN result)."""
    if np.isnan(xv):
        return None
    if mode is False and (xv < x[0] or xv > x[-1]):
        return None
    if mode == "periodic":
        return float(x[0] + (xv - x[0]) % (x[-1] - x[0]))
    return float(xv)


def pp_interval(x, xv):
    i = int(np.searchsorted(x, xv, side="right")) - 1
    return min(max(i, 0), len(x) - 2)


def pp_abs_sum(c, x, xv, nu, mode):
    """sum_j |c_j| |d^nu (dx^p)| : the size of the terms whose sum the evaluation forms."""
    xm = pp_map(x, xv, mode)
    if xm is None:
        return 1.0
    i = pp_interval(x, xm)
    dx = abs(xm - x[i])
    k = c.shape[0]
    s = 0.0
    for j in range(k):
        p = k - 1 - j
        if p < nu:
            continue
        s += abs(c[j, i]) * (math.factorial(p) / math.factorial(p - nu)) * dx ** (p - nu)
    return max(s, TINY)


def pp_anti_scale(c, x, xv, nu):
    """Size of the nu-fold antiderivative at xv, from the PPoly of |c| (no cancellation)."""
    ca = np.abs(c)
    pa = PPoly(ca, x, extrapolate=True).antiderivative(nu)
    if xv < x[0]:
        xv = x[0] + (x[0] - xv)
    return max(abs(float(pa(xv))), TINY)


def pp_int_scale(c, x, a, b, mode):
    pts = np.linspace(min(a, b), max(a, b), 61)
    smax = max(pp_abs_sum(c, x, p, 0, mode) for p in pts)
    return max(smax * abs(b - a), TINY)


def pp_coeffs(k, m, shift):
    c = np.empty((k, m))
    for j in range(k):
        for i in range(m):
            c[j, i] = math.sin(0.9 * j + 1.7 * i + 0.3 + shift) * (1.0 + 0.5 * math.cos(0.4 * i))
    return c


def pp_base_grid(x):
    pts = set(float(v) for v in x)
    for a, b in zip(x[:-1], x[1:]):
        pts.add(0.5 * (a + b))
    return np.array(sorted(pts))


def pp_outside(x):
    w = x[-1] - x[0]
    return np.array([x[0] - 0.37 * w, x[0] - 1e-3 * w, x[-1] + 1e-3 * w, x[-1] + 0.5 * w,
                     x[0] - 1.6 * w, x[-1] + 2.3 * w, x[-1] + 7.1 * w])


def pp_ranges(x):
    w = x[-1] - x[0]
    lo, hi = float(x[0]), float(x[-1])
    return [(lo, hi), (hi, lo), (lo + 0.1 * w, lo + 0.27 * w), (lo + 0.13 * w, hi - 0.21 * w),
            (lo - 0.4 * w, hi + 0.6 * w), (lo - 0.4 * w, lo + 0.3 * w), (hi - 0.2 * w, hi + 0.6 * w),
            (hi + 0.1 * w, hi + 0.7 * w), (lo - 2.6 * w, lo + 0.45 * w), (lo - 1.7 * w, hi + 2.3 * w),
            (lo + 0.5 * w, lo + 0.5 * w)]


MODES = [("true", True), ("false", False), ("periodic", "periodic")]


def ppoly_case(name, c, x):
    k, m = c.shape
    base = pp_base_grid(x)
    out = pp_outside(x)
    q = np.concatenate([base, out])
    rec = {"name": name, "k": int(k), "m": int(m), "c": [rl(r) for r in c], "x": rl(x), "q": rl(q),
           "n_base": len(base)}
    ev = {}
    for mname, mode in MODES:
        pp = PPoly(c, x, extrapolate=mode)
        per_nu = []
        nus = range(0, k + 1) if mode is True else range(0, min(k, 1) + 1)
        for nu in nus:
            vals = pp(q, nu)
            sc = [pp_abs_sum(c, x, v, nu, mode) for v in q]
            per_nu.append({"nu": nu, "value": fl(vals), "scale": fl(sc)})
        ev[mname] = per_nu
    rec["eval"] = ev
    # derivative(nu) / antiderivative(nu): coefficients and values
    ppt = PPoly(c, x, extrapolate=True)
    ders = []
    for nu in range(1, k + 2):
        d = ppt.derivative(nu)
        sc = [pp_abs_sum(c, x, v, nu, True) for v in q]
        ders.append({"nu": nu, "c": [rl(r) for r in d.c], "value": fl(d(q)), "scale": fl(sc)})
    rec["derivative"] = ders
    antis = []
    for nu in (1, 2, 3):
        a = ppt.antiderivative(nu)
        # the antiderivative of an extrapolating PPoly keeps extrapolate=True (SciPy)
        sc = [pp_anti_scale(c, x, v, nu) for v in q]
        antis.append({"nu": nu, "c": [rl(r) for r in a.c], "value": fl(a(q)), "scale": fl(sc),
                      "extrapolate": str(a.extrapolate)})
    # periodic PPoly: antiderivative is created with extrapolate=False (NaN outside)
    pper = PPoly(c, x, extrapolate="periodic").antiderivative(1)
    rec["anti_periodic"] = {"extrapolate": str(pper.extrapolate), "value": fl(pper(q))}
    rec["antiderivative"] = antis
    ints = []
    for a, b in pp_ranges(x):
        row = {"a": rp(a), "b": rp(b), "scale": {}, "value": {}}
        for mname, mode in MODES:
            pp = PPoly(c, x, extrapolate=mode)
            row["value"][mname] = fm(pp.integrate(a, b))
            row["scale"][mname] = fm(pp_int_scale(c, x, a, b, mode))
        ints.append(row)
    rec["integrate"] = ints
    # solve / roots
    sols = []
    ys = [0.0, 0.25 * float(np.max(np.abs(c[-1])))]
    for yv in ys:
        for disc in (True, False):
            for ext in (True, False):
                pp = PPoly(c, x, extrapolate=True)
                r = pp.solve(yv, discontinuity=disc, extrapolate=ext)
                sols.append({"y": rp(yv), "discontinuity": disc, "extrapolate": ext,
                             "roots": fl(np.asarray(r, dtype=float))})
    rec["solve"] = sols
    return rec


def knots_for(kind, k):
    interior = [0.6, 1.1, 1.9, 2.4]
    end = 3.5
    if kind == "clamped":
        t = [0.0] * (k + 1) + interior + [end] * (k + 1)
    elif kind == "repeat2":
        t = [0.0] * (k + 1) + [0.6, 1.1, 1.1, 2.4] + [end] * (k + 1)
    elif kind == "unclamped":
        n = 9 + k
        t = [-1.0 + 0.5 * i for i in range(n + k + 1)]
    else:
        raise ValueError(kind)
    return np.array(t, dtype=float)


def bs_coeffs(n):
    return np.array([math.sin(0.7 * i + 0.3) + 0.1 * i for i in range(n)])


def from_spline_case(kind, k):
    t = knots_for(kind, k)
    n = len(t) - k - 1
    c = bs_coeffs(n)
    b = BSpline(t, c, k)
    pp = PPoly.from_spline(b)
    lo, hi = t[k], t[n]
    pts = set(float(v) for v in t if lo <= v <= hi)
    pts |= set(float(v) for v in np.linspace(lo, hi, 21))
    pts = sorted(pts)
    w = hi - lo
    outq = [lo - 0.3 * w, lo - 1e-3 * w, hi + 1e-3 * w, hi + 0.4 * w]
    q = np.array(pts + outq)
    rec = {"name": "from_spline/%s/k%d" % (kind, k), "k": k, "t": rl(t), "c": rl(c), "q": rl(q),
           "n_base": len(pts), "m": int(pp.c.shape[1]), "kk": int(pp.c.shape[0]),
           "x": rl(pp.x), "extrapolate": str(pp.extrapolate)}
    vals = []
    for nu in range(0, k + 1):
        v = pp(q, nu)
        # BSpline reference (independent of the piece construction)
        ref = b(q, nu)
        sc = max(1.0, float(np.max(np.abs(c)))) * max(1.0, (k / max(w, 1e-3)) ** nu)
        vals.append({"nu": nu, "value": fl(v), "bspline_value": fl(ref), "scale": fm(sc)})
    rec["values"] = vals
    return rec


def ppoly_section():
    cases = []
    xs = {
        "uniform": make_x("uniform", 6),
        "halton": make_x("halton", 9),
        "geometric": make_x("geometric", 5),
    }
    shift = 0.0
    for kk in (1, 2, 4, 6):
        for xname, x in xs.items():
            if xname == "geometric" and kk not in (4,):
                continue
            m = len(x) - 1
            cases.append(ppoly_case("pp/k%d/%s" % (kk, xname), pp_coeffs(kk, m, shift), x))
            shift += 0.37
    # two pieces and one piece
    cases.append(ppoly_case("pp/k4/two", pp_coeffs(4, 2, 1.1), np.array([-0.5, 0.25, 2.0])))
    cases.append(ppoly_case("pp/k3/one", pp_coeffs(3, 1, 2.1), np.array([0.5, 1.75])))
    # a repeated breakpoint (zero-length piece)
    cases.append(ppoly_case("pp/k4/repeated-breakpoint", pp_coeffs(4, 5, 0.6),
                            np.array([-1.0, -0.2, 0.7, 0.7, 1.5, 2.5])))
    # SciPy's documentation example and a polynomial with an identically zero piece
    cases.append(ppoly_case("pp/doc-example", np.array([[1, -4, 3], [1, 0, 0]], dtype=float).T,
                            np.array([-2.0, 1.0, 2.0])))
    cz = pp_coeffs(3, 4, 0.2)
    cz[:, 2] = 0.0
    cases.append(ppoly_case("pp/zero-piece", cz, np.array([-1.0, 0.0, 0.5, 1.25, 2.0])))
    fs = []
    for k in (1, 2, 3, 5):
        for kind in ("clamped", "unclamped") + (("repeat2",) if k >= 2 else ()):
            fs.append(from_spline_case(kind, k))
    return {"cases": cases, "from_spline": fs}


# ----------------------------------------------------------------------------------------------
# spline_calculus
# ----------------------------------------------------------------------------------------------

BC_SCIPY = {
    "natural": "natural",
    "not-a-knot": "not-a-knot",
    "clamped-zero": "clamped",
    "clamped": ((1, 0.7), (1, -1.3)),
    "periodic": "periodic",
    "second-derivative": ((2, 2.5), (2, -0.8)),
}


def cs_data(xk, n, yk, bc):
    x = make_x(xk, n)
    y = make_y(yk, x)
    if bc == "periodic":
        y = y.copy()
        y[-1] = y[0]
    return x, y


def calculus_case(xk, n, yk, bc):
    x, y = cs_data(xk, n, yk, bc)
    # extrapolate=True also for the periodic boundary condition: PiecewisePolynomial has no
    # periodic mode, so at the right end point the last piece is the reference (SciPy's default
    # extrapolate='periodic' would use the first piece there for derivatives of order >= 1)
    cs = CubicSpline(x, y, bc_type=BC_SCIPY[bc], extrapolate=True)
    g = np.array(sorted(set(float(v) for v in np.concatenate(
        [x, 0.5 * (x[:-1] + x[1:]), np.linspace(x[0], x[-1], 23)]))))
    scale = float(np.max(np.abs(y)))
    rec = {"name": "calc/%s/n%d/%s/%s" % (xk, n, yk, bc), "bc": bc, "x": rl(x), "y": rl(y),
           "g": rl(g), "scale": fm(scale)}
    rec["derivative"] = [{"nu": nu, "value": fl(cs(g, nu))} for nu in range(0, 5)]
    anti = cs.antiderivative(1)
    rec["antiderivative"] = fl(anti(g))
    rec["integrals"] = [[rp(a), rp(b), fm(cs.integrate(a, b))] for a, b in
                        [(x[0], x[-1]), (x[-1], x[0]), (g[1], g[-2]), (g[2], g[2]), (g[3], g[4])]]
    ysel = [0.0, float(np.median(y))]
    sol = []
    for yv in ysel:
        r = cs.solve(yv, extrapolate=False)
        sol.append({"y": rp(yv), "roots": fl(np.asarray(r, dtype=float))})
    rec["solve"] = sol
    return rec


def pp_calculus_case(k, name):
    x = make_x("halton", 7)
    c = pp_coeffs(k + 1, len(x) - 1, 0.5 + 0.2 * k)
    # continuity is not required for PiecewisePolynomial; keep the raw random-like pieces
    pp = PPoly(c, x, extrapolate=False)
    g = pp_base_grid(x)
    rec = {"name": name, "k": k + 1, "c": [rl(r) for r in c], "x": rl(x), "g": rl(g)}
    rec["eval"] = [{"nu": nu, "value": fl(pp(g, nu)),
                    "scale": fl([pp_abs_sum(c, x, v, nu, False) for v in g])} for nu in range(0, k + 2)]
    anti = PPoly(c, x, extrapolate=False).antiderivative(1)
    rec["antiderivative"] = fl(anti(g))
    rec["antiderivative_scale"] = fl([pp_anti_scale(c, x, v, 1) for v in g])
    rec["integrals"] = []
    for a, b in [(x[0], x[-1]), (x[-1], x[0]), (g[1], g[-2]), (g[3], g[4]), (g[2], g[2]),
                 (x[0] + 0.3, x[-1] - 0.4)]:
        rec["integrals"].append({"a": rp(a), "b": rp(b), "value": fm(pp.integrate(a, b)),
                                 "scale": fm(pp_int_scale(c, x, a, b, False))})
    r0 = pp.solve(0.0, discontinuity=False, extrapolate=False)
    r0 = np.asarray(r0, dtype=float)
    rec["roots"] = fl(r0[~np.isnan(r0)])
    # extrema: roots of the derivative; type from the sign of the second derivative
    ppd = pp.derivative(1)
    ex = np.asarray(ppd.solve(0.0, discontinuity=False, extrapolate=False), dtype=float)
    # the start point of an identically zero derivative piece is followed by nan: not an extremum
    keep = [not (i + 1 < len(ex) and np.isnan(ex[i + 1])) and not np.isnan(v) for i, v in enumerate(ex)]
    ex = ex[np.array(keep, dtype=bool)] if len(ex) else ex
    rec["extrema"] = [{"x": fm(v), "value": fm(pp(v)), "d2": fm(pp(v, 2))} for v in ex]
    return rec


def extreme_case(span, bc):
    """Reference by mpmath: clamped cubic spline on 6 knots x_i = span * f_i, y smooth O(1)."""
    mpmath.mp.dps = 80
    f = [0.0, 0.11, 0.35, 0.5, 0.83, 1.0]
    x = [span * v for v in f]
    y = [1.0, 3.0, 2.0, 2.6, 0.4, 1.7]
    xm = [mpmath.mpf(v) for v in x]
    ym = [mpmath.mpf(v) for v in y]
    n = len(x)
    h = [xm[i + 1] - xm[i] for i in range(n - 1)]
    m = [(ym[i + 1] - ym[i]) / h[i] for i in range(n - 1)]
    # clamped, S'(x0) = S'(xn) = 0: tridiagonal in the slopes s_1..s_{n-2}
    s = [mpmath.mpf(0)] * n
    size = n - 2
    A_ = mpmath.matrix(size, size)
    r = mpmath.matrix(size, 1)
    for row in range(size):
        i = row + 1
        A_[row, row] = 2 * (h[i - 1] + h[i]) / (h[i - 1] * h[i])
        if row > 0:
            A_[row, row - 1] = 1 / h[i - 1]
        if row < size - 1:
            A_[row, row + 1] = 1 / h[i]
        r[row] = 3 * (m[i - 1] / h[i - 1] + m[i] / h[i])
    sol = mpmath.lu_solve(A_, r)
    for row in range(size):
        s[row + 1] = sol[row]
    # piece polynomials in u = (x - x_i)/h_i :  y_i + u (h s_i + u (q2 + u q3))
    pieces = []
    for i in range(n - 1):
        D = ym[i + 1] - ym[i]
        hs0, hs1 = h[i] * s[i], h[i] * s[i + 1]
        pieces.append((ym[i], hs0, 3 * D - 2 * hs0 - hs1, hs0 + hs1 - 2 * D))

    def piece_of(xv):
        for i in range(n - 1):
            if xm[i] <= xv < xm[i + 1]:
                return i
        return n - 2

    def value(xv, nu=0):
        i = piece_of(xv)
        u = (xv - xm[i]) / h[i]
        a0, a1, a2, a3 = pieces[i]
        if nu == 0:
            return a0 + u * (a1 + u * (a2 + u * a3))
        if nu == 1:
            return (a1 + u * (2 * a2 + 3 * a3 * u)) / h[i]
        if nu == 2:
            return (2 * a2 + 6 * a3 * u) / h[i] ** 2
        if nu == 3:
            return 6 * a3 / h[i] ** 3
        return mpmath.mpf(0)

    def prim(i, dx):
        a0, a1, a2, a3 = pieces[i]
        u = dx / h[i]
        return h[i] * u * (a0 + u * (a1 / 2 + u * (a2 / 3 + u * a3 / 4)))

    def anti(xv):
        i = piece_of(xv)
        tot = mpmath.mpf(0)
        for j in range(i):
            tot += prim(j, h[j])
        return tot + prim(i, xv - xm[i])

    xs = [mpmath.mpf(span) * mpmath.mpf(v) for v in
          [0.0, 0.05, 0.11, 0.2, 0.35, 0.42, 0.5, 0.6, 0.83, 0.9, 1.0]]
    # use doubles as query points
    xq = [float(v) for v in xs]
    xqm = [mpmath.mpf(v) for v in xq]
    rec = {"name": "extreme/%s" % rp(span), "span": rp(span), "x": rl(x), "y": rl(y),
           "q": rl(xq), "bc": bc}
    rec["derivative"] = [{"nu": nu, "value": [mpmath.nstr(value(v, nu), 17) for v in xqm]}
                         for nu in range(0, 5)]
    rec["antiderivative"] = [mpmath.nstr(anti(v), 17) for v in xqm]
    rec["integrals"] = []
    for a, b in [(xq[0], xq[-1]), (xq[1], xq[8]), (xq[8], xq[2]), (xq[3], xq[3])]:
        ia, ib = mpmath.mpf(a), mpmath.mpf(b)
        val = anti(ib) - anti(ia)
        rec["integrals"].append([rp(a), rp(b), mpmath.nstr(val, 17)])
    # solve S(x) = y_t via mpmath polyroots per piece in u in [0, 1]
    roots = {}
    for yt in (2.0, 1.0):
        rr = []
        for i in range(n - 1):
            a0, a1, a2, a3 = pieces[i]
            coeffs = [a3, a2, a1, a0 - mpmath.mpf(yt)]
            for z in mpmath.polyroots(coeffs, maxsteps=500, extraprec=200):
                if abs(mpmath.im(z)) < mpmath.mpf(10) ** (-40) and -mpmath.mpf(10) ** (-40) <= mpmath.re(z) <= 1 + mpmath.mpf(10) ** (-40):
                    xr = xm[i] + mpmath.re(z) * h[i]
                    if not any(abs(xr - p) <= mpmath.mpf(10) ** (-30) * mpmath.mpf(span) for p in rr):
                        rr.append(xr)
        roots[rp(yt)] = sorted(rr)
    rec["solve"] = [{"y": k, "roots": [mpmath.nstr(v, 17) for v in vs]} for k, vs in roots.items()]
    return rec


def compat_section():
    names = ["interp1d", "interp2d", "interpn", "griddata", "NearestNDInterpolator",
             "LinearNDInterpolator", "CloughTocher2DInterpolator", "RBFInterpolator",
             "RegularGridInterpolator", "BSpline", "BivariateSpline", "UnivariateSpline",
             "InterpolatedUnivariateSpline", "LSQUnivariateSpline", "splrep", "splev", "sproot",
             "splint", "spalde", "splprep", "bisplrep", "bisplev", "RectBivariateSpline",
             "SmoothBivariateSpline", "LSQBivariateSpline", "lagrange", "barycentric_interpolate",
             "krogh_interpolate", "pchip_interpolate", "CubicHermiteSpline", "PchipInterpolator",
             "Akima1DInterpolator", "CubicSpline", "PPoly", "BPoly", "NdPPoly", "make_interp_spline",
             "make_lsq_spline", "make_smoothing_spline", "BarycentricInterpolator",
             "KroghInterpolator", "make_splrep", "make_splprep", "NdBSpline", "AAA",
             "FloaterHormannInterpolator"]
    exists = {n: bool(hasattr(si, n)) for n in names}
    # interp2d has been removed from SciPy: the name remains, calling it raises
    interp2d_raises = False
    try:
        si.interp2d([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]])
    except NotImplementedError:
        interp2d_raises = True
    except Exception:
        interp2d_raises = True
    sigs = {}
    for n in ("CubicSpline", "PPoly", "BSpline", "interp1d"):
        sig = inspect.signature(getattr(si, n).__init__)
        ps = []
        for pname, p in sig.parameters.items():
            if pname == "self":
                continue
            ps.append({"name": pname, "required": p.default is inspect.Parameter.empty,
                       "default": None if p.default is inspect.Parameter.empty else repr(p.default)})
        sigs[n] = ps
    return {"scipy_names": exists, "interp2d_raises": interp2d_raises, "signatures": sigs}


def calculus_section():
    cases = []
    for xk, n, yk, bc in [("uniform", 5, "smooth", "natural"), ("halton", 9, "smooth", "not-a-knot"),
                          ("geometric", 8, "jump", "clamped"), ("halton", 12, "smooth", "clamped-zero"),
                          ("uniform", 13, "smooth", "periodic"), ("geometric", 7, "smooth", "second-derivative"),
                          ("uniform", 4, "smooth", "not-a-knot"), ("halton", 25, "smooth", "natural"),
                          ("uniform", 3, "smooth", "not-a-knot"), ("uniform", 2, "smooth", "natural"),
                          ("geometric", 14, "smooth", "periodic"), ("halton", 31, "smooth", "not-a-knot")]:
        cases.append(calculus_case(xk, n, yk, bc))
    pps = [pp_calculus_case(k, "pp-calculus/deg%d" % k) for k in range(0, 6)]
    extreme = [extreme_case(1e150, "clamped"), extreme_case(1e-150, "clamped"),
               extreme_case(1e100, "clamped"), extreme_case(1e-100, "clamped")]
    return {"cubic": cases, "ppoly": pps, "extreme": extreme}


# ----------------------------------------------------------------------------------------------
# Topic B: wrappers
# ----------------------------------------------------------------------------------------------

def bs_eval_grid(t, k):
    n = len(t) - k - 1
    lo, hi = t[k], t[n]
    pts = set(float(v) for v in t if lo <= v <= hi)
    pts |= set(float(v) for v in np.linspace(lo, hi, 21))
    dist = sorted(set(float(v) for v in t if lo <= v <= hi))
    for a, b in zip(dist[:-1], dist[1:]):
        pts.add(0.5 * (a + b))
    return np.array(sorted(pts))


def bs_ranges(t, k):
    n = len(t) - k - 1
    lo, hi = float(t[k]), float(t[n])
    w = hi - lo
    return [(lo, hi), (hi, lo), (lo + 0.1 * w, lo + 0.27 * w), (lo + 0.13 * w, hi - 0.21 * w),
            (lo - 0.4 * w, hi + 0.6 * w), (lo - 0.4 * w, lo + 0.3 * w), (hi - 0.2 * w, hi + 0.6 * w),
            (hi + 0.1 * w, hi + 0.7 * w), (hi + 0.7 * w, lo - 0.4 * w), (lo - 1.7 * w, hi + 2.3 * w),
            (lo + 0.5 * w, lo + 0.5 * w)]


def bspline_wrapper_case(kind, k):
    t = knots_for(kind, k)
    n = len(t) - k - 1
    c = bs_coeffs(n)
    lo, hi = float(t[k]), float(t[n])
    w = hi - lo
    base = bs_eval_grid(t, k)
    outq = np.array([lo - 0.4 * w, lo - 1e-3 * w, hi + 1e-3 * w, hi + 0.3 * w, hi + 0.6 * w,
                     lo - 1.3 * w, hi + 2.2 * w])
    q = np.concatenate([base, outq])
    cscale = float(np.max(np.abs(c)))
    rec = {"name": "bspline/%s/k%d" % (kind, k), "k": k, "t": rl(t), "c": rl(c), "q": rl(q),
           "n_base": len(base), "scale": fm(cscale)}
    ev = {}
    for mname, mode in MODES:
        b = BSpline(t, c, k, extrapolate=mode)
        ev[mname] = fl(b(q))
    rec["value"] = ev
    # derivative(nu) (nu <= k) as splines, antiderivative(nu) as splines, evaluated on q
    pp = PPoly.from_spline(BSpline(t, c, k))
    ders = []
    for nu in range(1, k + 1):
        try:
            b = BSpline(t, c, k, extrapolate=True).derivative(nu)
            ref = b(q)
            tag = "bspline"
        except ValueError:
            ref = pp(q, nu)
            tag = "ppoly"
        ders.append({"nu": nu, "value": fl(ref), "source": tag, "kk": int(k - nu),
                     "t_len": int(len(t) - 2 * nu)})
    rec["derivative"] = ders
    antis = []
    for nu in (1, 2):
        b = BSpline(t, c, k, extrapolate=True).antiderivative(nu)
        antis.append({"nu": nu, "value": fl(b(q)), "k": int(b.k), "n_t": int(len(b.t)), "n_c": int(len(b.c))})
    rec["antiderivative"] = antis
    rec["antiderivative_nan_outside_false"] = fl(
        BSpline(t, c, k, extrapolate=False).antiderivative(1)(q))
    ints = []
    for a, b2 in bs_ranges(t, k):
        row = {"a": rp(a), "b": rp(b2), "value": {}}
        for mname, mode in MODES:
            row["value"][mname] = fm(BSpline(t, c, k, extrapolate=mode).integrate(a, b2))
        ints.append(row)
    rec["integrate"] = ints
    return rec


def cubic_wrapper_case(xk, n, yk, bc):
    x, y = cs_data(xk, n, yk, bc)
    w = float(x[-1] - x[0])
    base = np.array(sorted(set(float(v) for v in np.concatenate(
        [x, 0.5 * (x[:-1] + x[1:]), np.linspace(x[0], x[-1], 21)]))))
    outq = np.array([x[0] - 0.4 * w, x[0] - 1e-3 * w, x[-1] + 1e-3 * w, x[-1] + 0.3 * w,
                     x[0] - 1.3 * w, x[-1] + 2.2 * w])
    q = np.concatenate([base, outq])
    scale = float(np.max(np.abs(y)))
    default_extrap = "periodic" if bc == "periodic" else True
    rec = {"name": "cubic/%s/n%d/%s/%s" % (xk, n, yk, bc), "bc": bc, "x": rl(x), "y": rl(y),
           "q": rl(q), "n_base": len(base), "scale": fm(scale),
           "default_extrapolate": str(default_extrap)}
    modes = [("true", True), ("false", False), ("periodic", "periodic"), ("default", None)]
    ev = {}
    for mname, mode in modes:
        cs = CubicSpline(x, y, bc_type=BC_SCIPY[bc], extrapolate=mode)
        nus = range(0, 5) if mode is True else range(0, 2)
        ev[mname] = [{"nu": nu, "value": fl(cs(q, nu))} for nu in nus]
    rec["eval"] = ev
    ints = []
    ranges = [(x[0], x[-1]), (x[-1], x[0]), (x[0] + 0.1 * w, x[0] + 0.7 * w),
              (x[0] - 0.4 * w, x[-1] + 0.6 * w), (x[0] - 0.4 * w, x[0] + 0.3 * w),
              (x[-1] - 0.2 * w, x[-1] + 0.6 * w), (x[-1] + 0.1 * w, x[-1] + 0.7 * w),
              (x[0] - 2.6 * w, x[0] + 0.45 * w), (x[0] + 0.5 * w, x[0] + 0.5 * w)]
    for a, b in ranges:
        row = {"a": rp(a), "b": rp(b), "value": {}}
        for mname, mode in modes:
            cs = CubicSpline(x, y, bc_type=BC_SCIPY[bc], extrapolate=mode)
            row["value"][mname] = fm(cs.integrate(a, b))
        ints.append(row)
    rec["integrate"] = ints
    cs = CubicSpline(x, y, bc_type=BC_SCIPY[bc])
    rec["antiderivative"] = [{"nu": nu, "value": fl(cs.antiderivative(nu)(base))} for nu in (1, 2, 3)]
    sols = []
    # targets that are not data values: a root exactly at an end node with zero slope (clamped
    # 'zero') is a double root, which SciPy's eigenvalue solver splits into two nearby roots
    ys = np.sort(y)
    target = 0.5 * (float(ys[len(ys) // 2]) + float(ys[len(ys) // 2 + 1] if len(ys) > 2 else ys[-1]))
    for yv in (0.0, target):
        for ext in (True, False):
            r = cs.solve(yv, extrapolate=ext)
            sols.append({"y": rp(yv), "extrapolate": ext, "roots": fl(np.asarray(r, dtype=float))})
    rec["solve"] = sols
    # a target equal to an end node of a clamped-zero spline is a double root (zero slope):
    # SciPy's eigenvalue solver reports a pair of nearby roots (about sqrt(eps) apart)
    if bc == "clamped-zero":
        dbl = []
        for yv in (float(y[-1]), float(y[0])):
            for ext in (True, False):
                r = cs.solve(yv, extrapolate=ext)
                dbl.append({"y": rp(yv), "extrapolate": ext, "roots": fl(np.asarray(r, dtype=float))})
        rec["solve_double"] = dbl
    return rec


I1D_KINDS = ["linear", "nearest", "nearest-up", "zero", "slinear", "quadratic", "cubic", "previous",
             "next"]
ORDER = {"zero": 0, "slinear": 1, "quadratic": 2, "cubic": 3}


def interp1d_case(kind, xk, n, extra=None):
    x = make_x(xk, n)
    y = make_y("smooth", x)
    w = float(x[-1] - x[0])
    mids = 0.5 * x[:-1] + 0.5 * x[1:]
    # the tie points SciPy itself computes (x/2 + x/2) and their neighbours
    bds = (x / 2.0)[1:] + (x / 2.0)[:-1]
    pts = set(float(v) for v in x)
    pts |= set(float(v) for v in mids)
    pts |= set(float(v) for v in bds)
    pts |= set(float(np.nextafter(v, -np.inf)) for v in bds)
    pts |= set(float(np.nextafter(v, np.inf)) for v in bds)
    pts |= set(float(v) for v in np.linspace(x[0], x[-1], 9))
    inside = np.array(sorted(pts))
    outside = np.array([x[0] - 0.4 * w, x[0] - 1e-9, x[-1] + 1e-9, x[-1] + 0.3 * w])
    q = np.concatenate([inside, outside])
    rec = {"name": "interp1d/%s/%s/n%d" % (kind, xk, n), "kind": kind, "x": rl(x), "y": rl(y),
           "q": rl(q), "n_inside": len(inside), "scale": fm(float(np.max(np.abs(y)))),
           "config": []}
    configs = [
        ("nan-fill", dict(bounds_error=False)),
        ("scalar-fill", dict(bounds_error=False, fill_value=-7.5)),
        ("pair-fill", dict(bounds_error=False, fill_value=(-7.5, 11.25))),
        ("raise", dict(bounds_error=True)),
        ("extrapolate", dict(fill_value="extrapolate")),
    ]
    for cname, kw in configs:
        entry = {"label": cname, "bounds_error": kw.get("bounds_error"),
                 "fill": None, "raises_ctor": False, "raises_call": False, "value": []}
        fv = kw.get("fill_value")
        if fv is not None:
            entry["fill"] = ("extrapolate" if isinstance(fv, str) else
                             [rp(v) for v in fv] if isinstance(fv, tuple) else rp(fv))
        try:
            f = interp1d(x, y, kind=kind, **kw)
        except ValueError:
            entry["raises_ctor"] = True
            rec["config"].append(entry)
            continue
        try:
            entry["value"] = fl(f(q))
        except ValueError:
            entry["raises_call"] = True
        rec["config"].append(entry)
        # a query set that stays inside the range never raises
    f = interp1d(x, y, kind=kind, bounds_error=False)
    rec["inside_value"] = fl(f(inside))
    return rec


def interp1d_unsorted_case(kind):
    x0 = make_x("halton", 9)
    y0 = make_y("smooth", x0)
    perm = [4, 0, 7, 2, 8, 1, 5, 3, 6]
    x = x0[perm]
    y = y0[perm]
    q = np.linspace(x0[0], x0[-1], 31)
    f = interp1d(x, y, kind=kind, bounds_error=False)
    return {"name": "interp1d-unsorted/%s" % kind, "kind": kind, "x": rl(x), "y": rl(y), "q": rl(q),
            "value": fl(f(q)), "scale": fm(float(np.max(np.abs(y))))}


def wrappers_main_sections():
    bs = []
    for k in (1, 2, 3, 4, 5):
        for kind in ("clamped", "unclamped") + (("repeat2",) if k >= 2 else ()):
            bs.append(bspline_wrapper_case(kind, k))
    cubic = []
    for xk, n, yk, bc in [("uniform", 6, "smooth", "natural"), ("halton", 9, "smooth", "natural"),
                          ("halton", 10, "jump", "not-a-knot"),
                          ("geometric", 8, "smooth", "not-a-knot"), ("uniform", 4, "smooth", "not-a-knot"),
                          ("uniform", 3, "smooth", "not-a-knot"), ("uniform", 2, "smooth", "not-a-knot"),
                          ("halton", 9, "smooth", "clamped"), ("geometric", 7, "smooth", "clamped-zero"),
                          ("uniform", 9, "smooth", "periodic"), ("halton", 12, "smooth", "periodic"),
                          ("halton", 11, "smooth", "second-derivative")]:
        cubic.append(cubic_wrapper_case(xk, n, yk, bc))
    i1d = []
    for kind in I1D_KINDS:
        minn = ORDER.get(kind, 1) + 1
        for xk, n in [("uniform", 8), ("halton", 11), ("geometric", 9)]:
            i1d.append(interp1d_case(kind, xk, n))
        if kind in ORDER:
            i1d.append(interp1d_case(kind, "uniform", max(minn, 2)))
        else:
            i1d.append(interp1d_case(kind, "uniform", 2))
    uns = [interp1d_unsorted_case(k) for k in I1D_KINDS]
    return {"bspline": bs, "cubic": cubic, "interp1d": i1d, "interp1d_unsorted": uns}


def write(path, doc, root):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    return "%s (%d bytes)" % (os.path.relpath(path, root), os.path.getsize(path))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    data = os.path.join(root, "scirs2-interpolate", "tests", "data")
    meta = {
        "generator": "scripts/reference_values/gen_interpolate_scipy_parity.py",
        "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
        "note": "inputs repr of doubles, results 17 significant digits",
    }
    a = {"meta": meta, "ppoly": ppoly_section(), "compat": compat_section()}
    c = {"meta": meta, "calculus": calculus_section()}
    w = wrappers_main_sections()
    b = {"meta": meta, "bspline": w["bspline"], "cubic": w["cubic"]}
    d = {"meta": meta, "interp1d": w["interp1d"], "interp1d_unsorted": w["interp1d_unsorted"]}
    paths = [
        write(os.path.join(data, "scipy_parity_reference.json"), a, root),
        write(os.path.join(data, "scipy_parity_calculus_reference.json"), c, root),
        write(os.path.join(data, "scipy_parity_wrappers_reference.json"), b, root),
        write(os.path.join(data, "scipy_parity_interp1d_reference.json"), d, root),
    ]
    print("wrote %s: %d PPoly cases, %d from_spline cases, %d calculus cubic, %d ppoly-calculus, "
          "%d extreme, %d BSpline, %d CubicSpline, %d interp1d (+%d unsorted)" % (
              "; ".join(paths), len(a["ppoly"]["cases"]), len(a["ppoly"]["from_spline"]),
              len(c["calculus"]["cubic"]), len(c["calculus"]["ppoly"]), len(c["calculus"]["extreme"]),
              len(b["bspline"]), len(b["cubic"]), len(d["interp1d"]), len(d["interp1d_unsorted"])))


if __name__ == "__main__":
    main()
