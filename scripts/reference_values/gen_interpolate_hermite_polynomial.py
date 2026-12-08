#!/usr/bin/env python3
"""Reference values for Hermite splines, polynomial interpolation, Floater-Hormann rational
interpolation and Hermite-Birkhoff / Krogh interpolation
(`scirs2_interpolate::hermite`, `polynomial_interpolation`, `rational_interpolation`,
`hermite_birkhoff`).

SciPy 1.17.0 / NumPy 2.4.2 / mpmath 1.3.0.  Four tables are written to
``scirs2-interpolate/tests/data/`` (each read by the test of the same name in
``scirs2-interpolate/tests/``):

``hermite_polynomial_reference.json``  (test ``hermite_polynomial_reference.rs``)
    "cubic"      scipy.interpolate.CubicHermiteSpline(x, y, dydx, extrapolate=True | False | 'periodic'):
                 value, derivatives of order 1..3 (``s(x, nu)``; the piece to the right of a knot,
                 the last piece at x[-1]), the antiderivative relative to its value at x[0]
                 (``s.antiderivative()`` for True / False; ``s.integrate(x[0], x)`` for 'periodic', where
                 SciPy drops the periodicity of the antiderivative object), definite integrals
                 ``s.integrate(a, b)`` for bounds inside, partly outside and fully outside the data
                 range, for a < b, a > b and a = b.  Data: uniform, Halton and geometric knots, a smooth and
                 an inconsistent ("jump") derivative array.  The mode 'nearest' of the Rust crate has no
                 SciPy counterpart: its reference is the SciPy spline evaluated at clip(x) (derivatives of
                 order >= 1 are 0 outside, integrals add y_end * length for the constant extension).
    "quintic"    scipy.interpolate.BPoly.from_derivatives(x, [[y, y', y''], ...]) (the unique degree-5
                 Hermite piece on every interval): value, derivatives 1..5, integrals, outside points.
    "estimated"  numpy.gradient(y, x, edge_order=1) - the rule the Rust crate documents for
                 ``DerivativeSpec::Estimated`` - and the rules derived from it (ZeroAtEndpoints, Fixed,
                 Periodic), each with the SciPy spline built from those derivatives.
    "extreme"    mpmath (120 digits) solve of the Hermite conditions in the scaled variable
                 t = (x - x_i) / h_i for knot spans of 1e150 and 1e-150: value, derivatives of orders up to
                 3 (cubic) / 5 (quintic) and integrals.  Results beyond the double range are stored as
                 such (the Rust crate must report an error for them, never a wrong finite number).

``hermite_polynomial_poly_reference.json``  (test ``hermite_polynomial_poly_reference.rs``)
    "lagrange"   exact (mpmath, 120 digits) value of the interpolation polynomial at query points,
                 sum_i |l_i(x)| |y_i| (the condition number is that sum divided by |p(x)|); for n <= 8 also
                 ``scipy.interpolate.lagrange(x, y)(t)`` (SciPy's own implementation is unstable beyond
                 about 20 nodes, so it is a reference only for few well-conditioned nodes).
    "newton"     the exact divided differences, the absolute divided differences
                 (sum_j |y_j| / prod_{i != j} |x_j - x_i|, which bounds the rounding error of the
                 recurrence), and the exact polynomial value / condition number of the Newton form.
    "chebyshev_nodes"  numpy.polynomial.chebyshev.chebpts1 mapped to [a, b] and the mpmath nodes.
    "vandermonde"      numpy.vander(x, degree + 1, increasing=True).
    "bivariate"  numpy.polynomial.polynomial.polyvander2d + numpy.linalg.lstsq (coefficients, residual
                 rms, condition number of the design matrix); polyval2d evaluation.

``hermite_polynomial_rational_reference.json``  (test ``hermite_polynomial_rational_reference.rs``)
    "floater_hormann"  scipy.interpolate.FloaterHormannInterpolator(x, y, d=d) values and weights,
                 an mpmath evaluation of the Floater-Hormann definition (Numer. Math. 107 (2007) Eq. 18),
                 the first derivative from the quotient rule in mpmath, the two condition numbers of the
                 barycentric quotient and the sum of the absolute values of the terms of the derivative
                 formula; copies of the data scaled by 2^500 and 2^-500 (SciPy overflows there,
                 mpmath does not) and a cluster of nodes with spacing 2^-70.
    "loocv"      leave-one-out cross-validation errors of the documented order selection computed with
                 SciPy's FloaterHormannInterpolator for every d.

``hermite_polynomial_birkhoff_reference.json``  (tests ``hermite_polynomial_birkhoff_reference.rs`` for
    "birkhoff" / "singular" and ``hermite_polynomial_krogh_reference.rs`` for "krogh")
    "birkhoff"   exact (mpmath rational-precision) solution of the interpolation conditions in the monomial
                 basis: monomial coefficients, value and derivatives 0..3 at grid points, and the
                 sensitivity sum_i |phi_i^(k)(x)| |data_i| (phi_i the fundamental polynomials);
                 "singular": condition sets that have no unique solution.
    "krogh"      scipy.interpolate.KroghInterpolator (values and derivatives at repeated nodes = Hermite data)
                 and the exact mpmath polynomial.

Deterministic: Halton points, closed-form functions, no random numbers, no timestamps.  Inputs are the
repr of doubles (strings); results have 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_hermite_polynomial.py
"""

import json
import os

import numpy as np
import scipy
import mpmath
from mpmath import mp, mpf
from numpy.polynomial import chebyshev as npcheb
from numpy.polynomial import polynomial as nppoly
from scipy.interpolate import (
    BPoly,
    CubicHermiteSpline,
    FloaterHormannInterpolator,
    KroghInterpolator,
    lagrange,
)

mp.dps = 120

A, B = -1.25, 2.75
EPS = 2.220446049250313e-16


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


def mf(v):
    """17 significant digits of an mpf (may lie outside the double range)."""
    return mp.nstr(v, 17, min_fixed=1, max_fixed=0) if v != 0 else "0.0"


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def make_x(kind, n, a=A, b=B):
    if kind == "uniform":
        x = np.linspace(a, b, n)
    elif kind == "halton":
        x = np.array(sorted(a + (b - a) * halton(i + 1, 2) for i in range(n)))
    elif kind == "geometric":
        r = 1.15
        x = np.array([a + (b - a) * (r ** i - 1.0) / (r ** (n - 1) - 1.0) for i in range(n)])
    else:
        raise ValueError(kind)
    assert np.all(np.diff(x) > 0)
    return x


# ---------------------------------------------------------------------------------------------
# Hermite splines
# ---------------------------------------------------------------------------------------------


def data_smooth(x):
    s = np.sin(1.3 * x)
    e = np.exp(0.4 * x)
    return s + 0.2 * e, 1.3 * np.cos(1.3 * x) + 0.08 * e, -1.69 * s + 0.032 * e


def data_jump(x):
    return (np.sin(x) + 2.0 * (x > 0.5), np.cos(x) + 0.3 * np.sin(5.0 * x),
            -np.sin(x) + 1.5 * np.cos(5.0 * x))


DATA = {"smooth": data_smooth, "jump": data_jump}


def eval_grid(x):
    pts = set(float(v) for v in x)
    pts |= set(float(v) for v in np.linspace(x[0], x[-1], 21))
    for a, b in zip(x[:-1], x[1:]):
        pts.add(float(0.5 * (a + b)))
    return np.array(sorted(pts))


def outside_pts(x):
    w = float(x[-1] - x[0])
    return np.array([x[0] - 1.6 * w, x[0] - 0.7 * w, x[0] - 0.1 * w,
                     x[-1] + 0.1 * w, x[-1] + 0.9 * w, x[-1] + 2.3 * w])


def int_pairs(x):
    x0, xn = float(x[0]), float(x[-1])
    w = xn - x0
    inside = [(x0, xn), (xn, x0), (x0 + 0.1 * w, x0 + 0.27 * w), (x0 + 0.13 * w, xn - 0.21 * w),
              (xn - 0.05 * w, x0 + 0.4 * w), (x0 + 0.5 * w, x0 + 0.5 * w),
              (float(x[1]) - 1e-9 * w, float(x[1]) + 1e-9 * w), (float(x[1]), float(x[min(2, len(x) - 1)]))]
    outside = [(x0 - 0.5 * w, float(x[1])), (float(x[-2]), xn + 0.3 * w), (x0 - 2.1 * w, xn + 1.7 * w),
               (xn + 0.5 * w, xn + 3.1 * w), (x0 - 3.2 * w, x0 - 0.5 * w), (xn + w, x0 - w),
               (x0 - 0.5 * w, x0 + 0.5 * w), (xn - 0.5 * w, xn + 0.5 * w), (xn + 0.25 * w, xn + 0.5 * w)]
    return inside, outside


def nearest_integral(s_ext, x, y, a, b):
    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0
    left, right = float(x[0]), float(x[-1])
    total = 0.0
    if a < left:
        total += (min(b, left) - a) * float(y[0])
    if b > right:
        total += (b - max(a, right)) * float(y[-1])
    ia, ib = max(a, left), min(b, right)
    if ia < ib:
        total += float(s_ext.integrate(ia, ib))
    return sign * total


def cubic_case(xk, n, dk):
    x = make_x(xk, n)
    y, dy, _ = DATA[dk](x)
    ext = CubicHermiteSpline(x, y, dy, extrapolate=True)
    nan = CubicHermiteSpline(x, y, dy, extrapolate=False)
    per = CubicHermiteSpline(x, y, dy, extrapolate="periodic")
    g = eval_grid(x)
    o = outside_pts(x)
    anti = ext.antiderivative()
    a0 = float(anti(x[0]))
    assert abs(a0) == 0.0, a0
    for nu in (4,):
        assert np.all(ext(g, nu) == 0.0)
    rec = {
        "name": "cubic/%s/n%d/%s" % (xk, n, dk),
        "x": [rp(v) for v in x], "y": [rp(v) for v in y], "dydx": [rp(v) for v in dy],
        "grid": [rp(v) for v in g], "outside": [rp(v) for v in o],
    }
    for nu in range(0, 4):
        rec["in_d%d" % nu] = [fm(v) for v in ext(g, nu)]
    rec["in_anti"] = [fm(float(anti(v)) - a0) for v in g]
    for v, ref in zip(g, rec["in_anti"]):
        assert abs(float(per.integrate(x[0], v)) - float(ref)) <= 1e-12 * (1 + abs(float(ref)))
    # outside: extrapolate=True / False / periodic / nearest
    for mode, s in (("extrapolate", ext), ("nan", nan), ("periodic", per)):
        for nu in range(0, 4):
            rec["%s_d%d" % (mode, nu)] = [fm(v) for v in s(o, nu)]
    rec["extrapolate_anti"] = [fm(float(anti(v)) - a0) for v in o]
    rec["nan_anti"] = [fm(float(nan.antiderivative()(v)) - a0) for v in o]
    rec["periodic_anti"] = [fm(float(per.integrate(x[0], v))) for v in o]
    clip = np.clip(o, x[0], x[-1])
    rec["nearest_d0"] = [fm(v) for v in ext(clip, 0)]
    # integrals
    ins, outs = int_pairs(x)
    rows = []
    for a, b in ins + outs:
        rows.append({
            "a": rp(a), "b": rp(b),
            "extrapolate": fm(ext.integrate(a, b)), "nan": fm(nan.integrate(a, b)),
            "periodic": fm(per.integrate(a, b)),
            "nearest": fm(nearest_integral(ext, x, y, a, b)),
            "inside": bool(x[0] <= min(a, b) and max(a, b) <= x[-1]),
        })
    rec["integrals"] = rows
    return rec


def quintic_case(xk, n, dk):
    x = make_x(xk, n)
    y, dy, ddy = DATA[dk](x)
    yi = [[float(y[i]), float(dy[i]), float(ddy[i])] for i in range(n)]
    b = BPoly.from_derivatives(x, yi)
    g = eval_grid(x)
    o = outside_pts(x)
    rec = {
        "name": "quintic/%s/n%d/%s" % (xk, n, dk),
        "x": [rp(v) for v in x], "y": [rp(v) for v in y], "dydx": [rp(v) for v in dy],
        "d2ydx2": [rp(v) for v in ddy], "grid": [rp(v) for v in g], "outside": [rp(v) for v in o],
    }
    for nu in range(0, 6):
        rec["in_d%d" % nu] = [fm(v) for v in b(g, nu)]
        rec["out_d%d" % nu] = [fm(v) for v in b(o, nu)]
    # SciPy's Bernstein-basis evaluation loses digits far outside the data range (|t| of 20 and more):
    # the outside values and the integrals are also given exactly (mpmath), and the test uses those
    xm, pieces = mp_spline(x, y, dy, ddy)
    for nu in range(0, 6):
        rec["out_mp_d%d" % nu] = [mf(mp_spline_value(xm, pieces, v, nu)) for v in o]
    ins, outs = int_pairs(x)
    rec["integrals"] = [{"a": rp(a), "b": rp(bb), "extrapolate": fm(b.integrate(a, bb)),
                         "mp": mf(mp_spline_integral(xm, pieces, a, bb)),
                         "inside": bool(x[0] <= min(a, bb) and max(a, bb) <= x[-1])}
                        for a, bb in ins + outs]
    return rec


def estimated_case(xk, n, dk):
    x = make_x(xk, n)
    y, _, _ = DATA[dk](x)
    grad = np.gradient(y, x, edge_order=1)
    rules = {}
    rules["estimated"] = grad.copy()
    z = grad.copy()
    z[0] = 0.0
    z[-1] = 0.0
    rules["zero_ends"] = z
    fi = min(2, n - 1)
    f = grad.copy()
    f[fi] = 0.7
    rules["fixed"] = f
    g = eval_grid(x)
    rec = {"name": "estimated/%s/n%d/%s" % (xk, n, dk), "x": [rp(v) for v in x], "y": [rp(v) for v in y],
           "grid": [rp(v) for v in g], "fixed_index": fi, "fixed_value": rp(0.7), "rules": {}}
    for name, d in rules.items():
        s = CubicHermiteSpline(x, y, d)
        rec["rules"][name] = {
            "deriv": [fm(v) for v in d],
            "d0": [fm(v) for v in s(g)], "d1": [fm(v) for v in s(g, 1)], "d2": [fm(v) for v in s(g, 2)],
        }
    return rec


def periodic_estimated_case(xk, n):
    x = make_x(xk, n)
    u = (x - x[0]) / (x[-1] - x[0])
    # periodic up to rounding: y[-1] - y[0] is about 1e-16 (the sin term at u = 1 is -2.4e-16)
    y = np.sin(2.0 * np.pi * u) + 0.3 * np.cos(4.0 * np.pi * u + 0.5)
    grad = np.gradient(y, x, edge_order=1)
    d = grad.copy()
    d[-1] = d[0]
    s = CubicHermiteSpline(x, y, d)
    g = eval_grid(x)
    return {"name": "periodic-estimated/%s/n%d" % (xk, n), "x": [rp(v) for v in x],
            "y": [rp(v) for v in y], "grid": [rp(v) for v in g], "deriv": [fm(v) for v in d],
            "d0": [fm(v) for v in s(g)], "d1": [fm(v) for v in s(g, 1)], "d2": [fm(v) for v in s(g, 2)]}


def mp_piece(vals0, vals1, h):
    """Coefficients a_j (monomials of t = (x - x_i)/h) of the Hermite polynomial with the
    scaled derivative data s_k = h^k y^(k) at both ends (exact solve in mpmath)."""
    m = len(vals0)
    size = 2 * m
    mat = mp.matrix(size, size)
    rhs = mp.matrix(size, 1)
    for k in range(m):
        rhs[k] = vals0[k] * h ** k
        rhs[m + k] = vals1[k] * h ** k
        for j in range(size):
            if j >= k:
                f = mp.factorial(j) / mp.factorial(j - k)
                mat[k, j] = f * (mpf(0) ** (j - k))
                mat[m + k, j] = f
    sol = mp.lu_solve(mat, rhs)
    return [sol[j] for j in range(size)]


def mp_eval_piece(a, h, t, k):
    total = mpf(0)
    for j in range(k, len(a)):
        total += a[j] * mp.factorial(j) / mp.factorial(j - k) * t ** (j - k)
    return total / h ** k


def mp_int_piece(a, h, ta, tb):
    total = mpf(0)
    for j in range(len(a)):
        total += a[j] * (tb ** (j + 1) - ta ** (j + 1)) / (j + 1)
    return total * h


def mp_spline(x, y, d1, d2=None):
    """Exact pieces (coefficients in t = (x - x_i)/h_i, h_i) of the Hermite spline from the
    double-precision data; d2 given: quintic."""
    xm = [mpf(float(v)) for v in x]
    pieces = []
    for i in range(len(x) - 1):
        h = xm[i + 1] - xm[i]
        if d2 is None:
            v0 = [mpf(float(y[i])), mpf(float(d1[i]))]
            v1 = [mpf(float(y[i + 1])), mpf(float(d1[i + 1]))]
        else:
            v0 = [mpf(float(y[i])), mpf(float(d1[i])), mpf(float(d2[i]))]
            v1 = [mpf(float(y[i + 1])), mpf(float(d1[i + 1])), mpf(float(d2[i + 1]))]
        pieces.append((mp_piece(v0, v1, h), h))
    return xm, pieces


def mp_spline_value(xm, pieces, v, k):
    vm = mpf(float(v))
    i = 0
    for j in range(len(pieces)):
        if vm >= xm[j]:
            i = j
    a, h = pieces[i]
    return mp_eval_piece(a, h, (vm - xm[i]) / h, k)


def mp_spline_integral(xm, pieces, a_, b_):
    am, bm = mpf(float(a_)), mpf(float(b_))
    sign = 1
    if bm < am:
        am, bm = bm, am
        sign = -1
    m = len(pieces)
    total = mpf(0)
    for i in range(m):
        lo = -mp.inf if i == 0 else xm[i]
        hi = mp.inf if i == m - 1 else xm[i + 1]
        ca, cb = max(am, lo), min(bm, hi)
        if ca < cb:
            a, h = pieces[i]
            total += mp_int_piece(a, h, (ca - xm[i]) / h, (cb - xm[i]) / h)
    return sign * total


def extreme_case(L, order):
    """order 3: cubic; 5: quintic.  Knots L * (-0.4, 0.1, 0.55, 1.0); y = (1, 3, 2, 2.5);
    y' = c1 / L, y'' = c2 / L^2 with O(1) numerators (so that the scaled data are O(1))."""
    x = [v * L for v in (-0.4, 0.1, 0.55, 1.0)]
    y = [1.0, 3.0, 2.0, 2.5]
    d1 = [c / L for c in (0.5, -1.0, 2.0, 0.25)]
    d2 = [c / L / L for c in (3.0, -2.0, 1.0, 4.0)]
    m = 2 if order == 3 else 3
    data = [[mpf(y[i]), mpf(d1[i]), mpf(d2[i])][:m] for i in range(4)]
    xm = [mpf(v) for v in x]
    pieces = []
    for i in range(3):
        h = xm[i + 1] - xm[i]
        pieces.append((mp_piece(data[i], data[i + 1], h), h))

    def piece_index(v):
        for i in (0, 1, 2):
            if v < xm[i + 1]:
                return i
        return 2

    pts = []
    for i in range(3):
        h = x[i + 1] - x[i]
        pts.append(x[i])
        for f in (0.2, 0.5, 0.8):
            pts.append(x[i] + h * f)
    pts.append(x[-1])
    pts.append(x[0] - 0.5 * L)
    pts.append(x[-1] + 0.5 * L)
    pts = sorted(set(pts))
    rec = {"name": "extreme/L%g/order%d" % (L, order), "order": order, "x": [rp(v) for v in x],
           "y": [rp(v) for v in y], "dydx": [rp(v) for v in d1], "d2ydx2": [rp(v) for v in d2],
           "grid": [rp(v) for v in pts]}
    for k in range(0, order + 1):
        vals = []
        for v in pts:
            i = piece_index(mpf(v))
            a, h = pieces[i]
            t = (mpf(v) - xm[i]) / h
            vals.append(mf(mp_eval_piece(a, h, t, k)))
        rec["d%d" % k] = vals
    pairs = [(x[0], x[-1]), (x[1], x[2]), (x[0] - 0.3 * L, x[1] + 0.2 * L), (x[2] - 0.1 * L, x[3] + 0.4 * L),
             (x[3] + 0.1 * L, x[3] + 0.6 * L)]
    ints = []
    for a_, b_ in pairs:
        am, bm = mpf(a_), mpf(b_)
        total = mpf(0)
        for i in range(3):
            lo = -mp.inf if i == 0 else xm[i]
            hi = mp.inf if i == 2 else xm[i + 1]
            ca, cb = max(am, lo), min(bm, hi)
            if ca < cb:
                a, h = pieces[i]
                total += mp_int_piece(a, h, (ca - xm[i]) / h, (cb - xm[i]) / h)
        ints.append({"a": rp(a_), "b": rp(b_), "value": mf(total)})
    rec["integrals"] = ints
    return rec


def hermite_table():
    cubic = []
    for xk, n in (("uniform", 6), ("halton", 9), ("geometric", 8)):
        for dk in ("smooth", "jump"):
            cubic.append(cubic_case(xk, n, dk))
    cubic.append(cubic_case("uniform", 2, "smooth"))
    quintic = []
    for xk, n in (("uniform", 6), ("halton", 8), ("geometric", 7)):
        for dk in ("smooth", "jump"):
            quintic.append(quintic_case(xk, n, dk))
    quintic.append(quintic_case("uniform", 2, "smooth"))
    estimated = []
    for xk, n in (("uniform", 7), ("halton", 10), ("geometric", 9)):
        for dk in ("smooth", "jump"):
            estimated.append(estimated_case(xk, n, dk))
    estimated.append(estimated_case("uniform", 3, "smooth"))
    estimated.append(estimated_case("uniform", 2, "smooth"))
    periodic_est = [periodic_estimated_case(xk, n) for xk, n in (("uniform", 11), ("halton", 12),
                                                                 ("geometric", 9))]
    extreme = [extreme_case(L, o) for L in (1e150, 1e-150) for o in (3, 5)]
    return {"cubic": cubic, "quintic": quintic, "estimated": estimated,
            "periodic_estimated": periodic_est, "extreme": extreme}


# ---------------------------------------------------------------------------------------------
# Polynomial interpolation
# ---------------------------------------------------------------------------------------------


def runge(x):
    return 1.0 / (1.0 + 25.0 * x * x)


def node_set(kind, n):
    """(x, y) as numpy arrays (python doubles)."""
    if kind == "equi_smooth":
        x = np.linspace(-1.0, 1.0, n)
        y = np.exp(x) * np.cos(2.0 * x)
    elif kind == "equi_runge":
        x = np.linspace(-1.0, 1.0, n)
        y = runge(x)
    elif kind == "cheb1":
        x = -npcheb.chebpts1(n)  # descending, like the Rust crate
        y = runge(x)
    elif kind == "halton":
        x = np.array([-3.0 + 8.0 * halton(i + 1, 2) for i in range(n)])  # unsorted on purpose
        y = np.sin(x) + 0.1 * x * x
    elif kind == "step":
        x = np.linspace(-1.0, 1.0, n)
        y = (x > 0.0).astype(float) + 0.5
    elif kind == "tiny_spacing":
        h = 2.0 ** -70
        x = np.array([k * h for k in range(n)])
        y = np.array([1.0 + 0.5 * k - 0.25 * k * k * 0.1 + np.sin(k) for k in range(n)])
    elif kind == "huge_scale":
        x = np.linspace(-1.0, 1.0, n) * 2.0 ** 500
        y = np.exp(np.linspace(-1.0, 1.0, n)) * np.cos(2.0 * np.linspace(-1.0, 1.0, n))
    elif kind == "small_scale":
        x = np.linspace(-1.0, 1.0, n) * 2.0 ** -500
        y = np.exp(np.linspace(-1.0, 1.0, n)) * np.cos(2.0 * np.linspace(-1.0, 1.0, n))
    else:
        raise ValueError(kind)
    return x, y


def query_points(x):
    xs = sorted(float(v) for v in x)
    lo, hi = xs[0], xs[-1]
    w = hi - lo
    pts = list(np.linspace(lo, hi, 15))
    pts += [0.5 * (a + b) for a, b in zip(xs[:-1], xs[1:])][:12]
    pts += [lo - 0.1 * w, hi + 0.1 * w, hi + 0.5 * w, lo - 0.3 * w]
    pts += [float(x[len(x) // 2]) + 1e-3 * (xs[1] - xs[0]), float(x[0]) - 1e-9 * (xs[1] - xs[0])]
    pts += [float(v) for v in x]  # exact node hits
    return sorted(set(float(p) for p in pts))


def mp_lagrange(xs, ys, t):
    """exact value and sum_i |l_i(t)| |y_i| (the condition number is that sum divided by |p(t)|)"""
    tm = mpf(t)
    n = len(xs)
    xm = [mpf(v) for v in xs]
    total = mpf(0)
    absum = mpf(0)
    for i in range(n):
        li = mpf(1)
        for j in range(n):
            if j != i:
                li *= (tm - xm[j]) / (xm[i] - xm[j])
        total += li * mpf(ys[i])
        absum += abs(li * mpf(ys[i]))
    return total, absum


def mp_newton_dd(xs, ys):
    n = len(xs)
    xm = [mpf(v) for v in xs]
    dd = [mpf(v) for v in ys]
    for p in range(1, n):
        for k in range(n - 1, p - 1, -1):
            dd[k] = (dd[k] - dd[k - 1]) / (xm[k] - xm[k - p])
    return dd


def mp_abs_dd(xs, ys):
    """sum_j |y_j| / prod_{i<=k, i != j} |x_j - x_i| for every k (bounds the recurrence error)."""
    n = len(xs)
    xm = [mpf(v) for v in xs]
    out = []
    for k in range(n):
        s = mpf(0)
        for j in range(k + 1):
            p = mpf(1)
            for i in range(k + 1):
                if i != j:
                    p *= abs(xm[j] - xm[i])
            s += abs(mpf(ys[j])) / p
        out.append(s)
    return out


def lagrange_case(kind, n, with_scipy):
    x, y = node_set(kind, n)
    q = query_points(x)
    rec = {"name": "poly/%s/n%d" % (kind, n), "kind": kind, "x": [rp(v) for v in x], "y": [rp(v) for v in y],
           "query": [rp(v) for v in q], "exact": [], "abssum": []}
    for t in q:
        v, c = mp_lagrange(x, y, t)
        rec["exact"].append(mf(v))
        rec["abssum"].append(mf(c))
    if with_scipy:
        poly = lagrange(x, y)
        rec["scipy"] = [fm(poly(t)) for t in q]
    return rec


def newton_case(kind, n):
    x, y = node_set(kind, n)
    q = query_points(x)
    dd = mp_newton_dd(x, y)
    ddf = [float(v) for v in dd]
    rec = {"name": "newton/%s/n%d" % (kind, n), "x": [rp(v) for v in x], "y": [rp(v) for v in y],
           "dd": [rp(v) for v in ddf], "abs_dd": [mf(v) for v in mp_abs_dd(x, y)],
           "query": [rp(v) for v in q], "exact": [], "abssum_lagrange": [], "abssum_newton": []}
    xm = [mpf(v) for v in x]
    for t in q:
        v, c = mp_lagrange(x, y, t)
        rec["exact"].append(mf(v))
        rec["abssum_lagrange"].append(mf(c))
        # exact value of the Newton form with the (double rounded) divided differences as given
        tm = mpf(t)
        s = mpf(0)
        absum = mpf(0)
        w = mpf(1)
        for k in range(n):
            term = mpf(ddf[k]) * w
            s += term
            absum += abs(term)
            if k < n - 1:
                w *= (tm - xm[k])
        rec["abssum_newton"].append(mf(absum))
        rec.setdefault("exact_form", []).append(mf(s))
    return rec


def chebyshev_case(a, b, n):
    ref = npcheb.chebpts1(n)  # ascending
    mid, half = (a + b) * 0.5, (b - a) * 0.5
    numpy_nodes = mid + half * ref[::-1]  # descending (k = 0 is the node nearest to b)
    exact = []
    for k in range(n):
        exact.append(mf((mpf(a) + mpf(b)) / 2 + (mpf(b) - mpf(a)) / 2 * mp.cos((2 * k + 1) * mp.pi / (2 * n))))
    return {"name": "cheb/%g/%g/%d" % (a, b, n), "a": rp(a), "b": rp(b), "n": n,
            "numpy": [fm(v) for v in numpy_nodes], "exact": exact}


def vandermonde_case(n, degree):
    x = np.array([-1.7 + 3.1 * halton(i + 1, 3) for i in range(n)])
    v = np.vander(x, degree + 1, increasing=True)
    return {"name": "vander/n%d/deg%d" % (n, degree), "x": [rp(t) for t in x], "degree": degree,
            "matrix": [[fm(e) for e in row] for row in v]}


def bivariate_case(name, lo, hi, m, dx, dy, func):
    xs = np.array([lo + (hi - lo) * halton(i + 1, 2) for i in range(m)])
    ys = np.array([lo + (hi - lo) * halton(i + 1, 3) for i in range(m)])
    z = func(xs, ys)
    V = nppoly.polyvander2d(xs, ys, [dx, dy])
    ncol = V.shape[1]
    # exact least-squares solution of the double-precision design matrix (mpmath QR, 120 digits)
    Vm = mp.matrix(m, ncol)
    zm = mp.matrix(m, 1)
    for i in range(m):
        zm[i] = mpf(float(z[i]))
        for j in range(ncol):
            Vm[i, j] = mpf(float(V[i, j]))
    cm, _res = mp.qr_solve(Vm, zm)
    cex = [cm[i] for i in range(ncol)]
    resid = [mpf(float(z[i])) - sum(Vm[i, j] * cex[j] for j in range(ncol)) for i in range(m)]
    rms = mp.sqrt(sum(r * r for r in resid) / m)
    # column-equilibrated condition number (the quantity a scale-free solver sees)
    colnorm = np.linalg.norm(V, axis=0)
    ke = float(np.linalg.cond(V / colnorm))
    rec = {"name": name, "x": [rp(v) for v in xs], "y": [rp(v) for v in ys], "z": [rp(v) for v in z],
           "degree_x": dx, "degree_y": dy,
           "coeffs": [[mf(cex[i * (dy + 1) + j]) for j in range(dy + 1)] for i in range(dx + 1)],
           "rms": mf(rms), "kappa_eq": fm(ke),
           "norm_c": mf(mp.sqrt(sum(c * c for c in cex))),
           "norm_r": mf(mp.sqrt(sum(r * r for r in resid))), "norm_z": fm(np.linalg.norm(z))}
    # NumPy's lstsq (default rcond) where it recognises full rank: the reference of the documented
    # definition and an independent check of the mpmath solution
    c, _r, rank, sv = np.linalg.lstsq(V, z, rcond=None)
    if rank == ncol:
        rec["numpy_coeffs"] = [[fm(c[i * (dy + 1) + j]) for j in range(dy + 1)] for i in range(dx + 1)]
        rec["numpy_rms"] = fm(np.sqrt(np.mean((z - V @ c) ** 2)))
        rec["numpy_kappa"] = fm(sv[0] / sv[-1])
        for i in range(dx + 1):
            for j in range(dy + 1):
                assert abs(c[i * (dy + 1) + j] - float(cex[i * (dy + 1) + j])) <= 1e-6 * (1 + abs(c[i * (dy + 1) + j])) * max(1.0, float(sv[0] / sv[-1]) * 1e-6)
    return rec


def bivariate_eval_case(dx, dy):
    c = np.array([[np.sin(1.0 + i + 2.0 * j) for j in range(dy + 1)] for i in range(dx + 1)])
    pts = [(-1.3 + 2.9 * halton(i + 1, 2), 0.4 + 1.7 * halton(i + 1, 5)) for i in range(11)]
    rec = {"name": "bieval/%d/%d" % (dx, dy), "coeffs": [[rp(v) for v in row] for row in c],
           "points": [[rp(a), rp(b)] for a, b in pts], "numpy": [], "exact": [], "scale": []}
    for a, b in pts:
        rec["numpy"].append(fm(nppoly.polyval2d(a, b, c)))
        s = mpf(0)
        sc = mpf(0)
        for i in range(dx + 1):
            for j in range(dy + 1):
                term = mpf(float(c[i, j])) * mpf(a) ** i * mpf(b) ** j
                s += term
                sc += abs(term)
        rec["exact"].append(mf(s))
        rec["scale"].append(mf(sc))
    return rec


def poly_table():
    lag = []
    for n in (2, 3, 5, 8):
        lag.append(lagrange_case("equi_smooth", n, True))
    for n in (12, 16):
        lag.append(lagrange_case("equi_smooth", n, False))
    for n in (5, 8, 10, 15, 20, 25):
        lag.append(lagrange_case("equi_runge", n, n <= 8))
    for n in (8, 16, 32, 50):
        lag.append(lagrange_case("cheb1", n, n <= 8))
    for n in (6, 9, 14, 24):
        lag.append(lagrange_case("halton", n, n <= 8))
    lag.append(lagrange_case("step", 10, False))
    lag.append(lagrange_case("tiny_spacing", 7, False))
    lag.append(lagrange_case("huge_scale", 9, False))
    lag.append(lagrange_case("small_scale", 9, False))
    newt = []
    for kind, ns in (("equi_smooth", (3, 5, 8, 12, 16)), ("equi_runge", (10, 16, 22)),
                     ("cheb1", (8, 16, 32)), ("halton", (6, 14, 24)), ("step", (10,))):
        for n in ns:
            newt.append(newton_case(kind, n))
    cheb = [chebyshev_case(a, b, n) for (a, b) in ((-1.0, 1.0), (-2.0, 3.0), (0.0, 7.5), (1e3, 1e3 + 1.0))
            for n in (1, 2, 5, 17)]
    vand = [vandermonde_case(n, d) for n, d in ((1, 0), (3, 2), (7, 6), (9, 3), (5, 11))]
    f1 = lambda x, y: x * x * y - 3.0 * x * y + 0.5 + 2.0 * y
    f2 = lambda x, y: np.sin(2.0 * x) * np.cos(y) + 0.1 * x
    biv = [
        bivariate_case("exact poly (2,2)", -1.0, 1.0, 40, 2, 2, f1),
        bivariate_case("linear (1,1)", -1.0, 1.0, 25, 1, 1, f2),
        bivariate_case("smooth (3,2)", -1.0, 1.0, 60, 3, 2, f2),
        bivariate_case("smooth (4,4)", -1.0, 1.0, 80, 4, 4, f2),
        bivariate_case("smooth (0,3)", -1.0, 1.0, 30, 0, 3, f2),
        bivariate_case("shifted (3,3)", 4.0, 5.0, 70, 3, 3, f2),
        bivariate_case("tiny domain (2,2)", 0.0, 1e-8, 40, 2, 2, f1),
    ]
    bieval = [bivariate_eval_case(dx, dy) for dx, dy in ((1, 1), (2, 3), (4, 0), (0, 5), (6, 6))]
    return {"lagrange": lag, "newton": newt, "chebyshev_nodes": cheb, "vandermonde": vand,
            "bivariate": biv, "bivariate_eval": bieval}


# ---------------------------------------------------------------------------------------------
# Floater-Hormann
# ---------------------------------------------------------------------------------------------


def mp_fh_weights(xm, d):
    n = len(xm)
    w = []
    for k in range(n):
        s = mpf(0)
        for i in range(max(k - d, 0), min(k + 1, n - d)):
            p = mpf(1)
            for j in range(i, i + d + 1):
                if j != k:
                    p *= abs(xm[k] - xm[j])
            s += 1 / p
        w.append(s * (-1) ** ((k - d) % 2))
    return w


def mp_fh_eval(xm, ym, w, t):
    """r(t), r'(t), kappa_N, kappa_D at a non-node t."""
    num = den = dnum = dden = mpf(0)
    anum = aden = mpf(0)
    for xi, yi, wi in zip(xm, ym, w):
        c = wi / (t - xi)
        num += c * yi
        den += c
        anum += abs(c * yi)
        aden += abs(c)
        dnum -= c * yi / (t - xi)
        dden -= c / (t - xi)
    r = num / den
    dr = (dnum - r * dden) / den
    # sum of the absolute values of the terms of r' = sum_i w_i (r - y_i) / (t - x_i)^2 / D
    absd = sum(abs(wi / (t - xi) * (r - yi) / (t - xi)) for xi, yi, wi in zip(xm, ym, w)) / abs(den)
    return r, dr, anum / abs(num) if num != 0 else mpf(0), aden / abs(den), absd


def fh_case(kind, n, d, with_scipy=True):
    if kind == "equi_runge":
        x = np.linspace(-5.0, 5.0, n)
        y = 1.0 / (1.0 + x * x)
    elif kind == "halton":
        x = np.array(sorted(-1.0 + 3.0 * halton(i + 1, 2) for i in range(n)))
        y = np.sin(3.0 * x) + 0.3 * x
    elif kind == "geometric":
        x = make_x("geometric", n, 0.0, 2.0)
        y = np.exp(-x) * np.cos(4.0 * x)
    elif kind == "cheb":
        x = np.sort(-npcheb.chebpts1(n))
        y = np.abs(x) + 0.2 * x
    elif kind == "huge":
        x0 = np.linspace(-1.0, 1.0, n)
        x = x0 * 2.0 ** 500
        y = np.exp(x0) * np.cos(2.0 * x0)
        with_scipy = False
    elif kind == "small":
        x0 = np.linspace(-1.0, 1.0, n)
        x = x0 * 2.0 ** -500
        y = np.exp(x0) * np.cos(2.0 * x0)
        with_scipy = False
    elif kind == "tiny_cluster":
        h = 2.0 ** -70
        x = np.array([k * h for k in range(n)])
        y = np.array([np.sin(0.7 * k) + 0.1 * k for k in range(n)])
        with_scipy = False
    else:
        raise ValueError(kind)
    xs = [float(v) for v in x]
    w_ = xs[-1] - xs[0]
    pts = set(float(v) for v in np.linspace(xs[0], xs[-1], 23))
    pts |= set(0.5 * (a + b) for a, b in zip(xs[:-1], xs[1:]))
    pts |= {xs[0] - 0.2 * w_, xs[-1] + 0.35 * w_, xs[n // 2] + 1e-3 * (xs[1] - xs[0])}
    pts -= set(xs)
    pts = sorted(pts)
    xm = [mpf(v) for v in xs]
    ym = [mpf(float(v)) for v in y]
    w = mp_fh_weights(xm, d)
    rec = {"name": "fh/%s/n%d/d%d" % (kind, n, d), "kind": kind, "d": d,
           "x": [rp(v) for v in xs], "y": [rp(v) for v in y], "query": [rp(v) for v in pts],
           "mp": [], "mp_d1": [], "abs_d1": [], "kappa_n": [], "kappa_d": [], "nodes_d1": []}
    for t in pts:
        r, dr, kn, kd, absd = mp_fh_eval(xm, ym, w, mpf(t))
        rec["mp"].append(mf(r))
        rec["mp_d1"].append(mf(dr))
        rec["abs_d1"].append(mf(absd))
        rec["kappa_n"].append(mf(kn))
        rec["kappa_d"].append(mf(kd))
    # derivative at the nodes: the limit, evaluated a distance 1e-50 relative to the spacing away
    for k in range(n):
        sp = min([abs(xm[k] - xm[j]) for j in range(n) if j != k])
        r, dr, _, _, _ = mp_fh_eval(xm, ym, w, xm[k] + sp * mpf(10) ** -50)
        rec["nodes_d1"].append(mf(dr))
    if with_scipy:
        r = FloaterHormannInterpolator(x, y, d=d)
        rec["scipy"] = [fm(v) for v in r(np.array(pts))]
        rec["scipy_weights"] = [fm(v) for v in r.weights]
        rec["mp_weights"] = [mf(v) for v in w]
        # self-check: the mpmath evaluation of the definition equals SciPy's
        for s_, m_, kn_, kd_ in zip(rec["scipy"], rec["mp"], rec["kappa_n"], rec["kappa_d"]):
            bound = 100.0 * (n + 2) * EPS * (float(kn_) + float(kd_)) * max(1.0, abs(float(m_)))
            assert abs(float(s_) - float(m_)) <= bound, (rec["name"], s_, m_, bound)
    return rec


def loocv_case(name, x, y, dmax):
    n = len(x)
    errs = []
    for d in range(0, dmax + 1):
        total = 0.0
        for i in range(n):
            xs = np.delete(x, i)
            ys = np.delete(y, i)
            de = min(d, n - 2)
            r = FloaterHormannInterpolator(xs, ys, d=de)
            e = float(r(np.array([x[i]]))[0]) - float(y[i])
            total += e * e
        errs.append(np.sqrt(total / n))
    return {"name": name, "x": [rp(v) for v in x], "y": [rp(v) for v in y], "errs": [fm(v) for v in errs],
            "dmax": dmax}


def rational_table():
    fh = []
    for kind, n, ds in (("equi_runge", 11, (0, 1, 2, 3, 5, 10)), ("halton", 17, (0, 1, 3, 4, 7, 16)),
                        ("geometric", 13, (0, 2, 3, 6, 12)), ("cheb", 9, (0, 1, 3, 8)),
                        ("equi_runge", 2, (0, 1)), ("halton", 5, (0, 2, 4))):
        for d in ds:
            fh.append(fh_case(kind, n, d))
    for kind in ("huge", "small"):
        for d in (0, 1, 3, 8):
            fh.append(fh_case(kind, 9, d))
    for d in (0, 1, 3, 4):
        fh.append(fh_case("tiny_cluster", 9, d))
    loocv = []
    x = np.linspace(-1.0, 1.0, 12)
    loocv.append(loocv_case("smooth uniform n=12", x, np.exp(np.sin(3.0 * x)), 11))
    x = np.linspace(-1.0, 1.0, 15)
    loocv.append(loocv_case("runge uniform n=15", x, 1.0 / (1.0 + 25.0 * x * x), 14))
    x = np.linspace(0.0, 7.0, 13)
    y = np.array([np.sin(1.7 * v) + 0.4 * np.sin(23.0 * v + 1.0) for v in x])
    loocv.append(loocv_case("noisy n=13", x, y, 12))
    x = np.array(sorted(-2.0 + 5.0 * halton(i + 1, 2) for i in range(20)))
    loocv.append(loocv_case("halton n=20 (dmax capped at 19)", x, np.cos(2.0 * x) / (1 + x * x), 19))
    return {"floater_hormann": fh, "loocv": loocv}


# ---------------------------------------------------------------------------------------------
# Hermite-Birkhoff / Krogh
# ---------------------------------------------------------------------------------------------


def mp_birkhoff(conds):
    """Exact solve of the interpolation conditions in the monomial basis.  conds: (x, order, value)."""
    n = len(conds)
    M = mp.matrix(n, n)
    rhs = mp.matrix(n, 1)
    for r, (x, o, v) in enumerate(conds):
        rhs[r] = mpf(v)
        for m in range(n):
            if m >= o:
                M[r, m] = mp.factorial(m) / mp.factorial(m - o) * mpf(x) ** (m - o)
    c = mp.lu_solve(M, rhs)
    Minv = M ** -1
    return [c[i] for i in range(n)], Minv


def poly_deriv_mp(coefs, k, t):
    s = mpf(0)
    for m in range(k, len(coefs)):
        s += coefs[m] * mp.factorial(m) / mp.factorial(m - k) * mpf(t) ** (m - k)
    return s


def birkhoff_case(name, conds, well_conditioned, grid_lo=None, grid_hi=None):
    xs = [c[0] for c in conds]
    lo = min(xs) if grid_lo is None else grid_lo
    hi = max(xs) if grid_hi is None else grid_hi
    w = hi - lo
    grid = sorted(set([lo + w * k / 12.0 for k in range(13)] + [lo - 0.2 * w, hi + 0.3 * w]))
    coefs, Minv = mp_birkhoff(conds)
    n = len(conds)
    rec = {"name": name, "well_conditioned": well_conditioned,
           "conds": [[rp(x), o, rp(v)] for x, o, v in conds], "grid": [rp(g) for g in grid],
           "coeffs": [mf(c) for c in coefs]}
    for k in range(0, 4):
        vals, sens = [], []
        for g in grid:
            vals.append(mf(poly_deriv_mp(coefs, k, g)))
            s = mpf(0)
            for i in range(n):
                # fundamental polynomial i has monomial coefficients Minv[:, i]
                col = [Minv[m, i] for m in range(n)]
                s += abs(poly_deriv_mp(col, k, g)) * abs(mpf(conds[i][2]))
            sens.append(mf(s))
        rec["d%d" % k] = vals
        rec["sens%d" % k] = sens
    return rec


def hermite_conds(f_derivs, nodes_orders):
    """conditions from a function given as a list of derivative callables"""
    out = []
    for x, m in nodes_orders:
        for o in range(m):
            out.append((x, o, float(f_derivs[o](x))))
    return out


def exact_rank(conds):
    """rank of the (exactly rational) collocation matrix, by Gaussian elimination in Fractions"""
    from fractions import Fraction
    from math import factorial
    n = len(conds)
    rows = []
    for x, o, _v in conds:
        rows.append([Fraction(factorial(m), factorial(m - o)) * Fraction(x) ** (m - o) if m >= o else Fraction(0)
                     for m in range(n)])
    rank = 0
    for col in range(n):
        piv = next((r for r in range(rank, n) if rows[r][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(rank + 1, n):
            f = rows[r][col] / rows[rank][col]
            if f != 0:
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[rank])]
        rank += 1
    return rank


def birkhoff_table():
    sin_d = [np.sin, np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x), np.sin]
    exp_d = [np.exp] * 5
    runge_vals = lambda x: 1.0 / (1.0 + x * x)
    cases = []
    cases.append(birkhoff_case("hermite 2 nodes (orders 0,1)", hermite_conds(sin_d, [(0.0, 2), (1.0, 2)]), True))
    cases.append(birkhoff_case("hermite 3 nodes mult 3,2,3",
                               hermite_conds(exp_d, [(-1.0, 3), (0.3, 2), (1.2, 3)]), True))
    cases.append(birkhoff_case("lagrange 8 nodes", [(float(v), 0, float(np.exp(v) * np.cos(v)))
                                                    for v in np.linspace(-1.0, 1.0, 8)], True))
    cases.append(birkhoff_case("birkhoff gaps", [(0.0, 0, 1.0), (0.5, 1, 0.25), (1.0, 0, 2.0), (1.5, 2, -3.0),
                                                 (2.0, 1, 0.5)], True))
    cases.append(birkhoff_case("birkhoff unsorted mixed",
                               [(1.0, 1, 4.0), (0.0, 0, 1.0), (2.0, 0, 9.0), (0.0, 1, 0.0), (1.0, 0, 2.0)], True))
    cases.append(birkhoff_case("hermite order 4 at 0, order 2 at 1",
                               hermite_conds(sin_d, [(0.0, 5), (1.0, 3)]), True))
    cases.append(birkhoff_case("shifted hermite (x about 1000)",
                               [(1000.0, 0, 3.0), (1000.0, 1, -0.5), (1001.0, 0, 2.0), (1001.0, 1, 0.75),
                                (1002.0, 0, 2.5)], False))
    sc = 1e-8
    cases.append(birkhoff_case("scaled hermite (x of order 1e-8)",
                               [(0.0, 0, 1.0), (0.0, 1, 1.0 / sc), (sc, 0, 2.0), (sc, 1, -0.5 / sc)], True))
    cases.append(birkhoff_case("scaled hermite (x of order 1e8)",
                               [(0.0, 0, 1.0), (0.0, 1, 1.0 / 1e8), (1e8, 0, 2.0), (1e8, 1, -0.5 / 1e8)], True))
    cases.append(birkhoff_case("runge 10 nodes", [(float(v), 0, runge_vals(float(v)))
                                                  for v in np.linspace(-1.0, 1.0, 10)], True))
    singular = [
        {"name": "f(0), f'(1), f(2): dependent rows (degree 2)",
         "conds": [[rp(0.0), 0, rp(0.0)], [rp(1.0), 1, rp(2.0)], [rp(2.0), 0, rp(4.0)]]},
        {"name": "only derivative conditions (Polya violated)",
         "conds": [[rp(0.0), 1, rp(1.0)], [rp(1.0), 1, rp(2.0)]]},
        {"name": "the same condition twice",
         "conds": [[rp(0.0), 0, rp(1.0)], [rp(0.0), 0, rp(1.0)], [rp(1.0), 0, rp(2.0)]]},
        {"name": "f(0), f'(0), f''(0) given twice in different order",
         "conds": [[rp(0.0), 0, rp(1.0)], [rp(0.0), 1, rp(1.0)], [rp(0.0), 1, rp(1.0)]]},
        {"name": "f''(0), f''(1), f'(0), f'(1): no value condition (Polya violated)",
         "conds": [[rp(0.0), 2, rp(1.0)], [rp(1.0), 2, rp(1.0)], [rp(0.0), 1, rp(0.0)], [rp(1.0), 1, rp(0.0)]]},
    ]
    for s in singular:
        conds = [(float(c[0]), c[1], float(c[2])) for c in s["conds"]]
        assert exact_rank(conds) < len(conds), s["name"]
    # krogh
    cheb = lambda n: list(np.sort(-npcheb.chebpts1(n)))
    kro = []

    def krogh_case(name, xi, yi):
        xi = [float(v) for v in xi]
        yi = [float(v) for v in yi]
        k = KroghInterpolator(xi, yi)
        conds = []
        i = 0
        while i < len(xi):
            j = i
            while j + 1 < len(xi) and xi[j + 1] == xi[i]:
                j += 1
            for o in range(j - i + 1):
                conds.append((xi[i], o, yi[i + o]))
            i = j + 1
        coefs, Minv = mp_birkhoff(conds)
        lo, hi = min(xi), max(xi)
        w = hi - lo
        grid = sorted(set([lo + w * q / 14.0 for q in range(15)] + [lo - 0.25 * w, hi + 0.25 * w]))
        rec = {"name": name, "xi": [rp(v) for v in xi], "yi": [rp(v) for v in yi], "grid": [rp(g) for g in grid]}
        ds = k.derivatives(np.array(grid), 4)
        for d in range(0, 4):
            rec["scipy_d%d" % d] = [fm(v) for v in ds[d]]
            rec["exact_d%d" % d] = [mf(poly_deriv_mp(coefs, d, g)) for g in grid]
            sens = []
            for g in grid:
                s = mpf(0)
                for i2 in range(len(conds)):
                    col = [Minv[m, i2] for m in range(len(conds))]
                    s += abs(poly_deriv_mp(col, d, g)) * abs(mpf(conds[i2][2]))
                sens.append(mf(s))
            rec["sens%d" % d] = sens
        return rec

    xs7 = cheb(7)
    kro.append(krogh_case("distinct chebyshev n=7", xs7, [np.sin(2 * v) + 0.3 * v for v in xs7]))
    kro.append(krogh_case("distinct halton unsorted n=9", [-2.0 + 4.0 * halton(i + 1, 2) for i in range(9)],
                          [np.cos(1.5 * (-2.0 + 4.0 * halton(i + 1, 2))) for i in range(9)]))
    kro.append(krogh_case("repeated 0,0,1,1,1", [0.0, 0.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0, 5.0]))
    kro.append(krogh_case("repeated -1 x3, 0.2 x2, 1.1", [-1.0, -1.0, -1.0, 0.2, 0.2, 1.1],
                          [0.5, -1.0, 2.0, 0.3, 0.7, -0.4]))
    kro.append(krogh_case("taylor: one node x4", [0.5, 0.5, 0.5, 0.5], [1.0, -2.0, 3.0, 0.5]))
    kro.append(krogh_case("unsorted groups", [1.0, 1.0, -0.5, 0.25, 0.25], [0.5, 1.5, -1.0, 2.0, -3.0]))
    xs12 = [-1.0, -1.0, -0.5, 0.0, 0.0, 0.0, 0.4, 0.4, 0.9, 1.0, 1.0, 1.0]
    kro.append(krogh_case("12 conditions, multiplicities 2,1,3,2,1,3", xs12,
                          [float(np.sin(1.0 + k)) for k in range(12)]))
    return {"birkhoff": cases, "singular": singular, "krogh": kro}


def write(name, doc, root):
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", name)
    doc["meta"] = {
        "generator": "scripts/reference_values/gen_interpolate_hermite_polynomial.py",
        "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
        "note": "inputs repr of doubles, results 17 significant digits (strings)",
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    return "%s %d bytes" % (name, os.path.getsize(out_path))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    parts = [
        write("hermite_polynomial_reference.json", hermite_table(), root),
        write("hermite_polynomial_poly_reference.json", poly_table(), root),
        write("hermite_polynomial_rational_reference.json", rational_table(), root),
        write("hermite_polynomial_birkhoff_reference.json", birkhoff_table(), root),
    ]
    print("wrote " + "; ".join(parts))


if __name__ == "__main__":
    main()
