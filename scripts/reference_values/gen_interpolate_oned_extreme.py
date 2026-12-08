#!/usr/bin/env python3
"""Reference values for PCHIP, Akima / makima and the cubic spline (natural, not-a-knot) on knot
vectors with extreme gaps (1e-300, the subnormal 1e-310, the smallest subnormal 5e-324) and data
of size 1e300, 1e-300 and 1 (review finding: NaN returned together with `Ok`).

The three algorithms are the ones of SciPy 1.17.0 (``PchipInterpolator._find_derivatives``,
``Akima1DInterpolator`` incl. its ``1e-9 * max(w1 + w2)`` fallback, ``CubicSpline`` with
``bc_type="natural"`` / ``"not-a-knot"``), evaluated here in mpmath 1.3.0 at 80 digits: SciPy
itself cannot be the reference for these inputs (its float64 arithmetic divides by the
subnormal gaps and produces inf / NaN as well).  For every case the generator also checks that
the mpmath implementation agrees with SciPy on the same algorithm for ordinary input
(``selfcheck``: 1e-10 relative, n = 8 knots on [0, 1]).

Knots x_i = gap * i (n = 6 for pchip / akima / makima; n = 6 for the cubic spline), data
families: ``unit`` (cos(1.3 i + 0.2) + 0.5 sin(3.1 i)), ``huge`` (1e300 times that),
``tiny`` (1e-300 times that).  Queries: every knot, the midpoint of every cell, and the points
0.25 / 0.75 of every cell (all doubles).

Stored per case: ``value`` / ``deriv`` (the exact value and first derivative, 17 significant
digits as strings, or "overflow" when |.| > f64::MAX), and ``representable``: true when every
secant slope and every knot slope is below 1e306 in magnitude (informational: the library
keeps the slopes in extended-exponent form).  The Rust test requires the number wherever one is
stored, for every case, and ``InterpolateError::Overflow`` wherever "overflow" is stored.

Writes ``scirs2-interpolate/tests/data/oned_extreme_reference.json`` (read by
``scirs2-interpolate/tests/oned_extreme_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_oned_extreme.py
"""

import json
import math
import os
import sys

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

mp.dps = 80
FMAX = mpf(sys.float_info.max)
LIM = mpf("1e306")


def rp(v):
    return repr(float(v))


def store(v):
    return "overflow" if abs(v) > FMAX else "%.17g" % float(v)


def secants(x, y):
    return [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]


def sign(v):
    return (v > 0) - (v < 0)


def pchip_slopes(x, y):
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    m = secants(x, y)
    d = [mpf(0)] * n
    if n == 2:
        return [m[0], m[0]]
    for k in range(1, n - 1):
        if sign(m[k - 1]) * sign(m[k]) > 0:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k])

    def edge(h0, h1, m0, m1):
        dd = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if sign(dd) != sign(m0):
            return mpf(0)
        if sign(m0) != sign(m1) and abs(dd) > 3 * abs(m0):
            return 3 * m0
        return dd

    d[0] = edge(h[0], h[1], m[0], m[1])
    d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3])
    return d


def akima_slopes(x, y, method):
    n = len(x)
    m = [mpf(0)] * (n + 3)
    for i, v in enumerate(secants(x, y)):
        m[i + 2] = v
    m[1] = 2 * m[2] - m[3]
    m[0] = 2 * m[1] - m[2]
    m[n + 1] = 2 * m[n] - m[n - 1]
    m[n + 2] = 2 * m[n + 1] - m[n]
    dm = lambda j: abs(m[j + 1] - m[j])
    pm = lambda j: abs(m[j + 1] + m[j])
    f1, f2 = [], []
    for i in range(n):
        if method == "akima":
            f1.append(dm(i + 2))
            f2.append(dm(i))
        else:
            f1.append(dm(i + 2) + pm(i + 2) / 2)
            f2.append(dm(i) + pm(i) / 2)
    mmax = max(a + b for a, b in zip(f1, f2))
    d = []
    for i in range(n):
        f12 = f1[i] + f2[i]
        if f12 > mpf("1e-9") * mmax:
            d.append(m[i + 1] + (f2[i] / f12) * (m[i + 2] - m[i + 1]))
        else:
            d.append((m[i + 3] + m[i]) / 2)
    return d


def cubic_slopes(x, y, bc):
    n = len(x)
    # solve in units where the largest gap is 1 (the system is homogeneous: s scales like
    # y / x); mpmath's LU decomposition rejects matrices with entries of size 1e-300
    hmax = max(x[i + 1] - x[i] for i in range(n - 1))
    h = [(x[i + 1] - x[i]) / hmax for i in range(n - 1)]
    m = [v * hmax for v in secants(x, y)]
    A = mp.zeros(n, n)
    b = mp.zeros(n, 1)
    for i in range(1, n - 1):
        A[i, i - 1] = h[i]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i - 1]
        b[i] = 3 * (h[i] * m[i - 1] + h[i - 1] * m[i])
    if bc == "natural":
        A[0, 0], A[0, 1], b[0] = 2, 1, 3 * m[0]
        A[n - 1, n - 2], A[n - 1, n - 1], b[n - 1] = 1, 2, 3 * m[n - 2]
    else:
        A[0, 0], A[0, 1] = h[1], h[0] + h[1]
        b[0] = ((h[0] + 2 * (h[0] + h[1])) * h[1] * m[0] + h[0] ** 2 * m[1]) / (h[0] + h[1])
        A[n - 1, n - 2], A[n - 1, n - 1] = h[n - 2] + h[n - 3], h[n - 3]
        b[n - 1] = (h[n - 2] ** 2 * m[n - 3] + (2 * (h[n - 3] + h[n - 2]) + h[n - 2]) * h[n - 3] * m[n - 2]) / (h[n - 3] + h[n - 2])
    s = mp.lu_solve(A, b)
    return [s[i] / hmax for i in range(n)]


def hermite(x0, x1, y0, y1, d0, d1, q):
    h = x1 - x0
    u = (q - x0) / h
    dy = y1 - y0
    q2 = 3 * dy - 2 * h * d0 - h * d1
    q3 = h * d0 + h * d1 - 2 * dy
    val = y0 + u * (h * d0 + u * (q2 + u * q3))
    der = (h * d0 + u * (2 * q2 + 3 * q3 * u)) / h
    return val, der


def locate(x, q):
    n = len(x)
    for i in range(n - 1):
        if x[i] <= q < x[i + 1]:
            return i
    return n - 2


def data(kind, n):
    base = [math.cos(1.3 * i + 0.2) + 0.5 * math.sin(3.1 * i) for i in range(n)]
    scale = {"unit": 1.0, "huge": 1e300, "tiny": 1e-300}[kind]
    return [scale * v for v in base]


def queries(x):
    q = list(x)
    for i in range(len(x) - 1):
        for f in (0.25, 0.5, 0.75):
            q.append(x[i] + f * (x[i + 1] - x[i]))
    out = []
    for v in q:
        v = float(v)
        if v not in out and x[0] <= v <= x[-1]:
            out.append(v)
    return out


def selfcheck():
    x = np.linspace(0.0, 1.0, 8)
    y = np.cos(2.0 * x) + 0.3 * x
    xm = [mpf(float(v)) for v in x]
    ym = [mpf(float(v)) for v in y]
    q = np.linspace(0.0, 1.0, 29)
    worst = 0.0
    for name, sci, slopes in (
        ("pchip", PchipInterpolator(x, y), pchip_slopes(xm, ym)),
        ("akima", Akima1DInterpolator(x, y, method="akima"), akima_slopes(xm, ym, "akima")),
        ("makima", Akima1DInterpolator(x, y, method="makima"), akima_slopes(xm, ym, "makima")),
        ("natural", CubicSpline(x, y, bc_type="natural"), cubic_slopes(xm, ym, "natural")),
        ("not-a-knot", CubicSpline(x, y, bc_type="not-a-knot"), cubic_slopes(xm, ym, "not-a-knot")),
    ):
        for qi in q:
            i = locate(xm, mpf(float(qi)))
            v, _ = hermite(xm[i], xm[i + 1], ym[i], ym[i + 1], slopes[i], slopes[i + 1], mpf(float(qi)))
            worst = max(worst, abs(float(v) - float(sci(qi))))
    assert worst < 1e-10, worst
    return worst


def main():
    worst = selfcheck()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "oned_extreme_reference.json")
    cases = []
    n = 6
    for gap_name, gap in (("gap1e-300", 1e-300), ("gap1e-310", 1e-310), ("gap5e-324", 5e-324)):
        x = [gap * i for i in range(n)]
        assert all(x[i] < x[i + 1] for i in range(n - 1))
        xm = [mpf(v) for v in x]
        q = queries(x)
        for fam in ("unit", "huge", "tiny"):
            y = data(fam, n)
            ym = [mpf(v) for v in y]
            sec = secants(xm, ym)
            for kind in ("pchip", "akima", "makima", "natural", "not-a-knot"):
                if kind == "pchip":
                    sl = pchip_slopes(xm, ym)
                elif kind in ("akima", "makima"):
                    sl = akima_slopes(xm, ym, kind)
                else:
                    sl = cubic_slopes(xm, ym, kind)
                representable = all(abs(v) < LIM for v in sec) and all(abs(v) < LIM for v in sl)
                values, ders = [], []
                for qi in q:
                    i = locate(xm, mpf(qi))
                    v, dv = hermite(xm[i], xm[i + 1], ym[i], ym[i + 1], sl[i], sl[i + 1], mpf(qi))
                    values.append(store(v))
                    ders.append(store(dv))
                cases.append({
                    "name": "%s/%s/%s" % (kind, gap_name, fam), "kind": kind,
                    "x": [rp(v) for v in x], "y": [rp(v) for v in y],
                    "query": [rp(v) for v in q], "value": values, "deriv": ders,
                    "representable": bool(representable),
                })
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_oned_extreme.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "selfcheck_worst_abs_vs_scipy": worst,
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases (%d representable), %d bytes, mpmath-vs-SciPy selfcheck worst abs %.2e" % (
        os.path.relpath(out_path, root), len(cases), sum(c["representable"] for c in cases),
        os.path.getsize(out_path), worst))


if __name__ == "__main__":
    main()
