#!/usr/bin/env python3
"""Reference values for B-splines (`scirs2_interpolate::bspline`, `bspline_modules`).

SciPy 1.17.0 / NumPy 2.4.2.

(a) "evaluation": scipy.interpolate.BSpline(t, c, k) for k = 1, 2, 3, 4, 5 and knot
    vectors of five kinds
        clamped      end knots with multiplicity k + 1, four distinct interior knots
        repeat2      as clamped, one interior knot with multiplicity 2 (k >= 2)
        repeatk      as clamped, one interior knot with multiplicity k  (k >= 2; C^0)
        unclamped    uniform knots with spacing 0.5 starting at -1 (no end clamping)
        tiny         the clamped vector scaled by 1e-17: every knot difference is far below
                     the machine epsilon (derivatives must not treat such knots as repeated)
    Stored on the base interval [t[k], t[n]] (all distinct knots, the right end
    point, midpoints and 21 equispaced points): value, derivatives of order 1..min(k, 3)
    (``PPoly.from_spline`` piecewise derivative, equal to ``BSpline.derivative(nu)`` wherever SciPy allows that; at a knot the piece to the right, at the right end
    the last piece), the derivative of order k + 1 (SciPy raises ValueError; stored as the mathematical 0), the antiderivative
    relative to its value at t[k] (``antiderivative(1)(x) - antiderivative(1)(t[k])``,
    i.e. integrate(t[k], x)), and definite integrals ``BSpline.integrate(a, b)``.

(b) "interpolation": scipy.interpolate.make_interp_spline(x, y, k) with its default
    boundary conditions (the not-a-knot knot vector; k = 0 and k = 1 have knots at the
    data points) for k = 0 .. 5: knot vector, coefficients, value / first / second
    derivative on a grid inside [x[0], x[-1]].  (k = 0: SciPy rejects derivatives of order
    above the degree; the stored derivatives are the mathematical 0.)

(c) "outside": evaluation, first and second derivative and definite integrals on points
    and intervals that leave the base interval, for BSpline(..., extrapolate=True),
    extrapolate=False (integrals clip, evaluation is NaN) and extrapolate="periodic".

(d) "periodic": scipy.interpolate.make_interp_spline(x, y, k, bc_type='periodic') for k = 0 .. 5
    (periodic ordinates with y[-1] = y[0]; n <= k exercises SciPy's full-matrix branch, n > k its
    Woodbury branch): knot vector, coefficients, value / first / second derivative on a grid
    inside [x[0], x[-1]] (derivatives: the piece to the right of a knot, see periodic_case) and,
    for k >= 2 (SciPy sets extrapolate='periodic'), the values at points outside the data range.  "periodic_check": the acceptance rule for y[0] != y[-1]
    (``np.allclose(y[0], y[-1], atol=1e-15)``, i.e. rtol = 1e-5): SciPy's answer (accepted or
    ValueError) for several mismatches.

(e) "degree0": the degree-0 spline of make_interp_spline(x, y, 0) on 12 knots in [0, 5]
    (t = [x, x[-1]], c = y).  Values: SciPy evaluation (SciPy: the last value, y[-1], from
    x[-1] on; the first value to the left).  Integrals: the exact integral of the piecewise
    constant function that SciPy *evaluates* (breakpoints at the knots; the value of every cell
    taken from SciPy's evaluation at the cell midpoint), computed here by summation, for the
    three extrapolation modes (extrapolate=True: the end values continue; extrapolate=False:
    the bounds are clipped to [x[0], x[-1]]; periodic: the function is continued with period
    x[-1] - x[0]).  SciPy's own ``BSpline(k=0).integrate`` is stored as ``scipy_integrate``
    for information only: for a degree-0 spline SciPy's integrate is not the integral of the
    function SciPy evaluates (it returns 0 for the whole base interval and a negative number
    for [4.6, 5.0] although the function is positive there).  This is the one deliberate
    difference of the crate from SciPy: for degree 0 the crate returns the mathematical
    integral, in every extrapolation mode.

Abscissae: uniform, Halton (base 2), geometric (ratio 1.15); ordinates: smooth
and jump.  Deterministic, no random numbers.

Writes ``scirs2-interpolate/tests/data/bspline_reference.json`` (read by
``scirs2-interpolate/tests/bspline_reference.rs``).  Inputs: repr of doubles
(strings); results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_bspline.py
"""

import json
import os

import numpy as np
import scipy
from scipy.interpolate import BSpline, PPoly, make_interp_spline

A, B = -1.25, 2.75
END = 3.5


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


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


def knots_for(kind, k):
    interior = [0.6, 1.1, 1.9, 2.4]
    if kind == "clamped":
        t = [0.0] * (k + 1) + interior + [END] * (k + 1)
    elif kind == "repeat2":
        t = [0.0] * (k + 1) + [0.6, 1.1, 1.1, 2.4] + [END] * (k + 1)
    elif kind == "repeatk":
        t = [0.0] * (k + 1) + [0.6] + [1.5] * k + [2.4] + [END] * (k + 1)
    elif kind == "tiny":
        t = [v * 1e-17 for v in [0.0] * (k + 1) + interior + [END] * (k + 1)]
    elif kind == "unclamped":
        n = 9 + k
        t = [-1.0 + 0.5 * i for i in range(n + k + 1)]
    else:
        raise ValueError(kind)
    return np.array(t, dtype=float)


def coefficients(n):
    return np.array([np.sin(0.7 * i + 0.3) + 0.1 * i for i in range(n)])


def eval_grid(t, k):
    n = len(t) - k - 1
    lo, hi = t[k], t[n]
    pts = set(float(v) for v in t if lo <= v <= hi)
    pts |= set(float(v) for v in np.linspace(lo, hi, 21))
    dist = sorted(set(float(v) for v in t if lo <= v <= hi))
    for a, b in zip(dist[:-1], dist[1:]):
        pts.add(0.5 * (a + b))
    return np.array(sorted(pts))


def int_ranges(t, k):
    n = len(t) - k - 1
    lo, hi = float(t[k]), float(t[n])
    w = hi - lo
    return [(lo, hi), (hi, lo), (lo + 0.1 * w, lo + 0.27 * w), (lo + 0.13 * w, hi - 0.21 * w),
            (hi - 0.05 * w, lo + 0.4 * w), (lo, lo + 0.5 * w), (lo + 0.5 * w, hi), (lo + 0.5 * w, lo + 0.5 * w)]


def evaluation_case(kind, k):
    t = knots_for(kind, k)
    n = len(t) - k - 1
    c = coefficients(n)
    b = BSpline(t, c, k)
    g = eval_grid(t, k)
    rec = {
        "name": "k%d/%s" % (k, kind), "k": k, "kind": kind,
        "t": [rp(v) for v in t], "c": [rp(v) for v in c], "grid": [rp(v) for v in g],
        "value": [fm(v) for v in b(g)],
    }
    # SciPy's BSpline.derivative divides by knot differences and refuses to
    # differentiate across repeated interior knots; the piecewise derivative (piece
    # to the right of a knot) is taken from PPoly.from_spline, which is
    # cross-checked against BSpline.derivative wherever the latter works.
    pp = PPoly.from_spline((t, c, k))
    for nu in range(1, min(k, 3) + 1):
        dv = pp(g, nu)
        try:
            ref = b.derivative(nu)(g)
            assert np.max(np.abs(ref - dv)) <= 1e-9 * max(1.0, np.max(np.abs(ref))), (kind, k, nu)
        except ValueError:
            pass
        rec["d%d" % nu] = [fm(v) for v in dv]
    try:
        b.derivative(k + 1)
        raise AssertionError("SciPy unexpectedly allows nu > k")
    except ValueError:
        pass
    # SciPy raises for nu > k; mathematically the derivative of order k + 1 is zero.
    rec["d_above_degree"] = [fm(0.0) for _ in g]
    anti = b.antiderivative(1)
    base = float(anti(float(t[k])))
    rec["int_from_left"] = [fm(float(anti(x)) - base) for x in g]
    rec["integrals"] = [[rp(a), rp(bb), fm(b.integrate(a, bb))] for a, bb in int_ranges(t, k)]
    return rec


def interp_grid(x):
    n = len(x)
    fracs = (0.25, 0.5, 0.75) if n <= 12 else (0.5,)
    pts = list(x)
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        for f in fracs:
            pts.append(x[i] + h * f)
    return np.array(sorted(set(float(p) for p in pts if x[0] <= p <= x[-1])))


def interpolation_case(k, n, xk, yk):
    x = make_x(xk, n)
    y = make_y(yk, x)
    s = make_interp_spline(x, y, k=k)
    g = interp_grid(x)
    rec = {
        "name": "k%d/n%d/%s/%s" % (k, n, xk, yk), "k": k,
        "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "t": [rp(v) for v in s.t], "c": [rp(v) for v in s.c],
        "grid": [rp(v) for v in g],
        "value": [fm(v) for v in s(g)],
        # SciPy raises for derivatives above the degree; mathematically they are 0
        "d1": [fm(v) for v in s(g, 1)] if k >= 1 else [fm(0.0) for _ in g],
        "d2": [fm(v) for v in s(g, 2)] if k >= 2 else [fm(0.0) for _ in g],
    }
    return rec


def periodic_y(x):
    u = (x - x[0]) / (x[-1] - x[0])
    y = np.sin(2.0 * np.pi * u) + 0.3 * np.cos(4.0 * np.pi * u + 0.5) + 0.2
    y[-1] = y[0]
    return y


def periodic_case(k, n, xk):
    x = make_x(xk, n)
    y = periodic_y(x)
    s = make_interp_spline(x, y, k=k, bc_type="periodic")
    # Derivatives: SciPy wraps the argument of an extrapolate='periodic' spline with
    # t[k] + (x - t[k]) % period, which at a knot may land one ulp on either side of it, so the
    # one-sided derivative there is rounding noise.  Inside the data range the reference is the
    # same spline without the wrap (extrapolate=True: the piece to the right of a knot); at
    # x[-1] the wrapped value s(x[-1], nu) (= the piece to the right of x[0]) is kept.  For
    # k <= 1 SciPy returns an ordinary spline (extrapolate=True), whose right end uses the last
    # piece: "d1_end_wrapped" is the first-piece value that the periodic object returns there.
    sp = BSpline(s.t, s.c, s.k)
    g = interp_grid(x)
    w = float(x[-1] - x[0])
    outside = np.array([x[0] - 0.37 * w, x[0] - 1e-3 * w, x[-1] + 1e-3 * w, x[-1] + 0.5 * w,
                        x[0] - 1.6 * w, x[-1] + 2.3 * w])
    rec = {
        "name": "periodic/k%d/n%d/%s" % (k, n, xk), "k": k,
        "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "t": [rp(v) for v in s.t], "c": [rp(v) for v in s.c],
        "grid": [rp(v) for v in g],
        "value": [fm(v) for v in s(g)],
        "d1": [fm(s(v, 1) if v == x[-1] else sp(v, 1)) for v in g] if k >= 1 else [fm(0.0) for _ in g],
        "d2": [fm(s(v, 2) if v == x[-1] else sp(v, 2)) for v in g] if k >= 2 else [fm(0.0) for _ in g],
        "d1_end_wrapped": fm(sp(x[0], 1)) if k >= 1 else fm(0.0),
        "extrapolate": str(s.extrapolate),
        "outside": [rp(v) for v in outside],
        "outside_value": [fm(v) for v in s(outside)],
    }
    return rec


def periodic_check_case(k, n, mismatch):
    x = make_x("uniform", n)
    y = periodic_y(x)
    y[-1] = y[0] * (1.0 + mismatch) if mismatch != 0.0 else y[0]
    rec = {"name": "periodic-check/k%d/n%d/%g" % (k, n, mismatch), "k": k,
           "x": [rp(v) for v in x], "y": [rp(v) for v in y]}
    try:
        s = make_interp_spline(x, y, k=k, bc_type="periodic")
        rec["raises"] = False
        rec["t"] = [rp(v) for v in s.t]
        rec["c"] = [rp(v) for v in s.c]
    except ValueError:
        rec["raises"] = True
    return rec


def outside_case(kind, k):
    """Evaluation, derivatives and integrals outside the base interval (all extrapolation modes)."""
    t = knots_for(kind, k)
    n = len(t) - k - 1
    c = coefficients(n)
    lo, hi = float(t[k]), float(t[n])
    w = hi - lo
    q = np.array([lo - 0.4 * w, lo - 1e-3 * w, lo, hi, hi + 1e-3 * w, hi + 0.3 * w, hi + 0.6 * w,
                  lo - 1.3 * w, hi + 2.2 * w])
    b = BSpline(t, c, k)
    bn = BSpline(t, c, k, extrapolate=False)
    bp = BSpline(t, c, k, extrapolate="periodic")
    ranges = [(lo - 0.4 * w, hi + 0.6 * w), (lo - 0.4 * w, lo + 0.3 * w), (hi - 0.2 * w, hi + 0.6 * w),
              (hi + 0.1 * w, hi + 0.7 * w), (hi + 0.7 * w, lo - 0.4 * w), (lo - 1.7 * w, hi + 2.3 * w),
              (lo + 0.2 * w, lo + 0.9 * w), (lo - 0.3 * w, lo - 0.1 * w), (hi + 0.2 * w, lo + 0.3 * w),
              (lo - 2.6 * w, lo + 0.45 * w)]
    rec = {
        "name": "%s/k%d" % (kind, k), "k": k, "t": [rp(v) for v in t], "c": [rp(v) for v in c],
        "query": [rp(v) for v in q],
        "scipy_default_value": [fm(v) for v in b(q)],
        "scipy_extrapolate_false_is_nan": [bool(np.isnan(v)) for v in bn(q)],
        "periodic_value": [fm(v) for v in bp(q)],
        "d1": [fm(v) for v in b(q, 1)],
        "d2": [fm(v) for v in b(q, 2)] if k >= 2 else [fm(0.0) for _ in q],
        "integrals": [[rp(a), rp(bb), fm(b.integrate(a, bb)), fm(bn.integrate(a, bb)),
                       fm(bp.integrate(a, bb))] for a, bb in ranges],
    }
    # the two base-interval end points are among the queries: SciPy evaluates them normally
    # even with extrapolate=False (flag False), every other query yields NaN (flag True)
    return rec


def pc_integral(breaks, value_of, a, b):
    """Exact integral over [a, b] of a piecewise constant function: value_of(midpoint of each
    cell between consecutive breakpoints) times the cell width."""
    sign = 1.0
    if b < a:
        a, b, sign = b, a, -1.0
    pts = sorted(set([a, b] + [p for p in breaks if a < p < b]))
    total = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        v = value_of(0.5 * (lo + hi))
        if not np.isnan(v):
            total += v * (hi - lo)
    return sign * total


def degree0_case():
    n = 12
    x = np.array([5.0 * (i / (n - 1.0)) ** 1.25 for i in range(n)])
    y = np.array([np.sin(1.7 * v) + 0.3 * v * v - 0.2 * np.cos(5.0 * v) + 0.5 for v in x])
    s = make_interp_spline(x, y, k=0)
    t, c = s.t, s.c
    be = BSpline(t, c, 0)
    bn = BSpline(t, c, 0, extrapolate=False)
    bp = BSpline(t, c, 0, extrapolate="periodic")
    lo, hi = float(x[0]), float(x[-1])
    w = hi - lo
    period = w
    knots = [float(v) for v in x]
    ranges = [(lo, hi), (hi, lo), (lo + 0.1 * w, lo + 0.62 * w), (hi - 0.4, hi), (hi, hi + 0.6),
              (hi - 0.25 * w, hi + 0.3 * w), (hi + 0.2, hi + 1.7), (lo - 0.7, lo + 0.3),
              (lo - 1.4, hi + 0.9), (lo - 2.2 * w, hi + 1.3 * w), (hi + 0.5, lo - 0.6),
              (lo - 0.5, lo - 0.1), (lo + 0.37 * w, lo + 0.37 * w)]
    q = [lo - 0.5, lo, 0.5 * (x[0] + x[1]), 2.0, hi - 1e-9, hi, hi + 0.6, hi + 3.2]
    kp = [kn + m * period for m in range(-4, 6) for kn in knots]
    rows = []
    for a, bb in ranges:
        rows.append([
            rp(a), rp(bb),
            fm(pc_integral(knots, lambda m: float(be(m)), a, bb)),
            fm(pc_integral(knots, lambda m: float(bn(m)), a, bb)),
            fm(pc_integral(kp, lambda m: float(bp(m)), a, bb)),
            fm(be.integrate(a, bb)), fm(bn.integrate(a, bb)), fm(bp.integrate(a, bb)),
        ])
    return {
        "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "t": [rp(v) for v in t], "c": [rp(v) for v in c],
        "query": [rp(v) for v in q], "value": [fm(v) for v in be(np.array(q))],
        "integrals": rows,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "bspline_reference.json")
    evaluation = []
    for k in (1, 2, 3, 4, 5):
        kinds = ["clamped", "unclamped", "tiny"] + (["repeat2", "repeatk"] if k >= 2 else [])
        for kind in kinds:
            evaluation.append(evaluation_case(kind, k))

    interpolation = []
    for k in (0, 1, 2, 3, 4, 5):
        n0 = max(k + 1, 2)
        interpolation.append(interpolation_case(k, n0, "uniform", "smooth"))
        for xk in ("halton", "geometric"):
            interpolation.append(interpolation_case(k, n0 + 2, xk, "smooth"))
        for xk in ("uniform", "halton", "geometric"):
            interpolation.append(interpolation_case(k, 12, xk, "smooth"))
        interpolation.append(interpolation_case(k, 12, "halton", "jump"))
        interpolation.append(interpolation_case(k, 40, "halton", "smooth"))

    # outside the base interval: SciPy extrapolates with the end pieces (extrapolate=True)
    outside = []
    for kind, k in (("clamped", 3), ("repeat2", 3), ("unclamped", 2), ("clamped", 1), ("clamped", 5),
                    ("clamped", 2), ("repeatk", 3), ("unclamped", 4), ("tiny", 3)):
        outside.append(outside_case(kind, k))

    periodic = []
    for k in (0, 1, 2, 3, 4, 5):
        for n in sorted(set([2, 3, k, k + 1, k + 4, 12] + ([40] if k == 3 else []))):
            if n < 2:
                continue
            xk = ("uniform", "halton", "geometric")[(k + n) % 3]
            periodic.append(periodic_case(k, n, xk))
        periodic.append(periodic_case(k, 13, "geometric"))
    periodic_check = [periodic_check_case(k, 9, m) for k in (2, 3, 4) for m in (0.0, 1e-7, 1e-6, 1e-3)]

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_bspline.py",
            "scipy": scipy.__version__, "numpy": np.__version__,
            "note": "BSpline(t, c, k) and make_interp_spline(x, y, k) (default boundary conditions); inputs repr of doubles, results 17 significant digits",
        },
        "evaluation": evaluation,
        "interpolation": interpolation,
        "outside": outside,
        "periodic": periodic,
        "periodic_check": periodic_check,
        "degree0": degree0_case(),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d evaluation cases, %d interpolation cases, %d outside rows, %d periodic cases, "
          "%d periodic acceptance cases, %d bytes" % (
              os.path.relpath(out_path, root), len(evaluation), len(interpolation), len(outside),
              len(periodic), len(periodic_check), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
