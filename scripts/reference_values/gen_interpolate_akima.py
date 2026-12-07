#!/usr/bin/env python3
"""Reference values for Akima interpolation (`scirs2_interpolate::advanced::akima`).

SciPy 1.17.0 / NumPy 2.4.2:  scipy.interpolate.Akima1DInterpolator(x, y,
method='akima')  (values, first and second derivative, integrals) and
method='makima' (values, first derivative and integrals everywhere; the second
derivative where the table stays small: n <= 4, the ripple cases and "small_n").  In SciPy 1.17 the default (``extrapolate=None``) of Akima1DInterpolator returns NaN
outside the data range (unlike PchipInterpolator); ``extrapolate=True`` continues the end pieces.

Grid: knots, quarter points (n <= 9) or midpoints, and points 1e-9 h either side
of interior knots.  At a knot derivatives are those of the piece to the right.
Cases with n = 2, 3, 4 are stored in "small_n" (SciPy accepts them and so does the
crate).  "kink_linear" cases are exactly linear with one kink and a 1e-12 ripple;
"kink_ripple_<amp>" cases carry a ripple of amplitude amp = 1e-10 ... 1e-7 instead.
SciPy 1.17 falls back to ``0.5 * (m[i] + m[i + 3])`` (the mean of the outer slopes
m[i] = delta_{i-2} and m[i+3] = delta_{i+1}) at a knot where the Akima weight sum
f1 + f2 is at most 1e-9 of the largest weight sum over all knots; the generator
asserts that the ripple cases contain knots on both sides of that threshold.

Writes ``scirs2-interpolate/tests/data/akima_reference.json`` (read by
``scirs2-interpolate/tests/akima_reference.rs``).  Inputs: repr of doubles
(strings); results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_akima.py
"""

import json
import os

import numpy as np
import scipy
from scipy.interpolate import Akima1DInterpolator, CubicHermiteSpline

A, B = -1.25, 2.75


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
    n = len(x)
    smooth = np.sin(1.3 * x) + 0.2 * np.exp(0.4 * x)
    if kind == "smooth":
        return smooth
    if kind == "jump":
        return np.sin(x) + 2.0 * (x > 0.5)
    if kind == "flat":
        y = smooth.copy()
        lo, hi = n // 3, (2 * n) // 3
        y[lo:hi + 1] = y[lo]
        return y
    if kind == "kink_linear":
        return 0.7 * x + 1.0 + 2.3 * np.maximum(x - 0.4, 0.0) + 1e-12 * np.sin(11.0 * x)
    if kind.startswith("kink_ripple_"):
        amp = float(kind.split("_")[2])
        return 0.7 * x + 1.0 + 2.3 * np.maximum(x - 0.4, 0.0) + amp * np.sin(11.0 * x)
    mono = 0.1 * x + np.exp(0.5 * x)
    if kind == "monotone":
        return mono
    if kind == "stair":
        y = mono.copy()
        lo, hi = n // 3, (2 * n) // 3
        y[lo:hi + 1] = y[lo]
        return y
    raise ValueError(kind)


def make_grid(x, coarse=False):
    n = len(x)
    fracs = (0.25, 0.5, 0.75) if (n <= 9 and not coarse) else (0.5,)
    pts = list(x)
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        for f in fracs:
            pts.append(x[i] + h * f)
        if 0 < i:
            pts.append(x[i] - 1e-9 * h)
            pts.append(x[i] + 1e-9 * h)
    pts = sorted(set(float(p) for p in pts))
    return np.array([p for p in pts if x[0] <= p <= x[-1]])


def ranges(x):
    n = len(x)
    h0, hl = x[1] - x[0], x[-1] - x[-2]
    r = [
        (x[0], x[-1]), (x[-1], x[0]),
        (x[0] + 0.3 * h0, x[0] + 0.8 * h0),
        (x[0] + 0.3 * h0, x[-1] - 0.7 * hl),
        (x[-1] - 0.25 * hl, x[0] + 0.6 * h0),
        (0.5 * (x[0] + x[-1]), 0.5 * (x[0] + x[-1])),
    ]
    if n >= 3:
        r.append((x[1], x[-2]))
        r.append((x[n // 2], x[0] + 0.1 * h0))
    return r


CASES = []
for xk, yks in (
    ("uniform", ("smooth", "jump", "flat", "monotone")),
    ("halton", ("smooth", "jump", "flat")),
    ("geometric", ("smooth", "flat")),
):
    for n in (5, 9, 16):
        for yk in yks:
            CASES.append((n, xk, yk))
CASES += [(40, "uniform", "smooth"), (40, "halton", "jump"), (40, "geometric", "smooth")]
CASES += [(9, "uniform", "kink_linear"), (16, "halton", "kink_linear"), (12, "geometric", "kink_linear")]
RIPPLE = [(9, "halton", "kink_ripple_1e-10"), (12, "halton", "kink_ripple_1e-10"),
          (9, "uniform", "kink_ripple_1e-9"),
          (12, "geometric", "kink_ripple_3e-10"), (9, "geometric", "kink_ripple_1e-7")]
CASES += RIPPLE
SMALL = [(2, "uniform", "smooth"), (3, "uniform", "smooth"), (3, "halton", "monotone"),
         (4, "uniform", "smooth"), (4, "geometric", "jump")]


def fallback_knots(x, y, method):
    """Knots at which SciPy's Akima1DInterpolator takes the f12 <= 1e-9 * max(f12) fallback
    (re-derived here from SciPy's source, only to check that the cases exercise both branches)."""
    n = len(x)
    m = np.empty(n + 3)
    m[2:-2] = np.diff(y) / np.diff(x)
    m[1] = 2.0 * m[2] - m[3]
    m[0] = 2.0 * m[1] - m[2]
    m[-2] = 2.0 * m[-3] - m[-4]
    m[-1] = 2.0 * m[-2] - m[-3]
    dm = np.abs(np.diff(m))
    if method == "makima":
        pm = np.abs(m[1:] + m[:-1])
        f1 = dm[2:] + 0.5 * pm[2:]
        f2 = dm[:-2] + 0.5 * pm[:-2]
    else:
        f1, f2 = dm[2:], dm[:-2]
    f12 = f1 + f2
    return f12 <= 1e-9 * np.max(f12)


def no_cutoff_akima(x, y):
    """Akima1DInterpolator's formula without the 1e-9 cutoff (exact-zero test only), for the check above."""
    n = len(x)
    m = np.empty(n + 3)
    m[2:-2] = np.diff(y) / np.diff(x)
    m[1] = 2.0 * m[2] - m[3]
    m[0] = 2.0 * m[1] - m[2]
    m[-2] = 2.0 * m[-3] - m[-4]
    m[-1] = 2.0 * m[-2] - m[-3]
    dm = np.abs(np.diff(m))
    f1, f2 = dm[2:], dm[:-2]
    t = 0.5 * (m[3:] + m[:-3])
    f12 = f1 + f2
    ind = f12 > 0
    t[ind] = m[1:n + 1][ind] + (f2[ind] / f12[ind]) * (m[2:n + 2][ind] - m[1:n + 1][ind])
    return CubicHermiteSpline(x, y, t)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "akima_reference.json")
    def build(n, xk, yk, full):
        x = make_x(xk, n)
        y = make_y(yk, x)
        ripple = yk.startswith("kink_ripple_")
        g = make_grid(x, coarse=ripple)
        row = {
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y], "grid": [rp(v) for v in g],
        }
        for method in ("akima", "makima"):
            p = Akima1DInterpolator(x, y, method=method)
            rec = {"value": [fm(v) for v in p(g)], "d1": [fm(v) for v in p(g, 1)]}
            if method == "akima" or n <= 4 or ripple:
                rec["d2"] = [fm(v) for v in p(g, 2)]
            # all ranges for akima, the first four (full range, reversed, two partial) for makima
            rng = ranges(x) if method == "akima" else ranges(x)[:4]
            rec["integrals"] = [[rp(a), rp(b), fm(p.integrate(a, b))] for a, b in rng]
            row[method] = rec
        return row

    cases = [build(n, xk, yk, True) for n, xk, yk in CASES]
    discriminating = 0
    for n, xk, yk in RIPPLE:
        x = make_x(xk, n)
        y = make_y(yk, x)
        fb = fallback_knots(x, y, "akima")
        # how far apart are SciPy's result and the same formula without the 1e-9 cutoff?
        gap = np.max(np.abs(Akima1DInterpolator(x, y)(make_grid(x, True))
                            - no_cutoff_akima(x, y)(make_grid(x, True)))) / np.max(np.abs(y))
        print("%s n=%d %s: %d of %d knots take the fallback; max |with - without cutoff| = %.1e * max|y| (test tolerance 1e-12)"
              % (yk, n, xk, fb.sum(), n, gap))
        if fb.sum() > 0 and gap >= 3e-12:
            discriminating += 1
    assert discriminating >= 4, "fewer than 4 ripple cases separate the cutoff rule from the plain formula by 3x the test tolerance"
    small_n = [build(n, xk, yk, True) for n, xk, yk in SMALL]

    outside = []
    for n, xk, yk in [(5, "uniform", "smooth"), (8, "geometric", "smooth"), (11, "halton", "jump")]:
        x = make_x(xk, n)
        y = make_y(yk, x)
        p = Akima1DInterpolator(x, y)
        pt = Akima1DInterpolator(x, y, extrapolate=True)
        assert p.extrapolate is False  # SciPy 1.17: the default is NOT to extrapolate
        q = np.array([x[0] - 0.5, x[0] - 1e-3, x[-1] + 1e-3, x[-1] + 0.75])
        outside.append({
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y], "query": [rp(v) for v in q],
            "scipy_default_is_nan": [bool(np.isnan(v)) for v in p(q)],
            "scipy_extrapolate_true_value": [fm(v) for v in pt(q)],
        })

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_akima.py",
            "scipy": scipy.__version__, "numpy": np.__version__,
            "note": "scipy.interpolate.Akima1DInterpolator (akima + makima); inputs repr of doubles, results 17 significant digits",
        },
        "cases": cases,
        "small_n": small_n,
        "outside": outside,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d small_n, %d outside rows, %d grid points, %d bytes" % (
        os.path.relpath(out_path, root), len(cases), len(small_n), len(outside),
        sum(len(c["grid"]) for c in cases), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
