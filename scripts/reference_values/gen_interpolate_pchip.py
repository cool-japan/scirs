#!/usr/bin/env python3
"""Reference values for PCHIP (`scirs2_interpolate::interp1d::pchip`).

SciPy 1.17.0 / NumPy 2.4.2:  scipy.interpolate.PchipInterpolator(x, y)
(default ``extrapolate=None``, which SciPy treats as polynomial extrapolation
from the end pieces; ``extrapolate=False`` gives NaN).

Stored per case: values, first and second derivative on a grid made of the
knots, quarter points (n <= 16) or midpoints, and points 1e-9 h either side of
interior knots; definite integrals over several ranges (full range, reversed,
inside one interval, spanning knots, knot to knot).  At a knot the derivatives
are those of SciPy's PPoly, i.e. of the piece to the right (the last knot uses
the last piece).

Abscissae: uniform, Halton (base 2), geometric (ratio 1.15).  Ordinates:
smooth, jump, flat (plateau of equal values), monotone, stair (monotone with a
plateau), tiny (smooth data scaled by 1e-18).  Deterministic, no random numbers.

Writes ``scirs2-interpolate/tests/data/pchip_reference.json`` (read by
``scirs2-interpolate/tests/pchip_reference.rs``).  Inputs: repr of doubles
(strings); results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_pchip.py
"""

import json
import os

import numpy as np
import scipy
from scipy.interpolate import PchipInterpolator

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
    if kind == "tiny":
        return 1e-18 * smooth  # all chord slopes far below machine epsilon
    mono = 0.1 * x + np.exp(0.5 * x)
    if kind == "monotone":
        return mono
    if kind == "stair":
        y = mono.copy()
        lo, hi = n // 3, (2 * n) // 3
        y[lo:hi + 1] = y[lo]
        return y
    raise ValueError(kind)


def make_grid(x):
    n = len(x)
    fracs = (0.25, 0.5, 0.75) if n <= 16 else (0.5,)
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


CASES = [
    (2, "uniform", "smooth"), (2, "uniform", "stair"),
    (3, "uniform", "smooth"), (3, "halton", "monotone"), (3, "uniform", "flat"),
    (4, "uniform", "smooth"), (4, "geometric", "jump"), (4, "halton", "stair"),
]
for xk, yks in (
    ("uniform", ("smooth", "jump", "flat", "monotone", "stair")),
    ("halton", ("smooth", "jump", "flat", "monotone")),
    ("geometric", ("smooth", "monotone", "flat", "stair")),
):
    for n in (5, 9, 16):
        for yk in yks:
            if n == 9 and yk in ("monotone",) and xk != "uniform":
                continue
            CASES.append((n, xk, yk))
for xk in ("uniform", "halton", "geometric"):
    CASES.append((40, xk, "smooth"))
CASES.append((40, "uniform", "stair"))
CASES.append((40, "halton", "jump"))
CASES += [(9, "uniform", "tiny"), (9, "halton", "tiny")]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "pchip_reference.json")
    cases = []
    for n, xk, yk in CASES:
        x = make_x(xk, n)
        y = make_y(yk, x)
        p = PchipInterpolator(x, y)
        g = make_grid(x)
        cases.append({
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y],
            "grid": [rp(v) for v in g],
            "value": [fm(v) for v in p(g)],
            "d1": [fm(v) for v in p(g, 1)],
            "d2": [fm(v) for v in p(g, 2)],
            "integrals": [[rp(a), rp(b), fm(p.integrate(a, b))] for a, b in ranges(x)],
        })

    outside = []
    for n, xk, yk in [(2, "uniform", "smooth"), (5, "uniform", "monotone"), (8, "geometric", "smooth"), (11, "halton", "jump")]:
        x = make_x(xk, n)
        y = make_y(yk, x)
        p = PchipInterpolator(x, y)
        pf = PchipInterpolator(x, y, extrapolate=False)
        assert p.extrapolate is True  # SciPy 1.17: PchipInterpolator extrapolates by default
        q = np.array([x[0] - 0.5, x[0] - 1e-3, x[-1] + 1e-3, x[-1] + 0.75])
        outside.append({
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y], "query": [rp(v) for v in q],
            "scipy_default_value": [fm(v) for v in p(q)],
            "scipy_default_d1": [fm(v) for v in p(q, 1)],
            "scipy_extrapolate_false_is_nan": [bool(np.isnan(v)) for v in pf(q)],
        })

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_pchip.py",
            "scipy": scipy.__version__, "numpy": np.__version__,
            "note": "scipy.interpolate.PchipInterpolator; inputs repr of doubles, results 17 significant digits",
        },
        "cases": cases,
        "outside": outside,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d outside rows, %d grid points, %d bytes" % (
        os.path.relpath(out_path, root), len(cases), len(outside),
        sum(len(c["grid"]) for c in cases), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
