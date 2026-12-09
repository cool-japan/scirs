#!/usr/bin/env python3
"""Reference values for 1-D linear interpolation (`scirs2_interpolate::interp1d`).

SciPy 1.17.0 / NumPy 2.4.2 calls used:

    numpy.interp(xq, x, y)                                  inside the data range
    scipy.interpolate.interp1d(x, y, kind='linear')(xq)     inside the data range
    scipy.interpolate.interp1d(..., fill_value='extrapolate')   outside the range
    numpy.interp                                            outside: clamps to y[0] / y[-1]

The generator asserts that numpy.interp and interp1d agree to 1 ulp-level
(2e-16 relative) inside the range, so one number per query is stored.

Abscissae: uniform, Halton (base 2) and a geometric grid (ratio 1.15);
ordinates: smooth, a jump, a flat segment.  No random numbers.

Writes ``scirs2-interpolate/tests/data/linear_1d_reference.json`` (read by
``scirs2-interpolate/tests/linear_1d_reference.rs``).  Every input is written as
the ``repr`` of a double (string) and every result with 17 significant digits
(string).  Usage (from anywhere):

    python3 scripts/reference_values/gen_interpolate_linear_1d.py
"""

import json
import os

import numpy as np
import scipy
from scipy.interpolate import interp1d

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
    raise ValueError(kind)


def make_grid(x):
    n = len(x)
    fracs = (0.25, 0.5, 0.75) if n <= 10 else (0.5,)
    pts = list(x)
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        for f in fracs:
            pts.append(x[i] + h * f)
        if i > 0:
            pts.append(x[i] - 1e-9 * h)
            pts.append(x[i] + 1e-9 * h)
    pts = sorted(set(float(p) for p in pts))
    return np.array([p for p in pts if x[0] <= p <= x[-1]])


CASES = [
    (2, "uniform", "smooth"),
    (3, "uniform", "smooth"), (3, "halton", "jump"),
    (5, "uniform", "smooth"), (5, "halton", "jump"), (5, "geometric", "flat"),
    (10, "uniform", "smooth"), (10, "uniform", "jump"), (10, "uniform", "flat"),
    (10, "halton", "smooth"), (10, "halton", "jump"), (10, "halton", "flat"),
    (10, "geometric", "smooth"), (10, "geometric", "jump"), (10, "geometric", "flat"),
    (25, "uniform", "smooth"), (25, "halton", "flat"), (25, "geometric", "jump"),
    (40, "uniform", "smooth"), (40, "halton", "jump"), (40, "geometric", "smooth"),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "linear_1d_reference.json")
    cases = []
    worst_gap = 0.0
    for n, xk, yk in CASES:
        x = make_x(xk, n)
        y = make_y(yk, x)
        g = make_grid(x)
        v_np = np.interp(g, x, y)
        v_sp = interp1d(x, y, kind="linear")(g)
        gap = float(np.max(np.abs(v_np - v_sp)) / max(1.0, np.max(np.abs(y))))
        worst_gap = max(worst_gap, gap)
        assert gap < 4e-16, gap
        cases.append({
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y],
            "grid": [rp(v) for v in g], "value": [fm(v) for v in v_sp],
        })

    # Outside the data range.
    outside = []
    for n, xk, yk in [(2, "uniform", "smooth"), (6, "uniform", "smooth"), (7, "geometric", "jump"), (9, "halton", "smooth")]:
        x = make_x(xk, n)
        y = make_y(yk, x)
        q = np.array([x[0] - 0.5, x[0] - 1e-3, x[-1] + 1e-3, x[-1] + 0.75])
        ex = interp1d(x, y, kind="linear", fill_value="extrapolate")(q)
        try:
            interp1d(x, y, kind="linear")(q)
            default = "ok"
        except ValueError:
            default = "ValueError"
        outside.append({
            "name": "n%d/%s/%s" % (n, xk, yk),
            "x": [rp(v) for v in x], "y": [rp(v) for v in y], "query": [rp(v) for v in q],
            "scipy_default": default,
            "scipy_extrapolate": [fm(v) for v in ex],
            "numpy_clamp": [fm(v) for v in np.interp(q, x, y)],
        })

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_linear_1d.py",
            "scipy": scipy.__version__, "numpy": np.__version__,
            "note": "inputs: repr of doubles; results: 17 significant digits; value = scipy interp1d(kind='linear') == numpy.interp",
        },
        "cases": cases,
        "outside": outside,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d outside rows, %d queries, %d bytes, numpy-vs-scipy gap %.1e" % (
        os.path.relpath(out_path, root), len(cases), len(outside),
        sum(len(c["grid"]) for c in cases), os.path.getsize(out_path), worst_gap))


if __name__ == "__main__":
    main()
