#!/usr/bin/env python3
# Reference-value generator for scirs2-interpolate cubic splines.
#
# Generated with: SciPy 1.17.0, NumPy 2.4.2 (scipy.interpolate.CubicSpline).
#
# Writes scirs2-interpolate/tests/data/cubic_spline_reference.json, consumed by
# scirs2-interpolate/tests/cubic_spline_reference.rs.
#
# Deterministic: fixed seeds, sorted keys, every float written with 17
# significant digits ('%.17g').  Run from anywhere with plain `python3`:
#
#     python3 scripts/reference_values/gen_interpolate_cubic_spline.py
#
# Boundary conditions covered (keys of the "bc" field):
#   natural            -> bc_type='natural'
#   not-a-knot         -> bc_type='not-a-knot'
#   clamped            -> bc_type=((1, d0), (1, dn))   (first derivatives given)
#   clamped-zero       -> bc_type='clamped'            (SciPy: zero first derivatives)
#   second-derivative  -> bc_type=((2, s0), (2, sn))   (second derivatives given)
#   periodic           -> bc_type='periodic'
#   parabolic-runout   -> end segments are quadratics (s''' = 0 on the first and
#                         last interval).  SciPy has no string for it; the slopes
#                         are obtained from the defining linear system and the
#                         spline is then built by SciPy with bc_type=((1, s_0),
#                         (1, s_{n-1})).  The generator asserts that the leading
#                         (cubic) coefficient of the end pieces vanishes.

import json
import os
import sys

import numpy as np
import scipy
from scipy.interpolate import CubicSpline

EXPECTED_SCIPY = "1.17.0"
EXPECTED_NUMPY = "2.4.2"

CLAMPED_VALUES = (0.7, -1.3)
SECOND_DERIV_VALUES = (2.5, -0.8)

BCS = [
    "natural",
    "not-a-knot",
    "clamped",
    "clamped-zero",
    "second-derivative",
    "periodic",
    "parabolic-runout",
]
SIZES = [2, 3, 4, 5, 10, 50]


def fmt_float(v):
    v = float(v)
    if not np.isfinite(v):
        raise ValueError("non-finite value in reference data")
    s = "%.17g" % v
    # keep it a JSON number that reads back as float
    if "." not in s and "e" not in s and "n" not in s:
        s += ".0"
    return s


def dump(obj):
    if isinstance(obj, dict):
        items = []
        for k in sorted(obj.keys()):
            items.append(json.dumps(k) + ":" + dump(obj[k]))
        return "{" + ",".join(items) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(dump(v) for v in obj) + "]"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, np.integer)):
        return str(int(obj))
    if isinstance(obj, (float, np.floating)):
        return fmt_float(obj)
    if isinstance(obj, str):
        return json.dumps(obj)
    if obj is None:
        return "null"
    raise TypeError(type(obj))


def make_knots(n, kind, rng):
    a, b = -1.25, 2.75
    if kind == "uniform":
        return np.linspace(a, b, n)
    if n == 2:
        return np.array([a, b])
    # non-uniform: random interior gaps with a spread of roughly 1:6
    gaps = rng.uniform(0.25, 1.5, size=n - 1)
    x = np.concatenate([[0.0], np.cumsum(gaps)])
    x = a + (b - a) * x / x[-1]
    x[0], x[-1] = a, b
    return x


def make_data(x, kind, bc, rng):
    if kind == "smooth":
        if bc == "periodic":
            period = x[-1] - x[0]
            t = 2.0 * np.pi * (x - x[0]) / period
            y = np.sin(t) + 0.5 * np.cos(2.0 * t) + 0.25
        else:
            y = np.sin(1.3 * x) + 0.2 * np.exp(0.4 * x)
    else:
        y = rng.uniform(-2.0, 2.0, size=len(x))
    if bc == "periodic":
        y = y.copy()
        y[-1] = y[0]
    return y


def build(x, y, bc):
    if bc == "natural":
        return CubicSpline(x, y, bc_type="natural")
    if bc == "not-a-knot":
        return CubicSpline(x, y, bc_type="not-a-knot")
    if bc == "clamped":
        return CubicSpline(
            x, y, bc_type=((1, CLAMPED_VALUES[0]), (1, CLAMPED_VALUES[1]))
        )
    if bc == "clamped-zero":
        return CubicSpline(x, y, bc_type="clamped")
    if bc == "second-derivative":
        return CubicSpline(
            x, y, bc_type=((2, SECOND_DERIV_VALUES[0]), (2, SECOND_DERIV_VALUES[1]))
        )
    if bc == "periodic":
        return CubicSpline(x, y, bc_type="periodic")
    if bc == "parabolic-runout":
        n = len(x)
        dx = np.diff(x)
        slope = np.diff(y) / dx
        a = np.zeros((n, n))
        rhs = np.zeros(n)
        # s_0 + s_1 = 2 m_0   (cubic coefficient of first piece is zero)
        a[0, 0] = 1.0
        a[0, 1] = 1.0
        rhs[0] = 2.0 * slope[0]
        for i in range(1, n - 1):
            a[i, i - 1] = dx[i]
            a[i, i] = 2.0 * (dx[i - 1] + dx[i])
            a[i, i + 1] = dx[i - 1]
            rhs[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i])
        a[n - 1, n - 2] = 1.0
        a[n - 1, n - 1] = 1.0
        rhs[n - 1] = 2.0 * slope[-1]
        s = np.linalg.solve(a, rhs)
        cs = CubicSpline(x, y, bc_type=((1, s[0]), (1, s[-1])))
        scale = max(1.0, float(np.max(np.abs(cs.c))))
        assert abs(cs.c[0, 0]) <= 1e-12 * scale, cs.c[0, 0]
        assert abs(cs.c[0, -1]) <= 1e-12 * scale, cs.c[0, -1]
        return cs
    raise ValueError(bc)


def eval_grid(x, n):
    per = 5 if n <= 5 else (3 if n <= 10 else 2)
    pts = list(x)
    for i in range(n - 1):
        for k in range(1, per + 1):
            pts.append(x[i] + (x[i + 1] - x[i]) * k / (per + 1.0))
    # a couple of off-centre points very close to knots
    for i in range(1, n - 1):
        h = min(x[i] - x[i - 1], x[i + 1] - x[i])
        pts.append(x[i] - 1e-7 * h)
        pts.append(x[i] + 1e-7 * h)
    return np.array(sorted(pts))


def integral_ranges(x):
    n = len(x)
    h0 = x[1] - x[0]
    hl = x[-1] - x[-2]
    r = [
        (x[0], x[-1]),
        (x[-1], x[0]),  # reversed full range
        (x[0] + 0.3 * h0, x[0] + 0.8 * h0),  # inside one segment
        (x[0] + 0.3 * h0, x[-1] - 0.7 * hl),  # spans all interior knots
        (x[-1] - 0.25 * hl, x[0] + 0.6 * h0),  # reversed, spans knots
        (x[0], x[0] + 0.5 * h0),
        (x[-1] - 0.5 * hl, x[-1]),
        (0.5 * (x[0] + x[-1]), 0.5 * (x[0] + x[-1])),  # empty
    ]
    if n >= 3:
        r.append((x[1], x[-2]))  # exactly knot to knot
        r.append((x[n // 2], x[0] + 0.1 * h0))  # reversed, knot start
        r.append((x[0] + 0.45 * (x[-1] - x[0]), x[n - 2]))
    return r


def case_record(name, x, y, bc, cs):
    n = len(x)
    grid = eval_grid(x, n)
    anti = cs.antiderivative()
    ranges = integral_ranges(x)
    rec = {
        "name": name,
        "bc": bc,
        "x": list(x),
        "y": list(y),
        "grid": list(grid),
        "value": list(cs(grid)),
        "d1": list(cs(grid, 1)),
        "d2": list(cs(grid, 2)),
        "d3": list(cs(grid, 3)),
        "antiderivative": list(anti(grid)),
        "integrals": [[a, b, float(cs.integrate(a, b))] for (a, b) in ranges],
    }
    if bc == "clamped":
        rec["bc_values"] = list(CLAMPED_VALUES)
    elif bc == "clamped-zero":
        rec["bc_values"] = [0.0, 0.0]
    elif bc == "second-derivative":
        rec["bc_values"] = list(SECOND_DERIV_VALUES)
    return rec


def main():
    if scipy.__version__ != EXPECTED_SCIPY or np.__version__ != EXPECTED_NUMPY:
        sys.stderr.write(
            "warning: generated with SciPy %s / NumPy %s, expected %s / %s\n"
            % (scipy.__version__, np.__version__, EXPECTED_SCIPY, EXPECTED_NUMPY)
        )

    cases = []
    seed = 20261206
    for bc in BCS:
        for n in SIZES:
            if bc == "parabolic-runout" and n < 3:
                continue  # both end rows coincide: singular
            for knots in ("uniform", "nonuniform"):
                for data in ("smooth", "random"):
                    rng = np.random.default_rng(seed)
                    seed += 1
                    x = make_knots(n, knots, rng)
                    y = make_data(x, data, bc, rng)
                    cs = build(x, y, bc)
                    name = "%s/n%d/%s/%s" % (bc, n, knots, data)
                    cases.append(case_record(name, x, y, bc, cs))

    # Periodic tolerance cases.  SciPy accepts y[-1] == y[0] within
    # np.allclose(rtol=1e-15, atol=1e-15) and rejects anything else.
    x = np.linspace(0.0, 3.0, 6)
    y = np.array([1.0, 0.3, -0.4, 0.8, -1.1, 1.0])
    y_in = y.copy()
    y_in[-1] = np.nextafter(1.0, 2.0)  # 1 ulp off: accepted by SciPy
    cs_in = CubicSpline(x, y_in, bc_type="periodic")
    cases.append(case_record("periodic/tolerance-inside", x, y_in, "periodic", cs_in))

    error_cases = []
    for off in (1e-12, 1e-9, 5e-15):
        y_out = y.copy()
        y_out[-1] = 1.0 + off
        try:
            CubicSpline(x, y_out, bc_type="periodic")
            raise AssertionError("SciPy unexpectedly accepted offset %g" % off)
        except ValueError:
            pass
        error_cases.append(
            {"name": "periodic/offset-%g" % off, "bc": "periodic", "x": list(x),
             "y": list(y_out)}
        )

    # Extrapolation behaviour of SciPy (default extrapolate=None): end
    # polynomials for non-periodic BCs, wrap-around for periodic.
    xe = np.linspace(0.0, 2.0, 5)
    ye = np.array([0.2, 1.1, -0.3, 0.6, 0.2])
    qs = [-0.5, -0.1, 2.1, 2.5]
    extrap = []
    for bc in ("natural", "not-a-knot", "periodic"):
        cs = CubicSpline(xe, ye, bc_type=bc)
        extrap.append({"bc": bc, "x": list(xe), "y": list(ye), "query": qs,
                       "value": list(cs(np.array(qs)))})

    out = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_cubic_spline.py",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clamped_values": list(CLAMPED_VALUES),
            "second_derivative_values": list(SECOND_DERIV_VALUES),
        },
        "cases": cases,
        "error_cases": error_cases,
        "extrapolation": extrap,
    }

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    path = os.path.join(root, "scirs2-interpolate", "tests", "data",
                        "cubic_spline_reference.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = dump(out)
    # one case per line for reviewable diffs
    text = text.replace(',{"antiderivative"', ',\n{"antiderivative"')
    with open(path, "w") as f:
        f.write(text)
        f.write("\n")
    print("wrote %d cases (%d error cases) to %s (%d bytes)"
          % (len(cases), len(error_cases), path, len(text)))


if __name__ == "__main__":
    main()
