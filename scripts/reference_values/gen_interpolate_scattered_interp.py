#!/usr/bin/env python3
"""Reference values for `scirs2_interpolate::interpnd::ScatteredInterpolator`.

SciPy 1.17.0 / NumPy 2.4.2.  Points: Halton sequences (general position), values: closed form.

* ``nearest`` - ``scipy.interpolate.NearestNDInterpolator(points, values)``;
* ``idw``     - Shepard's inverse distance weighting ``sum w_i v_i / sum w_i``, ``w_i = d_i^-p``,
  computed with NumPy in float64 and with mpmath (50 digits; the generator asserts they agree);
* ``rbf``     - ``scipy.interpolate.RBFInterpolator(points, values, kernel=..., epsilon=eps,
  degree=...)`` with the SciPy convention (``eps`` multiplies the distance): gaussian
  ``exp(-(eps r)^2)`` degree -1, inverse_multiquadric degree -1, multiquadric degree 1,
  thin_plate_spline degree 1 -- the Rust ``RBFType`` kernels with the polynomial parts of
  ``rbf_interpolation::ScatteredRbf`` (see ``gen_interpolate_rbf.py``).  The 2-norm condition
  number of the augmented system (NumPy) is stored; the Rust test scales its tolerance by it.

Per case: points, values, queries (inside the bounding box of the points and outside), the
SciPy / NumPy result at every query (``extrap``: the method evaluated as it is) and at the
queries clamped to the bounding box (``clamp``, outside queries only).

Writes ``scirs2-interpolate/tests/data/scattered_interp_reference.json`` (read by
``scirs2-interpolate/tests/scattered_interp_reference.rs``).  Inputs: repr of doubles (strings);
results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_scattered_interp.py
"""

import json
import os

import mpmath as mp
import numpy as np
import scipy
from scipy.interpolate import NearestNDInterpolator, RBFInterpolator

PRIMES = [2, 3, 5, 7]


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


def func(p):
    s = 1.0
    prod = 0.5
    for a in range(p.shape[1]):
        s = s + (0.3 + 0.1 * a) * np.sin(1.3 * p[:, a] + 0.2 * a)
        prod = prod * np.cos(0.7 * p[:, a] + 0.1 * (a + 1))
    return s + prod


def idw_np(points, values, q, power):
    out = []
    for x in q:
        d = np.sqrt(((points - x) ** 2).sum(axis=1))
        if np.any(d == 0.0):
            out.append(values[np.argmin(d)])
            continue
        w = d ** (-power)
        out.append((w * values).sum() / w.sum())
    return np.array(out)


def idw_mp(points, values, q, power):
    mp.mp.dps = 50
    out = []
    for x in q:
        num = mp.mpf(0)
        den = mp.mpf(0)
        for p, v in zip(points, values):
            d = mp.sqrt(sum((mp.mpf(float(a)) - mp.mpf(float(b))) ** 2 for a, b in zip(p, x)))
            if d == 0:
                num, den = mp.mpf(float(v)), mp.mpf(1)
                break
            w = d ** (-power)
            num += w * mp.mpf(float(v))
            den += w
        out.append(float(num / den))
    return np.array(out)


def rbf_condition(points, kernel, eps, degree):
    n, d = points.shape
    r = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)) * eps
    if kernel == "gaussian":
        k = np.exp(-(r ** 2))
    elif kernel == "inverse_multiquadric":
        k = 1.0 / np.sqrt(1.0 + r ** 2)
    elif kernel == "multiquadric":
        k = -np.sqrt(1.0 + r ** 2)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(r > 0, r ** 2 * np.log(r), 0.0)
    if degree < 0:
        return float(np.linalg.cond(k))
    p = np.hstack([np.ones((n, 1)), points])
    m = p.shape[1]
    a = np.zeros((n + m, n + m))
    a[:n, :n] = k
    a[:n, n:] = p
    a[n:, :n] = p.T
    return float(np.linalg.cond(a))


def make_case(name, d, n, nq):
    pts = np.array([[halton(i + 1, PRIMES[a]) for a in range(d)] for i in range(n)])
    vals = func(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = hi - lo
    q_in = np.array([[lo[a] + span[a] * halton(i + 3, PRIMES[(a + 1) % 4]) for a in range(d)] for i in range(nq)])
    # exact hits and bounding-box corners
    hits = pts[[0, n // 2, n - 1]]
    corners = np.array([lo, hi])
    q_out = []
    for a in range(d):
        for pos in (lo[a] - 0.3 * span[a], hi[a] + 0.45 * span[a]):
            row = lo + 0.5 * span
            row[a] = pos
            q_out.append(row)
    q_out.append(lo - 0.2 * span)
    q_out.append(hi + 0.7 * span)
    q_out.append(np.where(np.arange(d) % 2 == 0, lo - 0.1 * span, hi + 0.15 * span))
    q = np.vstack([q_in, hits, corners, np.array(q_out)])
    oob = np.any((q < lo) | (q > hi), axis=1)
    clamped = np.clip(q[oob], lo, hi)
    case = {
        "name": name,
        "points": [[rp(v) for v in row] for row in pts],
        "values": [rp(v) for v in vals],
        "queries": [[rp(v) for v in row] for row in q],
        "methods": {},
    }

    nn = NearestNDInterpolator(pts, vals)
    case["methods"]["nearest"] = {"extrap": [fm(v) for v in nn(q)], "clamp": [fm(v) for v in nn(clamped)]}

    for power in (1.0, 2.0, 3.0):
        e = idw_np(pts, vals, q, power)
        c = idw_np(pts, vals, clamped, power)
        if power == 2.0:
            em = idw_mp(pts, vals, q, power)
            assert np.max(np.abs(e - em)) < 1e-13
        case["methods"]["idw_p%g" % power] = {
            "power": rp(power),
            "extrap": [fm(v) for v in e],
            "clamp": [fm(v) for v in c],
        }

    for kernel, degree in (("gaussian", -1), ("inverse_multiquadric", -1), ("multiquadric", 1), ("thin_plate_spline", 1)):
        for eps in (2.0, 4.0):
            r = RBFInterpolator(pts, vals, kernel=kernel, epsilon=eps, degree=degree)
            case["methods"]["rbf_%s_e%g" % (kernel, eps)] = {
                "kernel": kernel,
                "epsilon": rp(eps),
                "condition": "%.6g" % rbf_condition(pts, kernel, eps, degree),
                "extrap": [fm(v) for v in r(q)],
                "clamp": [fm(v) for v in r(clamped)],
            }
    return case


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "scattered_interp_reference.json")
    cases = [make_case("halton_2d_30", 2, 30, 25), make_case("halton_3d_40", 3, 40, 20)]
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_scattered_interp.py",
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "note": "NearestNDInterpolator, Shepard IDW (numpy + mpmath), RBFInterpolator",
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d bytes" % (os.path.relpath(out_path, root), len(cases), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
