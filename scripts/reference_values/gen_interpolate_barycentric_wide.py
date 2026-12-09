#!/usr/bin/env python3
"""Reference values for `BarycentricInterpolator` on nodes of extreme range / clustering
and data of extreme magnitude (review finding: +-inf / NaN returned with `Ok`).

Cases (deterministic, no random numbers):
    uniform      nodes -1e6 + 2e6 i / (n - 1), n = 5, 6, 8, 11, 39, 58
    cluster      nodes -1e6 + cumulative gaps 10^(-9 + (5 i mod 13)) (gaps 1e-9 ... 1e3;
                 the last node is moved onto 1e6 - 0.5 n if the sum would pass 1e6),
                 n = 5, 6, 8, 13
    gap1e-300    nodes 1e-300 i, n = 5, 8;   gap1e-310 (subnormal gap) n = 5, 8;
                 gap5e-324 (the smallest subnormal) n = 5, 8
Data families: alt1e6 (+-1e6 alternating), zero_one, cubes (1e-3 i^3), huge (1e300
cos(1.3 i + 0.2)), tiny (1e-300 cos(1.3 i + 0.2)), ramp1e6 (1e6 (1 - 1e-15 i)).
Queries: every node, midpoints, the points node +- 1e-3 (relative to the node spacing),
the point lo + 0.04810678 (hi - lo), and one point 5 % of the span outside each end.

Reference numbers (mpmath 1.3.0, 250 digits, from the Newton form of the interpolating
polynomial through the double-precision nodes and values):
    exact / d1_exact   value and first derivative; stored as the repr of a float, or the
                       string "overflow" where the true value exceeds the double range
                       (the Rust code must then return an error, never a non-finite Ok)
    cond / d1_cond     sum_i |l_i(q)| (|y_i| + |p(q)|) / max|y| and its derivative analogue
                       sum_i |l_i'(q)| (|y_i| + |p(q)|) (x_n - x_0) / max|y| (as in
                       gen_interpolate_barycentric.py, but divided by the data scale so that
                       the number stays finite for data of size 1e300), "%.6g" strings

Writes ``scirs2-interpolate/tests/data/barycentric_wide_reference.json`` (read by
``scirs2-interpolate/tests/barycentric_wide_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_barycentric_wide.py
"""

import json
import math
import os
import sys

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf

mp.dps = 250
FMAX = mpf(sys.float_info.max)


def rp(v):
    return repr(float(v))


def newton_coeffs(x, y):
    n = len(x)
    c = [mpf(float(v)) for v in y]
    xm = [mpf(float(v)) for v in x]
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            c[i] = (c[i] - c[i - 1]) / (xm[i] - xm[i - j])
    return xm, c


def newton_eval_deriv(xm, c, q):
    q = mpf(float(q))
    r = c[-1]
    dr = mpf(0)
    for i in range(len(c) - 2, -1, -1):
        dr = r + (q - xm[i]) * dr
        r = r * (q - xm[i]) + c[i]
    return r, dr


def cond_number(xm, ym, q, pval):
    q = mpf(float(q))
    n = len(xm)
    total = mpf(0)
    for i in range(n):
        li = mpf(1)
        for j in range(n):
            if j != i:
                li *= (q - xm[j]) / (xm[i] - xm[j])
        total += abs(li) * (abs(ym[i]) + abs(pval))
    return total


def cond_number_d1(xm, ym, q, pval):
    q = mpf(float(q))
    n = len(xm)
    total = mpf(0)
    for i in range(n):
        others = [k for k in range(n) if k != i]
        f = [(q - xm[k]) / (xm[i] - xm[k]) for k in others]
        m = len(f)
        pre = [mpf(1)] * (m + 1)
        for t in range(m):
            pre[t + 1] = pre[t] * f[t]
        suf = [mpf(1)] * (m + 1)
        for t in range(m - 1, -1, -1):
            suf[t] = suf[t + 1] * f[t]
        dli = mpf(0)
        for t, k in enumerate(others):
            dli += pre[t] * suf[t + 1] / (xm[i] - xm[k])
        total += abs(dli) * (abs(ym[i]) + abs(pval))
    return total


def nodes(kind, n):
    if kind == "uniform":
        return [-1e6 + 2e6 * i / (n - 1) for i in range(n)]
    if kind == "cluster":
        x = [-1e6]
        for i in range(1, n):
            x.append(x[-1] + 10.0 ** (-9 + (5 * i) % 13))
        if x[-1] > 1e6:
            x[-1] = 1e6 - 0.5 * n
        return x
    h = {"gap1e-300": 1e-300, "gap1e-310": 1e-310, "gap5e-324": 5e-324}[kind]
    return [h * i for i in range(n)]


def values(kind, n):
    if kind == "alt1e6":
        return [1e6 if i % 2 == 0 else -1e6 for i in range(n)]
    if kind == "zero_one":
        return [float(i % 2 == 0 or i % 3 == 0) for i in range(n)]
    if kind == "cubes":
        return [1e-3 * i ** 3 for i in range(n)]
    if kind == "huge":
        return [1e300 * math.cos(1.3 * i + 0.2) for i in range(n)]
    if kind == "tiny":
        return [1e-300 * math.cos(1.3 * i + 0.2) for i in range(n)]
    if kind == "ramp1e6":
        return [1e6 * (1.0 - 1e-15 * i) for i in range(n)]
    raise ValueError(kind)


def queries(x):
    n = len(x)
    lo, hi = x[0], x[-1]
    span = hi - lo
    q = list(x)
    for i in range(n - 1):
        q.append(0.5 * (x[i] + x[i + 1]))
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        q.append(x[i] + 1e-3 * h)
        q.append(x[i + 1] - 1e-3 * h)
    if n > 20:
        # keep the exact (O(n^2) per query) evaluation affordable: every 5th node / midpoint
        q = q[:n][::5] + q[n:2 * n - 1][::5] + q[2 * n - 1:][:0]
    q.append(lo + 0.04810678 * span)
    q.append(lo - 0.05 * span)
    q.append(hi + 0.05 * span)
    out = []
    for v in q:
        if v not in out:
            out.append(float(v))
    return out


def store(v):
    if abs(v) > FMAX:
        return "overflow"
    return rp(v)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "barycentric_wide_reference.json")
    specs = []
    for n in (5, 6, 8, 11, 39, 58):
        specs.append(("uniform", n))
    for n in (5, 6, 8, 13):
        specs.append(("cluster", n))
    for kind in ("gap1e-300", "gap1e-310", "gap5e-324"):
        for n in (5, 8):
            specs.append((kind, n))
    cases = []
    n_overflow = 0
    for kind, n in specs:
        x = nodes(kind, n)
        assert all(x[i] < x[i + 1] for i in range(n - 1)), (kind, n)
        fams = ("alt1e6", "zero_one", "cubes", "huge", "tiny", "ramp1e6")
        if n > 20:
            fams = ("alt1e6", "zero_one", "huge")
        for fam in fams:
            y = values(fam, n)
            xm, c = newton_coeffs(x, y)
            ym = [mpf(v) for v in y]
            q = queries(x)
            ymax = max(abs(mpf(v)) for v in y)
            span = mpf(x[-1]) - mpf(x[0])
            exact, d1, cond, cond1 = [], [], [], []
            for qi in q:
                e, e1 = newton_eval_deriv(xm, c, qi)
                exact.append(store(e))
                d1.append(store(e1))
                n_overflow += (exact[-1] == "overflow") + (d1[-1] == "overflow")
                cond.append("%.6g" % float(cond_number(xm, ym, qi, e) / ymax))
                cond1.append("%.6g" % float(cond_number_d1(xm, ym, qi, e) * span / ymax))
            cases.append({
                "name": "%s/n%d/%s" % (kind, n, fam),
                "x": [rp(v) for v in x], "y": [rp(v) for v in y],
                "query": [rp(v) for v in q],
                "exact": exact, "cond": cond, "d1_exact": d1, "d1_cond": cond1,
            })
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_barycentric_wide.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "note": "exact = mpmath Newton form (250 digits); 'overflow' = |value| > f64::MAX",
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d queries, %d overflow references, %d bytes" % (
        os.path.relpath(out_path, root), len(cases), sum(len(c["query"]) for c in cases),
        n_overflow, os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
