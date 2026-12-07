#!/usr/bin/env python3
"""Reference values for polynomial barycentric interpolation
(`scirs2_interpolate::advanced::barycentric::BarycentricInterpolator`).

Function: the Runge function f(x) = 1 / (1 + 25 x^2) on [-1, 1].
Node families (n = 5, 11, 21, 41):
    equispaced        numpy.linspace(-1, 1, n)
    chebyshev1        Chebyshev points of the first kind, cos((2 i + 1) pi / (2 n)), ascending
    chebyshev2        Chebyshev extrema, cos(pi i / (n - 1)), ascending
Queries: every node, the midpoints of neighbouring nodes, every node displaced
by 1e-12 (towards the interior of [-1, 1]; alternately to the right / left), every
node displaced by 5e-15 (towards +x, or -x at x = 1), and 61
equispaced points of [-1, 1] (these are not nodes except by coincidence).

Reference numbers:
    scipy   scipy.interpolate.BarycentricInterpolator(x, f(x))(q)   (SciPy 1.17.0)
    d1_scipy  its .derivative(q, der=1)
    exact   the interpolating polynomial through the double-precision nodes and
            values, evaluated with mpmath (1.3.0) at 120 digits from its Newton form
    d1_exact  the derivative of that polynomial (derivative of the Newton-form Horner scheme)
    cond    sum_i |l_i(q)| (|y_i| + |p(q)|) (mpmath).  Rounding errors of relative
            size delta in the barycentric weights or in the terms w_i / (q - x_i)
            change the result by about delta * sum_i |l_i(q)| |y_i - p(q)|
            <= delta * cond, with delta of order n * u (u = 2^-53).  cond is the
            Lebesgue function weighted with the data; it reaches ~1e10 at the ends
            of 41 equispaced nodes.  The tests scale their tolerance with it.
    d1_cond   the same for the first derivative: sum_i |l_i'(q)| (|y_i| + |p(q)|), with
            l_i' from the product rule (mpmath).  p'(q) = sum_i l_i'(q) (y_i - c) for any
            constant c (sum_i l_i' = 0), so relative rounding errors delta in the data or
            in the weights change p'(q) by about delta * d1_cond.

The generator checks that SciPy itself stays within 16 (n + 1) u cond of the exact
polynomial (and of its derivative, within 16 (n + 1) u d1_cond); every Rust result is
judged against ``exact`` and against ``scipy``.  SciPy's ``KroghInterpolator`` is not
stored: the crate has no counterpart.

Writes ``scirs2-interpolate/tests/data/barycentric_reference.json`` (read by
``scirs2-interpolate/tests/barycentric_reference.rs``).  Inputs: repr of doubles
(strings); results: 17 significant digits (strings).  No random numbers.

    python3 scripts/reference_values/gen_interpolate_barycentric.py
"""

import json
import os

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf
from scipy.interpolate import BarycentricInterpolator

mp.dps = 120
U = 2.0 ** -53


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


def runge(x):
    return 1.0 / (1.0 + 25.0 * x * x)


def nodes(kind, n):
    if kind == "equispaced":
        return np.linspace(-1.0, 1.0, n)
    if kind == "chebyshev1":
        return np.sort(np.cos((2.0 * np.arange(n) + 1.0) * np.pi / (2.0 * n)))
    if kind == "chebyshev2":
        return np.sort(np.cos(np.pi * np.arange(n) / (n - 1.0)))
    raise ValueError(kind)


def newton_coeffs(x, y):
    n = len(x)
    c = [mpf(float(v)) for v in y]
    xm = [mpf(float(v)) for v in x]
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            c[i] = (c[i] - c[i - 1]) / (xm[i] - xm[i - j])
    return xm, c


def newton_eval(xm, c, q):
    q = mpf(float(q))
    r = c[-1]
    for i in range(len(c) - 2, -1, -1):
        r = r * (q - xm[i]) + c[i]
    return r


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


def newton_eval_deriv(xm, c, q):
    """Value and first derivative of the Newton form at q (mpmath)."""
    q = mpf(float(q))
    r = c[-1]
    dr = mpf(0)
    for i in range(len(c) - 2, -1, -1):
        dr = r + (q - xm[i]) * dr
        r = r * (q - xm[i]) + c[i]
    return r, dr


def cond_number_d1(xm, ym, q, pval):
    """sum_i |l_i'(q)| (|y_i| + |p(q)|), l_i' by the product rule with prefix / suffix products."""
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


def queries(x):
    n = len(x)
    q = list(x)
    for i in range(n - 1):
        q.append(0.5 * (x[i] + x[i + 1]))
    for i in range(n):
        if x[i] >= 1.0:
            q.append(x[i] - 1e-12)
        elif x[i] <= -1.0:
            q.append(x[i] + 1e-12)
        else:
            q.append(x[i] + (1e-12 if i % 2 == 0 else -1e-12))
    for i in range(n):
        # 5e-15 away: below the 1e-14 absolute radius within which some
        # implementations return the node value unchanged
        q.append(x[i] - 5e-15 if x[i] >= 1.0 else x[i] + 5e-15)
    q += list(np.linspace(-1.0, 1.0, 61))
    return [float(v) for v in q]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "barycentric_reference.json")
    cases = []
    worst_scipy = 0.0
    for kind in ("equispaced", "chebyshev1", "chebyshev2"):
        for n in (5, 11, 21, 41):
            x = nodes(kind, n)
            y = runge(x)
            xm, c = newton_coeffs(x, y)
            ym = [mpf(float(v)) for v in y]
            q = queries(x)
            bi = BarycentricInterpolator(x, y)
            sp = bi(np.array(q))
            sp1 = bi.derivative(np.array(q))
            exact, cond, exact1, cond1 = [], [], [], []
            for qi, si, si1 in zip(q, sp, sp1):
                e, e1 = newton_eval_deriv(xm, c, qi)
                k = cond_number(xm, ym, qi, e)
                k1 = cond_number_d1(xm, ym, qi, e)
                exact.append(float(e))
                cond.append(float(k))
                exact1.append(float(e1))
                cond1.append(float(k1))
                bound1 = 16.0 * (n + 1) * U * max(float(k1), 1.0)
                assert abs(float(si1) - float(e1)) <= bound1, ("d1", kind, n, qi, float(si1), float(e1), bound1)
                bound = 16.0 * (n + 1) * U * max(float(k), 1.0)
                err = abs(float(si) - float(e))
                assert err <= bound, (kind, n, qi, err, bound)
                worst_scipy = max(worst_scipy, err / (n * U * max(float(k), 1.0)))
            cases.append({
                "name": "%s/n%d" % (kind, n),
                "x": [rp(v) for v in x], "y": [rp(v) for v in y],
                "query": [rp(v) for v in q],
                "scipy": [fm(v) for v in sp],
                "exact": [fm(v) for v in exact],
                "cond": ["%.6g" % v for v in cond],
                "d1_scipy": [fm(v) for v in sp1],
                "d1_exact": [fm(v) for v in exact1],
                "d1_cond": ["%.6g" % v for v in cond1],
                "n_nodes_in_queries": n,
            })
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_barycentric.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "note": "Runge function; scipy = BarycentricInterpolator; exact = mpmath Newton form (120 digits); cond = sum |l_i y_i|",
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases, %d queries, %d bytes, scipy worst error = %.2f n u cond" % (
        os.path.relpath(out_path, root), len(cases), sum(len(c["query"]) for c in cases),
        os.path.getsize(out_path), worst_scipy))


if __name__ == "__main__":
    main()
