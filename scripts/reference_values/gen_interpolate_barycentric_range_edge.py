#!/usr/bin/env python3
"""Reference values for `BarycentricInterpolator` at the edges of the double range
(review findings of the final verification pass, 2026-12-08):

  * `evaluate` returned `Overflow` "(the polynomial value does as well)" although the value
    is representable: x = [0, 1e-300], y = [0, 1e-300] at 1e10 (true 1e10);
    x = [-1.7e308, 1.7e308], y = [0, 1] at 0 (true 0.5); x = [1, 2, 3], y = [1, 1, 1] at 1e308
    (true 1);
  * accuracy family: n = 4, three nodes 1e-9 * range apart plus one far node,
    y = exp(x / 1e6): the evaluation lost about 20x more than the old second form.

Cases (deterministic, no random numbers; Halton points in base 2):
  review/*      the three reproducers above (more queries on the same nodes)
  family/*      clustered nodes: [-1e6, -999999.998, -999999.996, 1e6] with y = exp(x / 1e6)
                (`math.exp`), with y alternating +-1e6, with y = 1 + x / 1e6, the mirrored
                cluster [-1e6, 999999.996, 999999.998, 1e6] with exp data, and n = 5 with a
                cluster of four nodes 1e-6 apart, y = cos(x / 1e6); queries: the review's point
                386751.53419297864 and 40 Halton points of [-1e6, 1e6]
  extrap/*      nodes 0, 1, 2, 3 with cubes, squares, a line and a constant; queries +-2^j far
                outside (j up to 1023) and +-f64::MAX
  span/*        node spans near and above f64::MAX (x = +-1.7e308 and similar), linear data
  top/*         constant / linear / quadratic data of size up to f64::MAX
  zero/*        sin(3x) on 11 equispaced / Chebyshev nodes of [-1, 1] (and scaled by 1e300 /
                1e-300): queries at and next to the zero crossings, inside the range, and in
                moderate extrapolation (up to 100): the refusal rule must not refuse there
  local/*       order < n - 1 (the polynomial through the order + 1 nodes nearest to q; ties: the
                smaller node), nodes near +-1.7e308 and nodes 1e-300 apart

Reference numbers (mpmath 1.3.0, 2500 digits; the Lagrange form of the interpolating
polynomial through the double-precision nodes and values):
    exact / d1_exact   p(q) and p'(q), the repr of the correctly rounded double, or "overflow"
                       where |value| >= 2^1024 (1 - 2^-54) (the Rust call must then return
                       `InterpolateError::Overflow`)
    exact_log2         log2 |p(q)|  (d1_exact_log2: log2 |p'(q)|)
    cond_log2          log2 sum_j |l_j(q) y_j|   (d1_cond_log2: sum_j |l_j'(q) y_j|)
    lebesgue_log2      log2 sum_j |l_j(q)|
    class / d1_class   expected outcome of evaluate / derivative under the documented rule
                       (see `outcome`): "value", "overflow", "refused" (NumericalInstability:
                       the first-formula error bound B = (3n+4) u min_c sum_j |l_j| |y_j - c|,
                       resp. B' = (4n+6) u * d1_first, exceeds both |p| and the data scale
                       max|y|, resp. max|y| / (smallest node gap)), or "excluded" (within a
                       factor 4 of the threshold: not checked)
    med_log2           log2 min_c sum_j |l_j(q)| |y_j - c| (c over the data values; the
                       minimiser is a weighted median of y with weights |l_j(q)|)
                       (d1_med_log2: the same with |l_j'(q)|)
    d1_first_log2      log2 min_c sum_j |l_j(q)| (|sum_{k != j} 1/(q - x_k)| +
                       sum_k |1/(q - x_k)|) |y_j - c|: the rounding-error size of the derivative
                       of the first formula, p'(q) = sum_j l_j(q) (y_j - c) sum_{k != j}
                       1 / (q - x_k) (the inner sum can cancel; 0 at a node)
("-inf" for 0).

Writes ``scirs2-interpolate/tests/data/barycentric_range_edge_reference.json`` (read by
``scirs2-interpolate/tests/barycentric_range_edge_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_barycentric_range_edge.py
"""

import json
import math
import os
import sys

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf

mp.dps = 2500
OVERFLOW = mpf(2) ** 1024 * (1 - mpf(2) ** -54)
FMAX = sys.float_info.max
U3 = mpf(2) ** -53


def rp(v):
    return repr(float(v))


def classify(v):
    if abs(v) >= OVERFLOW:
        return "overflow"
    return repr(float(v))


def log2_of(v):
    if v == 0:
        return "-inf"
    return "%.6f" % float(mpmath.log(abs(v), 2))


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def window(x, q, order):
    """indices of the order + 1 nodes nearest to q (sorted x; ties: the smaller node)"""
    n = len(x)
    k = min(order + 1, n)
    if k >= n:
        return list(range(n))
    xm = [mpf(v) for v in x]
    qm = mpf(q)
    lo = 0
    while lo < n and xm[lo] <= qm:
        lo += 1
    l, r = lo, lo
    while r - l < k:
        if l == 0:
            r += 1
        elif r == n or abs(qm - xm[l - 1]) <= abs(xm[r] - qm):
            l -= 1
        else:
            r += 1
    return list(range(l, r))


def lagrange(x, y, q):
    """(p, p', [l_j], [l_j']) exactly"""
    xm = [mpf(v) for v in x]
    ym = [mpf(v) for v in y]
    qm = mpf(q)
    n = len(xm)
    ls, dls = [], []
    for i in range(n):
        li = mpf(1)
        for j in range(n):
            if j != i:
                li *= (qm - xm[j]) / (xm[i] - xm[j])
        dli = mpf(0)
        for m in range(n):
            if m == i:
                continue
            term = 1 / (xm[i] - xm[m])
            for j in range(n):
                if j != i and j != m:
                    term *= (qm - xm[j]) / (xm[i] - xm[j])
            dli += term
        ls.append(li)
        dls.append(dli)
    p = sum(ls[i] * ym[i] for i in range(n))
    dp = sum(dls[i] * ym[i] for i in range(n))
    return p, dp, ls, dls, ym


def med_cond(weights, ym):
    return min(sum(abs(w) * abs(yj - c) for w, yj in zip(weights, ym)) for c in ym)


def d1_first_cond(x, q, ls, ym):
    """min_c sum_j |l_j| (|sum_{k != j} 1/(q - x_k)| + sum_k |1/(q - x_k)|) |y_j - c|: the size
    of the rounding errors of the derivative of the first formula,
    p' = sum_j l_j (y_j - c) sum_{k != j} 1 / (q - x_k) (0 at a node: not used there)"""
    qm = mpf(q)
    s = [qm - mpf(v) for v in x]
    if any(v == 0 for v in s):
        return mpf(0)
    inv = [1 / v for v in s]
    tot = sum(abs(v) for v in inv)
    l1 = sum(inv)
    wts = [abs(ls[j]) * (abs(l1 - inv[j]) + tot) for j in range(len(x))]
    return med_cond(wts, ym)


def case(name, x, y, queries, order=None):
    n = len(x)
    order = n - 1 if order is None else order
    order_x = sorted(range(n), key=lambda i: x[i])
    xs = [x[i] for i in order_x]
    ys = [y[i] for i in order_x]
    rec = {"name": name, "x": [rp(v) for v in x], "y": [rp(v) for v in y], "order": order,
           "query": [], "exact": [], "d1_exact": [], "exact_log2": [], "d1_exact_log2": [],
           "cond_log2": [], "d1_cond_log2": [],
           "lebesgue_log2": [], "med_log2": [], "d1_med_log2": [], "d1_first_log2": [],
           "class": [], "d1_class": []}
    for q in queries:
        idx = window(xs, q, order)
        wx = [xs[i] for i in idx]
        wy = [ys[i] for i in idx]
        p, dp, ls, dls, ym = lagrange(wx, wy, q)
        rec["query"].append(rp(q))
        rec["exact"].append(classify(p))
        rec["d1_exact"].append(classify(dp))
        rec["exact_log2"].append(log2_of(p))
        rec["d1_exact_log2"].append(log2_of(dp))
        rec["cond_log2"].append(log2_of(sum(abs(l * v) for l, v in zip(ls, ym))))
        rec["d1_cond_log2"].append(log2_of(sum(abs(l * v) for l, v in zip(dls, ym))))
        rec["lebesgue_log2"].append(log2_of(sum(abs(l) for l in ls)))
        rec["med_log2"].append(log2_of(med_cond(ls, ym)))
        rec["d1_med_log2"].append(log2_of(med_cond(dls, ym)))
        rec["d1_first_log2"].append(log2_of(d1_first_cond(wx, q, ls, ym)))
        lam = sum(abs(l) for l in ls)
        ymax = max(abs(v) for v in ym)
        gaps = [mpf(wx[i + 1]) - mpf(wx[i]) for i in range(len(wx) - 1)]
        at_node = any(mpf(v) == mpf(q) for v in wx)
        bound = U3 * (3 * len(wx) + 4) * med_cond(ls, ym)
        rec["class"].append(outcome(p, bound, ymax, lam, False))
        d1_bound = U3 * (4 * len(wx) + 6) * d1_first_cond(wx, q, ls, ym)
        d1_scale = ymax / min(gaps) if gaps else None
        rec["d1_class"].append(outcome(dp, d1_bound, d1_scale, lam, at_node or d1_scale is None))
    return rec


def outcome(v, bound, scale, lam, never_refused):
    """The outcome class of the documented rule: "refused" when the first formula is used
    (Lebesgue function > 2^10) and its error bound exceeds both |v| and the data scale,
    "overflow" when the value is out of range otherwise, else "value".  Where the decisive
    ratio min(bound / |v|, bound / scale) lies within a factor 4 of 1 (or the Lebesgue
    function within a factor 2 of 2^10 with a refusal possible) the computed value decides,
    not the exact one: such a check is "excluded" (counted in the summary line)."""
    first = lam > 2 ** 10
    if never_refused or bound == 0 or scale is None or scale == 0:
        decisive = mpf(0)
    else:
        decisive = min(bound / abs(v) if v != 0 else mpf("inf"), bound / scale)
    if not never_refused and mpf(1) / 4 <= decisive <= 4:
        return "excluded"
    if decisive > 4:
        if not first or lam < 2 ** 11:
            return "excluded"
        return "refused"
    return "overflow" if abs(v) >= OVERFLOW else "value"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data",
                            "barycentric_range_edge_reference.json")
    cases = []

    # --- the review's reproducers --------------------------------------------------------
    cases.append(case("review/tiny-nodes-identity", [0.0, 1e-300], [0.0, 1e-300],
                      [1e10, -1e10, 1e300, 1.7e308, -1.7e308, 5e-301, 3e-300, FMAX]))
    cases.append(case("review/span-above-max", [-1.7e308, 1.7e308], [0.0, 1.0],
                      [0.0, 1e308, -1e308, 1.6e308, FMAX, -FMAX, 5e-324]))
    cases.append(case("review/constant-far", [1.0, 2.0, 3.0], [1.0, 1.0, 1.0],
                      [1e308, -1e308, FMAX, -FMAX, 1e200, 2.5, 1e-300]))

    # --- accuracy family -------------------------------------------------------------------
    hq = [386751.53419297864] + [-1e6 + 2e6 * halton(i, 2) for i in range(1, 41)]
    cl = [-1e6, -999999.998, -999999.996, 1e6]
    cases.append(case("family/cluster3-far/exp", cl, [math.exp(v / 1e6) for v in cl], hq))
    cases.append(case("family/cluster3-far/alt1e6", cl, [1e6, -1e6, 1e6, -1e6], hq))
    cases.append(case("family/cluster3-far/line", cl, [1.0 + v / 1e6 for v in cl], hq))
    cr = [-1e6, 999999.996, 999999.998, 1e6]
    cases.append(case("family/far-cluster3/exp", cr, [math.exp(v / 1e6) for v in cr], hq))
    c4 = [-1e6, -999999.999999, -999999.999998, -999999.999997, 1e6]
    cases.append(case("family/cluster4-far/cos", c4, [math.cos(v / 1e6) for v in c4], hq))

    # --- extrapolation far outside the nodes -------------------------------------------------
    far = []
    for j in (10, 100, 300, 341, 342, 400, 511, 512, 700, 1000, 1023):
        far += [math.ldexp(1.0, j), -math.ldexp(1.0, j)]
    far += [FMAX, -FMAX, 1.5]
    x4 = [0.0, 1.0, 2.0, 3.0]
    cases.append(case("extrap/cubes", x4, [0.0, 1.0, 8.0, 27.0], far))
    cases.append(case("extrap/squares", x4, [0.0, 1.0, 4.0, 9.0], far))
    cases.append(case("extrap/line", x4, [1.0, 2.0, 3.0, 4.0], far))
    cases.append(case("extrap/constant", x4, [5.0, 5.0, 5.0, 5.0], far))
    cases.append(case("extrap/constant-huge", x4, [1.7e308] * 4, far))

    # --- node spans near and above f64::MAX ---------------------------------------------------
    sq = [0.0, 0.5, 1e308, -1e308, 5e307, 1.6e308, -1.6e308, 1.75e308, FMAX, -FMAX]
    cases.append(case("span/three-line", [-1.7e308, 0.0, 1.7e308], [1.0, 2.0, 3.0], sq))
    cases.append(case("span/four-line", [-1.7e308, -1e308, 1e308, 1.7e308], [-1.7, -1.0, 1.0, 1.7], sq))
    cases.append(case("span/identity-max", [-FMAX, FMAX], [-FMAX, FMAX], sq))
    cases.append(case("span/positive-top", [1e308, 1.5e308, FMAX], [1.0, 2.0, 3.0],
                      [1.2e308, 1.6e308, 0.0, -1e308, -FMAX]))

    # --- data at the top of the range ------------------------------------------------------
    x3 = [0.0, 1.0, 2.0]
    tq = [0.5, 1.5, 2.1, 2.3, -2.1, -2.3, 100.0, 1e300, -1e300]
    cases.append(case("top/constant", x3, [1.7e308] * 3, tq))
    cases.append(case("top/line", x3, [0.0, 8e307, 1.6e308], tq))
    cases.append(case("top/parabola", x3, [1.7e308, -1.7e308, 1.7e308], tq))
    cases.append(case("top/max-slope", [-1.0, 1.0], [-FMAX, FMAX],
                      [0.0, 0.9, -0.9, 1.0000001, -1.0000001, 0.5]))

    # --- the refusal rule must not refuse inside the node range, near zero crossings of the
    # interpolant, or in moderate extrapolation ------------------------------------------------
    x11 = [-1.0 + 0.2 * i for i in range(11)]
    roots = [k * math.pi / 3.0 for k in (-1, 0, 1)]
    zq = []
    for r0 in roots:
        zq += [r0, r0 + 1e-9, r0 - 1e-12, r0 + 1e-15]
    zq += [-0.95, 0.33, 0.99, 1.2, -1.5, 2.0, 3.0, 10.0, -30.0, 100.0]
    cases.append(case("zero/sin-equispaced", x11, [math.sin(3.0 * v) for v in x11], zq))
    xc = [math.cos(math.pi * (10 - i) / 10.0) for i in range(11)]
    cases.append(case("zero/sin-chebyshev", xc, [math.sin(3.0 * v) for v in xc], zq))
    cases.append(case("zero/sin-chebyshev-1e300", [v * 1e300 for v in xc],
                      [math.sin(3.0 * v) * 1e-300 for v in xc], [v * 1e300 for v in zq]))

    # --- local polynomials (order < n - 1) -------------------------------------------------
    xl = [-1.7e308, -1e308, 0.0, 1e308, 1.7e308]
    cases.append(case("local/order1-span-max", xl, [1.0, 2.0, 3.0, 4.0, 5.0],
                      [-1.5e308, 5e307, 1.6e308, -FMAX, FMAX, 0.0], order=1))
    cases.append(case("local/order2-span-max", xl, [1.0, -2.0, 3.0, -4.0, 5.0],
                      [-1.5e308, 5e307, 1.6e308, 1.2e308, 0.0], order=2))
    xt = [0.0, 1e-300, 2e-300, 3e-300, 1.0]
    cases.append(case("local/order1-tiny", xt, [0.0, 1e-300, 2e-300, 3e-300, 1.0],
                      [1.5e-300, 0.5, 1e10, -1e10], order=1))

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_barycentric_range_edge.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "note": "exact Lagrange form (mpmath, 2500 digits); 'overflow' = |v| >= 2^1024 (1 - 2^-54)",
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    excluded = sum(v == "excluded" for c in cases for v in c["class"] + c["d1_class"])
    refused = sum(v == "refused" for c in cases for v in c["class"] + c["d1_class"])
    doc["meta"]["excluded_checks"] = excluded
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("refused checks: %d, excluded (borderline) checks: %d" % (refused, excluded))
    nq = sum(len(c["query"]) for c in cases)
    nov = sum(v == "overflow" for c in cases for v in c["exact"] + c["d1_exact"])
    print("wrote %s: %d cases, %d queries, %d overflow references, %d bytes" % (
        os.path.relpath(out_path, root), len(cases), nq, nov, os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
