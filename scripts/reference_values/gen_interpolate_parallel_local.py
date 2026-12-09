#!/usr/bin/env python3
"""Reference values for the batch local fits of ``scirs2_interpolate::parallel``
(``ParallelLocalPolynomialRegression::fit_with_kdtree`` and
``ParallelMovingLeastSquares::predict_with_kdtree``).

SciPy has no local polynomial regression, and ``statsmodels`` is not available, so the
reference is the definition itself, evaluated independently in mpmath (60 digits) from the
bit-identical double inputs.  For a query ``q`` with bandwidth ``h``:

    neighbourhood  N(q) = the ``max_points`` nearest points (exact distances, ties by index),
                    or, without ``max_points``, every point of the support of the weight
                    (distance <= h for the compact weights, all points otherwise)
    scaled coords   u_i = (x_i - q) / h,  r_i = |x_i - q| / h
    weights         w_i = w(r_i)    (see ``weight``)
    basis           p(u) = [1]                          (constant)
                           [1, u_1..u_d]                (linear)
                           [1, u_1..u_d, u_j u_k, j<=k] (quadratic)
    fit             c = argmin_c sum_i w_i (p(u_i)^T c - f_i)^2   (normal equations at 60 digits)
    value           f(q) = c[0]    (the polynomial evaluated at u = 0)

Weights (r = d / h; ``epsilon`` is dimensionless):
    gaussian          exp(-r^2)
    wendland_c2       (1 - r)^4 (4 r + 1)  for r < 1, else 0
    inverse_distance  1 / (epsilon + r^2)
    cubic_spline      the cubic B-spline kernel with support radius h:
                      2/3 - 4 r^2 + 4 r^3 (r <= 1/2), 4 (1 - r)^3 / 3 (1/2 < r < 1), else 0
                      (the formula printed in the documentation of ``WeightFunction``,
                      ``2/3 - 9 r^2 + 19 r^3`` / ``(2 - 3 r)^3 / 3``, is discontinuous at r = 1/3
                      and negative for 2/3 < r < 1, contradicting its own "0 for r > h")

The 2-norm condition number of the row-scaled design matrix ``sqrt(w_i) p(u_i)`` is recorded
(``cond``) so that the test can scale its tolerance.

Writes ``scirs2-interpolate/tests/data/parallel_local_reference.json``, read by
``scirs2-interpolate/tests/parallel_local_reference.rs``.  Every input is written as the
``repr`` of a double and every result with 17 significant digits.  Deterministic: no random
numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_parallel_local.py
"""

import json
import os

import mpmath
from mpmath import mp, mpf

mp.dps = 60


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def points(n, dim, offset):
    primes = (2, 3, 5)
    return [[halton(i + 1 + offset, primes[d]) for d in range(dim)] for i in range(n)]


def field(p):
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    return 1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y + 0.5 * mpmath.sin(3.0 * x + y)


def weight(kind, r, epsilon):
    if kind == "gaussian":
        return mpmath.exp(-r * r)
    if kind == "wendland_c2":
        return (1 - r) ** 4 * (4 * r + 1) if r < 1 else mpf(0)
    if kind == "inverse_distance":
        return 1 / (epsilon + r * r)
    if kind == "cubic_spline":
        if r <= mpf(1) / 2:
            return mpf(2) / 3 - 4 * r * r + 4 * r ** 3
        if r < 1:
            return 4 * (1 - r) ** 3 / 3
        return mpf(0)
    raise ValueError(kind)


COMPACT = ("wendland_c2", "cubic_spline")


def basis_row(u, basis):
    row = [mpf(1)]
    if basis in ("linear", "quadratic"):
        row += list(u)
    if basis == "quadratic":
        d = len(u)
        for j in range(d):
            for k in range(j, d):
                row.append(u[j] * u[k])
    return row


def fit(pts, vals, q, h, kind, basis, epsilon, max_points):
    qm = [mpf(c) for c in q]
    hm = mpf(h)
    dist = []
    for i, x in enumerate(pts):
        d2 = sum((mpf(x[j]) - qm[j]) ** 2 for j in range(len(q)))
        dist.append((d2, i))
    dist.sort()
    if max_points is not None:
        chosen = dist[:max_points]
    elif kind in COMPACT:
        chosen = [(d2, i) for d2, i in dist if mpmath.sqrt(d2) <= hm]
    else:
        chosen = dist
    rows, rhs, ws = [], [], []
    for d2, i in chosen:
        r = mpmath.sqrt(d2) / hm
        w = weight(kind, r, mpf(epsilon))
        u = [(mpf(pts[i][j]) - qm[j]) / hm for j in range(len(q))]
        rows.append(basis_row(u, basis))
        rhs.append(mpf(vals[i]))
        ws.append(w)
    p = len(rows[0])
    n_mat = mpmath.zeros(p, p)
    rhs_vec = mpmath.zeros(p, 1)
    for row, f, w in zip(rows, rhs, ws):
        for a in range(p):
            rhs_vec[a] += w * row[a] * f
            for b in range(p):
                n_mat[a, b] += w * row[a] * row[b]
    coeff = mpmath.lu_solve(n_mat, rhs_vec)
    eig = mpmath.eigsy(n_mat, eigvals_only=True)
    lam_max = max(eig)
    lam_min = min(eig)
    cond = mpmath.sqrt(lam_max / lam_min)
    return coeff[0], cond, len(chosen)


def fmt(x):
    return mpmath.nstr(x, 17, min_fixed=1, max_fixed=0)


def plain(x):
    return repr(float(x))


def main():
    cases = []
    case_id = 0
    for dim in (1, 2):
        n = 45 if dim == 1 else 70
        pts = points(n, dim, 0)
        vals = [float(field(p)) for p in pts]
        queries = points(8, dim, 1000)
        queries = [[0.1 + 0.8 * c for c in q] for q in queries]
        bandwidth = 0.22 if dim == 1 else 0.42
        for kind in ("gaussian", "wendland_c2", "inverse_distance", "cubic_spline"):
            for basis in ("constant", "linear", "quadratic"):
                for max_points in (None, 24):
                    for epsilon in (1e-10, 2.5e-3) if kind == "inverse_distance" else (1e-10,):
                        expected, conds, counts = [], [], []
                        for q in queries:
                            v, c, cnt = fit(pts, vals, q, bandwidth, kind, basis, epsilon, max_points)
                            expected.append(fmt(v))
                            conds.append(fmt(c))
                            counts.append(cnt)
                        cases.append({
                            "name": f"case{case_id}_{dim}d_{kind}_{basis}_"
                                    f"{'all' if max_points is None else 'k' + str(max_points)}"
                                    f"_eps{epsilon:g}",
                            "dim": dim,
                            "weight": kind,
                            "basis": basis,
                            "bandwidth": plain(bandwidth),
                            "epsilon": plain(epsilon),
                            "max_points": max_points,
                            "points": [[plain(c) for c in p] for p in pts],
                            "values": [plain(v) for v in vals],
                            "queries": [[plain(c) for c in q] for q in queries],
                            "expected": expected,
                            "cond": conds,
                            "neighbours": counts,
                        })
                        case_id += 1
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "scirs2-interpolate", "tests", "data", "parallel_local_reference.json")
    out = os.path.normpath(out)
    with open(out, "w") as fh:
        json.dump({"generator": "gen_interpolate_parallel_local.py", "cases": cases}, fh)
    print(f"{len(cases)} cases, {sum(len(c['queries']) for c in cases)} fits -> {os.path.basename(out)}")


if __name__ == "__main__":
    main()
