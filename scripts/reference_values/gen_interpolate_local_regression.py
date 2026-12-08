#!/usr/bin/env python3
"""Reference values for the sequential local regression of ``scirs2_interpolate::local``:
``MovingLeastSquares`` (``local/mls.rs``) and ``LocalPolynomialRegression`` with its regression
diagnostics and bandwidth selection (``local/polynomial.rs``).

SciPy has no local polynomial regression and ``statsmodels`` is not available, so the reference is
the definition itself, evaluated independently in mpmath (60 digits) from the bit-identical double
inputs (same definition as ``gen_interpolate_parallel_local.py``).  For a query ``q`` and
bandwidth ``h``:

    neighbourhood  the ``max_points`` nearest points (exact distances, ties by index), or, without
                   ``max_points``, every point of the support of the weight (distance <= h for
                   the compact weights, all points otherwise); points of weight 0 are dropped
    scaled coords  u_i = (x_i - q) / h,  r_i = |x_i - q| / h,  w_i = w(r_i)
    basis          [1] / [1, u_1..u_d] / [1, u_1..u_d, u_j u_k (j <= k)]
    fit            c = (X'WX)^-1 X'W f          (normal equations at 60 digits), value = c[0]

and, from the closed-form formulas of local polynomial regression (m = number of points of
positive weight, p = number of coefficients, d_i the design row, N = X'WX, g = N^-1 e_0):

    residuals      e_i = f_i - d_i c,   ssr = sum w_i e_i^2
    r_squared      1 - ssr / sst,       sst = sum w_i (f_i - fbar_w)^2,  fbar_w the weighted mean
    leverage       h_i = w_i d_i' N^-1 d_i,   effective_df = sum_i h_i   (= p)
    smoother       l_i = w_i (g . d_i)        (the fitted value is sum_i l_i f_i)
    std_error      sqrt( s2 * sum_i l_i^2 ),  s2 = ssr / sum_i w_i (1 - h_i)
                   (the fitted value is linear in the data, so for independent errors of one
                   variance sigma^2 its variance is sigma^2 sum l_i^2 = sigma^2 (N^-1 X'W^2X N^-1)_00;
                   E[ssr] = sigma^2 tr(W - W X N^-1 X'W) = sigma^2 sum w_i (1 - h_i) when the local
                   polynomial model holds, so s2 is unbiased.  The kernel weights are not inverse
                   variances.  With equal weights this is sqrt(ssr / (m - p) * (N^-1)_00).)
    std_error_hc3  sqrt( sum_i ( l_i e_i / (1 - h_i) )^2 )
                   (the HC3 sandwich estimator of Var(c_0); e_i / (1 - h_i) is the leave-one-out
                   residual)
    z              the two-sided normal critical value sqrt(2) erfinv(level)
                   (the interval uses z, not a Student-t quantile)

The queries of every case are six scattered points and two data points.  With a query on a data
point the inverse-distance weight of that point is 1 / epsilon and its leverage is within
epsilon of one: the case that costs digits when 1 - h_i is formed by subtraction.

Bandwidth selection: for every bandwidth ``h`` the direct leave-one-out score
``mean_i (fhat_{-i}(x_i) - f_i)^2``, ``fhat_{-i}`` the fit of the same configuration to all points
but ``i``, evaluated at ``x_i``.

Weights (r = d / h; ``epsilon`` is dimensionless):
    gaussian          exp(-r^2)
    wendland_c2       (1 - r)^4 (4 r + 1)  for r < 1, else 0
    inverse_distance  1 / (epsilon + r^2)
    cubic_spline      the cubic B-spline kernel with support radius h:
                      2/3 - 4 r^2 + 4 r^3 (r <= 1/2), 4 (1 - r)^3 / 3 (1/2 < r < 1), else 0

The 2-norm condition number of the row-scaled design matrix ``sqrt(w_i) d_i`` is recorded (``cond``,
computed in double precision, three digits are enough) together with
``ratio = sqrt(sum w f^2) / sqrt(sum w e^2)`` which scales the tolerance of the quantities that are
computed from residuals.  For the HC3 estimator the table also holds ``lsum_low`` and
``lsum_high``, the sums of ``|l_i|`` over the points with leverage ``<= 1/2`` and ``> 1/2``, the
largest condition number ``cond_loo`` of the design matrix with one point of leverage ``> 1/2``
removed (1 when there is no such point), and the largest leverage ``lev_max``.

Writes ``scirs2-interpolate/tests/data/local_regression_reference.json``, read by
``scirs2-interpolate/tests/local_regression_reference.rs``.  Every input is written as the ``repr`` of
a double and every result with 17 significant digits.  Deterministic: no random numbers, no
timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_local_regression.py
"""

import json
import os

import mpmath
import numpy as np
from mpmath import mp, mpf

mp.dps = 60

COMPACT = ("wendland_c2", "cubic_spline")
LEVEL = 0.95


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
    return (1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y + 0.5 * mpmath.sin(3.0 * x + y)
            + 0.03 * mpmath.sin(40.0 * x + 17.0 * y + 1.0))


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


def neighbourhood(pts, q, h, kind, max_points, skip):
    qm = [mpf(c) for c in q]
    hm = mpf(h)
    dist = []
    for i, x in enumerate(pts):
        if i == skip:
            continue
        d2 = sum((mpf(x[j]) - qm[j]) ** 2 for j in range(len(q)))
        dist.append((d2, i))
    dist.sort()
    if max_points is not None:
        return dist[:max_points]
    if kind in COMPACT:
        return [(d2, i) for d2, i in dist if mpmath.sqrt(d2) <= hm]
    return dist


def local_system(pts, vals, q, h, kind, basis, epsilon, max_points, skip=None):
    """Rows, values and weights (positive weights only) of the local fit."""
    qm = [mpf(c) for c in q]
    hm = mpf(h)
    rows, fs, ws = [], [], []
    for d2, i in neighbourhood(pts, q, h, kind, max_points, skip):
        w = weight(kind, mpmath.sqrt(d2) / hm, mpf(epsilon))
        if w <= 0:
            continue
        u = [(mpf(pts[i][j]) - qm[j]) / hm for j in range(len(q))]
        rows.append(basis_row(u, basis))
        fs.append(mpf(vals[i]))
        ws.append(w)
    return rows, fs, ws


def normal_system(rows, fs, ws):
    p = len(rows[0])
    n_mat = mpmath.zeros(p, p)
    rhs = mpmath.zeros(p, 1)
    for row, f, w in zip(rows, fs, ws):
        for a in range(p):
            rhs[a] += w * row[a] * f
            for b in range(p):
                n_mat[a, b] += w * row[a] * row[b]
    return n_mat, rhs


def cond_of(rows, ws):
    a = np.array([[float(v) * float(mpmath.sqrt(w)) for v in row] for row, w in zip(rows, ws)])
    return float(np.linalg.cond(a))


def fit(pts, vals, q, h, kind, basis, epsilon, max_points):
    rows, fs, ws = local_system(pts, vals, q, h, kind, basis, epsilon, max_points)
    m, p = len(rows), len(rows[0])
    assert m > p + 2, (m, p)
    n_mat, rhs = normal_system(rows, fs, ws)
    n_inv = mpmath.inverse(n_mat)
    coeff = n_inv * rhs
    resid = [f - sum(row[a] * coeff[a] for a in range(p)) for row, f in zip(rows, fs)]
    ssr = sum(w * e * e for w, e in zip(ws, resid))
    wsum = sum(ws)
    fbar = sum(w * f for w, f in zip(ws, fs)) / wsum
    sst = sum(w * (f - fbar) ** 2 for w, f in zip(ws, fs))
    r2 = 1 - ssr / sst
    lev = []
    for row, w in zip(rows, ws):
        t = mpf(0)
        for a in range(p):
            for b in range(p):
                t += row[a] * n_inv[a, b] * row[b]
        lev.append(w * t)
    edf = sum(lev)
    g = [n_inv[a, 0] for a in range(p)]
    smoother = [w * sum(g[a] * row[a] for a in range(p)) for row, w in zip(rows, ws)]
    assert abs(sum(l * f for l, f in zip(smoother, fs)) - coeff[0]) < mpf(10) ** -40
    residual_weight = sum(w * (1 - hh) for w, hh in zip(ws, lev))
    se = mpmath.sqrt(ssr / residual_weight * sum(l * l for l in smoother))
    hc3 = mpmath.sqrt(sum((l * e / (1 - hh)) ** 2 for l, e, hh in zip(smoother, resid, lev)))
    half = mpf(1) / 2
    lsum_low = sum(abs(l) for l, hh in zip(smoother, lev) if hh <= half)
    lsum_high = sum(abs(l) for l, hh in zip(smoother, lev) if hh > half)
    cond_loo = 1.0
    for i, hh in enumerate(lev):
        if hh > half:
            cond_loo = max(cond_loo, cond_of(rows[:i] + rows[i + 1:], ws[:i] + ws[i + 1:]))
    z = mpmath.sqrt(2) * mpmath.erfinv(mpf(LEVEL))
    ratio = mpmath.sqrt(sum(w * f * f for w, f in zip(ws, fs))) / mpmath.sqrt(ssr)
    return {
        "value": coeff[0], "coeffs": [coeff[a] for a in range(p)], "se": se, "se_hc3": hc3,
        "ci_lo": coeff[0] - z * se, "ci_hi": coeff[0] + z * se, "edf": edf, "r2": r2,
        "cond": cond_of(rows, ws), "ratio": ratio, "neighbours": m, "z": z, "lev_max": max(lev),
        "lsum_low": lsum_low, "lsum_high": lsum_high, "cond_loo": cond_loo,
    }


def loo_value(pts, vals, i, h, kind, basis, epsilon, max_points):
    rows, fs, ws = local_system(pts, vals, pts[i], h, kind, basis, epsilon, max_points, skip=i)
    assert len(rows) >= len(rows[0]) + 1, (len(rows), len(rows[0]))
    n_mat, rhs = normal_system(rows, fs, ws)
    return mpmath.lu_solve(n_mat, rhs)[0], cond_of(rows, ws)


def fmt(x):
    return mpmath.nstr(x, 17, min_fixed=1, max_fixed=0)


def plain(x):
    return repr(float(x))


def main():
    datasets = {}
    cases = []
    case_id = 0
    for dim in (1, 2):
        n = 45 if dim == 1 else 70
        pts = points(n, dim, 0)
        vals = [float(field(p)) for p in pts]
        datasets[f"d{dim}"] = {"points": [[plain(c) for c in p] for p in pts],
                               "values": [plain(v) for v in vals]}
        queries = points(6, dim, 1000)
        queries = [[0.1 + 0.8 * c for c in q] for q in queries]
        # two data points: a query that coincides with a data point
        queries += [list(pts[n // 6]), list(pts[(2 * n) // 3])]
        bandwidth = 0.22 if dim == 1 else 0.42
        for kind in ("gaussian", "wendland_c2", "inverse_distance", "cubic_spline"):
            for basis in ("constant", "linear", "quadratic"):
                for max_points in (None, 24):
                    for epsilon in (1e-10, 2.5e-3) if kind == "inverse_distance" else (1e-10,):
                        out = {k: [] for k in ("value", "coeffs", "se", "se_hc3", "ci_lo", "ci_hi",
                                               "edf", "r2", "cond", "ratio", "lev_max", "neighbours",
                                               "lsum_low", "lsum_high", "cond_loo")}
                        z = None
                        for q in queries:
                            r = fit(pts, vals, q, bandwidth, kind, basis, epsilon, max_points)
                            z = r["z"]
                            for k in ("value", "se", "se_hc3", "ci_lo", "ci_hi", "edf", "r2", "ratio",
                                      "lev_max", "lsum_low", "lsum_high"):
                                out[k].append(fmt(r[k]))
                            out["coeffs"].append([fmt(c) for c in r["coeffs"]])
                            out["cond"].append(plain(r["cond"]))
                            out["cond_loo"].append(plain(r["cond_loo"]))
                            out["neighbours"].append(r["neighbours"])
                        cases.append({
                            "name": f"case{case_id}_{dim}d_{kind}_{basis}_"
                                    f"{'all' if max_points is None else 'k' + str(max_points)}"
                                    f"_eps{epsilon:g}",
                            "dataset": f"d{dim}", "dim": dim, "weight": kind, "basis": basis,
                            "bandwidth": plain(bandwidth), "epsilon": plain(epsilon),
                            "max_points": max_points, "level": plain(LEVEL), "z": fmt(z),
                            "queries": [[plain(c) for c in q] for q in queries], **out,
                        })
                        case_id += 1

    # bandwidth selection: direct leave-one-out scores
    cv = []
    for dim in (1, 2):
        n = 30 if dim == 1 else 40
        pts = points(n, dim, 200)
        vals = [float(field(p)) for p in pts]
        datasets[f"cv{dim}"] = {"points": [[plain(c) for c in p] for p in pts],
                                "values": [plain(v) for v in vals]}
        bandwidths = (0.2, 0.3, 0.5) if dim == 1 else (0.6, 0.8, 1.2)
        for kind in ("gaussian", "wendland_c2", "inverse_distance", "cubic_spline"):
            for basis in ("constant", "linear", "quadratic"):
                for max_points in (None, 18):
                    scores, conds = [], []
                    for h in bandwidths:
                        sq, cmax = mpf(0), 0.0
                        for i in range(n):
                            v, c = loo_value(pts, vals, i, h, kind, basis, 1e-10, max_points)
                            sq += (v - mpf(vals[i])) ** 2
                            cmax = max(cmax, c)
                        scores.append(sq / n)
                        conds.append(cmax)
                    best = min(range(len(scores)), key=lambda k: scores[k])
                    cv.append({
                        "name": f"cv_{dim}d_{kind}_{basis}_"
                                f"{'all' if max_points is None else 'k' + str(max_points)}",
                        "dataset": f"cv{dim}", "weight": kind, "basis": basis,
                        "epsilon": plain(1e-10), "max_points": max_points,
                        "bandwidths": [plain(h) for h in bandwidths],
                        "scores": [fmt(s) for s in scores],
                        "cond": [plain(c) for c in conds], "best": best,
                    })
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "scirs2-interpolate", "tests", "data", "local_regression_reference.json")
    out = os.path.normpath(out)
    with open(out, "w") as fh:
        json.dump({"generator": "gen_interpolate_local_regression.py", "datasets": datasets,
                   "cases": cases, "cv": cv}, fh)
    print(f"{len(cases)} cases, {sum(len(c['queries']) for c in cases)} fits, {len(cv)} cv rows "
          f"-> {os.path.basename(out)}")


if __name__ == "__main__":
    main()
