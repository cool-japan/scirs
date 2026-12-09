#!/usr/bin/env python3
"""Reference values for the approximate kriging methods for large data sets
(`scirs2_interpolate::advanced::fast_kriging`).

Model
-----
The same as in `gen_interpolate_universal_kriging.py`, without rotation:
``y_i = phi(x_i)' beta + f(x_i) + e_i`` with a polynomial trend ``phi``, a
zero-mean Gaussian process ``f`` with covariance ``C(x, x') = sigma_sq *
rho(d(x, x'))``, ``d = sqrt(sum_k ((x_k - x'_k) / length_scale_k)^2)``, and
independent noise ``e_i`` of variance ``nugget``.

Correlation functions of the scaled distance ``d``:
    squared_exponential  exp(-d^2)
    exponential          exp(-d)
    matern32             (1 + sqrt(3) d) exp(-sqrt(3) d)
    matern52             (1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)
    rational_quadratic   (1 + d^2 / (2 alpha))^(-alpha)

Trend bases (monomials, in this order):
    constant   1
    linear     1, x_1, ..., x_d
    quadratic  1, x_1, ..., x_d, x_i x_j for i <= j (row by row)

Every approximate method replaces the covariance matrix ``K = C(X, X) +
nugget I``, the cross-covariances ``k* = C(x*, X)`` and the prior variance
``k** = C(x*, x*)`` by structured ones (written ``K~``, ``k~*``, ``k~**``)
and then solves the universal-kriging equations for them exactly:

    beta        = (F' K~^-1 F)^-1 F' K~^-1 y
    prediction  = phi*' beta + k~*' K~^-1 (y - F beta)
    variance    = k~** - k~*' K~^-1 k~* + u' (F' K~^-1 F)^-1 u,
                  u = phi* - F' K~^-1 k~*

for the noise-free field.  Every mpmath case is solved a second time by an
independent formulation (the augmented system ``[[K~, F], [F', 0]] [lambda;
mu] = [k~*; phi*]``, ``prediction = lambda' y``, ``variance = k~** - lambda'
k~* - mu' phi*``, or the latent-variable system given below for the
fixed-rank model); the two must agree to 1e-40 (1e-30 for the fixed-rank
model).

Sections
--------
``local``       For each query the exact model on its ``max_neighbors``
                nearest sample points; nearest in the scaled distance ``d``,
                ties (there are none in the table: the generator refuses
                them) by the smaller index.  The neighbours are found here by
                brute force.

``fixed_rank``  FITC (fully independent training conditional) with the
                inducing points ``X_I`` taken from the sample points.  With
                ``Q(a, b) = C(a, X_I) C(X_I, X_I)^-1 C(X_I, b)``:

                    K~   = Q(X, X) + diag(C(X, X) - Q(X, X)) + nugget I
                    k~*  = Q(X, x*)
                    k~** = sigma_sq

                (``C`` without nugget; the diagonal correction vanishes at an
                inducing point).  Second formulation: the latent-variable
                system

                    [[Lambda, K_nI, F], [K_In, -K_II, 0], [F', 0, 0]]
                        [lambda; v; mu] = [0; k_I*; phi*]

                with ``Lambda = diag(C - Q) + nugget I``, ``prediction =
                lambda' y``, ``variance = sigma_sq - k_I*' K_II^-1 k_I* - v'
                k_I* - mu' phi*``; it contains no inverse of ``Lambda`` and
                holds for ``nugget = 0`` too.
                Inducing points are given as indices, or selected by
                farthest-point sampling: the first is the sample point
                nearest (in ``d``) to the arithmetic mean of the sample
                points, each next one the sample point farthest from the ones
                already selected (ties, refused here, by the smaller index).

``tapering``    Kriging with the tapered covariance ``C(x, x') psi(|x - x'| /
                range)``: ``|.|`` the Euclidean distance of the unscaled
                coordinates and ``psi(t) = (1 - t)_+^(l + 1) ((l + 1) t +
                1)``, ``l = max(3, floor(dim / 2) + 2)``, the Wendland C2
                function that is positive definite in ``dim`` dimensions
                (``(1 - t)^4 (4 t + 1)`` up to three dimensions).  ``K~`` is the tapered
                covariance matrix plus ``nugget I``, ``k~*`` the tapered
                cross-covariance and ``k~** = sigma_sq``.

``hodlr``       The exact model (``K~ = K``), which the hierarchical
                off-diagonal low-rank factorization approximates to its
                compression tolerance.  The larger cases are solved in
                float64 (NumPy: Cholesky of ``K``, QR of the whitened trend
                matrix); the case ``hodlr_2d_matern32_small`` is solved both
                ways and the float64 solution must agree with mpmath to ``4
                cond(K) cond(trend) eps``.  ``frobenius_ratio`` is ``|K|_F /
                |K|_2``.

Condition numbers recorded for the tolerances of the test:
``condition_number`` is the 2-norm condition number of ``K~`` (per query for
``local``), ``trend_condition`` that of the whitened trend matrix ``L^-1 F``
(``L L' = K~``, ``F`` the monomials of the coordinates normalized to the
bounding box of the points of the model), ``inducing_condition`` that of
``C(X_I, X_I)``.

Writes ``scirs2-interpolate/tests/data/fast_kriging_reference.json``, read by
``scirs2-interpolate/tests/fast_kriging_reference.rs``.  Inputs are written
as the ``repr`` of doubles, results with 17 significant digits.
Deterministic: no random numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_fast_kriging.py
"""

import json
import math
import os

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf
from scipy import linalg as sla

mp.dps = 60

EPS = 2.0 ** -52


# ---------------------------------------------------------------------------
# Deterministic data
# ---------------------------------------------------------------------------

def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def points(n, dim, offset):
    primes = (2, 3, 5, 7)
    return [[halton(i + 1 + offset, primes[d]) for d in range(dim)] for i in range(n)]


def wobble(i):
    # deterministic pseudo-noise in [-0.5, 0.5)
    return ((i * 7919 + i * i * 104729) % 10007) / 10007.0 - 0.5


def field(p):
    # trend plus a smooth bump, plain double arithmetic
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    z = p[2] if len(p) > 2 else 0.5
    w = p[3] if len(p) > 3 else 0.5
    return (
        0.7 + 1.3 * x - 0.9 * y + 0.4 * z - 0.3 * w
        + 0.8 * x * y - 0.5 * x * x
        + 0.6 * math.sin(3.0 * x + 1.0) * math.cos(2.0 * y - 0.5)
    )


# ---------------------------------------------------------------------------
# Model pieces (mpmath)
# ---------------------------------------------------------------------------

def scaled_distance(a, b, length_scales):
    return mpmath.sqrt(sum(
        ((mpf(u) - mpf(v)) / mpf(l)) ** 2 for u, v, l in zip(a, b, length_scales)))


def euclidean_distance(a, b):
    return mpmath.sqrt(sum((mpf(u) - mpf(v)) ** 2 for u, v in zip(a, b)))


def correlation(kind, d, alpha):
    if kind == "squared_exponential":
        return mpmath.exp(-d * d)
    if kind == "exponential":
        return mpmath.exp(-d)
    if kind == "matern32":
        u = mpmath.sqrt(3) * d
        return (1 + u) * mpmath.exp(-u)
    if kind == "matern52":
        u = mpmath.sqrt(5) * d
        return (1 + u + 5 * d * d / 3) * mpmath.exp(-u)
    if kind == "rational_quadratic":
        return (1 + d * d / (2 * mpf(alpha))) ** (-mpf(alpha))
    raise ValueError(kind)


def wendland(t, dim):
    """Wendland C2 function, positive definite in `dim` dimensions."""
    if t >= 1:
        return mpf(0)
    ell = max(3, dim // 2 + 2)
    return (1 - t) ** (ell + 1) * ((ell + 1) * t + 1)


def exponents(trend, dim):
    """Exponent vectors of the trend monomials, in the documented order."""
    kind = trend["kind"]
    zero = (0,) * dim
    unit = [tuple(1 if k == i else 0 for k in range(dim)) for i in range(dim)]
    if kind == "constant":
        return [zero]
    if kind == "linear":
        return [zero] + unit
    if kind == "quadratic":
        out = [zero] + unit
        for i in range(dim):
            for j in range(i, dim):
                out.append(tuple(a + b for a, b in zip(unit[i], unit[j])))
        return out
    raise ValueError(kind)


def monomials(p, exps):
    return [mpmath.fprod(mpf(c) ** e for c, e in zip(p, exp)) for exp in exps]


def normalized_monomials(p, exps, centre, half):
    t = [(mpf(c) - mpf(m)) / mpf(h) for c, m, h in zip(p, centre, half)]
    return [mpmath.fprod(c ** e for c, e in zip(t, exp)) for exp in exps]


def solve_columns(a, b):
    """a^-1 b for a matrix right-hand side (mpmath's lu_solve takes vectors)."""
    out = mpmath.matrix(b.rows, b.cols)
    for j in range(b.cols):
        column = mpmath.lu_solve(a, b[:, j])
        for i in range(b.rows):
            out[i, j] = column[i]
    return out


def trend_matrix(xs, exps):
    f = mpmath.matrix(len(xs), len(exps))
    for i, p in enumerate(xs):
        row = monomials(p, exps)
        for j in range(len(exps)):
            f[i, j] = row[j]
    return f


def conditioning(k, xs, exps):
    """cond_2(K~) and cond_2(L^-1 F) with F the normalized trend matrix."""
    n, p, dim = len(xs), len(exps), len(xs[0])
    lo = [min(pt[d] for pt in xs) for d in range(dim)]
    hi = [max(pt[d] for pt in xs) for d in range(dim)]
    centre = [(a + b) / 2 for a, b in zip(lo, hi)]
    half = [(b - a) / 2 if b > a else 1.0 for a, b in zip(lo, hi)]
    f_norm = mpmath.matrix(n, p)
    for i in range(n):
        row = normalized_monomials(xs[i], exps, centre, half)
        for j in range(p):
            f_norm[i, j] = row[j]
    chol = mpmath.cholesky(k)
    whitened = solve_columns(chol, f_norm)
    sv_k = mpmath.svd_r(k, compute_uv=False)
    sv_w = mpmath.svd_r(whitened, compute_uv=False)
    return max(sv_k) / min(sv_k), max(sv_w) / min(sv_w)


def universal_kriging(name, k, f, ys, k_stars, phi_stars, priors, tolerance=mpf("1e-40")):
    """Predictions and variances for the model (K~, k~*, k~**), by the
    generalized-least-squares formulas and by the augmented system."""
    n, p = f.rows, f.cols
    y = mpmath.matrix(ys)
    kinv_f = solve_columns(k, f)
    kinv_y = mpmath.lu_solve(k, y)
    a = f.T * kinv_f
    beta = mpmath.lu_solve(a, f.T * kinv_y)
    weights = mpmath.lu_solve(k, y - f * beta)

    aug = mpmath.matrix(n + p, n + p)
    for r in range(n):
        for c in range(n):
            aug[r, c] = k[r, c]
        for c in range(p):
            aug[r, n + c] = f[r, c]
            aug[n + c, r] = f[r, c]

    scale = max([abs(v) for v in ys] + [mpf(1)])
    preds, variances = [], []
    for k_star, phi_star, prior in zip(k_stars, phi_stars, priors):
        kinv_ks = mpmath.lu_solve(k, k_star)
        u = phi_star - f.T * kinv_ks
        pred = (phi_star.T * beta)[0] + (k_star.T * weights)[0]
        var = prior - (k_star.T * kinv_ks)[0] + (u.T * mpmath.lu_solve(a, u))[0]

        sol = mpmath.lu_solve(aug, mpmath.matrix(list(k_star) + list(phi_star)))
        pred2 = sum(sol[j] * ys[j] for j in range(n))
        var2 = (
            prior
            - sum(sol[j] * k_star[j] for j in range(n))
            - sum(sol[n + j] * phi_star[j] for j in range(p))
        )
        if abs(pred - pred2) > tolerance * scale:
            raise RuntimeError("predictions disagree: %s" % name)
        if abs(var - var2) > tolerance * max(prior, mpf(1)):
            raise RuntimeError("variances disagree: %s" % name)
        if var < -tolerance:
            raise RuntimeError("negative variance: %s" % name)
        preds.append(pred)
        variances.append(var if var > 0 else mpf(0))
    return [beta[i] for i in range(p)], preds, variances


def fmt(v):
    v = mpf(v)
    return mpmath.nstr(v, 17, min_fixed=0, max_fixed=0, strip_zeros=False) if v != 0 else "0"


def short(v):
    return mpmath.nstr(mpf(v), 6)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

CONSTANT = {"kind": "constant"}
LINEAR = {"kind": "linear"}
QUADRATIC = {"kind": "quadratic"}


def make_case(name, kind, dim, n, offset, sigma_sq, length_scales, nugget, trend,
              alpha=1.0, noise=0.0, **extra):
    xs = points(n, dim, offset)
    ys = [field(p) + noise * wobble(i + 1) for i, p in enumerate(xs)]
    queries = [list(xs[0]), list(xs[n // 2]), [c + 1e-3 for c in xs[1]]]
    queries += points(4, dim, 1000 + offset)
    queries.append([1.6] * dim)
    queries.append([-0.8] * dim)
    if not isinstance(length_scales, list):
        length_scales = [length_scales] * dim
    case = {
        "name": name, "covariance": kind, "sigma_sq": sigma_sq, "length_scales": length_scales,
        "nugget": nugget, "alpha": alpha, "trend": trend,
        "points": xs, "values": ys, "queries": queries,
    }
    case.update(extra)
    return case


def base_row(case):
    return {
        "name": case["name"],
        "covariance": case["covariance"],
        "trend": case["trend"],
        "sigma_sq": repr(float(case["sigma_sq"])),
        "nugget": repr(float(case["nugget"])),
        "alpha": repr(float(case["alpha"])),
        "length_scales": [repr(float(v)) for v in case["length_scales"]],
        "points": [[repr(c) for c in p] for p in case["points"]],
        "values": [repr(v) for v in case["values"]],
        "queries": [[repr(c) for c in q] for q in case["queries"]],
    }


def covariance_function(case):
    sigma_sq = mpf(case["sigma_sq"])
    ell, kind, alpha = case["length_scales"], case["covariance"], case["alpha"]

    def cov(a, b):
        return sigma_sq * correlation(kind, scaled_distance(a, b, ell), alpha)

    return cov


# --- local ------------------------------------------------------------------

LOCAL_CASES = [
    make_case("local_2d_matern32_constant", "matern32", 2, 30, 7, 1.0, 0.4, 0.0, CONSTANT,
              max_neighbors=8),
    make_case("local_2d_exponential_linear", "exponential", 2, 36, 3, 2.0, 0.7, 0.01, LINEAR,
              noise=0.1, max_neighbors=9),
    make_case("local_3d_matern52_anisotropic", "matern52", 3, 40, 5, 1.5, [0.5, 0.9, 0.3], 1e-3,
              CONSTANT, noise=0.05, max_neighbors=12),
    make_case("local_1d_rational_quadratic_linear", "rational_quadratic", 1, 20, 2, 1.0, 0.1, 0.0,
              LINEAR, alpha=1.5, max_neighbors=7),
    make_case("local_2d_sqexp_quadratic", "squared_exponential", 2, 40, 11, 1.0, 0.25, 1e-4,
              QUADRATIC, noise=0.05, max_neighbors=14),
]


def nearest_neighbours(xs, q, ell, count, name):
    """The `count` sample points nearest to q in the scaled distance."""
    order = sorted(range(len(xs)), key=lambda i: (scaled_distance(q, xs[i], ell), i))
    if count < len(xs):
        inside = scaled_distance(q, xs[order[count - 1]], ell)
        outside = scaled_distance(q, xs[order[count]], ell)
        if outside - inside <= mpf("1e-9") * outside:
            raise RuntimeError("ambiguous neighbourhood: %s" % name)
    return order[:count]


def solve_local(case):
    cov = covariance_function(case)
    sigma_sq, nugget = mpf(case["sigma_sq"]), mpf(case["nugget"])
    xs, ys = case["points"], [mpf(v) for v in case["values"]]
    exps = exponents(case["trend"], len(xs[0]))
    preds, variances, neighbours, conds, trend_conds = [], [], [], [], []
    for q in case["queries"]:
        idx = nearest_neighbours(xs, q, case["length_scales"], case["max_neighbors"], case["name"])
        sub = [xs[i] for i in idx]
        m = len(sub)
        k = mpmath.matrix(m, m)
        for i in range(m):
            for j in range(m):
                k[i, j] = cov(sub[i], sub[j])
            k[i, i] += nugget
        f = trend_matrix(sub, exps)
        k_star = mpmath.matrix([cov(q, p) for p in sub])
        phi_star = mpmath.matrix(monomials(q, exps))
        _, pred, var = universal_kriging(
            case["name"], k, f, [ys[i] for i in idx], [k_star], [phi_star], [sigma_sq])
        cond, trend_cond = conditioning(k, sub, exps)
        preds.append(pred[0])
        variances.append(var[0])
        neighbours.append(idx)
        conds.append(cond)
        trend_conds.append(trend_cond)
    return preds, variances, neighbours, conds, trend_conds


# --- fixed rank -------------------------------------------------------------

FIXED_RANK_CASES = [
    make_case("fitc_2d_matern32_nugget", "matern32", 2, 30, 7, 1.0, 0.4, 0.01, CONSTANT,
              noise=0.1, inducing=[0, 3, 7, 11, 14, 19, 23, 28]),
    make_case("fitc_2d_exponential_zero_nugget", "exponential", 2, 28, 3, 2.0, 0.7, 0.0, CONSTANT,
              inducing=[1, 5, 9, 13, 17, 21, 25]),
    make_case("fitc_2d_matern52_linear", "matern52", 2, 32, 11, 1.5, 0.35, 1e-3, LINEAR,
              noise=0.05, inducing=[0, 4, 8, 12, 16, 20, 24, 28, 31]),
    make_case("fitc_3d_matern32_anisotropic", "matern32", 3, 36, 5, 1.0, [0.6, 1.0, 0.4], 0.02,
              CONSTANT, noise=0.1, inducing=[2, 6, 9, 13, 17, 20, 24, 27, 31, 35]),
    make_case("fitc_1d_rational_quadratic_linear_zero_nugget", "rational_quadratic", 1, 18, 2,
              1.0, 0.1, 0.0, LINEAR, alpha=2.0, inducing=[0, 3, 6, 9, 12, 15]),
    make_case("fitc_2d_exponential_farthest_point", "exponential", 2, 30, 13, 1.0, 0.5, 0.005,
              CONSTANT, noise=0.05, rank=8),
    make_case("fitc_2d_matern32_farthest_point_anisotropic_linear", "matern32", 2, 34, 17, 1.2,
              [0.3, 0.8], 0.0, LINEAR, rank=9),
]


def farthest_points(xs, ell, count, name):
    """Farthest-point sampling in the scaled distance, from the sample point
    nearest to the arithmetic mean of the sample points."""
    n, dim = len(xs), len(xs[0])
    centre = [sum(mpf(p[d]) for p in xs) / n for d in range(dim)]

    def unique_best(scores, largest):
        ranked = sorted(range(n), key=lambda i: (-scores[i] if largest else scores[i], i))
        best, second = scores[ranked[0]], scores[ranked[1]]
        if abs(best - second) <= mpf("1e-9") * max(abs(best), abs(second)):
            raise RuntimeError("ambiguous farthest-point selection: %s" % name)
        return ranked[0]

    chosen = [unique_best([scaled_distance(p, centre, ell) for p in xs], False)]
    nearest = [scaled_distance(p, xs[chosen[0]], ell) for p in xs]
    while len(chosen) < count:
        nxt = unique_best(nearest, True)
        chosen.append(nxt)
        nearest = [min(nearest[i], scaled_distance(xs[i], xs[nxt], ell)) for i in range(n)]
    return chosen


def solve_fixed_rank(case):
    cov = covariance_function(case)
    sigma_sq, nugget = mpf(case["sigma_sq"]), mpf(case["nugget"])
    xs, ys = case["points"], [mpf(v) for v in case["values"]]
    n, dim = len(xs), len(xs[0])
    if "inducing" in case:
        inducing = list(case["inducing"])
    else:
        inducing = farthest_points(xs, case["length_scales"], case["rank"], case["name"])
    r = len(inducing)
    exps = exponents(case["trend"], dim)
    p = len(exps)

    k_ii = mpmath.matrix(r, r)
    for a in range(r):
        for b in range(r):
            k_ii[a, b] = cov(xs[inducing[a]], xs[inducing[b]])
    k_ni = mpmath.matrix(n, r)
    for i in range(n):
        for b in range(r):
            k_ni[i, b] = cov(xs[i], xs[inducing[b]])
    kii_inv_kin = solve_columns(k_ii, k_ni.T)          # r x n
    q = k_ni * kii_inv_kin                              # n x n
    lam = [sigma_sq - q[i, i] + nugget for i in range(n)]
    for i in inducing:
        if abs(sigma_sq - q[i, i]) > mpf("1e-50"):
            raise RuntimeError("Q does not reproduce C at an inducing point: %s" % case["name"])
        lam[i] = nugget                                 # exactly
    k_tilde = q.copy()
    for i in range(n):
        k_tilde[i, i] = q[i, i] + lam[i]
    f = trend_matrix(xs, exps)

    k_i_stars = [mpmath.matrix([cov(qp, xs[i]) for i in inducing]) for qp in case["queries"]]
    k_stars = [k_ni * mpmath.lu_solve(k_ii, ks) for ks in k_i_stars]
    phi_stars = [mpmath.matrix(monomials(qp, exps)) for qp in case["queries"]]
    beta, preds, variances = universal_kriging(
        case["name"], k_tilde, f, ys, k_stars, phi_stars, [sigma_sq] * len(k_stars),
        tolerance=mpf("1e-30"))

    # the latent-variable system: no explicit K~, no inverse of Lambda
    size = n + r + p
    latent = mpmath.matrix(size, size)
    for i in range(n):
        latent[i, i] = lam[i]
        for b in range(r):
            latent[i, n + b] = k_ni[i, b]
            latent[n + b, i] = k_ni[i, b]
        for c in range(p):
            latent[i, n + r + c] = f[i, c]
            latent[n + r + c, i] = f[i, c]
    for a in range(r):
        for b in range(r):
            latent[n + a, n + b] = -k_ii[a, b]
    scale = max([abs(v) for v in ys] + [mpf(1)])
    for index, (k_i_star, phi_star) in enumerate(zip(k_i_stars, phi_stars)):
        rhs = mpmath.matrix([0] * n + list(k_i_star) + list(phi_star))
        sol = mpmath.lu_solve(latent, rhs)
        pred2 = sum(sol[i] * ys[i] for i in range(n))
        q_star = (k_i_star.T * mpmath.lu_solve(k_ii, k_i_star))[0]
        var2 = (
            sigma_sq - q_star
            - sum(sol[n + a] * k_i_star[a] for a in range(r))
            - sum(sol[n + r + c] * phi_star[c] for c in range(p))
        )
        if abs(preds[index] - pred2) > mpf("1e-30") * scale:
            raise RuntimeError("fixed-rank predictions disagree: %s query %d" % (case["name"], index))
        if abs(variances[index] - var2) > mpf("1e-30") * max(sigma_sq, mpf(1)):
            raise RuntimeError("fixed-rank variances disagree: %s query %d" % (case["name"], index))

    cond, trend_cond = conditioning(k_tilde, xs, exps)
    sv = mpmath.svd_r(k_ii, compute_uv=False)
    return inducing, beta, preds, variances, cond, trend_cond, max(sv) / min(sv)


# --- tapering ---------------------------------------------------------------

TAPERING_CASES = [
    make_case("taper_2d_matern32_few_neighbours", "matern32", 2, 36, 7, 1.0, 0.4, 0.0, CONSTANT,
              taper_range=0.25),
    make_case("taper_2d_matern32_many_neighbours", "matern32", 2, 36, 7, 1.0, 0.4, 0.0, CONSTANT,
              taper_range=0.9),
    make_case("taper_2d_exponential_linear", "exponential", 2, 32, 3, 2.0, 0.7, 0.01, LINEAR,
              noise=0.1, taper_range=0.45),
    make_case("taper_3d_sqexp_anisotropic", "squared_exponential", 3, 40, 5, 1.0,
              [0.5, 0.9, 0.3], 1e-3, CONSTANT, noise=0.05, taper_range=0.6),
    make_case("taper_1d_matern52", "matern52", 1, 24, 2, 1.5, 0.3, 0.0, CONSTANT,
              taper_range=0.2),
    make_case("taper_4d_exponential", "exponential", 4, 30, 9, 1.0, 0.8, 0.0, CONSTANT,
              taper_range=0.8),
    make_case("taper_2d_rational_quadratic_whole_domain", "rational_quadratic", 2, 26, 19, 1.0,
              0.5, 1e-2, LINEAR, alpha=0.8, noise=0.1, taper_range=4.0),
]


def solve_tapering(case):
    cov = covariance_function(case)
    sigma_sq, nugget = mpf(case["sigma_sq"]), mpf(case["nugget"])
    taper_range = mpf(case["taper_range"])
    xs, ys = case["points"], [mpf(v) for v in case["values"]]
    n, dim = len(xs), len(xs[0])
    exps = exponents(case["trend"], dim)

    def tapered(a, b):
        return cov(a, b) * wendland(euclidean_distance(a, b) / taper_range, dim)

    k = mpmath.matrix(n, n)
    pairs = 0
    for i in range(n):
        for j in range(n):
            k[i, j] = tapered(xs[i], xs[j])
            if i < j and k[i, j] != 0:
                pairs += 1
        k[i, i] += nugget
    f = trend_matrix(xs, exps)
    k_stars = [mpmath.matrix([tapered(qp, p) for p in xs]) for qp in case["queries"]]
    in_range = [sum(1 for v in ks if v != 0) for ks in k_stars]
    phi_stars = [mpmath.matrix(monomials(qp, exps)) for qp in case["queries"]]
    beta, preds, variances = universal_kriging(
        case["name"], k, f, ys, k_stars, phi_stars, [sigma_sq] * len(k_stars))
    cond, trend_cond = conditioning(k, xs, exps)
    return beta, preds, variances, cond, trend_cond, pairs, in_range


# --- HODLR ------------------------------------------------------------------

HODLR_CASES = [
    make_case("hodlr_2d_matern32_small", "matern32", 2, 48, 7, 1.0, 0.4, 1e-3, CONSTANT,
              noise=0.05, leaf_size=6, exact=True),
    make_case("hodlr_2d_matern32_constant", "matern32", 2, 300, 23, 1.0, 0.3, 1e-2, CONSTANT,
              noise=0.1, leaf_size=20),
    make_case("hodlr_2d_exponential_linear", "exponential", 2, 256, 3, 2.0, 0.6, 1e-3, LINEAR,
              noise=0.05, leaf_size=16),
    make_case("hodlr_3d_matern52_anisotropic", "matern52", 3, 240, 5, 1.5, [0.5, 0.9, 0.3], 1e-2,
              CONSTANT, noise=0.1, leaf_size=24),
    make_case("hodlr_1d_sqexp", "squared_exponential", 1, 200, 2, 1.0, 0.08, 1e-2, CONSTANT,
              noise=0.1, leaf_size=16),
    make_case("hodlr_2d_rational_quadratic_linear", "rational_quadratic", 2, 320, 31, 1.0, 0.4,
              5e-3, LINEAR, alpha=1.2, noise=0.05, leaf_size=32),
]

HODLR_TOLERANCES = [1e-6, 1e-10]


def np_correlation(kind, d, alpha):
    if kind == "squared_exponential":
        return np.exp(-d * d)
    if kind == "exponential":
        return np.exp(-d)
    if kind == "matern32":
        u = math.sqrt(3.0) * d
        return (1.0 + u) * np.exp(-u)
    if kind == "matern52":
        u = math.sqrt(5.0) * d
        return (1.0 + u + 5.0 * d * d / 3.0) * np.exp(-u)
    if kind == "rational_quadratic":
        return (1.0 + d * d / (2.0 * alpha)) ** (-alpha)
    raise ValueError(kind)


def solve_dense_float64(case):
    """Exact universal kriging in float64: Cholesky of K, QR of the whitened
    (normalized) trend matrix."""
    xs = np.array(case["points"], dtype=float)
    ys = np.array(case["values"], dtype=float)
    queries = np.array(case["queries"], dtype=float)
    ell = np.array(case["length_scales"], dtype=float)
    n, dim = xs.shape
    exps = exponents(case["trend"], dim)
    sigma_sq, nugget = float(case["sigma_sq"]), float(case["nugget"])

    def cov(a, b):
        d = np.sqrt(np.sum(((a[:, None, :] - b[None, :, :]) / ell) ** 2, axis=2))
        return sigma_sq * np_correlation(case["covariance"], d, case["alpha"])

    k = cov(xs, xs)
    k[np.diag_indices(n)] = sigma_sq + nugget
    lo, hi = xs.min(axis=0), xs.max(axis=0)
    centre, half = (lo + hi) / 2.0, np.where(hi > lo, (hi - lo) / 2.0, 1.0)

    def basis(pts):
        t = (pts - centre) / half
        return np.array([[math.prod(c ** e for c, e in zip(row, exp)) for exp in exps]
                         for row in t])

    chol = np.linalg.cholesky(k)
    w = sla.solve_triangular(chol, basis(xs), lower=True)
    z = sla.solve_triangular(chol, ys, lower=True)
    qr_q, qr_r = np.linalg.qr(w)
    beta = sla.solve_triangular(qr_r, qr_q.T @ z, lower=False)
    resid = z - w @ beta
    k_star = cov(queries, xs)                                    # nq x n
    zs = sla.solve_triangular(chol, k_star.T, lower=True)        # n x nq
    phi = basis(queries)                                         # nq x p
    preds = phi @ beta + zs.T @ resid
    u = phi - zs.T @ w
    t = sla.solve_triangular(qr_r, u.T, trans="T", lower=False)  # p x nq
    variances = sigma_sq - np.sum(zs * zs, axis=0) + np.sum(t * t, axis=0)
    sv = np.linalg.svd(k, compute_uv=False)
    sw = np.linalg.svd(w, compute_uv=False)
    return {
        "predictions": preds, "variances": np.maximum(variances, 0.0),
        "condition_number": sv[0] / sv[-1], "trend_condition": sw[0] / sw[-1],
        "frobenius_ratio": float(np.linalg.norm(k, "fro") / sv[0]),
    }


def solve_exact_mpmath(case):
    cov = covariance_function(case)
    sigma_sq, nugget = mpf(case["sigma_sq"]), mpf(case["nugget"])
    xs, ys = case["points"], [mpf(v) for v in case["values"]]
    n, dim = len(xs), len(xs[0])
    exps = exponents(case["trend"], dim)
    k = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(i + 1):
            k[i, j] = cov(xs[i], xs[j])
            k[j, i] = k[i, j]
        k[i, i] += nugget
    f = trend_matrix(xs, exps)
    k_stars = [mpmath.matrix([cov(qp, p) for p in xs]) for qp in case["queries"]]
    phi_stars = [mpmath.matrix(monomials(qp, exps)) for qp in case["queries"]]
    _, preds, variances = universal_kriging(
        case["name"], k, f, ys, k_stars, phi_stars, [sigma_sq] * len(k_stars))
    cond, trend_cond = conditioning(k, xs, exps)
    return preds, variances, cond, trend_cond


def main():
    local_rows = []
    for case in LOCAL_CASES:
        preds, variances, neighbours, conds, trend_conds = solve_local(case)
        row = base_row(case)
        row["max_neighbors"] = case["max_neighbors"]
        row["neighbours"] = neighbours
        row["predictions"] = [fmt(v) for v in preds]
        row["variances"] = [fmt(v) for v in variances]
        row["condition_numbers"] = [short(v) for v in conds]
        row["trend_conditions"] = [short(v) for v in trend_conds]
        local_rows.append(row)
        print("local      %-48s n=%3d k=%2d cond(K)<=%-9s cond(trend)<=%s" % (
            case["name"], len(case["points"]), case["max_neighbors"],
            mpmath.nstr(max(conds), 4), mpmath.nstr(max(trend_conds), 4)))

    fixed_rows = []
    for case in FIXED_RANK_CASES:
        inducing, beta, preds, variances, cond, trend_cond, inducing_cond = solve_fixed_rank(case)
        row = base_row(case)
        row["selection"] = "explicit" if "inducing" in case else "farthest_point"
        row["inducing"] = inducing
        row["beta"] = [fmt(v) for v in beta]
        row["predictions"] = [fmt(v) for v in preds]
        row["variances"] = [fmt(v) for v in variances]
        row["condition_number"] = short(cond)
        row["trend_condition"] = short(trend_cond)
        row["inducing_condition"] = short(inducing_cond)
        fixed_rows.append(row)
        print("fixed_rank %-48s n=%3d r=%2d cond(K~)=%-9s cond(K_II)=%-9s cond(trend)=%s" % (
            case["name"], len(case["points"]), len(inducing), mpmath.nstr(cond, 4),
            mpmath.nstr(inducing_cond, 4), mpmath.nstr(trend_cond, 4)))

    taper_rows = []
    for case in TAPERING_CASES:
        beta, preds, variances, cond, trend_cond, pairs, in_range = solve_tapering(case)
        n = len(case["points"])
        row = base_row(case)
        row["taper_range"] = repr(float(case["taper_range"]))
        row["beta"] = [fmt(v) for v in beta]
        row["predictions"] = [fmt(v) for v in preds]
        row["variances"] = [fmt(v) for v in variances]
        row["condition_number"] = short(cond)
        row["trend_condition"] = short(trend_cond)
        row["nonzero_pairs"] = pairs
        row["samples_in_range_of_query"] = in_range
        taper_rows.append(row)
        print("tapering   %-48s n=%3d range=%-5s pairs=%4d of %4d cond(K~)=%-9s cond(trend)=%s" % (
            case["name"], n, case["taper_range"], pairs, n * (n - 1) // 2,
            mpmath.nstr(cond, 4), mpmath.nstr(trend_cond, 4)))

    hodlr_rows = []
    for case in HODLR_CASES:
        dense = solve_dense_float64(case)
        row = base_row(case)
        row["leaf_size"] = case["leaf_size"]
        row["tolerances"] = [repr(t) for t in HODLR_TOLERANCES]
        row["frobenius_ratio"] = short(dense["frobenius_ratio"])
        if case.get("exact"):
            preds, variances, cond, trend_cond = solve_exact_mpmath(case)
            scale = max(max(abs(v) for v in case["values"]), 1.0)
            bound = 4.0 * float(cond) * float(trend_cond) * EPS
            worst = 0.0
            for i in range(len(preds)):
                worst = max(worst, abs(dense["predictions"][i] - float(preds[i])) / scale)
                worst = max(worst, abs(dense["variances"][i] - float(variances[i]))
                            / max(float(case["sigma_sq"]), float(max(variances))))
            if worst > bound:
                raise RuntimeError("float64 and mpmath disagree: %s (%.3e > %.3e)" % (
                    case["name"], worst, bound))
            row["reference"] = "mpmath"
            row["float64_agreement"] = "%.3e" % worst
            row["predictions"] = [fmt(v) for v in preds]
            row["variances"] = [fmt(v) for v in variances]
            row["condition_number"] = short(cond)
            row["trend_condition"] = short(trend_cond)
            note = "mpmath; float64 differs by %.2e (bound %.2e)" % (worst, bound)
        else:
            row["reference"] = "float64"
            row["predictions"] = [fmt(float(v)) for v in dense["predictions"]]
            row["variances"] = [fmt(float(v)) for v in dense["variances"]]
            row["condition_number"] = short(dense["condition_number"])
            row["trend_condition"] = short(dense["trend_condition"])
            note = "float64"
        hodlr_rows.append(row)
        print("hodlr      %-48s n=%3d leaf=%2d cond(K)=%-9s cond(trend)=%-7s |K|_F/|K|_2=%-6s %s" % (
            case["name"], len(case["points"]), case["leaf_size"], row["condition_number"],
            row["trend_condition"], row["frobenius_ratio"], note))

    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_fast_kriging.py",
            "mpmath": mpmath.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "note": (
                "approximate kriging for large data sets: local neighbourhoods, FITC "
                "fixed-rank model, tapered covariance, exact model for the hierarchical "
                "factorization; predictions and variances of the noise-free field; 17 "
                "significant digits"
            ),
        },
        "local": local_rows,
        "fixed_rank": fixed_rows,
        "tapering": taper_rows,
        "hodlr": hodlr_rows,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.normpath(os.path.join(
        here, "..", "..", "scirs2-interpolate", "tests", "data", "fast_kriging_reference.json"))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print("wrote %s: %d local, %d fixed-rank, %d tapering, %d hodlr cases" % (
        os.path.relpath(out_path, os.path.join(here, "..", "..")), len(local_rows),
        len(fixed_rows), len(taper_rows), len(hodlr_rows)))


if __name__ == "__main__":
    main()
