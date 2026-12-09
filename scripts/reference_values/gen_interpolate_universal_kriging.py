#!/usr/bin/env python3
"""Reference values for universal kriging with anisotropic covariances
(`scirs2_interpolate::advanced::enhanced_kriging`).

Model
-----
``y_i = phi(x_i)' beta + f(x_i) + e_i`` with a polynomial trend ``phi``, a
zero-mean Gaussian process ``f`` with covariance ``C(x, x') = sigma_sq *
rho(d(x, x'))`` and independent noise ``e_i`` of variance ``nugget``.

Anisotropic distance: with the rotation ``Q = G_(0,1)(a_1) G_(0,2)(a_2) ...
G_(d-2,d-1)(a_m)`` (plane rotations in lexicographic order of the planes;
``G_(i,j)(a)`` is the identity except ``[i,i] = [j,j] = cos a``, ``[i,j] =
-sin a``, ``[j,i] = sin a``), ``u = Q' (x - x')`` and ``d = sqrt(sum_k
(u_k / length_scale_k)^2)``: the columns of ``Q`` are the principal axes and
``length_scale_k`` is the range along axis ``k``.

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
    custom(n)  every monomial of total degree <= n, exponent vectors in
               ascending lexicographic order (first coordinate slowest)

Trend priors: ``flat`` (improper, the classical universal kriging),
``normal(m, s)`` (independent N(m, s^2) on every coefficient) and
``fixed(v)`` (every coefficient known and equal to v: simple kriging).

With ``K = C(X, X) + nugget I``, ``F`` the trend matrix, ``A = F' K^-1 F``,
prior precision ``L`` (0 for flat, ``I / s^2`` for normal):

    beta        = (A + L)^-1 (F' K^-1 y + L m)
    prediction  = phi*' beta + k*' K^-1 (y - F beta)
    covariance  = C(x_a, x_b) - k_a' K^-1 k_b + u_a' (A + L)^-1 u_b,
                  u = phi* - F' K^-1 k*
    (fixed: beta = v, no third term)

for the noise-free field ``phi' beta + f``.  Every case is solved a second
time by an independent formulation -- flat: the augmented system
``[[K, F], [F', 0]] [lambda; mu] = [k*; phi*]``; normal: the Gaussian process
with covariance ``C + s^2 phi phi'`` and mean ``phi' m``; fixed: an LU solve
instead of the Cholesky-free formulas -- and the two must agree to 1e-40.

Log marginal likelihood (``r = y - F beta``):
    flat    -r' K^-1 r / 2 - log|K| / 2 - log|A| / 2 - (n - p) log(2 pi) / 2
            (the restricted likelihood: beta integrated out under a flat
            prior on the monomial coefficients)
    normal  log N(y; F m, K + s^2 F F')
    fixed   log N(y; F v, K)

Section ``map`` holds maximum-a-posteriori hyperparameters (overall length
scale, sigma_sq, nugget) under the priors of each case, found with SciPy
(multi-start L-BFGS-B, polished by Nelder-Mead; a second optimum with the
same value to 1e-6 is an error, as is an optimum on the search box) on an independent float64 implementation of
the objective ``log marginal likelihood + sum of log prior densities``.

Writes ``scirs2-interpolate/tests/data/universal_kriging_reference.json``,
read by ``scirs2-interpolate/tests/universal_kriging_reference.rs``.  Inputs
are written as the ``repr`` of doubles, results with 17 significant digits.
Deterministic: no random numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_universal_kriging.py
"""

import itertools
import json
import math
import os

import mpmath
import numpy as np
from mpmath import mp, mpf
from scipy import optimize

mp.dps = 60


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
    primes = (2, 3, 5)
    return [[halton(i + 1 + offset, primes[d]) for d in range(dim)] for i in range(n)]


def wobble(i):
    # deterministic pseudo-noise in [-0.5, 0.5)
    return ((i * 7919 + i * i * 104729) % 10007) / 10007.0 - 0.5


def field(p):
    # trend plus a smooth bump, plain double arithmetic
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    z = p[2] if len(p) > 2 else 0.5
    return (
        0.7 + 1.3 * x - 0.9 * y + 0.4 * z
        + 0.8 * x * y - 0.5 * x * x
        + 0.6 * math.sin(3.0 * x + 1.0) * math.cos(2.0 * y - 0.5)
    )


# ---------------------------------------------------------------------------
# Model pieces (mpmath)
# ---------------------------------------------------------------------------

def rotation(dim, angles):
    """Q = product of the plane rotations, planes in lexicographic order."""
    q = mpmath.eye(dim)
    planes = [(i, j) for i in range(dim) for j in range(i + 1, dim)]
    if len(angles) != len(planes):
        raise ValueError("expected %d angles" % len(planes))
    for (i, j), a in zip(planes, angles):
        g = mpmath.eye(dim)
        c, s = mpmath.cos(mpf(a)), mpmath.sin(mpf(a))
        g[i, i], g[j, j], g[i, j], g[j, i] = c, c, -s, s
        q = q * g
    return q


def scaled_distance(a, b, q, length_scales):
    dim = len(a)
    delta = [mpf(a[k]) - mpf(b[k]) for k in range(dim)]
    total = mpf(0)
    for k in range(dim):
        u = sum(q[i, k] * delta[i] for i in range(dim))  # (Q' delta)_k
        total += (u / mpf(length_scales[k])) ** 2
    return mpmath.sqrt(total)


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
    if kind == "custom":
        degree = trend["degree"]
        return [e for e in itertools.product(range(degree + 1), repeat=dim) if sum(e) <= degree]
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


def solve_case(case):
    xs, queries = case["points"], case["queries"]
    ys = [mpf(v) for v in case["values"]]
    n, dim = len(xs), len(xs[0])
    sigma_sq, nugget, alpha = mpf(case["sigma_sq"]), mpf(case["nugget"]), case["alpha"]
    q = rotation(dim, case["angles"])
    ell = case["length_scales"]
    kind = case["covariance"]

    def cov(a, b):
        return sigma_sq * correlation(kind, scaled_distance(a, b, q, ell), alpha)

    k = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k[i, j] = cov(xs[i], xs[j])
        k[i, i] += nugget
    exps = exponents(case["trend"], dim)
    p = len(exps)
    f = mpmath.matrix(n, p)
    for i in range(n):
        row = monomials(xs[i], exps)
        for j in range(p):
            f[i, j] = row[j]
    y = mpmath.matrix(ys)
    kinv_f = solve_columns(k, f)
    kinv_y = mpmath.lu_solve(k, y)
    a = f.T * kinv_f
    prior = case["trend_prior"]
    two_pi = 2 * mpmath.pi
    log_det_k = mpmath.log(mpmath.det(k))

    if prior["kind"] == "flat":
        precision = mpmath.zeros(p, p)
        beta = mpmath.lu_solve(a, f.T * kinv_y)
        gram_inverse = mpmath.inverse(a)
        r = y - f * beta
        lml = (
            -(r.T * mpmath.lu_solve(k, r))[0] / 2
            - log_det_k / 2
            - mpmath.log(mpmath.det(a)) / 2
            - (n - p) * mpmath.log(two_pi) / 2
        )
    elif prior["kind"] == "normal":
        m, s = mpf(prior["mean"]), mpf(prior["std"])
        precision = mpmath.eye(p) / (s * s)
        prior_mean = mpmath.matrix([m] * p)
        beta = mpmath.lu_solve(a + precision, f.T * kinv_y + precision * prior_mean)
        gram_inverse = mpmath.inverse(a + precision)
        k_tilde = k + s * s * f * f.T
        r0 = y - f * prior_mean
        lml = (
            -(r0.T * mpmath.lu_solve(k_tilde, r0))[0] / 2
            - mpmath.log(mpmath.det(k_tilde)) / 2
            - n * mpmath.log(two_pi) / 2
        )
    elif prior["kind"] == "fixed":
        beta = mpmath.matrix([mpf(prior["value"])] * p)
        gram_inverse = mpmath.zeros(p, p)
        r = y - f * beta
        lml = (
            -(r.T * mpmath.lu_solve(k, r))[0] / 2
            - log_det_k / 2
            - n * mpmath.log(two_pi) / 2
        )
    else:
        raise ValueError(prior["kind"])

    weights = mpmath.lu_solve(k, y - f * beta)
    nq = len(queries)
    k_star = [mpmath.matrix([cov(qp, xs[i]) for i in range(n)]) for qp in queries]
    phi_star = [mpmath.matrix(monomials(qp, exps)) for qp in queries]
    kinv_k_star = [mpmath.lu_solve(k, ks) for ks in k_star]
    u = [phi_star[i] - f.T * kinv_k_star[i] for i in range(nq)]
    preds = [(phi_star[i].T * beta)[0] + (k_star[i].T * weights)[0] for i in range(nq)]
    covariance = mpmath.matrix(nq, nq)
    for i in range(nq):
        for j in range(nq):
            covariance[i, j] = (
                cov(queries[i], queries[j])
                - (k_star[i].T * kinv_k_star[j])[0]
                + (u[i].T * gram_inverse * u[j])[0]
            )

    # --- the second formulation -------------------------------------------
    tolerance = mpf("1e-40")
    scale = max([abs(v) for v in ys] + [mpf(1)])
    for i in range(nq):
        if prior["kind"] == "flat":
            aug = mpmath.matrix(n + p, n + p)
            for r_ in range(n):
                for c_ in range(n):
                    aug[r_, c_] = k[r_, c_]
                for c_ in range(p):
                    aug[r_, n + c_] = f[r_, c_]
                    aug[n + c_, r_] = f[r_, c_]
            rhs = mpmath.matrix(list(k_star[i]) + list(phi_star[i]))
            sol = mpmath.lu_solve(aug, rhs)
            pred2 = sum(sol[j] * ys[j] for j in range(n))
            var2 = (
                sigma_sq
                - sum(sol[j] * k_star[i][j] for j in range(n))
                - sum(sol[n + j] * phi_star[i][j] for j in range(p))
            )
        elif prior["kind"] == "normal":
            m, s = mpf(prior["mean"]), mpf(prior["std"])
            k_tilde = k + s * s * f * f.T
            ks_tilde = k_star[i] + s * s * f * phi_star[i]
            prior_mean = mpmath.matrix([m] * p)
            pred2 = (phi_star[i].T * prior_mean)[0] + (
                ks_tilde.T * mpmath.lu_solve(k_tilde, y - f * prior_mean)
            )[0]
            var2 = (
                sigma_sq
                + s * s * (phi_star[i].T * phi_star[i])[0]
                - (ks_tilde.T * mpmath.lu_solve(k_tilde, ks_tilde))[0]
            )
        else:
            kinv = mpmath.inverse(k)
            pred2 = (phi_star[i].T * beta)[0] + (k_star[i].T * kinv * (y - f * beta))[0]
            var2 = sigma_sq - (k_star[i].T * kinv * k_star[i])[0]
        if abs(preds[i] - pred2) > tolerance * scale:
            raise RuntimeError("predictions disagree: %s query %d" % (case["name"], i))
        if abs(covariance[i, i] - var2) > tolerance * max(sigma_sq, mpf(1)):
            raise RuntimeError("variances disagree: %s query %d" % (case["name"], i))
        if covariance[i, i] < -tolerance:
            raise RuntimeError("negative variance: %s query %d" % (case["name"], i))

    # --- conditioning, for the tolerances of the test ------------------------
    lo = [min(pt[d] for pt in xs) for d in range(dim)]
    hi = [max(pt[d] for pt in xs) for d in range(dim)]
    centre = [(a_ + b_) / 2 for a_, b_ in zip(lo, hi)]
    half = [(b_ - a_) / 2 if b_ > a_ else 1.0 for a_, b_ in zip(lo, hi)]
    chol = mpmath.cholesky(k)
    f_norm = mpmath.matrix(n, p)
    for i in range(n):
        row = normalized_monomials(xs[i], exps, centre, half)
        for j in range(p):
            f_norm[i, j] = row[j]
    whitened = solve_columns(chol, f_norm)
    sv_k = mpmath.svd_r(k, compute_uv=False)
    sv_w = mpmath.svd_r(whitened, compute_uv=False)
    # Coefficients of the original monomials are the image of the coefficients of
    # the normalized ones under the change of basis T (f_norm = f T); far from the
    # origin the sum cancels.  (|T| |beta_norm|)_i is the size of the terms that
    # coefficient i is the sum of: the scale of its rounding error.
    if prior["kind"] == "fixed":
        beta_scale = [abs(beta[i]) for i in range(p)]
    else:
        to_raw = solve_columns(f.T * f, f.T * f_norm)
        beta_norm = mpmath.lu_solve(to_raw, beta)
        beta_scale = [
            sum(abs(to_raw[i, j]) * abs(beta_norm[j]) for j in range(p)) for i in range(p)
        ]
    return {
        "beta_scale": beta_scale,
        "beta": [beta[i] for i in range(p)],
        "predictions": preds,
        "covariance": [[covariance[i, j] for j in range(nq)] for i in range(nq)],
        "log_marginal_likelihood": lml,
        "condition_number": max(sv_k) / min(sv_k),
        "trend_condition": max(sv_w) / min(sv_w),
    }


def fmt(v):
    v = mpf(v)
    return mpmath.nstr(v, 17, min_fixed=0, max_fixed=0, strip_zeros=False) if v != 0 else "0"


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def make_case(name, kind, dim, n, offset, sigma_sq, length_scales, nugget, trend,
              angles=None, alpha=1.0, noise=0.0, trend_prior=None, shift=None, spread=1.0):
    xs = points(n, dim, offset)
    if shift is not None:
        xs = [[shift[d] + spread * c for d, c in enumerate(p)] for p in xs]
    base = points(n, dim, offset)
    ys = [field(p) + noise * wobble(i + 1) for i, p in enumerate(base)]
    extra = points(4, dim, 1000 + offset)
    if shift is not None:
        extra = [[shift[d] + spread * c for d, c in enumerate(p)] for p in extra]
    queries = [list(xs[0]), list(xs[n // 2]), [c + 1e-3 * spread for c in xs[1]]]
    queries += extra
    origin = shift if shift is not None else [0.0] * dim
    queries.append([origin[d] + spread * 1.6 for d in range(dim)])
    queries.append([origin[d] - spread * 0.8 for d in range(dim)])
    if angles is None:
        angles = [0.0] * (dim * (dim - 1) // 2)
    if not isinstance(length_scales, list):
        length_scales = [length_scales] * dim
    return {
        "name": name, "covariance": kind, "sigma_sq": sigma_sq, "length_scales": length_scales,
        "angles": angles, "nugget": nugget, "alpha": alpha, "trend": trend,
        "trend_prior": trend_prior or {"kind": "flat"},
        "points": xs, "values": ys, "queries": queries,
    }


CONSTANT = {"kind": "constant"}
LINEAR = {"kind": "linear"}
QUADRATIC = {"kind": "quadratic"}

CASES = [
    make_case("constant_2d_matern32", "matern32", 2, 20, 7, 1.0, 0.4, 0.0, CONSTANT),
    make_case("linear_2d_exponential", "exponential", 2, 18, 3, 2.0, 0.7, 0.0, LINEAR),
    make_case("quadratic_2d_matern52_nugget", "matern52", 2, 24, 11, 1.5, 0.35, 0.02, QUADRATIC,
              noise=0.2),
    make_case("rotated_2d_matern32", "matern32", 2, 20, 17, 1.0, [0.8, 0.2], 0.0, CONSTANT,
              angles=[0.6]),
    make_case("rotated_3d_sqexp_linear", "squared_exponential", 3, 26, 5, 1.0, [0.5, 0.9, 0.3],
              1e-3, LINEAR, angles=[0.3, -0.5, 1.1], noise=0.05),
    make_case("linear_1d_rational_quadratic", "rational_quadratic", 1, 10, 2, 1.0, 0.3, 0.0,
              LINEAR, alpha=1.5),
    make_case("cubic_1d_exponential", "exponential", 1, 12, 9, 0.5, 0.4, 0.0,
              {"kind": "custom", "degree": 3}),
    make_case("custom2_2d_matern52", "matern52", 2, 16, 13, 1.0, 0.5, 1e-4,
              {"kind": "custom", "degree": 2}),
    make_case("shifted_2d_quadratic", "exponential", 2, 22, 19, 3.0, [6.0, 9.0], 0.0, QUADRATIC,
              shift=[1.0e4, -3.0e3], spread=10.0),
    make_case("normal_prior_linear_2d", "matern32", 2, 15, 23, 1.0, 0.5, 0.01, LINEAR,
              noise=0.1, trend_prior={"kind": "normal", "mean": 0.5, "std": 2.0}),
    make_case("fixed_mean_2d", "exponential", 2, 14, 29, 0.8, 0.45, 0.0, CONSTANT,
              trend_prior={"kind": "fixed", "value": 0.9}),
    make_case("three_points_plane", "matern32", 2, 3, 31, 1.0, 0.6, 0.0, LINEAR),
    make_case("anisotropic_axis_aligned_linear", "matern52", 2, 20, 37, 2.5, [0.15, 1.2], 0.005,
              LINEAR, noise=0.1),
]


# ---------------------------------------------------------------------------
# Maximum a posteriori hyperparameters (float64, SciPy)
# ---------------------------------------------------------------------------

def log_prior(prior, x):
    kind = prior["kind"]
    if kind == "uniform":
        return 0.0 if prior["low"] <= x <= prior["high"] else -math.inf
    if kind == "normal":
        return -((x - prior["mean"]) ** 2) / (2.0 * prior["std"] ** 2)
    if kind == "gamma":
        return (prior["shape"] - 1.0) * math.log(x) - x / prior["scale"]
    if kind == "inverse_gamma":
        return -(prior["shape"] + 1.0) * math.log(x) - prior["scale"] / x
    raise ValueError(kind)


def np_rotation(dim, angles):
    q = np.eye(dim)
    planes = [(i, j) for i in range(dim) for j in range(i + 1, dim)]
    for (i, j), a in zip(planes, angles):
        g = np.eye(dim)
        g[i, i] = g[j, j] = math.cos(a)
        g[i, j], g[j, i] = -math.sin(a), math.sin(a)
        q = q @ g
    return q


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


def map_problem(case):
    xs = np.array(case["points"], dtype=float)
    ys = np.array(case["values"], dtype=float)
    n, dim = xs.shape
    exps = exponents(case["trend"], dim)
    f = np.array([[math.prod(c ** e for c, e in zip(p, exp)) for exp in exps] for p in xs])
    p = f.shape[1]
    ratios = np.array(case["length_scale_ratios"], dtype=float)
    ratios = ratios / math.exp(np.mean(np.log(ratios)))  # geometric mean 1
    q = np_rotation(dim, case["angles"])
    rotated = (xs[:, None, :] - xs[None, :, :]) @ q
    priors = case["priors"]
    free = [name for name in ("length_scale", "sigma_sq", "nugget") if priors[name]["kind"] != "fixed"]

    def unpack(log_values):
        theta = {}
        it = iter(log_values)
        for name in ("length_scale", "sigma_sq", "nugget"):
            if priors[name]["kind"] == "fixed":
                theta[name] = priors[name]["value"]
            else:
                theta[name] = math.exp(next(it))
        return theta

    def log_marginal(theta):
        d = np.sqrt(np.sum((rotated / (theta["length_scale"] * ratios)) ** 2, axis=2))
        k = theta["sigma_sq"] * np_correlation(case["covariance"], d, case["alpha"])
        k[np.diag_indices(n)] = theta["sigma_sq"] + theta["nugget"]
        try:
            chol = np.linalg.cholesky(k)
        except np.linalg.LinAlgError:
            return -math.inf
        w = np.linalg.solve(chol, f)
        z = np.linalg.solve(chol, ys)
        qr_q, qr_r = np.linalg.qr(w)
        resid = z - qr_q @ (qr_q.T @ z)
        return (
            -0.5 * float(resid @ resid)
            - float(np.sum(np.log(np.diag(chol))))
            - float(np.sum(np.log(np.abs(np.diag(qr_r)))))
            - 0.5 * (n - p) * math.log(2.0 * math.pi)
        )

    def objective(log_values):
        theta = unpack(log_values)
        total = log_marginal(theta)
        for name in free:
            total += log_prior(priors[name], theta[name])
        return total

    return free, unpack, log_marginal, objective


def solve_map(case):
    free, unpack, log_marginal, objective = map_problem(case)
    bounds = [case["search_box"][name] for name in free]
    log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in bounds]

    def negative(v):
        value = objective(v)
        return 1e300 if not math.isfinite(value) else -value

    lows = [b[0] for b in log_bounds]
    highs = [b[1] for b in log_bounds]
    grids = [np.linspace(lo, hi, 5)[1:-1] for lo, hi in log_bounds]
    results = []
    for start in itertools.product(*grids):
        if not math.isfinite(objective(start)):
            continue
        res = optimize.minimize(negative, np.array(start), method="L-BFGS-B", bounds=log_bounds,
                                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500})
        res = optimize.minimize(negative, res.x, method="Nelder-Mead",
                                options={"xatol": 1e-10, "fatol": 1e-14, "maxfev": 3000})
        x = np.clip(res.x, lows, highs)
        results.append((negative(x), x))
    results.sort(key=lambda item: item[0])
    best_value, best = results[0]
    # a second basin with (nearly) the same value would make the reference ambiguous
    for value, x in results:
        if value - best_value < 1e-6 and np.max(np.abs(x - best)) > 1e-3:
            raise RuntimeError("the optimum of %s is not unique" % case["name"])
    # polish: restart Nelder-Mead from the best point with small simplices
    for step in (1e-2, 1e-3, 1e-4):
        simplex = np.vstack([best] + [best + step * np.eye(len(best))[i] for i in range(len(best))])
        res = optimize.minimize(negative, best, method="Nelder-Mead",
                                options={"xatol": 1e-13, "fatol": 1e-15, "maxfev": 6000,
                                         "initial_simplex": simplex})
        x = np.clip(res.x, lows, highs)
        if negative(x) <= best_value:
            best_value, best = negative(x), x
    for (lo, hi), v in zip(log_bounds, best):
        if v - lo < 1e-6 or hi - v < 1e-6:
            raise RuntimeError("the optimum of %s is on the search box" % case["name"])
    theta = unpack(best)
    return theta, log_marginal(theta), -best_value, len(results)


def make_map_case(name, kind, dim, n, offset, trend, priors, search_box, ratios=None,
                  angles=None, alpha=1.0, noise=0.1):
    xs = points(n, dim, offset)
    ys = [field(p) + noise * wobble(i + 1) for i, p in enumerate(xs)]
    return {
        "name": name, "covariance": kind, "alpha": alpha, "trend": trend,
        "length_scale_ratios": ratios or [1.0] * dim,
        "angles": angles or [0.0] * (dim * (dim - 1) // 2),
        "priors": priors, "search_box": search_box, "points": xs, "values": ys,
    }


MAP_CASES = [
    make_map_case(
        "map_matern32_2d_proper_priors", "matern32", 2, 30, 41, CONSTANT,
        {
            "length_scale": {"kind": "gamma", "shape": 3.0, "scale": 0.2},
            "sigma_sq": {"kind": "inverse_gamma", "shape": 3.0, "scale": 2.0},
            "nugget": {"kind": "gamma", "shape": 2.0, "scale": 0.01},
        },
        {"length_scale": [1e-2, 1e2], "sigma_sq": [1e-4, 1e4], "nugget": [1e-8, 1e2]},
    ),
    make_map_case(
        "map_sqexp_1d_uniform_fixed_nugget", "squared_exponential", 1, 25, 43, LINEAR,
        {
            "length_scale": {"kind": "uniform", "low": 0.02, "high": 3.0},
            "sigma_sq": {"kind": "uniform", "low": 1e-3, "high": 50.0},
            "nugget": {"kind": "fixed", "value": 1e-3},
        },
        {"length_scale": [0.02, 3.0], "sigma_sq": [1e-3, 50.0]},
        noise=0.05,
    ),
    make_map_case(
        "map_exponential_2d_rotated", "exponential", 2, 24, 47, CONSTANT,
        {
            "length_scale": {"kind": "normal", "mean": 0.5, "std": 0.2},
            "sigma_sq": {"kind": "gamma", "shape": 2.0, "scale": 0.5},
            "nugget": {"kind": "inverse_gamma", "shape": 2.0, "scale": 0.01},
        },
        {"length_scale": [1e-2, 1e2], "sigma_sq": [1e-4, 1e4], "nugget": [1e-8, 1e2]},
        ratios=[2.0, 0.5], angles=[0.4],
    ),
]


def main():
    rows = []
    for case in CASES:
        result = solve_case(case)
        row = {
            "name": case["name"],
            "covariance": case["covariance"],
            "trend": case["trend"],
            "trend_prior": {
                key: (value if key == "kind" else repr(float(value)))
                for key, value in case["trend_prior"].items()
            },
            "sigma_sq": repr(float(case["sigma_sq"])),
            "nugget": repr(float(case["nugget"])),
            "alpha": repr(float(case["alpha"])),
            "length_scales": [repr(float(v)) for v in case["length_scales"]],
            "angles": [repr(float(v)) for v in case["angles"]],
            "points": [[repr(c) for c in p] for p in case["points"]],
            "values": [repr(v) for v in case["values"]],
            "queries": [[repr(c) for c in q] for q in case["queries"]],
            "beta": [fmt(v) for v in result["beta"]],
            "predictions": [fmt(v) for v in result["predictions"]],
            "covariance_matrix": [[fmt(v) for v in r] for r in result["covariance"]],
            "log_marginal_likelihood": fmt(result["log_marginal_likelihood"]),
            "condition_number": mpmath.nstr(result["condition_number"], 6),
            "trend_condition": mpmath.nstr(result["trend_condition"], 6),
            "beta_scale": [mpmath.nstr(v, 6) for v in result["beta_scale"]],
        }
        rows.append(row)
        print("%-34s n=%2d p=%2d cond(K)=%-9s cond(trend)=%-9s lml=%s" % (
            case["name"], len(case["points"]), len(result["beta"]),
            mpmath.nstr(result["condition_number"], 4),
            mpmath.nstr(result["trend_condition"], 4),
            mpmath.nstr(result["log_marginal_likelihood"], 10)))

    map_rows = []
    for case in MAP_CASES:
        theta, lml, objective_value, starts = solve_map(case)
        priors = {
            name: {key: (value if key == "kind" else repr(float(value))) for key, value in prior.items()}
            for name, prior in case["priors"].items()
        }
        map_rows.append({
            "name": case["name"],
            "covariance": case["covariance"],
            "alpha": repr(float(case["alpha"])),
            "trend": case["trend"],
            "length_scale_ratios": [repr(float(v)) for v in case["length_scale_ratios"]],
            "angles": [repr(float(v)) for v in case["angles"]],
            "priors": priors,
            "points": [[repr(c) for c in p] for p in case["points"]],
            "values": [repr(v) for v in case["values"]],
            "length_scale": repr(theta["length_scale"]),
            "sigma_sq": repr(theta["sigma_sq"]),
            "nugget": repr(theta["nugget"]),
            "log_marginal_likelihood": repr(lml),
        })
        print("%-34s starts=%3d  length_scale=%.9g sigma_sq=%.9g nugget=%.9g  lml=%.10g  objective=%.10g" % (
            case["name"], starts, theta["length_scale"], theta["sigma_sq"], theta["nugget"], lml,
            objective_value))

    levels = ["0.025", "0.05", "0.5", "0.9", "0.975"]
    quantiles = {
        level: fmt(mpmath.sqrt(2) * mpmath.erfinv(2 * mpf(level) - 1)) for level in levels
    }
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_universal_kriging.py",
            "mpmath": mpmath.__version__,
            "note": (
                "universal kriging with anisotropic covariances: trend coefficients, "
                "predictions and posterior covariance of the noise-free field, log "
                "marginal likelihood; maximum-a-posteriori hyperparameters; 17 "
                "significant digits"
            ),
        },
        "normal_quantiles": quantiles,
        "cases": rows,
        "map": map_rows,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.normpath(os.path.join(
        here, "..", "..", "scirs2-interpolate", "tests", "data", "universal_kriging_reference.json"))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print("wrote %s: %d cases, %d map cases" % (
        os.path.relpath(out_path, os.path.join(here, "..", "..")), len(rows), len(map_rows)))


if __name__ == "__main__":
    main()
