#!/usr/bin/env python3
"""Reference values for ordinary kriging (`scirs2_interpolate::advanced::kriging`).

Model: a Gaussian process with unknown constant mean and covariance
``C(r) = sigma_sq * k(r / length_scale)``; observations carry independent noise
of variance ``nugget``.  With ``K = C(X, X) + nugget I``, ``k* = C(x*, X)``,
``w = K^-1 1`` and ``s = 1' w``:

    mean        mu  = w' y / s                                   (generalized least squares)
    prediction  f(x*) = mu + k*' K^-1 (y - mu 1)
    variance    v(x*) = sigma_sq - k*' K^-1 k* + (1 - w' k*)^2 / s

(the variance of the noise-free field at x*, including the uncertainty of the
mean).  Every case is solved twice at 60 digits: by the formulas above and by
the augmented system ``[[K, 1], [1', 0]] [lambda; m] = [k*; 1]`` with
``f = lambda' y`` and ``v = sigma_sq - lambda' k* - m``; the two must agree to
1e-40.  The 2-norm condition number of ``K`` is recorded so that a test can
scale its tolerance, and the exact 1-norm condition number
``|K|_1 |K^-1|_1`` as the reference for ``KrigingInterpolator::condition_number``.

Covariance functions (r = Euclidean distance, t = r / length_scale):
    squared_exponential  sigma_sq exp(-t^2)
    exponential          sigma_sq exp(-t)
    matern32             sigma_sq (1 + sqrt(3) t) exp(-sqrt(3) t)
    matern52             sigma_sq (1 + sqrt(5) t + 5 t^2 / 3) exp(-sqrt(5) t)
    rational_quadratic   sigma_sq (1 + t^2 / (2 alpha))^(-alpha)

Writes ``scirs2-interpolate/tests/data/kriging_reference.json``, read by
``scirs2-interpolate/tests/kriging_reference.rs``.  Every input is written as
the ``repr`` of a double and every result with 17 significant digits.
Deterministic: no random numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_kriging.py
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
    # smooth test function of up to three coordinates (plain double arithmetic)
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    z = p[2] if len(p) > 2 else 0.5
    return 1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y + 0.5 * y * z + 0.25 * z


def wobble(i):
    # deterministic pseudo-noise in [-0.5, 0.5)
    return ((i * 7919 + i * i * 104729) % 10007) / 10007.0 - 0.5


def covariance(kind, r, sigma_sq, length_scale, alpha):
    t = r / length_scale
    if kind == "squared_exponential":
        return sigma_sq * mpmath.exp(-t * t)
    if kind == "exponential":
        return sigma_sq * mpmath.exp(-t)
    if kind == "matern32":
        u = mpmath.sqrt(3) * t
        return sigma_sq * (1 + u) * mpmath.exp(-u)
    if kind == "matern52":
        u = mpmath.sqrt(5) * t
        return sigma_sq * (1 + u + 5 * t * t / 3) * mpmath.exp(-u)
    if kind == "rational_quadratic":
        return sigma_sq * (1 + t * t / (2 * alpha)) ** (-alpha)
    raise ValueError(kind)


def distance(a, b):
    return mpmath.sqrt(sum((mpf(u) - mpf(v)) ** 2 for u, v in zip(a, b)))


def solve_case(case):
    kind = case["covariance"]
    sigma_sq, ell = mpf(case["sigma_sq"]), mpf(case["length_scale"])
    nugget, alpha = mpf(case["nugget"]), mpf(case["alpha"])
    xs, ys, queries = case["points"], [mpf(v) for v in case["values"]], case["queries"]
    n = len(xs)
    k = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k[i, j] = covariance(kind, distance(xs[i], xs[j]), sigma_sq, ell, alpha)
        k[i, i] += nugget
    ones = mpmath.matrix([1] * n)
    y = mpmath.matrix(ys)
    w = mpmath.lu_solve(k, ones)
    s = sum(w)
    mu = sum(w[i] * y[i] for i in range(n)) / s
    resid = mpmath.matrix([y[i] - mu for i in range(n)])
    a = mpmath.lu_solve(k, resid)

    aug = mpmath.matrix(n + 1, n + 1)
    for i in range(n):
        for j in range(n):
            aug[i, j] = k[i, j]
        aug[i, n] = 1
        aug[n, i] = 1

    preds, variances = [], []
    for q in queries:
        ks = mpmath.matrix([covariance(kind, distance(q, xs[i]), sigma_sq, ell, alpha) for i in range(n)])
        f = mu + sum(ks[i] * a[i] for i in range(n))
        kinv_ks = mpmath.lu_solve(k, ks)
        quad = sum(ks[i] * kinv_ks[i] for i in range(n))
        v = sigma_sq - quad + (1 - sum(w[i] * ks[i] for i in range(n))) ** 2 / s
        rhs = mpmath.matrix(list(ks) + [1])
        sol = mpmath.lu_solve(aug, rhs)
        f2 = sum(sol[i] * y[i] for i in range(n))
        v2 = sigma_sq - sum(sol[i] * ks[i] for i in range(n)) - sol[n]
        scale = max(abs(f), mpf(1))
        if abs(f - f2) > mpf("1e-40") * scale or abs(v - v2) > mpf("1e-40") * max(sigma_sq, mpf(1)):
            raise RuntimeError("the two formulations disagree: %s" % case["name"])
        if v < -mpf("1e-40"):
            raise RuntimeError("negative variance: %s" % case["name"])
        preds.append(f)
        variances.append(v if v > 0 else mpf(0))
    with mp.workdps(60):
        sv = mpmath.svd_r(k, compute_uv=False)
        cond = max(sv) / min(sv)
        cond_one = mpmath.mnorm(k, 1) * mpmath.mnorm(mpmath.inverse(k), 1)
    return mu, preds, variances, cond, cond_one


def fmt(v):
    return mpmath.nstr(mpf(v), 17, min_fixed=0, max_fixed=0, strip_zeros=False) if v != 0 else "0"


def make_case(name, kind, dim, n, offset, sigma_sq, length_scale, nugget, alpha=1.0, noise=0.0):
    xs = points(n, dim, offset)
    ys = [field(p) + noise * wobble(i + 1) for i, p in enumerate(xs)]
    queries = []
    # at two data points, near a data point, in the interior, and far outside
    queries.append(list(xs[0]))
    queries.append(list(xs[n // 2]))
    queries.append([c + 1e-3 for c in xs[1]])
    queries += points(4, dim, 1000 + offset)
    queries.append([2.5] * dim)
    queries.append([-40.0] * dim)
    return {
        "name": name, "covariance": kind, "sigma_sq": sigma_sq, "length_scale": length_scale,
        "nugget": nugget, "alpha": alpha, "points": xs, "values": ys, "queries": queries,
    }


def explicit_case(name, kind, xs, ys, queries, sigma_sq, length_scale, nugget, alpha=1.0):
    return {
        "name": name, "covariance": kind, "sigma_sq": sigma_sq, "length_scale": length_scale,
        "nugget": nugget, "alpha": alpha, "points": xs, "values": ys, "queries": queries,
    }


CASES = [
    make_case("exp_1d_exact", "exponential", 1, 8, 0, 1.0, 0.5, 0.0),
    make_case("exp_2d_exact", "exponential", 2, 20, 3, 2.0, 0.7, 0.0),
    make_case("exp_3d_nugget", "exponential", 3, 25, 5, 0.5, 1.2, 0.05, noise=0.2),
    make_case("matern32_2d_exact", "matern32", 2, 20, 7, 1.0, 0.4, 0.0),
    make_case("matern32_1d_nugget", "matern32", 1, 12, 2, 3.0, 0.3, 1e-3, noise=0.1),
    make_case("matern52_2d_exact", "matern52", 2, 16, 11, 1.0, 0.25, 0.0),
    make_case("matern52_3d_nugget", "matern52", 3, 30, 13, 1.5, 0.6, 0.1, noise=0.3),
    make_case("sqexp_2d_small", "squared_exponential", 2, 8, 17, 1.0, 0.2, 0.0),
    make_case("sqexp_2d_nugget", "squared_exponential", 2, 24, 19, 1.0, 0.3, 1e-4, noise=0.05),
    make_case("sqexp_1d_noisy", "squared_exponential", 1, 15, 23, 0.8, 0.15, 0.2, noise=0.5),
    make_case("rq_2d_exact", "rational_quadratic", 2, 14, 29, 1.0, 0.2, 0.0, alpha=0.7),
    make_case("rq_2d_nugget", "rational_quadratic", 2, 18, 31, 2.0, 0.5, 1e-2, alpha=2.5, noise=0.1),
    make_case("two_points", "matern32", 2, 2, 37, 1.0, 1.0, 0.0),
    make_case("large_scale", "exponential", 2, 12, 41, 1.0e6, 300.0, 0.0),
    # the inputs of the examples in the module documentation and unit tests
    explicit_case(
        "parabola_1d", "matern52",
        [[0.0], [1.0], [2.0], [3.0], [4.0]], [0.0, 1.0, 4.0, 9.0, 16.0],
        [[0.0], [0.5], [1.5], [2.0], [3.5], [4.0], [6.0], [-3.0], [100.0]],
        1.0, 1.0, 1e-10,
    ),
    explicit_case(
        "unit_square_paraboloid", "squared_exponential",
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]], [0.0, 1.0, 1.0, 2.0, 0.5],
        [[0.0, 0.0], [0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.5, 0.0], [1.0, 1.0], [2.0, 2.0],
         [-1.0, 0.5], [30.0, -30.0]],
        1.0, 0.5, 1e-10,
    ),
    explicit_case(
        "unit_square_plane", "squared_exponential",
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [0.0, 1.0, 1.0, 2.0],
        [[0.5, 0.5], [0.0, 0.0], [0.25, 0.75], [0.9, 0.1], [0.5, 0.0], [1.0, 1.0], [1.5, 1.5],
         [-2.0, 0.5], [30.0, 30.0]],
        1.0, 0.5, 1e-10,
    ),
]


def twin_case(name, kind, n, offset, twin_of, insert_at, gap, length_scale, alpha=1.0):
    # n scattered points and a copy of point `twin_of` moved by (gap, gap), inserted at
    # position `insert_at`: the covariance matrix has two nearly equal rows, the commonest
    # way a kriging system becomes ill-conditioned
    xs = points(n, 2, offset)
    twin = [xs[twin_of][0] + gap, xs[twin_of][1] + gap]
    xs.insert(insert_at, twin)
    ys = [field(p) for p in xs]
    return {
        "name": name, "covariance": kind, "sigma_sq": 1.0, "length_scale": length_scale,
        "nugget": 0.0, "alpha": alpha, "points": xs, "values": ys, "gap": gap,
    }


# gaps chosen per covariance so that the 1-norm condition numbers run from about 1e5 to 1e13:
# the exponential covariance loses 1 - C(r) ~ r / l at a twin, the smoother ones ~ (r / l)^2
TWIN_CASES = (
    [twin_case("twin_exp_n%d_g%g_t%d_i%d" % (n, gap, twin_of, insert_at), "exponential",
               n, 50 + n, twin_of, insert_at, gap, 0.3)
     for n in (14, 41)
     for gap in (1e-6, 1e-9, 1e-12)
     for twin_of, insert_at in ((2, n), (n - 1, 0), (3, 4))]
    + [twin_case("twin_matern32_n%d_g%g" % (n, gap), "matern32", n, 60 + n, 0, n, gap, 0.4)
       for n in (14, 41) for gap in (1e-3, 3e-5, 1e-6)]
    + [twin_case("twin_matern52_n%d_g%g" % (n, gap), "matern52", n, 70 + n, n // 2, n, gap, 0.25)
       for n in (14, 41) for gap in (1e-3, 3e-5)]
    + [twin_case("twin_sqexp_n14_g%g" % gap, "squared_exponential", 14, 84, 5, 14, gap, 0.15)
       for gap in (1e-3, 1e-4)]
    + [twin_case("twin_rq_n14_g%g" % gap, "rational_quadratic", 14, 94, 7, 3, gap, 0.2, alpha=0.7)
       for gap in (1e-3, 1e-5)]
    + [twin_case("twin_exp_n90_g1e-09", "exponential", 90, 140, 0, 90, 1e-9, 0.3)]
)


def condition_one(case):
    # exact 1-norm condition number of the covariance matrix of a twin case
    kind = case["covariance"]
    sigma_sq, ell = mpf(case["sigma_sq"]), mpf(case["length_scale"])
    alpha = mpf(case["alpha"])
    xs = case["points"]
    n = len(xs)
    with mp.workdps(50):
        k = mpmath.matrix(n, n)
        for i in range(n):
            for j in range(n):
                k[i, j] = covariance(kind, distance(xs[i], xs[j]), sigma_sq, ell, alpha)
        return mpmath.mnorm(k, 1) * mpmath.mnorm(mpmath.inverse(k), 1)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.normpath(
        os.path.join(here, "..", "..", "scirs2-interpolate", "tests", "data", "kriging_reference.json")
    )
    rows = []
    for case in CASES:
        mu, preds, variances, cond, cond_one = solve_case(case)
        row = dict(case)
        for key in ("sigma_sq", "length_scale", "nugget", "alpha"):
            row[key] = repr(float(case[key]))
        row["points"] = [[repr(c) for c in p] for p in case["points"]]
        row["values"] = [repr(v) for v in case["values"]]
        row["queries"] = [[repr(c) for c in q] for q in case["queries"]]
        row["mean"] = fmt(mu)
        row["predictions"] = [fmt(v) for v in preds]
        row["variances"] = [fmt(v) for v in variances]
        row["condition_number"] = mpmath.nstr(cond, 6)
        row["condition_number_1"] = fmt(cond_one)
        rows.append(row)
        print("%-22s n=%2d dim=%d cond(K)=%-10s mean=%s  var range [%s, %s]" % (
            case["name"], len(case["points"]), len(case["points"][0]), mpmath.nstr(cond, 4),
            mpmath.nstr(mu, 8), mpmath.nstr(min(variances), 4), mpmath.nstr(max(variances), 4)))
    twins = []
    for case in TWIN_CASES:
        cond_one = condition_one(case)
        # every twin case must be far inside what the library accepts (1/eps = 4.5e15)
        if not (mpf(10) ** 4 < cond_one < mpf(10) ** 14):
            raise RuntimeError("%s: condition number %s outside the intended range" % (
                case["name"], mpmath.nstr(cond_one, 4)))
        row = {
            "name": case["name"], "covariance": case["covariance"],
            "sigma_sq": repr(float(case["sigma_sq"])),
            "length_scale": repr(float(case["length_scale"])),
            "nugget": repr(float(case["nugget"])), "alpha": repr(float(case["alpha"])),
            "gap": repr(float(case["gap"])),
            "points": [[repr(c) for c in p] for p in case["points"]],
            "values": [repr(v) for v in case["values"]],
            "condition_number_1": fmt(cond_one),
        }
        twins.append(row)
        print("%-30s n=%2d cond_1(K)=%s" % (case["name"], len(case["points"]), mpmath.nstr(cond_one, 6)))
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_kriging.py",
            "mpmath": mpmath.__version__,
            "note": "ordinary kriging (unknown constant mean); prediction and variance of the noise-free field; 17 significant digits",
            "twins": "covariance matrices with two nearly coincident points: exact 1-norm condition number (50 digits) of the matrix of the exact covariances",
        },
        "cases": rows,
        "twins": twins,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print("wrote %s: %d cases, %d twin cases" % (
        os.path.relpath(out_path, os.path.join(here, "..", "..")), len(rows), len(twins)))


if __name__ == "__main__":
    main()
