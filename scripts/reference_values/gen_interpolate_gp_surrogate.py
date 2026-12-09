#!/usr/bin/env python3
"""Reference values for the Gaussian process surrogate
(`scirs2_interpolate::deep_kriging::GaussianProcessSurrogate`).

Model: zero-mean Gaussian process prior with covariance ``k(x, x')``; the
``n`` observations ``y`` carry independent noise of variance ``noise`` (added
to the diagonal): ``K = k(X, X) + noise I``, ``k* = k(X, x*)``.

    posterior mean       mu(x*)  = k*' K^-1 y
    latent variance      v(x*)   = k(x*, x*) - k*' K^-1 k*
    predictive variance  v(x*) + noise        (a new *noisy* observation; what
                                               ``predict`` returns)
    log marginal likelihood  -1/2 (y' K^-1 y + log det K + n log 2 pi)

Hyperparameters are fixed (the case file gives them), so every number is a
pure linear-algebra statement.  Every case is solved twice at 50 digits and
the two formulations must agree to 1e-30 (relative to the scale of the data):

* mean:      ``lu_solve`` of ``K a = y``   vs   Cholesky solves ``L L' a = y``;
* variance:  ``k** - k*' K^-1 k*``  vs  the determinant ratio
             ``det([[K, k*], [k*', k**]]) / det K``;
* log det:   ``log det K`` (``mpmath.det``)  vs  ``2 sum log L_ii`` (Cholesky).

The 2-norm condition number of ``K`` is recorded so that a test can scale its
tolerance.

Acquisition functions (minimisation convention for EI, PI and LCB; UCB is the
upper bound, to be maximised), with ``d = f_best - mu``, ``z = d / sigma``,
``sigma = sqrt(predictive variance)``:

    EI   sigma (z Phi(z) + phi(z))
    PI   Phi(z)
    UCB  mu + kappa sigma
    LCB  mu - kappa sigma

evaluated in mpmath at 50 digits from the exact doubles (so that the far tails,
where ``1 - Phi`` or ``z Phi + phi`` cancels in double precision, are exact),
together with the partial derivatives with respect to ``mu`` and ``sigma`` so
that a test can propagate the tolerance of ``mu`` and ``sigma`` into the
acquisition value.  A separate list of ``(mu, sigma, f_best)`` triples with
extreme ``z`` (``|z|`` up to 40, ``sigma`` from 1e-300 to 1e5, and
``sigma = 0``) tests the closed forms by themselves, independent of the
conditioning of ``K``.  ``suggest_next_point`` is replicated on the same grid
(the grid points are built with the same IEEE double operations) and the
reference argmax is recorded with the relative margin to the runner-up.

Writes ``scirs2-interpolate/tests/data/gp_surrogate_reference.json``, read by
``scirs2-interpolate/tests/gp_surrogate_reference.rs``.  Every input is
written as the ``repr`` of a double and every result with 17 significant
digits.  Deterministic: no random numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_gp_surrogate.py
"""

import json
import math
import os

import mpmath
from mpmath import mp, mpf

mp.dps = 50
AGREEMENT = mpf("1e-30")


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


def field(p, amplitude):
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    z = p[2] if len(p) > 2 else 0.5
    return amplitude * (math.sin(5.0 * x) + 0.5 * y * y - 0.8 * x * y + 0.3 * z)


def wobble(i):
    return ((i * 7919 + i * i * 104729) % 10007) / 10007.0 - 0.5


def kernel(case, r2):
    """k as a function of the squared distance r2 (mpf); same formulas as the Rust code."""
    kind = case["kernel"]
    ell, var = mpf(case["lengthscale"]), mpf(case["variance"])
    if kind == "squared_exponential":
        return var * mpmath.exp(-r2 / (2 * ell * ell))
    r = mpmath.sqrt(r2) / ell
    if kind == "matern05":
        return var * mpmath.exp(-r)
    if kind == "matern15":
        s = mpmath.sqrt(3) * r
        return var * (1 + s) * mpmath.exp(-s)
    if kind == "matern25":
        s = mpmath.sqrt(5) * r
        return var * (1 + s + s * s / 3) * mpmath.exp(-s)
    if kind == "rational_quadratic":
        alpha = mpf(case["alpha"])
        return var * (1 + r2 / (2 * alpha * ell * ell)) ** (-alpha)
    raise ValueError(kind)


def sqdist(a, b):
    return sum((mpf(u) - mpf(v)) ** 2 for u, v in zip(a, b))


def norm_pdf(z):
    if abs(z) > 1000:
        return mpf(0)  # < 1e-434000: far below any double
    return mpmath.exp(-z * z / 2) / mpmath.sqrt(2 * mpmath.pi)


def norm_cdf(z):
    if z > 1000:
        return mpf(1)  # 1 - Phi < 1e-434000
    if z < -1000:
        return mpf(0)
    return mpmath.ncdf(z)


def acquisitions(mu, sigma, f_best, kappas):
    """Closed forms and their partials (d/dmu, d/dsigma) for mpf arguments.

    sigma > 0 here; the sigma = 0 limits are handled by the caller."""
    d = f_best - mu
    z = d / sigma
    phi, cdf = norm_pdf(z), norm_cdf(z)
    out = {
        "EI": (sigma * (z * cdf + phi), -cdf, phi),
        "PI": (cdf, -phi / sigma, -z * phi / sigma),
    }
    for kappa in kappas:
        k = mpf(kappa)
        out["UCB%s" % repr(kappa)] = (mu + k * sigma, mpf(1), k)
        out["LCB%s" % repr(kappa)] = (mu - k * sigma, mpf(1), -k)
    return out


KAPPAS = [0.5, 2.0]


def fmt(v):
    v = mpf(v)
    return mpmath.nstr(v, 17, min_fixed=0, max_fixed=0, strip_zeros=False) if v != 0 else "0"


def solve_case(case):
    xs, ys, queries = case["points"], [mpf(v) for v in case["values"]], case["queries"]
    noise = mpf(case["noise"])
    n = len(xs)
    k = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k[i, j] = kernel(case, sqdist(xs[i], xs[j]))
        k[i, i] += noise
    y = mpmath.matrix(ys)

    # formulation 1: LU solve and determinant
    a1 = mpmath.lu_solve(k, y)
    quad1 = sum(y[i] * a1[i] for i in range(n))
    logdet1 = mpmath.log(mpmath.det(k))
    # formulation 2: Cholesky
    chol = mpmath.cholesky(k)
    z1 = mpmath.matrix(n, 1)
    for i in range(n):
        z1[i] = (y[i] - sum(chol[i, j] * z1[j] for j in range(i))) / chol[i, i]
    a2 = mpmath.matrix(n, 1)
    for i in reversed(range(n)):
        a2[i] = (z1[i] - sum(chol[j, i] * a2[j] for j in range(i + 1, n))) / chol[i, i]
    logdet2 = 2 * sum(mpmath.log(chol[i, i]) for i in range(n))
    ysc = max(max(abs(v) for v in ys), mpf(1))
    for i in range(n):
        if abs(a1[i] - a2[i]) > AGREEMENT * max(abs(a1[i]), ysc):
            raise RuntimeError("alpha formulations disagree: %s" % case["name"])
    if abs(logdet1 - logdet2) > AGREEMENT * (abs(logdet1) + 1):
        raise RuntimeError("log det formulations disagree: %s" % case["name"])
    lml1 = -(quad1 + logdet1 + n * mpmath.log(2 * mpmath.pi)) / 2
    lml2 = -(sum(y[i] * a2[i] for i in range(n)) + logdet2 + n * mpmath.log(2 * mpmath.pi)) / 2
    if abs(lml1 - lml2) > AGREEMENT * (abs(quad1) + abs(logdet1) + n * 2):
        raise RuntimeError("log marginal likelihood formulations disagree: %s" % case["name"])

    rows = []
    for q in queries:
        ks = mpmath.matrix([kernel(case, sqdist(q, xs[i])) for i in range(n)])
        kss = kernel(case, mpf(0))
        mean = sum(ks[i] * a1[i] for i in range(n))
        mean2 = sum(ks[i] * a2[i] for i in range(n))
        kinv_ks = mpmath.lu_solve(k, ks)
        latent = kss - sum(ks[i] * kinv_ks[i] for i in range(n))
        big = mpmath.matrix(n + 1, n + 1)
        for i in range(n):
            for j in range(n):
                big[i, j] = k[i, j]
            big[i, n] = ks[i]
            big[n, i] = ks[i]
        big[n, n] = kss
        latent2 = mpmath.det(big) / mpmath.det(k)
        if abs(mean - mean2) > AGREEMENT * ysc:
            raise RuntimeError("mean formulations disagree: %s" % case["name"])
        if abs(latent - latent2) > AGREEMENT * max(kss, mpf(1)):
            raise RuntimeError("variance formulations disagree: %s" % case["name"])
        if latent < -AGREEMENT * kss:
            raise RuntimeError("negative variance: %s" % case["name"])
        latent = max(latent, mpf(0))
        rows.append((mean, latent, latent + noise))
    with mp.workdps(50):
        sv = mpmath.svd_r(k, compute_uv=False)
        cond = max(sv) / min(sv)
    return lml1, quad1, logdet1, rows, cond


def f_best_list(case):
    ys = case["values"]
    lo, hi = min(ys), max(ys)
    spread = max(hi - lo, 1e-3 * max(abs(lo), abs(hi), 1.0))
    # best observed value, slightly worse, much better (z << 0 at most
    # points) and much worse (z >> 0)
    return [lo, lo + 0.3 * spread, lo - 4.0 * spread, hi + 5.0 * spread]


def make_case(name, kind, dim, n, offset, lengthscale, variance, noise, amplitude=1.0,
              alpha=1.0, noisy=0.0):
    xs = points(n, dim, offset)
    ys = [field(p, amplitude) + noisy * amplitude * wobble(i + 1) for i, p in enumerate(xs)]
    queries = [list(xs[0]), list(xs[n // 2]), [c + 1e-3 for c in xs[1]]]
    queries += points(5, dim, 1000 + offset)
    queries.append([1.7] * dim)
    queries.append([-6.0] * dim)
    return {
        "name": name, "kernel": kind, "lengthscale": lengthscale, "variance": variance,
        "noise": noise, "alpha": alpha, "points": xs, "values": ys, "queries": queries,
    }


CASES = [
    make_case("se_1d", "squared_exponential", 1, 8, 0, 0.4, 1.3, 1e-3, noisy=0.05),
    make_case("se_2d", "squared_exponential", 2, 15, 3, 0.5, 2.0, 1e-2, noisy=0.1),
    make_case("se_1d_tiny_noise", "squared_exponential", 1, 7, 5, 0.6, 1.0, 1e-8),
    make_case("matern05_1d", "matern05", 1, 10, 2, 0.3, 0.8, 1e-3, noisy=0.1),
    make_case("matern05_2d", "matern05", 2, 18, 7, 0.7, 1.5, 1e-2, noisy=0.2),
    make_case("matern15_2d", "matern15", 2, 16, 11, 0.5, 1.0, 1e-4, noisy=0.05),
    make_case("matern15_1d_noisy", "matern15", 1, 12, 13, 0.25, 3.0, 0.1, noisy=0.4),
    make_case("matern25_3d", "matern25", 3, 20, 17, 0.8, 1.2, 1e-3, noisy=0.1),
    make_case("matern25_2d", "matern25", 2, 14, 19, 0.35, 0.5, 1e-6),
    make_case("rq_2d", "rational_quadratic", 2, 15, 23, 0.45, 1.0, 1e-3, alpha=0.7, noisy=0.05),
    make_case("rq_1d_alpha3", "rational_quadratic", 1, 9, 29, 0.5, 2.0, 1e-5, alpha=3.0),
    make_case("two_points", "matern15", 2, 2, 31, 1.0, 1.0, 1e-3),
    make_case("large_scale", "squared_exponential", 2, 12, 37, 0.4, 1.0e12, 1e4,
              amplitude=1.0e6, noisy=0.05),
]

# (mu, sigma, f_best) triples for the closed forms by themselves
CLOSED_Z = [-40.0, -38.0, -37.5, -35.0, -30.0, -20.0, -10.0, -8.0, -5.0, -3.5, -3.0, -2.9, -2.0,
            -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 30.0, 38.0, 40.0]
CLOSED_SIGMA = [1.0, 1e-8, 3e5, 1e-150]
# mu = 0 with sigma = 1 makes z = f_best exactly representable (no rounding of z)
CLOSED_MU = [0.0, 0.37, -250.0]


def closed_form_rows():
    rows = []
    for mu in CLOSED_MU:
        for sigma in CLOSED_SIGMA:
            for z in CLOSED_Z:
                f_best = mu + z * sigma
                rows.append((mu, sigma, f_best))
    # sigma = 0 limits and a sigma so small that z overflows a double
    for mu, f_best in [(0.5, 0.25), (0.5, 0.75), (0.5, 0.5), (-3.0, 1e6), (7.0, -1e6)]:
        rows.append((mu, 0.0, f_best))
    rows.append((0.5, 1e-308, 0.25))
    rows.append((0.5, 1e-308, 0.75))
    rows.append((0.5, 5e-324, 0.75))
    return rows


def closed_form_reference(mu, sigma, f_best):
    out = {}
    m, s, fb = mpf(mu), mpf(sigma), mpf(f_best)
    if sigma == 0.0:
        d = fb - m
        out["EI"] = d if d > 0 else mpf(0)
        out["PI"] = mpf(1) if d > 0 else (mpf("0.5") if d == 0 else mpf(0))
        for kappa in KAPPAS:
            out["UCB%s" % repr(kappa)] = m
            out["LCB%s" % repr(kappa)] = m
        return out
    for key, (value, _, _) in acquisitions(m, s, fb, KAPPAS).items():
        out[key] = value
    return out


def grid_candidates(bounds, n_candidates):
    """The candidate grid of `suggest_next_point`, with the same double operations."""
    dim = len(bounds)
    n_per_dim = max(int(math.ceil(float(n_candidates) ** (1.0 / dim))), 2)
    out = []

    def rec(current, idx):
        if idx >= dim:
            out.append(list(current))
            return
        lo, hi = bounds[idx]
        for i in range(n_per_dim):
            t = i / (n_per_dim - 1)
            current[idx] = lo + t * (hi - lo)
            rec(current, idx + 1)

    rec([0.0] * dim, 0)
    return out


def suggest_reference(case, ref_rows_fn, acq_name, f_best, bounds, n_candidates):
    """argmax of the acquisition over the grid, and its relative margin to the runner-up."""
    candidates = grid_candidates(bounds, n_candidates)
    values = []
    for c in candidates:
        mean, _, pred_var = ref_rows_fn(c)
        sigma = mpmath.sqrt(pred_var)
        acq = acquisitions(mean, sigma, mpf(f_best), KAPPAS)[acq_name][0]
        values.append(-acq if acq_name.startswith("LCB") else acq)
    best = max(range(len(values)), key=lambda i: (values[i], -i))
    others = [v for i, v in enumerate(values) if i != best]
    runner = max(others)
    margin = (values[best] - runner) / max(abs(values[best]), mpf("1e-300"))
    return candidates[best], margin


def make_reference_evaluator(case):
    xs, ys = case["points"], [mpf(v) for v in case["values"]]
    noise = mpf(case["noise"])
    n = len(xs)
    k = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k[i, j] = kernel(case, sqdist(xs[i], xs[j]))
        k[i, i] += noise
    a = mpmath.lu_solve(k, mpmath.matrix(ys))

    def evaluate(q):
        ks = mpmath.matrix([kernel(case, sqdist(q, xs[i])) for i in range(n)])
        mean = sum(ks[i] * a[i] for i in range(n))
        kinv = mpmath.lu_solve(k, ks)
        latent = kernel(case, mpf(0)) - sum(ks[i] * kinv[i] for i in range(n))
        return mean, latent, max(latent, mpf(0)) + noise

    return evaluate


SUGGEST = [
    # (case name, acquisition, bounds, n_candidates)
    ("se_1d", "EI", [(0.0, 1.0)], 61),
    ("matern15_1d_noisy", "PI", [(-0.5, 1.5)], 53),
    ("matern15_1d_noisy", "UCB2.0", [(0.0, 1.0)], 41),
    ("matern15_1d_noisy", "LCB2.0", [(0.0, 1.0)], 41),
    ("matern05_1d", "EI", [(0.0, 1.5)], 77),
    ("se_2d", "EI", [(0.0, 1.0), (0.0, 1.0)], 200),
    ("matern25_2d", "LCB0.5", [(0.0, 1.0), (0.0, 1.0)], 150),
    ("matern25_3d", "EI", [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], 100),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "gp_surrogate_reference.json")
    rows = []
    by_name = {}
    for case in CASES:
        lml, quad, logdet, results, cond = solve_case(case)
        by_name[case["name"]] = case
        row = dict(case)
        for key in ("lengthscale", "variance", "noise", "alpha"):
            row[key] = repr(float(case[key]))
        row["points"] = [[repr(c) for c in p] for p in case["points"]]
        row["values"] = [repr(v) for v in case["values"]]
        row["queries"] = [[repr(c) for c in q] for q in case["queries"]]
        row["log_marginal_likelihood"] = fmt(lml)
        row["lml_scale"] = fmt(abs(quad) + abs(logdet) + len(case["points"]) * mpmath.log(2 * mpmath.pi))
        row["condition_number"] = mpmath.nstr(cond, 6)
        row["means"] = [fmt(m) for m, _, _ in results]
        row["latent_variances"] = [fmt(v) for _, v, _ in results]
        row["predictive_variances"] = [fmt(p) for _, _, p in results]
        fbs = f_best_list(case)
        row["f_best"] = [repr(v) for v in fbs]
        row["kappas"] = [repr(kp) for kp in KAPPAS]
        acq_rows = []
        for fb in fbs:
            per_query = []
            for mean, _, pv in results:
                sigma = mpmath.sqrt(pv)
                entry = {}
                for key, (val, dmu, dsig) in acquisitions(mean, sigma, mpf(fb), KAPPAS).items():
                    entry[key] = [fmt(val), fmt(abs(dmu)), fmt(abs(dsig))]
                per_query.append(entry)
            acq_rows.append(per_query)
        row["acquisitions"] = acq_rows
        rows.append(row)
        lo = min(v for _, _, v in results)
        print("%-20s n=%2d dim=%d cond(K)=%-10s lml=%s  predictive var range [%s, %s]" % (
            case["name"], len(case["points"]), len(case["points"][0]), mpmath.nstr(cond, 4),
            mpmath.nstr(lml, 10), mpmath.nstr(lo, 4), mpmath.nstr(max(v for _, _, v in results), 4)))

    closed = []
    for mu, sigma, f_best in closed_form_rows():
        ref = closed_form_reference(mu, sigma, f_best)
        closed.append({
            "mu": repr(mu), "sigma": repr(sigma), "f_best": repr(f_best),
            "kappas": [repr(kp) for kp in KAPPAS],
            "values": {key: fmt(v) for key, v in ref.items()},
        })

    suggestions = []
    for name, acq, bounds, n_candidates in SUGGEST:
        case = by_name[name]
        evaluator = make_reference_evaluator(case)
        fb = f_best_list(case)[1]
        best, margin = suggest_reference(case, evaluator, acq, fb, bounds, n_candidates)
        suggestions.append({
            "case": name, "acquisition": acq, "f_best": repr(fb),
            "bounds": [[repr(lo), repr(hi)] for lo, hi in bounds], "n_candidates": n_candidates,
            "argmax": [repr(c) for c in best], "relative_margin": mpmath.nstr(margin, 6),
        })
        print("suggest %-18s %-7s margin %s" % (name, acq, mpmath.nstr(margin, 4)))

    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_gp_surrogate.py",
            "mpmath": mpmath.__version__,
            "digits": 50,
            "note": "zero-mean GP, noise on the diagonal; predictive variance = latent variance + noise; "
                    "inputs are repr of doubles, results 17 significant digits",
        },
        "cases": rows,
        "closed_forms": closed,
        "suggestions": suggestions,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print("wrote %s: %d cases, %d closed-form triples, %d suggestions" % (
        os.path.relpath(out_path, root), len(rows), len(closed), len(suggestions)))


if __name__ == "__main__":
    main()
