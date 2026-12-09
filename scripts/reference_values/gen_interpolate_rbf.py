#!/usr/bin/env python3
"""Reference values for the radial-basis-function interpolators of `scirs2-interpolate`.

Every case describes one interpolation problem

    f(x) = sum_i c_i phi(|x - x_i|) + sum_j d_j p_j(x)

with the system  [[K + s ridge I, P], [P^T, 0]] [c; d] = [y; 0]  (P empty when no
polynomial term is used), where ``phi`` is the kernel *as documented by the Rust
interpolator under test* (shape parameter in the Rust convention), ``p_j`` are the
monomials of total degree <= ``degree``, ``ridge`` is the documented smoothing / nugget /
lambda and ``s = kernel_sign(kernel)`` is -1 for the kernels whose NEGATIVE is conditionally
positive definite (linear ``r``, multiquadric ``sqrt(r^2+e^2)``, quintic ``r^5``, polyharmonic
``r^k`` / ``r^k ln r`` of order k with k mod 4 in {0, 1}: 1, 4, 5, 8, ...) and +1 for the
others (``(-1)^ceil(k/2) r^k`` for odd k and ``(-1)^(k/2+1) r^k ln r`` for even k are the
conditionally positive definite kernels; SciPy defines its kernels with exactly these signs).
Only with this sign does ``ridge > 0`` smooth: on the subspace orthogonal to the polynomials
``s K`` is positive definite, so ``K + s ridge I = s (sK + ridge I)`` has its eigenvalues
moved away from zero in the right direction.  Interpolators covered (``api`` field):

    rbf_adv      advanced::rbf::RBFInterpolator          no polynomial, no smoothing
    tps_adv      advanced::thinplate::ThinPlateSpline    r^2 ln r (documented), degree 1, smoothing
    scattered    rbf_interpolation::ScatteredRbf         tps / mq: degree 1, imq / gaussian: none, nugget
    polyharmonic polyharmonic::PolyharmonicSpline        r^k (odd k) or r^k ln r (even k), degree k-1
    enhanced     advanced::enhanced_rbf builder          kernel list, optional degree 1, lambda
    griddata     griddata::griddata Rbf* methods         pure RBF (linear / cubic / tps), no polynomial

Reference kinds:

    "a"  the Rust definition maps exactly onto ``scipy.interpolate.RBFInterpolator``
         (``scipy_map`` records kernel / epsilon / degree / smoothing used); the SciPy
         value is the reference and the generator verifies it against mpmath.
    "b"  no exact SciPy mapping (kernel not in SciPy: polyharmonic order 4 and > 5, Matern,
         Wendland, ...): the reference is the dense mpmath solve of the documented system.

SciPy mapping of a smoothed case (``scipy_mapping``; SciPy's kernels are phi_sp = s phi for
the unit shape parameter, ``smoothing`` is SciPy's ``smoothing``):

    gaussian               exp(-r^2/e^2) = phi_sp(r/e)               epsilon = 1/e, smoothing = lambda
    inverse_multiquadric   1/sqrt(r^2+e^2) = phi_sp(r/e)/e           epsilon = 1/e, smoothing = lambda e
    multiquadric           sqrt(r^2+e^2) = -e phi_sp(r/e)            epsilon = 1/e, smoothing = lambda / e
    thin_plate_spline,     r^2 ln r, r^3  (= phi_sp)                 epsilon = 1,   smoothing = lambda
      cubic, polyharmonic2/3
    linear, quintic,       r, r^5  (= -phi_sp)                       epsilon = 1,   smoothing = lambda
      polyharmonic1/5

(derivation for the multiquadric: ``(K - lambda I) c + P d = y`` with ``K = -e K_sp``; with
``c' = -e c`` this is ``(K_sp + lambda/e I) c' + P d = y``, ``P^T c' = 0``, and
``sum c phi + P d = sum c' phi_sp + P d``: the same function.)

An mpmath solve is done for EVERY case: at 50 digits and again at 80 digits; the
two must agree to 1e-30 (relative to max(1, |f|)).  The 2-norm condition number of
the system matrix actually solved (augmented saddle-point matrix, raw monomials) is
computed from the singular values (mpmath, 50 digits) and written to the table.
Cases with cond < 1e10 go to the ``check`` section, the others to the ``report``
section (report-only).  ``mag`` is, per query, the magnitude sum |c_i phi_i| +
sum |d_j p_j| from the mpmath solution; the tests use it to scale the tolerance at
queries far outside the data (where e.g. a quintic spline reaches 1e9).

Writes ``scirs2-interpolate/tests/data/rbf_reference.json``, ``rbf_scattered_reference.json``,
``rbf_enhanced_reference.json`` (split by Rust module, each below ~300 KB) and
``rbf_smoothing_reference.json`` (the smoothing / nugget / lambda cases added when the sign of
the diagonal term was corrected), all read by
``scirs2-interpolate/tests/rbf_reference.rs``.  Every input is written as the
``repr`` of a double and every result with 17 significant digits.
Deterministic: no random numbers, no timestamps.

Cases of ``api == "scattered"`` carry ``cond1_scaled``: the EXACT 1-norm condition number
(mpmath, 50 digits) of the very double-precision matrix that ``ScatteredRbf`` factors (kernel
block built in the operation order of the Rust code, signed diagonal term, polynomial columns
multiplied by the power of two ``2^round(log2(max|K| / max|column|))``), for the test of
``ScatteredRbf::condition_number``.

Also writes ``rbf_stability_reference.json`` (Hilbert condition numbers, leave-one-out / GCV,
multi-scale and adaptive-Gaussian enhanced interpolants; see the "extras" section below).

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_rbf.py                 # everything (~10 min)
    python3 scripts/reference_values/gen_interpolate_rbf.py --only-extras   # just the small extras file
"""

import itertools
import json
import math
import os
import sys
import warnings

# single-threaded BLAS: SciPy's results are then bit-identical from run to run
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf
from scipy.interpolate import RBFInterpolator

mp.dps = 50

COND_LIMIT = 1.0e10  # below: pass/fail section, above: report-only section


# ----------------------------------------------------------------------------- data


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
    z = p[2] if len(p) > 2 else 0.5
    return 1.5 + (x - 0.3) * (x - 0.3) - 0.8 * x * y + 0.5 * y * z + 0.25 * z + 0.3 * math.sin(3.0 * x + 2.0 * y)


def wobble(i):
    return ((i * 7919 + i * i * 104729) % 10007) / 10007.0 - 0.5


def make_queries(xs, dim, offset):
    n = len(xs)
    queries, kinds = [], []
    for k in range(6):
        queries.append(list(xs[(k * n) // 6]))
        kinds.append("data")
    shifts = (1.0e-3, -0.5e-3, 0.25e-3)
    for idx, scale in ((1, 1.0), (n // 3, 1.0), (n // 2 + 1, 1.0), (n - 2, 0.01)):
        queries.append([xs[idx][d] + scale * shifts[d] for d in range(dim)])
        kinds.append("near")
    for q in points(8, dim, 1000 + offset):
        queries.append(q)
        kinds.append("interior")
    outside = [
        [1.5, -0.5, 2.0],
        [-1.0, 0.5, 1.2],
        [2.5, 2.5, 2.5],
        [0.5, 3.0, -2.0],
    ]
    for o in outside:
        queries.append(o[:dim])
        kinds.append("outside")
    queries.append([-40.0] * dim)
    kinds.append("far")
    return queries, kinds


def make_dataset(dim, n, offset, noise=0.0):
    xs = points(n, dim, offset)
    ys = [field(p) + noise * wobble(i + 1) for i, p in enumerate(xs)]
    queries, kinds = make_queries(xs, dim, offset)
    return {"dim": dim, "points": xs, "values": ys, "queries": queries, "query_kinds": kinds}


# 14 Halton points of [-1, 1]^2 sampled from a two-bump function: the data of the report of the
# wrong-sign smoothing (the multiquadric case with epsilon 0.5 and nugget 0.02 missed the data
# by 12.7 at data scale 0.79).  Literal copies of the reprs, no external file is read.
BUMPS14_POINTS = [[0.0, -0.33333333333333337], [-0.5, 0.33333333333333326], [0.5, -0.7777777777777778],
                  [-0.75, -0.11111111111111116], [0.25, 0.5555555555555554], [-0.25, -0.5555555555555556],
                  [0.75, 0.11111111111111116], [-0.875, 0.7777777777777777], [0.125, -0.9259259259259259],
                  [-0.375, -0.2592592592592593], [0.625, 0.40740740740740744], [-0.625, -0.7037037037037037],
                  [0.375, -0.03703703703703709], [-0.125, 0.6296296296296293]]
BUMPS14_VALUES = [-0.14495062127247632, 0.006511830016324235, 0.0014642944660332598, -0.17858314643717932,
                  0.7897079750653804, -0.4635978465362285, 0.40462702352674357, 7.782676173458895e-05,
                  -0.0048573011714090775, -0.7316828260095821, 0.7394049017704092, -0.18494559995995294,
                  0.633838234513709, 0.1872035903877692]
BUMPS14_QUERIES = ([(p, "data") for p in BUMPS14_POINTS]
                   + [([-0.499, 0.33283333333333326], "near"),
                      ([0.0, 0.0], "interior"), ([0.31, -0.62], "interior"), ([-0.77, 0.45], "interior"),
                      ([0.9, 0.9], "interior"), ([1.4, -1.3], "outside"), ([-2.0, 0.5], "outside")])


def bumps14_dataset():
    return {"dim": 2, "points": BUMPS14_POINTS, "values": BUMPS14_VALUES,
            "queries": [q for q, _ in BUMPS14_QUERIES], "query_kinds": [k for _, k in BUMPS14_QUERIES]}


DATASETS = {
    "h2_10": make_dataset(2, 10, 0),
    "h2_25": make_dataset(2, 25, 10),
    "h2_60": make_dataset(2, 60, 40),
    "h2_25n": make_dataset(2, 25, 10, noise=0.2),
    "h1_12": make_dataset(1, 12, 5),
    "h3_20": make_dataset(3, 20, 3),
    "h1_12n": make_dataset(1, 12, 5, noise=0.2),
    "h3_20n": make_dataset(3, 20, 3, noise=0.2),
    "bumps14": bumps14_dataset(),
}


# ----------------------------------------------------------------------------- kernels


def phi(kernel, r, eps, alpha):
    """Kernel as documented by the Rust code (r, eps: mpf)."""
    if kernel == "gaussian":
        return mpmath.exp(-(r * r) / (eps * eps))
    if kernel == "multiquadric":
        return mpmath.sqrt(r * r + eps * eps)
    if kernel == "inverse_multiquadric":
        return 1 / mpmath.sqrt(r * r + eps * eps)
    if kernel == "thin_plate_spline":
        return mpf(0) if r == 0 else r * r * mpmath.log(r)
    if kernel == "linear":
        return r
    if kernel == "cubic":
        return r ** 3
    if kernel == "quintic":
        return r ** 5
    if kernel.startswith("polyharmonic"):
        k = int(kernel[len("polyharmonic"):])
        if r == 0:
            return mpf(0)
        return r ** k * mpmath.log(r) if k % 2 == 0 else r ** k
    if kernel == "matern12":
        return mpmath.exp(-r / eps)
    if kernel == "matern32":
        a = mpmath.sqrt(3) * r / eps
        return mpmath.exp(-a) * (1 + a)
    if kernel == "matern52":
        a = mpmath.sqrt(5) * r / eps
        return mpmath.exp(-a) * (1 + a + a * a / 3)
    if kernel == "wendland":
        if r >= eps:
            return mpf(0)
        q = 1 - r / eps
        return q ** 4 * (1 + 4 * r / eps)
    if kernel == "beckert_wendland":
        if r >= eps:
            return mpf(0)
        return (1 - r / eps) ** alpha
    raise ValueError(kernel)


def kernel_sign(kernel):
    """Sign ``s`` of the diagonal term: ``K + s ridge I``.  -1 for the kernels whose negative is
    the conditionally positive definite one (linear, multiquadric, quintic, polyharmonic order k
    with k mod 4 in {0, 1}), +1 for all others (positive definite or CPD with the stated sign)."""
    if kernel in ("linear", "multiquadric", "quintic"):
        return -1
    if kernel.startswith("polyharmonic"):
        return -1 if int(kernel[len("polyharmonic"):]) % 4 in (0, 1) else 1
    return 1


def monomials(dim, degree):
    if degree < 0:
        return []
    exps = [e for e in itertools.product(range(degree + 1), repeat=dim) if sum(e) <= degree]
    exps.sort(key=lambda e: (sum(e), e))
    return exps


def monomial_value(exps, x):
    v = mpf(1)
    for e, c in zip(exps, x):
        v *= mpf(c) ** e
    return v


def dist(a, b):
    return mpmath.sqrt(sum((mpf(u) - mpf(v)) ** 2 for u, v in zip(a, b)))


# ----------------------------------------------------------------------------- mp solve


def solve_mp(case, ds, dps):
    """Return (predictions, magnitudes, matrix) at the given precision."""
    with mp.workdps(dps):
        kernel, eps, alpha = case["kernel"], mpf(case["epsilon_used"]), mpf(case["alpha"])
        ridge, degree = mpf(case["ridge"]), case["degree"]
        xs, ys, queries = ds["points"], [mpf(v) for v in ds["values"]], ds["queries"]
        n, dim = len(xs), ds["dim"]
        monos = monomials(dim, degree)
        m = len(monos)
        a = mpmath.matrix(n + m, n + m)
        for i in range(n):
            for j in range(n):
                a[i, j] = phi(kernel, dist(xs[i], xs[j]), eps, alpha)
            a[i, i] += kernel_sign(kernel) * ridge
            for j, e in enumerate(monos):
                v = monomial_value(e, xs[i])
                a[i, n + j] = v
                a[n + j, i] = v
        rhs = mpmath.matrix(n + m, 1)
        for i in range(n):
            rhs[i] = ys[i]
        sol = mpmath.lu_solve(a, rhs)
        preds, mags = [], []
        for q in queries:
            f, mag = mpf(0), mpf(0)
            for i in range(n):
                t = sol[i] * phi(kernel, dist(q, xs[i]), eps, alpha)
                f += t
                mag += abs(t)
            for j, e in enumerate(monos):
                t = sol[n + j] * monomial_value(e, q)
                f += t
                mag += abs(t)
            preds.append(f)
            mags.append(mag)
        return preds, mags, a


def condition_number(a):
    with mp.workdps(50):
        sv = mpmath.svd_r(a, compute_uv=False)
        return max(sv) / min(sv)


# ----------------------------------------------------------------------------- SciPy mapping


def scipy_mapping(case):
    """Exact SciPy parameters for the Rust definition (module docstring), or None."""
    kernel, eps, ridge, degree = case["kernel"], float(case["epsilon_used"]), float(case["ridge"]), case["degree"]
    if kernel == "gaussian":
        return {"kernel": "gaussian", "epsilon": 1.0 / eps, "degree": degree, "smoothing": ridge,
                "note": "exp(-r^2/e^2) = scipy gaussian with epsilon=1/e"}
    if kernel == "inverse_multiquadric":
        return {"kernel": "inverse_multiquadric", "epsilon": 1.0 / eps, "degree": degree, "smoothing": ridge * eps,
                "note": "1/sqrt(r^2+e^2) = (1/e) * scipy imq(epsilon=1/e); smoothing_scipy = lambda*e"}
    if kernel == "multiquadric":
        return {"kernel": "multiquadric", "epsilon": 1.0 / eps, "degree": degree, "smoothing": ridge / eps,
                "note": "sqrt(r^2+e^2) = -e * scipy multiquadric(epsilon=1/e); smoothing_scipy = lambda/e"}
    if kernel in ("thin_plate_spline", "polyharmonic2"):
        return {"kernel": "thin_plate_spline", "epsilon": 1.0, "degree": degree, "smoothing": ridge,
                "note": "r^2 ln r identical to scipy thin_plate_spline, epsilon=1"}
    if kernel in ("cubic", "polyharmonic3"):
        return {"kernel": "cubic", "epsilon": 1.0, "degree": degree, "smoothing": ridge,
                "note": "r^3 identical to scipy cubic, epsilon=1"}
    if kernel in ("linear", "polyharmonic1"):
        return {"kernel": "linear", "epsilon": 1.0, "degree": degree, "smoothing": ridge,
                "note": "r = -scipy linear; the system (K - lambda I) c + P d = y is scipy's with c' = -c"}
    if kernel in ("quintic", "polyharmonic5"):
        return {"kernel": "quintic", "epsilon": 1.0, "degree": degree, "smoothing": ridge,
                "note": "r^5 = -scipy quintic; the system (K - lambda I) c + P d = y is scipy's with c' = -c"}
    return None  # polyharmonic4 / > 5, Matern, Wendland, Beckert-Wendland, ...: not in SciPy


def solve_scipy(mapping, ds):
    x = np.array(ds["points"], dtype=float)
    y = np.array(ds["values"], dtype=float)
    q = np.array(ds["queries"], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rbf = RBFInterpolator(x, y, kernel=mapping["kernel"], epsilon=mapping["epsilon"],
                              degree=mapping["degree"], smoothing=mapping["smoothing"])
        return [float(v) for v in rbf(q)]


# ----------------------------------------------------------------------------- formatting


def fmt(v):
    v = mpf(v)
    return "0" if v == 0 else mpmath.nstr(v, 17, min_fixed=0, max_fixed=0, strip_zeros=False)


def fmt_float(v):
    return "%.16e" % v


def auto_epsilon_nn(xs):
    """ScatteredRbf::auto_epsilon: mean nearest-neighbour distance (same summation order)."""
    n, d = len(xs), len(xs[0])
    total = 0.0
    for i in range(n):
        best = math.inf
        for j in range(n):
            if i == j:
                continue
            sq = 0.0
            for k in range(d):
                diff = xs[i][k] - xs[j][k]
                sq = sq + diff * diff
            best = min(best, math.sqrt(sq))
        total = total + best
    return total / n


def mean_pair_distance(xs):
    """KernelWidthStrategy::MeanDistance (unit scale factors)."""
    total, count = 0.0, 0
    n, d = len(xs), len(xs[0])
    for i in range(n):
        for j in range(i + 1, n):
            sq = 0.0
            for k in range(d):
                diff = (xs[i][k] - xs[j][k]) / 1.0
                sq = sq + diff * diff
            total = total + math.sqrt(sq)
            count += 1
    return total / count


def max_nn_distance(xs):
    """KernelWidthStrategy::MaxNearestNeighbor (unit scale factors)."""
    n, d = len(xs), len(xs[0])
    best_all = 0.0
    for i in range(n):
        best = math.inf
        for j in range(n):
            if i == j:
                continue
            sq = 0.0
            for k in range(d):
                diff = (xs[i][k] - xs[j][k]) / 1.0
                sq = sq + diff * diff
            best = min(best, math.sqrt(sq))
        best_all = max(best_all, best)
    return best_all


# ----------------------------------------------------------------------------- case list


CASES = []


def add(name, api, kernel, dataset, eps=None, ridge=0.0, degree=-1, alpha=1.0, strategy=None,
        eps_used=None, param=None, default_lambda=False, note="", table=None):
    xs = DATASETS[dataset]["points"]
    if eps_used is None:
        eps_used = 1.0 if eps is None else eps
    CASES.append({
        "name": name, "api": api, "kernel": kernel, "dataset": dataset,
        "epsilon": eps, "epsilon_used": eps_used, "ridge": ridge, "degree": degree,
        "alpha": alpha, "strategy": strategy, "default_lambda": default_lambda, "note": note,
        "table": table,
    })


# --- advanced::rbf::RBFInterpolator (no polynomial, no smoothing); epsilon powers of two
RBF_SETS = {
    "h2_10": {"gaussian": [1.0, 2.0], "multiquadric": [0.5, 2.0], "inverse_multiquadric": [0.5, 2.0]},
    "h2_25": {"gaussian": [0.5, 1.0], "multiquadric": [0.5, 2.0], "inverse_multiquadric": [0.5, 2.0]},
    "h2_60": {"gaussian": [0.25, 0.5], "multiquadric": [0.5, 2.0], "inverse_multiquadric": [0.5, 1.0]},
    "h1_12": {"gaussian": [0.5, 1.0], "multiquadric": [0.5, 2.0], "inverse_multiquadric": [0.5, 2.0]},
    "h3_20": {"gaussian": [0.5, 1.0], "multiquadric": [0.5, 2.0], "inverse_multiquadric": [0.5, 2.0]},
}
for ds_name, kernels in RBF_SETS.items():
    for kernel, epss in kernels.items():
        for e in epss:
            add("rbf_adv_%s_%s_e%g" % (ds_name, kernel, e), "rbf_adv", kernel, ds_name, eps=e)
    for kernel in ("thin_plate_spline", "linear", "cubic", "quintic"):
        add("rbf_adv_%s_%s" % (ds_name, kernel), "rbf_adv", kernel, ds_name, eps=1.0)
# wide Gaussian / multiquadric: ill-conditioned, report-only
for e in (2.0, 4.0):
    add("rbf_adv_h2_25_gaussian_wide_e%g" % e, "rbf_adv", "gaussian", "h2_25", eps=e)
add("rbf_adv_h2_60_gaussian_wide_e2", "rbf_adv", "gaussian", "h2_60", eps=2.0)
add("rbf_adv_h2_60_multiquadric_wide_e8", "rbf_adv", "multiquadric", "h2_60", eps=8.0)

# --- advanced::thinplate::ThinPlateSpline: documented r^2 ln r, degree 1, smoothing on the diagonal
for ds_name in ("h2_10", "h2_25", "h2_60", "h1_12", "h3_20"):
    add("tps_adv_%s_s0" % ds_name, "tps_adv", "thin_plate_spline", ds_name, eps=1.0, degree=1)
for s in (0.0, 1.0e-3, 0.1, 2.0):
    add("tps_adv_h2_25n_s%g" % s, "tps_adv", "thin_plate_spline", "h2_25n", eps=1.0, ridge=s, degree=1)
add("tps_adv_h2_60_s0.01", "tps_adv", "thin_plate_spline", "h2_60", eps=1.0, ridge=0.01, degree=1)
add("tps_adv_h1_12_s0.05", "tps_adv", "thin_plate_spline", "h1_12", eps=1.0, ridge=0.05, degree=1)
add("tps_adv_h3_20_s0.05", "tps_adv", "thin_plate_spline", "h3_20", eps=1.0, ridge=0.05, degree=1)

# --- rbf_interpolation::ScatteredRbf (new / new_with_nugget)
SC_POLY = {"thin_plate_spline": 1, "multiquadric": 1, "inverse_multiquadric": -1, "gaussian": -1}
for ds_name in ("h2_10", "h2_25", "h2_60", "h1_12", "h3_20"):
    add("scattered_%s_tps" % ds_name, "scattered", "thin_plate_spline", ds_name, eps=1.0, degree=1)
    for kernel, epss in (("multiquadric", (0.5, 2.0)), ("inverse_multiquadric", (0.5, 2.0)),
                         ("gaussian", (0.5, 1.0) if ds_name != "h2_60" else (0.25, 0.5))):
        for e in epss:
            add("scattered_%s_%s_e%g" % (ds_name, kernel, e), "scattered", kernel, ds_name, eps=e,
                degree=SC_POLY[kernel])
for kernel in SC_POLY:
    for nug in (1.0e-2, 0.3):
        add("scattered_h2_25n_%s_nugget%g" % (kernel, nug), "scattered", kernel, "h2_25n", eps=1.0,
            ridge=nug, degree=SC_POLY[kernel])
# auto epsilon (mean nearest-neighbour distance)
for kernel in ("multiquadric", "inverse_multiquadric", "gaussian"):
    add("scattered_h2_25_%s_auto_eps" % kernel, "scattered", kernel, "h2_25", eps=None,
        degree=SC_POLY[kernel], strategy="auto_nn",
        eps_used=auto_epsilon_nn(DATASETS["h2_25"]["points"]))
add("scattered_h1_12_gaussian_wide_e4", "scattered", "gaussian", "h1_12", eps=4.0)

# --- polyharmonic::PolyharmonicSpline (degree = order - 1)
for order in (1, 2, 3, 4):
    for ds_name in ("h2_25", "h2_60", "h1_12", "h3_20"):
        if order == 4 and ds_name == "h3_20":
            continue  # 20 monomials of degree <= 3 in 3-D: as many as data points
        add("polyharmonic%d_%s" % (order, ds_name), "polyharmonic", "polyharmonic%d" % order, ds_name,
            degree=order - 1)
add("polyharmonic5_h2_60", "polyharmonic", "polyharmonic5", "h2_60", degree=4)
add("polyharmonic5_h1_12", "polyharmonic", "polyharmonic5", "h1_12", degree=4)
add("polyharmonic3_h2_10", "polyharmonic", "polyharmonic3", "h2_10", degree=2)
for order in (1, 2, 3, 4):
    for s in (1.0e-2, 0.5):
        add("polyharmonic%d_h2_25n_s%g" % (order, s), "polyharmonic", "polyharmonic%d" % order, "h2_25n",
            ridge=s, degree=order - 1)

# --- advanced::enhanced_rbf (builder): polynomial = degree 1, lambda on the diagonal
ENH_STD = ("gaussian", "multiquadric", "inverse_multiquadric", "thin_plate_spline", "linear", "cubic", "quintic")
for ds_name in ("h2_10", "h2_25", "h2_60", "h1_12", "h3_20"):
    for kernel in ENH_STD:
        e = {"gaussian": 1.0 if ds_name != "h2_60" else 0.5, "multiquadric": 1.0,
             "inverse_multiquadric": 1.0}.get(kernel, 1.0)
        add("enh_%s_%s_poly_l0" % (ds_name, kernel), "enhanced", kernel, ds_name, eps=e, ridge=0.0, degree=1)
for kernel in ENH_STD:
    add("enh_h2_25_%s_nopoly_l0" % kernel, "enhanced", kernel, "h2_25", eps=1.0, ridge=0.0, degree=-1)
    add("enh_h2_25n_%s_poly_l0.05" % kernel, "enhanced", kernel, "h2_25n", eps=1.0, ridge=0.05, degree=1)
    add("enh_h2_25n_%s_nopoly_l0.05" % kernel, "enhanced", kernel, "h2_25n", eps=1.0, ridge=0.05, degree=-1)
for ds_name in ("h2_10", "h2_25", "h2_60", "h1_12", "h3_20"):
    for kernel, e in (("matern12", 0.5), ("matern32", 0.5), ("matern52", 0.5), ("wendland", 2.0),
                      ("beckert_wendland", 2.0)):
        add("enh_%s_%s" % (ds_name, kernel), "enhanced", kernel, ds_name, eps=e, ridge=0.0, degree=-1,
            alpha=4.0)
    for k in (1, 2, 3, 4, 5):
        add("enh_%s_polyharmonic%d_poly" % (ds_name, k), "enhanced", "polyharmonic%d" % k, ds_name, eps=1.0,
            ridge=0.0, degree=1)
for kernel, e in (("matern32", 0.5), ("matern52", 1.0), ("wendland", 2.0)):
    add("enh_h2_25n_%s_l0.05" % kernel, "enhanced", kernel, "h2_25n", eps=e, ridge=0.05, degree=-1)
    add("enh_h2_25n_%s_poly_l0.05" % kernel, "enhanced", kernel, "h2_25n", eps=e, ridge=0.05, degree=1)
# the builder's default lambda (1e-10) without calling with_lambda
add("enh_h2_25_gaussian_default_lambda", "enhanced", "gaussian", "h2_25", eps=1.0, ridge=1.0e-10, degree=-1,
    default_lambda=True)
add("enh_h2_25_thin_plate_default_lambda", "enhanced", "thin_plate_spline", "h2_25", eps=1.0, ridge=1.0e-10,
    degree=-1, default_lambda=True)
add("enh_h2_25_multiquadric_default_lambda", "enhanced", "multiquadric", "h2_25", eps=1.0, ridge=1.0e-10,
    degree=-1, default_lambda=True)
# width strategies: epsilon computed from the data
add("enh_h2_25_gaussian_mean_distance", "enhanced", "gaussian", "h2_25", eps=None, ridge=0.0, degree=-1,
    strategy="mean_distance", eps_used=mean_pair_distance(DATASETS["h2_25"]["points"]))
add("enh_h2_25_multiquadric_max_nn", "enhanced", "multiquadric", "h2_25", eps=None, ridge=0.0, degree=-1,
    strategy="max_nn", eps_used=max_nn_distance(DATASETS["h2_25"]["points"]))
# ill-conditioned (report-only by the cond rule)
add("enh_h2_25_gaussian_wide_e4", "enhanced", "gaussian", "h2_25", eps=4.0, ridge=0.0, degree=-1)
add("enh_h2_25_multiquadric_wide_e8", "enhanced", "multiquadric", "h2_25", eps=8.0, ridge=0.0, degree=1)

# --- griddata (Rbf: linear, RbfCubic: cubic, RbfThinPlate: tps); pure RBF, epsilon is unused by these kernels
for ds_name in ("h2_10", "h2_25", "h2_60"):
    for method, kernel in (("rbf", "linear"), ("rbf_cubic", "cubic"), ("rbf_thin_plate", "thin_plate_spline")):
        add("griddata_%s_%s" % (ds_name, method), "griddata", kernel, ds_name, eps=1.0, note=method)


# --- smoothing / nugget / lambda cases added with the correction of the sign of the diagonal term
# (written to rbf_smoothing_reference.json).  Every kernel SciPy has is referenced to SciPy.
SM = "smoothing"
# rbf_interpolation::ScatteredRbf: the data of the report (multiquadric, epsilon 0.5, nugget 0.02) ...
for nug in (0.0, 1.0e-3, 0.02, 0.3):
    add("scattered_bumps14_multiquadric_e0.5_nugget%g" % nug, "scattered", "multiquadric", "bumps14", eps=0.5,
        ridge=nug, degree=1, table=SM)
for kernel in ("thin_plate_spline", "inverse_multiquadric", "gaussian"):
    add("scattered_bumps14_%s_e0.5_nugget0.02" % kernel, "scattered", kernel, "bumps14", eps=0.5, ridge=0.02,
        degree=SC_POLY[kernel], table=SM)
# ... a wide multiquadric (ill-conditioned interpolant, regularized by the nugget)
for nug in (0.0, 1.0e-4):
    add("scattered_bumps14_multiquadric_e2_nugget%g" % nug, "scattered", "multiquadric", "bumps14", eps=2.0,
        ridge=nug, degree=1, table=SM)
for ds_name in ("h1_12n", "h3_20n"):
    for kernel in SC_POLY:
        add("scattered_%s_%s_nugget0.05" % (ds_name, kernel), "scattered", kernel, ds_name, eps=1.0,
            ridge=0.05, degree=SC_POLY[kernel], table=SM)
for e in (0.5, 2.0):
    add("scattered_h2_25n_multiquadric_e%g_nugget0.05" % e, "scattered", "multiquadric", "h2_25n", eps=e,
        ridge=0.05, degree=1, table=SM)

# advanced::rbf::RBFInterpolator::new_with_regularization (no polynomial: SciPy degree=-1)
for kernel in ("gaussian", "multiquadric", "inverse_multiquadric", "thin_plate_spline", "linear", "cubic", "quintic"):
    for reg in (1.0e-3, 0.1):
        add("rbf_adv_h2_25n_%s_reg%g" % (kernel, reg), "rbf_adv", kernel, "h2_25n", eps=1.0, ridge=reg, table=SM)
    add("rbf_adv_h1_12n_%s_reg0.05" % kernel, "rbf_adv", kernel, "h1_12n", eps=1.0, ridge=0.05, table=SM)

# polyharmonic::PolyharmonicSpline (degree = order - 1); orders 4, 6, 8 have no SciPy kernel
for s_val in (1.0e-2, 0.5):
    add("polyharmonic5_h2_25n_s%g" % s_val, "polyharmonic", "polyharmonic5", "h2_25n", ridge=s_val, degree=4,
        table=SM)
for order in (1, 2, 3, 4, 5, 6, 8):
    add("polyharmonic%d_h1_12n_s0.05" % order, "polyharmonic", "polyharmonic%d" % order, "h1_12n", ridge=0.05,
        degree=order - 1, table=SM)
for order in (1, 2, 3):
    add("polyharmonic%d_h3_20n_s0.05" % order, "polyharmonic", "polyharmonic%d" % order, "h3_20n", ridge=0.05,
        degree=order - 1, table=SM)

# advanced::enhanced_rbf (affine polynomial term, lambda on the diagonal)
for ds_name in ("h1_12n", "h3_20n"):
    for kernel in ENH_STD:
        add("enh_%s_%s_poly_l0.05" % (ds_name, kernel), "enhanced", kernel, ds_name, eps=1.0, ridge=0.05,
            degree=1, table=SM)
for ds_name in ("h2_25n", "h1_12n"):
    for k in (1, 2, 3, 4, 5):
        add("enh_%s_polyharmonic%d_poly_l0.05" % (ds_name, k), "enhanced", "polyharmonic%d" % k, ds_name,
            eps=1.0, ridge=0.05, degree=1, table=SM)



# ----------------------------------------------------------------------------- stability / enhanced extras
#
# Written to ``rbf_stability_reference.json`` (small; ``--only-extras`` regenerates just this file):
#   * hilbert        2-norm condition number (mpmath SVD, 50 digits) of the DOUBLE matrix with
#                    entries fl(1 / (i + j + 1)), n = 2 .. 9, and exact 1-norm condition number
#   * loo / gcv      leave-one-out residuals by explicit refit (mpmath, 50 digits) and the GCV score
#                    through the hat matrix built column by column (fitted values of unit data
#                    vectors), for the enhanced single-scale interpolant
#   * multiscale     interpolant with weights shared by all scales, (sum_s K_s + lambda I) c = y
#   * adaptive       adaptive Gaussian: width eps * rho_j / mean(rho), rho_j = nearest-neighbour
#                    distance of centre j; matrix A_ij = exp(-r_ij^2 / w_j^2)


def mp_matrix_from_doubles(rows):
    return mpmath.matrix([[mpf(v) for v in row] for row in rows])


def hilbert_double(n):
    return [[1.0 / float(i + j + 1) for j in range(n)] for i in range(n)]


def exact_cond_1(a):
    n = a.rows
    inv = mpmath.inverse(a)
    norm1 = lambda m: max(sum(abs(m[i, j]) for i in range(m.rows)) for j in range(m.cols))
    return norm1(a) * norm1(inv)


def round_half_away(x):
    return math.copysign(math.floor(abs(x) + 0.5), x)


def scattered_cond1_scaled(case, ds):
    """Exact 1-norm condition number of the double matrix ``ScatteredRbf`` factors (module docstring)."""
    xs = ds["points"]
    n, dim = len(xs), len(xs[0])
    kernel, eps, ridge = case["kernel"], float(case["epsilon_used"]), float(case["ridge"])

    def kern(r):
        if kernel == "thin_plate_spline":
            r2 = r * r
            return 0.0 if (r == 0.0 or r2 == 0.0) else r2 * math.log(r)
        if kernel == "multiquadric":
            return math.sqrt(r * r + eps * eps)
        if kernel == "inverse_multiquadric":
            return 1.0 / math.sqrt(r * r + eps * eps)
        if kernel == "gaussian":
            return math.exp((-r * r) / (eps * eps))
        raise ValueError(kernel)

    signed = float(kernel_sign(kernel)) * ridge
    k = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sq = 0.0
            for c in range(dim):
                diff = xs[i][c] - xs[j][c]
                sq = sq + diff * diff
            k[i][j] = kern(math.sqrt(sq))
        k[i][i] = k[i][i] + signed
    poly = 1 + dim if kernel in ("thin_plate_spline", "multiquadric") else 0
    columns = []
    for jcol in range(poly):
        columns.append([1.0 if jcol == 0 else xs[i][jcol - 1] for i in range(n)])
    kernel_max = max(abs(v) for row in k for v in row)
    scales = []
    for col in columns:
        col_max = max(abs(v) for v in col)
        if col_max > 0.0 and kernel_max > 0.0:
            scales.append(2.0 ** round_half_away(math.log2(kernel_max / col_max)))
        else:
            scales.append(1.0)
    size = n + poly
    full = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(n):
            full[i][j] = k[i][j]
    for jcol, col in enumerate(columns):
        for i in range(n):
            full[i][n + jcol] = col[i] * scales[jcol]
            full[n + jcol][i] = col[i] * scales[jcol]
    with mp.workdps(50):
        return exact_cond_1(mp_matrix_from_doubles(full))


def hilbert_section():
    rows = []
    with mp.workdps(50):
        for n in range(2, 10):
            h = hilbert_double(n)
            a = mp_matrix_from_doubles(h)
            rows.append({
                "n": n,
                "matrix": [[repr(v) for v in r] for r in h],
                "cond2": fmt(condition_number(a)),
                "cond1": fmt(exact_cond_1(a)),
            })
    return rows


def enhanced_matrix(kernel, xs, eps_list, ratios, ridge, degree):
    """Augmented matrix of sum_s K_s + ridge I (+ polynomial block of total degree <= degree)."""
    n, dim = len(xs), len(xs[0])
    monos = monomials(dim, degree)
    m = len(monos)
    a = mpmath.matrix(n + m, n + m)
    for i in range(n):
        for j in range(n):
            total = mpf(0)
            for e in eps_list:
                total += phi(kernel, dist(xs[i], xs[j]), mpf(e) * ratios[j], mpf(1))
            a[i, j] = total
        a[i, i] += kernel_sign(kernel) * ridge
        for j, ex in enumerate(monos):
            v = monomial_value(ex, xs[i])
            a[i, n + j] = v
            a[n + j, i] = v
    return a, monos


def enhanced_predict(kernel, xs, eps_list, ratios, monos, sol, queries):
    n = len(xs)
    out = []
    for q in queries:
        f = mpf(0)
        for i in range(n):
            for e in eps_list:
                f += sol[i] * phi(kernel, dist(q, xs[i]), mpf(e) * ratios[i], mpf(1))
        for j, ex in enumerate(monos):
            f += sol[n + j] * monomial_value(ex, q)
        out.append(f)
    return out


def adaptive_ratios(xs):
    """rho_j / mean(rho): nearest-neighbour distances computed in double precision like the Rust code."""
    n, d = len(xs), len(xs[0])
    rho = []
    for i in range(n):
        best = math.inf
        for j in range(n):
            if i == j:
                continue
            sq = 0.0
            for k in range(d):
                diff = (xs[i][k] - xs[j][k]) / 1.0
                sq = sq + diff * diff
            best = min(best, math.sqrt(sq))
        rho.append(best)
    total = 0.0
    for r in rho:
        total = total + r
    mean = total / n
    return [r / mean for r in rho]


def solve_enhanced_case(name, kind, kernel, dataset, eps_list, ridge, degree, adaptive=False):
    ds = DATASETS[dataset]
    xs, ys = ds["points"], [mpf(v) for v in ds["values"]]
    n = len(xs)
    ratios = [mpf(r) for r in adaptive_ratios(xs)] if adaptive else [mpf(1)] * n
    with mp.workdps(50):
        a, monos = enhanced_matrix(kernel, xs, eps_list, ratios, mpf(ridge), degree)
        rhs = mpmath.matrix(a.rows, 1)
        for i in range(n):
            rhs[i] = ys[i]
        sol = mpmath.lu_solve(a, rhs)
        row = {"name": name, "kind": kind, "kernel": kernel, "dataset": dataset,
               "epsilons": [repr(float(e)) for e in eps_list], "ridge": repr(float(ridge)),
               "degree": degree, "adaptive": adaptive, "condition_number": mpmath.nstr(condition_number(a), 6)}
        if kind == "loo":
            # explicit refit without point i (same kernel, widths, ridge, polynomial)
            res = []
            for i in range(n):
                keep = [k for k in range(n) if k != i]
                sub_xs = [xs[k] for k in keep]
                sub_ratios = [ratios[k] for k in keep]
                a2, monos2 = enhanced_matrix(kernel, sub_xs, eps_list, sub_ratios, mpf(ridge), degree)
                rhs2 = mpmath.matrix(a2.rows, 1)
                for t, k in enumerate(keep):
                    rhs2[t] = ys[k]
                sol2 = mpmath.lu_solve(a2, rhs2)
                pred = enhanced_predict(kernel, sub_xs, eps_list, sub_ratios, monos2, sol2, [xs[i]])[0]
                res.append(ys[i] - pred)
            row["loo_residuals"] = [fmt(v) for v in res]
            row["loo_mse"] = fmt(sum(v * v for v in res) / n)
        elif kind == "gcv":
            # hat matrix column by column: fitted values at the data for the data vector e_j
            hat_diag_trace = mpf(0)
            for j in range(n):
                rhs_j = mpmath.matrix(a.rows, 1)
                rhs_j[j] = mpf(1)
                sol_j = mpmath.lu_solve(a, rhs_j)
                fitted_j = enhanced_predict_no_ridge(kernel, xs, eps_list, ratios, monos, sol_j, xs)
                hat_diag_trace += fitted_j[j]
            fitted = enhanced_predict_no_ridge(kernel, xs, eps_list, ratios, monos, sol, xs)
            rss = sum((ys[i] - fitted[i]) ** 2 for i in range(n))
            tr = n - hat_diag_trace
            row["gcv"] = fmt(n * rss / (tr * tr))
        else:  # "fit"
            queries = ds["queries"]
            preds = enhanced_predict(kernel, xs, eps_list, ratios, monos, sol, queries)
            row["mp"] = [fmt(v) for v in preds]
        return row


def enhanced_predict_no_ridge(kernel, xs, eps_list, ratios, monos, sol, queries):
    return enhanced_predict(kernel, xs, eps_list, ratios, monos, sol, queries)


def build_extras(root):
    cases = []
    for kernel, e in (("gaussian", 1.0), ("matern32", 0.5), ("thin_plate_spline", 1.0)):
        for degree in (-1, 1):
            tag = "poly" if degree == 1 else "nopoly"
            cases.append(solve_enhanced_case("loo_%s_%s" % (kernel, tag), "loo", kernel, "h2_25n", [e], 0.05, degree))
            cases.append(solve_enhanced_case("gcv_%s_%s" % (kernel, tag), "gcv", kernel, "h2_25n", [e], 0.05, degree))
    cases.append(solve_enhanced_case("loo_gaussian_l0", "loo", "gaussian", "h2_25", [1.0], 0.0, -1))
    for degree in (-1, 1):
        tag = "poly" if degree == 1 else "nopoly"
        cases.append(solve_enhanced_case("multiscale_gaussian_%s" % tag, "fit", "gaussian", "h2_25n", [0.5, 1.0, 2.0], 0.05, degree))
        cases.append(solve_enhanced_case("multiscale_gaussian_l0_%s" % tag, "fit", "gaussian", "h2_25", [0.5, 1.0, 2.0], 0.0, degree))
    cases.append(solve_enhanced_case("multiscale_matern52", "fit", "matern52", "h2_25n", [0.5, 1.0], 0.05, -1))
    cases.append(solve_enhanced_case("adaptive_gaussian", "fit", "gaussian", "h2_25n", [1.0], 0.05, -1, adaptive=True))
    cases.append(solve_enhanced_case("adaptive_gaussian_l0", "fit", "gaussian", "h2_25", [1.0], 0.0, -1, adaptive=True))
    used = sorted({c["dataset"] for c in cases})
    datasets = {}
    for name in used:
        ds = DATASETS[name]
        datasets[name] = {
            "dim": ds["dim"],
            "points": [[repr(c) for c in p] for p in ds["points"]],
            "values": [repr(v) for v in ds["values"]],
            "queries": [[repr(c) for c in q] for q in ds["queries"]],
            "query_kinds": ds["query_kinds"],
        }
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_rbf.py",
            "mpmath": mpmath.__version__,
            "note": "mpmath only (50 digits): Hilbert condition numbers of the double matrices, "
                    "leave-one-out by explicit refit, GCV through the hat matrix, multi-scale and "
                    "adaptive-Gaussian systems as documented in the generator; 17 significant digits",
        },
        "hilbert": hilbert_section(),
        "datasets": datasets,
        "cases": cases,
    }
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "rbf_stability_reference.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print("wrote %s: %d hilbert rows, %d cases" % (os.path.relpath(out_path, root), len(document["hilbert"]), len(cases)))


# ----------------------------------------------------------------------------- main


def build(case):
    ds = DATASETS[case["dataset"]]
    case = dict(case)
    case["epsilon_used"] = repr(float(case["epsilon_used"]))
    case["ridge"] = repr(float(case["ridge"]))
    case["alpha"] = repr(float(case["alpha"]))
    scale = max(1.0, max(abs(v) for v in ds["values"]))

    # two precisions that must agree to 1e-30; ill-conditioned cases escalate (50/80 -> 100/150 -> 160/240)
    for low, high in ((50, 80), (100, 150), (160, 240)):
        preds50, mags, a = solve_mp(case, ds, low)
        preds80, _, _ = solve_mp(case, ds, high)
        worst = max(abs(p - q) / max(mpf(1), abs(p)) for p, q in zip(preds50, preds80))
        if worst <= mpf("1e-30"):
            break
    else:
        raise RuntimeError("two precisions disagree: %s (%s)" % (case["name"], mpmath.nstr(worst, 4)))
    cond = condition_number(a)
    cond_f = float(cond)

    # interpolation property for ridge == 0: the mpmath solution reproduces the data
    if float(case["ridge"]) == 0.0:
        n = len(ds["points"])
        for k, kind in enumerate(ds["query_kinds"]):
            if kind == "data":
                idx = [i for i, p in enumerate(ds["points"]) if p == ds["queries"][k]][0]
                if abs(preds50[k] - mpf(ds["values"][idx])) > mpf("1e-20") * max(mpf(1), cond):
                    raise RuntimeError("mp solution does not interpolate: %s" % case["name"])

    mapping = scipy_mapping(case)
    ref_kind, ref_scipy, diff = "b", None, None
    if mapping is not None:
        ref_scipy = solve_scipy(mapping, ds)
        diff = max(abs(mpf(s) - p) for s, p in zip(ref_scipy, preds50))
        bound = 64 * cond * mpf(2.2e-16) * max(mpf(scale), max(mags))
        if cond_f < COND_LIMIT and diff > bound:
            raise RuntimeError("SciPy mapping disagrees with mpmath: %s (diff %s, bound %s, cond %s)" % (
                case["name"], mpmath.nstr(diff, 4), mpmath.nstr(bound, 4), mpmath.nstr(cond, 4)))
        if cond_f < COND_LIMIT:
            ref_kind = "a"
    row = {
        "name": case["name"], "api": case["api"], "kernel": case["kernel"], "dataset": case["dataset"],
        "epsilon": None if case["epsilon"] is None else repr(float(case["epsilon"])),
        "epsilon_used": case["epsilon_used"], "ridge": case["ridge"], "degree": case["degree"],
        "alpha": case["alpha"], "strategy": case["strategy"], "default_lambda": case["default_lambda"],
        "note": case["note"],
        "ref_kind": ref_kind,
        "scipy_map": None if mapping is None else {
            "kernel": mapping["kernel"], "epsilon": repr(mapping["epsilon"]), "degree": mapping["degree"],
            "smoothing": repr(mapping["smoothing"]), "note": mapping["note"]},
        "condition_number": mpmath.nstr(cond, 6),
        "section": "check" if cond_f < COND_LIMIT else "report",
        "scipy_vs_mp": None if diff is None else mpmath.nstr(diff, 4),
        "mp": [fmt(v) for v in preds50],
        "scipy": None if ref_scipy is None else [fmt_float(v) for v in ref_scipy],
        "mag": [fmt(v) for v in mags],
    }
    if case["api"] == "scattered":
        row["cond1_scaled"] = fmt(scattered_cond1_scaled(case, ds))
    # legacy diagnostic: the former kernel of advanced::thinplate was r^2 ln(r^2) = 2 r^2 ln r,
    # i.e. SciPy tps with smoothing = s / 2.  The kernel is r^2 ln r now (SciPy's tps with smoothing s,
    # the primary reference); the legacy values are kept so that the test can print the difference.
    if case["api"] == "tps_adv" and float(case["ridge"]) > 0.0:
        alt = dict(mapping)
        alt["smoothing"] = mapping["smoothing"] / 2.0
        row["alt_scipy_as_coded"] = [fmt_float(v) for v in solve_scipy(alt, ds)]
        row["alt_note"] = "kernel coded as r^2 ln(r^2) = 2 r^2 ln r: equals SciPy tps with smoothing = s/2"
    return row


# one table per group of Rust modules (each stays below ~300 KB); all read by tests/rbf_reference.rs
OUTPUTS = {
    "rbf_reference.json": ("rbf_adv", "griddata"),
    "rbf_scattered_reference.json": ("scattered", "polyharmonic", "tps_adv"),
    "rbf_enhanced_reference.json": ("enhanced",),
    "rbf_smoothing_reference.json": ("rbf_adv", "scattered", "polyharmonic", "enhanced"),
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    if "--only-extras" in sys.argv[1:]:
        build_extras(root)
        return
    rows = [build(c) for c in CASES]
    tables = [c["table"] for c in CASES]
    lines = []
    for file_name, apis in OUTPUTS.items():
        in_smoothing = file_name == "rbf_smoothing_reference.json"
        group = [r for r, t in zip(rows, tables) if r["api"] in apis and (t == "smoothing") == in_smoothing]
        used = sorted({r["dataset"] for r in group})
        datasets = {}
        for name in used:
            ds = DATASETS[name]
            datasets[name] = {
                "dim": ds["dim"],
                "points": [[repr(c) for c in p] for p in ds["points"]],
                "values": [repr(v) for v in ds["values"]],
                "queries": [[repr(c) for c in q] for q in ds["queries"]],
                "query_kinds": ds["query_kinds"],
            }
        document = {
            "meta": {
                "generator": "scripts/reference_values/gen_interpolate_rbf.py",
                "mpmath": mpmath.__version__, "scipy": scipy.__version__, "numpy": np.__version__,
                "apis": list(apis),
                "note": "mp: dense solve of the documented system (50 digits, checked at 80 digits to 1e-30); "
                        "scipy: RBFInterpolator where the mapping is exact; 17 significant digits",
            },
            "datasets": datasets,
            "cases": group,
        }
        out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", file_name)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=1)
            handle.write("\n")
        lines.append(os.path.relpath(out_path, root))
    check = sum(1 for r in rows if r["section"] == "check")
    kind_a = sum(1 for r in rows if r["ref_kind"] == "a")
    conds = [float(r["condition_number"]) for r in rows]
    print("wrote %s: %d cases (%d check / %d report-only; %d scipy-referenced kind a, %d mpmath kind b), "
          "cond %.1e .. %.1e" % (", ".join(lines), len(rows), check, len(rows) - check,
                                  kind_a, len(rows) - kind_a, min(conds), max(conds)))
    build_extras(root)


if __name__ == "__main__":
    main()
