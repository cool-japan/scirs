#!/usr/bin/env python3
"""Reference table for the condition rule of the dense RBF solves of scirs2-interpolate.

Writes ``scirs2-interpolate/tests/data/rbf_conditioning_reference.json`` (read by
``scirs2-interpolate/tests/rbf_conditioning_reference.rs``).  Deterministic (Halton points, fixed
lists, closed-form functions), no arguments:

    python3 scripts/reference_values/gen_interpolate_rbf_conditioning.py

The rule under test: the dense system that an RBF interpolator factors is refused with
``InterpolateError::NumericalInstability`` when its estimated 1-norm condition number exceeds
``1/eps`` (``eps`` the machine epsilon of the scalar type); otherwise the fit is returned and its
surface is accurate to ``|f~(x) - f(x)| <= 64 * Lambda(x) * kappa * eps * max|y|``.

Every case is the dense system ``A = [[K + s ridge I, P W], [W P^T, 0]]`` that the Rust type
factors (``AugmentedSystem``): ``W`` is the exact power-of-two column scaling that makes the
largest entry of every polynomial column of the order of ``max|K|`` (``max|K|`` taken over the
double-rounded entries, the exponent ``round(log2(max|K| / max|column|))``, ties away from zero);
for the polyharmonic spline the coordinates are the normalized ones ``(x - centre) / 2^k``.  All
of it is evaluated in mpmath at 100 digits from the (bit-identical) double inputs:

* ``kappa1``: the exact 1-norm condition number ``||A||_1 ||A^-1||_1`` of that matrix.  Cases
  with ``expect == "refuse"`` must have ``kappa1 > 1/eps`` (checked here), cases with
  ``expect == "accept"`` ``kappa1 <= 0.9/eps`` (checked here);
* for accepted cases the interpolant ``f(q) = k(q)^T A^-1 [y; 0]`` at queries strictly inside the
  convex hull of the data (midpoints and centroids of data points) and the Lebesgue function
  ``Lambda(q) = ||A^-1 k(q)||_1`` with ``k(q) = [phi(|q - x_i|); W p(q)]`` (the right-hand
  side of the same scaled system).

The truth is the exact solution of the mathematical interpolation problem; nothing in the table
is produced by the Rust code.  ``f32`` cases use inputs rounded to single precision (written as
the double that represents them exactly).
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import mpmath  # noqa: E402
from mpmath import mp, mpf  # noqa: E402

import gen_interpolate_rbf as base  # noqa: E402

DPS = 100
EPS = {"f64": 2.220446049250313e-16, "f32": 1.1920928955078125e-07}


def r17(v):
    """Python float -> the repr string (bit-identical round trip)."""
    return repr(float(v))


def to_dtype(v, dtype):
    return float(np.float32(v)) if dtype == "f32" else float(v)


# ----------------------------------------------------------------------------- data


def halton_set(n, dim, offset, dtype="f64"):
    xs = [[to_dtype(c, dtype) for c in p] for p in base.points(n, dim, offset)]
    ys = [to_dtype(base.field(p), dtype) for p in xs]
    return xs, ys


# the 14 points of the report that found the defect (the page's default two-bump data)
DEF14 = [
    (0.08, 0.12, 0.0948), (0.25, 0.82, 0.0065), (0.45, 0.15, 0.2244), (0.62, 0.45, 0.16),
    (0.9, 0.2, 0.0003), (0.18, 0.45, 0.5233), (0.33, 0.33, 0.8744), (0.5, 0.72, 0.1499),
    (0.75, 0.88, 0.1791), (0.86, 0.58, 0.2612), (0.1, 0.94, 0.0002), (0.64, 0.07, 0.0121),
    (0.94, 0.94, 0.0146), (0.4, 0.56, 0.2847),
]


def def14_set():
    return [[a, b] for a, b, _ in DEF14], [c for _, _, c in DEF14]


def lattice_set(side=7, dtype="f64"):
    """side x side lattice with coordinates multiples of 0.01, values rounded to 3 decimals."""
    xs, ys = [], []
    for j in range(side):
        for i in range(side):
            x = round((0.05 + 0.15 * i) * 100.0) / 100.0
            y = round((0.05 + 0.15 * j) * 100.0) / 100.0
            z = 0.9 * math.exp(-((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.045) \
                + 0.7 * math.exp(-((x - 0.72) ** 2 + (y - 0.68) ** 2) / 0.03)
            xs.append([to_dtype(x, dtype), to_dtype(y, dtype)])
            ys.append(to_dtype(round(z * 1000.0) / 1000.0, dtype))
    return xs, ys


def collinear_set(n, delta, dtype="f64"):
    """Halton abscissae on the line y = 0.5 x + 0.25, perturbed by delta * wobble."""
    xs = []
    for i in range(n):
        x = base.halton(i + 1, 2)
        xs.append([to_dtype(x, dtype), to_dtype(0.5 * x + 0.25 + delta * base.wobble(i), dtype)])
    ys = [to_dtype(base.field(p), dtype) for p in xs]
    return xs, ys


def near_duplicate_set(n, gap, dtype="f64"):
    """Halton points plus a copy of point 3 moved by (gap, gap), with a different value."""
    xs, ys = halton_set(n, 2, 0, dtype)
    xs.append([to_dtype(xs[3][0] + gap, dtype), to_dtype(xs[3][1] + gap, dtype)])
    ys.append(to_dtype(ys[3] + 0.01, dtype))
    return xs, ys


def make_queries(xs, dtype, count=10):
    """Midpoints of pairs and centroids of triples of data points: strictly inside the hull."""
    n = len(xs)
    out = []
    for t in range(count):
        if t % 2 == 0:
            a, b = (3 * t + 1) % n, (5 * t + 2) % n
            if a == b:
                b = (b + 1) % n
            q = [(xs[a][c] + xs[b][c]) / 2.0 for c in range(len(xs[0]))]
        else:
            a, b, c3 = (2 * t + 1) % n, (7 * t + 3) % n, (11 * t + 5) % n
            if len({a, b, c3}) < 3:
                b, c3 = (a + 1) % n, (a + 2) % n
            q = [(xs[a][c] + xs[b][c] + xs[c3][c]) / 3.0 for c in range(len(xs[0]))]
        out.append([to_dtype(v, dtype) for v in q])
    return out


# ----------------------------------------------------------------------------- the matrix


def half_away(x):
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def normalization(xs):
    """Centre and power-of-two scale of ``polyharmonic::normalization`` (doubles)."""
    dim = len(xs[0])
    center, extent = [], 0.0
    for k in range(dim):
        lo = min(p[k] for p in xs)
        hi = max(p[k] for p in xs)
        center.append((lo + hi) / 2.0)
        extent = max(extent, hi - lo)
    scale = 2.0 ** half_away(math.log2(extent)) if extent > 0 else 1.0
    return center, scale


def kernel_fn(kernel, eps_list, alpha=1.0):
    def f(r):
        total = mpf(0)
        for e in eps_list:
            total += base.phi(kernel, r, mpf(e), mpf(alpha))
        return total
    return f


def build_system(spec, xs, queries):
    """Exact scaled system of the case and its evaluation data.

    Returns (kappa1, f_at_queries, lambda_at_queries) as mpf values.
    """
    api, kernel, dtype = spec["api"], spec["kernel"], spec["dtype"]
    ridge, degree = spec["ridge"], spec["degree"]
    eps_list = spec["eps_list"]
    n, dim = len(xs), len(xs[0])
    ys = [mpf(v) for v in spec["values"]]

    # coordinates used by the system (normalized for the polyharmonic spline)
    if api == "polyharmonic":
        center, scale = normalization(xs)
        coords = [[(mpf(p[k]) - mpf(center[k])) / mpf(scale) for k in range(dim)] for p in xs]
        qcoords = [[(mpf(q[k]) - mpf(center[k])) / mpf(scale) for k in range(dim)] for q in queries]
        order = int(kernel[len("polyharmonic"):])
        ridge_used = mpf(ridge) / mpf(scale) ** order
        # the doubles of the normalized coordinates (for the column maxima only)
        dcoords = [[(p[k] - center[k]) / scale for k in range(dim)] for p in xs]
    else:
        coords = [[mpf(c) for c in p] for p in xs]
        qcoords = [[mpf(c) for c in q] for q in queries]
        ridge_used = mpf(ridge)
        dcoords = xs
    phi = kernel_fn(kernel, eps_list, spec.get("alpha", 1.0))
    sign = base.kernel_sign(kernel) if api != "tps_adv" else 1
    monos = base.monomials(dim, degree)
    m = len(monos)

    def d(a, b):
        return mpmath.sqrt(sum((u - v) ** 2 for u, v in zip(a, b)))

    a = mpmath.matrix(n + m, n + m)
    kmax = 0.0
    for i in range(n):
        for j in range(n):
            v = phi(d(coords[i], coords[j]))
            a[i, j] = v
        a[i, i] += sign * ridge_used
        for j in range(n):
            kmax = max(kmax, abs(float(a[i, j])))
    scales = []
    for e in monos:
        col = [base.monomial_value(e, dcoords[i]) for i in range(n)]
        cmax = max(abs(float(v)) for v in col)
        scales.append(mpf(2.0) ** half_away(math.log2(kmax / cmax)) if cmax > 0 and kmax > 0 else mpf(1))
    for jc, e in enumerate(monos):
        for i in range(n):
            v = base.monomial_value(e, coords[i]) * scales[jc]
            a[i, n + jc] = v
            a[n + jc, i] = v
    ainv = mpmath.inverse(a)
    norm1 = lambda mat: max(sum(abs(mat[i, j]) for i in range(mat.rows)) for j in range(mat.cols))
    kappa = norm1(a) * norm1(ainv)
    rhs = mpmath.matrix(n + m, 1)
    for i in range(n):
        rhs[i] = ys[i]
    z = ainv * rhs
    fq, lam = [], []
    for q in qcoords:
        kv = mpmath.matrix(n + m, 1)
        for i in range(n):
            kv[i] = phi(d(q, coords[i]))
        for jc, e in enumerate(monos):
            kv[n + jc] = base.monomial_value(e, q) * scales[jc]
        u = ainv * kv
        f_u = sum(u[i] * rhs[i] for i in range(n + m))
        f_z = sum(z[i] * kv[i] for i in range(n + m))
        assert abs(f_u - f_z) <= mpf(10) ** (-60) * (1 + abs(f_z)), "inconsistent evaluation"
        fq.append(f_z)
        lam.append(sum(abs(u[i]) for i in range(n + m)))
    return kappa, fq, lam


def gpu_or_ooc_kappa(spec, xs):
    """Exact 1-norm condition number of the plain kernel matrix of the GPU / out-of-core solvers
    (no polynomial, no scaling)."""
    n = len(xs)
    api, e = spec["api"], mpf(spec["eps_list"][0])
    ridge = mpf(spec["ridge"])
    coords = [[mpf(c) for c in p] for p in xs]
    a = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            r2 = sum((u - v) ** 2 for u, v in zip(coords[i], coords[j]))
            if api == "gpu":      # exp(-(eps r)^2)
                a[i, j] = mpmath.exp(-(e * e) * r2)
            else:                 # ooc: exp(-eps r^2)
                a[i, j] = mpmath.exp(-e * r2)
        a[i, i] += ridge
    ainv = mpmath.inverse(a)
    norm1 = lambda mat: max(sum(abs(mat[i, j]) for i in range(mat.rows)) for j in range(mat.cols))
    return norm1(a) * norm1(ainv)


# ----------------------------------------------------------------------------- cases

CASES = []


def add(name, api, kernel, data, eps, expect, ridge=0.0, degree=None, dtype="f64", eps_list=None,
        note="", alpha=1.0, dataset=None):
    if degree is None:
        if api == "scattered":
            degree = 1 if kernel in ("thin_plate_spline", "multiquadric") else -1
        elif api == "tps_adv":
            degree = 1
        elif api == "polyharmonic":
            degree = int(kernel[len("polyharmonic"):]) - 1
        else:
            degree = -1
    xs, ys = data
    CASES.append({
        "name": name, "api": api, "kernel": kernel, "eps": eps,
        "eps_list": eps_list if eps_list is not None else [eps],
        "ridge": ridge, "degree": degree, "dtype": dtype, "expect": expect, "note": note,
        "alpha": alpha, "points": xs, "values": ys, "dataset": dataset or name,
    })


H = {}


def hs(n, offset=0, dtype="f64"):
    key = ("h", n, offset, dtype)
    if key not in H:
        H[key] = halton_set(n, 2, offset, dtype)
    return H[key]


def width(pos, lo=0.02, hi=20.0):
    """The page's epsilon slider: lo * (hi / lo) ** (pos / 200)."""
    return lo * (hi / lo) ** (pos / 200.0)


DEF = def14_set()
LAT = lattice_set(7)

# ---- must be refused ----------------------------------------------------------------------
# the reviewer's cases (the page's default 14 points, ScatteredRbf)
add("def14_scattered_mq_eps20", "scattered", "multiquadric", DEF, 20.0, "refuse",
    note="reviewer: accepted with kappa 4.7e16, surface 0.229 off at (0, 0)", dataset="def14")
add("def14_scattered_gauss_eps16.26", "scattered", "gaussian", DEF, width(194), "refuse",
    note="reviewer: accepted with kappa 1.2e16, surface error 2.8e-2", dataset="def14")
add("lattice7_scattered_gauss_eps0.99", "scattered", "gaussian", LAT, 0.99, "refuse",
    note="reviewer: kappa 1.6e17, error 0.144", dataset="lattice7")
add("lattice7_scattered_mq_eps1.78", "scattered", "multiquadric", LAT, 1.78, "refuse",
    note="reviewer: kappa 3.3e18, error 5.57", dataset="lattice7")
add("lattice7_rbf_adv_gauss_eps1", "rbf_adv", "gaussian", LAT, 1.0, "refuse",
    note="reviewer: RBFInterpolator::new returned Ok with misfit 7.3e-2, kappa 1.9e18",
    dataset="lattice7")
# further kernels / APIs (kappa checked by this generator)
add("lattice7_scattered_imq_eps5", "scattered", "inverse_multiquadric", LAT, 5.0, "refuse",
    dataset="lattice7")
add("lattice7_scattered_gauss_eps1_nugget1e-14", "scattered", "gaussian", LAT, 1.0, "refuse",
    ridge=1e-14, note="a nugget far below the rounding level does not help", dataset="lattice7")
add("lattice7_rbf_adv_mq_eps1.78", "rbf_adv", "multiquadric", LAT, 1.78, "refuse", dataset="lattice7")
add("lattice7_rbf_adv_gauss_eps1_ridge1e-15", "rbf_adv", "gaussian", LAT, 1.0, "refuse",
    ridge=1e-15, dataset="lattice7")
add("def14_rbf_adv_gauss_eps16.26", "rbf_adv", "gaussian", DEF, width(194), "refuse", dataset="def14")
add("lattice7_enhanced_gauss_eps1", "enhanced", "gaussian", LAT, 1.0, "refuse", degree=-1,
    dataset="lattice7")
add("lattice7_enhanced_gauss_eps1_poly", "enhanced", "gaussian", LAT, 1.0, "refuse", degree=1,
    dataset="lattice7")
add("lattice7_enhanced_multiscale_gauss", "enhanced_multi", "gaussian", LAT, 1.0, "refuse",
    eps_list=[1.0, 1.5], degree=-1, dataset="lattice7")
add("lattice7_enhanced_multiscale_gauss_poly", "enhanced_multi", "gaussian", LAT, 1.0, "refuse",
    eps_list=[1.0, 1.5], degree=1, dataset="lattice7")
add("lattice7_enhanced_matern52_eps200_poly", "enhanced", "matern52", LAT, 200.0, "refuse", degree=1,
    dataset="lattice7")
add("lattice7_gpu_gauss", "gpu", "gaussian", LAT, 1.0 / 0.99, "refuse",
    note="GpuRbfSolver: exp(-(eps r)^2), eps = 1/0.99", dataset="lattice7")
add("lattice7_ooc_gauss", "ooc", "gaussian", LAT, 1.0 / (0.99 * 0.99), "refuse", ridge=0.0,
    note="OutOfCoreRbf: exp(-eps r^2), eps = 1/0.99^2", dataset="lattice7")
# nearly coincident points
add("neardup_scattered_gauss", "scattered", "gaussian", near_duplicate_set(20, 1e-9), 0.5, "refuse",
    note="a point 1.4e-9 from another", dataset="neardup")
add("neardup_rbf_adv_imq", "rbf_adv", "inverse_multiquadric", near_duplicate_set(20, 1e-9), 1.0,
    "refuse", dataset="neardup")
add("neardup_tps_adv", "tps_adv", "thin_plate_spline", near_duplicate_set(20, 1e-9), 1.0, "refuse",
    dataset="neardup")
# nearly collinear points: thin-plate / polyharmonic (affine part nearly rank deficient)
add("collinear1e-9_tps_adv", "tps_adv", "thin_plate_spline", collinear_set(24, 1e-9), 1.0, "refuse",
    dataset="collinear1e-9")
add("collinear1e-9_scattered_tps", "scattered", "thin_plate_spline", collinear_set(24, 1e-9), None,
    "refuse", dataset="collinear1e-9")
for k in (2, 3, 4, 5):
    add("collinear1e-9_polyharmonic%d" % k, "polyharmonic", "polyharmonic%d" % k,
        collinear_set(24, 1e-9), None, "refuse", dataset="collinear1e-9")
# single precision: a small lattice with a wide Gaussian is singular in f32 but not in f64
add("f32_scattered_gauss_lattice5", "scattered", "gaussian", lattice_set(5, "f32"), to_dtype(0.5, "f32"),
    "refuse", dtype="f32", note="kappa far beyond 1/eps_f32 = 8.4e6", dataset="lattice5_f32")
add("f32_rbf_adv_gauss_lattice5", "rbf_adv", "gaussian", lattice_set(5, "f32"), to_dtype(0.5, "f32"),
    "refuse", dtype="f32", dataset="lattice5_f32")

# ---- accepted: the surface is right to Lambda * kappa * eps ------------------------------------
H20, H30, H40 = hs(20), hs(30), hs(40)
for e in (0.25, 0.35, 0.5):
    add("h20_scattered_gauss_eps%g" % e, "scattered", "gaussian", H20, e, "accept", dataset="h20")
for e in (0.3, 1.0, 3.0):
    add("h30_scattered_mq_eps%g" % e, "scattered", "multiquadric", H30, e, "accept", dataset="h30")
for e in (0.5, 1.5):
    add("h30_scattered_imq_eps%g" % e, "scattered", "inverse_multiquadric", H30, e, "accept", dataset="h30")
add("h30_scattered_tps", "scattered", "thin_plate_spline", H30, None, "accept", dataset="h30")
add("h30_scattered_mq_eps1_nugget1e-6", "scattered", "multiquadric", H30, 1.0, "accept", ridge=1e-6,
    dataset="h30")
for e, r in ((1.0, 1e-8), (1.0, 1e-5), (0.8, 1e-10)):
    add("lattice7_scattered_gauss_eps%g_nugget%g" % (e, r), "scattered", "gaussian", LAT, e, "accept",
        ridge=r, note="the nugget the refusal advises", dataset="lattice7")
for e in (0.4, 0.6, 0.75):
    add("lattice7_scattered_gauss_eps%g" % e, "scattered", "gaussian", LAT, e, "accept", dataset="lattice7")
for e in (3.0, 6.0, 10.0):
    add("def14_scattered_gauss_eps%g" % e, "scattered", "gaussian", DEF, e, "accept", dataset="def14")
for kern, e in (("gaussian", 0.4), ("multiquadric", 0.5), ("inverse_multiquadric", 0.8),
                ("linear", 1.0), ("cubic", 1.0), ("quintic", 1.0), ("thin_plate_spline", 1.0)):
    add("h30_rbf_adv_%s" % kern, "rbf_adv", kern, H30, e, "accept", dataset="h30")
add("h30_rbf_adv_gauss_eps0.4_ridge1e-6", "rbf_adv", "gaussian", H30, 0.4, "accept", ridge=1e-6,
    dataset="h30")
add("h40_tps_adv", "tps_adv", "thin_plate_spline", H40, 1.0, "accept", dataset="h40")
add("h40_tps_adv_s1e-3", "tps_adv", "thin_plate_spline", H40, 1.0, "accept", ridge=1e-3, dataset="h40")
add("collinear1e-5_tps_adv", "tps_adv", "thin_plate_spline", collinear_set(24, 1e-5), 1.0, "accept",
    note="nearly collinear, still resolvable", dataset="collinear1e-5")
for k in (1, 2, 3, 4, 5):
    add("h30_polyharmonic%d" % k, "polyharmonic", "polyharmonic%d" % k, H30, None, "accept", dataset="h30")
add("h30_polyharmonic3_s1e-3", "polyharmonic", "polyharmonic3", H30, None, "accept", ridge=1e-3, dataset="h30")
add("collinear1e-3_polyharmonic3", "polyharmonic", "polyharmonic3", collinear_set(24, 1e-3), None,
    "accept", dataset="collinear1e-3")
add("collinear1e-2_polyharmonic4", "polyharmonic", "polyharmonic4", collinear_set(24, 1e-2), None,
    "accept", dataset="collinear1e-2")
add("h30_enhanced_matern52_eps1", "enhanced", "matern52", H30, 1.0, "accept", dataset="h30")
add("h30_enhanced_matern32_eps2_poly", "enhanced", "matern32", H30, 2.0, "accept", degree=1, dataset="h30")
add("h30_enhanced_gauss_eps0.4_poly", "enhanced", "gaussian", H30, 0.4, "accept", degree=1, dataset="h30")
add("h30_enhanced_multiscale_gauss", "enhanced_multi", "gaussian", H30, 0.3, "accept",
    eps_list=[0.3, 0.9], degree=-1, dataset="h30")
add("h30_enhanced_multiscale_mq_poly", "enhanced_multi", "multiquadric", H30, 0.3, "accept",
    eps_list=[0.3, 0.9], degree=1, dataset="h30")
add("h30_enhanced_polyharmonic3_poly", "enhanced", "polyharmonic3", H30, 1.0, "accept", degree=1,
    dataset="h30")
for e in (0.5, 0.75):
    add("f32_h20_scattered_gauss_eps%g" % e, "scattered", "gaussian", hs(20, 0, "f32"), to_dtype(e, "f32"),
        "accept", dtype="f32", dataset="h20_f32")
add("f32_h20_scattered_mq", "scattered", "multiquadric", hs(20, 0, "f32"), to_dtype(0.5, "f32"), "accept",
    dtype="f32", dataset="h20_f32")
add("f32_h20_rbf_adv_gauss", "rbf_adv", "gaussian", hs(20, 0, "f32"), to_dtype(0.5, "f32"), "accept",
    dtype="f32", dataset="h20_f32")


def main():
    mp.dps = DPS
    rows = []
    summary = {"refuse": [], "accept": []}
    problems = []
    for spec in CASES:
        xs, ys = spec["points"], spec["values"]
        spec = dict(spec)
        spec["values"] = ys
        eps_t = EPS[spec["dtype"]]
        row = {
            "name": spec["name"], "api": spec["api"], "kernel": spec["kernel"],
            "epsilon": None if spec["eps"] is None else r17(spec["eps"]),
            "eps_list": [r17(e) for e in spec["eps_list"]] if spec["eps"] is not None else [],
            "ridge": r17(spec["ridge"]), "degree": spec["degree"], "dtype": spec["dtype"],
            "expect": spec["expect"], "note": spec["note"], "dataset": spec["dataset"],
            "alpha": r17(spec["alpha"]),
        }
        if spec["api"] in ("gpu", "ooc"):
            kappa = gpu_or_ooc_kappa(spec, xs)
            fq, lam, queries = [], [], []
        else:
            if spec["eps"] is None:
                # automatic epsilon of ScatteredRbf (mean nearest-neighbour distance): the
                # generator needs the value Rust uses, taken from the base generator's helper
                e_auto = base.auto_epsilon_nn(xs)
                spec["eps_list"] = [e_auto]
                row["epsilon_used"] = r17(e_auto)
            else:
                row["epsilon_used"] = r17(spec["eps"])
            queries = make_queries(xs, spec["dtype"]) if spec["expect"] == "accept" else []
            kappa, fq, lam = build_system(spec, xs, queries)
        kap = float(kappa)
        if spec["expect"] == "refuse" and not kap > 1.0 / eps_t:
            problems.append("%s: kappa1 %.3e is not beyond 1/eps" % (spec["name"], kap))
        if spec["expect"] == "accept" and not kap <= 0.9 / eps_t:
            problems.append("%s: kappa1 %.3e is not safely below 1/eps" % (spec["name"], kap))
        row["kappa1"] = r17(kap)
        row["points"] = [[r17(c) for c in p] for p in xs]
        row["values"] = [r17(v) for v in ys]
        row["queries"] = [[r17(c) for c in q] for q in queries]
        row["f_exact"] = [base.fmt(v) for v in fq]
        row["lambda"] = [base.fmt(v) for v in lam]
        rows.append(row)
        summary[spec["expect"]].append(kap)
        print("%-52s %-8s kappa1 %.3e (%s)" % (spec["name"], spec["api"], kap, spec["expect"]), flush=True)
    if problems:
        print("\n".join(problems))
        sys.exit("cases with the wrong conditioning (nothing written)")
    root = os.path.dirname(os.path.dirname(HERE))
    path = os.path.join(root, "scirs2-interpolate", "tests", "data", "rbf_conditioning_reference.json")
    with open(path, "w") as handle:
        json.dump({"generator": "gen_interpolate_rbf_conditioning.py", "dps": DPS, "cases": rows},
                  handle, indent=0)
    acc, ref = summary["accept"], summary["refuse"]
    print("wrote %s: %d cases (%d refuse, kappa1 %.1e .. %.1e; %d accept, kappa1 %.1e .. %.1e)"
          % (os.path.basename(path), len(rows), len(ref), min(ref), max(ref), len(acc), min(acc), max(acc)))


if __name__ == "__main__":
    main()
