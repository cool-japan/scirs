#!/usr/bin/env python3
"""Reference values for N-D interpolation on a rectilinear grid
(`scirs2_interpolate::interpnd::RegularGridInterpolator`, `make_interp_nd`).

SciPy 1.17.0 / NumPy 2.4.2:
``scipy.interpolate.RegularGridInterpolator(points, values, method=..., bounds_error=...,
fill_value=...)`` for ``linear``, ``nearest``, ``slinear``, ``cubic``, ``quintic``, ``pchip``.

Definitions taken from ``scipy/interpolate/_rgi.py``:

* ``linear``  - multilinear in the cell found by ``find_indices`` (``[g_i, g_{i+1})``, the last
  cell closed, clipped to the edge cells outside the grid, so ``fill_value=None`` continues the
  edge cell's affine function);
* ``nearest`` - per axis the cell index ``i`` and ``y = (x - g_i) / (g_{i+1} - g_i)``; index
  ``i`` if ``y <= 0.5`` else ``i + 1`` (a tie goes to the lower node);
* ``slinear`` / ``cubic`` / ``quintic`` - the tensor-product interpolating B-spline of degree
  1 / 3 / 5 (not-a-knot knots) built with ``make_interp_spline`` along every axis.  SciPy 1.17
  assembles it with ``NdBSpline`` and a sparse *iterative* solve (``gcrotmk``, ``atol=1e-6``),
  which only reproduces the interpolant to about 1e-4 (measured below, ``solver_deviation``);
  the references here use the exact direct solve ``solver=scipy.sparse.linalg.spsolve`` and
  this script asserts that it equals the ``*_legacy`` recursive ``make_interp_spline``
  evaluation (the textbook definition) to 1e-11 relative;
* ``pchip`` - ``PchipInterpolator`` applied along the last axis first, then folded axis by axis
  towards the first axis (this order matters, PCHIP is not linear in the data);
  ``fill_value=None`` continues the end cubics.

Per case: points / values, the query points (grid nodes, cell centres, cell faces and edges,
the domain boundary, exact ties of ``nearest``, ``nearest`` +- 1 ulp, outside points), for every
method the SciPy result with ``bounds_error=False, fill_value=None`` (``extrap``) and, for the
queries outside the grid, with the query clipped to the grid box (``clamp``, the reference of
the Rust ``ExtrapolateMode::Nearest``).  The modes ``fill_value=nan`` and ``fill_value=number``
and ``bounds_error=True`` follow from ``extrap`` by a rule that this script asserts against
SciPy itself (inside: identical; outside: the fill value / an exception).

Deterministic: closed-form values, Halton points, no random numbers.  Inputs are the ``repr`` of
doubles (strings); results are 17 significant digits (strings).

Writes ``scirs2-interpolate/tests/data/regular_grid_reference.json`` (read by
``scirs2-interpolate/tests/regular_grid_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_regular_grid.py
"""

import itertools
import json
import os

import mpmath as mp
import numpy as np
import scipy
import scipy.sparse.linalg as ssl
from scipy.interpolate import BSpline, CubicSpline, griddata, make_interp_spline
from scipy.interpolate import RegularGridInterpolator as RGI

PRIMES = [2, 3, 5, 7, 11, 13]


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def geometric_axis(lo, hi, n, ratio):
    if ratio == 1.0:
        g = np.linspace(lo, hi, n)
    else:
        g = np.array([lo + (hi - lo) * (ratio ** i - 1.0) / (ratio ** (n - 1) - 1.0) for i in range(n)])
    assert np.all(np.diff(g) > 0)
    return g


def func(coords):
    """Smooth closed-form test function of the coordinate arrays (broadcasting)."""
    d = len(coords)
    s = 1.0
    prod = 0.5
    for a, x in enumerate(coords):
        s = s + (0.3 + 0.1 * a) * np.sin(1.3 * x + 0.2 * a)
        prod = prod * np.cos(0.7 * x + 0.1 * (a + 1))
    return s + prod


def grid_values(points):
    mesh = np.meshgrid(*points, indexing="ij")
    return func(mesh)


METHODS = ["linear", "nearest", "slinear", "cubic", "quintic", "pchip"]
MIN_POINTS = {"linear": 1, "nearest": 1, "slinear": 2, "cubic": 4, "quintic": 6, "pchip": 4}


def make_scipy(points, values, method, **kw):
    if method in ("slinear", "cubic", "quintic"):
        return RGI(points, values, method=method, solver=ssl.spsolve, **kw)
    return RGI(points, values, method=method, **kw)


def queries_for(points, count):
    """Nodes, cell centres, faces, edges, boundary, ties, ulp neighbours."""
    d = len(points)
    n = [len(p) for p in points]
    q = []

    def node(a, i):
        return float(points[a][i])

    def cell_point(a, i, f):
        g = points[a]
        return float(g[i] + (g[i + 1] - g[i]) * f)

    def pick(a, idx, kind):
        c = int(halton(idx + 1, PRIMES[a]) * (n[a] - 1)) if n[a] > 1 else 0
        c = min(c, n[a] - 2) if n[a] > 1 else 0
        if n[a] == 1:
            return node(a, 0)
        if kind == "node":
            return node(a, c + (idx + a) % 2)
        if kind == "mid":
            return cell_point(a, c, 0.5)
        if kind == "frac":
            return cell_point(a, c, 0.15 + 0.7 * halton(idx + 3, PRIMES[(a + 1) % 6]))
        if kind == "below":
            return float(np.nextafter(cell_point(a, c, 0.5), -np.inf))
        if kind == "above":
            return float(np.nextafter(cell_point(a, c, 0.5), np.inf))
        if kind == "quarter":
            return cell_point(a, c, 0.25)
        if kind == "lo":
            return node(a, 0)
        if kind == "hi":
            return node(a, n[a] - 1)
        raise ValueError(kind)

    kinds = ["node", "mid", "frac", "below", "above", "quarter", "lo", "hi"]
    # all corners of the box
    for corner in itertools.product(*[(0, n[a] - 1) for a in range(d)]):
        q.append([node(a, corner[a]) for a in range(d)])
    # systematic mixture of kinds
    for idx in range(count):
        row = []
        for a in range(d):
            kind = kinds[(idx * 5 + a * 3 + idx // 7) % len(kinds)]
            row.append(pick(a, idx, kind))
        q.append(row)
    # all axes at cell centres, first / last cell and a middle one
    for cells in ([0] * d, [max(n[a] - 2, 0) for a in range(d)], [(n[a] - 1) // 2 for a in range(d)]):
        q.append([cell_point(a, cells[a], 0.5) if n[a] > 1 else node(a, 0) for a in range(d)])
    # all nodes for tiny grids, a stride through the nodes for big ones
    total = int(np.prod(n))
    stride = max(1, total // 40)
    for flat, idxs in enumerate(itertools.product(*[range(m) for m in n])):
        if flat % stride == 0:
            q.append([node(a, idxs[a]) for a in range(d)])
    # one face / edge at a time: fix an axis at a node, the others fractional
    for a in range(d):
        for i in (0, n[a] // 2, n[a] - 1):
            row = [pick(b, a * 5 + i + 1, "frac") for b in range(d)]
            row[a] = node(a, i)
            q.append(row)
    # dedupe, keep order
    seen = set()
    out = []
    for row in q:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return np.array(out)


def outside_queries(points):
    d = len(points)
    n = [len(p) for p in points]
    rows = []
    interior = [float(0.5 * (p[0] + p[-1])) if len(p) > 1 else float(p[0]) for p in points]
    for a in range(d):
        g = points[a]
        h0 = g[1] - g[0] if n[a] > 1 else 1.0
        h1 = g[-1] - g[-2] if n[a] > 1 else 1.0
        for pos in (g[0] - 0.5 * h0, g[0] - 2.25 * h0, g[-1] + 0.3 * h1, g[-1] + 1.7 * h1):
            row = list(interior)
            row[a] = float(pos)
            rows.append(row)
            row2 = [float(points[b][0] + 0.37 * (points[b][-1] - points[b][0])) for b in range(d)]
            row2[a] = float(pos)
            rows.append(row2)
    # every axis outside at once (alternating sides), and a mixed in / out pair
    row = []
    for a in range(d):
        g = points[a]
        h = (g[-1] - g[0]) / max(n[a] - 1, 1)
        row.append(float(g[0] - 0.4 * h) if a % 2 == 0 else float(g[-1] + 0.6 * h))
    rows.append(row)
    return np.array(rows)


def amplification(points, k, xi):
    """First-order rounding amplification of the tensor-product spline interpolant at each
    query: the 1-norm of the weights lambda with  value(q) = sum_i lambda_i * data_i  (inside
    the grid about 1-3, in the extrapolation of a quintic spline in 4-D it reaches 1e5).  Per
    axis  lambda_a = A_a^{-T} b_a(q_a)  (A_a: collocation matrix, b_a: basis values with the
    polynomial continuation outside the knots); the 1-norm of a Kronecker product is the product
    of the 1-norms."""
    lam = np.ones(len(xi))
    for a, g in enumerate(points):
        t = make_interp_spline(g, np.zeros(len(g)), k=k).t
        coll = BSpline.design_matrix(g, t, k).toarray()
        basis = BSpline.design_matrix(xi[:, a], t, k, extrapolate=True).toarray()
        weights = np.linalg.solve(coll.T, basis.T)
        lam = lam * np.abs(weights).sum(axis=0)
    return lam


def clip_to_box(points, xi):
    out = xi.copy()
    for a, g in enumerate(points):
        out[:, a] = np.clip(out[:, a], g[0], g[-1])
    return out


def oob_mask(points, xi):
    m = np.zeros(len(xi), dtype=bool)
    for a, g in enumerate(points):
        m |= xi[:, a] < g[0]
        m |= xi[:, a] > g[-1]
    return m


def build_case(name, points, methods, count, descending=()):
    """`points` ascending; for axes in `descending` the data given to SciPy are reversed."""
    values = grid_values(points)
    xi_in = queries_for(points, count)
    xi_out = outside_queries(points)
    xi = np.vstack([xi_in, xi_out])
    oob = oob_mask(points, xi)
    clamped = clip_to_box(points, xi)

    sp_points = [p[::-1].copy() if a in descending else p for a, p in enumerate(points)]
    sp_values = values
    for a in descending:
        sp_values = np.flip(sp_values, axis=a)
    sp_values = np.ascontiguousarray(sp_values)

    results = {}
    amp = {}
    solver_dev = {}
    for m in methods:
        extrap = make_scipy(sp_points, sp_values, m, bounds_error=False, fill_value=None)(xi)
        clamp = make_scipy(sp_points, sp_values, m, bounds_error=False, fill_value=None)(clamped[oob])
        # the modes of SciPy that the Rust enum maps onto `extrap`
        r_nan = make_scipy(sp_points, sp_values, m, bounds_error=False, fill_value=np.nan)(xi)
        r_num = make_scipy(sp_points, sp_values, m, bounds_error=False, fill_value=5.5)(xi)
        assert np.array_equal(r_nan[~oob], extrap[~oob], equal_nan=True), (name, m)
        assert np.all(np.isnan(r_nan[oob])), (name, m)
        assert np.array_equal(r_num[~oob], extrap[~oob], equal_nan=True), (name, m)
        assert np.all(r_num[oob] == 5.5), (name, m)
        if oob.any():
            try:
                make_scipy(sp_points, sp_values, m, bounds_error=True)(xi)
            except ValueError:
                pass
            else:
                raise AssertionError("bounds_error=True did not raise: %s %s" % (name, m))
        make_scipy(sp_points, sp_values, m, bounds_error=True)(xi[~oob])  # must not raise
        if m in ("slinear", "cubic", "quintic"):
            leg = RGI(sp_points, sp_values, method=m + "_legacy", bounds_error=False, fill_value=None)(xi)
            scale = max(1.0, float(np.max(np.abs(sp_values))))
            assert np.max(np.abs(leg - extrap) / np.maximum(scale, np.abs(extrap))) < 1e-11, (name, m)
            dflt = RGI(sp_points, sp_values, method=m, bounds_error=False, fill_value=None)(xi)
            solver_dev[m] = float(np.max(np.abs(dflt - extrap)))
        results[m] = {"extrap": [fm(v) for v in extrap], "clamp": [fm(v) for v in clamp]}
        if m in ("slinear", "cubic", "quintic"):
            k = {"slinear": 1, "cubic": 3, "quintic": 5}[m]
            amp[m] = ["%.4g" % v for v in amplification(points, k, xi)]
            # the clamped queries are evaluated inside the box: their amplification is bounded by
            # that of the clipped points
            results[m]["clamp_amplification"] = ["%.4g" % v for v in amplification(points, k, clamped[oob])]
    return {
        "name": name,
        "points": [[rp(v) for v in p] for p in points],
        "descending_axes": list(descending),
        "shape": [len(p) for p in points],
        "values": [rp(v) for v in values.ravel()],
        "queries": [[rp(v) for v in row] for row in xi],
        "n_inside": int(len(xi_in)),
        "results": results,
        "amplification": amp,
    }, solver_dev


def nan_value_case():
    """Linear / nearest keep NaN data (SciPy propagates it through the weights)."""
    x = geometric_axis(-1.0, 3.0, 6, 1.2)
    y = geometric_axis(0.0, 2.0, 5, 1.15)
    values = grid_values([x, y])
    values[2, 1] = np.nan
    values[4, 3] = np.nan
    xi = np.vstack([queries_for([x, y], 60), outside_queries([x, y])])
    res = {}
    for m in ("linear", "nearest"):
        r = make_scipy([x, y], values, m, bounds_error=False, fill_value=None)(xi)
        res[m] = {"extrap_or_nan": [fm(v) for v in r]}
    # the spline methods and PCHIP raise
    for m in ("slinear", "cubic", "quintic", "pchip"):
        try:
            RGI([x, y], values, method=m, bounds_error=False, fill_value=None)(xi)  # default solver
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for NaN data with " + m)
    return {
        "name": "nan_values_2d",
        "points": [[rp(v) for v in x], [rp(v) for v in y]],
        "shape": [len(x), len(y)],
        "values": [rp(v) for v in values.ravel()],
        "queries": [[rp(v) for v in row] for row in xi],
        "results": res,
    }


def short_axis_cases():
    """Axes of length 1 (linear / nearest accept them) and the 2-point axis (slinear)."""
    out = []
    y = geometric_axis(-0.5, 2.5, 5, 1.2)
    z = geometric_axis(1.0, 2.0, 4, 1.1)
    for name, points in (
        ("len1_first_axis", [np.array([2.0]), y]),
        ("len1_last_axis", [y, np.array([2.0])]),
        ("len1_middle_axis", [y, np.array([-3.0]), z]),
        ("len2_axes", [np.array([0.0, 1.5]), np.array([-1.0, 2.0]), z]),
    ):
        methods = ["linear", "nearest"] if any(len(p) == 1 for p in points) else ["linear", "nearest", "slinear"]
        case, _ = build_case(name, points, methods, 20)
        out.append(case)
    return out


def error_rows():
    """Situations in which SciPy raises ValueError (checked here, replicated in the Rust test)."""
    x = geometric_axis(0.0, 3.0, 7, 1.2)
    y = geometric_axis(0.0, 2.0, 7, 1.1)
    v = grid_values([x, y])
    rows = []

    def expect_raise(name, fn):
        try:
            fn()
        except ValueError as e:
            rows.append({"name": name, "scipy_message": str(e)})
        else:
            raise AssertionError("SciPy did not raise for " + name)

    expect_raise("bounds_error_below", lambda: RGI((x, y), v)([[-0.1, 1.0]]))
    expect_raise("bounds_error_above", lambda: RGI((x, y), v)([[1.0, 2.1]]))
    expect_raise("bounds_error_nan_query", lambda: RGI((x, y), v)([[np.nan, 1.0]]))
    expect_raise("bounds_error_inf_query", lambda: RGI((x, y), v)([[np.inf, 1.0]]))
    expect_raise("wrong_query_dimension", lambda: RGI((x, y), v)([[1.0, 1.0, 1.0]]))
    expect_raise("unsorted_axis", lambda: RGI((np.array([0.0, 2.0, 1.0, 3.0]), y), v[:4]))
    expect_raise("duplicate_axis", lambda: RGI((np.array([0.0, 1.0, 1.0, 3.0]), y), v[:4]))
    expect_raise("nan_axis", lambda: RGI((np.array([0.0, np.nan, 2.0, 3.0]), y), v[:4]))
    expect_raise("values_shape_mismatch", lambda: RGI((x, y), v[:6]))
    expect_raise("more_axes_than_values_dims", lambda: RGI((x, y, y), v))
    expect_raise("slinear_one_point", lambda: RGI((x[:1], y), v[:1], method="slinear"))
    expect_raise("cubic_three_points", lambda: RGI((x[:3], y), v[:3], method="cubic"))
    expect_raise("quintic_five_points", lambda: RGI((x[:5], y), v[:5], method="quintic"))
    expect_raise("pchip_three_points", lambda: RGI((x[:3], y), v[:3], method="pchip"))
    vn = v.copy()
    vn[2, 2] = np.nan
    expect_raise("nan_values_cubic", lambda: RGI((x, y), vn, method="cubic"))
    expect_raise("nan_values_slinear", lambda: RGI((x, y), vn, method="slinear"))
    expect_raise("nan_values_pchip", lambda: RGI((x, y), vn, method="pchip")([[1.0, 1.0]]))
    return rows


def misc_rows():
    """NaN query handling and the empty query (SciPy results recorded).

    A NaN in a query gives NaN for every method.  One SciPy quirk is recorded and *not*
    replicated: with ``method='pchip'`` and ``ndim >= 2`` a NaN in the LAST coordinate makes
    SciPy raise ``ValueError`` (the NaN of the first pass reaches ``PchipInterpolator`` as data)
    instead of returning NaN; the Rust type returns NaN there like for every other method.
    """
    x = geometric_axis(0.0, 3.0, 7, 1.2)
    y = geometric_axis(0.0, 2.0, 7, 1.1)
    v = grid_values([x, y])
    out = {"nan_query": {}, "empty_query_shape": None, "scipy_pchip_raises_for_nan_in_last_coordinate": False}
    safe = np.array([[np.nan, 1.0], [0.5, 0.5]])
    for m in METHODS:
        for fv in (None, np.nan, 5.5):
            r = make_scipy((x, y), v, m, bounds_error=False, fill_value=fv)(safe)
            assert np.isnan(r[0]) and np.isfinite(r[1])
            if m != "pchip":
                r = make_scipy((x, y), v, m, bounds_error=False, fill_value=fv)(
                    np.array([[1.0, np.nan], [np.nan, np.nan], [0.5, 0.5]])
                )
                assert np.all(np.isnan(r[:2])) and np.isfinite(r[2])
        out["nan_query"][m] = True
    try:
        make_scipy((x, y), v, "pchip", bounds_error=False, fill_value=None)(np.array([[1.0, np.nan]]))
    except ValueError:
        out["scipy_pchip_raises_for_nan_in_last_coordinate"] = True
    out["empty_query_shape"] = list(RGI((x, y), v)(np.zeros((0, 2))).shape)
    return out


# ---------------------------------------------------------------------------
# interp2d.rs (Interp2d, kinds linear / cubic / quintic) and grid.rs
# ---------------------------------------------------------------------------


def natural_quintic_operator(x):
    """Dense mpmath solution of the documented natural quintic spline.

    Per segment i the polynomial sum_j a_{6i+j} t^j with t = x - x_i.  Conditions:
    S_i(x_i) = y_i, S_i(x_{i+1}) = y_{i+1}; derivatives 1..4 continuous at the interior knots;
    S''' = S'''' = 0 at both ends (6(n-1) conditions for 6(n-1) unknowns).  Returns
    ``coeffs(y)`` (the coefficient vector) and ``evaluate(coeffs, q)``."""
    n = len(x)
    xs = [mp.mpf(float(v)) for v in x]
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    m = 6 * (n - 1)
    A = mp.zeros(m, m)
    row = 0
    rhs_of = []  # which data entry the row's right-hand side is (None: zero)

    def d(order, t):
        out = []
        for j in range(6):
            if j < order:
                out.append(mp.mpf(0))
            else:
                c = mp.mpf(1)
                for q in range(order):
                    c *= (j - q)
                out.append(c * t ** (j - order))
        return out

    for i in range(n - 1):
        for j, v in enumerate(d(0, mp.mpf(0))):
            A[row, 6 * i + j] = v
        rhs_of.append(i)
        row += 1
        for j, v in enumerate(d(0, h[i])):
            A[row, 6 * i + j] = v
        rhs_of.append(i + 1)
        row += 1
    for i in range(1, n - 1):
        for order in range(1, 5):
            for j, v in enumerate(d(order, h[i - 1])):
                A[row, 6 * (i - 1) + j] = v
            for j, v in enumerate(d(order, mp.mpf(0))):
                A[row, 6 * i + j] -= v
            rhs_of.append(None)
            row += 1
    for order in (3, 4):
        for j, v in enumerate(d(order, mp.mpf(0))):
            A[row, j] = v
        rhs_of.append(None)
        row += 1
    for order in (3, 4):
        for j, v in enumerate(d(order, h[n - 2])):
            A[row, 6 * (n - 2) + j] = v
        rhs_of.append(None)
        row += 1
    assert row == m
    Ainv = A ** -1

    def coeffs(y):
        yy = [mp.mpf(float(v)) if not isinstance(v, mp.mpf) else v for v in y]
        b = mp.zeros(m, 1)
        for r, idx in enumerate(rhs_of):
            if idx is not None:
                b[r] = yy[idx]
        return Ainv * b

    def evaluate(c, q):
        q = mp.mpf(float(q))
        i = 0
        while i < n - 2 and xs[i + 1] <= q:
            i += 1
        t = q - xs[i]
        return sum(c[6 * i + j] * t ** j for j in range(6))

    return coeffs, evaluate


def interp2d_cases():
    out = []
    mp.mp.dps = 40
    x = geometric_axis(-1.0, 2.0, 7, 1.2)
    y = geometric_axis(0.5, 3.0, 6, 1.3)
    z = func([y[:, None], x[None, :]])  # z[i, j] = f(y[i], x[j])
    qx, qy = [], []

    def add(a, b):
        qx.append(float(a))
        qy.append(float(b))

    for i in (0, 2, 5):
        for j in (0, 3, 6):
            add(x[j], y[i])
    for i in range(5):
        for j in range(6):
            if (i + j) % 2 == 0:
                add(0.5 * (x[j] + x[j + 1]), 0.5 * (y[i] + y[i + 1]))
    for k in range(18):
        add(x[0] + (x[-1] - x[0]) * halton(k + 1, 2), y[0] + (y[-1] - y[0]) * halton(k + 1, 3))
    add(x[0], 0.5 * (y[1] + y[2]))
    add(x[-1], 0.37 * (y[3] + y[4]))
    add(0.5 * (x[2] + x[3]), y[0])
    add(0.5 * (x[2] + x[3]), y[-1])
    # outside: left / right / below / above / corners
    add(x[0] - 0.7, 1.3)
    add(x[-1] + 0.4, 1.3)
    add(0.3, y[0] - 0.9)
    add(0.3, y[-1] + 1.1)
    add(x[0] - 1.0, y[0] - 1.0)
    add(x[-1] + 2.0, y[-1] + 0.5)
    add(x[0] - 0.2, y[-1] + 0.2)
    qx, qy = np.array(qx), np.array(qy)
    cx = np.clip(qx, x[0], x[-1])
    cy = np.clip(qy, y[0], y[-1])
    in_box = (qx >= x[0]) & (qx <= x[-1]) & (qy >= y[0]) & (qy <= y[-1])

    res = {}
    # linear: SciPy RegularGridInterpolator at the clamped query
    rgi = RGI((y, x), z, method="linear", bounds_error=False, fill_value=None)
    res["linear"] = [fm(v) for v in rgi(np.column_stack([cy, cx]))]
    # cubic: natural CubicSpline along x for every row, then natural CubicSpline along y
    cub = []
    row_splines = [CubicSpline(x, z[i, :], bc_type="natural") for i in range(len(y))]
    for qa, qb in zip(cx, cy):
        col = np.array([sp(qa) for sp in row_splines])
        cub.append(float(CubicSpline(y, col, bc_type="natural")(qb)))
    res["cubic"] = [fm(v) for v in cub]
    # quintic: the dense mpmath natural quintic, along x for every row and then along y
    cx_coeffs, cx_eval = natural_quintic_operator(x)
    cy_coeffs, cy_eval = natural_quintic_operator(y)
    row_c = [cx_coeffs(z[i, :]) for i in range(len(y))]
    quint = []
    for qa, qb in zip(cx, cy):
        col = [cx_eval(row_c[i], qa) for i in range(len(y))]
        quint.append(cy_eval(cy_coeffs(col), qb))
    res["quintic"] = [mp.nstr(v, 17) for v in quint]
    out.append({
        "name": "interp2d_7x6",
        "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "z": [rp(v) for v in z.ravel()],
        "qx": [rp(v) for v in qx], "qy": [rp(v) for v in qy],
        "in_box": [bool(b) for b in in_box],
        "results": res,
    })
    return out


def grid_section():
    out = {}
    # create_regular_grid == numpy.linspace (bit for bit), several ranges / sizes
    lin = []
    for lo, hi, n in ((0.0, 1.0, 10), (-1.0, 1.0, 7), (0.1, 0.7, 13), (1e-3, 2.0e3, 9), (-3.3, -1.1, 4), (0.0, 1.0, 2), (0.0, 0.3, 101)):
        lin.append({"lo": rp(lo), "hi": rp(hi), "n": n, "coords": [rp(v) for v in np.linspace(lo, hi, n)]})
    out["linspace"] = lin
    # create_meshgrid == stacked np.meshgrid(indexing="ij"), C order
    mesh = []
    for axes in ([[0.0, 1.5, 4.0], [-1.0, 2.0]], [[0.5, 1.0], [2.0, 3.0, 5.0], [-1.0, 0.0, 1.0, 7.0]], [[3.0, 4.0, 9.0]]):
        arrs = [np.array(a) for a in axes]
        g = np.meshgrid(*arrs, indexing="ij")
        pts = np.column_stack([v.ravel() for v in g])
        mesh.append({"axes": [[rp(v) for v in a] for a in arrs], "points": [[rp(v) for v in row] for row in pts]})
    out["meshgrid"] = mesh
    # calculate_grid_spacing: (c[-1] - c[0]) / (n - 1), exact in mpmath
    mp.mp.dps = 40
    spacing = []
    for axes in ([[0.0, 1.0, 2.5, 3.0], [-1.0, 0.5, 1.7]], [np.linspace(0, 1, 11).tolist()]):
        row = []
        for a in axes:
            row.append(mp.nstr((mp.mpf(a[-1]) - mp.mpf(a[0])) / (len(a) - 1), 17))
        spacing.append({"axes": [[rp(v) for v in a] for a in axes], "spacing": row})
    out["spacing"] = spacing

    # grid -> points / grid -> grid against RegularGridInterpolator(bounds_error=False, fill_value)
    fill = 7.5
    cases = []
    for name, pts in (
        ("grid_2d_6x7", [geometric_axis(-1.0, 2.0, 6, 1.2), geometric_axis(0.5, 3.0, 7, 1.15)]),
        ("grid_3d_5x4x6", [geometric_axis(-1.0, 1.0, 5, 1.2), geometric_axis(0.0, 1.5, 4, 1.1), geometric_axis(2.0, 4.0, 6, 1.3)]),
    ):
        vals = grid_values(pts)
        xi = np.vstack([queries_for(pts, 12), outside_queries(pts)])
        entry = {
            "name": name,
            "points": [[rp(v) for v in p] for p in pts],
            "shape": [len(p) for p in pts],
            "values": [rp(v) for v in vals.ravel()],
            "queries": [[rp(v) for v in row] for row in xi],
            "fill": rp(fill),
            "to_points": {},
            "to_grid": {},
        }
        dst = []
        for p in pts:
            h = p[1] - p[0]
            dst.append(np.array(sorted(set([
                float(p[0] - 0.5 * h), float(p[0]), float(0.5 * (p[0] + p[1])), float(p[len(p) // 2]),
                float(p[-2] + 0.3 * (p[-1] - p[-2])), float(p[-1]), float(p[-1] + 0.5 * h)]))))
        entry["dst"] = [[rp(v) for v in a] for a in dst]
        mesh_pts = np.column_stack([m.ravel() for m in np.meshgrid(*dst, indexing="ij")])
        for m in ("nearest", "linear", "cubic"):
            r = make_scipy(pts, vals, m, bounds_error=False, fill_value=fill)
            entry["to_points"][m] = [fm(v) for v in r(xi)]
            entry["to_grid"][m] = [fm(v) for v in r(mesh_pts)]
        cases.append(entry)
    out["grid_to_points"] = cases

    # scattered -> grid against scipy.interpolate.griddata
    sc = []
    for name, d, npts, shape, bounds in (
        ("scattered_2d", 2, 60, [7, 6], [(0.1, 0.9), (0.05, 0.95)]),
        ("scattered_3d", 3, 80, [4, 4, 3], [(0.2, 0.8), (0.2, 0.8), (0.2, 0.8)]),
    ):
        primes = [2, 3, 5]
        P = np.array([[halton(i + 1, primes[a]) for a in range(d)] for i in range(npts)])
        v = func([P[:, a] for a in range(d)])
        coords = [np.linspace(lo, hi, n) for (lo, hi), n in zip(bounds, shape)]
        mesh_pts = np.column_stack([m.ravel() for m in np.meshgrid(*coords, indexing="ij")])
        entry = {
            "name": name, "points": [[rp(c) for c in row] for row in P], "values": [rp(c) for c in v],
            "shape": shape, "bounds": [[rp(lo), rp(hi)] for lo, hi in bounds], "fill": rp(-9.5), "results": {},
        }
        for m in ("nearest", "linear", "cubic"):
            if m == "cubic" and d != 2:
                continue
            r = griddata(P, v, mesh_pts, method=m, fill_value=-9.5)
            entry["results"][m] = [fm(c) for c in r]
        sc.append(entry)
    out["scattered_to_grid"] = sc
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "regular_grid_reference.json")

    cases = []
    solver_dev = {}

    g1 = [geometric_axis(-1.5, 2.5, 9, 1.25)]
    g2 = [geometric_axis(-1.0, 2.0, 7, 1.2), geometric_axis(0.5, 3.0, 6, 1.3)]
    g3 = [geometric_axis(-1.0, 1.5, 6, 1.15), geometric_axis(0.0, 2.5, 7, 1.25), geometric_axis(-2.0, 0.5, 6, 1.1)]
    g4 = [
        geometric_axis(-1.0, 1.0, 6, 1.2),
        geometric_axis(0.0, 1.5, 6, 1.1),
        geometric_axis(-0.5, 2.0, 7, 1.15),
        geometric_axis(1.0, 2.5, 6, 1.3),
    ]
    for name, pts, cnt in (("grid_1d", g1, 30), ("grid_2d", g2, 60), ("grid_3d", g3, 60), ("grid_4d", g4, 45)):
        case, dev = build_case(name, pts, METHODS, cnt)
        cases.append(case)
        solver_dev[name] = dev
    # minimal sizes for the spline methods (k + 1 points per axis)
    gmin = [geometric_axis(0.0, 1.0, 6, 1.2), geometric_axis(-1.0, 0.0, 6, 1.1)]
    case, dev = build_case("grid_2d_minimal_quintic", gmin, ["cubic", "quintic", "pchip", "slinear"], 25)
    cases.append(case)
    solver_dev["grid_2d_minimal_quintic"] = dev
    gmin4 = [geometric_axis(0.0, 1.0, 4, 1.2), geometric_axis(-1.0, 0.0, 4, 1.1), geometric_axis(2.0, 3.0, 4, 1.0)]
    case, dev = build_case("grid_3d_minimal_cubic", gmin4, ["cubic", "pchip", "slinear", "linear", "nearest"], 25)
    cases.append(case)
    solver_dev["grid_3d_minimal_cubic"] = dev
    # descending axes (SciPy flips them)
    case, dev = build_case("grid_3d_descending_axes_0_2", g3, METHODS, 35, descending=(0, 2))
    cases.append(case)
    solver_dev["grid_3d_descending_axes_0_2"] = dev
    cases += short_axis_cases()

    nan_case = nan_value_case()
    errors = error_rows()
    misc = misc_rows()
    # SciPy accepts an infinite grid coordinate (the Rust type rejects it); recorded for the notes
    accepts_inf = True
    try:
        RGI((np.array([0.0, 1.0, np.inf]), np.array([0.0, 1.0])), np.zeros((3, 2)))
    except ValueError:
        accepts_inf = False

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_regular_grid.py",
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "note": "scipy.interpolate.RegularGridInterpolator; inputs repr of doubles, results 17 significant digits",
            "solver_deviation": solver_dev,
            "scipy_accepts_infinite_grid_coordinate": accepts_inf,
        },
        "cases": cases,
        "nan_values": nan_case,
        "errors": errors,
        "misc": misc,
        "interp2d": interp2d_cases(),
        "grid": grid_section(),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    worst = max((v for d in solver_dev.values() for v in d.values()), default=0.0)
    print(
        "wrote %s: %d cases, %d queries, %d error rows, %d bytes (worst gcrotmk-vs-spsolve deviation %.2e)"
        % (
            os.path.relpath(out_path, root),
            len(cases),
            sum(len(c["queries"]) for c in cases),
            len(errors),
            os.path.getsize(out_path),
            worst,
        )
    )


if __name__ == "__main__":
    main()
