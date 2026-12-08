#!/usr/bin/env python3
"""Reference values for scattered-data interpolation in N dimensions
(`griddata`, `LinearNDInterpolator`, `NearestNDInterpolator`,
`CloughTocher2DInterpolator`) from SciPy 1.17.0.

What is tabulated (every number comes from SciPy / NumPy / Qhull, never from the Rust code):

* ``cases`` - point sets in general position (Halton points, perturbed lattices, a shallow
  convex arc), so that the Delaunay triangulation is unique.  For each case

    - ``simplices``: ``scipy.spatial.Delaunay(points).simplices`` as sorted vertex triples,
      sorted lexicographically (the triangulation itself is compared);
    - ``hull_volume``: ``scipy.spatial.ConvexHull(points).volume`` (area in 2-D), the simplex
      volumes must add up to it;
    - ``queries``: inside the hull, outside, at data points, at edge midpoints and 1e-12 (relative
      to the hull diameter) on either side of a hull edge;
    - ``linear``: ``LinearNDInterpolator(points, values, fill_value=fill)(queries)``;
    - ``nearest``: ``NearestNDInterpolator(points, values)(queries)``;
    - 2-D only: ``cubic`` = ``CloughTocher2DInterpolator(points, values, fill_value=fill)``,
      ``grad`` = its ``grad`` attribute (the gradients of ``estimate_gradients_2d_global`` with
      ``tol=1e-6, maxiter=400``) and ``cubic_given`` = the same interpolant after assigning the
      deterministic gradients ``given_grad`` to ``grad`` (this isolates the Clough-Tocher element
      from the gradient estimator); ``cubic_scaled_values`` = the interpolant for ``1e4 * values``
      (the estimator's stopping rule is absolute, so this probes the iteration).
* ``one_d`` - ``griddata`` in one dimension (``interp1d`` linear / cubic spline / nearest).
* ``edge_cases`` - what SciPy returns (or raises) for duplicated points, NaN data, NaN queries,
  empty queries, collinear points, too few points, unsupported dimensions, one data point.
* ``ties`` - queries equidistant from several data points and what ``cKDTree`` returns.
* ``hull_tolerance`` - bisection of the distance outside a hull edge at which SciPy switches from
  an extrapolated value to ``fill_value``.

Every input is written as the ``repr`` of a double and every result with 17 significant digits.
Deterministic: no random numbers, no timestamps.

Writes ``scirs2-interpolate/tests/data/scattered_nd_reference.json``, read by
``scirs2-interpolate/tests/scattered_nd_reference.rs``.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_scattered_nd.py
"""

import json
import math
import os
import warnings

import numpy as np
from scipy.interpolate import (
    CloughTocher2DInterpolator,
    LinearNDInterpolator,
    NearestNDInterpolator,
    griddata,
)
from scipy.spatial import ConvexHull, Delaunay

FILL = -7.5
PRIMES = (2, 3, 5, 7, 11, 13)


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def halton_points(n, dim, offset=0, lo=0.0, hi=1.0):
    return np.array(
        [[lo + (hi - lo) * halton(i + 1 + offset, PRIMES[d]) for d in range(dim)] for i in range(n)]
    )


def field(p):
    # smooth closed-form test function of up to five coordinates (plain double arithmetic)
    x = p[0]
    y = p[1] if len(p) > 1 else 0.25
    z = p[2] if len(p) > 2 else 0.5
    w = p[3] if len(p) > 3 else 0.125
    u = p[4] if len(p) > 4 else 0.75
    return (
        1.5
        + (x - 0.3) * (x - 0.3)
        - 0.8 * x * y
        + 0.5 * y * z
        + 0.25 * z
        + 0.3 * math.sin(3.0 * y + w)
        + 0.2 * w * u
    )


def fmt(v):
    return "%.17g" % v


def num(v):
    return repr(float(v))


def mat(a):
    return [[num(c) for c in row] for row in np.asarray(a, dtype=float)]


def vec(a):
    return [num(c) for c in np.asarray(a, dtype=float)]


def out_vec(a):
    # results: 17 significant digits; NaN is written as the string "nan"
    return [("nan" if math.isnan(v) else fmt(v)) for v in np.asarray(a, dtype=float).ravel()]


def perturbed_lattice(m):
    pts = []
    h = 1.0 / (m - 1)
    for i in range(m):
        for j in range(m):
            dx = 0.21 * h * math.sin(7.0 * i + 3.0 * j + 1.0)
            dy = 0.21 * h * math.cos(5.0 * i - 4.0 * j + 2.0)
            pts.append([i * h + dx, j * h + dy])
    return np.array(pts)


def shallow_arc():
    # 9 points on a shallow convex arc (nearly collinear hull runs) + 10 interior points
    pts = []
    for i in range(9):
        x = -2.0 + 0.5 * i + 0.04 * math.sin(i * i + 1.0)
        y = -0.08 * x * x + 0.012 * math.cos(3.0 * i)
        pts.append([x, y])
    inner = halton_points(10, 2, offset=3, lo=0.0, hi=1.0)
    for k, (a, b) in enumerate(inner):
        pts.append([-1.7 + 3.4 * a, 0.05 + 0.8 * b])
    return np.array(pts)


def sorted_simplices(tri):
    return sorted(sorted(int(v) for v in s) for s in tri.simplices)


def hull_edge_queries(points, hull):
    # midpoints of hull edges, and points 1e-12 * diameter outside / inside the edge midpoint
    diam = float(np.max(np.ptp(points, axis=0)))
    centroid = points.mean(axis=0)
    out = []
    for a, b in hull.simplices:
        m = 0.5 * (points[a] + points[b])
        t = points[b] - points[a]
        n = np.array([t[1], -t[0]])
        n /= np.linalg.norm(n)
        if np.dot(n, m - centroid) < 0:
            n = -n
        out.append(m)
        out.append(m + 1e-12 * diam * n)
        out.append(m - 1e-12 * diam * n)
    return np.array(out)


def edge_midpoints(points, tri, limit):
    seen = set()
    out = []
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                out.append(0.5 * (points[a] + points[b]))
    return np.array(out[:limit])


def given_gradients(n):
    return np.array(
        [[0.9 * math.cos(2.0 * k + 0.3), -0.4 + 0.7 * math.sin(3.0 * k + 1.0)] for k in range(n)]
    )


def build_queries(points, tri, hull, n_random):
    dim = points.shape[1]
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = hi - lo
    rnd = halton_points(n_random, dim, offset=11, lo=0.0, hi=1.0)
    rnd = (lo - 0.15 * span) + (span * 1.3) * rnd  # some land outside the hull
    parts = [rnd, points, 0.5 * (points[: len(points) - 1] + points[1:])]
    if dim == 2:
        parts.append(hull_edge_queries(points, hull))
        parts.append(edge_midpoints(points, tri, 30))
        # centroids of the triangles
        parts.append(np.array([points[s].mean(axis=0) for s in tri.simplices][:30]))
    return np.vstack(parts)


def make_case(name, points, with_cubic):
    points = np.asarray(points, dtype=float)
    dim = points.shape[1]
    values = np.array([field(p) for p in points])
    tri = Delaunay(points)
    hull = ConvexHull(points)
    queries = build_queries(points, tri, hull, 50 if dim == 2 else 36)
    lin = LinearNDInterpolator(points, values, fill_value=FILL)
    lin_nan = LinearNDInterpolator(points, values)
    near = NearestNDInterpolator(points, values)
    row = {
        "name": name,
        "dim": dim,
        "points": mat(points),
        "values": vec(values),
        "fill": num(FILL),
        "queries": mat(queries),
        "simplices": sorted_simplices(tri),
        "hull_volume": fmt(hull.volume),
        "linear": out_vec(lin(queries)),
        "nearest": out_vec(near(queries)),
    }
    if name == "halton_2d_30" or dim > 2:
        row["linear_nan"] = out_vec(lin_nan(queries))
    if with_cubic:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ct = CloughTocher2DInterpolator(points, values, fill_value=FILL)
        row["grad"] = out_vec(ct.grad[:, 0, :])
        row["cubic"] = out_vec(ct(queries))
        given = given_gradients(len(points))
        ct_given = CloughTocher2DInterpolator(points, values, fill_value=FILL)
        ct_given.grad[:, 0, :] = given
        row["given_grad"] = mat(given)
        row["cubic_given"] = out_vec(ct_given(queries))
        # estimator stopping rule is absolute: scale the data
        scale = 1.0e4
        ct_scaled = CloughTocher2DInterpolator(points, scale * values, fill_value=FILL)
        row["scale_factor"] = num(scale)
        row["grad_scaled_values"] = out_vec(ct_scaled.grad[:, 0, :])
        if name == "halton_2d_30":
            row["cubic_scaled_values"] = out_vec(ct_scaled(queries))
    return row


def one_d_case():
    x = np.array([0.0, 1.0, 0.3, 2.0, 1.7, 3.2, 0.45])
    y = np.array([math.sin(1.3 * t) + 0.2 * t * t for t in x])
    order = np.argsort(x)
    xs = x[order]
    mids = [0.5 * xs[i] + 0.5 * xs[i + 1] for i in range(len(xs) - 1)]
    mids_plain = [0.5 * (xs[i] + xs[i + 1]) for i in range(len(xs) - 1)]
    xi = np.array(
        [-1.0, -1e-12, 0.0, 0.1, 0.3, 0.375, 0.45, 0.9, 1.0, 1.35, 1.7, 1.85, 2.0, 2.6, 3.2, 3.2 + 1e-12, 4.5]
        + mids
        + mids_plain
    )
    row = {
        "name": "one_d_unsorted",
        "points": vec(x),
        "values": vec(y),
        "fill": num(FILL),
        "queries": vec(xi),
    }
    for method in ("linear", "cubic", "nearest"):
        row[method] = out_vec(griddata(x.reshape(-1, 1), y, xi.reshape(-1, 1), method=method, fill_value=FILL))
    # the same through the (m,) / (n,) 1-D calling convention
    row["linear_flat"] = out_vec(griddata(x, y, xi, method="linear", fill_value=FILL))
    return row


def attempt(fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {"ok": out_vec(fn())}
    except Exception as exc:  # noqa: BLE001 - the exception class is the datum
        return {"error": type(exc).__name__}


def edge_cases():
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    sv = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    q = np.array([[0.2, 0.2], [0.9, 0.1], [0.0, 0.0], [1.0, 1.0], [0.5, 0.5], [1.5, 0.5]])
    cases = []

    def add(name, points, values, queries, **kw):
        row = {"name": name, "points": mat(points), "values": vec(values), "queries": mat(queries), "fill": num(FILL)}
        for method in ("linear", "nearest", "cubic"):
            row[method] = attempt(
                lambda m=method: griddata(points, values, queries, method=m, fill_value=FILL)
            )
        row.update(kw)
        cases.append(row)

    dup_pts = np.vstack([sq, sq[:1], sq[3:4]])
    add("duplicate_same_value", dup_pts, np.append(sv, [sv[0], sv[3]]), q)
    add("duplicate_other_value", dup_pts, np.append(sv, [9.0, -9.0]), q)
    nan_vals = sv.copy()
    nan_vals[3] = np.nan
    add("nan_value", sq, nan_vals, q)
    add("nan_point", np.vstack([sq, [np.nan, 0.0]]), np.append(sv, 1.0), q)
    add("inf_point", np.vstack([sq, [np.inf, 0.0]]), np.append(sv, 1.0), q)
    add("collinear", np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]), np.ones(4), np.array([[0.5, 0.5]]))
    add("two_points", sq[:2], sv[:2], np.array([[0.5, 0.0]]))
    add("single_point", sq[:1], sv[:1], np.array([[0.5, 0.5], [3.0, -2.0]]))
    add("three_points", sq[:3], sv[:3], np.array([[0.2, 0.2], [0.6, 0.6], [0.4, 0.4]]))
    add("nan_query", sq, sv, np.array([[np.nan, 0.2], [0.2, np.nan], [0.3, 0.3]]))
    add("inf_query", sq, sv, np.array([[np.inf, 0.2], [0.3, 0.3]]))
    add("empty_query", sq, sv, np.zeros((0, 2)))
    p3 = halton_points(12, 3, offset=2)
    add("cubic_in_3d", p3, np.array([field(p) for p in p3]), np.array([[0.5, 0.5, 0.5]]))
    return cases


def tie_cases():
    out = []
    specs = [
        ("two_points_midpoint", [[0.0, 0.0], [2.0, 0.0]], [1.0, 2.0], [[1.0, 0.0]]),
        ("two_points_midpoint_reversed", [[2.0, 0.0], [0.0, 0.0]], [2.0, 1.0], [[1.0, 0.0]]),
        (
            "square_centre",
            [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [5.0, 5.0]],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [[1.0, 1.0]],
        ),
        (
            "square_centre_shuffled",
            [[2.0, 2.0], [5.0, 5.0], [0.0, 2.0], [2.0, 0.0], [0.0, 0.0]],
            [40.0, 50.0, 30.0, 20.0, 10.0],
            [[1.0, 1.0]],
        ),
        ("duplicate_points", [[0.0, 0.0], [0.0, 0.0], [3.0, 0.0]], [1.0, 2.0, 3.0], [[0.0, 0.0], [0.2, 0.0]]),
        ("lattice_3d_centre", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], [1.0, 2.0, 3.0, 4.0], [[0.5, 0.5, 0.0]]),
    ]
    for name, pts, vals, qs in specs:
        p = np.array(pts)
        v = np.array(vals)
        q = np.array(qs)
        got = NearestNDInterpolator(p, v)(q)
        out.append(
            {
                "name": name,
                "points": mat(p),
                "values": vec(v),
                "queries": mat(q),
                "scipy": out_vec(got),
            }
        )
    return out


def nearest_cases():
    out = []
    for dim, n, offset in ((2, 50, 1), (3, 60, 2), (5, 70, 3)):
        p = halton_points(n, dim, offset=offset)
        v = np.array([field(pt) for pt in p])
        q = halton_points(80, dim, offset=40 + offset, lo=-0.2, hi=1.2)
        got = NearestNDInterpolator(p, v)(q)
        # rescale=True is not part of the Rust API; the table records it only as a note
        out.append(
            {
                "name": "nearest_%dd" % dim,
                "dim": dim,
                "points": mat(p),
                "values": vec(v),
                "queries": mat(q),
                "scipy": out_vec(got),
            }
        )
    return out


def hull_tolerance():
    # distance (in units of the edge length) outside the edge of a right triangle at which SciPy
    # switches from the extrapolated value to fill_value; the Rust cut-off must be the same.
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    vals = np.array([1.0, 2.0, 3.0])
    ip = LinearNDInterpolator(pts, vals, fill_value=-1.0)
    probes = []
    lo, hi = 1e-18, 1e-6  # lo: still inside, hi: outside
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        value = ip([[0.5, -mid]])[0]
        if value == -1.0:
            hi = mid
        else:
            lo = mid
    cutoff = math.sqrt(lo * hi)
    for d in (1e-16, 1e-15, 5e-15, 1e-14, 3e-14, 1e-13, 1e-12):
        probes.append({"distance": num(d), "filled": bool(ip([[0.5, -d]])[0] == -1.0)})
    return {"cutoff_distance": fmt(cutoff), "probes": probes}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.normpath(
        os.path.join(here, "..", "..", "scirs2-interpolate", "tests", "data", "scattered_nd_reference.json")
    )
    cases = [
        make_case("halton_2d_12", halton_points(12, 2), True),
        make_case("halton_2d_30", halton_points(30, 2, offset=5), True),
        make_case("halton_2d_80", halton_points(80, 2, offset=9), True),
        make_case("perturbed_lattice_2d_6x6", perturbed_lattice(6), True),
        make_case("shallow_arc_2d", shallow_arc(), True),
        make_case("anisotropic_2d", halton_points(25, 2, offset=2) * np.array([200.0, 0.01]), True),
        make_case("halton_3d_40", halton_points(40, 3, offset=1), False),
        make_case("halton_4d_30", halton_points(30, 4, offset=4), False),
        make_case("halton_5d_22", halton_points(22, 5, offset=6), False),
    ]
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_scattered_nd.py",
            "scipy": __import__("scipy").__version__,
            "numpy": np.__version__,
            "fill": num(FILL),
        },
        "cases": cases,
        "one_d": one_d_case(),
        "edge_cases": edge_cases(),
        "ties": tie_cases(),
        "nearest": nearest_cases(),
        "hull_tolerance": hull_tolerance(),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, separators=(",", ":"))
        handle.write("\n")
    size = os.path.getsize(out_path)
    print(
        "wrote %s: %d cases, %d bytes, hull cutoff %s"
        % (os.path.relpath(out_path, os.path.join(here, "..", "..")), len(cases), size, document["hull_tolerance"]["cutoff_distance"])
    )


if __name__ == "__main__":
    main()
