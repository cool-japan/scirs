#!/usr/bin/env python3
"""Reference values for `scirs2_interpolate::scattered_nd::ScatteredNdInterpolator`
(Shepard, modified Shepard, nearest neighbour, k-nearest-neighbour averaging, natural neighbour).

None of these has a SciPy object, so the *documented definitions* are pinned by independent
dense computations (mpmath, 40 digits, for the weighted means; NumPy + SciPy's Qhull for the
natural-neighbour coordinates):

* Shepard:          f(x) = sum_i f_i d_i^-p / sum_i d_i^-p  (d_i the distance in the chosen metric)
* modified Shepard: the same sum over the k data points closest to x (all if k = 0)
* nearest:          f of the closest data point
* k-nearest:        the mean of f over the k closest data points
* natural neighbour (Sibson, 2-D): the Delaunay triangulation of the data plus the query is
  computed by Qhull (`scipy.spatial.Delaunay`), the Voronoi cell of the query is the polygon of
  the circumcentres of the triangles around it, and the weight of neighbour i is the area of
  that polygon closer to p_i than to every other natural neighbour (Sutherland-Hodgman
  clipping), divided by the area of the polygon.  Queries outside the convex hull have no
  value (NaN); on a hull edge the value is the linear interpolant along the edge.

Metrics: euclidean, manhattan, chebyshev, minkowski with p = 3.

Writes ``scirs2-interpolate/tests/data/scattered_nd_methods_reference.json``, read by
``scirs2-interpolate/tests/scattered_nd_methods_reference.rs``.  Inputs are `repr` of doubles,
results 17 significant digits.  Deterministic.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_scattered_nd_methods.py
"""

import json
import math
import os

import mpmath
import numpy as np
from mpmath import mp, mpf
from scipy.spatial import Delaunay

mp.dps = 40
PRIMES = (2, 3, 5, 7)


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
    return 1.0 + 0.8 * p[0] - 0.5 * p[1] + 0.3 * math.sin(4.0 * p[0] + p[-1]) + 0.2 * p[0] * p[-1]


def fmt(v):
    return "%.17g" % v


def num(v):
    return repr(float(v))


def mat(a):
    return [[num(c) for c in r] for r in np.asarray(a, dtype=float)]


def vec(a):
    return [num(c) for c in np.asarray(a, dtype=float)]


def distance(metric, a, b):
    d = [mpf(float(x)) - mpf(float(y)) for x, y in zip(a, b)]
    if metric == "euclidean":
        return mpmath.sqrt(sum(t * t for t in d))
    if metric == "manhattan":
        return sum(abs(t) for t in d)
    if metric == "chebyshev":
        return max(abs(t) for t in d)
    if metric == "minkowski3":
        return sum(abs(t) ** 3 for t in d) ** (mpf(1) / 3)
    raise ValueError(metric)


def ordered(metric, points, q):
    dist = [(distance(metric, p, q), i) for i, p in enumerate(points)]
    dist.sort(key=lambda t: (t[0], t[1]))
    return dist


def shepard(metric, power, k, points, values, q):
    dist = ordered(metric, points, q)
    if k:
        dist = dist[:k]
    num_, den = mpf(0), mpf(0)
    for d, i in dist:
        w = d ** (-mpf(power))
        num_ += w * mpf(float(values[i]))
        den += w
    return num_ / den


def knn(metric, k, points, values, q):
    dist = ordered(metric, points, q)[:k]
    return sum(mpf(float(values[i])) for _, i in dist) / k


def nearest(metric, points, values, q):
    return mpf(float(values[ordered(metric, points, q)[0][1]]))


def clip(poly, n, h):
    out = []
    m = len(poly)
    for i in range(m):
        cur, nxt = poly[i], poly[(i + 1) % m]
        dc = n[0] * cur[0] + n[1] * cur[1] - h
        dn = n[0] * nxt[0] + n[1] * nxt[1] - h
        if dc <= 0:
            out.append(cur)
        if (dc < 0 < dn) or (dn < 0 < dc):
            t = dc / (dc - dn)
            out.append((cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])))
    return out


def area(poly):
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[i][1] * poly[(i + 1) % len(poly)][0]
        for i in range(len(poly))
    )


def circumcenter(a, b, c):
    ax, ay = a
    bx, by = b[0] - ax, b[1] - ay
    cx, cy = c[0] - ax, c[1] - ay
    d = 2 * (bx * cy - by * cx)
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    return (ax + (cy * b2 - by * c2) / d, ay + (bx * c2 - cx * b2) / d)


def sibson(points, values, q):
    """Reference Sibson interpolation; None outside the hull."""
    tri = Delaunay(points)
    s = tri.find_simplex(q)
    if s < 0:
        return None
    for i, p in enumerate(points):
        if p[0] == q[0] and p[1] == q[1]:
            return float(values[i])
    # on a hull edge: linear along the edge
    bary = tri.transform[s, :2] @ (np.asarray(q) - tri.transform[s, 2])
    bary = np.append(bary, 1.0 - bary.sum())
    for k in range(3):
        if tri.neighbors[s][k] == -1 and abs(bary[k]) <= 1e-9:
            i, j = [v for kk, v in enumerate(tri.simplices[s]) if kk != k]
            wi, wj = bary[[kk for kk in range(3) if kk != k]]
            return (wi * float(values[i]) + wj * float(values[j])) / (wi + wj)
    aug = np.vstack([points, q])
    t2 = Delaunay(aug)
    qi = len(points)
    cells = []
    for simplex in t2.simplices:
        if qi in simplex:
            cells.append(simplex)
    # neighbours in angular order around q
    nbrs = sorted(
        {int(v) for simplex in cells for v in simplex if v != qi},
        key=lambda i: math.atan2(points[i][1] - q[1], points[i][0] - q[0]),
    )
    # the circumcentres of the triangles around q, ordered by the angle of their q-edge midpoints
    def key(simplex):
        others = [v for v in simplex if v != qi]
        mx = sum(points[v][0] for v in others) / 2 - q[0]
        my = sum(points[v][1] for v in others) / 2 - q[1]
        return math.atan2(my, mx)

    cells.sort(key=key)
    poly = []
    for simplex in cells:
        a, b = [points[v] for v in simplex if v != qi]
        poly.append(circumcenter((a[0] - q[0], a[1] - q[1]), (b[0] - q[0], b[1] - q[1]), (0.0, 0.0)))
    total = 0.0
    parts = {}
    for i in nbrs:
        pi = (points[i][0] - q[0], points[i][1] - q[1])
        piece = list(poly)
        for j in nbrs:
            if i == j:
                continue
            pj = (points[j][0] - q[0], points[j][1] - q[1])
            n = (pj[0] - pi[0], pj[1] - pi[1])
            h = 0.5 * ((pj[0] ** 2 + pj[1] ** 2) - (pi[0] ** 2 + pi[1] ** 2))
            piece = clip(piece, n, h)
            if not piece:
                break
        a = abs(area(piece)) if len(piece) >= 3 else 0.0
        parts[i] = a
        total += a
    # the cell area must equal the sum of the stolen areas
    assert abs(total - abs(area(poly))) < 1e-9 * abs(area(poly)), (total, area(poly))
    return sum(parts[i] / total * float(values[i]) for i in nbrs), {i: parts[i] / total for i in nbrs}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.normpath(
        os.path.join(here, "..", "..", "scirs2-interpolate", "tests", "data", "scattered_nd_methods_reference.json")
    )
    metrics = ["euclidean", "manhattan", "chebyshev", "minkowski3"]
    sets = []
    for dim, n, offset in ((2, 25, 0), (3, 30, 3)):
        pts = halton_points(n, dim, offset)
        vals = np.array([field(p) for p in pts])
        qs = halton_points(18, dim, 50 + offset, -0.1, 1.1)
        rows = {"name": "halton_%dd" % dim, "dim": dim, "points": mat(pts), "values": vec(vals), "queries": mat(qs)}
        rows["shepard"] = []
        for metric in metrics:
            for power in (1.0, 2.0, 3.5):
                for k in (0, 6):
                    rows["shepard"].append(
                        {
                            "metric": metric,
                            "power": num(power),
                            "k": k,
                            "values": [fmt(shepard(metric, power, k, pts, vals, q)) for q in qs],
                        }
                    )
        rows["knn"] = []
        rows["nearest"] = []
        for metric in metrics:
            for k in (1, 4, 7):
                rows["knn"].append({"metric": metric, "k": k, "values": [fmt(knn(metric, k, pts, vals, q)) for q in qs]})
            rows["nearest"].append({"metric": metric, "values": [fmt(nearest(metric, pts, vals, q)) for q in qs]})
        sets.append(rows)

    pts = halton_points(30, 2, 4)
    vals = np.array([field(p) for p in pts])
    hull_pts = pts[Delaunay(pts).convex_hull[0]]
    inside = halton_points(30, 2, 77, 0.05, 0.95)
    queries = [list(q) for q in inside] + [list(p) for p in pts[:3]] + [[2.0, 2.0], [-1.0, 0.5]]
    # a point on a hull edge (midpoint) and one 1e-3 inside it
    e = Delaunay(pts).convex_hull[0]
    a, b = pts[e[0]], pts[e[1]]
    mid = 0.5 * (a + b)
    queries.append(list(mid))
    results = []
    for q in queries:
        r = sibson(pts, vals, np.array(q))
        if r is None:
            results.append("nan")
        elif isinstance(r, float):
            results.append(fmt(r))
        else:
            results.append(fmt(r[0]))
    # linear data must be reproduced exactly (Sibson coordinates have linear precision)
    lin_vals = np.array([1.0 + 2.0 * p[0] - 3.0 * p[1] for p in pts])
    lin_results = []
    for q in queries:
        r = sibson(pts, lin_vals, np.array(q))
        lin_results.append("nan" if r is None else fmt(r if isinstance(r, float) else r[0]))
    # on the hull edge the reference is the linear interpolant along the edge
    edge_ref = fmt(0.5 * (vals[e[0]] + vals[e[1]]))
    document = {
        "meta": {"generator": "scripts/reference_values/gen_interpolate_scattered_nd_methods.py", "mpmath": mpmath.__version__},
        "sets": sets,
        "sibson": {
            "points": mat(pts),
            "values": vec(vals),
            "queries": mat(np.array(queries)),
            "reference": results,
            "linear_values": vec(lin_vals),
            "linear_reference": lin_results,
            "edge_midpoint_index": len(queries) - 1,
            "edge_midpoint_reference": edge_ref,
        },
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, separators=(",", ":"))
        handle.write("\n")
    print("wrote %s (%d bytes)" % (os.path.relpath(out_path, os.path.join(here, "..", "..")), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
