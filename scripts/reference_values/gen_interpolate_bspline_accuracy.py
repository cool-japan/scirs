#!/usr/bin/env python3
"""Accuracy references for `BSpline::evaluate` and `BSpline::integrate` (`scirs2_interpolate::bspline`)
relative to the sums of absolute values, from the exact piecewise polynomial (mpmath 1.3.0, 200
digits).  Review findings (verification pass 5, 2026-12-08):

  P1  de Boor's recurrence formed the second weight as `1 - alpha`: a weight close to zero kept an
      absolute error `u`, and a large coefficient with a small basis function polluted the value
      (uniform cubic, c = [1, 1, 1e20, 1, ...]: evaluate(2.9999) wrong by 5,000 eps of the value).
  P2  `integrate(a, b)` was the difference of two antiderivative values: it lost
      `u * (knot interval) / (b - a)` on short intervals (relative error 4.5e-3 at b - a = 1e-13).

Sections
  "values"     splines (t, c, k) and query points; per query the exact value and
               `absval` = de Boor's recurrence on |c| with the weights |alpha|, |beta|
               (inside the base interval: sum_i |c_i| B_i(x)).  The test bound is
               (5k + 1) u absval: each de Boor level forms alpha and beta from two differences
               and a quotient (3 roundings each), a product and a sum (5u per level, with
               non-negative weights inside the base interval; |weights| outside).
  "integrals"  splines and intervals [a, b] whose ends lie on one knot interval or on two
               neighbouring ones (no whole knot interval in between); per interval the exact
               integral and `abs_terms` = the bound of the local Taylor formula the crate uses:
               for each partial interval [p, p + delta] on the piece of interval s,
               sum_j D_j(p) delta^(j+1) / (j+1)!, where D_j(p) is de Boor's recurrence with
               |weights| on the absolute level-j coefficients E_j (E_0 = |c|,
               E_{j+1,i} = (k - j)(E_{j,i+1} + E_{j,i}) / (t_{i+k+1} - t_{i+j+1})).  The test bound
               is (8k + 6) u abs_terms (j differencing levels of 4 roundings, k - j de Boor levels of
               5, and the Horner terms).
  "outside"    integrals reaching from outside into (or across) the base interval, Extrapolate mode
               (review D8): the reproducers, splines of degree 1..5 with end intervals 1, 1e-3, 1e-6
               (all data single-precision numbers), bounds 0.01 .. 40 spans outside on either side or
               both, reversed bounds, and coefficients scaled so that the integral is 0.5, 1 -+ 1e-6,
               2 times f64::MAX and 0.5, 1 -+ 1e-3, 2 times f32::MAX.  Per row the exact integral
               (f64 class and value), its f32 class, and two scales of the crate's formula: the sum
               of the absolute Taylor terms of the pieces it expands (the parts outside expanded at
               the end knot) and, where the spread formula is used inside,
               integral sum |c_m| B_m over that part.  The test bound is (8k + 6) u (both scales).
  "f32"        two single-precision reproducers of the review (inputs exactly representable in
               f32; the test runs `BSpline<f32>`), with the exact results.

Every input is the repr of a double; results are the repr of the exact value rounded once, or
"overflow" (|v| >= 2^1024 (1 - 2^-54)).

Writes ``scirs2-interpolate/tests/data/bspline_accuracy_reference.json`` (read by
``scirs2-interpolate/tests/bspline_accuracy_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_bspline_accuracy.py
"""

import json
import math
import os
import struct

import mpmath
import numpy as np
import scipy
from mpmath import mp, mpf

mp.dps = 200
OVERFLOW = mpf(2) ** 1024 * (1 - mpf(2) ** -54)


def rp(v):
    return repr(float(v))


def classify(v):
    return "overflow" if abs(v) >= OVERFLOW else repr(float(v))


def log2_of(v):
    return "-inf" if v == 0 else "%.6f" % float(mpmath.log(abs(v), 2))


def find_interval(t, k, x):
    """the crate's documented interval convention (SciPy's)"""
    n = len(t) - k - 1
    if n <= k + 1:
        return k
    span = k
    for i in range(k + 1, n):
        if t[i] <= x:
            span = i
    if k > 0 and t[span] == t[span + 1]:
        if span + 1 == n:
            while span > k and t[span] == t[span + 1]:
                span -= 1
        else:
            while span + 1 < n and t[span] == t[span + 1]:
                span += 1
    return span


def de_boor(t, k, idx, coeffs, x, absolute=False):
    """de Boor's recurrence on the window coeffs = c[idx .. idx + k] (exact); with
    `absolute` the weights are replaced by their absolute values"""
    d = [mpf(v) for v in coeffs]
    x = mpf(x)
    for r in range(1, k + 1):
        for j in range(k, r - 1, -1):
            left, right = mpf(t[idx + j]), mpf(t[idx + j + k + 1 - r])
            if right == left:
                continue
            alpha = (x - left) / (right - left)
            beta = (right - x) / (right - left)
            if absolute:
                alpha, beta = abs(alpha), abs(beta)
            d[j] = beta * d[j - 1] + alpha * d[j]
    return d[k]


def piece_window(t, c, k, s):
    n = len(c)
    idx = min(max(s - k, 0), n - k - 1)
    return idx, [mpf(v) for v in c[idx: idx + k + 1]]


def value_and_abs(t, c, k, x):
    s = find_interval(t, k, x)
    idx, w = piece_window(t, c, k, s)
    if k == 0:
        return w[0], abs(w[0])
    return de_boor(t, k, idx, w, x), de_boor(t, k, idx, [abs(v) for v in w], x, True)


def piece_taylor(t, c, k, s, p, delta):
    """(exact integral of piece s over [p, p + delta], the abs-terms bound)"""
    idx, w = piece_window(t, c, k, s)
    e = [abs(v) for v in w]
    total = mpf(0)
    bound = mpf(0)
    p = mpf(p)
    delta = mpf(delta)
    for j in range(k + 1):
        kd = k - j
        td = t[j: len(t) - j]
        if kd == 0:
            v, a = w[0], e[0]
        else:
            v = de_boor(td, kd, idx, w[: kd + 1], p)
            a = de_boor(td, kd, idx, e[: kd + 1], p, True)
        fac = delta ** (j + 1) / math.factorial(j + 1)
        total += v * fac
        bound += a * abs(fac)
        if kd > 0:
            nw, ne = [], []
            for m in range(kd):
                i = idx + m
                hi, lo = mpf(t[i + k + 1]), mpf(t[i + j + 1])
                if hi > lo:
                    nw.append(kd * (w[m + 1] - w[m]) / (hi - lo))
                    ne.append(kd * (e[m + 1] + e[m]) / (hi - lo))
                else:
                    nw.append(mpf(0))
                    ne.append(mpf(0))
            w, e = nw, ne
    return total, bound


def integral_and_bound(t, c, k, a, b):
    """[a, b], a <= b, ends on one or two neighbouring knot intervals"""
    sa, sb = find_interval(t, k, a), find_interval(t, k, b)
    if sa == sb:
        return piece_taylor(t, c, k, sa, a, mpf(b) - mpf(a))
    knot = t[sa + 1]
    assert t[sb] == knot, "the ends must lie on neighbouring knot intervals"
    # (a == t[sa]: the crate integrates the whole interval as a "middle" of fewer than k + 1
    # knot intervals, i.e. by the same Taylor formula)
    left = piece_taylor(t, c, k, sa, a, mpf(knot) - mpf(a))
    right = piece_taylor(t, c, k, sb, knot, mpf(b) - mpf(knot)) if b > knot else (0, 0)
    return left[0] + right[0], left[1] + right[1]


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def clamped(k, inner):
    return [inner[0]] * k + list(inner) + [inner[-1]] * k


def f32(v):
    return float(np.float32(v))


def f32_bits(b):
    return struct.unpack(">f", struct.pack(">I", b))[0]


def splines():
    out = []
    # the review's reproducer and a variant
    t = clamped(3, [0.0, 1, 2, 3, 4, 5, 6])
    out.append(("review: uniform cubic, c2 = 1e20", t, [1, 1, 1e20, 1, 1, 1, 1, 1, 1], 3))
    out.append(("review: uniform cubic, c2 = 1e12", t, [1, 1, 1e12, 1, 1, 1, 1, 1, 1], 3))
    # degrees 1..5, uniform and geometric knots, coefficients over 26 decades with mixed signs
    for k in range(1, 6):
        for kind in ("uniform", "geometric"):
            if kind == "uniform":
                inner = [float(i) for i in range(9)]
            else:
                inner = [0.0]
                for i in range(8):
                    inner.append(inner[-1] + 1.4 ** i)
            t = clamped(k, inner)
            n = len(t) - k - 1
            c = [(-1) ** i * 10.0 ** ((7 * i) % 27 - 13) for i in range(n)]
            out.append(("degree %d, %s knots, wide coefficients" % (k, kind), t, c, k))
            c2 = [math.sin(1.3 * i + 0.4) for i in range(n)]
            out.append(("degree %d, %s knots, sin coefficients" % (k, kind), t, c2, k))
    return out


# --- integrals reaching from outside into the base interval (review D8) --------------------

F32_MAX = mpf(float(np.finfo(np.float32).max))
F32_OVERFLOW = F32_MAX * (1 + mpf(2) ** -25)


def anti_knot(t, i):
    return t[min(max(i - 1, 0), len(t) - 1)]


def anti_span(t, k, x):
    """find_interval on the antiderivative knots [t0, t..., tlast] (degree k + 1)"""
    ta = [anti_knot(t, i) for i in range(len(t) + 2)]
    return find_interval(ta, k + 1, x), ta


def basis_at(ta, ka, span, x):
    """values of N_{span-ka..span} (degree ka) at x, exactly (Cox-de Boor triangle)"""
    x = mpf(x)
    vals = [mpf(1)]
    for j in range(1, ka + 1):
        new = [mpf(0)] * (j + 1)
        left = [None] + [x - mpf(ta[span + 1 - q]) for q in range(1, j + 1)]
        right = [None] + [mpf(ta[span + q]) - x for q in range(1, j + 1)]
        saved = mpf(0)
        for r in range(j):
            den = right[r + 1] + left[j - r]
            ratio = vals[r] / den if den != 0 else mpf(0)
            new[r] = saved + right[r + 1] * ratio
            saved = left[j - r] * ratio
        new[j] = saved
        vals = new
    return vals


def spread_bound(t, c, k, a, b):
    """None, or integral_a^b sum |c_m| B_m from the spread formula's quantities"""
    ka = k + 1
    sa, ta = anti_span(t, k, a)
    sb, _ = anti_span(t, k, b)
    if not (sb >= ka and sa <= sb - ka):
        return None
    na = basis_at(ta, ka, sa, a)
    nb = basis_at(ta, ka, sb, b)
    total = mpf(0)
    for m in range(len(c)):
        def g(span, vals, mm):
            lo = span - ka
            return sum((vals[j - lo] for j in range(max(mm + 1, lo), span + 1)), mpf(0)) if mm < span else mpf(0)
        ga = 1 if m < sa - ka else g(sa, na, m)
        gb = 1 if m < sb - ka else g(sb, nb, m)
        e = (mpf(t[m + k + 1]) - mpf(t[m])) / ka
        total += abs(mpf(c[m])) * e * abs(gb - ga)
    return total


def inside_bound(t, c, k, a, b):
    """(taylor_terms, spread_scale) of the crate's formula for [a, b] not reaching from outside in"""
    sp = spread_bound(t, c, k, a, b)
    if sp is not None:
        return mpf(0), sp
    sa, sb = find_interval(t, k, a), find_interval(t, k, b)
    total = mpf(0)
    start = mpf(a)
    for s_ in range(sa, sb + 1):
        end = mpf(b) if s_ == sb else mpf(t[s_ + 1])
        if end > start:
            total += piece_taylor(t, c, k, s_, start, end - start)[1]
        if s_ < sb:
            start = mpf(t[s_ + 1])
    return total, mpf(0)


def outside_bound(t, c, k, a, b):
    """(taylor_terms, spread_scale) for [a, b], a <= b, with the crate's split at the base ends"""
    n = len(c)
    tmin, tmax = t[k], t[n]
    if not ((a < tmin < b) or (a < tmax < b)):
        return inside_bound(t, c, k, a, b)
    tay, spr = mpf(0), mpf(0)
    if a < tmin:
        tay += piece_taylor(t, c, k, find_interval(t, k, tmin), tmin, mpf(a) - mpf(tmin))[1]
    if b > tmax:
        tay += piece_taylor(t, c, k, find_interval(t, k, tmax), tmax, mpf(b) - mpf(tmax))[1]
    lo, hi = max(a, tmin), min(b, tmax)
    if hi > lo:
        x, y = inside_bound(t, c, k, lo, hi)
        tay += x
        spr += y
    return tay, spr


def exact_integral(t, c, k, a, b):
    """exact integral of the piecewise polynomial (pieces continued outside) over [a, b], a <= b"""
    total = mpf(0)
    sa, sb = find_interval(t, k, a), find_interval(t, k, b)
    start = mpf(a)
    for s_ in range(sa, sb + 1):
        end = mpf(b) if s_ == sb else mpf(t[s_ + 1])
        if end > start:
            total += piece_taylor(t, c, k, s_, start, end - start)[0]
        if s_ < sb:
            start = mpf(t[s_ + 1])
    return total


def outside_cases():
    """splines with graded end intervals (f32 data), integrals with one or both bounds outside"""
    out = []
    reproducers = [
        ("review D8: linear, first interval 1e-6", [0, 0, 1e-6, 1, 2, 2], [0.3, 1.2, 0.8, 2.0], 1,
         [(-1, 2), (-1, 0.5)]),
        ("review D8: linear, first interval 1e-3", [0, 0, 1e-3, 1, 2, 2], [0.3, 1.2, 0.8, 2.0], 1,
         [(-1, 2), (-10, 2), (-1, 0.5)]),
        ("review D8: cubic, first interval 0.01", [0, 0, 0, 0, 0.01, 1, 2, 3, 4, 5, 5, 5, 5],
         [0.3, 1.2, 0.8, 2.0, 0.7, 1.1, 0.9, 1.4, 0.6], 3, [(-10, 5), (-1, 0.5)]),
    ]
    for name, t, c, k, pairs in reproducers:
        out.append((name, [f32(v) for v in t], [f32(v) for v in c], k,
                    [(f32(a), f32(b)) for a, b in pairs]))
    # review D8 at extreme scales (knots up to 2.9e104; coefficients as quoted in the review, to
    # three digits): the integral overflows f64 and must stay `Overflow`
    t = [0.0] * 4 + [9.355723611979815e24, 9.355723611979816e24, 9.355723612542766e24,
                     9.355723612542767e24] + [2.86687326998759e104] * 4
    c = [0.128, 0.888, -0.244, 0.730, 0.721, 0.447, 1.716, 0.779]
    out.append(("review D8: k = 3, knots up to 2.9e104", t, c, 3,
                [(-7.167183174968975e103, 4.3003099049813854e104), (-1e100, 1e100), (-1e30, 1e25)]))
    for k in range(1, 6):
        for grade in (1.0, 1e-3, 1e-6):
            inner = [0.0, grade] + [1.0 + i for i in range(6)]
            inner.append(inner[-1] + grade)
            t = [f32(v) for v in clamped(k, inner)]
            n = len(t) - k - 1
            c = [f32((-1) ** i * (0.5 + 0.37 * ((5 * i) % 7))) for i in range(n)]
            tmin, tmax = t[k], t[n]
            span = tmax - tmin
            pairs = []
            for dist in (0.01, 0.5, 3.0, 40.0):
                lo_out, hi_out = f32(tmin - dist * span), f32(tmax + dist * span)
                mid, near_lo, near_hi = f32(tmin + 0.43 * span), f32(tmin + 0.3 * grade), f32(tmax - 0.3 * grade)
                pairs += [(lo_out, mid), (lo_out, near_lo), (mid, hi_out), (near_hi, hi_out),
                          (lo_out, hi_out), (f32(lo_out * 2.0 - tmin), lo_out), (hi_out, f32(hi_out * 1.5)),
                          (hi_out, lo_out)]
            out.append(("degree %d, end intervals %g, outside bounds" % (k, grade), t, c, k, pairs))
    return out


def overflow_cases():
    """the cubic sweep spline with coefficients scaled so that integrate(lo_out, mid) is near
    f64::MAX and near f32::MAX (factors 0.5, 1 -+ 1e-6 (f64) / 1e-3 (f32), 2)"""
    out = []
    k = 3
    inner = [0.0, 1e-3] + [1.0 + i for i in range(6)] + [6.001]
    t = [f32(v) for v in clamped(k, inner)]
    n = len(t) - k - 1
    base = [f32((-1) ** i * (0.5 + 0.37 * ((5 * i) % 7))) for i in range(n)]
    a, b = f32(t[k] - 2.0), f32(t[k] + 2.7)
    unit = exact_integral(t, base, k, a, b)
    for target, label in ((mpf(1.7976931348623157e308), "f64"), (F32_MAX, "f32")):
        for f in (0.5, 1 - (1e-6 if label == "f64" else 1e-3), 1 + (1e-6 if label == "f64" else 1e-3), 2.0):
            scale = target * f / abs(unit)
            # the scale as a power-of-two-free number representable in f32 when possible
            c = [float(mpf(v) * scale) for v in base]
            if label == "f32":
                c = [f32(v) for v in c]
            out.append(("overflow boundary %s x %g" % (label, f), t, c, k, [(a, b), (b, a)]))
    return out


def class_f32(v):
    return "overflow" if abs(v) >= F32_OVERFLOW else "value"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "bspline_accuracy_reference.json")
    values, integrals = [], []
    for name, t, c, k in splines():
        lo, hi = t[k], t[len(t) - k - 1]
        span = hi - lo
        qs = [2.9999, 2.99999999] if name.startswith("review") else []
        qs += [lo + span * halton(i, 2) for i in range(1, 41)]
        qs += [lo - 0.3 * span, hi + 0.2 * span]
        rows = []
        for x in qs:
            v, a = value_and_abs(t, c, k, x)
            rows.append([rp(x), classify(v), log2_of(a)])
        values.append({"name": name, "t": [rp(v) for v in t], "c": [rp(v) for v in c], "k": k,
                       "rows": rows})
        irows = []
        starts = [lo + span * halton(i, 3) for i in range(1, 9)] + [t[k + 2]]
        for a in starts:
            for delta in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13, "ulp", "-ulp"):
                if delta == "ulp":
                    b = math.nextafter(a, math.inf)
                elif delta == "-ulp":
                    b = math.nextafter(a, -math.inf)
                else:
                    b = a + delta * span / 8.0
                p, q = min(a, b), max(a, b)
                sp, sq = find_interval(t, k, p), find_interval(t, k, q)
                if sq > sp + 1 or (sq == sp + 1 and t[sq] != t[sp + 1]):
                    continue
                exact, bound = integral_and_bound(t, c, k, p, q)
                if b < a:
                    exact = -exact
                irows.append([rp(a), rp(b), classify(exact), log2_of(bound)])
            # equal bounds
            irows.append([rp(a), rp(a), "0.0", "-inf"])
        integrals.append({"name": name, "t": [rp(v) for v in t], "c": [rp(v) for v in c], "k": k,
                          "rows": irows})
    # single-precision reproducers
    t4 = [f32(-1.6196588)] * 5 + [f32(0.37615883), f32(0.81999946), f32(0.8199995)] + [f32(134217730.0)] * 5
    c4 = [f32(v) for v in (-7265778, 0.574763, -1.887862e26, 0, 0.33168617, 1.3852101e-31,
                            -4.0060975e-19, -0.48767823)]
    x4 = f32(0.81999946)
    v4, a4 = value_and_abs(t4, c4, 4, x4)
    bits = [0x3f7a4d18, 0x3ff27d58, 0x70000000, 0x70000001, 0x70000002, 0x70000022, 0x70000023,
            0x700000a3] + [0x700000a4] * 4 + [0x700000a5] + [0x700000a6] * 2
    t5 = [f32_bits(b) for b in bits]
    c5 = [f32(4.725901e37)] + [0.0] * (len(t5) - 6 - 1)
    i5, b5 = integral_and_bound(t5, c5, 5, t5[5], t5[6])
    single = [
        {"name": "review P1: k = 4, extreme knots, value", "t": [rp(v) for v in t4],
         "c": [rp(v) for v in c4], "k": 4, "kind": "value", "x": rp(x4),
         "exact": classify(v4), "abs_log2": log2_of(a4)},
        {"name": "review P2: k = 5, knots near 1.6e29, integral over [t5, t6]", "t": [rp(v) for v in t5],
         "c": [rp(v) for v in c5], "k": 5, "kind": "integral", "a": rp(t5[5]), "b": rp(t5[6]),
         "exact": classify(i5), "abs_log2": log2_of(b5),
         "f32_overflows": bool(abs(i5) > mpf(float(np.finfo(np.float32).max)))},
    ]
    outside = []
    for name, t, c, k, pairs in outside_cases() + overflow_cases():
        rows = []
        for a, b in pairs:
            p, q = min(a, b), max(a, b)
            exact = exact_integral(t, c, k, p, q)
            tay, spr = outside_bound(t, c, k, p, q)
            if b < a:
                exact = -exact
            rows.append([rp(a), rp(b), classify(exact), class_f32(exact), log2_of(tay), log2_of(spr)])
        with np.errstate(over="ignore"):
            f32_data = all(float(np.float32(v)) == v for v in list(t) + list(c))
        outside.append({"name": name, "t": [rp(v) for v in t], "c": [rp(v) for v in c], "k": k,
                        "f32": f32_data, "rows": rows})
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_bspline_accuracy.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mpmath.__version__,
            "note": "exact piecewise polynomial (mpmath, 200 digits), rounded once",
        },
        "values": values,
        "integrals": integrals,
        "f32": single,
        "outside": outside,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d value rows, %d integral rows, P2 exact %s, %d bytes" % (
        os.path.relpath(out_path, root), sum(len(v["rows"]) for v in values),
        sum(len(v["rows"]) for v in integrals), mp.nstr(i5, 10), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
