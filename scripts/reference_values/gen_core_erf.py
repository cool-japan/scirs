#!/usr/bin/env python3
# Reference-value generator for the scalar error-function / standard-normal
# module of scirs2-core (`scirs2_core::numeric::erf`).
#
# Generated with: mpmath 1.3.0 (mp.dps = 40).
#
# Writes scirs2-core/tests/data/erf_reference.json, consumed by
# scirs2-core/tests/erf_reference.rs.
#
# Run from anywhere with plain `python3`:
#
#     python3 scripts/reference_values/gen_core_erf.py
#
# Conventions
# -----------
# * Every argument is an IEEE binary64 double, stored with Python's `repr`
#   (shortest round-trip string), so the Rust side parses the bit-identical
#   double; mpmath is evaluated at exactly that binary value
#   (`mp.mpf(float_value)`).  erfc near x = 26 has condition number ~2x^2, so
#   evaluating at the decimal instead of the binary argument would by itself
#   cost ~1e-13 relative error in the reference.
# * The `f32_grid` section repeats the same grid with every argument rounded
#   to the nearest IEEE binary32 value (round-to-nearest-even, via `struct`),
#   and the functions are evaluated at exactly that binary32 value.  This keeps
#   the f32 checks honest in the tails, where rounding 5.9 to binary32 alone
#   would move erfc(5.9) by ~4e-6 relative.
# * Every function value is a decimal string with 25 significant digits
#   (`mp.nstr(v, 25)`), so it parses to the correctly rounded double.  Values
#   below the double range are still written (e.g. "1.2e-340"); the Rust side
#   parses them to 0 / subnormals and checks them with an absolute tolerance.
# * Output is deterministic: no randomness, sorted keys, fixed formatting.
#
# Functions (all at the stored argument x):
#   erf, erfc
#   norm_cdf = Phi(x)     = erfc(-x / sqrt(2)) / 2
#   norm_sf  = 1 - Phi(x) = erfc( x / sqrt(2)) / 2
#   norm_pdf = exp(-x^2 / 2) / sqrt(2 pi)
#
# Inverse functions (sections `norm_ppf`, `erfinv`, `erfcinv` and their
# `*_f32` twins; each row is {"x": argument, "v": value}):
#   norm_ppf(p) = Phi^{-1}(p) = sqrt(2) * erfinv(2p - 1)   p in (0, 1)
#                 (norm_isf(p) = -norm_ppf(p) exactly, so the same rows
#                 serve the inverse survival function)
#   erfinv(y)                                             y in (0, 1)
#                 (odd: the Rust side also checks -y)
#   erfcinv(x)  = erfinv(1 - x)                           x in (0, 2)
# The inverse references are computed with mpmath's `erfinv` at a per-point
# working precision of BASE_DPS + ceil(-log10(distance to the pole)) digits,
# so that `2p - 1` / `1 - x` are formed exactly from the binary argument and
# the result keeps BASE_DPS significant digits even for p = 1e-300.  Every
# value is then verified with the forward function (erf / erfc) at that
# precision; the script aborts if the relative residual exceeds 1e-35.

import json
import math
import os
import struct

import mpmath
from mpmath import mp

EXPECTED_MPMATH = "1.3.0"
BASE_DPS = 40
SIG_DIGITS = 25

mp.dps = BASE_DPS


def check_version():
    if mpmath.__version__ != EXPECTED_MPMATH:
        raise SystemExit(
            "expected mpmath %s, found %s" % (EXPECTED_MPMATH, mpmath.__version__)
        )


def fmt_arg(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite argument")
    return repr(v)


def fmt_val(v):
    return mp.nstr(mp.mpf(v), SIG_DIGITS, min_fixed=1, max_fixed=0)


def to_f32(v):
    """Round a double to the nearest binary32 value (returned as a double)."""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def uniq_sorted(values):
    return sorted(set(float(v) for v in values))


def x_grid():
    pos = [1e-300, 1e-20, 1e-10, 1e-5]
    # 0.1 ... 6.0 in steps of 0.1
    pos += [round(0.1 * k, 10) for k in range(1, 61)]
    # tail; 26/27 bracket the erfc underflow to subnormals, 37/38/39 the
    # norm_sf / norm_cdf underflow to subnormals and to zero
    pos += [8.0, 10.0, 15.0, 20.0, 26.0, 27.0, 37.0, 38.0, 39.0]
    pos = uniq_sorted(pos)
    return uniq_sorted([0.0] + pos + [-v for v in pos])


def row(xf):
    x = mp.mpf(xf)
    sqrt2 = mp.sqrt(2)
    return {
        "x": fmt_arg(xf),
        "erf": fmt_val(mp.erf(x)),
        "erfc": fmt_val(mp.erfc(x)),
        "norm_cdf": fmt_val(mp.erfc(-x / sqrt2) / 2),
        "norm_sf": fmt_val(mp.erfc(x / sqrt2) / 2),
        "norm_pdf": fmt_val(mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)),
    }


# ---------------------------------------------------------------------------
# Inverse functions
# ---------------------------------------------------------------------------

INV_CHECK = mp.mpf("1e-35")


def neighbours(v, n=2):
    """v and its n nearest doubles on either side (only those inside (0, 2))."""
    out = [float(v)]
    lo = hi = float(v)
    for _ in range(n):
        lo = math.nextafter(lo, -math.inf)
        hi = math.nextafter(hi, math.inf)
        out += [lo, hi]
    return out


def dps_for(dist):
    """Working precision for a point at (exact) distance `dist` from a pole."""
    dist = mp.mpf(dist)
    if dist <= 0:
        raise ValueError("argument on a pole")
    extra = int(mp.ceil(-mp.log10(dist))) if dist < 1 else 0
    return BASE_DPS + 10 + max(0, extra)


def erfinv_checked(y_exact, dist):
    """erfinv(y) at a precision adapted to dist = 1 - |y| (both exact mpf)."""
    with mp.workdps(dps_for(dist)):
        y = +y_exact
        if y == 0:
            return mp.mpf(0)
        v = mp.erfinv(y)
        if abs(y) <= 0.5:
            # relative residual of erf (meaningful near zero)
            ok = abs(mp.erf(v) - y) <= INV_CHECK * abs(y)
        else:
            # relative residual of erfc on the tail (meaningful near the poles)
            ok = abs(mp.erfc(abs(v)) - dist) <= INV_CHECK * dist
        if not ok:
            raise SystemExit("erfinv verification failed at y=%s" % mp.nstr(y, 30))
        return v


def ref_norm_ppf(pf):
    with mp.workdps(BASE_DPS + 400):
        p = mp.mpf(pf)
        y = 2 * p - 1  # exact at this precision
        dist = min(p, 1 - p) * 2
    v = erfinv_checked(y, dist)
    with mp.workdps(dps_for(dist)):
        return mp.sqrt(2) * v


def ref_erfinv(yf):
    with mp.workdps(BASE_DPS + 400):
        y = mp.mpf(yf)
        dist = 1 - abs(y)
    return erfinv_checked(y, dist)


def ref_erfcinv(xf):
    with mp.workdps(BASE_DPS + 400):
        x = mp.mpf(xf)
        y = 1 - x
        dist = min(x, 2 - x)
    return erfinv_checked(y, dist)


def inv_row(xf, func):
    return {"x": fmt_arg(xf), "v": fmt_val(func(xf))}


def log_grid(lo_exp, hi_exp, per_decade):
    """10**(k / per_decade) for lo_exp*per_decade <= k <= hi_exp*per_decade."""
    out = []
    for k in range(lo_exp * per_decade, hi_exp * per_decade + 1):
        out.append(float("1e%d" % (k // per_decade)) * 10.0 ** ((k % per_decade) / per_decade))
    return out


SUBNORMALS = [5e-324, 1e-320, 2.5e-315, 1e-310, 2.2250738585072014e-308]


def p_grid():
    pts = []
    pts += SUBNORMALS
    pts += log_grid(-300, -21, 1)  # 1e-300 ... 1e-21, one per decade
    pts += log_grid(-20, -1, 4)  # 1e-20 ... 0.1, four per decade
    pts += [k / 100 for k in range(1, 100)]  # uniform grid
    # mirror images near 1: 1 - 2^-k and neighbours (exact doubles)
    for k in range(1, 54):
        pts += neighbours(1.0 - 2.0 ** -k, 1)
    # 1 - 10^-k as doubles (the double nearest to it, which is what callers pass)
    pts += [1.0 - 10.0 ** -k for k in range(1, 16)]
    # p = 0.5 (1 +- 2^-k): the result crosses zero here
    for k in range(1, 53):
        pts += [0.5 * (1 + 2.0 ** -k), 0.5 * (1 - 2.0 ** -k)]
    pts += neighbours(0.5, 3)
    # AS241 branch points (|p - 0.5| = 0.425, r = 5 i.e. p = exp(-25)) and
    # Acklam's (0.02425) with their neighbours, on both sides
    for b in [0.075, 0.925, 0.02425, 1 - 0.02425, math.exp(-25.0), 1e-11, 0.425, 0.575]:
        pts += neighbours(b, 2)
    pts = [p for p in pts if 0.0 < p < 1.0]
    return uniq_sorted(pts)


def y_grid():
    pts = []
    pts += [5e-324, 1e-310]
    pts += log_grid(-300, -1, 1)  # 1e-300 ... 0.1
    pts += [k / 100 for k in range(1, 100)]
    for k in range(1, 54):
        pts += neighbours(1.0 - 2.0 ** -k, 1)
    pts += [1.0 - 10.0 ** -k for k in range(1, 16)]
    # central/tail switch at |y| = 0.85 (|q| = 0.425), r = 5 (1-|y| = 2 exp(-25))
    for b in [0.85, 0.5, 1 - 2 * math.exp(-25.0), 1 - 0.0485]:
        pts += neighbours(b, 2)
    pts = [y for y in pts if 0.0 < y < 1.0]
    return uniq_sorted(pts)


def x_grid_erfc():
    pts = []
    pts += SUBNORMALS
    pts += log_grid(-300, -1, 1)  # 1e-300 ... 0.1
    pts += [k / 50 for k in range(1, 100)]
    # mirror images near 2: 2 - 2^-k and neighbours
    for k in range(1, 53):
        pts += neighbours(2.0 - 2.0 ** -k, 1)
    # the zero crossing at x = 1: 1 +- 2^-k and neighbours
    for k in range(1, 54):
        pts += [1.0 + 2.0 ** -k, 1.0 - 2.0 ** -k]
    pts += neighbours(1.0, 3)
    # central/tail switches (x = 0.15, 1.85) and r = 5 (x = 2 exp(-25))
    for b in [0.15, 1.85, 0.5, 1.5, 2 * math.exp(-25.0), 2 - 2 * math.exp(-25.0)]:
        pts += neighbours(b, 2)
    pts = [x for x in pts if 0.0 < x < 2.0]
    return uniq_sorted(pts)


def f32_subset(points, lo, hi):
    """Points rounded to binary32, restricted to the open interval (lo, hi)."""
    out = set()
    for v in points:
        w = to_f32(v)
        if lo < w < hi:
            out.add(w)
    return sorted(out)


def f32_extra(lo, hi):
    """Binary32-specific points: 1 - 2^-k (k <= 24), 2^-k down to subnormals."""
    pts = []
    for k in range(1, 25):
        pts += [1.0 - 2.0 ** -k, 1.0 + 2.0 ** -k, 2.0 - 2.0 ** -k]
    for k in range(1, 150, 3):
        pts.append(2.0 ** -k)
    return [to_f32(v) for v in pts if lo < to_f32(v) < hi]


def thin(points, every):
    """Every `every`-th point (deterministic thinning for the f32 sections)."""
    return points[::every]


def main():
    check_version()

    grid = x_grid()
    rows_f64 = [row(xf) for xf in grid]
    rows_f32 = [row(xf) for xf in uniq_sorted(to_f32(v) for v in grid)]

    pg = p_grid()
    yg = y_grid()
    xg = x_grid_erfc()
    inv = {
        "norm_ppf": [inv_row(p, ref_norm_ppf) for p in pg],
        "erfinv": [inv_row(y, ref_erfinv) for y in yg],
        "erfcinv": [inv_row(x, ref_erfcinv) for x in xg],
        "norm_ppf_f32": [
            inv_row(p, ref_norm_ppf)
            for p in sorted(set(f32_subset(thin(pg, 5), 0.0, 1.0) + f32_extra(0.0, 1.0)))
        ],
        "erfinv_f32": [
            inv_row(y, ref_erfinv)
            for y in sorted(set(f32_subset(thin(yg, 4), 0.0, 1.0) + f32_extra(0.0, 1.0)))
        ],
        "erfcinv_f32": [
            inv_row(x, ref_erfcinv)
            for x in sorted(set(f32_subset(thin(xg, 5), 0.0, 2.0) + f32_extra(0.0, 2.0)))
        ],
    }

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_core_erf.py",
            "library": "mpmath %s" % mpmath.__version__,
            "dps": BASE_DPS,
            "significant_digits": SIG_DIGITS,
            "note": "arguments are repr() of IEEE doubles (f32_grid and *_f32: of "
            "binary32 values widened to double); values are decimal strings",
            "inverse_dps": "BASE_DPS + 10 + ceil(-log10(distance to the pole)), "
            "verified by the forward function to 1e-35 relative",
        },
        "f64_grid": rows_f64,
        "f32_grid": rows_f32,
    }
    doc.update(inv)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    out_dir = os.path.join(root, "scirs2-core", "tests", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "erf_reference.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("wrote %s (%d f64 rows, %d f32 rows)" % (out_path, len(rows_f64), len(rows_f32)))
    for name in sorted(inv):
        print("  %-14s %d rows" % (name, len(inv[name])))


if __name__ == "__main__":
    main()
