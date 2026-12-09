#!/usr/bin/env python3
# Reference-value generator for the real error-function family of scirs2-special.
#
# Generated with: mpmath 1.3.0 (mp.dps = 40, raised locally where an inverse
# function needs more working digits; see erfinv_exact / erfcinv_exact).
#
# Writes scirs2-special/tests/data/erf_reference.json, consumed by
# scirs2-special/tests/erf_reference.rs.
#
# Run from anywhere with plain `python3`:
#
#     python3 scripts/reference_values/gen_special_erf.py
#
# Conventions
# -----------
# * Every argument is an IEEE double.  It is stored with Python's `repr`
#   (shortest round-trip string), so the Rust side parses the bit-identical
#   double, and mpmath is evaluated at exactly that binary value
#   (`mp.mpf(float_value)`).  This matters: erfc near x = 26 has condition
#   number ~2x^2 ~ 1350, so a decimal-vs-binary argument mismatch of 1e-16
#   would by itself cost ~1e-13 relative error in the reference.
# * Every function value is stored as a decimal string with 25 significant
#   digits (`mp.nstr(v, 25)`), so it parses to the correctly rounded double.
#   Values outside the double range are still written (e.g. "1.2e+340"); the
#   Rust side parses them to +-inf / 0 and checks accordingly.
# * Output is deterministic: no randomness, sorted keys, fixed formatting.
#
# Sections
# --------
#   x_grid       : x, erf, erfc, erfcx, erfi, dawsn
#   erfinv_grid  : p, erfinv(p)       (p in [-1, 1], incl. p near 0 and near +-1)
#   erfcinv_grid : q, erfcinv(q)      (q in (0, 2), incl. q near 0 and near 2)
#   ndtr_grid    : x, ndtr(x), log_ndtr(x)
#   ndtri_grid   : p, ndtri(p)
#   x_huge       : x, erf, erfc, erfcx, erfi, dawsn   (1e4 <= |x| <= f64::MAX)
#   ndtr_tail    : x, ndtr(x), log_ndtr(x)   (dense in -38.5 .. -5 and 5 .. 38.5,
#                  plus |x| up to f64::MAX)
#
# Huge arguments: mpmath 1.3.0's erfc / erfi raise OverflowError beyond
# |x| ~ 1e154, so for |x| >= 1e4 the values come from the asymptotic series
#   erfcx(x) = 1/(x sqrt(pi)) sum_n (-1)^n (2n-1)!! / (2x^2)^n,
#   dawsn(x) = 1/(2x)         sum_n          (2n-1)!! / (2x^2)^n,
#   log ndtr(x) = -x^2/2 - ln(-x) - ln(2 pi)/2 + ln sum_n (-1)^n (2n-1)!!/x^(2n)
# (x <= -1e4; ASYM_TERMS terms, remainder below 1e-60), cross-checked against
# mpmath's own functions wherever those still work (|x| <= 1e100).  Values
# outside the double range are written as their double limit: "+inf" /
# "-inf" for overflow, "0.0" for underflow far below the subnormal range.

import json
import math
import os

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


def uniq_sorted(values):
    return sorted(set(float(v) for v in values))


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------


def x_grid():
    pos = [1e-300, 1e-20, 1e-10, 1e-5, 1e-3, 0.01, 0.05]
    # 0.1 ... 6.0 in steps of 0.025 (fine grid)
    pos += [round(0.1 + 0.025 * k, 10) for k in range(int((6.0 - 0.1) / 0.025) + 1)]
    # fdlibm / Cody piecewise boundaries and their float neighbours
    for b in [0.46875, 0.5, 0.84375, 1.25, 1.0 / 0.35, 4.0, 6.0]:
        pos += [b, math.nextafter(b, 0.0), math.nextafter(b, 10.0)]
    # irregular, non-round values
    pos += [0.0137 * k for k in range(1, 40, 3)]
    pos += [2.2360679774997896, 3.141592653589793, 4.4721359549995796, 5.5]
    # tail
    pos += [6.25, 6.5, 6.75, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0]
    pos += [25.0, 26.0, 26.25, 26.5, 26.55, 27.0, 27.25, 28.0]
    pos = uniq_sorted(pos)
    return uniq_sorted([0.0] + pos + [-v for v in pos])


def erfinv_grid():
    pos = [1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 1e-3]
    pos += [round(0.01 * k, 10) for k in range(1, 100)]
    pos += [0.995, 0.999, 0.9999, 0.99999]
    pos += [1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-10, 1.0 - 1e-12, 1.0 - 1e-15]
    pos += [1.0 - 2.0**-52, math.nextafter(1.0, 0.0)]
    pos += [0.1234567, 0.4999, 0.5001, 0.8427007929497149]
    pos = uniq_sorted(pos)
    return uniq_sorted([0.0] + pos + [-v for v in pos])


def erfcinv_grid():
    low = [5e-324, 1e-310, 2.2250738585072014e-308, 1e-300, 1e-250, 1e-200, 1e-150]
    low += [1e-100, 1e-50, 1e-30, 1e-20, 1e-15, 1e-10, 1e-7, 1e-5, 1e-3]
    mid = [round(0.01 * k, 10) for k in range(1, 200)]
    mid += [0.005, 0.1234567, 0.4999, 0.5001, 1.5, 1.999, 1.9999]
    high = [2.0 - 1e-5, 2.0 - 1e-10, 2.0 - 1e-15, 2.0 - 2.0**-51, math.nextafter(2.0, 0.0)]
    return uniq_sorted(low + mid + high)


def ndtr_grid():
    xs = [-40.0, -38.0, -37.5, -35.0, -30.0, -25.0, -20.0, -15.0, -10.0, -8.0]
    xs += [-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.7, -0.5, -0.25]
    xs += [-1e-10, 0.0, 1e-10, 0.25, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    xs += [5.0, 6.0, 8.0, 10.0]
    return uniq_sorted(xs)


def ndtri_grid():
    ps = [1e-300, 1e-100, 1e-50, 1e-20, 1e-10, 1e-5, 1e-3, 0.01, 0.025, 0.05]
    ps += [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99]
    ps += [0.999, 1.0 - 1e-5, 1.0 - 1e-10, 1.0 - 1e-15, math.nextafter(1.0, 0.0)]
    return uniq_sorted(ps)


HUGE_X = [
    1e4, 1e5, 1e8, 1.0000001e8, 1e10, 1e100, 1e154, 1.3e154, 1.34e154,
    1.35e154, 1e155, 1e200, 1e300, 1.7e308, 1.7976931348623157e308,
]
ASYM_TERMS = 12


def x_huge_grid():
    return uniq_sorted(HUGE_X + [-v for v in HUGE_X])


def ndtr_tail_grid():
    xs = [-5.0 - 0.0731 * k for k in range(0, 459)]
    xs += [5.0 + 0.137 * k for k in range(0, 246)]
    xs += [-29.198, -37.0, -37.5, -38.0, 37.0, 37.5, 38.0, 38.5, 36.9]
    for v in [1e2, 1e4, 1e10, 1e100, 1e154, 1.3e154, 1.5e154, 1.89e154, 1.9e154,
              1e155, 1e300, 1.7976931348623157e308]:
        xs += [v, -v]
    return uniq_sorted(xs)


# ---------------------------------------------------------------------------
# Exact (high-precision) evaluations
# ---------------------------------------------------------------------------


def extra_digits(small):
    """Working digits needed so that 1 - small is still resolved to BASE_DPS."""
    if small == 0:
        return 0
    return max(0, int(-mp.log10(abs(small))) + 10)


def erfinv_exact(p):
    p = mp.mpf(p)
    if p == 0:
        return mp.mpf(0)
    with mp.workdps(BASE_DPS + extra_digits(1 - abs(p))):
        r = mp.erfinv(p)
        # self-check: erfc(|r|) must reproduce 1 - |p| to working precision
        q = 1 - abs(p)
        back = mp.erfc(abs(r))
        if abs(back - q) > q * mp.mpf(10) ** (-(BASE_DPS - 5)):
            raise AssertionError("erfinv self-check failed at p=%r" % p)
        return +r


def erfcinv_exact(q):
    q = mp.mpf(q)
    if q == 1:
        return mp.mpf(0)
    small = q if q < 1 else 2 - q
    with mp.workdps(BASE_DPS + extra_digits(small)):
        r = mp.erfinv(1 - q)
        back = mp.erfc(r)
        if abs(back - q) > q * mp.mpf(10) ** (-(BASE_DPS - 5)):
            raise AssertionError("erfcinv self-check failed at q=%r" % q)
        return +r


def dawsn_exact(x):
    x = mp.mpf(x)
    return mp.sqrt(mp.pi) / 2 * mp.exp(-x * x) * mp.erfi(x)


def erfcx_exact(x):
    x = mp.mpf(x)
    return mp.exp(x * x) * mp.erfc(x)


def ndtr_exact(x):
    x = mp.mpf(x)
    return mp.erfc(-x / mp.sqrt(2)) / 2


def asym_sum(x, alternating):
    """sum_{n < ASYM_TERMS} (+-1)^n (2n-1)!! / (2x^2)^n."""
    w = 1 / (2 * x * x)
    term = mp.mpf(1)
    total = mp.mpf(1)
    for n in range(1, ASYM_TERMS):
        term *= (2 * n - 1) * w
        total += (-term if alternating and n % 2 == 1 else term)
    return total


def close(a, b, what):
    if abs(a - b) > abs(b) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
        raise AssertionError("%s: %s vs %s" % (what, mp.nstr(a, 30), mp.nstr(b, 30)))


def huge_row(xf):
    """erf family at |x| >= 1e4 (see the header)."""
    x = mp.mpf(xf)
    a = abs(x)
    sign = 1 if x > 0 else -1
    erfcx_pos = asym_sum(a, True) / (a * mp.sqrt(mp.pi))
    dawsn_pos = asym_sum(a, False) / (2 * a)
    if a <= 1e100:
        close(erfcx_pos, erfcx_exact(a), "erfcx(%r)" % xf)
        close(dawsn_pos, dawsn_exact(a), "dawsn(%r)" % xf)
    return {
        "x": fmt_arg(xf),
        "erf": fmt_val(sign),
        "erfc": "0.0" if x > 0 else fmt_val(2),
        "erfcx": fmt_val(erfcx_pos) if x > 0 else "+inf",
        "erfi": "+inf" if x > 0 else "-inf",
        "dawsn": fmt_val(sign * dawsn_pos),
    }


def log_ndtr_exact(x):
    x = mp.mpf(x)
    if x > 0:
        # log(1 - Q) with Q = erfc(x/sqrt 2)/2: keep the tiny complement
        return mp.log1p(-mp.erfc(x / mp.sqrt(2)) / 2)
    return mp.log(ndtr_exact(x))


def ndtr_tail_row(xf):
    x = mp.mpf(xf)
    if abs(x) < 1e4:
        v = ndtr_exact(x)
        return {"x": fmt_arg(xf), "ndtr": fmt_val(v), "log_ndtr": fmt_val(log_ndtr_exact(x))}
    if x > 0:
        # Q underflows far below the subnormal range
        return {"x": fmt_arg(xf), "ndtr": fmt_val(1), "log_ndtr": "0.0"}
    a = -x
    s = mp.mpf(0)
    term = mp.mpf(1)
    s = mp.mpf(1)
    for n in range(1, ASYM_TERMS):
        term *= -(2 * n - 1) / (a * a)
        s += term
    lv = -a * a / 2 - mp.log(a) - mp.log(2 * mp.pi) / 2 + mp.log(s)
    if a <= 1e100:
        close(lv, log_ndtr_exact(x), "log_ndtr(%r)" % xf)
    return {"x": fmt_arg(xf), "ndtr": "0.0", "log_ndtr": fmt_val(lv)}


def ndtri_exact(p):
    # ndtri(p) = -sqrt(2) * erfcinv(2 p)  (2 p is exact in binary)
    return -mp.sqrt(2) * erfcinv_exact(2 * mp.mpf(p))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    check_version()

    rows_x = []
    for xf in x_grid():
        x = mp.mpf(xf)
        rows_x.append(
            {
                "x": fmt_arg(xf),
                "erf": fmt_val(mp.erf(x)),
                "erfc": fmt_val(mp.erfc(x)),
                "erfcx": fmt_val(erfcx_exact(x)),
                "erfi": fmt_val(mp.erfi(x)),
                "dawsn": fmt_val(dawsn_exact(x)),
            }
        )

    rows_erfinv = [
        {"p": fmt_arg(pf), "erfinv": fmt_val(erfinv_exact(pf))} for pf in erfinv_grid()
    ]
    rows_erfcinv = [
        {"q": fmt_arg(qf), "erfcinv": fmt_val(erfcinv_exact(qf))} for qf in erfcinv_grid()
    ]
    rows_ndtr = []
    for xf in ndtr_grid():
        v = ndtr_exact(xf)
        rows_ndtr.append(
            {"x": fmt_arg(xf), "ndtr": fmt_val(v), "log_ndtr": fmt_val(mp.log(v))}
        )
    rows_ndtri = [{"p": fmt_arg(pf), "ndtri": fmt_val(ndtri_exact(pf))} for pf in ndtri_grid()]
    rows_huge = [huge_row(xf) for xf in x_huge_grid()]
    rows_tail = [ndtr_tail_row(xf) for xf in ndtr_tail_grid()]

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_special_erf.py",
            "library": "mpmath %s" % mpmath.__version__,
            "dps": BASE_DPS,
            "significant_digits": SIG_DIGITS,
            "note": "arguments are repr() of IEEE doubles; values are decimal strings",
        },
        "x_grid": rows_x,
        "erfinv_grid": rows_erfinv,
        "erfcinv_grid": rows_erfcinv,
        "ndtr_grid": rows_ndtr,
        "ndtri_grid": rows_ndtri,
        "x_huge": rows_huge,
        "ndtr_tail": rows_tail,
    }

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    out_dir = os.path.join(root, "scirs2-special", "tests", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "erf_reference.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(
        "wrote %s (%d x, %d erfinv, %d erfcinv, %d ndtr, %d ndtri, %d huge, %d tail)"
        % (
            out_path,
            len(rows_x),
            len(rows_erfinv),
            len(rows_erfcinv),
            len(rows_ndtr),
            len(rows_ndtri),
            len(rows_huge),
            len(rows_tail),
        )
    )


if __name__ == "__main__":
    main()
