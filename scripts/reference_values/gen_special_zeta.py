#!/usr/bin/env python3
# Reference-value generator for the real zeta family of scirs2-special.
#
# Generated with: mpmath 1.3.0 (mp.dps = 40).
#
# Writes scirs2-special/tests/data/zeta_reference.json, consumed by
# scirs2-special/tests/zeta_reference.rs.
#
# Run from anywhere with plain `python3`:
#
#     python3 scripts/reference_values/gen_special_zeta.py
#
# Conventions
# -----------
# * Every argument is an IEEE double, stored with Python's `repr` (shortest
#   round-trip string), so the Rust side parses the bit-identical double and
#   mpmath is evaluated at exactly that binary value (`mp.mpf(float_value)`).
#   This matters near the pole (s = 1 + 1e-10 is not exactly representable)
#   and on the negative axis, where zeta has condition number ~|s| log|s|.
# * Every function value is a decimal string with 25 significant digits
#   (`mp.nstr(v, 25)`), so it parses to the correctly rounded double.  Values
#   outside the double range are still written (e.g. "1.2e+340"); the Rust
#   side parses them to +-inf / 0 and checks accordingly.  Exact zeros are
#   written as "0.0".
# * Output is deterministic: no randomness, sorted keys, fixed formatting.
# * mpmath's Hurwitz zeta (and functions built on it: polygamma, lerchphi,
#   polylog) silently loses digits for large s and q at the default working
#   precision -- e.g. zeta(80, 1000) at dps=40 is wrong in the 9th digit.
#   Every value is therefore computed twice, at BASE_DPS + 20 and at
#   2 * BASE_DPS + 40 working digits, and the generator aborts unless both
#   agree to SIG_DIGITS + 3 digits (`stable`).  Hurwitz values are further
#   computed by an independent Euler-Maclaurin sum (`hurwitz_em`) and
#   cross-checked against mp.zeta(s, q) at CHECK_DPS = 400 working digits.
# * mpmath 1.3.0's zeta(s, a) is itself wrong at the 1e-9 level for
#   s ~ 18..30 with a ~ 180..440, and returns -1e-6 for zeta(2, -1000000.5)
#   (true 9.8696034).  The huge-argument sections therefore never use
#   mp.zeta(s, a) or mp.polygamma: Hurwitz values come from the own
#   Euler-Maclaurin sum (q >= 1e4, s <= 2000) or from a direct sum with a
#   rigorous integral tail bound (s > 2000), and are checked against the
#   independent asymptotic expansion about q (zero direct terms) or, for
#   x < 0, against the reflection formula (exact cot-derivative polynomial).
#
# Sections
# --------
#   zeta_grid      : s, zeta(s)                    (s in -400 .. 1000)
#   zetac_grid     : s, zeta(s) - 1                (s in -60 .. 1000)
#   hurwitz_grid   : s, q, zeta(s, q)              (s > 1, q in 1e-3 .. 1e3)
#   hurwitz_strip  : s, q, zeta(s, q)              (0 <= s < 1, q > 0)
#   hurwitz_negs   : s, q, zeta(s, q)              (s < 0, q > 0)
#   hurwitz_negq   : s, q, zeta(s, q), scale       (integer s > 1, q < 0;
#                    scale = |sum_{k<m} (q+k)^-s| + zeta(s, q+m), the size of
#                    the two parts of the shift formula)
#   eta_grid       : s, eta(s)                     (Dirichlet eta)
#   polygamma_grid : n, x, psi^(n)(x)              (n >= 1, x real, not a pole)
#   zetac_big      : s, zeta(s) - 1                (s from 1100 to 1e300: the
#                    value underflows; guards against the s/pi-term loop)
#   hurwitz_huge_q : s, q, zeta(s, q)              (q from 1e4 to 1e300, where
#                    q^-s underflows but zeta(s, q) ~ q^(1-s)/(s-1) does not)
#   hurwitz_huge_s : s, q, zeta(s, q)              (s from 200 to 1e300)
#   polygamma_big  : n, x, psi^(n)(x)              (x up to 1e300, n up to 500,
#                    values beyond the double range included; x < 0 down to
#                    -5000.5)
#   polylog_grid   : s, x, Li_s(x)                 (real s, -1 <= x <= 1)
#   polylog_neg    : s, x, Li_s(x), scale          (s <= -6, -1 < x < 0; scale =
#                    |Li_s(x)| + |Li_{s-1}(x)|, the conditioning in x; mpmath's
#                    polylog is wrong here at 50 digits (Li_-100(-0.5) by a
#                    factor -1.7e13), so integer s use the exact Eulerian
#                    polynomial in rational arithmetic and non-integer s
#                    mp.polylog with 100 guard digits, checked against the series
#                    2 Gamma(1-s) Re sum_j (ln(1/|x|) - i pi (2j+1))^(s-1))
#   lerch_grid     : z, s, a, Phi(z, s, a)         (real, |z| <= 1, a > 0)
#   zeta_complex   : re, im, zeta_re, zeta_im      (complex s)

import json
import math
import os

import mpmath
from mpmath import mp

EXPECTED_MPMATH = "1.3.0"
BASE_DPS = 40
SIG_DIGITS = 25
CHECK_DPS = 400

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
    v = mp.mpf(v)
    if v == 0:
        return "0.0"
    return mp.nstr(v, SIG_DIGITS, min_fixed=1, max_fixed=0)


def uniq_sorted(values):
    return sorted(set(float(v) for v in values))


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------


def zeta_s_grid():
    s = []
    # every integer in -170 .. 60 except the pole
    s += [k for k in range(-170, 61) if k != 1]
    # non-integers on the negative axis
    s += [-170.0 + 0.73 * k for k in range(0, 233)]
    # just beyond the double range on the negative axis (overflow to +-inf)
    s += [-171.5, -175.25, -200.5, -230.0 + 0.5, -250.25, -260.5, -262.5]
    s += [-265.5, -270.5, -300.5, -400.5]
    # tiny offsets from the trivial zeros
    for z in [-2.0, -4.0, -20.0, -100.0]:
        s += [z + 1e-8, z - 1e-8, z + 1e-3, z - 1e-3]
    # around 0 and inside the critical strip
    s += [-1e-3, -1e-5, -1e-10, -1e-15, 0.0, 1e-15, 1e-10, 1e-5, 1e-3]
    s += [0.05 * k for k in range(1, 20)] + [0.5, 0.123456789, 0.987654321]
    # around the pole s = 1 on both sides
    for k in range(1, 11):
        s += [1.0 + 10.0 ** (-k), 1.0 - 10.0 ** (-k)]
    s += [math.nextafter(1.0, 2.0), math.nextafter(1.0, 0.0)]
    s += [1.0 + 2.0 ** -30, 1.0 - 2.0 ** -30]
    # s > 1 non-integers
    s += [1.0 + 0.137 * k for k in range(1, 440)]
    s += [61.5, 64.0, 70.0, 80.0, 100.0, 127.5, 200.0, 500.0, 1000.0]
    return uniq_sorted(s)


def zetac_s_grid():
    s = [x for x in zeta_s_grid() if -60.0 <= x <= 60.0]
    s += [60.0 + 2.5 * k for k in range(1, 377)]  # 62.5 ... 1000
    s += [1023.5, 1050.0]
    return uniq_sorted(s)


HURWITZ_S = [
    1.0 + 1e-8, 1.0001, 1.01, 1.1, 1.5, 2.0, 2.5, 3.0, 3.7, 5.0, 7.25, 10.0,
    15.0, 20.0, 30.0, 50.0, 80.0, 100.0,
]
HURWITZ_Q = [
    1e-3, 0.01, 0.1, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.3, 7.5, 10.0,
    33.3, 100.0, 250.5, 1000.0,
]
HURWITZ_STRIP_S = [0.0, 1e-10, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0 - 1e-8]
HURWITZ_STRIP_Q = [1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 7.5, 33.3, 1000.0]


def eta_s_grid():
    s = [k for k in range(-60, 61)]
    s += [-59.5 + 1.25 * k for k in range(0, 96)]
    s += [1.0 + 1e-8, 1.0 - 1e-8, 1.0 + 1e-3, 1.0 - 1e-3, 0.5, 1e-10, -1e-10]
    return uniq_sorted(s)


HURWITZ_NEGS_S = [-0.5, -1.0, -2.0, -2.5, -7.25, -20.0]
HURWITZ_NEGS_Q = [0.25, 0.5, 1.0, 2.0, 7.5]
HURWITZ_NEGQ_S = [2.0, 3.0, 4.0, 5.0, 8.0, 21.0]
HURWITZ_NEGQ_Q = [-0.999, -0.5, -1.5, -2.3, -10.7, -100.25]

POLYGAMMA_N = [1, 2, 3, 4, 5, 8, 10, 15, 30, 60, 100, 150, 171, 200]
POLYGAMMA_X = [
    1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 3.3, 5.0, 10.0, 19.9, 20.1, 30.0, 100.0,
    1000.0, -0.5, -1.5, -2.3, -10.7, -0.001, -3.999,
]

POLYLOG_S = [
    -3.0, -2.0, -1.0, -0.5, -1.5, 0.0, 0.5, 1.0 - 1e-6, 1.0, 1.0 + 1e-6, 1.5,
    2.0 - 1e-3, 2.0, 2.0 + 1e-8, 2.5, 3.0 - 0.04, 3.0, 4.0, 4.0 + 0.03, 5.0,
    7.9, 8.5, 10.0, 20.0,
]
POLYLOG_X = [
    -1.0, -0.9, -0.75, -0.5, -0.1, 0.0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.9, 0.99,
    0.999, 1.0,
]

ZETAC_BIG_S = [
    1100.0, 1500.0, 1e4, 1e5, 1e7, 1e8, 1e9, 1e10, 1.35e10, 1e11, 1e15, 1e50,
    1e100, 1e200, 1e300, 1.7976931348623157e308,
]
HURWITZ_HUGE_Q_S = [1.0 + 1e-8, 1.1, 1.5, 2.0, 3.7, 10.0, 30.0, 100.0]
HURWITZ_HUGE_Q_Q = [
    1e4, 1e5, 1e10, 1e50, 1e100, 1e150, 1e162, 1e200, 1e216, 1e250, 1e295,
    1e300, 1.7e308,
]
HURWITZ_HUGE_S_S = [200.0, 1000.0, 1e4, 1e5, 1e7, 1e8, 1e9, 1e10, 1e100, 1e300]
HURWITZ_HUGE_S_Q = [1e-3, 0.5, 0.999, 1.5, 2.0, 3.0, 10.0, 100.0, 1e4]

POLYGAMMA_BIG_N = [1, 2, 3, 5, 10, 20, 30, 60, 100, 171, 200, 300, 500]
POLYGAMMA_BIG_X = [
    2.5, 5.0, 20.0, 50.0, 200.0, 500.0, 2000.0, 1e4, 1e5, 1e8, 1e9, 1e13, 1e25,
    1e45, 1e90, 1e125, 1e131, 1e140, 1e200, 1e300, 1.7e308,
]
POLYGAMMA_BIG_NEG = [(1, -1000.25), (2, -1000.25), (3, -1000.25), (5, -1000.25),
                     (1, -5000.5), (2, -5000.5), (4, -5000.5), (2, -100.5),
                     (7, -100.5), (171, -100.5), (200, -100.5), (300, -50.5)]

POLYLOG_NEG_S = [-6.0, -8.0, -10.0, -15.0, -20.0, -30.0, -50.0, -80.0, -100.0,
                 -6.5, -20.25, -50.5]
POLYLOG_NEG_X = [-0.999999, -0.99, -0.9, -0.7, -0.5, -0.3, -0.1, -0.01, -1e-5]

LERCH_Z = [-1.0, -0.5, 0.0, 0.5, 0.9, 1.0]
LERCH_S = [1.0, 2.0, 3.5]
LERCH_A = [0.5, 1.0, 2.5]

ZETA_COMPLEX = [
    (2.0, 3.0), (0.5, 14.134725141734694), (0.5, 10.0), (0.5, 1.0),
    (1.5, 0.5), (3.0, -1.0), (-1.0, 2.0), (-2.5, 5.0), (10.0, 20.0),
    (0.25, 30.0),
]


# ---------------------------------------------------------------------------
# Exact (high-precision) evaluations
# ---------------------------------------------------------------------------


def stable(fn, *args):
    """Evaluate fn(*args) at two working precisions and insist they agree."""
    with mp.workdps(BASE_DPS + 20):
        lo = fn(*args)
    with mp.workdps(2 * BASE_DPS + 40):
        hi = fn(*args)
        if lo is None or hi is None:
            if lo is not None or hi is not None:
                raise ValueError("inconsistent None for %r%r" % (fn.__name__, args))
            return None
        if hi == 0:
            if lo != 0:
                raise ValueError("unstable zero for %s%r" % (fn.__name__, args))
            return hi
        if abs(lo - hi) > abs(hi) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
            raise ValueError(
                "%s%r not stable: %s vs %s"
                % (fn.__name__, args, mp.nstr(lo, 30), mp.nstr(hi, 30))
            )
        return +hi


def hurwitz_em(s, q):
    """Independent Euler-Maclaurin evaluation of zeta(s, q), q > 0."""
    s = mp.mpf(s)
    q = mp.mpf(q)
    n = int(max(30, abs(s) + 30))
    total = mp.fsum((q + k) ** (-s) for k in range(n))
    w = q + n
    total += w ** (1 - s) / (s - 1) + w ** (-s) / 2
    for j in range(1, 40):
        total += (
            mp.bernoulli(2 * j) / mp.factorial(2 * j) * mp.rf(s, 2 * j - 1)
            * w ** (-s - 2 * j + 1)
        )
    return total


def hurwitz_direct(s, q):
    """zeta(s, q) for large s by direct summation with a rigorous tail bound:
    sum_{k >= K} (q+k)^-s <= (q+K-1)^(1-s)/(s-1)."""
    s = mp.mpf(s)
    q = mp.mpf(q)
    eps = mp.mpf(10) ** (-(mp.dps + 5))
    total = mp.mpf(0)
    k = 0
    while True:
        total += (q + k) ** (-s)
        k += 1
        if (q + k - 1) ** (1 - s) / (s - 1) <= total * eps:
            return total
        if k > 100000:
            raise ValueError("hurwitz_direct(%r, %r) did not converge" % (s, q))


def hurwitz_asymptotic(s, q):
    """Asymptotic expansion of zeta(s, q) about q (no direct terms); only
    meaningful for q >> s.  Used as an independent check of the EM sum."""
    s = mp.mpf(s)
    q = mp.mpf(q)
    total = q ** (1 - s) / (s - 1) + q ** (-s) / 2
    for j in range(1, 30):
        total += (
            mp.bernoulli(2 * j) / mp.factorial(2 * j) * mp.rf(s, 2 * j - 1)
            * q ** (-s - 2 * j + 1)
        )
    return total


def hurwitz_big(s, q):
    """zeta(s, q), q > 0, for the huge-argument sections (never mp.zeta)."""
    s = mp.mpf(s)
    q = mp.mpf(q)
    if s > 2000:
        return hurwitz_direct(s, q)
    v = hurwitz_em(s, q)
    if q >= 1000 * (s + 1):
        check = hurwitz_asymptotic(s, q)
        if abs(check - v) > abs(v) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
            raise ValueError("hurwitz_big(%r, %r): EM and asymptotic disagree" % (s, q))
    return v


def cot_derivative(n, c):
    """P_n(c) with d^n/du^n cot u = P_n(cot u): P_0 = c,
    P_{k+1}(c) = -(1 + c^2) P_k'(c); exact integer coefficients."""
    coeffs = [0, 1]  # coefficients of c^0, c^1, ...
    for _ in range(n):
        nxt = [0] * (len(coeffs) + 1)
        for j in range(1, len(coeffs)):
            d = j * coeffs[j]
            nxt[j - 1] -= d
            nxt[j + 1] -= d
        coeffs = nxt
    total = mp.mpf(0)
    for a in reversed(coeffs):
        total = total * c + a
    return total


def polygamma_big_exact(n, x):
    """psi^(n)(x) = (-1)^(n+1) n! zeta(n+1, x) for the huge-argument section;
    x < 0 by the shift formula, checked against the reflection formula
    (with the cot derivative from its exact polynomial, not mp.diff)."""
    x = mp.mpf(x)
    sign = (-1) ** (n + 1)
    if x > 0:
        return sign * mp.factorial(n) * hurwitz_big(n + 1, x)
    # the shift formula cancels by up to ~(n+1) log10(2|x|) digits (e.g. the
    # pole terms (+-1/2)^-(n+1) against a tiny result at even n, x = -k-1/2)
    guard = 50 + int((n + 1) * mp.log10(2 * abs(x) + 2))
    with mp.workdps(mp.dps + guard):
        m = int(mp.ceil(-x))
        finite = mp.fsum((x + k) ** (-(n + 1)) for k in range(m))
        v = sign * mp.factorial(n) * (finite + hurwitz_big(n + 1, x + m))
        # reflection: psi^(n)(x) = (-1)^n psi^(n)(1-x) - pi d^n/dx^n cot(pi x)
        refl = (-1) ** n * sign * mp.factorial(n) * hurwitz_big(n + 1, 1 - x)
        refl -= mp.pi ** (n + 1) * cot_derivative(n, mp.cot(mp.pi * x))
        if abs(refl - v) > abs(v) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
            raise ValueError("polygamma_big(%r, %r): shift and reflection disagree" % (n, x))
    return +v


def zeta_exact(s):
    s = mp.mpf(s)
    if s == 1:
        raise ValueError("pole")
    if s < 0 and s == mp.floor(s) and int(s) % 2 == 0:
        return mp.mpf(0)
    return mp.zeta(s)


def zetac_exact(s):
    s = mp.mpf(s)
    if s > 30:
        # sum_{n >= 2} n^-s directly: no cancellation against 1
        total = mp.mpf(0)
        n = 2
        while True:
            term = mp.mpf(n) ** (-s)
            total += term
            if term < total * mp.mpf(10) ** (-(BASE_DPS + 5)):
                break
            n += 1
        return total
    return zeta_exact(s) - 1


def hurwitz_exact(s, q):
    """zeta(s, q) for q > 0 by Euler-Maclaurin, cross-checked against mpmath."""
    v = hurwitz_em(s, q)
    if mp.dps <= BASE_DPS + 20:
        # cross-check once (in the low-precision pass of `stable`); mpmath
        # needs a few hundred working digits for large s and q
        with mp.workdps(CHECK_DPS):
            check = mp.zeta(mp.mpf(s), mp.mpf(q))
        if abs(check - v) > abs(v) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
            raise ValueError("hurwitz(%r, %r): mpmath and EM disagree" % (s, q))
    return v


def hurwitz_any(s, q):
    """zeta(s, q) for real q != 0, -1, ... and integer s > 1 when q < 0."""
    q = mp.mpf(q)
    if q > 0:
        return hurwitz_exact(s, q)
    # the two parts of the shift formula can cancel catastrophically (e.g.
    # polygamma(60, -1.5) loses ~43 digits): work with plenty of guard digits
    with mp.workdps(mp.dps + 150):
        m = int(mp.ceil(-q))
        v = mp.fsum((q + k) ** (-mp.mpf(s)) for k in range(m)) + hurwitz_exact(s, q + m)
    return +v


def negs_exact(s, q):
    return mp.zeta(mp.mpf(s), mp.mpf(q))


def negq_exact(s, q):
    """(zeta(s, q), scale) for integer s > 1 and q < 0 (shift formula)."""
    q = mp.mpf(q)
    with mp.workdps(mp.dps + 150):
        m = int(mp.ceil(-q))
        finite = mp.fsum((q + k) ** (-mp.mpf(s)) for k in range(m))
        tail = hurwitz_exact(s, q + m)
        v = finite + tail
        scale = abs(finite) + abs(tail)
    return +v, +scale


def stable_pair(fn, *args):
    v = stable(lambda *a: fn(*a)[0], *args)
    scale = stable(lambda *a: fn(*a)[1], *args)
    return v, scale


def eta_exact(s):
    s = mp.mpf(s)
    if s == 1:
        return mp.log(2)
    return mp.altzeta(s)


def polygamma_exact(n, x):
    # psi^(n)(x) = (-1)^(n+1) n! zeta(n+1, x); mp.polygamma goes through the
    # same (precision-fragile) Hurwitz code, so use the checked Hurwitz value
    v = (-1) ** (n + 1) * mp.factorial(n) * hurwitz_any(n + 1, x)
    if mp.dps > BASE_DPS + 20:
        return v
    with mp.workdps(CHECK_DPS):
        check = mp.polygamma(n, mp.mpf(x))
    if abs(check - v) > abs(v) * mp.mpf(10) ** (-(SIG_DIGITS + 3)):
        raise ValueError("polygamma(%r, %r): mpmath and Hurwitz disagree" % (n, x))
    return v


def polylog_exact(s, x):
    s = mp.mpf(s)
    x = mp.mpf(x)
    if x == 1:
        if s <= 1:
            return None
        return mp.zeta(s)
    if x == 0:
        return mp.mpf(0)
    v = mp.polylog(s, x)
    if isinstance(v, mp.mpc):
        if abs(v.imag) > abs(v) * mp.mpf(10) ** (-(BASE_DPS - 5)):
            raise ValueError("complex polylog")
        v = v.real
    return v


def polylog_neg_exact(s, x):
    """Li_s(x), s <= -6, -1 < x < 0, without mp.polylog (see header)."""
    xf = mp.mpf(x)
    if s == int(s):
        from fractions import Fraction
        n = -int(s)
        # Eulerian numbers A(n, m) in exact integers
        row = [1]
        for k in range(2, n + 1):
            row = [(m + 1) * (row[m] if m < len(row) else 0)
                   + (k - m) * (row[m - 1] if 1 <= m <= len(row) else 0)
                   for m in range(k)]
        xq = Fraction(float(x))  # the exact binary value of x
        poly = Fraction(0)
        for c in reversed(row):
            poly = poly * xq + c
        v = xq * poly / (1 - xq) ** (n + 1)
        return mp.mpf(v.numerator) / v.denominator
    # mp.polylog with 100 guard digits (`stable` runs this at two
    # precisions, which is what exposes mpmath's low-precision failure)
    with mp.workdps(mp.dps + 100):
        v = mp.re(mp.polylog(mp.mpf(s), xf))
    # independent check: Li_s(x) = 2 Gamma(1-s) Re sum_j (l - i pi (2j+1))^(s-1)
    # (at BASE_DPS + 20 digits; the oscillating terms cancel, so the check is
    # made against the size of the leading term, to 1e-25 of it)
    with mp.workdps(BASE_DPS + 20):
        ell = -mp.log(-xf)
        lead = 2 * mp.gamma(1 - mp.mpf(s)) * abs(mp.mpc(ell, mp.pi)) ** (mp.mpf(s) - 1)
        check = 2 * mp.gamma(1 - mp.mpf(s)) * mp.nsum(
            lambda j: mp.re(mp.mpc(ell, -mp.pi * (2 * j + 1)) ** (mp.mpf(s) - 1)), [0, mp.inf]
        )
    if abs(check - v) > max(abs(v), lead) * mp.mpf(10) ** (-SIG_DIGITS):
        raise ValueError("polylog_neg(%r, %r): methods disagree" % (s, x))
    return +v


def lerch_exact(z, s, a):
    z = mp.mpf(z)
    s = mp.mpf(s)
    a = mp.mpf(a)
    if z == 1 and s <= 1:
        return None
    if z == 0:
        return a ** (-s)
    v = mp.lerchphi(z, s, a)
    if isinstance(v, mp.mpc):
        v = v.real
    return v


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def main():
    check_version()
    doc = {}

    doc["zeta_grid"] = [
        {"s": fmt_arg(s), "zeta": fmt_val(stable(zeta_exact, s))} for s in zeta_s_grid()
    ]
    doc["zetac_grid"] = [
        {"s": fmt_arg(s), "zetac": fmt_val(stable(zetac_exact, s))} for s in zetac_s_grid()
    ]
    doc["hurwitz_grid"] = [
        {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(stable(hurwitz_exact, s, q))}
        for s in HURWITZ_S
        for q in HURWITZ_Q
    ]
    doc["hurwitz_strip"] = [
        {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(stable(hurwitz_exact, s, q))}
        for s in HURWITZ_STRIP_S
        for q in HURWITZ_STRIP_Q
    ]
    doc["hurwitz_negs"] = [
        {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(stable(negs_exact, s, q))}
        for s in HURWITZ_NEGS_S
        for q in HURWITZ_NEGS_Q
    ]
    rows = []
    for s in HURWITZ_NEGQ_S:
        for q in HURWITZ_NEGQ_Q:
            v, scale = stable_pair(negq_exact, s, q)
            rows.append(
                {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(v), "scale": fmt_val(scale)}
            )
    doc["hurwitz_negq"] = rows
    doc["eta_grid"] = [
        {"s": fmt_arg(s), "eta": fmt_val(stable(eta_exact, s))} for s in eta_s_grid()
    ]
    doc["polygamma_grid"] = [
        {"n": str(n), "x": fmt_arg(x), "psi": fmt_val(stable(polygamma_exact, n, x))}
        for n in POLYGAMMA_N
        for x in POLYGAMMA_X
    ]
    doc["zetac_big"] = [
        {"s": fmt_arg(s), "zetac": fmt_val(stable(zetac_exact, s))} for s in ZETAC_BIG_S
    ]
    doc["hurwitz_huge_q"] = [
        {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(stable(hurwitz_big, s, q))}
        for s in HURWITZ_HUGE_Q_S
        for q in HURWITZ_HUGE_Q_Q
    ]
    doc["hurwitz_huge_s"] = [
        {"s": fmt_arg(s), "q": fmt_arg(q), "zeta": fmt_val(stable(hurwitz_big, s, q))}
        for s in HURWITZ_HUGE_S_S
        for q in HURWITZ_HUGE_S_Q
    ]
    pairs = [(n, x) for n in POLYGAMMA_BIG_N for x in POLYGAMMA_BIG_X] + POLYGAMMA_BIG_NEG
    doc["polygamma_big"] = [
        {"n": str(n), "x": fmt_arg(x), "psi": fmt_val(stable(polygamma_big_exact, n, x))}
        for n, x in pairs
    ]
    rows = []
    for s in POLYLOG_S:
        for x in POLYLOG_X:
            v = stable(polylog_exact, s, x)
            if v is not None:
                rows.append({"s": fmt_arg(s), "x": fmt_arg(x), "li": fmt_val(v)})
    doc["polylog_grid"] = rows
    rows = []
    for s in POLYLOG_NEG_S:
        for x in POLYLOG_NEG_X:
            v = stable(polylog_neg_exact, s, x)
            # d Li_s / dx = Li_{s-1}(x) / x: a relative change d of x moves
            # Li_s by d * |Li_{s-1}(x)|, so |Li_s| + |Li_{s-1}| is the scale
            # against which the error is measured (Li_s has real zeros here,
            # e.g. Li_{-2k}(x) -> -eta(-2k) = 0 as x -> -1)
            scale = abs(v) + abs(stable(polylog_neg_exact, s - 1, x))
            rows.append({"s": fmt_arg(s), "x": fmt_arg(x), "li": fmt_val(v), "scale": fmt_val(scale)})
    doc["polylog_neg"] = rows
    rows = []
    for z in LERCH_Z:
        for s in LERCH_S:
            for a in LERCH_A:
                v = stable(lerch_exact, z, s, a)
                if v is not None:
                    rows.append(
                        {
                            "z": fmt_arg(z),
                            "s": fmt_arg(s),
                            "a": fmt_arg(a),
                            "phi": fmt_val(v),
                        }
                    )
    doc["lerch_grid"] = rows
    rows = []
    for re, im in ZETA_COMPLEX:
        v = stable(lambda a, b: mp.zeta(mp.mpc(a, b)), re, im)
        rows.append(
            {
                "re": fmt_arg(re),
                "im": fmt_arg(im),
                "zeta_re": fmt_val(v.real),
                "zeta_im": fmt_val(v.imag),
            }
        )
    doc["zeta_complex"] = rows

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(
        here, "..", "..", "scirs2-special", "tests", "data", "zeta_reference.json"
    )
    out = os.path.normpath(out)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("wrote %s (%d bytes)" % (out, os.path.getsize(out)))


if __name__ == "__main__":
    main()
