#!/usr/bin/env python3
# Reference-value generator for the real gamma family of scirs2-special.
#
# Generated with: mpmath 1.3.0 (mp.dps = 40; every value is evaluated with
# mp.workdps(WORK_DPS) and then rounded to SIG_DIGITS significant digits, so
# that the cancellation of lgamma near its zeros at x = 1, 2 and of the
# reflection formulas near the poles never eats into the stored digits).
#
# Writes scirs2-special/tests/data/gamma_reference.json, consumed by
# scirs2-special/tests/gamma_reference.rs.
#
# Run from anywhere with plain `python3`:
#
#     python3 scripts/reference_values/gen_special_gamma.py
#
# Conventions
# -----------
# * Every argument is an IEEE double, stored with Python's `repr` (shortest
#   round-trip string), so the Rust side parses the bit-identical double, and
#   mpmath is evaluated at exactly that binary value (`mp.mpf(float_value)`).
#   This matters: Γ near x = 171 has condition number x ψ(x) ~ 880 and Γ near
#   a pole -n + ε has condition number ~ n / ε.
# * Every function value is a decimal string with SIG_DIGITS significant
#   digits (`mp.nstr`), so it parses to the correctly rounded double.  Values
#   outside the double range are still written (e.g. "1.2e+340"); the Rust
#   side parses them to +-inf / 0 and checks accordingly.
# * gammaln is log|Γ(x)| (the SciPy `gammaln` convention), also for x < 0.
# * Output is deterministic: no randomness, sorted keys, fixed formatting.
#
# Sections
# --------
#   x_grid    : x, gamma, gammaln, rgamma, digamma      (f64 arguments)
#   f32_grid  : x, gamma, gammaln, digamma               (arguments exact in f32)
#   beta_grid : a, b, beta, betaln
#   beta_general : a, b, beta, betaln   (a or b <= 0, or subnormal: negative
#                  non-integers, a + b at a pole of Gamma (B = 0), the integer
#                  poles with SciPy's (Cephes) conventions -- see beta_general_exact)
#   complex_grid : re, im, gamma_re, gamma_im, loggamma_re, loggamma_im,
#                  digamma_re, digamma_im (principal branch of log Γ as in
#                  mpmath / SciPy `loggamma`)

import json
import math
import os
import struct

import mpmath
from mpmath import mp

EXPECTED_MPMATH = "1.3.0"
BASE_DPS = 40
WORK_DPS = 80
SIG_DIGITS = 21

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


def f32_exact(v):
    return struct.unpack("f", struct.pack("f", v))[0] == v


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

LGAMMA_ZERO_NEIGHBOURS = [1e-15, 1e-12, 1e-10, 1e-8, 1e-5, 1e-3]
DIGAMMA_ROOT = 1.4616321449683623


def x_grid():
    xs = [1e-300, 1e-200, 1e-100, 1e-20, 1e-17, 1e-15, 1e-10, 1e-8, 1e-5]
    xs += [1e-3, 0.01, 0.05]
    # 0.1 ... 5.0 in steps of 0.1
    xs += [round(0.1 * k, 10) for k in range(1, 51)]
    # neighbourhoods of the zeros of lgamma (x = 1, 2) and of digamma
    for c in [1.0, 2.0]:
        for d in LGAMMA_ZERO_NEIGHBOURS:
            xs += [c - d, c + d]
    xs += [math.nextafter(1.0, 0.0), math.nextafter(1.0, 2.0)]
    xs += [math.nextafter(2.0, 0.0), math.nextafter(2.0, 3.0)]
    for d in [0.0, 1e-12, 1e-8, 1e-4, 1e-2]:
        xs += [DIGAMMA_ROOT - d, DIGAMMA_ROOT + d]
    # all integers 1 ... 171 and all half-integers 0.5 ... 170.5
    xs += [float(n) for n in range(1, 172)]
    xs += [n + 0.5 for n in range(0, 171)]
    # moderate irregular values
    xs += [5.75, 7.3, 9.99, 12.34, 17.77, 23.5, 31.4159, 44.4, 57.2, 66.6]
    xs += [77.7, 88.8, 99.9]
    # dense sweep over [100, 171.6], step 0.1, offset so that it avoids
    # integers and half-integers (those are covered above)
    xs += [round(100.03 + 0.1 * k, 10) for k in range(0, 716)]
    # around the overflow threshold x = 171.6243769563027...
    xs += [171.6, 171.62, 171.624, 171.6243, 171.63, 172.0, 200.0]
    # huge arguments (gamma overflows, gammaln / digamma finite)
    xs += [1e3, 1e5, 1e10, 1e15, 1e100, 1e300]
    # negative non-integers
    xs += [-round(0.1 * k, 10) for k in range(1, 51) if k % 10 != 0]
    xs += [-(n + 0.5) for n in range(0, 171)]
    xs += [-2.4570247, -2.7476826, -3.1, -7.25, -10.3, -33.3, -50.7, -99.9]
    xs += [-100.2, -123.456, -150.9, -169.7, -170.3, -171.2, -175.5, -177.7]
    xs += [-180.3, -185.25, -190.5]
    # close to the poles 0, -1, -2, ...
    for n in [0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 170]:
        for d in [1e-5, 1e-10]:
            xs += [-n + d, -n - d]
    return uniq_sorted([x for x in xs if x != 0.0])


def f32_grid():
    xs = [0.015625 * k for k in range(1, 2241, 13)]
    xs += [-0.015625 * k for k in range(1, 2689, 23) if k % 64 != 0]
    xs += [2.0 ** -20, 2.0 ** -40, 2.0 ** -100, 34.5, 35.0, 35.03125]
    out = []
    for x in uniq_sorted(xs):
        if not f32_exact(x):
            raise ValueError("not exact in f32: %r" % x)
        out.append(x)
    return out


def beta_grid():
    pairs = [
        (1e-300, 1.0),
        (1e-200, 1e-200),
        (1e-10, 1e-10),
        (1e-5, 1e-5),
        (1e-5, 1.0),
        (1e-5, 1e5),
        (0.1, 0.2),
        (0.5, 0.5),
        (0.5, 1.5),
        (1.0, 1.0),
        (1.0, 2.0),
        (2.0, 3.0),
        (2.5, 3.5),
        (3.0, 7.0),
        (4.25, 0.75),
        (5.0, 1e-10),
        (10.0, 0.1),
        (10.0, 15.0),
        (20.0, 30.0),
        (30.0, 40.0),
        (50.5, 60.25),
        (60.0, 110.0),
        (85.5, 85.5),
        (100.0, 100.0),
        (0.3, 170.9),
        (171.0, 171.0),
        (200.0, 200.0),
        (500.0, 1.5),
        (500.0, 500.0),
        (1e3, 1e3),
        (1e3, 2.0),
        (1e4, 3.25),
        (1e5, 0.5),
        (1e5, 1e5),
        (1e8, 0.5),
        (1e10, 2.5),
        (1e15, 1e-3),
        (1e300, 1e-300),
        (12.75, 1234.5),
        (0.75, 333.0),
    ]
    out = []
    for a, b in pairs:
        out.append((float(a), float(b)))
        if a != b:
            out.append((float(b), float(a)))
    return sorted(set(out))


def beta_general_grid():
    pairs = [
        # subnormal / tiny positive arguments (overflow to +inf, finite betaln)
        (1e-310, 1e-310), (5e-324, 5e-324), (1e-310, 1.0), (5e-324, 2.5),
        (1e-320, 1e-300), (1e-309, 0.5), (2.2250738585072014e-308, 3.0),
        # zero arguments
        (0.0, 2.0), (0.0, 0.5), (0.0, 0.0), (0.0, -3.0), (0.0, -2.5),
        # negative non-integers with a + b > 0
        (-0.5, 2.0), (-0.5, 1.5), (-1.5, 0.7), (-1e-5, 3.0), (-1e-300, 1.0),
        (-0.25, 0.75), (-2.5, 7.25), (-3.7, 10.0), (-10.3, 33.3), (-0.5, 1e10),
        (-0.5, 1e300), (-2.5, 1e5), (-100.3, 150.2), (-170.5, 200.25),
        (-0.999, 1.0), (-7.25, 7.5), (-1e-10, 1e-5),
        # negative non-integer, a + b < 0
        (-2.5, 0.7), (-3.7, 1.2), (-10.3, 5.6), (-50.7, 20.1), (-100.3, 50.2),
        (-170.5, 1.25), (-0.5, 1e-5),
        # both negative non-integers
        (-0.5, -0.25), (-1.5, -0.7), (-2.5, -3.7), (-10.3, -5.6),
        (-150.5, -20.25), (-1e-5, -0.3),
        # a + b a non-positive integer (zero of 1/Gamma(a + b)): B = 0
        (-0.5, -0.5), (-2.5, 2.5), (-1.25, 0.25), (-3.5, 1.5), (-0.75, -1.25),
        # a + b very close to a pole
        (-2.5, 2.5000000001), (-0.5, -0.4999999999),
        # non-positive integer arguments (SciPy conventions)
        (-2.0, 0.5), (-2.0, 3.0), (-3.0, 2.0), (-5.0, 3.0), (-5.0, 5.0),
        (-5.0, 6.0), (-1.0, 1.0), (-2.0, -3.0), (-2.0, -0.5), (-4.0, 2.5),
        (-10.0, 4.0), (-100.0, 7.0), (-1.0, -0.5),
    ]
    out = []
    for a, b in pairs:
        out.append((float(a), float(b)))
        if a != b:
            out.append((float(b), float(a)))
    return sorted(set(out))


def complex_grid():
    res = [-7.3, -3.7, -1.5, -0.4, 0.3, 1.0, 2.5, 7.2, 30.5, 150.3]
    ims = [0.0, 0.5, 1.0, 3.0, 10.0, -2.0]
    return [(r, i) for r in res for i in ims]


# ---------------------------------------------------------------------------
# Exact evaluations
# ---------------------------------------------------------------------------


def gamma_exact(x):
    return mp.gamma(mp.mpf(x))


def gammaln_exact(x):
    x = mp.mpf(x)
    if x > 0:
        return mp.loggamma(x)
    return mp.re(mp.loggamma(x))


def x_row(xf):
    with mp.workdps(WORK_DPS):
        x = mp.mpf(xf)
        g = gamma_exact(x)
        lg = gammaln_exact(x)
        rg = mp.rgamma(x)
        dg = mp.digamma(x)
        # self-check: |gamma| and exp(gammaln) agree
        if abs(mp.log(abs(g)) - lg) > mp.mpf(10) ** (-(BASE_DPS - 5)) * max(1, abs(lg)):
            raise AssertionError("gamma/gammaln mismatch at %r" % xf)
        return {
            "x": fmt_arg(xf),
            "gamma": fmt_val(g),
            "gammaln": fmt_val(lg),
            "rgamma": fmt_val(rg),
            "digamma": fmt_val(dg),
        }


def f32_row(xf):
    with mp.workdps(WORK_DPS):
        x = mp.mpf(xf)
        return {
            "x": fmt_arg(xf),
            "gamma": fmt_val(gamma_exact(x)),
            "gammaln": fmt_val(gammaln_exact(x)),
            "digamma": fmt_val(mp.digamma(x)),
        }


def beta_row(af, bf):
    # a + b must be formed exactly: widen the working precision by the
    # decimal spread of the two arguments (e.g. 1e300 + 1e-300).
    spread = int(abs(math.log10(af) - math.log10(bf))) + 1
    with mp.workdps(WORK_DPS + spread):
        a = mp.mpf(af)
        b = mp.mpf(bf)
        lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
        return {
            "a": fmt_arg(af),
            "b": fmt_arg(bf),
            "beta": fmt_val(mp.exp(lb)),
            "betaln": fmt_val(lb),
        }


def is_nonpos_int(v):
    return v <= 0 and v == math.floor(v)


def beta_general_exact(af, bf):
    """(B, ln|B|) following SciPy / Cephes `beta` and `betaln`:
    * a (checked first) or b a non-positive integer n: if the other argument
      m is an integer with 1 - n - m > 0, B = (-1)^m B(1 - n - m, m) (for
      m <= 0 that is again a pole, i.e. +-inf); otherwise +inf;
    * everywhere else B = Gamma(a) Gamma(b) / Gamma(a + b), which is 0 when
      a + b is a non-positive integer (ln|B| = -inf)."""
    if is_nonpos_int(af) or is_nonpos_int(bf):
        n, m = (af, bf) if is_nonpos_int(af) else (bf, af)
        if m == math.floor(m) and 1 - n - m > 0:
            sign = 1 if int(m) % 2 == 0 else -1
            if m > 0:
                b, lb = beta_general_exact(1 - n - m, m)
                return sign * b, lb
            return sign * mp.inf, mp.inf
        return mp.inf, mp.inf
    spread = int(abs(math.log10(abs(af)) - math.log10(abs(bf)))) + 1
    with mp.workdps(WORK_DPS + spread):
        a = mp.mpf(af)
        b = mp.mpf(bf)
        c = a + b
        if c <= 0 and c == mp.floor(c):
            sign = mp.sign(mp.gamma(a) * mp.gamma(b))
            return sign * mp.mpf(0), -mp.inf
        lb = mp.re(mp.loggamma(a)) + mp.re(mp.loggamma(b)) - mp.re(mp.loggamma(c))
        sign = gamma_sign(a) * gamma_sign(b) * gamma_sign(c)
        return sign * mp.exp(lb), lb


def gamma_sign(x):
    if x > 0:
        return 1
    return 1 if int(mp.floor(x)) % 2 == 0 else -1


def fmt_any(v):
    if mp.isinf(v):
        return "+inf" if v > 0 else "-inf"
    if v == 0:
        return "0.0"
    return fmt_val(v)


def beta_general_row(af, bf):
    b, lb = beta_general_exact(af, bf)
    with mp.workdps(WORK_DPS):
        return {"a": fmt_arg(af), "b": fmt_arg(bf), "beta": fmt_any(b), "betaln": fmt_any(lb)}


def complex_row(rf, imf):
    with mp.workdps(WORK_DPS):
        z = mp.mpc(rf, imf)
        g = mp.gamma(z)
        lg = mp.loggamma(z)
        dg = mp.digamma(z)
        return {
            "re": fmt_arg(rf),
            "im": fmt_arg(imf),
            "gamma_re": fmt_val(mp.re(g)),
            "gamma_im": fmt_val(mp.im(g)),
            "loggamma_re": fmt_val(mp.re(lg)),
            "loggamma_im": fmt_val(mp.im(lg)),
            "digamma_re": fmt_val(mp.re(dg)),
            "digamma_im": fmt_val(mp.im(dg)),
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    check_version()

    rows_x = [x_row(x) for x in x_grid()]
    rows_f32 = [f32_row(x) for x in f32_grid()]
    rows_beta = [beta_row(a, b) for a, b in beta_grid()]
    rows_complex = [complex_row(r, i) for r, i in complex_grid()]
    rows_beta_general = [beta_general_row(a, b) for a, b in beta_general_grid()]

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_special_gamma.py",
            "library": "mpmath %s" % mpmath.__version__,
            "dps": BASE_DPS,
            "work_dps": WORK_DPS,
            "significant_digits": SIG_DIGITS,
            "note": "arguments are repr() of IEEE doubles; values are decimal strings; "
            "gammaln is log|gamma|",
        },
        "x_grid": rows_x,
        "f32_grid": rows_f32,
        "beta_grid": rows_beta,
        "complex_grid": rows_complex,
        "beta_general": rows_beta_general,
    }

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    out_dir = os.path.join(root, "scirs2-special", "tests", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "gamma_reference.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=0, sort_keys=True, separators=(",", ":"))
        fh.write("\n")
    print(
        "wrote %s (%d x, %d f32, %d beta, %d complex, %d beta_general)"
        % (
            out_path,
            len(rows_x),
            len(rows_f32),
            len(rows_beta),
            len(rows_complex),
            len(rows_beta_general),
        )
    )


if __name__ == "__main__":
    main()
