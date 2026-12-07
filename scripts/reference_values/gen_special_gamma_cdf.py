#!/usr/bin/env python3
"""Reference values for the chi-square / gamma / Poisson distribution
functions of scirs2-special (`chdtr`, `chdtrc`, `chdtri`, `gdtr`, `gdtrc`,
`gdtrib`, `gdtrix`, `gdtria`, `pdtr`, `pdtrc`).

Writes ``scirs2-special/tests/data/gamma_cdf_reference.json``, read by
``scirs2-special/tests/gamma_cdf_reference.rs``:

* ``chi_square`` -- distribution function and survival function of the
  chi-square distribution, ``P(df/2, x/2)`` and ``Q(df/2, x/2)``.
* ``chi_square_quantile`` -- the ``x`` with ``P(df/2, x/2) = p`` (what
  ``chdtri(p, df)`` documents).
* ``gamma`` -- ``P(a, x)`` and ``Q(a, x)`` (``gdtr`` / ``gdtrc``, scale 1).
* ``gamma_quantile`` -- the ``x`` with ``P(a, x) = y`` (``gdtrib`` /
  ``gdtrix``).
* ``gamma_shape`` -- the shape ``a`` with ``P(a, x) = y`` (``gdtria``).
* ``poisson`` -- ``P(X <= k) = Q(k + 1, m)`` and ``P(X > k) = P(k + 1, m)``
  (``pdtr`` / ``pdtrc``).

The regularized incomplete gamma functions are mpmath's, evaluated at 50
and at 80 digits (the two must agree to 1e-30); every inverse is verified by
evaluating the forward function at the root.  A probability ``p > 1/2`` is
inverted on the upper tail with the target ``1 - p``, which is exact in
double precision.  Every number is written with 17 significant digits; a
value outside the range of a double is written as ``inf`` or ``0``.
Deterministic: no random numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_special_gamma_cdf.py
"""

import json
import os
import sys

import mpmath

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_special_gammainc as inc  # noqa: E402  (both_tails, inverse_of, fmt)
import gen_stats_gamma as ref  # noqa: E402  (lower_reg, upper_reg)

mpmath.mp.dps = 50


def checked_tails(a, x):
    """(P, Q) agreeing at 50 and 80 digits."""
    p50, q50 = inc.both_tails(a, x)
    with mpmath.workdps(80):
        p80, q80 = inc.both_tails(a, x)
        for lo, hi in ((p50, p80), (q50, q80)):
            if hi != 0 and abs(lo - hi) > mpmath.mpf("1e-30") * abs(hi):
                raise RuntimeError("50/80-digit disagreement: a=%r x=%r" % (a, x))
        return +p80, +q80


def quantile_x(a, p):
    """x with P(a, x) = p for a double p in (0, 1); None if x is below 1e-290."""
    if p <= 0.5:
        return inc.inverse_of(a, p, False)
    return inc.inverse_of(a, 1.0 - p, True)  # 1 - p is exact for p in [1/2, 1]


# ---------------------------------------------------------------------------
# Chi-square
# ---------------------------------------------------------------------------

CHI2_DFS = [0.5, 1.0, 2.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 2000.0]
CHI2_RATIOS = [1e-6, 0.01, 0.3, 0.9, 1.0, 1.1, 2.0, 5.0, 20.0]
CHI2_QUANTILE_DFS = [0.5, 1.0, 2.0, 10.0, 100.0, 1000.0]
CHI2_PROBS = [1e-300, 1e-100, 1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999]


def chi_square_section():
    rows = []
    for df in CHI2_DFS:
        for ratio in CHI2_RATIOS:
            x = df * ratio
            cdf, sf = checked_tails(df / 2.0, x / 2.0)
            rows.append({"df": repr(df), "x": repr(x), "cdf": inc.fmt(cdf), "sf": inc.fmt(sf)})
    return rows


def chi_square_quantile_section():
    rows = []
    for df in CHI2_QUANTILE_DFS:
        for p in CHI2_PROBS:
            half = quantile_x(df / 2.0, p)
            if half is not None:
                rows.append({"df": repr(df), "p": repr(p), "x": inc.fmt(2 * half)})
    return rows


# ---------------------------------------------------------------------------
# Gamma (scale 1)
# ---------------------------------------------------------------------------

GAMMA_SHAPES = [0.05, 0.5, 2.5, 50.0, 500.0]
GAMMA_RATIOS = [0.01, 0.9, 1.1, 5.0]
GAMMA_PROBS = [1e-100, 1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999]


def gamma_section():
    rows = []
    for a in GAMMA_SHAPES:
        for ratio in GAMMA_RATIOS:
            x = a * ratio
            cdf, sf = checked_tails(a, x)
            rows.append({"a": repr(a), "x": repr(x), "cdf": inc.fmt(cdf), "sf": inc.fmt(sf)})
    return rows


def gamma_quantile_section():
    rows = []
    for a in GAMMA_SHAPES:
        for y in GAMMA_PROBS:
            x = quantile_x(a, y)
            if x is not None:
                rows.append({"a": repr(a), "y": repr(y), "x": inc.fmt(x)})
    return rows


SHAPE_XS = [0.1, 1.0, 5.0, 40.0, 300.0]
SHAPE_PROBS = [1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999]


def shape_for(x, y):
    """The shape a > 0 with P(a, x) = y, for doubles x > 0 and y in (0, 1).

    P(a, x) decreases from 1 to 0 as a grows.  Bisection in ln a on the
    logarithm of the smaller tail (P for y <= 1/2, Q with the exact target
    1 - y above), then verified by evaluating that tail at the root.
    """
    xm = mpmath.mpf(x)
    upper = y > 0.5
    target = mpmath.mpf(1.0 - y) if upper else mpmath.mpf(y)

    def tail(a):
        return ref.upper_reg(a, xm) if upper else ref.lower_reg(a, xm)

    def too_large(a):
        # shape too large: P below its target, or Q above its target
        value = tail(a)
        return value > target if upper else value < target

    lo, hi = mpmath.mpf("1e-30"), mpmath.mpf("1e7")
    if too_large(lo) or not too_large(hi):
        raise RuntimeError("no bracket for the shape: x=%r y=%r" % (x, y))
    for _ in range(400):
        mid = mpmath.sqrt(lo * hi)
        if too_large(mid):
            hi = mid
        else:
            lo = mid
        if hi - lo <= mpmath.mpf("1e-45") * hi:
            break
    a = mpmath.sqrt(lo * hi)
    back = tail(a)
    # The tail is evaluated at 50 digits; its sensitivity to ln a is O(1..a),
    # so the forward value must reproduce the target far beyond double precision.
    if abs(back - target) > mpmath.mpf("1e-30") * target:
        raise RuntimeError("shape check failed: x=%r y=%r" % (x, y))
    return a


def gamma_shape_section():
    rows = []
    for x in SHAPE_XS:
        for y in SHAPE_PROBS:
            rows.append({"x": repr(x), "y": repr(y), "a": inc.fmt(shape_for(x, y))})
    return rows


# ---------------------------------------------------------------------------
# Poisson
# ---------------------------------------------------------------------------

POISSON_KS = [0, 1, 5, 50, 500]
POISSON_RATIOS = [0.01, 0.5, 1.0, 2.0, 10.0]


def poisson_section():
    rows = []
    for k in POISSON_KS:
        for ratio in POISSON_RATIOS:
            m = (k + 1) * ratio
            lower, upper = checked_tails(float(k + 1), m)
            # P(X <= k) = Q(k + 1, m), P(X > k) = P(k + 1, m)
            rows.append({"k": k, "m": repr(m), "cdf": inc.fmt(upper), "sf": inc.fmt(lower)})
    return rows


def main():
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_special_gamma_cdf.py",
            "mpmath": mpmath.__version__,
            "note": (
                "chi-square, gamma (scale 1) and Poisson distribution functions "
                "and their inverses; 17 significant digits; 'inf' / '0' mark "
                "values outside the range of a double."
            ),
        },
        "chi_square": chi_square_section(),
        "chi_square_quantile": chi_square_quantile_section(),
        "gamma": gamma_section(),
        "gamma_quantile": gamma_quantile_section(),
        "gamma_shape": gamma_shape_section(),
        "poisson": poisson_section(),
    }
    out_dir = os.path.join(HERE, "..", "..", "scirs2-special", "tests", "data")
    out_path = os.path.normpath(os.path.join(out_dir, "gamma_cdf_reference.json"))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    sizes = ", ".join(
        "%d %s" % (len(rows), name) for name, rows in document.items() if name != "meta"
    )
    print(
        "wrote %s: %s"
        % (os.path.relpath(out_path, os.path.join(HERE, "..", "..")), sizes)
    )


if __name__ == "__main__":
    main()
