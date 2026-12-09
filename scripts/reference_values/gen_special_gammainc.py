#!/usr/bin/env python3
"""Reference values for the incomplete gamma family of scirs2-special.

Writes ``scirs2-special/tests/data/gammainc_reference.json``, read by
``scirs2-special/tests/gammainc_reference.rs``:

* ``regularized`` -- ``P(a, x)`` and ``Q(a, x)`` (``gammainc`` /
  ``gammaincc``) for shapes from 1e-10 to 1e12.  Shapes below 1e-2 and from
  1e5 up use the cross-checked routines of ``gen_stats_gamma.py`` (two
  working precisions, an independent ``E_{1-a}`` form for small shapes and a
  shifted tanh-sinh quadrature for large ones); the others use mpmath's
  regularized ``gammainc`` at 50 digits.
* ``inverse`` -- ``gammaincinv(a, p)`` and ``gammainccinv(a, q)``: the root
  of the 50-digit forward function, found by Newton in ``ln x`` on the
  logarithm of the tail and verified by evaluating the forward function at
  the root.
* ``unregularized`` -- ``gamma(a, x)`` (lower) and ``Gamma(a, x)`` (upper),
  including shapes where ``Gamma(a)`` overflows a double but the incomplete
  function does not, and tails where the regularized value underflows but
  the unregularized one does not.

Every number is written with 17 significant digits; a value outside the
range of a double is written as ``inf`` or ``0``.  Deterministic: no random
numbers, no timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_special_gammainc.py
"""

import json
import os
import sys

import mpmath
from scipy import special

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_stats_gamma as ref  # noqa: E402  (shared, cross-checked reference routines)

mpmath.mp.dps = 50

DBL_MAX = mpmath.mpf(sys.float_info.max)
DBL_TINY = mpmath.mpf("4.9406564584124654e-324")


def fmt(value):
    """17 significant digits; 'inf' / '0' when outside the range of a double."""
    value = mpmath.mpf(value)
    if value > DBL_MAX:
        return "inf"
    if value < DBL_TINY / 2:
        return "0"
    return mpmath.nstr(value, 17, min_fixed=0, max_fixed=0, strip_zeros=False)


# ---------------------------------------------------------------------------
# Regularized P and Q
# ---------------------------------------------------------------------------

MID_SHAPES = [0.05, 0.5, 1.0, 2.5, 10.0, 50.0, 100.0, 139.0, 140.0, 141.0, 170.0, 171.5, 200.0, 500.0, 1000.0, 20000.0]
MID_RATIOS = [1e-6, 0.01, 0.3, 0.9, 1.0, 1.1, 2.0, 5.0, 20.0]
SMALL_SHAPES = [1e-10, 1e-6, 1e-3]
SMALL_XS = [1e-100, 1e-8, 1e-3, 0.5, 1.5, 10.0, 100.0]
LARGE_SHAPES = [1e5, 1e8, 1e12]
LARGE_SIGMAS = [-30.0, -10.0, -1.0, 0.0, 1.0, 10.0, 30.0]


def both_tails(a, x):
    """(P, Q) at the current working precision.

    mpmath's series for one of the two can fail to converge far out on the
    other side of the mean (P at x = 2a for a = 2e4); that one is then the
    complement of the other, which is exact to working precision because the
    failing side is the one within rounding of 1.
    """
    am, xm = mpmath.mpf(a), mpmath.mpf(x)
    try:
        p = ref.lower_reg(am, xm)
    except mpmath.libmp.libhyper.NoConvergence:
        p = None
    try:
        q = ref.upper_reg(am, xm)
    except mpmath.libmp.libhyper.NoConvergence:
        q = None
    if p is None and q is None:
        raise RuntimeError("neither tail converged: a=%r x=%r" % (a, x))
    if p is None:
        p = 1 - q
    if q is None:
        q = 1 - p
    return p, q


def regularized_section():
    rows = []
    for a in SMALL_SHAPES:
        for x in SMALL_XS:
            _, p, q = ref.small_shape_tails(a, x)
            rows.append({"a": repr(a), "x": repr(x), "p": fmt(p), "q": fmt(q)})
    for a in MID_SHAPES:
        xs = [a * r for r in MID_RATIOS]
        # A few standard deviations around the mean as well.
        xs += [a + k * a ** 0.5 for k in (-3.0, 3.0, 8.0) if a + k * a ** 0.5 > 0]
        for x in xs:
            p50, q50 = both_tails(a, x)
            with mpmath.workdps(80):
                p80, q80 = both_tails(a, x)
                for lo, hi in ((p50, p80), (q50, q80)):
                    if hi != 0 and abs(lo - hi) > mpmath.mpf("1e-30") * abs(hi):
                        raise RuntimeError("50/80-digit disagreement: a=%r x=%r" % (a, x))
            rows.append({"a": repr(a), "x": repr(x), "p": fmt(p80), "q": fmt(q80)})
    for a in LARGE_SHAPES:
        for k in LARGE_SIGMAS:
            x = a + k * a ** 0.5
            _, p, q = ref.large_tails(a, x)
            rows.append({"a": repr(a), "x": repr(x), "p": fmt(p), "q": fmt(q)})
    return rows


# ---------------------------------------------------------------------------
# Inverses
# ---------------------------------------------------------------------------

INVERSE_SHAPES = [1e-3, 0.05, 0.5, 1.0, 2.5, 10.0, 100.0, 141.0, 200.0, 1000.0]
INVERSE_PROBS = [1e-300, 1e-100, 1e-12, 1e-3, 0.1, 0.5, 0.9]


def inverse_of(a, target, upper):
    """x with Q(a, x) = target (upper) or P(a, x) = target, or None if outside doubles."""
    start = special.gammainccinv(a, target) if upper else special.gammaincinv(a, target)
    if not (start > 0) or start == float("inf"):
        # SciPy's start is unusable (underflow / overflow): start from the
        # leading term of the relevant tail instead.
        with mpmath.workdps(50):
            if upper:
                start = float(max(mpmath.mpf(a) + 1, -mpmath.log(mpmath.mpf(target))))
            else:
                log_x = (mpmath.log(mpmath.mpf(target)) + mpmath.loggamma(mpmath.mpf(a) + 1)) / a
                if log_x < -700:
                    return None
                start = float(mpmath.exp(log_x))
    x = ref.solve_tail_log(a, target, upper, start)
    with mpmath.workdps(50):
        back = ref.upper_reg(mpmath.mpf(a), x) if upper else ref.lower_reg(mpmath.mpf(a), x)
        if abs(back - mpmath.mpf(target)) > mpmath.mpf("1e-35") * mpmath.mpf(target):
            raise RuntimeError("inverse check failed: a=%r target=%r upper=%r" % (a, target, upper))
    if x < mpmath.mpf("1e-290"):
        return None
    return x


def inverse_section():
    rows = []
    for a in INVERSE_SHAPES:
        for prob in INVERSE_PROBS:
            row = {"a": repr(a), "prob": repr(prob)}
            lower = inverse_of(a, prob, False)
            upper = inverse_of(a, prob, True)
            if lower is not None:
                row["gammaincinv"] = fmt(lower)
            if upper is not None:
                row["gammainccinv"] = fmt(upper)
            if len(row) > 2:
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Unregularized lower and upper functions
# ---------------------------------------------------------------------------

UNREG_CASES = [
    (0.5, 1e-3), (0.5, 0.5), (0.5, 4.0), (0.5, 40.0),
    (1.0, 0.25), (1.0, 3.0), (1.0, 700.0),
    (2.5, 0.01), (2.5, 2.5), (2.5, 30.0),
    (10.0, 1.0), (10.0, 10.0), (10.0, 60.0),
    (50.0, 5.0), (50.0, 50.0), (50.0, 200.0),
    (100.0, 1.0), (100.0, 100.0), (100.0, 400.0),
    (150.0, 1.0), (150.0, 150.0), (150.0, 900.0),
    # Gamma(a) is close to the top of the double range: P or Q underflows
    # where the unregularized function is an ordinary number.
    (171.0, 0.5), (171.0, 100.0), (171.0, 171.0), (171.0, 1500.0),
    # Gamma(a) overflows a double.
    (171.7, 0.5), (171.7, 60.0), (171.7, 1500.0),
    (200.0, 1.0), (200.0, 20.0), (200.0, 150.0), (200.0, 1000.0), (200.0, 2500.0),
    (400.0, 2.0), (400.0, 4000.0),
]


def unregularized_section():
    rows = []
    for a, x in UNREG_CASES:
        with mpmath.workdps(60):
            am, xm = mpmath.mpf(a), mpmath.mpf(x)
            lower = mpmath.gammainc(am, 0, xm)
            upper = mpmath.gammainc(am, xm, mpmath.inf)
            total = mpmath.gamma(am)
            if abs(lower + upper - total) > mpmath.mpf("1e-45") * total:
                raise RuntimeError("lower + upper != Gamma(a): a=%r x=%r" % (a, x))
            rows.append({"a": repr(a), "x": repr(x), "lower": fmt(lower), "upper": fmt(upper)})
    return rows


def main():
    document = {
        "meta": {
            "generator": "scripts/reference_values/gen_special_gammainc.py",
            "mpmath": mpmath.__version__,
            "note": (
                "P, Q, their inverses and the unregularized incomplete gamma "
                "functions; 17 significant digits; 'inf' / '0' mark values "
                "outside the range of a double."
            ),
        },
        "regularized": regularized_section(),
        "inverse": inverse_section(),
        "unregularized": unregularized_section(),
    }
    out_dir = os.path.join(HERE, "..", "..", "scirs2-special", "tests", "data")
    out_path = os.path.normpath(os.path.join(out_dir, "gammainc_reference.json"))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")
    print(
        "wrote %s: %d regularized, %d inverse, %d unregularized rows"
        % (
            os.path.relpath(out_path, os.path.join(HERE, "..", "..")),
            len(document["regularized"]),
            len(document["inverse"]),
            len(document["unregularized"]),
        )
    )


if __name__ == "__main__":
    main()
