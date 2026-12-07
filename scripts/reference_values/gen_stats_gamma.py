#!/usr/bin/env python3
"""Generate reference values for scirs2-stats' Gamma distribution.

Generated with Python 3, SciPy 1.17.0, NumPy 2.4.2, mpmath 1.3.0 (the exact
versions used are also recorded in the JSON ``meta`` block).

Writes ``scirs2-stats/tests/data/gamma_reference.json`` (relative to the
repository root, located from this script's own path).

Every probability ``p`` is a Python float (IEEE double), stored with
``repr`` so the Rust side parses bit-identical inputs.  For each grid
point the reference quantile is

* taken from ``scipy.stats.gamma.ppf(p, a, loc, scale)``, then
* refined with mpmath (50 digits) by Newton in ln z on the log of the
  regularized incomplete gamma: ``P(a, z) = p`` for ``p <= 0.5`` and ``Q(a, z) = 1 - p`` for
  ``p > 0.5`` (``1 - p`` taken exactly from the double ``p``).

The mpmath value is the one written (rounded once to the nearest double after
``loc + scale * z``).  Points where SciPy's own value disagrees with mpmath by
more than 1e-13 relative are listed in the JSON ``meta.scipy_disagreements``.

``pdf``, ``cdf`` and ``sf`` are evaluated with mpmath at the *double* ``x``
(the rounded quantile), so they describe exactly the input the Rust code sees.

Two further sections probe outside that grid:

* ``small_shape_cases`` -- shape 1e-300 .. 1e-2 on an ``x`` grid from 1e-300
  to 100 (scale 1, loc 0).  ``pdf`` / ``cdf`` / ``sf`` at each ``x`` from
  ``gammainc(a, 0, x)`` / ``gammainc(a, x, inf)`` (regularized) at 50 digits,
  cross-checked at 80 digits and against ``x^a E_{1-a}(x) / Gamma(a)``.  The
  inverses ``isf(q)`` / ``ppf(p)`` are solved (Newton in ln z, 1e-45) for the
  double ``q = sf(x)`` / ``p = cdf(x)`` and kept only where the inverse is
  well conditioned: relative condition number ``tail / (z f(z)) <= 100`` (an
  implementation whose forward tail has relative error e can only promise
  ``cond * e`` on the inverse), and only for the tail that is <= 1/2.
* ``large_shape_cases`` -- shape 1e4 .. 1e15.  For shape < 1e5 mpmath's
  ``gammainc`` is used directly; above that it does not converge in
  reasonable time, so the smaller tail is the integral of the density
  ``exp((a-1) ln t - t - lnGamma(a))`` (``mpmath.quad`` of the integrand
  shifted to start at z and normalized by f(z), over doubling breakpoints;
  validated against ``gammainc`` to 1e-55 at shape 1e4 and 1e6 where both
  converge), the other tail its complement.  Every value is
  computed at 60 and again at 90 digits, and the two must agree to 1e-25
  relative (checked; the generator aborts otherwise).  Quantiles: Newton in z
  on the log of the relevant tail, started from SciPy, re-solved at 90 digits.
"""

import json
import os
import sys

import mpmath
import numpy
import scipy
from scipy import stats

mpmath.mp.dps = 50

SHAPES = [0.05, 0.1, 0.5, 1.0, 1.5, 2.0, 3.5, 10.0, 100.0, 1000.0]
SCALES = [0.5, 1.0, 3.0]
LOCS = [0.0, 1.5]
PROBS = [
    1e-12,
    1e-8,
    1e-4,
    0.01,
    0.1,
    0.25,
    0.5,
    0.75,
    0.9,
    0.99,
    1.0 - 1e-4,
    1.0 - 1e-8,
    1.0 - 1e-12,
]


def fmt(value):
    """Decimal string with 17 significant digits (round-trips a double)."""
    value = float(value)
    if value != value:
        return "nan"
    if value in (float("inf"), float("-inf")):
        return "inf" if value > 0 else "-inf"
    return "%.17e" % value


def lower_reg(a, z):
    return mpmath.gammainc(a, 0, z, regularized=True)


def upper_reg(a, z):
    return mpmath.gammainc(a, z, mpmath.inf, regularized=True)


def density(a, z):
    """Standard gamma density at z (scale 1)."""
    if z == 0:
        if a < 1:
            return mpmath.inf
        if a == 1:
            return mpmath.mpf(1)
        return mpmath.mpf(0)
    return mpmath.exp((a - 1) * mpmath.log(z) - z - mpmath.loggamma(a))


def solve_quantile(a, p_double, start):
    """Standardized quantile z with P(a, z) = p (or Q(a, z) = 1 - p).

    Newton in u = ln z on the log of the relevant tail probability, which is
    close to linear in u in both tails, with a bisection safeguard in u.
    """
    a = mpmath.mpf(a)
    p = mpmath.mpf(p_double)
    upper = p_double > 0.5
    log_target = mpmath.log((1 - p) if upper else p)
    z = mpmath.mpf(start)
    if not (z > 0) or not mpmath.isfinite(z):
        z = a
    u = mpmath.log(z)
    lo, hi = -mpmath.inf, mpmath.inf
    for _ in range(1000):
        z = mpmath.exp(u)
        if upper:
            tail = upper_reg(a, z)
            resid = log_target - mpmath.log(tail)  # increasing in u
        else:
            tail = lower_reg(a, z)
            resid = mpmath.log(tail) - log_target  # increasing in u
        if resid == 0:
            return z
        if resid < 0:
            lo = u
        else:
            hi = u
        slope = z * density(a, z) / tail
        u_new = u - resid / slope if slope > 0 else mpmath.nan
        if not (lo < u_new < hi):
            if hi == mpmath.inf:
                u_new = u + 1
            elif lo == -mpmath.inf:
                u_new = u - 1
            else:
                u_new = (lo + hi) / 2
        if abs(u_new - u) <= mpmath.mpf("1e-46") * max(1, abs(u)):
            return mpmath.exp(u_new)
        u = u_new
    raise RuntimeError("quantile did not converge: a=%r p=%r" % (a, p_double))


# ---------------------------------------------------------------------------
# Small shapes
# ---------------------------------------------------------------------------

SMALL_SHAPES = [1e-300, 1e-100, 1e-30, 1e-10, 1e-6, 1e-4, 1e-3, 1e-2]
SMALL_XS = [1e-300, 1e-100, 1e-20, 1e-8, 1e-3, 0.1, 0.5, 1.0, 1.5, 3.0, 10.0, 30.0, 100.0]
COND_MAX = 100


def small_shape_tails(a, z):
    """(pdf, P, Q) at 50 digits, verified at 80 digits and by E_{1-a}."""
    values = []
    for dps in (50, 80):
        with mpmath.workdps(dps):
            am, zm = mpmath.mpf(a), mpmath.mpf(z)
            pdf = density(am, zm)
            p = lower_reg(am, zm)
            q = upper_reg(am, zm)
            values.append((pdf, p, q))
            if dps == 50:
                q_alt = zm ** am * mpmath.expint(1 - am, zm) / mpmath.gamma(am)
                if abs(q_alt - q) > mpmath.mpf("1e-40") * q:
                    raise RuntimeError("E_{1-a} cross-check failed: a=%r z=%r" % (a, z))
    for lo, hi in zip(values[0], values[1]):
        if abs(lo - hi) > mpmath.mpf("1e-40") * abs(hi):
            raise RuntimeError("50/80-digit disagreement: a=%r z=%r" % (a, z))
    return values[1]


def solve_tail_log(a, target_double, upper, start):
    """z with Q(a, z) = target (upper) or P(a, z) = target; Newton in ln z."""
    with mpmath.workdps(50):
        am = mpmath.mpf(a)
        log_target = mpmath.log(mpmath.mpf(target_double))
        u = mpmath.log(mpmath.mpf(start))
        for _ in range(500):
            z = mpmath.exp(u)
            tail = upper_reg(am, z) if upper else lower_reg(am, z)
            resid = mpmath.log(tail) - log_target
            slope = z * density(am, z) / tail
            if upper:
                slope = -slope
            step = resid / slope
            # Damped in u so the iteration cannot jump across many decades.
            if abs(step) > 5:
                step = 5 if step > 0 else -5
            u -= step
            if abs(step) <= mpmath.mpf("1e-45") * max(1, abs(u)):
                return mpmath.exp(u)
    raise RuntimeError("inverse did not converge: a=%r target=%r" % (a, target_double))


def small_shape_section():
    rows = []
    skipped = 0
    for shape in SMALL_SHAPES:
        for x in SMALL_XS:
            pdf, p, q = small_shape_tails(shape, x)
            inverses = []
            for kind, prob in (("isf", q), ("ppf", p)):
                prob_double = float(prob)
                if not (0.0 < prob_double <= 0.5) or prob_double < 2.2250738585072014e-308:
                    continue
                with mpmath.workdps(50):
                    cond = prob / (mpmath.mpf(x) * pdf)
                if cond > COND_MAX:
                    skipped += 1
                    continue
                z = solve_tail_log(shape, prob_double, kind == "isf", x)
                inverses.append({"kind": kind, "prob": repr(prob_double), "value": fmt(z)})
            rows.append(
                {
                    "shape": fmt(shape),
                    "scale": fmt(1.0),
                    "loc": fmt(0.0),
                    "x": fmt(x),
                    "pdf": fmt(pdf),
                    "cdf": fmt(p),
                    "sf": fmt(q),
                    "inverses": inverses,
                }
            )
    return rows, skipped


# ---------------------------------------------------------------------------
# Large shapes
# ---------------------------------------------------------------------------

LARGE_SHAPES = [1e4, 1e6, 1e8, 1e10, 1e12, 1e13, 1e14, 1e15]
LARGE_PARAMS = [(1.0, 0.0)]
LARGE_EXTRA_PARAMS = {1e6: [(0.5, 1.5)], 1e15: [(0.5, 1.5)]}
LARGE_PROBS = [1e-100, 1e-30, 1e-12, 1e-4, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-4, 1.0 - 1e-12]
LARGE_UPPER_PROBS = [1e-100, 1e-30, 1e-12]
QUAD_SHAPE_MIN = 1e5


def large_tails_at(a, z, dps):
    """(pdf, P, Q) of Gamma(a, 1) at z with dps working digits.

    The smaller tail is ``f(z) * integral_0^U exp(g(z -+ u) - g(z)) du`` with
    ``g = ln f``: integrating the shifted, normalized integrand keeps every
    node of the tanh-sinh rule exact (nodes placed near a large ``z``
    directly lose accuracy, which showed up as ~1e-9 errors at shape 1e6).
    Breakpoints double from a quarter of min(e-folding length, sqrt(a)) until
    the integrand is below e^-300 of its value at z.
    """
    with mpmath.workdps(dps):
        am, zm = mpmath.mpf(a), mpmath.mpf(z)
        lg = mpmath.loggamma(am)

        def log_density(t):
            return (am - 1) * mpmath.log(t) - t - lg

        log_fz = log_density(zm)
        pdf = mpmath.exp(log_fz)
        if a < QUAD_SHAPE_MIN:
            p = lower_reg(am, zm)
            q = upper_reg(am, zm)
            return pdf, p, q

        lower_tail = zm < am
        sign = -1 if lower_tail else 1
        slope = abs((am - 1) / zm - 1)
        fold = 1 / slope if slope > 0 else mpmath.inf
        width = min(fold, mpmath.sqrt(am)) / 4
        pts = [mpmath.mpf(0)]
        u = width
        while True:
            if lower_tail and u >= zm:
                pts.append(zm)
                break
            pts.append(u)
            if log_density(zm + sign * u) - log_fz < -300:
                break
            u *= 2

        def integrand(v):
            return mpmath.exp(log_density(zm + sign * v) - log_fz)

        tail = pdf * mpmath.quad(integrand, pts)
        if lower_tail:
            return pdf, tail, 1 - tail
        return pdf, 1 - tail, tail


def large_tails(a, z):
    """60-digit values, verified against 90 digits to 1e-25 relative."""
    low = large_tails_at(a, z, 60)
    high = large_tails_at(a, z, 90)
    with mpmath.workdps(90):
        for lo, hi in zip(low, high):
            if hi != 0 and abs(lo - hi) > mpmath.mpf("1e-25") * abs(hi):
                raise RuntimeError("60/90-digit disagreement: a=%r z=%r" % (a, z))
    return high


def solve_large(a, target_double, upper, start, dps):
    """z with Q(a, z) = target (upper) or P(a, z) = target; Newton in z."""
    with mpmath.workdps(dps):
        log_target = mpmath.log(mpmath.mpf(target_double))
        z = mpmath.mpf(start)
        tol = mpmath.mpf(10) ** (-(dps - 15))
        for _ in range(100):
            pdf, p, q = large_tails_at(a, z, dps)
            tail = q if upper else p
            resid = mpmath.log(tail) - log_target
            slope = pdf / tail
            if upper:
                slope = -slope
            step = resid / slope
            z -= step
            if abs(step) <= tol * z:
                return z
    raise RuntimeError("large-shape quantile did not converge: a=%r p=%r" % (a, target_double))


def large_shape_section():
    rows = []
    for shape in LARGE_SHAPES:
        params = LARGE_PARAMS + LARGE_EXTRA_PARAMS.get(shape, [])
        targets = [("ppf", p) for p in LARGE_PROBS] + [("isf", q) for q in LARGE_UPPER_PROBS]
        for scale, loc in params:
            for kind, prob in targets:
                if kind == "ppf":
                    start = float(stats.gamma.ppf(prob, shape))
                    upper = prob > 0.5
                    target = (1.0 - prob) if upper else prob
                else:
                    start = float(stats.gamma.isf(prob, shape))
                    upper = True
                    target = prob
                if not (start > 0.0) or start != start or start == float("inf"):
                    start = shape
                z60 = solve_large(shape, target, upper, start, 60)
                z90 = solve_large(shape, target, upper, z60, 90)
                with mpmath.workdps(90):
                    x_exact = mpmath.mpf(loc) + mpmath.mpf(scale) * z90
                    x = float(x_exact)
                    if float(mpmath.mpf(loc) + mpmath.mpf(scale) * z60) != x:
                        raise RuntimeError("60/90-digit quantile disagreement: a=%r" % shape)
                    zx = (mpmath.mpf(x) - mpmath.mpf(loc)) / mpmath.mpf(scale)
                pdf, p, q = large_tails(shape, zx)
                with mpmath.workdps(90):
                    pdf = pdf / mpmath.mpf(scale)
                rows.append(
                    {
                        "shape": fmt(shape),
                        "scale": fmt(scale),
                        "loc": fmt(loc),
                        "x": fmt(x),
                        "pdf": fmt(pdf),
                        "cdf": fmt(p),
                        "sf": fmt(q),
                        "inverses": [{"kind": kind, "prob": repr(prob), "value": fmt(x)}],
                    }
                )
    return rows


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(root, "scirs2-stats", "tests", "data", "gamma_reference.json")

    small_rows, small_skipped = small_shape_section()
    print("small-shape rows: %d (inverses skipped as ill-conditioned: %d)" % (len(small_rows), small_skipped))
    large_rows = large_shape_section()
    print("large-shape rows: %d" % len(large_rows))

    cases = []
    disagreements = []
    for shape in SHAPES:
        for scale in SCALES:
            for loc in LOCS:
                for p in PROBS:
                    sp_ppf = float(stats.gamma.ppf(p, shape, loc=loc, scale=scale))
                    start = (sp_ppf - loc) / scale
                    z = solve_quantile(shape, p, start)
                    x_exact = mpmath.mpf(loc) + mpmath.mpf(scale) * z
                    x = float(x_exact)
                    if sp_ppf != x:
                        rel = abs(sp_ppf - x) / abs(x) if x != 0 else abs(sp_ppf)
                        if rel > 1e-13:
                            disagreements.append(
                                "shape=%r scale=%r loc=%r p=%r scipy=%s mpmath=%s rel=%.3e"
                                % (shape, scale, loc, p, fmt(sp_ppf), fmt(x), rel)
                            )
                    # pdf / cdf / sf at the double x, exactly as the Rust side sees it.
                    zx = (mpmath.mpf(x) - mpmath.mpf(loc)) / mpmath.mpf(scale)
                    if zx < 0:
                        pdf, cdf, sf = mpmath.mpf(0), mpmath.mpf(0), mpmath.mpf(1)
                    else:
                        pdf = density(shape, zx) / scale
                        cdf = lower_reg(shape, zx) if zx > 0 else mpmath.mpf(0)
                        sf = upper_reg(shape, zx) if zx > 0 else mpmath.mpf(1)
                    cases.append(
                        {
                            "shape": fmt(shape),
                            "scale": fmt(scale),
                            "loc": fmt(loc),
                            "p": repr(p),
                            "ppf": fmt(x),
                            "z_is_zero": bool(zx == 0),
                            "pdf": fmt(pdf),
                            "cdf": fmt(cdf),
                            "sf": fmt(sf),
                        }
                    )

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_stats_gamma.py",
            "python": sys.version.split()[0],
            "scipy": scipy.__version__,
            "numpy": numpy.__version__,
            "mpmath": mpmath.__version__,
            "mpmath_dps": mpmath.mp.dps,
            "note": (
                "ppf: scipy.stats.gamma.ppf start refined by mpmath Newton "
                "(P(a,z)=p for p<=0.5, Q(a,z)=1-p otherwise); pdf/cdf/sf by "
                "mpmath at the double ppf value x"
            ),
            "scipy_disagreements": disagreements,
            "small_shape_note": (
                "shape 1e-300..1e-2, scale 1, loc 0: pdf/cdf/sf by mpmath gammainc at the double x "
                "(50 digits, verified at 80 digits and via x^a E_{1-a}(x)/Gamma(a)); inverses solved for "
                "the double tail probability, kept where the tail is <= 1/2 and the relative condition "
                "number tail/(z f(z)) <= %d" % COND_MAX
            ),
            "small_shape_inverses_skipped_ill_conditioned": small_skipped,
            "large_shape_note": (
                "shape 1e4..1e15: mpmath gammainc for shape < 1e5, else mpmath.quad of the density for the "
                "smaller tail; every value at 60 and 90 digits, agreeing to 1e-25; quantile by Newton in z, "
                "re-solved at 90 digits"
            ),
        },
        "cases": cases,
        "small_shape_cases": small_rows,
        "large_shape_cases": large_rows,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(doc, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print("wrote %d cases to %s" % (len(cases), out_path))
    print("scipy disagreements (>1e-13 rel): %d" % len(disagreements))
    for line in disagreements:
        print("  " + line)


if __name__ == "__main__":
    main()
