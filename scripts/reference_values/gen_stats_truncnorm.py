#!/usr/bin/env python3
"""Generate reference values for scirs2-stats' ``TruncatedNormal``.

Generated with Python 3 and mpmath 1.3.0 (versions recorded in the JSON
``meta`` block).  Writes ``scirs2-stats/tests/data/truncnorm_reference.json``
(relative to the repository root, located from this script's own path).

Every interval ``(mu, sigma, lower, upper)`` and every probability is a Python
float (IEEE double), stored with ``repr`` so the Rust side parses bit-identical
inputs; mpmath (60 digits) works with those exact doubles.  For an interval
with standardized bounds ``alpha = (lower - mu) / sigma`` and ``beta``:

* the mass between two standardized points ``s < t`` is
  ``ncdf(-s) - ncdf(-t)`` in the upper tail (reflected for ``t <= 0``),
  ``(erf(t/sqrt2) - erf(s/sqrt2)) / 2`` within [0, 1] and a sum of two erf
  terms when straddling 0 (60 digits leave >= 45 correct digits even for
  the narrowest interval here, width 1e-10);
* ``cdf(x) = mass(alpha, xi) / Z``, ``sf(x) = mass(xi, beta) / Z``,
  ``pdf(x) = npdf(xi) / (sigma Z)`` with ``xi = (x - mu) / sigma`` and
  ``Z = mass(alpha, beta)``;
* ``ppf(p)`` solves ``mass(alpha, xi) = p Z`` (``isf(q)``:
  ``mass(xi, beta) = q Z``) by 260 bisection steps on the sign of the
  residual, polished by Newton to 1e-55 relative, then rounds ``mu + sigma xi``
  once to a double.  For an interval symmetric about ``mu`` a root within
  1e-50 of 0 is exactly 0 (its median).

``pdf``, ``cdf`` and ``sf`` are evaluated at the *double* quantile ``x``, so
they describe exactly the input the Rust code sees.  A quantile row is kept
only where the quantile is well conditioned, i.e. the relative condition
number ``tail / |xi pdf_std(xi) / Z|`` is <= 100 or the root is exactly 0;
the number skipped is recorded in ``meta``.
"""

import json
import os
import sys

import mpmath

mpmath.mp.dps = 60

INF = float("inf")

INTERVALS = [
    # (mu, sigma, lower, upper)
    (0.0, 1.0, -40.0, -38.0),
    (0.0, 1.0, -12.0, -10.0),
    (0.0, 1.0, -3.0, -1.0),
    (0.0, 1.0, -1.0, 2.0),
    (0.0, 1.0, -2.0, 2.0),
    (0.0, 1.0, 0.0, 1.0),
    (0.0, 1.0, 2.0, 5.0),
    (0.0, 1.0, 10.0, 12.0),
    (0.0, 1.0, 30.0, INF),
    (0.0, 1.0, 38.0, 39.0),
    (0.0, 1.0, -INF, -30.0),
    (0.0, 1.0, -INF, 0.5),
    (0.0, 1.0, 0.5, INF),
    (0.0, 1.0, -INF, INF),
    (0.0, 1.0, -40.0, 40.0),
    (0.0, 1.0, -0.1, 39.0),
    # very narrow intervals (width 1e-10)
    (0.0, 1.0, 0.0, 1e-10),
    (0.0, 1.0, -5e-11, 5e-11),
    (0.0, 1.0, 5.0, 5.0 + 1e-10),
    (0.0, 1.0, 38.0, 38.0 + 1e-10),
    (0.0, 1.0, -38.0 - 1e-10, -38.0),
    # non-standard location / scale
    (1.5, 2.0, -1.0, 4.0),
    (1.5, 2.0, 21.5, 25.5),
    (1.5, 2.0, 1.5, 1.5 + 2e-10),
    (-3.0, 0.25, -5.0, -4.0),
    (-3.0, 0.25, -3.0, INF),
]

PROBS = [
    1e-300,
    1e-100,
    1e-20,
    1e-12,
    1e-6,
    0.01,
    0.1,
    0.3,
    0.5,
    0.7,
    0.9,
    0.99,
    1.0 - 1e-6,
    1.0 - 1e-12,
    1.0 - 1e-16,
]
UPPER_PROBS = [1e-300, 1e-100, 1e-20, 1e-12, 1e-6, 0.01, 0.3]
COND_MAX = 100


def fmt(value):
    """Decimal string with 17 significant digits (round-trips a double)."""
    value = float(value)
    if value != value:
        return "nan"
    if value in (INF, -INF):
        return "inf" if value > 0 else "-inf"
    return "%.17e" % value


def mp_value(x):
    if x == INF:
        return mpmath.inf
    if x == -INF:
        return -mpmath.inf
    return mpmath.mpf(x)


def mass(s, t):
    """P(s < Z < t) for a standard normal Z, without needless cancellation.

    Upper-tail differences use ncdf(-.) (erfc), intervals within [-1, 1] of
    0 use erf (exact relative accuracy for tiny |s|, |t|), and the
    straddling case is a sum of two positive erf terms.
    """
    if s >= t:
        return mpmath.mpf(0)
    if t <= 0:
        return mass(-t, -s)
    root2 = mpmath.sqrt(2)
    if s < 0:
        return (mpmath.erf(t / root2) + mpmath.erf(-s / root2)) / 2
    if t <= 1:
        return (mpmath.erf(t / root2) - mpmath.erf(s / root2)) / 2
    return mpmath.ncdf(-s) - mpmath.ncdf(-t)


def solve(alpha, beta, target, upper, symmetric):
    """Standardized root of mass(alpha, xi) = target (or mass(xi, beta))."""
    lo = alpha if alpha != -mpmath.inf else mpmath.mpf(-60)
    hi = beta if beta != mpmath.inf else mpmath.mpf(60)
    lo = max(lo, mpmath.mpf(-60))
    hi = min(hi, mpmath.mpf(60))
    lo_bound, hi_bound = lo, hi
    for _ in range(260):
        mid = (lo + hi) / 2
        if upper:
            too_small = mass(mid, beta) > target
        else:
            too_small = mass(alpha, mid) < target
        if too_small:
            lo = mid
        else:
            hi = mid
    root = (lo + hi) / 2
    # Newton polish (d mass / d xi = +-npdf): bisection alone cannot resolve
    # a root far below its bracket width (e.g. 1e-300 inside (0, 1)).
    for _ in range(100):
        if upper:
            step = (mass(root, beta) - target) / mpmath.npdf(root)
            new_root = root + step
        else:
            step = (mass(alpha, root) - target) / mpmath.npdf(root)
            new_root = root - step
        new_root = min(max(new_root, lo_bound), hi_bound)
        done = abs(new_root - root) <= mpmath.mpf("1e-55") * abs(new_root)
        root = new_root
        if done or step == 0:
            break
    if symmetric and abs(root) < mpmath.mpf("1e-50"):
        root = mpmath.mpf(0)
    return root


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(root_dir, "scirs2-stats", "tests", "data", "truncnorm_reference.json")

    cases = []
    skipped = []
    for mu, sigma, lower, upper in INTERVALS:
        mu_m, sigma_m = mpmath.mpf(mu), mpmath.mpf(sigma)
        alpha = (mp_value(lower) - mu_m) / sigma_m
        beta = (mp_value(upper) - mu_m) / sigma_m
        z = mass(alpha, beta)
        symmetric = alpha == -beta
        targets = [("ppf", p) for p in PROBS] + [("isf", q) for q in UPPER_PROBS]
        for kind, prob in targets:
            prob_m = mpmath.mpf(prob)
            if kind == "ppf":
                # lower tail p, or the exact complement 1 - p above 1/2
                if prob <= 0.5:
                    xi = solve(alpha, beta, prob_m * z, False, symmetric)
                    tail = prob_m
                else:
                    xi = solve(alpha, beta, (1 - prob_m) * z, True, symmetric)
                    tail = 1 - prob_m
            else:
                if prob <= 0.5:
                    xi = solve(alpha, beta, prob_m * z, True, symmetric)
                    tail = prob_m
                else:
                    xi = solve(alpha, beta, (1 - prob_m) * z, False, symmetric)
                    tail = 1 - prob_m
            x = float(mu_m + sigma_m * xi)
            if xi != 0:
                cond = abs(tail * z / (xi * mpmath.npdf(xi)))
                if cond > COND_MAX:
                    skipped.append(
                        "mu=%r sigma=%r lower=%r upper=%r %s(%r): cond %.3e"
                        % (mu, sigma, lower, upper, kind, prob, float(cond))
                    )
                    continue
            xi_x = (mpmath.mpf(x) - mu_m) / sigma_m
            if xi_x <= alpha:
                cdf, sf = mpmath.mpf(0), mpmath.mpf(1)
            elif xi_x >= beta:
                cdf, sf = mpmath.mpf(1), mpmath.mpf(0)
            else:
                cdf = mass(alpha, xi_x) / z
                sf = mass(xi_x, beta) / z
            if alpha <= xi_x <= beta:
                pdf = mpmath.npdf(xi_x) / (sigma_m * z)
            else:
                pdf = mpmath.mpf(0)
            cases.append(
                {
                    "mu": repr(mu),
                    "sigma": repr(sigma),
                    "lower": repr(lower),
                    "upper": repr(upper),
                    "kind": kind,
                    "prob": repr(prob),
                    "x": fmt(x),
                    "pdf": fmt(pdf),
                    "cdf": fmt(cdf),
                    "sf": fmt(sf),
                }
            )

    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_stats_truncnorm.py",
            "python": sys.version.split()[0],
            "mpmath": mpmath.__version__,
            "mpmath_dps": mpmath.mp.dps,
            "note": (
                "x = ppf(prob) (kind ppf) or isf(prob) (kind isf) by mpmath bisection on the exact "
                "doubles; pdf/cdf/sf by mpmath at the double x; quantile rows kept where the relative "
                "condition number <= %d or the root is exactly 0" % COND_MAX
            ),
            "skipped_ill_conditioned": skipped,
        },
        "cases": cases,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(doc, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print("wrote %d cases to %s" % (len(cases), out_path))
    print("skipped as ill-conditioned: %d" % len(skipped))
    for line in skipped:
        print("  " + line)


if __name__ == "__main__":
    main()
