#!/usr/bin/env python3
"""Reference values for Engle's ARCH-LM test in scirs2-series
(`volatility::arch_lm_test`, `volatility::arch::engle_test`,
`diagnostics::arch_test`).

Textbook statistic: regress e_t^2 on a constant and e_{t-1}^2 .. e_{t-q}^2 for
t = q+1 .. n; LM = (n - q) R^2 with R^2 = 1 - RSS / TSS, TSS centred on the
mean of the n - q dependent values; p = chi2.sf(LM, q).

The series is the deterministic one the Rust tests build (64-bit LCG, sum of
12 uniforms minus 6, optionally multiplied by a slowly varying volatility
envelope).  The squares are formed in double precision, as the Rust code
does; the regression is solved from those doubles in mpmath at 50 digits
(normal equations) and cross-checked with NumPy's SVD least squares.  The
statistic does not depend on the scale of the series; the last block prints
it for the series multiplied by 1e-6 as a check.

Deterministic.  Usage (from the repository root):

    python3 scripts/reference_values/gen_series_arch_lm.py
"""

import math

import numpy as np
from mpmath import mp, mpf, gammainc, matrix, lu_solve

mp.dps = 50
MASK = (1 << 64) - 1


def pseudo_normal(state):
    acc = 0.0
    for _ in range(12):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        acc += (state >> 11) / float(1 << 53)
    return acc - 6.0, state


def series(n, seed, strong, scale=1.0):
    out, state = [], seed
    for t in range(n):
        z, state = pseudo_normal(state)
        if strong:
            z = z * math.exp(1.5 * math.sin(2.0 * math.pi * t / 150.0))
        out.append(z * scale)
    return out


def arch_lm(x, lags):
    sq = [v * v for v in x]  # doubles, as in the Rust code
    n = len(sq)
    rows = n - lags
    k = lags + 1
    design = [[mpf(1)] + [mpf(sq[lags + i - j]) for j in range(1, lags + 1)] for i in range(rows)]
    y = [mpf(sq[lags + i]) for i in range(rows)]
    xtx = matrix(k, k)
    xty = matrix(k, 1)
    for i in range(rows):
        for a in range(k):
            xty[a] += design[i][a] * y[i]
            for b in range(k):
                xtx[a, b] += design[i][a] * design[i][b]
    beta = lu_solve(xtx, xty)
    rss = sum((y[i] - sum(design[i][a] * beta[a] for a in range(k))) ** 2 for i in range(rows))
    mean = sum(y) / rows
    tss = sum((v - mean) ** 2 for v in y)
    return rows * (1 - rss / tss)


def arch_lm_numpy(x, lags):
    sq = np.asarray(x, dtype=float) ** 2
    sq = sq / sq.mean()
    n = len(sq)
    y = sq[lags:]
    design = np.column_stack([np.ones(n - lags)] + [sq[lags - j:n - j] for j in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss = float(((y - design @ beta) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    return (n - lags) * (1.0 - rss / tss)


def sf(x, df):
    return gammainc(mpf(df) / 2, mpf(x) / 2, mp.inf, regularized=True)


print("(strong, lags, LM, p)   n = 600, seed = 20240607")
for strong, lags in ((False, 4), (False, 12), (True, 6)):
    x = series(600, 20240607, strong)
    lm = arch_lm(x, lags)
    check = arch_lm_numpy(x, lags)
    assert abs(float(lm) - check) < 1e-10 * abs(check), (lm, check)
    print("  (%s, %d, %s, %s)," % (str(strong).lower(), lags, mp.nstr(lm, 17), mp.nstr(sf(lm, lags), 17)))

print("same series multiplied by 1e-6 (the statistic is scale free)")
for strong, lags in ((False, 4), (True, 6)):
    x = series(600, 20240607, strong, 1e-6)
    lm = arch_lm(x, lags)
    print("  (%s, %d, %s, %s)," % (str(strong).lower(), lags, mp.nstr(lm, 17), mp.nstr(sf(lm, lags), 17)))
