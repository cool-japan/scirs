#!/usr/bin/env python3
"""Reference values for the likelihood-ratio statistic of
`scirs2_series::causality::granger::granger_test`.

Model: y_t on a constant, y_{t-1..t-p} (restricted) and additionally
x_{t-1..t-p} (unrestricted), for t = p .. N-1; with n = N - p rows,

    LR = n ln(RSS_restricted / RSS_unrestricted),   p-value = chi2.sf(LR, p).

The series is the deterministic one the Rust test builds (64-bit LCG, sum of
12 uniforms minus 6, two independent streams):

    x_t = 0.5 x_{t-1} + e_t,     y_t = 0.3 y_{t-1} + 0.4 x_{t-1} + u_t,

so both designs have full rank.  The regressions are solved from the doubles
in mpmath at 50 digits (normal equations) and cross-checked with NumPy's SVD
least squares.

Deterministic.  Usage (from the repository root):

    python3 scripts/reference_values/gen_series_granger.py
"""

import numpy as np
from mpmath import mp, mpf, gammainc, matrix, lu_solve, log

mp.dps = 50
MASK = (1 << 64) - 1


def pseudo_normal(state):
    acc = 0.0
    for _ in range(12):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        acc += (state >> 11) / float(1 << 53)
    return acc - 6.0, state


def series(n, seed_x, seed_y):
    x, y = [0.0] * n, [0.0] * n
    sx, sy = seed_x, seed_y
    for i in range(1, n):
        e, sx = pseudo_normal(sx)
        u, sy = pseudo_normal(sy)
        x[i] = 0.5 * x[i - 1] + e
        y[i] = 0.3 * y[i - 1] + 0.4 * x[i - 1] + u
    return x, y


def rss(design, y):
    rows, k = len(design), len(design[0])
    xtx, xty = matrix(k, k), matrix(k, 1)
    for i in range(rows):
        for a in range(k):
            xty[a] += design[i][a] * y[i]
            for b in range(k):
                xtx[a, b] += design[i][a] * design[i][b]
    beta = lu_solve(xtx, xty)
    return sum((y[i] - sum(design[i][a] * beta[a] for a in range(k))) ** 2 for i in range(rows))


def granger_lr(x, y, lag):
    n = len(x) - lag
    target = [mpf(y[lag + i]) for i in range(n)]
    restricted = [[mpf(y[lag + i - l]) for l in range(1, lag + 1)] + [mpf(1)] for i in range(n)]
    unrestricted = [
        [mpf(y[lag + i - l]) for l in range(1, lag + 1)]
        + [mpf(x[lag + i - l]) for l in range(1, lag + 1)]
        + [mpf(1)]
        for i in range(n)
    ]
    return n * log(rss(restricted, target) / rss(unrestricted, target))


def granger_lr_numpy(x, y, lag):
    x, y = np.asarray(x), np.asarray(y)
    n = len(x) - lag
    target = y[lag:]
    ylags = [y[lag - l:len(y) - l] for l in range(1, lag + 1)]
    xlags = [x[lag - l:len(x) - l] for l in range(1, lag + 1)]
    out = []
    for cols in (ylags + [np.ones(n)], ylags + xlags + [np.ones(n)]):
        design = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        out.append(float(((target - design @ beta) ** 2).sum()))
    return n * np.log(out[0] / out[1])


def sf(v, df):
    return gammainc(mpf(df) / 2, mpf(v) / 2, mp.inf, regularized=True)


print("(N, lag, LR, p)   seeds 20240607 / 977")
for n, lag in ((100, 1), (100, 2), (200, 4), (300, 8)):
    x, y = series(n, 20240607, 977)
    lr = granger_lr(x, y, lag)
    check = granger_lr_numpy(x, y, lag)
    assert abs(float(lr) - check) < 1e-10 * abs(check), (lr, check)
    print("  (%d, %d, %s, %s)," % (n, lag, mp.nstr(lr, 17), mp.nstr(sf(lr, lag), 17)))
