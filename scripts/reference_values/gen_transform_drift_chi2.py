#!/usr/bin/env python3
"""Reference values for the chi-square drift test of
`scirs2_transform::monitoring` (`TransformationMonitor::chi_square_test`).

The test bins the pooled sample at its deciles (duplicate edges merged), keeps
the bins whose expected count exceeds 5 in both samples, and applies the
chi-square test of homogeneity to the 2 x K table of the retained bins:

    stat = sum_ij (O_ij - E_ij)^2 / E_ij,  E_ij = row_i col_j / total,  df = K - 1.

The binning below is a port of the Rust binning (it only decides which integer
counts enter the table); the statistic, the degrees of freedom and the p-value
come from `scipy.stats.chi2_contingency(table, correction=False)`, and the
p-value again from mpmath at 40 digits.

Deterministic.  Usage (from the repository root):

    python3 scripts/reference_values/gen_transform_drift_chi2.py
"""

import sys

import numpy as np
from mpmath import mp, mpf, gammainc
from scipy.stats import chi2_contingency

mp.dps = 40
MASK = (1 << 64) - 1
EPS = sys.float_info.epsilon


def pseudo_normal(state):
    acc = 0.0
    for _ in range(12):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        acc += (state >> 11) / float(1 << 53)
    return acc - 6.0, state


def normal_sample(n, seed, shift=0.0):
    out, state = [], seed
    for _ in range(n):
        z, state = pseudo_normal(state)
        out.append(z + shift)
    return out


def discrete_sample(n, seed, cuts):
    # integer categories 0 .. len(cuts): the category is the number of cuts below the draw
    out, state = [], seed
    for _ in range(n):
        z, state = pseudo_normal(state)
        out.append(float(sum(1 for c in cuts if z > c)))
    return out


def edges_of(pooled, n_bins=10):
    data = sorted(pooled)
    raw = [data[int((len(data) - 1) * (i / n_bins))] for i in range(n_bins + 1)]
    kept = [raw[0]]
    for v in raw[1:]:
        if abs(v - kept[-1]) >= EPS:
            kept.append(v)
    return kept


def counts_of(sample, edges):
    counts = [0] * (len(edges) - 1)
    for v in sample:
        placed = False
        for i in range(len(edges) - 1):
            last = i == len(edges) - 2
            if (edges[i] <= v <= edges[i + 1]) if last else (edges[i] <= v < edges[i + 1]):
                counts[i] += 1
                placed = True
                break
        if not placed:
            if v < edges[0]:
                counts[0] += 1
            elif v > edges[-1]:
                counts[-1] += 1
    return counts


def reference(ref, new):
    edges = edges_of(ref + new)
    c_ref, c_new = counts_of(ref, edges), counts_of(new, edges)
    n_ref, n_new = len(ref), len(new)
    total = n_ref + n_new
    used = [
        i for i in range(len(c_ref))
        if (c_ref[i] + c_new[i]) * n_ref / total > 5.0 and (c_ref[i] + c_new[i]) * n_new / total > 5.0
    ]
    if len(used) < 2:
        return len(c_ref), len(used), None
    table = np.array([[c_ref[i] for i in used], [c_new[i] for i in used]])
    stat, p, dof, _ = chi2_contingency(table, correction=False)
    assert dof == len(used) - 1
    p_mp = gammainc(mpf(dof) / 2, mpf(stat) / 2, mp.inf, regularized=True)
    assert abs(float(p_mp) - p) <= 1e-12 * p
    return len(c_ref), len(used), (stat, p_mp, dof)


CASES = [
    ("same_300_200", lambda: (normal_sample(300, 20240607), normal_sample(200, 977))),
    ("shift_0.4_300_200", lambda: (normal_sample(300, 20240607), normal_sample(200, 977, 0.4))),
    ("shift_1.0_500_400", lambda: (normal_sample(500, 11), normal_sample(400, 13, 1.0))),
    ("discrete_150_60", lambda: (discrete_sample(150, 5, [-1.6, -0.9, -0.2, 0.3, 1.1, 1.9]),
                                 discrete_sample(60, 7, [-1.6, -0.9, -0.2, 0.3, 1.1, 1.9]))),
    ("tiny_40_12", lambda: (normal_sample(40, 3), normal_sample(12, 4))),
]

for name, make in CASES:
    ref, new = make()
    bins, used, result = reference(ref, new)
    if result is None:
        print("%-20s bins=%d used=%d -> statistic 0, p 1" % (name, bins, used))
    else:
        stat, p, dof = result
        print("%-20s bins=%d used=%d dof=%d stat=%s p=%s" % (name, bins, used, dof, repr(float(stat)), mp.nstr(p, 17)))
