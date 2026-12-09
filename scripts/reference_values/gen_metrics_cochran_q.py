#!/usr/bin/env python3
"""Reference values for `scirs2_metrics::evaluation::cochrans_q_test`.

Textbook Cochran's Q for explicit 0/1 matrices (rows = models / treatments,
columns = samples / blocks).  Prints the matrices, Q as an exact fraction and
the p-value; the constants of `test_cochrans_q_test_matches_textbook_statistic`
in `scirs2-metrics/src/evaluation/statistical.rs` are pasted from this output.

Two algebraically different forms must agree:
  Q = (k-1) (k sum_j G_j^2 - N^2) / (k N - sum_i L_i^2)
  Q = k (k-1) sum_j (G_j - N/k)^2 / sum_i L_i (k - L_i)
with G_j the total of model j, L_i the total of sample i, N the grand total.
p = chi2.sf(Q, k-1), from mpmath at 40 digits.  For k = 2, Q is McNemar's
statistic (b - c)^2 / (b + c) of the two discordant counts.

Deterministic.  Usage (from the repository root):

    python3 scripts/reference_values/gen_metrics_cochran_q.py
"""
from fractions import Fraction
from mpmath import mp, mpf, gammainc

mp.dps = 40

def cochran(m):
    k, n = len(m), len(m[0])
    g = [sum(row) for row in m]
    l = [sum(m[i][j] for i in range(k)) for j in range(n)]
    total = sum(g)
    q1 = Fraction((k - 1) * (k * sum(x * x for x in g) - total * total), k * total - sum(x * x for x in l))
    q2 = Fraction(k * (k - 1)) * sum((Fraction(x) - Fraction(total, k)) ** 2 for x in g) / sum(x * (k - x) for x in l)
    assert q1 == q2, (q1, q2)
    return q1

def bits(seed, count):
    # deterministic 0/1 stream (SplitMix64), written out as literals below
    out, state = [], seed
    mask = (1 << 64) - 1
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z ^= z >> 31
        out.append(z)
    return out

doc = [
    [1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
    [1, 1, 1, 0, 1, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 1, 1, 1, 0, 0],
]
# 4 models x 16 samples with success rates 0.9 / 0.7 / 0.5 / 0.2
rates = [0.9, 0.7, 0.5, 0.2]
stream = bits(2026, 4 * 16)
skewed = [[1 if stream[i * 16 + j] / 2.0**64 < rates[i] else 0 for j in range(16)] for i in range(4)]
# 2 models x 24 samples (k = 2: equals McNemar without correction)
stream = bits(7, 2 * 24)
pair = [[1 if stream[i * 24 + j] / 2.0**64 < (0.8, 0.35)[i] else 0 for j in range(24)] for i in range(2)]
b = sum(1 for j in range(24) if pair[0][j] == 1 and pair[1][j] == 0)
c = sum(1 for j in range(24) if pair[0][j] == 0 and pair[1][j] == 1)

for name, m in (("doc", doc), ("skewed", skewed), ("pair", pair)):
    k = len(m)
    q = cochran(m)
    p = gammainc(mpf(k - 1) / 2, mpf(q.numerator) / q.denominator / 2, mp.inf, regularized=True)
    print(name, "k =", k, "n =", len(m[0]))
    for row in m:
        print("    [" + ", ".join("%d.0" % v for v in row) + "],")
    print("  Q =", q, "=", mp.nstr(mpf(q.numerator) / q.denominator, 17), " p =", mp.nstr(p, 17))
print("pair: b, c =", b, c, " McNemar (b-c)^2/(b+c) =", Fraction((b - c) ** 2, b + c))
