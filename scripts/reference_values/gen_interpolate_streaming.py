#!/usr/bin/env python3
"""Reference values for the streaming / online interpolators of `scirs2_interpolate`.

Types covered (Rust):
    streaming::StreamingRBFInterpolator     kernel exp(-r^2 / w^2)                       ("gauss_width")
    streaming_online::OnlineRbfInterpolator kernel exp(-r^2 / (2 sigma^2))               ("gauss_sigma")
    physics_informed::StreamingRbf          kernel 1 / sqrt(1 + (eps r)^2), n-D points   ("imq")
    streaming::OnlineSplineInterpolator     natural cubic spline of the window
    streaming::EnsembleStreamingInterpolator weighted mean of a spline and a Gaussian RBF

Documented model of every RBF type: after each update the window holds the most recent
`window` accepted points (FIFO), a new sample whose coordinates are bit-identical to a
stored one replaces it (and becomes the newest), and the model is

    s(x) = sum_i alpha_i k(x, x_i),   (K + D) alpha = y,   D = diag(lambda * gamma^-age_i)

(`lambda` = nugget, `gamma` = forget factor, 1 except for StreamingRbf, age 0 = newest
point).  An update is refused - and the window stays as it was - when the 1-norm condition
number |K + D|_1 |(K + D)^-1|_1 exceeds 1/eps (eps = 2^-52).  The power function is
P(x)^2 = k(x, x) - k(x)' (K + D)^-1 k(x).

Every system is solved at 60 digits (mpmath LU); the exact 1-norm condition number, the
Lebesgue value Lambda(q) = |(K + D)^-1 k(q)|_1, |alpha|_1, sum_i |alpha_i k(q, x_i)| and
sum_i |alpha_i k(q, x_i) ln k(q, x_i)| (the kernel values themselves carry a relative rounding
error of about eps |ln k|) are recorded so that the test can state its tolerance as a bound of the rounding error of a
backward-stable Cholesky solve.  Cases are chosen so that every accepted system has
kappa < 1e13 and every refused one kappa > 100/eps: nothing lies near the boundary 1/eps.

Spline: the natural cubic spline (S'' = 0 at both ends) of the window sorted by x, extended
outside [x_min, x_max] by its end polynomials (scipy.interpolate.CubicSpline with
bc_type='natural', extrapolate=True, used as a cross-check at 1e-9).  Recorded: the exact
1-norm condition number of the tridiagonal system of the second derivatives and the Lebesgue
value sum_j |l_j(q)| of the cardinal natural splines.

Writes ``scirs2-interpolate/tests/data/streaming_reference.json``, read by
``scirs2-interpolate/tests/streaming_reference.rs``.  Every input is the ``repr`` of a double,
every result is written with 17 significant digits.  Deterministic: no random numbers, no
timestamps.

Usage (from the repository root):

    python3 scripts/reference_values/gen_interpolate_streaming.py
"""

import json
import math
import os

import mpmath
from mpmath import mp, mpf
import numpy as np
from scipy.interpolate import CubicSpline

mp.dps = 60

EPS = mpf(2) ** -52
ACCEPT_LIMIT = mpf("1e13")
REFUSE_LIMIT = 100 / EPS


def r17(v):
    return mpmath.nstr(mpf(v), 17, min_fixed=-1, max_fixed=-1, strip_zeros=False)


def rep(v):
    return repr(float(v))


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


# ---------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------


def kernel(kind, param, a, b):
    p = mpf(param)
    r2 = mpf(0)
    for ai, bi in zip(a, b):
        d = mpf(ai) - mpf(bi)
        r2 += d * d
    if kind == "gauss_width":
        return mpmath.exp(-r2 / (p * p))
    if kind == "gauss_sigma":
        return mpmath.exp(-r2 / (2 * p * p))
    if kind == "imq":
        return 1 / mpmath.sqrt(1 + p * p * r2)
    raise ValueError(kind)


def norm1(m):
    return max(sum(abs(m[i, j]) for i in range(m.rows)) for j in range(m.cols))


def rbf_state(case, window):
    """Model quantities of the window (list of (point, value), oldest first)."""
    kind, param = case["kernel"], case["param"]
    lam, gamma = mpf(case["nugget"]), mpf(case["forget"])
    n = len(window)
    a = mpmath.matrix(n, n)
    diag = []
    for i in range(n):
        age = n - 1 - i
        d = lam * gamma ** (-age)
        diag.append(d)
        for j in range(n):
            a[i, j] = kernel(kind, param, window[i][0], window[j][0])
        a[i, i] += d
    inv = mpmath.inverse(a)
    kappa = norm1(a) * norm1(inv)
    return a, inv, kappa, max(diag)


def rbf_case(case):
    window = []
    steps = []
    queries = case["queries"]
    for point, value in case["stream"]:
        dup = [i for i, (p, _) in enumerate(window) if tuple(p) == tuple(point)]
        candidate = list(window)
        if dup:
            del candidate[dup[0]]
            outcome = "replaced"
        elif len(candidate) == case["window"]:
            del candidate[0]
            outcome = "evicted"
        else:
            outcome = "added"
        candidate.append((point, value))
        _, _, kappa_c, _ = rbf_state(case, candidate)
        if kappa_c > REFUSE_LIMIT:
            outcome = "refused"
        elif kappa_c < ACCEPT_LIMIT:
            window = candidate
        else:
            raise SystemExit(f"{case['name']}: condition number {kappa_c} too close to 1/eps")
        a, inv, kappa, lam_max = rbf_state(case, window)
        n = len(window)
        y = mpmath.matrix([mpf(v) for _, v in window])
        alpha = inv * y
        step = {
            "outcome": outcome,
            "window_points": [[rep(c) for c in p] for p, _ in window],
            "kappa": r17(kappa),
            "lambda_max": r17(lam_max),
            "alpha_l1": r17(sum(abs(alpha[i]) for i in range(n))),
            "pred": [],
            "p2": [],
            "lebesgue": [],
            "abs_sum": [],
            "abs_sum_log": [],
        }
        for q in queries:
            k = mpmath.matrix([kernel(case["kernel"], case["param"], q, p) for p, _ in window])
            beta = inv * k
            s = sum(alpha[i] * k[i] for i in range(n))
            p2 = kernel(case["kernel"], case["param"], q, q) - sum(k[i] * beta[i] for i in range(n))
            step["pred"].append(r17(s))
            step["p2"].append(r17(p2))
            step["lebesgue"].append(r17(sum(abs(beta[i]) for i in range(n))))
            step["abs_sum"].append(r17(sum(abs(alpha[i] * k[i]) for i in range(n))))
            step["abs_sum_log"].append(
                r17(sum(abs(alpha[i] * k[i] * mpmath.log(k[i])) for i in range(n))))
        if outcome == "refused":
            step["refused_kappa"] = r17(kappa_c)
        steps.append(step)
    return steps


# ---------------------------------------------------------------------------------------------
# natural cubic spline
# ---------------------------------------------------------------------------------------------


def natural_second_derivatives(xs, ys):
    """Second derivatives M (M_0 = M_{n-1} = 0) and the 1-norm condition number of the system."""
    n = len(xs)
    m = [mpf(0)] * n
    if n < 3:
        return m, mpf(1)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    size = n - 2
    t = mpmath.matrix(size, size)
    rhs = mpmath.matrix(size, 1)
    for i in range(1, n - 1):
        r = i - 1
        t[r, r] = 2 * (h[i - 1] + h[i])
        if r > 0:
            t[r, r - 1] = h[i - 1]
        if r < size - 1:
            t[r, r + 1] = h[i]
        rhs[r] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    sol = mpmath.lu_solve(t, rhs)
    for i in range(size):
        m[i + 1] = sol[i]
    kappa = norm1(t) * norm1(mpmath.inverse(t))
    return m, kappa


def spline_eval(xs, ys, m, q):
    n = len(xs)
    if q <= xs[0]:
        i = 0
    elif q >= xs[n - 1]:
        i = n - 2
    else:
        i = max(j for j in range(n - 1) if xs[j] <= q)
    h = xs[i + 1] - xs[i]
    a = xs[i + 1] - q
    b = q - xs[i]
    return (m[i] * a ** 3 + m[i + 1] * b ** 3) / (6 * h) + (ys[i] / h - m[i] * h / 6) * a + (
        ys[i + 1] / h - m[i + 1] * h / 6
    ) * b


def spline_case(case):
    window = []
    steps = []
    for x, y in case["stream"]:
        dup = [i for i, (p, _) in enumerate(window) if p == x]
        if dup:
            del window[dup[0]]
            outcome = "replaced"
        elif len(window) == case["window"]:
            del window[0]
            outcome = "evicted"
        else:
            outcome = "added"
        window.append((x, y))
        srt = sorted(window)
        xs = [mpf(p) for p, _ in srt]
        ys = [mpf(v) for _, v in srt]
        step = {
            "outcome": outcome,
            "window_points": [[rep(p)] for p, _ in window],
            "window_values": [rep(v) for _, v in window],
            "pred": [],
            "lebesgue": [],
        }
        if len(window) >= 2:
            m, kappa = natural_second_derivatives(xs, ys)
            step["kappa"] = r17(kappa)
            cardinals = []
            for j in range(len(xs)):
                e = [mpf(1) if i == j else mpf(0) for i in range(len(xs))]
                mj, _ = natural_second_derivatives(xs, e)
                cardinals.append((e, mj))
            sp = CubicSpline(
                np.array([float(p) for p, _ in srt]),
                np.array([float(v) for _, v in srt]),
                bc_type="natural",
            ) if len(srt) >= 2 else None
            for q in case["queries"]:
                val = spline_eval(xs, ys, m, mpf(q))
                leb = sum(abs(spline_eval(xs, e, mj, mpf(q))) for e, mj in cardinals)
                ref = float(sp(q))
                scale = max(abs(float(v)) for v in ys)
                assert abs(ref - float(val)) <= 1e-9 * max(1.0, scale) * float(leb), (
                    case["name"], q, ref, float(val))
                step["pred"].append(r17(val))
                step["lebesgue"].append(r17(leb))
        steps.append(step)
    return steps


# ---------------------------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------------------------


def trend(x):
    return 0.5 * x + math.sin(x)


def wave(x):
    return math.cos(1.3 * x) - 0.25 * x


def stream_1d(xs, f):
    return [([x], f(x)) for x in xs]


def rbf_cases():
    trend_x = [0.0, 0.7, 1.3, 2.1, 2.6, 3.4, 4.0, 4.9, 5.5, 6.2, 6.8, 7.5]
    unordered_x = [2.0, -1.0, 0.5, 3.5, -2.25, 1.25, 0.0, 2.75, -0.5, 1.75]
    dup_stream = [([0.0], 1.0), ([1.0], 2.0), ([2.0], 0.5), ([1.0], 3.0), ([3.0], 1.5),
                  ([2.0], -0.5), ([4.0], 0.25), ([3.0], 2.5), ([5.0], 1.0)]
    near_ok = [([0.0], 1.0), ([1.0], 0.5), ([1.0 + 2.0 ** -18], 0.75), ([2.0], 1.25), ([3.0], 0.0)]
    near_bad = [([0.0], 1.0), ([1.0], 0.5), ([1.0 + 2.0 ** -32], 0.75), ([2.0], 1.25),
                ([1.0 - 2.0 ** -33], 0.25), ([3.0], 0.0)]
    # a kernel 1000 times wider than the spacing: kappa grows by ~1e6 per point
    wide_stream = [([0.0], 1.0), ([1.0], 2.0), ([2.0], 0.5), ([3.0], 1.5), ([2.5], 0.0),
                   ([2.0], 1.0), ([1.0], -1.0), ([0.5], 0.0)]
    q1 = [-0.5, 0.0, 0.35, 1.0, 1.7, 2.45, 3.0, 4.2, 5.8, 7.0, 8.0]
    q_unordered = [-2.5, -1.0, -0.2, 0.8, 1.5, 2.2, 3.1, 4.0]
    q_dup = [-0.5, 0.5, 1.0, 1.5, 2.5, 3.0, 4.5, 5.5]
    q_near = [0.5, 1.0, 1.0 + 2.0 ** -19, 1.5, 2.5, 3.5]
    q_dense = [-1.0, 0.25, 1.25, 2.25, 3.75]
    cases = []

    def add(name, types, kernel, param, nugget, window, stream, queries, forget=1.0):
        cases.append({
            "name": name, "types": types, "kernel": kernel, "param": param,
            "nugget": nugget, "forget": forget, "window": window,
            "stream": stream, "queries": [[q] if not isinstance(q, list) else q for q in queries],
        })

    # StreamingRBFInterpolator (exp(-r^2/w^2))
    add("trend_window5", ["streaming_rbf"], "gauss_width", 0.9, 0.0, 5,
        stream_1d(trend_x, trend), q1)
    add("unordered_window4_nugget", ["streaming_rbf"], "gauss_width", 1.1, 0.01, 4,
        stream_1d(unordered_x, wave), q_unordered)
    add("duplicates_window4", ["streaming_rbf"], "gauss_width", 0.8, 0.0, 4, dup_stream, q_dup)
    add("near_coincident_accepted", ["streaming_rbf"], "gauss_width", 1.0, 0.0, 8, near_ok, q_near)
    add("near_coincident_refused", ["streaming_rbf"], "gauss_width", 1.0, 0.0, 8, near_bad, q_near)
    add("near_coincident_nugget", ["streaming_rbf"], "gauss_width", 1.0, 1e-6, 8, near_bad, q_near)
    add("wide_kernel_refused", ["streaming_rbf"], "gauss_width", 1000.0, 0.0, 8, wide_stream,
        q_dense)
    # OnlineRbfInterpolator (exp(-r^2/(2 sigma^2))), both strategies
    for strategy in ("incremental", "full"):
        add(f"online_trend_window6_{strategy}", [f"online_rbf_{strategy}"], "gauss_sigma", 0.7,
            0.0, 6, stream_1d(trend_x + [8.1, 8.6, 9.4, 10.0], trend), q1 + [9.0, 9.7])
        add(f"online_duplicates_{strategy}", [f"online_rbf_{strategy}"], "gauss_sigma", 0.6, 0.0,
            4, dup_stream, q_dup)
        add(f"online_near_refused_{strategy}", [f"online_rbf_{strategy}"], "gauss_sigma", 0.7,
            0.0, 8, near_bad, q_near)
        add(f"online_wide_refused_{strategy}", [f"online_rbf_{strategy}"], "gauss_sigma", 700.0,
            0.0, 8, wide_stream, q_dense)
        add(f"online_unordered_nugget_{strategy}", [f"online_rbf_{strategy}"], "gauss_sigma",
            0.8, 0.001, 5, stream_1d(unordered_x, wave), q_unordered)
    # StreamingRbf (2-D inverse multiquadric)
    pts = [[halton(i + 1, 2) * 2.0, halton(i + 1, 3) * 2.0] for i in range(14)]
    def field(p):
        return math.sin(p[0]) + 0.5 * p[1] * p[1] - 0.25 * p[0] * p[1]
    stream2 = [(p, field(p)) for p in pts]
    stream2_dup = stream2[:5] + [(pts[2], 4.0)] + stream2[5:9] + [(pts[7], -1.0)] + stream2[9:]
    q2 = [[0.1, 0.2], [1.0, 1.0], [pts[3][0], pts[3][1]], [1.9, 0.4], [0.6, 1.7], [2.3, 2.1]]
    add("imq2d_window6", ["physics_rbf"], "imq", 1.5, 0.0, 6, stream2, q2)
    add("imq2d_duplicates_window5", ["physics_rbf"], "imq", 2.0, 0.0, 5, stream2_dup, q2)
    add("imq2d_nugget_forget", ["physics_rbf"], "imq", 1.5, 1e-4, 6, stream2, q2, forget=0.8)
    add("imq2d_smooth_window8", ["physics_rbf"], "imq", 1.0, 0.05, 8, stream2, q2)
    return cases


def spline_cases():
    trend_x = [0.0, 0.7, 1.3, 2.1, 2.6, 3.4, 4.0, 4.9, 5.5, 6.2]
    unordered_x = [2.0, -1.0, 0.5, 3.5, -2.25, 1.25, 0.0, 2.75, -0.5]
    cases = []

    def add(name, window, stream, queries):
        cases.append({"name": name, "window": window, "stream": stream, "queries": queries})

    add("spline_trend_window6", 6, [(x, trend(x)) for x in trend_x],
        [-0.5, 0.35, 1.7, 2.45, 3.0, 4.4, 5.8, 6.5])
    add("spline_unordered_window5", 5, [(x, wave(x)) for x in unordered_x],
        [-2.5, -1.0, -0.2, 0.8, 1.5, 2.2, 3.1, 4.0])
    add("spline_duplicates_window4", 4,
        [(0.0, 1.0), (1.0, 2.0), (2.0, 0.5), (1.0, 3.0), (3.0, 1.5), (2.0, -0.5), (4.0, 0.25),
         (3.0, 2.5), (5.0, 1.0)],
        [-0.5, 0.5, 1.0, 1.5, 2.5, 3.0, 4.5, 5.5])
    add("spline_near_coincident", 6,
        [(0.0, 1.0), (1.0, 0.5), (1.0 + 2.0 ** -20, 0.5 + 2.0 ** -21), (2.0, 1.25), (3.0, 0.0)],
        [0.5, 1.0, 1.0 + 2.0 ** -21, 1.5, 2.5, 3.25])
    return cases


def ensemble_case():
    xs = [0.0, 0.7, 1.3, 2.1, 2.6, 3.4, 4.0, 4.9]
    return {
        "name": "ensemble_spline_rbf",
        "window": 5,
        "width": 0.9,
        "weights": [1.0, 3.0],
        "stream": [(x, trend(x)) for x in xs],
        "queries": [0.35, 1.7, 2.45, 3.0, 4.4],
    }


def main():
    out_rbf = []
    for case in rbf_cases():
        steps = rbf_case(case)
        out_rbf.append({
            "name": case["name"],
            "types": case["types"],
            "kernel": case["kernel"],
            "param": rep(case["param"]),
            "nugget": rep(case["nugget"]),
            "forget": rep(case["forget"]),
            "window": case["window"],
            "stream": [[[rep(c) for c in p], rep(v)] for p, v in case["stream"]],
            "queries": [[rep(c) for c in q] for q in case["queries"]],
            "steps": steps,
        })
    out_spline = []
    for case in spline_cases():
        steps = spline_case(case)
        out_spline.append({
            "name": case["name"],
            "window": case["window"],
            "stream": [[rep(x), rep(y)] for x, y in case["stream"]],
            "queries": [rep(q) for q in case["queries"]],
            "steps": steps,
        })
    ens = ensemble_case()
    w = [mpf(v) for v in ens["weights"]]
    wsum = sum(w)
    spl = spline_case({"name": "ens_spline", "window": ens["window"], "stream": ens["stream"],
                       "queries": ens["queries"]})
    rbf = rbf_case({"name": "ens_rbf", "kernel": "gauss_width", "param": ens["width"],
                    "nugget": 0.0, "forget": 1.0, "window": ens["window"],
                    "stream": [([x], y) for x, y in ens["stream"]],
                    "queries": [[q] for q in ens["queries"]]})
    ens_steps = []
    for s_step, r_step in zip(spl, rbf):
        step = {"spline": s_step, "rbf": r_step, "pred": []}
        if s_step["pred"]:
            for sv, rv in zip(s_step["pred"], r_step["pred"]):
                step["pred"].append(r17((w[0] * mpf(sv) + w[1] * mpf(rv)) / wsum))
        ens_steps.append(step)
    out_ens = {
        "name": ens["name"],
        "window": ens["window"],
        "width": rep(ens["width"]),
        "weights": [rep(v) for v in ens["weights"]],
        "stream": [[rep(x), rep(y)] for x, y in ens["stream"]],
        "queries": [rep(q) for q in ens["queries"]],
        "steps": ens_steps,
    }
    doc = {
        "generator": "scripts/reference_values/gen_interpolate_streaming.py",
        "mpmath_dps": mp.dps,
        "eps": rep(2.0 ** -52),
        "rbf_cases": out_rbf,
        "spline_cases": out_spline,
        "ensemble": out_ens,
    }
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, "scirs2-interpolate", "tests", "data", "streaming_reference.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    n_steps = sum(len(c["steps"]) for c in out_rbf) + sum(len(c["steps"]) for c in out_spline)
    refused = sum(1 for c in out_rbf for s in c["steps"] if s["outcome"] == "refused")
    print(f"wrote {path}: {len(out_rbf)} RBF cases, {len(out_spline)} spline cases, "
          f"{n_steps} steps ({refused} refused updates), ensemble {len(ens_steps)} steps")


if __name__ == "__main__":
    main()
