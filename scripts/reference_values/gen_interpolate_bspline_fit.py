#!/usr/bin/env python3
"""Reference values for B-spline fitting (`scirs2_interpolate::bspline`, `bspline_modules::factory`).

SciPy 1.17.0 / NumPy 2.4.2 / mpmath 1.3.0.

(a) "lsq": scipy.interpolate.make_lsq_spline(x, y, t, k, w) (default method "qr") for
    k = 1, 2, 3, 5 on clamped knot vectors with few and many (geometrically clustered) interior
    knots, an interior knot of multiplicity 2 and of multiplicity k, and unclamped (uniform)
    knots with the data filling the base interval [t[k], t[n]]; unweighted and weighted;
    data that lie in the spline space (the fit must reproduce the generating coefficients),
    noisy data, and a few deliberately ill-conditioned fits (degree 5, clustered knots) on
    which the normal equations lose about twice the digits of a QR solve.  Besides SciPy's
    coefficients every case stores the EXACT least-squares coefficients (mpmath, 60 digits,
    Householder QR on the design matrix evaluated in mpmath), the 2-norm condition number of
    the weighted design matrix `kappa` and `rho = |r| / (|A| |c|)` (r: residual of the exact
    solution): the error of any backward stable solver is bounded by about
    `m u (kappa + kappa^2 rho)` relative to `|c|` (Golub & Van Loan, Thm 5.3.1; Higham, Thm 20.1),
    which is the tolerance used by the Rust test.  SciPy's weights multiply the RESIDUALS:
    the minimised quantity is sum_j (w_j (S(x_j) - y_j))^2.

(b) "lsq_invalid": inputs on which SciPy raises (ValueError / RuntimeError) or returns a
    non-finite / arbitrary answer (rank deficient design matrix: Schoenberg-Whitney conditions
    violated); the Rust function must return an error for each of them.  "lsq_accepted":
    inputs SciPy accepts that look unusual (repeated abscissae, zero / negative weights).

(c) "smoothing": scipy.interpolate.make_smoothing_spline(x, y, w, lam) for fixed `lam`
    (knot vector, B-spline coefficients, values / first / second derivative on a grid inside
    and outside the data range) and with `lam = None` (generalized cross-validation: SciPy's
    chosen lambda, `scipy.interpolate._bsplines._compute_optimal_gcv_parameter`, and the
    spline).  Independent of SciPy the table holds the values of the natural smoothing spline
    at the data points from a dense mpmath solve of the Reinsch system
    `(W + lam Q R^-1 Q^T) g = W y`  (Green & Silverman, Nonparametric Regression and
    Generalized Linear Models, sec. 2.3; minimiser of sum w_i (y_i - g_i)^2 + lam int g''^2),
    and the generalized cross-validation score evaluated densely at several lambdas
    (`GCV(lam) = (|y - S y|^2 / n) / (1 - tr S / n)^2`; it is asserted here that SciPy's `_gcv`
    computes exactly this).

(d) "auto": `make_auto_bspline`: the documented knot rule re-implemented here in Python (a
    clamped knot vector with interior knots at data quantile positions) fitted with
    make_lsq_spline.

Deterministic, no random numbers.  Writes ``scirs2-interpolate/tests/data/bspline_fit_reference.json``
(read by ``scirs2-interpolate/tests/bspline_fit_reference.rs``).  Inputs: repr of doubles
(strings); results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_bspline_fit.py
"""

import json
import math
import os

import mpmath as mp
import numpy as np
import scipy
from scipy.interpolate import BSpline, make_lsq_spline, make_smoothing_spline
from scipy.interpolate import _bsplines as _bs

mp.mp.dps = 60
U = 2.0 ** -53


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


def halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def make_x(kind, m, a=-1.25, b=2.75):
    if kind == "uniform":
        x = np.linspace(a, b, m)
    elif kind == "halton":
        x = np.array(sorted(a + (b - a) * halton(i + 1, 2) for i in range(m)))
        x[0], x[-1] = a, b
    elif kind == "geometric":
        r = 1.12
        x = np.array([a + (b - a) * (r ** i - 1.0) / (r ** (m - 1) - 1.0) for i in range(m)])
    else:
        raise ValueError(kind)
    assert np.all(np.diff(x) > 0)
    return x


def smooth_f(x):
    return np.sin(1.3 * x) + 0.2 * np.exp(0.4 * x)


def noise(m):
    return np.array([0.07 * math.sin(2.7 * i + 0.4) + 0.03 * math.cos(5.1 * i) for i in range(m)])


def weights(m):
    return np.array([0.5 + 2.5 * halton(i + 1, 3) for i in range(m)])


# ----------------------------------------------------------------------------------------------
# exact (mpmath) least squares with a B-spline design matrix
# ----------------------------------------------------------------------------------------------
def mp_design_row(x, t, k, n):
    """Non-zero B-spline values at x as {column: value}; the span convention of BSpline
    (right continuous, the last non-empty interval at the right end of the base interval)."""
    x = mp.mpf(x)
    tt = [mp.mpf(float(v)) for v in t]
    span = k
    for i in range(k, n):
        if tt[i] <= x:
            span = i
    if x >= tt[n]:
        span = max(i for i in range(k, n) if tt[i] < tt[i + 1])
    vals = [mp.mpf(0)] * (k + 1)
    vals[0] = mp.mpf(1)
    left = [mp.mpf(0)] * (k + 1)
    right = [mp.mpf(0)] * (k + 1)
    for j in range(1, k + 1):
        left[j] = x - tt[span + 1 - j]
        right[j] = tt[span + j] - x
        saved = mp.mpf(0)
        for r in range(j):
            den = right[r + 1] + left[j - r]
            tmp = vals[r] / den if den != 0 else mp.mpf(0)
            vals[r] = saved + right[r + 1] * tmp
            saved = left[j - r] * tmp
        vals[j] = saved
    return {span - k + i: vals[i] for i in range(k + 1)}


def mp_lsq(x, y, t, k, w):
    n = len(t) - k - 1
    m = len(x)
    A = mp.zeros(m, n)
    b = mp.zeros(m, 1)
    for i in range(m):
        wi = mp.mpf(float(w[i]))
        for j, v in mp_design_row(x[i], t, k, n).items():
            A[i, j] = wi * v
        b[i] = wi * mp.mpf(float(y[i]))
    sol, _res = mp.qr_solve(A, b)
    return [sol[j] for j in range(n)]


def lsq_record(name, x, y, t, k, w, tag):
    n = len(t) - k - 1
    wv = np.ones_like(x) if w is None else w
    spl = make_lsq_spline(x, y, t, k, None if w is None else w)
    exact = mp_lsq(x, y, t, k, wv)
    exact_f = np.array([float(v) for v in exact])
    A = BSpline.design_matrix(x, t, k).toarray() * wv[:, None]
    sv = np.linalg.svd(A, compute_uv=False)
    kappa = float(sv[0] / sv[-1])
    r = A @ exact_f - wv * y
    rho = float(np.linalg.norm(r) / (sv[0] * np.linalg.norm(exact_f)))
    scipy_err = float(np.max(np.abs(spl.c - exact_f)) / np.max(np.abs(exact_f)))
    # normal equations in double precision, for the record
    try:
        ne = np.linalg.solve(A.T @ A, A.T @ (wv * y))
        ne_err = float(np.max(np.abs(ne - exact_f)) / np.max(np.abs(exact_f)))
    except np.linalg.LinAlgError:
        ne_err = float("inf")
    rec = {
        "name": name, "tag": tag, "k": k, "m": len(x), "n": n,
        "x": [rp(v) for v in x], "y": [rp(v) for v in y], "t": [rp(v) for v in t],
        "w": None if w is None else [rp(v) for v in w],
        "scipy_c": [fm(v) for v in spl.c],
        "exact_c": [mp.nstr(v, 25) for v in exact],
        "kappa": fm(kappa), "rho": fm(rho),
        "scipy_rel_err_vs_exact": fm(scipy_err), "normal_eq_rel_err_vs_exact": fm(ne_err),
    }
    return rec, scipy_err, ne_err


def interior_set(kind, k):
    if kind == "few":
        return [0.35, 0.7]
    if kind == "many":
        return [round(((i + 1) / 13.0) ** 1.6, 6) for i in range(12)]
    if kind == "mult2":
        return [0.3, 0.5, 0.5, 0.8]
    if kind == "multk":
        return [0.3] + [0.55] * k + [0.85]
    raise ValueError(kind)


def lsq_cases():
    out = []
    worst_scipy = 0.0
    worst_ne = 0.0
    a, b = -1.25, 2.75
    for k in (1, 2, 3, 5):
        for kind in ("few", "many", "mult2", "multk", "unclamped"):
            if kind in ("mult2", "multk") and k < 2:
                continue
            if kind == "unclamped":
                # uniform knots, spacing h; base interval [t[k], t[n]]
                n_c = 9 + k
                t = np.array([-3.0 + 0.5 * i for i in range(n_c + k + 1)])
                lo, hi = float(t[k]), float(t[n_c])
            else:
                inter = [a + (b - a) * v for v in interior_set(kind, k)]
                t = np.array([a] * (k + 1) + inter + [b] * (k + 1))
                lo, hi = a, b
            n_c = len(t) - k - 1
            m = max(28, 3 * n_c // 2 + 12)
            xk = ("halton", "uniform", "geometric")[(k + len(kind)) % 3]
            x = make_x(xk, m, lo, hi)
            # (1) data inside the spline space, unweighted
            coef = np.array([math.sin(0.7 * i + 0.3) + 0.1 * i for i in range(n_c)])
            y_exact = BSpline(t, coef, k)(x)
            rec, e1, e2 = lsq_record("k%d/%s/%s/exact" % (k, kind, xk), x, y_exact, t, k, None, "exact")
            rec["generating_c"] = [rp(v) for v in coef]
            out.append(rec)
            worst_scipy, worst_ne = max(worst_scipy, e1), max(worst_ne, e2)
            # (2) noisy, unweighted
            y_noisy = smooth_f(x) + noise(m)
            rec, e1, e2 = lsq_record("k%d/%s/%s/noisy" % (k, kind, xk), x, y_noisy, t, k, None, "noisy")
            out.append(rec)
            worst_scipy, worst_ne = max(worst_scipy, e1), max(worst_ne, e2)
            # (3) noisy, weighted
            w = weights(m)
            rec, e1, e2 = lsq_record("k%d/%s/%s/noisy-weighted" % (k, kind, xk), x, y_noisy, t, k, w, "weighted")
            out.append(rec)
            worst_scipy, worst_ne = max(worst_scipy, e1), max(worst_ne, e2)
            # (4) exact data, weighted: weights must not change an exactly representable fit
            if k != 3:
                continue
            rec, e1, e2 = lsq_record("k%d/%s/%s/exact-weighted" % (k, kind, xk), x, y_exact, t, k, w, "exact-weighted")
            rec["generating_c"] = [rp(v) for v in coef]
            out.append(rec)
    # ill-conditioned fits: degree 5, 16 interior knots clustered geometrically at the left end,
    # data dense where the knots are
    for k, ratio, n_in, m in ((5, 1.45, 16, 120), (3, 1.9, 14, 100), (5, 2.2, 10, 90)):
        lo, hi = 0.0, 1.0
        pos = np.array([ratio ** i for i in range(n_in)])
        pos = (pos - pos[0]) / (pos[-1] - pos[0]) * 0.9 + 0.02
        t = np.array([lo] * (k + 1) + list(pos) + [hi] * (k + 1))
        brk = [lo] + list(pos) + [hi]
        pts = set(brk)
        for a0, b0 in zip(brk[:-1], brk[1:]):
            for f in (0.2, 0.5, 0.8):
                pts.add(a0 + f * (b0 - a0))
        pts |= set(float(v) ** 2.0 for v in (halton(i + 1, 2) for i in range(m - len(pts))))
        x = np.array(sorted(pts))
        y = np.cos(7.0 * x) + 0.3 * np.sin(23.0 * x ** 2) + noise(len(x))
        rec, e1, e2 = lsq_record("k%d/ill-conditioned/ratio%g" % (k, ratio), x, y, t, k, None, "ill-conditioned")
        out.append(rec)
        worst_scipy, worst_ne = max(worst_scipy, e1), max(worst_ne, e2)
    return out, worst_scipy, worst_ne


def lsq_invalid_cases():
    x = np.linspace(0.0, 1.0, 20)
    y = np.sin(x)
    k = 3
    t0 = np.array([0.0] * 4 + [0.3, 0.6] + [1.0] * 4)
    cases = []

    def add(name, x, y, t, k, w=None, kwargs=None):
        kwargs = kwargs or {}
        rec = {"name": name, "k": k, "x": [rp(v) for v in x], "y": [rp(v) for v in y],
               "t": [rp(v) for v in t], "w": None if w is None else [rp(v) for v in w]}
        try:
            s = make_lsq_spline(np.array(x, float), np.array(y, float), np.array(t, float), k,
                                None if w is None else np.array(w, float), **kwargs)
            c = np.asarray(s.c)
            rec["scipy"] = "nonfinite" if not np.all(np.isfinite(c)) else "accepted"
            if rec["scipy"] == "accepted":
                rec["scipy_c"] = [fm(v) for v in c]
        except Exception as exc:  # ValueError / RuntimeError: the message is kept for the record
            rec["scipy"] = "raises"
            rec["scipy_error"] = "%s: %s" % (type(exc).__name__, str(exc).split("\n")[0][:60])
        # SciPy accepts the Schoenberg-Whitney violation with y = 0 and returns an arbitrary
        # (zero) minimiser of a rank deficient problem: the Rust function must refuse it as well
        rec["expected"] = "ok" if rec["scipy"] == "accepted" and not name.startswith("Schoenberg-Whitney violated") else "error"
        cases.append(rec)

    add("x not sorted", x[::-1], y, t0, k)
    add("x one inversion", np.r_[x[:5], x[6], x[5], x[7:]], y, t0, k)
    add("fewer than k+1 points", x[:3], y[:3], t0, k)
    add("fewer points than coefficients (SciPy returns non-finite)", x[:6], y[:6], t0, k)
    add("t not sorted", x, y, np.array([0, 0, 0, 0, .6, .3, 1, 1, 1, 1.0]), k)
    add("x below t[k]", np.r_[-0.1, x], np.r_[0.0, y], t0, k)
    add("x above t[n]", np.r_[x, 1.1], np.r_[y, 0.0], t0, k)
    add("len(y) != len(x)", x, y[:-1], t0, k)
    add("len(w) != len(x)", x, y, t0, k, w=np.ones(19))
    add("too few knots (n < k+1)", x, y, np.array([0, 0, 0, 1, 1, 1.0]), k)
    add("nan in y", x, np.r_[y[:-1], np.nan], t0, k)
    add("nan in x", np.r_[x[:-1], np.nan], y, t0, k)
    add("nan in w", x, y, t0, k, w=np.r_[np.nan, np.ones(19)])
    add("inf in t", x, y, np.array([0, 0, 0, 0, np.inf, np.inf, np.inf, np.inf]), k)
    add("all weights zero (SciPy returns non-finite)", x, y, t0, k, w=np.zeros(20))
    # Schoenberg-Whitney violated: the support (0.31, 0.69) of one cubic B-spline contains no
    # data point (the data leave a gap (0.3, 0.7)); the design matrix is rank deficient
    xg = np.r_[np.linspace(0.0, 0.3, 10), np.linspace(0.7, 1.0, 10)]
    tg = np.array([0.0] * 4 + [0.31, 0.4, 0.5, 0.6, 0.69] + [1.0] * 4)
    A = BSpline.design_matrix(xg, tg, 3).toarray()
    assert np.linalg.matrix_rank(A) < A.shape[1]
    add("Schoenberg-Whitney violated (gap, y = 0)", xg, np.zeros(20), tg, k)
    add("Schoenberg-Whitney violated (gap, noisy y)", xg, smooth_f(xg), tg, k)
    # a gap in the data that does NOT violate the conditions (every support holds a point)
    xg2 = np.r_[np.linspace(0.0, 0.2, 10), np.linspace(0.8, 1.0, 10)]
    tg2 = np.array([0.0] * 4 + [0.4, 0.5, 0.6] + [1.0] * 4)
    assert np.linalg.matrix_rank(BSpline.design_matrix(xg2, tg2, 3).toarray()) == 7
    add("gap in the data, Schoenberg-Whitney satisfied", xg2, smooth_f(xg2), tg2, k)
    # accepted by SciPy, and unusual
    add("repeated abscissa", np.r_[x, x[-1]], np.r_[y, y[-1]], t0, k)
    add("zero weight at one point", x, y, t0, k, w=np.r_[0.0, np.ones(19)])
    add("negative weights", x, y, t0, k, w=-np.ones(20))
    add("exactly k+1 points, no interior knots", x[:4], y[:4], np.array([0.0] * 4 + [x[3]] * 4), k)
    add("exactly 2k+2 knots", x, y, np.array([0.0] * 4 + [1.0] * 4), k)
    # the weights multiply the residuals (SciPy): w = 2 everywhere gives the unweighted fit
    return cases


def smoothing_dense_reinsch(x, y, w, lam):
    """Values g_i of the natural cubic smoothing spline at the data, mpmath dense solve of
    (W + lam Q R^-1 Q^T) g = W y (Green & Silverman)."""
    n = len(x)
    xs = [mp.mpf(float(v)) for v in x]
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    Q = mp.zeros(n, n - 2)
    R = mp.zeros(n - 2, n - 2)
    for j in range(n - 2):
        Q[j, j] = 1 / h[j]
        Q[j + 1, j] = -1 / h[j] - 1 / h[j + 1]
        Q[j + 2, j] = 1 / h[j + 1]
        R[j, j] = (h[j] + h[j + 1]) / 3
        if j + 1 < n - 2:
            R[j, j + 1] = h[j + 1] / 6
            R[j + 1, j] = h[j + 1] / 6
    K = Q * mp.inverse(R) * Q.T
    W = mp.diag([mp.mpf(float(v)) for v in w])
    # the scale convention: lam * integral s''^2 with int s''^2 = g^T K g
    M = W + mp.mpf(float(lam)) * K
    rhs = W * mp.matrix([mp.mpf(float(v)) for v in y])
    return mp.lu_solve(M, rhs), K, W


def gcv_dense(x, y, w, lam):
    n = len(x)
    _, K, W = smoothing_dense_reinsch(x, y, w, lam)
    M = W + mp.mpf(float(lam)) * K
    S = mp.inverse(M) * W
    yy = mp.matrix([mp.mpf(float(v)) for v in y])
    r = yy - S * yy
    num = sum(v * v for v in r) / n
    tr = sum(S[i, i] for i in range(n))
    return num / (1 - tr / n) ** 2


def smoothing_cases():
    out = []
    specs = [(5, "uniform", False), (6, "halton", True), (9, "geometric", False), (12, "uniform", True),
             (20, "halton", False), (45, "halton", True)]
    lams = [0.0, 1e-3, 0.05, 1.0, 40.0, 1e4]
    for n, xk, weighted in specs:
        x = make_x(xk, n)
        y = smooth_f(x) + noise(n)
        w = weights(n) if weighted else None
        grid_in = np.array(sorted(set([float(v) for v in x] +
                                      [float(0.5 * (x[i] + x[i + 1])) for i in range(n - 1)])))
        span = x[-1] - x[0]
        grid_out = np.array([x[0] - 0.3 * span, x[0] - 0.01 * span, x[-1] + 0.01 * span, x[-1] + 0.4 * span])
        for lam in lams:
            if n > 12 and lam in (0.0, 0.05, 1e4):
                continue
            cap = {}
            real_sb = _bs.solve_banded

            def spy_sb(l_u, ab, b, *a, **kw):
                cap["ab"] = np.array(ab, copy=True)
                return real_sb(l_u, ab, b, *a, **kw)

            _bs.solve_banded = spy_sb
            try:
                s = make_smoothing_spline(x, y, w=w, lam=lam)
            finally:
                _bs.solve_banded = real_sb
            ab = cap["ab"]
            dense = np.zeros((n, n))
            for i in range(n):
                for j in range(max(0, i - 2), min(n, i + 3)):
                    dense[i, j] = ab[2 + i - j, j]
            rec = {"kappa": fm(np.linalg.cond(dense)), "name": "n%d/%s/%s/lam=%g" % (n, xk, "weighted" if weighted else "plain", lam), "n": n,
                   "lam": rp(lam), "x": [rp(v) for v in x], "y": [rp(v) for v in y],
                   "w": None if w is None else [rp(v) for v in w],
                   "t": [rp(v) for v in s.t], "c": [fm(v) for v in s.c],
                   "grid": [rp(v) for v in grid_in],
                   "value": [fm(v) for v in s(grid_in)],
                   "d1": [fm(v) for v in s(grid_in, 1)],
                   "d2": [fm(v) for v in s(grid_in, 2)],
                   "outside": [rp(v) for v in grid_out], "outside_value": [fm(v) for v in s(grid_out)]}
            if n <= 20:
                g, _, _ = smoothing_dense_reinsch(x, y, np.ones(n) if w is None else w, lam)
                rec["dense_g"] = [mp.nstr(v, 25) for v in g]
            out.append(rec)
    return out


def scipy_gcv_lambda(x, y, w):
    """SciPy's GCV choice, obtained by calling its private helper on the same banded system."""
    # replicate the construction in make_smoothing_spline up to the call of the helper
    captured = {}
    orig = _bs._compute_optimal_gcv_parameter

    def spy(X, wE, yy, ww):
        lam = orig(X, wE, yy, ww)
        captured["lam"] = float(lam)
        captured["X"], captured["wE"] = X.copy(), wE.copy()
        return lam

    _bs._compute_optimal_gcv_parameter = spy
    try:
        s = make_smoothing_spline(x, y, w=w, lam=None)
    finally:
        _bs._compute_optimal_gcv_parameter = orig
    return captured["lam"], s


def gcv_cases():
    out = []
    for n, xk, weighted in ((8, "uniform", False), (15, "halton", True), (30, "uniform", False),
                            (50, "geometric", True), (25, "halton", True)):
        x = make_x(xk, n)
        y = smooth_f(x) + (noise(n) * (3.0 if n == 25 else 1.0))
        w = weights(n) if weighted else None
        lam, s = scipy_gcv_lambda(x, y, w)
        # sensitivity of the spline to lambda (finite difference of SciPy's own spline)
        d = max(1e-6, 1e-6 * lam)
        sp = make_smoothing_spline(x, y, w=w, lam=lam + d)
        sm = make_smoothing_spline(x, y, w=w, lam=max(lam - d, 0.0))
        dc = float(np.max(np.abs(sp.c - sm.c)) / (lam + d - max(lam - d, 0.0)))
        grid = np.array(sorted(set([float(v) for v in x] + [float(0.5 * (x[i] + x[i + 1])) for i in range(n - 1)])))
        rec = {"name": "gcv/n%d/%s/%s" % (n, xk, "weighted" if weighted else "plain"), "n": n,
               "x": [rp(v) for v in x], "y": [rp(v) for v in y],
               "w": None if w is None else [rp(v) for v in w],
               "scipy_lam": fm(lam), "t": [rp(v) for v in s.t], "c": [fm(v) for v in s.c],
               "dc_dlam": fm(dc), "grid": [rp(v) for v in grid], "value": [fm(v) for v in s(grid)]}
        if n <= 30:
            wv = np.ones(n) if w is None else w
            pts = sorted(set([lam, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 0.5 * lam, 2.0 * lam]))
            curve = []
            for lm in pts:
                dense = float(gcv_dense(x, y, wv, lm))
                curve.append([rp(lm), fm(dense)])
            rec["gcv_dense"] = curve
        out.append(rec)
    return out


def check_scipy_gcv_is_dense_gcv():
    """Assert that SciPy's `_gcv` equals the dense GCV score (the definition used by the table)."""
    n = 14
    x = make_x("halton", n)
    y = smooth_f(x) + noise(n)
    w = weights(n)
    captured = {}
    orig = _bs._compute_optimal_gcv_parameter

    def spy(X, wE, yy, ww):
        captured["args"] = (X.copy(), wE.copy(), yy.copy(), ww.copy())
        return 0.05

    _bs._compute_optimal_gcv_parameter = spy
    try:
        make_smoothing_spline(x, y, w=w, lam=None)
    finally:
        _bs._compute_optimal_gcv_parameter = orig
    # evaluate SciPy's inner criterion through the minimiser's objective: re-create it by
    # running the real helper with a recording `minimize_scalar`
    import scipy.interpolate._bsplines as mod
    seen = []
    real_min = mod.minimize_scalar

    def rec_min(fun, **kw):
        def wrapped(lm, *a):
            v = fun(lm, *a)
            seen.append((float(lm), float(v)))
            return v
        return real_min(wrapped, **kw)

    mod.minimize_scalar = rec_min
    try:
        mod._compute_optimal_gcv_parameter(*captured["args"])
    finally:
        mod.minimize_scalar = real_min
    worst = 0.0
    for lm, v in seen[:6]:
        dense = float(gcv_dense(x, y, w, lm))
        worst = max(worst, abs(v - dense) / abs(dense))
    assert worst < 1e-9, "SciPy's _gcv differs from the dense GCV score: %g" % worst
    return worst


def auto_knots(x, k, sf):
    """The documented knot rule of make_auto_bspline (re-implemented independently)."""
    n = len(x)
    base = max(k + 1, n // 4)
    adj = int(math.floor(sf * 10.0))
    n_int = base // 2 if adj > base // 2 else base - adj
    n_int = min(n_int, n - k - 1)
    inter = []
    for i in range(n_int):
        idx = ((i + 1) * (n - 1)) // (n_int + 1)
        inter.append(x[idx])
    return np.array([x[0]] * (k + 1) + inter + [x[-1]] * (k + 1)), n_int


def auto_cases():
    out = []
    for n, xk, k, sf in ((40, "uniform", 3, 0.0), (40, "uniform", 3, 0.3), (40, "uniform", 3, 5.0),
                         (100, "halton", 3, 0.1), (100, "halton", 2, 0.4),
                         (100, "geometric", 5, 0.2), (60, "halton", 1, 0.0), (60, "halton", 1, 1.0),
                         (12, "uniform", 3, 0.1), (9, "halton", 3, 0.0), (5, "uniform", 3, 0.1),
                         (150, "halton", 4, 0.7)):
        x = make_x(xk, n)
        y = smooth_f(x) + noise(n)
        t, n_int = auto_knots(x, k, sf)
        spl = make_lsq_spline(x, y, t, k)
        out.append({"name": "auto/n%d/%s/k%d/sf%g" % (n, xk, k, sf), "k": k, "sf": rp(sf), "n_interior": n_int,
                    "x": [rp(v) for v in x], "y": [rp(v) for v in y],
                    "t": [rp(v) for v in t], "c": [fm(v) for v in spl.c]})
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "bspline_fit_reference.json")
    lsq, w_scipy, w_ne = lsq_cases()
    invalid = lsq_invalid_cases()
    gcv_check = check_scipy_gcv_is_dense_gcv()
    smoothing = smoothing_cases()
    gcv = gcv_cases()
    auto = auto_cases()
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_bspline_fit.py",
            "scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mp.__version__,
            "note": "make_lsq_spline(x, y, t, k, w) (qr); make_smoothing_spline(x, y, w, lam); inputs repr of "
                    "doubles, results 17 significant digits; exact_c / dense_g: mpmath, 25 digits",
            "scipy_gcv_equals_dense_gcv_relative_difference": fm(gcv_check),
        },
        "lsq": lsq, "lsq_invalid": invalid, "smoothing": smoothing, "gcv": gcv, "auto": auto,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d lsq cases (SciPy worst rel. error vs exact %.2e, normal equations %.2e), %d invalid/unusual "
          "inputs, %d smoothing cases, %d gcv cases, %d auto cases, %d bytes" % (
              os.path.relpath(out_path, root), len(lsq), w_scipy, w_ne, len(invalid), len(smoothing), len(gcv),
              len(auto), os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
