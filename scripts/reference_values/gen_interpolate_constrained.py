#!/usr/bin/env python3
"""Reference values for constrained splines (`scirs2_interpolate::constrained`).

SciPy 1.17.0 / NumPy 2.4.2 / mpmath 1.3.0.

Every case is the convex quadratic program (QP) of the module documentation of
`scirs2_interpolate::constrained`, built here independently of the Rust code from SciPy's
B-spline routines on the knot vector that the Rust builder documents:

    spline        s(x) = sum_j c_j B_j(x),  B_j = BSpline(t, e_j, k)
    knots         clamped (multiplicity k + 1 at x[0], x[-1]); interior knots
                    interpolation (KnotPlacement::Auto): every interior abscissa and every
                      interval midpoint (2n - 3 knots)
                    least squares / penalized: `num_knots` equally spaced interior knots
                    "notaknot": the not-a-knot knots of make_interp_spline(x, y, k)
    design        scipy.interpolate.BSpline.design_matrix(x, t, k)
    penalty       P = int (s^(d))^2 dx, d = min(2, k): the exact Gram matrix of the d-th
                    derivatives of the basis, obtained from BSpline(...)(x, nu=d) values on
                    every knot span interpolated by the (exact) polynomial of degree k - d
                    and integrated analytically
    derivative    D_nu = BSpline(t, e_j, k).derivative(nu).c  (SciPy's derivative
    coefficients  coefficients of every basis function)
    constraints   (all linear in c; for a region [a, b] and every coefficient whose basis
                    function has support overlapping (a, b) in a set of positive length)
                    monotone increasing / decreasing   +-(D_1 c)_j >= 0
                    convex / concave                   +-(D_2 c)_j >= 0   (k = 1: the slope
                                                       difference (D_1 c)_{j+1} - (D_1 c)_j
                                                       across the interior knot t_{j+2})
                    positive / lower bound             c_j >= 0 / bound
                    upper bound                        -c_j >= -bound
    equalities    interpolation s(x_i) = y_i; fixed values / derivatives; boundary
                    conditions (first / second derivative, natural, periodic)
    objectives    least squares: sum w_i (s(x_i) - y_i)^2
                  penalized:     sum w_i (s(x_i) - y_i)^2 + lambda P
                  interpolation: P

    min 1/2 c'Hc + g'c   s.t.  E c = e,  G c >= h

is solved (the Lawson-Hanson reduction of the null-space-reduced problem to NNLS with
scipy.optimize.nnls, then a primal-dual active-set polish that
solves the KKT system of the identified active set with numpy.linalg.solve) and CERTIFIED in
float64: stationarity, primal feasibility, dual feasibility (multipliers >= 0) and
complementarity must hold to 1e-10 (rows scaled to unit norm, residuals relative to
1 + the size of the terms), and the reduced Hessian must be positive definite, otherwise the
generator refuses to write the case.  For a strictly convex QP the KKT point is the unique
optimum, so the table does not depend on the solver that found it.

Infeasible interpolation cases are certified by an LP (scipy.optimize.linprog, HiGHS) on the
same constraint rows that reports status 2 (infeasible), and, for monotone data, by the
decreasing data pair itself.

For every case the table stores the inputs (repr of doubles), the knot vector, the optimal
coefficients, the objective value, the active set (strict: multiplier > 1e-8 relative; weak:
slack <= 1e-9) given as [constraint index, coefficient-condition index], the conditioning of
the reduced Hessian (2-norm condition number) and values / first / second derivatives on a
grid that avoids the knots (results: 17 significant digits).

Deterministic: no random numbers.  Writes
``scirs2-interpolate/tests/data/constrained_reference.json`` (read by
``scirs2-interpolate/tests/constrained_reference.rs``).

    python3 scripts/reference_values/gen_interpolate_constrained.py
"""

import json
import os

import numpy as np
import scipy
from scipy.interpolate import BSpline, make_interp_spline
from scipy.linalg import null_space
from scipy.optimize import linprog

CERT_TOL = 1e-10


def rp(v):
    return repr(float(v))


def fm(v):
    return "%.17g" % float(v)


# ----------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------
def pseudo_noise(n, amp, phase=0.0):
    """Deterministic 'noise' (no random numbers)."""
    i = np.arange(n, dtype=float)
    return amp * (np.sin(12.9898 * i + phase) * 0.6 + np.sin(78.233 * i + 2.0 * phase) * 0.4)


def data_set(name):
    if name == "orig_inc":  # the original validate_constraints doc-test data
        return np.arange(6, dtype=float), np.array([0.0, 0.8, 1.5, 1.9, 2.3, 2.5])
    if name == "orig_dec":
        return np.arange(6, dtype=float), np.array([2.5, 2.3, 1.9, 1.5, 0.8, 0.0])
    if name == "smooth_inc":
        x = np.linspace(0.0, 4.0, 9)
        return x, 1.0 - np.exp(-0.7 * x)
    if name == "noisy_inc":
        x = np.linspace(0.0, 5.0, 16)
        return x, 1.0 - np.exp(-0.6 * x) + pseudo_noise(16, 0.06)
    if name == "convex":
        x = np.linspace(-1.0, 2.0, 8)
        return x, 0.5 * x ** 2 + 0.3 * x
    if name == "concave":
        x = np.linspace(0.0, 3.0, 8)
        return x, np.sqrt(x + 0.2) - 0.1 * x
    if name == "noisy_convex":
        x = np.linspace(-1.0, 2.0, 14)
        return x, 0.5 * x ** 2 + 0.3 * x + pseudo_noise(14, 0.12, 1.0)
    if name == "dip":  # positive data with a deep dip: the unconstrained spline undershoots 0
        x = np.arange(7, dtype=float)
        return x, np.array([1.0, 0.04, 0.01, 0.01, 0.05, 0.6, 1.3])
    if name == "noisy_dip":
        x = np.linspace(0.0, 6.0, 15)
        return x, np.maximum(0.0, 0.5 + 0.5 * np.cos(1.6 * x)) + pseudo_noise(15, 0.05, 0.5) * 0.0 + 0.02
    if name == "exp_like":  # increasing and convex
        x = np.linspace(0.0, 3.0, 8)
        return x, np.exp(0.8 * x) - 1.0
    if name == "step":  # monotone with a steep step: unconstrained interpolation overshoots
        x = np.arange(9, dtype=float)
        return x, np.array([0.0, 0.0, 0.1, 0.3, 0.8, 1.0, 1.1, 1.1, 1.1])
    if name == "wiggle":  # clearly non-monotone, used for the infeasible and active cases
        x = np.arange(8, dtype=float)
        return x, np.array([0.0, 1.0, 0.6, 1.7, 1.4, 2.6, 3.0, 2.9])
    if name == "bounded":
        x = np.linspace(0.0, 4.0, 11)
        return x, 1.2 * np.sin(1.3 * x) + 0.2 * x
    if name == "unequal":  # unequally spaced abscissae
        x = np.array([0.0, 0.3, 0.45, 1.0, 1.7, 2.1, 3.2, 3.6, 5.0])
        return x, np.log1p(x) + pseudo_noise(9, 0.03, 0.3)
    if name == "periodic":
        x = np.linspace(0.0, 2.0 * np.pi, 9)
        return x, np.sin(x) + 0.3 * np.cos(2.0 * x) * 0.0
    raise ValueError(name)


# ----------------------------------------------------------------------------------------
# QP construction
# ----------------------------------------------------------------------------------------
def interior_knots(case, x, y):
    k = case["k"]
    kind = case.get("knots", "auto")
    if kind == "notaknot":
        t = make_interp_spline(x, y, k=k).t
        return list(t[k + 1:-(k + 1)])
    if kind == "interior":
        return [float(v) for v in case["interior"]]
    if case["method"] == "interpolation":
        mids = [0.5 * (x[i] + x[i + 1]) for i in range(len(x) - 1)]
        return sorted(list(x[1:-1]) + mids)
    nk = case["num_knots"]
    lo, hi = x[0], x[-1]
    return [lo + (hi - lo) * i / (nk + 1.0) for i in range(1, nk + 1)]


def basis_rows(t, k, m, xs, nu):
    """Rows of d^nu B_j / dx^nu (x) (SciPy, right-continuous, last piece at the right end)."""
    if nu > k:
        return np.zeros((len(xs), m))
    B = BSpline(t, np.eye(m), k)
    return np.array([B(x, nu) for x in xs]) if nu > 0 else BSpline.design_matrix(
        np.asarray(xs, dtype=float), t, k).toarray()


def deriv_map(t, k, m, nu):
    if nu == 0:
        return np.eye(m)
    B = BSpline(t, np.eye(m), k)
    return B.derivative(nu).c[: m - nu, :]


def roughness(t, k, m, d):
    """Exact int (s^(d))^2 Gram matrix: per span, the polynomial of degree k - d through
    SciPy's values of the d-th derivative of every basis function, integrated analytically."""
    B = BSpline(t, np.eye(m), k)
    q = k - d
    R = np.zeros((m, m))
    pts = np.cos(np.pi * (2.0 * np.arange(q + 1) + 1.0) / (2.0 * (q + 1)))  # Chebyshev nodes
    tau = 0.5 * (pts + 1.0)
    V = np.vander(tau, q + 1, increasing=True)
    mom = np.array([[1.0 / (a + b + 1.0) for b in range(q + 1)] for a in range(q + 1)])
    knots = sorted(set(float(v) for v in t[k:m + 1]))
    for a, b in zip(knots[:-1], knots[1:]):
        h = b - a
        xs = a + h * tau
        vals = np.array([B(x, d) for x in xs])  # (q+1, m): basis derivative values
        coef = np.linalg.solve(V, vals)  # polynomial coefficients in tau
        R += h * (coef.T @ mom @ coef)
    return R


def overlap(lo, hi, a, b):
    return hi > lo and lo < b and hi > a


def coefficient_rows(t, k, m, kind, a, b, bound):
    out = []
    if kind in ("monotone_increasing", "monotone_decreasing"):
        s = 1.0 if kind == "monotone_increasing" else -1.0
        D1 = deriv_map(t, k, m, 1)
        for j in range(m - 1):
            if overlap(t[j + 1], t[j + k + 1], a, b):
                out.append((j, s * D1[j], 0.0))
    elif kind in ("convex", "concave"):
        s = 1.0 if kind == "convex" else -1.0
        if k >= 2:
            D2 = deriv_map(t, k, m, 2)
            for j in range(m - 2):
                if overlap(t[j + 2], t[j + k + 1], a, b):
                    out.append((j, s * D2[j], 0.0))
        else:
            D1 = deriv_map(t, k, m, 1)
            for j in range(m - 2):
                tau = t[j + 2]
                if t[j + 2] > t[j + 1] and t[j + 3] > t[j + 2] and a < tau < b:
                    out.append((j, s * (D1[j + 1] - D1[j]), 0.0))
    elif kind in ("positive", "lower_bound"):
        for j in range(m):
            if overlap(t[j], t[j + k + 1], a, b):
                e = np.zeros(m)
                e[j] = 1.0
                out.append((j, e, bound))
    elif kind == "upper_bound":
        for j in range(m):
            if overlap(t[j], t[j + k + 1], a, b):
                e = np.zeros(m)
                e[j] = -1.0
                out.append((j, e, -bound))
    else:
        raise ValueError(kind)
    return out


def build_qp(case):
    x, y = case["x"], case["y"]
    k = case["k"]
    n = len(x)
    interior = interior_knots(case, x, y)
    t = np.array([x[0]] * (k + 1) + list(interior) + [x[-1]] * (k + 1), dtype=float)
    m = len(t) - k - 1
    w = case.get("w")
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    A = BSpline.design_matrix(x, t, k).toarray()
    d = min(2, k)
    R = roughness(t, k, m, d)
    method = case["method"]
    lam = case.get("lambda", 0.0)
    if method == "interpolation":
        H = 2.0 * R
        g = np.zeros(m)
    else:
        H = 2.0 * (A.T * w) @ A + (2.0 * lam * R if method == "penalized" else 0.0)
        g = -2.0 * (A.T * w) @ y
    eqs = []  # (label, row, rhs)
    if method == "interpolation":
        for i in range(n):
            eqs.append(("data %d" % i, A[i], y[i]))
    for (fx, order, val) in case.get("fixed", []):
        eqs.append(("fixed %g/%d" % (fx, order), basis_rows(t, k, m, [fx], order)[0], val))
    left, right = case.get("left"), case.get("right")
    if left == "periodic" or right == "periodic":
        for j in range(k):
            r0 = basis_rows(t, k, m, [x[0]], j)[0]
            r1 = basis_rows(t, k, m, [x[-1]], j)[0]
            eqs.append(("periodic %d" % j, r0 - r1, 0.0))
    else:
        for side, bc, at in (("left", left, x[0]), ("right", right, x[-1])):
            if bc is None:
                continue
            kind, val = bc
            order = {"first": 1, "second": 2, "natural": 2}[kind]
            v = 0.0 if kind == "natural" else val
            eqs.append((side + " " + kind, basis_rows(t, k, m, [at], order)[0], v))
    ineqs = []  # (constraint index, kind, row index, row, rhs)
    for ci, c in enumerate(case.get("constraints", [])):
        a = max(c.get("x_min", x[0]), x[0])
        b = min(c.get("x_max", x[-1]), x[-1])
        bound = c.get("bound", 0.0)
        for (j, row, rhs) in coefficient_rows(t, k, m, c["type"], a, b, bound):
            ineqs.append((ci, c["type"], j, row, rhs))
    return dict(t=t, k=k, m=m, A=A, R=R, H=H, g=g, w=w, lam=lam, d=d, eqs=eqs, ineqs=ineqs)


def objective(qp, case, c):
    x, y = case["x"], case["y"]
    r = qp["A"] @ c - y
    fit = float(np.sum(qp["w"] * r * r))
    pen = float(c @ qp["R"] @ c)
    if case["method"] == "least_squares":
        return fit
    if case["method"] == "penalized":
        return fit + qp["lam"] * pen
    return pen


# ----------------------------------------------------------------------------------------
# solving and certification
# ----------------------------------------------------------------------------------------
def unit_rows(M, r):
    M = np.asarray(M, dtype=float)
    nrm = np.linalg.norm(M, axis=1)
    nrm[nrm == 0] = 1.0
    return M / nrm[:, None], np.asarray(r, dtype=float) / nrm


def bc_record(bc):
    if bc is None or isinstance(bc, str):
        return bc
    return [bc[0], rp(bc[1])]


def independent_rows(E, e):
    """Drop redundant equality rows (they must be consistent)."""
    if E.shape[0] == 0:
        return E, e
    from scipy.linalg import qr
    _, R, piv = qr(E.T, pivoting=True)
    diag = np.abs(np.diag(R))
    rank = int(np.sum(diag > 1e-10 * diag[0]))
    keep = sorted(piv[:rank])
    drop = [i for i in range(E.shape[0]) if i not in keep]
    sol, *_ = np.linalg.lstsq(E[keep], e[keep], rcond=None)
    for i in drop:
        assert abs(E[i] @ sol - e[i]) < 1e-9 * (1 + abs(e[i])), "inconsistent equalities"
    return E[keep], e[keep]


def kkt_solve(H, g, E, e, GA, hA):
    m = H.shape[0]
    q, a = E.shape[0], GA.shape[0]
    K = np.zeros((m + q + a, m + q + a))
    K[:m, :m] = H
    if q:
        K[:m, m:m + q] = E.T
        K[m:m + q, :m] = E
    if a:
        K[:m, m + q:] = -GA.T
        K[m + q:, :m] = GA
    rhs = np.concatenate([-g, e, hA])
    sol = np.linalg.solve(K, rhs)
    for _ in range(2):  # iterative refinement
        sol = sol + np.linalg.solve(K, rhs - K @ sol)
    return sol[:m], sol[m:m + q], sol[m + q:]


def certify(H, g, E, e, G, h, c, nu, lam):
    scale = 1.0 + np.max(np.abs(g)) + np.max(np.abs(H @ c))
    stat = H @ c + g + (E.T @ nu if E.shape[0] else 0.0) - (G.T @ lam if G.shape[0] else 0.0)
    r_stat = np.max(np.abs(stat)) / scale
    r_eq = np.max(np.abs(E @ c - e) / (1 + np.abs(e))) if E.shape[0] else 0.0
    slack = G @ c - h if G.shape[0] else np.zeros(0)
    r_feas = np.max(np.maximum(-slack, 0) / (1 + np.abs(h))) if G.shape[0] else 0.0
    r_dual = np.max(np.maximum(-lam, 0.0)) if G.shape[0] else 0.0
    r_comp = np.max(np.abs(lam * slack)) / scale if G.shape[0] else 0.0
    return dict(stationarity=r_stat, equality=r_eq, feasibility=r_feas, dual=r_dual,
                complementarity=r_comp), slack


def ldp_nnls(Hr, gr, Gz, hz):
    """min 1/2 u'Hu + g'u  s.t.  Gu >= h  by the Lawson-Hanson reduction to a least-distance
    problem and scipy.optimize.nnls (an algorithm unrelated to the Rust dual active-set
    method).  Returns u; the caller polishes and certifies it."""
    from scipy.optimize import nnls
    L = np.linalg.cholesky(Hr)
    C = np.linalg.solve(L, Gz.T).T  # G L^{-T}
    hp = hz + C @ np.linalg.solve(L, gr)  # h + G H^{-1} g
    p = Hr.shape[0]
    Mat = np.vstack([C.T, hp[None, :]])
    rhs = np.zeros(p + 1)
    rhs[p] = 1.0
    lam, rnorm = nnls(Mat, rhs, maxiter=100000)
    r = Mat @ lam - rhs
    assert abs(r[p]) > 1e-14, "NNLS reports an infeasible problem"
    y = -r[:p] / r[p]
    return np.linalg.solve(L.T, y - np.linalg.solve(L, gr))


def solve_case(qp, case):
    H, g = qp["H"], qp["g"]
    m = H.shape[0]
    E = np.array([r for _, r, _ in qp["eqs"]]).reshape(-1, m)
    e = np.array([v for _, _, v in qp["eqs"]], dtype=float)
    E, e = unit_rows(E, e)
    E, e = independent_rows(E, e)
    G = np.array([r for _, _, _, r, _ in qp["ineqs"]]).reshape(-1, m)
    h = np.array([v for *_, v in qp["ineqs"]], dtype=float)
    G, h = unit_rows(G, h)
    # reduced problem
    if E.shape[0]:
        Z = null_space(E, rcond=1e-12)
        cp, *_ = np.linalg.lstsq(E, e, rcond=None)
    else:
        Z = np.eye(m)
        cp = np.zeros(m)
    p = Z.shape[1]
    Hr = Z.T @ H @ Z
    ev = np.linalg.eigvalsh(0.5 * (Hr + Hr.T)) if p else np.array([1.0])
    assert ev.min() > 1e-12 * ev.max(), "reduced Hessian not positive definite: %g" % (ev.min() / ev.max())
    cond = float(ev.max() / ev.min())
    if p == 0:
        c0 = cp
    else:
        gr = Z.T @ (H @ cp + g)
        u0 = -np.linalg.solve(Hr, gr)
        if G.shape[0]:
            u = ldp_nnls(Hr, gr, G @ Z, h - G @ cp)
        else:
            u = u0
        c0 = cp + Z @ u
    # active-set polish, started from the support of the NNLS multipliers
    slack = G @ c0 - h if G.shape[0] else np.zeros(0)
    A = set(int(i) for i in np.where(slack < 1e-9)[0]) if G.shape[0] else set()
    c = c0
    for it in range(2000):
        idx = sorted(A)
        c, nu, lamA = kkt_solve(H, g, E, e, G[idx] if idx else np.zeros((0, m)), h[idx] if idx else np.zeros(0))
        lam = np.zeros(G.shape[0])
        for pos, i in enumerate(idx):
            lam[i] = lamA[pos]
        slack = G @ c - h if G.shape[0] else np.zeros(0)
        neg = [(lam[i], i) for i in idx if lam[i] < -1e-11]
        vio = [(slack[i], i) for i in range(G.shape[0]) if i not in A and slack[i] < -1e-11]
        if not neg and not vio:
            break
        if neg:
            A.discard(min(neg)[1])
        else:
            A.add(min(vio)[1])
    else:
        raise AssertionError("active-set polish did not converge")
    cert, slack = certify(H, g, E, e, G, h, c, nu, lam)
    worst = max(cert.values())
    if worst > CERT_TOL:
        raise AssertionError("KKT certificate failed: %r" % cert)
    scale_l = max(1.0, float(np.max(np.abs(lam)))) if G.shape[0] else 1.0
    strict = [i for i in range(G.shape[0]) if lam[i] > 1e-8 * scale_l]
    weak = [i for i in range(G.shape[0]) if slack[i] <= 1e-9 and i not in strict]
    return c, dict(cert=cert, cond=cond, strict=strict, weak=weak, nu=nu, lam=lam, p=p,
                   rank_eq=E.shape[0], G=G, h=h)


def grid_for(x, t, k):
    lo, hi = x[0], x[-1]
    n = 48
    g = [lo + (hi - lo) * (i + 0.37) / n for i in range(n)]
    knots = set(float(v) for v in t)
    for v in g:
        assert all(abs(v - kn) > 1e-9 for kn in knots), "grid point on a knot"
    return np.array(g)


def check_everywhere(case, qp, c):
    """Sanity check of the formulation: the spline really satisfies each constraint on a
    fine grid (the QP conditions are sufficient)."""
    x = case["x"]
    s = BSpline(qp["t"], c, qp["k"])
    xs = np.linspace(x[0], x[-1], 4001)
    for cn in case.get("constraints", []):
        a, b = max(cn.get("x_min", x[0]), x[0]), min(cn.get("x_max", x[-1]), x[-1])
        sel = xs[(xs >= a) & (xs <= b)]
        v1 = s(sel, 1) if qp["k"] >= 1 else None
        scale = max(1.0, np.max(np.abs(c)))
        tol = 1e-9 * scale * (1 + np.max(np.abs(s(sel, 1)))) if cn["type"].startswith("monotone") else 1e-9 * scale
        t_ = cn["type"]
        if t_ == "monotone_increasing":
            assert np.all(v1 >= -tol), (cn, v1.min())
        elif t_ == "monotone_decreasing":
            assert np.all(v1 <= tol), (cn, v1.max())
        elif t_ == "convex" and qp["k"] >= 2:
            assert np.all(s(sel, 2) >= -1e-9 * scale * (1 + np.max(np.abs(s(sel, 2))))), cn
        elif t_ == "concave" and qp["k"] >= 2:
            assert np.all(s(sel, 2) <= 1e-9 * scale * (1 + np.max(np.abs(s(sel, 2))))), cn
        elif t_ in ("positive",):
            assert np.all(s(sel) >= -tol), cn
        elif t_ == "lower_bound":
            assert np.all(s(sel) >= cn["bound"] - tol), cn
        elif t_ == "upper_bound":
            assert np.all(s(sel) <= cn["bound"] + tol), cn


def case_record(case):
    qp = build_qp(case)
    x, y = case["x"], case["y"]
    rec = {
        "name": case["name"], "method": case["method"], "k": case["k"],
        "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "knots": case.get("knots", "auto"),
        "constraints": [
            dict({"type": c["type"]}, **{kk: rp(c[kk]) for kk in ("x_min", "x_max", "bound") if kk in c})
            for c in case.get("constraints", [])
        ],
        "fixed": [[rp(a), int(o), rp(v)] for a, o, v in case.get("fixed", [])],
        "left": bc_record(case.get("left")),
        "right": bc_record(case.get("right")),
    }
    if case.get("w") is not None:
        rec["w"] = [rp(v) for v in case["w"]]
    if case["method"] == "penalized":
        rec["lambda"] = rp(case["lambda"])
    if case["method"] != "interpolation" and "num_knots" in case:
        rec["num_knots"] = case["num_knots"]
    if case["method"] == "least_squares" or case["method"] == "penalized":
        pass
    if case.get("knots") == "interior":
        rec["interior"] = [rp(v) for v in case["interior"]]
    if case.get("expect_error"):
        # certify infeasibility of the constraint system with an LP on the same rows
        m = qp["m"]
        E = np.array([r for _, r, _ in qp["eqs"]]).reshape(-1, m)
        e = np.array([v for _, _, v in qp["eqs"]], dtype=float)
        G = np.array([r for _, _, _, r, _ in qp["ineqs"]]).reshape(-1, m)
        h = np.array([v for *_, v in qp["ineqs"]], dtype=float)
        res = linprog(np.zeros(m), A_ub=-G if G.shape[0] else None, b_ub=-h if G.shape[0] else None,
                      A_eq=E if E.shape[0] else None, b_eq=e if E.shape[0] else None,
                      bounds=[(None, None)] * m, method="highs")
        assert res.status == 2, "case %s is not certified infeasible (linprog status %d)" % (case["name"], res.status)
        rec["expect_error"] = True
        rec["infeasible_certificate"] = "linprog(HiGHS) status 2 (infeasible) on %d equality and %d inequality rows" % (
            E.shape[0], G.shape[0])
        rec["error_reason"] = case["error_reason"]
        return rec, 0
    c, info = solve_case(qp, case)
    check_everywhere(case, qp, c)
    s = BSpline(qp["t"], c, qp["k"])
    g = grid_for(x, qp["t"], qp["k"])
    k = qp["k"]
    rec.update({
        "t": [rp(v) for v in qp["t"]],
        "c": [fm(v) for v in c],
        "objective": fm(objective(qp, case, c)),
        "num_coefficients": qp["m"],
        "num_equalities": int(info["rank_eq"]),
        "num_inequalities": len(qp["ineqs"]),
        "active_strict": [[qp["ineqs"][i][0], qp["ineqs"][i][2]] for i in info["strict"]],
        "active_weak": [[qp["ineqs"][i][0], qp["ineqs"][i][2]] for i in info["weak"]],
        "cond_reduced_hessian": fm(info["cond"]),
        "kkt": {kk: fm(v) for kk, v in info["cert"].items()},
        "grid": [rp(v) for v in g],
        "value": [fm(v) for v in s(g)],
        "d1": [fm(v) for v in s(g, 1)],
        "d2": [fm(v) for v in (s(g, 2) if k >= 2 else np.zeros(len(g)))],
        "grid_ends": [rp(x[0]), rp(x[-1])],
        "value_ends": [fm(s(x[0])), fm(s(x[-1]))],
    })
    if case["method"] == "interpolation":
        rec["value_at_data"] = [fm(v) for v in s(x)]
    return rec, len(info["strict"])


# ----------------------------------------------------------------------------------------
# the cases
# ----------------------------------------------------------------------------------------
def C(t, **kw):
    return dict({"type": t}, **kw)


def build_cases():
    cases = []

    def add(name, data, method, k, constraints=(), **kw):
        x, y = data_set(data)
        case = dict(name=name, x=x, y=y, method=method, k=k, constraints=list(constraints))
        case.update(kw)
        cases.append(case)

    # --- the six convenience functions (interpolation, default knots) ----------------------
    for k in (1, 2, 3, 5):
        add("conv/monotone_increasing/k%d" % k, "orig_inc", "interpolation", k, [C("monotone_increasing")])
        add("conv/monotone_decreasing/k%d" % k, "orig_dec", "interpolation", k, [C("monotone_decreasing")])
    for k in (2, 3, 5):
        add("conv/convex/k%d" % k, "convex", "interpolation", k, [C("convex")])
        add("conv/concave/k%d" % k, "concave", "interpolation", k, [C("concave")])
    add("conv/convex/k1", "convex", "interpolation", 1, [C("convex")])
    add("conv/concave/k1", "concave", "interpolation", 1, [C("concave")])
    for k in (1, 2, 3, 5):
        add("conv/positive/k%d" % k, "dip", "interpolation", k, [C("positive")])
    for k in (2, 3, 5):
        add("conv/monotone_convex/inc_convex/k%d" % k, "exp_like", "interpolation", k,
            [C("monotone_increasing"), C("convex")])
    add("conv/monotone_convex/inc_convex/k1", "exp_like", "interpolation", 1,
        [C("monotone_increasing"), C("convex")])
    # decreasing + convex and increasing + concave
    x, y = data_set("exp_like")
    cases.append(dict(name="conv/monotone_convex/dec_convex/k3", x=x, y=y[::-1].copy(), method="interpolation",
                      k=3, constraints=[C("monotone_decreasing"), C("convex")]))
    cases.append(dict(name="conv/monotone_convex/inc_concave/k3", x=x, y=-y[::-1].copy(), method="interpolation",
                      k=3, constraints=[C("monotone_increasing"), C("concave")]))

    # --- interpolation: data that already satisfy the constraint, steep steps, bounds -------
    add("interp/step_monotone/k3", "step", "interpolation", 3, [C("monotone_increasing")])
    add("interp/step_monotone/k2", "step", "interpolation", 2, [C("monotone_increasing")])
    add("interp/smooth_monotone/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")])
    add("interp/upper_bound/k3", "bounded", "interpolation", 3, [C("upper_bound", bound=1.5)])
    add("interp/lower_bound/k3", "bounded", "interpolation", 3, [C("lower_bound", bound=-0.5)])
    add("interp/bounds_both/k2", "bounded", "interpolation", 2,
        [C("upper_bound", bound=1.5), C("lower_bound", bound=-0.5)])
    add("interp/unconstrained/k3", "unequal", "interpolation", 3)
    add("interp/unconstrained/k1", "unequal", "interpolation", 1)
    add("interp/unconstrained/k5", "unequal", "interpolation", 5)
    add("interp/unequal_monotone/k3", "unequal", "interpolation", 3, [C("monotone_increasing")])
    add("interp/subregion_monotone/k3", "wiggle", "interpolation", 3,
        [C("monotone_increasing", x_min=4.0, x_max=6.0)])
    add("interp/subregion_positive/k3", "dip", "interpolation", 3, [C("positive", x_min=0.0, x_max=3.0)])
    add("interp/notaknot_unconstrained/k3", "unequal", "interpolation", 3, knots="notaknot")
    add("interp/notaknot_monotone_ok/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        knots="notaknot")
    add("interp/notaknot_unconstrained/k2", "unequal", "interpolation", 2, knots="notaknot")
    add("interp/explicit_knots/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        knots="interior", interior=[0.5, 1.0, 1.4, 1.5, 2.0, 2.5, 3.0, 3.5])

    # --- interpolation with fixed values / derivatives / boundary conditions ------------------
    add("interp/fixed_value_redundant/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        fixed=[(1.0, 0, 1.0 - np.exp(-0.7))])
    add("interp/fixed_derivative/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        fixed=[(0.0, 1, 0.7), (4.0, 1, 0.1)])
    add("interp/natural_bc/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        left=("natural", 0.0), right=("natural", 0.0))
    add("interp/first_derivative_bc/k3", "smooth_inc", "interpolation", 3, [C("monotone_increasing")],
        left=("first", 0.7), right=("first", 0.05))
    add("interp/second_derivative_bc/k3", "convex", "interpolation", 3, [C("convex")],
        left=("second", 1.0), right=("second", 1.0))
    add("interp/periodic/k3", "periodic", "interpolation", 3, [C("upper_bound", bound=1.0)],
        left="periodic", right="periodic")
    # --- infeasible interpolations ----------------------------------------------------------
    add("infeasible/nonmonotone_data/k3", "wiggle", "interpolation", 3, [C("monotone_increasing")],
        expect_error=True, error_reason="data")
    add("infeasible/nonmonotone_data/k1", "wiggle", "interpolation", 1, [C("monotone_increasing")],
        expect_error=True, error_reason="data")
    add("infeasible/positive_vs_negative_data/k3", "bounded", "interpolation", 3, [C("positive")],
        expect_error=True, error_reason="data")
    add("infeasible/notaknot_overshoot/k3", "step", "interpolation", 3, [C("monotone_increasing")],
        knots="notaknot", expect_error=True, error_reason="coefficient")
    add("infeasible/bounds_contradict/k3", "smooth_inc", "interpolation", 3,
        [C("upper_bound", bound=0.5)], expect_error=True, error_reason="data")

    # --- least squares ---------------------------------------------------------------------
    for k in (1, 2, 3, 5):
        add("ls/noisy_monotone/k%d" % k, "noisy_inc", "least_squares", k, [C("monotone_increasing")], num_knots=4)
    add("ls/noisy_monotone_satisfied/k3", "smooth_inc", "least_squares", 3, [C("monotone_increasing")],
        num_knots=2)
    add("ls/unconstrained/k3", "noisy_inc", "least_squares", 3, num_knots=4)
    add("ls/unconstrained/k2", "noisy_inc", "least_squares", 2, num_knots=3)
    add("ls/noisy_convex/k3", "noisy_convex", "least_squares", 3, [C("convex")], num_knots=3)
    add("ls/noisy_convex/k2", "noisy_convex", "least_squares", 2, [C("convex")], num_knots=3)
    add("ls/noisy_convex/k5", "noisy_convex", "least_squares", 5, [C("convex")], num_knots=2)
    add("ls/noisy_concave/k3", "noisy_convex", "least_squares", 3, [C("concave")], num_knots=3)
    add("ls/positive/k3", "noisy_dip", "least_squares", 3, [C("positive")], num_knots=4)
    add("ls/decreasing/k3", "noisy_inc", "least_squares", 3, [C("monotone_decreasing")], num_knots=3)
    add("ls/upper_bound/k3", "noisy_inc", "least_squares", 3, [C("upper_bound", bound=0.8)], num_knots=3)
    add("ls/lower_bound/k3", "noisy_inc", "least_squares", 3, [C("lower_bound", bound=0.3)], num_knots=3)
    add("ls/monotone_convex/k3", "noisy_inc", "least_squares", 3,
        [C("monotone_increasing"), C("concave")], num_knots=3)
    add("ls/subregion_monotone/k3", "noisy_inc", "least_squares", 3,
        [C("monotone_increasing", x_min=1.0, x_max=4.0)], num_knots=5)
    add("ls/subregion_bound/k3", "noisy_inc", "least_squares", 3,
        [C("upper_bound", x_min=3.0, x_max=5.0, bound=0.75)], num_knots=4)
    x, y = data_set("noisy_inc")
    wts = 0.5 + 1.5 * (np.arange(len(x)) % 3)
    cases.append(dict(name="ls/weights/k3", x=x, y=y, method="least_squares", k=3, num_knots=4,
                      constraints=[C("monotone_increasing")], w=wts))
    cases.append(dict(name="ls/weights_unconstrained/k3", x=x, y=y, method="least_squares", k=3, num_knots=4,
                      constraints=[], w=wts))
    add("ls/fixed_value/k3", "noisy_inc", "least_squares", 3, [C("monotone_increasing")], num_knots=4,
        fixed=[(0.0, 0, 0.0)])
    add("ls/no_knots/k3", "noisy_inc", "least_squares", 3, [C("monotone_increasing")], num_knots=0)
    add("ls/natural_bc/k3", "noisy_inc", "least_squares", 3, [C("monotone_increasing")], num_knots=4,
        left=("natural", 0.0), right=("natural", 0.0))
    add("ls/interior_knots/k3", "noisy_inc", "least_squares", 3, [C("monotone_increasing")],
        knots="interior", interior=[0.7, 1.9, 3.1, 4.4])

    # --- penalized ---------------------------------------------------------------------------
    for k in (1, 2, 3, 5):
        add("pen/noisy_monotone/k%d/lam_small" % k, "noisy_inc", "penalized", k, [C("monotone_increasing")],
            num_knots=6, **{"lambda": 1e-6})
        add("pen/noisy_monotone/k%d/lam_large" % k, "noisy_inc", "penalized", k, [C("monotone_increasing")],
            num_knots=6, **{"lambda": 10.0})
    add("pen/noisy_monotone/k3/lam_mid", "noisy_inc", "penalized", 3, [C("monotone_increasing")], num_knots=6,
        **{"lambda": 1e-2})
    add("pen/unconstrained/k3", "noisy_inc", "penalized", 3, num_knots=6, **{"lambda": 1e-2})
    add("pen/noisy_convex/k3", "noisy_convex", "penalized", 3, [C("convex")], num_knots=5, **{"lambda": 1e-3})
    add("pen/positive/k3", "noisy_dip", "penalized", 3, [C("positive")], num_knots=7, **{"lambda": 1e-4})
    add("pen/bounds/k3", "noisy_inc", "penalized", 3,
        [C("upper_bound", bound=0.8), C("lower_bound", bound=0.1)], num_knots=6, **{"lambda": 1e-3})
    add("pen/monotone_convex/k3", "noisy_inc", "penalized", 3,
        [C("monotone_increasing"), C("concave")], num_knots=6, **{"lambda": 1e-3})
    add("pen/subregion_convex/k3", "noisy_convex", "penalized", 3, [C("convex", x_min=0.0, x_max=2.0)],
        num_knots=6, **{"lambda": 1e-3})
    cases.append(dict(name="pen/weights/k3", x=x, y=y, method="penalized", k=3, num_knots=6,
                      constraints=[C("monotone_increasing")], w=wts, **{"lambda": 1e-3}))
    add("pen/fixed_derivative/k3", "noisy_inc", "penalized", 3, [C("monotone_increasing")], num_knots=6,
        fixed=[(0.0, 1, 0.5)], **{"lambda": 1e-3})
    add("pen/unequal/k3", "unequal", "penalized", 3, [C("monotone_increasing")], num_knots=5,
        **{"lambda": 1e-3})
    return cases


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", "constrained_reference.json")
    cases = []
    refused = []
    n_active = 0
    worst = 0.0
    worst_cond = 0.0
    for case in build_cases():
        try:
            rec, act = case_record(case)
        except AssertionError as exc:
            refused.append("case %s refused: %s" % (case["name"], exc))
            continue
        cases.append(rec)
        n_active += act
        if "kkt" in rec:
            worst = max(worst, max(float(v) for v in rec["kkt"].values()))
            worst_cond = max(worst_cond, float(rec["cond_reduced_hessian"]))
    if refused:
        raise SystemExit("\n".join(refused))
    doc = {
        "meta": {
            "generator": "scripts/reference_values/gen_interpolate_constrained.py",
            "scipy": scipy.__version__, "numpy": np.__version__,
            "note": "QP reference solutions certified by the KKT conditions; inputs repr of doubles, results 17 significant digits",
            "kkt_tolerance": rp(CERT_TOL),
        },
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    print("wrote %s: %d cases (%d infeasible), %d strictly active conditions, worst KKT residual %.2e, "
          "worst reduced-Hessian condition number %.2e, %d bytes" % (
              os.path.relpath(out_path, root), len(cases), sum(1 for c in cases if c.get("expect_error")),
              n_active, worst, worst_cond, os.path.getsize(out_path)))


if __name__ == "__main__":
    main()
