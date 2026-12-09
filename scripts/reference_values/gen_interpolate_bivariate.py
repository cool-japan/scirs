#!/usr/bin/env python3
"""Reference values for bivariate splines (`scirs2_interpolate::bivariate`).

SciPy 1.17.0 / NumPy 2.4.2.  FITPACK through ``scipy.interpolate``:

(a) "rect": ``RectBivariateSpline(x, y, z, bbox, kx, ky, s)`` (FITPACK ``regrid``) for
    (kx, ky) in {(1,1), (3,3), (2,3), (5,5), (1,3), (2,2), (4,1)}, uniform / non-uniform
    grids, grids of the minimum size kx + 1 by ky + 1, a bounding box larger than the
    data, smooth data and data with a kink, ``s = 0`` (interpolation; the knots are the
    deterministic not-a-knot choice of ``fpregr``) and ``s > 0`` (smoothing; knots are
    inserted at data points by ``fpknot``).  Stored: the knots ``get_knots()``, the
    coefficients ``get_coeffs()``, the residual ``get_residual()``, values on a grid that
    includes the data, the right / top edges, the corners and points outside the box
    (``__call__(gx, gy)``: FITPACK clamps the arguments to the box), pointwise values
    ``ev(px, py)`` and ``ev(px, py, dx=1, dy=1)``, partial derivatives on a smaller grid and
    definite integrals ``integral(xa, xb, ya, yb)`` (also outside the box and with
    reversed bounds: ``dblint`` clips to the box and changes sign).

    Derivatives: SciPy evaluates ``__call__(..., dx, dy)`` only for dx < kx and dy < ky
    (``parder`` returns ier = 10 otherwise).  For those orders the stored value is SciPy's;
    it is cross-checked here against an independent tensor-product evaluation
    ``Bx @ C @ By.T`` with ``Bx = BSpline(tx, I, kx)(clip(x), nu=dx)``.  For dx = kx or
    dy = ky (the piecewise-constant top derivative, the piece to the right of a knot and
    the last piece at the right end, as ``BSpline`` evaluates it) only the tensor-product
    evaluation exists and is stored; for dx > kx the derivative is the mathematical 0.

    ``partial_derivative(dx, dy)`` (``pardtc``): knots and coefficients of the derivative
    spline for (1, 1) where SciPy allows it.

    Each derivative order also stores ``abs_sum``, the largest ``sum_ij |Bx_i^(dx)| |c_ij|
    |By_j^(dy)|`` over its grid: the magnitude of the terms that cancel in the value, which
    bounds the rounding error of any evaluation (SciPy's or ours) as a multiple of eps.

    Conditioning: ``cond`` is the product of the 2-norm condition numbers of the 1-D
    collocation / observation matrices ``BSpline.design_matrix(x, tx, kx)`` and the same in y
    (the tensor-product system is their Kronecker product, whose condition number is the
    product).

(b) "lsq": ``LSQBivariateSpline(x, y, z, tx, ty, w, bbox, kx, ky, eps)`` (FITPACK ``surfit``
    with iopt = -1) on scattered Halton points with given interior knots; full-rank and
    rank-deficient systems (a knot panel without data).  Stored: knots, coefficients,
    residual, FITPACK's ier (from ``_dfitpack.surfit_lsq`` with the same arguments; ier < -2
    means rank -ier) and values on a grid.  The bounding box is always passed: SciPy's
    default (``calc_b`` / ``calc_e`` of the f2py wrapper) is computed from the zero-padded
    knot array, not from min(x, tx) as documented.

(c) "smooth": ``SmoothBivariateSpline(x, y, z, w, bbox, kx, ky, s, eps)`` (FITPACK ``surfit``
    with iopt = 0: automatic knot insertion until fp <= s, then the smoothing-parameter
    iteration).  Stored: knots, coefficients, residual, ier (from ``_dfitpack.surfit_smth``,
    cross-checked against the class) and values on a grid.

    "rect_smoothing" holds the cases with s > 0, among them cases that provably take the
    ``onlyxknots`` branch of SciPy's ``fpregr`` (x reaches its interpolation knots before y;
    asserted here).  "rect_scipy_defect": for odd kx that branch falls through to label 60 and
    resets the interior y-knots although ny < my + ky + 1, while nrdaty / fpinty still describe
    the old knots, so later fpknot insertions land out of order: SciPy returns a spline with a
    non-monotone ty (asserted here).  Stored are SciPy's raw knots, coefficients and residual.

(b') LSQ cases where fpsurf interchanges x and y (``kx (ny-ky-1) + ky > ky (nx-kx-1) + kx``,
    asserted), one of them rank deficient.

(d) "rect_errors": inputs that SciPy rejects (``ValueError``) or accepts.

Deterministic: Halton points, closed-form functions.  Writes
``scirs2-interpolate/tests/data/bivariate_reference.json`` ((a), (d)) and
``scirs2-interpolate/tests/data/bivariate_smoothing_reference.json`` ((a) with s > 0, (b), (c)) (two files to keep
each under 300 KB), read by ``scirs2-interpolate/tests/bivariate_reference.rs``.  Inputs: repr of doubles (strings);
results: 17 significant digits (strings).

    python3 scripts/reference_values/gen_interpolate_bivariate.py
"""

import json
import os
import warnings

import numpy as np
import scipy
from scipy.interpolate import (BSpline, LSQBivariateSpline, RectBivariateSpline,
                               SmoothBivariateSpline)
from scipy.interpolate import _dfitpack as dfitpack

AX, BX = -1.25, 2.75
AY, BY = 0.5, 3.0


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


def axis(kind, n, a, b):
    if kind == "uniform":
        x = np.linspace(a, b, n)
    elif kind == "geometric":
        r = 1.2
        x = np.array([a + (b - a) * (r ** i - 1.0) / (r ** (n - 1) - 1.0) for i in range(n)])
    elif kind == "halton":
        inner = sorted(a + (b - a) * halton(i + 1, 3) for i in range(n - 2))
        x = np.array([a] + inner + [b])
    else:
        raise ValueError(kind)
    assert np.all(np.diff(x) > 0)
    return x


def fsmooth(x, y):
    return np.sin(1.3 * x + 0.4) * np.cos(0.9 * y) + 0.2 * np.exp(0.3 * x * y / 3.0)


def fkink(x, y):
    return np.abs(x - 0.37) * (1.0 + 0.3 * y) + 0.5 * np.sin(2.0 * y) + 0.3 * np.abs(y - 1.81) * (1.0 + 0.2 * x)


def fxkink(x, y):
    """A kink in x only, nearly linear in y (fpregr places every knot in x first)."""
    return np.abs(x - 0.37) * (1.0 + 0.1 * y) + 0.2 * y


def fxkink2(x, y):
    return np.abs(np.sin(3.0 * x)) + 0.05 * y * y


FUNCS = {"smooth": fsmooth, "kink": fkink, "xkink": fxkink, "xkink2": fxkink2}


def design(t, k, x):
    """Basis-function matrix B[i, j] = B_j(x_i) (clamped argument), as BSpline evaluates it."""
    n = len(t) - k - 1
    return BSpline(t, np.eye(n), k)(x)


def tensor_eval(tx, ty, c, kx, ky, xs, ys, dx, dy):
    """Independent tensor-product evaluation of d^(dx+dy) s / dx^dx dy^dy on the grid xs x ys,
    with FITPACK's clamping of the arguments to the base rectangle."""
    nx1 = len(tx) - kx - 1
    ny1 = len(ty) - ky - 1
    if dx > kx or dy > ky:
        return np.zeros((len(xs), len(ys)))
    xc = np.clip(xs, tx[kx], tx[nx1])
    yc = np.clip(ys, ty[ky], ty[ny1])
    bx = BSpline(tx, np.eye(nx1), kx)(xc, nu=dx)
    by = BSpline(ty, np.eye(ny1), ky)(yc, nu=dy)
    return bx @ np.asarray(c).reshape(nx1, ny1) @ by.T


def eval_axis(x, box_lo, box_hi):
    """Sorted evaluation abscissae: some data points (knots for odd degree), the box ends, two
    midpoints and two points outside the box."""
    w = box_hi - box_lo
    pts = {float(x[0]), float(x[1]), float(x[len(x) // 2]), float(x[-1]), float(box_lo), float(box_hi),
           float(0.5 * (x[0] + x[1])), float(0.5 * (x[-2] + x[-1])),
           float(box_lo - 0.3 * w), float(box_hi + 0.2 * w)}
    return np.array(sorted(pts))


def small_axis(x, box_lo, box_hi):
    w = box_hi - box_lo
    return np.array(sorted({float(box_lo - 0.1 * w), float(box_lo), float(x[1]),
                            float(box_lo + 0.37 * w), float(box_hi)}))


def tensor_abs_sum(tx, ty, c, kx, ky, xs, ys, dx, dy):
    """max over the grid of sum_ij |Bx_i^(dx)(x)| |c_ij| |By_j^(dy)(y)|: the size of the terms
    that cancel in a derivative value (its rounding error is a small multiple of eps times
    this), recorded as the conditioning of the evaluation."""
    nx1 = len(tx) - kx - 1
    ny1 = len(ty) - ky - 1
    if dx > kx or dy > ky:
        return 0.0
    xc = np.clip(xs, tx[kx], tx[nx1])
    yc = np.clip(ys, ty[ky], ty[ny1])
    bx = np.abs(BSpline(tx, np.eye(nx1), kx)(xc, nu=dx))
    by = np.abs(BSpline(ty, np.eye(ny1), ky)(yc, nu=dy))
    return float(np.max(bx @ np.abs(np.asarray(c)).reshape(nx1, ny1) @ by.T))


def deriv_orders(kx, ky):
    orders = [(1, 0), (0, 1), (1, 1), (0, ky), (kx, ky), (kx + 1, 0)]
    if kx >= 2 and ky >= 2:
        orders.append((kx - 1, ky - 1))
    out = []
    for o in orders:
        if o not in out and o != (0, 0):
            out.append(o)
    return out


def rect_case(name, kx, ky, xkind, ykind, mx, my, fkind, s=0.0, bbox=None, onlyx=False):
    x = axis(xkind, mx, AX, BX)
    y = axis(ykind, my, AY, BY)
    X, Y = np.meshgrid(x, y, indexing="ij")
    z = FUNCS[fkind](X, Y)
    kw = {}
    if bbox is not None:
        kw["bbox"] = bbox
    spl = RectBivariateSpline(x, y, z, kx=kx, ky=ky, s=s, **kw)
    # FITPACK status (the class raises for ier not in {0, -1, -2})
    xb, xe, yb, ye = (bbox if bbox is not None else [x[0], x[-1], y[0], y[-1]])
    nx_, tx_, ny_, ty_, c_, fp_, ier = dfitpack.regrid_smth(x, y, z.ravel(), xb, xe, yb, ye, kx, ky, s, 20)
    tx, ty = spl.get_knots()
    c = spl.get_coeffs()
    assert np.array_equal(tx, tx_[:nx_]) and np.array_equal(ty, ty_[:ny_])
    assert np.all(np.diff(tx) >= 0) and np.all(np.diff(ty) >= 0), name
    if onlyx:
        # fpregr reached the interpolation knots in x (nx = mx + kx + 1) before y: the
        # `onlyxknots` branch of SciPy's fpregr was taken
        assert len(tx) == mx + kx + 1 and len(ty) < my + ky + 1, (name, len(tx), len(ty))
    nx1, ny1 = len(tx) - kx - 1, len(ty) - ky - 1
    cond = float(np.linalg.cond(design(tx, kx, x))) * float(np.linalg.cond(design(ty, ky, y))) \
        if (nx1 == mx and ny1 == my) else float("nan")
    gx = eval_axis(x, xb, xe)
    gy = eval_axis(y, yb, ye)
    vals = spl(gx, gy)
    assert np.max(np.abs(vals - tensor_eval(tx, ty, c, kx, ky, gx, gy, 0, 0))) <= 1e-12 * max(1.0, np.max(np.abs(vals)))
    sx = small_axis(x, xb, xe)
    sy = small_axis(y, yb, ye)
    derivs = []
    for dx, dy in deriv_orders(kx, ky):
        ref = tensor_eval(tx, ty, c, kx, ky, sx, sy, dx, dy)
        if dx < kx and dy < ky:
            sci = spl(sx, sy, dx=dx, dy=dy)
            assert np.max(np.abs(sci - ref)) <= 1e-9 * max(1.0, np.max(np.abs(ref)), np.max(np.abs(z))), (name, dx, dy)
            ref, source = sci, "scipy"
        else:
            try:
                spl(sx, sy, dx=dx, dy=dy)
                raise AssertionError("SciPy unexpectedly evaluates dx >= kx")
            except ValueError:
                pass
            source = "tensor" if (dx <= kx and dy <= ky) else "zero"
        item = {"dx": dx, "dy": dy, "source": source,
                "abs_sum": fm(tensor_abs_sum(tx, ty, c, kx, ky, sx, sy, dx, dy))}
        if source != "zero":  # above the degree the derivative is identically 0: nothing to store
            item["value"] = [fm(v) for v in ref.ravel()]
        derivs.append(item)
    # pointwise: corners, edges, interior and outside points (not sorted)
    w, h = xe - xb, ye - yb
    px = np.array([xb, xe, xe, xb, xe, x[1], 0.5 * (xb + xe), xb - 0.4 * w, xe + 0.1 * w, xb + 0.33 * w, xe, x[-2]])
    py = np.array([yb, yb, ye, ye, yb + 0.41 * h, ye, 0.5 * (yb + ye), yb + 0.2 * h, ye + 0.3 * h, yb - 0.25 * h, y[1], y[-2]])
    ev = spl.ev(px, py)
    ev11 = spl.ev(px, py, dx=1, dy=1) if (kx > 1 and ky > 1) else np.array(
        [tensor_eval(tx, ty, c, kx, ky, [a], [b], 1, 1)[0, 0] for a, b in zip(px, py)])
    ints = []
    for (xa, xb2, ya, yb2) in [(xb, xe, yb, ye), (xb + 0.1 * w, xb + 0.63 * w, yb + 0.2 * h, yb + 0.9 * h),
                               (xe, xb, yb, ye), (xb + 0.7 * w, xb + 0.2 * w, ye - 0.1 * h, yb + 0.3 * h),
                               (xb - 0.5 * w, xe + 0.5 * w, yb - 0.2 * h, ye + 1.0 * h),
                               (xb + 0.3 * w, xb + 0.3 * w, yb, ye), (x[1], x[-2], y[1], y[-1]),
                               (xe + 0.1 * w, xe + 0.4 * w, yb, ye)]:
        ints.append([rp(xa), rp(xb2), rp(ya), rp(yb2), fm(spl.integral(xa, xb2, ya, yb2))])
    rec = {
        "name": name, "kx": kx, "ky": ky, "s": rp(s), "fkind": fkind,
        "x": [rp(v) for v in x], "y": [rp(v) for v in y], "z": [rp(v) for v in z.ravel()],
        "bbox": [rp(v) for v in bbox] if bbox is not None else None,
        "tx": [rp(v) for v in tx], "ty": [rp(v) for v in ty], "c": [fm(v) for v in c],
        "fp": fm(spl.get_residual()), "ier": int(ier), "cond": fm(cond),
        "gx": [rp(v) for v in gx], "gy": [rp(v) for v in gy], "value": [fm(v) for v in vals.ravel()],
        "sx": [rp(v) for v in sx], "sy": [rp(v) for v in sy], "derivs": derivs,
        "px": [rp(v) for v in px], "py": [rp(v) for v in py],
        "ev": [fm(v) for v in ev], "ev11": [fm(v) for v in ev11],
        "integrals": ints,
    }
    if kx >= 2 and ky >= 2:
        pd = spl.partial_derivative(1, 1)
        ptx, pty = pd.get_knots()
        rec["pd11"] = {"tx": [rp(v) for v in ptx], "ty": [rp(v) for v in pty],
                       "c": [fm(v) for v in pd.get_coeffs()]}
        assert np.max(np.abs(pd(sx, sy) - spl(sx, sy, dx=1, dy=1))) <= 1e-12 * max(1.0, np.max(np.abs(z)))
    return rec


def rect_defect_case(name, kx, ky, s, fkind):
    """SciPy's fpregr `onlyxknots` fall-through for odd kx resets the interior y-knots to the
    interpolation knots although ny < my + ky + 1 while nrdaty / fpinty still describe the old
    knots; later fpknot insertions land out of order and SciPy returns a non-monotone ty."""
    x = axis("uniform", 10, AX, BX)
    y = axis("halton", 8, AY, BY)
    X, Y = np.meshgrid(x, y, indexing="ij")
    z = FUNCS[fkind](X, Y)
    spl = RectBivariateSpline(x, y, z, kx=kx, ky=ky, s=s)
    tx, ty = spl.get_knots()
    assert kx % 2 == 1 and len(tx) == len(x) + kx + 1 and np.any(np.diff(ty) < 0), name
    return {"name": name, "kx": kx, "ky": ky, "s": rp(s), "x": [rp(v) for v in x], "y": [rp(v) for v in y],
            "z": [rp(v) for v in z.ravel()], "tx": [rp(v) for v in tx], "ty": [rp(v) for v in ty],
            "c": [fm(v) for v in spl.get_coeffs()], "fp": fm(spl.get_residual()),
            "scipy_knots_valid": False}


def scattered(m, a, b, c, d, shift=0):
    x = np.array([a + (b - a) * halton(i + 1 + shift, 2) for i in range(m)])
    y = np.array([c + (d - c) * halton(i + 1 + shift, 3) for i in range(m)])
    return x, y


def noise(m):
    return 0.01 * np.sin(12.9898 * np.arange(1, m + 1) + 0.5) * np.cos(78.233 * np.arange(1, m + 1))


def grid_values(spl, xb, xe, yb, ye):
    w, h = xe - xb, ye - yb
    gx = np.array(sorted({xb - 0.1 * w, xb, xb + 0.13 * w, xb + 0.4 * w, xb + 0.5 * w, xb + 0.77 * w, xe, xe + 0.2 * w}))
    gy = np.array(sorted({yb - 0.2 * h, yb, yb + 0.21 * h, yb + 0.5 * h, yb + 0.66 * h, yb + 0.93 * h, ye, ye + 0.1 * h}))
    return gx, gy, spl(gx, gy)


def lsq_case(name, kx, ky, m, txi, tyi, box, data_box=None, weights=False, eps=None, fkind="smooth", swap=False):
    xb, xe, yb, ye = box
    db = data_box if data_box is not None else box
    x, y = scattered(m, *db)
    z = FUNCS[fkind](x, y) + noise(m)
    w = 1.0 + 0.5 * np.cos(np.arange(m)) ** 2 if weights else None
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        spl = LSQBivariateSpline(x, y, z, txi, tyi, w=w, bbox=box, kx=kx, ky=ky, eps=eps)
    nx = 2 * kx + 2 + len(txi)
    ny = 2 * ky + 2 + len(tyi)
    # fpsurf interchanges x and y when kx (ny - ky - 1) + ky > ky (nx - kx - 1) + kx
    assert (kx * (ny - ky - 1) + ky > ky * (nx - kx - 1) + kx) == swap, name
    nmax = max(nx, ny)
    tx1 = np.zeros(nmax)
    ty1 = np.zeros(nmax)
    tx1[kx + 1:nx - kx - 1] = txi
    ty1[ky + 1:ny - ky - 1] = tyi
    ww = w if w is not None else np.ones(m)
    e = eps if eps is not None else 1e-16
    _, _, c2, fp2, ier = dfitpack.surfit_lsq(x, y, z, nx, tx1, ny, ty1, ww, xb, xe, yb, ye, kx, ky, e, lwrk2=1)
    if ier > 10:
        _, _, c2, fp2, ier = dfitpack.surfit_lsq(x, y, z, nx, tx1, ny, ty1, ww, xb, xe, yb, ye, kx, ky, e, lwrk2=ier)
    assert np.array_equal(c2, spl.get_coeffs())
    tx, ty = spl.get_knots()
    gx, gy, vals = grid_values(spl, xb, xe, yb, ye)
    # observation matrix of the weighted least-squares problem (rows w_p * Bx_i(x_p) By_j(y_p))
    full = np.einsum("pi,pj->pij", design(tx, kx, x), design(ty, ky, y)).reshape(m, -1)
    sv = np.linalg.svd(full * (ww[:, None]), compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-14 * sv[0] else float("inf")
    return {
        "name": name, "kx": kx, "ky": ky, "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "z": [rp(v) for v in z], "w": [rp(v) for v in w] if w is not None else None,
        "tx_interior": [rp(v) for v in txi], "ty_interior": [rp(v) for v in tyi],
        "bbox": [rp(v) for v in box], "eps": rp(eps) if eps is not None else None,
        "tx": [rp(v) for v in tx], "ty": [rp(v) for v in ty], "c": [fm(v) for v in spl.get_coeffs()],
        "fp": fm(spl.get_residual()), "ier": int(ier), "cond": fm(cond),
        "warned": len(wl) > 0,
        "gx": [rp(v) for v in gx], "gy": [rp(v) for v in gy], "value": [fm(v) for v in vals.ravel()],
    }


def smooth_case(name, kx, ky, m, s, box=None, data_box=(AX, BX, AY, BY), weights=False, fkind="smooth", eps=None):
    x, y = scattered(m, *data_box)
    z = FUNCS[fkind](x, y) + noise(m)
    w = 1.0 + 0.5 * np.cos(np.arange(m)) ** 2 if weights else None
    kw = {}
    if box is not None:
        kw["bbox"] = box
    if eps is not None:
        kw["eps"] = eps
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        spl = SmoothBivariateSpline(x, y, z, w=w, kx=kx, ky=ky, s=s, **kw)
    xb, xe, yb, ye = box if box is not None else (x.min(), x.max(), y.min(), y.max())
    ww = w if w is not None else np.ones(m)
    sm = float(m) if s is None else s
    e = 1e-16 if eps is None else eps
    nx, tx_, ny, ty_, c_, fp_, _, ier = dfitpack.surfit_smth(x, y, z, ww, xb, xe, yb, ye, kx, ky, s=sm, eps=e, lwrk2=1)
    if ier > 10:
        nx, tx_, ny, ty_, c_, fp_, _, ier = dfitpack.surfit_smth(x, y, z, ww, xb, xe, yb, ye, kx, ky, s=sm, eps=e, lwrk2=ier)
    tx, ty = spl.get_knots()
    assert np.array_equal(tx, tx_[:nx]) and np.array_equal(ty, ty_[:ny])
    gx, gy, vals = grid_values(spl, xb, xe, yb, ye)
    return {
        "name": name, "kx": kx, "ky": ky, "x": [rp(v) for v in x], "y": [rp(v) for v in y],
        "z": [rp(v) for v in z], "w": [rp(v) for v in w] if w is not None else None,
        "s": rp(s) if s is not None else None, "bbox": [rp(v) for v in box] if box is not None else None,
        "eps": rp(eps) if eps is not None else None,
        "tx": [rp(v) for v in tx], "ty": [rp(v) for v in ty], "c": [fm(v) for v in spl.get_coeffs()],
        "fp": fm(spl.get_residual()), "ier": int(ier), "warned": len(wl) > 0,
        "gx": [rp(v) for v in gx], "gy": [rp(v) for v in gy], "value": [fm(v) for v in vals.ravel()],
    }


def rect_error_cases():
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 2.0, 7)
    z = np.add.outer(x, y ** 2)
    cases = []

    def attempt(name, xx, yy, zz, **kw):
        try:
            RectBivariateSpline(xx, yy, zz, **kw)
            raises = False
        except Exception:  # ValueError, or the f2py wrapper's own error class
            raises = True
        cases.append({"name": name, "x": [rp(v) for v in xx], "y": [rp(v) for v in yy],
                      "z_shape": list(np.shape(zz)), "z": [rp(v) for v in np.ravel(zz)],
                      "kx": kw.get("kx", 3), "ky": kw.get("ky", 3), "s": rp(kw.get("s", 0.0)),
                      "bbox": [rp(v) for v in kw["bbox"]] if "bbox" in kw else None, "raises": raises})

    attempt("valid", x, y, z)
    attempt("unsorted x", x[[0, 2, 1, 3, 4, 5]], y, z)
    attempt("duplicate y", x, np.array([0.0, 0.3, 0.3, 0.9, 1.2, 1.5, 2.0]), z)
    attempt("too few x for kx=3", x[:3], y, z[:3])
    attempt("minimum x for kx=3", x[:4], y, z[:4])
    attempt("shape mismatch", x, y, z.T)
    attempt("s < 0", x, y, z, s=-1.0)
    attempt("kx = 0", x, y, z, kx=0)
    attempt("kx = 6", x, y, z, kx=6, ky=3)
    attempt("bbox inside the data", x, y, z, bbox=[0.1, 1.0, 0.0, 2.0])
    attempt("bbox larger", x, y, z, bbox=[-0.5, 1.5, -1.0, 2.5])
    return cases


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))

    rect = []
    for kx, ky in ((1, 1), (3, 3), (2, 3), (5, 5), (1, 3), (2, 2), (4, 1)):
        tag = "k%d%d" % (kx, ky)
        rect.append(rect_case(tag + "/uniform/smooth", kx, ky, "uniform", "uniform", max(7, kx + 2), max(6, ky + 2),
                              "smooth"))
        if (kx, ky) != (2, 2):
            rect.append(rect_case(tag + "/nonuniform/smooth", kx, ky, "geometric", "halton", 8 + kx % 2,
                                  7 + ky % 2, "smooth"))
        rect.append(rect_case(tag + "/minimum/smooth", kx, ky, "uniform", "geometric", kx + 1, ky + 1, "smooth"))
    for kx, ky in ((3, 3), (1, 3)):
        rect.append(rect_case("k%d%d/uniform/kink" % (kx, ky), kx, ky, "uniform", "uniform", 9, 8, "kink"))
    for kx, ky in ((1, 1), (3, 3), (2, 3)):
        rect.append(rect_case("k%d%d/bbox/smooth" % (kx, ky), kx, ky, "halton", "uniform", 7, 6, "smooth",
                              bbox=[AX - 0.5, BX + 0.75, AY - 0.25, BY + 1.0]))
    # smoothing (s > 0): fpregr's knot insertion and p iteration
    rect_smoothing = []
    for kx, ky, s, fk in ((3, 3, 1e-3, "kink"), (1, 1, 0.05, "kink"), (2, 3, 0.01, "kink"),
                          (3, 3, 1e-4, "smooth"), (1, 3, 0.02, "kink"), (5, 5, 1e-3, "kink"), (3, 3, 100.0, "kink")):
        rect_smoothing.append(rect_case("k%d%d/smoothing s=%g/%s" % (kx, ky, s, fk), kx, ky, "uniform", "halton",
                                        10, 8, fk, s=s))
    rect_smoothing.append(rect_case("k33/smoothing s=0.01/bbox/kink", 3, 3, "halton", "uniform", 9, 8, "kink",
                                    s=0.01, bbox=[AX - 0.5, BX + 0.75, AY - 0.25, BY + 1.0]))
    # the `onlyxknots` branch of fpregr: x reaches its interpolation knots first (odd kx: SciPy's
    # fall-through to label 60 resets the y-knots; even kx: back to label 120)
    for kx, ky, fk in ((3, 3, "xkink"), (3, 1, "xkink"), (2, 3, "xkink2"), (2, 2, "xkink2"), (4, 1, "xkink2")):
        rect_smoothing.append(rect_case("k%d%d/smoothing s=0.001/%s (onlyxknots branch)" % (kx, ky, fk), kx, ky,
                                        "uniform", "halton", 10, 8, fk, s=1e-3, onlyx=True))
    rect_defects = [rect_defect_case("k31/s=%g/xkink2 (SciPy returns unsorted ty)" % s, 3, 1, s, "xkink2")
                    for s in (0.01, 0.003)]

    box = (-1.0, 2.0, 0.0, 1.5)
    lsq = [
        lsq_case("k33/full rank", 3, 3, 70, [-0.2, 0.5, 1.1], [0.4, 0.9], box),
        lsq_case("k11/full rank", 1, 1, 50, [-0.4, 0.3, 0.8, 1.5], [0.3, 0.7, 1.2], box),
        lsq_case("k23/weights", 2, 3, 60, [0.1, 0.9], [0.5, 1.0], box, weights=True),
        lsq_case("k13/full rank/kink", 1, 3, 50, [-0.5, 0.0, 0.6, 1.3], [0.75], box, fkind="kink"),
        lsq_case("k55/full rank", 5, 5, 110, [0.4], [0.6], box),
        lsq_case("k33/bbox larger than data", 3, 3, 60, [0.0, 0.8], [0.5], (-1.6, 2.4, -0.3, 1.9), data_box=box),
        lsq_case("k33/rank deficient (empty panels)", 3, 3, 60, [-0.2, 0.5, 1.1, 1.6], [0.4, 0.9], box,
                 data_box=(-1.0, 0.9, 0.0, 1.5)),
        lsq_case("k11/rank deficient (empty panels)", 1, 1, 40, [0.0, 0.5, 1.0, 1.5], [0.5, 1.0], box,
                 data_box=(-1.0, 0.7, 0.0, 1.5)),
        lsq_case("k33/rank deficient eps=1e-2", 3, 3, 60, [-0.2, 0.5, 1.1, 1.6], [0.4, 0.9], box,
                 data_box=(-1.0, 0.9, 0.0, 1.5), eps=1e-2),
        lsq_case("k13/x-y interchange, rank deficient", 1, 3, 60, [0.5], [0.2, 0.4, 0.6, 0.8, 1.0, 1.2], box,
                 data_box=(-1.0, 2.0, 0.0, 0.9), swap=True),
        lsq_case("k13/x-y interchange, full rank", 1, 3, 70, [0.5], [0.3, 0.6, 0.9, 1.2], box, swap=True),
    ]

    smooth = [
        smooth_case("k33/default s=m", 3, 3, 80, None),
        smooth_case("k33/s=0.02", 3, 3, 80, 0.02),
        smooth_case("k33/s=0.003", 3, 3, 80, 0.003),
        smooth_case("k33/s=1e-4 (nxest reached)", 3, 3, 80, 1e-4),
        smooth_case("k11/s=0.1", 1, 1, 80, 0.1),
        smooth_case("k23/s=0.01/weights", 2, 3, 80, 0.01, weights=True),
        smooth_case("k13/s=0.05/kink", 1, 3, 80, 0.05, fkind="kink"),
        smooth_case("k55/s=0.002", 5, 5, 110, 0.002),
        smooth_case("k33/s=0.01/bbox", 3, 3, 80, 0.01, box=(AX - 0.5, BX + 0.5, AY - 0.25, BY + 0.5)),
        smooth_case("k33/s=0 (interpolation requested)", 3, 3, 50, 0.0),
        smooth_case("k22/s=0.05/kink", 2, 2, 90, 0.05, fkind="kink"),
        smooth_case("k31/s=0.01/eps=1e-8", 3, 1, 80, 0.01, eps=1e-8),
    ]

    meta = {
        "generator": "scripts/reference_values/gen_interpolate_bivariate.py",
        "scipy": scipy.__version__, "numpy": np.__version__,
    }
    docs = [
        ("bivariate_reference.json", {
            "meta": dict(meta, note="RectBivariateSpline (FITPACK regrid); inputs repr of doubles, results 17 "
                                     "significant digits; z row-major (x index first), values on gx x gy row-major"),
            "rect": rect, "rect_errors": rect_error_cases()}),
        ("bivariate_smoothing_reference.json", {
            "meta": dict(meta, note="RectBivariateSpline with s > 0 (FITPACK regrid), LSQBivariateSpline / "
                                     "SmoothBivariateSpline (FITPACK surfit); inputs repr of doubles, results 17 "
                                     "significant digits; values on gx x gy row-major"),
            "rect_smoothing": rect_smoothing, "rect_scipy_defect": rect_defects, "lsq": lsq, "smooth": smooth}),
    ]
    sizes = []
    for fname, doc in docs:
        out_path = os.path.join(root, "scirs2-interpolate", "tests", "data", fname)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, separators=(",", ":"), sort_keys=True)
            handle.write("\n")
        sizes.append("%s %d bytes" % (os.path.relpath(out_path, root), os.path.getsize(out_path)))
    print("wrote %s: %d rect cases, %d rect smoothing cases, %d SciPy-defect cases, %d error cases, %d lsq cases, "
          "%d smooth cases" % (", ".join(sizes), len(rect), len(rect_smoothing), len(rect_defects),
                               len(docs[0][1]["rect_errors"]), len(lsq), len(smooth)))


if __name__ == "__main__":
    main()
