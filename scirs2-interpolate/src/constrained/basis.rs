//! B-spline basis machinery of the constrained-spline solver (all in `f64`)
//!
//! A spline of degree `k` on the knot vector `t` (length `m + k + 1`, `m` coefficients) is
//! `s(x) = Σ_j c_j B_j(x)`.  This module provides
//!
//! * knot-vector construction (clamped end knots of multiplicity `k + 1`),
//! * rows of the (derivative) collocation matrices: `d^ν B_j / dx^ν (x)`,
//! * the derivative coefficient maps `D_ν` (the `ν`-th derivative of `s` is the degree
//!   `k − ν` spline on the knots `t[ν .. len − ν]` with coefficients `D_ν c`; one step is
//!   `k (c_{j+1} − c_j) / (t_{j+k+1} − t_{j+1})`),
//! * the exact roughness matrix `R = ∫ B_i^{(d)} B_j^{(d)} dx` over the base interval,
//!   computed by Gauss–Legendre quadrature of sufficient order on every knot span (the
//!   integrand is a polynomial of degree `2(k − d)` there).

use scirs2_core::ndarray::{Array1, Array2};

use super::linalg::{matmul, matmul_tn};

/// Legendre polynomial `P_n` and `P_{n-1}` at `x`.
fn legendre_pair(n: usize, x: f64) -> (f64, f64) {
    let mut p0 = 1.0;
    let mut p1 = x;
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    (p1, p0)
}

/// Gauss–Legendre nodes and weights on `[-1, 1]` (Newton iteration on `P_n`).
pub(crate) fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (pn, pn1) = legendre_pair(n, x);
            let dp = n as f64 * (x * pn - pn1) / (x * x - 1.0);
            let dx = pn / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let (pn, pn1) = legendre_pair(n, x);
        let dp = n as f64 * (x * pn - pn1) / (x * x - 1.0);
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
    }
    (nodes, weights)
}

/// Clamped knot vector: `k + 1` copies of `lo`, the interior knots, `k + 1` copies of `hi`.
pub(crate) fn clamped_knots(lo: f64, hi: f64, interior: &[f64], k: usize) -> Vec<f64> {
    let mut t = Vec::with_capacity(interior.len() + 2 * (k + 1));
    t.extend(std::iter::repeat_n(lo, k + 1));
    t.extend_from_slice(interior);
    t.extend(std::iter::repeat_n(hi, k + 1));
    t
}

/// Index `i` with `t[i] <= x < t[i+1]` among the non-empty spans `k ..= m - 1`
/// (`x = t[m]` belongs to the last non-empty span; `x` is clipped to the base interval).
fn find_span(t: &[f64], k: usize, m: usize, x: f64) -> usize {
    let x = x.clamp(t[k], t[m]);
    if x >= t[m] {
        let mut i = m - 1;
        while i > k && t[i] >= t[i + 1] {
            i -= 1;
        }
        return i;
    }
    let mut lo = k;
    let mut hi = m;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The `q + 1` possibly non-zero B-splines of degree `q` at `x` in span `i` (Cox–de Boor,
/// Piegl & Tiller `BasisFuns`).
fn basis_funs(t: &[f64], q: usize, i: usize, x: f64) -> Vec<f64> {
    let mut n = vec![0.0; q + 1];
    let mut left = vec![0.0; q + 1];
    let mut right = vec![0.0; q + 1];
    n[0] = 1.0;
    for j in 1..=q {
        left[j] = x - t[i + 1 - j];
        right[j] = t[i + j] - x;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom != 0.0 { n[r] / denom } else { 0.0 };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

/// One differentiation step as a matrix: `(m-1) × m`, rows `k (e_{j+1} − e_j) / (t_{j+k+1} − t_{j+1})`
/// (zero rows where the knot difference vanishes).
fn derivative_step(t: &[f64], k: usize, m: usize) -> Array2<f64> {
    let mut d = Array2::<f64>::zeros((m.saturating_sub(1), m));
    for j in 0..m.saturating_sub(1) {
        let dt = t[j + k + 1] - t[j + 1];
        if dt > 0.0 {
            let f = k as f64 / dt;
            d[[j, j]] = -f;
            d[[j, j + 1]] = f;
        }
    }
    d
}

/// Coefficient map `D_ν` of the `ν`-th derivative: `(m − ν) × m` (identity for `ν = 0`).
/// For `ν > k` the derivative is zero and an `(m-ν)`-less empty map is not meaningful:
/// callers must keep `ν <= k`.
pub(crate) fn derivative_map(t: &[f64], k: usize, m: usize, nu: usize) -> Array2<f64> {
    let mut d = Array2::<f64>::eye(m);
    let mut cur_k = k;
    let mut cur_m = m;
    for s in 0..nu {
        let ts = &t[s..t.len() - s];
        let step = derivative_step(ts, cur_k, cur_m);
        d = matmul(&step, &d);
        cur_k -= 1;
        cur_m -= 1;
    }
    d
}

/// Row of `d^ν B_j / dx^ν (x)` for all `j` (right-continuous convention at knots, the last
/// piece at the right end).  Zero for `ν > k`.
pub(crate) fn basis_row(
    t: &[f64],
    k: usize,
    m: usize,
    x: f64,
    nu: usize,
    dmap: Option<&Array2<f64>>,
) -> Array1<f64> {
    let mut row = Array1::<f64>::zeros(m);
    if nu > k {
        return row;
    }
    if nu == 0 {
        let i = find_span(t, k, m, x);
        let b = basis_funs(t, k, i, x.clamp(t[k], t[m]));
        for (a, v) in b.iter().enumerate() {
            row[i - k + a] = *v;
        }
        return row;
    }
    let q = k - nu;
    let tl = &t[nu..t.len() - nu];
    let ml = m - nu;
    let owned;
    let dm = match dmap {
        Some(d) => d,
        None => {
            owned = derivative_map(t, k, m, nu);
            &owned
        }
    };
    let i = find_span(tl, q, ml, x);
    let b = basis_funs(tl, q, i, x.clamp(tl[q], tl[ml]));
    for (a, v) in b.iter().enumerate() {
        let jl = i - q + a;
        for j in 0..m {
            row[j] += v * dm[[jl, j]];
        }
    }
    row
}

/// Design matrix of `d^ν B_j / dx^ν` at the points `xs`.
pub(crate) fn design_matrix(t: &[f64], k: usize, m: usize, xs: &[f64], nu: usize) -> Array2<f64> {
    let dmap = if nu > 0 && nu <= k {
        Some(derivative_map(t, k, m, nu))
    } else {
        None
    };
    let mut a = Array2::<f64>::zeros((xs.len(), m));
    for (i, &x) in xs.iter().enumerate() {
        let r = basis_row(t, k, m, x, nu, dmap.as_ref());
        for j in 0..m {
            a[[i, j]] = r[j];
        }
    }
    a
}

/// Order of the derivative penalised by the roughness functional: `min(2, k)`.
pub(crate) fn penalty_order(k: usize) -> usize {
    k.min(2)
}

/// Exact roughness matrix `R_ij = ∫ B_i^{(d)}(x) B_j^{(d)}(x) dx` over `[t_k, t_m]`,
/// `d = penalty_order(k)`.
pub(crate) fn roughness_matrix(t: &[f64], k: usize, m: usize) -> Array2<f64> {
    let d = penalty_order(k);
    let q = k - d;
    let tl = &t[d..t.len() - d];
    let ml = m - d;
    let (gx, gw) = gauss_legendre(q + 1);
    let mut gram = Array2::<f64>::zeros((ml, ml));
    // spans of the lower-degree spline: indices q ..= ml - 1
    for i in q..ml {
        let a = tl[i];
        let b = tl[i + 1];
        if b <= a {
            continue;
        }
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        for (xg, wg) in gx.iter().zip(gw.iter()) {
            let x = mid + half * xg;
            let bf = basis_funs(tl, q, i, x);
            let w = wg * half;
            for r in 0..=q {
                for c in 0..=q {
                    gram[[i - q + r, i - q + c]] += w * bf[r] * bf[c];
                }
            }
        }
    }
    let dm = derivative_map(t, k, m, d);
    let gd = matmul(&gram, &dm);
    matmul_tn(&dm, &gd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let (x, w) = gauss_legendre(4);
        let i6: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(6)).sum();
        assert!((i6 - 2.0 / 7.0).abs() < 1e-14);
        let s: f64 = w.iter().sum();
        assert!((s - 2.0).abs() < 1e-14);
    }

    #[test]
    fn partition_of_unity_and_derivative_of_linear() {
        let t = clamped_knots(0.0, 1.0, &[0.3, 0.55, 0.8], 3);
        let m = t.len() - 4;
        let row = basis_row(&t, 3, m, 0.42, 0, None);
        assert!((row.sum() - 1.0).abs() < 1e-14);
        // sum of derivative rows of the partition of unity vanishes
        let d1 = basis_row(&t, 3, m, 0.42, 1, None);
        assert!(d1.sum().abs() < 1e-12);
        let d2 = basis_row(&t, 3, m, 0.9, 2, None);
        assert!(d2.sum().abs() < 1e-11);
    }

    #[test]
    fn roughness_of_cubic_bezier_matches_closed_form() {
        // single cubic span on [0, 1]: s'' of the Bernstein basis, ∫ (s'')² computed exactly
        let t = clamped_knots(0.0, 1.0, &[], 3);
        let r = roughness_matrix(&t, 3, 4);
        // s(x) = x^2 has Bernstein coefficients (0, 0, 1/3, 1) and ∫ (2)^2 = 4
        let c = [0.0, 0.0, 1.0 / 3.0, 1.0];
        let mut q = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                q += c[i] * r[[i, j]] * c[j];
            }
        }
        assert!((q - 4.0).abs() < 1e-13, "{q}");
    }
}
