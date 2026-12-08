//! Small dense linear-algebra kernels used by the constrained-spline quadratic program.
//!
//! Everything works on `f64` and `ndarray` arrays.  The module is deliberately
//! self-contained (it does not depend on `numerical_stability` or on any other solver of
//! the crate): a Cholesky factorisation, triangular solves and a Householder QR
//! factorisation with column pivoting that also produces the explicit orthogonal factor.

use scirs2_core::ndarray::{Array1, Array2};

/// Cholesky factor `L` (lower triangular, `A = L Lᵀ`) of a symmetric matrix.
///
/// Only the lower triangle of `a` is read.  Returns `None` when `a` is not numerically
/// positive definite: a pivot that is not larger than `rel_tol` times the largest diagonal
/// entry (or not finite) is treated as zero.
pub(crate) fn cholesky(a: &Array2<f64>, rel_tol: f64) -> Option<Array2<f64>> {
    let n = a.nrows();
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(a[[i, i]].abs());
    }
    if !max_diag.is_finite() {
        return None;
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut d = a[[j, j]];
        for k in 0..j {
            d -= l[[j, k]] * l[[j, k]];
        }
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(d > rel_tol * max_diag) || !d.is_finite() {
            return None;
        }
        let djj = d.sqrt();
        l[[j, j]] = djj;
        for i in j + 1..n {
            let mut s = a[[i, j]];
            for k in 0..j {
                s -= l[[i, k]] * l[[j, k]];
            }
            l[[i, j]] = s / djj;
        }
    }
    Some(l)
}

/// Solve `L y = b` for lower-triangular `L`.
pub(crate) fn solve_lower(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let n = l.nrows();
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[[i, k]] * y[k];
        }
        y[i] = s / l[[i, i]];
    }
    y
}

/// Solve `Lᵀ x = y` for lower-triangular `L`.
pub(crate) fn solve_lower_t(l: &Array2<f64>, y: &Array1<f64>) -> Array1<f64> {
    let n = l.nrows();
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= l[[k, i]] * x[k];
        }
        x[i] = s / l[[i, i]];
    }
    x
}

/// Solve `A x = b` given the Cholesky factor `L` of `A`.
pub(crate) fn chol_solve(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    solve_lower_t(l, &solve_lower(l, b))
}

/// Householder QR factorisation with column pivoting, `A Π = Q R`.
pub(crate) struct PivotedQr {
    /// The explicit orthogonal factor (`m × m`).
    pub q: Array2<f64>,
    /// The upper-trapezoidal factor (`m × n`).
    pub r: Array2<f64>,
    /// `perm[j]` is the original index of column `j` of `A Π`.
    pub perm: Vec<usize>,
}

/// Householder QR with column pivoting (largest remaining column norm first).
pub(crate) fn pivoted_qr(a: &Array2<f64>) -> PivotedQr {
    let (m, n) = a.dim();
    let mut r = a.clone();
    let mut q = Array2::<f64>::eye(m);
    let mut perm: Vec<usize> = (0..n).collect();
    let steps = m.min(n);
    for s in 0..steps {
        // Pivot: the remaining column with the largest norm below row s.
        let mut best = s;
        let mut best_norm = -1.0_f64;
        for j in s..n {
            let mut nrm = 0.0;
            for i in s..m {
                nrm += r[[i, j]] * r[[i, j]];
            }
            if nrm > best_norm {
                best_norm = nrm;
                best = j;
            }
        }
        if best != s {
            for i in 0..m {
                let tmp = r[[i, s]];
                r[[i, s]] = r[[i, best]];
                r[[i, best]] = tmp;
            }
            perm.swap(s, best);
        }
        // Householder vector for column s below the diagonal.
        let mut norm = 0.0;
        for i in s..m {
            norm += r[[i, s]] * r[[i, s]];
        }
        let norm = norm.sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if r[[s, s]] > 0.0 { -norm } else { norm };
        let mut v = vec![0.0; m - s];
        for i in s..m {
            v[i - s] = r[[i, s]];
        }
        v[0] -= alpha;
        let vtv: f64 = v.iter().map(|x| x * x).sum();
        if vtv == 0.0 {
            continue;
        }
        // R <- H R
        for j in s..n {
            let mut dot = 0.0;
            for i in s..m {
                dot += v[i - s] * r[[i, j]];
            }
            let f = 2.0 * dot / vtv;
            for i in s..m {
                r[[i, j]] -= f * v[i - s];
            }
        }
        // Q <- Q H
        for i in 0..m {
            let mut dot = 0.0;
            for k in s..m {
                dot += q[[i, k]] * v[k - s];
            }
            let f = 2.0 * dot / vtv;
            for k in s..m {
                q[[i, k]] -= f * v[k - s];
            }
        }
        for i in s + 1..m {
            r[[i, s]] = 0.0;
        }
    }
    PivotedQr { q, r, perm }
}

/// Matrix–vector product `A x`.
pub(crate) fn matvec(a: &Array2<f64>, x: &Array1<f64>) -> Array1<f64> {
    let (m, n) = a.dim();
    let mut y = Array1::<f64>::zeros(m);
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..n {
            s += a[[i, j]] * x[j];
        }
        y[i] = s;
    }
    y
}

/// Matrix–vector product `Aᵀ x`.
pub(crate) fn matvec_t(a: &Array2<f64>, x: &Array1<f64>) -> Array1<f64> {
    let (m, n) = a.dim();
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..m {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        for j in 0..n {
            y[j] += a[[i, j]] * xi;
        }
    }
    y
}

/// Matrix product `A B`.
pub(crate) fn matmul(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (m, k) = a.dim();
    let n = b.ncols();
    let mut c = Array2::<f64>::zeros((m, n));
    for i in 0..m {
        for l in 0..k {
            let ail = a[[i, l]];
            if ail == 0.0 {
                continue;
            }
            for j in 0..n {
                c[[i, j]] += ail * b[[l, j]];
            }
        }
    }
    c
}

/// Matrix product `Aᵀ B`.
pub(crate) fn matmul_tn(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (k, m) = a.dim();
    let n = b.ncols();
    let mut c = Array2::<f64>::zeros((m, n));
    for l in 0..k {
        for i in 0..m {
            let ali = a[[l, i]];
            if ali == 0.0 {
                continue;
            }
            for j in 0..n {
                c[[i, j]] += ali * b[[l, j]];
            }
        }
    }
    c
}

/// Euclidean dot product.
pub(crate) fn dot(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Largest absolute entry of a vector.
pub(crate) fn max_abs(a: &Array1<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_spd_system() {
        let a = scirs2_core::ndarray::array![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let l = cholesky(&a, 1e-14).expect("SPD");
        let b = scirs2_core::ndarray::array![1.0, 2.0, 3.0];
        let x = chol_solve(&l, &b);
        let ax = matvec(&a, &x);
        for i in 0..3 {
            assert!((ax[i] - b[i]).abs() < 1e-14);
        }
    }

    #[test]
    fn cholesky_rejects_singular() {
        let a = scirs2_core::ndarray::array![[1.0, 1.0], [1.0, 1.0]];
        assert!(cholesky(&a, 1e-13).is_none());
    }

    #[test]
    fn pivoted_qr_reconstructs() {
        let a = scirs2_core::ndarray::array![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 10.0],
            [1.0, 0.0, 1.0]
        ];
        let f = pivoted_qr(&a);
        let qr = matmul(&f.q, &f.r);
        for i in 0..4 {
            for j in 0..3 {
                assert!((qr[[i, j]] - a[[i, f.perm[j]]]).abs() < 1e-13);
            }
        }
    }
}
