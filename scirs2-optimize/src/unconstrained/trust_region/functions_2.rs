//! Trust-region methods with a nearly exact, a conjugate-gradient and a Lanczos solution of the
//! subproblem

use crate::error::OptimizeError;
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::numeric::matrix_functions::symmetric_eigen;

use super::functions::minimize_dense;

/// Implements the Trust-region nearly exact algorithm
///
/// `Options::bounds` are respected.
#[allow(dead_code)]
pub fn minimize_trust_exact<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64> + Clone,
{
    minimize_dense(fun, x0, options, trust_region_exact_subproblem)
}

/// Solve the trust-region subproblem using the conjugate gradient method of Steihaug and Toint
pub(super) fn trust_region_subproblem(
    g: &Array1<f64>,
    hess: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, bool) {
    let n = g.len();
    let g_norm = g.dot(g).sqrt();
    let mut s = Array1::zeros(n);
    if g_norm == 0.0 {
        return (s, false);
    }
    let cg_tol = g_norm * f64::min(0.1, g_norm.sqrt());
    let mut p = -g;
    let mut r = g.clone();
    let mut rr = r.dot(&r);
    for _ in 0..2 * n + 10 {
        let hp = hess.dot(&p);
        let php = p.dot(&hp);
        if !(php > 0.0) {
            return (find_boundary_step(&s, &p, trust_radius), true);
        }
        let alpha = rr / php;
        let s_next = &s + &(&p * alpha);
        if !(s_next.dot(&s_next).sqrt() < trust_radius) {
            return (find_boundary_step(&s, &p, trust_radius), true);
        }
        s = s_next;
        r = &r + &(&hp * alpha);
        let rr_next = r.dot(&r);
        if rr_next.sqrt() <= cg_tol {
            break;
        }
        p = &p * (rr_next / rr) - &r;
        rr = rr_next;
    }
    (s, false)
}

/// Solve the trust region subproblem using the Lanczos method
///
/// In the basis of the Lanczos vectors the Hessian is tridiagonal and the gradient a multiple of
/// the first basis vector. The small problem is solved exactly; the last component of its
/// solution times the next off-diagonal element is the residual of the large one.
pub(super) fn trust_region_lanczos_subproblem(
    g: &Array1<f64>,
    hess: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, bool) {
    let n = g.len();
    let g_norm = g.dot(g).sqrt();
    if g_norm == 0.0 {
        return (Array1::zeros(n), false);
    }
    let tolerance = g_norm * f64::min(1e-2, g_norm.sqrt());
    let mut basis: Vec<Array1<f64>> = vec![g / g_norm];
    let mut diagonal: Vec<f64> = Vec::new();
    let mut beside: Vec<f64> = Vec::new();
    loop {
        let k = basis.len();
        let mut w = hess.dot(&basis[k - 1]);
        diagonal.push(w.dot(&basis[k - 1]));
        // Twice, because once is not enough to keep the vectors orthogonal.
        for _ in 0..2 {
            for v in &basis {
                let overlap = w.dot(v);
                w.scaled_add(-overlap, v);
            }
        }
        let next = w.dot(&w).sqrt();
        let scale = diagonal
            .iter()
            .chain(&beside)
            .fold(f64::MIN_POSITIVE, |m: f64, v| m.max(v.abs()));
        let last = k == n || !(next > 1e-12 * scale);
        if last || k < 10 || k % 5 == 0 {
            let small = Array2::from_shape_fn((k, k), |(i, j)| match i.abs_diff(j) {
                0 => diagonal[i],
                1 => beside[i.min(j)],
                _ => 0.0,
            });
            let mut rhs = Array1::zeros(k);
            rhs[0] = g_norm;
            let (h, hits) = trust_region_exact_subproblem(&rhs, &small, trust_radius);
            if last || next * h[k - 1].abs() <= tolerance {
                let mut step = Array1::zeros(n);
                for (v, &weight) in basis.iter().zip(&h) {
                    step.scaled_add(weight, v);
                }
                return (step, hits);
            }
        }
        beside.push(next);
        basis.push(w / next);
    }
}

/// Solve the trust region subproblem using the exact method with eigendecomposition
///
/// The solution is `p(λ) = -(H + λ)⁻¹ g` with the smallest `λ >= 0` for which the matrix is
/// positive semidefinite and `|p| <= radius` (Moré & Sorensen, SIAM J. Sci. Stat. Comput. 4,
/// 1983). In the "hard case" a part along the eigenvector of the smallest eigenvalue is added.
fn trust_region_exact_subproblem(
    g: &Array1<f64>,
    hess: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, bool) {
    let n = g.len();
    let g_norm = g.dot(g).sqrt();
    if g_norm == 0.0 {
        return (Array1::zeros(n), false);
    }
    let Ok((eigvals, eigvecs)) = symmetric_eigen(&hess.view()) else {
        // The Hessian is not finite: the direction of the gradient is all that is known.
        return (g * (-trust_radius / g_norm), true);
    };
    let (lowest, min_eigval) =
        eigvals
            .iter()
            .copied()
            .enumerate()
            .fold(
                (0, f64::INFINITY),
                |m, (i, v)| if v < m.1 { (i, v) } else { m },
            );
    let rotated = eigvecs.t().dot(g);
    let coefficients = |lambda: f64| -> Array1<f64> {
        rotated
            .iter()
            .zip(&eigvals)
            .map(|(&c, &e)| if c == 0.0 { 0.0 } else { -c / (e + lambda) })
            .collect()
    };
    let length = |p: &Array1<f64>| p.dot(p).sqrt();

    if min_eigval > 0.0 {
        let p = coefficients(0.0);
        if length(&p) <= trust_radius {
            return (eigvecs.dot(&p), false);
        }
    }

    let mut low = (-min_eigval).max(0.0);
    let mut high = (g_norm / trust_radius - min_eigval).max(low);
    let spread = eigvals.iter().fold(0.0, |m: f64, v| m.max(v.abs()));

    // Hard case: the gradient has no part along the lowest eigenvectors, so that `|p(λ)|` stays
    // below the radius down to the smallest admissible λ.
    if min_eigval <= 0.0 {
        let mut p: Array1<f64> = rotated
            .iter()
            .zip(&eigvals)
            .map(|(&c, &e)| {
                if e - min_eigval <= 1e-12 * spread {
                    0.0
                } else {
                    -c / (e - min_eigval)
                }
            })
            .collect();
        let along: f64 = rotated
            .iter()
            .zip(&eigvals)
            .filter(|(_, &e)| e - min_eigval <= 1e-12 * spread)
            .map(|(&c, _)| c * c)
            .sum::<f64>()
            .sqrt();
        let missing = trust_radius * trust_radius - p.dot(&p);
        if along <= 1e-14 * g_norm && missing >= 0.0 {
            if min_eigval == 0.0 {
                return (eigvecs.dot(&p), false);
            }
            p[lowest] = missing.sqrt();
            return (eigvecs.dot(&p), true);
        }
    }

    let mut lambda = if low > 0.0 { 0.5 * (low + high) } else { low };
    for _ in 0..200 {
        let p = coefficients(lambda);
        let size = length(&p);
        if (size - trust_radius).abs() <= 1e-10 * trust_radius {
            break;
        }
        if size > trust_radius {
            low = lambda;
        } else {
            high = lambda;
        }
        // Newton's method for 1/|p(λ)| - 1/radius, which is nearly linear in λ
        let weighted: f64 = p
            .iter()
            .zip(&eigvals)
            .map(|(&c, &e)| if c == 0.0 { 0.0 } else { c * c / (e + lambda) })
            .sum();
        let next = lambda + (size * size / weighted) * (size - trust_radius) / trust_radius;
        lambda = if next > low && next < high {
            next
        } else {
            0.5 * (low + high)
        };
        if high - low <= 1e-15 * high {
            break;
        }
    }
    let mut p = coefficients(lambda);
    let size = length(&p);
    if size > trust_radius {
        p *= trust_radius / size;
    }
    (eigvecs.dot(&p), true)
}

/// Find a step that lies on the trust region boundary
fn find_boundary_step(s: &Array1<f64>, p: &Array1<f64>, trust_radius: f64) -> Array1<f64> {
    let a = p.dot(p);
    let half_b = s.dot(p);
    let c = f64::min(s.dot(s) - trust_radius * trust_radius, 0.0);
    let root = (half_b * half_b - a * c).sqrt();
    let alpha = if half_b > 0.0 {
        -c / (half_b + root)
    } else {
        (root - half_b) / a
    };
    s + &(p * alpha)
}
