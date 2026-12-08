//! Exact solver for strictly convex (after equality elimination) quadratic programs
//!
//! ```text
//!     minimise   ½ cᵀ H c + gᵀ c
//!     subject to E c  = e          (equalities)
//!                G c ≥ h           (inequalities)
//! ```
//!
//! with `H` symmetric positive semi-definite.
//!
//! # Method
//!
//! 1. Every row of `E` and `G` is scaled to unit Euclidean norm.
//! 2. The equalities are eliminated exactly: a Householder QR factorisation with column
//!    pivoting of `Eᵀ` gives its rank `r`, a particular solution `c_p` (minimum norm) and an
//!    orthonormal basis `Z` of the null space of `E`.  Redundant equality rows are dropped
//!    but must be consistent with the others, otherwise the problem is infeasible.
//!    Every feasible point is `c = c_p + Z u`.
//! 3. The reduced Hessian `Zᵀ H Z` must be positive definite (checked by a Cholesky
//!    factorisation).  If it is not, the minimiser is not unique and an error is returned
//!    (no minimum-norm selection, no regularisation).
//! 4. The reduced problem `min ½uᵀH̃u + g̃ᵀu  s.t.  G̃u ≥ h̃` is solved by the dual
//!    active-set method of Goldfarb & Idnani (1983): start from the unconstrained
//!    minimiser, repeatedly pick the most violated inequality and move along the primal
//!    step / dual step until it is satisfied; constraints leave the active set when their
//!    multipliers reach zero.  The method terminates finitely; if the iteration limit (a
//!    very generous multiple of the problem size) were reached, an error is returned, never
//!    the current iterate.  If an added constraint cannot be satisfied (the primal step
//!    does not exist and no multiplier can be driven to zero) the problem is infeasible and
//!    the offending inequality row is reported.
//! 5. The final active set is polished: the equality-constrained KKT system of the active
//!    set is solved directly (with iterative refinement) and the multipliers are recovered.
//! 6. The result is certified before it is returned: stationarity, primal feasibility of
//!    equalities and inequalities, non-negative multipliers and complementarity are
//!    verified on the original (unreduced) data; a failure is an error.

use scirs2_core::ndarray::{Array1, Array2};

use super::linalg::{
    chol_solve, cholesky, dot, matmul, matmul_tn, matvec, matvec_t, max_abs, pivoted_qr,
};

/// Rank tolerance of the equality system (relative to the largest `|R_ii|`; rows are unit norm).
const RANK_TOL: f64 = 1e-10;
/// Consistency tolerance of redundant equality rows (rows are unit norm).
const EQ_CONSISTENCY_TOL: f64 = 1e-9;
/// Feasibility tolerance of unit-norm inequality rows.
const FEAS_TOL: f64 = 1e-11;
/// Relative pivot tolerance of the Cholesky factorisation of the reduced Hessian.
const PD_TOL: f64 = 1e-14;
/// A primal step direction `z` is treated as zero when `nᵀz <= Z_TOL · nᵀH⁻¹n`.
const Z_TOL: f64 = 1e-10;
/// Smallest dual step direction component that limits the dual step.
const R_TOL: f64 = 1e-14;
/// Relative tolerance of the final KKT certificate.
const KKT_TOL: f64 = 1e-8;

/// A quadratic program in the form documented at the top of the module.
pub(crate) struct QpProblem<'a> {
    pub h: &'a Array2<f64>,
    pub g: &'a Array1<f64>,
    pub eq: &'a Array2<f64>,
    pub eq_rhs: &'a Array1<f64>,
    pub ineq: &'a Array2<f64>,
    pub ineq_rhs: &'a Array1<f64>,
}

/// Reasons why the program has no (unique) solution.
#[derive(Debug, Clone)]
pub(crate) enum QpFailure {
    /// An equality row contradicts the other equalities (index into the equality rows).
    InconsistentEquality { row: usize, residual: f64 },
    /// An inequality row (index into the inequality rows) cannot be satisfied together with
    /// the equalities and the other inequalities.
    InfeasibleInequality { row: usize },
    /// The reduced Hessian is singular: the minimiser is not unique.
    NotUnique { reduced_dim: usize },
    /// The iteration limit was reached.
    NoConvergence { iterations: usize },
    /// The computed point failed the KKT certificate (or a factorisation broke down).
    Numerical(String),
}

/// A certified solution.
#[derive(Debug, Clone)]
pub(crate) struct QpSolution {
    /// Optimal point.
    pub x: Array1<f64>,
    /// `½ xᵀ H x + gᵀ x`.
    pub objective: f64,
    /// Active inequality rows (original indices) with their multipliers (w.r.t. the
    /// unit-norm scaled row).
    pub active: Vec<(usize, f64)>,
    /// Largest scaled KKT residual of the certificate.
    pub kkt_residual: f64,
    /// Active-set iterations.
    pub iterations: usize,
    /// Rank of the equality system.
    pub equality_rank: usize,
    /// Dimension of the reduced problem (number of free variables).
    pub reduced_dim: usize,
}

fn scale_rows(a: &Array2<f64>, rhs: &Array1<f64>) -> (Array2<f64>, Array1<f64>, Vec<f64>) {
    let mut out = a.clone();
    let mut r = rhs.clone();
    let mut norms = Vec::with_capacity(a.nrows());
    for i in 0..a.nrows() {
        let mut s = 0.0;
        for j in 0..a.ncols() {
            s += a[[i, j]] * a[[i, j]];
        }
        let n = s.sqrt();
        norms.push(n);
        if n > 0.0 {
            for j in 0..a.ncols() {
                out[[i, j]] /= n;
            }
            r[i] /= n;
        }
    }
    (out, r, norms)
}

/// Solve the quadratic program, see the module documentation.
pub(crate) fn solve_qp(prob: &QpProblem<'_>) -> Result<QpSolution, QpFailure> {
    let m = prob.g.len();
    if prob.h.nrows() != m || prob.h.ncols() != m || prob.eq.ncols() != m || prob.ineq.ncols() != m
    {
        return Err(QpFailure::Numerical(
            "inconsistent dimensions in the quadratic program".to_string(),
        ));
    }
    for v in prob.h.iter().chain(prob.g.iter()) {
        if !v.is_finite() {
            return Err(QpFailure::Numerical(
                "the quadratic program contains non-finite numbers".to_string(),
            ));
        }
    }

    let (eq, eq_rhs, _eq_norms) = scale_rows(prob.eq, prob.eq_rhs);
    let (g_full, h_full, g_norms) = scale_rows(prob.ineq, prob.ineq_rhs);
    let q = eq.nrows();

    // ---- equality elimination -------------------------------------------------------
    let mut c_p = Array1::<f64>::zeros(m);
    let mut z_basis = Array2::<f64>::eye(m);
    let mut rank = 0usize;
    if q > 0 {
        let et = eq.t().to_owned();
        let f = pivoted_qr(&et);
        let r00 = if m > 0 && q > 0 {
            f.r[[0, 0]].abs()
        } else {
            0.0
        };
        let steps = m.min(q);
        while rank < steps && f.r[[rank, rank]].abs() > RANK_TOL * r00 {
            rank += 1;
        }
        // R11^T z1 = e_perm[0..rank]
        let mut z1 = Array1::<f64>::zeros(rank);
        for j in 0..rank {
            let mut s = eq_rhs[f.perm[j]];
            for i in 0..j {
                s -= f.r[[i, j]] * z1[i];
            }
            z1[j] = s / f.r[[j, j]];
        }
        for i in 0..m {
            let mut s = 0.0;
            for j in 0..rank {
                s += f.q[[i, j]] * z1[j];
            }
            c_p[i] = s;
        }
        // Redundant rows must be consistent.
        for j in rank..q {
            let orig = f.perm[j];
            let mut s = 0.0;
            for i in 0..m {
                s += eq[[orig, i]] * c_p[i];
            }
            let res = (eq_rhs[orig] - s).abs();
            if res > EQ_CONSISTENCY_TOL * (1.0 + eq_rhs[orig].abs()) {
                return Err(QpFailure::InconsistentEquality {
                    row: orig,
                    residual: res,
                });
            }
        }
        let mut zb = Array2::<f64>::zeros((m, m - rank));
        for i in 0..m {
            for j in rank..m {
                zb[[i, j - rank]] = f.q[[i, j]];
            }
        }
        z_basis = zb;
    }
    let p = m - rank;

    // ---- reduced problem --------------------------------------------------------------
    let hz = matmul(prob.h, &z_basis);
    let mut h_red = matmul_tn(&z_basis, &hz);
    for i in 0..p {
        for j in 0..i {
            let avg = 0.5 * (h_red[[i, j]] + h_red[[j, i]]);
            h_red[[i, j]] = avg;
            h_red[[j, i]] = avg;
        }
    }
    let hcp = matvec(prob.h, &c_p);
    let g_total = &hcp + prob.g;
    let g_red = matvec_t(&z_basis, &g_total);
    let gz = matmul(&g_full, &z_basis);
    let gcp = matvec(&g_full, &c_p);

    // Inequality rows in the reduced space, unit norm, with their original index.
    let mut rows: Vec<usize> = Vec::new();
    let mut gr = Vec::<Array1<f64>>::new();
    let mut hr = Vec::<f64>::new();
    let mut red_norms = Vec::<f64>::new();
    for i in 0..g_full.nrows() {
        if g_norms[i] == 0.0 {
            if h_full[i] > FEAS_TOL {
                return Err(QpFailure::InfeasibleInequality { row: i });
            }
            continue;
        }
        let row = gz.row(i).to_owned();
        let nr = dot(&row, &row).sqrt();
        let rhs = h_full[i] - gcp[i];
        if nr <= 1e-12 {
            // constant on the feasible set of the equalities
            if rhs > FEAS_TOL {
                return Err(QpFailure::InfeasibleInequality { row: i });
            }
            continue;
        }
        rows.push(i);
        gr.push(&row / nr);
        hr.push(rhs / nr);
        red_norms.push(nr);
    }
    let nr = rows.len();
    let mut gm = Array2::<f64>::zeros((nr, p));
    let mut hv = Array1::<f64>::zeros(nr);
    for i in 0..nr {
        for j in 0..p {
            gm[[i, j]] = gr[i][j];
        }
        hv[i] = hr[i];
    }

    let l = match cholesky(&h_red, PD_TOL) {
        Some(l) => l,
        None => {
            if p == 0 {
                Array2::<f64>::zeros((0, 0))
            } else {
                return Err(QpFailure::NotUnique { reduced_dim: p });
            }
        }
    };

    let (u, active_red, iterations) = goldfarb_idnani(&l, &g_red, &gm, &hv)?;
    let (u, lambda) = polish(&l, &h_red, &g_red, &gm, &hv, &active_red, u);

    // ---- back to the original variables --------------------------------------------------
    let x = &c_p + &matvec(&z_basis, &u);
    let objective = 0.5 * dot(&x, &matvec(prob.h, &x)) + dot(prob.g, &x);

    // ---- certificate -----------------------------------------------------------------------
    let mut worst = 0.0_f64;
    let scale = 1.0 + max_abs(prob.g) + {
        // largest row sum of |H| |x|: the natural denominator of the stationarity residual
        let mut mx = 0.0_f64;
        for i in 0..m {
            let mut s = 0.0;
            for j in 0..m {
                s += prob.h[[i, j]].abs() * x[j].abs();
            }
            mx = mx.max(s);
        }
        mx
    };
    // equalities
    let ex = matvec(&eq, &x);
    for i in 0..q {
        let r = (ex[i] - eq_rhs[i]).abs() / (1.0 + eq_rhs[i].abs());
        worst = worst.max(r);
        if r > KKT_TOL {
            return Err(QpFailure::Numerical(format!(
                "equality constraint residual {r:.3e} exceeds the certificate tolerance"
            )));
        }
    }
    // inequalities
    let gx = matvec(&g_full, &x);
    for i in 0..g_full.nrows() {
        let viol = (h_full[i] - gx[i]).max(0.0) / (1.0 + h_full[i].abs());
        worst = worst.max(viol);
        if viol > KKT_TOL {
            return Err(QpFailure::Numerical(format!(
                "inequality row {i} violated by {viol:.3e} after the active-set iteration"
            )));
        }
    }
    // dual feasibility, complementarity
    let mut active = Vec::with_capacity(active_red.len());
    let mut stat = &matvec(prob.h, &x) + prob.g;
    for (pos, &ri) in active_red.iter().enumerate() {
        let orig = rows[ri];
        // multiplier with respect to the unit-norm row of the original (unreduced) space
        let lam = lambda[pos] / red_norms[ri];
        if lam < -KKT_TOL {
            return Err(QpFailure::Numerical(format!(
                "negative multiplier {lam:.3e} on inequality row {orig}"
            )));
        }
        let slack = (gx[orig] - h_full[orig]).abs() / (1.0 + h_full[orig].abs());
        worst = worst.max(slack.min(lam.abs()));
        if slack > KKT_TOL && lam.abs() > KKT_TOL {
            return Err(QpFailure::Numerical(format!(
                "complementarity violated on inequality row {orig}"
            )));
        }
        for j in 0..m {
            stat[j] -= lam * g_full[[orig, j]];
        }
        active.push((orig, lam));
    }
    // stationarity: the residual must lie in range(Eᵀ), i.e. Zᵀ residual = 0
    let zt_stat = matvec_t(&z_basis, &stat);
    let st = max_abs(&zt_stat) / scale;
    worst = worst.max(st);
    if st > KKT_TOL {
        return Err(QpFailure::Numerical(format!(
            "stationarity residual {st:.3e} exceeds the certificate tolerance"
        )));
    }
    Ok(QpSolution {
        x,
        objective,
        active,
        kkt_residual: worst,
        iterations,
        equality_rank: rank,
        reduced_dim: p,
    })
}

/// Goldfarb–Idnani dual active-set method for `min ½uᵀHu + gᵀu  s.t.  Gu ≥ h`
/// (`H = L Lᵀ` positive definite, rows of `G` have unit norm).
fn goldfarb_idnani(
    l: &Array2<f64>,
    g: &Array1<f64>,
    gm: &Array2<f64>,
    hv: &Array1<f64>,
) -> Result<(Array1<f64>, Vec<usize>, usize), QpFailure> {
    let p = g.len();
    let nr = gm.nrows();
    if p == 0 {
        return Ok((Array1::zeros(0), Vec::new(), 0));
    }
    let neg_g = g.mapv(|v| -v);
    let mut u = chol_solve(l, &neg_g);
    let mut active: Vec<usize> = Vec::new();
    let mut hn: Vec<Array1<f64>> = Vec::new(); // H^-1 n_j of the active constraints
    let mut lambda: Vec<f64> = Vec::new();
    let mut iterations = 0usize;
    let max_iterations = 100 * (nr + p) + 1000;

    loop {
        // most violated inequality among the inactive ones
        let mut pick: Option<usize> = None;
        let mut worst = -FEAS_TOL;
        for i in 0..nr {
            if active.contains(&i) {
                continue;
            }
            let s = dot(&gm.row(i).to_owned(), &u) - hv[i];
            if s < worst {
                worst = s;
                pick = Some(i);
            }
        }
        let pi = match pick {
            Some(i) => i,
            None => break,
        };
        let n_p = gm.row(pi).to_owned();
        let w = chol_solve(l, &n_p);
        let nw = dot(&n_p, &w);
        let mut lam_p = 0.0_f64;

        loop {
            iterations += 1;
            if iterations > max_iterations {
                return Err(QpFailure::NoConvergence { iterations });
            }
            let qn = active.len();
            let mut r = vec![0.0; qn];
            if qn > 0 {
                let mut mmat = Array2::<f64>::zeros((qn, qn));
                for a in 0..qn {
                    let na = gm.row(active[a]).to_owned();
                    for b in 0..qn {
                        mmat[[a, b]] = dot(&na, &hn[b]);
                    }
                }
                for a in 0..qn {
                    for b in 0..a {
                        let avg = 0.5 * (mmat[[a, b]] + mmat[[b, a]]);
                        mmat[[a, b]] = avg;
                        mmat[[b, a]] = avg;
                    }
                }
                let lm = cholesky(&mmat, 1e-15).ok_or_else(|| {
                    QpFailure::Numerical(
                        "the active constraints became linearly dependent".to_string(),
                    )
                })?;
                let mut rhs = Array1::<f64>::zeros(qn);
                for a in 0..qn {
                    rhs[a] = dot(&n_p, &hn[a]);
                }
                let rv = chol_solve(&lm, &rhs);
                for a in 0..qn {
                    r[a] = rv[a];
                }
            }
            let mut z = w.clone();
            for a in 0..qn {
                for j in 0..p {
                    z[j] -= r[a] * hn[a][j];
                }
            }
            let nz = dot(&n_p, &z);
            let s_p = dot(&n_p, &u) - hv[pi];

            let mut t1 = f64::INFINITY;
            let mut drop_idx: Option<usize> = None;
            for a in 0..qn {
                if r[a] > R_TOL {
                    let ratio = (lambda[a] / r[a]).max(0.0);
                    if ratio < t1 {
                        t1 = ratio;
                        drop_idx = Some(a);
                    }
                }
            }
            let full_possible = nz > Z_TOL * nw;
            let t2 = if full_possible {
                -s_p / nz
            } else {
                f64::INFINITY
            };
            let t = t1.min(t2);
            if !t.is_finite() {
                return Err(QpFailure::InfeasibleInequality { row: pi });
            }
            if full_possible {
                for j in 0..p {
                    u[j] += t * z[j];
                }
            }
            for a in 0..qn {
                lambda[a] -= t * r[a];
            }
            lam_p += t;
            if full_possible && t2 <= t1 {
                active.push(pi);
                hn.push(w.clone());
                lambda.push(lam_p);
                break;
            }
            match drop_idx {
                Some(a) => {
                    active.remove(a);
                    hn.remove(a);
                    lambda.remove(a);
                }
                None => return Err(QpFailure::InfeasibleInequality { row: pi }),
            }
        }
    }
    Ok((u, active, iterations))
}

/// Solve the equality-constrained problem of the final active set directly and refine.
/// Returns the point and the multipliers (one per active row).
fn polish(
    l: &Array2<f64>,
    h: &Array2<f64>,
    g: &Array1<f64>,
    gm: &Array2<f64>,
    hv: &Array1<f64>,
    active: &[usize],
    fallback: Array1<f64>,
) -> (Array1<f64>, Vec<f64>) {
    let p = g.len();
    let qn = active.len();
    if p == 0 {
        return (fallback, vec![0.0; qn]);
    }
    let neg_g = g.mapv(|v| -v);
    let u0 = chol_solve(l, &neg_g);
    if qn == 0 {
        return (u0, Vec::new());
    }
    let rows: Vec<Array1<f64>> = active.iter().map(|&i| gm.row(i).to_owned()).collect();
    let hn: Vec<Array1<f64>> = rows.iter().map(|n| chol_solve(l, n)).collect();
    let mut mmat = Array2::<f64>::zeros((qn, qn));
    for a in 0..qn {
        for b in 0..qn {
            mmat[[a, b]] = dot(&rows[a], &hn[b]);
        }
    }
    for a in 0..qn {
        for b in 0..a {
            let avg = 0.5 * (mmat[[a, b]] + mmat[[b, a]]);
            mmat[[a, b]] = avg;
            mmat[[b, a]] = avg;
        }
    }
    let lm = match cholesky(&mmat, 1e-15) {
        Some(lm) => lm,
        None => return (fallback, vec![0.0; qn]),
    };
    let mut rhs = Array1::<f64>::zeros(qn);
    for a in 0..qn {
        rhs[a] = hv[active[a]] - dot(&rows[a], &u0);
    }
    let mut lam = chol_solve(&lm, &rhs);
    let mut u = u0;
    for a in 0..qn {
        for j in 0..p {
            u[j] += lam[a] * hn[a][j];
        }
    }
    for _ in 0..2 {
        // rho = H u + g - N lam
        let mut rho = &matvec(h, &u) + g;
        for a in 0..qn {
            for j in 0..p {
                rho[j] -= lam[a] * rows[a][j];
            }
        }
        let r1 = rho.mapv(|v| -v);
        let hr1 = chol_solve(l, &r1);
        let mut r2 = Array1::<f64>::zeros(qn);
        for a in 0..qn {
            r2[a] = hv[active[a]] - dot(&rows[a], &u) - dot(&rows[a], &hr1);
        }
        let dlam = chol_solve(&lm, &r2);
        let mut rhs_u = r1.clone();
        for a in 0..qn {
            for j in 0..p {
                rhs_u[j] += dlam[a] * rows[a][j];
            }
        }
        let du = chol_solve(l, &rhs_u);
        for j in 0..p {
            u[j] += du[j];
        }
        for a in 0..qn {
            lam[a] += dlam[a];
        }
    }
    (u, lam.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn unconstrained_minimum() {
        let h = array![[2.0, 0.0], [0.0, 2.0]];
        let g = array![-2.0, -4.0];
        let eq = Array2::<f64>::zeros((0, 2));
        let er = Array1::<f64>::zeros(0);
        let sol = solve_qp(&QpProblem {
            h: &h,
            g: &g,
            eq: &eq,
            eq_rhs: &er,
            ineq: &eq,
            ineq_rhs: &er,
        })
        .expect("solvable");
        assert!((sol.x[0] - 1.0).abs() < 1e-14 && (sol.x[1] - 2.0).abs() < 1e-14);
    }

    #[test]
    fn active_inequality_and_equality() {
        // min (x-1)^2 + (y-2)^2  s.t. x + y = 2, x >= 1.5  ->  (1.5, 0.5)
        let h = array![[2.0, 0.0], [0.0, 2.0]];
        let g = array![-2.0, -4.0];
        let eq = array![[1.0, 1.0]];
        let er = array![2.0];
        let ineq = array![[1.0, 0.0]];
        let ir = array![1.5];
        let sol = solve_qp(&QpProblem {
            h: &h,
            g: &g,
            eq: &eq,
            eq_rhs: &er,
            ineq: &ineq,
            ineq_rhs: &ir,
        })
        .expect("solvable");
        assert!((sol.x[0] - 1.5).abs() < 1e-12 && (sol.x[1] - 0.5).abs() < 1e-12);
        assert_eq!(sol.active.len(), 1);
        assert!(sol.active[0].1 > 0.0);
    }

    #[test]
    fn detects_infeasible() {
        let h = array![[2.0, 0.0], [0.0, 2.0]];
        let g = array![0.0, 0.0];
        let ineq = array![[1.0, 0.0], [-1.0, 0.0]];
        let ir = array![1.0, 0.0]; // x >= 1 and x <= 0
        let eq = Array2::<f64>::zeros((0, 2));
        let er = Array1::<f64>::zeros(0);
        let r = solve_qp(&QpProblem {
            h: &h,
            g: &g,
            eq: &eq,
            eq_rhs: &er,
            ineq: &ineq,
            ineq_rhs: &ir,
        });
        assert!(matches!(r, Err(QpFailure::InfeasibleInequality { .. })));
    }

    #[test]
    fn detects_inconsistent_equalities_and_singular_hessian() {
        let h = array![[2.0, 0.0], [0.0, 0.0]];
        let g = array![0.0, 0.0];
        let eq = array![[1.0, 0.0], [2.0, 0.0]];
        let er = array![1.0, 3.0];
        let e0 = Array2::<f64>::zeros((0, 2));
        let r0 = Array1::<f64>::zeros(0);
        let r = solve_qp(&QpProblem {
            h: &h,
            g: &g,
            eq: &eq,
            eq_rhs: &er,
            ineq: &e0,
            ineq_rhs: &r0,
        });
        assert!(matches!(r, Err(QpFailure::InconsistentEquality { .. })));
        let r = solve_qp(&QpProblem {
            h: &h,
            g: &g,
            eq: &e0,
            eq_rhs: &r0,
            ineq: &e0,
            ineq_rhs: &r0,
        });
        assert!(matches!(r, Err(QpFailure::NotUnique { .. })));
    }
}
