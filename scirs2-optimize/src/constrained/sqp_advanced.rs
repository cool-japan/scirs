//! Advanced Sequential Quadratic Programming (SQP) solver
//!
//! Provides a clean, struct-based API for nonlinear constrained optimization:
//!
//!   minimize  f(x)
//!   subject to  g(x) <= 0   (inequality)
//!               h(x) = 0    (equality)
//!               lb <= x <= ub  (bounds, optional)
//!
//! Algorithm:
//! - BFGS Hessian-of-Lagrangian approximation (Powell-damped updates)
//! - Active-set QP subproblem solver (inner iterations)
//! - L1 exact-penalty merit function with backtracking line search
//! - Lagrange-multiplier estimation via least-squares KKT residual
//!
//! # References
//! - Nocedal & Wright, "Numerical Optimization", 2nd ed., Chapter 18
//! - Boggs & Tolle, "Sequential Quadratic Programming", Acta Numerica 1995

use super::nlp::{
    largest, minimize_nlp, positive_definite, Curvature, Globalization, Nlp, Row, SqpSettings,
    VectorFunction,
};
use super::qp_core::{solve_elastic, solve_qp, LinearRow};
use crate::unconstrained::Bounds;
use scirs2_core::ndarray::{Array1, Array2};
use std::cell::RefCell;

// ─────────────────────────────────────────────────────────────────────────────
// Public types
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for the `SqpSolver`.
#[derive(Debug, Clone)]
pub struct SqpSolver {
    /// Maximum number of outer SQP iterations.
    pub max_iter: usize,
    /// KKT optimality + feasibility convergence tolerance.
    pub tol: f64,
    /// Initial L1 merit-function penalty parameter ρ (without effect: chosen by the solver)
    pub merit_rho: f64,
    /// Step size for finite-difference gradient/Jacobian approximation.
    pub fd_eps: f64,
    /// Maximum number of backtracking line-search steps (without effect: chosen by the solver)
    pub max_ls_iter: usize,
    /// Armijo sufficient-decrease constant (without effect: chosen by the solver)
    pub armijo_c: f64,
    /// Backtracking factor (0 < β < 1) (without effect: chosen by the solver)
    pub backtrack_factor: f64,
    /// Powell-BFGS damping threshold (without effect: chosen by the solver)
    pub bfgs_damping: f64,
}

impl Default for SqpSolver {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-8,
            merit_rho: 10.0,
            fd_eps: 1e-7,
            max_ls_iter: 40,
            armijo_c: 1e-4,
            backtrack_factor: 0.5,
            bfgs_damping: 0.2,
        }
    }
}

impl SqpSolver {
    /// Create a new solver with the given iteration limit and tolerance.
    pub fn new(max_iter: usize, tol: f64) -> Self {
        Self {
            max_iter,
            tol,
            ..Default::default()
        }
    }
}

/// Result from `SqpSolver::minimize`.
#[derive(Debug, Clone)]
pub struct SqpResult {
    /// Optimal decision vector.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub f_val: f64,
    /// L∞ constraint violation (max of |h_i(x)| and max(0, g_j(x))).
    pub constraint_violation: f64,
    /// Number of outer SQP iterations performed.
    pub n_iter: usize,
    /// Whether the KKT conditions were satisfied to tolerance.
    pub converged: bool,
    /// Lagrange multipliers for equality constraints h(x) = 0.
    pub multipliers_eq: Vec<f64>,
    /// KKT multipliers for inequality constraints g(x) ≤ 0.
    pub multipliers_ineq: Vec<f64>,
}

// ─────────────────────────────────────────────────────────────────────────────
// SqpSolver::minimize  (main entry point)
// ─────────────────────────────────────────────────────────────────────────────

impl SqpSolver {
    /// Minimize `f` subject to inequality constraints `g(x) <= 0` and equality
    /// constraints `h(x) = 0`.
    ///
    /// Gradients / Jacobians are estimated by central finite differences when
    /// the caller passes `None` for `grad_f`, `jac_g`, or `jac_h`.
    ///
    /// # Arguments
    /// * `f`      – Objective function.
    /// * `grad_f` – Gradient of `f` (or `None` → finite-diff).
    /// * `g_ineq` – Inequality-constraint function returning a vector (or `None`).
    /// * `jac_g`  – Jacobian of `g` as row vectors (or `None` → finite-diff).
    /// * `h_eq`   – Equality-constraint function (or `None`).
    /// * `jac_h`  – Jacobian of `h` (or `None` → finite-diff).
    /// * `x0`     – Initial point.
    /// * `bounds` – Optional box bounds `(lb, ub)` per variable.
    #[allow(clippy::too_many_arguments)]
    pub fn minimize<F, GF, G, JG, H, JH>(
        &self,
        f: F,
        grad_f: Option<GF>,
        g_ineq: Option<G>,
        jac_g: Option<JG>,
        h_eq: Option<H>,
        jac_h: Option<JH>,
        x0: &[f64],
        bounds: Option<&[(f64, f64)]>,
    ) -> SqpResult
    where
        F: Fn(&[f64]) -> f64,
        GF: Fn(&[f64]) -> Vec<f64>,
        G: Fn(&[f64]) -> Vec<f64>,
        JG: Fn(&[f64]) -> Vec<Vec<f64>>,
        H: Fn(&[f64]) -> Vec<f64>,
        JH: Fn(&[f64]) -> Vec<Vec<f64>>,
    {
        let (n_ineq, n_eq) = (
            g_ineq.as_ref().map_or(0, |g| g(x0).len()),
            h_eq.as_ref().map_or(0, |h| h(x0).len()),
        );
        let fun = |x: &[f64]| f(x);
        let gradient = |x: &[f64]| -> Array1<f64> {
            grad_f
                .as_ref()
                .map_or_else(|| Array1::zeros(0), |g| Array1::from(g(x)))
        };
        let equalities = Components::new(h_eq.as_ref(), jac_h.as_ref());
        let inequalities = Components::new(g_ineq.as_ref(), jac_g.as_ref());
        let equality_functions: Vec<_> = (0..n_eq).map(|i| equalities.component(i, 1.0)).collect();
        // The solver takes `c(x) >= 0`.
        let inequality_functions: Vec<_> = (0..n_ineq)
            .map(|i| inequalities.component(i, -1.0))
            .collect();
        let rows = equality_functions
            .iter()
            .map(|(fun, jac)| (fun, jac, true, jac_h.is_some()))
            .chain(
                inequality_functions
                    .iter()
                    .map(|(fun, jac)| (fun, jac, false, jac_g.is_some())),
            )
            .map(|(fun, jac, equality, given)| Row {
                fun: &**fun,
                jac: given.then_some(&**jac),
                equality,
            })
            .collect();
        let limit = |v: f64| v.is_finite().then_some(v);
        let all = |side: fn(&(f64, f64)) -> f64| match bounds {
            Some(bounds) => bounds.iter().map(|b| limit(side(b))).collect(),
            None => vec![None; x0.len()],
        };
        let mut nlp = Nlp::new(
            x0.len(),
            &fun,
            grad_f.is_some().then_some(&gradient as VectorFunction<'_>),
            None,
            rows,
            Bounds {
                lower: all(|b| b.0),
                upper: all(|b| b.1),
            },
            self.fd_eps,
        );
        let settings = SqpSettings {
            max_iter: self.max_iter,
            ftol: self.tol,
            gtol: self.tol,
            ctol: self.tol,
            globalization: Globalization::LineSearch,
            curvature: Curvature::Bfgs,
            radius: 1.0,
        };
        match minimize_nlp(&mut nlp, x0, &settings) {
            Ok(outcome) => SqpResult {
                x: outcome.at.x.to_vec(),
                f_val: outcome.at.f,
                constraint_violation: outcome.violation,
                n_iter: outcome.nit,
                converged: outcome.success,
                multipliers_eq: outcome.multipliers.iter().take(n_eq).map(|v| -v).collect(),
                multipliers_ineq: outcome.multipliers.iter().skip(n_eq).copied().collect(),
            },
            // There is no place for an error in the result.
            Err(_) => SqpResult {
                x: x0.to_vec(),
                f_val: f(x0),
                constraint_violation: f64::INFINITY,
                n_iter: 0,
                converged: false,
                multipliers_eq: vec![0.0; n_eq],
                multipliers_ineq: vec![0.0; n_ineq],
            },
        }
    }
}

type Scalar<'a> = Box<dyn Fn(&[f64]) -> f64 + 'a>;
type Gradient<'a> = Box<dyn Fn(&[f64]) -> Array1<f64> + 'a>;
type Last<T> = RefCell<Option<(Vec<f64>, T)>>;

/// The components of a vector-valued function, which is evaluated once for each point
struct Components<'a, G, J> {
    fun: Option<&'a G>,
    jac: Option<&'a J>,
    last_values: Last<Vec<f64>>,
    last_rows: Last<Vec<Vec<f64>>>,
}

impl<'a, G, J> Components<'a, G, J>
where
    G: Fn(&[f64]) -> Vec<f64>,
    J: Fn(&[f64]) -> Vec<Vec<f64>>,
{
    fn new(fun: Option<&'a G>, jac: Option<&'a J>) -> Self {
        Components {
            fun,
            jac,
            last_values: RefCell::new(None),
            last_rows: RefCell::new(None),
        }
    }

    /// The component `i` times `sign`, and its gradient
    fn component(&self, i: usize, sign: f64) -> (Scalar<'_>, Gradient<'_>) {
        let value = move |x: &[f64]| {
            sign * of_last(&self.last_values, self.fun, x, |v: &Vec<f64>| {
                v.get(i).copied().unwrap_or(f64::NAN)
            })
            .unwrap_or(f64::NAN)
        };
        let gradient = move |x: &[f64]| {
            of_last(&self.last_rows, self.jac, x, |rows: &Vec<Vec<f64>>| {
                rows.get(i)
                    .map(|row| row.iter().map(|v| sign * v).collect::<Array1<f64>>())
            })
            .flatten()
            .unwrap_or_else(|| Array1::zeros(0))
        };
        (Box::new(value), Box::new(gradient))
    }
}

fn of_last<T, R>(
    last: &Last<T>,
    fun: Option<&impl Fn(&[f64]) -> T>,
    x: &[f64],
    pick: impl Fn(&T) -> R,
) -> Option<R> {
    let fun = fun?;
    let mut last = last.borrow_mut();
    match &*last {
        Some((at, value)) if at == x => Some(pick(value)),
        _ => {
            let value = fun(x);
            let picked = pick(&value);
            *last = Some((x.to_vec(), value));
            Some(picked)
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// QP subproblem solver  (active-set, small dense problems)
// ─────────────────────────────────────────────────────────────────────────────

/// Solve the QP subproblem:
///
///   min  ½ dᵀ H d + gᵀ d
///   s.t. A_eq d + b_eq = 0
///        A_ineq d + b_ineq ≤ 0
///
/// Returns the step direction `d ∈ Rⁿ`.
///
/// Uses the dual active-set method of Goldfarb and Idnani. A matrix that is not positive definite
/// is shifted until it is, and constraints without a common point are violated as little as
/// possible.
pub fn solve_qp_subproblem(
    h: &[Vec<f64>],
    g: &[f64],
    a_eq: &[Vec<f64>],
    b_eq: &[f64],
    a_ineq: &[Vec<f64>],
    b_ineq: &[f64],
    n: usize,
) -> Vec<f64> {
    let row = |normal: &[f64], offset: f64, side: f64, equality: bool| LinearRow {
        normal: normal.iter().map(|v| side * v).collect(),
        offset: side * offset,
        equality,
        soft: true,
    };
    let rows: Vec<LinearRow> = a_eq
        .iter()
        .zip(b_eq)
        .map(|(a, &b)| row(a, b, 1.0, true))
        .chain(
            a_ineq
                .iter()
                .zip(b_ineq)
                .map(|(a, &b)| row(a, b, -1.0, false)),
        )
        .collect();
    let matrix = positive_definite(&Array2::from_shape_fn((n, n), |(i, j)| h[i][j]));
    let g = Array1::from(g.to_vec());
    let solution = solve_qp(&matrix, &g, &rows).or_else(|_| {
        // Constraints that contradict each other are violated as little as possible.
        let size = largest(&g) + matrix.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        solve_elastic(&matrix, &g, &rows, 1e6 * (1.0 + size))
    });
    solution.map_or_else(|_| vec![0.0; n], |solution| solution.d.to_vec())
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_sqp_unconstrained_quadratic() {
        // min x₀² + x₁²  →  x* = (0, 0)
        let solver = SqpSolver::new(100, 1e-6);
        let res = solver.minimize(
            |x: &[f64]| x[0].powi(2) + x[1].powi(2),
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            &[1.0, 1.0],
            None,
        );
        assert!(res.converged, "should converge");
        assert_abs_diff_eq!(res.x[0], 0.0, epsilon = 1e-4);
        assert_abs_diff_eq!(res.x[1], 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_sqp_equality_constrained() {
        // min x₀² + x₁²  s.t. x₀ + x₁ = 1
        // Optimal: x₀ = x₁ = 0.5, f* = 0.5
        let solver = SqpSolver::new(200, 1e-6);
        let res = solver.minimize(
            |x: &[f64]| x[0].powi(2) + x[1].powi(2),
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            Some(|x: &[f64]| vec![x[0] + x[1] - 1.0]),
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            &[0.0, 0.0],
            None,
        );
        assert!(
            res.constraint_violation < 1e-3,
            "constraint should be satisfied, cv = {}",
            res.constraint_violation
        );
        assert!(res.converged);
        assert!(
            (res.f_val - 0.5).abs() < 1e-6,
            "f* ≈ 0.5, got {}",
            res.f_val
        );
    }

    #[test]
    fn test_sqp_inequality_constrained() {
        // min (x₀-2)² + (x₁-2)²  s.t. x₀ + x₁ ≤ 3
        // Unconstrained min at (2,2) violates constraint, so opt at x₀=x₁=1.5
        let solver = SqpSolver::new(200, 1e-5);
        let res = solver.minimize(
            |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2),
            None::<fn(&[f64]) -> Vec<f64>>,
            Some(|x: &[f64]| vec![x[0] + x[1] - 3.0]),
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            &[0.5, 0.5],
            None,
        );
        assert!(
            res.constraint_violation < 1e-3,
            "constraint violated: cv={}",
            res.constraint_violation
        );
        assert!(res.converged);
        assert_abs_diff_eq!(res.f_val, 0.5, epsilon = 1e-5);
        assert_abs_diff_eq!(res.multipliers_ineq[0], 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_qp_subproblem_unconstrained() {
        // min ½ xᵀ I x + [1,0]ᵀ x  → x* = [-1, 0]
        let h = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let g = vec![1.0, 0.0];
        let d = solve_qp_subproblem(&h, &g, &[], &[], &[], &[], 2);
        assert_abs_diff_eq!(d[0], -1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(d[1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_sqp_result_fields() {
        let solver = SqpSolver::default();
        let res = solver.minimize(
            |x: &[f64]| x[0].powi(2),
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            None::<fn(&[f64]) -> Vec<f64>>,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            &[3.0],
            None,
        );
        assert!(res.n_iter >= 1);
        assert!(res.constraint_violation >= 0.0);
        assert!(res.multipliers_eq.is_empty());
        assert!(res.multipliers_ineq.is_empty());
    }
}
