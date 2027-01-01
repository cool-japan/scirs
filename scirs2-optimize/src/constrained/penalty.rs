//! Penalty Methods for Constrained Optimization
//!
//! Penalty methods transform constrained problems into a sequence of unconstrained
//! problems by adding a penalty term to the objective function that penalizes
//! constraint violations.
//!
//! Two major classes are implemented:
//!
//! ## External Penalty Method
//! Adds a penalty for constraint violations:
//! ```text
//! P(x, mu) = f(x) + mu * sum_i max(0, g_i(x))^2 + mu * sum_j h_j(x)^2
//! ```
//! The penalty parameter mu is increased until the constraints are satisfied.
//!
//! ## Interior Penalty (Barrier) Method
//! Adds a barrier function that prevents leaving the feasible region:
//! ```text
//! B(x, mu) = f(x) - mu * sum_i ln(-g_i(x))   (log barrier)
//! ```
//! The barrier parameter mu is decreased to zero.
//!
//! # References
//! - Fiacco, A.V. & McCormick, G.P. (1968). "Nonlinear Programming: Sequential
//!   Unconstrained Minimization Techniques." SIAM.
//! - Nocedal, J. & Wright, S.J. (2006). "Numerical Optimization." Chapter 17.

use super::augmented_lagrangian::{minimize_augmented_lagrangian, AugmentedLagrangianOptions};
use super::nlp::{Curvature, Function, Globalization, Program, SqpSettings};
use crate::error::{OptimizeError, OptimizeResult};
use crate::result::OptimizeResults;
use crate::unconstrained::descent::{
    minimize_by_descent, norm, Correction, Outcome, Problem, QuasiNewton, Stopping,
};
use scirs2_core::ndarray::{Array1, ArrayView1};
use std::cell::Cell;

/// Type of penalty method
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PenaltyKind {
    /// External penalty: quadratic penalty for violations
    External,
    /// Interior penalty (log-barrier): only works from strictly feasible start
    Interior,
    /// Exact L1 penalty: |max(0, g_i(x))| + |h_j(x)|
    ExactL1,
}

/// Options for the penalty method
#[derive(Debug, Clone)]
pub struct PenaltyOptions {
    /// Penalty method kind
    pub kind: PenaltyKind,
    /// Initial penalty parameter
    pub mu_init: f64,
    /// Maximum penalty parameter (external) / min barrier (interior)
    pub mu_max: f64,
    /// Penalty increase factor (external) or decrease factor (interior)
    pub mu_factor: f64,
    /// Maximum number of outer iterations
    pub max_outer_iter: usize,
    /// Tolerance for constraint violation
    pub constraint_tol: f64,
    /// Tolerance for optimality of subproblem
    pub optimality_tol: f64,
    /// Finite difference step for gradient
    pub eps: f64,
}

impl Default for PenaltyOptions {
    fn default() -> Self {
        PenaltyOptions {
            kind: PenaltyKind::External,
            mu_init: 1.0,
            mu_max: 1e10,
            mu_factor: 10.0,
            max_outer_iter: 100,
            constraint_tol: 1e-6,
            optimality_tol: 1e-8,
            eps: 1e-7,
        }
    }
}

/// Result from penalty method
#[derive(Debug, Clone)]
pub struct PenaltyResult {
    /// Optimal solution
    pub x: Array1<f64>,
    /// Optimal objective value
    pub fun: f64,
    /// Number of outer iterations
    pub nit: usize,
    /// Total number of function evaluations
    pub nfev: usize,
    /// Success flag
    pub success: bool,
    /// Status message
    pub message: String,
    /// Final penalty parameter
    pub mu: f64,
    /// Final constraint violation
    pub constraint_violation: f64,
}

impl From<PenaltyResult> for OptimizeResults<f64> {
    fn from(r: PenaltyResult) -> Self {
        OptimizeResults {
            x: r.x,
            fun: r.fun,
            jac: None,
            hess: None,
            constr: None,
            nit: r.nit,
            nfev: r.nfev,
            njev: 0,
            nhev: 0,
            maxcv: 0,
            message: r.message,
            success: r.success,
            status: if r.success { 0 } else { 1 },
        }
    }
}

/// Minimize `f(x) + Σ value(c_i(x))`, where `part` gives the value and its derivative
///
/// The gradient is put together from those of the functions. Differences of the sum would lose
/// them in the rounding errors of a large penalty.
fn minimize_penalized(
    f: Function<'_>,
    parts: &[(Function<'_>, &dyn Fn(f64) -> (f64, f64))],
    x0: &[f64],
    max_iter: usize,
    gtol: f64,
    eps: f64,
    nfev: &mut usize,
) -> OptimizeResult<Outcome> {
    let evaluations = Cell::new(0);
    let gradient_of = |fun: Function<'_>, x: &Array1<f64>| {
        let mut fun = |x: &ArrayView1<f64>| fun(&x.to_vec());
        let mut problem = Problem::new(&mut fun, None, None, None, eps);
        let gradient = problem.gradient(x, 0.0);
        evaluations.set(evaluations.get() + problem.nfev);
        gradient
    };
    let mut value = |x: &ArrayView1<f64>| {
        let x = x.to_vec();
        f(&x) + parts.iter().map(|(c, part)| part(c(&x)).0).sum::<f64>()
    };
    let gradient = |x: &ArrayView1<f64>| -> Array1<f64> {
        let x = x.to_owned();
        let at = x.to_vec();
        // The search stops with an error at values that are not finite.
        let undefined = |_| Array1::from_elem(x.len(), f64::NAN);
        let mut sum = gradient_of(f, &x).unwrap_or_else(undefined);
        for (c, part) in parts {
            let slope = part(c(&at)).1;
            if slope != 0.0 {
                sum.scaled_add(slope, &gradient_of(*c, &x).unwrap_or_else(undefined));
            }
        }
        sum
    };
    let mut problem = Problem::new(&mut value, Some(&gradient), None, None, 0.0);
    let stopping = Stopping {
        gtol,
        ftol: 1e-15,
        xtol: 1e-14,
        max_iter,
        max_fev: None,
    };
    let outcome = minimize_by_descent(
        &mut problem,
        Array1::from(x0.to_vec()),
        &stopping,
        None,
        None,
        &mut QuasiNewton::new(Correction::Bfgs),
    );
    *nfev += problem.nfev + evaluations.get();
    outcome
}

/// Penalty method solver
pub struct PenaltyMethod {
    pub options: PenaltyOptions,
}

impl PenaltyMethod {
    /// Create with default options
    pub fn new() -> Self {
        PenaltyMethod {
            options: PenaltyOptions::default(),
        }
    }

    /// Create with custom options
    pub fn with_options(options: PenaltyOptions) -> Self {
        PenaltyMethod { options }
    }

    /// Compute constraint violation at x
    fn compute_violation<E, G>(&self, x: &[f64], eq_cons: &[E], ineq_cons: &[G]) -> f64
    where
        E: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        let eq_viol: f64 = eq_cons.iter().map(|e| e(x).powi(2)).sum();
        let ineq_viol: f64 = ineq_cons.iter().map(|g| g(x).max(0.0).powi(2)).sum();
        (eq_viol + ineq_viol).sqrt()
    }

    /// Solve with equality and inequality constraints.
    ///
    /// # Arguments
    /// - `f`: Objective function taking a `&[f64]`
    /// - `eq_cons`: Equality constraint functions h_j(x) = 0 (slices)
    /// - `ineq_cons`: Inequality constraint functions g_i(x) <= 0 (slices)
    /// - `x0`: Initial point
    pub fn solve_slice<F, E, G>(
        &self,
        f: F,
        eq_cons: &[E],
        ineq_cons: &[G],
        x0: &[f64],
    ) -> OptimizeResult<PenaltyResult>
    where
        F: Fn(&[f64]) -> f64,
        E: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        match self.options.kind {
            PenaltyKind::External => self.solve_external_slice(f, eq_cons, ineq_cons, x0),
            PenaltyKind::Interior => self.solve_interior_slice(f, ineq_cons, x0),
            PenaltyKind::ExactL1 => self.solve_l1_slice(f, eq_cons, ineq_cons, x0),
        }
    }

    /// Solve with ArrayView1 interface (for compatibility)
    pub fn solve<F, E, G>(
        &self,
        f: F,
        eq_cons: &[E],
        ineq_cons: &[G],
        x0: &Array1<f64>,
    ) -> OptimizeResult<PenaltyResult>
    where
        F: Fn(&ArrayView1<f64>) -> f64,
        E: Fn(&ArrayView1<f64>) -> f64,
        G: Fn(&ArrayView1<f64>) -> f64,
    {
        // Wrap ArrayView1 closures to slice-based
        let f_slice = |x: &[f64]| {
            let arr = Array1::from_vec(x.to_vec());
            f(&arr.view())
        };
        let eq_slice: Vec<Box<dyn Fn(&[f64]) -> f64>> = eq_cons
            .iter()
            .map(|e| {
                Box::new(move |x: &[f64]| {
                    let arr = Array1::from_vec(x.to_vec());
                    e(&arr.view())
                }) as Box<dyn Fn(&[f64]) -> f64>
            })
            .collect();
        let ineq_slice: Vec<Box<dyn Fn(&[f64]) -> f64>> = ineq_cons
            .iter()
            .map(|g| {
                Box::new(move |x: &[f64]| {
                    let arr = Array1::from_vec(x.to_vec());
                    g(&arr.view())
                }) as Box<dyn Fn(&[f64]) -> f64>
            })
            .collect();

        let x0_slice: Vec<f64> = x0.iter().copied().collect();
        self.solve_slice(f_slice, &eq_slice, &ineq_slice, &x0_slice)
    }

    fn solve_external_slice<F, E, G>(
        &self,
        f: F,
        eq_cons: &[E],
        ineq_cons: &[G],
        x0: &[f64],
    ) -> OptimizeResult<PenaltyResult>
    where
        F: Fn(&[f64]) -> f64,
        E: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        let options = &self.options;
        let mut x = x0.to_vec();
        let mut mu = options.mu_init;
        let mut nfev = 0;
        let mut nit = 0;
        let (success, message) = loop {
            if nit >= options.max_outer_iter {
                break (false, "Maximum outer iterations reached".to_string());
            }
            nit += 1;
            let equality = |c: f64| (mu * c * c, 2.0 * mu * c);
            let inequality = |c: f64| (mu * c.max(0.0).powi(2), 2.0 * mu * c.max(0.0));
            let parts: Vec<(Function<'_>, &dyn Fn(f64) -> (f64, f64))> = eq_cons
                .iter()
                .map(|h| (h as Function<'_>, &equality as _))
                .chain(
                    ineq_cons
                        .iter()
                        .map(|g| (g as Function<'_>, &inequality as _)),
                )
                .collect();
            let outcome = minimize_penalized(
                &f,
                &parts,
                &x,
                1000,
                options.optimality_tol,
                options.eps,
                &mut nfev,
            )?;
            // Where the penalty is too small, there may be no minimum to start from.
            let moved = outcome.f.is_finite() && outcome.x.iter().all(|v| v.abs() < 1e10);
            if moved {
                x = outcome.x.to_vec();
            }
            let scale = 1.0 + mu;
            let minimal =
                outcome.success || norm(&outcome.g) <= 1e3 * options.optimality_tol * scale;
            if moved
                && minimal
                && self.compute_violation(&x, eq_cons, ineq_cons) <= options.constraint_tol
            {
                break (
                    true,
                    "Converged: constraint violation below tolerance".to_string(),
                );
            }
            if mu >= options.mu_max {
                break (
                    false,
                    "The constraints are violated even with the largest penalty".to_string(),
                );
            }
            mu = (mu * options.mu_factor).min(options.mu_max);
        };
        Ok(PenaltyResult {
            fun: f(&x),
            constraint_violation: self.compute_violation(&x, eq_cons, ineq_cons),
            x: Array1::from_vec(x),
            nit,
            nfev,
            success,
            message,
            mu,
        })
    }

    fn solve_interior_slice<F, G>(
        &self,
        f: F,
        ineq_cons: &[G],
        x0: &[f64],
    ) -> OptimizeResult<PenaltyResult>
    where
        F: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        // Verify strict feasibility at starting point
        for g in ineq_cons.iter() {
            if g(x0) >= 0.0 {
                return Err(OptimizeError::InvalidInput(
                    "Interior penalty requires strictly feasible starting point (g_i(x0) < 0)"
                        .to_string(),
                ));
            }
        }

        let options = &self.options;
        let mut x = x0.to_vec();
        let mut mu = options.mu_init;
        let mut nfev = 0;
        let mut nit = 0;
        // `μ` times the number of constraints bounds the distance to the minimum of a convex
        // problem.
        let last = 1e-3 * options.constraint_tol / ineq_cons.len().max(1) as f64;
        let (success, message) = loop {
            if nit >= options.max_outer_iter {
                break (false, "Maximum outer iterations reached".to_string());
            }
            nit += 1;
            let barrier = |c: f64| {
                if c < 0.0 {
                    (-mu * (-c).ln(), -mu / c)
                } else {
                    (f64::INFINITY, f64::INFINITY)
                }
            };
            let parts: Vec<(Function<'_>, &dyn Fn(f64) -> (f64, f64))> = ineq_cons
                .iter()
                .map(|g| (g as Function<'_>, &barrier as _))
                .collect();
            let gtol = options.optimality_tol.max(0.01 * mu);
            let outcome = minimize_penalized(&f, &parts, &x, 1000, gtol, options.eps, &mut nfev)?;
            let inside = ineq_cons
                .iter()
                .all(|g| g(outcome.x.as_slice().unwrap_or(x0)) < 0.0);
            if !inside || !outcome.f.is_finite() || outcome.x.iter().any(|v| v.abs() > 1e10) {
                break (false, "The barrier function has no minimum".to_string());
            }
            let residual = norm(&outcome.g);
            x = outcome.x.to_vec();
            if mu <= last {
                let minimal = outcome.success || residual <= 1e-5;
                break if minimal {
                    (true, "Interior penalty completed".to_string())
                } else {
                    (false, outcome.message)
                };
            }
            mu = (mu / options.mu_factor.max(1.1)).max(last);
        };
        Ok(PenaltyResult {
            fun: f(&x),
            x: Array1::from_vec(x),
            nit,
            nfev,
            success,
            message,
            mu,
            constraint_violation: 0.0,
        })
    }

    /// The minimum of `f + μ · violation`, whose kinks a descent method cannot pass
    ///
    /// Each iteration minimizes a quadratic model of `f` plus the violation of the linearized
    /// constraints (Fletcher, "Practical Methods of Optimization", 2nd ed., section 14.4). `μ` is
    /// raised above the multipliers, from where on the minimum is that of the problem itself.
    fn solve_l1_slice<F, E, G>(
        &self,
        f: F,
        eq_cons: &[E],
        ineq_cons: &[G],
        x0: &[f64],
    ) -> OptimizeResult<PenaltyResult>
    where
        F: Fn(&[f64]) -> f64,
        E: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        let options = &self.options;
        let solved = Program {
            fun: &f,
            grad: None,
            equalities: eq_cons.iter().map(|h| h as Function<'_>).collect(),
            inequalities: ineq_cons.iter().map(|g| g as Function<'_>).collect(),
            bounds: None,
            eps: options.eps,
        }
        .minimize(
            x0,
            &SqpSettings {
                max_iter: options.max_outer_iter.saturating_mul(10),
                ftol: options.optimality_tol,
                gtol: options.optimality_tol,
                ctol: options.constraint_tol,
                globalization: Globalization::TrustRegion,
                curvature: Curvature::Bfgs,
                radius: 1.0,
            },
        )?;
        let outcome = solved.outcome;
        Ok(PenaltyResult {
            x: outcome.at.x,
            fun: outcome.at.f,
            nit: outcome.nit,
            nfev: solved.nfev,
            success: outcome.success,
            message: outcome.message,
            mu: outcome.penalty,
            constraint_violation: outcome.violation,
        })
    }
}

impl Default for PenaltyMethod {
    fn default() -> Self {
        PenaltyMethod::new()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PenaltyMethodKind enum (Static / Dynamic / Adaptive / AugmentedLagrangian)
// ─────────────────────────────────────────────────────────────────────────────

/// Strategy for managing the penalty parameter sequence.
///
/// This enum governs *how* the penalty coefficient is updated across outer
/// iterations, distinct from [`PenaltyKind`] which controls the *form* of the
/// penalty term (quadratic / barrier / L1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenaltyMethodKind {
    /// Fixed penalty coefficient — never updated.
    /// Suitable when a good penalty value is known in advance.
    Static,

    /// Penalty is multiplied by a constant factor each outer iteration.
    /// Classic "increasing penalty" approach for exterior methods.
    Dynamic,

    /// Penalty is updated based on constraint violation progress.
    /// Increases faster when violations are not decreasing, avoids ill-
    /// conditioning by capping growth when convergence is progressing well.
    Adaptive,

    /// Augmented Lagrangian — maintains Lagrange multiplier estimates and
    /// updates them after each outer iteration via dual ascent.  The penalty
    /// parameter increases only when the multiplier update stalls.
    AugmentedLagrangian,
}

// ─────────────────────────────────────────────────────────────────────────────
// penalty_function — standalone evaluation helper
// ─────────────────────────────────────────────────────────────────────────────

/// Evaluate the penalised objective at point `x`.
///
/// For *exterior* (quadratic) penalties:
/// ```text
/// P(x, mu) = f(x)
///          + mu * Σ_i max(0, g_i(x))²     [inequality: g_i(x) <= 0]
///          + mu * Σ_j h_j(x)²              [equality:   h_j(x)  = 0]
/// ```
///
/// For *interior* (log-barrier) penalties:
/// ```text
/// B(x, mu) = f(x) - mu * Σ_i ln(-g_i(x))     [only for strictly feasible x]
/// ```
///
/// # Arguments
/// * `x`              - Current iterate (decision vector).
/// * `obj`            - Objective function `f: &[f64] -> f64`.
/// * `ineq_cons`      - Inequality constraints `g_i(x) <= 0`.
/// * `eq_cons`        - Equality constraints `h_j(x) = 0`.
/// * `penalty_coeff`  - Scalar penalty / barrier weight `μ`.
/// * `kind`           - Which form of penalty to apply.
///
/// # Returns
/// Penalised scalar value.  Returns `f64::INFINITY` if the log-barrier is
/// requested but `x` is infeasible (any `g_i(x) >= 0`).
pub fn penalty_function<F, G, H>(
    x: &[f64],
    obj: F,
    ineq_cons: &[G],
    eq_cons: &[H],
    penalty_coeff: f64,
    kind: PenaltyKind,
) -> f64
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> f64,
    H: Fn(&[f64]) -> f64,
{
    let f_val = obj(x);
    match kind {
        PenaltyKind::External => {
            let ineq_pen: f64 = ineq_cons
                .iter()
                .map(|g| penalty_coeff * g(x).max(0.0).powi(2))
                .sum();
            let eq_pen: f64 = eq_cons.iter().map(|h| penalty_coeff * h(x).powi(2)).sum();
            f_val + ineq_pen + eq_pen
        }
        PenaltyKind::Interior => {
            let barrier: f64 = ineq_cons
                .iter()
                .map(|g| {
                    let gv = g(x);
                    if gv < -1e-15 {
                        -penalty_coeff * gv.abs().ln()
                    } else {
                        f64::INFINITY
                    }
                })
                .sum();
            f_val + barrier
        }
        PenaltyKind::ExactL1 => {
            let ineq_pen: f64 = ineq_cons
                .iter()
                .map(|g| penalty_coeff * g(x).max(0.0))
                .sum();
            let eq_pen: f64 = eq_cons.iter().map(|h| penalty_coeff * h(x).abs()).sum();
            f_val + ineq_pen + eq_pen
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// AdaptivePenalty
// ─────────────────────────────────────────────────────────────────────────────

/// Adaptive penalty controller.
///
/// Tracks constraint violation history and dynamically adjusts the penalty
/// coefficient:
/// - If violation has not improved by `improvement_threshold` fraction compared
///   to the previous iteration → multiply penalty by `increase_factor`.
/// - If violation improved substantially and current penalty is high → allow
///   mild reduction to avoid ill-conditioning (optional, controlled by
///   `allow_decrease`).
///
/// This implements a simplified version of the adaptive penalty from:
/// Farmani & Wright (2003), "Self-adaptive fitness formulation for constrained
/// optimization", IEEE TEC 7(5):445-455.
#[derive(Debug, Clone)]
pub struct AdaptivePenalty {
    /// Current penalty coefficient.
    pub penalty_coeff: f64,
    /// Minimum allowed penalty (lower bound on growth).
    pub min_penalty: f64,
    /// Maximum allowed penalty (avoids numerical ill-conditioning).
    pub max_penalty: f64,
    /// Multiplicative increase factor applied when violations stall.
    pub increase_factor: f64,
    /// Multiplicative decrease factor applied when violations decrease rapidly.
    pub decrease_factor: f64,
    /// Relative improvement threshold below which penalty is increased.
    /// E.g., 0.1 means "less than 10% improvement triggers increase".
    pub improvement_threshold: f64,
    /// Whether to allow penalty *decreases* (can reduce ill-conditioning).
    pub allow_decrease: bool,
    /// Stored constraint violation from previous outer iteration.
    prev_violation: f64,
    /// Number of consecutive non-improving iterations.
    stall_count: usize,
    /// Stall patience: how many non-improving iters before increasing penalty.
    pub stall_patience: usize,
}

impl Default for AdaptivePenalty {
    fn default() -> Self {
        AdaptivePenalty {
            penalty_coeff: 1.0,
            min_penalty: 1e-3,
            max_penalty: 1e10,
            increase_factor: 10.0,
            decrease_factor: 0.5,
            improvement_threshold: 0.25,
            allow_decrease: false,
            prev_violation: f64::INFINITY,
            stall_count: 0,
            stall_patience: 1,
        }
    }
}

impl AdaptivePenalty {
    /// Create a new adaptive penalty controller with the given initial coefficient.
    pub fn new(initial_penalty: f64) -> Self {
        AdaptivePenalty {
            penalty_coeff: initial_penalty,
            ..Default::default()
        }
    }

    /// Create with full configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        initial_penalty: f64,
        min_penalty: f64,
        max_penalty: f64,
        increase_factor: f64,
        decrease_factor: f64,
        improvement_threshold: f64,
        allow_decrease: bool,
        stall_patience: usize,
    ) -> Self {
        AdaptivePenalty {
            penalty_coeff: initial_penalty,
            min_penalty,
            max_penalty,
            increase_factor,
            decrease_factor,
            improvement_threshold,
            allow_decrease,
            prev_violation: f64::INFINITY,
            stall_count: 0,
            stall_patience,
        }
    }

    /// Update the penalty coefficient based on `current_violation`.
    ///
    /// Should be called once per outer iteration after the sub-problem has been
    /// solved.  Returns the updated penalty coefficient.
    pub fn update(&mut self, current_violation: f64) -> f64 {
        if self.prev_violation.is_infinite() {
            // First call — just record and return current value
            self.prev_violation = current_violation;
            return self.penalty_coeff;
        }

        let relative_improvement = if self.prev_violation > 1e-15 {
            (self.prev_violation - current_violation) / self.prev_violation
        } else {
            // Already near zero — treat as converged
            1.0
        };

        if relative_improvement < self.improvement_threshold {
            // Not improving fast enough
            self.stall_count += 1;
            if self.stall_count >= self.stall_patience {
                self.penalty_coeff =
                    (self.penalty_coeff * self.increase_factor).min(self.max_penalty);
                self.stall_count = 0;
            }
        } else {
            // Good improvement
            self.stall_count = 0;
            if self.allow_decrease && relative_improvement > 0.5 {
                self.penalty_coeff =
                    (self.penalty_coeff * self.decrease_factor).max(self.min_penalty);
            }
        }

        self.prev_violation = current_violation;
        self.penalty_coeff
    }

    /// Reset internal state (violation history and stall counter).
    pub fn reset(&mut self) {
        self.prev_violation = f64::INFINITY;
        self.stall_count = 0;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// AugmentedLagrangianSolver
// ─────────────────────────────────────────────────────────────────────────────

/// Options for [`AugmentedLagrangianSolver`].
#[derive(Debug, Clone)]
pub struct AugLagOptions {
    /// Initial penalty parameter ρ.
    pub rho_init: f64,
    /// Maximum penalty parameter.
    pub rho_max: f64,
    /// Factor by which ρ is multiplied when the constraint violation does not
    /// decrease sufficiently.
    pub rho_factor: f64,
    /// Maximum number of outer (multiplier update) iterations.
    pub max_outer_iter: usize,
    /// Constraint violation tolerance (outer loop convergence criterion).
    pub constraint_tol: f64,
    /// Optimality tolerance passed to the inner unconstrained sub-solver.
    pub optimality_tol: f64,
    /// Finite-difference step for inner gradient computation (without effect: chosen by the solver)
    pub eps: f64,
    /// Required relative reduction in violation (without effect: the penalty grows unless the
    /// violation falls to a quarter)
    pub violation_reduction_threshold: f64,
}

impl Default for AugLagOptions {
    fn default() -> Self {
        AugLagOptions {
            rho_init: 1.0,
            rho_max: 1e10,
            rho_factor: 10.0,
            max_outer_iter: 100,
            constraint_tol: 1e-6,
            optimality_tol: 1e-8,
            eps: 1e-7,
            violation_reduction_threshold: 0.25,
        }
    }
}

/// Result from [`AugmentedLagrangianSolver`].
#[derive(Debug, Clone)]
pub struct AugLagResult {
    /// Optimal decision vector.
    pub x: Array1<f64>,
    /// Objective value at x.
    pub fun: f64,
    /// Number of outer iterations performed.
    pub nit: usize,
    /// Total function evaluations (inner + outer).
    pub nfev: usize,
    /// Success flag.
    pub success: bool,
    /// Status message.
    pub message: String,
    /// Final Lagrange multipliers for equality constraints.
    pub lambda_eq: Vec<f64>,
    /// Final Lagrange multipliers for inequality constraints.
    pub lambda_ineq: Vec<f64>,
    /// Final penalty parameter.
    pub rho: f64,
    /// Final constraint violation.
    pub constraint_violation: f64,
}

impl From<AugLagResult> for OptimizeResults<f64> {
    fn from(r: AugLagResult) -> Self {
        OptimizeResults {
            x: r.x,
            fun: r.fun,
            jac: None,
            hess: None,
            constr: None,
            nit: r.nit,
            nfev: r.nfev,
            njev: 0,
            nhev: 0,
            maxcv: 0,
            message: r.message,
            success: r.success,
            status: if r.success { 0 } else { 1 },
        }
    }
}

/// Augmented Lagrangian method solver (Method of Multipliers).
///
/// Solves problems of the form:
/// ```text
/// min   f(x)
/// s.t.  h_j(x) = 0      (equality)
///       g_i(x) <= 0     (inequality)
/// ```
///
/// The augmented Lagrangian for equality constraints is:
/// ```text
/// L_A(x, λ, ρ) = f(x) + Σ_j λ_j h_j(x) + (ρ/2) Σ_j h_j(x)²
/// ```
/// Inequality constraints are handled via the shifted/signed penalty
/// (Rockafellar's form):
/// ```text
/// L_A += Σ_i [ λ_i g_i(x) + (ρ/2) g_i(x)² ]   when  g_i(x) + λ_i/ρ > 0
///      + 0                                        otherwise
/// ```
///
/// Multipliers are updated each outer iteration:
/// ```text
/// λ_j ← λ_j + ρ h_j(x*)     (equality)
/// λ_i ← max(0, λ_i + ρ g_i(x*))   (inequality)
/// ```
///
/// # References
/// - Nocedal & Wright (2006), §17.4, "Augmented Lagrangian Methods".
/// - Bertsekas (1982), "Constrained Optimization and Lagrange Multiplier Methods".
#[derive(Debug, Clone)]
pub struct AugmentedLagrangianSolver {
    /// Solver configuration.
    pub options: AugLagOptions,
}

impl AugmentedLagrangianSolver {
    /// Create with default options.
    pub fn new() -> Self {
        AugmentedLagrangianSolver {
            options: AugLagOptions::default(),
        }
    }

    /// Create with custom options.
    pub fn with_options(options: AugLagOptions) -> Self {
        AugmentedLagrangianSolver { options }
    }

    /// Solve the augmented Lagrangian problem.
    ///
    /// # Arguments
    /// * `f`        - Objective function.
    /// * `eq_cons`  - Equality constraints `h_j(x) = 0`.
    /// * `ineq_cons`- Inequality constraints `g_i(x) <= 0`.
    /// * `x0`       - Initial iterate.
    pub fn solve<F, E, G>(
        &self,
        f: F,
        eq_cons: &[E],
        ineq_cons: &[G],
        x0: &[f64],
    ) -> OptimizeResult<AugLagResult>
    where
        F: Fn(&[f64]) -> f64,
        E: Fn(&[f64]) -> f64,
        G: Fn(&[f64]) -> f64,
    {
        fn values<C: Fn(&[f64]) -> f64>(
            constraints: &[C],
        ) -> Option<impl Fn(&ArrayView1<f64>) -> Array1<f64> + Clone + '_> {
            (!constraints.is_empty()).then_some(move |x: &ArrayView1<f64>| {
                let x = x.to_vec();
                constraints.iter().map(|c| c(&x)).collect()
            })
        }
        let options = &self.options;
        let result = minimize_augmented_lagrangian(
            |x: &ArrayView1<f64>| f(&x.to_vec()),
            Array1::from(x0.to_vec()),
            values(eq_cons),
            values(ineq_cons),
            Some(AugmentedLagrangianOptions {
                max_iter: options.max_outer_iter,
                constraint_tol: options.constraint_tol,
                optimality_tol: options.optimality_tol,
                initial_penalty: options.rho_init,
                penalty_update_factor: options.rho_factor,
                max_penalty: options.rho_max,
                ..AugmentedLagrangianOptions::default()
            }),
        )?;
        let multipliers = |l: Option<Array1<f64>>| l.map_or_else(Vec::new, |l| l.to_vec());
        Ok(AugLagResult {
            x: result.x,
            fun: result.fun,
            nit: result.nit,
            nfev: result.nfev,
            success: result.success,
            message: result.message,
            lambda_eq: multipliers(result.lambda_eq),
            lambda_ineq: multipliers(result.lambda_ineq),
            rho: result.penalty,
            constraint_violation: result.constraint_violation,
        })
    }
}

impl Default for AugmentedLagrangianSolver {
    fn default() -> Self {
        AugmentedLagrangianSolver::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_penalty_equality_constraint() {
        // min x^2 + y^2  s.t. x + y = 1
        // Solution: x = y = 0.5, f = 0.5
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let h = |x: &[f64]| x[0] + x[1] - 1.0;

        let opts = PenaltyOptions {
            kind: PenaltyKind::External,
            mu_init: 1.0,
            mu_factor: 10.0,
            mu_max: 1e8,
            max_outer_iter: 30,
            constraint_tol: 1e-4,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let result = solver
            .solve_slice(f, &[h], &[] as &[fn(&[f64]) -> f64], &[0.0, 0.0])
            .expect("solve failed");

        assert_abs_diff_eq!(result.x[0], 0.5, epsilon = 1e-2);
        assert_abs_diff_eq!(result.x[1], 0.5, epsilon = 1e-2);
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 1e-2);
    }

    #[test]
    fn test_penalty_inequality_constraint() {
        // min x^2 + y^2  s.t. x + y >= 1  (g: 1 - x - y <= 0)
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let g = |x: &[f64]| 1.0 - x[0] - x[1]; // <= 0 means x+y >= 1

        let opts = PenaltyOptions {
            kind: PenaltyKind::External,
            mu_init: 1.0,
            mu_factor: 10.0,
            mu_max: 1e8,
            max_outer_iter: 40,
            constraint_tol: 1e-3,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let result = solver
            .solve_slice(f, &[] as &[fn(&[f64]) -> f64], &[g], &[2.0, 2.0])
            .expect("solve failed");

        // Solution: (0.5, 0.5)
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 1e-2);
    }

    #[test]
    fn test_penalty_no_constraints() {
        // min (x-3)^2 + (y-4)^2 unconstrained
        let f = |x: &[f64]| (x[0] - 3.0).powi(2) + (x[1] - 4.0).powi(2);
        let solver = PenaltyMethod::new();
        let result = solver
            .solve_slice(
                f,
                &[] as &[fn(&[f64]) -> f64],
                &[] as &[fn(&[f64]) -> f64],
                &[0.0, 0.0],
            )
            .expect("solve failed");

        assert_abs_diff_eq!(result.fun, 0.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[0], 3.0, epsilon = 1e-2);
        assert_abs_diff_eq!(result.x[1], 4.0, epsilon = 1e-2);
    }

    #[test]
    fn test_penalty_l1_equality() {
        let f = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2);
        let h = |x: &[f64]| x[0] + x[1] - 3.0;

        let opts = PenaltyOptions {
            kind: PenaltyKind::ExactL1,
            mu_init: 10.0,
            max_outer_iter: 50,
            constraint_tol: 1e-3,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let result = solver
            .solve_slice(f, &[h], &[] as &[fn(&[f64]) -> f64], &[0.0, 0.0])
            .expect("solve failed");

        // Solution: (1, 2) satisfies x+y=3
        assert_abs_diff_eq!(result.fun, 0.0, epsilon = 1e-2);
    }

    #[test]
    fn test_penalty_interior_barrier() {
        // min (x-0.5)^2  s.t. x < 1 (g: x - 0.999 <= 0)
        // Start strictly inside: x0 = 0.3
        let f = |x: &[f64]| (x[0] - 0.5).powi(2);
        let g = |x: &[f64]| x[0] - 0.999;
        let opts = PenaltyOptions {
            kind: PenaltyKind::Interior,
            mu_init: 0.1,
            mu_factor: 5.0,
            max_outer_iter: 20,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let result = solver
            .solve_slice(f, &[] as &[fn(&[f64]) -> f64], &[g], &[0.3])
            .expect("solve failed");

        assert_abs_diff_eq!(result.x[0], 0.5, epsilon = 0.1);
    }

    #[test]
    fn test_penalty_mixed_constraints() {
        // min x^2 + y^2 + z^2  s.t. x+y+z=3, z<=1
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2) + x[2].powi(2);
        let h = |x: &[f64]| x[0] + x[1] + x[2] - 3.0;
        let g = |x: &[f64]| x[2] - 1.0;

        let opts = PenaltyOptions {
            kind: PenaltyKind::External,
            mu_init: 1.0,
            mu_factor: 5.0,
            mu_max: 1e7,
            max_outer_iter: 50,
            constraint_tol: 1e-3,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let result = solver
            .solve_slice(f, &[h], &[g], &[0.0, 0.0, 0.0])
            .expect("solve failed");

        // With z<=1 and x+y+z=3: optimal at z=1, x=y=1 -> f=3
        assert!(result.fun <= 4.0, "fun={}", result.fun);
    }

    #[test]
    fn test_penalty_arrayview1_interface() {
        use scirs2_core::ndarray::{array, ArrayView1};
        let f = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let h = |x: &ArrayView1<f64>| x[0] + x[1] - 1.0;

        let opts = PenaltyOptions {
            kind: PenaltyKind::External,
            max_outer_iter: 20,
            constraint_tol: 1e-3,
            ..Default::default()
        };
        let solver = PenaltyMethod::with_options(opts);
        let x0 = array![0.0, 0.0];
        let result = solver
            .solve(f, &[h], &[] as &[fn(&ArrayView1<f64>) -> f64], &x0)
            .expect("solve failed");

        // Solution: (0.5, 0.5)
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 5e-2);
    }

    // ── penalty_function free function ───────────────────────────────────────

    #[test]
    fn test_penalty_function_external_feasible() {
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let g = |x: &[f64]| x[0] + x[1] - 1.0; // g <= 0 means x+y <= 1; at (0,0) g = -1 <= 0

        // At feasible point (0,0): g(x) = -1 < 0, no violation
        let val = penalty_function(
            &[0.0, 0.0],
            f,
            &[g],
            &[] as &[fn(&[f64]) -> f64],
            10.0,
            PenaltyKind::External,
        );
        // No penalty applied: val = f(0,0) = 0
        assert_abs_diff_eq!(val, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_penalty_function_external_violated() {
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let g = |x: &[f64]| x[0] + x[1] - 1.0; // at (1,1): g = 1 > 0, violated

        let mu = 5.0;
        let val = penalty_function(
            &[1.0, 1.0],
            f,
            &[g],
            &[] as &[fn(&[f64]) -> f64],
            mu,
            PenaltyKind::External,
        );
        // f = 2, penalty = mu * max(0, 1)^2 = 5
        assert_abs_diff_eq!(val, 2.0 + mu * 1.0_f64.powi(2), epsilon = 1e-12);
    }

    #[test]
    fn test_penalty_function_equality() {
        let f = |_x: &[f64]| 0.0;
        let h = |x: &[f64]| x[0] - 1.0; // h = 0 at x=1; at x=2 h=1

        let mu = 3.0;
        let val = penalty_function(
            &[2.0],
            f,
            &[] as &[fn(&[f64]) -> f64],
            &[h],
            mu,
            PenaltyKind::External,
        );
        // penalty = mu * h^2 = 3 * 1 = 3
        assert_abs_diff_eq!(val, 3.0, epsilon = 1e-12);
    }

    // ── AdaptivePenalty ──────────────────────────────────────────────────────

    #[test]
    fn test_adaptive_penalty_increases_on_stall() {
        let mut ap = AdaptivePenalty::new(1.0);
        ap.increase_factor = 5.0;
        ap.improvement_threshold = 0.1;
        ap.stall_patience = 1;

        // First call: records violation, returns current penalty
        let p0 = ap.update(1.0);
        assert_abs_diff_eq!(p0, 1.0, epsilon = 1e-12);

        // Second call: violation is 0.95 (only 5% improvement < threshold 10%)
        // => stall_count=1 >= patience=1 => penalty should increase
        let p1 = ap.update(0.95);
        assert!(p1 > 1.0, "Penalty should have increased; got {p1}");
    }

    #[test]
    fn test_adaptive_penalty_no_increase_on_good_progress() {
        let mut ap = AdaptivePenalty::new(1.0);
        ap.improvement_threshold = 0.1;
        ap.stall_patience = 1;

        ap.update(1.0); // seed prev_violation
        let p1 = ap.update(0.5); // 50% improvement, well above 10% threshold
                                 // Penalty should NOT increase (allow_decrease=false by default)
        assert_abs_diff_eq!(p1, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_adaptive_penalty_capped_at_max() {
        let mut ap = AdaptivePenalty::with_config(1e9, 1e-3, 1e10, 1000.0, 0.5, 0.1, false, 1);
        ap.update(1.0);
        let p = ap.update(1.0); // no improvement → multiply by 1000 → capped at 1e10
        assert!(p <= 1e10, "Penalty exceeded max; got {p}");
    }

    // ── AugmentedLagrangianSolver ────────────────────────────────────────────

    #[test]
    fn test_aug_lag_equality_constraint() {
        // min x^2 + y^2  s.t. x + y = 1
        // Solution: x = y = 0.5, f = 0.5
        let f = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let h = |x: &[f64]| x[0] + x[1] - 1.0;

        let opts = AugLagOptions {
            rho_init: 1.0,
            rho_factor: 5.0,
            max_outer_iter: 50,
            constraint_tol: 1e-4,
            ..Default::default()
        };
        let solver = AugmentedLagrangianSolver::with_options(opts);
        let result = solver
            .solve(f, &[h], &[] as &[fn(&[f64]) -> f64], &[0.0, 0.0])
            .expect("AugLag solve failed");

        assert!(
            result.success || result.constraint_violation < 1e-2,
            "cv={}",
            result.constraint_violation
        );
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 0.05);
    }

    #[test]
    fn test_aug_lag_inequality_constraint() {
        // min x^2  s.t. x >= 1  =>  g(x) = 1 - x <= 0
        // Solution: x = 1
        let f = |x: &[f64]| x[0].powi(2);
        let g = |x: &[f64]| 1.0 - x[0]; // <= 0 means x >= 1

        let opts = AugLagOptions {
            rho_init: 1.0,
            rho_factor: 10.0,
            max_outer_iter: 60,
            constraint_tol: 1e-3,
            ..Default::default()
        };
        let solver = AugmentedLagrangianSolver::with_options(opts);
        let result = solver
            .solve(f, &[] as &[fn(&[f64]) -> f64], &[g], &[0.5])
            .expect("AugLag solve failed");

        // x should be near 1.0
        assert!(
            result.x[0] >= 0.9 && result.x[0] <= 1.2,
            "Expected x~1.0, got x={}",
            result.x[0]
        );
    }

    #[test]
    fn test_aug_lag_no_constraints() {
        // Unconstrained: min (x-2)^2 + (y-3)^2
        let f = |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2);
        let solver = AugmentedLagrangianSolver::new();
        let result = solver
            .solve(
                f,
                &[] as &[fn(&[f64]) -> f64],
                &[] as &[fn(&[f64]) -> f64],
                &[0.0, 0.0],
            )
            .expect("AugLag solve failed");

        assert_abs_diff_eq!(result.x[0], 2.0, epsilon = 1e-2);
        assert_abs_diff_eq!(result.x[1], 3.0, epsilon = 1e-2);
        assert_abs_diff_eq!(result.fun, 0.0, epsilon = 1e-3);
    }

    #[test]
    fn test_penalty_method_kind_variants() {
        // Just verify the enum can be constructed and compared
        assert_eq!(PenaltyMethodKind::Static, PenaltyMethodKind::Static);
        assert_ne!(PenaltyMethodKind::Dynamic, PenaltyMethodKind::Adaptive);
        assert_ne!(
            PenaltyMethodKind::AugmentedLagrangian,
            PenaltyMethodKind::Static
        );
    }
}
