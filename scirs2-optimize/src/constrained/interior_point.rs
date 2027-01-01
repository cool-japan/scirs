//! Interior point methods for constrained optimization
//!
//! This module implements primal-dual interior point methods for solving
//! constrained optimization problems with equality and inequality constraints.

use super::nlp::{box_of, rows_of, Row};
use super::Constraint;
use crate::error::OptimizeError;
use crate::unconstrained::OptimizeResult;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use std::cell::RefCell;
use std::rc::Rc;

/// Type alias for equality constraint function.
///
/// Carries an explicit lifetime so that callers may pass closures that borrow
/// from the (non-`'static`) `Constraint` slice; the boxed constraint callables
/// (issue #126) cannot be copied out, so they are evaluated by reference.
type EqualityConstraintFn<'a> = dyn FnMut(&ArrayView1<f64>) -> Array1<f64> + 'a;

/// Type alias for equality constraint jacobian function
type EqualityJacobianFn<'a> = dyn FnMut(&ArrayView1<f64>) -> Array2<f64> + 'a;

/// Type alias for inequality constraint function
type InequalityConstraintFn<'a> = dyn FnMut(&ArrayView1<f64>) -> Array1<f64> + 'a;

/// Type alias for inequality constraint jacobian function
type InequalityJacobianFn<'a> = dyn FnMut(&ArrayView1<f64>) -> Array2<f64> + 'a;

/// Type alias for Newton direction result to reduce type complexity
type NewtonDirectionResult = (Array1<f64>, Array1<f64>, Array1<f64>, Array1<f64>);

/// Relative step of central differences, near the third root of the precision
const DIFFERENCE_STEP: f64 = 6e-6;

/// Interior point method options
#[derive(Debug, Clone)]
pub struct InteriorPointOptions {
    /// Maximum number of iterations
    pub max_iter: usize,
    /// Tolerance for optimality conditions
    pub tol: f64,
    /// Initial barrier parameter
    pub initial_barrier: f64,
    /// Barrier reduction factor
    pub barrier_reduction: f64,
    /// Minimum barrier parameter
    pub min_barrier: f64,
    /// Maximum number of line search iterations
    pub max_ls_iter: usize,
    /// Line search backtracking factor
    pub alpha: f64,
    /// Line search shrinkage factor
    pub beta: f64,
    /// Tolerance for feasibility
    pub feas_tol: f64,
    /// Choose the barrier parameter by Mehrotra's predictor step
    pub use_mehrotra: bool,
    /// Regularization parameter for KKT system
    pub regularization: f64,
}

impl Default for InteriorPointOptions {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-8,
            initial_barrier: 1.0,
            barrier_reduction: 0.1,
            min_barrier: 1e-10,
            max_ls_iter: 50,
            alpha: 0.3,
            beta: 0.5,
            feas_tol: 1e-8,
            use_mehrotra: true,
            regularization: 1e-8,
        }
    }
}

/// Result from interior point optimization
#[derive(Debug, Clone)]
pub struct InteriorPointResult {
    /// Optimal solution
    pub x: Array1<f64>,
    /// Optimal objective value
    pub fun: f64,
    /// Lagrange multipliers for equality constraints
    pub lambda_eq: Option<Array1<f64>>,
    /// Lagrange multipliers for inequality constraints
    pub lambda_ineq: Option<Array1<f64>>,
    /// Number of iterations
    pub nit: usize,
    /// Number of function evaluations
    pub nfev: usize,
    /// Success flag
    pub success: bool,
    /// Status message
    pub message: String,
    /// Final barrier parameter
    pub barrier: f64,
    /// Final optimality measure
    pub optimality: f64,
}

/// The values and derivatives at a point
struct Evaluation {
    f: f64,
    g: Array1<f64>,
    c_eq: Option<Array1<f64>>,
    c_ineq: Option<Array1<f64>>,
    j_eq: Option<Array2<f64>>,
    j_ineq: Option<Array2<f64>>,
}

/// Interior point solver for constrained optimization
pub struct InteriorPointSolver<'a> {
    /// Number of variables
    n: usize,
    /// Number of equality constraints
    m_eq: usize,
    /// Number of inequality constraints
    m_ineq: usize,
    /// Options
    options: &'a InteriorPointOptions,
    /// Function evaluation counter
    nfev: usize,
    /// BFGS approximation of the Hessian of the Lagrangian, shared by every
    /// KKT-system build (Newton, affine-scaling predictor, and corrector).
    /// Initialized to the identity and refined via [`Self::update_hessian_bfgs`]
    /// once per outer iteration, replacing what used to be a permanent
    /// identity ("could use BFGS" TODO).
    hessian_approx: Array2<f64>,
    /// Penalty weight `nu` for the l1-exact-penalty line-search merit
    /// function (see [`Self::line_search`] / [`Self::merit_value`]).
    /// Monotonically nondecreasing across outer iterations (raised only when
    /// needed so the current step is a guaranteed descent direction of the
    /// merit function, per the standard exact-penalty safeguard: Nocedal &
    /// Wright, *Numerical Optimization*, 2nd ed., eq. 18.36), to avoid
    /// cycling.
    merit_penalty: f64,
}

impl<'a> InteriorPointSolver<'a> {
    /// Create new interior point solver
    pub fn new(n: usize, m_eq: usize, m_ineq: usize, options: &'a InteriorPointOptions) -> Self {
        Self {
            n,
            m_eq,
            m_ineq,
            options,
            nfev: 0,
            hessian_approx: Array2::eye(n),
            merit_penalty: 1.0,
        }
    }

    /// Gradient of the Lagrangian `L(x, λ) = f(x) + λ_eq · c_eq(x) + λ_ineq ·
    /// c_ineq(x)` with respect to `x`, given the objective gradient and
    /// whatever constraint Jacobians/multipliers are active.
    fn lagrangian_gradient(
        &self,
        g: &Array1<f64>,
        j_eq: &Option<Array2<f64>>,
        lambda_eq: &Array1<f64>,
        j_ineq: &Option<Array2<f64>>,
        lambda_ineq: &Array1<f64>,
    ) -> Array1<f64> {
        let mut lag_grad = g.clone();

        if let (Some(j_eq), true) = (j_eq, self.m_eq > 0) {
            lag_grad = &lag_grad + &j_eq.t().dot(lambda_eq);
        }

        if let (Some(j_ineq), true) = (j_ineq, self.m_ineq > 0) {
            lag_grad = &lag_grad + &j_ineq.t().dot(lambda_ineq);
        }

        lag_grad
    }

    /// Update the shared BFGS Hessian-of-the-Lagrangian approximation given
    /// the most recent primal step `s = x_{k+1} - x_k` and the corresponding
    /// change in the Lagrangian gradient `y = ∇_x L(x_{k+1}) - ∇_x L(x_k)`.
    ///
    /// Uses Powell's damped BFGS update (Nocedal & Wright, *Numerical
    /// Optimization*, 2nd ed., Procedure 18.2), which keeps the
    /// approximation symmetric positive definite even when the raw curvature
    /// condition `s^T y > 0` fails -- routine for a Lagrangian Hessian (unlike
    /// an objective Hessian for a convex problem, its sign is not guaranteed).
    fn update_hessian_bfgs(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        let n = self.n;
        if n == 0 {
            return;
        }

        let hs = self.hessian_approx.dot(s);
        let shs = s.dot(&hs);
        if !(shs > 0.0) || !shs.is_finite() {
            // Degenerate curvature in the current approximation: skip this
            // update rather than risk dividing by (near-)zero.
            return;
        }

        let sty = s.dot(y);
        let theta = if sty >= 0.2 * shs {
            1.0
        } else {
            (0.8 * shs) / (shs - sty)
        }
        .clamp(0.0, 1.0);

        let y_damped = if theta >= 1.0 {
            y.clone()
        } else {
            theta * y + (1.0 - theta) * &hs
        };

        let sty_damped = s.dot(&y_damped);
        if sty_damped.abs() < 1e-12 || !sty_damped.is_finite() {
            return;
        }

        for i in 0..n {
            for j in 0..n {
                let updated = self.hessian_approx[[i, j]] - hs[i] * hs[j] / shs
                    + y_damped[i] * y_damped[j] / sty_damped;
                self.hessian_approx[[i, j]] = updated;
            }
        }
    }

    /// Writes the shared BFGS Hessian approximation (plus regularization on
    /// the diagonal) into the leading `n x n` block of a KKT matrix.
    fn write_hessian_block(&self, kkt_matrix: &mut Array2<f64>, reg: f64) {
        for i in 0..self.n {
            for j in 0..self.n {
                kkt_matrix[[i, j]] = self.hessian_approx[[i, j]];
            }
            kkt_matrix[[i, i]] += reg;
        }
    }

    /// Solve the constrained optimization problem
    #[allow(clippy::many_single_char_names)]
    pub fn solve<F, G>(
        &mut self,
        fun: &mut F,
        grad: &mut G,
        mut eq_con: Option<&mut EqualityConstraintFn<'_>>,
        mut eq_jac: Option<&mut EqualityJacobianFn<'_>>,
        mut ineq_con: Option<&mut InequalityConstraintFn<'_>>,
        mut ineq_jac: Option<&mut InequalityJacobianFn<'_>>,
        x0: &Array1<f64>,
    ) -> Result<InteriorPointResult, OptimizeError>
    where
        F: FnMut(&ArrayView1<f64>) -> f64,
        G: FnMut(&ArrayView1<f64>) -> Array1<f64> + ?Sized,
    {
        let mut x = x0.clone();
        let mut barrier = self.options.initial_barrier;
        // Below this, the remaining gap is within the tolerances.
        let last_barrier = (0.1 * self.options.tol.min(self.options.feas_tol)
            / self.m_ineq.max(1) as f64)
            .max(self.options.min_barrier);
        let mut at = self.evaluate(
            fun,
            grad,
            &mut eq_con,
            &mut eq_jac,
            &mut ineq_con,
            &mut ineq_jac,
            &x,
        );
        if !at.f.is_finite() {
            return Err(OptimizeError::ComputationError(
                "Initial function value is not finite".to_string(),
            ));
        }
        let mut s: Array1<f64> = match &at.c_ineq {
            Some(c) => c.mapv(|c| (-c).max(1e-2)),
            None => Array1::ones(self.m_ineq),
        };
        let mut lambda_eq = Array1::zeros(self.m_eq);
        let mut lambda_ineq = s.mapv(|s| barrier / s);

        let mut iter = 0;
        let mut fresh = true;
        let mut small_steps = 0;
        let mut acceptable = 0;
        let (success, message, optimality) = loop {
            let (optimality, feasibility) = self.compute_convergence_measures(
                &at.g,
                &at.c_eq,
                &at.c_ineq,
                &at.j_eq,
                &at.j_ineq,
                &lambda_eq,
                &lambda_ineq,
                &s,
            );
            let scale = 1.0 + at.g.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let within = |factor: f64| {
                optimality <= factor * self.options.tol * scale
                    && feasibility <= factor * self.options.feas_tol * scale
            };
            if within(1.0) {
                break (
                    true,
                    "Optimization terminated successfully.".to_string(),
                    optimality,
                );
            }
            // Rounding errors can keep the residuals just above the tolerances.
            acceptable = if within(1e2) { acceptable + 1 } else { 0 };
            if acceptable >= 15 {
                break (
                    true,
                    "Optimization terminated at an accuracy of 100 tolerances.".to_string(),
                    optimality,
                );
            }
            if iter >= self.options.max_iter {
                break (false, "Maximum iterations reached.".to_string(), optimality);
            }
            iter += 1;

            // Solve the barrier problem roughly before the barrier is lowered.
            let error = self.barrier_error(&at, &s, &lambda_ineq, barrier, optimality);
            if error <= 10.0 * barrier * scale && barrier > last_barrier {
                let next = if self.options.use_mehrotra && self.m_ineq > 0 {
                    self.compute_mehrotra_barrier(&at, &s, &lambda_eq, &lambda_ineq)?
                        .min(0.2 * barrier)
                } else {
                    self.update_barrier_parameter(barrier, &s, &lambda_ineq, error / scale)
                        .min(0.9 * barrier)
                };
                barrier = next.max(last_barrier);
            }

            let (dx, ds, dlambda_eq, dlambda_ineq) = self.compute_newton_direction(
                &at.g,
                &at.c_eq,
                &at.c_ineq,
                &at.j_eq,
                &at.j_ineq,
                &s,
                &lambda_eq,
                &lambda_ineq,
                barrier,
            )?;

            // The multipliers have a step length of their own.
            let step_size = self.line_search(
                fun,
                eq_con.as_deref_mut(),
                ineq_con.as_deref_mut(),
                &x,
                &s,
                &lambda_ineq,
                &dx,
                &ds,
                &Array1::zeros(self.m_ineq),
                &at.g,
                &at.c_eq,
                &at.c_ineq,
                barrier,
            )?;
            let length = step_size * dx.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let size = 1.0 + x.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            small_steps = if length <= 1e-13 * size {
                small_steps + 1
            } else {
                0
            };
            if small_steps > 2 && barrier <= last_barrier {
                break (
                    within(1e3),
                    format!("The steps became too small; the optimality is {optimality:.3e}"),
                    optimality,
                );
            }

            let dual_step = self.compute_max_step_dual(&lambda_ineq, &dlambda_ineq);
            let x_new = &x + step_size * &dx;
            s = &s + step_size * &ds;
            lambda_ineq = &lambda_ineq + dual_step * &dlambda_ineq;
            lambda_eq = &lambda_eq + step_size * &dlambda_eq;

            let next = self.evaluate(
                fun,
                grad,
                &mut eq_con,
                &mut eq_jac,
                &mut ineq_con,
                &mut ineq_jac,
                &x_new,
            );
            if !next.f.is_finite() || next.g.iter().any(|v| !v.is_finite()) {
                break (
                    false,
                    "The function is not finite at the new point".to_string(),
                    optimality,
                );
            }
            if let Some(c) = &next.c_ineq {
                for i in 0..self.m_ineq {
                    // More room than the slack says can only help the barrier function.
                    s[i] = s[i].max(-c[i]);
                    // Multipliers far from the central path make the system useless.
                    let central = barrier / s[i];
                    lambda_ineq[i] = lambda_ineq[i].clamp(1e-10 * central, 1e10 * central);
                }
            }

            // Both gradients with the same multipliers, or their difference would contain the
            // change of the multipliers.
            let y =
                self.lagrangian_gradient(
                    &next.g,
                    &next.j_eq,
                    &lambda_eq,
                    &next.j_ineq,
                    &lambda_ineq,
                ) - self.lagrangian_gradient(&at.g, &at.j_eq, &lambda_eq, &at.j_ineq, &lambda_ineq);
            let step = &x_new - &x;
            if step_size < 1e-8 && !fresh {
                self.hessian_approx = Array2::eye(self.n);
                fresh = true;
            } else {
                let (sy, yy) = (step.dot(&y), y.dot(&y));
                if fresh && sy > 1e-8 * (step.dot(&step) * yy).sqrt() {
                    self.hessian_approx = Array2::eye(self.n) * (yy / sy);
                }
                self.update_hessian_bfgs(&step, &y);
                fresh = false;
            }
            x = x_new;
            at = next;
        };

        Ok(InteriorPointResult {
            x,
            fun: at.f,
            lambda_eq: (self.m_eq > 0).then_some(lambda_eq),
            lambda_ineq: (self.m_ineq > 0).then_some(lambda_ineq),
            nit: iter,
            nfev: self.nfev,
            success,
            message,
            barrier,
            optimality,
        })
    }

    /// Evaluate all functions and their derivatives
    #[allow(clippy::too_many_arguments)]
    fn evaluate<F, G>(
        &mut self,
        fun: &mut F,
        grad: &mut G,
        eq_con: &mut Option<&mut EqualityConstraintFn<'_>>,
        eq_jac: &mut Option<&mut EqualityJacobianFn<'_>>,
        ineq_con: &mut Option<&mut InequalityConstraintFn<'_>>,
        ineq_jac: &mut Option<&mut InequalityJacobianFn<'_>>,
        x: &Array1<f64>,
    ) -> Evaluation
    where
        F: FnMut(&ArrayView1<f64>) -> f64,
        G: FnMut(&ArrayView1<f64>) -> Array1<f64> + ?Sized,
    {
        let x = x.view();
        self.nfev += 2;
        let (mut c_eq, mut j_eq, mut c_ineq, mut j_ineq) = (None, None, None, None);
        if let (true, Some(con), Some(jac)) = (self.m_eq > 0, eq_con, eq_jac) {
            (c_eq, j_eq) = (Some(con(&x)), Some(jac(&x)));
            self.nfev += 2;
        }
        if let (true, Some(con), Some(jac)) = (self.m_ineq > 0, ineq_con, ineq_jac) {
            (c_ineq, j_ineq) = (Some(con(&x)), Some(jac(&x)));
            self.nfev += 2;
        }
        Evaluation {
            f: fun(&x),
            g: grad(&x),
            c_eq,
            c_ineq,
            j_eq,
            j_ineq,
        }
    }

    /// Error of the optimality conditions of the barrier problem
    fn barrier_error(
        &self,
        at: &Evaluation,
        s: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
        barrier: f64,
        optimality: f64,
    ) -> f64 {
        let slack = at.c_ineq.as_ref().map(|c| c + s);
        let gap = s
            .iter()
            .zip(lambda_ineq)
            .fold(0.0, |m: f64, (s, l)| m.max((s * l - barrier).abs()));
        optimality
            .max(Self::l1_infeasibility(&at.c_eq, &slack))
            .max(gap)
    }

    /// Compute convergence measures
    fn compute_convergence_measures(
        &self,
        g: &Array1<f64>,
        c_eq: &Option<Array1<f64>>,
        c_ineq: &Option<Array1<f64>>,
        j_eq: &Option<Array2<f64>>,
        j_ineq: &Option<Array2<f64>>,
        lambda_eq: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
        s: &Array1<f64>,
    ) -> (f64, f64) {
        let lag_grad = self.lagrangian_gradient(g, j_eq, lambda_eq, j_ineq, lambda_ineq);
        let optimality = lag_grad.mapv(|x| x.abs()).sum();

        // Feasibility
        let mut feasibility = 0.0;

        if let Some(c_eq) = c_eq {
            feasibility += c_eq.mapv(|x| x.abs()).sum();
        }

        if let (Some(c_ineq), true) = (c_ineq, self.m_ineq > 0) {
            feasibility += (c_ineq + s).mapv(|x| x.abs()).sum();
        }

        // Complementarity: the true (mu -> 0) KKT condition is s_i * lambda_i
        // = 0, not s_i * lambda_i = barrier. Comparing against the *current*
        // barrier is only meaningful as an inner-loop "have we converged
        // this barrier subproblem" check; it is unsound as the overall
        // termination criterion, and actively wrong whenever the search
        // direction doesn't track the outer `barrier` value at all (as with
        // Mehrotra's predictor-corrector, which adapts its own centering
        // parameter internally every iteration and ignores the `barrier`
        // argument entirely -- see `compute_mehrotra_direction`). Comparing
        // against the stale outer `barrier` previously meant the solver
        // could converge to the exact constrained optimum yet still report
        // "maximum iterations reached" forever, because the barrier
        // reduction schedule had frozen (its own trigger condition depends
        // on `optimality`, which the unbounded growth of `lambda_ineq` at a
        // tightly-active constraint could keep permanently large).
        if self.m_ineq > 0 {
            let complementarity = s
                .iter()
                .zip(lambda_ineq.iter())
                .map(|(&si, &li)| (si * li).abs())
                .sum::<f64>();
            feasibility += complementarity;
        }

        (optimality, feasibility)
    }

    /// Adaptive barrier-parameter (`mu`) update.
    ///
    /// Replaces the previous unconditional fixed-factor shrink (`if
    /// optimality < 10*barrier { barrier *= barrier_reduction }`, applied
    /// every time it triggered regardless of how far the iterate actually
    /// was from complementarity) with the standard Fiacco-McCormick /
    /// Mehrotra-style rule `mu <- sigma * (s^T lambda_ineq) / m_ineq`: the
    /// *average complementarity gap* at the current iterate, scaled by a
    /// centering parameter `sigma in (0,1)`.
    ///
    /// `sigma` itself is adapted from how well-centered the current iterate
    /// is, via the minimum-to-mean complementarity ratio `min_i(s_i*lambda_i)
    /// / mean_i(s_i*lambda_i)` -- the same idea Mehrotra's predictor-corrector
    /// uses to set its own centering parameter (`(mu_aff/mu)^3` in
    /// `compute_mehrotra_direction`): a well-centered iterate (ratio near 1,
    /// every pair close to the mean) can afford an aggressive (small) sigma,
    /// while a poorly centered one (ratio near 0, some pair already collapsed
    /// toward the boundary) is throttled toward `sigma -> 1` (mu left almost
    /// unchanged) so the *next* iteration re-centers instead of racing mu
    /// down while some complementarity pair is still badly out of balance.
    ///
    /// Safeguards (standard for this class of scheme; Nocedal & Wright,
    /// *Numerical Optimization*, 2nd ed., §19.3; Wright, *Primal-Dual
    /// Interior-Point Methods*, §5.4): `mu` never increases and never drops
    /// below `options.min_barrier`; a degenerate complementarity gap (zero,
    /// negative from floating-point noise, or non-finite) falls back to the
    /// previous fixed-factor shrink rather than propagating NaN/garbage into
    /// `mu`. As before, `mu` is only touched at all once the outer iterate's
    /// optimality residual is already within an order of magnitude of it --
    /// shrinking `mu` while the Newton step itself is still far from
    /// converged just makes the *next* KKT system pathologically
    /// ill-conditioned for no benefit.
    fn update_barrier_parameter(
        &self,
        barrier: f64,
        s: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
        optimality: f64,
    ) -> f64 {
        if !(optimality < 10.0 * barrier) {
            return barrier;
        }

        if self.m_ineq == 0 {
            // No slacks/complementarity to track (equality-only or fully
            // unconstrained problem): fall back to the previous fixed-factor
            // shrink, gated the same way, purely so `barrier` still moves
            // toward `min_barrier` at a bounded rate for reporting purposes.
            return (barrier * self.options.barrier_reduction).max(self.options.min_barrier);
        }

        let m = self.m_ineq as f64;
        let products: Vec<f64> = s
            .iter()
            .zip(lambda_ineq.iter())
            .map(|(&si, &li)| si * li)
            .collect();
        let gap_mean = products.iter().sum::<f64>() / m;

        if !(gap_mean > 0.0) || !gap_mean.is_finite() {
            return (barrier * self.options.barrier_reduction).max(self.options.min_barrier);
        }

        let min_gap = products.iter().copied().fold(f64::INFINITY, f64::min);
        let centering_ratio = (min_gap / gap_mean).clamp(0.0, 1.0);

        // Mehrotra-style adaptive centering exponent (cubic damping, as in
        // the classical `sigma = (mu_aff/mu)^3` heuristic): centered ->
        // sigma near 0 (aggressive shrink); uncentered -> sigma near 1 (mu
        // barely moves). Clamped away from the extremes so a single
        // iteration can neither collapse mu numerically nor stall it
        // completely.
        let sigma = (1.0 - centering_ratio).powi(3).clamp(1e-3, 0.9);

        let mu_candidate = sigma * gap_mean;

        mu_candidate.clamp(self.options.min_barrier, barrier)
    }

    /// Compute Newton direction for the KKT system
    fn compute_newton_direction(
        &self,
        g: &Array1<f64>,
        c_eq: &Option<Array1<f64>>,
        c_ineq: &Option<Array1<f64>>,
        j_eq: &Option<Array2<f64>>,
        j_ineq: &Option<Array2<f64>>,
        s: &Array1<f64>,
        lambda_eq: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
        barrier: f64,
    ) -> Result<NewtonDirectionResult, OptimizeError> {
        // Build KKT system
        let n_total = self.n + self.m_eq + 2 * self.m_ineq;
        let mut kkt_matrix = Array2::zeros((n_total, n_total));
        let mut rhs = Array1::zeros(n_total);

        // Add regularization to ensure positive definiteness
        let reg = self.options.regularization.max(1e-8);

        // Hessian of the Lagrangian: the shared BFGS approximation refined
        // across outer iterations (see `update_hessian_bfgs`), regularized
        // on the diagonal for conditioning.
        self.write_hessian_block(&mut kkt_matrix, reg);

        // Stationarity residual: -∇_x L(x, λ) = -(g + J_eq^T λ_eq + J_ineq^T
        // λ_ineq), NOT just -g. A previous version of this function used
        // `-g` alone, silently dropping the existing multipliers'
        // contribution to the Newton residual (correct only in the
        // degenerate case λ = 0); since λ moves away from its initial value
        // within the very first iteration, this made every subsequent
        // Newton step solve a subtly wrong linear system and converge to a
        // spurious fixed point instead of the true KKT point.
        let lag_grad = self.lagrangian_gradient(g, j_eq, lambda_eq, j_ineq, lambda_ineq);
        for i in 0..self.n {
            rhs[i] = -lag_grad[i];
        }

        // Column/row layout for the remaining blocks must match how the
        // solution vector is sliced below: [dx (n) | ds (m_ineq) | dλ_eq
        // (m_eq) | dλ_ineq (m_ineq)]. `ds` occupies `[n, n+m_ineq)`
        // (referenced directly as `self.n + i` below), so the dλ_eq/dλ_ineq
        // row_offset must start *after* that block, not right after `dx` --
        // starting it at `self.n` (as a previous version of this function
        // did) made `ds`'s columns silently alias with `dλ_eq`'s (or, when
        // `m_eq == 0`, with `dλ_ineq`'s), corrupting the KKT system for any
        // problem with inequality constraints.
        let mut row_offset = self.n + self.m_ineq;

        // Equality constraints
        if let (Some(j_eq), Some(c_eq), true) = (j_eq, c_eq, self.m_eq > 0) {
            // J_eq^T in upper right
            for i in 0..self.m_eq {
                for j in 0..self.n {
                    kkt_matrix[[j, row_offset + i]] = j_eq[[i, j]];
                    kkt_matrix[[row_offset + i, j]] = j_eq[[i, j]];
                }
            }

            // RHS for equality constraints
            for i in 0..self.m_eq {
                rhs[row_offset + i] = -c_eq[i];
            }

            row_offset += self.m_eq;
        }

        // Inequality constraints
        if let (Some(j_ineq), Some(c_ineq), true) = (j_ineq, c_ineq, self.m_ineq > 0) {
            // J_ineq^T in upper right (stationarity <-> dλ_ineq coupling)
            for i in 0..self.m_ineq {
                for j in 0..self.n {
                    kkt_matrix[[j, row_offset + i]] = j_ineq[[i, j]];
                    kkt_matrix[[row_offset + i, j]] = j_ineq[[i, j]];
                }
            }

            // RHS for inequality constraints (unscaled: c_ineq(x) + s = 0)
            for i in 0..self.m_ineq {
                rhs[row_offset + i] = -(c_ineq[i] + s[i]);
            }

            // Complementarity conditions (row-scaled by 1/s_i for numerical
            // stability: dividing `λ_i·ds_i + s_i·dλ_ineq_i = μ - s_iλ_i`
            // through by s_i gives diagonal coefficient λ_i/s_i on ds_i and
            // exactly 1 on dλ_ineq_i). The ds<->dλ_ineq coupling is
            // symmetric identity in both this (scaled) complementarity row
            // and the (unscaled) "+ds" term of the inequality-feasibility
            // row above -- NOT s_i/λ_i, which would conflate the two rows'
            // independent scalings.
            for i in 0..self.m_ineq {
                // Avoid division by very small slack variables
                let s_i = s[i].max(1e-10);
                let lambda_i = lambda_ineq[i].max(0.0);

                kkt_matrix[[self.n + i, self.n + i]] = lambda_i / s_i + reg;
                kkt_matrix[[self.n + i, row_offset + i]] = 1.0;
                kkt_matrix[[row_offset + i, self.n + i]] = 1.0;
                rhs[self.n + i] = barrier / s_i - lambda_i;
            }
        }

        // Solve KKT system
        let solution = solve(&kkt_matrix, &rhs)?;

        // Extract components
        let dx = solution
            .slice(scirs2_core::ndarray::s![0..self.n])
            .to_owned();
        let ds = if self.m_ineq > 0 {
            solution
                .slice(scirs2_core::ndarray::s![self.n..self.n + self.m_ineq])
                .to_owned()
        } else {
            Array1::zeros(0)
        };

        let mut offset = self.n + self.m_ineq;
        let dlambda_eq = if self.m_eq > 0 {
            solution
                .slice(scirs2_core::ndarray::s![offset..offset + self.m_eq])
                .to_owned()
        } else {
            Array1::zeros(0)
        };

        offset += self.m_eq;
        let dlambda_ineq = if self.m_ineq > 0 {
            solution
                .slice(scirs2_core::ndarray::s![offset..offset + self.m_ineq])
                .to_owned()
        } else {
            Array1::zeros(0)
        };

        Ok((dx, ds, dlambda_eq, dlambda_ineq))
    }

    /// The next barrier parameter by Mehrotra's rule
    ///
    /// The step for the barrier parameter zero tells how far the complementarity gap can be
    /// closed at once: `μ ← (μ_aff / μ)³ μ` (Mehrotra, SIAM J. Optim. 2, 1992). His second-order
    /// correction is left out. It belongs to linear programs, whose constraints have no
    /// curvature, and the corrected step need not decrease the penalty function.
    fn compute_mehrotra_barrier(
        &self,
        at: &Evaluation,
        s: &Array1<f64>,
        lambda_eq: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
    ) -> Result<f64, OptimizeError> {
        let (_, ds, _, dlambda) = self.compute_newton_direction(
            &at.g,
            &at.c_eq,
            &at.c_ineq,
            &at.j_eq,
            &at.j_ineq,
            s,
            lambda_eq,
            lambda_ineq,
            0.0,
        )?;
        let primal = self.compute_max_step_primal(s, &ds);
        let dual = self.compute_max_step_dual(lambda_ineq, &dlambda);
        let gap = s.dot(lambda_ineq);
        let predicted = (s + &(ds * primal)).dot(&(lambda_ineq + &(dlambda * dual)));
        let mu = gap / self.m_ineq as f64;
        let sigma = (predicted / gap).powi(3).clamp(0.0, 1.0);
        Ok(if sigma.is_finite() { sigma * mu } else { mu })
    }

    /// Compute maximum step length for primal variables
    fn compute_max_step_primal(&self, s: &Array1<f64>, ds: &Array1<f64>) -> f64 {
        if self.m_ineq == 0 {
            return 1.0;
        }

        let tau = 0.995; // Fraction to boundary parameter
        let mut alpha = 1.0;

        for i in 0..self.m_ineq {
            if ds[i] < 0.0 {
                alpha = f64::min(alpha, -tau * s[i] / ds[i]);
            }
        }

        alpha.max(0.0).min(1.0)
    }

    /// Compute maximum step length for dual variables
    fn compute_max_step_dual(&self, lambda_ineq: &Array1<f64>, dlambda_ineq: &Array1<f64>) -> f64 {
        if self.m_ineq == 0 {
            return 1.0;
        }

        let tau = 0.995; // Fraction to boundary parameter
        let mut alpha = 1.0;

        for i in 0..self.m_ineq {
            if dlambda_ineq[i] < 0.0 {
                alpha = f64::min(alpha, -tau * lambda_ineq[i] / dlambda_ineq[i]);
            }
        }

        alpha.max(0.0).min(1.0)
    }

    /// L1 norm of the constraint violation at a point: `||c_eq||_1 +
    /// ||c_ineq + s||_1`. Shared by [`Self::merit_value`] and the
    /// penalty-parameter safeguard in [`Self::line_search`].
    fn l1_infeasibility(c_eq: &Option<Array1<f64>>, c_ineq_plus_s: &Option<Array1<f64>>) -> f64 {
        let mut infeas = 0.0;
        if let Some(c_eq) = c_eq {
            infeas += c_eq.iter().map(|v| v.abs()).sum::<f64>();
        }
        if let Some(c) = c_ineq_plus_s {
            infeas += c.iter().map(|v| v.abs()).sum::<f64>();
        }
        infeas
    }

    /// The interior-point line-search merit function `phi_mu,nu(x, s) = f(x)
    /// - mu * sum_i ln(s_i) + nu * (||c_eq(x)||_1 + ||c_ineq(x) + s||_1)`:
    /// the standard l1-exact-penalty merit function for primal-dual
    /// interior-point line searches (Nocedal & Wright, *Numerical
    /// Optimization*, 2nd ed., §19.6), blending the log-barrier subproblem
    /// objective with an exact l1 penalty on constraint violation.
    fn merit_value(
        &self,
        f: f64,
        s: &Array1<f64>,
        barrier: f64,
        c_eq: &Option<Array1<f64>>,
        c_ineq_plus_s: &Option<Array1<f64>>,
        nu: f64,
    ) -> f64 {
        let mut phi = f;

        if self.m_ineq > 0 {
            phi -= barrier * s.iter().map(|&si| si.max(1e-300).ln()).sum::<f64>();
        }

        phi + nu * Self::l1_infeasibility(c_eq, c_ineq_plus_s)
    }

    /// Line search combining the fraction-to-boundary rule with Armijo
    /// backtracking on an l1-exact-penalty merit function.
    ///
    /// `alpha` is first capped, as before, so that `s + alpha*ds` and
    /// `lambda_ineq + alpha*dlambda_ineq` stay strictly positive (the
    /// fraction-to-boundary rule). Within that cap, `alpha` is chosen by
    /// Armijo backtracking on the merit function `phi_mu,nu(x, s)`
    /// ([`Self::merit_value`]) rather than on the raw objective alone.
    ///
    /// Previously this method accepted any step satisfying `f_new <= f0 +
    /// alpha_param * alpha * dx.dot(dx)`. Since `dx.dot(dx) >= 0` always, that
    /// right-hand side is *greater* than `f0`, so the check accepted any step
    /// whose objective merely didn't increase by more than an arbitrary
    /// positive slack -- not a real sufficient-decrease test at all -- and
    /// entirely regardless of constraint feasibility (the objective was the
    /// only thing ever evaluated at the trial point). A step that drove the
    /// objective down while catastrophically violating the constraints was
    /// therefore always accepted outright, at the largest fraction-to-
    /// boundary step available. The merit-function check rejects such steps:
    /// growing the l1 constraint-violation term is enough to fail the Armijo
    /// condition on `phi`, forcing backtracking instead (see
    /// `test_line_search_rejects_catastrophic_constraint_violation`).
    ///
    /// The penalty weight `nu` (`self.merit_penalty`) is the standard
    /// exact-penalty safeguard (Nocedal & Wright eq. 18.36): raised, when
    /// necessary, so that the supplied `(dx, ds)` -- which, as a genuine
    /// Newton/Mehrotra step from this module's KKT solves, (approximately)
    /// satisfies the linearized feasibility equations `J_eq dx = -c_eq` and
    /// `J_ineq dx + ds = -(c_ineq + s)` -- is guaranteed to be a descent
    /// direction of `phi`. `nu` is kept monotonically nondecreasing across
    /// calls (i.e. across outer iterations) to avoid cycling.
    #[allow(clippy::too_many_arguments)]
    fn line_search<F>(
        &mut self,
        fun: &mut F,
        mut eq_con: Option<&mut EqualityConstraintFn<'_>>,
        mut ineq_con: Option<&mut InequalityConstraintFn<'_>>,
        x: &Array1<f64>,
        s: &Array1<f64>,
        lambda_ineq: &Array1<f64>,
        dx: &Array1<f64>,
        ds: &Array1<f64>,
        dlambda_ineq: &Array1<f64>,
        g: &Array1<f64>,
        c_eq: &Option<Array1<f64>>,
        c_ineq: &Option<Array1<f64>>,
        barrier: f64,
    ) -> Result<f64, OptimizeError>
    where
        F: FnMut(&ArrayView1<f64>) -> f64,
    {
        // Fraction to boundary rule
        let tau = 0.995;
        let mut alpha_primal = 1.0;
        let mut alpha_dual = 1.0;

        // Maximum step to maintain positivity of slack variables
        if self.m_ineq > 0 {
            for i in 0..self.m_ineq {
                if ds[i] < 0.0 {
                    alpha_primal = f64::min(alpha_primal, -tau * s[i] / ds[i]);
                }
                if dlambda_ineq[i] < 0.0 {
                    alpha_dual = f64::min(alpha_dual, -tau * lambda_ineq[i] / dlambda_ineq[i]);
                }
            }
        }

        let alpha_max = f64::min(alpha_primal, alpha_dual).clamp(0.0, 1.0);

        // Merit function value and its directional derivative at the current
        // point, along (dx, ds).
        let f0 = fun(&x.view());
        self.nfev += 1;

        let c_ineq_plus_s0 = c_ineq.as_ref().map(|c| c + s);
        let infeas0 = Self::l1_infeasibility(c_eq, &c_ineq_plus_s0);

        // D(f - mu*sum(ln s); (dx,ds)) = g.dot(dx) - mu*sum(ds_i/s_i).
        let barrier_dir_deriv = g.dot(dx)
            - if self.m_ineq > 0 {
                barrier
                    * s.iter()
                        .zip(ds.iter())
                        .map(|(&si, &dsi)| dsi / si.max(1e-300))
                        .sum::<f64>()
            } else {
                0.0
            };

        // Exact-penalty safeguard (Nocedal & Wright eq. 18.36): raise `nu`
        // just enough that `(dx, ds)` is a descent direction of `phi`, given
        // that the l1 term's directional derivative is `-infeas0` whenever
        // the linearized feasibility equations are (approximately) satisfied
        // -- true for the Newton/Mehrotra steps this method is called with.
        let margin = 0.1;
        if infeas0 > 1e-12 {
            let nu_required = (barrier_dir_deriv / ((1.0 - margin) * infeas0)).max(0.0);
            if self.merit_penalty < nu_required {
                self.merit_penalty = nu_required + 1.0;
            }
        }
        let nu = self.merit_penalty;

        // Defensive fallback: a legitimate descent direction always makes
        // this negative (see above), but guard against surprises (e.g.
        // severe regularization-induced KKT-solve error) forcing a spurious
        // non-negative value back into an overly permissive Armijo
        // threshold -- exactly the failure mode this rewrite fixes.
        let dir_deriv = {
            let d = barrier_dir_deriv - nu * infeas0;
            if d.is_finite() && d < 0.0 {
                d
            } else {
                -1e-10 * (1.0 + f0.abs())
            }
        };

        let phi0 = self.merit_value(f0, s, barrier, c_eq, &c_ineq_plus_s0, nu);

        // Only re-evaluate a constraint at trial points if it was actually
        // supplied *and* treated as active this iteration (i.e. `c_eq`/
        // `c_ineq` at the current point is `Some`, matching how the KKT
        // system that produced `dx`/`ds` was built).
        let eval_eq = c_eq.is_some();
        let eval_ineq = c_ineq.is_some();

        let mut alpha = alpha_max;

        for _ in 0..self.options.max_ls_iter {
            let x_new = x + alpha * dx;
            let f_new = fun(&x_new.view());
            self.nfev += 1;

            let s_new = if self.m_ineq > 0 {
                s + alpha * ds
            } else {
                s.clone()
            };

            let c_eq_new: Option<Array1<f64>> = if eval_eq {
                if let Some(f) = eq_con.as_mut() {
                    self.nfev += 1;
                    Some(f(&x_new.view()))
                } else {
                    None
                }
            } else {
                None
            };

            let c_ineq_new: Option<Array1<f64>> = if eval_ineq {
                if let Some(f) = ineq_con.as_mut() {
                    self.nfev += 1;
                    Some(f(&x_new.view()))
                } else {
                    None
                }
            } else {
                None
            };
            let c_ineq_plus_s_new = c_ineq_new.map(|c| c + &s_new);

            let phi_new =
                self.merit_value(f_new, &s_new, barrier, &c_eq_new, &c_ineq_plus_s_new, nu);

            if phi_new <= phi0 + self.options.alpha * alpha * dir_deriv {
                return Ok(alpha);
            }

            alpha *= self.options.beta;
        }

        Ok(alpha)
    }
}

/// Solve linear system using LU decomposition from scirs2-linalg
#[allow(dead_code)]
fn solve(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, OptimizeError> {
    use scirs2_linalg::solve;

    solve(&a.view(), &b.view(), None)
        .map_err(|e| OptimizeError::ComputationError(format!("Linear system solve failed: {}", e)))
}

/// Minimize a function subject to constraints using interior point method
///
/// Both the equality and inequality constraint callbacks (and their
/// Jacobians) are wired all the way through to the solver: previously this
/// convenience wrapper used `eq_con`/`ineq_con` only to *count* constraints
/// (to size the KKT system) but then unconditionally passed `None` for every
/// constraint callback into [`InteriorPointSolver::solve`], so any supplied
/// constraint was silently never enforced. When a constraint is supplied
/// without its own Jacobian, a finite-difference approximation of
/// that specific constraint is used instead of dropping it.
///
/// If `grad_fn` is `None`, the gradient is estimated via finite
/// differences (as before); when supplied, the analytical gradient is used
/// directly instead of unconditionally re-deriving it via finite
/// differences.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn minimize_interior_point<F, G, H, J>(
    fun: F,
    grad_fn: Option<G>,
    x0: Array1<f64>,
    eq_con: Option<H>,
    eq_jac: Option<J>,
    ineq_con: Option<H>,
    ineq_jac: Option<J>,
    options: Option<InteriorPointOptions>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64 + Clone,
    G: FnMut(&ArrayView1<f64>) -> Array1<f64>,
    H: FnMut(&ArrayView1<f64>) -> Array1<f64>,
    J: FnMut(&ArrayView1<f64>) -> Array2<f64>,
{
    let options = options.unwrap_or_default();
    let n = x0.len();

    // Each constraint callback may return any number of constraint rows (it
    // is `Array1`-valued, not scalar); determine the real dimensionality by
    // evaluating it once at `x0` instead of assuming exactly one row
    // whenever a callback is present. Getting this wrong silently
    // undersizes `s`/`lambda_ineq`/the KKT system versus what `j_ineq`
    // actually is, which previously went undetected only because the
    // constraint callbacks were never even passed to the solver (see below).
    let mut eq_con = eq_con;
    let mut ineq_con = ineq_con;
    let m_eq = match eq_con.as_mut() {
        Some(f) => f(&x0.view()).len(),
        None => 0,
    };
    let m_ineq = match ineq_con.as_mut() {
        Some(f) => f(&x0.view()).len(),
        None => 0,
    };

    // Create solver
    let mut solver = InteriorPointSolver::new(n, m_eq, m_ineq, &options);

    // Prepare function and gradient: use the caller's analytical gradient
    // when supplied, falling back to finite differences otherwise.
    let mut fun_mut = fun.clone();
    let eps = DIFFERENCE_STEP;
    let mut fd_fun = fun.clone();
    let mut grad_owned: Box<dyn FnMut(&ArrayView1<f64>) -> Array1<f64>> = match grad_fn {
        Some(g) => Box::new(g),
        None => Box::new(move |x: &ArrayView1<f64>| finite_diff_gradient(&mut fd_fun, x, eps)),
    };

    // Each constraint callback is shared behind `Rc<RefCell<_>>` so it can be
    // evaluated both for its own value and, when no analytical Jacobian is
    // supplied, again at perturbed points for a finite-difference Jacobian --
    // without requiring `H: Clone`.
    let eq_con_shared = eq_con.map(|f| Rc::new(RefCell::new(f)));
    let ineq_con_shared = ineq_con.map(|f| Rc::new(RefCell::new(f)));

    let mut eq_con_owned: Option<Box<dyn FnMut(&ArrayView1<f64>) -> Array1<f64>>> =
        eq_con_shared.as_ref().map(|shared| {
            let shared = Rc::clone(shared);
            Box::new(move |x: &ArrayView1<f64>| shared.borrow_mut()(x))
                as Box<dyn FnMut(&ArrayView1<f64>) -> Array1<f64>>
        });
    let mut eq_jac_owned: Option<Box<dyn FnMut(&ArrayView1<f64>) -> Array2<f64>>> =
        match (eq_jac, eq_con_shared.as_ref()) {
            (Some(j), _) => Some(Box::new(j)),
            (None, Some(shared)) => {
                let shared = Rc::clone(shared);
                Some(Box::new(move |x: &ArrayView1<f64>| {
                    let mut con = |xv: &ArrayView1<f64>| shared.borrow_mut()(xv);
                    finite_diff_jacobian_fn(&mut con, x, eps)
                }))
            }
            (None, None) => None,
        };

    let mut ineq_con_owned: Option<Box<dyn FnMut(&ArrayView1<f64>) -> Array1<f64>>> =
        ineq_con_shared.as_ref().map(|shared| {
            let shared = Rc::clone(shared);
            Box::new(move |x: &ArrayView1<f64>| shared.borrow_mut()(x))
                as Box<dyn FnMut(&ArrayView1<f64>) -> Array1<f64>>
        });
    let mut ineq_jac_owned: Option<Box<dyn FnMut(&ArrayView1<f64>) -> Array2<f64>>> =
        match (ineq_jac, ineq_con_shared.as_ref()) {
            (Some(j), _) => Some(Box::new(j)),
            (None, Some(shared)) => {
                let shared = Rc::clone(shared);
                Some(Box::new(move |x: &ArrayView1<f64>| {
                    let mut con = |xv: &ArrayView1<f64>| shared.borrow_mut()(xv);
                    finite_diff_jacobian_fn(&mut con, x, eps)
                }))
            }
            (None, None) => None,
        };

    let result: InteriorPointResult = solver.solve(
        &mut fun_mut,
        &mut *grad_owned,
        eq_con_owned.as_deref_mut(),
        eq_jac_owned.as_deref_mut(),
        ineq_con_owned.as_deref_mut(),
        ineq_jac_owned.as_deref_mut(),
        &x0,
    )?;

    Ok(OptimizeResult {
        x: result.x,
        fun: result.fun,
        nit: result.nit,
        func_evals: result.nfev,
        nfev: result.nfev,
        success: result.success,
        message: result.message,
        jacobian: None,
        hessian: None,
    })
}

/// Compute gradient using finite differences
#[allow(dead_code)]
pub(crate) fn finite_diff_gradient<F>(fun: &mut F, x: &ArrayView1<f64>, eps: f64) -> Array1<f64>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
{
    let n = x.len();
    let mut grad = Array1::zeros(n);
    let mut x_pert = x.to_owned();

    for i in 0..n {
        let h = eps * (1.0 + x[i].abs());
        x_pert[i] = x[i] + h;
        let f_plus = fun(&x_pert.view());
        x_pert[i] = x[i] - h;
        grad[i] = (f_plus - fun(&x_pert.view())) / (2.0 * h);
        x_pert[i] = x[i];
    }

    grad
}

/// Compute the Jacobian of a single vector-valued constraint function via
/// central differences (one column per input dimension).
#[allow(dead_code)]
fn finite_diff_jacobian_fn<C>(con: &mut C, x: &ArrayView1<f64>, eps: f64) -> Array2<f64>
where
    C: FnMut(&ArrayView1<f64>) -> Array1<f64>,
{
    let n = x.len();
    let m = con(x).len();
    let mut jac = Array2::zeros((m, n));
    let mut x_pert = x.to_owned();

    for j in 0..n {
        let h = eps * (1.0 + x[j].abs());
        x_pert[j] = x[j] + h;
        let f_plus = con(&x_pert.view());
        x_pert[j] = x[j] - h;
        let f_minus = con(&x_pert.view());
        for i in 0..m {
            jac[[i, j]] = (f_plus[i] - f_minus[i]) / (2.0 * h);
        }
        x_pert[j] = x[j];
    }

    jac
}

/// Minimize a function subject to constraints using interior point method
/// with constraint conversion from general format
///
/// The inequalities of the [`Constraint`]s are `fun(x) >= 0`, other than in
/// [`minimize_interior_point`], which takes `ineq_con(x) <= 0`.
#[allow(dead_code)]
pub fn minimize_interior_point_constrained<F>(
    func: F,
    x0: Array1<f64>,
    constraints: &[Constraint],
    options: Option<InteriorPointOptions>,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: Fn(&[f64]) -> f64 + Clone,
{
    let options = options.unwrap_or_default();
    let n = x0.len();
    let bounds = box_of(constraints, n)?;
    let (eq_rows, ineq_rows): (Vec<Row<'_>>, Vec<Row<'_>>) =
        rows_of(constraints).into_iter().partition(|r| r.equality);

    // Bounds as `side * x <= side * bound`
    let mut sides = Vec::new();
    for i in 0..n {
        sides.extend(bounds.lower[i].map(|bound| (i, -1.0, bound)));
        sides.extend(bounds.upper[i].map(|bound| (i, 1.0, bound)));
    }
    let (m_eq, m_ineq) = (eq_rows.len(), ineq_rows.len() + sides.len());
    let mut solver = InteriorPointSolver::new(n, m_eq, m_ineq, &options);

    let mut fun = |x: &ArrayView1<f64>| func(&x.to_vec());
    let mut of_gradient = |x: &ArrayView1<f64>| func(&x.to_vec());
    let mut grad = |x: &ArrayView1<f64>| finite_diff_gradient(&mut of_gradient, x, DIFFERENCE_STEP);
    let mut eq_con = |x: &ArrayView1<f64>| row_values(&eq_rows, x);
    let mut eq_jac = |x: &ArrayView1<f64>| row_slopes(&eq_rows, x);
    // The solver takes inequalities as `c(x) <= 0`, a `Constraint` is `c(x) >= 0`.
    let mut ineq_con = |x: &ArrayView1<f64>| -> Array1<f64> {
        row_values(&ineq_rows, x)
            .iter()
            .map(|c| -c)
            .chain(sides.iter().map(|&(i, side, bound)| side * (x[i] - bound)))
            .collect()
    };
    let mut ineq_jac = |x: &ArrayView1<f64>| -> Array2<f64> {
        let rows = row_slopes(&ineq_rows, x);
        Array2::from_shape_fn((m_ineq, n), |(k, j)| {
            if k < ineq_rows.len() {
                -rows[[k, j]]
            } else {
                let (i, side, _) = sides[k - ineq_rows.len()];
                if i == j {
                    side
                } else {
                    0.0
                }
            }
        })
    };

    let result = solver.solve(
        &mut fun,
        &mut grad,
        (m_eq > 0).then_some(&mut eq_con as &mut EqualityConstraintFn<'_>),
        (m_eq > 0).then_some(&mut eq_jac as &mut EqualityJacobianFn<'_>),
        (m_ineq > 0).then_some(&mut ineq_con as &mut InequalityConstraintFn<'_>),
        (m_ineq > 0).then_some(&mut ineq_jac as &mut InequalityJacobianFn<'_>),
        &x0,
    )?;

    // The last barrier parameter leaves the point closer to the bounds than this.
    let mut x = result.x;
    for &(i, side, bound) in &sides {
        if side * (x[i] - bound) > 0.0 {
            x[i] = bound;
        }
    }
    Ok(OptimizeResult {
        fun: func(&x.to_vec()),
        x,
        nit: result.nit,
        func_evals: result.nfev,
        nfev: result.nfev,
        success: result.success,
        message: result.message,
        jacobian: None,
        hessian: None,
    })
}

fn row_values(rows: &[Row<'_>], x: &ArrayView1<f64>) -> Array1<f64> {
    let x = x.to_vec();
    rows.iter().map(|row| (row.fun)(&x)).collect()
}

/// The gradients of the constraints, from their own functions where there are any of the right
/// length
fn row_slopes(rows: &[Row<'_>], x: &ArrayView1<f64>) -> Array2<f64> {
    let mut slopes = Array2::zeros((rows.len(), x.len()));
    for (i, row) in rows.iter().enumerate() {
        let given = row
            .jac
            .map(|jac| jac(&x.to_vec()))
            .filter(|g| g.len() == x.len());
        let gradient = given.unwrap_or_else(|| {
            let mut fun = |x: &ArrayView1<f64>| (row.fun)(&x.to_vec());
            finite_diff_gradient(&mut fun, x, DIFFERENCE_STEP)
        });
        slopes.row_mut(i).assign(&gradient);
    }
    slopes
}

// Tests live in `interior_point_tests.rs` (split out to keep this
// implementation file under the workspace's 2000-line guideline).
#[cfg(test)]
#[path = "interior_point_tests.rs"]
mod tests;
