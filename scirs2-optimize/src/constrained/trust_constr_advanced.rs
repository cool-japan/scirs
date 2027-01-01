//! Advanced trust-region constrained optimization
//!
//! Provides:
//! - [`TrustConstr`]: SLSQP-like trust-region constrained optimizer
//! - [`SubproblemSolver`]: Constrained trust-region subproblem via projected CG
//! - [`EqualityConstrained`]: Equality-constrained trust region (augmented Lagrangian)
//! - [`InequalityHandling`]: Interior point + trust region
//! - [`FilterMethodTR`]: Filter-based trust region for nonlinear programming

use super::augmented_lagrangian::{minimize_augmented_lagrangian, AugmentedLagrangianOptions};
use super::interior_point::{finite_diff_gradient, InteriorPointOptions, InteriorPointSolver};
use super::nlp::{Curvature, Function, Globalization, Program, SqpSettings};
use crate::error::{OptimizeError, OptimizeResult};
use crate::unconstrained::descent::Problem;
use crate::unconstrained::{Method, Options};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

// ---------------------------------------------------------------------------
// Common result
// ---------------------------------------------------------------------------

/// Result of a trust-region constrained solve
#[derive(Debug, Clone)]
pub struct TrustConstrResult {
    /// Optimal primal variables
    pub x: Vec<f64>,
    /// Objective value at optimum
    pub fun: f64,
    /// Gradient at optimum
    pub grad: Vec<f64>,
    /// Constraint violations at optimum
    pub constraint_violation: f64,
    /// Lagrange multipliers for equality constraints
    pub lambda_eq: Vec<f64>,
    /// Lagrange multipliers for inequality constraints
    pub lambda_ineq: Vec<f64>,
    /// Number of iterations
    pub nit: usize,
    /// Number of function evaluations
    pub nfev: usize,
    /// Number of gradient evaluations
    pub njev: usize,
    /// Trust region radius at termination
    pub trust_radius: f64,
    /// Whether the optimizer converged
    pub success: bool,
    /// Termination message
    pub message: String,
}

fn gradient_of(
    func: &impl Fn(&[f64]) -> f64,
    x: &Array1<f64>,
    eps: f64,
) -> OptimizeResult<(Vec<f64>, usize)> {
    let mut fun = |x: &ArrayView1<f64>| func(&x.to_vec());
    let mut problem = Problem::new(&mut fun, None, None, None, eps);
    let value = problem.value(x);
    let gradient = problem.gradient(x, value)?.to_vec();
    Ok((gradient, problem.nfev))
}

fn minimize_in_regions(
    func: Function<'_>,
    x0: &[f64],
    equalities: &[Box<dyn Fn(&[f64]) -> f64>],
    inequalities: &[Box<dyn Fn(&[f64]) -> f64>],
    eps: f64,
    settings: &SqpSettings,
) -> OptimizeResult<TrustConstrResult> {
    let solved = Program {
        fun: func,
        grad: None,
        equalities: equalities.iter().map(|c| &**c as Function<'_>).collect(),
        inequalities: inequalities.iter().map(|c| &**c as Function<'_>).collect(),
        bounds: None,
        eps,
    }
    .minimize(x0, settings)?;
    let outcome = solved.outcome;
    Ok(TrustConstrResult {
        x: outcome.at.x.to_vec(),
        fun: outcome.at.f,
        grad: outcome.g.to_vec(),
        constraint_violation: outcome.violation,
        lambda_eq: solved.equalities,
        lambda_ineq: solved.inequalities,
        nit: outcome.nit,
        nfev: solved.nfev,
        njev: solved.ngev,
        trust_radius: outcome.radius,
        success: outcome.success,
        message: outcome.message,
    })
}

// ---------------------------------------------------------------------------
// TrustConstr
// ---------------------------------------------------------------------------

/// Options for the TrustConstr optimizer
#[derive(Debug, Clone)]
pub struct TrustConstrOptions {
    /// Initial trust region radius
    pub initial_radius: f64,
    /// Minimum trust region radius (without effect: chosen by the solver)
    pub min_radius: f64,
    /// Maximum trust region radius (without effect: chosen by the solver)
    pub max_radius: f64,
    /// Gradient norm convergence tolerance
    pub gtol: f64,
    /// Constraint violation convergence tolerance
    pub ctol: f64,
    /// Maximum number of iterations
    pub max_iter: usize,
    /// Finite-difference step for gradient computation
    pub fd_step: f64,
    /// Acceptance threshold for trust region step (without effect: chosen by the solver)
    pub eta1: f64,
    /// Good step threshold (without effect: chosen by the solver)
    pub eta2: f64,
    /// Trust radius increase factor (without effect: chosen by the solver)
    pub gamma_inc: f64,
    /// Trust radius decrease factor (without effect: chosen by the solver)
    pub gamma_dec: f64,
    /// Penalty parameter for constraint handling (without effect: chosen by the solver)
    pub penalty: f64,
    /// Penalty growth factor (without effect: chosen by the solver)
    pub penalty_growth: f64,
}

impl Default for TrustConstrOptions {
    fn default() -> Self {
        TrustConstrOptions {
            initial_radius: 1.0,
            min_radius: 1e-10,
            max_radius: 1e4,
            gtol: 1e-8,
            ctol: 1e-8,
            max_iter: 1000,
            fd_step: 1e-7,
            eta1: 0.1,
            eta2: 0.75,
            gamma_inc: 2.0,
            gamma_dec: 0.25,
            penalty: 10.0,
            penalty_growth: 1.5,
        }
    }
}

/// SLSQP-like trust-region constrained optimizer.
///
/// At each iteration, solves a quadratic programming subproblem within a trust region, whose
/// matrix is a symmetric rank-one approximation of the Hessian of the Lagrangian. The steps are
/// judged by the exact penalty function `f + ν · violation`.
pub struct TrustConstr {
    /// Algorithm options
    pub options: TrustConstrOptions,
}

impl Default for TrustConstr {
    fn default() -> Self {
        TrustConstr {
            options: TrustConstrOptions::default(),
        }
    }
}

impl TrustConstr {
    /// Create a new TrustConstr optimizer with given options
    pub fn new(options: TrustConstrOptions) -> Self {
        TrustConstr { options }
    }

    /// Minimize f(x) subject to equality constraints ceq(x) = 0 and
    /// inequality constraints cineq(x) <= 0.
    ///
    /// # Arguments
    ///
    /// * `func` - Objective function f(x)
    /// * `x0` - Initial point
    /// * `eq_constraints` - Equality constraint functions c_i(x) = 0
    /// * `ineq_constraints` - Inequality constraint functions g_j(x) <= 0
    pub fn minimize<F>(
        &self,
        func: F,
        x0: &[f64],
        eq_constraints: &[Box<dyn Fn(&[f64]) -> f64>],
        ineq_constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    ) -> OptimizeResult<TrustConstrResult>
    where
        F: Fn(&[f64]) -> f64,
    {
        let options = &self.options;
        minimize_in_regions(
            &func,
            x0,
            eq_constraints,
            ineq_constraints,
            options.fd_step,
            &SqpSettings {
                max_iter: options.max_iter,
                ftol: options.gtol,
                gtol: options.gtol,
                ctol: options.ctol,
                globalization: Globalization::TrustRegion,
                curvature: Curvature::Sr1,
                radius: options.initial_radius,
            },
        )
    }
}

/// Gaussian elimination with partial pivoting for the trust-constr Newton step.
/// Returns None if the system is (near-)singular.
fn tc_gaussian_elim(a: &mut Vec<Vec<f64>>, b: &mut Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut max_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..n {
            if a[row][col].abs() > max_val {
                max_val = a[row][col].abs();
                max_row = row;
            }
        }
        if max_val < 1e-14 {
            return None;
        }
        a.swap(col, max_row);
        b.swap(col, max_row);

        let pivot = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            for k in col..n {
                let val = a[col][k] * factor;
                a[row][k] -= val;
            }
            let bv = b[col] * factor;
            b[row] -= bv;
        }
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        if a[i][i].abs() < 1e-14 {
            return None;
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

/// Estimate Lagrange multipliers for equality constraints
fn update_multipliers_eq(
    x: &[f64],
    lambda: &mut Vec<f64>,
    constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    penalty: f64,
    h: f64,
    nfev: &mut usize,
) {
    for (i, c) in constraints.iter().enumerate() {
        let cv = c(x);
        *nfev += 1;
        // Dual update: λ += ρ * c(x)
        lambda[i] += penalty * cv;
    }
}

/// Estimate Lagrange multipliers for inequality constraints
fn update_multipliers_ineq(
    x: &[f64],
    lambda: &mut Vec<f64>,
    constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    penalty: f64,
    _h: f64,
    nfev: &mut usize,
) {
    for (i, g) in constraints.iter().enumerate() {
        let gv = g(x);
        *nfev += 1;
        // Dual update (projected): λ = max(0, λ + ρ * g(x))
        lambda[i] = (lambda[i] + penalty * gv).max(0.0);
    }
}

// ---------------------------------------------------------------------------
// SubproblemSolver: Projected Conjugate Gradient
// ---------------------------------------------------------------------------

/// Constrained trust-region subproblem solver using projected conjugate gradient.
///
/// Solves: min_{p}  g^T p + 0.5 p^T B p
///         s.t.    ||p|| <= Δ,   A p = 0  (projected on constraint manifold)
///
/// Uses the Steihaug-Toint projected CG approach.
pub struct SubproblemSolver {
    /// Maximum CG iterations
    pub max_cg_iter: usize,
    /// CG convergence tolerance
    pub cg_tol: f64,
}

impl Default for SubproblemSolver {
    fn default() -> Self {
        SubproblemSolver {
            max_cg_iter: 100,
            cg_tol: 1e-10,
        }
    }
}

impl SubproblemSolver {
    /// Create a new subproblem solver
    pub fn new(max_cg_iter: usize, cg_tol: f64) -> Self {
        SubproblemSolver {
            max_cg_iter,
            cg_tol,
        }
    }

    /// Solve the trust-region subproblem using Steihaug-Toint PCG.
    ///
    /// Returns the step `p` and whether the trust region boundary was hit.
    ///
    /// # Arguments
    ///
    /// * `g` - Gradient vector
    /// * `b_times_v` - Function computing B*v (Hessian-vector product)
    /// * `radius` - Trust region radius Δ
    pub fn solve<BV>(&self, g: &[f64], b_times_v: BV, radius: f64) -> (Vec<f64>, bool)
    where
        BV: Fn(&[f64]) -> Vec<f64>,
    {
        let n = g.len();
        let mut p = vec![0.0f64; n];
        let mut r = g.to_vec(); // residual = g + B*p = g for p=0
        let mut d: Vec<f64> = r.iter().map(|ri| -ri).collect(); // search direction

        let r_norm_0: f64 = r.iter().map(|ri| ri * ri).sum::<f64>().sqrt();
        if r_norm_0 < self.cg_tol {
            return (p, false);
        }

        for _iter in 0..self.max_cg_iter {
            let bd = b_times_v(&d);

            // d^T B d
            let dtbd: f64 = d.iter().zip(bd.iter()).map(|(di, bdi)| di * bdi).sum();

            if dtbd <= 0.0 {
                // Negative curvature: step to trust region boundary
                let tau = find_tau_boundary(&p, &d, radius);
                for i in 0..n {
                    p[i] += tau * d[i];
                }
                return (p, true);
            }

            let r_norm_sq: f64 = r.iter().map(|ri| ri * ri).sum();
            let alpha = r_norm_sq / dtbd;

            // Trial step
            let mut p_new = vec![0.0f64; n];
            for i in 0..n {
                p_new[i] = p[i] + alpha * d[i];
            }

            // Check trust region
            let p_new_norm: f64 = p_new.iter().map(|pi| pi * pi).sum::<f64>().sqrt();
            if p_new_norm >= radius {
                // Intersect with trust region boundary
                let tau = find_tau_boundary(&p, &d, radius);
                for i in 0..n {
                    p[i] += tau * d[i];
                }
                return (p, true);
            }

            p = p_new;

            // Update residual: r_new = r + alpha * B * d
            let mut r_new = vec![0.0f64; n];
            for i in 0..n {
                r_new[i] = r[i] + alpha * bd[i];
            }

            let r_new_norm: f64 = r_new.iter().map(|ri| ri * ri).sum::<f64>().sqrt();
            if r_new_norm < self.cg_tol * r_norm_0 {
                return (p, false);
            }

            let beta = r_new.iter().map(|ri| ri * ri).sum::<f64>() / r_norm_sq;
            for i in 0..n {
                d[i] = -r_new[i] + beta * d[i];
            }
            r = r_new;
        }

        (p, false)
    }
}

/// Find τ such that ||p + τ d|| = Δ (positive root)
fn find_tau_boundary(p: &[f64], d: &[f64], radius: f64) -> f64 {
    let a: f64 = d.iter().map(|di| di * di).sum();
    let b: f64 = 2.0 * p.iter().zip(d.iter()).map(|(pi, di)| pi * di).sum::<f64>();
    let c: f64 = p.iter().map(|pi| pi * pi).sum::<f64>() - radius * radius;

    if a < 1e-14 {
        return 0.0;
    }

    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return 0.0;
    }

    let sqrt_disc = disc.sqrt();
    let tau1 = (-b + sqrt_disc) / (2.0 * a);
    let tau2 = (-b - sqrt_disc) / (2.0 * a);

    if tau1 >= 0.0 {
        tau1
    } else {
        tau2.max(0.0)
    }
}

// ---------------------------------------------------------------------------
// EqualityConstrained: Augmented Lagrangian Trust Region
// ---------------------------------------------------------------------------

/// Options for equality-constrained trust region
#[derive(Debug, Clone)]
pub struct EqualityConstrainedOptions {
    /// Initial penalty parameter ρ
    pub rho: f64,
    /// Maximum penalty
    pub max_rho: f64,
    /// Penalty growth factor
    pub rho_growth: f64,
    /// Outer convergence tolerance (constraint violation)
    pub outer_tol: f64,
    /// Inner convergence tolerance (stationarity)
    pub inner_tol: f64,
    /// Maximum outer iterations (Lagrange multiplier updates)
    pub max_outer: usize,
    /// Maximum inner iterations (trust region steps)
    pub max_inner: usize,
    /// Initial trust region radius
    pub radius: f64,
    /// Finite-difference step
    pub h: f64,
}

impl Default for EqualityConstrainedOptions {
    fn default() -> Self {
        EqualityConstrainedOptions {
            rho: 1.0,
            max_rho: 1e8,
            rho_growth: 2.0,
            outer_tol: 1e-7,
            inner_tol: 1e-6,
            max_outer: 50,
            max_inner: 200,
            radius: 1.0,
            h: 1e-7,
        }
    }
}

/// Equality-constrained trust region optimizer using augmented Lagrangian.
///
/// Solves: min f(x) s.t. c(x) = 0
///
/// Via the augmented Lagrangian:
/// L_ρ(x, λ) = f(x) + λ^T c(x) + (ρ/2) ||c(x)||²
///
/// Inner minimization uses a trust-region method on L_ρ.
/// Outer loop updates multipliers: λ += ρ c(x*).
pub struct EqualityConstrained {
    /// Algorithm options
    pub options: EqualityConstrainedOptions,
}

impl Default for EqualityConstrained {
    fn default() -> Self {
        EqualityConstrained {
            options: EqualityConstrainedOptions::default(),
        }
    }
}

impl EqualityConstrained {
    /// Create with custom options
    pub fn new(options: EqualityConstrainedOptions) -> Self {
        EqualityConstrained { options }
    }

    /// Solve min f(x) s.t. c_i(x) = 0 for all i.
    pub fn minimize<F>(
        &self,
        func: F,
        x0: &[f64],
        constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    ) -> OptimizeResult<TrustConstrResult>
    where
        F: Fn(&[f64]) -> f64,
    {
        if x0.is_empty() {
            return Err(OptimizeError::InvalidInput(
                "Initial point must be non-empty".to_string(),
            ));
        }
        let options = &self.options;
        let values = |x: &ArrayView1<f64>| -> Array1<f64> {
            let x = x.to_vec();
            constraints.iter().map(|c| c(&x)).collect()
        };
        let result = minimize_augmented_lagrangian(
            |x: &ArrayView1<f64>| func(&x.to_vec()),
            Array1::from(x0.to_vec()),
            (!constraints.is_empty()).then_some(values),
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            Some(AugmentedLagrangianOptions {
                max_iter: options.max_outer,
                constraint_tol: options.outer_tol,
                optimality_tol: options.inner_tol,
                initial_penalty: options.rho,
                penalty_update_factor: options.rho_growth,
                max_penalty: options.max_rho,
                unconstrained_method: Method::TrustExact,
                unconstrained_options: Options {
                    max_iter: options.max_inner,
                    trust_radius: Some(options.radius),
                    ..Options::default()
                },
                ..AugmentedLagrangianOptions::default()
            }),
        )?;
        let (grad, nfev) = gradient_of(&func, &result.x, options.h)?;
        Ok(TrustConstrResult {
            grad,
            x: result.x.to_vec(),
            fun: result.fun,
            constraint_violation: result.constraint_violation,
            lambda_eq: result.lambda_eq.map_or_else(Vec::new, |l| l.to_vec()),
            lambda_ineq: vec![],
            nit: result.nit,
            nfev: result.nfev + nfev,
            njev: 1,
            trust_radius: options.radius,
            success: result.success,
            message: result.message,
        })
    }
}

// ---------------------------------------------------------------------------
// InequalityHandling: Interior Point + Trust Region
// ---------------------------------------------------------------------------

/// Options for interior-point trust-region inequality handling
#[derive(Debug, Clone)]
pub struct InequalityHandlingOptions {
    /// Initial barrier parameter μ
    pub mu: f64,
    /// Barrier parameter reduction factor
    pub mu_reduce: f64,
    /// Minimum barrier parameter
    pub min_mu: f64,
    /// Constraint violation tolerance
    pub tol: f64,
    /// Maximum iterations
    pub max_iter: usize,
    /// Trust region radius (without effect: chosen by the solver)
    pub radius: f64,
    /// Finite-difference step
    pub h: f64,
}

impl Default for InequalityHandlingOptions {
    fn default() -> Self {
        InequalityHandlingOptions {
            mu: 1.0,
            mu_reduce: 0.1,
            min_mu: 1e-9,
            tol: 1e-7,
            max_iter: 500,
            radius: 1.0,
            h: 1e-7,
        }
    }
}

/// Interior point trust-region method for inequality-constrained optimization.
///
/// Solves: min f(x) s.t. g_j(x) <= 0 for all j
///
/// Via barrier formulation (with slack variables s_j > 0):
/// min  f(x) - μ Σ log(s_j)
/// s.t. g_j(x) + s_j = 0  (equality after introducing slacks)
///
/// The steps in (x, s) space are shortened until a penalty function decreases.
pub struct InequalityHandling {
    /// Algorithm options
    pub options: InequalityHandlingOptions,
}

impl Default for InequalityHandling {
    fn default() -> Self {
        InequalityHandling {
            options: InequalityHandlingOptions::default(),
        }
    }
}

impl InequalityHandling {
    /// Create with custom options
    pub fn new(options: InequalityHandlingOptions) -> Self {
        InequalityHandling { options }
    }

    /// Minimize f(x) subject to g_j(x) <= 0
    pub fn minimize<F>(
        &self,
        func: F,
        x0: &[f64],
        ineq_constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    ) -> OptimizeResult<TrustConstrResult>
    where
        F: Fn(&[f64]) -> f64,
    {
        if x0.is_empty() {
            return Err(OptimizeError::InvalidInput(
                "Initial point must be non-empty".to_string(),
            ));
        }
        let options = &self.options;
        let m = ineq_constraints.len();
        let interior = InteriorPointOptions {
            max_iter: options.max_iter,
            tol: options.tol,
            feas_tol: options.tol,
            initial_barrier: options.mu,
            barrier_reduction: options.mu_reduce,
            min_barrier: options.min_mu,
            ..InteriorPointOptions::default()
        };
        let step = if options.h > 0.0 { options.h } else { 1e-7 };
        let mut fun = |x: &ArrayView1<f64>| func(&x.to_vec());
        let mut same = |x: &ArrayView1<f64>| func(&x.to_vec());
        let mut grad = |x: &ArrayView1<f64>| finite_diff_gradient(&mut same, x, step);
        let mut con = |x: &ArrayView1<f64>| -> Array1<f64> {
            let x = x.to_vec();
            ineq_constraints.iter().map(|g| g(&x)).collect()
        };
        let mut jac = |x: &ArrayView1<f64>| -> Array2<f64> {
            let mut rows = Array2::zeros((m, x.len()));
            for (i, g) in ineq_constraints.iter().enumerate() {
                let mut g = |x: &ArrayView1<f64>| g(&x.to_vec());
                rows.row_mut(i)
                    .assign(&finite_diff_gradient(&mut g, x, step));
            }
            rows
        };
        let x0 = Array1::from(x0.to_vec());
        let result = InteriorPointSolver::new(x0.len(), 0, m, &interior).solve(
            &mut fun,
            &mut grad,
            None,
            None,
            (m > 0).then_some(&mut con),
            (m > 0).then_some(&mut jac),
            &x0,
        )?;
        let x = result.x.to_vec();
        let (grad, nfev) = gradient_of(&func, &result.x, step)?;
        Ok(TrustConstrResult {
            fun: result.fun,
            grad,
            constraint_violation: ineq_constraints
                .iter()
                .fold(0.0, |worst: f64, g| worst.max(g(&x))),
            x,
            lambda_eq: vec![],
            lambda_ineq: result.lambda_ineq.map_or_else(Vec::new, |l| l.to_vec()),
            nit: result.nit,
            nfev: result.nfev + nfev,
            njev: result.nit + 1,
            trust_radius: options.radius,
            success: result.success,
            message: result.message,
        })
    }
}

// ---------------------------------------------------------------------------
// FilterMethodTR: Filter-based Trust Region
// ---------------------------------------------------------------------------

/// Options for filter-based trust region
#[derive(Debug, Clone)]
pub struct FilterMethodTROptions {
    /// Initial trust region radius
    pub initial_radius: f64,
    /// Minimum trust region radius (without effect: chosen by the solver)
    pub min_radius: f64,
    /// Maximum trust region radius (without effect: chosen by the solver)
    pub max_radius: f64,
    /// Filter envelope parameter γ_f (without effect: chosen by the solver)
    pub gamma_f: f64,
    /// Filter envelope parameter γ_theta (without effect: chosen by the solver)
    pub gamma_theta: f64,
    /// Acceptance threshold ρ_min (without effect: chosen by the solver)
    pub eta1: f64,
    /// Maximum iterations
    pub max_iter: usize,
    /// Convergence tolerance
    pub tol: f64,
    /// Finite-difference step
    pub h: f64,
}

impl Default for FilterMethodTROptions {
    fn default() -> Self {
        FilterMethodTROptions {
            initial_radius: 1.0,
            min_radius: 1e-10,
            max_radius: 100.0,
            gamma_f: 1e-5,
            gamma_theta: 1e-5,
            eta1: 0.1,
            max_iter: 500,
            tol: 1e-7,
            h: 1e-7,
        }
    }
}

/// Filter-based trust region method for nonlinear programming.
///
/// The steps are judged as in [`TrustConstr`], by the exact penalty function
/// `f(x) + ν Σ max(0, h_i(x))` and not by a filter of pairs (objective, violation). Both lead to
/// the same minima; `gamma_f`, `gamma_theta` and the other details of a filter have no effect.
pub struct FilterMethodTR {
    /// Algorithm options
    pub options: FilterMethodTROptions,
}

impl Default for FilterMethodTR {
    fn default() -> Self {
        FilterMethodTR {
            options: FilterMethodTROptions::default(),
        }
    }
}

impl FilterMethodTR {
    /// Create with custom options
    pub fn new(options: FilterMethodTROptions) -> Self {
        FilterMethodTR { options }
    }

    /// Minimize f(x) subject to constraints
    ///
    /// # Arguments
    ///
    /// * `func` - Objective function
    /// * `x0` - Initial point
    /// * `constraints` - Vector of constraint functions h_i(x) (violations: positive values)
    pub fn minimize<F>(
        &self,
        func: F,
        x0: &[f64],
        constraints: &[Box<dyn Fn(&[f64]) -> f64>],
    ) -> OptimizeResult<TrustConstrResult>
    where
        F: Fn(&[f64]) -> f64,
    {
        let options = &self.options;
        minimize_in_regions(
            &func,
            x0,
            &[],
            constraints,
            options.h,
            &SqpSettings {
                max_iter: options.max_iter,
                ftol: options.tol,
                gtol: options.tol,
                ctol: options.tol,
                globalization: Globalization::TrustRegion,
                curvature: Curvature::Bfgs,
                radius: options.initial_radius,
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
    }

    #[test]
    fn test_trust_constr_unconstrained() {
        let tc = TrustConstr::default();
        let result = tc
            .minimize(rosenbrock, &[0.0, 0.0], &[], &[])
            .expect("failed to create result");
        assert!(result.success && result.fun < 1e-10, "{result:?}");
    }

    #[test]
    fn test_trust_constr_with_equality() {
        // min (x-2)^2 + (y-2)^2 s.t. x + y = 3
        let func = |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2);
        let eq_c: Vec<Box<dyn Fn(&[f64]) -> f64>> = vec![Box::new(|x: &[f64]| x[0] + x[1] - 3.0)];

        let tc = TrustConstr::new(TrustConstrOptions {
            max_iter: 500,
            ..Default::default()
        });
        let result = tc
            .minimize(func, &[0.5, 0.5], &eq_c, &[])
            .expect("failed to create result");
        assert!(
            result.success && result.constraint_violation < 1e-8,
            "{result:?}"
        );
        assert!((result.x[0] - 1.5).abs() < 1e-6, "{result:?}");
        assert!((result.lambda_eq[0] - 1.0).abs() < 1e-5, "{result:?}");
    }

    #[test]
    fn test_trust_constr_with_inequality() {
        // min (x-1)^2 + (y-1)^2 s.t. x + y <= 1  (i.e. x+y-1 <= 0)
        let func = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
        let ineq_c: Vec<Box<dyn Fn(&[f64]) -> f64>> = vec![Box::new(|x: &[f64]| x[0] + x[1] - 1.0)];

        let tc = TrustConstr::new(TrustConstrOptions {
            max_iter: 500,
            ..Default::default()
        });
        let result = tc
            .minimize(func, &[0.25, 0.25], &[], &ineq_c)
            .expect("failed to create result");
        assert!(
            result.success && (result.fun - 0.5).abs() < 1e-7,
            "{result:?}"
        );
        assert!((result.lambda_ineq[0] - 1.0).abs() < 1e-5, "{result:?}");
    }

    #[test]
    fn test_subproblem_solver_cauchy_point() {
        let solver = SubproblemSolver::default();
        let g = vec![1.0, 0.0];
        // B = identity
        let (p, on_boundary) = solver.solve(&g, |v| v.to_vec(), 0.5);
        assert!(
            (p[0] + 0.5).abs() < 0.1,
            "p[0] should be near -0.5, got {}",
            p[0]
        );
        assert!(on_boundary, "Should hit boundary");
    }

    #[test]
    fn test_equality_constrained_tr() {
        let func = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let constraints: Vec<Box<dyn Fn(&[f64]) -> f64>> =
            vec![Box::new(|x: &[f64]| x[0] + x[1] - 1.0)];

        let ec = EqualityConstrained::new(EqualityConstrainedOptions {
            max_outer: 30,
            max_inner: 100,
            outer_tol: 1e-5,
            ..Default::default()
        });
        let result = ec
            .minimize(func, &[0.5, 0.5], &constraints)
            .expect("failed to create result");
        // Optimal at x = (0.5, 0.5), f = 0.5
        assert!(
            result.success && (result.fun - 0.5).abs() < 2e-5,
            "{result:?}"
        );
    }

    #[test]
    fn test_inequality_handling_interior_point() {
        // min x^2 + y^2 s.t. x + y >= 1 (i.e., -(x+y-1) <= 0)
        let func = |x: &[f64]| x[0].powi(2) + x[1].powi(2);
        let ineq_c: Vec<Box<dyn Fn(&[f64]) -> f64>> =
            vec![Box::new(|x: &[f64]| -(x[0] + x[1] - 1.0))];

        let ih = InequalityHandling::default();
        let result = ih
            .minimize(func, &[1.0, 1.0], &ineq_c)
            .expect("failed to create result");
        assert!(
            result.success && (result.fun - 0.5).abs() < 1e-6,
            "{result:?}"
        );
    }

    #[test]
    fn test_filter_tr_unconstrained() {
        let ft = FilterMethodTR::default();
        let result = ft
            .minimize(rosenbrock, &[0.0, 0.0], &[])
            .expect("failed to create result");
        assert!(result.success && result.fun < 1e-10, "{result:?}");
    }

    #[test]
    fn test_filter_tr_with_constraint() {
        let func = |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2);
        // Constraint: x[0] + x[1] <= 3.0, i.e. x[0]+x[1]-3.0 <= 0
        let c: Vec<Box<dyn Fn(&[f64]) -> f64>> = vec![Box::new(|x: &[f64]| x[0] + x[1] - 3.0)];

        let ft = FilterMethodTR::new(FilterMethodTROptions {
            max_iter: 500,
            ..Default::default()
        });
        let result = ft
            .minimize(func, &[0.5, 0.5], &c)
            .expect("failed to create result");
        assert!(
            result.success && (result.fun - 0.5).abs() < 1e-6,
            "{result:?}"
        );
    }
}
