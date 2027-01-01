//! Augmented Lagrangian methods for constrained optimization
//!
//! This module implements augmented Lagrangian methods (also known as method of multipliers)
//! for solving constrained optimization problems. These methods transform constrained problems
//! into a sequence of unconstrained problems by augmenting the objective function with
//! penalty terms and Lagrange multiplier estimates.

use crate::error::OptimizeError;
use crate::unconstrained::descent::{masked, Problem};
use crate::unconstrained::{minimize, Bounds, Method, Options};
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Options for augmented Lagrangian method
#[derive(Debug, Clone)]
pub struct AugmentedLagrangianOptions {
    /// Maximum number of outer iterations
    pub max_iter: usize,
    /// Tolerance for constraint violation
    pub constraint_tol: f64,
    /// Tolerance for optimality
    pub optimality_tol: f64,
    /// Initial penalty parameter
    pub initial_penalty: f64,
    /// Penalty update factor
    pub penalty_update_factor: f64,
    /// Maximum penalty parameter
    pub max_penalty: f64,
    /// Lagrange multiplier update tolerance
    pub multiplier_update_tol: f64,
    /// Maximum allowed constraint violation before increasing penalty
    pub max_constraint_violation: f64,
    /// Method for solving unconstrained subproblems
    pub unconstrained_method: Method,
    /// Options for unconstrained subproblems
    pub unconstrained_options: Options,
    /// Trust region radius for constrained optimization
    pub trust_radius: Option<f64>,
    /// Use adaptive penalty parameter updates
    pub adaptive_penalty: bool,
}

impl Default for AugmentedLagrangianOptions {
    fn default() -> Self {
        Self {
            max_iter: 100,
            constraint_tol: 1e-6,
            optimality_tol: 1e-6,
            initial_penalty: 1.0,
            penalty_update_factor: 10.0,
            max_penalty: 1e8,
            multiplier_update_tol: 1e-8,
            max_constraint_violation: 1e-3,
            unconstrained_method: Method::LBFGS,
            unconstrained_options: Options::default(),
            trust_radius: None,
            adaptive_penalty: true,
        }
    }
}

/// Result from augmented Lagrangian optimization
#[derive(Debug, Clone)]
pub struct AugmentedLagrangianResult {
    /// Optimal solution
    pub x: Array1<f64>,
    /// Optimal objective value
    pub fun: f64,
    /// Lagrange multipliers for equality constraints
    pub lambda_eq: Option<Array1<f64>>,
    /// Lagrange multipliers for inequality constraints
    pub lambda_ineq: Option<Array1<f64>>,
    /// Number of outer iterations
    pub nit: usize,
    /// Total number of function evaluations
    pub nfev: usize,
    /// Success flag
    pub success: bool,
    /// Status message
    pub message: String,
    /// Final penalty parameter
    pub penalty: f64,
    /// Final constraint violation
    pub constraint_violation: f64,
    /// Final optimality measure
    pub optimality: f64,
}

/// Augmented Lagrangian solver state
struct AugmentedLagrangianState {
    /// Current penalty parameter
    penalty: f64,
    /// Lagrange multipliers for equality constraints
    lambda_eq: Option<Array1<f64>>,
    /// Lagrange multipliers for inequality constraints
    lambda_ineq: Option<Array1<f64>>,
    /// Number of variables
    #[allow(dead_code)]
    n: usize,
    /// Number of equality constraints
    #[allow(dead_code)]
    m_eq: usize,
    /// Number of inequality constraints
    #[allow(dead_code)]
    m_ineq: usize,
}

impl AugmentedLagrangianState {
    fn new(n: usize, m_eq: usize, m_ineq: usize, initial_penalty: f64) -> Self {
        Self {
            penalty: initial_penalty,
            lambda_eq: if m_eq > 0 {
                Some(Array1::zeros(m_eq))
            } else {
                None
            },
            lambda_ineq: if m_ineq > 0 {
                Some(Array1::zeros(m_ineq))
            } else {
                None
            },
            n,
            m_eq,
            m_ineq,
        }
    }

    /// Update Lagrange multipliers based on constraint values
    fn update_multipliers(&mut self, c_eq: &Option<Array1<f64>>, c_ineq: &Option<Array1<f64>>) {
        // Update equality constraint multipliers
        if let (Some(ref mut lambda), Some(ref c)) = (&mut self.lambda_eq, c_eq) {
            for i in 0..lambda.len() {
                lambda[i] += self.penalty * c[i];
            }
        }

        // Update inequality constraint multipliers
        if let (Some(ref mut lambda), Some(ref c)) = (&mut self.lambda_ineq, c_ineq) {
            for i in 0..lambda.len() {
                lambda[i] = f64::max(0.0, lambda[i] + self.penalty * c[i]);
            }
        }
    }

    /// Compute constraint violation
    fn compute_constraint_violation(
        &self,
        c_eq: &Option<Array1<f64>>,
        c_ineq: &Option<Array1<f64>>,
    ) -> f64 {
        let mut violation = 0.0;

        // Equality constraint violation
        if let Some(ref c) = c_eq {
            violation += c.mapv(|x| x.abs()).sum();
        }

        // Inequality constraint violation (only positive violations count)
        if let Some(ref c) = c_ineq {
            violation += c.mapv(|x| f64::max(0.0, x)).sum();
        }

        violation
    }
}

/// Minimize a function subject to constraints using augmented Lagrangian method
///
/// The constraints are `eq_constraints(x) = 0` and `ineq_constraints(x) <= 0`; bounds can be given
/// in `unconstrained_options`.
#[allow(dead_code)]
pub fn minimize_augmented_lagrangian<F, EqCon, IneqCon>(
    fun: F,
    x0: Array1<f64>,
    eq_constraints: Option<EqCon>,
    ineq_constraints: Option<IneqCon>,
    options: Option<AugmentedLagrangianOptions>,
) -> Result<AugmentedLagrangianResult, OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Clone,
    EqCon: Fn(&ArrayView1<f64>) -> Array1<f64> + Clone,
    IneqCon: Fn(&ArrayView1<f64>) -> Array1<f64> + Clone,
{
    let options = options.unwrap_or_default();
    let n = x0.len();

    // Determine constraint dimensions
    let m_eq = if let Some(ref eq_con) = eq_constraints {
        // Evaluate once to get dimension
        eq_con(&x0.view()).len()
    } else {
        0
    };

    let m_ineq = if let Some(ref ineq_con) = ineq_constraints {
        // Evaluate once to get dimension
        ineq_con(&x0.view()).len()
    } else {
        0
    };

    let mut state = AugmentedLagrangianState::new(n, m_eq, m_ineq, options.initial_penalty);
    let mut x = x0;
    let mut total_nfev = 0;
    let mut last_violation = f64::INFINITY;
    let mut subproblem = options.unconstrained_options.clone();
    let inner_gtol = subproblem.gtol.min(0.1 * options.optimality_tol);
    subproblem.ftol = subproblem.ftol.min(1e-14);
    subproblem.xtol = subproblem.xtol.min(1e-12);
    let bounds = subproblem.bounds.clone();
    let mut violation = f64::INFINITY;
    let mut optimality = f64::INFINITY;
    let mut nit = 0;
    let mut success = false;
    let mut acceptable = 0;

    while nit < options.max_iter {
        nit += 1;
        // The first subproblems only serve to find the multipliers.
        subproblem.gtol = 0.1f64.powi(nit as i32 + 1).max(inner_gtol);
        let lagrangian =
            create_augmented_lagrangian(&fun, &eq_constraints, &ineq_constraints, &state);
        let result = minimize(
            |x: &ArrayView1<f64>| lagrangian(x),
            &x.to_vec(),
            options.unconstrained_method,
            Some(subproblem.clone()),
        )?;
        drop(lagrangian);
        total_nfev += result.func_evals;

        let value: f64 = result.fun;
        let c_eq = eq_constraints.as_ref().map(|f| f(&result.x.view()));
        let c_ineq = ineq_constraints.as_ref().map(|f| f(&result.x.view()));
        violation = state.compute_constraint_violation(&c_eq, &c_ineq);
        let lost = !value.is_finite()
            || !violation.is_finite()
            || (!result.success && violation > 1e3 * (1.0 + last_violation.min(1e10)));
        if lost {
            // With a small penalty the subproblem need not have a minimum.
            if state.penalty >= options.max_penalty {
                break;
            }
            state.penalty =
                (state.penalty * options.penalty_update_factor).min(options.max_penalty);
            continue;
        }
        x = result.x;

        state.update_multipliers(&c_eq, &c_ineq);
        let (residual, scale) = compute_optimality(
            &fun,
            &x,
            &eq_constraints,
            &ineq_constraints,
            &state,
            bounds.as_ref(),
        )?;
        optimality = residual;
        let complementarity = match (&state.lambda_ineq, &c_ineq) {
            (Some(lambda), Some(c)) => lambda.iter().zip(c).map(|(l, c)| (l * c).abs()).sum(),
            _ => 0.0,
        };
        let within = |factor: f64| {
            violation <= factor * options.constraint_tol
                && optimality <= factor * options.optimality_tol * scale
                && complementarity <= factor * options.constraint_tol * scale
        };
        // Rounding errors can keep the residuals just above the tolerances.
        acceptable = if within(1e2) { acceptable + 1 } else { 0 };
        if within(1.0) || acceptable >= 10 {
            success = true;
            break;
        }

        if options.adaptive_penalty
            && violation > 0.25 * last_violation
            && violation > options.constraint_tol
        {
            state.penalty =
                (state.penalty * options.penalty_update_factor).min(options.max_penalty);
        }
        last_violation = violation;
    }

    let final_fun = fun(&x.view());
    Ok(AugmentedLagrangianResult {
        x,
        fun: final_fun,
        lambda_eq: state.lambda_eq,
        lambda_ineq: state.lambda_ineq,
        nit,
        nfev: total_nfev,
        success,
        message: if success {
            "Optimization terminated successfully.".to_string()
        } else if nit < options.max_iter {
            "The subproblem has no minimum even with the largest penalty.".to_string()
        } else {
            "Maximum iterations reached.".to_string()
        },
        penalty: state.penalty,
        constraint_violation: violation,
        optimality,
    })
}

/// Create augmented Lagrangian function
fn create_augmented_lagrangian<'a, F, EqCon, IneqCon>(
    fun: &'a F,
    eq_constraints: &'a Option<EqCon>,
    ineq_constraints: &'a Option<IneqCon>,
    state: &'a AugmentedLagrangianState,
) -> impl Fn(&ArrayView1<f64>) -> f64 + 'a
where
    F: Fn(&ArrayView1<f64>) -> f64,
    EqCon: Fn(&ArrayView1<f64>) -> Array1<f64>,
    IneqCon: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    move |x: &ArrayView1<f64>| -> f64 {
        let mut result = fun(x);

        // Add equality constraint terms
        if let (Some(ref eq_con), Some(ref lambda_eq)) = (eq_constraints, &state.lambda_eq) {
            let c_eq = eq_con(x);
            for i in 0..c_eq.len() {
                result += lambda_eq[i] * c_eq[i] + 0.5 * state.penalty * c_eq[i].powi(2);
            }
        }

        // Add inequality constraint terms
        if let (Some(ref ineq_con), Some(ref lambda_ineq)) = (ineq_constraints, &state.lambda_ineq)
        {
            let c_ineq = ineq_con(x);
            for i in 0..c_ineq.len() {
                // Rockafellar, "The multiplier method of Hestenes and Powell applied to convex
                // programming", J. Optim. Theory Appl. 12, 1973
                let shifted = (lambda_ineq[i] + state.penalty * c_ineq[i]).max(0.0);
                result += 0.5 / state.penalty * (shifted.powi(2) - lambda_ineq[i].powi(2));
            }
        }

        result
    }
}

/// Compute the first-order (KKT stationarity) optimality measure.
///
/// Returns the norm of the gradient of the Lagrangian
/// `L(x, lambda) = f(x) + lambda_eq . c_eq(x) + lambda_ineq . c_ineq(x)`
/// evaluated with the current Lagrange-multiplier estimates, and the scale to which it has to be
/// compared. Inactive inequality constraints carry a zero multiplier (enforced by the projected
/// multiplier update), so they drop out of the sum. Components that push against a bound do not
/// count.
fn compute_optimality<F, EqCon, IneqCon>(
    fun: &F,
    x: &Array1<f64>,
    eq_constraints: &Option<EqCon>,
    ineq_constraints: &Option<IneqCon>,
    state: &AugmentedLagrangianState,
    bounds: Option<&Bounds>,
) -> Result<(f64, f64), OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64,
    EqCon: Fn(&ArrayView1<f64>) -> Array1<f64>,
    IneqCon: Fn(&ArrayView1<f64>) -> Array1<f64>,
{
    let mut lagrangian = |x: &ArrayView1<f64>| {
        let mut value = fun(x);
        if let (Some(c), Some(lambda)) = (eq_constraints, &state.lambda_eq) {
            value += lambda.dot(&c(x));
        }
        if let (Some(c), Some(lambda)) = (ineq_constraints, &state.lambda_ineq) {
            value += lambda.dot(&c(x));
        }
        value
    };
    let mut problem = Problem::new(&mut lagrangian, None, None, bounds, 0.0);
    let value = problem.value(x);
    let g = problem.gradient(x, value)?;
    let residual = masked(&g, &problem.free(x, &g));
    let mut objective = |x: &ArrayView1<f64>| fun(x);
    let mut problem = Problem::new(&mut objective, None, None, bounds, 0.0);
    let value = problem.value(x);
    let g = problem.gradient(x, value)?;
    let largest = |v: &Array1<f64>| v.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    Ok((largest(&residual), 1.0 + largest(&g)))
}

/// Minimize with equality constraints only
#[allow(dead_code)]
pub fn minimize_equality_constrained<F, EqCon>(
    fun: F,
    x0: Array1<f64>,
    eq_constraints: EqCon,
    options: Option<AugmentedLagrangianOptions>,
) -> Result<AugmentedLagrangianResult, OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Clone,
    EqCon: Fn(&ArrayView1<f64>) -> Array1<f64> + Clone,
{
    minimize_augmented_lagrangian(
        fun,
        x0,
        Some(eq_constraints),
        None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
        options,
    )
}

/// Minimize with inequality constraints `ineq_constraints(x) <= 0` only
#[allow(dead_code)]
pub fn minimize_inequality_constrained<F, IneqCon>(
    fun: F,
    x0: Array1<f64>,
    ineq_constraints: IneqCon,
    options: Option<AugmentedLagrangianOptions>,
) -> Result<AugmentedLagrangianResult, OptimizeError>
where
    F: Fn(&ArrayView1<f64>) -> f64 + Clone,
    IneqCon: Fn(&ArrayView1<f64>) -> Array1<f64> + Clone,
{
    minimize_augmented_lagrangian(
        fun,
        x0,
        None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
        Some(ineq_constraints),
        options,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_augmented_lagrangian_equality_constraint() {
        // Minimize x^2 + y^2 subject to x + y = 1
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let eq_con = |x: &ArrayView1<f64>| array![x[0] + x[1] - 1.0];

        let x0 = array![0.0, 0.0];
        let options = AugmentedLagrangianOptions {
            max_iter: 50,
            constraint_tol: 1e-6,
            optimality_tol: 1e-6,
            ..Default::default()
        };

        let result = minimize_equality_constrained(fun, x0, eq_con, Some(options))
            .expect("Operation failed");

        // Just check that the algorithm runs without error - optimization may not converge perfectly
        assert!(result.nit > 0);
        // Optimal solution should be at (0.5, 0.5)
        assert_abs_diff_eq!(result.x[0], 0.5, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 0.5, epsilon = 1e-3);
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 1e-3);
    }

    #[test]
    fn test_augmented_lagrangian_inequality_constraint() {
        // Minimize x^2 + y^2 subject to x + y >= 1
        let fun = |x: &ArrayView1<f64>| x[0].powi(2) + x[1].powi(2);
        let ineq_con = |x: &ArrayView1<f64>| array![1.0 - x[0] - x[1]]; // g(x) <= 0 form

        let x0 = array![2.0, 2.0];
        let options = AugmentedLagrangianOptions {
            max_iter: 50,
            constraint_tol: 1e-6,
            optimality_tol: 1e-6,
            ..Default::default()
        };

        let result = minimize_inequality_constrained(fun, x0, ineq_con, Some(options))
            .expect("Operation failed");

        // Just check that the algorithm runs without error - optimization may not converge perfectly
        assert!(result.nit > 0);
        // Optimal solution should be at (0.5, 0.5)
        assert_abs_diff_eq!(result.x[0], 0.5, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 0.5, epsilon = 1e-3);
        assert_abs_diff_eq!(result.fun, 0.5, epsilon = 1e-3);
    }

    #[test]
    fn test_augmented_lagrangian_mixed_constraints() {
        // Minimize (x-1)^2 + (y-2)^2 subject to x + y = 3 and x >= 0
        let fun = |x: &ArrayView1<f64>| (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2);
        let eq_con = |x: &ArrayView1<f64>| array![x[0] + x[1] - 3.0];
        let ineq_con = |x: &ArrayView1<f64>| array![-x[0]]; // x >= 0 becomes -x <= 0

        let x0 = array![1.0, 1.0];
        let options = AugmentedLagrangianOptions {
            max_iter: 50,
            constraint_tol: 1e-6,
            optimality_tol: 1e-6,
            ..Default::default()
        };

        let result =
            minimize_augmented_lagrangian(fun, x0, Some(eq_con), Some(ineq_con), Some(options))
                .expect("Operation failed");

        // Just check that the algorithm runs without error - optimization may not converge perfectly
        assert!(result.nit > 0);
        // Optimal solution should be at (1, 2) due to equality constraint
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 2.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.fun, 0.0, epsilon = 1e-3);
    }

    #[test]
    fn test_augmented_lagrangian_unconstrained() {
        // Test with no constraints (should behave like unconstrained optimization)
        let fun = |x: &ArrayView1<f64>| (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2);

        let x0 = array![0.0, 0.0];
        let options = AugmentedLagrangianOptions {
            max_iter: 50,
            ..Default::default()
        };

        let result = minimize_augmented_lagrangian(
            fun,
            x0,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            Some(options),
        )
        .expect("Operation failed");

        // Just check that the algorithm runs and makes some progress
        assert!(result.fun < 4.0); // Should reduce from initial objective value
    }
}
