//! Sequential Quadratic Programming (SQP) for constrained optimization
//!
//! This module implements a full SQP method for nonlinear constrained optimization.
//! SQP solves a sequence of quadratic programming subproblems, each formed by
//! approximating the Lagrangian with a quadratic model and linearizing the constraints.
//!
//! Features:
//! - BFGS Hessian approximation of the Lagrangian
//! - Dual active-set method for the quadratic programs
//! - L1 exact penalty merit function with Maratos correction
//! - Equality and inequality constraint support
//!
//! # References
//!
//! - Nocedal & Wright, "Numerical Optimization", Chapter 18
//! - Boggs & Tolle, "Sequential Quadratic Programming", Acta Numerica 1995

use super::nlp::{
    box_of, constraint_values, minimize_nlp, rows_of, Curvature, Globalization, Nlp, SqpSettings,
};
use crate::constrained::Constraint;
use crate::error::OptimizeError;
use crate::result::OptimizeResults;
use scirs2_core::ndarray::{Array1, ArrayBase, Data, Ix1};

/// Options for the SQP algorithm
#[derive(Debug, Clone)]
pub struct SqpOptions {
    /// Maximum number of iterations
    pub max_iter: usize,
    /// Tolerance for optimality (KKT conditions)
    pub tol: f64,
    /// Tolerance for constraint violation
    pub constraint_tol: f64,
    /// Step size for finite difference gradient approximation
    pub eps: f64,
    /// Initial penalty parameter for merit function (without effect: chosen by the solver)
    pub initial_penalty: f64,
    /// Penalty increase factor (without effect: chosen by the solver)
    pub penalty_increase: f64,
    /// Maximum penalty parameter (without effect: chosen by the solver)
    pub max_penalty: f64,
    /// Line search backtracking factor (without effect: chosen by the solver)
    pub backtrack_factor: f64,
    /// Sufficient decrease parameter (Armijo) (without effect: chosen by the solver)
    pub armijo_c: f64,
    /// Maximum line search iterations (without effect: chosen by the solver)
    pub max_ls_iter: usize,
    /// BFGS damping parameter (Powell's modification) (without effect: chosen by the solver)
    pub bfgs_damping_threshold: f64,
    /// Whether to use BFGS updates for Hessian (without effect: chosen by the solver)
    pub use_bfgs: bool,
}

impl Default for SqpOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-8,
            constraint_tol: 1e-8,
            eps: 1e-8,
            initial_penalty: 10.0,
            penalty_increase: 2.0,
            max_penalty: 1e10,
            backtrack_factor: 0.5,
            armijo_c: 1e-4,
            max_ls_iter: 40,
            bfgs_damping_threshold: 0.2,
            use_bfgs: true,
        }
    }
}

/// Result from SQP optimization
#[derive(Debug, Clone)]
pub struct SqpResult {
    /// Optimal solution
    pub x: Array1<f64>,
    /// Optimal objective value
    pub fun: f64,
    /// Lagrange multipliers for equality constraints
    ///
    /// The gradient of the objective is the sum of the gradients of the constraints times their
    /// multipliers; those of inequalities are not negative.
    pub lambda_eq: Array1<f64>,
    /// Lagrange multipliers for inequality constraints
    pub lambda_ineq: Array1<f64>,
    /// Number of iterations
    pub nit: usize,
    /// Number of function evaluations
    pub nfev: usize,
    /// Success flag
    pub success: bool,
    /// Status message
    pub message: String,
    /// Final constraint violation
    pub constraint_violation: f64,
    /// Final optimality measure (norm of KKT residual)
    pub optimality: f64,
}

/// Minimize a function using Sequential Quadratic Programming
///
/// # Arguments
///
/// * `func` - Objective function to minimize
/// * `x0` - Initial guess
/// * `constraints` - Vector of constraints
/// * `options` - SQP options
///
/// # Returns
///
/// `SqpResult` containing the optimization result
pub fn minimize_sqp<F, S>(
    func: F,
    x0: &ArrayBase<S, Ix1>,
    constraints: &[Constraint],
    options: Option<SqpOptions>,
) -> Result<SqpResult, OptimizeError>
where
    F: Fn(&[f64]) -> f64,
    S: Data<Elem = f64>,
{
    let options = options.unwrap_or_default();
    let fun = |x: &[f64]| func(x);
    let mut nlp = Nlp::new(
        x0.len(),
        &fun,
        None,
        None,
        rows_of(constraints),
        box_of(constraints, x0.len())?,
        options.eps,
    );
    let settings = SqpSettings {
        max_iter: options.max_iter,
        ftol: options.tol,
        gtol: options.tol,
        ctol: options.constraint_tol,
        globalization: Globalization::LineSearch,
        curvature: Curvature::Bfgs,
        radius: 1.0,
    };
    let outcome = minimize_nlp(&mut nlp, &x0.to_vec(), &settings)?;
    let of_kind = |equality: bool| -> Array1<f64> {
        nlp.rows
            .iter()
            .zip(&outcome.multipliers)
            .filter(|(row, _)| row.equality == equality)
            .map(|(_, &multiplier)| multiplier)
            .collect()
    };
    Ok(SqpResult {
        lambda_eq: of_kind(true),
        lambda_ineq: of_kind(false),
        fun: outcome.at.f,
        x: outcome.at.x,
        nit: outcome.nit,
        nfev: nlp.nfev,
        success: outcome.success,
        message: outcome.message,
        constraint_violation: outcome.violation,
        optimality: outcome.stationarity,
    })
}

/// Convenience function that returns OptimizeResults for compatibility with minimize_constrained
#[allow(dead_code)]
pub fn minimize_sqp_compat<F, S>(
    func: F,
    x0: &ArrayBase<S, Ix1>,
    constraints: &[Constraint],
    options: &crate::constrained::Options,
) -> crate::error::OptimizeResult<OptimizeResults<f64>>
where
    F: Fn(&[f64]) -> f64,
    S: Data<Elem = f64>,
{
    let sqp_options = SqpOptions {
        max_iter: options.maxiter.unwrap_or(200),
        tol: options.gtol.unwrap_or(1e-8),
        constraint_tol: options.ctol.unwrap_or(1e-8),
        eps: options.eps.unwrap_or(1e-8),
        ..Default::default()
    };

    let result = minimize_sqp(func, x0, constraints, Some(sqp_options))?;

    Ok(OptimizeResults {
        constr: Some(constraint_values(constraints, &result.x)),
        x: result.x,
        fun: result.fun,
        nit: result.nit,
        nfev: result.nfev,
        success: result.success,
        message: result.message,
        status: if result.success { 0 } else { 1 },
        ..OptimizeResults::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained::qp_core::{solve_qp, LinearRow};
    use crate::constrained::ConstraintKind;
    use scirs2_core::ndarray::{array, Array2};

    #[test]
    fn test_sqp_unconstrained_quadratic() {
        // min (x-2)^2 + (y-3)^2
        let func = |x: &[f64]| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = array![0.0, 0.0];
        let constraints: Vec<Constraint> = vec![];

        let result = minimize_sqp(func, &x0, &constraints, None);
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        assert!(res.success);
        assert!((res.x[0] - 2.0).abs() < 0.1);
        assert!((res.x[1] - 3.0).abs() < 0.1);
    }

    #[test]
    fn test_sqp_equality_constrained() {
        // min x^2 + y^2  subject to  x + y = 1
        // Solution: x = 0.5, y = 0.5, f = 0.5
        let func = |x: &[f64]| -> f64 { x[0].powi(2) + x[1].powi(2) };

        fn eq_constraint(x: &[f64]) -> f64 {
            x[0] + x[1] - 1.0
        }

        let x0 = array![0.0, 0.0];
        let constraints = vec![Constraint::new(eq_constraint, ConstraintKind::Equality)];

        let mut opts = SqpOptions::default();
        opts.tol = 1e-6;

        let result = minimize_sqp(func, &x0, &constraints, Some(opts));
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        assert!(res.success, "SQP did not converge: {}", res.message);
        assert!(
            (res.x[0] - 0.5).abs() < 0.05,
            "x[0] = {} (expected ~0.5)",
            res.x[0]
        );
        assert!(
            (res.x[1] - 0.5).abs() < 0.05,
            "x[1] = {} (expected ~0.5)",
            res.x[1]
        );
    }

    #[test]
    fn test_sqp_inequality_constrained() {
        // min (x-2)^2 + (y-2)^2  subject to  x + y <= 2  (i.e., 2 - x - y >= 0)
        // Unconstrained min at (2, 2), but constraint pushes to (1, 1)
        let func = |x: &[f64]| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2) };

        fn ineq_constraint(x: &[f64]) -> f64 {
            2.0 - x[0] - x[1]
        }

        let x0 = array![0.5, 0.5];
        let constraints = vec![Constraint::new(ineq_constraint, ConstraintKind::Inequality)];

        let result = minimize_sqp(func, &x0, &constraints, None);
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        assert!(
            (res.x[0] - 1.0).abs() < 0.1,
            "x[0] = {} (expected ~1.0)",
            res.x[0]
        );
        assert!(
            (res.x[1] - 1.0).abs() < 0.1,
            "x[1] = {} (expected ~1.0)",
            res.x[1]
        );
    }

    #[test]
    fn test_sqp_mixed_constraints() {
        // min x^2 + y^2
        // s.t. x + y = 2      (equality)
        //      x >= 0.5        (i.e., x - 0.5 >= 0, inequality)
        // Solution: x = 1.0, y = 1.0 (equality active), but x >= 0.5 is inactive
        // Actually with x+y=2 and unconstrained, x=y=1, so x >= 0.5 is inactive -> solution (1,1)
        let func = |x: &[f64]| -> f64 { x[0].powi(2) + x[1].powi(2) };

        fn eq_con(x: &[f64]) -> f64 {
            x[0] + x[1] - 2.0
        }
        fn ineq_con(x: &[f64]) -> f64 {
            x[0] - 0.5
        }

        let x0 = array![1.5, 0.5];
        let constraints = vec![
            Constraint::new(eq_con, ConstraintKind::Equality),
            Constraint::new(ineq_con, ConstraintKind::Inequality),
        ];

        let result = minimize_sqp(func, &x0, &constraints, None);
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        // Solution should be near (1, 1) since both constraints are satisfied
        assert!(
            (res.x[0] - 1.0).abs() < 0.1,
            "x[0] = {} (expected ~1.0)",
            res.x[0]
        );
        assert!(
            (res.x[1] - 1.0).abs() < 0.1,
            "x[1] = {} (expected ~1.0)",
            res.x[1]
        );
    }

    #[test]
    fn test_sqp_rosenbrock_constrained() {
        // min (1-x)^2 + 100(y-x^2)^2  subject to  x^2 + y^2 <= 2
        // Rosenbrock with a circle constraint
        let func =
            |x: &[f64]| -> f64 { (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2) };

        fn circle_constraint(x: &[f64]) -> f64 {
            2.0 - x[0].powi(2) - x[1].powi(2)
        }

        let x0 = array![0.5, 0.5];
        let constraints = vec![Constraint::new(
            circle_constraint,
            ConstraintKind::Inequality,
        )];

        let mut opts = SqpOptions::default();
        opts.max_iter = 500;
        opts.tol = 1e-4;

        let result = minimize_sqp(func, &x0, &constraints, Some(opts));
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        // Should be close to (1, 1) since it's inside the circle
        assert!(res.fun < 1.0, "Objective should be small, got {}", res.fun);
        // Verify constraint satisfaction
        let cv = circle_constraint(&[res.x[0], res.x[1]]);
        assert!(cv >= -0.01, "Constraint violated: g(x) = {} < 0", cv);
    }

    #[test]
    fn test_sqp_multiple_inequality_constraints() {
        // min -x - y  subject to  x >= 0, y >= 0, x + y <= 1
        // Solution: x = 0.5, y = 0.5 (not unique on the boundary)
        // Actually the LP minimum is at a vertex. On x+y<=1 with x,y>=0, max x+y is at any point on x+y=1.
        // So solutions lie along x+y=1 with x,y >= 0.
        let func = |x: &[f64]| -> f64 { -x[0] - x[1] };

        fn con_x_pos(x: &[f64]) -> f64 {
            x[0]
        }
        fn con_y_pos(x: &[f64]) -> f64 {
            x[1]
        }
        fn con_sum(x: &[f64]) -> f64 {
            1.0 - x[0] - x[1]
        }

        let x0 = array![0.1, 0.1];
        let constraints = vec![
            Constraint::new(con_x_pos, ConstraintKind::Inequality),
            Constraint::new(con_y_pos, ConstraintKind::Inequality),
            Constraint::new(con_sum, ConstraintKind::Inequality),
        ];

        let result = minimize_sqp(func, &x0, &constraints, None);
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        // Optimal value should be -1.0
        assert!(
            (res.fun - (-1.0)).abs() < 0.1,
            "Objective should be ~-1.0, got {}",
            res.fun
        );
        // x + y should be ~1.0
        assert!(
            (res.x[0] + res.x[1] - 1.0).abs() < 0.1,
            "x + y should be ~1.0, got {}",
            res.x[0] + res.x[1]
        );
    }

    #[test]
    fn test_sqp_options_custom() {
        let opts = SqpOptions {
            max_iter: 50,
            tol: 1e-5,
            constraint_tol: 1e-5,
            ..Default::default()
        };

        assert_eq!(opts.max_iter, 50);
        assert!((opts.tol - 1e-5).abs() < 1e-12);
    }

    #[test]
    fn test_sqp_result_fields() {
        let func = |x: &[f64]| -> f64 { x[0].powi(2) };
        let x0 = array![2.0];
        let constraints: Vec<Constraint> = vec![];

        let result = minimize_sqp(func, &x0, &constraints, None);
        assert!(result.is_ok());
        let res = result.expect("should succeed");

        assert!(res.nit > 0);
        assert!(res.nfev > 0);
        assert!(res.optimality >= 0.0);
        assert!(res.constraint_violation >= 0.0);
    }

    #[test]
    fn test_sqp_compat_interface() {
        let func = |x: &[f64]| -> f64 { x[0].powi(2) + x[1].powi(2) };
        let x0 = array![1.0, 1.0];
        let constraints: Vec<Constraint> = vec![];

        let options = crate::constrained::Options::default();
        let result = minimize_sqp_compat(func, &x0, &constraints, &options);
        assert!(result.is_ok());
        let res = result.expect("should succeed");
        assert!(res.success);
        assert!(res.fun < 0.1);
    }

    #[test]
    fn test_solve_general_system() {
        // 2x + y = 5
        // x + 3y = 7
        // Solution: x = 8/5 = 1.6, y = 9/5 = 1.8
        let equality = |normal: Array1<f64>, offset: f64| LinearRow {
            normal,
            offset,
            equality: true,
            soft: false,
        };
        let rows = [
            equality(array![2.0, 1.0], -5.0),
            equality(array![1.0, 3.0], -7.0),
        ];
        let x = solve_qp(&Array2::eye(2), &Array1::zeros(2), &rows)
            .expect("should succeed")
            .d;
        assert!((x[0] - 1.6).abs() < 1e-10);
        assert!((x[1] - 1.8).abs() < 1e-10);
    }
}
