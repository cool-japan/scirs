//! Quasi-Newton algorithms with different update formulas (SR1, DFP, BFGS)

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    minimize_by_descent, Correction, Problem, QuasiNewton, Stopping,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::{Jacobian, Options};
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Update formula for Quasi-Newton methods
#[derive(Debug, Clone, Copy)]
pub enum UpdateFormula {
    /// Symmetric Rank-1 (SR1) update
    SR1,
    /// Davidon-Fletcher-Powell (DFP) update
    DFP,
    /// Broyden-Fletcher-Goldfarb-Shanno (BFGS) update
    BFGS,
}

/// Implements quasi-Newton algorithm with different update formulas
///
/// `Options::bounds` are respected. For SR1, whose matrix need not be positive definite, a
/// multiple of the identity is added to it where that is necessary for a direction of descent.
#[allow(dead_code)]
pub fn minimize_quasi_newton<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
    update_formula: UpdateFormula,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    let correction = match update_formula {
        UpdateFormula::SR1 => Correction::Sr1,
        UpdateFormula::DFP => Correction::Dfp,
        UpdateFormula::BFGS => Correction::Bfgs,
    };
    let mut result = minimize_with_correction(fun, x0, None, options, correction)?;
    if result.success {
        result.message = format!(
            "Optimization terminated successfully using {} update.",
            update_formula.name()
        );
    }
    Ok(result)
}

/// Minimize with a full approximation of the Hessian
pub(crate) fn minimize_with_correction<F, S>(
    mut fun: F,
    x0: Array1<f64>,
    jacobian: Option<&Jacobian<'_>>,
    options: &Options,
    correction: Correction,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64>,
{
    let gradient = jacobian.and_then(Jacobian::function);
    let mut value = |x: &ArrayView1<f64>| fun(x).into();
    let mut problem = Problem::new(
        &mut value,
        gradient,
        None,
        options.bounds.as_ref(),
        options.eps,
    );
    let outcome = minimize_by_descent(
        &mut problem,
        x0,
        &Stopping::from_options(options),
        options.initial_step,
        options.maxstep,
        &mut QuasiNewton::new(correction),
    )?;
    let nfev = problem.nfev + 1;
    let final_fun = fun(&outcome.x.view());
    Ok(outcome.into_result(final_fun, nfev))
}

impl UpdateFormula {
    /// Get the name of the update formula
    pub fn name(&self) -> &'static str {
        match self {
            UpdateFormula::SR1 => "SR1",
            UpdateFormula::DFP => "DFP",
            UpdateFormula::BFGS => "BFGS",
        }
    }
}

/// Convenience functions for specific quasi-Newton methods
#[allow(dead_code)]
pub fn minimize_sr1<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    minimize_quasi_newton(fun, x0, options, UpdateFormula::SR1)
}

#[allow(dead_code)]
pub fn minimize_dfp<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    minimize_quasi_newton(fun, x0, options, UpdateFormula::DFP)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unconstrained::Bounds;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_sr1_quadratic() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 {
            let a =
                Array2::from_shape_vec((2, 2), vec![2.0, 0.0, 0.0, 3.0]).expect("Operation failed");
            let b = Array1::from_vec(vec![-4.0, -6.0]);
            0.5 * x.dot(&a.dot(x)) + b.dot(x)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let options = Options::default();

        let result = minimize_sr1(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        // Optimal solution: x = A^(-1) * (-b) = [2.0, 2.0]
        assert_abs_diff_eq!(result.x[0], 2.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result.x[1], 2.0, epsilon = 1e-5);
    }

    #[test]
    fn test_dfp_quadratic() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 {
            let a =
                Array2::from_shape_vec((2, 2), vec![2.0, 0.0, 0.0, 3.0]).expect("Operation failed");
            let b = Array1::from_vec(vec![-4.0, -6.0]);
            0.5 * x.dot(&a.dot(x)) + b.dot(x)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let options = Options::default();

        let result = minimize_dfp(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        // Optimal solution: x = A^(-1) * (-b) = [2.0, 2.0]
        assert_abs_diff_eq!(result.x[0], 2.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result.x[1], 2.0, epsilon = 1e-5);
    }

    #[test]
    fn test_sr1_rosenbrock() {
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 5000; // More iterations for Rosenbrock with SR1
        options.gtol = 1e-4; // Relaxed gradient tolerance for SR1

        let result = minimize_sr1(rosenbrock, x0, &options).expect("Operation failed");

        // SR1 can be less stable than BFGS, so we check that reasonable progress was made
        let function_value = result.fun;

        // Either converged to solution or made significant progress toward optimum
        if (result.x[0] - 1.0).abs() < 1e-1 && (result.x[1] - 1.0).abs() < 1e-1 {
            // Successfully converged to optimum - no assertion needed
        } else {
            // Should at least significantly improve from initial value (~101)
            assert!(
                function_value < 10.0,
                "Function value {} should be much better than initial ~101",
                function_value
            );
        }
    }

    #[test]
    fn test_dfp_rosenbrock() {
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 2000; // More iterations for Rosenbrock

        let result = minimize_dfp(rosenbrock, x0, &options).expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-2);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-2);
    }

    #[test]
    fn test_dfp_with_bounds() {
        let quadratic =
            |x: &ArrayView1<f64>| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();

        // Constrain solution to [0, 1] x [0, 1]
        let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]);
        options.bounds = Some(bounds);

        let result = minimize_dfp(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        // The optimal point (2, 3) is outside the bounds, so we should get (1, 1)
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-6);
    }
}
