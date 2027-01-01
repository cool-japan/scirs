//! BFGS (Broyden-Fletcher-Goldfarb-Shanno) algorithm for unconstrained optimization

use crate::error::OptimizeError;
use crate::unconstrained::descent::Correction;
use crate::unconstrained::quasi_newton::minimize_with_correction;
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::{Jacobian, Options};
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Implements the BFGS algorithm with optional bounds support and a `Jacobian` enum
/// for gradient computation.
///
/// This is the core implementation. Both `minimize_bfgs` and `minimize_bfgs_no_grad`
/// delegate to this function.
#[allow(dead_code)]
pub fn minimize_bfgs_with_jacobian<F, S>(
    fun: F,
    x0: Array1<f64>,
    jacobian: Option<&Jacobian<'_>>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    minimize_with_correction(fun, x0, jacobian, options, Correction::Bfgs)
}

/// Implements the BFGS algorithm with optional bounds support and optional user-provided gradient.
///
/// This is the legacy API. It delegates to `minimize_bfgs_with_jacobian` internally,
/// converting the `Option<G>` gradient function to a `Jacobian` enum.
#[allow(dead_code)]
pub fn minimize_bfgs<F, G, S>(
    fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    S: Into<f64> + Clone,
{
    let jac = grad.map(|g| Jacobian::Function(Box::new(g)));
    minimize_bfgs_with_jacobian(fun, x0, jac.as_ref(), options)
}

/// Backward-compatible wrapper: calls `minimize_bfgs` with no user-provided gradient.
///
/// Gradients are computed using finite differences. This function is provided
/// for call sites that do not have an analytic gradient available.
#[allow(dead_code)]
pub fn minimize_bfgs_no_grad<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    minimize_bfgs_with_jacobian(fun, x0, None, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unconstrained::utils::{compute_gradient_with_jacobian, finite_difference_gradient};
    use crate::unconstrained::Bounds;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::{array, Array2};

    #[test]
    fn test_bfgs_quadratic() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 {
            let a =
                Array2::from_shape_vec((2, 2), vec![2.0, 0.0, 0.0, 3.0]).expect("test: shape vec");
            let b = Array1::from_vec(vec![-4.0, -6.0]);
            0.5 * x.dot(&a.dot(x)) + b.dot(x)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let options = Options::default();

        let result = minimize_bfgs(
            quadratic,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            x0,
            &options,
        )
        .expect("test: bfgs quadratic");

        assert!(result.success);
        // Optimal solution: x = A^(-1) * (-b) = [2.0, 2.0]
        assert_abs_diff_eq!(result.x[0], 2.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 2.0, epsilon = 1e-6);
    }

    #[test]
    fn test_bfgs_rosenbrock() {
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 2000; // More iterations for Rosenbrock

        let result = minimize_bfgs(
            rosenbrock,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            x0,
            &options,
        )
        .expect("test: bfgs rosenbrock");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 3e-3);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 5e-3);
    }

    #[test]
    fn test_bfgs_with_bounds() {
        let quadratic =
            |x: &ArrayView1<f64>| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();

        // Constrain solution to [0, 1] x [0, 1]
        let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]);
        options.bounds = Some(bounds);

        let result = minimize_bfgs(
            quadratic,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            x0,
            &options,
        )
        .expect("test: bfgs with bounds");

        assert!(result.success);
        // The optimal point (2, 3) is outside the bounds, so we should get (1, 1)
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_bfgs_with_analytic_gradient() {
        // Quadratic function f(x) = x[0]^2 + x[1]^2, minimum at (0, 0)
        let fun = |x: &ArrayView1<f64>| -> f64 { x[0].powi(2) + x[1].powi(2) };

        // Analytic gradient: g(x) = [2*x[0], 2*x[1]]
        let grad_fn = |x: &ArrayView1<f64>| array![2.0 * x[0], 2.0 * x[1]];

        let x0 = Array1::from_vec(vec![3.0, -2.0]);
        let options = Options::default();

        let result =
            minimize_bfgs(fun, Some(grad_fn), x0, &options).expect("test: bfgs analytic grad");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-6);
        assert!(result.fun < 1e-10);
    }

    #[test]
    fn test_bfgs_with_user_jacobian() {
        // Rosenbrock function
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
        };

        // Analytic gradient of Rosenbrock
        let jac = Jacobian::Function(Box::new(|x: &ArrayView1<f64>| {
            array![
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0].powi(2)),
                200.0 * (x[1] - x[0].powi(2))
            ]
        }));

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 2000;

        let result: OptimizeResult<f64> =
            minimize_bfgs_with_jacobian(rosenbrock, x0, Some(&jac), &options)
                .expect("test: bfgs with jacobian");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 5e-3);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 5e-3);
    }

    #[test]
    fn test_gradient_verification() {
        // Verify that analytic gradient matches finite difference gradient
        let fun = |x: &ArrayView1<f64>| -> f64 { x[0].powi(2) + 2.0 * x[1].powi(2) + x[0] * x[1] };

        let x = array![1.0, 2.0];

        // Analytic gradient: [2*x0 + x1, 4*x1 + x0]
        let analytic_grad = array![2.0 * x[0] + x[1], 4.0 * x[1] + x[0]];

        // Finite difference gradient
        let mut fun_clone = fun;
        let fd_grad = finite_difference_gradient(&mut fun_clone, &x.view(), 1e-8)
            .expect("test: finite diff gradient");

        // They should be close
        assert_abs_diff_eq!(analytic_grad[0], fd_grad[0], epsilon = 1e-5);
        assert_abs_diff_eq!(analytic_grad[1], fd_grad[1], epsilon = 1e-5);

        // Now verify via Jacobian enum
        let jac = Jacobian::Function(Box::new(move |x: &ArrayView1<f64>| {
            array![2.0 * x[0] + x[1], 4.0 * x[1] + x[0]]
        }));

        let mut nfev = 0usize;
        let mut fun_mut = fun;
        let jac_grad =
            compute_gradient_with_jacobian(&mut fun_mut, &x.view(), &jac, 1e-8, &mut nfev)
                .expect("test: jacobian gradient");

        assert_abs_diff_eq!(analytic_grad[0], jac_grad[0], epsilon = 1e-12);
        assert_abs_diff_eq!(analytic_grad[1], jac_grad[1], epsilon = 1e-12);
        // User-provided jacobian should not increment nfev
        assert_eq!(nfev, 0);
    }
}
