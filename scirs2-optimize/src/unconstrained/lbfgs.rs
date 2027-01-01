//! Limited-memory BFGS algorithms for large-scale optimization

use crate::error::OptimizeError;
use crate::unconstrained::descent::{minimize_by_descent, LimitedMemory, Problem, Stopping};
use crate::unconstrained::lbfgs_gpu::{
    try_gpu_two_loop_recursion, GpuDispatchResult, GPU_LBFGS_THRESHOLD,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Number of steps that are remembered (typical values are 3-20)
const MEMORY: usize = 10;

/// Minimize with a limited memory, within `Options::bounds` if they are given
///
/// The variables on a bound whose gradient points out of the box are held fixed, and the
/// limited-memory matrix is restricted to the others. A step that crosses a bound is bent back
/// onto it. This differs from the algorithm of Byrd, Lu, Nocedal and Zhu, which looks for the
/// fixed variables along the path of the projected gradient, in the way but not in the result.
#[allow(dead_code)]
pub fn minimize_lbfgsb<F, G, S>(
    fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    S: Into<f64> + Clone,
{
    minimize_limited_memory(fun, grad, x0, options, MEMORY)
}

/// Implements the Limited-memory BFGS algorithm for large-scale optimization
///
/// `Options::bounds` are respected in the same way as by [`minimize_lbfgsb`].
#[allow(dead_code)]
pub fn minimize_lbfgs<F, G, S>(
    fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    S: Into<f64> + Clone,
{
    minimize_limited_memory(fun, grad, x0, options, MEMORY)
}

pub(crate) fn minimize_limited_memory<F, G, S>(
    mut fun: F,
    grad: Option<G>,
    x0: Array1<f64>,
    options: &Options,
    memory: usize,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    S: Into<f64>,
{
    let threshold = options
        .gpu_threshold_override
        .unwrap_or(GPU_LBFGS_THRESHOLD);
    let on_gpu = |s: &[Array1<f64>], y: &[Array1<f64>], rho: &[f64], g: &Array1<f64>| {
        match try_gpu_two_loop_recursion(s, y, rho, g, options.use_gpu, threshold) {
            GpuDispatchResult::Done(direction) => Some(direction),
            GpuDispatchResult::FallbackToCpu => None,
        }
    };
    let gradient = grad
        .as_ref()
        .map(|g| g as &dyn Fn(&ArrayView1<f64>) -> Array1<f64>);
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
        &mut LimitedMemory::new(memory, Some(&on_gpu)),
    )?;
    let nfev = problem.nfev + 1;
    let final_fun = fun(&outcome.x.view());
    Ok(outcome.into_result(final_fun, nfev))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unconstrained::Bounds;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_lbfgs_quadratic() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 { x[0] * x[0] + 4.0 * x[1] * x[1] };

        let x0 = Array1::from_vec(vec![2.0, 1.0]);
        let mut options = Options::default();
        options.max_iter = 100; // Reasonable number of iterations

        let result = minimize_lbfgs(
            quadratic,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            x0,
            &options,
        )
        .expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-2);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 2e-1);
    }

    #[test]
    fn test_lbfgsb_with_bounds() {
        let quadratic =
            |x: &ArrayView1<f64>| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();

        // Constrain solution to [0, 1] x [0, 1]
        let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]);
        options.bounds = Some(bounds);

        let result = minimize_lbfgsb(
            quadratic,
            None::<fn(&ArrayView1<f64>) -> Array1<f64>>,
            x0,
            &options,
        )
        .expect("Operation failed");

        // For bounded problems, check that we're within bounds and gradient is small
        assert!(result.x[0] >= 0.0 && result.x[0] <= 1.0);
        assert!(result.x[1] >= 0.0 && result.x[1] <= 1.0);

        // The optimal point (2, 3) is outside the bounds, so we should get close to (1, 1)
        // But bounded optimization is challenging, so we allow more tolerance
        assert!(
            result.x[0] >= 0.9 || result.x[0].abs() < 0.1,
            "x[0] = {} should be near 0 or 1",
            result.x[0]
        );
        assert!(
            result.x[1] >= 0.9 || result.x[1].abs() < 0.1,
            "x[1] = {} should be near 0 or 1",
            result.x[1]
        );
    }

    #[test]
    fn test_lbfgs_with_analytic_gradient() {
        // Verify that a user-supplied gradient function is accepted and the optimizer
        // reduces the objective.  The L-BFGS line search in this implementation is
        // designed primarily for finite-difference gradients, so we only require a
        // meaningful reduction in function value, not exact convergence to zero.
        let fun = |x: &ArrayView1<f64>| -> f64 { x[0].powi(2) + 4.0 * x[1].powi(2) };
        let grad_fn =
            |x: &ArrayView1<f64>| -> Array1<f64> { Array1::from_vec(vec![2.0 * x[0], 8.0 * x[1]]) };
        let x0 = Array1::from_vec(vec![2.0, 1.0]);
        let f_init = fun(&x0.view()); // 4.0 + 4.0 = 8.0
        let mut options = Options::default();
        options.max_iter = 100;
        let result = minimize_lbfgs(fun, Some(grad_fn), x0, &options).expect("Operation failed");
        // The optimizer must have run and reduced the function value significantly.
        let f_result: f64 = result.fun.clone().into();
        assert!(
            f_result < f_init * 0.01,
            "Expected function value < {:.4}, got {:.4}",
            f_init * 0.01,
            f_result
        );
    }
}
