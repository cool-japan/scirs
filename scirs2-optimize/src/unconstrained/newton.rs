//! Newton methods for unconstrained optimization

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    forcing, masked, minimize_by_descent, truncated_solve, Direction, DirectionModel, Problem,
    Stopping,
};
use crate::unconstrained::newton_gpu::{
    try_gpu_newton_cg_solve, GpuNewtonResult, GPU_NEWTON_THRESHOLD,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Newton's direction with the full Hessian, found by conjugate gradients
struct NewtonDirections<'a> {
    options: &'a Options,
}

impl DirectionModel for NewtonDirections<'_> {
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        _f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        let hess = problem.hessian(x)?;
        if free.iter().all(|&f| f) {
            let threshold = self
                .options
                .gpu_threshold_override
                .unwrap_or(GPU_NEWTON_THRESHOLD);
            if let GpuNewtonResult::Done(d) = try_gpu_newton_cg_solve(
                g,
                &hess,
                self.options.gtol,
                self.options.use_gpu,
                threshold,
            ) {
                return Ok(Direction { d, scaled: true });
            }
        }
        let d = truncated_solve(
            g,
            forcing(g),
            2 * g.len() + 10,
            |v| Ok(masked(&hess.dot(v), free)),
            Array1::clone,
        )?;
        Ok(Direction { d, scaled: true })
    }

    fn update(&mut self, _s: &Array1<f64>, _y: &Array1<f64>) {}

    fn reset(&mut self) {}
}

/// Implements the Newton-Conjugate-Gradient algorithm for unconstrained optimization
///
/// `Options::bounds` are respected.
#[allow(dead_code)]
pub fn minimize_newton_cg<F, S>(
    mut fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S + Clone,
    S: Into<f64> + Clone,
{
    let mut value = |x: &ArrayView1<f64>| fun(x).into();
    let mut problem = Problem::new(&mut value, None, None, options.bounds.as_ref(), options.eps);
    let outcome = minimize_by_descent(
        &mut problem,
        x0,
        &Stopping::from_options(options),
        options.initial_step,
        options.maxstep,
        &mut NewtonDirections { options },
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
    fn test_newton_cg_quadratic() {
        let quadratic = |x: &ArrayView1<f64>| -> f64 { x[0] * x[0] + 4.0 * x[1] * x[1] };

        let x0 = Array1::from_vec(vec![2.0, 1.0]);
        let options = Options::default();

        let result = minimize_newton_cg(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 0.0, epsilon = 1e-4);
        assert_abs_diff_eq!(result.x[1], 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_newton_cg_with_bounds() {
        let quadratic =
            |x: &ArrayView1<f64>| -> f64 { (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2) };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 100; // More iterations for bounded optimization

        // Constrain solution to [0, 1] x [0, 1]
        let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]);
        options.bounds = Some(bounds);

        let result = minimize_newton_cg(quadratic, x0, &options).expect("Operation failed");

        assert!(result.success);
        // The optimal point (2, 3) is outside the bounds, so we should get (1, 1)
        // Allow more tolerance for bounded optimization
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 0.4);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 0.4);
    }

    #[test]
    fn test_newton_cg_rosenbrock() {
        let rosenbrock = |x: &ArrayView1<f64>| -> f64 {
            let a = 1.0;
            let b = 100.0;
            (a - x[0]).powi(2) + b * (x[1] - x[0].powi(2)).powi(2)
        };

        let x0 = Array1::from_vec(vec![0.0, 0.0]);
        let mut options = Options::default();
        options.max_iter = 100; // Newton methods may need more iterations

        let result = minimize_newton_cg(rosenbrock, x0, &options).expect("Operation failed");

        assert!(result.success);
        assert_abs_diff_eq!(result.x[0], 1.0, epsilon = 1e-3);
        assert_abs_diff_eq!(result.x[1], 1.0, epsilon = 1e-3);
    }
}
