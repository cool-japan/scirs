//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use crate::error::OptimizeError;
use crate::unconstrained::descent::{masked, norm, shifted_newton_direction, Problem, Stopping};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::{Bounds, Options};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

use super::driver::{minimize_in_regions, DenseModel, DenseSolver, Region};
use super::functions_2::{trust_region_lanczos_subproblem, trust_region_subproblem};
use super::types::{TrustRegionConfig, TrustRegionResult};

/// Computes the Cauchy point for the trust-region subproblem.
///
/// The Cauchy point is the minimizer of the quadratic model along the
/// steepest descent direction, constrained to lie within the trust region.
///
/// Given the quadratic model:
///   m(p) = f + g^T p + 0.5 p^T B p
///
/// The Cauchy point is:
///   p_c = -tau * (delta / ||g||) * g
///
/// where tau is chosen to minimize the model along the steepest descent direction:
/// - If g^T B g <= 0 (negative curvature), take full step to trust-region boundary: tau = 1
/// - Otherwise, tau = min(||g||^3 / (delta * g^T B g), 1)
///
/// # Arguments
/// * `gradient` - The gradient of the objective function at the current point
/// * `hessian` - The Hessian (or Hessian approximation) at the current point
/// * `trust_radius` - The current trust-region radius
///
/// # Returns
/// A tuple of (cauchy_point, hits_boundary) where hits_boundary indicates
/// if the Cauchy point lies on the trust-region boundary.
pub fn cauchy_point(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, bool) {
    let g_norm = gradient.dot(gradient).sqrt();
    if g_norm < 1e-15 {
        return (Array1::zeros(gradient.len()), false);
    }
    let g_bg = gradient.dot(&hessian.dot(gradient));
    let tau = if g_bg <= 0.0 {
        1.0
    } else {
        let tau_unconstrained = g_norm.powi(3) / (trust_radius * g_bg);
        tau_unconstrained.min(1.0)
    };
    let step_length = tau * trust_radius / g_norm;
    let p_cauchy = gradient * (-step_length);
    let hits_boundary = (tau - 1.0).abs() < 1e-12;
    (p_cauchy, hits_boundary)
}
/// Computes Powell's dogleg step for the trust-region subproblem.
///
/// The dogleg path is a piecewise-linear path from the origin through the
/// Cauchy point to the Newton point (full Newton step). The dogleg step
/// is the point on this path that intersects the trust-region boundary
/// (or the Newton point if it lies within the trust region).
///
/// The path is parameterized as:
/// - For tau in [0, 1]: p(tau) = tau * p_cauchy  (toward the Cauchy point)
/// - For tau in [1, 2]: p(tau) = p_cauchy + (tau - 1) * (p_newton - p_cauchy)
///   (from the Cauchy point toward the Newton point)
///
/// # Arguments
/// * `gradient` - The gradient of the objective function
/// * `hessian` - The Hessian (or Hessian approximation)
/// * `trust_radius` - The current trust-region radius
///
/// # Returns
/// A tuple of (dogleg_step, hits_boundary) where hits_boundary indicates
/// whether the step lies on the trust-region boundary.
pub fn dogleg_step(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, bool) {
    let n = gradient.len();
    let g_norm = gradient.dot(gradient).sqrt();
    if g_norm < 1e-15 {
        return (Array1::zeros(n), false);
    }
    let everything = vec![true; n];
    let newton_step = shifted_newton_direction(hessian, gradient, &everything, 0.0);
    let newton_valid = newton_step.iter().all(|v| v.is_finite());
    let decrease = |p: &Array1<f64>| -gradient.dot(p) - 0.5 * p.dot(&hessian.dot(p));
    let (p_cauchy, _) = cauchy_point(gradient, hessian, trust_radius);
    let cauchy_norm = p_cauchy.dot(&p_cauchy).sqrt();
    if cauchy_norm >= trust_radius {
        let scale = trust_radius / cauchy_norm;
        return (p_cauchy * scale, true);
    }
    if !newton_valid {
        return (p_cauchy, false);
    }
    // The Newton step of a matrix that is not positive definite is that of a shifted one, for
    // which the path need not lead downhill all the way.
    if newton_step.dot(&newton_step).sqrt() <= trust_radius {
        return if decrease(&newton_step) >= decrease(&p_cauchy) {
            (newton_step, false)
        } else {
            (p_cauchy, false)
        };
    }
    let diff = &newton_step - &p_cauchy;
    let diff_norm_sq = diff.dot(&diff);
    let cauchy_dot_diff = p_cauchy.dot(&diff);
    let cauchy_norm_sq = p_cauchy.dot(&p_cauchy);
    let a_coeff = diff_norm_sq;
    let b_coeff = 2.0 * cauchy_dot_diff;
    let c_coeff = cauchy_norm_sq - trust_radius * trust_radius;
    let discriminant = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff;
    let discriminant = discriminant.max(0.0);
    let tau = if a_coeff.abs() < 1e-15 {
        0.0
    } else {
        (-b_coeff + discriminant.sqrt()) / (2.0 * a_coeff)
    };
    let tau = tau.clamp(0.0, 1.0);
    let step = &p_cauchy + &(&diff * tau);
    if decrease(&step) >= decrease(&p_cauchy) {
        (step, true)
    } else {
        (p_cauchy, false)
    }
}
/// Solve the trust-region subproblem using the dogleg method.
///
/// The subproblem is:
///   minimize   m(p) = g^T p + 0.5 p^T B p
///   subject to ||p|| <= delta
///
/// where g is the gradient, B is the Hessian, and delta is the trust radius.
///
/// This function returns the approximate solution using Powell's dogleg approach.
///
/// # Arguments
/// * `gradient` - The gradient at the current point
/// * `hessian` - The Hessian (or approximation) at the current point
/// * `trust_radius` - The current trust-region radius
///
/// # Returns
/// A tuple of (step, predicted_reduction, hits_boundary).
pub fn solve_trust_subproblem(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    trust_radius: f64,
) -> (Array1<f64>, f64, bool) {
    let (step, hits_boundary) = dogleg_step(gradient, hessian, trust_radius);
    let g_dot_p = gradient.dot(&step);
    let p_bp = step.dot(&hessian.dot(&step));
    let predicted_reduction = -(g_dot_p + 0.5 * p_bp);
    (step, predicted_reduction, hits_boundary)
}
/// Trust-region minimization using the dogleg method with Cauchy point.
///
/// This implements a classical trust-region algorithm that:
/// 1. Computes the gradient and Hessian at the current point
/// 2. Solves the trust-region subproblem using Powell's dogleg method
/// 3. Evaluates the actual vs. predicted reduction ratio
/// 4. Updates the trust-region radius based on the ratio
/// 5. Accepts or rejects the step
///
/// The dogleg method combines the Cauchy (steepest descent) direction with
/// the Newton direction, producing a piecewise-linear path that approximates
/// the full trust-region solution efficiently.
///
/// # Arguments
/// * `objective` - Closure computing the objective function value
/// * `gradient_fn` - Closure computing the gradient (or None to use finite differences)
/// * `hessian_fn` - Closure computing the Hessian (or None to use finite differences)
/// * `x0` - Initial guess
/// * `config` - Optional configuration (uses defaults if None)
///
/// # Returns
/// A `TrustRegionResult` containing the solution and convergence information.
///
/// # Example
/// ```
/// use scirs2_optimize::unconstrained::trust_region::{trust_region_minimize, TrustRegionConfig};
/// use scirs2_core::ndarray::{Array1, ArrayView1};
///
/// // Rosenbrock function
/// let objective = |x: &ArrayView1<f64>| -> f64 {
///     (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
/// };
///
/// let gradient_fn = |x: &ArrayView1<f64>| -> Array1<f64> {
///     let g0 = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0].powi(2));
///     let g1 = 200.0 * (x[1] - x[0].powi(2));
///     Array1::from_vec(vec![g0, g1])
/// };
///
/// let hessian_fn = |x: &ArrayView1<f64>| -> scirs2_core::ndarray::Array2<f64> {
///     let h00 = 2.0 - 400.0 * x[1] + 1200.0 * x[0].powi(2);
///     let h01 = -400.0 * x[0];
///     let h11 = 200.0;
///     scirs2_core::ndarray::Array2::from_shape_vec(
///         (2, 2), vec![h00, h01, h01, h11]
///     ).expect("valid shape")
/// };
///
/// let x0 = Array1::from_vec(vec![-1.0, 1.0]);
/// let config = TrustRegionConfig::default();
/// let result = trust_region_minimize(
///     objective,
///     Some(gradient_fn),
///     Some(hessian_fn),
///     x0,
///     Some(config),
/// ).expect("optimization should succeed");
///
/// assert!(result.converged);
/// ```
pub fn trust_region_minimize<F, G, H>(
    objective: F,
    gradient_fn: Option<G>,
    hessian_fn: Option<H>,
    x0: Array1<f64>,
    config: Option<TrustRegionConfig>,
) -> Result<TrustRegionResult, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    H: Fn(&ArrayView1<f64>) -> Array2<f64>,
{
    trust_region_minimize_bounded(objective, gradient_fn, hessian_fn, x0, config, None, None)
}

pub(crate) fn trust_region_minimize_bounded<F, G, H>(
    mut objective: F,
    gradient_fn: Option<G>,
    hessian_fn: Option<H>,
    x0: Array1<f64>,
    config: Option<TrustRegionConfig>,
    bounds: Option<&Bounds>,
    max_fev: Option<usize>,
) -> Result<TrustRegionResult, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: Fn(&ArrayView1<f64>) -> Array1<f64>,
    H: Fn(&ArrayView1<f64>) -> Array2<f64>,
{
    let config = config.unwrap_or_default();
    config.validate()?;
    let gradient = gradient_fn
        .as_ref()
        .map(|g| g as &dyn Fn(&ArrayView1<f64>) -> Array1<f64>);
    let hessian = hessian_fn
        .as_ref()
        .map(|h| h as &dyn Fn(&ArrayView1<f64>) -> Array2<f64>);
    let mut problem = Problem::new(&mut objective, gradient, hessian, bounds, config.eps);
    let stopping = Stopping {
        gtol: config.tolerance,
        ftol: config.ftol,
        xtol: config.ftol.sqrt(),
        max_iter: config.max_iter,
        max_fev,
    };
    let region = Region {
        initial: config.initial_radius,
        max: config.max_radius,
        min: config.min_radius,
        accept: config.eta1.min(1e-4),
        shrink_below: config.eta1,
        grow_above: config.eta2,
        shrink: config.gamma1,
        grow: config.gamma2,
    };
    let (outcome, radius) = minimize_in_regions(
        &mut problem,
        x0,
        &stopping,
        &region,
        &mut DenseModel::new(dogleg_step),
    )?;
    let free = problem.free(&outcome.x, &outcome.g);
    Ok(TrustRegionResult {
        grad_norm: norm(&masked(&outcome.g, &free)),
        x: outcome.x,
        f_val: outcome.f,
        n_iter: outcome.nit,
        converged: outcome.success,
        trust_radius_final: radius,
        n_fev: problem.nfev,
        n_gev: problem.ngev,
        n_hev: problem.nhev,
        message: outcome.message,
    })
}

/// Minimize with the full Hessian and the given solver of the subproblem
pub(super) fn minimize_dense<F, S>(
    mut fun: F,
    x0: Array1<f64>,
    options: &Options,
    solver: DenseSolver,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64>,
{
    let mut value = |x: &ArrayView1<f64>| fun(x).into();
    let mut problem = Problem::new(&mut value, None, None, options.bounds.as_ref(), options.eps);
    let (outcome, _) = minimize_in_regions(
        &mut problem,
        x0,
        &Stopping::from_options(options),
        &Region::from_options(options),
        &mut DenseModel::new(solver),
    )?;
    let nfev = problem.nfev + 1;
    let final_fun = fun(&outcome.x.view());
    Ok(outcome.into_result(final_fun, nfev))
}

/// Implements the Trust-Region Newton Conjugate Gradient method for optimization
///
/// `Options::bounds` are respected.
#[allow(dead_code)]
pub fn minimize_trust_ncg<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64> + Clone,
{
    minimize_dense(fun, x0, options, trust_region_subproblem)
}

/// Implements the Trust-Region truncated generalized Lanczos / conjugate gradient algorithm
///
/// The model is minimized in the space that the Lanczos vectors span (Gould, Lucidi, Roma and
/// Toint, SIAM J. Optim. 9, 1999). `Options::bounds` are respected.
#[allow(dead_code)]
pub fn minimize_trust_krylov<F, S>(
    fun: F,
    x0: Array1<f64>,
    options: &Options,
) -> Result<OptimizeResult<S>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> S,
    S: Into<f64> + Clone,
{
    minimize_dense(fun, x0, options, trust_region_lanczos_subproblem)
}
