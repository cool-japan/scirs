//! Implicit ODE solver methods
//!
//! BDF and Radau IIA methods for stiff problems. The work is done by [`crate::ode::engine`].

use crate::error::IntegrateResult;
use crate::ode::engine::multistep::{self, Family};
use crate::ode::engine::system::{Band, OdeSystem};
use crate::ode::engine::{in_forward_time, radau, Settings};
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// The bandwidths that the options give, if the Jacobian matrix is banded
pub(super) fn band<F: IntegrateFloat>(opts: &ODEOptions<F>) -> Band {
    match (opts.use_banded_jacobian, opts.ml, opts.mu) {
        (true, Some(lower), Some(upper)) => Some((lower, upper)),
        _ => None,
    }
}

/// Run the multistep methods on `y' = f(t, y)` or `M y' = f(t, y)`
pub(super) fn solve_by_multistep<F: IntegrateFloat>(
    f: &dyn Fn(F, ArrayView1<F>) -> Array1<F>,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: &ODEOptions<F>,
    family: Family,
    method: ODEMethod,
) -> IntegrateResult<ODEResult<F>> {
    let mass = opts.mass_matrix.as_ref();
    let solve = |f: &dyn Fn(F, ArrayView1<F>) -> Array1<F>, t_span, mass: Option<&_>| {
        let mut system = OdeSystem::new(f, mass, band(opts));
        let settings = Settings::from_options(opts);
        let trajectory = multistep::integrate(&mut system, t_span, y0, None, &settings, family)?;
        let [to_stiff, back] = trajectory.switches;
        let mut result = trajectory.into_result(method, opts.max_steps);
        if result.success && matches!(family, Family::Automatic) {
            result.message = Some(format!(
                "Method switches: {to_stiff} (non-stiff to stiff), {back} (stiff to non-stiff)"
            ));
        }
        Ok(result)
    };
    match mass {
        Some(mass) if t_span[0] > t_span[1] => {
            let mirrored = mass.mirrored();
            in_forward_time(f, t_span, |f, t_span| solve(f, t_span, Some(&mirrored)))
        }
        _ => in_forward_time(f, t_span, |f, t_span| solve(f, t_span, mass)),
    }
}

/// Solve ODE using Backward Differentiation Formulas (BDF)
///
/// An implicit multistep method for stiff problems. Order (1 to 5, or `max_order`) and step size
/// follow the tolerances. A mass matrix in the options is taken into account; it may be
/// singular if the initial state is consistent.
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
pub fn bdf_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    solve_by_multistep(&f, t_span, y0, &opts, Family::Bdf, ODEMethod::Bdf)
}

/// Solve ODE using the Radau IIA method of order 5
///
/// An implicit Runge-Kutta method for stiff problems, L-stable. A mass matrix in the options is
/// taken into account.
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end], which may run backward
/// * `y0` - Initial condition
/// * `opts` - Solver options
///
/// # Returns
///
/// The solution as an ODEResult or an error
pub fn radau_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    solve_by_radau(&f, t_span, y0, &opts)
}

pub(super) fn solve_by_radau<F: IntegrateFloat>(
    f: &dyn Fn(F, ArrayView1<F>) -> Array1<F>,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: &ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>> {
    let mass = opts.mass_matrix.as_ref();
    let solve = |f: &dyn Fn(F, ArrayView1<F>) -> Array1<F>, t_span, mass: Option<&_>| {
        let mut system = OdeSystem::new(f, mass, band(opts));
        let settings = Settings::from_options(opts);
        let trajectory = radau::integrate(&mut system, t_span, y0, None, &settings)?;
        Ok(trajectory.into_result(ODEMethod::Radau, opts.max_steps))
    };
    match mass {
        Some(mass) if t_span[0] > t_span[1] => {
            let mirrored = mass.mirrored();
            in_forward_time(f, t_span, |f, t_span| solve(f, t_span, Some(&mirrored)))
        }
        _ => in_forward_time(f, t_span, |f, t_span| solve(f, t_span, mass)),
    }
}
