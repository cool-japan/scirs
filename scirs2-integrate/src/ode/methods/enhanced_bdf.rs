//! Backward differentiation formulas under their second name
//!
//! Both names stand for the same solver, [`bdf_method`](super::bdf_method).

use super::implicit::solve_by_multistep;
use crate::error::IntegrateResult;
use crate::ode::engine::multistep::Family;
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve ODE using Backward Differentiation Formulas
///
/// The same as [`bdf_method`](super::bdf_method).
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
pub fn enhanced_bdf_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat + std::default::Default,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    solve_by_multistep(&f, t_span, y0, &opts, Family::Bdf, ODEMethod::EnhancedBDF)
}
