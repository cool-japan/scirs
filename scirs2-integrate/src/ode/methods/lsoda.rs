//! Method that changes between Adams and BDF methods
//!
//! In the manner of LSODA (Petzold, SIAM J. Sci. Stat. Comput. 4, 1983).

use super::implicit::solve_by_multistep;
use crate::error::IntegrateResult;
use crate::ode::engine::multistep::Family;
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve ODE with an automatic choice between methods for stiff and non-stiff problems
///
/// Starts with Adams methods (order 1 to 12). Where not the accuracy but the stability limits
/// their step size, it changes to backward differentiation formulas (order 1 to 5), and back
/// when the Adams methods could take the same steps. A mass matrix in the options must be
/// regular.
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
pub fn lsoda_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    solve_by_multistep(&f, t_span, y0, &opts, Family::Automatic, ODEMethod::LSODA)
}
