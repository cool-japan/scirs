//! BDF methods for DAE systems

use crate::common::IntegrateFloat;
use crate::dae::integration::{solve_implicit, solve_semi_explicit, Integrator};
use crate::dae::types::{DAEOptions, DAEResult};
use crate::error::IntegrateResult;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// BDF method for semi-explicit DAE systems
///
/// Implements a specialized BDF method tailored for semi-explicit DAE systems
/// of the form x' = f(x, y, t), 0 = g(x, y, t)
///
/// The index (1, 2 or 3) is found from the equations, whatever the options say. For index 1, `y0`
/// is corrected if it does not satisfy the constraint, for index 2 if it does not satisfy its
/// derivative. `x0` has to be consistent. The interval may run backward.
///
/// Systems of index 3 are solved with the Radau IIA method, as BDF methods with variable steps do
/// not converge for all of them. The result tells the method.
#[allow(dead_code)]
pub fn bdf_semi_explicit_dae<F, FFunc, GFunc>(
    f: FFunc,
    g: GFunc,
    t_span: [F; 2],
    x0: Array1<F>,
    y0: Array1<F>,
    options: DAEOptions<F>,
) -> IntegrateResult<DAEResult<F>>
where
    F: IntegrateFloat,
    FFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F>,
    GFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F>,
{
    solve_semi_explicit(&f, &g, t_span, x0, y0, &options, Integrator::Bdf)
}

/// BDF method for fully implicit DAE systems
///
/// Implements a specialized BDF method tailored for fully implicit DAE systems
/// of the form F(t, y, y') = 0
///
/// The index (1, 2 or 3) is found from the equations, whatever the options say. For index 1,
/// `y_prime0` and the variables whose derivatives do not occur in the equations are corrected if
/// necessary. Everything else has to be consistent. The result has all variables in
/// `x`. The interval may run backward.
///
/// Systems of index 3 are solved with the Radau IIA method, as BDF methods with variable steps do
/// not converge for all of them. The result tells the method.
#[allow(dead_code)]
pub fn bdf_implicit_dae<F, FFunc>(
    f: FFunc,
    t_span: [F; 2],
    y0: Array1<F>,
    y_prime0: Array1<F>,
    options: DAEOptions<F>,
) -> IntegrateResult<DAEResult<F>>
where
    F: IntegrateFloat,
    FFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F>,
{
    solve_implicit(&f, t_span, y0, y_prime0, &options, Integrator::Bdf)
}
