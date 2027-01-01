//! BDF methods for DAE systems of a higher index
//!
//! The methods solve systems of index 2 as they are; their error control takes account of the
//! index of each variable, so that no reduction is necessary.

use crate::common::IntegrateFloat;
use crate::dae::integration::{solve_implicit, solve_semi_explicit, Integrator};
use crate::dae::types::{DAEOptions, DAEResult};
use crate::error::IntegrateResult;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve `x' = f(t, x, y)`, `0 = g(t, x, y)`
///
/// The same as [`bdf_semi_explicit_dae`](super::bdf_semi_explicit_dae).
pub fn bdf_with_index_reduction<F, FFunc, GFunc>(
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

/// Solve `F(t, y, y') = 0`
///
/// The same as [`bdf_implicit_dae`](super::bdf_implicit_dae).
pub fn bdf_implicit_with_index_reduction<F, FFunc>(
    f: FFunc,
    t_span: [F; 2],
    y0: Array1<F>,
    y_prime0: Array1<F>,
    options: DAEOptions<F>,
) -> IntegrateResult<DAEResult<F>>
where
    F: IntegrateFloat,
    FFunc: Fn(F, ArrayView1<F>, ArrayView1<F>) -> Array1<F> + Clone,
{
    solve_implicit(&f, t_span, y0, y_prime0, &options, Integrator::Bdf)
}
