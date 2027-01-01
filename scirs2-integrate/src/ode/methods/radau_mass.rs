//! Radau method for `M(t, y) y' = f(t, y)`

use super::implicit::solve_by_radau;
use crate::error::IntegrateResult;
use crate::ode::types::{MassMatrix, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Solve `M(t, y) y' = f(t, y)` using the Radau IIA method of order 5
///
/// The same as [`radau_method`](super::radau_method) with the mass matrix in the options. The
/// matrix may be singular if the initial state is consistent.
pub fn radau_method_with_mass<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    mass_matrix: MassMatrix<F>,
    opts: ODEOptions<F>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat + std::iter::Sum,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    let opts = ODEOptions {
        mass_matrix: Some(mass_matrix),
        ..opts
    };
    solve_by_radau(&f, t_span, y0, &opts)
}
