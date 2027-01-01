//! SLSQP (Sequential Least SQuares Programming) algorithm for constrained optimization

use super::nlp::{minimize_with_options, Curvature, Globalization};
use crate::constrained::{Constraint, Options};
use crate::error::OptimizeResult;
use crate::result::OptimizeResults;
use scirs2_core::ndarray::{Array1, ArrayBase, Data, Ix1};

/// Implements the SLSQP algorithm for constrained optimization
///
/// Each step solves a strictly convex quadratic program (which is equivalent to a linear least
/// squares problem with linear constraints) with a BFGS approximation of the Hessian of the
/// Lagrangian, and is followed by a search along the step for the L1 penalty function.
///
/// # Errors
///
/// If more than one box constraint is given: it is not known to which variables they belong.
#[allow(dead_code)]
pub fn minimize_slsqp<F, S>(
    func: F,
    x0: &ArrayBase<S, Ix1>,
    constraints: &[Constraint],
    obj_jac: Option<&dyn Fn(&[f64]) -> Array1<f64>>,
    options: &Options,
) -> OptimizeResult<OptimizeResults<f64>>
where
    F: Fn(&[f64]) -> f64,
    S: Data<Elem = f64>,
{
    minimize_with_options(
        &|x: &[f64]| func(x),
        obj_jac,
        None,
        &x0.to_vec(),
        constraints,
        options,
        Globalization::LineSearch,
        Curvature::Bfgs,
    )
}
