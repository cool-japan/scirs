use crate::error::SparseResult;
use crate::linalg::interface::LinearOperator;
use crate::linalg::iterative::{
    check_square_system, norm2, BiCGOptions, CombinedPreconditioner, IterationResult,
};
use crate::linalg::krylov_core::{self, initial_guess};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::iter::Sum;

/// Options for CGS solver
pub type CGSOptions<F> = BiCGOptions<F>;
pub type CGSResult<F> = IterationResult<F>;

/// Conjugate Gradient Squared solver (CGS)
///
/// For non-symmetric linear systems. The method needs no products with the
/// transposed matrix, but its residual can jump; it starts over from the true
/// residual when the recurrence has lost it.
#[allow(dead_code)]
pub fn cgs<F>(
    a: &dyn LinearOperator<F>,
    b: &[F],
    options: CGSOptions<F>,
) -> SparseResult<CGSResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + 'static,
{
    check_square_system(a, b, "CGS")?;
    let x0 = initial_guess(options.x0.as_ref(), b.len())?;
    let tolerance = F::max(options.atol, options.rtol * norm2(b));
    let m =
        CombinedPreconditioner::new(&options.left_preconditioner, &options.right_preconditioner);
    let forward = |x: &[F]| m.matvec(x);
    let outcome = krylov_core::cgs(
        &|x| a.matvec(x),
        m.is_some().then_some(&forward as krylov_core::Apply<F>),
        b,
        x0,
        tolerance,
        options.max_iter,
    )?;
    Ok(IterationResult::from_outcome(outcome, "CGS"))
}
