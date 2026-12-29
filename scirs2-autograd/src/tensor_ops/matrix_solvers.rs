use crate::tensor::Tensor;
use crate::tensor_ops::solver_ops::{Equation, SolveOp};
use crate::Float;

// Public API functions

/// Solve Sylvester equation AX + XB = C
#[allow(dead_code)]
pub fn solve_sylvester<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    a: &Tensor<'g, F>,
    b: &Tensor<'g, F>,
    c: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = a.graph();
    let cshape = crate::tensor_ops::shape(c);

    Tensor::builder(g)
        .append_input(a, false)
        .append_input(b, false)
        .append_input(c, false)
        .setshape(&cshape)
        .build(SolveOp(Equation::Sylvester))
}

/// Solve Lyapunov equation AX + XA^T = Q
#[allow(dead_code)]
pub fn solve_lyapunov<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    a: &Tensor<'g, F>,
    q: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = a.graph();
    let qshape = crate::tensor_ops::shape(q);

    Tensor::builder(g)
        .append_input(a, false)
        .append_input(q, false)
        .setshape(&qshape)
        .build(SolveOp(Equation::Lyapunov))
}

/// Solve linear system AX = B using Cholesky decomposition for positive definite A
#[allow(dead_code)]
pub fn cholesky_solve<'g, F: Float>(a: &Tensor<'g, F>, b: &Tensor<'g, F>) -> Tensor<'g, F> {
    let g = a.graph();
    let bshape = crate::tensor_ops::shape(b);

    Tensor::builder(g)
        .append_input(a, false)
        .append_input(b, false)
        .setshape(&bshape)
        .build(SolveOp(Equation::PositiveDefinite))
}
