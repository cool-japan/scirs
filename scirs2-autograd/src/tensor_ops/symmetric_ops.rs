use crate::tensor::Tensor;
use crate::tensor_ops::eigen_ops::{extract, Component, Kind};
use crate::Float;
use scirs2_core::numeric::FromPrimitive;

/// Compute eigenvalues and eigenvectors of a symmetric matrix
///
/// The eigenvalues are in descending order. The eigenvectors are the columns of the second result, in
/// the same order, with length one and a positive largest element. The gradients are symmetric; that
/// of the eigenvectors is an error where two eigenvalues are equal.
pub fn eigh<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> (Tensor<'g, F>, Tensor<'g, F>) {
    (
        extract(matrix, Kind::Symmetric, Component::Values),
        extract(matrix, Kind::Symmetric, Component::Vectors),
    )
}

/// Compute only the eigenvalues of a symmetric matrix, in descending order
pub fn eigvalsh<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    extract(matrix, Kind::Symmetric, Component::Values)
}
